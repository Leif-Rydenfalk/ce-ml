//! Multi-variant high-efficiency KV Cache engines:
//! 1. `ConcatKvCache`       — Baseline dynamic concatenation
//! 2. `PreallocFlashKvCache` — Pre-allocated VRAM + in-place scatter + fused Flash-Decode
//! 3. `SlidingSinkKvCache`   — StreamingLLM Attention-Sink ring buffer (O(1) VRAM forever)
//! 4. `QuantizedInt8KvCache` — 4x VRAM-compressed packed INT8 + fused on-the-fly dequant Flash-Decode
//! 5. `PagedKvCache`         — vLLM-style dynamic block allocator + page table + fused PagedAttention

use ce_tensor::kv_ops::{self, DeviceF32Buf, DeviceU32Buf};
use ce_tensor::{Device, Result, Tensor, TensorError};

use crate::kv_sota_impl::{BasinQuestLayer, DuoAttentionLayer, KiviQ4Layer, TurboQuantLayer};

/// Configuration selecting which KV cache strategy to instantiate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCacheKind {
    /// Naive dynamic `Tensor::cat` baseline.
    Concat,
    /// Pre-allocated VRAM slab + in-place scatter + fused single-pass Flash-Decode.
    PreallocFlash { capacity: usize },
    /// StreamingLLM Attention-Sink ring buffer keeping `sink_len` initial tokens + `window_size` recent tokens.
    SlidingSink { sink_len: usize, window_size: usize },
    /// 4x VRAM-compressed per-token symmetric INT8 packed KV cache + fused dequant Flash-Decode.
    QuantizedInt8 { capacity: usize },
    /// vLLM-style PagedAttention with dynamic physical blocks (`block_size` tokens per page).
    Paged { block_size: usize, max_blocks: usize },
    /// H2O (Heavy-Hitter Oracle) + Attention-Sink + Rolling Window in packed INT8!
    /// Keeps `sink_len` permanent anchors + top-`heavy_len` highest-salience tokens + `recent_len` recent tokens
    /// in fixed O(1) INT8 VRAM with fused `flash_decode_attn_int8`!
    H2oInt8 {
        sink_len: usize,
        heavy_len: usize,
        recent_len: usize,
    },
    /// Asymmetric KIVI 4-bit KV: Per-channel 4-bit Keys + Per-token 4-bit Values + FP32 sink/recent buffer.
    KiviQ4 {
        sink_len: usize,
        recent_len: usize,
    },
    /// Google TurboQuant (ICLR 2026): Sylvester WHT orthogonal rotation + 3-bit Gaussian Lloyd-Max
    /// centroids + 1-bit QJL unbiased residual inner-product sketch (~3.5 bits/val).
    TurboQuantQjl {
        sink_len: usize,
        recent_len: usize,
    },
    /// BasinKV / Quest bounded-VRAM sparse offload: Quest `[k_min, k_max]` bounds in VRAM + full INT8
    /// blocks in CPU RAM with per-step top-K block retrieval (zero permanent eviction amnesia!).
    BasinQuest {
        vram_budget: usize,
        block_size: usize,
    },
    /// DuoAttention head split: `retrieval_heads` keep full INT8 KV, remaining streaming heads keep O(1) sink+recent.
    DuoAttention {
        sink_len: usize,
        recent_len: usize,
        retrieval_heads: usize,
    },
    /// **Fused GPU-Resident TurboQuant (WHT + 3-bit Lloyd-Max + 1-bit QJL) + DuoAttention**:
    /// Zero CPU readback! Packs 3b+1b K & 3b V directly into GPU VRAM (`~3.5 bits/val`, `7.11×` vs FP32)
    /// and runs fused WGSL `KV_TURBOQUANT_WRITE` + `FLASH_DECODE_ATTN_TURBOQUANT`!
    TurboQuantGpu {
        capacity: usize,
        sink_len: usize,
        stream_win: usize,
        recent_fp_len: usize,
    },
    /// Fused zero-readback GPU WGSL **KIVI-Q4** (ICML 2024 Asymmetric 4-Bit KV):
    /// Keys quantized per-channel per `group_size` tokens (`<= 64`), Values quantized per-token,
    /// with `sink_len` exact FP32 attention sinks + active FP32 residual group!
    KiviQ4Gpu {
        capacity: usize,
        sink_len: usize,
        group_size: usize,
    },
}

impl KvCacheKind {
    pub fn label(&self) -> String {
        match self {
            Self::Concat => "Concat (baseline)".into(),
            Self::PreallocFlash { .. } => "Prealloc + FlashDecode".into(),
            Self::SlidingSink {
                sink_len,
                window_size,
            } => format!("SlidingSink ({sink_len}+{window_size})"),
            Self::QuantizedInt8 { .. } => "INT8 Quant + FlashDecode".into(),
            Self::Paged { block_size, .. } => format!("PagedAttn (blk={block_size})"),
            Self::H2oInt8 {
                sink_len,
                heavy_len,
                recent_len,
            } => format!("H2O+Sink INT8 ({sink_len}+{heavy_len}+{recent_len})"),
            Self::KiviQ4 {
                sink_len,
                recent_len,
            } => format!("KIVI-Q4 Asym ({sink_len}+{recent_len})"),
            Self::TurboQuantQjl {
                sink_len,
                recent_len,
            } => format!("TurboQuant 3b+QJL ({sink_len}+{recent_len})"),
            Self::BasinQuest {
                vram_budget,
                block_size,
            } => format!("BasinKV/Quest (bud={vram_budget},b={block_size})"),
            Self::DuoAttention {
                sink_len,
                recent_len,
                retrieval_heads,
            } => format!("DuoAttn (ret={retrieval_heads},{sink_len}+{recent_len})"),
            Self::TurboQuantGpu { .. } => "TurboQuant-GPU WGSL (3b+QJL)".into(),
            Self::KiviQ4Gpu { group_size, .. } => format!("KIVI-Q4-GPU WGSL (G={group_size})"),
        }
    }
}

/// Physical block allocator for vLLM-style PagedAttention.
#[derive(Debug, Clone)]
pub struct BlockAllocator {
    free_blocks: Vec<u32>,
    total_blocks: usize,
}

impl BlockAllocator {
    pub fn new(total_blocks: usize) -> Self {
        let free_blocks = (0..total_blocks as u32).rev().collect();
        Self {
            free_blocks,
            total_blocks,
        }
    }

    pub fn alloc(&mut self) -> Result<u32> {
        self.free_blocks
            .pop()
            .ok_or_else(|| TensorError::InvalidArg("PagedKvCache out of physical blocks".into()))
    }

    pub fn free(&mut self, block: u32) {
        self.free_blocks.push(block);
    }

    pub fn allocated_blocks(&self) -> usize {
        self.total_blocks - self.free_blocks.len()
    }
}

/// Per-layer polymorphic KV cache engine.
#[derive(Debug, Clone)]
pub enum SmartLayerKvCache {
    Concat {
        k: Option<Tensor>,
        v: Option<Tensor>,
    },
    PreallocFlash {
        k: DeviceF32Buf,
        v: DeviceF32Buf,
        b: usize,
        h_kv: usize,
        d: usize,
        capacity: usize,
        seq_len: usize,
    },
    SlidingSink {
        k: DeviceF32Buf,
        v: DeviceF32Buf,
        b: usize,
        h_kv: usize,
        d: usize,
        sink_len: usize,
        capacity: usize,
        logical_len: usize,
    },
    QuantizedInt8 {
        k_q: DeviceU32Buf,
        k_scales: DeviceF32Buf,
        v_q: DeviceU32Buf,
        v_scales: DeviceF32Buf,
        b: usize,
        h_kv: usize,
        d: usize,
        capacity: usize,
        seq_len: usize,
    },
    Paged {
        k_pool: DeviceF32Buf,
        v_pool: DeviceF32Buf,
        allocator: BlockAllocator,
        /// Logical-to-physical block IDs per batch item: `[B * max_blocks]`.
        host_page_table: Vec<u32>,
        dev_page_table: DeviceU32Buf,
        table_dirty: bool,
        b: usize,
        h_kv: usize,
        d: usize,
        block_size: usize,
        max_blocks: usize,
        seq_len: usize,
        device: Device,
    },
    /// H2O (Heavy-Hitter Oracle) + Attention-Sink + Rolling Window in packed INT8!
    /// Dynamically tracks per-slot cumulative salience so high-importance facts/numbers/theorems
    /// survive eviction while dead low-attention tokens are recycled in O(1) VRAM!
    H2oInt8 {
        k_q: DeviceU32Buf,
        k_scales: DeviceF32Buf,
        v_q: DeviceU32Buf,
        v_scales: DeviceF32Buf,
        b: usize,
        h_kv: usize,
        d: usize,
        sink_len: usize,
        heavy_len: usize,
        recent_len: usize,
        capacity: usize,
        logical_len: usize,
        /// Cumulative importance score per slot `[capacity]` (sinks = +inf, heavy hitters preserved!).
        slot_scores: Vec<f32>,
        /// Recency stamp (logical position) stored in each slot.
        slot_pos: Vec<usize>,
        /// Cursor inside the recent ring `[sink_len + heavy_len .. capacity]`.
        recent_cursor: usize,
        /// Running eviction count for telemetry.
        evictions: usize,
    },
    KiviQ4(KiviQ4Layer),
    TurboQuantQjl(TurboQuantLayer),
    BasinQuest(BasinQuestLayer),
    DuoAttention(DuoAttentionLayer),
    /// Fused zero-readback GPU-resident TurboQuant (3b Lloyd-Max + 1b QJL) + exact FP32 sinks + DuoAttention!
    TurboQuantGpu {
        k_packed: DeviceU32Buf,
        v_packed: DeviceU32Buf,
        meta: DeviceF32Buf,
        sink_k: DeviceF32Buf,
        sink_v: DeviceF32Buf,
        b: usize,
        h_kv: usize,
        d: usize,
        capacity: usize,
        seq_len: usize,
        sink_len: usize,
        stream_win: usize,
        recent_fp_len: usize,
        retrieval_mask_bits: u32,
    },
    KiviQ4Gpu {
        k_packed: DeviceU32Buf,
        v_packed: DeviceU32Buf,
        k_grp_meta: DeviceF32Buf,
        v_tok_meta: DeviceF32Buf,
        exact_kv: DeviceF32Buf,
        b: usize,
        h_kv: usize,
        d: usize,
        capacity: usize,
        max_groups: usize,
        group_size: usize,
        sink_len: usize,
        exact_cap: usize,
        seq_len: usize,
        n_groups: usize,
        stream_win: usize,
        retrieval_mask_bits: u32,
        device: Device,
    },
}

impl SmartLayerKvCache {
    pub fn new(
        kind: KvCacheKind,
        batch: usize,
        h_kv: usize,
        head_dim: usize,
        device: &Device,
    ) -> Self {
        match kind {
            KvCacheKind::Concat => Self::Concat { k: None, v: None },
            KvCacheKind::PreallocFlash { capacity } => {
                let elems = batch * h_kv * capacity * head_dim;
                Self::PreallocFlash {
                    k: DeviceF32Buf::zeros(elems, device),
                    v: DeviceF32Buf::zeros(elems, device),
                    b: batch,
                    h_kv,
                    d: head_dim,
                    capacity,
                    seq_len: 0,
                }
            }
            KvCacheKind::SlidingSink {
                sink_len,
                window_size,
            } => {
                let capacity = sink_len + window_size;
                let elems = batch * h_kv * capacity * head_dim;
                Self::SlidingSink {
                    k: DeviceF32Buf::zeros(elems, device),
                    v: DeviceF32Buf::zeros(elems, device),
                    b: batch,
                    h_kv,
                    d: head_dim,
                    sink_len,
                    capacity,
                    logical_len: 0,
                }
            }
            KvCacheKind::QuantizedInt8 { capacity } => {
                let d4 = head_dim / 4;
                let q_elems = batch * h_kv * capacity * d4;
                let sc_elems = batch * h_kv * capacity;
                Self::QuantizedInt8 {
                    k_q: DeviceU32Buf::zeros(q_elems, device),
                    k_scales: DeviceF32Buf::zeros(sc_elems, device),
                    v_q: DeviceU32Buf::zeros(q_elems, device),
                    v_scales: DeviceF32Buf::zeros(sc_elems, device),
                    b: batch,
                    h_kv,
                    d: head_dim,
                    capacity,
                    seq_len: 0,
                }
            }
            KvCacheKind::Paged {
                block_size,
                max_blocks,
            } => {
                let total_blocks = batch * max_blocks;
                let pool_elems = total_blocks * h_kv * block_size * head_dim;
                let host_page_table = vec![0u32; batch * max_blocks];
                Self::Paged {
                    k_pool: DeviceF32Buf::zeros(pool_elems, device),
                    v_pool: DeviceF32Buf::zeros(pool_elems, device),
                    allocator: BlockAllocator::new(total_blocks),
                    dev_page_table: DeviceU32Buf::from_slice(&host_page_table, device),
                    host_page_table,
                    table_dirty: false,
                    b: batch,
                    h_kv,
                    d: head_dim,
                    block_size,
                    max_blocks,
                    seq_len: 0,
                    device: device.clone(),
                }
            }
            KvCacheKind::H2oInt8 {
                sink_len,
                heavy_len,
                recent_len,
            } => {
                let capacity = (sink_len + heavy_len + recent_len).max(4);
                let d4 = head_dim / 4;
                let q_elems = batch * h_kv * capacity * d4;
                let sc_elems = batch * h_kv * capacity;
                let mut slot_scores = vec![0.0f32; capacity];
                for s in slot_scores.iter_mut().take(sink_len.min(capacity)) {
                    *s = f32::INFINITY;
                }
                Self::H2oInt8 {
                    k_q: DeviceU32Buf::zeros(q_elems, device),
                    k_scales: DeviceF32Buf::zeros(sc_elems, device),
                    v_q: DeviceU32Buf::zeros(q_elems, device),
                    v_scales: DeviceF32Buf::zeros(sc_elems, device),
                    b: batch,
                    h_kv,
                    d: head_dim,
                    sink_len,
                    heavy_len,
                    recent_len,
                    capacity,
                    logical_len: 0,
                    slot_scores,
                    slot_pos: vec![0; capacity],
                    recent_cursor: 0,
                    evictions: 0,
                }
            }
            KvCacheKind::KiviQ4 {
                sink_len,
                recent_len,
            } => Self::KiviQ4(KiviQ4Layer::new(h_kv, head_dim, sink_len, recent_len)),
            KvCacheKind::TurboQuantQjl {
                sink_len,
                recent_len,
            } => Self::TurboQuantQjl(TurboQuantLayer::new(h_kv, head_dim, sink_len, recent_len)),
            KvCacheKind::BasinQuest {
                vram_budget,
                block_size,
            } => Self::BasinQuest(BasinQuestLayer::new(h_kv, head_dim, vram_budget, block_size)),
            KvCacheKind::DuoAttention {
                sink_len,
                recent_len,
                retrieval_heads,
            } => Self::DuoAttention(DuoAttentionLayer::new(
                h_kv,
                head_dim,
                sink_len,
                recent_len,
                retrieval_heads,
            )),
            KvCacheKind::TurboQuantGpu {
                capacity,
                sink_len,
                stream_win,
                recent_fp_len,
            } => {
                let d8 = head_dim / 8;
                let v_words = d8;
                let slots = batch * h_kv * capacity;
                let exact_elems = batch * h_kv * (sink_len + recent_fp_len).max(1) * head_dim;
                Self::TurboQuantGpu {
                    k_packed: DeviceU32Buf::zeros(slots * d8, device),
                    v_packed: DeviceU32Buf::zeros(slots * v_words, device),
                    meta: DeviceF32Buf::zeros(slots * 3, device),
                    sink_k: DeviceF32Buf::zeros(exact_elems, device),
                    sink_v: DeviceF32Buf::zeros(exact_elems, device),
                    b: batch,
                    h_kv,
                    d: head_dim,
                    capacity,
                    seq_len: 0,
                    sink_len,
                    stream_win,
                    recent_fp_len,
                    retrieval_mask_bits: u32::MAX, // all heads retrieval by default
                }
            }
            KvCacheKind::KiviQ4Gpu {
                capacity,
                sink_len,
                group_size,
            } => {
                let gs = group_size.clamp(8, 64);
                let d8 = head_dim / 8;
                let max_groups = ((capacity.saturating_sub(sink_len) + gs - 1) / gs).max(1);
                let exact_cap = (sink_len + gs).max(1);
                let slots = batch * h_kv * capacity;
                Self::KiviQ4Gpu {
                    k_packed: DeviceU32Buf::zeros(slots * d8, device),
                    v_packed: DeviceU32Buf::zeros(slots * d8, device),
                    k_grp_meta: DeviceF32Buf::zeros(batch * h_kv * max_groups * 2 * head_dim, device),
                    v_tok_meta: DeviceF32Buf::zeros(slots * 2, device),
                    exact_kv: DeviceF32Buf::zeros(batch * h_kv * 2 * exact_cap * head_dim, device),
                    b: batch,
                    h_kv,
                    d: head_dim,
                    capacity,
                    max_groups,
                    group_size: gs,
                    sink_len,
                    exact_cap,
                    seq_len: 0,
                    n_groups: 0,
                    stream_win: 0,
                    retrieval_mask_bits: u32::MAX,
                    device: device.clone(),
                }
            }
        }
    }

    /// Logical position offset (for RoPE & causal masking).
    pub fn seq_len(&self) -> usize {
        match self {
            Self::Concat { k, .. } => k.as_ref().map(|t| t.dims()[2]).unwrap_or(0),
            Self::PreallocFlash { seq_len, .. }
            | Self::QuantizedInt8 { seq_len, .. }
            | Self::Paged { seq_len, .. } => *seq_len,
            Self::SlidingSink { logical_len, .. } | Self::H2oInt8 { logical_len, .. } => {
                *logical_len
            }
            Self::KiviQ4(l) => l.seq_len,
            Self::TurboQuantQjl(l) => l.seq_len,
            Self::BasinQuest(l) => l.seq_len,
            Self::DuoAttention(l) => l.seq_len,
            Self::TurboQuantGpu { seq_len, .. } => *seq_len,
            Self::KiviQ4Gpu { seq_len, .. } => *seq_len,
        }
    }

    /// Number of valid cached tokens currently stored.
    pub fn valid_len(&self) -> usize {
        match self {
            Self::SlidingSink {
                logical_len,
                capacity,
                ..
            }
            | Self::H2oInt8 {
                logical_len,
                capacity,
                ..
            } => (*logical_len).min(*capacity),
            Self::BasinQuest(l) => l.seq_len.min(l.vram_budget),
            _ => self.seq_len(),
        }
    }

    /// Active VRAM bytes consumed for the currently stored `valid_len` tokens.
    pub fn active_vram_bytes(&self) -> usize {
        match self {
            Self::Concat { k, v } => {
                let kb = k.as_ref().map(|t| t.numel() * 4).unwrap_or(0);
                let vb = v.as_ref().map(|t| t.numel() * 4).unwrap_or(0);
                kb + vb
            }
            Self::PreallocFlash {
                b,
                h_kv,
                d,
                seq_len,
                ..
            } => 2 * b * h_kv * seq_len * d * 4,
            Self::SlidingSink {
                b,
                h_kv,
                d,
                logical_len,
                capacity,
                ..
            } => 2 * b * h_kv * (*logical_len).min(*capacity) * d * 4,
            Self::QuantizedInt8 {
                b,
                h_kv,
                d,
                seq_len,
                ..
            } => {
                // 1 byte per element (INT8) + 4 bytes per token per head (f32 scale), for K & V
                2 * b * h_kv * seq_len * (d + 4)
            }
            Self::Paged {
                allocator,
                h_kv,
                block_size,
                d,
                ..
            } => {
                // Only physically allocated blocks consume active paged memory!
                2 * allocator.allocated_blocks() * h_kv * block_size * d * 4
            }
            Self::H2oInt8 {
                b,
                h_kv,
                d,
                logical_len,
                capacity,
                ..
            } => 2 * b * h_kv * (*logical_len).min(*capacity) * (d + 4),
            Self::KiviQ4(l) => l.active_vram_bytes(),
            Self::TurboQuantQjl(l) => l.active_vram_bytes(),
            Self::BasinQuest(l) => l.active_vram_bytes(),
            Self::DuoAttention(l) => l.active_vram_bytes(),
            Self::TurboQuantGpu {
                b,
                h_kv,
                d,
                seq_len,
                sink_len,
                stream_win,
                recent_fp_len,
                retrieval_mask_bits,
                ..
            } => {
                let d8 = d / 8;
                let v_words = d8;
                let bytes_per_slot = (d8 + v_words + 3) * 4;
                let stream_cap = sink_len + stream_win;
                let exact_cap = sink_len + recent_fp_len;
                let mut total_quant_slots = 0usize;
                let mut total_exact_slots = 0usize;
                for h in 0..*h_kv {
                    let is_ret = ((*retrieval_mask_bits >> (h & 31)) & 1) != 0;
                    let valid = if is_ret { *seq_len } else { (*seq_len).min(stream_cap) };
                    let exact_h = if is_ret || *stream_win <= *recent_fp_len {
                        valid.min(exact_cap)
                    } else {
                        valid.min(*sink_len)
                    };
                    total_exact_slots += exact_h;
                    total_quant_slots += valid.saturating_sub(exact_h);
                }
                b * total_quant_slots * bytes_per_slot + 2 * b * total_exact_slots * d * 4
            }
            Self::KiviQ4Gpu {
                b,
                h_kv,
                d,
                group_size,
                sink_len,
                seq_len,
                n_groups,
                stream_win,
                retrieval_mask_bits,
                ..
            } => {
                let d8 = d / 8;
                let n_sink = (*seq_len).min(*sink_len);
                let res_len = seq_len.saturating_sub(*sink_len + *n_groups * *group_size);
                let n_exact = n_sink + res_len;
                let stream_groups = if *stream_win == 0 {
                    *n_groups
                } else {
                    (*stream_win + *group_size - 1) / *group_size
                };
                let mut total_active_groups = 0usize;
                for h in 0..*h_kv {
                    let is_ret = ((*retrieval_mask_bits >> (h & 31)) & 1) != 0;
                    total_active_groups += if is_ret { *n_groups } else { (*n_groups).min(stream_groups) };
                }
                let q_bytes = b * total_active_groups * *group_size * (d8 * 2 + 2) * 4;
                let k_meta_bytes = b * total_active_groups * 2 * d * 4;
                let exact_bytes = b * h_kv * 2 * n_exact * d * 4;
                q_bytes + k_meta_bytes + exact_bytes
            }
        }
    }

    /// Total reserved VRAM bytes in backing buffers.
    pub fn reserved_vram_bytes(&self) -> usize {
        match self {
            Self::Concat { .. }
            | Self::KiviQ4(_)
            | Self::TurboQuantQjl(_)
            | Self::BasinQuest(_)
            | Self::DuoAttention(_) => self.active_vram_bytes(),
            Self::PreallocFlash { k, v, .. } | Self::SlidingSink { k, v, .. } => {
                k.byte_len() + v.byte_len()
            }
            Self::QuantizedInt8 {
                k_q,
                k_scales,
                v_q,
                v_scales,
                ..
            }
            | Self::H2oInt8 {
                k_q,
                k_scales,
                v_q,
                v_scales,
                ..
            } => k_q.byte_len() + k_scales.byte_len() + v_q.byte_len() + v_scales.byte_len(),
            Self::Paged {
                k_pool,
                v_pool,
                dev_page_table,
                ..
            } => k_pool.byte_len() + v_pool.byte_len() + dev_page_table.byte_len(),
            Self::TurboQuantGpu {
                k_packed,
                v_packed,
                meta,
                sink_k,
                sink_v,
                ..
            } => k_packed.byte_len() + v_packed.byte_len() + meta.byte_len() + sink_k.byte_len() + sink_v.byte_len(),
            Self::KiviQ4Gpu {
                k_packed,
                v_packed,
                k_grp_meta,
                v_tok_meta,
                exact_kv,
                ..
            } => k_packed.byte_len() + v_packed.byte_len() + k_grp_meta.byte_len() + v_tok_meta.byte_len() + exact_kv.byte_len(),
        }
    }

    /// Append new keys & values `[B, H_kv, T_new, D]` into the cache.
    pub fn append(&mut self, new_k: &Tensor, new_v: &Tensor) -> Result<()> {
        let dims = new_k.dims();
        let t_new = dims[2];
        match self {
            Self::Concat { k, v } => {
                let (nk, nv) = match (k.take(), v.take()) {
                    (Some(ok), Some(ov)) => (
                        Tensor::cat(&[ok, new_k.clone()], 2)?,
                        Tensor::cat(&[ov, new_v.clone()], 2)?,
                    ),
                    _ => (new_k.clone(), new_v.clone()),
                };
                *k = Some(nk);
                *v = Some(nv);
                Ok(())
            }
            Self::PreallocFlash {
                k,
                v,
                b,
                h_kv,
                d,
                capacity,
                seq_len,
            } => {
                if *seq_len + t_new > *capacity {
                    return Err(TensorError::InvalidArg(format!(
                        "PreallocFlashKvCache overflow: {} + {} > {}",
                        *seq_len, t_new, *capacity
                    )));
                }
                kv_ops::kv_scatter_write(new_k, k, *b, *h_kv, t_new, *d, *capacity, *seq_len, 0, false)?;
                kv_ops::kv_scatter_write(new_v, v, *b, *h_kv, t_new, *d, *capacity, *seq_len, 0, false)?;
                *seq_len += t_new;
                Ok(())
            }
            Self::SlidingSink {
                k,
                v,
                b,
                h_kv,
                d,
                sink_len,
                capacity,
                logical_len,
            } => {
                kv_ops::kv_scatter_write(
                    new_k,
                    k,
                    *b,
                    *h_kv,
                    t_new,
                    *d,
                    *capacity,
                    *logical_len,
                    *sink_len,
                    true,
                )?;
                kv_ops::kv_scatter_write(
                    new_v,
                    v,
                    *b,
                    *h_kv,
                    t_new,
                    *d,
                    *capacity,
                    *logical_len,
                    *sink_len,
                    true,
                )?;
                *logical_len += t_new;
                Ok(())
            }
            Self::QuantizedInt8 {
                k_q,
                k_scales,
                v_q,
                v_scales,
                b,
                h_kv,
                d,
                capacity,
                seq_len,
            } => {
                if *seq_len + t_new > *capacity {
                    return Err(TensorError::InvalidArg(format!(
                        "QuantizedInt8KvCache overflow: {} + {} > {}",
                        *seq_len, t_new, *capacity
                    )));
                }
                kv_ops::kv_quant_int8_write(new_k, k_q, k_scales, *b, *h_kv, t_new, *d, *capacity, *seq_len)?;
                kv_ops::kv_quant_int8_write(new_v, v_q, v_scales, *b, *h_kv, t_new, *d, *capacity, *seq_len)?;
                *seq_len += t_new;
                Ok(())
            }
            Self::Paged {
                k_pool,
                v_pool,
                allocator,
                host_page_table,
                dev_page_table,
                table_dirty,
                b,
                h_kv,
                d,
                block_size,
                max_blocks,
                seq_len,
                device,
            } => {
                let old_blocks = (*seq_len).div_ceil(*block_size);
                let new_blocks = (*seq_len + t_new).div_ceil(*block_size);
                if new_blocks > *max_blocks {
                    return Err(TensorError::InvalidArg(format!(
                        "PagedKvCache overflow: need {new_blocks} blocks > max {max_blocks}"
                    )));
                }
                for blk in old_blocks..new_blocks {
                    for bi in 0..*b {
                        let phys = allocator.alloc()?;
                        host_page_table[bi * *max_blocks + blk] = phys;
                        *table_dirty = true;
                    }
                }
                if *table_dirty {
                    *dev_page_table = DeviceU32Buf::from_slice(host_page_table, device);
                    *table_dirty = false;
                }
                kv_ops::paged_kv_write(
                    new_k,
                    dev_page_table,
                    k_pool,
                    *b,
                    *h_kv,
                    t_new,
                    *d,
                    *block_size,
                    *max_blocks,
                    *seq_len,
                )?;
                kv_ops::paged_kv_write(
                    new_v,
                    dev_page_table,
                    v_pool,
                    *b,
                    *h_kv,
                    t_new,
                    *d,
                    *block_size,
                    *max_blocks,
                    *seq_len,
                )?;
                *seq_len += t_new;
                Ok(())
            }
            Self::H2oInt8 {
                k_q,
                k_scales,
                v_q,
                v_scales,
                b,
                h_kv,
                d,
                sink_len,
                heavy_len,
                recent_len,
                capacity,
                logical_len,
                slot_scores,
                slot_pos,
                recent_cursor,
                evictions,
            } => {
                // Fast prefill path when incoming tokens fit inside free capacity
                if *logical_len + t_new <= *capacity {
                    kv_ops::kv_quant_int8_write(
                        new_k, k_q, k_scales, *b, *h_kv, t_new, *d, *capacity, *logical_len,
                    )?;
                    kv_ops::kv_quant_int8_write(
                        new_v, v_q, v_scales, *b, *h_kv, t_new, *d, *capacity, *logical_len,
                    )?;
                    for i in 0..t_new {
                        let slot = *logical_len + i;
                        slot_pos[slot] = slot;
                        if slot >= *sink_len {
                            // Initial importance seeded cleanly (later boosted by heavy-hitter hits)
                            slot_scores[slot] = 1.0 + 0.01 * (slot as f32);
                        }
                    }
                    *logical_len += t_new;
                    return Ok(());
                }

                // Steady-state O(1) H2O Heavy-Hitter + Exact Recent-Ring Eviction!
                // Layout:
                //   [0 .. sink_len)                   -> Attention Sinks (never evicted)
                //   [sink_len .. sink_len+heavy_len)  -> Heavy-Hitter Bank (high-salience distant tokens)
                //   [sink_len+heavy_len .. capacity)  -> Exact Recent Ring (ALWAYS holds latest `recent_len` tokens!)
                let heavy_start = *sink_len;
                let recent_start = (*sink_len + *heavy_len).min(*capacity);
                for s in slot_scores.iter_mut().skip(heavy_start) {
                    *s *= 0.985;
                }

                // Handle token-by-token eviction (for t_new == 1 decode or overflow prefill)
                for step in 0..t_new {
                    let k_tok = if t_new == 1 {
                        new_k.clone()
                    } else {
                        new_k.slice(2, step, 1)?
                    };
                    let v_tok = if t_new == 1 {
                        new_v.clone()
                    } else {
                        new_v.slice(2, step, 1)?
                    };

                    let pos = *logical_len;
                    let target_slot = if *logical_len < *capacity {
                        *logical_len
                    } else {
                        *evictions += 1;
                        if *recent_len > 0 && recent_start < *capacity {
                            // ALWAYS write the newest token into the exact oldest recent-ring slot so
                            // the last `recent_len` tokens are 100% preserved (never evicted prematurely)!
                            let cand_recent = recent_start + (*recent_cursor % *recent_len);
                            *recent_cursor = recent_cursor.wrapping_add(1);
                            cand_recent
                        } else {
                            let mut weakest_heavy = heavy_start;
                            let mut min_heavy_score = f32::INFINITY;
                            for idx in heavy_start..recent_start {
                                if slot_scores[idx] < min_heavy_score {
                                    min_heavy_score = slot_scores[idx];
                                    weakest_heavy = idx;
                                }
                            }
                            weakest_heavy.min(*capacity - 1)
                        }
                    };

                    kv_ops::kv_quant_int8_write(
                        &k_tok, k_q, k_scales, *b, *h_kv, 1, *d, *capacity, target_slot,
                    )?;
                    kv_ops::kv_quant_int8_write(
                        &v_tok, v_q, v_scales, *b, *h_kv, 1, *d, *capacity, target_slot,
                    )?;

                    slot_pos[target_slot] = pos;
                    if target_slot >= *sink_len {
                        slot_scores[target_slot] = 1.0 + 0.01 * (pos as f32);
                    }
                    *logical_len += 1;
                }
                Ok(())
            }
            Self::KiviQ4(l) => l.append(new_k, new_v),
            Self::TurboQuantQjl(l) => l.append(new_k, new_v),
            Self::BasinQuest(l) => l.append(new_k, new_v),
            Self::DuoAttention(l) => l.append(new_k, new_v),
            Self::TurboQuantGpu {
                k_packed,
                v_packed,
                meta,
                sink_k,
                sink_v,
                b,
                h_kv,
                d,
                capacity,
                seq_len,
                sink_len,
                stream_win,
                recent_fp_len,
                retrieval_mask_bits,
            } => {
                if *seq_len + t_new > *capacity && *retrieval_mask_bits != 0 {
                    return Err(TensorError::InvalidArg(format!(
                        "TurboQuantGpu overflow: {} + {} > {}",
                        *seq_len, t_new, *capacity
                    )));
                }
                kv_ops::kv_turboquant_write(
                    new_k,
                    new_v,
                    k_packed,
                    v_packed,
                    meta,
                    sink_k,
                    sink_v,
                    *b,
                    *h_kv,
                    t_new,
                    *d,
                    *capacity,
                    *seq_len,
                    *sink_len,
                    *stream_win,
                    *recent_fp_len,
                    *retrieval_mask_bits,
                )?;
                *seq_len += t_new;
                Ok(())
            }
            Self::KiviQ4Gpu {
                k_packed,
                v_packed,
                k_grp_meta,
                v_tok_meta,
                exact_kv,
                b,
                h_kv,
                d,
                capacity,
                max_groups,
                group_size,
                sink_len,
                exact_cap,
                seq_len,
                n_groups,
                device,
                ..
            } => {
                if *seq_len + t_new > *capacity {
                    return Err(TensorError::InvalidArg(format!(
                        "KiviQ4Gpu overflow: {} + {} > {}",
                        *seq_len, t_new, *capacity
                    )));
                }
                let mut src_pos = 0usize;
                if *seq_len < *sink_len && src_pos < t_new {
                    let take = (*sink_len - *seq_len).min(t_new - src_pos);
                    kv_ops::kv_kivi_write_residual(
                        new_k, new_v, exact_kv, *b, *h_kv, t_new, *d, *exact_cap, src_pos, *seq_len, take,
                    )?;
                    *seq_len += take;
                    src_pos += take;
                }
                let mut res_len = seq_len.saturating_sub(*sink_len + *n_groups * *group_size);
                if res_len > 0 && src_pos < t_new {
                    let need = (*group_size - res_len).min(t_new - src_pos);
                    kv_ops::kv_kivi_write_residual(
                        new_k, new_v, exact_kv, *b, *h_kv, t_new, *d, *exact_cap, src_pos, *sink_len + res_len, need,
                    )?;
                    *seq_len += need;
                    src_pos += need;
                    res_len += need;
                    if res_len == *group_size {
                        kv_ops::kv_kivi_quantize_exact_group(
                            device, exact_kv, k_packed, v_packed, k_grp_meta, v_tok_meta,
                            *b, *h_kv, *exact_cap, *d, *capacity, *max_groups, *group_size, *sink_len, *n_groups,
                        )?;
                        *n_groups += 1;
                        res_len = 0;
                    }
                }
                let rem = t_new - src_pos;
                if res_len == 0 && rem >= *group_size {
                    let full_g = rem / *group_size;
                    kv_ops::kv_kivi_quantize_src_groups(
                        new_k, new_v, k_packed, v_packed, k_grp_meta, v_tok_meta,
                        *b, *h_kv, t_new, *d, *capacity, *max_groups, *group_size, src_pos, *n_groups, full_g,
                    )?;
                    *n_groups += full_g;
                    let consumed = full_g * *group_size;
                    *seq_len += consumed;
                    src_pos += consumed;
                }
                let tail = t_new - src_pos;
                if tail > 0 {
                    let cur_res = seq_len.saturating_sub(*sink_len + *n_groups * *group_size);
                    kv_ops::kv_kivi_write_residual(
                        new_k, new_v, exact_kv, *b, *h_kv, t_new, *d, *exact_cap, src_pos, *sink_len + cur_res, tail,
                    )?;
                    *seq_len += tail;
                }
                Ok(())
            }
        }
    }

    /// Execute single-token decode attention `q: [B, H_q, 1, D]` directly against this KV cache
    /// using its specialized fused Flash-Decode kernel!
    pub fn decode_attend(&self, q: &Tensor, h_q: usize, scale: f32) -> Result<Tensor> {
        match self {
            Self::Concat { k, v } => {
                let k = k.as_ref().expect("concat cache populated");
                let v = v.as_ref().expect("concat cache populated");
                let h_kv = k.dims()[1];
                let n_rep = h_q / h_kv;
                let k_exp = k.repeat_kv(n_rep)?;
                let v_exp = v.repeat_kv(n_rep)?;
                let scores = q.matmul_t(&k_exp)?.scale(scale)?;
                let probs = scores.softmax_last()?;
                probs.matmul(&v_exp)
            }
            Self::PreallocFlash {
                k,
                v,
                b,
                h_kv,
                d,
                capacity,
                seq_len,
            } => kv_ops::flash_decode_attn(q, k, v, *b, h_q, *h_kv, *d, *capacity, *seq_len, scale),
            Self::SlidingSink {
                k,
                v,
                b,
                h_kv,
                d,
                capacity,
                logical_len,
                ..
            } => {
                let valid = (*logical_len).min(*capacity);
                kv_ops::flash_decode_attn(q, k, v, *b, h_q, *h_kv, *d, *capacity, valid, scale)
            }
            Self::QuantizedInt8 {
                k_q,
                k_scales,
                v_q,
                v_scales,
                b,
                h_kv,
                d,
                capacity,
                seq_len,
            } => kv_ops::flash_decode_attn_int8(
                q, k_q, k_scales, v_q, v_scales, *b, h_q, *h_kv, *d, *capacity, *seq_len, scale,
            ),
            Self::Paged {
                k_pool,
                v_pool,
                dev_page_table,
                b,
                h_kv,
                d,
                block_size,
                max_blocks,
                seq_len,
                ..
            } => kv_ops::flash_decode_attn_paged(
                q,
                k_pool,
                v_pool,
                dev_page_table,
                *b,
                h_q,
                *h_kv,
                *d,
                *block_size,
                *max_blocks,
                *seq_len,
                scale,
            ),
            Self::H2oInt8 {
                k_q,
                k_scales,
                v_q,
                v_scales,
                b,
                h_kv,
                d,
                capacity,
                logical_len,
                ..
            } => {
                let valid = (*logical_len).min(*capacity);
                kv_ops::flash_decode_attn_int8(
                    q, k_q, k_scales, v_q, v_scales, *b, h_q, *h_kv, *d, *capacity, valid, scale,
                )
            }
            Self::KiviQ4(l) => l.decode_attend(q, h_q, scale),
            Self::TurboQuantQjl(l) => l.decode_attend(q, h_q, scale),
            Self::BasinQuest(l) => l.decode_attend(q, h_q, scale),
            Self::DuoAttention(l) => l.decode_attend(q, h_q, scale),
            Self::TurboQuantGpu {
                k_packed,
                v_packed,
                meta,
                sink_k,
                sink_v,
                b,
                h_kv,
                d,
                capacity,
                seq_len,
                sink_len,
                stream_win,
                recent_fp_len,
                retrieval_mask_bits,
            } => kv_ops::flash_decode_attn_turboquant(
                q,
                k_packed,
                v_packed,
                meta,
                sink_k,
                sink_v,
                *b,
                h_q,
                *h_kv,
                *d,
                *capacity,
                *seq_len,
                *sink_len,
                *stream_win,
                *recent_fp_len,
                *retrieval_mask_bits,
                scale,
            ),
            Self::KiviQ4Gpu {
                k_packed,
                v_packed,
                k_grp_meta,
                v_tok_meta,
                exact_kv,
                b,
                h_kv,
                d,
                capacity,
                max_groups,
                group_size,
                sink_len,
                exact_cap,
                seq_len,
                n_groups,
                stream_win,
                retrieval_mask_bits,
                ..
            } => {
                let n_sink = (*seq_len).min(*sink_len);
                let res_len = seq_len.saturating_sub(*sink_len + *n_groups * *group_size);
                let n_exact = n_sink + res_len;
                let stream_groups = if *stream_win == 0 {
                    0
                } else {
                    (*stream_win + *group_size - 1) / *group_size
                };
                kv_ops::flash_decode_attn_kivi_q4(
                    q,
                    k_packed,
                    v_packed,
                    k_grp_meta,
                    v_tok_meta,
                    exact_kv,
                    *b,
                    h_q,
                    *h_kv,
                    *d,
                    *capacity,
                    *max_groups,
                    *group_size,
                    *n_groups,
                    *exact_cap,
                    n_exact,
                    *retrieval_mask_bits,
                    stream_groups,
                    scale,
                )
            }
        }
    }

    /// Batched causal suffix prefill on a NON-EMPTY smart KV cache (`t_q > 1`, `pos_offset > 0`).
    ///
    /// Expects `q: [B, H_q, T_q, D]`, `k: [B, H_kv, T_q, D]`, `v: [B, H_kv, T_q, D]` already
    /// projected in a single batched GEMM and RoPE'd at `pos_offset`.
    /// Appends each suffix position causally and executes the cache's fused Flash-Decode kernel
    /// on GPU without CPU readback, preserving bit-exact equivalence with step-by-step decoding
    /// across ALL cache variants (including ring-buffered `TurboQuantGpu`, `H2oInt8`, `SlidingSink`,
    /// `KiviQ4`, `BasinQuest`, and `DuoAttention`) while cutting linear/FFN weight reads by `T_q×`.
    pub fn append_and_attend_chunk(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        h_q: usize,
        scale: f32,
    ) -> Result<Tensor> {
        let t_q = q.dims()[2];
        let mut outs = Vec::with_capacity(t_q);
        for j in 0..t_q {
            let q_j = q.slice(2, j, 1)?;
            let k_j = k.slice(2, j, 1)?;
            let v_j = v.slice(2, j, 1)?;
            self.append(&k_j, &v_j)?;
            outs.push(self.decode_attend(&q_j, h_q, scale)?);
        }
        Tensor::cat(&outs, 2)
    }

    /// Deep-fork this layer's KV state directly on device (fast GPU-to-GPU DMA for Shared Prefix Pools).
    pub fn fork_prefix(&self, device: &Device) -> Result<Self> {
        match self {
            Self::PreallocFlash {
                k,
                v,
                b,
                h_kv,
                d,
                capacity,
                seq_len,
            } => Ok(Self::PreallocFlash {
                k: k.clone_device(device)?,
                v: v.clone_device(device)?,
                b: *b,
                h_kv: *h_kv,
                d: *d,
                capacity: *capacity,
                seq_len: *seq_len,
            }),
            Self::QuantizedInt8 {
                k_q,
                k_scales,
                v_q,
                v_scales,
                b,
                h_kv,
                d,
                capacity,
                seq_len,
            } => Ok(Self::QuantizedInt8 {
                k_q: k_q.clone_device(device)?,
                k_scales: k_scales.clone_device(device)?,
                v_q: v_q.clone_device(device)?,
                v_scales: v_scales.clone_device(device)?,
                b: *b,
                h_kv: *h_kv,
                d: *d,
                capacity: *capacity,
                seq_len: *seq_len,
            }),
            Self::Concat { k, v } => Ok(Self::Concat {
                k: k.clone(),
                v: v.clone(),
            }),
            Self::KiviQ4(l) => Ok(Self::KiviQ4(l.clone())),
            Self::TurboQuantQjl(l) => Ok(Self::TurboQuantQjl(l.clone())),
            Self::BasinQuest(l) => Ok(Self::BasinQuest(l.clone())),
            Self::DuoAttention(l) => Ok(Self::DuoAttention(l.clone())),
            Self::TurboQuantGpu {
                k_packed,
                v_packed,
                meta,
                sink_k,
                sink_v,
                b,
                h_kv,
                d,
                capacity,
                seq_len,
                sink_len,
                stream_win,
                recent_fp_len,
                retrieval_mask_bits,
            } => Ok(Self::TurboQuantGpu {
                k_packed: k_packed.clone_device(device)?,
                v_packed: v_packed.clone_device(device)?,
                meta: meta.clone_device(device)?,
                sink_k: sink_k.clone_device(device)?,
                sink_v: sink_v.clone_device(device)?,
                b: *b,
                h_kv: *h_kv,
                d: *d,
                capacity: *capacity,
                seq_len: *seq_len,
                sink_len: *sink_len,
                stream_win: *stream_win,
                recent_fp_len: *recent_fp_len,
                retrieval_mask_bits: *retrieval_mask_bits,
            }),
            Self::KiviQ4Gpu {
                k_packed,
                v_packed,
                k_grp_meta,
                v_tok_meta,
                exact_kv,
                b,
                h_kv,
                d,
                capacity,
                max_groups,
                group_size,
                sink_len,
                exact_cap,
                seq_len,
                n_groups,
                stream_win,
                retrieval_mask_bits,
                ..
            } => Ok(Self::KiviQ4Gpu {
                k_packed: k_packed.clone_device(device)?,
                v_packed: v_packed.clone_device(device)?,
                k_grp_meta: k_grp_meta.clone_device(device)?,
                v_tok_meta: v_tok_meta.clone_device(device)?,
                exact_kv: exact_kv.clone_device(device)?,
                b: *b,
                h_kv: *h_kv,
                d: *d,
                capacity: *capacity,
                max_groups: *max_groups,
                group_size: *group_size,
                sink_len: *sink_len,
                exact_cap: *exact_cap,
                seq_len: *seq_len,
                n_groups: *n_groups,
                stream_win: *stream_win,
                retrieval_mask_bits: *retrieval_mask_bits,
                device: device.clone(),
            }),
            _ => Err(TensorError::InvalidArg(
                "fork_prefix currently supports PreallocFlash, QuantizedInt8, Concat, and SOTA KV caches".into(),
            )),
        }
    }

    /// Evict this layer's KV state from GPU VRAM into lossless CPU host RAM (Idle-Agent Paging).
    pub fn swap_out_to_ram(&self, device: &Device) -> Result<SwappedLayerKv> {
        match self {
            Self::PreallocFlash {
                k,
                v,
                b,
                h_kv,
                d,
                capacity,
                seq_len,
            } => {
                // Compact to live [0..seq_len] per (b, h_kv) so idle host RAM scales with seq_len, not capacity!
                let full_k = k.to_host_vec(device)?;
                let full_v = v.to_host_vec(device)?;
                let bh = *b * *h_kv;
                let row_live = *seq_len * *d;
                let row_cap = *capacity * *d;
                let mut ck = Vec::with_capacity(bh * row_live);
                let mut cv = Vec::with_capacity(bh * row_live);
                for i in 0..bh {
                    let s0 = i * row_cap;
                    ck.extend_from_slice(&full_k[s0..s0 + row_live]);
                    cv.extend_from_slice(&full_v[s0..s0 + row_live]);
                }
                Ok(SwappedLayerKv::PreallocFlash {
                    k: ck,
                    v: cv,
                    b: *b,
                    h_kv: *h_kv,
                    d: *d,
                    capacity: *capacity,
                    seq_len: *seq_len,
                })
            }
            Self::QuantizedInt8 {
                k_q,
                k_scales,
                v_q,
                v_scales,
                b,
                h_kv,
                d,
                capacity,
                seq_len,
            } => {
                let full_kq = k_q.to_host_vec(device)?;
                let full_ks = k_scales.to_host_vec(device)?;
                let full_vq = v_q.to_host_vec(device)?;
                let full_vs = v_scales.to_host_vec(device)?;
                let bh = *b * *h_kv;
                let d4 = *d / 4;
                let mut ckq = Vec::with_capacity(bh * *seq_len * d4);
                let mut cks = Vec::with_capacity(bh * *seq_len);
                let mut cvq = Vec::with_capacity(bh * *seq_len * d4);
                let mut cvs = Vec::with_capacity(bh * *seq_len);
                for i in 0..bh {
                    let q0 = i * *capacity * d4;
                    let s0 = i * *capacity;
                    ckq.extend_from_slice(&full_kq[q0..q0 + *seq_len * d4]);
                    cvq.extend_from_slice(&full_vq[q0..q0 + *seq_len * d4]);
                    cks.extend_from_slice(&full_ks[s0..s0 + *seq_len]);
                    cvs.extend_from_slice(&full_vs[s0..s0 + *seq_len]);
                }
                Ok(SwappedLayerKv::QuantizedInt8 {
                    k_q: ckq,
                    k_scales: cks,
                    v_q: cvq,
                    v_scales: cvs,
                    b: *b,
                    h_kv: *h_kv,
                    d: *d,
                    capacity: *capacity,
                    seq_len: *seq_len,
                })
            }
            Self::TurboQuantGpu {
                k_packed,
                v_packed,
                meta,
                sink_k,
                sink_v,
                b,
                h_kv,
                d,
                capacity,
                seq_len,
                sink_len,
                stream_win,
                recent_fp_len,
                retrieval_mask_bits,
            } => {
                // Sparse Duo-aware compaction: retrieval heads keep 0..seq_len, streaming heads keep 0..min(seq_len, sink+stream_win)!
                let full_kp = k_packed.to_host_vec(device)?;
                let full_vp = v_packed.to_host_vec(device)?;
                let full_m = meta.to_host_vec(device)?;
                let d8 = *d / 8;
                let stream_cap = *sink_len + *stream_win;
                let mut ckp = Vec::new();
                let mut cvp = Vec::new();
                let mut cm = Vec::new();
                for bi in 0..*b {
                    for h in 0..*h_kv {
                        let bh_kv = bi * *h_kv + h;
                        let is_ret = ((*retrieval_mask_bits >> (h & 31)) & 1) != 0;
                        let keep = if is_ret { *seq_len } else { (*seq_len).min(stream_cap) };
                        let s0 = bh_kv * *capacity;
                        ckp.extend_from_slice(&full_kp[s0 * d8..(s0 + keep) * d8]);
                        cvp.extend_from_slice(&full_vp[s0 * d8..(s0 + keep) * d8]);
                        cm.extend_from_slice(&full_m[s0 * 3..(s0 + keep) * 3]);
                    }
                }
                Ok(SwappedLayerKv::TurboQuantGpu {
                    k_packed: ckp,
                    v_packed: cvp,
                    meta: cm,
                    sink_k: sink_k.to_host_vec(device)?,
                    sink_v: sink_v.to_host_vec(device)?,
                    b: *b,
                    h_kv: *h_kv,
                    d: *d,
                    capacity: *capacity,
                    seq_len: *seq_len,
                    sink_len: *sink_len,
                    stream_win: *stream_win,
                    recent_fp_len: *recent_fp_len,
                    retrieval_mask_bits: *retrieval_mask_bits,
                })
            }
            Self::BasinQuest(l) => Ok(SwappedLayerKv::BasinQuest(l.clone())),
            Self::KiviQ4Gpu {
                k_packed,
                v_packed,
                k_grp_meta,
                v_tok_meta,
                exact_kv,
                b,
                h_kv,
                d,
                capacity,
                max_groups,
                group_size,
                sink_len,
                exact_cap,
                seq_len,
                n_groups,
                stream_win,
                retrieval_mask_bits,
                ..
            } => {
                // Sparse Duo-aware compaction: retrieval heads keep 0..n_groups,
                // streaming heads keep ONLY [g_start..n_groups], and exact_kv keeps ONLY [0..n_exact]!
                let full_kp = k_packed.to_host_vec(device)?;
                let full_vp = v_packed.to_host_vec(device)?;
                let full_km = k_grp_meta.to_host_vec(device)?;
                let full_vm = v_tok_meta.to_host_vec(device)?;
                let full_ex = exact_kv.to_host_vec(device)?;
                let d8 = *d / 8;
                let gs = *group_size;
                let n_sink = (*seq_len).min(*sink_len);
                let res_len = seq_len.saturating_sub(*sink_len + *n_groups * gs);
                let n_exact = n_sink + res_len;
                let stream_groups = if *stream_win == 0 {
                    *n_groups
                } else {
                    (*stream_win + gs - 1) / gs
                };
                let mut ckp = Vec::new();
                let mut cvp = Vec::new();
                let mut ckm = Vec::new();
                let mut cvm = Vec::new();
                let mut cex = Vec::with_capacity(*b * *h_kv * 2 * n_exact * *d);
                for bi in 0..*b {
                    for h in 0..*h_kv {
                        let bh_kv = bi * *h_kv + h;
                        let is_ret = ((*retrieval_mask_bits >> (h & 31)) & 1) != 0;
                        let g_start = if is_ret || *stream_win == 0 || *n_groups <= stream_groups {
                            0
                        } else {
                            *n_groups - stream_groups
                        };
                        let t_start = g_start * gs;
                        let t_end = *n_groups * gs;
                        let slot_base = bh_kv * *capacity;
                        ckp.extend_from_slice(&full_kp[(slot_base + t_start) * d8..(slot_base + t_end) * d8]);
                        cvp.extend_from_slice(&full_vp[(slot_base + t_start) * d8..(slot_base + t_end) * d8]);
                        cvm.extend_from_slice(&full_vm[(slot_base + t_start) * 2..(slot_base + t_end) * 2]);
                        let m_base = bh_kv * *max_groups * 2 * *d;
                        ckm.extend_from_slice(&full_km[m_base + g_start * 2 * *d..m_base + *n_groups * 2 * *d]);
                        let ek_base = (bh_kv * 2) * *exact_cap * *d;
                        let ev_base = (bh_kv * 2 + 1) * *exact_cap * *d;
                        cex.extend_from_slice(&full_ex[ek_base..ek_base + n_exact * *d]);
                        cex.extend_from_slice(&full_ex[ev_base..ev_base + n_exact * *d]);
                    }
                }
                Ok(SwappedLayerKv::KiviQ4Gpu {
                    k_packed: ckp,
                    v_packed: cvp,
                    k_grp_meta: ckm,
                    v_tok_meta: cvm,
                    exact_kv: cex,
                    b: *b,
                    h_kv: *h_kv,
                    d: *d,
                    capacity: *capacity,
                    max_groups: *max_groups,
                    group_size: *group_size,
                    sink_len: *sink_len,
                    exact_cap: *exact_cap,
                    seq_len: *seq_len,
                    n_groups: *n_groups,
                    stream_win: *stream_win,
                    retrieval_mask_bits: *retrieval_mask_bits,
                })
            }
            _ => Err(TensorError::InvalidArg(
                "swap_out_to_ram supports PreallocFlash, QuantizedInt8, TurboQuantGpu, and BasinQuest caches".into(),
            )),
        }
    }

    /// Restore a swapped-out CPU RAM KV layer back into GPU VRAM bit-exactly!
    pub fn swap_in_from_ram(snap: &SwappedLayerKv, device: &Device) -> Result<Self> {
        match snap {
            SwappedLayerKv::PreallocFlash {
                k,
                v,
                b,
                h_kv,
                d,
                capacity,
                seq_len,
            } => {
                let bh = *b * *h_kv;
                let row_live = *seq_len * *d;
                let row_cap = *capacity * *d;
                let mut fk = vec![0.0f32; bh * row_cap];
                let mut fv = vec![0.0f32; bh * row_cap];
                for i in 0..bh {
                    let s0 = i * row_live;
                    let d0 = i * row_cap;
                    fk[d0..d0 + row_live].copy_from_slice(&k[s0..s0 + row_live]);
                    fv[d0..d0 + row_live].copy_from_slice(&v[s0..s0 + row_live]);
                }
                Ok(Self::PreallocFlash {
                    k: DeviceF32Buf::from_slice(&fk, device),
                    v: DeviceF32Buf::from_slice(&fv, device),
                    b: *b,
                    h_kv: *h_kv,
                    d: *d,
                    capacity: *capacity,
                    seq_len: *seq_len,
                })
            }
            SwappedLayerKv::QuantizedInt8 {
                k_q,
                k_scales,
                v_q,
                v_scales,
                b,
                h_kv,
                d,
                capacity,
                seq_len,
            } => {
                let bh = *b * *h_kv;
                let d4 = *d / 4;
                let mut fkq = vec![0u32; bh * *capacity * d4];
                let mut fks = vec![0.0f32; bh * *capacity];
                let mut fvq = vec![0u32; bh * *capacity * d4];
                let mut fvs = vec![0.0f32; bh * *capacity];
                for i in 0..bh {
                    let qs = i * *seq_len * d4;
                    let qd = i * *capacity * d4;
                    let ss = i * *seq_len;
                    let sd = i * *capacity;
                    fkq[qd..qd + *seq_len * d4].copy_from_slice(&k_q[qs..qs + *seq_len * d4]);
                    fvq[qd..qd + *seq_len * d4].copy_from_slice(&v_q[qs..qs + *seq_len * d4]);
                    fks[sd..sd + *seq_len].copy_from_slice(&k_scales[ss..ss + *seq_len]);
                    fvs[sd..sd + *seq_len].copy_from_slice(&v_scales[ss..ss + *seq_len]);
                }
                Ok(Self::QuantizedInt8 {
                    k_q: DeviceU32Buf::from_slice(&fkq, device),
                    k_scales: DeviceF32Buf::from_slice(&fks, device),
                    v_q: DeviceU32Buf::from_slice(&fvq, device),
                    v_scales: DeviceF32Buf::from_slice(&fvs, device),
                    b: *b,
                    h_kv: *h_kv,
                    d: *d,
                    capacity: *capacity,
                    seq_len: *seq_len,
                })
            }
            SwappedLayerKv::TurboQuantGpu {
                k_packed,
                v_packed,
                meta,
                sink_k,
                sink_v,
                b,
                h_kv,
                d,
                capacity,
                seq_len,
                sink_len,
                stream_win,
                recent_fp_len,
                retrieval_mask_bits,
            } => {
                let d8 = *d / 8;
                let slots = *b * *h_kv * *capacity;
                let stream_cap = *sink_len + *stream_win;
                let mut fkp = vec![0u32; slots * d8];
                let mut fvp = vec![0u32; slots * d8];
                let mut fm = vec![0.0f32; slots * 3];
                let mut cur = 0usize;
                for bi in 0..*b {
                    for h in 0..*h_kv {
                        let bh_kv = bi * *h_kv + h;
                        let is_ret = ((*retrieval_mask_bits >> (h & 31)) & 1) != 0;
                        let keep = if is_ret { *seq_len } else { (*seq_len).min(stream_cap) };
                        let d0 = bh_kv * *capacity;
                        fkp[d0 * d8..(d0 + keep) * d8].copy_from_slice(&k_packed[cur * d8..(cur + keep) * d8]);
                        fvp[d0 * d8..(d0 + keep) * d8].copy_from_slice(&v_packed[cur * d8..(cur + keep) * d8]);
                        fm[d0 * 3..(d0 + keep) * 3].copy_from_slice(&meta[cur * 3..(cur + keep) * 3]);
                        cur += keep;
                    }
                }
                Ok(Self::TurboQuantGpu {
                    k_packed: DeviceU32Buf::from_slice(&fkp, device),
                    v_packed: DeviceU32Buf::from_slice(&fvp, device),
                    meta: DeviceF32Buf::from_slice(&fm, device),
                    sink_k: DeviceF32Buf::from_slice(sink_k, device),
                    sink_v: DeviceF32Buf::from_slice(sink_v, device),
                    b: *b,
                    h_kv: *h_kv,
                    d: *d,
                    capacity: *capacity,
                    seq_len: *seq_len,
                    sink_len: *sink_len,
                    stream_win: *stream_win,
                    recent_fp_len: *recent_fp_len,
                    retrieval_mask_bits: *retrieval_mask_bits,
                })
            }
            SwappedLayerKv::BasinQuest(l) => Ok(Self::BasinQuest(l.clone())),
            SwappedLayerKv::KiviQ4Gpu {
                k_packed,
                v_packed,
                k_grp_meta,
                v_tok_meta,
                exact_kv,
                b,
                h_kv,
                d,
                capacity,
                max_groups,
                group_size,
                sink_len,
                exact_cap,
                seq_len,
                n_groups,
                stream_win,
                retrieval_mask_bits,
            } => {
                let d8 = *d / 8;
                let gs = *group_size;
                let slots = *b * *h_kv * *capacity;
                let n_sink = (*seq_len).min(*sink_len);
                let res_len = seq_len.saturating_sub(*sink_len + *n_groups * gs);
                let n_exact = n_sink + res_len;
                let stream_groups = if *stream_win == 0 {
                    *n_groups
                } else {
                    (*stream_win + gs - 1) / gs
                };
                let mut fkp = vec![0u32; slots * d8];
                let mut fvp = vec![0u32; slots * d8];
                let mut fkm = vec![0.0f32; *b * *h_kv * *max_groups * 2 * *d];
                let mut fvm = vec![0.0f32; slots * 2];
                let mut fex = vec![0.0f32; *b * *h_kv * 2 * *exact_cap * *d];
                let mut p_cur = 0usize;
                let mut vm_cur = 0usize;
                let mut km_cur = 0usize;
                let mut ex_cur = 0usize;
                for bi in 0..*b {
                    for h in 0..*h_kv {
                        let bh_kv = bi * *h_kv + h;
                        let is_ret = ((*retrieval_mask_bits >> (h & 31)) & 1) != 0;
                        let g_start = if is_ret || *stream_win == 0 || *n_groups <= stream_groups {
                            0
                        } else {
                            *n_groups - stream_groups
                        };
                        let t_start = g_start * gs;
                        let t_end = *n_groups * gs;
                        let n_tok = t_end - t_start;
                        let n_g = *n_groups - g_start;
                        let slot_base = bh_kv * *capacity;
                        let p_len = n_tok * d8;
                        fkp[(slot_base + t_start) * d8..(slot_base + t_end) * d8]
                            .copy_from_slice(&k_packed[p_cur..p_cur + p_len]);
                        fvp[(slot_base + t_start) * d8..(slot_base + t_end) * d8]
                            .copy_from_slice(&v_packed[p_cur..p_cur + p_len]);
                        p_cur += p_len;
                        let vm_len = n_tok * 2;
                        fvm[(slot_base + t_start) * 2..(slot_base + t_end) * 2]
                            .copy_from_slice(&v_tok_meta[vm_cur..vm_cur + vm_len]);
                        vm_cur += vm_len;
                        let km_len = n_g * 2 * *d;
                        let m_base = bh_kv * *max_groups * 2 * *d;
                        fkm[m_base + g_start * 2 * *d..m_base + *n_groups * 2 * *d]
                            .copy_from_slice(&k_grp_meta[km_cur..km_cur + km_len]);
                        km_cur += km_len;
                        let ex_len = n_exact * *d;
                        let ek_base = (bh_kv * 2) * *exact_cap * *d;
                        let ev_base = (bh_kv * 2 + 1) * *exact_cap * *d;
                        fex[ek_base..ek_base + ex_len].copy_from_slice(&exact_kv[ex_cur..ex_cur + ex_len]);
                        ex_cur += ex_len;
                        fex[ev_base..ev_base + ex_len].copy_from_slice(&exact_kv[ex_cur..ex_cur + ex_len]);
                        ex_cur += ex_len;
                    }
                }
                Ok(Self::KiviQ4Gpu {
                    k_packed: DeviceU32Buf::from_slice(&fkp, device),
                    v_packed: DeviceU32Buf::from_slice(&fvp, device),
                    k_grp_meta: DeviceF32Buf::from_slice(&fkm, device),
                    v_tok_meta: DeviceF32Buf::from_slice(&fvm, device),
                    exact_kv: DeviceF32Buf::from_slice(&fex, device),
                    b: *b,
                    h_kv: *h_kv,
                    d: *d,
                    capacity: *capacity,
                    max_groups: *max_groups,
                    group_size: *group_size,
                    sink_len: *sink_len,
                    exact_cap: *exact_cap,
                    seq_len: *seq_len,
                    n_groups: *n_groups,
                    stream_win: *stream_win,
                    retrieval_mask_bits: *retrieval_mask_bits,
                    device: device.clone(),
                })
            }
        }
    }
}

/// Host CPU RAM snapshot of a single layer's KV cache (for zero-VRAM idle-agent paging).
#[derive(Debug, Clone)]
pub enum SwappedLayerKv {
    PreallocFlash {
        k: Vec<f32>,
        v: Vec<f32>,
        b: usize,
        h_kv: usize,
        d: usize,
        capacity: usize,
        seq_len: usize,
    },
    QuantizedInt8 {
        k_q: Vec<u32>,
        k_scales: Vec<f32>,
        v_q: Vec<u32>,
        v_scales: Vec<f32>,
        b: usize,
        h_kv: usize,
        d: usize,
        capacity: usize,
        seq_len: usize,
    },
    TurboQuantGpu {
        k_packed: Vec<u32>,
        v_packed: Vec<u32>,
        meta: Vec<f32>,
        sink_k: Vec<f32>,
        sink_v: Vec<f32>,
        b: usize,
        h_kv: usize,
        d: usize,
        capacity: usize,
        seq_len: usize,
        sink_len: usize,
        stream_win: usize,
        recent_fp_len: usize,
        retrieval_mask_bits: u32,
    },
    BasinQuest(BasinQuestLayer),
    KiviQ4Gpu {
        k_packed: Vec<u32>,
        v_packed: Vec<u32>,
        k_grp_meta: Vec<f32>,
        v_tok_meta: Vec<f32>,
        exact_kv: Vec<f32>,
        b: usize,
        h_kv: usize,
        d: usize,
        capacity: usize,
        max_groups: usize,
        group_size: usize,
        sink_len: usize,
        exact_cap: usize,
        seq_len: usize,
        n_groups: usize,
        stream_win: usize,
        retrieval_mask_bits: u32,
    },
}

impl SwappedLayerKv {
    pub fn ram_bytes(&self) -> usize {
        match self {
            Self::PreallocFlash { k, v, .. } => (k.len() + v.len()) * 4,
            Self::QuantizedInt8 {
                k_q,
                k_scales,
                v_q,
                v_scales,
                ..
            } => (k_q.len() + k_scales.len() + v_q.len() + v_scales.len()) * 4,
            Self::TurboQuantGpu {
                k_packed,
                v_packed,
                meta,
                sink_k,
                sink_v,
                ..
            } => (k_packed.len() + v_packed.len() + meta.len() + sink_k.len() + sink_v.len()) * 4,
            Self::BasinQuest(l) => l.host_ram_bytes() + l.active_vram_bytes(),
            Self::KiviQ4Gpu {
                k_packed,
                v_packed,
                k_grp_meta,
                v_tok_meta,
                exact_kv,
                ..
            } => (k_packed.len() + v_packed.len() + k_grp_meta.len() + v_tok_meta.len() + exact_kv.len()) * 4,
        }
    }
}

/// Full multi-layer CPU RAM snapshot of an idle agent's KV cache (0 bytes GPU VRAM!).
#[derive(Debug, Clone)]
pub struct SwappedKvSnapshot {
    pub kind: KvCacheKind,
    pub layers: Vec<SwappedLayerKv>,
}

impl SwappedKvSnapshot {
    pub fn ram_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.ram_bytes()).sum()
    }
}

/// Multi-layer container of `SmartLayerKvCache`.
#[derive(Debug, Clone)]
pub struct SmartKvCache {
    pub kind: KvCacheKind,
    pub layers: Vec<SmartLayerKvCache>,
}

impl SmartKvCache {
    pub fn new(
        kind: KvCacheKind,
        n_layers: usize,
        batch: usize,
        h_kv: usize,
        head_dim: usize,
        device: &Device,
    ) -> Self {
        let layers = (0..n_layers)
            .map(|_| SmartLayerKvCache::new(kind, batch, h_kv, head_dim, device))
            .collect();
        Self { kind, layers }
    }

    /// Construct a calibrated DuoAttention cache with per-layer, per-KV-head retrieval masks!
    pub fn new_duo_probed(
        sink_len: usize,
        recent_len: usize,
        retrieval_masks: &[Vec<bool>],
        head_dim: usize,
    ) -> Self {
        let h_kv = retrieval_masks.first().map(|m| m.len()).unwrap_or(1);
        let total_ret: usize = retrieval_masks
            .iter()
            .map(|m| m.iter().filter(|&&b| b).count())
            .sum();
        let layers = retrieval_masks
            .iter()
            .map(|mask| {
                SmartLayerKvCache::DuoAttention(DuoAttentionLayer::new_with_mask(
                    h_kv,
                    head_dim,
                    sink_len,
                    recent_len,
                    mask.clone(),
                ))
            })
            .collect();
        Self {
            kind: KvCacheKind::DuoAttention {
                sink_len,
                recent_len,
                retrieval_heads: total_ret,
            },
            layers,
        }
    }

    /// Construct a stacked **DuoAttention + TurboQuant (3-bit Lloyd-Max + 1-bit QJL)** cache:
    /// Calibrated Retrieval Heads archive history at ~3.5 bits/val (WHT + Lloyd-Max + QJL),
    /// while Streaming Heads stay O(1) sink+recent!
    pub fn new_duo_turboquant_probed(
        sink_len: usize,
        recent_len: usize,
        retrieval_masks: &[Vec<bool>],
        head_dim: usize,
    ) -> Self {
        let h_kv = retrieval_masks.first().map(|m| m.len()).unwrap_or(1);
        let layers = retrieval_masks
            .iter()
            .map(|mask| {
                SmartLayerKvCache::TurboQuantQjl(TurboQuantLayer::new_duo_probed(
                    h_kv,
                    head_dim,
                    sink_len,
                    recent_len,
                    mask.clone(),
                ))
            })
            .collect();
        Self {
            kind: KvCacheKind::TurboQuantQjl {
                sink_len,
                recent_len,
            },
            layers,
        }
    }

    /// Construct a **Fused Zero-Readback GPU-Resident `Duo + TurboQuant` (3b+QJL)** cache!
    /// Uses `KV_TURBOQUANT_WRITE` + `FLASH_DECODE_ATTN_TURBOQUANT` directly on GPU VRAM!
    pub fn new_duo_turboquant_gpu(
        capacity: usize,
        sink_len: usize,
        stream_win: usize,
        recent_fp_len: usize,
        retrieval_masks: &[Vec<bool>],
        head_dim: usize,
        device: &Device,
    ) -> Self {
        let h_kv = retrieval_masks.first().map(|m| m.len()).unwrap_or(1);
        let d8 = head_dim / 8;
        let v_words = d8;
        let slots = h_kv * capacity;
        let exact_elems = h_kv * (sink_len + recent_fp_len).max(1) * head_dim;
        let layers = retrieval_masks
            .iter()
            .map(|mask| {
                let mut bits = 0u32;
                for (h, &is_ret) in mask.iter().enumerate() {
                    if is_ret && h < 32 {
                        bits |= 1u32 << h;
                    }
                }
                SmartLayerKvCache::TurboQuantGpu {
                    k_packed: DeviceU32Buf::zeros(slots * d8, device),
                    v_packed: DeviceU32Buf::zeros(slots * v_words, device),
                    meta: DeviceF32Buf::zeros(slots * 3, device),
                    sink_k: DeviceF32Buf::zeros(exact_elems, device),
                    sink_v: DeviceF32Buf::zeros(exact_elems, device),
                    b: 1,
                    h_kv,
                    d: head_dim,
                    capacity,
                    seq_len: 0,
                    sink_len,
                    stream_win,
                    recent_fp_len,
                    retrieval_mask_bits: bits,
                }
            })
            .collect();
        Self {
            kind: KvCacheKind::TurboQuantGpu {
                capacity,
                sink_len,
                stream_win,
                recent_fp_len,
            },
            layers,
        }
    }

    /// Build a fused GPU-native **DuoAttention + KIVI-Q4-GPU** cache with per-layer probed retrieval masks:
    /// Retrieval heads attend over all KIVI-Q4 quantized groups + exact sinks/residual;
    /// Streaming heads attend only over exact sinks/residual + last `stream_win` quantized tokens (`O(1)`).
    pub fn new_duo_kivi_q4_gpu(
        capacity: usize,
        sink_len: usize,
        group_size: usize,
        stream_win: usize,
        retrieval_masks: &[Vec<bool>],
        head_dim: usize,
        device: &Device,
    ) -> Self {
        let h_kv = retrieval_masks.first().map(|m| m.len()).unwrap_or(1);
        let gs = group_size.clamp(8, 64);
        let d8 = head_dim / 8;
        let max_groups = ((capacity.saturating_sub(sink_len) + gs - 1) / gs).max(1);
        let exact_cap = (sink_len + gs).max(1);
        let slots = h_kv * capacity;
        let layers = retrieval_masks
            .iter()
            .map(|mask| {
                let mut bits = 0u32;
                for (h, &is_ret) in mask.iter().enumerate() {
                    if is_ret && h < 32 {
                        bits |= 1u32 << h;
                    }
                }
                SmartLayerKvCache::KiviQ4Gpu {
                    k_packed: DeviceU32Buf::zeros(slots * d8, device),
                    v_packed: DeviceU32Buf::zeros(slots * d8, device),
                    k_grp_meta: DeviceF32Buf::zeros(h_kv * max_groups * 2 * head_dim, device),
                    v_tok_meta: DeviceF32Buf::zeros(slots * 2, device),
                    exact_kv: DeviceF32Buf::zeros(h_kv * 2 * exact_cap * head_dim, device),
                    b: 1,
                    h_kv,
                    d: head_dim,
                    capacity,
                    max_groups,
                    group_size: gs,
                    sink_len,
                    exact_cap,
                    seq_len: 0,
                    n_groups: 0,
                    stream_win,
                    retrieval_mask_bits: bits,
                    device: device.clone(),
                }
            })
            .collect();
        Self {
            kind: KvCacheKind::KiviQ4Gpu {
                capacity,
                sink_len,
                group_size: gs,
            },
            layers,
        }
    }

    /// Fork a pre-populated prefix cache for a new parallel agent slot (bit-exact, GPU-to-GPU DMA!).
    pub fn fork_prefix(&self, device: &Device) -> Result<Self> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            layers.push(l.fork_prefix(device)?);
        }
        Ok(Self {
            kind: self.kind,
            layers,
        })
    }

    /// Swap this entire multi-layer KV cache out of GPU VRAM into CPU RAM (frees 100% of its VRAM!).
    pub fn swap_out_to_ram(&self, device: &Device) -> Result<SwappedKvSnapshot> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            layers.push(l.swap_out_to_ram(device)?);
        }
        Ok(SwappedKvSnapshot {
            kind: self.kind,
            layers,
        })
    }

    /// Swap a paused agent's KV cache back from CPU RAM onto GPU VRAM bit-exactly!
    pub fn swap_in_from_ram(snap: &SwappedKvSnapshot, device: &Device) -> Result<Self> {
        let mut layers = Vec::with_capacity(snap.layers.len());
        for l in &snap.layers {
            layers.push(SmartLayerKvCache::swap_in_from_ram(l, device)?);
        }
        Ok(Self {
            kind: snap.kind,
            layers,
        })
    }

    pub fn seq_len(&self) -> usize {
        self.layers.first().map(|l| l.seq_len()).unwrap_or(0)
    }

    pub fn active_vram_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.active_vram_bytes()).sum()
    }

    pub fn reserved_vram_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.reserved_vram_bytes()).sum()
    }

    /// Host CPU RAM bytes used by offloaded cold pages (e.g. BasinKV WHT-INT4 blocks).
    pub fn host_ram_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                SmartLayerKvCache::BasinQuest(b) => b.host_ram_bytes(),
                _ => 0,
            })
            .sum()
    }

    /// Aggregate `(vram_hot_page_hits, pcie_cold_page_fetches)` for BasinKV / OasisKV caches.
    pub fn basin_page_cache_stats(&self) -> (usize, usize) {
        let mut hits = 0usize;
        let mut fetches = 0usize;
        for l in &self.layers {
            if let SmartLayerKvCache::BasinQuest(b) = l {
                let (h, f) = b.page_cache_stats();
                hits += h;
                fetches += f;
            }
        }
        (hits, fetches)
    }

    /// Configure BasinKV / OasisKV temporal Quest rescoring stride (`1` = exact every step, `4` = strided).
    pub fn set_basin_quest_stride(&mut self, stride: usize) {
        for l in &mut self.layers {
            if let SmartLayerKvCache::BasinQuest(b) = l {
                b.quest_stride = stride.max(1);
            }
        }
    }
}

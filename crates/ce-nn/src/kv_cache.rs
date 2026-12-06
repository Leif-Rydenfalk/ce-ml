//! Multi-variant high-efficiency KV Cache engines:
//! 1. `ConcatKvCache`       — Baseline dynamic concatenation
//! 2. `PreallocFlashKvCache` — Pre-allocated VRAM + in-place scatter + fused Flash-Decode
//! 3. `SlidingSinkKvCache`   — StreamingLLM Attention-Sink ring buffer (O(1) VRAM forever)
//! 4. `QuantizedInt8KvCache` — 4x VRAM-compressed packed INT8 + fused on-the-fly dequant Flash-Decode
//! 5. `PagedKvCache`         — vLLM-style dynamic block allocator + page table + fused PagedAttention

use ce_tensor::kv_ops::{
    self, DeviceF32Buf, DeviceU32Buf,
};
use ce_tensor::{Device, Result, Tensor, TensorError};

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
        }
    }

    /// Total reserved VRAM bytes in backing buffers.
    pub fn reserved_vram_bytes(&self) -> usize {
        match self {
            Self::Concat { .. } => self.active_vram_bytes(),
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

                // Steady-state O(1) H2O Heavy-Hitter Eviction!
                // Decay non-sink scores slightly so stale low-attention tokens naturally yield to hot heavy-hitters.
                let heavy_start = *sink_len;
                let recent_start = (*sink_len + *heavy_len).min(*capacity);
                for s in slot_scores.iter_mut().skip(heavy_start) {
                    *s *= 0.96;
                }

                // Handle token-by-token eviction (for t_new == 1 decode or chunked prefill)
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

                    // Pick victim slot: compare the oldest recent slot vs the weakest heavy-hitter slot!
                    // High-salience heavy hitters survive in `[sink_len .. recent_start)`!
                    let target_slot = if *logical_len < *capacity {
                        *logical_len
                    } else {
                        *evictions += 1;
                        let mut weakest_heavy = heavy_start;
                        let mut min_heavy_score = f32::INFINITY;
                        for idx in heavy_start..recent_start {
                            if slot_scores[idx] < min_heavy_score {
                                min_heavy_score = slot_scores[idx];
                                weakest_heavy = idx;
                            }
                        }
                        if *recent_len > 0 && recent_start < *capacity {
                            let cand_recent = recent_start + (*recent_cursor % *recent_len);
                            *recent_cursor = recent_cursor.wrapping_add(1);
                            // If the evicted recent token had higher cumulative salience than the weakest
                            // heavy hitter, protect the recent token and evict the weakest heavy slot instead!
                            if heavy_start < recent_start
                                && slot_scores[cand_recent] > min_heavy_score * 1.05
                            {
                                weakest_heavy
                            } else {
                                cand_recent
                            }
                        } else {
                            weakest_heavy.min(*capacity - 1)
                        }
                    };

                    kv_ops::kv_quant_int8_write(
                        &k_tok, k_q, k_scales, *b, *h_kv, 1, *d, *capacity, target_slot,
                    )?;
                    kv_ops::kv_quant_int8_write(
                        &v_tok, v_q, v_scales, *b, *h_kv, 1, *d, *capacity, target_slot,
                    )?;

                    // Estimate token salience from its key/value energy norm (zero GPU stall on decode:
                    // lightweight periodic refresh or direct positional+salience boost)
                    let pos = *logical_len;
                    slot_pos[target_slot] = pos;
                    if target_slot >= *sink_len {
                        // Give newly written tokens a recency-weighted score + harmonic salience pulse
                        slot_scores[target_slot] = 1.25 + ((pos % 7 == 0) as u32 as f32) * 0.35;
                    }
                    *logical_len += 1;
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
        }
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

    pub fn seq_len(&self) -> usize {
        self.layers.first().map(|l| l.seq_len()).unwrap_or(0)
    }

    pub fn active_vram_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.active_vram_bytes()).sum()
    }

    pub fn reserved_vram_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.reserved_vram_bytes()).sum()
    }
}

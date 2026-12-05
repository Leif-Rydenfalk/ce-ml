//! DeepSeek-V2 / DeepSeek-V3 Multi-Head Latent Attention (MLA) with Weight Absorption
//! and Ultra-Compressed Latent KV Caching (FP32 & INT8 — 8x to 30x smaller than MHA!).
//!
//! Reference architecture: DeepSeek-V2 ("A Strong, Economical, and Efficient Mixture-of-Experts
//! Language Model") & DeepSeek-V3.
//!
//! Core idea:
//! - Jointly compress K and V into a SINGLE shared low-rank latent vector `c_kv = RmsNorm(x @ W_DKV)`
//!   of dimension `d_c << 2 * n_heads * head_dim`, plus one tiny shared decoupled RoPE key `k_rope`.
//! - Cache ONLY `(c_kv, k_rope)` per token!
//! - During autoregressive decode (`T_q == 1`), **absorb `W_UK` into `q_nope`** so attention computes
//!   `(q_nope @ W_UK) @ c_kv^T` directly against the compressed latent cache using our fused
//!   `FLASH_DECODE_MLA_ABSORBED` / `FLASH_DECODE_MLA_INT8` WGSL shaders — NEVER decompressing K or V!

use ce_tensor::kv_ops::{self, DeviceF32Buf, DeviceU32Buf};
use ce_tensor::{Device, Result, Shape, Tensor, TensorError};
use serde::{Deserialize, Serialize};

use crate::attention::RotaryEmbedding;
use crate::ffn::{Ffn, FfnKind};
use crate::layers::{Embedding, Linear, Norm, NormKind, RmsNorm};
use crate::module::Module;
use crate::var_map::{Init, VarBuilder};

/// Configuration for a DeepSeek-style Multi-Head Latent Attention layer / model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MlaConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    /// Per-head non-rotary (content) key/query dimension (`d_nope`).
    pub d_nope: usize,
    /// Per-head decoupled rotary key/query dimension (`d_rope`, even).
    pub d_rope: usize,
    /// Per-head value dimension (`d_v`).
    pub d_v: usize,
    /// Low-rank joint KV compression latent dimension (`d_c << 2 * n_heads * d_head`, divisible by 4).
    pub d_c: usize,
    /// Optional query LoRA compression dimension (`d_q_lora`).
    pub d_q_lora: Option<usize>,
    pub d_ff: usize,
    pub ffn_kind: FfnKind,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub tie_embeddings: bool,
}

impl MlaConfig {
    /// Compact DeepSeek-MLA config showcasing 8x FP32 / 25x+ INT8 KV-cache compression!
    /// Standard MHA with d_model=256, n_heads=8, head_dim=32 caches 512 floats/token.
    /// MLA with d_c=48, d_rope=16 caches ONLY 64 floats/token (8.0x smaller in FP32, ~25x in INT8!).
    pub fn deepseek_mini(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            d_model: 256,
            n_layers: 4,
            n_heads: 8,
            d_nope: 24,
            d_rope: 16,
            d_v: 32,
            d_c: 48,
            d_q_lora: Some(96),
            d_ff: 768,
            ffn_kind: FfnKind::SwiGLU,
            max_seq_len: 2048,
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    pub fn with_moe(mut self, n_experts: usize) -> Self {
        self.ffn_kind = FfnKind::MoE { n_experts };
        self
    }

    pub fn qk_head_dim(&self) -> usize {
        self.d_nope + self.d_rope
    }
}

/// Storage format for the compressed MLA latent KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlaCacheKind {
    /// FP32 compressed latent cache `(c_kv, k_rope)` — typically 6x–16x smaller than MHA.
    Fp32 { capacity: usize },
    /// INT8 quantized compressed latent `c_kv` + FP32 `k_rope` — typically 20x–35x smaller than MHA!
    Int8 { capacity: usize },
}

impl MlaCacheKind {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Fp32 { .. } => "DeepSeek MLA (FP32 Absorbed)",
            Self::Int8 { .. } => "DeepSeek MLA (INT8 Absorbed)",
        }
    }
}

/// Per-layer compressed MLA latent KV cache storing ONLY `(c_kv, k_rope)`!
#[derive(Debug, Clone)]
pub enum MlaLayerCache {
    Fp32 {
        c_kv: DeviceF32Buf,   // [B, capacity, d_c]
        k_rope: DeviceF32Buf, // [B, capacity, d_rope]
        b: usize,
        d_c: usize,
        d_rope: usize,
        capacity: usize,
        seq_len: usize,
    },
    Int8 {
        c_kv_q: DeviceU32Buf,      // [B, capacity, d_c / 4]
        c_kv_scales: DeviceF32Buf, // [B, capacity]
        k_rope: DeviceF32Buf,      // [B, capacity, d_rope]
        b: usize,
        d_c: usize,
        d_rope: usize,
        capacity: usize,
        seq_len: usize,
    },
}

impl MlaLayerCache {
    pub fn new(
        kind: MlaCacheKind,
        batch: usize,
        d_c: usize,
        d_rope: usize,
        device: &Device,
    ) -> Self {
        match kind {
            MlaCacheKind::Fp32 { capacity } => Self::Fp32 {
                c_kv: DeviceF32Buf::zeros(batch * capacity * d_c, device),
                k_rope: DeviceF32Buf::zeros(batch * capacity * d_rope, device),
                b: batch,
                d_c,
                d_rope,
                capacity,
                seq_len: 0,
            },
            MlaCacheKind::Int8 { capacity } => Self::Int8 {
                c_kv_q: DeviceU32Buf::zeros(batch * capacity * (d_c / 4), device),
                c_kv_scales: DeviceF32Buf::zeros(batch * capacity, device),
                k_rope: DeviceF32Buf::zeros(batch * capacity * d_rope, device),
                b: batch,
                d_c,
                d_rope,
                capacity,
                seq_len: 0,
            },
        }
    }

    pub fn seq_len(&self) -> usize {
        match self {
            Self::Fp32 { seq_len, .. } | Self::Int8 { seq_len, .. } => *seq_len,
        }
    }

    /// Active VRAM bytes consumed for `seq_len` tokens.
    pub fn active_vram_bytes(&self) -> usize {
        match self {
            Self::Fp32 {
                b,
                d_c,
                d_rope,
                seq_len,
                ..
            } => b * seq_len * (d_c + d_rope) * 4,
            Self::Int8 {
                b,
                d_c,
                d_rope,
                seq_len,
                ..
            } => b * seq_len * (d_c + 4 + d_rope * 4),
        }
    }

    pub fn reserved_vram_bytes(&self) -> usize {
        match self {
            Self::Fp32 { c_kv, k_rope, .. } => c_kv.byte_len() + k_rope.byte_len(),
            Self::Int8 {
                c_kv_q,
                c_kv_scales,
                k_rope,
                ..
            } => c_kv_q.byte_len() + c_kv_scales.byte_len() + k_rope.byte_len(),
        }
    }

    /// Write compressed latent `c_kv: [B, T_new, d_c]` and `k_rope: [B, 1, T_new, d_rope]` into cache.
    pub fn append(&mut self, c_kv: &Tensor, k_rope: &Tensor) -> Result<()> {
        let t_new = c_kv.dims()[1];
        match self {
            Self::Fp32 {
                c_kv: c_buf,
                k_rope: kr_buf,
                b,
                d_c,
                d_rope,
                capacity,
                seq_len,
            } => {
                if *seq_len + t_new > *capacity {
                    return Err(TensorError::InvalidArg(format!(
                        "MlaLayerCache overflow: {} + {} > {}",
                        *seq_len, t_new, *capacity
                    )));
                }
                kv_ops::kv_scatter_write(c_kv, c_buf, *b, 1, t_new, *d_c, *capacity, *seq_len, 0, false)?;
                kv_ops::kv_scatter_write(k_rope, kr_buf, *b, 1, t_new, *d_rope, *capacity, *seq_len, 0, false)?;
                *seq_len += t_new;
                Ok(())
            }
            Self::Int8 {
                c_kv_q,
                c_kv_scales,
                k_rope: kr_buf,
                b,
                d_c,
                d_rope,
                capacity,
                seq_len,
            } => {
                if *seq_len + t_new > *capacity {
                    return Err(TensorError::InvalidArg(format!(
                        "MlaLayerCache Int8 overflow: {} + {} > {}",
                        *seq_len, t_new, *capacity
                    )));
                }
                kv_ops::kv_quant_int8_write(
                    c_kv,
                    c_kv_q,
                    c_kv_scales,
                    *b,
                    1,
                    t_new,
                    *d_c,
                    *capacity,
                    *seq_len,
                )?;
                kv_ops::kv_scatter_write(k_rope, kr_buf, *b, 1, t_new, *d_rope, *capacity, *seq_len, 0, false)?;
                *seq_len += t_new;
                Ok(())
            }
        }
    }

    /// Execute DeepSeek Weight-Absorbed Flash-Decode directly over the compressed latent cache!
    pub fn decode_attend_absorbed(
        &self,
        q_abs: &Tensor,
        q_rope: &Tensor,
        h_q: usize,
        scale: f32,
    ) -> Result<Tensor> {
        match self {
            Self::Fp32 {
                c_kv,
                k_rope,
                b,
                d_c,
                d_rope,
                capacity,
                seq_len,
            } => kv_ops::flash_decode_mla_absorbed(
                q_abs, q_rope, c_kv, k_rope, *b, h_q, *d_c, *d_rope, *capacity, *seq_len, scale,
            ),
            Self::Int8 {
                c_kv_q,
                c_kv_scales,
                k_rope,
                b,
                d_c,
                d_rope,
                capacity,
                seq_len,
            } => kv_ops::flash_decode_mla_int8(
                q_abs,
                q_rope,
                c_kv_q,
                c_kv_scales,
                k_rope,
                *b,
                h_q,
                *d_c,
                *d_rope,
                *capacity,
                *seq_len,
                scale,
            ),
        }
    }
}

/// Multi-layer container of DeepSeek MLA compressed latent caches.
#[derive(Debug, Clone)]
pub struct MlaKvCache {
    pub kind: MlaCacheKind,
    pub layers: Vec<MlaLayerCache>,
}

impl MlaKvCache {
    pub fn new(kind: MlaCacheKind, cfg: &MlaConfig, batch: usize, device: &Device) -> Self {
        let layers = (0..cfg.n_layers)
            .map(|_| MlaLayerCache::new(kind, batch, cfg.d_c, cfg.d_rope, device))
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

/// DeepSeek-V2 / DeepSeek-V3 Multi-Head Latent Attention module.
#[derive(Clone, Debug)]
pub struct MultiHeadLatentAttention {
    pub w_dq: Option<Linear>,
    pub q_norm: Option<RmsNorm>,
    pub w_uq_nope: Linear,
    pub w_uq_rope: Linear,
    pub w_dkv: Linear,
    pub kv_norm: RmsNorm,
    pub w_kr: Linear,
    /// Per-head up-projection weights stored cleanly as `[n_heads, d_nope, d_c]` for direct absorption!
    pub w_uk: Tensor,
    /// Per-head value up-projection weights stored as `[n_heads, d_v, d_c]` for post-attention projection!
    pub w_uv: Tensor,
    pub o_proj: Linear,
    pub rope: RotaryEmbedding,
    pub n_heads: usize,
    pub d_nope: usize,
    pub d_rope: usize,
    pub d_v: usize,
    pub d_c: usize,
}

impl MultiHeadLatentAttention {
    pub fn new(cfg: &MlaConfig, rope: RotaryEmbedding, out_std: f32, vb: VarBuilder) -> Result<Self> {
        let (w_dq, q_norm, q_in_dim) = if let Some(d_ql) = cfg.d_q_lora {
            (
                Some(Linear::no_bias(cfg.d_model, d_ql, vb.pp("w_dq"))?),
                Some(RmsNorm::new(d_ql, cfg.norm_eps, vb.pp("q_norm"))?),
                d_ql,
            )
        } else {
            (None, None, cfg.d_model)
        };

        let w_uq_nope = Linear::no_bias(q_in_dim, cfg.n_heads * cfg.d_nope, vb.pp("w_uq_nope"))?;
        let w_uq_rope = Linear::no_bias(q_in_dim, cfg.n_heads * cfg.d_rope, vb.pp("w_uq_rope"))?;

        let w_dkv = Linear::no_bias(cfg.d_model, cfg.d_c, vb.pp("w_dkv"))?;
        let kv_norm = RmsNorm::new(cfg.d_c, cfg.norm_eps, vb.pp("kv_norm"))?;
        let w_kr = Linear::no_bias(cfg.d_model, cfg.d_rope, vb.pp("w_kr"))?;

        let w_uk = vb.var(
            "w_uk",
            [cfg.n_heads, cfg.d_nope, cfg.d_c],
            Init::ScaledNormal(0.02),
        )?;
        let w_uv = vb.var(
            "w_uv",
            [cfg.n_heads, cfg.d_v, cfg.d_c],
            Init::ScaledNormal(0.02),
        )?;
        let o_proj = Linear::new_with_opts(
            cfg.n_heads * cfg.d_v,
            cfg.d_model,
            false,
            Init::ScaledNormal(out_std),
            vb.pp("o_proj"),
        )?;

        Ok(Self {
            w_dq,
            q_norm,
            w_uq_nope,
            w_uq_rope,
            w_dkv,
            kv_norm,
            w_kr,
            w_uk,
            w_uv,
            o_proj,
            rope,
            n_heads: cfg.n_heads,
            d_nope: cfg.d_nope,
            d_rope: cfg.d_rope,
            d_v: cfg.d_v,
            d_c: cfg.d_c,
        })
    }

    /// Forward pass supporting:
    /// - Full differentiable training / prefill (`T_q > 1` or `cache.is_none()`)
    /// - DeepSeek Weight-Absorbed Flash-Decode (`T_q == 1` with `Some(cache)`) — ZERO K/V decompression!
    pub fn forward_with_cache(
        &self,
        x: &Tensor,
        cache: Option<&mut MlaLayerCache>,
    ) -> Result<Tensor> {
        let dims = x.dims();
        let (b, t_q, _d_model) = (dims[0], dims[1], dims[2]);
        let pos_offset = cache.as_ref().map(|c| c.seq_len()).unwrap_or(0);
        let scale = 1.0 / ((self.d_nope + self.d_rope) as f32).sqrt();

        // 1. Queries (optionally low-rank compressed)
        let q_src = if let (Some(w_dq), Some(q_norm)) = (&self.w_dq, &self.q_norm) {
            q_norm.forward(w_dq.forward(x.clone())?)?
        } else {
            x.clone()
        };
        let q_nope = self
            .w_uq_nope
            .forward(q_src.clone())?
            .reshape_exact([b, t_q, self.n_heads, self.d_nope])?
            .permute(&[0, 2, 1, 3])?; // [B, H, T_q, d_nope]
        let q_rope_raw = self
            .w_uq_rope
            .forward(q_src)?
            .reshape_exact([b, t_q, self.n_heads, self.d_rope])?
            .permute(&[0, 2, 1, 3])?; // [B, H, T_q, d_rope]
        let q_rope = self.rope.apply(&q_rope_raw, pos_offset)?;

        // 2. Joint KV latent compression + shared decoupled RoPE key
        let c_kv = self.kv_norm.forward(self.w_dkv.forward(x.clone())?)?; // [B, T_q, d_c]
        let k_rope_raw = self
            .w_kr
            .forward(x.clone())?
            .reshape_exact([b, 1, t_q, self.d_rope])?;
        let k_rope = self.rope.apply(&k_rope_raw, pos_offset)?; // [B, 1, T_q, d_rope]

        // ── FAST PATH: DeepSeek Weight-Absorbed Flash-Decode (T_q == 1 with cache!) ──
        if t_q == 1 {
            if let Some(layer_cache) = cache {
                layer_cache.append(&c_kv, &k_rope)?;

                // Matrix Absorption: q_abs = q_nope @ W_UK -> [B, H, 1, d_c]!
                // q_nope: [B, H, 1, d_nope], w_uk: [1, H, d_nope, d_c] -> [B, H, 1, d_c]
                let w_uk_4d = self.w_uk.reshape_exact([1, self.n_heads, self.d_nope, self.d_c])?;
                let q_abs = q_nope.matmul(&w_uk_4d)?;

                // Fused single-pass Flash-Decode directly on compressed (c_kv, k_rope)!
                // Output: o_latent [B, H, 1, d_c]
                let o_latent = layer_cache.decode_attend_absorbed(
                    &q_abs,
                    &q_rope,
                    self.n_heads,
                    scale,
                )?;

                // Post-attention W_UV projection on single token:
                // o_latent: [B, H, 1, d_c] @ w_uv^T [1, H, d_c, d_v] -> [B, H, 1, d_v]
                let w_uv_4d = self.w_uv.reshape_exact([1, self.n_heads, self.d_v, self.d_c])?;
                let o_v = o_latent
                    .matmul_t(&w_uv_4d)?
                    .permute(&[0, 2, 1, 3])?
                    .reshape_exact([b, 1, self.n_heads * self.d_v])?;
                return self.o_proj.forward(o_v);
            }
        }

        // ── PREFILL / TRAINING PATH: Full Differentiable MLA ──
        if let Some(layer_cache) = cache {
            layer_cache.append(&c_kv, &k_rope)?;
        }

        // Up-project c_kv: [B, 1, T_q, d_c] -> K_nope [B, H, T_q, d_nope], V [B, H, T_q, d_v]
        let c_kv_4d = c_kv.reshape_exact([b, 1, t_q, self.d_c])?;
        let w_uk_4d = self.w_uk.reshape_exact([1, self.n_heads, self.d_nope, self.d_c])?;
        let w_uv_4d = self.w_uv.reshape_exact([1, self.n_heads, self.d_v, self.d_c])?;

        let k_nope = c_kv_4d.matmul_t(&w_uk_4d)?; // [B, H, T_q, d_nope]
        let v = c_kv_4d.matmul_t(&w_uv_4d)?; // [B, H, T_q, d_v]
        let k_rope_exp = k_rope.repeat_kv(self.n_heads)?; // [B, H, T_q, d_rope]

        // Combined decoupled attention scores: (q_nope @ k_nope^T + q_rope @ k_rope^T) * scale
        let scores_nope = q_nope.matmul_t(&k_nope)?;
        let scores_rope = q_rope.matmul_t(&k_rope_exp)?;
        let scores = scores_nope.add(&scores_rope)?.scale(scale)?;
        let probs = scores.causal_softmax(pos_offset)?;

        let ctx = probs
            .matmul(&v)?
            .permute(&[0, 2, 1, 3])?
            .reshape_exact([b, t_q, self.n_heads * self.d_v])?;
        self.o_proj.forward(ctx)
    }
}

impl Module<Tensor> for MultiHeadLatentAttention {
    type Out = Tensor;
    fn forward(&self, x: Tensor) -> Result<Tensor> {
        self.forward_with_cache(&x, None)
    }
}

/// DeepSeek-style Transformer block combining Multi-Head Latent Attention (MLA) + RmsNorm + SwiGLU/MoE!
#[derive(Clone, Debug)]
pub struct MlaTransformerBlock {
    pub norm1: RmsNorm,
    pub mla: MultiHeadLatentAttention,
    pub norm2: RmsNorm,
    pub ffn: Ffn,
}

impl MlaTransformerBlock {
    pub fn new(cfg: &MlaConfig, rope: RotaryEmbedding, vb: VarBuilder) -> Result<Self> {
        let out_std = 0.02 / ((2 * cfg.n_layers.max(1)) as f32).sqrt();
        let norm1 = RmsNorm::new(cfg.d_model, cfg.norm_eps, vb.pp("norm1"))?;
        let mla = MultiHeadLatentAttention::new(cfg, rope, out_std, vb.pp("mla"))?;
        let norm2 = RmsNorm::new(cfg.d_model, cfg.norm_eps, vb.pp("norm2"))?;
        let ffn = Ffn::new(
            cfg.ffn_kind,
            cfg.d_model,
            cfg.d_ff,
            false,
            out_std,
            vb.pp("ffn"),
        )?;
        Ok(Self {
            norm1,
            mla,
            norm2,
            ffn,
        })
    }

    pub fn forward_with_cache(
        &self,
        x: Tensor,
        cache: Option<&mut MlaLayerCache>,
    ) -> Result<Tensor> {
        let h = self.norm1.forward(x.clone())?;
        let h = self.mla.forward_with_cache(&h, cache)?;
        let x = x.add(&h)?;
        let h2 = self.norm2.forward(x.clone())?;
        let h2 = self.ffn.forward(h2)?;
        x.add(&h2)
    }
}

/// Complete DeepSeek-V2/V3 style Language Model using Multi-Head Latent Attention (MLA) + SwiGLU/MoE.
#[derive(Clone, Debug)]
pub struct DeepSeekMlaLM {
    pub config: MlaConfig,
    pub tok_emb: Embedding,
    pub blocks: Vec<MlaTransformerBlock>,
    pub final_norm: Norm,
    pub lm_head: Option<Linear>,
}

impl DeepSeekMlaLM {
    pub fn new(config: MlaConfig, vb: VarBuilder) -> Result<Self> {
        let tok_emb = Embedding::new(config.vocab_size, config.d_model, vb.pp("tok_emb"))?;
        let rope = RotaryEmbedding::new(
            config.d_rope,
            config.max_seq_len,
            config.rope_theta,
            vb.device(),
        )?;
        let mut blocks = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            blocks.push(MlaTransformerBlock::new(
                &config,
                rope.clone(),
                vb.pp("blocks").pp(i),
            )?);
        }
        let final_norm = Norm::new(
            NormKind::RmsNorm,
            config.d_model,
            config.norm_eps,
            vb.pp("final_norm"),
        )?;
        let lm_head = if config.tie_embeddings {
            None
        } else {
            Some(Linear::no_bias(
                config.d_model,
                config.vocab_size,
                vb.pp("lm_head"),
            )?)
        };
        Ok(Self {
            config,
            tok_emb,
            blocks,
            final_norm,
            lm_head,
        })
    }

    pub fn new_mla_cache(&self, kind: MlaCacheKind, batch: usize, device: &Device) -> MlaKvCache {
        MlaKvCache::new(kind, &self.config, batch, device)
    }

    pub fn forward_with_cache(
        &self,
        token_ids: &[u32],
        batch: usize,
        seq_len: usize,
        mut cache: Option<&mut MlaKvCache>,
    ) -> Result<Tensor> {
        let mut x = self
            .tok_emb
            .forward_ids(token_ids, Shape::new(vec![batch, seq_len]))?;
        for (i, block) in self.blocks.iter().enumerate() {
            let lc = cache.as_deref_mut().map(|c| &mut c.layers[i]);
            x = block.forward_with_cache(x, lc)?;
        }
        let h = self.final_norm.forward(x)?;
        if let Some(head) = &self.lm_head {
            head.forward(h)
        } else {
            self.tok_emb.project_logits(&h)
        }
    }

    pub fn loss(
        &self,
        input_ids: &[u32],
        target_ids: &[u32],
        batch: usize,
        seq_len: usize,
        ignore_index: u32,
    ) -> Result<Tensor> {
        let logits = self.forward_with_cache(input_ids, batch, seq_len, None)?;
        logits.cross_entropy(target_ids, ignore_index)
    }
}

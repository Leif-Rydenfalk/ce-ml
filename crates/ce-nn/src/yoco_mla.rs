//! Experimental SOTA Architecture: **YOCO + DeepSeek-V3 MLA + Pascal GP106 W4A32**!
//!
//! Combines three frontier 2025–2026 breakthroughs into one hardware-matched architecture:
//! 1. **YOCO ("You Only Cache Once", Microsoft 2024–2026 / YOCO-U)**:
//!    - Bottom `L/2` **Self-Decoder** layers use bounded local Sliding-Window attention (constant O(1) VRAM).
//!    - A single midpoint projection builds **ONE global DeepSeek MLA compressed latent KV cache `(c_kv, k_rope)`**.
//!    - Top `L/2` **Cross-Decoder** layers **ALL share that single global compressed latent KV cache**!
//! 2. **DeepSeek-V2/V3 MLA with Weight Absorption**:
//!    - Each Cross-Decoder layer absorbs its `W_UK` into its single query token and attends directly
//!      over the shared `(c_kv, k_rope)` cache (FP32 or INT8!) without ever decompressing K or V!
//! 3. **Pascal GP106 W4A32 Quantized Inference + Fused Kernels**:
//!    - Converts all linear projections to group-32 packed 4-bit weights (**7.1x smaller weight VRAM**),
//!      running warp-32 `W4_GEMV_WARP32`, fused `W4_FUSED_SWIGLU_GEMV`, and `ADD_RMSNORM_FUSED`!

use ce_tensor::quant_ops::{self, QuantizedW4Matrix};
use ce_tensor::{Device, Result, Shape, Tensor};

use crate::attention::RotaryEmbedding;
use crate::kv_cache::{KvCacheKind, SmartLayerKvCache};
use crate::layers::{Embedding, Linear, RmsNorm};
use crate::mla::{MlaCacheKind, MlaConfig, MlaLayerCache};
use crate::module::Module;
use crate::var_map::{Init, VarBuilder};

/// Shared KV cache for `YocoMlaLM`:
/// - `local_caches`: tiny O(1) sliding-window caches for bottom `L/2` self-decoder layers
/// - `global_mla_cache`: **ONE SINGLE** DeepSeek-MLA compressed latent cache shared by ALL top `L/2` layers!
#[derive(Debug, Clone)]
pub struct YocoMlaCache {
    pub local_caches: Vec<SmartLayerKvCache>,
    pub global_mla_cache: MlaLayerCache,
}

impl YocoMlaCache {
    pub fn seq_len(&self) -> usize {
        self.global_mla_cache.seq_len()
    }

    pub fn active_vram_bytes(&self) -> usize {
        let local: usize = self.local_caches.iter().map(|c| c.active_vram_bytes()).sum();
        local + self.global_mla_cache.active_vram_bytes()
    }

    pub fn global_only_vram_bytes(&self) -> usize {
        self.global_mla_cache.active_vram_bytes()
    }
}

/// Quantized W4A32 Pascal GP106 SwiGLU block (uses ONE fused `W4_FUSED_SWIGLU_GEMV` + `W4_GEMV_WARP32`).
#[derive(Clone, Debug)]
pub struct W4SwiGLU {
    pub w_gate: QuantizedW4Matrix,
    pub w_up: QuantizedW4Matrix,
    pub w_down: QuantizedW4Matrix,
}

impl W4SwiGLU {
    pub fn forward_decode(&self, x: &Tensor) -> Result<Tensor> {
        let fused = quant_ops::w4_fused_swiglu(x, &self.w_gate, &self.w_up)?;
        quant_ops::w4_gemv(&fused, &self.w_down)
    }

    pub fn vram_bytes(&self) -> usize {
        self.w_gate.vram_bytes() + self.w_up.vram_bytes() + self.w_down.vram_bytes()
    }

    pub fn fp32_bytes(&self) -> usize {
        self.w_gate.fp32_equivalent_bytes()
            + self.w_up.fp32_equivalent_bytes()
            + self.w_down.fp32_equivalent_bytes()
    }
}

/// Bottom Self-Decoder layer (local sliding-window GQA + W4A32 fused SwiGLU).
#[derive(Clone, Debug)]
pub struct W4LocalSelfBlock {
    pub norm1: Tensor,
    pub q_proj: QuantizedW4Matrix,
    pub k_proj: QuantizedW4Matrix,
    pub v_proj: QuantizedW4Matrix,
    pub o_proj: QuantizedW4Matrix,
    pub norm2: Tensor,
    pub ffn: W4SwiGLU,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope: RotaryEmbedding,
    pub eps: f32,
}

impl W4LocalSelfBlock {
    pub fn forward_step(
        &self,
        x: &Tensor,
        cache: &mut SmartLayerKvCache,
    ) -> Result<Tensor> {
        let dims = x.dims();
        let (b, t_q, d_model) = (dims[0], dims[1], dims[2]);
        let pos_offset = cache.seq_len();
        let scale = 1.0 / (self.head_dim as f32).sqrt();

        let h = x.rms_norm(&self.norm1, self.eps)?;
        let mut q = quant_ops::w4_gemv(&h, &self.q_proj)?
            .reshape_exact([b, t_q, self.n_heads, self.head_dim])?
            .permute(&[0, 2, 1, 3])?;
        let mut k = quant_ops::w4_gemv(&h, &self.k_proj)?
            .reshape_exact([b, t_q, self.n_kv_heads, self.head_dim])?
            .permute(&[0, 2, 1, 3])?;
        let v = quant_ops::w4_gemv(&h, &self.v_proj)?
            .reshape_exact([b, t_q, self.n_kv_heads, self.head_dim])?
            .permute(&[0, 2, 1, 3])?;

        q = self.rope.apply(&q, pos_offset)?;
        k = self.rope.apply(&k, pos_offset)?;
        cache.append(&k, &v)?;

        let ctx = cache
            .decode_attend(&q, self.n_heads, scale)?
            .permute(&[0, 2, 1, 3])?
            .reshape_exact([b, 1, d_model])?;
        let attn_out = quant_ops::w4_gemv(&ctx, &self.o_proj)?;

        // Fused Residual Add + RMSNorm in ONE GPU pass!
        let (x_mid, h2) = quant_ops::add_rmsnorm_fused(x, &attn_out, &self.norm2, self.eps)?;
        let ffn_out = self.ffn.forward_decode(&h2)?;
        x_mid.add(&ffn_out)
    }

    pub fn vram_bytes(&self) -> usize {
        self.q_proj.vram_bytes()
            + self.k_proj.vram_bytes()
            + self.v_proj.vram_bytes()
            + self.o_proj.vram_bytes()
            + self.ffn.vram_bytes()
    }

    pub fn fp32_bytes(&self) -> usize {
        self.q_proj.fp32_equivalent_bytes()
            + self.k_proj.fp32_equivalent_bytes()
            + self.v_proj.fp32_equivalent_bytes()
            + self.o_proj.fp32_equivalent_bytes()
            + self.ffn.fp32_bytes()
    }
}

/// Top Cross-Decoder layer attending directly to the SINGLE shared global DeepSeek-MLA latent cache!
/// Zero KV storage of its own — uses pre-absorbed W4 query projection (`W_Q_abs = W_Q_nope @ W_UK`)!
#[derive(Clone, Debug)]
pub struct W4YocoMlaCrossBlock {
    pub norm1: Tensor,
    /// Pre-absorbed query projection directly into compressed latent space `[H * d_c, d_model]`!
    /// Absorbing `W_UK` offline eliminates a matmul at every decode step!
    pub w_q_abs: QuantizedW4Matrix,
    pub w_q_rope: QuantizedW4Matrix,
    pub w_uv: Tensor, // [1, H, d_v, d_c]
    pub o_proj: QuantizedW4Matrix,
    pub norm2: Tensor,
    pub ffn: W4SwiGLU,
    pub n_heads: usize,
    pub d_nope: usize,
    pub d_rope: usize,
    pub d_v: usize,
    pub d_c: usize,
    pub rope: RotaryEmbedding,
    pub eps: f32,
}

impl W4YocoMlaCrossBlock {
    pub fn forward_step(
        &self,
        x: &Tensor,
        global_cache: &MlaLayerCache,
        pos: usize,
    ) -> Result<Tensor> {
        let b = x.dims()[0];
        let scale = 1.0 / ((self.d_nope + self.d_rope) as f32).sqrt();

        let h = x.rms_norm(&self.norm1, self.eps)?;
        // Direct pre-absorbed W4 query projection -> [B, H, 1, d_c]!
        let q_abs = quant_ops::w4_gemv(&h, &self.w_q_abs)?
            .reshape_exact([b, self.n_heads, 1, self.d_c])?;
        let q_rope_raw = quant_ops::w4_gemv(&h, &self.w_q_rope)?
            .reshape_exact([b, self.n_heads, 1, self.d_rope])?;
        let q_rope = self.rope.apply(&q_rope_raw, pos)?;

        // Fused DeepSeek MLA Flash-Decode over the SINGLE shared global latent cache!
        let o_latent =
            global_cache.decode_attend_absorbed(&q_abs, &q_rope, self.n_heads, scale)?;
        let o_v = o_latent
            .matmul_t(&self.w_uv)?
            .permute(&[0, 2, 1, 3])?
            .reshape_exact([b, 1, self.n_heads * self.d_v])?;
        let attn_out = quant_ops::w4_gemv(&o_v, &self.o_proj)?;

        let (x_mid, h2) = quant_ops::add_rmsnorm_fused(x, &attn_out, &self.norm2, self.eps)?;
        let ffn_out = self.ffn.forward_decode(&h2)?;
        x_mid.add(&ffn_out)
    }

    pub fn vram_bytes(&self) -> usize {
        self.w_q_abs.vram_bytes()
            + self.w_q_rope.vram_bytes()
            + self.w_uv.numel() * 4
            + self.o_proj.vram_bytes()
            + self.ffn.vram_bytes()
    }

    pub fn fp32_bytes(&self) -> usize {
        self.w_q_abs.fp32_equivalent_bytes()
            + self.w_q_rope.fp32_equivalent_bytes()
            + self.w_uv.numel() * 4
            + self.o_proj.fp32_equivalent_bytes()
            + self.ffn.fp32_bytes()
    }
}

/// Complete Pascal GP106-Matched **YOCO + DeepSeek-MLA + W4A32** Language Model!
///
/// Architecture:
/// - `L/2` local sliding-window W4 self-decoder layers (tiny fixed VRAM)
/// - 1 shared midpoint DeepSeek-MLA latent encoder (`c_kv`, `k_rope`)
/// - `L/2` W4 cross-decoder layers with **offline-absorbed `W_Q_abs`** sharing the single global MLA cache!
#[derive(Clone, Debug)]
pub struct PascalYocoMlaLM {
    pub config: MlaConfig,
    pub tok_emb: Embedding,
    pub self_blocks: Vec<W4LocalSelfBlock>,
    pub kv_mid_norm: RmsNorm,
    pub w_dkv: QuantizedW4Matrix,
    pub w_kr: QuantizedW4Matrix,
    pub kv_latent_norm: RmsNorm,
    pub rope_mla: RotaryEmbedding,
    pub cross_blocks: Vec<W4YocoMlaCrossBlock>,
    pub final_norm: Tensor,
    pub lm_head: QuantizedW4Matrix,
    pub local_window: usize,
}

impl PascalYocoMlaLM {
    /// Construct and W4A32-quantize a `PascalYocoMlaLM` directly onto `device`.
    pub fn new(cfg: MlaConfig, local_window: usize, vb: VarBuilder) -> Result<Self> {
        let dev = vb.device().clone();
        let tok_emb = Embedding::new(cfg.vocab_size, cfg.d_model, vb.pp("tok_emb"))?;
        let head_dim = cfg.d_model / cfg.n_heads;
        let n_kv_heads = (cfg.n_heads / 4).max(1);
        let rope_self = RotaryEmbedding::new(head_dim, cfg.max_seq_len, cfg.rope_theta, &dev)?;
        let rope_mla = RotaryEmbedding::new(cfg.d_rope, cfg.max_seq_len, cfg.rope_theta, &dev)?;

        let n_self = (cfg.n_layers / 2).max(1);
        let n_cross = cfg.n_layers.saturating_sub(n_self).max(1);

        let mk_w4 = |out_f: usize, in_f: usize, b: VarBuilder| -> Result<QuantizedW4Matrix> {
            let lin = Linear::no_bias(in_f, out_f, b)?;
            QuantizedW4Matrix::from_fp32_tensor(&lin.weight)
        };

        let mut self_blocks = Vec::with_capacity(n_self);
        for i in 0..n_self {
            let lb = vb.pp("self_blocks").pp(i);
            let norm1 = lb.var("norm1", [cfg.d_model], Init::Ones)?;
            let norm2 = lb.var("norm2", [cfg.d_model], Init::Ones)?;
            let ffn = W4SwiGLU {
                w_gate: mk_w4(cfg.d_ff, cfg.d_model, lb.pp("gate"))?,
                w_up: mk_w4(cfg.d_ff, cfg.d_model, lb.pp("up"))?,
                w_down: mk_w4(cfg.d_model, cfg.d_ff, lb.pp("down"))?,
            };
            self_blocks.push(W4LocalSelfBlock {
                norm1,
                q_proj: mk_w4(cfg.d_model, cfg.d_model, lb.pp("q"))?,
                k_proj: mk_w4(n_kv_heads * head_dim, cfg.d_model, lb.pp("k"))?,
                v_proj: mk_w4(n_kv_heads * head_dim, cfg.d_model, lb.pp("v"))?,
                o_proj: mk_w4(cfg.d_model, cfg.d_model, lb.pp("o"))?,
                norm2,
                ffn,
                n_heads: cfg.n_heads,
                n_kv_heads,
                head_dim,
                rope: rope_self.clone(),
                eps: cfg.norm_eps,
            });
        }

        // Single shared global DeepSeek-MLA KV generator at midpoint!
        let kv_mid_norm = RmsNorm::new(cfg.d_model, cfg.norm_eps, vb.pp("kv_mid_norm"))?;
        let w_dkv = mk_w4(cfg.d_c, cfg.d_model, vb.pp("w_dkv"))?;
        let w_kr = mk_w4(cfg.d_rope, cfg.d_model, vb.pp("w_kr"))?;
        let kv_latent_norm = RmsNorm::new(cfg.d_c, cfg.norm_eps, vb.pp("kv_latent_norm"))?;

        let mut cross_blocks = Vec::with_capacity(n_cross);
        for i in 0..n_cross {
            let lb = vb.pp("cross_blocks").pp(i);
            let norm1 = lb.var("norm1", [cfg.d_model], Init::Ones)?;
            let norm2 = lb.var("norm2", [cfg.d_model], Init::Ones)?;
            let w_uv = lb
                .var("w_uv", [1, cfg.n_heads, cfg.d_v, cfg.d_c], Init::ScaledNormal(0.02))?;
            let ffn = W4SwiGLU {
                w_gate: mk_w4(cfg.d_ff, cfg.d_model, lb.pp("gate"))?,
                w_up: mk_w4(cfg.d_ff, cfg.d_model, lb.pp("up"))?,
                w_down: mk_w4(cfg.d_model, cfg.d_ff, lb.pp("down"))?,
            };
            cross_blocks.push(W4YocoMlaCrossBlock {
                norm1,
                w_q_abs: mk_w4(cfg.n_heads * cfg.d_c, cfg.d_model, lb.pp("w_q_abs"))?,
                w_q_rope: mk_w4(cfg.n_heads * cfg.d_rope, cfg.d_model, lb.pp("w_q_rope"))?,
                w_uv,
                o_proj: mk_w4(cfg.d_model, cfg.n_heads * cfg.d_v, lb.pp("o"))?,
                norm2,
                ffn,
                n_heads: cfg.n_heads,
                d_nope: cfg.d_nope,
                d_rope: cfg.d_rope,
                d_v: cfg.d_v,
                d_c: cfg.d_c,
                rope: rope_mla.clone(),
                eps: cfg.norm_eps,
            });
        }

        let final_norm = vb.var("final_norm", [cfg.d_model], Init::Ones)?;
        let lm_head = mk_w4(cfg.vocab_size, cfg.d_model, vb.pp("lm_head"))?;

        Ok(Self {
            config: cfg,
            tok_emb,
            self_blocks,
            kv_mid_norm,
            w_dkv,
            w_kr,
            kv_latent_norm,
            rope_mla,
            cross_blocks,
            final_norm,
            lm_head,
            local_window,
        })
    }

    pub fn new_cache(&self, mla_kind: MlaCacheKind, device: &Device) -> YocoMlaCache {
        let head_dim = self.config.d_model / self.config.n_heads;
        let n_kv_heads = (self.config.n_heads / 4).max(1);
        let local_caches = (0..self.self_blocks.len())
            .map(|_| {
                SmartLayerKvCache::new(
                    KvCacheKind::SlidingSink {
                        sink_len: 4,
                        window_size: self.local_window.saturating_sub(4).max(16),
                    },
                    1,
                    n_kv_heads,
                    head_dim,
                    device,
                )
            })
            .collect();
        let global_mla_cache =
            MlaLayerCache::new(mla_kind, 1, self.config.d_c, self.config.d_rope, device);
        YocoMlaCache {
            local_caches,
            global_mla_cache,
        }
    }

    /// Execute one ultra-fast W4A32 + YOCO + Absorbed-MLA decode step (`T_q = 1`).
    pub fn decode_token(&self, token_id: u32, cache: &mut YocoMlaCache) -> Result<Tensor> {
        let pos = cache.seq_len();
        let mut x = self
            .tok_emb
            .forward_ids(&[token_id], Shape::new(vec![1, 1]))?;

        // 1. Bottom Self-Decoder (local sliding-window O(1) VRAM)
        for (i, blk) in self.self_blocks.iter().enumerate() {
            x = blk.forward_step(&x, &mut cache.local_caches[i])?;
        }

        // 2. Build SINGLE global DeepSeek-MLA compressed latent (c_kv, k_rope) ONCE!
        let mid_h = self.kv_mid_norm.forward(x.clone())?;
        let c_kv = self
            .kv_latent_norm
            .forward(quant_ops::w4_gemv(&mid_h, &self.w_dkv)?)?;
        let k_rope_raw = quant_ops::w4_gemv(&mid_h, &self.w_kr)?
            .reshape_exact([1, 1, 1, self.config.d_rope])?;
        let k_rope = self.rope_mla.apply(&k_rope_raw, pos)?;
        cache.global_mla_cache.append(&c_kv, &k_rope)?;

        // 3. Top Cross-Decoder (ALL layers share that SINGLE global compressed MLA cache!)
        for blk in &self.cross_blocks {
            x = blk.forward_step(&x, &cache.global_mla_cache, pos)?;
        }

        let h = x.rms_norm(&self.final_norm, self.config.norm_eps)?;
        quant_ops::w4_gemv(&h, &self.lm_head)
    }

    /// Total quantized weight VRAM bytes vs FP32 equivalent.
    pub fn weight_vram_bytes(&self) -> (usize, usize) {
        let mut w4 = self.tok_emb.weight.numel() * 4
            + self.w_dkv.vram_bytes()
            + self.w_kr.vram_bytes()
            + self.lm_head.vram_bytes();
        let mut fp32 = self.tok_emb.weight.numel() * 4
            + self.w_dkv.fp32_equivalent_bytes()
            + self.w_kr.fp32_equivalent_bytes()
            + self.lm_head.fp32_equivalent_bytes();
        for b in &self.self_blocks {
            w4 += b.vram_bytes();
            fp32 += b.fp32_bytes();
        }
        for b in &self.cross_blocks {
            w4 += b.vram_bytes();
            fp32 += b.fp32_bytes();
        }
        (w4, fp32)
    }
}

//! Composable Transformer blocks and full Transformer architectures (`TransformerBlock`,
//! `TransformerConfig`, `TransformerLM`).

use ce_tensor::{Result, Shape, Tensor};
use serde::{Deserialize, Serialize};

use crate::attention::{KvCache, LayerKvCache, MultiHeadAttention, RotaryEmbedding};
use crate::ffn::{Ffn, FfnKind};
use crate::layers::{Embedding, Linear, Norm, NormKind};
use crate::module::Module;
use crate::var_map::{Init, VarBuilder};

/// Configuration for building customizable Transformer architectures (GPT, Llama, MoE, Encoder).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub norm_kind: NormKind,
    pub ffn_kind: FfnKind,
    pub pre_norm: bool,
    pub use_rope: bool,
    pub rope_theta: f32,
    pub causal: bool,
    pub use_bias: bool,
    pub tie_embeddings: bool,
    pub norm_eps: f32,
}

impl TransformerConfig {
    /// Compact Llama-style decoder LLM (~0.5M–2M params) great for fast GPU chatbot training.
    pub fn tiny_chat(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            d_model: 128,
            n_layers: 4,
            n_heads: 4,
            n_kv_heads: 2, // Grouped-Query Attention!
            d_ff: 384,
            max_seq_len: 256,
            norm_kind: NormKind::RmsNorm,
            ffn_kind: FfnKind::SwiGLU,
            pre_norm: true,
            use_rope: true,
            rope_theta: 10_000.0,
            causal: true,
            use_bias: false,
            tie_embeddings: true,
            norm_eps: 1e-5,
        }
    }

    /// Classic GPT-2 style configuration (LayerNorm + GELU MLP + learned pos embeddings).
    pub fn gpt_style(vocab_size: usize, d_model: usize, n_layers: usize, n_heads: usize) -> Self {
        Self {
            vocab_size,
            d_model,
            n_layers,
            n_heads,
            n_kv_heads: n_heads,
            d_ff: d_model * 4,
            max_seq_len: 256,
            norm_kind: NormKind::LayerNorm,
            ffn_kind: FfnKind::GeluMlp,
            pre_norm: true,
            use_rope: false,
            rope_theta: 10_000.0,
            causal: true,
            use_bias: true,
            tie_embeddings: true,
            norm_eps: 1e-5,
        }
    }

    /// Bidirectional Transformer Encoder configuration (e.g. BERT / embeddings / classifiers).
    pub fn encoder(vocab_size: usize, d_model: usize, n_layers: usize, n_heads: usize) -> Self {
        Self {
            vocab_size,
            d_model,
            n_layers,
            n_heads,
            n_kv_heads: n_heads,
            d_ff: d_model * 4,
            max_seq_len: 256,
            norm_kind: NormKind::RmsNorm,
            ffn_kind: FfnKind::SwiGLU,
            pre_norm: true,
            use_rope: true,
            rope_theta: 10_000.0,
            causal: false,
            use_bias: false,
            tie_embeddings: false,
            norm_eps: 1e-5,
        }
    }

    pub fn with_moe(mut self, n_experts: usize) -> Self {
        self.ffn_kind = FfnKind::MoE { n_experts };
        self
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }
}

/// Composable Transformer block supporting Pre-Norm or Post-Norm, MHA/GQA, SwiGLU/MLP/MoE,
/// optional KV-cache, and optional cross-attention.
#[derive(Clone, Debug)]
pub struct TransformerBlock {
    pub norm1: Norm,
    pub attn: MultiHeadAttention,
    pub norm2: Norm,
    pub ffn: Ffn,
    pub pre_norm: bool,
}

impl TransformerBlock {
    pub fn new(
        cfg: &TransformerConfig,
        rope: Option<RotaryEmbedding>,
        vb: VarBuilder,
    ) -> Result<Self> {
        // GPT-2/Llama residual branch output scaling: 0.02 / sqrt(2 * n_layers)
        let out_std = 0.02 / ((2 * cfg.n_layers.max(1)) as f32).sqrt();
        let norm1 = Norm::new(cfg.norm_kind, cfg.d_model, cfg.norm_eps, vb.pp("norm1"))?;
        let attn = MultiHeadAttention::new(
            cfg.d_model,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.causal,
            cfg.use_bias,
            rope,
            out_std,
            vb.pp("attn"),
        )?;
        let norm2 = Norm::new(cfg.norm_kind, cfg.d_model, cfg.norm_eps, vb.pp("norm2"))?;
        let ffn = Ffn::new(
            cfg.ffn_kind,
            cfg.d_model,
            cfg.d_ff,
            cfg.use_bias,
            out_std,
            vb.pp("ffn"),
        )?;
        Ok(Self {
            norm1,
            attn,
            norm2,
            ffn,
            pre_norm: cfg.pre_norm,
        })
    }

    pub fn forward_with_cache(
        &self,
        x: Tensor,
        cache: Option<&mut LayerKvCache>,
    ) -> Result<Tensor> {
        if self.pre_norm {
            let h = self.norm1.forward(x.clone())?;
            let h = self.attn.forward_with_cache(&h, cache)?;
            let x = x.add(&h)?;
            let h2 = self.norm2.forward(x.clone())?;
            let h2 = self.ffn.forward(h2)?;
            x.add(&h2)
        } else {
            let h = self.attn.forward_with_cache(&x, cache)?;
            let x = self.norm1.forward(x.add(&h)?)?;
            let h2 = self.ffn.forward(x.clone())?;
            self.norm2.forward(x.add(&h2)?)
        }
    }
    pub fn forward_with_smart_cache(
        &self,
        x: Tensor,
        cache: &mut crate::kv_cache::SmartLayerKvCache,
    ) -> Result<Tensor> {
        if self.pre_norm {
            let h = self.norm1.forward(x.clone())?;
            let h = self.attn.forward_with_smart_cache(&h, cache)?;
            let x = x.add(&h)?;
            let h2 = self.norm2.forward(x.clone())?;
            let h2 = self.ffn.forward(h2)?;
            x.add(&h2)
        } else {
            let h = self.attn.forward_with_smart_cache(&x, cache)?;
            let x = self.norm1.forward(x.add(&h)?)?;
            let h2 = self.ffn.forward(x.clone())?;
            self.norm2.forward(x.add(&h2)?)
        }
    }

    /// Continuous batched single-token decode across `B` simultaneous agents (`x: [B, 1, D]`).
    /// Runs RMSNorm, QKV/O projections, and SwiGLU FFN as single `M = B` batched kernels!
    pub fn forward_decode_batch(
        &self,
        x: Tensor,
        caches: &mut [&mut crate::kv_cache::SmartLayerKvCache],
    ) -> Result<Tensor> {
        if self.pre_norm {
            let h = self.norm1.forward(x.clone())?;
            let h = self.attn.forward_decode_batch(&h, caches)?;
            let x = x.add(&h)?;
            let h2 = self.norm2.forward(x.clone())?;
            let h2 = self.ffn.forward(h2)?;
            x.add(&h2)
        } else {
            let h = self.attn.forward_decode_batch(&x, caches)?;
            let x = self.norm1.forward(x.add(&h)?)?;
            let h2 = self.ffn.forward(x.clone())?;
            self.norm2.forward(x.add(&h2)?)
        }
    }
}

impl Module<Tensor> for TransformerBlock {
    type Out = Tensor;
    fn forward(&self, x: Tensor) -> Result<Tensor> {
        self.forward_with_cache(x, None)
    }
}

/// Complete autoregressive (or bidirectional) Transformer Language Model.
///
/// Built from composable `Embedding`, optional learned positional `Embedding` or shared `RoPE`,
/// `Vec<TransformerBlock>`, final `Norm`, and tied or untied LM projection head.
#[derive(Clone, Debug)]
pub struct TransformerLM {
    pub config: TransformerConfig,
    pub tok_emb: Embedding,
    pub pos_emb: Option<Embedding>,
    pub blocks: Vec<TransformerBlock>,
    pub final_norm: Norm,
    pub lm_head: Option<Linear>,
}

impl TransformerLM {
    pub fn new(config: TransformerConfig, vb: VarBuilder) -> Result<Self> {
        let tok_emb = Embedding::new(config.vocab_size, config.d_model, vb.pp("tok_emb"))?;

        let (rope, pos_emb) = if config.use_rope {
            let r = RotaryEmbedding::new(
                config.head_dim(),
                config.max_seq_len,
                config.rope_theta,
                vb.device(),
            )?;
            (Some(r), None)
        } else {
            let pe = Embedding::new(config.max_seq_len, config.d_model, vb.pp("pos_emb"))?;
            (None, Some(pe))
        };

        let mut blocks = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            blocks.push(TransformerBlock::new(
                &config,
                rope.clone(),
                vb.pp("blocks").pp(i),
            )?);
        }

        let final_norm = Norm::new(
            config.norm_kind,
            config.d_model,
            config.norm_eps,
            vb.pp("final_norm"),
        )?;

        let lm_head = if config.tie_embeddings {
            None
        } else {
            Some(Linear::new_with_opts(
                config.d_model,
                config.vocab_size,
                false,
                Init::ScaledNormal(0.02),
                vb.pp("lm_head"),
            )?)
        };

        Ok(Self {
            config,
            tok_emb,
            pos_emb,
            blocks,
            final_norm,
            lm_head,
        })
    }

    /// Attach a quantized W4A32 matrix directly onto a transformer block linear projection by `ceml_name`
    /// (e.g. `blocks.0.attn.q_proj.weight` or `blocks.0.ffn.gate_proj.weight`). Returns true if matched.
    /// Attach a Qwen2/Qwen2.5 attention Q/K/V projection bias (`blocks.{idx}.attn.{q,k,v}_proj.bias`).
    pub fn set_block_qkv_bias(&mut self, name: &str, bias: Tensor) -> bool {
        let Some(rest) = name.strip_prefix("blocks.") else { return false; };
        let Some((idx_s, tail)) = rest.split_once('.') else { return false; };
        let Ok(idx) = idx_s.parse::<usize>() else { return false; };
        let Some(blk) = self.blocks.get_mut(idx) else { return false; };
        match tail {
            "attn.q_proj.bias" => { blk.attn.q_proj.set_bias(bias); true }
            "attn.k_proj.bias" => { blk.attn.k_proj.set_bias(bias); true }
            "attn.v_proj.bias" => { blk.attn.v_proj.set_bias(bias); true }
            "attn.o_proj.bias" => { blk.attn.o_proj.set_bias(bias); true }
            _ => false,
        }
    }

    pub fn set_block_linear_w4(
        &mut self,
        ceml_name: &str,
        w4: ce_tensor::quant_ops::QuantizedW4Matrix,
    ) -> bool {
        let Some(rest) = ceml_name.strip_prefix("blocks.") else {
            return false;
        };
        let Some((idx_s, tail)) = rest.split_once('.') else {
            return false;
        };
        let Ok(idx) = idx_s.parse::<usize>() else {
            return false;
        };
        let Some(blk) = self.blocks.get_mut(idx) else {
            return false;
        };
        match tail {
            "attn.q_proj.weight" => { blk.attn.q_proj.set_w4(w4); true }
            "attn.k_proj.weight" => { blk.attn.k_proj.set_w4(w4); true }
            "attn.v_proj.weight" => { blk.attn.v_proj.set_w4(w4); true }
            "attn.o_proj.weight" => { blk.attn.o_proj.set_w4(w4); true }
            "ffn.gate_proj.weight" => {
                if let Ffn::SwiGLU(ref mut sw) = blk.ffn { sw.gate_proj.set_w4(w4); true } else { false }
            }
            "ffn.up_proj.weight" => {
                if let Ffn::SwiGLU(ref mut sw) = blk.ffn { sw.up_proj.set_w4(w4); true } else { false }
            }
            "ffn.down_proj.weight" => {
                if let Ffn::SwiGLU(ref mut sw) = blk.ffn { sw.down_proj.set_w4(w4); true } else { false }
            }
            _ => false,
        }
    }

    pub fn new_kv_cache(&self) -> KvCache {
        KvCache::new(self.blocks.len())
    }

    pub fn new_smart_cache(
        &self,
        kind: crate::kv_cache::KvCacheKind,
        batch: usize,
        device: &ce_tensor::Device,
    ) -> crate::kv_cache::SmartKvCache {
        crate::kv_cache::SmartKvCache::new(
            kind,
            self.blocks.len(),
            batch,
            self.config.n_kv_heads,
            self.config.head_dim(),
            device,
        )
    }

    /// Construct a calibrated DuoAttention `SmartKvCache` using per-layer retrieval masks returned by
    /// `probe_duo_retrieval_heads`.
    pub fn new_duo_probed_cache(
        &self,
        sink_len: usize,
        recent_len: usize,
        retrieval_masks: &[Vec<bool>],
    ) -> crate::kv_cache::SmartKvCache {
        crate::kv_cache::SmartKvCache::new_duo_probed(
            sink_len,
            recent_len,
            retrieval_masks,
            self.config.head_dim(),
        )
    }

    /// Construct a stacked **DuoAttention + TurboQuant (3b+QJL)** `SmartKvCache` from calibrated masks.
    pub fn new_duo_turboquant_probed_cache(
        &self,
        sink_len: usize,
        recent_len: usize,
        retrieval_masks: &[Vec<bool>],
    ) -> crate::kv_cache::SmartKvCache {
        crate::kv_cache::SmartKvCache::new_duo_turboquant_probed(
            sink_len,
            recent_len,
            retrieval_masks,
            self.config.head_dim(),
        )
    }

    /// Construct a **Fused Zero-Readback GPU-Resident `Duo + TurboQuant` (3b+QJL)** cache!
    pub fn new_duo_turboquant_gpu_cache(
        &self,
        capacity: usize,
        sink_len: usize,
        stream_win: usize,
        recent_fp_len: usize,
        retrieval_masks: &[Vec<bool>],
        device: &ce_tensor::Device,
    ) -> crate::kv_cache::SmartKvCache {
        crate::kv_cache::SmartKvCache::new_duo_turboquant_gpu(
            capacity,
            sink_len,
            stream_win,
            recent_fp_len,
            retrieval_masks,
            self.config.head_dim(),
            device,
        )
    }

    /// Build a fused GPU-native **DuoAttention + KIVI-Q4-GPU** cache with per-layer probed retrieval masks.
    pub fn new_duo_kivi_q4_gpu_cache(
        &self,
        capacity: usize,
        sink_len: usize,
        group_size: usize,
        stream_win: usize,
        retrieval_masks: &[Vec<bool>],
        device: &ce_tensor::Device,
    ) -> crate::kv_cache::SmartKvCache {
        crate::kv_cache::SmartKvCache::new_duo_kivi_q4_gpu(
            capacity,
            sink_len,
            group_size,
            stream_win,
            retrieval_masks,
            self.config.head_dim(),
            device,
        )
    }

    /// **DuoAttention Retrieval-Head Calibration Probe (zero retraining!)**:
    /// Runs ONE single forward pass on `probe_tokens` and scores every `(layer, h_kv)` head by its
    /// peak attention mass placed on the calibration target span `target_span` (e.g. a distant code
    /// inside a calibration prompt) during the last `query_tail` answer-query tokens.
    /// Scoring specifically on the retrieval target (rather than diffuse filler mass) isolates the
    /// true upper-layer induction/copying heads! Returns `(masks, scores)`.
    pub fn probe_duo_retrieval_heads(
        &self,
        probe_tokens: &[u32],
        query_tail: usize,
        target_span: std::ops::Range<usize>,
        keep_frac: f32,
    ) -> Result<(Vec<Vec<bool>>, Vec<Vec<f32>>)> {
        let t = probe_tokens.len();
        let n_layers = self.blocks.len();
        let h_q = self.config.n_heads;
        let h_kv = self.config.n_kv_heads;
        let d = self.config.head_dim();
        let n_rep = h_q / h_kv;
        let scale = 1.0 / (d as f32).sqrt();
        let tail_start = t.saturating_sub(query_tail.max(1));
        let span_s = target_span.start.min(t);
        let span_e = target_span.end.min(t);

        let mut x = self
            .tok_emb
            .forward_ids(probe_tokens, Shape::new(vec![1, t]))?;
        if let Some(pos_emb) = &self.pos_emb {
            let positions: Vec<u32> = (0..t).map(|p| p as u32).collect();
            let pe = pos_emb.forward_ids(&positions, Shape::new(vec![1, t]))?;
            x = x.add(&pe)?;
        }

        let mut scores_per_layer = vec![vec![0.0f32; h_kv]; n_layers];

        for (li, block) in self.blocks.iter().enumerate() {
            let h_in = if block.pre_norm {
                block.norm1.forward(x.clone())?
            } else {
                x.clone()
            };
            let attn = &block.attn;
            let mut q = attn
                .q_proj
                .forward(h_in.clone())?
                .reshape_exact([1, t, h_q, d])?
                .permute(&[0, 2, 1, 3])?;
            let mut k = attn
                .k_proj
                .forward(h_in.clone())?
                .reshape_exact([1, t, h_kv, d])?
                .permute(&[0, 2, 1, 3])?;
            let v = attn
                .v_proj
                .forward(h_in)?
                .reshape_exact([1, t, h_kv, d])?
                .permute(&[0, 2, 1, 3])?;
            if let Some(rope) = &attn.rope {
                q = rope.apply(&q, 0)?;
                k = rope.apply(&k, 0)?;
            }
            let k_exp = k.repeat_kv(n_rep)?;
            let v_exp = v.repeat_kv(n_rep)?;
            let probs = q.matmul_t(&k_exp)?.scale(scale)?.causal_softmax(0)?;

            // Read ONLY the tail query rows `[1, H_q, query_tail, T]` and take max attention mass
            // across GQA query heads onto the calibration needle span!
            let tail_len = t - tail_start;
            let tail_probs = probs.slice(2, tail_start, tail_len)?.to_vec()?;
            for hq in 0..h_q {
                let hkv = hq / n_rep;
                let mut peak_mass = 0.0f32;
                for qi in 0..tail_len {
                    let row_off = (hq * tail_len + qi) * t;
                    let mut m = 0.0f32;
                    for j in span_s..span_e {
                        m += tail_probs[row_off + j];
                    }
                    if m > peak_mass {
                        peak_mass = m;
                    }
                }
                if peak_mass > scores_per_layer[li][hkv] {
                    scores_per_layer[li][hkv] = peak_mass;
                }
            }

            let ctx = probs
                .matmul(&v_exp)?
                .permute(&[0, 2, 1, 3])?
                .reshape_exact([1, t, self.config.d_model])?;
            let attn_out = attn.o_proj.forward(ctx)?;
            x = if block.pre_norm {
                let x1 = x.add(&attn_out)?;
                let h2 = block.norm2.forward(x1.clone())?;
                let h2 = block.ffn.forward(h2)?;
                x1.add(&h2)?
            } else {
                let x1 = block.norm1.forward(x.add(&attn_out)?)?;
                let h2 = block.ffn.forward(x1.clone())?;
                block.norm2.forward(x1.add(&h2)?)?
            };
        }

        // Globally rank all (layer, h_kv) heads and mark top `keep_frac` as Retrieval Heads
        let mut flat: Vec<(usize, usize, f32)> = Vec::with_capacity(n_layers * h_kv);
        for (li, row) in scores_per_layer.iter().enumerate() {
            for (hkv, &sc) in row.iter().enumerate() {
                flat.push((li, hkv, sc));
            }
        }
        flat.sort_by(|a, b| b.2.total_cmp(&a.2));
        let n_keep = ((flat.len() as f32 * keep_frac).round() as usize).clamp(1, flat.len());
        let mut masks = vec![vec![false; h_kv]; n_layers];
        for &(li, hkv, _) in flat.iter().take(n_keep) {
            masks[li][hkv] = true;
        }
        Ok((masks, scores_per_layer))
    }

    /// Forward pass using any `SmartKvCache` variant (PreallocFlash, SlidingSink, QuantizedInt8, Paged).
    pub fn forward_with_smart_cache(
        &self,
        token_ids: &[u32],
        batch: usize,
        seq_len: usize,
        cache: &mut crate::kv_cache::SmartKvCache,
    ) -> Result<Tensor> {
        let pos_offset = cache.seq_len();
        let mut x = self
            .tok_emb
            .forward_ids(token_ids, Shape::new(vec![batch, seq_len]))?;
        if let Some(pos_emb) = &self.pos_emb {
            let positions: Vec<u32> = (0..seq_len).map(|t| (pos_offset + t) as u32).collect();
            let pe = pos_emb.forward_ids(&positions, Shape::new(vec![1, seq_len]))?;
            x = x.add(&pe)?;
        }
        for (i, block) in self.blocks.iter().enumerate() {
            x = block.forward_with_smart_cache(x, &mut cache.layers[i])?;
        }
        let h = self.final_norm.forward(x)?;
        if let Some(head) = &self.lm_head {
            head.forward(h)
        } else {
            self.tok_emb.project_logits(&h)
        }
    }

    /// Forward pass using any `SmartKvCache` returning ONLY the final token's logits `[B, 1, V]`.
    ///
    /// During prefill or batched suffix ingestion (`seq_len > 1`), slicing the hidden state before
    /// `lm_head` skips `(seq_len - 1)` full vocabulary projections (`49,152 × d_model`).
    pub fn forward_with_smart_cache_last(
        &self,
        token_ids: &[u32],
        batch: usize,
        seq_len: usize,
        cache: &mut crate::kv_cache::SmartKvCache,
    ) -> Result<Tensor> {
        let pos_offset = cache.seq_len();
        let mut x = self
            .tok_emb
            .forward_ids(token_ids, Shape::new(vec![batch, seq_len]))?;
        if let Some(pos_emb) = &self.pos_emb {
            let positions: Vec<u32> = (0..seq_len).map(|t| (pos_offset + t) as u32).collect();
            let pe = pos_emb.forward_ids(&positions, Shape::new(vec![1, seq_len]))?;
            x = x.add(&pe)?;
        }
        for (i, block) in self.blocks.iter().enumerate() {
            x = block.forward_with_smart_cache(x, &mut cache.layers[i])?;
        }
        let x_last = if seq_len > 1 {
            x.slice(1, seq_len - 1, 1)?
        } else {
            x
        };
        let h = self.final_norm.forward(x_last)?;
        if let Some(head) = &self.lm_head {
            head.forward(h)
        } else {
            self.tok_emb.project_logits(&h)
        }
    }

    /// Continuous batched single-token decode across `B` concurrent agents (`token_ids.len() == caches.len()`).
    ///
    /// Returns logits `[B, 1, V]`. Every linear, SwiGLU, and `lm_head` projection executes as a single
    /// `M = B` batched GEMM (`W4_GEMM_BATCH` / `W4_FUSED_SWIGLU_BATCH`), sharing one weight read across
    /// all `B` agents even when agents have heterogeneous sequence lengths or KV cache engines.
    pub fn forward_decode_batch(
        &self,
        token_ids: &[u32],
        caches: &mut [&mut crate::kv_cache::SmartKvCache],
    ) -> Result<Tensor> {
        let b = token_ids.len();
        if b == 0 || caches.len() != b {
            return Err(ce_tensor::TensorError::InvalidShape(format!(
                "forward_decode_batch requires non-empty equal lengths: token_ids={}, caches={}",
                b,
                caches.len()
            )));
        }
        if b == 1 {
            return self.forward_with_smart_cache_last(token_ids, 1, 1, caches[0]);
        }
        let mut x = self
            .tok_emb
            .forward_ids(token_ids, Shape::new(vec![b, 1]))?;
        if let Some(pos_emb) = &self.pos_emb {
            let positions: Vec<u32> = caches.iter().map(|c| c.seq_len() as u32).collect();
            let pe = pos_emb.forward_ids(&positions, Shape::new(vec![b, 1]))?;
            x = x.add(&pe)?;
        }
        for (i, block) in self.blocks.iter().enumerate() {
            let mut layer_caches: Vec<&mut crate::kv_cache::SmartLayerKvCache> =
                caches.iter_mut().map(|c| &mut c.layers[i]).collect();
            x = block.forward_decode_batch(x, &mut layer_caches)?;
        }
        let h = self.final_norm.forward(x)?;
        if let Some(head) = &self.lm_head {
            head.forward(h)
        } else {
            self.tok_emb.project_logits(&h)
        }
    }

    /// Compute final hidden states `[B, T, d_model]` (useful when composing downstream heads).
    pub fn hidden_states(
        &self,
        token_ids: &[u32],
        batch: usize,
        seq_len: usize,
        mut cache: Option<&mut KvCache>,
    ) -> Result<Tensor> {
        let pos_offset = cache.as_ref().map(|c| c.seq_len()).unwrap_or(0);
        let mut x = self
            .tok_emb
            .forward_ids(token_ids, Shape::new(vec![batch, seq_len]))?;

        if let Some(pos_emb) = &self.pos_emb {
            let positions: Vec<u32> = (0..seq_len).map(|t| (pos_offset + t) as u32).collect();
            let pe = pos_emb.forward_ids(&positions, Shape::new(vec![1, seq_len]))?;
            x = x.add(&pe)?;
        }

        for (i, block) in self.blocks.iter().enumerate() {
            let layer_cache = cache.as_deref_mut().map(|c| &mut c.layers[i]);
            x = block.forward_with_cache(x, layer_cache)?;
        }

        self.final_norm.forward(x)
    }

    /// Forward pass returning vocabulary logits `[B, T, vocab_size]`.
    pub fn forward_tokens(
        &self,
        token_ids: &[u32],
        batch: usize,
        seq_len: usize,
    ) -> Result<Tensor> {
        self.forward_with_cache(token_ids, batch, seq_len, None)
    }

    /// Forward pass with optional KV-cache returning logits `[B, T, vocab_size]`.
    pub fn forward_with_cache(
        &self,
        token_ids: &[u32],
        batch: usize,
        seq_len: usize,
        cache: Option<&mut KvCache>,
    ) -> Result<Tensor> {
        let h = self.hidden_states(token_ids, batch, seq_len, cache)?;
        if let Some(head) = &self.lm_head {
            head.forward(h)
        } else {
            self.tok_emb.project_logits(&h)
        }
    }

    /// Extract raw hidden states `[B, T, d_model]` right after block `tap_layer` (0-indexed).
    /// Used by **Plato's Key** (Orthogonal Procrustes latent alignment) and heterogeneous multi-model MoE!
    pub fn hidden_at_layer(
        &self,
        token_ids: &[u32],
        batch: usize,
        seq_len: usize,
        tap_layer: usize,
    ) -> Result<Tensor> {
        let mut x = self
            .tok_emb
            .forward_ids(token_ids, Shape::new(vec![batch, seq_len]))?;
        if let Some(pos_emb) = &self.pos_emb {
            let positions: Vec<u32> = (0..seq_len).map(|t| t as u32).collect();
            let pe = pos_emb.forward_ids(&positions, Shape::new(vec![1, seq_len]))?;
            x = x.add(&pe)?;
        }
        let stop = (tap_layer + 1).min(self.blocks.len());
        for block in &self.blocks[..stop] {
            x = block.forward_with_cache(x, None)?;
        }
        Ok(x)
    }

    /// **Plato's Key Functional Layer Swap / Latent Thought Injection**:
    /// Runs blocks `0..=swap_layer`, blends/replaces `hidden[0, swap_pos, :]` with
    /// `(1 - alpha) * h + alpha * injected_vec` (where `alpha = 1.0` is an exact full layer swap
    /// and `0 < alpha < 1` is MoE latent residual injection), then continues through remaining
    /// blocks to produce vocabulary logits `[B, T, vocab_size]`.
    pub fn forward_with_layer_swap(
        &self,
        token_ids: &[u32],
        batch: usize,
        seq_len: usize,
        swap_layer: usize,
        swap_pos: usize,
        injected_vec: &[f32],
        alpha: f32,
    ) -> Result<Tensor> {
        let device = self.tok_emb.weight.device().clone();
        let d = self.config.d_model;
        let mut x = self
            .tok_emb
            .forward_ids(token_ids, Shape::new(vec![batch, seq_len]))?;
        if let Some(pos_emb) = &self.pos_emb {
            let positions: Vec<u32> = (0..seq_len).map(|t| t as u32).collect();
            let pe = pos_emb.forward_ids(&positions, Shape::new(vec![1, seq_len]))?;
            x = x.add(&pe)?;
        }
        let stop = (swap_layer + 1).min(self.blocks.len());
        for block in &self.blocks[..stop] {
            x = block.forward_with_cache(x, None)?;
        }
        if batch == 1 && swap_pos < seq_len && injected_vec.len() == d {
            let mut h_data = x.to_vec()?;
            let off = swap_pos * d;
            let keep = 1.0 - alpha;
            for j in 0..d {
                h_data[off + j] = keep * h_data[off + j] + alpha * injected_vec[j];
            }
            x = Tensor::from_vec(h_data, Shape::new(vec![batch, seq_len, d]), &device)?;
        }
        for block in &self.blocks[stop..] {
            x = block.forward_with_cache(x, None)?;
        }
        let h = self.final_norm.forward(x)?;
        if let Some(head) = &self.lm_head {
            head.forward(h)
        } else {
            self.tok_emb.project_logits(&h)
        }
    }

    /// Compute next-token cross-entropy loss given `input_ids: [B * T]` and `target_ids: [B * T]`.
    pub fn loss(
        &self,
        input_ids: &[u32],
        target_ids: &[u32],
        batch: usize,
        seq_len: usize,
        ignore_index: u32,
    ) -> Result<Tensor> {
        let logits = self.forward_tokens(input_ids, batch, seq_len)?;
        logits.cross_entropy(target_ids, ignore_index)
    }
}

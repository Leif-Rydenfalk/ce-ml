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

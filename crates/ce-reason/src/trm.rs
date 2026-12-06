//! **Tiny Recursive Model (TRM)** — Faithful from-scratch implementation of
//! *"Less is More: Recursive Reasoning with Tiny Networks"* (Jolicoeur-Martineau, Samsung SAIL, Oct 2025).
//!
//! Architecture:
//! - A single ultra-compact **2-layer Transformer network (`f_net`)** (~0.2M–1M params).
//! - Maintains TWO persistent latent states over the sequence:
//!   - `z`: silent latent reasoning state
//!   - `y`: current working solution representation
//! - At each outer supervision step `s in 1..=N_sup`:
//!   - Runs `n_latent` inner silent thinking loops: `z <- f_net(x + y + z)`
//!   - Updates the solution state: `y <- f_net(y + z)`
//!   - Projects `y` through the output head for **deep supervision** at every step `s`!
//! - Also exposes `reason_in_latent_space()` so external LLMs can plug directly into TRM's
//!   recursive latent reasoning brain via `LatentBridge` without converting to text tokens!

use ce_nn::{
    Embedding, FfnKind, Linear, Module, NormKind, RmsNorm, TransformerBlock, TransformerConfig,
    VarBuilder,
};
use ce_tensor::{Result, Shape, Tensor};

use crate::grid_bench::{GRID_CELLS, NUM_COLORS};

#[derive(Debug, Clone)]
pub struct TrmConfig {
    pub vocab_size: usize,
    pub seq_len: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    /// Number of layers in the tiny shared network `f_net` (paper recommends 2!).
    pub n_layers: usize,
    /// Inner silent latent recursion loops `n` per supervision step.
    pub n_latent_steps: usize,
    /// Outer deep-supervision refinement steps `N_sup`.
    pub n_sup_steps: usize,
    pub num_classes: usize,
}

impl Default for TrmConfig {
    fn default() -> Self {
        Self {
            vocab_size: NUM_COLORS + 6, // 8 colors + 6 rule tokens
            seq_len: 1 + GRID_CELLS,    // 17 tokens
            d_model: 96,
            n_heads: 4,
            d_ff: 256,
            n_layers: 2, // TRM paper: "Less is More" -> 2-layer tiny network!
            n_latent_steps: 2,
            n_sup_steps: 3,
            num_classes: NUM_COLORS,
        }
    }
}

/// Tiny 2-layer Recursive Reasoning Model (`TRM`).
#[derive(Clone, Debug)]
pub struct TinyRecursiveModel {
    pub config: TrmConfig,
    pub tok_emb: Embedding,
    pub pos_emb: Embedding,
    /// Learnable initial latent state `z_0: [1, 1, d_model]`.
    pub z_init: Tensor,
    /// Learnable initial working answer state `y_0: [1, 1, d_model]`.
    pub y_init: Tensor,
    /// The SINGLE tiny 2-layer shared network `f_net` applied recursively!
    pub f_layers: Vec<TransformerBlock>,
    pub out_norm: RmsNorm,
    pub cell_head: Linear,
    pub halt_head: Linear,
}

impl TinyRecursiveModel {
    pub fn new(config: TrmConfig, vb: VarBuilder) -> Result<Self> {
        let tok_emb = Embedding::new(config.vocab_size, config.d_model, vb.pp("tok_emb"))?;
        let pos_emb = Embedding::new(config.seq_len + 16, config.d_model, vb.pp("pos_emb"))?;
        let z_init = vb.var("z_init", [1, 1, config.d_model], ce_nn::Init::ScaledNormal(0.02))?;
        let y_init = vb.var("y_init", [1, 1, config.d_model], ce_nn::Init::ScaledNormal(0.02))?;

        let tcfg = TransformerConfig {
            vocab_size: config.vocab_size,
            d_model: config.d_model,
            n_layers: config.n_layers,
            n_heads: config.n_heads,
            n_kv_heads: config.n_heads,
            d_ff: config.d_ff,
            max_seq_len: config.seq_len + 16,
            norm_kind: NormKind::RmsNorm,
            ffn_kind: FfnKind::SwiGLU,
            pre_norm: true,
            use_rope: false,
            rope_theta: 10_000.0,
            causal: false, // Full bidirectional 2D spatial reasoning!
            use_bias: false,
            tie_embeddings: false,
            norm_eps: 1e-5,
        };

        let mut f_layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            f_layers.push(TransformerBlock::new(&tcfg, None, vb.pp("f_net").pp(i))?);
        }
        let out_norm = RmsNorm::new(config.d_model, 1e-5, vb.pp("out_norm"))?;
        let cell_head = Linear::new(config.d_model, config.num_classes, vb.pp("cell_head"))?;
        let halt_head = Linear::new(config.d_model, 1, vb.pp("halt_head"))?;

        Ok(Self {
            config,
            tok_emb,
            pos_emb,
            z_init,
            y_init,
            f_layers,
            out_norm,
            cell_head,
            halt_head,
        })
    }

    fn apply_f_net(&self, mut h: Tensor) -> Result<Tensor> {
        for layer in &self.f_layers {
            h = layer.forward(h)?;
        }
        Ok(h)
    }

    /// Core recursive latent reasoning engine: takes ANY continuous input latent `x: [B, T, d_model]`
    /// and returns the sequence of refined solution states `[y_1, y_2, ..., y_{N_sup}]`!
    ///
    /// Used BOTH standalone for visual puzzles AND inside our multi-model cooperative latent system!
    pub fn reason_latent(&self, x: &Tensor, n_sup: usize) -> Result<Vec<Tensor>> {
        let dims = x.dims();
        let (b, t, d) = (dims[0], dims[1], dims[2]);
        let zeros = Tensor::zeros([b, t, d], &x.device());
        let mut z = zeros.add(&self.z_init)?;
        let mut y = zeros.add(&self.y_init)?;

        let mut states = Vec::with_capacity(n_sup);
        for _sup in 0..n_sup {
            // Inner silent thinking recursions: z <- f_net(x + y + z)
            for _lat in 0..self.config.n_latent_steps {
                let inp = x.add(&y)?.add(&z)?;
                z = self.apply_f_net(inp)?;
            }
            // Outer solution update: y <- f_net(y + z)
            let y_in = y.add(&z)?;
            y = self.apply_f_net(y_in)?;
            states.push(self.out_norm.forward(y.clone())?);
        }
        Ok(states)
    }

    /// Encode discrete grid + rule token IDs `[B, 1 + 16]` into continuous latent `x`.
    pub fn encode_tokens(&self, in_ids: &[u32], batch: usize, seq_len: usize) -> Result<Tensor> {
        let tok = self
            .tok_emb
            .forward_ids(in_ids, Shape::new(vec![batch, seq_len]))?;
        let positions: Vec<u32> = (0..seq_len as u32).collect();
        let pos = self
            .pos_emb
            .forward_ids(&positions, Shape::new(vec![1, seq_len]))?;
        tok.add(&pos)
    }

    /// Run `n_sup` recursive supervision steps on visual puzzles and return per-step cell logits
    /// `[B, 16, num_classes]` for each refinement step `1..=n_sup`.
    pub fn forward_steps(
        &self,
        in_ids: &[u32],
        batch: usize,
        n_sup: usize,
    ) -> Result<Vec<Tensor>> {
        let seq_len = 1 + GRID_CELLS;
        let x = self.encode_tokens(in_ids, batch, seq_len)?;
        let y_states = self.reason_latent(&x, n_sup)?;
        let mut all_logits = Vec::with_capacity(n_sup);
        for y in y_states {
            // Slice out the 16 spatial grid cells (skipping index 0 which is the rule token)
            let grid_y = y.slice(1, 1, GRID_CELLS)?;
            all_logits.push(self.cell_head.forward(grid_y)?);
        }
        Ok(all_logits)
    }

    /// Deep supervision loss across ALL `n_sup` recursive refinement steps (weighted slightly higher
    /// on later steps so iterative self-correction is rewarded!).
    pub fn deep_supervision_loss(
        &self,
        in_ids: &[u32],
        tgt_cells: &[u32],
        batch: usize,
    ) -> Result<Tensor> {
        let step_logits = self.forward_steps(in_ids, batch, self.config.n_sup_steps)?;
        let n = step_logits.len() as f32;
        let mut total: Option<Tensor> = None;
        for (i, logits) in step_logits.into_iter().enumerate() {
            let weight = ((i + 1) as f32) / (n * (n + 1.0) * 0.5);
            let l = logits.cross_entropy(tgt_cells, u32::MAX)?.scale(weight)?;
            total = Some(match total {
                Some(acc) => acc.add(&l)?,
                None => l,
            });
        }
        Ok(total.unwrap())
    }
}

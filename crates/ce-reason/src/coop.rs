//! **3-System Multimodal Cooperative Shared-Latent Architecture**:
//!
//! Combines THREE completely separate neural systems with DIFFERENT hidden dimensions and
//! architectures that cooperate directly in **raw continuous latent space** (NOT text tokens!)
//! via Rosetta / Platonic `LatentBridge` multidimensional matrix transforms:
//!
//! 1. **System 1 — Multimodal Vision+Text LLM (`d = 80`)**: encodes BOTH 2D visual grids
//!    (via a learned spatial patch/color Vision Encoder) AND rule/instruction context.
//! 2. **System 2 — Tiny Recursive Visual Reasoning Brain (`TRM`, `d = 96`, 2-layer recursive)**:
//!    receives System 1's aligned raw latent world state via `LatentBridge`, thinks silently for
//!    `N_sup` recursive continuous-latent loops (`z <- f(x + y + z)`, `y <- f(y + z)`), and
//!    writes its refined reasoning state back into the Shared Universal Latent Space `U`!
//! 3. **System 3 — Specialist Cooperative LLM (`d = 64`)**: a second independent Transformer
//!    that reads the fused continuous latents from BOTH System 1 AND the TRM Reasoning Brain
//!    via `LatentBridge` and produces BOTH:
//!    - The exact solved **2D visual output grid** (`[B, 16, 8]`)
//!    - The **multimodal reasoning answer** (`bottom_row_count` class `[B, 5]`)!
//!
//! Trained END-TO-END on GPU: gradients flow from the task loss through System 3 -> LatentBridge
//! -> TRM recursive loops -> LatentBridge -> System 1, so the LLMs genuinely learn to USE the
//! recursive reasoning brain in latent space!

use ce_nn::{
    Embedding, FfnKind, Linear, Module, NormKind, RmsNorm, TransformerBlock, TransformerConfig,
    VarBuilder,
};
use ce_tensor::{Result, Shape, Tensor};

use crate::bridge::{universal_alignment_loss, LatentBridge};
use crate::grid_bench::{GRID_CELLS, GRID_H, GRID_W, NUM_COLORS};
use crate::trm::{TinyRecursiveModel, TrmConfig};

/// Multimodal 2D Visual Grid Encoder with separate learned row, column, and pixel-color embeddings
/// plus a spatial projection — giving any LLM native 2D vision perception!
#[derive(Clone, Debug)]
pub struct VisionGridEncoder {
    pub color_emb: Embedding,
    pub row_emb: Embedding,
    pub col_emb: Embedding,
    pub proj: Linear,
    pub norm: RmsNorm,
}

impl VisionGridEncoder {
    pub fn new(d_model: usize, vb: VarBuilder) -> Result<Self> {
        let color_emb = Embedding::new(NUM_COLORS + 6, d_model, vb.pp("color_emb"))?;
        let row_emb = Embedding::new(GRID_H + 1, d_model, vb.pp("row_emb"))?;
        let col_emb = Embedding::new(GRID_W + 1, d_model, vb.pp("col_emb"))?;
        let proj = Linear::new(d_model, d_model, vb.pp("proj"))?;
        let norm = RmsNorm::new(d_model, 1e-5, vb.pp("norm"))?;
        Ok(Self {
            color_emb,
            row_emb,
            col_emb,
            proj,
            norm,
        })
    }

    /// Encode `[B, 1 + 16]` (rule token + 4x4 visual grid) into `[B, 17, d_model]` with 2D coords!
    pub fn forward_grid(&self, in_ids: &[u32], batch: usize) -> Result<Tensor> {
        let seq_len = 1 + GRID_CELLS;
        let tok = self
            .color_emb
            .forward_ids(in_ids, Shape::new(vec![batch, seq_len]))?;

        let mut rows = vec![GRID_H as u32]; // index 0 = rule token special coord
        let mut cols = vec![GRID_W as u32];
        for r in 0..GRID_H {
            for c in 0..GRID_W {
                rows.push(r as u32);
                cols.push(c as u32);
            }
        }
        let r_e = self
            .row_emb
            .forward_ids(&rows, Shape::new(vec![1, seq_len]))?;
        let c_e = self
            .col_emb
            .forward_ids(&cols, Shape::new(vec![1, seq_len]))?;
        let fused = tok.add(&r_e)?.add(&c_e)?;
        self.norm.forward(self.proj.forward(fused)?)
    }
}

fn make_transformer_stack(
    d_model: usize,
    n_layers: usize,
    n_heads: usize,
    vb: VarBuilder,
) -> Result<Vec<TransformerBlock>> {
    let cfg = TransformerConfig {
        vocab_size: NUM_COLORS + 6,
        d_model,
        n_layers,
        n_heads,
        n_kv_heads: n_heads,
        d_ff: d_model * 3,
        max_seq_len: 32,
        norm_kind: NormKind::RmsNorm,
        ffn_kind: FfnKind::SwiGLU,
        pre_norm: true,
        use_rope: false,
        rope_theta: 10_000.0,
        causal: false,
        use_bias: false,
        tie_embeddings: false,
        norm_eps: 1e-5,
    };
    let mut blocks = Vec::with_capacity(n_layers);
    for i in 0..n_layers {
        blocks.push(TransformerBlock::new(&cfg, None, vb.pp(i))?);
    }
    Ok(blocks)
}

/// Baseline **Solo Multimodal LLM** (NO recursive reasoning brain) for direct ablation comparison!
#[derive(Clone, Debug)]
pub struct SoloMultimodalLLM {
    pub vision: VisionGridEncoder,
    pub blocks: Vec<TransformerBlock>,
    pub norm: RmsNorm,
    pub cell_head: Linear,
    pub count_head: Linear,
}

impl SoloMultimodalLLM {
    pub fn new(d_model: usize, n_layers: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            vision: VisionGridEncoder::new(d_model, vb.pp("vision"))?,
            blocks: make_transformer_stack(d_model, n_layers, 4, vb.pp("blocks"))?,
            norm: RmsNorm::new(d_model, 1e-5, vb.pp("norm"))?,
            cell_head: Linear::new(d_model, NUM_COLORS, vb.pp("cell_head"))?,
            count_head: Linear::new(d_model, GRID_W + 1, vb.pp("count_head"))?,
        })
    }

    pub fn forward(&self, in_ids: &[u32], batch: usize) -> Result<(Tensor, Tensor)> {
        let mut h = self.vision.forward_grid(in_ids, batch)?;
        for blk in &self.blocks {
            h = blk.forward(h)?;
        }
        h = self.norm.forward(h)?;
        let grid_h = h.slice(1, 1, GRID_CELLS)?;
        let rule_h = h.slice(1, 0, 1)?.reshape_exact([batch, h.dims()[2]])?;
        Ok((
            self.cell_head.forward(grid_h)?,
            self.count_head.forward(rule_h)?,
        ))
    }

    pub fn loss(
        &self,
        in_ids: &[u32],
        tgt_cells: &[u32],
        tgt_counts: &[u32],
        batch: usize,
    ) -> Result<Tensor> {
        let (cell_logits, count_logits) = self.forward(in_ids, batch)?;
        let l_grid = cell_logits.cross_entropy(tgt_cells, u32::MAX)?;
        let l_cnt = count_logits.cross_entropy(tgt_counts, u32::MAX)?;
        l_grid.add(&l_cnt.scale(0.3)?)
    }
}

/// **3-System Cooperative Shared-Latent Brain**:
/// - **System 1**: Multimodal Vision+Text LLM (`d = 80`)
/// - **System 2**: Tiny Recursive Visual Reasoning Brain (`TRM`, `d = 96`, 2 layers × 3 recursive steps)
/// - **System 3**: Second Specialist LLM (`d = 64`)
/// All aligned in a **Shared Universal Latent Space `U` (`d_u = 64`)** via **Rosetta `LatentBridge`**
/// multidimensional matrix transforms with Procrustes orthogonality regularization!
#[derive(Clone, Debug)]
pub struct CooperativeLatentBrain {
    // System 1: Multimodal Vision+Text LLM (d = d_llm1)
    pub llm1_vision: VisionGridEncoder,
    pub llm1_blocks: Vec<TransformerBlock>,
    pub bridge_llm1: LatentBridge,

    // System 2: Tiny Recursive Visual Reasoning Brain (TRM, d = d_trm)
    pub trm: TinyRecursiveModel,
    pub bridge_trm: LatentBridge,

    // System 3: Specialist Cooperative LLM (d = d_llm2)
    pub bridge_llm2: LatentBridge,
    pub llm2_blocks: Vec<TransformerBlock>,
    pub llm2_norm: RmsNorm,
    pub cell_head: Linear,
    pub count_head: Linear,
}

impl CooperativeLatentBrain {
    pub fn new(
        d_llm1: usize,
        d_trm: usize,
        d_llm2: usize,
        d_universal: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let llm1_vision = VisionGridEncoder::new(d_llm1, vb.pp("llm1").pp("vision"))?;
        let llm1_blocks = make_transformer_stack(d_llm1, 2, 4, vb.pp("llm1").pp("blocks"))?;
        let bridge_llm1 = LatentBridge::new(d_llm1, d_universal, vb.pp("bridge_llm1"))?;

        let trm_cfg = TrmConfig {
            d_model: d_trm,
            n_heads: 4,
            d_ff: d_trm * 3,
            n_layers: 2,
            n_latent_steps: 2,
            n_sup_steps: 3,
            ..Default::default()
        };
        let trm = TinyRecursiveModel::new(trm_cfg, vb.pp("trm_brain"))?;
        let bridge_trm = LatentBridge::new(d_trm, d_universal, vb.pp("bridge_trm"))?;

        let bridge_llm2 = LatentBridge::new(d_llm2, d_universal, vb.pp("bridge_llm2"))?;
        let llm2_blocks = make_transformer_stack(d_llm2, 2, 4, vb.pp("llm2").pp("blocks"))?;
        let llm2_norm = RmsNorm::new(d_llm2, 1e-5, vb.pp("llm2").pp("norm"))?;
        let cell_head = Linear::new(d_llm2, NUM_COLORS, vb.pp("llm2").pp("cell_head"))?;
        let count_head = Linear::new(d_llm2, GRID_W + 1, vb.pp("llm2").pp("count_head"))?;

        Ok(Self {
            llm1_vision,
            llm1_blocks,
            bridge_llm1,
            trm,
            bridge_trm,
            bridge_llm2,
            llm2_blocks,
            llm2_norm,
            cell_head,
            count_head,
        })
    }

    /// Cooperative raw-latent forward pass (ZERO token bottleneck between models!):
    /// Returns `(final_cell_logits, final_count_logits, trm_step_logits, u_llm1, u_trm, u_llm2)`.
    pub fn forward_coop(
        &self,
        in_ids: &[u32],
        batch: usize,
    ) -> Result<(Tensor, Tensor, Vec<Tensor>, Tensor, Tensor, Tensor)> {
        // 1. System 1 (Multimodal Vision+Text LLM) encodes 2D visual grid + instruction
        let mut h1 = self.llm1_vision.forward_grid(in_ids, batch)?;
        for blk in &self.llm1_blocks {
            h1 = blk.forward(h1)?;
        }
        // Transform System 1 world-model state into Shared Universal Latent Space U!
        let u1 = self.bridge_llm1.encode_to_universal(&h1)?;

        // 2. Transform Shared Space U -> System 2 (TRM Visual Reasoning Brain) latent space!
        let trm_x = self.bridge_trm.decode_from_universal(&u1)?;
        // TRM thinks silently in continuous latent space across N_sup recursive cycles!
        let trm_states = self.trm.reason_latent(&trm_x, self.trm.config.n_sup_steps)?;
        let mut trm_step_logits = Vec::with_capacity(trm_states.len());
        for st in &trm_states {
            let gy = st.slice(1, 1, GRID_CELLS)?;
            trm_step_logits.push(self.trm.cell_head.forward(gy)?);
        }
        let trm_final = trm_states.last().unwrap();
        // Project TRM's refined thought state back into Shared Universal Latent Space U!
        let u_trm = self.bridge_trm.encode_to_universal(trm_final)?;

        // 3. Fuse System 1's context + TRM's recursive reasoning in Shared Universal Space U
        //    and transform into System 3 (Specialist Cooperative LLM)'s latent space!
        let u_joint = u1.add(&u_trm)?.scale(0.5)?;
        let h2_in = self.bridge_llm2.decode_from_universal(&u_joint)?;
        // Residual feedback from TRM reasoning directly into Specialist LLM
        let mut h2 = self.bridge_llm2.fuse_into(&h2_in, &u_trm)?;
        for blk in &self.llm2_blocks {
            h2 = blk.forward(h2)?;
        }
        let h2 = self.llm2_norm.forward(h2)?;
        let u2 = self.bridge_llm2.encode_to_universal(&h2)?;

        let grid_h = h2.slice(1, 1, GRID_CELLS)?;
        let rule_h = h2.slice(1, 0, 1)?.reshape_exact([batch, h2.dims()[2]])?;
        let cell_logits = self.cell_head.forward(grid_h)?;
        let count_logits = self.count_head.forward(rule_h)?;

        Ok((cell_logits, count_logits, trm_step_logits, u1, u_trm, u2))
    }

    /// Joint multi-system end-to-end training loss:
    /// - Task loss on final cooperative grid & multimodal answer
    /// - TRM deep supervision loss across all recursive steps
    /// - Rosetta / Platonic alignment loss in Shared Space U
    /// - Procrustes orthogonality regularization across all 3 `LatentBridge` transforms!
    pub fn joint_loss(
        &self,
        in_ids: &[u32],
        tgt_cells: &[u32],
        tgt_counts: &[u32],
        batch: usize,
    ) -> Result<Tensor> {
        let (cell_logits, count_logits, trm_steps, u1, u_trm, u2) =
            self.forward_coop(in_ids, batch)?;

        // 1. Primary cooperative task loss
        let l_grid = cell_logits.cross_entropy(tgt_cells, u32::MAX)?;
        let l_cnt = count_logits.cross_entropy(tgt_counts, u32::MAX)?;

        // 2. Deep supervision on the TRM reasoning brain's intermediate recursive steps
        let mut l_trm_acc: Option<Tensor> = None;
        let n = trm_steps.len() as f32;
        for logits in trm_steps {
            let l = logits.cross_entropy(tgt_cells, u32::MAX)?.scale(1.0 / n)?;
            l_trm_acc = Some(match l_trm_acc {
                Some(a) => a.add(&l)?,
                None => l,
            });
        }
        let l_trm = l_trm_acc.unwrap();

        // 3. Rosetta / Platonic shared-latent alignment + orthogonality regularization
        let l_align = universal_alignment_loss(&u_trm, &u2)?
            .add(&universal_alignment_loss(&u1, &u_trm)?.scale(0.1)?)?;
        let l_ortho = self
            .bridge_llm1
            .orthogonality_loss()?
            .add(&self.bridge_trm.orthogonality_loss()?)?
            .add(&self.bridge_llm2.orthogonality_loss()?)?;

        l_grid
            .add(&l_cnt.scale(0.3)?)?
            .add(&l_trm.scale(0.4)?)?
            .add(&l_align.scale(0.05)?)?
            .add(&l_ortho.scale(0.02)?)
    }
}

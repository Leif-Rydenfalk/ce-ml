//! Three completely different Specialist Transformer Cortices + Prefrontal Looped Orchestrator
//! + Live Test-Time Training (TTT) over raw continuous latent space!
//!
//! Cortical Architecture (4 heterogeneous Transformer systems cooperating on GPU):
//! 1. **VisualCortex** (`d=80`): Bidirectional 2D-spatial Looped Transformer (`RmsNorm + SwiGLU`, 3 loops)
//! 2. **MathCortex**   (`d=96`): Pre-Norm GQA (4:2) + RoPE Looped Transformer (`RmsNorm + SwiGLU`, 3 loops)
//! 3. **LeanCortex**   (`d=64`): Post-Norm `LayerNorm` + **MoE(3)** Transformer (specialized for Lean 4 proofs!)
//! 4. **PrefrontalLoopedOrchestrator** (`d=112`): A **Looped Transformer** (`K=4` loops) trained from
//!    scratch with a **Dynamic Cortical Router** that distributes work across all 3 specialist
//!    cortices IN PARALLEL in raw continuous latent space via Rosetta `LatentBridge` matrices!

use ce_nn::{
    Embedding, FfnKind, Init, Linear, Module, NormKind, RmsNorm, RotaryEmbedding,
    TransformerBlock, TransformerConfig, VarBuilder,
};
use ce_reason::{LatentBridge, VisionGridEncoder, GRID_CELLS, NUM_COLORS};
use ce_tensor::{Result, Shape, Tensor};

use crate::tasks::{BRAIN_VOCAB, COMP_SEQ_LEN, LEAN_NUM_TACTICS};

#[inline]
fn h_dev(t: &Tensor) -> ce_tensor::Device {
    t.device()
}

// ── Cortex 1: Visual Spatial Cortex (Looped 2D Transformer, d = 80) ─────────

#[derive(Clone, Debug)]
pub struct VisualCortex {
    pub vision: VisionGridEncoder,
    pub loop_block: TransformerBlock, // Shared looped Transformer block!
    pub norm: RmsNorm,
    pub cell_head: Linear,
    pub n_loops: usize,
    pub d_model: usize,
}

impl VisualCortex {
    pub fn new(d_model: usize, n_loops: usize, vb: VarBuilder) -> Result<Self> {
        let cfg = TransformerConfig {
            vocab_size: BRAIN_VOCAB,
            d_model,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 4,
            d_ff: d_model * 3,
            max_seq_len: 64,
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
        Ok(Self {
            vision: VisionGridEncoder::new(d_model, vb.pp("vision"))?,
            loop_block: TransformerBlock::new(&cfg, None, vb.pp("loop_block"))?,
            norm: RmsNorm::new(d_model, 1e-5, vb.pp("norm"))?,
            cell_head: Linear::new(d_model, NUM_COLORS, vb.pp("cell_head"))?,
            n_loops,
            d_model,
        })
    }

    /// Looped latent thinking: runs `n_loops` recurrent passes with input-injection `h <- block(h + x)`.
    /// Directly callable by the Prefrontal Orchestrator in raw continuous latent space!
    pub fn think_latent(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        for _ in 0..self.n_loops {
            let inp = h.add(x)?;
            h = self.loop_block.forward(inp)?;
        }
        self.norm.forward(h)
    }

    pub fn forward_grid(&self, in_ids: &[u32], batch: usize) -> Result<Tensor> {
        let x = self.vision.forward_grid(in_ids, batch)?;
        let h = self.think_latent(&x)?;
        let grid_h = h.slice(1, 1, GRID_CELLS)?;
        self.cell_head.forward(grid_h)
    }
}

// ── Cortex 2: Symbolic Math Cortex (GQA + RoPE Looped Transformer, d = 96) ──

#[derive(Clone, Debug)]
pub struct MathCortex {
    pub tok_emb: Embedding,
    pub loop_block: TransformerBlock, // GQA (4:2) + RoPE looped block!
    pub norm: RmsNorm,
    pub ans_head: Linear,
    pub n_loops: usize,
    pub d_model: usize,
}

impl MathCortex {
    pub fn new(d_model: usize, n_loops: usize, vb: VarBuilder) -> Result<Self> {
        let cfg = TransformerConfig {
            vocab_size: BRAIN_VOCAB,
            d_model,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2, // Grouped-Query Attention (distinct architecture!)
            d_ff: d_model * 3,
            max_seq_len: 64,
            norm_kind: NormKind::RmsNorm,
            ffn_kind: FfnKind::SwiGLU,
            pre_norm: true,
            use_rope: true,
            rope_theta: 10_000.0,
            causal: false,
            use_bias: false,
            tie_embeddings: false,
            norm_eps: 1e-5,
        };
        let rope = RotaryEmbedding::new(cfg.head_dim(), cfg.max_seq_len, cfg.rope_theta, vb.device())?;
        Ok(Self {
            tok_emb: Embedding::new(BRAIN_VOCAB, d_model, vb.pp("tok_emb"))?,
            loop_block: TransformerBlock::new(&cfg, Some(rope), vb.pp("loop_block"))?,
            norm: RmsNorm::new(d_model, 1e-5, vb.pp("norm"))?,
            ans_head: Linear::new(d_model, 32, vb.pp("ans_head"))?,
            n_loops,
            d_model,
        })
    }

    pub fn think_latent(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        for _ in 0..self.n_loops {
            let inp = h.add(x)?;
            h = self.loop_block.forward(inp)?;
        }
        self.norm.forward(h)
    }

    pub fn forward_math(&self, tok_ids: &[u32], batch: usize, seq_len: usize) -> Result<Tensor> {
        let x = self
            .tok_emb
            .forward_ids(tok_ids, Shape::new(vec![batch, seq_len]))?;
        let h = self.think_latent(&x)?;
        let pooled = h.mean_axis(1, false)?;
        self.ans_head.forward(pooled)
    }
}

// ── Cortex 3: Lean 4 Proof Cortex (Post-Norm LayerNorm + MoE(3) Transformer, d = 64) ──

#[derive(Clone, Debug)]
pub struct LeanCortex {
    pub tok_emb: Embedding,
    pub pos_emb: Embedding,
    pub blocks: Vec<TransformerBlock>, // Post-Norm LayerNorm + Mixture-of-Experts(3)!
    pub tactic_head: Linear,
    pub d_model: usize,
}

impl LeanCortex {
    pub fn new(d_model: usize, vb: VarBuilder) -> Result<Self> {
        let cfg = TransformerConfig {
            vocab_size: BRAIN_VOCAB,
            d_model,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 4,
            d_ff: d_model * 2,
            max_seq_len: 64,
            norm_kind: NormKind::LayerNorm,       // Distinct norm!
            ffn_kind: FfnKind::MoE { n_experts: 3 }, // Distinct MoE architecture!
            pre_norm: false,                      // Distinct Post-Norm topology!
            use_rope: false,
            rope_theta: 10_000.0,
            causal: false,
            use_bias: true,
            tie_embeddings: false,
            norm_eps: 1e-5,
        };
        let mut blocks = Vec::new();
        for i in 0..2 {
            blocks.push(TransformerBlock::new(&cfg, None, vb.pp("blocks").pp(i))?);
        }
        Ok(Self {
            tok_emb: Embedding::new(BRAIN_VOCAB, d_model, vb.pp("tok_emb"))?,
            pos_emb: Embedding::new(64, d_model, vb.pp("pos_emb"))?,
            blocks,
            tactic_head: Linear::new(d_model, LEAN_NUM_TACTICS, vb.pp("tactic_head"))?,
            d_model,
        })
    }

    pub fn think_latent(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        for blk in &self.blocks {
            h = blk.forward(h)?;
        }
        Ok(h)
    }

    pub fn forward_lean(&self, tok_ids: &[u32], batch: usize, seq_len: usize) -> Result<Tensor> {
        let tok = self
            .tok_emb
            .forward_ids(tok_ids, Shape::new(vec![batch, seq_len]))?;
        let pos_ids: Vec<u32> = (0..seq_len as u32).collect();
        let pos = self
            .pos_emb
            .forward_ids(&pos_ids, Shape::new(vec![1, seq_len]))?;
        let h = self.think_latent(&tok.add(&pos)?)?;
        let pooled = h.mean_axis(1, false)?;
        self.tactic_head.forward(pooled)
    }
}

// ── Stage 2: Prefrontal Looped Orchestrator Brain (d = 112, K = 3 loops) ────
// Connects ALL 3 Specialist Cortices in raw continuous latent space via Rosetta LatentBridges!
// At every prefrontal thinking loop, a Dynamic Cortical Router distributes work in parallel
// across VisualCortex, MathCortex, and LeanCortex and integrates their latent thoughts!

#[derive(Clone, Debug)]
pub struct PrefrontalBrain {
    pub tok_emb: Embedding,
    pub pos_emb: Embedding,
    /// Shared looped Prefrontal Transformer block (runs K loops, calling cortices each loop!).
    pub pfc_loop_block: TransformerBlock,
    /// Dynamic Cortical Router deciding `[w_visual, w_math, w_lean, w_self]` at every loop!
    pub router: Linear,
    /// Continuous Adaptive-Loop Thinking (ACT) Halting Gate: `[p_halt, p_continue]`!
    /// Allows the brain to think for ANY number of loops (1..=max_loops) like a human,
    /// stopping and spitting out the answer the moment cumulative halt confidence >= threshold!
    pub halt_head: Linear,

    /// Rosetta / Platonic multidimensional matrix transforms linking PFC <-> Shared Space U <-> Cortices!
    pub bridge_pfc: LatentBridge,
    pub bridge_visual: LatentBridge,
    pub bridge_math: LatentBridge,
    pub bridge_lean: LatentBridge,

    pub out_norm: RmsNorm,
    /// Compositional Hard-Task Heads (predicting both compositional math answer & Lean tactic!).
    pub comp_math_head: Linear,
    pub comp_lean_head: Linear,
    /// Fast Test-Time Training (TTT) low-rank residual adapter updated live at test time!
    pub ttt_down: Linear,
    pub ttt_up: Linear,
    pub n_loops: usize,
    pub d_pfc: usize,
}

impl PrefrontalBrain {
    pub fn new(
        d_pfc: usize,
        d_universal: usize,
        d_visual: usize,
        d_math: usize,
        d_lean: usize,
        n_loops: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let cfg = TransformerConfig {
            vocab_size: BRAIN_VOCAB,
            d_model: d_pfc,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: d_pfc * 3,
            max_seq_len: 64,
            norm_kind: NormKind::RmsNorm,
            ffn_kind: FfnKind::SwiGLU,
            pre_norm: true,
            use_rope: true,
            rope_theta: 10_000.0,
            causal: false,
            use_bias: false,
            tie_embeddings: false,
            norm_eps: 1e-5,
        };
        let rope = RotaryEmbedding::new(cfg.head_dim(), cfg.max_seq_len, cfg.rope_theta, vb.device())?;

        Ok(Self {
            tok_emb: Embedding::new(BRAIN_VOCAB, d_pfc, vb.pp("tok_emb"))?,
            pos_emb: Embedding::new(64, d_pfc, vb.pp("pos_emb"))?,
            pfc_loop_block: TransformerBlock::new(&cfg, Some(rope), vb.pp("pfc_loop"))?,
            router: Linear::new(d_pfc, 4, vb.pp("router"))?,
            halt_head: Linear::new_with_opts(d_pfc, 2, true, Init::ScaledNormal(0.05), vb.pp("halt_head"))?,

            bridge_pfc: LatentBridge::new(d_pfc, d_universal, vb.pp("bridge_pfc"))?,
            bridge_visual: LatentBridge::new(d_visual, d_universal, vb.pp("bridge_visual"))?,
            bridge_math: LatentBridge::new(d_math, d_universal, vb.pp("bridge_math"))?,
            bridge_lean: LatentBridge::new(d_lean, d_universal, vb.pp("bridge_lean"))?,

            out_norm: RmsNorm::new(d_pfc, 1e-5, vb.pp("out_norm"))?,
            comp_math_head: Linear::new(d_pfc, 32, vb.pp("comp_math_head"))?,
            comp_lean_head: Linear::new(d_pfc, LEAN_NUM_TACTICS, vb.pp("comp_lean_head"))?,
            ttt_down: Linear::new_with_opts(d_pfc, 24, false, Init::ScaledNormal(0.02), vb.pp("ttt_down"))?,
            ttt_up: Linear::new_with_opts(24, d_pfc, false, Init::Zeros, vb.pp("ttt_up"))?,
            n_loops,
            d_pfc,
        })
    }

    /// Run all 4 heterogeneous Transformer systems together on GPU in raw continuous latent space!
    /// Uses default `self.n_loops` without early exit (convenience wrapper).
    pub fn forward_brain(
        &self,
        tokens: &[u32],
        batch: usize,
        visual: &VisualCortex,
        math: &MathCortex,
        lean: &LeanCortex,
    ) -> Result<(Tensor, Tensor, [f32; 4])> {
        let (ml, ll, router, _ponder, _loops) = self.forward_brain_adaptive(
            tokens,
            batch,
            visual,
            math,
            lean,
            self.n_loops,
            0.95,
            false,
        )?;
        Ok((ml, ll, router))
    }

    /// Continuous Adaptive-Loop Thinking (ACT / PonderNet):
    /// Thinks continuously for ANY number of loops (`1..=max_loops`) like a human,
    /// dispatching to all 3 specialist cortices in latent space each cycle until the
    /// learned halting gate reaches `halt_threshold` (e.g. `0.95`), then immediately
    /// spits out the answer!
    ///
    /// Returns `(math_logits, lean_logits, avg_router_weights, ponder_cost_tensor, avg_loops_used)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_brain_adaptive(
        &self,
        tokens: &[u32],
        batch: usize,
        visual: &VisualCortex,
        math: &MathCortex,
        lean: &LeanCortex,
        max_loops: usize,
        halt_threshold: f32,
        early_exit: bool,
    ) -> Result<(Tensor, Tensor, [f32; 4], Tensor, f32)> {
        let tok = self
            .tok_emb
            .forward_ids(tokens, Shape::new(vec![batch, COMP_SEQ_LEN]))?;
        let pos_ids: Vec<u32> = (0..COMP_SEQ_LEN as u32).collect();
        let pos = self
            .pos_emb
            .forward_ids(&pos_ids, Shape::new(vec![1, COMP_SEQ_LEN]))?;
        let x0 = tok.add(&pos)?;

        // Also seed modality-native sensory encodings from each specialist cortex's input receptors!
        // Slice visual tokens [0..17], math tokens [17..19], lean tokens [19..31]
        let mut vis_ids = Vec::with_capacity(batch * (1 + GRID_CELLS));
        let mut lean_ids = Vec::with_capacity(batch * 12);
        for b in 0..batch {
            let row = &tokens[b * COMP_SEQ_LEN..(b + 1) * COMP_SEQ_LEN];
            vis_ids.extend_from_slice(&row[0..1 + GRID_CELLS]);
            lean_ids.extend_from_slice(&row[3 + GRID_CELLS..COMP_SEQ_LEN]);
        }
        // Sensory cortex pre-activations in universal latent space (zero-token sensory bus!)
        let vis_sensory = visual.think_latent(&visual.vision.forward_grid(&vis_ids, batch)?)?; // [B, 17, 80]
        let u_vis_sensory = self.bridge_visual.encode_to_universal(&vis_sensory)?; // [B, 17, U]
        let lean_tok_e = lean
            .tok_emb
            .forward_ids(&lean_ids, Shape::new(vec![batch, 12]))?;
        let lean_pos_ids: Vec<u32> = (0..12u32).collect();
        let lean_pos_e = lean.pos_emb.forward_ids(&lean_pos_ids, Shape::new(vec![1, 12]))?;
        let lean_sensory = lean.think_latent(&lean_tok_e.add(&lean_pos_e)?)?; // [B, 12, 64]
        let u_lean_sensory = self.bridge_lean.encode_to_universal(&lean_sensory)?; // [B, 12, U]

        let dev = h_dev(&x0);
        let max_k = max_loops.max(1);
        let mut h = x0.clone();
        let mut h_acc = Tensor::zeros([batch, COMP_SEQ_LEN, self.d_pfc], &dev);
        let mut rem = Tensor::ones([batch, 1], &dev);
        let mut ponder_acc = Tensor::zeros([batch, 1], &dev);
        let ones_b1 = Tensor::ones([batch, 1], &dev);
        let mut router_acc = [0.0f32; 4];
        let mut loops_executed = 0usize;
        let mut expected_loops_host = vec![0.0f32; batch];

        // ── Continuous Looped Prefrontal Thinking Cycles (1..=max_loops until done thinking!) ──
        for loop_idx in 0..max_k {
            loops_executed += 1;

            // 1. Dynamic Cortical Router decides how to distribute work across the 3 cortices!
            let pooled = h.mean_axis(1, false)?; // [B, d_pfc]
            let r_probs = self.router.forward(pooled)?.softmax_last()?; // [B, 4]
            let r_host = r_probs.to_vec()?;
            for b in 0..batch {
                for k in 0..4 {
                    router_acc[k] += r_host[b * 4 + k] / batch as f32;
                }
            }
            let w_vis = r_probs.slice(1, 0, 1)?.reshape_exact([batch, 1, 1])?;
            let w_math = r_probs.slice(1, 1, 1)?.reshape_exact([batch, 1, 1])?;
            let w_lean = r_probs.slice(1, 2, 1)?.reshape_exact([batch, 1, 1])?;

            // 2. Project Prefrontal working memory into Shared Universal Latent Space U
            let u_pfc = self.bridge_pfc.encode_to_universal(&h)?; // [B, 31, U]

            // 3. PARALLEL LATENT DISPATCH to all 3 Specialist Cortices in their native dimensions!
            // (a) VisualCortex processes visual slice [0..17] fused with sensory visual thought
            let u_vis_in = u_pfc.slice(1, 0, 17)?.add(&u_vis_sensory)?.scale(0.5)?;
            let vis_in = self.bridge_visual.decode_from_universal(&u_vis_in)?;
            let vis_thought = visual.think_latent(&vis_in)?;
            let u_vis_out = self.bridge_visual.encode_to_universal(&vis_thought)?; // [B, 17, U]
            let vis_pad = Tensor::zeros([batch, COMP_SEQ_LEN - 17, u_vis_out.dims()[2]], &dev);
            let u_vis_full = Tensor::cat(&[u_vis_out, vis_pad], 1)?;

            // (b) MathCortex processes the full reasoning sequence in its native RoPE-GQA space!
            let math_in = self.bridge_math.decode_from_universal(&u_pfc)?;
            let math_thought = math.think_latent(&math_in)?;
            let u_math_full = self.bridge_math.encode_to_universal(&math_thought)?; // [B, 31, U]

            // (c) LeanCortex processes the formal theorem slice [19..31] fused with Lean sensory thought
            let u_lean_in = u_pfc.slice(1, 19, 12)?.add(&u_lean_sensory)?.scale(0.5)?;
            let lean_in = self.bridge_lean.decode_from_universal(&u_lean_in)?;
            let lean_thought = lean.think_latent(&lean_in)?;
            let u_lean_out = self.bridge_lean.encode_to_universal(&lean_thought)?; // [B, 12, U]
            let lean_pad = Tensor::zeros([batch, 19, u_lean_out.dims()[2]], &dev);
            let u_lean_full = Tensor::cat(&[lean_pad, u_lean_out], 1)?;

            // 4. Router-weighted integration in Shared Universal Latent Space U -> back into PFC!
            let u_combined = u_vis_full
                .mul(&w_vis)?
                .add(&u_math_full.mul(&w_math)?)?
                .add(&u_lean_full.mul(&w_lean)?)?;
            let h_fused = self.bridge_pfc.fuse_into(&h, &u_combined)?;

            // 5. Looped Prefrontal Transformer integration step + input re-injection
            h = self.pfc_loop_block.forward(h_fused.add(&x0)?)?;

            // 6. ACT / PonderNet Continuous Halting Decision ("Am I done thinking yet?")
            let rem_host = rem.to_vec()?;
            for b in 0..batch {
                expected_loops_host[b] += rem_host[b];
            }
            ponder_acc = ponder_acc.add(&rem)?;

            let is_last = loop_idx + 1 == max_k;
            let max_rem_now = rem_host.iter().copied().fold(0.0f32, f32::max);
            let stop_early = early_exit && !is_last && max_rem_now <= (1.0 - halt_threshold);

            if is_last || stop_early {
                let w_step = rem.reshape_exact([batch, 1, 1])?;
                h_acc = h_acc.add(&h.mul(&w_step)?)?;
                break;
            } else {
                let h_pool = h.mean_axis(1, false)?;
                let halt_probs = self.halt_head.forward(h_pool)?.softmax_last()?; // [B, 2]
                let p_halt = halt_probs.slice(1, 0, 1)?; // [B, 1]
                let w_step = rem.mul(&p_halt)?.reshape_exact([batch, 1, 1])?;
                h_acc = h_acc.add(&h.mul(&w_step)?)?;
                let p_cont = ones_b1.sub(&p_halt)?;
                rem = rem.mul(&p_cont)?;

                // Check post-update remaining probability so single-loop easy problems exit after 1 loop!
                if early_exit {
                    let next_rem = rem.to_vec()?;
                    let next_max = next_rem.iter().copied().fold(0.0f32, f32::max);
                    if next_max <= (1.0 - halt_threshold) {
                        let w_tail = rem.reshape_exact([batch, 1, 1])?;
                        h_acc = h_acc.add(&h.mul(&w_tail)?)?;
                        break;
                    }
                }
            }
        }

        for k in 0..4 {
            router_acc[k] /= loops_executed.max(1) as f32;
        }
        let avg_loops = expected_loops_host.iter().sum::<f32>() / batch.max(1) as f32;
        let ponder_cost = ponder_acc.mean_all()?;

        // Fast Test-Time Training (TTT) low-rank adapter residual
        let ttt_delta = self.ttt_up.forward(self.ttt_down.forward(h_acc.clone())?.silu()?)?;
        let h_final = self.out_norm.forward(h_acc.add(&ttt_delta)?)?;

        let pooled = h_final.mean_axis(1, false)?;
        let math_logits = self.comp_math_head.forward(pooled.clone())?;
        let lean_logits = self.comp_lean_head.forward(pooled)?;

        Ok((math_logits, lean_logits, router_acc, ponder_cost, avg_loops))
    }

    pub fn ortho_loss(&self) -> Result<Tensor> {
        self.bridge_pfc
            .orthogonality_loss()?
            .add(&self.bridge_visual.orthogonality_loss()?)?
            .add(&self.bridge_math.orthogonality_loss()?)?
            .add(&self.bridge_lean.orthogonality_loss()?)
    }
}

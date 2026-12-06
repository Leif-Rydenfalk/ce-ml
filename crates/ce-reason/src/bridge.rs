//! **Rosetta / Platonic / Cache-to-Cache `LatentBridge`** — Multidimensional Matrix Alignment
//! between heterogeneous models' internal latent world-model spaces.
//!
//! Inspired by:
//! - *The Platonic Representation Hypothesis* & *`vec2vec` / `mini-vec2vec`* (2025–2026)
//! - *Cache-to-Cache (C2C): Direct Semantic Communication Between LLMs* (Oct 2025)
//! - *LatentMAS: Latent Collaboration in Multi-Agent Systems* (ICML 2026 Spotlight)
//!
//! Maps each model `m`'s internal hidden space `R^{d_m}` into a **Shared Universal Latent Space
//! `U = R^{d_u}`** via a linear multidimensional matrix transform `W_{m->u}` (and back via
//! `W_{u->m}`), with an **orthogonality regularizer** `||W^T W - I||_F^2` that keeps the transform
//! geometry-preserving (an approximate Orthogonal Procrustes rotation/isometry)!

use ce_nn::{Init, Linear, Module, RmsNorm, VarBuilder};
use ce_tensor::{Result, Tensor};

/// Bidirectional multidimensional matrix transform aligning one model's hidden space `d_model`
/// with a shared universal latent space `d_universal` (Rosetta Stone / Procrustes alignment).
#[derive(Clone, Debug)]
pub struct LatentBridge {
    /// Linear matrix transform `Model -> Shared Universal Latent Space U`: `[d_universal, d_model]`.
    pub to_universal: Linear,
    /// Linear matrix transform `Shared Universal Latent Space U -> Model`: `[d_model, d_universal]`.
    pub from_universal: Linear,
    pub norm_in: RmsNorm,
    pub norm_u: RmsNorm,
    /// Learnable residual injection gate (initialized near 0.2 so models smoothly learn to rely on the shared brain).
    pub gate: Tensor,
    pub d_model: usize,
    pub d_universal: usize,
}

impl LatentBridge {
    pub fn new(d_model: usize, d_universal: usize, vb: VarBuilder) -> Result<Self> {
        let to_universal = Linear::new_with_opts(
            d_model,
            d_universal,
            false,
            Init::XavierUniform,
            vb.pp("to_universal"),
        )?;
        let from_universal = Linear::new_with_opts(
            d_universal,
            d_model,
            false,
            Init::XavierUniform,
            vb.pp("from_universal"),
        )?;
        let norm_in = RmsNorm::new(d_model, 1e-5, vb.pp("norm_in"))?;
        let norm_u = RmsNorm::new(d_universal, 1e-5, vb.pp("norm_u"))?;
        let gate = vb.var("gate", [1, 1, d_model], Init::Constant(0.25))?;

        Ok(Self {
            to_universal,
            from_universal,
            norm_in,
            norm_u,
            gate,
            d_model,
            d_universal,
        })
    }

    /// Project a model's internal hidden states `[B, T, d_model]` into the Shared Universal Space `U`.
    pub fn encode_to_universal(&self, h: &Tensor) -> Result<Tensor> {
        let hn = self.norm_in.forward(h.clone())?;
        let u = self.to_universal.forward(hn)?;
        self.norm_u.forward(u)
    }

    /// Project Shared Universal Latent Space `U` states `[B, T, d_universal]` back into this model's space.
    pub fn decode_from_universal(&self, u: &Tensor) -> Result<Tensor> {
        let un = self.norm_u.forward(u.clone())?;
        self.from_universal.forward(un)
    }

    /// Gated residual fusion: injects external universal latent thoughts `u_ext` directly into
    /// a model's own latent stream `h` without destroying its native representations!
    pub fn fuse_into(&self, h: &Tensor, u_ext: &Tensor) -> Result<Tensor> {
        let mapped = self.decode_from_universal(u_ext)?;
        let gated = mapped.mul(&self.gate)?;
        h.add(&gated)
    }

    /// Geometry-preserving Procrustes orthogonality regularizer:
    /// `mean((W W^T - I)^2)` (for wide/square) or `mean((W^T W - I)^2)` (for tall).
    /// Encourages the Rosetta matrix transform to behave as an angle-preserving isometry!
    pub fn orthogonality_loss(&self) -> Result<Tensor> {
        let l1 = matrix_ortho_penalty(&self.to_universal.weight)?;
        let l2 = matrix_ortho_penalty(&self.from_universal.weight)?;
        l1.add(&l2)?.scale(0.5)
    }
}

fn matrix_ortho_penalty(w: &Tensor) -> Result<Tensor> {
    let dims = w.dims();
    let (r, c) = (dims[0], dims[1]);
    let dev = w.device();
    let (gram, eye_dim) = if r <= c {
        (w.matmul_t(w)?, r) // W @ W^T: [r, r]
    } else {
        (w.matmul_ext(w, true, false)?, c) // W^T @ W: [c, c]
    };
    let mut eye_data = vec![0.0f32; eye_dim * eye_dim];
    for i in 0..eye_dim {
        eye_data[i * eye_dim + i] = 1.0;
    }
    let eye = Tensor::from_vec(eye_data, [eye_dim, eye_dim], &dev)?;
    gram.sub(&eye)?.sqr()?.mean_all()
}

/// Pairwise world-model alignment loss between two separate systems' projections in Shared Space `U`:
/// minimizes MSE between unit-normalized universal embeddings (Platonic alignment!).
pub fn universal_alignment_loss(u_a: &Tensor, u_b: &Tensor) -> Result<Tensor> {
    u_a.sub(u_b)?.sqr()?.mean_all()
}

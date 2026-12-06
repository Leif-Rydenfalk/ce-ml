//! **Muon Optimizer** (2025–2026: *Muon*, *MuLoCo*, *DMuon*):
//! Matrix-aware optimizer using 5-step Newton-Schulz orthogonalization of momentum updates
//! directly on GPU for 2D weight matrices, paired with AdamW for 1D norms/biases/embeddings!

use ce_tensor::{raw_ops, RawTensor, Result, Tensor};

use crate::optimizer::{AdamW, AdamWConfig, Optimizer};

#[derive(Debug, Clone, Copy)]
pub struct MuonConfig {
    pub momentum: f32,
    pub nesterov: bool,
    pub ns_steps: usize,
    pub weight_decay: f32,
    /// Learning rate multiplier for 2D Muon parameters relative to AdamW 1D parameters.
    pub muon_lr_scale: f32,
}

impl Default for MuonConfig {
    fn default() -> Self {
        Self {
            momentum: 0.95,
            nesterov: true,
            ns_steps: 5,
            weight_decay: 0.01,
            muon_lr_scale: 5.0,
        }
    }
}

struct MuonParamState {
    param: Tensor,
    momentum_buf: RawTensor,
}

/// Hybrid Muon (2D matrices via GPU Newton-Schulz orthogonalization) + AdamW (1D & embeddings).
pub struct Muon {
    muon_states: Vec<MuonParamState>,
    adamw_aux: AdamW,
    config: MuonConfig,
    step: u64,
}

impl Muon {
    pub fn new(named_params: Vec<(String, Tensor)>, config: MuonConfig) -> Self {
        let mut muon_states = Vec::new();
        let mut adamw_params = Vec::new();

        for (name, p) in named_params {
            if !p.requires_grad() {
                continue;
            }
            let shape = p.shape();
            // Apply Muon to internal 2D weight matrices (not embeddings or 1D norms/biases)
            let is_emb = name.contains("emb") || name.contains("lm_head");
            if shape.rank() == 2 && !is_emb && shape.dims()[0] >= 8 && shape.dims()[1] >= 8 {
                let buf = RawTensor::zeros(shape, &p.device());
                muon_states.push(MuonParamState {
                    param: p,
                    momentum_buf: buf,
                });
            } else {
                adamw_params.push(p);
            }
        }

        let adamw_aux = AdamW::new(adamw_params, AdamWConfig::default());
        Self {
            muon_states,
            adamw_aux,
            config,
            step: 0,
        }
    }

    pub fn num_muon_tensors(&self) -> usize {
        self.muon_states.len()
    }
}

/// 5-step quintic Newton-Schulz matrix orthogonalization directly on GPU/CPU:
/// `X_{k+1} = a * X_k + b * (A @ X_k) + c * (A @ (A @ X_k))` where `A = X_k @ X_k^T`.
fn newton_schulz_orthogonalize(g: &RawTensor, steps: usize) -> Result<RawTensor> {
    let dims = g.shape.dims();
    let (rows, cols) = (dims[0], dims[1]);
    let tall = rows > cols;

    // Work on wide/square shape so Gram matrix A = X @ X^T is min(rows, cols)^2!
    let mut x = if tall {
        raw_ops::permute(g, &[1, 0])?
    } else {
        g.clone()
    };

    // Normalize by Frobenius norm (+ eps) so singular values lie in [0, 1]
    let norm = raw_ops::sum_sq(&x)?.sqrt().max(1e-7);
    x = raw_ops::unary_op(&x, 7, 1.0 / norm, 0.0)?;

    const A: f32 = 3.4445;
    const B: f32 = -4.7750;
    const C: f32 = 2.0315;

    for _ in 0..steps {
        let gram = raw_ops::matmul_batched(&x, &x, false, true)?; // [m, m]
        let gram2 = raw_ops::matmul_batched(&gram, &gram, false, false)?; // [m, m]
        let b_gram = raw_ops::unary_op(&gram, 7, B, 0.0)?;
        let c_gram2 = raw_ops::unary_op(&gram2, 7, C, 0.0)?;
        let combo = raw_ops::binary_op(&b_gram, &c_gram2, 0)?; // b*A + c*A^2
        let ax = raw_ops::unary_op(&x, 7, A, 0.0)?;
        let poly_x = raw_ops::matmul_batched(&combo, &x, false, false)?;
        x = raw_ops::binary_op(&ax, &poly_x, 0)?;
    }

    if tall {
        raw_ops::permute(&x, &[1, 0])
    } else {
        Ok(x)
    }
}

impl Optimizer for Muon {
    fn step(&mut self, lr: f32) -> Result<()> {
        self.step += 1;
        // 1. Update 1D / embedding params via AdamW
        self.adamw_aux.step(lr)?;

        // 2. Update 2D weight matrices via Newton-Schulz Orthogonalized Muon!
        let muon_lr = lr * self.config.muon_lr_scale;
        let beta = self.config.momentum;
        let wd = self.config.weight_decay;

        for st in &mut self.muon_states {
            let Some(grad) = st.param.grad_raw() else {
                continue;
            };
            // m = beta * m + grad
            let bm = raw_ops::unary_op(&st.momentum_buf, 7, beta, 0.0)?;
            let new_m = raw_ops::binary_op(&bm, &grad, 0)?;
            let update_in = if self.config.nesterov {
                let b_new_m = raw_ops::unary_op(&new_m, 7, beta, 0.0)?;
                raw_ops::binary_op(&grad, &b_new_m, 0)?
            } else {
                new_m.clone()
            };
            st.momentum_buf = new_m;

            let ortho = newton_schulz_orthogonalize(&update_in, self.config.ns_steps)?;
            let dims = ortho.shape.dims();
            let aspect_scale = (dims[0] as f32 / dims[1] as f32).max(1.0).sqrt();
            let step_vec = raw_ops::unary_op(&ortho, 7, muon_lr * aspect_scale, 0.0)?;

            st.param.with_data_mut(|p_raw| -> Result<()> {
                let decayed = if wd > 0.0 {
                    raw_ops::unary_op(p_raw, 7, 1.0 - muon_lr * wd, 0.0)?
                } else {
                    p_raw.clone()
                };
                *p_raw = raw_ops::binary_op(&decayed, &step_vec, 1)?;
                Ok(())
            })?;
        }
        Ok(())
    }

    fn zero_grad(&self) {
        self.adamw_aux.zero_grad();
        for st in &self.muon_states {
            st.param.zero_grad();
        }
    }

    fn step_count(&self) -> u64 {
        self.step
    }
}

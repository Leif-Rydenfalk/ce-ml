//! GPU-native optimizers (`AdamW`, `Sgd`) operating directly on device-resident parameter buffers.

use ce_tensor::{raw_ops, RawTensor, Result, Tensor};

/// Core optimizer interface.
pub trait Optimizer {
    fn step(&mut self, lr: f32) -> Result<()>;
    fn zero_grad(&self);
    fn step_count(&self) -> u64;
}

/// Configuration for decoupled weight-decay AdamW.
#[derive(Debug, Clone, Copy)]
pub struct AdamWConfig {
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// Skip weight decay on 1D parameters (norms & biases) — standard Transformer best practice.
    pub decay_1d: bool,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.01,
            decay_1d: false,
        }
    }
}

struct AdamWState {
    param: Tensor,
    m: RawTensor,
    v: RawTensor,
    decay: bool,
}

/// AdamW optimizer keeping all moment tensors (`m`, `v`) resident on the parameter's device (CPU or GPU).
pub struct AdamW {
    states: Vec<AdamWState>,
    config: AdamWConfig,
    step: u64,
}

impl AdamW {
    pub fn new(params: Vec<Tensor>, config: AdamWConfig) -> Self {
        let states = params
            .into_iter()
            .filter(|p| p.requires_grad())
            .map(|p| {
                let shape = p.shape();
                let dev = p.device();
                let decay = config.decay_1d || shape.rank() >= 2;
                let m = RawTensor::zeros(shape.clone(), &dev);
                let v = RawTensor::zeros(shape, &dev);
                AdamWState {
                    param: p,
                    m,
                    v,
                    decay,
                }
            })
            .collect();
        Self {
            states,
            config,
            step: 0,
        }
    }
}

impl Optimizer for AdamW {
    fn step(&mut self, lr: f32) -> Result<()> {
        self.step += 1;
        for st in &mut self.states {
            let Some(grad) = st.param.grad_raw() else {
                continue;
            };
            let wd = if st.decay {
                self.config.weight_decay
            } else {
                0.0
            };
            st.param.with_data_mut(|param_raw| {
                raw_ops::adamw_step_inplace(
                    param_raw,
                    &grad,
                    &mut st.m,
                    &mut st.v,
                    lr,
                    self.config.beta1,
                    self.config.beta2,
                    self.config.eps,
                    wd,
                    self.step,
                )
            })?;
        }
        Ok(())
    }

    fn zero_grad(&self) {
        for st in &self.states {
            st.param.zero_grad();
        }
    }

    fn step_count(&self) -> u64 {
        self.step
    }
}

/// Configuration for SGD with optional momentum and weight decay.
#[derive(Debug, Clone, Copy)]
pub struct SgdConfig {
    pub momentum: f32,
    pub weight_decay: f32,
}

impl Default for SgdConfig {
    fn default() -> Self {
        Self {
            momentum: 0.9,
            weight_decay: 0.0,
        }
    }
}

struct SgdState {
    param: Tensor,
    vel: RawTensor,
}

/// GPU/CPU SGD optimizer with momentum.
pub struct Sgd {
    states: Vec<SgdState>,
    config: SgdConfig,
    step: u64,
}

impl Sgd {
    pub fn new(params: Vec<Tensor>, config: SgdConfig) -> Self {
        let states = params
            .into_iter()
            .filter(|p| p.requires_grad())
            .map(|p| {
                let vel = RawTensor::zeros(p.shape(), &p.device());
                SgdState { param: p, vel }
            })
            .collect();
        Self {
            states,
            config,
            step: 0,
        }
    }
}

impl Optimizer for Sgd {
    fn step(&mut self, lr: f32) -> Result<()> {
        self.step += 1;
        for st in &mut self.states {
            let Some(grad) = st.param.grad_raw() else {
                continue;
            };
            st.param.with_data_mut(|param_raw| {
                raw_ops::sgd_step_inplace(
                    param_raw,
                    &grad,
                    &mut st.vel,
                    lr,
                    self.config.momentum,
                    self.config.weight_decay,
                )
            })?;
        }
        Ok(())
    }

    fn zero_grad(&self) {
        for st in &self.states {
            st.param.zero_grad();
        }
    }

    fn step_count(&self) -> u64 {
        self.step
    }
}

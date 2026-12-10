//! Feed-forward network blocks: `SwiGLU`, standard `Mlp`, and composable `MixtureOfExperts` (MoE).

use ce_tensor::{Result, Tensor};
use serde::{Deserialize, Serialize};

use crate::layers::{Activation, Linear};
use crate::module::Module;
use crate::var_map::{Init, VarBuilder};

/// SwiGLU gated feed-forward block (Llama / Mistral / Qwen style):
/// `down(silu(gate(x)) * up(x))`.
#[derive(Clone, Debug)]
pub struct SwiGLU {
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
}

impl SwiGLU {
    pub fn new(
        d_model: usize,
        d_ff: usize,
        use_bias: bool,
        out_init_std: f32,
        vb: VarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            gate_proj: Linear::new_with_opts(
                d_model,
                d_ff,
                use_bias,
                Init::ScaledNormal(0.02),
                vb.pp("gate_proj"),
            )?,
            up_proj: Linear::new_with_opts(
                d_model,
                d_ff,
                use_bias,
                Init::ScaledNormal(0.02),
                vb.pp("up_proj"),
            )?,
            down_proj: Linear::new_with_opts(
                d_ff,
                d_model,
                use_bias,
                Init::ScaledNormal(out_init_std),
                vb.pp("down_proj"),
            )?,
        })
    }
}

impl Module<Tensor> for SwiGLU {
    type Out = Tensor;
    fn forward(&self, x: Tensor) -> Result<Tensor> {
        if let (Some(gw), Some(uw)) = (&self.gate_proj.w4, &self.up_proj.w4) {
            if self.gate_proj.bias.is_none() && self.up_proj.bias.is_none() {
                let fused = ce_tensor::quant_ops::w4_fused_swiglu_batch(&x, gw, uw)?;
                return self.down_proj.forward(fused);
            }
        }
        let gate = self.gate_proj.forward(x.clone())?.silu()?;
        let up = self.up_proj.forward(x)?;
        let fused = gate.mul(&up)?;
        self.down_proj.forward(fused)
    }
}

/// Classic 2-layer MLP feed-forward block: `fc2(act(fc1(x)))`.
#[derive(Clone, Debug)]
pub struct Mlp {
    pub fc1: Linear,
    pub act: Activation,
    pub fc2: Linear,
}

impl Mlp {
    pub fn new(
        d_model: usize,
        d_ff: usize,
        act: Activation,
        use_bias: bool,
        out_init_std: f32,
        vb: VarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            fc1: Linear::new_with_opts(
                d_model,
                d_ff,
                use_bias,
                Init::ScaledNormal(0.02),
                vb.pp("fc1"),
            )?,
            act,
            fc2: Linear::new_with_opts(
                d_ff,
                d_model,
                use_bias,
                Init::ScaledNormal(out_init_std),
                vb.pp("fc2"),
            )?,
        })
    }
}

impl Module<Tensor> for Mlp {
    type Out = Tensor;
    fn forward(&self, x: Tensor) -> Result<Tensor> {
        let h = self.fc1.forward(x)?;
        let h = self.act.forward(h)?;
        self.fc2.forward(h)
    }
}

/// Differentiable Mixture-of-Experts (MoE) layer composing any `E: Module<Tensor, Out = Tensor>`
/// experts behind a learned softmax router!
///
/// Demonstrates composing arbitrary neural modules into soft-routed MoE systems cleanly.
#[derive(Clone, Debug)]
pub struct MixtureOfExperts<E> {
    pub router: Linear,
    pub experts: Vec<E>,
}

impl<E> MixtureOfExperts<E> {
    pub fn new(
        d_model: usize,
        n_experts: usize,
        vb: VarBuilder,
        mut make_expert: impl FnMut(usize, VarBuilder) -> Result<E>,
    ) -> Result<Self> {
        let router = Linear::no_bias(d_model, n_experts, vb.pp("router"))?;
        let mut experts = Vec::with_capacity(n_experts);
        for i in 0..n_experts {
            experts.push(make_expert(i, vb.pp("experts").pp(i))?);
        }
        Ok(Self { router, experts })
    }
}

impl<E: Module<Tensor, Out = Tensor>> Module<Tensor> for MixtureOfExperts<E> {
    type Out = Tensor;
    fn forward(&self, x: Tensor) -> Result<Tensor> {
        // Soft-routed MoE: gates = softmax(router(x)) -> [..., E]
        let gates = self.router.forward(x.clone())?.softmax_last()?;
        let last_axis = (gates.rank() as isize) - 1;
        let mut acc: Option<Tensor> = None;
        for (i, expert) in self.experts.iter().enumerate() {
            let gate_i = gates.slice(last_axis, i, 1)?; // [..., 1]
            let out_i = expert.forward(x.clone())?; // [..., D]
            let weighted = out_i.mul(&gate_i)?;
            acc = Some(match acc {
                Some(prev) => prev.add(&weighted)?,
                None => weighted,
            });
        }
        Ok(acc.unwrap_or(x))
    }
}

/// Selectable feed-forward architecture for `TransformerBlock`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FfnKind {
    SwiGLU,
    GeluMlp,
    ReluMlp,
    /// Mixture of `n_experts` SwiGLU experts.
    MoE { n_experts: usize },
}

#[derive(Clone, Debug)]
pub enum Ffn {
    SwiGLU(SwiGLU),
    Mlp(Mlp),
    MoE(MixtureOfExperts<SwiGLU>),
}

impl Ffn {
    pub fn new(
        kind: FfnKind,
        d_model: usize,
        d_ff: usize,
        use_bias: bool,
        out_init_std: f32,
        vb: VarBuilder,
    ) -> Result<Self> {
        match kind {
            FfnKind::SwiGLU => Ok(Self::SwiGLU(SwiGLU::new(
                d_model,
                d_ff,
                use_bias,
                out_init_std,
                vb,
            )?)),
            FfnKind::GeluMlp => Ok(Self::Mlp(Mlp::new(
                d_model,
                d_ff,
                Activation::Gelu,
                use_bias,
                out_init_std,
                vb,
            )?)),
            FfnKind::ReluMlp => Ok(Self::Mlp(Mlp::new(
                d_model,
                d_ff,
                Activation::Relu,
                use_bias,
                out_init_std,
                vb,
            )?)),
            FfnKind::MoE { n_experts } => Ok(Self::MoE(MixtureOfExperts::new(
                d_model,
                n_experts,
                vb,
                |_i, evb| SwiGLU::new(d_model, d_ff, use_bias, out_init_std, evb),
            )?)),
        }
    }
}

impl Module<Tensor> for Ffn {
    type Out = Tensor;
    fn forward(&self, x: Tensor) -> Result<Tensor> {
        match self {
            Self::SwiGLU(m) => m.forward(x),
            Self::Mlp(m) => m.forward(x),
            Self::MoE(m) => m.forward(x),
        }
    }
}

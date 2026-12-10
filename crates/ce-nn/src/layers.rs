//! Foundational neural network layers: `Linear`, `Embedding`, `RmsNorm`, `LayerNorm`,
//! `Norm`, `Activation`, and `Dropout`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use ce_tensor::{Result, Rng, Tensor};
use serde::{Deserialize, Serialize};

use crate::module::Module;
use crate::var_map::{Init, VarBuilder};

/// Affine projection layer: `y = x @ W^T + b` (with optional bias).
#[derive(Clone, Debug)]
pub struct Linear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub in_features: usize,
    pub out_features: usize,
    /// Optional Pascal GP106-optimized 4-bit group-32 quantized weights (`W4A32`, ~7.1x smaller VRAM).
    pub w4: Option<Arc<ce_tensor::quant_ops::QuantizedW4Matrix>>,
}

impl Linear {
    pub fn new(in_features: usize, out_features: usize, vb: VarBuilder) -> Result<Self> {
        Self::new_with_opts(in_features, out_features, true, Init::XavierUniform, vb)
    }

    pub fn no_bias(in_features: usize, out_features: usize, vb: VarBuilder) -> Result<Self> {
        Self::new_with_opts(in_features, out_features, false, Init::ScaledNormal(0.02), vb)
    }

    pub fn new_with_opts(
        in_features: usize,
        out_features: usize,
        use_bias: bool,
        init: Init,
        vb: VarBuilder,
    ) -> Result<Self> {
        let weight = vb.var("weight", [out_features, in_features], init)?;
        let bias = if use_bias {
            Some(vb.var("bias", [out_features], Init::Zeros)?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            in_features,
            out_features,
            w4: None,
        })
    }

    /// Attach a quantized W4A32 weight matrix and drop the FP32 weight buffer immediately (0-byte placeholder).
    pub fn set_w4(&mut self, w4: ce_tensor::quant_ops::QuantizedW4Matrix) {
        let shape = self.weight.shape();
        let _ = self.weight.set_data(ce_tensor::RawTensor::from_cpu_arc(Arc::new(Vec::new()), shape));
        self.w4 = Some(Arc::new(w4));
    }
}

impl Module<Tensor> for Linear {
    type Out = Tensor;
    fn forward(&self, x: Tensor) -> Result<Tensor> {
        // x: [..., in_features], weight: [out_features, in_features] -> x @ weight^T
        let y = if let Some(ref w4) = self.w4 {
            ce_tensor::quant_ops::w4_gemm_batch(&x, w4)?
        } else {
            x.matmul_t(&self.weight)?
        };
        if let Some(b) = &self.bias {
            y.add(b)
        } else {
            Ok(y)
        }
    }
}

/// Token / discrete ID embedding table `[vocab_size, embed_dim]`, with optional weight-tied LM head.
#[derive(Clone, Debug)]
pub struct Embedding {
    pub weight: Tensor,
    pub vocab_size: usize,
    pub embed_dim: usize,
}

impl Embedding {
    pub fn new(vocab_size: usize, embed_dim: usize, vb: VarBuilder) -> Result<Self> {
        let weight = vb.var("weight", [vocab_size, embed_dim], Init::ScaledNormal(0.02))?;
        Ok(Self {
            weight,
            vocab_size,
            embed_dim,
        })
    }

    pub fn forward_ids(&self, indices: &[u32], idx_shape: impl Into<ce_tensor::Shape>) -> Result<Tensor> {
        self.weight.embedding(indices, idx_shape)
    }

    /// Project hidden states `[..., embed_dim]` back to logits `[..., vocab_size]` using tied weights.
    pub fn project_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        hidden.matmul_t(&self.weight)
    }
}

/// Root-Mean-Square Layer Normalization (used in Llama, Mistral, Gemma, Qwen).
#[derive(Clone, Debug)]
pub struct RmsNorm {
    pub weight: Tensor,
    pub eps: f32,
}

impl RmsNorm {
    pub fn new(dim: usize, eps: f32, vb: VarBuilder) -> Result<Self> {
        let weight = vb.var("weight", [dim], Init::Ones)?;
        Ok(Self { weight, eps })
    }
}

impl Module<Tensor> for RmsNorm {
    type Out = Tensor;
    fn forward(&self, x: Tensor) -> Result<Tensor> {
        x.rms_norm(&self.weight, self.eps)
    }
}

/// Standard Layer Normalization with learnable scale and shift.
#[derive(Clone, Debug)]
pub struct LayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    pub eps: f32,
}

impl LayerNorm {
    pub fn new(dim: usize, eps: f32, vb: VarBuilder) -> Result<Self> {
        let weight = vb.var("weight", [dim], Init::Ones)?;
        let bias = vb.var("bias", [dim], Init::Zeros)?;
        Ok(Self { weight, bias, eps })
    }
}

impl Module<Tensor> for LayerNorm {
    type Out = Tensor;
    fn forward(&self, x: Tensor) -> Result<Tensor> {
        x.layer_norm(&self.weight, &self.bias, self.eps)
    }
}

/// Selectable normalization type for configurable architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NormKind {
    RmsNorm,
    LayerNorm,
}

#[derive(Clone, Debug)]
pub enum Norm {
    Rms(RmsNorm),
    Layer(LayerNorm),
}

impl Norm {
    pub fn new(kind: NormKind, dim: usize, eps: f32, vb: VarBuilder) -> Result<Self> {
        match kind {
            NormKind::RmsNorm => Ok(Self::Rms(RmsNorm::new(dim, eps, vb)?)),
            NormKind::LayerNorm => Ok(Self::Layer(LayerNorm::new(dim, eps, vb)?)),
        }
    }
}

impl Module<Tensor> for Norm {
    type Out = Tensor;
    fn forward(&self, x: Tensor) -> Result<Tensor> {
        match self {
            Self::Rms(n) => n.forward(x),
            Self::Layer(n) => n.forward(x),
        }
    }
}

/// Composable activation function module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Activation {
    SiLU,
    Gelu,
    Relu,
    Tanh,
    Sigmoid,
    Identity,
}

impl Module<Tensor> for Activation {
    type Out = Tensor;
    fn forward(&self, x: Tensor) -> Result<Tensor> {
        match self {
            Activation::SiLU => x.silu(),
            Activation::Gelu => x.gelu(),
            Activation::Relu => x.relu(),
            Activation::Tanh => x.tanh(),
            Activation::Sigmoid => x.sigmoid(),
            Activation::Identity => Ok(x),
        }
    }
}

/// Inverted dropout layer with shared train/eval toggle.
#[derive(Clone)]
pub struct Dropout {
    pub p: f32,
    training: Arc<AtomicBool>,
    rng: Arc<Mutex<Rng>>,
}

impl Dropout {
    pub fn new(p: f32, seed: u64) -> Self {
        Self {
            p,
            training: Arc::new(AtomicBool::new(true)),
            rng: Arc::new(Mutex::new(Rng::seed_from_u64(seed))),
        }
    }

    pub fn set_training(&self, train: bool) {
        self.training.store(train, Ordering::Relaxed);
    }

    pub fn is_training(&self) -> bool {
        self.training.load(Ordering::Relaxed)
    }
}

impl Module<Tensor> for Dropout {
    type Out = Tensor;
    fn forward(&self, x: Tensor) -> Result<Tensor> {
        if self.p <= 0.0 || !self.is_training() {
            return Ok(x);
        }
        let keep = 1.0 - self.p;
        let scale = 1.0 / keep;
        let n = x.numel();
        let mask_data: Vec<f32> = {
            let mut rng = self.rng.lock().unwrap();
            (0..n)
                .map(|_| if rng.next_f32() < keep { scale } else { 0.0 })
                .collect()
        };
        let mask = Tensor::from_vec(mask_data, x.shape(), &x.device())?;
        x.mul(&mask)
    }
}

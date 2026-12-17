use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::sync::{Arc, RwLock};

use crate::autograd::{is_grad_enabled, run_backward, BackwardFn, GradOp, GradStore, TensorId};
use crate::device::Device;
use crate::error::{Result, TensorError};
use crate::raw_ops;
use crate::rng::Rng;
use crate::shape::Shape;
use crate::storage::RawTensor;

struct TensorInner {
    id: TensorId,
    data: RwLock<RawTensor>,
    requires_grad: bool,
    is_leaf: bool,
    grad: RwLock<Option<RawTensor>>,
    op: Option<GradOp>,
}

/// Core N-dimensional floating-point tensor supporting CPU and GPU (wgpu) execution
/// and reverse-mode automatic differentiation.
#[derive(Clone)]
pub struct Tensor {
    inner: Arc<TensorInner>,
}

impl Tensor {
    // ── Constructors ────────────────────────────────────────────────────────

    pub fn from_raw(raw: RawTensor, requires_grad: bool) -> Self {
        Self {
            inner: Arc::new(TensorInner {
                id: TensorId::next(),
                data: RwLock::new(raw),
                requires_grad,
                is_leaf: true,
                grad: RwLock::new(None),
                op: None,
            }),
        }
    }

    pub(crate) fn from_op(
        raw: RawTensor,
        parents: Vec<Tensor>,
        backward: BackwardFn,
    ) -> Self {
        let any_req = parents.iter().any(|p| p.requires_grad());
        let record = any_req && is_grad_enabled();
        Self {
            inner: Arc::new(TensorInner {
                id: TensorId::next(),
                data: RwLock::new(raw),
                requires_grad: record,
                is_leaf: !record,
                grad: RwLock::new(None),
                op: if record {
                    Some(GradOp { parents, backward })
                } else {
                    None
                },
            }),
        }
    }

    pub fn from_vec(data: Vec<f32>, shape: impl Into<Shape>, device: &Device) -> Result<Self> {
        let raw = RawTensor::from_vec(data, shape, device)?;
        Ok(Self::from_raw(raw, false))
    }

    pub fn from_slice(data: &[f32], shape: impl Into<Shape>, device: &Device) -> Result<Self> {
        Self::from_vec(data.to_vec(), shape, device)
    }

    pub fn scalar(val: f32, device: &Device) -> Self {
        Self::from_raw(RawTensor::full(Shape::scalar(), val, device), false)
    }

    pub fn zeros(shape: impl Into<Shape>, device: &Device) -> Self {
        Self::from_raw(RawTensor::zeros(shape, device), false)
    }

    pub fn ones(shape: impl Into<Shape>, device: &Device) -> Self {
        Self::from_raw(RawTensor::full(shape, 1.0, device), false)
    }

    pub fn full(shape: impl Into<Shape>, val: f32, device: &Device) -> Self {
        Self::from_raw(RawTensor::full(shape, val, device), false)
    }

    pub fn randn(
        shape: impl Into<Shape>,
        mean: f32,
        std: f32,
        rng: &mut Rng,
        device: &Device,
    ) -> Self {
        let shape = shape.into();
        let data: Vec<f32> = (0..shape.numel()).map(|_| rng.normal(mean, std)).collect();
        Self::from_vec(data, shape, device).expect("shape matches numel")
    }

    pub fn rand_uniform(
        shape: impl Into<Shape>,
        low: f32,
        high: f32,
        rng: &mut Rng,
        device: &Device,
    ) -> Self {
        let shape = shape.into();
        let data: Vec<f32> = (0..shape.numel()).map(|_| rng.uniform(low, high)).collect();
        Self::from_vec(data, shape, device).expect("shape matches numel")
    }

    /// Return a new leaf tensor with `requires_grad` set to `req`.
    pub fn with_requires_grad(&self, req: bool) -> Self {
        Self::from_raw(self.raw(), req)
    }

    /// Return a detached tensor sharing underlying storage with no autograd history.
    pub fn detach(&self) -> Self {
        Self::from_raw(self.raw(), false)
    }

    // ── Metadata & Data Access ──────────────────────────────────────────────

    pub fn id(&self) -> TensorId {
        self.inner.id
    }

    pub fn raw(&self) -> RawTensor {
        self.inner.data.read().unwrap().clone()
    }

    pub fn shape(&self) -> Shape {
        self.inner.data.read().unwrap().shape.clone()
    }

    pub fn dims(&self) -> Vec<usize> {
        self.inner.data.read().unwrap().shape.dims().to_vec()
    }

    pub fn rank(&self) -> usize {
        self.inner.data.read().unwrap().shape.rank()
    }

    pub fn numel(&self) -> usize {
        self.inner.data.read().unwrap().shape.numel()
    }

    pub fn device(&self) -> Device {
        self.inner.data.read().unwrap().device.clone()
    }

    pub fn requires_grad(&self) -> bool {
        self.inner.requires_grad
    }

    pub fn is_leaf(&self) -> bool {
        self.inner.is_leaf
    }

    pub(crate) fn grad_op(&self) -> Option<&GradOp> {
        self.inner.op.as_ref()
    }

    pub fn to_vec(&self) -> Result<Vec<f32>> {
        self.raw().to_vec()
    }

    pub async fn to_vec_async(&self) -> Result<Vec<f32>> {
        self.raw().to_vec_async().await
    }

    pub fn to_scalar(&self) -> Result<f32> {
        let v = self.to_vec()?;
        if v.len() != 1 {
            return Err(TensorError::ShapeMismatch {
                expected: "1 element (scalar)".into(),
                got: format!("{} elements", v.len()),
            });
        }
        Ok(v[0])
    }

    pub async fn to_scalar_async(&self) -> Result<f32> {
        let v = self.to_vec_async().await?;
        if v.len() != 1 {
            return Err(TensorError::ShapeMismatch {
                expected: "1 element (scalar)".into(),
                got: format!("{} elements", v.len()),
            });
        }
        Ok(v[0])
    }

    pub fn to_device(&self, target: &Device) -> Result<Self> {
        let raw = self.raw().to_device(target)?;
        Ok(Self::from_raw(raw, self.requires_grad()))
    }

    // ── Autograd & Parameter Mutation Helpers ───────────────────────────────

    pub fn backward(&self) -> Result<GradStore> {
        run_backward(self)
    }

    pub fn grad(&self) -> Option<Tensor> {
        self.inner
            .grad
            .read()
            .unwrap()
            .as_ref()
            .map(|r| Tensor::from_raw(r.clone(), false))
    }

    pub fn grad_raw(&self) -> Option<RawTensor> {
        self.inner.grad.read().unwrap().clone()
    }

    pub fn set_grad_raw(&self, g: Option<RawTensor>) {
        *self.inner.grad.write().unwrap() = g;
    }

    pub fn zero_grad(&self) {
        *self.inner.grad.write().unwrap() = None;
    }

    pub(crate) fn accumulate_leaf_grad(&self, dy: &RawTensor) -> Result<()> {
        let mut slot = self.inner.grad.write().unwrap();
        if let Some(existing) = slot.as_ref() {
            *slot = Some(raw_ops::binary_op(existing, dy, 0)?);
        } else {
            *slot = Some(dy.clone());
        }
        Ok(())
    }

    /// Replace underlying data (used by checkpoint loading).
    pub fn set_data(&self, new_raw: RawTensor) -> Result<()> {
        let cur_shape = self.shape();
        if new_raw.shape != cur_shape {
            return Err(TensorError::ShapeMismatch {
                expected: cur_shape.to_string(),
                got: new_raw.shape.to_string(),
            });
        }
        *self.inner.data.write().unwrap() = new_raw;
        Ok(())
    }

    /// Mutate underlying raw tensor in-place (used by GPU-resident optimizers like AdamW).
    pub fn with_data_mut<R>(&self, f: impl FnOnce(&mut RawTensor) -> R) -> R {
        let mut guard = self.inner.data.write().unwrap();
        f(&mut guard)
    }

    // ── Shape Manipulation ──────────────────────────────────────────────────

    pub fn reshape(&self, spec: &[isize]) -> Result<Self> {
        let raw = self.raw();
        let orig_shape = raw.shape.clone();
        let new_shape = orig_shape.resolve_reshape(spec)?;
        let out = raw.reshape(new_shape)?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| Ok(vec![Some(dy.reshape(orig_shape.clone())?)])),
        ))
    }

    pub fn reshape_exact(&self, shape: impl Into<Shape>) -> Result<Self> {
        let raw = self.raw();
        let orig_shape = raw.shape.clone();
        let out = raw.reshape(shape.into())?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| Ok(vec![Some(dy.reshape(orig_shape.clone())?)])),
        ))
    }

    pub fn permute(&self, perm: &[usize]) -> Result<Self> {
        let raw = self.raw();
        let out = raw_ops::permute(&raw, perm)?;
        let mut inv = vec![0usize; perm.len()];
        for (i, &ax) in perm.iter().enumerate() {
            inv[ax] = i;
        }
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| Ok(vec![Some(raw_ops::permute(dy, &inv)?)])),
        ))
    }

    pub fn transpose(&self, dim0: isize, dim1: isize) -> Result<Self> {
        let shape = self.shape();
        let a = shape.resolve_axis(dim0)?;
        let b = shape.resolve_axis(dim1)?;
        let mut perm: Vec<usize> = (0..shape.rank()).collect();
        perm.swap(a, b);
        self.permute(&perm)
    }

    pub fn slice(&self, axis: isize, start: usize, len: usize) -> Result<Self> {
        let raw = self.raw();
        let ax = raw.shape.resolve_axis(axis)?;
        let orig_shape = raw.shape.clone();
        let out = raw_ops::slice_axis(&raw, ax, start, len)?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| {
                Ok(vec![Some(raw_ops::scatter_axis_new(
                    dy,
                    &orig_shape,
                    ax,
                    start,
                )?)])
            }),
        ))
    }

    pub fn cat(tensors: &[Tensor], axis: isize) -> Result<Self> {
        if tensors.is_empty() {
            return Err(TensorError::InvalidArg("cat requires at least 1 tensor".into()));
        }
        let raws: Vec<RawTensor> = tensors.iter().map(|t| t.raw()).collect();
        let ax = raws[0].shape.resolve_axis(axis)?;
        let refs: Vec<&RawTensor> = raws.iter().collect();
        let out = raw_ops::cat(&refs, ax)?;
        let lens: Vec<usize> = raws.iter().map(|r| r.shape.dims()[ax]).collect();
        Ok(Self::from_op(
            out,
            tensors.to_vec(),
            Box::new(move |dy| {
                let mut grads = Vec::with_capacity(lens.len());
                let mut off = 0usize;
                for &len in &lens {
                    grads.push(Some(raw_ops::slice_axis(dy, ax, off, len)?));
                    off += len;
                }
                Ok(grads)
            }),
        ))
    }

    // ── Elementwise Binary Ops ──────────────────────────────────────────────

    pub fn add(&self, rhs: &Tensor) -> Result<Self> {
        let a = self.raw();
        let b = rhs.raw();
        let a_shape = a.shape.clone();
        let b_shape = b.shape.clone();
        let out = raw_ops::binary_op(&a, &b, 0)?;
        Ok(Self::from_op(
            out,
            vec![self.clone(), rhs.clone()],
            Box::new(move |dy| {
                Ok(vec![
                    Some(raw_ops::sum_to_shape(dy, &a_shape)?),
                    Some(raw_ops::sum_to_shape(dy, &b_shape)?),
                ])
            }),
        ))
    }

    pub fn sub(&self, rhs: &Tensor) -> Result<Self> {
        let a = self.raw();
        let b = rhs.raw();
        let a_shape = a.shape.clone();
        let b_shape = b.shape.clone();
        let out = raw_ops::binary_op(&a, &b, 1)?;
        Ok(Self::from_op(
            out,
            vec![self.clone(), rhs.clone()],
            Box::new(move |dy| {
                let neg_dy = raw_ops::unary_op(dy, 0, 0.0, 0.0)?;
                Ok(vec![
                    Some(raw_ops::sum_to_shape(dy, &a_shape)?),
                    Some(raw_ops::sum_to_shape(&neg_dy, &b_shape)?),
                ])
            }),
        ))
    }

    pub fn mul(&self, rhs: &Tensor) -> Result<Self> {
        let a = self.raw();
        let b = rhs.raw();
        let out = raw_ops::binary_op(&a, &b, 2)?;
        Ok(Self::from_op(
            out,
            vec![self.clone(), rhs.clone()],
            Box::new(move |dy| {
                let da_full = raw_ops::binary_op(dy, &b, 2)?;
                let db_full = raw_ops::binary_op(dy, &a, 2)?;
                Ok(vec![
                    Some(raw_ops::sum_to_shape(&da_full, &a.shape)?),
                    Some(raw_ops::sum_to_shape(&db_full, &b.shape)?),
                ])
            }),
        ))
    }

    pub fn div(&self, rhs: &Tensor) -> Result<Self> {
        let a = self.raw();
        let b = rhs.raw();
        let out = raw_ops::binary_op(&a, &b, 3)?;
        Ok(Self::from_op(
            out,
            vec![self.clone(), rhs.clone()],
            Box::new(move |dy| {
                // da = dy / b; db = -dy * a / (b^2)
                let da_full = raw_ops::binary_op(dy, &b, 3)?;
                let b_sq = raw_ops::unary_op(&b, 5, 0.0, 0.0)?;
                let num = raw_ops::binary_op(dy, &a, 2)?;
                let neg_num = raw_ops::unary_op(&num, 0, 0.0, 0.0)?;
                let db_full = raw_ops::binary_op(&neg_num, &b_sq, 3)?;
                Ok(vec![
                    Some(raw_ops::sum_to_shape(&da_full, &a.shape)?),
                    Some(raw_ops::sum_to_shape(&db_full, &b.shape)?),
                ])
            }),
        ))
    }

    // ── Elementwise Unary & Scalar Ops ──────────────────────────────────────

    pub fn neg(&self) -> Result<Self> {
        let a = self.raw();
        let out = raw_ops::unary_op(&a, 0, 0.0, 0.0)?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(|dy| Ok(vec![Some(raw_ops::unary_op(dy, 0, 0.0, 0.0)?)])),
        ))
    }

    pub fn exp(&self) -> Result<Self> {
        let a = self.raw();
        let out = raw_ops::unary_op(&a, 1, 0.0, 0.0)?;
        let y_saved = out.clone();
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| Ok(vec![Some(raw_ops::binary_op(dy, &y_saved, 2)?)])),
        ))
    }

    pub fn log(&self) -> Result<Self> {
        let a = self.raw();
        let out = raw_ops::unary_op(&a, 2, 0.0, 0.0)?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| Ok(vec![Some(raw_ops::binary_op(dy, &a, 3)?)])),
        ))
    }

    pub fn sqrt(&self) -> Result<Self> {
        let a = self.raw();
        let out = raw_ops::unary_op(&a, 3, 0.0, 0.0)?;
        let y_saved = out.clone();
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| {
                let two_y = raw_ops::unary_op(&y_saved, 7, 2.0, 0.0)?;
                Ok(vec![Some(raw_ops::binary_op(dy, &two_y, 3)?)])
            }),
        ))
    }

    pub fn sqr(&self) -> Result<Self> {
        let a = self.raw();
        let out = raw_ops::unary_op(&a, 5, 0.0, 0.0)?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| {
                let two_a = raw_ops::unary_op(&a, 7, 2.0, 0.0)?;
                Ok(vec![Some(raw_ops::binary_op(dy, &two_a, 2)?)])
            }),
        ))
    }

    pub fn scale(&self, s: f32) -> Result<Self> {
        let a = self.raw();
        let out = raw_ops::unary_op(&a, 7, s, 0.0)?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| Ok(vec![Some(raw_ops::unary_op(dy, 7, s, 0.0)?)])),
        ))
    }

    pub fn add_scalar(&self, s: f32) -> Result<Self> {
        let a = self.raw();
        let out = raw_ops::unary_op(&a, 8, s, 0.0)?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(|dy| Ok(vec![Some(dy.clone())])),
        ))
    }

    pub fn powf(&self, p: f32) -> Result<Self> {
        let a = self.raw();
        let out = raw_ops::unary_op(&a, 9, p, 0.0)?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| Ok(vec![Some(raw_ops::unary_bwd(&a, dy, 6, p)?)])),
        ))
    }

    pub fn relu(&self) -> Result<Self> {
        let a = self.raw();
        let out = raw_ops::unary_op(&a, 11, 0.0, 0.0)?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| Ok(vec![Some(raw_ops::unary_bwd(&a, dy, 0, 0.0)?)])),
        ))
    }

    pub fn silu(&self) -> Result<Self> {
        let a = self.raw();
        let out = raw_ops::unary_op(&a, 12, 0.0, 0.0)?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| Ok(vec![Some(raw_ops::unary_bwd(&a, dy, 1, 0.0)?)])),
        ))
    }

    pub fn gelu(&self) -> Result<Self> {
        let a = self.raw();
        let out = raw_ops::unary_op(&a, 13, 0.0, 0.0)?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| Ok(vec![Some(raw_ops::unary_bwd(&a, dy, 2, 0.0)?)])),
        ))
    }

    pub fn tanh(&self) -> Result<Self> {
        let a = self.raw();
        let out = raw_ops::unary_op(&a, 14, 0.0, 0.0)?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| Ok(vec![Some(raw_ops::unary_bwd(&a, dy, 3, 0.0)?)])),
        ))
    }

    pub fn sigmoid(&self) -> Result<Self> {
        let a = self.raw();
        let out = raw_ops::unary_op(&a, 15, 0.0, 0.0)?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| Ok(vec![Some(raw_ops::unary_bwd(&a, dy, 4, 0.0)?)])),
        ))
    }

    // ── Matrix Multiplication ───────────────────────────────────────────────

    /// Batched matrix multiplication supporting arbitrary broadcasted leading batch dims.
    /// Equivalent to `A @ B` (with optional `trans_a`, `trans_b`).
    pub fn matmul_ext(&self, rhs: &Tensor, trans_a: bool, trans_b: bool) -> Result<Self> {
        let a = self.raw();
        let b = rhs.raw();
        let out = raw_ops::matmul_batched(&a, &b, trans_a, trans_b)?;
        Ok(Self::from_op(
            out,
            vec![self.clone(), rhs.clone()],
            Box::new(move |dy| {
                // Standard matrix calculus for C = opA(A) @ opB(B):
                // If !trans_a: dA = dy @ opB(B)^T -> matmul(dy, B, false, !trans_b)
                // If  trans_a: dA = opB(B) @ dy^T -> matmul(B, dy, trans_b, true)
                let da_full = if !trans_a {
                    raw_ops::matmul_batched(dy, &b, false, !trans_b)?
                } else {
                    raw_ops::matmul_batched(&b, dy, trans_b, true)?
                };
                // If !trans_b: dB = opA(A)^T @ dy -> matmul(A, dy, !trans_a, false)
                // If  trans_b: dB = dy^T @ opA(A) -> matmul(dy, A, true, trans_a)
                let db_full = if !trans_b {
                    raw_ops::matmul_batched(&a, dy, !trans_a, false)?
                } else {
                    raw_ops::matmul_batched(dy, &a, true, trans_a)?
                };
                Ok(vec![
                    Some(raw_ops::sum_to_shape(&da_full, &a.shape)?),
                    Some(raw_ops::sum_to_shape(&db_full, &b.shape)?),
                ])
            }),
        ))
    }

    pub fn matmul(&self, rhs: &Tensor) -> Result<Self> {
        self.matmul_ext(rhs, false, false)
    }

    /// Computes `self @ rhs^T` without materializing a transposed copy of `rhs`.
    pub fn matmul_t(&self, rhs: &Tensor) -> Result<Self> {
        self.matmul_ext(rhs, false, true)
    }

    // ── Reductions ──────────────────────────────────────────────────────────

    pub fn sum_all(&self) -> Result<Self> {
        let a = self.raw();
        let orig_shape = a.shape.clone();
        let out = raw_ops::sum_all(&a)?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| {
                let ones = RawTensor::full(orig_shape.clone(), 1.0, &dy.device);
                Ok(vec![Some(raw_ops::binary_op(&ones, dy, 2)?)])
            }),
        ))
    }

    pub fn mean_all(&self) -> Result<Self> {
        let a = self.raw();
        let orig_shape = a.shape.clone();
        let inv_n = 1.0 / (orig_shape.numel().max(1) as f32);
        let out = raw_ops::mean_all(&a)?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| {
                let scale = RawTensor::full(orig_shape.clone(), inv_n, &dy.device);
                Ok(vec![Some(raw_ops::binary_op(&scale, dy, 2)?)])
            }),
        ))
    }

    pub fn sum_axis(&self, axis: isize, keep_dim: bool) -> Result<Self> {
        let a = self.raw();
        let ax = a.shape.resolve_axis(axis)?;
        let orig_shape = a.shape.clone();
        let out = raw_ops::reduce_axis(&a, ax, 0, keep_dim)?;
        let mut expanded_dims = orig_shape.dims().to_vec();
        expanded_dims[ax] = 1;
        let expanded_shape = Shape::new(expanded_dims);
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| {
                let dy_k = if keep_dim {
                    dy.clone()
                } else {
                    dy.reshape(expanded_shape.clone())?
                };
                let zeros = RawTensor::zeros(orig_shape.clone(), &dy.device);
                Ok(vec![Some(raw_ops::binary_op(&zeros, &dy_k, 0)?)])
            }),
        ))
    }

    pub fn mean_axis(&self, axis: isize, keep_dim: bool) -> Result<Self> {
        let a = self.raw();
        let ax = a.shape.resolve_axis(axis)?;
        let axis_len = a.shape.dims()[ax] as f32;
        self.sum_axis(axis, keep_dim)?.scale(1.0 / axis_len)
    }

    // ── Neural Network & Transformer Primitives ─────────────────────────────

    /// Numerically stable softmax along the last dimension.
    pub fn softmax_last(&self) -> Result<Self> {
        let a = self.raw();
        let out = raw_ops::softmax_fwd(&a, false, 1, 0)?;
        let y_saved = out.clone();
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| Ok(vec![Some(raw_ops::softmax_bwd(&y_saved, dy)?)])),
        ))
    }

    /// Numerically stable causal masked softmax along the last dimension of attention scores `[B, H, T_q, T_k]`.
    /// Keys at index `k > q + offset` are masked to `-inf` before softmax.
    pub fn causal_softmax(&self, offset: usize) -> Result<Self> {
        let a = self.raw();
        if a.shape.rank() < 2 {
            return Err(TensorError::InvalidShape(format!(
                "causal_softmax requires rank >= 2, got {}",
                a.shape
            )));
        }
        let seq_q = a.shape.dims()[a.shape.rank() - 2];
        let out = raw_ops::softmax_fwd(&a, true, seq_q, offset)?;
        let y_saved = out.clone();
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| Ok(vec![Some(raw_ops::softmax_bwd(&y_saved, dy)?)])),
        ))
    }

    /// RMSNorm over the last dimension with learnable `weight: [D]`.
    pub fn rms_norm(&self, weight: &Tensor, eps: f32) -> Result<Self> {
        let x = self.raw();
        let w = weight.raw();
        let (y, rstd) = raw_ops::rmsnorm_fwd(&x, &w, eps)?;
        Ok(Self::from_op(
            y,
            vec![self.clone(), weight.clone()],
            Box::new(move |dy| {
                let (dx, dw) = raw_ops::rmsnorm_bwd(&x, &w, &rstd, dy)?;
                Ok(vec![Some(dx), Some(dw)])
            }),
        ))
    }

    /// LayerNorm over the last dimension with learnable `weight: [D]` and `bias: [D]`.
    pub fn layer_norm(&self, weight: &Tensor, bias: &Tensor, eps: f32) -> Result<Self> {
        let x = self.raw();
        let w = weight.raw();
        let b = bias.raw();
        let (y, mean, rstd) = raw_ops::layernorm_fwd(&x, &w, &b, eps)?;
        Ok(Self::from_op(
            y,
            vec![self.clone(), weight.clone(), bias.clone()],
            Box::new(move |dy| {
                let (dx, dw, db) = raw_ops::layernorm_bwd(&x, &w, &mean, &rstd, dy)?;
                Ok(vec![Some(dx), Some(dw), Some(db)])
            }),
        ))
    }

    /// Rotary Positional Embedding (RoPE) on `[B, H, T, D]` with precomputed `cos, sin: [MaxT, D/2]`.
    pub fn rope(&self, cos: &Tensor, sin: &Tensor, pos_offset: usize) -> Result<Self> {
        let x = self.raw();
        let c = cos.raw();
        let s = sin.raw();
        let y = raw_ops::rope_op(&x, &c, &s, pos_offset, false)?;
        Ok(Self::from_op(
            y,
            vec![self.clone()],
            Box::new(move |dy| {
                Ok(vec![Some(raw_ops::rope_op(dy, &c, &s, pos_offset, true)?)])
            }),
        ))
    }

    /// Apply RoPE across `B <= 16` heterogeneous-position agents `[B, H, 1, D]` in ONE GPU dispatch.
    pub fn rope_batch_positions(&self, cos: &Tensor, sin: &Tensor, pos_offsets: &[usize]) -> Result<Self> {
        let x = self.raw();
        let c = cos.raw();
        let s = sin.raw();
        let y = raw_ops::rope_batch_positions(&x, &c, &s, pos_offsets)?;
        Ok(Self::from_raw(y, false))
    }

    /// Token embedding lookup from `self: [V, D]` given token `indices` of shape `idx_shape`.
    pub fn embedding(&self, indices: &[u32], idx_shape: impl Into<Shape>) -> Result<Self> {
        let table = self.raw();
        let idx_shape = idx_shape.into();
        if indices.len() != idx_shape.numel() {
            return Err(TensorError::ShapeMismatch {
                expected: format!("{} indices", idx_shape.numel()),
                got: format!("{} indices", indices.len()),
            });
        }
        let vocab = table.shape.dims()[0];
        let dim = table.shape.dims()[1];
        let out = raw_ops::embedding_fwd(&table, indices, &idx_shape)?;
        let idx_owned = indices.to_vec();
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| {
                Ok(vec![Some(raw_ops::embedding_bwd(
                    dy, &idx_owned, vocab, dim,
                )?)])
            }),
        ))
    }

    /// Repeat KV heads for Grouped-Query Attention: `[B, H_kv, T, D] -> [B, H_kv * n_rep, T, D]`.
    pub fn repeat_kv(&self, n_rep: usize) -> Result<Self> {
        if n_rep == 1 {
            return Ok(self.clone());
        }
        let x = self.raw();
        let h_kv = x.shape.dims()[1];
        let out = raw_ops::repeat_kv_fwd(&x, n_rep)?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |dy| Ok(vec![Some(raw_ops::repeat_kv_bwd(dy, h_kv, n_rep)?)])),
        ))
    }

    /// Fused numerically-stable cross-entropy loss over the last dimension `[..., V]`.
    /// Targets equal to `ignore_index` (e.g. `u32::MAX`) are masked out of the loss and gradient.
    pub fn cross_entropy(&self, targets: &[u32], ignore_index: u32) -> Result<Self> {
        let logits = self.raw();
        let (loss_raw, d_logits) = raw_ops::cross_entropy_fwd_bwd(&logits, targets, ignore_index)?;
        Ok(Self::from_op(
            loss_raw,
            vec![self.clone()],
            Box::new(move |dy| {
                // Usually dy is scalar 1.0, broadcast multiply so scaled losses work too
                Ok(vec![Some(raw_ops::binary_op(&d_logits, dy, 2)?)])
            }),
        ))
    }

    /// Mean squared error loss against `target`.
    pub fn mse_loss(&self, target: &Tensor) -> Result<Self> {
        let diff = self.sub(target)?;
        diff.sqr()?.mean_all()
    }

    /// Sum of squared elements (for global gradient norm computation).
    pub fn sum_sq(&self) -> Result<f32> {
        raw_ops::sum_sq(&self.raw())
    }
}

// ── Ergonomic Operator Overloads ────────────────────────────────────────────

impl Add<&Tensor> for &Tensor {
    type Output = Result<Tensor>;
    fn add(self, rhs: &Tensor) -> Self::Output {
        Tensor::add(self, rhs)
    }
}

impl Sub<&Tensor> for &Tensor {
    type Output = Result<Tensor>;
    fn sub(self, rhs: &Tensor) -> Self::Output {
        Tensor::sub(self, rhs)
    }
}

impl Mul<&Tensor> for &Tensor {
    type Output = Result<Tensor>;
    fn mul(self, rhs: &Tensor) -> Self::Output {
        Tensor::mul(self, rhs)
    }
}

impl Div<&Tensor> for &Tensor {
    type Output = Result<Tensor>;
    fn div(self, rhs: &Tensor) -> Self::Output {
        Tensor::div(self, rhs)
    }
}

impl Neg for &Tensor {
    type Output = Result<Tensor>;
    fn neg(self) -> Self::Output {
        Tensor::neg(self)
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("shape", &self.shape())
            .field("device", &self.device())
            .field("requires_grad", &self.requires_grad())
            .finish()
    }
}

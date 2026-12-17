//! Unified RawTensor compute dispatcher routing seamlessly between CPU and wgpu GPU.

use crate::cpu_ops;
use crate::device::Device;
use crate::error::{Result, TensorError};
use crate::gpu::ops as gpu_ops;
use crate::shape::Shape;
use crate::storage::{RawTensor, Storage};

fn check_same_device(a: &RawTensor, b: &RawTensor) -> Result<()> {
    if !a.device.same_device(&b.device) {
        return Err(TensorError::DeviceMismatch(
            a.device.name(),
            b.device.name(),
        ));
    }
    Ok(())
}

pub fn matmul_batched(
    a: &RawTensor,
    b: &RawTensor,
    trans_a: bool,
    trans_b: bool,
) -> Result<RawTensor> {
    check_same_device(a, b)?;
    match (&a.device, &a.storage, &b.storage) {
        (Device::Cpu, _, _) => cpu_ops::matmul_batched(a, b, trans_a, trans_b),
        (Device::Gpu(ctx), Storage::Gpu(ab), Storage::Gpu(bb)) => {
            let (out, shape) =
                gpu_ops::matmul_batched(ctx, ab, &a.shape, bb, &b.shape, trans_a, trans_b)?;
            Ok(RawTensor::from_gpu_buf(out, shape, a.device.clone()))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn unary_op(a: &RawTensor, op: u32, p0: f32, p1: f32) -> Result<RawTensor> {
    match (&a.device, &a.storage) {
        (Device::Cpu, _) => cpu_ops::unary_op(a, op, p0, p1),
        (Device::Gpu(ctx), Storage::Gpu(ab)) => {
            let out = gpu_ops::unary_op(ctx, ab, op, p0, p1);
            Ok(RawTensor::from_gpu_buf(
                out,
                a.shape.clone(),
                a.device.clone(),
            ))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn unary_bwd(x: &RawTensor, dy: &RawTensor, op: u32, p0: f32) -> Result<RawTensor> {
    check_same_device(x, dy)?;
    match (&x.device, &x.storage, &dy.storage) {
        (Device::Cpu, _, _) => cpu_ops::unary_bwd(x, dy, op, p0),
        (Device::Gpu(ctx), Storage::Gpu(xb), Storage::Gpu(dyb)) => {
            let out = gpu_ops::unary_bwd(ctx, xb, dyb, op, p0);
            Ok(RawTensor::from_gpu_buf(
                out,
                x.shape.clone(),
                x.device.clone(),
            ))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn binary_op(a: &RawTensor, b: &RawTensor, op: u32) -> Result<RawTensor> {
    check_same_device(a, b)?;
    match (&a.device, &a.storage, &b.storage) {
        (Device::Cpu, _, _) => cpu_ops::binary_op(a, b, op),
        (Device::Gpu(ctx), Storage::Gpu(ab), Storage::Gpu(bb)) => {
            let (out, shape) = gpu_ops::binary_op(ctx, ab, &a.shape, bb, &b.shape, op)?;
            Ok(RawTensor::from_gpu_buf(out, shape, a.device.clone()))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn reduce_axis(a: &RawTensor, axis: usize, op: u32, keep_dim: bool) -> Result<RawTensor> {
    match (&a.device, &a.storage) {
        (Device::Cpu, _) => cpu_ops::reduce_axis(a, axis, op, keep_dim),
        (Device::Gpu(ctx), Storage::Gpu(ab)) => {
            let (out, shape) = gpu_ops::reduce_axis(ctx, ab, &a.shape, axis, op, keep_dim);
            Ok(RawTensor::from_gpu_buf(out, shape, a.device.clone()))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

/// Reduce (sum) a gradient tensor back to `target_shape` (reversing broadcasting).
pub fn sum_to_shape(grad: &RawTensor, target: &Shape) -> Result<RawTensor> {
    if grad.shape == *target {
        return Ok(grad.clone());
    }
    let mut cur = grad.clone();
    // 1. Sum out leading extra dimensions
    while cur.shape.rank() > target.rank() {
        cur = reduce_axis(&cur, 0, 0, false)?;
    }
    // 2. Sum out axes where target has size 1 and cur has size > 1
    for axis in 0..target.rank() {
        if target.dims()[axis] == 1 && cur.shape.dims()[axis] > 1 {
            cur = reduce_axis(&cur, axis, 0, true)?;
        }
    }
    if cur.shape != *target {
        cur = cur.reshape(target.clone())?;
    }
    Ok(cur)
}

pub fn sum_all(a: &RawTensor) -> Result<RawTensor> {
    let flat = a.reshape(Shape::new(vec![a.shape.numel()]))?;
    let s = reduce_axis(&flat, 0, 0, false)?;
    s.reshape(Shape::scalar())
}

pub fn mean_all(a: &RawTensor) -> Result<RawTensor> {
    let flat = a.reshape(Shape::new(vec![a.shape.numel()]))?;
    let m = reduce_axis(&flat, 0, 1, false)?;
    m.reshape(Shape::scalar())
}

pub fn softmax_fwd(
    src: &RawTensor,
    causal: bool,
    seq_q: usize,
    offset: usize,
) -> Result<RawTensor> {
    let cols = *src.shape.dims().last().ok_or_else(|| {
        TensorError::InvalidShape("softmax requires rank >= 1".into())
    })?;
    let rows = src.shape.numel() / cols;
    match (&src.device, &src.storage) {
        (Device::Cpu, _) => cpu_ops::softmax_fwd(src, rows, cols, causal, seq_q, offset),
        (Device::Gpu(ctx), Storage::Gpu(sb)) => {
            let out = gpu_ops::softmax_fwd(ctx, sb, rows, cols, causal, seq_q, offset);
            Ok(RawTensor::from_gpu_buf(
                out,
                src.shape.clone(),
                src.device.clone(),
            ))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn softmax_bwd(y: &RawTensor, dy: &RawTensor) -> Result<RawTensor> {
    check_same_device(y, dy)?;
    let cols = *y.shape.dims().last().unwrap();
    let rows = y.shape.numel() / cols;
    match (&y.device, &y.storage, &dy.storage) {
        (Device::Cpu, _, _) => cpu_ops::softmax_bwd(y, dy, rows, cols),
        (Device::Gpu(ctx), Storage::Gpu(yb), Storage::Gpu(dyb)) => {
            let out = gpu_ops::softmax_bwd(ctx, yb, dyb, rows, cols);
            Ok(RawTensor::from_gpu_buf(
                out,
                y.shape.clone(),
                y.device.clone(),
            ))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn rmsnorm_fwd(x: &RawTensor, w: &RawTensor, eps: f32) -> Result<(RawTensor, RawTensor)> {
    check_same_device(x, w)?;
    let cols = *x.shape.dims().last().ok_or_else(|| {
        TensorError::InvalidShape("rmsnorm requires rank >= 1".into())
    })?;
    if w.shape.numel() != cols {
        return Err(TensorError::ShapeMismatch {
            expected: format!("[{cols}]"),
            got: w.shape.to_string(),
        });
    }
    let rows = x.shape.numel() / cols;
    match (&x.device, &x.storage, &w.storage) {
        (Device::Cpu, _, _) => cpu_ops::rmsnorm_fwd(x, w, rows, cols, eps),
        (Device::Gpu(ctx), Storage::Gpu(xb), Storage::Gpu(wb)) => {
            let (y, rstd) = gpu_ops::rmsnorm_fwd(ctx, xb, wb, rows, cols, eps);
            Ok((
                RawTensor::from_gpu_buf(y, x.shape.clone(), x.device.clone()),
                RawTensor::from_gpu_buf(rstd, Shape::new(vec![rows]), x.device.clone()),
            ))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn rmsnorm_bwd(
    x: &RawTensor,
    w: &RawTensor,
    rstd: &RawTensor,
    dy: &RawTensor,
) -> Result<(RawTensor, RawTensor)> {
    let cols = *x.shape.dims().last().unwrap();
    let rows = x.shape.numel() / cols;
    match (&x.device, &x.storage, &w.storage, &rstd.storage, &dy.storage) {
        (Device::Cpu, _, _, _, _) => cpu_ops::rmsnorm_bwd(x, w, rstd, dy, rows, cols),
        (
            Device::Gpu(ctx),
            Storage::Gpu(xb),
            Storage::Gpu(wb),
            Storage::Gpu(rb),
            Storage::Gpu(dyb),
        ) => {
            let (dx, dw) = gpu_ops::rmsnorm_bwd(ctx, xb, wb, rb, dyb, rows, cols);
            Ok((
                RawTensor::from_gpu_buf(dx, x.shape.clone(), x.device.clone()),
                RawTensor::from_gpu_buf(dw, w.shape.clone(), x.device.clone()),
            ))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn layernorm_fwd(
    x: &RawTensor,
    w: &RawTensor,
    b: &RawTensor,
    eps: f32,
) -> Result<(RawTensor, RawTensor, RawTensor)> {
    check_same_device(x, w)?;
    check_same_device(x, b)?;
    let cols = *x.shape.dims().last().ok_or_else(|| {
        TensorError::InvalidShape("layernorm requires rank >= 1".into())
    })?;
    if w.shape.numel() != cols || b.shape.numel() != cols {
        return Err(TensorError::ShapeMismatch {
            expected: format!("[{cols}]"),
            got: format!("w={}, b={}", w.shape, b.shape),
        });
    }
    let rows = x.shape.numel() / cols;
    match (&x.device, &x.storage, &w.storage, &b.storage) {
        (Device::Cpu, _, _, _) => cpu_ops::layernorm_fwd(x, w, b, rows, cols, eps),
        (Device::Gpu(ctx), Storage::Gpu(xb), Storage::Gpu(wb), Storage::Gpu(bb)) => {
            let (y, mean, rstd) = gpu_ops::layernorm_fwd(ctx, xb, wb, bb, rows, cols, eps);
            Ok((
                RawTensor::from_gpu_buf(y, x.shape.clone(), x.device.clone()),
                RawTensor::from_gpu_buf(mean, Shape::new(vec![rows]), x.device.clone()),
                RawTensor::from_gpu_buf(rstd, Shape::new(vec![rows]), x.device.clone()),
            ))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn layernorm_bwd(
    x: &RawTensor,
    w: &RawTensor,
    mean: &RawTensor,
    rstd: &RawTensor,
    dy: &RawTensor,
) -> Result<(RawTensor, RawTensor, RawTensor)> {
    let cols = *x.shape.dims().last().unwrap();
    let rows = x.shape.numel() / cols;
    match (
        &x.device,
        &x.storage,
        &w.storage,
        &mean.storage,
        &rstd.storage,
        &dy.storage,
    ) {
        (Device::Cpu, _, _, _, _, _) => cpu_ops::layernorm_bwd(x, w, mean, rstd, dy, rows, cols),
        (
            Device::Gpu(ctx),
            Storage::Gpu(xb),
            Storage::Gpu(wb),
            Storage::Gpu(mb),
            Storage::Gpu(rb),
            Storage::Gpu(dyb),
        ) => {
            let (dx, dw, db) = gpu_ops::layernorm_bwd(ctx, xb, wb, mb, rb, dyb, rows, cols);
            Ok((
                RawTensor::from_gpu_buf(dx, x.shape.clone(), x.device.clone()),
                RawTensor::from_gpu_buf(dw, w.shape.clone(), x.device.clone()),
                RawTensor::from_gpu_buf(db, w.shape.clone(), x.device.clone()),
            ))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn rope_op(
    x: &RawTensor,
    cos: &RawTensor,
    sin: &RawTensor,
    pos_offset: usize,
    backward: bool,
) -> Result<RawTensor> {
    check_same_device(x, cos)?;
    check_same_device(x, sin)?;
    let dims = x.shape.dims();
    if dims.len() != 4 || dims[3] % 2 != 0 {
        return Err(TensorError::InvalidShape(format!(
            "rope expects [B, H, T, D] with even D, got {}",
            x.shape
        )));
    }
    let bh = dims[0] * dims[1];
    let t_len = dims[2];
    let half_d = dims[3] / 2;
    if cos.shape.dims().len() != 2 || cos.shape.dims()[0] < pos_offset + t_len || cos.shape.dims()[1] != half_d {
        return Err(TensorError::ShapeMismatch {
            expected: format!("[>= {}, {}]", pos_offset + t_len, half_d),
            got: cos.shape.to_string(),
        });
    }
    match (&x.device, &x.storage, &cos.storage, &sin.storage) {
        (Device::Cpu, _, _, _) => cpu_ops::rope_op(x, cos, sin, bh, t_len, half_d, pos_offset, backward),
        (Device::Gpu(ctx), Storage::Gpu(xb), Storage::Gpu(cb), Storage::Gpu(sb)) => {
            let out = gpu_ops::rope_op(ctx, xb, cb, sb, bh, t_len, half_d, pos_offset, backward);
            Ok(RawTensor::from_gpu_buf(
                out,
                x.shape.clone(),
                x.device.clone(),
            ))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn rope_batch_positions(
    x: &RawTensor,
    cos: &RawTensor,
    sin: &RawTensor,
    pos_offsets: &[usize],
) -> Result<RawTensor> {
    check_same_device(x, cos)?;
    check_same_device(x, sin)?;
    let dims = x.shape.dims();
    if dims.len() != 4 || dims[2] != 1 || dims[3] % 2 != 0 || dims[0] != pos_offsets.len() || dims[0] > 16 {
        return Err(TensorError::InvalidShape(format!(
            "rope_batch_positions expects [B<=16, H, 1, even D] matching pos_offsets.len()={}, got {}",
            pos_offsets.len(),
            x.shape
        )));
    }
    let (b, h, half_d) = (dims[0], dims[1], dims[3] / 2);
    let max_pos = pos_offsets.iter().copied().max().unwrap_or(0);
    if cos.shape.dims().len() != 2 || cos.shape.dims()[0] <= max_pos || cos.shape.dims()[1] != half_d {
        return Err(TensorError::ShapeMismatch {
            expected: format!("[> {max_pos}, {half_d}]"),
            got: cos.shape.to_string(),
        });
    }
    match (&x.device, &x.storage, &cos.storage, &sin.storage) {
        (Device::Cpu, _, _, _) => cpu_ops::rope_batch_positions(x, cos, sin, b, h, half_d, pos_offsets),
        (Device::Gpu(ctx), Storage::Gpu(xb), Storage::Gpu(cb), Storage::Gpu(sb)) => {
            let out = gpu_ops::rope_batch_positions(ctx, xb, cb, sb, b, h, half_d, pos_offsets);
            Ok(RawTensor::from_gpu_buf(out, x.shape.clone(), x.device.clone()))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn embedding_fwd(
    table: &RawTensor,
    indices: &[u32],
    idx_shape: &Shape,
) -> Result<RawTensor> {
    if table.shape.rank() != 2 {
        return Err(TensorError::InvalidShape(format!(
            "embedding table must be 2D [V, D], got {}",
            table.shape
        )));
    }
    let vocab = table.shape.dims()[0];
    let dim = table.shape.dims()[1];
    let mut out_dims = idx_shape.dims().to_vec();
    out_dims.push(dim);
    let out_shape = Shape::new(out_dims);
    match (&table.device, &table.storage) {
        (Device::Cpu, _) => cpu_ops::embedding_fwd(table, indices, out_shape),
        (Device::Gpu(ctx), Storage::Gpu(tb)) => {
            let idx_buf = ctx.upload_u32(indices);
            let out = gpu_ops::embedding_fwd(ctx, tb, &idx_buf, indices.len(), dim, vocab);
            Ok(RawTensor::from_gpu_buf(
                out,
                out_shape,
                table.device.clone(),
            ))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn embedding_bwd(
    dy: &RawTensor,
    indices: &[u32],
    vocab_size: usize,
    dim: usize,
) -> Result<RawTensor> {
    match (&dy.device, &dy.storage) {
        (Device::Cpu, _) => cpu_ops::embedding_bwd(dy, indices, vocab_size, dim),
        (Device::Gpu(ctx), Storage::Gpu(dyb)) => {
            let idx_buf = ctx.upload_u32(indices);
            let out = gpu_ops::embedding_bwd(ctx, dyb, &idx_buf, indices.len(), dim, vocab_size);
            Ok(RawTensor::from_gpu_buf(
                out,
                Shape::new(vec![vocab_size, dim]),
                dy.device.clone(),
            ))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn cross_entropy_fwd_bwd(
    logits: &RawTensor,
    targets: &[u32],
    ignore_index: u32,
) -> Result<(RawTensor, RawTensor)> {
    let vocab = *logits.shape.dims().last().ok_or_else(|| {
        TensorError::InvalidShape("cross_entropy requires rank >= 1".into())
    })?;
    let rows = logits.shape.numel() / vocab;
    if targets.len() != rows {
        return Err(TensorError::ShapeMismatch {
            expected: format!("{rows} targets"),
            got: format!("{} targets", targets.len()),
        });
    }
    match (&logits.device, &logits.storage) {
        (Device::Cpu, _) => {
            cpu_ops::cross_entropy_fwd_bwd(logits, targets, rows, vocab, ignore_index)
        }
        (Device::Gpu(ctx), Storage::Gpu(lb)) => {
            let tgt_buf = ctx.upload_u32(targets);
            let (loss_buf, dlogits_buf) =
                gpu_ops::cross_entropy_fwd_bwd(ctx, lb, &tgt_buf, rows, vocab, ignore_index);
            Ok((
                RawTensor::from_gpu_buf(loss_buf, Shape::scalar(), logits.device.clone()),
                RawTensor::from_gpu_buf(dlogits_buf, logits.shape.clone(), logits.device.clone()),
            ))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn permute(src: &RawTensor, perm: &[usize]) -> Result<RawTensor> {
    match (&src.device, &src.storage) {
        (Device::Cpu, _) => cpu_ops::permute(src, perm),
        (Device::Gpu(ctx), Storage::Gpu(sb)) => {
            let (out, shape) = gpu_ops::permute(ctx, sb, &src.shape, perm)?;
            Ok(RawTensor::from_gpu_buf(out, shape, src.device.clone()))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn slice_axis(src: &RawTensor, axis: usize, start: usize, len: usize) -> Result<RawTensor> {
    let dim = src.shape.dims()[axis];
    if start + len > dim {
        return Err(TensorError::InvalidArg(format!(
            "slice [{start}..{}] out of bounds for axis {axis} of length {dim}",
            start + len
        )));
    }
    match (&src.device, &src.storage) {
        (Device::Cpu, _) => cpu_ops::slice_axis(src, axis, start, len),
        (Device::Gpu(ctx), Storage::Gpu(sb)) => {
            let (out, shape) = gpu_ops::slice_axis(ctx, sb, &src.shape, axis, start, len);
            Ok(RawTensor::from_gpu_buf(out, shape, src.device.clone()))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn scatter_axis_new(
    src: &RawTensor,
    dst_shape: &Shape,
    axis: usize,
    start: usize,
) -> Result<RawTensor> {
    match (&src.device, &src.storage) {
        (Device::Cpu, _) => cpu_ops::scatter_axis_new(src, dst_shape, axis, start),
        (Device::Gpu(ctx), Storage::Gpu(sb)) => {
            let dst = ctx.alloc_f32_zeroed(dst_shape.numel());
            gpu_ops::scatter_axis(
                ctx,
                sb,
                &dst,
                dst_shape,
                axis,
                start,
                src.shape.dims()[axis],
            );
            Ok(RawTensor::from_gpu_buf(
                dst,
                dst_shape.clone(),
                src.device.clone(),
            ))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn cat(tensors: &[&RawTensor], axis: usize) -> Result<RawTensor> {
    if tensors.is_empty() {
        return Err(TensorError::InvalidArg("cat requires at least one tensor".into()));
    }
    let first = tensors[0];
    let first_dims = first.shape.dims();
    for t in &tensors[1..] {
        check_same_device(first, t)?;
        if t.shape.rank() != first.shape.rank() {
            return Err(TensorError::ShapeMismatch {
                expected: first.shape.to_string(),
                got: t.shape.to_string(),
            });
        }
        for (i, (&d0, &di)) in first_dims.iter().zip(t.shape.dims().iter()).enumerate() {
            if i != axis && d0 != di {
                return Err(TensorError::ShapeMismatch {
                    expected: first.shape.to_string(),
                    got: t.shape.to_string(),
                });
            }
        }
    }
    match &first.device {
        Device::Cpu => cpu_ops::cat(tensors, axis),
        Device::Gpu(ctx) => {
            let total_axis: usize = tensors.iter().map(|t| t.shape.dims()[axis]).sum();
            let mut out_dims = first_dims.to_vec();
            out_dims[axis] = total_axis;
            let out_shape = Shape::new(out_dims);
            let dst = ctx.alloc_f32(out_shape.numel());
            let mut offset = 0usize;
            for t in tensors {
                let len = t.shape.dims()[axis];
                let sb = t.as_gpu_buf()?;
                gpu_ops::scatter_axis(ctx, sb, &dst, &out_shape, axis, offset, len);
                offset += len;
            }
            Ok(RawTensor::from_gpu_buf(
                dst,
                out_shape,
                first.device.clone(),
            ))
        }
    }
}

pub fn repeat_kv_fwd(src: &RawTensor, n_rep: usize) -> Result<RawTensor> {
    if n_rep == 1 {
        return Ok(src.clone());
    }
    let d = src.shape.dims();
    if d.len() != 4 {
        return Err(TensorError::InvalidShape(format!(
            "repeat_kv expects 4D [B, H_kv, T, D], got {}",
            src.shape
        )));
    }
    match (&src.device, &src.storage) {
        (Device::Cpu, _) => cpu_ops::repeat_kv_fwd(src, n_rep),
        (Device::Gpu(ctx), Storage::Gpu(sb)) => {
            let out = gpu_ops::repeat_kv_fwd(ctx, sb, d[0], d[1], n_rep, d[2] * d[3]);
            Ok(RawTensor::from_gpu_buf(
                out,
                Shape::new(vec![d[0], d[1] * n_rep, d[2], d[3]]),
                src.device.clone(),
            ))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn repeat_kv_bwd(dy: &RawTensor, h_kv: usize, n_rep: usize) -> Result<RawTensor> {
    if n_rep == 1 {
        return Ok(dy.clone());
    }
    let d = dy.shape.dims();
    match (&dy.device, &dy.storage) {
        (Device::Cpu, _) => cpu_ops::repeat_kv_bwd(dy, h_kv, n_rep),
        (Device::Gpu(ctx), Storage::Gpu(dyb)) => {
            let out = gpu_ops::repeat_kv_bwd(ctx, dyb, d[0], h_kv, n_rep, d[2] * d[3]);
            Ok(RawTensor::from_gpu_buf(
                out,
                Shape::new(vec![d[0], h_kv, d[2], d[3]]),
                dy.device.clone(),
            ))
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn sum_sq(src: &RawTensor) -> Result<f32> {
    match (&src.device, &src.storage) {
        (Device::Cpu, _) => cpu_ops::sum_sq(src),
        (Device::Gpu(ctx), Storage::Gpu(sb)) => gpu_ops::sum_sq(ctx, sb),
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn sum_sq_many(tensors: &[&RawTensor]) -> Result<f32> {
    if tensors.is_empty() {
        return Ok(0.0);
    }
    match &tensors[0].device {
        Device::Cpu => {
            let mut acc = 0.0f32;
            for t in tensors {
                acc += cpu_ops::sum_sq(t)?;
            }
            Ok(acc)
        }
        Device::Gpu(ctx) => {
            let mut bufs = Vec::with_capacity(tensors.len());
            for t in tensors {
                bufs.push(t.as_gpu_buf()?.as_ref());
            }
            gpu_ops::sum_sq_many(ctx, &bufs)
        }
    }
}

pub async fn sum_sq_many_async(tensors: &[&RawTensor]) -> Result<f32> {
    if tensors.is_empty() {
        return Ok(0.0);
    }
    match &tensors[0].device {
        Device::Cpu => {
            let mut acc = 0.0f32;
            for t in tensors {
                acc += cpu_ops::sum_sq(t)?;
            }
            Ok(acc)
        }
        Device::Gpu(ctx) => {
            let mut bufs = Vec::with_capacity(tensors.len());
            for t in tensors {
                bufs.push(t.as_gpu_buf()?.as_ref());
            }
            gpu_ops::sum_sq_many_async(ctx, &bufs).await
        }
    }
}

/// Perform an AdamW step. On GPU this mutates `param`, `m`, and `v` in-place in VRAM
/// (zero host roundtrips!). On CPU it returns updated buffers.
#[allow(clippy::too_many_arguments)]
pub fn adamw_step_inplace(
    param: &mut RawTensor,
    grad: &RawTensor,
    m: &mut RawTensor,
    v: &mut RawTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u64,
) -> Result<()> {
    check_same_device(param, grad)?;
    match (&param.device, &param.storage, &grad.storage, &m.storage, &v.storage) {
        (Device::Cpu, _, _, _, _) => {
            let (np, nm, nv) =
                cpu_ops::adamw_step(param, grad, m, v, lr, beta1, beta2, eps, weight_decay, step)?;
            *param = np;
            *m = nm;
            *v = nv;
            Ok(())
        }
        (
            Device::Gpu(ctx),
            Storage::Gpu(pb),
            Storage::Gpu(gb),
            Storage::Gpu(mb),
            Storage::Gpu(vb),
        ) => {
            gpu_ops::adamw_step_inplace(ctx, pb, gb, mb, vb, lr, beta1, beta2, eps, weight_decay, step);
            Ok(())
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

pub fn sgd_step_inplace(
    param: &mut RawTensor,
    grad: &RawTensor,
    vel: &mut RawTensor,
    lr: f32,
    momentum: f32,
    weight_decay: f32,
) -> Result<()> {
    check_same_device(param, grad)?;
    match (&param.device, &param.storage, &grad.storage, &vel.storage) {
        (Device::Cpu, _, _, _) => {
            let (np, nv) = cpu_ops::sgd_step(param, grad, vel, lr, momentum, weight_decay)?;
            *param = np;
            *vel = nv;
            Ok(())
        }
        (Device::Gpu(ctx), Storage::Gpu(pb), Storage::Gpu(gb), Storage::Gpu(vb)) => {
            gpu_ops::sgd_step_inplace(ctx, pb, gb, vb, lr, momentum, weight_decay);
            Ok(())
        }
        _ => Err(TensorError::Gpu("storage/device mismatch".into())),
    }
}

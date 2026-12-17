//! Reference and rayon-parallelized CPU compute kernels matching GPU WGSL semantics exactly.

use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::error::{Result, TensorError};
use crate::shape::Shape;
use crate::simd_gemm;
use crate::storage::RawTensor;

#[inline]
fn sigmoid_f(x: f32) -> f32 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

#[inline]
fn tanh_safe(x: f32) -> f32 {
    x.clamp(-15.0, 15.0).tanh()
}

pub fn matmul_batched(
    a: &RawTensor,
    b: &RawTensor,
    trans_a: bool,
    trans_b: bool,
) -> Result<RawTensor> {
    let a_dims = a.shape.dims();
    let b_dims = b.shape.dims();
    if a_dims.len() < 2 || b_dims.len() < 2 {
        return Err(TensorError::InvalidShape(format!(
            "matmul requires rank >= 2, got {} and {}",
            a.shape, b.shape
        )));
    }
    let (m, ka) = if !trans_a {
        (a_dims[a_dims.len() - 2], a_dims[a_dims.len() - 1])
    } else {
        (a_dims[a_dims.len() - 1], a_dims[a_dims.len() - 2])
    };
    let (kb, n) = if !trans_b {
        (b_dims[b_dims.len() - 2], b_dims[b_dims.len() - 1])
    } else {
        (b_dims[b_dims.len() - 1], b_dims[b_dims.len() - 2])
    };
    if ka != kb {
        return Err(TensorError::ShapeMismatch {
            expected: format!("inner dim {ka}"),
            got: format!("{kb} (a={}, b={})", a.shape, b.shape),
        });
    }

    let a_batch_shape = Shape::new(&a_dims[..a_dims.len() - 2]);
    let b_batch_shape = Shape::new(&b_dims[..b_dims.len() - 2]);
    let out_batch_shape = a_batch_shape.broadcast_with(&b_batch_shape)?;
    let a_bs = a_batch_shape.broadcast_strides(&out_batch_shape)?;
    let b_bs = b_batch_shape.broadcast_strides(&out_batch_shape)?;
    let batch_rank = out_batch_shape.rank();
    let batch_dims = out_batch_shape.dims();

    let total_batches = out_batch_shape.numel().max(1);
    let mut out_dims = batch_dims.to_vec();
    out_dims.push(m);
    out_dims.push(n);
    let out_shape = Shape::new(out_dims);

    let a_slice = a.as_cpu_slice()?;
    let b_slice = b.as_cpu_slice()?;
    let a_mat = m * ka;
    let b_mat = kb * n;
    let c_mat = m * n;

    let mut out = vec![0.0f32; total_batches * c_mat];

    // Fast path: use our low-level SIMD 4x8 register-blocked GEMM microkernel for !trans_a && !trans_b
    if !trans_a && !trans_b && c_mat > 0 {
        let compute_batch = |batch: usize, c_slice: &mut [f32]| {
            let mut a_off = 0usize;
            let mut b_off = 0usize;
            if batch_rank > 0 {
                let mut rem = batch;
                for axis in (0..batch_rank).rev() {
                    let d = batch_dims[axis];
                    let coord = rem % d;
                    rem /= d;
                    a_off += coord * a_bs[axis] * a_mat;
                    b_off += coord * b_bs[axis] * b_mat;
                }
            }
            simd_gemm::gemm_nn(
                m,
                n,
                ka,
                &a_slice[a_off..a_off + a_mat],
                &b_slice[b_off..b_off + b_mat],
                c_slice,
            );
        };

        #[cfg(not(target_arch = "wasm32"))]
        if total_batches > 1 && total_batches * m * n * ka >= 65_536 {
            out.par_chunks_exact_mut(c_mat)
                .enumerate()
                .for_each(|(b, c_slice)| compute_batch(b, c_slice));
            return Ok(RawTensor::from_cpu_arc(Arc::new(out), out_shape));
        }

        for (b, c_slice) in out.chunks_exact_mut(c_mat).enumerate() {
            compute_batch(b, c_slice);
        }
        return Ok(RawTensor::from_cpu_arc(Arc::new(out), out_shape));
    }

    // Parallelize across (batch, row) when work is large enough
    let total_rows = total_batches * m;
    let compute_row = |global_row: usize, out_row: &mut [f32]| {
        let batch = global_row / m;
        let row = global_row % m;

        let mut a_off = 0usize;
        let mut b_off = 0usize;
        if batch_rank > 0 {
            let mut rem = batch;
            for axis in (0..batch_rank).rev() {
                let d = batch_dims[axis];
                let coord = rem % d;
                rem /= d;
                a_off += coord * a_bs[axis] * a_mat;
                b_off += coord * b_bs[axis] * b_mat;
            }
        }

        if !trans_a && trans_b {
            let a_row = &a_slice[a_off + row * ka..a_off + (row + 1) * ka];
            for j in 0..n {
                let b_col = &b_slice[b_off + j * ka..b_off + (j + 1) * ka];
                let mut acc = 0.0f32;
                for kk in 0..ka {
                    acc += a_row[kk] * b_col[kk];
                }
                out_row[j] = acc;
            }
        } else if trans_a && !trans_b {
            for kk in 0..ka {
                let av = a_slice[a_off + kk * m + row];
                let b_row = &b_slice[b_off + kk * n..b_off + (kk + 1) * n];
                for j in 0..n {
                    out_row[j] += av * b_row[j];
                }
            }
        } else {
            for j in 0..n {
                let b_col = &b_slice[b_off + j * ka..b_off + (j + 1) * ka];
                let mut acc = 0.0f32;
                for kk in 0..ka {
                    acc += a_slice[a_off + kk * m + row] * b_col[kk];
                }
                out_row[j] = acc;
            }
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    if total_rows * ka * n >= 32_768 && n > 0 {
        out.par_chunks_exact_mut(n)
            .enumerate()
            .for_each(|(gr, out_row)| compute_row(gr, out_row));
        return Ok(RawTensor::from_cpu_arc(Arc::new(out), out_shape));
    }

    if n > 0 {
        for (gr, out_row) in out.chunks_exact_mut(n).enumerate() {
            compute_row(gr, out_row);
        }
    }

    Ok(RawTensor::from_cpu_arc(Arc::new(out), out_shape))
}

pub fn unary_op(src: &RawTensor, op: u32, p0: f32, p1: f32) -> Result<RawTensor> {
    let s = src.as_cpu_slice()?;
    let out: Vec<f32> = s
        .iter()
        .map(|&x| match op {
            0 => -x,
            1 => x.exp(),
            2 => x.ln(),
            3 => x.sqrt(),
            4 => 1.0 / x,
            5 => x * x,
            6 => x.abs(),
            7 => x * p0,
            8 => x + p0,
            9 => x.max(0.0).powf(p0),
            10 => x.clamp(p0, p1),
            11 => x.max(0.0),
            12 => x * sigmoid_f(x),
            13 => {
                let k = 0.7978845608f32;
                let inner = k * (x + 0.044715 * x * x * x);
                0.5 * x * (1.0 + tanh_safe(inner))
            }
            14 => tanh_safe(x),
            15 => sigmoid_f(x),
            16 => p0,
            _ => x,
        })
        .collect();
    Ok(RawTensor::from_cpu_arc(Arc::new(out), src.shape.clone()))
}

pub fn unary_bwd(x: &RawTensor, dy: &RawTensor, op: u32, p0: f32) -> Result<RawTensor> {
    let xs = x.as_cpu_slice()?;
    let dys = dy.as_cpu_slice()?;
    let out: Vec<f32> = xs
        .iter()
        .zip(dys.iter())
        .map(|(&xv, &dyv)| match op {
            0 => {
                if xv > 0.0 {
                    dyv
                } else {
                    0.0
                }
            }
            1 => {
                let s = sigmoid_f(xv);
                dyv * s * (1.0 + xv * (1.0 - s))
            }
            2 => {
                let k = 0.7978845608f32;
                let inner = k * (xv + 0.044715 * xv * xv * xv);
                let t = tanh_safe(inner);
                let sech2 = 1.0 - t * t;
                let d_inner = k * (1.0 + 3.0 * 0.044715 * xv * xv);
                dyv * (0.5 * (1.0 + t) + 0.5 * xv * sech2 * d_inner)
            }
            3 => {
                let t = tanh_safe(xv);
                dyv * (1.0 - t * t)
            }
            4 => {
                let s = sigmoid_f(xv);
                dyv * s * (1.0 - s)
            }
            5 => {
                if xv > 0.0 {
                    dyv
                } else if xv < 0.0 {
                    -dyv
                } else {
                    0.0
                }
            }
            6 => dyv * p0 * xv.max(1e-12).powf(p0 - 1.0),
            _ => dyv,
        })
        .collect();
    Ok(RawTensor::from_cpu_arc(Arc::new(out), x.shape.clone()))
}

pub fn binary_op(a: &RawTensor, b: &RawTensor, op: u32) -> Result<RawTensor> {
    let out_shape = a.shape.broadcast_with(&b.shape)?;
    let aslice = a.as_cpu_slice()?;
    let bslice = b.as_cpu_slice()?;

    // Fast path: identical shapes
    if a.shape == b.shape {
        let out: Vec<f32> = aslice
            .iter()
            .zip(bslice.iter())
            .map(|(&av, &bv)| match op {
                0 => av + bv,
                1 => av - bv,
                2 => av * bv,
                3 => av / bv,
                4 => av.max(bv),
                5 => av.min(bv),
                _ => av + bv,
            })
            .collect();
        return Ok(RawTensor::from_cpu_arc(Arc::new(out), out_shape));
    }

    let a_strides = a.shape.broadcast_strides(&out_shape)?;
    let b_strides = b.shape.broadcast_strides(&out_shape)?;
    let out_dims = out_shape.dims();
    let rank = out_shape.rank();
    let len = out_shape.numel();
    let mut out = vec![0.0f32; len];

    for idx in 0..len {
        let mut rem = idx;
        let mut ai = 0usize;
        let mut bi = 0usize;
        for axis in (0..rank).rev() {
            let d = out_dims[axis];
            let coord = rem % d;
            rem /= d;
            ai += coord * a_strides[axis];
            bi += coord * b_strides[axis];
        }
        let av = aslice[ai];
        let bv = bslice[bi];
        out[idx] = match op {
            0 => av + bv,
            1 => av - bv,
            2 => av * bv,
            3 => av / bv,
            4 => av.max(bv),
            5 => av.min(bv),
            _ => av + bv,
        };
    }

    Ok(RawTensor::from_cpu_arc(Arc::new(out), out_shape))
}

pub fn reduce_axis(src: &RawTensor, axis: usize, op: u32, keep_dim: bool) -> Result<RawTensor> {
    let dims = src.shape.dims();
    let outer: usize = dims[..axis].iter().product::<usize>().max(1);
    let axis_len = dims[axis];
    let inner: usize = dims[axis + 1..].iter().product::<usize>().max(1);

    let mut out_dims = Vec::with_capacity(dims.len());
    for (i, &d) in dims.iter().enumerate() {
        if i == axis {
            if keep_dim {
                out_dims.push(1);
            }
        } else {
            out_dims.push(d);
        }
    }
    let out_shape = Shape::new(out_dims);
    let s = src.as_cpu_slice()?;
    let mut out = vec![0.0f32; outer * inner];

    for o in 0..outer {
        for i in 0..inner {
            let base = o * axis_len * inner + i;
            let val = if op == 2 {
                let mut m = f32::NEG_INFINITY;
                for k in 0..axis_len {
                    m = m.max(s[base + k * inner]);
                }
                m
            } else {
                let mut acc = 0.0f32;
                for k in 0..axis_len {
                    acc += s[base + k * inner];
                }
                if op == 1 {
                    acc / (axis_len as f32)
                } else {
                    acc
                }
            };
            out[o * inner + i] = val;
        }
    }
    Ok(RawTensor::from_cpu_arc(Arc::new(out), out_shape))
}

pub fn softmax_fwd(
    src: &RawTensor,
    rows: usize,
    cols: usize,
    causal: bool,
    seq_q: usize,
    offset: usize,
) -> Result<RawTensor> {
    let s = src.as_cpu_slice()?;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row_in = &s[r * cols..(r + 1) * cols];
        let row_out = &mut out[r * cols..(r + 1) * cols];
        let max_col = if causal {
            let q_pos = r % seq_q;
            (q_pos + offset + 1).min(cols)
        } else {
            cols
        };
        let mut m = f32::NEG_INFINITY;
        for &v in &row_in[..max_col] {
            if v > m {
                m = v;
            }
        }
        let mut sum = 0.0f32;
        for c in 0..max_col {
            let e = (row_in[c] - m).exp();
            row_out[c] = e;
            sum += e;
        }
        let inv = 1.0 / sum.max(1e-20);
        for c in 0..max_col {
            row_out[c] *= inv;
        }
    }
    Ok(RawTensor::from_cpu_arc(Arc::new(out), src.shape.clone()))
}

pub fn softmax_bwd(y: &RawTensor, dy: &RawTensor, rows: usize, cols: usize) -> Result<RawTensor> {
    let ys = y.as_cpu_slice()?;
    let dys = dy.as_cpu_slice()?;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let yr = &ys[r * cols..(r + 1) * cols];
        let dyr = &dys[r * cols..(r + 1) * cols];
        let dxr = &mut out[r * cols..(r + 1) * cols];
        let mut dot = 0.0f32;
        for c in 0..cols {
            dot += yr[c] * dyr[c];
        }
        for c in 0..cols {
            dxr[c] = yr[c] * (dyr[c] - dot);
        }
    }
    Ok(RawTensor::from_cpu_arc(Arc::new(out), y.shape.clone()))
}

pub fn rmsnorm_fwd(
    x: &RawTensor,
    w: &RawTensor,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<(RawTensor, RawTensor)> {
    let xs = x.as_cpu_slice()?;
    let ws = w.as_cpu_slice()?;
    let mut y = vec![0.0f32; rows * cols];
    let mut rstd = vec![0.0f32; rows];
    for r in 0..rows {
        let xr = &xs[r * cols..(r + 1) * cols];
        let yr = &mut y[r * cols..(r + 1) * cols];
        let sq: f32 = xr.iter().map(|&v| v * v).sum();
        let rs = 1.0 / (sq / (cols as f32) + eps).sqrt();
        rstd[r] = rs;
        for c in 0..cols {
            yr[c] = xr[c] * rs * ws[c];
        }
    }
    Ok((
        RawTensor::from_cpu_arc(Arc::new(y), x.shape.clone()),
        RawTensor::from_cpu_arc(Arc::new(rstd), Shape::new(vec![rows])),
    ))
}

pub fn rmsnorm_bwd(
    x: &RawTensor,
    w: &RawTensor,
    rstd: &RawTensor,
    dy: &RawTensor,
    rows: usize,
    cols: usize,
) -> Result<(RawTensor, RawTensor)> {
    let xs = x.as_cpu_slice()?;
    let ws = w.as_cpu_slice()?;
    let rs = rstd.as_cpu_slice()?;
    let dys = dy.as_cpu_slice()?;
    let mut dx = vec![0.0f32; rows * cols];
    let mut dw = vec![0.0f32; cols];
    for r in 0..rows {
        let xr = &xs[r * cols..(r + 1) * cols];
        let dyr = &dys[r * cols..(r + 1) * cols];
        let dxr = &mut dx[r * cols..(r + 1) * cols];
        let rv = rs[r];
        let mut dot = 0.0f32;
        for c in 0..cols {
            dot += dyr[c] * ws[c] * xr[c];
        }
        let scale = (dot / (cols as f32)) * rv * rv;
        for c in 0..cols {
            let g = dyr[c] * ws[c];
            dxr[c] = (g - xr[c] * scale) * rv;
            dw[c] += dyr[c] * xr[c] * rv;
        }
    }
    Ok((
        RawTensor::from_cpu_arc(Arc::new(dx), x.shape.clone()),
        RawTensor::from_cpu_arc(Arc::new(dw), w.shape.clone()),
    ))
}

pub fn layernorm_fwd(
    x: &RawTensor,
    w: &RawTensor,
    b: &RawTensor,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<(RawTensor, RawTensor, RawTensor)> {
    let xs = x.as_cpu_slice()?;
    let ws = w.as_cpu_slice()?;
    let bs = b.as_cpu_slice()?;
    let mut y = vec![0.0f32; rows * cols];
    let mut mean = vec![0.0f32; rows];
    let mut rstd = vec![0.0f32; rows];
    for r in 0..rows {
        let xr = &xs[r * cols..(r + 1) * cols];
        let yr = &mut y[r * cols..(r + 1) * cols];
        let m = xr.iter().copied().sum::<f32>() / (cols as f32);
        let var = xr.iter().map(|&v| (v - m) * (v - m)).sum::<f32>() / (cols as f32);
        let rs = 1.0 / (var + eps).sqrt();
        mean[r] = m;
        rstd[r] = rs;
        for c in 0..cols {
            yr[c] = ((xr[c] - m) * rs) * ws[c] + bs[c];
        }
    }
    Ok((
        RawTensor::from_cpu_arc(Arc::new(y), x.shape.clone()),
        RawTensor::from_cpu_arc(Arc::new(mean), Shape::new(vec![rows])),
        RawTensor::from_cpu_arc(Arc::new(rstd), Shape::new(vec![rows])),
    ))
}

pub fn layernorm_bwd(
    x: &RawTensor,
    w: &RawTensor,
    mean: &RawTensor,
    rstd: &RawTensor,
    dy: &RawTensor,
    rows: usize,
    cols: usize,
) -> Result<(RawTensor, RawTensor, RawTensor)> {
    let xs = x.as_cpu_slice()?;
    let ws = w.as_cpu_slice()?;
    let ms = mean.as_cpu_slice()?;
    let rs = rstd.as_cpu_slice()?;
    let dys = dy.as_cpu_slice()?;
    let mut dx = vec![0.0f32; rows * cols];
    let mut dw = vec![0.0f32; cols];
    let mut db = vec![0.0f32; cols];
    for r in 0..rows {
        let xr = &xs[r * cols..(r + 1) * cols];
        let dyr = &dys[r * cols..(r + 1) * cols];
        let dxr = &mut dx[r * cols..(r + 1) * cols];
        let mv = ms[r];
        let rv = rs[r];
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        for c in 0..cols {
            let xhat = (xr[c] - mv) * rv;
            let g = dyr[c] * ws[c];
            s1 += g;
            s2 += g * xhat;
        }
        let m1 = s1 / (cols as f32);
        let m2 = s2 / (cols as f32);
        for c in 0..cols {
            let xhat = (xr[c] - mv) * rv;
            let g = dyr[c] * ws[c];
            dxr[c] = (g - m1 - xhat * m2) * rv;
            dw[c] += dyr[c] * xhat;
            db[c] += dyr[c];
        }
    }
    Ok((
        RawTensor::from_cpu_arc(Arc::new(dx), x.shape.clone()),
        RawTensor::from_cpu_arc(Arc::new(dw), w.shape.clone()),
        RawTensor::from_cpu_arc(Arc::new(db), w.shape.clone()),
    ))
}

pub fn rope_op(
    x: &RawTensor,
    cos: &RawTensor,
    sin: &RawTensor,
    bh: usize,
    t_len: usize,
    half_d: usize,
    pos_offset: usize,
    backward: bool,
) -> Result<RawTensor> {
    let xs = x.as_cpu_slice()?;
    let cs = cos.as_cpu_slice()?;
    let ss = sin.as_cpu_slice()?;
    let d = half_d * 2;
    let mut y = vec![0.0f32; xs.len()];
    for b in 0..bh {
        for t in 0..t_len {
            let base = (b * t_len + t) * d;
            let cs_base = (t + pos_offset) * half_d;
            for i in 0..half_d {
                let x0 = xs[base + i];
                let x1 = xs[base + i + half_d];
                let c = cs[cs_base + i];
                let s = ss[cs_base + i];
                if !backward {
                    y[base + i] = x0 * c - x1 * s;
                    y[base + i + half_d] = x0 * s + x1 * c;
                } else {
                    y[base + i] = x0 * c + x1 * s;
                    y[base + i + half_d] = -x0 * s + x1 * c;
                }
            }
        }
    }
    Ok(RawTensor::from_cpu_arc(Arc::new(y), x.shape.clone()))
}

pub fn rope_batch_positions(
    x: &RawTensor,
    cos: &RawTensor,
    sin: &RawTensor,
    b: usize,
    h: usize,
    half_d: usize,
    pos_offsets: &[usize],
) -> Result<RawTensor> {
    let xs = x.as_cpu_slice()?;
    let cs = cos.as_cpu_slice()?;
    let ss = sin.as_cpu_slice()?;
    let d = half_d * 2;
    let mut y = vec![0.0f32; xs.len()];
    for bi in 0..b {
        let cs_base = pos_offsets[bi] * half_d;
        for hi in 0..h {
            let base = (bi * h + hi) * d;
            for i in 0..half_d {
                let x0 = xs[base + i];
                let x1 = xs[base + i + half_d];
                let c = cs[cs_base + i];
                let s = ss[cs_base + i];
                y[base + i] = x0 * c - x1 * s;
                y[base + i + half_d] = x0 * s + x1 * c;
            }
        }
    }
    Ok(RawTensor::from_cpu_arc(Arc::new(y), x.shape.clone()))
}

pub fn embedding_fwd(table: &RawTensor, indices: &[u32], out_shape: Shape) -> Result<RawTensor> {
    let ts = table.as_cpu_slice()?;
    let vocab = table.shape.dims()[0];
    let dim = table.shape.dims()[1];
    let mut out = vec![0.0f32; indices.len() * dim];
    for (i, &tok) in indices.iter().enumerate() {
        let tok_u = tok as usize;
        if tok_u < vocab {
            out[i * dim..(i + 1) * dim].copy_from_slice(&ts[tok_u * dim..(tok_u + 1) * dim]);
        }
    }
    Ok(RawTensor::from_cpu_arc(Arc::new(out), out_shape))
}

pub fn embedding_bwd(
    dy: &RawTensor,
    indices: &[u32],
    vocab_size: usize,
    dim: usize,
) -> Result<RawTensor> {
    let dys = dy.as_cpu_slice()?;
    let mut d_table = vec![0.0f32; vocab_size * dim];
    for (i, &tok) in indices.iter().enumerate() {
        let tok_u = tok as usize;
        if tok_u < vocab_size {
            let dst = &mut d_table[tok_u * dim..(tok_u + 1) * dim];
            let src = &dys[i * dim..(i + 1) * dim];
            for d in 0..dim {
                dst[d] += src[d];
            }
        }
    }
    Ok(RawTensor::from_cpu_arc(
        Arc::new(d_table),
        Shape::new(vec![vocab_size, dim]),
    ))
}

pub fn cross_entropy_fwd_bwd(
    logits: &RawTensor,
    targets: &[u32],
    rows: usize,
    vocab: usize,
    ignore_index: u32,
) -> Result<(RawTensor, RawTensor)> {
    let ls = logits.as_cpu_slice()?;
    let mut d_logits = vec![0.0f32; rows * vocab];
    let mut loss_sum = 0.0f32;
    let mut valid_count = 0usize;

    for r in 0..rows {
        let target = targets[r];
        if target == ignore_index || (target as usize) >= vocab {
            continue;
        }
        valid_count += 1;
        let row = &ls[r * vocab..(r + 1) * vocab];
        let drow = &mut d_logits[r * vocab..(r + 1) * vocab];
        let mut m = f32::NEG_INFINITY;
        for &v in row {
            if v > m {
                m = v;
            }
        }
        let mut sum_exp = 0.0f32;
        for c in 0..vocab {
            let e = (row[c] - m).exp();
            drow[c] = e;
            sum_exp += e;
        }
        let inv = 1.0 / sum_exp.max(1e-20);
        loss_sum += m + sum_exp.max(1e-20).ln() - row[target as usize];
        for c in 0..vocab {
            drow[c] *= inv;
        }
        drow[target as usize] -= 1.0;
    }

    let loss = if valid_count > 0 {
        let inv_v = 1.0 / (valid_count as f32);
        for v in &mut d_logits {
            *v *= inv_v;
        }
        loss_sum * inv_v
    } else {
        0.0
    };

    Ok((
        RawTensor::from_cpu_arc(Arc::new(vec![loss]), Shape::scalar()),
        RawTensor::from_cpu_arc(Arc::new(d_logits), logits.shape.clone()),
    ))
}

pub fn permute(src: &RawTensor, perm: &[usize]) -> Result<RawTensor> {
    let in_dims = src.shape.dims();
    let in_strides = src.shape.contiguous_strides();
    let mut out_dims = vec![0usize; perm.len()];
    let mut in_strides_perm = vec![0usize; perm.len()];
    for (i, &ax) in perm.iter().enumerate() {
        out_dims[i] = in_dims[ax];
        in_strides_perm[i] = in_strides[ax];
    }
    let out_shape = Shape::new(out_dims);
    let out_d = out_shape.dims();
    let rank = out_shape.rank();
    let len = out_shape.numel();
    let s = src.as_cpu_slice()?;
    let mut out = vec![0.0f32; len];

    for idx in 0..len {
        let mut rem = idx;
        let mut src_idx = 0usize;
        for axis in (0..rank).rev() {
            let d = out_d[axis];
            let coord = rem % d;
            rem /= d;
            src_idx += coord * in_strides_perm[axis];
        }
        out[idx] = s[src_idx];
    }
    Ok(RawTensor::from_cpu_arc(Arc::new(out), out_shape))
}

pub fn slice_axis(src: &RawTensor, axis: usize, start: usize, len: usize) -> Result<RawTensor> {
    let dims = src.shape.dims();
    let outer: usize = dims[..axis].iter().product::<usize>().max(1);
    let full_len = dims[axis];
    let inner: usize = dims[axis + 1..].iter().product::<usize>().max(1);
    let mut out_dims = dims.to_vec();
    out_dims[axis] = len;
    let s = src.as_cpu_slice()?;
    let mut out = vec![0.0f32; outer * len * inner];
    for o in 0..outer {
        let src_off = (o * full_len + start) * inner;
        let dst_off = o * len * inner;
        out[dst_off..dst_off + len * inner].copy_from_slice(&s[src_off..src_off + len * inner]);
    }
    Ok(RawTensor::from_cpu_arc(Arc::new(out), Shape::new(out_dims)))
}

pub fn scatter_axis_new(
    src: &RawTensor,
    dst_shape: &Shape,
    axis: usize,
    start: usize,
) -> Result<RawTensor> {
    let dims = dst_shape.dims();
    let outer: usize = dims[..axis].iter().product::<usize>().max(1);
    let full_len = dims[axis];
    let inner: usize = dims[axis + 1..].iter().product::<usize>().max(1);
    let slice_len = src.shape.dims()[axis];
    let s = src.as_cpu_slice()?;
    let mut out = vec![0.0f32; dst_shape.numel()];
    for o in 0..outer {
        let src_off = o * slice_len * inner;
        let dst_off = (o * full_len + start) * inner;
        out[dst_off..dst_off + slice_len * inner]
            .copy_from_slice(&s[src_off..src_off + slice_len * inner]);
    }
    Ok(RawTensor::from_cpu_arc(Arc::new(out), dst_shape.clone()))
}

pub fn cat(tensors: &[&RawTensor], axis: usize) -> Result<RawTensor> {
    let first_dims = tensors[0].shape.dims();
    let outer: usize = first_dims[..axis].iter().product::<usize>().max(1);
    let inner: usize = first_dims[axis + 1..].iter().product::<usize>().max(1);
    let total_axis: usize = tensors.iter().map(|t| t.shape.dims()[axis]).sum();
    let mut out_dims = first_dims.to_vec();
    out_dims[axis] = total_axis;
    let out_shape = Shape::new(out_dims);
    let mut out = vec![0.0f32; out_shape.numel()];

    let mut offset = 0usize;
    for t in tensors {
        let len = t.shape.dims()[axis];
        let s = t.as_cpu_slice()?;
        for o in 0..outer {
            let src_off = o * len * inner;
            let dst_off = (o * total_axis + offset) * inner;
            out[dst_off..dst_off + len * inner].copy_from_slice(&s[src_off..src_off + len * inner]);
        }
        offset += len;
    }
    Ok(RawTensor::from_cpu_arc(Arc::new(out), out_shape))
}

pub fn repeat_kv_fwd(src: &RawTensor, n_rep: usize) -> Result<RawTensor> {
    let d = src.shape.dims();
    let (b, h_kv, t, hd) = (d[0], d[1], d[2], d[3]);
    let td = t * hd;
    let s = src.as_cpu_slice()?;
    let mut out = vec![0.0f32; b * h_kv * n_rep * td];
    for bi in 0..b {
        for hi in 0..h_kv {
            let src_slice = &s[(bi * h_kv + hi) * td..(bi * h_kv + hi + 1) * td];
            for r in 0..n_rep {
                let hq = hi * n_rep + r;
                let dst_off = (bi * h_kv * n_rep + hq) * td;
                out[dst_off..dst_off + td].copy_from_slice(src_slice);
            }
        }
    }
    Ok(RawTensor::from_cpu_arc(
        Arc::new(out),
        Shape::new(vec![b, h_kv * n_rep, t, hd]),
    ))
}

pub fn repeat_kv_bwd(dy: &RawTensor, h_kv: usize, n_rep: usize) -> Result<RawTensor> {
    let d = dy.shape.dims();
    let (b, h_q, t, hd) = (d[0], d[1], d[2], d[3]);
    let td = t * hd;
    let s = dy.as_cpu_slice()?;
    let mut out = vec![0.0f32; b * h_kv * td];
    for bi in 0..b {
        for hi in 0..h_kv {
            let dst = &mut out[(bi * h_kv + hi) * td..(bi * h_kv + hi + 1) * td];
            for r in 0..n_rep {
                let hq = hi * n_rep + r;
                let src = &s[(bi * h_q + hq) * td..(bi * h_q + hq + 1) * td];
                for i in 0..td {
                    dst[i] += src[i];
                }
            }
        }
    }
    Ok(RawTensor::from_cpu_arc(
        Arc::new(out),
        Shape::new(vec![b, h_kv, t, hd]),
    ))
}

pub fn sum_sq(src: &RawTensor) -> Result<f32> {
    let s = src.as_cpu_slice()?;
    Ok(s.iter().map(|&x| x * x).sum())
}

#[allow(clippy::too_many_arguments)]
pub fn adamw_step(
    param: &RawTensor,
    grad: &RawTensor,
    m: &RawTensor,
    v: &RawTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u64,
) -> Result<(RawTensor, RawTensor, RawTensor)> {
    let ps = param.as_cpu_slice()?;
    let gs = grad.as_cpu_slice()?;
    let ms = m.as_cpu_slice()?;
    let vs = v.as_cpu_slice()?;
    let len = ps.len();
    let t = step as i32;
    let bc1 = (1.0 - beta1.powi(t)).max(1e-12);
    let bc2 = (1.0 - beta2.powi(t)).max(1e-12);

    let mut new_p = vec![0.0f32; len];
    let mut new_m = vec![0.0f32; len];
    let mut new_v = vec![0.0f32; len];
    for i in 0..len {
        let mut w = ps[i] * (1.0 - lr * weight_decay);
        let g = gs[i];
        let mi = beta1 * ms[i] + (1.0 - beta1) * g;
        let vi = beta2 * vs[i] + (1.0 - beta2) * g * g;
        let m_hat = mi / bc1;
        let v_hat = vi / bc2;
        w -= lr * m_hat / (v_hat.sqrt() + eps);
        new_p[i] = w;
        new_m[i] = mi;
        new_v[i] = vi;
    }
    Ok((
        RawTensor::from_cpu_arc(Arc::new(new_p), param.shape.clone()),
        RawTensor::from_cpu_arc(Arc::new(new_m), m.shape.clone()),
        RawTensor::from_cpu_arc(Arc::new(new_v), v.shape.clone()),
    ))
}

pub fn sgd_step(
    param: &RawTensor,
    grad: &RawTensor,
    vel: &RawTensor,
    lr: f32,
    momentum: f32,
    weight_decay: f32,
) -> Result<(RawTensor, RawTensor)> {
    let ps = param.as_cpu_slice()?;
    let gs = grad.as_cpu_slice()?;
    let vs = vel.as_cpu_slice()?;
    let len = ps.len();
    let mut new_p = vec![0.0f32; len];
    let mut new_v = vec![0.0f32; len];
    for i in 0..len {
        let w = ps[i];
        let mut g = gs[i];
        if weight_decay != 0.0 {
            g += weight_decay * w;
        }
        let v = if momentum != 0.0 {
            momentum * vs[i] + g
        } else {
            g
        };
        new_v[i] = v;
        new_p[i] = w - lr * v;
    }
    Ok((
        RawTensor::from_cpu_arc(Arc::new(new_p), param.shape.clone()),
        RawTensor::from_cpu_arc(Arc::new(new_v), vel.shape.clone()),
    ))
}

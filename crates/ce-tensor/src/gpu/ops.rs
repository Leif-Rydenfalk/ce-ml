use std::sync::Arc;
use bytemuck::{Pod, Zeroable};

use crate::error::{Result, TensorError};
use crate::gpu::{kernels, GpuBuffer, GpuContext};
use crate::shape::Shape;

#[inline]
fn div_ceil_u32(n: usize, d: u32) -> u32 {
    ((n as u64 + d as u64 - 1) / d as u64) as u32
}

/// Fold a 1D workgroup count into a WebGPU/Metal/Vulkan-compliant 2D grid (`gx <= 65535`).
/// Enables 2,048–32,768+ token attention score tensors without hitting the 65,535 1D dispatch cap!
#[inline]
fn grid_2d_for_256(len: usize) -> (u32, u32, u32) {
    let groups = div_ceil_u32(len, 256);
    if groups <= 65535 {
        (groups, 1, 1)
    } else {
        let gx = 65535u32;
        let gy = ((groups as u64 + gx as u64 - 1) / gx as u64) as u32;
        (gx, gy, 1)
    }
}

fn pack8(vals: &[usize]) -> ([u32; 4], [u32; 4]) {
    let mut a = [1u32; 4];
    let mut b = [1u32; 4];
    for (i, &v) in vals.iter().enumerate().take(8) {
        if i < 4 {
            a[i] = v as u32;
        } else {
            b[i - 4] = v as u32;
        }
    }
    (a, b)
}

fn pack8_zero(vals: &[usize]) -> ([u32; 4], [u32; 4]) {
    let mut a = [0u32; 4];
    let mut b = [0u32; 4];
    for (i, &v) in vals.iter().enumerate().take(8) {
        if i < 4 {
            a[i] = v as u32;
        } else {
            b[i - 4] = v as u32;
        }
    }
    (a, b)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatmulParams {
    m: u32,
    n: u32,
    k: u32,
    total_batches: u32,
    trans_a: u32,
    trans_b: u32,
    batch_rank: u32,
    _pad: u32,
    batch_dims: [u32; 4],
    a_bstrides: [u32; 4],
    b_bstrides: [u32; 4],
}

pub fn matmul_batched(
    gpu: &GpuContext,
    a: &GpuBuffer,
    a_shape: &Shape,
    b: &GpuBuffer,
    b_shape: &Shape,
    trans_a: bool,
    trans_b: bool,
) -> Result<(Arc<GpuBuffer>, Shape)> {
    if a_shape.rank() < 2 || b_shape.rank() < 2 {
        return Err(TensorError::InvalidShape(format!(
            "matmul requires rank >= 2, got {} and {}",
            a_shape, b_shape
        )));
    }
    let a_dims = a_shape.dims();
    let b_dims = b_shape.dims();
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
            got: format!("{kb} (a={a_shape}, b={b_shape}, trans_a={trans_a}, trans_b={trans_b})"),
        });
    }

    let a_batch_shape = Shape::new(&a_dims[..a_dims.len() - 2]);
    let b_batch_shape = Shape::new(&b_dims[..b_dims.len() - 2]);
    let out_batch_shape = a_batch_shape.broadcast_with(&b_batch_shape)?;
    if out_batch_shape.rank() > 4 {
        return Err(TensorError::InvalidShape(
            "GPU matmul supports up to 4 batch dimensions (6D tensors)".into(),
        ));
    }

    let a_mat_elems = m * ka;
    let b_mat_elems = kb * n;
    let a_bs = a_batch_shape.broadcast_strides(&out_batch_shape)?;
    let b_bs = b_batch_shape.broadcast_strides(&out_batch_shape)?;

    let mut batch_dims = [1u32; 4];
    let mut a_bstrides = [0u32; 4];
    let mut b_bstrides = [0u32; 4];
    for i in 0..out_batch_shape.rank() {
        batch_dims[i] = out_batch_shape.dims()[i] as u32;
        a_bstrides[i] = (a_bs[i] * a_mat_elems) as u32;
        b_bstrides[i] = (b_bs[i] * b_mat_elems) as u32;
    }

    let total_batches = out_batch_shape.numel().max(1);
    let mut out_dims = out_batch_shape.dims().to_vec();
    out_dims.push(m);
    out_dims.push(n);
    let out_shape = Shape::new(out_dims);
    let out_buf = gpu.alloc_f32(out_shape.numel());

    // Fast path: dedicated 100%-occupancy coalesced GEMV for single-token decode (M == 1, A @ B^T)!
    if m == 1 && !trans_a && trans_b && total_batches == 1 {
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct GemvParams {
            n: u32,
            k: u32,
            _p0: u32,
            _p1: u32,
        }
        let gp = GemvParams {
            n: n as u32,
            k: ka as u32,
            _p0: 0,
            _p1: 0,
        };
        gpu.dispatch(
            "gemv_nt",
            kernels::GEMV_NT,
            &[a, b, &out_buf],
            &gp,
            (n as u32, 1, 1),
        );
        return Ok((out_buf, out_shape));
    }

    let params = MatmulParams {
        m: m as u32,
        n: n as u32,
        k: ka as u32,
        total_batches: total_batches as u32,
        trans_a: u32::from(trans_a),
        trans_b: u32::from(trans_b),
        batch_rank: out_batch_shape.rank() as u32,
        _pad: 0,
        batch_dims,
        a_bstrides,
        b_bstrides,
    };

    gpu.dispatch(
        "matmul_batched",
        kernels::MATMUL_BATCHED,
        &[a, b, &out_buf],
        &params,
        (div_ceil_u32(n, 16), div_ceil_u32(m, 16), total_batches as u32),
    );
    Ok((out_buf, out_shape))
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct UnaryParams {
    len: u32,
    op: u32,
    p0: f32,
    p1: f32,
}

pub fn unary_op(
    gpu: &GpuContext,
    src: &GpuBuffer,
    op: u32,
    p0: f32,
    p1: f32,
) -> Arc<GpuBuffer> {
    let dst = gpu.alloc_f32(src.len);
    let params = UnaryParams {
        len: src.len as u32,
        op,
        p0,
        p1,
    };
    gpu.dispatch(
        "unary_op",
        kernels::UNARY_OP,
        &[src, &dst],
        &params,
        grid_2d_for_256(src.len),
    );
    dst
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct UnaryBwdParams {
    len: u32,
    op: u32,
    p0: f32,
    _pad: f32,
}

pub fn unary_bwd(
    gpu: &GpuContext,
    x: &GpuBuffer,
    dy: &GpuBuffer,
    op: u32,
    p0: f32,
) -> Arc<GpuBuffer> {
    let dx = gpu.alloc_f32(x.len);
    let params = UnaryBwdParams {
        len: x.len as u32,
        op,
        p0,
        _pad: 0.0,
    };
    gpu.dispatch(
        "unary_bwd",
        kernels::UNARY_BWD,
        &[x, dy, &dx],
        &params,
        grid_2d_for_256(x.len),
    );
    dx
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BinaryParams {
    len: u32,
    rank: u32,
    op: u32,
    _pad: u32,
    out_dims0: [u32; 4],
    out_dims1: [u32; 4],
    a_strides0: [u32; 4],
    a_strides1: [u32; 4],
    b_strides0: [u32; 4],
    b_strides1: [u32; 4],
}

pub fn binary_op(
    gpu: &GpuContext,
    a: &GpuBuffer,
    a_shape: &Shape,
    b: &GpuBuffer,
    b_shape: &Shape,
    op: u32,
) -> Result<(Arc<GpuBuffer>, Shape)> {
    let out_shape = a_shape.broadcast_with(b_shape)?;
    if out_shape.rank() > 8 {
        return Err(TensorError::InvalidShape(
            "GPU binary_op supports up to 8 dimensions".into(),
        ));
    }
    let a_strides = a_shape.broadcast_strides(&out_shape)?;
    let b_strides = b_shape.broadcast_strides(&out_shape)?;
    let len = out_shape.numel();
    let out = gpu.alloc_f32(len);

    let (out_dims0, out_dims1) = pack8(out_shape.dims());
    let (a_strides0, a_strides1) = pack8_zero(&a_strides);
    let (b_strides0, b_strides1) = pack8_zero(&b_strides);

    let params = BinaryParams {
        len: len as u32,
        rank: out_shape.rank() as u32,
        op,
        _pad: 0,
        out_dims0,
        out_dims1,
        a_strides0,
        a_strides1,
        b_strides0,
        b_strides1,
    };

    gpu.dispatch(
        "binary_op",
        kernels::BINARY_OP,
        &[a, b, &out],
        &params,
        grid_2d_for_256(len),
    );
    Ok((out, out_shape))
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ReduceAxisParams {
    outer: u32,
    axis_len: u32,
    inner: u32,
    op: u32,
}

pub fn reduce_axis(
    gpu: &GpuContext,
    src: &GpuBuffer,
    shape: &Shape,
    axis: usize,
    op: u32,
    keep_dim: bool,
) -> (Arc<GpuBuffer>, Shape) {
    let dims = shape.dims();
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
    let total_out = outer * inner;
    let dst = gpu.alloc_f32(total_out);

    let params = ReduceAxisParams {
        outer: outer as u32,
        axis_len: axis_len as u32,
        inner: inner as u32,
        op,
    };
    gpu.dispatch(
        "reduce_axis",
        kernels::REDUCE_AXIS,
        &[src, &dst],
        &params,
        (div_ceil_u32(total_out, 256), 1, 1),
    );
    (dst, out_shape)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SoftmaxFwdParams {
    rows: u32,
    cols: u32,
    causal: u32,
    seq_q: u32,
    offset: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

pub fn softmax_fwd(
    gpu: &GpuContext,
    src: &GpuBuffer,
    rows: usize,
    cols: usize,
    causal: bool,
    seq_q: usize,
    offset: usize,
) -> Arc<GpuBuffer> {
    let dst = gpu.alloc_f32(rows * cols);
    let params = SoftmaxFwdParams {
        rows: rows as u32,
        cols: cols as u32,
        causal: u32::from(causal),
        seq_q: seq_q as u32,
        offset: offset as u32,
        _p0: 0,
        _p1: 0,
        _p2: 0,
    };
    gpu.dispatch(
        "softmax_fwd",
        kernels::SOFTMAX_FWD,
        &[src, &dst],
        &params,
        (rows as u32, 1, 1),
    );
    dst
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RowsColsParams {
    rows: u32,
    cols: u32,
    _p0: u32,
    _p1: u32,
}

pub fn softmax_bwd(
    gpu: &GpuContext,
    y: &GpuBuffer,
    dy: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> Arc<GpuBuffer> {
    let dx = gpu.alloc_f32(rows * cols);
    let params = RowsColsParams {
        rows: rows as u32,
        cols: cols as u32,
        _p0: 0,
        _p1: 0,
    };
    gpu.dispatch(
        "softmax_bwd",
        kernels::SOFTMAX_BWD,
        &[y, dy, &dx],
        &params,
        (rows as u32, 1, 1),
    );
    dx
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NormFwdParams {
    rows: u32,
    cols: u32,
    eps: f32,
    _pad: u32,
}

pub fn rmsnorm_fwd(
    gpu: &GpuContext,
    x: &GpuBuffer,
    w: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) -> (Arc<GpuBuffer>, Arc<GpuBuffer>) {
    let y = gpu.alloc_f32(rows * cols);
    let rstd = gpu.alloc_f32(rows);
    let params = NormFwdParams {
        rows: rows as u32,
        cols: cols as u32,
        eps,
        _pad: 0,
    };
    gpu.dispatch(
        "rmsnorm_fwd",
        kernels::RMSNORM_FWD,
        &[x, w, &y, &rstd],
        &params,
        (rows as u32, 1, 1),
    );
    (y, rstd)
}

pub fn rmsnorm_bwd(
    gpu: &GpuContext,
    x: &GpuBuffer,
    w: &GpuBuffer,
    rstd: &GpuBuffer,
    dy: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> (Arc<GpuBuffer>, Arc<GpuBuffer>) {
    let dx = gpu.alloc_f32(rows * cols);
    let dw = gpu.alloc_f32(cols);
    let params = RowsColsParams {
        rows: rows as u32,
        cols: cols as u32,
        _p0: 0,
        _p1: 0,
    };
    gpu.dispatch(
        "rmsnorm_bwd_dx",
        kernels::RMSNORM_BWD_DX,
        &[x, w, rstd, dy, &dx],
        &params,
        (rows as u32, 1, 1),
    );
    gpu.dispatch(
        "rmsnorm_bwd_dw",
        kernels::RMSNORM_BWD_DW,
        &[x, rstd, dy, &dw],
        &params,
        (div_ceil_u32(cols, 256), 1, 1),
    );
    (dx, dw)
}

pub fn layernorm_fwd(
    gpu: &GpuContext,
    x: &GpuBuffer,
    w: &GpuBuffer,
    b: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
) -> (Arc<GpuBuffer>, Arc<GpuBuffer>, Arc<GpuBuffer>) {
    let y = gpu.alloc_f32(rows * cols);
    let mean = gpu.alloc_f32(rows);
    let rstd = gpu.alloc_f32(rows);
    let params = NormFwdParams {
        rows: rows as u32,
        cols: cols as u32,
        eps,
        _pad: 0,
    };
    gpu.dispatch(
        "layernorm_fwd",
        kernels::LAYERNORM_FWD,
        &[x, w, b, &y, &mean, &rstd],
        &params,
        (rows as u32, 1, 1),
    );
    (y, mean, rstd)
}

pub fn layernorm_bwd(
    gpu: &GpuContext,
    x: &GpuBuffer,
    w: &GpuBuffer,
    mean: &GpuBuffer,
    rstd: &GpuBuffer,
    dy: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> (Arc<GpuBuffer>, Arc<GpuBuffer>, Arc<GpuBuffer>) {
    let dx = gpu.alloc_f32(rows * cols);
    let dw = gpu.alloc_f32(cols);
    let db = gpu.alloc_f32(cols);
    let params = RowsColsParams {
        rows: rows as u32,
        cols: cols as u32,
        _p0: 0,
        _p1: 0,
    };
    gpu.dispatch(
        "layernorm_bwd_dx",
        kernels::LAYERNORM_BWD_DX,
        &[x, w, mean, rstd, dy, &dx],
        &params,
        (rows as u32, 1, 1),
    );
    gpu.dispatch(
        "layernorm_bwd_dwb",
        kernels::LAYERNORM_BWD_DWB,
        &[x, mean, rstd, dy, &dw, &db],
        &params,
        (div_ceil_u32(cols, 256), 1, 1),
    );
    (dx, dw, db)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RopeParams {
    bh: u32,
    t_len: u32,
    half_d: u32,
    pos_offset: u32,
    backward: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

pub fn rope_op(
    gpu: &GpuContext,
    x: &GpuBuffer,
    cos: &GpuBuffer,
    sin: &GpuBuffer,
    bh: usize,
    t_len: usize,
    half_d: usize,
    pos_offset: usize,
    backward: bool,
) -> Arc<GpuBuffer> {
    let y = gpu.alloc_f32(bh * t_len * half_d * 2);
    let params = RopeParams {
        bh: bh as u32,
        t_len: t_len as u32,
        half_d: half_d as u32,
        pos_offset: pos_offset as u32,
        backward: u32::from(backward),
        _p0: 0,
        _p1: 0,
        _p2: 0,
    };
    gpu.dispatch(
        "rope_op",
        kernels::ROPE_OP,
        &[x, cos, sin, &y],
        &params,
        (div_ceil_u32(bh * t_len * half_d, 256), 1, 1),
    );
    y
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RopeBatchPosParams {
    b: u32,
    h: u32,
    half_d: u32,
    _p0: u32,
    pos: [[u32; 4]; 4],
}

/// Apply RoPE across `B <= 16` simultaneous agents `[B, H, 1, D]` with distinct per-agent
/// `pos_offsets[0..B]` in ONE single GPU dispatch!
pub fn rope_batch_positions(
    gpu: &GpuContext,
    x: &GpuBuffer,
    cos: &GpuBuffer,
    sin: &GpuBuffer,
    b: usize,
    h: usize,
    half_d: usize,
    pos_offsets: &[usize],
) -> Arc<GpuBuffer> {
    let y = gpu.alloc_f32(b * h * half_d * 2);
    let mut pos = [[0u32; 4]; 4];
    for (i, &p) in pos_offsets.iter().take(16).enumerate() {
        pos[i / 4][i % 4] = p as u32;
    }
    let params = RopeBatchPosParams {
        b: b as u32,
        h: h as u32,
        half_d: half_d as u32,
        _p0: 0,
        pos,
    };
    gpu.dispatch(
        "rope_batch_pos_op",
        kernels::ROPE_BATCH_POS_OP,
        &[x, cos, sin, &y],
        &params,
        (div_ceil_u32(b * h * half_d, 256), 1, 1),
    );
    y
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmbeddingParams {
    n_tokens: u32,
    dim: u32,
    vocab_size: u32,
    _pad: u32,
}

pub fn embedding_fwd(
    gpu: &GpuContext,
    table: &GpuBuffer,
    indices: &GpuBuffer,
    n_tokens: usize,
    dim: usize,
    vocab_size: usize,
) -> Arc<GpuBuffer> {
    let out = gpu.alloc_f32(n_tokens * dim);
    let params = EmbeddingParams {
        n_tokens: n_tokens as u32,
        dim: dim as u32,
        vocab_size: vocab_size as u32,
        _pad: 0,
    };
    gpu.dispatch(
        "embedding_fwd",
        kernels::EMBEDDING_FWD,
        &[table, indices, &out],
        &params,
        (div_ceil_u32(n_tokens * dim, 256), 1, 1),
    );
    out
}

pub fn embedding_bwd(
    gpu: &GpuContext,
    dy: &GpuBuffer,
    indices: &GpuBuffer,
    n_tokens: usize,
    dim: usize,
    vocab_size: usize,
) -> Arc<GpuBuffer> {
    // Must be zero-initialized before atomic scatter-add!
    let d_table = gpu.alloc_f32_zeroed(vocab_size * dim);
    let params = EmbeddingParams {
        n_tokens: n_tokens as u32,
        dim: dim as u32,
        vocab_size: vocab_size as u32,
        _pad: 0,
    };
    gpu.dispatch(
        "embedding_bwd",
        kernels::EMBEDDING_BWD,
        &[dy, indices, &d_table],
        &params,
        (div_ceil_u32(n_tokens * dim, 256), 1, 1),
    );
    d_table
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CrossEntropyParams {
    rows: u32,
    vocab: u32,
    ignore_index: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LenParams {
    len: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

pub fn cross_entropy_fwd_bwd(
    gpu: &GpuContext,
    logits: &GpuBuffer,
    targets: &GpuBuffer,
    rows: usize,
    vocab: usize,
    ignore_index: u32,
) -> (Arc<GpuBuffer>, Arc<GpuBuffer>) {
    let losses = gpu.alloc_f32(rows);
    let valids = gpu.alloc_f32(rows);
    let d_logits_raw = gpu.alloc_f32(rows * vocab);
    let out_loss = gpu.alloc_f32(1);
    let out_inv_valid = gpu.alloc_f32(1);
    let d_logits = gpu.alloc_f32(rows * vocab);

    let ce_params = CrossEntropyParams {
        rows: rows as u32,
        vocab: vocab as u32,
        ignore_index,
        _pad: 0,
    };
    gpu.dispatch(
        "cross_entropy_row",
        kernels::CROSS_ENTROPY_ROW,
        &[logits, targets, &losses, &valids, &d_logits_raw],
        &ce_params,
        (rows as u32, 1, 1),
    );

    let mean_params = LenParams {
        len: rows as u32,
        _p0: 0,
        _p1: 0,
        _p2: 0,
    };
    gpu.dispatch(
        "cross_entropy_mean",
        kernels::CROSS_ENTROPY_MEAN,
        &[&losses, &valids, &out_loss, &out_inv_valid],
        &mean_params,
        (1, 1, 1),
    );

    let scale_params = LenParams {
        len: (rows * vocab) as u32,
        _p0: 0,
        _p1: 0,
        _p2: 0,
    };
    gpu.dispatch(
        "scale_by_scalar_buf",
        kernels::SCALE_BY_SCALAR_BUF,
        &[&d_logits_raw, &out_inv_valid, &d_logits],
        &scale_params,
        (div_ceil_u32(rows * vocab, 256), 1, 1),
    );

    (out_loss, d_logits)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PermuteParams {
    len: u32,
    rank: u32,
    _p0: u32,
    _p1: u32,
    out_dims0: [u32; 4],
    out_dims1: [u32; 4],
    in_strides_perm0: [u32; 4],
    in_strides_perm1: [u32; 4],
}

pub fn permute(
    gpu: &GpuContext,
    src: &GpuBuffer,
    shape: &Shape,
    perm: &[usize],
) -> Result<(Arc<GpuBuffer>, Shape)> {
    if perm.len() != shape.rank() || shape.rank() > 8 {
        return Err(TensorError::InvalidShape(format!(
            "invalid permute {perm:?} for shape {shape}"
        )));
    }
    let in_dims = shape.dims();
    let in_strides = shape.contiguous_strides();
    let mut out_dims = vec![0usize; perm.len()];
    let mut in_strides_perm = vec![0usize; perm.len()];
    for (i, &ax) in perm.iter().enumerate() {
        out_dims[i] = in_dims[ax];
        in_strides_perm[i] = in_strides[ax];
    }
    let out_shape = Shape::new(out_dims);
    let len = out_shape.numel();
    let dst = gpu.alloc_f32(len);

    let (out_dims0, out_dims1) = pack8(out_shape.dims());
    let (in_strides_perm0, in_strides_perm1) = pack8_zero(&in_strides_perm);
    let params = PermuteParams {
        len: len as u32,
        rank: out_shape.rank() as u32,
        _p0: 0,
        _p1: 0,
        out_dims0,
        out_dims1,
        in_strides_perm0,
        in_strides_perm1,
    };
    gpu.dispatch(
        "permute_nd",
        kernels::PERMUTE_ND,
        &[src, &dst],
        &params,
        (div_ceil_u32(len, 256), 1, 1),
    );
    Ok((dst, out_shape))
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SliceAxisParams {
    outer: u32,
    full_len: u32,
    slice_len: u32,
    inner: u32,
    start: u32,
    mode: u32,
    _p0: u32,
    _p1: u32,
}

pub fn slice_axis(
    gpu: &GpuContext,
    src: &GpuBuffer,
    shape: &Shape,
    axis: usize,
    start: usize,
    len: usize,
) -> (Arc<GpuBuffer>, Shape) {
    let dims = shape.dims();
    let outer: usize = dims[..axis].iter().product::<usize>().max(1);
    let full_len = dims[axis];
    let inner: usize = dims[axis + 1..].iter().product::<usize>().max(1);
    let mut out_dims = dims.to_vec();
    out_dims[axis] = len;
    let out_shape = Shape::new(out_dims);
    let dst = gpu.alloc_f32(out_shape.numel());

    // Fast hardware-DMA path for contiguous axis-0 slices (e.g. [B, H, 1, D] -> [1, H, 1, D]):
    // Zero compute pipeline switch, zero uniform buffer, zero bind-group allocation!
    if outer == 1 {
        let src_off = (start * inner * 4) as u64;
        let byte_len = (len * inner * 4) as u64;
        gpu.copy_sub_buffer(src, src_off, &dst, 0, byte_len);
        return (dst, out_shape);
    }

    let params = SliceAxisParams {
        outer: outer as u32,
        full_len: full_len as u32,
        slice_len: len as u32,
        inner: inner as u32,
        start: start as u32,
        mode: 0,
        _p0: 0,
        _p1: 0,
    };
    gpu.dispatch(
        "slice_axis",
        kernels::SLICE_AXIS,
        &[src, &dst],
        &params,
        (div_ceil_u32(outer * len * inner, 256), 1, 1),
    );
    (dst, out_shape)
}

pub fn scatter_axis(
    gpu: &GpuContext,
    src: &GpuBuffer,
    dst: &GpuBuffer,
    dst_shape: &Shape,
    axis: usize,
    start: usize,
    slice_len: usize,
) {
    let dims = dst_shape.dims();
    let outer: usize = dims[..axis].iter().product::<usize>().max(1);
    let full_len = dims[axis];
    let inner: usize = dims[axis + 1..].iter().product::<usize>().max(1);

    let params = SliceAxisParams {
        outer: outer as u32,
        full_len: full_len as u32,
        slice_len: slice_len as u32,
        inner: inner as u32,
        start: start as u32,
        mode: 1,
        _p0: 0,
        _p1: 0,
    };
    gpu.dispatch(
        "slice_axis",
        kernels::SLICE_AXIS,
        &[src, dst],
        &params,
        (div_ceil_u32(outer * slice_len * inner, 256), 1, 1),
    );
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RepeatKvParams {
    b: u32,
    h_kv: u32,
    n_rep: u32,
    td: u32,
}

pub fn repeat_kv_fwd(
    gpu: &GpuContext,
    src: &GpuBuffer,
    b: usize,
    h_kv: usize,
    n_rep: usize,
    td: usize,
) -> Arc<GpuBuffer> {
    let dst = gpu.alloc_f32(b * h_kv * n_rep * td);
    let params = RepeatKvParams {
        b: b as u32,
        h_kv: h_kv as u32,
        n_rep: n_rep as u32,
        td: td as u32,
    };
    gpu.dispatch(
        "repeat_kv_fwd",
        kernels::REPEAT_KV_FWD,
        &[src, &dst],
        &params,
        (div_ceil_u32(b * h_kv * n_rep * td, 256), 1, 1),
    );
    dst
}

pub fn repeat_kv_bwd(
    gpu: &GpuContext,
    dy: &GpuBuffer,
    b: usize,
    h_kv: usize,
    n_rep: usize,
    td: usize,
) -> Arc<GpuBuffer> {
    let dx = gpu.alloc_f32(b * h_kv * td);
    let params = RepeatKvParams {
        b: b as u32,
        h_kv: h_kv as u32,
        n_rep: n_rep as u32,
        td: td as u32,
    };
    gpu.dispatch(
        "repeat_kv_bwd",
        kernels::REPEAT_KV_BWD,
        &[dy, &dx],
        &params,
        (div_ceil_u32(b * h_kv * td, 256), 1, 1),
    );
    dx
}

pub fn sum_sq_dispatch(gpu: &GpuContext, buffers: &[&GpuBuffer]) -> Option<Arc<GpuBuffer>> {
    let mut partials: Vec<Arc<GpuBuffer>> = Vec::with_capacity(buffers.len());
    let mut total_elems = 0usize;
    for buf in buffers {
        if buf.len == 0 {
            continue;
        }
        let groups = div_ceil_u32(buf.len, 256);
        let pbuf = gpu.alloc_f32(groups as usize);
        let params = LenParams {
            len: buf.len as u32,
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        gpu.dispatch(
            "sum_sq_partial",
            kernels::SUM_SQ_PARTIAL,
            &[buf, &pbuf],
            &params,
            (groups, 1, 1),
        );
        total_elems += groups as usize;
        partials.push(pbuf);
    }
    if total_elems == 0 {
        return None;
    }
    let combined = gpu.alloc_f32(total_elems);
    gpu.copy_many_into(&partials, &combined);
    Some(combined)
}

pub fn sum_sq(gpu: &GpuContext, src: &GpuBuffer) -> Result<f32> {
    sum_sq_many(gpu, &[src])
}

/// Compute combined sum-of-squares across many GPU buffers with only a SINGLE GPU->CPU sync!
pub fn sum_sq_many(gpu: &GpuContext, buffers: &[&GpuBuffer]) -> Result<f32> {
    let Some(combined) = sum_sq_dispatch(gpu, buffers) else {
        return Ok(0.0);
    };
    let host = gpu.read_f32(&combined)?;
    Ok(host.into_iter().sum())
}

pub async fn sum_sq_many_async(gpu: &GpuContext, buffers: &[&GpuBuffer]) -> Result<f32> {
    let Some(combined) = sum_sq_dispatch(gpu, buffers) else {
        return Ok(0.0);
    };
    let host = gpu.read_f32_async(&combined).await?;
    Ok(host.into_iter().sum())
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AdamWParams {
    len: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    bc1: f32,
    bc2: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn adamw_step_inplace(
    gpu: &GpuContext,
    param: &GpuBuffer,
    grad: &GpuBuffer,
    m: &GpuBuffer,
    v: &GpuBuffer,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u64,
) {
    let t = step as i32;
    let params = AdamWParams {
        len: param.len as u32,
        lr,
        beta1,
        beta2,
        eps,
        weight_decay,
        bc1: (1.0 - beta1.powi(t)).max(1e-12),
        bc2: (1.0 - beta2.powi(t)).max(1e-12),
    };
    gpu.dispatch(
        "adamw_step",
        kernels::ADAMW_STEP,
        &[param, grad, m, v],
        &params,
        (div_ceil_u32(param.len, 256), 1, 1),
    );
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SgdParams {
    len: u32,
    lr: f32,
    momentum: f32,
    weight_decay: f32,
}

pub fn sgd_step_inplace(
    gpu: &GpuContext,
    param: &GpuBuffer,
    grad: &GpuBuffer,
    vel: &GpuBuffer,
    lr: f32,
    momentum: f32,
    weight_decay: f32,
) {
    let params = SgdParams {
        len: param.len as u32,
        lr,
        momentum,
        weight_decay,
    };
    gpu.dispatch(
        "sgd_step",
        kernels::SGD_STEP,
        &[param, grad, vel],
        &params,
        (div_ceil_u32(param.len, 256), 1, 1),
    );
}

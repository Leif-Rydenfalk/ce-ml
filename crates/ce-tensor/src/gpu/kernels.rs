//! WGSL GPU compute shaders for all `ce-tensor` forward, backward, and optimizer operations.
//!
//! Designed for cross-platform portability across Metal (Apple Silicon), Vulkan (NVIDIA/AMD),
//! DX12, and WebGPU via `wgpu`. All uniform structs use 16-byte aligned `vec4` / scalar packing.

/// Tiled 16x16 shared-memory batched matrix multiplication with optional transpose and batch broadcast.
/// Computes C[b, i, j] = sum_k opA(A)[b_a, i, k] * opB(B)[b_b, k, j].
pub const MATMUL_BATCHED: &str = r#"
struct Params {
    m: u32,
    n: u32,
    k: u32,
    total_batches: u32,
    trans_a: u32,
    trans_b: u32,
    batch_rank: u32,
    _pad: u32,
    batch_dims: vec4<u32>,
    a_bstrides: vec4<u32>,
    b_bstrides: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> tile_a: array<f32, 256>;
var<workgroup> tile_b: array<f32, 256>;

fn vec4_get(v: vec4<u32>, idx: u32) -> u32 {
    switch idx {
        case 0u: { return v.x; }
        case 1u: { return v.y; }
        case 2u: { return v.z; }
        default: { return v.w; }
    }
}

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let row = wid.y * 16u + lid.y;
    let col = wid.x * 16u + lid.x;
    let batch = wid.z;

    var a_batch_off: u32 = 0u;
    var b_batch_off: u32 = 0u;
    if (p.batch_rank > 0u) {
        var rem = batch;
        for (var i: u32 = 0u; i < p.batch_rank; i = i + 1u) {
            let axis = p.batch_rank - 1u - i;
            let dim = vec4_get(p.batch_dims, axis);
            let coord = rem % dim;
            rem = rem / dim;
            a_batch_off = a_batch_off + coord * vec4_get(p.a_bstrides, axis);
            b_batch_off = b_batch_off + coord * vec4_get(p.b_bstrides, axis);
        }
    }

    let c_batch_off = batch * p.m * p.n;
    var acc: f32 = 0.0;
    let num_tiles = (p.k + 15u) / 16u;

    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let a_col = t * 16u + lid.x;
        var a_val: f32 = 0.0;
        if (batch < p.total_batches && row < p.m && a_col < p.k) {
            if (p.trans_a == 0u) {
                a_val = a[a_batch_off + row * p.k + a_col];
            } else {
                a_val = a[a_batch_off + a_col * p.m + row];
            }
        }
        tile_a[lid.y * 16u + lid.x] = a_val;

        let b_row = t * 16u + lid.y;
        var b_val: f32 = 0.0;
        if (batch < p.total_batches && b_row < p.k && col < p.n) {
            if (p.trans_b == 0u) {
                b_val = b[b_batch_off + b_row * p.n + col];
            } else {
                b_val = b[b_batch_off + col * p.k + b_row];
            }
        }
        tile_b[lid.y * 16u + lid.x] = b_val;

        workgroupBarrier();

        for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {
            acc = acc + tile_a[lid.y * 16u + kk] * tile_b[kk * 16u + lid.x];
        }

        workgroupBarrier();
    }

    if (batch < p.total_batches && row < p.m && col < p.n) {
        c[c_batch_off + row * p.n + col] = acc;
    }
}
"#;

/// High-occupancy coalesced GEMV kernel for single-token decode (`M == 1, trans_a == false, trans_b == true`).
/// Computes `c[n] = dot(a[0..k], b[n, 0..k])` with 64 threads cooperating along K per output row.
/// Uses 100% of GPU threads (vs 6.25% in 16x16 tiled GEMM when M=1) and fully coalesced memory reads.
pub const GEMV_NT: &str = r#"
struct Params {
    n: u32,
    k: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> sh: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let row = wid.x;
    let tid = lid.x;
    if (row >= p.n) { return; }

    let b_off = row * p.k;
    var acc: f32 = 0.0;
    var kk = tid;
    while (kk < p.k) {
        acc = acc + a[kk] * b[b_off + kk];
        kk = kk + 64u;
    }
    sh[tid] = acc;
    workgroupBarrier();

    var stride: u32 = 32u;
    while (stride > 0u) {
        if (tid < stride) {
            sh[tid] = sh[tid] + sh[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (tid == 0u) {
        c[row] = sh[0];
    }
}
"#;

/// Elementwise unary operations.
pub const UNARY_OP: &str = r#"
struct Params {
    len: u32,
    op: u32,
    p0: f32,
    p1: f32,
}

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

fn sigmoid_f(x: f32) -> f32 {
    if (x >= 0.0) {
        let z = exp(-x);
        return 1.0 / (1.0 + z);
    } else {
        let z = exp(x);
        return z / (1.0 + z);
    }
}

fn tanh_safe(x: f32) -> f32 {
    let c = clamp(x, -15.0, 15.0);
    return tanh(c);
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let idx = (wid.y * num_wg.x + wid.x) * 256u + lid.x;
    if (idx >= p.len) { return; }
    let x = src[idx];
    var y: f32 = x;
    switch p.op {
        case 0u: { y = -x; }
        case 1u: { y = exp(x); }
        case 2u: { y = log(x); }
        case 3u: { y = sqrt(x); }
        case 4u: { y = 1.0 / x; }
        case 5u: { y = x * x; }
        case 6u: { y = abs(x); }
        case 7u: { y = x * p.p0; }
        case 8u: { y = x + p.p0; }
        case 9u: { y = pow(max(x, 0.0), p.p0); }
        case 10u: { y = clamp(x, p.p0, p.p1); }
        case 11u: { y = max(x, 0.0); }
        case 12u: { y = x * sigmoid_f(x); }
        case 13u: {
            // GELU tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
            let k = 0.7978845608;
            let inner = k * (x + 0.044715 * x * x * x);
            y = 0.5 * x * (1.0 + tanh_safe(inner));
        }
        case 14u: { y = tanh_safe(x); }
        case 15u: { y = sigmoid_f(x); }
        case 16u: { y = p.p0; }
        default: { y = x; }
    }
    dst[idx] = y;
}
"#;

/// Elementwise unary backward: takes forward input `x` and upstream grad `dy`, writes `dx`.
pub const UNARY_BWD: &str = r#"
struct Params {
    len: u32,
    op: u32,
    p0: f32,
    _pad: f32,
}

@group(0) @binding(0) var<storage, read> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> dy_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> dx_buf: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

fn sigmoid_f(x: f32) -> f32 {
    if (x >= 0.0) {
        let z = exp(-x);
        return 1.0 / (1.0 + z);
    } else {
        let z = exp(x);
        return z / (1.0 + z);
    }
}

fn tanh_safe(x: f32) -> f32 {
    return tanh(clamp(x, -15.0, 15.0));
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let idx = (wid.y * num_wg.x + wid.x) * 256u + lid.x;
    if (idx >= p.len) { return; }
    let x = x_buf[idx];
    let dy = dy_buf[idx];
    var dx: f32 = 0.0;
    switch p.op {
        case 0u: { // relu_bwd
            dx = select(0.0, dy, x > 0.0);
        }
        case 1u: { // silu_bwd: s * (1 + x * (1 - s))
            let s = sigmoid_f(x);
            dx = dy * s * (1.0 + x * (1.0 - s));
        }
        case 2u: { // gelu_bwd
            let k = 0.7978845608;
            let inner = k * (x + 0.044715 * x * x * x);
            let t = tanh_safe(inner);
            let sech2 = 1.0 - t * t;
            let d_inner = k * (1.0 + 3.0 * 0.044715 * x * x);
            dx = dy * (0.5 * (1.0 + t) + 0.5 * x * sech2 * d_inner);
        }
        case 3u: { // tanh_bwd
            let t = tanh_safe(x);
            dx = dy * (1.0 - t * t);
        }
        case 4u: { // sigmoid_bwd
            let s = sigmoid_f(x);
            dx = dy * s * (1.0 - s);
        }
        case 5u: { // abs_bwd
            if (x > 0.0) { dx = dy; } else if (x < 0.0) { dx = -dy; } else { dx = 0.0; }
        }
        case 6u: { // powf_bwd: p0 * x^(p0 - 1)
            dx = dy * p.p0 * pow(max(x, 1e-12), p.p0 - 1.0);
        }
        default: { dx = dy; }
    }
    dx_buf[idx] = dx;
}
"#;

/// N-dimensional broadcast binary operation (up to 8 dimensions).
pub const BINARY_OP: &str = r#"
struct Params {
    len: u32,
    rank: u32,
    op: u32,
    _pad: u32,
    out_dims0: vec4<u32>,
    out_dims1: vec4<u32>,
    a_strides0: vec4<u32>,
    a_strides1: vec4<u32>,
    b_strides0: vec4<u32>,
    b_strides1: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

fn get8(v0: vec4<u32>, v1: vec4<u32>, idx: u32) -> u32 {
    switch idx {
        case 0u: { return v0.x; }
        case 1u: { return v0.y; }
        case 2u: { return v0.z; }
        case 3u: { return v0.w; }
        case 4u: { return v1.x; }
        case 5u: { return v1.y; }
        case 6u: { return v1.z; }
        default: { return v1.w; }
    }
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let idx = (wid.y * num_wg.x + wid.x) * 256u + lid.x;
    if (idx >= p.len) { return; }

    var rem = idx;
    var a_idx: u32 = 0u;
    var b_idx: u32 = 0u;
    for (var i: u32 = 0u; i < p.rank; i = i + 1u) {
        let axis = p.rank - 1u - i;
        let dim = get8(p.out_dims0, p.out_dims1, axis);
        let coord = rem % dim;
        rem = rem / dim;
        a_idx = a_idx + coord * get8(p.a_strides0, p.a_strides1, axis);
        b_idx = b_idx + coord * get8(p.b_strides0, p.b_strides1, axis);
    }

    let av = a[a_idx];
    let bv = b[b_idx];
    var y: f32 = 0.0;
    switch p.op {
        case 0u: { y = av + bv; }
        case 1u: { y = av - bv; }
        case 2u: { y = av * bv; }
        case 3u: { y = av / bv; }
        case 4u: { y = max(av, bv); }
        case 5u: { y = min(av, bv); }
        default: { y = av + bv; }
    }
    out[idx] = y;
}
"#;

/// Reduce (sum) a tensor `src` along a single axis `axis` into `dst` (for sum/mean/broadcast backward).
/// `outer = product(dims[..axis])`, `axis_len = dims[axis]`, `inner = product(dims[axis+1..])`.
pub const REDUCE_AXIS: &str = r#"
struct Params {
    outer: u32,
    axis_len: u32,
    inner: u32,
    op: u32, // 0 = sum, 1 = mean, 2 = max
}

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total_out = p.outer * p.inner;
    if (idx >= total_out) { return; }

    let o = idx / p.inner;
    let i = idx % p.inner;
    let base = o * p.axis_len * p.inner + i;

    if (p.op == 2u) {
        var m: f32 = -3.4028234e38;
        for (var k: u32 = 0u; k < p.axis_len; k = k + 1u) {
            m = max(m, src[base + k * p.inner]);
        }
        dst[idx] = m;
    } else {
        var acc: f32 = 0.0;
        for (var k: u32 = 0u; k < p.axis_len; k = k + 1u) {
            acc = acc + src[base + k * p.inner];
        }
        if (p.op == 1u) {
            acc = acc / f32(p.axis_len);
        }
        dst[idx] = acc;
    }
}
"#;

/// Row-wise numerically stable Softmax with optional causal masking (1 workgroup per row).
pub const SOFTMAX_FWD: &str = r#"
struct Params {
    rows: u32,
    cols: u32,
    causal: u32,
    seq_q: u32,
    offset: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

var<workgroup> shared_val: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let row = wid.x;
    let tid = lid.x;
    if (row >= p.rows) { return; }

    let row_off = row * p.cols;
    var max_valid_col: u32 = p.cols;
    if (p.causal != 0u) {
        let q_pos = row % p.seq_q;
        max_valid_col = min(p.cols, q_pos + p.offset + 1u);
    }

    var local_max: f32 = -3.4028234e38;
    var c = tid;
    while (c < max_valid_col) {
        local_max = max(local_max, src[row_off + c]);
        c = c + 256u;
    }
    shared_val[tid] = local_max;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            shared_val[tid] = max(shared_val[tid], shared_val[tid + stride]);
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let row_max = shared_val[0];
    workgroupBarrier();

    var local_sum: f32 = 0.0;
    c = tid;
    while (c < p.cols) {
        var v: f32 = 0.0;
        if (c < max_valid_col) {
            v = exp(src[row_off + c] - row_max);
            local_sum = local_sum + v;
        }
        dst[row_off + c] = v;
        c = c + 256u;
    }
    shared_val[tid] = local_sum;
    workgroupBarrier();

    stride = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            shared_val[tid] = shared_val[tid] + shared_val[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let inv_sum = 1.0 / max(shared_val[0], 1e-20);
    workgroupBarrier();

    c = tid;
    while (c < p.cols) {
        dst[row_off + c] = dst[row_off + c] * inv_sum;
        c = c + 256u;
    }
}
"#;

/// Row-wise Softmax backward: dx = y * (dy - sum(y * dy)) (1 workgroup per row).
pub const SOFTMAX_BWD: &str = r#"
struct Params {
    rows: u32,
    cols: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> y_buf: array<f32>;
@group(0) @binding(1) var<storage, read> dy_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> dx_buf: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> shared_val: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let row = wid.x;
    let tid = lid.x;
    if (row >= p.rows) { return; }

    let row_off = row * p.cols;
    var local_dot: f32 = 0.0;
    var c = tid;
    while (c < p.cols) {
        local_dot = local_dot + y_buf[row_off + c] * dy_buf[row_off + c];
        c = c + 256u;
    }
    shared_val[tid] = local_dot;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            shared_val[tid] = shared_val[tid] + shared_val[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let dot = shared_val[0];
    workgroupBarrier();

    c = tid;
    while (c < p.cols) {
        let y = y_buf[row_off + c];
        dx_buf[row_off + c] = y * (dy_buf[row_off + c] - dot);
        c = c + 256u;
    }
}
"#;

/// RMSNorm forward: y = x * rstd * weight, saving rstd per row.
pub const RMSNORM_FWD: &str = r#"
struct Params {
    rows: u32,
    cols: u32,
    eps: f32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> w_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> rstd_buf: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> shared_val: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let row = wid.x;
    let tid = lid.x;
    if (row >= p.rows) { return; }

    let row_off = row * p.cols;
    var local_sq: f32 = 0.0;
    var c = tid;
    while (c < p.cols) {
        let v = x_buf[row_off + c];
        local_sq = local_sq + v * v;
        c = c + 256u;
    }
    shared_val[tid] = local_sq;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            shared_val[tid] = shared_val[tid] + shared_val[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let rstd = inverseSqrt(shared_val[0] / f32(p.cols) + p.eps);
    if (tid == 0u) {
        rstd_buf[row] = rstd;
    }
    workgroupBarrier();

    c = tid;
    while (c < p.cols) {
        y_buf[row_off + c] = x_buf[row_off + c] * rstd * w_buf[c];
        c = c + 256u;
    }
}
"#;

/// RMSNorm backward for dx (1 workgroup per row).
pub const RMSNORM_BWD_DX: &str = r#"
struct Params {
    rows: u32,
    cols: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> w_buf: array<f32>;
@group(0) @binding(2) var<storage, read> rstd_buf: array<f32>;
@group(0) @binding(3) var<storage, read> dy_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> dx_buf: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> shared_val: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let row = wid.x;
    let tid = lid.x;
    if (row >= p.rows) { return; }

    let row_off = row * p.cols;
    let rstd = rstd_buf[row];

    var local_dot: f32 = 0.0;
    var c = tid;
    while (c < p.cols) {
        local_dot = local_dot + dy_buf[row_off + c] * w_buf[c] * x_buf[row_off + c];
        c = c + 256u;
    }
    shared_val[tid] = local_dot;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            shared_val[tid] = shared_val[tid] + shared_val[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let scale = (shared_val[0] / f32(p.cols)) * rstd * rstd;
    workgroupBarrier();

    c = tid;
    while (c < p.cols) {
        let g = dy_buf[row_off + c] * w_buf[c];
        dx_buf[row_off + c] = (g - x_buf[row_off + c] * scale) * rstd;
        c = c + 256u;
    }
}
"#;

/// RMSNorm backward for dw (1 thread per feature column).
pub const RMSNORM_BWD_DW: &str = r#"
struct Params {
    rows: u32,
    cols: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> rstd_buf: array<f32>;
@group(0) @binding(2) var<storage, read> dy_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> dw_buf: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    if (col >= p.cols) { return; }

    var acc: f32 = 0.0;
    for (var r: u32 = 0u; r < p.rows; r = r + 1u) {
        let idx = r * p.cols + col;
        acc = acc + dy_buf[idx] * x_buf[idx] * rstd_buf[r];
    }
    dw_buf[col] = acc;
}
"#;

/// LayerNorm forward: y = ((x - mean) * rstd) * w + b.
pub const LAYERNORM_FWD: &str = r#"
struct Params {
    rows: u32,
    cols: u32,
    eps: f32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> w_buf: array<f32>;
@group(0) @binding(2) var<storage, read> b_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> mean_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> rstd_buf: array<f32>;
@group(0) @binding(6) var<uniform> p: Params;

var<workgroup> shared_val: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let row = wid.x;
    let tid = lid.x;
    if (row >= p.rows) { return; }

    let row_off = row * p.cols;
    var local_sum: f32 = 0.0;
    var c = tid;
    while (c < p.cols) {
        local_sum = local_sum + x_buf[row_off + c];
        c = c + 256u;
    }
    shared_val[tid] = local_sum;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            shared_val[tid] = shared_val[tid] + shared_val[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let mean = shared_val[0] / f32(p.cols);
    workgroupBarrier();

    var local_var: f32 = 0.0;
    c = tid;
    while (c < p.cols) {
        let d = x_buf[row_off + c] - mean;
        local_var = local_var + d * d;
        c = c + 256u;
    }
    shared_val[tid] = local_var;
    workgroupBarrier();

    stride = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            shared_val[tid] = shared_val[tid] + shared_val[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let rstd = inverseSqrt(shared_val[0] / f32(p.cols) + p.eps);
    if (tid == 0u) {
        mean_buf[row] = mean;
        rstd_buf[row] = rstd;
    }
    workgroupBarrier();

    c = tid;
    while (c < p.cols) {
        let xhat = (x_buf[row_off + c] - mean) * rstd;
        y_buf[row_off + c] = xhat * w_buf[c] + b_buf[c];
        c = c + 256u;
    }
}
"#;

/// LayerNorm backward for dx (1 workgroup per row).
pub const LAYERNORM_BWD_DX: &str = r#"
struct Params {
    rows: u32,
    cols: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> w_buf: array<f32>;
@group(0) @binding(2) var<storage, read> mean_buf: array<f32>;
@group(0) @binding(3) var<storage, read> rstd_buf: array<f32>;
@group(0) @binding(4) var<storage, read> dy_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> dx_buf: array<f32>;
@group(0) @binding(6) var<uniform> p: Params;

var<workgroup> shared_s1: array<f32, 256>;
var<workgroup> shared_s2: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let row = wid.x;
    let tid = lid.x;
    if (row >= p.rows) { return; }

    let row_off = row * p.cols;
    let mean = mean_buf[row];
    let rstd = rstd_buf[row];

    var s1: f32 = 0.0;
    var s2: f32 = 0.0;
    var c = tid;
    while (c < p.cols) {
        let xhat = (x_buf[row_off + c] - mean) * rstd;
        let g = dy_buf[row_off + c] * w_buf[c];
        s1 = s1 + g;
        s2 = s2 + g * xhat;
        c = c + 256u;
    }
    shared_s1[tid] = s1;
    shared_s2[tid] = s2;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            shared_s1[tid] = shared_s1[tid] + shared_s1[tid + stride];
            shared_s2[tid] = shared_s2[tid] + shared_s2[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let m1 = shared_s1[0] / f32(p.cols);
    let m2 = shared_s2[0] / f32(p.cols);
    workgroupBarrier();

    c = tid;
    while (c < p.cols) {
        let xhat = (x_buf[row_off + c] - mean) * rstd;
        let g = dy_buf[row_off + c] * w_buf[c];
        dx_buf[row_off + c] = (g - m1 - xhat * m2) * rstd;
        c = c + 256u;
    }
}
"#;

/// LayerNorm backward for dw and db (1 thread per feature column).
pub const LAYERNORM_BWD_DWB: &str = r#"
struct Params {
    rows: u32,
    cols: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> mean_buf: array<f32>;
@group(0) @binding(2) var<storage, read> rstd_buf: array<f32>;
@group(0) @binding(3) var<storage, read> dy_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> dw_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> db_buf: array<f32>;
@group(0) @binding(6) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    if (col >= p.cols) { return; }

    var acc_w: f32 = 0.0;
    var acc_b: f32 = 0.0;
    for (var r: u32 = 0u; r < p.rows; r = r + 1u) {
        let idx = r * p.cols + col;
        let xhat = (x_buf[idx] - mean_buf[r]) * rstd_buf[r];
        let dy = dy_buf[idx];
        acc_w = acc_w + dy * xhat;
        acc_b = acc_b + dy;
    }
    dw_buf[col] = acc_w;
    db_buf[col] = acc_b;
}
"#;

/// Rotary Positional Embedding (RoPE) forward and backward on `[B, H, T, D]` with `cos/sin: [MaxT, D/2]`.
pub const ROPE_BATCH_POS_OP: &str = r#"
struct Params {
    b: u32,
    h: u32,
    half_d: u32,
    _p0: u32,
    pos: array<vec4<u32>, 4>,
}

@group(0) @binding(0) var<storage, read> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> cos_buf: array<f32>;
@group(0) @binding(2) var<storage, read> sin_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_buf: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = p.b * p.h * p.half_d;
    if (idx >= total) { return; }

    let i = idx % p.half_d;
    let bh = idx / p.half_d;
    let bi = bh / p.h;
    let pos_off = p.pos[bi >> 2u][bi & 3u];

    let d = p.half_d * 2u;
    let base = bh * d;
    let x0 = x_buf[base + i];
    let x1 = x_buf[base + i + p.half_d];

    let cs_idx = pos_off * p.half_d + i;
    let c = cos_buf[cs_idx];
    let s = sin_buf[cs_idx];

    y_buf[base + i] = x0 * c - x1 * s;
    y_buf[base + i + p.half_d] = x0 * s + x1 * c;
}
"#;

pub const ROPE_OP: &str = r#"
struct Params {
    bh: u32,
    t_len: u32,
    half_d: u32,
    pos_offset: u32,
    backward: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> cos_buf: array<f32>;
@group(0) @binding(2) var<storage, read> sin_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_buf: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = p.bh * p.t_len * p.half_d;
    if (idx >= total) { return; }

    let i = idx % p.half_d;
    let tmp = idx / p.half_d;
    let t = tmp % p.t_len;
    let bh = tmp / p.t_len;

    let d = p.half_d * 2u;
    let base = (bh * p.t_len + t) * d;
    let x0 = x_buf[base + i];
    let x1 = x_buf[base + i + p.half_d];

    let cs_idx = (t + p.pos_offset) * p.half_d + i;
    let c = cos_buf[cs_idx];
    let s = sin_buf[cs_idx];

    if (p.backward == 0u) {
        y_buf[base + i] = x0 * c - x1 * s;
        y_buf[base + i + p.half_d] = x0 * s + x1 * c;
    } else {
        y_buf[base + i] = x0 * c + x1 * s;
        y_buf[base + i + p.half_d] = -x0 * s + x1 * c;
    }
}
"#;

/// Embedding lookup forward: out[i, d] = table[indices[i], d].
pub const EMBEDDING_FWD: &str = r#"
struct Params {
    n_tokens: u32,
    dim: u32,
    vocab_size: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> table: array<f32>;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = p.n_tokens * p.dim;
    if (idx >= total) { return; }

    let tok_i = idx / p.dim;
    let d = idx % p.dim;
    let token_id = indices[tok_i];
    if (token_id < p.vocab_size) {
        out[idx] = table[token_id * p.dim + d];
    } else {
        out[idx] = 0.0;
    }
}
"#;

/// Embedding scatter-add backward using portable WGSL atomic<u32> CAS float addition.
pub const EMBEDDING_BWD: &str = r#"
struct Params {
    n_tokens: u32,
    dim: u32,
    vocab_size: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read_write> d_table: array<atomic<u32>>;
@group(0) @binding(3) var<uniform> p: Params;

fn atomic_add_f32(slot: u32, val: f32) {
    var old_bits = atomicLoad(&d_table[slot]);
    loop {
        let new_val = bitcast<f32>(old_bits) + val;
        let new_bits = bitcast<u32>(new_val);
        let res = atomicCompareExchangeWeak(&d_table[slot], old_bits, new_bits);
        if (res.exchanged) {
            break;
        }
        old_bits = res.old_value;
    }
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = p.n_tokens * p.dim;
    if (idx >= total) { return; }

    let tok_i = idx / p.dim;
    let d = idx % p.dim;
    let token_id = indices[tok_i];
    if (token_id < p.vocab_size) {
        atomic_add_f32(token_id * p.dim + d, dy[idx]);
    }
}
"#;

/// Fused Cross-Entropy forward + unscaled gradient wrt logits (1 workgroup per row).
/// Writes per-row loss (0 if ignored), valid indicator (1.0 or 0.0), and unscaled d_logits.
pub const CROSS_ENTROPY_ROW: &str = r#"
struct Params {
    rows: u32,
    vocab: u32,
    ignore_index: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> targets: array<u32>;
@group(0) @binding(2) var<storage, read_write> losses: array<f32>;
@group(0) @binding(3) var<storage, read_write> valids: array<f32>;
@group(0) @binding(4) var<storage, read_write> d_logits: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> shared_val: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let row = wid.x;
    let tid = lid.x;
    if (row >= p.rows) { return; }

    let row_off = row * p.vocab;
    let tgt = targets[row];
    let is_valid = (tgt != p.ignore_index) && (tgt < p.vocab);

    var local_max: f32 = -3.4028234e38;
    if (is_valid) {
        var c = tid;
        while (c < p.vocab) {
            local_max = max(local_max, logits[row_off + c]);
            c = c + 256u;
        }
    }
    shared_val[tid] = local_max;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            shared_val[tid] = max(shared_val[tid], shared_val[tid + stride]);
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let row_max = shared_val[0];
    workgroupBarrier();

    var local_sum: f32 = 0.0;
    if (is_valid) {
        var c = tid;
        while (c < p.vocab) {
            local_sum = local_sum + exp(logits[row_off + c] - row_max);
            c = c + 256u;
        }
    }
    shared_val[tid] = local_sum;
    workgroupBarrier();

    stride = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            shared_val[tid] = shared_val[tid] + shared_val[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let sum_exp = max(shared_val[0], 1e-20);
    let log_sum_exp = row_max + log(sum_exp);
    if (tid == 0u) {
        if (is_valid) {
            losses[row] = log_sum_exp - logits[row_off + tgt];
            valids[row] = 1.0;
        } else {
            losses[row] = 0.0;
            valids[row] = 0.0;
        }
    }
    workgroupBarrier();

    let inv_sum = 1.0 / sum_exp;
    var c = tid;
    while (c < p.vocab) {
        if (is_valid) {
            var prob = exp(logits[row_off + c] - row_max) * inv_sum;
            if (c == tgt) {
                prob = prob - 1.0;
            }
            d_logits[row_off + c] = prob;
        } else {
            d_logits[row_off + c] = 0.0;
        }
        c = c + 256u;
    }
}
"#;

/// Finalize cross-entropy: compute scalar mean loss and reciprocal valid count.
pub const CROSS_ENTROPY_MEAN: &str = r#"
struct Params {
    rows: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read> losses: array<f32>;
@group(0) @binding(1) var<storage, read> valids: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_loss: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_inv_valid: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> sh_loss: array<f32, 256>;
var<workgroup> sh_valid: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var l_acc: f32 = 0.0;
    var v_acc: f32 = 0.0;
    var r = tid;
    while (r < p.rows) {
        l_acc = l_acc + losses[r];
        v_acc = v_acc + valids[r];
        r = r + 256u;
    }
    sh_loss[tid] = l_acc;
    sh_valid[tid] = v_acc;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            sh_loss[tid] = sh_loss[tid] + sh_loss[tid + stride];
            sh_valid[tid] = sh_valid[tid] + sh_valid[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (tid == 0u) {
        let vc = sh_valid[0];
        if (vc > 0.0) {
            out_loss[0] = sh_loss[0] / vc;
            out_inv_valid[0] = 1.0 / vc;
        } else {
            out_loss[0] = 0.0;
            out_inv_valid[0] = 0.0;
        }
    }
}
"#;

/// Scale a buffer by a 1-element scalar buffer `scale[0]` (used for cross-entropy d_logits & grad clipping).
pub const SCALE_BY_SCALAR_BUF: &str = r#"
struct Params {
    len: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read> scale_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.len) { return; }
    dst[idx] = src[idx] * scale_buf[0];
}
"#;

/// Arbitrary N-dimensional permute (up to 8 dims) writing contiguous output.
pub const PERMUTE_ND: &str = r#"
struct Params {
    len: u32,
    rank: u32,
    _p0: u32,
    _p1: u32,
    out_dims0: vec4<u32>,
    out_dims1: vec4<u32>,
    in_strides_perm0: vec4<u32>,
    in_strides_perm1: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

fn get8(v0: vec4<u32>, v1: vec4<u32>, idx: u32) -> u32 {
    switch idx {
        case 0u: { return v0.x; }
        case 1u: { return v0.y; }
        case 2u: { return v0.z; }
        case 3u: { return v0.w; }
        case 4u: { return v1.x; }
        case 5u: { return v1.y; }
        case 6u: { return v1.z; }
        default: { return v1.w; }
    }
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let idx = (wid.y * num_wg.x + wid.x) * 256u + lid.x;
    if (idx >= p.len) { return; }

    var rem = idx;
    var src_idx: u32 = 0u;
    for (var i: u32 = 0u; i < p.rank; i = i + 1u) {
        let axis = p.rank - 1u - i;
        let dim = get8(p.out_dims0, p.out_dims1, axis);
        let coord = rem % dim;
        rem = rem / dim;
        src_idx = src_idx + coord * get8(p.in_strides_perm0, p.in_strides_perm1, axis);
    }
    dst[idx] = src[src_idx];
}
"#;

/// Slice copy along a single axis: copies `[outer, slice_len, inner]` from `[outer, full_len, inner]`
/// (mode=0: gather slice into dst; mode=1: scatter slice from src into dst at `start`).
pub const SLICE_AXIS: &str = r#"
struct Params {
    outer: u32,
    full_len: u32,
    slice_len: u32,
    inner: u32,
    start: u32,
    mode: u32, // 0 = gather, 1 = scatter
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = p.outer * p.slice_len * p.inner;
    if (idx >= total) { return; }

    let i = idx % p.inner;
    let tmp = idx / p.inner;
    let s = tmp % p.slice_len;
    let o = tmp / p.slice_len;

    let full_idx = (o * p.full_len + (p.start + s)) * p.inner + i;
    if (p.mode == 0u) {
        dst[idx] = src[full_idx];
    } else {
        dst[full_idx] = src[idx];
    }
}
"#;

/// GQA repeat_kv forward: `[B, H_kv, T, D] -> [B, H_kv * n_rep, T, D]`.
pub const REPEAT_KV_FWD: &str = r#"
struct Params {
    b: u32,
    h_kv: u32,
    n_rep: u32,
    td: u32,
}

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let h_q = p.h_kv * p.n_rep;
    let total = p.b * h_q * p.td;
    if (idx >= total) { return; }

    let td_i = idx % p.td;
    let tmp = idx / p.td;
    let hq_i = tmp % h_q;
    let b_i = tmp / h_q;
    let hkv_i = hq_i / p.n_rep;

    dst[idx] = src[(b_i * p.h_kv + hkv_i) * p.td + td_i];
}
"#;

/// GQA repeat_kv backward: sums across `n_rep` repeated heads.
pub const REPEAT_KV_BWD: &str = r#"
struct Params {
    b: u32,
    h_kv: u32,
    n_rep: u32,
    td: u32,
}

@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read_write> dx: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = p.b * p.h_kv * p.td;
    if (idx >= total) { return; }

    let td_i = idx % p.td;
    let tmp = idx / p.td;
    let hkv_i = tmp % p.h_kv;
    let b_i = tmp / p.h_kv;
    let h_q = p.h_kv * p.n_rep;

    var acc: f32 = 0.0;
    for (var r: u32 = 0u; r < p.n_rep; r = r + 1u) {
        let hq_i = hkv_i * p.n_rep + r;
        acc = acc + dy[(b_i * h_q + hq_i) * p.td + td_i];
    }
    dx[idx] = acc;
}
"#;

/// Parallel sum-of-squares reduction into partial sums (1 output f32 per workgroup).
pub const SUM_SQ_PARTIAL: &str = r#"
struct Params {
    len: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> partials: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

var<workgroup> sh: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let idx = wid.x * 256u + tid;
    var v: f32 = 0.0;
    if (idx < p.len) {
        let x = src[idx];
        v = x * x;
    }
    sh[tid] = v;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            sh[tid] = sh[tid] + sh[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (tid == 0u) {
        partials[wid.x] = sh[0];
    }
}
"#;

/// Fused in-place AdamW optimizer step entirely in GPU VRAM.
pub const ADAMW_STEP: &str = r#"
struct Params {
    len: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    bc1: f32, // 1.0 - beta1^t
    bc2: f32, // 1.0 - beta2^t
}

@group(0) @binding(0) var<storage, read_write> param: array<f32>;
@group(0) @binding(1) var<storage, read> grad: array<f32>;
@group(0) @binding(2) var<storage, read_write> m_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> v_buf: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.len) { return; }

    var w = param[idx];
    let g = grad[idx];

    // Decoupled weight decay
    w = w * (1.0 - p.lr * p.weight_decay);

    let m = p.beta1 * m_buf[idx] + (1.0 - p.beta1) * g;
    let v = p.beta2 * v_buf[idx] + (1.0 - p.beta2) * g * g;
    m_buf[idx] = m;
    v_buf[idx] = v;

    let m_hat = m / p.bc1;
    let v_hat = v / p.bc2;
    param[idx] = w - p.lr * m_hat / (sqrt(v_hat) + p.eps);
}
"#;

/// Fused in-place SGD with momentum and weight decay step on GPU.
pub const SGD_STEP: &str = r#"
struct Params {
    len: u32,
    lr: f32,
    momentum: f32,
    weight_decay: f32,
}

@group(0) @binding(0) var<storage, read_write> param: array<f32>;
@group(0) @binding(1) var<storage, read> grad: array<f32>;
@group(0) @binding(2) var<storage, read_write> vel: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.len) { return; }

    let w = param[idx];
    var g = grad[idx];
    if (p.weight_decay != 0.0) {
        g = g + p.weight_decay * w;
    }
    var v = g;
    if (p.momentum != 0.0) {
        v = p.momentum * vel[idx] + g;
        vel[idx] = v;
    }
    param[idx] = w - p.lr * v;
}
"#;

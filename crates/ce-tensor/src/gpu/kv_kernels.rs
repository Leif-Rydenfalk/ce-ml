//! Low-level WGSL GPU compute shaders for high-efficiency KV caches:
//! - Pre-allocated & Sliding-Window Attention-Sink Ring KV Cache (`KV_SCATTER_WRITE`)
//! - Fused Online-Softmax Flash-Decode Attention (`FLASH_DECODE_ATTN`)
//! - Per-Token Symmetric INT8 Packed Quantized KV Cache (`KV_QUANT_INT8_WRITE` + `FLASH_DECODE_ATTN_INT8`)
//! - vLLM-style PagedAttention Block-Table KV Cache (`PAGED_KV_WRITE` + `FLASH_DECODE_ATTN_PAGED`)
//! - DeepSeek-V2/V3 Multi-Head Latent Attention Absorbed Flash-Decode (`FLASH_DECODE_MLA_ABSORBED` + `FLASH_DECODE_MLA_INT8`)

/// In-place scatter-write of new KV tokens `[B, H_kv, T_new, D]` into a pre-allocated
/// `[B, H_kv, capacity, D]` buffer, with optional Attention-Sink ring wraparound!
pub const KV_SCATTER_WRITE: &str = r#"
struct Params {
    b: u32,
    h_kv: u32,
    t_new: u32,
    d: u32,
    capacity: u32,
    start_pos: u32,
    sink_len: u32,
    ring_mode: u32, // 0 = linear, 1 = attention-sink ring buffer
}

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> cache: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = p.b * p.h_kv * p.t_new * p.d;
    if (idx >= total) { return; }

    let di = idx % p.d;
    let tmp1 = idx / p.d;
    let ti = tmp1 % p.t_new;
    let tmp2 = tmp1 / p.t_new;
    let hi = tmp2 % p.h_kv;
    let bi = tmp2 / p.h_kv;

    let logical_pos = p.start_pos + ti;
    var slot: u32 = logical_pos;
    if (p.ring_mode != 0u && logical_pos >= p.capacity) {
        let win = max(p.capacity - p.sink_len, 1u);
        slot = p.sink_len + ((logical_pos - p.sink_len) % win);
    }
    if (slot < p.capacity) {
        let dst_idx = (((bi * p.h_kv + hi) * p.capacity) + slot) * p.d + di;
        cache[dst_idx] = src[idx];
    }
}
"#;

/// Fused single-pass online-softmax Flash-Decode attention for `T_q = 1` over pre-allocated
/// `[B, H_kv, capacity, D]` K and V caches. Supports MHA, GQA, and MQA with ZERO score tensor
/// materialization and ZERO KV copying! (Supports head_dim <= 256, arbitrary context length.)
pub const FLASH_DECODE_ATTN: &str = r#"
struct Params {
    b: u32,
    h_q: u32,
    h_kv: u32,
    d: u32,
    capacity: u32,
    valid_len: u32,
    scale: f32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> q_buf: array<f32>;
@group(0) @binding(1) var<storage, read> k_cache: array<f32>;
@group(0) @binding(2) var<storage, read> v_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> sh_q: array<f32, 256>;
var<workgroup> sh_out: array<f32, 256>;
var<workgroup> sh_scores: array<f32, 64>;
var<workgroup> sh_red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let bh = wid.x;
    let tid = lid.x;
    if (bh >= p.b * p.h_q) { return; }

    let bi = bh / p.h_q;
    let hq = bh % p.h_q;
    let n_rep = p.h_q / p.h_kv;
    let hkv = hq / n_rep;

    let q_off = bh * p.d;
    let kv_base = (bi * p.h_kv + hkv) * p.capacity * p.d;

    // Load Q into workgroup SRAM and zero output accumulator
    var di = tid;
    while (di < p.d) {
        sh_q[di] = q_buf[q_off + di];
        sh_out[di] = 0.0;
        di = di + 64u;
    }
    workgroupBarrier();

    var run_max: f32 = -3.4028234e38;
    var run_sum: f32 = 0.0;

    let num_tiles = (p.valid_len + 63u) / 64u;
    for (var tile: u32 = 0u; tile < num_tiles; tile = tile + 1u) {
        let t_start = tile * 64u;
        let t = t_start + tid;
        let tile_len = min(64u, p.valid_len - t_start);

        // Compute Q . K[t] * scale
        var score: f32 = -3.4028234e38;
        if (t < p.valid_len) {
            let k_off = kv_base + t * p.d;
            var dot: f32 = 0.0;
            for (var k: u32 = 0u; k < p.d; k = k + 1u) {
                dot = dot + sh_q[k] * k_cache[k_off + k];
            }
            score = dot * p.scale;
        }
        sh_scores[tid] = score;
        sh_red[tid] = score;
        workgroupBarrier();

        // Parallel max reduction across 64 lanes
        var stride: u32 = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = max(sh_red[tid], sh_red[tid + stride]);
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let tile_max = sh_red[0];
        workgroupBarrier();
        let new_max = max(run_max, tile_max);
        let alpha = select(0.0, exp(run_max - new_max), run_sum > 0.0);

        var prob: f32 = 0.0;
        if (t < p.valid_len) {
            prob = exp(sh_scores[tid] - new_max);
        }
        sh_scores[tid] = prob;
        sh_red[tid] = prob;
        workgroupBarrier();

        // Parallel sum reduction across 64 lanes
        stride = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = sh_red[tid] + sh_red[tid + stride];
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let tile_sum = sh_red[0];
        run_sum = run_sum * alpha + tile_sum;
        run_max = new_max;
        workgroupBarrier();

        // Update sh_out[d] = sh_out[d] * alpha + sum_k prob[k] * V[t_start + k, d]
        di = tid;
        while (di < p.d) {
            var acc = sh_out[di] * alpha;
            for (var k: u32 = 0u; k < tile_len; k = k + 1u) {
                acc = acc + sh_scores[k] * v_cache[kv_base + (t_start + k) * p.d + di];
            }
            sh_out[di] = acc;
            di = di + 64u;
        }
        workgroupBarrier();
    }

    let inv_sum = 1.0 / max(run_sum, 1e-20);
    di = tid;
    while (di < p.d) {
        out_buf[q_off + di] = sh_out[di] * inv_sum;
        di = di + 64u;
    }
}
"#;

/// Per-token per-head symmetric INT8 quantization packing 4 signed i8s per u32 (4x VRAM savings!).
/// Input `src: [B, H_kv, T_new, D]` (D multiple of 4) -> writes into pre-allocated
/// `q_cache: [B, H_kv, capacity, D/4]` (`u32`) and `scales: [B, H_kv, capacity]` (`f32`).
pub const KV_QUANT_INT8_WRITE: &str = r#"
struct Params {
    b: u32,
    h_kv: u32,
    t_new: u32,
    d: u32,
    capacity: u32,
    start_pos: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> q_cache: array<u32>;
@group(0) @binding(2) var<storage, read_write> scales: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

fn quant_i8_byte(v: f32, inv_scale: f32) -> u32 {
    let q = clamp(i32(round(v * inv_scale)), -127, 127);
    return bitcast<u32>(q) & 0xFFu;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let total_rows = p.b * p.h_kv * p.t_new;
    if (row >= total_rows) { return; }

    let ti = row % p.t_new;
    let tmp = row / p.t_new;
    let hi = tmp % p.h_kv;
    let bi = tmp / p.h_kv;
    let slot = p.start_pos + ti;
    if (slot >= p.capacity) { return; }

    let src_off = row * p.d;
    var amax: f32 = 0.0;
    for (var k: u32 = 0u; k < p.d; k = k + 1u) {
        amax = max(amax, abs(src[src_off + k]));
    }
    let scale = max(amax / 127.0, 1e-8);
    let inv_scale = 1.0 / scale;

    let scale_idx = (bi * p.h_kv + hi) * p.capacity + slot;
    scales[scale_idx] = scale;

    let d4 = p.d / 4u;
    let dst_off = scale_idx * d4;
    for (var g: u32 = 0u; g < d4; g = g + 1u) {
        let base = src_off + g * 4u;
        let b0 = quant_i8_byte(src[base], inv_scale);
        let b1 = quant_i8_byte(src[base + 1u], inv_scale);
        let b2 = quant_i8_byte(src[base + 2u], inv_scale);
        let b3 = quant_i8_byte(src[base + 3u], inv_scale);
        q_cache[dst_off + g] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }
}
"#;

/// Fused Flash-Decode attention reading 4x-compressed packed INT8 K & V directly from VRAM
/// and dequantizing on-the-fly in registers!
pub const FLASH_DECODE_ATTN_INT8: &str = r#"
struct Params {
    b: u32,
    h_q: u32,
    h_kv: u32,
    d: u32,
    capacity: u32,
    valid_len: u32,
    scale: f32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> q_buf: array<f32>;
@group(0) @binding(1) var<storage, read> k_q: array<u32>;
@group(0) @binding(2) var<storage, read> k_scales: array<f32>;
@group(0) @binding(3) var<storage, read> v_q: array<u32>;
@group(0) @binding(4) var<storage, read> v_scales: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(6) var<uniform> p: Params;

var<workgroup> sh_q: array<f32, 256>;
var<workgroup> sh_out: array<f32, 256>;
var<workgroup> sh_scores: array<f32, 64>;
var<workgroup> sh_red: array<f32, 64>;

fn unpack_i8(word: u32, shift: u32) -> f32 {
    let shifted = bitcast<i32>(word << (24u - shift)) >> 24;
    return f32(shifted);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let bh = wid.x;
    let tid = lid.x;
    if (bh >= p.b * p.h_q) { return; }

    let bi = bh / p.h_q;
    let hq = bh % p.h_q;
    let n_rep = p.h_q / p.h_kv;
    let hkv = hq / n_rep;

    let d4 = p.d / 4u;
    let q_off = bh * p.d;
    let sc_base = (bi * p.h_kv + hkv) * p.capacity;
    let kv_base4 = sc_base * d4;

    var di = tid;
    while (di < p.d) {
        sh_q[di] = q_buf[q_off + di];
        sh_out[di] = 0.0;
        di = di + 64u;
    }
    workgroupBarrier();

    var run_max: f32 = -3.4028234e38;
    var run_sum: f32 = 0.0;

    let num_tiles = (p.valid_len + 63u) / 64u;
    for (var tile: u32 = 0u; tile < num_tiles; tile = tile + 1u) {
        let t_start = tile * 64u;
        let t = t_start + tid;
        let tile_len = min(64u, p.valid_len - t_start);

        var score: f32 = -3.4028234e38;
        if (t < p.valid_len) {
            let k_off4 = kv_base4 + t * d4;
            let ks = k_scales[sc_base + t];
            var dot: f32 = 0.0;
            for (var g: u32 = 0u; g < d4; g = g + 1u) {
                let w = k_q[k_off4 + g];
                let d0 = g * 4u;
                dot = dot + sh_q[d0] * unpack_i8(w, 0u);
                dot = dot + sh_q[d0 + 1u] * unpack_i8(w, 8u);
                dot = dot + sh_q[d0 + 2u] * unpack_i8(w, 16u);
                dot = dot + sh_q[d0 + 3u] * unpack_i8(w, 24u);
            }
            score = dot * ks * p.scale;
        }
        sh_scores[tid] = score;
        sh_red[tid] = score;
        workgroupBarrier();

        var stride: u32 = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = max(sh_red[tid], sh_red[tid + stride]);
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let tile_max = sh_red[0];
        workgroupBarrier();
        let new_max = max(run_max, tile_max);
        let alpha = select(0.0, exp(run_max - new_max), run_sum > 0.0);

        var prob: f32 = 0.0;
        if (t < p.valid_len) {
            prob = exp(sh_scores[tid] - new_max);
        }
        sh_scores[tid] = prob;
        sh_red[tid] = prob;
        workgroupBarrier();

        stride = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = sh_red[tid] + sh_red[tid + stride];
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let tile_sum = sh_red[0];
        run_sum = run_sum * alpha + tile_sum;
        run_max = new_max;
        workgroupBarrier();

        // Update 4 output elements per packed u32 word!
        var gi = tid;
        while (gi < d4) {
            let d0 = gi * 4u;
            var a0 = sh_out[d0] * alpha;
            var a1 = sh_out[d0 + 1u] * alpha;
            var a2 = sh_out[d0 + 2u] * alpha;
            var a3 = sh_out[d0 + 3u] * alpha;
            for (var k: u32 = 0u; k < tile_len; k = k + 1u) {
                let tk = t_start + k;
                let w_prob = sh_scores[k] * v_scales[sc_base + tk];
                let word = v_q[kv_base4 + tk * d4 + gi];
                a0 = a0 + w_prob * unpack_i8(word, 0u);
                a1 = a1 + w_prob * unpack_i8(word, 8u);
                a2 = a2 + w_prob * unpack_i8(word, 16u);
                a3 = a3 + w_prob * unpack_i8(word, 24u);
            }
            sh_out[d0] = a0;
            sh_out[d0 + 1u] = a1;
            sh_out[d0 + 2u] = a2;
            sh_out[d0 + 3u] = a3;
            gi = gi + 64u;
        }
        workgroupBarrier();
    }

    let inv_sum = 1.0 / max(run_sum, 1e-20);
    di = tid;
    while (di < p.d) {
        out_buf[q_off + di] = sh_out[di] * inv_sum;
        di = di + 64u;
    }
}
"#;

/// vLLM-style PagedAttention physical block scatter write.
/// Pool layout: `[num_blocks, H_kv, block_size, D]`. Page table: `[B, max_blocks]`.
pub const PAGED_KV_WRITE: &str = r#"
struct Params {
    b: u32,
    h_kv: u32,
    t_new: u32,
    d: u32,
    block_size: u32,
    max_blocks: u32,
    start_pos: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read> page_table: array<u32>;
@group(0) @binding(2) var<storage, read_write> pool: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = p.b * p.h_kv * p.t_new * p.d;
    if (idx >= total) { return; }

    let di = idx % p.d;
    let tmp1 = idx / p.d;
    let ti = tmp1 % p.t_new;
    let tmp2 = tmp1 / p.t_new;
    let hi = tmp2 % p.h_kv;
    let bi = tmp2 / p.h_kv;

    let pos = p.start_pos + ti;
    let logical_blk = pos / p.block_size;
    let slot = pos % p.block_size;
    if (logical_blk < p.max_blocks) {
        let phys_blk = page_table[bi * p.max_blocks + logical_blk];
        let dst_idx = (((phys_blk * p.h_kv + hi) * p.block_size) + slot) * p.d + di;
        pool[dst_idx] = src[idx];
    }
}
"#;

/// vLLM-style PagedAttention Fused Flash-Decode walking `page_table` directly on GPU!
pub const FLASH_DECODE_ATTN_PAGED: &str = r#"
struct Params {
    b: u32,
    h_q: u32,
    h_kv: u32,
    d: u32,
    block_size: u32,
    max_blocks: u32,
    valid_len: u32,
    scale: f32,
}

@group(0) @binding(0) var<storage, read> q_buf: array<f32>;
@group(0) @binding(1) var<storage, read> k_pool: array<f32>;
@group(0) @binding(2) var<storage, read> v_pool: array<f32>;
@group(0) @binding(3) var<storage, read> page_table: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> sh_q: array<f32, 256>;
var<workgroup> sh_out: array<f32, 256>;
var<workgroup> sh_scores: array<f32, 64>;
var<workgroup> sh_red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let bh = wid.x;
    let tid = lid.x;
    if (bh >= p.b * p.h_q) { return; }

    let bi = bh / p.h_q;
    let hq = bh % p.h_q;
    let n_rep = p.h_q / p.h_kv;
    let hkv = hq / n_rep;

    let q_off = bh * p.d;
    let pt_base = bi * p.max_blocks;

    var di = tid;
    while (di < p.d) {
        sh_q[di] = q_buf[q_off + di];
        sh_out[di] = 0.0;
        di = di + 64u;
    }
    workgroupBarrier();

    var run_max: f32 = -3.4028234e38;
    var run_sum: f32 = 0.0;

    let num_tiles = (p.valid_len + 63u) / 64u;
    for (var tile: u32 = 0u; tile < num_tiles; tile = tile + 1u) {
        let t_start = tile * 64u;
        let t = t_start + tid;
        let tile_len = min(64u, p.valid_len - t_start);

        var score: f32 = -3.4028234e38;
        if (t < p.valid_len) {
            let phys_blk = page_table[pt_base + (t / p.block_size)];
            let slot = t % p.block_size;
            let k_off = (((phys_blk * p.h_kv + hkv) * p.block_size) + slot) * p.d;
            var dot: f32 = 0.0;
            for (var k: u32 = 0u; k < p.d; k = k + 1u) {
                dot = dot + sh_q[k] * k_pool[k_off + k];
            }
            score = dot * p.scale;
        }
        sh_scores[tid] = score;
        sh_red[tid] = score;
        workgroupBarrier();

        var stride: u32 = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = max(sh_red[tid], sh_red[tid + stride]);
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let tile_max = sh_red[0];
        workgroupBarrier();
        let new_max = max(run_max, tile_max);
        let alpha = select(0.0, exp(run_max - new_max), run_sum > 0.0);

        var prob: f32 = 0.0;
        if (t < p.valid_len) {
            prob = exp(sh_scores[tid] - new_max);
        }
        sh_scores[tid] = prob;
        sh_red[tid] = prob;
        workgroupBarrier();

        stride = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = sh_red[tid] + sh_red[tid + stride];
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let tile_sum = sh_red[0];
        run_sum = run_sum * alpha + tile_sum;
        run_max = new_max;
        workgroupBarrier();

        di = tid;
        while (di < p.d) {
            var acc = sh_out[di] * alpha;
            for (var k: u32 = 0u; k < tile_len; k = k + 1u) {
                let tk = t_start + k;
                let phys_blk = page_table[pt_base + (tk / p.block_size)];
                let slot = tk % p.block_size;
                let v_idx = (((phys_blk * p.h_kv + hkv) * p.block_size) + slot) * p.d + di;
                acc = acc + sh_scores[k] * v_pool[v_idx];
            }
            sh_out[di] = acc;
            di = di + 64u;
        }
        workgroupBarrier();
    }

    let inv_sum = 1.0 / max(run_sum, 1e-20);
    di = tid;
    while (di < p.d) {
        out_buf[q_off + di] = sh_out[di] * inv_sum;
        di = di + 64u;
    }
}
"#;

/// DeepSeek-V2 / DeepSeek-V3 Multi-Head Latent Attention (MLA) Fused Absorbed Flash-Decode!
///
/// Attends `q_absorbed: [B, H, d_c]` + `q_rope: [B, H, d_rope]` DIRECTLY against the tiny
/// shared compressed latent cache `c_kv: [B, capacity, d_c]` + `k_rope: [B, capacity, d_rope]`,
/// outputting `o_latent: [B, H, d_c]` WITHOUT EVER DECOMPRESSING K OR V!
pub const FLASH_DECODE_MLA_ABSORBED: &str = r#"
struct Params {
    b: u32,
    h_q: u32,
    d_c: u32,
    d_rope: u32,
    capacity: u32,
    valid_len: u32,
    scale: f32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> q_abs: array<f32>;
@group(0) @binding(1) var<storage, read> q_rope: array<f32>;
@group(0) @binding(2) var<storage, read> c_kv_cache: array<f32>;
@group(0) @binding(3) var<storage, read> k_rope_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_latent: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> sh_q_abs: array<f32, 256>;
var<workgroup> sh_q_rope: array<f32, 128>;
var<workgroup> sh_out: array<f32, 256>;
var<workgroup> sh_scores: array<f32, 64>;
var<workgroup> sh_red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let bh = wid.x;
    let tid = lid.x;
    if (bh >= p.b * p.h_q) { return; }

    let bi = bh / p.h_q;
    let q_abs_off = bh * p.d_c;
    let q_rope_off = bh * p.d_rope;
    let c_base = bi * p.capacity * p.d_c;
    let kr_base = bi * p.capacity * p.d_rope;

    var di = tid;
    while (di < p.d_c) {
        sh_q_abs[di] = q_abs[q_abs_off + di];
        sh_out[di] = 0.0;
        di = di + 64u;
    }
    var ri = tid;
    while (ri < p.d_rope) {
        sh_q_rope[ri] = q_rope[q_rope_off + ri];
        ri = ri + 64u;
    }
    workgroupBarrier();

    var run_max: f32 = -3.4028234e38;
    var run_sum: f32 = 0.0;

    let num_tiles = (p.valid_len + 63u) / 64u;
    for (var tile: u32 = 0u; tile < num_tiles; tile = tile + 1u) {
        let t_start = tile * 64u;
        let t = t_start + tid;
        let tile_len = min(64u, p.valid_len - t_start);

        var score: f32 = -3.4028234e38;
        if (t < p.valid_len) {
            let c_off = c_base + t * p.d_c;
            let kr_off = kr_base + t * p.d_rope;
            var dot: f32 = 0.0;
            for (var k: u32 = 0u; k < p.d_c; k = k + 1u) {
                dot = dot + sh_q_abs[k] * c_kv_cache[c_off + k];
            }
            for (var r: u32 = 0u; r < p.d_rope; r = r + 1u) {
                dot = dot + sh_q_rope[r] * k_rope_cache[kr_off + r];
            }
            score = dot * p.scale;
        }
        sh_scores[tid] = score;
        sh_red[tid] = score;
        workgroupBarrier();

        var stride: u32 = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = max(sh_red[tid], sh_red[tid + stride]);
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let tile_max = sh_red[0];
        workgroupBarrier();
        let new_max = max(run_max, tile_max);
        let alpha = select(0.0, exp(run_max - new_max), run_sum > 0.0);

        var prob: f32 = 0.0;
        if (t < p.valid_len) {
            prob = exp(sh_scores[tid] - new_max);
        }
        sh_scores[tid] = prob;
        sh_red[tid] = prob;
        workgroupBarrier();

        stride = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = sh_red[tid] + sh_red[tid + stride];
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let tile_sum = sh_red[0];
        run_sum = run_sum * alpha + tile_sum;
        run_max = new_max;
        workgroupBarrier();

        di = tid;
        while (di < p.d_c) {
            var acc = sh_out[di] * alpha;
            for (var k: u32 = 0u; k < tile_len; k = k + 1u) {
                acc = acc + sh_scores[k] * c_kv_cache[c_base + (t_start + k) * p.d_c + di];
            }
            sh_out[di] = acc;
            di = di + 64u;
        }
        workgroupBarrier();
    }

    let inv_sum = 1.0 / max(run_sum, 1e-20);
    di = tid;
    while (di < p.d_c) {
        out_latent[q_abs_off + di] = sh_out[di] * inv_sum;
        di = di + 64u;
    }
}
"#;

/// Split-K Parallel Flash-Decoding (Dao-AILab style) for FP32 prealloc KV cache at long contexts!
/// Dispatches `(B * H_q, num_splits, 1)` workgroups to saturate all GPU SMs in parallel.
pub const FLASH_DECODE_ATTN_SPLITK: &str = r#"
struct Params {
    b: u32,
    h_q: u32,
    h_kv: u32,
    d: u32,
    capacity: u32,
    valid_len: u32,
    num_splits: u32,
    scale: f32,
}

@group(0) @binding(0) var<storage, read> q_buf: array<f32>;
@group(0) @binding(1) var<storage, read> k_cache: array<f32>;
@group(0) @binding(2) var<storage, read> v_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> partial_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> partial_lse: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> sh_q: array<f32, 256>;
var<workgroup> sh_out: array<f32, 256>;
var<workgroup> sh_scores: array<f32, 64>;
var<workgroup> sh_red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let bh = wid.x;
    let split = wid.y;
    let tid = lid.x;
    if (bh >= p.b * p.h_q || split >= p.num_splits) { return; }

    let chunk = (p.valid_len + p.num_splits - 1u) / p.num_splits;
    let seg_start = split * chunk;
    let seg_end = min(seg_start + chunk, p.valid_len);
    let slot_idx = bh * p.num_splits + split;

    if (seg_start >= seg_end) {
        if (tid == 0u) {
            partial_lse[slot_idx] = -1.0e30;
        }
        var di = tid;
        while (di < p.d) {
            partial_out[slot_idx * p.d + di] = 0.0;
            di = di + 64u;
        }
        return;
    }

    let bi = bh / p.h_q;
    let hq = bh % p.h_q;
    let hkv = hq / (p.h_q / p.h_kv);
    let q_off = bh * p.d;
    let kv_base = (bi * p.h_kv + hkv) * p.capacity * p.d;

    var di = tid;
    while (di < p.d) {
        sh_q[di] = q_buf[q_off + di];
        sh_out[di] = 0.0;
        di = di + 64u;
    }
    workgroupBarrier();

    var run_max: f32 = -3.4028234e38;
    var run_sum: f32 = 0.0;
    let seg_len = seg_end - seg_start;
    let num_tiles = (seg_len + 63u) / 64u;

    for (var tile: u32 = 0u; tile < num_tiles; tile = tile + 1u) {
        let t_start = seg_start + tile * 64u;
        let t = t_start + tid;
        let tile_len = min(64u, seg_end - t_start);

        var score: f32 = -3.4028234e38;
        if (t < seg_end) {
            let k_off = kv_base + t * p.d;
            var dot: f32 = 0.0;
            for (var k: u32 = 0u; k < p.d; k = k + 1u) {
                dot = dot + sh_q[k] * k_cache[k_off + k];
            }
            score = dot * p.scale;
        }
        sh_scores[tid] = score;
        sh_red[tid] = score;
        workgroupBarrier();

        var stride: u32 = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = max(sh_red[tid], sh_red[tid + stride]);
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let tile_max = sh_red[0];
        workgroupBarrier();
        let new_max = max(run_max, tile_max);
        let alpha = select(0.0, exp(run_max - new_max), run_sum > 0.0);

        var prob: f32 = 0.0;
        if (t < seg_end) {
            prob = exp(sh_scores[tid] - new_max);
        }
        sh_scores[tid] = prob;
        sh_red[tid] = prob;
        workgroupBarrier();

        stride = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = sh_red[tid] + sh_red[tid + stride];
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        run_sum = run_sum * alpha + sh_red[0];
        run_max = new_max;
        workgroupBarrier();

        di = tid;
        while (di < p.d) {
            var acc = sh_out[di] * alpha;
            for (var k: u32 = 0u; k < tile_len; k = k + 1u) {
                acc = acc + sh_scores[k] * v_cache[kv_base + (t_start + k) * p.d + di];
            }
            sh_out[di] = acc;
            di = di + 64u;
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        partial_lse[slot_idx] = run_max + log(max(run_sum, 1e-20));
    }
    let inv_sum = 1.0 / max(run_sum, 1e-20);
    di = tid;
    while (di < p.d) {
        partial_out[slot_idx * p.d + di] = sh_out[di] * inv_sum;
        di = di + 64u;
    }
}
"#;

/// Split-K Parallel DeepSeek MLA Absorbed Flash-Decoding for long contexts!
pub const FLASH_DECODE_MLA_SPLITK: &str = r#"
struct Params {
    b: u32,
    h_q: u32,
    d_c: u32,
    d_rope: u32,
    capacity: u32,
    valid_len: u32,
    num_splits: u32,
    scale: f32,
}

@group(0) @binding(0) var<storage, read> q_abs: array<f32>;
@group(0) @binding(1) var<storage, read> q_rope: array<f32>;
@group(0) @binding(2) var<storage, read> c_kv_cache: array<f32>;
@group(0) @binding(3) var<storage, read> k_rope_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> partial_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> partial_lse: array<f32>;
@group(0) @binding(6) var<uniform> p: Params;

var<workgroup> sh_q_abs: array<f32, 256>;
var<workgroup> sh_q_rope: array<f32, 128>;
var<workgroup> sh_out: array<f32, 256>;
var<workgroup> sh_scores: array<f32, 64>;
var<workgroup> sh_red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let bh = wid.x;
    let split = wid.y;
    let tid = lid.x;
    if (bh >= p.b * p.h_q || split >= p.num_splits) { return; }

    let chunk = (p.valid_len + p.num_splits - 1u) / p.num_splits;
    let seg_start = split * chunk;
    let seg_end = min(seg_start + chunk, p.valid_len);
    let slot_idx = bh * p.num_splits + split;

    if (seg_start >= seg_end) {
        if (tid == 0u) {
            partial_lse[slot_idx] = -1.0e30;
        }
        var di = tid;
        while (di < p.d_c) {
            partial_out[slot_idx * p.d_c + di] = 0.0;
            di = di + 64u;
        }
        return;
    }

    let bi = bh / p.h_q;
    let q_abs_off = bh * p.d_c;
    let q_rope_off = bh * p.d_rope;
    let c_base = bi * p.capacity * p.d_c;
    let kr_base = bi * p.capacity * p.d_rope;

    var di = tid;
    while (di < p.d_c) {
        sh_q_abs[di] = q_abs[q_abs_off + di];
        sh_out[di] = 0.0;
        di = di + 64u;
    }
    var ri = tid;
    while (ri < p.d_rope) {
        sh_q_rope[ri] = q_rope[q_rope_off + ri];
        ri = ri + 64u;
    }
    workgroupBarrier();

    var run_max: f32 = -3.4028234e38;
    var run_sum: f32 = 0.0;
    let seg_len = seg_end - seg_start;
    let num_tiles = (seg_len + 63u) / 64u;

    for (var tile: u32 = 0u; tile < num_tiles; tile = tile + 1u) {
        let t_start = seg_start + tile * 64u;
        let t = t_start + tid;
        let tile_len = min(64u, seg_end - t_start);

        var score: f32 = -3.4028234e38;
        if (t < seg_end) {
            let c_off = c_base + t * p.d_c;
            let kr_off = kr_base + t * p.d_rope;
            var dot: f32 = 0.0;
            for (var k: u32 = 0u; k < p.d_c; k = k + 1u) {
                dot = dot + sh_q_abs[k] * c_kv_cache[c_off + k];
            }
            for (var r: u32 = 0u; r < p.d_rope; r = r + 1u) {
                dot = dot + sh_q_rope[r] * k_rope_cache[kr_off + r];
            }
            score = dot * p.scale;
        }
        sh_scores[tid] = score;
        sh_red[tid] = score;
        workgroupBarrier();

        var stride: u32 = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = max(sh_red[tid], sh_red[tid + stride]);
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let tile_max = sh_red[0];
        workgroupBarrier();
        let new_max = max(run_max, tile_max);
        let alpha = select(0.0, exp(run_max - new_max), run_sum > 0.0);

        var prob: f32 = 0.0;
        if (t < seg_end) {
            prob = exp(sh_scores[tid] - new_max);
        }
        sh_scores[tid] = prob;
        sh_red[tid] = prob;
        workgroupBarrier();

        stride = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = sh_red[tid] + sh_red[tid + stride];
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        run_sum = run_sum * alpha + sh_red[0];
        run_max = new_max;
        workgroupBarrier();

        di = tid;
        while (di < p.d_c) {
            var acc = sh_out[di] * alpha;
            for (var k: u32 = 0u; k < tile_len; k = k + 1u) {
                acc = acc + sh_scores[k] * c_kv_cache[c_base + (t_start + k) * p.d_c + di];
            }
            sh_out[di] = acc;
            di = di + 64u;
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        partial_lse[slot_idx] = run_max + log(max(run_sum, 1e-20));
    }
    let inv_sum = 1.0 / max(run_sum, 1e-20);
    di = tid;
    while (di < p.d_c) {
        partial_out[slot_idx * p.d_c + di] = sh_out[di] * inv_sum;
        di = di + 64u;
    }
}
"#;

/// Log-sum-exp combine pass for Split-K Flash-Decoding (shared by Standard and DeepSeek MLA!).
pub const FLASH_DECODE_COMBINE: &str = r#"
struct Params {
    total_bh: u32,
    num_splits: u32,
    d: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> partial_out: array<f32>;
@group(0) @binding(1) var<storage, read> partial_lse: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let bh = wid.x;
    let tid = lid.x;
    if (bh >= p.total_bh) { return; }

    let lse_base = bh * p.num_splits;
    var g_max: f32 = -1.0e30;
    for (var s: u32 = 0u; s < p.num_splits; s = s + 1u) {
        g_max = max(g_max, partial_lse[lse_base + s]);
    }
    var denom: f32 = 0.0;
    for (var s: u32 = 0u; s < p.num_splits; s = s + 1u) {
        let l = partial_lse[lse_base + s];
        if (l > -1.0e29) {
            denom = denom + exp(l - g_max);
        }
    }
    let inv_denom = 1.0 / max(denom, 1e-20);

    var di = tid;
    while (di < p.d) {
        var acc: f32 = 0.0;
        for (var s: u32 = 0u; s < p.num_splits; s = s + 1u) {
            let l = partial_lse[lse_base + s];
            if (l > -1.0e29) {
                let w = exp(l - g_max) * inv_denom;
                acc = acc + w * partial_out[(lse_base + s) * p.d + di];
            }
        }
        out_buf[bh * p.d + di] = acc;
        di = di + 64u;
    }
}
"#;

/// DeepSeek MLA + INT8 Quantized Latent Cache Fused Absorbed Flash-Decode!
/// Combines MLA latent compression (~8x) with INT8 quantization (~4x) = ~30x VRAM reduction!
pub const FLASH_DECODE_MLA_INT8: &str = r#"
struct Params {
    b: u32,
    h_q: u32,
    d_c: u32,
    d_rope: u32,
    capacity: u32,
    valid_len: u32,
    scale: f32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> q_abs: array<f32>;
@group(0) @binding(1) var<storage, read> q_rope: array<f32>;
@group(0) @binding(2) var<storage, read> c_kv_q: array<u32>;
@group(0) @binding(3) var<storage, read> c_kv_scales: array<f32>;
@group(0) @binding(4) var<storage, read> k_rope_cache: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_latent: array<f32>;
@group(0) @binding(6) var<uniform> p: Params;

var<workgroup> sh_q_abs: array<f32, 256>;
var<workgroup> sh_q_rope: array<f32, 128>;
var<workgroup> sh_out: array<f32, 256>;
var<workgroup> sh_scores: array<f32, 64>;
var<workgroup> sh_red: array<f32, 64>;

fn unpack_i8(word: u32, shift: u32) -> f32 {
    let shifted = bitcast<i32>(word << (24u - shift)) >> 24;
    return f32(shifted);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let bh = wid.x;
    let tid = lid.x;
    if (bh >= p.b * p.h_q) { return; }

    let bi = bh / p.h_q;
    let dc4 = p.d_c / 4u;
    let q_abs_off = bh * p.d_c;
    let q_rope_off = bh * p.d_rope;
    let sc_base = bi * p.capacity;
    let c_base4 = sc_base * dc4;
    let kr_base = bi * p.capacity * p.d_rope;

    var di = tid;
    while (di < p.d_c) {
        sh_q_abs[di] = q_abs[q_abs_off + di];
        sh_out[di] = 0.0;
        di = di + 64u;
    }
    var ri = tid;
    while (ri < p.d_rope) {
        sh_q_rope[ri] = q_rope[q_rope_off + ri];
        ri = ri + 64u;
    }
    workgroupBarrier();

    var run_max: f32 = -3.4028234e38;
    var run_sum: f32 = 0.0;

    let num_tiles = (p.valid_len + 63u) / 64u;
    for (var tile: u32 = 0u; tile < num_tiles; tile = tile + 1u) {
        let t_start = tile * 64u;
        let t = t_start + tid;
        let tile_len = min(64u, p.valid_len - t_start);

        var score: f32 = -3.4028234e38;
        if (t < p.valid_len) {
            let c_off4 = c_base4 + t * dc4;
            let cs = c_kv_scales[sc_base + t];
            var dot_c: f32 = 0.0;
            for (var g: u32 = 0u; g < dc4; g = g + 1u) {
                let w = c_kv_q[c_off4 + g];
                let d0 = g * 4u;
                dot_c = dot_c + sh_q_abs[d0] * unpack_i8(w, 0u);
                dot_c = dot_c + sh_q_abs[d0 + 1u] * unpack_i8(w, 8u);
                dot_c = dot_c + sh_q_abs[d0 + 2u] * unpack_i8(w, 16u);
                dot_c = dot_c + sh_q_abs[d0 + 3u] * unpack_i8(w, 24u);
            }
            let kr_off = kr_base + t * p.d_rope;
            var dot_r: f32 = 0.0;
            for (var r: u32 = 0u; r < p.d_rope; r = r + 1u) {
                dot_r = dot_r + sh_q_rope[r] * k_rope_cache[kr_off + r];
            }
            score = (dot_c * cs + dot_r) * p.scale;
        }
        sh_scores[tid] = score;
        sh_red[tid] = score;
        workgroupBarrier();

        var stride: u32 = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = max(sh_red[tid], sh_red[tid + stride]);
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let tile_max = sh_red[0];
        workgroupBarrier();
        let new_max = max(run_max, tile_max);
        let alpha = select(0.0, exp(run_max - new_max), run_sum > 0.0);

        var prob: f32 = 0.0;
        if (t < p.valid_len) {
            prob = exp(sh_scores[tid] - new_max);
        }
        sh_scores[tid] = prob;
        sh_red[tid] = prob;
        workgroupBarrier();

        stride = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = sh_red[tid] + sh_red[tid + stride];
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let tile_sum = sh_red[0];
        run_sum = run_sum * alpha + tile_sum;
        run_max = new_max;
        workgroupBarrier();

        var gi = tid;
        while (gi < dc4) {
            let d0 = gi * 4u;
            var a0 = sh_out[d0] * alpha;
            var a1 = sh_out[d0 + 1u] * alpha;
            var a2 = sh_out[d0 + 2u] * alpha;
            var a3 = sh_out[d0 + 3u] * alpha;
            for (var k: u32 = 0u; k < tile_len; k = k + 1u) {
                let tk = t_start + k;
                let w_prob = sh_scores[k] * c_kv_scales[sc_base + tk];
                let word = c_kv_q[c_base4 + tk * dc4 + gi];
                a0 = a0 + w_prob * unpack_i8(word, 0u);
                a1 = a1 + w_prob * unpack_i8(word, 8u);
                a2 = a2 + w_prob * unpack_i8(word, 16u);
                a3 = a3 + w_prob * unpack_i8(word, 24u);
            }
            sh_out[d0] = a0;
            sh_out[d0 + 1u] = a1;
            sh_out[d0 + 2u] = a2;
            sh_out[d0 + 3u] = a3;
            gi = gi + 64u;
        }
        workgroupBarrier();
    }

    let inv_sum = 1.0 / max(run_sum, 1e-20);
    di = tid;
    while (di < p.d_c) {
        out_latent[q_abs_off + di] = sh_out[di] * inv_sum;
        di = di + 64u;
    }
}
"#;


/// Fused GPU **Google TurboQuant (WHT + 3-bit Gaussian Lloyd-Max + 1-bit QJL)** + **DuoAttention**
/// KV cache write kernel (zero CPU readback, ~3.5 bits/val packed directly into GPU VRAM!).
///
/// Layout per `(b, h_kv, slot)`:
/// - `k_packed`: `d/8` `u32` words; each 4-bit nibble stores `(lloyd_3b & 7u) | (qjl_sign_bit << 3u)`.
/// - `v_packed`: `ceil(d/10)` `u32` words; packs 10 x 3-bit Lloyd-Max indices per `u32`.
/// - `meta`: 3 `f32`s per slot: `[k_sigma, qjl_res_norm, v_sigma]`.
///
/// Supports per-KV-head DuoAttention routing via `retrieval_mask_bits`:
/// - bit `h_kv == 1`: Retrieval head (full TurboQuant 3b+QJL history up to `capacity`).
/// - bit `h_kv == 0`: Streaming head (O(1) `sink_len + stream_win` ring buffer in TurboQuant!).
pub const KV_TURBOQUANT_WRITE: &str = r#"
struct Params {
    b: u32,
    h_kv: u32,
    t_new: u32,
    d: u32,
    capacity: u32,
    start_pos: u32,
    sink_len: u32,
    stream_win: u32,
    retrieval_mask_bits: u32,
    d8: u32,
    v_words: u32,
    recent_fp_len: u32,
}

@group(0) @binding(0) var<storage, read> src_k: array<f32>;
@group(0) @binding(1) var<storage, read> src_v: array<f32>;
@group(0) @binding(2) var<storage, read_write> k_packed: array<u32>;
@group(0) @binding(3) var<storage, read_write> v_packed: array<u32>;
@group(0) @binding(4) var<storage, read_write> tq_meta: array<f32>;
@group(0) @binding(5) var<storage, read_write> sink_k: array<f32>;
@group(0) @binding(6) var<storage, read_write> sink_v: array<f32>;
@group(0) @binding(7) var<uniform> p: Params;

var<private> LLOYD: array<f32, 8> = array<f32, 8>(
    -2.1519457, -1.3439093, -0.7560053, -0.2450942,
     0.2450942,  0.7560053,  1.3439093,  2.1519457
);

var<private> LLOYD4: array<f32, 16> = array<f32, 16>(
    -2.7326, -2.0690, -1.6180, -1.2562,
    -0.9424, -0.6568, -0.3881, -0.1284,
     0.1284,  0.3881,  0.6568,  0.9424,
     1.2562,  1.6180,  2.0690,  2.7326
);

var<workgroup> sh_a: array<f32, 256>;
var<workgroup> sh_b: array<f32, 256>;
var<workgroup> sh_idx: array<u32, 256>;
var<workgroup> sh_red: array<f32, 64>;

fn rademacher_sign(idx: u32) -> f32 {
    var x = idx * 0x9E3779B9u + 0x7F4A7C15u;
    x = (x ^ (x >> 16u)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13u)) * 0xC2B2AE35u;
    x = x ^ (x >> 16u);
    return select(-1.0, 1.0, (x & 1u) == 0u);
}

fn quant_3bit(z: f32) -> u32 {
    var best_i: u32 = 0u;
    var best_d: f32 = 1e30;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let dist = abs(z - LLOYD[i]);
        if (dist < best_d) {
            best_d = dist;
            best_i = i;
        }
    }
    return best_i;
}

fn quant_4bit(z: f32) -> u32 {
    var best_i: u32 = 0u;
    var best_d: f32 = 1e30;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let dist = abs(z - LLOYD4[i]);
        if (dist < best_d) {
            best_d = dist;
            best_i = i;
        }
    }
    return best_i;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let row = wid.x;
    let tid = lid.x;
    let total_rows = p.b * p.h_kv * p.t_new;
    if (row >= total_rows) { return; }

    let ti = row % p.t_new;
    let tmp = row / p.t_new;
    let hi = tmp % p.h_kv;
    let bi = tmp / p.h_kv;
    let logical_pos = p.start_pos + ti;
    let end_pos = p.start_pos + p.t_new;

    let is_retrieval = ((p.retrieval_mask_bits >> (hi & 31u)) & 1u) != 0u;
    var slot: u32 = logical_pos;
    if (!is_retrieval) {
        let stream_cap = p.sink_len + p.stream_win;
        if (logical_pos >= p.sink_len && logical_pos + p.stream_win < end_pos) {
            return;
        }
        if (logical_pos >= stream_cap) {
            slot = p.sink_len + ((logical_pos - p.sink_len) % max(p.stream_win, 1u));
        }
    }
    if (slot >= p.capacity) { return; }

    let src_off = row * p.d;
    let half_d = p.d / 2u;
    let inv_sqrt_d = inverseSqrt(f32(p.d));

    // 1. Load K into sh_a and run exact collaborative Sylvester WHT
    var j = tid;
    while (j < p.d) {
        sh_a[j] = src_k[src_off + j];
        j = j + 64u;
    }
    workgroupBarrier();

    var h: u32 = 1u;
    while (h < p.d) {
        var pair = tid;
        while (pair < half_d) {
            let blk = pair / h;
            let off = pair % h;
            let i0 = blk * (h * 2u) + off;
            let i1 = i0 + h;
            let x = sh_a[i0];
            let y = sh_a[i1];
            sh_a[i0] = x + y;
            sh_a[i1] = x - y;
            pair = pair + 64u;
        }
        workgroupBarrier();
        h = h * 2u;
    }

    var local_sq: f32 = 0.0;
    let exact_cap = max(p.sink_len + p.recent_fp_len, 1u);
    let exact_head_base = (bi * p.h_kv + hi) * exact_cap;
    let is_exact_sink = slot < p.sink_len;
    let is_exact_recent = (!is_exact_sink) && (p.recent_fp_len > 0u) && (
        (is_retrieval && (logical_pos + p.recent_fp_len >= end_pos)) ||
        (!is_retrieval && (p.stream_win <= p.recent_fp_len))
    );
    var exact_slot: u32 = 0u;
    if (is_exact_sink) {
        exact_slot = slot;
    } else if (is_exact_recent) {
        if (is_retrieval) {
            exact_slot = p.sink_len + ((logical_pos - p.sink_len) % max(p.recent_fp_len, 1u));
        } else {
            exact_slot = slot;
        }
    }
    let exact_off = (exact_head_base + exact_slot) * p.d;
    j = tid;
    while (j < p.d) {
        let v = sh_a[j] * inv_sqrt_d;
        sh_a[j] = v;
        if (is_exact_sink || is_exact_recent) {
            sink_k[exact_off + j] = v;
        }
        local_sq = local_sq + v * v;
        j = j + 64u;
    }
    sh_red[tid] = local_sq;
    workgroupBarrier();
    var stride: u32 = 32u;
    while (stride > 0u) {
        if (tid < stride) { sh_red[tid] = sh_red[tid] + sh_red[tid + stride]; }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let k_sigma = max(sqrt(sh_red[0] / f32(p.d)), 1e-7);
    workgroupBarrier();

    // 2. 3-bit Lloyd-Max quantize rotated K & compute residual for 1-bit QJL
    var res_sq: f32 = 0.0;
    j = tid;
    while (j < p.d) {
        let qi = quant_3bit(sh_a[j] / k_sigma);
        sh_idx[j] = qi;
        let r = sh_a[j] - LLOYD[qi] * k_sigma;
        res_sq = res_sq + r * r;
        sh_b[j] = r * rademacher_sign(j);
        j = j + 64u;
    }
    sh_red[tid] = res_sq;
    workgroupBarrier();
    stride = 32u;
    while (stride > 0u) {
        if (tid < stride) { sh_red[tid] = sh_red[tid] + sh_red[tid + stride]; }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let qjl_res_norm = sqrt(sh_red[0]);
    workgroupBarrier();

    // 3. WHT of Rademacher-signed residual -> 1-bit QJL sign sketch
    h = 1u;
    while (h < p.d) {
        var pair = tid;
        while (pair < half_d) {
            let blk = pair / h;
            let off = pair % h;
            let i0 = blk * (h * 2u) + off;
            let i1 = i0 + h;
            let x = sh_b[i0];
            let y = sh_b[i1];
            sh_b[i0] = x + y;
            sh_b[i1] = x - y;
            pair = pair + 64u;
        }
        workgroupBarrier();
        h = h * 2u;
    }

    let slot_idx = (bi * p.h_kv + hi) * p.capacity + slot;
    let k_dst = slot_idx * p.d8;
    var g = tid;
    while (g < p.d8) {
        var word: u32 = 0u;
        for (var r: u32 = 0u; r < 8u; r = r + 1u) {
            let dim = g * 8u + r;
            let sgn_bit = select(0u, 8u, sh_b[dim] >= 0.0);
            let nib = (sh_idx[dim] & 7u) | sgn_bit;
            word = word | (nib << (r * 4u));
        }
        k_packed[k_dst + g] = word;
        g = g + 64u;
    }
    workgroupBarrier();

    // 4. Load V into sh_a, run exact WHT, quantize to 3-bit Lloyd-Max, pack 10 x 3-bit per u32
    j = tid;
    while (j < p.d) {
        sh_a[j] = src_v[src_off + j];
        j = j + 64u;
    }
    workgroupBarrier();

    h = 1u;
    while (h < p.d) {
        var pair = tid;
        while (pair < half_d) {
            let blk = pair / h;
            let off = pair % h;
            let i0 = blk * (h * 2u) + off;
            let i1 = i0 + h;
            let x = sh_a[i0];
            let y = sh_a[i1];
            sh_a[i0] = x + y;
            sh_a[i1] = x - y;
            pair = pair + 64u;
        }
        workgroupBarrier();
        h = h * 2u;
    }

    var v_sq: f32 = 0.0;
    j = tid;
    while (j < p.d) {
        let v = sh_a[j] * inv_sqrt_d;
        sh_a[j] = v;
        if (is_exact_sink || is_exact_recent) {
            sink_v[exact_off + j] = v;
        }
        v_sq = v_sq + v * v;
        j = j + 64u;
    }
    sh_red[tid] = v_sq;
    workgroupBarrier();
    stride = 32u;
    while (stride > 0u) {
        if (tid < stride) { sh_red[tid] = sh_red[tid] + sh_red[tid + stride]; }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let v_sigma = max(sqrt(sh_red[0] / f32(p.d)), 1e-7);
    workgroupBarrier();

    j = tid;
    while (j < p.d) {
        sh_idx[j] = quant_4bit(sh_a[j] / v_sigma);
        j = j + 64u;
    }
    workgroupBarrier();

    let v_dst = slot_idx * p.v_words;
    g = tid;
    while (g < p.v_words) {
        var word: u32 = 0u;
        for (var r: u32 = 0u; r < 8u; r = r + 1u) {
            let dim = g * 8u + r;
            if (dim < p.d) {
                word = word | ((sh_idx[dim] & 15u) << (r * 4u));
            }
        }
        v_packed[v_dst + g] = word;
        g = g + 64u;
    }

    if (tid == 0u) {
        let m_off = slot_idx * 3u;
        tq_meta[m_off] = k_sigma;
        tq_meta[m_off + 1u] = qjl_res_norm;
        tq_meta[m_off + 2u] = v_sigma;
    }
}
"#;

/// Fused GPU **Flash-Decode Attention over Packed TurboQuant (3-bit Lloyd-Max + 1-bit QJL)** + **DuoAttention**!
/// Zero CPU readback: rotates Q once in shared memory (`sh_q_rot`, `sh_q_qjl`), computes unbiased
/// 3-bit + 1-bit QJL dot products on-the-fly in registers, accumulates rotated V in shared memory,
/// and applies inverse WHT ONCE at the end!
pub const FLASH_DECODE_ATTN_TURBOQUANT: &str = r#"
struct Params {
    b: u32,
    h_q: u32,
    h_kv: u32,
    d: u32,
    capacity: u32,
    seq_len: u32,
    sink_len: u32,
    stream_win: u32,
    retrieval_mask_bits: u32,
    d8: u32,
    v_words: u32,
    recent_fp_len: u32,
    scale: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read> q_buf: array<f32>;
@group(0) @binding(1) var<storage, read> k_packed: array<u32>;
@group(0) @binding(2) var<storage, read> v_packed: array<u32>;
@group(0) @binding(3) var<storage, read> tq_meta: array<f32>;
@group(0) @binding(4) var<storage, read> sink_k: array<f32>;
@group(0) @binding(5) var<storage, read> sink_v: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(7) var<uniform> p: Params;

var<private> LLOYD: array<f32, 8> = array<f32, 8>(
    -2.1519457, -1.3439093, -0.7560053, -0.2450942,
     0.2450942,  0.7560053,  1.3439093,  2.1519457
);

var<private> LLOYD4: array<f32, 16> = array<f32, 16>(
    -2.7326, -2.0690, -1.6180, -1.2562,
    -0.9424, -0.6568, -0.3881, -0.1284,
     0.1284,  0.3881,  0.6568,  0.9424,
     1.2562,  1.6180,  2.0690,  2.7326
);

var<workgroup> sh_q_rot: array<f32, 256>;
var<workgroup> sh_q_qjl: array<f32, 256>;
var<workgroup> sh_out: array<f32, 256>;
var<workgroup> sh_scores: array<f32, 64>;
var<workgroup> sh_red: array<f32, 64>;

fn rademacher_sign(idx: u32) -> f32 {
    var x = idx * 0x9E3779B9u + 0x7F4A7C15u;
    x = (x ^ (x >> 16u)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13u)) * 0xC2B2AE35u;
    x = x ^ (x >> 16u);
    return select(-1.0, 1.0, (x & 1u) == 0u);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let bh = wid.x;
    let tid = lid.x;
    if (bh >= p.b * p.h_q) { return; }

    let bi = bh / p.h_q;
    let hq = bh % p.h_q;
    let n_rep = p.h_q / p.h_kv;
    let hkv = hq / n_rep;

    let is_retrieval = ((p.retrieval_mask_bits >> (hkv & 31u)) & 1u) != 0u;
    let stream_cap = p.sink_len + p.stream_win;
    let valid_len = select(min(p.seq_len, stream_cap), p.seq_len, is_retrieval);

    let q_off = bh * p.d;
    let slot_base = (bi * p.h_kv + hkv) * p.capacity;
    let half_d = p.d / 2u;
    let inv_sqrt_d = inverseSqrt(f32(p.d));
    let qjl_factor = 1.2533141373155 / f32(p.d);

    // 1. Load Q into sh_q_rot and zero sh_out
    var di = tid;
    while (di < p.d) {
        sh_q_rot[di] = q_buf[q_off + di];
        sh_out[di] = 0.0;
        di = di + 64u;
    }
    workgroupBarrier();

    // 2. WHT(q) -> sh_q_rot
    var h: u32 = 1u;
    while (h < p.d) {
        var pair = tid;
        while (pair < half_d) {
            let blk = pair / h;
            let off = pair % h;
            let i0 = blk * (h * 2u) + off;
            let i1 = i0 + h;
            let x = sh_q_rot[i0];
            let y = sh_q_rot[i1];
            sh_q_rot[i0] = x + y;
            sh_q_rot[i1] = x - y;
            pair = pair + 64u;
        }
        workgroupBarrier();
        h = h * 2u;
    }
    di = tid;
    while (di < p.d) {
        let v = sh_q_rot[di] * inv_sqrt_d;
        sh_q_rot[di] = v;
        sh_q_qjl[di] = v * rademacher_sign(di);
        di = di + 64u;
    }
    workgroupBarrier();

    // 3. WHT(D_rand * q_rot) -> sh_q_qjl
    h = 1u;
    while (h < p.d) {
        var pair = tid;
        while (pair < half_d) {
            let blk = pair / h;
            let off = pair % h;
            let i0 = blk * (h * 2u) + off;
            let i1 = i0 + h;
            let x = sh_q_qjl[i0];
            let y = sh_q_qjl[i1];
            sh_q_qjl[i0] = x + y;
            sh_q_qjl[i1] = x - y;
            pair = pair + 64u;
        }
        workgroupBarrier();
        h = h * 2u;
    }
    di = tid;
    while (di < p.d) {
        sh_q_qjl[di] = sh_q_qjl[di] * inv_sqrt_d;
        di = di + 64u;
    }
    workgroupBarrier();

    var run_max: f32 = -3.4028234e38;
    var run_sum: f32 = 0.0;

    let num_tiles = (valid_len + 63u) / 64u;
    for (var tile: u32 = 0u; tile < num_tiles; tile = tile + 1u) {
        let t_start = tile * 64u;
        let t = t_start + tid;
        let tile_len = min(64u, valid_len - t_start);

        var score: f32 = -3.4028234e38;
        let exact_cap = max(p.sink_len + p.recent_fp_len, 1u);
        let exact_base = (bi * p.h_kv + hkv) * exact_cap;
        if (t < valid_len) {
            let t_sink = t < p.sink_len;
            let t_recent = (!t_sink) && (p.recent_fp_len > 0u) && (
                (is_retrieval && (t + p.recent_fp_len >= p.seq_len)) ||
                (!is_retrieval && (p.stream_win <= p.recent_fp_len))
            );
            if (t_sink || t_recent) {
                var e_slot: u32 = t;
                if (t_recent && is_retrieval) {
                    e_slot = p.sink_len + ((t - p.sink_len) % max(p.recent_fp_len, 1u));
                }
                let s_off = (exact_base + e_slot) * p.d;
                var dot_exact: f32 = 0.0;
                for (var dim: u32 = 0u; dim < p.d; dim = dim + 1u) {
                    dot_exact = dot_exact + sh_q_rot[dim] * sink_k[s_off + dim];
                }
                score = dot_exact * p.scale;
            } else {
                let slot_idx = slot_base + t;
                let m_off = slot_idx * 3u;
                let k_sigma = tq_meta[m_off];
                let qjl_res_norm = tq_meta[m_off + 1u];
                let k_off = slot_idx * p.d8;

                var dot_hat: f32 = 0.0;
                var dot_qjl: f32 = 0.0;
                for (var g: u32 = 0u; g < p.d8; g = g + 1u) {
                    let word = k_packed[k_off + g];
                    let base_d = g * 8u;
                    for (var r: u32 = 0u; r < 8u; r = r + 1u) {
                        let nib = (word >> (r * 4u)) & 0xFu;
                        let idx3 = nib & 7u;
                        let sgn = select(-1.0, 1.0, (nib & 8u) != 0u);
                        let dim = base_d + r;
                        dot_hat = dot_hat + sh_q_rot[dim] * LLOYD[idx3];
                        dot_qjl = dot_qjl + sh_q_qjl[dim] * sgn;
                    }
                }
                score = (dot_hat * k_sigma + qjl_factor * qjl_res_norm * dot_qjl) * p.scale;
            }
        }
        sh_scores[tid] = score;
        sh_red[tid] = score;
        workgroupBarrier();

        var stride: u32 = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = max(sh_red[tid], sh_red[tid + stride]);
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let tile_max = sh_red[0];
        workgroupBarrier();
        let new_max = max(run_max, tile_max);
        let alpha = select(0.0, exp(run_max - new_max), run_sum > 0.0);

        var prob: f32 = 0.0;
        if (t < valid_len) {
            prob = exp(sh_scores[tid] - new_max);
        }
        sh_scores[tid] = prob;
        sh_red[tid] = prob;
        workgroupBarrier();

        stride = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = sh_red[tid] + sh_red[tid + stride];
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let tile_sum = sh_red[0];
        run_sum = run_sum * alpha + tile_sum;
        run_max = new_max;
        workgroupBarrier();

        // Accumulate rotated V directly in WHT space (4-bit Gaussian Lloyd-Max, zero-division bitshift unpack!)
        di = tid;
        while (di < p.d) {
            var acc = sh_out[di] * alpha;
            let w_idx = di >> 3u;
            let bit_sh = (di & 7u) << 2u;
            for (var k: u32 = 0u; k < tile_len; k = k + 1u) {
                let tk = t_start + k;
                let tk_sink = tk < p.sink_len;
                let tk_recent = (!tk_sink) && (p.recent_fp_len > 0u) && (
                    (is_retrieval && (tk + p.recent_fp_len >= p.seq_len)) ||
                    (!is_retrieval && (p.stream_win <= p.recent_fp_len))
                );
                if (tk_sink || tk_recent) {
                    var e_slot: u32 = tk;
                    if (tk_recent && is_retrieval) {
                        e_slot = p.sink_len + ((tk - p.sink_len) % max(p.recent_fp_len, 1u));
                    }
                    acc = acc + sh_scores[k] * sink_v[(exact_base + e_slot) * p.d + di];
                } else {
                    let slot_idx = slot_base + tk;
                    let v_sigma = tq_meta[slot_idx * 3u + 2u];
                    let word = v_packed[slot_idx * p.v_words + w_idx];
                    let idx4 = (word >> bit_sh) & 15u;
                    acc = acc + sh_scores[k] * v_sigma * LLOYD4[idx4];
                }
            }
            sh_out[di] = acc;
            di = di + 64u;
        }
        workgroupBarrier();
    }

    let inv_sum = 1.0 / max(run_sum, 1e-20);
    di = tid;
    while (di < p.d) {
        sh_out[di] = sh_out[di] * inv_sum;
        di = di + 64u;
    }
    workgroupBarrier();

    // 4. Inverse WHT ONCE on accumulated output -> exact unrotated attention output!
    h = 1u;
    while (h < p.d) {
        var pair = tid;
        while (pair < half_d) {
            let blk = pair / h;
            let off = pair % h;
            let i0 = blk * (h * 2u) + off;
            let i1 = i0 + h;
            let x = sh_out[i0];
            let y = sh_out[i1];
            sh_out[i0] = x + y;
            sh_out[i1] = x - y;
            pair = pair + 64u;
        }
        workgroupBarrier();
        h = h * 2u;
    }
    di = tid;
    while (di < p.d) {
        out_buf[q_off + di] = sh_out[di] * inv_sqrt_d;
        di = di + 64u;
    }
}
"#;

/// Zero-readback GPU single-token append into BasinKV's exact FP32 slab (`[H_kv, 2, exact_cap, D]`).
/// Writes both K and V for all `h_kv` heads at `dst_slot` in a single tiny compute dispatch!
pub const KV_BASIN_APPEND_EXACT: &str = r#"
struct Params {
    h_kv: u32,
    d: u32,
    exact_cap: u32,
    dst_slot: u32,
}

@group(0) @binding(0) var<storage, read> src_k: array<f32>;
@group(0) @binding(1) var<storage, read> src_v: array<f32>;
@group(0) @binding(2) var<storage, read_write> exact_kv: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = p.h_kv * p.d;
    if (idx >= total || p.dst_slot >= p.exact_cap) { return; }
    let h = idx / p.d;
    let di = idx % p.d;
    let k_dst = ((h * 2u) * p.exact_cap + p.dst_slot) * p.d + di;
    let v_dst = ((h * 2u + 1u) * p.exact_cap + p.dst_slot) * p.d + di;
    exact_kv[k_dst] = src_k[idx];
    exact_kv[v_dst] = src_v[idx];
}
"#;

/// Fused GPU **BasinKV / OasisKV Flash-Decode Attention** over:
/// 1. Exact FP32 sinks + recent window (`exact_kv`: `[H_kv, 2, exact_cap, D]`), and
/// 2. Bounded `O(1)` GPU hot-page slab of **WHT-INT4 packed cold pages** (`hot_kv_q4`:
///    `[H_kv, 2, hot_cap, d8]` where each `u32` packs 8 signed 4-bit nibbles `[-7, +7]` biased +8,
///    plus `hot_kv_sc`: `[H_kv, 2, hot_cap]` per-token scales).
///
/// Uses only 5 storage buffers (well within WebGPU/Metal/Vulkan 8-buffer limit), performs
/// collaborative WHT(q) once in shared memory, executes exact online Flash-Softmax across both
/// exact and WHT-INT4 tiers, and applies ONE inverse WHT on accumulated rotated values!
pub const FLASH_DECODE_ATTN_BASIN_WHT4: &str = r#"
struct Params {
    b: u32,
    h_q: u32,
    h_kv: u32,
    d: u32,
    d8: u32,
    exact_cap: u32,
    n_exact: u32,
    hot_cap: u32,
    n_hot: u32,
    scale: f32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> q_buf: array<f32>;
@group(0) @binding(1) var<storage, read> exact_kv: array<f32>;
@group(0) @binding(2) var<storage, read> hot_kv_q4: array<u32>;
@group(0) @binding(3) var<storage, read> hot_kv_sc: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> sh_q: array<f32, 256>;
var<workgroup> sh_q_rot: array<f32, 256>;
var<workgroup> sh_out_raw: array<f32, 256>;
var<workgroup> sh_out_rot: array<f32, 256>;
var<workgroup> sh_scores: array<f32, 64>;
var<workgroup> sh_red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let bh = wid.x;
    let tid = lid.x;
    if (bh >= p.b * p.h_q) { return; }

    let bi = bh / p.h_q;
    let hq = bh % p.h_q;
    let n_rep = p.h_q / p.h_kv;
    let hkv = hq / n_rep;

    let q_off = bh * p.d;
    let half_d = p.d / 2u;
    let inv_sqrt_d = inverseSqrt(f32(p.d));

    // 1. Load Q into sh_q & sh_q_rot, zero output accumulators
    var di = tid;
    while (di < p.d) {
        let qv = q_buf[q_off + di];
        sh_q[di] = qv;
        sh_q_rot[di] = qv;
        sh_out_raw[di] = 0.0;
        sh_out_rot[di] = 0.0;
        di = di + 64u;
    }
    workgroupBarrier();

    // 2. Collaborative WHT(q) -> sh_q_rot (only needed when n_hot > 0, cheap regardless)
    if (p.n_hot > 0u) {
        var h: u32 = 1u;
        while (h < p.d) {
            var pair = tid;
            while (pair < half_d) {
                let blk = pair / h;
                let off = pair % h;
                let i0 = blk * (h * 2u) + off;
                let i1 = i0 + h;
                let x = sh_q_rot[i0];
                let y = sh_q_rot[i1];
                sh_q_rot[i0] = x + y;
                sh_q_rot[i1] = x - y;
                pair = pair + 64u;
            }
            workgroupBarrier();
            h = h * 2u;
        }
        di = tid;
        while (di < p.d) {
            sh_q_rot[di] = sh_q_rot[di] * inv_sqrt_d;
            di = di + 64u;
        }
        workgroupBarrier();
    }

    var run_max: f32 = -3.4028234e38;
    var run_sum: f32 = 0.0;

    // 3. Pass 1: Exact FP32 Sinks + Recent Window
    let exact_k_base = ((bi * p.h_kv + hkv) * 2u) * p.exact_cap * p.d;
    let exact_v_base = (((bi * p.h_kv + hkv) * 2u) + 1u) * p.exact_cap * p.d;
    let exact_tiles = (p.n_exact + 63u) / 64u;
    for (var tile: u32 = 0u; tile < exact_tiles; tile = tile + 1u) {
        let t_start = tile * 64u;
        let t = t_start + tid;
        let tile_len = min(64u, p.n_exact - t_start);

        var score: f32 = -3.4028234e38;
        if (t < p.n_exact) {
            let k_off = exact_k_base + t * p.d;
            var dot: f32 = 0.0;
            for (var dim: u32 = 0u; dim < p.d; dim = dim + 1u) {
                dot = dot + sh_q[dim] * exact_kv[k_off + dim];
            }
            score = dot * p.scale;
        }
        sh_scores[tid] = score;
        sh_red[tid] = score;
        workgroupBarrier();

        var stride: u32 = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = max(sh_red[tid], sh_red[tid + stride]);
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let tile_max = sh_red[0];
        workgroupBarrier();
        let new_max = max(run_max, tile_max);
        let alpha = select(0.0, exp(run_max - new_max), run_sum > 0.0);

        var prob: f32 = 0.0;
        if (t < p.n_exact) {
            prob = exp(sh_scores[tid] - new_max);
        }
        sh_scores[tid] = prob;
        sh_red[tid] = prob;
        workgroupBarrier();

        stride = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = sh_red[tid] + sh_red[tid + stride];
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        run_sum = run_sum * alpha + sh_red[0];
        run_max = new_max;
        workgroupBarrier();

        di = tid;
        while (di < p.d) {
            var acc = sh_out_raw[di] * alpha;
            for (var k: u32 = 0u; k < tile_len; k = k + 1u) {
                acc = acc + sh_scores[k] * exact_kv[exact_v_base + (t_start + k) * p.d + di];
            }
            sh_out_raw[di] = acc;
            di = di + 64u;
        }
        workgroupBarrier();
    }

    // 4. Pass 2: Bounded O(1) GPU Hot-Page Slab (WHT-INT4 packed cold blocks selected by Quest!)
    let hot_k_base = ((bi * p.h_kv + hkv) * 2u) * p.hot_cap;
    let hot_v_base = (((bi * p.h_kv + hkv) * 2u) + 1u) * p.hot_cap;
    let hot_tiles = (p.n_hot + 63u) / 64u;
    for (var tile: u32 = 0u; tile < hot_tiles; tile = tile + 1u) {
        let t_start = tile * 64u;
        let t = t_start + tid;
        let tile_len = min(64u, p.n_hot - t_start);

        var score: f32 = -3.4028234e38;
        if (t < p.n_hot) {
            let slot_k = hot_k_base + t;
            let k_sc = hot_kv_sc[slot_k];
            let k_off = slot_k * p.d8;
            var dot: f32 = 0.0;
            for (var g: u32 = 0u; g < p.d8; g = g + 1u) {
                let word = hot_kv_q4[k_off + g];
                let base_d = g * 8u;
                for (var r: u32 = 0u; r < 8u; r = r + 1u) {
                    let qv = f32((word >> (r * 4u)) & 0xFu) - 8.0;
                    dot = dot + sh_q_rot[base_d + r] * qv;
                }
            }
            score = (dot * k_sc) * p.scale;
        }
        sh_scores[tid] = score;
        sh_red[tid] = score;
        workgroupBarrier();

        var stride: u32 = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = max(sh_red[tid], sh_red[tid + stride]);
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let tile_max = sh_red[0];
        workgroupBarrier();
        let new_max = max(run_max, tile_max);
        let alpha = select(0.0, exp(run_max - new_max), run_sum > 0.0);

        var prob: f32 = 0.0;
        if (t < p.n_hot) {
            prob = exp(sh_scores[tid] - new_max);
        }
        sh_scores[tid] = prob;
        sh_red[tid] = prob;
        workgroupBarrier();

        stride = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = sh_red[tid] + sh_red[tid + stride];
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        run_sum = run_sum * alpha + sh_red[0];
        run_max = new_max;
        workgroupBarrier();

        di = tid;
        while (di < p.d) {
            sh_out_raw[di] = sh_out_raw[di] * alpha;
            var acc_rot = sh_out_rot[di] * alpha;
            let w_idx = di >> 3u;
            let bit_sh = (di & 7u) << 2u;
            for (var k: u32 = 0u; k < tile_len; k = k + 1u) {
                let slot_v = hot_v_base + t_start + k;
                let v_sc = hot_kv_sc[slot_v];
                let word = hot_kv_q4[slot_v * p.d8 + w_idx];
                let vv = f32((word >> bit_sh) & 0xFu) - 8.0;
                acc_rot = acc_rot + (sh_scores[k] * v_sc) * vv;
            }
            sh_out_rot[di] = acc_rot;
            di = di + 64u;
        }
        workgroupBarrier();
    }

    // 5. Normalize and apply ONE inverse WHT to sh_out_rot, then combine with sh_out_raw!
    let inv_sum = 1.0 / max(run_sum, 1e-20);
    di = tid;
    while (di < p.d) {
        sh_out_raw[di] = sh_out_raw[di] * inv_sum;
        sh_out_rot[di] = sh_out_rot[di] * inv_sum;
        di = di + 64u;
    }
    workgroupBarrier();

    if (p.n_hot > 0u) {
        var h: u32 = 1u;
        while (h < p.d) {
            var pair = tid;
            while (pair < half_d) {
                let blk = pair / h;
                let off = pair % h;
                let i0 = blk * (h * 2u) + off;
                let i1 = i0 + h;
                let x = sh_out_rot[i0];
                let y = sh_out_rot[i1];
                sh_out_rot[i0] = x + y;
                sh_out_rot[i1] = x - y;
                pair = pair + 64u;
            }
            workgroupBarrier();
            h = h * 2u;
        }
        di = tid;
        while (di < p.d) {
            out_buf[q_off + di] = sh_out_raw[di] + sh_out_rot[di] * inv_sqrt_d;
            di = di + 64u;
        }
    } else {
        di = tid;
        while (di < p.d) {
            out_buf[q_off + di] = sh_out_raw[di];
            di = di + 64u;
        }
    }
}
"#;


/// KIVI-Q4-GPU Step 1: Copy `n_copy` tokens starting at `src_tok_off` from `src_k`/`src_v`
/// (`[B, H_kv, t_src, D]`) into `exact_kv` (`[B, H_kv, 2, exact_cap, D]`) at `dst_slot_off`.
pub const KV_KIVI_WRITE_RESIDUAL: &str = r#"
struct Params {
    b: u32,
    h_kv: u32,
    t_src: u32,
    d: u32,
    exact_cap: u32,
    src_tok_off: u32,
    dst_slot_off: u32,
    n_copy: u32,
}

@group(0) @binding(0) var<storage, read> src_k: array<f32>;
@group(0) @binding(1) var<storage, read> src_v: array<f32>;
@group(0) @binding(2) var<storage, read_write> exact_kv: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = p.b * p.h_kv * p.n_copy * p.d;
    if (idx >= total) { return; }
    let di = idx % p.d;
    let tmp0 = idx / p.d;
    let ti = tmp0 % p.n_copy;
    let bh = tmp0 / p.n_copy;
    let dst_slot = p.dst_slot_off + ti;
    if (dst_slot >= p.exact_cap) { return; }
    let src_off = (bh * p.t_src + (p.src_tok_off + ti)) * p.d + di;
    let k_dst = ((bh * 2u) * p.exact_cap + dst_slot) * p.d + di;
    let v_dst = ((bh * 2u + 1u) * p.exact_cap + dst_slot) * p.d + di;
    exact_kv[k_dst] = src_k[src_off];
    exact_kv[v_dst] = src_v[src_off];
}
"#;

/// KIVI-Q4-GPU Step 2a: Quantize `n_groups` complete `group_size`-token groups directly from
/// `src_k`/`src_v` (`[B, H_kv, t_src, D]`, starting at `src_tok_off`) into:
/// - K per-channel 4-bit unsigned `[0..15]` (`k_packed`, `k_grp_meta` `[B, H_kv, max_groups, 2, D]`)
/// - V per-token 4-bit unsigned `[0..15]` (`v_packed`, `v_tok_meta` `[B, H_kv, capacity, 2]`)
/// One workgroup (64 threads) per `(b, h_kv, group)`. Zero CPU readback!
pub const KV_KIVI_QUANTIZE_SRC: &str = r#"
struct Params {
    b: u32,
    h_kv: u32,
    t_src: u32,
    d: u32,
    d8: u32,
    capacity: u32,
    max_groups: u32,
    group_size: u32,
    src_tok_off: u32,
    dst_grp_off: u32,
    n_groups: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> src_k: array<f32>;
@group(0) @binding(1) var<storage, read> src_v: array<f32>;
@group(0) @binding(2) var<storage, read_write> k_packed: array<u32>;
@group(0) @binding(3) var<storage, read_write> v_packed: array<u32>;
@group(0) @binding(4) var<storage, read_write> k_grp_meta: array<f32>;
@group(0) @binding(5) var<storage, read_write> v_tok_meta: array<f32>;
@group(0) @binding(6) var<uniform> p: Params;

var<workgroup> sh_k_min: array<f32, 256>;
var<workgroup> sh_k_inv: array<f32, 256>;
var<workgroup> sh_q4: array<u32, 256>;
var<workgroup> sh_v_buf: array<f32, 256>;
var<workgroup> sh_red_min: array<f32, 64>;
var<workgroup> sh_red_max: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let total_wg = p.b * p.h_kv * p.n_groups;
    let wg = wid.x;
    if (wg >= total_wg) { return; }

    let gi = wg % p.n_groups;
    let bh = wg / p.n_groups;
    let dst_g = p.dst_grp_off + gi;
    if (dst_g >= p.max_groups) { return; }

    let src_t0 = p.src_tok_off + gi * p.group_size;
    let dst_t0 = dst_g * p.group_size;

    // 1. K per-channel min/max across `group_size` tokens (each thread handles channel(s) di)
    var di = tid;
    while (di < p.d) {
        var mn: f32 = 3.4028234e38;
        var mx: f32 = -3.4028234e38;
        for (var t: u32 = 0u; t < p.group_size; t = t + 1u) {
            let val = src_k[(bh * p.t_src + src_t0 + t) * p.d + di];
            mn = min(mn, val);
            mx = max(mx, val);
        }
        let sc = max((mx - mn) / 15.0, 1e-7);
        sh_k_min[di] = mn;
        sh_k_inv[di] = 1.0 / sc;
        let m_base = ((bh * p.max_groups + dst_g) * 2u) * p.d + di;
        k_grp_meta[m_base] = mn;
        k_grp_meta[m_base + p.d] = sc;
        di = di + 64u;
    }
    workgroupBarrier();

    // 2. Pack K per-channel 4-bit AND V per-token 4-bit for each token t in this group
    for (var t: u32 = 0u; t < p.group_size; t = t + 1u) {
        let src_off = (bh * p.t_src + src_t0 + t) * p.d;
        let dst_tok = dst_t0 + t;
        let dst_slot = bh * p.capacity + dst_tok;

        // Quantize K[t, :] using per-channel (sh_k_min, sh_k_inv)
        di = tid;
        while (di < p.d) {
            let q = clamp(round((src_k[src_off + di] - sh_k_min[di]) * sh_k_inv[di]), 0.0, 15.0);
            sh_q4[di] = u32(q);
            di = di + 64u;
        }
        workgroupBarrier();

        var g = tid;
        while (g < p.d8) {
            var word: u32 = 0u;
            for (var r: u32 = 0u; r < 8u; r = r + 1u) {
                word = word | ((sh_q4[g * 8u + r] & 15u) << (r * 4u));
            }
            k_packed[dst_slot * p.d8 + g] = word;
            g = g + 64u;
        }
        workgroupBarrier();

        // Load V[t, :] and collaboratively find per-token min/max
        var lmin: f32 = 3.4028234e38;
        var lmax: f32 = -3.4028234e38;
        di = tid;
        while (di < p.d) {
            let vv = src_v[src_off + di];
            sh_v_buf[di] = vv;
            lmin = min(lmin, vv);
            lmax = max(lmax, vv);
            di = di + 64u;
        }
        sh_red_min[tid] = lmin;
        sh_red_max[tid] = lmax;
        workgroupBarrier();

        var stride: u32 = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red_min[tid] = min(sh_red_min[tid], sh_red_min[tid + stride]);
                sh_red_max[tid] = max(sh_red_max[tid], sh_red_max[tid + stride]);
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let vmin = sh_red_min[0];
        let vsc = max((sh_red_max[0] - vmin) / 15.0, 1e-7);
        let vinv = 1.0 / vsc;
        workgroupBarrier();

        if (tid == 0u) {
            v_tok_meta[dst_slot * 2u] = vmin;
            v_tok_meta[dst_slot * 2u + 1u] = vsc;
        }
        di = tid;
        while (di < p.d) {
            let q = clamp(round((sh_v_buf[di] - vmin) * vinv), 0.0, 15.0);
            sh_q4[di] = u32(q);
            di = di + 64u;
        }
        workgroupBarrier();

        g = tid;
        while (g < p.d8) {
            var word: u32 = 0u;
            for (var r: u32 = 0u; r < 8u; r = r + 1u) {
                word = word | ((sh_q4[g * 8u + r] & 15u) << (r * 4u));
            }
            v_packed[dst_slot * p.d8 + g] = word;
            g = g + 64u;
        }
        workgroupBarrier();
    }
}
"#;

/// KIVI-Q4-GPU Step 2b: Flush one completed `group_size`-token residual group from `exact_kv`
/// (slots `[sink_len .. sink_len + group_size)`) into group `dst_g` on GPU. Zero CPU readback!
pub const KV_KIVI_QUANTIZE_EXACT: &str = r#"
struct Params {
    b: u32,
    h_kv: u32,
    exact_cap: u32,
    d: u32,
    d8: u32,
    capacity: u32,
    max_groups: u32,
    group_size: u32,
    sink_len: u32,
    dst_g: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> exact_kv: array<f32>;
@group(0) @binding(1) var<storage, read_write> k_packed: array<u32>;
@group(0) @binding(2) var<storage, read_write> v_packed: array<u32>;
@group(0) @binding(3) var<storage, read_write> k_grp_meta: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_tok_meta: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> sh_k_min: array<f32, 256>;
var<workgroup> sh_k_inv: array<f32, 256>;
var<workgroup> sh_q4: array<u32, 256>;
var<workgroup> sh_v_buf: array<f32, 256>;
var<workgroup> sh_red_min: array<f32, 64>;
var<workgroup> sh_red_max: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let bh = wid.x;
    if (bh >= p.b * p.h_kv || p.dst_g >= p.max_groups) { return; }

    let exact_k_base = (bh * 2u) * p.exact_cap;
    let exact_v_base = (bh * 2u + 1u) * p.exact_cap;
    let dst_t0 = p.dst_g * p.group_size;

    var di = tid;
    while (di < p.d) {
        var mn: f32 = 3.4028234e38;
        var mx: f32 = -3.4028234e38;
        for (var t: u32 = 0u; t < p.group_size; t = t + 1u) {
            let val = exact_kv[(exact_k_base + p.sink_len + t) * p.d + di];
            mn = min(mn, val);
            mx = max(mx, val);
        }
        let sc = max((mx - mn) / 15.0, 1e-7);
        sh_k_min[di] = mn;
        sh_k_inv[di] = 1.0 / sc;
        let m_base = ((bh * p.max_groups + p.dst_g) * 2u) * p.d + di;
        k_grp_meta[m_base] = mn;
        k_grp_meta[m_base + p.d] = sc;
        di = di + 64u;
    }
    workgroupBarrier();

    for (var t: u32 = 0u; t < p.group_size; t = t + 1u) {
        let ek_off = (exact_k_base + p.sink_len + t) * p.d;
        let ev_off = (exact_v_base + p.sink_len + t) * p.d;
        let dst_slot = bh * p.capacity + dst_t0 + t;

        di = tid;
        while (di < p.d) {
            let q = clamp(round((exact_kv[ek_off + di] - sh_k_min[di]) * sh_k_inv[di]), 0.0, 15.0);
            sh_q4[di] = u32(q);
            di = di + 64u;
        }
        workgroupBarrier();

        var g = tid;
        while (g < p.d8) {
            var word: u32 = 0u;
            for (var r: u32 = 0u; r < 8u; r = r + 1u) {
                word = word | ((sh_q4[g * 8u + r] & 15u) << (r * 4u));
            }
            k_packed[dst_slot * p.d8 + g] = word;
            g = g + 64u;
        }
        workgroupBarrier();

        var lmin: f32 = 3.4028234e38;
        var lmax: f32 = -3.4028234e38;
        di = tid;
        while (di < p.d) {
            let vv = exact_kv[ev_off + di];
            sh_v_buf[di] = vv;
            lmin = min(lmin, vv);
            lmax = max(lmax, vv);
            di = di + 64u;
        }
        sh_red_min[tid] = lmin;
        sh_red_max[tid] = lmax;
        workgroupBarrier();

        var stride: u32 = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red_min[tid] = min(sh_red_min[tid], sh_red_min[tid + stride]);
                sh_red_max[tid] = max(sh_red_max[tid], sh_red_max[tid + stride]);
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let vmin = sh_red_min[0];
        let vsc = max((sh_red_max[0] - vmin) / 15.0, 1e-7);
        let vinv = 1.0 / vsc;
        workgroupBarrier();

        if (tid == 0u) {
            v_tok_meta[dst_slot * 2u] = vmin;
            v_tok_meta[dst_slot * 2u + 1u] = vsc;
        }
        di = tid;
        while (di < p.d) {
            let q = clamp(round((sh_v_buf[di] - vmin) * vinv), 0.0, 15.0);
            sh_q4[di] = u32(q);
            di = di + 64u;
        }
        workgroupBarrier();

        g = tid;
        while (g < p.d8) {
            var word: u32 = 0u;
            for (var r: u32 = 0u; r < 8u; r = r + 1u) {
                word = word | ((sh_q4[g * 8u + r] & 15u) << (r * 4u));
            }
            v_packed[dst_slot * p.d8 + g] = word;
            g = g + 64u;
        }
        workgroupBarrier();
    }
}
"#;

/// Fused Zero-Readback GPU **KIVI-Q4 Flash-Decode Attention** (ICML 2024 Asymmetric 4-Bit KV):
/// - Pass 1: Exact FP32 attention sinks + active residual group (`exact_kv`, `<= sink_len + group_size`).
/// - Pass 2: Group-tiled 4-bit KIVI groups (`group_size <= 64`): pre-multiplies `sh_q * k_scale` and
///   `dot(q, k_min)` ONCE per group, then computes pure 4-bit bitshift FMA for K & V!
/// Uses 7 storage buffers (<= WebGPU 8-buffer limit), zero WHT, zero CPU readback!
pub const FLASH_DECODE_ATTN_KIVI_Q4: &str = r#"
struct Params {
    b: u32,
    h_q: u32,
    h_kv: u32,
    d: u32,
    d8: u32,
    capacity: u32,
    max_groups: u32,
    group_size: u32,
    n_groups: u32,
    exact_cap: u32,
    n_exact: u32,
    scale: f32,
    retrieval_mask_bits: u32,
    stream_groups: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> q_buf: array<f32>;
@group(0) @binding(1) var<storage, read> k_packed: array<u32>;
@group(0) @binding(2) var<storage, read> v_packed: array<u32>;
@group(0) @binding(3) var<storage, read> k_grp_meta: array<f32>;
@group(0) @binding(4) var<storage, read> v_tok_meta: array<f32>;
@group(0) @binding(5) var<storage, read> exact_kv: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(7) var<uniform> p: Params;

var<workgroup> sh_q: array<f32, 256>;
var<workgroup> sh_q_ksc: array<f32, 256>;
var<workgroup> sh_out: array<f32, 256>;
var<workgroup> sh_scores: array<f32, 64>;
var<workgroup> sh_red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let bh = wid.x;
    let tid = lid.x;
    if (bh >= p.b * p.h_q) { return; }

    let bi = bh / p.h_q;
    let hq = bh % p.h_q;
    let n_rep = p.h_q / p.h_kv;
    let hkv = hq / n_rep;
    let bh_kv = bi * p.h_kv + hkv;
    let q_off = bh * p.d;

    var di = tid;
    while (di < p.d) {
        sh_q[di] = q_buf[q_off + di];
        sh_out[di] = 0.0;
        di = di + 64u;
    }
    workgroupBarrier();

    var run_max: f32 = -3.4028234e38;
    var run_sum: f32 = 0.0;

    // 1. Pass 1: Exact FP32 Sinks + Residual Window
    let exact_k_base = (bh_kv * 2u) * p.exact_cap * p.d;
    let exact_v_base = (bh_kv * 2u + 1u) * p.exact_cap * p.d;
    let exact_tiles = (p.n_exact + 63u) / 64u;
    for (var tile: u32 = 0u; tile < exact_tiles; tile = tile + 1u) {
        let t_start = tile * 64u;
        let t = t_start + tid;
        let tile_len = min(64u, p.n_exact - t_start);

        var score: f32 = -3.4028234e38;
        if (t < p.n_exact) {
            let k_off = exact_k_base + t * p.d;
            var dot: f32 = 0.0;
            for (var dim: u32 = 0u; dim < p.d; dim = dim + 1u) {
                dot = dot + sh_q[dim] * exact_kv[k_off + dim];
            }
            score = dot * p.scale;
        }
        sh_scores[tid] = score;
        sh_red[tid] = score;
        workgroupBarrier();

        var stride: u32 = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = max(sh_red[tid], sh_red[tid + stride]);
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let tile_max = sh_red[0];
        workgroupBarrier();
        let new_max = max(run_max, tile_max);
        let alpha = select(0.0, exp(run_max - new_max), run_sum > 0.0);

        var prob: f32 = 0.0;
        if (t < p.n_exact) {
            prob = exp(sh_scores[tid] - new_max);
        }
        sh_scores[tid] = prob;
        sh_red[tid] = prob;
        workgroupBarrier();

        stride = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = sh_red[tid] + sh_red[tid + stride];
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        run_sum = run_sum * alpha + sh_red[0];
        run_max = new_max;
        workgroupBarrier();

        di = tid;
        while (di < p.d) {
            var acc = sh_out[di] * alpha;
            for (var k: u32 = 0u; k < tile_len; k = k + 1u) {
                acc = acc + sh_scores[k] * exact_kv[exact_v_base + (t_start + k) * p.d + di];
            }
            sh_out[di] = acc;
            di = di + 64u;
        }
        workgroupBarrier();
    }

    // 2. Pass 2: KIVI-Q4 Quantized Groups (1 group <= 64 tokens per tile!)
    // DuoAttention head routing: retrieval heads scan 0..n_groups; streaming heads scan only last stream_groups.
    let slot_base = bh_kv * p.capacity;
    let is_retrieval = ((p.retrieval_mask_bits >> (hkv & 31u)) & 1u) != 0u;
    let g_start = select(
        select(0u, p.n_groups - p.stream_groups, p.n_groups > p.stream_groups),
        0u,
        is_retrieval || p.stream_groups == 0u
    );
    for (var grp: u32 = g_start; grp < p.n_groups; grp = grp + 1u) {
        let m_base = ((bh_kv * p.max_groups + grp) * 2u) * p.d;
        var local_qmin: f32 = 0.0;
        di = tid;
        while (di < p.d) {
            let qv = sh_q[di];
            local_qmin = local_qmin + qv * k_grp_meta[m_base + di];
            sh_q_ksc[di] = qv * k_grp_meta[m_base + p.d + di];
            di = di + 64u;
        }
        sh_red[tid] = local_qmin;
        workgroupBarrier();

        var stride: u32 = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = sh_red[tid] + sh_red[tid + stride];
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let q_kmin_dot = sh_red[0];
        workgroupBarrier();

        let t0 = grp * p.group_size;
        var score: f32 = -3.4028234e38;
        if (tid < p.group_size) {
            let slot_idx = slot_base + t0 + tid;
            let k_off = slot_idx * p.d8;
            var dot: f32 = q_kmin_dot;
            for (var g: u32 = 0u; g < p.d8; g = g + 1u) {
                let word = k_packed[k_off + g];
                let base_d = g * 8u;
                for (var r: u32 = 0u; r < 8u; r = r + 1u) {
                    let nib = f32((word >> (r * 4u)) & 15u);
                    dot = dot + sh_q_ksc[base_d + r] * nib;
                }
            }
            score = dot * p.scale;
        }
        sh_scores[tid] = score;
        sh_red[tid] = score;
        workgroupBarrier();

        stride = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = max(sh_red[tid], sh_red[tid + stride]);
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        let tile_max = sh_red[0];
        workgroupBarrier();
        let new_max = max(run_max, tile_max);
        let alpha = select(0.0, exp(run_max - new_max), run_sum > 0.0);

        var prob: f32 = 0.0;
        if (tid < p.group_size) {
            prob = exp(sh_scores[tid] - new_max);
        }
        sh_scores[tid] = prob;
        sh_red[tid] = prob;
        workgroupBarrier();

        stride = 32u;
        while (stride > 0u) {
            if (tid < stride) {
                sh_red[tid] = sh_red[tid] + sh_red[tid + stride];
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        run_sum = run_sum * alpha + sh_red[0];
        run_max = new_max;
        workgroupBarrier();

        di = tid;
        while (di < p.d) {
            var acc = sh_out[di] * alpha;
            let w_idx = di >> 3u;
            let bit_sh = (di & 7u) << 2u;
            for (var k: u32 = 0u; k < p.group_size; k = k + 1u) {
                let slot_idx = slot_base + t0 + k;
                let vmin = v_tok_meta[slot_idx * 2u];
                let vsc = v_tok_meta[slot_idx * 2u + 1u];
                let word = v_packed[slot_idx * p.d8 + w_idx];
                let nib = f32((word >> bit_sh) & 15u);
                acc = acc + sh_scores[k] * (vmin + vsc * nib);
            }
            sh_out[di] = acc;
            di = di + 64u;
        }
        workgroupBarrier();
    }

    let inv_sum = 1.0 / max(run_sum, 1e-20);
    di = tid;
    while (di < p.d) {
        out_buf[q_off + di] = sh_out[di] * inv_sum;
        di = di + 64u;
    }
}
"#;

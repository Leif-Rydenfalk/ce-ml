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


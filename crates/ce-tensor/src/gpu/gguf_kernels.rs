//! Fused GGUF `Q4_K` (144 B / 256 weights) and `Q8_0` (34 B / 32 weights) WGSL dequant-GEMV
//! compute shaders tuned for NVIDIA Pascal GP106 (warp-32, `@workgroup_size(32, 4, 1)`).
//!
//! Zero intermediate FP32 weight expansion: raw GGML quantized bytes are uploaded straight from
//! zero-copy mmap'd GGUF files into GPU storage buffers (`array<u32>`) and dequantized in registers
//! during the dot-product accumulation.

/// Fused GGUF `Q4_K` warp-32 GEMV (`out[row] = dot(x[0..K], dequant_q4_k(W[row]))`).
///
/// Exact GGML `block_q4_K` layout (144 bytes = 36 `u32` words per 256 weights):
/// - `u32[0]`: low 16 bits = `f16 d`, high 16 bits = `f16 dmin`
/// - `u32[1..4]`: 12 bytes of packed 6-bit `(scale, min)` for 8 sub-blocks of 32 weights
/// - `u32[4..36]`: 128 bytes of packed 4-bit weights (4 chunks x 32 bytes; low nibbles = even sub-block, high nibbles = odd sub-block)
pub const GGUF_Q4_K_GEMV_WARP32: &str = r#"
struct Params {
    n: u32,
    k: u32,
    blocks_per_row: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> w_q4k: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> sh: array<f32, 128>;

fn read_u8(base_u32: u32, byte_idx: u32) -> u32 {
    let w = w_q4k[base_u32 + (byte_idx >> 2u)];
    return (w >> ((byte_idx & 3u) * 8u)) & 0xFFu;
}

fn f16_bits_to_f32(h: u32) -> f32 {
    let s = (h >> 15u) & 1u;
    let e = (h >> 10u) & 0x1Fu;
    let m = h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) {
            return bitcast<f32>(s << 31u);
        }
        // Subnormal f16
        let val = f32(m) * exp2(-24.0);
        return select(val, -val, s == 1u);
    }
    if (e == 31u) {
        return 0.0;
    }
    let f_bits = (s << 31u) | ((e + 112u) << 23u) | (m << 13u);
    return bitcast<f32>(f_bits);
}

fn get_scale_min_k4(j: u32, blk_u32: u32) -> vec2<f32> {
    var sc: u32;
    var mn: u32;
    if (j < 4u) {
        sc = read_u8(blk_u32, 4u + j) & 63u;
        mn = read_u8(blk_u32, 4u + j + 4u) & 63u;
    } else {
        let q = read_u8(blk_u32, 4u + j + 4u);
        let hi_sc = read_u8(blk_u32, 4u + j - 4u) >> 6u;
        let hi_mn = read_u8(blk_u32, 4u + j) >> 6u;
        sc = (q & 0x0Fu) | (hi_sc << 4u);
        mn = (q >> 4u) | (hi_mn << 4u);
    }
    return vec2<f32>(f32(sc), f32(mn));
}

@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let lane = lid.x; // 0..31
    let warp = lid.y; // 0..3
    let row = wid.x * 4u + warp;

    var acc: f32 = 0.0;
    if (row < p.n) {
        let row_u32 = row * p.blocks_per_row * 36u;
        // Each lane processes 1 byte out of each 32-byte chunk across every 256-weight super-block!
        for (var b: u32 = 0u; b < p.blocks_per_row; b = b + 1u) {
            let blk_u32 = row_u32 + b * 36u;
            let hdr = w_q4k[blk_u32];
            let d = f16_bits_to_f32(hdr & 0xFFFFu);
            let dmin = f16_bits_to_f32(hdr >> 16u);
            let x_blk = b * 256u;

            // 4 chunks x 64 weights (32 low nibbles + 32 high nibbles) = 256 weights
            for (var c: u32 = 0u; c < 4u; c = c + 1u) {
                let sm0 = get_scale_min_k4(c * 2u, blk_u32);
                let sm1 = get_scale_min_k4(c * 2u + 1u, blk_u32);
                let qbyte = read_u8(blk_u32, 16u + c * 32u + lane);
                let q_lo = f32(qbyte & 0x0Fu);
                let q_hi = f32(qbyte >> 4u);

                let x_lo = x_buf[x_blk + c * 64u + lane];
                let x_hi = x_buf[x_blk + c * 64u + 32u + lane];

                acc = acc + x_lo * (d * sm0.x * q_lo - dmin * sm0.y);
                acc = acc + x_hi * (d * sm1.x * q_hi - dmin * sm1.y);
            }
        }
    }

    let sh_idx = warp * 32u + lane;
    sh[sh_idx] = acc;
    workgroupBarrier();
    if (lane < 16u) { sh[sh_idx] = sh[sh_idx] + sh[sh_idx + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { sh[sh_idx] = sh[sh_idx] + sh[sh_idx + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { sh[sh_idx] = sh[sh_idx] + sh[sh_idx + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { sh[sh_idx] = sh[sh_idx] + sh[sh_idx + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row < p.n) {
        out_buf[row] = sh[sh_idx] + sh[sh_idx + 1u];
    }
}
"#;

/// Fused GGUF `Q8_0` warp-32 GEMV (`out[row] = dot(x[0..K], dequant_q8_0(W[row]))`).
///
/// Exact GGML `block_q8_0` layout (34 bytes per 32 weights: 2-byte `f16` scale + 32 signed `i8` qs).
/// Raw bytes are packed sequentially in `w_q8` (`array<u32>`), indexed via byte address `row * blocks_per_row * 34 + b * 34`.
pub const GGUF_Q8_0_GEMV_WARP32: &str = r#"
struct Params {
    n: u32,
    k: u32,
    blocks_per_row: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> w_q8: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> sh: array<f32, 128>;

fn read_u8_abs(byte_addr: u32) -> u32 {
    let w = w_q8[byte_addr >> 2u];
    return (w >> ((byte_addr & 3u) * 8u)) & 0xFFu;
}

fn read_i8_abs(byte_addr: u32) -> f32 {
    let u = read_u8_abs(byte_addr);
    let s = bitcast<i32>(u << 24u) >> 24;
    return f32(s);
}

fn f16_bits_to_f32(h: u32) -> f32 {
    let s = (h >> 15u) & 1u;
    let e = (h >> 10u) & 0x1Fu;
    let m = h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) {
            return bitcast<f32>(s << 31u);
        }
        let val = f32(m) * exp2(-24.0);
        return select(val, -val, s == 1u);
    }
    if (e == 31u) {
        return 0.0;
    }
    let f_bits = (s << 31u) | ((e + 112u) << 23u) | (m << 13u);
    return bitcast<f32>(f_bits);
}

@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let lane = lid.x; // 0..31 -> 1 weight per 32-element Q8_0 block!
    let warp = lid.y; // 0..3
    let row = wid.x * 4u + warp;

    var acc: f32 = 0.0;
    if (row < p.n) {
        let row_bytes = row * p.blocks_per_row * 34u;
        for (var b: u32 = 0u; b < p.blocks_per_row; b = b + 1u) {
            let b_addr = row_bytes + b * 34u;
            let lo = read_u8_abs(b_addr);
            let hi = read_u8_abs(b_addr + 1u);
            let d = f16_bits_to_f32(lo | (hi << 8u));
            let q = read_i8_abs(b_addr + 2u + lane);
            acc = acc + x_buf[b * 32u + lane] * (d * q);
        }
    }

    let sh_idx = warp * 32u + lane;
    sh[sh_idx] = acc;
    workgroupBarrier();
    if (lane < 16u) { sh[sh_idx] = sh[sh_idx] + sh[sh_idx + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { sh[sh_idx] = sh[sh_idx] + sh[sh_idx + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { sh[sh_idx] = sh[sh_idx] + sh[sh_idx + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { sh[sh_idx] = sh[sh_idx] + sh[sh_idx + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row < p.n) {
        out_buf[row] = sh[sh_idx] + sh[sh_idx + 1u];
    }
}
"#;

/// Fused GGUF `Q6_K` (210 bytes / 256 weights) warp-32 GEMV for Q4_K_M models (which store
/// `attn_v`, `ffn_down`, and `token_embd` in `Q6_K`).
pub const GGUF_Q6_K_GEMV_WARP32: &str = r#"
struct Params {
    n: u32,
    k: u32,
    blocks_per_row: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> w_q6k: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> sh: array<f32, 128>;

fn read_u8_abs(byte_addr: u32) -> u32 {
    let w = w_q6k[byte_addr >> 2u];
    return (w >> ((byte_addr & 3u) * 8u)) & 0xFFu;
}

fn read_i8_abs(byte_addr: u32) -> f32 {
    let u = read_u8_abs(byte_addr);
    let s = bitcast<i32>(u << 24u) >> 24;
    return f32(s);
}

fn f16_bits_to_f32(h: u32) -> f32 {
    let s = (h >> 15u) & 1u;
    let e = (h >> 10u) & 0x1Fu;
    let m = h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) {
            return bitcast<f32>(s << 31u);
        }
        let val = f32(m) * exp2(-24.0);
        return select(val, -val, s == 1u);
    }
    if (e == 31u) {
        return 0.0;
    }
    let f_bits = (s << 31u) | ((e + 112u) << 23u) | (m << 13u);
    return bitcast<f32>(f_bits);
}

@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let lane = lid.x; // 0..31
    let warp = lid.y; // 0..3
    let row = wid.x * 4u + warp;

    var acc: f32 = 0.0;
    if (row < p.n) {
        let row_bytes = row * p.blocks_per_row * 210u;
        for (var b: u32 = 0u; b < p.blocks_per_row; b = b + 1u) {
            let b_addr = row_bytes + b * 210u;
            let lo = read_u8_abs(b_addr + 208u);
            let hi = read_u8_abs(b_addr + 209u);
            let d = f16_bits_to_f32(lo | (hi << 8u));
            let x_blk = b * 256u;

            // Two 128-element halves (half = 0, 1); lane l in 0..31 computes 4 weights per half:
            // y[l], y[l+32], y[l+64], y[l+96]
            let is = lane / 16u;
            for (var half: u32 = 0u; half < 2u; half = half + 1u) {
                let ql_off = b_addr + half * 64u;
                let qh_off = b_addr + 128u + half * 32u;
                let sc_off = b_addr + 192u + half * 8u;
                let x_h = x_blk + half * 128u;

                let ql0 = read_u8_abs(ql_off + lane);
                let ql1 = read_u8_abs(ql_off + lane + 32u);
                let qh = read_u8_abs(qh_off + lane);

                let q1 = f32(i32((ql0 & 0x0Fu) | (((qh >> 0u) & 3u) << 4u)) - 32);
                let q2 = f32(i32((ql1 & 0x0Fu) | (((qh >> 2u) & 3u) << 4u)) - 32);
                let q3 = f32(i32((ql0 >> 4u) | (((qh >> 4u) & 3u) << 4u)) - 32);
                let q4 = f32(i32((ql1 >> 4u) | (((qh >> 6u) & 3u) << 4u)) - 32);

                let sc0 = read_i8_abs(sc_off + is + 0u);
                let sc2 = read_i8_abs(sc_off + is + 2u);
                let sc4 = read_i8_abs(sc_off + is + 4u);
                let sc6 = read_i8_abs(sc_off + is + 6u);

                acc = acc + x_h_val(x_h + lane + 0u) * (d * sc0 * q1);
                acc = acc + x_h_val(x_h + lane + 32u) * (d * sc2 * q2);
                acc = acc + x_h_val(x_h + lane + 64u) * (d * sc4 * q3);
                acc = acc + x_h_val(x_h + lane + 96u) * (d * sc6 * q4);
            }
        }
    }

    let sh_idx = warp * 32u + lane;
    sh[sh_idx] = acc;
    workgroupBarrier();
    if (lane < 16u) { sh[sh_idx] = sh[sh_idx] + sh[sh_idx + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { sh[sh_idx] = sh[sh_idx] + sh[sh_idx + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { sh[sh_idx] = sh[sh_idx] + sh[sh_idx + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { sh[sh_idx] = sh[sh_idx] + sh[sh_idx + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row < p.n) {
        out_buf[row] = sh[sh_idx] + sh[sh_idx + 1u];
    }
}

fn x_h_val(idx: u32) -> f32 {
    return x_buf[idx];
}
"#;

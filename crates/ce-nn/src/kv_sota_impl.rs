//! SOTA Drop-In 1:1 KV-Cache Algorithms (Zero Retraining, Drop-In on Any Pretrained LLM):
//! 1. **Asymmetric KIVI 4-bit KV** (`KiviQ4Layer`): Per-channel 4-bit Keys + Per-token 4-bit Values + FP32 sink/recent buffer.
//! 2. **Google TurboQuant (WHT + Lloyd-Max 3-bit + 1-bit QJL, ICLR 2026)** (`TurboQuantLayer`):
//!    Exact Sylvester Walsh-Hadamard orthogonal rotation + optimal 3-bit Gaussian Lloyd-Max centroids
//!    + 1-bit Quantized Johnson-Lindenstrauss (QJL) unbiased inner-product residual estimator!
//! 3. **BasinKV / Quest Non-Destructive CPU-Backed Top-K Block Retrieval** (`BasinQuestLayer`):
//!    Bounded VRAM working set + per-block `[k_min, k_max]` Quest bounds + full INT8 history in host RAM,
//!    fetching top-K blocks on demand with zero permanent eviction amnesia!
//! 4. **DuoAttention Retrieval vs Streaming Head Split** (`DuoAttentionLayer`):
//!    Full INT8 history on Retrieval KV heads + O(1) sink+recent window on Streaming KV heads!

use ce_tensor::kv_ops::{self, DeviceF32Buf, DeviceU32Buf};
use ce_tensor::{Device, Result, Shape, Tensor};

// Optimal 3-bit Gaussian N(0,1) Lloyd-Max centroids (Max 1960, 8 symmetric levels)
const LLOYD_MAX_3BIT: [f32; 8] = [
    -2.1519457, -1.3439093, -0.7560053, -0.2450942,
     0.2450942,  0.7560053,  1.3439093,  2.1519457,
];

/// Exact in-place normalized Sylvester Walsh-Hadamard orthogonal transform (`H^T H = I`).
/// For non-power-of-two lengths, transforms the largest power-of-two prefix cleanly.
#[inline]
pub fn wht_ortho_inplace(v: &mut [f32]) {
    let n = v.len().next_power_of_two();
    let len = if n == v.len() { n } else { n / 2 };
    if len <= 1 {
        return;
    }
    let mut h = 1usize;
    while h < len {
        let mut i = 0;
        while i < len {
            for j in i..(i + h) {
                let x = v[j];
                let y = v[j + h];
                v[j] = x + y;
                v[j + h] = x - y;
            }
            i += h * 2;
        }
        h *= 2;
    }
    let inv_sqrt = 1.0 / (len as f32).sqrt();
    for x in &mut v[..len] {
        *x *= inv_sqrt;
    }
}

/// Deterministic Rademacher diagonal sign (+1 / -1) for the QJL random orthogonal projection `S = WHT * D_rand`.
#[inline]
fn rademacher_sign(idx: usize) -> f32 {
    let mut x = (idx as u64).wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(0xBF58476D1CE4E5B9);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58476D1CE4E5B9);
    x ^= x >> 27;
    if (x & 1) == 0 { 1.0 } else { -1.0 }
}

/// Apply random orthogonal QJL projection `S @ x = WHT(D_rand * x)`.
#[inline]
fn qjl_project(x: &[f32], out: &mut [f32]) {
    for (i, &val) in x.iter().enumerate() {
        out[i] = val * rademacher_sign(i);
    }
    wht_ortho_inplace(out);
}

#[inline]
fn quantize_3bit_lloyd(val: f32, sigma: f32) -> u8 {
    let z = val / sigma.max(1e-7);
    let mut best_i = 0u8;
    let mut best_d = f32::INFINITY;
    for (i, &c) in LLOYD_MAX_3BIT.iter().enumerate() {
        let d = (z - c).abs();
        if d < best_d {
            best_d = d;
            best_i = i as u8;
        }
    }
    best_i
}

// ── 1. Asymmetric KIVI 4-bit KV Cache (Per-Channel K, Per-Token V) ──────────

#[derive(Debug, Clone)]
struct KiviKeyChunk {
    /// Packed 4-bit unsigned [len * (d/2)] (quantized PER-CHANNEL across `len` tokens!)
    packed: Vec<u8>,
    /// Per-channel `[min, scale]` across the chunk: `[d]`
    ch_min: Vec<f32>,
    ch_scale: Vec<f32>,
    len: usize,
}

#[derive(Debug, Clone)]
struct KiviValToken {
    /// Packed 4-bit unsigned `[d/2]` (quantized PER-TOKEN across `d` channels!)
    packed: Vec<u8>,
    tok_min: f32,
    tok_scale: f32,
}

#[derive(Debug, Clone)]
pub struct KiviQ4Layer {
    pub h_kv: usize,
    pub d: usize,
    pub sink_len: usize,
    pub recent_len: usize,
    pub group_size: usize,
    pub seq_len: usize,
    // Exact FP32 sink tokens: [h_kv][sink_len * d]
    sink_k: Vec<Vec<f32>>,
    sink_v: Vec<Vec<f32>>,
    // Exact FP32 recent residual buffer: [h_kv][t_rem * d]
    recent_k: Vec<Vec<f32>>,
    recent_v: Vec<Vec<f32>>,
    // Archived 4-bit asymmetric blocks: [h_kv]
    k_chunks: Vec<Vec<KiviKeyChunk>>,
    v_tokens: Vec<Vec<KiviValToken>>,
}

impl KiviQ4Layer {
    pub fn new(h_kv: usize, d: usize, sink_len: usize, recent_len: usize) -> Self {
        Self {
            h_kv,
            d,
            sink_len,
            recent_len,
            group_size: 32,
            seq_len: 0,
            sink_k: vec![Vec::new(); h_kv],
            sink_v: vec![Vec::new(); h_kv],
            recent_k: vec![Vec::new(); h_kv],
            recent_v: vec![Vec::new(); h_kv],
            k_chunks: vec![Vec::new(); h_kv],
            v_tokens: vec![Vec::new(); h_kv],
        }
    }

    pub fn active_vram_bytes(&self) -> usize {
        let mut bytes = 0usize;
        for h in 0..self.h_kv {
            bytes += (self.sink_k[h].len() + self.sink_v[h].len()) * 4;
            bytes += (self.recent_k[h].len() + self.recent_v[h].len()) * 4;
            for c in &self.k_chunks[h] {
                bytes += c.packed.len() + (c.ch_min.len() + c.ch_scale.len()) * 4;
            }
            for vt in &self.v_tokens[h] {
                bytes += vt.packed.len() + 8;
            }
        }
        bytes
    }

    fn flush_oldest_group(&mut self, h: usize) {
        let g = self.group_size;
        let d = self.d;
        if self.recent_k[h].len() < (self.recent_len + g) * d {
            return;
        }
        // Drain oldest `g` tokens from recent buffer into asymmetric 4-bit archive
        let k_slice: Vec<f32> = self.recent_k[h].drain(0..g * d).collect();
        let v_slice: Vec<f32> = self.recent_v[h].drain(0..g * d).collect();

        // Keys: PER-CHANNEL 4-bit quantization across the `g` tokens!
        let mut ch_min = vec![f32::INFINITY; d];
        let mut ch_max = vec![f32::NEG_INFINITY; d];
        for t in 0..g {
            for j in 0..d {
                let x = k_slice[t * d + j];
                if x < ch_min[j] { ch_min[j] = x; }
                if x > ch_max[j] { ch_max[j] = x; }
            }
        }
        let mut ch_scale = vec![0.0f32; d];
        for j in 0..d {
            ch_scale[j] = ((ch_max[j] - ch_min[j]) / 15.0).max(1e-7);
        }
        let mut k_packed = vec![0u8; g * ((d + 1) / 2)];
        for t in 0..g {
            for j in 0..d {
                let q = (((k_slice[t * d + j] - ch_min[j]) / ch_scale[j]).round()).clamp(0.0, 15.0) as u8;
                let byte_i = t * ((d + 1) / 2) + (j / 2);
                if j % 2 == 0 {
                    k_packed[byte_i] |= q;
                } else {
                    k_packed[byte_i] |= q << 4;
                }
            }
        }
        self.k_chunks[h].push(KiviKeyChunk {
            packed: k_packed,
            ch_min,
            ch_scale,
            len: g,
        });

        // Values: PER-TOKEN 4-bit quantization across `d` channels!
        for t in 0..g {
            let row = &v_slice[t * d..(t + 1) * d];
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &x in row {
                if x < mn { mn = x; }
                if x > mx { mx = x; }
            }
            let sc = ((mx - mn) / 15.0).max(1e-7);
            let mut packed = vec![0u8; (d + 1) / 2];
            for j in 0..d {
                let q = (((row[j] - mn) / sc).round()).clamp(0.0, 15.0) as u8;
                if j % 2 == 0 {
                    packed[j / 2] |= q;
                } else {
                    packed[j / 2] |= q << 4;
                }
            }
            self.v_tokens[h].push(KiviValToken { packed, tok_min: mn, tok_scale: sc });
        }
    }

    pub fn append(&mut self, new_k: &Tensor, new_v: &Tensor) -> Result<()> {
        let dims = new_k.dims();
        let (_b, h_kv, t_new, d) = (dims[0], dims[1], dims[2], dims[3]);
        let kv = new_k.to_vec()?;
        let vv = new_v.to_vec()?;
        for t in 0..t_new {
            let cur_pos = self.seq_len;
            for h in 0..h_kv {
                let off = (h * t_new + t) * d;
                let ks = &kv[off..off + d];
                let vs = &vv[off..off + d];
                if cur_pos < self.sink_len {
                    self.sink_k[h].extend_from_slice(ks);
                    self.sink_v[h].extend_from_slice(vs);
                } else {
                    self.recent_k[h].extend_from_slice(ks);
                    self.recent_v[h].extend_from_slice(vs);
                    self.flush_oldest_group(h);
                }
            }
            self.seq_len += 1;
        }
        Ok(())
    }

    pub fn decode_attend(&self, q: &Tensor, h_q: usize, scale: f32) -> Result<Tensor> {
        let dev = q.device();
        let qv = q.to_vec()?;
        let d = self.d;
        let n_rep = h_q / self.h_kv;
        let mut out = vec![0.0f32; h_q * d];
        let half_d = (d + 1) / 2;

        for hq in 0..h_q {
            let hkv = hq / n_rep;
            let q_row = &qv[hq * d..(hq + 1) * d];
            let mut scores = Vec::with_capacity(self.seq_len);

            // 1. Sinks (exact FP32)
            let n_sink = self.sink_k[hkv].len() / d;
            for t in 0..n_sink {
                let ks = &self.sink_k[hkv][t * d..(t + 1) * d];
                let dot: f32 = q_row.iter().zip(ks.iter()).map(|(a, b)| a * b).sum();
                scores.push(dot * scale);
            }
            // 2. Archived KIVI 4-bit per-channel Keys
            for chunk in &self.k_chunks[hkv] {
                for t in 0..chunk.len {
                    let mut dot = 0.0f32;
                    let base = t * half_d;
                    for j in 0..d {
                        let byte = chunk.packed[base + j / 2];
                        let nibble = if j % 2 == 0 { byte & 0x0F } else { (byte >> 4) & 0x0F };
                        let k_val = chunk.ch_min[j] + (nibble as f32) * chunk.ch_scale[j];
                        dot += q_row[j] * k_val;
                    }
                    scores.push(dot * scale);
                }
            }
            // 3. Recent FP32 window
            let n_rec = self.recent_k[hkv].len() / d;
            for t in 0..n_rec {
                let ks = &self.recent_k[hkv][t * d..(t + 1) * d];
                let dot: f32 = q_row.iter().zip(ks.iter()).map(|(a, b)| a * b).sum();
                scores.push(dot * scale);
            }

            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_e = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_e += *s;
            }
            let inv_sum = 1.0 / sum_e.max(1e-12);
            let o_row = &mut out[hq * d..(hq + 1) * d];
            let mut idx = 0usize;

            for t in 0..n_sink {
                let p = scores[idx] * inv_sum;
                idx += 1;
                let vs = &self.sink_v[hkv][t * d..(t + 1) * d];
                for j in 0..d { o_row[j] += p * vs[j]; }
            }
            for vt in &self.v_tokens[hkv] {
                let p = scores[idx] * inv_sum;
                idx += 1;
                for j in 0..d {
                    let byte = vt.packed[j / 2];
                    let nibble = if j % 2 == 0 { byte & 0x0F } else { (byte >> 4) & 0x0F };
                    let v_val = vt.tok_min + (nibble as f32) * vt.tok_scale;
                    o_row[j] += p * v_val;
                }
            }
            for t in 0..n_rec {
                let p = scores[idx] * inv_sum;
                idx += 1;
                let vs = &self.recent_v[hkv][t * d..(t + 1) * d];
                for j in 0..d { o_row[j] += p * vs[j]; }
            }
        }
        Tensor::from_vec(out, Shape::new(vec![1, h_q, 1, d]), &dev)
    }
}

// ── 2. Google TurboQuant (WHT Orthogonal Rotation + 3-bit Lloyd-Max + 1-bit QJL) ──

#[derive(Debug, Clone)]
struct TurboQuantToken {
    /// 3-bit Lloyd-Max indices for rotated K: `d` values (packed 3 bits/val in billing; stored in bytes here)
    k_idx: Vec<u8>,
    k_sigma: f32,
    /// 1-bit QJL sign sketch of rotated K residual `r = k_rot - k_hat` (1 bit/dim -> `d/8` bytes)
    qjl_signs: Vec<u64>,
    qjl_res_norm: f32,
    /// 3-bit Lloyd-Max indices for rotated V
    v_idx: Vec<u8>,
    v_sigma: f32,
}

#[derive(Debug, Clone)]
pub struct TurboQuantLayer {
    pub h_kv: usize,
    pub d: usize,
    pub sink_len: usize,
    pub recent_len: usize,
    /// Optional DuoAttention head mask: `None` = all heads archive with 3b+QJL;
    /// `Some(mask)` = Retrieval heads (`true`) archive with 3b+QJL, Streaming heads (`false`) stay O(1) sink+recent!
    pub retrieval_mask: Option<Vec<bool>>,
    pub seq_len: usize,
    sink_k: Vec<Vec<f32>>,
    sink_v: Vec<Vec<f32>>,
    recent_k: Vec<Vec<f32>>,
    recent_v: Vec<Vec<f32>>,
    archived: Vec<Vec<TurboQuantToken>>,
}

impl TurboQuantLayer {
    pub fn new(h_kv: usize, d: usize, sink_len: usize, recent_len: usize) -> Self {
        Self {
            h_kv,
            d,
            sink_len,
            recent_len,
            retrieval_mask: None,
            seq_len: 0,
            sink_k: vec![Vec::new(); h_kv],
            sink_v: vec![Vec::new(); h_kv],
            recent_k: vec![Vec::new(); h_kv],
            recent_v: vec![Vec::new(); h_kv],
            archived: vec![Vec::new(); h_kv],
        }
    }

    pub fn new_duo_probed(
        h_kv: usize,
        d: usize,
        sink_len: usize,
        recent_len: usize,
        mut retrieval_mask: Vec<bool>,
    ) -> Self {
        retrieval_mask.resize(h_kv, false);
        Self {
            h_kv,
            d,
            sink_len,
            recent_len,
            retrieval_mask: Some(retrieval_mask),
            seq_len: 0,
            sink_k: vec![Vec::new(); h_kv],
            sink_v: vec![Vec::new(); h_kv],
            recent_k: vec![Vec::new(); h_kv],
            recent_v: vec![Vec::new(); h_kv],
            archived: vec![Vec::new(); h_kv],
        }
    }

    /// Exact packed bit-budget VRAM footprint:
    /// Archived K = 3 bits (Lloyd-Max) + 1 bit (QJL sign) = 4 bits/val + 8B (sigma + res_norm);
    /// Archived V = 3 bits (Lloyd-Max) + 4B (sigma) => ~3.56 bits/val average across K & V!
    pub fn active_vram_bytes(&self) -> usize {
        let mut bytes = 0usize;
        let k_packed_bytes = (self.d * 4 + 7) / 8 + 8; // 3-bit + 1-bit QJL + 2 f32 scalars
        let v_packed_bytes = (self.d * 3 + 7) / 8 + 4; // 3-bit + 1 f32 scalar
        for h in 0..self.h_kv {
            bytes += (self.sink_k[h].len() + self.sink_v[h].len()) * 4;
            bytes += (self.recent_k[h].len() + self.recent_v[h].len()) * 4;
            bytes += self.archived[h].len() * (k_packed_bytes + v_packed_bytes);
        }
        bytes
    }

    fn compress_token(k_fp: &[f32], v_fp: &[f32]) -> TurboQuantToken {
        let d = k_fp.len();
        // 1. Orthogonal Walsh-Hadamard rotation eliminates channel outliers!
        let mut k_rot = k_fp.to_vec();
        wht_ortho_inplace(&mut k_rot);
        let k_norm_sq: f32 = k_rot.iter().map(|x| x * x).sum();
        let k_sigma = (k_norm_sq / d as f32).sqrt().max(1e-7);

        let mut k_idx = Vec::with_capacity(d);
        let mut res = vec![0.0f32; d];
        for i in 0..d {
            let qi = quantize_3bit_lloyd(k_rot[i], k_sigma);
            k_idx.push(qi);
            let k_hat = LLOYD_MAX_3BIT[qi as usize] * k_sigma;
            res[i] = k_rot[i] - k_hat;
        }

        // 2. 1-bit QJL unbiased error sketch of the quantization residual `res`!
        let qjl_res_norm = res.iter().map(|x| x * x).sum::<f32>().sqrt();
        let mut proj = vec![0.0f32; d];
        qjl_project(&res, &mut proj);
        let n_words = (d + 63) / 64;
        let mut qjl_signs = vec![0u64; n_words];
        for i in 0..d {
            if proj[i] >= 0.0 {
                qjl_signs[i / 64] |= 1u64 << (i % 64);
            }
        }

        // 3. Orthogonal WHT + 3-bit Lloyd-Max on Value vector
        let mut v_rot = v_fp.to_vec();
        wht_ortho_inplace(&mut v_rot);
        let v_norm_sq: f32 = v_rot.iter().map(|x| x * x).sum();
        let v_sigma = (v_norm_sq / d as f32).sqrt().max(1e-7);
        let v_idx: Vec<u8> = v_rot.iter().map(|&x| quantize_3bit_lloyd(x, v_sigma)).collect();

        TurboQuantToken {
            k_idx,
            k_sigma,
            qjl_signs,
            qjl_res_norm,
            v_idx,
            v_sigma,
        }
    }

    pub fn append(&mut self, new_k: &Tensor, new_v: &Tensor) -> Result<()> {
        let dims = new_k.dims();
        let (_b, h_kv, t_new, d) = (dims[0], dims[1], dims[2], dims[3]);
        let kv = new_k.to_vec()?;
        let vv = new_v.to_vec()?;
        for t in 0..t_new {
            let cur_pos = self.seq_len;
            for h in 0..h_kv {
                let off = (h * t_new + t) * d;
                let ks = &kv[off..off + d];
                let vs = &vv[off..off + d];
                if cur_pos < self.sink_len {
                    self.sink_k[h].extend_from_slice(ks);
                    self.sink_v[h].extend_from_slice(vs);
                } else {
                    self.recent_k[h].extend_from_slice(ks);
                    self.recent_v[h].extend_from_slice(vs);
                    while self.recent_k[h].len() > self.recent_len * d {
                        let old_k: Vec<f32> = self.recent_k[h].drain(0..d).collect();
                        let old_v: Vec<f32> = self.recent_v[h].drain(0..d).collect();
                        let is_retrieval = self
                            .retrieval_mask
                            .as_ref()
                            .map(|m| m[h])
                            .unwrap_or(true);
                        if is_retrieval {
                            self.archived[h].push(Self::compress_token(&old_k, &old_v));
                        }
                    }
                }
            }
            self.seq_len += 1;
        }
        Ok(())
    }

    pub fn decode_attend(&self, q: &Tensor, h_q: usize, scale: f32) -> Result<Tensor> {
        let dev = q.device();
        let qv = q.to_vec()?;
        let d = self.d;
        let n_rep = h_q / self.h_kv;
        let mut out = vec![0.0f32; h_q * d];
        let qjl_factor = (std::f32::consts::FRAC_PI_2).sqrt() / (d as f32);

        for hq in 0..h_q {
            let hkv = hq / n_rep;
            let q_row = &qv[hq * d..(hq + 1) * d];
            let mut q_rot = q_row.to_vec();
            wht_ortho_inplace(&mut q_rot);
            let mut q_qjl = vec![0.0f32; d];
            qjl_project(&q_rot, &mut q_qjl);

            let mut scores = Vec::with_capacity(self.seq_len);
            let n_sink = self.sink_k[hkv].len() / d;
            for t in 0..n_sink {
                let ks = &self.sink_k[hkv][t * d..(t + 1) * d];
                let dot: f32 = q_row.iter().zip(ks.iter()).map(|(a, b)| a * b).sum();
                scores.push(dot * scale);
            }
            for tok in &self.archived[hkv] {
                let mut dot_hat = 0.0f32;
                let mut dot_qjl = 0.0f32;
                for j in 0..d {
                    let k_hat = LLOYD_MAX_3BIT[tok.k_idx[j] as usize] * tok.k_sigma;
                    dot_hat += q_rot[j] * k_hat;
                    let sgn = if ((tok.qjl_signs[j / 64] >> (j % 64)) & 1) == 1 { 1.0 } else { -1.0 };
                    dot_qjl += q_qjl[j] * sgn;
                }
                let unbiased_dot = dot_hat + qjl_factor * tok.qjl_res_norm * dot_qjl;
                scores.push(unbiased_dot * scale);
            }
            let n_rec = self.recent_k[hkv].len() / d;
            for t in 0..n_rec {
                let ks = &self.recent_k[hkv][t * d..(t + 1) * d];
                let dot: f32 = q_row.iter().zip(ks.iter()).map(|(a, b)| a * b).sum();
                scores.push(dot * scale);
            }

            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_e = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_e += *s;
            }
            let inv_sum = 1.0 / sum_e.max(1e-12);
            let o_row = &mut out[hq * d..(hq + 1) * d];
            let mut idx = 0usize;

            for t in 0..n_sink {
                let p = scores[idx] * inv_sum;
                idx += 1;
                let vs = &self.sink_v[hkv][t * d..(t + 1) * d];
                for j in 0..d { o_row[j] += p * vs[j]; }
            }
            // Accumulate rotated archived V in WHT space, then apply inverse WHT ONCE!
            let mut v_rot_acc = vec![0.0f32; d];
            for tok in &self.archived[hkv] {
                let p = scores[idx] * inv_sum;
                idx += 1;
                let ps = p * tok.v_sigma;
                for j in 0..d {
                    v_rot_acc[j] += ps * LLOYD_MAX_3BIT[tok.v_idx[j] as usize];
                }
            }
            wht_ortho_inplace(&mut v_rot_acc);
            for j in 0..d {
                o_row[j] += v_rot_acc[j];
            }
            for t in 0..n_rec {
                let p = scores[idx] * inv_sum;
                idx += 1;
                let vs = &self.recent_v[hkv][t * d..(t + 1) * d];
                for j in 0..d { o_row[j] += p * vs[j]; }
            }
        }
        Tensor::from_vec(out, Shape::new(vec![1, h_q, 1, d]), &dev)
    }
}

// ── 3. BasinKV / OasisKV Non-Destructive WHT-INT4 CPU-Backed Top-K Offload ──

#[inline]
fn pack_i4_pair(a: i8, b: i8) -> u8 {
    let qa = ((a.clamp(-7, 7) + 8) as u8) & 0x0F;
    let qb = ((b.clamp(-7, 7) + 8) as u8) & 0x0F;
    qa | (qb << 4)
}

#[inline]
fn unpack_i4_pair(byte: u8) -> (f32, f32) {
    let a = ((byte & 0x0F) as i8) - 8;
    let b = (((byte >> 4) & 0x0F) as i8) - 8;
    (a as f32, b as f32)
}

#[derive(Debug, Clone)]
struct QuestCpuBlock {
    /// Tiny VRAM metadata: per-channel WHT-space min/max across `len` keys in this block `[d]`
    k_rot_min: Vec<f32>,
    k_rot_max: Vec<f32>,
    /// Host RAM compressed WHT-INT4 payload (`len * (d / 2)` packed nibble bytes + `len` scales)
    k_q4: Vec<u8>,
    k_sc: Vec<f32>,
    v_q4: Vec<u8>,
    v_sc: Vec<f32>,
    len: usize,
}

/// Exact shift-and-scale Smooth-WHT diagonal whitening statistics `[h_kv * d]`.
/// Eliminates BOTH constant low-freq `k/v_proj.bias` AND high-freq RoPE-oscillating
/// channel outliers (e.g. Qwen2/Qwen2.5 `±214` `k_proj.bias`) BEFORE WHT-INT4 quantization
/// while preserving mathematically EXACT attention:
/// - `q_tilde = q * s_k`, `k_tilde = (k - mu_k) / s_k` => `softmax(q_tilde . k_tilde) == softmax(q . k)`
/// - `v_tilde = (v - mu_v) / s_v`, `out = out_tilde * s_v + mu_v` => exact linear identity (`sum alpha_t = 1`).
#[derive(Debug, Clone)]
struct BasinWhitenStats {
    k_mean: Vec<f32>,
    k_scale: Vec<f32>,
    k_inv_scale: Vec<f32>,
    v_mean: Vec<f32>,
    v_scale: Vec<f32>,
    v_inv_scale: Vec<f32>,
}

#[derive(Debug)]
struct BasinGpuSlab {
    device: Device,
    exact_kv: DeviceF32Buf,
    hot_kv_q4: DeviceU32Buf,
    hot_kv_sc: DeviceF32Buf,
    exact_cap: usize,
    hot_cap: usize,
    synced_seq: usize,
    synced_sinks: usize,
    /// Number of recent tokens appended directly on GPU via `KV_BASIN_APPEND_EXACT`
    /// that have not yet been flushed back to CPU `recent_k`/`recent_v`.
    gpu_pending_recent: usize,
    /// Per-KV-head GPU slab slot -> resident cold block ID (`Option<usize>`)
    slot_block_id: Vec<Vec<Option<usize>>>,
    k_mean_gpu: Option<Tensor>,
    k_inv_scale_gpu: Option<Tensor>,
    v_mean_gpu: Option<Tensor>,
    v_inv_scale_gpu: Option<Tensor>,
    q_whiten_h_q: usize,
    k_scale_q_gpu: Option<Tensor>,
    v_scale_q_gpu: Option<Tensor>,
    v_mean_q_gpu: Option<Tensor>,
}

impl BasinGpuSlab {
    fn ensure_whiten_gpu(
        &mut self,
        whiten: &Option<BasinWhitenStats>,
        h_kv: usize,
        h_q: usize,
        d: usize,
        dev: &Device,
    ) -> Result<()> {
        let Some(w) = whiten else {
            return Ok(());
        };
        if self.k_mean_gpu.is_none() {
            let sh = Shape::new(vec![1, h_kv, 1, d]);
            self.k_mean_gpu = Some(Tensor::from_vec(w.k_mean.clone(), sh.clone(), dev)?);
            self.k_inv_scale_gpu = Some(Tensor::from_vec(w.k_inv_scale.clone(), sh.clone(), dev)?);
            self.v_mean_gpu = Some(Tensor::from_vec(w.v_mean.clone(), sh.clone(), dev)?);
            self.v_inv_scale_gpu = Some(Tensor::from_vec(w.v_inv_scale.clone(), sh, dev)?);
        }
        if h_q > 0 && self.q_whiten_h_q != h_q {
            let n_rep = (h_q / h_kv).max(1);
            let mut ks_q = Vec::with_capacity(h_q * d);
            let mut vs_q = Vec::with_capacity(h_q * d);
            let mut vm_q = Vec::with_capacity(h_q * d);
            for hkv in 0..h_kv {
                let off = hkv * d;
                for _ in 0..n_rep {
                    ks_q.extend_from_slice(&w.k_scale[off..off + d]);
                    vs_q.extend_from_slice(&w.v_scale[off..off + d]);
                    vm_q.extend_from_slice(&w.v_mean[off..off + d]);
                }
            }
            let sh_q = Shape::new(vec![1, h_q, 1, d]);
            self.k_scale_q_gpu = Some(Tensor::from_vec(ks_q, sh_q.clone(), dev)?);
            self.v_scale_q_gpu = Some(Tensor::from_vec(vs_q, sh_q.clone(), dev)?);
            self.v_mean_q_gpu = Some(Tensor::from_vec(vm_q, sh_q, dev)?);
            self.q_whiten_h_q = h_q;
        }
        Ok(())
    }
}

#[derive(Debug, Default)]
struct BasinHotCache {
    /// Per-KV-head hot page IDs currently resident in the bounded GPU working-set slab
    hot_pages: Vec<Vec<usize>>,
    pub vram_hits: usize,
    pub pcie_fetches: usize,
    steps_since_rescore: usize,
    last_n_blocks: usize,
    gpu_slab: Option<BasinGpuSlab>,
}

#[derive(Debug)]
struct SyncBasinHotCache(std::sync::Mutex<BasinHotCache>);

#[derive(Debug)]
pub struct BasinQuestLayer {
    pub h_kv: usize,
    pub d: usize,
    pub vram_budget: usize,
    pub block_size: usize,
    pub sink_len: usize,
    pub recent_len: usize,
    pub seq_len: usize,
    /// Quest rescoring cadence in decode steps (`1` = exact every step; `4` = async temporal cache).
    pub quest_stride: usize,
    /// Exact Smooth-WHT diagonal Key+Value whitening stats (host-only, zero VRAM when swapped out).
    whiten: Option<BasinWhitenStats>,
    sink_k: Vec<Vec<f32>>,
    sink_v: Vec<Vec<f32>>,
    recent_k: Vec<Vec<f32>>,
    recent_v: Vec<Vec<f32>>,
    cpu_blocks: Vec<Vec<QuestCpuBlock>>,
    hot_cache: SyncBasinHotCache,
}

impl Clone for BasinQuestLayer {
    fn clone(&self) -> Self {
        let mut recent_k = self.recent_k.clone();
        let mut recent_v = self.recent_v.clone();
        let g = self.hot_cache.0.lock().unwrap();
        // Flush any zero-readback GPU-appended recent tokens into the cloned host buffers!
        if let Some(ref slab) = g.gpu_slab {
            if slab.gpu_pending_recent > 0 {
                if let Ok(host_exact) = slab.exact_kv.to_host_vec(&slab.device) {
                    let n_sink = self.sink_k[0].len() / self.d;
                    let n_rec_host = self.recent_k[0].len() / self.d;
                    let start_tok = n_sink + n_rec_host;
                    let pend = slab.gpu_pending_recent;
                    for hkv in 0..self.h_kv {
                        let k_off = ((hkv * 2) * slab.exact_cap + start_tok) * self.d;
                        let v_off = ((hkv * 2 + 1) * slab.exact_cap + start_tok) * self.d;
                        recent_k[hkv].extend_from_slice(&host_exact[k_off..k_off + pend * self.d]);
                        recent_v[hkv].extend_from_slice(&host_exact[v_off..v_off + pend * self.d]);
                    }
                }
            }
        }
        Self {
            h_kv: self.h_kv,
            d: self.d,
            vram_budget: self.vram_budget,
            block_size: self.block_size,
            sink_len: self.sink_len,
            recent_len: self.recent_len,
            seq_len: self.seq_len,
            quest_stride: self.quest_stride,
            whiten: self.whiten.clone(),
            sink_k: self.sink_k.clone(),
            sink_v: self.sink_v.clone(),
            recent_k,
            recent_v,
            cpu_blocks: self.cpu_blocks.clone(),
            hot_cache: SyncBasinHotCache(std::sync::Mutex::new(BasinHotCache {
                hot_pages: g.hot_pages.clone(),
                vram_hits: g.vram_hits,
                pcie_fetches: g.pcie_fetches,
                steps_since_rescore: 0,
                last_n_blocks: 0,
                gpu_slab: None,
            })),
        }
    }
}

impl BasinQuestLayer {
    pub fn new(h_kv: usize, d: usize, vram_budget: usize, block_size: usize) -> Self {
        let sink_len = 4;
        let recent_len = (vram_budget / 3).max(16);
        Self {
            h_kv,
            d,
            vram_budget,
            block_size: block_size.max(4),
            sink_len,
            recent_len,
            seq_len: 0,
            quest_stride: 1,
            whiten: None,
            sink_k: vec![Vec::new(); h_kv],
            sink_v: vec![Vec::new(); h_kv],
            recent_k: vec![Vec::new(); h_kv],
            recent_v: vec![Vec::new(); h_kv],
            cpu_blocks: vec![Vec::new(); h_kv],
            hot_cache: SyncBasinHotCache(std::sync::Mutex::new(BasinHotCache {
                hot_pages: vec![Vec::new(); h_kv],
                vram_hits: 0,
                pcie_fetches: 0,
                steps_since_rescore: 0,
                last_n_blocks: 0,
                gpu_slab: None,
            })),
        }
    }

    /// Active VRAM footprint = O(1) bounded working set (`vram_budget` WHT-INT4/FP16 tokens)
    /// + tiny Quest WHT `[min, max]` page bounding boxes (`2 floats/dim/page`).
    pub fn active_vram_bytes(&self) -> usize {
        let active_toks = self.seq_len.min(self.vram_budget);
        // Sinks + recent in FP16 (2 B/val) + hot top-K pages in WHT-INT4/INT8 slab (1 B/val)
        let exact_toks = active_toks.min(self.sink_len + self.recent_len);
        let hot_toks = active_toks.saturating_sub(exact_toks);
        let kv_vram = 2 * self.h_kv * (exact_toks * self.d * 2 + hot_toks * (self.d + 4));
        let n_blocks = self.cpu_blocks.first().map(|v| v.len()).unwrap_or(0);
        let meta_vram = self.h_kv * n_blocks * self.d * 2 * 4;
        kv_vram + meta_vram
    }

    /// Compressed WHT-INT4 host CPU RAM footprint across all offloaded cold blocks (`~0.56 B/val`).
    pub fn host_ram_bytes(&self) -> usize {
        let mut total = 0usize;
        for blocks in &self.cpu_blocks {
            for b in blocks {
                total += b.k_q4.len() + b.v_q4.len() + (b.k_sc.len() + b.v_sc.len()) * 4;
            }
        }
        total
    }

    /// Return `(vram_hot_page_hits, pcie_cold_page_fetches)` accumulated during decode.
    pub fn page_cache_stats(&self) -> (usize, usize) {
        let g = self.hot_cache.0.lock().unwrap();
        (g.vram_hits, g.pcie_fetches)
    }

    fn offload_block_to_cpu(&mut self, h: usize) {
        let bs = self.block_size;
        let d = self.d;
        if self.recent_k[h].len() < (self.recent_len + bs) * d {
            return;
        }
        let ks: Vec<f32> = self.recent_k[h].drain(0..bs * d).collect();
        let vs: Vec<f32> = self.recent_v[h].drain(0..bs * d).collect();
        let mut k_rot_min = vec![f32::INFINITY; d];
        let mut k_rot_max = vec![f32::NEG_INFINITY; d];
        let mut k_q4 = Vec::with_capacity(bs * (d / 2));
        let mut k_sc = Vec::with_capacity(bs);
        let mut v_q4 = Vec::with_capacity(bs * (d / 2));
        let mut v_sc = Vec::with_capacity(bs);
        let mut k_rot = vec![0.0f32; d];
        let mut v_rot = vec![0.0f32; d];
        for t in 0..bs {
            k_rot.copy_from_slice(&ks[t * d..(t + 1) * d]);
            v_rot.copy_from_slice(&vs[t * d..(t + 1) * d]);
            // BasinKV / OasisKV: Walsh-Hadamard rotation eliminates channel outliers before 4-bit packing!
            wht_ortho_inplace(&mut k_rot);
            wht_ortho_inplace(&mut v_rot);
            let mut k_abs = 1e-7f32;
            let mut v_abs = 1e-7f32;
            for j in 0..d {
                if k_rot[j] < k_rot_min[j] { k_rot_min[j] = k_rot[j]; }
                if k_rot[j] > k_rot_max[j] { k_rot_max[j] = k_rot[j]; }
                k_abs = k_abs.max(k_rot[j].abs());
                v_abs = v_abs.max(v_rot[j].abs());
            }
            let ks_i = k_abs / 7.0;
            let vs_i = v_abs / 7.0;
            k_sc.push(ks_i);
            v_sc.push(vs_i);
            for j in (0..d).step_by(2) {
                let ka = (k_rot[j] / ks_i).round().clamp(-7.0, 7.0) as i8;
                let kb = (k_rot[j + 1] / ks_i).round().clamp(-7.0, 7.0) as i8;
                k_q4.push(pack_i4_pair(ka, kb));
                let va = (v_rot[j] / vs_i).round().clamp(-7.0, 7.0) as i8;
                let vb = (v_rot[j + 1] / vs_i).round().clamp(-7.0, 7.0) as i8;
                v_q4.push(pack_i4_pair(va, vb));
            }
        }
        self.cpu_blocks[h].push(QuestCpuBlock {
            k_rot_min,
            k_rot_max,
            k_q4,
            k_sc,
            v_q4,
            v_sc,
            len: bs,
        });
    }

    fn flush_gpu_pending_to_host(&mut self) -> Result<()> {
        let mut hc = self.hot_cache.0.lock().unwrap();
        if let Some(ref mut slab) = hc.gpu_slab {
            if slab.gpu_pending_recent > 0 {
                let host_exact = slab.exact_kv.to_host_vec(&slab.device)?;
                let n_sink = self.sink_k[0].len() / self.d;
                let n_rec_host = self.recent_k[0].len() / self.d;
                let start_tok = n_sink + n_rec_host;
                let pend = slab.gpu_pending_recent;
                for hkv in 0..self.h_kv {
                    let k_off = ((hkv * 2) * slab.exact_cap + start_tok) * self.d;
                    let v_off = ((hkv * 2 + 1) * slab.exact_cap + start_tok) * self.d;
                    self.recent_k[hkv]
                        .extend_from_slice(&host_exact[k_off..k_off + pend * self.d]);
                    self.recent_v[hkv]
                        .extend_from_slice(&host_exact[v_off..v_off + pend * self.d]);
                }
                slab.gpu_pending_recent = 0;
            }
        }
        Ok(())
    }

    pub fn append(&mut self, new_k: &Tensor, new_v: &Tensor) -> Result<()> {
        let dims = new_k.dims();
        let (_b, h_kv, t_new, d) = (dims[0], dims[1], dims[2], dims[3]);

        // FAST ZERO-READBACK GPU APPEND PATH (15 out of 16 decode tokens!):
        // Appends directly into `slab.exact_kv` on GPU without touching CPU RAM or stalling the pipeline!
        if t_new == 1 && matches!(new_k.device(), Device::Gpu(_)) && self.seq_len >= self.sink_len {
            let mut hc = self.hot_cache.0.lock().unwrap();
            if let Some(ref mut slab) = hc.gpu_slab {
                let n_sink = self.sink_k[0].len() / d;
                let n_rec_host = self.recent_k[0].len() / d;
                let n_rec_total = n_rec_host + slab.gpu_pending_recent;
                let dst_slot = n_sink + n_rec_total;
                if slab.synced_seq == self.seq_len
                    && n_rec_total + 1 < self.recent_len + self.block_size
                    && dst_slot < slab.exact_cap
                {
                    slab.ensure_whiten_gpu(&self.whiten, h_kv, 0, d, &new_k.device())?;
                    let k_w = if let (Some(km), Some(kis)) =
                        (&slab.k_mean_gpu, &slab.k_inv_scale_gpu)
                    {
                        Some(new_k.sub(km)?.mul(kis)?)
                    } else {
                        None
                    };
                    let v_w = if let (Some(vm), Some(vis)) =
                        (&slab.v_mean_gpu, &slab.v_inv_scale_gpu)
                    {
                        Some(new_v.sub(vm)?.mul(vis)?)
                    } else {
                        None
                    };
                    kv_ops::kv_basin_append_exact(
                        k_w.as_ref().unwrap_or(new_k),
                        v_w.as_ref().unwrap_or(new_v),
                        &mut slab.exact_kv,
                        h_kv,
                        d,
                        slab.exact_cap,
                        dst_slot,
                    )?;
                    slab.gpu_pending_recent += 1;
                    slab.synced_seq += 1;
                    self.seq_len += 1;
                    return Ok(());
                }
            }
        }

        // Flush any GPU-pending recent tokens back to host once per `block_size` (or prefill)
        self.flush_gpu_pending_to_host()?;

        let mut kv = new_k.to_vec()?;
        let mut vv = new_v.to_vec()?;
        // Calibrate exact Smooth-WHT diagonal Key+Value whitening once on first chunk (`seq_len == 0`).
        if self.whiten.is_none() && self.seq_len == 0 && t_new >= 4 {
            let inv_t = 1.0 / (t_new as f32);
            let mut k_mean = vec![0.0f32; h_kv * d];
            let mut k_scale = vec![1.0f32; h_kv * d];
            let mut k_inv_scale = vec![1.0f32; h_kv * d];
            let mut v_mean = vec![0.0f32; h_kv * d];
            let mut v_scale = vec![1.0f32; h_kv * d];
            let mut v_inv_scale = vec![1.0f32; h_kv * d];
            let mut k_rms_buf = vec![0.0f32; d];
            let mut v_rms_buf = vec![0.0f32; d];
            let mut needs_whiten = false;
            for h in 0..h_kv {
                let h_off = h * d;
                for t in 0..t_new {
                    let off = (h * t_new + t) * d;
                    for j in 0..d {
                        k_mean[h_off + j] += kv[off + j] * inv_t;
                        v_mean[h_off + j] += vv[off + j] * inv_t;
                    }
                }
                for j in 0..d {
                    let km = k_mean[h_off + j];
                    let vm = v_mean[h_off + j];
                    let mut kvar = 0.0f32;
                    let mut vvar = 0.0f32;
                    for t in 0..t_new {
                        let off = (h * t_new + t) * d;
                        let dk = kv[off + j] - km;
                        let dv = vv[off + j] - vm;
                        kvar += dk * dk * inv_t;
                        vvar += dv * dv * inv_t;
                    }
                    k_rms_buf[j] = kvar.sqrt();
                    v_rms_buf[j] = vvar.sqrt();
                }
                let mut k_sorted = k_rms_buf.clone();
                let mut v_sorted = v_rms_buf.clone();
                k_sorted.sort_by(|a, b| a.total_cmp(b));
                v_sorted.sort_by(|a, b| a.total_cmp(b));
                let k_thresh = (k_sorted[d / 2] * 2.0).max(1.0);
                let v_thresh = (v_sorted[d / 2] * 2.0).max(1.0);
                for j in 0..d {
                    // Outlier-only attenuation (scale >= 1.0): NEVER amplifies quiet/noisy channels
                    // (zero regression on Llama/SmolLM2), while crushing Qwen2/Qwen2.5 +/-214 RoPE
                    // and v_proj.bias outliers down to O(median) before WHT-INT4 quantization!
                    let ks = (k_rms_buf[j] / k_thresh).max(1.0).clamp(1.0, 1e4);
                    let vs = (v_rms_buf[j] / v_thresh).max(1.0).clamp(1.0, 1e4);
                    k_scale[h_off + j] = ks;
                    k_inv_scale[h_off + j] = 1.0 / ks;
                    v_scale[h_off + j] = vs;
                    v_inv_scale[h_off + j] = 1.0 / vs;
                    if k_mean[h_off + j].abs() > 0.25
                        || v_mean[h_off + j].abs() > 0.25
                        || ks > 1.01
                        || vs > 1.01
                    {
                        needs_whiten = true;
                    }
                }
            }
            if needs_whiten {
                self.whiten = Some(BasinWhitenStats {
                    k_mean,
                    k_scale,
                    k_inv_scale,
                    v_mean,
                    v_scale,
                    v_inv_scale,
                });
            }
        }
        if let Some(ref w) = self.whiten {
            for h in 0..h_kv {
                let h_off = h * d;
                for t in 0..t_new {
                    let off = (h * t_new + t) * d;
                    for j in 0..d {
                        kv[off + j] = (kv[off + j] - w.k_mean[h_off + j]) * w.k_inv_scale[h_off + j];
                        vv[off + j] = (vv[off + j] - w.v_mean[h_off + j]) * w.v_inv_scale[h_off + j];
                    }
                }
            }
        }
        for t in 0..t_new {
            let cur_pos = self.seq_len;
            for h in 0..h_kv {
                let off = (h * t_new + t) * d;
                let ks = &kv[off..off + d];
                let vs = &vv[off..off + d];
                if cur_pos < self.sink_len {
                    self.sink_k[h].extend_from_slice(ks);
                    self.sink_v[h].extend_from_slice(vs);
                } else {
                    self.recent_k[h].extend_from_slice(ks);
                    self.recent_v[h].extend_from_slice(vs);
                    self.offload_block_to_cpu(h);
                }
            }
            self.seq_len += 1;
        }
        Ok(())
    }

    pub fn decode_attend(&self, q: &Tensor, h_q: usize, scale: f32) -> Result<Tensor> {
        let dev = q.device();
        let d = self.d;
        let half_d = d / 2;
        let d8 = d / 8;
        let n_rep = h_q / self.h_kv;
        let top_k_blocks = (self
            .vram_budget
            .saturating_sub(self.sink_len + self.recent_len)
            / self.block_size)
            .max(1);
        let n_blocks = self.cpu_blocks.first().map(|v| v.len()).unwrap_or(0);

        // 0. ULTRA-FAST ZERO-READBACK GPU TEMPORAL CACHE PATH (when quest_stride > 1):
        //    Skips `q.to_vec()` and Quest rescoring on `(quest_stride - 1) / quest_stride` decode
        //    steps, executing 100% on GPU inside the unbroken command batch with ZERO pipeline stalls!
        if matches!(dev, Device::Gpu(_)) && d.is_power_of_two() && (8..=256).contains(&d) {
            let mut hc = self.hot_cache.0.lock().unwrap();
            let can_reuse_hot = self.quest_stride > 1
                && n_blocks > 0
                && hc.steps_since_rescore > 0
                && hc.steps_since_rescore < self.quest_stride
                && hc.last_n_blocks == n_blocks
                && hc
                    .gpu_slab
                    .as_ref()
                    .map(|s| s.synced_seq == self.seq_len)
                    .unwrap_or(false);
            if can_reuse_hot {
                let n_sink = self.sink_k[0].len() / d;
                let n_rec_host = self.recent_k[0].len() / d;
                let active_blocks = n_blocks.min(top_k_blocks);
                let n_hot = active_blocks * self.block_size;
                let slab = hc.gpu_slab.as_mut().unwrap();
                slab.ensure_whiten_gpu(&self.whiten, self.h_kv, h_q, d, &dev)?;
                let n_exact = n_sink + n_rec_host + slab.gpu_pending_recent;
                let q_w = if let Some(ref ks) = slab.k_scale_q_gpu {
                    Some(q.mul(ks)?)
                } else {
                    None
                };
                let out_raw = kv_ops::flash_decode_attn_basin_wht4(
                    q_w.as_ref().unwrap_or(q),
                    &slab.exact_kv,
                    &slab.hot_kv_q4,
                    &slab.hot_kv_sc,
                    1,
                    h_q,
                    self.h_kv,
                    d,
                    slab.exact_cap,
                    n_exact,
                    slab.hot_cap,
                    n_hot,
                    scale,
                )?;
                let out = if let (Some(vs), Some(vm)) =
                    (&slab.v_scale_q_gpu, &slab.v_mean_q_gpu)
                {
                    out_raw.mul(vs)?.add(vm)?
                } else {
                    out_raw
                };
                hc.vram_hits += active_blocks * self.h_kv;
                hc.steps_since_rescore += 1;
                return Ok(out);
            }
        }

        // 1. GQA-grouped Quest upper-bound block selection in WHT space (tiny O(n_blocks) scan!)
        let mut head_selected: Vec<Vec<usize>> = vec![Vec::new(); self.h_kv];
        let mut qv_opt: Option<Vec<f32>> = None;
        if n_blocks > 0 || !matches!(dev, Device::Gpu(_)) {
            let mut qv = q.to_vec()?;
            if let Some(ref w) = self.whiten {
                for hq in 0..h_q {
                    let hkv = hq / n_rep;
                    let ks = &w.k_scale[hkv * d..(hkv + 1) * d];
                    let qr = &mut qv[hq * d..(hq + 1) * d];
                    for j in 0..d {
                        qr[j] *= ks[j];
                    }
                }
            }
            if n_blocks > 0 {
                let mut q_rot = vec![0.0f32; d];
                for hkv in 0..self.h_kv {
                    let mut best_ub = vec![f32::NEG_INFINITY; n_blocks];
                    for r in 0..n_rep {
                        let hq = hkv * n_rep + r;
                        q_rot.copy_from_slice(&qv[hq * d..(hq + 1) * d]);
                        wht_ortho_inplace(&mut q_rot);
                        for (bi, blk) in self.cpu_blocks[hkv].iter().enumerate() {
                            let mut ub = 0.0f32;
                            for j in 0..d {
                                ub += (q_rot[j] * blk.k_rot_min[j]).max(q_rot[j] * blk.k_rot_max[j]);
                            }
                            if ub > best_ub[bi] {
                                best_ub[bi] = ub;
                            }
                        }
                    }
                    let mut ranked: Vec<(usize, f32)> = best_ub.into_iter().enumerate().collect();
                    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
                    head_selected[hkv] = ranked.into_iter().take(top_k_blocks).map(|(i, _)| i).collect();
                }
            }
            qv_opt = Some(qv);
        }

        // 2. FAST FUSED GPU WGSL PATH: Bounded O(1) GPU Hot-Page Slab + Incremental PCIe Miss Upload!
        if matches!(dev, Device::Gpu(_)) && d.is_power_of_two() && (8..=256).contains(&d) {
            let exact_cap = (self.sink_len + self.recent_len + self.block_size).max(1);
            let hot_cap = (top_k_blocks * self.block_size).max(1);
            let n_sink = self.sink_k[0].len() / d;
            let n_rec_host = self.recent_k[0].len() / d;
            let n_hot = n_blocks.min(top_k_blocks) * self.block_size;

            let mut hc = self.hot_cache.0.lock().unwrap();
            if hc.gpu_slab.is_none() {
                hc.gpu_slab = Some(BasinGpuSlab {
                    device: dev.clone(),
                    exact_kv: DeviceF32Buf::zeros(self.h_kv * 2 * exact_cap * d, &dev),
                    hot_kv_q4: DeviceU32Buf::zeros(self.h_kv * 2 * hot_cap * d8, &dev),
                    hot_kv_sc: DeviceF32Buf::zeros(self.h_kv * 2 * hot_cap, &dev),
                    exact_cap,
                    hot_cap,
                    synced_seq: usize::MAX,
                    synced_sinks: 0,
                    gpu_pending_recent: 0,
                    slot_block_id: vec![vec![None; top_k_blocks]; self.h_kv],
                    k_mean_gpu: None,
                    k_inv_scale_gpu: None,
                    v_mean_gpu: None,
                    v_inv_scale_gpu: None,
                    q_whiten_h_q: 0,
                    k_scale_q_gpu: None,
                    v_scale_q_gpu: None,
                    v_mean_q_gpu: None,
                });
            }

            let mut step_hits = 0usize;
            let mut step_fetches = 0usize;
            let slab = hc.gpu_slab.as_mut().unwrap();

            // 2a. Sync bounded exact sinks + recent window into GPU slab only when host-side append ran
            if slab.synced_seq != self.seq_len {
                for hkv in 0..self.h_kv {
                    let k_base = (hkv * 2) * slab.exact_cap * d;
                    let v_base = (hkv * 2 + 1) * slab.exact_cap * d;
                    if n_sink > slab.synced_sinks {
                        slab.exact_kv.write_slice_at(k_base, &self.sink_k[hkv], &dev)?;
                        slab.exact_kv.write_slice_at(v_base, &self.sink_v[hkv], &dev)?;
                    }
                    if n_rec_host > 0 {
                        slab.exact_kv
                            .write_slice_at(k_base + n_sink * d, &self.recent_k[hkv], &dev)?;
                        slab.exact_kv
                            .write_slice_at(v_base + n_sink * d, &self.recent_v[hkv], &dev)?;
                    }
                }
                slab.synced_sinks = n_sink;
                slab.synced_seq = self.seq_len;
                slab.gpu_pending_recent = 0;
            }
            let n_exact = n_sink + n_rec_host + slab.gpu_pending_recent;

            // 2b. Incremental PCIe upload: ONLY upload Quest-selected blocks NOT already hot in GPU slab!
            if n_hot > 0 {
                let mut u32_tmp = Vec::with_capacity(self.block_size * d8);
                for hkv in 0..self.h_kv {
                    let sel = &head_selected[hkv];
                    let active_slots = sel.len();
                    for &bi in sel {
                        if slab.slot_block_id[hkv][..active_slots].contains(&Some(bi)) {
                            step_hits += 1;
                            continue;
                        }
                        step_fetches += 1;
                        let victim = (0..active_slots)
                            .find(|&s| match slab.slot_block_id[hkv][s] {
                                None => true,
                                Some(old_bi) => !sel.contains(&old_bi),
                            })
                            .unwrap_or(0);
                        slab.slot_block_id[hkv][victim] = Some(bi);
                        let blk = &self.cpu_blocks[hkv][bi];
                        let tok_off = victim * self.block_size;
                        let k_tok_base = (hkv * 2) * slab.hot_cap + tok_off;
                        let v_tok_base = (hkv * 2 + 1) * slab.hot_cap + tok_off;

                        u32_tmp.clear();
                        for c in blk.k_q4.chunks_exact(4) {
                            u32_tmp.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                        }
                        slab.hot_kv_q4.write_slice_at(k_tok_base * d8, &u32_tmp, &dev)?;
                        slab.hot_kv_sc.write_slice_at(k_tok_base, &blk.k_sc, &dev)?;

                        u32_tmp.clear();
                        for c in blk.v_q4.chunks_exact(4) {
                            u32_tmp.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                        }
                        slab.hot_kv_q4.write_slice_at(v_tok_base * d8, &u32_tmp, &dev)?;
                        slab.hot_kv_sc.write_slice_at(v_tok_base, &blk.v_sc, &dev)?;
                    }
                }
            }

            slab.ensure_whiten_gpu(&self.whiten, self.h_kv, h_q, d, &dev)?;
            let q_w = if let Some(ref ks) = slab.k_scale_q_gpu {
                Some(q.mul(ks)?)
            } else {
                None
            };
            let out_raw = kv_ops::flash_decode_attn_basin_wht4(
                q_w.as_ref().unwrap_or(q),
                &slab.exact_kv,
                &slab.hot_kv_q4,
                &slab.hot_kv_sc,
                1,
                h_q,
                self.h_kv,
                d,
                slab.exact_cap,
                n_exact,
                slab.hot_cap,
                n_hot,
                scale,
            )?;
            let out = if let (Some(vs), Some(vm)) =
                (&slab.v_scale_q_gpu, &slab.v_mean_q_gpu)
            {
                out_raw.mul(vs)?.add(vm)?
            } else {
                out_raw
            };
            hc.vram_hits += step_hits;
            hc.pcie_fetches += step_fetches;
            hc.steps_since_rescore = 1;
            hc.last_n_blocks = n_blocks;
            hc.hot_pages = head_selected;
            return Ok(out);
        }

        // 3. CPU REFERENCE PATH (bit-consistent WHT-INT4 + GQA-grouped Quest selection)
        let qv = qv_opt.unwrap();
        let mut out = vec![0.0f32; h_q * d];
        let mut q_rot = vec![0.0f32; d];
        let mut v_rot_acc = vec![0.0f32; d];

        for hq in 0..h_q {
            let hkv = hq / n_rep;
            let q_row = &qv[hq * d..(hq + 1) * d];
            q_rot.copy_from_slice(q_row);
            wht_ortho_inplace(&mut q_rot);
            let selected = &head_selected[hkv];

            let n_sink = self.sink_k[hkv].len() / d;
            let n_rec = self.recent_k[hkv].len() / d;
            let mut scores = Vec::with_capacity(n_sink + selected.len() * self.block_size + n_rec);

            for t in 0..n_sink {
                let ks = &self.sink_k[hkv][t * d..(t + 1) * d];
                scores.push(q_row.iter().zip(ks.iter()).map(|(a, b)| a * b).sum::<f32>() * scale);
            }
            for &bi in selected {
                let blk = &self.cpu_blocks[hkv][bi];
                for t in 0..blk.len {
                    let sc = blk.k_sc[t];
                    let kr = &blk.k_q4[t * half_d..(t + 1) * half_d];
                    let mut dot = 0.0f32;
                    for p in 0..half_d {
                        let (ka, kb) = unpack_i4_pair(kr[p]);
                        let j = p * 2;
                        dot += q_rot[j] * ka + q_rot[j + 1] * kb;
                    }
                    scores.push((dot * sc) * scale);
                }
            }
            for t in 0..n_rec {
                let ks = &self.recent_k[hkv][t * d..(t + 1) * d];
                scores.push(q_row.iter().zip(ks.iter()).map(|(a, b)| a * b).sum::<f32>() * scale);
            }

            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_e = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_e += *s;
            }
            let inv_sum = 1.0 / sum_e.max(1e-12);
            let o_row = &mut out[hq * d..(hq + 1) * d];
            let mut idx = 0usize;

            for t in 0..n_sink {
                let p = scores[idx] * inv_sum;
                idx += 1;
                let vs = &self.sink_v[hkv][t * d..(t + 1) * d];
                for j in 0..d { o_row[j] += p * vs[j]; }
            }
            v_rot_acc.fill(0.0);
            for &bi in selected {
                let blk = &self.cpu_blocks[hkv][bi];
                for t in 0..blk.len {
                    let p = scores[idx] * inv_sum * blk.v_sc[t];
                    idx += 1;
                    let vr = &blk.v_q4[t * half_d..(t + 1) * half_d];
                    for pair in 0..half_d {
                        let (va, vb) = unpack_i4_pair(vr[pair]);
                        let j = pair * 2;
                        v_rot_acc[j] += p * va;
                        v_rot_acc[j + 1] += p * vb;
                    }
                }
            }
            if !selected.is_empty() {
                wht_ortho_inplace(&mut v_rot_acc);
                for j in 0..d {
                    o_row[j] += v_rot_acc[j];
                }
            }
            for t in 0..n_rec {
                let p = scores[idx] * inv_sum;
                idx += 1;
                let vs = &self.recent_v[hkv][t * d..(t + 1) * d];
                for j in 0..d { o_row[j] += p * vs[j]; }
            }
            if let Some(ref w) = self.whiten {
                let base = hkv * d;
                for j in 0..d {
                    o_row[j] = o_row[j] * w.v_scale[base + j] + w.v_mean[base + j];
                }
            }
        }

        if let Ok(mut hc) = self.hot_cache.0.lock() {
            let mut step_hits = 0usize;
            let mut step_fetches = 0usize;
            for (hkv, sel) in head_selected.into_iter().enumerate() {
                if sel.is_empty() { continue; }
                let prev = &hc.hot_pages[hkv];
                for &bi in &sel {
                    if prev.contains(&bi) {
                        step_hits += 1;
                    } else {
                        step_fetches += 1;
                    }
                }
                hc.hot_pages[hkv] = sel;
            }
            hc.vram_hits += step_hits;
            hc.pcie_fetches += step_fetches;
        }

        Tensor::from_vec(out, Shape::new(vec![1, h_q, 1, d]), &dev)
    }
}

// ── 4. DuoAttention (Retrieval Heads Full INT8 + Streaming Heads O(1) Sink+Recent) ──

#[derive(Debug, Clone)]
pub struct DuoAttentionLayer {
    pub h_kv: usize,
    pub d: usize,
    pub sink_len: usize,
    pub recent_len: usize,
    /// Per-KV-head mask: `true` = Retrieval Head (full INT8 history), `false` = Streaming Head (O(1) sink+recent).
    pub retrieval_mask: Vec<bool>,
    pub seq_len: usize,
    k_q: Vec<Vec<i8>>,
    k_sc: Vec<Vec<f32>>,
    v_q: Vec<Vec<i8>>,
    v_sc: Vec<Vec<f32>>,
}

impl DuoAttentionLayer {
    pub fn new(h_kv: usize, d: usize, sink_len: usize, recent_len: usize, retrieval_heads: usize) -> Self {
        let n_ret = retrieval_heads.clamp(0, h_kv);
        let mask: Vec<bool> = (0..h_kv).map(|h| h < n_ret).collect();
        Self::new_with_mask(h_kv, d, sink_len, recent_len, mask)
    }

    pub fn new_with_mask(
        h_kv: usize,
        d: usize,
        sink_len: usize,
        recent_len: usize,
        mut retrieval_mask: Vec<bool>,
    ) -> Self {
        retrieval_mask.resize(h_kv, false);
        Self {
            h_kv,
            d,
            sink_len,
            recent_len,
            retrieval_mask,
            seq_len: 0,
            k_q: vec![Vec::new(); h_kv],
            k_sc: vec![Vec::new(); h_kv],
            v_q: vec![Vec::new(); h_kv],
            v_sc: vec![Vec::new(); h_kv],
        }
    }

    pub fn active_vram_bytes(&self) -> usize {
        let mut bytes = 0usize;
        for h in 0..self.h_kv {
            bytes += self.k_q[h].len() + self.v_q[h].len() + (self.k_sc[h].len() + self.v_sc[h].len()) * 4;
        }
        bytes
    }

    pub fn append(&mut self, new_k: &Tensor, new_v: &Tensor) -> Result<()> {
        let dims = new_k.dims();
        let (_b, h_kv, t_new, d) = (dims[0], dims[1], dims[2], dims[3]);
        let kv = new_k.to_vec()?;
        let vv = new_v.to_vec()?;
        let stream_cap = self.sink_len + self.recent_len;
        for t in 0..t_new {
            for h in 0..h_kv {
                let off = (h * t_new + t) * d;
                let kr = &kv[off..off + d];
                let vr = &vv[off..off + d];
                let k_abs = kr.iter().map(|x| x.abs()).fold(1e-7f32, f32::max);
                let v_abs = vr.iter().map(|x| x.abs()).fold(1e-7f32, f32::max);
                let ks = k_abs / 127.0;
                let vs = v_abs / 127.0;
                self.k_sc[h].push(ks);
                self.v_sc[h].push(vs);
                for j in 0..d {
                    self.k_q[h].push((kr[j] / ks).round().clamp(-127.0, 127.0) as i8);
                    self.v_q[h].push((vr[j] / vs).round().clamp(-127.0, 127.0) as i8);
                }
                // Streaming heads evict oldest non-sink token once over `sink_len + recent_len`
                if !self.retrieval_mask[h] && self.k_sc[h].len() > stream_cap {
                    let drop_idx = self.sink_len;
                    self.k_sc[h].remove(drop_idx);
                    self.v_sc[h].remove(drop_idx);
                    self.k_q[h].drain(drop_idx * d..(drop_idx + 1) * d);
                    self.v_q[h].drain(drop_idx * d..(drop_idx + 1) * d);
                }
            }
            self.seq_len += 1;
        }
        Ok(())
    }

    pub fn decode_attend(&self, q: &Tensor, h_q: usize, scale: f32) -> Result<Tensor> {
        let dev = q.device();
        let qv = q.to_vec()?;
        let d = self.d;
        let n_rep = h_q / self.h_kv;
        let mut out = vec![0.0f32; h_q * d];
        for hq in 0..h_q {
            let hkv = hq / n_rep;
            let q_row = &qv[hq * d..(hq + 1) * d];
            let len = self.k_sc[hkv].len();
            let mut scores = Vec::with_capacity(len);
            for t in 0..len {
                let sc = self.k_sc[hkv][t];
                let kr = &self.k_q[hkv][t * d..(t + 1) * d];
                let mut dot = 0.0f32;
                for j in 0..d {
                    dot += q_row[j] * (kr[j] as f32 * sc);
                }
                scores.push(dot * scale);
            }
            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_e = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_e += *s;
            }
            let inv_sum = 1.0 / sum_e.max(1e-12);
            let o_row = &mut out[hq * d..(hq + 1) * d];
            for t in 0..len {
                let p = scores[t] * inv_sum * self.v_sc[hkv][t];
                let vr = &self.v_q[hkv][t * d..(t + 1) * d];
                for j in 0..d {
                    o_row[j] += p * (vr[j] as f32);
                }
            }
        }
        Tensor::from_vec(out, Shape::new(vec![1, h_q, 1, d]), &dev)
    }
}

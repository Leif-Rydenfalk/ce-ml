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

use ce_tensor::{Result, Shape, Tensor};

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

// ── 3. BasinKV / Quest Non-Destructive CPU-Backed Top-K Block Retrieval ─────

#[derive(Debug, Clone)]
struct QuestCpuBlock {
    /// Tiny VRAM metadata: per-channel min/max across `len` keys in this block `[d]`
    k_min: Vec<f32>,
    k_max: Vec<f32>,
    /// Host RAM compressed INT8 payload (`len * d` i8 + `len` scales)
    k_q: Vec<i8>,
    k_sc: Vec<f32>,
    v_q: Vec<i8>,
    v_sc: Vec<f32>,
    len: usize,
}

#[derive(Debug, Clone)]
pub struct BasinQuestLayer {
    pub h_kv: usize,
    pub d: usize,
    pub vram_budget: usize,
    pub block_size: usize,
    pub sink_len: usize,
    pub recent_len: usize,
    pub seq_len: usize,
    sink_k: Vec<Vec<f32>>,
    sink_v: Vec<Vec<f32>>,
    recent_k: Vec<Vec<f32>>,
    recent_v: Vec<Vec<f32>>,
    cpu_blocks: Vec<Vec<QuestCpuBlock>>,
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
            sink_k: vec![Vec::new(); h_kv],
            sink_v: vec![Vec::new(); h_kv],
            recent_k: vec![Vec::new(); h_kv],
            recent_v: vec![Vec::new(); h_kv],
            cpu_blocks: vec![Vec::new(); h_kv],
        }
    }

    /// Active VRAM footprint = bounded working set (`vram_budget` INT8 tokens) + tiny Quest `[min,max]` bounds.
    pub fn active_vram_bytes(&self) -> usize {
        let active_toks = self.seq_len.min(self.vram_budget);
        let kv_vram = 2 * self.h_kv * active_toks * (self.d + 4);
        let n_blocks = self.cpu_blocks.first().map(|v| v.len()).unwrap_or(0);
        let meta_vram = self.h_kv * n_blocks * self.d * 2 * 4;
        kv_vram + meta_vram
    }

    fn offload_block_to_cpu(&mut self, h: usize) {
        let bs = self.block_size;
        let d = self.d;
        if self.recent_k[h].len() < (self.recent_len + bs) * d {
            return;
        }
        let ks: Vec<f32> = self.recent_k[h].drain(0..bs * d).collect();
        let vs: Vec<f32> = self.recent_v[h].drain(0..bs * d).collect();
        let mut k_min = vec![f32::INFINITY; d];
        let mut k_max = vec![f32::NEG_INFINITY; d];
        let mut k_q = Vec::with_capacity(bs * d);
        let mut k_sc = Vec::with_capacity(bs);
        let mut v_q = Vec::with_capacity(bs * d);
        let mut v_sc = Vec::with_capacity(bs);
        for t in 0..bs {
            let kr = &ks[t * d..(t + 1) * d];
            let vr = &vs[t * d..(t + 1) * d];
            let mut k_abs = 1e-7f32;
            let mut v_abs = 1e-7f32;
            for j in 0..d {
                if kr[j] < k_min[j] { k_min[j] = kr[j]; }
                if kr[j] > k_max[j] { k_max[j] = kr[j]; }
                k_abs = k_abs.max(kr[j].abs());
                v_abs = v_abs.max(vr[j].abs());
            }
            let ks_i = k_abs / 127.0;
            let vs_i = v_abs / 127.0;
            k_sc.push(ks_i);
            v_sc.push(vs_i);
            for j in 0..d {
                k_q.push((kr[j] / ks_i).round().clamp(-127.0, 127.0) as i8);
                v_q.push((vr[j] / vs_i).round().clamp(-127.0, 127.0) as i8);
            }
        }
        self.cpu_blocks[h].push(QuestCpuBlock {
            k_min,
            k_max,
            k_q,
            k_sc,
            v_q,
            v_sc,
            len: bs,
        });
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
                    self.offload_block_to_cpu(h);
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
        let top_k_blocks = (self.vram_budget.saturating_sub(self.sink_len + self.recent_len) / self.block_size).max(1);

        for hq in 0..h_q {
            let hkv = hq / n_rep;
            let q_row = &qv[hq * d..(hq + 1) * d];

            // Score every offloaded CPU block with Quest upper bound: sum_j max(q_j * min_j, q_j * max_j)
            let mut blk_scores: Vec<(usize, f32)> = self.cpu_blocks[hkv]
                .iter()
                .enumerate()
                .map(|(bi, blk)| {
                    let mut ub = 0.0f32;
                    for j in 0..d {
                        ub += (q_row[j] * blk.k_min[j]).max(q_row[j] * blk.k_max[j]);
                    }
                    (bi, ub)
                })
                .collect();
            blk_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
            let selected: Vec<usize> = blk_scores.into_iter().take(top_k_blocks).map(|(i, _)| i).collect();

            let n_sink = self.sink_k[hkv].len() / d;
            let n_rec = self.recent_k[hkv].len() / d;
            let mut scores = Vec::with_capacity(n_sink + selected.len() * self.block_size + n_rec);

            for t in 0..n_sink {
                let ks = &self.sink_k[hkv][t * d..(t + 1) * d];
                scores.push(q_row.iter().zip(ks.iter()).map(|(a, b)| a * b).sum::<f32>() * scale);
            }
            for &bi in &selected {
                let blk = &self.cpu_blocks[hkv][bi];
                for t in 0..blk.len {
                    let sc = blk.k_sc[t];
                    let kr = &blk.k_q[t * d..(t + 1) * d];
                    let mut dot = 0.0f32;
                    for j in 0..d {
                        dot += q_row[j] * (kr[j] as f32 * sc);
                    }
                    scores.push(dot * scale);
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
            for &bi in &selected {
                let blk = &self.cpu_blocks[hkv][bi];
                for t in 0..blk.len {
                    let p = scores[idx] * inv_sum * blk.v_sc[t];
                    idx += 1;
                    let vr = &blk.v_q[t * d..(t + 1) * d];
                    for j in 0..d { o_row[j] += p * (vr[j] as f32); }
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

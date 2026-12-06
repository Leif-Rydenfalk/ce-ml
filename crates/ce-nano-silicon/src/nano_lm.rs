//! `nano-silicon` Co-Designed Nano-LLM (`d=16, L=2, H=2, d_c=8 MLA, YOCO, W4A8, V=32, ctx=16`)
//! executing bit-exact inference AND 64-way batch-parallel training on REAL `SiCore-AI32` MOSFETs!

use silicon_compiler::{CompiledKernel, SiliconCompiler, TensorOp};
use silicon_core::prelude::*;

use crate::sicore_ai32::SiCoreAi32;

pub const NANO_D_MODEL: usize = 16;
pub const NANO_D_LATENT: usize = 8;
pub const NANO_D_FF: usize = 32;
pub const NANO_VOCAB: usize = 32;
pub const NANO_CTX: usize = 16;

pub const NANO_CHARSET: &[u8; NANO_VOCAB] = b" abcdefghijklmnopqrstuvwxyz0123!";

#[inline]
pub fn encode_char(b: u8) -> usize {
    let lb = b.to_ascii_lowercase();
    for (i, &c) in NANO_CHARSET.iter().enumerate() {
        if c == lb {
            return i;
        }
    }
    0
}

pub fn encode_text(s: &str) -> Vec<usize> {
    s.bytes().map(encode_char).collect()
}

pub fn decode_tokens(toks: &[usize]) -> String {
    toks.iter()
        .map(|&t| NANO_CHARSET[t.min(NANO_VOCAB - 1)] as char)
        .collect()
}

#[inline]
pub fn quantize_w4(v: f32, scale: f32) -> i8 {
    let q = (v / scale.max(1e-6)).round() as i32;
    q.clamp(-8, 7) as i8
}

#[inline]
pub fn quantize_a8(v: f32, scale: f32) -> i8 {
    let q = (v / scale.max(1e-6)).round() as i32;
    q.clamp(-127, 127) as i8
}

#[derive(Clone)]
pub struct W4Linear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub master: Vec<f32>,
    pub grad: Vec<f32>,
    pub mom: Vec<f32>,
    pub w4: Vec<i8>,
    pub scale: f32,
}

impl W4Linear {
    pub fn new(in_dim: usize, out_dim: usize, seed: &mut u64) -> Self {
        let n = in_dim * out_dim;
        let std = (1.0 / (in_dim as f32)).sqrt() * 0.75;
        let mut master = Vec::with_capacity(n);
        for _ in 0..n {
            master.push(lcg_gauss(seed) * std);
        }
        let mut s = Self {
            in_dim,
            out_dim,
            master,
            grad: vec![0.0; n],
            mom: vec![0.0; n],
            w4: vec![0; n],
            scale: 0.1,
        };
        s.requantize();
        s
    }

    pub fn requantize(&mut self) {
        let max_abs = self
            .master
            .iter()
            .fold(0.0f32, |m, &x| m.max(x.abs()))
            .max(1e-4);
        self.scale = max_abs / 7.0;
        for (dst, &src) in self.w4.iter_mut().zip(self.master.iter()) {
            *dst = quantize_w4(src, self.scale);
        }
    }

    pub fn zero_grad(&mut self) {
        self.grad.fill(0.0);
    }

    pub fn forward_w4a8_cpu(&self, x_i8: &[i8], batch: usize) -> Vec<i32> {
        let mut y = vec![0i32; batch * self.out_dim];
        for b in 0..batch {
            let xrow = &x_i8[b * self.in_dim..(b + 1) * self.in_dim];
            let yrow = &mut y[b * self.out_dim..(b + 1) * self.out_dim];
            for ko in (0..self.in_dim).step_by(4) {
                for no in (0..self.out_dim).step_by(4) {
                    let act = [xrow[ko], xrow[ko + 1], xrow[ko + 2], xrow[ko + 3]];
                    let mut tile = [[0i8; 4]; 4];
                    for r in 0..4 {
                        for c in 0..4 {
                            tile[r][c] = self.w4[(ko + r) * self.out_dim + (no + c)];
                        }
                    }
                    let mut acc = [0i16; 4];
                    ce_silicon_rt::matmul_tile_4x4_w4a8(&act, &tile, &mut acc);
                    for c in 0..4 {
                        yrow[no + c] += acc[c] as i32;
                    }
                }
            }
        }
        y
    }

    pub fn forward_w4a8_silicon(
        &self,
        chip: &SiCoreAi32,
        sim: &mut FastSiliconSim,
        x_i8: &[i8],
        batch: usize,
        instrumented: bool,
    ) -> Vec<i32> {
        let mut y = vec![0i32; batch * self.out_dim];
        let mut acts = Vec::with_capacity(batch);
        for ko in (0..self.in_dim).step_by(4) {
            acts.clear();
            for b in 0..batch {
                let xrow = &x_i8[b * self.in_dim..(b + 1) * self.in_dim];
                acts.push([xrow[ko], xrow[ko + 1], xrow[ko + 2], xrow[ko + 3]]);
            }
            for no in (0..self.out_dim).step_by(4) {
                let mut tile = [[0i8; 4]; 4];
                for r in 0..4 {
                    for c in 0..4 {
                        tile[r][c] = self.w4[(ko + r) * self.out_dim + (no + c)];
                    }
                }
                let hw_out = chip.run_systolic_batch(sim, &tile, &acts, instrumented);
                for b in 0..batch {
                    for c in 0..4 {
                        y[b * self.out_dim + no + c] += hw_out[b][c] as i32;
                    }
                }
            }
        }
        y
    }

    pub fn forward_w4a8_simd64(
        &self,
        chip: &SiCoreAi32,
        sim64: &mut Simd64SiliconSim,
        x_i8: &[i8],
        batch: usize,
    ) -> Vec<i32> {
        let mut y = vec![0i32; batch * self.out_dim];
        for ko in (0..self.in_dim).step_by(4) {
            let mut batch64 = [[0i8; 4]; 64];
            for b in 0..batch {
                let xrow = &x_i8[b * self.in_dim..(b + 1) * self.in_dim];
                batch64[b] = [xrow[ko], xrow[ko + 1], xrow[ko + 2], xrow[ko + 3]];
            }
            for no in (0..self.out_dim).step_by(4) {
                let mut tile = [[0i8; 4]; 4];
                for r in 0..4 {
                    for c in 0..4 {
                        tile[r][c] = self.w4[(ko + r) * self.out_dim + (no + c)];
                    }
                }
                let hw64 = chip.run_systolic_simd64(sim64, &tile, &batch64);
                for b in 0..batch {
                    for c in 0..4 {
                        y[b * self.out_dim + no + c] += hw64[b][c] as i32;
                    }
                }
            }
        }
        y
    }

    pub fn backward_ste(&mut self, x_f32: &[f32], dy: &[f32], batch: usize) -> Vec<f32> {
        let mut dx = vec![0.0f32; batch * self.in_dim];
        for b in 0..batch {
            let xr = &x_f32[b * self.in_dim..(b + 1) * self.in_dim];
            let dyr = &dy[b * self.out_dim..(b + 1) * self.out_dim];
            let dxr = &mut dx[b * self.in_dim..(b + 1) * self.in_dim];
            for i in 0..self.in_dim {
                let mut acc = 0.0f32;
                let xi = xr[i];
                let row = i * self.out_dim;
                for o in 0..self.out_dim {
                    let g = dyr[o];
                    self.grad[row + o] += xi * g;
                    let w_eff = (self.w4[row + o] as f32) * self.scale;
                    acc += g * w_eff;
                }
                dxr[i] = acc;
            }
        }
        dx
    }

    /// Muon (3-step Newton-Schulz orthogonalization) + W4 requantization!
    pub fn step_muon(&mut self, lr: f32, beta: f32) {
        let n = self.master.len();
        for i in 0..n {
            self.mom[i] = beta * self.mom[i] + (1.0 - beta) * self.grad[i];
        }
        let r = self.in_dim;
        let c = self.out_dim;
        let norm = self.mom.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        let mut x: Vec<f32> = self.mom.iter().map(|v| v / norm).collect();

        for _ in 0..3 {
            if r <= c {
                let mut g = vec![0.0f32; r * r];
                for i in 0..r {
                    for j in 0..r {
                        let mut s = 0.0f32;
                        for k in 0..c {
                            s += x[i * c + k] * x[j * c + k];
                        }
                        g[i * r + j] = s;
                    }
                }
                let mut xn = vec![0.0f32; r * c];
                for i in 0..r {
                    for k in 0..c {
                        let mut gx = 0.0f32;
                        for j in 0..r {
                            gx += g[i * r + j] * x[j * c + k];
                        }
                        xn[i * c + k] = 1.5 * x[i * c + k] - 0.5 * gx;
                    }
                }
                x = xn;
            } else {
                let mut g = vec![0.0f32; c * c];
                for i in 0..c {
                    for j in 0..c {
                        let mut s = 0.0f32;
                        for k in 0..r {
                            s += x[k * c + i] * x[k * c + j];
                        }
                        g[i * c + j] = s;
                    }
                }
                let mut xn = vec![0.0f32; r * c];
                for k in 0..r {
                    for j in 0..c {
                        let mut xg = 0.0f32;
                        for i in 0..c {
                            xg += x[k * c + i] * g[i * c + j];
                        }
                        xn[k * c + j] = 1.5 * x[k * c + j] - 0.5 * xg;
                    }
                }
                x = xn;
            }
        }

        let scale_lr = lr * ((r.max(c) as f32) / (r.min(c) as f32)).sqrt();
        for i in 0..n {
            self.master[i] = self.master[i] * 0.999 - scale_lr * x[i];
        }
        self.requantize();
    }
}

pub struct NanoSiliconLM {
    pub tok_emb: Vec<f32>,
    pub tok_emb_grad: Vec<f32>,
    pub pos_emb: Vec<f32>,
    pub pos_emb_grad: Vec<f32>,
    pub l0_w_dkv: W4Linear,
    pub l0_w_q: W4Linear,
    pub l0_w_o: W4Linear,
    pub l0_ff_up: W4Linear,
    pub l0_ff_dn: W4Linear,
    pub l1_w_q: W4Linear,
    pub l1_w_o: W4Linear,
    pub l1_ff_up: W4Linear,
    pub l1_ff_dn: W4Linear,
    pub lm_head: W4Linear,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ExecTarget {
    NativeCpu,
    SiCoreAi32Scalar,
    SiCoreAi32Simd64,
}

impl NanoSiliconLM {
    pub fn new(mut seed: u64) -> Self {
        let mut tok_emb = vec![0.0f32; NANO_VOCAB * NANO_D_MODEL];
        for v in &mut tok_emb {
            *v = lcg_gauss(&mut seed) * 0.35;
        }
        let mut pos_emb = vec![0.0f32; NANO_CTX * NANO_D_MODEL];
        for v in &mut pos_emb {
            *v = lcg_gauss(&mut seed) * 0.15;
        }
        Self {
            tok_emb,
            tok_emb_grad: vec![0.0; NANO_VOCAB * NANO_D_MODEL],
            pos_emb,
            pos_emb_grad: vec![0.0; NANO_CTX * NANO_D_MODEL],
            l0_w_dkv: W4Linear::new(NANO_D_MODEL, NANO_D_LATENT, &mut seed),
            l0_w_q: W4Linear::new(NANO_D_MODEL, NANO_D_LATENT, &mut seed),
            l0_w_o: W4Linear::new(NANO_D_LATENT, NANO_D_MODEL, &mut seed),
            l0_ff_up: W4Linear::new(NANO_D_MODEL, NANO_D_FF, &mut seed),
            l0_ff_dn: W4Linear::new(NANO_D_FF, NANO_D_MODEL, &mut seed),
            l1_w_q: W4Linear::new(NANO_D_MODEL, NANO_D_LATENT, &mut seed),
            l1_w_o: W4Linear::new(NANO_D_LATENT, NANO_D_MODEL, &mut seed),
            l1_ff_up: W4Linear::new(NANO_D_MODEL, NANO_D_FF, &mut seed),
            l1_ff_dn: W4Linear::new(NANO_D_FF, NANO_D_MODEL, &mut seed),
            lm_head: W4Linear::new(NANO_D_MODEL, NANO_VOCAB, &mut seed),
        }
    }

    pub fn num_w4_weights(&self) -> usize {
        self.l0_w_dkv.w4.len()
            + self.l0_w_q.w4.len()
            + self.l0_w_o.w4.len()
            + self.l0_ff_up.w4.len()
            + self.l0_ff_dn.w4.len()
            + self.l1_w_q.w4.len()
            + self.l1_w_o.w4.len()
            + self.l1_ff_up.w4.len()
            + self.l1_ff_dn.w4.len()
            + self.lm_head.w4.len()
    }

    pub fn total_params(&self) -> usize {
        self.tok_emb.len() + self.pos_emb.len() + self.num_w4_weights()
    }

    pub fn sram_bytes_total(&self) -> usize {
        (self.num_w4_weights() / 2) + self.tok_emb.len() + self.pos_emb.len() + (NANO_CTX * NANO_D_LATENT)
    }

    pub fn compile_to_rv32(&self) -> CompiledKernel {
        let comp = SiliconCompiler::new(4);
        let ops = [
            TensorOp::RmsNorm { d_model: NANO_D_MODEL },
            TensorOp::MlaCompress { d_model: NANO_D_MODEL, d_latent: NANO_D_LATENT },
            TensorOp::MatMulW4A8 { name: "l0_q".into(), m: 1, k: NANO_D_MODEL, n: NANO_D_LATENT, fused_relu: false },
            TensorOp::MlaAttention { ctx: NANO_CTX, d_latent: NANO_D_LATENT },
            TensorOp::MatMulW4A8 { name: "l0_o".into(), m: 1, k: NANO_D_LATENT, n: NANO_D_MODEL, fused_relu: false },
            TensorOp::MatMulW4A8 { name: "l0_ff_up".into(), m: 1, k: NANO_D_MODEL, n: NANO_D_FF, fused_relu: true },
            TensorOp::MatMulW4A8 { name: "l0_ff_dn".into(), m: 1, k: NANO_D_FF, n: NANO_D_MODEL, fused_relu: false },
            TensorOp::RmsNorm { d_model: NANO_D_MODEL },
            TensorOp::MatMulW4A8 { name: "l1_q".into(), m: 1, k: NANO_D_MODEL, n: NANO_D_LATENT, fused_relu: false },
            TensorOp::MlaAttention { ctx: NANO_CTX, d_latent: NANO_D_LATENT },
            TensorOp::MatMulW4A8 { name: "l1_o".into(), m: 1, k: NANO_D_LATENT, n: NANO_D_MODEL, fused_relu: false },
            TensorOp::MatMulW4A8 { name: "l1_ff_up".into(), m: 1, k: NANO_D_MODEL, n: NANO_D_FF, fused_relu: true },
            TensorOp::MatMulW4A8 { name: "l1_ff_dn".into(), m: 1, k: NANO_D_FF, n: NANO_D_MODEL, fused_relu: false },
            TensorOp::MatMulW4A8 { name: "lm_head".into(), m: 1, k: NANO_D_MODEL, n: NANO_VOCAB, fused_relu: false },
        ];
        comp.compile("nano_silicon_decode_1tok", &ops)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_linear(
        lin: &W4Linear,
        x_f32: &[f32],
        batch: usize,
        target: ExecTarget,
        chip: Option<&SiCoreAi32>,
        sim: Option<&mut FastSiliconSim>,
        sim64: Option<&mut Simd64SiliconSim>,
        instrumented: bool,
    ) -> (Vec<f32>, Vec<i32>) {
        let max_a = x_f32.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-4);
        let a_scale = max_a / 127.0;
        let x_i8: Vec<i8> = x_f32.iter().map(|&v| quantize_a8(v, a_scale)).collect();

        let y_i32 = match target {
            ExecTarget::NativeCpu => lin.forward_w4a8_cpu(&x_i8, batch),
            ExecTarget::SiCoreAi32Scalar => {
                lin.forward_w4a8_silicon(chip.unwrap(), sim.unwrap(), &x_i8, batch, instrumented)
            }
            ExecTarget::SiCoreAi32Simd64 => {
                lin.forward_w4a8_simd64(chip.unwrap(), sim64.unwrap(), &x_i8, batch)
            }
        };

        let dequant = a_scale * lin.scale;
        let y_f32: Vec<f32> = y_i32.iter().map(|&v| (v as f32) * dequant).collect();
        (y_f32, y_i32)
    }

    pub fn forward_sequence(
        &self,
        tokens: &[usize],
        target: ExecTarget,
        chip: Option<&SiCoreAi32>,
        mut sim: Option<&mut FastSiliconSim>,
        mut sim64: Option<&mut Simd64SiliconSim>,
        instrumented: bool,
    ) -> (Vec<f32>, Vec<i32>) {
        let t = tokens.len().min(NANO_CTX);
        let mut h = vec![0.0f32; t * NANO_D_MODEL];
        for pos in 0..t {
            let tid = tokens[pos].min(NANO_VOCAB - 1);
            for d in 0..NANO_D_MODEL {
                h[pos * NANO_D_MODEL + d] =
                    self.tok_emb[tid * NANO_D_MODEL + d] + self.pos_emb[pos * NANO_D_MODEL + d];
            }
        }

        let h0n = rms_norm(&h, t, NANO_D_MODEL);
        let (c_kv_f, _) = Self::run_linear(&self.l0_w_dkv, &h0n, t, target, chip, sim.as_deref_mut(), sim64.as_deref_mut(), instrumented);
        let kv_max = c_kv_f.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-4);
        let kv_scale = kv_max / 127.0;
        let c_kv_q: Vec<f32> = c_kv_f
            .iter()
            .map(|&v| (quantize_a8(v, kv_scale) as f32) * kv_scale)
            .collect();

        let (q0, _) = Self::run_linear(&self.l0_w_q, &h0n, t, target, chip, sim.as_deref_mut(), sim64.as_deref_mut(), instrumented);
        let ctx0 = causal_mla_attention(&q0, &c_kv_q, t, NANO_D_LATENT);
        let (o0, _) = Self::run_linear(&self.l0_w_o, &ctx0, t, target, chip, sim.as_deref_mut(), sim64.as_deref_mut(), instrumented);
        let h0a = add_vecs(&h, &o0);

        let h0fn = rms_norm(&h0a, t, NANO_D_MODEL);
        let (up0, _) = Self::run_linear(&self.l0_ff_up, &h0fn, t, target, chip, sim.as_deref_mut(), sim64.as_deref_mut(), instrumented);
        let act0: Vec<f32> = up0.iter().map(|&v| v.max(0.0)).collect();
        let (dn0, _) = Self::run_linear(&self.l0_ff_dn, &act0, t, target, chip, sim.as_deref_mut(), sim64.as_deref_mut(), instrumented);
        let h1 = add_vecs(&h0a, &dn0);

        let h1n = rms_norm(&h1, t, NANO_D_MODEL);
        let (q1, _) = Self::run_linear(&self.l1_w_q, &h1n, t, target, chip, sim.as_deref_mut(), sim64.as_deref_mut(), instrumented);
        let ctx1 = causal_mla_attention(&q1, &c_kv_q, t, NANO_D_LATENT);
        let (o1, _) = Self::run_linear(&self.l1_w_o, &ctx1, t, target, chip, sim.as_deref_mut(), sim64.as_deref_mut(), instrumented);
        let h1a = add_vecs(&h1, &o1);

        let h1fn = rms_norm(&h1a, t, NANO_D_MODEL);
        let (up1, _) = Self::run_linear(&self.l1_ff_up, &h1fn, t, target, chip, sim.as_deref_mut(), sim64.as_deref_mut(), instrumented);
        let act1: Vec<f32> = up1.iter().map(|&v| v.max(0.0)).collect();
        let (dn1, _) = Self::run_linear(&self.l1_ff_dn, &act1, t, target, chip, sim.as_deref_mut(), sim64.as_deref_mut(), instrumented);
        let h_out = add_vecs(&h1a, &dn1);

        let h_final = rms_norm(&h_out, t, NANO_D_MODEL);
        Self::run_linear(&self.lm_head, &h_final, t, target, chip, sim, sim64, instrumented)
    }

    pub fn train_step_on_silicon_simd64(
        &mut self,
        seqs: &[(&[usize], &[usize])],
        chip: &SiCoreAi32,
        sim64: &mut Simd64SiliconSim,
        lr: f32,
    ) -> f32 {
        let mut seq_lens = Vec::with_capacity(seqs.len());
        let mut flat_in = Vec::with_capacity(64);
        let mut flat_pos = Vec::with_capacity(64);
        let mut flat_tgt = Vec::with_capacity(64);
        for &(inp, tgt) in seqs {
            let l = inp.len().min(tgt.len()).min(NANO_CTX);
            if flat_in.len() + l > 64 {
                break;
            }
            seq_lens.push(l);
            for p in 0..l {
                flat_in.push(inp[p]);
                flat_pos.push(p);
                flat_tgt.push(tgt[p]);
            }
        }
        let b_tot = flat_in.len();
        let mut h = vec![0.0f32; b_tot * NANO_D_MODEL];
        for i in 0..b_tot {
            let tid = flat_in[i].min(NANO_VOCAB - 1);
            let pos = flat_pos[i];
            for d in 0..NANO_D_MODEL {
                h[i * NANO_D_MODEL + d] =
                    self.tok_emb[tid * NANO_D_MODEL + d] + self.pos_emb[pos * NANO_D_MODEL + d];
            }
        }

        let h0n = rms_norm(&h, b_tot, NANO_D_MODEL);
        let (c_kv, _) = Self::run_linear(&self.l0_w_dkv, &h0n, b_tot, ExecTarget::SiCoreAi32Simd64, Some(chip), None, Some(sim64), false);
        let (q0, _) = Self::run_linear(&self.l0_w_q, &h0n, b_tot, ExecTarget::SiCoreAi32Simd64, Some(chip), None, Some(sim64), false);
        let mut ctx0 = vec![0.0f32; b_tot * NANO_D_LATENT];
        let mut attn0_w = Vec::new();
        {
            let mut off = 0;
            for &l in &seq_lens {
                let (c_slice, w_slice) = causal_mla_attention_with_weights(
                    &q0[off * NANO_D_LATENT..(off + l) * NANO_D_LATENT],
                    &c_kv[off * NANO_D_LATENT..(off + l) * NANO_D_LATENT],
                    l,
                    NANO_D_LATENT,
                );
                ctx0[off * NANO_D_LATENT..(off + l) * NANO_D_LATENT].copy_from_slice(&c_slice);
                attn0_w.push(w_slice);
                off += l;
            }
        }
        let (o0, _) = Self::run_linear(&self.l0_w_o, &ctx0, b_tot, ExecTarget::SiCoreAi32Simd64, Some(chip), None, Some(sim64), false);
        let h0a = add_vecs(&h, &o0);

        let h0fn = rms_norm(&h0a, b_tot, NANO_D_MODEL);
        let (up0, _) = Self::run_linear(&self.l0_ff_up, &h0fn, b_tot, ExecTarget::SiCoreAi32Simd64, Some(chip), None, Some(sim64), false);
        let act0: Vec<f32> = up0.iter().map(|&v| v.max(0.0)).collect();
        let (dn0, _) = Self::run_linear(&self.l0_ff_dn, &act0, b_tot, ExecTarget::SiCoreAi32Simd64, Some(chip), None, Some(sim64), false);
        let h1 = add_vecs(&h0a, &dn0);

        let h1n = rms_norm(&h1, b_tot, NANO_D_MODEL);
        let (q1, _) = Self::run_linear(&self.l1_w_q, &h1n, b_tot, ExecTarget::SiCoreAi32Simd64, Some(chip), None, Some(sim64), false);
        let mut ctx1 = vec![0.0f32; b_tot * NANO_D_LATENT];
        let mut attn1_w = Vec::new();
        {
            let mut off = 0;
            for &l in &seq_lens {
                let (c_slice, w_slice) = causal_mla_attention_with_weights(
                    &q1[off * NANO_D_LATENT..(off + l) * NANO_D_LATENT],
                    &c_kv[off * NANO_D_LATENT..(off + l) * NANO_D_LATENT],
                    l,
                    NANO_D_LATENT,
                );
                ctx1[off * NANO_D_LATENT..(off + l) * NANO_D_LATENT].copy_from_slice(&c_slice);
                attn1_w.push(w_slice);
                off += l;
            }
        }
        let (o1, _) = Self::run_linear(&self.l1_w_o, &ctx1, b_tot, ExecTarget::SiCoreAi32Simd64, Some(chip), None, Some(sim64), false);
        let h1a = add_vecs(&h1, &o1);

        let h1fn = rms_norm(&h1a, b_tot, NANO_D_MODEL);
        let (up1, _) = Self::run_linear(&self.l1_ff_up, &h1fn, b_tot, ExecTarget::SiCoreAi32Simd64, Some(chip), None, Some(sim64), false);
        let act1: Vec<f32> = up1.iter().map(|&v| v.max(0.0)).collect();
        let (dn1, _) = Self::run_linear(&self.l1_ff_dn, &act1, b_tot, ExecTarget::SiCoreAi32Simd64, Some(chip), None, Some(sim64), false);
        let h_out = add_vecs(&h1a, &dn1);

        let h_final = rms_norm(&h_out, b_tot, NANO_D_MODEL);
        let (logits, _) = Self::run_linear(&self.lm_head, &h_final, b_tot, ExecTarget::SiCoreAi32Simd64, Some(chip), None, Some(sim64), false);

        let mut loss = 0.0f32;
        let mut dlogits = vec![0.0f32; b_tot * NANO_VOCAB];
        let inv_b = 1.0 / (b_tot as f32);
        for i in 0..b_tot {
            let row = &logits[i * NANO_VOCAB..(i + 1) * NANO_VOCAB];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for &v in row {
                sum += (v - max_v).exp();
            }
            let tgt = flat_tgt[i].min(NANO_VOCAB - 1);
            let p_tgt = ((row[tgt] - max_v).exp() / sum).max(1e-7);
            loss -= p_tgt.ln() * inv_b;
            for v_idx in 0..NANO_VOCAB {
                let p = (row[v_idx] - max_v).exp() / sum;
                dlogits[i * NANO_VOCAB + v_idx] =
                    (p - if v_idx == tgt { 1.0 } else { 0.0 }) * inv_b;
            }
        }

        self.tok_emb_grad.fill(0.0);
        self.pos_emb_grad.fill(0.0);
        self.l0_w_dkv.zero_grad();
        self.l0_w_q.zero_grad();
        self.l0_w_o.zero_grad();
        self.l0_ff_up.zero_grad();
        self.l0_ff_dn.zero_grad();
        self.l1_w_q.zero_grad();
        self.l1_w_o.zero_grad();
        self.l1_ff_up.zero_grad();
        self.l1_ff_dn.zero_grad();
        self.lm_head.zero_grad();

        let dh_final = self.lm_head.backward_ste(&h_final, &dlogits, b_tot);
        let dh_out = rms_norm_backward(&h_out, &dh_final, b_tot, NANO_D_MODEL);

        let dact1 = self.l1_ff_dn.backward_ste(&act1, &dh_out, b_tot);
        let dup1: Vec<f32> = dact1.iter().zip(up1.iter()).map(|(&g, &u)| if u > 0.0 { g } else { 0.0 }).collect();
        let dh1fn = self.l1_ff_up.backward_ste(&h1fn, &dup1, b_tot);
        let dh1a = add_vecs(&dh_out, &rms_norm_backward(&h1a, &dh1fn, b_tot, NANO_D_MODEL));

        let dctx1 = self.l1_w_o.backward_ste(&ctx1, &dh1a, b_tot);
        let mut dq1 = vec![0.0f32; b_tot * NANO_D_LATENT];
        let mut dc_kv = vec![0.0f32; b_tot * NANO_D_LATENT];
        {
            let mut off = 0;
            for (si, &l) in seq_lens.iter().enumerate() {
                causal_mla_attention_backward(
                    &q1[off * NANO_D_LATENT..(off + l) * NANO_D_LATENT],
                    &c_kv[off * NANO_D_LATENT..(off + l) * NANO_D_LATENT],
                    &attn1_w[si],
                    &dctx1[off * NANO_D_LATENT..(off + l) * NANO_D_LATENT],
                    l,
                    NANO_D_LATENT,
                    &mut dq1[off * NANO_D_LATENT..(off + l) * NANO_D_LATENT],
                    &mut dc_kv[off * NANO_D_LATENT..(off + l) * NANO_D_LATENT],
                );
                off += l;
            }
        }
        let dh1n = self.l1_w_q.backward_ste(&h1n, &dq1, b_tot);
        let dh1 = add_vecs(&dh1a, &rms_norm_backward(&h1, &dh1n, b_tot, NANO_D_MODEL));

        let dact0 = self.l0_ff_dn.backward_ste(&act0, &dh1, b_tot);
        let dup0: Vec<f32> = dact0.iter().zip(up0.iter()).map(|(&g, &u)| if u > 0.0 { g } else { 0.0 }).collect();
        let dh0fn = self.l0_ff_up.backward_ste(&h0fn, &dup0, b_tot);
        let dh0a = add_vecs(&dh1, &rms_norm_backward(&h0a, &dh0fn, b_tot, NANO_D_MODEL));

        let dctx0 = self.l0_w_o.backward_ste(&ctx0, &dh0a, b_tot);
        let mut dq0 = vec![0.0f32; b_tot * NANO_D_LATENT];
        {
            let mut off = 0;
            for (si, &l) in seq_lens.iter().enumerate() {
                causal_mla_attention_backward(
                    &q0[off * NANO_D_LATENT..(off + l) * NANO_D_LATENT],
                    &c_kv[off * NANO_D_LATENT..(off + l) * NANO_D_LATENT],
                    &attn0_w[si],
                    &dctx0[off * NANO_D_LATENT..(off + l) * NANO_D_LATENT],
                    l,
                    NANO_D_LATENT,
                    &mut dq0[off * NANO_D_LATENT..(off + l) * NANO_D_LATENT],
                    &mut dc_kv[off * NANO_D_LATENT..(off + l) * NANO_D_LATENT],
                );
                off += l;
            }
        }
        let dh0n_q = self.l0_w_q.backward_ste(&h0n, &dq0, b_tot);
        let dh0n_kv = self.l0_w_dkv.backward_ste(&h0n, &dc_kv, b_tot);
        let dh0n = add_vecs(&dh0n_q, &dh0n_kv);
        let dh = add_vecs(&dh0a, &rms_norm_backward(&h, &dh0n, b_tot, NANO_D_MODEL));

        for i in 0..b_tot {
            let tid = flat_in[i].min(NANO_VOCAB - 1);
            let pos = flat_pos[i];
            for d in 0..NANO_D_MODEL {
                let g = dh[i * NANO_D_MODEL + d];
                self.tok_emb_grad[tid * NANO_D_MODEL + d] += g;
                self.pos_emb_grad[pos * NANO_D_MODEL + d] += g;
            }
        }

        self.l0_w_dkv.step_muon(lr, 0.85);
        self.l0_w_q.step_muon(lr, 0.85);
        self.l0_w_o.step_muon(lr, 0.85);
        self.l0_ff_up.step_muon(lr, 0.85);
        self.l0_ff_dn.step_muon(lr, 0.85);
        self.l1_w_q.step_muon(lr, 0.85);
        self.l1_w_o.step_muon(lr, 0.85);
        self.l1_ff_up.step_muon(lr, 0.85);
        self.l1_ff_dn.step_muon(lr, 0.85);
        self.lm_head.step_muon(lr, 0.85);

        for (w, &g) in self.tok_emb.iter_mut().zip(self.tok_emb_grad.iter()) {
            *w -= lr * 4.0 * g.clamp(-1.0, 1.0);
        }
        for (w, &g) in self.pos_emb.iter_mut().zip(self.pos_emb_grad.iter()) {
            *w -= lr * 4.0 * g.clamp(-1.0, 1.0);
        }
        loss
    }

    pub fn generate_on_silicon(
        &self,
        prompt: &str,
        new_tokens: usize,
        chip: &SiCoreAi32,
        sim: &mut FastSiliconSim,
    ) -> String {
        let mut toks = encode_text(prompt);
        if toks.is_empty() {
            toks.push(0);
        }
        for _ in 0..new_tokens {
            let start = toks.len().saturating_sub(NANO_CTX);
            let ctx = &toks[start..];
            let (logits, _) = self.forward_sequence(
                ctx,
                ExecTarget::SiCoreAi32Scalar,
                Some(chip),
                Some(sim),
                None,
                false,
            );
            let last = &logits[(ctx.len() - 1) * NANO_VOCAB..ctx.len() * NANO_VOCAB];
            let next = last
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(i, _)| i)
                .unwrap_or(0);
            toks.push(next);
        }
        decode_tokens(&toks)
    }
}

fn lcg_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (((*state >> 33) as u32) as f32) / (u32::MAX as f32)
}

fn lcg_gauss(state: &mut u64) -> f32 {
    let mut s = 0.0f32;
    for _ in 0..6 {
        s += lcg_f32(state);
    }
    (s - 3.0) * 1.4142135
}

fn add_vecs(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect()
}

fn rms_norm(x: &[f32], rows: usize, d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * d];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let ms = row.iter().map(|&v| v * v).sum::<f32>() / (d as f32);
        let inv = 1.0 / (ms + 1e-5).sqrt();
        for c in 0..d {
            out[r * d + c] = row[c] * inv;
        }
    }
    out
}

fn rms_norm_backward(x: &[f32], dy: &[f32], rows: usize, d: usize) -> Vec<f32> {
    let mut dx = vec![0.0f32; rows * d];
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let dyr = &dy[r * d..(r + 1) * d];
        let ms = xr.iter().map(|&v| v * v).sum::<f32>() / (d as f32);
        let inv = 1.0 / (ms + 1e-5).sqrt();
        let dot = xr.iter().zip(dyr.iter()).map(|(&a, &b)| a * b).sum::<f32>();
        let coeff = (dot * inv * inv) / (d as f32);
        for c in 0..d {
            dx[r * d + c] = (dyr[c] - xr[c] * coeff) * inv;
        }
    }
    dx
}

fn causal_mla_attention(q: &[f32], kv: &[f32], t: usize, d: usize) -> Vec<f32> {
    causal_mla_attention_with_weights(q, kv, t, d).0
}

fn causal_mla_attention_with_weights(q: &[f32], kv: &[f32], t: usize, d: usize) -> (Vec<f32>, Vec<f32>) {
    let scale = 1.0 / (d as f32).sqrt();
    let mut out = vec![0.0f32; t * d];
    let mut weights = vec![0.0f32; t * t];
    for i in 0..t {
        let qi = &q[i * d..(i + 1) * d];
        let mut max_s = f32::NEG_INFINITY;
        for j in 0..=i {
            let kj = &kv[j * d..(j + 1) * d];
            let s: f32 = qi.iter().zip(kj.iter()).map(|(&a, &b)| a * b).sum::<f32>() * scale;
            weights[i * t + j] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum = 0.0f32;
        for j in 0..=i {
            let e = (weights[i * t + j] - max_s).exp();
            weights[i * t + j] = e;
            sum += e;
        }
        for j in 0..=i {
            let w = weights[i * t + j] / sum;
            weights[i * t + j] = w;
            let vj = &kv[j * d..(j + 1) * d];
            for k in 0..d {
                out[i * d + k] += w * vj[k];
            }
        }
    }
    (out, weights)
}

#[allow(clippy::too_many_arguments)]
fn causal_mla_attention_backward(
    q: &[f32],
    kv: &[f32],
    weights: &[f32],
    dout: &[f32],
    t: usize,
    d: usize,
    dq: &mut [f32],
    dkv: &mut [f32],
) {
    let scale = 1.0 / (d as f32).sqrt();
    for i in 0..t {
        let mut dw = vec![0.0f32; i + 1];
        let mut dot = 0.0f32;
        for j in 0..=i {
            let w = weights[i * t + j];
            let mut s = 0.0f32;
            for k in 0..d {
                let g = dout[i * d + k];
                dkv[j * d + k] += w * g;
                s += g * kv[j * d + k];
            }
            dw[j] = s;
            dot += w * s;
        }
        for j in 0..=i {
            let ds = weights[i * t + j] * (dw[j] - dot) * scale;
            for k in 0..d {
                dq[i * d + k] += ds * kv[j * d + k];
                dkv[j * d + k] += ds * q[i * d + k];
            }
        }
    }
}

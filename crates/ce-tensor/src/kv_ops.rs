//! Low-level CPU + GPU (WGSL) fused operations for pre-allocated, ring-sink, INT8 quantized,
//! PagedAttention, and DeepSeek MLA absorbed KV caches.

use std::sync::Arc;
use bytemuck::{Pod, Zeroable};

use crate::device::Device;
use crate::error::{Result, TensorError};
use crate::gpu::{kv_kernels, GpuBuffer};
use crate::shape::Shape;
use crate::storage::{RawTensor, Storage};
use crate::tensor::Tensor;

#[inline]
fn div_ceil_u32(n: usize, d: u32) -> u32 {
    ((n as u64 + d as u64 - 1) / d as u64) as u32
}

/// Mutable device-resident `f32` buffer for zero-allocation in-place KV cache updates.
#[derive(Clone, Debug)]
pub enum DeviceF32Buf {
    Cpu(Vec<f32>),
    Gpu(Arc<GpuBuffer>),
}

impl DeviceF32Buf {
    pub fn zeros(len: usize, device: &Device) -> Self {
        match device {
            Device::Cpu => Self::Cpu(vec![0.0; len]),
            Device::Gpu(ctx) => Self::Gpu(ctx.alloc_f32_zeroed(len)),
        }
    }

    pub fn from_slice(data: &[f32], device: &Device) -> Self {
        match device {
            Device::Cpu => Self::Cpu(data.to_vec()),
            Device::Gpu(ctx) => Self::Gpu(ctx.upload_f32(data)),
        }
    }

    pub fn to_host_vec(&self, device: &Device) -> Result<Vec<f32>> {
        match (self, device) {
            (Self::Cpu(v), _) => Ok(v.clone()),
            (Self::Gpu(b), Device::Gpu(ctx)) => ctx.read_f32(b),
            _ => Err(TensorError::DeviceMismatch("kv_buf".into(), device.name())),
        }
    }

    /// Deep-clone buffer directly on device (fast GPU-to-GPU DMA with zero PCIe roundtrip!).
    pub fn clone_device(&self, device: &Device) -> Result<Self> {
        match (self, device) {
            (Self::Cpu(v), Device::Cpu) => Ok(Self::Cpu(v.clone())),
            (Self::Gpu(b), Device::Gpu(ctx)) => Ok(Self::Gpu(ctx.clone_buffer(b))),
            _ => Err(TensorError::DeviceMismatch("kv_buf".into(), device.name())),
        }
    }

    pub fn byte_len(&self) -> usize {
        match self {
            Self::Cpu(v) => v.len() * 4,
            Self::Gpu(b) => b.len * 4,
        }
    }
}

/// Mutable device-resident `u32` buffer for packed INT8 quantized KV slabs and page tables.
#[derive(Clone, Debug)]
pub enum DeviceU32Buf {
    Cpu(Vec<u32>),
    Gpu(Arc<GpuBuffer>),
}

impl DeviceU32Buf {
    pub fn zeros(len: usize, device: &Device) -> Self {
        match device {
            Device::Cpu => Self::Cpu(vec![0; len]),
            Device::Gpu(ctx) => Self::Gpu(ctx.alloc_f32_zeroed(len)),
        }
    }

    pub fn from_slice(data: &[u32], device: &Device) -> Self {
        match device {
            Device::Cpu => Self::Cpu(data.to_vec()),
            Device::Gpu(ctx) => Self::Gpu(ctx.upload_u32(data)),
        }
    }

    pub fn to_host_vec(&self, device: &Device) -> Result<Vec<u32>> {
        match (self, device) {
            (Self::Cpu(v), _) => Ok(v.clone()),
            (Self::Gpu(b), Device::Gpu(ctx)) => {
                let f = ctx.read_f32(b)?;
                Ok(bytemuck::cast_slice::<f32, u32>(&f).to_vec())
            }
            _ => Err(TensorError::DeviceMismatch("kv_buf".into(), device.name())),
        }
    }

    /// Deep-clone packed `u32` buffer directly on device (fast GPU-to-GPU DMA!).
    pub fn clone_device(&self, device: &Device) -> Result<Self> {
        match (self, device) {
            (Self::Cpu(v), Device::Cpu) => Ok(Self::Cpu(v.clone())),
            (Self::Gpu(b), Device::Gpu(ctx)) => Ok(Self::Gpu(ctx.clone_buffer(b))),
            _ => Err(TensorError::DeviceMismatch("kv_buf".into(), device.name())),
        }
    }

    pub fn byte_len(&self) -> usize {
        match self {
            Self::Cpu(v) => v.len() * 4,
            Self::Gpu(b) => b.len * 4,
        }
    }
}

// ── 1. Pre-allocated & Attention-Sink Ring Scatter Write ────────────────────

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct KvScatterParams {
    b: u32,
    h_kv: u32,
    t_new: u32,
    d: u32,
    capacity: u32,
    start_pos: u32,
    sink_len: u32,
    ring_mode: u32,
}

/// Write `src: [B, H_kv, T_new, D]` in-place into `cache: [B, H_kv, capacity, D]`.
#[allow(clippy::too_many_arguments)]
pub fn kv_scatter_write(
    src: &Tensor,
    cache: &mut DeviceF32Buf,
    b: usize,
    h_kv: usize,
    t_new: usize,
    d: usize,
    capacity: usize,
    start_pos: usize,
    sink_len: usize,
    ring_mode: bool,
) -> Result<()> {
    let raw = src.raw();
    match (&raw.device, &raw.storage, cache) {
        (Device::Cpu, Storage::Cpu(sv), DeviceF32Buf::Cpu(cv)) => {
            for bi in 0..b {
                for hi in 0..h_kv {
                    for ti in 0..t_new {
                        let logical_pos = start_pos + ti;
                        let slot = if ring_mode && logical_pos >= capacity {
                            let win = (capacity - sink_len).max(1);
                            sink_len + ((logical_pos - sink_len) % win)
                        } else {
                            logical_pos
                        };
                        if slot < capacity {
                            let s_off = (((bi * h_kv + hi) * t_new) + ti) * d;
                            let c_off = (((bi * h_kv + hi) * capacity) + slot) * d;
                            cv[c_off..c_off + d].copy_from_slice(&sv[s_off..s_off + d]);
                        }
                    }
                }
            }
            Ok(())
        }
        (Device::Gpu(ctx), Storage::Gpu(sb), DeviceF32Buf::Gpu(cb)) => {
            let total = b * h_kv * t_new * d;
            let params = KvScatterParams {
                b: b as u32,
                h_kv: h_kv as u32,
                t_new: t_new as u32,
                d: d as u32,
                capacity: capacity as u32,
                start_pos: start_pos as u32,
                sink_len: sink_len as u32,
                ring_mode: u32::from(ring_mode),
            };
            ctx.dispatch(
                "kv_scatter_write",
                kv_kernels::KV_SCATTER_WRITE,
                &[sb, cb],
                &params,
                (div_ceil_u32(total, 256), 1, 1),
            );
            Ok(())
        }
        _ => Err(TensorError::DeviceMismatch("src".into(), "cache".into())),
    }
}

// ── 2. Fused Online-Softmax Flash-Decode Attention (FP32) ───────────────────

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FlashDecodeParams {
    b: u32,
    h_q: u32,
    h_kv: u32,
    d: u32,
    capacity: u32,
    valid_len: u32,
    scale: f32,
    _pad: u32,
}

/// Fused single-pass Flash-Decode attention for `q: [B, H_q, 1, D]` over pre-allocated
/// `k_cache, v_cache: [B, H_kv, capacity, D]`. Returns `[B, H_q, 1, D]`.
#[allow(clippy::too_many_arguments)]
pub fn flash_decode_attn(
    q: &Tensor,
    k_cache: &DeviceF32Buf,
    v_cache: &DeviceF32Buf,
    b: usize,
    h_q: usize,
    h_kv: usize,
    d: usize,
    capacity: usize,
    valid_len: usize,
    scale: f32,
) -> Result<Tensor> {
    let q_raw = q.raw();
    let out_shape = Shape::new(vec![b, h_q, 1, d]);
    match (&q_raw.device, &q_raw.storage, k_cache, v_cache) {
        (
            Device::Cpu,
            Storage::Cpu(qv),
            DeviceF32Buf::Cpu(kv),
            DeviceF32Buf::Cpu(vv),
        ) => {
            let n_rep = h_q / h_kv;
            let mut out = vec![0.0f32; b * h_q * d];
            for bi in 0..b {
                for hq in 0..h_q {
                    let hkv = hq / n_rep;
                    let q_slice = &qv[(bi * h_q + hq) * d..(bi * h_q + hq + 1) * d];
                    let kv_base = (bi * h_kv + hkv) * capacity * d;

                    let mut scores = vec![0.0f32; valid_len];
                    let mut m = f32::NEG_INFINITY;
                    for t in 0..valid_len {
                        let k_slice = &kv[kv_base + t * d..kv_base + (t + 1) * d];
                        let mut dot = 0.0f32;
                        for k in 0..d {
                            dot += q_slice[k] * k_slice[k];
                        }
                        let s = dot * scale;
                        scores[t] = s;
                        if s > m {
                            m = s;
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - m).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum.max(1e-20);
                    let out_slice = &mut out[(bi * h_q + hq) * d..(bi * h_q + hq + 1) * d];
                    for t in 0..valid_len {
                        let w = scores[t] * inv;
                        let v_slice = &vv[kv_base + t * d..kv_base + (t + 1) * d];
                        for k in 0..d {
                            out_slice[k] += w * v_slice[k];
                        }
                    }
                }
            }
            Ok(Tensor::from_raw(
                RawTensor::from_cpu_arc(Arc::new(out), out_shape),
                false,
            ))
        }
        (
            Device::Gpu(ctx),
            Storage::Gpu(qb),
            DeviceF32Buf::Gpu(kb),
            DeviceF32Buf::Gpu(vb),
        ) => {
            let out_buf = ctx.alloc_f32(b * h_q * d);
            if valid_len >= 256 {
                let num_splits: usize = if valid_len >= 1024 { 16 } else { 8 };
                let partial_out = ctx.alloc_f32(b * h_q * num_splits * d);
                let partial_lse = ctx.alloc_f32(b * h_q * num_splits);
                #[repr(C)]
                #[derive(Clone, Copy, Pod, Zeroable)]
                struct SplitParams {
                    b: u32,
                    h_q: u32,
                    h_kv: u32,
                    d: u32,
                    capacity: u32,
                    valid_len: u32,
                    num_splits: u32,
                    scale: f32,
                }
                #[repr(C)]
                #[derive(Clone, Copy, Pod, Zeroable)]
                struct CombineParams {
                    total_bh: u32,
                    num_splits: u32,
                    d: u32,
                    _pad: u32,
                }
                let sp = SplitParams {
                    b: b as u32,
                    h_q: h_q as u32,
                    h_kv: h_kv as u32,
                    d: d as u32,
                    capacity: capacity as u32,
                    valid_len: valid_len as u32,
                    num_splits: num_splits as u32,
                    scale,
                };
                ctx.dispatch(
                    "flash_decode_attn_splitk",
                    kv_kernels::FLASH_DECODE_ATTN_SPLITK,
                    &[qb, kb, vb, &partial_out, &partial_lse],
                    &sp,
                    ((b * h_q) as u32, num_splits as u32, 1),
                );
                let cp = CombineParams {
                    total_bh: (b * h_q) as u32,
                    num_splits: num_splits as u32,
                    d: d as u32,
                    _pad: 0,
                };
                ctx.dispatch(
                    "flash_decode_combine",
                    kv_kernels::FLASH_DECODE_COMBINE,
                    &[&partial_out, &partial_lse, &out_buf],
                    &cp,
                    ((b * h_q) as u32, 1, 1),
                );
            } else {
                let params = FlashDecodeParams {
                    b: b as u32,
                    h_q: h_q as u32,
                    h_kv: h_kv as u32,
                    d: d as u32,
                    capacity: capacity as u32,
                    valid_len: valid_len as u32,
                    scale,
                    _pad: 0,
                };
                ctx.dispatch(
                    "flash_decode_attn",
                    kv_kernels::FLASH_DECODE_ATTN,
                    &[qb, kb, vb, &out_buf],
                    &params,
                    ((b * h_q) as u32, 1, 1),
                );
            }
            Ok(Tensor::from_raw(
                RawTensor::from_gpu_buf(out_buf, out_shape, q_raw.device.clone()),
                false,
            ))
        }
        _ => Err(TensorError::DeviceMismatch("q".into(), "kv_cache".into())),
    }
}

// ── 3. Per-Token Symmetric INT8 Quantized KV Cache ──────────────────────────

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct KvQuantInt8Params {
    b: u32,
    h_kv: u32,
    t_new: u32,
    d: u32,
    capacity: u32,
    start_pos: u32,
    _p0: u32,
    _p1: u32,
}

#[inline]
fn quant_i8_byte(v: f32, inv_scale: f32) -> u32 {
    let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i32;
    (q as u32) & 0xFF
}

#[inline]
fn unpack_i8(word: u32, shift: u32) -> f32 {
    (((word << (24 - shift)) as i32) >> 24) as f32
}

/// Quantize `src: [B, H_kv, T_new, D]` (D % 4 == 0) into packed INT8 `q_cache` + `scales`.
#[allow(clippy::too_many_arguments)]
pub fn kv_quant_int8_write(
    src: &Tensor,
    q_cache: &mut DeviceU32Buf,
    scales: &mut DeviceF32Buf,
    b: usize,
    h_kv: usize,
    t_new: usize,
    d: usize,
    capacity: usize,
    start_pos: usize,
) -> Result<()> {
    if d % 4 != 0 {
        return Err(TensorError::InvalidArg(format!(
            "INT8 KV quantization requires D divisible by 4, got {d}"
        )));
    }
    let raw = src.raw();
    match (&raw.device, &raw.storage, q_cache, scales) {
        (
            Device::Cpu,
            Storage::Cpu(sv),
            DeviceU32Buf::Cpu(qv),
            DeviceF32Buf::Cpu(scv),
        ) => {
            let d4 = d / 4;
            for bi in 0..b {
                for hi in 0..h_kv {
                    for ti in 0..t_new {
                        let slot = start_pos + ti;
                        if slot >= capacity {
                            continue;
                        }
                        let row = (bi * h_kv + hi) * t_new + ti;
                        let src_slice = &sv[row * d..(row + 1) * d];
                        let amax = src_slice.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                        let scale = (amax / 127.0).max(1e-8);
                        let inv = 1.0 / scale;

                        let sc_idx = (bi * h_kv + hi) * capacity + slot;
                        scv[sc_idx] = scale;
                        let dst_off = sc_idx * d4;
                        for g in 0..d4 {
                            let b0 = quant_i8_byte(src_slice[g * 4], inv);
                            let b1 = quant_i8_byte(src_slice[g * 4 + 1], inv);
                            let b2 = quant_i8_byte(src_slice[g * 4 + 2], inv);
                            let b3 = quant_i8_byte(src_slice[g * 4 + 3], inv);
                            qv[dst_off + g] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                        }
                    }
                }
            }
            Ok(())
        }
        (
            Device::Gpu(ctx),
            Storage::Gpu(sb),
            DeviceU32Buf::Gpu(qb),
            DeviceF32Buf::Gpu(scb),
        ) => {
            let total_rows = b * h_kv * t_new;
            let params = KvQuantInt8Params {
                b: b as u32,
                h_kv: h_kv as u32,
                t_new: t_new as u32,
                d: d as u32,
                capacity: capacity as u32,
                start_pos: start_pos as u32,
                _p0: 0,
                _p1: 0,
            };
            ctx.dispatch(
                "kv_quant_int8_write",
                kv_kernels::KV_QUANT_INT8_WRITE,
                &[sb, qb, scb],
                &params,
                (div_ceil_u32(total_rows, 64), 1, 1),
            );
            Ok(())
        }
        _ => Err(TensorError::DeviceMismatch("src".into(), "int8_cache".into())),
    }
}

/// Fused Flash-Decode attention reading packed INT8 K & V directly with on-the-fly dequantize!
#[allow(clippy::too_many_arguments)]
pub fn flash_decode_attn_int8(
    q: &Tensor,
    k_q: &DeviceU32Buf,
    k_scales: &DeviceF32Buf,
    v_q: &DeviceU32Buf,
    v_scales: &DeviceF32Buf,
    b: usize,
    h_q: usize,
    h_kv: usize,
    d: usize,
    capacity: usize,
    valid_len: usize,
    scale: f32,
) -> Result<Tensor> {
    let q_raw = q.raw();
    let out_shape = Shape::new(vec![b, h_q, 1, d]);
    match (
        &q_raw.device,
        &q_raw.storage,
        k_q,
        k_scales,
        v_q,
        v_scales,
    ) {
        (
            Device::Cpu,
            Storage::Cpu(qv),
            DeviceU32Buf::Cpu(kqv),
            DeviceF32Buf::Cpu(ksv),
            DeviceU32Buf::Cpu(vqv),
            DeviceF32Buf::Cpu(vsv),
        ) => {
            let n_rep = h_q / h_kv;
            let d4 = d / 4;
            let mut out = vec![0.0f32; b * h_q * d];
            for bi in 0..b {
                for hq in 0..h_q {
                    let hkv = hq / n_rep;
                    let q_slice = &qv[(bi * h_q + hq) * d..(bi * h_q + hq + 1) * d];
                    let sc_base = (bi * h_kv + hkv) * capacity;
                    let kv_base4 = sc_base * d4;

                    let mut scores = vec![0.0f32; valid_len];
                    let mut m = f32::NEG_INFINITY;
                    for t in 0..valid_len {
                        let ks = ksv[sc_base + t];
                        let mut dot = 0.0f32;
                        for g in 0..d4 {
                            let w = kqv[kv_base4 + t * d4 + g];
                            let d0 = g * 4;
                            dot += q_slice[d0] * unpack_i8(w, 0);
                            dot += q_slice[d0 + 1] * unpack_i8(w, 8);
                            dot += q_slice[d0 + 2] * unpack_i8(w, 16);
                            dot += q_slice[d0 + 3] * unpack_i8(w, 24);
                        }
                        let s = dot * ks * scale;
                        scores[t] = s;
                        if s > m {
                            m = s;
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - m).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum.max(1e-20);
                    let out_slice = &mut out[(bi * h_q + hq) * d..(bi * h_q + hq + 1) * d];
                    for t in 0..valid_len {
                        let wp = scores[t] * inv * vsv[sc_base + t];
                        for g in 0..d4 {
                            let w = vqv[kv_base4 + t * d4 + g];
                            let d0 = g * 4;
                            out_slice[d0] += wp * unpack_i8(w, 0);
                            out_slice[d0 + 1] += wp * unpack_i8(w, 8);
                            out_slice[d0 + 2] += wp * unpack_i8(w, 16);
                            out_slice[d0 + 3] += wp * unpack_i8(w, 24);
                        }
                    }
                }
            }
            Ok(Tensor::from_raw(
                RawTensor::from_cpu_arc(Arc::new(out), out_shape),
                false,
            ))
        }
        (
            Device::Gpu(ctx),
            Storage::Gpu(qb),
            DeviceU32Buf::Gpu(kqb),
            DeviceF32Buf::Gpu(ksb),
            DeviceU32Buf::Gpu(vqb),
            DeviceF32Buf::Gpu(vsb),
        ) => {
            let out_buf = ctx.alloc_f32(b * h_q * d);
            let params = FlashDecodeParams {
                b: b as u32,
                h_q: h_q as u32,
                h_kv: h_kv as u32,
                d: d as u32,
                capacity: capacity as u32,
                valid_len: valid_len as u32,
                scale,
                _pad: 0,
            };
            ctx.dispatch(
                "flash_decode_attn_int8",
                kv_kernels::FLASH_DECODE_ATTN_INT8,
                &[qb, kqb, ksb, vqb, vsb, &out_buf],
                &params,
                ((b * h_q) as u32, 1, 1),
            );
            Ok(Tensor::from_raw(
                RawTensor::from_gpu_buf(out_buf, out_shape, q_raw.device.clone()),
                false,
            ))
        }
        _ => Err(TensorError::DeviceMismatch("q".into(), "int8_cache".into())),
    }
}

// ── 4. vLLM-style PagedAttention Block-Table Ops ────────────────────────────

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PagedWriteParams {
    b: u32,
    h_kv: u32,
    t_new: u32,
    d: u32,
    block_size: u32,
    max_blocks: u32,
    start_pos: u32,
    _pad: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn paged_kv_write(
    src: &Tensor,
    page_table: &DeviceU32Buf,
    pool: &mut DeviceF32Buf,
    b: usize,
    h_kv: usize,
    t_new: usize,
    d: usize,
    block_size: usize,
    max_blocks: usize,
    start_pos: usize,
) -> Result<()> {
    let raw = src.raw();
    match (&raw.device, &raw.storage, page_table, pool) {
        (
            Device::Cpu,
            Storage::Cpu(sv),
            DeviceU32Buf::Cpu(pt),
            DeviceF32Buf::Cpu(pv),
        ) => {
            for bi in 0..b {
                for hi in 0..h_kv {
                    for ti in 0..t_new {
                        let pos = start_pos + ti;
                        let blk = pos / block_size;
                        let slot = pos % block_size;
                        if blk < max_blocks {
                            let phys = pt[bi * max_blocks + blk] as usize;
                            let s_off = (((bi * h_kv + hi) * t_new) + ti) * d;
                            let d_off = (((phys * h_kv + hi) * block_size) + slot) * d;
                            pv[d_off..d_off + d].copy_from_slice(&sv[s_off..s_off + d]);
                        }
                    }
                }
            }
            Ok(())
        }
        (
            Device::Gpu(ctx),
            Storage::Gpu(sb),
            DeviceU32Buf::Gpu(ptb),
            DeviceF32Buf::Gpu(pb),
        ) => {
            let total = b * h_kv * t_new * d;
            let params = PagedWriteParams {
                b: b as u32,
                h_kv: h_kv as u32,
                t_new: t_new as u32,
                d: d as u32,
                block_size: block_size as u32,
                max_blocks: max_blocks as u32,
                start_pos: start_pos as u32,
                _pad: 0,
            };
            ctx.dispatch(
                "paged_kv_write",
                kv_kernels::PAGED_KV_WRITE,
                &[sb, ptb, pb],
                &params,
                (div_ceil_u32(total, 256), 1, 1),
            );
            Ok(())
        }
        _ => Err(TensorError::DeviceMismatch("src".into(), "paged_pool".into())),
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FlashDecodePagedParams {
    b: u32,
    h_q: u32,
    h_kv: u32,
    d: u32,
    block_size: u32,
    max_blocks: u32,
    valid_len: u32,
    scale: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn flash_decode_attn_paged(
    q: &Tensor,
    k_pool: &DeviceF32Buf,
    v_pool: &DeviceF32Buf,
    page_table: &DeviceU32Buf,
    b: usize,
    h_q: usize,
    h_kv: usize,
    d: usize,
    block_size: usize,
    max_blocks: usize,
    valid_len: usize,
    scale: f32,
) -> Result<Tensor> {
    let q_raw = q.raw();
    let out_shape = Shape::new(vec![b, h_q, 1, d]);
    match (
        &q_raw.device,
        &q_raw.storage,
        k_pool,
        v_pool,
        page_table,
    ) {
        (
            Device::Cpu,
            Storage::Cpu(qv),
            DeviceF32Buf::Cpu(kp),
            DeviceF32Buf::Cpu(vp),
            DeviceU32Buf::Cpu(pt),
        ) => {
            let n_rep = h_q / h_kv;
            let mut out = vec![0.0f32; b * h_q * d];
            for bi in 0..b {
                for hq in 0..h_q {
                    let hkv = hq / n_rep;
                    let q_slice = &qv[(bi * h_q + hq) * d..(bi * h_q + hq + 1) * d];
                    let mut scores = vec![0.0f32; valid_len];
                    let mut m = f32::NEG_INFINITY;
                    for t in 0..valid_len {
                        let phys = pt[bi * max_blocks + (t / block_size)] as usize;
                        let slot = t % block_size;
                        let k_off = (((phys * h_kv + hkv) * block_size) + slot) * d;
                        let mut dot = 0.0f32;
                        for k in 0..d {
                            dot += q_slice[k] * kp[k_off + k];
                        }
                        let s = dot * scale;
                        scores[t] = s;
                        if s > m {
                            m = s;
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - m).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum.max(1e-20);
                    let out_slice = &mut out[(bi * h_q + hq) * d..(bi * h_q + hq + 1) * d];
                    for t in 0..valid_len {
                        let phys = pt[bi * max_blocks + (t / block_size)] as usize;
                        let slot = t % block_size;
                        let v_off = (((phys * h_kv + hkv) * block_size) + slot) * d;
                        let w = scores[t] * inv;
                        for k in 0..d {
                            out_slice[k] += w * vp[v_off + k];
                        }
                    }
                }
            }
            Ok(Tensor::from_raw(
                RawTensor::from_cpu_arc(Arc::new(out), out_shape),
                false,
            ))
        }
        (
            Device::Gpu(ctx),
            Storage::Gpu(qb),
            DeviceF32Buf::Gpu(kpb),
            DeviceF32Buf::Gpu(vpb),
            DeviceU32Buf::Gpu(ptb),
        ) => {
            let out_buf = ctx.alloc_f32(b * h_q * d);
            let params = FlashDecodePagedParams {
                b: b as u32,
                h_q: h_q as u32,
                h_kv: h_kv as u32,
                d: d as u32,
                block_size: block_size as u32,
                max_blocks: max_blocks as u32,
                valid_len: valid_len as u32,
                scale,
            };
            ctx.dispatch(
                "flash_decode_attn_paged",
                kv_kernels::FLASH_DECODE_ATTN_PAGED,
                &[qb, kpb, vpb, ptb, &out_buf],
                &params,
                ((b * h_q) as u32, 1, 1),
            );
            Ok(Tensor::from_raw(
                RawTensor::from_gpu_buf(out_buf, out_shape, q_raw.device.clone()),
                false,
            ))
        }
        _ => Err(TensorError::DeviceMismatch("q".into(), "paged_pool".into())),
    }
}

// ── 5. DeepSeek-V2/V3 MLA Fused Absorbed Flash-Decode (FP32 & INT8!) ────────

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FlashDecodeMlaParams {
    b: u32,
    h_q: u32,
    d_c: u32,
    d_rope: u32,
    capacity: u32,
    valid_len: u32,
    scale: f32,
    _pad: u32,
}

/// DeepSeek MLA absorbed Flash-Decode over FP32 compressed latent cache `(c_kv, k_rope)`.
/// Returns `o_latent: [B, H_q, 1, d_c]` directly — ZERO K/V decompression!
#[allow(clippy::too_many_arguments)]
pub fn flash_decode_mla_absorbed(
    q_abs: &Tensor,
    q_rope: &Tensor,
    c_kv_cache: &DeviceF32Buf,
    k_rope_cache: &DeviceF32Buf,
    b: usize,
    h_q: usize,
    d_c: usize,
    d_rope: usize,
    capacity: usize,
    valid_len: usize,
    scale: f32,
) -> Result<Tensor> {
    let qa_raw = q_abs.raw();
    let qr_raw = q_rope.raw();
    let out_shape = Shape::new(vec![b, h_q, 1, d_c]);
    match (
        &qa_raw.device,
        &qa_raw.storage,
        &qr_raw.storage,
        c_kv_cache,
        k_rope_cache,
    ) {
        (
            Device::Cpu,
            Storage::Cpu(qav),
            Storage::Cpu(qrv),
            DeviceF32Buf::Cpu(ckv),
            DeviceF32Buf::Cpu(krv),
        ) => {
            let mut out = vec![0.0f32; b * h_q * d_c];
            for bi in 0..b {
                let c_base = bi * capacity * d_c;
                let kr_base = bi * capacity * d_rope;
                for hq in 0..h_q {
                    let qa = &qav[(bi * h_q + hq) * d_c..(bi * h_q + hq + 1) * d_c];
                    let qr = &qrv[(bi * h_q + hq) * d_rope..(bi * h_q + hq + 1) * d_rope];

                    let mut scores = vec![0.0f32; valid_len];
                    let mut m = f32::NEG_INFINITY;
                    for t in 0..valid_len {
                        let c_sl = &ckv[c_base + t * d_c..c_base + (t + 1) * d_c];
                        let kr_sl = &krv[kr_base + t * d_rope..kr_base + (t + 1) * d_rope];
                        let mut dot = 0.0f32;
                        for k in 0..d_c {
                            dot += qa[k] * c_sl[k];
                        }
                        for r in 0..d_rope {
                            dot += qr[r] * kr_sl[r];
                        }
                        let s = dot * scale;
                        scores[t] = s;
                        if s > m {
                            m = s;
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - m).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum.max(1e-20);
                    let out_sl = &mut out[(bi * h_q + hq) * d_c..(bi * h_q + hq + 1) * d_c];
                    for t in 0..valid_len {
                        let w = scores[t] * inv;
                        let c_sl = &ckv[c_base + t * d_c..c_base + (t + 1) * d_c];
                        for k in 0..d_c {
                            out_sl[k] += w * c_sl[k];
                        }
                    }
                }
            }
            Ok(Tensor::from_raw(
                RawTensor::from_cpu_arc(Arc::new(out), out_shape),
                false,
            ))
        }
        (
            Device::Gpu(ctx),
            Storage::Gpu(qab),
            Storage::Gpu(qrb),
            DeviceF32Buf::Gpu(ckb),
            DeviceF32Buf::Gpu(krb),
        ) => {
            let out_buf = ctx.alloc_f32(b * h_q * d_c);
            if valid_len >= 256 {
                let num_splits: usize = if valid_len >= 1024 { 16 } else { 8 };
                let partial_out = ctx.alloc_f32(b * h_q * num_splits * d_c);
                let partial_lse = ctx.alloc_f32(b * h_q * num_splits);
                #[repr(C)]
                #[derive(Clone, Copy, Pod, Zeroable)]
                struct MlaSplitParams {
                    b: u32,
                    h_q: u32,
                    d_c: u32,
                    d_rope: u32,
                    capacity: u32,
                    valid_len: u32,
                    num_splits: u32,
                    scale: f32,
                }
                #[repr(C)]
                #[derive(Clone, Copy, Pod, Zeroable)]
                struct CombineParams {
                    total_bh: u32,
                    num_splits: u32,
                    d: u32,
                    _pad: u32,
                }
                let sp = MlaSplitParams {
                    b: b as u32,
                    h_q: h_q as u32,
                    d_c: d_c as u32,
                    d_rope: d_rope as u32,
                    capacity: capacity as u32,
                    valid_len: valid_len as u32,
                    num_splits: num_splits as u32,
                    scale,
                };
                ctx.dispatch(
                    "flash_decode_mla_splitk",
                    kv_kernels::FLASH_DECODE_MLA_SPLITK,
                    &[qab, qrb, ckb, krb, &partial_out, &partial_lse],
                    &sp,
                    ((b * h_q) as u32, num_splits as u32, 1),
                );
                let cp = CombineParams {
                    total_bh: (b * h_q) as u32,
                    num_splits: num_splits as u32,
                    d: d_c as u32,
                    _pad: 0,
                };
                ctx.dispatch(
                    "flash_decode_combine",
                    kv_kernels::FLASH_DECODE_COMBINE,
                    &[&partial_out, &partial_lse, &out_buf],
                    &cp,
                    ((b * h_q) as u32, 1, 1),
                );
            } else {
                let params = FlashDecodeMlaParams {
                    b: b as u32,
                    h_q: h_q as u32,
                    d_c: d_c as u32,
                    d_rope: d_rope as u32,
                    capacity: capacity as u32,
                    valid_len: valid_len as u32,
                    scale,
                    _pad: 0,
                };
                ctx.dispatch(
                    "flash_decode_mla_absorbed",
                    kv_kernels::FLASH_DECODE_MLA_ABSORBED,
                    &[qab, qrb, ckb, krb, &out_buf],
                    &params,
                    ((b * h_q) as u32, 1, 1),
                );
            }
            Ok(Tensor::from_raw(
                RawTensor::from_gpu_buf(out_buf, out_shape, qa_raw.device.clone()),
                false,
            ))
        }
        _ => Err(TensorError::DeviceMismatch("q_abs".into(), "mla_cache".into())),
    }
}

/// DeepSeek MLA + INT8 Quantized Latent Cache absorbed Flash-Decode (~30x VRAM reduction!).
#[allow(clippy::too_many_arguments)]
pub fn flash_decode_mla_int8(
    q_abs: &Tensor,
    q_rope: &Tensor,
    c_kv_q: &DeviceU32Buf,
    c_kv_scales: &DeviceF32Buf,
    k_rope_cache: &DeviceF32Buf,
    b: usize,
    h_q: usize,
    d_c: usize,
    d_rope: usize,
    capacity: usize,
    valid_len: usize,
    scale: f32,
) -> Result<Tensor> {
    let qa_raw = q_abs.raw();
    let qr_raw = q_rope.raw();
    let out_shape = Shape::new(vec![b, h_q, 1, d_c]);
    match (
        &qa_raw.device,
        &qa_raw.storage,
        &qr_raw.storage,
        c_kv_q,
        c_kv_scales,
        k_rope_cache,
    ) {
        (
            Device::Cpu,
            Storage::Cpu(qav),
            Storage::Cpu(qrv),
            DeviceU32Buf::Cpu(cqv),
            DeviceF32Buf::Cpu(csv),
            DeviceF32Buf::Cpu(krv),
        ) => {
            let dc4 = d_c / 4;
            let mut out = vec![0.0f32; b * h_q * d_c];
            for bi in 0..b {
                let sc_base = bi * capacity;
                let c_base4 = sc_base * dc4;
                let kr_base = bi * capacity * d_rope;
                for hq in 0..h_q {
                    let qa = &qav[(bi * h_q + hq) * d_c..(bi * h_q + hq + 1) * d_c];
                    let qr = &qrv[(bi * h_q + hq) * d_rope..(bi * h_q + hq + 1) * d_rope];

                    let mut scores = vec![0.0f32; valid_len];
                    let mut m = f32::NEG_INFINITY;
                    for t in 0..valid_len {
                        let cs = csv[sc_base + t];
                        let mut dot_c = 0.0f32;
                        for g in 0..dc4 {
                            let w = cqv[c_base4 + t * dc4 + g];
                            let d0 = g * 4;
                            dot_c += qa[d0] * unpack_i8(w, 0);
                            dot_c += qa[d0 + 1] * unpack_i8(w, 8);
                            dot_c += qa[d0 + 2] * unpack_i8(w, 16);
                            dot_c += qa[d0 + 3] * unpack_i8(w, 24);
                        }
                        let kr_sl = &krv[kr_base + t * d_rope..kr_base + (t + 1) * d_rope];
                        let mut dot_r = 0.0f32;
                        for r in 0..d_rope {
                            dot_r += qr[r] * kr_sl[r];
                        }
                        let s = (dot_c * cs + dot_r) * scale;
                        scores[t] = s;
                        if s > m {
                            m = s;
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - m).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum.max(1e-20);
                    let out_sl = &mut out[(bi * h_q + hq) * d_c..(bi * h_q + hq + 1) * d_c];
                    for t in 0..valid_len {
                        let wp = scores[t] * inv * csv[sc_base + t];
                        for g in 0..dc4 {
                            let w = cqv[c_base4 + t * dc4 + g];
                            let d0 = g * 4;
                            out_sl[d0] += wp * unpack_i8(w, 0);
                            out_sl[d0 + 1] += wp * unpack_i8(w, 8);
                            out_sl[d0 + 2] += wp * unpack_i8(w, 16);
                            out_sl[d0 + 3] += wp * unpack_i8(w, 24);
                        }
                    }
                }
            }
            Ok(Tensor::from_raw(
                RawTensor::from_cpu_arc(Arc::new(out), out_shape),
                false,
            ))
        }
        (
            Device::Gpu(ctx),
            Storage::Gpu(qab),
            Storage::Gpu(qrb),
            DeviceU32Buf::Gpu(cqb),
            DeviceF32Buf::Gpu(csb),
            DeviceF32Buf::Gpu(krb),
        ) => {
            let out_buf = ctx.alloc_f32(b * h_q * d_c);
            let params = FlashDecodeMlaParams {
                b: b as u32,
                h_q: h_q as u32,
                d_c: d_c as u32,
                d_rope: d_rope as u32,
                capacity: capacity as u32,
                valid_len: valid_len as u32,
                scale,
                _pad: 0,
            };
            ctx.dispatch(
                "flash_decode_mla_int8",
                kv_kernels::FLASH_DECODE_MLA_INT8,
                &[qab, qrb, cqb, csb, krb, &out_buf],
                &params,
                ((b * h_q) as u32, 1, 1),
            );
            Ok(Tensor::from_raw(
                RawTensor::from_gpu_buf(out_buf, out_shape, qa_raw.device.clone()),
                false,
            ))
        }
        _ => Err(TensorError::DeviceMismatch("q_abs".into(), "mla_int8_cache".into())),
    }
}

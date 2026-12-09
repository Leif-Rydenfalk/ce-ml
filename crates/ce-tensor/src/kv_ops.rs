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

    /// Write an `f32` slice at element offset `elem_offset` (works on both CPU and GPU).
    pub fn write_slice_at(&mut self, elem_offset: usize, data: &[f32], device: &Device) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        match (self, device) {
            (Self::Cpu(v), _) => {
                v[elem_offset..elem_offset + data.len()].copy_from_slice(data);
                Ok(())
            }
            (Self::Gpu(b), Device::Gpu(ctx)) => {
                ctx.write_f32_at(b, elem_offset, data);
                Ok(())
            }
            _ => Err(TensorError::DeviceMismatch("kv_buf".into(), device.name())),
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

    /// Write a `u32` slice at element offset `elem_offset` (works on both CPU and GPU).
    pub fn write_slice_at(&mut self, elem_offset: usize, data: &[u32], device: &Device) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        match (self, device) {
            (Self::Cpu(v), _) => {
                v[elem_offset..elem_offset + data.len()].copy_from_slice(data);
                Ok(())
            }
            (Self::Gpu(b), Device::Gpu(ctx)) => {
                ctx.write_u32_at(b, elem_offset, data);
                Ok(())
            }
            _ => Err(TensorError::DeviceMismatch("kv_buf".into(), device.name())),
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

// ── 7. Fused GPU TurboQuant (WHT + 3-bit Lloyd-Max + 1-bit QJL) + DuoAttention ──

const TURBO_LLOYD_3BIT: [f32; 8] = [
    -2.1519457, -1.3439093, -0.7560053, -0.2450942,
     0.2450942,  0.7560053,  1.3439093,  2.1519457,
];

#[inline]
fn turbo_rademacher_sign(idx: u32) -> f32 {
    let mut x = idx.wrapping_mul(0x9E3779B9).wrapping_add(0x7F4A7C15);
    x = (x ^ (x >> 16)).wrapping_mul(0x85EBCA6B);
    x = (x ^ (x >> 13)).wrapping_mul(0xC2B2AE35);
    x ^= x >> 16;
    if (x & 1) == 0 { 1.0 } else { -1.0 }
}

#[inline]
fn turbo_wht_inplace(v: &mut [f32]) {
    let n = v.len();
    let mut h = 1usize;
    while h < n {
        let mut i = 0;
        while i < n {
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
    let inv = 1.0 / (n as f32).sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

#[inline]
fn turbo_quant_3bit(z: f32) -> u32 {
    let mut best_i = 0u32;
    let mut best_d = f32::INFINITY;
    for (i, &c) in TURBO_LLOYD_3BIT.iter().enumerate() {
        let d = (z - c).abs();
        if d < best_d {
            best_d = d;
            best_i = i as u32;
        }
    }
    best_i
}

const TURBO_LLOYD_4BIT: [f32; 16] = [
    -2.7326, -2.0690, -1.6180, -1.2562,
    -0.9424, -0.6568, -0.3881, -0.1284,
     0.1284,  0.3881,  0.6568,  0.9424,
     1.2562,  1.6180,  2.0690,  2.7326,
];

#[inline]
fn turbo_quant_4bit(z: f32) -> u32 {
    let mut best_i = 0u32;
    let mut best_d = f32::INFINITY;
    for (i, &c) in TURBO_LLOYD_4BIT.iter().enumerate() {
        let d = (z - c).abs();
        if d < best_d {
            best_d = d;
            best_i = i as u32;
        }
    }
    best_i
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct KvTurboQuantWriteParams {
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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FlashDecodeTurboQuantParams {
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

/// Fused GPU/CPU TurboQuant (WHT + 3-bit Lloyd-Max + 1-bit QJL) + DuoAttention KV cache write.
#[allow(clippy::too_many_arguments)]
pub fn kv_turboquant_write(
    src_k: &Tensor,
    src_v: &Tensor,
    k_packed: &mut DeviceU32Buf,
    v_packed: &mut DeviceU32Buf,
    meta: &mut DeviceF32Buf,
    sink_k: &mut DeviceF32Buf,
    sink_v: &mut DeviceF32Buf,
    b: usize,
    h_kv: usize,
    t_new: usize,
    d: usize,
    capacity: usize,
    start_pos: usize,
    sink_len: usize,
    stream_win: usize,
    recent_fp_len: usize,
    retrieval_mask_bits: u32,
) -> Result<()> {
    if !d.is_power_of_two() || d < 8 || d > 256 {
        return Err(TensorError::InvalidArg(format!(
            "TurboQuant GPU requires power-of-two head_dim in [8, 256], got {d}"
        )));
    }
    let d8 = d / 8;
    let v_words = d8;
    let k_raw = src_k.raw();
    let v_raw = src_v.raw();
    match (
        &k_raw.device,
        &k_raw.storage,
        &v_raw.storage,
        k_packed,
        v_packed,
        meta,
        sink_k,
        sink_v,
    ) {
        (
            Device::Cpu,
            Storage::Cpu(kv),
            Storage::Cpu(vv),
            DeviceU32Buf::Cpu(kp),
            DeviceU32Buf::Cpu(vp),
            DeviceF32Buf::Cpu(mv),
            DeviceF32Buf::Cpu(sk),
            DeviceF32Buf::Cpu(sv),
        ) => {
            let end_pos = start_pos + t_new;
            let stream_cap = sink_len + stream_win;
            let exact_cap = (sink_len + recent_fp_len).max(1);
            let mut buf_a = vec![0.0f32; d];
            let mut buf_b = vec![0.0f32; d];
            let mut idx_a = vec![0u32; d];
            for bi in 0..b {
                for hi in 0..h_kv {
                    let is_ret = ((retrieval_mask_bits >> (hi & 31)) & 1) != 0;
                    for ti in 0..t_new {
                        let logical_pos = start_pos + ti;
                        let slot = if is_ret {
                            logical_pos
                        } else {
                            if logical_pos >= sink_len && logical_pos + stream_win < end_pos {
                                continue;
                            }
                            if logical_pos >= stream_cap {
                                sink_len + ((logical_pos - sink_len) % stream_win.max(1))
                            } else {
                                logical_pos
                            }
                        };
                        if slot >= capacity {
                            continue;
                        }
                        let row = (bi * h_kv + hi) * t_new + ti;
                        let off = row * d;

                        let is_exact_sink = slot < sink_len;
                        let is_exact_recent = !is_exact_sink
                            && recent_fp_len > 0
                            && ((is_ret && logical_pos + recent_fp_len >= end_pos)
                                || (!is_ret && stream_win <= recent_fp_len));
                        let exact_slot = if is_exact_sink {
                            slot
                        } else if is_exact_recent {
                            if is_ret {
                                sink_len + ((logical_pos - sink_len) % recent_fp_len.max(1))
                            } else {
                                slot
                            }
                        } else {
                            0
                        };
                        let exact_off = ((bi * h_kv + hi) * exact_cap + exact_slot) * d;

                        buf_a.copy_from_slice(&kv[off..off + d]);
                        turbo_wht_inplace(&mut buf_a);
                        if is_exact_sink || is_exact_recent {
                            sk[exact_off..exact_off + d].copy_from_slice(&buf_a);
                        }
                        let k_sq: f32 = buf_a.iter().map(|x| x * x).sum();
                        let k_sigma = (k_sq / d as f32).sqrt().max(1e-7);
                        let mut res_sq = 0.0f32;
                        for j in 0..d {
                            let qi = turbo_quant_3bit(buf_a[j] / k_sigma);
                            idx_a[j] = qi;
                            let r = buf_a[j] - TURBO_LLOYD_3BIT[qi as usize] * k_sigma;
                            res_sq += r * r;
                            buf_b[j] = r * turbo_rademacher_sign(j as u32);
                        }
                        let qjl_res_norm = res_sq.sqrt();
                        turbo_wht_inplace(&mut buf_b);

                        let slot_idx = (bi * h_kv + hi) * capacity + slot;
                        let k_dst = slot_idx * d8;
                        for g in 0..d8 {
                            let mut word = 0u32;
                            for r in 0..8 {
                                let dim = g * 8 + r;
                                let sgn_bit = if buf_b[dim] >= 0.0 { 8u32 } else { 0u32 };
                                word |= ((idx_a[dim] & 7) | sgn_bit) << (r * 4);
                            }
                            kp[k_dst + g] = word;
                        }

                        buf_a.copy_from_slice(&vv[off..off + d]);
                        turbo_wht_inplace(&mut buf_a);
                        if is_exact_sink || is_exact_recent {
                            sv[exact_off..exact_off + d].copy_from_slice(&buf_a);
                        }
                        let v_sq: f32 = buf_a.iter().map(|x| x * x).sum();
                        let v_sigma = (v_sq / d as f32).sqrt().max(1e-7);
                        for j in 0..d {
                            idx_a[j] = turbo_quant_4bit(buf_a[j] / v_sigma);
                        }
                        let v_dst = slot_idx * v_words;
                        for g in 0..v_words {
                            let mut word = 0u32;
                            for r in 0..8 {
                                let dim = g * 8 + r;
                                if dim < d {
                                    word |= (idx_a[dim] & 15) << (r * 4);
                                }
                            }
                            vp[v_dst + g] = word;
                        }
                        let m_off = slot_idx * 3;
                        mv[m_off] = k_sigma;
                        mv[m_off + 1] = qjl_res_norm;
                        mv[m_off + 2] = v_sigma;
                    }
                }
            }
            Ok(())
        }
        (
            Device::Gpu(ctx),
            Storage::Gpu(kb),
            Storage::Gpu(vb),
            DeviceU32Buf::Gpu(kpb),
            DeviceU32Buf::Gpu(vpb),
            DeviceF32Buf::Gpu(mb),
            DeviceF32Buf::Gpu(skb),
            DeviceF32Buf::Gpu(svb),
        ) => {
            let total_rows = b * h_kv * t_new;
            let params = KvTurboQuantWriteParams {
                b: b as u32,
                h_kv: h_kv as u32,
                t_new: t_new as u32,
                d: d as u32,
                capacity: capacity as u32,
                start_pos: start_pos as u32,
                sink_len: sink_len as u32,
                stream_win: stream_win as u32,
                retrieval_mask_bits,
                d8: d8 as u32,
                v_words: v_words as u32,
                recent_fp_len: recent_fp_len as u32,
            };
            ctx.dispatch(
                "kv_turboquant_write",
                kv_kernels::KV_TURBOQUANT_WRITE,
                &[kb, vb, kpb, vpb, mb, skb, svb],
                &params,
                (total_rows as u32, 1, 1),
            );
            Ok(())
        }
        _ => Err(TensorError::DeviceMismatch(
            "src_kv".into(),
            "turboquant_cache".into(),
        )),
    }
}

/// Fused GPU/CPU Flash-Decode Attention reading packed 3-bit Lloyd-Max + 1-bit QJL KV directly from VRAM!
#[allow(clippy::too_many_arguments)]
pub fn flash_decode_attn_turboquant(
    q: &Tensor,
    k_packed: &DeviceU32Buf,
    v_packed: &DeviceU32Buf,
    meta: &DeviceF32Buf,
    sink_k: &DeviceF32Buf,
    sink_v: &DeviceF32Buf,
    b: usize,
    h_q: usize,
    h_kv: usize,
    d: usize,
    capacity: usize,
    seq_len: usize,
    sink_len: usize,
    stream_win: usize,
    recent_fp_len: usize,
    retrieval_mask_bits: u32,
    scale: f32,
) -> Result<Tensor> {
    let d8 = d / 8;
    let v_words = d8;
    let q_raw = q.raw();
    let out_shape = Shape::new(vec![b, h_q, 1, d]);
    match (
        &q_raw.device,
        &q_raw.storage,
        k_packed,
        v_packed,
        meta,
        sink_k,
        sink_v,
    ) {
        (
            Device::Cpu,
            Storage::Cpu(qv),
            DeviceU32Buf::Cpu(kp),
            DeviceU32Buf::Cpu(vp),
            DeviceF32Buf::Cpu(mv),
            DeviceF32Buf::Cpu(sk),
            DeviceF32Buf::Cpu(sv),
        ) => {
            let n_rep = h_q / h_kv;
            let qjl_factor = (std::f32::consts::FRAC_PI_2).sqrt() / (d as f32);
            let stream_cap = sink_len + stream_win;
            let exact_cap = (sink_len + recent_fp_len).max(1);
            let mut out = vec![0.0f32; b * h_q * d];
            for bi in 0..b {
                for hq in 0..h_q {
                    let hkv = hq / n_rep;
                    let is_ret = ((retrieval_mask_bits >> (hkv & 31)) & 1) != 0;
                    let valid_len = if is_ret { seq_len } else { seq_len.min(stream_cap) };
                    let q_off = (bi * h_q + hq) * d;
                    let mut q_rot = qv[q_off..q_off + d].to_vec();
                    turbo_wht_inplace(&mut q_rot);
                    let mut q_qjl: Vec<f32> = q_rot
                        .iter()
                        .enumerate()
                        .map(|(j, &x)| x * turbo_rademacher_sign(j as u32))
                        .collect();
                    turbo_wht_inplace(&mut q_qjl);

                    let slot_base = (bi * h_kv + hkv) * capacity;
                    let exact_base = (bi * h_kv + hkv) * exact_cap;
                    let mut scores = vec![0.0f32; valid_len];
                    let mut m = f32::NEG_INFINITY;
                    for t in 0..valid_len {
                        let t_sink = t < sink_len;
                        let t_recent = !t_sink
                            && recent_fp_len > 0
                            && ((is_ret && t + recent_fp_len >= seq_len)
                                || (!is_ret && stream_win <= recent_fp_len));
                        let s = if t_sink || t_recent {
                            let e_slot = if t_recent && is_ret {
                                sink_len + ((t - sink_len) % recent_fp_len.max(1))
                            } else {
                                t
                            };
                            let s_off = (exact_base + e_slot) * d;
                            let dot: f32 = q_rot
                                .iter()
                                .zip(sk[s_off..s_off + d].iter())
                                .map(|(a, b)| a * b)
                                .sum();
                            dot * scale
                        } else {
                            let slot_idx = slot_base + t;
                            let k_sigma = mv[slot_idx * 3];
                            let qjl_res_norm = mv[slot_idx * 3 + 1];
                            let k_off = slot_idx * d8;
                            let mut dot_hat = 0.0f32;
                            let mut dot_qjl = 0.0f32;
                            for g in 0..d8 {
                                let word = kp[k_off + g];
                                let base_d = g * 8;
                                for r in 0..8 {
                                    let nib = (word >> (r * 4)) & 0xF;
                                    let idx3 = (nib & 7) as usize;
                                    let sgn = if (nib & 8) != 0 { 1.0 } else { -1.0 };
                                    let dim = base_d + r;
                                    dot_hat += q_rot[dim] * TURBO_LLOYD_3BIT[idx3];
                                    dot_qjl += q_qjl[dim] * sgn;
                                }
                            }
                            (dot_hat * k_sigma + qjl_factor * qjl_res_norm * dot_qjl) * scale
                        };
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
                    let mut v_acc = vec![0.0f32; d];
                    for t in 0..valid_len {
                        let p = scores[t] * inv;
                        let t_sink = t < sink_len;
                        let t_recent = !t_sink
                            && recent_fp_len > 0
                            && ((is_ret && t + recent_fp_len >= seq_len)
                                || (!is_ret && stream_win <= recent_fp_len));
                        if t_sink || t_recent {
                            let e_slot = if t_recent && is_ret {
                                sink_len + ((t - sink_len) % recent_fp_len.max(1))
                            } else {
                                t
                            };
                            let s_off = (exact_base + e_slot) * d;
                            for di in 0..d {
                                v_acc[di] += p * sv[s_off + di];
                            }
                        } else {
                            let slot_idx = slot_base + t;
                            let wp = p * mv[slot_idx * 3 + 2];
                            let v_off = slot_idx * v_words;
                            for di in 0..d {
                                let word = vp[v_off + (di >> 3)];
                                let idx4 = ((word >> ((di & 7) << 2)) & 15) as usize;
                                v_acc[di] += wp * TURBO_LLOYD_4BIT[idx4];
                            }
                        }
                    }
                    turbo_wht_inplace(&mut v_acc);
                    out[q_off..q_off + d].copy_from_slice(&v_acc);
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
            DeviceU32Buf::Gpu(kpb),
            DeviceU32Buf::Gpu(vpb),
            DeviceF32Buf::Gpu(mb),
            DeviceF32Buf::Gpu(skb),
            DeviceF32Buf::Gpu(svb),
        ) => {
            let out_buf = ctx.alloc_f32(b * h_q * d);
            let params = FlashDecodeTurboQuantParams {
                b: b as u32,
                h_q: h_q as u32,
                h_kv: h_kv as u32,
                d: d as u32,
                capacity: capacity as u32,
                seq_len: seq_len as u32,
                sink_len: sink_len as u32,
                stream_win: stream_win as u32,
                retrieval_mask_bits,
                d8: d8 as u32,
                v_words: v_words as u32,
                recent_fp_len: recent_fp_len as u32,
                scale,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            ctx.dispatch(
                "flash_decode_attn_turboquant",
                kv_kernels::FLASH_DECODE_ATTN_TURBOQUANT,
                &[qb, kpb, vpb, mb, skb, svb, &out_buf],
                &params,
                ((b * h_q) as u32, 1, 1),
            );
            Ok(Tensor::from_raw(
                RawTensor::from_gpu_buf(out_buf, out_shape, q_raw.device.clone()),
                false,
            ))
        }
        _ => Err(TensorError::DeviceMismatch(
            "q".into(),
            "turboquant_cache".into(),
        )),
    }
}

// ── 7. Fused GPU BasinKV / OasisKV WHT-INT4 Hot-Slab Flash-Decode ───────────

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct KvBasinAppendExactParams {
    h_kv: u32,
    d: u32,
    exact_cap: u32,
    dst_slot: u32,
}

/// Zero-readback GPU append of 1 token (`src_k`, `src_v`: `[1, H_kv, 1, D]`) into `exact_kv`
/// (`[H_kv, 2, exact_cap, D]`) at slot `dst_slot`.
pub fn kv_basin_append_exact(
    src_k: &Tensor,
    src_v: &Tensor,
    exact_kv: &mut DeviceF32Buf,
    h_kv: usize,
    d: usize,
    exact_cap: usize,
    dst_slot: usize,
) -> Result<()> {
    let k_raw = src_k.raw();
    let v_raw = src_v.raw();
    match (&k_raw.device, &k_raw.storage, &v_raw.storage, exact_kv) {
        (Device::Gpu(ctx), Storage::Gpu(kb), Storage::Gpu(vb), DeviceF32Buf::Gpu(ekvb)) => {
            let params = KvBasinAppendExactParams {
                h_kv: h_kv as u32,
                d: d as u32,
                exact_cap: exact_cap as u32,
                dst_slot: dst_slot as u32,
            };
            ctx.dispatch(
                "kv_basin_append_exact",
                kv_kernels::KV_BASIN_APPEND_EXACT,
                &[kb, vb, ekvb],
                &params,
                (div_ceil_u32(h_kv * d, 64), 1, 1),
            );
            Ok(())
        }
        _ => Err(TensorError::DeviceMismatch(
            "src_kv".into(),
            "basin_exact_kv".into(),
        )),
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FlashDecodeBasinWht4Params {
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

/// Fused GPU BasinKV / OasisKV Flash-Decode Attention over bounded exact FP32 sinks+recent
/// (`exact_kv`) + bounded `O(1)` GPU hot-page slab of WHT-INT4 packed cold blocks (`hot_kv_q4`, `hot_kv_sc`).
#[allow(clippy::too_many_arguments)]
pub fn flash_decode_attn_basin_wht4(
    q: &Tensor,
    exact_kv: &DeviceF32Buf,
    hot_kv_q4: &DeviceU32Buf,
    hot_kv_sc: &DeviceF32Buf,
    b: usize,
    h_q: usize,
    h_kv: usize,
    d: usize,
    exact_cap: usize,
    n_exact: usize,
    hot_cap: usize,
    n_hot: usize,
    scale: f32,
) -> Result<Tensor> {
    let d8 = d / 8;
    let q_raw = q.raw();
    let out_shape = Shape::new(vec![b, h_q, 1, d]);
    match (
        &q_raw.device,
        &q_raw.storage,
        exact_kv,
        hot_kv_q4,
        hot_kv_sc,
    ) {
        (
            Device::Gpu(ctx),
            Storage::Gpu(qb),
            DeviceF32Buf::Gpu(ekvb),
            DeviceU32Buf::Gpu(hq4b),
            DeviceF32Buf::Gpu(hscb),
        ) => {
            let out_buf = ctx.alloc_f32(b * h_q * d);
            let params = FlashDecodeBasinWht4Params {
                b: b as u32,
                h_q: h_q as u32,
                h_kv: h_kv as u32,
                d: d as u32,
                d8: d8 as u32,
                exact_cap: exact_cap as u32,
                n_exact: n_exact as u32,
                hot_cap: hot_cap as u32,
                n_hot: n_hot as u32,
                scale,
                _p0: 0,
                _p1: 0,
            };
            ctx.dispatch(
                "flash_decode_attn_basin_wht4",
                kv_kernels::FLASH_DECODE_ATTN_BASIN_WHT4,
                &[qb, ekvb, hq4b, hscb, &out_buf],
                &params,
                ((b * h_q) as u32, 1, 1),
            );
            Ok(Tensor::from_raw(
                RawTensor::from_gpu_buf(out_buf, out_shape, q_raw.device.clone()),
                false,
            ))
        }
        _ => Err(TensorError::DeviceMismatch(
            "q".into(),
            "basin_wht4_gpu_slab".into(),
        )),
    }
}

// ── 8. Fused Zero-Readback GPU/CPU KIVI-Q4 Asymmetric KV Ops ────────────────

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct KvKiviWriteResidualParams {
    b: u32,
    h_kv: u32,
    t_src: u32,
    d: u32,
    exact_cap: u32,
    src_tok_off: u32,
    dst_slot_off: u32,
    n_copy: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn kv_kivi_write_residual(
    src_k: &Tensor,
    src_v: &Tensor,
    exact_kv: &mut DeviceF32Buf,
    b: usize,
    h_kv: usize,
    t_src: usize,
    d: usize,
    exact_cap: usize,
    src_tok_off: usize,
    dst_slot_off: usize,
    n_copy: usize,
) -> Result<()> {
    if n_copy == 0 {
        return Ok(());
    }
    let k_raw = src_k.raw();
    let v_raw = src_v.raw();
    match (&k_raw.device, &k_raw.storage, &v_raw.storage, exact_kv) {
        (Device::Cpu, Storage::Cpu(kv), Storage::Cpu(vv), DeviceF32Buf::Cpu(ekv)) => {
            for bh in 0..(b * h_kv) {
                for ti in 0..n_copy {
                    let s_off = (bh * t_src + src_tok_off + ti) * d;
                    let k_dst = ((bh * 2) * exact_cap + dst_slot_off + ti) * d;
                    let v_dst = ((bh * 2 + 1) * exact_cap + dst_slot_off + ti) * d;
                    ekv[k_dst..k_dst + d].copy_from_slice(&kv[s_off..s_off + d]);
                    ekv[v_dst..v_dst + d].copy_from_slice(&vv[s_off..s_off + d]);
                }
            }
            Ok(())
        }
        (Device::Gpu(ctx), Storage::Gpu(kb), Storage::Gpu(vb), DeviceF32Buf::Gpu(ekvb)) => {
            let params = KvKiviWriteResidualParams {
                b: b as u32,
                h_kv: h_kv as u32,
                t_src: t_src as u32,
                d: d as u32,
                exact_cap: exact_cap as u32,
                src_tok_off: src_tok_off as u32,
                dst_slot_off: dst_slot_off as u32,
                n_copy: n_copy as u32,
            };
            ctx.dispatch(
                "kv_kivi_write_residual",
                kv_kernels::KV_KIVI_WRITE_RESIDUAL,
                &[kb, vb, ekvb],
                &params,
                (div_ceil_u32(b * h_kv * n_copy * d, 64), 1, 1),
            );
            Ok(())
        }
        _ => Err(TensorError::DeviceMismatch("src_kv".into(), "kivi_exact".into())),
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct KvKiviQuantizeSrcParams {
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

#[allow(clippy::too_many_arguments)]
pub fn kv_kivi_quantize_src_groups(
    src_k: &Tensor,
    src_v: &Tensor,
    k_packed: &mut DeviceU32Buf,
    v_packed: &mut DeviceU32Buf,
    k_grp_meta: &mut DeviceF32Buf,
    v_tok_meta: &mut DeviceF32Buf,
    b: usize,
    h_kv: usize,
    t_src: usize,
    d: usize,
    capacity: usize,
    max_groups: usize,
    group_size: usize,
    src_tok_off: usize,
    dst_grp_off: usize,
    n_groups: usize,
) -> Result<()> {
    if n_groups == 0 {
        return Ok(());
    }
    let d8 = d / 8;
    let k_raw = src_k.raw();
    let v_raw = src_v.raw();
    match (
        &k_raw.device,
        &k_raw.storage,
        &v_raw.storage,
        k_packed,
        v_packed,
        k_grp_meta,
        v_tok_meta,
    ) {
        (
            Device::Cpu,
            Storage::Cpu(kv),
            Storage::Cpu(vv),
            DeviceU32Buf::Cpu(kp),
            DeviceU32Buf::Cpu(vp),
            DeviceF32Buf::Cpu(km),
            DeviceF32Buf::Cpu(vm),
        ) => {
            for bh in 0..(b * h_kv) {
                for gi in 0..n_groups {
                    let dst_g = dst_grp_off + gi;
                    let s_t0 = src_tok_off + gi * group_size;
                    let d_t0 = dst_g * group_size;
                    let m_base = ((bh * max_groups + dst_g) * 2) * d;
                    for di in 0..d {
                        let mut mn = f32::INFINITY;
                        let mut mx = f32::NEG_INFINITY;
                        for t in 0..group_size {
                            let val = kv[(bh * t_src + s_t0 + t) * d + di];
                            if val < mn { mn = val; }
                            if val > mx { mx = val; }
                        }
                        let sc = ((mx - mn) / 15.0).max(1e-7);
                        km[m_base + di] = mn;
                        km[m_base + d + di] = sc;
                    }
                    for t in 0..group_size {
                        let s_off = (bh * t_src + s_t0 + t) * d;
                        let dst_slot = bh * capacity + d_t0 + t;
                        for g in 0..d8 {
                            let mut kw = 0u32;
                            for r in 0..8 {
                                let di = g * 8 + r;
                                let mn = km[m_base + di];
                                let sc = km[m_base + d + di];
                                let q = ((kv[s_off + di] - mn) / sc).round().clamp(0.0, 15.0) as u32;
                                kw |= (q & 15) << (r * 4);
                            }
                            kp[dst_slot * d8 + g] = kw;
                        }
                        let mut vmin = f32::INFINITY;
                        let mut vmax = f32::NEG_INFINITY;
                        for di in 0..d {
                            let val = vv[s_off + di];
                            if val < vmin { vmin = val; }
                            if val > vmax { vmax = val; }
                        }
                        let vsc = ((vmax - vmin) / 15.0).max(1e-7);
                        vm[dst_slot * 2] = vmin;
                        vm[dst_slot * 2 + 1] = vsc;
                        for g in 0..d8 {
                            let mut vw = 0u32;
                            for r in 0..8 {
                                let di = g * 8 + r;
                                let q = ((vv[s_off + di] - vmin) / vsc).round().clamp(0.0, 15.0) as u32;
                                vw |= (q & 15) << (r * 4);
                            }
                            vp[dst_slot * d8 + g] = vw;
                        }
                    }
                }
            }
            Ok(())
        }
        (
            Device::Gpu(ctx),
            Storage::Gpu(kb),
            Storage::Gpu(vb),
            DeviceU32Buf::Gpu(kpb),
            DeviceU32Buf::Gpu(vpb),
            DeviceF32Buf::Gpu(kmb),
            DeviceF32Buf::Gpu(vmb),
        ) => {
            let params = KvKiviQuantizeSrcParams {
                b: b as u32,
                h_kv: h_kv as u32,
                t_src: t_src as u32,
                d: d as u32,
                d8: d8 as u32,
                capacity: capacity as u32,
                max_groups: max_groups as u32,
                group_size: group_size as u32,
                src_tok_off: src_tok_off as u32,
                dst_grp_off: dst_grp_off as u32,
                n_groups: n_groups as u32,
                _pad: 0,
            };
            ctx.dispatch(
                "kv_kivi_quantize_src",
                kv_kernels::KV_KIVI_QUANTIZE_SRC,
                &[kb, vb, kpb, vpb, kmb, vmb],
                &params,
                ((b * h_kv * n_groups) as u32, 1, 1),
            );
            Ok(())
        }
        _ => Err(TensorError::DeviceMismatch("src_kv".into(), "kivi_q4".into())),
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct KvKiviQuantizeExactParams {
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

#[allow(clippy::too_many_arguments)]
pub fn kv_kivi_quantize_exact_group(
    device: &Device,
    exact_kv: &DeviceF32Buf,
    k_packed: &mut DeviceU32Buf,
    v_packed: &mut DeviceU32Buf,
    k_grp_meta: &mut DeviceF32Buf,
    v_tok_meta: &mut DeviceF32Buf,
    b: usize,
    h_kv: usize,
    exact_cap: usize,
    d: usize,
    capacity: usize,
    max_groups: usize,
    group_size: usize,
    sink_len: usize,
    dst_g: usize,
) -> Result<()> {
    let d8 = d / 8;
    match (device, exact_kv, k_packed, v_packed, k_grp_meta, v_tok_meta) {
        (
            Device::Cpu,
            DeviceF32Buf::Cpu(ekv),
            DeviceU32Buf::Cpu(kp),
            DeviceU32Buf::Cpu(vp),
            DeviceF32Buf::Cpu(km),
            DeviceF32Buf::Cpu(vm),
        ) => {
            for bh in 0..(b * h_kv) {
                let ek_base = (bh * 2) * exact_cap;
                let ev_base = (bh * 2 + 1) * exact_cap;
                let d_t0 = dst_g * group_size;
                let m_base = ((bh * max_groups + dst_g) * 2) * d;
                for di in 0..d {
                    let mut mn = f32::INFINITY;
                    let mut mx = f32::NEG_INFINITY;
                    for t in 0..group_size {
                        let val = ekv[(ek_base + sink_len + t) * d + di];
                        if val < mn { mn = val; }
                        if val > mx { mx = val; }
                    }
                    let sc = ((mx - mn) / 15.0).max(1e-7);
                    km[m_base + di] = mn;
                    km[m_base + d + di] = sc;
                }
                for t in 0..group_size {
                    let ek_off = (ek_base + sink_len + t) * d;
                    let ev_off = (ev_base + sink_len + t) * d;
                    let dst_slot = bh * capacity + d_t0 + t;
                    for g in 0..d8 {
                        let mut kw = 0u32;
                        for r in 0..8 {
                            let di = g * 8 + r;
                            let mn = km[m_base + di];
                            let sc = km[m_base + d + di];
                            let q = ((ekv[ek_off + di] - mn) / sc).round().clamp(0.0, 15.0) as u32;
                            kw |= (q & 15) << (r * 4);
                        }
                        kp[dst_slot * d8 + g] = kw;
                    }
                    let mut vmin = f32::INFINITY;
                    let mut vmax = f32::NEG_INFINITY;
                    for di in 0..d {
                        let val = ekv[ev_off + di];
                        if val < vmin { vmin = val; }
                        if val > vmax { vmax = val; }
                    }
                    let vsc = ((vmax - vmin) / 15.0).max(1e-7);
                    vm[dst_slot * 2] = vmin;
                    vm[dst_slot * 2 + 1] = vsc;
                    for g in 0..d8 {
                        let mut vw = 0u32;
                        for r in 0..8 {
                            let di = g * 8 + r;
                            let q = ((ekv[ev_off + di] - vmin) / vsc).round().clamp(0.0, 15.0) as u32;
                            vw |= (q & 15) << (r * 4);
                        }
                        vp[dst_slot * d8 + g] = vw;
                    }
                }
            }
            Ok(())
        }
        (
            Device::Gpu(ctx),
            DeviceF32Buf::Gpu(ekvb),
            DeviceU32Buf::Gpu(kpb),
            DeviceU32Buf::Gpu(vpb),
            DeviceF32Buf::Gpu(kmb),
            DeviceF32Buf::Gpu(vmb),
        ) => {
            let params = KvKiviQuantizeExactParams {
                b: b as u32,
                h_kv: h_kv as u32,
                exact_cap: exact_cap as u32,
                d: d as u32,
                d8: d8 as u32,
                capacity: capacity as u32,
                max_groups: max_groups as u32,
                group_size: group_size as u32,
                sink_len: sink_len as u32,
                dst_g: dst_g as u32,
                _p0: 0,
                _p1: 0,
            };
            ctx.dispatch(
                "kv_kivi_quantize_exact",
                kv_kernels::KV_KIVI_QUANTIZE_EXACT,
                &[ekvb, kpb, vpb, kmb, vmb],
                &params,
                ((b * h_kv) as u32, 1, 1),
            );
            Ok(())
        }
        _ => Err(TensorError::DeviceMismatch("exact_kv".into(), "kivi_q4".into())),
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FlashDecodeKiviQ4Params {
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

#[allow(clippy::too_many_arguments)]
pub fn flash_decode_attn_kivi_q4(
    q: &Tensor,
    k_packed: &DeviceU32Buf,
    v_packed: &DeviceU32Buf,
    k_grp_meta: &DeviceF32Buf,
    v_tok_meta: &DeviceF32Buf,
    exact_kv: &DeviceF32Buf,
    b: usize,
    h_q: usize,
    h_kv: usize,
    d: usize,
    capacity: usize,
    max_groups: usize,
    group_size: usize,
    n_groups: usize,
    exact_cap: usize,
    n_exact: usize,
    retrieval_mask_bits: u32,
    stream_groups: usize,
    scale: f32,
) -> Result<Tensor> {
    let d8 = d / 8;
    let q_raw = q.raw();
    let out_shape = Shape::new(vec![b, h_q, 1, d]);
    match (
        &q_raw.device,
        &q_raw.storage,
        k_packed,
        v_packed,
        k_grp_meta,
        v_tok_meta,
        exact_kv,
    ) {
        (
            Device::Cpu,
            Storage::Cpu(qv),
            DeviceU32Buf::Cpu(kp),
            DeviceU32Buf::Cpu(vp),
            DeviceF32Buf::Cpu(km),
            DeviceF32Buf::Cpu(vm),
            DeviceF32Buf::Cpu(ekv),
        ) => {
            let n_rep = h_q / h_kv;
            let n_quant = n_groups * group_size;
            let mut out = vec![0.0f32; b * h_q * d];
            for bi in 0..b {
                for hq in 0..h_q {
                    let hkv = hq / n_rep;
                    let bh_kv = bi * h_kv + hkv;
                    let q_row = &qv[(bi * h_q + hq) * d..(bi * h_q + hq + 1) * d];
                    let ek_base = (bh_kv * 2) * exact_cap * d;
                    let ev_base = (bh_kv * 2 + 1) * exact_cap * d;
                    let slot_base = bh_kv * capacity;

                    let mut scores = Vec::with_capacity(n_exact + n_quant);
                    let mut m = f32::NEG_INFINITY;
                    for t in 0..n_exact {
                        let dot: f32 = q_row
                            .iter()
                            .zip(ekv[ek_base + t * d..ek_base + (t + 1) * d].iter())
                            .map(|(a, b)| a * b)
                            .sum();
                        let s = dot * scale;
                        scores.push(s);
                        if s > m { m = s; }
                    }
                    let is_ret = ((retrieval_mask_bits >> (hkv & 31)) & 1) != 0;
                    let g_start = if is_ret || stream_groups == 0 || n_groups <= stream_groups {
                        0
                    } else {
                        n_groups - stream_groups
                    };
                    for grp in g_start..n_groups {
                        let m_base = ((bh_kv * max_groups + grp) * 2) * d;
                        let q_kmin: f32 = (0..d).map(|j| q_row[j] * km[m_base + j]).sum();
                        let t0 = grp * group_size;
                        for k in 0..group_size {
                            let slot = slot_base + t0 + k;
                            let mut dot = q_kmin;
                            for g in 0..d8 {
                                let w = kp[slot * d8 + g];
                                for r in 0..8 {
                                    let j = g * 8 + r;
                                    let nib = ((w >> (r * 4)) & 15) as f32;
                                    dot += q_row[j] * km[m_base + d + j] * nib;
                                }
                            }
                            let s = dot * scale;
                            scores.push(s);
                            if s > m { m = s; }
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - m).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum.max(1e-20);
                    let o_row = &mut out[(bi * h_q + hq) * d..(bi * h_q + hq + 1) * d];
                    let mut idx = 0usize;
                    for t in 0..n_exact {
                        let w = scores[idx] * inv;
                        idx += 1;
                        let vs = &ekv[ev_base + t * d..ev_base + (t + 1) * d];
                        for j in 0..d { o_row[j] += w * vs[j]; }
                    }
                    for t in (g_start * group_size)..n_quant {
                        let w = scores[idx] * inv;
                        idx += 1;
                        let slot = slot_base + t;
                        let vmin = vm[slot * 2];
                        let vsc = vm[slot * 2 + 1];
                        for g in 0..d8 {
                            let word = vp[slot * d8 + g];
                            for r in 0..8 {
                                let j = g * 8 + r;
                                let nib = ((word >> (r * 4)) & 15) as f32;
                                o_row[j] += w * (vmin + vsc * nib);
                            }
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
            DeviceU32Buf::Gpu(kpb),
            DeviceU32Buf::Gpu(vpb),
            DeviceF32Buf::Gpu(kmb),
            DeviceF32Buf::Gpu(vmb),
            DeviceF32Buf::Gpu(ekvb),
        ) => {
            let out_buf = ctx.alloc_f32(b * h_q * d);
            let params = FlashDecodeKiviQ4Params {
                b: b as u32,
                h_q: h_q as u32,
                h_kv: h_kv as u32,
                d: d as u32,
                d8: d8 as u32,
                capacity: capacity as u32,
                max_groups: max_groups as u32,
                group_size: group_size as u32,
                n_groups: n_groups as u32,
                exact_cap: exact_cap as u32,
                n_exact: n_exact as u32,
                scale,
                retrieval_mask_bits,
                stream_groups: stream_groups as u32,
                _pad0: 0,
                _pad1: 0,
            };
            ctx.dispatch(
                "flash_decode_attn_kivi_q4",
                kv_kernels::FLASH_DECODE_ATTN_KIVI_Q4,
                &[qb, kpb, vpb, kmb, vmb, ekvb, &out_buf],
                &params,
                ((b * h_q) as u32, 1, 1),
            );
            Ok(Tensor::from_raw(
                RawTensor::from_gpu_buf(out_buf, out_shape, q_raw.device.clone()),
                false,
            ))
        }
        _ => Err(TensorError::DeviceMismatch("q".into(), "kivi_q4_gpu".into())),
    }
}

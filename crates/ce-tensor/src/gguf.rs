//! Zero-copy `mmap` GGUF v2/v3 reader + fused `Q4_K_M` (`Q4_K`, `Q6_K`) and `Q8_0`
//! SIMD (x86_64 AVX2+FMA / Rayon) and `wgpu` (Pascal warp-32 WGSL) dequant-GEMV microkernels.
//!
//! Zero intermediate FP32 weight materialization:
//! - On CPU, rows are streamed directly from the OS page cache (`libc::mmap` read-only slice)
//!   into AVX2+FMA vector registers and dotted against the activation vector `x`.
//! - On GPU (`wgpu`), raw GGML quantized bytes are uploaded directly as `array<u32>` storage buffers
//!   and dequantized on-the-fly in warp-32 GPU registers (`GGUF_Q4_K_GEMV_WARP32`, `GGUF_Q8_0_GEMV_WARP32`,
//!   `GGUF_Q6_K_GEMV_WARP32`).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::device::Device;
use crate::error::{Result, TensorError};
use crate::gpu::gguf_kernels;
#[cfg(not(target_arch = "wasm32"))]
use crate::gpu::GpuBuffer;
use crate::shape::Shape;
use crate::storage::{RawTensor, Storage};
use crate::tensor::Tensor;

// ─────────────────────────────────────────────────────────────────────────────
// 1. Zero-Copy Read-Only Memory-Mapped File (`MmapFile`)
// ─────────────────────────────────────────────────────────────────────────────

/// Zero-copy read-only memory mapping of a model file (GGUF / weights).
pub struct MmapFile {
    #[cfg(unix)]
    ptr: *const u8,
    #[cfg(unix)]
    len: usize,
    #[cfg(not(unix))]
    data: Vec<u8>,
}

// SAFETY: The mapping is immutable (`PROT_READ`, `MAP_PRIVATE`) for its entire lifetime.
#[cfg(unix)]
unsafe impl Send for MmapFile {}
#[cfg(unix)]
unsafe impl Sync for MmapFile {}

impl MmapFile {
    #[cfg(unix)]
    pub fn open(path: impl AsRef<Path>) -> Result<Arc<Self>> {
        use std::os::unix::io::AsRawFd;
        let file = std::fs::File::open(path.as_ref())?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(TensorError::InvalidArg("GGUF path must be a regular file".into()));
        }
        let len = usize::try_from(meta.len())
            .map_err(|_| TensorError::InvalidArg("file too large for address space".into()))?;
        if len == 0 {
            return Err(TensorError::InvalidArg("cannot mmap empty file".into()));
        }
        // SAFETY: Valid open fd, read-only private mapping, checked against MAP_FAILED.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(TensorError::Io(std::io::Error::last_os_error()));
        }
        Ok(Arc::new(Self {
            ptr: ptr as *const u8,
            len,
        }))
    }

    #[cfg(not(unix))]
    pub fn open(path: impl AsRef<Path>) -> Result<Arc<Self>> {
        let data = std::fs::read(path.as_ref())?;
        Ok(Arc::new(Self { data }))
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        #[cfg(unix)]
        unsafe {
            std::slice::from_raw_parts(self.ptr, self.len)
        }
        #[cfg(not(unix))]
        &self.data
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Advise the OS page cache to prefetch a byte range (e.g., active MoE expert weights).
    #[cfg(unix)]
    pub fn prefetch_range(&self, offset: usize, len: usize) {
        if offset >= self.len || len == 0 {
            return;
        }
        let clamped = len.min(self.len - offset);
        unsafe {
            let addr = self.ptr.add(offset) as *mut libc::c_void;
            let _ = libc::madvise(addr, clamped, libc::MADV_WILLNEED);
        }
    }

    #[cfg(not(unix))]
    pub fn prefetch_range(&self, _offset: usize, _len: usize) {}
}

#[cfg(unix)]
impl Drop for MmapFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                let _ = libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

impl std::fmt::Debug for MmapFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmapFile").field("len", &self.len()).finish()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. GGML Quantization Types & IEEE-754 f16 Helpers
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            other => Err(TensorError::InvalidArg(format!(
                "unsupported GGML tensor type id {other}"
            ))),
        }
    }

    #[inline]
    pub const fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 => 1,
            Self::Q4_0 | Self::Q8_0 => 32,
            Self::Q4K | Self::Q5K | Self::Q6K => 256,
        }
    }

    #[inline]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Q4_0 => 18,
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
        }
    }

    pub fn byte_len_for_elems(self, n_elems: usize) -> Result<usize> {
        let bs = self.block_size();
        if n_elems % bs != 0 {
            return Err(TensorError::InvalidArg(format!(
                "{self:?} expects elements divisible by {bs}, got {n_elems}"
            )));
        }
        (n_elems / bs)
            .checked_mul(self.block_bytes())
            .ok_or_else(|| TensorError::InvalidArg("tensor byte_len overflow".into()))
    }
}

#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    let s = ((bits >> 15) as u32) << 31;
    let e = ((bits >> 10) & 0x1F) as u32;
    let m = (bits & 0x03FF) as u32;
    if e == 0 {
        if m == 0 {
            f32::from_bits(s)
        } else {
            let v = (m as f32) * (1.0f32 / 16_777_216.0f32); // 2^-24
            if s != 0 { -v } else { v }
        }
    } else if e == 31 {
        f32::from_bits(s | 0x7F80_0000 | (m << 13))
    } else {
        f32::from_bits(s | ((e + 112) << 23) | (m << 13))
    }
}

#[inline(always)]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - exp + 13);
        return sign | (m as u16);
    }
    if exp >= 31 {
        return sign | 0x7BFF; // clamp to max finite f16
    }
    let rounded = (mant + 0x0000_1000) >> 13;
    if rounded >= 0x0400 {
        sign | (((exp as u16) + 1) << 10)
    } else {
        sign | ((exp as u16) << 10) | (rounded as u16)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 3. GGUF v2/v3 Zero-Copy Parser
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArraySummary { elem_type: u32, len: u64 },
}

#[derive(Clone, Debug)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<usize>, // GGML order: dims[0] = inner (K), dims[1] = outer (N) for 2D weights
    pub ggml_type: GgmlType,
    pub rel_offset: usize,
    pub abs_offset: usize,
    pub byte_len: usize,
}

impl GgufTensorInfo {
    pub fn numel(&self) -> usize {
        self.dims.iter().product()
    }
}

struct SliceReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> SliceReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| TensorError::InvalidArg("GGUF offset overflow".into()))?;
        let s = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| TensorError::InvalidArg("GGUF unexpected EOF".into()))?;
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn string(&mut self) -> Result<String> {
        const MAX_GGUF_STR_LEN: usize = 16 * 1024 * 1024;
        let n = usize::try_from(self.u64()?)
            .map_err(|_| TensorError::InvalidArg("GGUF string len overflow".into()))?;
        if n > MAX_GGUF_STR_LEN {
            return Err(TensorError::InvalidArg(format!(
                "GGUF string length {n} exceeds limit {MAX_GGUF_STR_LEN}"
            )));
        }
        let b = self.take(n)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }
    fn skip_string(&mut self) -> Result<()> {
        let n = usize::try_from(self.u64()?)
            .map_err(|_| TensorError::InvalidArg("GGUF string len overflow".into()))?;
        let _ = self.take(n)?;
        Ok(())
    }
    fn value(&mut self, vtype: u32) -> Result<GgufValue> {
        Ok(match vtype {
            0 => GgufValue::U8(self.u8()?),
            1 => GgufValue::I8(self.u8()? as i8),
            2 => GgufValue::U16(self.u16()?),
            3 => GgufValue::I16(self.u16()? as i16),
            4 => GgufValue::U32(self.u32()?),
            5 => GgufValue::I32(self.u32()? as i32),
            6 => GgufValue::F32(self.f32()?),
            7 => GgufValue::Bool(self.u8()? != 0),
            8 => GgufValue::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let cnt = self.u64()?;
                match et {
                    8 => {
                        const MAX_GGUF_ARRAY_LEN: u64 = 4_194_304;
                        if cnt > MAX_GGUF_ARRAY_LEN {
                            return Err(TensorError::InvalidArg(format!(
                                "GGUF string array length {cnt} exceeds limit {MAX_GGUF_ARRAY_LEN}"
                            )));
                        }
                        for _ in 0..cnt {
                            self.skip_string()?;
                        }
                    }
                    0 | 1 | 7 => {
                        let _ = self.take(usize::try_from(cnt).map_err(|_| TensorError::InvalidArg("arr overflow".into()))?)?;
                    }
                    2 | 3 => {
                        let bytes = cnt.checked_mul(2).and_then(|x| usize::try_from(x).ok())
                            .ok_or_else(|| TensorError::InvalidArg("arr overflow".into()))?;
                        let _ = self.take(bytes)?;
                    }
                    4 | 5 | 6 => {
                        let bytes = cnt.checked_mul(4).and_then(|x| usize::try_from(x).ok())
                            .ok_or_else(|| TensorError::InvalidArg("arr overflow".into()))?;
                        let _ = self.take(bytes)?;
                    }
                    10 | 11 | 12 => {
                        let bytes = cnt.checked_mul(8).and_then(|x| usize::try_from(x).ok())
                            .ok_or_else(|| TensorError::InvalidArg("arr overflow".into()))?;
                        let _ = self.take(bytes)?;
                    }
                    _ => return Err(TensorError::InvalidArg(format!("unsupported GGUF array elem type {et}"))),
                }
                GgufValue::ArraySummary { elem_type: et, len: cnt }
            }
            10 => GgufValue::U64(self.u64()?),
            11 => GgufValue::I64(self.u64()? as i64),
            12 => GgufValue::F64(self.f64()?),
            other => return Err(TensorError::InvalidArg(format!("unsupported GGUF value type {other}"))),
        })
    }
}

/// Zero-copy memory-mapped GGUF v2/v3 file handle.
#[derive(Debug)]
pub struct GgufFile {
    pub mmap: Arc<MmapFile>,
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    pub data_offset: usize,
}

impl GgufFile {
    pub fn open_mmap(path: impl AsRef<Path>) -> Result<Self> {
        let mmap = MmapFile::open(path)?;
        let buf = mmap.as_slice();
        let mut r = SliceReader::new(buf);
        let magic = r.take(4)?;
        if magic != b"GGUF" {
            return Err(TensorError::InvalidArg("not a GGUF file (bad magic)".into()));
        }
        let version = r.u32()?;
        if version < 2 || version > 3 {
            return Err(TensorError::InvalidArg(format!("unsupported GGUF version {version}")));
        }
        const MAX_GGUF_KV: usize = 65_536;
        const MAX_GGUF_TENSORS: usize = 131_072;
        const MAX_GGUF_ALIGNMENT: usize = 65_536;

        let n_tensors = usize::try_from(r.u64()?)
            .map_err(|_| TensorError::InvalidArg("GGUF n_tensors overflow".into()))?;
        let n_kv = usize::try_from(r.u64()?)
            .map_err(|_| TensorError::InvalidArg("GGUF n_kv overflow".into()))?;
        if n_tensors > MAX_GGUF_TENSORS || n_kv > MAX_GGUF_KV {
            return Err(TensorError::InvalidArg(format!(
                "GGUF header counts out of bounds (n_tensors={n_tensors}, n_kv={n_kv})"
            )));
        }

        let mut metadata = HashMap::with_capacity(n_kv.min(4096));
        for _ in 0..n_kv {
            let k = r.string()?;
            let vt = r.u32()?;
            let v = r.value(vt)?;
            metadata.insert(k, v);
        }

        let alignment = match metadata.get("general.alignment") {
            None => 32usize,
            Some(GgufValue::U32(a)) => {
                let a = *a as usize;
                if a == 0 || a > MAX_GGUF_ALIGNMENT || !a.is_power_of_two() {
                    return Err(TensorError::InvalidArg(format!(
                        "invalid GGUF general.alignment {a} (must be power of 2 in 1..={MAX_GGUF_ALIGNMENT})"
                    )));
                }
                a
            }
            Some(GgufValue::U64(a)) => {
                let a = usize::try_from(*a).map_err(|_| {
                    TensorError::InvalidArg(format!("GGUF general.alignment overflow: {a}"))
                })?;
                if a == 0 || a > MAX_GGUF_ALIGNMENT || !a.is_power_of_two() {
                    return Err(TensorError::InvalidArg(format!(
                        "invalid GGUF general.alignment {a} (must be power of 2 in 1..={MAX_GGUF_ALIGNMENT})"
                    )));
                }
                a
            }
            Some(other) => {
                return Err(TensorError::InvalidArg(format!(
                    "invalid GGUF general.alignment type: {other:?}"
                )));
            }
        };

        let mut raw_infos = Vec::with_capacity(n_tensors.min(16384));
        for _ in 0..n_tensors {
            let name = r.string()?;
            let n_dims = r.u32()? as usize;
            if n_dims == 0 || n_dims > 8 {
                return Err(TensorError::InvalidArg(format!("bad GGUF n_dims {n_dims} for {name}")));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                let d = usize::try_from(r.u64()?)
                    .map_err(|_| TensorError::InvalidArg("GGUF dim overflow".into()))?;
                if d == 0 {
                    return Err(TensorError::InvalidArg(format!(
                        "zero dimension in GGUF tensor `{name}`"
                    )));
                }
                dims.push(d);
            }
            let tt = GgmlType::from_u32(r.u32()?)?;
            let rel_offset = usize::try_from(r.u64()?)
                .map_err(|_| TensorError::InvalidArg("GGUF tensor offset overflow".into()))?;
            let bs = tt.block_size();
            if dims[0] % bs != 0 {
                return Err(TensorError::InvalidArg(format!(
                    "GGUF tensor `{name}` inner dim {} not divisible by {tt:?} block size {bs}",
                    dims[0]
                )));
            }
            let numel: usize = dims
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| TensorError::InvalidArg("GGUF numel overflow".into()))?;
            let byte_len = tt.byte_len_for_elems(numel)?;
            raw_infos.push((name, dims, tt, rel_offset, byte_len));
        }

        let rem = r.pos % alignment;
        let pad = if rem == 0 { 0 } else { alignment - rem };
        let data_offset = r
            .pos
            .checked_add(pad)
            .ok_or_else(|| TensorError::InvalidArg("GGUF data_offset overflow".into()))?;
        if data_offset > buf.len() {
            return Err(TensorError::InvalidArg(format!(
                "GGUF data_offset {data_offset} exceeds file length {}",
                buf.len()
            )));
        }

        let mut tensors = HashMap::with_capacity(raw_infos.len());
        for (name, dims, ggml_type, rel_offset, byte_len) in raw_infos {
            let abs_offset = data_offset
                .checked_add(rel_offset)
                .ok_or_else(|| TensorError::InvalidArg("GGUF abs_offset overflow".into()))?;
            let end = abs_offset
                .checked_add(byte_len)
                .ok_or_else(|| TensorError::InvalidArg("GGUF tensor end overflow".into()))?;
            if end > buf.len() {
                return Err(TensorError::InvalidArg(format!(
                    "GGUF tensor `{name}` out of bounds ({end} > {})",
                    buf.len()
                )));
            }
            if tensors.contains_key(&name) {
                return Err(TensorError::InvalidArg(format!(
                    "duplicate GGUF tensor name `{name}`"
                )));
            }
            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    dims,
                    ggml_type,
                    rel_offset,
                    abs_offset,
                    byte_len,
                },
            );
        }

        Ok(Self {
            mmap,
            version,
            metadata,
            tensors,
            data_offset,
        })
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        match self.metadata.get(key)? {
            GgufValue::U64(v) => Some(*v),
            GgufValue::U32(v) => Some(*v as u64),
            GgufValue::I32(v) if *v >= 0 => Some(*v as u64),
            GgufValue::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        match self.metadata.get(key)? {
            GgufValue::F32(v) => Some(*v),
            GgufValue::F64(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.metadata.get(key)? {
            GgufValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn tensor_info(&self, name: &str) -> Result<&GgufTensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| TensorError::InvalidArg(format!("GGUF tensor not found: {name}")))
    }

    /// Zero-copy raw byte slice of a tensor directly inside the memory-mapped GGUF file.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self.tensor_info(name)?;
        Ok(&self.mmap.as_slice()[info.abs_offset..info.abs_offset + info.byte_len])
    }

    /// Load a 1D F32/F16 tensor (such as RMSNorm weights) into a `Vec<f32>`.
    pub fn load_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.tensor_info(name)?;
        let bytes = &self.mmap.as_slice()[info.abs_offset..info.abs_offset + info.byte_len];
        dequantize_row_to_f32(info.ggml_type, bytes, info.numel())
    }

    /// Build a zero-copy `GgufQuantMatrix` view over a 2D weight tensor `[K, N]` in GGML order
    /// (`out_features = dims[1]`, `in_features = dims[0]`).
    pub fn matrix_mmap(&self, name: &str) -> Result<GgufQuantMatrix> {
        let info = self.tensor_info(name)?;
        if info.dims.len() != 2 {
            return Err(TensorError::InvalidShape(format!(
                "GGUF tensor `{name}` is not 2D: {:?}",
                info.dims
            )));
        }
        let in_features = info.dims[0];
        let out_features = info.dims[1];
        Ok(GgufQuantMatrix {
            ggml_type: info.ggml_type,
            out_features,
            in_features,
            storage: GgufStorage::MmapSlice {
                mmap: Arc::clone(&self.mmap),
                offset: info.abs_offset,
                byte_len: info.byte_len,
            },
            device: Device::Cpu,
        })
    }

    /// Zero-copy embedding row lookup for token `tid` without dequantizing the whole vocab table!
    pub fn embed_row_f32(&self, name: &str, token_id: usize) -> Result<Vec<f32>> {
        let info = self.tensor_info(name)?;
        if info.dims.len() != 2 {
            return Err(TensorError::InvalidShape(format!("embedding `{name}` not 2D")));
        }
        let d_model = info.dims[0];
        let vocab = info.dims[1];
        let tid = token_id % vocab.max(1);
        let row_bytes = info.ggml_type.byte_len_for_elems(d_model)?;
        let off = info.abs_offset + tid * row_bytes;
        let slice = &self.mmap.as_slice()[off..off + row_bytes];
        dequantize_row_to_f32(info.ggml_type, slice, d_model)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 4. Fused CPU Dequant-Dot Microkernels (Q8_0, Q4_K, Q6_K, F32, F16) + AVX2+FMA
// ─────────────────────────────────────────────────────────────────────────────

#[inline(always)]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Scalar fused Q8_0 dot product (`block_q8_0`: 34 bytes / 32 weights).
#[inline]
pub fn dot_q8_0_scalar(row: &[u8], x: &[f32]) -> f32 {
    let n_blocks = x.len() / 32;
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let blk = &row[b * 34..b * 34 + 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let xb = &x[b * 32..b * 32 + 32];
        let mut s = 0.0f32;
        for i in 0..32 {
            s += xb[i] * ((blk[2 + i] as i8) as f32);
        }
        acc += d * s;
    }
    acc
}

/// x86_64 AVX2+FMA fused Q8_0 dequant-dot microkernel (processes 32 weights per 4 FMAs!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q8_0_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let n_blocks = x.len() / 32;
        let mut acc = _mm256_setzero_ps();
        let rptr = row.as_ptr();
        let xptr = x.as_ptr();
        for b in 0..n_blocks {
            let bptr = rptr.add(b * 34);
            let d = f16_to_f32(u16::from_le_bytes([*bptr, *bptr.add(1)]));
            let vd = _mm256_set1_ps(d);
            let qptr = bptr.add(2);
            let xp = xptr.add(b * 32);

            let mut bsum = _mm256_setzero_ps();
            for g in 0..4 {
                let q8 = _mm_loadl_epi64(qptr.add(g * 8) as *const __m128i);
                let q32 = _mm256_cvtepi8_epi32(q8);
                let qf = _mm256_cvtepi32_ps(q32);
                let xf = _mm256_loadu_ps(xp.add(g * 8));
                bsum = _mm256_fmadd_ps(qf, xf, bsum);
            }
            acc = _mm256_fmadd_ps(vd, bsum, acc);
        }
        hsum256_ps(acc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[inline]
pub fn dot_q8_0(row: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_q8_0_avx2(row, x) };
        }
    }
    dot_q8_0_scalar(row, x)
}

/// Scalar fused Q4_K dot product (`block_q4_K`: 144 bytes / 256 weights).
#[inline]
pub fn dot_q4_k_scalar(row: &[u8], x: &[f32]) -> f32 {
    let n_blocks = x.len() / 256;
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let blk = &row[b * 144..b * 144 + 144];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let xb = &x[b * 256..b * 256 + 256];

        for c in 0..4 {
            let (sc0, m0) = get_scale_min_k4(c * 2, scales);
            let (sc1, m1) = get_scale_min_k4(c * 2 + 1, scales);
            let d0 = d * (sc0 as f32);
            let min0 = dmin * (m0 as f32);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);

            let q_chunk = &qs[c * 32..c * 32 + 32];
            let x_lo = &xb[c * 64..c * 64 + 32];
            let x_hi = &xb[c * 64 + 32..c * 64 + 64];

            let mut dot0 = 0.0f32;
            let mut sumx0 = 0.0f32;
            let mut dot1 = 0.0f32;
            let mut sumx1 = 0.0f32;
            for l in 0..32 {
                let qb = q_chunk[l];
                let ql = (qb & 0x0F) as f32;
                let qh = (qb >> 4) as f32;
                dot0 += x_lo[l] * ql;
                sumx0 += x_lo[l];
                dot1 += x_hi[l] * qh;
                sumx1 += x_hi[l];
            }
            acc += d0 * dot0 - min0 * sumx0 + d1 * dot1 - min1 * sumx1;
        }
    }
    acc
}

/// x86_64 AVX2+FMA fused Q4_K dequant-dot microkernel (direct from zero-copy mmap bytes!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_k_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let n_blocks = x.len() / 256;
        let mask_lo = _mm256_set1_epi32(0x0F);
        let mut total = _mm256_setzero_ps();
        let rptr = row.as_ptr();
        let xptr = x.as_ptr();

        for b in 0..n_blocks {
            let blk = std::slice::from_raw_parts(rptr.add(b * 144), 144);
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let qptr = blk.as_ptr().add(16);
            let xp_blk = xptr.add(b * 256);

            for c in 0..4 {
                let (sc0, m0) = get_scale_min_k4(c * 2, scales);
                let (sc1, m1) = get_scale_min_k4(c * 2 + 1, scales);
                let vd0 = _mm256_set1_ps(d * (sc0 as f32));
                let vmin0 = _mm256_set1_ps(dmin * (m0 as f32));
                let vd1 = _mm256_set1_ps(d * (sc1 as f32));
                let vmin1 = _mm256_set1_ps(dmin * (m1 as f32));

                let qc = qptr.add(c * 32);
                let xlo = xp_blk.add(c * 64);
                let xhi = xp_blk.add(c * 64 + 32);

                let mut dot0 = _mm256_setzero_ps();
                let mut sumx0 = _mm256_setzero_ps();
                let mut dot1 = _mm256_setzero_ps();
                let mut sumx1 = _mm256_setzero_ps();

                for g in 0..4 {
                    let bytes8 = _mm_loadl_epi64(qc.add(g * 8) as *const __m128i);
                    let u32_8 = _mm256_cvtepu8_epi32(bytes8);
                    let lo_f = _mm256_cvtepi32_ps(_mm256_and_si256(u32_8, mask_lo));
                    let hi_f = _mm256_cvtepi32_ps(_mm256_srli_epi32(u32_8, 4));

                    let vx0 = _mm256_loadu_ps(xlo.add(g * 8));
                    let vx1 = _mm256_loadu_ps(xhi.add(g * 8));

                    dot0 = _mm256_fmadd_ps(lo_f, vx0, dot0);
                    sumx0 = _mm256_add_ps(sumx0, vx0);
                    dot1 = _mm256_fmadd_ps(hi_f, vx1, dot1);
                    sumx1 = _mm256_add_ps(sumx1, vx1);
                }
                total = _mm256_fmadd_ps(vd0, dot0, total);
                total = _mm256_fnmadd_ps(vmin0, sumx0, total);
                total = _mm256_fmadd_ps(vd1, dot1, total);
                total = _mm256_fnmadd_ps(vmin1, sumx1, total);
            }
        }
        hsum256_ps(total)
    }
}

#[inline]
pub fn dot_q4_k(row: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_q4_k_avx2(row, x) };
        }
    }
    dot_q4_k_scalar(row, x)
}

/// Fused Q6_K dot product (`block_q6_K`: 210 bytes / 256 weights).
#[inline]
pub fn dot_q6_k(row: &[u8], x: &[f32]) -> f32 {
    let n_blocks = x.len() / 256;
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let blk = &row[b * 210..b * 210 + 210];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let xb = &x[b * 256..b * 256 + 256];
        let mut b_acc = 0.0f32;
        for half in 0..2 {
            let ql = &blk[half * 64..half * 64 + 64];
            let qh = &blk[128 + half * 32..128 + half * 32 + 32];
            let sc = &blk[192 + half * 8..192 + half * 8 + 8];
            let xh = &xb[half * 128..half * 128 + 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32) as f32;
                let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32) as f32;
                let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32) as f32;
                let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32) as f32;
                b_acc += xh[l] * ((sc[is] as i8) as f32) * q1;
                b_acc += xh[l + 32] * ((sc[is + 2] as i8) as f32) * q2;
                b_acc += xh[l + 64] * ((sc[is + 4] as i8) as f32) * q3;
                b_acc += xh[l + 96] * ((sc[is + 6] as i8) as f32) * q4;
            }
        }
        acc += d * b_acc;
    }
    acc
}

/// Fused Q5_K dot product (`block_q5_K`: 176 bytes / 256 weights).
#[inline]
pub fn dot_q5_k(row: &[u8], x: &[f32]) -> f32 {
    let n_blocks = x.len() / 256;
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let blk = &row[b * 176..b * 176 + 176];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let xb = &x[b * 256..b * 256 + 256];
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for c in 0..4 {
            let (sc0, m0) = get_scale_min_k4(c * 2, scales);
            let (sc1, m1) = get_scale_min_k4(c * 2 + 1, scales);
            let d0 = d * (sc0 as f32);
            let min0 = dmin * (m0 as f32);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let qc = &qs[c * 32..c * 32 + 32];
            let xlo = &xb[c * 64..c * 64 + 32];
            let xhi = &xb[c * 64 + 32..c * 64 + 64];
            for l in 0..32 {
                let q_lo = ((qc[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 }) as f32;
                let q_hi = ((qc[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 }) as f32;
                acc += xlo[l] * (d0 * q_lo - min0) + xhi[l] * (d1 * q_hi - min1);
            }
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    acc
}

#[inline]
fn dot_f32_bytes(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (ch, &xv) in row.chunks_exact(4).zip(x.iter()) {
        acc += f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) * xv;
    }
    acc
}

#[inline]
fn dot_f16_bytes(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (ch, &xv) in row.chunks_exact(2).zip(x.iter()) {
        acc += f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])) * xv;
    }
    acc
}

#[inline]
fn dot_row_dispatch(tt: GgmlType, row: &[u8], x: &[f32]) -> Result<f32> {
    match tt {
        GgmlType::Q4K => Ok(dot_q4_k(row, x)),
        GgmlType::Q8_0 => Ok(dot_q8_0(row, x)),
        GgmlType::Q6K => Ok(dot_q6_k(row, x)),
        GgmlType::Q5K => Ok(dot_q5_k(row, x)),
        GgmlType::F32 => Ok(dot_f32_bytes(row, x)),
        GgmlType::F16 => Ok(dot_f16_bytes(row, x)),
        other => Err(TensorError::InvalidArg(format!("unsupported dot type {other:?}"))),
    }
}

/// Dequantize a single row (e.g., an embedding vector or norm tensor) to `Vec<f32>`.
pub fn dequantize_row_to_f32(tt: GgmlType, bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    let expected = tt.byte_len_for_elems(n)?;
    if bytes.len() < expected {
        return Err(TensorError::InvalidArg(format!(
            "dequantize_row_to_f32: need {expected} bytes for {n} {tt:?}, got {}",
            bytes.len()
        )));
    }
    let mut out = vec![0.0f32; n];
    match tt {
        GgmlType::F32 => {
            for (o, ch) in out.iter_mut().zip(bytes[..expected].chunks_exact(4)) {
                *o = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
        }
        GgmlType::F16 => {
            for (o, ch) in out.iter_mut().zip(bytes[..expected].chunks_exact(2)) {
                *o = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }
        GgmlType::Q8_0 => {
            for b in 0..(n / 32) {
                let blk = &bytes[b * 34..b * 34 + 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for i in 0..32 {
                    out[b * 32 + i] = d * ((blk[2 + i] as i8) as f32);
                }
            }
        }
        GgmlType::Q4K => {
            for b in 0..(n / 256) {
                let blk = &bytes[b * 144..b * 144 + 144];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                for c in 0..4 {
                    let (sc0, m0) = get_scale_min_k4(c * 2, scales);
                    let (sc1, m1) = get_scale_min_k4(c * 2 + 1, scales);
                    let d0 = d * (sc0 as f32);
                    let min0 = dmin * (m0 as f32);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let qc = &qs[c * 32..c * 32 + 32];
                    for l in 0..32 {
                        out[b * 256 + c * 64 + l] = d0 * ((qc[l] & 0x0F) as f32) - min0;
                        out[b * 256 + c * 64 + 32 + l] = d1 * ((qc[l] >> 4) as f32) - min1;
                    }
                }
            }
        }
        GgmlType::Q6K => {
            for b in 0..(n / 256) {
                let blk = &bytes[b * 210..b * 210 + 210];
                let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                for half in 0..2 {
                    let ql = &blk[half * 64..half * 64 + 64];
                    let qh = &blk[128 + half * 32..128 + half * 32 + 32];
                    let sc = &blk[192 + half * 8..192 + half * 8 + 8];
                    let base = b * 256 + half * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32) as f32;
                        let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32) as f32;
                        let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32) as f32;
                        let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32) as f32;
                        out[base + l] = d * ((sc[is] as i8) as f32) * q1;
                        out[base + l + 32] = d * ((sc[is + 2] as i8) as f32) * q2;
                        out[base + l + 64] = d * ((sc[is + 4] as i8) as f32) * q3;
                        out[base + l + 96] = d * ((sc[is + 6] as i8) as f32) * q4;
                    }
                }
            }
        }
        other => return Err(TensorError::InvalidArg(format!("dequantize unsupported for {other:?}"))),
    }
    Ok(out)
}

// ─────────────────────────────────────────────────────────────────────────────
// 5. Pure-Rust GGML Q8_0 and Q4_K Quantizers (Exact Spec-Compatible Blocks!)
// ─────────────────────────────────────────────────────────────────────────────

/// Quantize a row slice of length `k` (`k % 32 == 0`) into GGML `Q8_0` blocks (34 B / 32 weights).
pub fn quantize_q8_0(data: &[f32]) -> Result<Vec<u8>> {
    if data.len() % 32 != 0 {
        return Err(TensorError::InvalidArg(format!(
            "Q8_0 requires length divisible by 32, got {}",
            data.len()
        )));
    }
    let n_blocks = data.len() / 32;
    let mut out = Vec::with_capacity(n_blocks * 34);
    for b in 0..n_blocks {
        let sl = &data[b * 32..b * 32 + 32];
        let amax = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = amax / 127.0;
        let d_f16 = f32_to_f16(d);
        let d_eff = f16_to_f32(d_f16);
        let inv = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
        out.extend_from_slice(&d_f16.to_le_bytes());
        for &v in sl {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    Ok(out)
}

/// Quantize a slice of length `k` (`k % 256 == 0`) into GGML `Q4_K` super-blocks (144 B / 256 weights).
pub fn quantize_q4_k(data: &[f32]) -> Result<Vec<u8>> {
    if data.len() % 256 != 0 {
        return Err(TensorError::InvalidArg(format!(
            "Q4_K requires length divisible by 256, got {}",
            data.len()
        )));
    }
    let n_blocks = data.len() / 256;
    let mut out = Vec::with_capacity(n_blocks * 144);
    for b in 0..n_blocks {
        let sb = &data[b * 256..b * 256 + 256];
        let mut sub_scales = [0.0f32; 8];
        let mut sub_mins = [0.0f32; 8];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;

        for j in 0..8 {
            let sl = &sb[j * 32..j * 32 + 32];
            let mut vmin = 0.0f32;
            let mut vmax = 0.0f32;
            for &v in sl {
                if v < vmin { vmin = v; }
                if v > vmax { vmax = v; }
            }
            let min_pos = (-vmin).max(0.0);
            let sc = (vmax + min_pos) / 15.0;
            sub_scales[j] = sc;
            sub_mins[j] = min_pos;
            if sc > max_scale { max_scale = sc; }
            if min_pos > max_min { max_min = min_pos; }
        }

        let d_f16 = f32_to_f16(max_scale / 63.0);
        let dmin_f16 = f32_to_f16(max_min / 63.0);
        let d = f16_to_f32(d_f16);
        let dmin = f16_to_f32(dmin_f16);
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        let inv_dmin = if dmin > 0.0 { 1.0 / dmin } else { 0.0 };

        let mut sc_q = [0u8; 8];
        let mut mn_q = [0u8; 8];
        for j in 0..8 {
            sc_q[j] = (sub_scales[j] * inv_d).round().clamp(0.0, 63.0) as u8;
            mn_q[j] = (sub_mins[j] * inv_dmin).round().clamp(0.0, 63.0) as u8;
        }

        // Pack 8x 6-bit (sc_q, mn_q) into 12 bytes matching `get_scale_min_k4`
        let mut scales_packed = [0u8; 12];
        for j in 0..4 {
            scales_packed[j] = sc_q[j] & 63;
            scales_packed[j + 4] = mn_q[j] & 63;
        }
        for j in 4..8 {
            scales_packed[j - 4] |= (sc_q[j] >> 4) << 6;
            scales_packed[j] |= (mn_q[j] >> 4) << 6;
            scales_packed[j + 4] = (sc_q[j] & 0x0F) | ((mn_q[j] & 0x0F) << 4);
        }

        let mut qs = [0u8; 128];
        for c in 0..4 {
            let j0 = c * 2;
            let j1 = c * 2 + 1;
            let eff_d0 = d * (sc_q[j0] as f32);
            let eff_m0 = dmin * (mn_q[j0] as f32);
            let inv0 = if eff_d0 > 0.0 { 1.0 / eff_d0 } else { 0.0 };

            let eff_d1 = d * (sc_q[j1] as f32);
            let eff_m1 = dmin * (mn_q[j1] as f32);
            let inv1 = if eff_d1 > 0.0 { 1.0 / eff_d1 } else { 0.0 };

            for l in 0..32 {
                let v0 = sb[c * 64 + l];
                let v1 = sb[c * 64 + 32 + l];
                let q0 = ((v0 + eff_m0) * inv0).round().clamp(0.0, 15.0) as u8;
                let q1 = ((v1 + eff_m1) * inv1).round().clamp(0.0, 15.0) as u8;
                qs[c * 32 + l] = q0 | (q1 << 4);
            }
        }

        out.extend_from_slice(&d_f16.to_le_bytes());
        out.extend_from_slice(&dmin_f16.to_le_bytes());
        out.extend_from_slice(&scales_packed);
        out.extend_from_slice(&qs);
    }
    Ok(out)
}

// ─────────────────────────────────────────────────────────────────────────────
// 6. Device-Aware Zero-Copy GGUF Quantized Matrix (CPU AVX2+Rayon & wgpu GPU!)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
pub enum GgufStorage {
    /// Zero-copy slice directly into an OS-mmapped GGUF file (zero host RAM copy!).
    MmapSlice {
        mmap: Arc<MmapFile>,
        offset: usize,
        byte_len: usize,
    },
    /// In-memory GGML quantized byte buffer (for dynamically quantized weights).
    OwnedBytes(Arc<Vec<u8>>),
    /// Raw GGML quantized bytes packed into `u32` words directly in GPU VRAM.
    #[cfg(not(target_arch = "wasm32"))]
    GpuU32 {
        buf: Arc<GpuBuffer>,
        byte_len: usize,
    },
}

#[derive(Clone, Debug)]
pub struct GgufQuantMatrix {
    pub ggml_type: GgmlType,
    pub out_features: usize,
    pub in_features: usize,
    pub storage: GgufStorage,
    pub device: Device,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GgufGemvParams {
    n: u32,
    k: u32,
    blocks_per_row: u32,
    _pad: u32,
}

#[inline]
fn div_ceil_u32(n: usize, d: u32) -> u32 {
    ((n as u64 + d as u64 - 1) / d as u64) as u32
}

fn bytes_to_padded_u32(bytes: &[u8]) -> Vec<u32> {
    let n_u32 = (bytes.len() + 3) / 4;
    let mut words = vec![0u32; n_u32];
    for (i, ch) in bytes.chunks(4).enumerate() {
        let mut tmp = [0u8; 4];
        tmp[..ch.len()].copy_from_slice(ch);
        words[i] = u32::from_le_bytes(tmp);
    }
    words
}

impl GgufQuantMatrix {
    pub fn from_fp32_q4_k(data: &[f32], out_features: usize, in_features: usize, dev: &Device) -> Result<Self> {
        if data.len() != out_features * in_features {
            return Err(TensorError::InvalidShape("Q4_K weight len mismatch".into()));
        }
        let raw = quantize_q4_k(data)?;
        Self::from_raw_bytes(GgmlType::Q4K, raw, out_features, in_features, dev)
    }

    pub fn from_fp32_q8_0(data: &[f32], out_features: usize, in_features: usize, dev: &Device) -> Result<Self> {
        if data.len() != out_features * in_features {
            return Err(TensorError::InvalidShape("Q8_0 weight len mismatch".into()));
        }
        let raw = quantize_q8_0(data)?;
        Self::from_raw_bytes(GgmlType::Q8_0, raw, out_features, in_features, dev)
    }

    pub fn from_raw_bytes(
        ggml_type: GgmlType,
        raw: Vec<u8>,
        out_features: usize,
        in_features: usize,
        dev: &Device,
    ) -> Result<Self> {
        let expected = out_features
            .checked_mul(ggml_type.byte_len_for_elems(in_features)?)
            .ok_or_else(|| TensorError::InvalidArg("matrix byte len overflow".into()))?;
        if raw.len() != expected {
            return Err(TensorError::InvalidArg(format!(
                "raw bytes len {} != expected {}",
                raw.len(),
                expected
            )));
        }
        let cpu_mat = Self {
            ggml_type,
            out_features,
            in_features,
            storage: GgufStorage::OwnedBytes(Arc::new(raw)),
            device: Device::Cpu,
        };
        cpu_mat.to_device(dev)
    }

    pub fn byte_len(&self) -> usize {
        match &self.storage {
            GgufStorage::MmapSlice { byte_len, .. } => *byte_len,
            GgufStorage::OwnedBytes(v) => v.len(),
            #[cfg(not(target_arch = "wasm32"))]
            GgufStorage::GpuU32 { byte_len, .. } => *byte_len,
        }
    }

    pub fn is_zero_copy_mmap(&self) -> bool {
        matches!(self.storage, GgufStorage::MmapSlice { .. })
    }

    pub fn host_bytes(&self) -> Option<&[u8]> {
        match &self.storage {
            GgufStorage::MmapSlice { mmap, offset, byte_len } => {
                Some(&mmap.as_slice()[*offset..*offset + *byte_len])
            }
            GgufStorage::OwnedBytes(v) => Some(v.as_slice()),
            #[cfg(not(target_arch = "wasm32"))]
            GgufStorage::GpuU32 { .. } => None,
        }
    }

    /// Upload a zero-copy mmap / host GGUF matrix onto a `wgpu` GPU device (supports Q4_K, Q8_0, Q6_K).
    pub fn to_device(&self, dev: &Device) -> Result<Self> {
        match (dev, &self.storage) {
            (Device::Cpu, GgufStorage::MmapSlice { .. } | GgufStorage::OwnedBytes(_)) => {
                Ok(self.clone())
            }
            #[cfg(not(target_arch = "wasm32"))]
            (Device::Gpu(ctx), _) => {
                if let GgufStorage::GpuU32 { .. } = &self.storage {
                    return Ok(self.clone());
                }
                let bytes = self
                    .host_bytes()
                    .ok_or_else(|| TensorError::InvalidArg("no host bytes to upload".into()))?;
                if !matches!(self.ggml_type, GgmlType::Q4K | GgmlType::Q8_0 | GgmlType::Q6K) {
                    return Err(TensorError::InvalidArg(format!(
                        "GPU GGUF kernel unsupported for {:?}",
                        self.ggml_type
                    )));
                }
                let words = bytes_to_padded_u32(bytes);
                let buf = ctx.upload_u32(&words);
                Ok(Self {
                    ggml_type: self.ggml_type,
                    out_features: self.out_features,
                    in_features: self.in_features,
                    storage: GgufStorage::GpuU32 {
                        buf,
                        byte_len: bytes.len(),
                    },
                    device: dev.clone(),
                })
            }
            _ => Err(TensorError::DeviceMismatch("GgufQuantMatrix".into(), format!("{dev:?}"))),
        }
    }

    /// Execute fused dequant-GEMV on CPU directly from `&[f32]` (zero allocations for weights!).
    pub fn gemv_cpu_slice(&self, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != self.in_features {
            return Err(TensorError::ShapeMismatch {
                expected: format!("{}", self.in_features),
                got: format!("{}", x.len()),
            });
        }
        let raw = self
            .host_bytes()
            .ok_or_else(|| TensorError::InvalidArg("matrix is on GPU; call gemv() instead".into()))?;
        let row_bytes = self.ggml_type.byte_len_for_elems(self.in_features)?;
        let tt = self.ggml_type;

        #[cfg(not(target_arch = "wasm32"))]
        {
            use rayon::prelude::*;
            if self.out_features >= 256 {
                let mut out = vec![0.0f32; self.out_features];
                out.par_iter_mut().enumerate().for_each(|(r, slot)| {
                    let sl = &raw[r * row_bytes..(r + 1) * row_bytes];
                    *slot = dot_row_dispatch(tt, sl, x).unwrap_or(0.0);
                });
                return Ok(out);
            }
        }
        let mut out = vec![0.0f32; self.out_features];
        for r in 0..self.out_features {
            let sl = &raw[r * row_bytes..(r + 1) * row_bytes];
            out[r] = dot_row_dispatch(tt, sl, x)?;
        }
        Ok(out)
    }

    /// Execute fused dequant-GEMV on `x: [..., K]` (single token) -> `[..., N]` on CPU or wgpu GPU!
    pub fn gemv(&self, x: &Tensor) -> Result<Tensor> {
        let x_raw = x.raw();
        if x_raw.shape.numel() != self.in_features {
            return Err(TensorError::ShapeMismatch {
                expected: format!("{} elements for GGUF GEMV", self.in_features),
                got: format!("{} elements ({})", x_raw.shape.numel(), x_raw.shape),
            });
        }
        let mut out_dims = x_raw.shape.dims().to_vec();
        *out_dims.last_mut().unwrap() = self.out_features;
        let out_shape = Shape::new(out_dims);

        match (&x_raw.device, &x_raw.storage, &self.storage) {
            (Device::Cpu, Storage::Cpu(xv), GgufStorage::MmapSlice { .. } | GgufStorage::OwnedBytes(_)) => {
                let out = self.gemv_cpu_slice(xv)?;
                Ok(Tensor::from_raw(
                    RawTensor::from_cpu_arc(Arc::new(out), out_shape),
                    false,
                ))
            }
            #[cfg(not(target_arch = "wasm32"))]
            (Device::Gpu(ctx), Storage::Gpu(xb), GgufStorage::GpuU32 { buf, .. }) => {
                let (name, wgsl) = match self.ggml_type {
                    GgmlType::Q4K => ("gguf_q4_k_gemv_warp32", gguf_kernels::GGUF_Q4_K_GEMV_WARP32),
                    GgmlType::Q8_0 => ("gguf_q8_0_gemv_warp32", gguf_kernels::GGUF_Q8_0_GEMV_WARP32),
                    GgmlType::Q6K => ("gguf_q6_k_gemv_warp32", gguf_kernels::GGUF_Q6_K_GEMV_WARP32),
                    other => {
                        return Err(TensorError::InvalidArg(format!(
                            "GPU GGUF GEMV unsupported for {other:?}"
                        )))
                    }
                };
                let blocks_per_row = self.in_features / self.ggml_type.block_size();
                let out_buf = ctx.alloc_f32(self.out_features);
                let params = GgufGemvParams {
                    n: self.out_features as u32,
                    k: self.in_features as u32,
                    blocks_per_row: blocks_per_row as u32,
                    _pad: 0,
                };
                ctx.dispatch(
                    name,
                    wgsl,
                    &[xb, buf, &out_buf],
                    &params,
                    (div_ceil_u32(self.out_features, 4), 1, 1),
                );
                Ok(Tensor::from_raw(
                    RawTensor::from_gpu_buf(out_buf, out_shape, x_raw.device.clone()),
                    false,
                ))
            }
            _ => Err(TensorError::DeviceMismatch("x".into(), "GgufQuantMatrix".into())),
        }
    }

    /// Fused SwiGLU `silu(W_gate @ x) * (W_up @ x)` reading `x` once on CPU (parallelized across rows).
    pub fn fused_swiglu_cpu_slice(w_gate: &Self, w_up: &Self, x: &[f32]) -> Result<Vec<f32>> {
        if w_gate.out_features != w_up.out_features
            || w_gate.in_features != w_up.in_features
            || x.len() != w_gate.in_features
        {
            return Err(TensorError::InvalidShape("fused_swiglu_cpu_slice dim mismatch".into()));
        }
        let g_raw = w_gate
            .host_bytes()
            .ok_or_else(|| TensorError::InvalidArg("w_gate not on CPU".into()))?;
        let u_raw = w_up
            .host_bytes()
            .ok_or_else(|| TensorError::InvalidArg("w_up not on CPU".into()))?;
        let g_rb = w_gate.ggml_type.byte_len_for_elems(w_gate.in_features)?;
        let u_rb = w_up.ggml_type.byte_len_for_elems(w_up.in_features)?;
        let g_tt = w_gate.ggml_type;
        let u_tt = w_up.ggml_type;

        let silu = |v: f32| v / (1.0 + (-v).exp());
        let mut out = vec![0.0f32; w_gate.out_features];

        #[cfg(not(target_arch = "wasm32"))]
        {
            use rayon::prelude::*;
            if w_gate.out_features >= 256 {
                out.par_iter_mut().enumerate().for_each(|(r, slot)| {
                    let g = dot_row_dispatch(g_tt, &g_raw[r * g_rb..(r + 1) * g_rb], x).unwrap_or(0.0);
                    let u = dot_row_dispatch(u_tt, &u_raw[r * u_rb..(r + 1) * u_rb], x).unwrap_or(0.0);
                    *slot = silu(g) * u;
                });
                return Ok(out);
            }
        }
        for r in 0..w_gate.out_features {
            let g = dot_row_dispatch(g_tt, &g_raw[r * g_rb..(r + 1) * g_rb], x)?;
            let u = dot_row_dispatch(u_tt, &u_raw[r * u_rb..(r + 1) * u_rb], x)?;
            out[r] = silu(g) * u;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn test_q8_0_and_q4_k_fused_simd_and_gpu_parity() {
        let mut rng = Rng::seed_from_u64(1337);
        let n = 64usize;
        let k = 512usize;
        let w: Vec<f32> = (0..n * k).map(|_| rng.normal(0.0, 0.08)).collect();
        let x: Vec<f32> = (0..k).map(|_| rng.normal(0.0, 0.5)).collect();

        // Exact FP32 reference
        let mut ref_out = vec![0.0f32; n];
        for r in 0..n {
            let mut s = 0.0f32;
            for c in 0..k {
                s += w[r * k + c] * x[c];
            }
            ref_out[r] = s;
        }

        // 1. Q8_0: scalar vs SIMD vs GPU
        let q8_cpu = GgufQuantMatrix::from_fp32_q8_0(&w, n, k, &Device::Cpu).unwrap();
        let out_q8_cpu = q8_cpu.gemv_cpu_slice(&x).unwrap();
        let max_err_q8 = ref_out
            .iter()
            .zip(out_q8_cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_q8 < 0.03, "Q8_0 CPU error too large: {max_err_q8}");

        // 2. Q4_K: scalar vs AVX2+FMA vs FP32 reference
        let q4_cpu = GgufQuantMatrix::from_fp32_q4_k(&w, n, k, &Device::Cpu).unwrap();
        let raw_q4 = q4_cpu.host_bytes().unwrap();
        let row_bytes = GgmlType::Q4K.byte_len_for_elems(k).unwrap();
        for r in 0..n {
            let s_scalar = dot_q4_k_scalar(&raw_q4[r * row_bytes..(r + 1) * row_bytes], &x);
            let s_simd = dot_q4_k(&raw_q4[r * row_bytes..(r + 1) * row_bytes], &x);
            assert!(
                (s_scalar - s_simd).abs() < 1e-4,
                "Q4_K scalar vs AVX2 mismatch at row {r}: {s_scalar} vs {s_simd}"
            );
        }
        let out_q4_cpu = q4_cpu.gemv_cpu_slice(&x).unwrap();
        let max_err_q4 = ref_out
            .iter()
            .zip(out_q4_cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_q4 < 0.25, "Q4_K CPU error too large: {max_err_q4}");

        // 3. GPU wgpu Vulkan parity (if GTX 1060 / GPU is present)
        if let Device::Gpu(_) = Device::best() {
            let dev = Device::best();
            let x_gpu = Tensor::from_slice(&x, Shape::new([1, k]), &dev).unwrap();
            let q8_gpu = q8_cpu.to_device(&dev).unwrap();
            let out_q8_gpu = q8_gpu.gemv(&x_gpu).unwrap().to_vec().unwrap();
            let diff_q8 = out_q8_cpu
                .iter()
                .zip(out_q8_gpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff_q8 < 1e-3, "Q8_0 CPU vs GPU mismatch: {diff_q8}");

            let q4_gpu = q4_cpu.to_device(&dev).unwrap();
            let out_q4_gpu = q4_gpu.gemv(&x_gpu).unwrap().to_vec().unwrap();
            let diff_q4 = out_q4_cpu
                .iter()
                .zip(out_q4_gpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff_q4 < 1e-3, "Q4_K CPU vs GPU mismatch: {diff_q4}");
        }
    }

    #[test]
    fn test_real_mmap_gguf_qwen3_if_present() {
        let path = Path::new("/home/asdfghj/models/image/Qwen3-4B-Q4_K_M.gguf");
        if !path.exists() {
            return;
        }
        let gguf = GgufFile::open_mmap(path).expect("open real Qwen3-4B Q4_K_M GGUF");
        assert_eq!(gguf.get_str("general.architecture"), Some("qwen3"));
        let w_q = gguf.matrix_mmap("blk.0.attn_q.weight").unwrap();
        assert!(w_q.is_zero_copy_mmap());
        assert_eq!(w_q.ggml_type, GgmlType::Q4K);
        assert_eq!(w_q.in_features, 2560);
        assert_eq!(w_q.out_features, 4096);

        let x = vec![0.01f32; 2560];
        let y_cpu = w_q.gemv_cpu_slice(&x).unwrap();
        assert_eq!(y_cpu.len(), 4096);
        assert!(y_cpu.iter().all(|v| v.is_finite()));

        // Also test Q6_K (`blk.0.attn_v.weight`) on CPU & GPU!
        let w_v = gguf.matrix_mmap("blk.0.attn_v.weight").unwrap();
        assert_eq!(w_v.ggml_type, GgmlType::Q6K);
        let yv_cpu = w_v.gemv_cpu_slice(&x).unwrap();
        assert!(yv_cpu.iter().all(|v| v.is_finite()));

        if let Device::Gpu(_) = Device::best() {
            let dev = Device::best();
            let x_gpu = Tensor::from_slice(&x, Shape::new([1, 2560]), &dev).unwrap();
            let y_gpu = w_q.to_device(&dev).unwrap().gemv(&x_gpu).unwrap().to_vec().unwrap();
            let max_diff = y_cpu
                .iter()
                .zip(y_gpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-3, "Real Qwen3-4B Q4_K CPU vs GPU diff: {max_diff}");

            let yv_gpu = w_v.to_device(&dev).unwrap().gemv(&x_gpu).unwrap().to_vec().unwrap();
            let max_diff_v = yv_cpu
                .iter()
                .zip(yv_gpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff_v < 1e-3, "Real Qwen3-4B Q6_K CPU vs GPU diff: {max_diff_v}");
        }
    }

    #[test]
    fn rt31_gguf_rejects_alignment_overflow_and_zero_dims() {
        let tmp_dir = std::env::temp_dir();

        // Helper to write a GGUF string
        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };

        // 1. general.alignment = u64::MAX must be rejected (no data_offset overflow)
        let mut g1 = Vec::new();
        g1.extend_from_slice(b"GGUF");
        g1.extend_from_slice(&3u32.to_le_bytes());
        g1.extend_from_slice(&0u64.to_le_bytes()); // n_tensors = 0
        g1.extend_from_slice(&1u64.to_le_bytes()); // n_kv = 1
        push_str(&mut g1, "general.alignment");
        g1.extend_from_slice(&10u32.to_le_bytes()); // U64
        g1.extend_from_slice(&u64::MAX.to_le_bytes());
        let p1 = tmp_dir.join(format!("rt31_bad_align_max_{}.gguf", std::process::id()));
        std::fs::write(&p1, &g1).unwrap();
        assert!(GgufFile::open_mmap(&p1).is_err());
        let _ = std::fs::remove_file(&p1);

        // 2. dims = [0, 1024] must be rejected
        let mut g2 = Vec::new();
        g2.extend_from_slice(b"GGUF");
        g2.extend_from_slice(&3u32.to_le_bytes());
        g2.extend_from_slice(&1u64.to_le_bytes()); // n_tensors = 1
        g2.extend_from_slice(&0u64.to_le_bytes()); // n_kv = 0
        push_str(&mut g2, "evil.weight");
        g2.extend_from_slice(&2u32.to_le_bytes()); // n_dims = 2
        g2.extend_from_slice(&0u64.to_le_bytes()); // dim[0] = 0!
        g2.extend_from_slice(&1024u64.to_le_bytes()); // dim[1] = 1024
        g2.extend_from_slice(&0u32.to_le_bytes()); // F32
        g2.extend_from_slice(&0u64.to_le_bytes()); // offset = 0
        g2.resize(g2.len() + 64, 0);
        let p2 = tmp_dir.join(format!("rt31_zero_dim_{}.gguf", std::process::id()));
        std::fs::write(&p2, &g2).unwrap();
        assert!(GgufFile::open_mmap(&p2).is_err());
        let _ = std::fs::remove_file(&p2);

        // 3. Non-power-of-two general.alignment = 48 must be rejected
        let mut g3 = Vec::new();
        g3.extend_from_slice(b"GGUF");
        g3.extend_from_slice(&3u32.to_le_bytes());
        g3.extend_from_slice(&0u64.to_le_bytes());
        g3.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut g3, "general.alignment");
        g3.extend_from_slice(&4u32.to_le_bytes()); // U32
        g3.extend_from_slice(&48u32.to_le_bytes());
        g3.resize(128, 0);
        let p3 = tmp_dir.join(format!("rt31_non_pow2_align_{}.gguf", std::process::id()));
        std::fs::write(&p3, &g3).unwrap();
        assert!(GgufFile::open_mmap(&p3).is_err());
        let _ = std::fs::remove_file(&p3);

        // 4. Quantized Q4_0 with dims = [16, 2] (numel=32, but inner dim 16 % 32 != 0) must be rejected
        let mut g4 = Vec::new();
        g4.extend_from_slice(b"GGUF");
        g4.extend_from_slice(&3u32.to_le_bytes());
        g4.extend_from_slice(&1u64.to_le_bytes());
        g4.extend_from_slice(&0u64.to_le_bytes());
        push_str(&mut g4, "misaligned.q4");
        g4.extend_from_slice(&2u32.to_le_bytes());
        g4.extend_from_slice(&16u64.to_le_bytes());
        g4.extend_from_slice(&2u64.to_le_bytes());
        g4.extend_from_slice(&2u32.to_le_bytes()); // Q4_0 (block_size=32)
        g4.extend_from_slice(&0u64.to_le_bytes());
        g4.resize(256, 0);
        let p4 = tmp_dir.join(format!("rt31_q4_misaligned_row_{}.gguf", std::process::id()));
        std::fs::write(&p4, &g4).unwrap();
        assert!(GgufFile::open_mmap(&p4).is_err());
        let _ = std::fs::remove_file(&p4);

        // 5. Duplicate tensor name must be rejected
        let mut g5 = Vec::new();
        g5.extend_from_slice(b"GGUF");
        g5.extend_from_slice(&3u32.to_le_bytes());
        g5.extend_from_slice(&2u64.to_le_bytes());
        g5.extend_from_slice(&0u64.to_le_bytes());
        for _ in 0..2 {
            push_str(&mut g5, "dup.weight");
            g5.extend_from_slice(&1u32.to_le_bytes());
            g5.extend_from_slice(&4u64.to_le_bytes());
            g5.extend_from_slice(&0u32.to_le_bytes()); // F32
            g5.extend_from_slice(&0u64.to_le_bytes());
        }
        g5.resize(256, 0);
        let p5 = tmp_dir.join(format!("rt31_dup_tensor_{}.gguf", std::process::id()));
        std::fs::write(&p5, &g5).unwrap();
        assert!(GgufFile::open_mmap(&p5).is_err());
        let _ = std::fs::remove_file(&p5);
    }
}

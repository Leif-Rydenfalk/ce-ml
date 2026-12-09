use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::{Arc, Mutex, RwLock};

use ce_tensor::{Device, RawTensor, Result, Rng, Shape, Tensor, TensorError};

/// Parameter initialization strategies.
#[derive(Debug, Clone, Copy)]
pub enum Init {
    Zeros,
    Ones,
    Constant(f32),
    Normal { mean: f32, std: f32 },
    Uniform { low: f32, high: f32 },
    /// Xavier / Glorot uniform scaled by sqrt(6 / (fan_in + fan_out)).
    XavierUniform,
    /// Kaiming / He normal scaled by sqrt(2 / fan_in).
    KaimingNormal,
    /// GPT-2 / Llama scaled normal: N(0, std) where std is typically 0.02.
    ScaledNormal(f32),
}

impl Init {
    pub fn make_data(&self, shape: &Shape, rng: &mut Rng) -> Vec<f32> {
        let n = shape.numel();
        match *self {
            Init::Zeros => vec![0.0; n],
            Init::Ones => vec![1.0; n],
            Init::Constant(v) => vec![v; n],
            Init::Normal { mean, std } => (0..n).map(|_| rng.normal(mean, std)).collect(),
            Init::Uniform { low, high } => (0..n).map(|_| rng.uniform(low, high)).collect(),
            Init::XavierUniform => {
                let (fan_in, fan_out) = fan_in_out(shape);
                let bound = (6.0f32 / (fan_in + fan_out).max(1) as f32).sqrt();
                (0..n).map(|_| rng.uniform(-bound, bound)).collect()
            }
            Init::KaimingNormal => {
                let (fan_in, _) = fan_in_out(shape);
                let std = (2.0f32 / fan_in.max(1) as f32).sqrt();
                (0..n).map(|_| rng.normal(0.0, std)).collect()
            }
            Init::ScaledNormal(std) => (0..n).map(|_| rng.normal(0.0, std)).collect(),
        }
    }
}

fn fan_in_out(shape: &Shape) -> (usize, usize) {
    let d = shape.dims();
    match d.len() {
        0 => (1, 1),
        1 => (d[0], d[0]),
        _ => (d[d.len() - 1], d[d.len() - 2]),
    }
}

/// Thread-safe registry of named trainable parameters (supports checkpoints and optimizers).
#[derive(Clone)]
pub struct VarMap {
    params: Arc<RwLock<BTreeMap<String, Tensor>>>,
    device: Device,
    rng: Arc<Mutex<Rng>>,
    defer_alloc: bool,
}

const CHECKPOINT_MAGIC: &[u8; 8] = b"CEML\x00\x00\x00\x01";

impl VarMap {
    pub fn new(device: Device) -> Self {
        Self::with_seed(device, 42)
    }

    pub fn with_seed(device: Device, seed: u64) -> Self {
        Self {
            params: Arc::new(RwLock::new(BTreeMap::new())),
            device,
            rng: Arc::new(Mutex::new(Rng::seed_from_u64(seed))),
            defer_alloc: false,
        }
    }

    /// Create a `VarMap` for loading pretrained checkpoints (safetensors/.ceml):
    /// registers 0-byte shape-validated placeholders instead of random GPU tensors,
    /// cutting peak load VRAM by 2x (essential on 6 GB GTX 1060 / 8 GB M1) and skipping RNG init.
    pub fn new_for_load(device: Device) -> Self {
        Self {
            params: Arc::new(RwLock::new(BTreeMap::new())),
            device,
            rng: Arc::new(Mutex::new(Rng::seed_from_u64(42))),
            defer_alloc: true,
        }
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn builder(&self) -> VarBuilder {
        VarBuilder {
            varmap: self.clone(),
            prefix: String::new(),
        }
    }

    /// Get an existing parameter by full name, or create & register a new one.
    pub fn get_or_init(&self, name: &str, shape: impl Into<Shape>, init: Init) -> Result<Tensor> {
        let shape = shape.into();
        if let Some(existing) = self.params.read().unwrap().get(name) {
            if existing.shape() != shape {
                return Err(TensorError::ShapeMismatch {
                    expected: shape.to_string(),
                    got: existing.shape().to_string(),
                });
            }
            return Ok(existing.clone());
        }
        let tensor = if self.defer_alloc {
            Tensor::from_raw(RawTensor::from_cpu_arc(Arc::new(Vec::new()), shape), false)
        } else {
            let data = {
                let mut rng = self.rng.lock().unwrap();
                init.make_data(&shape, &mut rng)
            };
            Tensor::from_vec(data, shape, &self.device)?.with_requires_grad(true)
        };
        self.params
            .write()
            .unwrap()
            .insert(name.to_string(), tensor.clone());
        Ok(tensor)
    }

    /// Register an already-constructed tensor under `name`.
    pub fn insert(&self, name: impl Into<String>, tensor: Tensor) {
        self.params.write().unwrap().insert(name.into(), tensor);
    }

    pub fn get(&self, name: &str) -> Option<Tensor> {
        self.params.read().unwrap().get(name).cloned()
    }

    pub fn params(&self) -> Vec<Tensor> {
        self.params.read().unwrap().values().cloned().collect()
    }

    pub fn named_params(&self) -> Vec<(String, Tensor)> {
        self.params
            .read()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    pub fn num_params(&self) -> usize {
        self.params
            .read()
            .unwrap()
            .values()
            .map(|t| t.numel())
            .sum()
    }

    pub fn zero_grad(&self) {
        for p in self.params.read().unwrap().values() {
            p.zero_grad();
        }
    }

    /// Serialize all parameters and metadata to an in-memory binary `.ceml` byte buffer.
    pub fn save_bytes(&self, metadata: &serde_json::Value) -> Result<Vec<u8>> {
        let mut w = Vec::new();
        w.write_all(CHECKPOINT_MAGIC)?;

        let meta_bytes = serde_json::to_vec(metadata)
            .map_err(|e| TensorError::InvalidArg(format!("metadata serialize error: {e}")))?;
        w.write_all(&(meta_bytes.len() as u64).to_le_bytes())?;
        w.write_all(&meta_bytes)?;

        let named = self.named_params();
        w.write_all(&(named.len() as u64).to_le_bytes())?;

        for (name, tensor) in named {
            let name_bytes = name.as_bytes();
            w.write_all(&(name_bytes.len() as u32).to_le_bytes())?;
            w.write_all(name_bytes)?;

            let dims = tensor.dims();
            w.write_all(&(dims.len() as u32).to_le_bytes())?;
            for d in dims {
                w.write_all(&(d as u64).to_le_bytes())?;
            }

            let data = tensor.to_vec()?;
            w.write_all(&(data.len() as u64).to_le_bytes())?;
            for &v in &data {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        Ok(w)
    }

    /// Asynchronously serialize parameters and metadata to `.ceml` bytes (WebGPU/WASM compatible!).
    pub async fn save_bytes_async(&self, metadata: &serde_json::Value) -> Result<Vec<u8>> {
        let mut w = Vec::new();
        w.write_all(CHECKPOINT_MAGIC)?;

        let meta_bytes = serde_json::to_vec(metadata)
            .map_err(|e| TensorError::InvalidArg(format!("metadata serialize error: {e}")))?;
        w.write_all(&(meta_bytes.len() as u64).to_le_bytes())?;
        w.write_all(&meta_bytes)?;

        let named = self.named_params();
        w.write_all(&(named.len() as u64).to_le_bytes())?;

        for (name, tensor) in named {
            let name_bytes = name.as_bytes();
            w.write_all(&(name_bytes.len() as u32).to_le_bytes())?;
            w.write_all(name_bytes)?;

            let dims = tensor.dims();
            w.write_all(&(dims.len() as u32).to_le_bytes())?;
            for d in dims {
                w.write_all(&(d as u64).to_le_bytes())?;
            }

            let data = tensor.to_vec_async().await?;
            w.write_all(&(data.len() as u64).to_le_bytes())?;
            for &v in &data {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        Ok(w)
    }

    /// Save all parameters and arbitrary JSON metadata to a compact binary `.ceml` checkpoint.
    pub fn save<P: AsRef<Path>>(
        &self,
        path: P,
        metadata: &serde_json::Value,
    ) -> Result<()> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let bytes = self.save_bytes(metadata)?;
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        w.write_all(&bytes)?;
        w.flush()?;
        Ok(())
    }

    /// Load parameters from an in-memory `.ceml` byte slice (works on Native AND Browser WASM!).
    pub fn load_bytes(&self, bytes: &[u8]) -> Result<serde_json::Value> {
        let mut r = std::io::Cursor::new(bytes);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != CHECKPOINT_MAGIC {
            return Err(TensorError::InvalidArg(
                "invalid checkpoint magic header (expected CEML v1)".into(),
            ));
        }

        let meta_len = read_u64(&mut r)? as usize;
        let mut meta_bytes = vec![0u8; meta_len];
        r.read_exact(&mut meta_bytes)?;
        let metadata: serde_json::Value = serde_json::from_slice(&meta_bytes)
            .map_err(|e| TensorError::InvalidArg(format!("metadata deserialize error: {e}")))?;

        let count = read_u64(&mut r)? as usize;
        let map = self.params.read().unwrap();

        for _ in 0..count {
            let name_len = read_u32(&mut r)? as usize;
            let mut name_bytes = vec![0u8; name_len];
            r.read_exact(&mut name_bytes)?;
            let name = String::from_utf8(name_bytes)
                .map_err(|e| TensorError::InvalidArg(format!("invalid utf8 tensor name: {e}")))?;

            let rank = read_u32(&mut r)? as usize;
            let mut dims = Vec::with_capacity(rank);
            for _ in 0..rank {
                dims.push(read_u64(&mut r)? as usize);
            }
            let shape = Shape::new(dims);

            let numel = read_u64(&mut r)? as usize;
            let mut raw_bytes = vec![0u8; numel * 4];
            r.read_exact(&mut raw_bytes)?;
            let mut floats = Vec::with_capacity(numel);
            for chunk in raw_bytes.chunks_exact(4) {
                floats.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }

            if let Some(param) = map.get(&name) {
                let raw = RawTensor::from_vec(floats, shape, &self.device)?;
                param.set_data(raw)?;
            }
        }
        Ok(metadata)
    }

    /// Load parameter tensors from a `.ceml` checkpoint file into matching parameters.
    pub fn load<P: AsRef<Path>>(&self, path: P) -> Result<serde_json::Value> {
        let bytes = std::fs::read(path)?;
        self.load_bytes(&bytes)
    }

    /// Read just the JSON metadata from an in-memory `.ceml` byte slice.
    pub fn read_metadata_bytes(bytes: &[u8]) -> Result<serde_json::Value> {
        let mut r = std::io::Cursor::new(bytes);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != CHECKPOINT_MAGIC {
            return Err(TensorError::InvalidArg(
                "invalid checkpoint magic header".into(),
            ));
        }
        let meta_len = read_u64(&mut r)? as usize;
        let mut meta_bytes = vec![0u8; meta_len];
        r.read_exact(&mut meta_bytes)?;
        serde_json::from_slice(&meta_bytes)
            .map_err(|e| TensorError::InvalidArg(format!("metadata parse error: {e}")))
    }

    /// Read just the JSON metadata from a `.ceml` checkpoint without loading weights.
    pub fn read_metadata<P: AsRef<Path>>(path: P) -> Result<serde_json::Value> {
        let file = File::open(path)?;
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != CHECKPOINT_MAGIC {
            return Err(TensorError::InvalidArg(
                "invalid checkpoint magic header".into(),
            ));
        }
        let meta_len = read_u64(&mut r)? as usize;
        let mut meta_bytes = vec![0u8; meta_len];
        r.read_exact(&mut meta_bytes)?;
        serde_json::from_slice(&meta_bytes)
            .map_err(|e| TensorError::InvalidArg(format!("metadata parse error: {e}")))
    }
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64(r: &mut impl Read) -> Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

/// Hierarchical path-scoped parameter builder (`vb.pp("blocks").pp(0).pp("attn")`).
#[derive(Clone)]
pub struct VarBuilder {
    varmap: VarMap,
    prefix: String,
}

impl VarBuilder {
    pub fn device(&self) -> &Device {
        self.varmap.device()
    }

    pub fn varmap(&self) -> &VarMap {
        &self.varmap
    }

    /// Push a path segment (e.g. `vb.pp("layers").pp(0)`).
    pub fn pp(&self, segment: impl std::fmt::Display) -> Self {
        let prefix = if self.prefix.is_empty() {
            segment.to_string()
        } else {
            format!("{}.{}", self.prefix, segment)
        };
        Self {
            varmap: self.varmap.clone(),
            prefix,
        }
    }

    pub fn var(&self, name: &str, shape: impl Into<Shape>, init: Init) -> Result<Tensor> {
        let full = if self.prefix.is_empty() {
            name.to_string()
        } else {
            format!("{}.{name}", self.prefix)
        };
        self.varmap.get_or_init(&full, shape, init)
    }
}

use std::sync::Arc;

use crate::device::Device;
use crate::error::{Result, TensorError};
use crate::gpu::GpuBuffer;
use crate::shape::Shape;

/// Underlying contiguous `f32` buffer on CPU or GPU.
#[derive(Clone, Debug)]
pub enum Storage {
    Cpu(Arc<Vec<f32>>),
    Gpu(Arc<GpuBuffer>),
}

/// Pure data tensor (storage + shape + device) with no autograd metadata.
#[derive(Clone, Debug)]
pub struct RawTensor {
    pub storage: Storage,
    pub shape: Shape,
    pub device: Device,
}

impl RawTensor {
    pub fn from_vec(data: Vec<f32>, shape: impl Into<Shape>, device: &Device) -> Result<Self> {
        let shape = shape.into();
        if data.len() != shape.numel() {
            return Err(TensorError::ShapeMismatch {
                expected: format!("{} elements for shape {}", shape.numel(), shape),
                got: format!("{} elements", data.len()),
            });
        }
        let storage = match device {
            Device::Cpu => Storage::Cpu(Arc::new(data)),
            Device::Gpu(ctx) => Storage::Gpu(ctx.upload_f32(&data)),
        };
        Ok(Self {
            storage,
            shape,
            device: device.clone(),
        })
    }

    pub fn from_cpu_arc(data: Arc<Vec<f32>>, shape: Shape) -> Self {
        Self {
            storage: Storage::Cpu(data),
            shape,
            device: Device::Cpu,
        }
    }

    pub fn from_gpu_buf(buf: Arc<GpuBuffer>, shape: Shape, device: Device) -> Self {
        Self {
            storage: Storage::Gpu(buf),
            shape,
            device,
        }
    }

    pub fn zeros(shape: impl Into<Shape>, device: &Device) -> Self {
        let shape = shape.into();
        let len = shape.numel();
        let storage = match device {
            Device::Cpu => Storage::Cpu(Arc::new(vec![0.0; len])),
            Device::Gpu(ctx) => Storage::Gpu(ctx.alloc_f32_zeroed(len)),
        };
        Self {
            storage,
            shape,
            device: device.clone(),
        }
    }

    pub fn full(shape: impl Into<Shape>, val: f32, device: &Device) -> Self {
        let shape = shape.into();
        let len = shape.numel();
        let storage = match device {
            Device::Cpu => Storage::Cpu(Arc::new(vec![val; len])),
            Device::Gpu(ctx) => {
                if val == 0.0 {
                    Storage::Gpu(ctx.alloc_f32_zeroed(len))
                } else {
                    let buf = ctx.alloc_f32(len);
                    Storage::Gpu(crate::gpu::ops::unary_op(ctx, &buf, 16, val, 0.0))
                }
            }
        };
        Self {
            storage,
            shape,
            device: device.clone(),
        }
    }

    pub fn to_vec(&self) -> Result<Vec<f32>> {
        match (&self.storage, &self.device) {
            (Storage::Cpu(v), _) => Ok((**v).clone()),
            (Storage::Gpu(buf), Device::Gpu(ctx)) => ctx.read_f32(buf),
            _ => Err(TensorError::Gpu("storage/device mismatch".into())),
        }
    }

    /// Asynchronously read tensor values to host memory (works on Native AND WebGPU/WASM!).
    pub async fn to_vec_async(&self) -> Result<Vec<f32>> {
        match (&self.storage, &self.device) {
            (Storage::Cpu(v), _) => Ok((**v).clone()),
            (Storage::Gpu(buf), Device::Gpu(ctx)) => ctx.read_f32_async(buf).await,
            _ => Err(TensorError::Gpu("storage/device mismatch".into())),
        }
    }

    pub fn to_device(&self, target: &Device) -> Result<Self> {
        if self.device.same_device(target) {
            return Ok(self.clone());
        }
        let host = self.to_vec()?;
        Self::from_vec(host, self.shape.clone(), target)
    }

    pub async fn to_device_async(&self, target: &Device) -> Result<Self> {
        if self.device.same_device(target) {
            return Ok(self.clone());
        }
        let host = self.to_vec_async().await?;
        Self::from_vec(host, self.shape.clone(), target)
    }

    pub fn reshape(&self, new_shape: Shape) -> Result<Self> {
        if new_shape.numel() != self.shape.numel() {
            return Err(TensorError::ShapeMismatch {
                expected: format!("{} elements", self.shape.numel()),
                got: format!("{} elements ({})", new_shape.numel(), new_shape),
            });
        }
        Ok(Self {
            storage: self.storage.clone(),
            shape: new_shape,
            device: self.device.clone(),
        })
    }

    pub fn as_cpu_slice(&self) -> Result<&[f32]> {
        match &self.storage {
            Storage::Cpu(v) => Ok(v.as_slice()),
            Storage::Gpu(_) => Err(TensorError::DeviceMismatch("CPU".into(), "GPU".into())),
        }
    }

    pub fn as_gpu_buf(&self) -> Result<&Arc<GpuBuffer>> {
        match &self.storage {
            Storage::Gpu(b) => Ok(b),
            Storage::Cpu(_) => Err(TensorError::DeviceMismatch("GPU".into(), "CPU".into())),
        }
    }

    pub fn deep_clone(&self) -> Self {
        let storage = match (&self.storage, &self.device) {
            (Storage::Cpu(v), _) => Storage::Cpu(Arc::new((**v).clone())),
            (Storage::Gpu(buf), Device::Gpu(ctx)) => Storage::Gpu(ctx.clone_buffer(buf)),
            _ => unreachable!(),
        };
        Self {
            storage,
            shape: self.shape.clone(),
            device: self.device.clone(),
        }
    }
}

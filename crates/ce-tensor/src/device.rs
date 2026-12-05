use std::fmt;
use std::sync::Arc;

use crate::error::Result;
use crate::gpu::pool::PoolStats;
use crate::gpu::GpuContext;

/// Execution device for tensors and compute kernels (CPU, Native GPU, or Browser WebGPU).
#[derive(Clone)]
pub enum Device {
    Cpu,
    Gpu(Arc<GpuContext>),
}

impl Device {
    pub fn cpu() -> Self {
        Self::Cpu
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn gpu() -> Result<Self> {
        Ok(Self::Gpu(GpuContext::new()?))
    }

    #[cfg(target_arch = "wasm32")]
    pub fn gpu() -> Result<Self> {
        Err(crate::error::TensorError::Gpu(
            "use `Device::gpu_async().await` on WebGPU/WASM".into(),
        ))
    }

    /// Asynchronously initialize a GPU device (works on Native Vulkan/Metal/DX12 and Browser WebGPU).
    pub async fn gpu_async() -> Result<Self> {
        Ok(Self::Gpu(GpuContext::new_async().await?))
    }

    /// Automatically selects a GPU if available (native), otherwise falls back to CPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn best() -> Self {
        match Self::gpu() {
            Ok(dev) => dev,
            Err(_) => Self::Cpu,
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub fn best() -> Self {
        Self::Cpu
    }

    /// Asynchronously selects WebGPU/GPU if available, otherwise falls back to CPU.
    pub async fn best_async() -> Self {
        match Self::gpu_async().await {
            Ok(dev) => dev,
            Err(_) => Self::Cpu,
        }
    }

    pub fn is_gpu(&self) -> bool {
        matches!(self, Self::Gpu(_))
    }

    pub fn is_cpu(&self) -> bool {
        matches!(self, Self::Cpu)
    }

    pub fn gpu_ctx(&self) -> Option<&Arc<GpuContext>> {
        match self {
            Self::Gpu(ctx) => Some(ctx),
            Self::Cpu => None,
        }
    }

    pub fn pool_stats(&self) -> Option<PoolStats> {
        self.gpu_ctx().map(|c| c.pool_stats())
    }

    pub fn name(&self) -> String {
        match self {
            Self::Cpu => "CPU".to_string(),
            Self::Gpu(ctx) => format!("GPU({}, {})", ctx.adapter_name, ctx.backend_name),
        }
    }

    pub fn flush(&self) {
        if let Self::Gpu(ctx) = self {
            ctx.flush();
        }
    }

    pub fn sync(&self) {
        if let Self::Gpu(ctx) = self {
            ctx.sync();
        }
    }

    pub fn same_device(&self, other: &Device) -> bool {
        match (self, other) {
            (Device::Cpu, Device::Cpu) => true,
            (Device::Gpu(a), Device::Gpu(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.name())
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.name())
    }
}

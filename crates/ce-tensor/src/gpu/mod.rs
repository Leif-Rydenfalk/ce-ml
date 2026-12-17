pub mod gguf_kernels;
pub mod kernels;
pub mod kv_kernels;
pub mod ops;
pub mod pascal_kernels;
pub mod pool;

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, RwLock};
use std::task::{Context, Poll, Waker};
use wgpu::util::DeviceExt;

use crate::error::{Result, TensorError};
use crate::gpu::pool::{BufferPool, PoolStats};

/// Zero-dependency from-scratch oneshot channel implementing `Future` for async WebGPU readback.
struct OneShotState<T> {
    value: Option<T>,
    waker: Option<Waker>,
}

struct OneShotReceiver<T> {
    state: Arc<Mutex<OneShotState<T>>>,
}

impl<T> Future for OneShotReceiver<T> {
    type Output = T;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut guard = self.state.lock().unwrap();
        if let Some(val) = guard.value.take() {
            Poll::Ready(val)
        } else {
            guard.waker = Some(cx.waker().clone());
            Poll::Pending
        }
    }
}

fn oneshot<T>() -> (impl FnOnce(T) + Send + 'static, OneShotReceiver<T>)
where
    T: Send + 'static,
{
    let state = Arc::new(Mutex::new(OneShotState {
        value: None,
        waker: None,
    }));
    let tx_state = Arc::clone(&state);
    let sender = move |val: T| {
        let waker = {
            let mut guard = tx_state.lock().unwrap();
            guard.value = Some(val);
            guard.waker.take()
        };
        if let Some(w) = waker {
            w.wake();
        }
    };
    (sender, OneShotReceiver { state })
}

/// A GPU storage buffer holding contiguous `f32` or `u32` elements in device memory.
/// Automatically returns its backing `wgpu::Buffer` to `BufferPool` on drop when pooled.
pub struct GpuBuffer {
    buffer: Option<wgpu::Buffer>,
    pub len: usize,
    pub byte_len: u64,
    capacity: u64,
    pool: Option<Arc<BufferPool>>,
}

// SAFETY: On single-threaded wasm32-unknown-unknown (without atomics), there is only one thread.
#[cfg(target_arch = "wasm32")]
unsafe impl Send for GpuBuffer {}
#[cfg(target_arch = "wasm32")]
unsafe impl Sync for GpuBuffer {}

impl GpuBuffer {
    #[inline]
    pub fn raw(&self) -> &wgpu::Buffer {
        self.buffer.as_ref().expect("GpuBuffer still alive")
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        if let (Some(buf), Some(pool)) = (self.buffer.take(), self.pool.take()) {
            pool.release(buf, self.capacity);
        }
    }
}

impl std::fmt::Debug for GpuBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuBuffer")
            .field("len", &self.len)
            .field("byte_len", &self.byte_len)
            .field("capacity", &self.capacity)
            .field("pooled", &self.pool.is_some())
            .finish()
    }
}

struct PendingBatch {
    encoder: Option<wgpu::CommandEncoder>,
    dispatches: usize,
}

/// Shared GPU execution context backed by `wgpu` (Vulkan / Metal / DX12 / Browser WebGPU).
///
/// Features:
/// - Batched `CommandEncoder` submission (up to 256 dispatches per submit)
/// - Power-of-two VRAM slab `BufferPool` with RAII drop recycling
/// - Native sync AND WebGPU-native async readback (`read_f32_async`)
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pub backend_name: String,
    pipelines: RwLock<HashMap<&'static str, Arc<wgpu::ComputePipeline>>>,
    batch: Mutex<PendingBatch>,
    pool: Arc<BufferPool>,
}

// SAFETY: On single-threaded wasm32-unknown-unknown (without atomics), there is only one thread.
#[cfg(target_arch = "wasm32")]
unsafe impl Send for GpuContext {}
#[cfg(target_arch = "wasm32")]
unsafe impl Sync for GpuContext {}

const MAX_BATCH_DISPATCHES: usize = 256;

impl std::fmt::Debug for GpuContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuContext")
            .field("adapter", &self.adapter_name)
            .field("backend", &self.backend_name)
            .finish()
    }
}

impl GpuContext {
    /// Synchronously initialize a high-performance GPU adapter (native targets only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new() -> Result<Arc<Self>> {
        pollster::block_on(Self::new_async())
    }

    /// Asynchronously initialize a GPU adapter (works on both Native and Browser WebGPU!).
    pub async fn new_async() -> Result<Arc<Self>> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .map_err(|e| TensorError::Gpu(format!("no GPU adapter available: {e}")))?;

        let info = adapter.get_info();
        let adapter_limits = adapter.limits();

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("ce-tensor-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter_limits,
                ..Default::default()
            })
            .await
            .map_err(|e| TensorError::Gpu(format!("failed to create GPU device: {e}")))?;

        device.on_uncaptured_error(Arc::new(|err| {
            eprintln!("[wgpu UNCAPTURED ERROR] {err}");
        }));

        Ok(Arc::new(Self {
            device,
            queue,
            adapter_name: if info.name.is_empty() {
                "WebGPU".to_string()
            } else {
                info.name
            },
            backend_name: format!("{:?}", info.backend),
            pipelines: RwLock::new(HashMap::new()),
            batch: Mutex::new(PendingBatch {
                encoder: None,
                dispatches: 0,
            }),
            pool: Arc::new(BufferPool::new()),
        }))
    }

    pub fn pool_stats(&self) -> PoolStats {
        self.pool.stats()
    }

    pub fn clear_pool(&self) {
        self.pool.clear();
    }

    /// Retrieve or compile-and-cache a WGSL compute pipeline by name.
    pub fn pipeline(&self, name: &'static str, wgsl: &'static str) -> Arc<wgpu::ComputePipeline> {
        if let Some(p) = self.pipelines.read().unwrap().get(name) {
            return Arc::clone(p);
        }
        let mut map = self.pipelines.write().unwrap();
        if let Some(p) = map.get(name) {
            return Arc::clone(p);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let _guard = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
        #[cfg(not(target_arch = "wasm32"))]
        {
            let info = pollster::block_on(shader.get_compilation_info());
            for msg in &info.messages {
                if matches!(msg.message_type, wgpu::CompilationMessageType::Error) {
                    eprintln!("[WGSL ERROR in {name}] {:?}: {}", msg.location, msg.message);
                }
            }
            if let Some(err) = pollster::block_on(_guard.pop()) {
                panic!("WGSL shader '{name}' failed: {err}");
            }
        }
        let pipeline = Arc::new(
            self.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: None,
                    module: &shader,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                }),
        );
        map.insert(name, Arc::clone(&pipeline));
        pipeline
    }

    /// Acquire a pooled GPU storage buffer for `len` f32s (contents undefined — caller overwrites).
    pub fn alloc_f32(&self, len: usize) -> Arc<GpuBuffer> {
        let byte_len = ((len.max(1)) * std::mem::size_of::<f32>()) as u64;
        let (buffer, capacity) = self.pool.acquire(&self.device, byte_len);
        Arc::new(GpuBuffer {
            buffer: Some(buffer),
            len,
            byte_len,
            capacity,
            pool: Some(Arc::clone(&self.pool)),
        })
    }

    /// Acquire a pooled GPU storage buffer guaranteed to be zero-filled via GPU DMA `clear_buffer`.
    pub fn alloc_f32_zeroed(&self, len: usize) -> Arc<GpuBuffer> {
        let buf = self.alloc_f32(len);
        let clear_bytes = (buf.byte_len + 3) & !3;
        let mut batch = self.batch.lock().unwrap();
        let encoder = batch.encoder.get_or_insert_with(|| {
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("ce-tensor-batch"),
                })
        });
        encoder.clear_buffer(buf.raw(), 0, Some(clear_bytes));
        buf
    }

    /// Upload an `f32` slice to a new GPU storage buffer (mapped at creation, hazard-free).
    pub fn upload_f32(&self, data: &[f32]) -> Arc<GpuBuffer> {
        let bytes: &[u8] = if data.is_empty() {
            &[0u8; 4]
        } else {
            bytemuck::cast_slice(data)
        };
        let buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ce-tensor-upload-f32"),
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
        Arc::new(GpuBuffer {
            buffer: Some(buffer),
            len: data.len(),
            byte_len: bytes.len() as u64,
            capacity: bytes.len() as u64,
            pool: None,
        })
    }

    /// Upload a `u32` slice (e.g. token IDs / targets) to a GPU storage buffer.
    pub fn upload_u32(&self, data: &[u32]) -> Arc<GpuBuffer> {
        let bytes: &[u8] = if data.is_empty() {
            &[0u8; 4]
        } else {
            bytemuck::cast_slice(data)
        };
        let buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ce-tensor-upload-u32"),
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
        Arc::new(GpuBuffer {
            buffer: Some(buffer),
            len: data.len(),
            byte_len: bytes.len() as u64,
            capacity: bytes.len() as u64,
            pool: None,
        })
    }

    /// Clone a GPU buffer via fast device-to-device DMA copy.
    pub fn clone_buffer(&self, src: &GpuBuffer) -> Arc<GpuBuffer> {
        let dst = self.alloc_f32(src.len);
        let mut batch = self.batch.lock().unwrap();
        let encoder = batch.encoder.get_or_insert_with(|| {
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("ce-tensor-batch"),
                })
        });
        encoder.copy_buffer_to_buffer(src.raw(), 0, dst.raw(), 0, src.byte_len);
        batch.dispatches += 1;
        if batch.dispatches >= MAX_BATCH_DISPATCHES {
            if let Some(enc) = batch.encoder.take() {
                batch.dispatches = 0;
                drop(batch);
                self.queue.submit(Some(enc.finish()));
            }
        }
        dst
    }

    /// Write an `f32` slice into `dst` at element offset `elem_offset` via batched DMA copy
    /// (hazard-free ordering with prior/subsequent compute dispatches, zero queue flush stall).
    pub fn write_f32_at(&self, dst: &GpuBuffer, elem_offset: usize, data: &[f32]) {
        if data.is_empty() {
            return;
        }
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let staging = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ce-tensor-stage-f32"),
                contents: bytes,
                usage: wgpu::BufferUsages::COPY_SRC,
            });
        let mut batch = self.batch.lock().unwrap();
        let encoder = batch.encoder.get_or_insert_with(|| {
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("ce-tensor-batch"),
                })
        });
        encoder.copy_buffer_to_buffer(
            &staging,
            0,
            dst.raw(),
            (elem_offset * 4) as u64,
            bytes.len() as u64,
        );
        batch.dispatches += 1;
        if batch.dispatches >= MAX_BATCH_DISPATCHES {
            if let Some(enc) = batch.encoder.take() {
                batch.dispatches = 0;
                drop(batch);
                self.queue.submit(Some(enc.finish()));
            }
        }
    }

    /// Write a `u32` slice into `dst` at element offset `elem_offset` via batched DMA copy.
    pub fn write_u32_at(&self, dst: &GpuBuffer, elem_offset: usize, data: &[u32]) {
        if data.is_empty() {
            return;
        }
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let staging = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ce-tensor-stage-u32"),
                contents: bytes,
                usage: wgpu::BufferUsages::COPY_SRC,
            });
        let mut batch = self.batch.lock().unwrap();
        let encoder = batch.encoder.get_or_insert_with(|| {
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("ce-tensor-batch"),
                })
        });
        encoder.copy_buffer_to_buffer(
            &staging,
            0,
            dst.raw(),
            (elem_offset * 4) as u64,
            bytes.len() as u64,
        );
        batch.dispatches += 1;
        if batch.dispatches >= MAX_BATCH_DISPATCHES {
            if let Some(enc) = batch.encoder.take() {
                batch.dispatches = 0;
                drop(batch);
                self.queue.submit(Some(enc.finish()));
            }
        }
    }

    /// Record a compute dispatch into the active batched command encoder.
    pub fn dispatch<P: bytemuck::Pod>(
        &self,
        name: &'static str,
        wgsl: &'static str,
        buffers: &[&GpuBuffer],
        params: &P,
        workgroups: (u32, u32, u32),
    ) {
        if workgroups.0 == 0 || workgroups.1 == 0 || workgroups.2 == 0 {
            return;
        }
        let pipeline = self.pipeline(name, wgsl);
        let uniform = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(name),
                contents: bytemuck::bytes_of(params),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let mut entries = Vec::with_capacity(buffers.len() + 1);
        for (i, buf) in buffers.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: i as u32,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: buf.raw(),
                    offset: 0,
                    size: std::num::NonZeroU64::new(buf.byte_len),
                }),
            });
        }
        entries.push(wgpu::BindGroupEntry {
            binding: buffers.len() as u32,
            resource: uniform.as_entire_binding(),
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(name),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });

        let mut batch = self.batch.lock().unwrap();
        let encoder = batch.encoder.get_or_insert_with(|| {
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("ce-tensor-batch"),
                })
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(name),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups.0, workgroups.1, workgroups.2);
        }
        batch.dispatches += 1;
        if batch.dispatches >= MAX_BATCH_DISPATCHES {
            if let Some(enc) = batch.encoder.take() {
                batch.dispatches = 0;
                drop(batch);
                self.queue.submit(Some(enc.finish()));
            }
        }
    }

    /// Concatenate multiple small GPU buffers into one destination buffer in the active batch.
    pub fn copy_many_into(&self, srcs: &[Arc<GpuBuffer>], dst: &GpuBuffer) {
        let mut batch = self.batch.lock().unwrap();
        let encoder = batch.encoder.get_or_insert_with(|| {
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("ce-tensor-batch"),
                })
        });
        let mut offset = 0u64;
        for s in srcs {
            encoder.copy_buffer_to_buffer(s.raw(), 0, dst.raw(), offset, s.byte_len);
            offset += s.byte_len;
        }
    }

    /// Copy a contiguous byte sub-range between two GPU buffers in the active command batch
    /// using the hardware DMA engine (zero compute dispatch, zero bind-group allocation!).
    pub fn copy_sub_buffer(
        &self,
        src: &GpuBuffer,
        src_offset: u64,
        dst: &GpuBuffer,
        dst_offset: u64,
        byte_len: u64,
    ) {
        if byte_len == 0 {
            return;
        }
        let mut batch = self.batch.lock().unwrap();
        let encoder = batch.encoder.get_or_insert_with(|| {
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("ce-tensor-batch"),
                })
        });
        encoder.copy_buffer_to_buffer(src.raw(), src_offset, dst.raw(), dst_offset, byte_len);
    }

    /// Submit all queued compute commands to the GPU queue.
    pub fn flush(&self) {
        let mut batch = self.batch.lock().unwrap();
        if let Some(enc) = batch.encoder.take() {
            batch.dispatches = 0;
            drop(batch);
            self.queue.submit(Some(enc.finish()));
        }
    }

    /// Submit all queued compute commands and block until the GPU finishes execution (native).
    pub fn sync(&self) {
        let submitted = {
            let mut batch = self.batch.lock().unwrap();
            if let Some(enc) = batch.encoder.take() {
                batch.dispatches = 0;
                drop(batch);
                self.queue.submit(Some(enc.finish()));
                true
            } else {
                false
            }
        };
        if !submitted {
            // Advance wgpu submission tracker so dropped GPU buffers (e.g. during weight loading)
            // are reclaimed immediately on Metal/Vulkan even when no compute pass was queued.
            self.queue.submit(std::iter::empty());
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
        }
    }

    /// Asynchronously read back a GPU f32 buffer to host memory (works on Native AND WebGPU!).
    pub async fn read_f32_async(&self, src: &GpuBuffer) -> Result<Vec<f32>> {
        if src.len == 0 {
            return Ok(Vec::new());
        }
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ce-tensor-staging-read"),
            size: src.byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        {
            let mut batch = self.batch.lock().unwrap();
            let mut encoder = batch.encoder.take().unwrap_or_else(|| {
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("ce-tensor-readback"),
                    })
            });
            batch.dispatches = 0;
            encoder.copy_buffer_to_buffer(src.raw(), 0, &staging, 0, src.byte_len);
            drop(batch);
            self.queue.submit(Some(encoder.finish()));
        }

        let slice = staging.slice(..);
        let (tx, rx) = oneshot();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            tx(res);
        });

        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
        }

        rx.await
            .map_err(|e| TensorError::Gpu(format!("buffer map failed: {e:?}")))?;

        let data = slice
            .get_mapped_range()
            .map_err(|e| TensorError::Gpu(format!("get_mapped_range failed: {e}")))?;
        let floats: &[f32] = bytemuck::cast_slice(&data);
        let out = floats[..src.len].to_vec();
        drop(data);
        staging.unmap();
        Ok(out)
    }

    /// Synchronously read back a GPU f32 buffer to host CPU memory (native targets).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_f32(&self, src: &GpuBuffer) -> Result<Vec<f32>> {
        pollster::block_on(self.read_f32_async(src))
    }

    /// On wasm32, synchronous blocking GPU readback is forbidden by WebGPU — use `read_f32_async`.
    #[cfg(target_arch = "wasm32")]
    pub fn read_f32(&self, _src: &GpuBuffer) -> Result<Vec<f32>> {
        Err(TensorError::Gpu(
            "synchronous GPU readback is unsupported on WebGPU/WASM; use `.to_vec_async().await`".into(),
        ))
    }
}

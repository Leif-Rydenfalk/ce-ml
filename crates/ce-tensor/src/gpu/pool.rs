//! Low-level power-of-two VRAM slab buffer pool for `wgpu::Buffer` recycling.
//!
//! Eliminates per-op GPU allocator churn during training loops by returning dropped
//! `GpuBuffer` handles into size-class free lists bounded per bucket.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const MAX_BUFFERS_PER_BUCKET: usize = 64;
const MIN_BUCKET_BYTES: u64 = 64;
const MAX_POOLABLE_BUFFER_BYTES: u64 = 16 * 1024 * 1024;
const MAX_TOTAL_POOLED_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Debug, Clone, Copy, Default)]
pub struct PoolStats {
    pub hits: u64,
    pub misses: u64,
    pub recycled: u64,
    pub pooled_buffers: usize,
    pub pooled_bytes: u64,
}

struct PoolInner {
    buckets: HashMap<u64, Vec<wgpu::Buffer>>,
    hits: u64,
    misses: u64,
    recycled: u64,
    pooled_bytes: u64,
}

/// Power-of-two GPU storage buffer slab allocator.
pub struct BufferPool {
    inner: Mutex<PoolInner>,
}

impl Default for BufferPool {
    fn default() -> Self {
        Self::new()
    }
}

impl BufferPool {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(PoolInner {
                buckets: HashMap::new(),
                hits: 0,
                misses: 0,
                recycled: 0,
                pooled_bytes: 0,
            }),
        }
    }

    #[inline]
    pub fn bucket_size(min_bytes: u64) -> u64 {
        min_bytes.max(MIN_BUCKET_BYTES).next_power_of_two()
    }

    /// Acquire a GPU storage buffer of at least `min_bytes` (reusing a pooled slab when available).
    pub fn acquire(
        self: &Arc<Self>,
        device: &wgpu::Device,
        min_bytes: u64,
    ) -> (wgpu::Buffer, u64) {
        let cap = Self::bucket_size(min_bytes);
        {
            let mut inner = self.inner.lock().unwrap();
            if let Some(vec) = inner.buckets.get_mut(&cap) {
                if let Some(buf) = vec.pop() {
                    inner.hits += 1;
                    inner.pooled_bytes = inner.pooled_bytes.saturating_sub(cap);
                    return (buf, cap);
                }
            }
            inner.misses += 1;
        }
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ce-tensor-slab"),
            size: cap,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        (buf, cap)
    }

    /// Return a buffer back to its power-of-two size class for reuse.
    pub fn release(&self, buf: wgpu::Buffer, cap: u64) {
        if cap > MAX_POOLABLE_BUFFER_BYTES {
            return; // Large weight/embedding slabs drop immediately instead of pinning VRAM.
        }
        let mut inner = self.inner.lock().unwrap();
        if inner.pooled_bytes + cap > MAX_TOTAL_POOLED_BYTES {
            return;
        }
        let vec = inner.buckets.entry(cap).or_default();
        if vec.len() < MAX_BUFFERS_PER_BUCKET {
            vec.push(buf);
            inner.recycled += 1;
            inner.pooled_bytes += cap;
        }
        // Otherwise `buf` drops and is freed by wgpu.
    }

    pub fn stats(&self) -> PoolStats {
        let inner = self.inner.lock().unwrap();
        let pooled_buffers = inner.buckets.values().map(|v| v.len()).sum();
        PoolStats {
            hits: inner.hits,
            misses: inner.misses,
            recycled: inner.recycled,
            pooled_buffers,
            pooled_bytes: inner.pooled_bytes,
        }
    }

    pub fn clear(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.buckets.clear();
        inner.pooled_bytes = 0;
    }
}

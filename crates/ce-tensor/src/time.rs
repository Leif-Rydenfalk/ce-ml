//! Cross-platform monotonic timer working on both native targets and `wasm32-unknown-unknown`.

#[cfg(not(target_arch = "wasm32"))]
pub struct Timer {
    start: std::time::Instant,
}

#[cfg(not(target_arch = "wasm32"))]
impl Timer {
    pub fn now() -> Self {
        Self {
            start: std::time::Instant::now(),
        }
    }

    pub fn elapsed_secs_f32(&self) -> f32 {
        self.start.elapsed().as_secs_f32()
    }
}

#[cfg(target_arch = "wasm32")]
pub struct Timer {
    start_ms: f64,
}

#[cfg(target_arch = "wasm32")]
impl Timer {
    pub fn now() -> Self {
        Self {
            start_ms: js_sys::Date::now(),
        }
    }

    pub fn elapsed_secs_f32(&self) -> f32 {
        ((js_sys::Date::now() - self.start_ms) / 1000.0).max(0.0) as f32
    }
}

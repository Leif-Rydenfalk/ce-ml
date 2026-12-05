//! Composable learning-rate schedules.

use std::f32::consts::PI;

pub trait LrSchedule: Send + Sync {
    fn lr_at(&self, step: usize) -> f32;
}

/// Linear warmup followed by cosine decay to `min_lr`.
#[derive(Debug, Clone, Copy)]
pub struct CosineSchedule {
    pub max_lr: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub total_steps: usize,
}

impl CosineSchedule {
    pub fn new(max_lr: f32, min_lr: f32, warmup_steps: usize, total_steps: usize) -> Self {
        Self {
            max_lr,
            min_lr,
            warmup_steps,
            total_steps: total_steps.max(1),
        }
    }
}

impl LrSchedule for CosineSchedule {
    fn lr_at(&self, step: usize) -> f32 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return self.max_lr * ((step + 1) as f32 / self.warmup_steps as f32);
        }
        if step >= self.total_steps {
            return self.min_lr;
        }
        let decay_steps = self.total_steps.saturating_sub(self.warmup_steps).max(1);
        let progress = ((step - self.warmup_steps) as f32 / decay_steps as f32).clamp(0.0, 1.0);
        let coeff = 0.5 * (1.0 + (PI * progress).cos());
        self.min_lr + coeff * (self.max_lr - self.min_lr)
    }
}

/// Constant learning rate.
#[derive(Debug, Clone, Copy)]
pub struct ConstantSchedule {
    pub lr: f32,
}

impl LrSchedule for ConstantSchedule {
    fn lr_at(&self, _step: usize) -> f32 {
        self.lr
    }
}

//! Composable training loop (`Trainer`) with gradient accumulation, grad-norm clipping,
//! LR scheduling, throughput telemetry, and extensible `Callback` hooks.

use ce_nn::VarMap;
use ce_tensor::{Result, Timer};

use crate::data::{Dataset, TokenBatch, TokenDataLoader, TokenExample};
use crate::grad::{clip_grad_norm, scale_grads};
use crate::optimizer::Optimizer;
use crate::schedule::LrSchedule;

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub grad_accum_steps: usize,
    pub max_grad_norm: f32,
    pub log_every: usize,
    pub seed: u64,
    pub pad_id: u32,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            steps: 300,
            batch_size: 16,
            grad_accum_steps: 1,
            max_grad_norm: 1.0,
            log_every: 25,
            seed: 42,
            pad_id: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct StepMetrics {
    pub step: usize,
    pub total_steps: usize,
    pub loss: f32,
    pub perplexity: f32,
    pub lr: f32,
    pub grad_norm: f32,
    pub tokens_per_sec: f32,
    pub elapsed_secs: f32,
}

#[derive(Debug, Clone)]
pub struct TrainSummary {
    pub steps: usize,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub best_loss: f32,
    pub total_tokens: usize,
    pub elapsed_secs: f32,
    pub avg_tokens_per_sec: f32,
}

/// Extensible callback hook invoked during training.
pub trait Callback {
    fn on_step(&mut self, _metrics: &StepMetrics) {}
    fn on_finish(&mut self, _summary: &TrainSummary) {}
}

/// Default stderr logger callback.
pub struct ConsoleLogger {
    pub log_every: usize,
}

impl Callback for ConsoleLogger {
    fn on_step(&mut self, m: &StepMetrics) {
        if m.step == 1 || m.step == m.total_steps || (self.log_every > 0 && m.step % self.log_every == 0) {
            println!(
                "step {:4}/{} | loss {:6.4} | ppl {:7.2} | lr {:.2e} | gnorm {:5.2} | {:7.0} tok/s | {:5.1}s",
                m.step,
                m.total_steps,
                m.loss,
                m.perplexity,
                m.lr,
                m.grad_norm,
                m.tokens_per_sec,
                m.elapsed_secs
            );
        }
    }
}

/// Composable trainer orchestrating forward, backward, grad accumulation, clipping, and optimizer steps.
pub struct Trainer<'a, O: Optimizer, S: LrSchedule> {
    pub varmap: &'a VarMap,
    pub optimizer: O,
    pub schedule: S,
    pub config: TrainConfig,
    callbacks: Vec<Box<dyn Callback + 'a>>,
}

impl<'a, O: Optimizer, S: LrSchedule> Trainer<'a, O, S> {
    pub fn new(varmap: &'a VarMap, optimizer: O, schedule: S, config: TrainConfig) -> Self {
        Self {
            varmap,
            optimizer,
            schedule,
            config,
            callbacks: Vec::new(),
        }
    }

    pub fn with_callback(mut self, cb: impl Callback + 'a) -> Self {
        self.callbacks.push(Box::new(cb));
        self
    }

    /// Run training over any dataset and any differentiable loss function `loss_fn(&TokenBatch) -> Result<Tensor>`.
    pub fn fit<D, F>(&mut self, dataset: &D, mut loss_fn: F) -> Result<TrainSummary>
    where
        D: Dataset<Item = TokenExample>,
        F: FnMut(&TokenBatch) -> Result<ce_tensor::Tensor>,
    {
        let params = self.varmap.params();
        let accum = self.config.grad_accum_steps.max(1);
        let mut loader = TokenDataLoader::new(
            dataset,
            self.config.batch_size,
            self.config.pad_id,
            self.config.seed,
        );

        let t0 = Timer::now();
        let mut total_tokens = 0usize;
        let mut initial_loss = 0.0f32;
        let mut final_loss = 0.0f32;
        let mut best_loss = f32::INFINITY;

        for step in 0..self.config.steps {
            let step_start = Timer::now();
            self.optimizer.zero_grad();

            let mut step_loss = 0.0f32;
            let mut step_tokens = 0usize;

            for _ in 0..accum {
                let batch = loader.next_batch();
                step_tokens += batch.batch_size * batch.seq_len;
                let loss = loss_fn(&batch)?;
                step_loss += loss.to_scalar()? / (accum as f32);
                loss.backward()?;
            }

            if accum > 1 {
                scale_grads(&params, 1.0 / (accum as f32))?;
            }

            let gnorm = if self.config.max_grad_norm > 0.0 {
                clip_grad_norm(&params, self.config.max_grad_norm)?
            } else {
                0.0
            };

            let lr = self.schedule.lr_at(step);
            self.optimizer.step(lr)?;
            self.varmap.device().flush();

            total_tokens += step_tokens;
            if step == 0 {
                initial_loss = step_loss;
            }
            final_loss = step_loss;
            if step_loss < best_loss {
                best_loss = step_loss;
            }

            let step_dt = step_start.elapsed_secs_f32().max(1e-6);
            let metrics = StepMetrics {
                step: step + 1,
                total_steps: self.config.steps,
                loss: step_loss,
                perplexity: step_loss.min(20.0).exp(),
                lr,
                grad_norm: gnorm,
                tokens_per_sec: (step_tokens as f32) / step_dt,
                elapsed_secs: t0.elapsed_secs_f32(),
            };
            for cb in &mut self.callbacks {
                cb.on_step(&metrics);
            }
        }

        self.varmap.device().sync();
        let elapsed = t0.elapsed_secs_f32().max(1e-6);
        let summary = TrainSummary {
            steps: self.config.steps,
            initial_loss,
            final_loss,
            best_loss,
            total_tokens,
            elapsed_secs: elapsed,
            avg_tokens_per_sec: (total_tokens as f32) / elapsed,
        };
        for cb in &mut self.callbacks {
            cb.on_finish(&summary);
        }
        Ok(summary)
    }
}

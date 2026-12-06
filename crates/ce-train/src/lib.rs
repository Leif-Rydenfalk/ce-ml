//! `ce-train`: Composable training library with GPU-native optimizers (`AdamW`, `Sgd`),
//! LR schedules, gradient clipping, LM & Chat SFT datasets, and callback-driven `Trainer`.

pub mod data;
pub mod grad;
pub mod muon;
pub mod optimizer;
pub mod schedule;
pub mod trainer;

pub use data::{
    collate_batch, ChatSftDataset, Dataset, LmDataset, TokenBatch, TokenDataLoader, TokenExample,
    IGNORE_INDEX,
};
pub use grad::{clip_grad_norm, clip_grad_norm_async, grad_norm, grad_norm_async, scale_grads};
pub use muon::{Muon, MuonConfig};
pub use optimizer::{AdamW, AdamWConfig, Optimizer, Sgd, SgdConfig};
pub use schedule::{ConstantSchedule, CosineSchedule, LrSchedule};
pub use trainer::{Callback, ConsoleLogger, StepMetrics, TrainConfig, TrainSummary, Trainer};

#[cfg(test)]
mod tests {
    use super::*;
    use ce_nn::{TransformerConfig, TransformerLM, VarMap};
    use ce_tensor::Device;

    #[test]
    fn test_tiny_transformer_overfits_on_gpu() {
        let dev = Device::best();
        let vm = VarMap::with_seed(dev.clone(), 42);
        let mut cfg = TransformerConfig::tiny_chat(32);
        cfg.d_model = 32;
        cfg.n_layers = 2;
        cfg.n_heads = 4;
        cfg.n_kv_heads = 2;
        cfg.d_ff = 64;

        let model = TransformerLM::new(cfg, vm.builder()).unwrap();
        // Repeating simple token pattern: 1, 2, 3, 4, 5, 6, 7, 8
        let mut stream = Vec::new();
        for _ in 0..64 {
            stream.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        }
        let ds = LmDataset::new(stream, 8, 4);
        let opt = AdamW::new(vm.params(), AdamWConfig::default());
        let sched = CosineSchedule::new(5e-3, 5e-4, 5, 40);
        let tcfg = TrainConfig {
            steps: 40,
            batch_size: 8,
            grad_accum_steps: 1,
            max_grad_norm: 1.0,
            log_every: 20,
            seed: 42,
            pad_id: 0,
        };
        let mut trainer = Trainer::new(&vm, opt, sched, tcfg);
        let summary = trainer
            .fit(&ds, |b| {
                model.loss(&b.input_ids, &b.target_ids, b.batch_size, b.seq_len, b.ignore_index)
            })
            .unwrap();
        eprintln!(
            "Overfit test on {}: initial_loss={:.4} -> final_loss={:.4}",
            dev.name(),
            summary.initial_loss,
            summary.final_loss
        );
        assert!(
            summary.final_loss < summary.initial_loss * 0.25,
            "expected loss to drop sharply: {} -> {}",
            summary.initial_loss,
            summary.final_loss
        );
    }
}

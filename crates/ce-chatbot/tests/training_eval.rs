//! Automated end-to-end integration test running through the entire training phase on GPU,
//! ingesting a real repo file (`README.md`), tracking longitudinal loss/val_loss/recall curves,
//! and asserting all LLM performance & KV-cache parity gates pass!

use std::path::PathBuf;

use ce_chatbot::eval_suite::{run_eval_suite, EvalSuiteConfig};
use ce_tensor::Device;

#[test]
fn test_automated_training_and_llm_performance_improvement() {
    let device = Device::best();
    let repo_readme = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("README.md");

    let cfg = EvalSuiteConfig {
        data_paths: vec![repo_readme],
        steps: 260,
        batch_size: 16,
        d_model: 96,
        n_layers: 3,
        vocab_target: 512,
        eval_points: 3,
        use_muon: true,
        out_dir: None,
        verbose: true,
    };

    let report = run_eval_suite(&device, &cfg).expect("eval suite should run cleanly");
    assert!(
        report.checkpoints.len() >= 4,
        "expected step 0 + 3 longitudinal eval checkpoints"
    );

    let first = report.checkpoints.first().unwrap();
    let last = report.checkpoints.last().unwrap();
    eprintln!(
        "Automated LLM Test on {}: tr_loss {:.4}->{:.4}, val_loss {:.4}->{:.4}, recall {:.1}%->{:.1}%",
        report.device,
        first.train_loss,
        last.train_loss,
        first.val_loss,
        last.val_loss,
        first.recall_score * 100.0,
        last.recall_score * 100.0
    );

    for note in &report.gate_notes {
        eprintln!("  {note}");
    }
    assert!(
        report.gates_passed,
        "one or more automated LLM training/performance gates failed: {:?}",
        report.gate_notes
    );
}

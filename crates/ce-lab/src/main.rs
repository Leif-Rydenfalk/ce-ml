//! `ce-lab` — Real Pretrained `SmolLM2-135M` Native Rust Runner, Honest TinyStories A/B Ablation,
//! Procedural Algebra GRPO-RL (>50% Unseen), and Continuous Awake-TTT Production Server!

mod ab_tinystories;
mod focus_memory;
mod hf_loader;
mod kv_quality;
mod kv_sota;
mod math_rl;
mod platos_key;
mod server;

use std::path::PathBuf;

use ce_tensor::{Device, Result};

use crate::hf_loader::{load_hf_llama_model, load_hf_llama_model_w4, HfBpeTokenizer};
use crate::math_rl::train_and_bench_algebra_rl;
use crate::platos_key::PlatonicMoESystem;
use crate::server::{run_production_server, ServerConfig};

fn arg_str(args: &[String], flag: &str, default: &str) -> String {
    for i in 0..args.len() {
        if args[i] == flag {
            if let Some(v) = args.get(i + 1) {
                return v.clone();
            }
        }
    }
    default.to_string()
}

fn arg_usize(args: &[String], flag: &str, default: usize) -> usize {
    arg_str(args, flag, "").parse().unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("");
    let rest = if args.len() > 2 { &args[2..] } else { &[] };
    let device = match arg_str(rest, "--device", "gpu").as_str() {
        "cpu" => Device::Cpu,
        _ => Device::best(),
    };

    let data_root = std::env::var("CE_DATA_DIR")
        .or_else(|_| std::env::var("HOME").map(|h| format!("{h}/data")))
        .unwrap_or_else(|_| "./data".to_string());
    let default_path = |rel: &str| format!("{data_root}/{rel}");

    let res: Result<()> = (|| -> Result<()> {
        match cmd {
            "ab-test" => {
                let train = PathBuf::from(arg_str(rest, "--train", &default_path("tinystories/train_25mb.txt")));
                let valid = PathBuf::from(arg_str(rest, "--valid", &default_path("tinystories/valid_4mb.txt")));
                let steps = arg_usize(rest, "--steps", 180);
                let batch = arg_usize(rest, "--batch", 8);
                let seq = arg_usize(rest, "--seq", 128);
                let d = arg_usize(rest, "--d-model", 256);
                let l = arg_usize(rest, "--layers", 6);
                ab_tinystories::run_tinystories_ab_test(&device, &train, &valid, steps, batch, seq, d, l)
            }
            "pretrain-ts" => {
                let train = PathBuf::from(arg_str(rest, "--train", &default_path("tinystories/train_25mb.txt")));
                let valid = PathBuf::from(arg_str(rest, "--valid", &default_path("tinystories/valid_4mb.txt")));
                let steps = arg_usize(rest, "--steps", 1200);
                let batch = arg_usize(rest, "--batch", 16);
                let seq = arg_usize(rest, "--seq", 128);
                ab_tinystories::run_tinystories_pretrain(&device, &train, &valid, steps, batch, seq)
            }
            "kv-quality" => {
                let model_dir = PathBuf::from(arg_str(rest, "--model-dir", &default_path("models/SmolLM2-135M-Instruct")));
                let valid = PathBuf::from(arg_str(rest, "--valid", &default_path("tinystories/valid_4mb.txt")));
                let (_, model, _) = load_hf_llama_model(&model_dir, 512, &device)?;
                let tok = HfBpeTokenizer::load(&model_dir.join("tokenizer.json"))?;
                kv_quality::run_kv_quality_bench(&model, &tok, &valid, &device)
            }
            "kv-sota" => {
                let model_dir = PathBuf::from(arg_str(rest, "--model-dir", &default_path("models/SmolLM2-135M-Instruct")));
                let valid = PathBuf::from(arg_str(rest, "--valid", &default_path("tinystories/valid_4mb.txt")));
                let (varmap, model, _) = load_hf_llama_model(&model_dir, 512, &device)?;
                let tok = HfBpeTokenizer::load(&model_dir.join("tokenizer.json"))?;
                kv_sota::run_kv_sota_suite(&varmap, &model, &tok, &valid, &device)?;
                kv_sota::run_duo_probe_bench(&model, &tok, &valid, &device)
            }
            "duo-probe" => {
                let model_dir = PathBuf::from(arg_str(rest, "--model-dir", &default_path("models/SmolLM2-135M-Instruct")));
                let valid = PathBuf::from(arg_str(rest, "--valid", &default_path("tinystories/valid_4mb.txt")));
                let (_, model, _) = load_hf_llama_model(&model_dir, 512, &device)?;
                let tok = HfBpeTokenizer::load(&model_dir.join("tokenizer.json"))?;
                kv_sota::run_duo_probe_bench(&model, &tok, &valid, &device)
            }
            "turbo-gpu" => {
                let model_dir = PathBuf::from(arg_str(rest, "--model-dir", &default_path("models/SmolLM2-135M-Instruct")));
                let valid = PathBuf::from(arg_str(rest, "--valid", &default_path("tinystories/valid_4mb.txt")));
                let (_, model, _) = load_hf_llama_model(&model_dir, 512, &device)?;
                let tok = HfBpeTokenizer::load(&model_dir.join("tokenizer.json"))?;
                kv_sota::run_turbo_gpu_bench(&model, &tok, &valid, &device)
            }
            "batch-bench" => {
                let model_dir = PathBuf::from(arg_str(rest, "--model-dir", &default_path("models/SmolLM2-135M-Instruct")));
                let ctx = arg_usize(rest, "--ctx", 256);
                let steps = arg_usize(rest, "--steps", 32);
                let use_w4 = rest.iter().any(|a| a == "--w4");
                let (_, model, _) = if use_w4 {
                    load_hf_llama_model_w4(&model_dir, ctx + 128, &device)?
                } else {
                    load_hf_llama_model(&model_dir, ctx + 128, &device)?
                };
                let tok = HfBpeTokenizer::load(&model_dir.join("tokenizer.json"))?;
                kv_sota::run_batch_bench(&model, &tok, &device, ctx, steps)
            }
            "pool-bench" => {
                let model_dir = PathBuf::from(arg_str(rest, "--model-dir", &default_path("models/SmolLM2-135M-Instruct")));
                let use_w4 = rest.iter().any(|a| a == "--w4");
                let (_, model, _) = if use_w4 {
                    load_hf_llama_model_w4(&model_dir, 512, &device)?
                } else {
                    load_hf_llama_model(&model_dir, 512, &device)?
                };
                let tok = HfBpeTokenizer::load(&model_dir.join("tokenizer.json"))?;
                kv_sota::run_pool_bench(&model, &tok, &device)
            }
            "basin-bench" => {
                let model_dir = PathBuf::from(arg_str(rest, "--model-dir", &default_path("models/SmolLM2-135M-Instruct")));
                let valid = PathBuf::from(arg_str(rest, "--valid", &default_path("tinystories/valid_4mb.txt")));
                let ctx = arg_usize(rest, "--ctx", 1024);
                let only = arg_str(rest, "--only", "");
                let only_opt = if only.is_empty() { None } else { Some(only.as_str()) };
                let use_w4 = rest.iter().any(|a| a == "--w4");
                let (_, model, _) = if use_w4 {
                    load_hf_llama_model_w4(&model_dir, ctx + 512, &device)?
                } else {
                    load_hf_llama_model(&model_dir, ctx + 512, &device)?
                };
                let tok = HfBpeTokenizer::load(&model_dir.join("tokenizer.json"))?;
                kv_sota::run_basin_long_ctx_bench(&model, &tok, &valid, ctx, only_opt, &device)
            }
            "parity-check" => {
                let model_dir = PathBuf::from(arg_str(rest, "--model-dir", &default_path("models/SmolLM2-135M-Instruct")));
                let in_json = PathBuf::from(arg_str(rest, "--in", "/tmp/parity_in.json"));
                let out_json = PathBuf::from(arg_str(rest, "--out", "/tmp/parity_rust.json"));
                let (_, model, _) = load_hf_llama_model(&model_dir, 512, &device)?;
                kv_quality::run_parity_dump(&model, &in_json, &out_json, &device)
            }
            "niah-2048" => {
                let model_dir = PathBuf::from(arg_str(rest, "--model-dir", &default_path("models/SmolLM2-135M-Instruct")));
                let (_, model, _) = load_hf_llama_model(&model_dir, 2048, &device)?;
                let tok = HfBpeTokenizer::load(&model_dir.join("tokenizer.json"))?;
                kv_quality::run_niah_2048(&model, &tok, &device)
            }
            "bench-smol" => {
                let model_dir = PathBuf::from(arg_str(rest, "--model-dir", &default_path("models/SmolLM2-135M-Instruct")));
                let (_, model, _) = load_hf_llama_model(&model_dir, 1024, &device)?;
                kv_quality::run_smol_speed_bench(&model, &device)
            }
            "focus-bench" => {
                let model_dir = PathBuf::from(arg_str(rest, "--model-dir", &default_path("models/SmolLM2-135M-Instruct")));
                let (_, model, _) = load_hf_llama_model(&model_dir, 512, &device)?;
                let tok = HfBpeTokenizer::load(&model_dir.join("tokenizer.json"))?;
                focus_memory::run_movable_focus_bench(&model, &tok, &device)
            }
            "scale-bench" => {
                let t1_dir = PathBuf::from(arg_str(rest, "--t1-dir", &default_path("models/SmolLM2-360M-Instruct")));
                let t2_dir = PathBuf::from(arg_str(rest, "--t2-dir", &default_path("models/SmolLM2-135M-Instruct")));
                let (_, m135, _) = load_hf_llama_model(&t2_dir, 1024, &device)?;
                let (_, m360, _) = load_hf_llama_model(&t1_dir, 1024, &device)?;
                let tok = HfBpeTokenizer::load(&t2_dir.join("tokenizer.json"))?;
                focus_memory::run_scaling_stress_bench(&m135, &m360, &tok, &device)
            }
            "math-rl" => {
                let sft = arg_usize(rest, "--sft-steps", 650);
                let rl = arg_usize(rest, "--rl-steps", 120);
                let _ = train_and_bench_algebra_rl(&device, sft, rl)?;
                Ok(())
            }
            "plato-test" => {
                let t1_dir = PathBuf::from(arg_str(rest, "--t1-dir", &default_path("models/SmolLM2-360M-Instruct")));
                let t2_dir = PathBuf::from(arg_str(rest, "--t2-dir", &default_path("models/SmolLM2-135M-Instruct")));
                let steps = arg_usize(rest, "--steps", 160);
                let (_, t1, _) = load_hf_llama_model(&t1_dir, 512, &device)?;
                let (_, t2, _) = load_hf_llama_model(&t2_dir, 512, &device)?;
                let tok = HfBpeTokenizer::load(&t2_dir.join("tokenizer.json"))?;
                let _ = PlatonicMoESystem::bootstrap_and_train(&t1, &t2, &tok, &device, steps)?;
                Ok(())
            }
            "brain-proof" => {
                let t1_dir = PathBuf::from(arg_str(rest, "--t1-dir", &default_path("models/SmolLM2-360M-Instruct")));
                let t2_dir = PathBuf::from(arg_str(rest, "--t2-dir", &default_path("models/SmolLM2-135M-Instruct")));
                let (_, t1, _) = load_hf_llama_model(&t1_dir, 512, &device)?;
                let (_, t2, _) = load_hf_llama_model(&t2_dir, 512, &device)?;
                let tok = HfBpeTokenizer::load(&t2_dir.join("tokenizer.json"))?;
                platos_key::run_modular_brain_proof(&t1, &t2, &tok, &device)
            }
            "serve" => {
                let cfg = ServerConfig {
                    t1_dir: PathBuf::from(arg_str(rest, "--t1-dir", &default_path("models/SmolLM2-360M-Instruct"))),
                    model_dir: PathBuf::from(arg_str(rest, "--model-dir", &default_path("models/SmolLM2-135M-Instruct"))),
                    addr: arg_str(rest, "--addr", "0.0.0.0:8787"),
                    web_dir: PathBuf::from(arg_str(rest, "--web", "apps/web")),
                    sft_steps: arg_usize(rest, "--sft-steps", 200),
                    rl_steps: arg_usize(rest, "--rl-steps", 20),
                    plato_steps: arg_usize(rest, "--plato-steps", 80),
                    awake_secs: arg_usize(rest, "--awake-secs", 90) as u64,
                    use_w4: rest.iter().any(|a| a == "--w4"),
                };
                run_production_server(cfg, device)
            }
            _ => {
                eprintln!("ce-lab — Honest TinyStories A/B, Plato's Key Multi-Model MoE, Algebra GRPO-RL & Awake-TTT Server");
                eprintln!("  ce-lab ab-test    [--train path] [--valid path] [--steps 160] [--d-model 256] [--layers 6]");
                eprintln!("  ce-lab plato-test [--t1-dir path] [--t2-dir path] [--steps 160]");
                eprintln!("  ce-lab math-rl    [--sft-steps 650] [--rl-steps 120]");
                eprintln!("  ce-lab serve      [--t1-dir path] [--model-dir path] [--addr 0.0.0.0:8787] [--awake-secs 45]");
                Ok(())
            }
        }
    })();
    if let Err(e) = res {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

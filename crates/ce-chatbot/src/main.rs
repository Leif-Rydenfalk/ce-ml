use ce_chatbot::{corpus, eval_suite, server};

use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

use ce_infer::{
    BpeTokenizer, ChatSession, ChatTemplate, GenerateConfig, SamplingConfig, Tokenizer,
    DEFAULT_SPECIAL_TOKENS,
};
use ce_nn::{
    DeepSeekMlaLM, KvCacheKind, MlaCacheKind, MlaConfig, PascalYocoMlaLM, TransformerConfig,
    TransformerLM, VarMap,
};
use ce_tensor::{no_grad, Device, Result};
use ce_train::{
    AdamW, AdamWConfig, Callback, ChatSftDataset, ConsoleLogger, CosineSchedule, Dataset, Muon,
    MuonConfig, Optimizer, StepMetrics, TrainConfig, Trainer,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CheckpointMeta {
    model_config: TransformerConfig,
    system_prompt: String,
    final_loss: f32,
    steps: usize,
}

struct LivePreviewCallback<'a> {
    model: &'a TransformerLM,
    tokenizer: &'a BpeTokenizer,
    every: usize,
}

impl<'a> Callback for LivePreviewCallback<'a> {
    fn on_step(&mut self, m: &StepMetrics) {
        if self.every > 0 && (m.step % self.every == 0 || m.step == m.total_steps) {
            let mut session = ChatSession::new(
                self.model,
                self.tokenizer,
                Some(corpus::SYSTEM_PROMPT),
                GenerateConfig {
                    max_new_tokens: 48,
                    stop_tokens: Vec::new(),
                    sampling: SamplingConfig::greedy(),
                },
            );
            let probe = "who are you?";
            if let Ok(ans) = session.reply(probe) {
                println!("  [preview @ step {}] user: \"{probe}\" -> bot: \"{ans}\"", m.step);
            }
        }
    }
}

fn parse_device(args: &[String]) -> Result<Device> {
    for i in 0..args.len() {
        if args[i] == "--device" {
            if let Some(val) = args.get(i + 1) {
                return match val.as_str() {
                    "cpu" => Ok(Device::cpu()),
                    "gpu" => Device::gpu(),
                    _ => Ok(Device::best()),
                };
            }
        }
    }
    Ok(Device::best())
}

fn parse_usize_arg(args: &[String], flag: &str, default: usize) -> usize {
    for i in 0..args.len() {
        if args[i] == flag {
            if let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                return v;
            }
        }
    }
    default
}

fn parse_str_arg(args: &[String], flag: &str, default: &str) -> String {
    for i in 0..args.len() {
        if args[i] == flag {
            if let Some(v) = args.get(i + 1) {
                return v.clone();
            }
        }
    }
    default.to_string()
}

fn build_model_config(vocab_size: usize, d_model: usize, n_layers: usize) -> TransformerConfig {
    let mut cfg = TransformerConfig::tiny_chat(vocab_size);
    cfg.d_model = d_model;
    cfg.n_layers = n_layers;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2; // Grouped-Query Attention
    cfg.d_ff = (d_model * 3).max(64);
    cfg.max_seq_len = 192;
    cfg
}

fn cmd_train(args: &[String]) -> Result<()> {
    let device = parse_device(args)?;
    let steps = parse_usize_arg(args, "--steps", 350);
    let batch_size = parse_usize_arg(args, "--batch", 16);
    let d_model = parse_usize_arg(args, "--d-model", 128);
    let n_layers = parse_usize_arg(args, "--layers", 4);
    let vocab_target = parse_usize_arg(args, "--vocab", 512);
    let ckpt_dir = PathBuf::from(parse_str_arg(args, "--out", "checkpoints"));

    println!("============================================================");
    println!("  ce-ml Dumb Chatbot LLM Trainer (Pure Rust + wgpu GPU)");
    println!("============================================================");
    println!("Device      : {}", device.name());

    let convs = corpus::build_conversations();
    let tok_text = corpus::tokenizer_training_text(&convs);
    let tokenizer = BpeTokenizer::train(&tok_text, vocab_target, DEFAULT_SPECIAL_TOKENS);
    println!(
        "Tokenizer   : BPE (vocab_size={}, merges={})",
        tokenizer.vocab_size(),
        tokenizer.merges.len()
    );

    let encoded: Vec<(Vec<u32>, Vec<bool>)> = convs
        .iter()
        .map(|c| ChatTemplate::encode_sft(c, &tokenizer))
        .collect();
    let max_len = encoded.iter().map(|(ids, _)| ids.len()).max().unwrap_or(0);
    let dataset = ChatSftDataset::from_masked_sequences(encoded, tokenizer.pad_id(), 192);
    println!(
        "Dataset     : {} chat conversations (max_tokens={})",
        dataset.len(),
        max_len
    );

    let cfg = build_model_config(tokenizer.vocab_size(), d_model, n_layers);
    let varmap = VarMap::with_seed(device.clone(), 42);
    let model = TransformerLM::new(cfg.clone(), varmap.builder())?;
    println!(
        "Model       : TransformerLM (Llama-style: RmsNorm + RoPE + GQA {}/{} + SwiGLU + tied emb)",
        cfg.n_heads, cfg.n_kv_heads
    );
    println!(
        "Params      : {} ({:.2}M) | d_model={} | layers={} | d_ff={}",
        varmap.num_params(),
        varmap.num_params() as f64 / 1e6,
        cfg.d_model,
        cfg.n_layers,
        cfg.d_ff
    );
    println!(
        "Training    : {} steps | batch_size={} | AdamW + Cosine LR",
        steps, batch_size
    );
    println!("------------------------------------------------------------");

    let opt = AdamW::new(
        varmap.params(),
        AdamWConfig {
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.01,
            decay_1d: false,
        },
    );
    let schedule = CosineSchedule::new(3e-3, 1e-4, (steps / 10).max(10), steps);
    let tcfg = TrainConfig {
        steps,
        batch_size,
        grad_accum_steps: 1,
        max_grad_norm: 1.0,
        log_every: (steps / 10).max(1),
        seed: 42,
        pad_id: tokenizer.pad_id(),
    };

    let mut trainer = Trainer::new(&varmap, opt, schedule, tcfg)
        .with_callback(ConsoleLogger {
            log_every: (steps / 10).max(1),
        })
        .with_callback(LivePreviewCallback {
            model: &model,
            tokenizer: &tokenizer,
            every: (steps / 4).max(1),
        });

    let summary = trainer.fit(&dataset, |batch| {
        model.loss(
            &batch.input_ids,
            &batch.target_ids,
            batch.batch_size,
            batch.seq_len,
            batch.ignore_index,
        )
    })?;

    println!("------------------------------------------------------------");
    println!(
        "Done in {:.2}s | loss {:.4} -> {:.4} (best {:.4}) | avg {:.0} tok/s",
        summary.elapsed_secs,
        summary.initial_loss,
        summary.final_loss,
        summary.best_loss,
        summary.avg_tokens_per_sec
    );
    if let Some(ps) = device.pool_stats() {
        let hit_rate = 100.0 * (ps.hits as f64) / ((ps.hits + ps.misses).max(1) as f64);
        println!(
            "VRAM Pool   : {:.1}% hit rate ({} hits, {} misses, {} slabs pooled, {:.2} MB)",
            hit_rate,
            ps.hits,
            ps.misses,
            ps.pooled_buffers,
            ps.pooled_bytes as f64 / (1024.0 * 1024.0)
        );
    }

    let ckpt_path = ckpt_dir.join("dumb-bot.ceml");
    let tok_path = ckpt_dir.join("tokenizer.json");
    let meta = CheckpointMeta {
        model_config: cfg,
        system_prompt: corpus::SYSTEM_PROMPT.to_string(),
        final_loss: summary.final_loss,
        steps: summary.steps,
    };
    varmap.save(&ckpt_path, &serde_json::to_value(&meta).unwrap())?;
    tokenizer.save(&tok_path)?;
    println!("Saved checkpoint -> {}", ckpt_path.display());
    println!("Saved tokenizer  -> {}", tok_path.display());

    run_eval_prompts(&model, &tokenizer)?;
    Ok(())
}

fn load_model(ckpt_dir: &PathBuf, device: &Device) -> Result<(VarMap, TransformerLM, BpeTokenizer, CheckpointMeta)> {
    let ckpt_path = ckpt_dir.join("dumb-bot.ceml");
    let tok_path = ckpt_dir.join("tokenizer.json");
    let tokenizer = BpeTokenizer::load(&tok_path)?;
    let meta_val = VarMap::read_metadata(&ckpt_path)?;
    let meta: CheckpointMeta = serde_json::from_value(meta_val)
        .map_err(|e| ce_tensor::TensorError::InvalidArg(format!("meta decode error: {e}")))?;
    let varmap = VarMap::new(device.clone());
    let model = TransformerLM::new(meta.model_config.clone(), varmap.builder())?;
    varmap.load(&ckpt_path)?;
    Ok((varmap, model, tokenizer, meta))
}

fn run_eval_prompts(model: &TransformerLM, tokenizer: &BpeTokenizer) -> Result<()> {
    println!("\n============================================================");
    println!("  Evaluation Transcript (KV-Cached Greedy Decoding)");
    println!("============================================================");
    let prompts = [
        "hi",
        "who are you?",
        "what is rust?",
        "what is 2 + 2?",
        "tell me a joke",
        "what is attention?",
        "what is kv cache?",
        "bye",
    ];
    let t0 = Instant::now();
    let mut total_gen_toks = 0usize;

    for prompt in prompts {
        let mut session = ChatSession::new(
            model,
            tokenizer,
            Some(corpus::SYSTEM_PROMPT),
            GenerateConfig {
                max_new_tokens: 64,
                stop_tokens: Vec::new(),
                sampling: SamplingConfig::greedy(),
            },
        );
        let reply = session.reply(prompt)?;
        total_gen_toks += tokenizer.encode(&reply).len().max(1);
        println!("User  : {prompt}");
        println!("BitBot: {reply}\n");
    }

    // Multi-turn test
    println!("--- Multi-turn ChatSession Test ---");
    let mut multi = ChatSession::new(
        model,
        tokenizer,
        Some(corpus::SYSTEM_PROMPT),
        GenerateConfig {
            max_new_tokens: 64,
            stop_tokens: Vec::new(),
            sampling: SamplingConfig::greedy(),
        },
    );
    for turn in ["hello", "tell me a joke", "another joke", "thanks"] {
        let reply = multi.reply(turn)?;
        total_gen_toks += tokenizer.encode(&reply).len().max(1);
        println!("User  : {turn}");
        println!("BitBot: {reply}");
    }
    let dt = t0.elapsed().as_secs_f32().max(1e-6);
    println!(
        "\nInference throughput: {:.1} tok/s ({} tokens in {:.2}s)",
        total_gen_toks as f32 / dt,
        total_gen_toks,
        dt
    );
    Ok(())
}

fn cmd_eval(args: &[String]) -> Result<()> {
    let device = parse_device(args)?;
    let ckpt_dir = PathBuf::from(parse_str_arg(args, "--ckpt", "checkpoints"));
    println!("Loading checkpoint from {} on {}...", ckpt_dir.display(), device.name());
    let (_vm, model, tokenizer, meta) = load_model(&ckpt_dir, &device)?;
    println!("Loaded model (trained {} steps, final_loss={:.4})", meta.steps, meta.final_loss);
    run_eval_prompts(&model, &tokenizer)
}

fn cmd_chat(args: &[String]) -> Result<()> {
    let device = parse_device(args)?;
    let ckpt_dir = PathBuf::from(parse_str_arg(args, "--ckpt", "checkpoints"));
    let temp: f32 = parse_str_arg(args, "--temp", "0.3").parse().unwrap_or(0.3);

    println!("Loading BitBot from {} on {}...", ckpt_dir.display(), device.name());
    let (_vm, model, tokenizer, meta) = load_model(&ckpt_dir, &device)?;
    println!("BitBot ready! Type 'reset' to clear history, or 'quit' to exit.\n");

    let mut session = ChatSession::new(
        &model,
        &tokenizer,
        Some(&meta.system_prompt),
        GenerateConfig {
            max_new_tokens: 96,
            stop_tokens: Vec::new(),
            sampling: SamplingConfig {
                temperature: temp,
                top_k: 20,
                top_p: 0.9,
                repetition_penalty: 1.1,
                seed: 1337,
            },
        },
    );

    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        print!("You   > ");
        io::stdout().flush().ok();
        line.clear();
        if stdin.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "quit" || trimmed == "exit" {
            break;
        }
        if trimmed == "reset" {
            session.reset();
            println!("[history cleared]");
            continue;
        }
        print!("BitBot> ");
        io::stdout().flush().ok();
        let _ = session.reply_streaming(trimmed, |chunk| {
            print!("{chunk}");
            io::stdout().flush().ok();
        })?;
        println!();
    }
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<()> {
    let steps = parse_usize_arg(args, "--steps", 15);
    let batch = parse_usize_arg(args, "--batch", 16);
    let seq_len = parse_usize_arg(args, "--seq", 128);
    let d_model = parse_usize_arg(args, "--d-model", 256);
    let n_layers = parse_usize_arg(args, "--layers", 4);

    println!("============================================================");
    println!("  GPU vs CPU Transformer Training Benchmark");
    println!("  batch={batch}, seq_len={seq_len}, d_model={d_model}, layers={n_layers}, steps={steps}");
    println!("============================================================");

    let mut devices = vec![Device::cpu()];
    if let Ok(gpu) = Device::gpu() {
        devices.push(gpu);
    }

    let input_ids: Vec<u32> = (0..batch * seq_len).map(|i| (i % 500) as u32).collect();
    let target_ids: Vec<u32> = (1..=batch * seq_len).map(|i| (i % 500) as u32).collect();

    for dev in devices {
        let vm = VarMap::with_seed(dev.clone(), 42);
        let cfg = build_model_config(512, d_model, n_layers);
        let model = TransformerLM::new(cfg, vm.builder())?;
        let mut opt = AdamW::new(vm.params(), AdamWConfig::default());

        // Warmup 2 steps (compiles WGSL pipelines on GPU)
        for _ in 0..2 {
            opt.zero_grad();
            let loss = model.loss(&input_ids, &target_ids, batch, seq_len, u32::MAX)?;
            loss.backward()?;
            opt.step(1e-3)?;
            dev.sync();
        }

        let t0 = Instant::now();
        for _ in 0..steps {
            opt.zero_grad();
            let loss = model.loss(&input_ids, &target_ids, batch, seq_len, u32::MAX)?;
            loss.backward()?;
            opt.step(1e-3)?;
        }
        dev.sync();
        let dt = t0.elapsed().as_secs_f32();
        let toks = steps * batch * seq_len;
        println!(
            "  {:28} | {:6.2}s | {:8.0} tok/s | {:.1} ms/step",
            dev.name(),
            dt,
            toks as f32 / dt,
            (dt * 1000.0) / steps as f32
        );
    }
    Ok(())
}

fn cmd_kv_bench(args: &[String]) -> Result<()> {
    let device = parse_device(args)?;
    let d_model = parse_usize_arg(args, "--d-model", 256);
    let n_layers = parse_usize_arg(args, "--layers", 4);
    let n_heads = parse_usize_arg(args, "--heads", 8);
    let decode_steps = parse_usize_arg(args, "--decode", 64);
    let max_ctx = 2048usize;

    println!("==========================================================================================");
    println!("  KV-Cache & DeepSeek MLA Architecture Benchmark on {}", device.name());
    println!("  d_model={d_model}, layers={n_layers}, heads={n_heads}, decode_steps={decode_steps}");
    println!("==========================================================================================");

    let contexts = [128usize, 512, 1024, 2048];
    let head_dim = d_model / n_heads;

    // 1. MHA model (8:8)
    let vm_mha = VarMap::with_seed(device.clone(), 1);
    let mut cfg_mha = TransformerConfig::tiny_chat(512);
    cfg_mha.d_model = d_model;
    cfg_mha.n_layers = n_layers;
    cfg_mha.n_heads = n_heads;
    cfg_mha.n_kv_heads = n_heads;
    cfg_mha.d_ff = d_model * 3;
    cfg_mha.max_seq_len = max_ctx + decode_steps + 16;
    let mha = TransformerLM::new(cfg_mha, vm_mha.builder())?;

    // 2. GQA model (8:2)
    let vm_gqa = VarMap::with_seed(device.clone(), 2);
    let mut cfg_gqa = TransformerConfig::tiny_chat(512);
    cfg_gqa.d_model = d_model;
    cfg_gqa.n_layers = n_layers;
    cfg_gqa.n_heads = n_heads;
    cfg_gqa.n_kv_heads = (n_heads / 4).max(1);
    cfg_gqa.d_ff = d_model * 3;
    cfg_gqa.max_seq_len = max_ctx + decode_steps + 16;
    let gqa = TransformerLM::new(cfg_gqa, vm_gqa.builder())?;

    // 3. DeepSeek-V2/V3 MLA model (compressed latent d_c = d_model * 3 / 16 = 48, d_rope = 16)
    let vm_mla = VarMap::with_seed(device.clone(), 3);
    let mut cfg_mla = MlaConfig::deepseek_mini(512);
    cfg_mla.d_model = d_model;
    cfg_mla.n_layers = n_layers;
    cfg_mla.n_heads = n_heads;
    cfg_mla.d_nope = (head_dim * 3 / 4).max(8);
    cfg_mla.d_rope = (head_dim / 2).max(8);
    cfg_mla.d_v = head_dim;
    cfg_mla.d_c = ((d_model * 3 / 16) / 4 * 4).max(16);
    cfg_mla.d_q_lora = Some((d_model * 3 / 8).max(32));
    cfg_mla.d_ff = d_model * 3;
    cfg_mla.max_seq_len = max_ctx + decode_steps + 16;
    let mla = DeepSeekMlaLM::new(cfg_mla.clone(), vm_mla.builder())?;

    for &ctx_len in &contexts {
        println!("\n--- Context Length: {} tokens (+ {} decode tokens) ---", ctx_len, decode_steps);
        println!(
            "  {:<32} | {:>10} | {:>9} | {:>10} | {:>10}",
            "Architecture / KV Cache", "KV VRAM", "Compress", "ms / tok", "tok / sec"
        );
        println!("  {:-<32}-+-{:-<10}-+-{:-<9}-+-{:-<10}-+-{:-<10}", "", "", "", "", "");

        let prompt: Vec<u32> = (0..ctx_len).map(|i| (i % 500) as u32).collect();
        let cap = ctx_len + decode_steps + 16;
        let mut baseline_bytes = 1usize;

        // Helper closure to bench a TransformerLM + SmartKvCache
        let bench_std = |label: &str, model: &TransformerLM, kind: KvCacheKind, baseline_b: &mut usize, set_base: bool| -> Result<()> {
            no_grad(|| {
                let mut cache = model.new_smart_cache(kind, 1, &device);
                // Prefill in chunks of 256 so memory stays crisp
                for chunk in prompt.chunks(256) {
                    let _ = model.forward_with_smart_cache(chunk, 1, chunk.len(), &mut cache)?;
                }
                // Warmup 3 decode tokens
                for w in 0..3 {
                    let _ = model.forward_with_smart_cache(&[(w % 500) as u32], 1, 1, &mut cache)?;
                }
                device.sync();

                let t0 = Instant::now();
                for s in 0..decode_steps {
                    let _ = model.forward_with_smart_cache(&[((s + 10) % 500) as u32], 1, 1, &mut cache)?;
                }
                device.sync();
                let dt = t0.elapsed().as_secs_f64();
                let ms_per_tok = (dt * 1000.0) / decode_steps as f64;
                let tok_per_sec = decode_steps as f64 / dt;
                let bytes = cache.active_vram_bytes();
                if set_base {
                    *baseline_b = bytes.max(1);
                }
                let ratio = (*baseline_b as f64) / (bytes.max(1) as f64);
                println!(
                    "  {:<32} | {:>7.1} KB | {:>7.1}x  | {:>7.2} ms | {:>8.1} t/s",
                    label,
                    bytes as f64 / 1024.0,
                    ratio,
                    ms_per_tok,
                    tok_per_sec
                );
                Ok(())
            })
        };

        bench_std("1. MHA (8:8) Concat [baseline]", &mha, KvCacheKind::Concat, &mut baseline_bytes, true)?;
        bench_std("2. GQA (8:2) Concat", &gqa, KvCacheKind::Concat, &mut baseline_bytes, false)?;
        bench_std(
            "3. GQA (8:2) Prealloc+Flash",
            &gqa,
            KvCacheKind::PreallocFlash { capacity: cap },
            &mut baseline_bytes,
            false,
        )?;
        bench_std(
            "4. GQA (8:2) SlidingSink(4+124)",
            &gqa,
            KvCacheKind::SlidingSink {
                sink_len: 4,
                window_size: 124,
            },
            &mut baseline_bytes,
            false,
        )?;
        bench_std(
            "5. GQA (8:2) INT8 Quant+Flash",
            &gqa,
            KvCacheKind::QuantizedInt8 { capacity: cap },
            &mut baseline_bytes,
            false,
        )?;
        bench_std(
            "6. GQA (8:2) PagedAttn(blk=16)",
            &gqa,
            KvCacheKind::Paged {
                block_size: 16,
                max_blocks: cap.div_ceil(16) + 2,
            },
            &mut baseline_bytes,
            false,
        )?;
        bench_std(
            "7. GQA (8:2) H2O+Sink INT8",
            &gqa,
            KvCacheKind::H2oInt8 {
                sink_len: 4,
                heavy_len: 60,
                recent_len: 64,
            },
            &mut baseline_bytes,
            false,
        )?;

        // DeepSeek MLA variants!
        for (label, mla_kind) in [
            ("8. DeepSeek MLA (FP32 Absorbed)", MlaCacheKind::Fp32 { capacity: cap }),
            ("9. DeepSeek MLA (INT8 Absorbed)", MlaCacheKind::Int8 { capacity: cap }),
        ] {
            no_grad(|| -> Result<()> {
                let mut cache = mla.new_mla_cache(mla_kind, 1, &device);
                for chunk in prompt.chunks(256) {
                    let _ = mla.forward_with_cache(chunk, 1, chunk.len(), Some(&mut cache))?;
                }
                for w in 0..3 {
                    let _ = mla.forward_with_cache(&[(w % 500) as u32], 1, 1, Some(&mut cache))?;
                }
                device.sync();

                let t0 = Instant::now();
                for s in 0..decode_steps {
                    let _ = mla.forward_with_cache(&[((s + 10) % 500) as u32], 1, 1, Some(&mut cache))?;
                }
                device.sync();
                let dt = t0.elapsed().as_secs_f64();
                let ms_per_tok = (dt * 1000.0) / decode_steps as f64;
                let tok_per_sec = decode_steps as f64 / dt;
                let bytes = cache.active_vram_bytes();
                let ratio = (baseline_bytes as f64) / (bytes.max(1) as f64);
                println!(
                    "  {:<32} | {:>7.1} KB | {:>7.1}x  | {:>7.2} ms | {:>8.1} t/s",
                    label,
                    bytes as f64 / 1024.0,
                    ratio,
                    ms_per_tok,
                    tok_per_sec
                );
                Ok(())
            })?;
        }
    }

    if let Some(ps) = device.pool_stats() {
        let hit_rate = 100.0 * (ps.hits as f64) / ((ps.hits + ps.misses).max(1) as f64);
        println!(
            "\nVRAM BufferPool: {:.1}% hit rate ({} hits, {} misses, {} slabs pooled, {:.2} MB)",
            hit_rate,
            ps.hits,
            ps.misses,
            ps.pooled_buffers,
            ps.pooled_bytes as f64 / (1024.0 * 1024.0)
        );
    }
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<()> {
    let device = parse_device(args)?;
    let ckpt_dir = PathBuf::from(parse_str_arg(args, "--ckpt", "checkpoints"));
    let addr = parse_str_arg(args, "--addr", "127.0.0.1:8787");
    let web_dir = PathBuf::from(parse_str_arg(args, "--web", "crates/ce-wasm/web"));
    let pkg_dir = PathBuf::from(parse_str_arg(args, "--pkg", "crates/ce-wasm/pkg"));

    let (varmap, model, tokenizer, meta) = load_model(&ckpt_dir, &device)?;
    let state = server::ServerState {
        device,
        varmap,
        model,
        tokenizer,
        system_prompt: meta.system_prompt,
        steps: meta.steps,
        final_loss: meta.final_loss,
        ckpt_dir,
        web_dir,
        pkg_dir,
    };
    server::run_server(&addr, state)
}

fn cmd_eval_suite(args: &[String]) -> Result<()> {
    let device = parse_device(args)?;
    let steps = parse_usize_arg(args, "--steps", 400);
    let batch_size = parse_usize_arg(args, "--batch", 16);
    let d_model = parse_usize_arg(args, "--d-model", 128);
    let n_layers = parse_usize_arg(args, "--layers", 4);
    let vocab_target = parse_usize_arg(args, "--vocab", 640);
    let eval_points = parse_usize_arg(args, "--eval-points", 4);
    let use_muon = args.iter().any(|a| a == "--muon");
    let out_dir = PathBuf::from(parse_str_arg(args, "--out", "checkpoints"));

    let data_arg = parse_str_arg(args, "--data", "");
    let data_paths: Vec<PathBuf> = if data_arg.is_empty() {
        Vec::new()
    } else {
        data_arg
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .collect()
    };

    let cfg = eval_suite::EvalSuiteConfig {
        data_paths,
        steps,
        batch_size,
        d_model,
        n_layers,
        vocab_target,
        eval_points,
        use_muon,
        out_dir: Some(out_dir.clone()),
        verbose: true,
    };

    let report = eval_suite::run_eval_suite(&device, &cfg)?;
    println!("Saved eval report -> {}/eval_report.json", out_dir.display());
    if !report.gates_passed {
        return Err(ce_tensor::TensorError::InvalidArg(
            "automated evaluation quality gates failed".into(),
        ));
    }
    Ok(())
}

fn cmd_pascal_bench(args: &[String]) -> Result<()> {
    let device = parse_device(args)?;
    let d_model = parse_usize_arg(args, "--d-model", 512);
    let n_layers = parse_usize_arg(args, "--layers", 8);
    let n_heads = parse_usize_arg(args, "--heads", 8);
    let decode_steps = parse_usize_arg(args, "--decode", 64);
    let ctx_len = parse_usize_arg(args, "--ctx", 1024);

    println!("==========================================================================================");
    println!("  NVIDIA GP106 (Pascal) Hardware-Matched Architecture & Optimizer Benchmark");
    println!("  Device: {} | d_model={d_model}, layers={n_layers}, heads={n_heads}, ctx={ctx_len}", device.name());
    println!("==========================================================================================");

    let cap = ctx_len + decode_steps + 32;
    let prompt: Vec<u32> = (0..ctx_len).map(|i| (i % 500) as u32).collect();

    // 1. Baseline FP32 TransformerLM (MHA 8:8)
    let vm_fp32_mha = VarMap::with_seed(device.clone(), 10);
    let mut cfg_mha = TransformerConfig::tiny_chat(512);
    cfg_mha.d_model = d_model;
    cfg_mha.n_layers = n_layers;
    cfg_mha.n_heads = n_heads;
    cfg_mha.n_kv_heads = n_heads;
    cfg_mha.d_ff = d_model * 3;
    cfg_mha.max_seq_len = cap;
    let mha = TransformerLM::new(cfg_mha, vm_fp32_mha.builder())?;
    let mha_weight_bytes = vm_fp32_mha.num_params() * 4;

    // 2. FP32 TransformerLM (GQA 8:2 + PreallocFlash)
    let vm_fp32_gqa = VarMap::with_seed(device.clone(), 11);
    let mut cfg_gqa = TransformerConfig::tiny_chat(512);
    cfg_gqa.d_model = d_model;
    cfg_gqa.n_layers = n_layers;
    cfg_gqa.n_heads = n_heads;
    cfg_gqa.n_kv_heads = (n_heads / 4).max(1);
    cfg_gqa.d_ff = d_model * 3;
    cfg_gqa.max_seq_len = cap;
    let gqa = TransformerLM::new(cfg_gqa, vm_fp32_gqa.builder())?;
    let gqa_weight_bytes = vm_fp32_gqa.num_params() * 4;

    // 3. Pascal GP106-Matched: YOCO + DeepSeek-MLA (INT8) + W4A32 Quantized Weights + Fused SwiGLU + Fused Add+RmsNorm!
    let vm_yoco = VarMap::with_seed(device.clone(), 12);
    let head_dim = d_model / n_heads;
    let cfg_yoco = MlaConfig {
        vocab_size: 512,
        d_model,
        n_layers,
        n_heads,
        d_nope: (head_dim * 3 / 4).max(16),
        d_rope: (head_dim / 2).max(16),
        d_v: head_dim,
        d_c: ((d_model * 3 / 16) / 32 * 32).max(64),
        d_q_lora: None,
        d_ff: d_model * 3,
        ffn_kind: ce_nn::FfnKind::SwiGLU,
        max_seq_len: cap,
        rope_theta: 10_000.0,
        norm_eps: 1e-5,
        tie_embeddings: false,
    };
    let yoco = PascalYocoMlaLM::new(cfg_yoco, 64, vm_yoco.builder())?;
    let (yoco_w4_bytes, yoco_fp32_bytes) = yoco.weight_vram_bytes();

    println!(
        "\n  {:<36} | {:>9} | {:>10} | {:>9} | {:>9} | {:>9}",
        "Architecture", "Weights", "KV @1024", "KV Comp.", "ms / tok", "tok / sec"
    );
    println!(
        "  {:-<36}-+-{:-<9}-+-{:-<10}-+-{:-<9}-+-{:-<9}-+-{:-<9}",
        "", "", "", "", "", ""
    );

    let mut base_kv = 1usize;

    // Bench MHA FP32 + Concat
    no_grad(|| -> Result<()> {
        let mut cache = mha.new_smart_cache(KvCacheKind::Concat, 1, &device);
        for chunk in prompt.chunks(256) {
            let _ = mha.forward_with_smart_cache(chunk, 1, chunk.len(), &mut cache)?;
        }
        for w in 0..3 {
            let _ = mha.forward_with_smart_cache(&[w], 1, 1, &mut cache)?;
        }
        device.sync();
        let t0 = Instant::now();
        for s in 0..decode_steps {
            let _ = mha.forward_with_smart_cache(&[((s + 5) % 500) as u32], 1, 1, &mut cache)?;
        }
        device.sync();
        let dt = t0.elapsed().as_secs_f64();
        base_kv = cache.active_vram_bytes().max(1);
        println!(
            "  {:<36} | {:>6.1} MB | {:>7.1} KB | {:>7.1}x  | {:>6.2} ms | {:>7.1} t/s",
            "1. FP32 MHA (8:8) + Concat",
            mha_weight_bytes as f64 / (1024.0 * 1024.0),
            base_kv as f64 / 1024.0,
            1.0,
            dt * 1000.0 / decode_steps as f64,
            decode_steps as f64 / dt
        );
        Ok(())
    })?;

    // Bench GQA FP32 + INT8 KV
    no_grad(|| -> Result<()> {
        let mut cache = gqa.new_smart_cache(KvCacheKind::QuantizedInt8 { capacity: cap }, 1, &device);
        for chunk in prompt.chunks(256) {
            let _ = gqa.forward_with_smart_cache(chunk, 1, chunk.len(), &mut cache)?;
        }
        for w in 0..3 {
            let _ = gqa.forward_with_smart_cache(&[w], 1, 1, &mut cache)?;
        }
        device.sync();
        let t0 = Instant::now();
        for s in 0..decode_steps {
            let _ = gqa.forward_with_smart_cache(&[((s + 5) % 500) as u32], 1, 1, &mut cache)?;
        }
        device.sync();
        let dt = t0.elapsed().as_secs_f64();
        let kv = cache.active_vram_bytes().max(1);
        println!(
            "  {:<36} | {:>6.1} MB | {:>7.1} KB | {:>7.1}x  | {:>6.2} ms | {:>7.1} t/s",
            "2. FP32 GQA (8:2) + INT8 FlashDecode",
            gqa_weight_bytes as f64 / (1024.0 * 1024.0),
            kv as f64 / 1024.0,
            base_kv as f64 / kv as f64,
            dt * 1000.0 / decode_steps as f64,
            decode_steps as f64 / dt
        );
        Ok(())
    })?;

    // Bench Pascal GP106 W4A32 + YOCO + DeepSeek MLA (FP32 & INT8!)
    for (label, mla_kind) in [
        ("3. Pascal W4A32 + YOCO + MLA (FP32)", MlaCacheKind::Fp32 { capacity: cap }),
        ("4. Pascal W4A32 + YOCO + MLA (INT8)", MlaCacheKind::Int8 { capacity: cap }),
    ] {
        no_grad(|| -> Result<()> {
            let mut cache = yoco.new_cache(mla_kind, &device);
            // Populate cache to ctx_len via fast decode loop (testing real decode path)
            for &tok in &prompt {
                let _ = yoco.decode_token(tok, &mut cache)?;
            }
            for w in 0..3 {
                let _ = yoco.decode_token(w, &mut cache)?;
            }
            device.sync();
            let t0 = Instant::now();
            for s in 0..decode_steps {
                let _ = yoco.decode_token(((s + 5) % 500) as u32, &mut cache)?;
            }
            device.sync();
            let dt = t0.elapsed().as_secs_f64();
            let kv = cache.active_vram_bytes().max(1);
            println!(
                "  {:<36} | {:>6.1} MB | {:>7.1} KB | {:>7.1}x  | {:>6.2} ms | {:>7.1} t/s",
                label,
                yoco_w4_bytes as f64 / (1024.0 * 1024.0),
                kv as f64 / 1024.0,
                base_kv as f64 / kv as f64,
                dt * 1000.0 / decode_steps as f64,
                decode_steps as f64 / dt
            );
            Ok(())
        })?;
    }
    println!(
        "\n  W4A32 Weight Compression: {:.2} MB -> {:.2} MB ({:.1}x smaller weights for 6 GB VRAM!)",
        yoco_fp32_bytes as f64 / (1024.0 * 1024.0),
        yoco_w4_bytes as f64 / (1024.0 * 1024.0),
        yoco_fp32_bytes as f64 / yoco_w4_bytes as f64
    );

    // ── Part 2: 2025-2026 Experimental Optimizer Shootout: AdamW vs Muon (Newton-Schulz) ──
    println!("\n==========================================================================================");
    println!("  Experimental Optimizer Shootout (100 steps on {}): AdamW vs Muon", device.name());
    println!("==========================================================================================");
    let convs = corpus::build_conversations();
    let tok_text = corpus::tokenizer_training_text(&convs);
    let tokenizer = BpeTokenizer::train(&tok_text, 512, DEFAULT_SPECIAL_TOKENS);
    let enc: Vec<_> = convs
        .iter()
        .map(|c| ChatTemplate::encode_sft(c, &tokenizer))
        .collect();
    let ds = ChatSftDataset::from_masked_sequences(enc, tokenizer.pad_id(), 160);
    let mut t_cfg = TransformerConfig::tiny_chat(tokenizer.vocab_size());
    t_cfg.d_model = 128;
    t_cfg.n_layers = 4;
    t_cfg.n_heads = 4;
    t_cfg.n_kv_heads = 2;
    t_cfg.d_ff = 384;

    // Run AdamW
    {
        let vm = VarMap::with_seed(device.clone(), 42);
        let model = TransformerLM::new(t_cfg.clone(), vm.builder())?;
        let opt = AdamW::new(vm.params(), AdamWConfig::default());
        let sched = CosineSchedule::new(3e-3, 1e-4, 10, 100);
        let mut trainer = Trainer::new(
            &vm,
            opt,
            sched,
            TrainConfig {
                steps: 100,
                batch_size: 16,
                pad_id: tokenizer.pad_id(),
                log_every: 0,
                ..Default::default()
            },
        );
        let sum = trainer.fit(&ds, |b| {
            model.loss(&b.input_ids, &b.target_ids, b.batch_size, b.seq_len, b.ignore_index)
        })?;
        println!(
            "  AdamW (baseline)            | loss {:.4} -> {:.4} (best {:.4}) | {:.2}s | {:.0} tok/s",
            sum.initial_loss, sum.final_loss, sum.best_loss, sum.elapsed_secs, sum.avg_tokens_per_sec
        );
    }

    // Run Muon (Newton-Schulz Orthogonalized Momentum)
    {
        let vm = VarMap::with_seed(device.clone(), 42);
        let model = TransformerLM::new(t_cfg, vm.builder())?;
        let opt = Muon::new(vm.named_params(), MuonConfig::default());
        let n_muon = opt.num_muon_tensors();
        let sched = CosineSchedule::new(3e-3, 1e-4, 10, 100);
        let mut trainer = Trainer::new(
            &vm,
            opt,
            sched,
            TrainConfig {
                steps: 100,
                batch_size: 16,
                pad_id: tokenizer.pad_id(),
                log_every: 0,
                ..Default::default()
            },
        );
        let sum = trainer.fit(&ds, |b| {
            model.loss(&b.input_ids, &b.target_ids, b.batch_size, b.seq_len, b.ignore_index)
        })?;
        println!(
            "  Muon (NS-5, {:2} 2D matrices) | loss {:.4} -> {:.4} (best {:.4}) | {:.2}s | {:.0} tok/s",
            n_muon, sum.initial_loss, sum.final_loss, sum.best_loss, sum.elapsed_secs, sum.avg_tokens_per_sec
        );
    }

    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("demo");
    let rest = if args.len() > 2 { &args[2..] } else { &[] };

    let res = match cmd {
        "train" | "demo" => cmd_train(rest),
        "eval-suite" => cmd_eval_suite(rest),
        "eval" => cmd_eval(rest),
        "chat" => cmd_chat(rest),
        "serve" => cmd_serve(rest),
        "bench" => cmd_bench(rest),
        "kv-bench" => cmd_kv_bench(rest),
        "pascal-bench" => cmd_pascal_bench(rest),
        _ => {
            eprintln!("Usage: ce-chatbot <train|eval-suite|eval|chat|serve|bench|kv-bench|pascal-bench|demo> [options]");
            eprintln!("  train        [--device gpu|cpu] [--steps 350] [--batch 16] [--d-model 128] [--layers 4] [--out checkpoints]");
            eprintln!("  eval-suite   [--device gpu|cpu] [--data file1,file2] [--steps 400] [--out checkpoints]");
            eprintln!("  eval         [--device gpu|cpu] [--ckpt checkpoints]");
            eprintln!("  chat         [--device gpu|cpu] [--ckpt checkpoints] [--temp 0.3]");
            eprintln!("  serve        [--device gpu|cpu] [--ckpt checkpoints] [--addr 127.0.0.1:8787]");
            eprintln!("  bench        [--steps 15] [--batch 16] [--seq 128] [--d-model 256] [--layers 4]");
            eprintln!("  kv-bench     [--device gpu|cpu] [--d-model 256] [--layers 4] [--heads 8] [--decode 64]");
            eprintln!("  pascal-bench [--device gpu|cpu] [--d-model 512] [--layers 8] [--heads 8] [--ctx 1024]");
            Ok(())
        }
    };

    if let Err(e) = res {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

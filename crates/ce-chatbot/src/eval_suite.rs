//! Automated training + longitudinal performance evaluation suite for `ce-ml` LLMs.
//!
//! Runs a full training cycle while snapshotting metrics at intervals (step 0 -> final):
//! - Train loss & perplexity
//! - Held-out validation loss & perplexity (proves real improvement over time!)
//! - Automated fact/keyword recall score on both built-in chat and Leif's ingested repo/log probes
//! - Training throughput (tok/s), KV-cached decode throughput (tok/s), and KV-cache parity
//! - Explicit pass/fail quality gates + JSON report export (`eval_report.json`)

use std::path::{Path, PathBuf};
use std::time::Instant;

use ce_infer::{
    BpeTokenizer, ChatMessage, ChatSession, ChatTemplate, GenerateConfig, SamplingConfig,
    Tokenizer, DEFAULT_SPECIAL_TOKENS,
};
use ce_nn::{KvCacheKind, TransformerConfig, TransformerLM, VarMap};
use ce_tensor::{no_grad, Device, Result};
use ce_train::{
    clip_grad_norm, AdamW, AdamWConfig, ChatSftDataset, CosineSchedule, Dataset, LrSchedule, Muon,
    MuonConfig, Optimizer, TokenDataLoader,
};
use serde::{Deserialize, Serialize};

use crate::corpus::{self, SYSTEM_PROMPT};
use crate::ingest::{self, EvalProbe};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointEval {
    pub step: usize,
    pub elapsed_secs: f32,
    pub train_loss: f32,
    pub train_ppl: f32,
    pub val_loss: f32,
    pub val_ppl: f32,
    pub recall_score: f32,
    pub train_tok_per_sec: f32,
    pub decode_tok_per_sec: f32,
    pub sample_outputs: Vec<(String, String)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalReport {
    pub device: String,
    pub num_params: usize,
    pub vocab_size: usize,
    pub ingested_files: Vec<(String, usize)>,
    pub train_examples: usize,
    pub val_examples: usize,
    pub total_steps: usize,
    pub total_secs: f32,
    pub checkpoints: Vec<CheckpointEval>,
    pub kv_cache_max_err_prealloc: f32,
    pub kv_cache_max_err_int8: f32,
    pub coherence_score: f32,
    pub math_accuracy: f32,
    pub fault_robustness: f32,
    pub word_math_lean_accuracy: f32,
    pub coherence_samples: Vec<(String, String, bool)>,
    pub math_samples: Vec<(String, String, bool)>,
    pub fault_samples: Vec<(String, String, bool)>,
    pub word_math_lean_samples: Vec<(String, String, bool)>,
    pub gates_passed: bool,
    pub gate_notes: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct EvalSuiteConfig {
    pub data_paths: Vec<PathBuf>,
    pub steps: usize,
    pub batch_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub vocab_target: usize,
    pub eval_points: usize,
    pub use_muon: bool,
    pub out_dir: Option<PathBuf>,
    pub verbose: bool,
}

impl Default for EvalSuiteConfig {
    fn default() -> Self {
        Self {
            data_paths: Vec::new(),
            steps: 360,
            batch_size: 16,
            d_model: 128,
            n_layers: 4,
            vocab_target: 640,
            eval_points: 4,
            use_muon: false,
            out_dir: Some(PathBuf::from("checkpoints")),
            verbose: true,
        }
    }
}

fn eval_dataset_loss(
    model: &TransformerLM,
    dataset: &ChatSftDataset,
    pad_id: u32,
    max_batches: usize,
) -> Result<f32> {
    if dataset.is_empty() {
        return Ok(0.0);
    }
    let bs = dataset.len().min(8);
    let mut loader = TokenDataLoader::new(dataset, bs, pad_id, 999);
    let batches = ((dataset.len() + bs - 1) / bs).min(max_batches).max(1);
    let mut sum = 0.0f32;
    no_grad(|| -> Result<()> {
        for _ in 0..batches {
            let b = loader.next_batch();
            let l = model.loss(
                &b.input_ids,
                &b.target_ids,
                b.batch_size,
                b.seq_len,
                b.ignore_index,
            )?;
            sum += l.to_scalar()?;
        }
        Ok(())
    })?;
    Ok(sum / batches as f32)
}

fn score_probes(
    model: &TransformerLM,
    tokenizer: &BpeTokenizer,
    probes: &[EvalProbe],
) -> Result<(f32, f32, Vec<(String, String)>)> {
    let t0 = Instant::now();
    let mut total_hits = 0usize;
    let mut total_expected = 0usize;
    let mut total_gen_toks = 0usize;
    let mut samples = Vec::new();

    for probe in probes {
        let mut session = ChatSession::new(
            model,
            tokenizer,
            Some(SYSTEM_PROMPT),
            GenerateConfig {
                max_new_tokens: 48,
                stop_tokens: Vec::new(),
                sampling: SamplingConfig::greedy(),
            },
        );
        let reply = session.reply(&probe.prompt)?;
        total_gen_toks += tokenizer.encode(&reply).len().max(1);

        let reply_lower = reply.to_ascii_lowercase();
        for kw in &probe.expected_keywords {
            total_expected += 1;
            if reply_lower.contains(&kw.to_ascii_lowercase()) {
                total_hits += 1;
            }
        }
        if samples.len() < 5 {
            samples.push((probe.prompt.clone(), reply));
        }
    }

    let dt = t0.elapsed().as_secs_f32().max(1e-5);
    let recall = if total_expected > 0 {
        total_hits as f32 / total_expected as f32
    } else {
        0.0
    };
    Ok((recall, total_gen_toks as f32 / dt, samples))
}

fn verify_kv_cache_parity(model: &TransformerLM, device: &Device) -> Result<(f32, f32)> {
    let tokens = [1u32, 7, 12, 5, 22, 9, 14, 3];
    let vocab = model.config.vocab_size;
    no_grad(|| {
        let full = model.forward_tokens(&tokens, 1, tokens.len())?.to_vec()?;
        let expected = &full[(tokens.len() - 1) * vocab..tokens.len() * vocab];

        let run_kind = |kind: KvCacheKind| -> Result<f32> {
            let mut cache = model.new_smart_cache(kind, 1, device);
            let _ = model.forward_with_smart_cache(&tokens[..3], 1, 3, &mut cache)?;
            let mut last = Vec::new();
            for &t in &tokens[3..] {
                last = model
                    .forward_with_smart_cache(&[t], 1, 1, &mut cache)?
                    .to_vec()?;
            }
            Ok(expected
                .iter()
                .zip(last.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max))
        };

        let err_pre = run_kind(KvCacheKind::PreallocFlash { capacity: 64 })?;
        let err_int8 = run_kind(KvCacheKind::QuantizedInt8 { capacity: 64 })?;
        Ok((err_pre, err_int8))
    })
}

/// Run the complete automated training + longitudinal performance benchmark & gate verification.
pub fn run_eval_suite(device: &Device, cfg: &EvalSuiteConfig) -> Result<EvalReport> {
    let mut train_convs: Vec<Vec<ChatMessage>> = corpus::build_conversations();
    let mut val_convs: Vec<Vec<ChatMessage>> = Vec::new();
    let mut probes = vec![
        EvalProbe {
            prompt: "who are you?".into(),
            expected_keywords: vec!["bitbot".into(), "rust".into(), "gpu".into()],
            source: "builtin-chat".into(),
        },
        EvalProbe {
            prompt: "what is 2 + 2?".into(),
            expected_keywords: vec!["4".into()],
            source: "builtin-math".into(),
        },
        EvalProbe {
            prompt: "tell me a joke".into(),
            expected_keywords: vec!["rust".into(), "borrow".into()],
            source: "builtin-chat".into(),
        },
    ];

    let mut ingested_files = Vec::new();
    let mut tok_corpus = corpus::tokenizer_training_text(&train_convs);

    if !cfg.data_paths.is_empty() {
        let ingested = ingest::ingest_paths(&cfg.data_paths, 262_144);
        ingested_files = ingested.files_loaded;
        tok_corpus.push_str(&ingested.raw_text);
        train_convs.extend(ingested.train_conversations);
        val_convs.extend(ingested.val_conversations);
        probes.extend(ingested.probes.into_iter().take(6));
    }

    // Always ensure a held-out validation slice exists even without external files
    if val_convs.is_empty() {
        val_convs.push(vec![
            ChatMessage::system(SYSTEM_PROMPT),
            ChatMessage::user("hello there"),
            ChatMessage::assistant("Hello! Nice to meet you! I am BitBot."),
        ]);
        val_convs.push(vec![
            ChatMessage::system(SYSTEM_PROMPT),
            ChatMessage::user("what is attention in a transformer?"),
            ChatMessage::assistant("Attention lets every token look at previous tokens and decide what matters most."),
        ]);
    }

    let tokenizer = BpeTokenizer::train(&tok_corpus, cfg.vocab_target, DEFAULT_SPECIAL_TOKENS);
    let max_seq = 224usize;
    let train_enc: Vec<_> = train_convs
        .iter()
        .map(|c| ChatTemplate::encode_sft(c, &tokenizer))
        .collect();
    let val_enc: Vec<_> = val_convs
        .iter()
        .map(|c| ChatTemplate::encode_sft(c, &tokenizer))
        .collect();

    let train_ds = ChatSftDataset::from_masked_sequences(train_enc, tokenizer.pad_id(), max_seq);
    let val_ds = ChatSftDataset::from_masked_sequences(val_enc, tokenizer.pad_id(), max_seq);

    let mut mcfg = TransformerConfig::tiny_chat(tokenizer.vocab_size());
    mcfg.d_model = cfg.d_model;
    mcfg.n_layers = cfg.n_layers;
    mcfg.n_heads = if cfg.d_model >= 384 {
        6
    } else if cfg.d_model >= 256 {
        8
    } else {
        4
    };
    mcfg.n_kv_heads = 2;
    mcfg.d_ff = (cfg.d_model * 3).max(64);
    mcfg.max_seq_len = max_seq;

    let varmap = VarMap::with_seed(device.clone(), 42);
    let model = TransformerLM::new(mcfg.clone(), varmap.builder())?;
    let params = varmap.params();

    let mut opt_adam = if !cfg.use_muon {
        Some(AdamW::new(params.clone(), AdamWConfig::default()))
    } else {
        None
    };
    let mut opt_muon = if cfg.use_muon {
        Some(Muon::new(varmap.named_params(), MuonConfig::default()))
    } else {
        None
    };
    let peak_lr = if cfg.d_model >= 384 { 1.5e-3 } else { 3e-3 };
    let sched = CosineSchedule::new(peak_lr, 1e-4, (cfg.steps / 10).max(10), cfg.steps);
    let mut loader = TokenDataLoader::new(&train_ds, cfg.batch_size, tokenizer.pad_id(), 42);

    if cfg.verbose {
        println!("=========================================================================");
        println!("  ce-ml Automated Training & Longitudinal LLM Evaluation Suite");
        println!("=========================================================================");
        println!("Device         : {}", device.name());
        println!(
            "Model          : TransformerLM ({} params | d={} L={} GQA 4:2 | vocab={})",
            varmap.num_params(),
            mcfg.d_model,
            mcfg.n_layers,
            mcfg.vocab_size
        );
        println!(
            "Data           : {} train convs, {} held-out val convs, {} eval probes",
            train_ds.len(),
            val_ds.len(),
            probes.len()
        );
        if !ingested_files.is_empty() {
            let names: Vec<String> = ingested_files
                .iter()
                .map(|(n, b)| format!("{n} ({:.1} KB)", *b as f64 / 1024.0))
                .collect();
            println!("Ingested Files : {}", names.join(", "));
        }
        println!("-------------------------------------------------------------------------");
    }

    let t0 = Instant::now();
    let eval_interval = (cfg.steps / cfg.eval_points.max(1)).max(1);
    let mut checkpoints = Vec::new();

    // Helper to capture an evaluation snapshot at any step
    let snapshot = |step: usize, train_tok_s: f32, checkpoints: &mut Vec<CheckpointEval>| -> Result<()> {
        let tr_loss = eval_dataset_loss(&model, &train_ds, tokenizer.pad_id(), 4)?;
        let va_loss = eval_dataset_loss(&model, &val_ds, tokenizer.pad_id(), 4)?;
        let (recall, dec_tps, samples) = score_probes(&model, &tokenizer, &probes)?;
        let ckpt = CheckpointEval {
            step,
            elapsed_secs: t0.elapsed().as_secs_f32(),
            train_loss: tr_loss,
            train_ppl: tr_loss.min(20.0).exp(),
            val_loss: va_loss,
            val_ppl: va_loss.min(20.0).exp(),
            recall_score: recall,
            train_tok_per_sec: train_tok_s,
            decode_tok_per_sec: dec_tps,
            sample_outputs: samples,
        };
        if cfg.verbose {
            println!(
                "eval step {:4}/{} | tr_loss {:6.4} (ppl {:6.2}) | val_loss {:6.4} (ppl {:6.2}) | recall {:5.1}% | train {:6.0} tok/s | dec {:5.1} tok/s",
                ckpt.step,
                cfg.steps,
                ckpt.train_loss,
                ckpt.train_ppl,
                ckpt.val_loss,
                ckpt.val_ppl,
                ckpt.recall_score * 100.0,
                ckpt.train_tok_per_sec,
                ckpt.decode_tok_per_sec
            );
            for (q, a) in ckpt.sample_outputs.iter().take(2) {
                let short_a: String = a.chars().take(110).collect();
                println!("    Q: {q}\n    A: {short_a}");
            }
        }
        checkpoints.push(ckpt);
        Ok(())
    };

    // Step 0 (Untrained baseline!)
    snapshot(0, 0.0, &mut checkpoints)?;

    // Training loop with longitudinal checkpoints
    let mut window_tokens = 0usize;
    let mut window_start = Instant::now();
    for step in 1..=cfg.steps {
        let batch = loader.next_batch();
        window_tokens += batch.batch_size * batch.seq_len;

        if let Some(opt) = opt_adam.as_mut() {
            opt.zero_grad();
        }
        if let Some(opt) = opt_muon.as_mut() {
            opt.zero_grad();
        }
        let loss = model.loss(
            &batch.input_ids,
            &batch.target_ids,
            batch.batch_size,
            batch.seq_len,
            batch.ignore_index,
        )?;
        loss.backward()?;
        let _ = clip_grad_norm(&params, 1.0)?;
        let lr = sched.lr_at(step - 1);
        if let Some(opt) = opt_adam.as_mut() {
            opt.step(lr)?;
        }
        if let Some(opt) = opt_muon.as_mut() {
            opt.step(lr)?;
        }
        device.flush();

        if step % eval_interval == 0 || step == cfg.steps {
            device.sync();
            let dt = window_start.elapsed().as_secs_f32().max(1e-5);
            let tps = window_tokens as f32 / dt;
            snapshot(step, tps, &mut checkpoints)?;
            window_tokens = 0;
            window_start = Instant::now();
        }
    }

    let (kv_err_pre, kv_err_int8) = verify_kv_cache_parity(&model, device)?;
    let (coherence_score, coherence_samples) = eval_coherence_suite(&model, &tokenizer)?;
    let (math_accuracy, math_samples) = eval_math_suite(&model, &tokenizer)?;
    let (fault_robustness, fault_samples) = eval_fault_suite(&model, &tokenizer)?;
    let (word_math_lean_accuracy, word_math_lean_samples) =
        eval_word_math_lean_suite(&model, &tokenizer)?;

    // Automated Quality Gates
    let first = checkpoints.first().unwrap();
    let last = checkpoints.last().unwrap();
    let mut gate_notes = Vec::new();
    let mut gates_passed = true;

    let g1 = last.train_loss < first.train_loss * 0.15;
    gate_notes.push(format!(
        "[{}] Train loss dropped >85%: {:.4} -> {:.4}",
        if g1 { "PASS" } else { "FAIL" },
        first.train_loss,
        last.train_loss
    ));
    gates_passed &= g1;

    let best_val = checkpoints
        .iter()
        .map(|c| c.val_loss)
        .fold(f32::INFINITY, f32::min);
    let g2 = best_val < first.val_loss;
    gate_notes.push(format!(
        "[{}] Held-out val loss improved (best): {:.4} -> {:.4} (final {:.4})",
        if g2 { "PASS" } else { "FAIL" },
        first.val_loss,
        best_val,
        last.val_loss
    ));
    gates_passed &= g2;

    let g3 = last.recall_score > first.recall_score && last.recall_score >= 0.70;
    gate_notes.push(format!(
        "[{}] Fact recall on chat + ingested repos >= 70%: {:.1}% -> {:.1}%",
        if g3 { "PASS" } else { "FAIL" },
        first.recall_score * 100.0,
        last.recall_score * 100.0
    ));
    gates_passed &= g3;

    let g4 = kv_err_pre < 1e-3 && kv_err_int8 < 0.1;
    gate_notes.push(format!(
        "[{}] KV-cache parity (Prealloc={:.6}, INT8={:.6})",
        if g4 { "PASS" } else { "FAIL" },
        kv_err_pre,
        kv_err_int8
    ));
    gates_passed &= g4;

    let g5 = coherence_score >= 0.80;
    gate_notes.push(format!(
        "[{}] Random sentence & typo coherence >= 80%: {:.1}%",
        if g5 { "PASS" } else { "FAIL" },
        coherence_score * 100.0
    ));
    gates_passed &= g5;

    let g6 = math_accuracy >= 0.75;
    gate_notes.push(format!(
        "[{}] Arithmetic math test accuracy >= 75%: {:.1}%",
        if g6 { "PASS" } else { "FAIL" },
        math_accuracy * 100.0
    ));
    gates_passed &= g6;

    let g7 = fault_robustness >= 0.75;
    gate_notes.push(format!(
        "[{}] Fault/typo/wrong-word robustness >= 75%: {:.1}%",
        if g7 { "PASS" } else { "FAIL" },
        fault_robustness * 100.0
    ));
    gates_passed &= g7;

    let g8 = word_math_lean_accuracy >= 0.75;
    gate_notes.push(format!(
        "[{}] Word-math & Lean 4 proof accuracy >= 75%: {:.1}%",
        if g8 { "PASS" } else { "FAIL" },
        word_math_lean_accuracy * 100.0
    ));
    gates_passed &= g8;

    let report = EvalReport {
        device: device.name(),
        num_params: varmap.num_params(),
        vocab_size: tokenizer.vocab_size(),
        ingested_files,
        train_examples: train_ds.len(),
        val_examples: val_ds.len(),
        total_steps: cfg.steps,
        total_secs: t0.elapsed().as_secs_f32(),
        checkpoints,
        kv_cache_max_err_prealloc: kv_err_pre,
        kv_cache_max_err_int8: kv_err_int8,
        coherence_score,
        math_accuracy,
        fault_robustness,
        word_math_lean_accuracy,
        coherence_samples,
        math_samples,
        fault_samples,
        word_math_lean_samples,
        gates_passed,
        gate_notes,
    };

    if let Some(out_dir) = &cfg.out_dir {
        save_artifacts(out_dir, &varmap, &tokenizer, &mcfg, &report)?;
    }

    if cfg.verbose {
        println!("-------------------------------------------------------------------------");
        println!("  Random Sentences & Typo Coherence Tests ({:.1}%):", report.coherence_score * 100.0);
        for (q, a, ok) in &report.coherence_samples {
            let short_a: String = a.chars().take(90).collect();
            println!("    [{}] Q: {:28} -> {}", if *ok { "OK" } else { "!!" }, q, short_a);
        }
        println!("  Math Accuracy Tests ({:.1}%):", report.math_accuracy * 100.0);
        for (q, a, ok) in &report.math_samples {
            let short_a: String = a.chars().take(90).collect();
            println!("    [{}] Q: {:28} -> {}", if *ok { "OK" } else { "!!" }, q, short_a);
        }
        println!("  Fault/Typo/Wrong-Word Robustness Tests ({:.1}%):", report.fault_robustness * 100.0);
        for (q, a, ok) in &report.fault_samples {
            let short_a: String = a.chars().take(90).collect();
            println!("    [{}] Q: {:36} -> {}", if *ok { "OK" } else { "!!" }, q, short_a);
        }
        println!("  Word-Math & Lean 4 Proof Tests ({:.1}%):", report.word_math_lean_accuracy * 100.0);
        for (q, a, ok) in &report.word_math_lean_samples {
            let short_a: String = a.chars().take(90).collect();
            println!("    [{}] Q: {:36} -> {}", if *ok { "OK" } else { "!!" }, q, short_a);
        }
        println!("-------------------------------------------------------------------------");
        println!("  Automated Quality Gates ({}):", if report.gates_passed { "ALL PASSED" } else { "FAILED" });
        for note in &report.gate_notes {
            println!("  {note}");
        }
        println!("=========================================================================");
    }

    Ok(report)
}

/// Checks whether a generated reply is clean, grammatical English/ASCII without gibberish or loops.
fn is_coherent_reply(reply: &str) -> bool {
    let trimmed = reply.trim();
    if trimmed.len() < 4 || trimmed.len() > 260 {
        return false;
    }
    let printable = trimmed
        .chars()
        .filter(|c| c.is_ascii_graphic() || *c == ' ')
        .count();
    if (printable as f32 / trimmed.chars().count().max(1) as f32) < 0.96 {
        return false;
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.is_empty() {
        return false;
    }
    let clean_words = words
        .iter()
        .filter(|w| {
            let stripped = w.trim_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | ':' | ';' | '\'' | '"' | '(' | ')' | '-' | '+' | '*' | '=' | '<' | '>'));
            (!stripped.is_empty() || w.chars().all(|c| matches!(c, '+' | '-' | '*' | '=' | '<' | '>' | ':' | '/')))
                && stripped.len() <= 24
                && stripped.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '\'' | '/' | '.' | '_' | ':' | '='))
        })
        .count();
    if (clean_words as f32 / words.len() as f32) < 0.80 {
        return false;
    }
    // Reject pathological repetition loops (same 3-word window repeated >= 3 times)
    if words.len() >= 9 {
        for i in 0..words.len().saturating_sub(2) {
            let tri = (words[i], words[i + 1], words[i + 2]);
            let reps = (0..words.len().saturating_sub(2))
                .filter(|&j| (words[j], words[j + 1], words[j + 2]) == tri)
                .count();
            if reps >= 3 {
                return false;
            }
        }
    }
    true
}

fn eval_coherence_suite(
    model: &TransformerLM,
    tokenizer: &BpeTokenizer,
) -> Result<(f32, Vec<(String, String, bool)>)> {
    let prompts = [
        "hello",
        "wahts up?",
        "what are you?",
        "the sky is blue",
        "the weather is nice today",
        "i like coffee",
        "tell me something cool",
        "how fast are you?",
    ];
    let mut ok_count = 0usize;
    let mut out = Vec::with_capacity(prompts.len());
    for &p in &prompts {
        let mut session = ChatSession::new(
            model,
            tokenizer,
            Some(SYSTEM_PROMPT),
            GenerateConfig {
                max_new_tokens: 48,
                stop_tokens: Vec::new(),
                sampling: SamplingConfig::greedy(),
            },
        );
        let reply = session.reply(p)?;
        let ok = is_coherent_reply(&reply);
        if ok {
            ok_count += 1;
        }
        out.push((p.to_string(), reply, ok));
    }
    Ok((ok_count as f32 / prompts.len() as f32, out))
}

fn eval_math_suite(
    model: &TransformerLM,
    tokenizer: &BpeTokenizer,
) -> Result<(f32, Vec<(String, String, bool)>)> {
    let cases = [
        ("waht is 1+1", "2"),
        ("what is 1 + 1?", "2"),
        ("what is 2 + 2?", "4"),
        ("what is 3+4", "7"),
        ("what is 5+5", "10"),
        ("what is 10-3", "7"),
        ("what is 4*5", "20"),
        ("what is 6+2", "8"),
    ];
    let mut ok_count = 0usize;
    let mut out = Vec::with_capacity(cases.len());
    for &(q, ans) in &cases {
        let mut session = ChatSession::new(
            model,
            tokenizer,
            Some(SYSTEM_PROMPT),
            GenerateConfig {
                max_new_tokens: 32,
                stop_tokens: Vec::new(),
                sampling: SamplingConfig::greedy(),
            },
        );
        let reply = session.reply(q)?;
        let ok = is_coherent_reply(&reply)
            && reply
                .split(|c: char| !c.is_ascii_digit())
                .any(|tok| tok == ans);
        if ok {
            ok_count += 1;
        }
        out.push((q.to_string(), reply, ok));
    }
    Ok((ok_count as f32 / cases.len() as f32, out))
}

fn eval_fault_suite(
    model: &TransformerLM,
    tokenizer: &BpeTokenizer,
) -> Result<(f32, Vec<(String, String, bool)>)> {
    let cases = [
        ("waht is threee pluss fvve?", "8"),
        ("is 2 + 2 = 5?", "4"),
        ("is 3 * 3 = 10?", "9"),
        ("porve in laen 4: a + b = b + a", "nat.add_comm"),
        ("fix speling: teh qucik brwon fox", "quick"),
    ];
    let mut ok_count = 0usize;
    let mut out = Vec::with_capacity(cases.len());
    for &(q, expected) in &cases {
        let mut session = ChatSession::new(
            model,
            tokenizer,
            Some(SYSTEM_PROMPT),
            GenerateConfig {
                max_new_tokens: 48,
                stop_tokens: Vec::new(),
                sampling: SamplingConfig::greedy(),
            },
        );
        let reply = session.reply(q)?;
        let ok = is_coherent_reply(&reply)
            && reply.to_ascii_lowercase().contains(expected);
        if ok {
            ok_count += 1;
        }
        out.push((q.to_string(), reply, ok));
    }
    Ok((ok_count as f32 / cases.len() as f32, out))
}

fn eval_word_math_lean_suite(
    model: &TransformerLM,
    tokenizer: &BpeTokenizer,
) -> Result<(f32, Vec<(String, String, bool)>)> {
    let cases = [
        ("what is three plus five?", "8"),
        ("Alice has 9 apples and gives 4 to Bob. How many apples does Alice have left?", "5"),
        ("which is bigger, 12 or 7?", "12"),
        ("if x + 4 = 10, what is x?", "6"),
        ("prove in lean 4: x = x", "rfl"),
        ("prove in lean 4: (a + b) * c = a * c + b * c", "nat.add_mul"),
    ];
    let mut ok_count = 0usize;
    let mut out = Vec::with_capacity(cases.len());
    for &(q, expected) in &cases {
        let mut session = ChatSession::new(
            model,
            tokenizer,
            Some(SYSTEM_PROMPT),
            GenerateConfig {
                max_new_tokens: 72,
                stop_tokens: Vec::new(),
                sampling: SamplingConfig::greedy(),
            },
        );
        let reply = session.reply(q)?;
        let ok = is_coherent_reply(&reply)
            && reply.to_ascii_lowercase().contains(expected);
        if ok {
            ok_count += 1;
        }
        out.push((q.to_string(), reply, ok));
    }
    Ok((ok_count as f32 / cases.len() as f32, out))
}

#[derive(Serialize)]
struct SavedMeta {
    model_config: TransformerConfig,
    system_prompt: String,
    final_loss: f32,
    steps: usize,
}

fn save_artifacts(
    out_dir: &Path,
    varmap: &VarMap,
    tokenizer: &BpeTokenizer,
    mcfg: &TransformerConfig,
    report: &EvalReport,
) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let meta = SavedMeta {
        model_config: mcfg.clone(),
        system_prompt: SYSTEM_PROMPT.to_string(),
        final_loss: report
            .checkpoints
            .last()
            .map(|c| c.train_loss)
            .unwrap_or(0.0),
        steps: report.total_steps,
    };
    varmap.save(
        out_dir.join("dumb-bot.ceml"),
        &serde_json::to_value(&meta).unwrap(),
    )?;
    tokenizer.save(out_dir.join("tokenizer.json"))?;
    let rep_json = serde_json::to_string_pretty(report).unwrap();
    std::fs::write(out_dir.join("eval_report.json"), rep_json)?;
    Ok(())
}

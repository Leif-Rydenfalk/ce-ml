//! Emergent `ce-scale` cluster sharding for Qwen 4 35B-A3B Sparse MoE + real zero-copy mmap
//! GGUF & Active-3B benchmark harness (`qwen4-plan`, `bench-gguf`, `bench-qwen4-a3b`).

use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ce_nn::{Qwen4KvCache, Qwen4MoeConfig, Qwen4MoeModel};
use ce_tensor::gguf::GgmlType;
use ce_tensor::{Device, Result, TensorError};
use ed25519_dalek::SigningKey;
use serde::Serialize;

use crate::{dequantize_int8, parse_str, parse_usize, quantize_int8, secure};

#[derive(Clone, Debug, Serialize)]
pub struct ShardAssignment {
    pub shard_idx: usize,
    pub endpoint: String,
    pub start_layer: usize,
    pub end_layer: usize,
    pub n_layers: usize,
    pub active_params_m: f64,
    pub int8_hop_bytes: usize,
}

/// Partition `cfg.n_layers` across `local` + all discovered `ce-scale` peers (ZERO hardcoded IPs!).
pub fn plan_emergent_shards(cfg: &Qwen4MoeConfig, discovered_peers: &[String]) -> Vec<ShardAssignment> {
    let mut nodes: Vec<String> = vec!["local".to_string()];
    for ep in discovered_peers {
        if !nodes.contains(ep) {
            nodes.push(ep.clone());
        }
    }
    let n_nodes = nodes.len().min(cfg.n_layers.max(1));
    let base = cfg.n_layers / n_nodes;
    let rem = cfg.n_layers % n_nodes;
    let active_total = cfg.active_params_per_token() as f64 / 1e6;
    let mut out = Vec::with_capacity(n_nodes);
    let mut cur = 0usize;
    for (idx, ep) in nodes.into_iter().take(n_nodes).enumerate() {
        let count = base + usize::from(idx < rem);
        let end = cur + count;
        out.push(ShardAssignment {
            shard_idx: idx,
            endpoint: ep,
            start_layer: cur,
            end_layer: end,
            n_layers: count,
            active_params_m: active_total * (count as f64 / cfg.n_layers.max(1) as f64),
            int8_hop_bytes: 16 + cfg.d_model, // 16-byte header + d_model INT8 activations (4x vs FP32)
        });
        cur = end;
    }
    out
}

/// Read Linux process RSS & Peak RSS (VmRSS / VmHWM) in MiB from `/proc/self/status`.
pub fn process_rss_mb() -> (f64, f64) {
    let Ok(s) = std::fs::read_to_string("/proc/self/status") else {
        return (0.0, 0.0);
    };
    let mut rss_kb = 0.0f64;
    let mut hwm_kb = 0.0f64;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss_kb = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(0.0);
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            hwm_kb = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(0.0);
        }
    }
    (rss_kb / 1024.0, hwm_kb / 1024.0)
}

pub fn cmd_qwen4_plan(args: &[String]) -> Result<()> {
    let port_raw = parse_usize(args, "--port", 0);
    let port = if port_raw > 0 { Some(port_raw as u16) } else { None };
    let cap = parse_str(args, "--cap", "compute.llm.shard");
    let mut cfg = Qwen4MoeConfig::qwen4_35b_a3b();
    let layers = parse_usize(args, "--layers", cfg.n_layers);
    cfg.n_layers = layers;

    let peers = secure::discover_peers(port, Some(&cap));
    let plan = plan_emergent_shards(&cfg, &peers);

    println!("========================================================================");
    println!("  ce-dist Emergent Qwen 4 35B-A3B Cluster Shard Plan (via ce-scale)");
    println!(
        "  Model   : {} | {:.2}B total / {:.2}B active/tok | L={} d={} E={} top_k={}",
        cfg.name,
        cfg.total_params() as f64 / 1e9,
        cfg.active_params_per_token() as f64 / 1e9,
        cfg.n_layers,
        cfg.d_model,
        cfg.n_routed_experts,
        cfg.top_k
    );
    println!("  Peers   : {} discovered via `ce-scale status` (+ local)", peers.len());
    for s in &plan {
        println!(
            "    shard {:2}: {:<22} | layers {:2}..{:2} ({:2}L) | ~{:6.1}M active | INT8 hop {} B",
            s.shard_idx, s.endpoint, s.start_layer, s.end_layer, s.n_layers, s.active_params_m, s.int8_hop_bytes
        );
    }
    println!(
        "JSON_QWEN4_PLAN: {}",
        serde_json::to_string(&plan).unwrap_or_default()
    );
    println!("========================================================================");
    Ok(())
}

pub fn cmd_bench_gguf(args: &[String]) -> Result<()> {
    let gguf_path = parse_str(args, "--gguf", "");
    if gguf_path.is_empty() {
        return Err(TensorError::InvalidArg(
            "usage: ce-dist bench-gguf --gguf PATH [--device cpu|gpu|hybrid] [--ngl N] [--prompt 8] [--gen 16] [--with-head]".into(),
        ));
    }
    let dev_mode = parse_str(args, "--device", "cpu");
    let ngl = parse_usize(args, "--ngl", if dev_mode == "cpu" { 0 } else { 99 });
    let prompt_len = parse_usize(args, "--prompt", 8).max(1);
    let gen_tokens = parse_usize(args, "--gen", 16).max(1);
    let with_head = args.iter().any(|a| a == "--with-head");

    let gpu_dev = match dev_mode.as_str() {
        "cpu" => None,
        _ => match Device::best() {
            d @ Device::Gpu(_) => Some(d),
            Device::Cpu => None,
        },
    };
    let eff_ngl = if gpu_dev.is_some() { ngl } else { 0 };

    let t_load = Instant::now();
    let model = Qwen4MoeModel::load_gguf_mmap(&gguf_path, gpu_dev.clone(), eff_ngl, with_head)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    let dev_name = gpu_dev
        .as_ref()
        .map(|d| d.name().to_string())
        .unwrap_or_else(|| "CPU (AVX2+FMA+Rayon mmap)".to_string());

    let mut kv = Qwen4KvCache::new(&model.cfg);
    let prompt_ids: Vec<usize> = (0..prompt_len).map(|i| 100 + i * 17).collect();

    // Prompt prefill (TTFT = time until first generated token completes)
    let t_prefill = Instant::now();
    let mut last_tok = prompt_ids[0];
    for (pos, &tid) in prompt_ids.iter().enumerate() {
        let is_last = pos + 1 == prompt_ids.len();
        let (_, next, _) = model.decode_step(tid, pos, &mut kv, is_last && with_head)?;
        if let Some(nt) = next {
            last_tok = nt;
        }
    }
    let ttft_ms = t_prefill.elapsed().as_secs_f64() * 1e3;
    let prefill_tps = (prompt_len as f64) / (ttft_ms / 1e3).max(1e-6);

    // Autoregressive decode loop
    let t_decode = Instant::now();
    let mut gen_ids = Vec::with_capacity(gen_tokens);
    for step in 0..gen_tokens {
        let pos = prompt_len + step;
        let (_, next, _) = model.decode_step(last_tok, pos, &mut kv, with_head)?;
        last_tok = next.unwrap_or((last_tok + 31) % model.cfg.vocab_size);
        gen_ids.push(last_tok);
    }
    let decode_s = t_decode.elapsed().as_secs_f64();
    let decode_tps = (gen_tokens as f64) / decode_s.max(1e-6);
    let (rss_mb, hwm_mb) = process_rss_mb();

    let report = serde_json::json!({
        "engine": "ce-ml (pure Rust zero-copy mmap GGUF)",
        "model": model.cfg.name,
        "gguf_path": gguf_path,
        "device": dev_name,
        "n_layers": model.cfg.n_layers,
        "n_gpu_layers": eff_ngl.min(model.cfg.n_layers),
        "d_model": model.cfg.d_model,
        "with_lm_head": with_head,
        "load_ms": load_ms,
        "prompt_tokens": prompt_len,
        "ttft_ms": ttft_ms,
        "prefill_tok_per_sec": prefill_tps,
        "gen_tokens": gen_tokens,
        "decode_elapsed_s": decode_s,
        "decode_tok_per_sec": decode_tps,
        "rss_mb": rss_mb,
        "peak_rss_mb": hwm_mb,
        "quant_bytes_mb": model.quantized_weight_bytes() as f64 / (1024.0 * 1024.0),
    });

    println!("========================================================================");
    println!("  ce-ml Zero-Copy mmap GGUF Benchmark ({})", model.cfg.name);
    println!("  Device  : {dev_name} | ngl={}/{} | with_head={with_head}", eff_ngl.min(model.cfg.n_layers), model.cfg.n_layers);
    println!("  Load    : {:.1} ms | Weights view: {:.1} MB", load_ms, model.quantized_weight_bytes() as f64 / (1024.0 * 1024.0));
    println!("  Prefill : {prompt_len} tok in {:.1} ms (TTFT={:.1} ms | {:.2} tok/s)", ttft_ms, ttft_ms, prefill_tps);
    println!("  Decode  : {gen_tokens} tok in {:.2} s ({:.2} tok/s)", decode_s, decode_tps);
    println!("  Memory  : RSS={:.1} MB | Peak RSS (VmHWM)={:.1} MB", rss_mb, hwm_mb);
    println!("JSON_GGUF_BENCH: {report}");
    println!("========================================================================");
    Ok(())
}

pub fn cmd_bench_qwen4_a3b(args: &[String]) -> Result<()> {
    let quant_str = parse_str(args, "--quant", "q4_k");
    let quant = match quant_str.as_str() {
        "q8_0" => GgmlType::Q8_0,
        _ => GgmlType::Q4K,
    };
    let dev_mode = parse_str(args, "--device", "cpu");
    let ngl = parse_usize(args, "--ngl", if dev_mode == "cpu" { 0 } else { 40 });
    let gen_tokens = parse_usize(args, "--tokens", 12).max(1);
    let bank = parse_usize(args, "--expert-bank", 8).max(8);

    let gpu_dev = match dev_mode.as_str() {
        "cpu" => None,
        _ => match Device::best() {
            d @ Device::Gpu(_) => Some(d),
            Device::Cpu => None,
        },
    };
    let eff_ngl = if gpu_dev.is_some() { ngl } else { 0 };
    let cfg = Qwen4MoeConfig::qwen4_35b_a3b();

    let t_build = Instant::now();
    let model = Arc::new(Qwen4MoeModel::synthetic_moe(
        cfg.clone(),
        quant,
        gpu_dev.clone(),
        eff_ngl,
        bank,
    )?);
    let build_ms = t_build.elapsed().as_secs_f64() * 1e3;

    // 1. Single-node active-3B decode benchmark (exact 40L, 256-way router, top-8 + 1 shared expert!)
    let mut kv = Qwen4KvCache::new(&cfg);
    let t_first = Instant::now();
    let (_, _, experts_first) = model.decode_step(42, 0, &mut kv, false)?;
    let ttft_ms = t_first.elapsed().as_secs_f64() * 1e3;

    let t_dec = Instant::now();
    let mut total_experts = 0usize;
    for step in 0..gen_tokens {
        let (_, _, exp_n) = model.decode_step(100 + step, step + 1, &mut kv, false)?;
        total_experts += exp_n;
    }
    let decode_s = t_dec.elapsed().as_secs_f64();
    let decode_tps = gen_tokens as f64 / decode_s.max(1e-6);

    // 2. Real 2-shard Authenticated Distributed INT8 Pipeline (Stage 0: 0..20 -> Ed25519+INT8 TCP -> Stage 1: 20..40)
    let split = cfg.n_layers / 2;
    let sk = SigningKey::from_bytes(&[0x7Au8; 32]);
    let auth = Arc::new(secure::Auth::new([*sk.verifying_key().as_bytes()]).map_err(TensorError::InvalidArg)?);
    let kv_stage1 = Arc::new(Mutex::new(Qwen4KvCache::new(&cfg)));
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let s1_addr = listener.local_addr()?.to_string();

    let m_bg = Arc::clone(&model);
    let auth_bg = Arc::clone(&auth);
    let kv1_bg = Arc::clone(&kv_stage1);
    let dist_tokens = gen_tokens.min(6);
    let d_model = cfg.d_model;
    let n_layers = cfg.n_layers;
    let srv_handle = std::thread::spawn(move || {
        for (pos, stream) in listener.incoming().flatten().take(dist_tokens).enumerate() {
            let m = Arc::clone(&m_bg);
            let kv1 = Arc::clone(&kv1_bg);
            secure::serve_conn(stream, &auth_bg, |req, _pk| {
                let frame = secure::parse_stage1_frame(&req.body, d_model)?;
                let act = dequantize_int8(frame.scale, frame.q)?;
                let mut kvg = kv1.lock().unwrap_or_else(|e| e.into_inner());
                let (h_out, exp_c) = m
                    .forward_layer_range(act, split, n_layers, pos, &mut kvg)
                    .map_err(|_| secure::HttpErr(500, "stage1 moe failed"))?;
                secure::ensure_finite(&h_out)?;
                let resp = serde_json::json!({
                    "ok": true,
                    "experts_run": exp_c,
                    "norm_l2": h_out.iter().map(|v| v * v).sum::<f32>().sqrt(),
                });
                let bytes = serde_json::to_vec(&resp).map_err(|_| secure::HttpErr(500, "json"))?;
                Ok(("application/json", bytes))
            });
        }
    });

    let mut kv_stage0 = Qwen4KvCache::new(&cfg);
    let t_dist = Instant::now();
    let mut wan_bytes_total = 0usize;
    for pos in 0..dist_tokens {
        let h0 = model.embed_token(200 + pos)?;
        let (h_mid, _) = model.forward_layer_range(h0, 0, split, pos, &mut kv_stage0)?;
        let (scale, q) = quantize_int8(&h_mid)?;
        let mut payload = Vec::with_capacity(16 + q.len());
        payload.extend_from_slice(&1u32.to_le_bytes());
        payload.extend_from_slice(&1u32.to_le_bytes());
        payload.extend_from_slice(&(d_model as u32).to_le_bytes());
        payload.extend_from_slice(&scale.to_le_bytes());
        payload.extend_from_slice(&q);
        wan_bytes_total += payload.len();

        let _ = secure::signed_call(
            &sk,
            &s1_addr,
            "POST",
            "/api/alice/stage1",
            Some(&payload),
            Duration::from_secs(5),
        )
        .map_err(TensorError::InvalidArg)?;
    }
    let _ = srv_handle.join();
    let dist_s = t_dist.elapsed().as_secs_f64();
    let dist_tps = dist_tokens as f64 / dist_s.max(1e-6);
    let (rss_mb, hwm_mb) = process_rss_mb();

    let report = serde_json::json!({
        "engine": "ce-ml Qwen4-35B-A3B Sparse MoE (active-3B)",
        "quant": quant_str,
        "device": gpu_dev.as_ref().map(|d| d.name().to_string()).unwrap_or_else(|| "CPU (AVX2+FMA+Rayon)".into()),
        "n_gpu_layers": eff_ngl.min(cfg.n_layers),
        "total_params_b": cfg.total_params() as f64 / 1e9,
        "active_params_b": cfg.active_params_per_token() as f64 / 1e9,
        "physical_expert_bank": bank,
        "build_ms": build_ms,
        "ttft_ms": ttft_ms,
        "decode_tokens": gen_tokens,
        "decode_tok_per_sec": decode_tps,
        "active_experts_per_tok": experts_first,
        "total_expert_calls": total_experts,
        "dist_int8_tokens": dist_tokens,
        "dist_int8_tok_per_sec": dist_tps,
        "dist_wan_bytes_per_tok": wan_bytes_total / dist_tokens.max(1),
        "dist_fp32_bytes_per_tok": d_model * 4,
        "rss_mb": rss_mb,
        "peak_rss_mb": hwm_mb,
    });

    println!("========================================================================");
    println!(
        "  ce-ml Qwen 4 35B-A3B Sparse MoE Benchmark ({quant_str} | {:.2}B total / {:.2}B active/tok)",
        cfg.total_params() as f64 / 1e9,
        cfg.active_params_per_token() as f64 / 1e9
    );
    println!(
        "  Local Active-3B : TTFT={:.1} ms | Decode={:.2} tok/s ({experts_first} routed experts/tok + 40 shared)",
        ttft_ms, decode_tps
    );
    println!(
        "  Dist INT8 2-Shard (Ed25519 signed TCP): {:.2} tok/s | {} B/tok INT8 vs {} B FP32 (4.0x WAN compression)",
        dist_tps,
        wan_bytes_total / dist_tokens.max(1),
        d_model * 4
    );
    println!("  Memory          : RSS={:.1} MB | Peak RSS (VmHWM)={:.1} MB", rss_mb, hwm_mb);
    println!("JSON_QWEN4_BENCH: {report}");
    println!("========================================================================");
    Ok(())
}

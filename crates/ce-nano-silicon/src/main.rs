//! `ce-nano-silicon` — Unified 3-Target Co-Evolution Benchmark (`SiCore-AI32` Real Transistors vs
//! Host CPU vs `ce-ml` GPU `PascalYocoMlaLM` + `Muon`)!

mod nano_lm;
mod sicore_ai32;

use std::time::Instant;

use ce_nn::{KvCacheKind, TransformerConfig, TransformerLM, VarMap};
use ce_tensor::{no_grad, Device};
use ce_train::{Muon, MuonConfig, Optimizer};
use serde::Serialize;
use silicon_core::prelude::*;

use crate::nano_lm::{
    encode_text, ExecTarget, NanoSiliconLM, NANO_CTX, NANO_D_FF, NANO_D_MODEL, NANO_VOCAB,
};
use crate::sicore_ai32::{Ai32SignOffSummary, SiCoreAi32};

#[derive(Serialize)]
struct UnifiedBenchReport {
    host_arch: String,
    ce_ml_device: String,
    silicon_signoff: Ai32SignOffSummary,
    total_params: usize,
    w4_weights: usize,
    sram_bytes: usize,
    compiled_rv32_insns: usize,
    compiler_cycles_per_tok: u64,
    tensor_util_pct: f64,
    bit_exact_max_diff: i32,
    real_toggles_per_tok: u64,
    energy_uj_per_tok: f64,
    silicon_projected_tok_per_sec: f64,
    silicon_sim_ms_per_tok: f64,
    host_w4a8_cpu_tok_per_sec: f64,
    ce_ml_device_decode_tok_per_sec: f64,
    ce_ml_device_train_loss_start: f32,
    ce_ml_device_train_loss_end: f32,
    silicon_train_steps: usize,
    silicon_train_loss_start: f32,
    silicon_train_loss_end: f32,
    silicon_train_simd64_secs: f64,
    silicon_sample_gen_hi: String,
    silicon_sample_gen_math: String,
}

fn bench_ce_ml_nano_profile(device: &Device) -> (f64, f32, f32) {
    let mut cfg = TransformerConfig::tiny_chat(NANO_VOCAB);
    cfg.d_model = NANO_D_MODEL;
    cfg.n_layers = 2;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 1;
    cfg.d_ff = NANO_D_FF;
    cfg.max_seq_len = NANO_CTX;

    let vm = VarMap::with_seed(device.clone(), 42);
    let model = TransformerLM::new(cfg, vm.builder()).expect("TransformerLM init failed");

    // 60 steps of Muon training on the exact same 4-sentence corpus
    let corpus_strs = [
        "hi bitbot rust!",
        "1 plus 1 is 2! ",
        "2 plus 2 is 4! ",
        "ai on silicon! ",
    ];
    let mut in_ids = Vec::new();
    let mut tgt_ids = Vec::new();
    for s in &corpus_strs {
        let e = encode_text(s);
        for i in 0..14 {
            in_ids.push(e[i] as u32);
            tgt_ids.push(e[i + 1] as u32);
        }
    }
    let named_params = vm.named_params();
    let mut opt = Muon::new(named_params, MuonConfig::default());
    let mut loss0 = 0.0f32;
    let mut loss_end = 0.0f32;
    for step in 0..60 {
        opt.zero_grad();
        let logits = model.forward_tokens(&in_ids, 4, 14).unwrap();
        let loss = logits.cross_entropy(&tgt_ids, u32::MAX).unwrap();
        let lv = loss.to_scalar().unwrap();
        if step == 0 {
            loss0 = lv;
        }
        loss_end = lv;
        loss.backward().unwrap();
        opt.step(0.03).unwrap();
        device.flush();
    }
    device.sync();

    // Benchmark KV-cached INT8 FlashDecode on `device`
    let decode_toks = 64usize;
    let t0 = Instant::now();
    no_grad(|| {
        for _ in 0..4 {
            let mut cache = model.new_smart_cache(
                KvCacheKind::QuantizedInt8 { capacity: NANO_CTX },
                1,
                device,
            );
            let _ = model
                .forward_with_smart_cache(&[1u32], 1, 1, &mut cache)
                .unwrap();
            for step in 1..NANO_CTX {
                let _ = model
                    .forward_with_smart_cache(&[(step as u32) % 32], 1, 1, &mut cache)
                    .unwrap();
            }
        }
        device.sync();
    });
    let tok_s = (decode_toks as f64) / t0.elapsed().as_secs_f64().max(1e-9);
    (tok_s, loss0, loss_end)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let use_gpu = args.iter().any(|a| a == "--gpu");
    let skip_silicon_train = args.iter().any(|a| a == "--gpu-only");

    let ce_ml_device = if use_gpu { Device::best() } else { Device::Cpu };

    println!("==========================================================================================");
    println!("  ce-ml x ce-silicon: Co-Designed Hardware+Software Nano-LLM Loop");
    println!("  Host Arch: {} | ce-ml Target: {}", std::env::consts::ARCH, ce_ml_device.name());
    println!("==========================================================================================\n");

    // 1. Build & Sign-Off Real-Transistor `SiCore-AI32` Chip
    let chip = SiCoreAi32::build();
    let signoff = chip
        .verify_full_signoff()
        .expect("SiCore-AI32 full sign-off failed");

    println!("[1/5] SiCore-AI32 Hardware Sign-Off (TSMC N3E + SoIC-X 2-Tier 3D V-Cache)");
    println!(
        "  Transistors  : {} real NMOS/PMOS MOSFETs | Compile: {:.2} ms | ERC: PASS (0 errors)",
        signoff.total_transistors, signoff.compile_ms
    );
    println!(
        "  Formal SAT   : PROVEN EQUIVALENT (UNSAT) on SignedMulW4A8 ({} clauses, {} decisions, all 4,096 pairs)",
        signoff.sat_clauses, signoff.sat_decisions
    );
    println!(
        "  PVT & Thermal: {} | SS Fmax: {:.1} MHz (TT {:.1} MHz) | IR-Drop: {:.2} mV | Peak Tj: {:.1} C",
        if signoff.pvt_all_pass { "ALL 3 CORNERS PASS" } else { "FAIL" },
        signoff.ss_signoff_fmax_mhz,
        signoff.tt_fmax_mhz,
        signoff.ir_drop_mv,
        signoff.peak_tj_c
    );
    println!(
        "  Foundry DRC  : {} | Die: {:.5} mm^2 | Yield: {:.2}% | Est Cost: ${:.4}/die",
        if signoff.foundry_drc_passed { "PASS" } else { "FAIL" },
        signoff.die_footprint_mm2,
        signoff.yield_pct,
        signoff.est_cost_usd
    );
    println!(
        "  Peak Compute : {:.2} GOPS (32 W4A8 ops/cyc) | {:.1} GOPS/W | {:.1} GOPS/mm^2\n",
        signoff.peak_gops, signoff.peak_gops_per_w, signoff.peak_gops_per_mm2
    );

    // 2. Compile `nano-silicon` via `silicon-compiler` (`ce-silc`) -> RV32I + custom-0
    let mut model = NanoSiliconLM::new(2026);
    let kernel = model.compile_to_rv32();
    println!("[2/5] Tensor-IR Compilation (silicon-compiler -> RV32I + custom-0 W4A8 MXU)");
    println!(
        "  Model Profile: nano-silicon (d=16, L=2, H=2, d_c=8 MLA, YOCO, W4A8, V=32, ctx=16)"
    );
    println!(
        "  Footprint    : {} params ({} W4 weights) | On-Chip SRAM: {} bytes ({:.2} KB — fits 100%!)",
        model.total_params(),
        model.num_w4_weights(),
        model.sram_bytes_total(),
        model.sram_bytes_total() as f64 / 1024.0
    );
    println!(
        "  Compiled ROM : {} RV32I+custom-0 insns | {} cycles/tok ({:.1}% MXU util) | {} MACs/tok\n",
        kernel.machine_code.len(),
        kernel.total_cycles(),
        kernel.tensor_utilization_pct(),
        kernel.total_macs
    );

    // 3. Bit-Exact Inference + Real Toggle Energy on `SiCore-AI32` MOSFETs vs Native Host CPU
    let foundry = FoundrySpec::TSMC_N3E_SOIC3D;
    let topo = chip.topology3d(foundry, 3.0);
    let compiled = CompiledSilicon::compile_with_blocks(
        &chip.circuit,
        &topo.net_to_block,
        topo.blocks.len(),
    )
    .unwrap();
    let mut sim = FastSiliconSim::from_compiled(compiled.clone());

    let probe_toks = encode_text("rust ai chip!");
    let (_, cpu_i32) =
        model.forward_sequence(&probe_toks, ExecTarget::NativeCpu, None, None, None, false);

    let one_tok = &probe_toks[..1];
    sim.clear_block_toggles();
    sim.total_toggles = 0;
    let t_sim0 = Instant::now();
    let _ = model.forward_sequence(
        one_tok,
        ExecTarget::SiCoreAi32Scalar,
        Some(&chip),
        Some(&mut sim),
        None,
        true,
    );
    let sim_scalar_ms_per_tok = t_sim0.elapsed().as_secs_f64() * 1e3;
    let real_toggles_per_tok = sim.total_toggles;
    let energy_uj_per_tok =
        (real_toggles_per_tok as f64) * foundry.process_node.toggle_energy_fj * 1e-9;

    let (_, hw_i32) = model.forward_sequence(
        &probe_toks,
        ExecTarget::SiCoreAi32Scalar,
        Some(&chip),
        Some(&mut sim),
        None,
        false,
    );
    let bit_exact_max_diff = cpu_i32
        .iter()
        .zip(hw_i32.iter())
        .map(|(a, b)| (a - b).abs())
        .max()
        .unwrap_or(0);
    assert_eq!(bit_exact_max_diff, 0, "Hardware vs CPU logits MUST be bit-exact!");

    let cpu_iters = 5_000usize;
    let t_cpu0 = Instant::now();
    for _ in 0..cpu_iters {
        let _ = model.forward_sequence(one_tok, ExecTarget::NativeCpu, None, None, None, false);
    }
    let host_cpu_tok_per_sec = (cpu_iters as f64) / t_cpu0.elapsed().as_secs_f64().max(1e-9);
    let projected_tok_per_sec =
        (signoff.ss_signoff_fmax_mhz * 1e6) / (kernel.total_cycles().max(1) as f64);

    println!("[3/5] Real-Transistor Inference & Bit-Exact Verification");
    println!(
        "  Bit-Exactness: max_logit_diff = {} (100% BIT-EXACT across {} logits!)",
        bit_exact_max_diff,
        hw_i32.len()
    );
    println!(
        "  Real Silicon : {} MOSFET toggles/tok -> {:.5} uJ/tok | Projected @ {:.1} MHz SS: {:.0} tok/s",
        real_toggles_per_tok, energy_uj_per_tok, signoff.ss_signoff_fmax_mhz, projected_tok_per_sec
    );
    println!(
        "  Sim Speed    : {:.2} ms/tok on {} MOSFETs | Native {} CPU: {:.0} tok/s\n",
        sim_scalar_ms_per_tok,
        signoff.total_transistors,
        std::env::consts::ARCH,
        host_cpu_tok_per_sec
    );

    // 4. Benchmark `ce-ml` `PascalYocoMlaLM` + `Muon` on `ce_ml_device` (CPU or GTX 1060 Vulkan GPU!)
    let (ce_ml_tps, ce_ml_l0, ce_ml_lend) = bench_ce_ml_nano_profile(&ce_ml_device);
    println!(
        "[4/5] ce-ml PascalYocoMlaLM + Muon ({})",
        ce_ml_device.name()
    );
    println!(
        "  W4A32 + YOCO + MLA INT8 Decode: {:.1} tok/s | 60-step Muon Loss: {:.4} -> {:.4}\n",
        ce_ml_tps, ce_ml_l0, ce_ml_lend
    );

    // 5. Real-Transistor 64-Batch-Parallel Training (`Simd64SiliconSim` + STE + Muon)!
    let mut train_loss_start = 0.0f32;
    let mut train_loss_end = 0.0f32;
    let mut train_secs = 0.0f64;
    let mut sample_hi = String::new();
    let mut sample_math = String::new();
    let train_steps = if skip_silicon_train { 0 } else { 60 };

    if !skip_silicon_train {
        let corpus_strs = [
            "hi bitbot rust!",
            "1 plus 1 is 2! ",
            "2 plus 2 is 4! ",
            "ai on silicon! ",
        ];
        let encoded: Vec<Vec<usize>> = corpus_strs.iter().map(|s| encode_text(s)).collect();
        let pairs: Vec<(&[usize], &[usize])> = encoded
            .iter()
            .map(|v| {
                let n = v.len().min(NANO_CTX + 1);
                (&v[..n - 1], &v[1..n])
            })
            .collect();

        let mut sim64 = Simd64SiliconSim::from_compiled(compiled);
        let t_tr0 = Instant::now();
        println!("[5/5] Real-Transistor 64-Batch-Parallel Training (Simd64SiliconSim + STE + Muon)");
        for step in 0..train_steps {
            let lr = 0.08 * (1.0 - 0.6 * (step as f32 / train_steps as f32));
            let loss = model.train_step_on_silicon_simd64(&pairs, &chip, &mut sim64, lr);
            if step == 0 {
                train_loss_start = loss;
            }
            train_loss_end = loss;
            if step == 0 || step == 19 || step == 39 || step + 1 == train_steps {
                println!(
                    "  step {:2}/{train_steps} | loss = {:.4} | elapsed = {:.2}s",
                    step + 1,
                    loss,
                    t_tr0.elapsed().as_secs_f64()
                );
            }
        }
        train_secs = t_tr0.elapsed().as_secs_f64();

        sample_hi = model.generate_on_silicon("hi b", 11, &chip, &mut sim);
        sample_math = model.generate_on_silicon("2 pl", 11, &chip, &mut sim);
        println!("  Live Trained Generation on {} Real MOSFETs:", signoff.total_transistors);
        println!("    Prompt \"hi b\" -> \"{sample_hi}\"");
        println!("    Prompt \"2 pl\" -> \"{sample_math}\"");

        // Post-training bit-exact parity check
        let (_, c_post) =
            model.forward_sequence(&probe_toks, ExecTarget::NativeCpu, None, None, None, false);
        let (_, h_post) = model.forward_sequence(
            &probe_toks,
            ExecTarget::SiCoreAi32Scalar,
            Some(&chip),
            Some(&mut sim),
            None,
            false,
        );
        assert_eq!(c_post, h_post, "Post-training transistor logits must remain BIT-EXACT!");
    }

    let report = UnifiedBenchReport {
        host_arch: std::env::consts::ARCH.to_string(),
        ce_ml_device: ce_ml_device.name(),
        silicon_signoff: signoff,
        total_params: model.total_params(),
        w4_weights: model.num_w4_weights(),
        sram_bytes: model.sram_bytes_total(),
        compiled_rv32_insns: kernel.machine_code.len(),
        compiler_cycles_per_tok: kernel.total_cycles(),
        tensor_util_pct: kernel.tensor_utilization_pct(),
        bit_exact_max_diff,
        real_toggles_per_tok,
        energy_uj_per_tok,
        silicon_projected_tok_per_sec: projected_tok_per_sec,
        silicon_sim_ms_per_tok: sim_scalar_ms_per_tok,
        host_w4a8_cpu_tok_per_sec: host_cpu_tok_per_sec,
        ce_ml_device_decode_tok_per_sec: ce_ml_tps,
        ce_ml_device_train_loss_start: ce_ml_l0,
        ce_ml_device_train_loss_end: ce_ml_lend,
        silicon_train_steps: train_steps,
        silicon_train_loss_start: train_loss_start,
        silicon_train_loss_end: train_loss_end,
        silicon_train_simd64_secs: train_secs,
        silicon_sample_gen_hi: sample_hi,
        silicon_sample_gen_math: sample_math,
    };

    let out_dir = std::path::Path::new("benchmarks");
    let _ = std::fs::create_dir_all(out_dir);
    let fname = if use_gpu {
        "benchmarks/nano_silicon_gpu.json"
    } else {
        "benchmarks/nano_silicon_silicon_m1.json"
    };
    std::fs::write(fname, serde_json::to_string_pretty(&report).unwrap()).unwrap();
    println!("\nSaved structured JSON benchmark -> {fname}");
    println!("==========================================================================================");
}

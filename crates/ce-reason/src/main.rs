//! End-to-end GPU experiment & controlled ablation suite for:
//! 1. Standalone **TRM (Tiny Recursive Model)** on procedural mini-ARC 2D visual reasoning puzzles
//!    (showing exact pixel & full-grid accuracy climbing across recursive steps 1 -> 2 -> 3!)
//! 2. Controlled 3-way Ablation on **strictly held-out unseen multimodal visual+reasoning puzzles**:
//!    - (A) Solo Multimodal LLM (no reasoning brain)
//!    - (B) Solo TRM (tiny 2-layer recursive visual reasoner)
//!    - (C) **3-System Cooperative Shared-Latent Brain** (Multimodal LLM + TRM + Specialist LLM
//!          communicating strictly in raw continuous latent space via Rosetta `LatentBridge`!)

use std::time::Instant;

use ce_nn::VarMap;
use ce_reason::{
    encode_batch, generate_puzzles, CooperativeLatentBrain, SoloMultimodalLLM, TinyRecursiveModel,
    TrmConfig, VisualPuzzle, GRID_CELLS, NUM_COLORS,
};
use ce_tensor::{no_grad, Device, Result, Rng};
use ce_train::{clip_grad_norm, AdamW, AdamWConfig, CosineSchedule, LrSchedule, Optimizer};

fn argmax_chunk(slice: &[f32]) -> u32 {
    slice
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn eval_grid_accuracy(logits: &[f32], tgt_cells: &[u32], batch: usize) -> (f32, f32) {
    let mut pix_ok = 0usize;
    let mut grid_ok = 0usize;
    for b in 0..batch {
        let mut all_match = true;
        for c in 0..GRID_CELLS {
            let idx = b * GRID_CELLS + c;
            let pred = argmax_chunk(&logits[idx * NUM_COLORS..(idx + 1) * NUM_COLORS]);
            if pred == tgt_cells[idx] {
                pix_ok += 1;
            } else {
                all_match = false;
            }
        }
        if all_match {
            grid_ok += 1;
        }
    }
    (
        100.0 * pix_ok as f32 / (batch * GRID_CELLS) as f32,
        100.0 * grid_ok as f32 / batch as f32,
    )
}

fn eval_count_accuracy(logits: &[f32], tgt_counts: &[u32], batch: usize) -> f32 {
    let classes = 5;
    let mut ok = 0usize;
    for b in 0..batch {
        let pred = argmax_chunk(&logits[b * classes..(b + 1) * classes]);
        if pred == tgt_counts[b] {
            ok += 1;
        }
    }
    100.0 * ok as f32 / batch as f32
}

fn sample_batch(puzzles: &[VisualPuzzle], bs: usize, rng: &mut Rng) -> Vec<VisualPuzzle> {
    (0..bs)
        .map(|_| puzzles[rng.next_usize(puzzles.len())].clone())
        .collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let steps: usize = args
        .iter()
        .position(|a| a == "--steps")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(280);
    let batch_size: usize = 32;

    let device = Device::best();
    println!("==========================================================================================");
    println!("  ce-reason: TRM Visual Reasoner + Rosetta LatentBridge + 3-System Multimodal Cooperation");
    println!("  Device: {} | steps={steps} | batch={batch_size}", device.name());
    println!("==========================================================================================");

    // Strictly disjoint procedural train & held-out unseen test puzzles!
    let train_puzzles = generate_puzzles(2400, 1001);
    let test_puzzles = generate_puzzles(192, 9999);
    let (test_in, test_tgt_cells, test_tgt_counts) = encode_batch(&test_puzzles);
    println!(
        "Procedural mini-ARC Benchmark: {} train grids, {} UNSEEN held-out test grids (6 spatial rules)\n",
        train_puzzles.len(),
        test_puzzles.len()
    );

    // ── Experiment 1: Solo Multimodal LLM (Baseline, No Recursive Reasoning Brain) ──
    println!("--- [A] Training Solo Multimodal LLM (baseline, no TRM) ---");
    let (solo_llm_params, solo_llm_pix, solo_llm_grid, solo_llm_cnt, solo_llm_sec) = {
        let vm = VarMap::with_seed(device.clone(), 42);
        let model = SoloMultimodalLLM::new(80, 2, vm.builder())?;
        let params = vm.params();
        let mut opt = AdamW::new(params.clone(), AdamWConfig::default());
        let sched = CosineSchedule::new(4e-3, 2e-4, 20, steps);
        let mut rng = Rng::seed_from_u64(42);
        let t0 = Instant::now();

        for step in 0..steps {
            let b = sample_batch(&train_puzzles, batch_size, &mut rng);
            let (in_ids, tgt_c, tgt_cnt) = encode_batch(&b);
            opt.zero_grad();
            let loss = model.loss(&in_ids, &tgt_c, &tgt_cnt, batch_size)?;
            loss.backward()?;
            let _ = clip_grad_norm(&params, 1.0)?;
            opt.step(sched.lr_at(step))?;
            device.flush();
        }
        device.sync();
        let dt = t0.elapsed().as_secs_f32();
        let (pix, grid, cnt) = no_grad(|| -> Result<(f32, f32, f32)> {
            let (cl, cntl) = model.forward(&test_in, test_puzzles.len())?;
            let (p, g) = eval_grid_accuracy(&cl.to_vec()?, &test_tgt_cells, test_puzzles.len());
            let ca = eval_count_accuracy(&cntl.to_vec()?, &test_tgt_counts, test_puzzles.len());
            Ok((p, g, ca))
        })?;
        println!(
            "  Solo Multimodal LLM ({} params) | {:.1}s | Unseen Pixel: {:.1}% | Exact Grid: {:.1}% | Count Reasoning: {:.1}%\n",
            vm.num_params(),
            dt,
            pix,
            grid,
            cnt
        );
        (vm.num_params(), pix, grid, cnt, dt)
    };

    // ── Experiment 2: Solo TRM (Tiny 2-Layer Recursive Reasoning Model, 3 recursive cycles!) ──
    println!("--- [B] Training Solo TRM (Tiny 2-Layer Recursive Model, 2 inner x 3 outer loops) ---");
    let (trm_params, trm_pix, trm_grid, trm_sec) = {
        let vm = VarMap::with_seed(device.clone(), 42);
        let cfg = TrmConfig::default();
        let model = TinyRecursiveModel::new(cfg.clone(), vm.builder())?;
        let params = vm.params();
        let mut opt = AdamW::new(params.clone(), AdamWConfig::default());
        let sched = CosineSchedule::new(4e-3, 2e-4, 20, steps);
        let mut rng = Rng::seed_from_u64(42);
        let t0 = Instant::now();

        for step in 0..steps {
            let b = sample_batch(&train_puzzles, batch_size, &mut rng);
            let (in_ids, tgt_c, _) = encode_batch(&b);
            opt.zero_grad();
            let loss = model.deep_supervision_loss(&in_ids, &tgt_c, batch_size)?;
            loss.backward()?;
            let _ = clip_grad_norm(&params, 1.0)?;
            opt.step(sched.lr_at(step))?;
            device.flush();
        }
        device.sync();
        let dt = t0.elapsed().as_secs_f32();

        // Measure accuracy at EVERY recursive supervision step 1 -> 2 -> 3!
        let step_accs = no_grad(|| -> Result<Vec<(f32, f32)>> {
            let all = model.forward_steps(&test_in, test_puzzles.len(), cfg.n_sup_steps)?;
            let mut out = Vec::new();
            for l in all {
                out.push(eval_grid_accuracy(
                    &l.to_vec()?,
                    &test_tgt_cells,
                    test_puzzles.len(),
                ));
            }
            Ok(out)
        })?;
        for (i, (p, g)) in step_accs.iter().enumerate() {
            println!(
                "    TRM recursive step {} -> Unseen Pixel: {:5.1}% | Exact Grid Solve: {:5.1}%",
                i + 1,
                p,
                g
            );
        }
        let (p_last, g_last) = *step_accs.last().unwrap();
        println!(
            "  Solo TRM ({} params) | {:.1}s | Final Pixel: {:.1}% | Final Exact Grid: {:.1}%\n",
            vm.num_params(),
            dt,
            p_last,
            g_last
        );
        (vm.num_params(), p_last, g_last, dt)
    };

    // ── Experiment 3: 3-System Cooperative Shared-Latent Brain (Multimodal LLM + TRM + Specialist LLM!) ──
    println!("--- [C] Training 3-System Cooperative Shared-Latent Brain (LLM1 d=80 <-> Rosetta U=64 <-> TRM d=96 <-> LLM2 d=64) ---");
    let (coop_params, coop_pix, coop_grid, coop_cnt, coop_sec, ortho_err) = {
        let vm = VarMap::with_seed(device.clone(), 42);
        let model = CooperativeLatentBrain::new(80, 96, 64, 64, vm.builder())?;
        let params = vm.params();
        let mut opt = AdamW::new(params.clone(), AdamWConfig::default());
        let sched = CosineSchedule::new(4e-3, 2e-4, 20, steps);
        let mut rng = Rng::seed_from_u64(42);
        let t0 = Instant::now();

        for step in 0..steps {
            let b = sample_batch(&train_puzzles, batch_size, &mut rng);
            let (in_ids, tgt_c, tgt_cnt) = encode_batch(&b);
            opt.zero_grad();
            let loss = model.joint_loss(&in_ids, &tgt_c, &tgt_cnt, batch_size)?;
            loss.backward()?;
            let _ = clip_grad_norm(&params, 1.0)?;
            opt.step(sched.lr_at(step))?;
            device.flush();
        }
        device.sync();
        let dt = t0.elapsed().as_secs_f32();
        let (pix, grid, cnt, ortho) = no_grad(|| -> Result<(f32, f32, f32, f32)> {
            let (cl, cntl, _, _, _, _) = model.forward_coop(&test_in, test_puzzles.len())?;
            let (p, g) = eval_grid_accuracy(&cl.to_vec()?, &test_tgt_cells, test_puzzles.len());
            let ca = eval_count_accuracy(&cntl.to_vec()?, &test_tgt_counts, test_puzzles.len());
            let o = model.bridge_trm.orthogonality_loss()?.to_scalar()?;
            Ok((p, g, ca, o))
        })?;
        println!(
            "  3-System Cooperative Brain ({} params) | {:.1}s | Unseen Pixel: {:.1}% | Exact Grid: {:.1}% | Count Reasoning: {:.1}% | Rosetta Ortho Loss: {:.5}\n",
            vm.num_params(),
            dt,
            pix,
            grid,
            cnt,
            ortho
        );
        (vm.num_params(), pix, grid, cnt, dt, ortho)
    };

    println!("==========================================================================================");
    println!("  Summary Ablation on 192 Strictly Held-Out Unseen Mini-ARC Visual Reasoning Grids");
    println!("==========================================================================================");
    println!(
        "  {:<38} | {:>8} | {:>8} | {:>10} | {:>9} | {:>6}",
        "System", "Params", "Pixel%", "ExactGrid%", "CountAcc%", "Time"
    );
    println!(
        "  {:-<38}-+-{:-<8}-+-{:-<8}-+-{:-<10}-+-{:-<9}-+-{:-<6}",
        "", "", "", "", "", ""
    );
    println!(
        "  {:<38} | {:>8} | {:>7.1}% | {:>9.1}% | {:>8.1}% | {:>5.1}s",
        "[A] Solo Multimodal LLM (no TRM)",
        solo_llm_params,
        solo_llm_pix,
        solo_llm_grid,
        solo_llm_cnt,
        solo_llm_sec
    );
    println!(
        "  {:<38} | {:>8} | {:>7.1}% | {:>9.1}% | {:>9} | {:>5.1}s",
        "[B] Solo TRM (2-layer recursive)",
        trm_params,
        trm_pix,
        trm_grid,
        "N/A",
        trm_sec
    );
    println!(
        "  {:<38} | {:>8} | {:>7.1}% | {:>9.1}% | {:>8.1}% | {:>5.1}s",
        "[C] 3-System Latent Coop (LLM+TRM+LLM)",
        coop_params,
        coop_pix,
        coop_grid,
        coop_cnt,
        coop_sec
    );
    println!("  Rosetta LatentBridge Procrustes Orthogonality Error: {:.5}", ortho_err);
    println!("==========================================================================================");

    Ok(())
}

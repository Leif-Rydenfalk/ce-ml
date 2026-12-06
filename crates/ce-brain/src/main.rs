//! Complete 4-Stage Human-Brain Cortical Experiment on GPU:
//!   Stage 1: Pre-train 3 completely different Specialist Transformer Cortices separately:
//!            - VisualCortex (Looped 2D Spatial Transformer, RmsNorm+SwiGLU) on mini-ARC grids
//!            - MathCortex   (RoPE + GQA 4:2 Looped Transformer) on symbolic arithmetic
//!            - LeanCortex   (Post-Norm LayerNorm + MoE(3) Transformer) on Lean 4 theorems/tactics
//!   Stage 2: Train from scratch the Looped Prefrontal Orchestrator + Rosetta LatentBridges
//!            to solve compositional Visual+Math+Lean hard problems NONE of the 3 ever saw!
//!   Stage 3: Run live Test-Time Training (TTT) with ALL 4 Transformer systems running together
//!            on an unseen out-of-distribution shift and measure Before-TTT vs After-TTT accuracy!

use std::time::Instant;

use ce_brain::cortices::{LeanCortex, MathCortex, PrefrontalBrain, VisualCortex};
use ce_brain::tasks::{
    generate_compositional_problems, generate_lean_problems, generate_math_problems,
    CompositionalProblem, LeanProblem, MathProblem, COMP_SEQ_LEN, LEAN_NUM_TACTICS,
};
use ce_nn::VarMap;
use ce_reason::{encode_batch, generate_puzzles, GRID_CELLS, NUM_COLORS};
use ce_tensor::{no_grad, Device, Result, Rng};
use ce_train::{clip_grad_norm, AdamW, AdamWConfig, CosineSchedule, LrSchedule, Optimizer};

fn argmax(s: &[f32]) -> u32 {
    s.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn eval_cls(logits: &[f32], targets: &[u32], num_classes: usize) -> f32 {
    let mut ok = 0usize;
    for (i, &t) in targets.iter().enumerate() {
        if argmax(&logits[i * num_classes..(i + 1) * num_classes]) == t {
            ok += 1;
        }
    }
    100.0 * ok as f32 / targets.len().max(1) as f32
}

fn eval_grid(logits: &[f32], targets: &[u32], batch: usize) -> (f32, f32) {
    let mut pix = 0usize;
    let mut exact = 0usize;
    for b in 0..batch {
        let mut all = true;
        for c in 0..GRID_CELLS {
            let idx = b * GRID_CELLS + c;
            if argmax(&logits[idx * NUM_COLORS..(idx + 1) * NUM_COLORS]) == targets[idx] {
                pix += 1;
            } else {
                all = false;
            }
        }
        if all {
            exact += 1;
        }
    }
    (
        100.0 * pix as f32 / (batch * GRID_CELLS) as f32,
        100.0 * exact as f32 / batch as f32,
    )
}

fn batch_math(pool: &[MathProblem], bs: usize, rng: &mut Rng) -> (Vec<u32>, Vec<u32>) {
    let mut ids = Vec::with_capacity(bs * 8);
    let mut ans = Vec::with_capacity(bs);
    for _ in 0..bs {
        let p = &pool[rng.next_usize(pool.len())];
        ids.extend_from_slice(&p.tokens);
        ans.push(p.answer);
    }
    (ids, ans)
}

fn batch_lean(pool: &[LeanProblem], bs: usize, rng: &mut Rng) -> (Vec<u32>, Vec<u32>) {
    let mut ids = Vec::with_capacity(bs * 12);
    let mut tgt = Vec::with_capacity(bs);
    for _ in 0..bs {
        let p = &pool[rng.next_usize(pool.len())];
        ids.extend_from_slice(&p.tokens);
        tgt.push(p.tactic_id);
    }
    (ids, tgt)
}

fn batch_comp(pool: &[CompositionalProblem], bs: usize, rng: &mut Rng) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut ids = Vec::with_capacity(bs * COMP_SEQ_LEN);
    let mut m_ans = Vec::with_capacity(bs);
    let mut l_ans = Vec::with_capacity(bs);
    for _ in 0..bs {
        let p = &pool[rng.next_usize(pool.len())];
        ids.extend_from_slice(&p.tokens);
        m_ans.push(p.comp_math_answer);
        l_ans.push(p.lean_tactic);
    }
    (ids, m_ans, l_ans)
}

fn eval_brain_adaptive(
    brain: &PrefrontalBrain,
    visual: &VisualCortex,
    math: &MathCortex,
    lean: &LeanCortex,
    set: &[CompositionalProblem],
    max_loops: usize,
    halt_threshold: f32,
    early_exit: bool,
) -> Result<(f32, f32, f32, [f32; 4], f32)> {
    let b = set.len();
    let mut ids = Vec::with_capacity(b * COMP_SEQ_LEN);
    let mut m_t = Vec::with_capacity(b);
    let mut l_t = Vec::with_capacity(b);
    for p in set {
        ids.extend_from_slice(&p.tokens);
        m_t.push(p.comp_math_answer);
        l_t.push(p.lean_tactic);
    }
    no_grad(|| {
        let (ml, ll, router, _ponder, avg_loops) = brain.forward_brain_adaptive(
            &ids,
            b,
            visual,
            math,
            lean,
            max_loops,
            halt_threshold,
            early_exit,
        )?;
        let mv = ml.to_vec()?;
        let lv = ll.to_vec()?;
        let m_acc = eval_cls(&mv, &m_t, 32);
        let l_acc = eval_cls(&lv, &l_t, LEAN_NUM_TACTICS);
        let mut both = 0usize;
        for i in 0..b {
            let pm = argmax(&mv[i * 32..(i + 1) * 32]);
            let pl = argmax(&lv[i * LEAN_NUM_TACTICS..(i + 1) * LEAN_NUM_TACTICS]);
            if pm == m_t[i] && pl == l_t[i] {
                both += 1;
            }
        }
        Ok((m_acc, l_acc, 100.0 * both as f32 / b as f32, router, avg_loops))
    })
}

fn eval_brain_on(
    brain: &PrefrontalBrain,
    visual: &VisualCortex,
    math: &MathCortex,
    lean: &LeanCortex,
    set: &[CompositionalProblem],
) -> Result<(f32, f32, f32, [f32; 4])> {
    let (m, l, b, r, _) = eval_brain_adaptive(brain, visual, math, lean, set, brain.n_loops, 0.95, false)?;
    Ok((m, l, b, r))
}

fn main() -> Result<()> {
    let device = Device::best();
    println!("==========================================================================================");
    println!("  ce-brain: Human-Brain Cortical Looped Multi-Transformer Architecture + Test-Time Training");
    println!("  Device: {}", device.name());
    println!("==========================================================================================\n");

    // ── STAGE 1A: Pre-train Cortex 1 (VisualCortex: Looped 2D Spatial Transformer) ──
    let vm_vis = VarMap::with_seed(device.clone(), 11);
    let visual = VisualCortex::new(80, 3, vm_vis.builder())?;
    {
        let train_v = generate_puzzles(2400, 101);
        let test_v = generate_puzzles(192, 901);
        let (test_in, test_c, _) = encode_batch(&test_v);
        let params = vm_vis.params();
        let mut opt = AdamW::new(params.clone(), AdamWConfig::default());
        let steps = 500;
        let sched = CosineSchedule::new(4e-3, 2e-4, 30, steps);
        let mut rng = Rng::seed_from_u64(11);
        let t0 = Instant::now();
        for s in 0..steps {
            let b: Vec<_> = (0..32)
                .map(|_| train_v[rng.next_usize(train_v.len())].clone())
                .collect();
            let (in_ids, tgt_c, _) = encode_batch(&b);
            opt.zero_grad();
            let logits = visual.forward_grid(&in_ids, 32)?;
            let loss = logits.cross_entropy(&tgt_c, u32::MAX)?;
            loss.backward()?;
            let _ = clip_grad_norm(&params, 1.0)?;
            opt.step(sched.lr_at(s))?;
            device.flush();
        }
        device.sync();
        let (pix, exact) = no_grad(|| -> Result<(f32, f32)> {
            let l = visual.forward_grid(&test_in, test_v.len())?.to_vec()?;
            Ok(eval_grid(&l, &test_c, test_v.len()))
        })?;
        println!(
            "[Stage 1A] VisualCortex (Looped 2D Transformer, d=80, 3 loops, {} params)\n  Trained {} steps in {:.1}s -> Unseen Pixel Acc: {:.1}% | Exact 4x4 Grid Solve: {:.1}%\n",
            vm_vis.num_params(),
            steps,
            t0.elapsed().as_secs_f32(),
            pix,
            exact
        );
    }

    // ── STAGE 1B: Pre-train Cortex 2 (MathCortex: RoPE + GQA 4:2 Looped Transformer) ──
    let vm_math = VarMap::with_seed(device.clone(), 22);
    let math = MathCortex::new(96, 3, vm_math.builder())?;
    {
        let train_m = generate_math_problems(2400, 202);
        let test_m = generate_math_problems(192, 902);
        let mut test_ids = Vec::new();
        let mut test_ans = Vec::new();
        for p in &test_m {
            test_ids.extend_from_slice(&p.tokens);
            test_ans.push(p.answer);
        }
        let params = vm_math.params();
        let mut opt = AdamW::new(params.clone(), AdamWConfig::default());
        let steps = 400;
        let sched = CosineSchedule::new(4e-3, 2e-4, 25, steps);
        let mut rng = Rng::seed_from_u64(22);
        let t0 = Instant::now();
        for s in 0..steps {
            let (in_ids, ans) = batch_math(&train_m, 32, &mut rng);
            opt.zero_grad();
            let logits = math.forward_math(&in_ids, 32, 8)?;
            let loss = logits.cross_entropy(&ans, u32::MAX)?;
            loss.backward()?;
            let _ = clip_grad_norm(&params, 1.0)?;
            opt.step(sched.lr_at(s))?;
            device.flush();
        }
        device.sync();
        let acc = no_grad(|| -> Result<f32> {
            let l = math.forward_math(&test_ids, test_m.len(), 8)?.to_vec()?;
            Ok(eval_cls(&l, &test_ans, 32))
        })?;
        println!(
            "[Stage 1B] MathCortex   (RoPE + GQA 4:2 Looped Transformer, d=96, 3 loops, {} params)\n  Trained {} steps in {:.1}s -> Unseen Arithmetic Exact Acc: {:.1}%\n",
            vm_math.num_params(),
            steps,
            t0.elapsed().as_secs_f32(),
            acc
        );
    }

    // ── STAGE 1C: Pre-train Cortex 3 (LeanCortex: Post-Norm LayerNorm + MoE(3) Transformer) ──
    let vm_lean = VarMap::with_seed(device.clone(), 33);
    let lean = LeanCortex::new(64, vm_lean.builder())?;
    {
        let train_l = generate_lean_problems(2000, 303);
        let test_l = generate_lean_problems(192, 903);
        let mut test_ids = Vec::new();
        let mut test_tgt = Vec::new();
        for p in &test_l {
            test_ids.extend_from_slice(&p.tokens);
            test_tgt.push(p.tactic_id);
        }
        let params = vm_lean.params();
        let mut opt = AdamW::new(params.clone(), AdamWConfig::default());
        let steps = 250;
        let sched = CosineSchedule::new(4e-3, 2e-4, 20, steps);
        let mut rng = Rng::seed_from_u64(33);
        let t0 = Instant::now();
        for s in 0..steps {
            let (in_ids, tgt) = batch_lean(&train_l, 32, &mut rng);
            opt.zero_grad();
            let logits = lean.forward_lean(&in_ids, 32, 12)?;
            let loss = logits.cross_entropy(&tgt, u32::MAX)?;
            loss.backward()?;
            let _ = clip_grad_norm(&params, 1.0)?;
            opt.step(sched.lr_at(s))?;
            device.flush();
        }
        device.sync();
        let acc = no_grad(|| -> Result<f32> {
            let l = lean.forward_lean(&test_ids, test_l.len(), 12)?.to_vec()?;
            Ok(eval_cls(&l, &test_tgt, LEAN_NUM_TACTICS))
        })?;
        println!(
            "[Stage 1C] LeanCortex   (Post-Norm LayerNorm + MoE(3) Transformer, d=64, {} params)\n  Trained {} steps in {:.1}s -> Unseen Lean 4 Proof Tactic Acc: {:.1}%",
            vm_lean.num_params(),
            steps,
            t0.elapsed().as_secs_f32(),
            acc
        );
        println!("  Sample Lean 4 theorem: {}\n", test_l[0].display);
    }

    // ── STAGE 2: Train Prefrontal Looped Orchestrator From Scratch on UNSEEN Compositional Hard Task! ──
    // The 3 specialist cortices stay pre-trained; ONLY the Prefrontal Looped Orchestrator + Rosetta
    // LatentBridges are trained from scratch to orchestrate all 3 in raw continuous latent space!
    let vm_pfc = VarMap::with_seed(device.clone(), 44);
    let brain = PrefrontalBrain::new(112, 64, 80, 96, 64, 5, vm_pfc.builder())?;
    let train_comp = generate_compositional_problems(2400, 404, false);
    let test_comp = generate_compositional_problems(160, 904, false);

    let (m0, l0, b0, _) = eval_brain_on(&brain, &visual, &math, &lean, &test_comp)?;
    println!(
        "[Stage 2] Prefrontal Continuous-Loop Orchestrator (d=112, ACT dynamic loops up to 12, {} params) + 3 Frozen Cortices",
        vm_pfc.num_params()
    );
    println!(
        "  Step   0 (untrained) -> Comp-Math: {:5.1}% | Lean-Tactic: {:5.1}% | Joint Exact: {:5.1}%",
        m0, l0, b0
    );

    {
        let pfc_params = vm_pfc.params();
        let mut opt = AdamW::new(pfc_params.clone(), AdamWConfig::default());
        let steps = 260;
        let sched = CosineSchedule::new(3.5e-3, 2e-4, 25, steps);
        let mut rng = Rng::seed_from_u64(44);
        let t0 = Instant::now();
        for s in 0..steps {
            let (ids, m_ans, l_ans) = batch_comp(&train_comp, 24, &mut rng);
            opt.zero_grad();
            let (ml, ll, _, ponder, _) =
                brain.forward_brain_adaptive(&ids, 24, &visual, &math, &lean, 5, 0.95, false)?;
            let loss = ml
                .cross_entropy(&m_ans, u32::MAX)?
                .add(&ll.cross_entropy(&l_ans, u32::MAX)?)?
                .add(&brain.ortho_loss()?.scale(0.02)?)?
                .add(&ponder.scale(0.015)?)?;
            loss.backward()?;
            let _ = clip_grad_norm(&pfc_params, 1.0)?;
            opt.step(sched.lr_at(s))?;
            device.flush();
        }
        device.sync();
        let (mf, lf, bf, router, avg_k) =
            eval_brain_adaptive(&brain, &visual, &math, &lean, &test_comp, 12, 0.95, true)?;
        println!(
            "  Step {} (trained {:.1}s) -> Comp-Math: {:5.1}% | Lean-Tactic: {:5.1}% | Joint Exact: {:5.1}% (ACT avg {:.2} loops)",
            steps,
            t0.elapsed().as_secs_f32(),
            mf,
            lf,
            bf,
            avg_k
        );
        println!(
            "  Learned Dynamic Cortical Routing: Visual={:.2}, Math={:.2}, Lean={:.2}, Self={:.2}",
            router[0], router[1], router[2], router[3]
        );
        // Continuous thinking depth comparison: 1 loop vs 3 loops vs Continuous ACT (up to 12 loops!)
        let (_, _, b_k1, _, _) =
            eval_brain_adaptive(&brain, &visual, &math, &lean, &test_comp, 1, 0.95, false)?;
        let (_, _, b_k3, _, _) =
            eval_brain_adaptive(&brain, &visual, &math, &lean, &test_comp, 3, 0.95, false)?;
        let (_, _, b_k8, _, _) =
            eval_brain_adaptive(&brain, &visual, &math, &lean, &test_comp, 8, 0.95, false)?;
        // Measure per-problem adaptive loop distribution on 24 individual problems
        let mut min_l = f32::MAX;
        let mut max_l = 0.0f32;
        let mut sum_l = 0.0f32;
        for p in test_comp.iter().take(24) {
            let (_, _, _, _, used) =
                eval_brain_adaptive(&brain, &visual, &math, &lean, std::slice::from_ref(p), 12, 0.95, true)?;
            min_l = min_l.min(used);
            max_l = max_l.max(used);
            sum_l += used;
        }
        println!(
            "  Continuous Thinking Sweep: K=1 -> {:.1}% | K=3 -> {:.1}% | K=8 -> {:.1}% | Adaptive ACT(max=12): {:.1}% (loops min={:.2} avg={:.2} max={:.2})\n",
            b_k1,
            b_k3,
            b_k8,
            bf,
            min_l,
            sum_l / 24.0,
            max_l
        );
    }

    // ── STAGE 3: Live Test-Time Training (TTT) With ALL 4 Transformer Systems Running Together! ──
    // Brand-new shifted OOD compositional rules NEVER seen during training!
    let ttt_support = generate_compositional_problems(48, 7777, true);
    let ttt_queries = generate_compositional_problems(128, 8888, true);

    let (bm, bl, bb, _) = eval_brain_on(&brain, &visual, &math, &lean, &ttt_queries)?;
    println!("[Stage 3] Live Test-Time Training (TTT) on Unseen Shifted OOD Compositional Distribution");
    println!(
        "  BEFORE TTT (0 test-time steps) -> Comp-Math: {:5.1}% | Lean-Tactic: {:5.1}% | Joint Exact: {:5.1}%",
        bm, bl, bb
    );

    // Run 35 fast TTT steps adapting PFC + Rosetta LatentBridges + TTT adapter live with ALL 4 systems running!
    let ttt_start = Instant::now();
    let ttt_params = vm_pfc.params();
    let mut ttt_opt = AdamW::new(ttt_params.clone(), AdamWConfig::default());
    let mut rng = Rng::seed_from_u64(55);
    for _ in 0..35 {
        let (ids, m_ans, l_ans) = batch_comp(&ttt_support, 16, &mut rng);
        ttt_opt.zero_grad();
        let (ml, ll, _) = brain.forward_brain(&ids, 16, &visual, &math, &lean)?;
        let loss = ml
            .cross_entropy(&m_ans, u32::MAX)?
            .add(&ll.cross_entropy(&l_ans, u32::MAX)?)?;
        loss.backward()?;
        let _ = clip_grad_norm(&ttt_params, 1.0)?;
        ttt_opt.step(4e-3)?;
        device.flush();
    }
    device.sync();
    let (am, al, ab, r_after) = eval_brain_on(&brain, &visual, &math, &lean, &ttt_queries)?;
    println!(
        "  AFTER  TTT (35 steps in {:.2}s) -> Comp-Math: {:5.1}% | Lean-Tactic: {:5.1}% | Joint Exact: {:5.1}%",
        ttt_start.elapsed().as_secs_f32(),
        am,
        al,
        ab
    );
    println!(
        "  TTT Gain: Comp-Math {:+.1}% | Lean-Tactic {:+.1}% | Joint Exact {:+.1}% | Router=[V:{:.2} M:{:.2} L:{:.2} S:{:.2}]",
        am - bm,
        al - bl,
        ab - bb,
        r_after[0],
        r_after[1],
        r_after[2],
        r_after[3]
    );
    println!("==========================================================================================");
    Ok(())
}

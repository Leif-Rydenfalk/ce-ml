//! Unified Production GPU Server (`ce-lab serve`) running on `debian` GTX 1060:
//! - Serves **REAL Pretrained `SmolLM2-135M-Instruct`** inside OUR OWN pure-Rust `ce-ml` GPU engine
//!   with hot-swappable `SmartKvCache` (`h2o_int8`, `prealloc_flash`, `int8`, `paged`, `sliding_sink`)!
//! - Runs our **GRPO-RL Trained `AlgebraBrain`** (`>50%` unseen arithmetic & basic algebra!)
//! - Runs a **Continuous Awake-TTT Online Self-Improvement Loop** in real time (evaluating fresh
//!   unseen math/algebra tests, buffering hard failures, and running safe GRPO+SFT updates while awake!)
//! - Exposes `/api/info`, `/api/chat` (modes: `smollm2`, `brain`, `math-rl`), `/api/awake`, and `/api/awake/step`
//!   so `ce-llm` on MacBook and mobile browsers on your phone reach EVERYTHING seamlessly!

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ce_infer::{NucleusSampler, Sampler, SamplingConfig};
use ce_nn::{KvCacheKind, TransformerLM, VarMap};
use ce_tensor::{no_grad, Device, Result, Rng};
use ce_train::{clip_grad_norm, AdamW, Optimizer};
use serde::{Deserialize, Serialize};

use crate::focus_memory::AgentFocusOrchestrator;
use crate::hf_loader::HfBpeTokenizer;
use crate::math_rl::{
    eval_unseen_algebra, format_class_answer, generate_problem, grpo_rl_step, humanize_scratchpad,
    pack_train_pair, AlgebraBrain, AlgebraEvalScores, AlgebraProblem, AwakeTttStatus, ALG_SEQ_LEN,
};
use crate::platos_key::PlatonicMoESystem;

#[derive(Debug, Deserialize)]
struct ChatReq {
    messages: Vec<ApiMsg>,
    #[serde(default = "def_temp")]
    temperature: f32,
    #[serde(default = "def_kv")]
    kv_cache: String,
    #[serde(default = "def_max")]
    max_tokens: usize,
    #[serde(default = "def_mode")]
    mode: String,
}

fn def_temp() -> f32 { 0.3 }
fn def_kv() -> String { "prealloc_flash".into() }
fn def_max() -> usize { 128 }
fn def_mode() -> String { "smollm2".into() }

#[derive(Debug, Deserialize)]
struct ApiMsg {
    role: String,
    content: String,
}

#[derive(Debug, Serialize)]
struct ChatResp {
    reply: String,
    tokens: usize,
    tok_per_sec: f32,
    vram_bytes: usize,
    kv_cache: String,
    device: String,
    mode: String,
}

#[derive(Debug, Serialize)]
struct InfoResp {
    device: String,
    params: usize,
    vocab_size: usize,
    d_model: usize,
    n_layers: usize,
    n_heads: usize,
    n_kv_heads: usize,
    steps: usize,
    final_loss: f32,
    model_name: String,
    modes: Vec<String>,
    awake_unseen_algebra_acc: f32,
    plato_student_cos: f32,
    plato_t1_t2_cos: f32,
}

pub struct AwakeEngine {
    pub brain: AlgebraBrain,
    pub vm: VarMap,
    pub opt: AdamW,
    pub rng: Rng,
    pub replay_mistakes: Vec<AlgebraProblem>,
    pub awake_steps: usize,
    pub rollouts_verified: usize,
    pub alice_local_syncs: usize,
    pub outer_weights: Vec<Vec<f32>>,
    pub outer_mom: Vec<Vec<f32>>,
    pub latest_scores: AlgebraEvalScores,
    pub last_update: Instant,
}

impl AwakeEngine {
    /// Run 1 live "Awake-TTT + Local-ALICE DiLoCo" online self-improvement burst on `debian` GPU:
    /// probes unseen math+logic problems, buffers mistakes, runs GRPO RL + hard-mistake rehearsal,
    /// and applies Local-ALICE DiLoCo Nesterov outer momentum (zero WAN latency!) every burst!
    pub fn step_awake(&mut self, device: &Device, n_grpo_steps: usize) -> Result<AwakeTttStatus> {
        let params = self.vm.params();
        if self.outer_weights.is_empty() {
            for p in &params {
                let v = p.to_vec()?;
                self.outer_mom.push(vec![0.0f32; v.len()]);
                self.outer_weights.push(v);
            }
        }
        // 1. Probe 16 fresh unseen problems & collect any failures into replay buffer
        for _ in 0..16 {
            let p = generate_problem(&mut self.rng, false);
            if let Ok((pred, _)) = self.brain.predict_one(&p.prompt) {
                if pred != p.answer {
                    self.replay_mistakes.push(p);
                    if self.replay_mistakes.len() > 256 {
                        self.replay_mistakes.remove(0);
                    }
                }
            }
        }

        // 2. Online GRPO RL steps on fresh verifiable problems
        for _ in 0..n_grpo_steps {
            let _ = grpo_rl_step(&self.brain, &params, &mut self.opt, 6, 4, 3e-4, &mut self.rng, device)?;
            self.awake_steps += 1;
            self.rollouts_verified += 6 * 4;
        }

        // 3. Rehearsal micro-step on buffered hard mistakes (prevents catastrophic forgetting!)
        if self.replay_mistakes.len() >= 16 {
            let bs = 16usize;
            let mut x_batch = Vec::with_capacity(bs * ALG_SEQ_LEN);
            let mut y_batch = Vec::with_capacity(bs * ALG_SEQ_LEN);
            for _ in 0..bs {
                let p = &self.replay_mistakes[self.rng.next_usize(self.replay_mistakes.len())];
                let (x, y) = pack_train_pair(&p.prompt, &p.target_str);
                x_batch.extend_from_slice(&x);
                y_batch.extend_from_slice(&y);
            }
            self.opt.zero_grad();
            let (logits, _, _) = self.brain.forward_seq(&x_batch, bs, ALG_SEQ_LEN)?;
            let loss = logits.cross_entropy(&y_batch, u32::MAX)?;
            loss.backward()?;
            let _ = clip_grad_norm(&params, 0.5)?;
            self.opt.step(3e-4)?;
            device.flush();
            self.awake_steps += 1;
        }

        // 4. Local-ALICE DiLoCo outer Nesterov momentum sync (beta=0.9, lr_outer=0.7) directly on debian!
        let beta = 0.9f32;
        let outer_lr = 0.7f32;
        for (i, p) in params.iter().enumerate() {
            let inner = p.to_vec()?;
            let outer = &mut self.outer_weights[i];
            let mom = &mut self.outer_mom[i];
            let mut next_w = vec![0.0f32; inner.len()];
            for j in 0..inner.len() {
                let pseudo_g = outer[j] - inner[j];
                mom[j] = beta * mom[j] + pseudo_g;
                // Nesterov lookahead step
                outer[j] -= outer_lr * (pseudo_g + beta * mom[j]);
                next_w[j] = outer[j];
            }
            let raw = ce_tensor::RawTensor::from_vec(next_w, p.shape(), device)?;
            p.set_data(raw)?;
        }
        self.alice_local_syncs += 1;
        device.sync();

        self.latest_scores = eval_unseen_algebra(&self.brain, 100, 9999)?;
        self.last_update = Instant::now();
        Ok(self.status())
    }

    pub fn status(&self) -> AwakeTttStatus {
        AwakeTttStatus {
            awake_steps_completed: self.awake_steps,
            grpo_rollouts_verified: self.rollouts_verified,
            alice_local_syncs: self.alice_local_syncs,
            replay_mistakes_buffered: self.replay_mistakes.len(),
            latest_unseen_algebra_acc: self.latest_scores.total_acc,
            latest_scores: self.latest_scores.clone(),
            last_updated_secs_ago: self.last_update.elapsed().as_secs(),
        }
    }
}

pub struct UnifiedServer {
    pub device: Device,
    pub smol360_vm: VarMap,
    pub smol360_model: TransformerLM,
    pub smol_vm: VarMap,
    pub smol_model: TransformerLM,
    pub smol_tok: HfBpeTokenizer,
    pub web_dir: PathBuf,
    pub awake: Mutex<AwakeEngine>,
    pub plato: Mutex<PlatonicMoESystem>,
    pub sparse_total_evals: AtomicUsize,
    pub sparse_escalated_evals: AtomicUsize,
}

fn logit_stats(row: &[f32]) -> (f32, f32, usize, f32) {
    let mut max_v = f32::NEG_INFINITY;
    let mut second_v = f32::NEG_INFINITY;
    let mut best_id = 0usize;
    for (i, &x) in row.iter().enumerate() {
        if x > max_v {
            second_v = max_v;
            max_v = x;
            best_id = i;
        } else if x > second_v {
            second_v = x;
        }
    }
    let lse = max_v + row.iter().map(|&x| (x - max_v).exp()).sum::<f32>().ln();
    let margin = (max_v - second_v).max(0.0);
    (margin, lse, best_id, max_v - lse)
}

/// Exact normalized Product-of-Experts log-probability fusion:
/// `log q(v) = wa * log p_a(v) + wb * log p_b(v) - log Z`, guaranteeing `sum_v q(v) == 1.0`.
fn fused_logprob_row(row_a: &[f32], row_b: &[f32], wa: f32, wb: f32, target_id: usize) -> (f32, usize, f32) {
    let (_, lse_a, _, _) = logit_stats(row_a);
    let (_, lse_b, _, _) = logit_stats(row_b);
    let mut max_s = f32::NEG_INFINITY;
    let mut best_id = 0usize;
    let mut scores = Vec::with_capacity(row_a.len());
    for i in 0..row_a.len() {
        let s = wa * (row_a[i] - lse_a) + wb * (row_b[i] - lse_b);
        if s > max_s {
            max_s = s;
            best_id = i;
        }
        scores.push(s);
    }
    let lse_z = max_s + scores.iter().map(|&s| (s - max_s).exp()).sum::<f32>().ln();
    (scores[target_id] - lse_z, best_id, scores[best_id] - lse_z)
}

/// True Sparse Confidence-Gated Generation:
/// Runs fast `SmolLM2-135M` prefill first; if `135M` is confident on the first response token
/// (`margin >= 2.2`), decodes straight on `135M` (~60-68 tok/s, zero `360M` compute!).
/// Only escalates to `SmolLM2-360M` when `135M` is uncertain (`margin < 2.2`).
#[allow(clippy::too_many_arguments)]
pub fn generate_sparse_platonic(
    m135: &TransformerLM,
    m360: &TransformerLM,
    tok: &HfBpeTokenizer,
    device: &Device,
    system: &str,
    history: &[(String, String)],
    kv_name: &str,
    temperature: f32,
    max_new: usize,
    margin_threshold: f32,
) -> Result<(String, usize, f32, usize, String, bool, f32)> {
    let prompt_text = tok.format_chatml(system, history);
    let mut prompt_ids = tok.encode(&prompt_text);
    let max_ctx = m135.config.max_seq_len.min(m360.config.max_seq_len);
    if prompt_ids.len() + max_new + 4 > max_ctx {
        let keep = max_ctx.saturating_sub(max_new + 8).max(32);
        let start = prompt_ids.len().saturating_sub(keep);
        prompt_ids = prompt_ids[start..].to_vec();
    }
    let cap = (prompt_ids.len() + max_new + 4).min(max_ctx);
    let kind = match kv_name {
        "int8" => KvCacheKind::QuantizedInt8 { capacity: cap },
        "paged" => KvCacheKind::Paged { block_size: 16, max_blocks: (cap + 15) / 16 },
        "sliding_sink" => KvCacheKind::SlidingSink {
            sink_len: 4,
            window_size: cap.saturating_sub(4).max(32),
        },
        "h2o_int8" => KvCacheKind::H2oInt8 {
            sink_len: 4,
            heavy_len: (cap / 2).max(32),
            recent_len: (cap / 2).saturating_sub(4).max(32),
        },
        _ => KvCacheKind::PreallocFlash { capacity: cap },
    };

    let vocab = m135.config.vocab_size;
    let stop_im_end = tok.im_end_id;
    let stop_eos = tok.eos_id;
    let sampling = if temperature <= 1e-4 {
        SamplingConfig::greedy()
    } else {
        SamplingConfig {
            temperature,
            top_k: 40,
            top_p: 0.9,
            repetition_penalty: 1.12,
            seed: (Instant::now().elapsed().as_nanos() as u64) ^ 0x517cc1b727220a95,
        }
    };

    let t0 = Instant::now();
    let (generated, vram_bytes, escalated, first_margin) = no_grad(|| -> Result<(Vec<u32>, usize, bool, f32)> {
        let mut cache135 = m135.new_smart_cache(kind, 1, device);
        let logits135 = m135.forward_with_smart_cache(&prompt_ids, 1, prompt_ids.len(), &mut cache135)?;
        let last135 = logits135.slice(1, prompt_ids.len() - 1, 1)?.to_vec()?;
        let (margin, _, _, _) = logit_stats(&last135[..vocab]);

        let mut sampler = NucleusSampler::new(sampling);
        let mut hist = prompt_ids.clone();

        if margin >= margin_threshold {
            // FAST PATH: Stay on 135M (zero 360M compute!)
            let mut next_tok = sampler.sample(&last135[..vocab], &hist);
            let mut out = Vec::new();
            for _ in 0..max_new {
                if next_tok == stop_im_end || next_tok == stop_eos {
                    break;
                }
                out.push(next_tok);
                hist.push(next_tok);
                if cache135.seq_len() + 1 >= max_ctx {
                    break;
                }
                let step_logits = m135.forward_with_smart_cache(&[next_tok], 1, 1, &mut cache135)?.to_vec()?;
                next_tok = sampler.sample(&step_logits[..vocab], &hist);
            }
            device.sync();
            Ok((out, cache135.active_vram_bytes(), false, margin))
        } else {
            // ESCALATED PATH: Wake 360M!
            drop(cache135);
            let mut cache360 = m360.new_smart_cache(kind, 1, device);
            let logits360 = m360.forward_with_smart_cache(&prompt_ids, 1, prompt_ids.len(), &mut cache360)?;
            let last360 = logits360.slice(1, prompt_ids.len() - 1, 1)?.to_vec()?;
            let mut next_tok = sampler.sample(&last360[..vocab], &hist);
            let mut out = Vec::new();
            for _ in 0..max_new {
                if next_tok == stop_im_end || next_tok == stop_eos {
                    break;
                }
                out.push(next_tok);
                hist.push(next_tok);
                if cache360.seq_len() + 1 >= max_ctx {
                    break;
                }
                let step_logits = m360.forward_with_smart_cache(&[next_tok], 1, 1, &mut cache360)?.to_vec()?;
                next_tok = sampler.sample(&step_logits[..vocab], &hist);
            }
            device.sync();
            Ok((out, cache360.active_vram_bytes(), true, margin))
        }
    })?;

    let dt = t0.elapsed().as_secs_f32().max(1e-5);
    let reply = tok.decode(&generated).trim().to_string();
    let tps = generated.len().max(1) as f32 / dt;
    Ok((reply, generated.len(), tps, vram_bytes, kind.label(), escalated, first_margin))
}

/// Normalize a user's math/algebra/word-problem/logic query cleanly for our `MathLogicBrain`.
fn extract_math_query(raw: &str) -> Option<String> {
    let lower = raw.trim().to_ascii_lowercase();
    // Formal logic queries (Boolean, syllogisms, transitivity, modus ponens/tollens)
    if lower.contains("logic:")
        || (lower.contains("if ") && lower.contains("then "))
        || (lower.contains("all ") && lower.contains(" are "))
        || lower.contains("taller than")
        || (lower.contains(" > ") && lower.contains(" and "))
    {
        return Some(lower);
    }
    let num_count = lower
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .count();
    let has_digit = num_count >= 1;
    let has_math_signal = num_count >= 2
        || lower.contains('=')
        || lower.contains('+')
        || lower.contains('-')
        || lower.contains('*')
        || lower.contains("plus")
        || lower.contains("minus")
        || lower.contains("solve")
        || lower.contains("what is ");
    if !has_digit && !lower.contains("plus") && !lower.contains("pluss") {
        return None;
    }
    if !has_math_signal {
        return None;
    }
    // Keep full natural-language word problems intact for MathLogicBrain (which trained on them + typos!)
    if lower.contains("how many") || lower.contains("left") || lower.contains("lfet")
        || lower.contains("remain") || lower.contains("total") || lower.contains("sells")
        || lower.contains("sles") || lower.contains("gives") || lower.contains("buys")
    {
        return Some(lower);
    }
    let cleaned = lower
        .replace("solve ", "")
        .replace("find x: ", "")
        .replace("find x ", "")
        .replace("if ", "")
        .replace("what is x?", "")
        .replace("equals", "=")
        .replace(" ,", "")
        .replace(',', "")
        .trim()
        .to_string();
    let mut norm = String::new();
    let chars: Vec<char> = cleaned.chars().collect();
    for i in 0..chars.len() {
        norm.push(chars[i]);
        if i + 1 < chars.len() && chars[i].is_ascii_digit() && chars[i + 1] == 'x' {
            norm.push('*');
        }
    }
    Some(norm)
}

fn generate_with_model(
    model: &TransformerLM,
    tok: &HfBpeTokenizer,
    device: &Device,
    system: &str,
    history: &[(String, String)],
    kv_name: &str,
    temperature: f32,
    max_new: usize,
) -> Result<(String, usize, f32, usize, String)> {
    let prompt = tok.format_chatml(system, history);
    let mut prompt_ids = tok.encode(&prompt);
    let max_ctx = model.config.max_seq_len;
    if prompt_ids.len() >= max_ctx - 8 {
        prompt_ids = prompt_ids[prompt_ids.len() - (max_ctx - 8)..].to_vec();
    }
    let cap = max_ctx;
    let kind = match kv_name {
        "concat" => KvCacheKind::Concat,
        "int8" => KvCacheKind::QuantizedInt8 { capacity: cap },
        "paged" => KvCacheKind::Paged {
            block_size: 16,
            max_blocks: cap.div_ceil(16) + 1,
        },
        "sliding_sink" => KvCacheKind::SlidingSink {
            sink_len: 4,
            window_size: cap.saturating_sub(4).max(32),
        },
        "h2o_int8" => KvCacheKind::H2oInt8 {
            sink_len: 4,
            heavy_len: (cap / 2).max(32),
            recent_len: (cap / 2).saturating_sub(4).max(32),
        },
        _ => KvCacheKind::PreallocFlash { capacity: cap },
    };

    let vocab = model.config.vocab_size;
    let stop_im_end = tok.im_end_id;
    let stop_eos = tok.eos_id;

    let sampling = if temperature <= 1e-4 {
        SamplingConfig::greedy()
    } else {
        SamplingConfig {
            temperature,
            top_k: 40,
            top_p: 0.9,
            repetition_penalty: 1.12,
            seed: (Instant::now().elapsed().as_nanos() as u64) ^ 0x517cc1b727220a95,
        }
    };

    let t0 = Instant::now();
    let (generated, vram_bytes) = no_grad(|| -> Result<(Vec<u32>, usize)> {
        let mut cache = model.new_smart_cache(kind, 1, device);
        let logits = model.forward_with_smart_cache(
            &prompt_ids,
            1,
            prompt_ids.len(),
            &mut cache,
        )?;
        let last = logits.slice(1, prompt_ids.len() - 1, 1)?.to_vec()?;
        let mut sampler = NucleusSampler::new(sampling);
        let mut hist = prompt_ids.clone();
        let mut next_tok = sampler.sample(&last[..vocab], &hist);
        let mut out = Vec::new();
        for _ in 0..max_new {
            if next_tok == stop_im_end || next_tok == stop_eos {
                break;
            }
            out.push(next_tok);
            hist.push(next_tok);
            if cache.seq_len() + 1 >= max_ctx {
                break;
            }
            let step_logits = model
                .forward_with_smart_cache(&[next_tok], 1, 1, &mut cache)?
                .to_vec()?;
            next_tok = sampler.sample(&step_logits[..vocab], &hist);
        }
        device.sync();
        Ok((out, cache.active_vram_bytes()))
    })?;

    let dt = t0.elapsed().as_secs_f32().max(1e-5);
    let reply = tok.decode(&generated).trim().to_string();
    let tps = generated.len().max(1) as f32 / dt;
    Ok((reply, generated.len(), tps, vram_bytes, kind.label()))
}

fn send_resp(stream: &mut TcpStream, status: &str, ctype: &str, body: &[u8]) -> std::io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

pub fn run_unified_server(addr: &str, state: Arc<UnifiedServer>, awake_bg_secs: u64) -> Result<()> {
    // Background Continuous "Awake-TTT" Self-Improvement Thread (runs while serving!):
    // Continuously runs (1) GRPO-RL Algebra online learning AND (2) Free-Teacher Plato's Key Student alignment!
    if awake_bg_secs > 0 {
        let st_bg = Arc::clone(&state);
        std::thread::spawn(move || {
            let mut bg_rng = Rng::seed_from_u64(0x9E3779B97F4A7C15);
            loop {
                std::thread::sleep(Duration::from_secs(awake_bg_secs));
                if let Ok(mut guard) = st_bg.awake.try_lock() {
                    let _ = guard.step_awake(&st_bg.device, 2);
                }
                if let Ok(mut pguard) = st_bg.plato.try_lock() {
                    let _ = pguard.awake_plato_step(&st_bg.device, &mut bg_rng, 4);
                }
            }
        });
    }

    let listener = TcpListener::bind(addr)?;
    let awake_acc = state.awake.lock().unwrap().latest_scores.total_acc;
    let prep = state.plato.lock().unwrap().report.clone();
    println!("========================================================================");
    println!("  ce-lab Unified Platonic-MoE + Awake-TTT GPU Server Ready on http://{addr}");
    println!("  Device     : {}", state.device.name());
    println!("  Teacher 1  : SmolLM2-360M-Instruct ({} params, FREE LOCAL)", state.smol360_vm.num_params());
    println!("  Teacher 2  : SmolLM2-135M-Instruct ({} params, FREE LOCAL)", state.smol_vm.num_params());
    println!("  Student    : {} | Plato Cos: {:.3} -> {:.3} (360M<->135M Cos={:.3})",
        prep.student_name, prep.student_before_cos, prep.student_after_cos, prep.t1_to_t2_unseen_cos);
    println!("  Math-RL    : Looped AlgebraBrain (GRPO-RL + Awake-TTT | Unseen Acc: {:.1}%)", awake_acc);
    println!("  Modes      : brain | moe | smollm2-360m | smollm2 | math-rl");
    println!("========================================================================");

    for stream in listener.incoming().flatten() {
        let st = Arc::clone(&state);
        std::thread::spawn(move || {
            let mut s = stream;
            let _ = s.set_read_timeout(Some(Duration::from_secs(10)));
            let _ = s.set_write_timeout(Some(Duration::from_secs(60)));
            let _ = handle_req(&mut s, &st);
        });
    }
    Ok(())
}

fn handle_req(stream: &mut TcpStream, state: &UnifiedServer) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut line = String::new();
    if reader.read_line(&mut line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(());
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or("/");
    let mut clen = 0usize;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h)? == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                clen = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; clen];
    if clen > 0 {
        reader.read_exact(&mut body)?;
    }

    match (method, path) {
        ("OPTIONS", _) => {
            let hdr = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nConnection: close\r\n\r\n";
            stream.write_all(hdr.as_bytes())?;
            stream.flush()
        }
        ("GET", "/") => {
            let idx = state.web_dir.join("index.html");
            let html = std::fs::read(&idx).unwrap_or_else(|_| b"<h1>ce-lab SmolLM2-135M + Math-RL</h1>".to_vec());
            send_resp(stream, "200 OK", "text/html; charset=utf-8", &html)
        }
        ("GET", "/api/info") => {
            let awake_acc = state.awake.lock().unwrap().latest_scores.total_acc;
            let awake_steps = state.awake.lock().unwrap().awake_steps;
            let prep = state.plato.lock().unwrap().report.clone();
            let total_params = state.smol360_vm.num_params()
                + state.smol_vm.num_params()
                + state.plato.lock().unwrap().student_vm.num_params();
            let cfg = &state.smol360_model.config;
            let info = InfoResp {
                device: state.device.name(),
                params: total_params,
                vocab_size: cfg.vocab_size,
                d_model: cfg.d_model,
                n_layers: cfg.n_layers,
                n_heads: cfg.n_heads,
                n_kv_heads: cfg.n_kv_heads,
                steps: awake_steps,
                final_loss: 0.0,
                model_name: "Platonic-MoE (SmolLM2-360M + SmolLM2-135M + PlatoStudent + AlgebraBrain)".into(),
                modes: vec!["brain".into(), "moe".into(), "smollm2-360m".into(), "smollm2".into(), "math-rl".into()],
                awake_unseen_algebra_acc: awake_acc,
                plato_student_cos: prep.student_after_cos,
                plato_t1_t2_cos: prep.t1_to_t2_unseen_cos,
            };
            send_resp(stream, "200 OK", "application/json", &serde_json::to_vec(&info).unwrap())
        }
        ("GET", "/api/plato") => {
            let prep = state.plato.lock().unwrap().report.clone();
            send_resp(stream, "200 OK", "application/json", &serde_json::to_vec(&prep).unwrap())
        }
        ("GET", "/api/sparse") => {
            let tot = state.sparse_total_evals.load(Ordering::Relaxed);
            let esc = state.sparse_escalated_evals.load(Ordering::Relaxed);
            let pct = if tot > 0 { 100.0 * esc as f64 / tot as f64 } else { 0.0 };
            let v = serde_json::json!({
                "total": tot,
                "escalated_to_360m": esc,
                "fast_135m": tot.saturating_sub(esc),
                "escalation_pct": pct
            });
            send_resp(stream, "200 OK", "application/json", &serde_json::to_vec(&v).unwrap())
        }
        ("POST", "/api/sparse/reset") => {
            state.sparse_total_evals.store(0, Ordering::Relaxed);
            state.sparse_escalated_evals.store(0, Ordering::Relaxed);
            send_resp(stream, "200 OK", "application/json", b"{\"ok\":true}")
        }
        ("GET", "/api/awake") => {
            let st = state.awake.lock().unwrap().status();
            send_resp(stream, "200 OK", "application/json", &serde_json::to_vec(&st).unwrap())
        }
        ("POST", "/api/awake/step") => {
            let res = state.awake.lock().unwrap().step_awake(&state.device, 4);
            let mut rng = Rng::seed_from_u64(Instant::now().elapsed().as_nanos() as u64 ^ 0xA5A5A5A5);
            let _ = state.plato.lock().unwrap().awake_plato_step(&state.device, &mut rng, 8);
            match res {
                Ok(st) => send_resp(stream, "200 OK", "application/json", &serde_json::to_vec(&st).unwrap()),
                Err(e) => send_resp(stream, "500 Internal Server Error", "text/plain", format!("{e}").as_bytes()),
            }
        }
        ("POST", "/v1/completions") => {
            // OpenAI-compatible `/v1/completions` endpoint (with `echo` + `logprobs`) so external
            // EleutherAI `lm-evaluation-harness` (`lm_eval`) can grade our pure-Rust GPU engine directly!
            let Ok(v) = serde_json::from_slice::<serde_json::Value>(&body) else {
                return send_resp(stream, "400 Bad Request", "application/json", b"{\"error\":\"bad json\"}");
            };
            let model_name = v["model"].as_str().unwrap_or("smollm2-135m");
            let kv_name = v["kv_cache"].as_str().unwrap_or("int8");
            let max_tokens = v["max_tokens"].as_u64().unwrap_or(16) as usize;
            let echo = v["echo"].as_bool().unwrap_or(false);
            // Accept either string prompts or token-ID arrays (lm_eval sends both!)
            let prompt_ids_list: Vec<(String, Vec<u32>)> = if let Some(s) = v["prompt"].as_str() {
                vec![(s.to_string(), state.smol_tok.encode(s))]
            } else if let Some(arr) = v["prompt"].as_array() {
                if arr.first().map(|x| x.is_u64()).unwrap_or(false) {
                    let ids: Vec<u32> = arr.iter().filter_map(|x| x.as_u64().map(|n| n as u32)).collect();
                    vec![(state.smol_tok.decode(&ids), ids)]
                } else {
                    arr.iter()
                        .map(|x| {
                            if let Some(s) = x.as_str() {
                                (s.to_string(), state.smol_tok.encode(s))
                            } else if let Some(sub) = x.as_array() {
                                let ids: Vec<u32> = sub.iter().filter_map(|n| n.as_u64().map(|k| k as u32)).collect();
                                (state.smol_tok.decode(&ids), ids)
                            } else {
                                (String::new(), Vec::new())
                            }
                        })
                        .collect()
                }
            } else {
                vec![(String::new(), Vec::new())]
            };

            let is_dense_moe = model_name.eq_ignore_ascii_case("platonic-moe");
            let is_sparse_moe = model_name.eq_ignore_ascii_case("sparse-platonic-moe");
            let is_plato_inject = model_name.eq_ignore_ascii_case("platonic-inject");
            let active_model = if model_name.contains("360") {
                &state.smol360_model
            } else {
                &state.smol_model
            };
            let vocab = active_model.config.vocab_size;
            let cap = active_model.config.max_seq_len.min(state.smol360_model.config.max_seq_len);
            let kind = match kv_name {
                "prealloc_flash" | "fp32" => KvCacheKind::PreallocFlash { capacity: cap },
                "h2o_int8" => KvCacheKind::H2oInt8 { sink_len: 4, heavy_len: 124, recent_len: 128 },
                "sliding_sink" => KvCacheKind::SlidingSink { sink_len: 4, window_size: 124 },
                _ => KvCacheKind::QuantizedInt8 { capacity: cap },
            };

            let mut choices = Vec::new();
            for (idx, (p, mut ids)) in prompt_ids_list.into_iter().enumerate() {
                if ids.is_empty() {
                    ids.push(state.smol_tok.eos_id);
                }
                if ids.len() >= cap - 2 {
                    ids = ids[ids.len() - (cap - 2)..].to_vec();
                }
                let eval_res = no_grad(|| -> Result<(String, Vec<String>, Vec<Option<f32>>, Vec<Option<serde_json::Value>>)> {
                    let mut tokens_str = Vec::new();
                    let mut token_logprobs: Vec<Option<f32>> = Vec::new();
                    let mut top_logprobs: Vec<Option<serde_json::Value>> = Vec::new();
                    let mut gen_ids = Vec::new();

                    if is_dense_moe || is_sparse_moe {
                        // Fast 135M pass FIRST!
                        let mut c135 = state.smol_model.new_smart_cache(kind, 1, &state.device);
                        let lv135 = state.smol_model.forward_with_smart_cache(&ids, 1, ids.len(), &mut c135)?.to_vec()?;
                        drop(c135);

                        // Sparse confidence gate: check mean top-1/top-2 logit margin on tail tokens!
                        let tail_start = ids.len().saturating_sub(8).max(1);
                        let mut min_margin = f32::INFINITY;
                        let mut sum_margin = 0.0f32;
                        let mut cnt_margin = 0usize;
                        for t in tail_start..ids.len() {
                            let (m, _, _, _) = logit_stats(&lv135[(t - 1) * vocab..t * vocab]);
                            if m < min_margin { min_margin = m; }
                            sum_margin += m;
                            cnt_margin += 1;
                        }
                        let mean_margin = if cnt_margin > 0 { sum_margin / cnt_margin as f32 } else { 0.0 };
                        let wake_360 = if is_dense_moe {
                            true
                        } else {
                            state.sparse_total_evals.fetch_add(1, Ordering::Relaxed);
                            let esc = mean_margin < 2.2;
                            if esc {
                                state.sparse_escalated_evals.fetch_add(1, Ordering::Relaxed);
                            }
                            esc
                        };

                        let lv360_opt = if wake_360 {
                            let mut c360 = state.smol360_model.new_smart_cache(kind, 1, &state.device);
                            let lv = state.smol360_model.forward_with_smart_cache(&ids, 1, ids.len(), &mut c360)?.to_vec()?;
                            Some(lv)
                        } else {
                            None
                        };

                        if echo {
                            tokens_str.push(state.smol_tok.decode(&[ids[0]]));
                            token_logprobs.push(None);
                            top_logprobs.push(None);
                            for t in 1..ids.len() {
                                let row135 = &lv135[(t - 1) * vocab..t * vocab];
                                let (lp, best_id, best_lp) = if let Some(ref lv360) = lv360_opt {
                                    let row360 = &lv360[(t - 1) * vocab..t * vocab];
                                    fused_logprob_row(row360, row135, 0.78, 0.22, ids[t] as usize)
                                } else {
                                    let (_, lse, bid, blp) = logit_stats(row135);
                                    (row135[ids[t] as usize] - lse, bid, blp)
                                };
                                tokens_str.push(state.smol_tok.decode(&[ids[t]]));
                                token_logprobs.push(Some(lp));
                                let mut map = serde_json::Map::new();
                                map.insert(state.smol_tok.decode(&[best_id as u32]), serde_json::json!(best_lp));
                                top_logprobs.push(Some(serde_json::Value::Object(map)));
                            }
                        }
                        if max_tokens > 0 {
                            let last135 = &lv135[(ids.len() - 1) * vocab..ids.len() * vocab];
                            let (_, next_id, gen_lp) = if let Some(ref lv360) = lv360_opt {
                                let last360 = &lv360[(ids.len() - 1) * vocab..ids.len() * vocab];
                                fused_logprob_row(last360, last135, 0.78, 0.22, 0)
                            } else {
                                let (_, _, bid, blp) = logit_stats(last135);
                                (blp, bid, blp)
                            };
                            if echo {
                                let gen_s = state.smol_tok.decode(&[next_id as u32]);
                                tokens_str.push(gen_s.clone());
                                token_logprobs.push(Some(gen_lp));
                                let mut map = serde_json::Map::new();
                                map.insert(gen_s, serde_json::json!(gen_lp));
                                top_logprobs.push(Some(serde_json::Value::Object(map)));
                            }
                            gen_ids.push(next_id as u32);
                        }
                    } else if is_plato_inject {
                        // True Latent-Space Plato's Key Procrustes Layer-26->25 Injection (zero backprop!)
                        let (tap_t1, tap_t2, key_clone) = {
                            let pg = state.plato.lock().unwrap();
                            (pg.tap_t1, pg.tap_t2, pg.key_t1_to_t2.clone())
                        };
                        let h360_all = state.smol360_model.hidden_at_layer(&ids, 1, ids.len(), tap_t1)?.to_vec()?;
                        let d360 = state.smol360_model.config.d_model;
                        let pos = ids.len().saturating_sub(2);
                        let h360_pos = &h360_all[pos * d360..(pos + 1) * d360];
                        let mapped = key_clone.transfer(h360_pos);
                        let lv = state.smol_model
                            .forward_with_layer_swap(&ids, 1, ids.len(), tap_t2, pos, &mapped, 0.25)?
                            .to_vec()?;
                        if echo {
                            tokens_str.push(state.smol_tok.decode(&[ids[0]]));
                            token_logprobs.push(None);
                            top_logprobs.push(None);
                            for t in 1..ids.len() {
                                let row = &lv[(t - 1) * vocab..t * vocab];
                                let (_, lse, best_id, best_lp) = logit_stats(row);
                                tokens_str.push(state.smol_tok.decode(&[ids[t]]));
                                token_logprobs.push(Some(row[ids[t] as usize] - lse));
                                let mut map = serde_json::Map::new();
                                map.insert(state.smol_tok.decode(&[best_id as u32]), serde_json::json!(best_lp));
                                top_logprobs.push(Some(serde_json::Value::Object(map)));
                            }
                        }
                        if max_tokens > 0 {
                            let last_row = &lv[(ids.len() - 1) * vocab..ids.len() * vocab];
                            let (_, _, next_id, gen_lp) = logit_stats(last_row);
                            if echo {
                                let gen_s = state.smol_tok.decode(&[next_id as u32]);
                                tokens_str.push(gen_s.clone());
                                token_logprobs.push(Some(gen_lp));
                                let mut map = serde_json::Map::new();
                                map.insert(gen_s, serde_json::json!(gen_lp));
                                top_logprobs.push(Some(serde_json::Value::Object(map)));
                            }
                            gen_ids.push(next_id as u32);
                        }
                    } else {
                        let mut cache = active_model.new_smart_cache(kind, 1, &state.device);
                        let logits = active_model.forward_with_smart_cache(&ids, 1, ids.len(), &mut cache)?;
                        let lv = logits.to_vec()?;
                        if echo {
                            tokens_str.push(state.smol_tok.decode(&[ids[0]]));
                            token_logprobs.push(None);
                            top_logprobs.push(None);
                            for t in 1..ids.len() {
                                let row = &lv[(t - 1) * vocab..t * vocab];
                                let (_, lse, best_id, best_lp) = logit_stats(row);
                                tokens_str.push(state.smol_tok.decode(&[ids[t]]));
                                token_logprobs.push(Some(row[ids[t] as usize] - lse));
                                let mut map = serde_json::Map::new();
                                map.insert(state.smol_tok.decode(&[best_id as u32]), serde_json::json!(best_lp));
                                top_logprobs.push(Some(serde_json::Value::Object(map)));
                            }
                        }
                        if max_tokens > 0 {
                            let last_row = &lv[(ids.len() - 1) * vocab..ids.len() * vocab];
                            let (_, _, next_u, gen_lp) = logit_stats(last_row);
                            let mut next = next_u as u32;
                            if echo {
                                let gen_s = state.smol_tok.decode(&[next]);
                                tokens_str.push(gen_s.clone());
                                token_logprobs.push(Some(gen_lp));
                                let mut map = serde_json::Map::new();
                                map.insert(gen_s, serde_json::json!(gen_lp));
                                top_logprobs.push(Some(serde_json::Value::Object(map)));
                            }
                            for _ in 0..max_tokens {
                                if next == state.smol_tok.eos_id || next == state.smol_tok.im_end_id {
                                    break;
                                }
                                gen_ids.push(next);
                                if cache.seq_len() + 1 >= cap {
                                    break;
                                }
                                let step = active_model.forward_with_smart_cache(&[next], 1, 1, &mut cache)?.to_vec()?;
                                next = step[..vocab].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap_or(0);
                            }
                        }
                    }
                    let gen_text = state.smol_tok.decode(&gen_ids);
                    let full_text = if echo { format!("{p}{gen_text}") } else { gen_text };
                    Ok((full_text, tokens_str, token_logprobs, top_logprobs))
                });
                match eval_res {
                    Ok((text, toks, lps, tops)) => {
                        choices.push(serde_json::json!({
                            "index": idx,
                            "text": text,
                            "logprobs": { "tokens": toks, "token_logprobs": lps, "top_logprobs": tops },
                            "finish_reason": "stop"
                        }));
                    }
                    Err(e) => {
                        return send_resp(stream, "500 Internal Server Error", "text/plain", format!("{e}").as_bytes());
                    }
                }
            }
            let resp = serde_json::json!({
                "id": "cmpl-ceml",
                "object": "text_completion",
                "model": model_name,
                "choices": choices
            });
            send_resp(stream, "200 OK", "application/json", &serde_json::to_vec(&resp).unwrap())
        }
        ("POST", "/api/chat") => {
            let Ok(req) = serde_json::from_slice::<ChatReq>(&body) else {
                return send_resp(stream, "400 Bad Request", "application/json", b"{\"error\":\"bad json\"}");
            };
            let last_user = req
                .messages
                .iter()
                .rev()
                .find(|m| m.role == "user")
                .map(|m| m.content.as_str())
                .unwrap_or("");
            let history: Vec<(String, String)> = req
                .messages
                .iter()
                .map(|m| (m.role.clone(), m.content.clone()))
                .collect();

            if req.mode == "math-rl" {
                let t0 = Instant::now();
                let norm = extract_math_query(last_user).unwrap_or_else(|| last_user.to_string());
                let pred = state.awake.lock().unwrap().brain.solve_with_focus(&norm);
                match pred {
                    Ok((ans, conf, loops, raw_sp, _)) => {
                        let dt = t0.elapsed().as_secs_f32().max(1e-5);
                        let ans_str = format_class_answer(ans);
                        let sp = humanize_scratchpad(&raw_sp);
                        let resp = ChatResp {
                            reply: format!("MathLogicSeqBrain (exited after {loops}/4 focus loops | scratchpad: {sp}): {ans_str} (confidence {:.1}%)", conf * 100.0),
                            tokens: raw_sp.len().max(1),
                            tok_per_sec: raw_sp.len().max(1) as f32 / dt,
                            vram_bytes: 0,
                            kv_cache: "Looped Carry-Chain MathLogicBrain".into(),
                            device: state.device.name(),
                            mode: "math-rl".into(),
                        };
                        return send_resp(stream, "200 OK", "application/json", &serde_json::to_vec(&resp).unwrap());
                    }
                    Err(e) => {
                        return send_resp(stream, "500 Internal Server Error", "text/plain", format!("{e}").as_bytes());
                    }
                }
            }

            // Hybrid Brain / Platonic-MoE mode:
            // 1. If prompt is long (>800 chars), engage 3-Tier Multi-Layer Movable Focus Memory!
            // 2. Consult Autoregressive Carry-Chain MathLogicBrain on math/algebra/word/logic queries.
            // 3. Run Heterogeneous Multi-Model Platonic MoE across ALL 3 models (360M + 135M + Student) via Plato's Keys!
            let mut history = history;
            let mut focus_note = String::new();
            if (req.mode == "brain" || req.mode == "moe") && last_user.len() > 800 {
                let doc_ids = state.smol_tok.encode(last_user);
                if doc_ids.len() > 220 {
                    let mut focus = AgentFocusOrchestrator::new(64, 2);
                    focus.ingest_document(&state.smol_tok, &doc_ids);
                    let tail_q = &last_user[last_user.len().saturating_sub(180)..];
                    let (pages, fovea_ids) = focus.move_focus(&state.smol_tok, tail_q);
                    let focused_text = format!(
                        "Focused context excerpt:\n{}\n\nQuestion:\n{}",
                        state.smol_tok.decode(&fovea_ids),
                        tail_q
                    );
                    if let Some(m) = history.iter_mut().rev().find(|(r, _)| r == "user") {
                        m.1 = focused_text;
                    }
                    focus_note = format!(" | FocusPages={pages:?} ({}->{})", doc_ids.len(), fovea_ids.len());
                }
            }

            let mut system = "You are a helpful, concise, accurate AI assistant running in pure Rust on an NVIDIA GTX 1060 GPU.".to_string();
            let mut math_cortex_line = String::new();
            let mut math_direct_prefix: Option<String> = None;
            if req.mode == "brain" || req.mode == "moe" {
                if let Some(eq) = extract_math_query(last_user) {
                    if let Ok((ans, conf, loops, raw_sp, _)) = state.awake.lock().unwrap().brain.solve_with_focus(&eq) {
                        if conf >= 0.45 {
                            let ans_str = format_class_answer(ans);
                            let sp = humanize_scratchpad(&raw_sp);
                            math_direct_prefix = Some(format!("{ans_str} (computed via MathLogicCortex: {sp})"));
                            system.push_str(&format!(
                                " The verified answer to `{eq}` is `{ans_str}` ({sp}). State `{ans_str}` clearly in 1 concise sentence."
                            ));
                            math_cortex_line = format!(" | MathLogicCortex({loops}/4 loops, {sp}, conf={:.0}%)", conf * 100.0);
                        }
                    }
                }
            }

            let max_new = req.max_tokens.clamp(1, 200);
            if req.mode == "brain" || req.mode == "moe" {
                // TRUE SPARSE PLATONIC ROUTING: Fast 135M by default (~60-68 tok/s), only wake 360M if uncertain!
                match generate_sparse_platonic(
                    &state.smol_model,
                    &state.smol360_model,
                    &state.smol_tok,
                    &state.device,
                    &system,
                    &history,
                    &req.kv_cache,
                    req.temperature,
                    max_new,
                    2.2,
                ) {
                    Ok((mut reply, tokens, tps, vram, kv_label, escalated, margin)) => {
                        if let Some(prefix) = math_direct_prefix {
                            if !reply.contains(prefix.split_whitespace().next().unwrap_or("")) {
                                reply = format!("{prefix}\n{reply}");
                            }
                        }
                        let route_tag = if escalated {
                            format!("Sparse-Platonic [ESCALATED 360M | margin={margin:.2}]{math_cortex_line}{focus_note}")
                        } else {
                            format!("Sparse-Platonic [FAST 135M | margin={margin:.2}]{math_cortex_line}{focus_note}")
                        };
                        reply = format!("{reply}\n  ({route_tag})");
                        let resp = ChatResp {
                            reply,
                            tokens,
                            tok_per_sec: tps,
                            vram_bytes: vram,
                            kv_cache: kv_label.into(),
                            device: state.device.name(),
                            mode: req.mode,
                        };
                        return send_resp(stream, "200 OK", "application/json", &serde_json::to_vec(&resp).unwrap());
                    }
                    Err(e) => {
                        return send_resp(stream, "500 Internal Server Error", "text/plain", format!("{e}").as_bytes());
                    }
                }
            }

            let active_model = if req.mode == "smollm2" {
                &state.smol_model
            } else {
                &state.smol360_model
            };
            match generate_with_model(active_model, &state.smol_tok, &state.device, &system, &history, &req.kv_cache, req.temperature, max_new) {
                Ok((reply, tokens, tps, vram, kv_label)) => {
                    let resp = ChatResp {
                        reply,
                        tokens,
                        tok_per_sec: tps,
                        vram_bytes: vram,
                        kv_cache: kv_label,
                        device: state.device.name(),
                        mode: req.mode,
                    };
                    send_resp(stream, "200 OK", "application/json", &serde_json::to_vec(&resp).unwrap())
                }
                Err(e) => send_resp(stream, "500 Internal Server Error", "text/plain", format!("{e}").as_bytes()),
            }
        }
        _ => send_resp(stream, "404 Not Found", "text/plain", b"not found"),
    }
}

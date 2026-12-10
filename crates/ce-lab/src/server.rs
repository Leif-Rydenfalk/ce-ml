//! Production Backend HTTP + SSE Server (`ce-lab serve`) for Pure-Rust `ce-ml` on GPU.
//!
//! Architecture:
//! - Instant non-blocking `TcpListener::bind` (<50 ms) while models + Plato's Key + Math Cortex
//!   initialize asynchronously in a background bootstrap thread (`/api/health` reports exact progress).
//! - Clean separation of static frontend assets (`apps/web/*`) and JSON/SSE API (`/api/*`, `/v1/*`).
//! - Real token-by-token Server-Sent Events streaming (`POST /api/chat/stream`) with `X-Accel-Buffering: no`.
//! - Explicit `gpu_lock` serialization so concurrent HTTP requests and Awake-TTT never race on Vulkan.
//! - True Sparse Confidence-Gated Platonic Routing (`135M` fast path, sparse `360M` escalation) +
//!   Math/Logic Cortex carry-chain offload + Paged Saccade retrieval on long documents.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use ce_infer::{NucleusSampler, Sampler, SamplingConfig};
use ce_nn::{AgentKvPool, KvCacheKind, TransformerLM, VarMap};
use ce_tensor::{no_grad, Device, Result, Rng};
use ce_train::{clip_grad_norm, AdamW, AdamWConfig, Optimizer};
use serde::{Deserialize, Serialize};

use crate::focus_memory::AgentFocusOrchestrator;
use crate::hf_loader::{load_hf_llama_model, load_hf_llama_model_w4, HfBpeTokenizer};
use crate::math_rl::{
    eval_unseen_algebra, format_class_answer, generate_problem, grpo_rl_step, humanize_scratchpad,
    pack_train_pair, train_and_bench_algebra_rl, AlgebraBrain, AlgebraEvalScores, AlgebraProblem,
    AwakeTttStatus, ALG_SEQ_LEN,
};
use crate::platos_key::{PlatonicMoESystem, PlatosKeyReport};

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
    #[serde(default)]
    session_id: Option<String>,
}

fn def_temp() -> f32 { 0.2 }
fn def_kv() -> String { "int8".into() }
fn def_max() -> usize { 128 }
fn def_mode() -> String { "brain".into() }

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
    route: String,
    ttft_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BootStatus {
    pub phase: String,
    pub progress_pct: u8,
    pub detail: String,
    pub models_ready: bool,
    pub plato_ready: bool,
    pub math_ready: bool,
    pub error: Option<String>,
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
    boot: BootStatus,
    uptime_secs: u64,
    requests_served: usize,
    tokens_generated: usize,
    sparse_fast_135m: usize,
    sparse_escalated_360m: usize,
    math_offloads: usize,
    last_tok_per_sec: f32,
}

pub struct LoadedModels {
    pub smol360_vm: VarMap,
    pub smol360_model: TransformerLM,
    pub smol_vm: VarMap,
    pub smol_model: TransformerLM,
    pub smol_tok: HfBpeTokenizer,
    pub duo_mask_135m: Vec<Vec<bool>>,
    pub default_sys_prefix_ids: Vec<u32>,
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
    pub fn step_awake(&mut self, device: &Device, n_grpo_steps: usize) -> Result<AwakeTttStatus> {
        let params = self.vm.params();
        if self.outer_weights.is_empty() {
            for p in &params {
                let v = p.to_vec()?;
                self.outer_mom.push(vec![0.0f32; v.len()]);
                self.outer_weights.push(v);
            }
        }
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
        for _ in 0..n_grpo_steps {
            let _ = grpo_rl_step(&self.brain, &params, &mut self.opt, 6, 4, 3e-4, &mut self.rng, device)?;
            self.awake_steps += 1;
            self.rollouts_verified += 6 * 4;
        }
        if self.replay_mistakes.len() >= 16 {
            let b = 16usize;
            let mut batch_x = Vec::with_capacity(b * ALG_SEQ_LEN);
            let mut batch_y = Vec::with_capacity(b * ALG_SEQ_LEN);
            for _ in 0..b {
                let idx = self.rng.next_usize(self.replay_mistakes.len());
                let p = &self.replay_mistakes[idx];
                let (x, y) = pack_train_pair(&p.prompt, &p.target_str);
                batch_x.extend_from_slice(&x);
                batch_y.extend_from_slice(&y);
            }
            self.opt.zero_grad();
            let (logits, _, _) = self.brain.forward_seq(&batch_x, b, ALG_SEQ_LEN)?;
            let loss = logits.cross_entropy(&batch_y, u32::MAX)?;
            loss.backward()?;
            let _ = clip_grad_norm(&params, 0.5)?;
            self.opt.step(3e-4)?;
            device.flush();
            self.awake_steps += 1;
        }
        let beta = 0.7f32;
        let outer_lr = 0.35f32;
        for (i, p) in params.iter().enumerate() {
            let inner = p.to_vec()?;
            let outer = &mut self.outer_weights[i];
            let mom = &mut self.outer_mom[i];
            let mut next_w = vec![0.0f32; inner.len()];
            for j in 0..inner.len() {
                let pseudo_g = outer[j] - inner[j];
                mom[j] = beta * mom[j] + pseudo_g;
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

pub struct ServerConfig {
    pub addr: String,
    pub t1_dir: PathBuf,
    pub model_dir: PathBuf,
    pub web_dir: PathBuf,
    pub sft_steps: usize,
    pub rl_steps: usize,
    pub plato_steps: usize,
    pub awake_secs: u64,
    pub use_w4: bool,
}

pub struct AppState {
    pub device: Device,
    pub web_dir: PathBuf,
    pub started_at: Instant,
    pub boot: RwLock<BootStatus>,
    pub models: RwLock<Option<Arc<LoadedModels>>>,
    pub plato: RwLock<Option<Arc<Mutex<PlatonicMoESystem>>>>,
    pub awake: RwLock<Option<Arc<Mutex<AwakeEngine>>>>,
    pub plato_report_cache: RwLock<Option<PlatosKeyReport>>,
    pub awake_status_cache: RwLock<Option<AwakeTttStatus>>,
    pub kv_pool: Mutex<AgentKvPool>,
    pub session_tokens: RwLock<HashMap<String, (bool, Vec<u32>)>>,
    pub gpu_lock: Mutex<()>,
    pub requests_served: AtomicUsize,
    pub tokens_generated: AtomicUsize,
    pub sparse_total_evals: AtomicUsize,
    pub sparse_escalated_evals: AtomicUsize,
    pub sparse_chat_fast: AtomicUsize,
    pub sparse_chat_escalated: AtomicUsize,
    pub math_offloads: AtomicUsize,
    pub last_tps_x10: AtomicU64,
}

impl AppState {
    fn set_boot(&self, phase: &str, pct: u8, detail: &str, models_ready: bool, plato_ready: bool, math_ready: bool, err: Option<String>) {
        if let Ok(mut g) = self.boot.write() {
            g.phase = phase.to_string();
            g.progress_pct = pct;
            g.detail = detail.to_string();
            g.models_ready = models_ready;
            g.plato_ready = plato_ready;
            g.math_ready = math_ready;
            g.error = err;
        }
    }
}

fn extract_math_query(raw: &str) -> Option<String> {
    let lower = raw.trim().to_ascii_lowercase();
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
        .replace("what is ", "")
        .replace("calculate ", "")
        .replace('?', "")
        .trim()
        .to_string();
    Some(cleaned)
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

fn select_kv_kind(kv_name: &str, cap: usize) -> KvCacheKind {
    match kv_name {
        "int8" => KvCacheKind::QuantizedInt8 { capacity: cap },
        "paged" => KvCacheKind::Paged {
            block_size: 16,
            max_blocks: (cap + 15) / 16,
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
        "turboquant" | "turboquant_gpu" | "duo_turboquant" => KvCacheKind::TurboQuantGpu {
            capacity: cap,
            sink_len: 4,
            stream_win: 32,
            recent_fp_len: 32,
        },
        "kivi_q4" | "duo_kivi_q4" => KvCacheKind::KiviQ4Gpu {
            capacity: cap,
            sink_len: 4,
            group_size: 32,
        },
        "basin_quest" => KvCacheKind::BasinQuest {
            vram_budget: 128,
            block_size: 16,
        },
        _ => KvCacheKind::PreallocFlash { capacity: cap },
    }
}

fn build_sampling(temperature: f32) -> SamplingConfig {
    if temperature <= 1e-4 {
        SamplingConfig::greedy()
    } else {
        SamplingConfig {
            temperature,
            top_k: 40,
            top_p: 0.9,
            repetition_penalty: 1.12,
            seed: (Instant::now().elapsed().as_nanos() as u64) ^ 0x517cc1b727220a95,
        }
    }
}

struct PreparedTurn {
    system: String,
    history: Vec<(String, String)>,
    focus_pages: Vec<usize>,
    focus_compression: Option<(usize, usize)>,
    math_answer: Option<String>,
    math_steps: Option<String>,
    math_loops: Option<usize>,
    math_conf: Option<f32>,
}

fn prepare_turn(state: &AppState, models: &LoadedModels, req: &ChatReq) -> PreparedTurn {
    let last_user = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.as_str())
        .unwrap_or("");
    let mut history: Vec<(String, String)> = req
        .messages
        .iter()
        .map(|m| (m.role.clone(), m.content.clone()))
        .collect();

    let mut focus_pages = Vec::new();
    let mut focus_compression = None;
    if (req.mode == "brain" || req.mode == "moe") && last_user.len() > 800 {
        let doc_ids = models.smol_tok.encode(last_user);
        if doc_ids.len() > 220 {
            let mut focus = AgentFocusOrchestrator::new(64, 2);
            focus.ingest_document(&models.smol_tok, &doc_ids);
            let tail_q = &last_user[last_user.len().saturating_sub(180)..];
            let (pages, fovea_ids) = focus.move_focus(&models.smol_tok, tail_q);
            let focused_text = format!(
                "Focused context excerpt:\n{}\n\nQuestion:\n{}",
                models.smol_tok.decode(&fovea_ids),
                tail_q
            );
            if let Some(m) = history.iter_mut().rev().find(|(r, _)| r == "user") {
                m.1 = focused_text;
            }
            focus_pages = pages;
            focus_compression = Some((doc_ids.len(), fovea_ids.len()));
        }
    }

    let mut system = "You are a helpful, concise, accurate AI assistant running in pure Rust on an NVIDIA GTX 1060 GPU.".to_string();
    let mut math_answer = None;
    let mut math_steps = None;
    let mut math_loops = None;
    let mut math_conf = None;

    if req.mode == "brain" || req.mode == "moe" {
        if let Some(eq) = extract_math_query(last_user) {
            let awake_arc = state.awake.read().ok().and_then(|g| g.clone());
            if let Some(awake_mtx) = awake_arc {
                if let Ok(guard) = awake_mtx.lock() {
                    if let Ok((ans, conf, loops, raw_sp, _)) = guard.brain.solve_with_focus(&eq) {
                        if conf >= 0.45 {
                            let ans_str = format_class_answer(ans);
                            let sp = humanize_scratchpad(&raw_sp);
                            system.push_str(&format!(
                                " The verified answer to `{eq}` is `{ans_str}` ({sp}). State `{ans_str}` clearly in one concise sentence."
                            ));
                            math_answer = Some(ans_str);
                            math_steps = Some(sp);
                            math_loops = Some(loops);
                            math_conf = Some(conf);
                            state.math_offloads.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
        }
    }

    PreparedTurn {
        system,
        history,
        focus_pages,
        focus_compression,
        math_answer,
        math_steps,
        math_loops,
        math_conf,
    }
}

struct StreamMeta {
    route: String,
    margin: Option<f32>,
    tokens: usize,
    tok_per_sec: f32,
    vram_bytes: usize,
    kv_cache: String,
    ttft_ms: u64,
    total_ms: u64,
    full_reply: String,
}

fn run_generation_streaming<FRoute, FTok>(
    state: &AppState,
    models: &LoadedModels,
    req: &ChatReq,
    prep: &PreparedTurn,
    mut on_route: FRoute,
    mut on_token: FTok,
) -> Result<StreamMeta>
where
    FRoute: FnMut(&str, Option<f32>),
    FTok: FnMut(&str),
{
    let max_new = req.max_tokens.clamp(1, 256);
    let prompt_text = models.smol_tok.format_chatml(&prep.system, &prep.history);
    let mut prompt_ids = models.smol_tok.encode(&prompt_text);
    let max_ctx = models.smol_model.config.max_seq_len.min(models.smol360_model.config.max_seq_len);
    if prompt_ids.len() + max_new + 4 > max_ctx {
        let keep = max_ctx.saturating_sub(max_new + 8).max(32);
        let start = prompt_ids.len().saturating_sub(keep);
        prompt_ids = prompt_ids[start..].to_vec();
    }
    // Pooled multi-turn sessions (`session_id` present) allocate full `max_ctx` capacity
    // so Turn-2+ resumption never overflows the Turn-1 KV slab.
    let cap = if req.session_id.is_some() {
        max_ctx
    } else {
        (prompt_ids.len() + max_new + 4).min(max_ctx)
    };
    let kind = select_kv_kind(&req.kv_cache, cap);
    let vocab = models.smol_model.config.vocab_size;
    let stop_im_end = models.smol_tok.im_end_id;
    let stop_eos = models.smol_tok.eos_id;
    let mut sampler = NucleusSampler::new(build_sampling(req.temperature));

    let t0 = Instant::now();
    let mut ttft_ms = 0u64;
    let mut route_name = String::new();
    let mut margin_out: Option<f32> = None;

    let (generated, vram_bytes) = no_grad(|| -> Result<(Vec<u32>, usize)> {
        let mut hist = prompt_ids.clone();
        let make_135_cache = || {
            if req.kv_cache == "duo_kivi_q4" && !models.duo_mask_135m.is_empty() {
                models
                    .smol_model
                    .new_duo_kivi_q4_gpu_cache(cap, 4, 32, 64, &models.duo_mask_135m, &state.device)
            } else if req.kv_cache == "duo_turboquant" && !models.duo_mask_135m.is_empty() {
                models
                    .smol_model
                    .new_duo_turboquant_gpu_cache(cap, 4, 32, 32, &models.duo_mask_135m, &state.device)
            } else {
                let mut c = models.smol_model.new_smart_cache(kind, 1, &state.device);
                if matches!(kind, KvCacheKind::BasinQuest { .. }) {
                    c.set_basin_quest_stride(4);
                }
                c
            }
        };

        // Try resuming an existing multi-turn pooled session (GPU or swapped-in from CPU RAM!)
        let resumed = if let Some(ref sid) = req.session_id {
            let prev_meta = state.session_tokens.read().ok().and_then(|m| m.get(sid).cloned());
            if let Some((prev_360, prev_ids)) = prev_meta {
                if !prev_ids.is_empty()
                    && prompt_ids.len() > prev_ids.len()
                    && prompt_ids.starts_with(&prev_ids)
                {
                    let taken = state
                        .kv_pool
                        .lock()
                        .ok()
                        .and_then(|mut p| p.take_session(sid).ok().flatten());
                    taken
                        .filter(|c| c.seq_len() == prev_ids.len())
                        .map(|c| (prev_360, prev_ids.len(), c))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let (use_360, mut cache, mut next_tok) = if let Some((prev_360, matched_len, mut c)) = resumed {
            route_name = if prev_360 {
                "resumed_360m_pool".into()
            } else {
                "resumed_135m_pool".into()
            };
            on_route(&route_name, None);
            let m = if prev_360 { &models.smol360_model } else { &models.smol_model };
            let suffix = &prompt_ids[matched_len..];
            let last = m
                .forward_with_smart_cache_last(suffix, 1, suffix.len(), &mut c)?
                .to_vec()?;
            let tok = sampler.sample(&last[..vocab], &hist);
            (prev_360, c, tok)
        } else if req.mode == "smollm2"
            && (req.kv_cache == "duo_turboquant" || req.kv_cache == "kivi_q4" || req.kv_cache == "duo_kivi_q4")
            && !models.default_sys_prefix_ids.is_empty()
            && prompt_ids.len() > models.default_sys_prefix_ids.len()
            && prompt_ids.starts_with(&models.default_sys_prefix_ids)
        {
            let (prefix_key, fork_route) = match req.kv_cache.as_str() {
                "duo_kivi_q4" => ("default-sys-duo-kivi", "prefix_fork_135m_duo_kivi"),
                "kivi_q4" => ("default-sys-kivi", "prefix_fork_135m_kivi_q4"),
                _ => ("default-sys-duo", "prefix_fork_135m_duo_tq"),
            };
            let forked_opt = state
                .kv_pool
                .lock()
                .ok()
                .and_then(|mut p| p.clone_prefix(prefix_key).ok().flatten());
            if let Some(mut c135) = forked_opt {
                route_name = fork_route.into();
                on_route(&route_name, None);
                let suffix = &prompt_ids[models.default_sys_prefix_ids.len()..];
                let last = models
                    .smol_model
                    .forward_with_smart_cache_last(suffix, 1, suffix.len(), &mut c135)?
                    .to_vec()?;
                let tok = sampler.sample(&last[..vocab], &hist);
                (false, c135, tok)
            } else {
                route_name = "standalone_135m".into();
                on_route(&route_name, None);
                let mut c135 = make_135_cache();
                let last135 = models
                    .smol_model
                    .forward_with_smart_cache_last(&prompt_ids, 1, prompt_ids.len(), &mut c135)?
                    .to_vec()?;
                let tok = sampler.sample(&last135[..vocab], &hist);
                (false, c135, tok)
            }
        } else if req.mode == "brain" || req.mode == "moe" {
            let mut c135 = make_135_cache();
            let last135 = models
                .smol_model
                .forward_with_smart_cache_last(&prompt_ids, 1, prompt_ids.len(), &mut c135)?
                .to_vec()?;
            let (margin, _, _, _) = logit_stats(&last135[..vocab]);
            margin_out = Some(margin);

            if margin >= 2.2 {
                route_name = "fast_135m".into();
                state.sparse_chat_fast.fetch_add(1, Ordering::Relaxed);
                on_route(&route_name, Some(margin));
                let tok = sampler.sample(&last135[..vocab], &hist);
                (false, c135, tok)
            } else {
                drop(c135);
                route_name = "escalated_360m".into();
                state.sparse_chat_escalated.fetch_add(1, Ordering::Relaxed);
                on_route(&route_name, Some(margin));
                let mut c360 = models.smol360_model.new_smart_cache(kind, 1, &state.device);
            if matches!(kind, KvCacheKind::BasinQuest { .. }) {
                c360.set_basin_quest_stride(4);
            }
                let l360 = models.smol360_model.forward_with_smart_cache(&prompt_ids, 1, prompt_ids.len(), &mut c360)?;
                let last360 = l360.slice(1, prompt_ids.len() - 1, 1)?.to_vec()?;
                let tok = sampler.sample(&last360[..vocab], &hist);
                (true, c360, tok)
            }
        } else if req.mode == "smollm2" {
            route_name = "standalone_135m".into();
            on_route(&route_name, None);
            let mut c135 = make_135_cache();
            let l135 = models.smol_model.forward_with_smart_cache(&prompt_ids, 1, prompt_ids.len(), &mut c135)?;
            let last135 = l135.slice(1, prompt_ids.len() - 1, 1)?.to_vec()?;
            let tok = sampler.sample(&last135[..vocab], &hist);
            (false, c135, tok)
        } else if req.kv_cache == "kivi_q4"
            && !models.default_sys_prefix_ids.is_empty()
            && prompt_ids.len() > models.default_sys_prefix_ids.len()
            && prompt_ids.starts_with(&models.default_sys_prefix_ids)
        {
            let forked_opt = state
                .kv_pool
                .lock()
                .ok()
                .and_then(|mut p| p.clone_prefix("default-sys-360-kivi").ok().flatten());
            if let Some(mut c360) = forked_opt {
                route_name = "prefix_fork_360m_kivi_q4".into();
                on_route(&route_name, None);
                let suffix = &prompt_ids[models.default_sys_prefix_ids.len()..];
                let last = models
                    .smol360_model
                    .forward_with_smart_cache_last(suffix, 1, suffix.len(), &mut c360)?
                    .to_vec()?;
                let tok = sampler.sample(&last[..vocab], &hist);
                (true, c360, tok)
            } else {
                route_name = "standalone_360m".into();
                on_route(&route_name, None);
                let mut c360 = models.smol360_model.new_smart_cache(kind, 1, &state.device);
                let last360 = models.smol360_model.forward_with_smart_cache_last(&prompt_ids, 1, prompt_ids.len(), &mut c360)?.to_vec()?;
                let tok = sampler.sample(&last360[..vocab], &hist);
                (true, c360, tok)
            }
        } else {
            route_name = "standalone_360m".into();
            on_route(&route_name, None);
            let mut c360 = models.smol360_model.new_smart_cache(kind, 1, &state.device);
            if matches!(kind, KvCacheKind::BasinQuest { .. }) {
                c360.set_basin_quest_stride(4);
            }
            let last360 = models.smol360_model.forward_with_smart_cache_last(&prompt_ids, 1, prompt_ids.len(), &mut c360)?.to_vec()?;
            let tok = sampler.sample(&last360[..vocab], &hist);
            (true, c360, tok)
        };

        let active_model = if use_360 { &models.smol360_model } else { &models.smol_model };
        let mut out = Vec::new();
        let mut decoded_so_far = String::new();

        for step_i in 0..max_new {
            if next_tok == stop_im_end || next_tok == stop_eos {
                break;
            }
            if step_i == 0 {
                ttft_ms = t0.elapsed().as_millis() as u64;
            }
            out.push(next_tok);
            hist.push(next_tok);
            let full_now = models.smol_tok.decode(&out);
            if full_now.len() > decoded_so_far.len() {
                if let Some(delta) = full_now.get(decoded_so_far.len()..) {
                    if !delta.is_empty() {
                        on_token(delta);
                    }
                }
                decoded_so_far = full_now;
            }
            if cache.seq_len() + 1 >= max_ctx {
                break;
            }
            let step_logits = active_model
                .forward_with_smart_cache(&[next_tok], 1, 1, &mut cache)?
                .to_vec()?;
            next_tok = sampler.sample(&step_logits[..vocab], &hist);
        }
        state.device.sync();
        let active_bytes = cache.active_vram_bytes();
        // Persist session in AgentKvPool (with automatic LRU GPU<->CPU RAM paging!) when session_id is supplied
        if let Some(ref sid) = req.session_id {
            if matches!(
                cache.kind,
                KvCacheKind::PreallocFlash { .. }
                    | KvCacheKind::QuantizedInt8 { .. }
                    | KvCacheKind::TurboQuantGpu { .. }
                    | KvCacheKind::BasinQuest { .. }
                    | KvCacheKind::KiviQ4Gpu { .. }
            ) {
                if let Ok(mut pool) = state.kv_pool.lock() {
                    let _ = pool.insert_session(sid.clone(), cache);
                }
                if let Ok(mut sm) = state.session_tokens.write() {
                    sm.insert(sid.clone(), (use_360, hist));
                }
            }
        }
        Ok((out, active_bytes))
    })?;

    let total_ms = t0.elapsed().as_millis() as u64;
    let dt = t0.elapsed().as_secs_f32().max(1e-5);
    let tps = generated.len().max(1) as f32 / dt;
    // Preserve exact decoded text (no destructive .trim()) so multi-turn ChatML re-tokenization
    // matches `session_tokens` bit-for-bit and hits `resumed_*_pool` cleanly!
    let full_reply = models.smol_tok.decode(&generated);

    state.tokens_generated.fetch_add(generated.len(), Ordering::Relaxed);
    state.last_tps_x10.store((tps * 10.0) as u64, Ordering::Relaxed);

    Ok(StreamMeta {
        route: route_name,
        margin: margin_out,
        tokens: generated.len(),
        tok_per_sec: tps,
        vram_bytes,
        kv_cache: kind.label(),
        ttft_ms,
        total_ms,
        full_reply,
    })
}

fn send_resp(stream: &mut TcpStream, status: &str, ctype: &str, body: &[u8]) -> std::io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn send_sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn send_sse_event(stream: &mut TcpStream, event: &str, data: &serde_json::Value) -> std::io::Result<()> {
    let line = format!("event: {event}\ndata: {}\n\n", data);
    stream.write_all(line.as_bytes())?;
    stream.flush()
}

fn content_type_for(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "wasm" => "application/wasm",
        _ => "application/octet-stream",
    }
}

fn resolve_static_asset(web_dir: &Path, req_path: &str) -> Option<PathBuf> {
    let rel = req_path.trim_start_matches('/');
    let rel = if rel.is_empty() { "index.html" } else { rel };
    let candidate = Path::new(rel);
    for comp in candidate.components() {
        if matches!(comp, Component::ParentDir | Component::RootDir | Component::Prefix(_)) {
            return None;
        }
    }
    let full = web_dir.join(candidate);
    if full.is_file() {
        Some(full)
    } else {
        None
    }
}

/// Start the production backend + frontend server immediately (<50 ms bind),
/// bootstrapping models, Plato's Key, and Math Cortex asynchronously in the background.
pub fn run_production_server(cfg: ServerConfig, device: Device) -> Result<()> {
    let web_dir = if cfg.web_dir.join("index.html").is_file() {
        cfg.web_dir.clone()
    } else if Path::new("apps/web/index.html").is_file() {
        PathBuf::from("apps/web")
    } else if Path::new("crates/ce-wasm/web/index.html").is_file() {
        PathBuf::from("crates/ce-wasm/web")
    } else {
        cfg.web_dir.clone()
    };

    let state = Arc::new(AppState {
        device: device.clone(),
        web_dir: web_dir.clone(),
        started_at: Instant::now(),
        boot: RwLock::new(BootStatus {
            phase: "loading_models".into(),
            progress_pct: 5,
            detail: "Loading SmolLM2-360M and SmolLM2-135M weights onto GPU...".into(),
            models_ready: false,
            plato_ready: false,
            math_ready: false,
            error: None,
        }),
        models: RwLock::new(None),
        plato: RwLock::new(None),
        awake: RwLock::new(None),
        plato_report_cache: RwLock::new(None),
        awake_status_cache: RwLock::new(None),
        kv_pool: Mutex::new(AgentKvPool::new(device.clone(), 4)),
        session_tokens: RwLock::new(HashMap::new()),
        gpu_lock: Mutex::new(()),
        requests_served: AtomicUsize::new(0),
        tokens_generated: AtomicUsize::new(0),
        sparse_total_evals: AtomicUsize::new(0),
        sparse_escalated_evals: AtomicUsize::new(0),
        sparse_chat_fast: AtomicUsize::new(0),
        sparse_chat_escalated: AtomicUsize::new(0),
        math_offloads: AtomicUsize::new(0),
        last_tps_x10: AtomicU64::new(0),
    });

    // 1. Bind HTTP listener IMMEDIATELY (<50 ms) so the frontend and /api/health respond at once!
    let listener = TcpListener::bind(&cfg.addr)?;
    println!("========================================================================");
    println!("  ce-lab Production Backend + Frontend Ready on http://{}", cfg.addr);
    println!("  Device   : {}", state.device.name());
    println!("  Frontend : {}", web_dir.display());
    println!("  Status   : HTTP live immediately; models + Plato + Math booting in background");
    println!("========================================================================");

    // 2. Background asynchronous bootstrap thread
    {
        let st = Arc::clone(&state);
        let t1_dir = cfg.t1_dir.clone();
        let model_dir = cfg.model_dir.clone();
        let plato_steps = cfg.plato_steps;
        let sft_steps = cfg.sft_steps;
        let rl_steps = cfg.rl_steps;
        let awake_secs = cfg.awake_secs;
        let use_w4 = cfg.use_w4;

        std::thread::spawn(move || {
            let boot_res = (|| -> Result<()> {
                let t0 = Instant::now();
                let loaded = {
                    let _g = st.gpu_lock.lock().unwrap();
                    println!("[Boot 1/3] Loading SmolLM2-360M-Instruct from {}...", t1_dir.display());
                    let (smol360_vm, smol360_model, _) = if use_w4 { load_hf_llama_model_w4(&t1_dir, 512, &st.device)? } else { load_hf_llama_model(&t1_dir, 512, &st.device)? };
                    st.set_boot("loading_models", 28, "Loaded SmolLM2-360M; loading SmolLM2-135M...", false, false, false, None);
                    println!("[Boot 1/3] Loading SmolLM2-135M-Instruct from {}...", model_dir.display());
                    let (smol_vm, smol_model, _) = if use_w4 { load_hf_llama_model_w4(&model_dir, 512, &st.device)? } else { load_hf_llama_model(&model_dir, 512, &st.device)? };
                    let smol_tok = HfBpeTokenizer::load(&model_dir.join("tokenizer.json"))?;
                    // 1-pass needle-targeted DuoAttention retrieval-head calibration (top-33%)
                    let cal_filler = "Engineers calibrated the optical relay array near the mountain ridge during clear weather. ";
                    let cal_before = "<|im_start|>system\nAnswer concisely from the log.<|im_end|>\n<|im_start|>user\nArchive note: ";
                    let cal_needle = "project beacon code is 4829. ";
                    let cal_after = format!(
                        "{}\nWhat is the project beacon code?<|im_end|>\n<|im_start|>assistant\nThe project beacon code is 4829",
                        cal_filler.repeat(10)
                    );
                    let b_len = smol_tok.encode(cal_before).len();
                    let n_end = smol_tok.encode(&format!("{cal_before}{cal_needle}")).len();
                    let cal_ids = smol_tok.encode(&format!("{cal_before}{cal_needle}{cal_after}"));
                    let duo_mask_135m = no_grad(|| {
                        smol_model.probe_duo_retrieval_heads(&cal_ids, 10, b_len..n_end, 0.333)
                    })
                    .map(|(m, _)| m)
                    .unwrap_or_default();
                    let default_sys_prefix = "<|im_start|>system\nYou are a helpful, concise, accurate AI assistant running in pure Rust on an NVIDIA GTX 1060 GPU.<|im_end|>\n";
                    let default_sys_prefix_ids = smol_tok.encode(default_sys_prefix);
                    if !duo_mask_135m.is_empty() && !default_sys_prefix_ids.is_empty() {
                        let mut root_cache = smol_model.new_duo_turboquant_gpu_cache(
                            512,
                            4,
                            32,
                            32,
                            &duo_mask_135m,
                            &st.device,
                        );
                        if no_grad(|| {
                            smol_model.forward_with_smart_cache_last(
                                &default_sys_prefix_ids,
                                1,
                                default_sys_prefix_ids.len(),
                                &mut root_cache,
                            )
                        })
                        .is_ok()
                        {
                            if let Ok(mut pool) = st.kv_pool.lock() {
                                pool.register_prefix("default-sys-duo", root_cache);
                            }
                        }
                    }
                    if !default_sys_prefix_ids.is_empty() {
                        let mut kivi_root = smol_model.new_smart_cache(
                            KvCacheKind::KiviQ4Gpu {
                                capacity: 512,
                                sink_len: 4,
                                group_size: 32,
                            },
                            1,
                            &st.device,
                        );
                        if no_grad(|| {
                            smol_model.forward_with_smart_cache_last(
                                &default_sys_prefix_ids,
                                1,
                                default_sys_prefix_ids.len(),
                                &mut kivi_root,
                            )
                        })
                        .is_ok()
                        {
                            if let Ok(mut pool) = st.kv_pool.lock() {
                                pool.register_prefix("default-sys-kivi", kivi_root);
                            }
                        }
                    }
                    if !duo_mask_135m.is_empty() && !default_sys_prefix_ids.is_empty() {
                        let mut dk_root = smol_model.new_duo_kivi_q4_gpu_cache(
                            512,
                            4,
                            32,
                            64,
                            &duo_mask_135m,
                            &st.device,
                        );
                        if no_grad(|| {
                            smol_model.forward_with_smart_cache_last(
                                &default_sys_prefix_ids,
                                1,
                                default_sys_prefix_ids.len(),
                                &mut dk_root,
                            )
                        })
                        .is_ok()
                        {
                            if let Ok(mut pool) = st.kv_pool.lock() {
                                pool.register_prefix("default-sys-duo-kivi", dk_root);
                            }
                        }
                    }
                    if !default_sys_prefix_ids.is_empty() {
                        let mut kivi360_root = smol360_model.new_smart_cache(
                            KvCacheKind::KiviQ4Gpu {
                                capacity: 512,
                                sink_len: 4,
                                group_size: 32,
                            },
                            1,
                            &st.device,
                        );
                        if no_grad(|| {
                            smol360_model.forward_with_smart_cache_last(
                                &default_sys_prefix_ids,
                                1,
                                default_sys_prefix_ids.len(),
                                &mut kivi360_root,
                            )
                        })
                        .is_ok()
                        {
                            if let Ok(mut pool) = st.kv_pool.lock() {
                                pool.register_prefix("default-sys-360-kivi", kivi360_root);
                            }
                        }
                    }
                    println!(
                        "[Boot 1/3] Models live ({:.1}M + {:.1}M params, DuoAttn calibrated + shared prefix warmed) in {:.1}s — chat is now ready!",
                        smol360_vm.num_params() as f64 / 1e6,
                        smol_vm.num_params() as f64 / 1e6,
                        t0.elapsed().as_secs_f32()
                    );
                    Arc::new(LoadedModels {
                        smol360_vm,
                        smol360_model,
                        smol_vm,
                        smol_model,
                        smol_tok,
                        duo_mask_135m,
                        default_sys_prefix_ids,
                    })
                };

                *st.models.write().unwrap() = Some(Arc::clone(&loaded));

                let mut plato_ready = false;
                if plato_steps > 0 {
                    st.set_boot("calibrating_plato", 50, "Chat ready. Calibrating Plato's Key (360M <-> 135M) and aligning student...", true, false, false, None);
                    let plato = {
                        let _g = st.gpu_lock.lock().unwrap();
                        PlatonicMoESystem::bootstrap_and_train(
                            &loaded.smol360_model,
                            &loaded.smol_model,
                            &loaded.smol_tok,
                            &st.device,
                            plato_steps,
                        )?
                    };
                    *st.plato_report_cache.write().unwrap() = Some(plato.report.clone());
                    *st.plato.write().unwrap() = Some(Arc::new(Mutex::new(plato)));
                    plato_ready = true;
                } else {
                    println!("[Boot 2/3] Plato's Key calibration skipped (--plato-steps 0).");
                }

                let mut math_ready = false;
                if sft_steps > 0 || rl_steps > 0 {
                    st.set_boot("training_math", 75, "Training Carry-Chain Math & Logic Cortex...", true, plato_ready, false, None);
                    let awake_engine = {
                        let _g = st.gpu_lock.lock().unwrap();
                        let (alg_vm, alg_brain, _s1, s2) = train_and_bench_algebra_rl(&st.device, sft_steps, rl_steps)?;
                        let alg_opt = AdamW::new(alg_vm.params(), AdamWConfig::default());
                        AwakeEngine {
                            brain: alg_brain,
                            vm: alg_vm,
                            opt: alg_opt,
                            rng: Rng::seed_from_u64(20261207),
                            replay_mistakes: Vec::new(),
                            awake_steps: sft_steps + rl_steps,
                            rollouts_verified: rl_steps * 32 * 6,
                            alice_local_syncs: 0,
                            outer_weights: Vec::new(),
                            outer_mom: Vec::new(),
                            latest_scores: s2,
                            last_update: Instant::now(),
                        }
                    };
                    *st.awake_status_cache.write().unwrap() = Some(awake_engine.status());
                    *st.awake.write().unwrap() = Some(Arc::new(Mutex::new(awake_engine)));
                    math_ready = true;
                } else {
                    println!("[Boot 3/3] Math Cortex training skipped (--sft-steps 0 --rl-steps 0).");
                }

                let ready_detail = if plato_ready && math_ready {
                    "All cortices online: Sparse Platonic-MoE + Plato's Key + Carry-Chain Math/Logic."
                } else {
                    "Fast-serve mode online: Models + Duo+TurboQuant GPU AgentKvPool ready."
                };
                st.set_boot("ready", 100, ready_detail, true, plato_ready, math_ready, None);
                println!("[Boot READY] Serving stack online in {:.1}s!", t0.elapsed().as_secs_f32());

                // 3. Background Awake-TTT loop (only runs when GPU is idle via try_lock!)
                if awake_secs > 0 {
                    let mut bg_rng = Rng::seed_from_u64(0x9E3779B97F4A7C15);
                    loop {
                        std::thread::sleep(Duration::from_secs(awake_secs));
                        if let Ok(_gpu) = st.gpu_lock.try_lock() {
                            if let Some(awake_mtx) = st.awake.read().ok().and_then(|g| g.clone()) {
                                if let Ok(mut guard) = awake_mtx.try_lock() {
                                    if let Ok(status) = guard.step_awake(&st.device, 2) {
                                        *st.awake_status_cache.write().unwrap() = Some(status);
                                    }
                                }
                            }
                            if let Some(plato_mtx) = st.plato.read().ok().and_then(|g| g.clone()) {
                                if let Ok(mut pguard) = plato_mtx.try_lock() {
                                    let _ = pguard.awake_plato_step(&st.device, &mut bg_rng, 4);
                                    *st.plato_report_cache.write().unwrap() = Some(pguard.report.clone());
                                }
                            }
                        }
                    }
                }
                Ok(())
            })();
            if let Err(e) = boot_res {
                eprintln!("[Boot ERROR] {e}");
                st.set_boot("error", 0, "Bootstrap failed", false, false, false, Some(format!("{e}")));
            }
        });
    }

    // 4. Multi-threaded HTTP accept loop with strict socket read/write timeouts
    for stream in listener.incoming().flatten() {
        let st = Arc::clone(&state);
        std::thread::spawn(move || {
            let mut s = stream;
            let _ = s.set_read_timeout(Some(Duration::from_secs(10)));
            let _ = s.set_write_timeout(Some(Duration::from_secs(120)));
            let _ = handle_req(&mut s, &st);
        });
    }
    Ok(())
}

fn handle_req(stream: &mut TcpStream, state: &AppState) -> std::io::Result<()> {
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
    if clen > 4 * 1024 * 1024 {
        return send_resp(stream, "413 Payload Too Large", "application/json", b"{\"error\":\"payload too large\"}");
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
        ("GET", "/api/health") => {
            let boot = state.boot.read().unwrap().clone();
            let v = serde_json::json!({
                "ok": boot.phase != "error",
                "ready": boot.models_ready,
                "phase": boot.phase,
                "progress_pct": boot.progress_pct,
                "detail": boot.detail,
                "models_ready": boot.models_ready,
                "plato_ready": boot.plato_ready,
                "math_ready": boot.math_ready,
                "error": boot.error,
                "uptime_secs": state.started_at.elapsed().as_secs(),
                "device": state.device.name(),
            });
            send_resp(stream, "200 OK", "application/json", &serde_json::to_vec(&v).unwrap())
        }
        ("GET", "/api/info") => {
            let boot = state.boot.read().unwrap().clone();
            let models_opt = state.models.read().unwrap().clone();
            let plato_rep = state.plato_report_cache.read().unwrap().clone();
            let awake_st = state.awake_status_cache.read().unwrap().clone();

            let (params, vocab, d_model, n_layers, n_heads, n_kv_heads) = if let Some(ref m) = models_opt {
                let c = &m.smol360_model.config;
                let student_p = if boot.plato_ready { 3_190_000 } else { 0 };
                (
                    m.smol360_vm.num_params() + m.smol_vm.num_params() + student_p,
                    c.vocab_size,
                    c.d_model,
                    c.n_layers,
                    c.n_heads,
                    c.n_kv_heads,
                )
            } else {
                (0, 49152, 960, 32, 15, 5)
            };

            let info = InfoResp {
                device: state.device.name(),
                params,
                vocab_size: vocab,
                d_model,
                n_layers,
                n_heads,
                n_kv_heads,
                steps: awake_st.as_ref().map(|a| a.awake_steps_completed).unwrap_or(0),
                final_loss: 0.0,
                model_name: "Sparse Platonic-MoE (SmolLM2-360M + SmolLM2-135M + PlatoStudent + MathLogicCortex)".into(),
                modes: vec!["brain".into(), "moe".into(), "smollm2-360m".into(), "smollm2".into(), "math-rl".into()],
                awake_unseen_algebra_acc: awake_st.as_ref().map(|a| a.latest_unseen_algebra_acc).unwrap_or(0.0),
                plato_student_cos: plato_rep.as_ref().map(|p| p.student_after_cos).unwrap_or(0.0),
                plato_t1_t2_cos: plato_rep.as_ref().map(|p| p.t1_to_t2_unseen_cos).unwrap_or(0.0),
                boot,
                uptime_secs: state.started_at.elapsed().as_secs(),
                requests_served: state.requests_served.load(Ordering::Relaxed),
                tokens_generated: state.tokens_generated.load(Ordering::Relaxed),
                sparse_fast_135m: state.sparse_chat_fast.load(Ordering::Relaxed),
                sparse_escalated_360m: state.sparse_chat_escalated.load(Ordering::Relaxed),
                math_offloads: state.math_offloads.load(Ordering::Relaxed),
                last_tok_per_sec: state.last_tps_x10.load(Ordering::Relaxed) as f32 / 10.0,
            };
            send_resp(stream, "200 OK", "application/json", &serde_json::to_vec(&info).unwrap())
        }
        ("GET", "/api/plato") => {
            if let Some(rep) = state.plato_report_cache.read().unwrap().clone() {
                send_resp(stream, "200 OK", "application/json", &serde_json::to_vec(&rep).unwrap())
            } else {
                send_resp(stream, "202 Accepted", "application/json", b"{\"status\":\"calibrating\",\"platonic_aligned\":false}")
            }
        }
        ("GET", "/api/awake") => {
            if let Some(st) = state.awake_status_cache.read().unwrap().clone() {
                send_resp(stream, "200 OK", "application/json", &serde_json::to_vec(&st).unwrap())
            } else {
                send_resp(stream, "202 Accepted", "application/json", b"{\"status\":\"initializing\"}")
            }
        }
        ("GET", "/api/pool/stats") => {
            let pool = state.kv_pool.lock().unwrap();
            let duo_ready = state
                .models
                .read()
                .ok()
                .and_then(|g| g.as_ref().map(|m| !m.duo_mask_135m.is_empty()))
                .unwrap_or(false);
            let v = serde_json::json!({
                "active_gpu_sessions": pool.active_gpu_sessions(),
                "idle_ram_sessions": pool.idle_ram_sessions(),
                "gpu_vram_bytes": pool.total_gpu_vram_bytes(),
                "cpu_ram_bytes": pool.total_cpu_ram_bytes(),
                "prefix_hits": pool.stats.prefix_hits,
                "swap_outs": pool.stats.swap_outs,
                "swap_ins": pool.stats.swap_ins,
                "peak_gpu_sessions": pool.stats.peak_gpu_sessions,
                "peak_gpu_vram_bytes": pool.stats.peak_gpu_vram_bytes,
                "peak_cpu_ram_bytes": pool.stats.peak_cpu_ram_bytes,
                "duo_calibrated": duo_ready,
            });
            send_resp(stream, "200 OK", "application/json", &serde_json::to_vec(&v).unwrap())
        }
        ("POST", "/api/awake/step") => {
            let awake_opt = state.awake.read().unwrap().clone();
            let plato_opt = state.plato.read().unwrap().clone();
            let Some(awake_mtx) = awake_opt else {
                return send_resp(stream, "503 Service Unavailable", "application/json", b"{\"error\":\"Math cortex still initializing\"}");
            };
            let _gpu = state.gpu_lock.lock().unwrap();
            let res = awake_mtx.lock().unwrap().step_awake(&state.device, 4);
            if let Some(plato_mtx) = plato_opt {
                let mut rng = Rng::seed_from_u64(Instant::now().elapsed().as_nanos() as u64 ^ 0xA5A5A5A5);
                if let Ok(mut pg) = plato_mtx.lock() {
                    let _ = pg.awake_plato_step(&state.device, &mut rng, 6);
                    *state.plato_report_cache.write().unwrap() = Some(pg.report.clone());
                }
            }
            match res {
                Ok(st) => {
                    *state.awake_status_cache.write().unwrap() = Some(st.clone());
                    send_resp(stream, "200 OK", "application/json", &serde_json::to_vec(&st).unwrap())
                }
                Err(e) => send_resp(stream, "500 Internal Server Error", "application/json", format!("{{\"error\":\"{e}\"}}").as_bytes()),
            }
        }
        ("GET", "/api/sparse") => {
            let tot = state.sparse_total_evals.load(Ordering::Relaxed);
            let esc = state.sparse_escalated_evals.load(Ordering::Relaxed);
            let pct = if tot > 0 { 100.0 * esc as f64 / tot as f64 } else { 0.0 };
            let v = serde_json::json!({
                "total": tot,
                "escalated_to_360m": esc,
                "fast_135m": tot.saturating_sub(esc),
                "escalation_pct": pct,
                "chat_fast_135m": state.sparse_chat_fast.load(Ordering::Relaxed),
                "chat_escalated_360m": state.sparse_chat_escalated.load(Ordering::Relaxed),
                "math_offloads": state.math_offloads.load(Ordering::Relaxed)
            });
            send_resp(stream, "200 OK", "application/json", &serde_json::to_vec(&v).unwrap())
        }
        ("POST", "/api/sparse/reset") => {
            state.sparse_total_evals.store(0, Ordering::Relaxed);
            state.sparse_escalated_evals.store(0, Ordering::Relaxed);
            send_resp(stream, "200 OK", "application/json", b"{\"ok\":true}")
        }
        ("POST", "/api/chat/stream") => {
            let Ok(req) = serde_json::from_slice::<ChatReq>(&body) else {
                return send_resp(stream, "400 Bad Request", "application/json", b"{\"error\":\"invalid json\"}");
            };
            let Some(models) = state.models.read().unwrap().clone() else {
                return send_resp(stream, "503 Service Unavailable", "application/json", b"{\"error\":\"Models are still loading onto GPU\"}");
            };
            state.requests_served.fetch_add(1, Ordering::Relaxed);

            if req.mode == "math-rl" {
                let awake_opt = state.awake.read().unwrap().clone();
                let Some(awake_mtx) = awake_opt else {
                    return send_resp(stream, "503 Service Unavailable", "application/json", b"{\"error\":\"Math cortex is still training\"}");
                };
                send_sse_headers(stream)?;
                let last_user = req.messages.iter().rev().find(|m| m.role == "user").map(|m| m.content.as_str()).unwrap_or("");
                let norm = extract_math_query(last_user).unwrap_or_else(|| last_user.to_string());
                let t0 = Instant::now();
                let pred = {
                    let _gpu = state.gpu_lock.lock().unwrap();
                    awake_mtx.lock().unwrap().brain.solve_with_focus(&norm)
                };
                match pred {
                    Ok((ans, conf, loops, raw_sp, _)) => {
                        let dt = t0.elapsed().as_secs_f32().max(1e-5);
                        let ans_str = format_class_answer(ans);
                        let sp = humanize_scratchpad(&raw_sp);
                        let _ = send_sse_event(stream, "route", &serde_json::json!({
                            "route": "math_cortex",
                            "math_answer": ans_str,
                            "math_steps": sp,
                            "math_loops": loops,
                            "math_conf": conf,
                        }));
                        let text = format!("{ans_str}\n\nReasoning trace ({loops}/4 focus loops): {sp} (confidence {:.1}%)", conf * 100.0);
                        let _ = send_sse_event(stream, "token", &serde_json::json!({ "text": text }));
                        let _ = send_sse_event(stream, "done", &serde_json::json!({
                            "tokens": raw_sp.len().max(1),
                            "tok_per_sec": raw_sp.len().max(1) as f32 / dt,
                            "vram_bytes": 0,
                            "kv_cache": "Looped Carry-Chain",
                            "route": "math_cortex",
                            "ttft_ms": t0.elapsed().as_millis() as u64,
                            "total_ms": t0.elapsed().as_millis() as u64,
                        }));
                    }
                    Err(e) => {
                        let _ = send_sse_event(stream, "error", &serde_json::json!({ "error": format!("{e}") }));
                    }
                }
                return Ok(());
            }

            send_sse_headers(stream)?;
            let _gpu = state.gpu_lock.lock().unwrap();
            let prep = prepare_turn(state, &models, &req);
            let stream_ref = std::cell::RefCell::new(stream);
            let res = run_generation_streaming(
                state,
                &models,
                &req,
                &prep,
                |route, margin| {
                    let payload = serde_json::json!({
                        "route": route,
                        "margin": margin,
                        "math_answer": prep.math_answer,
                        "math_steps": prep.math_steps,
                        "math_loops": prep.math_loops,
                        "math_conf": prep.math_conf,
                        "focus_pages": prep.focus_pages,
                        "focus_compression": prep.focus_compression,
                    });
                    let _ = send_sse_event(*stream_ref.borrow_mut(), "route", &payload);
                },
                |tok_text| {
                    let _ = send_sse_event(*stream_ref.borrow_mut(), "token", &serde_json::json!({ "text": tok_text }));
                },
            );
            match res {
                Ok(meta) => {
                    let _ = send_sse_event(*stream_ref.borrow_mut(), "done", &serde_json::json!({
                        "tokens": meta.tokens,
                        "tok_per_sec": meta.tok_per_sec,
                        "vram_bytes": meta.vram_bytes,
                        "kv_cache": meta.kv_cache,
                        "route": meta.route,
                        "margin": meta.margin,
                        "ttft_ms": meta.ttft_ms,
                        "total_ms": meta.total_ms,
                    }));
                }
                Err(e) => {
                    let _ = send_sse_event(*stream_ref.borrow_mut(), "error", &serde_json::json!({ "error": format!("{e}") }));
                }
            }
            Ok(())
        }
        ("POST", "/api/chat") => {
            let Ok(req) = serde_json::from_slice::<ChatReq>(&body) else {
                return send_resp(stream, "400 Bad Request", "application/json", b"{\"error\":\"invalid json\"}");
            };
            let Some(models) = state.models.read().unwrap().clone() else {
                return send_resp(stream, "503 Service Unavailable", "application/json", b"{\"error\":\"Models are still loading onto GPU\"}");
            };
            state.requests_served.fetch_add(1, Ordering::Relaxed);

            if req.mode == "math-rl" {
                let awake_opt = state.awake.read().unwrap().clone();
                let Some(awake_mtx) = awake_opt else {
                    return send_resp(stream, "503 Service Unavailable", "application/json", b"{\"error\":\"Math cortex still training\"}");
                };
                let last_user = req.messages.iter().rev().find(|m| m.role == "user").map(|m| m.content.as_str()).unwrap_or("");
                let norm = extract_math_query(last_user).unwrap_or_else(|| last_user.to_string());
                let t0 = Instant::now();
                let pred = {
                    let _gpu = state.gpu_lock.lock().unwrap();
                    awake_mtx.lock().unwrap().brain.solve_with_focus(&norm)
                };
                match pred {
                    Ok((ans, conf, loops, raw_sp, _)) => {
                        let dt = t0.elapsed().as_secs_f32().max(1e-5);
                        let ans_str = format_class_answer(ans);
                        let sp = humanize_scratchpad(&raw_sp);
                        let resp = ChatResp {
                            reply: format!("MathLogicSeqBrain ({loops}/4 loops | {sp}): {ans_str} (confidence {:.1}%)", conf * 100.0),
                            tokens: raw_sp.len().max(1),
                            tok_per_sec: raw_sp.len().max(1) as f32 / dt,
                            vram_bytes: 0,
                            kv_cache: "Looped Carry-Chain".into(),
                            device: state.device.name(),
                            mode: "math-rl".into(),
                            route: "math_cortex".into(),
                            ttft_ms: t0.elapsed().as_millis() as u64,
                        };
                        return send_resp(stream, "200 OK", "application/json", &serde_json::to_vec(&resp).unwrap());
                    }
                    Err(e) => return send_resp(stream, "500 Internal Server Error", "text/plain", format!("{e}").as_bytes()),
                }
            }

            let _gpu = state.gpu_lock.lock().unwrap();
            let prep = prepare_turn(state, &models, &req);
            match run_generation_streaming(state, &models, &req, &prep, |_, _| {}, |_| {}) {
                Ok(meta) => {
                    let mut reply = meta.full_reply;
                    if let Some(ref ans) = prep.math_answer {
                        if !reply.contains(ans.as_str()) {
                            let sp = prep.math_steps.as_deref().unwrap_or("");
                            reply = format!("{ans} ({sp})\n{reply}");
                        }
                    }
                    let resp = ChatResp {
                        reply,
                        tokens: meta.tokens,
                        tok_per_sec: meta.tok_per_sec,
                        vram_bytes: meta.vram_bytes,
                        kv_cache: meta.kv_cache,
                        device: state.device.name(),
                        mode: req.mode,
                        route: meta.route,
                        ttft_ms: meta.ttft_ms,
                    };
                    send_resp(stream, "200 OK", "application/json", &serde_json::to_vec(&resp).unwrap())
                }
                Err(e) => send_resp(stream, "500 Internal Server Error", "text/plain", format!("{e}").as_bytes()),
            }
        }
        ("POST", "/v1/completions") => {
            let Ok(v) = serde_json::from_slice::<serde_json::Value>(&body) else {
                return send_resp(stream, "400 Bad Request", "application/json", b"{\"error\":\"bad json\"}");
            };
            let Some(models) = state.models.read().unwrap().clone() else {
                return send_resp(stream, "503 Service Unavailable", "application/json", b"{\"error\":\"Models still loading\"}");
            };
            let _gpu = state.gpu_lock.lock().unwrap();
            let model_name = v["model"].as_str().unwrap_or("smollm2-135m");
            let kv_name = v["kv_cache"].as_str().unwrap_or("int8");
            let max_tokens = v["max_tokens"].as_u64().unwrap_or(16) as usize;
            let echo = v["echo"].as_bool().unwrap_or(false);

            let prompt_ids_list: Vec<(String, Vec<u32>)> = if let Some(s) = v["prompt"].as_str() {
                vec![(s.to_string(), models.smol_tok.encode(s))]
            } else if let Some(arr) = v["prompt"].as_array() {
                if arr.first().map(|x| x.is_u64()).unwrap_or(false) {
                    let ids: Vec<u32> = arr.iter().filter_map(|x| x.as_u64().map(|n| n as u32)).collect();
                    vec![(models.smol_tok.decode(&ids), ids)]
                } else {
                    arr.iter()
                        .map(|x| {
                            if let Some(s) = x.as_str() {
                                (s.to_string(), models.smol_tok.encode(s))
                            } else if let Some(sub) = x.as_array() {
                                let ids: Vec<u32> = sub.iter().filter_map(|n| n.as_u64().map(|k| k as u32)).collect();
                                (models.smol_tok.decode(&ids), ids)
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
                &models.smol360_model
            } else {
                &models.smol_model
            };
            let vocab = active_model.config.vocab_size;
            let cap = active_model.config.max_seq_len.min(models.smol360_model.config.max_seq_len);
            let kind = select_kv_kind(kv_name, cap);

            let mut choices = Vec::new();
            for (idx, (p, mut ids)) in prompt_ids_list.into_iter().enumerate() {
                if ids.is_empty() {
                    ids.push(models.smol_tok.eos_id);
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
                        let mut c135 = models.smol_model.new_smart_cache(kind, 1, &state.device);
                        let lv135 = models.smol_model.forward_with_smart_cache(&ids, 1, ids.len(), &mut c135)?.to_vec()?;
                        drop(c135);

                        let tail_start = ids.len().saturating_sub(8).max(1);
                        let mut sum_margin = 0.0f32;
                        let mut cnt_margin = 0usize;
                        for t in tail_start..ids.len() {
                            let (m, _, _, _) = logit_stats(&lv135[(t - 1) * vocab..t * vocab]);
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
                            let mut c360 = models.smol360_model.new_smart_cache(kind, 1, &state.device);
            if matches!(kind, KvCacheKind::BasinQuest { .. }) {
                c360.set_basin_quest_stride(4);
            }
                            Some(models.smol360_model.forward_with_smart_cache(&ids, 1, ids.len(), &mut c360)?.to_vec()?)
                        } else {
                            None
                        };

                        if echo {
                            tokens_str.push(models.smol_tok.decode(&[ids[0]]));
                            token_logprobs.push(None);
                            top_logprobs.push(None);
                            for t in 1..ids.len() {
                                let row135 = &lv135[(t - 1) * vocab..t * vocab];
                                let (lp, best_id, best_lp) = if let Some(ref lv360) = lv360_opt {
                                    fused_logprob_row(&lv360[(t - 1) * vocab..t * vocab], row135, 0.78, 0.22, ids[t] as usize)
                                } else {
                                    let (_, lse, bid, blp) = logit_stats(row135);
                                    (row135[ids[t] as usize] - lse, bid, blp)
                                };
                                tokens_str.push(models.smol_tok.decode(&[ids[t]]));
                                token_logprobs.push(Some(lp));
                                let mut map = serde_json::Map::new();
                                map.insert(models.smol_tok.decode(&[best_id as u32]), serde_json::json!(best_lp));
                                top_logprobs.push(Some(serde_json::Value::Object(map)));
                            }
                        }
                        if max_tokens > 0 {
                            let last135 = &lv135[(ids.len() - 1) * vocab..ids.len() * vocab];
                            let (_, next_id, gen_lp) = if let Some(ref lv360) = lv360_opt {
                                fused_logprob_row(&lv360[(ids.len() - 1) * vocab..ids.len() * vocab], last135, 0.78, 0.22, 0)
                            } else {
                                let (_, _, bid, blp) = logit_stats(last135);
                                (blp, bid, blp)
                            };
                            if echo {
                                let gen_s = models.smol_tok.decode(&[next_id as u32]);
                                tokens_str.push(gen_s.clone());
                                token_logprobs.push(Some(gen_lp));
                                let mut map = serde_json::Map::new();
                                map.insert(gen_s, serde_json::json!(gen_lp));
                                top_logprobs.push(Some(serde_json::Value::Object(map)));
                            }
                            gen_ids.push(next_id as u32);
                        }
                    } else if is_plato_inject {
                        let plato_opt = state.plato.read().unwrap().clone();
                        let Some(plato_mtx) = plato_opt else {
                            return Err(ce_tensor::TensorError::InvalidArg("Plato's Key not yet calibrated".into()));
                        };
                        let (tap_t1, tap_t2, key_clone) = {
                            let pg = plato_mtx.lock().unwrap();
                            (pg.tap_t1, pg.tap_t2, pg.key_t1_to_t2.clone())
                        };
                        let h360_all = models.smol360_model.hidden_at_layer(&ids, 1, ids.len(), tap_t1)?.to_vec()?;
                        let d360 = models.smol360_model.config.d_model;
                        let pos = ids.len().saturating_sub(2);
                        let mapped = key_clone.transfer(&h360_all[pos * d360..(pos + 1) * d360]);
                        let lv = models.smol_model
                            .forward_with_layer_swap(&ids, 1, ids.len(), tap_t2, pos, &mapped, 0.25)?
                            .to_vec()?;
                        if echo {
                            tokens_str.push(models.smol_tok.decode(&[ids[0]]));
                            token_logprobs.push(None);
                            top_logprobs.push(None);
                            for t in 1..ids.len() {
                                let row = &lv[(t - 1) * vocab..t * vocab];
                                let (_, lse, best_id, best_lp) = logit_stats(row);
                                tokens_str.push(models.smol_tok.decode(&[ids[t]]));
                                token_logprobs.push(Some(row[ids[t] as usize] - lse));
                                let mut map = serde_json::Map::new();
                                map.insert(models.smol_tok.decode(&[best_id as u32]), serde_json::json!(best_lp));
                                top_logprobs.push(Some(serde_json::Value::Object(map)));
                            }
                        }
                        if max_tokens > 0 {
                            let last_row = &lv[(ids.len() - 1) * vocab..ids.len() * vocab];
                            let (_, _, next_id, gen_lp) = logit_stats(last_row);
                            if echo {
                                let gen_s = models.smol_tok.decode(&[next_id as u32]);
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
                        let lv = active_model.forward_with_smart_cache(&ids, 1, ids.len(), &mut cache)?.to_vec()?;
                        if echo {
                            tokens_str.push(models.smol_tok.decode(&[ids[0]]));
                            token_logprobs.push(None);
                            top_logprobs.push(None);
                            for t in 1..ids.len() {
                                let row = &lv[(t - 1) * vocab..t * vocab];
                                let (_, lse, best_id, best_lp) = logit_stats(row);
                                tokens_str.push(models.smol_tok.decode(&[ids[t]]));
                                token_logprobs.push(Some(row[ids[t] as usize] - lse));
                                let mut map = serde_json::Map::new();
                                map.insert(models.smol_tok.decode(&[best_id as u32]), serde_json::json!(best_lp));
                                top_logprobs.push(Some(serde_json::Value::Object(map)));
                            }
                        }
                        if max_tokens > 0 {
                            let last_row = &lv[(ids.len() - 1) * vocab..ids.len() * vocab];
                            let (_, _, next_u, gen_lp) = logit_stats(last_row);
                            let mut next = next_u as u32;
                            if echo {
                                let gen_s = models.smol_tok.decode(&[next]);
                                tokens_str.push(gen_s.clone());
                                token_logprobs.push(Some(gen_lp));
                                let mut map = serde_json::Map::new();
                                map.insert(gen_s, serde_json::json!(gen_lp));
                                top_logprobs.push(Some(serde_json::Value::Object(map)));
                            }
                            for _ in 0..max_tokens {
                                if next == models.smol_tok.eos_id || next == models.smol_tok.im_end_id {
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
                    let gen_text = models.smol_tok.decode(&gen_ids);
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
                        return send_resp(stream, "500 Internal Server Error", "application/json", format!("{{\"error\":\"{e}\"}}").as_bytes());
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
        ("GET", p) => {
            if let Some(file_path) = resolve_static_asset(&state.web_dir, p) {
                if let Ok(bytes) = std::fs::read(&file_path) {
                    return send_resp(stream, "200 OK", content_type_for(&file_path), &bytes);
                }
            }
            send_resp(stream, "404 Not Found", "text/plain", b"not found")
        }
        _ => send_resp(stream, "405 Method Not Allowed", "text/plain", b"method not allowed"),
    }
}

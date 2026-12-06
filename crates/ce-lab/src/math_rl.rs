//! Procedural Endless Arithmetic + Basic Algebra Generator, Verifier, **GRPO Reinforcement Learning**,
//! and **Continuous Awake-TTT Online Self-Improvement Engine**!
//!
//! Zero string memorization: every training & evaluation problem is freshly generated from random
//! coefficients and verified algebraically (`ax + b = c`, `a*x - b = c`, `x + b = c`, `a * x = c`,
//! arithmetic, and English word-math equations).

use std::time::Instant;

use ce_nn::{
    Embedding, FfnKind, Linear, Module, NormKind, RmsNorm, RotaryEmbedding, TransformerBlock,
    TransformerConfig, VarBuilder, VarMap,
};
use ce_tensor::{no_grad, Device, Result, Rng, Shape, Tensor};
use ce_train::{clip_grad_norm, AdamW, AdamWConfig, CosineSchedule, LrSchedule, Optimizer};
use serde::Serialize;

pub const ALG_VOCAB: usize = 64;
pub const ALG_SEQ_LEN: usize = 64;
pub const ALG_NUM_CLASSES: usize = 131; // 0..=127 integers, 128=NO/FALSE, 129=YES/TRUE, 130=UNKNOWN
pub const CLASS_FALSE: u32 = 128;
pub const CLASS_TRUE: u32 = 129;
pub const CLASS_UNKNOWN: u32 = 130;

pub fn format_class_answer(cls: u32) -> String {
    match cls {
        CLASS_FALSE => "NO / FALSE".into(),
        CLASS_TRUE => "YES / TRUE".into(),
        CLASS_UNKNOWN => "UNKNOWN (cannot be concluded)".into(),
        n => n.to_string(),
    }
}

/// Compact character-level vocabulary for equations & word-math (`0..64`).
const CHARS: &[u8] = b" 0123456789+-*/=x?abcdefghijklmnopqrstuvwxyz.,:()";

pub const CLS_TOKEN: u32 = 63;

pub fn encode_eq(s: &str) -> Vec<u32> {
    let mut ids = vec![0u32; ALG_SEQ_LEN];
    ids[0] = CLS_TOKEN; // Dedicated [CLS] Focus Spotlight token at position 0!
    for (i, b) in s.bytes().take(ALG_SEQ_LEN - 1).enumerate() {
        let lb = b.to_ascii_lowercase();
        let tok = CHARS
            .iter()
            .position(|&c| c == lb)
            .map(|p| (p + 1) as u32)
            .unwrap_or(1);
        ids[i + 1] = tok.min((ALG_VOCAB - 2) as u32);
    }
    ids
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProblemKind {
    Arithmetic,
    Algebra1Step,
    Algebra2Step,
    WordMath,
    Logic,
}

#[derive(Clone, Debug)]
pub struct AlgebraProblem {
    pub prompt: String,
    pub tokens: Vec<u32>,
    pub answer: u32,
    pub kind: ProblemKind,
    pub explanation: String,
}

const NUM_WORDS: [&str; 21] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen", "twenty",
];

// Strictly disjoint entities/items for train vs held-out unseen evaluation (zero template memorization!)
const TRAIN_ACTORS: [&str; 8] = ["Alice", "Bob", "Mia", "Sam", "Liam", "Noah", "A shop", "A student"];
const UNSEEN_ACTORS: [&str; 5] = ["A baker", "A farmer", "A chef", "Elena", "Marcus"];
const TRAIN_ITEMS: [&str; 6] = ["apples", "books", "coins", "pens", "boxes", "tickets"];
const UNSEEN_ITEMS: [&str; 5] = ["loaves", "crates", "lanterns", "bottles", "gems"];
const TRAIN_GROUPS: [[&str; 3]; 4] = [
    ["dogs", "mammals", "animals"],
    ["roses", "flowers", "plants"],
    ["cars", "vehicles", "machines"],
    ["robins", "birds", "creatures"],
];
const UNSEEN_GROUPS: [[&str; 3]; 3] = [
    ["foxes", "mammals", "breathers"],
    ["oaks", "trees", "organisms"],
    ["hawks", "raptors", "flyers"],
];

/// Procedural spelling-error injector: randomly swaps adjacent letters, drops a letter, or doubles
/// a letter inside alphabetic words (>= 4 chars) while ALWAYS preserving digits and math symbols!
pub fn corrupt_spelling_procedural(s: &str, rng: &mut Rng) -> String {
    let mut out = Vec::new();
    for word in s.split_whitespace() {
        let mut bytes: Vec<u8> = word.bytes().collect();
        let all_alpha = bytes.len() >= 4 && bytes.iter().all(|b| b.is_ascii_alphabetic());
        if all_alpha && rng.next_usize(100) < 42 {
            let op = rng.next_usize(3);
            let n = bytes.len();
            match op {
                0 => {
                    // Swap two interior adjacent letters (e.g. "baker" -> "bakre", "loaves" -> "lovas")
                    let idx = 1 + rng.next_usize(n - 2);
                    bytes.swap(idx, idx + 1);
                }
                1 => {
                    // Drop one interior letter (e.g. "sells" -> "sels")
                    let idx = 1 + rng.next_usize(n - 2);
                    bytes.remove(idx);
                }
                _ => {
                    // Double one interior letter (e.g. "plus" -> "pluss")
                    let idx = 1 + rng.next_usize(n - 2);
                    let ch = bytes[idx];
                    bytes.insert(idx, ch);
                }
            }
        }
        out.push(String::from_utf8_lossy(&bytes).into_owned());
    }
    out.join(" ")
}

/// Varied procedural sensible natural-language explanation matching the exact numbers!
fn procedural_answer_text(op: &str, a: usize, b: usize, ans: usize, item: &str, rng: &mut Rng) -> String {
    let style = rng.next_usize(3);
    match (op, style) {
        ("sub", 0) => format!("Starting with {a} {item} and removing {b} leaves {ans} {item}."),
        ("sub", 1) => format!("{a} - {b} = {ans}, so there are {ans} {item} left."),
        ("sub", _) => format!("Subtracting {b} from {a} gives {ans} remaining {item}."),
        ("add", 0) => format!("Combining {a} and {b} gives {ans} {item} in total."),
        ("add", 1) => format!("{a} + {b} = {ans}, so the total is {ans} {item}."),
        ("add", _) => format!("Adding {b} more to {a} brings the count to {ans} {item}."),
        _ => format!("The computed result is {ans}."),
    }
}

/// Procedurally generate a brand-new arithmetic / 1-step algebra / 2-step algebra / word-math problem
/// with varied wordings, procedural spelling errors, and strictly disjoint unseen train/test entities!
pub fn generate_problem(rng: &mut Rng, held_out_split: bool) -> AlgebraProblem {
    loop {
        let kind_id = rng.next_usize(5);
        let (prompt, ans, kind, expl) = match kind_id {
            0 => {
                // Arithmetic: a + b, a - b, a * b (covers up to 127, e.g. 47 + 38 = 85!)
                let op = rng.next_usize(3);
                match op {
                    0 => {
                        let a = 1 + rng.next_usize(60);
                        let b = 1 + rng.next_usize(60);
                        let c = a + b;
                        let phrasing = match rng.next_usize(3) {
                            0 => format!("{a} + {b} = ?"),
                            1 => format!("what is {a} + {b}?"),
                            _ => format!("add {a} and {b}"),
                        };
                        (phrasing, c, ProblemKind::Arithmetic, format!("{a} + {b} = {c}"))
                    }
                    1 => {
                        let ans = rng.next_usize(70);
                        let b = 1 + rng.next_usize(45);
                        let a = ans + b;
                        let phrasing = match rng.next_usize(2) {
                            0 => format!("{a} - {b} = ?"),
                            _ => format!("what is {a} - {b}?"),
                        };
                        (phrasing, ans, ProblemKind::Arithmetic, format!("{a} - {b} = {ans}"))
                    }
                    _ => {
                        let a = 1 + rng.next_usize(11);
                        let b = 1 + rng.next_usize(11);
                        let c = a * b;
                        (format!("{a} * {b} = ?"), c, ProblemKind::Arithmetic, format!("{a} * {b} = {c}"))
                    }
                }
            }
            1 => {
                // 1-step basic algebra: x + b = c, x - b = c, a * x = c
                let op = rng.next_usize(3);
                match op {
                    0 => {
                        let x = 1 + rng.next_usize(30);
                        let b = 1 + rng.next_usize(30);
                        let c = x + b;
                        (
                            format!("x + {b} = {c}"),
                            x,
                            ProblemKind::Algebra1Step,
                            format!("x = {c} - {b} = {x}"),
                        )
                    }
                    1 => {
                        let b = 1 + rng.next_usize(20);
                        let c = 1 + rng.next_usize(35);
                        let x = c + b;
                        (
                            format!("x - {b} = {c}"),
                            x,
                            ProblemKind::Algebra1Step,
                            format!("x = {c} + {b} = {x}"),
                        )
                    }
                    _ => {
                        let a = 2 + rng.next_usize(6);
                        let x = 1 + rng.next_usize(9);
                        let c = a * x;
                        (
                            format!("{a}*x = {c}"),
                            x,
                            ProblemKind::Algebra1Step,
                            format!("x = {c} / {a} = {x}"),
                        )
                    }
                }
            }
            2 => {
                // 2-step basic algebra: a*x + b = c, a*x - b = c
                let a = 2 + rng.next_usize(5); // 2..6
                let x = 1 + rng.next_usize(9); // 1..9
                let b = 1 + rng.next_usize(15); // 1..15
                if rng.next_usize(2) == 0 {
                    let c = a * x + b;
                    (
                        format!("{a}*x + {b} = {c}"),
                        x,
                        ProblemKind::Algebra2Step,
                        format!("{a}*x = {c} - {b} = {}, so x = {x}", c - b),
                    )
                } else if a * x > b {
                    let c = a * x - b;
                    (
                        format!("{a}*x - {b} = {c}"),
                        x,
                        ProblemKind::Algebra2Step,
                        format!("{a}*x = {c} + {b} = {}, so x = {x}", c + b),
                    )
                } else {
                    let c = a * x + b;
                    (
                        format!("{a}*x + {b} = {c}"),
                        x,
                        ProblemKind::Algebra2Step,
                        format!("{a}*x = {c} - {b} = {}, so x = {x}", c - b),
                    )
                }
            }
            3 => {
                // Procedural Word-Problems with disjoint train/test actors & items + procedural typos!
                let actor = if held_out_split {
                    UNSEEN_ACTORS[rng.next_usize(UNSEEN_ACTORS.len())]
                } else {
                    TRAIN_ACTORS[rng.next_usize(TRAIN_ACTORS.len())]
                };
                let item = if held_out_split {
                    UNSEEN_ITEMS[rng.next_usize(UNSEEN_ITEMS.len())]
                } else {
                    TRAIN_ITEMS[rng.next_usize(TRAIN_ITEMS.len())]
                };
                let mode = rng.next_usize(4);
                let (raw_p, ans, expl) = match mode {
                    0 => {
                        let a = 1 + rng.next_usize(15);
                        let b = 1 + rng.next_usize(15);
                        let c = a + b;
                        let p = format!("what is {} plus {}?", NUM_WORDS[a], NUM_WORDS[b]);
                        (p, c, procedural_answer_text("add", a, b, c, "units", rng))
                    }
                    1 => {
                        let x = 1 + rng.next_usize(20);
                        let b = 1 + rng.next_usize(20);
                        let c = x + b;
                        (
                            format!("if x plus {b} equals {c}, find x"),
                            x,
                            format!("Subtracting {b} from {c} yields x = {x}."),
                        )
                    }
                    2 => {
                        // Subtraction story problem (e.g. "A baker makes 17 loaves and sells 6. How many are left?")
                        let a = 5 + rng.next_usize(45);
                        let b = 1 + rng.next_usize(a - 1);
                        let c = a - b;
                        let p = match rng.next_usize(3) {
                            0 => format!("{actor} makes {a} {item} and sells {b}. How many are left?"),
                            1 => format!("{actor} has {a} {item} and gives away {b}. How many remain?"),
                            _ => format!("{actor} starts with {a} {item} and loses {b}. How many left?"),
                        };
                        (p, c, procedural_answer_text("sub", a, b, c, item, rng))
                    }
                    _ => {
                        // Addition story problem
                        let a = 2 + rng.next_usize(40);
                        let b = 2 + rng.next_usize(40);
                        let c = a + b;
                        let p = match rng.next_usize(2) {
                            0 => format!("{actor} has {a} {item} and buys {b} more. How many total?"),
                            _ => format!("{actor} collects {a} {item} then finds {b} more. Total?"),
                        };
                        (p, c, procedural_answer_text("add", a, b, c, item, rng))
                    }
                };
                let final_p = if rng.next_usize(100) < 45 {
                    corrupt_spelling_procedural(&raw_p, rng)
                } else {
                    raw_p
                };
                (final_p, ans, ProblemKind::WordMath, expl)
            }
            _ => {
                // Formal Logic & Deduction (Boolean, Syllogism, Transitivity, Modus Ponens/Tollens)
                // with disjoint train/unseen entities + procedural spelling noise!
                let mode = rng.next_usize(4);
                let (raw_p, cls, expl) = match mode {
                    0 => {
                        // Boolean logic evaluation
                        let a = rng.next_usize(2) == 1;
                        let b = rng.next_usize(2) == 1;
                        let a_s = if a { "true" } else { "false" };
                        let b_s = if b { "true" } else { "false" };
                        match rng.next_usize(4) {
                            0 => (format!("logic: {a_s} and {b_s}?"), if a && b { CLASS_TRUE } else { CLASS_FALSE }, format!("{a_s} AND {b_s}")),
                            1 => (format!("logic: {a_s} or {b_s}?"), if a || b { CLASS_TRUE } else { CLASS_FALSE }, format!("{a_s} OR {b_s}")),
                            2 => (format!("logic: not ({a_s} and {b_s})?"), if !(a && b) { CLASS_TRUE } else { CLASS_FALSE }, format!("NOT ({a_s} AND {b_s})")),
                            _ => (format!("logic: not ({a_s} or {b_s})?"), if !(a || b) { CLASS_TRUE } else { CLASS_FALSE }, format!("NOT ({a_s} OR {b_s})")),
                        }
                    }
                    1 => {
                        // Categorical Syllogism
                        let g = if held_out_split {
                            UNSEEN_GROUPS[rng.next_usize(UNSEEN_GROUPS.len())]
                        } else {
                            TRAIN_GROUPS[rng.next_usize(TRAIN_GROUPS.len())]
                        };
                        match rng.next_usize(3) {
                            0 => (
                                format!("All {} are {}. All {} are {}. Are all {} {}?", g[0], g[1], g[1], g[2], g[0], g[2]),
                                CLASS_TRUE,
                                format!("By transitive syllogism, all {} are {}.", g[0], g[2]),
                            ),
                            1 => (
                                format!("All {} are {}. No {} are {}. Are any {} {}?", g[0], g[1], g[1], g[2], g[0], g[2]),
                                CLASS_FALSE,
                                format!("Since no {} are {}, no {} can be {}.", g[1], g[2], g[0], g[2]),
                            ),
                            _ => (
                                format!("Some {} are {}. All {} are {}. Are all {} {}?", g[0], g[1], g[1], g[2], g[0], g[2]),
                                CLASS_UNKNOWN,
                                "Only some are guaranteed; cannot conclude all.".into(),
                            ),
                        }
                    }
                    2 => {
                        // Transitive Ordering
                        let names = if held_out_split { ["Elena", "Marcus", "Toby"] } else { ["Alice", "Bob", "Sam"] };
                        match rng.next_usize(3) {
                            0 => (
                                format!("{} > {} and {} > {}. Is {} > {}?", names[0], names[1], names[1], names[2], names[0], names[2]),
                                CLASS_TRUE,
                                format!("By transitivity, {} > {}.", names[0], names[2]),
                            ),
                            1 => (
                                format!("{} > {} and {} > {}. Is {} > {}?", names[0], names[1], names[1], names[2], names[2], names[0]),
                                CLASS_FALSE,
                                format!("Reversed order: {} < {}, so false.", names[2], names[0]),
                            ),
                            _ => (
                                format!("{} is taller than {}. {} is taller than {}. Is {} taller than {}?", names[0], names[1], names[1], names[2], names[0], names[2]),
                                CLASS_TRUE,
                                format!("By transitivity, {} is taller than {}.", names[0], names[2]),
                            ),
                        }
                    }
                    _ => {
                        // Modus Ponens / Modus Tollens / Affirming the Consequent Fallacy!
                        match rng.next_usize(3) {
                            0 => (
                                "If P then Q. P is true. Is Q true?".into(),
                                CLASS_TRUE,
                                "By Modus Ponens (P -> Q, P), Q is true.".into(),
                            ),
                            1 => (
                                "If P then Q. Q is false. Is P true?".into(),
                                CLASS_FALSE,
                                "By Modus Tollens (P -> Q, not Q), P must be false.".into(),
                            ),
                            _ => (
                                "If P then Q. Q is true. Is P true?".into(),
                                CLASS_UNKNOWN,
                                "Affirming the consequent is a fallacy; P is unknown.".into(),
                            ),
                        }
                    }
                };
                let final_p = if rng.next_usize(100) < 35 {
                    corrupt_spelling_procedural(&raw_p, rng)
                } else {
                    raw_p
                };
                (final_p, cls as usize, ProblemKind::Logic, expl)
            }
        };

        if ans >= ALG_NUM_CLASSES {
            continue;
        }
        // Strict deterministic train/test hash partition (20% strictly held-out unseen problems!)
        let mut h = 0xcbf29ce484222325u64;
        for b in prompt.bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        let is_test = (h % 5) == 0;
        if is_test == held_out_split {
            return AlgebraProblem {
                tokens: encode_eq(&prompt),
                prompt,
                answer: ans as u32,
                kind,
                explanation: expl,
            };
        }
    }
}

/// Looped RoPE+GQA Non-Verbal Math & Logic Cortex with Dedicated `[CLS]` Focus Token
/// and **Learned Adaptive Focus Exit Gate** (`1..=n_loops` thinking loops)!
#[derive(Clone, Debug)]
pub struct AlgebraBrain {
    pub tok_emb: Embedding,
    pub loop_block: TransformerBlock,
    pub norm: RmsNorm,
    pub head: Linear,
    /// Learned Focus Exit Gate (`d_model -> 1`): predicts whether thinking is done at loop `l`!
    pub exit_gate: Linear,
    pub d_model: usize,
    pub n_loops: usize,
}

impl AlgebraBrain {
    pub fn new(d_model: usize, n_loops: usize, vb: VarBuilder) -> Result<Self> {
        let cfg = TransformerConfig {
            vocab_size: ALG_VOCAB,
            d_model,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: d_model * 3,
            max_seq_len: ALG_SEQ_LEN,
            norm_kind: NormKind::RmsNorm,
            ffn_kind: FfnKind::SwiGLU,
            pre_norm: true,
            use_rope: true,
            rope_theta: 10_000.0,
            causal: false,
            use_bias: false,
            tie_embeddings: false,
            norm_eps: 1e-5,
        };
        let rope = RotaryEmbedding::new(cfg.head_dim(), ALG_SEQ_LEN, 10_000.0, vb.device())?;
        Ok(Self {
            tok_emb: Embedding::new(ALG_VOCAB, d_model, vb.pp("tok_emb"))?,
            loop_block: TransformerBlock::new(&cfg, Some(rope), vb.pp("loop_block"))?,
            norm: RmsNorm::new(d_model, 1e-5, vb.pp("norm"))?,
            head: Linear::new(d_model, ALG_NUM_CLASSES, vb.pp("head"))?,
            exit_gate: Linear::new(d_model, 1, vb.pp("exit_gate"))?,
            d_model,
            n_loops,
        })
    }

    /// Forward pass returning `(final_logits [B, C], cls_latent [B, d_model], exit_logits_per_loop)`.
    pub fn forward_full(&self, ids: &[u32], batch: usize) -> Result<(Tensor, Tensor, Vec<Tensor>)> {
        let x0 = self
            .tok_emb
            .forward_ids(ids, Shape::new(vec![batch, ALG_SEQ_LEN]))?;
        let mut h = x0.clone();
        let mut exit_logits = Vec::with_capacity(self.n_loops);
        for _ in 0..self.n_loops {
            h = self.loop_block.forward(h.add(&x0)?)?;
            let cls_l = self.norm.forward(h.slice(1, 0, 1)?)?.reshape(&[batch as isize, self.d_model as isize])?;
            exit_logits.push(self.exit_gate.forward(cls_l)?);
        }
        let cls_final = self.norm.forward(h.slice(1, 0, 1)?)?.reshape(&[batch as isize, self.d_model as isize])?;
        let logits = self.head.forward(cls_final.clone())?;
        Ok((logits, cls_final, exit_logits))
    }

    pub fn forward_batch(&self, ids: &[u32], batch: usize) -> Result<Tensor> {
        let (logits, _, _) = self.forward_full(ids, batch)?;
        Ok(logits)
    }

    /// Adaptive Focus Inference: runs thinking loops `1..=n_loops` and **exits focus early**
    /// as soon as the learned Focus Exit Gate fires (`sigmoid(g_l) >= 0.65`)!
    /// Returns `(pred_class, confidence, loops_used, cls_latent_vec)`.
    pub fn predict_with_focus(&self, prompt: &str) -> Result<(u32, f32, usize, Vec<f32>)> {
        let ids = encode_eq(prompt);
        no_grad(|| {
            let x0 = self
                .tok_emb
                .forward_ids(&ids, Shape::new(vec![1, ALG_SEQ_LEN]))?;
            let mut h = x0.clone();
            let mut loops_used = self.n_loops;
            let mut final_cls = None;
            for l in 0..self.n_loops {
                h = self.loop_block.forward(h.add(&x0)?)?;
                let cls_l = self.norm.forward(h.slice(1, 0, 1)?)?.reshape(&[1, self.d_model as isize])?;
                let gate_val = self.exit_gate.forward(cls_l.clone())?.to_scalar()?;
                let p_exit = 1.0 / (1.0 + (-gate_val).exp());
                final_cls = Some(cls_l);
                if p_exit >= 0.65 {
                    loops_used = l + 1;
                    break;
                }
            }
            let cls = final_cls.unwrap();
            let cls_vec = cls.to_vec()?;
            let logits = self.head.forward(cls)?;
            let probs = logits.softmax_last()?.to_vec()?;
            let (best_i, &best_p) = probs
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .unwrap();
            Ok((best_i as u32, best_p, loops_used, cls_vec))
        })
    }

    /// Predict answer + confidence for a single normalized prompt string.
    pub fn predict_one(&self, prompt: &str) -> Result<(u32, f32)> {
        let (cls, conf, _, _) = self.predict_with_focus(prompt)?;
        Ok((cls, conf))
    }

    /// Extract `[CLS]` latent reasoning vector `[d_model]` after running all focus loops (for Plato's Key!).
    pub fn latent_vec(&self, prompt: &str) -> Result<Vec<f32>> {
        let ids = encode_eq(prompt);
        no_grad(|| {
            let (_, cls, _) = self.forward_full(&ids, 1)?;
            cls.to_vec()
        })
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct AlgebraEvalScores {
    pub total_acc: f32,
    pub arithmetic_acc: f32,
    pub algebra_1step_acc: f32,
    pub algebra_2step_acc: f32,
    pub word_math_acc: f32,
    pub logic_acc: f32,
    pub n_problems: usize,
}

pub fn eval_unseen_algebra(model: &AlgebraBrain, n_problems: usize, seed: u64) -> Result<AlgebraEvalScores> {
    let mut rng = Rng::seed_from_u64(seed);
    let probs: Vec<AlgebraProblem> = (0..n_problems)
        .map(|_| generate_problem(&mut rng, true))
        .collect();
    let mut ids = Vec::with_capacity(n_problems * ALG_SEQ_LEN);
    for p in &probs {
        ids.extend_from_slice(&p.tokens);
    }
    let logits = no_grad(|| model.forward_batch(&ids, n_problems)?.to_vec())?;
    let mut tot = [0usize; 5];
    let mut ok = [0usize; 5];
    for (i, p) in probs.iter().enumerate() {
        let row = &logits[i * ALG_NUM_CLASSES..(i + 1) * ALG_NUM_CLASSES];
        let pred = row
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(k, _)| k as u32)
            .unwrap_or(0);
        let k = match p.kind {
            ProblemKind::Arithmetic => 0,
            ProblemKind::Algebra1Step => 1,
            ProblemKind::Algebra2Step => 2,
            ProblemKind::WordMath => 3,
            ProblemKind::Logic => 4,
        };
        tot[k] += 1;
        if pred == p.answer {
            ok[k] += 1;
        }
    }
    let pct = |a: usize, b: usize| 100.0 * a as f32 / b.max(1) as f32;
    let sum_ok: usize = ok.iter().sum();
    Ok(AlgebraEvalScores {
        total_acc: pct(sum_ok, n_problems),
        arithmetic_acc: pct(ok[0], tot[0]),
        algebra_1step_acc: pct(ok[1], tot[1]),
        algebra_2step_acc: pct(ok[2], tot[2]),
        word_math_acc: pct(ok[3], tot[3]),
        logic_acc: pct(ok[4], tot[4]),
        n_problems,
    })
}

/// Execute 1 real **GRPO (Group Relative Policy Optimization)** RL step on freshly generated
/// unseen math & algebra equations! Samples `group_size` answers per problem, scores with exact
/// mathematical verifier, computes group-relative advantages, and applies policy-gradient update.
pub fn grpo_rl_step(
    model: &AlgebraBrain,
    params: &[Tensor],
    opt: &mut AdamW,
    batch_size: usize,
    group_size: usize,
    lr: f32,
    rng: &mut Rng,
    device: &Device,
) -> Result<(f32, f32)> {
    let probs: Vec<AlgebraProblem> = (0..batch_size)
        .map(|_| generate_problem(rng, false))
        .collect();
    let mut ids = Vec::with_capacity(batch_size * ALG_SEQ_LEN);
    for p in &probs {
        ids.extend_from_slice(&p.tokens);
    }

    opt.zero_grad();
    let logits = model.forward_batch(&ids, batch_size)?; // [B, 64]
    let probs_host = logits.softmax_last()?.to_vec()?;

    // Sample `group_size` rollouts per prompt & compute exact verifiable GRPO policy-gradient!
    // Exact derivative of `-A * log softmax(z)[act]` w.r.t. logit `z_j` is `A * (π_j - 1[j == act])`.
    let mut dlogits = vec![0.0f32; batch_size * ALG_NUM_CLASSES];
    let mut total_reward = 0.0f32;
    let mut total_samples = 0usize;

    for b in 0..batch_size {
        let p_row = &probs_host[b * ALG_NUM_CLASSES..(b + 1) * ALG_NUM_CLASSES];
        let target = probs[b].answer as usize;
        let mut actions = Vec::with_capacity(group_size);
        let mut rewards = Vec::with_capacity(group_size);

        for _ in 0..group_size {
            let act = rng.sample_categorical(p_row);
            let r = if act == target {
                1.0
            } else if act.abs_diff(target) == 1 {
                0.2
            } else {
                0.0
            };
            actions.push(act);
            rewards.push(r);
            total_reward += r;
            total_samples += 1;
        }
        let mean_r = rewards.iter().sum::<f32>() / (group_size as f32);
        let var_r = rewards
            .iter()
            .map(|r| (r - mean_r) * (r - mean_r))
            .sum::<f32>()
            / (group_size as f32);
        let std_r = (var_r + 1e-6).sqrt();
        let inv_bg = 1.0 / ((batch_size * group_size) as f32);
        let out_row = &mut dlogits[b * ALG_NUM_CLASSES..(b + 1) * ALG_NUM_CLASSES];
        for (&act, &r) in actions.iter().zip(rewards.iter()) {
            let adv = ((r - mean_r) / std_r) * inv_bg;
            for j in 0..ALG_NUM_CLASSES {
                out_row[j] += adv * p_row[j];
            }
            out_row[act] -= adv;
        }
    }

    let w_t = Tensor::from_vec(dlogits, [batch_size, ALG_NUM_CLASSES], device)?;
    let rl_loss = logits.mul(&w_t)?.sum_all()?;
    let lv = rl_loss.to_scalar()?;
    rl_loss.backward()?;
    let _ = clip_grad_norm(params, 1.0)?;
    opt.step(lr)?;
    device.flush();

    Ok((lv, total_reward / total_samples.max(1) as f32))
}

const EASY_ENGLISH_PROBES: [&str; 12] = [
    "the",
    "hello there",
    "once upon a time",
    "a little dog ran",
    "the sky is blue",
    "good morning friend",
    "she opened the door",
    "it was a sunny day",
    "cats like to sleep",
    "he walked to school",
    "thank you very much",
    "the river is calm",
];

/// Measure average adaptive focus loops used on normal English vs Easy Math vs Hard Algebra/Logic!
pub fn eval_focus_loops(model: &AlgebraBrain) -> Result<(f32, f32, f32)> {
    let mut eng_sum = 0.0f32;
    for &p in &EASY_ENGLISH_PROBES {
        let (_, _, loops, _) = model.predict_with_focus(p)?;
        eng_sum += loops as f32;
    }
    let mut rng = Rng::seed_from_u64(4242);
    let mut easy_sum = 0.0f32;
    let mut easy_n = 0usize;
    let mut hard_sum = 0.0f32;
    let mut hard_n = 0usize;
    for _ in 0..80 {
        let p = generate_problem(&mut rng, true);
        let (_, _, loops, _) = model.predict_with_focus(&p.prompt)?;
        match p.kind {
            ProblemKind::Arithmetic => {
                easy_sum += loops as f32;
                easy_n += 1;
            }
            ProblemKind::Algebra2Step | ProblemKind::WordMath | ProblemKind::Logic => {
                hard_sum += loops as f32;
                hard_n += 1;
            }
            _ => {}
        }
    }
    Ok((
        eng_sum / EASY_ENGLISH_PROBES.len() as f32,
        easy_sum / easy_n.max(1) as f32,
        hard_sum / hard_n.max(1) as f32,
    ))
}

/// Full Stage-1 (SFT Pattern + Focus Exit Gate Bootstrap) + Stage-2 (GRPO Verifiable RL) training
/// & strictly unseen 250-problem Math + Logic + Focus-Gate benchmark!
pub fn train_and_bench_algebra_rl_seed(
    device: &Device,
    sft_steps: usize,
    rl_steps: usize,
    seed: u64,
    label: &str,
) -> Result<(VarMap, AlgebraBrain, AlgebraEvalScores, AlgebraEvalScores)> {
    let vm = VarMap::with_seed(device.clone(), seed);
    let n_loops = 6usize;
    let model = AlgebraBrain::new(192, n_loops, vm.builder())?;
    let params = vm.params();
    let mut opt = AdamW::new(params.clone(), AdamWConfig::default());
    let mut rng = Rng::seed_from_u64(seed ^ 0x55AA);

    let s0 = eval_unseen_algebra(&model, 250, 9999)?;
    println!("==========================================================================================");
    println!("  {label} (Stage-1 SFT + Focus Gate -> Stage-2 GRPO RL)");
    println!("  Device: {} | Model: Looped MathLogicBrain (d=192, max_loops={n_loops}, {} params)", device.name(), vm.num_params());
    println!("  Step 0 (untrained) -> Unseen Overall: {:5.1}% (Arith {:4.1}% | Alg1 {:4.1}% | Alg2 {:4.1}% | Word {:4.1}% | Logic {:4.1}%)",
        s0.total_acc, s0.arithmetic_acc, s0.algebra_1step_acc, s0.algebra_2step_acc, s0.word_math_acc, s0.logic_acc);

    // Stage 1: SFT on endless procedural equation, typo word-problem & formal logic stream
    // PLUS PonderNet-calibrated Focus Exit Gate supervision (solves Trap #4: Focus-Loop Collapse!)
    let t0 = Instant::now();
    let sched = CosineSchedule::new(2.5e-3, 3.0e-4, (sft_steps / 12).max(30), sft_steps);
    let bs = 48usize;
    for s in 0..sft_steps {
        let mut ids = Vec::with_capacity(bs * ALG_SEQ_LEN);
        let mut ans = Vec::with_capacity(bs);
        let mut target_exit_loop = Vec::with_capacity(bs);
        for bi in 0..bs {
            if bi % 8 == 0 {
                // Inject normal English non-math tokens -> teach Focus Exit Gate to exit on loop 0!
                let ep = EASY_ENGLISH_PROBES[rng.next_usize(EASY_ENGLISH_PROBES.len())];
                ids.extend_from_slice(&encode_eq(ep));
                ans.push(u32::MAX); // ignore_index for class CE, only train exit_gate!
                target_exit_loop.push(0usize);
            } else {
                let p = generate_problem(&mut rng, false);
                let t_loop = match p.kind {
                    ProblemKind::Arithmetic => 2usize,
                    ProblemKind::Algebra1Step => 3usize,
                    ProblemKind::WordMath => 4usize,
                    ProblemKind::Algebra2Step | ProblemKind::Logic => 5usize,
                };
                ids.extend_from_slice(&p.tokens);
                ans.push(p.answer);
                target_exit_loop.push(t_loop);
            }
        }
        opt.zero_grad();
        let (logits, _, exit_logits) = model.forward_full(&ids, bs)?;
        let ce_loss = logits.cross_entropy(&ans, u32::MAX)?;

        // Focus Exit Gate loss: push logit negative (-2.5) before target loop, positive (+2.5) at/after!
        let mut gate_loss: Option<Tensor> = None;
        for (l, g_l) in exit_logits.iter().enumerate() {
            let tgt: Vec<f32> = target_exit_loop
                .iter()
                .map(|&tl| if l >= tl { 2.5f32 } else { -2.5f32 })
                .collect();
            let tgt_t = Tensor::from_vec(tgt, [bs, 1], device)?;
            let d = g_l.sub(&tgt_t)?;
            let mse = d.mul(&d)?.mean_all()?;
            gate_loss = Some(match gate_loss {
                None => mse,
                Some(acc) => acc.add(&mse)?,
            });
        }
        let total_loss = if let Some(gl) = gate_loss {
            ce_loss.add(&gl.scale(0.08)?)?
        } else {
            ce_loss
        };
        total_loss.backward()?;
        let _ = clip_grad_norm(&params, 1.0)?;
        opt.step(sched.lr_at(s))?;
        device.flush();
    }
    device.sync();
    let s1 = eval_unseen_algebra(&model, 250, 9999)?;
    let (eng_l, easy_l, hard_l) = eval_focus_loops(&model)?;
    println!(
        "  After Stage-1 SFT ({sft_steps} steps in {:.1}s) -> Unseen Overall: {:5.1}% (Arith {:4.1}% | Alg1 {:4.1}% | Alg2 {:4.1}% | Word {:4.1}% | Logic {:4.1}%)",
        t0.elapsed().as_secs_f32(), s1.total_acc, s1.arithmetic_acc, s1.algebra_1step_acc, s1.algebra_2step_acc, s1.word_math_acc, s1.logic_acc
    );
    println!(
        "  Adaptive Focus Exit Gate Loops -> Normal English: {:.2} loops | Easy Math: {:.2} loops | Hard Algebra/Logic: {:.2} loops",
        eng_l, easy_l, hard_l
    );

    // Stage 2: GRPO Reinforcement Learning on verifiable procedural math, algebra & logic!
    let t_rl = Instant::now();
    let mut avg_rew = 0.0f32;
    for s in 0..rl_steps {
        let lr = 4.5e-4 * (1.0 - 0.5 * (s as f32 / rl_steps.max(1) as f32));
        let (_loss, rew) = grpo_rl_step(&model, &params, &mut opt, 32, 6, lr, &mut rng, device)?;
        avg_rew += rew / rl_steps.max(1) as f32;
    }
    device.sync();
    let s2 = eval_unseen_algebra(&model, 250, 9999)?;
    println!(
        "  After Stage-2 GRPO RL ({rl_steps} steps, G=6 in {:.1}s, mean_rew={:.3}) -> Unseen Overall: {:5.1}% (Arith {:4.1}% | Alg1 {:4.1}% | Alg2 {:4.1}% | Word {:4.1}% | Logic {:4.1}%)",
        t_rl.elapsed().as_secs_f32(), avg_rew, s2.total_acc, s2.arithmetic_acc, s2.algebra_1step_acc, s2.algebra_2step_acc, s2.word_math_acc, s2.logic_acc
    );
    println!("==========================================================================================");
    Ok((vm, model, s1, s2))
}

pub fn train_and_bench_algebra_rl(
    device: &Device,
    sft_steps: usize,
    rl_steps: usize,
) -> Result<(VarMap, AlgebraBrain, AlgebraEvalScores, AlgebraEvalScores)> {
    train_and_bench_algebra_rl_seed(device, sft_steps, rl_steps, 777, "Smart Looped Math & Logic Cortex")
}

/// Live "Awake-TTT + Local-ALICE DiLoCo" Online Self-Improvement Telemetry & Replay State!
#[derive(Clone, Debug, Serialize)]
pub struct AwakeTttStatus {
    pub awake_steps_completed: usize,
    pub grpo_rollouts_verified: usize,
    pub alice_local_syncs: usize,
    pub replay_mistakes_buffered: usize,
    pub latest_unseen_algebra_acc: f32,
    pub latest_scores: AlgebraEvalScores,
    pub last_updated_secs_ago: u64,
}

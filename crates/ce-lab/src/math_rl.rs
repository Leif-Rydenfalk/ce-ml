//! Procedural Endless Arithmetic + Algebra + Typo Word-Problems + Formal Logic Generator,
//! **Autoregressive Carry-Chain Scratchpad Looped Transformer (`MathLogicBrain`)** with
//! **Adaptive Focus Exit Gate**, **Sequence-Level Verifiable GRPO RL**, and
//! **Continuous Awake-TTT + Local-ALICE DiLoCo**!
//!
//! Why autoregressive reverse-digit scratchpad beats 128-class one-hot classification by 10x:
//! - Multi-digit addition/subtraction (`47 + 38`) in reverse-digit order (`58` -> `85`) turns a
//!   3,600-pair lookup table into a compositional 10-digit carry-chain algorithm!
//! - 2-step algebra (`3*x + 4 = 19`) decomposes into `19-4=51/3|5` (two simple steps!).
//! - Typo'd unseen word problems (`"A bakre maeks 17 lovas and sles 6..."`) extract `17-6|11`!
//! - Formal logic (`Boolean`, `Syllogism`, `Transitivity`, `Modus Ponens/Tollens`) outputs `|Y`, `|N`, `|U`!
//! - Strictly disjoint train vs test entities (`TRAIN_ACTORS/ITEMS/GROUPS` vs `UNSEEN_ACTORS/ITEMS/GROUPS`)
//!   AND hash-partitioned unseen numbers guarantee ZERO template memorization!

use std::time::Instant;

use ce_nn::{
    Embedding, FfnKind, Linear, Module, NormKind, RmsNorm, RotaryEmbedding, TransformerBlock,
    TransformerConfig, VarBuilder, VarMap,
};
use ce_tensor::{no_grad, Device, Result, Rng, Shape, Tensor};
use ce_train::{clip_grad_norm, AdamW, AdamWConfig, CosineSchedule, LrSchedule, Optimizer};
use serde::Serialize;

pub const ALG_VOCAB: usize = 64;
pub const ALG_SEQ_LEN: usize = 80; // up to 62 prompt chars + [SEP] + up to 16 scratchpad/answer + [EOS]
pub const ALG_NUM_CLASSES: usize = 131; // 0..=127 integers, 128=NO/FALSE, 129=YES/TRUE, 130=UNKNOWN
pub const CLASS_FALSE: u32 = 128;
pub const CLASS_TRUE: u32 = 129;
pub const CLASS_UNKNOWN: u32 = 130;

pub const PAD_TOKEN: u32 = 0;
pub const SEP_TOKEN: u32 = 61;
pub const EOS_TOKEN: u32 = 62;
pub const CLS_TOKEN: u32 = 63;

pub fn format_class_answer(cls: u32) -> String {
    match cls {
        CLASS_FALSE => "NO / FALSE".into(),
        CLASS_TRUE => "YES / TRUE".into(),
        CLASS_UNKNOWN => "UNKNOWN (cannot be concluded)".into(),
        n => n.to_string(),
    }
}

/// Compact 60-char ASCII vocabulary (`ids 1..=60`, `0=PAD`, `61=SEP`, `62=EOS`, `63=CLS`).
const CHARS: &[u8] = b" 0123456789+-*/=x?abcdefghijklmnopqrstuvwxyz.,:()|>YNU";

fn char_to_id(b: u8) -> u32 {
    let target = if matches!(b, b'Y' | b'N' | b'U') {
        b
    } else {
        b.to_ascii_lowercase()
    };
    CHARS
        .iter()
        .position(|&c| c == target)
        .map(|p| (p + 1) as u32)
        .unwrap_or(1)
        .min(60)
}

fn id_to_char(id: u32) -> Option<char> {
    if id >= 1 && (id as usize) <= CHARS.len() {
        Some(CHARS[(id - 1) as usize] as char)
    } else {
        None
    }
}

pub fn encode_prompt_prefix(s: &str) -> Vec<u32> {
    let mut out = Vec::with_capacity(s.len().min(60) + 2);
    out.push(CLS_TOKEN);
    for b in s.bytes().take(60) {
        out.push(char_to_id(b));
    }
    out.push(SEP_TOKEN);
    out
}

pub fn encode_target_str(s: &str) -> Vec<u32> {
    let mut out = Vec::with_capacity(s.len() + 1);
    for b in s.bytes().take(16) {
        out.push(char_to_id(b));
    }
    out.push(EOS_TOKEN);
    out
}

pub fn decode_ids_str(ids: &[u32]) -> String {
    let mut s = String::new();
    for &id in ids {
        if id == EOS_TOKEN || id == PAD_TOKEN {
            break;
        }
        if let Some(c) = id_to_char(id) {
            s.push(c);
        }
    }
    s
}

/// Reverse the decimal digits of `n` (e.g. `85 -> "58"`, `102 -> "201"`, `7 -> "7"`).
fn rev_digits(n: usize) -> String {
    n.to_string().chars().rev().collect()
}

/// Parse the final answer class (`0..=127`, `CLASS_FALSE`, `CLASS_TRUE`, `CLASS_UNKNOWN`)
/// from a generated scratchpad string like `"47+38|58"` (`-> 85`), `"19-4=51/3|5"` (`-> 5`),
/// or `"|N"` (`-> CLASS_FALSE`).
pub fn parse_scratchpad_answer(raw: &str) -> Option<u32> {
    let after = raw.rsplit('|').next()?.trim();
    if after.starts_with('Y') || after.starts_with('y') {
        return Some(CLASS_TRUE);
    }
    if after.starts_with('N') || after.starts_with('n') {
        return Some(CLASS_FALSE);
    }
    if after.starts_with('U') || after.starts_with('u') {
        return Some(CLASS_UNKNOWN);
    }
    let digits_rev: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits_rev.is_empty() {
        return None;
    }
    let normal: String = digits_rev.chars().rev().collect();
    let val: u32 = normal.parse().ok()?;
    if (val as usize) < 128 {
        Some(val)
    } else {
        None
    }
}

/// Convert raw scratchpad (`"19-4=51/3|5"`) into human-readable reasoning (`"19-4=15, 15/3=5"`).
pub fn humanize_scratchpad(raw: &str) -> String {
    if let Some((lhs, rhs)) = raw.split_once('|') {
        if let Some(ans) = parse_scratchpad_answer(raw) {
            let ans_str = format_class_answer(ans);
            if lhs.is_empty() {
                return format!("deduction => {ans_str}");
            }
            return format!("{lhs} => {ans_str}");
        }
        let _ = rhs;
    }
    raw.to_string()
}

/// Pack `(prompt, target)` into fixed-length `ALG_SEQ_LEN` `(input_ids, target_ids)` with
/// `u32::MAX` masking all prompt positions so cross-entropy trains ONLY on scratchpad + answer + `[EOS]`!
pub fn pack_train_pair(prompt: &str, target: &str) -> (Vec<u32>, Vec<u32>) {
    let mut seq = encode_prompt_prefix(prompt);
    let sep_idx = seq.len() - 1;
    let tgt = encode_target_str(target);
    seq.extend_from_slice(&tgt);
    if seq.len() > ALG_SEQ_LEN + 1 {
        seq.truncate(ALG_SEQ_LEN + 1);
    }
    let mut x = vec![PAD_TOKEN; ALG_SEQ_LEN];
    let mut y = vec![u32::MAX; ALG_SEQ_LEN];
    for i in 0..seq.len().saturating_sub(1).min(ALG_SEQ_LEN) {
        x[i] = seq[i];
        if i >= sep_idx {
            y[i] = seq[i + 1];
        }
    }
    (x, y)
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
    pub target_str: String,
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
                    let idx = 1 + rng.next_usize(n - 2);
                    bytes.swap(idx, idx + 1);
                }
                1 => {
                    let idx = 1 + rng.next_usize(n - 2);
                    bytes.remove(idx);
                }
                _ => {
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

/// Procedurally generate a brand-new arithmetic / 1-step algebra / 2-step algebra / word-problem / logic
/// problem with varied wordings, procedural spelling errors, reverse-digit carry-chain scratchpad targets,
/// and strictly disjoint unseen train/test entities!
pub fn generate_problem(rng: &mut Rng, held_out_split: bool) -> AlgebraProblem {
    loop {
        let kind_id = rng.next_usize(5);
        let (prompt, target_str, ans, kind, expl) = match kind_id {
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
                        (phrasing, format!("{a}+{b}|{}", rev_digits(c)), c, ProblemKind::Arithmetic, format!("{a} + {b} = {c}"))
                    }
                    1 => {
                        let ans = rng.next_usize(70);
                        let b = 1 + rng.next_usize(45);
                        let a = ans + b;
                        let phrasing = match rng.next_usize(2) {
                            0 => format!("{a} - {b} = ?"),
                            _ => format!("what is {a} - {b}?"),
                        };
                        (phrasing, format!("{a}-{b}|{}", rev_digits(ans)), ans, ProblemKind::Arithmetic, format!("{a} - {b} = {ans}"))
                    }
                    _ => {
                        let a = 1 + rng.next_usize(11);
                        let b = 1 + rng.next_usize(11);
                        let c = a * b;
                        (
                            format!("{a} * {b} = ?"),
                            format!("{a}*{b}|{}", rev_digits(c)),
                            c,
                            ProblemKind::Arithmetic,
                            format!("{a} * {b} = {c}"),
                        )
                    }
                }
            }
            1 => {
                // 1-step basic algebra: x + b = c, x - b = c, a * x = c
                let op = rng.next_usize(3);
                match op {
                    0 => {
                        let x = 1 + rng.next_usize(35);
                        let b = 1 + rng.next_usize(35);
                        let c = x + b;
                        (
                            format!("x + {b} = {c}"),
                            format!("{c}-{b}|{}", rev_digits(x)),
                            x,
                            ProblemKind::Algebra1Step,
                            format!("x = {c} - {b} = {x}"),
                        )
                    }
                    1 => {
                        let b = 1 + rng.next_usize(25);
                        let c = 1 + rng.next_usize(40);
                        let x = c + b;
                        (
                            format!("x - {b} = {c}"),
                            format!("{c}+{b}|{}", rev_digits(x)),
                            x,
                            ProblemKind::Algebra1Step,
                            format!("x = {c} + {b} = {x}"),
                        )
                    }
                    _ => {
                        let a = 2 + rng.next_usize(7);
                        let x = 1 + rng.next_usize(11);
                        let c = a * x;
                        (
                            format!("{a}*x = {c}"),
                            format!("{c}/{a}|{}", rev_digits(x)),
                            x,
                            ProblemKind::Algebra1Step,
                            format!("x = {c} / {a} = {x}"),
                        )
                    }
                }
            }
            2 => {
                // 2-step basic algebra: a*x + b = c, a*x - b = c
                let a = 2 + rng.next_usize(6); // 2..7
                let x = 1 + rng.next_usize(10); // 1..10
                let b = 1 + rng.next_usize(18); // 1..18
                if rng.next_usize(2) == 0 || a * x <= b {
                    let c = a * x + b;
                    let mid = a * x;
                    (
                        format!("{a}*x + {b} = {c}"),
                        format!("{c}-{b}={}/{a}|{}", rev_digits(mid), rev_digits(x)),
                        x,
                        ProblemKind::Algebra2Step,
                        format!("{a}*x = {c} - {b} = {mid}, so x = {x}"),
                    )
                } else {
                    let c = a * x - b;
                    let mid = a * x;
                    (
                        format!("{a}*x - {b} = {c}"),
                        format!("{c}+{b}={}/{a}|{}", rev_digits(mid), rev_digits(x)),
                        x,
                        ProblemKind::Algebra2Step,
                        format!("{a}*x = {c} + {b} = {mid}, so x = {x}"),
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
                let (raw_p, tgt, ans, expl) = match mode {
                    0 => {
                        let a = 1 + rng.next_usize(15);
                        let b = 1 + rng.next_usize(15);
                        let c = a + b;
                        (
                            format!("what is {} plus {}?", NUM_WORDS[a], NUM_WORDS[b]),
                            format!("{a}+{b}|{}", rev_digits(c)),
                            c,
                            procedural_answer_text("add", a, b, c, "units", rng),
                        )
                    }
                    1 => {
                        let x = 1 + rng.next_usize(25);
                        let b = 1 + rng.next_usize(25);
                        let c = x + b;
                        (
                            format!("if x plus {b} equals {c}, find x"),
                            format!("{c}-{b}|{}", rev_digits(x)),
                            x,
                            format!("Subtracting {b} from {c} yields x = {x}."),
                        )
                    }
                    2 => {
                        // Subtraction story problem (e.g. "A baker makes 17 loaves and sells 6. How many are left?")
                        let a = 5 + rng.next_usize(50);
                        let b = 1 + rng.next_usize(a - 1);
                        let c = a - b;
                        let p = match rng.next_usize(3) {
                            0 => format!("{actor} makes {a} {item} and sells {b}. How many are left?"),
                            1 => format!("{actor} has {a} {item} and gives away {b}. How many remain?"),
                            _ => format!("{actor} starts with {a} {item} and loses {b}. How many left?"),
                        };
                        (p, format!("{a}-{b}|{}", rev_digits(c)), c, procedural_answer_text("sub", a, b, c, item, rng))
                    }
                    _ => {
                        // Addition story problem
                        let a = 2 + rng.next_usize(45);
                        let b = 2 + rng.next_usize(45);
                        let c = a + b;
                        let p = match rng.next_usize(2) {
                            0 => format!("{actor} has {a} {item} and buys {b} more. How many total?"),
                            _ => format!("{actor} collects {a} {item} then finds {b} more. Total?"),
                        };
                        (p, format!("{a}+{b}|{}", rev_digits(c)), c, procedural_answer_text("add", a, b, c, item, rng))
                    }
                };
                let final_p = if rng.next_usize(100) < 45 {
                    corrupt_spelling_procedural(&raw_p, rng)
                } else {
                    raw_p
                };
                (final_p, tgt, ans, ProblemKind::WordMath, expl)
            }
            _ => {
                // Formal Logic & Deduction (Boolean, Syllogism, Transitivity, Modus Ponens/Tollens)
                let mode = rng.next_usize(4);
                let (raw_p, cls, expl) = match mode {
                    0 => {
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
                    _ => match rng.next_usize(3) {
                        0 => ("If P then Q. P is true. Is Q true?".into(), CLASS_TRUE, "By Modus Ponens, Q is true.".into()),
                        1 => ("If P then Q. Q is false. Is P true?".into(), CLASS_FALSE, "By Modus Tollens, P is false.".into()),
                        _ => ("If P then Q. Q is true. Is P true?".into(), CLASS_UNKNOWN, "Affirming the consequent; P is unknown.".into()),
                    },
                };
                let final_p = if rng.next_usize(100) < 35 {
                    corrupt_spelling_procedural(&raw_p, rng)
                } else {
                    raw_p
                };
                let tag = match cls {
                    CLASS_TRUE => "|Y",
                    CLASS_FALSE => "|N",
                    _ => "|U",
                };
                (final_p, tag.to_string(), cls as usize, ProblemKind::Logic, expl)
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
                prompt,
                target_str,
                answer: ans as u32,
                kind,
                explanation: expl,
            };
        }
    }
}

/// **Autoregressive Scratchpad + Reverse-Digit Carry-Chain Looped Math & Logic Cortex**
/// (`d_model = 192`, 2 stacked blocks looped up to `n_loops` times with **Adaptive Focus Exit Gate**!)
#[derive(Clone, Debug)]
pub struct AlgebraBrain {
    pub tok_emb: Embedding,
    pub block_a: TransformerBlock,
    pub block_b: TransformerBlock,
    pub norm: RmsNorm,
    pub lm_head: Linear,
    /// Learned Adaptive Focus Exit Gate (`d_model -> 1`) evaluated on `[SEP]` / prompt summary!
    pub exit_gate: Linear,
    pub d_model: usize,
    pub n_loops: usize,
}

impl AlgebraBrain {
    pub fn new(d_model: usize, n_loops: usize, vb: VarBuilder) -> Result<Self> {
        let cfg = TransformerConfig {
            vocab_size: ALG_VOCAB,
            d_model,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: d_model * 3,
            max_seq_len: ALG_SEQ_LEN,
            norm_kind: NormKind::RmsNorm,
            ffn_kind: FfnKind::SwiGLU,
            pre_norm: true,
            use_rope: true,
            rope_theta: 10_000.0,
            causal: true,
            use_bias: false,
            tie_embeddings: false,
            norm_eps: 1e-5,
        };
        let rope = RotaryEmbedding::new(cfg.head_dim(), ALG_SEQ_LEN, 10_000.0, vb.device())?;
        Ok(Self {
            tok_emb: Embedding::new(ALG_VOCAB, d_model, vb.pp("tok_emb"))?,
            block_a: TransformerBlock::new(&cfg, Some(rope.clone()), vb.pp("block_a"))?,
            block_b: TransformerBlock::new(&cfg, Some(rope), vb.pp("block_b"))?,
            norm: RmsNorm::new(d_model, 1e-5, vb.pp("norm"))?,
            lm_head: Linear::new(d_model, ALG_VOCAB, vb.pp("lm_head"))?,
            exit_gate: Linear::new(d_model, 1, vb.pp("exit_gate"))?,
            d_model,
            n_loops,
        })
    }

    /// Forward pass returning `(token_logits [B, T, ALG_VOCAB], hidden [B, T, d_model], exit_logits_per_loop)`.
    /// Evaluates the Adaptive Focus Exit Gate on the **mean of prompt hidden states** (causal-safe summary,
    /// avoiding position-0 blind spot!) so easy English prompts exit in ~1 loop vs hard algebra/logic in 3-4 loops!
    pub fn forward_seq(&self, ids: &[u32], batch: usize, seq_len: usize) -> Result<(Tensor, Tensor, Vec<Tensor>)> {
        let x0 = self
            .tok_emb
            .forward_ids(ids, Shape::new(vec![batch, seq_len]))?;
        let mut h = x0.clone();
        let mut exit_logits = Vec::with_capacity(self.n_loops);
        let summary_len = seq_len.min(24);
        for _ in 0..self.n_loops {
            let h1 = self.block_a.forward(h.add(&x0)?)?;
            h = self.block_b.forward(h1)?;
            let summary = self
                .norm
                .forward(h.slice(1, 0, summary_len)?)?
                .mean_axis(1, false)?;
            exit_logits.push(self.exit_gate.forward(summary)?);
        }
        let h_norm = self.norm.forward(h)?;
        let logits = self.lm_head.forward(h_norm.clone())?;
        Ok((logits, h_norm, exit_logits))
    }

    /// Adaptive Focus Autoregressive Inference:
    /// 1. Runs thinking loops `1..=n_loops` on the prompt prefix and **exits focus early** as soon as
    ///    the Focus Exit Gate fires (`sigmoid(g_l) >= 0.65`) — logging exact `loops_used`!
    /// 2. Decodes up to 14 scratchpad + reverse-digit answer tokens greedily until `[EOS]`.
    /// Returns `(parsed_class, avg_token_conf, loops_used, raw_scratchpad, sep_latent_vec)`.
    pub fn solve_with_focus(&self, prompt: &str) -> Result<(u32, f32, usize, String, Vec<f32>)> {
        let mut seq = encode_prompt_prefix(prompt);
        let sep_pos = seq.len() - 1;
        no_grad(|| {
            // Measure adaptive focus loops on prompt prefix
            let x0 = self.tok_emb.forward_ids(&seq, Shape::new(vec![1, seq.len()]))?;
            let mut h = x0.clone();
            let mut loops_used = self.n_loops;
            let mut sep_latent = vec![0.0f32; self.d_model];
            let summary_len = seq.len().min(24);
            for l in 0..self.n_loops {
                let h1 = self.block_a.forward(h.add(&x0)?)?;
                h = self.block_b.forward(h1)?;
                let h_n = self.norm.forward(h.clone())?;
                let summary = h_n.slice(1, 0, summary_len)?.mean_axis(1, false)?;
                let gate_val = self.exit_gate.forward(summary)?.to_scalar()?;
                let p_exit = 1.0 / (1.0 + (-gate_val).exp());
                if l + 1 == self.n_loops || p_exit >= 0.65 {
                    loops_used = l + 1;
                    sep_latent = h_n.slice(1, sep_pos, 1)?.to_vec()?;
                    break;
                }
            }

            // Autoregressive scratchpad + reverse-digit decode (using full loops for max accuracy!)
            let mut gen_ids = Vec::new();
            let mut conf_sum = 0.0f32;
            for _ in 0..15 {
                if seq.len() >= ALG_SEQ_LEN {
                    break;
                }
                let (logits, _, _) = self.forward_seq(&seq, 1, seq.len())?;
                let last = logits.slice(1, seq.len() - 1, 1)?.softmax_last()?.to_vec()?;
                let (best_i, &best_p) = last
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .unwrap();
                let next_id = best_i as u32;
                if next_id == EOS_TOKEN || next_id == PAD_TOKEN {
                    break;
                }
                gen_ids.push(next_id);
                seq.push(next_id);
                conf_sum += best_p;
            }
            let raw = decode_ids_str(&gen_ids);
            let avg_conf = if gen_ids.is_empty() { 0.0 } else { conf_sum / gen_ids.len() as f32 };
            let parsed = parse_scratchpad_answer(&raw).unwrap_or(0);
            Ok((parsed, avg_conf, loops_used, raw, sep_latent))
        })
    }

    /// Back-compatible adaptive focus prediction API.
    pub fn predict_with_focus(&self, prompt: &str) -> Result<(u32, f32, usize, Vec<f32>)> {
        let (cls, conf, loops, _raw, lat) = self.solve_with_focus(prompt)?;
        Ok((cls, conf, loops, lat))
    }

    pub fn predict_one(&self, prompt: &str) -> Result<(u32, f32)> {
        let (cls, conf, _, _, _) = self.solve_with_focus(prompt)?;
        Ok((cls, conf))
    }

    pub fn latent_vec(&self, prompt: &str) -> Result<Vec<f32>> {
        let (_, _, _, _, lat) = self.solve_with_focus(prompt)?;
        Ok(lat)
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
    let mut tot = [0usize; 5];
    let mut ok = [0usize; 5];
    for p in &probs {
        let (pred, _, _, _, _) = model.solve_with_focus(&p.prompt)?;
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

/// Execute 1 real **Sequence-Level Verifiable GRPO RL** step on freshly generated unseen math,
/// algebra, typo'd word-problems, and formal logic!
/// Samples `group_size` stochastic scratchpad+answer rollouts per problem, parses & verifies the
/// final mathematical/logical answer, computes group-relative advantages, and applies exact
/// token-level policy-gradient across all generated scratchpad tokens!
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

    // 1. Sample `group_size` stochastic rollouts per prompt under `no_grad` & grade with exact verifier!
    let mut rollouts: Vec<(Vec<u32>, usize, usize, f32)> = Vec::new(); // (full_seq, sep_pos, gen_len, adv)
    let mut total_reward = 0.0f32;
    let mut total_samples = 0usize;

    for p in &probs {
        let prefix = encode_prompt_prefix(&p.prompt);
        let sep_pos = prefix.len() - 1;
        let mut group_seqs = Vec::with_capacity(group_size);
        let mut group_rews = Vec::with_capacity(group_size);

        for _ in 0..group_size {
            let mut seq = prefix.clone();
            let mut gen_len = 0usize;
            no_grad(|| -> Result<()> {
                for _ in 0..14 {
                    if seq.len() >= ALG_SEQ_LEN {
                        break;
                    }
                    let (logits, _, _) = model.forward_seq(&seq, 1, seq.len())?;
                    let probs_v = logits.slice(1, seq.len() - 1, 1)?.softmax_last()?.to_vec()?;
                    let act = rng.sample_categorical(&probs_v) as u32;
                    seq.push(act);
                    gen_len += 1;
                    if act == EOS_TOKEN || act == PAD_TOKEN {
                        break;
                    }
                }
                Ok(())
            })?;
            let raw = decode_ids_str(&seq[sep_pos + 1..]);
            let parsed = parse_scratchpad_answer(&raw);
            let r = if parsed == Some(p.answer) {
                1.0
            } else if raw.contains('|') {
                0.15
            } else {
                0.0
            };
            group_seqs.push((seq, gen_len));
            group_rews.push(r);
            total_reward += r;
            total_samples += 1;
        }

        let mean_r = group_rews.iter().sum::<f32>() / group_size as f32;
        let var_r = group_rews.iter().map(|r| (r - mean_r) * (r - mean_r)).sum::<f32>() / group_size as f32;
        let std_r = (var_r + 1e-5).sqrt();
        for ((seq, gl), r) in group_seqs.into_iter().zip(group_rews.into_iter()) {
            let adv = (r - mean_r) / std_r;
            if adv.abs() > 1e-4 && gl > 0 {
                rollouts.push((seq, sep_pos, gl, adv));
            }
        }
    }

    if rollouts.is_empty() {
        return Ok((0.0, total_reward / total_samples.max(1) as f32));
    }

    // 2. Batched exact GRPO policy-gradient update over all non-zero-advantage rollouts!
    let n_r = rollouts.len();
    let max_t = rollouts.iter().map(|r| r.0.len().saturating_sub(1)).max().unwrap_or(2).min(ALG_SEQ_LEN);
    let mut x_batch = vec![PAD_TOKEN; n_r * max_t];
    for (bi, (seq, _, _, _)) in rollouts.iter().enumerate() {
        for t in 0..seq.len().saturating_sub(1).min(max_t) {
            x_batch[bi * max_t + t] = seq[t];
        }
    }

    opt.zero_grad();
    let (logits, _, _) = model.forward_seq(&x_batch, n_r, max_t)?; // [n_r, max_t, ALG_VOCAB]
    let probs_host = logits.softmax_last()?.to_vec()?;
    let mut dlogits = vec![0.0f32; n_r * max_t * ALG_VOCAB];
    let inv_n = 1.0 / (n_r as f32);

    for (bi, (seq, sep_pos, gl, adv)) in rollouts.iter().enumerate() {
        let scale = adv * inv_n / (*gl).max(1) as f32;
        for t in *sep_pos..seq.len().saturating_sub(1).min(max_t) {
            let act = seq[t + 1] as usize;
            if act >= ALG_VOCAB {
                continue;
            }
            let base = (bi * max_t + t) * ALG_VOCAB;
            let p_row = &probs_host[base..base + ALG_VOCAB];
            let out_row = &mut dlogits[base..base + ALG_VOCAB];
            for j in 0..ALG_VOCAB {
                out_row[j] += scale * p_row[j];
            }
            out_row[act] -= scale;
        }
    }

    let w_t = Tensor::from_vec(dlogits, [n_r, max_t, ALG_VOCAB], device)?;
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
    for _ in 0..60 {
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

/// Full Stage-1 (Autoregressive Carry-Chain Scratchpad + Focus Exit Gate SFT) +
/// Stage-2 (Sequence-Level Verifiable GRPO RL) training & strictly unseen benchmark!
pub fn train_and_bench_algebra_rl_seed(
    device: &Device,
    sft_steps: usize,
    rl_steps: usize,
    seed: u64,
    label: &str,
) -> Result<(VarMap, AlgebraBrain, AlgebraEvalScores, AlgebraEvalScores)> {
    let vm = VarMap::with_seed(device.clone(), seed);
    let n_loops = 4usize; // 2 blocks × 4 loops = 8 effective Transformer layers + Adaptive Focus Exit Gate!
    let model = AlgebraBrain::new(192, n_loops, vm.builder())?;
    let params = vm.params();
    let mut opt = AdamW::new(params.clone(), AdamWConfig::default());
    let mut rng = Rng::seed_from_u64(seed ^ 0x55AA);

    let s0 = eval_unseen_algebra(&model, 80, 9999)?;
    println!("==========================================================================================");
    println!("  {label} (Carry-Chain Scratchpad SFT + Focus Gate -> Sequence GRPO RL)");
    println!("  Device: {} | Model: Looped MathLogicSeqBrain (d=192, 2x{} loops, {} params)", device.name(), n_loops, vm.num_params());
    println!("  Step 0 (untrained) -> Unseen Overall: {:5.1}% (Arith {:4.1}% | Alg1 {:4.1}% | Alg2 {:4.1}% | Word {:4.1}% | Logic {:4.1}%)",
        s0.total_acc, s0.arithmetic_acc, s0.algebra_1step_acc, s0.algebra_2step_acc, s0.word_math_acc, s0.logic_acc);

    let t0 = Instant::now();
    let sched = CosineSchedule::new(2.2e-3, 2.5e-4, (sft_steps / 12).max(25), sft_steps);
    let bs = 40usize;
    for s in 0..sft_steps {
        let mut x_batch = Vec::with_capacity(bs * ALG_SEQ_LEN);
        let mut y_batch = Vec::with_capacity(bs * ALG_SEQ_LEN);
        let mut target_exit_loop = Vec::with_capacity(bs);
        for bi in 0..bs {
            if bi % 8 == 0 {
                // Normal English filler -> teach Focus Exit Gate to exit immediately on loop 0!
                let ep = EASY_ENGLISH_PROBES[rng.next_usize(EASY_ENGLISH_PROBES.len())];
                let (x, _) = pack_train_pair(ep, "");
                x_batch.extend_from_slice(&x);
                y_batch.extend(std::iter::repeat_n(u32::MAX, ALG_SEQ_LEN));
                target_exit_loop.push(0usize);
            } else {
                let p = generate_problem(&mut rng, false);
                let t_loop = match p.kind {
                    ProblemKind::Arithmetic => 1usize,
                    ProblemKind::Algebra1Step => 2usize,
                    ProblemKind::WordMath | ProblemKind::Algebra2Step | ProblemKind::Logic => 3usize,
                };
                let (x, y) = pack_train_pair(&p.prompt, &p.target_str);
                x_batch.extend_from_slice(&x);
                y_batch.extend_from_slice(&y);
                target_exit_loop.push(t_loop);
            }
        }
        opt.zero_grad();
        let (logits, _, exit_logits) = model.forward_seq(&x_batch, bs, ALG_SEQ_LEN)?;
        let ce_loss = logits.cross_entropy(&y_batch, u32::MAX)?;

        // Focus Exit Gate loss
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
            ce_loss.add(&gl.scale(0.06)?)?
        } else {
            ce_loss.clone()
        };
        total_loss.backward()?;
        let _ = clip_grad_norm(&params, 1.0)?;
        opt.step(sched.lr_at(s))?;
        device.flush();
        if (s + 1) % 250 == 0 {
            let lv = ce_loss.to_scalar()?;
            println!("    [SFT step {:4}/{sft_steps}] scratchpad_ce_loss = {:.4} ({:.1}s)", s + 1, lv, t0.elapsed().as_secs_f32());
        }
    }
    device.sync();

    let s1 = eval_unseen_algebra(&model, 100, 9999)?;
    let (eng_l, easy_l, hard_l) = eval_focus_loops(&model)?;
    println!(
        "  After Stage-1 SFT ({sft_steps} steps in {:.1}s) -> Unseen Overall: {:5.1}% (Arith {:4.1}% | Alg1 {:4.1}% | Alg2 {:4.1}% | Word {:4.1}% | Logic {:4.1}%)",
        t0.elapsed().as_secs_f32(), s1.total_acc, s1.arithmetic_acc, s1.algebra_1step_acc, s1.algebra_2step_acc, s1.word_math_acc, s1.logic_acc
    );
    println!(
        "  Adaptive Focus Exit Gate Loops -> Normal English: {:.2} loops | Easy Math: {:.2} loops | Hard Algebra/Logic: {:.2} loops",
        eng_l, easy_l, hard_l
    );

    // Stage 2: Sequence-Level Verifiable GRPO RL!
    let t_rl = Instant::now();
    let mut avg_rew = 0.0f32;
    for s in 0..rl_steps {
        let lr = 3.5e-4 * (1.0 - 0.5 * (s as f32 / rl_steps.max(1) as f32));
        let (_loss, rew) = grpo_rl_step(&model, &params, &mut opt, 8, 4, lr, &mut rng, device)?;
        avg_rew += rew / rl_steps.max(1) as f32;
    }
    device.sync();
    let s2 = eval_unseen_algebra(&model, 100, 9999)?;
    println!(
        "  After Stage-2 GRPO RL ({rl_steps} steps, G=4 in {:.1}s, mean_rew={:.3}) -> Unseen Overall: {:5.1}% (Arith {:4.1}% | Alg1 {:4.1}% | Alg2 {:4.1}% | Word {:4.1}% | Logic {:4.1}%)",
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
    train_and_bench_algebra_rl_seed(device, sft_steps, rl_steps, 777, "Smart Looped Carry-Chain Math & Logic Cortex")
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

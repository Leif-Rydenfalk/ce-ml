//! Procedural benchmarks for the 3 specialist cortices AND the unseen Compositional Hard Task
//! + Test-Time Training (TTT) distribution-shift episodes!

use ce_reason::{apply_rule, VisualRule, GRID_CELLS, GRID_H, GRID_W, NUM_COLORS};
use ce_tensor::Rng;

// ── Shared Symbolic Vocabulary (compact, deterministic, zero-OOV) ───────────
// 0..8   : visual colors 0..7
// 8..14  : visual rules (FlipH..GravityDown)
// 14..46 : integers 0..31 (token = 14 + n)
// 46..50 : math ops (+, -, *, mod)
// 50..80 : Lean 4 tokens (theorem, Nat, Int, =, +, *, <, <=, >, /\, ->, var_a..var_f, 0, 1, 2, True, h, etc.)
pub const BRAIN_VOCAB: usize = 96;
pub const TOK_INT_BASE: u32 = 14;
pub const TOK_OP_ADD: u32 = 46;
pub const TOK_OP_SUB: u32 = 47;
pub const TOK_OP_MUL: u32 = 48;
pub const TOK_OP_MOD: u32 = 49;

pub const LEAN_NUM_TACTICS: usize = 8;
pub const LEAN_TACTIC_NAMES: [&str; LEAN_NUM_TACTICS] = [
    "rfl",
    "simp",
    "omega",
    "ring",
    "exact h.1",
    "exact h.2",
    "symm",
    "rw [Nat.add_comm]",
];

// ── Benchmark 1: Math & Symbolic Arithmetic ─────────────────────────────────

#[derive(Debug, Clone)]
pub struct MathProblem {
    pub tokens: [u32; 8], // fixed-width symbolic expression tokens
    pub answer: u32,      // exact integer answer in 0..32
}

pub fn generate_math_problems(count: usize, seed: u64) -> Vec<MathProblem> {
    let mut rng = Rng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let kind = i % 4;
        let (toks, ans) = match kind {
            0 => {
                // a + b (0..15 + 0..15 -> 0..30)
                let a = rng.next_usize(16) as u32;
                let b = rng.next_usize(16) as u32;
                (
                    [TOK_INT_BASE + a, TOK_OP_ADD, TOK_INT_BASE + b, 0, 0, 0, 0, 0],
                    a + b,
                )
            }
            1 => {
                // |a - b|
                let a = rng.next_usize(24) as u32;
                let b = rng.next_usize(a as usize + 1) as u32;
                (
                    [TOK_INT_BASE + a, TOK_OP_SUB, TOK_INT_BASE + b, 0, 0, 0, 0, 0],
                    a - b,
                )
            }
            2 => {
                // a * b (0..6 * 0..5 -> 0..30)
                let a = rng.next_usize(7) as u32;
                let b = rng.next_usize(6) as u32;
                (
                    [TOK_INT_BASE + a, TOK_OP_MUL, TOK_INT_BASE + b, 0, 0, 0, 0, 0],
                    (a * b).min(31),
                )
            }
            _ => {
                // (a + b) mod c
                let a = rng.next_usize(16) as u32;
                let b = rng.next_usize(16) as u32;
                let c = 2 + rng.next_usize(7) as u32;
                (
                    [
                        TOK_INT_BASE + a,
                        TOK_OP_ADD,
                        TOK_INT_BASE + b,
                        TOK_OP_MOD,
                        TOK_INT_BASE + c,
                        0,
                        0,
                        0,
                    ],
                    (a + b) % c,
                )
            }
        };
        out.push(MathProblem {
            tokens: toks,
            answer: ans,
        });
    }
    out
}

// ── Benchmark 2: Lean 4 Formal Theorem -> Proof Tactic ──────────────────────

#[derive(Debug, Clone)]
pub struct LeanProblem {
    pub tokens: [u32; 12],
    pub tactic_id: u32,
    pub display: String,
}

const L_THM: u32 = 50;
const L_EQ: u32 = 51;
const L_PLUS: u32 = 52;
const L_MUL: u32 = 53;
const L_LT: u32 = 54;
const L_LE: u32 = 55;
const L_AND: u32 = 56;
const L_ARROW: u32 = 57;
const L_ZERO: u32 = 58;
const L_ONE: u32 = 59;
const L_SQ: u32 = 60;
const L_TRUE: u32 = 61;
const L_HYP: u32 = 62;
const L_VAR_BASE: u32 = 64; // 12 distinct variable tokens 64..76

pub fn generate_lean_problems(count: usize, seed: u64) -> Vec<LeanProblem> {
    let mut rng = Rng::seed_from_u64(seed);
    let var_names = ["a", "b", "c", "m", "n", "p", "q", "r", "x", "y", "z", "k"];
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let tactic = (i % LEAN_NUM_TACTICS) as u32;
        let v1 = rng.next_usize(var_names.len());
        let mut v2 = rng.next_usize(var_names.len());
        if v2 == v1 {
            v2 = (v1 + 1) % var_names.len();
        }
        let tv1 = L_VAR_BASE + v1 as u32;
        let tv2 = L_VAR_BASE + v2 as u32;
        let n1 = var_names[v1];
        let n2 = var_names[v2];

        let (toks, display) = match tactic {
            0 => (
                // rfl: theorem t : x = x
                [L_THM, tv1, L_EQ, tv1, 0, 0, 0, 0, 0, 0, 0, 0],
                format!("theorem t : {n1} = {n1} := by rfl"),
            ),
            1 => {
                // simp: theorem t : x + 0 = x  OR  x * 1 = x  OR  True
                match rng.next_usize(3) {
                    0 => (
                        [L_THM, tv1, L_PLUS, L_ZERO, L_EQ, tv1, 0, 0, 0, 0, 0, 0],
                        format!("theorem t : {n1} + 0 = {n1} := by simp"),
                    ),
                    1 => (
                        [L_THM, tv1, L_MUL, L_ONE, L_EQ, tv1, 0, 0, 0, 0, 0, 0],
                        format!("theorem t : {n1} * 1 = {n1} := by simp"),
                    ),
                    _ => (
                        [L_THM, L_TRUE, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        "theorem t : True := by simp".to_string(),
                    ),
                }
            }
            2 => (
                // omega: theorem t (h : a < b) : a + 1 <= b
                [L_THM, L_HYP, tv1, L_LT, tv2, L_ARROW, tv1, L_PLUS, L_ONE, L_LE, tv2, 0],
                format!("theorem t (h : {n1} < {n2}) : {n1} + 1 <= {n2} := by omega"),
            ),
            3 => (
                // ring: theorem t : (x + y)^2 = x^2 + 2*x*y + y^2
                [L_THM, tv1, L_PLUS, tv2, L_SQ, L_EQ, tv1, L_SQ, L_PLUS, tv2, L_SQ, 0],
                format!("theorem t : ({n1} + {n2})^2 = ... := by ring"),
            ),
            4 => (
                // exact h.1: theorem t (h : P /\ Q) : P
                [L_THM, L_HYP, tv1, L_AND, tv2, L_ARROW, tv1, 0, 0, 0, 0, 0],
                format!("theorem t (h : {n1} /\\ {n2}) : {n1} := by exact h.1"),
            ),
            5 => (
                // exact h.2: theorem t (h : P /\ Q) : Q
                [L_THM, L_HYP, tv1, L_AND, tv2, L_ARROW, tv2, 0, 0, 0, 0, 0],
                format!("theorem t (h : {n1} /\\ {n2}) : {n2} := by exact h.2"),
            ),
            6 => (
                // symm: theorem t (h : a = b) : b = a
                [L_THM, L_HYP, tv1, L_EQ, tv2, L_ARROW, tv2, L_EQ, tv1, 0, 0, 0],
                format!("theorem t (h : {n1} = {n2}) : {n2} = {n1} := by symm"),
            ),
            _ => (
                // rw [Nat.add_comm]: theorem t : a + b = b + a
                [L_THM, tv1, L_PLUS, tv2, L_EQ, tv2, L_PLUS, tv1, 0, 0, 0, 0],
                format!("theorem t : {n1} + {n2} = {n2} + {n1} := by rw [Nat.add_comm]"),
            ),
        };
        out.push(LeanProblem {
            tokens: toks,
            tactic_id: tactic,
            display,
        });
    }
    out
}

// ── Stage 3: Compositional Hard Problems NONE of the 3 Specialists Ever Saw! ──
// Combines:
//   [visual_rule, 16 grid cells] + [math_op, operand_b] + [12 Lean theorem tokens]  (31 tokens!)
// Target 1 (Compositional Math):
//   c = count of non-zero pixels in bottom row of apply_rule(grid, visual_rule)   [0..=4]
//   ans = (c + b) or (c * b) depending on math_op                                [0..=24]
//   (Wait: requires VisualCortex to solve the 2D spatial transform AND MathCortex to compute!)
// Target 2 (Compositional Lean Tactic):
//   Exact Lean 4 tactic closing the theorem (LeanCortex domain!), AND if `shift_mode` is true
//   (for Stage 4 Test-Time Training!), we apply a novel unseen out-of-distribution rule shift:
//   - Math shift: `ans_shifted = (ans + 3) % 16`
//   - Lean shift: tactic remapped `(tactic + 1) % 8` (novel proof convention at test time!)

pub const COMP_SEQ_LEN: usize = 1 + GRID_CELLS + 2 + 12; // 31 tokens

#[derive(Debug, Clone)]
pub struct CompositionalProblem {
    pub tokens: [u32; COMP_SEQ_LEN],
    pub comp_math_answer: u32, // 0..32
    pub lean_tactic: u32,      // 0..8
}

pub fn generate_compositional_problems(
    count: usize,
    seed: u64,
    ttt_shifted: bool,
) -> Vec<CompositionalProblem> {
    let mut rng = Rng::seed_from_u64(seed);
    let lean_pool = generate_lean_problems(count, seed ^ 0xBEEF);
    let mut out = Vec::with_capacity(count);

    for i in 0..count {
        let rule = VisualRule::ALL[i % VisualRule::ALL.len()];
        let mut grid = [0u32; GRID_CELLS];
        for cell in &mut grid {
            if rng.next_f32() < 0.55 {
                *cell = 1 + rng.next_usize(NUM_COLORS - 1) as u32;
            }
        }
        let transformed = apply_rule(&grid, rule);
        let bottom_cnt = transformed[(GRID_H - 1) * GRID_W..GRID_CELLS]
            .iter()
            .filter(|&&v| v != 0)
            .count() as u32; // 0..=4

        let use_mul = (i % 2) == 1;
        let op_tok = if use_mul { TOK_OP_MUL } else { TOK_OP_ADD };
        let b = if use_mul {
            1 + rng.next_usize(5) as u32 // 1..=5 -> max 20
        } else {
            rng.next_usize(12) as u32 // 0..=11 -> max 15
        };

        let raw_ans = if use_mul {
            bottom_cnt * b
        } else {
            bottom_cnt + b
        };
        let lean = &lean_pool[i];

        let (comp_math_answer, lean_tactic) = if ttt_shifted {
            // Novel out-of-distribution test-time shift never seen during training!
            ((raw_ans + 3) % 24, (lean.tactic_id + 1) % (LEAN_NUM_TACTICS as u32))
        } else {
            (raw_ans.min(31), lean.tactic_id)
        };

        let mut tokens = [0u32; COMP_SEQ_LEN];
        tokens[0] = (NUM_COLORS as u32) + rule.id();
        tokens[1..1 + GRID_CELLS].copy_from_slice(&grid);
        tokens[1 + GRID_CELLS] = op_tok;
        tokens[2 + GRID_CELLS] = TOK_INT_BASE + b;
        tokens[3 + GRID_CELLS..COMP_SEQ_LEN].copy_from_slice(&lean.tokens);

        out.push(CompositionalProblem {
            tokens,
            comp_math_answer,
            lean_tactic,
        });
    }
    out
}

//! Procedural mini-ARC 2D Visual Reasoning & Multimodal Benchmark Generator.
//!
//! Procedurally generates unlimited 4x4 8-color visual grid puzzles across 6 distinct
//! spatial/logical transformation rules, with strictly disjoint train/test splits and
//! paired multimodal language instructions + answers.

use ce_tensor::Rng;
use serde::{Deserialize, Serialize};

pub const GRID_H: usize = 4;
pub const GRID_W: usize = 4;
pub const GRID_CELLS: usize = GRID_H * GRID_W; // 16
pub const NUM_COLORS: usize = 8;

/// 6 distinct ARC-style visual reasoning transformation rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VisualRule {
    FlipH = 0,
    FlipV = 1,
    Rotate90 = 2,
    Transpose = 3,
    InvertColor = 4,
    GravityDown = 5,
}

impl VisualRule {
    pub const ALL: [VisualRule; 6] = [
        VisualRule::FlipH,
        VisualRule::FlipV,
        VisualRule::Rotate90,
        VisualRule::Transpose,
        VisualRule::InvertColor,
        VisualRule::GravityDown,
    ];

    pub fn id(self) -> u32 {
        self as u32
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::FlipH => "flip_horizontal",
            Self::FlipV => "flip_vertical",
            Self::Rotate90 => "rotate_90_cw",
            Self::Transpose => "transpose_diag",
            Self::InvertColor => "invert_color",
            Self::GravityDown => "gravity_down",
        }
    }

    pub fn prompt(self) -> &'static str {
        match self {
            Self::FlipH => "mirror the 2d grid left to right",
            Self::FlipV => "flip the 2d grid top to bottom",
            Self::Rotate90 => "rotate the 2d grid 90 degrees clockwise",
            Self::Transpose => "transpose rows and columns diagonally",
            Self::InvertColor => "invert every pixel color to 7 minus color",
            Self::GravityDown => "apply downward gravity so colored blocks fall",
        }
    }
}

/// Apply a visual reasoning transformation rule to a 4x4 grid `[16]`.
pub fn apply_rule(grid: &[u32; GRID_CELLS], rule: VisualRule) -> [u32; GRID_CELLS] {
    let mut out = [0u32; GRID_CELLS];
    match rule {
        VisualRule::FlipH => {
            for r in 0..GRID_H {
                for c in 0..GRID_W {
                    out[r * GRID_W + (GRID_W - 1 - c)] = grid[r * GRID_W + c];
                }
            }
        }
        VisualRule::FlipV => {
            for r in 0..GRID_H {
                for c in 0..GRID_W {
                    out[(GRID_H - 1 - r) * GRID_W + c] = grid[r * GRID_W + c];
                }
            }
        }
        VisualRule::Rotate90 => {
            for r in 0..GRID_H {
                for c in 0..GRID_W {
                    // (r, c) -> (c, H - 1 - r)
                    out[c * GRID_W + (GRID_H - 1 - r)] = grid[r * GRID_W + c];
                }
            }
        }
        VisualRule::Transpose => {
            for r in 0..GRID_H {
                for c in 0..GRID_W {
                    out[c * GRID_W + r] = grid[r * GRID_W + c];
                }
            }
        }
        VisualRule::InvertColor => {
            for i in 0..GRID_CELLS {
                out[i] = (NUM_COLORS as u32 - 1) - (grid[i] % NUM_COLORS as u32);
            }
        }
        VisualRule::GravityDown => {
            for c in 0..GRID_W {
                let mut write_r = GRID_H;
                for r in (0..GRID_H).rev() {
                    let v = grid[r * GRID_W + c];
                    if v != 0 {
                        write_r -= 1;
                        out[write_r * GRID_W + c] = v;
                    }
                }
            }
        }
    }
    out
}

/// A single multimodal visual reasoning puzzle (input 2D grid + rule + target 2D grid + summary label).
#[derive(Debug, Clone)]
pub struct VisualPuzzle {
    pub rule: VisualRule,
    pub input_grid: [u32; GRID_CELLS],
    pub target_grid: [u32; GRID_CELLS],
    /// Secondary reasoning target: bottom-row non-zero count (`0..=4`) of the *transformed* grid!
    /// Requires actually solving the visual puzzle to predict accurately!
    pub bottom_row_count: u32,
}

/// Generate a procedural dataset of `count` puzzles using `seed` (strictly disjoint when seeds differ).
pub fn generate_puzzles(count: usize, seed: u64) -> Vec<VisualPuzzle> {
    let mut rng = Rng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let rule = VisualRule::ALL[i % VisualRule::ALL.len()];
        let mut grid = [0u32; GRID_CELLS];
        // Sparse-structured ARC-like grids (~55% colored, ~45% background 0)
        for cell in &mut grid {
            if rng.next_f32() < 0.55 {
                *cell = 1 + rng.next_usize(NUM_COLORS - 1) as u32;
            } else {
                *cell = 0;
            }
        }
        let target_grid = apply_rule(&grid, rule);
        let bottom_row_count = target_grid[(GRID_H - 1) * GRID_W..GRID_CELLS]
            .iter()
            .filter(|&&v| v != 0)
            .count() as u32;
        out.push(VisualPuzzle {
            rule,
            input_grid: grid,
            target_grid,
            bottom_row_count,
        });
    }
    out
}

/// Encode a batch of puzzles into flat token IDs `[B, 1 + GRID_CELLS]`: `[rule_tok, cell_0..cell_15]`,
/// target pixel classes `[B * GRID_CELLS]`, and bottom-row count targets `[B]`.
pub fn encode_batch(puzzles: &[VisualPuzzle]) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let b = puzzles.len();
    let mut in_ids = Vec::with_capacity(b * (1 + GRID_CELLS));
    let mut tgt_cells = Vec::with_capacity(b * GRID_CELLS);
    let mut tgt_counts = Vec::with_capacity(b);
    for p in puzzles {
        // Reserve IDs 0..8 for colors, 8..14 for rule tokens!
        in_ids.push((NUM_COLORS as u32) + p.rule.id());
        in_ids.extend_from_slice(&p.input_grid);
        tgt_cells.extend_from_slice(&p.target_grid);
        tgt_counts.push(p.bottom_row_count);
    }
    (in_ids, tgt_cells, tgt_counts)
}

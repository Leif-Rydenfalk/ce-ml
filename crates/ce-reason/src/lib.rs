//! `ce-reason`: Tiny Recursive Model (TRM), procedural ARC-style 2D visual reasoning benchmarks,
//! Rosetta/Platonic `LatentBridge` matrix alignment, and 3-system multimodal cooperative latent
//! LLM + TRM training.

pub mod bridge;
pub mod coop;
pub mod grid_bench;
pub mod trm;

pub use bridge::{universal_alignment_loss, LatentBridge};
pub use coop::{CooperativeLatentBrain, SoloMultimodalLLM, VisionGridEncoder};
pub use grid_bench::{
    apply_rule, encode_batch, generate_puzzles, VisualPuzzle, VisualRule, GRID_CELLS, GRID_H,
    GRID_W, NUM_COLORS,
};
pub use trm::{TinyRecursiveModel, TrmConfig};

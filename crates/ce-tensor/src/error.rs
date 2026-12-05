use thiserror::Error;

pub type Result<T> = std::result::Result<T, TensorError>;

#[derive(Debug, Error)]
pub enum TensorError {
    #[error("shape mismatch: expected {expected}, got {got}")]
    ShapeMismatch { expected: String, got: String },

    #[error("invalid shape: {0}")]
    InvalidShape(String),

    #[error("incompatible broadcast shapes: {0} and {1}")]
    BroadcastError(String, String),

    #[error("invalid axis {axis} for rank {rank}")]
    InvalidAxis { axis: isize, rank: usize },

    #[error("device mismatch: {0} vs {1}")]
    DeviceMismatch(String, String),

    #[error("gpu error: {0}")]
    Gpu(String),

    #[error("invalid argument: {0}")]
    InvalidArg(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

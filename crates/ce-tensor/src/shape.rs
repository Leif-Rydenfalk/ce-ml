use std::fmt;
use crate::error::{Result, TensorError};

/// N-dimensional tensor shape with row-major (C-contiguous) stride utilities.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape {
    dims: Vec<usize>,
}

impl Shape {
    pub fn new(dims: impl Into<Vec<usize>>) -> Self {
        Self { dims: dims.into() }
    }

    pub fn scalar() -> Self {
        Self { dims: Vec::new() }
    }

    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    pub fn numel(&self) -> usize {
        self.dims.iter().copied().product::<usize>()
    }

    pub fn dim(&self, axis: isize) -> Result<usize> {
        let idx = self.resolve_axis(axis)?;
        Ok(self.dims[idx])
    }

    pub fn resolve_axis(&self, axis: isize) -> Result<usize> {
        let rank = self.rank() as isize;
        let resolved = if axis < 0 { rank + axis } else { axis };
        if resolved < 0 || resolved >= rank {
            return Err(TensorError::InvalidAxis {
                axis,
                rank: self.rank(),
            });
        }
        Ok(resolved as usize)
    }

    pub fn contiguous_strides(&self) -> Vec<usize> {
        let mut strides = vec![1usize; self.dims.len()];
        for i in (0..self.dims.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * self.dims[i + 1];
        }
        strides
    }

    /// Compute NumPy/PyTorch-style broadcast output shape for two shapes.
    pub fn broadcast_with(&self, other: &Shape) -> Result<Shape> {
        let max_rank = self.rank().max(other.rank());
        let mut out = vec![1usize; max_rank];
        for i in 0..max_rank {
            let d1 = if i < max_rank - self.rank() {
                1
            } else {
                self.dims[i - (max_rank - self.rank())]
            };
            let d2 = if i < max_rank - other.rank() {
                1
            } else {
                other.dims[i - (max_rank - other.rank())]
            };
            if d1 == d2 {
                out[i] = d1;
            } else if d1 == 1 {
                out[i] = d2;
            } else if d2 == 1 {
                out[i] = d1;
            } else {
                return Err(TensorError::BroadcastError(
                    self.to_string(),
                    other.to_string(),
                ));
            }
        }
        Ok(Shape::new(out))
    }

    /// Strides of `self` when broadcast to `target` (stride 0 for broadcast dimensions).
    pub fn broadcast_strides(&self, target: &Shape) -> Result<Vec<usize>> {
        if target.rank() < self.rank() {
            return Err(TensorError::BroadcastError(
                self.to_string(),
                target.to_string(),
            ));
        }
        let orig_strides = self.contiguous_strides();
        let pad = target.rank() - self.rank();
        let mut out = vec![0usize; target.rank()];
        for i in 0..target.rank() {
            if i < pad {
                out[i] = 0;
            } else {
                let sd = self.dims[i - pad];
                let td = target.dims[i];
                if sd == td {
                    out[i] = orig_strides[i - pad];
                } else if sd == 1 {
                    out[i] = 0;
                } else {
                    return Err(TensorError::BroadcastError(
                        self.to_string(),
                        target.to_string(),
                    ));
                }
            }
        }
        Ok(out)
    }

    /// Resolve a reshape spec where at most one dimension may be `None` (inferred).
    pub fn resolve_reshape(&self, spec: &[isize]) -> Result<Shape> {
        let total = self.numel();
        let mut known = 1usize;
        let mut infer_idx: Option<usize> = None;
        let mut dims = vec![0usize; spec.len()];
        for (i, &s) in spec.iter().enumerate() {
            if s == -1 {
                if infer_idx.is_some() {
                    return Err(TensorError::InvalidShape(
                        "reshape can have at most one -1 dimension".into(),
                    ));
                }
                infer_idx = Some(i);
            } else if s < 0 {
                return Err(TensorError::InvalidShape(format!(
                    "negative dimension {s} in reshape"
                )));
            } else {
                let d = s as usize;
                dims[i] = d;
                known = known.checked_mul(d).ok_or_else(|| {
                    TensorError::InvalidShape("reshape product overflow".into())
                })?;
            }
        }
        if let Some(idx) = infer_idx {
            if known == 0 || total % known != 0 {
                return Err(TensorError::InvalidShape(format!(
                    "cannot reshape {} elements into {:?}",
                    total, spec
                )));
            }
            dims[idx] = total / known;
        } else if known != total {
            return Err(TensorError::InvalidShape(format!(
                "cannot reshape {} elements (shape {}) into {:?}",
                total, self, dims
            )));
        }
        Ok(Shape::new(dims))
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.dims)
    }
}

impl From<&[usize]> for Shape {
    fn from(s: &[usize]) -> Self {
        Self::new(s.to_vec())
    }
}

impl From<Vec<usize>> for Shape {
    fn from(v: Vec<usize>) -> Self {
        Self::new(v)
    }
}

impl<const N: usize> From<[usize; N]> for Shape {
    fn from(a: [usize; N]) -> Self {
        Self::new(a.to_vec())
    }
}

impl From<usize> for Shape {
    fn from(d: usize) -> Self {
        Self::new(vec![d])
    }
}

impl From<(usize, usize)> for Shape {
    fn from((a, b): (usize, usize)) -> Self {
        Self::new(vec![a, b])
    }
}

impl From<(usize, usize, usize)> for Shape {
    fn from((a, b, c): (usize, usize, usize)) -> Self {
        Self::new(vec![a, b, c])
    }
}

impl From<(usize, usize, usize, usize)> for Shape {
    fn from((a, b, c, d): (usize, usize, usize, usize)) -> Self {
        Self::new(vec![a, b, c, d])
    }
}

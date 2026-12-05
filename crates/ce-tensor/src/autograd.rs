use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::Result;
use crate::raw_ops;
use crate::storage::RawTensor;
use crate::tensor::Tensor;

static NEXT_TENSOR_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorId(pub u64);

impl TensorId {
    pub fn next() -> Self {
        Self(NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed))
    }
}

thread_local! {
    static NO_GRAD_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Returns `true` if gradient recording is currently enabled on this thread.
pub fn is_grad_enabled() -> bool {
    NO_GRAD_DEPTH.with(|d| d.get() == 0)
}

/// Execute `f` with autograd tape recording disabled (ideal for inference and parameter updates).
pub fn no_grad<R>(f: impl FnOnce() -> R) -> R {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            NO_GRAD_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        }
    }
    NO_GRAD_DEPTH.with(|d| d.set(d.get() + 1));
    let _guard = Guard;
    f()
}

pub type BackwardFn = Box<dyn Fn(&RawTensor) -> Result<Vec<Option<RawTensor>>> + Send + Sync>;

pub struct GradOp {
    pub parents: Vec<Tensor>,
    pub backward: BackwardFn,
}

/// Collection of gradients produced by `Tensor::backward()`.
#[derive(Debug, Default)]
pub struct GradStore {
    grads: HashMap<TensorId, RawTensor>,
}

impl GradStore {
    pub fn get(&self, tensor: &Tensor) -> Option<Tensor> {
        self.grads
            .get(&tensor.id())
            .map(|raw| Tensor::from_raw(raw.clone(), false))
    }

    pub fn get_raw(&self, id: TensorId) -> Option<&RawTensor> {
        self.grads.get(&id)
    }

    pub fn len(&self) -> usize {
        self.grads.len()
    }

    pub fn is_empty(&self) -> bool {
        self.grads.is_empty()
    }
}

/// Run reverse-mode automatic differentiation starting from `root` (usually a scalar loss).
///
/// Accumulates gradients into leaf tensors' `.grad()` slots (supporting gradient accumulation)
/// and returns a `GradStore` containing gradients for all tensors in the graph.
pub fn run_backward(root: &Tensor) -> Result<GradStore> {
    // Iterative post-order topological sort (safe for arbitrarily deep networks)
    let mut visited: HashSet<TensorId> = HashSet::new();
    let mut topo: Vec<Tensor> = Vec::new();
    let mut stack: Vec<(Tensor, bool)> = vec![(root.clone(), false)];

    while let Some((node, expanded)) = stack.pop() {
        if expanded {
            topo.push(node);
            continue;
        }
        if !visited.insert(node.id()) {
            continue;
        }
        stack.push((node.clone(), true));
        if let Some(op) = node.grad_op() {
            for parent in &op.parents {
                if parent.requires_grad() && !visited.contains(&parent.id()) {
                    stack.push((parent.clone(), false));
                }
            }
        }
    }

    let mut grads: HashMap<TensorId, RawTensor> = HashMap::with_capacity(topo.len());
    let root_raw = root.raw();
    grads.insert(
        root.id(),
        RawTensor::full(root_raw.shape.clone(), 1.0, &root_raw.device),
    );

    // Traverse in reverse topological order (root -> leaves)
    for node in topo.into_iter().rev() {
        let Some(dy) = grads.get(&node.id()).cloned() else {
            continue;
        };

        if node.is_leaf() && node.requires_grad() {
            node.accumulate_leaf_grad(&dy)?;
        }

        if let Some(op) = node.grad_op() {
            let parent_grads = (op.backward)(&dy)?;
            for (parent, maybe_g) in op.parents.iter().zip(parent_grads.into_iter()) {
                if !parent.requires_grad() {
                    continue;
                }
                if let Some(g) = maybe_g {
                    if let Some(existing) = grads.get(&parent.id()) {
                        let summed = raw_ops::binary_op(existing, &g, 0)?;
                        grads.insert(parent.id(), summed);
                    } else {
                        grads.insert(parent.id(), g);
                    }
                }
            }
        }
    }

    Ok(GradStore { grads })
}

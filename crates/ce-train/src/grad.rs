//! Gradient norm inspection, clipping, and scaling utilities.

use ce_tensor::{raw_ops, Result, Tensor};

/// Compute the global L2 norm of all present parameter gradients (single GPU sync!).
pub fn grad_norm(params: &[Tensor]) -> Result<f32> {
    let grads: Vec<_> = params.iter().filter_map(|p| p.grad_raw()).collect();
    let refs: Vec<_> = grads.iter().collect();
    let sum_sq = raw_ops::sum_sq_many(&refs)?;
    Ok(sum_sq.sqrt())
}

/// Clip gradients globally so their combined L2 norm does not exceed `max_norm`.
/// Returns the pre-clipping global gradient norm.
pub fn clip_grad_norm(params: &[Tensor], max_norm: f32) -> Result<f32> {
    let norm = grad_norm(params)?;
    if max_norm > 0.0 && norm > max_norm && norm.is_finite() {
        let scale = max_norm / (norm + 1e-6);
        for p in params {
            if let Some(g) = p.grad_raw() {
                let scaled = raw_ops::unary_op(&g, 7, scale, 0.0)?;
                p.set_grad_raw(Some(scaled));
            }
        }
    }
    Ok(norm)
}

/// Compute the global L2 norm of all present parameter gradients asynchronously (WebGPU compatible!).
pub async fn grad_norm_async(params: &[Tensor]) -> Result<f32> {
    let grads: Vec<_> = params.iter().filter_map(|p| p.grad_raw()).collect();
    let refs: Vec<_> = grads.iter().collect();
    let sum_sq = raw_ops::sum_sq_many_async(&refs).await?;
    Ok(sum_sq.sqrt())
}

/// Async global gradient norm clipping (works seamlessly on WebGPU/WASM!).
pub async fn clip_grad_norm_async(params: &[Tensor], max_norm: f32) -> Result<f32> {
    let norm = grad_norm_async(params).await?;
    if max_norm > 0.0 && norm > max_norm && norm.is_finite() {
        let scale = max_norm / (norm + 1e-6);
        for p in params {
            if let Some(g) = p.grad_raw() {
                let scaled = raw_ops::unary_op(&g, 7, scale, 0.0)?;
                p.set_grad_raw(Some(scaled));
            }
        }
    }
    Ok(norm)
}

/// Scale all parameter gradients by a constant factor (e.g. `1.0 / grad_accum_steps`).
pub fn scale_grads(params: &[Tensor], factor: f32) -> Result<()> {
    if (factor - 1.0).abs() < 1e-7 {
        return Ok(());
    }
    for p in params {
        if let Some(g) = p.grad_raw() {
            let scaled = raw_ops::unary_op(&g, 7, factor, 0.0)?;
            p.set_grad_raw(Some(scaled));
        }
    }
    Ok(())
}

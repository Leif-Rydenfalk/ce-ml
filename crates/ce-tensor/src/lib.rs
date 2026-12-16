//! `ce-tensor`: N-dimensional Tensor, CPU & GPU (`wgpu`) compute backend, and reverse-mode autograd.

pub mod autograd;
pub mod cpu_ops;
pub mod device;
pub mod error;
pub mod gguf;
pub mod gpu;
pub mod kv_ops;
pub mod quant_ops;
pub mod raw_ops;
pub mod rng;
pub mod shape;
pub mod simd_gemm;
pub mod storage;
pub mod tensor;
pub mod time;

pub use autograd::{is_grad_enabled, no_grad, GradStore, TensorId};
pub use device::Device;
pub use error::{Result, TensorError};
pub use gpu::pool::PoolStats;
pub use rng::Rng;
pub use shape::Shape;
pub use storage::{RawTensor, Storage};
pub use tensor::Tensor;
pub use time::Timer;

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: &[f32], b: &[f32], tol: f32, label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        let mut max_diff = 0.0f32;
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            let d = (x - y).abs();
            if d > max_diff {
                max_diff = d;
            }
            assert!(
                d <= tol,
                "{label}[{i}]: {x} vs {y} (diff {d} > tol {tol})"
            );
        }
    }

    fn numerical_grad(
        f: impl Fn(&Tensor) -> Result<Tensor>,
        x_data: &[f32],
        shape: &[usize],
        dev: &Device,
        eps: f32,
    ) -> Vec<f32> {
        let mut grad = vec![0.0f32; x_data.len()];
        for i in 0..x_data.len() {
            let mut xp = x_data.to_vec();
            let mut xm = x_data.to_vec();
            xp[i] += eps;
            xm[i] -= eps;
            let tp = Tensor::from_vec(xp, shape, dev).unwrap();
            let tm = Tensor::from_vec(xm, shape, dev).unwrap();
            let lp = f(&tp).unwrap().to_scalar().unwrap();
            let lm = f(&tm).unwrap().to_scalar().unwrap();
            grad[i] = (lp - lm) / (2.0 * eps);
        }
        grad
    }

    fn run_backend_parity_and_autograd(dev: &Device) {
        let cpu = Device::cpu();
        let mut rng = Rng::seed_from_u64(42);

        // 1. Batched Matmul (forward + backward parity + finite-diff check)
        let a_cpu = Tensor::randn([2, 3, 5], 0.0, 1.0, &mut rng, &cpu).with_requires_grad(true);
        let b_cpu = Tensor::randn([1, 5, 4], 0.0, 1.0, &mut rng, &cpu).with_requires_grad(true);
        let c_cpu = a_cpu.matmul(&b_cpu).unwrap();
        let loss_cpu = c_cpu.sqr().unwrap().mean_all().unwrap();
        loss_cpu.backward().unwrap();

        let a_dev = a_cpu.to_device(dev).unwrap().with_requires_grad(true);
        let b_dev = b_cpu.to_device(dev).unwrap().with_requires_grad(true);
        let c_dev = a_dev.matmul(&b_dev).unwrap();
        let loss_dev = c_dev.sqr().unwrap().mean_all().unwrap();
        loss_dev.backward().unwrap();

        assert_close(&c_cpu.to_vec().unwrap(), &c_dev.to_vec().unwrap(), 1e-4, "matmul fwd");
        assert_close(
            &a_cpu.grad().unwrap().to_vec().unwrap(),
            &a_dev.grad().unwrap().to_vec().unwrap(),
            1e-4,
            "matmul dA",
        );
        assert_close(
            &b_cpu.grad().unwrap().to_vec().unwrap(),
            &b_dev.grad().unwrap().to_vec().unwrap(),
            1e-4,
            "matmul dB",
        );

        // 2. RMSNorm + SiLU + Causal Softmax + RoPE parity
        let x_cpu = Tensor::randn([2, 4, 8], 0.0, 1.0, &mut rng, &cpu).with_requires_grad(true);
        let w_cpu = Tensor::randn([8], 1.0, 0.2, &mut rng, &cpu).with_requires_grad(true);
        let y_cpu = x_cpu.rms_norm(&w_cpu, 1e-5).unwrap().silu().unwrap();
        y_cpu.sqr().unwrap().mean_all().unwrap().backward().unwrap();

        let x_dev = x_cpu.to_device(dev).unwrap().with_requires_grad(true);
        let w_dev = w_cpu.to_device(dev).unwrap().with_requires_grad(true);
        let y_dev = x_dev.rms_norm(&w_dev, 1e-5).unwrap().silu().unwrap();
        y_dev.sqr().unwrap().mean_all().unwrap().backward().unwrap();

        assert_close(&y_cpu.to_vec().unwrap(), &y_dev.to_vec().unwrap(), 1e-4, "rms+silu fwd");
        assert_close(
            &x_cpu.grad().unwrap().to_vec().unwrap(),
            &x_dev.grad().unwrap().to_vec().unwrap(),
            1e-4,
            "rms+silu dx",
        );
        assert_close(
            &w_cpu.grad().unwrap().to_vec().unwrap(),
            &w_dev.grad().unwrap().to_vec().unwrap(),
            1e-4,
            "rms+silu dw",
        );

        // 3. LayerNorm finite-diff check
        let ln_x_data: Vec<f32> = (0..12).map(|_| rng.normal(0.0, 1.0)).collect();
        let ln_w = Tensor::randn([4], 1.0, 0.2, &mut rng, dev);
        let ln_b = Tensor::randn([4], 0.0, 0.2, &mut rng, dev);
        let ln_x = Tensor::from_vec(ln_x_data.clone(), [3, 4], dev)
            .unwrap()
            .with_requires_grad(true);
        let ln_loss = ln_x
            .layer_norm(&ln_w, &ln_b, 1e-5)
            .unwrap()
            .gelu()
            .unwrap()
            .sum_all()
            .unwrap();
        ln_loss.backward().unwrap();
        let num_g = numerical_grad(
            |t| t.layer_norm(&ln_w, &ln_b, 1e-5)?.gelu()?.sum_all(),
            &ln_x_data,
            &[3, 4],
            dev,
            1e-3,
        );
        assert_close(
            &ln_x.grad().unwrap().to_vec().unwrap(),
            &num_g,
            2e-2,
            "layernorm+gelu finite-diff",
        );

        // 4. Causal softmax + Cross-entropy + Embedding parity
        let scores_cpu =
            Tensor::randn([2, 2, 4, 4], 0.0, 1.0, &mut rng, &cpu).with_requires_grad(true);
        let probs_cpu = scores_cpu.causal_softmax(0).unwrap();
        probs_cpu.sqr().unwrap().sum_all().unwrap().backward().unwrap();

        let scores_dev = scores_cpu.to_device(dev).unwrap().with_requires_grad(true);
        let probs_dev = scores_dev.causal_softmax(0).unwrap();
        probs_dev.sqr().unwrap().sum_all().unwrap().backward().unwrap();
        assert_close(
            &probs_cpu.to_vec().unwrap(),
            &probs_dev.to_vec().unwrap(),
            1e-4,
            "causal_softmax fwd",
        );
        assert_close(
            &scores_cpu.grad().unwrap().to_vec().unwrap(),
            &scores_dev.grad().unwrap().to_vec().unwrap(),
            1e-4,
            "causal_softmax bwd",
        );

        // 5. Embedding + CrossEntropy with ignore_index
        let emb_cpu = Tensor::randn([10, 6], 0.0, 0.5, &mut rng, &cpu).with_requires_grad(true);
        let proj_cpu = Tensor::randn([6, 10], 0.0, 0.5, &mut rng, &cpu).with_requires_grad(true);
        let ids = vec![1u32, 3, 1, 7];
        let targets = vec![3u32, u32::MAX, 7, 2];
        let h_cpu = emb_cpu.embedding(&ids, [2, 2]).unwrap();
        let logits_cpu = h_cpu.matmul(&proj_cpu).unwrap();
        let ce_cpu = logits_cpu.cross_entropy(&targets, u32::MAX).unwrap();
        ce_cpu.backward().unwrap();

        let emb_dev = emb_cpu.to_device(dev).unwrap().with_requires_grad(true);
        let proj_dev = proj_cpu.to_device(dev).unwrap().with_requires_grad(true);
        let h_dev = emb_dev.embedding(&ids, [2, 2]).unwrap();
        let logits_dev = h_dev.matmul(&proj_dev).unwrap();
        let ce_dev = logits_dev.cross_entropy(&targets, u32::MAX).unwrap();
        ce_dev.backward().unwrap();

        assert_close(&ce_cpu.to_vec().unwrap(), &ce_dev.to_vec().unwrap(), 1e-4, "ce loss");
        assert_close(
            &emb_cpu.grad().unwrap().to_vec().unwrap(),
            &emb_dev.grad().unwrap().to_vec().unwrap(),
            1e-4,
            "embedding bwd",
        );
        assert_close(
            &proj_cpu.grad().unwrap().to_vec().unwrap(),
            &proj_dev.grad().unwrap().to_vec().unwrap(),
            1e-4,
            "ce proj bwd",
        );

        // 6. RoPE parity (forward + backward)
        let q_cpu = Tensor::randn([1, 2, 4, 8], 0.0, 1.0, &mut rng, &cpu).with_requires_grad(true);
        let cos_cpu = Tensor::randn([8, 4], 0.0, 1.0, &mut rng, &cpu);
        let sin_cpu = Tensor::randn([8, 4], 0.0, 1.0, &mut rng, &cpu);
        let rq_cpu = q_cpu.rope(&cos_cpu, &sin_cpu, 2).unwrap();
        rq_cpu.sqr().unwrap().sum_all().unwrap().backward().unwrap();

        let q_dev = q_cpu.to_device(dev).unwrap().with_requires_grad(true);
        let cos_dev = cos_cpu.to_device(dev).unwrap();
        let sin_dev = sin_cpu.to_device(dev).unwrap();
        let rq_dev = q_dev.rope(&cos_dev, &sin_dev, 2).unwrap();
        rq_dev.sqr().unwrap().sum_all().unwrap().backward().unwrap();

        assert_close(&rq_cpu.to_vec().unwrap(), &rq_dev.to_vec().unwrap(), 1e-4, "rope fwd");
        assert_close(
            &q_cpu.grad().unwrap().to_vec().unwrap(),
            &q_dev.grad().unwrap().to_vec().unwrap(),
            1e-4,
            "rope bwd",
        );
    }

    #[test]
    fn test_cpu_ops_and_autograd() {
        run_backend_parity_and_autograd(&Device::cpu());
    }

    #[test]
    fn test_gpu_parity_and_autograd() {
        let dev = Device::gpu().expect("Apple M1 / GPU should be available");
        eprintln!("Running GPU parity test on: {}", dev.name());
        run_backend_parity_and_autograd(&dev);
    }

    #[test]
    fn test_pascal_w4_gemv_swiglu_and_add_rmsnorm_gpu_parity() {
        let cpu = Device::cpu();
        let gpu = Device::best();
        let mut rng = Rng::seed_from_u64(777);

        let x_cpu = Tensor::randn([1, 1, 128], 0.0, 1.0, &mut rng, &cpu);
        let wg_cpu = Tensor::randn([64, 128], 0.0, 0.2, &mut rng, &cpu);
        let wu_cpu = Tensor::randn([64, 128], 0.0, 0.2, &mut rng, &cpu);

        let w4g_cpu = quant_ops::QuantizedW4Matrix::from_fp32_tensor(&wg_cpu).unwrap();
        let w4u_cpu = quant_ops::QuantizedW4Matrix::from_fp32_tensor(&wu_cpu).unwrap();
        let y_cpu = quant_ops::w4_gemv(&x_cpu, &w4g_cpu).unwrap();
        let sw_cpu = quant_ops::w4_fused_swiglu(&x_cpu, &w4g_cpu, &w4u_cpu).unwrap();

        let x_gpu = x_cpu.to_device(&gpu).unwrap();
        let w4g_gpu = quant_ops::QuantizedW4Matrix::from_fp32_tensor(&wg_cpu.to_device(&gpu).unwrap()).unwrap();
        let w4u_gpu = quant_ops::QuantizedW4Matrix::from_fp32_tensor(&wu_cpu.to_device(&gpu).unwrap()).unwrap();
        let y_gpu = quant_ops::w4_gemv(&x_gpu, &w4g_gpu).unwrap();
        let sw_gpu = quant_ops::w4_fused_swiglu(&x_gpu, &w4g_gpu, &w4u_gpu).unwrap();

        assert_close(&y_cpu.to_vec().unwrap(), &y_gpu.to_vec().unwrap(), 1e-4, "w4_gemv parity");
        assert_close(&sw_cpu.to_vec().unwrap(), &sw_gpu.to_vec().unwrap(), 1e-4, "w4_swiglu parity");

        // Fused Add + RMSNorm parity
        let r_cpu = Tensor::randn([1, 1, 128], 0.0, 1.0, &mut rng, &cpu);
        let nw_cpu = Tensor::randn([128], 1.0, 0.2, &mut rng, &cpu);
        let (s_cpu, n_cpu) = quant_ops::add_rmsnorm_fused(&x_cpu, &r_cpu, &nw_cpu, 1e-5).unwrap();
        let (s_gpu, n_gpu) = quant_ops::add_rmsnorm_fused(
            &x_gpu,
            &r_cpu.to_device(&gpu).unwrap(),
            &nw_cpu.to_device(&gpu).unwrap(),
            1e-5,
        )
        .unwrap();
        assert_close(&s_cpu.to_vec().unwrap(), &s_gpu.to_vec().unwrap(), 1e-4, "add_rmsnorm sum");
        assert_close(&n_cpu.to_vec().unwrap(), &n_gpu.to_vec().unwrap(), 1e-4, "add_rmsnorm norm");
    }
}

//! `ce-nn`: Composable neural network modules, combinators, parameter management,
//! multi-variant KV caches, DeepSeek-V2/V3 Multi-Head Latent Attention (MLA), and Transformers.

pub mod attention;
pub mod ffn;
pub mod kv_cache;
pub mod layers;
pub mod mla;
pub mod module;
pub mod transformer;
pub mod var_map;
pub mod yoco_mla;

pub use attention::{KvCache, LayerKvCache, MultiHeadAttention, RotaryEmbedding};
pub use ffn::{Ffn, FfnKind, MixtureOfExperts, Mlp, SwiGLU};
pub use kv_cache::{BlockAllocator, KvCacheKind, SmartKvCache, SmartLayerKvCache};
pub use layers::{Activation, Dropout, Embedding, LayerNorm, Linear, Norm, NormKind, RmsNorm};
pub use mla::{
    DeepSeekMlaLM, MlaCacheKind, MlaConfig, MlaKvCache, MlaLayerCache, MlaTransformerBlock,
    MultiHeadLatentAttention,
};
pub use module::{
    FnModule, MapOut, Module, ModuleExt, Parallel, PostNorm, PreNorm, Repeat, Residual, Sequential,
    Then,
};
pub use transformer::{TransformerBlock, TransformerConfig, TransformerLM};
pub use var_map::{Init, VarBuilder, VarMap};
pub use yoco_mla::{
    PascalYocoMlaLM, W4LocalSelfBlock, W4SwiGLU, W4YocoMlaCrossBlock, YocoMlaCache,
};

#[cfg(test)]
mod tests {
    use super::*;
    use ce_tensor::{no_grad, Device, Rng, Tensor};

    #[test]
    fn test_composable_pipeline_and_residual() {
        let dev = Device::best();
        let vm = VarMap::with_seed(dev.clone(), 7);
        let vb = vm.builder();

        let gate = Linear::no_bias(16, 32, vb.pp("gate")).unwrap();
        let up = Linear::no_bias(16, 32, vb.pp("up")).unwrap();
        let down = Linear::no_bias(32, 16, vb.pp("down")).unwrap();
        let norm = RmsNorm::new(16, 1e-5, vb.pp("norm")).unwrap();

        let custom_block = gate
            .then(Activation::SiLU)
            .parallel(up)
            .map_out(|(g, u)| g.mul(&u))
            .then(down)
            .with_pre_norm(norm);

        let head = Linear::new(16, 4, vb.pp("head")).unwrap();
        let model = pipe!(custom_block, head);

        let mut rng = Rng::seed_from_u64(1);
        let x = Tensor::randn([2, 5, 16], 0.0, 1.0, &mut rng, &dev);
        let y = model.forward(x).unwrap();
        assert_eq!(y.dims(), vec![2, 5, 4]);
        y.sqr().unwrap().mean_all().unwrap().backward().unwrap();

        for (name, p) in vm.named_params() {
            assert!(p.grad().is_some(), "missing grad for {name}");
        }
    }

    #[test]
    fn test_all_smart_kv_caches_match_full_forward() {
        let dev = Device::best();
        let vm = VarMap::with_seed(dev.clone(), 123);
        let mut cfg = TransformerConfig::tiny_chat(32);
        cfg.d_model = 64;
        cfg.n_layers = 2;
        cfg.n_heads = 4;
        cfg.n_kv_heads = 2;
        cfg.d_ff = 128;

        let model = TransformerLM::new(cfg, vm.builder()).unwrap();
        let tokens = vec![1u32, 5, 9, 2, 14, 7, 3, 11, 6, 8];
        let vocab = 32;

        no_grad(|| {
            let full_vec = model
                .forward_tokens(&tokens, 1, tokens.len())
                .unwrap()
                .to_vec()
                .unwrap();
            let expected_last = &full_vec[(tokens.len() - 1) * vocab..tokens.len() * vocab];

            let variants = [
                (KvCacheKind::Concat, 1e-4f32),
                (KvCacheKind::PreallocFlash { capacity: 64 }, 1e-4),
                (
                    KvCacheKind::SlidingSink {
                        sink_len: 4,
                        window_size: 60,
                    },
                    1e-4,
                ),
                (KvCacheKind::QuantizedInt8 { capacity: 64 }, 6e-2),
                (
                    KvCacheKind::Paged {
                        block_size: 4,
                        max_blocks: 16,
                    },
                    1e-4,
                ),
            ];

            for (kind, tol) in variants {
                let mut cache = model.new_smart_cache(kind, 1, &dev);
                let _ = model
                    .forward_with_smart_cache(&tokens[..4], 1, 4, &mut cache)
                    .unwrap();
                let mut last_logits = Vec::new();
                for &tok in &tokens[4..] {
                    last_logits = model
                        .forward_with_smart_cache(&[tok], 1, 1, &mut cache)
                        .unwrap()
                        .to_vec()
                        .unwrap();
                }
                let max_err = expected_last
                    .iter()
                    .zip(last_logits.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "SmartKvCache {:28} | max_err={:.6} | active_vram={} B",
                    kind.label(),
                    max_err,
                    cache.active_vram_bytes()
                );
                assert!(
                    max_err < tol,
                    "{} exceeded tolerance {tol}: max_err={max_err}",
                    kind.label()
                );
            }
        });
    }

    #[test]
    fn test_deepseek_mla_weight_absorption_exact_match_and_autograd() {
        let dev = Device::best();
        let vm = VarMap::with_seed(dev.clone(), 77);
        let mut cfg = MlaConfig::deepseek_mini(32);
        cfg.d_model = 64;
        cfg.n_layers = 2;
        cfg.n_heads = 4;
        cfg.d_nope = 16;
        cfg.d_rope = 8;
        cfg.d_v = 16;
        cfg.d_c = 16; // 8x smaller than 2 * 4 * 16 = 128!
        cfg.d_q_lora = Some(32);
        cfg.d_ff = 128;

        let model = DeepSeekMlaLM::new(cfg, vm.builder()).unwrap();
        let tokens = vec![1u32, 4, 8, 2, 15, 9, 3, 12];
        let vocab = 32;

        // 1. Verify autograd backward works cleanly through MLA
        let loss = model
            .loss(&tokens[..7], &tokens[1..], 1, 7, u32::MAX)
            .unwrap();
        loss.backward().unwrap();
        assert!(loss.to_scalar().unwrap().is_finite());
        for (name, p) in vm.named_params() {
            assert!(p.grad().is_some(), "MLA missing grad for {name}");
        }

        // 2. Verify DeepSeek Weight-Absorbed FP32 & INT8 Decode match Full Forward!
        no_grad(|| {
            let full_vec = model
                .forward_with_cache(&tokens, 1, tokens.len(), None)
                .unwrap()
                .to_vec()
                .unwrap();
            let expected_last = &full_vec[(tokens.len() - 1) * vocab..tokens.len() * vocab];

            for (kind, tol) in [
                (MlaCacheKind::Fp32 { capacity: 64 }, 1e-4f32),
                (MlaCacheKind::Int8 { capacity: 64 }, 6e-2f32),
            ] {
                let mut cache = model.new_mla_cache(kind, 1, &dev);
                let _ = model
                    .forward_with_cache(&tokens[..3], 1, 3, Some(&mut cache))
                    .unwrap();
                let mut last_logits = Vec::new();
                for &tok in &tokens[3..] {
                    last_logits = model
                        .forward_with_cache(&[tok], 1, 1, Some(&mut cache))
                        .unwrap()
                        .to_vec()
                        .unwrap();
                }
                let max_err = expected_last
                    .iter()
                    .zip(last_logits.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "DeepSeek MLA {:28} | max_err={:.6} | active_vram={} B",
                    kind.label(),
                    max_err,
                    cache.active_vram_bytes()
                );
                assert!(
                    max_err < tol,
                    "{} exceeded tolerance {tol}: max_err={max_err}",
                    kind.label()
                );
            }
        });
    }

    #[test]
    fn test_moe_transformer_forward_and_backward() {
        let dev = Device::best();
        let vm = VarMap::with_seed(dev.clone(), 99);
        let mut cfg = TransformerConfig::tiny_chat(24).with_moe(3);
        cfg.d_model = 16;
        cfg.n_layers = 2;
        cfg.n_heads = 2;
        cfg.n_kv_heads = 2;
        cfg.d_ff = 32;

        let model = TransformerLM::new(cfg, vm.builder()).unwrap();
        let loss = model
            .loss(&[1, 2, 3, 4], &[2, 3, 4, 5], 1, 4, u32::MAX)
            .unwrap();
        loss.backward().unwrap();
        assert!(loss.to_scalar().unwrap().is_finite());
        for (name, p) in vm.named_params() {
            assert!(p.grad().is_some(), "MoE missing grad for {name}");
        }
    }
}

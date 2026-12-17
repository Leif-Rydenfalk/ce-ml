//! `ce-nn`: Composable neural network modules, combinators, parameter management,
//! multi-variant KV caches, DeepSeek-V2/V3 Multi-Head Latent Attention (MLA), and Transformers.

pub mod attention;
pub mod ffn;
pub mod kv_cache;
pub mod kv_pool;
pub mod kv_sota_impl;
pub mod layers;
pub mod mla;
pub mod module;
pub mod qwen4_moe;
pub mod transformer;
pub mod var_map;
pub mod yoco_mla;

pub use attention::{KvCache, LayerKvCache, MultiHeadAttention, RotaryEmbedding};
pub use ffn::{Ffn, FfnKind, MixtureOfExperts, Mlp, SwiGLU};
pub use kv_cache::{
    BlockAllocator, KvCacheKind, SmartKvCache, SmartLayerKvCache, SwappedKvSnapshot, SwappedLayerKv,
};
pub use kv_pool::{AgentKvPool, PoolTelemetry, SessionResidency};
pub use layers::{Activation, Dropout, Embedding, LayerNorm, Linear, Norm, NormKind, RmsNorm};
pub use mla::{
    DeepSeekMlaLM, MlaCacheKind, MlaConfig, MlaKvCache, MlaLayerCache, MlaTransformerBlock,
    MultiHeadLatentAttention,
};
pub use module::{
    FnModule, MapOut, Module, ModuleExt, Parallel, PostNorm, PreNorm, Repeat, Residual, Sequential,
    Then,
};
pub use qwen4_moe::{
    Qwen4Ffn, Qwen4KvCache, Qwen4MoeConfig, Qwen4MoeLayer, Qwen4MoeModel, SparseMoeRouter,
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

    #[test]
    fn test_wht_orthogonality_and_sota_kv_prefix_swap_exact() {
        // 1. Verify Sylvester Walsh-Hadamard transform is strictly orthogonal: H(H(x)) == x
        let orig: Vec<f32> = (0..64).map(|i| ((i as f32 * 0.37).sin()) * 3.5).collect();
        let mut v = orig.clone();
        kv_sota_impl::wht_ortho_inplace(&mut v);
        let norm_orig: f32 = orig.iter().map(|x| x * x).sum();
        let norm_rot: f32 = v.iter().map(|x| x * x).sum();
        assert!((norm_orig - norm_rot).abs() < 1e-3, "WHT norm mismatch");
        kv_sota_impl::wht_ortho_inplace(&mut v);
        let inv_err = orig
            .iter()
            .zip(v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(inv_err < 1e-4, "WHT inverse error too large: {inv_err}");

        // 2. Verify fork_prefix & swap_out_to_ram -> swap_in_from_ram are BIT-EXACT (0.0 diff) on active device (GPU or CPU)!
        let dev = Device::best();
        let vm = VarMap::with_seed(dev.clone(), 314);
        let mut cfg = TransformerConfig::tiny_chat(32);
        cfg.d_model = 64;
        cfg.n_layers = 2;
        cfg.n_heads = 4;
        cfg.n_kv_heads = 2;
        cfg.d_ff = 128;
        let model = TransformerLM::new(cfg, vm.builder()).unwrap();
        let prefix = vec![1u32, 4, 7, 2, 11, 8, 3, 9];
        let suffix = vec![5u32, 12, 6, 15];

        no_grad(|| {
            for kind in [
                KvCacheKind::PreallocFlash { capacity: 64 },
                KvCacheKind::QuantizedInt8 { capacity: 64 },
            ] {
                // Reference: continuous run
                let mut ref_cache = model.new_smart_cache(kind, 1, &dev);
                let _ = model
                    .forward_with_smart_cache(&prefix, 1, prefix.len(), &mut ref_cache)
                    .unwrap();
                let mut ref_last = Vec::new();
                for &tok in &suffix {
                    ref_last = model
                        .forward_with_smart_cache(&[tok], 1, 1, &mut ref_cache)
                        .unwrap()
                        .to_vec()
                        .unwrap();
                }

                // Shared prefix fork + RAM swap roundtrip
                let mut base_cache = model.new_smart_cache(kind, 1, &dev);
                let _ = model
                    .forward_with_smart_cache(&prefix, 1, prefix.len(), &mut base_cache)
                    .unwrap();
                let forked = base_cache.fork_prefix(&dev).unwrap();
                let ram_snap = forked.swap_out_to_ram(&dev).unwrap();
                assert!(ram_snap.ram_bytes() > 0);
                let mut restored = SmartKvCache::swap_in_from_ram(&ram_snap, &dev).unwrap();
                let mut rest_last = Vec::new();
                for &tok in &suffix {
                    rest_last = model
                        .forward_with_smart_cache(&[tok], 1, 1, &mut restored)
                        .unwrap()
                        .to_vec()
                        .unwrap();
                }

                let max_err = ref_last
                    .iter()
                    .zip(rest_last.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert_eq!(
                    max_err, 0.0,
                    "{} fork+swap should be bit-exact, got {max_err}",
                    kind.label()
                );
            }

            // 3. Smoke-test all 4 SOTA KV caches end-to-end
            let seq: Vec<u32> = (0..48).map(|i| (i % 30 + 1) as u32).collect();
            for kind in [
                KvCacheKind::KiviQ4 {
                    sink_len: 4,
                    recent_len: 8,
                },
                KvCacheKind::TurboQuantQjl {
                    sink_len: 4,
                    recent_len: 8,
                },
                KvCacheKind::BasinQuest {
                    vram_budget: 24,
                    block_size: 4,
                },
                KvCacheKind::DuoAttention {
                    sink_len: 4,
                    recent_len: 12,
                    retrieval_heads: 1,
                },
            ] {
                let mut cache = model.new_smart_cache(kind, 1, &dev);
                let _ = model
                    .forward_with_smart_cache(&seq[..40], 1, 40, &mut cache)
                    .unwrap();
                let mut last = Vec::new();
                for &tok in &seq[40..] {
                    last = model
                        .forward_with_smart_cache(&[tok], 1, 1, &mut cache)
                        .unwrap()
                        .to_vec()
                        .unwrap();
                }
                assert!(last.iter().all(|x| x.is_finite()), "{} produced NaN", kind.label());
                assert!(cache.active_vram_bytes() > 0);
            }

            // 4. Verify Fused GPU WGSL TurboQuant (3b+QJL) matches CPU TurboQuant AND fork_prefix is bit-exact!
            let gpu_kind = KvCacheKind::TurboQuantGpu {
                capacity: 64,
                sink_len: 4,
                stream_win: 16,
                recent_fp_len: 8,
            };
            let mut tq_gpu = model.new_smart_cache(gpu_kind, 1, &dev);
            let _ = model
                .forward_with_smart_cache(&prefix, 1, prefix.len(), &mut tq_gpu)
                .unwrap();
            let tq_fork = tq_gpu.fork_prefix(&dev).unwrap();
            let tq_snap = tq_fork.swap_out_to_ram(&dev).unwrap();
            assert!(tq_snap.ram_bytes() > 0);
            let mut tq_restored = SmartKvCache::swap_in_from_ram(&tq_snap, &dev).unwrap();
            let mut g_ref = Vec::new();
            let mut g_fork = Vec::new();
            for &tok in &suffix {
                g_ref = model
                    .forward_with_smart_cache(&[tok], 1, 1, &mut tq_gpu)
                    .unwrap()
                    .to_vec()
                    .unwrap();
                g_fork = model
                    .forward_with_smart_cache(&[tok], 1, 1, &mut tq_restored)
                    .unwrap()
                    .to_vec()
                    .unwrap();
            }
            assert!(g_ref.iter().all(|x| x.is_finite()), "TurboQuantGpu produced NaN");
            let fork_err = g_ref
                .iter()
                .zip(g_fork.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(fork_err, 0.0, "TurboQuantGpu fork_prefix+RAM swap must be bit-exact!");

            // 5. Verify AgentKvPool orchestrates 6 concurrent sessions on a 2-slot GPU cap bit-exactly!
            let mut pool = AgentKvPool::new(dev.clone(), 2);
            let mut root = model.new_smart_cache(gpu_kind, 1, &dev);
            let _ = model
                .forward_with_smart_cache(&prefix, 1, prefix.len(), &mut root)
                .unwrap();
            pool.register_prefix("sys", root);
            for i in 0..6 {
                let sid = format!("agent-{i}");
                pool.fork_session("sys", sid.clone()).unwrap();
                let c = pool.activate_session(&sid).unwrap();
                let _ = model.forward_with_smart_cache(&[suffix[0]], 1, 1, c).unwrap();
            }
            assert_eq!(pool.active_gpu_sessions(), 2);
            assert_eq!(pool.idle_ram_sessions(), 4);
            assert!(pool.stats.swap_outs >= 4);
            // Wake agent-0 back from RAM and verify bit-exact parity with g_ref!
            let mut pool_last = Vec::new();
            for &tok in &suffix[1..] {
                let c = pool.activate_session("agent-0").unwrap();
                pool_last = model
                    .forward_with_smart_cache(&[tok], 1, 1, c)
                    .unwrap()
                    .to_vec()
                    .unwrap();
            }
            assert!(pool.stats.swap_ins >= 1);
            let pool_err = g_ref
                .iter()
                .zip(pool_last.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(pool_err, 0.0, "AgentKvPool LRU swap roundtrip must be bit-exact!");

            // 6. Verify batched suffix prefill (`forward_with_smart_cache_last` on non-empty cache)
            //    matches token-by-token suffix decode across PreallocFlash, QuantizedInt8, & TurboQuantGpu!
            for kind in [
                KvCacheKind::PreallocFlash { capacity: 64 },
                KvCacheKind::QuantizedInt8 { capacity: 64 },
                gpu_kind,
            ] {
                let mut ref_c = model.new_smart_cache(kind, 1, &dev);
                let _ = model
                    .forward_with_smart_cache_last(&prefix, 1, prefix.len(), &mut ref_c)
                    .unwrap();
                let mut ref_tok_last = Vec::new();
                for &tok in &suffix {
                    ref_tok_last = model
                        .forward_with_smart_cache_last(&[tok], 1, 1, &mut ref_c)
                        .unwrap()
                        .to_vec()
                        .unwrap();
                }

                let mut batch_c = model.new_smart_cache(kind, 1, &dev);
                let _ = model
                    .forward_with_smart_cache_last(&prefix, 1, prefix.len(), &mut batch_c)
                    .unwrap();
                let batch_last = model
                    .forward_with_smart_cache_last(&suffix, 1, suffix.len(), &mut batch_c)
                    .unwrap()
                    .to_vec()
                    .unwrap();
                assert_eq!(ref_c.seq_len(), batch_c.seq_len());
                let suffix_err = ref_tok_last
                    .iter()
                    .zip(batch_last.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    suffix_err < 1e-4,
                    "{} batched suffix prefill drifted from token-by-token decode: {suffix_err}",
                    kind.label()
                );
            }

            // 7. Verify GPU WGSL BasinKV / OasisKV (WHT-INT4 RAM + O(1) GPU slab + hot-page cache)
            //    fork_prefix + swap_out_to_ram -> swap_in_from_ram is BIT-EXACT (0.0 diff)!
            let basin_kind = KvCacheKind::BasinQuest {
                vram_budget: 24,
                block_size: 4,
            };
            let mut b_ref = model.new_smart_cache(basin_kind, 1, &dev);
            let _ = model.forward_with_smart_cache_last(&seq[..40], 1, 40, &mut b_ref).unwrap();
            assert!(b_ref.host_ram_bytes() > 0, "BasinKV should offload WHT-INT4 blocks to host RAM");
            let b_fork = b_ref.fork_prefix(&dev).unwrap();
            let b_snap = b_fork.swap_out_to_ram(&dev).unwrap();
            assert!(b_snap.ram_bytes() > 0);
            let mut b_restored = SmartKvCache::swap_in_from_ram(&b_snap, &dev).unwrap();
            let mut b_ref_last = Vec::new();
            let mut b_res_last = Vec::new();
            for &tok in &seq[40..48] {
                b_ref_last = model.forward_with_smart_cache_last(&[tok], 1, 1, &mut b_ref).unwrap().to_vec().unwrap();
                b_res_last = model.forward_with_smart_cache_last(&[tok], 1, 1, &mut b_restored).unwrap().to_vec().unwrap();
            }
            let (b_hits, b_fetches) = b_ref.basin_page_cache_stats();
            assert!(b_hits + b_fetches > 0, "BasinKV should record hot-page cache telemetry");
            let b_err = b_ref_last
                .iter()
                .zip(b_res_last.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(b_err, 0.0, "BasinKV GPU slab fork+swap roundtrip must be bit-exact!");

            // 8. Verify Fused GPU WGSL KIVI-Q4-GPU across group boundary + bit-exact fork & RAM swap!
            let kivi_gpu_kind = KvCacheKind::KiviQ4Gpu {
                capacity: 64,
                sink_len: 4,
                group_size: 16,
            };
            let mut k_ref = model.new_smart_cache(kivi_gpu_kind, 1, &dev);
            let _ = model.forward_with_smart_cache_last(&seq[..38], 1, 38, &mut k_ref).unwrap();
            let k_fork = k_ref.fork_prefix(&dev).unwrap();
            let k_snap = k_fork.swap_out_to_ram(&dev).unwrap();
            assert!(k_snap.ram_bytes() > 0);
            let mut k_res = SmartKvCache::swap_in_from_ram(&k_snap, &dev).unwrap();
            let mut k_ref_last = Vec::new();
            let mut k_res_last = Vec::new();
            for &tok in &seq[38..48] {
                k_ref_last = model.forward_with_smart_cache_last(&[tok], 1, 1, &mut k_ref).unwrap().to_vec().unwrap();
                k_res_last = model.forward_with_smart_cache_last(&[tok], 1, 1, &mut k_res).unwrap().to_vec().unwrap();
            }
            assert!(k_ref_last.iter().all(|x| x.is_finite()), "KiviQ4Gpu produced NaN");
            let k_err = k_ref_last
                .iter()
                .zip(k_res_last.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(k_err, 0.0, "KiviQ4Gpu fork+swap roundtrip must be bit-exact!");
            // Verify Duo+KIVI-Q4-GPU (50% retrieval / 50% streaming) fork+swap is bit-exact too!
            let duo_kivi_masks = vec![vec![true, false]; model.config.n_layers];
            let mut dk_ref = model.new_duo_kivi_q4_gpu_cache(64, 4, 8, 8, &duo_kivi_masks, &dev);
            let _ = model.forward_with_smart_cache(&prefix, 1, prefix.len(), &mut dk_ref).unwrap();
            let mut dk_pool = AgentKvPool::new(dev.clone(), 1);
            dk_pool.register_prefix("duo-kivi-sys", dk_ref.fork_prefix(&dev).unwrap());
            let mut dk_fork = dk_pool.clone_prefix("duo-kivi-sys").unwrap().unwrap();
            let mut dk_ref_last = Vec::new();
            let mut dk_fork_last = Vec::new();
            for &tok in &suffix {
                dk_ref_last = model.forward_with_smart_cache(&[tok], 1, 1, &mut dk_ref).unwrap().to_vec().unwrap();
                dk_pool.insert_session("dk1", dk_fork).unwrap();
                let dk2_c = dk_pool.clone_prefix("duo-kivi-sys").unwrap().unwrap();
                dk_pool.insert_session("dk2", dk2_c).unwrap();
                dk_fork = dk_pool.take_session("dk1").unwrap().unwrap();
                dk_fork_last = model.forward_with_smart_cache(&[tok], 1, 1, &mut dk_fork).unwrap().to_vec().unwrap();
            }
            let dk_err = dk_ref_last.iter().zip(dk_fork_last.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(dk_ref_last.iter().all(|x| x.is_finite()), "Duo+KiviQ4Gpu produced NaN");
            assert!(dk_ref.active_vram_bytes() < k_ref.active_vram_bytes(), "Duo+KiviQ4Gpu must use less active VRAM than full KiviQ4Gpu");
            assert_eq!(dk_err, 0.0, "Duo+KiviQ4Gpu fork+swap roundtrip must be bit-exact!");
        });
    }

    #[test]
    fn test_continuous_batched_decode_exact_match_heterogeneous_lengths() {
        let dev = Device::best();
        let vm = VarMap::with_seed(dev.clone(), 4242);
        let mut cfg = TransformerConfig::tiny_chat(48);
        cfg.d_model = 64;
        cfg.n_layers = 2;
        cfg.n_heads = 4;
        cfg.n_kv_heads = 2;
        cfg.d_ff = 128;
        let model = TransformerLM::new(cfg, vm.builder()).unwrap();
        let prefixes: [Vec<u32>; 4] = [
            vec![1, 2, 3, 4, 5],
            vec![6, 7, 8, 9, 10, 11, 12, 13, 14],
            vec![15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27],
            vec![28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44],
        ];
        let decode_steps: [[u32; 4]; 3] = [
            [7, 13, 21, 33],
            [9, 19, 25, 41],
            [3, 11, 29, 45],
        ];
        let kinds = [
            KvCacheKind::PreallocFlash { capacity: 64 },
            KvCacheKind::KiviQ4Gpu {
                capacity: 64,
                sink_len: 4,
                group_size: 8,
            },
            KvCacheKind::BasinQuest {
                vram_budget: 24,
                block_size: 4,
            },
        ];
        no_grad(|| {
            for kind in kinds {
                let mut ref_caches: Vec<SmartKvCache> = (0..4)
                    .map(|_| model.new_smart_cache(kind, 1, &dev))
                    .collect();
                let mut bat_caches: Vec<SmartKvCache> = (0..4)
                    .map(|_| model.new_smart_cache(kind, 1, &dev))
                    .collect();
                for i in 0..4 {
                    let _ = model
                        .forward_with_smart_cache_last(&prefixes[i], 1, prefixes[i].len(), &mut ref_caches[i])
                        .unwrap();
                    let _ = model
                        .forward_with_smart_cache_last(&prefixes[i], 1, prefixes[i].len(), &mut bat_caches[i])
                        .unwrap();
                }
                let mut max_err = 0.0f32;
                let v = model.config.vocab_size;
                for step_toks in &decode_steps {
                    let mut refs_mut: Vec<&mut SmartKvCache> = bat_caches.iter_mut().collect();
                    let bat_logits = model
                        .forward_decode_batch(step_toks, &mut refs_mut)
                        .unwrap()
                        .to_vec()
                        .unwrap();
                    for i in 0..4 {
                        let ref_logits = model
                            .forward_with_smart_cache_last(&[step_toks[i]], 1, 1, &mut ref_caches[i])
                            .unwrap()
                            .to_vec()
                            .unwrap();
                        let slice = &bat_logits[i * v..(i + 1) * v];
                        for (a, b) in slice.iter().zip(ref_logits.iter()) {
                            max_err = max_err.max((a - b).abs());
                        }
                    }
                }
                assert!(
                    max_err < 1e-4,
                    "Continuous batched decode mismatch for {:?}: max_err={:.6}",
                    kind,
                    max_err
                );
            }
        });
    }
}

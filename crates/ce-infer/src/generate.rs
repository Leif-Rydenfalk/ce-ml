//! Fast KV-cached autoregressive text generation with streaming token callbacks.

use ce_nn::TransformerLM;
use ce_tensor::{no_grad, Result};

use crate::sampler::{NucleusSampler, Sampler, SamplingConfig};
use crate::tokenizer::Tokenizer;

#[derive(Debug, Clone)]
pub struct GenerateConfig {
    pub max_new_tokens: usize,
    pub stop_tokens: Vec<u32>,
    pub sampling: SamplingConfig,
}

impl Default for GenerateConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 96,
            stop_tokens: Vec::new(),
            sampling: SamplingConfig::default(),
        }
    }
}

/// High-level autoregressive generator backed by `TransformerLM` + `KvCache`.
pub struct Generator<'a, T: Tokenizer> {
    pub model: &'a TransformerLM,
    pub tokenizer: &'a T,
}

impl<'a, T: Tokenizer> Generator<'a, T> {
    pub fn new(model: &'a TransformerLM, tokenizer: &'a T) -> Self {
        Self { model, tokenizer }
    }

    /// Generate tokens from `prompt_ids`, invoking `on_token` as each new token is sampled.
    pub fn generate_ids(
        &self,
        prompt_ids: &[u32],
        cfg: &GenerateConfig,
        mut on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        if prompt_ids.is_empty() || cfg.max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        let max_ctx = self.model.config.max_seq_len;
        let prompt_slice = if prompt_ids.len() >= max_ctx {
            &prompt_ids[prompt_ids.len() - (max_ctx - 1)..]
        } else {
            prompt_ids
        };

        let mut sampler = NucleusSampler::new(cfg.sampling.clone());
        let mut generated = Vec::with_capacity(cfg.max_new_tokens);
        let mut history = prompt_slice.to_vec();

        no_grad(|| -> Result<()> {
            let mut cache = self.model.new_kv_cache();

            // 1. Prefill entire prompt in one parallel forward pass
            let logits = self.model.forward_with_cache(
                prompt_slice,
                1,
                prompt_slice.len(),
                Some(&mut cache),
            )?;
            let vocab = self.model.config.vocab_size;
            let last_logits = logits
                .slice(1, prompt_slice.len() - 1, 1)?
                .to_vec()?;
            let mut next_tok = sampler.sample(&last_logits[..vocab], &history);

            for _ in 0..cfg.max_new_tokens {
                if cfg.stop_tokens.contains(&next_tok) {
                    break;
                }
                generated.push(next_tok);
                history.push(next_tok);
                on_token(next_tok);

                if generated.len() >= cfg.max_new_tokens {
                    break;
                }

                // Sliding context window guard if cache reaches max_seq_len
                if cache.seq_len() >= max_ctx {
                    cache.keep_last(max_ctx - 1)?;
                }

                // 2. Single-token incremental decode using KV-cache
                let step_logits = self
                    .model
                    .forward_with_cache(&[next_tok], 1, 1, Some(&mut cache))?
                    .to_vec()?;
                next_tok = sampler.sample(&step_logits[..vocab], &history);
            }
            Ok(())
        })?;

        Ok(generated)
    }

    /// Asynchronously generate tokens using KV-cache (works on Native AND Browser WebGPU!).
    pub async fn generate_ids_async(
        &self,
        prompt_ids: &[u32],
        cfg: &GenerateConfig,
        mut on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        if prompt_ids.is_empty() || cfg.max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        let max_ctx = self.model.config.max_seq_len;
        let prompt_slice = if prompt_ids.len() >= max_ctx {
            &prompt_ids[prompt_ids.len() - (max_ctx - 1)..]
        } else {
            prompt_ids
        };

        let mut sampler = NucleusSampler::new(cfg.sampling.clone());
        let mut generated = Vec::with_capacity(cfg.max_new_tokens);
        let mut history = prompt_slice.to_vec();
        let vocab = self.model.config.vocab_size;

        let mut cache = self.model.new_kv_cache();
        let last_logits_tensor = no_grad(|| {
            let logits = self.model.forward_with_cache(
                prompt_slice,
                1,
                prompt_slice.len(),
                Some(&mut cache),
            )?;
            logits.slice(1, prompt_slice.len() - 1, 1)
        })?;
        let last_logits = last_logits_tensor.to_vec_async().await?;
        let mut next_tok = sampler.sample(&last_logits[..vocab], &history);

        for _ in 0..cfg.max_new_tokens {
            if cfg.stop_tokens.contains(&next_tok) {
                break;
            }
            generated.push(next_tok);
            history.push(next_tok);
            on_token(next_tok);

            if generated.len() >= cfg.max_new_tokens {
                break;
            }

            let step_tensor = no_grad(|| {
                if cache.seq_len() >= max_ctx {
                    cache.keep_last(max_ctx - 1)?;
                }
                self.model
                    .forward_with_cache(&[next_tok], 1, 1, Some(&mut cache))
            })?;
            let step_logits = step_tensor.to_vec_async().await?;
            next_tok = sampler.sample(&step_logits[..vocab], &history);
        }

        Ok(generated)
    }

    /// Generate text continuation for a raw prompt string.
    pub fn generate_text(&self, prompt: &str, cfg: &GenerateConfig) -> Result<String> {
        let ids = self.tokenizer.encode(prompt);
        let out_ids = self.generate_ids(&ids, cfg, |_| {})?;
        Ok(self.tokenizer.decode(&out_ids))
    }
}

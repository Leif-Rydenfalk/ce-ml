//! Composable token sampling strategies: Greedy, Temperature, Top-K, Top-P (nucleus),
//! and Repetition Penalty.

use ce_tensor::Rng;

pub trait Sampler {
    fn sample(&mut self, logits: &[f32], history: &[u32]) -> u32;
}

/// Deterministic argmax sampler.
#[derive(Debug, Default, Clone)]
pub struct GreedySampler;

impl Sampler for GreedySampler {
    fn sample(&mut self, logits: &[f32], _history: &[u32]) -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    }
}

/// Configurable sampling parameters.
#[derive(Debug, Clone)]
pub struct SamplingConfig {
    /// 0.0 means greedy argmax.
    pub temperature: f32,
    /// Keep only top-k tokens (0 disables).
    pub top_k: usize,
    /// Keep smallest prefix whose cumulative probability >= top_p (1.0 disables).
    pub top_p: f32,
    /// Penalize tokens that already appeared in `history` (1.0 disables).
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            repetition_penalty: 1.1,
            seed: 42,
        }
    }
}

impl SamplingConfig {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: 0,
        }
    }
}

/// Full temperature + repetition-penalty + top-k + top-p (nucleus) sampler.
pub struct NucleusSampler {
    config: SamplingConfig,
    rng: Rng,
}

impl NucleusSampler {
    pub fn new(config: SamplingConfig) -> Self {
        let rng = Rng::seed_from_u64(config.seed);
        Self { config, rng }
    }
}

impl Sampler for NucleusSampler {
    fn sample(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        let mut adjusted = logits.to_vec();

        // 1. Repetition penalty (Keskar et al. 2019)
        if (self.config.repetition_penalty - 1.0).abs() > 1e-5 {
            let p = self.config.repetition_penalty;
            for &tok in history {
                if let Some(v) = adjusted.get_mut(tok as usize) {
                    if *v > 0.0 {
                        *v /= p;
                    } else {
                        *v *= p;
                    }
                }
            }
        }

        // 2. Greedy shortcut
        if self.config.temperature <= 1e-5 || self.config.top_k == 1 {
            return GreedySampler.sample(&adjusted, history);
        }

        // 3. Temperature scaling
        let inv_t = 1.0 / self.config.temperature;
        for v in &mut adjusted {
            *v *= inv_t;
        }

        // 4. Sort descending by logit for Top-K and Top-P
        let mut indexed: Vec<(usize, f32)> = adjusted.into_iter().enumerate().collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

        if self.config.top_k > 0 && self.config.top_k < indexed.len() {
            indexed.truncate(self.config.top_k);
        }

        // Softmax over kept candidates
        let max_l = indexed[0].1;
        let mut probs: Vec<f32> = indexed.iter().map(|&(_, l)| (l - max_l).exp()).collect();
        let sum: f32 = probs.iter().sum::<f32>().max(1e-20);
        for p in &mut probs {
            *p /= sum;
        }

        // 5. Nucleus (top-p) cutoff
        if self.config.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut cut = probs.len();
            for (i, &p) in probs.iter().enumerate() {
                cum += p;
                if cum >= self.config.top_p {
                    cut = (i + 1).max(1);
                    break;
                }
            }
            probs.truncate(cut);
            indexed.truncate(cut);
        }

        let pick = self.rng.sample_categorical(&probs);
        indexed[pick].0 as u32
    }
}

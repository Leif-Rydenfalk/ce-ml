//! Datasets and batched data loaders for language modeling and conversational SFT.

use ce_tensor::Rng;

pub const IGNORE_INDEX: u32 = u32::MAX;

/// A single `(input, target)` token sequence example.
#[derive(Debug, Clone)]
pub struct TokenExample {
    pub input_ids: Vec<u32>,
    pub target_ids: Vec<u32>,
}

/// A padded/stacked training batch `[batch_size, seq_len]`.
#[derive(Debug, Clone)]
pub struct TokenBatch {
    pub input_ids: Vec<u32>,
    pub target_ids: Vec<u32>,
    pub batch_size: usize,
    pub seq_len: usize,
    pub ignore_index: u32,
}

impl TokenBatch {
    pub fn num_supervised_tokens(&self) -> usize {
        self.target_ids
            .iter()
            .filter(|&&t| t != self.ignore_index)
            .count()
    }
}

/// Generic dataset trait.
pub trait Dataset {
    type Item;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn get(&self, idx: usize) -> Self::Item;
}

/// Autoregressive next-token dataset over a flat token stream using fixed `seq_len` windows.
pub struct LmDataset {
    tokens: Vec<u32>,
    seq_len: usize,
    stride: usize,
    num_samples: usize,
}

impl LmDataset {
    pub fn new(tokens: Vec<u32>, seq_len: usize, stride: usize) -> Self {
        let stride = stride.max(1);
        let num_samples = if tokens.len() <= seq_len {
            0
        } else {
            (tokens.len() - seq_len - 1) / stride + 1
        };
        Self {
            tokens,
            seq_len,
            stride,
            num_samples,
        }
    }
}

impl Dataset for LmDataset {
    type Item = TokenExample;

    fn len(&self) -> usize {
        self.num_samples
    }

    fn get(&self, idx: usize) -> TokenExample {
        let start = idx * self.stride;
        let input_ids = self.tokens[start..start + self.seq_len].to_vec();
        let target_ids = self.tokens[start + 1..start + 1 + self.seq_len].to_vec();
        TokenExample {
            input_ids,
            target_ids,
        }
    }
}

/// Supervised Fine-Tuning (SFT) chat dataset where each example has token IDs and a per-token
/// boolean loss mask (only predicting assistant tokens, ignoring user prompt & padding!).
pub struct ChatSftDataset {
    examples: Vec<TokenExample>,
    pad_id: u32,
    max_seq_len: usize,
}

impl ChatSftDataset {
    /// Build from `(tokens, predict_mask)` pairs. `predict_mask[i] == true` means token `i`
    /// is predicted as a target (so `target[i - 1] = tokens[i]`).
    pub fn from_masked_sequences(
        sequences: Vec<(Vec<u32>, Vec<bool>)>,
        pad_id: u32,
        max_seq_len: usize,
    ) -> Self {
        let mut examples = Vec::with_capacity(sequences.len());
        for (mut toks, mut mask) in sequences {
            if toks.len() < 2 {
                continue;
            }
            if toks.len() > max_seq_len + 1 {
                toks.truncate(max_seq_len + 1);
                mask.truncate(max_seq_len + 1);
            }
            let len = toks.len() - 1;
            let input_ids = toks[..len].to_vec();
            let mut target_ids = vec![IGNORE_INDEX; len];
            for i in 0..len {
                if mask[i + 1] {
                    target_ids[i] = toks[i + 1];
                }
            }
            if target_ids.iter().any(|&t| t != IGNORE_INDEX) {
                examples.push(TokenExample {
                    input_ids,
                    target_ids,
                });
            }
        }
        Self {
            examples,
            pad_id,
            max_seq_len,
        }
    }

    pub fn pad_id(&self) -> u32 {
        self.pad_id
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }
}

impl Dataset for ChatSftDataset {
    type Item = TokenExample;

    fn len(&self) -> usize {
        self.examples.len()
    }

    fn get(&self, idx: usize) -> TokenExample {
        self.examples[idx].clone()
    }
}

/// Deterministic shuffling batch loader yielding `TokenBatch` padded to the batch's max length.
pub struct TokenDataLoader<'a, D: Dataset<Item = TokenExample>> {
    dataset: &'a D,
    batch_size: usize,
    pad_id: u32,
    indices: Vec<usize>,
    cursor: usize,
    rng: Rng,
}

impl<'a, D: Dataset<Item = TokenExample>> TokenDataLoader<'a, D> {
    pub fn new(dataset: &'a D, batch_size: usize, pad_id: u32, seed: u64) -> Self {
        let mut indices: Vec<usize> = (0..dataset.len()).collect();
        let mut rng = Rng::seed_from_u64(seed);
        rng.shuffle(&mut indices);
        Self {
            dataset,
            batch_size: batch_size.max(1),
            pad_id,
            indices,
            cursor: 0,
            rng,
        }
    }

    /// Yield the next batch, automatically reshuffling when an epoch wraps around.
    pub fn next_batch(&mut self) -> TokenBatch {
        assert!(!self.indices.is_empty(), "dataset cannot be empty");
        let mut items = Vec::with_capacity(self.batch_size);
        for _ in 0..self.batch_size {
            if self.cursor >= self.indices.len() {
                self.rng.shuffle(&mut self.indices);
                self.cursor = 0;
            }
            items.push(self.dataset.get(self.indices[self.cursor]));
            self.cursor += 1;
        }
        collate_batch(&items, self.pad_id)
    }
}

pub fn collate_batch(items: &[TokenExample], pad_id: u32) -> TokenBatch {
    let batch_size = items.len();
    let seq_len = items
        .iter()
        .map(|it| it.input_ids.len())
        .max()
        .unwrap_or(1)
        .max(1);

    let mut input_ids = vec![pad_id; batch_size * seq_len];
    let mut target_ids = vec![IGNORE_INDEX; batch_size * seq_len];
    for (b, item) in items.iter().enumerate() {
        let off = b * seq_len;
        let len = item.input_ids.len();
        input_ids[off..off + len].copy_from_slice(&item.input_ids);
        target_ids[off..off + len].copy_from_slice(&item.target_ids);
    }
    TokenBatch {
        input_ids,
        target_ids,
        batch_size,
        seq_len,
        ignore_index: IGNORE_INDEX,
    }
}

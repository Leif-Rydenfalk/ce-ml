//! Tokenizers: `Tokenizer` trait, byte-level trainable `BpeTokenizer` with atomic special tokens,
//! and minimal `CharTokenizer`.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use ce_tensor::{Result, TensorError};
use serde::{Deserialize, Serialize};

pub const TOK_PAD: &str = "<|pad|>";
pub const TOK_BOS: &str = "<|bos|>";
pub const TOK_EOS: &str = "<|eos|>";
pub const TOK_SYSTEM: &str = "<|system|>";
pub const TOK_USER: &str = "<|user|>";
pub const TOK_ASSISTANT: &str = "<|assistant|>";
pub const TOK_END: &str = "<|end|>";

pub const DEFAULT_SPECIAL_TOKENS: &[&str] = &[
    TOK_PAD,
    TOK_BOS,
    TOK_EOS,
    TOK_SYSTEM,
    TOK_USER,
    TOK_ASSISTANT,
    TOK_END,
];

/// Core tokenizer abstraction.
pub trait Tokenizer {
    fn vocab_size(&self) -> usize;
    fn encode(&self, text: &str) -> Vec<u32>;
    fn decode(&self, ids: &[u32]) -> String;
    fn token_to_id(&self, token: &str) -> Option<u32>;
    fn pad_id(&self) -> u32 {
        self.token_to_id(TOK_PAD).unwrap_or(0)
    }
    fn eos_id(&self) -> u32 {
        self.token_to_id(TOK_EOS).unwrap_or(2)
    }
    fn end_id(&self) -> u32 {
        self.token_to_id(TOK_END).unwrap_or(self.eos_id())
    }
}

/// Byte-level BPE tokenizer with atomic special chat tokens and lossless UTF-8 round-tripping.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BpeTokenizer {
    pub special_tokens: Vec<String>,
    /// Ordered merge rules `(left_id, right_id) -> merged_id`.
    pub merges: Vec<(u32, u32, u32)>,
    pub vocab_size: usize,
    #[serde(skip)]
    special_to_id: HashMap<String, u32>,
    #[serde(skip)]
    merge_rank: HashMap<(u32, u32), (usize, u32)>,
    #[serde(skip)]
    id_to_bytes: Vec<Vec<u8>>,
}

impl BpeTokenizer {
    /// Train a byte-level BPE tokenizer on `corpus` up to `target_vocab_size`.
    pub fn train(corpus: &str, target_vocab_size: usize, special_tokens: &[&str]) -> Self {
        let specials: Vec<String> = special_tokens.iter().map(|s| s.to_string()).collect();
        let byte_offset = specials.len() as u32;
        let base_vocab = specials.len() + 256;
        let target_vocab = target_vocab_size.max(base_vocab);

        // Split corpus by special tokens so we never merge across special boundaries
        let segments = split_preserving_specials(corpus, &specials);
        let mut word_seqs: Vec<Vec<u32>> = Vec::new();
        for (seg, is_special) in segments {
            if is_special || seg.is_empty() {
                continue;
            }
            // Split into whitespace-prefixed chunks (GPT-2 style pre-tokenization)
            for chunk in pretokenize(seg) {
                let ids: Vec<u32> = chunk.bytes().map(|b| byte_offset + b as u32).collect();
                if !ids.is_empty() {
                    word_seqs.push(ids);
                }
            }
        }

        // Deduplicate chunks with frequency weights for fast training!
        let mut freq_map: HashMap<Vec<u32>, usize> = HashMap::new();
        for seq in word_seqs {
            *freq_map.entry(seq).or_insert(0) += 1;
        }
        let mut seqs: Vec<(Vec<u32>, usize)> = freq_map.into_iter().collect();

        let mut merges: Vec<(u32, u32, u32)> = Vec::new();
        let mut next_id = base_vocab as u32;

        while (next_id as usize) < target_vocab {
            let mut pair_counts: HashMap<(u32, u32), usize> = HashMap::new();
            for (seq, freq) in &seqs {
                for w in seq.windows(2) {
                    *pair_counts.entry((w[0], w[1])).or_insert(0) += *freq;
                }
            }
            let Some((&best_pair, &best_count)) = pair_counts
                .iter()
                .max_by(|(p1, c1), (p2, c2)| c1.cmp(c2).then_with(|| p2.cmp(p1)))
            else {
                break;
            };
            if best_count < 2 {
                break;
            }
            let merged_id = next_id;
            next_id += 1;
            merges.push((best_pair.0, best_pair.1, merged_id));

            for (seq, _) in &mut seqs {
                if seq.len() < 2 {
                    continue;
                }
                let mut out = Vec::with_capacity(seq.len());
                let mut i = 0;
                while i < seq.len() {
                    if i + 1 < seq.len() && seq[i] == best_pair.0 && seq[i + 1] == best_pair.1 {
                        out.push(merged_id);
                        i += 2;
                    } else {
                        out.push(seq[i]);
                        i += 1;
                    }
                }
                *seq = out;
            }
        }

        let mut tok = Self {
            special_tokens: specials,
            merges,
            vocab_size: next_id as usize,
            special_to_id: HashMap::new(),
            merge_rank: HashMap::new(),
            id_to_bytes: Vec::new(),
        };
        tok.rebuild_tables();
        tok
    }

    fn rebuild_tables(&mut self) {
        self.special_to_id.clear();
        self.id_to_bytes.clear();
        for (i, s) in self.special_tokens.iter().enumerate() {
            self.special_to_id.insert(s.clone(), i as u32);
            self.id_to_bytes.push(s.as_bytes().to_vec());
        }
        for b in 0u8..=255u8 {
            self.id_to_bytes.push(vec![b]);
        }
        self.merge_rank.clear();
        for (rank, &(a, b, merged)) in self.merges.iter().enumerate() {
            self.merge_rank.insert((a, b), (rank, merged));
            let mut bytes = self.id_to_bytes[a as usize].clone();
            bytes.extend_from_slice(&self.id_to_bytes[b as usize]);
            if self.id_to_bytes.len() <= merged as usize {
                self.id_to_bytes.resize(merged as usize + 1, Vec::new());
            }
            self.id_to_bytes[merged as usize] = bytes;
        }
        self.vocab_size = self.id_to_bytes.len();
    }

    fn encode_chunk(&self, chunk: &str) -> Vec<u32> {
        let byte_offset = self.special_tokens.len() as u32;
        let mut ids: Vec<u32> = chunk.bytes().map(|b| byte_offset + b as u32).collect();
        while ids.len() >= 2 {
            let mut best: Option<(usize, usize, u32)> = None; // (pos, rank, merged_id)
            for i in 0..ids.len() - 1 {
                if let Some(&(rank, merged)) = self.merge_rank.get(&(ids[i], ids[i + 1])) {
                    if best.is_none_or(|(_, br, _)| rank < br) {
                        best = Some((i, rank, merged));
                    }
                }
            }
            let Some((_, _, merged_id)) = best else {
                break;
            };
            let target_pair = self.merges[(merged_id as usize) - self.special_tokens.len() - 256];
            let mut out = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == target_pair.0 && ids[i + 1] == target_pair.1 {
                    out.push(merged_id);
                    i += 2;
                } else {
                    out.push(ids[i]);
                    i += 1;
                }
            }
            ids = out;
        }
        ids
    }

    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| TensorError::InvalidArg(format!("tokenizer serialize error: {e}")))?;
        fs::write(path, json)?;
        Ok(())
    }

    pub fn from_json(json: &str) -> Result<Self> {
        let mut tok: Self = serde_json::from_str(json)
            .map_err(|e| TensorError::InvalidArg(format!("tokenizer deserialize error: {e}")))?;
        tok.rebuild_tables();
        Ok(tok)
    }

    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let json = fs::read_to_string(path)?;
        Self::from_json(&json)
    }

    /// Decode tokens omitting special control tokens (clean user-facing text).
    pub fn decode_clean(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        let n_spec = self.special_tokens.len() as u32;
        for &id in ids {
            if id < n_spec {
                continue;
            }
            if let Some(b) = self.id_to_bytes.get(id as usize) {
                bytes.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

impl Tokenizer for BpeTokenizer {
    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for (seg, is_special) in split_preserving_specials(text, &self.special_tokens) {
            if is_special {
                if let Some(&id) = self.special_to_id.get(seg) {
                    out.push(id);
                }
            } else {
                for chunk in pretokenize(seg) {
                    out.extend(self.encode_chunk(chunk));
                }
            }
        }
        out
    }

    fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(b) = self.id_to_bytes.get(id as usize) {
                bytes.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.special_to_id.get(token).copied()
    }
}

fn split_preserving_specials<'a>(text: &'a str, specials: &'a [String]) -> Vec<(&'a str, bool)> {
    let mut out = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let mut earliest: Option<(usize, &str)> = None;
        for sp in specials {
            if let Some(pos) = rest.find(sp.as_str()) {
                if earliest.is_none_or(|(ep, _)| pos < ep) {
                    earliest = Some((pos, sp.as_str()));
                }
            }
        }
        match earliest {
            Some((0, sp)) => {
                out.push((sp, true));
                rest = &rest[sp.len()..];
            }
            Some((pos, sp)) => {
                out.push((&rest[..pos], false));
                out.push((sp, true));
                rest = &rest[pos + sp.len()..];
            }
            None => {
                out.push((rest, false));
                break;
            }
        }
    }
    out
}

/// Simple GPT-style pre-tokenizer splitting on word/space/punctuation boundaries.
fn pretokenize(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        if bytes[i] == b'\n' {
            i += 1;
            chunks.push(&text[start..i]);
            continue;
        }
        if bytes[i] == b' ' {
            i += 1;
        }
        if i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'\'') {
                i += 1;
            }
        } else if i < bytes.len() && bytes[i] != b'\n' {
            // Advance by one UTF-8 char (punctuation or multibyte)
            let ch_len = text[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            i += ch_len;
        }
        if i > start {
            chunks.push(&text[start..i]);
        }
    }
    chunks
}

/// Minimal character-level tokenizer for quick experiments.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharTokenizer {
    pub vocab: Vec<String>,
    #[serde(skip)]
    tok_to_id: HashMap<String, u32>,
}

impl CharTokenizer {
    pub fn from_corpus(corpus: &str, special_tokens: &[&str]) -> Self {
        let mut vocab: Vec<String> = special_tokens.iter().map(|s| s.to_string()).collect();
        let mut seen: HashMap<String, u32> = HashMap::new();
        for (i, s) in vocab.iter().enumerate() {
            seen.insert(s.clone(), i as u32);
        }
        let mut chars: Vec<char> = corpus.chars().collect();
        chars.sort_unstable();
        chars.dedup();
        for ch in chars {
            let s = ch.to_string();
            if !seen.contains_key(&s) {
                let id = vocab.len() as u32;
                seen.insert(s.clone(), id);
                vocab.push(s);
            }
        }
        Self {
            vocab,
            tok_to_id: seen,
        }
    }
}

impl Tokenizer for CharTokenizer {
    fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        let specials: Vec<String> = self
            .vocab
            .iter()
            .filter(|s| s.starts_with("<|") && s.ends_with("|>"))
            .cloned()
            .collect();
        let mut out = Vec::new();
        for (seg, is_special) in split_preserving_specials(text, &specials) {
            if is_special {
                if let Some(&id) = self.tok_to_id.get(seg) {
                    out.push(id);
                }
            } else {
                for ch in seg.chars() {
                    if let Some(&id) = self.tok_to_id.get(&ch.to_string()) {
                        out.push(id);
                    }
                }
            }
        }
        out
    }

    fn decode(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        for &id in ids {
            if let Some(s) = self.vocab.get(id as usize) {
                out.push_str(s);
            }
        }
        out
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tok_to_id.get(token).copied()
    }
}

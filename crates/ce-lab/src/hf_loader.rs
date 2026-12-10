//! Pure-Rust, zero-PyTorch HuggingFace `safetensors` (BF16/FP16/FP32) + ByteLevel BPE
//! `tokenizer.json` loader for running real pretrained open-source LLMs (like `SmolLM2-135M-Instruct`)
//! natively inside our from-scratch `ce-tensor` + `ce-nn` GPU engine!

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use ce_nn::{FfnKind, NormKind, TransformerConfig, TransformerLM, VarMap};
use ce_tensor::{Device, RawTensor, Result, Shape, TensorError};
use serde::Deserialize;

// ── 1. HuggingFace `config.json` -> `ce-nn::TransformerConfig` ──────────────

#[derive(Debug, Deserialize)]
pub struct HfLlamaConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub vocab_size: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_tie")]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_bos")]
    pub bos_token_id: u32,
    #[serde(default = "default_eos")]
    pub eos_token_id: u32,
}

fn default_eps() -> f32 { 1e-5 }
fn default_theta() -> f32 { 100_000.0 }
fn default_tie() -> bool { true }
fn default_bos() -> u32 { 1 }
fn default_eos() -> u32 { 2 }

impl HfLlamaConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let s = fs::read_to_string(path)?;
        serde_json::from_str(&s)
            .map_err(|e| TensorError::InvalidArg(format!("config.json parse error: {e}")))
    }

    pub fn to_transformer_config(&self, max_seq_len: usize) -> TransformerConfig {
        TransformerConfig {
            vocab_size: self.vocab_size,
            d_model: self.hidden_size,
            n_layers: self.num_hidden_layers,
            n_heads: self.num_attention_heads,
            n_kv_heads: self.num_key_value_heads,
            d_ff: self.intermediate_size,
            max_seq_len,
            norm_kind: NormKind::RmsNorm,
            ffn_kind: FfnKind::SwiGLU,
            pre_norm: true,
            use_rope: true,
            rope_theta: self.rope_theta,
            causal: true,
            use_bias: false,
            tie_embeddings: self.tie_word_embeddings,
            norm_eps: self.rms_norm_eps,
        }
    }
}

// ── 2. Zero-Dependency `safetensors` BF16 / F16 / F32 Loader ────────────────

#[derive(Debug, Deserialize)]
struct StTensorMeta {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[inline]
fn bf16_to_f32(b0: u8, b1: u8) -> f32 {
    let bits = (u16::from_le_bytes([b0, b1]) as u32) << 16;
    f32::from_bits(bits)
}

#[inline]
fn f16_to_f32(b0: u8, b1: u8) -> f32 {
    let h = u16::from_le_bytes([b0, b1]);
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as i32;
    let frac = (h & 0x3FF) as u32;
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let v = (frac as f32) * 2.0f32.powi(-24);
            if sign != 0 { -v } else { v }
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (frac << 13))
    } else {
        let e32 = ((exp + 112) as u32) << 23;
        f32::from_bits(sign | e32 | (frac << 13))
    }
}

fn map_hf_name_to_ceml(hf_name: &str) -> Option<String> {
    if hf_name == "model.embed_tokens.weight" {
        return Some("tok_emb.weight".into());
    }
    if hf_name == "model.norm.weight" {
        return Some("final_norm.weight".into());
    }
    if hf_name == "lm_head.weight" {
        return Some("lm_head.weight".into());
    }
    let rest = hf_name.strip_prefix("model.layers.")?;
    let (idx, tail) = rest.split_once('.')?;
    let mapped = match tail {
        "input_layernorm.weight" => format!("blocks.{idx}.norm1.weight"),
        "post_attention_layernorm.weight" => format!("blocks.{idx}.norm2.weight"),
        "self_attn.q_proj.weight" => format!("blocks.{idx}.attn.q_proj.weight"),
        "self_attn.k_proj.weight" => format!("blocks.{idx}.attn.k_proj.weight"),
        "self_attn.v_proj.weight" => format!("blocks.{idx}.attn.v_proj.weight"),
        "self_attn.q_proj.bias" => format!("blocks.{idx}.attn.q_proj.bias"),
        "self_attn.k_proj.bias" => format!("blocks.{idx}.attn.k_proj.bias"),
        "self_attn.v_proj.bias" => format!("blocks.{idx}.attn.v_proj.bias"),
        "self_attn.o_proj.weight" => format!("blocks.{idx}.attn.o_proj.weight"),
        "mlp.gate_proj.weight" => format!("blocks.{idx}.ffn.gate_proj.weight"),
        "mlp.up_proj.weight" => format!("blocks.{idx}.ffn.up_proj.weight"),
        "mlp.down_proj.weight" => format!("blocks.{idx}.ffn.down_proj.weight"),
        _ => return None,
    };
    Some(mapped)
}

/// Load a complete HuggingFace Llama-architecture `safetensors` checkpoint (`SmolLM2-135M`, etc.)
/// directly into `ce-nn::TransformerLM` on CPU or GPU (`wgpu` Vulkan/Metal)!
pub fn load_hf_llama_model(
    model_dir: &Path,
    max_seq_len: usize,
    device: &Device,
) -> Result<(VarMap, TransformerLM, HfLlamaConfig)> {
    let hf_cfg = HfLlamaConfig::load(&model_dir.join("config.json"))?;
    let t_cfg = hf_cfg.to_transformer_config(max_seq_len);

    let varmap = VarMap::new_for_load(device.clone());
    let mut model = TransformerLM::new(t_cfg, varmap.builder())?;
    device.sync();

    let st_path = model_dir.join("model.safetensors");
    let mut file = File::open(&st_path)?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let hdr_len = u64::from_le_bytes(len_buf) as usize;
    let mut hdr_bytes = vec![0u8; hdr_len];
    file.read_exact(&mut hdr_bytes)?;
    let data_start = 8u64 + hdr_len as u64;

    let raw_hdr: HashMap<String, serde_json::Value> = serde_json::from_slice(&hdr_bytes)
        .map_err(|e| TensorError::InvalidArg(format!("safetensors header error: {e}")))?;

    let param_map: HashMap<String, ce_tensor::Tensor> = varmap.named_params().into_iter().collect();
    let mut loaded_count = 0usize;

    for (hf_name, meta_val) in raw_hdr {
        if hf_name == "__metadata__" {
            continue;
        }
        let Some(ceml_name) = map_hf_name_to_ceml(&hf_name) else {
            continue;
        };
        let param_opt = param_map.get(&ceml_name);
        let is_qkv_bias = ceml_name.ends_with(".bias");
        if param_opt.is_none() && !is_qkv_bias {
            continue;
        }
        let meta: StTensorMeta = serde_json::from_value(meta_val)
            .map_err(|e| TensorError::InvalidArg(format!("tensor meta {hf_name}: {e}")))?;
        let byte_len = meta.data_offsets[1] - meta.data_offsets[0];
        let mut raw_buf = vec![0u8; byte_len];
        file.seek(SeekFrom::Start(data_start + meta.data_offsets[0] as u64))?;
        file.read_exact(&mut raw_buf)?;

        let floats: Vec<f32> = match meta.dtype.as_str() {
            "BF16" => raw_buf
                .chunks_exact(2)
                .map(|c| bf16_to_f32(c[0], c[1]))
                .collect(),
            "F16" => raw_buf
                .chunks_exact(2)
                .map(|c| f16_to_f32(c[0], c[1]))
                .collect(),
            "F32" => raw_buf
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            other => {
                return Err(TensorError::InvalidArg(format!(
                    "unsupported safetensors dtype {other} for {hf_name}"
                )));
            }
        };

        let raw_t = RawTensor::from_vec(floats, Shape::new(meta.shape), device)?;
        if is_qkv_bias {
            model.set_block_qkv_bias(&ceml_name, ce_tensor::Tensor::from_raw(raw_t, false));
        } else if let Some(param) = param_opt {
            param.set_data(raw_t)?;
            loaded_count += 1;
        }
        // Periodically poll/reclaim replaced GPU buffers so Metal/Vulkan staging memory
        // never balloons across 290+ large weight uploads (critical on 6-8 GB GPUs).
        if byte_len >= 4 * 1024 * 1024 || loaded_count % 16 == 0 {
            device.sync();
        }
    }

    if loaded_count < param_map.len() {
        return Err(TensorError::InvalidArg(format!(
            "safetensors load incomplete: loaded {loaded_count}/{} tensors",
            param_map.len()
        )));
    }
    if let Device::Gpu(g) = device {
        g.clear_pool();
    }
    Ok((varmap, model, hf_cfg))
}

/// Load a HuggingFace Llama-architecture `safetensors` checkpoint directly into **W4A32**
/// (`QuantizedW4Matrix` group-32 on GPU/CPU) for all transformer block linear projections
/// (`q/k/v/o/gate/up/down_proj`), keeping `tok_emb` and `RmsNorm` weights in FP32!
/// Never allocates FP32 linear weights on GPU: cuts VRAM ~3.2x-4.1x (135M: 168 MB, 360M: 356 MB)
/// and unlocks fused `W4_FUSED_SWIGLU_BATCH` + `W4_GEMV_WARP32` on Pascal GTX 1060!
pub fn load_hf_llama_model_w4(
    model_dir: &Path,
    max_seq_len: usize,
    device: &Device,
) -> Result<(VarMap, TransformerLM, HfLlamaConfig)> {
    let hf_cfg = HfLlamaConfig::load(&model_dir.join("config.json"))?;
    let t_cfg = hf_cfg.to_transformer_config(max_seq_len);

    let varmap = VarMap::new_for_load(device.clone());
    let mut model = TransformerLM::new(t_cfg, varmap.builder())?;
    device.sync();

    let st_path = model_dir.join("model.safetensors");
    let mut file = File::open(&st_path)?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let hdr_len = u64::from_le_bytes(len_buf) as usize;
    let mut hdr_bytes = vec![0u8; hdr_len];
    file.read_exact(&mut hdr_bytes)?;
    let data_start = 8u64 + hdr_len as u64;

    let raw_hdr: HashMap<String, serde_json::Value> = serde_json::from_slice(&hdr_bytes)
        .map_err(|e| TensorError::InvalidArg(format!("safetensors header error: {e}")))?;

    let param_map: HashMap<String, ce_tensor::Tensor> = varmap.named_params().into_iter().collect();
    let mut loaded_count = 0usize;
    let mut w4_bytes = 0usize;
    let mut fp32_bytes = 0usize;

    for (hf_name, meta_val) in raw_hdr {
        if hf_name == "__metadata__" {
            continue;
        }
        let Some(ceml_name) = map_hf_name_to_ceml(&hf_name) else {
            continue;
        };
        let param_opt = param_map.get(&ceml_name);
        let is_qkv_bias = ceml_name.ends_with(".bias");
        if param_opt.is_none() && !is_qkv_bias {
            continue;
        }
        let meta: StTensorMeta = serde_json::from_value(meta_val)
            .map_err(|e| TensorError::InvalidArg(format!("tensor meta {hf_name}: {e}")))?;
        let byte_len = meta.data_offsets[1] - meta.data_offsets[0];
        let mut raw_buf = vec![0u8; byte_len];
        file.seek(SeekFrom::Start(data_start + meta.data_offsets[0] as u64))?;
        file.read_exact(&mut raw_buf)?;

        let floats: Vec<f32> = match meta.dtype.as_str() {
            "BF16" => raw_buf.chunks_exact(2).map(|c| bf16_to_f32(c[0], c[1])).collect(),
            "F16" => raw_buf.chunks_exact(2).map(|c| f16_to_f32(c[0], c[1])).collect(),
            "F32" => raw_buf.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            other => {
                return Err(TensorError::InvalidArg(format!(
                    "unsupported safetensors dtype {other} for {hf_name}"
                )));
            }
        };

        let is_block_linear = ceml_name.starts_with("blocks.")
            && ceml_name.ends_with("_proj.weight")
            && meta.shape.len() == 2
            && meta.shape[1] % 32 == 0;

        if is_qkv_bias {
            let b_sz = floats.len() * 4;
            w4_bytes += b_sz;
            fp32_bytes += b_sz;
            let raw_t = RawTensor::from_vec(floats, Shape::new(meta.shape), device)?;
            model.set_block_qkv_bias(&ceml_name, ce_tensor::Tensor::from_raw(raw_t, false));
        } else if is_block_linear {
            let w4 = ce_tensor::quant_ops::QuantizedW4Matrix::from_fp32_slice(
                &floats,
                meta.shape[0],
                meta.shape[1],
                device,
            )?;
            w4_bytes += w4.vram_bytes();
            fp32_bytes += w4.fp32_equivalent_bytes();
            if !model.set_block_linear_w4(&ceml_name, w4) {
                if let Some(param) = param_opt {
                    let raw_t = RawTensor::from_vec(floats, Shape::new(meta.shape), device)?;
                    param.set_data(raw_t)?;
                }
            }
            loaded_count += 1;
        } else if ceml_name == "tok_emb.weight" && meta.shape.len() == 2 && meta.shape[1] % 32 == 0 {
            let b_sz = floats.len() * 4;
            let vram = model.tok_emb.set_w4(floats, device)?;
            w4_bytes += vram;
            fp32_bytes += b_sz;
            loaded_count += 1;
        } else if let Some(param) = param_opt {
            let b_sz = floats.len() * 4;
            w4_bytes += b_sz;
            fp32_bytes += b_sz;
            let raw_t = RawTensor::from_vec(floats, Shape::new(meta.shape), device)?;
            param.set_data(raw_t)?;
            loaded_count += 1;
        }
        if byte_len >= 4 * 1024 * 1024 || loaded_count % 16 == 0 {
            device.sync();
        }
    }

    if loaded_count < param_map.len() {
        return Err(TensorError::InvalidArg(format!(
            "safetensors W4 load incomplete: loaded {loaded_count}/{} tensors",
            param_map.len()
        )));
    }
    if let Device::Gpu(g) = device {
        g.clear_pool();
    }
    device.sync();
    println!(
        "[W4A32 Loader] Loaded {} tensors: {:.1} MB GPU VRAM vs {:.1} MB FP32 ({:.2}x weight compression)",
        loaded_count,
        w4_bytes as f64 / 1_048_576.0,
        fp32_bytes as f64 / 1_048_576.0,
        fp32_bytes as f64 / w4_bytes.max(1) as f64,
    );
    Ok((varmap, model, hf_cfg))
}

// ── 3. Pure-Rust HuggingFace ByteLevel BPE `tokenizer.json` Engine ──────────

pub struct HfBpeTokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<String>,
    merges: HashMap<(String, String), usize>,
    added_tokens: Vec<(String, u32)>,
    byte_to_unicode: [char; 256],
    unicode_to_byte: HashMap<char, u8>,
    pub im_start_id: u32,
    pub im_end_id: u32,
    pub eos_id: u32,
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::new();
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    for (b, c_u32) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c_u32).unwrap();
        b2u[b as usize] = ch;
        u2b.insert(ch, b);
    }
    (b2u, u2b)
}

impl HfBpeTokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        let root: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| TensorError::InvalidArg(format!("tokenizer.json parse error: {e}")))?;

        let vocab_obj = root["model"]["vocab"]
            .as_object()
            .ok_or_else(|| TensorError::InvalidArg("missing model.vocab".into()))?;
        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        let mut max_id = 0usize;
        for (tok, id_v) in vocab_obj {
            let id = id_v.as_u64().unwrap_or(0) as u32;
            vocab.insert(tok.clone(), id);
            max_id = max_id.max(id as usize);
        }

        let mut added_tokens = Vec::new();
        if let Some(arr) = root["added_tokens"].as_array() {
            for item in arr {
                if let (Some(content), Some(id)) =
                    (item["content"].as_str(), item["id"].as_u64())
                {
                    let uid = id as u32;
                    vocab.insert(content.to_string(), uid);
                    added_tokens.push((content.to_string(), uid));
                    max_id = max_id.max(uid as usize);
                }
            }
        }
        // Sort longest special token first for greedy match
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut id_to_token = vec![String::new(); max_id + 1];
        for (tok, &id) in &vocab {
            id_to_token[id as usize] = tok.clone();
        }

        let mut merges = HashMap::new();
        if let Some(arr) = root["model"]["merges"].as_array() {
            for (rank, m) in arr.iter().enumerate() {
                if let Some(s) = m.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                } else if let Some(pair) = m.as_array() {
                    if pair.len() == 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            merges.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                }
            }
        }

        let (byte_to_unicode, unicode_to_byte) = build_gpt2_byte_maps();
        let im_start_id = vocab.get("<|im_start|>").copied().unwrap_or(1);
        let im_end_id = vocab.get("<|im_end|>").copied().unwrap_or(2);
        let eos_id = vocab.get("<|endoftext|>").copied().unwrap_or(im_end_id);

        Ok(Self {
            vocab,
            id_to_token,
            merges,
            added_tokens,
            byte_to_unicode,
            unicode_to_byte,
            im_start_id,
            im_end_id,
            eos_id,
        })
    }

    /// GPT-2 / Llama-style pre-tokenization splitting into word/number/punct/whitespace chunks.
    fn pretokenize(text: &str) -> Vec<String> {
        let mut chunks = Vec::new();
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut i = 0;
        while i < n {
            let b = bytes[i];
            // Newlines kept as individual chunks
            if b == b'\n' || b == b'\r' {
                let start = i;
                while i < n && (bytes[i] == b'\n' || bytes[i] == b'\r') {
                    i += 1;
                }
                chunks.push(text[start..i].to_string());
                continue;
            }
            // Optional single leading space attached to following word/number/punct
            let start = i;
            if b == b' ' && i + 1 < n && bytes[i + 1] != b' ' && bytes[i + 1] != b'\n' {
                i += 1;
            }
            let c0 = bytes[i];
            if c0.is_ascii_alphabetic() || c0 >= 0x80 {
                while i < n && (bytes[i].is_ascii_alphabetic() || bytes[i] >= 0x80) {
                    i += 1;
                }
            } else if c0.is_ascii_digit() {
                // SmolLM2 splits digits individually or in short runs (1 digit per chunk matches Llama3/SmolLM2 Digits splitter!)
                i += 1;
            } else if c0 == b' ' || c0 == b'\t' {
                while i < n && (bytes[i] == b' ' || bytes[i] == b'\t') {
                    i += 1;
                }
            } else {
                i += 1;
            }
            chunks.push(text[start..i].to_string());
        }
        chunks
    }

    fn bpe_encode_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        let mut word: Vec<String> = chunk
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_unicode[b as usize].to_string())
            .collect();
        if word.is_empty() {
            return;
        }
        while word.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..word.len() - 1 {
                if let Some(&rank) = self.merges.get(&(word[i].clone(), word[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let merged = format!("{}{}", word[best_idx], word[best_idx + 1]);
            word[best_idx] = merged;
            word.remove(best_idx + 1);
        }
        for sym in word {
            if let Some(&id) = self.vocab.get(&sym) {
                out.push(id);
            }
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // Check for special/added tokens (e.g. `<|im_start|>`, `<|im_end|>`)
            let mut earliest: Option<(usize, usize, u32)> = None;
            for (tok, id) in &self.added_tokens {
                if tok.len() >= 4 && tok.starts_with("<|") {
                    if let Some(pos) = rest.find(tok.as_str()) {
                        if earliest.map(|e| pos < e.0).unwrap_or(true) {
                            earliest = Some((pos, tok.len(), *id));
                        }
                    }
                }
            }
            match earliest {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        for ch in Self::pretokenize(&rest[..pos]) {
                            self.bpe_encode_chunk(&ch, &mut out);
                        }
                    }
                    out.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    for ch in Self::pretokenize(rest) {
                        self.bpe_encode_chunk(&ch, &mut out);
                    }
                    break;
                }
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if id == self.im_start_id || id == self.im_end_id || id == self.eos_id {
                continue;
            }
            if let Some(tok) = self.id_to_token.get(id as usize) {
                for ch in tok.chars() {
                    if let Some(&b) = self.unicode_to_byte.get(&ch) {
                        bytes.push(b);
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn format_chatml(&self, system: &str, history: &[(String, String)]) -> String {
        let mut s = format!("<|im_start|>system\n{system}<|im_end|>\n");
        for (role, content) in history {
            s.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
        }
        s.push_str("<|im_start|>assistant\n");
        s
    }
}

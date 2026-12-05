//! WebAssembly + WebGPU entry points for training and running custom Rust Transformers
//! directly inside a browser (or any WebAssembly host).

use ce_infer::{
    BpeTokenizer, ChatMessage, ChatSession, ChatTemplate, GenerateConfig, SamplingConfig,
    Tokenizer, DEFAULT_SPECIAL_TOKENS,
};
use ce_nn::{TransformerConfig, TransformerLM, VarMap};
use ce_tensor::Device;
use ce_train::{
    clip_grad_norm_async, AdamW, AdamWConfig, ChatSftDataset, Dataset, Optimizer, TokenDataLoader,
};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

const SYSTEM_PROMPT: &str =
    "You are BitBot, a tiny dumb chatbot trained from scratch in pure Rust on WebGPU.";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct WasmCheckpointMeta {
    model_config: TransformerConfig,
    system_prompt: String,
    final_loss: f32,
    steps: usize,
}

fn default_conversations() -> Vec<Vec<ChatMessage>> {
    let pairs: &[(&str, &str)] = &[
        ("hi", "Hi! I am BitBot running on WebGPU in your browser!"),
        ("hello", "Hello! Nice to meet you!"),
        ("who are you?", "I am BitBot, a tiny Rust Transformer running on WebAssembly and WebGPU."),
        ("what is rust?", "Rust is a fast, memory-safe systems language that compiles to native and WebAssembly."),
        ("what is webgpu?", "WebGPU lets shaders run directly on your GPU from inside the browser!"),
        ("what is 2 + 2?", "2 + 2 is 4!"),
        ("tell me a joke", "Why did the shader cross the GPU? To reach the next workgroup barrier!"),
        ("bye", "Bye! See you next forward pass!"),
    ];
    pairs
        .iter()
        .map(|(u, a)| {
            vec![
                ChatMessage::system(SYSTEM_PROMPT),
                ChatMessage::user(*u),
                ChatMessage::assistant(*a),
            ]
        })
        .collect()
}

/// Interactive browser WebGPU Transformer trainer & chatbot exported to JavaScript via `wasm-bindgen`.
#[wasm_bindgen]
pub struct WasmChatbot {
    device: Device,
    varmap: VarMap,
    model: TransformerLM,
    tokenizer: BpeTokenizer,
    optimizer: AdamW,
    dataset: ChatSftDataset,
    step: usize,
    last_loss: f32,
}

#[wasm_bindgen]
impl WasmChatbot {
    /// Initialize a new tiny TransformerLM on Browser WebGPU (with automatic CPU fallback).
    pub async fn create(d_model: usize, n_layers: usize) -> Result<WasmChatbot, JsValue> {
        let device = Device::best_async().await;
        let convs = default_conversations();
        let mut corpus = String::new();
        for c in &convs {
            for m in c {
                corpus.push_str(&m.content);
                corpus.push('\n');
            }
        }
        let tokenizer = BpeTokenizer::train(&corpus, 384, DEFAULT_SPECIAL_TOKENS);
        let encoded: Vec<(Vec<u32>, Vec<bool>)> = convs
            .iter()
            .map(|c| ChatTemplate::encode_sft(c, &tokenizer))
            .collect();
        let dataset = ChatSftDataset::from_masked_sequences(encoded, tokenizer.pad_id(), 128);

        let mut cfg = TransformerConfig::tiny_chat(tokenizer.vocab_size());
        cfg.d_model = d_model.max(32);
        cfg.n_layers = n_layers.max(1);
        cfg.n_heads = 4;
        cfg.n_kv_heads = 2;
        cfg.d_ff = cfg.d_model * 3;
        cfg.max_seq_len = 128;

        let varmap = VarMap::with_seed(device.clone(), 42);
        let model = TransformerLM::new(cfg, varmap.builder())
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let optimizer = AdamW::new(varmap.params(), AdamWConfig::default());

        Ok(WasmChatbot {
            device,
            varmap,
            model,
            tokenizer,
            optimizer,
            dataset,
            step: 0,
            last_loss: 0.0,
        })
    }

    /// Load a pretrained `.ceml` checkpoint + `tokenizer.json` directly into Browser WebGPU!
    pub async fn from_checkpoint(
        ckpt_bytes: &[u8],
        tokenizer_json: &str,
    ) -> Result<WasmChatbot, JsValue> {
        let device = Device::best_async().await;
        let tokenizer = BpeTokenizer::from_json(tokenizer_json)
            .map_err(|e| JsValue::from_str(&format!("tokenizer parse error: {e}")))?;
        let meta_val = VarMap::read_metadata_bytes(ckpt_bytes)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let meta: WasmCheckpointMeta = serde_json::from_value(meta_val)
            .map_err(|e| JsValue::from_str(&format!("meta parse error: {e}")))?;

        let varmap = VarMap::with_seed(device.clone(), 42);
        let model = TransformerLM::new(meta.model_config, varmap.builder())
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        varmap
            .load_bytes(ckpt_bytes)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let optimizer = AdamW::new(varmap.params(), AdamWConfig::default());

        let convs = default_conversations();
        let encoded: Vec<(Vec<u32>, Vec<bool>)> = convs
            .iter()
            .map(|c| ChatTemplate::encode_sft(c, &tokenizer))
            .collect();
        let dataset = ChatSftDataset::from_masked_sequences(encoded, tokenizer.pad_id(), 192);

        Ok(WasmChatbot {
            device,
            varmap,
            model,
            tokenizer,
            optimizer,
            dataset,
            step: meta.steps,
            last_loss: meta.final_loss,
        })
    }

    pub fn device_name(&self) -> String {
        self.device.name()
    }

    pub fn num_params(&self) -> usize {
        self.varmap.num_params()
    }

    pub fn step_count(&self) -> usize {
        self.step
    }

    pub fn pool_stats_json(&self) -> String {
        if let Some(s) = self.device.pool_stats() {
            format!(
                "{{\"hits\":{},\"misses\":{},\"recycled\":{},\"pooled_buffers\":{},\"pooled_bytes\":{}}}",
                s.hits, s.misses, s.recycled, s.pooled_buffers, s.pooled_bytes
            )
        } else {
            "{}".to_string()
        }
    }

    /// Execute one full training step (forward + backward + grad clip + AdamW) on WebGPU.
    pub async fn train_step(&mut self, batch_size: usize, lr: f32) -> Result<f32, JsValue> {
        let mut loader = TokenDataLoader::new(
            &self.dataset,
            batch_size.min(self.dataset.len().max(1)),
            self.tokenizer.pad_id(),
            42 + self.step as u64,
        );
        let batch = loader.next_batch();

        self.optimizer.zero_grad();
        let loss = self
            .model
            .loss(
                &batch.input_ids,
                &batch.target_ids,
                batch.batch_size,
                batch.seq_len,
                batch.ignore_index,
            )
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let loss_val = loss
            .to_scalar_async()
            .await
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        loss.backward()
            .map_err(|e| JsValue::from_str(&e.to_string()))?;

        let params = self.varmap.params();
        let _ = clip_grad_norm_async(&params, 1.0)
            .await
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        self.optimizer
            .step(lr)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        self.device.flush();

        self.step += 1;
        self.last_loss = loss_val;
        Ok(loss_val)
    }

    /// Generate a reply using KV-cached decoding on WebGPU!
    pub async fn chat(&self, user_msg: &str, temperature: f32) -> Result<String, JsValue> {
        let mut session = ChatSession::new(
            &self.model,
            &self.tokenizer,
            Some(SYSTEM_PROMPT),
            GenerateConfig {
                max_new_tokens: 64,
                stop_tokens: Vec::new(),
                sampling: if temperature <= 1e-4 {
                    SamplingConfig::greedy()
                } else {
                    SamplingConfig {
                        temperature,
                        top_k: 20,
                        top_p: 0.9,
                        repetition_penalty: 1.1,
                        seed: 1337 + self.step as u64,
                    }
                },
            },
        );
        session
            .reply_async(user_msg)
            .await
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Export the trained weights as a binary `.ceml` byte vector (`Uint8Array` in JS).
    pub async fn export_checkpoint(&self) -> Result<Vec<u8>, JsValue> {
        let meta = WasmCheckpointMeta {
            model_config: self.model.config.clone(),
            system_prompt: SYSTEM_PROMPT.to_string(),
            final_loss: self.last_loss,
            steps: self.step,
        };
        let meta_val = serde_json::to_value(&meta).unwrap();
        self.varmap
            .save_bytes_async(&meta_val)
            .await
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }
}

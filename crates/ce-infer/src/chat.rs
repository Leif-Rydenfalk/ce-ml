//! Multi-turn chat formatting, SFT training-mask construction, and interactive `ChatSession`.

use ce_nn::TransformerLM;
use ce_tensor::Result;
use serde::{Deserialize, Serialize};

use crate::generate::{GenerateConfig, Generator};
use crate::tokenizer::{
    BpeTokenizer, Tokenizer, TOK_ASSISTANT, TOK_BOS, TOK_END, TOK_SYSTEM, TOK_USER,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
        }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
        }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
        }
    }
}

/// Shared chat prompt template guaranteeing 100% alignment between SFT training and inference.
pub struct ChatTemplate;

impl ChatTemplate {
    /// Encode a multi-turn conversation into `(token_ids, assistant_predict_mask)` for SFT training.
    /// Only Assistant message tokens and their terminating `<|end|>` have `mask == true`.
    pub fn encode_sft(
        messages: &[ChatMessage],
        tokenizer: &dyn Tokenizer,
    ) -> (Vec<u32>, Vec<bool>) {
        let mut ids = Vec::new();
        let mut mask = Vec::new();

        if let Some(bos) = tokenizer.token_to_id(TOK_BOS) {
            ids.push(bos);
            mask.push(false);
        }

        for msg in messages {
            let role_tag = match msg.role {
                ChatRole::System => TOK_SYSTEM,
                ChatRole::User => TOK_USER,
                ChatRole::Assistant => TOK_ASSISTANT,
            };
            let tag_ids = tokenizer.encode(role_tag);
            let content_ids = tokenizer.encode(&msg.content);
            let end_ids = tokenizer.encode(TOK_END);

            let supervise = msg.role == ChatRole::Assistant;
            ids.extend_from_slice(&tag_ids);
            mask.extend(std::iter::repeat_n(false, tag_ids.len()));

            ids.extend_from_slice(&content_ids);
            mask.extend(std::iter::repeat_n(supervise, content_ids.len()));

            ids.extend_from_slice(&end_ids);
            mask.extend(std::iter::repeat_n(supervise, end_ids.len()));
        }

        (ids, mask)
    }

    /// Render a conversation history plus trailing `<|assistant|>` trigger for generation.
    pub fn format_prompt(messages: &[ChatMessage]) -> String {
        let mut s = String::from(TOK_BOS);
        for msg in messages {
            let role_tag = match msg.role {
                ChatRole::System => TOK_SYSTEM,
                ChatRole::User => TOK_USER,
                ChatRole::Assistant => TOK_ASSISTANT,
            };
            s.push_str(role_tag);
            s.push_str(&msg.content);
            s.push_str(TOK_END);
        }
        s.push_str(TOK_ASSISTANT);
        s
    }
}

/// Stateful multi-turn chat session managing history and streaming generation.
pub struct ChatSession<'a> {
    pub model: &'a TransformerLM,
    pub tokenizer: &'a BpeTokenizer,
    pub history: Vec<ChatMessage>,
    pub gen_config: GenerateConfig,
}

impl<'a> ChatSession<'a> {
    pub fn new(
        model: &'a TransformerLM,
        tokenizer: &'a BpeTokenizer,
        system_prompt: Option<&str>,
        mut gen_config: GenerateConfig,
    ) -> Self {
        let mut history = Vec::new();
        if let Some(sys) = system_prompt {
            history.push(ChatMessage::system(sys));
        }
        let end_id = tokenizer.end_id();
        let eos_id = tokenizer.eos_id();
        if !gen_config.stop_tokens.contains(&end_id) {
            gen_config.stop_tokens.push(end_id);
        }
        if !gen_config.stop_tokens.contains(&eos_id) {
            gen_config.stop_tokens.push(eos_id);
        }
        Self {
            model,
            tokenizer,
            history,
            gen_config,
        }
    }

    pub fn reset(&mut self) {
        let sys = self
            .history
            .first()
            .filter(|m| m.role == ChatRole::System)
            .cloned();
        self.history.clear();
        if let Some(s) = sys {
            self.history.push(s);
        }
    }

    /// Send a user message and stream decoded chunks as tokens arrive.
    pub fn reply_streaming(
        &mut self,
        user_msg: &str,
        mut on_chunk: impl FnMut(&str),
    ) -> Result<String> {
        self.history.push(ChatMessage::user(user_msg));
        let prompt = ChatTemplate::format_prompt(&self.history);
        let prompt_ids = self.tokenizer.encode(&prompt);

        let generator = Generator::new(self.model, self.tokenizer);
        let mut prev_decoded = String::new();
        let mut acc_ids = Vec::new();

        let out_ids = generator.generate_ids(&prompt_ids, &self.gen_config, |tok| {
            acc_ids.push(tok);
            let now = self.tokenizer.decode_clean(&acc_ids);
            if now.len() > prev_decoded.len() && now.is_char_boundary(prev_decoded.len()) {
                on_chunk(&now[prev_decoded.len()..]);
                prev_decoded = now;
            }
        })?;

        let reply = self.tokenizer.decode_clean(&out_ids).trim().to_string();
        self.history.push(ChatMessage::assistant(reply.clone()));
        Ok(reply)
    }

    pub fn reply(&mut self, user_msg: &str) -> Result<String> {
        self.reply_streaming(user_msg, |_| {})
    }

    /// Async streaming reply compatible with Browser WebGPU (`wasm32-unknown-unknown`)!
    pub async fn reply_streaming_async(
        &mut self,
        user_msg: &str,
        mut on_chunk: impl FnMut(&str),
    ) -> Result<String> {
        self.history.push(ChatMessage::user(user_msg));
        let prompt = ChatTemplate::format_prompt(&self.history);
        let prompt_ids = self.tokenizer.encode(&prompt);

        let generator = Generator::new(self.model, self.tokenizer);
        let mut prev_decoded = String::new();
        let mut acc_ids = Vec::new();

        let out_ids = generator
            .generate_ids_async(&prompt_ids, &self.gen_config, |tok| {
                acc_ids.push(tok);
                let now = self.tokenizer.decode_clean(&acc_ids);
                if now.len() > prev_decoded.len() && now.is_char_boundary(prev_decoded.len()) {
                    on_chunk(&now[prev_decoded.len()..]);
                    prev_decoded = now;
                }
            })
            .await?;

        let reply = self.tokenizer.decode_clean(&out_ids).trim().to_string();
        self.history.push(ChatMessage::assistant(reply.clone()));
        Ok(reply)
    }

    pub async fn reply_async(&mut self, user_msg: &str) -> Result<String> {
        self.reply_streaming_async(user_msg, |_| {}).await
    }
}

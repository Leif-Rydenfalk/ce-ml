//! `ce-infer`: Inference engine with byte-level BPE & char tokenizers, composable samplers,
//! KV-cached streaming generation, and multi-turn `ChatSession`.

pub mod chat;
pub mod generate;
pub mod sampler;
pub mod tokenizer;

pub use chat::{ChatMessage, ChatRole, ChatSession, ChatTemplate};
pub use generate::{GenerateConfig, Generator};
pub use sampler::{GreedySampler, NucleusSampler, Sampler, SamplingConfig};
pub use tokenizer::{
    BpeTokenizer, CharTokenizer, Tokenizer, DEFAULT_SPECIAL_TOKENS, TOK_ASSISTANT, TOK_BOS,
    TOK_END, TOK_EOS, TOK_PAD, TOK_SYSTEM, TOK_USER,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bpe_tokenizer_roundtrip_and_special_tokens() {
        let corpus = "hello world! hello rust! rust transformers are fast and composable! <|user|>hi<|end|><|assistant|>hello there!<|end|>";
        let tok = BpeTokenizer::train(corpus, 320, DEFAULT_SPECIAL_TOKENS);
        let sample = "<|bos|><|user|>hello rust!<|end|><|assistant|>fast transformers!<|end|>";
        let ids = tok.encode(sample);
        assert_eq!(ids[0], tok.token_to_id(TOK_BOS).unwrap());
        assert_eq!(ids[1], tok.token_to_id(TOK_USER).unwrap());
        assert_eq!(tok.decode(&ids), sample);
    }
}

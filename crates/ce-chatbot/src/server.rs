//! Zero-dependency built-in HTTP server serving both:
//! - The browser LLM chat interface (`crates/ce-wasm/web/index.html`)
//! - Compiled WebGPU WASM bundle (`crates/ce-wasm/pkg/*`) and trained `.ceml` checkpoints
//! - Live `/api/chat` and `/api/info` JSON endpoints backed by `TransformerLM` + `SmartKvCache` on GPU!

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::time::Instant;

use ce_infer::{
    BpeTokenizer, ChatMessage, ChatRole, ChatTemplate, NucleusSampler, Sampler, SamplingConfig,
    Tokenizer,
};
use ce_nn::{KvCacheKind, TransformerLM, VarMap};
use ce_tensor::{no_grad, Device, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
struct ChatRequest {
    messages: Vec<ApiMessage>,
    #[serde(default = "default_temp")]
    temperature: f32,
    #[serde(default = "default_kv")]
    kv_cache: String,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
}

fn default_temp() -> f32 {
    0.2
}
fn default_kv() -> String {
    "prealloc_flash".to_string()
}
fn default_max_tokens() -> usize {
    72
}

#[derive(Debug, Deserialize)]
struct ApiMessage {
    role: String,
    content: String,
}

#[derive(Debug, Serialize)]
struct ChatResponse {
    reply: String,
    tokens: usize,
    tok_per_sec: f32,
    vram_bytes: usize,
    kv_cache: String,
    device: String,
}

#[derive(Debug, Serialize)]
struct InfoResponse {
    device: String,
    params: usize,
    vocab_size: usize,
    d_model: usize,
    n_layers: usize,
    n_heads: usize,
    n_kv_heads: usize,
    system_prompt: String,
    steps: usize,
    final_loss: f32,
}

pub struct ServerState {
    pub device: Device,
    pub varmap: VarMap,
    pub model: TransformerLM,
    pub tokenizer: BpeTokenizer,
    pub system_prompt: String,
    pub steps: usize,
    pub final_loss: f32,
    pub ckpt_dir: PathBuf,
    pub web_dir: PathBuf,
    pub pkg_dir: PathBuf,
}

pub fn run_server(addr: &str, state: ServerState) -> Result<()> {
    let listener = TcpListener::bind(addr)?;
    println!("============================================================");
    println!("  BitBot Browser LLM Interface Ready!");
    println!("  Open in browser: http://{addr}");
    println!("  Device         : {}", state.device.name());
    println!("  Params         : {}", state.varmap.num_params());
    println!("============================================================");

    for stream in listener.incoming().flatten() {
        let _ = handle_conn(stream, &state);
    }
    Ok(())
}

fn handle_conn(mut stream: TcpStream, state: &ServerState) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(());
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or("/");

    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body = vec![0u8; content_len.min(1024 * 1024)];
    if content_len > 0 {
        reader.read_exact(&mut body)?;
    }

    if method == "OPTIONS" {
        return send_response(&mut stream, "204 No Content", "text/plain", b"");
    }

    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => {
            let idx = state.web_dir.join("index.html");
            serve_file(&mut stream, &idx, "text/html; charset=utf-8")
        }
        ("GET", "/api/info") => {
            let info = InfoResponse {
                device: state.device.name(),
                params: state.varmap.num_params(),
                vocab_size: state.model.config.vocab_size,
                d_model: state.model.config.d_model,
                n_layers: state.model.config.n_layers,
                n_heads: state.model.config.n_heads,
                n_kv_heads: state.model.config.n_kv_heads,
                system_prompt: state.system_prompt.clone(),
                steps: state.steps,
                final_loss: state.final_loss,
            };
            let json = serde_json::to_vec(&info).unwrap();
            send_response(&mut stream, "200 OK", "application/json", &json)
        }
        ("POST", "/api/chat") => handle_chat(&mut stream, &body, state),
        ("GET", p) if p.starts_with("/pkg/") => {
            let rel = p.trim_start_matches("/pkg/");
            if rel.contains("..") {
                return send_response(&mut stream, "403 Forbidden", "text/plain", b"forbidden");
            }
            let file = state.pkg_dir.join(rel);
            serve_file(&mut stream, &file, guess_mime(rel))
        }
        ("GET", p) if p.starts_with("/checkpoints/") => {
            let rel = p.trim_start_matches("/checkpoints/");
            if rel.contains("..") {
                return send_response(&mut stream, "403 Forbidden", "text/plain", b"forbidden");
            }
            let file = state.ckpt_dir.join(rel);
            serve_file(&mut stream, &file, guess_mime(rel))
        }
        _ => send_response(&mut stream, "404 Not Found", "text/plain", b"not found"),
    }
}

fn handle_chat(stream: &mut TcpStream, body: &[u8], state: &ServerState) -> std::io::Result<()> {
    let req: ChatRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            let msg = format!("{{\"error\":\"invalid json: {e}\"}}");
            return send_response(stream, "400 Bad Request", "application/json", msg.as_bytes());
        }
    };

    let mut msgs = vec![ChatMessage::system(&state.system_prompt)];
    for m in &req.messages {
        let role = match m.role.as_str() {
            "user" => ChatRole::User,
            "assistant" => ChatRole::Assistant,
            _ => continue,
        };
        msgs.push(ChatMessage {
            role,
            content: m.content.clone(),
        });
    }

    let prompt = ChatTemplate::format_prompt(&msgs);
    let mut prompt_ids = state.tokenizer.encode(&prompt);
    let max_ctx = state.model.config.max_seq_len;
    if prompt_ids.len() >= max_ctx {
        prompt_ids = prompt_ids[prompt_ids.len() - (max_ctx - 1)..].to_vec();
    }

    let cap = max_ctx;
    let kind = match req.kv_cache.as_str() {
        "concat" => KvCacheKind::Concat,
        "int8" => KvCacheKind::QuantizedInt8 { capacity: cap },
        "paged" => KvCacheKind::Paged {
            block_size: 16,
            max_blocks: cap.div_ceil(16) + 1,
        },
        "sliding_sink" => KvCacheKind::SlidingSink {
            sink_len: 4,
            window_size: cap.saturating_sub(4).max(16),
        },
        "h2o_int8" => KvCacheKind::H2oInt8 {
            sink_len: 4,
            heavy_len: (cap / 2).max(16),
            recent_len: (cap / 2).saturating_sub(4).max(16),
        },
        _ => KvCacheKind::PreallocFlash { capacity: cap },
    };

    let stop_end = state.tokenizer.end_id();
    let stop_eos = state.tokenizer.eos_id();
    let vocab = state.model.config.vocab_size;
    let max_new = req.max_tokens.clamp(1, 128);

    let sampling = if req.temperature <= 1e-4 {
        SamplingConfig::greedy()
    } else {
        SamplingConfig {
            temperature: req.temperature,
            top_k: 24,
            top_p: 0.9,
            repetition_penalty: 1.1,
            seed: (Instant::now().elapsed().as_nanos() as u64) ^ 0x517cc1b727220a95,
        }
    };

    let t0 = Instant::now();
    let gen_res = no_grad(|| -> Result<(Vec<u32>, usize)> {
        let mut cache = state.model.new_smart_cache(kind, 1, &state.device);
        let logits = state.model.forward_with_smart_cache(
            &prompt_ids,
            1,
            prompt_ids.len(),
            &mut cache,
        )?;
        let last = logits.slice(1, prompt_ids.len() - 1, 1)?.to_vec()?;
        let mut sampler = NucleusSampler::new(sampling);
        let mut history = prompt_ids.clone();
        let mut next_tok = sampler.sample(&last[..vocab], &history);
        let mut generated = Vec::new();

        for _ in 0..max_new {
            if next_tok == stop_end || next_tok == stop_eos {
                break;
            }
            generated.push(next_tok);
            history.push(next_tok);
            if cache.seq_len() + 1 >= cap {
                break;
            }
            let step = state
                .model
                .forward_with_smart_cache(&[next_tok], 1, 1, &mut cache)?
                .to_vec()?;
            next_tok = sampler.sample(&step[..vocab], &history);
        }
        Ok((generated, cache.active_vram_bytes()))
    });

    match gen_res {
        Ok((ids, vram_bytes)) => {
            let dt = t0.elapsed().as_secs_f32().max(1e-5);
            let n_toks = ids.len().max(1);
            let reply = state.tokenizer.decode_clean(&ids).trim().to_string();
            let resp = ChatResponse {
                reply,
                tokens: ids.len(),
                tok_per_sec: n_toks as f32 / dt,
                vram_bytes,
                kv_cache: kind.label(),
                device: state.device.name(),
            };
            let json = serde_json::to_vec(&resp).unwrap();
            send_response(stream, "200 OK", "application/json", &json)
        }
        Err(e) => {
            let msg = format!("{{\"error\":\"inference error: {e}\"}}");
            send_response(
                stream,
                "500 Internal Server Error",
                "application/json",
                msg.as_bytes(),
            )
        }
    }
}

fn serve_file(stream: &mut TcpStream, path: &Path, mime: &str) -> std::io::Result<()> {
    match std::fs::read(path) {
        Ok(bytes) => send_response(stream, "200 OK", mime, &bytes),
        Err(_) => send_response(stream, "404 Not Found", "text/plain", b"file not found"),
    }
}

fn guess_mime(path: &str) -> &'static str {
    if path.ends_with(".wasm") {
        "application/wasm"
    } else if path.ends_with(".js") {
        "application/javascript; charset=utf-8"
    } else if path.ends_with(".json") {
        "application/json"
    } else if path.ends_with(".html") {
        "text/html; charset=utf-8"
    } else if path.ends_with(".css") {
        "text/css; charset=utf-8"
    } else {
        "application/octet-stream"
    }
}

fn send_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

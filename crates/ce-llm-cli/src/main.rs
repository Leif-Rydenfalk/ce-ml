//! `ce-llm` — Ultra-lightweight Rust CLI for talking to our own `ce-ml` LLMs running on `debian` GPU.
//! Zero GPU or heavy async dependencies: pure `std::net::TcpStream` HTTP/1.1 client.

use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use serde::{Deserialize, Serialize};

const DEFAULT_HOST: &str = "100.98.158.89:8787"; // debian GTX 1060 over Tailscale

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Message {
    role: String,
    content: String,
}

#[derive(Debug, Serialize)]
struct ChatReq<'a> {
    messages: &'a [Message],
    temperature: f32,
    kv_cache: &'a str,
    max_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct ChatResp {
    reply: String,
    tokens: usize,
    tok_per_sec: f32,
    vram_bytes: usize,
    kv_cache: String,
    device: String,
}

#[derive(Debug, Deserialize)]
struct InfoResp {
    device: String,
    params: usize,
    vocab_size: usize,
    d_model: usize,
    n_layers: usize,
    n_heads: usize,
    n_kv_heads: usize,
    steps: usize,
    final_loss: f32,
}

fn http_request(host: &str, method: &str, path: &str, body: Option<&[u8]>) -> io::Result<String> {
    let addr = host
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/');
    let mut stream = TcpStream::connect(addr)?;
    stream.set_read_timeout(Some(Duration::from_secs(60)))?;
    stream.set_write_timeout(Some(Duration::from_secs(15)))?;

    let payload = body.unwrap_or(&[]);
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n")
    };
    stream.write_all(req.as_bytes())?;
    if !payload.is_empty() {
        stream.write_all(payload)?;
    }
    stream.flush()?;

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    let text = String::from_utf8_lossy(&raw).into_owned();
    if let Some((_, body_str)) = text.split_once("\r\n\r\n") {
        Ok(body_str.to_string())
    } else {
        Ok(text)
    }
}

fn parse_flag(args: &[String], name: &str) -> Option<String> {
    for i in 0..args.len() {
        if args[i] == name {
            return args.get(i + 1).cloned();
        }
    }
    None
}

fn print_status(host: &str) -> bool {
    match http_request(host, "GET", "/api/info", None) {
        Ok(body) => match serde_json::from_str::<InfoResp>(&body) {
            Ok(info) => {
                println!("ce-llm connected -> http://{host}");
                println!("  Remote GPU : {}", info.device);
                println!(
                    "  Model      : TransformerLM ({:.2}M params | d={} L={} GQA {}:{} | vocab={})",
                    info.params as f64 / 1e6,
                    info.d_model,
                    info.n_layers,
                    info.n_heads,
                    info.n_kv_heads,
                    info.vocab_size
                );
                println!(
                    "  Training   : {} steps | final_loss={:.4}",
                    info.steps, info.final_loss
                );
                true
            }
            Err(e) => {
                eprintln!("Invalid server response from {host}: {e}");
                false
            }
        },
        Err(e) => {
            eprintln!("Cannot reach BitBot server at http://{host}: {e}");
            eprintln!("Tip: set CE_LLM_HOST=<ip:port> or pass --host <ip:port>");
            false
        }
    }
}

fn send_chat(
    host: &str,
    history: &[Message],
    temp: f32,
    kv_cache: &str,
    max_tokens: usize,
) -> Result<ChatResp, String> {
    let req = ChatReq {
        messages: history,
        temperature: temp,
        kv_cache,
        max_tokens,
    };
    let json = serde_json::to_vec(&req).map_err(|e| e.to_string())?;
    let body = http_request(host, "POST", "/api/chat", Some(&json)).map_err(|e| e.to_string())?;
    serde_json::from_str::<ChatResp>(&body)
        .map_err(|e| format!("parse error ({e}): {body}"))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let host = parse_flag(&args, "--host")
        .or_else(|| std::env::var("CE_LLM_HOST").ok())
        .unwrap_or_else(|| DEFAULT_HOST.to_string());
    let mut kv_cache = parse_flag(&args, "--kv").unwrap_or_else(|| "prealloc_flash".to_string());
    let mut temp: f32 = parse_flag(&args, "--temp")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.1);

    let cmd = args
        .get(1)
        .filter(|s| !s.starts_with("--"))
        .map(|s| s.as_str())
        .unwrap_or("chat");

    match cmd {
        "status" => {
            if !print_status(&host) {
                std::process::exit(1);
            }
        }
        "ask" => {
            // Collect non-flag positional words after "ask"
            let mut prompt_parts = Vec::new();
            let mut i = 2;
            while i < args.len() {
                if matches!(args[i].as_str(), "--host" | "--kv" | "--temp") {
                    i += 2;
                    continue;
                }
                prompt_parts.push(args[i].as_str());
                i += 1;
            }
            let prompt = prompt_parts.join(" ");
            if prompt.is_empty() {
                eprintln!("Usage: ce-llm ask \"your prompt here\" [--kv prealloc_flash|int8|paged|sliding_sink] [--temp 0.0]");
                std::process::exit(1);
            }
            let hist = vec![Message {
                role: "user".into(),
                content: prompt,
            }];
            match send_chat(&host, &hist, temp, &kv_cache, 72) {
                Ok(r) => {
                    println!("{}", r.reply);
                    eprintln!(
                        "  [{} | {} tok @ {:.1} tok/s | KV {:.1} KB | {}]",
                        r.kv_cache,
                        r.tokens,
                        r.tok_per_sec,
                        r.vram_bytes as f64 / 1024.0,
                        r.device
                    );
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                }
            }
        }
        "chat" => {
            if !print_status(&host) {
                std::process::exit(1);
            }
            println!(
                "Commands: /reset, /kv <h2o_int8|prealloc_flash|int8|paged|sliding_sink|concat>, /temp <f32>, /quit\n"
            );
            let mut history: Vec<Message> = Vec::new();
            let stdin = io::stdin();
            let mut line = String::new();
            loop {
                print!(">>> ");
                io::stdout().flush().ok();
                line.clear();
                if stdin.read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                let input = line.trim();
                if input.is_empty() {
                    continue;
                }
                if input == "/quit" || input == "/exit" || input == "quit" {
                    break;
                }
                if input == "/reset" || input == "/clear" || input == "clear" {
                    history.clear();
                    println!("[history cleared]");
                    continue;
                }
                if let Some(new_kv) = input.strip_prefix("/kv ") {
                    kv_cache = new_kv.trim().to_string();
                    println!("[kv_cache -> {kv_cache}]");
                    continue;
                }
                if let Some(t_str) = input.strip_prefix("/temp ") {
                    if let Ok(t) = t_str.trim().parse::<f32>() {
                        temp = t;
                        println!("[temperature -> {temp}]");
                    }
                    continue;
                }

                history.push(Message {
                    role: "user".into(),
                    content: input.to_string(),
                });
                match send_chat(&host, &history, temp, &kv_cache, 72) {
                    Ok(r) => {
                        println!("{}", r.reply);
                        println!(
                            "  [{} | {} tok @ {:.1} tok/s | KV {:.1} KB | {}]\n",
                            r.kv_cache,
                            r.tokens,
                            r.tok_per_sec,
                            r.vram_bytes as f64 / 1024.0,
                            r.device
                        );
                        history.push(Message {
                            role: "assistant".into(),
                            content: r.reply,
                        });
                    }
                    Err(e) => {
                        eprintln!("Error: {e}");
                        history.pop();
                    }
                }
            }
        }
        _ => {
            eprintln!("ce-llm — Talk to your own ce-ml LLMs running on debian GPU");
            eprintln!("Usage:");
            eprintln!("  ce-llm [chat] [--host IP:PORT] [--kv prealloc_flash|int8|paged|sliding_sink] [--temp 0.1]");
            eprintln!("  ce-llm ask \"<prompt>\" [--host IP:PORT] [--kv ...] [--temp ...]");
            eprintln!("  ce-llm status [--host IP:PORT]");
        }
    }
}

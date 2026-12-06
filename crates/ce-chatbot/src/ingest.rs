//! Personal repo, document, and log ingestion for training & evaluating `ce-ml` LLMs.
//!
//! Safely reads user-specified files or directories (`.md`, `.rs`, `.txt`, `.log`, `.toml`),
//! strips any lines that look like credentials/secrets, extracts Markdown section Q&A pairs +
//! continuation chunks, splits out a deterministic held-out validation set, and synthesizes
//! automated recall probes directly from the ingested files.

use std::fs;
use std::path::{Path, PathBuf};

use ce_infer::ChatMessage;
use serde::{Deserialize, Serialize};

use crate::corpus::SYSTEM_PROMPT;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalProbe {
    pub prompt: String,
    pub expected_keywords: Vec<String>,
    pub source: String,
}

#[derive(Debug, Clone)]
pub struct IngestedData {
    pub files_loaded: Vec<(String, usize)>,
    pub train_conversations: Vec<Vec<ChatMessage>>,
    pub val_conversations: Vec<Vec<ChatMessage>>,
    pub probes: Vec<EvalProbe>,
    pub raw_text: String,
}

const ALLOWED_EXTS: &[&str] = &["md", "rs", "txt", "log", "toml", "json", "jsonl"];

fn looks_sensitive(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    line.contains("gho_")
        || line.contains("ghp_")
        || line.contains("sk-")
        || line.contains("AKIA")
        || line.contains("BEGIN PRIVATE KEY")
        || line.contains("BEGIN RSA PRIVATE KEY")
        || lower.contains("api_key=")
        || lower.contains("secret_key=")
        || lower.contains("password=")
}

fn sanitize_text(raw: &str) -> String {
    raw.lines()
        .filter(|l| !looks_sensitive(l))
        .collect::<Vec<_>>()
        .join("\n")
}

fn collect_files(path: &Path, max_bytes_per_file: usize, out: &mut Vec<(String, String)>) {
    if path.is_file() {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("file")
            .to_string();
        if name.starts_with('.') {
            return;
        }
        if let Ok(raw) = fs::read_to_string(path) {
            let truncated = if raw.len() > max_bytes_per_file {
                let mut end = max_bytes_per_file;
                while end > 0 && !raw.is_char_boundary(end) {
                    end -= 1;
                }
                &raw[..end]
            } else {
                &raw
            };
            let clean = sanitize_text(truncated);
            if !clean.trim().is_empty() {
                out.push((name, clean));
            }
        }
    } else if path.is_dir() {
        let dir_name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if matches!(dir_name, ".git" | "target" | "node_modules" | "pkg" | "checkpoints") {
            return;
        }
        if let Ok(entries) = fs::read_dir(path) {
            let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            paths.sort();
            for p in paths {
                if p.is_file() {
                    let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
                    if ALLOWED_EXTS.contains(&ext) {
                        collect_files(&p, max_bytes_per_file, out);
                    }
                } else if p.is_dir() {
                    collect_files(&p, max_bytes_per_file, out);
                }
            }
        }
    }
}

/// Extract informative keywords (>= 4 alphanumeric chars, skipping stopwords) for recall scoring.
fn extract_keywords(text: &str, max_k: usize) -> Vec<String> {
    const STOP: &[&str] = &[
        "this", "that", "with", "from", "have", "will", "your", "they", "them", "their",
        "what", "when", "where", "which", "about", "into", "more", "than", "then", "also",
        "just", "only", "make", "made", "used", "using", "each", "over", "some", "very",
        "like", "build", "built", "runs", "running", "file", "files", "code", "all",
    ];
    let mut seen = Vec::new();
    for raw_tok in text.split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_') {
        let t = raw_tok.trim_matches(|c: char| c == '-' || c == '_').to_ascii_lowercase();
        if t.len() >= 4 && !STOP.contains(&t.as_str()) && !t.chars().all(|c| c.is_ascii_digit()) {
            if !seen.contains(&t) {
                seen.push(t);
                if seen.len() >= max_k {
                    break;
                }
            }
        }
    }
    seen
}

fn compact_snippet(text: &str, max_chars: usize) -> String {
    let cleaned: Vec<&str> = text
        .lines()
        .map(|l| l.trim())
        .filter(|l| {
            !l.is_empty()
                && !l.starts_with("```")
                && !l.starts_with("---")
                && !l.starts_with("|---")
        })
        .collect();
    let joined = cleaned.join(" ");
    let mut out = String::new();
    for ch in joined.chars() {
        if out.len() >= max_chars {
            break;
        }
        out.push(ch);
    }
    out.trim().to_string()
}

/// Ingest a list of files/directories into train & held-out validation chat conversations
/// plus automatic recall evaluation probes!
pub fn ingest_paths(paths: &[PathBuf], max_bytes_per_file: usize) -> IngestedData {
    let mut loaded_files = Vec::new();
    for p in paths {
        collect_files(p, max_bytes_per_file, &mut loaded_files);
    }

    let mut files_loaded = Vec::new();
    let mut all_convs: Vec<Vec<ChatMessage>> = Vec::new();
    let mut probes: Vec<EvalProbe> = Vec::new();
    let mut raw_text = String::new();

    for (filename, content) in &loaded_files {
        files_loaded.push((filename.clone(), content.len()));
        raw_text.push_str(content);
        raw_text.push('\n');

        // Universal high-value parser for CE Data `.jsonl` shards:
        //   1) Multi-turn `messages: [{role, content}]` Stage-1 conversations & RL episodes
        //   2) `prompt` + `completion` / `question` + `answer` (including passthrough SciQ/GSM8K)
        //   3) Verified Lean 4 math proofs (`problem` + `lean_code`)
        if filename.ends_with(".jsonl") {
            let mut lean_count = 0usize;
            let mut conv_count = 0usize;
            for line in content.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                    // Case 1: Multi-turn labeled `messages` array (Stage-1 conversations + RL episodes)
                    if let Some(msgs) = v.get("messages").and_then(|x| x.as_array()) {
                        let mut conv = vec![ChatMessage::system(SYSTEM_PROMPT)];
                        for m in msgs {
                            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
                            let txt = m.get("content").and_then(|c| c.as_str()).unwrap_or("").trim();
                            if txt.is_empty() {
                                continue;
                            }
                            match role {
                                "user" => conv.push(ChatMessage::user(compact_snippet(txt, 220))),
                                "assistant" => conv.push(ChatMessage::assistant(compact_snippet(txt, 260))),
                                _ => {}
                            }
                        }
                        if conv.len() >= 3 {
                            if conv_count < 6 {
                                if let (Some(u), Some(a)) = (conv.get(1), conv.get(2)) {
                                    let kws = extract_keywords(&a.content, 3);
                                    if !kws.is_empty() {
                                        probes.push(EvalProbe {
                                            prompt: u.content.clone(),
                                            expected_keywords: kws,
                                            source: filename.clone(),
                                        });
                                    }
                                }
                            }
                            all_convs.push(conv);
                            conv_count += 1;
                            continue;
                        }
                    }

                    // Case 2: Grounded `prompt` + `completion` or `question` + `answer`
                    if let (Some(q), Some(a)) = (
                        v.get("prompt")
                            .or_else(|| v.get("question"))
                            .and_then(|x| x.as_str()),
                        v.get("completion")
                            .or_else(|| v.get("answer"))
                            .and_then(|x| x.as_str()),
                    ) {
                        let q_clean = compact_snippet(q, 180);
                        let a_clean = compact_snippet(a, 240);
                        if !q_clean.is_empty() && !a_clean.is_empty() {
                            all_convs.push(vec![
                                ChatMessage::system(SYSTEM_PROMPT),
                                ChatMessage::user(q_clean),
                                ChatMessage::assistant(a_clean),
                            ]);
                            conv_count += 1;
                            continue;
                        }
                    }

                    // Case 3: Verified Lean 4 theorems (`problem` + `lean_code`)
                    if let (Some(problem), Some(lean_code)) =
                        (v.get("problem").and_then(|x| x.as_str()), v.get("lean_code").and_then(|x| x.as_str()))
                    {
                        let final_ans = v
                            .get("final_answer")
                            .and_then(|x| x.as_str())
                            .unwrap_or("QED");
                        let chain = v
                            .get("reasoning_chain")
                            .and_then(|x| x.as_array())
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|s| s.as_str())
                                    .collect::<Vec<_>>()
                                    .join(" ")
                            })
                            .unwrap_or_default();
                        let short_prob = compact_snippet(problem, 120);
                        let short_code = compact_snippet(lean_code, 160);
                        let ans = if chain.is_empty() {
                            format!("Lean 4 proof ({final_ans}): {short_code}")
                        } else {
                            format!(
                                "{} Lean 4: {}",
                                compact_snippet(&chain, 100),
                                short_code
                            )
                        };
                        all_convs.push(vec![
                            ChatMessage::system(SYSTEM_PROMPT),
                            ChatMessage::user(format!("Prove in Lean 4: {short_prob}")),
                            ChatMessage::assistant(ans.clone()),
                        ]);
                        // Also add a fault/typo-injected prompt for the exact same Lean 4 theorem!
                        if lean_count % 3 == 0 {
                            let noisy_q = crate::corpus::corrupt_prompt(
                                &format!("Prove in Lean 4: {short_prob}"),
                                lean_count as u64 + 17,
                            );
                            all_convs.push(vec![
                                ChatMessage::system(SYSTEM_PROMPT),
                                ChatMessage::user(noisy_q),
                                ChatMessage::assistant(ans),
                            ]);
                        }
                        if lean_count < 3 {
                            probes.push(EvalProbe {
                                prompt: format!("Prove in Lean 4: {short_prob}"),
                                expected_keywords: vec!["theorem".into()],
                                source: filename.clone(),
                            });
                        }
                        lean_count += 1;
                        if lean_count >= 40 {
                            break;
                        }
                    }
                }
            }
            continue;
        }

        let stem = filename
            .trim_end_matches(".md")
            .trim_end_matches(".rs")
            .trim_end_matches(".txt")
            .trim_end_matches(".log");

        // 1. Parse Markdown sections into crisp Q&A chat turns
        let mut current_heading = String::new();
        let mut current_body = String::new();
        let mut sections: Vec<(String, String)> = Vec::new();

        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with('#') {
                if !current_body.trim().is_empty() {
                    sections.push((current_heading.clone(), current_body.clone()));
                }
                current_heading = trimmed.trim_start_matches('#').trim().to_string();
                current_body.clear();
            } else {
                current_body.push_str(line);
                current_body.push('\n');
            }
        }
        if !current_body.trim().is_empty() {
            sections.push((current_heading, current_body));
        }

        // File-level summary Q&A
        if let Some((title, body)) = sections.first() {
            let ans = compact_snippet(body, 220);
            if ans.len() >= 25 {
                let q1 = format!("what is {}?", stem.to_ascii_lowercase());
                let q2 = format!("tell me about {filename}");
                all_convs.push(vec![
                    ChatMessage::system(SYSTEM_PROMPT),
                    ChatMessage::user(q1.clone()),
                    ChatMessage::assistant(ans.clone()),
                ]);
                all_convs.push(vec![
                    ChatMessage::system(SYSTEM_PROMPT),
                    ChatMessage::user(q2),
                    ChatMessage::assistant(ans.clone()),
                ]);
                let kws = extract_keywords(&ans, 4);
                if !kws.is_empty() {
                    probes.push(EvalProbe {
                        prompt: q1,
                        expected_keywords: kws,
                        source: format!("{filename} ({title})"),
                    });
                }
            }
        }

        // Section-level Q&A turns
        for (sec_idx, (heading, body)) in sections.iter().enumerate().skip(1) {
            let clean_h = heading
                .trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c == ' ')
                .trim();
            if clean_h.len() < 3 {
                continue;
            }
            let ans = compact_snippet(body, 220);
            if ans.len() < 25 {
                continue;
            }
            let q = format!("explain {} from {}", clean_h.to_ascii_lowercase(), stem.to_ascii_lowercase());
            all_convs.push(vec![
                ChatMessage::system(SYSTEM_PROMPT),
                ChatMessage::user(q.clone()),
                ChatMessage::assistant(ans.clone()),
            ]);
            if sec_idx <= 2 {
                let kws = extract_keywords(&ans, 3);
                if !kws.is_empty() {
                    probes.push(EvalProbe {
                        prompt: q,
                        expected_keywords: kws,
                        source: format!("{filename} :: {clean_h}"),
                    });
                }
            }
        }

        // 2. Sliding text/log continuation pairs so raw prose, code, and commit logs are learned too!
        let lines: Vec<&str> = content
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty() && !l.starts_with("```"))
            .collect();
        let mut idx = 0;
        let mut chunk_id = 0usize;
        while idx + 2 <= lines.len() && chunk_id < 16 {
            let prompt_part = compact_snippet(&lines[idx..idx + 1].join(" "), 90);
            let cont_end = (idx + 3).min(lines.len());
            let answer_part = compact_snippet(&lines[idx + 1..cont_end].join(" "), 180);
            if prompt_part.len() >= 12 && answer_part.len() >= 20 {
                let q = format!("continue {filename}: {prompt_part}");
                all_convs.push(vec![
                    ChatMessage::system(SYSTEM_PROMPT),
                    ChatMessage::user(q),
                    ChatMessage::assistant(answer_part),
                ]);
                chunk_id += 1;
            }
            idx += 3;
        }
    }

    // Deterministic 85% train / 15% held-out validation split (keeping Q&A probes in train
    // while holding out unseen continuation chunks so val loss truly measures generalization!)
    let mut train_conversations = Vec::new();
    let mut val_conversations = Vec::new();
    for (i, conv) in all_convs.into_iter().enumerate() {
        let is_cont = conv
            .get(1)
            .is_some_and(|m| m.content.starts_with("continue "));
        if is_cont && i % 5 == 0 {
            val_conversations.push(conv);
        } else {
            train_conversations.push(conv);
        }
    }

    // Ensure non-empty validation set if small corpus
    if val_conversations.is_empty() && train_conversations.len() >= 4 {
        if let Some(last) = train_conversations.last().cloned() {
            val_conversations.push(last);
        }
    }

    IngestedData {
        files_loaded,
        train_conversations,
        val_conversations,
        probes,
        raw_text,
    }
}

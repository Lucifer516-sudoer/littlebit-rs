//! `littlebit chat` — interactive multi-turn REPL.
//!
//! Chat-template awareness: the model's `arch` decides the turn framing —
//! Llama-3 uses `<|start_header_id|>role<|end_header_id|> … <|eot_id|>`,
//! Qwen3 uses `<|im_start|>role\n … <|im_end|>`. Llama-2 (and unknown
//! architectures) fall back to a plain BOS + text layout with EOS stops.
//!
//! The KV cache stays **warm across turns**: turn framing tokens plus the
//! new user message are appended at the current position (only the newly
//! appended tokens are prefilled); the assistant reply is decoded
//! token-by-token and also cached, so the next user turn continues the same
//! sequence exactly as HF chat does. `/reset` clears the cache and restarts
//! the conversation; `/exit` (or Ctrl-D) quits.

use crate::args::Args;
use crate::common::{load_model, model_opts, resolve_tokenizer, CHAT_BOOLS, CHAT_KEYS};
use crate::tokenizer::Tokenizer;
use littlebit_models::sampler::Sampler;
use std::io::{BufRead, Write};
use std::time::Instant;

/// Per-architecture chat framing.
///
/// * `llama3`: `<|start_header_id|>system … <|eot_id|><|start_header_id|>user … <|eot_id|><|start_header_id|>assistant`
/// * `qwen3`: `<|im_start|>role\n … <|im_end|>\n`
/// * `llama2` (and anything else): plain text turns separated by EOS.
enum ChatTemplate {
    Llama3 { header: String, eot: u32 },
    Qwen3 { im_start: u32, im_end: u32 },
    Plain { eos: u32 },
}

impl ChatTemplate {
    /// Resolve the template from arch + tokenizer ids. `None` ids mean the
    /// tokenizer does not carry that special token — the archetype that needs
    /// it falls back to `Plain`.
    fn resolve(arch: &str, tok: &Tokenizer) -> ChatTemplate {
        match arch {
            "llama3" | "llama2" if arch == "llama3" => {
                match tok.id_of("<|eot_id|>") {
                    Some(eot) => ChatTemplate::Llama3 {
                        header: "<|start_header_id|>".into(),
                        eot,
                    },
                    None => ChatTemplate::Plain {
                        eos: tok.eos().unwrap_or(0),
                    },
                }
            }
            "qwen3" => match (tok.id_of("<|im_start|>"), tok.id_of("<|im_end|>")) {
                (Some(im_start), Some(im_end)) => ChatTemplate::Qwen3 { im_start, im_end },
                _ => ChatTemplate::Plain {
                    eos: tok.eos().unwrap_or(0),
                },
            },
            _ => ChatTemplate::Plain {
                eos: tok.eos().unwrap_or(0),
            },
        }
    }

    /// Ids that terminate an assistant turn in this template.
    fn turn_end_ids(&self, tok: &Tokenizer) -> Vec<u32> {
        match self {
            ChatTemplate::Llama3 { eot, .. } => {
                // Llama-3 generation stops on eot (and eos, if distinct).
                let mut ids = vec![*eot];
                if let Some(eos) = tok.eos() {
                    if !ids.contains(&eos) {
                        ids.push(eos);
                    }
                }
                ids
            }
            ChatTemplate::Qwen3 { im_end, .. } => {
                let mut ids = vec![*im_end];
                if let Some(eos) = tok.eos() {
                    if !ids.contains(&eos) {
                        ids.push(eos);
                    }
                }
                ids
            }
            ChatTemplate::Plain { eos } => vec![*eos],
        }
    }

    /// Encode the opening block (system prompt) — returns its token ids.
    fn opening_ids(&self, tok: &Tokenizer, system: &str) -> Vec<u32> {
        match self {
            ChatTemplate::Llama3 { header, eot } => {
                let mut s = String::new();
                if !system.is_empty() {
                    s.push_str(&format!(
                        "{header}system<|end_header_id|>\n\n{system}<{eot_id}>",
                        eot_id = "<|eot_id|>",
                    ));
                    // note: eot token text is the special itself; encode via
                    // template below
                    s.clear();
                }
                let _ = &mut s;
                let mut ids = Vec::new();
                if !system.is_empty() {
                    ids.extend(system_block_llama3(tok, header, system));
                    ids.push(*eot);
                }
                ids
            }
            ChatTemplate::Qwen3 { im_start, im_end } => {
                let mut ids = Vec::new();
                if !system.is_empty() {
                    ids.push(*im_start);
                    ids.extend(
                        tok.encode(&format!("system\n{system}"))
                            .unwrap_or_default(),
                    );
                    ids.push(*im_end);
                    ids.extend(tok.encode("\n").unwrap_or_default());
                }
                ids
            }
            ChatTemplate::Plain { .. } => {
                let _ = system;
                Vec::new()
            }
        }
    }

    /// Encode a user turn (the tokens appended before the assistant header).
    fn user_turn_ids(&self, tok: &Tokenizer, text: &str) -> Vec<u32> {
        match self {
            ChatTemplate::Llama3 { header, eot } => {
                let mut ids: Vec<u32> = Vec::new();
                ids.extend(tok.encode(&format!("{header}user<|end_header_id|>\n\n")).unwrap_or_default());
                ids.extend(tok.encode(text).unwrap_or_default());
                ids.push(*eot);
                ids.extend(
                    tok.encode(&format!("{header}assistant<|end_header_id|>\n\n"))
                        .unwrap_or_default(),
                );
                ids
            }
            ChatTemplate::Qwen3 { im_start, im_end } => {
                let mut ids: Vec<u32> = Vec::new();
                ids.push(*im_start);
                ids.extend(tok.encode(&format!("user\n{text}")).unwrap_or_default());
                ids.push(*im_end);
                ids.extend(tok.encode("\n").unwrap_or_default());
                ids.push(*im_start);
                ids.extend(tok.encode("assistant\n").unwrap_or_default());
                ids
            }
            ChatTemplate::Plain { eos } => {
                let mut ids: Vec<u32> = Vec::new();
                ids.extend(tok.encode(&format!("{text}\n")).unwrap_or_default());
                ids.push(*eos);
                ids
            }
        }
    }
}

/// `…<|start_header_id|>system<|end_header_id|>\n\n{system}` — the header
/// framing text up to (not including) the EOT.
fn system_block_llama3(tok: &Tokenizer, header: &str, system: &str) -> Vec<u32> {
    tok.encode(&format!("{header}system<|end_header_id|>\n\n{system}"))
        .unwrap_or_default()
}

pub fn run(args: &Args) -> Result<i32, String> {
    let model_path = args.req("m").or_else(|_| args.req("model"))?;
    let opts = model_opts(args)?;
    let mut model = load_model(&model_path, &opts)?;
    let max_tokens = args.usize_or(&["max-tokens"], 512)?;
    let temp = args.f32_or(&["temp"], 0.7)?;
    let top_k = args.usize_or(&["top-k"], 40)?;
    let top_p = args.f32_or(&["top-p"], 0.95)?;
    let seed = args.u64_or(&["seed"], 42)?;
    let system = args.get_any(&["system"]).unwrap_or("").to_string();
    let max_seq = model.cache().max_seq();

    // A tokenizer is mandatory for chat (text in / text out).
    let (tokenizer, tok_source) = resolve_tokenizer(args, &model_path)?;
    let Some(tokenizer) = tokenizer else {
        return Err(format!(
            "chat needs a --tokenizer or an embedded tokenizer in {model_path}"
        ));
    };
    let template = ChatTemplate::resolve(&model.meta().arch.clone(), &tokenizer);
    let stop_ids = template.turn_end_ids(&tokenizer);
    let turn_budget = max_tokens.min(max_seq.saturating_sub(1));

    let mut sampler = Sampler::with_seed(seed)
        .temperature(temp)
        .top_k(top_k)
        .top_p(top_p);

    eprintln!(
        "littlebit chat — {model_path} ({} threads, {:?} cache, tokenizer: {tok_source})",
        opts.threads.max(1),
        model.cache().dtype(),
    );
    eprintln!("commands: /reset (fresh conversation) | /exit (quit)");

    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();

    // ---- conversation state ------------------------------------------------
    // `pos` = tokens already in the KV cache; `opening` holds the system
    // block to re-seed after /reset.
    let opening = template.opening_ids(&tokenizer, &system);
    let mut pos = prefill_opening(&mut model, &tokenizer, &opening);
    let mut turns = 0usize;
    let mut generated_total = 0usize;
    let mut prefill_total = 0.0f64; // seconds (excluding the opening block)
    let mut decode_total = 0.0f64;

    loop {
        eprint!("\nuser> ");
        eprint_flush()?;
        let Some(line) = lines.next() else {
            eprintln!();
            break; // EOF
        };
        let line = line.map_err(|e| format!("stdin: {e}"))?;
        let trimmed = line.trim();
        match trimmed {
            "" => continue,
            "/exit" | "/quit" => break,
            "/reset" => {
                model.reset();
                turns = 0;
                // Re-seed the opening block on a fresh cache.
                pos = prefill_opening(&mut model, &tokenizer, &opening);
                sampler.reset();
                eprintln!("(conversation reset)");
                continue;
            }
            _ => {}
        }

        // ---- append the user turn (warm cache: only new tokens are fed) ----
        let turn_ids = template.user_turn_ids(&tokenizer, trimmed);
        if pos + turn_ids.len() + 2 >= max_seq {
            eprintln!(
                "(context full: {pos} + {} tokens > {max_seq} — /reset to start over)",
                turn_ids.len()
            );
            continue;
        }
        let t0 = Instant::now();
        let logits = model.forward_tokens(&turn_ids, pos);
        prefill_total += t0.elapsed().as_secs_f64();
        pos += turn_ids.len();

        // ---- decode the assistant reply ------------------------------------
        eprint!("assistant> ");
        let mut next = Sampler::argmax(logits);
        if !sampler.is_greedy() {
            next = sampler.sample(logits);
        }
        let t1 = Instant::now();
        let mut utf8_buf: Vec<u8> = Vec::new();
        let mut out_stdout = std::io::stdout().lock();
        let mut gen = 0usize;
        while gen < turn_budget {
            if stop_ids.contains(&next) {
                // The turn-end token is part of the transcript: cache it so
                // the next turn continues exactly as HF chat does.
                let _ = model.forward_token(next, pos);
                pos += 1;
                break;
            }
            // Emit the token (specials are skipped, byte-accurate UTF-8).
            if let Some(bytes) = tokenizer.decode_piece_bytes(next) {
                utf8_buf.extend_from_slice(&bytes);
                if let Ok(valid) = std::str::from_utf8(&utf8_buf) {
                    let _ = out_stdout.write_all(valid.as_bytes());
                    let _ = out_stdout.flush();
                    utf8_buf.clear();
                }
            }
            gen += 1;
            let logits = model.forward_token(next, pos);
            pos += 1;
            next = if sampler.is_greedy() {
                Sampler::argmax(logits)
            } else {
                sampler.sample(logits)
            };
        }
        flush_final(&mut utf8_buf, &mut out_stdout)?;
        drop(out_stdout);
        eprintln!();
        decode_total += t1.elapsed().as_secs_f64();
        generated_total += gen;
        turns += 1;
        if pos >= max_seq - 1 {
            eprintln!("(context exhausted — /reset to start over)");
        }
    }

    // ---- session summary (stderr) -------------------------------------------
    eprintln!();
    eprintln!(
        "session: {turns} turns | prefill {prefill_total:.2} s | decode {generated_total} tok in {:.2} s ({:.1} tok/s)",
        decode_total,
        if decode_total > 0.0 {
            generated_total as f64 / decode_total
        } else {
            0.0
        }
    );
    Ok(0)
}

fn eprint_flush() -> Result<(), String> {
    std::io::stderr().flush().map_err(|e| format!("stderr: {e}"))
}

/// Prefill the conversation opening (system block, or plain BOS when there
/// is none) on a fresh cache; returns the resulting KV position.
fn prefill_opening(
    model: &mut littlebit_models::model::LittleBitModel<'_>,
    tok: &Tokenizer,
    opening: &[u32],
) -> usize {
    if opening.is_empty() {
        // No system block: start from BOS (if the tokenizer has one).
        let bos = tok.bos().map(|b| vec![b]).unwrap_or_default();
        if bos.is_empty() {
            0
        } else {
            model.forward_tokens(&bos, 0);
            bos.len()
        }
    } else {
        model.forward_tokens(opening, 0);
        opening.len()
    }
}

pub const KEYS: &[&str] = CHAT_KEYS;
pub const BOOLS: &[&str] = CHAT_BOOLS;

/// Final UTF-8 drain (incomplete sequences are dropped with a marker).
fn flush_final(buf: &mut Vec<u8>, out: &mut std::io::StdoutLock<'_>) -> Result<(), String> {
    if buf.is_empty() {
        return Ok(());
    }
    match std::str::from_utf8(buf) {
        Ok(s) => {
            let _ = out.write_all(s.as_bytes());
        }
        Err(_) => {
            let _ = out.write_all("\u{FFFD}".as_bytes());
        }
    }
    let _ = out.flush();
    buf.clear();
    Ok(())
}

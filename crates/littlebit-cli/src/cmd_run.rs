//! `littlebit run` — stream tokens to stdout as they are generated; print
//! prefill/decode throughput and memory statistics to stderr afterwards.

use crate::args::Args;
use crate::common::{fmt_bytes, load_model, model_opts, parse_ids, resolve_tokenizer, RUN_BOOLS, RUN_KEYS};
use crate::tokenizer::Tokenizer;
use littlebit_models::sampler::Sampler;
use std::io::Write as _;
use std::time::Instant;

pub fn run(args: &Args) -> Result<i32, String> {
    let model_path = args.req("m").or_else(|_| args.req("model"))?;
    let opts = model_opts(args)?;
    let mut model = load_model(&model_path, &opts)?;
    let max_tokens = args.usize_or(&["max-tokens"], 128)?;
    let temp = args.f32_or(&["temp"], 0.0)?;
    let top_k = args.usize_or(&["top-k"], 0)?;
    let top_p = args.f32_or(&["top-p"], 1.0)?;
    let seed = args.u64_or(&["seed"], 42)?;

    // ---- prompt tokens ------------------------------------------------------
    // `--tokenizer <path>` overrides the tokenizer embedded in the .lbit
    // metadata (single-file distribution); without either, a bare id list
    // is still accepted.
    let (tokenizer, tok_source) = resolve_tokenizer(args, &model_path)?;
    let (prompt_ids, prompt_text): (Vec<u32>, String) = match (
        args.get_any(&["ids"]),
        args.get_any(&["p", "prompt"]),
    ) {
        (Some(ids), _) => (parse_ids(ids)?, ids.to_string()),
        (None, Some(p)) => match &tokenizer {
            Some(tok) => {
                let ids = tok
                    .encode_with_bos(p)
                    .map_err(|e| format!("tokenize prompt: {e}"))?;
                (ids, p.to_string())
            }
            // No tokenizer: accept a bare id list as a courtesy.
            None => match parse_ids(p) {
                Ok(ids) if !ids.is_empty() => (ids, p.to_string()),
                _ => {
                    return Err(format!(
                        "no --tokenizer given and '{p}' is not a comma-separated token id list"
                    ))
                }
            },
        },
        (None, None) => {
            // No prompt at all: BOS / token 0.
            (vec![tokenizer.as_ref().and_then(|t| t.bos()).unwrap_or(0)], String::new())
        }
    };

    if args.flag("verbose") {
        eprintln!("prompt ({}) : {}", prompt_ids.len(), prompt_text);
        eprintln!("prompt ids : {prompt_ids:?}");
        eprintln!("tokenizer : {tok_source}");
        if let Some(t) = &tokenizer {
            eprintln!(
                "            vocab {}, bos {:?}, eos {:?}",
                t.vocab_size(),
                t.bos(),
                t.eos()
            );
        }
    }

    // ---- prefill --------------------------------------------------------------
    let t0 = Instant::now();
    let logits = model.forward_tokens(&prompt_ids, 0);
    let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
    if let Some(out) = args.get("logits-out") {
        write_logits(out, logits)?;
    }
    let eos = tokenizer.as_ref().and_then(|t| t.eos());

    // ---- generation -----------------------------------------------------------
    let mut sampler = Sampler::with_seed(seed)
        .temperature(temp)
        .top_k(top_k)
        .top_p(top_p);
    let mut stdout = std::io::stdout().lock();
    let mut utf8_buf: Vec<u8> = Vec::new();
    let mut gen = 0usize;
    // `next` = first token to emit, drawn from the prefill logits.
    let mut next = Sampler::argmax(logits);
    let t1 = Instant::now();
    if max_tokens > 0 {
        loop {
            if gen >= max_tokens || Some(next) == eos {
                break;
            }
            // Emit the token currently held in `next`.
            stream_piece(&tokenizer, &mut utf8_buf, next, &mut stdout)?;
            gen += 1;
            if gen >= max_tokens {
                break;
            }
            // Feed it back at position `prompt + gen - 1` to score the next.
            let logits = model.forward_token(next, prompt_ids.len() + gen - 1);
            next = sampler.sample(logits);
        }
        flush_utf8(&mut utf8_buf, &mut stdout, true)?;
        let _ = stdout.flush();
    }
    let decode_ms = t1.elapsed().as_secs_f64() * 1e3;

    // ---- statistics (stderr) ----------------------------------------------------
    eprintln!();
    let pp_tps = if prefill_ms > 0.0 {
        prompt_ids.len() as f64 / (prefill_ms / 1e3)
    } else {
        0.0
    };
    let tg_tps = if gen > 0 && decode_ms > 0.0 {
        gen as f64 / (decode_ms / 1e3)
    } else {
        0.0
    };
    let file_bytes = std::fs::metadata(&model_path).map(|m| m.len()).unwrap_or(0);
    let kv = model.cache().memory_bytes();
    let rt = model.runtime_memory_bytes();
    eprintln!("prefill: {} tok in {:8.2} ms → {:9.1} tok/s", prompt_ids.len(), prefill_ms, pp_tps);
    eprintln!("decode : {} tok in {:8.2} ms → {:9.1} tok/s (avg {} ms/tok)", gen, decode_ms,
        tg_tps, if gen > 0 { decode_ms / gen as f64 } else { 0.0 });
    eprintln!(
        "memory : weights {} (mmap) + kv-cache {} + lut-repack {}",
        fmt_bytes(file_bytes as f64),
        fmt_bytes(kv as f64),
        fmt_bytes((rt - kv) as f64)
    );
    if args.flag("verbose") {
        eprintln!("backend: {}  cache: {:?}", model.backend(), model.cache().dtype());
    }
    Ok(0)
}

/// Emit one generated token's bytes, buffering incomplete UTF-8 sequences.
fn stream_piece(
    tok: &Option<Tokenizer>,
    buf: &mut Vec<u8>,
    id: u32,
    out: &mut std::io::StdoutLock<'_>,
) -> Result<(), String> {
    if let Some(t) = tok {
        if let Some(bytes) = t.decode_piece_bytes(id) {
            buf.extend_from_slice(&bytes);
            flush_utf8(buf, out, false)?;
        } // specials are control tokens: skipped
    } else {
        // No tokenizer: print the id itself.
        let s = format!("<{id}>");
        let _ = out.write_all(s.as_bytes());
        let _ = out.flush();
    }
    let _ = out.flush();
    Ok(())
}

/// Drain complete UTF-8 sequences (and everything, on the final flush).
fn flush_utf8(
    buf: &mut Vec<u8>,
    out: &mut std::io::StdoutLock<'_>,
    final_flush: bool,
) -> Result<(), String> {
    let valid = if final_flush {
        buf.len()
    } else {
        match std::str::from_utf8(buf) {
            Ok(_) => buf.len(),
            Err(e) => e.valid_up_to(),
        }
    };
    if valid > 0 {
        out.write_all(&buf[..valid])
            .and_then(|_| out.flush())
            .map_err(|e| format!("stdout: {e}"))?;
        buf.drain(..valid);
    }
    Ok(())
}

/// Write the post-prefill logits (one `f32` per line, `%.9e`) for oracle
/// cross-checks.
fn write_logits(path: &str, logits: &[f32]) -> Result<(), String> {
    use std::io::BufWriter;
    let f = std::fs::File::create(path).map_err(|e| format!("create {path}: {e}"))?;
    let mut w = BufWriter::new(f);
    for &v in logits {
        writeln!(w, "{v:.9e}").map_err(|e| format!("write {path}: {e}"))?;
    }
    w.flush().map_err(|e| format!("write {path}: {e}"))?;
    eprintln!("logits  : {} values → {path}", logits.len());
    Ok(())
}

pub const KEYS: &[&str] = RUN_KEYS;
pub const BOOLS: &[&str] = RUN_BOOLS;

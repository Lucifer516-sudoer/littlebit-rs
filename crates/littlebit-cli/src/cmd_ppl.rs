//! `littlebit ppl` — sliding-window negative log-likelihood / perplexity
//! evaluator over a raw text file.
//!
//! Semantics: the text is tokenized once; windows of `ctx` tokens are fed
//! position-by-position (exact decode-style logits at every position). A
//! fed position `p` predicts token `p + 1`; every prediction is scored the
//! first time its position is fed, so with any `stride ≤ ctx` every token
//! is scored exactly once (position 0 is never scored — it has no context).
//! Perplexity = `exp(mean NLL)` over all scored predictions.

use crate::args::Args;
use crate::common::{load_model, model_opts, resolve_tokenizer, PPL_BOOLS, PPL_KEYS};
use std::path::Path;
use std::time::Instant;

pub fn run(args: &Args) -> Result<i32, String> {
    let model_path = args.req("m").or_else(|_| args.req("model"))?;
    let file_path = args.req("file")?;
    let ctx = args.usize_or(&["ctx"], 512)?.clamp(2, 1 << 20);
    let stride = args.usize_or(&["stride"], ctx)?.clamp(1, ctx);
    let opts = model_opts(args)?;
    let mut model = load_model(&model_path, &opts)?;
    let max_seq = model.cache().max_seq();
    if ctx > max_seq {
        return Err(format!("--ctx {ctx} exceeds model context {max_seq}"));
    }

    // ---- tokenize ------------------------------------------------------------
    let text = std::fs::read_to_string(Path::new(&file_path))
        .map_err(|e| format!("read {file_path}: {e}"))?;
    // `--tokenizer <path>` overrides the tokenizer embedded in the .lbit
    // metadata; without either, ppl has no way to tokenize text.
    let (tokenizer, tok_source) = resolve_tokenizer(args, &model_path)?;
    let Some(tokenizer) = tokenizer else {
        return Err(format!(
            "ppl needs a --tokenizer (or an embedded tokenizer in {model_path}) \
             to turn '{file_path}' into token ids"
        ));
    };
    let tokens = tokenizer
        .encode(&text)
        .map_err(|e| format!("tokenize {file_path}: {e}"))?;
    if args.flag("verbose") {
        eprintln!("tokenizer : {tok_source} (vocab {})", tokenizer.vocab_size());
    }
    let n = tokens.len();
    if n < 2 {
        return Err("text tokenizes to fewer than 2 tokens".into());
    }

    // ---- sliding-window scoring ------------------------------------------------
    // A fed position p predicts token p+1; score it the first time p is fed.
    let t0 = Instant::now();
    let mut total_nll = 0.0f64;
    let mut scored = 0usize;
    let mut scored_upto = 0usize; // highest target index scored so far
    let mut windows = 0usize;
    let mut start = 0usize;
    while start + 1 < n {
        let end = (start + ctx).min(n); // window covers tokens[start..end)
        model.reset();
        for pos in start..end {
            let logits = model.forward_token(tokens[pos], pos);
            let target = pos + 1;
            if target < n && target > scored_upto {
                total_nll += nll(logits, tokens[target]);
                scored += 1;
                scored_upto = target;
            }
        }
        windows += 1;
        if end >= n {
            break;
        }
        start += stride;
    }
    let secs = t0.elapsed().as_secs_f64();
    if scored == 0 {
        return Err("no predictions scored".into());
    }
    let mean_nll = total_nll / scored as f64;
    let ppl = mean_nll.exp();

    println!("littlebit ppl — {file_path}");
    println!(
        "  tokens {} | windows {} (ctx {}, stride {}) | scored {}",
        n, windows, ctx, stride, scored
    );
    println!(
        "  NLL total {:.4} | mean {:.6} | perplexity {:.4}",
        total_nll, mean_nll, ppl
    );
    eprintln!(
        "ppl: {ppl:.4} over {scored} predictions ({secs:.2} s, {:.1} pred/s)",
        scored as f64 / secs.max(1e-9)
    );
    Ok(0)
}

/// Stable negative log-likelihood of `target` under `logits` (f64 softmax).
fn nll(logits: &[f32], target: u32) -> f64 {
    let t = target as usize;
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut sum = 0.0f64;
    for &l in logits {
        sum += (l as f64 - max).exp();
    }
    -(l64(logits[t]) - max - sum.ln())
}

fn l64(x: f32) -> f64 {
    x as f64
}

pub const KEYS: &[&str] = PPL_KEYS;
pub const BOOLS: &[&str] = PPL_BOOLS;

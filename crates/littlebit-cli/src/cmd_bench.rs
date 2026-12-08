//! `littlebit bench` — prompt-processing (`pp`) and token-generation (`tg`)
//! throughput, llama-bench style: random ids in, greedy argmax out, several
//! repetitions, mean ± min/max milliseconds and tok/s.

use crate::args::Args;
use crate::common::{fmt_bytes, load_model, model_opts, BENCH_BOOLS, BENCH_KEYS};
use littlebit_core::testutil::Rng;
use littlebit_models::sampler::Sampler;
use std::time::Instant;

pub fn run(args: &Args) -> Result<i32, String> {
    let model_path = args.req("m").or_else(|_| args.req("model"))?;
    let opts = model_opts(args)?;
    let pp_len = args.usize_or(&["prompt-len"], 128)?;
    let tg_len = args.usize_or(&["gen-len"], 128)?;
    let reps = args.usize_or(&["reps"], 3)?.clamp(1, 100);
    let mut model = load_model(&model_path, &opts)?;
    let vocab = model.config().vocab;
    let ctx = model.cache().max_seq();
    if pp_len + tg_len + 2 >= ctx {
        return Err(format!(
            "prompt {pp_len} + gen {tg_len} exceeds context {ctx}"
        ));
    }

    // Seeded random ids (same stream as the engine's own tests).
    let mut rng = Rng::new(0xBEEF_CAFE);
    let random_ids = |rng: &mut Rng, n: usize| -> Vec<u32> {
        (0..n)
            .map(|_| (rng.next_u64() % vocab as u64) as u32)
            .collect()
    };

    let mut pp_ms = Vec::with_capacity(reps);
    let mut tg_ms = Vec::with_capacity(reps);
    for rep in 0..reps {
        model.reset();
        let prompt = random_ids(&mut rng, pp_len);
        let t0 = Instant::now();
        let logits = model.forward_tokens(&prompt, 0);
        pp_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        // Greedy decode (llama-bench scores argmax but feeds the sampled
        // token — greedy sampling keeps it deterministic).
        let mut next = Sampler::argmax(logits);
        let t1 = Instant::now();
        let mut done = 0usize;
        while done < tg_len {
            let logits = model.forward_token(next, pp_len + done);
            next = Sampler::argmax(logits);
            done += 1;
        }
        tg_ms.push(t1.elapsed().as_secs_f64() * 1e3);
        if args.flag("verbose") {
            eprintln!("rep {rep}: pp {pp_len} tok, tg {tg_len} tok");
        }
    }

    let stat = |v: &[f64]| -> (f64, f64, f64) {
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let (mn, mx) = (
            v.iter().copied().fold(f64::INFINITY, f64::min),
            v.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        );
        (mean, mn, mx)
    };
    let (pp_mean, pp_min, pp_max) = stat(&pp_ms);
    let (tg_mean, tg_min, tg_max) = stat(&tg_ms);

    println!("littlebit bench — {}", model_path);
    println!(
        "  model : arch {:?} layers {} hidden {} vocab {}",
        model.config().arch,
        model.config().layers,
        model.config().hidden,
        vocab
    );
    println!(
        "  cpu   : backend {}, threads {}, kv-cache {:?}",
        model.backend(),
        opts.threads.max(1),
        model.cache().dtype()
    );
    println!("  test            n_tokens   reps   avg ms   min ms   max ms      tok/s");
    println!(
        "  pp{:<7}       {:>8}   {:>4}   {:>6.2}   {:>6.2}   {:>6.2}   {:>9.1}",
        pp_len,
        pp_len,
        reps,
        pp_mean,
        pp_min,
        pp_max,
        pp_len as f64 / (pp_mean / 1e3)
    );
    println!(
        "  tg{:<7}       {:>8}   {:>4}   {:>6.2}   {:>6.2}   {:>6.2}   {:>9.1}",
        tg_len,
        tg_len,
        reps,
        tg_mean,
        tg_min,
        tg_max,
        tg_len as f64 / (tg_mean / 1e3)
    );
    let file_bytes = std::fs::metadata(&model_path).map(|m| m.len()).unwrap_or(0);
    let kv = model.cache().memory_bytes();
    let rt = model.runtime_memory_bytes();
    println!(
        "  memory: weights {} + kv-cache {} + lut-repack {}",
        fmt_bytes(file_bytes as f64),
        fmt_bytes(kv as f64),
        fmt_bytes((rt - kv) as f64)
    );
    Ok(0)
}

pub const KEYS: &[&str] = BENCH_KEYS;
pub const BOOLS: &[&str] = BENCH_BOOLS;

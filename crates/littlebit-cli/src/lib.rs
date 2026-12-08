//! # littlebit-cli
//!
//! `llama.cpp`-style front end for the engine (Phase 4):
//!
//! ```text
//! littlebit convert --input <hf_dir> --output <model.lbit> [--embed-q8] [--head-q8]
//! littlebit run     -m <model.lbit> -p "<prompt>" [--tokenizer <tokenizer.json>]
//!                    [--max-tokens 128] [--temp 0.0] [--top-k 40] [--top-p 0.95]
//!                    [--seed 42] [--threads N] [--cache-f16]
//!                    [--backend auto|scalar|portable|avx2|neon]
//! littlebit bench   -m <model.lbit> [--prompt-len 128] [--gen-len 128] [--threads N]
//! littlebit ppl     -m <model.lbit> --file <text.txt> [--tokenizer <tok.json>]
//!                    [--ctx 512] [--stride 256]
//! `littlebit chat    -m <model.lbit> [--system "…"] [--temp 0.7] …` (interactive,
//!                    warm KV cache across turns, /reset + /exit)
//! littlebit info    -m <model.lbit>
//! ```
//!
//! Tokenization is a zero-dependency HuggingFace `tokenizer.json` loader
//! ([`tokenizer`]: byte-level BPE — the Llama-3 / Qwen3 family), embedded
//! verbatim into `.lbit` files at convert time for single-file distribution.

pub mod args;
pub mod cmd_bench;
pub mod cmd_chat;
pub mod cmd_convert;
pub mod cmd_info;
pub mod cmd_ppl;
pub mod cmd_run;
pub mod common;
pub mod tokenizer;

pub use tokenizer::Tokenizer;

/// One subcommand's dispatch entry: (value options, boolean flags, handler).
type CmdSpec = (&'static [&'static str], &'static [&'static str], CmdHandler);
type CmdHandler = fn(&args::Args) -> Result<i32, String>;

/// Dispatch `argv[1..]` to a subcommand. Returns the process exit code.
/// All human-facing progress goes to stderr; results go to stdout.
pub fn run(argv: &[String]) -> i32 {
    let usage = || {
        eprint!(concat!(
            "littlebit {} — sub-1-bit inference engine\n\n",
            "usage:\n",
            "  littlebit convert --input <hf_dir> --output <model.lbit> [--embed-q8] [--head-q8]\n",
            "  littlebit run     -m <model.lbit> -p \"<prompt>\" [--tokenizer <tokenizer.json>]\n",
            "                    [--max-tokens 128] [--temp 0.0] [--top-k 40] [--top-p 0.95] [--seed 42]\n",
            "                    [--threads N] [--cache-f16] [--backend auto|scalar|portable|avx2|neon]\n",
            "                    [--ids \"1,2,3\"] [--logits-out <file>]\n",
            "  littlebit bench   -m <model.lbit> [--prompt-len 128] [--gen-len 128] [--threads N] [--reps 3]\n",
            "  littlebit chat    -m <model.lbit> [--system \"…\"] [--temp 0.7] [--top-k 40]\n",
            "                    [--top-p 0.95] [--threads N] [--cache-f16] (interactive)\n",
            "  littlebit ppl     -m <model.lbit> --file <text.txt> [--tokenizer <tokenizer.json>] [--ctx 512] [--stride 256]\n",
            "  littlebit info    -m <model.lbit> [--verbose]\n"
        ), env!("CARGO_PKG_VERSION"));
    };
    if argv.is_empty() {
        usage();
        return 2;
    }
    let cmd = argv[0].as_str();
    let spec: CmdSpec = match cmd {
        "convert" => (cmd_convert::KEYS, cmd_convert::BOOLS, cmd_convert::run),
        "run" => (cmd_run::KEYS, cmd_run::BOOLS, cmd_run::run),
        "bench" => (cmd_bench::KEYS, cmd_bench::BOOLS, cmd_bench::run),
        "ppl" => (cmd_ppl::KEYS, cmd_ppl::BOOLS, cmd_ppl::run),
        "chat" => (cmd_chat::KEYS, cmd_chat::BOOLS, cmd_chat::run),
        "info" => (cmd_info::KEYS, cmd_info::BOOLS, cmd_info::run),
        "help" | "--help" | "-h" => {
            usage();
            return 0;
        }
        other => {
            eprintln!("unknown subcommand '{other}'");
            usage();
            return 2;
        }
    };
    // Args::parse consumes argv[0] as the subcommand.
    let parsed = match args::Args::parse(argv, spec.0, spec.1) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("littlebit {cmd}: {e}");
            return 2;
        }
    };
    match (spec.2)(&parsed) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("littlebit {cmd}: {e}");
            1
        }
    }
}

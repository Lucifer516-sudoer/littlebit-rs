//! `littlebit convert` — HuggingFace checkpoint directory → `.lbit`.

use crate::args::Args;
use crate::common::{bpp_report, fmt_bytes, CONVERT_BOOLS, CONVERT_KEYS};
use littlebit_format::convert::{convert_checkpoint, ConvertOptions};
use std::path::Path;

pub fn run(args: &Args) -> Result<i32, String> {
    let input = args.req("input")?;
    let output = args.req("output")?;
    let opts = ConvertOptions {
        embed_q8: args.flag("embed-q8"),
        head_q8: if args.flag("head-q8") { Some(true) } else { None },
        // Single-file .lbit distribution: store tokenizer.json (when the
        // checkpoint dir has one) inside the metadata section.
        embed_tokenizer: true,
    };
    let t0 = std::time::Instant::now();
    let stats = convert_checkpoint(Path::new(&input), Path::new(&output), &opts)
        .map_err(|e| format!("convert {input}: {e}"))?;
    let secs = t0.elapsed().as_secs_f32();

    // Re-open for the effective-bpp report (cheap: header + directory only).
    let file = littlebit_format::reader::LbitFile::open(Path::new(&output))
        .map_err(|e| format!("reopen {output}: {e}"))?;
    let bpp = bpp_report(&file, &output)?;
    let per_layer_bits = if stats.num_layers > 0 {
        bpp.stored_bytes as f64 * 8.0 / stats.num_layers.max(1) as f64
    } else {
        0.0
    };
    let _ = per_layer_bits;

    println!("convert: {} → {}", input, output);
    println!(
        "  arch {} | layers {} | paths {} | tensors {}",
        stats.arch, stats.num_layers, stats.num_paths, stats.num_tensors
    );
    println!(
        "  embeddings/head : {} / {} (vocab {})",
        stats.embed_dtype, stats.head_dtype, stats.vocab_size
    );
    println!(
        "  tokenizer       : {}",
        if stats.tokenizer_embedded {
            format!("embedded in .lbit ({})", fmt_bytes(stats.tokenizer_bytes as f64))
        } else {
            "none found (pass --input <dir with tokenizer.json>)".to_string()
        }
    );
    println!(
        "  quantized weights: {} logical params, {} stored ({:.4} bpp) = {}",
        bpp.logical_params,
        bpp.stored_bytes,
        bpp.bpp,
        fmt_bytes(bpp.stored_bytes as f64)
    );
    println!(
        "  dense embed+head: {}   output file: {}   [{:.2} s]",
        fmt_bytes(bpp.dense_bytes as f64),
        fmt_bytes(bpp.file_bytes as f64),
        secs
    );
    if args.flag("verbose") {
        let meta = file.meta();
        for (p, mn, mean, mx) in crate::common::rank_stats(meta) {
            println!("  path {p}: rank min/mean/max = {mn} / {mean} / {mx}");
        }
    }
    Ok(0)
}

/// Value/bool option tables are re-exported for `main`'s dispatch.
pub const KEYS: &[&str] = CONVERT_KEYS;
pub const BOOLS: &[&str] = CONVERT_BOOLS;

//! `littlebit info` — model metadata, layer ranks, effective bpp, and a
//! tensor breakdown by dtype.

use crate::args::Args;
use crate::common::{
    bpp_report, dtype_breakdown, fmt_bytes, rank_stats, INFO_BOOLS, INFO_KEYS,
};
use littlebit_format::reader::LbitFile;
use std::path::Path;

pub fn run(args: &Args) -> Result<i32, String> {
    let m = args.req("m").or_else(|_| args.req("model"))?;
    let file = LbitFile::open(Path::new(&m)).map_err(|e| format!("open {m}: {e}"))?;
    let meta = file.meta().clone();
    let bpp = bpp_report(&file, &m)?;

    println!("littlebit info — {m}");
    println!("{}", crate::common::meta_summary(&meta));
    println!();

    // Rank table (per path).
    println!("ranks            : path  min  mean  max");
    for (p, mn, mean, mx) in rank_stats(&meta) {
        println!("                     {p:>4}  {mn:>4}  {mean:>4}  {mx:>4}");
    }
    println!();

    // Effective bpp.
    println!("effective bpp    : {:.4} bits/weight over {} logical params",
        bpp.bpp, bpp.logical_params);
    println!("                   quantized storage: {}   dense embed+head: {}",
        fmt_bytes(bpp.stored_bytes as f64), fmt_bytes(bpp.dense_bytes as f64));

    // Tensor breakdown by dtype.
    println!("tensor breakdown : dtype  count  bytes  share");
    let total: usize = dtype_breakdown(&file).iter().map(|(_, _, b)| b).sum();
    for (dt, n, b) in dtype_breakdown(&file) {
        let share = if total > 0 { 100.0 * b as f64 / total as f64 } else { 0.0 };
        println!("                   {dt:<6} {n:>5}  {}  {share:.1}%", fmt_bytes(b as f64));
    }
    println!("                   file: {} ({} tensors, {}{})",
        fmt_bytes(bpp.file_bytes as f64),
        file.tensor_count(),
        if file.is_mapped() { "mmap" } else { "in-memory" },
        if args.flag("verbose") { ", verbose" } else { "" },
    );

    if args.flag("verbose") {
        println!();
        println!("tensor directory:");
        for i in 0..file.tensor_count() {
            if let Some((name, dt, dims, off, nb)) = file.tensor_info(i) {
                println!("  [{i:>3}] {name:<52} {dt:<5} {dims:?} @{off:>10} {nb:>8} B");
            }
        }
    }
    Ok(0)
}

pub const KEYS: &[&str] = INFO_KEYS;
pub const BOOLS: &[&str] = INFO_BOOLS;

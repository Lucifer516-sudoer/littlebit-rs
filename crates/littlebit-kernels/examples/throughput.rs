//! Throughput smoke benchmark for the decode path of one synthetic
//! LittleBit-2 linear layer (P = 2 paths), comparing kernel tiers.
//!
//! Run with: `cargo run --release -p littlebit-kernels --example throughput`

use littlebit_core::layer::{LittleBitLayer, PathSpec};
use littlebit_core::testutil::Rng;
use littlebit_kernels::dispatch::{avx2_available, detect_backend, Backend, Pool};
use littlebit_kernels::layer::{eval_gemv, EvalOpts, EvalScratch, PreparedLayer};
use std::time::Instant;

struct OwnedSpec {
    h: Vec<f32>,
    u: Vec<i8>,
    l: Vec<f32>,
    v: Vec<i8>,
    g: Vec<f32>,
}

fn main() {
    // Llama-3-8B-ish square projection at a ~0.27 bpp-equivalent budget.
    let d_in = 4096usize;
    let d_out = 4096usize;
    let r = 256usize; // rank per path
    let p = 2usize; // pri + res
    let tokens = 48usize;

    let mut rng = Rng::new(0xF00D);
    let owned: Vec<OwnedSpec> = (0..p)
        .map(|_| OwnedSpec {
            h: (0..d_out).map(|_| rng.next_f32_01() * 1.5 + 0.25).collect(),
            u: (0..d_out * r).map(|_| rng.next_sign()).collect(),
            l: (0..r).map(|_| rng.next_f32_01() * 0.008).collect(),
            v: (0..r * d_in).map(|_| rng.next_sign()).collect(),
            g: (0..d_in).map(|_| rng.next_f32_01() * 1.5 + 0.25).collect(),
        })
        .collect();
    let specs: Vec<PathSpec<'_>> = owned
        .iter()
        .map(|o| PathSpec {
            h: &o.h,
            u_signs: &o.u,
            l: &o.l,
            v_signs: &o.v,
            g: &o.g,
        })
        .collect();

    let layer = LittleBitLayer::from_path_specs(d_in, d_out, r, &specs);
    let layer = layer.view(); // zero-copy execution handle
    let mem = layer.memory_bytes();
    let dense_fp16 = (d_out * d_in * 2) as f64;
    println!("layer: {d_out}x{d_in}, r={r}, P={p} (pri+res)");
    println!(
        "factorized memory : {mem:>10} bytes ({:.2} MiB)",
        mem as f64 / (1024.0 * 1024.0)
    );
    println!(
        "dense FP16        : {dense_fp16:>10} bytes -> compression {:.1}x",
        dense_fp16 / mem as f64
    );
    let bpp = (mem * 8) as f64 / (d_out * d_in) as f64;
    println!(
        "effective bpp     : {bpp:.3} bits/param"
    );

    let x: Vec<f32> = (0..d_in).map(|_| rng.next_f32()).collect();
    let mut scratch = EvalScratch::new(&layer);
    let prepared = PreparedLayer::new(&layer);
    let pool = Pool::new(num_threads());
    let mut out = vec![0.0f32; d_out];

    let mut backends = vec![Backend::ScalarOracle, Backend::Lut4Portable];
    if avx2_available() {
        backends.push(Backend::Lut4Avx2);
    }

    println!(
        "\nhost backend: {} | {} threads",
        detect_backend(),
        pool.n_threads()
    );
    println!(
        "{:<16} {:>12} {:>12} {:>10} {:>9}",
        "backend", "us/token", "tok/s", "GB/s", "vs scalar"
    );
    let mut scalar_us = 0.0f64;
    for &backend in &backends {
        let opts = EvalOpts {
            backend,
            pool: Some(&pool),
        };
        // Warmup.
        for _ in 0..4 {
            out.fill(0.0);
            eval_gemv(&layer, &x, &mut out, &mut scratch, Some(&prepared), &opts);
        }
        let t0 = Instant::now();
        for _ in 0..tokens {
            out.fill(0.0);
            eval_gemv(&layer, &x, &mut out, &mut scratch, Some(&prepared), &opts);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / tokens as f64;
        let tps = 1e6 / us;
        let gbs = mem as f64 / (us * 1e-6) / 1e9;
        if backend == Backend::ScalarOracle {
            scalar_us = us;
        }
        println!(
            "{:<16} {:>12.1} {:>12.0} {:>10.2} {:>8.1}x",
            backend.to_string(),
            us,
            tps,
            gbs,
            scalar_us / us
        );
    }
}

fn num_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

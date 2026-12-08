//! Tier 2/3 — portable FP32-LUT kernels (no SIMD required).
//!
//! Exact modulo FP summation order (parity with the scalar oracle to
//! `< 1e-4` relative). This is the fallback backend on CPUs without AVX2/NEON
//! and the prefill GEMM implementation of Phase 1.

use crate::dispatch::Pool;
use littlebit_core::bitmatrix::BitMatrixView;

/// Rows per task when running the portable kernel in parallel.
pub const PAR_CHUNK_ROWS: usize = 128;

/// GEMV over a row range: `out[i] = dot(row row_start+i, lut)`.
///
/// `lut` holds `(cols_bits/4) × 16` FP32 entries built by
/// [`crate::lut::build_lut4_f32`] from the same activation vector.
///
/// # Panics
/// Panics if `cols_bits % 4 != 0`, buffer lengths mismatch, or the row range
/// exceeds `w.rows()`.
pub fn gemv_binary_lut4_rows(
    w: &BitMatrixView<'_>,
    lut: &[f32],
    row_start: usize,
    out: &mut [f32],
) {
    let n = w.cols_bits();
    assert!(n % 4 == 0, "portable LUT kernel needs cols_bits % 4 == 0");
    let chunks = n / 4;
    assert_eq!(lut.len(), chunks * 16, "lut must hold chunks × 16 f32");
    assert!(row_start + out.len() <= w.rows(), "row range out of bounds");
    for (i, o) in out.iter_mut().enumerate() {
        let rb = w.row_bytes(row_start + i);
        let mut acc = 0.0f32;
        for c in 0..chunks {
            let byte = rb[c >> 1];
            let nib = (byte >> ((c & 1) * 4)) & 0x0F;
            acc += lut[c * 16 + nib as usize];
        }
        *o = acc;
    }
}

/// Full GEMV: `out[row] = dot(row, lut)` for all rows.
pub fn gemv_binary_lut4(w: &BitMatrixView<'_>, lut: &[f32], out: &mut [f32]) {
    assert_eq!(out.len(), w.rows(), "out.len must equal rows");
    gemv_binary_lut4_rows(w, lut, 0, out);
}

/// Row-parallel GEMV (each task owns a disjoint slice of `out`; zero
/// allocations, LUT tables shared read-only).
///
/// `pool` is only read when the `parallel` feature is on.
#[allow(unused_variables)] // `pool` unused without the `parallel` feature
pub fn gemv_binary_lut4_par(
    w: &BitMatrixView<'_>,
    lut: &[f32],
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    #[cfg(feature = "parallel")]
    if let Some(p) = pool {
        use rayon::prelude::*;
        p.install(|| {
            out.par_chunks_mut(PAR_CHUNK_ROWS)
                .enumerate()
                .for_each(|(i, chunk)| {
                    gemv_binary_lut4_rows(w, lut, i * PAR_CHUNK_ROWS, chunk);
                });
        });
        return;
    }
    gemv_binary_lut4(w, lut, out);
}

/// Prefill GEMM with a caller-managed LUT scratch buffer
/// (`len == (cols_bits/4) × 16`): builds one table set per token, then
/// streams every row through it — table reuse across all rows is the whole
/// win of LUT GEMM.
///
/// `out` layout is `tokens × rows` row-major.
pub fn gemm_binary_lut4_with_buf(
    w: &BitMatrixView<'_>,
    x: &[f32],
    tokens: usize,
    out: &mut [f32],
    lut_buf: &mut [f32],
) {
    let n = w.cols_bits();
    assert!(n % 4 == 0);
    assert_eq!(x.len(), tokens * n, "x must be tokens × cols_bits");
    assert_eq!(out.len(), tokens * w.rows(), "out must be tokens × rows");
    for t in 0..tokens {
        crate::lut::build_lut4_f32(&x[t * n..(t + 1) * n], lut_buf);
        let o = &mut out[t * w.rows()..(t + 1) * w.rows()];
        gemv_binary_lut4(w, lut_buf, o);
    }
}

/// Convenience wrapper that allocates the LUT buffer (prefill only — the
/// decode loop uses [`crate::layer::EvalScratch`]).
pub fn gemm_binary_lut4(w: &BitMatrixView<'_>, x: &[f32], tokens: usize, out: &mut [f32]) {
    let n = w.cols_bits();
    assert!(n % 4 == 0);
    let mut buf = vec![0.0f32; (n / 4) * 16];
    gemm_binary_lut4_with_buf(w, x, tokens, out, &mut buf);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lut::build_lut4_f32;
    use crate::scalar::gemv_binary_scalar;
    use littlebit_core::bitmatrix::BitMatrix;
    use littlebit_core::testutil::Rng;

    fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (x, y) in a.iter().zip(b.iter()) {
            num += (*x as f64 - *y as f64).powi(2);
            den += (*y as f64).powi(2);
        }
        ((num / den.max(1e-12)).sqrt()) as f32
    }

    /// Kernel parity: portable LUT-4 must match the scalar oracle within
    /// 1e-4 *relative* (FP32 LUT — it is exact modulo summation order).
    #[test]
    fn portable_lut4_matches_scalar() {
        let mut rng = Rng::new(31);
        for &(rows, n) in &[
            (1usize, 64usize),
            (3, 64),
            (17, 128),
            (64, 256),
            (130, 64),   // rows not a multiple of anything
            (512, 1024), // realistic decode size
        ] {
            let signs: Vec<i8> = (0..rows * n).map(|_| rng.next_sign()).collect();
            let m = BitMatrix::from_sign_rows(&signs, rows, n);
            let x: Vec<f32> = (0..n).map(|_| rng.next_f32()).collect();

            let mut oracle = vec![0.0f32; rows];
            gemv_binary_scalar(&m.view(), &x, &mut oracle);

            let mut lut = vec![0.0f32; (n / 4) * 16];
            build_lut4_f32(&x, &mut lut);
            let mut out = vec![0.0f32; rows];
            gemv_binary_lut4(&m.view(), &lut, &mut out);

            let rel = rel_l2(&out, &oracle);
            assert!(rel < 1e-4, "portable parity: rows={rows} n={n} rel={rel}");
            // Max-abs sanity bound scaled to the problem magnitude.
            let max_abs = out
                .iter()
                .zip(oracle.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let x_norm: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!(
                max_abs < 1e-4 * x_norm * (n as f32).sqrt() + 1e-6,
                "max_abs={max_abs} for rows={rows} n={n}"
            );
        }
    }

    #[test]
    fn gemm_lut4_matches_scalar_gemm() {
        let mut rng = Rng::new(32);
        let (rows, n, tokens) = (13usize, 128usize, 4usize);
        let signs: Vec<i8> = (0..rows * n).map(|_| rng.next_sign()).collect();
        let m = BitMatrix::from_sign_rows(&signs, rows, n);
        let x: Vec<f32> = (0..tokens * n).map(|_| rng.next_f32()).collect();
        let mut oracle = vec![0.0f32; tokens * rows];
        crate::scalar::gemm_binary_scalar(&m.view(), &x, tokens, &mut oracle);
        let mut out = vec![0.0f32; tokens * rows];
        gemm_binary_lut4(&m.view(), &x, tokens, &mut out);
        assert!(rel_l2(&out, &oracle) < 1e-4);
    }
}

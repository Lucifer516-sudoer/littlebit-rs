//! Tier 1 — the scalar oracle.
//!
//! Dumb, obvious, bit-exact. Every other kernel is validated against these
//! functions; they are never used in a hot path.

use littlebit_core::bitmatrix::BitMatrixView;
use littlebit_core::bitpacking::extract_bit;

/// `out[row] = Σ_k sign(U[row,k]) · x[k]` — one bit at a time.
///
/// # Panics
/// Panics on length mismatch.
pub fn gemv_binary_scalar(w: &BitMatrixView<'_>, x: &[f32], out: &mut [f32]) {
    let n = w.cols_bits();
    assert_eq!(x.len(), n, "x.len must equal cols_bits");
    assert_eq!(out.len(), w.rows(), "out.len must equal rows");
    for row in 0..w.rows() {
        let rb = w.row_bytes(row);
        let mut acc = 0.0f32;
        for k in 0..n {
            let bit = extract_bit(rb[k >> 3], (k & 7) as u32);
            acc += if bit == 1 { x[k] } else { -x[k] };
        }
        out[row] = acc;
    }
}

/// GEMM oracle for prefill: `x` is `tokens × n` row-major, `out` is
/// `tokens × rows` row-major (one gemv per token — the tiling optimization
/// is deliberately *not* applied here; this is the reference).
///
/// # Panics
/// Panics on length mismatch.
pub fn gemm_binary_scalar(w: &BitMatrixView<'_>, x: &[f32], tokens: usize, out: &mut [f32]) {
    let n = w.cols_bits();
    assert_eq!(x.len(), tokens * n, "x must be tokens × cols_bits");
    assert_eq!(out.len(), tokens * w.rows(), "out must be tokens × rows");
    for t in 0..tokens {
        let xs = &x[t * n..(t + 1) * n];
        let o = &mut out[t * w.rows()..(t + 1) * w.rows()];
        gemv_binary_scalar(w, xs, o);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use littlebit_core::bitmatrix::BitMatrix;
    use littlebit_core::testutil::Rng;

    fn dense_dot(w: &BitMatrixView<'_>, x: &[f32], row: usize) -> f64 {
        let n = w.cols_bits();
        let mut acc = 0.0f64;
        for k in 0..n {
            acc += w.sign_f32(row, k) as f64 * x[k] as f64;
        }
        acc
    }

    #[test]
    fn oracle_matches_dense_loop() {
        let mut rng = Rng::new(11);
        for &(rows, cols) in &[(3usize, 64usize), (17, 128), (5, 68)] {
            let signs: Vec<i8> = (0..rows * cols).map(|_| rng.next_sign()).collect();
            let m = BitMatrix::from_sign_rows(&signs, rows, cols);
            let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
            let mut out = vec![0.0f32; rows];
            gemv_binary_scalar(&m.view(), &x, &mut out);
            for row in 0..rows {
                let ref_val = dense_dot(&m.view(), &x, row);
                // f32 oracle vs f64 reference: allow pure summation rounding.
                assert!(
                    (out[row] as f64 - ref_val).abs() < (ref_val.abs() + 1.0) * 2e-5,
                    "rows={rows} cols={cols}"
                );
            }
        }
    }

    #[test]
    fn gemm_matches_gemv_stack() {
        let mut rng = Rng::new(12);
        let (rows, cols, tokens) = (9usize, 128usize, 5usize);
        let signs: Vec<i8> = (0..rows * cols).map(|_| rng.next_sign()).collect();
        let m = BitMatrix::from_sign_rows(&signs, rows, cols);
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.next_f32()).collect();
        let mut out = vec![0.0f32; tokens * rows];
        gemm_binary_scalar(&m.view(), &x, tokens, &mut out);
        for t in 0..tokens {
            let mut o = vec![0.0f32; rows];
            gemv_binary_scalar(&m.view(), &x[t * cols..(t + 1) * cols], &mut o);
            assert_eq!(&out[t * rows..(t + 1) * rows], &o[..]);
        }
    }
}

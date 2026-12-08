//! Tier 2 — AVX2 LUT-4 kernel (T-MAC style, `_mm256_shuffle_epi8`).
//!
//! # Data flow (per 16-row block, per chunk `c`)
//!
//! ```text
//! load 8 bytes of LUT-order storage  → nibbles of rows r0..r0+15 at chunk c
//! lo = idx & 0x0F, hi = (idx >> 4) & 0x0F
//! idx16 = unpacklo_epi8(lo, hi)      → lane i = nibble of row r0+i
//! tbl   = 16-entry int8 LUT of chunk c
//! r8    = _mm_shuffle_epi8(tbl, idx16)   → 16 partial dots (4 weights each)
//! acc   += widen_i16(r8)             → 16 row accumulators live in one ymm
//! ```
//!
//! After every [`CHUNKS_PER_GROUP`] chunks (64 weights) the i16 accumulator
//! block is flushed as `group_inv[g] × acc` into the `f32` output rows —
//! that per-group FP32 scale is exactly what makes int8 LUT entries legal.
//! Accumulator bound: `16 chunks × |±127| = 2032 < i16::MAX`, so widening
//! once per chunk cannot overflow.
//!
//! Requires the nibble-transposed layout
//! ([`littlebit_core::LutOrderMatrixView`]); see
//! [`littlebit_core::lutorder`] for why. Runtime feature detection is
//! performed by the caller ([`crate::dispatch::detect_backend`]) or the
//! convenience wrappers below.

use crate::dispatch::Pool;
use crate::lut::CHUNKS_PER_GROUP;
use littlebit_core::lutorder::LutOrderMatrixView;

/// Rows per SIMD block: 16 int16 accumulator lanes in one `__m256i`.
pub const ROW_BLOCK: usize = 16;

/// Compute `out[i] = dot(row row_start+i, x)` from int8 LUT tables.
///
/// Assigns `out` (the caller-visible gemv contract); the multi-path
/// `y[i] +=` accumulation happens at the [`crate::layer`] level.
///
/// # Safety
/// Caller must guarantee AVX2 is present on this CPU (see
/// [`crate::dispatch::avx2_available`]).
///
/// # Panics (contract violations, checked even in release)
/// Panics on buffer-length mismatch.
#[target_feature(enable = "avx2")]
unsafe fn gemv_rows_avx2(
    w: &LutOrderMatrixView<'_>,
    lut: &[i8],
    group_inv: &[f32],
    row_start: usize,
    out: &mut [f32],
) {
    use core::arch::x86_64::*;

    let chunks = w.chunks();
    let groups = group_inv.len();
    assert_eq!(lut.len(), chunks * 16, "int8 LUT size mismatch");
    assert_eq!(
        groups,
        chunks.div_ceil(CHUNKS_PER_GROUP),
        "group scale count mismatch"
    );

    // Assign semantics.
    for v in out.iter_mut() {
        *v = 0.0;
    }

    let mask0f = _mm_set1_epi8(0x0F);
    let n_full = out.len() / ROW_BLOCK;

    for b in 0..n_full {
        let r0 = row_start + b * ROW_BLOCK;
        let pair = r0 >> 1; // r0 is even: blocks are 16 rows
        let out_block = &mut out[b * ROW_BLOCK..(b + 1) * ROW_BLOCK];

        for g in 0..groups {
            let c0 = g * CHUNKS_PER_GROUP;
            let c1 = (c0 + CHUNKS_PER_GROUP).min(chunks);
            let mut acc = _mm256_setzero_si256(); // 16 × i16 row accumulators

            for c in c0..c1 {
                // 8 consecutive bytes = nibbles of rows r0..r0+15 at chunk c.
                let idx8 = _mm_loadl_epi64(w.pair_ptr(c, pair).as_ptr() as *const __m128i);
                let lo = _mm_and_si128(idx8, mask0f);
                let hi = _mm_and_si128(_mm_srli_epi16(idx8, 4), mask0f);
                // Interleave: [lo0, hi0, lo1, hi1, ...] — lane i = row r0+i.
                let idx16 = _mm_unpacklo_epi8(lo, hi);
                // 16-entry int8 table of this chunk.
                let tbl = _mm_loadu_si128(lut.as_ptr().add(c * 16) as *const __m128i);
                // 16 lookups with one shuffle.
                let r8 = _mm_shuffle_epi8(tbl, idx16);
                // Widen int8 → int16 and accumulate.
                acc = _mm256_add_epi16(acc, _mm256_cvtepi8_epi16(r8));
            }

            // Flush the group: out += s_g/127 × acc.
            let mut tmp = [0i16; ROW_BLOCK];
            _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc);
            let inv = group_inv[g];
            for (o, &t) in out_block.iter_mut().zip(tmp.iter()) {
                *o += inv * t as f32;
            }
        }
    }

    // Tail rows (out.len() % 16): scalar nibble path over the same tables.
    for i in n_full * ROW_BLOCK..out.len() {
        let row = row_start + i;
        let mut acc = 0.0f32;
        for g in 0..groups {
            let c0 = g * CHUNKS_PER_GROUP;
            let c1 = (c0 + CHUNKS_PER_GROUP).min(chunks);
            let mut a32 = 0i32;
            for c in c0..c1 {
                let nib = w.nibble(c, row) as usize;
                a32 += lut[c * 16 + nib] as i32;
            }
            acc += group_inv[g] * a32 as f32;
        }
        out[i] += acc;
    }
}

/// Serial AVX2 gemv: `out = W_bit · x_tables` (assigns `out`).
///
/// # Panics
/// Panics when AVX2 is not available on this CPU.
pub fn gemv_binary_lut4_avx2(
    w: &LutOrderMatrixView<'_>,
    lut: &[i8],
    group_inv: &[f32],
    out: &mut [f32],
) {
    gemv_binary_lut4_avx2_par(w, lut, group_inv, out, None);
}

/// Row-parallel AVX2 gemv: each pool task owns a disjoint 16-row slice of
/// `out`; LUT tables are shared read-only; zero allocations.
///
/// `pool` is only read when the `parallel` feature is on.
///
/// # Panics
/// Panics when AVX2 is not available on this CPU, or on buffer mismatch.
#[allow(unused_variables)] // `pool` unused without the `parallel` feature
pub fn gemv_binary_lut4_avx2_par(
    w: &LutOrderMatrixView<'_>,
    lut: &[i8],
    group_inv: &[f32],
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    assert!(
        crate::dispatch::avx2_available(),
        "AVX2 kernel invoked on a host without AVX2 — gate with detect_backend()"
    );
    assert_eq!(out.len(), w.rows(), "out.len must equal rows");

    #[cfg(feature = "parallel")]
    if let Some(p) = pool {
        use rayon::prelude::*;
        p.install(|| {
            out.par_chunks_mut(ROW_BLOCK)
                .enumerate()
                .for_each(|(i, chunk)| {
                    // SAFETY: AVX2 checked above; chunk i covers rows i*16..;
                    // LUT-order storage pads row pairs so 8-byte loads stay
                    // inside the allocation.
                    unsafe { gemv_rows_avx2(w, lut, group_inv, i * ROW_BLOCK, chunk) }
                });
        });
        return;
    }
    // SAFETY: AVX2 checked above.
    unsafe { gemv_rows_avx2(w, lut, group_inv, 0, out) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dispatch::avx2_available;
    use crate::lut::{build_lut4_i8, CHUNKS_PER_GROUP};
    use crate::scalar::gemv_binary_scalar;
    use littlebit_core::bitmatrix::BitMatrix;
    use littlebit_core::lutorder::repack_lut_order;
    use littlebit_core::testutil::Rng;

    fn run_case(rows: usize, n: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut rng = Rng::new(seed);
        let signs: Vec<i8> = (0..rows * n).map(|_| rng.next_sign()).collect();
        let m = BitMatrix::from_sign_rows(&signs, rows, n);
        let x: Vec<f32> = (0..n).map(|_| rng.next_f32()).collect();

        let mut oracle = vec![0.0f32; rows];
        gemv_binary_scalar(&m.view(), &x, &mut oracle);

        let lo = repack_lut_order(&m.view());
        let chunks = n / 4;
        let mut lut = vec![0i8; chunks * 16];
        let mut inv = vec![0.0f32; chunks.div_ceil(CHUNKS_PER_GROUP)];
        build_lut4_i8(&x, &mut lut, &mut inv);

        let mut out = vec![0.0f32; rows];
        gemv_binary_lut4_avx2(&lo.view(), &lut, &inv, &mut out);
        (out, oracle, x)
    }

    /// Kernel parity: the int8-LUT AVX2 kernel must match the scalar oracle
    /// within 1e-2 relative error. For random ±1 rows the dot magnitude is
    /// ~N(0, ‖x‖²), so the robust scale-free metric is
    /// ‖out − ref‖₂ / (√rows · ‖x‖₂) — it stays meaningful even when an
    /// individual dot lands near zero (where pure relative error explodes
    /// while the absolute error is still just quantization noise).
    #[test]
    fn avx2_lut4_matches_scalar() {
        if !avx2_available() {
            eprintln!("skipping: host has no AVX2");
            return;
        }
        // (rows, n) — includes non-block-multiple row counts and n % 64 != 0.
        let cases = [
            (1usize, 64usize),
            (3, 64),
            (17, 128),
            (64, 256),
            (130, 64),
            (31, 68), // rows < 16 tail + odd sizes
            (512, 1024),
        ];
        for (i, &(rows, n)) in cases.iter().enumerate() {
            let (out, oracle, x) = run_case(rows, n, 100 + i as u64);
            let mut diff = 0.0f64;
            let mut xnorm = 0.0f64;
            for (a, b) in out.iter().zip(oracle.iter()) {
                diff += (*a as f64 - *b as f64).powi(2);
            }
            for &v in x.iter() {
                xnorm += (v as f64).powi(2);
            }
            let rel = (diff.sqrt() / ((rows as f64).sqrt() * xnorm.sqrt())) as f32;
            assert!(rel < 1e-2, "avx2 parity rows={rows} n={n} rel={rel}");
        }
    }

    #[test]
    fn avx2_zero_activations_give_zero() {
        if !avx2_available() {
            return;
        }
        let signs: Vec<i8> = (0..32 * 64)
            .map(|i| if i % 5 == 0 { 1 } else { -1 })
            .collect();
        let m = BitMatrix::from_sign_rows(&signs, 32, 64);
        let lo = repack_lut_order(&m.view());
        let x = vec![0.0f32; 64];
        let chunks = 16;
        let mut lut = vec![0i8; chunks * 16];
        let mut inv = vec![0.0f32; chunks.div_ceil(CHUNKS_PER_GROUP)];
        build_lut4_i8(&x, &mut lut, &mut inv);
        let mut out = vec![1.0f32; 32];
        gemv_binary_lut4_avx2(&lo.view(), &lut, &inv, &mut out);
        assert!(
            out.iter().all(|&v| v == 0.0),
            "zero activations must give zero out"
        );
    }
}

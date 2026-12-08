//! Tier 2 — NEON LUT-4 kernel (`vqtbl1q_u8`), the aarch64 twin of the AVX2
//! kernel. NEON is baseline on A64, so no runtime detection is needed; the
//! data flow, LUT tables, group scales, and nibble-transposed layout are
//! identical to [`crate::avx2`]:
//!
//! * one `vqtbl1q_u8` performs 16 int8 lookups from a 16-entry table,
//! * `vmovl_s8` widens the two halves to int16x8 row accumulators,
//! * every [`CHUNKS_PER_GROUP`] chunks the accumulators flush through the
//!   per-group FP32 scale (`group_inv[g] = s_g / 127`).

use crate::dispatch::Pool;
use crate::lut::CHUNKS_PER_GROUP;
use littlebit_core::lutorder::LutOrderMatrixView;

/// Rows per SIMD block.
pub const ROW_BLOCK: usize = 16;

/// Compute `out[i] = dot(row row_start+i, x)` from int8 LUT tables.
///
/// Assigns `out`. NEON is baseline on aarch64, so this needs no
/// `target_feature` gate in practice; it is kept for parity with the AVX2
/// kernel and explicitness.
///
/// # Panics (contract violations)
/// Panics on buffer-length mismatch.
#[target_feature(enable = "neon")]
unsafe fn gemv_rows_neon(
    w: &LutOrderMatrixView<'_>,
    lut: &[i8],
    group_inv: &[f32],
    row_start: usize,
    out: &mut [f32],
) {
    use core::arch::aarch64::*;

    let chunks = w.chunks();
    let groups = group_inv.len();
    assert_eq!(lut.len(), chunks * 16, "int8 LUT size mismatch");
    assert_eq!(
        groups,
        chunks.div_ceil(CHUNKS_PER_GROUP),
        "group scale count mismatch"
    );

    for v in out.iter_mut() {
        *v = 0.0;
    }

    let n_full = out.len() / ROW_BLOCK;
    for b in 0..n_full {
        let r0 = row_start + b * ROW_BLOCK;
        let pair = r0 >> 1;
        let out_block = &mut out[b * ROW_BLOCK..(b + 1) * ROW_BLOCK];

        for g in 0..groups {
            let c0 = g * CHUNKS_PER_GROUP;
            let c1 = (c0 + CHUNKS_PER_GROUP).min(chunks);
            // NOTE: vcombine_u8 CONCATENATES (unlike _mm_unpacklo_epi8 in
            // avx2.rs, which interleaves): lanes 0..7 hold the nibbles of
            // even rows r0+0,2,...,14 and lanes 8..15 the odd rows
            // r0+1,3,...,15. The vqtbl1q_u8 result therefore splits into an
            // even-row half and an odd-row half, and the flush below
            // de-interleaves accordingly.
            let mut acc_lo = vdupq_n_s16(0); // even rows r0+2j (j<8)
            let mut acc_hi = vdupq_n_s16(0); // odd rows r0+2j+1 (j<8)

            for c in c0..c1 {
                let idx = vld1_u8(w.pair_ptr(c, pair).as_ptr());
                let lo = vand_u8(idx, vdup_n_u8(0x0F));
                let hi = vand_u8(vshr_n_u8(idx, 4), vdup_n_u8(0x0F));
                // Concatenate (not interleave): lanes 0..7 = nibbles of
                // even rows, lanes 8..15 = nibbles of odd rows — see the
                // NOTE above.
                let idx16 = vcombine_u8(lo, hi);
                let tbl = vld1q_u8(lut.as_ptr().add(c * 16) as *const u8);
                let r8 = vqtbl1q_u8(tbl, idx16);
                let r8s = vreinterpretq_s8_u8(r8);
                acc_lo = vaddq_s16(acc_lo, vmovl_s8(vget_low_s8(r8s)));
                acc_hi = vaddq_s16(acc_hi, vmovl_s8(vget_high_s8(r8s)));
            }

            let mut t0 = [0i16; 8];
            let mut t1 = [0i16; 8];
            vst1q_s16(t0.as_mut_ptr(), acc_lo);
            vst1q_s16(t1.as_mut_ptr(), acc_hi);
            let inv = group_inv[g];
            // acc_lo lane j is row r0+2j (even), acc_hi lane j is row
            // r0+2j+1 (odd): scatter back to natural row order. Zero extra
            // instructions in the inner loop — the de-interleave lives here,
            // in the per-group flush.
            for j in 0..8 {
                out_block[2 * j] += inv * t0[j] as f32;
                out_block[2 * j + 1] += inv * t1[j] as f32;
            }
        }
    }

    // Tail rows: scalar nibble path.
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

/// Serial NEON gemv (assigns `out`).
pub fn gemv_binary_lut4_neon(
    w: &LutOrderMatrixView<'_>,
    lut: &[i8],
    group_inv: &[f32],
    out: &mut [f32],
) {
    gemv_binary_lut4_neon_par(w, lut, group_inv, out, None);
}

/// Row-parallel NEON gemv; each pool task owns a disjoint row slice of
/// `out`.
pub fn gemv_binary_lut4_neon_par(
    w: &LutOrderMatrixView<'_>,
    lut: &[i8],
    group_inv: &[f32],
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    assert_eq!(out.len(), w.rows(), "out.len must equal rows");
    #[cfg(feature = "parallel")]
    if let Some(p) = pool {
        use rayon::prelude::*;
        p.install(|| {
            out.par_chunks_mut(ROW_BLOCK)
                .enumerate()
                .for_each(|(i, chunk)| {
                    // SAFETY: NEON is baseline on aarch64; chunk i covers rows
                    // i*16..; LUT-order storage pads row pairs so 8-byte loads
                    // stay inside the allocation.
                    unsafe { gemv_rows_neon(w, lut, group_inv, i * ROW_BLOCK, chunk) }
                });
        });
        return;
    }
    // SAFETY: NEON is baseline on aarch64.
    unsafe { gemv_rows_neon(w, lut, group_inv, 0, out) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lut::{build_lut4_i8, CHUNKS_PER_GROUP};
    use crate::scalar::gemv_binary_scalar;
    use littlebit_core::bitmatrix::BitMatrix;
    use littlebit_core::lutorder::repack_lut_order;
    use littlebit_core::testutil::Rng;

    /// Kernel parity: NEON int8-LUT vs scalar oracle within 1e-2 relative.
    /// (Executed on aarch64 hosts only.)
    #[test]
    fn neon_lut4_matches_scalar() {
        let mut rng = Rng::new(61);
        for &(rows, n) in &[(3usize, 64usize), (17, 128), (130, 64), (512, 1024)] {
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
            gemv_binary_lut4_neon(&lo.view(), &lut, &inv, &mut out);

            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (a, b) in out.iter().zip(oracle.iter()) {
                num += (*a as f64 - *b as f64).powi(2);
                den += (*b as f64).powi(2);
            }
            let rel = ((num / den.max(1e-12)).sqrt()) as f32;
            assert!(rel < 1e-2, "neon parity rows={rows} n={n} rel={rel}");
        }
    }
}

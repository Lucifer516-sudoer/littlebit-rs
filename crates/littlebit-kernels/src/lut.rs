//! LUT-4 table construction (T-MAC style).
//!
//! # The math
//!
//! For an activation vector `x`, each 4-element *chunk* `c = [x_{4c}..x_{4c+4})`
//! gets a 16-entry table:
//!
//! ```text
//! lut[c][p] = Σ_{j=0..4} (bit j of p set ? +x_{4c+j} : −x_{4c+j})
//! ```
//!
//! A weight row's 4-bit group at chunk `c` — the nibble whose bit `j` is the
//! weight bit of column `4c + j` (LSB-first, matching
//! [`littlebit_core::bitpacking::extract_bit`]) — then contributes exactly
//! `lut[c][nibble]` to the dot product: one lookup + one add replaces four
//! multiply-adds, and all `rows` (e.g. `d_out` or `r_padded`) reuse the same
//! tables, so the build cost amortizes to ~nothing.
//!
//! # Two flavors
//!
//! * [`build_lut4_f32`] — exact FP32 tables (parity with the oracle to
//!   `< 1e-4` relative; used by the portable kernel).
//! * [`build_lut4_i8`] — int8 tables quantized with a **per-group FP32 scale**
//!   shared over [`CHUNKS_PER_GROUP`] chunks (64 weights): entry
//!   `t = round(e · 127 / s_g)`, flush multiplies by `s_g/127`. Feeds the
//!   `pshufb` / `vqtbl1q_u8` SIMD kernels (parity to the oracle within
//!   `< 1e-2` relative).

/// Number of 4-bit chunks sharing one quantization scale (16 chunks = 64
/// weights). Bound: int16 group accumulators see at most
/// `16 × 127 = 2032`, far below `i16::MAX`.
pub const CHUNKS_PER_GROUP: usize = 16;

/// Build FP32 LUT-4 tables for `x` into `lut` (`len == x.len()/4 * 16`).
///
/// # Panics
/// Panics if `x.len() % 4 != 0` or `lut.len()` is wrong.
pub fn build_lut4_f32(x: &[f32], lut: &mut [f32]) {
    assert!(
        x.len() % 4 == 0,
        "activations must be a multiple of 4 elements"
    );
    let chunks = x.len() / 4;
    assert_eq!(lut.len(), chunks * 16, "lut must hold chunks × 16 f32");
    for c in 0..chunks {
        let xb = &x[c * 4..c * 4 + 4];
        let base = c * 16;
        for p in 0..16usize {
            let mut s = 0.0f32;
            for j in 0..4usize {
                s += if (p >> j) & 1 == 1 { xb[j] } else { -xb[j] };
            }
            lut[base + p] = s;
        }
    }
}

/// Build int8 LUT-4 tables for `x` into `lut` with per-group FP32 scales into
/// `group_inv` (`len == ceil(chunks / CHUNKS_PER_GROUP)`), where
/// `group_inv[g] = s_g / 127` is the multiplier applied to accumulated
/// int8 group sums.
///
/// # Panics
/// Panics if `x.len() % 4 != 0` or buffer lengths are wrong.
pub fn build_lut4_i8(x: &[f32], lut: &mut [i8], group_inv: &mut [f32]) {
    assert!(
        x.len() % 4 == 0,
        "activations must be a multiple of 4 elements"
    );
    let chunks = x.len() / 4;
    assert_eq!(lut.len(), chunks * 16, "lut must hold chunks × 16 i8");
    let groups = chunks.div_ceil(CHUNKS_PER_GROUP);
    assert_eq!(
        group_inv.len(),
        groups,
        "group_inv must hold one scale per group"
    );

    for g in 0..groups {
        let c0 = g * CHUNKS_PER_GROUP;
        let c1 = (c0 + CHUNKS_PER_GROUP).min(chunks);
        // Group scale s_g: the largest possible |entry| across the group is
        // max_c Σ|x| of the chunk (the all-signs-aligned pattern).
        let mut s = 0.0f32;
        for c in c0..c1 {
            let mut chunk_abs = 0.0f32;
            for j in 0..4 {
                chunk_abs += x[c * 4 + j].abs();
            }
            if chunk_abs > s {
                s = chunk_abs;
            }
        }
        let inv = if s > 0.0 { s / 127.0 } else { 0.0 };
        group_inv[g] = inv;
        // Quantization factor e * 127 / s_g.
        let q = if s > 0.0 { 127.0 / s } else { 0.0 };
        for c in c0..c1 {
            let xb = &x[c * 4..c * 4 + 4];
            let base = c * 16;
            for p in 0..16usize {
                let mut e = 0.0f32;
                for j in 0..4usize {
                    e += if (p >> j) & 1 == 1 { xb[j] } else { -xb[j] };
                }
                lut[base + p] = (e * q).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use littlebit_core::testutil::Rng;

    #[test]
    fn f32_lut_entries_match_direct_formula() {
        let mut rng = Rng::new(21);
        let x: Vec<f32> = (0..128).map(|_| rng.next_f32()).collect();
        let mut lut = vec![0.0f32; (128 / 4) * 16];
        build_lut4_f32(&x, &mut lut);
        for c in 0..x.len() / 4 {
            for p in 0..16usize {
                let mut expect = 0.0f32;
                for j in 0..4usize {
                    expect += if (p >> j) & 1 == 1 {
                        x[4 * c + j]
                    } else {
                        -x[4 * c + j]
                    };
                }
                assert_eq!(lut[c * 16 + p], expect, "c={c} p={p}");
            }
        }
    }

    #[test]
    fn i8_lut_quantization_bounds() {
        let mut rng = Rng::new(22);
        let x: Vec<f32> = (0..256).map(|_| rng.next_f32() * 3.0).collect();
        let chunks = x.len() / 4;
        let groups = chunks.div_ceil(CHUNKS_PER_GROUP);
        let mut lut = vec![0i8; chunks * 16];
        let mut inv = vec![0.0f32; groups];
        build_lut4_i8(&x, &mut lut, &mut inv);

        for g in 0..groups {
            let c0 = g * CHUNKS_PER_GROUP;
            let c1 = (c0 + CHUNKS_PER_GROUP).min(chunks);
            // Recompute the exact group scale.
            let mut s = 0.0f32;
            for c in c0..c1 {
                let chunk: f32 = (0..4).map(|j| x[c * 4 + j].abs()).sum();
                s = s.max(chunk);
            }
            let expect_inv = if s > 0.0 { s / 127.0 } else { 0.0 };
            assert!((inv[g] - expect_inv).abs() < 1e-6, "g={g}");

            for c in c0..c1 {
                for p in 0..16usize {
                    let mut e = 0.0f32;
                    for j in 0..4usize {
                        e += if (p >> j) & 1 == 1 {
                            x[c * 4 + j]
                        } else {
                            -x[c * 4 + j]
                        };
                    }
                    let t = lut[c * 16 + p] as f32;
                    // |t·inv − e| ≤ 0.5 ulp of the quantization step.
                    assert!(
                        (t * inv[g] - e).abs() <= inv[g] * 0.5 + 1e-6,
                        "quantization error too large: c={c} p={p} t={t} inv={} e={e}",
                        inv[g]
                    );
                }
            }
        }
    }

    #[test]
    fn zero_activations_yield_zero_tables() {
        let x = vec![0.0f32; 64];
        let mut lut = vec![0i8; 16 * 16];
        let mut inv = vec![0.0f32; 1];
        build_lut4_i8(&x, &mut lut, &mut inv);
        assert!(lut.iter().all(|&t| t == 0));
        assert!(inv.iter().all(|&v| v == 0.0));
    }
}

//! LSB-first bit packing of `{-1, +1}` sign matrices.
//!
//! # Convention (non-negotiable)
//!
//! * Logical bit `k` of a row lives in byte `k >> 3` at bit position `k & 7`.
//! * **Extraction** is `(word >> k) & 1` — right shift only. Extracting with
//!   a left shift is the known upstream bug (SamsungLabs/LittleBit
//!   issue #21); this module and its regression tests enforce the correct
//!   direction.
//! * **Packing** *sets* bit `k` by OR-ing the precomputed mask
//!   `BIT_MASK[k & 7]` — no left-shift arithmetic anywhere in this module.
//! * Sign mapping: `+1 → bit 1`, `−1 → bit 0` (hence `bit == 1 → +1.0`).

/// Masks used to *set* bits while packing: `BIT_MASK[k] == 1 << k`, tabulated
/// so the packer contains no shift arithmetic at all.
pub const BIT_MASK: [u8; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

/// SIMD alignment padding quantum (bits). Padded ranks / input widths must be
/// a multiple of this.
pub const ALIGN_BITS: usize = 64;

/// Pad `n` up to the next multiple of [`ALIGN_BITS`]: `(n + 63) & !63`.
#[inline]
pub const fn pad_to_64(n: usize) -> usize {
    (n + ALIGN_BITS - 1) & !(ALIGN_BITS - 1)
}

/// Number of bytes needed for `bits` logical bits (zero-padded tail).
#[inline]
#[allow(clippy::manual_div_ceil)] // `usize::div_ceil` is not const-callable yet
pub const fn bits_to_bytes(bits: usize) -> usize {
    (bits + 7) / 8
}

/// Map a sign `i8` (`+1`/`−1`) to its packed bit value (`1`/`0`).
#[inline]
pub const fn sign_to_bit(s: i8) -> u8 {
    (s > 0) as u8
}

/// Map a packed bit to an `f32` sign: `bit == 1 → +1.0`, `bit == 0 → −1.0`.
#[inline]
pub const fn bit_to_sign_f32(bit: u8) -> f32 {
    if bit & 1 == 1 {
        1.0
    } else {
        -1.0
    }
}

/// Map a packed bit to an `i8` sign: `bit == 1 → +1`, `bit == 0 → −1`.
#[inline]
pub const fn bit_to_sign_i8(bit: u8) -> i8 {
    if bit & 1 == 1 {
        1
    } else {
        -1
    }
}

/// The canonical bit extractor: **LSB-first right shift**.
///
/// `(word >> k) & 1` for `k < 8`. This is the only sanctioned way to read a
/// packed bit anywhere in the engine.
#[inline]
pub const fn extract_bit(word: u8, k: u32) -> u8 {
    (word >> k) & 1
}

/// Pack `signs` (`±1` values) into `dst` (LSB-first, zero-padded tail bits).
///
/// `dst.len()` must equal [`bits_to_bytes`]`(signs.len())`. Bits beyond
/// `signs.len()` in the final byte are left untouched (the caller normally
/// passes a zero-initialized buffer).
///
/// # Panics
/// Panics if the destination length does not match the source bit count.
pub fn pack_signs_row(dst: &mut [u8], signs: &[i8]) {
    assert_eq!(
        dst.len(),
        bits_to_bytes(signs.len()),
        "dst must hold exactly bits_to_bytes(signs.len()) bytes"
    );
    for (k, &s) in signs.iter().enumerate() {
        if s > 0 {
            dst[k >> 3] |= BIT_MASK[k & 7];
        }
    }
}

/// Unpack `src` into `signs` (`±1` values), LSB-first.
///
/// # Panics
/// Panics if `src.len() != bits_to_bytes(signs.len())`.
pub fn unpack_signs_row(signs: &mut [i8], src: &[u8]) {
    assert_eq!(src.len(), bits_to_bytes(signs.len()));
    for k in 0..signs.len() {
        signs[k] = bit_to_sign_i8(extract_bit(src[k >> 3], (k & 7) as u32));
    }
}

/// Unpack `src` into raw bits (`0`/`1`), LSB-first.
///
/// # Panics
/// Panics if `dst.len() != bits_to_bytes(src.len())`.
pub fn unpack_bits_row(dst: &mut [u8], src: &[u8]) {
    assert_eq!(src.len(), bits_to_bytes(dst.len()));
    for k in 0..dst.len() {
        dst[k] = extract_bit(src[k >> 3], (k & 7) as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent bit extraction implemented with integer division and
    /// modulo only — no shift operators anywhere. If `extract_bit` ever
    /// regresses to a different convention (e.g., MSB-first or a left shift),
    /// this cross-check fails immediately. Explicit regression guard for the
    /// SamsungLabs/LittleBit issue #21 class of bugs.
    fn extract_bit_reference(word: u8, k: u32) -> u8 {
        let mut w = word;
        for _ in 0..k {
            w /= 2; // integer halving == right shift, derived independently
        }
        w % 2
    }

    #[test]
    fn bit_convention_regression_issue21() {
        for word in 0u8..=255 {
            for k in 0u32..8 {
                assert_eq!(
                    extract_bit(word, k),
                    extract_bit_reference(word, k),
                    "convention mismatch at word={word:#04x} k={k}"
                );
            }
        }
    }

    #[test]
    fn lsb_order_is_lsb() {
        // The first sign occupies the least-significant bit of byte 0.
        let signs = [1i8, -1, -1, -1, -1, -1, -1, -1];
        let mut packed = [0u8; 1];
        pack_signs_row(&mut packed, &signs);
        assert_eq!(packed[0], 0b0000_0001);
        assert_eq!(sign_to_bit(1), 1);
        assert_eq!(sign_to_bit(-1), 0);
        assert_eq!(bit_to_sign_f32(1), 1.0);
        assert_eq!(bit_to_sign_f32(0), -1.0);
        assert_eq!(bit_to_sign_i8(1), 1);
        assert_eq!(bit_to_sign_i8(0), -1);
    }

    /// 100% sign agreement over awkward shapes, explicitly including the
    /// shapes named in the verification spec (8×31, 8×32, 64×137, 1024×4096).
    #[test]
    fn pack_unpack_roundtrip_awkward_shapes() {
        let shapes: &[(usize, usize)] = &[
            (8, 31),
            (8, 32),
            (64, 137),
            (1024, 4096),
            (1, 1),
            (3, 7),
            (17, 64),
            (33, 129),
        ];
        let mut rng = crate::testutil::Rng::new(0xC0FFEE);
        for &(rows, cols) in shapes {
            let signs: Vec<i8> = (0..rows * cols).map(|_| rng.next_sign()).collect();
            let bytes = bits_to_bytes(cols);
            for r in 0..rows {
                let mut packed = vec![0u8; bytes];
                pack_signs_row(&mut packed, &signs[r * cols..(r + 1) * cols]);
                // Tail bits beyond `cols` in the final byte must stay zero.
                for k in cols..bytes * 8 {
                    assert_eq!(
                        extract_bit(packed[k >> 3], (k & 7) as u32),
                        0,
                        "tail bit k={k} must remain zero (rows={rows} cols={cols})"
                    );
                }
                let mut back = vec![0i8; cols];
                unpack_signs_row(&mut back, &packed);
                let mismatches = back
                    .iter()
                    .zip(&signs[r * cols..(r + 1) * cols])
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(
                    mismatches, 0,
                    "sign agreement must be 100% (rows={rows} cols={cols})"
                );
            }
        }
    }

    #[test]
    fn padding_math() {
        assert_eq!(pad_to_64(0), 0);
        assert_eq!(pad_to_64(1), 64);
        assert_eq!(pad_to_64(63), 64);
        assert_eq!(pad_to_64(64), 64);
        assert_eq!(pad_to_64(65), 128);
        assert_eq!(pad_to_64(137), 192);
        assert_eq!(bits_to_bytes(1), 1);
        assert_eq!(bits_to_bytes(8), 1);
        assert_eq!(bits_to_bytes(9), 2);
        assert_eq!(bits_to_bytes(64), 8);
    }
}

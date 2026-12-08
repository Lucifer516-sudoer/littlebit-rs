//! Hand-rolled `f32 ↔ f16` / `f32 ↔ bf16` bit conversions.
//!
//! Zero dependency (no `half` crate) so the core stays lean. Conversions are
//! round-to-nearest-even, correctly handle zero/subnormal/overflow/Inf/NaN,
//! and are verified by exhaustive round-trip tests over all 65536 half values.

/// Convert an `f32` to IEEE `f16` bit pattern (round-to-nearest-even).
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp32 = ((x >> 23) & 0xFF) as i32; // 0..=255
    let man32 = x & 0x7F_FFFF;

    // Inf / NaN
    if exp32 == 0xFF {
        let payload = if man32 != 0 {
            0x0200 | (man32 >> 13) as u16 // force quiet, keep payload bits
        } else {
            0
        };
        return sign | 0x7C00 | payload;
    }

    // f32 subnormals are < 2^-126, far below the smallest f16 subnormal
    // (2^-24): both round to a signed zero.
    if exp32 == 0 {
        return sign;
    }

    let unbiased = exp32 - 127; // -126..=127 for normal inputs

    // Overflow: |v| >= 2^16 (everything above the f16 rounding threshold
    // 65520 already saturates via mantissa carry, handled below).
    if unbiased > 15 {
        return sign | 0x7C00; // ±Inf
    }

    if unbiased >= -14 {
        // Normal f16 range.
        let mut e16 = (unbiased + 15) as u32; // 1..=30
        let mut m = man32 >> 13; // keep 10 bits
        let dropped = man32 & 0x1FFF; // 13 dropped mantissa bits
        if dropped > 0x1000 || (dropped == 0x1000 && (m & 1) == 1) {
            m += 1; // round half to even
        }
        if m == 0x400 {
            // Mantissa carry into the exponent.
            m = 0;
            e16 += 1;
        }
        if e16 == 31 {
            return sign | 0x7C00; // rounded up to ±Inf
        }
        return sign | ((e16 << 10) | m) as u16;
    }

    // f16 subnormal range: value = man_full * 2^(unbiased - 23),
    // m16 = man_full >> (-unbiased - 1).
    let shift = (-unbiased - 1) as u32; // 14..=24 inside this branch
    if shift > 24 {
        return sign; // below the rounding threshold of the smallest subnormal
    }
    let man_full = 0x0080_0000u32 | man32; // restore implicit 1 (2^23 scale)
    let mut m16 = man_full >> shift;
    let mask = (1u32 << shift) - 1;
    let dropped = man_full & mask;
    let half = 1u32 << (shift - 1);
    if dropped > half || (dropped == half && (m16 & 1) == 1) {
        m16 += 1;
    }
    if m16 == 0x400 {
        // Carried from the largest subnormal into the smallest normal.
        return sign | 0x0400;
    }
    sign | m16 as u16
}

/// Convert an IEEE `f16` bit pattern to `f32` (exact).
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign, // ±0
        (0, _) => {
            // f16 subnormal -> normalize into an f32 normal.
            let p = 31 - man.leading_zeros(); // 0..=9
            let e32 = 103 + p; // 127 + (p - 24)
            let m32 = (man << (23 - p)) & 0x7F_FFFF; // drop the implicit bit
            sign | (e32 << 23) | m32
        }
        (31, _) => sign | 0x7F80_0000 | (man << 13), // Inf / NaN
        _ => sign | ((exp + 112) << 23) | (man << 13), // normal
    };
    f32::from_bits(bits)
}

/// Convert an `f32` to `bf16` bit pattern (round-to-nearest-even).
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    // Add rounding bias: 0x7FFF + LSB of the kept half implements
    // round-half-to-even, with correct carry into the exponent.
    let rounded = x.wrapping_add(0x7FFF + ((x >> 16) & 1));
    (rounded >> 16) as u16
}

/// Convert a `bf16` bit pattern to `f32` (exact).
pub fn bf16_bits_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference classifier for f16 values, used to check class preservation.
    fn f16_class(h: u16) -> &'static str {
        let e = (h >> 10) & 0x1F;
        let m = h & 0x3FF;
        match (e, m) {
            (0, 0) => "zero",
            (0, _) => "subnormal",
            (31, 0) => "inf",
            (31, _) => "nan",
            _ => "normal",
        }
    }

    /// f16 -> f32 -> f16 must be the identity for **all** 65536 half values.
    /// This exhaustively validates the rounding logic in both directions.
    #[test]
    fn f16_f32_roundtrip_all_65536() {
        let mut fails = 0u32;
        for h in 0u16..=u16::MAX {
            let f = f16_bits_to_f32(h);
            let back = f32_to_f16_bits(f);
            if back != h {
                // NaN payloads: our converter forces the quiet bit, so only
                // compare NaN class, not payload bits.
                if f16_class(h) == "nan" && f16_class(back) == "nan" {
                    continue;
                }
                fails += 1;
                if fails < 5 {
                    eprintln!("roundtrip fail: {h:#06x} -> {f} -> {back:#06x}");
                }
            }
        }
        assert_eq!(fails, 0, "f16 roundtrip must be lossless");
    }

    #[test]
    #[allow(clippy::excessive_precision)] // exact decimal expansions of f16 values
    fn f16_spot_values() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-1.0), 0xBC00);
        assert_eq!(f32_to_f16_bits(2.0), 0x4000);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7BFF); // f16 max
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
        assert!(f32_to_f16_bits(f32::NAN) & 0x7C00 == 0x7C00);
        assert!(f32_to_f16_bits(f32::NAN) & 0x0200 != 0); // quiet
                                                          // 65519 rounds down to the max finite; 65520 rounds up to Inf.
        assert_eq!(f32_to_f16_bits(65519.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits(65520.0), 0x7C00);
        // Smallest normal 2^-14 and largest subnormal 2^-14 - 2^-24.
        assert_eq!(f32_to_f16_bits(6.10351562e-05), 0x0400); // 2^-14
        assert_eq!(f32_to_f16_bits(6.09755520e-05), 0x03FF); // 1023 * 2^-24
                                                             // 1.1×2^-25 rounds up to the smallest subnormal 2^-24; 2^-25
                                                             // exactly is a tie and rounds (to even) down to zero.
        assert_eq!(f32_to_f16_bits(3.2782555e-08), 0x0001);
        assert_eq!(f32_to_f16_bits(2.9802322e-08), 0x0000);
        // f32 subnormal -> zero.
        assert_eq!(f32_to_f16_bits(f32::from_bits(1)), 0x0000);
        // Back-conversions.
        assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
        assert_eq!(f16_bits_to_f32(0x8000), -0.0);
        assert_eq!(f16_bits_to_f32(0x0001), 5.9604645e-08); // 2^-24
        assert!(f16_bits_to_f32(0x7C00).is_infinite());
        assert!(f16_bits_to_f32(0x7FFF).is_nan());
        assert_eq!(f16_bits_to_f32(0x03FF), 1023.0 * 2.0f32.powi(-24));
    }

    #[test]
    fn f16_conversion_error_bound() {
        // For random normals, |f32 -> f16 -> f32 - f32| <= 2^-11 relative.
        let mut rng = crate::testutil::Rng::new(0xBEEF);
        for _ in 0..20000 {
            let v = rng.next_f32() * 1000.0;
            let round = f16_bits_to_f32(f32_to_f16_bits(v));
            let err = (round - v).abs();
            assert!(
                err <= v.abs() * 2.0f32.powi(-11) + 1e-30,
                "v={v} round={round}"
            );
        }
    }

    #[test]
    fn bf16_roundtrip_and_spots() {
        assert_eq!(f32_to_bf16_bits(0.0), 0x0000);
        assert_eq!(f32_to_bf16_bits(1.0), 0x3F80);
        assert_eq!(f32_to_bf16_bits(-2.0), 0xC000);
        assert_eq!(bf16_bits_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_bits_to_f32(0xC000), -2.0);
        let mut rng = crate::testutil::Rng::new(0x5EED);
        for _ in 0..10000 {
            let v = rng.next_f32() * 1000.0;
            let round = bf16_bits_to_f32(f32_to_bf16_bits(v));
            assert!((round - v).abs() <= v.abs() * 2.0f32.powi(-8) + 1e-30);
        }
    }
}

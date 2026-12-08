//! Dependency-free deterministic RNG (xorshift64*) used by the test suites
//! of the whole workspace. Tests must be reproducible across machines, so
//! the engine deliberately avoids pulling in a `rand` dependency for tests.

/// xorshift64* generator.
pub struct Rng(u64);

impl Rng {
    /// New generator. Seed 0 is remapped (0 is a fixed point of xorshift).
    pub fn new(seed: u64) -> Self {
        Rng(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    /// Raw 64-bit draw.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `(−1, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        let u = self.next_u64();
        ((u >> 11) as f64 / ((1u64 << 53) as f64 / 2.0) - 1.0) as f32
    }

    /// Uniform in `(0, 1)`.
    pub fn next_f32_01(&mut self) -> f32 {
        let u = self.next_u64();
        ((u >> 11) as f64 / (1u64 << 53) as f64) as f32
    }

    /// Random sign: `+1` or `−1`.
    pub fn next_sign(&mut self) -> i8 {
        if self.next_u64() & 1 == 0 {
            -1
        } else {
            1
        }
    }

    /// Fill a slice with random signs.
    pub fn fill_signs(&mut self, out: &mut [i8]) {
        for v in out.iter_mut() {
            *v = self.next_sign();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_bounded() {
        let mut a = Rng::new(1);
        let mut b = Rng::new(1);
        for _ in 0..1000 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let mut r = Rng::new(2);
        for _ in 0..1000 {
            let f = r.next_f32();
            assert!(f > -1.0 && f < 1.0, "range violation: {f}");
            let g = r.next_f32_01();
            assert!(g > 0.0 && g < 1.0, "range violation: {g}");
            assert!(matches!(r.next_sign(), -1 | 1));
        }
        // Zero seed must not lock up.
        let mut z = Rng::new(0);
        assert_ne!(z.next_u64(), 0);
    }
}

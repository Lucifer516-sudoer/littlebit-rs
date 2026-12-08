//! Backend selection, runtime CPU feature detection, and the thread-pool
//! re-export shared by all parallel kernels.

#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;

// `Pool` itself lives in `littlebit-core` since Phase 3 so that
// `littlebit-format` (embeddings / lm_head matvecs) can share the exact same
// pool handle and `parallel` feature.
pub use littlebit_core::pool::Pool;

/// Execution backend for binary GEMV/GEMM.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Backend {
    /// Tier-1 scalar oracle (verification only).
    ScalarOracle,
    /// Tier-2 portable FP32-LUT (works everywhere).
    Lut4Portable,
    /// Tier-2 AVX2 `pshufb` int8-LUT kernel (x86_64, runtime-detected).
    Lut4Avx2,
    /// Tier-2 NEON `vqtbl1q_u8` int8-LUT kernel (aarch64).
    Lut4Neon,
}

impl Backend {
    /// True when the backend is a SIMD LUT tier.
    pub fn is_simd(self) -> bool {
        matches!(self, Backend::Lut4Avx2 | Backend::Lut4Neon)
    }
}

impl core::fmt::Display for Backend {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Backend::ScalarOracle => "scalar-oracle",
            Backend::Lut4Portable => "lut4-portable",
            Backend::Lut4Avx2 => "lut4-avx2",
            Backend::Lut4Neon => "lut4-neon",
        })
    }
}

/// Cached AVX2 capability probe (x86_64 only).
#[cfg(target_arch = "x86_64")]
pub fn avx2_available() -> bool {
    static AVX2: OnceLock<bool> = OnceLock::new();
    *AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

#[cfg(not(target_arch = "x86_64"))]
pub fn avx2_available() -> bool {
    false
}

/// Pick the best backend for this host.
pub fn detect_backend() -> Backend {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() {
            return Backend::Lut4Avx2;
        }
    }
    // NEON is baseline on aarch64.
    #[cfg(target_arch = "aarch64")]
    {
        return Backend::Lut4Neon;
    }
    #[allow(unreachable_code)]
    Backend::Lut4Portable
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_detection_is_sane() {
        let b = detect_backend();
        // On a host without AVX2/NEON we must at least get the portable tier.
        assert!(matches!(
            b,
            Backend::ScalarOracle | Backend::Lut4Portable | Backend::Lut4Avx2 | Backend::Lut4Neon
        ));
        if cfg!(target_arch = "x86_64") && avx2_available() {
            assert_eq!(b, Backend::Lut4Avx2);
        }
    }

    #[test]
    fn pool_constructs() {
        let p = Pool::new(2);
        assert!(p.n_threads() >= 1);
    }
}

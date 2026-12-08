//! Element data types understood by the engine.

/// Data type of a tensor stored in a `.lbit` file (or in memory).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32-bit IEEE floating point.
    F32,
    /// 16-bit IEEE half floating point.
    F16,
    /// 16-bit brain floating point.
    BF16,
    /// llama.cpp-style blocked int8 quantization: one `f16` scale per block of
    /// 32 elements, followed by 32 × `i8`. Used for `embed_tokens` / `lm_head`
    /// (FP16 embeddings dominate RAM at 0.1–0.55 bpp, so quantizing them is
    /// crucial).
    Q8_0,
    /// Single bit per element, LSB-first packed (`−1`/`+1` signs).
    Bit1,
}

/// Elements per `Q8_0` block.
pub const Q8_0_BLOCK: usize = 32;
/// Bytes per `Q8_0` block: `2` (f16 scale) + `32` (int8 deltas).
pub const Q8_0_BLOCK_BYTES: usize = 2 + 32;

impl DType {
    /// Fixed bytes per element, if the type has a constant element stride.
    /// Returns `None` for packed/blocked types (`Bit1`, `Q8_0`).
    pub const fn bytes_per_elem(self) -> Option<usize> {
        match self {
            DType::F32 => Some(4),
            DType::F16 | DType::BF16 => Some(2),
            DType::Bit1 | DType::Q8_0 => None,
        }
    }

    /// Exact byte size of a tensor with `n_elems` elements of this type.
    #[allow(clippy::manual_div_ceil)] // `usize::div_ceil` is not const-callable yet
    pub const fn bytes_for(self, n_elems: usize) -> usize {
        match self {
            DType::F32 => n_elems * 4,
            DType::F16 | DType::BF16 => n_elems * 2,
            DType::Bit1 => (n_elems + 7) / 8, // div_ceil, const-friendly
            DType::Q8_0 => ((n_elems + Q8_0_BLOCK - 1) / Q8_0_BLOCK) * Q8_0_BLOCK_BYTES,
        }
    }

    /// True when the element stride is not constant (packed or blocked).
    pub const fn is_packed(self) -> bool {
        matches!(self, DType::Bit1 | DType::Q8_0)
    }

    /// True for the scale-vector types (`h`, `l`, `g` are stored as these).
    pub const fn is_scale_type(self) -> bool {
        matches!(self, DType::F32 | DType::F16 | DType::BF16)
    }
}

impl core::fmt::Display for DType {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            DType::F32 => "F32",
            DType::F16 => "F16",
            DType::BF16 => "BF16",
            DType::Q8_0 => "Q8_0",
            DType::Bit1 => "BIT1",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_for_basics() {
        assert_eq!(DType::F32.bytes_for(10), 40);
        assert_eq!(DType::F16.bytes_for(10), 20);
        assert_eq!(DType::Bit1.bytes_for(8), 1);
        assert_eq!(DType::Bit1.bytes_for(9), 2);
        // 33 elements -> 2 blocks (34 bytes each): 4 bytes wasted tail.
        assert_eq!(DType::Q8_0.bytes_for(33), 2 * Q8_0_BLOCK_BYTES);
        assert_eq!(DType::Q8_0.bytes_for(32), Q8_0_BLOCK_BYTES);
    }
}

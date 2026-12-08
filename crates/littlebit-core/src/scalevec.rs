//! Scale vectors (`h`, `l`, `g`) stored as F32 / F16 / BF16.

use crate::dtype::DType;
use crate::fp::{bf16_bits_to_f32, f16_bits_to_f32};

/// An owned scale vector in one of the floating-point element types.
#[derive(Clone, Debug)]
pub enum ScaleVec {
    F32(Vec<f32>),
    F16(Vec<u16>),
    BF16(Vec<u16>),
}

impl ScaleVec {
    /// Wrap pre-existing `f32` data (no conversion).
    pub fn from_f32_slice(v: &[f32]) -> Self {
        ScaleVec::F32(v.to_vec())
    }

    /// Build from raw `f16` bit patterns (e.g. read straight out of a
    /// memory-mapped `.lbit` tensor).
    pub fn from_f16_bits(bits: &[u16]) -> Self {
        ScaleVec::F16(bits.to_vec())
    }

    /// Build from raw `bf16` bit patterns.
    pub fn from_bf16_bits(bits: &[u16]) -> Self {
        ScaleVec::BF16(bits.to_vec())
    }

    /// Store `v` as F16 (rounds each element).
    pub fn pack_f16(v: &[f32]) -> Self {
        ScaleVec::F16(v.iter().map(|&x| crate::fp::f32_to_f16_bits(x)).collect())
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            ScaleVec::F32(v) => v.len(),
            ScaleVec::F16(v) | ScaleVec::BF16(v) => v.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn dtype(&self) -> DType {
        match self {
            ScaleVec::F32(_) => DType::F32,
            ScaleVec::F16(_) => DType::F16,
            ScaleVec::BF16(_) => DType::BF16,
        }
    }

    /// Bytes actually occupied by the stored representation.
    pub fn stored_bytes(&self) -> usize {
        match self {
            ScaleVec::F32(v) => v.len() * 4,
            ScaleVec::F16(v) | ScaleVec::BF16(v) => v.len() * 2,
        }
    }

    /// Read element `i` as `f32` (converts half formats on the fly).
    #[inline]
    pub fn get(&self, i: usize) -> f32 {
        match self {
            ScaleVec::F32(v) => v[i],
            ScaleVec::F16(v) => f16_bits_to_f32(v[i]),
            ScaleVec::BF16(v) => bf16_bits_to_f32(v[i]),
        }
    }

    /// Materialize the whole vector as `f32` (one-shot conversion for
    /// bandwidth-critical consumers).
    pub fn to_f32_vec(&self) -> Vec<f32> {
        match self {
            ScaleVec::F32(v) => v.clone(),
            ScaleVec::F16(v) => v.iter().map(|&b| f16_bits_to_f32(b)).collect(),
            ScaleVec::BF16(v) => v.iter().map(|&b| bf16_bits_to_f32(b)).collect(),
        }
    }
}

/// Borrowed scale vector over raw storage — the zero-copy counterpart used by
/// the `.lbit` mmap loader. May point straight into memory-mapped file pages.
#[derive(Copy, Clone, Debug)]
pub enum ScaleVecView<'a> {
    F32(&'a [f32]),
    F16(&'a [u16]),
    BF16(&'a [u16]),
}

impl ScaleVecView<'_> {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            ScaleVecView::F32(v) => v.len(),
            ScaleVecView::F16(v) | ScaleVecView::BF16(v) => v.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn dtype(&self) -> DType {
        match self {
            ScaleVecView::F32(_) => DType::F32,
            ScaleVecView::F16(_) => DType::F16,
            ScaleVecView::BF16(_) => DType::BF16,
        }
    }

    /// Read element `i` as `f32` (converts half formats on the fly).
    #[inline]
    pub fn get(&self, i: usize) -> f32 {
        match self {
            ScaleVecView::F32(v) => v[i],
            ScaleVecView::F16(v) => f16_bits_to_f32(v[i]),
            ScaleVecView::BF16(v) => bf16_bits_to_f32(v[i]),
        }
    }

    /// Materialize the whole vector as `f32`.
    pub fn to_f32_vec(&self) -> Vec<f32> {
        match self {
            ScaleVecView::F32(v) => v.to_vec(),
            ScaleVecView::F16(v) => v.iter().map(|&b| f16_bits_to_f32(b)).collect(),
            ScaleVecView::BF16(v) => v.iter().map(|&b| bf16_bits_to_f32(b)).collect(),
        }
    }
}

impl<'a> From<&'a ScaleVec> for ScaleVecView<'a> {
    fn from(v: &'a ScaleVec) -> Self {
        match v {
            ScaleVec::F32(x) => ScaleVecView::F32(x),
            ScaleVec::F16(x) => ScaleVecView::F16(x),
            ScaleVec::BF16(x) => ScaleVecView::BF16(x),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalevec_roundtrips() {
        let vals = [0.25f32, -1.5, 3.0, 0.0, -0.0, 65504.0, 6.1e-5];
        let f16 = ScaleVec::pack_f16(&vals);
        for (i, &v) in vals.iter().enumerate() {
            let got = f16.get(i);
            assert!(
                (got - v).abs() <= v.abs() * 2.0f32.powi(-10) + 1e-20,
                "{got} vs {v}"
            );
        }
        assert_eq!(f16.dtype(), DType::F16);
        assert_eq!(f16.stored_bytes(), vals.len() * 2);
        let f32 = ScaleVec::from_f32_slice(&vals);
        assert_eq!(f32.get(2), 3.0);
        assert_eq!(f32.stored_bytes(), vals.len() * 4);
    }
}

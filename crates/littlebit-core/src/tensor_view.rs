//! A generic dtype-tagged view over raw tensor bytes (the building block the
//! `.lbit` mmap loader in `littlebit-format` hands to the engine).

use crate::dtype::DType;

/// Typed view over a flat byte buffer.
///
/// Shape is kept as a `Vec<usize>` for flexibility (the on-disk format owns
/// it); views are flat-indexed. Bounds are checked at construction so all
/// later element access can be branch-cheap.
#[derive(Clone, Debug)]
pub struct TensorView<'a> {
    dtype: DType,
    dims: Vec<usize>,
    data: &'a [u8],
}

impl<'a> TensorView<'a> {
    /// Checked constructor.
    ///
    /// # Errors
    /// Returns a string error when `data` is smaller than
    /// `dtype.bytes_for(prod(dims))`.
    pub fn new(dtype: DType, dims: Vec<usize>, data: &'a [u8]) -> Result<Self, String> {
        let n: usize = dims.iter().product();
        let want = dtype.bytes_for(n);
        if data.len() < want {
            return Err(format!(
                "tensor view too small: dtype {dtype} with {} elems needs {want} bytes, got {}",
                n,
                data.len()
            ));
        }
        Ok(Self { dtype, dims, data })
    }

    #[inline]
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    #[inline]
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }
    #[inline]
    pub fn n_elements(&self) -> usize {
        self.dims.iter().product()
    }

    /// Read scalar element `i` as `f32`. Supported for `F32`, `F16`, `BF16`;
    /// blocked/packed types (`Q8_0`, `Bit1`) require their dedicated
    /// accessors and will panic with a clear message.
    ///
    /// # Panics
    /// Panics for blocked dtypes or out-of-range index.
    pub fn f32_at(&self, i: usize) -> f32 {
        match self.dtype {
            DType::F32 => {
                let b = self.slice4(i);
                f32::from_bits(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
            DType::F16 => {
                let b = self.slice2(i);
                crate::fp::f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]]))
            }
            DType::BF16 => {
                let b = self.slice2(i);
                crate::fp::bf16_bits_to_f32(u16::from_le_bytes([b[0], b[1]]))
            }
            DType::Q8_0 | DType::Bit1 => {
                panic!("f32_at: use a dedicated accessor for {}", self.dtype)
            }
        }
    }

    fn slice2(&self, i: usize) -> &'a [u8] {
        let o = i * 2;
        assert!(o + 2 <= self.data.len(), "f32_at index {i} out of range");
        &self.data[o..o + 2]
    }

    fn slice4(&self, i: usize) -> &'a [u8] {
        let o = i * 4;
        assert!(o + 4 <= self.data.len(), "f32_at index {i} out of range");
        &self.data[o..o + 4]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_view_f32_f16() {
        let vals = [1.5f32, -2.25, 0.5];
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let t = TensorView::new(DType::F32, vec![3], &bytes).unwrap();
        assert_eq!(t.f32_at(0), 1.5);
        assert_eq!(t.f32_at(1), -2.25);

        let h: Vec<u16> = vals
            .iter()
            .map(|&v| crate::fp::f32_to_f16_bits(v))
            .collect();
        let hb: Vec<u8> = h.iter().flat_map(|x| x.to_le_bytes()).collect();
        let t = TensorView::new(DType::F16, vec![3], &hb).unwrap();
        assert!((t.f32_at(0) - 1.5).abs() < 1e-3);
        assert!((t.f32_at(2) - 0.5).abs() < 1e-3);

        let too_small = TensorView::new(DType::F32, vec![3], &bytes[..6]);
        assert!(too_small.is_err());
    }
}

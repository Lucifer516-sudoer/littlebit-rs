//! Row-major bit-packed matrices (`U_b`, `V_b^T` storage format).

use crate::bitpacking::{bits_to_bytes, extract_bit};

/// Owned row-major bit matrix: `rows × cols_bits` sign bits, LSB-first packed,
/// with a byte `stride` per row rounded up to a multiple of 8 (u64-aligned
/// row starts, required by the SIMD kernels).
#[derive(Clone, Debug)]
pub struct BitMatrix {
    data: Vec<u8>,
    rows: usize,
    cols_bits: usize,
    stride: usize,
}

impl BitMatrix {
    /// Create an all-zero matrix. `stride` is
    /// `round_up(bits_to_bytes(cols_bits), 8)`.
    pub fn new_zeroed(rows: usize, cols_bits: usize) -> Self {
        let stride = round_up_8(bits_to_bytes(cols_bits));
        let data = vec![0u8; stride * rows];
        Self {
            data,
            rows,
            cols_bits,
            stride,
        }
    }

    /// Build from logical `±1` signs laid out row-major with `rows_logical ×
    /// cols_logical`, allocating `rows_alloc × cols_alloc` (≥ logical) with
    /// zero padding in both dimensions. This is the constructor used when
    /// assembling a [`crate::LittleBitLayer`] from rank-r / width-padded
    /// factors.
    ///
    /// # Panics
    /// Panics on length/dimension mismatch.
    pub fn from_signs_padded(
        signs: &[i8],
        rows_logical: usize,
        rows_alloc: usize,
        cols_logical: usize,
        cols_alloc: usize,
    ) -> Self {
        assert_eq!(
            signs.len(),
            rows_logical * cols_logical,
            "signs must be rows_logical × cols_logical row-major"
        );
        assert!(rows_alloc >= rows_logical && cols_alloc >= cols_logical);
        let stride = round_up_8(bits_to_bytes(cols_alloc));
        let mut data = vec![0u8; stride * rows_alloc];
        for r in 0..rows_logical {
            let src = &signs[r * cols_logical..(r + 1) * cols_logical];
            let dst = &mut data[r * stride..r * stride + bits_to_bytes(cols_logical)];
            crate::bitpacking::pack_signs_row(dst, src);
        }
        Self {
            data,
            rows: rows_alloc,
            cols_bits: cols_alloc,
            stride,
        }
    }

    /// Build from an exactly-sized sign matrix.
    pub fn from_sign_rows(signs: &[i8], rows: usize, cols: usize) -> Self {
        Self::from_signs_padded(signs, rows, rows, cols, cols)
    }

    /// Borrow a zero-copy view.
    pub fn view(&self) -> BitMatrixView<'_> {
        // SAFETY-free path: construct via the checked constructor.
        BitMatrixView::new_unchecked(&self.data[..], self.rows, self.cols_bits, self.stride)
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }
    #[inline]
    pub fn cols_bits(&self) -> usize {
        self.cols_bits
    }
    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.data.len()
    }

    /// The packed bit storage, row-major with `stride` bytes per row. The
    /// `.lbit` writer serializes this slice verbatim.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Set logical bit `k` of `row` to `bit` (0 or 1).
    pub fn set_bit(&mut self, row: usize, k: usize, bit: u8) {
        assert!(row < self.rows && k < self.cols_bits);
        let b = &mut self.data[row * self.stride + (k >> 3)];
        if bit & 1 == 1 {
            *b |= crate::bitpacking::BIT_MASK[k & 7];
        } else {
            *b &= !crate::bitpacking::BIT_MASK[k & 7];
        }
    }

    /// Read logical bit `k` of `row` (LSB-first via right shift).
    pub fn bit(&self, row: usize, k: usize) -> u8 {
        assert!(row < self.rows && k < self.cols_bits);
        extract_bit(self.data[row * self.stride + (k >> 3)], (k & 7) as u32)
    }
}

fn round_up_8(n: usize) -> usize {
    (n + 7) & !7
}

/// Borrowed row-major bit matrix view. Cheap to pass around (`Copy`), safe,
/// bounds-checked, and mmap-friendly: it borrows a byte slice that may point
/// into a memory-mapped file region.
#[derive(Copy, Clone, Debug)]
pub struct BitMatrixView<'a> {
    data: &'a [u8],
    rows: usize,
    cols_bits: usize,
    stride: usize,
}

impl<'a> BitMatrixView<'a> {
    /// Checked constructor.
    ///
    /// # Panics
    /// Panics if `data` is smaller than `stride * rows` or if the stride
    /// cannot hold `cols_bits` bits.
    pub fn new(data: &'a [u8], rows: usize, cols_bits: usize, stride: usize) -> Self {
        assert!(stride >= bits_to_bytes(cols_bits), "stride too small");
        assert!(
            data.len() >= stride * rows,
            "data too small for rows × stride"
        );
        Self {
            data,
            rows,
            cols_bits,
            stride,
        }
    }

    /// Unchecked constructor used internally by [`BitMatrix::view`].
    pub(crate) fn new_unchecked(
        data: &'a [u8],
        rows: usize,
        cols_bits: usize,
        stride: usize,
    ) -> Self {
        Self {
            data,
            rows,
            cols_bits,
            stride,
        }
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }
    #[inline]
    pub fn cols_bits(&self) -> usize {
        self.cols_bits
    }
    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// The packed bytes of one row, zero-padded to `bits_to_bytes(cols_bits)`.
    #[inline]
    pub fn row_bytes(&self, row: usize) -> &'a [u8] {
        assert!(row < self.rows);
        let s = row * self.stride;
        &self.data[s..s + bits_to_bytes(self.cols_bits)]
    }

    /// Read logical bit `k` of `row` (LSB-first right shift).
    #[inline]
    pub fn bit(&self, row: usize, k: usize) -> u8 {
        assert!(row < self.rows && k < self.cols_bits);
        extract_bit(self.data[row * self.stride + (k >> 3)], (k & 7) as u32)
    }

    /// Sign of `(row, k)` as `f32` (`bit==1 → +1.0`, `bit==0 → −1.0`).
    #[inline]
    pub fn sign_f32(&self, row: usize, k: usize) -> f32 {
        crate::bitpacking::bit_to_sign_f32(self.bit(row, k))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_get_and_padding_semantics() {
        let mut m = BitMatrix::new_zeroed(3, 10); // stride 2 bytes
        m.set_bit(0, 0, 1);
        m.set_bit(1, 9, 1);
        m.set_bit(2, 7, 1);
        assert_eq!(m.bit(0, 0), 1);
        assert_eq!(m.bit(1, 9), 1);
        assert_eq!(m.bit(2, 7), 1);
        // Unset bits stay zero, including the tail nibble of the last byte.
        assert_eq!(m.bit(0, 1), 0);
        assert_eq!(m.bit(0, 9), 0);
        // view round-trips the same bits.
        let v = m.view();
        assert_eq!(v.rows(), 3);
        assert_eq!(v.cols_bits(), 10);
        assert_eq!(v.bit(1, 9), 1);
        assert_eq!(v.sign_f32(1, 9), 1.0);
        assert_eq!(v.sign_f32(1, 0), -1.0);
    }

    #[test]
    fn from_signs_padded_pads_both_dims() {
        // 2 logical rows of 3 bits each, allocated 4 rows × 8 bits.
        let signs: Vec<i8> = vec![1, -1, 1, -1, 1, -1];
        let m = BitMatrix::from_signs_padded(&signs, 2, 4, 3, 8);
        assert_eq!(m.rows(), 4);
        assert_eq!(m.cols_bits(), 8);
        assert_eq!(m.bit(0, 0), 1);
        assert_eq!(m.bit(0, 1), 0);
        assert_eq!(m.bit(1, 1), 1); // row 1 = [-1, 1, -1]
        assert_eq!(m.bit(1, 2), 0);
        // Padded row 2/3 all zero.
        assert_eq!((0..8).filter(|&k| m.bit(2, k) != 0).count(), 0);
        // Padded bits of row 0 (k in 3..8) all zero.
        assert_eq!((3..8).filter(|&k| m.bit(0, k) != 0).count(), 0);
    }
}

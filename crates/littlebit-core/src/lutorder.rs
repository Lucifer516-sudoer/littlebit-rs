//! Nibble-transposed ("LUT-order") bit matrix layout for T-MAC-style
//! `pshufb` / `vqtbl1q_u8` LUT-4 kernels.
//!
//! # Why a second layout?
//!
//! Row-major packing streams a single row's bits contiguously, which is ideal
//! for the scalar and portable FP32-LUT kernels. But a `pshufb` LUT lookup
//! needs **16 nibble indices for the *same* 4-bit weight group of 16
//! different rows** at once, because the 16-entry lookup table belongs to one
//! chunk (group of 4 columns) of the activation. Feeding it from row-major
//! storage would require a strided gather of one nibble per row.
//!
//! The LUT-order layout stores the matrix **chunk-major**: for chunk `c`
//! (columns `[4c, 4c+4)`), byte `j` holds the nibble of row `2j` in its low
//! half and the nibble of row `2j+1` in its high half. A 16-row × 1-chunk
//! index vector is then 8 *consecutive* bytes — one unaligned load — and one
//! `pshufb` performs 16 lookups at once.
//!
//! Size equals row-major storage (`rows × cols_bits / 8` bytes, modulo
//! stride padding): chunk `c`'s nibble `p` maps to row-major byte `c >> 1`,
//! nibble position `(c & 1) * 4` — the two layouts agree bit-for-bit.
//!
//! `littlebit-rs` keeps **row-major as the canonical tensor layout** (what
//! the `.lbit` format stores); LUT-order is a derived, load-time repack
//! performed once by [`repack_lut_order`].

use crate::bitmatrix::BitMatrixView;
use crate::bitpacking::bits_to_bytes;

/// Chunk stride alignment (bytes) so that 8-byte row-pair loads never straddle
/// allocation boundaries awkwardly and columns stay 32-byte spaced.
pub const LUT_ORDER_STRIDE_ALIGN: usize = 32;

/// Owned nibble-transposed bit matrix.
#[derive(Clone, Debug)]
pub struct LutOrderMatrix {
    data: Vec<u8>,
    rows: usize,   // logical rows
    chunks: usize, // cols_bits / 4
    stride: usize, // bytes per chunk column (>= ceil(rows/2), 32-aligned)
}

impl LutOrderMatrix {
    /// Borrow a zero-copy view.
    pub fn view(&self) -> LutOrderMatrixView<'_> {
        LutOrderMatrixView {
            data: &self.data[..],
            rows: self.rows,
            chunks: self.chunks,
            stride: self.stride,
        }
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }
    #[inline]
    pub fn chunks(&self) -> usize {
        self.chunks
    }
    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.data.len()
    }
}

/// Borrowed nibble-transposed view (mmap-friendly).
#[derive(Copy, Clone, Debug)]
pub struct LutOrderMatrixView<'a> {
    data: &'a [u8],
    rows: usize,
    chunks: usize,
    stride: usize,
}

impl<'a> LutOrderMatrixView<'a> {
    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }
    #[inline]
    pub fn chunks(&self) -> usize {
        self.chunks
    }
    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Nibble (4-bit pattern) of `row` at chunk `c`.
    ///
    /// The returned value `p` satisfies: bit `j` of `p` is the weight bit of
    /// column `4c + j` — i.e. it indexes a 16-entry LUT whose entry `p` is
    /// the signed sum `Σ_j (bit_j(p) ? +x_{4c+j} : −x_{4c+j})`.
    #[inline]
    pub fn nibble(&self, chunk: usize, row: usize) -> u8 {
        let byte = self.data[chunk * self.stride + (row >> 1)];
        (byte >> ((row & 1) * 4)) & 0x0F
    }

    /// 8 bytes starting at the row-pair offset of `pair_base = row >> 1`
    /// within chunk column `chunk`; covers nibbles of rows
    /// `2*pair_base .. 2*pair_base + 16`.
    ///
    /// The allocation includes an 8-byte zero tail so this window is always
    /// in-bounds, even for the final row pair of the final chunk.
    #[inline]
    pub fn pair_ptr(&self, chunk: usize, pair: usize) -> &'a [u8] {
        let off = chunk * self.stride + pair;
        &self.data[off..off + 8]
    }
}

/// Repack a row-major bit matrix into nibble-transposed LUT order.
///
/// # Panics
/// Panics if `cols_bits` is not a multiple of 4.
pub fn repack_lut_order(rm: &BitMatrixView<'_>) -> LutOrderMatrix {
    assert!(
        rm.cols_bits() % 4 == 0,
        "LUT order requires cols_bits % 4 == 0"
    );
    let chunks = rm.cols_bits() / 4;
    let pairs = rm.rows().div_ceil(2);
    let stride = pairs.div_ceil(LUT_ORDER_STRIDE_ALIGN) * LUT_ORDER_STRIDE_ALIGN;
    // +8 byte zero tail keeps all 8-byte row-pair windows in-bounds.
    let mut data = vec![0u8; chunks * stride + 8];

    let row_bytes = bits_to_bytes(rm.cols_bits());
    for c in 0..chunks {
        let half = c >> 1;
        let shift = ((c & 1) * 4) as u32;
        for j in 0..pairs {
            let r0 = 2 * j;
            let r1 = 2 * j + 1;
            let b0 = rm.row_bytes(r0)[half];
            let b1 = if r1 < rm.rows() {
                rm.row_bytes(r1)[half]
            } else {
                0
            };
            let lo = (b0 >> shift) & 0x0F;
            let hi = (b1 >> shift) & 0x0F;
            data[c * stride + j] = lo | (hi << 4);
        }
        let _ = row_bytes; // (row_bytes already bounds-checked via row_bytes())
    }

    LutOrderMatrix {
        data,
        rows: rm.rows(),
        chunks,
        stride,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitmatrix::BitMatrix;
    use crate::testutil::Rng;

    fn check_repack(rows: usize, cols: usize, seed: u64) {
        let mut rng = Rng::new(seed);
        let signs: Vec<i8> = (0..rows * cols).map(|_| rng.next_sign()).collect();
        let m = BitMatrix::from_sign_rows(&signs, rows, cols);
        let v = m.view();
        let lut = repack_lut_order(&v);
        let lv = lut.view();
        assert_eq!(lv.chunks(), cols / 4);
        // Every nibble must reproduce the exact 4-bit column pattern.
        for c in 0..lv.chunks() {
            for row in 0..rows {
                let nib = lv.nibble(c, row);
                let expected: u8 = (0..4)
                    .map(|j| v.bit(row, 4 * c + j) << j) // reconstruct LSB-first
                    .sum();
                assert_eq!(nib, expected, "rows={rows} cols={cols} c={c} row={row}");
            }
        }
    }

    #[test]
    fn repack_matches_rowmajor() {
        check_repack(8, 64, 1);
        check_repack(17, 128, 2); // odd rows, exercises pair padding
        check_repack(64, 256, 3);
        check_repack(33, 68, 4); // odd rows, cols % 64 != 0 but % 4 == 0
        check_repack(1, 64, 5);
    }

    #[test]
    fn pair_windows_in_bounds() {
        let signs: Vec<i8> = (0..17 * 64)
            .map(|i| if i % 3 == 0 { 1 } else { -1 })
            .collect();
        let m = BitMatrix::from_sign_rows(&signs, 17, 64);
        let lut = repack_lut_order(&m.view());
        let lv = lut.view();
        let pairs = 17usize.div_ceil(2);
        for c in 0..lv.chunks() {
            for pair in 0..pairs {
                assert_eq!(lv.pair_ptr(c, pair).len(), 8);
            }
        }
        // Padded row 17 (beyond logical rows) must yield zero nibbles.
        for c in 0..lv.chunks() {
            assert_eq!(lv.nibble(c, 17), 0);
        }
    }
}

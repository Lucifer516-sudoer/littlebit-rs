//! `Q8_0` block quantization for `embed_tokens` / `lm_head` (and any other
//! dense tensor worth compressing): blocks of 32 elements, one `f16` scale +
//! 32 × `i8` deltas per block — llama.cpp layout, 8.5 bits per element
//! instead of 16 (FP16 embeddings otherwise dominate RAM at 0.1–0.55 bpp).
//!
//! Math (per 32-element block `x`):
//!
//! ```text
//! d   = amax(|x|) / 127          (0 → zero block)
//! d16 = f16(d)                   stored scale
//! q_i = round(x_i / d) clamp ±127
//! x̂_i = d16 · q_i
//! ```
//!
//! Error bound per element: `|x̂ − x| ≤ d/2 + 127 · ulp_f16(d)/2 ≤
//! 0.5625 · d`, i.e. `≤ 0.0045 · amax` of the block (f16 scale rounding is
//! what pushes past the pure `d/2`).

use littlebit_core::fp::{f16_bits_to_f32, f32_to_f16_bits};
use littlebit_core::pool::Pool;
use littlebit_core::{Q8_0_BLOCK, Q8_0_BLOCK_BYTES};

/// Quantize `src` (any length) into freshly allocated `Q8_0` bytes; the
/// final partial block is zero-padded.
pub fn quantize_q8_0(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks_for(src.len()) * Q8_0_BLOCK_BYTES);
    quantize_into(src, &mut out);
    out
}

/// Number of complete 34-byte blocks needed for `n` elements.
pub fn blocks_for(n: usize) -> usize {
    n.div_ceil(Q8_0_BLOCK)
}

/// Quantize a row-major `rows × cols` matrix: every row is padded to whole
/// blocks, matching the on-disk layout ([`Q8TensorView`]).
pub fn quantize_matrix(src: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(src.len(), rows * cols, "src must be rows × cols");
    let mut out = Vec::with_capacity(rows * blocks_for(cols) * Q8_0_BLOCK_BYTES);
    for i in 0..rows {
        quantize_into(&src[i * cols..(i + 1) * cols], &mut out);
    }
    out
}

/// Quantize `src`, appending the block bytes to `out`.
pub fn quantize_into(src: &[f32], out: &mut Vec<u8>) {
    for c0 in (0..src.len()).step_by(Q8_0_BLOCK) {
        let c1 = (c0 + Q8_0_BLOCK).min(src.len());
        quantize_block(&src[c0..c1], out);
    }
}

fn quantize_block(x: &[f32], out: &mut Vec<u8>) {
    debug_assert!(!x.is_empty() && x.len() <= Q8_0_BLOCK);
    let mut amax = 0.0f32;
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
        }
    }
    let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
    let d16 = f32_to_f16_bits(d);
    out.extend_from_slice(&d16.to_le_bytes());
    let n_pad = Q8_0_BLOCK - x.len();
    for &v in x {
        // Quantize with the f32 `d` (matching llama.cpp) — dequant uses the
        // stored f16 value; the error bound above covers the difference.
        let q = if d > 0.0 { (v / d).round().clamp(-127.0, 127.0) } else { 0.0 };
        out.push(q as i8 as u8);
    }
    for _ in 0..n_pad {
        out.push(0);
    }
}

/// Dequantize one block into `dst` (length = number of valid elements ≤ 32).
pub fn dequant_block(scale_bits: u16, qs: &[i8], dst: &mut [f32]) {
    let d = f16_bits_to_f32(scale_bits);
    for (o, &q) in dst.iter_mut().zip(qs.iter()) {
        *o = d * q as f32;
    }
}

/// Zero-copy view over a stored `Q8_0` tensor (`rows × cols`, row-major
/// blocks along the contiguous/last dimension).
#[derive(Copy, Clone, Debug)]
pub struct Q8TensorView<'a> {
    data: &'a [u8],
    rows: usize,
    cols: usize,
    /// Complete blocks per row (ceil(cols/32)).
    block_cols: usize,
}

impl<'a> Q8TensorView<'a> {
    /// Checked constructor over `data`.
    ///
    /// # Errors
    /// String error when `data` is smaller than
    /// `rows × ceil(cols/32) × 34` bytes.
    pub fn new(data: &'a [u8], rows: usize, cols: usize) -> Result<Self, String> {
        if rows == 0 || cols == 0 {
            return Err("Q8 tensor must be 2-D with nonzero dims".to_string());
        }
        let block_cols = blocks_for(cols);
        let want = rows * block_cols * Q8_0_BLOCK_BYTES;
        if data.len() < want {
            return Err(format!(
                "Q8 view needs {want} bytes for {rows}×{cols}, data has {}",
                data.len()
            ));
        }
        Ok(Self {
            data,
            rows,
            cols,
            block_cols,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    pub fn block_cols(&self) -> usize {
        self.block_cols
    }
    pub fn byte_len(&self) -> usize {
        self.rows * self.block_cols * Q8_0_BLOCK_BYTES
    }

    /// Block `b` of row `i`: `(f16 scale bits, 32 quantized deltas)`.
    #[inline]
    pub fn block(&self, i: usize, b: usize) -> (u16, &'a [i8]) {
        let off = (i * self.block_cols + b) * Q8_0_BLOCK_BYTES;
        let scale = u16::from_le_bytes([self.data[off], self.data[off + 1]]);
        let qs = &self.data[off + 2..off + Q8_0_BLOCK_BYTES];
        (scale, crate::bytes::bytes_as_i8(qs))
    }

    /// Dequantize row `i` into `dst` (length == `cols`).
    pub fn dequant_row(&self, i: usize, dst: &mut [f32]) {
        assert_eq!(dst.len(), self.cols, "dst must have cols entries");
        let mut j = 0usize;
        for b in 0..self.block_cols {
            let (scale, qs) = self.block(i, b);
            let take = (self.cols - j).min(Q8_0_BLOCK);
            dequant_block(scale, &qs[..take], &mut dst[j..j + take]);
            j += take;
        }
    }

    /// Element `(i, j)` as `f32`.
    pub fn get(&self, i: usize, j: usize) -> f32 {
        let b = j / Q8_0_BLOCK;
        let (scale, qs) = self.block(i, b);
        f16_bits_to_f32(scale) * qs[j % Q8_0_BLOCK] as f32
    }

    /// `out[i] = Σ_j A[i,j] · x[j]` (assigns `out`; block-fused).
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols, "x.len must equal cols");
        assert_eq!(out.len(), self.rows, "out.len must equal rows");
        for i in 0..self.rows {
            let mut acc = 0.0f32;
            let mut j = 0usize;
            for b in 0..self.block_cols {
                let (scale, qs) = self.block(i, b);
                let d = f16_bits_to_f32(scale);
                let take = (self.cols - j).min(Q8_0_BLOCK);
                for t in 0..take {
                    acc += d * qs[t] as f32 * x[j + t];
                }
                j += take;
            }
            out[i] = acc;
        }
    }

    /// Row-parallel [`Self::matvec`]: each pool task owns a disjoint slice of
    /// `out`. This is the `lm_head` path for 128k–152k vocab projections —
    /// without it the head matvec bottlenecks single-token decode. With
    /// `pool: None` (or the `parallel` feature off) it is exactly
    /// [`Self::matvec`].
    ///
    /// `pool` is only read when the `parallel` feature is on.
    #[allow(unused_variables)] // `pool` unused without the `parallel` feature
    pub fn matvec_par(&self, x: &[f32], out: &mut [f32], pool: Option<&Pool>) {
        #[cfg(feature = "parallel")]
        if let Some(p) = pool {
            use rayon::prelude::*;
            const ROW_CHUNK: usize = 64;
            p.install(|| {
                out.par_chunks_mut(ROW_CHUNK)
                    .enumerate()
                    .for_each(|(c, chunk)| self.matvec_rows(x, c * ROW_CHUNK, chunk));
            });
            return;
        }
        self.matvec(x, out);
    }

    /// `out[row] = dot(A[row], x)` for `out.len()` rows starting at
    /// `row_start` (the parallel-task body of [`Self::matvec_par`]; only
    /// reachable with the `parallel` feature).
    #[cfg(feature = "parallel")]
    fn matvec_rows(&self, x: &[f32], row_start: usize, out: &mut [f32]) {
        assert!(row_start + out.len() <= self.rows, "row range out of bounds");
        for (i, o) in out.iter_mut().enumerate() {
            let row = row_start + i;
            let mut acc = 0.0f32;
            let mut j = 0usize;
            for b in 0..self.block_cols {
                let (scale, qs) = self.block(row, b);
                let d = f16_bits_to_f32(scale);
                let take = (self.cols - j).min(Q8_0_BLOCK);
                for t in 0..take {
                    acc += d * qs[t] as f32 * x[j + t];
                }
                j += take;
            }
            *o = acc;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use littlebit_core::testutil::Rng;

    #[test]
    fn quantize_dequant_error_bounds() {
        let mut rng = Rng::new(31);
        for _ in 0..200 {
            let x: Vec<f32> = (0..32).map(|_| rng.next_f32() * 3.0).collect();
            let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let bytes = quantize_q8_0(&x);
            assert_eq!(bytes.len(), Q8_0_BLOCK_BYTES);
            let scale = u16::from_le_bytes([bytes[0], bytes[1]]);
            let qs = crate::bytes::bytes_as_i8(&bytes[2..]);
            let mut back = vec![0.0f32; 32];
            dequant_block(scale, qs, &mut back);
            let d = f16_bits_to_f32(scale);
            for (a, b) in back.iter().zip(x.iter()) {
                let err = (a - b).abs();
                assert!(
                    err <= d * 0.5 + d * 127.0 * 2.0f32.powi(-11) + 1e-7,
                    "err {err} > bound d={d}"
                );
                assert!(err <= 0.0045 * amax + 1e-7, "err {err} vs amax {amax}");
            }
        }
    }

    #[test]
    fn zero_block_and_partial_tail() {
        let zeros = vec![0.0f32; 64];
        let b = quantize_q8_0(&zeros);
        assert!(b.iter().skip(2).all(|&v| v == 0));

        // 33 elements → 2 blocks, tail padded with zeros.
        let x: Vec<f32> = (0..33).map(|i| (i as f32 - 16.0) * 0.05).collect();
        let b = quantize_q8_0(&x);
        assert_eq!(b.len(), 2 * Q8_0_BLOCK_BYTES);
        let v = Q8TensorView::new(&b, 1, 33).unwrap();
        let mut row = vec![0.0f32; 33];
        v.dequant_row(0, &mut row);
        let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        // Theory: |x̂ − x| ≤ d/2 (rounding) + 127·ulp_f16(d)/2 (scale storage).
        let bound = d * (0.5 + 127.0 * 2.0f32.powi(-11)) + 1e-7;
        for (a, orig) in row.iter().zip(x.iter()) {
            assert!((a - orig).abs() <= bound, "{a} vs {orig} (bound {bound})");
        }
        // Element accessor agrees with the row dequant.
        assert_eq!(v.get(0, 5), row[5]);
        assert_eq!(v.get(0, 32), row[32]);
    }

    #[test]
    fn matvec_matches_dense_dequant() {
        let mut rng = Rng::new(32);
        let (rows, cols) = (9usize, 96usize);
        let a: Vec<f32> = (0..rows * cols).map(|_| rng.next_f32()).collect();
        let bytes = quantize_q8_0(&a);
        let v = Q8TensorView::new(&bytes, rows, cols).unwrap();
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();

        let mut out = vec![0.0f32; rows];
        v.matvec(&x, &mut out);

        // Dense reference: dequant fully, dot in f64.
        for i in 0..rows {
            let mut row = vec![0.0f32; cols];
            v.dequant_row(i, &mut row);
            let want: f64 = row
                .iter()
                .zip(x.iter())
                .map(|(w, &xi)| *w as f64 * xi as f64)
                .sum();
            let diff = (out[i] as f64 - want).abs();
            let scale = want.abs().max(1e-6);
            assert!(
                diff / scale < 1e-4,
                "row {i}: out={} want={} diff={diff}",
                out[i],
                want
            );
        }
    }

    #[test]
    fn constructor_validates() {
        assert!(Q8TensorView::new(&[0u8; 10], 0, 5).is_err());
        assert!(Q8TensorView::new(&[0u8; 10], 1, 0).is_err());
        // 1×32 needs 34 bytes.
        assert!(Q8TensorView::new(&[0u8; 33], 1, 32).is_err());
        assert!(Q8TensorView::new(&[0u8; 34], 1, 32).is_ok());
    }

    #[test]
    fn parallel_matvec_matches_serial() {
        let mut rng = littlebit_core::testutil::Rng::new(77);
        let (rows, cols) = (300usize, 96usize); // 300 rows → 64-row chunks
        let a: Vec<f32> = (0..rows * cols).map(|_| rng.next_f32()).collect();
        let bytes = quantize_q8_0(&a);
        let v = Q8TensorView::new(&bytes, rows, cols).unwrap();
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();

        let mut serial = vec![0.0f32; rows];
        v.matvec(&x, &mut serial);

        // Parallel with a real pool, then with None (degrades to serial).
        let pool = littlebit_core::pool::Pool::new(2);
        let mut par = vec![0.0f32; rows];
        v.matvec_par(&x, &mut par, Some(&pool));
        assert_eq!(par, serial, "pool path must be bit-identical to serial");

        let mut plain = vec![0.0f32; rows];
        v.matvec_par(&x, &mut plain, None);
        assert_eq!(plain, serial, "no-pool path must be bit-identical to serial");
    }
}

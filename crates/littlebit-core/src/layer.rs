//! The exact [`LittleBitLayer`] data structure: `P` parallel binary
//! low-rank paths of `(h, u_b, l, v_b_t, g)`.
//!
//! Every path `p` computes, right-to-left, *without* materializing the dense
//! product:
//!
//! ```text
//! x_scaled[j] = x[j] · g[j]                     (j < d_in)
//! z[k]        = Σ_j V_b_T[k,j] · x_scaled[j]    (k < r_padded)
//! z[k]       *= l[k]
//! y_raw[i]    = Σ_k U_b[i,k] · z[k]             (i < d_out)
//! y[i]       += y_raw[i] · h[i]
//! ```
//!
//! Padded regions are exact zeros by construction (see
//! [`LittleBitLayer::validate`]), so padded bits contribute strictly zero
//! while eliminating scalar tail loops in SIMD kernels.

use crate::bitmatrix::{BitMatrix, BitMatrixView};
use crate::bitpacking::pad_to_64;
use crate::scalevec::{ScaleVec, ScaleVecView};

/// One binary low-rank path.
#[derive(Clone, Debug)]
pub struct LittleBitPath {
    /// Output row scales `h ∈ R^{d_out}` (h.p. FP16/FP32).
    pub h: ScaleVec,
    /// Binary matrix `U_b ∈ {±1}^{d_out × r_padded}`, row-major bit-packed.
    pub u_b: BitMatrix,
    /// Merged central latent scales `l = l_u ⊙ l_v ∈ R^{r_padded}`; entries
    /// `l[r..r_padded]` are exactly `0.0`.
    pub l: ScaleVec,
    /// Binary matrix `V_b^T`, stored as `r_padded × d_in_padded` bit-packed
    /// rows so each latent coordinate `k` is one contiguous dot product.
    /// Rows `r..r_padded` are all-zero.
    pub v_b_t: BitMatrix,
    /// Input column scales `g ∈ R^{d_in_padded}`; entries `g[d_in..]` are
    /// exactly `0.0`.
    pub g: ScaleVec,
}

impl LittleBitPath {
    #[inline]
    pub fn h_at(&self, i: usize) -> f32 {
        self.h.get(i)
    }
    #[inline]
    pub fn l_at(&self, k: usize) -> f32 {
        self.l.get(k)
    }
    #[inline]
    pub fn g_at(&self, j: usize) -> f32 {
        self.g.get(j)
    }

    pub fn u_view(&self) -> BitMatrixView<'_> {
        self.u_b.view()
    }
    pub fn v_view(&self) -> BitMatrixView<'_> {
        self.v_b_t.view()
    }
}

/// Builder-time description of one path, in logical (unpadded) dimensions.
#[derive(Clone, Copy)]
pub struct PathSpec<'a> {
    /// `h`, length `d_out`.
    pub h: &'a [f32],
    /// `U_b` signs, `d_out × r` row-major.
    pub u_signs: &'a [i8],
    /// `l` (already merged `l_u ⊙ l_v`), length `r`.
    pub l: &'a [f32],
    /// `V_b` signs, `r × d_in` row-major (row = latent coordinate `k`,
    /// column = input dim `j`); this equals `V_b^T` directly.
    pub v_signs: &'a [i8],
    /// `g`, length `d_in`.
    pub g: &'a [f32],
}

/// A quantized linear layer: `P ≥ 1` paths summing to `Ŵ ≈ W`.
#[derive(Clone, Debug)]
pub struct LittleBitLayer {
    /// Logical input width.
    pub d_in: usize,
    /// `d_in` padded to a multiple of 64.
    pub d_in_padded: usize,
    /// Output width (row count of `U_b`).
    pub d_out: usize,
    /// Logical latent rank.
    pub r: usize,
    /// `r` padded to a multiple of 64.
    pub r_padded: usize,
    /// The `P` parallel paths (`P = 2` for standard LittleBit-2: `pri`+`res`).
    pub paths: Vec<LittleBitPath>,
}

impl LittleBitLayer {
    /// Assemble a layer from logical-dimension path specs, applying all
    /// padding invariants: rank → `r_padded` (multiple of 64), `d_in` →
    /// `d_in_padded`, zero bits in padded `U_b` columns and padded `V_b^T`
    /// rows, `l` and `g` zero-padded.
    ///
    /// # Panics
    /// Panics on dimension mismatch or empty path list.
    pub fn from_path_specs(d_in: usize, d_out: usize, r: usize, specs: &[PathSpec<'_>]) -> Self {
        assert!(d_in >= 1 && d_out >= 1 && r >= 1, "degenerate layer shape");
        assert!(!specs.is_empty(), "at least one path required");
        let d_in_padded = pad_to_64(d_in);
        let r_padded = pad_to_64(r);
        let paths = specs
            .iter()
            .map(|s| {
                assert_eq!(s.h.len(), d_out, "h.len must equal d_out");
                assert_eq!(s.u_signs.len(), d_out * r, "u_signs must be d_out × r");
                assert_eq!(s.l.len(), r, "l.len must equal r");
                assert_eq!(s.v_signs.len(), r * d_in, "v_signs must be r × d_in");
                assert_eq!(s.g.len(), d_in, "g.len must equal d_in");
                let mut l = s.l.to_vec();
                l.resize(r_padded, 0.0);
                let mut g = s.g.to_vec();
                g.resize(d_in_padded, 0.0);
                LittleBitPath {
                    h: ScaleVec::from_f32_slice(s.h),
                    u_b: BitMatrix::from_signs_padded(s.u_signs, d_out, d_out, r, r_padded),
                    l: ScaleVec::from_f32_slice(&l),
                    v_b_t: BitMatrix::from_signs_padded(s.v_signs, r, r_padded, d_in, d_in_padded),
                    g: ScaleVec::from_f32_slice(&g),
                }
            })
            .collect();
        let layer = Self {
            d_in,
            d_in_padded,
            d_out,
            r,
            r_padded,
            paths,
        };
        if let Err(msg) = layer.validate() {
            panic!("assembled layer violates invariants: {msg}");
        }
        layer
    }

    /// Number of parallel paths `P`.
    pub fn num_paths(&self) -> usize {
        self.paths.len()
    }

    /// Total bytes held by this layer's tensors (weights + scales).
    pub fn memory_bytes(&self) -> usize {
        self.paths
            .iter()
            .map(|p| {
                p.u_b.byte_len()
                    + p.v_b_t.byte_len()
                    + p.h.stored_bytes()
                    + p.l.stored_bytes()
                    + p.g.stored_bytes()
            })
            .sum()
    }

    /// Effective bits per *original* parameter against the dense `d_out ×
    /// d_in` matrix this layer replaces.
    pub fn effective_bpp(&self) -> f64 {
        (self.memory_bytes() * 8) as f64 / (self.d_out * self.d_in) as f64
    }

    /// Borrow a zero-copy view of every tensor in this layer. The view borrows
    /// the layer, so the kernel API (`eval_gemv` / `eval_gemm`) can execute
    /// directly over mmap-backed storage without duplicating any weights.
    pub fn view(&self) -> LittleBitLayerView<'_> {
        LittleBitLayerView {
            d_in: self.d_in,
            d_in_padded: self.d_in_padded,
            d_out: self.d_out,
            paths: self
                .paths
                .iter()
                .map(|p| LittleBitPathView {
                    h: ScaleVecView::from(&p.h),
                    u_b: p.u_b.view(),
                    l: ScaleVecView::from(&p.l),
                    v_b_t: p.v_b_t.view(),
                    g: ScaleVecView::from(&p.g),
                    r: self.r,
                    r_padded: self.r_padded,
                })
                .collect(),
        }
    }

    /// Verify every padding invariant (delegates to the view checker, which
    /// is the single source of truth shared with mmap-loaded layers).
    pub fn validate(&self) -> Result<(), String> {
        self.view().validate()
    }
}

/// Borrowed, zero-copy projection of one path. All tensors may point into
/// memory-mapped file pages; unlike [`LittleBitPath`] nothing is owned.
///
/// Note that `r` / `r_padded` are **per path**: the mmap loader supports
/// layers whose paths have different latent ranks (e.g. `r_pri ≠ r_res`).
#[derive(Copy, Clone, Debug)]
pub struct LittleBitPathView<'a> {
    /// Output row scales `h ∈ R^{d_out}`.
    pub h: ScaleVecView<'a>,
    /// Binary matrix `U_b ∈ {±1}^{d_out × r_padded}`.
    pub u_b: BitMatrixView<'a>,
    /// Merged central latent scales `l = l_u ⊙ l_v ∈ R^{r_padded}` (zero tail).
    pub l: ScaleVecView<'a>,
    /// Binary matrix `V_b^T` (`r_padded × d_in_padded` bit-packed rows).
    pub v_b_t: BitMatrixView<'a>,
    /// Input column scales `g ∈ R^{d_in_padded}` (zero tail).
    pub g: ScaleVecView<'a>,
    /// Logical latent rank of this path.
    pub r: usize,
    /// `r` padded to a multiple of 64.
    pub r_padded: usize,
}

impl LittleBitPathView<'_> {
    #[inline]
    pub fn h_at(&self, i: usize) -> f32 {
        self.h.get(i)
    }
    #[inline]
    pub fn l_at(&self, k: usize) -> f32 {
        self.l.get(k)
    }
    #[inline]
    pub fn g_at(&self, j: usize) -> f32 {
        self.g.get(j)
    }
}

/// Borrowed, zero-copy execution handle for a quantized linear layer —
/// exactly what [`crate::LittleBitLayer::view`] produces for owned layers and
/// what the `.lbit` mmap reader assembles directly from file pages.
#[derive(Clone, Debug)]
pub struct LittleBitLayerView<'a> {
    /// Logical input width.
    pub d_in: usize,
    /// `d_in` padded to a multiple of 64.
    pub d_in_padded: usize,
    /// Output width (row count of every `U_b`).
    pub d_out: usize,
    /// The `P` parallel paths.
    pub paths: Vec<LittleBitPathView<'a>>,
}

impl LittleBitLayerView<'_> {
    /// Number of parallel paths `P`.
    pub fn num_paths(&self) -> usize {
        self.paths.len()
    }

    /// Largest `r_padded` across paths (sizes the latent scratch `z`).
    pub fn max_r_padded(&self) -> usize {
        self.paths.iter().map(|p| p.r_padded).max().unwrap_or(0)
    }

    /// Verify every padding invariant (per path, since ranks may differ).
    pub fn validate(&self) -> Result<(), String> {
        if self.d_in_padded % 64 != 0 {
            return Err(format!("bad d_in_padded {}", self.d_in_padded));
        }
        if self.paths.is_empty() {
            return Err("layer view has no paths".to_string());
        }
        for (pi, p) in self.paths.iter().enumerate() {
            if p.r_padded % 64 != 0 || p.r_padded < p.r {
                return Err(format!(
                    "path {pi}: bad r_padded {} for r {}",
                    p.r_padded, p.r
                ));
            }
            if p.u_b.rows() != self.d_out || p.u_b.cols_bits() != p.r_padded {
                return Err(format!(
                    "path {pi}: U_b is {} × {}, expected {} × {}",
                    p.u_b.rows(),
                    p.u_b.cols_bits(),
                    self.d_out,
                    p.r_padded
                ));
            }
            if p.v_b_t.rows() != p.r_padded || p.v_b_t.cols_bits() != self.d_in_padded {
                return Err(format!(
                    "path {pi}: V_b^T is {} × {}, expected {} × {}",
                    p.v_b_t.rows(),
                    p.v_b_t.cols_bits(),
                    p.r_padded,
                    self.d_in_padded
                ));
            }
            if p.h.len() != self.d_out {
                return Err(format!("path {pi}: h.len {}", p.h.len()));
            }
            if p.l.len() != p.r_padded {
                return Err(format!("path {pi}: l.len {}", p.l.len()));
            }
            if p.g.len() != self.d_in_padded {
                return Err(format!("path {pi}: g.len {}", p.g.len()));
            }
            // l zero padding.
            for k in p.r..p.r_padded {
                if p.l.get(k) != 0.0 {
                    return Err(format!("path {pi}: l[{k}] = {} must be 0.0", p.l.get(k)));
                }
            }
            // g zero padding.
            for j in self.d_in..self.d_in_padded {
                if p.g.get(j) != 0.0 {
                    return Err(format!("path {pi}: g[{j}] = {} must be 0.0", p.g.get(j)));
                }
            }
            // U_b padded columns must be zero bits.
            for row in 0..self.d_out {
                for k in p.r..p.r_padded {
                    if p.u_b.bit(row, k) != 0 {
                        return Err(format!(
                            "path {pi}: U_b[{row},{k}] must be a zero bit"
                        ));
                    }
                }
            }
            // V_b^T padded rows must be all-zero.
            for k in p.r..p.r_padded {
                for byte in p.v_b_t.row_bytes(k) {
                    if *byte != 0 {
                        return Err(format!("path {pi}: V_b^T row {k} must be all-zero"));
                    }
                }
            }
        }
        Ok(())
    }

    /// Total bytes held by this layer's tensors (weights + scales).
    pub fn memory_bytes(&self) -> usize {
        self.paths
            .iter()
            .map(|p| {
                p.u_b.rows() * p.u_b.stride()
                    + p.v_b_t.rows() * p.v_b_t.stride()
                    + p.h.len() * p.h.dtype().bytes_per_elem().unwrap()
                    + p.l.len() * p.l.dtype().bytes_per_elem().unwrap()
                    + p.g.len() * p.g.dtype().bytes_per_elem().unwrap()
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::Rng;

    // Structural tests live here; full end-to-end parity tests (dense
    // references + execution backends) live in littlebit-kernels.

    #[test]
    fn padding_invariants_hold() {
        let mut rng = Rng::new(7);
        let d_in = 100usize; // -> padded 128
        let d_out = 40usize;
        let r = 33usize; // -> padded 64
        let mk = |rng: &mut Rng| {
            let h: Vec<f32> = (0..d_out).map(|_| rng.next_f32_01() * 1.5).collect();
            let u: Vec<i8> = (0..d_out * r).map(|_| rng.next_sign()).collect();
            let l: Vec<f32> = (0..r).map(|_| rng.next_f32_01() * 0.02).collect();
            let v: Vec<i8> = (0..r * d_in).map(|_| rng.next_sign()).collect();
            let g: Vec<f32> = (0..d_in).map(|_| rng.next_f32_01() * 1.5).collect();
            (h, u, l, v, g)
        };
        let (h, u, l, v, g) = mk(&mut rng);
        let spec = PathSpec {
            h: &h,
            u_signs: &u,
            l: &l,
            v_signs: &v,
            g: &g,
        };
        let layer = LittleBitLayer::from_path_specs(d_in, d_out, r, &[spec]);
        assert_eq!(layer.d_in_padded, 128);
        assert_eq!(layer.r_padded, 64);
        assert!(layer.validate().is_ok());

        // Hand-computed memory: per path =
        //   U_b: d_out rows × r_padded bits, stride round_up(64/8=8 -> 8) = 8 B
        //        -> 40 × 8 = 320
        //   V_b^T: r_padded=64 rows × d_in_padded=128 bits, stride 16 B
        //        -> 64 × 16 = 1024
        //   h: 40 × 4 (F32), l: 64 × 4, g: 128 × 4 = 928
        // total = 320 + 1024 + 928 = 2272
        assert_eq!(layer.memory_bytes(), 2272);
        // bpp = 2272*8 / (40*100) = 4.544
        let bpp = layer.effective_bpp();
        assert!((bpp - 4.544).abs() < 1e-9, "bpp {bpp}");
    }

    #[test]
    fn validate_rejects_nonzero_pad() {
        let d_in = 64usize;
        let d_out = 8usize;
        let r = 64usize;
        let h = vec![1.0f32; d_out];
        let u = vec![1i8; d_out * r];
        let l = vec![0.5f32; r];
        let v = vec![1i8; r * d_in];
        let g = vec![1.0f32; d_in];
        let spec = PathSpec {
            h: &h,
            u_signs: &u,
            l: &l,
            v_signs: &v,
            g: &g,
        };
        let mut layer = LittleBitLayer::from_path_specs(d_in, d_out, r, &[spec]);
        // Corrupt one padded l entry (r_padded = 64 == r here, so instead
        // test d_in padding via g on a non-multiple-of-64 width).
        let _ = &mut layer;
        // Build a 33-wide layer (d_in_padded=64) and corrupt g[33].
        let d_in2 = 33;
        let g2 = vec![1.0f32; d_in2];
        let v2 = vec![1i8; r * d_in2];
        let spec2 = PathSpec {
            h: &h,
            u_signs: &u,
            l: &l,
            v_signs: &v2,
            g: &g2,
        };
        let mut layer2 = LittleBitLayer::from_path_specs(d_in2, d_out, r, &[spec2]);
        assert_eq!(layer2.d_in_padded, 64);
        let mut gg = vec![0.0f32; 64];
        gg[33] = 0.5; // must be 0.0
        layer2.paths[0].g = ScaleVec::from_f32_slice(&gg);
        let err = layer2.validate();
        assert!(err.is_err(), "must reject non-zero g padding: {err:?}");
    }

    #[test]
    #[should_panic(expected = "u_signs must be d_out × r")]
    fn from_specs_checks_lengths() {
        let h = [1.0f32; 4]; // d_out = 4: correct
        let u = [1i8; 10]; // d_out × r = 32: wrong on purpose
        let l = [0.5f32; 8];
        let v = [1i8; 8 * 16];
        let g = [1.0f32; 16];
        let spec = PathSpec {
            h: &h,
            u_signs: &u,
            l: &l,
            v_signs: &v,
            g: &g,
        };
        let _ = LittleBitLayer::from_path_specs(16, 4, 8, &[spec]);
    }
}

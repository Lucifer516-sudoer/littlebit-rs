//! Layer evaluation: glues the kernels to
//! [`littlebit_core::LittleBitLayerView`].
//!
//! The evaluation order is fixed by the spec (right-to-left, never
//! materializing `Ŵ`):
//!
//! ```text
//! x_scaled = g ⊙ x   →   z = V_b^T · x_scaled   →   z ← l ⊙ z
//! →   y_raw = U_b · z   →   out += h ⊙ y_raw        (accumulated over paths)
//! ```
//!
//! Layers are executed through borrowed views so the exact same code path
//! runs for owned layers ([`littlebit_core::layer::LittleBitLayer::view`]) and for layers loaded
//! zero-copy from a memory-mapped `.lbit` file — weights are never
//! duplicated. Per-path latent ranks may differ (e.g. `r_pri ≠ r_res`);
//! the scratch `z` buffer is sized to the largest `r_padded`.

use crate::dispatch::{Backend, Pool};
use crate::lut::{build_lut4_f32, build_lut4_i8, CHUNKS_PER_GROUP};
use littlebit_core::bitmatrix::BitMatrixView;
use littlebit_core::layer::LittleBitLayerView;
use littlebit_core::lutorder::{repack_lut_order, LutOrderMatrix, LutOrderMatrixView};

/// Backend + threading options for one evaluation.
#[derive(Clone, Copy)]
pub struct EvalOpts<'a> {
    /// Kernel tier (see [`crate::dispatch::detect_backend`]).
    pub backend: Backend,
    /// Optional thread pool for row-parallel kernels.
    pub pool: Option<&'a Pool>,
}

impl Default for EvalOpts<'_> {
    fn default() -> Self {
        Self {
            backend: crate::dispatch::detect_backend(),
            pool: None,
        }
    }
}

/// Pre-allocated buffers for the whole decode loop, sized once from the layer
/// dimensions and reused for every token — the zero-allocation hot path.
/// All fields are public so engine integrations can inspect/probe them.
pub struct EvalScratch {
    /// `x_scaled = g ⊙ x` (+ zero padding to `d_in_padded`).
    pub x_scaled: Vec<f32>,
    /// Latent vector `z` (per-path prefix; sized to `max_r_padded`).
    pub z: Vec<f32>,
    /// Per-path raw output `y_raw = U_b · (l ⊙ z)`.
    pub y_raw: Vec<f32>,
    /// FP32 LUT tables over `x_scaled` (portable backend, V side).
    pub lut_v_f32: Vec<f32>,
    /// FP32 LUT tables over `z` (portable backend, U side).
    pub lut_u_f32: Vec<f32>,
    /// int8 LUT tables + per-group scales (SIMD backends, V side).
    pub lut_v_i8: Vec<i8>,
    pub lut_v_inv: Vec<f32>,
    /// int8 LUT tables + per-group scales (SIMD backends, U side).
    pub lut_u_i8: Vec<i8>,
    pub lut_u_inv: Vec<f32>,
}

impl EvalScratch {
    /// Size every buffer from the layer dimensions (all-zero initialized).
    pub fn new(layer: &LittleBitLayerView<'_>) -> Self {
        let chunks_v = layer.d_in_padded / 4;
        let chunks_u = layer.max_r_padded() / 4;
        Self {
            x_scaled: vec![0.0; layer.d_in_padded],
            z: vec![0.0; layer.max_r_padded()],
            y_raw: vec![0.0; layer.d_out],
            lut_v_f32: vec![0.0; chunks_v * 16],
            lut_u_f32: vec![0.0; chunks_u * 16],
            lut_v_i8: vec![0; chunks_v * 16],
            lut_v_inv: vec![0.0; chunks_v.div_ceil(CHUNKS_PER_GROUP)],
            lut_u_i8: vec![0; chunks_u * 16],
            lut_u_inv: vec![0.0; chunks_u.div_ceil(CHUNKS_PER_GROUP)],
        }
    }

    /// Size one scratch to serve **every** projection of a model: buffers
    /// sized to the largest `(d_in_padded, r_padded, d_out)` seen anywhere
    /// in the graph, then prefix-sliced per layer by [`eval_gemv`]. This is
    /// the `littlebit-models` allocation strategy — one reusable
    /// `EvalScratch` for the whole decode loop instead of one per
    /// projection.
    pub fn new_for_max(d_in_padded: usize, r_padded_max: usize, d_out_max: usize) -> Self {
        let chunks_v = d_in_padded / 4;
        let chunks_u = r_padded_max / 4;
        Self {
            x_scaled: vec![0.0; d_in_padded],
            z: vec![0.0; r_padded_max],
            y_raw: vec![0.0; d_out_max],
            lut_v_f32: vec![0.0; chunks_v * 16],
            lut_u_f32: vec![0.0; chunks_u * 16],
            lut_v_i8: vec![0; chunks_v * 16],
            lut_v_inv: vec![0.0; chunks_v.div_ceil(CHUNKS_PER_GROUP)],
            lut_u_i8: vec![0; chunks_u * 16],
            lut_u_inv: vec![0.0; chunks_u.div_ceil(CHUNKS_PER_GROUP)],
        }
    }

    /// Assert all buffer sizes **exactly** match the layer (the per-layer
    /// wiring check used by the Phase-1/2 tests).
    pub fn assert_sized(&self, layer: &LittleBitLayerView<'_>) {
        let chunks_v = layer.d_in_padded / 4;
        let chunks_u = layer.max_r_padded() / 4;
        assert_eq!(self.x_scaled.len(), layer.d_in_padded, "scratch x_scaled");
        assert_eq!(self.z.len(), layer.max_r_padded(), "scratch z");
        assert_eq!(self.y_raw.len(), layer.d_out, "scratch y_raw");
        assert_eq!(self.lut_v_f32.len(), chunks_v * 16, "scratch lut_v_f32");
        assert_eq!(self.lut_u_f32.len(), chunks_u * 16, "scratch lut_u_f32");
        assert_eq!(self.lut_v_i8.len(), chunks_v * 16, "scratch lut_v_i8");
        assert_eq!(
            self.lut_v_inv.len(),
            chunks_v.div_ceil(CHUNKS_PER_GROUP),
            "scratch lut_v_inv"
        );
        assert_eq!(self.lut_u_i8.len(), chunks_u * 16, "scratch lut_u_i8");
        assert_eq!(
            self.lut_u_inv.len(),
            chunks_u.div_ceil(CHUNKS_PER_GROUP),
            "scratch lut_u_inv"
        );
    }

    /// Weaker contract used by the shared-model scratch: every buffer is at
    /// least as large as this layer needs ([`eval_gemv`] then slices each
    /// buffer to the exact prefix this layer consumes).
    pub fn ensure_fits(&self, layer: &LittleBitLayerView<'_>) {
        let chunks_v = layer.d_in_padded / 4;
        let chunks_u = layer.max_r_padded() / 4;
        assert!(
            self.x_scaled.len() >= layer.d_in_padded,
            "scratch x_scaled too small for layer"
        );
        assert!(
            self.z.len() >= layer.max_r_padded(),
            "scratch z too small for layer"
        );
        assert!(
            self.y_raw.len() >= layer.d_out,
            "scratch y_raw too small for layer"
        );
        assert!(self.lut_v_f32.len() >= chunks_v * 16);
        assert!(self.lut_u_f32.len() >= chunks_u * 16);
        assert!(self.lut_v_i8.len() >= chunks_v * 16);
        assert!(
            self.lut_v_inv.len() >= chunks_v.div_ceil(CHUNKS_PER_GROUP),
            "scratch lut_v_inv too small for layer"
        );
        assert!(self.lut_u_i8.len() >= chunks_u * 16);
        assert!(
            self.lut_u_inv.len() >= chunks_u.div_ceil(CHUNKS_PER_GROUP),
            "scratch lut_u_inv too small for layer"
        );
    }

    /// Addresses of every buffer — used by the zero-allocation verification
    /// test to prove the hot loop never reallocates.
    pub fn stable_ptrs(&self) -> [usize; 9] {
        [
            self.x_scaled.as_ptr() as usize,
            self.z.as_ptr() as usize,
            self.y_raw.as_ptr() as usize,
            self.lut_v_f32.as_ptr() as usize,
            self.lut_u_f32.as_ptr() as usize,
            self.lut_v_i8.as_ptr() as usize,
            self.lut_v_inv.as_ptr() as usize,
            self.lut_u_i8.as_ptr() as usize,
            self.lut_u_inv.as_ptr() as usize,
        ]
    }
}

/// Derived, load-time repacking of a layer's bit matrices into LUT order for
/// the SIMD backends (built once, reused every token).
pub struct PreparedLayer {
    v_lut: Vec<LutOrderMatrix>,
    u_lut: Vec<LutOrderMatrix>,
}

impl PreparedLayer {
    pub fn new(layer: &LittleBitLayerView<'_>) -> Self {
        Self {
            v_lut: layer
                .paths
                .iter()
                .map(|p| repack_lut_order(&p.v_b_t))
                .collect(),
            u_lut: layer
                .paths
                .iter()
                .map(|p| repack_lut_order(&p.u_b))
                .collect(),
        }
    }

    pub fn v_view(&self, path: usize) -> LutOrderMatrixView<'_> {
        self.v_lut[path].view()
    }

    pub fn u_view(&self, path: usize) -> LutOrderMatrixView<'_> {
        self.u_lut[path].view()
    }

    /// Bytes held by this layer's LUT-order repacks (V + U sides).
    pub fn byte_len(&self) -> usize {
        self.v_lut.iter().map(|m| m.byte_len()).sum::<usize>()
            + self.u_lut.iter().map(|m| m.byte_len()).sum::<usize>()
    }
}

#[allow(clippy::too_many_arguments)]
fn gemv_via_backend(
    backend: Backend,
    rm: &BitMatrixView<'_>,
    lut_order: Option<&LutOrderMatrixView<'_>>,
    xs: &[f32],
    out: &mut [f32],
    f32_buf: &mut [f32],
    i8_buf: &mut [i8],
    inv_buf: &mut [f32],
    pool: Option<&Pool>,
) {
    match backend {
        Backend::ScalarOracle => crate::scalar::gemv_binary_scalar(rm, xs, out),
        Backend::Lut4Portable => {
            build_lut4_f32(xs, f32_buf);
            crate::portable::gemv_binary_lut4_par(rm, f32_buf, out, pool);
        }
        Backend::Lut4Avx2 => {
            gemv_avx2_or_fallback(rm, lut_order, xs, out, f32_buf, i8_buf, inv_buf, pool)
        }
        Backend::Lut4Neon => {
            gemv_neon_or_fallback(rm, lut_order, xs, out, f32_buf, i8_buf, inv_buf, pool)
        }
    }
}

/// AVX2 path with graceful degradation: on x86_64 hosts with AVX2 and a
/// prepared layout, run the `pshufb` kernel; otherwise fall back to the
/// portable FP32-LUT kernel (which also makes this the entire body on
/// non-x86_64 hosts).
#[allow(unused_variables)] // `lut_order`/`i8_buf`/`inv_buf` only used on x86_64
#[allow(clippy::too_many_arguments)]
fn gemv_avx2_or_fallback(
    rm: &BitMatrixView<'_>,
    lut_order: Option<&LutOrderMatrixView<'_>>,
    xs: &[f32],
    out: &mut [f32],
    f32_buf: &mut [f32],
    i8_buf: &mut [i8],
    inv_buf: &mut [f32],
    pool: Option<&Pool>,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(lo) = lut_order {
            if crate::dispatch::avx2_available() {
                build_lut4_i8(xs, i8_buf, inv_buf);
                crate::avx2::gemv_binary_lut4_avx2_par(lo, i8_buf, inv_buf, out, pool);
                return;
            }
        }
    }
    build_lut4_f32(xs, f32_buf);
    crate::portable::gemv_binary_lut4_par(rm, f32_buf, out, pool);
}

/// NEON twin of [`gemv_avx2_or_fallback`].
#[allow(unused_variables)] // `lut_order`/`i8_buf`/`inv_buf` only used on aarch64
#[allow(clippy::too_many_arguments)]
fn gemv_neon_or_fallback(
    rm: &BitMatrixView<'_>,
    lut_order: Option<&LutOrderMatrixView<'_>>,
    xs: &[f32],
    out: &mut [f32],
    f32_buf: &mut [f32],
    i8_buf: &mut [i8],
    inv_buf: &mut [f32],
    pool: Option<&Pool>,
) {
    #[cfg(target_arch = "aarch64")]
    {
        if let Some(lo) = lut_order {
            build_lut4_i8(xs, i8_buf, inv_buf);
            crate::neon::gemv_binary_lut4_neon_par(lo, i8_buf, inv_buf, out, pool);
            return;
        }
    }
    build_lut4_f32(xs, f32_buf);
    crate::portable::gemv_binary_lut4_par(rm, f32_buf, out, pool);
}

/// Single-token decode: `out += Ŵ · x` accumulated over all paths (the spec's
/// `y[i] += y_raw[i] · h[i]`; callers may pre-load `out` with residuals).
///
/// * `x.len() == layer.d_in`, `out.len() == layer.d_out`.
/// * `scratch` may be either the exact per-layer build
///   ([`EvalScratch::new`]) or the shared max-sized build
///   ([`EvalScratch::new_for_max`]) — every buffer is prefix-sliced to what
///   this layer consumes.
/// * `prepared` is required for the AVX2/NEON backends (and ignored
///   otherwise).
///
/// # Panics
/// Panics on any length/wiring mismatch.
pub fn eval_gemv(
    layer: &LittleBitLayerView<'_>,
    x: &[f32],
    out: &mut [f32],
    scratch: &mut EvalScratch,
    prepared: Option<&PreparedLayer>,
    opts: &EvalOpts<'_>,
) {
    assert_eq!(x.len(), layer.d_in, "x.len must equal layer.d_in");
    assert_eq!(out.len(), layer.d_out, "out.len must equal layer.d_out");
    scratch.ensure_fits(layer);

    // Per-layer prefix sizes for the shared (oversized) scratch: every
    // buffer below is sliced to exactly what this layer consumes, so one
    // max-sized scratch serves the entire model.
    let chunks_v = layer.d_in_padded / 4;
    let groups_v = chunks_v.div_ceil(CHUNKS_PER_GROUP);

    for (pi, path) in layer.paths.iter().enumerate() {
        // 1) x_scaled = g ⊙ x, zero-padded to d_in_padded.
        let xs = &mut scratch.x_scaled[..layer.d_in_padded];
        for j in 0..layer.d_in {
            xs[j] = x[j] * path.g.get(j);
        }
        for j in layer.d_in..layer.d_in_padded {
            xs[j] = 0.0;
        }

        // 2) z = V_b^T · x_scaled (per-path latent width).
        let r_padded = path.r_padded;
        let z = &mut scratch.z[..r_padded];
        let v_lo = prepared.map(|p| p.v_view(pi));
        gemv_via_backend(
            opts.backend,
            &path.v_b_t,
            v_lo.as_ref(),
            xs,
            z,
            &mut scratch.lut_v_f32[..chunks_v * 16],
            &mut scratch.lut_v_i8[..chunks_v * 16],
            &mut scratch.lut_v_inv[..groups_v],
            opts.pool,
        );

        // 3) z ← l ⊙ z (in place; padded l entries are exactly 0.0).
        for k in 0..r_padded {
            z[k] *= path.l.get(k);
        }

        // 4) y_raw = U_b · z (LUT buffers sliced to this path's width).
        let yr = &mut scratch.y_raw[..layer.d_out];
        let u_lo = prepared.map(|p| p.u_view(pi));
        let chunks_u = r_padded / 4;
        gemv_via_backend(
            opts.backend,
            &path.u_b,
            u_lo.as_ref(),
            z,
            yr,
            &mut scratch.lut_u_f32[..chunks_u * 16],
            &mut scratch.lut_u_i8[..chunks_u * 16],
            &mut scratch.lut_u_inv[..chunks_u.div_ceil(CHUNKS_PER_GROUP)],
            opts.pool,
        );

        // 5) out += h ⊙ y_raw.
        for i in 0..layer.d_out {
            out[i] += yr[i] * path.h.get(i);
        }
    }
}

/// Prefill GEMM: `out[t] += Ŵ · x_t` for `tokens` row-major input vectors
/// (`x` is `tokens × d_in`, `out` is `tokens × d_out`). Same accumulation
/// semantics as [`eval_gemv`].
pub fn eval_gemm(
    layer: &LittleBitLayerView<'_>,
    x: &[f32],
    tokens: usize,
    out: &mut [f32],
    scratch: &mut EvalScratch,
    prepared: Option<&PreparedLayer>,
    opts: &EvalOpts<'_>,
) {
    assert_eq!(x.len(), tokens * layer.d_in, "x must be tokens × d_in");
    assert_eq!(
        out.len(),
        tokens * layer.d_out,
        "out must be tokens × d_out"
    );
    for t in 0..tokens {
        let xt = &x[t * layer.d_in..(t + 1) * layer.d_in];
        let ot = &mut out[t * layer.d_out..(t + 1) * layer.d_out];
        eval_gemv(layer, xt, ot, scratch, prepared, opts);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dispatch::avx2_available;
    use littlebit_core::bitpacking::pad_to_64;
    use littlebit_core::layer::{LittleBitLayer, PathSpec};
    use littlebit_core::testutil::Rng;

    struct OwnedSpec {
        h: Vec<f32>,
        u: Vec<i8>,
        l: Vec<f32>,
        v: Vec<i8>,
        g: Vec<f32>,
    }

    fn random_owned_spec(rng: &mut Rng, d_out: usize, r: usize, d_in: usize) -> OwnedSpec {
        OwnedSpec {
            h: (0..d_out).map(|_| rng.next_f32_01() * 1.5 + 0.25).collect(),
            u: (0..d_out * r).map(|_| rng.next_sign()).collect(),
            // l kept small so Ŵ entries and outputs stay O(1).
            l: (0..r).map(|_| rng.next_f32_01() * 0.02).collect(),
            v: (0..r * d_in).map(|_| rng.next_sign()).collect(),
            g: (0..d_in).map(|_| rng.next_f32_01() * 1.5 + 0.25).collect(),
        }
    }

    fn specs<'a>(owned: &'a [OwnedSpec]) -> Vec<PathSpec<'a>> {
        owned
            .iter()
            .map(|o| PathSpec {
                h: &o.h,
                u_signs: &o.u,
                l: &o.l,
                v_signs: &o.v,
                g: &o.g,
            })
            .collect()
    }

    /// Dense f64 reference: y = Σ_p diag(h) U diag(l) V^T diag(g) x,
    /// materialized directly from the specs (never through the engine).
    /// Uses each spec's own rank so heterogeneous-path layers also work.
    fn dense_reference(spec_list: &[PathSpec<'_>], x: &[f32]) -> Vec<f32> {
        let d_out = spec_list[0].h.len();
        let d_in = spec_list[0].g.len();
        let mut y = vec![0.0f64; d_out];
        for s in spec_list {
            let r = s.l.len();
            for i in 0..d_out {
                let mut outer = 0.0f64;
                for k in 0..r {
                    let inner: f64 = (0..d_in)
                        .map(|j| s.v_signs[k * d_in + j] as f64 * s.g[j] as f64 * x[j] as f64)
                        .sum();
                    outer += s.u_signs[i * r + k] as f64 * s.l[k] as f64 * inner;
                }
                y[i] += s.h[i] as f64 * outer;
            }
        }
        y.into_iter().map(|v| v as f32).collect()
    }

    fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (x, y) in a.iter().zip(b.iter()) {
            num += (*x as f64 - *y as f64).powi(2);
            den += (*y as f64).powi(2);
        }
        ((num / den.max(1e-12)).sqrt()) as f32
    }

    /// Synthetic end-to-end layer parity (spec §4.3): two paths, random
    /// `U_b, V_b, h, l, g`; dense reference `y_ref = (W_pri + W_res) @ x`;
    /// `max_abs_diff(y_engine, y_ref) < 1e-4` for the exact tiers.
    #[test]
    fn layer_two_path_parity_dense() {
        let mut rng = Rng::new(51);
        let (d_in, d_out, r, p) = (200usize, 96usize, 100usize, 2usize);
        let owned: Vec<OwnedSpec> = (0..p)
            .map(|_| random_owned_spec(&mut rng, d_out, r, d_in))
            .collect();
        let spec_list = specs(&owned);
        let layer = LittleBitLayer::from_path_specs(d_in, d_out, r, &spec_list);
        let layer = layer.view();

        let x: Vec<f32> = (0..d_in).map(|_| rng.next_f32()).collect();
        let y_ref = dense_reference(&spec_list, &x);

        let mut scratch = EvalScratch::new(&layer);
        for backend in [Backend::ScalarOracle, Backend::Lut4Portable] {
            let mut out = vec![0.0f32; d_out];
            eval_gemv(
                &layer,
                &x,
                &mut out,
                &mut scratch,
                None,
                &EvalOpts {
                    backend,
                    pool: None,
                },
            );
            let max_diff = out
                .iter()
                .zip(y_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "backend {backend}: max_abs_diff {max_diff} vs dense reference"
            );
        }
    }

    /// Same layer through the AVX2 int8-LUT tier: two quantized stages
    /// compound, so the spec's kernel-level 1e-2 becomes ~2e-2 end-to-end.
    #[test]
    fn layer_avx2_parity_dense() {
        if !avx2_available() {
            eprintln!("skipping: host has no AVX2");
            return;
        }
        let mut rng = Rng::new(52);
        let (d_in, d_out, r, p) = (200usize, 96usize, 100usize, 2usize);
        let owned: Vec<OwnedSpec> = (0..p)
            .map(|_| random_owned_spec(&mut rng, d_out, r, d_in))
            .collect();
        let spec_list = specs(&owned);
        let layer = LittleBitLayer::from_path_specs(d_in, d_out, r, &spec_list);
        let layer = layer.view();

        let x: Vec<f32> = (0..d_in).map(|_| rng.next_f32()).collect();
        let y_ref = dense_reference(&spec_list, &x);

        let mut scratch = EvalScratch::new(&layer);
        let prepared = PreparedLayer::new(&layer);
        let mut out = vec![0.0f32; d_out];
        eval_gemv(
            &layer,
            &x,
            &mut out,
            &mut scratch,
            Some(&prepared),
            &EvalOpts {
                backend: Backend::Lut4Avx2,
                pool: None,
            },
        );
        let rel = rel_l2(&out, &y_ref);
        assert!(rel < 2.5e-2, "avx2 e2e rel_l2 {rel}");
        let max_diff = out
            .iter()
            .zip(y_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(max_diff < 2.5e-2 * 10.0, "avx2 e2e max_abs {max_diff}");
    }

    /// Zero-allocation hot loop (spec §4.4): repeated decode tokens reuse the
    /// same scratch buffers (stable addresses, capacity == length) and
    /// produce identical results.
    #[test]
    fn zero_alloc_scratch_reuse() {
        let mut rng = Rng::new(53);
        let (d_in, d_out, r, p) = (200usize, 96usize, 100usize, 2usize);
        let owned: Vec<OwnedSpec> = (0..p)
            .map(|_| random_owned_spec(&mut rng, d_out, r, d_in))
            .collect();
        let spec_list = specs(&owned);
        let layer = LittleBitLayer::from_path_specs(d_in, d_out, r, &spec_list);
        let layer = layer.view();
        let x: Vec<f32> = (0..d_in).map(|_| rng.next_f32()).collect();

        let mut scratch = EvalScratch::new(&layer);
        let prepared = PreparedLayer::new(&layer);
        let ptrs_before = scratch.stable_ptrs();

        let backend = crate::dispatch::detect_backend();
        let opts = EvalOpts {
            backend,
            pool: None,
        };
        let mut out = vec![0.0f32; d_out];
        eval_gemv(&layer, &x, &mut out, &mut scratch, Some(&prepared), &opts);
        let out1 = out.clone();

        out.fill(0.0);
        eval_gemv(&layer, &x, &mut out, &mut scratch, Some(&prepared), &opts);
        assert_eq!(out, out1, "decode must be deterministic");

        assert_eq!(
            ptrs_before,
            scratch.stable_ptrs(),
            "scratch buffers must not move (no reallocation in the hot loop)"
        );
        // capacity == length: nothing grew.
        assert_eq!(scratch.x_scaled.capacity(), scratch.x_scaled.len());
        assert_eq!(scratch.z.capacity(), scratch.z.len());
        assert_eq!(scratch.y_raw.capacity(), scratch.y_raw.len());
        assert_eq!(scratch.lut_v_f32.capacity(), scratch.lut_v_f32.len());
        assert_eq!(scratch.lut_u_f32.capacity(), scratch.lut_u_f32.len());
        assert_eq!(scratch.lut_v_i8.capacity(), scratch.lut_v_i8.len());
        assert_eq!(scratch.lut_v_inv.capacity(), scratch.lut_v_inv.len());
        assert_eq!(scratch.lut_u_i8.capacity(), scratch.lut_u_i8.len());
        assert_eq!(scratch.lut_u_inv.capacity(), scratch.lut_u_inv.len());
    }

    /// The shared max-sized scratch ([`EvalScratch::new_for_max`]) — one
    /// scratch serving a whole model of differently-shaped projections — must
    /// produce results bit-identical to the exact per-layer scratch, on
    /// every backend.
    #[test]
    fn shared_max_scratch_matches_exact() {
        let mut rng = Rng::new(59);
        // Two differently-shaped layers: (d_in 200→256pad, d_out 96, r 100)
        // and (d_in 128, d_out 128, r 64). The shared scratch is sized to
        // the max of both.
        let shapes = [(200usize, 96usize, 100usize), (128usize, 128usize, 64usize)];
        let max_d_in_padded = shapes.iter().map(|&(i, _, _)| pad_to_64(i)).max().unwrap();
        let max_r_padded = shapes.iter().map(|&(_, _, r)| pad_to_64(r)).max().unwrap();
        let max_d_out = shapes.iter().map(|&(_, o, _)| o).max().unwrap();
        let mut shared = EvalScratch::new_for_max(max_d_in_padded, max_r_padded, max_d_out);

        let backends = [
            Backend::ScalarOracle,
            Backend::Lut4Portable,
            Backend::Lut4Avx2,
            Backend::Lut4Neon,
        ];
        for (d_in, d_out, r) in shapes {
            let owned: Vec<OwnedSpec> = (0..2)
                .map(|_| random_owned_spec(&mut rng, d_out, r, d_in))
                .collect();
            let spec_list = specs(&owned);
            let layer = LittleBitLayer::from_path_specs(d_in, d_out, r, &spec_list);
            let layer = layer.view();
            let x: Vec<f32> = (0..d_in).map(|_| rng.next_f32()).collect();
            let prepared = PreparedLayer::new(&layer);

            for backend in backends {
                if backend == Backend::Lut4Avx2 && !avx2_available() {
                    continue;
                }
                if backend == Backend::Lut4Neon && !cfg!(target_arch = "aarch64") {
                    continue;
                }
                let opts = EvalOpts { backend, pool: None };
                let mut exact = EvalScratch::new(&layer);
                let mut a = vec![0.0f32; d_out];
                let mut b = vec![0.0f32; d_out];
                eval_gemv(&layer, &x, &mut a, &mut exact, Some(&prepared), &opts);
                eval_gemv(&layer, &x, &mut b, &mut shared, Some(&prepared), &opts);
                assert_eq!(a, b, "shared scratch diverged ({backend}, {d_in}×{d_out} r{r})");
                // The exact scratch must also still work (public contract).
                let mut c = vec![0.0f32; d_out];
                eval_gemv(&layer, &x, &mut c, &mut exact, None, &opts);
                if backend == Backend::Lut4Avx2 || backend == Backend::Lut4Neon {
                    // Without a prepared layer the SIMD backends fall back to
                    // the portable path — identical to portable results.
                    let mut portable = vec![0.0f32; d_out];
                    eval_gemv(
                        &layer,
                        &x,
                        &mut portable,
                        &mut shared,
                        None,
                        &EvalOpts { backend: Backend::Lut4Portable, pool: None },
                    );
                    assert_eq!(c, portable);
                } else {
                    assert_eq!(c, a, "prepared=None must not change exact-scratch results");
                }
            }
        }
    }

    /// Row-parallel kernels must be bitwise identical to serial runs.
    #[test]
    #[cfg(feature = "parallel")]
    fn parallel_matches_serial() {
        if std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            < 2
        {
            eprintln!("skipping: single-core host");
            return;
        }
        let mut rng = Rng::new(54);
        let (d_in, d_out, r, p) = (200usize, 96usize, 100usize, 2usize);
        let owned: Vec<OwnedSpec> = (0..p)
            .map(|_| random_owned_spec(&mut rng, d_out, r, d_in))
            .collect();
        let spec_list = specs(&owned);
        let layer = LittleBitLayer::from_path_specs(d_in, d_out, r, &spec_list);
        let layer = layer.view();
        let x: Vec<f32> = (0..d_in).map(|_| rng.next_f32()).collect();

        let pool = Pool::new(2);
        let prepared = PreparedLayer::new(&layer);
        let mut scratch = EvalScratch::new(&layer);

        let backends = [Backend::Lut4Portable, Backend::Lut4Avx2];
        for backend in backends {
            if backend == Backend::Lut4Avx2 && !avx2_available() {
                continue;
            }
            let mut serial = vec![0.0f32; d_out];
            eval_gemv(
                &layer,
                &x,
                &mut serial,
                &mut scratch,
                Some(&prepared),
                &EvalOpts {
                    backend,
                    pool: None,
                },
            );
            let mut par = vec![0.0f32; d_out];
            eval_gemv(
                &layer,
                &x,
                &mut par,
                &mut scratch,
                Some(&prepared),
                &EvalOpts {
                    backend,
                    pool: Some(&pool),
                },
            );
            assert_eq!(
                serial, par,
                "backend {backend} must be row-parallel deterministic"
            );
        }
    }

    /// Prefill GEMM == stacked GEMVs, and `out` accumulation semantics hold.
    #[test]
    fn gemm_matches_gemv_stack_and_accumulates() {
        let mut rng = Rng::new(55);
        let (d_in, d_out, r, p, tokens) = (200usize, 96usize, 100usize, 2usize, 4usize);
        let owned: Vec<OwnedSpec> = (0..p)
            .map(|_| random_owned_spec(&mut rng, d_out, r, d_in))
            .collect();
        let spec_list = specs(&owned);
        let layer = LittleBitLayer::from_path_specs(d_in, d_out, r, &spec_list);
        let layer = layer.view();

        let x: Vec<f32> = (0..tokens * d_in).map(|_| rng.next_f32()).collect();
        let mut scratch = EvalScratch::new(&layer);
        let opts = EvalOpts {
            backend: Backend::Lut4Portable,
            pool: None,
        };

        let mut gemm_out = vec![0.0f32; tokens * d_out];
        eval_gemm(&layer, &x, tokens, &mut gemm_out, &mut scratch, None, &opts);

        for t in 0..tokens {
            let mut o = vec![0.0f32; d_out];
            eval_gemv(
                &layer,
                &x[t * d_in..(t + 1) * d_in],
                &mut o,
                &mut scratch,
                None,
                &opts,
            );
            assert_eq!(&gemm_out[t * d_out..(t + 1) * d_out], &o[..]);
        }

        // Accumulation: pre-loaded out gains Ŵx on top.
        let mut acc = vec![1.0f32; d_out];
        let one = x[..d_in].to_vec();
        eval_gemv(&layer, &one, &mut acc, &mut scratch, None, &opts);
        let plain = &gemm_out[..d_out];
        for i in 0..d_out {
            assert!((acc[i] - (1.0 + plain[i])).abs() < 1e-6);
        }
    }

    /// Per-path ranks may differ (e.g. `r_pri = 100`, `r_res = 64`): the
    /// view API evaluates such layers correctly against a dense reference.
    /// (The owned builder is uniform-rank; this builds views by hand.)
    #[test]
    fn heterogeneous_path_ranks_eval_correctly() {
        use littlebit_core::{BitMatrix, LittleBitPathView, ScaleVecView};
        let mut rng = Rng::new(56);
        let (d_in, d_out) = (200usize, 96usize);
        let ranks = [100usize, 64usize]; // r_padded 128 / 64
        let d_in_padded = littlebit_core::bitpacking::pad_to_64(d_in);

        // Keep every backing buffer alive outside the loop so the views can
        // borrow it.
        let owned: Vec<OwnedSpec> = ranks
            .iter()
            .map(|&r| random_owned_spec(&mut rng, d_out, r, d_in))
            .collect();
        let ls: Vec<Vec<f32>> = owned
            .iter()
            .zip(ranks.iter())
            .map(|(o, &r)| {
                let r_padded = littlebit_core::bitpacking::pad_to_64(r);
                let mut l = o.l.clone();
                l.resize(r_padded, 0.0);
                l
            })
            .collect();
        let gs: Vec<Vec<f32>> = owned
            .iter()
            .map(|o| {
                let mut g = o.g.clone();
                g.resize(d_in_padded, 0.0);
                g
            })
            .collect();
        let us: Vec<BitMatrix> = owned
            .iter()
            .zip(ranks.iter())
            .map(|(o, &r)| {
                BitMatrix::from_signs_padded(&o.u, d_out, d_out, r, pad64(r))
            })
            .collect();
        let vs: Vec<BitMatrix> = owned
            .iter()
            .zip(ranks.iter())
            .map(|(o, &r)| {
                BitMatrix::from_signs_padded(&o.v, r, pad64(r), d_in, d_in_padded)
            })
            .collect();

        let paths: Vec<LittleBitPathView<'_>> = (0..ranks.len())
            .map(|p| LittleBitPathView {
                h: ScaleVecView::F32(&owned[p].h),
                u_b: us[p].view(),
                l: ScaleVecView::F32(&ls[p]),
                v_b_t: vs[p].view(),
                g: ScaleVecView::F32(&gs[p]),
                r: ranks[p],
                r_padded: pad64(ranks[p]),
            })
            .collect();
        let layer = LittleBitLayerView {
            d_in,
            d_in_padded,
            d_out,
            paths,
        };
        assert!(layer.validate().is_ok());

        let x: Vec<f32> = (0..d_in).map(|_| rng.next_f32()).collect();
        let spec_list = specs(&owned);
        let y_ref = dense_reference(&spec_list, &x);

        let mut scratch = EvalScratch::new(&layer);
        let mut out = vec![0.0f32; d_out];
        eval_gemv(
            &layer,
            &x,
            &mut out,
            &mut scratch,
            None,
            &EvalOpts {
                backend: Backend::Lut4Portable,
                pool: None,
            },
        );
        let max_diff = out
            .iter()
            .zip(y_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "heterogeneous ranks max_abs {max_diff}");
    }

    fn pad64(n: usize) -> usize {
        littlebit_core::bitpacking::pad_to_64(n)
    }
}

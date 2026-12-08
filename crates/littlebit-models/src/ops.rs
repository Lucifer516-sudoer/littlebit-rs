//! Transformer primitives: RMSNorm (incl. per-head QK-norm), RoPE, SwiGLU
//! activation, and numerically stable softmax.
//!
//! All functions operate on caller-owned slices — the zero-allocation hot
//! path: every buffer lives in [`crate::model::ModelScratch`] and is reused
//! for every token.
//!
//! # RoPE convention
//!
//! HuggingFace `LlamaAttention` / `Qwen3Attention` pair head element `j` with
//! element `j + head_dim/2` (the `rotate_half` convention — llama.cpp
//! instead reorders weights at conversion time; we never touch weights, so
//! the HF convention is the one that matches real checkpoints):
//!
//! ```text
//! q_out[j]          = q[j]·cos(θ_j·pos) − q[j + hd/2]·sin(θ_j·pos)
//! q_out[j + hd/2]   = q[j + hd/2]·cos(θ_j·pos) + q[j]·sin(θ_j·pos)
//! θ_j = base^(−2j / head_dim),  j < head_dim/2
//! ```

// Element-wise kernels index by the coordinate in the packed layout.
#![allow(clippy::needless_range_loop)]

/// RMSNorm: `out = x / sqrt(mean(x²) + eps) · w`.
///
/// Matches `LlamaRMSNorm` / `Qwen3RMSNorm`: `hidden_states / sqrt(...)` in
/// f32 (no mean-subtract), then element-wise weight.
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    assert_eq!(x.len(), w.len(), "rms_norm: weight length mismatch");
    assert_eq!(x.len(), out.len(), "rms_norm: output length mismatch");
    let mut sum = 0.0f32;
    for &v in x {
        sum += v * v;
    }
    let inv = 1.0 / (sum / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

/// In-place RMSNorm (`x` is normalized into itself).
pub fn rms_norm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let mut sum = 0.0f32;
    for &v in x.iter() {
        sum += v * v;
    }
    let inv = 1.0 / (sum / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        x[i] = x[i] * inv * w[i];
    }
}

/// Per-head RMSNorm over `x = heads × head_dim` (Qwen3 QK-norm: `q_norm` /
/// `k_norm` with `weight.len() == head_dim`), in place. Every head is
/// normalized independently with the same `head_dim`-sized weight.
pub fn rms_norm_per_head(x: &mut [f32], heads: usize, head_dim: usize, w: &[f32], eps: f32) {
    assert_eq!(x.len(), heads * head_dim, "per-head norm length mismatch");
    assert_eq!(w.len(), head_dim, "per-head norm weight must be head_dim");
    for h in 0..heads {
        let head = &mut x[h * head_dim..(h + 1) * head_dim];
        rms_norm_inplace(head, w, eps);
    }
}

/// Precomputed RoPE frequency table: `inv_freq[j] = base^(−2j/head_dim)`,
/// `j < head_dim/2`. Built once per model, reused for every token.
#[derive(Clone, Debug)]
pub struct RopeTable {
    inv_freq: Vec<f32>,
    head_dim: usize,
}

impl RopeTable {
    /// Build the table for `head_dim` (must be even) and rope base `theta`
    /// (Llama-2 1e4, Llama-3 5e5, Qwen3 1e6).
    pub fn new(head_dim: usize, theta: f64) -> Self {
        assert!(head_dim % 2 == 0, "head_dim must be even for RoPE");
        let half = head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|j| {
                let exponent = -2.0 * j as f64 / head_dim as f64;
                theta.powf(exponent) as f32
            })
            .collect();
        Self { inv_freq, head_dim }
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn inv_freq(&self) -> &[f32] {
        &self.inv_freq
    }
}

/// Apply RoPE **in place** to `x = heads × head_dim` at absolute position
/// `pos` (the HF `rotate_half` convention — see the module docs).
pub fn rope_apply(x: &mut [f32], heads: usize, pos: usize, table: &RopeTable) {
    let head_dim = table.head_dim;
    let half = head_dim / 2;
    assert_eq!(x.len(), heads * head_dim, "rope length mismatch");
    let pos_f = pos as f32;
    for h in 0..heads {
        let head = &mut x[h * head_dim..(h + 1) * head_dim];
        for j in 0..half {
            let angle = pos_f * table.inv_freq[j];
            let (c, s) = (angle.cos(), angle.sin());
            let x1 = head[j];
            let x2 = head[j + half];
            head[j] = x1 * c - x2 * s;
            head[j + half] = x2 * c + x1 * s;
        }
    }
}

/// Numerically stable in-place softmax over `x` (max-subtracted, then
/// normalized). The all-`-inf` / empty edge cases are the caller's problem
/// (attention scores are always finite here).
pub fn softmax_inplace(x: &mut [f32]) {
    debug_assert!(!x.is_empty(), "softmax of empty slice");
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - max).exp();
        *v = e;
        sum += e;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// SiLU activation, numerically stable in both tails:
/// `silu(x) = x · σ(x)`, `σ(x) = 1/(1+e^{−x})` computed branchwise.
#[inline]
pub fn silu(x: f32) -> f32 {
    let s = if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    };
    x * s
}

/// SwiGLU: `out[i] = silu(gate[i]) · up[i]` (Llama-2/3 and Qwen3 MLP).
pub fn silu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) {
    assert_eq!(gate.len(), up.len(), "silu_mul: gate/up length mismatch");
    assert_eq!(gate.len(), out.len(), "silu_mul: output length mismatch");
    for i in 0..gate.len() {
        out[i] = silu(gate[i]) * up[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn rms_norm_matches_manual() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [0.5f32, 1.0, 1.5, 2.0];
        let eps = 1e-5;
        let mut out = [0.0f32; 4];
        rms_norm(&x, &w, eps, &mut out);
        // Manual reference.
        let ms = (1.0 + 4.0 + 9.0 + 16.0) / 4.0;
        let inv = 1.0 / (ms + eps).sqrt();
        let want: Vec<f32> = x.iter().zip(w.iter()).map(|(&v, &wi)| v * inv * wi).collect();
        for i in 0..4 {
            assert!(close(out[i], want[i], 1e-6), "{} vs {}", out[i], want[i]);
        }
        // Zero vector normalizes to exactly zero (no NaN).
        let mut z = [0.0f32; 4];
        rms_norm_inplace(&mut z, &w, eps);
        assert!(z.iter().all(|&v| v == 0.0));
        // Constant vector * ones weight -> magnitude 1 (per element).
        let mut c = [3.0f32; 8];
        let ones = [1.0f32; 8];
        rms_norm_inplace(&mut c, &ones, eps);
        assert!(c.iter().all(|&v| close(v, 1.0, 1e-6)));
    }

    #[test]
    fn rms_norm_per_head_is_independent() {
        // Two heads: one large, one small (but ≫ eps). Each normalized
        // separately: both end up at unit RMS.
        let mut x = [10.0f32, 10.0, 0.1, 0.1];
        let w = [1.0f32, 1.0];
        rms_norm_per_head(&mut x, 2, 2, &w, 1e-5);
        // Head 0: mean(x²) = 100 → inv = 1/sqrt(100 + eps) ≈ 0.1.
        assert!(close(x[0], 1.0, 1e-5) && close(x[1], 1.0, 1e-5));
        // Head 1: mean(x²) = 0.01 → inv ≈ 9.9995.
        assert!(close(x[2], 0.9995, 1e-3) && close(x[3], 0.9995, 1e-3));
    }

    #[test]
    fn rope_identity_at_zero_and_pairing() {
        let hd = 8usize;
        let table = RopeTable::new(hd, 10_000.0);
        // pos 0 -> identity.
        let mut x = [1.0f32, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0];
        let orig = x;
        rope_apply(&mut x, 1, 0, &table);
        assert_eq!(x, orig);
        // Unit norm preserved per pair (rotation).
        rope_apply(&mut x, 1, 12345, &table);
        for j in 0..hd / 2 {
            let r1 = orig[j] * orig[j] + orig[j + hd / 2] * orig[j + hd / 2];
            let r2 = x[j] * x[j] + x[j + hd / 2] * x[j + hd / 2];
            assert!(close(r1, r2, 1e-4), "pair {j}: {r1} vs {r2}");
        }
        // inv_freq[0] == 1 and decreases.
        assert!(close(table.inv_freq()[0], 1.0, 1e-6));
        assert!(table.inv_freq()[1] < table.inv_freq()[0]);
        // Highest j has the smallest frequency: 10000^(-2*3/8).
        let want = 10_000f64.powf(-6.0 / 8.0) as f32;
        assert!(close(table.inv_freq()[3], want, 1e-6));
    }

    #[test]
    fn rope_matches_hf_formula() {
        // Explicit HF-style computation for one head of dim 4, one position.
        let hd = 4usize;
        let theta = 1e6f64;
        let pos = 7usize;
        let table = RopeTable::new(hd, theta);
        let mut x = [0.3f32, -1.1, 0.7, 2.0];
        let q = x;
        rope_apply(&mut x, 1, pos, &table);
        for j in 0..hd / 2 {
            let freq = theta.powf(-2.0 * j as f64 / hd as f64);
            let angle = pos as f64 * freq;
            let (c, s) = (angle.cos() as f32, angle.sin() as f32);
            let want_j = q[j] * c - q[j + hd / 2] * s;
            let want_j2 = q[j + hd / 2] * c + q[j] * s;
            assert!(close(x[j], want_j, 1e-5), "j={j}: {} vs {want_j}", x[j]);
            assert!(
                close(x[j + hd / 2], want_j2, 1e-5),
                "j2={j}: {} vs {want_j2}",
                x[j + hd / 2]
            );
        }
    }

    #[test]
    fn softmax_is_stable_and_normalized() {
        // Extreme range would overflow without max subtraction.
        let mut p = [1000.0f32, 1000.0, 999.0];
        softmax_inplace(&mut p);
        assert!(p.iter().all(|&v| v.is_finite()));
        assert!(close(p.iter().sum::<f32>(), 1.0, 1e-5));
        assert!(close(p[0], p[1], 1e-9) && p[0] > p[2]);
        // Deterministic single-hot.
        let mut h = [-1e9f32, 5.0];
        softmax_inplace(&mut h);
        assert!(h[1] > 0.999 && h[0] < 1e-6);
    }

    #[test]
    fn silu_and_silu_mul() {
        assert!(close(silu(0.0), 0.0, 1e-9));
        // silu(1) = 1 * 1/(1+e^-1).
        assert!(close(silu(1.0), 1.0 / (1.0 + (-1.0f32).exp()), 1e-6));
        // Large negative -> ~0 (stable, no overflow), large positive -> ~x.
        assert!(close(silu(-50.0), 0.0, 1e-6));
        assert!(close(silu(50.0), 50.0, 1e-4));
        let g = [0.5f32, -1.0, 2.0];
        let u = [2.0f32, 0.5, -1.0];
        let mut o = [0.0f32; 3];
        silu_mul(&g, &u, &mut o);
        for i in 0..3 {
            assert!(close(o[i], silu(g[i]) * u[i], 1e-7));
        }
    }
}

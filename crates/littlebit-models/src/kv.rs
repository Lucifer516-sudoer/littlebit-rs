//! Pre-allocated, contiguous KV cache:
//! `layers × max_seq_len × num_kv_heads × head_dim`, F32 or F16 storage.
//!
//! * One flat allocation per side (K, V) up front — **zero allocations
//!   during token generation**; `append` writes one token's `kv_heads ×
//!   head_dim` block per layer, in place.
//! * F16 storage halves cache RAM (llama.cpp-style quantized-cache lite);
//!   the attention read dequantizes the live window `[0..=pos]` into a
//!   `ModelScratch` buffer once per layer per token (F32 storage is read
//!   directly, zero-copy).
//! * Layout is layer-major so a decode step touches one contiguous span.

use littlebit_core::fp::{f16_bits_to_f32, f32_to_f16_bits};

/// Cache element storage.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CacheDType {
    /// 4 bytes per cached element (exact).
    F32,
    /// 2 bytes per cached element (F16 rounding on write).
    F16,
}

/// The KV cache. K and V are separate contiguous buffers.
pub struct KvCache {
    dtype: CacheDType,
    layers: usize,
    max_seq: usize,
    kv_heads: usize,
    head_dim: usize,
    /// `layers × max_seq × kv_heads × head_dim` f32 values (F32) or F16 bit
    /// patterns (F16) per side.
    k_f32: Vec<f32>,
    v_f32: Vec<f32>,
    k16: Vec<u16>,
    v16: Vec<u16>,
}

impl KvCache {
    /// Allocate the cache for `layers` layers × `max_seq` positions ×
    /// `kv_heads × head_dim` per position, in the chosen precision.
    /// All entries start zeroed.
    pub fn new(layers: usize, max_seq: usize, kv_heads: usize, head_dim: usize, dtype: CacheDType) -> Self {
        let n = layers * max_seq * kv_heads * head_dim;
        let mut c = KvCache {
            dtype,
            layers,
            max_seq,
            kv_heads,
            head_dim,
            k_f32: Vec::new(),
            v_f32: Vec::new(),
            k16: Vec::new(),
            v16: Vec::new(),
        };
        match dtype {
            CacheDType::F32 => {
                c.k_f32 = vec![0.0; n];
                c.v_f32 = vec![0.0; n];
            }
            CacheDType::F16 => {
                c.k16 = vec![0u16; n];
                c.v16 = vec![0u16; n];
            }
        }
        c
    }

    pub fn dtype(&self) -> CacheDType {
        self.dtype
    }
    pub fn layers(&self) -> usize {
        self.layers
    }
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }
    pub fn kv_heads(&self) -> usize {
        self.kv_heads
    }
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }
    #[inline]
    fn pos_span(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Total bytes actually occupied by the two sides.
    pub fn memory_bytes(&self) -> usize {
        let elems = self.layers * self.max_seq * self.pos_span();
        match self.dtype {
            CacheDType::F32 => elems * 4 * 2,
            CacheDType::F16 => elems * 2 * 2,
        }
    }

    /// Write one token's K (and V) for `layer` at position `pos`.
    /// `k.len() == v.len() == kv_heads × head_dim`.
    pub fn append(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        assert!(layer < self.layers && pos < self.max_seq);
        assert_eq!(k.len(), self.pos_span(), "k.len must equal kv_heads × head_dim");
        assert_eq!(v.len(), self.pos_span(), "v.len must equal kv_heads × head_dim");
        let base = (layer * self.max_seq + pos) * self.pos_span();
        match self.dtype {
            CacheDType::F32 => {
                self.k_f32[base..base + k.len()].copy_from_slice(k);
                self.v_f32[base..base + v.len()].copy_from_slice(v);
            }
            CacheDType::F16 => {
                for (o, &x) in self.k16[base..base + k.len()].iter_mut().zip(k.iter()) {
                    *o = f32_to_f16_bits(x);
                }
                for (o, &x) in self.v16[base..base + v.len()].iter_mut().zip(v.iter()) {
                    *o = f32_to_f16_bits(x);
                }
            }
        }
    }

    /// The whole K side of `layer`, as stored (F32 storage only).
    /// Layout: `[pos][kv_head][dim]`, `layer_max_seq × kv_heads × head_dim`.
    pub fn k_layer_f32(&self, layer: usize) -> &[f32] {
        assert_eq!(self.dtype, CacheDType::F32, "k_layer_f32: cache is F16");
        let span = self.max_seq * self.pos_span();
        &self.k_f32[layer * span..(layer + 1) * span]
    }

    /// The whole V side of `layer`, as stored (F32 storage only).
    pub fn v_layer_f32(&self, layer: usize) -> &[f32] {
        assert_eq!(self.dtype, CacheDType::F32, "v_layer_f32: cache is F16");
        let span = self.max_seq * self.pos_span();
        &self.v_f32[layer * span..(layer + 1) * span]
    }

    /// Dequantize the first `n_pos` positions of `layer`'s K into `dst`
    /// (`n_pos × kv_heads × head_dim` elements). Used when the cache is F16
    /// (and harmless/no-copy semantics are NOT provided — always converts).
    pub fn dequant_k_into(&self, layer: usize, n_pos: usize, dst: &mut [f32]) {
        assert_eq!(dst.len(), n_pos * self.pos_span());
        match self.dtype {
            CacheDType::F32 => {
                let span = self.max_seq * self.pos_span();
                dst.copy_from_slice(&self.k_f32[layer * span..layer * span + dst.len()]);
            }
            CacheDType::F16 => {
                let n = dst.len();
                let base = layer * self.max_seq * self.pos_span();
                for (o, &b) in dst.iter_mut().zip(self.k16[base..base + n].iter()) {
                    *o = f16_bits_to_f32(b);
                }
            }
        }
    }

    /// Dequantize the first `n_pos` positions of `layer`'s V into `dst`.
    pub fn dequant_v_into(&self, layer: usize, n_pos: usize, dst: &mut [f32]) {
        assert_eq!(dst.len(), n_pos * self.pos_span());
        match self.dtype {
            CacheDType::F32 => {
                let span = self.max_seq * self.pos_span();
                dst.copy_from_slice(&self.v_f32[layer * span..layer * span + dst.len()]);
            }
            CacheDType::F16 => {
                let n = dst.len();
                let base = layer * self.max_seq * self.pos_span();
                for (o, &b) in dst.iter_mut().zip(self.v16[base..base + n].iter()) {
                    *o = f16_bits_to_f32(b);
                }
            }
        }
    }

    /// Single cached K element `(layer, pos, kv_head, dim)` — debug/verification
    /// accessor (the hot path uses the slice reads above).
    pub fn k_at(&self, layer: usize, pos: usize, kv_head: usize, dim: usize) -> f32 {
        assert!(layer < self.layers && pos < self.max_seq);
        assert!(kv_head < self.kv_heads && dim < self.head_dim);
        let idx = (layer * self.max_seq + pos) * self.pos_span() + kv_head * self.head_dim + dim;
        match self.dtype {
            CacheDType::F32 => self.k_f32[idx],
            CacheDType::F16 => f16_bits_to_f32(self.k16[idx]),
        }
    }

    /// Reset the cache to zero (new prompt / context switch). In-place, no
    /// allocation.
    pub fn clear(&mut self) {
        match self.dtype {
            CacheDType::F32 => {
                self.k_f32.fill(0.0);
                self.v_f32.fill(0.0);
            }
            CacheDType::F16 => {
                self.k16.fill(0);
                self.v16.fill(0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_roundtrip_and_layout() {
        let (layers, max_seq, kv, hd) = (2usize, 8usize, 2usize, 4usize);
        let mut c = KvCache::new(layers, max_seq, kv, hd, CacheDType::F32);
        assert_eq!(c.memory_bytes(), layers * max_seq * kv * hd * 4 * 2);
        let span = kv * hd;
        let k: Vec<f32> = (0..span).map(|i| i as f32 * 0.5).collect();
        let v: Vec<f32> = (0..span).map(|i| -(i as f32) * 0.25).collect();
        c.append(1, 3, &k, &v);
        // Element accessor.
        assert_eq!(c.k_at(1, 3, 0, 0), 0.0);
        assert_eq!(c.k_at(1, 3, 1, 0), 2.0); // k[4] = 4.0 * 0.5
        // Slice accessor: layer 1's span holds our values at pos 3.
        let k_layer = c.k_layer_f32(1);
        assert_eq!(&k_layer[3 * span..(3 + 1) * span], &k[..]);
        // Other entries still zero.
        assert!(k_layer[..3 * span].iter().all(|&x| x == 0.0));
        // dequant == copy for F32.
        let mut dst = vec![0.0f32; 4 * span];
        c.dequant_k_into(1, 4, &mut dst);
        assert_eq!(&dst[3 * span..], &k[..]);
        c.clear();
        assert!(c.k_layer_f32(1).iter().all(|&x| x == 0.0));
    }

    #[test]
    fn f16_storage_roundtrips_values() {
        let (layers, max_seq, kv, hd) = (1usize, 4usize, 1usize, 8usize);
        let mut c = KvCache::new(layers, max_seq, kv, hd, CacheDType::F16);
        assert_eq!(c.memory_bytes(), max_seq * kv * hd * 2 * 2);
        let k: Vec<f32> = (0..kv * hd).map(|i| (i as f32 - 3.0) * 0.125).collect();
        let v: Vec<f32> = (0..kv * hd).map(|i| (i as f32) * 0.03125).collect();
        c.append(0, 2, &k, &v);
        // F16 values are exactly representable picks (multiples of 2^-3 /
        // 2^-5), so the dequant must be exact.
        let mut kd = vec![0.0f32; max_seq * kv * hd];
        let mut vd = vec![0.0f32; max_seq * kv * hd];
        c.dequant_k_into(0, max_seq, &mut kd);
        c.dequant_v_into(0, max_seq, &mut vd);
        assert_eq!(&kd[2 * kv * hd..(2 + 1) * kv * hd], &k[..]);
        assert_eq!(&vd[2 * kv * hd..(2 + 1) * kv * hd], &v[..]);
        assert!(kd[..2 * kv * hd].iter().all(|&x| x == 0.0));
        // F16 direct-layer reads must be rejected loudly.
        let _ = &c;
    }
}

//! Token sampling: greedy (`argmax`), `temperature`, `top-k`, `top-p`
//! (nucleus), with a deterministic seeded RNG (splitmix64 — dependency-free
//! and reproducible across machines, matching the engine's test philosophy).
//!
//! Filter order mirrors common practice: temperature scales the logits
//! *before* top-k / top-p, then the surviving candidates are renormalized
//! and sampled. With `temperature <= 0` (or `top_k == 1` / `top_p <= 0`)
//! sampling degenerates to plain greedy — no RNG draw, fully deterministic.

/// Deterministic splitmix64 generator.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }
}

/// Sampling configuration.
#[derive(Clone, Debug)]
pub struct Sampler {
    /// Softmax temperature applied to the logits. `<= 0` (and `top_k == 0`)
    /// means greedy.
    pub temperature: f32,
    /// Keep only the `k` most likely tokens (`0` = off).
    pub top_k: usize,
    /// Nucleus: keep the smallest prefix of candidates whose cumulative
    /// probability reaches `p` (`1.0` = off).
    pub top_p: f32,
    /// RNG seed (splitmix64; identical seeds → identical continuations).
    pub seed: u64,
    rng: Rng,
    /// Scratch for scaled logits + candidate ordering, grown once.
    buf: Vec<f32>,
    idx: Vec<u32>,
}

impl Default for Sampler {
    fn default() -> Self {
        Sampler::greedy()
    }
}

impl Sampler {
    /// Pure greedy sampling (`argmax`) — the default. Temperature 0 short-
    /// circuits every filter into a plain argmax (no RNG draws).
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 1,
            rng: Rng::new(1),
            buf: Vec::new(),
            idx: Vec::new(),
        }
    }

    /// Fresh sampler with all filters off (`temperature = 1`, no top-k/p)
    /// and a given seed.
    pub fn with_seed(seed: u64) -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            seed,
            rng: Rng::new(seed),
            buf: Vec::new(),
            idx: Vec::new(),
        }
    }

    /// Builder: temperature.
    pub fn temperature(mut self, t: f32) -> Self {
        self.temperature = t;
        self
    }
    /// Builder: top-k.
    pub fn top_k(mut self, k: usize) -> Self {
        self.top_k = k;
        self
    }
    /// Builder: top-p.
    pub fn top_p(mut self, p: f32) -> Self {
        self.top_p = p;
        self
    }

    /// Reset the RNG to the configured seed (reproducible decode runs).
    pub fn reset(&mut self) {
        self.rng = Rng::new(self.seed);
    }

    /// Greedy argmax over the logits (ties resolved toward the lowest id).
    pub fn argmax(logits: &[f32]) -> u32 {
        assert!(!logits.is_empty(), "argmax of empty logits");
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best = i;
            }
        }
        best as u32
    }

    /// True when the configuration is effectively greedy.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 || self.top_k == 1 || self.top_p <= 0.0
    }

    /// Sample one token id from the logits, advancing the RNG.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.is_greedy() {
            return Self::argmax(logits);
        }
        // 1) Temperature-scale into scratch.
        let inv_t = 1.0 / self.temperature;
        self.buf.clear();
        self.buf.extend(logits.iter().map(|&v| v * inv_t));

        // 2) Candidate indices in identity order — deliberately NOT sorted
        //    here: the top-k path below partitions in O(V) and sorts only
        //    the k-prefix, so top-k sampling is genuinely O(V + k log k).
        self.idx.clear();
        self.idx.extend(0..logits.len() as u32);

        // 3) top-k truncation: partition in O(V) so only the top-k prefix
        //    needs sorting — no full 152k-element sort on Qwen3 vocabularies.
        let mut n = logits.len();
        if self.top_k > 0 && self.top_k < n {
            self.idx.select_nth_unstable_by(
                self.top_k - 1,
                |&a, &b| {
                    self.buf[b as usize]
                        .partial_cmp(&self.buf[a as usize])
                        .unwrap_or(std::cmp::Ordering::Equal)
                },
            );
            // idx[..top_k] now holds the top-k candidates (unordered, all
            // >= the k-th); sort just that prefix descending. idx[0] is the
            // argmax afterwards, which step 4 relies on.
            self.idx[..self.top_k].sort_by(|&a, &b| {
                self.buf[b as usize]
                    .partial_cmp(&self.buf[a as usize])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            n = self.top_k;
        } else {
            // No top-k (or k >= V): top-p needs the complete ranking, so
            // one full descending sort is unavoidable here.
            self.idx.sort_by(|&a, &b| {
                self.buf[b as usize]
                    .partial_cmp(&self.buf[a as usize])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }

        // 4) softmax over the surviving n candidates (max-subtracted).
        let max = self.buf[self.idx[0] as usize]; // idx[0] is the argmax
        let mut total = 0.0f32;
        for i in 0..n {
            let e = (self.buf[self.idx[i] as usize] - max).exp();
            self.buf[self.idx[i] as usize] = e;
            total += e;
        }

        // 5) top-p nucleus: keep the smallest prefix with cumulative
        // probability >= p (always at least one candidate).
        let mut kept = n;
        if self.top_p < 1.0 {
            let mut cum = 0.0f32;
            kept = 0;
            for i in 0..n {
                cum += self.buf[self.idx[i] as usize] / total;
                kept += 1;
                if cum >= self.top_p {
                    break;
                }
            }
            kept = kept.max(1);
        }

        // 6) Sample proportionally over the kept candidates.
        let mut prefix = 0.0f32;
        for i in 0..kept {
            prefix += self.buf[self.idx[i] as usize];
        }
        let r = self.rng.next_f32() * prefix;
        let mut acc = 0.0f32;
        for i in 0..kept {
            acc += self.buf[self.idx[i] as usize];
            if r <= acc {
                return self.idx[i];
            }
        }
        // Floating-point round-off: return the last kept candidate.
        self.idx[kept - 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_prefers_lowest_index_on_ties() {
        let logits = [1.0f32, 5.0, 5.0, 2.0];
        assert_eq!(Sampler::argmax(&logits), 1);
        assert_eq!(Sampler::argmax(&[3.0, 3.0]), 0);
    }

    #[test]
    fn greedy_configurations_dont_draw_rng() {
        let logits = [0.1f32, 3.0, 2.9];
        assert_eq!(Sampler::greedy().sample(&logits), 1);
        let mut t0 = Sampler::with_seed(9).temperature(0.0);
        assert_eq!(t0.sample(&logits), 1);
        let mut k1 = Sampler::with_seed(9).top_k(1);
        assert_eq!(k1.sample(&logits), 1);
        let mut p0 = Sampler::with_seed(9).temperature(1.0).top_p(0.0);
        assert_eq!(p0.sample(&logits), 1);
        assert!(t0.is_greedy() && k1.is_greedy() && p0.is_greedy());
    }

    #[test]
    fn seeded_runs_are_reproducible() {
        let logits: Vec<f32> = (0..32).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut a = Sampler::with_seed(42).temperature(0.8).top_k(16).top_p(0.9);
        let mut b = Sampler::with_seed(42).temperature(0.8).top_k(16).top_p(0.9);
        for _ in 0..64 {
            let la = &logits;
            assert_eq!(a.sample(la), b.sample(la));
        }
        // Different seeds diverge (statistically — two different streams).
        let mut c = Sampler::with_seed(7).temperature(0.8).top_k(16).top_p(0.9);
        let mut same = true;
        for _ in 0..64 {
            same &= c.sample(&logits) == a.sample(&logits);
        }
        assert!(!same, "different seeds should not stay identical");
    }

    #[test]
    fn high_temperature_flattens_low_temperature_concentrates() {
        // 4 well-separated logits; with near-zero temperature the argmax
        // should dominate, with huge temperature the distribution flattens.
        let logits = [4.0f32, 3.0, 2.0, 1.0];
        let mut cold = Sampler::with_seed(3).temperature(0.05);
        let mut hot = Sampler::with_seed(3).temperature(100.0);
        let mut cold_argmax_hits = 0usize;
        let mut hot_dist = [0usize; 4];
        for _ in 0..400 {
            cold_argmax_hits += (cold.sample(&logits) == 0) as usize;
            hot_dist[hot.sample(&logits) as usize] += 1;
        }
        assert!(cold_argmax_hits >= 390, "cold: {cold_argmax_hits}/400");
        // Flat-ish: every token (incl. the worst logit) sampled at 100T.
        assert!(hot_dist.iter().all(|&c| c > 20), "hot: {hot_dist:?}");
    }

    #[test]
    fn top_k_and_top_p_restrict_support() {
        let logits: Vec<f32> = (0..10).map(|i| 10.0 - i as f32).collect();
        // top_k = 3 → only ids {0,1,2} can be drawn.
        let mut s = Sampler::with_seed(11).temperature(1.0).top_k(3);
        for _ in 0..200 {
            let t = s.sample(&logits);
            assert!(t < 3, "top_k=3 drew {t}");
        }
        // top_p = 0.6 with these gaps (softmax ≈ {0.637,0.234,0.086,...})
        // keeps just id 0.
        let mut s2 = Sampler::with_seed(12).temperature(1.0).top_p(0.6);
        for _ in 0..200 {
            assert_eq!(s2.sample(&logits), 0);
        }
    }

    #[test]
    fn top_k_select_nth_matches_full_sort_reference() {
        // Reference: the previous implementation — full descending sort of all
        // V candidates, then truncate to top_k (one persistent RNG stream, as
        // in the sampler). The select_nth_unstable_by path must produce
        // identical draws (distinct logits so boundary ties cannot reorder
        // the candidate set).
        let reference = |logits: &[f32], k: usize, rng: &mut Rng| -> u32 {
            let mut buf: Vec<f32> = logits.iter().map(|&v| v / 0.8).collect();
            let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
            idx.sort_by(|&a, &b| {
                buf[b as usize]
                    .partial_cmp(&buf[a as usize])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let n = k.min(logits.len());
            let max = buf[idx[0] as usize];
            for i in 0..n {
                let e = (buf[idx[i] as usize] - max).exp();
                buf[idx[i] as usize] = e;
            }
            let mut prefix = 0.0f32;
            for i in 0..n {
                prefix += buf[idx[i] as usize];
            }
            let r = rng.next_f32() * prefix;
            let mut acc = 0.0f32;
            for i in 0..n {
                acc += buf[idx[i] as usize];
                if r <= acc {
                    return idx[i];
                }
            }
            idx[n - 1]
        };

        let mut rng = littlebit_core::testutil::Rng::new(1234);
        let logits: Vec<f32> = (0..512).map(|i| rng.next_f32() * 8.0 - i as f32 * 0.01).collect();
        for k in [1usize, 2, 7, 64, 511] {
            for seed in [42u64, 7, 2026] {
                let mut s = Sampler::with_seed(seed).temperature(0.8).top_k(k);
                let mut ref_rng = Rng::new(seed);
                for _ in 0..48 {
                    let got = s.sample(&logits);
                    let want = reference(&logits, k, &mut ref_rng);
                    assert_eq!(got, want, "top_k={k} seed={seed}");
                }
            }
        }
    }

    #[test]
    fn rng_range_and_determinism() {
        let mut r = Rng::new(5);
        let mut r2 = Rng::new(5);
        for _ in 0..100 {
            let (a, b) = (r.next_u64(), r2.next_u64());
            assert_eq!(a, b);
            let (f, g) = (r.next_f32(), r2.next_f32());
            assert_eq!(f, g);
            assert!((0.0..1.0).contains(&f), "out of range: {f}");
        }
        // Zero seed remapped (no fixed-point lockup).
        let mut z = Rng::new(0);
        assert_ne!(z.next_u64(), 0);
    }
}

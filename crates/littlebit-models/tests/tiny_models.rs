//! Phase 3 integration tests: synthetic **tiny Llama-3** and **tiny Qwen3
//! (with QK-Norm)** models are built in memory, written as `.lbit` files,
//! mmap'd back zero-copy, and run through multi-token prefill +
//! autoregressive decode — asserting deterministic logits parity against a
//! dense FP32 reference forward pass that materializes
//! `Ŵ = Σ_p diag(h)·U_b·diag(l)·V_bᵀ·diag(g)` explicitly.
//!
//! Tolerances (per spec): `< 1e-3` for scalar / portable backends, `< 2e-2`
//! for the AVX2 INT8-LUT kernel.

#![allow(clippy::many_single_char_names)] // h, l, g, U, V are the paper's names
#![allow(clippy::type_complexity)] // synthetic-spec tuples are data, not logic

use littlebit_core::bitmatrix::BitMatrix;
use littlebit_core::bitpacking::pad_to_64;
use littlebit_core::fp::{f16_bits_to_f32, f32_to_f16_bits};
use littlebit_core::testutil::Rng;
use littlebit_core::DType;
use littlebit_format::meta::{LayerDims, LittleBitMeta, ModelMeta};
use littlebit_format::q8::{quantize_matrix, Q8TensorView};
use littlebit_format::writer::{write_lbit, TensorWrite};
use littlebit_format::LbitFile;
use littlebit_kernels::dispatch::{avx2_available, Backend};
use littlebit_models::kv::CacheDType;
use littlebit_models::model::{LittleBitModel, ModelOpts};
use littlebit_models::ops::{rms_norm_per_head, rope_apply, RopeTable};
use littlebit_models::sampler::Sampler;
use littlebit_models::Architecture;

// ---------------------------------------------------------------------------
// Synthetic model specification (originals, pre-storage)
// ---------------------------------------------------------------------------

struct PathOrig {
    h: Vec<f32>,
    u: Vec<i8>, // d_out × r
    l: Vec<f32>,
    v: Vec<i8>, // r × d_in (V^T rows)
    g: Vec<f32>,
}

struct ProjOrig {
    prefix: String,
    d_in: usize,
    d_out: usize,
    paths: Vec<PathOrig>,
}

struct TinySpec {
    arch: &'static str,
    hidden: usize,
    layers: usize,
    inter: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    vocab: usize,
    theta: f64,
    eps: f64,
    qk_norm: bool,
    tie: bool,
    embed_q8: bool,
    /// Corrupt `meta.hidden_size` on purpose (dimension-audit test).
    meta_hidden_override: Option<usize>,
    /// Per layer: 7 projections in [q, k, v, o, gate, up, down] order.
    layers_projs: Vec<Vec<ProjOrig>>,
    attn_norms: Vec<Vec<f32>>,
    mlp_norms: Vec<Vec<f32>>,
    q_norms: Vec<Vec<f32>>,
    k_norms: Vec<Vec<f32>>,
    final_norm: Vec<f32>,
    embed: Vec<f32>, // vocab × hidden
    head: Vec<f32>,  // vocab × hidden (unused when tied)
}

fn random_path(rng: &mut Rng, d_out: usize, r: usize, d_in: usize) -> PathOrig {
    PathOrig {
        h: (0..d_out).map(|_| rng.next_f32_01() * 1.5 + 0.25).collect(),
        u: (0..d_out * r).map(|_| rng.next_sign()).collect(),
        // `l` is kept small so the LittleBit contributions sit at realistic
        // sub-1-bit scale under an embedding-anchored residual stream: the
        // AVX2 INT8-LUT tolerance (< 2e-2 ABSOLUTE) is calibrated for
        // typical-magnitude models, so the synthetic logits must be too.
        l: (0..r).map(|_| rng.next_f32_01() * 0.005).collect(),
        v: (0..r * d_in).map(|_| rng.next_sign()).collect(),
        g: (0..d_in).map(|_| rng.next_f32_01() * 1.5 + 0.25).collect(),
    }
}

fn random_proj(
    rng: &mut Rng,
    prefix: String,
    d_in: usize,
    d_out: usize,
    r: usize,
    p: usize,
) -> ProjOrig {
    ProjOrig {
        prefix,
        d_in,
        d_out,
        paths: (0..p).map(|_| random_path(rng, d_out, r, d_in)).collect(),
    }
}

fn build_spec(arch: &'static str, qk_norm: bool, tie: bool, embed_q8: bool, seed: u64) -> TinySpec {
    let mut rng = Rng::new(seed);
    let hidden = 64usize;
    let layers = 2usize;
    let inter = 176usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 16usize;
    let vocab = 96usize;
    let q_dim = heads * head_dim; // 64
    let kv_dim = kv_heads * head_dim; // 32
    let theta: f64 = if arch == "llama2" { 10_000.0 } else { 500_000.0 };

    let mut layers_projs = Vec::new();
    for li in 0..layers {
        let lp = format!("model.layers.{li}");
        layers_projs.push(vec![
            random_proj(&mut rng, format!("{lp}.self_attn.q_proj"), hidden, q_dim, 32, 2),
            random_proj(&mut rng, format!("{lp}.self_attn.k_proj"), hidden, kv_dim, 32, 2),
            random_proj(&mut rng, format!("{lp}.self_attn.v_proj"), hidden, kv_dim, 32, 2),
            random_proj(&mut rng, format!("{lp}.self_attn.o_proj"), q_dim, hidden, 32, 2),
            random_proj(&mut rng, format!("{lp}.mlp.gate_proj"), hidden, inter, 48, 2),
            random_proj(&mut rng, format!("{lp}.mlp.up_proj"), hidden, inter, 48, 2),
            random_proj(&mut rng, format!("{lp}.mlp.down_proj"), inter, hidden, 48, 2),
        ]);
    }

    let norm = |rng: &mut Rng| (0..hidden).map(|_| rng.next_f32_01() + 0.5).collect::<Vec<f32>>();
    let qkn = |rng: &mut Rng| {
        (0..head_dim)
            .map(|_| rng.next_f32_01() + 0.5)
            .collect::<Vec<f32>>()
    };
    let attn_norms: Vec<Vec<f32>> = (0..layers).map(|_| norm(&mut rng)).collect();
    let mlp_norms: Vec<Vec<f32>> = (0..layers).map(|_| norm(&mut rng)).collect();
    let (q_norms, k_norms) = if qk_norm {
        (
            (0..layers).map(|_| qkn(&mut rng)).collect::<Vec<Vec<f32>>>(),
            (0..layers).map(|_| qkn(&mut rng)).collect::<Vec<Vec<f32>>>(),
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let final_norm: Vec<f32> = (0..hidden).map(|_| rng.next_f32_01() + 0.5).collect();
    let embed: Vec<f32> = (0..vocab * hidden).map(|_| rng.next_f32() * 0.07).collect();
    let head: Vec<f32> = (0..vocab * hidden).map(|_| rng.next_f32() * 0.07).collect();

    TinySpec {
        arch,
        hidden,
        layers,
        inter,
        heads,
        kv_heads,
        head_dim,
        vocab,
        theta,
        eps: 1e-5,
        qk_norm,
        tie,
        embed_q8,
        meta_hidden_override: None,
        layers_projs,
        attn_norms,
        mlp_norms,
        q_norms,
        k_norms,
        final_norm,
        embed,
        head,
    }
}

// ---------------------------------------------------------------------------
// .lbit writer for a TinySpec (F16 h/g, F32 l, Bit1 factors, F16/Q8 embed)
// ---------------------------------------------------------------------------

fn f16_round(v: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(v))
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .map(|&v| f32_to_f16_bits(v))
        .flat_map(|b| b.to_le_bytes())
        .collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn write_spec(path: &std::path::Path, spec: &TinySpec) {
    let mut meta = ModelMeta {
        arch: spec.arch.to_string(),
        hidden_size: spec.meta_hidden_override.unwrap_or(spec.hidden),
        num_hidden_layers: spec.layers,
        intermediate_size: spec.inter,
        num_attention_heads: spec.heads,
        num_key_value_heads: spec.kv_heads,
        head_dim: spec.head_dim,
        vocab_size: spec.vocab,
        max_position_embeddings: 256,
        rope_theta: spec.theta,
        rms_norm_eps: spec.eps,
        tie_word_embeddings: spec.tie,
        qk_norm: spec.qk_norm,
        embed_dtype: if spec.embed_q8 { DType::Q8_0 } else { DType::F16 },
        littlebit: LittleBitMeta {
            num_paths: 2,
            path_names: vec!["pri".into(), "res".into()],
            layers: Default::default(),
        },
        ..Default::default()
    };
    if !spec.tie {
        meta.head_dtype = DType::F16;
    }

    let mut tensors: Vec<TensorWrite<'static>> = Vec::new();
    for (li, projs) in spec.layers_projs.iter().enumerate() {
        let lp = format!("model.layers.{li}");
        for proj in projs {
            let d_in_padded = pad_to_64(proj.d_in);
            for (p, po) in proj.paths.iter().enumerate() {
                let r = po.l.len();
                let r_padded = pad_to_64(r);
                tensors.push(TensorWrite::bytes(
                    &format!("{}.h.{p}", proj.prefix),
                    DType::F16,
                    proj.d_out as u64,
                    0,
                    f16_bytes(&po.h),
                ));
                let u = BitMatrix::from_signs_padded(&po.u, proj.d_out, proj.d_out, r, r_padded);
                tensors.push(TensorWrite::bytes(
                    &format!("{}.U_b.{p}", proj.prefix),
                    DType::Bit1,
                    proj.d_out as u64,
                    r_padded as u64,
                    u.as_bytes().to_vec(),
                ));
                let mut l = po.l.clone();
                l.resize(r_padded, 0.0);
                tensors.push(TensorWrite::bytes(
                    &format!("{}.l.{p}", proj.prefix),
                    DType::F32,
                    r_padded as u64,
                    0,
                    f32_bytes(&l),
                ));
                let v = BitMatrix::from_signs_padded(&po.v, r, r_padded, proj.d_in, d_in_padded);
                tensors.push(TensorWrite::bytes(
                    &format!("{}.V_b.{p}", proj.prefix),
                    DType::Bit1,
                    r_padded as u64,
                    d_in_padded as u64,
                    v.as_bytes().to_vec(),
                ));
                let mut g = po.g.clone();
                g.resize(d_in_padded, 0.0);
                tensors.push(TensorWrite::bytes(
                    &format!("{}.g.{p}", proj.prefix),
                    DType::F16,
                    d_in_padded as u64,
                    0,
                    f16_bytes(&g),
                ));
            }
            meta.littlebit.layers.insert(
                proj.prefix.clone(),
                LayerDims {
                    d_in: proj.d_in,
                    d_out: proj.d_out,
                    ranks: [
                        proj.paths[0].l.len(),
                        proj.paths[1].l.len(),
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ],
                    n_paths: proj.paths.len(),
                },
            );
        }
        // Norm weights (F16, 1-D).
        tensors.push(TensorWrite::bytes(
            &format!("{lp}.input_layernorm.weight"),
            DType::F16,
            spec.hidden as u64,
            0,
            f16_bytes(&spec.attn_norms[li]),
        ));
        tensors.push(TensorWrite::bytes(
            &format!("{lp}.post_attention_layernorm.weight"),
            DType::F16,
            spec.hidden as u64,
            0,
            f16_bytes(&spec.mlp_norms[li]),
        ));
        if spec.qk_norm {
            tensors.push(TensorWrite::bytes(
                &format!("{lp}.self_attn.q_norm.weight"),
                DType::F16,
                spec.head_dim as u64,
                0,
                f16_bytes(&spec.q_norms[li]),
            ));
            tensors.push(TensorWrite::bytes(
                &format!("{lp}.self_attn.k_norm.weight"),
                DType::F16,
                spec.head_dim as u64,
                0,
                f16_bytes(&spec.k_norms[li]),
            ));
        }
    }
    tensors.push(TensorWrite::bytes(
        "model.norm.weight",
        DType::F16,
        spec.hidden as u64,
        0,
        f16_bytes(&spec.final_norm),
    ));
    // Embeddings: F16 or Q8_0 (block quantized by the format's own packer).
    if spec.embed_q8 {
        let bytes = quantize_matrix(&spec.embed, spec.vocab, spec.hidden);
        tensors.push(TensorWrite::bytes(
            "model.embed_tokens.weight",
            DType::Q8_0,
            spec.vocab as u64,
            spec.hidden as u64,
            bytes,
        ));
    } else {
        tensors.push(TensorWrite::bytes(
            "model.embed_tokens.weight",
            DType::F16,
            spec.vocab as u64,
            spec.hidden as u64,
            f16_bytes(&spec.embed),
        ));
    }
    if !spec.tie {
        tensors.push(TensorWrite::bytes(
            "lm_head.weight",
            DType::F16,
            spec.vocab as u64,
            spec.hidden as u64,
            f16_bytes(&spec.head),
        ));
    }

    write_lbit(path, &mut meta, tensors).unwrap();
}

// ---------------------------------------------------------------------------
// Dense FP32/f64 reference (materializes Ŵ explicitly)
// ---------------------------------------------------------------------------

/// Dense dequantized weight of one projection:
/// `Ŵ = Σ_p diag(h)·U·diag(l)·V^T·diag(g)` with `h`/`g` F16-rounded (as
/// stored) and `l` exact F32.
fn dense_proj(proj: &ProjOrig) -> Vec<f32> {
    let (d_out, d_in) = (proj.d_out, proj.d_in);
    let mut w = vec![0.0f32; d_out * d_in];
    for po in &proj.paths {
        let r = po.l.len();
        for i in 0..d_out {
            let h = f16_round(po.h[i]);
            for j in 0..d_in {
                let g = f16_round(po.g[j]);
                let mut acc = 0.0f64;
                for k in 0..r {
                    // U_b[i, k] · l_k · V_b^T[k, j]
                    let u = if po.u[i * r + k] > 0 { 1.0f64 } else { -1.0 };
                    let v = if po.v[k * d_in + j] > 0 { 1.0f64 } else { -1.0 };
                    acc += u * po.l[k] as f64 * v;
                }
                w[i * d_in + j] += (h as f64 * acc * g as f64) as f32;
            }
        }
    }
    w
}

/// Stored (post-quantization) embedding row, as the engine sees it.
fn stored_embed_row(spec: &TinySpec, token: usize, out: &mut [f32]) {
    if spec.embed_q8 {
        // Quantize → dequantize exactly like the file does.
        let bytes = quantize_matrix(&spec.embed, spec.vocab, spec.hidden);
        let view = Q8TensorView::new(&bytes, spec.vocab, spec.hidden).unwrap();
        view.dequant_row(token, out);
    } else {
        for (j, o) in out.iter_mut().enumerate() {
            *o = f16_round(spec.embed[token * spec.hidden + j]);
        }
    }
}

/// Full dense reference forward over `tokens` (f64 math throughout),
/// returning the **last token's** logits. Re-implements RMSNorm / RoPE /
/// softmax / SwiGLU independently of the engine's `ops` (only the
/// unit-tested `rms_norm_per_head` is shared, since its HF pairing is
/// verified separately).
fn dense_forward(spec: &TinySpec, tokens: &[u32]) -> Vec<f32> {
    let hidden = spec.hidden;
    let (heads, kv_heads, hd) = (spec.heads, spec.kv_heads, spec.head_dim);
    let q_dim = heads * hd;
    let kv_dim = kv_heads * hd;
    let inter = spec.inter;
    let eps = spec.eps;

    // Materialize all dense weights once.
    let dense: Vec<Vec<Vec<f32>>> = spec
        .layers_projs
        .iter()
        .map(|projs| projs.iter().map(dense_proj).collect())
        .collect();
    let matvec = |w: &[f32], d_in: usize, x: &[f32]| -> Vec<f32> {
        let d_out = w.len() / d_in;
        (0..d_out)
            .map(|i| {
                let mut acc = 0.0f64;
                for j in 0..d_in {
                    acc += w[i * d_in + j] as f64 * x[j] as f64;
                }
                acc as f32
            })
            .collect()
    };

    let rms = |x: &[f32], w: &[f32]| -> Vec<f32> {
        let sum: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
        let inv = 1.0 / (sum / x.len() as f64 + eps).sqrt();
        x.iter()
            .zip(w.iter())
            .map(|(&v, &wi)| ((v as f64 * inv) * wi as f64) as f32)
            .collect()
    };
    let rope = |x: &mut [f32], pos: usize| {
        let half = hd / 2;
        let mut h = 0usize;
        while h * hd < x.len() {
            for j in 0..half {
                let freq = spec.theta.powf(-2.0 * j as f64 / hd as f64);
                let angle = pos as f64 * freq;
                let (c, s) = (angle.cos(), angle.sin());
                let x1 = x[h * hd + j] as f64;
                let x2 = x[h * hd + j + half] as f64;
                x[h * hd + j] = (x1 * c - x2 * s) as f32;
                x[h * hd + j + half] = (x2 * c + x1 * s) as f32;
            }
            h += 1;
        }
    };

    // Hidden states for all tokens (stateless full recompute).
    let mut xs: Vec<Vec<f32>> = Vec::with_capacity(tokens.len());
    for &t in tokens {
        let mut row = vec![0.0f32; hidden];
        stored_embed_row(spec, t as usize, &mut row);
        xs.push(row);
    }

    for li in 0..spec.layers {
        let lw = &dense[li];
        let attn_norm: Vec<f32> = spec.attn_norms[li].iter().map(|&v| f16_round(v)).collect();
        let mlp_norm: Vec<f32> = spec.mlp_norms[li].iter().map(|&v| f16_round(v)).collect();
        let qn: Vec<f32> = if spec.qk_norm {
            spec.q_norms[li].iter().map(|&v| f16_round(v)).collect()
        } else {
            Vec::new()
        };
        let kn: Vec<f32> = if spec.qk_norm {
            spec.k_norms[li].iter().map(|&v| f16_round(v)).collect()
        } else {
            Vec::new()
        };

        // K/V for all tokens computed from the layer-entry hidden states.
        let mut k_cache: Vec<Vec<f32>> = vec![vec![0.0; kv_dim]; tokens.len()];
        let mut v_cache: Vec<Vec<f32>> = vec![vec![0.0; kv_dim]; tokens.len()];
        for (t, x) in xs.iter().enumerate() {
            let xn = rms(x, &attn_norm);
            let mut q = matvec(&lw[0], hidden, &xn);
            let mut k = matvec(&lw[1], hidden, &xn);
            let v = matvec(&lw[2], hidden, &xn);
            if spec.qk_norm {
                rms_norm_per_head(&mut q, heads, hd, &qn, eps as f32);
                rms_norm_per_head(&mut k, kv_heads, hd, &kn, eps as f32);
            }
            rope(&mut q, t);
            rope(&mut k, t);
            k_cache[t] = k;
            v_cache[t] = v;
        }

        // Attention + MLP per token (causal: token t sees 0..=t).
        // (index loop: the body mutates xs[t] below — an iterator borrow
        // would be rejected by the borrow checker)
        #[allow(clippy::needless_range_loop)]
        for t in 0..tokens.len() {
            let xn = rms(&xs[t], &attn_norm);
            let mut q = matvec(&lw[0], hidden, &xn);
            if spec.qk_norm {
                rms_norm_per_head(&mut q, heads, hd, &qn, eps as f32);
            }
            rope(&mut q, t);

            let scale = 1.0 / (hd as f64).sqrt();
            let mut attn = vec![0.0f32; q_dim];
            for h in 0..heads {
                let kvh = h / (heads / kv_heads);
                let mut scores: Vec<f64> = Vec::with_capacity(t + 1);
                for kc in k_cache.iter().take(t + 1) {
                    let mut acc = 0.0f64;
                    for d in 0..hd {
                        acc += q[h * hd + d] as f64 * kc[kvh * hd + d] as f64;
                    }
                    scores.push(acc * scale);
                }
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let total: f64 = exps.iter().sum();
                for d in 0..hd {
                    let mut acc = 0.0f64;
                    for (j, &e) in exps.iter().enumerate() {
                        acc += e / total * v_cache[j][kvh * hd + d] as f64;
                    }
                    attn[h * hd + d] = acc as f32;
                }
            }
            let o = matvec(&lw[3], q_dim, &attn);
            for i in 0..hidden {
                xs[t][i] += o[i];
            }

            // MLP.
            let xn2 = rms(&xs[t], &mlp_norm);
            let gate = matvec(&lw[4], hidden, &xn2);
            let up = matvec(&lw[5], hidden, &xn2);
            let act: Vec<f32> = gate
                .iter()
                .zip(up.iter())
                .map(|(&g_, &u_)| {
                    let s = 1.0 / (1.0 + (-(g_ as f64)).exp());
                    ((g_ as f64) * s * (u_ as f64)) as f32
                })
                .collect();
            let down = matvec(&lw[6], inter, &act);
            for i in 0..hidden {
                xs[t][i] += down[i];
            }
        }
    }

    // Final norm + head on the last token.
    let last = &xs[tokens.len() - 1];
    let fnorm: Vec<f32> = spec.final_norm.iter().map(|&v| f16_round(v)).collect();
    let xn = rms(last, &fnorm);
    let head_row = |t: usize| -> Vec<f32> {
        if spec.tie {
            let mut row = vec![0.0f32; hidden];
            stored_embed_row(spec, t, &mut row);
            row
        } else {
            (0..hidden)
                .map(|j| f16_round(spec.head[t * hidden + j]))
                .collect()
        }
    };
    (0..spec.vocab)
        .map(|t| {
            let row = head_row(t);
            let mut acc = 0.0f64;
            for j in 0..hidden {
                acc += row[j] as f64 * xn[j] as f64;
            }
            acc as f32
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn tmpdir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join("lbit-models-test");
    std::fs::create_dir_all(&d).unwrap();
    d.join(name)
}

// ---------------------------------------------------------------------------
// The parity drivers
// ---------------------------------------------------------------------------

fn run_parity(label: &str, spec: &TinySpec, backend: Backend, tol: f32) {
    let path = tmpdir(&format!("tiny-{label}-{:?}", backend)).with_extension("lbit");
    write_spec(&path, spec);

    let file = LbitFile::open(&path).unwrap();
    #[cfg(feature = "mmap")]
    assert!(file.is_mapped(), "weights must come straight from the mmap");

    let opts = ModelOpts::default().backend(backend).max_seq(64);
    let mut model = LittleBitModel::from_file(&file, &opts).unwrap();
    assert_eq!(model.backend(), backend);
    let arch = match spec.arch {
        "llama2" => Architecture::Llama2,
        "qwen3" => Architecture::Qwen3,
        _ => Architecture::Llama3,
    };
    assert_eq!(model.config().arch, arch);

    let tokens = [5u32, 17, 3, 9, 21];
    let extra = [33u32, 8, 40];

    // (1) Multi-token prefill parity.
    let logits = model.forward_tokens(&tokens, 0);
    let reference = dense_forward(spec, &tokens);
    let d = max_abs_diff(logits, &reference);
    assert!(
        d < tol,
        "{label}/{backend}: prefill max|Δlogits| = {d:.3e} >= {tol:.0e}"
    );

    // (2) Single-token decode on top of the KV cache (position = prompt len).
    let logits_d = model.forward_token(extra[0], tokens.len());
    let mut full = tokens.to_vec();
    full.push(extra[0]);
    let reference_d = dense_forward(spec, &full);
    let d2 = max_abs_diff(logits_d, &reference_d);
    assert!(
        d2 < tol,
        "{label}/{backend}: decode max|Δlogits| = {d2:.3e} >= {tol:.0e}"
    );

    // (3) Continued decode (token-by-token) must keep matching a stateless
    // dense recompute — the KV-cache contract.
    let mut seq = full.clone();
    for (i, &tk) in extra[1..].iter().enumerate() {
        let lg = model.forward_token(tk, seq.len());
        seq.push(tk);
        let r = dense_forward(spec, &seq);
        let d3 = max_abs_diff(lg, &r);
        assert!(
            d3 < tol,
            "{label}/{backend}: continued decode step {i} max|Δ| = {d3:.3e}"
        );
    }
    assert_eq!(model.last_logits().len(), spec.vocab);

    // (4) Autoregressive greedy continuation: engine vs dense reference.
    let prompt = [2u32, 11, 7];
    let engine = {
        let mut m2 = LittleBitModel::from_file(&file, &opts).unwrap();
        m2.forward_tokens(&prompt, 0);
        let mut out = Vec::new();
        let mut next = Sampler::argmax(m2.last_logits());
        out.push(next);
        for pos in prompt.len()..prompt.len() + 4 {
            let lg = m2.forward_token(next, pos);
            next = Sampler::argmax(lg);
            out.push(next);
        }
        out
    };
    let mut ref_seq = prompt.to_vec();
    let mut ref_out = Vec::new();
    for _ in 0..5 {
        let lg = dense_forward(spec, &ref_seq);
        let t = Sampler::argmax(&lg);
        ref_out.push(t);
        ref_seq.push(t);
    }
    assert_eq!(
        engine, ref_out,
        "{label}/{backend}: greedy continuation diverged"
    );

    // (5) Zero-allocation decode loop: pointers stable across 10 tokens.
    {
        let mut m3 = LittleBitModel::from_file(&file, &opts).unwrap();
        m3.forward_tokens(&prompt, 0);
        let before = m3.scratch().stable_ptrs();
        let mut tok = Sampler::argmax(m3.last_logits());
        for pos in prompt.len()..prompt.len() + 10 {
            let lg = m3.forward_token(tok, pos);
            tok = Sampler::argmax(lg);
        }
        let after = m3.scratch().stable_ptrs();
        assert_eq!(
            before, after,
            "{label}: decode loop reallocated scratch buffers"
        );
    }

    // (6) F16 KV cache: same model, half cache RAM — logits close to the
    // F32-cache run (F16 rounding of cached K/V on top of the backend's own
    // error: 1e-2 for exact tiers, 3e-2 for the INT8-LUT tier).
    {
        let drift_tol = if backend.is_simd() { 3e-2 } else { 1e-2 };
        let opts16 = ModelOpts::default().backend(backend).max_seq(64).cache_dtype(CacheDType::F16);
        let mut m4 = LittleBitModel::from_file(&file, &opts16).unwrap();
        let lg16 = m4.forward_tokens(&tokens, 0).to_vec();
        let mut m5 = LittleBitModel::from_file(&file, &opts).unwrap();
        let lg32 = m5.forward_tokens(&tokens, 0).to_vec();
        let d4 = max_abs_diff(&lg16, &lg32);
        assert!(
            d4 < drift_tol,
            "{label}/{backend}: F16-cache drift {d4:.3e} >= {drift_tol:.0e}"
        );
    }

    let _ = std::fs::remove_file(&path);
}

fn full_suite(label: &str, spec: &TinySpec) {
    // Scalar oracle + portable: tight parity (< 1e-3).
    run_parity(label, spec, Backend::ScalarOracle, 1e-3);
    run_parity(label, spec, Backend::Lut4Portable, 1e-3);
    // AVX2 INT8-LUT kernel: relaxed (< 2e-2), only when the host has AVX2.
    if avx2_available() {
        run_parity(label, spec, Backend::Lut4Avx2, 2e-2);
    }
}

#[test]
fn tiny_llama3_parity() {
    // Untied lm_head (F16 embeddings): the Llama-3 configuration.
    let spec = build_spec("llama3", false, false, false, 0xBEEF);
    full_suite("llama3", &spec);
}

#[test]
fn tiny_llama2_parity() {
    // theta 1e4 discriminates Llama-2 rope.
    let spec = build_spec("llama2", false, false, false, 0x11AB);
    full_suite("llama2", &spec);
}

#[test]
fn tiny_qwen3_qk_norm_tied_q8_parity() {
    // Qwen3: QK-Norm + tied embeddings + Q8_0 embedding storage — the
    // maximal-features configuration.
    let spec = build_spec("qwen3", true, true, true, 0x5EED3);
    full_suite("qwen3", &spec);
}

#[test]
fn tiny_qwen3_qk_norm_untied_f16_parity() {
    // Qwen3 QK-Norm with untied F16 lm_head.
    let spec = build_spec("qwen3", true, false, false, 0x5EED4);
    full_suite("qwen3-untied", &spec);
}

/// generate_greedy sanity + sampler integration: deterministic, in-vocab,
/// reproducible across two fresh models; cache reset allows re-prefill.
#[test]
fn greedy_generation_is_reproducible() {
    let spec = build_spec("llama3", false, true, false, 0x9A7C);
    let path = tmpdir("tiny-greedy").with_extension("lbit");
    write_spec(&path, &spec);
    let file = LbitFile::open(&path).unwrap();

    let mut a = LittleBitModel::from_file(&file, &ModelOpts::default().max_seq(48)).unwrap();
    let mut b = LittleBitModel::from_file(&file, &ModelOpts::default().max_seq(48)).unwrap();
    let prompt = [1u32, 2, 3];
    let ga = a.generate_greedy(&prompt, 6);
    let gb = b.generate_greedy(&prompt, 6);
    assert_eq!(ga, gb, "same file + greedy → identical continuation");
    assert_eq!(ga.len(), 6);
    assert!(ga.iter().all(|&t| (t as usize) < spec.vocab));

    // Sampler over real logits: seeded reproducibility + bounded support.
    let logits = a.last_logits().to_vec();
    assert_eq!(logits.len(), spec.vocab);
    let mut s1 = Sampler::with_seed(7).temperature(0.9).top_k(8).top_p(0.95);
    let mut s2 = Sampler::with_seed(7).temperature(0.9).top_k(8).top_p(0.95);
    let mut t1 = Vec::new();
    let mut t2 = Vec::new();
    for _ in 0..32 {
        t1.push(s1.sample(&logits));
        t2.push(s2.sample(&logits));
    }
    assert_eq!(t1, t2, "seeded sampler must be reproducible");
    assert!(t1.iter().all(|&t| (t as usize) < spec.vocab));

    // Cache reset allows re-prefilling the same positions.
    a.reset();
    let again = a.forward_tokens(&prompt, 0).to_vec();
    let fresh = {
        let mut m = LittleBitModel::from_file(&file, &ModelOpts::default().max_seq(48)).unwrap();
        m.forward_tokens(&prompt, 0).to_vec()
    };
    assert_eq!(again, fresh, "reset + re-prefill == fresh model");

    let _ = std::fs::remove_file(&path);
}

/// Ops/table sanity + KV-cache geometry + config derivation.
#[test]
fn rope_table_and_kv_sizes() {
    let spec = build_spec("qwen3", true, true, true, 0x7C1D);
    let path = tmpdir("tiny-ops").with_extension("lbit");
    write_spec(&path, &spec);
    let file = LbitFile::open(&path).unwrap();
    let model = LittleBitModel::from_file(&file, &ModelOpts::default().max_seq(32)).unwrap();

    // Rope table matches the explicit formula.
    let table = RopeTable::new(16, spec.theta);
    for j in 0..8 {
        let want = spec.theta.powf(-2.0 * j as f64 / 16.0) as f32;
        assert!((table.inv_freq()[j] - want).abs() < 1e-6);
    }
    // KV cache geometry.
    let cache = model.cache();
    assert_eq!(
        (
            cache.layers(),
            cache.max_seq(),
            cache.kv_heads(),
            cache.head_dim()
        ),
        (spec.layers, 32, spec.kv_heads, spec.head_dim)
    );
    assert_eq!(
        cache.memory_bytes(),
        spec.layers * 32 * spec.kv_heads * spec.head_dim * 4 * 2
    );
    // Config derivation (head_dim from meta).
    assert_eq!(
        (
            model.config().num_heads,
            model.config().num_kv_heads,
            model.config().head_dim
        ),
        (spec.heads, spec.kv_heads, spec.head_dim)
    );
    // Per-head rope on a fresh vector preserves pair norms.
    let mut v = vec![0.5f32; 16];
    let orig = v.clone();
    rope_apply(&mut v, 1, 123, &table);
    for j in 0..8 {
        let r1 = orig[j] * orig[j] + orig[j + 8] * orig[j + 8];
        let r2 = v[j] * v[j] + v[j + 8] * v[j + 8];
        assert!((r1 - r2).abs() < 1e-5);
    }

    let _ = std::fs::remove_file(&path);
}

/// The dimension audit must reject mismatched metadata (fail loudly, not
/// subtly).
#[test]
fn dimension_audit_rejects_bad_meta() {
    let mut spec = build_spec("llama3", false, false, false, 0x31F1);
    // Tensors are written with d_in = 64, but the metadata claims 96 — the
    // q_proj input-width audit must trip.
    spec.meta_hidden_override = Some(96);
    let path = tmpdir("tiny-bad").with_extension("lbit");
    write_spec(&path, &spec);
    let file = LbitFile::open(&path).unwrap();
    let opts = ModelOpts::default().max_seq(32);
    let err = LittleBitModel::from_file(&file, &opts);
    let msg = match err {
        Ok(_) => String::new(),
        Err(e) => e.to_string(),
    };
    assert!(
        !msg.is_empty(),
        "hidden_size mismatch must be rejected (got Ok)"
    );
    let _ = std::fs::remove_file(&path);
}

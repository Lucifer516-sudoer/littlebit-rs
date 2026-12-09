//! Phase 2 integration tests: synthetic multi-layer `.lbit` files written to
//! disk, mapped back zero-copy, and executed with `eval_gemv` / `eval_gemm`
//! against the in-memory layers — asserting exact (bitwise) parity — plus
//! Q8_0 embeddings, corruption detection, and the full
//! HuggingFace → `.lbit` converter pipeline.
#![allow(clippy::field_reassign_with_default)] // builder-style meta setup

use littlebit_core::bitmatrix::BitMatrix;
use littlebit_core::bitpacking::pad_to_64;
use littlebit_core::fp::{
    bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits,
};
use littlebit_core::layer::{LittleBitLayerView, LittleBitPathView};
use littlebit_core::scalevec::ScaleVecView;
use littlebit_core::testutil::Rng;
use littlebit_core::DType;
use littlebit_format::meta::{LayerDims, LittleBitMeta, ModelMeta};
use littlebit_format::writer::{write_lbit, TensorWrite};
use littlebit_format::LbitFile;
use littlebit_kernels::dispatch::{avx2_available, Backend};
use littlebit_kernels::layer::{eval_gemm, eval_gemv, EvalOpts, EvalScratch};
use std::path::PathBuf;

fn f16_round(v: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(v))
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .map(|&v| f32_to_f16_bits(v))
        .flat_map(|b| b.to_le_bytes())
        .collect()
}

/// One synthetic LittleBit projection.
struct SyntheticLayer {
    prefix: String,
    d_in: usize,
    d_out: usize,
    /// (h, u, l, v, g) per path, in *original f32* values.
    paths: Vec<Owned>,
}

struct Owned {
    h: Vec<f32>,
    u: Vec<i8>,
    l: Vec<f32>,
    v: Vec<i8>,
    g: Vec<f32>,
}

fn random_owned(rng: &mut Rng, d_out: usize, r: usize, d_in: usize) -> Owned {
    Owned {
        h: (0..d_out).map(|_| rng.next_f32_01() * 1.5 + 0.25).collect(),
        u: (0..d_out * r).map(|_| rng.next_sign()).collect(),
        l: (0..r).map(|_| rng.next_f32_01() * 0.02).collect(),
        v: (0..r * d_in).map(|_| rng.next_sign()).collect(),
        g: (0..d_in).map(|_| rng.next_f32_01() * 1.5 + 0.25).collect(),
    }
}

/// In-memory layer holding f16-rounded scales + packed factors, capable of
/// per-path ranks (unlike the owned builder, which is uniform-rank). Its
/// `view()` arithmetic is bit-identical to what the mmap view computes from
/// the F16 storage.
struct MemLayer {
    d_in: usize,
    d_out: usize,
    hs: Vec<Vec<f32>>,
    ls: Vec<Vec<f32>>,
    gs: Vec<Vec<f32>>,
    us: Vec<BitMatrix>,
    vs: Vec<BitMatrix>,
    ranks: Vec<usize>,
}

impl MemLayer {
    fn new(sy: &SyntheticLayer) -> Self {
        Self::new_impl(sy, true)
    }

    /// Reference matching the converter's storage: `h`/`g` F16-rounded,
    /// merged `l` kept exact F32 (`.lbit` v1 stores `l` as F32).
    fn new_exact_l(sy: &SyntheticLayer) -> Self {
        Self::new_impl(sy, false)
    }

    fn new_impl(sy: &SyntheticLayer, round_l: bool) -> Self {
        let d_in_padded = pad_to_64(sy.d_in);
        MemLayer {
            d_in: sy.d_in,
            d_out: sy.d_out,
            hs: sy
                .paths
                .iter()
                .map(|o| o.h.iter().map(|&v| f16_round(v)).collect())
                .collect(),
            ls: sy
                .paths
                .iter()
                .map(|o| {
                    let mut l: Vec<f32> = o
                        .l
                .iter()
                .map(|&v| if round_l { f16_round(v) } else { v })
                .collect();
                    l.resize(pad_to_64(o.l.len()), 0.0);
                    l
                })
                .collect(),
            gs: sy
                .paths
                .iter()
                .map(|o| {
                    let mut g: Vec<f32> = o.g.iter().map(|&v| f16_round(v)).collect();
                    g.resize(d_in_padded, 0.0);
                    g
                })
                .collect(),
            us: sy
                .paths
                .iter()
                .map(|o| {
                    BitMatrix::from_signs_padded(
                        &o.u,
                        sy.d_out,
                        sy.d_out,
                        o.l.len(),
                        pad_to_64(o.l.len()),
                    )
                })
                .collect(),
            vs: sy
                .paths
                .iter()
                .map(|o| {
                    BitMatrix::from_signs_padded(
                        &o.v,
                        o.l.len(),
                        pad_to_64(o.l.len()),
                        sy.d_in,
                        d_in_padded,
                    )
                })
                .collect(),
            ranks: sy.paths.iter().map(|o| o.l.len()).collect(),
        }
    }

    fn view(&self) -> LittleBitLayerView<'_> {
        LittleBitLayerView {
            d_in: self.d_in,
            d_in_padded: pad_to_64(self.d_in),
            d_out: self.d_out,
            paths: (0..self.ranks.len())
                .map(|p| LittleBitPathView {
                    h: ScaleVecView::F32(&self.hs[p]),
                    u_b: self.us[p].view(),
                    l: ScaleVecView::F32(&self.ls[p]),
                    v_b_t: self.vs[p].view(),
                    g: ScaleVecView::F32(&self.gs[p]),
                    r: self.ranks[p],
                    r_padded: pad_to_64(self.ranks[p]),
                })
                .collect(),
        }
    }
}

/// Emit this projection's tensors (F16 scales, Bit1 factors) for the writer.
fn layer_tensor_writes(sy: &SyntheticLayer) -> Vec<TensorWrite<'static>> {
    let d_in_padded = pad_to_64(sy.d_in);
    let mut out = Vec::new();
    for (p, o) in sy.paths.iter().enumerate() {
        let r = o.l.len();
        let r_padded = pad_to_64(r);
        out.push(TensorWrite::bytes(
            &format!("{}.h.{p}", sy.prefix),
            DType::F16,
            sy.d_out as u64,
            0,
            f16_bytes(&o.h),
        ));
        let u = BitMatrix::from_signs_padded(&o.u, sy.d_out, sy.d_out, r, r_padded);
        out.push(TensorWrite::bytes(
            &format!("{}.U_b.{p}", sy.prefix),
            DType::Bit1,
            sy.d_out as u64,
            r_padded as u64,
            u.as_bytes().to_vec(),
        ));
        let mut l = o.l.clone();
        l.resize(r_padded, 0.0);
        out.push(TensorWrite::bytes(
            &format!("{}.l.{p}", sy.prefix),
            DType::F16,
            r_padded as u64,
            0,
            f16_bytes(&l),
        ));
        let v = BitMatrix::from_signs_padded(&o.v, r, r_padded, sy.d_in, d_in_padded);
        out.push(TensorWrite::bytes(
            &format!("{}.V_b.{p}", sy.prefix),
            DType::Bit1,
            r_padded as u64,
            d_in_padded as u64,
            v.as_bytes().to_vec(),
        ));
        let mut g = o.g.clone();
        g.resize(d_in_padded, 0.0);
        out.push(TensorWrite::bytes(
            &format!("{}.g.{p}", sy.prefix),
            DType::F16,
            d_in_padded as u64,
            0,
            f16_bytes(&g),
        ));
    }
    out
}

fn synthetic_model(rng: &mut Rng) -> Vec<SyntheticLayer> {
    vec![
        // Awkward dims: 200 → padded 256, r 100 → padded 128.
        SyntheticLayer {
            prefix: "layers.0.q".into(),
            d_in: 200,
            d_out: 96,
            paths: vec![
                random_owned(rng, 96, 100, 200),
                random_owned(rng, 96, 100, 200),
            ],
        },
        // Exact multiple of 64 in everything.
        SyntheticLayer {
            prefix: "layers.1.k".into(),
            d_in: 128,
            d_out: 64,
            paths: vec![
                random_owned(rng, 64, 64, 128),
                random_owned(rng, 64, 64, 128),
            ],
        },
        // Heterogeneous per-path ranks (100 / 64).
        SyntheticLayer {
            prefix: "layers.2.mlp".into(),
            d_in: 192,
            d_out: 160,
            paths: vec![
                random_owned(rng, 160, 100, 192),
                random_owned(rng, 160, 64, 192),
            ],
        },
    ]
}

fn build_meta(layers: &[SyntheticLayer]) -> ModelMeta {
    let mut meta = ModelMeta::default();
    meta.arch = "llama3".into();
    meta.hidden_size = 128;
    meta.num_hidden_layers = 3;
    meta.intermediate_size = 192;
    meta.num_attention_heads = 4;
    meta.vocab_size = 64;
    let mut lb = LittleBitMeta {
        num_paths: 2,
        path_names: vec!["pri".into(), "res".into()],
        layers: Default::default(),
    };
    for sy in layers {
        let mut ranks = [0usize; 8];
        for (i, p) in sy.paths.iter().enumerate() {
            ranks[i] = p.l.len();
        }
        lb.layers.insert(
            sy.prefix.clone(),
            LayerDims {
                d_in: sy.d_in,
                d_out: sy.d_out,
                ranks,
                n_paths: sy.paths.len(),
            },
        );
    }
    meta.littlebit = lb;
    meta
}

fn write_model(dir: &std::path::Path, layers: &[SyntheticLayer], meta: &mut ModelMeta) -> PathBuf {
    let mut tensors: Vec<TensorWrite<'static>> = layers.iter().flat_map(layer_tensor_writes).collect();
    // A norm vector to exercise plain F16 storage.
    let norm: Vec<f32> = (0..128).map(|i| 1.0 + i as f32 * 0.001).collect();
    tensors.push(TensorWrite::bytes(
        "model.norm.weight",
        DType::F16,
        128,
        0,
        f16_bytes(&norm),
    ));
    let path = dir.join("model.lbit");
    write_lbit(&path, meta, tensors).unwrap();
    path
}

fn tmpdir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("lbit-roundtrip-{tag}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        num += (*x as f64 - *y as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    (num / den.max(1e-12)).sqrt()
}

/// The headline Phase 2 test: write a synthetic multi-layer `.lbit`, mmap it
/// back, execute every layer with the real kernels, and require **bitwise**
/// equality with the in-memory (F16-rounded) layer across exact backends —
/// plus the AVX2 tier where available.
#[test]
fn mmap_roundtrip_eval_exact_parity() {
    let mut rng = Rng::new(0x5EED2);
    let layers = synthetic_model(&mut rng);
    let mut meta = build_meta(&layers);
    let dir = tmpdir("parity");
    let path = write_model(&dir, &layers, &mut meta);

    let f = LbitFile::open(&path).unwrap();
    #[cfg(feature = "mmap")]
    assert!(f.is_mapped(), "weights must live in mmap'd pages, not copies");
    assert_eq!(f.tensor_count(), 3 * 2 * 5 + 1);

    let mut backends = vec![Backend::ScalarOracle, Backend::Lut4Portable];
    if avx2_available() {
        backends.push(Backend::Lut4Avx2);
    }

    for sy in &layers {
        let owned = MemLayer::new(sy);
        let owned_view = owned.view();
        let mmap_view = f.layer(&sy.prefix).unwrap();

        assert_eq!(mmap_view.d_in, owned_view.d_in);
        assert_eq!(mmap_view.d_out, owned_view.d_out);
        assert_eq!(mmap_view.num_paths(), owned_view.num_paths());

        let x: Vec<f32> = (0..sy.d_in).map(|_| rng.next_f32()).collect();
        for &backend in &backends {
            let mut scratch_o = EvalScratch::new(&owned_view);
            let mut scratch_m = EvalScratch::new(&mmap_view);
            let mut out_o = vec![0.0f32; sy.d_out];
            let mut out_m = vec![0.0f32; sy.d_out];
            let opts = EvalOpts {
                backend,
                pool: None,
            };
            eval_gemv(&owned_view, &x, &mut out_o, &mut scratch_o, None, &opts);
            eval_gemv(&mmap_view, &x, &mut out_m, &mut scratch_m, None, &opts);
            assert_eq!(
                out_o, out_m,
                "{}: backend {backend} must be bitwise identical",
                sy.prefix
            );
        }
    }

    // Prefill GEMM parity (portable backend).
    let sy = &layers[0];
    let owned = MemLayer::new(sy);
    let owned_view = owned.view();
    let mmap_view = f.layer(&sy.prefix).unwrap();
    let tokens = 3usize;
    let x: Vec<f32> = (0..tokens * sy.d_in).map(|_| rng.next_f32()).collect();
    let opts = EvalOpts {
        backend: Backend::Lut4Portable,
        pool: None,
    };
    let mut so = EvalScratch::new(&owned_view);
    let mut sm = EvalScratch::new(&mmap_view);
    let mut oo = vec![0.0f32; tokens * sy.d_out];
    let mut om = vec![0.0f32; tokens * sy.d_out];
    eval_gemm(&owned_view, &x, tokens, &mut oo, &mut so, None, &opts);
    eval_gemm(&mmap_view, &x, tokens, &mut om, &mut sm, None, &opts);
    assert_eq!(oo, om, "prefill GEMM must be bitwise identical");
}

/// The mmap layer view evaluates a *heterogeneous-rank* layer (r_pri=100,
/// r_res=64) — verified against a hand-built in-memory view.
#[test]
fn mmap_heterogeneous_ranks_exact_parity() {
    let mut rng = Rng::new(0x5EED3);
    let layers = synthetic_model(&mut rng);
    let mut meta = build_meta(&layers);
    let dir = tmpdir("het");
    let path = write_model(&dir, &layers, &mut meta);
    let f = LbitFile::open(&path).unwrap();

    let sy = &layers[2]; // ranks [100, 64]
    let mmap_view = f.layer(&sy.prefix).unwrap();
    assert_eq!(mmap_view.paths[0].r_padded, 128);
    assert_eq!(mmap_view.paths[1].r_padded, 64);

    // Hand-built in-memory view with identical, f16-rounded data.
    let d_in_padded = pad_to_64(sy.d_in);
    let hs: Vec<Vec<f32>> = sy
        .paths
        .iter()
        .map(|o| o.h.iter().map(|&v| f16_round(v)).collect())
        .collect();
    let ls: Vec<Vec<f32>> = sy
        .paths
        .iter()
        .map(|o| {
            let mut l: Vec<f32> = o.l.iter().map(|&v| f16_round(v)).collect();
            l.resize(pad_to_64(o.l.len()), 0.0);
            l
        })
        .collect();
    let gs: Vec<Vec<f32>> = sy
        .paths
        .iter()
        .map(|o| {
            let mut g: Vec<f32> = o.g.iter().map(|&v| f16_round(v)).collect();
            g.resize(d_in_padded, 0.0);
            g
        })
        .collect();
    let us: Vec<BitMatrix> = sy
        .paths
        .iter()
        .map(|o| {
            BitMatrix::from_signs_padded(&o.u, sy.d_out, sy.d_out, o.l.len(), pad_to_64(o.l.len()))
        })
        .collect();
    let vs: Vec<BitMatrix> = sy
        .paths
        .iter()
        .map(|o| {
            BitMatrix::from_signs_padded(&o.v, o.l.len(), pad_to_64(o.l.len()), sy.d_in, d_in_padded)
        })
        .collect();
    let paths: Vec<LittleBitPathView<'_>> = (0..sy.paths.len())
        .map(|p| LittleBitPathView {
            h: ScaleVecView::F32(&hs[p]),
            u_b: us[p].view(),
            l: ScaleVecView::F32(&ls[p]),
            v_b_t: vs[p].view(),
            g: ScaleVecView::F32(&gs[p]),
            r: sy.paths[p].l.len(),
            r_padded: pad_to_64(sy.paths[p].l.len()),
        })
        .collect();
    let mem_view = LittleBitLayerView {
        d_in: sy.d_in,
        d_in_padded,
        d_out: sy.d_out,
        paths,
    };
    assert!(mem_view.validate().is_ok());

    let x: Vec<f32> = (0..sy.d_in).map(|_| rng.next_f32()).collect();
    for backend in [Backend::ScalarOracle, Backend::Lut4Portable] {
        let mut so = EvalScratch::new(&mem_view);
        let mut sm = EvalScratch::new(&mmap_view);
        let mut oo = vec![0.0f32; sy.d_out];
        let mut om = vec![0.0f32; sy.d_out];
        eval_gemv(
            &mem_view,
            &x,
            &mut oo,
            &mut so,
            None,
            &EvalOpts { backend, pool: None },
        );
        eval_gemv(
            &mmap_view,
            &x,
            &mut om,
            &mut sm,
            None,
            &EvalOpts { backend, pool: None },
        );
        assert_eq!(oo, om, "heterogeneous rank layer, backend {backend}");
    }
}

/// The mmap layer (F16 scales) must still track the dense f64 reference
/// built from the ORIGINAL f32 values closely: F16 rounding bounds the
/// relative error by ~2^-11 per scale, three scales compound.
#[test]
fn mmap_eval_vs_dense_f16_tolerance() {
    let mut rng = Rng::new(0x5EED4);
    let layers = synthetic_model(&mut rng);
    let mut meta = build_meta(&layers);
    let dir = tmpdir("dense");
    let path = write_model(&dir, &layers, &mut meta);
    let f = LbitFile::open(&path).unwrap();

    let sy = &layers[0];
    let view = f.layer(&sy.prefix).unwrap();
    let x: Vec<f32> = (0..sy.d_in).map(|_| rng.next_f32()).collect();

    // Dense reference from the ORIGINAL f32 scales.
    let mut y_ref = vec![0.0f64; sy.d_out];
    for o in &sy.paths {
        let r = o.l.len();
        for i in 0..sy.d_out {
            let mut outer = 0.0f64;
            for k in 0..r {
                let inner: f64 = (0..sy.d_in)
                    .map(|j| o.v[k * sy.d_in + j] as f64 * o.g[j] as f64 * x[j] as f64)
                    .sum();
                outer += o.u[i * r + k] as f64 * o.l[k] as f64 * inner;
            }
            y_ref[i] += o.h[i] as f64 * outer;
        }
    }
    let mut out = vec![0.0f32; sy.d_out];
    let mut scratch = EvalScratch::new(&view);
    eval_gemv(
        &view,
        &x,
        &mut out,
        &mut scratch,
        None,
        &EvalOpts {
            backend: Backend::Lut4Portable,
            pool: None,
        },
    );
    let rel = rel_l2(&out, &(y_ref.iter().map(|v| *v as f32).collect::<Vec<f32>>()));
    assert!(rel < 5e-3, "F16-scale deviation too large: {rel}");
}

/// Norm weights (plain F16 tensors) survive the roundtrip bit-exactly.
#[test]
fn f16_norm_tensor_roundtrip() {
    let mut rng = Rng::new(0x5EED5);
    let layers = synthetic_model(&mut rng);
    let mut meta = build_meta(&layers);
    let dir = tmpdir("norm");
    let path = write_model(&dir, &layers, &mut meta);
    let f = LbitFile::open(&path).unwrap();
    let sv = f.scale_vec("model.norm.weight").unwrap();
    assert_eq!(sv.dtype(), DType::F16);
    assert_eq!(sv.len(), 128);
    for i in 0..128 {
        let want = f16_round(1.0 + i as f32 * 0.001);
        assert_eq!(sv.get(i), want, "F16 value must roundtrip exactly");
    }
}

/// Q8_0 embeddings: write, mmap, dequantize and matvec — all within the
/// blocked-quantization bound.
#[test]
fn q8_embedding_roundtrip() {
    use littlebit_format::q8::quantize_matrix;

    let mut rng = Rng::new(0x5EED6);
    let (vocab, hidden) = (64usize, 130usize);
    let embed: Vec<f32> = (0..vocab * hidden)
        .map(|_| rng.next_f32() * 2.0 - 0.5)
        .collect();

    let mut rng = Rng::new(0x5EED7);
    let layers = synthetic_model(&mut rng);
    let mut meta = build_meta(&layers);

    let dir = tmpdir("q8embed");
    let mut tensors: Vec<TensorWrite<'static>> =
        layers.iter().flat_map(layer_tensor_writes).collect();
    let q8_bytes = quantize_matrix(&embed, vocab, hidden);
    tensors.push(TensorWrite::bytes(
        "model.embed_tokens.weight",
        DType::Q8_0,
        vocab as u64,
        hidden as u64,
        q8_bytes.clone(),
    ));
    let path = dir.join("embed.lbit");
    write_lbit(&path, &mut meta, tensors).unwrap();

    let f = LbitFile::open(&path).unwrap();
    let v = f.q8_matrix("model.embed_tokens.weight").unwrap();
    assert_eq!((v.rows(), v.cols()), (vocab, hidden));

    // Dequantized entries close to the original within the documented bound.
    let mut row = vec![0.0f32; hidden];
    let mut max_err = 0.0f32;
    for i in 0..vocab {
        v.dequant_row(i, &mut row);
        for j in 0..hidden {
            let err = (row[j] - embed[i * hidden + j]).abs();
            max_err = err.max(max_err);
        }
    }
    let amax = embed.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    assert!(
        max_err <= amax * (127.0 * 2.0f32.powi(-11) + 0.5) / 127.0 + 1e-6,
        "q8 dequant error {max_err} vs amax {amax}"
    );

    // Matvec parity: (a) vs the dequantized tensor in f64 — tight; (b) vs
    // the ORIGINAL matrix under the rigorous blocked-quantization bound
    // |Âx − Ax| ≤ (0.5 + 127·2^-11)·(amax/127)·Σ|x| per row.
    let x: Vec<f32> = (0..hidden).map(|_| rng.next_f32()).collect();
    let mut out = vec![0.0f32; vocab];
    v.matvec(&x, &mut out);
    let x_abs_sum: f64 = x.iter().map(|v| v.abs() as f64).sum();
    let robust_bound = 0.5625 * (amax as f64 / 127.0) * x_abs_sum + 1e-9;
    let mut deq_row = vec![0.0f32; hidden];
    for i in 0..vocab {
        v.dequant_row(i, &mut deq_row);
        let want_deq: f64 = deq_row
            .iter()
            .zip(x.iter())
            .map(|(w, &xi)| *w as f64 * xi as f64)
            .sum();
        let diff_deq = (out[i] as f64 - want_deq).abs();
        assert!(
            diff_deq / want_deq.abs().max(1e-6) < 1e-4,
            "q8 matvec row {i}: {diff_deq} vs dequant reference {want_deq}"
        );
        let want: f64 = (0..hidden)
            .map(|j| embed[i * hidden + j] as f64 * x[j] as f64)
            .sum();
        let diff = (out[i] as f64 - want).abs();
        assert!(
            diff <= robust_bound,
            "q8 matvec row {i}: diff {diff} > robust bound {robust_bound}"
        );
    }
}

/// Corruption must be caught at open time (never panic): bad magic, bad
/// version, truncation, tampered directory entries.
#[test]
fn corrupted_files_are_rejected() {
    let mut rng = Rng::new(0x5EED8);
    let layers = synthetic_model(&mut rng);
    let mut meta = build_meta(&layers);
    let dir = tmpdir("corrupt");
    let path = write_model(&dir, &layers, &mut meta);
    let good = std::fs::read(&path).unwrap();

    // Bad magic.
    let mut b = good.clone();
    b[0] = b'X';
    assert!(LbitFile::from_vec(b).is_err());

    // Bad version.
    let mut b = good.clone();
    b[4] = 9;
    assert!(LbitFile::from_vec(b).is_err());

    // Truncation (header + directory partially cut).
    let b = good[..good.len() / 2].to_vec();
    assert!(LbitFile::from_vec(b).is_err());
    let b = good[..20].to_vec();
    assert!(LbitFile::from_vec(b).is_err());

    // Tampered entry: flip a byte of the first directory entry's name hash.
    let meta_len = u64::from_le_bytes(good[8..16].try_into().unwrap()) as usize;
    let entry0 = 32 + meta_len;
    let mut b = good.clone();
    b[entry0] ^= 0xFF;
    assert!(LbitFile::from_vec(b).is_err(), "name-hash tamper must be caught");

    // Tampered entry: break dim0 so the derived nbytes disagrees.
    let mut b = good.clone();
    b[entry0 + 40] ^= 0x01;
    assert!(LbitFile::from_vec(b).is_err(), "dims/nbytes mismatch must be caught");

    // Unknown tensor name is a clean error, not a panic.
    let f = LbitFile::open(&path).unwrap();
    assert!(f.layer("no.such.layer").is_err());
    assert!(f.bit_matrix("no.such.tensor").is_err());
}

// ---------------------------------------------------------------------------
// Converter end-to-end: synthetic HuggingFace checkpoint → .lbit → eval.
// ---------------------------------------------------------------------------

use littlebit_format::convert::{convert_checkpoint, ConvertOptions, ConvertStats};
use littlebit_format::safetensors::{write_safetensors, SfDType};

struct HfLayer {
    prefix: String,
    d_in: usize,
    d_out: usize,
    paths: Vec<HfPath>,
    /// Naming style: dotted / underscore / selector-before.
    style: NameStyle,
    /// V stored transposed (r × d_in) or paper layout (d_in × r)?
    v_transposed: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum NameStyle {
    Dotted,
    Underscore,
    Before,
}

struct HfPath {
    h: Vec<f32>,
    u: Vec<i8>,
    l_u: Vec<f32>,
    l_v: Vec<f32>,
    v: Vec<i8>,
    g: Vec<f32>,
}

fn random_hf_path(rng: &mut Rng, d_out: usize, r: usize, d_in: usize) -> HfPath {
    HfPath {
        h: (0..d_out).map(|_| rng.next_f32_01() * 1.5 + 0.25).collect(),
        u: (0..d_out * r).map(|_| rng.next_sign()).collect(),
        l_u: (0..r).map(|_| rng.next_f32_01() * 0.2).collect(),
        l_v: (0..r).map(|_| rng.next_f32_01() * 0.1).collect(),
        v: (0..r * d_in).map(|_| rng.next_sign()).collect(),
        g: (0..d_in).map(|_| rng.next_f32_01() * 1.5 + 0.25).collect(),
    }
}

fn hf_names(hf: &HfLayer, field: &str, p: usize) -> String {
    match hf.style {
        NameStyle::Dotted => format!("{}.{}.{}", hf.prefix, field, p),
        NameStyle::Underscore => format!("{}.{}_{}", hf.prefix, field, p),
        NameStyle::Before => {
            let sel = ["pri", "res"][p];
            format!("{}.{}.{}", hf.prefix, sel, field)
        }
    }
}

fn v_bytes_for(hf: &HfLayer, p: &HfPath) -> (Vec<u64>, Vec<u8>) {
    let r = p.l_u.len();
    let (shape, signs): (Vec<u64>, Vec<u8>) = if hf.v_transposed {
        (
            vec![r as u64, hf.d_in as u64],
            p.v.iter().map(|&s| if s > 0 { 1u8 } else { 0 }).collect(),
        )
    } else {
        let mut v = vec![0i8; hf.d_in * r];
        for j in 0..hf.d_in {
            for k in 0..r {
                v[j * r + k] = p.v[k * hf.d_in + j];
            }
        }
        (
            vec![hf.d_in as u64, r as u64],
            v.iter().map(|&s| if s > 0 { 1u8 } else { 0 }).collect(),
        )
    };
    (shape, signs)
}

fn build_hf_checkpoint(dir: &std::path::Path, tie: bool) -> Vec<HfLayer> {
    let mut rng = Rng::new(0xC0DE2);
    let hidden = 128usize;
    let kv_dim = 64usize;
    let inter = 192usize;
    let r_q = 64usize;
    let r_down = 96usize;

    let hf_layers = vec![
        HfLayer {
            prefix: "model.layers.0.self_attn.q_proj".into(),
            d_in: hidden,
            d_out: hidden,
            paths: vec![
                random_hf_path(&mut rng, hidden, r_q, hidden),
                random_hf_path(&mut rng, hidden, r_q, hidden),
            ],
            style: NameStyle::Dotted,
            v_transposed: true, // stored (r, d_in): direct
        },
        HfLayer {
            prefix: "model.layers.0.self_attn.o_proj".into(),
            d_in: kv_dim,
            d_out: hidden,
            paths: vec![
                random_hf_path(&mut rng, hidden, r_q, kv_dim),
                random_hf_path(&mut rng, hidden, r_q, kv_dim),
            ],
            style: NameStyle::Before,
            v_transposed: false, // stored (d_in, r): needs transpose
        },
        HfLayer {
            prefix: "model.layers.1.mlp.down_proj".into(),
            d_in: inter,
            d_out: hidden,
            paths: vec![
                random_hf_path(&mut rng, hidden, r_down, inter),
                random_hf_path(&mut rng, hidden, r_down, inter),
            ],
            style: NameStyle::Underscore,
            v_transposed: false,
        },
    ];

    // config.json
    let config = r#"{
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 128,
        "num_hidden_layers": 2,
        "intermediate_size": 192,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 64,
        "max_position_embeddings": 512,
        "rope_theta": 500000.0,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": TIE
    }"#
    .replace("TIE", if tie { "true" } else { "false" });
    std::fs::write(dir.join("config.json"), config).unwrap();
    std::fs::write(
        dir.join("littlebit_config.json"),
        r#"{"num_paths": 2, "path_names": ["pri", "res"]}"#,
    )
    .unwrap();

    // safetensors.
    let mut tensors: Vec<(String, SfDType, Vec<u64>, Vec<u8>)> = Vec::new();
    for hf in &hf_layers {
        for (p, hp) in hf.paths.iter().enumerate() {
            tensors.push((
                hf_names(hf, "h", p),
                SfDType::F32,
                vec![hf.d_out as u64],
                f32_le(&hp.h),
            ));
            tensors.push((
                hf_names(hf, "U_b", p),
                SfDType::Bool,
                vec![hf.d_out as u64, hp.l_u.len() as u64],
                hp.u.iter().map(|&s| if s > 0 { 1u8 } else { 0 }).collect(),
            ));
            tensors.push((
                hf_names(hf, "l_u", p),
                SfDType::F32,
                vec![hp.l_u.len() as u64],
                f32_le(&hp.l_u),
            ));
            tensors.push((
                hf_names(hf, "l_v", p),
                SfDType::F32,
                vec![hp.l_v.len() as u64],
                f32_le(&hp.l_v),
            ));
            let (v_shape, v_bytes) = v_bytes_for(hf, hp);
            tensors.push((hf_names(hf, "V_b", p), SfDType::Bool, v_shape, v_bytes));
            tensors.push((
                hf_names(hf, "g", p),
                SfDType::F32,
                vec![hf.d_in as u64],
                f32_le(&hp.g),
            ));
        }
    }
    // Norms + embeddings + optional head.
    let mut rng2 = Rng::new(7);
    let norm: Vec<f32> = (0..hidden).map(|_| 0.5 + rng2.next_f32_01()).collect();
    tensors.push((
        "model.layers.0.input_layernorm.weight".into(),
        SfDType::F32,
        vec![hidden as u64],
        f32_le(&norm),
    ));
    let embed: Vec<f32> = (0..64 * hidden).map(|_| rng2.next_f32() * 0.1).collect();
    tensors.push((
        "model.embed_tokens.weight".into(),
        SfDType::F32,
        vec![64, hidden as u64],
        f32_le(&embed),
    ));
    if !tie {
        let head: Vec<f32> = (0..64 * hidden).map(|_| rng2.next_f32() * 0.1).collect();
        tensors.push((
            "lm_head.weight".into(),
            SfDType::F32,
            vec![64, hidden as u64],
            f32_le(&head),
        ));
    }
    write_safetensors(&dir.join("model.safetensors"), &tensors).unwrap();
    // Keep the embedding for verification.
    let mut f = std::fs::File::create(dir.join("embed_f32.bin")).unwrap();
    use std::io::Write;
    f.write_all(&f32_le(&embed)).unwrap();
    hf_layers
}

fn f32_le(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Full converter pipeline: F32 safetensors → .lbit (both F16 and Q8
/// embeddings), then zero-copy eval parity against the source data.
#[test]
fn converter_end_to_end() {
    for embed_q8 in [false, true] {
        let dir = tmpdir(if embed_q8 { "convert-q8" } else { "convert-f16" });
        let hf_layers = build_hf_checkpoint(&dir, false);

        let stats: ConvertStats = convert_checkpoint(
            &dir,
            &dir.join("out.lbit"),
            &ConvertOptions {
                embed_q8,
                head_q8: None,
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(stats.num_layers, 3);
        assert_eq!(stats.num_paths, 2);
        // No tokenizer.json in the synthetic checkpoint → nothing embedded.
        assert!(!stats.tokenizer_embedded);
        assert_eq!(stats.tokenizer_bytes, 0);
        // 3 projections × 2 paths × 5 tensors + norm + embed + lm_head.
        assert_eq!(stats.num_tensors, 3 * 2 * 5 + 3);
        assert_eq!(stats.embed_dtype, if embed_q8 { DType::Q8_0 } else { DType::F16 });

        let f = LbitFile::open(&dir.join("out.lbit")).unwrap();
        #[cfg(feature = "mmap")]
        assert!(f.is_mapped());
        assert_eq!(f.meta().vocab_size, 64); // from the actual embed rows
        assert_eq!(f.meta().arch, "llama3");

        // Eval parity for every converted layer vs in-memory build from the
        // SAME data (l merged = l_u ⊙ l_v kept exact F32 — as stored — and
        // f16-rounded h/g).
        for hf in &hf_layers {
            let sy = SyntheticLayer {
                prefix: hf.prefix.clone(),
                d_in: hf.d_in,
                d_out: hf.d_out,
                paths: hf
                    .paths
                    .iter()
                    .map(|p| Owned {
                        h: p.h.clone(),
                        u: p.u.clone(),
                        l: p.l_u.iter().zip(p.l_v.iter()).map(|(&a, &b)| a * b).collect(),
                        v: p.v.clone(),
                        g: p.g.clone(),
                    })
                    .collect(),
            };
            let owned = MemLayer::new_exact_l(&sy);
            let owned_view = owned.view();
            let mmap_view = f.layer(&hf.prefix).unwrap();
            assert_eq!(mmap_view.d_in, hf.d_in);
            assert_eq!(mmap_view.d_out, hf.d_out);

            let mut rng = Rng::new(1234);
            let x: Vec<f32> = (0..hf.d_in).map(|_| rng.next_f32()).collect();
            let mut so = EvalScratch::new(&owned_view);
            let mut sm = EvalScratch::new(&mmap_view);
            let mut oo = vec![0.0f32; hf.d_out];
            let mut om = vec![0.0f32; hf.d_out];
            eval_gemv(
                &owned_view,
                &x,
                &mut oo,
                &mut so,
                None,
                &EvalOpts {
                    backend: Backend::Lut4Portable,
                    pool: None,
                },
            );
            eval_gemv(
                &mmap_view,
                &x,
                &mut om,
                &mut sm,
                None,
                &EvalOpts {
                    backend: Backend::Lut4Portable,
                    pool: None,
                },
            );
            assert_eq!(oo, om, "converted layer {} must eval exactly", hf.prefix);
        }

        // Embedding storage check.
        if embed_q8 {
            let v = f.q8_matrix("model.embed_tokens.weight").unwrap();
            assert_eq!((v.rows(), v.cols()), (64, 128));
        } else {
            let m = f.f16_matrix("model.embed_tokens.weight").unwrap();
            assert_eq!((m.rows(), m.cols()), (64, 128));
            let orig: Vec<f32> = {
                let b = std::fs::read(dir.join("embed_f32.bin")).unwrap();
                b.chunks(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            };
            for i in 0..64 {
                for j in 0..128 {
                    let want = f16_round(orig[i * 128 + j]);
                    assert_eq!(m.get(i, j), want);
                }
            }
        }
    }
}

/// Tied embeddings: `lm_head` absent + `tie_word_embeddings: true` converts
/// without error and records the tie in the metadata.
#[test]
fn converter_tied_embeddings() {
    let dir = tmpdir("convert-tied");
    let _ = build_hf_checkpoint(&dir, true);
    let stats = convert_checkpoint(
        &dir,
        &dir.join("out.lbit"),
        &ConvertOptions {
            embed_q8: false,
            head_q8: None,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(stats.num_tensors < 3 * 2 * 5 + 3, "lm_head must be absent");
    let f = LbitFile::open(&dir.join("out.lbit")).unwrap();
    assert!(f.meta().tie_word_embeddings);
    assert_eq!(f.meta().head_dtype, DType::F16);
}

/// The converter embeds `tokenizer.json` verbatim into the metadata section
/// when one exists in the checkpoint dir (and captures the EOS content from
/// the sibling `tokenizer_config.json`); the file still opens and the blob
/// round-trips byte-identically. With `embed_tokenizer: false` (or no
/// `tokenizer.json` present) nothing is embedded.
#[test]
fn converter_embeds_tokenizer() {
    let dir = tmpdir("convert-tok");
    let _ = build_hf_checkpoint(&dir, false);
    let blob = r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#;
    std::fs::write(dir.join("tokenizer.json"), blob).unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"eos_token":{"content":"<|eot_id|>"}}"#,
    )
    .unwrap();

    let stats = convert_checkpoint(
        &dir,
        &dir.join("out.lbit"),
        &ConvertOptions { embed_tokenizer: true, ..Default::default() },
    )
    .unwrap();
    assert!(stats.tokenizer_embedded);
    assert_eq!(stats.tokenizer_bytes, blob.len());

    let f = LbitFile::open(&dir.join("out.lbit")).unwrap();
    assert_eq!(f.meta().tokenizer_json.as_deref(), Some(blob));
    assert_eq!(f.meta().tokenizer_eos_token.as_deref(), Some("<|eot_id|>"));
    // Tensor directory is untouched by the embedded blob.
    assert_eq!(f.tensor_count(), stats.num_tensors);

    // Opt-out: no embedding even with tokenizer.json present.
    let stats2 = convert_checkpoint(
        &dir,
        &dir.join("out2.lbit"),
        &ConvertOptions::default(),
    )
    .unwrap();
    assert!(!stats2.tokenizer_embedded);
    let f2 = LbitFile::open(&dir.join("out2.lbit")).unwrap();
    assert_eq!(f2.meta().tokenizer_json, None);
    assert_eq!(f2.meta().tokenizer_eos_token, None);
}

/// An lm_head-less non-tied checkpoint must be rejected.
#[test]
fn converter_requires_head_when_untied() {
    let dir = tmpdir("convert-untied-missing");
    build_hf_checkpoint(&dir, true);
    // Flip the config to tie=false while lm_head is absent.
    let cfg = std::fs::read_to_string(dir.join("config.json"))
        .unwrap()
        .replace("true", "false");
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let err = convert_checkpoint(&dir, &dir.join("out.lbit"), &ConvertOptions::default());
    assert!(err.is_err());
}

/// Byte-level layout audit: header magic/version, data_begin 64-alignment,
/// every tensor offset 64-aligned, payload sizes derived correctly.
#[test]
fn layout_alignment_audit() {
    let mut rng = Rng::new(0x5EED9);
    let layers = synthetic_model(&mut rng);
    let mut meta = build_meta(&layers);
    let dir = tmpdir("layout");
    let path = write_model(&dir, &layers, &mut meta);
    let raw = std::fs::read(&path).unwrap();

    assert_eq!(&raw[0..4], b"LBIT");
    assert_eq!(u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]), 1);
    let data_begin = u64::from_le_bytes(raw[24..32].try_into().unwrap());
    assert_eq!(data_begin % 64, 0);

    let f = LbitFile::open(&path).unwrap();
    for i in 0..f.tensor_count() {
        let (_, dtype, (d0, d1), off, nb) = f.tensor_info(i).unwrap();
        assert_eq!(off % 64, 0, "tensor {i} offset must be 64-aligned");
        let want = littlebit_format::spec::stored_nbytes(dtype, d0, d1).unwrap();
        assert_eq!(nb, want);
    }
}

/// Real-checkpoint resilience (Phase 3 polish): a `SamsungLabs/LittleBit`
/// style checkpoint — binary factors named `U`/`V` (path 0) and `U_R`/`V_R`
/// (path 1), stored as **I32 tensors packing 32 sign bits per word
/// LSB-first** — converts cleanly, and the tiny merged scales
/// `l = l_u ⊙ l_v ~ 1e-11` survive on disk as F32 (they would underflow F16
/// subnormals to exact 0.0).
#[test]
fn converter_samsung_aliases_i32_packed_tiny_scales() {
    let dir = tmpdir("convert-samsung");
    let mut rng = Rng::new(0x5A3);
    let hidden = 128usize;
    let r = 64usize;
    let prefix = "model.layers.0.self_attn.q_proj";

    // Factors: U (d_out × r) and V (r × d_in) as I32 words, 32 bits LSB-first.
    let u0: Vec<i8> = (0..hidden * r).map(|_| rng.next_sign()).collect();
    let v0: Vec<i8> = (0..r * hidden).map(|_| rng.next_sign()).collect();
    let u1: Vec<i8> = (0..hidden * r).map(|_| rng.next_sign()).collect();
    let v1: Vec<i8> = (0..r * hidden).map(|_| rng.next_sign()).collect();

    // l_u ~ 1e-5, l_v ~ 1e-6 → merged l ~ 1e-11: F16-subnormal territory.
    let l_u0: Vec<f32> = (0..r).map(|_| rng.next_f32_01() * 1e-5).collect();
    let l_v0: Vec<f32> = (0..r).map(|_| rng.next_f32_01() * 1e-6).collect();
    let l_u1: Vec<f32> = (0..r).map(|_| rng.next_f32_01() * 1e-5).collect();
    let l_v1: Vec<f32> = (0..r).map(|_| rng.next_f32_01() * 1e-6).collect();

    fn pack_i32_lsb(signs: &[i8], rows: usize, cols: usize) -> Vec<u8> {
        assert_eq!(signs.len(), rows * cols);
        assert_eq!(cols % 32, 0, "I32 packing needs cols % 32 == 0");
        let mut out = Vec::with_capacity(rows * cols / 8);
        for row in 0..rows {
            for w in 0..cols / 32 {
                let mut word = 0u32;
                for k in 0..32 {
                    // Real packer polarity (binary_packer.py): −1 → bit 1,
                    // +1 → bit 0, LSB-first.
                    if signs[row * cols + w * 32 + k] < 0 {
                        word |= 1u32 << k;
                    }
                }
                out.extend_from_slice(&word.to_le_bytes());
            }
        }
        out
    }

    let h = (0..hidden).map(|_| rng.next_f32_01() * 1.5 + 0.25).collect::<Vec<f32>>();
    let g = (0..hidden).map(|_| rng.next_f32_01() * 1.5 + 0.25).collect::<Vec<f32>>();

    let mut tensors: Vec<(String, SfDType, Vec<u64>, Vec<u8>)> = Vec::new();
    // path 0: U / V / l_u / l_v / h / g — h/g shared across paths is NOT the
    // converter's model (per-path h/g), so emit per-path h/g copies.
    tensors.push((format!("{prefix}.h"), SfDType::F32, vec![hidden as u64], f32_le(&h)));
    tensors.push((format!("{prefix}.g"), SfDType::F32, vec![hidden as u64], f32_le(&g)));
    tensors.push((
        format!("{prefix}.U"),
        SfDType::I32,
        vec![hidden as u64, (r / 32) as u64],
        pack_i32_lsb(&u0, hidden, r),
    ));
    tensors.push((
        format!("{prefix}.V"),
        SfDType::I32,
        vec![r as u64, (hidden / 32) as u64],
        pack_i32_lsb(&v0, r, hidden),
    ));
    tensors.push((format!("{prefix}.l_u"), SfDType::F32, vec![r as u64], f32_le(&l_u0)));
    tensors.push((format!("{prefix}.l_v"), SfDType::F32, vec![r as u64], f32_le(&l_v0)));
    // path 1: U_R / V_R (residual).
    tensors.push((
        format!("{prefix}.U_R"),
        SfDType::I32,
        vec![hidden as u64, (r / 32) as u64],
        pack_i32_lsb(&u1, hidden, r),
    ));
    tensors.push((
        format!("{prefix}.V_R"),
        SfDType::I32,
        vec![r as u64, (hidden / 32) as u64],
        pack_i32_lsb(&v1, r, hidden),
    ));
    tensors.push((format!("{prefix}.l_u_R"), SfDType::F32, vec![r as u64], f32_le(&l_u1)));
    tensors.push((format!("{prefix}.l_v_R"), SfDType::F32, vec![r as u64], f32_le(&l_v1)));
    tensors.push((format!("{prefix}.h_R"), SfDType::F32, vec![hidden as u64], f32_le(&h)));
    tensors.push((format!("{prefix}.g_R"), SfDType::F32, vec![hidden as u64], f32_le(&g)));

    // A second, ordinary projection (canonical naming, both paths) to make
    // the graph non-trivial.
    let inter = 192usize;
    let r2 = 96usize;
    let u_d: Vec<i8> = (0..hidden * r2).map(|_| rng.next_sign()).collect();
    let v_d: Vec<i8> = (0..r2 * inter).map(|_| rng.next_sign()).collect();
    let l_u_d: Vec<f32> = (0..r2).map(|_| rng.next_f32_01() * 1e-5).collect();
    let l_v_d: Vec<f32> = (0..r2).map(|_| rng.next_f32_01() * 1e-6).collect();
    let h_d = (0..hidden).map(|_| rng.next_f32_01()).collect::<Vec<f32>>();
    let g_d = (0..inter).map(|_| rng.next_f32_01()).collect::<Vec<f32>>();
    let u_d1: Vec<i8> = (0..hidden * r2).map(|_| rng.next_sign()).collect();
    let v_d1: Vec<i8> = (0..r2 * inter).map(|_| rng.next_sign()).collect();
    let l_u_d1: Vec<f32> = (0..r2).map(|_| rng.next_f32_01() * 1e-5).collect();
    let l_v_d1: Vec<f32> = (0..r2).map(|_| rng.next_f32_01() * 1e-6).collect();
    let down = "model.layers.0.mlp.down_proj";
    for p in [0usize, 1] {
        let (u, v, lu, lv) = if p == 0 {
            (&u_d, &v_d, &l_u_d, &l_v_d)
        } else {
            (&u_d1, &v_d1, &l_u_d1, &l_v_d1)
        };
        tensors.push((
            format!("{down}.h.{p}"),
            SfDType::F32,
            vec![hidden as u64],
            f32_le(&h_d),
        ));
        tensors.push((
            format!("{down}.U_b.{p}"),
            SfDType::Bool,
            vec![hidden as u64, r2 as u64],
            u.iter().map(|&s| if s > 0 { 1u8 } else { 0 }).collect(),
        ));
        tensors.push((
            format!("{down}.l_u.{p}"),
            SfDType::F32,
            vec![r2 as u64],
            f32_le(lu),
        ));
        tensors.push((
            format!("{down}.l_v.{p}"),
            SfDType::F32,
            vec![r2 as u64],
            f32_le(lv),
        ));
        tensors.push((
            format!("{down}.V_b.{p}"),
            SfDType::Bool,
            vec![r2 as u64, inter as u64],
            v.iter().map(|&s| if s > 0 { 1u8 } else { 0 }).collect(),
        ));
        tensors.push((
            format!("{down}.g.{p}"),
            SfDType::F32,
            vec![inter as u64],
            f32_le(&g_d),
        ));
    }

    let embed: Vec<f32> = (0..64 * hidden).map(|_| rng.next_f32() * 0.1).collect();
    tensors.push((
        "model.embed_tokens.weight".into(),
        SfDType::F32,
        vec![64, hidden as u64],
        f32_le(&embed),
    ));

    std::fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 128,
            "num_hidden_layers": 1,
            "intermediate_size": 192,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 64,
            "tie_word_embeddings": true
        }"#,
    )
    .unwrap();
    write_safetensors(&dir.join("model.safetensors"), &tensors).unwrap();

    let stats = convert_checkpoint(
        &dir,
        &dir.join("out.lbit"),
        &ConvertOptions::default(),
    )
    .unwrap();
    assert_eq!(stats.num_paths, 2, "U/U_R must resolve to two paths");
    assert_eq!(stats.num_layers, 2);

    let f = LbitFile::open(&dir.join("out.lbit")).unwrap();
    let layer = f.layer(prefix).unwrap();
    assert_eq!(layer.num_paths(), 2);
    assert_eq!(layer.d_in, hidden);
    assert_eq!(layer.d_out, hidden);
    assert_eq!(layer.paths[0].r, r);
    assert_eq!(layer.paths[1].r, r);

    // (a) Tiny merged scales survive: l stored as F32, entries ~1e-11.
    let l0 = f.scale_vec(&format!("{prefix}.l.0")).unwrap();
    assert_eq!(l0.dtype(), DType::F32);
    let merged0: Vec<f32> = l_u0.iter().zip(l_v0.iter()).map(|(&a, &b)| a * b).collect();
    for (k, &m) in merged0.iter().enumerate() {
        assert!(
            m > 0.0,
            "merged l[{k}] = {m} must be a nonzero subnormal"
        );
        assert!(
            (l0.get(k) - m).abs() <= m * 1e-6,
            "l[{k}] = {} vs merged {m} (F16 would flush it to 0)",
            l0.get(k)
        );
        assert_eq!(l0.get(k), m, "F32 storage must be exact");
    }

    // (b) I32-packed signs unpacked to the exact source signs.
    for row in 0..hidden {
        for k in 0..r {
            let want = if u0[row * r + k] > 0 { 1.0 } else { -1.0 };
            assert_eq!(
                layer.paths[0].u_b.sign_f32(row, k),
                want,
                "U row {row} bit {k}"
            );
        }
    }
    for k in 0..r {
        for j in 0..hidden {
            let want = if v0[k * hidden + j] > 0 { 1.0 } else { -1.0 };
            assert_eq!(
                layer.paths[0].v_b_t.sign_f32(k, j),
                want,
                "V^T row {k} col {j}"
            );
        }
    }

    // (c) The whole thing executes and matches the dense reference built
    // from the ORIGINAL tensors (l exact, h/g f16-rounded).
    let sy = SyntheticLayer {
        prefix: prefix.to_string(),
        d_in: hidden,
        d_out: hidden,
        paths: vec![
            Owned {
                h: h.clone(),
                u: u0.clone(),
                l: merged0,
                v: v0.clone(),
                g: g.clone(),
            },
            Owned {
                h: h.clone(),
                u: u1.clone(),
                l: l_u1
                    .iter()
                    .zip(l_v1.iter())
                    .map(|(&a, &b)| a * b)
                    .collect(),
                v: v1.clone(),
                g: g.clone(),
            },
        ],
    };
    let owned = MemLayer::new_exact_l(&sy);
    let owned_view = owned.view();
    let mut rng2 = Rng::new(99);
    let x: Vec<f32> = (0..hidden).map(|_| rng2.next_f32()).collect();
    let mut so = EvalScratch::new(&owned_view);
    let mut sm = EvalScratch::new(&layer);
    let mut oo = vec![0.0f32; hidden];
    let mut om = vec![0.0f32; hidden];
    let opts = EvalOpts {
        backend: Backend::Lut4Portable,
        pool: None,
    };
    eval_gemv(&owned_view, &x, &mut oo, &mut so, None, &opts);
    eval_gemv(&layer, &x, &mut om, &mut sm, None, &opts);
    assert_eq!(oo, om, "aliased I32 checkpoint must eval exactly");
}

/// The REAL `SamsungLabs/LittleBit` pushed-checkpoint layout, exactly as
/// emitted by the reference repo's `pack_weights` + `binary_packer.py`:
///
/// * `U_packed` / `V_packed` (path 0) and `U_R_packed` / `V_R_packed`
///   (path 1) as `I32` `[rows, ceil(cols/32)]` word matrices, packed
///   LSB-first under the REAL packer polarity (−1 → bit 1, +1 → bit 0),
///   each with an `I64` `[2]` companion `U_shape` / `V_shape` /
///   `U_R_shape` / `V_R_shape` holding the exact **unpadded** dims;
/// * split scales `u1` (h), `u2` (l_u), `v1` (l_v), `v2` (g) — and their
///   `_R` path-1 twins — as BF16 `[1, N]` vectors;
/// * BF16 `embed_tokens` / `lm_head` / RMSNorm weights (`--embed-q8`
///   quantizes the BF16 embeddings to Q8_0);
/// * `_eff_bit_actual` / `_eff_bit_target` / `_split_dim_final` metadata
///   buffers, which must NOT reach the `.lbit`.
///
/// Ranks are deliberately NOT multiples of 32 (90 / 58) and `d_in = 200`
/// leaves 8 tail bits per row, so the companion-shape trimming is load
/// bearing; the fixture even writes garbage 1-bits into the tail positions
/// (the real packer pads +1 → bit 0) to prove the trimmer ignores them.
#[test]
fn converter_samsunglabs_real_packed_layout() {
    let dir = tmpdir("convert-samsung-real");
    let mut rng = Rng::new(0x5A4E);
    let prefix = "model.layers.0.self_attn.q_proj";
    let (d_out, d_in) = (96usize, 200usize); // hidden = 200; ceil(200/32) = 7 words
    let ranks = [90usize, 58usize]; // ceil(90/32)=3, ceil(58/32)=2 — both tailed

    fn bf16_round(v: f32) -> f32 {
        bf16_bits_to_f32(f32_to_bf16_bits(v))
    }
    fn bf16_le(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .map(|&v| f32_to_bf16_bits(v))
            .flat_map(|b| b.to_le_bytes())
            .collect()
    }
    fn i64_le(vals: &[i64]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    /// Pack EXACTLY like `binary_packer.py` (LSB-first, −1 → bit 1), with
    /// adversarial garbage 1-bits in every tail position.
    fn pack_words_real(signs: &[i8], rows: usize, logical_cols: usize) -> Vec<u8> {
        assert_eq!(signs.len(), rows * logical_cols);
        let words = logical_cols.div_ceil(32);
        let mut out = Vec::with_capacity(rows * words * 4);
        for row in 0..rows {
            for w in 0..words {
                let mut word = 0u32;
                for k in 0..32u32 {
                    let col = w * 32 + k as usize;
                    if col < logical_cols {
                        if signs[row * logical_cols + col] < 0 {
                            word |= 1 << k; // real packer: −1 → bit 1
                        }
                    } else {
                        word |= 1 << k; // garbage tail bit (real packer writes 0)
                    }
                }
                out.extend_from_slice(&word.to_le_bytes());
            }
        }
        out
    }

    // Source-of-truth factors per path: V stored (r, d_in) — the real
    // create_param(split_dim, in_features) layout.
    #[derive(Clone)]
    struct RealPath {
        u: Vec<i8>,       // U signs, (d_out, r)
        v: Vec<i8>,      // V signs, stored (r, d_in)
        u1: Vec<f32>,    // h, len d_out
        u2: Vec<f32>,    // l_u, len r
        v1: Vec<f32>,    // l_v, len r
        v2: Vec<f32>,    // g, len d_in
    }
    let src_paths: Vec<RealPath> = (0..2)
        .map(|p| {
            let r = ranks[p];
            RealPath {
                u: (0..d_out * r).map(|_| rng.next_sign()).collect(),
                v: (0..r * d_in).map(|_| rng.next_sign()).collect(),
                u1: (0..d_out).map(|_| rng.next_f32_01() * 1.5 + 0.25).collect(),
                u2: (0..r).map(|_| rng.next_f32_01() * 1e-5).collect(),
                v1: (0..r).map(|_| rng.next_f32_01() * 1e-6).collect(),
                v2: (0..d_in).map(|_| rng.next_f32_01() * 1.5 + 0.25).collect(),
            }
        })
        .collect();

    let mut tensors: Vec<(String, SfDType, Vec<u64>, Vec<u8>)> = Vec::new();
    for (p, suffix) in [(0usize, ""), (1usize, "_R")] {
        let rp = &src_paths[p];
        let r = ranks[p];
        tensors.push((
            format!("{prefix}.U{suffix}_packed"),
            SfDType::I32,
            vec![d_out as u64, r.div_ceil(32) as u64],
            pack_words_real(&rp.u, d_out, r),
        ));
        tensors.push((
            format!("{prefix}.U{suffix}_shape"),
            SfDType::I64,
            vec![2],
            i64_le(&[d_out as i64, r as i64]),
        ));
        tensors.push((
            format!("{prefix}.V{suffix}_packed"),
            SfDType::I32,
            vec![r as u64, d_in.div_ceil(32) as u64],
            pack_words_real(&rp.v, r, d_in),
        ));
        tensors.push((
            format!("{prefix}.V{suffix}_shape"),
            SfDType::I64,
            vec![2],
            i64_le(&[r as i64, d_in as i64]),
        ));
        // BF16 [1, N] split scales.
        tensors.push((
            format!("{prefix}.u1{suffix}"),
            SfDType::BF16,
            vec![1, d_out as u64],
            bf16_le(&rp.u1),
        ));
        tensors.push((
            format!("{prefix}.u2{suffix}"),
            SfDType::BF16,
            vec![1, r as u64],
            bf16_le(&rp.u2),
        ));
        tensors.push((
            format!("{prefix}.v1{suffix}"),
            SfDType::BF16,
            vec![1, r as u64],
            bf16_le(&rp.v1),
        ));
        tensors.push((
            format!("{prefix}.v2{suffix}"),
            SfDType::BF16,
            vec![1, d_in as u64],
            bf16_le(&rp.v2),
        ));
    }

    // Metadata buffers: consumed/dropped, never written to the .lbit.
    tensors.push((format!("{prefix}._eff_bit_actual"), SfDType::F32, vec![1], f32_le(&[0.55])));
    tensors.push((format!("{prefix}._eff_bit_target"), SfDType::F32, vec![1], f32_le(&[0.55])));
    tensors.push((format!("{prefix}._split_dim_final"), SfDType::I64, vec![1], i64_le(&[90])));

    // BF16 passthrough tensors: norm, embeddings, lm_head.
    let norm: Vec<f32> = (0..d_in).map(|_| rng.next_f32_01() + 0.5).collect();
    tensors.push((
        "model.norm.weight".into(),
        SfDType::BF16,
        vec![d_in as u64],
        bf16_le(&norm),
    ));
    let embed: Vec<f32> = (0..64 * d_in).map(|_| rng.next_f32() * 0.07).collect();
    tensors.push((
        "model.embed_tokens.weight".into(),
        SfDType::BF16,
        vec![64, d_in as u64],
        bf16_le(&embed),
    ));
    let head: Vec<f32> = (0..64 * d_in).map(|_| rng.next_f32() * 0.07).collect();
    tensors.push((
        "lm_head.weight".into(),
        SfDType::BF16,
        vec![64, d_in as u64],
        bf16_le(&head),
    ));

    std::fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "hidden_size": 200,
            "num_hidden_layers": 1,
            "intermediate_size": 320,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 64,
            "max_position_embeddings": 512,
            "rope_theta": 1000000.0,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": false
        }"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("littlebit_config.json"),
        r#"{"num_paths": 2, "path_names": ["pri", "res"]}"#,
    )
    .unwrap();
    write_safetensors(&dir.join("model.safetensors"), &tensors).unwrap();

    // Convert: BF16 embeddings → Q8_0.
    let stats = convert_checkpoint(
        &dir,
        &dir.join("out.lbit"),
        &ConvertOptions {
            embed_q8: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(stats.num_layers, 1);
    assert_eq!(stats.num_paths, 2);
    assert_eq!(stats.embed_dtype, DType::Q8_0);
    // 1 projection × 2 paths × 5 tensors + norm + embed + lm_head — and
    // NOT the 4 companions or 3 metadata buffers.
    assert_eq!(stats.num_tensors, 2 * 5 + 3);

    let f = LbitFile::open(&dir.join("out.lbit")).unwrap();
    assert_eq!(f.meta().arch, "qwen3");

    // (a) Companion / metadata tensors never reach the .lbit.
    let names = f.tensor_names();
    for n in names {
        assert!(!n.contains("U_shape"), "companion leaked: {n}");
        assert!(!n.contains("V_shape"), "companion leaked: {n}");
        assert!(!n.contains("_eff_bit"), "metadata buffer leaked: {n}");
        assert!(!n.contains("_split_dim"), "metadata buffer leaked: {n}");
    }
    assert!(names.contains(&format!("{prefix}.U_b.0")));
    assert!(names.contains(&format!("{prefix}.V_b.1")));
    assert!(names.contains(&"model.norm.weight".to_string()));

    // (b) Exact dims from the I64 companions (ranks 90 / 58, d_in 200).
    let layer = f.layer(prefix).unwrap();
    assert_eq!(layer.d_out, d_out);
    assert_eq!(layer.d_in, d_in);
    assert_eq!(layer.num_paths(), 2);
    assert_eq!(layer.paths[0].r, ranks[0]);
    assert_eq!(layer.paths[1].r, ranks[1]);

    // (c) Signs bit-exact for both paths — the polarity bridge (real packer
    // −1→bit1 → engine bit1→+1) and the tail trimming are both exercised.
    for (p, rp) in src_paths.iter().enumerate() {
        let r = ranks[p];
        for row in 0..d_out {
            for k in 0..r {
                let want = if rp.u[row * r + k] > 0 { 1.0 } else { -1.0 };
                assert_eq!(
                    layer.paths[p].u_b.sign_f32(row, k),
                    want,
                    "path {p} U row {row} bit {k}"
                );
            }
        }
        for k in 0..r {
            for j in 0..d_in {
                let want = if rp.v[k * d_in + j] > 0 { 1.0 } else { -1.0 };
                assert_eq!(
                    layer.paths[p].v_b_t.sign_f32(k, j),
                    want,
                    "path {p} V^T row {k} col {j}"
                );
            }
        }

        // (d) Scales: merged l = u2 ⊙ v1 exact F32 (subnormal territory);
        // h / g = BF16-decoded then F16-stored.
        let l = f.scale_vec(&format!("{prefix}.l.{p}")).unwrap();
        assert_eq!(l.dtype(), DType::F32);
        for k in 0..r {
            let want = bf16_round(rp.u2[k]) * bf16_round(rp.v1[k]);
            assert!(want > 0.0, "merged l[{k}] = {want} must be nonzero");
            assert_eq!(l.get(k), want, "path {p} l[{k}] must be exact F32");
        }
        let h = f.scale_vec(&format!("{prefix}.h.{p}")).unwrap();
        let g = f.scale_vec(&format!("{prefix}.g.{p}")).unwrap();
        assert_eq!(h.dtype(), DType::F16);
        assert_eq!(g.dtype(), DType::F16);
        for (i, &x) in rp.u1.iter().enumerate() {
            assert_eq!(h.get(i), f16_round(bf16_round(x)), "path {p} h[{i}]");
        }
        for (j, &x) in rp.v2.iter().enumerate() {
            assert_eq!(g.get(j), f16_round(bf16_round(x)), "path {p} g[{j}]");
        }
    }

    // (e) BF16 embeddings quantized to Q8_0 with the right geometry.
    let q8e = f.q8_matrix("model.embed_tokens.weight").unwrap();
    assert_eq!((q8e.rows(), q8e.cols()), (64, d_in as u64 as usize));
    assert_eq!(f.meta().vocab_size, 64);

    // (f) End-to-end eval parity against the dense reference built from the
    // ORIGINAL source tensors (l exact, h/g BF16→F16 double-rounded).
    let sy = SyntheticLayer {
        prefix: prefix.to_string(),
        d_in,
        d_out,
        paths: src_paths
            .iter()
            .map(|rp| Owned {
                h: rp.u1.iter().map(|&x| bf16_round(x)).collect(),
                u: rp.u.clone(),
                l: rp
                    .u2
                    .iter()
                    .zip(rp.v1.iter())
                    .map(|(&a, &b)| bf16_round(a) * bf16_round(b))
                    .collect(),
                v: rp.v.clone(),
                g: rp.v2.iter().map(|&x| bf16_round(x)).collect(),
            })
            .collect(),
    };
    let owned = MemLayer::new_exact_l(&sy);
    let owned_view = owned.view();
    let mut rng2 = Rng::new(0x1B17);
    let x: Vec<f32> = (0..d_in).map(|_| rng2.next_f32()).collect();
    let mut so = EvalScratch::new(&owned_view);
    let mut sm = EvalScratch::new(&layer);
    let mut oo = vec![0.0f32; d_out];
    let mut om = vec![0.0f32; d_out];
    let opts = EvalOpts {
        backend: Backend::Lut4Portable,
        pool: None,
    };
    eval_gemv(&owned_view, &x, &mut oo, &mut so, None, &opts);
    eval_gemv(&layer, &x, &mut om, &mut sm, None, &opts);
    assert_eq!(oo, om, "real-layout packed checkpoint must eval exactly");
}

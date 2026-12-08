//! Phase 4 integration tests: a tiny synthetic LittleBit-2 model + tokenizer
//! are written to disk, then the actual `littlebit` **binary** is spawned for
//! every subcommand (`convert`, `info`, `run`, `bench`, `ppl`) and its exit
//! code, stdout and stderr are asserted on — full end-to-end coverage of arg
//! parsing, tokenization, generation, logits dumping, benchmarking and
//! perplexity.
//!
//! The HF checkpoint fed to `convert` uses the `SamsungLabs/LittleBit`
//! naming aliases (`U`/`V` with I32-packed signs for the primary path,
//! `U_R`/`V_R` for the residual path, `l_u`/`l_v` split scales on path 0
//! vs. merged `l` on path 1) so the converter's alias/packing resilience is
//! exercised end-to-end too.

use littlebit_core::bitmatrix::BitMatrix;
use littlebit_core::bitpacking::pad_to_64;
use littlebit_core::fp::f32_to_f16_bits;
use littlebit_core::testutil::Rng;
use littlebit_core::DType;
use littlebit_format::safetensors::{write_safetensors, SfDType};
use littlebit_format::writer::{write_lbit, TensorWrite};
use littlebit_format::LbitFile;
use std::path::{Path, PathBuf};
use std::process::Command;

// ---------------------------------------------------------------------------
// Model geometry (mirrors the Phase-3 tiny tests, vocab enlarged to 512 so a
// real byte-level BPE tokenizer fits the id space).
// ---------------------------------------------------------------------------

const HIDDEN: usize = 64;
const LAYERS: usize = 2;
const INTER: usize = 176;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 16;
const VOCAB: usize = 512;
const MAX_POS: usize = 128;
const RANK: usize = 32;

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let d = std::env::temp_dir().join(format!("littlebit-cli-it-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        TempDir(d)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().map(|&v| f32_to_f16_bits(v)).flat_map(|b| b.to_le_bytes()).collect()
}
fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// GPT-2 `bytes_to_unicode` table (byte → code point).
fn bytes_to_unicode() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut n = 0u32;
    for b in 0..=255u8 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let cp = if printable { b as u32 } else { 256 + n };
        if !printable { n += 1; }
        table[b as usize] = cp;
    }
    table
}

/// A minimal byte-level BPE `tokenizer.json` (256 byte tokens, one merge,
/// BOS/EOS added tokens, TemplateProcessing post-processor) with a sibling
/// `tokenizer_config.json` carrying the EOS token.
///
/// Returns (tokenizer path, the expected ids of "hello world").
fn write_tokenizer_json(dir: &Path) -> (PathBuf, Vec<u32>) {
    let b2u = bytes_to_unicode();
    let esc = |c: char| -> String {
        match c {
            '"' => "\\\"".to_string(),
            '\\' => "\\\\".to_string(),
            o => o.to_string(),
        }
    };
    // vocab: 256 byte chars (ids 0..255), merge "he" → 256,
    // <|begin_of_text|> → 508, <|end_of_text|> → 509.
    let mut vocab = String::from("{");
    for b in 0..=255u8 {
        if b > 0 { vocab.push(','); }
        vocab.push_str(&format!("\"{}\":{}", esc(char::from_u32(b2u[b as usize]).unwrap()), b));
    }
    vocab.push_str(",\"he\":256,\"<|begin_of_text|>\":508,\"<|end_of_text|>\":509}");
    let json = format!(
        r#"{{"version":"1.0",
            "added_tokens":[
              {{"id":508,"content":"<|begin_of_text|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}},
              {{"id":509,"content":"<|end_of_text|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}
            ],
            "normalizer":null,
            "pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}},
            "post_processor":{{"type":"TemplateProcessing",
              "single":[{{"SpecialToken":{{"id":"<|begin_of_text|>","type_id":0}}}},{{"Sequence":{{"id":"$A","type_id":0}}}}],
              "pair":[{{"SpecialToken":{{"id":"<|begin_of_text|>","type_id":0}}}},{{"Sequence":{{"id":"$A","type_id":0}}}},{{"Sequence":{{"id":"$B","type_id":1}}}}]}},
            "decoder":{{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":false}},
            "model":{{"type":"BPE","dropout":null,"unk_token":null,"continuing_subunit_prefix":null,
              "end_of_word_suffix":null,"fuse_unk":null,"byte_fallback":null,"ignore_merges":false,
              "vocab":{vocab},"merges":["h e"]}}}}"#
    );
    let tok_path = dir.join("tokenizer.json");
    std::fs::write(&tok_path, json).unwrap();
    let cfg = r#"{"eos_token":"<|end_of_text|>"}"#;
    std::fs::write(dir.join("tokenizer_config.json"), cfg).unwrap();

    // Expected ids for "hello world": BOS + [he, l, l, o, ' ', w, o, r, l, d]
    // (merge (h,e) applies; the space joins "world" as its leading byte).
    let ids = vec![
        508u32, 256, 'l' as u32, 'l' as u32, 'o' as u32, ' ' as u32, 'w' as u32,
        'o' as u32, 'r' as u32, 'l' as u32, 'd' as u32,
    ];
    (tok_path, ids)
}

// ---------------------------------------------------------------------------
// HF checkpoint builder (SamsungLabs/LittleBit naming, P = pri + res)
// ---------------------------------------------------------------------------

fn write_hf_checkpoint(dir: &Path, seed: u64) {
    std::fs::create_dir_all(dir).unwrap();
    let mut rng = Rng::new(seed);
    let q_dim = HEADS * HEAD_DIM;
    let kv_dim = KV_HEADS * HEAD_DIM;

    let config = format!(
        r#"{{"model_type":"llama","architectures":["LlamaForCausalLM"],
        "hidden_size":{HIDDEN},"num_hidden_layers":{LAYERS},"intermediate_size":{INTER},
        "num_attention_heads":{HEADS},"num_key_value_heads":{KV_HEADS},"head_dim":{HEAD_DIM},
        "vocab_size":{VOCAB},"max_position_embeddings":{MAX_POS},"rope_theta":500000.0,
        "rms_norm_eps":1e-5,"tie_word_embeddings":false}}"#
    );
    std::fs::write(dir.join("config.json"), config).unwrap();

    let mut tensors: Vec<(String, SfDType, Vec<u64>, Vec<u8>)> = Vec::new();
    let dims = [
        (HIDDEN, q_dim),  // q
        (HIDDEN, kv_dim), // k
        (HIDDEN, kv_dim), // v
        (q_dim, HIDDEN),  // o
        (HIDDEN, INTER),  // gate
        (HIDDEN, INTER),  // up
        (INTER, HIDDEN),  // down
    ];
    let proj_names = ["q", "k", "v", "o", "gate", "up", "down"];
    for li in 0..LAYERS {
        for (pi, pname) in proj_names.iter().enumerate() {
            let (d_in, d_out) = dims[pi];
            let prefix = if pi >= 4 {
                format!("model.layers.{li}.mlp.{pname}_proj")
            } else {
                format!("model.layers.{li}.self_attn.{pname}_proj")
            };
            for p in 0..2usize {
                let h: Vec<f32> = (0..d_out).map(|_| rng.next_f32_01() + 0.25).collect();
                let g: Vec<f32> = (0..d_in).map(|_| rng.next_f32_01() + 0.25).collect();
                let lu: Vec<f32> = (0..RANK).map(|_| rng.next_f32_01() * 0.01).collect();
                let lv: Vec<f32> = (0..RANK).map(|_| rng.next_f32_01() * 0.01).collect();
                // U_b signs (d_out × r) — I32-packed words per row (RANK/32 = 1).
                let u_signs: Vec<i8> = (0..d_out * RANK).map(|_| rng.next_sign()).collect();
                let mut u_words = Vec::with_capacity(d_out * 4);
                for row in 0..d_out {
                    let mut word = 0u32;
                    for k in 0..RANK {
                        if u_signs[row * RANK + k] > 0 { word |= 1 << k; }
                    }
                    u_words.extend_from_slice(&word.to_le_bytes());
                }
                // V_b signs stored (d_in, r) — I8 bytes.
                let v_signs: Vec<i8> = (0..d_in * RANK).map(|_| rng.next_sign()).collect();
                let v_bytes: Vec<u8> = v_signs.iter().map(|&s| if s > 0 { 1u8 } else { 0 }).collect();

                tensors.push((format!("{prefix}.h.{p}"), SfDType::F32, vec![d_out as u64], f32_bytes(&h)));
                if p == 0 {
                    // Path 0: (l_u, l_v) split scales + SamsungLabs U / V
                    // (I32-packed U; I8 V).
                    tensors.push((format!("{prefix}.l_u"), SfDType::F32, vec![RANK as u64], f32_bytes(&lu)));
                    tensors.push((format!("{prefix}.l_v"), SfDType::F32, vec![RANK as u64], f32_bytes(&lv)));
                    tensors.push((format!("{prefix}.U"), SfDType::I32, vec![d_out as u64, (RANK / 32) as u64], u_words));
                    tensors.push((format!("{prefix}.V"), SfDType::I8, vec![d_in as u64, RANK as u64], v_bytes));
                } else {
                    // Path 1: merged l + U_R / V_R as plain I8 signs.
                    let merged: Vec<f32> = lu.iter().zip(&lv).map(|(&a, &b)| a * b).collect();
                    tensors.push((format!("{prefix}.l.1"), SfDType::F32, vec![RANK as u64], f32_bytes(&merged)));
                    let u_i8: Vec<u8> = u_signs.iter().map(|&s| if s > 0 { 1u8 } else { 0 }).collect();
                    tensors.push((format!("{prefix}.U_R"), SfDType::I8, vec![d_out as u64, RANK as u64], u_i8));
                    tensors.push((format!("{prefix}.V_R"), SfDType::I8, vec![d_in as u64, RANK as u64], v_bytes.clone()));
                }
                tensors.push((format!("{prefix}.g.{p}"), SfDType::F32, vec![d_in as u64], f32_bytes(&g)));
            }
        }
        let lp = format!("model.layers.{li}");
        let attn_norm: Vec<f32> = (0..HIDDEN).map(|_| rng.next_f32_01() + 0.5).collect();
        let mlp_norm: Vec<f32> = (0..HIDDEN).map(|_| rng.next_f32_01() + 0.5).collect();
        tensors.push((format!("{lp}.input_layernorm.weight"), SfDType::F32, vec![HIDDEN as u64], f32_bytes(&attn_norm)));
        tensors.push((format!("{lp}.post_attention_layernorm.weight"), SfDType::F32, vec![HIDDEN as u64], f32_bytes(&mlp_norm)));
    }
    let final_norm: Vec<f32> = (0..HIDDEN).map(|_| rng.next_f32_01() + 0.5).collect();
    tensors.push(("model.norm.weight".into(), SfDType::F32, vec![HIDDEN as u64], f32_bytes(&final_norm)));
    let embed: Vec<f32> = (0..VOCAB * HIDDEN).map(|_| rng.next_f32() * 0.07).collect();
    tensors.push(("model.embed_tokens.weight".into(), SfDType::F32, vec![VOCAB as u64, HIDDEN as u64], f32_bytes(&embed)));
    let head: Vec<f32> = (0..VOCAB * HIDDEN).map(|_| rng.next_f32() * 0.07).collect();
    tensors.push(("lm_head.weight".into(), SfDType::F32, vec![VOCAB as u64, HIDDEN as u64], f32_bytes(&head)));

    write_safetensors(&dir.join("model.safetensors"), &tensors).unwrap();
}

// ---------------------------------------------------------------------------
// Direct .lbit writer (for run/bench/ppl/info tests, skipping convert)
// ---------------------------------------------------------------------------

fn write_tiny_lbit(path: &Path, seed: u64) {
    use littlebit_format::meta::{LayerDims, LittleBitMeta, ModelMeta};
    let mut rng = Rng::new(seed);
    let q_dim = HEADS * HEAD_DIM;
    let kv_dim = KV_HEADS * HEAD_DIM;
    let mut meta = ModelMeta {
        arch: "qwen3".into(),
        rope_theta: 1e6,
        qk_norm: true,
        littlebit: LittleBitMeta {
            num_paths: 2,
            path_names: vec!["pri".into(), "res".into()],
            layers: Default::default(),
        },
        ..Default::default()
    };
    meta.hidden_size = HIDDEN;
    meta.num_hidden_layers = LAYERS;
    meta.intermediate_size = INTER;
    meta.num_attention_heads = HEADS;
    meta.num_key_value_heads = KV_HEADS;
    meta.head_dim = HEAD_DIM;
    meta.vocab_size = VOCAB;
    meta.max_position_embeddings = MAX_POS;
    meta.rms_norm_eps = 1e-5;
    meta.tie_word_embeddings = false;

    let mut tensors: Vec<TensorWrite<'static>> = Vec::new();
    let dims = [
        (HIDDEN, q_dim), (HIDDEN, kv_dim), (HIDDEN, kv_dim), (q_dim, HIDDEN),
        (HIDDEN, INTER), (HIDDEN, INTER), (INTER, HIDDEN),
    ];
    let names = ["q", "k", "v", "o", "gate", "up", "down"];
    for li in 0..LAYERS {
        let lp = format!("model.layers.{li}");
        for (pi, pname) in names.iter().enumerate() {
            let (d_in, d_out) = dims[pi];
            let prefix = if pi < 4 {
                format!("{lp}.self_attn.{pname}_proj")
            } else {
                format!("{lp}.mlp.{pname}_proj")
            };
            let d_in_padded = pad_to_64(d_in);
            for p in 0..2usize {
                let r = RANK;
                let r_padded = pad_to_64(r);
                let h: Vec<f32> = (0..d_out).map(|_| rng.next_f32_01() + 0.25).collect();
                let l: Vec<f32> = (0..r).map(|_| rng.next_f32_01() * 0.005).collect();
                let u: Vec<i8> = (0..d_out * r).map(|_| rng.next_sign()).collect();
                let v: Vec<i8> = (0..r * d_in).map(|_| rng.next_sign()).collect();
                let g: Vec<f32> = (0..d_in).map(|_| rng.next_f32_01() + 0.25).collect();

                tensors.push(TensorWrite::bytes(&format!("{prefix}.h.{p}"), DType::F16, d_out as u64, 0, f16_bytes(&h)));
                let um = BitMatrix::from_signs_padded(&u, d_out, d_out, r, r_padded);
                tensors.push(TensorWrite::bytes(&format!("{prefix}.U_b.{p}"), DType::Bit1, d_out as u64, r_padded as u64, um.as_bytes().to_vec()));
                let mut l_pad = l.clone();
                l_pad.resize(r_padded, 0.0);
                tensors.push(TensorWrite::bytes(&format!("{prefix}.l.{p}"), DType::F32, r_padded as u64, 0, f32_bytes(&l_pad)));
                let vm = BitMatrix::from_signs_padded(&v, r, r_padded, d_in, d_in_padded);
                tensors.push(TensorWrite::bytes(&format!("{prefix}.V_b.{p}"), DType::Bit1, r_padded as u64, d_in_padded as u64, vm.as_bytes().to_vec()));
                let mut g_pad = g.clone();
                g_pad.resize(d_in_padded, 0.0);
                tensors.push(TensorWrite::bytes(&format!("{prefix}.g.{p}"), DType::F16, d_in_padded as u64, 0, f16_bytes(&g_pad)));
            }
            meta.littlebit.layers.insert(prefix.clone(), LayerDims {
                d_in, d_out,
                ranks: [RANK, RANK, 0, 0, 0, 0, 0, 0],
                n_paths: 2,
            });
        }
        let norm: Vec<f32> = (0..HIDDEN).map(|_| rng.next_f32_01() + 0.5).collect();
        let qkn: Vec<f32> = (0..HEAD_DIM).map(|_| rng.next_f32_01() + 0.5).collect();
        tensors.push(TensorWrite::bytes(&format!("{lp}.input_layernorm.weight"), DType::F16, HIDDEN as u64, 0, f16_bytes(&norm)));
        tensors.push(TensorWrite::bytes(&format!("{lp}.post_attention_layernorm.weight"), DType::F16, HIDDEN as u64, 0, f16_bytes(&norm.clone())));
        tensors.push(TensorWrite::bytes(&format!("{lp}.self_attn.q_norm.weight"), DType::F16, HEAD_DIM as u64, 0, f16_bytes(&qkn)));
        tensors.push(TensorWrite::bytes(&format!("{lp}.self_attn.k_norm.weight"), DType::F16, HEAD_DIM as u64, 0, f16_bytes(&qkn.clone())));
    }
    let fin: Vec<f32> = (0..HIDDEN).map(|_| rng.next_f32_01() + 0.5).collect();
    tensors.push(TensorWrite::bytes("model.norm.weight", DType::F16, HIDDEN as u64, 0, f16_bytes(&fin)));
    let embed: Vec<f32> = (0..VOCAB * HIDDEN).map(|_| rng.next_f32() * 0.07).collect();
    tensors.push(TensorWrite::bytes("model.embed_tokens.weight", DType::F16, VOCAB as u64, HIDDEN as u64, f16_bytes(&embed)));
    let head: Vec<f32> = (0..VOCAB * HIDDEN).map(|_| rng.next_f32() * 0.07).collect();
    tensors.push(TensorWrite::bytes("lm_head.weight", DType::F16, VOCAB as u64, HIDDEN as u64, f16_bytes(&head)));

    write_lbit(path, &mut meta, tensors).unwrap();
}

// ---------------------------------------------------------------------------
// Test harness
// ---------------------------------------------------------------------------

fn run_cli(args: &[String]) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_littlebit"))
        .args(args)
        .output()
        .expect("spawn littlebit");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn sv(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

#[test]
fn cli_full_pipeline_end_to_end() {
    let dir = TempDir::new("e2e");
    let root = &dir.0;

    // ---- 1. convert (HF checkpoint with SamsungLabs naming) → .lbit ----
    let hf = root.join("hf");
    write_hf_checkpoint(&hf, 0xC0FFEE);
    // tokenizer.json in the checkpoint dir → embedded into the .lbit.
    let (_tok_path, _want_ids) = write_tokenizer_json(&hf);
    let lbit = root.join("model.lbit");
    let (code, out, err) = run_cli(&sv(&[
        "convert", "--input", hf.to_str().unwrap(), "--output", lbit.to_str().unwrap(),
    ]));
    assert_eq!(code, 0, "convert exit: {err}");
    assert!(out.contains("convert:"), "convert stdout: {out}");
    assert!(out.contains("bpp"), "convert bpp stats: {out}");
    assert!(out.contains("tokenizer       : embedded in .lbit"), "convert tokenizer embed: {out}");
    // The converted file opens and reports the right shape.
    let f = LbitFile::open(&lbit).unwrap();
    assert_eq!(f.meta().arch, "llama3");
    assert_eq!(f.meta().vocab_size, VOCAB);
    assert_eq!(f.meta().littlebit.num_paths, 2);
    assert!(f.meta().tokenizer_json.is_some(), "tokenizer blob must be embedded");
    assert_eq!(f.meta().tokenizer_eos_token.as_deref(), Some("<|end_of_text|>"));
    // 7 projections × 2 layers × 2 paths × 5 tensors + 2 norms per layer × 2
    // + final norm + embed + lm_head.
    assert_eq!(f.tensor_count(), LAYERS * 7 * 2 * 5 + LAYERS * 2 + 3);

    // ---- 2. info ----
    let (code, out, err) = run_cli(&sv(&["info", "-m", lbit.to_str().unwrap()]));
    assert_eq!(code, 0, "info exit: {err}");
    assert!(out.contains("effective bpp"), "info: {out}");
    assert!(out.contains("tensor breakdown"), "info: {out}");
    assert!(out.contains("arch"), "info: {out}");

    // ---- 3. run with explicit tokenizer (text prompt; --tokenizer overrides) ----
    // (re-write the tokenizer in the root dir for the explicit-path check)
    let (tok_path, want_ids) = write_tokenizer_json(root);
    let logits = root.join("logits.txt");
    let (code, _out, err) = run_cli(&sv(&[
        "run", "-m", lbit.to_str().unwrap(),
        "-p", "hello world",
        "--tokenizer", tok_path.to_str().unwrap(),
        "--max-tokens", "4", "--temp", "0.0", "--seed", "7",
        "--logits-out", logits.to_str().unwrap(), "--verbose",
        "--backend", "scalar",
    ]));
    assert_eq!(code, 0, "run exit: {err}");
    // Prompt ids (printed by --verbose) match the tokenizer exactly.
    assert!(err.contains("prompt ids : ["), "run verbose: {err}");
    let ids_line = err.lines().find(|l| l.starts_with("prompt ids")).unwrap();
    let got_ids: Vec<u32> = ids_line
        .trim_start_matches("prompt ids : ")
        .trim_matches(|c| c == '[' || c == ']')
        .split(',')
        .map(|t| t.trim().parse::<u32>().unwrap())
        .collect();
    assert_eq!(got_ids, want_ids, "tokenization mismatch: {err}");
    // Performance stats on stderr.
    assert!(err.contains("prefill:"), "run stats: {err}");
    assert!(err.contains("decode :"), "run stats: {err}");
    assert!(err.contains("memory :"), "run stats: {err}");
    // Logits dump: 512 lines of floats.
    let txt = std::fs::read_to_string(&logits).unwrap();
    let n_lines = txt.lines().count();
    assert_eq!(n_lines, VOCAB, "logits lines: {n_lines}");
    assert!(txt.lines().all(|l| l.parse::<f32>().is_ok()));

    // ---- 3b. run with the EMBEDDED tokenizer (no --tokenizer flag) ----
    let (code, _out, err) = run_cli(&sv(&[
        "run", "-m", lbit.to_str().unwrap(),
        "-p", "hello world", "--max-tokens", "4", "--temp", "0.0",
        "--verbose", "--backend", "scalar",
    ]));
    assert_eq!(code, 0, "run embedded-tokenizer exit: {err}");
    assert!(err.contains("tokenizer : embedded in .lbit"), "embedded source: {err}");
    let ids_line2 = err.lines().find(|l| l.starts_with("prompt ids")).unwrap();
    let got_ids2: Vec<u32> = ids_line2
        .trim_start_matches("prompt ids : ")
        .trim_matches(|c| c == '[' || c == ']')
        .split(',')
        .map(|t| t.trim().parse::<u32>().unwrap())
        .collect();
    assert_eq!(got_ids2, want_ids, "embedded tokenizer must tokenize identically");

    // ---- 4. run without tokenizer, --ids mode ----
    let (code, _out, err) = run_cli(&sv(&[
        "run", "-m", lbit.to_str().unwrap(), "--ids", "5,10,15", "--max-tokens", "2",
    ]));
    assert_eq!(code, 0, "run --ids exit: {err}");
    assert!(err.contains("decode :"), "run --ids stats: {err}");

    // ---- 5. text prompt without a tokenizer → clean error ----
    // (the direct-write tiny.lbit below carries no embedded tokenizer)
    let dir2 = TempDir::new("notok");
    let lbit2 = dir2.0.join("bare.lbit");
    write_tiny_lbit(&lbit2, 0xC0FFEE); // same seed → same model, no tokenizer
    let (code, _, err) = run_cli(&sv(&[
        "run", "-m", lbit2.to_str().unwrap(), "-p", "hello", "--max-tokens", "1",
    ]));
    assert_eq!(code, 1, "run without tokenizer should fail: {err}");
    assert!(err.contains("--tokenizer"), "run no-tokenizer error: {err}");

    // ---- 6. bench ----
    let (code, out, err) = run_cli(&sv(&[
        "bench", "-m", lbit.to_str().unwrap(),
        "--prompt-len", "8", "--gen-len", "8", "--reps", "1", "--backend", "scalar",
    ]));
    assert_eq!(code, 0, "bench exit: {err}");
    assert!(out.contains("pp8"), "bench pp: {out}");
    assert!(out.contains("tg8"), "bench tg: {out}");
    assert!(out.contains("tok/s"), "bench rate: {out}");

    // ---- 7. ppl over a text file (deterministic) ----
    let text = root.join("text.txt");
    let corpus = "the quick brown fox jumps over the lazy dog. \
                  pack my box with five dozen liquor jugs. \
                  sphinx of black quartz judge my vow.";
    std::fs::write(&text, corpus.repeat(3)).unwrap();
    let ppl_args = sv(&[
        "ppl", "-m", lbit.to_str().unwrap(),
        "--file", text.to_str().unwrap(),
        "--tokenizer", tok_path.to_str().unwrap(),
        "--ctx", "16", "--stride", "8", "--backend", "scalar",
        "--max-seq", "512",
    ]);
    let (code, out, err) = run_cli(&ppl_args);
    assert_eq!(code, 0, "ppl exit: {err}");
    assert!(out.contains("perplexity"), "ppl output: {out}");
    assert!(out.contains("windows"), "ppl output: {out}");
    let (code2, out2, _) = run_cli(&ppl_args);
    assert_eq!(code2, 0);
    assert_eq!(out, out2, "ppl must be deterministic");
}

#[test]
fn cli_bad_flags_rejected() {
    let (code, _, err) = run_cli(&sv(&["run", "--bogus"]));
    assert_eq!(code, 2);
    assert!(err.contains("unknown option"), "err: {err}");
    let (code, _, _) = run_cli(&sv(&["frobnicate"]));
    assert_eq!(code, 2);
    let (code, _, err) = run_cli(&sv(&["info"]));
    assert_eq!(code, 1, "missing -m: {err}");
    assert!(err.contains("--m"), "err: {err}");
    // Pinned unavailable backend is rejected up front (as an arg error).
    let (code, _, err) = run_cli(&sv(&["run", "-m", "x.lbit", "--backend", "neon"]));
    if !cfg!(target_arch = "aarch64") {
        assert_eq!(code, 1);
        assert!(err.contains("neon"), "err: {err}");
    }
}

/// Qwen3 (QK-Norm) tiny model: run/bench/ppl over a directly-written .lbit,
/// exercising the Qwen3 graph through the CLI with F16 cache and threads.
#[test]
fn cli_qwen3_model_run_bench_ppl() {
    let dir = TempDir::new("qwen3");
    let root = &dir.0;
    let lbit = root.join("tiny.lbit");
    write_tiny_lbit(&lbit, 0x5EED_1234);

    let (tok_path, _) = write_tokenizer_json(root);
    let (code, out, err) = run_cli(&sv(&["info", "-m", lbit.to_str().unwrap()]));
    assert_eq!(code, 0, "info exit: {err}");
    assert!(out.contains("qk-norm         : true"), "info: {out}");

    let (code, _, err) = run_cli(&sv(&[
        "run", "-m", lbit.to_str().unwrap(),
        "-p", "hello",
        "--tokenizer", tok_path.to_str().unwrap(),
        "--max-tokens", "8", "--temp", "0.0",
        "--threads", "2", "--cache-f16",
    ]));
    assert_eq!(code, 0, "qwen3 run exit: {err}");
    assert!(err.contains("decode :"), "qwen3 run stats: {err}");

    let (code, out, err) = run_cli(&sv(&[
        "bench", "-m", lbit.to_str().unwrap(),
        "--prompt-len", "4", "--gen-len", "4", "--reps", "1", "--cache-f16",
    ]));
    assert_eq!(code, 0, "bench exit: {err}");
    assert!(out.contains("tg4"), "bench: {out}");

    let text = root.join("text.txt");
    std::fs::write(&text, "hello world hello world hello world hello world").unwrap();
    let (code, out, err) = run_cli(&sv(&[
        "ppl", "-m", lbit.to_str().unwrap(),
        "--file", text.to_str().unwrap(),
        "--tokenizer", tok_path.to_str().unwrap(),
        "--ctx", "8", "--stride", "4", "--cache-f16",
    ]));
    assert_eq!(code, 0, "ppl exit: {err}");
    assert!(out.contains("perplexity"), "ppl: {out}");
}

/// Interactive `chat`: a scripted two-turn conversation over stdin (plus
/// `/reset` and `/exit`), driven through a pipe with the llama3 template —
/// the warm-KV multi-turn path end-to-end. Also covers chat over the Qwen3
/// template (im_start/im_end) and the no-tokenizer error path.
#[test]
fn cli_chat_scripted_multi_turn() {
    use std::io::Write as _;
    let dir = TempDir::new("chat");
    let root = &dir.0;
    let lbit = root.join("tiny.lbit");
    write_tiny_lbit(&lbit, 0x5EED_1234); // arch=qwen3, no embedded tokenizer
    let (tok_path, _) = write_tokenizer_json(root);

    // ---- llama3 chat: system + 2 turns + /reset + 1 turn + /exit ----
    let hf = root.join("hf-llama");
    write_hf_checkpoint(&hf, 0xA11CE);
    // tokenizer.json in the checkpoint dir → embedded into the .lbit.
    let (_tok2, _) = write_tokenizer_json(&hf);
    let lbit3 = root.join("llama3.lbit");
    let (code, _out, err) = run_cli(&sv(&[
        "convert", "--input", hf.to_str().unwrap(), "--output", lbit3.to_str().unwrap(),
    ]));
    assert_eq!(code, 0, "convert for chat: {err}");

    let script = "hello there\nhow are you\n/reset\nfresh start\n/exit\n";
    // 4 user> markers = prompt before each of 3 turns + final /exit prompt.
    let (code, out, err) = {
        let mut child = Command::new(env!("CARGO_BIN_EXE_littlebit"))
            .args([
                "chat", "-m", lbit3.to_str().unwrap(),
                "--system", "You are a tiny test model.",
                "--temp", "0.0", "--max-tokens", "8", "--backend", "scalar",
                "--max-seq", "128",
            ])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn littlebit chat");
        {
            let mut stdin = child.stdin.take().unwrap();
            stdin.write_all(script.as_bytes()).unwrap();
        }
        let out = child.wait_with_output().expect("chat wait");
        (
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };
    assert_eq!(code, 0, "chat exit: {err}");
    // Chat banner + commands on stderr; tokenizer resolved from the blob.
    assert!(err.contains("littlebit chat"), "chat banner: {err}");
    assert!(err.contains("tokenizer: embedded in .lbit"), "embedded tokenizer: {err}");
    assert!(err.contains("commands: /reset"), "chat commands hint: {err}");
    assert!(err.contains("(conversation reset)"), "reset executed: {err}");
    // Three user turns consumed (two before /reset, one after) and three
    // assistant replies; the `turns` counter itself resets on /reset.
    // 5 user> markers = 4 turn prompts + the final pre-EOF prompt.
    assert_eq!(err.matches("user>").count(), 5, "user markers: {err}");
    assert_eq!(err.matches("assistant>").count(), 3, "assistant markers: {err}");
    // Session summary present (post-reset counter).
    assert!(err.contains("session:"), "session summary: {err}");
    assert!(err.contains("1 turns"), "turns counted post-reset: {err}");

    // ---- qwen3 chat over the direct-write model + explicit --tokenizer ----
    let script2 = "hi\n/exit\n";
    let (code, out2, err2) = {
        let mut child = Command::new(env!("CARGO_BIN_EXE_littlebit"))
            .args([
                "chat", "-m", lbit.to_str().unwrap(),
                "--tokenizer", tok_path.to_str().unwrap(),
                "--temp", "0.0", "--max-tokens", "4", "--backend", "scalar",
            ])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn qwen3 chat");
        {
            let mut stdin = child.stdin.take().unwrap();
            stdin.write_all(script2.as_bytes()).unwrap();
        }
        let out = child.wait_with_output().expect("chat wait");
        (
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };
    assert_eq!(code, 0, "qwen3 chat exit: {err2}");
    assert!(err2.contains("tokenizer: explicit --tokenizer"), "explicit tokenizer: {err2}");
    assert!(err2.contains("session:"), "qwen3 session summary: {err2}");
    let _ = out;
    let _ = out2;

    // ---- chat without any tokenizer → clean error ----
    let bare = root.join("bare.lbit");
    write_tiny_lbit(&bare, 0xBEEF);
    let (code, _, err3) = run_cli(&sv(&["chat", "-m", bare.to_str().unwrap()]));
    assert_eq!(code, 1, "chat without tokenizer should fail: {err3}");
    assert!(err3.contains("tokenizer"), "chat no-tokenizer error: {err3}");
}

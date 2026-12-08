//! Shared CLI plumbing: option tables, backend pinning, model loading, and
//! effective-bpp / tensor-breakdown reporting shared by `convert` and `info`.

use crate::args::Args;
use crate::tokenizer::Tokenizer;
use littlebit_format::json::Json;
use littlebit_format::meta::ModelMeta;
use littlebit_format::reader::LbitFile;
use littlebit_kernels::dispatch::{avx2_available, Backend};
use littlebit_models::model::{LittleBitModel, ModelOpts};
use littlebit_models::kv::CacheDType;
use std::path::Path;
use std::time::Instant;

/// Option grammar for `run`.
pub const RUN_KEYS: &[&str] = &[
    "m", "model", "p", "prompt", "ids", "tokenizer", "max-tokens", "temp", "top-k",
    "top-p", "seed", "threads", "backend", "cache", "logits-out", "max-seq",
];
pub const RUN_BOOLS: &[&str] = &["cache-f16", "no-bos", "verbose", "ids-as-prompt"];

/// Option grammar for `bench`.
pub const BENCH_KEYS: &[&str] = &["m", "model", "prompt-len", "gen-len", "threads", "backend", "reps", "max-seq"];
pub const BENCH_BOOLS: &[&str] = &["cache-f16", "verbose"];

/// Option grammar for `ppl`.
pub const PPL_KEYS: &[&str] = &["m", "model", "file", "tokenizer", "ctx", "stride", "threads", "backend", "max-seq"];
pub const PPL_BOOLS: &[&str] = &["cache-f16", "verbose"];

/// Option grammar for `convert`.
pub const CONVERT_KEYS: &[&str] = &["input", "output"];
pub const CONVERT_BOOLS: &[&str] = &["embed-q8", "head-q8", "verbose"];

/// Option grammar for `info`.
pub const INFO_KEYS: &[&str] = &["m", "model"];
pub const INFO_BOOLS: &[&str] = &["verbose"];

/// Option grammar for `chat`.
pub const CHAT_KEYS: &[&str] = &[
    "m", "model", "tokenizer", "system", "temp", "top-k", "top-p", "seed",
    "threads", "backend", "max-tokens", "max-seq",
];
pub const CHAT_BOOLS: &[&str] = &["cache-f16", "verbose", "no-bos"];

/// Parse `--backend auto|scalar|portable|avx2|neon` → `Option<Backend>`
/// (`auto` = detect). Pinned backends the host cannot run are hard errors.
pub fn parse_backend(s: &str) -> Result<Option<Backend>, String> {
    let b = match s {
        "auto" => return Ok(None),
        "scalar" | "scalar-oracle" => Backend::ScalarOracle,
        "portable" | "lut4-portable" => Backend::Lut4Portable,
        "avx2" | "lut4-avx2" => {
            if !avx2_available() {
                return Err("backend 'avx2' pinned but AVX2 is not available on this host".into());
            }
            Backend::Lut4Avx2
        }
        "neon" | "lut4-neon" => {
            if cfg!(not(target_arch = "aarch64")) {
                return Err("backend 'neon' pinned but this host is not aarch64".into());
            }
            Backend::Lut4Neon
        }
        other => {
            return Err(format!(
                "unknown backend '{other}' (auto | scalar | portable | avx2 | neon)"
            ))
        }
    };
    Ok(Some(b))
}

/// Model options shared by `run` / `bench` / `ppl`.
pub fn model_opts(args: &Args) -> Result<ModelOpts, String> {
    let backend = match args.get_any(&["backend"]) {
        None => None,
        Some(s) => parse_backend(s)?,
    };
    Ok(ModelOpts {
        backend,
        threads: args.usize_or(&["threads"], 0)?,
        max_seq: args.usize_or(&["max-seq"], 0)?,
        cache_dtype: cache_dtype(args),
    })
}

fn cache_dtype(args: &Args) -> CacheDType {
    if args.flag("cache-f16") {
        CacheDType::F16
    } else {
        CacheDType::F32
    }
}

/// Resolve a tokenizer for `run` / `ppl` / `chat`:
///
/// 1. `--tokenizer <path>` (explicit — always wins; a sibling
///    `tokenizer_config.json` is picked up for EOS),
/// 2. else the **embedded tokenizer blob** the `.lbit` metadata carries
///    (single-file distribution), with EOS resolved from the blob's
///    `added_tokens` + the converter-recorded `tokenizer_eos_token`,
/// 3. else `None`.
///
/// Returns `(tokenizer, source)`; the source string is printed by `--verbose`.
pub fn resolve_tokenizer(
    args: &Args,
    model_path: &str,
) -> Result<(Option<Tokenizer>, &'static str), String> {
    if let Some(t) = args.get_any(&["tokenizer"]) {
        let tok = Tokenizer::from_path(Path::new(t)).map_err(|e| format!("{e}"))?;
        return Ok((Some(tok), "explicit --tokenizer"));
    }
    // Embedded blob: open the model header + metadata only (cheap; the
    // weight payloads are never touched).
    let file = LbitFile::open(Path::new(model_path)).map_err(|e| format!("open {model_path}: {e}"))?;
    if let Some(blob) = &file.meta().tokenizer_json {
        let root = Json::parse(blob).map_err(|e| format!("embedded tokenizer blob: {e}"))?;
        let mut tok = Tokenizer::from_json(
            &root,
            None, // no sibling tokenizer_config.json inside the blob
        )
        .map_err(|e| format!("embedded tokenizer: {e}"))?;
        // EOS the converter recorded from the checkpoint's
        // tokenizer_config.json (generation stop + chat turn separator).
        if tok.eos.is_none() {
            if let Some(eos) = &file.meta().tokenizer_eos_token {
                tok.eos = tok.id_of(eos);
            }
        }
        return Ok((Some(tok), "embedded in .lbit"));
    }
    Ok((None, "none"))
}

/// Open the model file and build the model, printing one load line to stderr.
pub fn load_model(path: &str, opts: &ModelOpts) -> Result<LittleBitModel<'static>, String> {
    let p = Path::new(path);
    let t0 = Instant::now();
    let file = LbitFile::open(p).map_err(|e| format!("open {path}: {e}"))?;
    let meta = file.meta().clone();
    // Leak the file: every weight view borrows its mmap pages for the rest
    // of the process — exactly the CLI's lifetime.
    let file: &'static LbitFile = Box::leak(Box::new(file));
    let model = LittleBitModel::from_file(file, opts).map_err(|e| format!("{e}"))?;
    let dt = t0.elapsed().as_secs_f32();
    eprintln!(
        "load: {} ({} tensors, {}) in {dt:.2} s — backend {}, threads {}",
        path,
        file.tensor_count(),
        meta.arch,
        model.backend(),
        opts.threads.max(1),
    );
    Ok(model)
}

// ---------------------------------------------------------------------------
// Effective bpp + tensor breakdown (shared by `convert` / `info`)
// ---------------------------------------------------------------------------

/// LittleBit storage statistics of a `.lbit` file.
pub struct BppReport {
    /// Logical parameter count of the quantized projections.
    pub logical_params: usize,
    /// Bytes actually stored for those projections (all paths).
    pub stored_bytes: usize,
    /// Effective bits per logical weight (incl. scales and padding).
    pub bpp: f64,
    /// Dense tensors (embeddings / lm_head) bytes.
    pub dense_bytes: usize,
    /// Total file bytes.
    pub file_bytes: u64,
}

/// Compute the effective bpp of a `.lbit` file: total stored bytes of the
/// LittleBit projections (all paths, all scale tensors) divided by the
/// logical `Σ d_in·d_out`. Embeddings / `lm_head` are reported separately —
/// they are dense FP16/Q8_0 and outside the sub-1-bit budget.
pub fn bpp_report(file: &LbitFile, path: &str) -> Result<BppReport, String> {
    let meta = file.meta();
    let mut logical = 0usize;
    let mut stored = 0usize;
    for (prefix, ld) in &meta.littlebit.layers {
        logical += ld.d_in * ld.d_out;
        for p in 0..ld.n_paths {
            for f in ["h", "U_b", "l", "V_b", "g"] {
                let name = format!("{prefix}.{f}.{p}");
                let n = file
                    .raw_bytes(&name)
                    .map_err(|e| format!("{e}"))?
                    .len();
                stored += n;
            }
        }
    }
    let dense = ["model.embed_tokens.weight", "lm_head.weight"]
        .iter()
        .filter_map(|n| file.raw_bytes(n).ok())
        .map(|b| b.len())
        .sum::<usize>();
    let bpp = if logical > 0 {
        (stored as f64) * 8.0 / logical as f64
    } else {
        0.0
    };
    let file_bytes = std::fs::metadata(Path::new(path))
        .map(|m| m.len())
        .map_err(|e| format!("stat {path}: {e}"))?;
    Ok(BppReport {
        logical_params: logical,
        stored_bytes: stored,
        bpp,
        dense_bytes: dense,
        file_bytes,
    })
}

/// Per-dtype tensor count + bytes of the whole directory.
pub fn dtype_breakdown(file: &LbitFile) -> Vec<(String, usize, usize)> {
    use std::collections::BTreeMap;
    let mut m: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for i in 0..file.tensor_count() {
        if let Some((_, dt, _, _, nbytes)) = file.tensor_info(i) {
            let e = m.entry(format!("{dt}")).or_insert((0, 0));
            e.0 += 1;
            e.1 += nbytes as usize;
        }
    }
    m.into_iter().map(|(k, (n, b))| (k, n, b)).collect()
}

/// Human byte formatter (KiB / MiB / GiB).
pub fn fmt_bytes(n: f64) -> String {
    const K: f64 = 1024.0;
    if n >= K * K * K {
        format!("{:.2} GiB", n / (K * K * K))
    } else if n >= K * K {
        format!("{:.2} MiB", n / (K * K))
    } else if n >= K {
        format!("{:.2} KiB", n / K)
    } else {
        format!("{:.0} B", n)
    }
}

/// Model metadata summary block (shared by `info` and `run` banner).
pub fn meta_summary(meta: &ModelMeta) -> String {
    format!(
        concat!(
            "arch            : {} ({} layers, hidden {}, inter {}, heads {} / kv {}",
            ", head_dim {}, vocab {})\n",
            "context         : {} (rope_theta {}, eps {})\n",
            "qk-norm         : {}    tied embeddings: {}\n",
            "embed / head    : {} / {}\n",
            "littlebit       : {} paths ({}) over {} projections"
        ),
        meta.arch,
        meta.num_hidden_layers,
        meta.hidden_size,
        meta.intermediate_size,
        meta.num_attention_heads,
        meta.num_key_value_heads,
        meta.head_dim,
        meta.vocab_size,
        meta.max_position_embeddings,
        meta.rope_theta,
        meta.rms_norm_eps,
        meta.qk_norm,
        meta.tie_word_embeddings,
        meta.embed_dtype,
        meta.head_dtype,
        meta.littlebit.num_paths,
        meta.littlebit.path_names.join(","),
        meta.littlebit.layers.len(),
    )
}

/// Min / mean / max rank across projections (per path), for `info`.
pub fn rank_stats(meta: &ModelMeta) -> Vec<(usize, usize, usize, usize)> {
    let n = meta.littlebit.num_paths.max(1);
    let mut out = Vec::new();
    for p in 0..n {
        let ranks: Vec<usize> = meta
            .littlebit
            .layers
            .values()
            .filter(|ld| p < ld.n_paths)
            .map(|ld| ld.ranks[p])
            .collect();
        if !ranks.is_empty() {
            let (mn, mx) = (
                ranks.iter().copied().min().unwrap(),
                ranks.iter().copied().max().unwrap(),
            );
            let mean = ranks.iter().sum::<usize>() / ranks.len();
            out.push((p, mn, mean, mx));
        }
    }
    out
}

/// Parse a comma/space-separated token-id list (`"1,2,3"`).
pub fn parse_ids(s: &str) -> Result<Vec<u32>, String> {
    let ids: Result<Vec<u32>, _> = s
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<u32>())
        .collect();
    ids.map_err(|e| format!("invalid token id list '{s}': {e}"))
}

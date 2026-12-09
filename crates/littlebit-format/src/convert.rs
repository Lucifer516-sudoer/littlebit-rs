//! HuggingFace → `.lbit` converter.
//!
//! Input: a LittleBit / LittleBit-2 checkpoint directory
//! (`config.json`, optional `littlebit_config.json`, one or more
//! `*.safetensors` shards). Output: a single `.lbit` file.
//!
//! What the converter does per quantized projection (`self_attn.{q,k,v,o}_proj`,
//! `mlp.{gate,up,down}_proj` at any prefix) and per path `p ∈ {0..P}`:
//!
//! * **Packs** `U_b` (`d_out × r`) and `V_b` (`d_in × r`, or `r × d_in` —
//!   shape-driven transposition) with the engine's LSB-first packer and
//!   **verifies** 100% sign agreement before the bytes reach disk.
//! * **Merges** the central scale `l = l_u ⊙ l_v` elementwise (a `.lbit`
//!   stores the merged `l`; if the checkpoint already stores a merged `l`,
//!   it is passed through).
//! * **Pads** ranks and widths to multiples of 64 with exact zeros.
//! * Stores `h` and `g` as **F16** (the paper's bpp budget) but the merged
//!   central scale `l` as **F32**: real `SamsungLabs/LittleBit` checkpoints
//!   have merged scales down to `~1e-11`, which round-trip through F16
//!   subnormals as exact `0.0` — silently zeroing whole latent coordinates.
//!   `l` has only `r_padded` elements per path (vs `d_out + d_in` for
//!   `h`/`g` and the bit matrices), so the F32 upgrade is invisible in the
//!   bpp budget.
//!
//! Everything else (RMSNorm weights, embeddings, `lm_head`) is copied as F16
//! — or, with [`ConvertOptions::embed_q8`], `embed_tokens` / `lm_head` are
//! quantized to **Q8_0** so 0.1–0.55 bpp models aren't bloated by FP16
//! embeddings.
//!
//! Checkpoint naming tolerance: fields are recognized as `…{prefix}.{field}.{p}`,
//! `…{prefix}.{field}_{p}`, `…{prefix}.{p}.{field}` (numeric path selectors
//! only after/suffixed to the field; `pri`/`res` names accepted anywhere
//! adjacent), with `field ∈ {h, U_b, V_b, l_u, l_v, l, g}` — plus the
//! real `SamsungLabs/LittleBit` names: **`U_packed`/`V_packed`** for the
//! path-0 binary factors and **`U_R_packed`/`V_R_packed`** for the path-1
//! (residual) ones — `I32`/`U32` tensors packing 32 sign bits per word
//! LSB-first under the *real packer's polarity* (`bit == 1 → −1`), each
//! shipped with a companion `U_shape`/`V_shape`/`U_R_shape`/`V_R_shape`
//! `I64` tensor recording the exact **unpadded** `[rows, cols]` (e.g.
//! `I32 [4096, 26]` + `[4096, 824]`); and the split scale vectors
//! **`u1` → `h`** (BF16 `[1, d_out]`), **`u2` → `l_u`**, **`v1` → `l_v`**
//! (BF16 `[1, r]`), **`v2` → `g`** (BF16 `[1, d_in]`), with `_R`-suffixed
//! path-1 twins. The `*.U_shape` / `*.V_shape` / `*.U_R_shape` /
//! `*.V_R_shape` companions and the `*._eff_bit_actual` /
//! `*._eff_bit_target` / `*._split_dim_final` metadata buffers are
//! **consumed (or dropped), never written** to the `.lbit`. The `.lbit`
//! output always uses canonical `…{prefix}.{field}.{p}` names.
//!
//! Conversion memory: LittleBit factors are tiny by construction; every
//! tensor is produced lazily at write time (mmap source → pack/quantize →
//! write → drop), so peak RSS stays at one tensor.

use crate::json::Json;
use crate::meta::{LayerDims, LittleBitMeta, ModelMeta};
use crate::safetensors::{Safetensors, SfDType};
use crate::writer::{write_lbit, TensorPayload, TensorWrite, WriteInfo};
use crate::{q8, LbitError};
use littlebit_core::bitmatrix::BitMatrix;
use littlebit_core::bitpacking::{bits_to_bytes, extract_bit, pad_to_64};
use littlebit_core::fp::f32_to_f16_bits;
use littlebit_core::DType;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;

/// Converter options.
#[derive(Clone, Copy, Debug, Default)]
pub struct ConvertOptions {
    /// Quantize `embed_tokens` to Q8_0.
    pub embed_q8: bool,
    /// Quantize `lm_head` to Q8_0; `None` follows [`Self::embed_q8`].
    pub head_q8: Option<bool>,
    /// Embed the checkpoint directory's `tokenizer.json` (and the EOS from
    /// its sibling `tokenizer_config.json`) into the `.lbit` metadata
    /// section — single-file distribution.
    pub embed_tokenizer: bool,
}

impl ConvertOptions {
    pub fn head_q8_effective(&self) -> bool {
        self.head_q8.unwrap_or(self.embed_q8)
    }
}

/// What happened during conversion.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertStats {
    pub arch: String,
    pub num_layers: usize,
    pub num_paths: usize,
    pub num_tensors: usize,
    pub out_bytes: u64,
    pub embed_dtype: DType,
    pub head_dtype: DType,
    pub vocab_size: usize,
    /// A tokenizer blob was embedded into the metadata section.
    pub tokenizer_embedded: bool,
    /// Size of the embedded tokenizer blob in bytes (0 when absent).
    pub tokenizer_bytes: usize,
}

/// Convert a HuggingFace checkpoint directory into an `.lbit` file.
pub fn convert_checkpoint(
    hf_dir: &Path,
    out_path: &Path,
    opts: &ConvertOptions,
) -> Result<ConvertStats, LbitError> {
    let config = read_json_file(&hf_dir.join("config.json"))?;
    let lb_config = read_json_file_opt(&hf_dir.join("littlebit_config.json"))?;

    let st = Safetensors::open_dir(hf_dir)?;

    // ---- discover LittleBit layer tensors --------------------------------
    let found = discover_littlebit(&st)?;

    // Per-prefix validation + dims.
    let mut layer_specs: Vec<LayerSpec> = Vec::new();
    for (prefix, fields) in &found {
        layer_specs.push(build_layer_spec(&st, prefix, fields)?);
    }
    // Consistent path count across all projections.
    let num_paths = layer_specs.iter().map(|l| l.num_paths).max().unwrap_or(0);
    if num_paths == 0 {
        return Err(LbitError::Malformed(
            "no LittleBit layer tensors found in checkpoint".into(),
        ));
    }
    for l in &layer_specs {
        if l.num_paths != num_paths {
            return Err(LbitError::Malformed(format!(
                "prefix '{}' has {} paths but others have {num_paths}",
                l.prefix, l.num_paths
            )));
        }
    }

    // ---- passthrough tensors ---------------------------------------------
    let consumed: BTreeSet<String> = found
        .values()
        .flat_map(|fs| fs.iter().map(|f| f.name.clone()))
        .collect();
    let mut passthrough: Vec<String> = st
        .names()
        .filter(|n| {
            !consumed.contains(*n) && !n.starts_with("__") && !is_aux_meta_tensor(n)
        })
        .cloned()
        .collect();

    // ---- metadata --------------------------------------------------------
    let mut meta = extract_model_meta(&config, &lb_config, num_paths, &layer_specs)?;
    let embed_name = passthrough
        .iter()
        .find(|n| n.ends_with("embed_tokens.weight"))
        .cloned();
    let head_name = passthrough
        .iter()
        .find(|n| n.ends_with("lm_head.weight"))
        .cloned();

    meta.embed_dtype = if opts.embed_q8 { DType::Q8_0 } else { DType::F16 };
    meta.head_dtype = if opts.head_q8_effective() { DType::Q8_0 } else { DType::F16 };
    // The actual embedding row count is the truth for vocab (HF configs may
    // differ by padding rows).
    if let Some(en) = &embed_name {
        if let Some(t) = st.info(en) {
            if !t.shape.is_empty() {
                meta.vocab_size = t.shape[0] as usize;
            }
        }
    }
    if head_name.is_none() && !meta.tie_word_embeddings {
        return Err(LbitError::Malformed(
            "lm_head.weight missing and tie_word_embeddings is false".into(),
        ));
    }

    // ---- optional embedded tokenizer ------------------------------------
    let (mut tokenizer_embedded, mut tokenizer_bytes) = (false, 0usize);
    if opts.embed_tokenizer {
        let tok_path = hf_dir.join("tokenizer.json");
        if tok_path.is_file() {
            // Read the blob verbatim; reject it unless it parses as JSON so
            // a corrupt tokenizer never reaches the file.
            let text = std::fs::read_to_string(&tok_path).map_err(|e| {
                LbitError::Malformed(format!("read {}: {e}", tok_path.display()))
            })?;
            Json::parse(&text)
                .map_err(|e| LbitError::Malformed(format!("tokenizer.json: {e}")))?;
            // EOS from the sibling tokenizer_config.json (string or
            // {"content": …} object form), resolved to an id at load time.
            meta.tokenizer_eos_token = read_json_file_opt(&hf_dir.join("tokenizer_config.json"))?
                .as_ref()
                .and_then(eos_token_content);
            tokenizer_bytes = text.len();
            meta.tokenizer_json = Some(text);
            tokenizer_embedded = true;
        }
    }

    meta.validate().map_err(LbitError::Malformed)?;

    // ---- tensor list (deterministic order) --------------------------------
    // Layer tensors first: layers sorted by (index, name), then path, then
    // field; then passthrough tensors sorted by name.
    layer_specs.sort_by(|a, b| {
        let ka = layer_sort_key(&a.prefix);
        let kb = layer_sort_key(&b.prefix);
        (ka, &a.prefix).cmp(&(kb, &b.prefix))
    });
    passthrough.sort();

    let mut tensors: Vec<TensorWrite<'_>> = Vec::new();
    for ls in &layer_specs {
        for p in 0..ls.num_paths {
            tensors.push(h_tensor(&st, ls, p)?);
            tensors.push(u_tensor(&st, ls, p)?);
            tensors.push(l_tensor(&st, ls, p)?);
            tensors.push(v_tensor(&st, ls, p)?);
            tensors.push(g_tensor(&st, ls, p)?);
        }
        meta.littlebit.layers.insert(
            ls.prefix.clone(),
            LayerDims {
                d_in: ls.d_in,
                d_out: ls.d_out,
                ranks: ls.ranks,
                n_paths: ls.num_paths,
            },
        );
    }

    for name in &passthrough {
        let tensor_write = passthrough_tensor(&st, name, &embed_name, &head_name, &meta)?;
        tensors.push(tensor_write);
    }

    let info: WriteInfo = write_lbit(out_path, &mut meta, tensors)?;
    let stats = ConvertStats {
        arch: meta.arch.clone(),
        num_layers: layer_specs.len(),
        num_paths,
        num_tensors: info.tensor_count as usize,
        out_bytes: info.file_len,
        embed_dtype: meta.embed_dtype,
        head_dtype: meta.head_dtype,
        vocab_size: meta.vocab_size,
        tokenizer_embedded,
        tokenizer_bytes,
    };
    Ok(stats)
}

// ---- discovery ------------------------------------------------------------

const FIELDS_LONGEST_FIRST: &[&str] = &["U_b", "V_b", "l_u", "l_v", "h", "l", "g"];
const MAX_PATHS: usize = 8;

/// One recognized LittleBit field tensor in the source checkpoint.
#[derive(Clone, Debug)]
struct FieldRef {
    /// Original checkpoint tensor name.
    name: String,
    /// Canonical field id.
    field: &'static str,
    path: usize,
}

fn sel_numeric(tok: &str) -> Option<usize> {
    if tok.len() <= 1 && tok.bytes().all(|b| b.is_ascii_digit()) && !tok.is_empty() {
        tok.parse::<usize>().ok().filter(|&p| p < MAX_PATHS)
    } else {
        None
    }
}

fn sel_alpha(tok: &str) -> Option<usize> {
    match tok {
        "pri" | "primary" => Some(0),
        // `_R` suffix (as in `h_R` / `g_R` / `U_R` / `V_R`): the
        // SamsungLabs/LittleBit residual path.
        "res" | "residual" | "R" => Some(1),
        _ => None,
    }
}

fn sel_any(tok: &str) -> Option<usize> {
    sel_numeric(tok).or_else(|| sel_alpha(tok))
}

/// `SamsungLabs/LittleBit` alias names. Path 0 binary factors: `U_packed` /
/// `V_packed` (or the legacy bare `U` / `V`); path 1 (residual): `U_R_packed` /
/// `V_R_packed` (or legacy `U_R` / `V_R`). Split scales: `u1` (U-side row
/// scale, BF16 `[1, d_out]`), `u2` (U-side central, `[1, r]`), `v1` (V-side
/// central, `[1, r]`), `v2` (V-side col scale, `[1, d_in]`) — plus the `_R`
/// twins for path 1. These tokens are consumed exactly (no separate selector
/// token follows them: the `_R` suffix IS the path selector).
fn alias_field(tok: &str) -> Option<(&'static str, usize)> {
    match tok {
        "U" | "U_packed" => Some(("U_b", 0)),
        "V" | "V_packed" => Some(("V_b", 0)),
        "U_R" | "U_R_packed" => Some(("U_b", 1)),
        "V_R" | "V_R_packed" => Some(("V_b", 1)),
        "u1" => Some(("h", 0)),
        "u2" => Some(("l_u", 0)),
        "v1" => Some(("l_v", 0)),
        "v2" => Some(("g", 0)),
        "u1_R" => Some(("h", 1)),
        "u2_R" => Some(("l_u", 1)),
        "v1_R" => Some(("l_v", 1)),
        "v2_R" => Some(("g", 1)),
        _ => None,
    }
}

/// Classify one tensor name as a LittleBit field, if it is one.
fn parse_littlebit_name(name: &str) -> Option<(String, &'static str, usize)> {
    let tokens: Vec<&str> = name.split('.').collect();
    for i in 0..tokens.len() {
        let tok = tokens[i];
        // (0) SamsungLabs/LittleBit aliases (U/V/U_R/V_R) resolve on their
        // own: the `_R` suffix IS the path selector.
        if let Some((field, p)) = alias_field(tok) {
            return Some((tokens[..i].join("."), field, p));
        }
        // (a) exact field token
        if let Some(field) = FIELDS_LONGEST_FIRST.iter().copied().find(|f| *f == tok) {
            let after = tokens.get(i + 1).and_then(|t| sel_any(t));
            let before = if i > 0 { sel_alpha(tokens[i - 1]) } else { None };
            if after.is_some() && before.is_some() {
                return None; // ambiguous
            }
            if let Some(p) = after {
                return Some((tokens[..i].join("."), field, p));
            }
            if let Some(p) = before {
                // Selector BEFORE the field consumes that token from the prefix.
                return Some((tokens[..i - 1].join("."), field, p));
            }
            // bare field with no selector → single-path checkpoint
            return Some((tokens[..i].join("."), field, 0));
        }
        // (b) compound `field_{selector}` (e.g. `h_0`, `U_b_1`, `l_u_pri`)
        for &field in FIELDS_LONGEST_FIRST {
            if tok.len() > field.len() + 1
                && tok.starts_with(field)
                && tok.as_bytes()[field.len()] == b'_'
            {
                if let Some(p) = sel_any(&tok[field.len() + 1..]) {
                    return Some((tokens[..i].join("."), field, p));
                }
            }
        }
    }
    None
}

/// Group LittleBit field tensors by projection prefix.
fn discover_littlebit(
    st: &Safetensors,
) -> Result<BTreeMap<String, Vec<FieldRef>>, LbitError> {
    let mut out: BTreeMap<String, Vec<FieldRef>> = BTreeMap::new();
    for name in st.names() {
        if name.starts_with("__") {
            continue;
        }
        if let Some((prefix, field, path)) = parse_littlebit_name(name) {
            out.entry(prefix).or_default().push(FieldRef {
                name: name.clone(),
                field,
                path,
            });
        }
    }
    Ok(out)
}

/// Auxiliary checkpoint-only metadata tensors, consumed for conversion
/// bookkeeping (or pure junk) and **never written to the `.lbit`**: the
/// companion `*_shape` tensors of packed binary factors, plus the
/// `SamsungLabs/LittleBit` training metadata buffers
/// (`_eff_bit_actual` / `_eff_bit_target` / `_split_dim_final`).
fn is_aux_meta_tensor(name: &str) -> bool {
    const AUX_TOKENS: &[&str] = &[
        "U_shape",
        "V_shape",
        "U_R_shape",
        "V_R_shape",
        "_eff_bit_actual",
        "_eff_bit_target",
        "_split_dim_final",
    ];
    match name.split('.').next_back() {
        Some(last) => AUX_TOKENS.contains(&last),
        None => false,
    }
}

/// Companion `*_shape` tensor name for a packed binary-factor source name:
/// `…{alias}` → `…{stem}_shape`, where `stem` strips the `_packed` suffix
/// (`U_packed` → `U_shape`, `U_R_packed` → `U_R_shape`, legacy `U` →
/// `U_shape`). `None` when the final token is not a packed-factor alias.
fn companion_shape_name(src: &str) -> Option<String> {
    const FACTOR_ALIASES: &[&str] = &[
        "U_packed", "V_packed", "U_R_packed", "V_R_packed", "U", "V", "U_R", "V_R",
    ];
    let alias = src.split('.').next_back()?;
    if !FACTOR_ALIASES.contains(&alias) {
        return None;
    }
    let stem = alias.strip_suffix("_packed").unwrap_or(alias);
    let head = src.strip_suffix(alias).unwrap_or("");
    Some(format!("{head}{stem}_shape"))
}

/// Read a binary factor (`U_b` / `V_b` source) as `(logical_shape, signs)`.
///
/// `I32`/`U32`-packed sources (real `SamsungLabs/LittleBit` checkpoints)
/// consult the companion `*_shape` tensor when present: its exact unpadded
/// `[rows, cols]` drives [`Safetensors::read_packed_signs_2d`], which trims
/// the per-row tail padding bits — without it, fall back to the ×32
/// heuristic of [`Safetensors::read_signs`] (which cannot trim). Unpacked
/// sources (BOOL / integer / float signs) go through `read_signs` directly.
fn factor_signs(st: &Safetensors, src: &str) -> Result<(Vec<u64>, Vec<i8>), LbitError> {
    let dtype = st
        .info(src)
        .map(|t| t.dtype)
        .ok_or_else(|| LbitError::Malformed(format!("no safetensor '{src}'")))?;
    if matches!(dtype, SfDType::I32 | SfDType::U32) {
        if let Some(comp) = companion_shape_name(src) {
            if st.info(&comp).is_some() {
                let dims = st.read_i64_vec(&comp)?;
                if dims.len() != 2 || dims[0] <= 0 || dims[1] <= 0 {
                    return Err(LbitError::Malformed(format!(
                        "'{src}': companion '{comp}' must hold [rows, cols], got {dims:?}"
                    )));
                }
                let (rows, cols) = (dims[0] as u64, dims[1] as u64);
                let signs = st.read_packed_signs_2d(src, rows, cols)?;
                return Ok((vec![rows, cols], signs));
            }
        }
    }
    st.read_signs(src)
}

// ---- per-layer resolution --------------------------------------------------

/// Resolved shape/layout of one quantized projection.
struct LayerSpec {
    prefix: String,
    num_paths: usize,
    d_in: usize,
    d_out: usize,
    /// Logical rank per path (indexed [p]).
    ranks: [usize; 8],
    /// Original checkpoint names per (field, p).
    names: BTreeMap<(String, usize), String>,
}

fn build_layer_spec(
    st: &Safetensors,
    prefix: &str,
    fields: &[FieldRef],
) -> Result<LayerSpec, LbitError> {
    let mut names: BTreeMap<(String, usize), String> = BTreeMap::new();
    let mut paths: BTreeSet<usize> = BTreeSet::new();
    for f in fields {
        if names
            .insert((f.field.to_string(), f.path), f.name.clone())
            .is_some()
        {
            return Err(LbitError::Malformed(format!(
                "{prefix}: duplicate field '{}' path {}",
                f.field, f.path
            )));
        }
        paths.insert(f.path);
    }
    let num_paths = paths.iter().copied().max().unwrap_or(0) + 1;

    // Resolve dims from path 0's U_b / V_b.
    let u0 = names
        .get(&("U_b".into(), 0))
        .ok_or_else(|| missing_field(prefix, "U_b", 0))?;
    let (u_shape, _) = factor_signs(st, u0)?;
    if u_shape.len() != 2 || u_shape[0] == 0 || u_shape[1] == 0 {
        return Err(LbitError::Malformed(format!(
            "{prefix}: U_b shape {u_shape:?} must be 2-D and non-degenerate"
        )));
    }
    let d_out = u_shape[0] as usize;
    let r0 = u_shape[1] as usize;

    let v0 = names
        .get(&("V_b".into(), 0))
        .ok_or_else(|| missing_field(prefix, "V_b", 0))?;
    let (v_shape, _) = factor_signs(st, v0)?;
    let d_in = v_dim(v_shape.clone(), r0)
        .map_err(|e| LbitError::Malformed(format!("{prefix}: {e}")))?;

    // Per-path: rank from each path's U_b; check d_out/d_in consistency and
    // the field set.
    let mut ranks = [0usize; 8];
    for p in 0..num_paths {
        let un = names
            .get(&("U_b".into(), p))
            .ok_or_else(|| missing_field(prefix, "U_b", p))?;
        let (ush, _) = factor_signs(st, un)?;
        if ush.len() != 2 || ush[0] as usize != d_out {
            return Err(LbitError::Malformed(format!(
                "{prefix}: U_b path {p} shape {ush:?} inconsistent with d_out {d_out}"
            )));
        }
        let r = ush[1] as usize;
        if r == 0 {
            return Err(LbitError::Malformed(format!("{prefix}: path {p} rank 0")));
        }
        ranks[p] = r;

        let vn = names
            .get(&("V_b".into(), p))
            .ok_or_else(|| missing_field(prefix, "V_b", p))?;
        let (vsh, _) = factor_signs(st, vn)?;
        let v_d_in = v_dim(vsh, r)
            .map_err(|e| LbitError::Malformed(format!("{prefix}: path {p}: {e}")))?;
        if v_d_in != d_in {
            return Err(LbitError::Malformed(format!(
                "{prefix}: path {p} V_b implies d_in {v_d_in}, path 0 said {d_in}"
            )));
        }

        for f in ["h", "g"] {
            names
                .get(&(f.into(), p))
                .ok_or_else(|| missing_field(prefix, f, p))?;
        }
        // central scale: either (l_u, l_v) or merged l
        let has_l = names.contains_key(&("l".into(), p));
        let has_lu = names.contains_key(&("l_u".into(), p));
        let has_lv = names.contains_key(&("l_v".into(), p));
        if has_l as usize + (has_lu && has_lv) as usize != 1 {
            return Err(LbitError::Malformed(format!(
                "{prefix}: path {p}: need exactly one of 'l' or ('l_u' AND 'l_v')"
            )));
        }
    }
    Ok(LayerSpec {
        prefix: prefix.to_string(),
        num_paths,
        d_in,
        d_out,
        ranks,
        names,
    })
}

fn missing_field(prefix: &str, field: &str, path: usize) -> LbitError {
    LbitError::Malformed(format!(
        "{prefix}: missing field '{field}' for path {path}"
    ))
}

/// Input dimension implied by a V_b shape given the known rank `r`.
fn v_dim(shape: Vec<u64>, r: usize) -> Result<usize, String> {
    if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
        return Err(format!("V_b shape {shape:?} must be 2-D and non-degenerate"));
    }
    let (a, b) = (shape[0] as usize, shape[1] as usize);
    let cols_is_r = b == r;
    let rows_is_r = a == r;
    if cols_is_r && !rows_is_r {
        Ok(a) // stored as (d_in, r): needs transpose
    } else if rows_is_r && !cols_is_r {
        Ok(b) // stored as (r, d_in): direct
    } else if rows_is_r && cols_is_r {
        Ok(a) // ambiguous square: assume paper layout (d_in, r)
    } else {
        Err(format!(
            "V_b shape {shape:?} has no dimension matching rank {r}"
        ))
    }
}

// ---- tensor producers ------------------------------------------------------

fn h_tensor<'a>(st: &'a Safetensors, ls: &LayerSpec, p: usize) -> Result<TensorWrite<'a>, LbitError> {
    let src = ls.names[&("h".into(), p)].clone();
    let vals = st.read_f32_vec(&src)?;
    if vals.len() != ls.d_out {
        return Err(LbitError::Malformed(format!(
            "{}: h.len {} != d_out {}",
            ls.prefix,
            vals.len(),
            ls.d_out
        )));
    }
    let bytes = f16_bytes_of(&vals);
    Ok(TensorWrite::bytes(
        &format!("{}.h.{p}", ls.prefix),
        DType::F16,
        ls.d_out as u64,
        0,
        bytes,
    ))
}

fn g_tensor<'a>(st: &'a Safetensors, ls: &LayerSpec, p: usize) -> Result<TensorWrite<'a>, LbitError> {
    let src = ls.names[&("g".into(), p)].clone();
    let vals = st.read_f32_vec(&src)?;
    if vals.len() != ls.d_in {
        return Err(LbitError::Malformed(format!(
            "{}: g.len {} != d_in {}",
            ls.prefix,
            vals.len(),
            ls.d_in
        )));
    }
    // Zero-pad to d_in_padded (exact-zero invariant).
    let d_in_padded = pad_to_64(ls.d_in);
    let mut padded = vals;
    padded.resize(d_in_padded, 0.0);
    let bytes = f16_bytes_of(&padded);
    Ok(TensorWrite::bytes(
        &format!("{}.g.{p}", ls.prefix),
        DType::F16,
        d_in_padded as u64,
        0,
        bytes,
    ))
}

fn l_tensor<'a>(st: &'a Safetensors, ls: &LayerSpec, p: usize) -> Result<TensorWrite<'a>, LbitError> {
    let r = ls.ranks[p];
    let r_padded = pad_to_64(r);
    let merged: Vec<f32> = if let Some(src) = ls.names.get(&("l".into(), p)) {
        st.read_f32_vec(src)?
    } else {
        let su = ls.names[&("l_u".into(), p)].clone();
        let sv = ls.names[&("l_v".into(), p)].clone();
        let lu = st.read_f32_vec(&su)?;
        let lv = st.read_f32_vec(&sv)?;
        if lu.len() != r || lv.len() != r {
            return Err(LbitError::Malformed(format!(
                "{}: l_u/l_v lengths {} / {} != rank {r}",
                ls.prefix,
                lu.len(),
                lv.len()
            )));
        }
        lu.iter().zip(lv.iter()).map(|(&a, &b)| a * b).collect()
    };
    if merged.len() != r {
        return Err(LbitError::Malformed(format!(
            "{}: l.len {} != rank {r}",
            ls.prefix,
            merged.len()
        )));
    }
    let mut padded = merged;
    padded.resize(r_padded, 0.0);
    // F32 — NOT F16: real checkpoints carry merged scales down to ~1e-11
    // that underflow F16 subnormals to exact 0.0 (see the module docs).
    let bytes = f32_bytes_of(&padded);
    Ok(TensorWrite::bytes(
        &format!("{}.l.{p}", ls.prefix),
        DType::F32,
        r_padded as u64,
        0,
        bytes,
    ))
}

fn u_tensor<'a>(st: &'a Safetensors, ls: &LayerSpec, p: usize) -> Result<TensorWrite<'a>, LbitError> {
    let src = ls.names[&("U_b".into(), p)].clone();
    let (shape, signs) = factor_signs(st, &src)?;
    let (d_out, r) = (ls.d_out, ls.ranks[p]);
    if shape != vec![d_out as u64, r as u64] {
        return Err(LbitError::Malformed(format!(
            "{}: U_b shape {shape:?} != ({d_out}, {r})",
            ls.prefix
        )));
    }
    let r_padded = pad_to_64(r);
    let bm = pack_and_verify(&signs, d_out, d_out, r, r_padded, &format!("{}.U_b.{p}", ls.prefix))?;
    Ok(TensorWrite::bytes(
        &format!("{}.U_b.{p}", ls.prefix),
        DType::Bit1,
        d_out as u64,
        r_padded as u64,
        bm.as_bytes().to_vec(),
    ))
}

fn v_tensor<'a>(st: &'a Safetensors, ls: &LayerSpec, p: usize) -> Result<TensorWrite<'a>, LbitError> {
    let src = ls.names[&("V_b".into(), p)].clone();
    let (shape, signs) = factor_signs(st, &src)?;
    let (r, d_in) = (ls.ranks[p], ls.d_in);
    let d_in_padded = pad_to_64(d_in);
    let r_padded = pad_to_64(r);
    // Shape-driven transposition to (r, d_in) rows.
    let v_t: Vec<i8> = if shape == vec![d_in as u64, r as u64] {
        // stored (d_in, r) → transpose
        let mut v = vec![0i8; r * d_in];
        for j in 0..d_in {
            for k in 0..r {
                v[k * d_in + j] = signs[j * r + k];
            }
        }
        v
    } else if shape == vec![r as u64, d_in as u64] {
        signs
    } else {
        return Err(LbitError::Malformed(format!(
            "{}: V_b shape {shape:?} inconsistent with (d_in={d_in}, r={r})",
            ls.prefix
        )));
    };
    let bm = pack_and_verify(&v_t, r, r_padded, d_in, d_in_padded, &format!("{}.V_b.{p}", ls.prefix))?;
    Ok(TensorWrite::bytes(
        &format!("{}.V_b.{p}", ls.prefix),
        DType::Bit1,
        r_padded as u64,
        d_in_padded as u64,
        bm.as_bytes().to_vec(),
    ))
}

/// Pack `signs` (rows_logical × cols_logical, row-major) into an allocated
/// `rows_alloc × cols_alloc` [`BitMatrix`] and verify the LSB-first packing
/// convention: every sign must survive `pack → unpack` with 100% agreement
/// and all padding bits must be zero. This is the converter-side regression
/// guard against the SamsungLabs/LittleBit issue #21 class of bugs.
fn pack_and_verify(
    signs: &[i8],
    rows_logical: usize,
    rows_alloc: usize,
    cols_logical: usize,
    cols_alloc: usize,
    label: &str,
) -> Result<BitMatrix, LbitError> {
    let bm = BitMatrix::from_signs_padded(signs, rows_logical, rows_alloc, cols_logical, cols_alloc);
    let stride_bytes = bits_to_bytes(cols_alloc);
    if bm.stride() != stride_bytes || bm.byte_len() != stride_bytes * rows_alloc {
        return Err(LbitError::Malformed(format!(
            "{label}: unexpected stride {} (want {stride_bytes})",
            bm.stride()
        )));
    }
    let view = bm.view();
    let mut mismatches = 0usize;
    for row in 0..rows_logical {
        let src = &signs[row * cols_logical..(row + 1) * cols_logical];
        for k in 0..cols_logical {
            let bit = extract_bit(view.row_bytes(row)[k >> 3], (k & 7) as u32);
            let want = if src[k] > 0 { 1u8 } else { 0u8 };
            if bit != want {
                mismatches += 1;
            }
        }
    }
    // Padding bits zero.
    let mut pad_bad = 0usize;
    for row in 0..rows_alloc {
        let row_b = view.row_bytes(row);
        for k in cols_logical..cols_alloc {
            if extract_bit(row_b[k >> 3], (k & 7) as u32) != 0 {
                pad_bad += 1;
            }
        }
        // Full pad rows must be all zero bytes.
        if row >= rows_logical {
            for b in view.row_bytes(row) {
                if *b != 0 {
                    pad_bad += 1;
                }
            }
        }
    }
    if mismatches != 0 {
        return Err(LbitError::Malformed(format!(
            "{label}: LSB-first roundtrip failed for {mismatches} signs (issue #21 class bug)"
        )));
    }
    if pad_bad != 0 {
        return Err(LbitError::Malformed(format!(
            "{label}: {pad_bad} non-zero padding bits"
        )));
    }
    Ok(bm)
}

fn f16_bytes_of(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        out.extend_from_slice(&f32_to_f16_bits(*v).to_le_bytes());
    }
    out
}

fn f32_bytes_of(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

// ---- passthrough tensors ---------------------------------------------------

fn passthrough_tensor<'a>(
    st: &'a Safetensors,
    name: &str,
    embed_name: &Option<String>,
    head_name: &Option<String>,
    meta: &ModelMeta,
) -> Result<TensorWrite<'a>, LbitError> {
    let t = st
        .info(name)
        .ok_or_else(|| LbitError::Malformed(format!("tensor '{name}' vanished")))?;
    let shape = t.shape.clone();
    if shape.len() > 2 {
        return Err(LbitError::Malformed(format!(
            "passthrough tensor '{name}': rank {} > 2 not supported",
            shape.len()
        )));
    }
    let is_embed = embed_name.as_deref() == Some(name);
    let is_head = head_name.as_deref() == Some(name);

    if (is_embed || is_head) && shape.len() == 2 {
        let dtype = if is_embed { meta.embed_dtype } else { meta.head_dtype };
        let rows = shape[0] as usize;
        let cols = shape[1] as usize;
        let src_dtype = t.dtype;
        let name_owned = name.to_string();
        if dtype == DType::Q8_0 {
            let payload = move |w: &mut dyn Write| {
                quantize_tensor_stream(st, &name_owned, rows, cols, w)
            };
            return Ok(TensorWrite {
                name: name.to_string(),
                dtype,
                dim0: rows as u64,
                dim1: cols as u64,
                payload: TensorPayload::Stream(Box::new(payload)),
            });
        }
        // F16 conversion (byte-for-byte copy for F16 sources).
        let payload = move |w: &mut dyn Write| {
            write_f16_matrix_stream(st, &name_owned, src_dtype, rows, cols, w)
        };
        return Ok(TensorWrite {
            name: name.to_string(),
            dtype: DType::F16,
            dim0: rows as u64,
            dim1: cols as u64,
            payload: TensorPayload::Stream(Box::new(payload)),
        });
    }

    // Generic 1-D / 2-D float tensor → F16.
    let dim0 = if shape.len() == 1 {
        shape[0]
    } else {
        shape[0] * shape[1]
    };
    let dim1 = if shape.len() == 2 { shape[1] } else { 0 };
    let n = t.n_elems() as usize;
    let name_owned = name.to_string();
    let payload = move |w: &mut dyn Write| {
        let vals = st
            .read_f32_vec(&name_owned)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
        if vals.len() != n {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("{name_owned}: expected {n} elements, got {}", vals.len()),
            ));
        }
        w.write_all(&f16_bytes_of(&vals))
    };
    Ok(TensorWrite {
        name: name.to_string(),
        dtype: DType::F16,
        dim0,
        dim1,
        payload: TensorPayload::Stream(Box::new(payload)),
    })
}

fn write_f16_matrix_stream(
    st: &Safetensors,
    name: &str,
    src: SfDType,
    rows: usize,
    cols: usize,
    w: &mut dyn Write,
) -> std::io::Result<()> {
    if src == SfDType::F16 {
        // Byte-for-byte copy.
        let bytes = st
            .read_bytes(name)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
        return w.write_all(bytes);
    }
    let vals = st
        .read_f32_vec(name)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
    if vals.len() != rows * cols {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{name}: expected {}×{cols} elements", rows),
        ));
    }
    w.write_all(&f16_bytes_of(&vals))
}

fn quantize_tensor_stream(
    st: &Safetensors,
    name: &str,
    rows: usize,
    cols: usize,
    w: &mut dyn Write,
) -> std::io::Result<()> {
    let vals = st
        .read_f32_vec(name)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
    if vals.len() != rows * cols {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{name}: expected {}×{cols} elements", rows),
        ));
    }
    let mut buf: Vec<u8> = Vec::with_capacity(q8::blocks_for(cols) * littlebit_core::Q8_0_BLOCK_BYTES);
    for i in 0..rows {
        buf.clear();
        q8::quantize_into(&vals[i * cols..(i + 1) * cols], &mut buf);
        w.write_all(&buf)?;
    }
    Ok(())
}

// ---- metadata extraction -----------------------------------------------------

fn read_json_file(path: &Path) -> Result<Json, LbitError> {
    let s = std::fs::read_to_string(path).map_err(|_| {
        LbitError::Malformed(format!("cannot read {}", path.display()))
    })?;
    Json::parse(&s).map_err(LbitError::Json)
}

fn read_json_file_opt(path: &Path) -> Result<Option<Json>, LbitError> {
    match std::fs::read_to_string(path) {
        Ok(s) => Json::parse(&s).map(Some).map_err(LbitError::Json),
        Err(_) => Ok(None),
    }
}

/// `eos_token` content from a `tokenizer_config.json`: either a bare string
/// (`"<|eot_id|>"`) or an object (`{"content": "<|eot_id|>"}`).
fn eos_token_content(cfg: &Json) -> Option<String> {
    let t = cfg.get("eos_token")?;
    match t {
        Json::Str(s) => Some(s.clone()),
        Json::Obj(_) => t.get("content").and_then(|c| c.as_str()).map(|s| s.to_string()),
        _ => None,
    }
}

fn extract_model_meta(
    config: &Json,
    lb_config: &Option<Json>,
    num_paths: usize,
    layers: &[LayerSpec],
) -> Result<ModelMeta, LbitError> {
    let (arch, qk_norm) = detect_arch(config);
    let mut m = ModelMeta::default();
    m.arch = arch;
    m.qk_norm = qk_norm;
    m.hidden_size = cfg_usize(config, "hidden_size")?;
    m.num_hidden_layers = cfg_usize(config, "num_hidden_layers")?;
    m.intermediate_size = cfg_usize(config, "intermediate_size")?;
    m.num_attention_heads = cfg_usize(config, "num_attention_heads")?;
    m.vocab_size = cfg_usize(config, "vocab_size")?;
    m.num_key_value_heads = config
        .get("num_key_value_heads")
        .and_then(|v| v.as_usize())
        .unwrap_or(m.num_attention_heads);
    m.max_position_embeddings = config
        .get("max_position_embeddings")
        .and_then(|v| v.as_usize())
        .unwrap_or(m.max_position_embeddings);
    m.rope_theta = config
        .get("rope_theta")
        .and_then(|v| v.as_f64())
        .unwrap_or(if m.arch == "llama2" { 10_000.0 } else { 500_000.0 });
    m.rms_norm_eps = config
        .get("rms_norm_eps")
        .and_then(|v| v.as_f64())
        .unwrap_or(1e-5);
    m.tie_word_embeddings = config
        .get("tie_word_embeddings")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    // LittleBit structure.
    let mut lb = LittleBitMeta {
        num_paths,
        path_names: default_path_names(num_paths),
        layers: BTreeMap::new(),
    };
    if let Some(lc) = lb_config {
        if let Some(np) = lc.get("num_paths").and_then(|v| v.as_usize()) {
            if np != num_paths {
                return Err(LbitError::Malformed(format!(
                    "littlebit_config num_paths {np} != discovered {num_paths}"
                )));
            }
        }
        if let Some(names) = lc.get("path_names").and_then(|v| v.as_arr()) {
            lb.path_names = names
                .iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect();
        }
    }
    // Layer dims (ranks/dims) — filled by the caller too via meta mutation;
    // fill here for completeness.
    for ls in layers {
        lb.layers.insert(
            ls.prefix.clone(),
            LayerDims {
                d_in: ls.d_in,
                d_out: ls.d_out,
                ranks: ls.ranks,
                n_paths: ls.num_paths,
            },
        );
    }
    m.littlebit = lb;
    Ok(m)
}

fn cfg_usize(config: &Json, key: &str) -> Result<usize, LbitError> {
    config
        .get(key)
        .and_then(|v| v.as_usize())
        .ok_or_else(|| {
            LbitError::Malformed(format!("config.json: missing or invalid '{key}'"))
        })
}

fn default_path_names(p: usize) -> Vec<String> {
    match p {
        1 => vec!["pri".into()],
        2 => vec!["pri".into(), "res".into()],
        _ => (0..p).map(|i| format!("p{i}")).collect(),
    }
}

/// Architecture detection: `model_type` first, `architectures` second; a
/// large `rope_theta` distinguishes Llama-3 from Llama-2; Qwen3 implies
/// q/k RMSNorm.
fn detect_arch(config: &Json) -> (String, bool) {
    let mt = config
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let rope = config.get("rope_theta").and_then(|v| v.as_f64());
    if mt.contains("qwen3") {
        return ("qwen3".into(), true);
    }
    if mt.contains("qwen") {
        return ("qwen3".into(), false);
    }
    let archs: Vec<String> = config
        .get("architectures")
        .and_then(|v| v.as_arr())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let archs_join = archs.join(",");
    if archs_join.contains("Qwen3") {
        return ("qwen3".into(), true);
    }
    if mt.contains("llama") || archs_join.contains("Llama") || archs_join.is_empty() {
        let is3 = rope.map(|t| t >= 4.0e5).unwrap_or(false) || archs_join.contains("Llama3");
        let name = if is3 { "llama3" } else { "llama2" };
        return (name.into(), false);
    }
    ("llama3".into(), false)
}

fn layer_sort_key(prefix: &str) -> usize {
    // "model.layers.5.self_attn.q_proj" → 5; anything else → usize::MAX.
    let toks: Vec<&str> = prefix.split('.').collect();
    for i in 0..toks.len() {
        if toks[i] == "layers" {
            if let Some(n) = toks.get(i + 1).and_then(|t| t.parse::<usize>().ok()) {
                return n;
            }
        }
    }
    usize::MAX
}

#[cfg(test)]
mod tests {
    use super::*;
    use littlebit_core::fp::f16_bits_to_f32;

    #[test]
    fn name_resolution_variants() {
        // canonical dotted
        let (p, f, pi) = parse_littlebit_name("model.layers.0.self_attn.q_proj.h.1").unwrap();
        assert_eq!(p, "model.layers.0.self_attn.q_proj");
        assert_eq!(f, "h");
        assert_eq!(pi, 1);
        // underscore suffix
        let (p, f, pi) = parse_littlebit_name("model.layers.0.self_attn.q_proj.U_b_0").unwrap();
        assert_eq!(p, "model.layers.0.self_attn.q_proj");
        assert_eq!(f, "U_b");
        assert_eq!(pi, 0);
        // selector before field
        let (p, f, pi) = parse_littlebit_name("model.layers.0.self_attn.q_proj.res.V_b").unwrap();
        assert_eq!(p, "model.layers.0.self_attn.q_proj");
        assert_eq!(f, "V_b");
        assert_eq!(pi, 1);
        // bare field, single path
        let (p, f, pi) = parse_littlebit_name("foo.g").unwrap();
        assert_eq!((p.as_str(), f, pi), ("foo", "g", 0));
        // l_u compound
        let (_, f, _) = parse_littlebit_name("foo.l_u_1").unwrap();
        assert_eq!(f, "l_u");

        // Non-fields.
        assert!(parse_littlebit_name("model.layers.0.input_layernorm.weight").is_none());
        assert!(parse_littlebit_name("model.embed_tokens.weight").is_none());
        assert!(parse_littlebit_name("model.norm.weight").is_none());
        // Numeric-before is NOT a path selector (protects layer indices),
        // but a bare trailing field is a valid single-path tensor of prefix
        // "model.layers.0".
        let (p, f, pi) = parse_littlebit_name("model.layers.0.h").unwrap();
        assert_eq!((p.as_str(), f, pi), ("model.layers.0", "h", 0));
    }

    #[test]
    fn samsunglabs_alias_resolution() {
        // Real packed-factor + split-scale names.
        let (p, f, pi) = parse_littlebit_name("m.l0.q.U_packed").unwrap();
        assert_eq!((p.as_str(), f, pi), ("m.l0.q", "U_b", 0));
        let (p, f, pi) = parse_littlebit_name("m.l0.q.V_packed").unwrap();
        assert_eq!((p.as_str(), f, pi), ("m.l0.q", "V_b", 0));
        let (p, f, pi) = parse_littlebit_name("m.l0.q.U_R_packed").unwrap();
        assert_eq!((p.as_str(), f, pi), ("m.l0.q", "U_b", 1));
        let (p, f, pi) = parse_littlebit_name("m.l0.q.V_R_packed").unwrap();
        assert_eq!((p.as_str(), f, pi), ("m.l0.q", "V_b", 1));
        let (p, f, pi) = parse_littlebit_name("m.l0.q.u1").unwrap();
        assert_eq!((p.as_str(), f, pi), ("m.l0.q", "h", 0));
        let (p, f, pi) = parse_littlebit_name("m.l0.q.u2").unwrap();
        assert_eq!((p.as_str(), f, pi), ("m.l0.q", "l_u", 0));
        let (p, f, pi) = parse_littlebit_name("m.l0.q.v1").unwrap();
        assert_eq!((p.as_str(), f, pi), ("m.l0.q", "l_v", 0));
        let (p, f, pi) = parse_littlebit_name("m.l0.q.v2").unwrap();
        assert_eq!((p.as_str(), f, pi), ("m.l0.q", "g", 0));
        let (p, f, pi) = parse_littlebit_name("m.l0.q.u1_R").unwrap();
        assert_eq!((p.as_str(), f, pi), ("m.l0.q", "h", 1));
        let (p, f, pi) = parse_littlebit_name("m.l0.q.u2_R").unwrap();
        assert_eq!((p.as_str(), f, pi), ("m.l0.q", "l_u", 1));
        let (p, f, pi) = parse_littlebit_name("m.l0.q.v1_R").unwrap();
        assert_eq!((p.as_str(), f, pi), ("m.l0.q", "l_v", 1));
        let (p, f, pi) = parse_littlebit_name("m.l0.q.v2_R").unwrap();
        assert_eq!((p.as_str(), f, pi), ("m.l0.q", "g", 1));

        // Companions and metadata buffers are NOT fields.
        assert!(parse_littlebit_name("m.l0.q.U_shape").is_none());
        assert!(parse_littlebit_name("m.l0.q.V_shape").is_none());
        assert!(parse_littlebit_name("m.l0.q.U_R_shape").is_none());
        assert!(parse_littlebit_name("m.l0.q.V_R_shape").is_none());
        assert!(parse_littlebit_name("m.l0.q._eff_bit_actual").is_none());
        assert!(parse_littlebit_name("m.l0.q._eff_bit_target").is_none());
        assert!(parse_littlebit_name("m.l0.q._split_dim_final").is_none());

        // Aux classification and companion-name derivation.
        assert!(is_aux_meta_tensor("m.l0.q.U_shape"));
        assert!(is_aux_meta_tensor("m.l0.q.V_R_shape"));
        assert!(is_aux_meta_tensor("m.l0.q._eff_bit_actual"));
        assert!(is_aux_meta_tensor("m.l0.q._eff_bit_target"));
        assert!(is_aux_meta_tensor("m.l0.q._split_dim_final"));
        assert!(!is_aux_meta_tensor("m.l0.q.U_packed"));
        assert!(!is_aux_meta_tensor("m.l0.q.u1"));
        assert!(!is_aux_meta_tensor("model.norm.weight"));
        assert_eq!(
            companion_shape_name("m.l0.q.U_packed").as_deref(),
            Some("m.l0.q.U_shape")
        );
        assert_eq!(
            companion_shape_name("m.l0.q.V_R_packed").as_deref(),
            Some("m.l0.q.V_R_shape")
        );
        assert_eq!(
            companion_shape_name("m.l0.q.U").as_deref(),
            Some("m.l0.q.U_shape")
        );
        assert_eq!(
            companion_shape_name("m.l0.q.V_R").as_deref(),
            Some("m.l0.q.V_R_shape")
        );
        // Non-factor tensors have no companion.
        assert_eq!(companion_shape_name("m.l0.q.U_b.0"), None);
        assert_eq!(companion_shape_name("m.l0.q.u1"), None);
        assert_eq!(companion_shape_name("m.l0.q.U_shape"), None);
    }

    #[test]
    fn v_dim_disambiguation() {
        // (d_in, r) layout → d_in.
        assert_eq!(v_dim(vec![100, 64], 64).unwrap(), 100);
        // (r, d_in) layout → d_in.
        assert_eq!(v_dim(vec![64, 100], 64).unwrap(), 100);
        // square ambiguous → assumes (d_in, r).
        assert_eq!(v_dim(vec![64, 64], 64).unwrap(), 64);
        // no match → error.
        assert!(v_dim(vec![10, 20], 64).is_err());
    }

    #[test]
    fn f16_bytes_of_roundtrip() {
        let vals = [0.5f32, -1.0, 0.0];
        let bytes = f16_bytes_of(&vals);
        assert_eq!(bytes.len(), 6);
        let b0 = u16::from_le_bytes([bytes[0], bytes[1]]);
        assert_eq!(f16_bits_to_f32(b0), 0.5);
    }
}

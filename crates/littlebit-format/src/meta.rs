//! `.lbit` model metadata: architecture config (Llama-2 / Llama-3 / Qwen3
//! superset), the LittleBit path structure, per-projection dimensions and
//! ranks, and the stored embedding / lm_head dtypes. Serialized as the JSON
//! section of the file.

use crate::json::Json;
use littlebit_core::DType;
use std::collections::BTreeMap;

/// LittleBit structure metadata.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LittleBitMeta {
    /// Number of parallel binary paths `P` (2 for standard LittleBit-2:
    /// `pri` + `res`).
    pub num_paths: usize,
    /// Human names for the paths (`["pri","res"]`).
    pub path_names: Vec<String>,
    /// Per projection prefix: dims + per-path logical ranks.
    pub layers: BTreeMap<String, LayerDims>,
}

/// Dimensions of one quantized linear projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerDims {
    pub d_in: usize,
    pub d_out: usize,
    /// Logical rank per path (`ranks.len() == num_paths`).
    pub ranks: [usize; 8],
    pub n_paths: usize,
}

impl LayerDims {
    pub fn ranks_vec(&self) -> Vec<usize> {
        self.ranks[..self.n_paths].to_vec()
    }
}

/// Full model metadata (the JSON section).
#[derive(Clone, Debug, PartialEq)]
pub struct ModelMeta {
    /// `"llama2" | "llama3" | "qwen3"` (informational for Phase 3).
    pub arch: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    /// Attention head dimension. `0` means "derive":
    /// `hidden_size / num_attention_heads` (always right for Llama-2/3;
    /// Qwen3 configs may set it explicitly and it can differ).
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
    pub tie_word_embeddings: bool,
    /// Qwen3-style per-attention q/k RMSNorm.
    pub qk_norm: bool,
    /// Dtype of the stored `embed_tokens` tensor.
    pub embed_dtype: DType,
    /// Dtype of the stored `lm_head` tensor.
    pub head_dtype: DType,
    pub littlebit: LittleBitMeta,
    /// Optional **embedded tokenizer**: the raw `tokenizer.json` text found
    /// in the checkpoint directory at convert time, stored verbatim in the
    /// metadata section for single-file `.lbit` distribution. `None` in
    /// older files and when no `tokenizer.json` was present.
    pub tokenizer_json: Option<String>,
    /// Raw `eos_token` content from the checkpoint's sibling
    /// `tokenizer_config.json`, resolved against the embedded tokenizer's
    /// vocab at load time (the `tokenizer.json` blob itself carries no EOS).
    pub tokenizer_eos_token: Option<String>,
    /// Tensor names in directory order (filled by the writer).
    pub tensors: Vec<String>,
}

impl Default for ModelMeta {
    fn default() -> Self {
        Self {
            arch: "llama3".into(),
            hidden_size: 4096,
            num_hidden_layers: 32,
            intermediate_size: 14336,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 0,
            vocab_size: 128256,
            max_position_embeddings: 8192,
            rope_theta: 500_000.0,
            rms_norm_eps: 1e-5,
            tie_word_embeddings: false,
            qk_norm: false,
            embed_dtype: DType::F16,
            head_dtype: DType::F16,
            littlebit: LittleBitMeta::default(),
            tokenizer_json: None,
            tokenizer_eos_token: None,
            tensors: Vec::new(),
        }
    }
}

fn err(msg: &str) -> String {
    msg.to_string()
}

impl ModelMeta {
    /// Parse from a parsed JSON value.
    pub fn from_json(v: &Json) -> Result<Self, String> {
        let mut m = ModelMeta::default();
        if let Some(s) = v.get("arch").and_then(|x| x.as_str()) {
            m.arch = s.to_string();
        }
        m.hidden_size = req_usize(v, "hidden_size")?;
        m.num_hidden_layers = req_usize(v, "num_hidden_layers")?;
        m.intermediate_size = req_usize(v, "intermediate_size")?;
        m.num_attention_heads = req_usize(v, "num_attention_heads")?;
        m.vocab_size = req_usize(v, "vocab_size")?;
        if let Some(x) = v.get("num_key_value_heads").and_then(|x| x.as_usize()) {
            m.num_key_value_heads = x;
        } else {
            m.num_key_value_heads = m.num_attention_heads;
        }
        if let Some(x) = v.get("head_dim").and_then(|x| x.as_usize()) {
            m.head_dim = x;
        }
        if let Some(x) = v.get("max_position_embeddings").and_then(|x| x.as_usize()) {
            m.max_position_embeddings = x;
        }
        if let Some(x) = v.get("rope_theta").and_then(|x| x.as_f64()) {
            m.rope_theta = x;
        }
        if let Some(x) = v.get("rms_norm_eps").and_then(|x| x.as_f64()) {
            m.rms_norm_eps = x;
        }
        if let Some(x) = v.get("tie_word_embeddings").and_then(|x| x.as_bool()) {
            m.tie_word_embeddings = x;
        }
        if let Some(x) = v.get("qk_norm").and_then(|x| x.as_bool()) {
            m.qk_norm = x;
        }
        if let Some(s) = v.get("embed_dtype").and_then(|x| x.as_str()) {
            m.embed_dtype = dtype_from_meta_str(s)?;
        }
        if let Some(s) = v.get("head_dtype").and_then(|x| x.as_str()) {
            m.head_dtype = dtype_from_meta_str(s)?;
        }

        if let Some(lb) = v.get("littlebit") {
            if let Some(n) = lb.get("num_paths").and_then(|x| x.as_usize()) {
                m.littlebit.num_paths = n;
            }
            if let Some(names) = lb.get("path_names").and_then(|x| x.as_arr()) {
                m.littlebit.path_names = names
                    .iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect();
            }
            if let Some(layers) = lb.get("layers").and_then(|x| x.as_obj()) {
                for (prefix, ld) in layers {
                    let d_in = ld
                        .get("d_in")
                        .and_then(|x| x.as_usize())
                        .ok_or_else(|| err(&format!("{prefix}: missing d_in")))?;
                    let d_out = ld
                        .get("d_out")
                        .and_then(|x| x.as_usize())
                        .ok_or_else(|| err(&format!("{prefix}: missing d_out")))?;
                    let ranks_arr = ld
                        .get("ranks")
                        .and_then(|x| x.as_arr())
                        .ok_or_else(|| err(&format!("{prefix}: missing ranks")))?;
                    let mut ranks = [0usize; 8];
                    if ranks_arr.len() > 8 {
                        return Err(format!("{prefix}: at most 8 paths supported"));
                    }
                    for (i, rv) in ranks_arr.iter().enumerate() {
                        ranks[i] = rv
                            .as_usize()
                            .ok_or_else(|| err(&format!("{prefix}: rank {i} not an integer")))?;
                    }
                    m.littlebit.layers.insert(
                        prefix.clone(),
                        LayerDims {
                            d_in,
                            d_out,
                            ranks,
                            n_paths: ranks_arr.len(),
                        },
                    );
                }
            }
        }

        if let Some(s) = v.get("tokenizer_json").and_then(|x| x.as_str()) {
            m.tokenizer_json = Some(s.to_string());
        }
        if let Some(s) = v.get("tokenizer_eos_token").and_then(|x| x.as_str()) {
            m.tokenizer_eos_token = Some(s.to_string());
        }

        if let Some(t) = v.get("tensors").and_then(|x| x.as_arr()) {
            m.tensors = t
                .iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect();
        }
        m.validate()?;
        Ok(m)
    }

    /// Serialize to a JSON value (canonical key order).
    pub fn to_json(&self) -> Json {
        let mut lb = Vec::new();
        Json::push_obj(&mut lb, "num_paths", Json::num(self.littlebit.num_paths as f64));
        if !self.littlebit.path_names.is_empty() {
            let names: Vec<Json> = self
                .littlebit
                .path_names
                .iter()
                .map(|s| Json::str(s.clone()))
                .collect();
            Json::push_obj(&mut lb, "path_names", Json::Arr(names));
        }
        let mut layers = Vec::new();
        for (prefix, ld) in &self.littlebit.layers {
            let mut l = Vec::new();
            Json::push_obj(&mut l, "d_in", Json::num(ld.d_in as f64));
            Json::push_obj(&mut l, "d_out", Json::num(ld.d_out as f64));
            let ranks: Vec<Json> = ld.ranks_vec().into_iter().map(|r| Json::num(r as f64)).collect();
            Json::push_obj(&mut l, "ranks", Json::Arr(ranks));
            layers.push((prefix.clone(), Json::obj(l)));
        }
        Json::push_obj(&mut lb, "layers", Json::obj(layers));

        let mut root = Vec::new();
        Json::push_obj(&mut root, "format", Json::str("lbit"));
        Json::push_obj(&mut root, "arch", Json::str(self.arch.clone()));
        Json::push_obj(
            &mut root,
            "hidden_size",
            Json::num(self.hidden_size as f64),
        );
        Json::push_obj(
            &mut root,
            "num_hidden_layers",
            Json::num(self.num_hidden_layers as f64),
        );
        Json::push_obj(
            &mut root,
            "intermediate_size",
            Json::num(self.intermediate_size as f64),
        );
        Json::push_obj(
            &mut root,
            "num_attention_heads",
            Json::num(self.num_attention_heads as f64),
        );
        Json::push_obj(
            &mut root,
            "num_key_value_heads",
            Json::num(self.num_key_value_heads as f64),
        );
        Json::push_obj(&mut root, "head_dim", Json::num(self.head_dim as f64));
        Json::push_obj(
            &mut root,
            "vocab_size",
            Json::num(self.vocab_size as f64),
        );
        Json::push_obj(
            &mut root,
            "max_position_embeddings",
            Json::num(self.max_position_embeddings as f64),
        );
        Json::push_obj(&mut root, "rope_theta", Json::num(self.rope_theta));
        Json::push_obj(&mut root, "rms_norm_eps", Json::num(self.rms_norm_eps));
        Json::push_obj(
            &mut root,
            "tie_word_embeddings",
            Json::Bool(self.tie_word_embeddings),
        );
        Json::push_obj(&mut root, "qk_norm", Json::Bool(self.qk_norm));
        Json::push_obj(
            &mut root,
            "embed_dtype",
            Json::str(dtype_to_meta_str(self.embed_dtype)),
        );
        Json::push_obj(
            &mut root,
            "head_dtype",
            Json::str(dtype_to_meta_str(self.head_dtype)),
        );
        Json::push_obj(&mut root, "littlebit", Json::obj(lb));
        // Optional embedded tokenizer blob (omitted entirely when absent, so
        // old files round-trip byte-identically and old readers never see it).
        if let Some(tok) = &self.tokenizer_json {
            Json::push_obj(&mut root, "tokenizer_json", Json::str(tok.clone()));
        }
        if let Some(eos) = &self.tokenizer_eos_token {
            Json::push_obj(&mut root, "tokenizer_eos_token", Json::str(eos.clone()));
        }
        let tensors: Vec<Json> = self.tensors.iter().map(|t| Json::str(t.clone())).collect();
        Json::push_obj(&mut root, "tensors", Json::Arr(tensors));
        Json::obj(root)
    }

    /// Cross-field validation.
    pub fn validate(&self) -> Result<(), String> {
        if self.littlebit.num_paths == 0 && !self.littlebit.layers.is_empty() {
            return Err(err("littlebit.num_paths must be ≥ 1 when layers exist"));
        }
        for (prefix, ld) in &self.littlebit.layers {
            if ld.d_in == 0 || ld.d_out == 0 {
                return Err(err(&format!("{prefix}: zero dimension")));
            }
            if ld.n_paths == 0 {
                return Err(err(&format!("{prefix}: empty ranks")));
            }
            for &r in &ld.ranks[..ld.n_paths] {
                if r == 0 {
                    return Err(err(&format!("{prefix}: zero rank")));
                }
            }
            if ld.n_paths != self.littlebit.num_paths {
                return Err(format!(
                    "{prefix}: ranks has {} paths, metadata num_paths = {}",
                    ld.n_paths, self.littlebit.num_paths
                ));
            }
        }
        match self.embed_dtype {
            DType::F16 | DType::Q8_0 => {}
            other => return Err(format!("embed_dtype {other} must be F16 or Q8_0")),
        }
        match self.head_dtype {
            DType::F16 | DType::Q8_0 => {}
            other => return Err(format!("head_dtype {other} must be F16 or Q8_0")),
        }
        Ok(())
    }
}

fn req_usize(v: &Json, key: &str) -> Result<usize, String> {
    v.get(key)
        .and_then(|x| x.as_usize())
        .ok_or_else(|| err(&format!("missing or non-integer field '{key}'")))
}

fn dtype_from_meta_str(s: &str) -> Result<DType, String> {
    match s {
        "F16" => Ok(DType::F16),
        "F32" => Ok(DType::F32),
        "BF16" => Ok(DType::BF16),
        "Q8_0" => Ok(DType::Q8_0),
        "BIT1" => Ok(DType::Bit1),
        _ => Err(format!("unknown dtype string '{s}'")),
    }
}

fn dtype_to_meta_str(dt: DType) -> &'static str {
    match dt {
        DType::F16 => "F16",
        DType::F32 => "F32",
        DType::BF16 => "BF16",
        DType::Q8_0 => "Q8_0",
        DType::Bit1 => "BIT1",
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::field_reassign_with_default)] // builder-style meta setup

    use super::*;

    fn sample() -> ModelMeta {
        let mut m = ModelMeta::default();
        m.arch = "qwen3".into();
        m.hidden_size = 1024;
        m.num_hidden_layers = 2;
        m.intermediate_size = 3072;
        m.num_attention_heads = 16;
        m.num_key_value_heads = 8;
        m.vocab_size = 151936;
        m.rope_theta = 1e6;
        m.tie_word_embeddings = true;
        m.qk_norm = true;
        m.embed_dtype = DType::Q8_0;
        m.littlebit.num_paths = 2;
        m.littlebit.path_names = vec!["pri".into(), "res".into()];
        m.littlebit.layers.insert(
            "model.layers.0.self_attn.q_proj".into(),
            LayerDims {
                d_in: 1024,
                d_out: 1024,
                ranks: [64, 32, 0, 0, 0, 0, 0, 0],
                n_paths: 2,
            },
        );
        m
    }

    #[test]
    fn json_roundtrip() {
        let m = sample();
        let s = m.to_json().to_json_string().unwrap();
        let back = ModelMeta::from_json(&Json::parse(&s).unwrap()).unwrap();
        assert_eq!(back, m);
        assert_eq!(back.littlebit.num_paths, 2);
        let ld = back
            .littlebit
            .layers
            .get("model.layers.0.self_attn.q_proj")
            .unwrap();
        assert_eq!(ld.ranks_vec(), vec![64, 32]);
        assert_eq!(back.embed_dtype, DType::Q8_0);
        assert!(back.qk_norm && back.tie_word_embeddings);
    }

    #[test]
    fn defaults_and_missing_fields() {
        // Only required fields: num_key_value_heads defaults to heads, etc.
        let doc = r#"{"hidden_size":64,"num_hidden_layers":1,"intermediate_size":96,
            "num_attention_heads":4,"vocab_size":100}"#;
        let m = ModelMeta::from_json(&Json::parse(doc).unwrap()).unwrap();
        assert_eq!(m.num_key_value_heads, 4);
        assert!(!m.tie_word_embeddings);
        assert_eq!(m.embed_dtype, DType::F16);
    }

    #[test]
    fn validation_rejects_bad_meta() {
        let mut m = sample();
        m.littlebit.num_paths = 3; // ranks still has 2 entries
        assert!(m.validate().is_err());
        let mut m2 = sample();
        m2.embed_dtype = DType::F32;
        assert!(m2.validate().is_err());
        let mut m3 = sample();
        m3.littlebit.layers.get_mut("model.layers.0.self_attn.q_proj").unwrap().ranks[1] = 0;
        assert!(m3.validate().is_err());
    }

    #[test]
    fn tokenizer_fields_roundtrip_and_default_absent() {
        let mut m = sample();
        m.tokenizer_json = Some("{\"model\":{\"type\":\"BPE\"}}".into());
        m.tokenizer_eos_token = Some("<|eot_id|>".into());
        let s = m.to_json().to_json_string().unwrap();
        let back = ModelMeta::from_json(&Json::parse(&s).unwrap()).unwrap();
        assert_eq!(back.tokenizer_json, m.tokenizer_json);
        assert_eq!(back.tokenizer_eos_token, m.tokenizer_eos_token);

        // Old-style metadata (no tokenizer fields) parses with both None.
        let bare = ModelMeta::default();
        let s2 = bare.to_json().to_json_string().unwrap();
        assert!(!s2.contains("tokenizer"), "default meta must not emit tokenizer fields: {s2}");
        let back2 = ModelMeta::from_json(&Json::parse(&s2).unwrap()).unwrap();
        assert_eq!(back2.tokenizer_json, None);
        assert_eq!(back2.tokenizer_eos_token, None);
    }

    #[test]
    fn parse_missing_required_field_errors() {
        let doc = r#"{"hidden_size":64}"#;
        assert!(ModelMeta::from_json(&Json::parse(doc).unwrap()).is_err());
    }
}

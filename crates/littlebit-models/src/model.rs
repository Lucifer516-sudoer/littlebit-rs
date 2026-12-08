//! The transformer inference graph: [`LittleBitModel`] over Llama-2 / Llama-3
//! / Qwen3 (dense), executing every quantized projection through
//! zero-copy [`LittleBitLayerView`]s from a memory-mapped `.lbit` file.
//!
//! # Execution plan (per decoder layer)
//!
//! ```text
//! r  = x
//! xb = rms_norm(x, attn_norm)
//! q,k,v = q_proj(xb), k_proj(xb), v_proj(xb)
//! [Qwen3] q ← per-head rms_norm(q, q_norm); k ← per-head rms_norm(k, k_norm)
//! q ← rope(q, pos); k ← rope(k, pos)                 (rotate_half convention)
//! KV-cache.append(layer, pos, k, v)
//! attn = causal_attention(q, cache[0..=pos])         (GQA: heads ≠ kv_heads)
//! x  = r + o_proj(attn)
//! r  = x
//! xb = rms_norm(x, mlp_norm)
//! x  = r + down_proj( silu(gate_proj(xb)) ⊙ up_proj(xb) )
//! ```
//!
//! Then `logits = lm_head(rms_norm(x, final_norm))` (tied or untied, F16 or
//! Q8_0, row-parallel for 128k–152k vocab).
//!
//! # Memory contract
//!
//! * All layer weights stay in mmap pages; only the LUT-order repacks
//!   (SIMD backends), the tiny norm weights, and scratch live on the heap.
//! * One shared [`EvalScratch`] (sized to the largest projection) and one
//!   [`ModelScratch`] serve the whole model — `forward_token` performs
//!   **zero allocations** (proven by the pointer-stability test).
//! * The KV cache is one contiguous pre-allocated block
//!   (`layers × max_seq × kv_heads × head_dim`), F32 or F16.
//! * `forward_tokens` (prefill) allocates its per-prompt token-major buffers
//!   once per call — the decode hot loop stays allocation-free.

use crate::kv::{CacheDType, KvCache};
use crate::ops::{rms_norm, rms_norm_per_head, rope_apply, silu_mul, softmax_inplace, RopeTable};
use crate::sampler::Sampler;
use littlebit_core::layer::LittleBitLayerView;
use littlebit_core::pool::Pool;
use littlebit_format::meta::ModelMeta;
use littlebit_format::q8::Q8TensorView;
use littlebit_format::reader::{F16MatrixView, LbitFile, LbitError};
use littlebit_kernels::dispatch::{detect_backend, Backend};
use littlebit_kernels::layer::{eval_gemv, eval_gemm, EvalScratch, PreparedLayer};

/// Supported transformer architectures.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Architecture {
    Llama2,
    Llama3,
    Qwen3,
}

impl Architecture {
    fn from_meta_str(s: &str) -> Architecture {
        match s {
            "llama2" => Architecture::Llama2,
            "qwen3" => Architecture::Qwen3,
            _ => Architecture::Llama3,
        }
    }
}

/// Everything that can go wrong while building a model from an `.lbit` file.
#[derive(Debug)]
pub enum ModelError {
    Lbit(LbitError),
    Bad(String),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelError::Lbit(e) => write!(f, "lbit error: {e}"),
            ModelError::Bad(m) => write!(f, "model error: {m}"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<LbitError> for ModelError {
    fn from(e: LbitError) -> Self {
        ModelError::Lbit(e)
    }
}

/// Dense (non-LittleBit) matrix view: `embed_tokens` / `lm_head` in either
/// F16 or Q8_0 storage. `Copy` — hands out zero-copy borrows of the mmap.
#[derive(Copy, Clone)]
pub enum DenseMatrix<'a> {
    F16(F16MatrixView<'a>),
    Q8(Q8TensorView<'a>),
}

impl DenseMatrix<'_> {
    pub fn rows(&self) -> usize {
        match self {
            DenseMatrix::F16(m) => m.rows(),
            DenseMatrix::Q8(m) => m.rows(),
        }
    }
    pub fn cols(&self) -> usize {
        match self {
            DenseMatrix::F16(m) => m.cols(),
            DenseMatrix::Q8(m) => m.cols(),
        }
    }
    /// Row `i` dequantized into `out` (`len == cols`).
    pub fn row_into(&self, i: usize, out: &mut [f32]) {
        match self {
            DenseMatrix::F16(m) => {
                for (j, o) in out.iter_mut().enumerate() {
                    *o = m.get(i, j);
                }
            }
            DenseMatrix::Q8(m) => m.dequant_row(i, out),
        }
    }
    /// Row-parallel matvec (serial with `pool: None`).
    pub fn matvec_par(&self, x: &[f32], out: &mut [f32], pool: Option<&Pool>) {
        match self {
            DenseMatrix::F16(m) => m.matvec_par(x, out, pool),
            DenseMatrix::Q8(m) => m.matvec_par(x, out, pool),
        }
    }
}

/// Number of LittleBit projections per decoder layer.
pub const N_PROJECTIONS: usize = 7;

/// Weights of one decoder layer. All views borrow the mmap'd file; the norm
/// weights are tiny and materialized once at load.
struct LayerWeights<'a> {
    attn_norm: Vec<f32>,
    mlp_norm: Vec<f32>,
    q: LittleBitLayerView<'a>,
    k: LittleBitLayerView<'a>,
    v: LittleBitLayerView<'a>,
    o: LittleBitLayerView<'a>,
    gate: LittleBitLayerView<'a>,
    up: LittleBitLayerView<'a>,
    down: LittleBitLayerView<'a>,
    /// Qwen3 per-head q/k RMSNorm weights (`head_dim` each).
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
}

impl LayerWeights<'_> {
    fn projection(&self, i: usize) -> &LittleBitLayerView<'_> {
        match i {
            0 => &self.q,
            1 => &self.k,
            2 => &self.v,
            3 => &self.o,
            4 => &self.gate,
            5 => &self.up,
            _ => &self.down,
        }
    }
}

/// Derived model configuration (post-`meta` resolution).
#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub arch: Architecture,
    pub hidden: usize,
    pub layers: usize,
    pub inter: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub rope_theta: f32,
    pub eps: f32,
    pub qk_norm: bool,
    pub tie: bool,
}

/// Construction + runtime options.
#[derive(Clone, Debug)]
pub struct ModelOpts {
    /// `None` = auto-detect the best backend for this host.
    pub backend: Option<Backend>,
    /// Worker threads for row-parallel kernels; `0`/`1` = serial.
    pub threads: usize,
    /// KV-cache capacity in positions (`0` = `meta.max_position_embeddings`).
    pub max_seq: usize,
    /// KV-cache precision.
    pub cache_dtype: CacheDType,
}

impl Default for ModelOpts {
    fn default() -> Self {
        Self {
            backend: None,
            threads: 0,
            max_seq: 0,
            cache_dtype: CacheDType::F32,
        }
    }
}

impl ModelOpts {
    /// Builder: pin the execution backend.
    pub fn backend(mut self, b: Backend) -> Self {
        self.backend = Some(b);
        self
    }
    /// Builder: worker threads for row-parallel kernels.
    pub fn threads(mut self, n: usize) -> Self {
        self.threads = n;
        self
    }
    /// Builder: KV-cache capacity (0 = `max_position_embeddings`).
    pub fn max_seq(mut self, n: usize) -> Self {
        self.max_seq = n;
        self
    }
    /// Builder: KV-cache precision.
    pub fn cache_dtype(mut self, d: CacheDType) -> Self {
        self.cache_dtype = d;
        self
    }
}

/// One pre-allocated f32 workspace for the whole decode loop. Field-for-field
/// it mirrors the forward pass; the `EvalScratch` (shared, max-projection
/// sized) is embedded here so the whole hot state is one struct.
pub struct ModelScratch {
    pub eval: EvalScratch,
    /// Running hidden state `x` (post-embedding / post-residual).
    pub x: Vec<f32>,
    /// Normed hidden (`xb`) / o_proj & down_proj output staging.
    pub xb: Vec<f32>,
    /// Attention projections: `q` (`heads × head_dim`), `k`/`v`
    /// (`kv_heads × head_dim`).
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    /// Concatenated attention output (`heads × head_dim`, o_proj input).
    pub attn: Vec<f32>,
    /// Attention scores / probabilities over the cache window.
    pub scores: Vec<f32>,
    /// F16-cache dequantization staging (`max_seq × kv_heads × head_dim`).
    pub k_deq: Vec<f32>,
    pub v_deq: Vec<f32>,
    /// MLP buffers (`inter`).
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub act: Vec<f32>,
    /// lm_head output (`vocab`).
    pub logits: Vec<f32>,
    /// Embedding row staging (Q8_0 path; `hidden`).
    pub emb_row: Vec<f32>,
}

impl ModelScratch {
    /// Addresses of the decode-path buffers — the zero-allocation proof hook.
    pub fn stable_ptrs(&self) -> [usize; 13] {
        [
            self.x.as_ptr() as usize,
            self.xb.as_ptr() as usize,
            self.q.as_ptr() as usize,
            self.k.as_ptr() as usize,
            self.v.as_ptr() as usize,
            self.attn.as_ptr() as usize,
            self.scores.as_ptr() as usize,
            self.gate.as_ptr() as usize,
            self.up.as_ptr() as usize,
            self.act.as_ptr() as usize,
            self.logits.as_ptr() as usize,
            self.emb_row.as_ptr() as usize,
            self.eval.stable_ptrs()[0],
        ]
    }
}

/// A transformer model loaded from an open [`LbitFile`]. The file must
/// outlive the model (the weights are zero-copy borrows of its pages).
pub struct LittleBitModel<'a> {
    file: &'a LbitFile,
    cfg: ModelConfig,
    layers: Vec<LayerWeights<'a>>,
    final_norm: Vec<f32>,
    /// `model.embed_tokens.weight` as stored (F16 / Q8_0).
    embed: DenseMatrix<'a>,
    /// `lm_head.weight`; `None` when tied (uses `embed`).
    head: Option<DenseMatrix<'a>>,
    /// Per (layer × projection) LUT-order repacks, built once at load when
    /// the backend is SIMD. Doubles the (tiny) bit-matrix memory; `None` on
    /// scalar/portable.
    prepared: Option<Vec<PreparedLayer>>,
    scratch: ModelScratch,
    cache: KvCache,
    rope: RopeTable,
    backend: Backend,
    pool: Option<Pool>,
}

impl<'a> LittleBitModel<'a> {
    /// Build the model from an open `.lbit` file (see [`LbitFile::open`]).
    pub fn from_file(file: &'a LbitFile, opts: &ModelOpts) -> Result<Self, ModelError> {
        let meta = file.meta();
        let hidden = meta.hidden_size;
        let layers_n = meta.num_hidden_layers;
        let inter = meta.intermediate_size;
        let heads = meta.num_attention_heads;
        if heads == 0 {
            return Err(ModelError::Bad("num_attention_heads == 0".into()));
        }
        let kv_heads = meta.num_key_value_heads.min(heads);
        if kv_heads == 0 || heads % kv_heads != 0 {
            return Err(ModelError::Bad(format!(
                "heads {heads} not divisible by kv_heads {kv_heads} (GQA)"
            )));
        }
        let head_dim = if meta.head_dim != 0 {
            meta.head_dim
        } else {
            if hidden % heads != 0 {
                return Err(ModelError::Bad(format!(
                    "hidden {hidden} not divisible by heads {heads} and head_dim unset"
                )));
            }
            hidden / heads
        };
        if head_dim % 2 != 0 {
            return Err(ModelError::Bad("head_dim must be even (RoPE)".into()));
        }
        let cfg = ModelConfig {
            arch: Architecture::from_meta_str(&meta.arch),
            hidden,
            layers: layers_n,
            inter,
            num_heads: heads,
            num_kv_heads: kv_heads,
            head_dim,
            vocab: meta.vocab_size,
            rope_theta: meta.rope_theta as f32,
            eps: meta.rms_norm_eps as f32,
            qk_norm: meta.qk_norm,
            tie: meta.tie_word_embeddings,
        };
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;

        // ---- per-layer weights ------------------------------------------
        let mut layer_ws = Vec::with_capacity(layers_n);
        for li in 0..layers_n {
            let prefix = format!("model.layers.{li}");
            let attn_p = |p: &str| format!("{prefix}.self_attn.{p}_proj");
            let mlp_p = |p: &str| format!("{prefix}.mlp.{p}_proj");
            let q = file.layer(&attn_p("q"))?;
            let k = file.layer(&attn_p("k"))?;
            let v = file.layer(&attn_p("v"))?;
            let o = file.layer(&attn_p("o"))?;
            let gate = file.layer(&mlp_p("gate"))?;
            let up = file.layer(&mlp_p("up"))?;
            let down = file.layer(&mlp_p("down"))?;
            let check = |name: String, l: &LittleBitLayerView, wi: usize, wo: usize| {
                if l.d_in != wi || l.d_out != wo {
                    Err(ModelError::Bad(format!(
                        "{name}: is {}×{}, expected {wi}×{wo}",
                        l.d_in, l.d_out
                    )))
                } else {
                    Ok(())
                }
            };
            check(attn_p("q"), &q, hidden, q_dim)?;
            check(attn_p("k"), &k, hidden, kv_dim)?;
            check(attn_p("v"), &v, hidden, kv_dim)?;
            check(attn_p("o"), &o, q_dim, hidden)?;
            check(mlp_p("gate"), &gate, hidden, inter)?;
            check(mlp_p("up"), &up, hidden, inter)?;
            check(mlp_p("down"), &down, inter, hidden)?;

            let norm = |name: &str| -> Result<Vec<f32>, ModelError> {
                let w = file
                    .scale_vec(&format!("{prefix}.{name}"))?
                    .to_f32_vec();
                if w.len() != hidden {
                    return Err(ModelError::Bad(format!(
                        "{prefix}.{name}: len {} != hidden {hidden}",
                        w.len()
                    )));
                }
                Ok(w)
            };
            let attn_norm = norm("input_layernorm.weight")?;
            let mlp_norm = norm("post_attention_layernorm.weight")?;

            let (q_norm, k_norm) = if meta.qk_norm {
                let qn = file
                    .scale_vec(&format!("{prefix}.self_attn.q_norm.weight"))?
                    .to_f32_vec();
                let kn = file
                    .scale_vec(&format!("{prefix}.self_attn.k_norm.weight"))?
                    .to_f32_vec();
                if qn.len() != head_dim || kn.len() != head_dim {
                    return Err(ModelError::Bad(format!(
                        "{prefix}: q_norm/k_norm len {}/{} != head_dim {head_dim}",
                        qn.len(),
                        kn.len()
                    )));
                }
                (Some(qn), Some(kn))
            } else {
                (None, None)
            };

            layer_ws.push(LayerWeights {
                attn_norm,
                mlp_norm,
                q,
                k,
                v,
                o,
                gate,
                up,
                down,
                q_norm,
                k_norm,
            });
        }
        let final_norm = file.scale_vec("model.norm.weight")?.to_f32_vec();
        if final_norm.len() != hidden {
            return Err(ModelError::Bad(format!(
                "model.norm.weight: len {} != hidden {hidden}",
                final_norm.len()
            )));
        }

        // ---- embeddings / lm_head ----------------------------------------
        let embed = match meta.embed_dtype {
            littlebit_core::DType::Q8_0 => {
                DenseMatrix::Q8(file.q8_matrix("model.embed_tokens.weight")?)
            }
            _ => DenseMatrix::F16(file.f16_matrix("model.embed_tokens.weight")?),
        };
        if embed.rows() != cfg.vocab || embed.cols() != hidden {
            return Err(ModelError::Bad(format!(
                "embed_tokens: {}×{} but vocab {}/hidden {hidden}",
                embed.rows(),
                embed.cols(),
                cfg.vocab
            )));
        }
        let has_head = file.tensor_names().iter().any(|n| n == "lm_head.weight");
        let head = if has_head {
            let h = match meta.head_dtype {
                littlebit_core::DType::Q8_0 => {
                    DenseMatrix::Q8(file.q8_matrix("lm_head.weight")?)
                }
                _ => DenseMatrix::F16(file.f16_matrix("lm_head.weight")?),
            };
            if h.rows() != cfg.vocab || h.cols() != hidden {
                return Err(ModelError::Bad(format!(
                    "lm_head: {}×{} but vocab {}/hidden {hidden}",
                    h.rows(),
                    h.cols(),
                    cfg.vocab
                )));
            }
            Some(h)
        } else if cfg.tie {
            None // tied: lm_head == embed_tokens
        } else {
            return Err(ModelError::Bad(
                "lm_head.weight missing and tie_word_embeddings is false".into(),
            ));
        };

        // ---- execution resources ----------------------------------------
        let backend = opts.backend.unwrap_or_else(detect_backend);
        let pool = (opts.threads >= 2).then(|| Pool::new(opts.threads));

        // Shared EvalScratch: largest projection of the whole graph.
        let mut max_d_in_padded = 0usize;
        let mut max_r_padded = 0usize;
        let mut max_d_out = 0usize;
        for lw in &layer_ws {
            for p in 0..N_PROJECTIONS {
                let l = lw.projection(p);
                max_d_in_padded = max_d_in_padded.max(l.d_in_padded);
                max_r_padded = max_r_padded.max(l.max_r_padded());
                max_d_out = max_d_out.max(l.d_out);
            }
        }
        let eval = EvalScratch::new_for_max(max_d_in_padded, max_r_padded, max_d_out);

        // LUT-order repacks (SIMD only — see the module docs).
        let prepared = if backend.is_simd() {
            let mut ps = Vec::with_capacity(layers_n * N_PROJECTIONS);
            for lw in &layer_ws {
                for p in 0..N_PROJECTIONS {
                    ps.push(PreparedLayer::new(lw.projection(p)));
                }
            }
            Some(ps)
        } else {
            None
        };

        let max_seq = if opts.max_seq != 0 {
            opts.max_seq
        } else {
            meta.max_position_embeddings
        };
        let cache = KvCache::new(layers_n, max_seq, kv_heads, head_dim, opts.cache_dtype);
        let rope = RopeTable::new(head_dim, meta.rope_theta);

        let scratch = ModelScratch {
            eval,
            x: vec![0.0; hidden],
            xb: vec![0.0; hidden],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn: vec![0.0; q_dim],
            scores: vec![0.0; max_seq],
            k_deq: if opts.cache_dtype == CacheDType::F16 {
                vec![0.0; max_seq * kv_dim]
            } else {
                Vec::new()
            },
            v_deq: if opts.cache_dtype == CacheDType::F16 {
                vec![0.0; max_seq * kv_dim]
            } else {
                Vec::new()
            },
            gate: vec![0.0; inter],
            up: vec![0.0; inter],
            act: vec![0.0; inter],
            logits: vec![0.0; cfg.vocab],
            emb_row: vec![0.0; hidden],
        };

        Ok(Self {
            file,
            cfg,
            layers: layer_ws,
            final_norm,
            embed,
            head,
            prepared,
            scratch,
            cache,
            rope,
            backend,
            pool,
        })
    }

    // ---- accessors -------------------------------------------------------

    pub fn meta(&self) -> &ModelMeta {
        self.file.meta()
    }
    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }
    pub fn backend(&self) -> Backend {
        self.backend
    }
    pub fn cache(&self) -> &KvCache {
        &self.cache
    }
    pub fn scratch(&self) -> &ModelScratch {
        &self.scratch
    }
    /// Cache + LUT-order repack bytes (everything added on top of the mmap'd
    /// weights, scratch aside).
    pub fn runtime_memory_bytes(&self) -> usize {
        self.cache.memory_bytes()
            + self
                .prepared
                .as_ref()
                .map(|ps| ps.iter().map(|p| p.byte_len()).sum::<usize>())
                .unwrap_or(0)
    }

    /// Reset the KV cache for a fresh sequence.
    pub fn reset(&mut self) {
        self.cache.clear();
    }

    // ---- decode (single token) ------------------------------------------

    /// Single-token decode at absolute position `pos`. Writes this token's
    /// K/V into the cache and returns the logits (length `vocab`).
    /// **Zero allocations** on the hot path.
    ///
    /// # Panics
    /// Panics if `token >= vocab` or `pos >= max_seq`.
    pub fn forward_token(&mut self, token: u32, pos: usize) -> &[f32] {
        assert!(
            pos < self.cache.max_seq(),
            "position {pos} beyond cache capacity {}",
            self.cache.max_seq()
        );
        assert!((token as usize) < self.cfg.vocab, "token id out of range");
        let this = &mut *self;
        let cfg = &this.cfg;
        let hidden = cfg.hidden;

        // 0) embedding row → x (field-level borrows only).
        this.embed
            .row_into(token as usize, &mut this.scratch.x[..hidden]);

        // 1) decoder layers.
        for li in 0..cfg.layers {
            decode_layer(
                &this.layers[li],
                &mut this.scratch,
                &mut this.cache,
                this.prepared.as_deref(),
                &this.rope,
                this.backend,
                this.pool.as_ref(),
                cfg,
                li,
                pos,
            );
        }

        // 2) final norm + head.
        rms_norm(
            &this.scratch.x[..hidden],
            &this.final_norm,
            cfg.eps,
            &mut this.scratch.xb[..hidden],
        );
        let m = this.head.as_ref().unwrap_or(&this.embed);
        m.matvec_par(
            &this.scratch.xb[..hidden],
            &mut this.scratch.logits[..cfg.vocab],
            this.pool.as_ref(),
        );
        &this.scratch.logits[..cfg.vocab]
    }

    // ---- prefill (multi-token) ------------------------------------------

    /// Multi-token prefill of `tokens` starting at absolute position
    /// `start_pos` (typically 0). Processes the prompt with true
    /// token-parallel projections (`eval_gemm`) and causal attention —
    /// token `t` attends strictly to positions `0..=start_pos + t`. Returns
    /// the logits of the **last** token.
    ///
    /// The per-prompt token-major buffers are allocated once per call (the
    /// decode loop stays zero-alloc).
    ///
    /// # Panics
    /// Panics if any token is out of range or the prompt overflows the cache.
    pub fn forward_tokens(&mut self, tokens: &[u32], start_pos: usize) -> &[f32] {
        let t_n = tokens.len();
        assert!(t_n >= 1, "empty prompt");
        assert!(
            start_pos + t_n <= self.cache.max_seq(),
            "prompt overflows the KV cache ({} + {t_n} > {})",
            start_pos,
            self.cache.max_seq()
        );
        for &t in tokens {
            assert!((t as usize) < self.cfg.vocab, "token id out of range");
        }
        let this = &mut *self;
        let cfg = &this.cfg;
        let hidden = cfg.hidden;
        let inter = cfg.inter;

        // Prompt-major buffers (one allocation set per call, by design).
        let mut x_all = vec![0.0f32; t_n * hidden];
        let mut xb_all = vec![0.0f32; t_n * hidden];
        let mut q_all = vec![0.0f32; t_n * cfg.num_heads * cfg.head_dim];
        let mut k_all = vec![0.0f32; t_n * cfg.num_kv_heads * cfg.head_dim];
        let mut v_all = vec![0.0f32; t_n * cfg.num_kv_heads * cfg.head_dim];
        let mut attn_all = vec![0.0f32; t_n * cfg.num_heads * cfg.head_dim];
        let mut gate_all = vec![0.0f32; t_n * inter];
        let mut up_all = vec![0.0f32; t_n * inter];
        let mut act_all = vec![0.0f32; t_n * inter];

        for (t, &tok) in tokens.iter().enumerate() {
            this.embed
                .row_into(tok as usize, &mut x_all[t * hidden..(t + 1) * hidden]);
        }

        for li in 0..cfg.layers {
            prefill_layer(
                &this.layers[li],
                &mut this.scratch,
                &mut this.cache,
                this.prepared.as_deref(),
                &this.rope,
                this.backend,
                this.pool.as_ref(),
                cfg,
                li,
                start_pos,
                &mut x_all,
                &mut xb_all,
                &mut q_all,
                &mut k_all,
                &mut v_all,
                &mut attn_all,
                &mut gate_all,
                &mut up_all,
                &mut act_all,
            );
        }

        // Final norm + head on the last token; carry its hidden state into
        // the decode scratch (the cache already holds its K/V).
        let last = &x_all[(t_n - 1) * hidden..t_n * hidden];
        rms_norm(
            last,
            &this.final_norm,
            cfg.eps,
            &mut this.scratch.xb[..hidden],
        );
        let m = this.head.as_ref().unwrap_or(&this.embed);
        m.matvec_par(
            &this.scratch.xb[..hidden],
            &mut this.scratch.logits[..cfg.vocab],
            this.pool.as_ref(),
        );
        this.scratch.x[..hidden].copy_from_slice(last);
        &this.scratch.logits[..cfg.vocab]
    }

    /// Greedy continuation for `n` steps from `prompt` (see [`Sampler`]).
    /// Returns the generated token ids (excluding the prompt).
    pub fn generate_greedy(&mut self, prompt: &[u32], n: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(n);
        if n == 0 {
            return out;
        }
        let (mut pos, mut next) = if prompt.is_empty() {
            (1, Sampler::argmax(self.forward_token(0, 0)))
        } else {
            let logits = self.forward_tokens(prompt, 0);
            (prompt.len(), Sampler::argmax(logits))
        };
        out.push(next);
        while out.len() < n {
            let logits = self.forward_token(next, pos);
            next = Sampler::argmax(logits);
            out.push(next);
            pos += 1;
        }
        out
    }

    /// Logits of the most recent `forward_*` call.
    pub fn last_logits(&self) -> &[f32] {
        &self.scratch.logits[..self.cfg.vocab]
    }
}

// ---------------------------------------------------------------------------
// Per-layer execution steps (free functions: every argument borrows exactly
// one field of the model, so the borrow checker can split them freely).
// ---------------------------------------------------------------------------

/// One projection: `out (zeroed) ← Ŵ · x` via [`eval_gemv`], sharing the
/// max-sized `scratch.eval`.
#[allow(clippy::too_many_arguments)]
fn project_via(
    layer: &LittleBitLayerView<'_>,
    prep: Option<&PreparedLayer>,
    x: &[f32],
    out: &mut [f32],
    eval: &mut EvalScratch,
    backend: Backend,
    pool: Option<&Pool>,
) {
    out.fill(0.0);
    let opts = littlebit_kernels::layer::EvalOpts { backend, pool };
    eval_gemv(layer, x, out, eval, prep, &opts);
}

/// One full decoder-layer **decode** step: hidden state `scratch.x` is
/// transformed in place; K/V for `pos` written into the cache.
#[allow(clippy::too_many_arguments)]
fn decode_layer(
    lw: &LayerWeights<'_>,
    scratch: &mut ModelScratch,
    cache: &mut KvCache,
    prepared: Option<&[PreparedLayer]>,
    rope: &RopeTable,
    backend: Backend,
    pool: Option<&Pool>,
    cfg: &ModelConfig,
    li: usize,
    pos: usize,
) {
    let hidden = cfg.hidden;
    let (heads, kv_heads, hd) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
    let q_dim = heads * hd;
    let kv_dim = kv_heads * hd;
    let inter = cfg.inter;
    let eps = cfg.eps;
    let prep = |i: usize| prepared.map(|ps| &ps[li * N_PROJECTIONS + i]);

    // Attention block.
    rms_norm(&scratch.x[..hidden], &lw.attn_norm, eps, &mut scratch.xb[..hidden]);
    project_via(
        &lw.q,
        prep(0),
        &scratch.xb[..hidden],
        &mut scratch.q[..q_dim],
        &mut scratch.eval,
        backend,
        pool,
    );
    project_via(
        &lw.k,
        prep(1),
        &scratch.xb[..hidden],
        &mut scratch.k[..kv_dim],
        &mut scratch.eval,
        backend,
        pool,
    );
    project_via(
        &lw.v,
        prep(2),
        &scratch.xb[..hidden],
        &mut scratch.v[..kv_dim],
        &mut scratch.eval,
        backend,
        pool,
    );

    if cfg.qk_norm {
        let (qn, kn) = (lw.q_norm.as_ref().unwrap(), lw.k_norm.as_ref().unwrap());
        rms_norm_per_head(&mut scratch.q[..q_dim], heads, hd, qn, eps);
        rms_norm_per_head(&mut scratch.k[..kv_dim], kv_heads, hd, kn, eps);
    }
    rope_apply(&mut scratch.q[..q_dim], heads, pos, rope);
    rope_apply(&mut scratch.k[..kv_dim], kv_heads, pos, rope);

    cache.append(li, pos, &scratch.k[..kv_dim], &scratch.v[..kv_dim]);

    // Attention over the causal window [0..=pos].
    let span = (pos + 1) * kv_dim;
    let (k_win, v_win): (&[f32], &[f32]) = if cache.dtype() == CacheDType::F16 {
        cache.dequant_k_into(li, pos + 1, &mut scratch.k_deq[..span]);
        cache.dequant_v_into(li, pos + 1, &mut scratch.v_deq[..span]);
        (&scratch.k_deq[..span], &scratch.v_deq[..span])
    } else {
        (cache.k_layer_f32(li), cache.v_layer_f32(li))
    };
    causal_attention(
        &scratch.q[..q_dim],
        k_win,
        v_win,
        pos,
        &mut scratch.scores[..=pos],
        &mut scratch.attn[..q_dim],
        heads,
        kv_heads,
        hd,
    );

    // o_proj (xb is free now: reuse as staging) + residual.
    project_via(
        &lw.o,
        prep(3),
        &scratch.attn[..q_dim],
        &mut scratch.xb[..hidden],
        &mut scratch.eval,
        backend,
        pool,
    );
    for i in 0..hidden {
        scratch.x[i] += scratch.xb[i];
    }

    // MLP block.
    rms_norm(&scratch.x[..hidden], &lw.mlp_norm, eps, &mut scratch.xb[..hidden]);
    project_via(
        &lw.gate,
        prep(4),
        &scratch.xb[..hidden],
        &mut scratch.gate[..inter],
        &mut scratch.eval,
        backend,
        pool,
    );
    project_via(
        &lw.up,
        prep(5),
        &scratch.xb[..hidden],
        &mut scratch.up[..inter],
        &mut scratch.eval,
        backend,
        pool,
    );
    silu_mul(&scratch.gate[..inter], &scratch.up[..inter], &mut scratch.act[..inter]);
    project_via(
        &lw.down,
        prep(6),
        &scratch.act[..inter],
        &mut scratch.xb[..hidden],
        &mut scratch.eval,
        backend,
        pool,
    );
    for i in 0..hidden {
        scratch.x[i] += scratch.xb[i];
    }
}

/// One full decoder-layer **prefill** pass over `t_n` tokens (token-major
/// buffers are caller-owned locals of [`LittleBitModel::forward_tokens`]).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::many_single_char_names)] // x/xb/q/k/v are the graph's own names
fn prefill_layer(
    lw: &LayerWeights<'_>,
    scratch: &mut ModelScratch,
    cache: &mut KvCache,
    prepared: Option<&[PreparedLayer]>,
    rope: &RopeTable,
    backend: Backend,
    pool: Option<&Pool>,
    cfg: &ModelConfig,
    li: usize,
    start_pos: usize,
    x_all: &mut [f32],
    xb_all: &mut [f32],
    q_all: &mut [f32],
    k_all: &mut [f32],
    v_all: &mut [f32],
    attn_all: &mut [f32],
    gate_all: &mut [f32],
    up_all: &mut [f32],
    act_all: &mut [f32],
) {
    let t_n = x_all.len() / cfg.hidden;
    let hidden = cfg.hidden;
    let inter = cfg.inter;
    let (heads, kv_heads, hd) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
    let q_dim = heads * hd;
    let kv_dim = kv_heads * hd;
    let eps = cfg.eps;
    let prep = |i: usize| prepared.map(|ps| &ps[li * N_PROJECTIONS + i]);
    let opts = littlebit_kernels::layer::EvalOpts { backend, pool };

    // ---- attention block -------------------------------------------------
    for t in 0..t_n {
        rms_norm(
            &x_all[t * hidden..(t + 1) * hidden],
            &lw.attn_norm,
            eps,
            &mut xb_all[t * hidden..(t + 1) * hidden],
        );
    }
    let mut gemm = |layer: &LittleBitLayerView<'_>, prep: Option<&PreparedLayer>, x: &[f32], out: &mut [f32]| {
        for o in out.iter_mut() {
            *o = 0.0;
        }
        eval_gemm(layer, x, t_n, out, &mut scratch.eval, prep, &opts);
    };
    gemm(&lw.q, prep(0), xb_all, q_all);
    gemm(&lw.k, prep(1), xb_all, k_all);
    gemm(&lw.v, prep(2), xb_all, v_all);

    for t in 0..t_n {
        let q_t = &mut q_all[t * q_dim..(t + 1) * q_dim];
        let k_t = &mut k_all[t * kv_dim..(t + 1) * kv_dim];
        if cfg.qk_norm {
            let (qn, kn) = (lw.q_norm.as_ref().unwrap(), lw.k_norm.as_ref().unwrap());
            rms_norm_per_head(q_t, heads, hd, qn, eps);
            rms_norm_per_head(k_t, kv_heads, hd, kn, eps);
        }
        rope_apply(q_t, heads, start_pos + t, rope);
        rope_apply(k_t, kv_heads, start_pos + t, rope);
        cache.append(
            li,
            start_pos + t,
            k_t,
            &v_all[t * kv_dim..(t + 1) * kv_dim],
        );
    }

    // Causal attention: token t sees positions [0..=start_pos + t]. For an
    // F16 cache, dequantize this layer's window [0..start_pos + t_n) once.
    if cache.dtype() == CacheDType::F16 {
        let n = start_pos + t_n;
        let span = n * kv_dim;
        cache.dequant_k_into(li, n, &mut scratch.k_deq[..span]);
        cache.dequant_v_into(li, n, &mut scratch.v_deq[..span]);
        for t in 0..t_n {
            let upto = start_pos + t;
            causal_attention(
                &q_all[t * q_dim..(t + 1) * q_dim],
                &scratch.k_deq[..(upto + 1) * kv_dim],
                &scratch.v_deq[..(upto + 1) * kv_dim],
                upto,
                &mut scratch.scores[..=upto],
                &mut attn_all[t * q_dim..(t + 1) * q_dim],
                heads,
                kv_heads,
                hd,
            );
        }
    } else {
        let k_win = cache.k_layer_f32(li);
        let v_win = cache.v_layer_f32(li);
        for t in 0..t_n {
            let upto = start_pos + t;
            causal_attention(
                &q_all[t * q_dim..(t + 1) * q_dim],
                &k_win[..(upto + 1) * kv_dim],
                &v_win[..(upto + 1) * kv_dim],
                upto,
                &mut scratch.scores[..=upto],
                &mut attn_all[t * q_dim..(t + 1) * q_dim],
                heads,
                kv_heads,
                hd,
            );
        }
    }

    gemm(&lw.o, prep(3), attn_all, xb_all);
    for t in 0..t_n * hidden {
        x_all[t] += xb_all[t];
    }

    // ---- MLP block ---------------------------------------------------------
    for t in 0..t_n {
        rms_norm(
            &x_all[t * hidden..(t + 1) * hidden],
            &lw.mlp_norm,
            eps,
            &mut xb_all[t * hidden..(t + 1) * hidden],
        );
    }
    gemm(&lw.gate, prep(4), xb_all, gate_all);
    gemm(&lw.up, prep(5), xb_all, up_all);
    for t in 0..t_n {
        silu_mul(
            &gate_all[t * inter..(t + 1) * inter],
            &up_all[t * inter..(t + 1) * inter],
            &mut act_all[t * inter..(t + 1) * inter],
        );
    }
    gemm(&lw.down, prep(6), act_all, xb_all);
    for t in 0..t_n * hidden {
        x_all[t] += xb_all[t];
    }
}

/// Causal attention for one token's query vector `q` (`heads × head_dim`)
/// against the K/V window `[0..=pos]` (layout `[pos][kv_head][dim]`, stride
/// `kv_dim = kv_heads × head_dim`), writing the concatenated head outputs
/// into `out` (`heads × head_dim`). GQA: query head `h` reads KV head
/// `h / (heads / kv_heads)`.
#[allow(clippy::too_many_arguments)] // attention geometry is inherently tuple-like
fn causal_attention(
    q: &[f32],
    k_win: &[f32],
    v_win: &[f32],
    pos: usize,
    scores: &mut [f32],
    out: &mut [f32],
    heads: usize,
    kv_heads: usize,
    hd: usize,
) {
    let kv_dim = kv_heads * hd;
    let group = heads / kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();
    for h in 0..heads {
        let kvh = h / group;
        let qh = &q[h * hd..(h + 1) * hd];
        // scores[j] = (q · k_j) / sqrt(hd), j in 0..=pos.
        for j in 0..=pos {
            let kj = &k_win[j * kv_dim + kvh * hd..][..hd];
            let mut acc = 0.0f32;
            for d in 0..hd {
                acc += qh[d] * kj[d];
            }
            scores[j] = acc * scale;
        }
        softmax_inplace(&mut scores[..pos + 1]);
        // out_h = Σ_j p_j · v_j.
        let oh = &mut out[h * hd..(h + 1) * hd];
        for d in 0..hd {
            let mut acc = 0.0f32;
            for j in 0..=pos {
                acc += scores[j] * v_win[j * kv_dim + kvh * hd + d];
            }
            oh[d] = acc;
        }
    }
}

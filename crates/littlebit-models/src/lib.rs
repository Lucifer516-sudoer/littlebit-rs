//! # littlebit-models
//!
//! Transformer inference graphs over [`littlebit_core::LittleBitLayerView`]:
//! Llama-2 / Llama-3 and Qwen3 (dense) architectures with grouped-query
//! attention (GQA), a contiguous pre-allocated KV cache, RMSNorm (incl.
//! Qwen3 per-head QK-norm), RoPE (rotate_half convention, configurable
//! `rope_theta`), SwiGLU, and greedy / top-k / top-p / temperature sampling
//! with a deterministic seeded RNG.
//!
//! Everything executes on zero-copy views out of a memory-mapped `.lbit`
//! file ([`littlebit_format::LbitFile`]); the decode hot path performs zero
//! allocations (see [`model::LittleBitModel::forward_token`]).

pub mod kv;
pub mod model;
pub mod ops;
pub mod sampler;

pub use kv::{CacheDType, KvCache};
pub use model::{
    Architecture, DenseMatrix, LittleBitModel, ModelConfig, ModelError, ModelOpts, ModelScratch,
};
pub use ops::{
    rms_norm, rms_norm_inplace, rms_norm_per_head, rope_apply, silu, silu_mul, softmax_inplace,
    RopeTable,
};
pub use sampler::{Sampler, Rng};

/// Phase marker: the model graph ships in Phase 3.
pub const PHASE: u8 = 3;

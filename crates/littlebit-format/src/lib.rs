//! # littlebit-format
//!
//! The compact `.lbit` v1 binary model format plus the HuggingFace
//! `safetensors` → `.lbit` converter (Phase 2 of `littlebit-rs`).
//!
//! ```text
//! ┌────────────────────────── fixed header (32 B) ─────────────────────────┐
//! │ magic "LBIT" | version u32 | meta_len u64 | tensor_count u32 │ flags  │
//! │ data_begin u64 (64-aligned absolute offset of the payload region)     │
//! ├────────────────────────── JSON metadata ───────────────────────────────┤
//! │ arch config (Llama-2/3 / Qwen3), littlebit { num_paths, path_names,   │
//! │ layers { prefix → d_in/d_out/ranks } }, embed/head dtype, tensor names │
//! ├──────────────────────── tensor directory (n × 64 B) ──────────────────┤
//! │ name_hash | dtype | ndims | offset | nbytes | n_elems | dims | rsvd   │
//! ├──────────────────────────── tensor payloads (64-aligned) ────────────┤
//! │ U_b / V_b (Bit1, LSB-first, cols ≡ 0 mod 64) | h/l/g (F16)            │
//! │ embed_tokens / lm_head as F16 or Q8_0 (f16 scale + 32×i8 per block)   │
//! └────────────────────────────────────────────────────────────────────────┘
//! ```
//!
//! * **Zero-copy**: [`reader::LbitFile::open`] maps the file once and hands
//!   out [`BitMatrixView`] / [`ScaleVecView`] / [`LutOrderMatrixView`]
//!   borrows and full [`LittleBitLayerView`] layers assembled straight from
//!   the pages — no weight bytes are duplicated. Scales are stored as **F16**
//!   to match the paper's bpp budget.
//! * **LittleBit naming**: per projection prefix and path `p` the file holds
//!   `{prefix}.h.{p}`, `{prefix}.U_b.{p}`, `{prefix}.l.{p}` (the
//!   **pre-merged** `l = l_u ⊙ l_v`), `{prefix}.V_b.{p}` (stored transposed,
//!   `r_padded × d_in_padded` rows) and `{prefix}.g.{p}`.
//! * The converter ([`convert`]) ingests a HuggingFace checkpoint
//!   (`safetensors` + `config.json` + optional `littlebit_config.json`),
//!   packs the bits with LSB verification, merges `l`, pads ranks to
//!   multiples of 64 and optionally quantizes embeddings to Q8_0
//!   (`--embed-q8`).

// Positional loops over bits/blocks are deliberate: the loop index IS the
// coordinate in the packed layout (mirrors littlebit-core/kernels).
#![allow(clippy::needless_range_loop)]
// Tensor-info/payload types are intentionally flat tuples/closures; the
// type complexity is data-shape, not logic complexity.
#![allow(clippy::type_complexity)]

pub mod bytes;
pub mod convert;
pub mod json;
pub mod meta;
pub mod q8;
pub mod reader;
pub mod safetensors;
pub mod spec;
pub mod writer;

pub use convert::{convert_checkpoint, ConvertOptions, ConvertStats};
pub use meta::{LayerDims, LittleBitMeta, ModelMeta};
pub use reader::{F16MatrixView, LbitFile, LbitError};
pub use writer::{write_lbit, TensorPayload, TensorWrite, WriteInfo};

/// Marker: the format crate ships in Phase 2.
pub const PHASE: u8 = 2;

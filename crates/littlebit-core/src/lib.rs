//! # littlebit-core
//!
//! Core data structures for `littlebit-rs`, a `llama.cpp`-inspired inference
//! engine for **LittleBit** (arXiv:2506.13771) and **LittleBit-2**
//! (arXiv:2603.00042) sub-1-bit large language models.
//!
//! LittleBit-2 differs from LittleBit only during *offline* initialization
//! (Joint-ITQ orthogonal rotation of latent factors prior to QAT). At
//! *inference time* both share an identical computational graph and tensor
//! layout, so this crate executes both with zero rotation overhead.
//!
//! ## Tri-scale latent factorization
//!
//! Every quantized linear layer `W ∈ R^{d_out × d_in}` is the sum of `P ≥ 1`
//! parallel binary low-rank paths (standard LittleBit-2 uses `P = 2`:
//! primary `pri` + residual `res`):
//!
//! ```text
//! Ŵ = Σ_{p=1..P} diag(h⁽ᵖ⁾) · U_b⁽ᵖ⁾ · diag(l⁽ᵖ⁾) · (V_b⁽ᵖ⁾)ᵀ · diag(g⁽ᵖ⁾)
//! ```
//!
//! with, per path `p` of latent rank `r`:
//! * `g ∈ R^{d_in}`  — input column scale vector (FP16/FP32),
//! * `V_b ∈ {±1}^{d_in × r}` — stored transposed (`r × d_in`) as bit-packed
//!   rows so that each latent coordinate `k` is one contiguous dot product,
//! * `l ∈ R^{r}` — merged central latent scale (`l = l_u ⊙ l_v`,
//!   pre-merged offline during conversion),
//! * `U_b ∈ {±1}^{d_out × r}` — stored as `d_out` bit-packed rows,
//! * `h ∈ R^{d_out}` — output row scale vector.
//!
//! The dense `d_out × d_in` matrix is **never materialized**.
//!
//! ## Bit-packing convention (non-negotiable)
//!
//! * **LSB-first within every `u8` word**: logical bit `k` lives in byte
//!   `k >> 3` at bit position `k & 7`, and is extracted as
//!   `(word >> k) & 1`. Extraction always uses a right shift — *never* a
//!   left shift, guarding against the upstream convention bug
//!   (SamsungLabs/LittleBit issue #21).
//! * **Sign mapping**: `bit == 1 → +1.0`, `bit == 0 → −1.0`.
//!
//! ## SIMD alignment padding
//!
//! Latent rank `r` (and `d_in`) are padded up to the next multiple of 64:
//! `r_padded = (r + 63) & !63`. Padded entries of `l` are exactly `0.0`,
//! padded bits of `U_b`/`V_b` and padded entries of `g` are zero, so
//! padding contributes strictly zero to the output while eliminating
//! scalar tail loops in the SIMD kernels.

// Bit-position arithmetic pervades this crate: loops over "bit k" are
// deliberate, positional, and clearer than iterator forms.
#![allow(clippy::needless_range_loop)]

pub mod bitmatrix;
pub mod bitpacking;
pub mod dtype;
pub mod fp;
pub mod layer;
pub mod lutorder;
pub mod mmap;
pub mod pool;
pub mod scalevec;
pub mod tensor_view;
pub mod testutil;

pub use bitmatrix::{BitMatrix, BitMatrixView};
pub use bitpacking::{
    bit_to_sign_f32, bit_to_sign_i8, bits_to_bytes, extract_bit, pad_to_64, sign_to_bit,
    unpack_signs_row, BIT_MASK,
};
pub use dtype::{DType, Q8_0_BLOCK, Q8_0_BLOCK_BYTES};
pub use fp::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits};
pub use layer::{
    LittleBitLayer, LittleBitLayerView, LittleBitPath, LittleBitPathView, PathSpec,
};
pub use lutorder::{repack_lut_order, LutOrderMatrix, LutOrderMatrixView};
pub use mmap::MmapBytes;
pub use pool::Pool;
pub use scalevec::{ScaleVec, ScaleVecView};
pub use tensor_view::TensorView;

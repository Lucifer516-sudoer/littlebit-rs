//! # littlebit-kernels
//!
//! Execution kernels for LittleBit / LittleBit-2 layers, in three tiers:
//!
//! * **Tier 1 — oracle** ([`scalar`]): plain-FP32 scalar `binary_gemv` /
//!   `binary_gemm` that unpack every bit one by one. Bit-exact reference for
//!   unit testing; never used in the hot path.
//! * **Tier 2 — fast decode** ([`lut`], [`portable`], [`avx2`], [`neon`]):
//!   T-MAC-style LUT-4 kernels. Activations are grouped into 4-element
//!   chunks; a 16-entry signed-sum table is built once per input vector
//!   ([`lut::build_lut4_f32`] / [`lut::build_lut4_i8`]); every 4-bit weight
//!   group then costs a single table lookup + add. The SIMD variants use
//!   `_mm256_shuffle_epi8` (AVX2) / `vqtbl1q_u8` (NEON) over the
//!   nibble-transposed layout ([`littlebit_core::LutOrderMatrixView`]), with
//!   int8-quantized LUTs plus per-group FP32 scales. Row parallelism via
//!   `rayon` with pre-allocated scratchpads — zero allocations in the decode
//!   loop.
//! * **Tier 3 — prefill & standard ops** ([`portable`] GEMM): prompt
//!   processing builds one LUT table set per token and streams all rows
//!   through it. Fused RMSNorm / RoPE / SwiGLU / softmax and `Q8_0`
//!   embedding matvecs land with the transformer graph in Phase 3.
//!
//! [`layer`] glues everything together: [`layer::eval_gemv`] /
//! [`layer::eval_gemm`] execute the full multi-path
//! `g → V_b^T → l → U_b → h` pipeline from a
//! [`littlebit_core::LittleBitLayer`].

// Kernels index by bit/chunk/group position by design: the loop index IS
// the coordinate in the packed layout.
#![allow(clippy::needless_range_loop)]

pub mod dispatch;
pub mod layer;
pub mod lut;
pub mod portable;
pub mod scalar;

#[cfg(target_arch = "x86_64")]
pub mod avx2;

#[cfg(target_arch = "aarch64")]
pub mod neon;

pub use dispatch::{avx2_available, detect_backend, Backend, Pool};
pub use layer::{eval_gemm, eval_gemv, EvalOpts, EvalScratch, PreparedLayer};
pub use lut::{build_lut4_f32, build_lut4_i8, CHUNKS_PER_GROUP};
pub use portable::{gemm_binary_lut4, gemv_binary_lut4};
pub use scalar::{gemm_binary_scalar, gemv_binary_scalar};

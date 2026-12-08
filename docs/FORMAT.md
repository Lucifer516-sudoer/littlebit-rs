# The `.lbit` v1 Container Format

This document is the normative specification of the on-disk format written by
`littlebit convert` and read (zero-copy, via `mmap`) by the engine. It is
byte-stable: format version 1 files remain readable by all future 1.x
readers, and unknown **metadata** keys are ignored on read — which is how the
optional embedded tokenizer was added without a version bump.

## 1. File layout

```text
offset  size                field
─────── ─────────────────── ─────────────────────────────────────────────
     0   4                  magic "LBIT"
     4   4                  format_version  u32 LE (== 1)
     8   8                  meta_len        u64 LE (JSON metadata bytes)
    16   4                  tensor_count    u32 LE
    20   4                  flags           u32 LE (reserved, must be 0)
    24   8                  data_begin      u64 LE (absolute, 64-aligned)
    32   meta_len            JSON metadata (UTF-8)
   ...                      tensor directory: tensor_count × 64-byte entries
   ...                      zero padding up to data_begin
data_begin …                tensor payloads, every offset 64-byte aligned
```

All integers are little-endian throughout. `data_begin` must equal
`align64(32 + meta_len + 64 · tensor_count)`; readers verify this strictly
(a mismatch means corruption, since the writer derives it the same way).
Bytes between the end of the directory and `data_begin`, and between a
tensor's stored end and the next 64-byte boundary, are zero padding.

## 2. Tensor directory entry (64 bytes)

```text
  0  u64  name_hash   FNV-1a 64 of the tensor name (corruption probe)
  8  u32  dtype code  (see §3)
 12  u32  ndims       1 or 2
 16  u64  offset      absolute, 64-byte aligned
 24  u64  nbytes      stored bytes (validated against dims)
 32  u64  n_elems     scalar count (stored bits for Bit1) — cross-check
 40  u64  dim0        rows (Bit1/F16/Q8 matrices) or length (1-D)
 48  u64  dim1        columns; 0 encodes a one-dimensional tensor
 56  u64  reserved    must be 0
```

Tensor **names live in the JSON metadata** (`"tensors"` array, directory
order); the per-entry `name_hash` is a checksum, not the identity — the
reader recomputes FNV-1a of the metadata name and requires agreement.
`nbytes` and `n_elems` are *derived* from (dtype, dim0, dim1) on both write
and read, so any divergence is rejected (see `stored_nbytes`).

## 3. Dtypes

| code | dtype | meaning |
|---:|---|---|
| 0 | `F32` | IEEE 754 float32 |
| 1 | `F16` | IEEE 754 float16 |
| 2 | `BF16` | bfloat16 |
| 3 | `Q8_0` | block-quantized int8 (§5) |
| 4 | `BIT1` | packed ±1 signs (§4) |

Model weights use `F16` (scales `h`/`g`, norms, dense embeddings/`lm_head`),
`F32` (the merged central scale `l`), `BIT1` (the binary factors `U_b`, `V_b`)
and `Q8_0` (optional `embed_tokens` / `lm_head`).

## 4. `Bit1` — LSB-first sign packing

A `BIT1` tensor is a 2-D `dim0 × dim1` matrix of ±1 signs packed **8 signs
per byte, least-significant-bit first**:

* bit `k` of a packed word is `(word >> k) & 1` — **never** `(word << k)`;
* `1` bit encodes `+1.0`, `0` bit encodes `−1.0`;
* `dim1` (the rank axis) must be a positive multiple of **64**, so the row
  stride is exactly `dim1 / 8` bytes and every row starts u64-aligned;
* `nbytes == dim0 · dim1 / 8`, `n_elems == dim0 · dim1` (bits, *including*
  padding bits).

This convention is invariant across the whole engine — scalar oracle,
LUT-4 kernels, converter and packer tests. (It is the exact class of bug
that SamsungLabs/LittleBit issue #21 hit; the round-trip guard
`pack_and_verify` enforces 100% sign agreement on every packed tensor
before bytes reach disk.) Real LittleBit checkpoints additionally arrive
with I32-packed sign words (32 bits per `i32` element, same LSB-first
order); the converter accepts and re-emits both as canonical `BIT1`.

## 5. `Q8_0` — 32-value blocks

`Q8_0` quantizes along the last (contiguous) dimension in blocks of 32
values. Each block stores:

```text
  2 bytes   FP16 scale  s        (little-endian)
 32 bytes   int8 quants q[0..32] (row-major within the block)
```

Dequantized value: `s · q[j]`, `j = 0..31`. The number of blocks is
`ceil(n_values / 32)` along the last axis — a tail shorter than 32 occupies
a full block; `nbytes == n_blocks · 34`.

## 6. JSON metadata schema

```jsonc
{
  "format": "lbit",                    // literal
  "arch": "llama3",                    // "llama2" | "llama3" | "qwen3"
  "hidden_size": 4096,
  "num_hidden_layers": 32,
  "intermediate_size": 14336,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,            // GQA
  "head_dim": 0,                       // 0 = hidden_size / heads
  "vocab_size": 128256,
  "max_position_embeddings": 8192,
  "rope_theta": 500000.0,
  "rms_norm_eps": 1e-05,
  "tie_word_embeddings": false,
  "qk_norm": false,                    // Qwen3 per-head q/k RMSNorm
  "embed_dtype": "F16",                // "F16" | "Q8_0"
  "head_dtype": "F16",                 // "F16" | "Q8_0"
  "littlebit": {
    "num_paths": 2,                    // P (standard: 2 = pri + res)
    "path_names": ["pri", "res"],
    "layers": {                         // per quantized projection:
      "model.layers.0.self_attn.q_proj": {
        "d_in": 4096, "d_out": 4096,
        "ranks": [256, 128]            // logical rank per path
      }
    }
  },
  // ---- optional, single-file distribution (omitted when absent) ----
  "tokenizer_json": "{ ...verbatim tokenizer.json text... }",
  "tokenizer_eos_token": "<|eot_id|>",
  "tensors": [ "model.embed_tokens.weight", "...", ]   // directory order
}
```

Unknown keys are ignored on read; that is the compatibility rule for 1.x.
The optional `tokenizer_json` blob is the raw `tokenizer.json` found in the
checkpoint directory at convert time, stored verbatim (validated to parse as
JSON before embedding); `tokenizer_eos_token` is the `eos_token` content from
the sibling `tokenizer_config.json`. `littlebit run` / `ppl` / `chat` load
the embedded tokenizer automatically when `--tokenizer` is omitted.

## 7. LittleBit tensor naming

Each quantized projection `…{q,k,v,o,gate,up,down}_proj` contributes, per
path `p ∈ 0..P`:

| tensor name (directory form) | dtype | logical shape |
|---|---|---|
| `{prefix}.h.{p}`   | F16  | `d_out` |
| `{prefix}.U_b.{p}` | BIT1 | `d_out × r_pad` (row-major, packed) |
| `{prefix}.l.{p}`   | F32  | `r_pad` (merged `l = l_u ⊙ l_v`, zero-padded tail) |
| `{prefix}.V_b.{p}` | BIT1 | `r_pad × d_in_pad` (**stored transposed**) |
| `{prefix}.g.{p}`   | F16  | `d_in_pad` |

Rank and width axes are padded to multiples of 64; padding entries are exact
zeros (`l[r..r_pad] = 0`), which is what keeps the forward pass
bit-equivalent to the unpadded shapes. The reconstruction the engine
evaluates (never materializing `Ŵ`) is:

```
Ŵ = Σ_p diag(h_p) · U_b_p · diag(l_p) · V_b_pᵀ · diag(g_p)
```

Non-quantized tensors (`input_layernorm.weight`,
`post_attention_layernorm.weight`, `self_attn.{q,k}_norm.weight`,
`model.norm.weight`, `model.embed_tokens.weight`, `lm_head.weight`) are
stored dense under their HuggingFace names.

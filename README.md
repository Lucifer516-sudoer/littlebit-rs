# littlebit-rs

A clean-room, low-dependency, **llama.cpp-inspired Rust inference engine** for
sub-1-bit quantized LLMs:

* **LittleBit** — *"LittleBit: Ultra Low-Bit Quantization via Latent
  Factorization"* (NeurIPS 2025, arXiv:2506.13771)
* **LittleBit-2** — *"Maximizing the Spectral Energy Gain in Sub-1-Bit LLMs via
  Latent Geometry Alignment"* (ICML 2026, arXiv:2603.00042)

One engine serves both papers: LittleBit-2's **Joint-ITQ** rotation is an
**offline-only** initialization step (§2.2) — the rotated factors are what
checkpoints store, so inference is identical for both architectures. The
[`scripts/verify_oracle.py`](scripts/verify_oracle.py) oracle initializes
checkpoints with the paper's Joint-ITQ (Listing 2) and cross-checks the engine
against an independent float32 PyTorch reference.

```
littlebit convert --input <hf_dir> --output model.lbit --embed-q8
littlebit run     -m model.lbit -p "your prompt" --temp 0.7 --top-k 40 \
                  --top-p 0.95 --threads 8
littlebit chat    -m model.lbit --system "You are helpful." --temp 0.7
littlebit bench   -m model.lbit --prompt-len 128 --gen-len 128
littlebit ppl     -m model.lbit --file wikitext.txt
littlebit info    -m model.lbit
```

**Single-file `.lbit`**: when the checkpoint directory contains a
`tokenizer.json`, `convert` embeds it into the `.lbit` metadata (backward-
compatible). `run` / `ppl` / `chat` auto-load the embedded tokenizer whenever
`--tokenizer` is omitted — one file, one flag (`-m`), full inference. The
on-disk format is specified in [`docs/FORMAT.md`](docs/FORMAT.md).

## The math (arXiv:2603.00042 §3, Eq. 1)

Every linear layer is stored as a **residual tri-scale factorization** over
binary paths (standard LittleBit-2 uses `P = 2`, `pri` + `res`):

```
Ŵ = Σ_{p=1..P}  diag(h^(p)) · U_b^(p) · diag(l^(p)) · (V_b^(p))^T · diag(g^(p))
```

| tensor | shape | stored as |
|---|---|---|
| `h` | `d_out` | FP16 scale vector |
| `U_b` | `d_out × r` | **bit-packed ±1** (LSB-first) |
| `l` | `r` | **FP32** (merged `l = l_u ⊙ l_v`) |
| `V_b` | `d_in × r` | **bit-packed ±1** (LSB-first, stored transposed) |
| `g` | `d_in` | FP16 scale vector |

The forward pass is strictly right-to-left — Ŵ is **never materialized**:

```
x ⊙ g → V_b^T·(·) → ⊙l → U_b·(·) → ⊙h → Σ_p (accumulate)
```

Storage contract: rank and width padded to multiples of 64
(`l[r..r_padded] = 0`), LSB-first bit packing — bit `k` of a word is
`(word >> k) & 1`, bit 1 → `+1.0`, bit 0 → `−1.0` — with the issue #21
regression guard (`pack_and_verify`) enforcing 100% round-trip sign
agreement on every packed tensor. `embed_tokens` / `lm_head` are dense FP16
or **Q8_0** (32-value blocks: FP16 scale + 32×i8), critical at 0.1–0.55 bpp.

## Architecture

```
crates/
  littlebit-core      types, LSB-first bit-packing + tests, LittleBitLayerView,
                      zero-copy mmap, LutOrderMatrix, EvalScratch support types
  littlebit-kernels   tiered GEMV/GEMM: scalar FP32 oracle → LUT-4 decode
                      (portable FP32) → AVX2 pshufb / NEON vqtbl1q_u8 INT8-LUT,
                      runtime CPU dispatch, rayon row parallelism
  littlebit-format    .lbit v1 (mmap, 64-B-aligned tensor directory),
                      HuggingFace safetensors → .lbit converter
                      (SamsungLabs U/V + U_R/V_R aliases, I32-packed signs,
                      l_u/l_v merge), Q8_0 blocks
  littlebit-models    Llama-2/3 + Qwen3 (dense) graphs: RMSNorm, per-head
                      QK-Norm, RoPE (rotate_half, configurable theta), GQA,
                      pre-allocated contiguous KV cache (F32/F16), SwiGLU,
                      samplers (greedy / temperature / top-k / top-p,
                      splitmix64-seeded), zero-alloc decode hot path
  littlebit-cli       llama.cpp-style front end + zero-dependency HF
                      tokenizer.json loader (byte-level BPE: Llama-3 / Qwen3),
                      interactive multi-turn `chat` (arch-aware templates,
                      warm KV cache)
```

Execution tiers (auto-detected at runtime):

| tier | kernel | role |
|---|---|---|
| scalar-oracle | plain FP32 bit-by-bit | bit-exact reference, tests only |
| lut4-portable | 4-bit chunk → 16-entry FP32 LUT | any CPU |
| lut4-avx2 | `_mm256_shuffle_epi8` INT8 LUT | x86-64 + AVX2 |
| lut4-neon | `vqtbl1q_u8` INT8 LUT | aarch64 |

LUT-4 activation chunks build a 16-entry signed-sum table once per input
vector; every 4-bit weight group then costs one table lookup + add. Row
parallelism via rayon with pre-allocated scratch — **zero allocations in the
decode loop** (proven by a pointer-stability test in `littlebit-models`).

## Verification

Four layers of parity, all wired into `cargo test --workspace --all-features`:

1. **Kernel vs oracle**: every SIMD kernel is checked bit-exact / within
   tolerance against the scalar oracle; the LSB-first invariant has a
   dedicated regression test (the SamsungLabs issue #21 class).
2. **Format round-trip**: `.lbit` write → mmap open → values equal the source
   safetensors; converter name-resolution covers every naming variant
   (`U`/`V`/`U_R`/`V_R` aliases, I32-packed 32-bit words, `l_u`/`l_v` vs
   merged `l`).
3. **Model graph**: synthetic 2-layer Llama-3 and Qwen3 (with QK-Norm)
   `.lbit` models are built in memory, mmap'd, run through multi-token
   prefill + autoregressive decode, and compared against a dense FP32
   reference that materializes `Ŵ = Σ diag(h)·U_b·diag(l)·V_b^T·diag(g)`
   explicitly — `< 1e-3` (scalar / portable) and `< 2e-2` (AVX2 INT8-LUT).
4. **End-to-end Python oracle** (`scripts/verify_oracle.py`): builds tiny
   Llama-3 **and** Qwen3 LittleBit-2 checkpoints with the paper's Joint-ITQ
   initialization (Listing 2), writes HuggingFace `safetensors` +
   `config.json` + `tokenizer.json`, computes float32 PyTorch reference
   logits, then runs `littlebit convert` + `littlebit run` + `littlebit ppl`
   + `littlebit chat` and asserts logits parity, exact token ids vs the HF
   `tokenizers` lib, and exact greedy argmax — **with the tokenizer loaded
   from the `.lbit` file itself** (embedded at convert time).

The CLI integration tests additionally spawn the real `littlebit` binary for
every subcommand — including a scripted multi-turn `chat` session with
`/reset` and `/exit` — plus streaming generation, logits dumps
(`--logits-out`), benchmarking, and deterministic perplexity.

CI (`.github/workflows/ci.yml`) runs the full test suite, clippy and the
Python oracle on both `ubuntu-latest` (x86_64, exercises the AVX2 INT8-LUT
backend) and `macos-latest` (aarch64, exercises the NEON backend).

## Build & run

```bash
cargo build --release --workspace            # all crates
cargo test --workspace --all-features       # 14 test suites
cargo run --release -p littlebit-kernels --example throughput

# python oracle (torch + numpy + tokenizers + safetensors):
python3 scripts/verify_oracle.py             # PASS both architectures
```

Workspace layout is a standard Cargo workspace; only external dependency is
`rayon` (parallel feature, default-on for `littlebit-kernels` /
`littlebit-format`). Everything else — JSON, safetensors, mmap, bit-packing,
FP16, BPE tokenizer, argument parsing — is implemented in-tree.

## Measured throughput

`cargo run --release -p littlebit-kernels --example throughput`
(layer 4096×4096, rank 256, P = 2 `pri`+`res`, AVX2 host, 2 threads):

| backend | µs/token | tok/s | vs scalar |
|---|---|---|---|
| scalar-oracle | 18 821.7 | 53 | 1.0x |
| lut4-portable | 680.3 | 1 470 | 27.7x |
| **lut4-avx2** | **245.9** | **4 067** | **76.5x** |

Effective footprint: 0.282 bits/param — 56.7× smaller than the dense FP16
equivalent of the same layer.

## License

MIT OR Apache-2.0.

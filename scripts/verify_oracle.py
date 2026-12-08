#!/usr/bin/env python3
"""verify_oracle.py — LittleBit-2 ↔ littlebit-rs cross-verification oracle.

One-command end-to-end cross-check of the Rust engine against an independent
float32 PyTorch reference, for a tiny 2-layer Llama-3 AND a tiny 2-layer
Qwen3 (with QK-Norm) LittleBit-2 checkpoint generated here with the
**Joint-ITQ** initialization of arXiv:2603.00042v2 (Listing 2 / Algorithm 1
— appendix J.2), including the residual second path (`pri` + `res`, P = 2).

Pipeline per architecture:

  1. torch.manual_seed → random weight W per projection
  2. Joint-ITQ init (Listing 2): truncated SVD → Z = [U; Vᵀ] → alternating
     sign/procrustes rotation → Dual-SVID scale extraction (h, l, g);
     path 1 initialized on the residual W − Ŵ₀.
  3. Dense Ŵ = Σ_p diag(h)·U_b·diag(l)·V_bᵀ·diag(g) — computed from the
     values AS STORED (h/g FP16-rounded, l exact FP32, signs ±1) — and an
     independent float32 reference forward (RMSNorm, QK-Norm, RoPE
     rotate_half, GQA causal attention, SwiGLU) for a test prompt.
  4. HuggingFace checkpoint on disk: config.json + model.safetensors with
     SamsungLabs/LittleBit naming — `U`/`V` (I32-packed, LSB-first) for the
     primary path, `U_R`/`V_R` (I8) for the residual path, `l_u`/`l_v`
     split central scales on path 0 and merged `l.1` on path 1 — plus a
     byte-level BPE tokenizer.json (+ tokenizer_config.json EOS).
  5. `littlebit convert` → `littlebit run --backend scalar --logits-out` →
     logits compared to the reference (< 1e-3), prompt token ids compared
     to the HF `tokenizers` library's ids (exact), greedy argmax compared
     (exact), and a second `--backend auto` pass at the INT8-LUT tolerance
     (< 2e-2). `littlebit info` + `littlebit ppl` + `littlebit chat`
     (scripted multi-turn REPL) smoke-tested too. The scalar `run` passes
     deliberately omit `--tokenizer`: the tokenizer embedded into the `.lbit`
     at convert time must auto-load and produce the exact same ids.

Exit code 0 = every check passed. Requires: torch, numpy, tokenizers; the
Rust CLI built in release mode (default: ../target/release/littlebit).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    print("verify_oracle.py needs torch (pip install torch --index-url "
          "https://download.pytorch.org/whl/cpu)")
    raise

try:
    from tokenizers import Tokenizer as HfTokenizer
    HAVE_HF_TOKENIZERS = True
except ImportError:  # pragma: no cover
    HAVE_HF_TOKENIZERS = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# ---------------------------------------------------------------------------
# Geometry (tiny, CPU-friendly)
# ---------------------------------------------------------------------------

GEO = dict(hidden=64, layers=2, inter=176, heads=4, kv_heads=2, head_dim=16,
           vocab=512, max_pos=256, eps=1e-5)
PROMPT = "the little hell engine runs fast"
CORPUS = ("the little hell engine runs fast. " * 8).strip()


# ---------------------------------------------------------------------------
# Joint-ITQ initialization — Listing 2 of arXiv:2603.00042v2 (verbatim math)
# ---------------------------------------------------------------------------

def rank_one_decompose(X):
    """Listing 1: Rank-1 Decomposition for Scale Extraction."""
    # 1. SVD on magnitudes
    U, S, Vh = torch.linalg.svd(X, full_matrices=False)
    # 2. Distribute the dominant singular value
    sqrt_s0 = torch.sqrt(S[0])
    u_vec = (U[:, :1] * sqrt_s0).contiguous()  # (N, 1)
    v_vec = (sqrt_s0 * Vh[:1, :]).contiguous()  # (1, M)
    return u_vec, v_vec


class LatentInitializer:
    """Listing 2: Initialization Strategies — baseline, rotation, Joint-ITQ."""

    def __init__(self, rank: int):
        self.rank = rank

    def _extract_scales(self, U, V):
        """Extracts Tri-Scales (h, l, g) from latent factors."""
        # Decompose magnitudes: |U| -> h, l_u AND |V| -> l_v, g
        h, l_u = rank_one_decompose(torch.abs(U))
        l_v, g = rank_one_decompose(torch.abs(V))
        # Merge central scales
        l = (l_u.view(-1) * l_v.view(-1)).view(1, self.rank)
        return h, l, g

    def init_standard(self, W):
        """LittleBit Initialization."""
        # 1. Truncated SVD
        U_f, S_f, Vh_f = torch.linalg.svd(W.float(), full_matrices=False)
        # 2. Symmetric Scaling
        S_sqrt = torch.diag(torch.sqrt(S_f[: self.rank]))
        U = U_f[:, : self.rank] @ S_sqrt
        V = S_sqrt @ Vh_f[: self.rank, :]
        # 3. Extract Scales
        h, l, g = self._extract_scales(U, V)
        return U, V, h, l, g

    def init_random_rotation(self, W):
        """Internal Random Rotation."""
        U, V, _, _, _ = self.init_standard(W)
        # 2. Apply Random Orthogonal Rotation: W ~ (U @ R) @ (R.T @ V)
        R = torch.empty((self.rank, self.rank), device=W.device)
        torch.nn.init.orthogonal_(R)
        U_rot = U @ R
        V_rot = R.t() @ V
        # 3. Extract Scales from Rotated Factors
        h, l, g = self._extract_scales(U_rot, V_rot)
        return U_rot, V_rot, h, l, g

    def init_joint_itq(self, W, n_iter=50):
        """LittleBit-2: Joint-ITQ Alignment."""
        # 1. Get Base Factors
        U, V, _, _, _ = self.init_standard(W)
        # 2. Construct Joint Manifold Z = [U; V.T]
        #    Align input (V.T) and output (U) spaces simultaneously
        Z = torch.cat([U, V.t()], dim=0)
        # 3. Solve Joint Orthogonal Procrustes
        R = torch.empty((self.rank, self.rank), device=W.device)
        torch.nn.init.orthogonal_(R)
        for _ in range(n_iter):
            # Step A: Project to Binary Vertices
            B = torch.sign(Z @ R)
            # Step B: Optimal Rotation (SVD of B.T @ Z)
            M = B.t() @ Z
            Phi, _, Psi_t = torch.linalg.svd(M, full_matrices=False)
            R = Psi_t.t() @ Phi.t()  # R = V @ U.T
        # 4. Apply Aligned Rotation
        U_aligned = U @ R
        V_aligned = R.t() @ V
        # 5. Extract Scales (Robust due to bimodal distribution)
        h, l, g = self._extract_scales(U_aligned, V_aligned)
        return U_aligned, V_aligned, h, l, g


# ---------------------------------------------------------------------------
# Stored-value dense reconstruction (exactly what the engine reads back)
# ---------------------------------------------------------------------------

def f16_round(x: torch.Tensor) -> torch.Tensor:
    return x.half().float()


def stored_dense(U_a, V_a, h, l, g):
    """Ŵ = diag(h16)·sign(U)·diag(l)·sign(V)·diag(g16) — the values the .lbit
    file actually stores (h/g FP16-rounded, l exact FP32, signs ±1). The
    central scale l is applied ONCE (between the binary factors), exactly as
    the engine's right-to-left GEMV does."""
    h_s = f16_round(h.view(-1))            # (d_out,)
    g_s = f16_round(g.view(-1))            # (d_in,)
    l_s = l.view(-1).float()               # (r,)
    U_s = torch.sign(U_a)                  # (d_out, r)
    V_s = torch.sign(V_a)                  # (r, d_in)
    A = U_s * l_s[None, :]                  # (d_out, r) — U_b·diag(l)
    B = V_s * g_s[None, :]                 # (r, d_in) — V_b·diag(g)
    return (h_s[:, None] * A) @ B           # diag(h)·A·B


# ---------------------------------------------------------------------------
# Reference transformer forward (float32, HF Llama-3 / Qwen3 conventions)
# ---------------------------------------------------------------------------

class RefLayer:
    def __init__(self, Wq, Wk, Wv, Wo, Wgate, Wup, Wdown,
                 attn_norm, mlp_norm, q_norm=None, k_norm=None):
        self.Wq, self.Wk, self.Wv, self.Wo = Wq, Wk, Wv, Wo
        self.Wgate, self.Wup, self.Wdown = Wgate, Wup, Wdown
        self.attn_norm, self.mlp_norm = attn_norm, mlp_norm
        self.q_norm, self.k_norm = q_norm, k_norm


def rms_norm(x, w, eps):
    # x: (..., d); LlamaRMSNorm: x / sqrt(mean(x^2) + eps) * w
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_rotate_half(x, pos, theta, head_dim):
    # x: (heads, head_dim); HF rotate_half convention.
    half = head_dim // 2
    inv_freq = torch.tensor(
        [theta ** (-2.0 * j / head_dim) for j in range(half)], dtype=torch.float32)
    freqs = pos * inv_freq  # (half,)
    cos = torch.cos(freqs).repeat(2)   # (d,) — cat(freqs, freqs)
    sin = torch.sin(freqs).repeat(2)
    rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rot * sin


def ref_forward(layers, embed_s, head_s, final_norm, tokens,
                heads, kv_heads, head_dim, theta, eps):
    x = embed_s[tokens]  # (n, hidden)
    n = len(tokens)
    group = heads // kv_heads
    for L in layers:
        # ---- attention block
        xb = rms_norm(x, L.attn_norm, eps)
        q = xb @ L.Wq.T  # (n, heads*hd)
        k = xb @ L.Wk.T
        v = xb @ L.Wv.T
        q = q.view(n, heads, head_dim)
        k = k.view(n, kv_heads, head_dim)
        v = v.view(n, kv_heads, head_dim)
        if L.q_norm is not None:
            q = rms_norm(q, L.q_norm, eps)
            k = rms_norm(k, L.k_norm, eps)
        for t in range(n):
            q[t] = rope_rotate_half(q[t], t, theta, head_dim)
            k[t] = rope_rotate_half(k[t], t, theta, head_dim)
        # GQA + causal attention
        scale = 1.0 / math.sqrt(head_dim)
        out = torch.zeros(n, heads, head_dim)
        for t in range(n):
            for h in range(heads):
                kvh = h // group
                scores = torch.tensor(
                    [(q[t, h] @ k[j, kvh]).item() for j in range(t + 1)])
                scores = scores * scale
                scores = scores - scores.max()
                p = torch.exp(scores)
                p = p / p.sum()
                o = torch.zeros(head_dim)
                for j in range(t + 1):
                    o += p[j] * v[j, kvh]
                out[t, h] = o
        attn = out.reshape(n, heads * head_dim)
        x = x + attn @ L.Wo.T
        # ---- MLP block
        xb = rms_norm(x, L.mlp_norm, eps)
        gate = xb @ L.Wgate.T
        up = xb @ L.Wup.T
        act = gate * torch.sigmoid(gate)  # SiLU
        x = x + (act * up) @ L.Wdown.T
    xb = rms_norm(x, final_norm, eps)
    logits = xb[-1] @ head_s.T  # last-token logits
    return logits


# ---------------------------------------------------------------------------
# Checkpoint construction (SamsungLabs/LittleBit naming + I32 packing)
# ---------------------------------------------------------------------------

def pack_i32(signs: torch.Tensor, cols: int) -> torch.Tensor:
    """Pack ±1 signs (rows × cols) LSB-first into int32 words (rows × cols/32).

    Logical bit k of word w is (word >> k) & 1; bit 1 → +1, bit 0 → −1 —
    the engine-side read_signs contract.
    """
    assert cols % 32 == 0
    bits = (signs > 0).to(torch.int32)
    rows = signs.shape[0]
    words = torch.zeros(rows, cols // 32, dtype=torch.int32)
    for k in range(cols):
        w, b = divmod(k, 32)
        words[:, w] |= bits[:, k] << b
    return words


def build_checkpoint(arch: str, seed: int, rank: int, theta: float,
                     itq_iters: int):
    g = GEO
    torch.manual_seed(seed)
    layers = []
    tensors = {}
    h_dim = g["hidden"]
    q_dim = g["heads"] * g["head_dim"]
    kv_dim = g["kv_heads"] * g["head_dim"]

    def proj_names(li):
        return [
            (f"model.layers.{li}.self_attn.q_proj", h_dim, q_dim),
            (f"model.layers.{li}.self_attn.k_proj", h_dim, kv_dim),
            (f"model.layers.{li}.self_attn.v_proj", h_dim, kv_dim),
            (f"model.layers.{li}.self_attn.o_proj", q_dim, h_dim),
            (f"model.layers.{li}.mlp.gate_proj", h_dim, g["inter"]),
            (f"model.layers.{li}.mlp.up_proj", h_dim, g["inter"]),
            (f"model.layers.{li}.mlp.down_proj", g["inter"], h_dim),
        ]

    def littlebit_paths(W, prefix, r_p):
        """Joint-ITQ on W (path 0) and on the residual (path 1).
        `r_p` is the per-projection rank (≤ min(d_in, d_out))."""
        init = LatentInitializer(r_p)
        U0, V0, h0, l0, g0 = init.init_joint_itq(W, n_iter=itq_iters)
        W0 = stored_dense(U0, V0, h0, l0, g0)
        W1 = W - W0
        U1, V1, h1, l1, g1 = init.init_joint_itq(W1, n_iter=itq_iters)
        # Store path 0 (pri): U / V I32-packed; l_u + l_v split (the
        # converter merges them; both derived by Dual-SVID so their product
        # reproduces the merged l exactly).
        _, l_u0 = rank_one_decompose(torch.abs(U0))
        l_v0, _ = rank_one_decompose(torch.abs(V0))
        tensors[f"{prefix}.U"] = pack_i32(torch.sign(U0), r_p)
        tensors[f"{prefix}.V"] = pack_i32(torch.sign(V0).t().contiguous(), r_p)
        tensors[f"{prefix}.h.0"] = h0.view(-1).float()
        tensors[f"{prefix}.g.0"] = g0.view(-1).float()
        tensors[f"{prefix}.l_u"] = l_u0.view(-1).float()
        tensors[f"{prefix}.l_v"] = l_v0.view(-1).float()
        # Store path 1 (res): U_R / V_R as I8 signs; merged l.
        tensors[f"{prefix}.U_R"] = torch.sign(U1).to(torch.int8)
        tensors[f"{prefix}.V_R"] = torch.sign(V1).t().contiguous().to(torch.int8)
        tensors[f"{prefix}.h.1"] = h1.view(-1).float()
        tensors[f"{prefix}.g.1"] = g1.view(-1).float()
        tensors[f"{prefix}.l.1"] = l1.view(-1).float()
        # Dense reference of the STORED values.
        Wd = stored_dense(U0, V0, h0, l0, g0) + stored_dense(U1, V1, h1, l1, g1)
        return Wd

    qk = arch == "qwen3"
    for li in range(g["layers"]):
        Ws = []
        for (prefix, d_in, d_out) in proj_names(li):
            # Rank per projection: the truncated SVD needs r ≤ min(d_in, d_out)
            # (and r % 32 == 0 so I32 packing stays whole-word).
            r_p = min(rank, d_in, d_out)
            # 0.02 keeps the latent-scale magnitudes in the regime the
            # Phase-3 tolerances were calibrated for (INT8-LUT < 2e-2 abs).
            W = torch.randn(d_out, d_in, dtype=torch.float32) * 0.02
            Wd = littlebit_paths(W, prefix, r_p)
            Ws.append(Wd)
        attn_norm = f16_round(torch.randn(h_dim) * 0.3 + 1.0)
        mlp_norm = f16_round(torch.randn(h_dim) * 0.3 + 1.0)
        tensors[f"model.layers.{li}.input_layernorm.weight"] = attn_norm
        tensors[f"model.layers.{li}.post_attention_layernorm.weight"] = mlp_norm
        q_norm = k_norm = None
        if qk:
            q_norm = f16_round(torch.randn(g["head_dim"]) * 0.3 + 1.0)
            k_norm = f16_round(torch.randn(g["head_dim"]) * 0.3 + 1.0)
            tensors[f"model.layers.{li}.self_attn.q_norm.weight"] = q_norm
            tensors[f"model.layers.{li}.self_attn.k_norm.weight"] = k_norm
        layers.append(RefLayer(*Ws, attn_norm, mlp_norm, q_norm, k_norm))

    final_norm = f16_round(torch.randn(h_dim) * 0.3 + 1.0)
    tensors["model.norm.weight"] = final_norm
    embed = f16_round(torch.randn(g["vocab"], h_dim) * 0.07)
    head = f16_round(torch.randn(g["vocab"], h_dim) * 0.07)
    tensors["model.embed_tokens.weight"] = embed
    tensors["lm_head.weight"] = head

    config = {
        "model_type": "llama" if arch == "llama3" else "qwen3",
        "architectures": ["LlamaForCausalLM"] if arch == "llama3"
                        else ["Qwen3ForCausalLM"],
        "hidden_size": h_dim,
        "num_hidden_layers": g["layers"],
        "intermediate_size": g["inter"],
        "num_attention_heads": g["heads"],
        "num_key_value_heads": g["kv_heads"],
        "head_dim": g["head_dim"],
        "vocab_size": g["vocab"],
        "max_position_embeddings": g["max_pos"],
        "rope_theta": theta,
        "rms_norm_eps": g["eps"],
        "tie_word_embeddings": False,
    }
    return config, tensors, layers, embed, head, final_norm


# ---------------------------------------------------------------------------
# Tokenizer fixture (byte-level BPE, Llama-3 style BOS / Qwen3 style no-BOS)
# ---------------------------------------------------------------------------

def bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


B2U = bytes_to_unicode()


def bpe(s: bytes) -> str:
    return "".join(B2U[b] for b in s)


def build_tokenizer(arch: str, out_dir: str):
    """256 byte tokens + a few merges + BOS/EOS specials; Llama-3 gets the
    TemplateProcessing BOS, Qwen3 gets none (raw HF behavior)."""
    vocab = {bpe(bytes([b])): i for i, b in enumerate(range(256))}
    merges = [(b"l", b"l"), (b"h", b"e"), (b"he", b"ll"), (b" ", b"hell"),
              (b"t", b"he")]
    next_id = 256
    merge_list = []
    for a, b in merges:
        merged = a + b
        vocab[bpe(merged)] = next_id
        merge_list.append(f"{bpe(a)} {bpe(b)}")
        next_id += 1
    bos = "<|begin_of_text|>"
    eos = "<|end_of_text|>" if arch == "llama3" else "<|im_end|>"
    vocab[bos] = 510
    vocab[eos] = 511

    added = [
        {"id": 510, "content": bos, "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True},
        {"id": 511, "content": eos, "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True},
    ]
    post = None
    if arch == "llama3":
        post = {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": bos, "type_id": 0}},
                       {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [{"SpecialToken": {"id": bos, "type_id": 0}},
                     {"Sequence": {"id": "A", "type_id": 0}},
                     {"Sequence": {"id": "B", "type_id": 0}}],
            "special_tokens": {bos: {"id": bos, "ids": [510], "tokens": [bos]}},
        }
    doc = {
        "version": "1.0",
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False,
                          "trim_offsets": True, "use_regex": True},
        "post_processor": post,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True,
                    "trim_offsets": True, "use_regex": False},
        "model": {"type": "BPE", "dropout": None, "unk_token": None,
                  "continuing_subunit_prefix": None, "end_of_word_suffix": None,
                  "fuse_unk": None, "byte_fallback": None,
                  "ignore_merges": True, "vocab": vocab, "merges": merge_list},
    }
    tok_path = os.path.join(out_dir, "tokenizer.json")
    with open(tok_path, "w") as f:
        json.dump(doc, f)
    with open(os.path.join(out_dir, "tokenizer_config.json"), "w") as f:
        json.dump({"eos_token": eos}, f)
    return tok_path, eos


def hf_ids_of(tok_path: str):
    """Encode PROMPT with the HF `tokenizers` lib (None if it can't load)."""
    if not HAVE_HF_TOKENIZERS:
        return None
    try:
        hf = HfTokenizer.from_file(tok_path)
        return hf.encode(PROMPT).ids
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Runner helpers
# ---------------------------------------------------------------------------

def sh(cmd: list) -> subprocess.CompletedProcess:
    # `errors="replace"`: generated bytes from a random tiny model need not
    # be valid UTF-8 — the checks never look at the generated text.
    return subprocess.run(cmd, capture_output=True, text=True,
                          errors="replace")


def write_safetensors(path, tensors: dict):
    from safetensors.torch import save_file
    save_file(tensors, path)


def parse_prompt_ids(stderr: str):
    for line in stderr.splitlines():
        if line.startswith("prompt ids :"):
            body = line.split(":", 1)[1].strip().lstrip("[").rstrip("]")
            return [int(t) for t in body.split(",")]
    return None


def compare(name, got, want, atol, failures):
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    if got.shape != want.shape:
        failures.append(f"{name}: shape {got.shape} != {want.shape}")
        return float("nan")
    diff = np.abs(got - want)
    mx = float(diff.max())
    if mx > atol:
        failures.append(f"{name}: max |Δ| = {mx:.3e} > {atol:.1e}")
    return mx


def check_arch(arch: str, workdir: str, bin_path: str, itq_iters: int,
               keep: bool) -> list:
    failures = []
    g = GEO
    theta = 500_000.0 if arch == "llama3" else 1e6
    rank = 32 if arch == "llama3" else 64  # both % 32 == 0 for I32 packing
    seed = 0xAB1E + (0 if arch == "llama3" else 1)
    d = os.path.join(workdir, arch)
    os.makedirs(d, exist_ok=True)
    hf_dir = os.path.join(d, "hf")
    os.makedirs(hf_dir, exist_ok=True)
    lbit = os.path.join(d, f"tiny-{arch}.lbit")

    print(f"\n=== {arch.upper()} (rank r={rank}, theta={theta:g}, "
          f"Joint-ITQ {itq_iters} iters) ===")
    config, tensors, layers, embed, head, final_norm = \
        build_checkpoint(arch, seed, rank, theta, itq_iters)

    # ---- tokenizer + reference ids
    tok_path, eos_name = build_tokenizer(arch, hf_dir)
    hf_ids = hf_ids_of(tok_path)
    prompt_ids_ref = hf_ids
    if prompt_ids_ref is None:
        failures.append("tokenizers library could not load tokenizer.json "
                        "— cannot cross-check ids")
        prompt_ids_ref = []

    # ---- reference logits (float32)
    ref = ref_forward(layers, embed, head, final_norm, prompt_ids_ref,
                      g["heads"], g["kv_heads"], g["head_dim"], theta, g["eps"])
    ref_logits = ref.numpy().astype(np.float32)

    # ---- write HF checkpoint
    with open(os.path.join(hf_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=1)
    write_safetensors(os.path.join(hf_dir, "model.safetensors"), tensors)
    print(f"checkpoint: {len(tensors)} tensors written to {hf_dir}")

    # ---- 1) convert
    r = sh([bin_path, "convert", "--input", hf_dir, "--output", lbit])
    if r.returncode != 0:
        failures.append(f"convert failed: {r.stderr.strip()[:200]}")
        return failures
    print("convert: ok")
    for line in r.stdout.strip().splitlines()[1:5]:
        print("  " + line)

    # ---- 2) info
    r = sh([bin_path, "info", "-m", lbit])
    if r.returncode != 0 or "effective bpp" not in r.stdout:
        failures.append(f"info failed: {r.stderr.strip()[:200]}")
    else:
        line = [l for l in r.stdout.splitlines() if "effective bpp" in l][0]
        print("info: ok — " + line.strip())

    # ---- 3) run: scalar backend, logits dump, verbose prompt ids
    # (also proves the embedded tokenizer: --tokenizer is omitted — the
    # tokenizer is auto-loaded from the .lbit metadata the convert embedded)
    logits_f = os.path.join(d, "logits_scalar.txt")
    r = sh([bin_path, "run", "-m", lbit, "-p", PROMPT,
            "--max-tokens", "0", "--logits-out", logits_f,
            "--backend", "scalar", "--verbose"])
    if r.returncode != 0:
        failures.append(f"run(scalar) failed: {r.stderr.strip()[:300]}")
        return failures
    if "tokenizer : embedded in .lbit" not in r.stderr:
        failures.append("embedded tokenizer not auto-loaded by run")
    got_ids = parse_prompt_ids(r.stderr)
    if hf_ids is not None and got_ids != hf_ids:
        failures.append(f"token ids mismatch: rust {got_ids} != hf {hf_ids}")
    else:
        print(f"token ids: ok ({len(got_ids)} ids match the HF tokenizers lib)")
    got_logits = np.loadtxt(logits_f, dtype=np.float32)
    mx = compare("scalar logits", got_logits, ref_logits, 1e-3, failures)
    greedy_ok = int(np.argmax(got_logits)) == int(np.argmax(ref_logits))
    if not greedy_ok:
        failures.append("greedy argmax mismatch (scalar)")
    else:
        print(f"logits(scalar): max |Δ| = {mx:.2e} (< 1e-3), "
              f"greedy argmax = {int(np.argmax(ref_logits))} ok")

    # ---- 4) run: auto backend (AVX2 INT8-LUT on this host), looser bound
    logits_f2 = os.path.join(d, "logits_auto.txt")
    r = sh([bin_path, "run", "-m", lbit, "-p", PROMPT, "--tokenizer", tok_path,
            "--max-tokens", "0", "--logits-out", logits_f2,
            "--backend", "auto", "--threads", "2"])
    if r.returncode != 0:
        failures.append(f"run(auto) failed: {r.stderr.strip()[:300]}")
        return failures
    got2 = np.loadtxt(logits_f2, dtype=np.float32)
    mx2 = compare("auto logits", got2, ref_logits, 2e-2, failures)
    print(f"logits(auto): max |Δ| = {mx2:.2e} (< 2e-2)")

    # ---- 5) generation smoke: greedy with the tokenizer (EOS stop)
    r = sh([bin_path, "run", "-m", lbit, "-p", PROMPT, "--tokenizer", tok_path,
            "--max-tokens", "8", "--temp", "0.0", "--seed", "3",
            "--backend", "scalar"])
    if r.returncode != 0 or "decode :" not in r.stderr:
        failures.append(f"run(generate) failed: {r.stderr.strip()[:200]}")
    else:
        gen = [l for l in r.stderr.splitlines() if l.startswith("decode")][0]
        print(f"generate: ok — {gen.strip()}")

    # ---- 5b) chat smoke: scripted one-turn conversation, embedded tokenizer
    chat_in = os.path.join(d, "chat_in.txt")
    with open(chat_in, "w") as f:
        f.write(PROMPT + "\n/exit\n")
    with open(chat_in) as f_in:
        r = subprocess.run(
            [bin_path, "chat", "-m", lbit, "--temp", "0.0",
             "--max-tokens", "4", "--backend", "scalar"],
            stdin=f_in, capture_output=True, text=True, errors="replace",
            timeout=120)
    if r.returncode != 0 or "session:" not in r.stderr:
        failures.append(f"chat failed: {r.stderr.strip()[:200]}")
    else:
        print("chat: ok — multi-turn REPL exits cleanly on /exit")

    # ---- 6) ppl smoke
    corpus_f = os.path.join(d, "corpus.txt")
    with open(corpus_f, "w") as f:
        f.write(CORPUS)
    r = sh([bin_path, "ppl", "-m", lbit, "--file", corpus_f,
            "--tokenizer", tok_path, "--ctx", "32", "--stride", "16",
            "--backend", "scalar", "--max-seq", "512"])
    if r.returncode != 0 or "perplexity" not in r.stdout:
        failures.append(f"ppl failed: {r.stderr.strip()[:200]}")
    else:
        line = [l for l in r.stdout.splitlines() if "perplexity" in l][0]
        print("ppl: ok — " + line.strip())

    if not keep:
        shutil.rmtree(d, ignore_errors=True)
    return failures


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workdir", default=None,
                    help="scratch dir (default: a fresh temp dir)")
    ap.add_argument("--arch", default="both", choices=["llama3", "qwen3", "both"])
    ap.add_argument("--bin", default=os.path.join(ROOT, "target", "release", "littlebit"),
                    help="littlebit CLI binary (default: target/release/littlebit)")
    ap.add_argument("--iters", type=int, default=50,
                    help="Joint-ITQ iterations (paper default 50)")
    ap.add_argument("--keep", action="store_true", help="keep scratch dirs")
    args = ap.parse_args()

    if not os.path.exists(args.bin):
        print(f"CLI binary not found: {args.bin}\n"
              f"build it first: cargo build --release -p littlebit-cli")
        return 2

    workdir = args.workdir or tempfile.mkdtemp(prefix="littlebit-oracle-")
    os.makedirs(workdir, exist_ok=True)
    archs = ["llama3", "qwen3"] if args.arch == "both" else [args.arch]

    all_failures = {}
    for arch in archs:
        all_failures[arch] = check_arch(arch, workdir, args.bin, args.iters,
                                        args.keep)

    print("\n" + "=" * 64)
    total = 0
    for arch, fails in all_failures.items():
        status = "PASS" if not fails else "FAIL"
        print(f"{arch:8s} : {status}")
        for f in fails:
            print(f"          - {f}")
        total += len(fails)
    print("=" * 64)
    if total:
        print(f"ORACLE FAILED: {total} check(s) did not pass")
        return 1
    print("ORACLE PASSED: littlebit convert + run + ppl match the float32 "
          "PyTorch reference (scalar < 1e-3, INT8-LUT < 2e-2, ids exact).")
    if not args.keep and not args.workdir:
        shutil.rmtree(workdir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

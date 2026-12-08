# LittleBit Repository History Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Follow the approved specification; each task is one intended history commit or a final verification step. Do not alter Rust source, and preserve the fixed commit subjects and ordering.

**Goal:** Create the approved eight-commit history, annotated `v0.1.0` tag, and push it to the configured remote without rewriting remote history.

**Architecture:** Retain the five existing crates and repository layout. Prepare ignore/lockfile metadata, then commit the workspace and each dependency layer in order; place repository-history documents in the final documentation commit.

**Tech Stack:** Git, Cargo, Rust workspace, existing Python oracle script.

**Spec:** `docs/SPEC.md`

## Global Constraints

- Preserve the exact eight commit subjects and scopes in `docs/SPEC.md`.
- Keep source implementation unchanged; add only the missing `*.tar.gz` ignore pattern and generated `Cargo.lock` before the first commit.
- Include `SPEC.md`, `DECISIONS.md`, and this plan in the final docs commit.
- Do not force-push or remove files except verified stray generated artifacts.
- Inspect staged paths and `git status` after every commit.

## Review Focus

- Missing/incorrect ignore pattern: preflight must prove each required artifact pattern is ignored.
- Missing or stale lockfile: workspace metadata and locked checks must pass after generating it.
- Unintended staged paths: compare the staged path list to the task's exact scope before each commit.
- Wrong commit order or subject: final history check must assert the eight exact subjects in order.
- Remote divergence: inspect remote refs before push; stop if pushing would require rewriting or reconciling remote history.

---

### Task 0: Preflight metadata

**Files:** `.gitignore`, generated `Cargo.lock`.

- [ ] Verify `main` is the current branch and the repository has no commits; confirm `origin` and inspect remote refs without changing them.
- [ ] Confirm there are no stray `target/`, `.lbit`, `.safetensors`, or `.tar.gz` artifacts; remove only matching generated artifacts if any are found.
- [ ] Add `*.tar.gz` to `.gitignore`; preserve `target/`, `*.lbit`, `*.safetensors`, and `__pycache__/` exclusions.
- [ ] Generate `Cargo.lock` from the current workspace manifests.
- [ ] **Check:** For each candidate in `target/.probe`, `__pycache__/.probe.pyc`, `.probe.lbit`, `.probe.safetensors`, and `.probe.tar.gz`, `git check-ignore -q --no-index -- <candidate>` succeeds; `cargo metadata --locked --format-version 1 --no-deps` succeeds.

### Task 1: Workspace foundation

**Stage:** `Cargo.toml`, `Cargo.lock`, `.gitignore`, `LICENSE-MIT`, `LICENSE-APACHE`, `.github/`.

- [ ] Stage only the listed paths and compare `git diff --cached --name-only` against the scope.
- [ ] **Check:** `git diff --cached --check` and `cargo test --locked -p littlebit-core` pass.
- [ ] Commit as `chore(workspace): initialize Cargo workspace, licenses, and CI workflow`; inspect `git status`.

### Task 2: Core primitives

**Stage:** `crates/littlebit-core/`.

- [ ] Stage only the listed path and inspect the staged diff.
- [ ] **Check:** `git diff --cached --check` and `cargo test --locked -p littlebit-core` pass.
- [ ] Commit as `feat(core): add LSB-first bit-packing, LittleBitLayerView, LutOrderMatrix, and zero-copy mmap`; inspect `git status`.

### Task 3: Compute kernels

**Stage:** `crates/littlebit-kernels/`.

- [ ] Stage only the listed path and inspect the staged diff.
- [ ] **Check:** `git diff --cached --check` and `cargo test --locked -p littlebit-kernels` pass.
- [ ] Commit as `feat(kernels): implement tiered scalar, LUT-4 portable, AVX2, and NEON SIMD kernels`; inspect `git status`.

### Task 4: Model format

**Stage:** `crates/littlebit-format/`.

- [ ] Stage only the listed path and inspect the staged diff.
- [ ] **Check:** `git diff --cached --check` and `cargo test --locked -p littlebit-format` pass.
- [ ] Commit as `feat(format): implement .lbit v1 zero-copy format, Q8_0 blocks, and HF safetensors converter`; inspect `git status`.

### Task 5: Model graphs

**Stage:** `crates/littlebit-models/`.

- [ ] Stage only the listed path and inspect the staged diff.
- [ ] **Check:** `git diff --cached --check` and `cargo test --locked -p littlebit-models` pass.
- [ ] Commit as `feat(models): add Llama-2/3 and Qwen3 graphs, GQA KV-cache, RoPE, and samplers`; inspect `git status`.

### Task 6: CLI and tokenizer

**Stage:** `crates/littlebit-cli/`.

- [ ] Stage only the listed path and inspect the staged diff.
- [ ] **Check:** `git diff --cached --check` and `cargo test --locked -p littlebit-cli` pass.
- [ ] Commit as `feat(cli): add littlebit CLI (run, chat, bench, ppl, convert, info) and in-tree BPE tokenizer`; inspect `git status`.

### Task 7: PyTorch oracle

**Stage:** `scripts/`.

- [ ] Stage only the listed path and inspect the staged diff.
- [ ] **Check:** Python syntax compilation of `scripts/verify_oracle.py` passes; run the oracle end-to-end when its documented Python dependencies and release CLI are available.
- [ ] Commit as `test(oracle): add Joint-ITQ PyTorch end-to-end verification script`; inspect `git status`.

### Task 8: Documentation

**Stage:** `README.md`, `docs/` (including `SPEC.md`, `DECISIONS.md`, `PLAN.md`).

- [ ] Stage only the listed paths; verify the documents agree on the exact eight-commit sequence and discovered repository state.
- [ ] **Check:** `git diff --cached --check`; confirm no source paths are staged.
- [ ] Commit as `docs: add README and .lbit v1 binary format specification`; inspect `git status`.

### Task 9: Quality gate, tag, and push

- [ ] Run `cargo fmt --all -- --check`, `cargo check --workspace --all-features --locked`, `cargo clippy --workspace --all-targets --all-features --locked -- -D warnings`, and `cargo test --workspace --all-features --locked`.
- [ ] Run `cargo build --release --workspace --all-features --locked` and `python3 scripts/verify_oracle.py` if Python dependencies are available; report unavailable prerequisites or failures rather than claiming success.
- [ ] Have reviewer and security agents inspect the full repository diff; resolve blockers and rerun checks.
- [ ] Run `git log --oneline --stat`; verify exactly eight commits with the exact subjects and intended scopes. Confirm `git status` is clean.
- [ ] Create annotated tag `v0.1.0` with message `v0.1.0: initial LittleBit & LittleBit-2 Rust inference engine`.
- [ ] Confirm the remote state allows a non-forced push, then run `git push -u origin main --follow-tags`; verify the local status remains clean and report the push result.

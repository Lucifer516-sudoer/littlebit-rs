# Repository Initialization and Release History Specification

## Goal

Turn the completed `littlebit-rs` v0.1.0 workspace into a clean, reviewable Git history on `main`, with separate Conventional Commits for the workspace foundation and each dependency-ordered subsystem, then tag and push the release to the configured GitHub `origin`.

## Users and use case

The repository is for Rust systems developers and users evaluating the LittleBit inference engine. The history should make the implementation layers and their dependency order legible rather than hiding the completed project in a single initial commit.

## Scope and constraints

- Keep the existing Rust workspace and its source behavior unchanged; this task is repository hygiene and history construction, not a feature or refactor.
- Preserve the exact eight commit subjects and order given in the request.
- Use only the requested source paths in each layer commit, with inspected residual files folded into the closest appropriate commit.
- The current checkout is already initialized on `main` and has no commits. `origin` points to `https://github.com/Lucifer516-sudoer/littlebit-rs.git`.
- `.gitignore` already excludes `target/`, `*.lbit`, `*.safetensors`, and `__pycache__/`, but currently does not exclude `*.tar.gz`; add that pattern.
- No matching build-artifact directories, `.lbit`, `.safetensors`, or `.tar.gz` files were found in the worktree during discovery. Do not remove unrelated files.
- `Cargo.lock` is absent. Generate it from the existing workspace manifests with no intentional dependency or source changes, then include it in the workspace-foundation commit.
- The source repository contains the five requested crates, `.github/workflows/ci.yml`, `scripts/verify_oracle.py`, `README.md`, and `docs/FORMAT.md`.

## Non-goals

- No application, model, kernel, tokenizer, file-format, or documentation-content changes beyond required repository metadata and generated project-history documents.
- No new dependencies, workspace members, CI jobs, tags other than `v0.1.0`, or commits beyond the requested eight.
- No creation of a new GitHub repository: an `origin` already exists.
- No destructive cleanup beyond removing matching stray generated artifacts if inspection finds any.

## Planned commit sequence

1. `chore(workspace): initialize Cargo workspace, licenses, and CI workflow` — `Cargo.toml`, generated `Cargo.lock`, `.gitignore`, `LICENSE-MIT`, `LICENSE-APACHE`, `.github/`.
2. `feat(core): add LSB-first bit-packing, LittleBitLayerView, LutOrderMatrix, and zero-copy mmap` — `crates/littlebit-core/`.
3. `feat(kernels): implement tiered scalar, LUT-4 portable, AVX2, and NEON SIMD kernels` — `crates/littlebit-kernels/`.
4. `feat(format): implement .lbit v1 zero-copy format, Q8_0 blocks, and HF safetensors converter` — `crates/littlebit-format/`.
5. `feat(models): add Llama-2/3 and Qwen3 graphs, GQA KV-cache, RoPE, and samplers` — `crates/littlebit-models/`.
6. `feat(cli): add littlebit CLI (run, chat, bench, ppl, convert, info) and in-tree BPE tokenizer` — `crates/littlebit-cli/`.
7. `test(oracle): add Joint-ITQ PyTorch end-to-end verification script` — `scripts/`.
8. `docs: add README and .lbit v1 binary format specification` — `README.md`, `docs/`, including this spec and the required plan/decisions records.

Inspect `git status` after each commit and ensure only intended paths are staged and no residual files are left unexplained. Run the requested history/status verification before tagging.

## Data model and API

Not applicable: no application data model or runtime API is changed. The relevant repository state is eight ordered commits, one annotated release tag, and a clean `main` worktree after push.

## Edge cases and handling

- If another required ignore pattern is absent at staging time, correct `.gitignore` before the workspace commit.
- If a stray archive or generated artifact is found during full-path inspection, remove only that matching artifact before staging; never remove source files or user data.
- If Cargo cannot produce `Cargo.lock` from the checked-in manifests, stop and report the failure rather than substituting an unrelated lockfile or changing dependencies.
- If a commit stage includes an unexpected path, unstage it and inspect before continuing.
- If the push is rejected or remote state conflicts with the newly constructed history, stop without force-pushing or rewriting remote history.

## Acceptance criteria

- `.gitignore` excludes `target/`, `*.lbit`, `*.safetensors`, `*.tar.gz`, and `__pycache__/`.
- No stray target directory, `.lbit`, `.safetensors`, or `.tar.gz` artifact is staged or left in the worktree.
- Exactly the eight requested commits exist on `main`, in the specified order, with the exact subjects and intended file groupings.
- An annotated `v0.1.0` tag exists with message `v0.1.0: initial LittleBit & LittleBit-2 Rust inference engine`.
- `git log --oneline --stat` is reviewed; `git status` is clean before push and confirmed clean after push.
- `main` and the annotated tag are pushed to the existing `origin` using the requested upstream setup, without force-pushing.

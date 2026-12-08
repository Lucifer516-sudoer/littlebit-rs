# Repository History Decisions

## Context

The completed Rust workspace is already in a Git repository on `main`, but has no commits. The user requires an eight-commit, dependency-ordered history with fixed Conventional Commit subjects, an annotated `v0.1.0` tag, and a push to configured `origin`.

## Decisions

1. **Keep the requested eight commits and exact subjects.** The commit boundaries follow the existing workspace foundation, then core → kernels → format → models → CLI → oracle script → documentation. Do not consolidate commits or add extra commits.
2. **Preserve existing workspace structure.** The five crates already express the requested layer boundaries. Manifest dependencies support the requested order: `littlebit-core` has no workspace-crate dependency; `littlebit-kernels` depends on core; `littlebit-format` depends on core and has kernels as a dev-dependency; `littlebit-models` depends on core, kernels, and format; `littlebit-cli` depends on all four lower layers. Keep source code unchanged.
3. **Generate `Cargo.lock` from the existing manifests.** The workspace lockfile is absent. Generate it with Cargo and commit it with the workspace foundation; do not hand-edit dependency resolution.
4. **Complete the ignore rules without unrelated cleanup.** Keep current exclusions for `target/`, `*.lbit`, `*.safetensors`, and `__pycache__/`; add the missing `*.tar.gz` rule. No matching stray artifacts were found during discovery.
5. **Keep project-history records in the final docs commit.** `docs/SPEC.md`, this `docs/DECISIONS.md`, and `docs/PLAN.md` belong with the requested README and format-documentation commit, preserving the eight-commit requirement.
6. **Do not overwrite remote history.** `origin` is `https://github.com/Lucifer516-sudoer/littlebit-rs.git`. Inspect its refs before pushing; if the requested initial history conflicts with existing remote refs, stop and ask how to reconcile. Never force-push.
7. **Use existing verification entry points.** Follow `.github/workflows/ci.yml` and the documented workspace checks. The oracle script is an end-to-end check requiring Python dependencies and a release CLI binary; run it if the environment supports those prerequisites and report any unavailable check explicitly.

## Runtime architecture and data model

No runtime architecture, data model, or API changes are part of this repository-history task. The commit subjects and existing crate manifests define the layer boundaries; no additional architecture is introduced.

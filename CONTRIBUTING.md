# Contributing to Gondeli

Thank you for contributing to [Gondeli](https://github.com/domenukk/gondeli)! Issues and pull requests are tracked at [https://github.com/domenukk/gondeli](https://github.com/domenukk/gondeli). Every contribution must uphold the project's clean-room licensing boundary and engineering hygiene standards.

## Clean-Room & Licensing Policy

- Gondeli is dual-licensed under `MIT OR Apache-2.0`. Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion is dual-licensed as above, with no additional terms or conditions.
- **No copied copyleft code:** Do not copy source code or generated data from strong or weak copyleft-licensed projects. Public papers, specifications, and black-box behavioral observations are welcome.
- **No proprietary blobs or internal references:** Do not commit proprietary firmware, vendor-confidential register maps, internal paths, or internal hostnames.
- **Reproducible test fixtures:** Build evaluation binaries on the fly via `eval/corpus_gen/build.py` (outputs live in the gitignored `eval/corpus_out/` directory).

## Engineering Hygiene

All checks below are enforced locally and in CI (`.github/workflows/ci.yml`):

1. **File size:** Every `.rs`, `.py`, `.js`, `.ts`, and `.md` file must stay strictly under **1,200 lines**.
2. **Compiler & Clippy lints:** `clippy::all = "deny"`, `clippy::undocumented_unsafe_blocks = "deny"`, `clippy::print_stderr = "deny"`, and `unsafe_op_in_unsafe_fn = "deny"` are configured in `[workspace.lints]`. CI builds and runs `rustdoc` with `-D warnings`.
3. **No silent error swallowing:**
   - Avoid silent `.ok()`. Handle or propagate errors explicitly, or annotate genuinely intentional conversions with `// HYGIENE: <reason>`.
   - Avoid unlogged `Err(_) =>` arms and `let _ = <fallible>` discards unless justified with `// HYGIENE: <reason>`.
4. **Documented `unsafe`:** Every `unsafe {` block and `unsafe fn` declaration must have a nearby `// SAFETY: ...` comment explaining the upheld invariant.
5. **Acyclic workspace layers:** Crate dependencies must follow the declared DAG in `scripts/lint_hygiene.py`.
6. **Memory budget:** Default `cargo test --workspace` must stay under **1,024 MiB** process-tree peak RSS and leave no stray child processes.
7. **Wasm & `musl` portability:** All 11 default `wasm32` crates (`gndli-core`, `gndli-loader`, `gndli-sleigh`, `gndli-lift`, `gndli-ir`, `gndli-decomp`, `gndli-emu`, `gndli-jit`, `gndli-query`, `gndli-web`, `gndli-sandbox-launch`) and the 6 feature/`no_std` checks (`gndli-system --no-default-features`, `gndli-jit --no-default-features --features cit-runtime`, `gndli-lua`, `gndli-lua --no-default-features`, `gndli-agent --features lua --lib`, and `gndli-core --no-default-features`, plus `thumbv7em-none-eabihf` and `wasm32-wasip1`/`wasm32-wasip2`) must compile cleanly, alongside `x86_64-unknown-linux-musl` and `aarch64-unknown-linux-musl` workspace builds.

## Pre-Commit Checklist

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --lib --bins -- -D clippy::print_stderr -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
python3 scripts/check_rss.py --mode tree --max-mb 1024 -- cargo test --workspace
cargo check -p gndli-core -p gndli-loader -p gndli-sleigh -p gndli-lift -p gndli-ir -p gndli-decomp -p gndli-emu -p gndli-jit -p gndli-query -p gndli-web -p gndli-sandbox-launch --target wasm32-unknown-unknown
cargo deny --config deny.toml check licenses bans sources
python3 scripts/lint_hygiene.py --check-print-stderr --check-web-ts --gate-p-plus
```

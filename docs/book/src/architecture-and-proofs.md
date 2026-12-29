# Architecture and Formal Proofs

Gondeli enforces its layering, memory-safety, portability, licensing, and semantic invariants mechanically in CI and Lean 4 rather than relying on convention.

## Acyclic Crate DAG (17 Crates, Layers `L0`–`L5`)

The root workspace has 17 crates across 6 numbered layers (`L0` through `L5`). Static analysis (`L2`) and dynamic execution (`L3`) sit in parallel with zero direct dependencies between them, forming a 5-step maximum path from `L0` to `L5`. They exchange discoveries strictly through transactional `ProgramDb` revisions with explicit `Provenance` and a checksummed WAL.

```text
  L5   gndli-sandbox-launch <-- gndli-cli --> gndli-agent <-- gndli-ffi    gndli-web
                                               /       \                      |
  L4                                   gndli-query   gndli-lua     (L0-L3 + gndli-query)
                                        /      \         |
  L2   gndli-decomp <------------------+        |        |   L3   gndli-sys <-+
            |                                   |        +------>    |
       gndli-ir                                 |                 gndli-jit
            |                                   v                    |
            |                              gndli-emu <---------------+
            +---------------------+--------------------+
                                  |  (no L2 <-> L3 edge)
  L1   gndli-specs           gndli-lift ---> gndli-sleigh
  (optional via gndli-agent)      |
  L0                         gndli-loader -> gndli-core (#![no_std] + alloc)
```

`scripts/lint_hygiene.py` checks every `crates/*/Cargo.toml` against `ALLOWED_INTERNAL_DEPS` on every run so accidental cross-layer edges fail immediately. `gndli-specs` is pulled in as an optional default dependency (`bundled-specs`) of `gndli-agent`.

Three IR tiers sit inside those crates:

- **L0 IR (`gndli-sleigh`, `gndli-lift`):** canonical `PcodeInst` and `Varnode` with explicit `AddressSpaceId` (`Ram`, `Register`, `Unique`, `Constant`, `Stack`, `Overlay`, `Other`).
- **L1 IR (`gndli-ir`):** pruned SSA Mid-IR, memory heritage, constraint-based type graph, bounded `egg` e-graph simplification, and CFF unflattening.
- **L2 IR (`gndli-decomp`):** structured region IR and typed AST emitting deterministic ISO C11 or Rust Edition 2024.

## W^X Enforcement and `unsafe` Isolation

Every native executable page in Gondeli is allocated, published, patched, and retired through `domenukk/cit`. `cranelift-jit` is forbidden; `cranelift-codegen` acts only as a byte emitter targeting `cit::JitPageArena`. Zero `RWX` host mappings exist at any point, and indirect dispatch uses forward-edge CFI (`CodePointerTable` / `CodePointerTable64`) with `QsbrDomain` grace-period reclamation.

Out of 17 workspace crates, 12 enforce `#![forbid(unsafe_code)]` crate-wide (`gndli-core`, `gndli-loader`, `gndli-specs`, `gndli-sleigh`, `gndli-lift`, `gndli-ir`, `gndli-decomp`, `gndli-emu`, `gndli-query`, `gndli-lua`, `gndli-agent`, and `gndli-cli`). The remaining 5 restrict `unsafe` to explicit low-level boundaries:

| Crate | `unsafe` Boundary |
| --- | --- |
| `gndli-jit` | Executable JIT code memory, `cit` runtime calls, and compiled helper dispatch |
| `gndli-ffi` | C11 ABI boundary (safe adapter modules enforce `#![forbid(unsafe_code)]`) |
| `gndli-sandbox-launch` | Four target-gated syscall files (`linux_sys`, `macos_sys`, `windows_sys`, `bsd_sys`); `#![forbid(unsafe_code)]` on all other targets including `wasm32` |
| `gndli-web` | `abi.rs` only (Wasm linear-memory exports); all other modules forbid `unsafe` |
| `gndli-sys` | `plugin.rs` only (optional `dynamic-plugins` `cdylib` loader); all other modules forbid `unsafe` |

Every `unsafe` block and `unsafe fn` requires a `// SAFETY:` comment (`clippy::undocumented_unsafe_blocks = "deny"`, `unsafe_op_in_unsafe_fn = "deny"`, and `scripts/lint_hygiene.py`).

## `F0`–`F5` Verification Rungs

`gndli-query` avoids presenting unverified guesses as proven facts by tagging every claim with an explicit rung (`F0` lowest through `F5` highest).

For recompilation and equivalence verification (`gndli verify`, `gndli_query::verify::Rung`):

| Rung | Check |
| :---: | --- |
| `F0` | Complete symbol accounting: every non-exempt function is exported; exemptions are grounded in `ProgramView` facts. |
| `F1` | Normalized structural similarity between original and candidate Mid-IR in basis points (`0..=10_000`). |
| `F2` | Bounded symbolic effect equivalence (returns `Inconclusive` on budget hit rather than false pass). |
| `F3` | Differential execution comparing original vs. candidate with deterministic binary-search counterexample shrinking. |
| `F4` | Whole-program parity and deterministic TTD replay digest verification. |
| `F5` | Pinned-address cross-target relink span and overlap verification. |

Security findings (`FindingFidelity`) follow the parallel `F0`–`F5` scale from address-referenced hypothesis (`F0`) and static `GNDQL` path (`F1`) through SMT witness (`F2`), concrete reproduction (`F3`), deterministic TTD replay (`F4`), and verified patch elimination (`F5`).

```bash
# Run F0-F4 verification rungs with explicit F3 input vectors
gndli verify ./prog.elf --rungs f0,f1,f2,f3,f4 --func main --candidate main_v2 --f3-input arg0=7

# Run sandboxed recompilation verification with a C11 profile (forbidden under --secure)
gndli verify ./prog.elf --recomp --profile c11
```

## Gate P+, Typed JSON, and CI Invariants

Every pull request and push to `main` runs `.github/workflows/ci.yml`:

- **Hygiene (`scripts/lint_hygiene.py`):** `< 1,200` lines per `.rs`, `.py`, `.js`, `.ts`, and `.md` file; zero silent `.ok()`, unlogged `Err(_) =>`, or unannotated `let _ =` discards; relative Markdown link checking; license/copyleft header firewall; crate-layer DAG validation; and zero-CDN/XSS checks on `crates/gndli-web/web/`.
- **Gate P+ (`--gate-p-plus`):** Detects phantom modules, unwired islands, and top-level `pub` items without a production caller in `crates/*/src/`. Intentional unconsumed library exports must be annotated with `// PUBLIC-SDK: <reason>`.
- **Typed JSON (`--check-typed-json`):** Rejects `json!` / `serde_json::json!` unconditionally and requires `// HYGIENE: <reason>` on any `serde_json::{Value, Map}` in production `src/`.
- **No stray stderr (`--check-print-stderr`):** Pairs with `clippy::print_stderr = "deny"` on libraries and binaries so structured `--json` stdout stays clean (logs go through `tracing` on `stderr`).
- **Portability & RSS:** Checks 12 default `wasm32-unknown-unknown` crates, 7 feature-isolated/`no_std` targets (including `thumbv7em-none-eabihf`), `wasm32-wasip1`, `wasm32-wasip2`, and the full `x86_64-unknown-linux-musl` workspace; enforces `<= 1,024 MiB` process-tree peak RSS during `cargo test --workspace` via `scripts/check_rss.py`.
- **Licenses:** `cargo-deny` (`deny.toml`) audits licenses, bans, and sources across the root workspace, `--all-features`, `fuzz/`, and `platforms/`.

## Lean 4 Mechanized Proofs

[formal/lean4/](https://github.com/domenukk/gondeli/blob/main/formal/lean4/README.md) contains zero-dependency Lean 4 kernel proofs covering **205 theorems** across 5 modules:

| Module | Theorems | Verified Rust Targets |
| --- | ---: | --- |
| `Gondeli.BitVec` | 48 | `bit_mask`, `mask_u128`, `sext_u128`, shifts, unsigned magic-multiplier division (`gndli-ir`) |
| `Gondeli.Policy` | 43 | `DecompilePolicy` and `AnalysisPolicy` semilattice laws, monotonic merge (`gndli-core`) |
| `Gondeli.Memory` | 42 | `2^k` alignment, `AlignedVpn`, `align_up`, `AddrRange`, `KasanShadowCheck` (`gndli-core`, `gndli-jit`, `gndli-sys`) |
| `Gondeli.Shadow` | 36 | `AsanAndTaint` `0x80`/`0x7F` disjointness, `ShadowTagMode`, Kleene cancellation, `0x84` smear lattice (`gndli-emu`, `gndli-jit`, `gndli-core`) |
| `Gondeli.TypeStore` | 36 | `next_nonzero_u64` bijection, `TypeStore::put_with_id` monotonicity, `merge_type_uids` injectivity (`gndli-core`, `gndli-agent`) |

Drift between Lean models and Rust code is closed in two ways:

1. **BLAKE3 span pins:** `formal/lean4/manifest.toml` pins **41 Rust `[[span]]` entries** (brace-balanced items including outer `#[...]` attributes) plus **1 `[[harness]]` pin** for the cross-crate reference replay module. Any unreviewed edit to a pinned Rust item fails verification.
2. **Differential vector replay:** `lake exe dump_vectors` emits 6 TSV files under `formal/lean4/vectors/` totaling **3,515 lines** (3,495 differential vector rows plus 20 header comment lines). `crates/gndli-core/tests/lean_diff.rs` replays every vector bit-for-bit against Rust during `cargo test`.

Run the fail-closed verifier (which forbids `sorry`, `admit`, `axiom`, `native_decide`, `unsafe`, `implemented_by`, and `private theorem`, and audits every theorem's axioms against `{propext, Classical.choice, Quot.sound}`):

```bash
python3 formal/verify_lean.py
```

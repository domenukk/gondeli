# ADR 0001: Gondeli Architecture, Invariants, and Clean-Room Engineering Learnings

- **Status:** Accepted (All 16 Crates Implemented — Waves 0–12)
- **Date:** 2026-12-24
- **Authors:** The Gondeli Contributors
- **License:** `MIT OR Apache-2.0`
- **Related Docs:** [CONTRACT_W1.md](../CONTRACT_W1.md), [HILLCLIMB.md](../HILLCLIMB.md), [static_decompiler_audit.md](../research/static_decompiler_audit.md), [sleigh_and_lift_design.md](../research/sleigh_and_lift_design.md), [dynamic_emu_jit_audit.md](../research/dynamic_emu_jit_audit.md), [qemu_tcg_vs_sleigh.md](../audit/qemu_tcg_vs_sleigh.md)

---

## 1. Context & Problem Statement

Modern binary analysis and firmware rehosting are split across incompatible silos:

- **Static analyzers and decompilers** (JVM, C++, or proprietary) maintain separate ISA lifters, mutable in-memory graphs, and ad-hoc scripting layers that cannot execute code or validate indirect control flow and deobfuscation hypotheses.
- **Dynamic emulators and fuzzers** (mostly C/C++ under copyleft licenses) maintain hand-written decoders and JITs decoupled from static analysis, cannot run in `wasm32` browsers, and rely on coarse global locks or heavy per-instruction hooks.
- **Agent-assisted workflows** bolted onto legacy tools suffer from unversioned state mutations (no rollback), verbose unstructured text interfaces, and unverified claims presented without reproducible evidence.

Gondeli unifies static decompilation, SLEIGH/P-Code lifting, multi-tier JIT compilation (native + WebAssembly), deterministic full-system/multi-chip emulation, semantic program querying, and agent-first tooling in a single **clean-room, pure-Rust, `MIT OR Apache-2.0`** workspace — with zero copyleft code linked, `wasm32`-portable core crates, and strong zero-agent quality as the foundation.

---

## 2. Decision 1: 12-Box / 6-Layer Acyclic Crate Architecture

The workspace is structured as 12 architectural boxes mapped to **16 Cargo crates** (12 library crates + 4 thin interface/launcher crates in Box 12) across 6 strictly acyclic layers (`L0`–`L5`), enforced mechanically by `scripts/lint_hygiene.py`:

```text
  (arrows mean "depends on"; * = wasm32-unknown-unknown; full edge list in table below)

  L5  [12d: gndli-sandbox-launch*] ◄── [12a: gndli-cli | 12c: gndli-ffi] ──► [11: gndli-agent]    [12b: gndli-web*]
                                                                               │      │     │     (core/loader/sleigh/lift/
                                                                               ▼      ▼     │      ir/decomp/emu/jit/sys/query)
  L4                                                      [10a: gndli-query*]  [10b: gndli-lua*]
                                                            │            │            │     │
  L2  [6: gndli-decomp*] ◄──────────────────────────────────┘            │  L3 [9: gndli-system] ◄┘
         │                                                               │       │       │
         ▼                                                               │       ▼       │
      [5: gndli-ir*]                                                     │  [8: gndli-jit*]
         │                                                               │       │       │
         │                                                               ▼       ▼       ▼
         │                                                                  [7: gndli-emu*]
         └───────────────────────────────────┬───────────────────────────────┘
                                             │   (ZERO L2 <-> L3 coupling!)
                                             ▼
  L1                                 [4: gndli-lift*] ──► [3: gndli-sleigh*]
                                             │
                                             ▼
  L0                                [2: gndli-loader*] ──► [1: gndli-core*]
```

| Box | Layer | Crate | Responsibility | Allowed Internal Deps |
| ---: | --- | --- | --- | --- |
| 1 | L0 | `gndli-core` | SSOT `ProgramDb`, types, symbols, provenance, WAL (`wasm32`) | *(none)* |
| 2 | L0 | `gndli-loader` | ELF/PE/Mach-O/Raw & container loaders, unpacker hooks, FID, binary diff (`wasm32`) | `gndli-core` |
| 3 | L1 | `gndli-sleigh` | Pure-Rust SLEIGH compiler/decoder, `PcodeOp`, `SystemOverlaySpec` (`wasm32`) | `gndli-core` |
| 4 | L1 | `gndli-lift` | P-Code lifter, content-addressed `LiftCache`, CFG recovery (`wasm32`) | `gndli-core`, `gndli-loader`, `gndli-sleigh` |
| 5 | L2 | `gndli-ir` | Mid-IR SSA, memory heritage, type solver, bounded e-graph (`wasm32`) | `gndli-core`, `gndli-sleigh`, `gndli-lift` |
| 6 | L2 | `gndli-decomp` | SAILR + layered region structurer (`CollapseStructure` + recursive region + bounded comb fallback), call-graph ABI, C/Rust printer (`wasm32`) | `gndli-core`, `gndli-sleigh`, `gndli-lift`, `gndli-ir` |
| 7 | L3 | `gndli-emu` | Tier-0 P-Code oracle interpreter, SoftMMU, CoW snapshots, TTD, sanitizers (`wasm32`) | `gndli-core`, `gndli-sleigh`, `gndli-lift` |
| 8 | L3 | `gndli-jit` | Multi-tier JIT on `cit` (Tier-1 stencils, Tier-2 Cranelift, Wasm JIT; `wasm32`) | `gndli-core`, `gndli-sleigh`, `gndli-lift`, `gndli-emu` |
| 9 | L3 | `gndli-system` | Multi-chip virtual time, bus fabric, MMU/IOMMU, trust, plugins, GDB, `WorldRuntime` (`wasm32` w/ `--no-default-features`) | `gndli-core`, `gndli-sleigh`, `gndli-emu`, `gndli-jit` |
| 10a | L4 | `gndli-query` | Clean-room stratified-Datalog GNDQL engine, CDG/`CpgSlice`, bounded concolic symbex, F0–F5 verifier (`wasm32`) | `gndli-core`, `gndli-sleigh`, `gndli-lift`, `gndli-ir`, `gndli-decomp`, `gndli-emu` |
| 10b | L4 | `gndli-lua` | Sandboxed Lua 5.4 scripting engine (`cit-lua`) with fuel caps and hook/user-op/MMIO bridges (`wasm32`) | `gndli-core`, `gndli-sleigh`, `gndli-emu`, `gndli-jit`, `gndli-system` |
| 11 | L5 | `gndli-agent` | Compact MCP v2, `jj-lib` VCS, source overlay, loader/rehost/spec-synth/deobf agents | All L0–L4 crates (incl. `gndli-jit`, `gndli-system`, `gndli-lua`) |
| 12a | L5 | `gndli-cli` | Thin CLI binary, static web server, and collaboration WebSocket relay | `gndli-core`, `gndli-loader`, `gndli-agent`, `gndli-sandbox-launch` |
| 12b | L5 | `gndli-web` | Zero-import WebAssembly workbench bridge (`wasm32`, live `gndli-emu`, embedded `gndli-jit` Wasm-JIT, `gndli-system` full-system & `WorldRuntime`, TTD) | `gndli-core`, `gndli-loader`, `gndli-sleigh`, `gndli-lift`, `gndli-ir`, `gndli-decomp`, `gndli-emu`, `gndli-jit`, `gndli-system`, `gndli-query` |
| 12c | L5 | `gndli-ffi` | Thin C11 ABI bindings with opaque generational handles | `gndli-core`, `gndli-agent` |
| 12d | L5 | `gndli-sandbox-launch` | Pure-Rust Linux Landlock and seccomp-BPF fail-closed sandbox launcher (`wasm32` fail-closed stub) | *(none)* |

**Why decouple L2 (`gndli-decomp`) and L3 (`gndli-emu`/`gndli-jit`/`gndli-system`)?**
Static analysis and dynamic execution share **L0/L1** (`ProgramDb`, `gndli-sleigh`, `gndli-lift`) and exchange discoveries (resolved indirect targets, unpacked code pages, inferred stack types) strictly through transactional `ProgramDb` revisions with explicit `Provenance`. This prevents circular compile dependencies, keeps `gndli-decomp` fast and deterministic without execution side effects, and lets `gndli-web` embed L0–L3 (including `gndli-emu`, `gndli-jit` Wasm-JIT, and `gndli-system` `WorldRuntime`) plus `gndli-query` cleanly on `wasm32` without host OS dependencies.

*(Note: `gndli-ir` depends on `gndli-lift` -> `gndli-loader`, so any host-only filesystem/persistence code in `gndli-loader` or `gndli-lift` is gated behind `#[cfg(not(target_arch = "wasm32"))]` or an optional Cargo feature per [CONTRACT_W1.md](../CONTRACT_W1.md) §1.)*

---

## 3. Decision 2: Five Non-Negotiable Invariants

1. **Transactional SSOT with Provenance:** All persistent analysis facts (segments, symbols, types, functions, annotations, edges) reside in `gndli-core::ProgramDb` behind `ProgramTx` transactions (`commit` / auto-`rollback` on `Drop`) appended to a framed, checksummed WAL yielding a content-addressed `RevisionId { seq, digest }`. No committed revision may hold a dangling `SymbolId`/`TypeId`/`FuncId`. All derived artifacts (lifted P-Code, SSA, structured code, JIT blocks) are keyed by digests and strictly droppable.
2. **Deterministic, Address-Space-Qualified Core:** Raw `u64` integers are never treated as globally unique without an `AddressSpaceId` (`Ram`, `Register`, `Unique`, `Constant`, `Stack`, `Overlay`, `Other`). Decoding, lifting, IR normalization, and `ProgramDb` revision hashing must produce byte-identical outputs across host OSes, CPUs, and `wasm32`. Dynamic rehosting defaults to `StrictQuantum` deterministic virtual time ordered by `(SimTime, chip_id, device_id, seq)`.
3. **Single W^X JIT Runtime (`cit`):** Every executable page in Gondeli is allocated, published, patched, and retired exclusively through `domenukk/cit`. Zero `RWX` mappings are permitted at any instant (verified by `cit::find_rwx_mappings()`). Secondary executable allocators such as `cranelift-jit` are forbidden. Indirect dispatch is gated by forward-edge CFI (`CodePointerTable` / `CodePointerTable64`), and code retirement waits on `ReverseChainList` unchaining + `QsbrDomain` grace periods.
4. **Honest Fidelity & Fail-Closed Boundaries:** Every `CALLOTHER` userop, privileged register, MMU, and peripheral carries an explicit `ExecutionFidelity` tag (`Architectural`, `Behavioral`, `Stubbed`, `Unmodeled`). Unregistered `CALLOTHER` ops default to `Unmodeled` and trap deterministically. `Stubbed` hits are counted and reported. Verification claims are tagged with `F0`–`F5` rungs ([HILLCLIMB.md](../HILLCLIMB.md) §2) so unverified `F0` hypotheses are never presented as proven `F3+` witnesses. Silent `.ok()`, unlogged `Err(_) =>`, and unannotated `let _ =` Result discards are banned.
5. **Clean-Room License Firewall & Strict Engineering Hygiene:** The workspace is `MIT OR Apache-2.0` from Commit 0 with zero copied/linked copyleft code and zero proprietary blobs. Every crate enforces `clippy::all = "deny"`, `clippy::undocumented_unsafe_blocks = "deny"`, `unsafe_op_in_unsafe_fn = "deny"`, `< 1,200` lines per source file, `// SAFETY:` on every `unsafe`, `< 1,024 MiB` peak RSS for `cargo test --workspace` (`scripts/check_rss.py`), `wasm32-unknown-unknown` builds for core crates, and zero internal/personal host paths (`scripts/lint_hygiene.py`).

---

## 4. Decision 3: Three-Tier IR Stack (L0 / L1 / L2)

To avoid conflating distinct concerns, Gondeli uses three explicit IR tiers:

| Tier | Crate(s) | Representation | Primary Consumers | Key Invariants |
| --- | --- | --- | --- | --- |
| **L0** | `gndli-sleigh`, `gndli-lift` | Canonical P-Code (`PcodeInst`, `Varnode`) | Static lifting, `gndli-emu` Tier-0, `gndli-jit` Tier-1/2/Wasm | Explicit `target_space` on every `Load`/`Store`; `Unique` temporaries strictly scoped to one `DecodedInst`; resolved target index (`op_idx + signed_offset`) of relative intra-instruction `Constant`-space branches bounded by `0..=ops.len()`. |
| **L1** | `gndli-ir` | Mid-IR Pruned SSA + Memory Heritage + Type Graph | Optimization, type recovery, bounded e-graph, GNDQL, concolic symbex | Explicit SSA defs/uses, alias-aware stack/heap promotion, varnode split/merge, constraint-based type solver with `TypeId` indirection (never collapsing cycles to `void *`), bounded e-graph algebraic/MBA simplification. `wasm32`-compatible. |
| **L2** | `gndli-decomp` | High-Level Structured Region IR + AST | C/Rust printer, blind eval, `gndli-agent` source overlay | Compiler-optimization reversal before structuring (SAILR-style jump-threading, tail duplication, switch lowering), goto-minimizing layered region structurer (`CollapseStructure` + recursive region structurer + bounded comb fallback), call-graph ABI propagation, deterministic source emission. |

**Terminology disambiguation:** Do not confuse **L0/L1/L2 IR tiers** (above) with **L0/L1/L2 recompilation evaluation gates** (compiles & accounts / links & runs / same behavior in [HILLCLIMB.md](../HILLCLIMB.md)) or **Tier-0 / Tier-1 / Tier-2 execution tiers** (interpreter / copy-and-patch stencils / Cranelift in [dynamic_emu_jit_audit.md](../research/dynamic_emu_jit_audit.md)).

---

## 5. Decision 4: `cit` as the Single JIT Runtime

We select **`domenukk/cit`** (`0.1.0`, crates.io — verified source-identical in `src/` to commit `0450b1f` — `MIT OR Apache-2.0`, MSRV `1.95`, `edition = "2021"`) as the single JIT runtime in `gndli-jit` (already wired via root `Cargo.toml` and `gndli-jit`'s default `cit-runtime` feature):

- **Minimal footprint:** `cit` has only `hashbrown`, `rustc-hash`, `thiserror`, `wasm-encoder`, and optional `parking_lot` / `stacker` (no Cranelift dependency inside `cit`, full `#![no_std]` + `alloc` support).
- **Binary-translation primitives out of the box:** `JitPageArena` (`Hot`/`Cold` pools, contiguous power-of-two VA windows, `MADV_DONTNEED` RW staging PTE release, `code_cache_flush_chained`), `MemfdExecAllocator`, `cit::chaining` (atomic `X86Rel32`/`X86JccRel32`/`Aarch64Branch26` live patching, `ChainTargetTable`, `ReverseChainList::retarget_edges_with_qsbr`, zero-overhead patchable hook sites, Intel SDM §8.1.3 3-barrier `INT3` XMC protocol), `HostPcMap` + `RecoverySite`, `QsbrDomain`, `CodePointerTable64`, `CostDuel`, `cit::reloc`, `CompileCache`, `DynamicL1Cache`, `with_compile_stack`, `SimdTier`, and `perf_map`.
- **Native + Wasm under one roof:** `cit::wasm::WasmJitModuleBuilder` + `WasmJitArena` + `JS_HOST_BRIDGE_ESM` enable dynamic WebAssembly 2.0 + SIMD128 JIT compilation on `wasm32-unknown-unknown` with fail-closed fallback to Tier-0 under strict CSP.
- **Cranelift as pure code generator:** Tier-2 adds `cranelift-codegen`, `cranelift-frontend`, and `cranelift-native` (`0.138`, matching `cit`'s workspace pin) under `#[cfg(not(target_family = "wasm"))]` and writes emitted bytes directly into `cit::JitPageArena` via `try_alloc_exec_with_class` + `cit::reloc`.

**Rejected alternative:** Using `cranelift-jit::JITModule` (as `icicle-jit` does). It lacks dual-VA W^X slab pooling, live atomic XMC/CMODX branch chaining, reverse-edge unchaining/quarantine, signal-safe `HostPcMap` recovery tables, QSBR reclamation, and `wasm32` dynamic Wasm JIT, forcing a second incompatible runtime or whole-module purges.

---

## 6. Decision 5: Explicit `SystemOverlaySpec` & `gndli-sleigh` Boundary

Upstream Ghidra SLEIGH specs (Apache-2.0, commit `c5dfd33`) give Gondeli broad multi-ISA decoding and user-space semantics, but they intentionally omit or stub privileged/microarchitectural behavior (`2,808` sum of per-architecture unique uncommented `define pcodeop` declarations across `x86`, `AARCH64`, `ARM`, and `RISCV`, plus `49` cataloged semantic gaps in [qemu_tcg_vs_sleigh.md](../audit/qemu_tcg_vs_sleigh.md)).

- **No silent forks of `.slaspec`/`.sinc`:** Upstream Ghidra processor specs are consumed as clean-room external data assets. Every missing or divergent semantic (privileged sysregs/CSRs, MMU/TLB shootdowns, exceptions/IRQs, exclusive monitors, `REP` fault atomicity, `x86` `AF`/`CPUID`, `ARM` `ITSTATE`/`TB` interworking/`PC+4`/`PC+8`, `RISC-V` `x0`, FPU rounding/NaN/FTZ/`f80`, cache barriers, scratch registers, and `CALLOTHER` handlers) is declared in an explicit, versioned **`SystemOverlaySpec`** (`ovl.<arch>.<slug>`).
- **Content-addressed invalidation:** `Decoder::spec_digest()` hashes both the compiled SLEIGH spec and the attached `SystemOverlaySpec`, feeding directly into `LiftKey`. Any overlay change automatically invalidates cached lifts and JIT blocks.
- **SLEIGH backend selection:** Per the empirical benchmark in [sleigh_and_lift_design.md](../research/sleigh_and_lift_design.md), `gndli-sleigh` hides the compiler/runtime behind a private `SleighBackend` facade trait implementing the frozen `Decoder` contract ([CONTRACT_W1.md](../CONTRACT_W1.md) §3.2):
  - **Wave 1 primary:** `wazabin-sleigh` (`0.1.15`, `MIT`, crates.io, `edition = "2024"`, declares MSRV `1.85` with effective MSRV `1.88` via non-optional `wazabin-jstd 0.2.2` and `pest 2.9.7`, still `<= 1.95`; decision-tree matcher, `serde` on `CompiledSpec`, arbitrary-width `ContextBytes`, multi-space/`wordsize`) + precompiled `serde` spec cache (keeping test/runtime RSS low) + thin XML `.ldefs`/`.pspec`/`.cspec` reader. Compiles all 6 tested Ghidra `c5dfd33` specs (`x86-64`, `x86`, `AARCH64`, `ARM8_le`, `riscv.lp64d`, `mips32le`) and checks on `wasm32`.
  - **Wave 1 fallback:** `icicle-emu` `sleigh-*` (`ee87d6c`, `MIT OR Apache-2.0`) with a 3-patch vendor (multi-space/`wordsize` for RISC-V `csreg`, `MAX_REG_SIZE > 16` for `YMM`/`ZMM`, and `serde` serialization), kept as fallback because upstream `sleigh-compile 0.3.0` currently rejects `riscv.lp64d.slaspec`.
  - **Wave 2+ additive:** Clean-room `.sla` v4 binary reader alongside `.slaspec` compilation.

---

## 7. Decision 6: Clean-Room OSS License Firewall

All Gondeli-authored code is dual-licensed `MIT OR Apache-2.0`. External projects fall into five strict tiers:

| Tier | Projects / Licenses | Policy |
| --- | --- | --- |
| **Direct Cargo Dependencies (Permissive)** | `cit` (`0.1.0`, `MIT OR Apache-2.0`), `wazabin-sleigh` (`0.1.15`, `MIT`), `egg` (`0.11.0`, `MIT`; permissive `MIT`/`Apache-2.0` deps), `LibAFL` core (`libafl`/`libafl_bolts` `0.16.1`, `MIT OR Apache-2.0`, optional), `gdbstub` (`0.7.10`, `MIT OR Apache-2.0`, optional), `cranelift-{codegen,frontend,native}` (`0.138`, `Apache-2.0 WITH LLVM-exception`), standard `MIT`/`Apache-2.0`/`BSD-2-Clause`/`BSD-3-Clause`/`ISC`/`Zlib` crates | Allowed in `Cargo.toml`. Never enable copyleft-wrapping sub-crates (e.g., `libafl_qemu`, `libafl_unicorn`). Note: `icicle-emu` (`ee87d6c`) is `MIT OR Apache-2.0` via root `LICENCE-MIT`/`LICENCE-APACHE`, though member `Cargo.toml`s omit `license =`; pin by commit and record attribution if adopted (and ignore `icicle-emu/icicle` `4f553f2`, which is an unlicensed paper-artifact wrapper with uninitialized submodules). |
| **Conditional / Weak-Copyleft Review** | `egglog` (`3.0.0`, `MIT` itself, **but** carries non-optional normal transitive dependency `im-rc 15.1.0` under `MPL-2.0+`, weak file-level copyleft) | **Resolved (Wave 4 — rejected).** Replaced by a clean-room `MIT OR Apache-2.0`, `wasm32`-clean stratified-Datalog engine in `gndli-query` (`0be3f05`/`c95d6c6`). Neither `egglog` nor `im-rc` (`MPL-2.0+`) is present in `Cargo.lock`; all 151 default / 152 `--all-features` resolved packages are strictly permissive. |
| **Apache-2.0-Only References** | `Ghidra` (`c5dfd33`, `Apache-2.0` + `NOTICE`), `kuna` (`da91e5e`, `Apache-2.0` only + BSD/ZPL attributions in `NOTICE`) | Clean-room reference and external data specs only. Do **not** copy source files verbatim into Gondeli's `MIT OR Apache-2.0` crates (which would strip the `MIT` option). |
| **Permissive Non-Rust References** | `Renode` (`MIT`), `rr` (`MIT`), `sleigh-rs` (`fdb9631`, `MIT`), `Wasmtime`/`Winch` (`Apache-2.0 WITH LLVM-exception`), `angr`/`SAILR` (`BSD-2-Clause`) | Conceptual/architectural reference (or external tool like `wasmtime` `52.0.1`). |
| **Strict Copyleft Firewall** | `QEMU`, `Unicorn`, `Qiling`, `PANDA`, `rev.ng`, `Rizin`, `rz-ghidra`, `GDB` (GPL / LGPL / AGPL families) | **Zero copied code, zero linked libraries, zero translated algorithms.** Conceptual/published-paper reference only, plus external out-of-process oracle binaries (e.g., static-pie `qemu-user` `11.1.4` stored strictly outside the repo) for T2 differential tests. |

Enforcement: `scripts/lint_hygiene.py` scans every tracked text file for copyleft license headers, copyleft SPDX tags, missing `license.workspace = true`, and internal/personal paths. Wave 1 adds `cargo-deny` in CI to audit the transitive Cargo dependency graph automatically.

---

## 8. Decision 7: Distilled Clean-Room Engineering Learnings

1. **One semantic IR for static and dynamic eliminates drift:** Translating to P-Code once (augmented by explicit `SystemOverlaySpec` entries) prevents the classic bug where a decompiler assumes one flag/mode semantics while the emulator executes another.
2. **Separate code generation from executable-memory runtime:** Keeping Cranelift (`cranelift-codegen`) purely as a byte emitter and delegating W^X, live patching, PC maps, and QSBR to `cit` avoids duplicating fragile OS/cache-coherency code across tiers and unlocks dynamic `wasm32` JIT.
3. **Transactional state enables safe automation:** Agents and speculative deobfuscation passes inevitably make wrong guesses. Making every `ProgramDb` mutation transactional with checksummed WAL revisions turns bad guesses into cheap `rollback()` calls instead of corrupted databases.
4. **Never hide unknowns behind `void *`, silent `.ok()`, or NOP stubs:** Replacing unresolved cyclic types with `void *` silently destroys downstream decompilation; silently skipping `CALLOTHER` or swallowing `Err(_)` produces plausible-looking wrong traces. Represent uncertainty explicitly (`TypeId`, `ExecutionFidelity`, `Confidence`, `F0`–`F5`).
5. **Bound every analysis, compile, and execution path:** Unbounded recursion, mega-functions, e-graph explosion, and runaway fuzzing inputs cause OOMs and stack overflows. Slice oversized functions on basic-block boundaries, saturate e-graphs with node/iteration limits, run Cranelift under `with_compile_stack`, enforce `icount` fuel and `QsbrTimeout`, cap files at `< 1,200` LOC, and gate tests with `check_rss.py --max-mb 1024`.
6. **Build `wasm32` portability in from Commit 0:** Once host threads, POSIX signals, or filesystem paths leak into L0–L2, porting to the browser requires a rewrite. Keeping `gndli-core`, `gndli-sleigh`, and `gndli-ir` compiling on `wasm32-unknown-unknown` in CI from Wave 0 keeps portability cheap — and allows `gndli-emu`/`gndli-jit` (`cit::wasm`) to follow cleanly in Wave 3.
7. **Earn zero-agent quality before adding agents:** Agents amplify a strong decompiler; they cannot rescue a broken one. Prioritize CFG/ABI accuracy, SAILR optimization reversal, layered region structuring (`CollapseStructure` + recursive region structurer + bounded comb fallback), call-graph wavefront + affinity batching, Super-CFG control-flow-flattening recovery, L0/L1/L2 recompilation gates, and blind 3-way evaluation before layering compact MCP v2 agents on top.
8. **Default to deterministic virtual time; make MTTCG opt-in:** Rehosting bugs and TTD require bit-exact repeatability. Ordering all multi-chip events by `(SimTime, chip_id, device_id, seq)` guarantees identical runs across hosts and enables `< 1 ms` CoW checkpoint replay; multi-threaded JIT throughput remains available as an explicit mode protected by `QsbrDomain` and `membarrier(SYNC_CORE)`.
9. **Verify with honest benchmarks and differential oracles:** Synthetic microbenchmarks and self-authored unit tests miss subtle bugs and constant-folding bias. Adopt runtime-opaque inputs with bit-for-bit verified outputs (modeled on `cit/scripts/bench_honest.py`), T2 ISA differential suites against native CPU/`qemu-user`, and adversarial self-tests for hygiene/RSS scripts (T5).
10. **Prefer P-Code injection and patchable hook sites over per-instruction callbacks:** Breaking JIT translation blocks for every breakpoint or coverage edge destroys throughput. Injecting fuzzing/sanitizer instrumentation directly at P-Code level and toggling breakpoints via `cit` zero-overhead patchable hook sites preserves full JIT speed when inactive.

---

## 9. Consequences, Trade-Offs & Open Risks

| Risk / Trade-Off | Impact | Mitigation | Target Wave |
| --- | --- | --- | --- |
| **Rust MSRV `1.95+`** (driven by `cit`, and `1.93.1+` for `LibAFL`) | Excludes older distro Rust compilers. | Documented in root `Cargo.toml`; CI installs `1.95+` (current toolchain `1.100.1`). | Wave 0 (done) |
| **`cit` platform limits** (MT `x86_64` `INT3` XMC is Linux-glibc only; `MAX_LIVE_XMC_RX_RANGES = 256`; no `create_pc_map()` on macOS/Windows; no direct chaining on `riscv64`) | Breakpoints/fast-mem vary slightly by host OS. | Size slabs `256 KiB`–`1 MiB`; fall back to `ChainTargetTable` / re-lift on unsupported hosts; use explicit SoftMMU TLB when `create_pc_map()` is `None`. | Wave 3 |
| **SLEIGH long-tail `CALLOTHER`s** (`2,808` sum of per-arch unique ops across 4 ISAs) | Exotic SIMD/vendor ops trap initially. | Prioritize ~120–160 boot/user-space ops; fail closed as `Unmodeled` with clear diagnostic; grow overlays via T2 corpus. | Waves 1–4 |
| **Tier-1 stencil maintenance** (offline `clang` generation) | Requires regenerating `.stencils` when stencil `.c` changes. | Hermetic CRC32 verification in `build.rs` (no `clang` needed during normal builds); commit verified manifests alongside `.c`; `riscv64` skips straight to Tier-2. | Wave 3 |
| **Transitive dependency license drift** | Adding a crate could accidentally pull a copyleft or unverified transitive dep. | `scripts/lint_hygiene.py` + Wave 1 `cargo-deny` CI gate. | Wave 1 |

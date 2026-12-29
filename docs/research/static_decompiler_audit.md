# Static Analysis, Decompiler, IR & Query Landscape Audit

**Status:** Wave 0 Research Deliverable  
**Scope:** Architectural audit informing `gndli-ir` (Layer 2), `gndli-decomp` (Layer 2), and `gndli-query` (Layer 4). For SLEIGH compilation, decoding, and lifting (`gndli-sleigh`, `gndli-lift`), see [sleigh_and_lift_design.md](./sleigh_and_lift_design.md).  
**Target License:** `MIT OR Apache-2.0` (strictly clean-room pure Rust, `wasm32-unknown-unknown` compatible for `gndli-core`, `gndli-sleigh`, and `gndli-ir`).

---

## 1. Clean-Room Firewall & License Matrix

Gondeli is dual-licensed `MIT OR Apache-2.0`. Permissive `MIT` crates and `MIT OR Apache-2.0` crates may be used directly as Cargo dependencies. `Apache-2.0`-only crates may **not** have source code copied or vendored into `MIT OR Apache-2.0` files (doing so would invalidate the `MIT` option); they are audited strictly as clean-room references or external differential oracles (or isolated behind dedicated `Apache-2.0` data packages with `NOTICE` preservation). Copyleft and proprietary systems are audited **strictly at the public-documentation and academic-paper level** — zero source code is inspected or copied.

| System | Ref Version / Commit | Exact License | Audit Mode | Gondeli Role |
| --- | --- | --- | --- | --- |
| **Ghidra Decompiler** | `c5dfd33` (2026-12-23) | `Apache-2.0` (+ U.S. Gov `NOTICE`) | Clean-room reference (no verbatim copy) | Pass-order & semantics reference; external diff oracle; `.slaspec` corpus |
| **`Noelo-Lab/kuna`** | `da91e5e` (2026-12-24) | `Apache-2.0` ONLY (`publish = false`) | Clean-room reference (no verbatim copy) | Phase/determinism reference; external blind-eval & `.sla` oracle |
| **Binary Ninja (BNIL)** | Public docs / talks | Proprietary (commercial) | Conceptual / public docs only | Multi-tier IL & stack-layout abstraction ideas |
| **angr + SAILR** | USENIX Security 2024 | `BSD-2-Clause` | Conceptual / paper only | Goto-aware deoptimization & region structuring |
| **rev.ng** | Public docs / papers | `GPL-2.0` (core) / commercial Studio | Conceptual / paper only (**no code**) | Model SSOT, Combing, typed pre-emission AST (`clift`) |
| **Rizin / RzIL** | Public docs | `LGPL-3.0` | Conceptual / public docs only (**no code**) | Pure-expression vs effect-op IR split |
| **`egg`** | `0.11.0` (crates.io) | `MIT` (checked deps `MIT`/`Apache-2.0`) | Direct Cargo candidate | Bounded algebraic/MBA e-graph |
| **`egglog`** | `3.0.0` (crates.io) | `MIT` (**transitive `im-rc 15.1.0` is `MPL-2.0+`**) | Cautious / Wave 4 eval | Unified e-graph + Datalog engine (flag `MPL-2.0+` weak file-level copyleft vs custom Datalog) |
| **CodeQL / Soufflé / Joern** | Public docs / papers | Commercial+MIT / UPL-1.0 / `Apache-2.0` | Conceptual only | CPG schema & stratified Datalog query semantics |

*Note on `kuna`'s `NOTICE` audit:* All 16 crates under `kuna/decompiler/` inherit `license = "Apache-2.0"`. Its root `LICENSE` is `Apache-2.0`, and `NOTICE` records ports/data from Ghidra 12.1.2 (`Apache-2.0`), angr (`BSD-2-Clause`), Vineflower 1.12.0 (`Apache-2.0`), Kotlin/protobuf (`Apache-2.0`/`BSD-3-Clause`), Android NDK JNI (`Apache-2.0`), `deark` (`MIT`), `windows-rs` (`MIT`), and `mingw-w64` (public domain / `ZPL-2.1`, explicitly excluding copyleft WIDL headers). Because it is `Apache-2.0`-only and `publish = false`, Gondeli does not vendor or copy code from it.

---

## 2. Ghidra C++ Decompiler

Audited at `Ghidra/Features/Decompiler/src/decompile/cpp` (`c5dfd33`, 241 tracked regular files). Note: in Ghidra HEAD there is no `typegrp.cc`; `TypeFactory` resides in `type.cc`/`type.hh` while the Ghidra bridge lives in `typegrp_ghidra.cc`, supplemented by `unionresolve.cc`.

### 2.1 Core Modules & Key Mechanisms

| Module | LOC | Core Responsibility & Mechanism |
| --- | ---: | --- |
| `heritage.cc` | 2,877 | Staged, per-space SSA construction (`HeritageInfo::delay`, `deadcodedelay`). Tracks heritaged address ranges in `LocationMap`, inserts `CPUI_MULTIEQUAL` (phi) and `CPUI_INDIRECT` (conservative call/aliasing effects), and records `LoadGuard` ranges fed by value-set analysis (VSA) to prevent speculative dead-store removal across indexed stack/global reads. |
| `coreaction.cc` | 6,163 | Orchestrates the `ActionDatabase::universalAction` nested fixed-point pipeline (see §2.2). |
| `ruleaction.cc` | 11,235 | Local peephole rewrite rules (`143` `class Rule*` declarations in `ruleaction.hh`), partitioned into `oppool1` (main algebraic/flag/bitfield/subvar/div-opt normalization), `oppool2` (pointer/struct/stack-varnode folding), and `cleanup` (late presentation & bitfield/string-copy rules). |
| `blockaction.cc` | 2,375 | `CollapseStructure`: schema-based CFG reduction over `FlowBlock` mirrors (never mutating P-Code except recording deferred condition negations). |
| `type.cc` / `typeop.cc` / `unionresolve.cc` | 5,245 / 2,762 / 1,300 | 18-level `type_metatype` lattice (`metatype.hh`, `TYPE_PARTIALUNION = 0` most specific up to `TYPE_VOID = 17` least specific; `TYPE_UINT = 13` beats `TYPE_INT = 14`, `TYPE_UNKNOWN = 15`, `TYPE_SPACEBASE = 16`). `TypeOp` subclasses define per-opcode forward/backward propagation for the 73 active `CPUI_*` opcodes (`1..=74`, skipping unused slot `45`; `CPUI_MAX = 75`). `unionresolve.cc` disambiguates overlapping union fields per access context. |
| `merge.cc` | 1,728 | Coalesces SSA `Varnode`s into `HighVariable`s using live-range interference (`Cover`). Strict order: required merges (`mergeAddrTied`, `mergeMarker` for `INDIRECT`/`MULTIEQUAL`, `mergeMultiEntry`), then speculative merges (`mergeOp` on `COPY`, `mergeAdjacent`, `mergeByDatatype`). |
| `printc.cc` | 3,556 | RPN/operator-precedence token-stream emitter over `Emit`, paired with `ActionMarkExplicit`/`ActionMarkImplied` (which decide whether a temporary is inlined into an expression tree or materialized as a local) and `ActionSetCasts`. |
| `fspec.cc` / `.cspec` | 5,951 | `ProtoModel` / `FuncProto`: calling-convention assignment rules, `extrapop`, `unaffected`/`killedbycall`/`likelytrash` register sets, stack growth direction, and compiler-specific `<callfixup>` / `<callotherfixup>` rules. |
| `inject_sleigh.cc` | 577 | `PcodeInjectLibrary` compiles small SLEIGH snippets for named `<callfixup>` (e.g., `__x86_return_thunk`, `__fentry__`, `mcount` in `x86-64-gcc.cspec`) and `<callotherfixup>` payloads. **Critical limitation:** Ghidra only supports named fixup payloads, not arbitrary per-address conditional P-Code injection. |
| FID / BSim | (Java) | FunctionID indexes normalized instruction/P-Code sequence hashes (full + specific + call-neighbor) to identify CRT/static library functions; BSim computes locality-sensitive hashing (LSH) vectors over dataflow subgraphs with pointer-size-specific weight tables. |

### 2.2 Exact `universalAction` Fixed-Point Structure (`coreaction.cc:5871-6160`)

```text
ActionRestartGroup("universal")  [global restart on new jump tables / stack-space discoveries]
 ├─ Setup: Start -> Constbase -> NormalizeSetup -> DefaultParams -> ExtraPopSetup
 │         -> PrototypeTypes -> FuncLink -> FuncLinkOutOnly
 ├─ ActionGroup("fullloop", repeat)
 │   ├─ ActionGroup("mainloop", repeat)
 │   │   ├─ Unreachable -> VarnodeProps -> Heritage -> ParamDouble -> Segmentize
 │   │   ├─ InternalStorage -> ForceGoto -> DirectWrite(true/false)
 │   │   ├─ ActiveParam -> ReturnRecovery -> CallModifiers -> RestrictLocal -> DeadCode
 │   │   ├─ DynamicMapping -> Spacebase -> NonzeroMask -> InferTypes -> RestructureVarnode
 │   │   ├─ ActionGroup("stackstall", repeat)
 │   │   │   └─ oppool1 (RuleEarlyRemoval .. RuleDoubleOut + CPU extra rules)
 │   │   │      -> LaneDivide -> MultiCse -> ShadowVar -> Deindirect -> StackPtrFlow
 │   │   ├─ RedundBranch -> BlockStructure -> ConstantPtr
 │   │   ├─ oppool2 (RulePushPtr, RuleStructOffset0, RulePtrArith, RulePtrsubIterate,
 │   │   │           RuleLoadVarnode, RuleStoreVarnode)
 │   │   └─ DeterminedBranch -> Unreachable -> NodeJoin -> ConditionalExe -> ConditionalConst
 │   └─ LikelyTrash -> DirectWrite(true/false) -> DeadCode -> DoNothing -> SwitchNorm
 │      -> ReturnSplit -> UnjustifiedParams -> StartTypes -> ActiveReturn
 ├─ MappedLocalSync -> StartCleanUp -> cleanup pool (sign/const/split/string/bitfield rules)
 ├─ PreferComplement(true) -> StructureTransform(true) -> NormalizeBranches
 ├─ Merge cascade: AssignHigh -> MergeRequired -> MarkExplicit -> MarkImplied
 │                 -> MergeMultiEntry -> MergeCopy -> DominantCopy -> DynamicSymbols
 │                 -> MarkIndirectOnly -> MergeAdjacent -> MergeType -> HideShadow -> CopyMarker
 └─ LateDoNothing -> BlockStructure -> PreferComplement(false) -> StructureTransform(false)
    -> OutputPrototype -> InputPrototype -> MapGlobals -> DynamicSymbols
    -> NameVars -> SetCasts -> FinalStructure -> PrototypeWarnings -> Stop
```

`CollapseStructure::collapseInternal` runs `collapseConditions` (`ruleBlockOr` for `&&`/`||` folding) to fixpoint first, then scans in **output-determining** priority order: `ruleBlockGoto` -> `ruleBlockCat` -> `ruleBlockProperIf` -> `ruleBlockIfElse` -> `ruleBlockWhileDo` -> `ruleBlockDoWhile` -> `ruleBlockInfLoop` -> `ruleBlockSwitch`. Two rules (`ruleBlockIfNoExit`, `ruleCaseFallthru`) are deferred to a second scan after the primary cascade reaches fixpoint so they do not steal matches from two-arm or loop schemas.

### 2.3 Key Gaps to Avoid in Gondeli

1. **Co-mingled mutable fixed-point state:** Heritage, calls, types, and stack layout co-evolve inside one flat loop on a single mutable P-Code graph with implicit ordering dependencies (e.g., `ActionSpacebase` must precede `ActionInferTypes` and `ActionNonzeroMask`; `ActionMarkImplied` must precede general merging).
2. **Spurious ABI artifacts:** When a callee signature or `.cspec` is wrong, `in_*`, `unaff_*`, and `extraout_*` varnodes proliferate and poison callers.
3. **JVM/C++ IPC overhead:** Running Ghidra's decompiler out-of-process over XML/packed pipes incurs serialization latency, process-pool management, and memory-leak recycling overhead.
4. **No compiler-aware deoptimization:** `CollapseStructure` emits spurious `goto`s when GCC/Clang cross-jumping, tail duplication, or switch lowering disrupts standard single-entry/single-exit regions.
5. **No MBA/e-graph engine:** 143 greedy peephole rules suffer from phase-ordering sensitivity on nested mixed Boolean-arithmetic (MBA) expressions.

---

## 3. `Noelo-Lab/kuna`

Audited at commit `da91e5e` (`Apache-2.0` ONLY, 16 Rust crates, `edition = 2021`, `rust-version = 1.90`, `publish = false`).

### 3.1 Architecture & Pass Model

- **Two-tier boundary:** `kuna-analysis` (whole-binary preparation: ELF/PE/Mach-O markup, PLT/GOT, strings, DWARF, entry discovery, Listing in 1,024-row chunks with 4 KiB address-index pages, call-graph no-return fixpoint) emits flat `AnalysisOutput` facts. `kuna-decomp` (per-function) never scans the image; it reads only the **P0 Knowledge Plane**.
- **Explicit phase taxonomy (`P0`–`P9` + `deobf/` plane):**
  - `P0` Knowledge & configuration (orthogonal; survives rewinds; durable typed assertions `assert(phase, anchor, type, value, strength)` where `strength` is `HARD` or `HINT`).
  - `P1` Image & code partition; `P2` Flow & op-graph recovery.
  - **Band B (`P3`–`P6` mutual fixed-point band):** `P3` Definition web (SSA/heritage + rule pools), `P4` Call & prototype model, `P5` Value & type facts, `P6` Variable & storage model (`HighVariable`, merge, stack layout).
  - `P7` Region hierarchy (physically distinct mirror from the CFG, angr `RegionIdentifier`-derived).
  - `P8` Structured AST & goto quality: dual engine — Ghidra `CollapseStructure` fallback + angr Phoenix/SAILR primary + `guardarm` (breaks terminal-arm tie by earlier address layout *only* on detected unoptimized functions) + `loopcondhoist` (identifies true loop exit condition from layout/latch).
  - `P9` Surface rendering & refinement (`PrintC`, casts, strings, naming).
  - `deobf/` cuts across hooks (pre-flow, post-flow, `P3` rule pool, final audit).
- **8 feedback mechanism types (`a`–`h`):** local fixed-point, staged re-entry, budgeted global restart with persisted hints, reduced-pipeline sub-query (`stageJumpTable` on a cloned function), outer knowledge-store re-decompilation, speculate-validate-rollback (SAILR), automatic fallback re-run, plus address-grain worklist and object-grain lazy-dirty annotations.
- **SLEIGH toolchain:** `kuna-sleigh` (36,760 LOC, `.sla` reader + decode runtime, no compiler) and `kuna-slacomp` (10,131 LOC, `.slaspec -> .sla` replacement for `sleigh_opt`, with `embed-specs` feature for standalone/Wasm builds).
- **High-value engineering practices worth adopting clean-room:**
  1. **Ban unordered collections in `clippy.toml`:** `disallowed-types = "deny"` on `std::collections::HashMap` and `HashSet` (require `BTreeMap`/`BTreeSet`) so iteration order never causes non-deterministic decompiler output.
  2. **Tombstoned `SymbolStream`:** Avoids quadratic `O(N^2)` retain-by-name scans when registering `sub_<hex>` placeholders sharing length and prefix.
  3. **`relocrebase` for `ET_REL` / `.obj`:** Rebase and apply section relocations once at loader boundary so downstream passes never distinguish `.o` from linked images.
  4. **Overlapping DWARF stack locals (`kuna_dwarfstack`):** Group connected overlapping intervals into an exact-extent union (keeping single-type-at-one-offset reuse as one ordinary local).
  5. **Spec-to-code honesty checks (`make check-spec`):** Verify doc anchors and inline paths resolve to real source files.

### 3.2 Strengths & Gaps for Gondeli

- **Strengths:** Strong zero-agent readability (top-ranked on DecBench), fast native Rust single binary + Wasm build, tunable per-pass `--option` catalog (`kuna catalog --json`), Ghidra GUI backend swap, deterministic collections.
- **Gaps relative to Gondeli's requirements:**
  1. **License:** `Apache-2.0`-only (with `BSD`/`ZPL` attributions in `NOTICE`); cannot be vendored into `MIT OR Apache-2.0` crates.
  2. **Non-transactional analysis commit:** Its *stash -> flags -> gated commit* protocol mutates in place; a mid-commit error leaves partial facts applied and drains the stash, making load unretryable. Also, flags set after `read symbols` silently no-op.
  3. **No live incremental/agent loop:** Intentionally omits MCP in favor of one-shot `decompile-project` CLI dumps. There is no transactional `ProgramDb` with revision-scoped invalidation, provenance tracking, or bidirectional caller/callee mutation.
  4. **No unified execution substrate:** Static-only (no JIT, SoftMMU, TTD, concolic engine, or full-system multi-chip rehosting), so indirect jumps, runtime packers, and F3+ witness verification remain outside the engine.
  5. **Legacy port footprint:** Inherits Ghidra's C++ Band-B coupling and 46.9k LOC SLEIGH engine; the `quality` command measures structuring quality without closing a general speculate-validate-rollback loop across all passes.

---

## 4. Binary Ninja (BNIL), angr + SAILR, rev.ng & Rizin / RzIL

### 4.1 Binary Ninja (BNIL — Conceptual)

Binary Ninja cleanly separates lifting from analysis via four progressive IL tiers:

| Tier | Stack Representation | Abstraction Boundary | Primary Consumer |
| --- | --- | --- | --- |
| **Lifted IL** | Raw `push`/`pop`, raw flags | 1:1 arch instruction semantics, no dataflow | Lifter authors & debugging |
| **LLIL / LLIL SSA** | Byte offsets (`rsp - 8`) | NOPs stripped, flags folded; registers versioned | Arch-level analysis, dynamic trace lifting |
| **MLIL / MLIL SSA** | Discrete typed stack vars (`var_10#1`) | **Stack-as-memory disappears** for non-escaping slots; explicit `MemorySSA` version for escaping/heap loads/stores | Dataflow, type inference, vuln queries, SMT |
| **HLIL** | Scoped C declarations | Structured AST (`if`/`while`/`switch`), expressions folded | Rendering & human/agent reading |

**Takeaway for Gondeli:** Separating stack-slot promotion from raw P-Code (`L0: P-Code` -> `L1: Mid-IR SSA` with explicit `MemoryVersion` and promoted locals -> `L2: Region/AST`) is dramatically cleaner than Ghidra's single mutated P-Code graph. `gndli-emu` / `gndli-jit` consume `L0` directly; `gndli-ir` and `gndli-query` operate on `L1`; `gndli-decomp` lowers `L1 -> L2`.

### 4.2 angr + SAILR (Conceptual / USENIX Security 2024)

angr lifts to `AIL` (`ailment`), runs modular optimization passes in `clinic`, identifies regions via `RegionIdentifier`, and structures via **SAILR** (*"Ahoy SAILR! There is No Need to DREAM of C"*, Basque et al., USENIX Security 2024).

- **Core insight:** Eliminating *all* `goto`s is an anti-goal (real C code — e.g., Linux kernel cleanup paths — contains legitimate `goto`s). *Spurious* `goto`s arise primarily because optimizing compilers transform clean source CFGs into irreducible or multi-entry shapes.
- **Compiler-aware deoptimization passes (pre-structuring):**
  1. **Cross-jump reversion:** Un-merge identical tail blocks combined by code-size optimization.
  2. **Jump-threading / tail-duplication reversal:** Restore shared merge/dispatch points before pattern matching (and selectively undo eager returns when splitting or duplicating eliminates a spurious `goto`).
  3. **Constant depropagation:** Undo aggressive constant folding across phi edges that hides the original branch variable.
  4. **Switch-lowering recovery:** Reconstruct unified `switch` statements from cascaded binary-search branches and partial jump tables.
  5. **Boolean/edge virtualization & recursive structuring:** Structure nested regions recursively; score candidate edits with **speculate-validate-rollback** (apply deopt pass -> re-structure region -> keep only if goto count / structural cost strictly improves, bounded by a duplication budget).

### 4.3 rev.ng (Conceptual / Paper Level Only)

- **Model-driven SSOT:** All ground truth (segments, functions, prototypes, types, user annotations) lives in one structured, versioned model; every mutation triggers deterministic dependency invalidation across cached pipeline artifacts. Gondeli adopts this directly via `gndli-core::ProgramDb` + `RevisionId`.
- **`restructure-cfg` (Combing — Gussoni et al., *"A Comb for Decompiled C Code"*):** Pattern-independent, goto-free structuring that strategically clones blocks to flatten unstructured graphs into layered "comb"/diamond regions, avoiding the exponential boolean reaching-condition blowup of DREAM (cutting cyclomatic complexity ~40–50% vs DREAM/Ghidra on complex functions, at the cost of modest code duplication).
- **`clift` (MLIR dialect):** A typed, AST-like IR strictly *before* text emission that runs high-level rewrites (implicit cast elision, local scope tightening, forward variable refinement) cleanly without regex/string hacking. Gondeli mirrors this as an explicit typed `AstFunc` layer in `gndli-decomp` before C/Rust printing.

### 4.4 Rizin / RzIL (Conceptual Only)

Modeled on BAP Core Theory / BIL, RzIL enforces a strict top-level syntactic split between:
- **Pure expressions:** Strictly side-effect-free evaluations yielding statically sized bitvectors or booleans.
- **Effect operations:** State transitions (register writes, memory stores, control-flow jumps, `CALLOTHER` traps, explicit sequencing).

**Takeaway for Gondeli:** Separating pure `Expr` nodes from stateful `Effect` statements in `gndli-ir` makes CSE, dead-expression elimination, e-graph equality saturation, and taint propagation trivially sound — pure subtrees can be rewritten, deduplicated, or reordered without checking side effects.

---

## 5. `egg` / `egglog` & `GNDQL` Query Semantics

| Crate | Version | License | Role |
| --- | --- | --- | --- |
| `egg` | `0.11.0` | `MIT` (checked deps `MIT`/`Apache-2.0`) | Pure-Rust equality saturation (e-graphs) over typed `Language` terms |
| `egglog` | `3.0.0` | `MIT` (**non-optional `im-rc 15.1.0` is `MPL-2.0+`**) | Unified e-graph + Datalog engine (relational rules, union-find, lattice merges, `function` tables, semi-naive evaluation) |

> **Transitive license caveat on `egglog 3.0.0`:** Although `egglog` itself is `MIT`, it carries a non-optional normal dependency on `im-rc 15.1.0` (`MPL-2.0+`, weak file-level copyleft). `MPL-2.0+` is combinable in an `MIT OR Apache-2.0` Rust binary as an unmodified crate (not strong copyleft), but introduces notice/source-availability obligations if modified and may be disallowed by strict permissive-only `cargo-deny` policies. `egg 0.11.0` (with `symbolic_expressions`, `symbol_table`, `quanta`) has purely permissive `MIT`/`Apache-2.0` deps and is safe for Wave 2A.

### 5.1 Bounded E-Graphs in `gndli-ir`

- **Scope strictly to pure bitvector/boolean/flag expression trees** (not whole-function CFGs). E-graphs excel at removing phase-ordering bugs in flag recovery (`(SF != OF) || ZF`), division-by-constant magic multipliers, rotate/bswap idioms, and MBA simplification (e.g., `(x | y) - (x & y) -> x ^ y`, `(x ^ y) + 2 * (x & y) -> x + y`, `~(x ^ y)` identities).
- **Hard resource bounds (non-negotiable for `< 1,024 MiB` RSS):** Configure `Runner` with explicit `with_node_limit(4_096)`, `with_iter_limit(12)`, and `with_time_limit(Duration::from_millis(25))` per function/expression batch (configurable). On cap hit, extract the best-known term and tag the expression with `RewriteBudgetExhausted` provenance (never panic or hang).
- **Width-tagged bitvector soundness:** Every e-graph term carries explicit bit-width (`u16`). Every rewrite rule must be width-preserving and verified across edge widths (`1, 8, 16, 32, 64, 128`) in T1 property tests (and optionally SMT-checked offline).
- **Feature-gate in `gndli-ir`:** Gate behind `#[cfg(feature = "egraph")]` (default on host after confirming `wasm32-unknown-unknown` build compatibility and RSS impact in Wave 2A).

### 5.2 `GNDQL` Semantics (`gndli-query`)

Borrow the strongest invariant from each reference query engine:
- **CodeQL:** Declarative, strongly typed predicates over immutable program relations, supporting transitive closure (`+`, `*`) and reusable taint-tracking configurations (source, sink, sanitizer, additional flow step).
- **Soufflé:** Stratified negation, semi-naive bottom-up fixpoint evaluation, guaranteed termination on finite domains, lattice aggregations.
- **Joern:** Unified **Code Property Graph (CPG)** merging AST (`gndli-decomp`), CFG (`gndli-lift`), PDG/SSA def-use + `MemorySSA` (`gndli-ir`), and call graph (`gndli-core`).

**Design recommendation:** Materialize `ProgramDb` + `gndli-ir` `MidFunc` facts as indexed relations (`Def`, `Use`, `Phi`, `CallEdge`, `CfgEdge`, `Load`, `Store`, `TypeOf`, `StringRef`, `UserOp`, `SegmentPerm`, `Provenance`) keyed by `RevisionId`. In Wave 4, evaluate executing `GNDQL` on **`egglog 3.0.0`** (weighing its non-optional `MPL-2.0+` transitive dependency `im-rc 15.1.0` and `wasm32` bundle size; keep strictly feature-gated or wait for upstream replacement if strict permissive-only `cargo-deny` is enforced) **versus** a thin, clean-room, `MIT OR Apache-2.0`, `wasm32`-clean stratified-Datalog engine sharing the same relation schema (e.g., semi-naive bottom-up fixpoint over `BTreeSet` tuples — ~1,000–1,500 LOC, zero transitive copyleft). Critically, every `GNDQL` match produces a typed **`F1` finding** (path + evidence), which `gndli-query` can automatically hand to bounded concolic execution / `gndli-emu` to promote to **`F3`** (concrete witness) — never labeling an unexecuted `F0`/`F1` match as proven.

---

## 6. Clean-Room Decompilation Quality Gates & Orchestration

Distilled high-level engineering principles for `gndli-core`, `gndli-decomp`, `gndli-query`, and `gndli-agent`:

### 6.1 Transactional SSOT & Cache Discipline
- All edits (symbols, prototypes, types, struct/union/enum layouts, comments, bookmarks, flow overrides) commit through a single `ProgramTx` (`gndli-core`), appending a checksummed WAL frame before advancing `RevisionId`. `Drop` auto-rolls back uncommitted transactions.
- **Crash-safe WAL rotation:** Append synchronously per commit -> rename active WAL to `.rotated` -> write snapshot to `.tmp` -> atomic rename -> delete `.rotated`. On restart, replay `.rotated` + active WAL over the latest snapshot.
- **Synchronous invalidation:** Every downstream cache (`LiftCache`, `MidIrCache`, `DecompCache`, `QueryCache`) is keyed by `RevisionId` (or per-entity content digest), eliminating stale reads after symbol/type edits.
- **Strict lock ordering:** Enforce a single total lock order (e.g., `TxLock -> WorkerPoolDrain -> DbSnapshotLock -> StorageLock`) to eliminate AB-BA deadlocks between concurrent readers and checkpoint writers. Prefer immutable snapshots (`Arc`/COW) so readers never block checkpoints.

### 6.2 Authentic Typing (Zero Synthetic `void *` Shortcuts)
- Every formal parameter, return value, local variable, struct, union, enum, constant equate, and global/MMIO symbol is typed directly in `ProgramDb`.
- Never auto-promote untyped pointers to `void *`. A **post-mutation validator** rejects `void *` whenever the pointer is dereferenced at fixed field offsets (while allowing genuinely opaque handles such as `memcpy`/`free` arguments).
- Self-referential structs resolve through `TypeId` indirection (never `void *` collapse or unbounded recursion).
- **Honest provenance:** Every symbol/type carries `ProvenanceKind` (`Loader`, `StaticAnalysis`, `SignatureMatch`, `User`, `Agent`, etc.) and `Confidence (0..=10_000)`. Placeholder names (`sub_<addr>`) never count as user/agent-reversed, and automated cleanup never fabricates placeholder labels masquerading as ground truth.

### 6.3 Oversized Functions & Semantic-Collapse Detection
- Never bail prematurely to raw disassembly on large or compiler-generated functions. Use a single uniform per-function timeout ceiling (fast functions finish in milliseconds; avoids double-penalty retry loops) and bounded memory caps.
- When exporting or passing an oversized function to an agent, **slice strictly on basic-block boundaries** (respecting a configurable byte/op budget per slice) so expressions and control-flow edges are never split mid-statement.
- **Semantic-collapse detector:** Flag functions that (a) collapse to empty `void f(void) { return; }` despite non-trivial lifted ops, (b) show caller/callee arity mismatches, or (c) exceed `20%` `in_*`/`unaff_*`/`extraout_*` temporary ratio. Route flagged functions back to calling-convention inference or `.cspec`/spec-issue healing instead of accepting garbage output.

### 6.4 7-Stage ISA-Neutral Super-CFG CFF Unflattening
Operate purely on P-Code / `MidFunc` (zero hardcoded target opcodes, instruction widths, or status registers):
0. **Fast telemetry gate (`< 5 ms`):** Measure `BranchInd`/`CallInd` ratio vs total control-flow ops plus section entropy (`> 7.2` bits/byte). Clean binaries exit immediately.
1. **Runtime unpacking & constructor execution:** Emulate priority-ordered `.init_array`/`.ctors` (or W^X transition to OEP for packed binaries) in `gndli-emu`, committing decrypted pages as non-destructive `Overlay` segments in `ProgramDb`.
2. **Contiguous block clustering & Super-CFG sieve:** Cluster blocks from roots (`.eh_frame` FDEs + entry discovery) up to `Return`, extended by in-cluster xrefs. Collect pointer-sized constants and PC-relative refs landing in the cluster to form `G = (V, E_super)`.
3. **Bounded block-level symbolic probing & opaque-predicate pruning:** Evaluate `BranchInd`-ending blocks over small register subsets (`|S| <= 3`) using pure-Rust bitvector simplification; prune constant-false (opaque) targets before emitting edges.
4. **Backward SSA/P-Code condition slicing:** Slice backward from the `BranchInd` target selector (phi, conditional move, or branchless `(cond & (t1 ^ t2)) ^ t2`) to the defining comparison op.
5. **Non-destructive CFG transformation:** Apply `FlowOverride` / `JumpTable` records inside `ProgramDb` (zero on-disk binary mutation). Never claim arbitrary per-address conditional instruction patching; when an indirect-jump slot needs a dual-target conditional branch, represent it directly as a `MidFunc` / `BasicBlock` overlay edge (`CondTrue`/`CondFalse`).
6. **Re-structuring & verification:** Re-run `gndli-ir` + `gndli-decomp` and verify reduced cyclomatic complexity and L2 behavioral equivalence.

### 6.5 Call-Graph Wavefront & Affinity Batching
- Schedule functions bottom-up along the strongly-connected-component (SCC) condensation of the call graph (leaves first so callee prototypes propagate upward into callers).
- **Trivial fast path (`< 1 ms`):** Classify PLT/import stubs, single-jump thunks, nop routines, and trivial getter/setter pairs deterministically without consuming agent budget.
- **Affinity batching:** Pack tightly coupled callers, callees, and sibling functions into bounded context/echo budgets (e.g., `<= 140 KB` prompt, `<= 32` functions, bounded tool echo `<= 15 KB`) with RAII claim guards so panics or timeouts immediately return unclaimed work to the queue.
- **Catch-up waves:** Gate failures (compile errors, F3 divergence, spec fixes) re-enqueue affected functions with structured evidence attached.

### 6.6 F0–F5 Fidelity Rungs & Anti-Gaming (Harmonized with `HILLCLIMB.md`)

Aligned directly with [HILLCLIMB.md](../HILLCLIMB.md) §2:

| Rung | Security / Claim Verification (`gndli-query`) | Recompilation / Equivalence Lens (`gndli-decomp`) | Gate vs Guidance |
| --- | --- | --- | --- |
| **F0** | Claim/hypothesis stated with address reference (unverified) | Accounting: every non-exempt `ProgramDb` function maps to a compiled symbol + provenance note | **Gate** (accounting / no unverified claim labeled proven) |
| **F1** | Static CFG/dataflow path demonstrated in `GNDQL` | Structural: normalized SSA CFG, call edges, load/store width profile, constant set similarity | Guidance (recomp); baseline (query) |
| **F2** | Precondition/bounds checked via abstract interp or SMT | Symbolic: bounded-path effect equivalence (returns, stores, callee args); `Inconclusive` if budget hit | Guidance / soft gate |
| **F3** | Concrete witness input reproduces target behavior in `gndli-emu` / `gndli-system` | Differential emulation: identical outputs, memory effects, callee sequence, and symbolic MMIO trace (with shrunk counterexample) | **Hard gate** (any concrete divergence re-opens function) |
| **F4** | Witness replay confirmed deterministic under TTD (+ sanitizer/oracle) | Whole-program parity in sandboxed user-mode/emulator (stdout, exit code, trace) | **Hard gate** when runnable |
| **F5** | Patch/recompilation confirms root-cause elimination | Cross-target relink pinned to original addresses via linker script | Guidance (size delta) / release gate |

**Four anti-gaming invariants:** (1) Exporter is deterministic Rust producing byte-identical C across consecutive runs of the same `RevisionId`. (2) Agents have **no** write tool targeting exported C — they may only mutate `ProgramDb` via `ProgramTx`. (3) Exemption kinds (`Thunk`, `External`, `LibraryFid`, `IcfFolded`, `DeadCode`, `DataInCode`, `CompilerRuntime`, `OutOfScope`) derive solely from `ProgramDb` facts, never free-text labels. (4) `Inconclusive` on every rung counts as *unverified*, never `Pass`.

### 6.7 L0 / L1 / L2 Recompilation Gates

> **Contract harmonization note (resolved in `16e56e0`):** The initial draft of [HILLCLIMB.md](../HILLCLIMB.md) wrote `L0 (parse), L1 (compile), L2 (semantic-equiv)` in P1/T3. Standard recompilation grading is **one step stricter** because parsing without compiling catches nothing semantic, while compiling with `-c` catches neither link/ABI bugs nor crashes. `HILLCLIMB.md` was harmonized (retaining syntax-only parse as `L0-syntax`) to the following unambiguous ladder:
>
> - **`L0` (Compiles & accounts):** `cc -c` succeeds on every exported TU; F0 symbol accounting matches `ProgramDb` (via `object` / `goblin`, never parsing linker `.map` files).
> - **`L1` (Links & runs):** Built with `-Werror` (no `-Wno-*` suppressions); a generated harness links and invokes **every** exported function without crashing.
> - **`L2` (Same behavior):** Every exported function matches the original binary's outputs/effects on identical inputs (differential emulation or native/QEMU reference) and whole-program stdout/exit code match on `eval/corpus_gen/`.
> - **`L3` (Optional — blind semantic fidelity):** Names, parameter types, and locals scored against ground truth in a blind run.

### 6.8 Dogbolt-Style Blind 0-Agent 3-Way Evaluation

To guarantee `gndli-decomp` wins on intrinsic quality (not agentic patching):
- **Corpus:** `eval/corpus_gen/` (plus open-source C benchmarks such as coreutils/zlib/sqlite subsets) across `x86_64`, `aarch64`, `arm`/`thumb`, `riscv64`, `-O0/-O1/-O2/-O3/-Os`, stripped and unstripped.
- **Systems compared (0-agent, default settings):** Gondeli (`gndli-decomp`) vs Ghidra vs Kuna (plus Binary Ninja / Hex-Rays where available on Dogbolt).
- **Automated metrics:** `goto` count per 100 LOC, McCabe cyclomatic complexity, `in_`/`unaff_`/`extraout_` ratio, `void *` dereference count, cast density, AST/token edit distance to ground truth, L0/L1/L2 pass rates, and wall-clock time / peak RSS.
- **Blind protocol:** Strip tool headers/banners, shuffle system identities (`A`/`B`/`C`) per function with a deterministic seed stored separately, and grade readability/correctness with human and automated rubric judges.

---

## 7. Concrete Wave 2A Design: `gndli-ir` & `gndli-decomp`

### 7.1 `gndli-ir` Core Data Structures (Deterministic, Pure/Effect Split)

All maps/sets in `gndli-ir` use `BTreeMap`/`BTreeSet` (or dense `Vec`/slot-indexed arenas) — never `HashMap`/`HashSet`.

```rust
pub struct ValueId(pub u32);
pub struct ExprId(pub u32);
pub struct EffectId(pub u32);
pub struct MemVer(pub u32);
pub struct SlotId(pub u32); // Promoted local/stack/register storage slot

/// Pure, side-effect-free expression (bit-width explicit on every node).
pub enum PureExpr {
    Const { bits: u16, value: u128 },
    Value(ValueId),
    Unary { op: UnaryOp, bits: u16, arg: ExprId },
    Binary { op: BinaryOp, bits: u16, lhs: ExprId, rhs: ExprId },
    Select { bits: u16, cond: ExprId, then_val: ExprId, else_val: ExprId },
    Extract { low_bit: u16, bits: u16, src: ExprId },
    Insert { low_bit: u16, bits: u16, dst: ExprId, src: ExprId },
    Concat { bits: u16, hi: ExprId, lo: ExprId },
    Cast { bits: u16, kind: CastKind, src: ExprId },
    AddrOf(SlotId),
}

/// Stateful or control-flow effect.
pub enum EffectOp {
    Assign { dst: ValueId, expr: ExprId },
    Load { dst: ValueId, space: AddressSpaceId, addr: ExprId, size: u32, mem: MemVer },
    Store { out_mem: MemVer, in_mem: MemVer, space: AddressSpaceId, addr: ExprId, val: ExprId, size: u32 },
    Call { target: CallTarget, args: Vec<ExprId>, rets: Vec<ValueId>, in_mem: MemVer, out_mem: MemVer },
    CallOther { user_op: UserOpId, args: Vec<ExprId>, dst: Option<ValueId>, in_mem: MemVer, out_mem: MemVer },
}

pub struct PhiNode {
    pub dst: ValueId,
    pub incoming: Vec<(BlockId, ValueId)>, // Sorted by BlockId
}

pub struct MidBlock {
    pub id: BlockId,
    pub phis: Vec<PhiNode>,
    pub mem_phi: Option<(MemVer, Vec<(BlockId, MemVer)>)>,
    pub effects: Vec<EffectId>,
    pub term: Terminator, // Return, Jump, Branch { cond, t, f }, Switch { val, cases, default }, Indirect, Trap
    pub origin_range: AddrRange,
}
```

### 7.2 Exact Pass Ordering (Wave 2A)

1. **`P2` Lower (`gndli-lift -> gndli-ir`):** Translate P-Code `BasicBlock`s into `MidFunc`, expanding intra-instruction relative `Branch`/`CBranch` (`Constant` space) into sub-blocks, lowering explicit sub-register overlaps to `Extract`/`Insert`/`Concat`, and applying named `callfixup`/`callotherfixup` overlays.
2. **`P3a` Register & Unique SSA (Heritage):** Cytron et al. dominance-frontier phi placement + renaming over `register` and `unique` spaces; construct initial `MemorySSA` chain for `ram` and `stack`.
3. **`P3b` Stack Pointer Tracking & Slot Promotion:** Constant/affine SP tracking (resolving `extrapop` via `.cspec`), converting constant-offset non-escaping stack loads/stores into `SlotId` SSA values (BNIL LLIL->MLIL boundary). Guard escaping/indexed slots with `LoadGuard` ranges.
4. **`P3c` Simplification & Bounded E-Graph (Fixpoint, max 8 iters):** Copy/constant propagation, dead-effect/dead-value elimination (respecting `volatile` and `CallOther`), known-bits / nonzero-mask analysis, flag-idiom recovery (`Carry`/`SCarry`/`SBorrow` -> signed/unsigned comparisons), and optional bounded e-graph pass (`egg`, 4,096 nodes / 12 iters / 25 ms).
5. **`P4` Call & Prototype Resolution:** Bind known `ProgramDb` signatures (or infer candidate live-in args / live-out returns from `.cspec` register ordering); insert call-site `MemVer` barriers and trim `killedbycall` / `unaffected` artifacts. Run bottom-up across the call graph.
6. **`P5` Type Inference & Constraint Propagation:** Unification/lattice solver over `ProgramDb` `TypeId`s (mirroring Ghidra's specificity order: `Struct`/`Union`/`Array`/`Enum` > `Ptr` > `Float` > `Bool` > `Uint` > `Int` > `Unknown` > `Void`), respecting `HARD` locks (`User`/`Agent`/`DWARF`) and propagating pointer arithmetic into `PtrAdd` (array indexing) and `PtrSub` (struct field offset). Disambiguate overlapping unions per access context.
   - *Band-B feedback edge:* If `P4` or `P5` reveals a new stack slot, indirect-call target, or jump-table bound, re-run `P3b -> P5` (hard cap: 4 outer iterations).
7. **`P6` Variable Merging & Expression Folding:** Coalesce non-interfering `ValueId`s (`Cover` liveness) into typed `HighVar`s (required: address-tied, phi/indirect-linked; speculative: `Assign` copies, adjacent sub-pieces, matching types). Mark single-use pure expressions with no intervening alias hazard as `Implied` (inlined); keep multi-use or effect-crossing values `Explicit`.
8. **`P7` Pre-Structuring Deoptimization (SAILR):** On a cloned `CfgMirror`, run goto-aware deoptimizations (cross-jump reversion, tail/eager-return adjustment, constant depropagation, switch-lowering collapse) under a strict code-duplication cap (e.g., `<= 25%` node growth).
9. **`P8` Hybrid Structuring:**
   - *Note on terminology:* Instead of an undefined acronym, `gndli-decomp` implements a concrete, layered structurer over `CfgMirror` (recording deferred branch negations without mutating `MidFunc`):
     - **Wave 2A baseline:** Ghidra-style `CollapseStructure` cascade (short-circuit `&&`/`||` first -> goto/cat/if-then/if-else/while/do-while/inf-loop/switch -> deferred `if-no-exit`/`case-fallthru`, plus layout-based `guardarm` tie-breaking on unoptimized code).
     - **Wave 2B primary:** Recursive region structurer with SAILR speculate-validate-rollback (accept deopt only when residual `goto` count strictly decreases).
     - **Irreducible fallback:** Bounded Combing (rev.ng paper concept) for unstructured regions within the node-duplication cap; otherwise emit explicit, minimal `goto`s.
10. **`P9` Typed Pre-Emission AST & C/Rust Printer:** Lower structured regions + `MidFunc` into `AstFunc` (`AstStmt`, `AstExpr`), run AST-level polish (implicit cast elision, scope tightening, `for`-loop canonicalization, string-literal substitution for read-only char arrays, bitfield recovery, `!= 0` elision in boolean contexts), then emit deterministic ISO C11 (and optional Rust pseudocode) with source-map spans `(byte_range -> Address)` for CLI/Wasm UI/agent navigation.

### 7.3 Suggested Wave 2A File Budgets (`< 1,200` LOC/file)

- `gndli-ir/src/`: `lib.rs`, `ir.rs` (types/arenas), `lower.rs` (P-Code -> MidFunc), `dom.rs` (dominators/frontiers), `ssa.rs` (heritage + MemorySSA), `stack.rs` (SP tracking + slot promotion), `opt.rs` (peephole + known-bits + flag folding), `egraph.rs` (bounded `egg` pass), `types.rs` (lattice solver), `merge.rs` (`Cover` + `HighVar`), `verify.rs` (IR well-formedness checker).
- `gndli-decomp/src/`: `lib.rs`, `pipeline.rs` (scheduler + feedback budget + anomaly detector), `calls.rs` (ABI/prototype recovery), `mirror.rs` (`CfgMirror` + region tree), `deopt.rs` (SAILR passes), `structure.rs` (`CollapseStructure` + recursive region structurer + bounded comb fallback), `ast.rs` (typed pre-emission AST + polish passes), `print_c.rs`, `print_rs.rs`, `export.rs` (deterministic TU + header + provenance synthesis), `slice.rs` (basic-block boundary slicer).

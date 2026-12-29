# Gondeli v2-Ultra: Clean-Room Research & Quantitative Bottleneck Plan

- **Baseline:** commit `726f8a6` (all 14 crates implemented, `261/261` tests, `0` hygiene violations, `L0 152/152`, `L1 38/38`, `L2 38/38`, `10/10` `wasm32` crates, max file `1,183` LOC).
- **Date:** 2026-12-25
- **License:** `MIT OR Apache-2.0` (clean-room engineering only; zero copied copyleft or Apache-2.0-only source code).
- **Related Docs:** [ADR 0001](../adr/0001_architecture_and_learnings.md), [HILLCLIMB.md](../HILLCLIMB.md), [CONTRACT_W1.md](../CONTRACT_W1.md), [static_decompiler_audit.md](./static_decompiler_audit.md), [sleigh_and_lift_design.md](./sleigh_and_lift_design.md), [dynamic_emu_jit_audit.md](./dynamic_emu_jit_audit.md).
- **External Assets:** All SLEIGH/Ghidra/Kuna references below come from user-supplied `--processors-dir` / `$GONDELI_SLEIGH_DIR` (Ghidra 12.2, `Apache-2.0`) and Kuna 0.1.0 (`Apache-2.0`). Never embed external reference paths or copyleft code in `crates/` or `eval/`.

---

## Executive Summary & Top Priorities

Empirical measurements on `726f8a6` reveal five high-leverage bottlenecks where targeted, clean-room engineering unlocks the largest gains without breaking `L2 38/38`, `#![forbid(unsafe_code)]`, `wasm32`, or `< 1,200` LOC/file:

| Rank | Subsystem | Headline Gap (Measured) | Primary Root Cause | Target (v2-Ultra) |
| ---: | --- | --- | --- | --- |
| **1** | **Decompiler C11 (`gndli-ir`, `gndli-decomp`)** | `12,664` SLOC (vs Kuna `5,425`, Ghidra `6,532`); `6,391` casts (vs `706`/`826`); `15` `for` loops; `0` `arr[i]`; `308` fields (vs `729`) | `stack.rs:341` `OUTGOING_ARG_WINDOW = 64` blocks small-frame promotion; `Load`/`LoadSlot` ignore `Implied`; 64-bit reg locals lack 32-bit narrowing; `1,993` `(uintptr_t)` casts | **`<= 6,900` SLOC (`-45%+`)**, **`<= 1,500` casts (`-76%+`)**, `>= 75` `for`, `>= 180` `arr[i]`, `L2 38/38` kept |
| **2** | **Tier-2 JIT (`gndli-jit`)** | `bench_bsort` `398` MIPS (21% of QEMU `1,899`); `bench_crc32` `899` (31% of `2,866`); `bench_fib` `1,492` (47%) | **Bug:** `engine.rs:583` links chain *entry* instead of *exit* (`253,063` Rust re-entries on `bsort`, `20,073` on `crc32`); no multi-block superblock tracing (`65M` tail-calls in `bsort`); `5/5` flags live at every block exit & load/store | `bsort >= 1,200` MIPS, `crc32 >= 2,000` MIPS, `fib >= 2,400` MIPS, `t2_entries < 50`, `0` RWX |
| **3** | **User-Mode Static ELF (`gndli-emu`)** | `0/9` full `gcc -static` / Rust `musl` ELFs reach `exit(0)` | `linux_user.rs:518` `fstat` writes `144` zeros into `128`-byte `riscv64` `struct stat` (smashes stack canary!); missing `pshuflw` (`x86_64`), `NEON_umaxp` (`aarch64`), `coprocessor_movefromRt` (`arm`), `poll` (`musl`), `AT_PHDR/PHENT/PHNUM` | **`9/9`** static ELFs run to `exit(0)` with byte-exact stdout vs `qemu-*` |
| **4** | **Compilable Rust Backend (`gndli-decomp`)** | `38–169` `rustc --edition 2024` errors/file; `goto`/`label` emitted as comments | `Default::default()` on `[u8; N]`, `.wrapping_add()` on arrays, non-`bool` `if`, missing `#[repr(C)]` & `unsafe`, no goto-lowering pass | `rust_goto_lower.rs` + `export_rs.rs` compiling under `rustc --edition 2024` with L2 parity |
| **5** | **System, Loader, `.sla` v4 & F3 (`sys`, `loader`, `sleigh`, `query`)** | MMU not wired live; GDB has no TCP; TTD skips MMIO; no `.sla` v4; CWEs stop at `F1` | Missing `VaTranslator` bridge, `TcpStream` adapter, `NondetPayload::MmioRead` routing, `SlaV4Backend`, and `SinkOracle`/`PltStubHandler` | Live paging, `gdb-multiarch` TCP + reverse-debug over MMIO, `137/137` `.sla` v4, `5/5` CWE `F3` |

---

## 1. Clean-Room Audit: Autonomous Agentic RE Workflow Gaps

Distilling high-level architectural principles from mature SSOT-driven agentic reverse-engineering workflows (separating ideas **already present** in `726f8a6` from genuine gaps):

### 1.1 Already Present in Gondeli (`726f8a6`)
- **Transactional `ProgramDb` SSOT** with WAL revisions, provenance tags, and `RevisionId` digests (`gndli-core`).
- **Wavefront scheduler** (`gndli-agent/src/wavefront.rs`): Tarjan SCC bottom-up ordering, affinity batching (`140 KB` / `32` funcs), trivial fast-path skip, RAII `ClaimGuard` leases with timeout reaping.
- **Anti-gaming `void *` guard** (`gndli-agent/src/void_check.rs`): rejects `void *` on dereferenced pointers while permitting opaque handles.
- **Bidirectional `SourceOverlay`** (`gndli-agent/src/overlay.rs`): joins `SourceMap` spans with `ProgramView` annotations, TTD hit counts, and `gndli-query` findings.
- **Compact MCP v2 + `batch_mutate`** (`gndli-agent/src/mcp_tools.rs`, `mcp_mut.rs`): 25 read/exec/agent tools + 5 transactional mutation tools (`set_symbol`, `set_comment`, `set_type`, `set_prototype`, `batch_mutate`).
- **Declarative `LoadRecipe`**, basic **`LoaderAgent`**, **`SpecSynthAgent`** (6-rung render/compile/decode/mnemonic/P-Code/Tier-0 validator blocking `@include`), and **`DeobfAgent`** (`gndli-agent/src/agents.rs`, `spec_synth.rs`).
- **6-rung `F0–F5` verifier** (`gndli-query/src/verify.rs`) where `Inconclusive` never counts as `Pass`.

### 1.2 High-Value Capabilities Missing from Gondeli (Clean-Room Backlog)

| Domain | Missing Principle / Mechanism | Why It Matters | Target Crate(s) |
| --- | --- | --- | --- |
| **`LoaderAgent` Base & Container Recovery** | $O(N)$ **page-remainder hash-join** base recovery (`(ptr mod 4096) == (offset mod 4096)` across NUL-terminated ASCII strings & prologues); joint `(header_offset H, base B)` solve for unknown headers; generic `[tag, off, size, load?]` TOC scanner; ESP-IDF / Intel HEX / S-Record / UF2 / uImage / FIT unpackers; dual-mode ARM vector tables (Cortex-M pointer table + Cortex-R 8× `B`/`B.W` branch table); `EXTERNAL_ROM` (out-of-image `BL` clustering) & `BSS_RAM` synthesis; empirical Top-K trial decode scoring; content-addressed `FileBytes` anchors for rebase/reload without losing user work. | Currently `detect_raw_hints` only runs lightweight heuristics without base-address hash-join or trial decode scoring, and a bad initial base forces starting over. | `gndli-loader`, `gndli-agent` |
| **Versioned `SpecSynth` & Steward Reload** | **Independent-oracle honesty rule** in the 6-rung spec ladder: split Rung 6 into `T2` external disassembler (`objdump`), `T3` cross-compiler test probe, `T4` independent-trace differential execution (a simulator executing the *same* synthesized spec cannot catch semantic errors in that spec!), `T5` post-decompilation sanity (zero semantic collapse, zero stack-balance drift). Return explicit `Unavailable { reason }` instead of passing when an oracle is absent. Add worker-facing `report_decode_problem` grouped by byte pattern, forward-only revision bumps (`frozen = true` base constructors on incremental `v1 -> v2` opcode extensions), and `StewardBarrier` pause/checkpoint/migrate. | `spec_synth.rs` currently validates synthesized `.slaspec` semantics only against its own Tier-0 interpreter, and lacks `BlockedBySpec` queue deferral + mid-run spec repair. | `gndli-sleigh`, `gndli-agent` |
| **Deobfuscation & Super-CFG** | 7-stage ISA-neutral pipeline beyond simple single-function CFF: (1) `.init_array`/constructor emulation committing decrypted tables into `ProgramDb` as overlay blocks; (2) write-then-execute OEP unpacker stepping; (3) contiguous stub clustering via `.eh_frame` FDEs + `FlowType::isTerminal` when indirect tail jumps shatter one routine into dozens of stubs; (4) combinatorial register-subset symbolic probing (`|S| <= 3`) & opaque-predicate pruning; (5) backward P-Code condition slicing from `BRANCHIND` to defining comparison; (6) dynamic API hash resolution (`ROR13`/`DJB2`/`FNV-1a`/`MurmurHash3`) & computed-constant/syscall equates; (7) AST structuring score `S = (loops + switches + ifs) / (1 + gotos + unresolved_indirect)`. | `DeobfAgent` only runs `unflatten_cff` on an already-contiguous `MidFunc`; fragmented obfuscated functions and constructor-encrypted strings remain untouched. | `gndli-ir`, `gndli-emu`, `gndli-agent` |
| **Incremental `v1 -> v2` Diff & Migration** | 5-stage residual cascade: (1) $O(N)$ relocation-masked unique instruction-hash match; (2) fixed-point call-graph/string/MMIO propagation (locks 85–95% without decompiling); (3) P-Code SSA structural/LSH correlation on the *residual* unmatched set only; (4) `StructDriftAnalyzer` detecting `Invariant` / `Extended` / `LayoutShifted { pivot, delta }` + AST token-bin alignment emitting compact `unified_c_diff`; (5) atomic transaction migration + 4-state epistemic wavefront (`IdenticalClosed`, `ModifiedWithPrior`, `NetNew`, `CallerReopenOnContractChange`) and evolutionary `LoadRecipe` header-scalar alignment. | `gndli-loader/src/diff.rs` only runs byte signatures; it lacks residual SSA correlation, struct-drift adjustment, and MCP `diff_programs` / `apply_migration` tools. | `gndli-loader`, `gndli-ir`, `gndli-agent` |
| **Language & Runtime Seeders** | Go `.gopclntab`, Rust panic `Location` crates/slices, C++ Itanium/MSVC RTTI & vtable `FunctionDefinition` promotion (`n >= 2` slot guard), Python `PyMethodDef`, JNI `RegisterNatives`, and `LIB:*` library-boundary demarcation (via FID + masks). | Strips boiler-plate library noise before human/agent analysis and seeds real vtable call-site arities in `ProgramDb`. | `gndli-loader`, `gndli-decomp` |
| **Authentic `ProgramDb` ABI Recovery** | Four root-cause DB-level passes (instead of C-text regex patching): (a) **IPA-RA leaf convention synthesis** (infer `<unaffected>` registers preserved by internal leaf helpers); (b) **float return inference** when callers consume `XMM0`/`D0`/`FA0`; (c) **contiguous live-in entry register binding** for missing parameters; (d) **vtable function-pointer promotion** (eliminating severed `in_EDX`/`extraout_*` across indirect dispatch). | Directly increases L2 faithfulness and eliminates ad-hoc exporter rewrites. | `gndli-decomp`, `gndli-ir` |
| **`SourceOverlay` & MCP Ergonomics** | (1) **Scoped per-project context** + deterministic per-target port isolation (`18100..18899`) + atomic session registry + mid-flight active-program guard for multi-binary MCP servers. (2) **Scoped decompiler-cache invalidation** (evict only dirty function + direct callers + `TypeId` dependents; `NoInvalidation` for comment/bookmark-only writes). (3) **Bug-finding grounding & dedup**: verify every backticked identifier cited in a finding actually exists in the post-mutation AST/C output, deduplicate by fingerprint + token Jaccard (`>= 0.6`). (4) **Live worker hydration**: batch caller/callee context hydrated from cache without stalling; single-flight decompile cache; cancellable MCP requests (`notifications/cancelled`). (5) **`SourceOverlay` delta & struct-overlay views**: line-level `v1 -> v2` diff markers, inline variable-type/value watch badges, and live TTD register-at-line snapshots. | Cuts MCP round-trips to 1–2 turns/batch (`batch_mutate` + `report_done`), prevents stale cache reads, and prevents hallucinated bug citations. | `gndli-agent`, `gndli-web` |
| **Anti-Gaming & Hillclimb Discipline** | (1) **Guidance vs. gate separation**: `F0` accounting (rejecting unreversed `sub_*`/`FUN_*` placeholders when auditing reversed exports) and `F3` concrete divergence are hard *gates*; `F1` similarity and `F5` size deltas are *guidance* only. (2) **Agent cannot write `export_dir`**: deterministic Rust exporter is the sole writer; export is byte-identical across runs; `ExemptionKind` comes strictly from `ProgramDb` facts. (3) **Export provenance ledger** (`provenance.json` + `.note.gondeli` per TU) so `F0` survives LTO/ICF renames. (4) **Symbolic peripheral recording** for firmware: `MMIO_*` reads return fresh deterministic values and verify identical `(addr, width, order, dataflow)` sequences. (5) **Evidence gates** in CI/reviews: `Gate P` (phantom-symbol check — every added helper has a non-test caller), `Gate R` (red-before-green test verification), `Gate F` (no fabricated report constants or hardcoded vendor/address/register strings), and `< 1,140` LOC soft headroom below the `1,200` hard cap. (6) **Closed-loop compilation repair**: failed TU diagnostics reopen the offending function in `WavefrontScheduler` with compiler error attached so types are fixed in `ProgramDb`, never in exported `.c`. (7) **No-`unwrap` / no-discard / hot-loop zero-alloc** (`chunks_exact`, `f.write_str`). | Prevents silent metric drift, fake `gcc -w` stubbing, and regression of `L2` fidelity as decompiler output is tightened. | `gndli-query`, `gndli-agent`, `scripts/`, `eval/` |

---

## 2. Decompiler Side-by-Side Bottleneck Dissection

### 2.1 Measured Baseline: 4-ISA `core10` (`172` User Functions) & 8-Program `x86_64 -O2` (`11` Functions)

Fresh run of `eval/eval_decompiler.py --programs core10 --arches x86_64,aarch64,arm,riscv64 --opts=-O0,-O2` (`80` unstripped ELFs, `172` user functions; Ghidra 12.2 full `core10` row quoted from [HILLCLIMB.md](../HILLCLIMB.md) §7):

| Engine | OK / Total | SLOC | Goto (/100) | Mean CC | Casts | ABI | PCode | Loops (`for`) | Switch | Fields | `arr[i]` | Rubric | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gondeli (`726f8a6`)** | 172/172 | **12,664** | 141 (1.11) | 7.10 | **6,391** | 0 | 0 | 244 (**15**) | **9** | **308** | **0** | 90.22 | 5.49 |
| **Kuna 0.1.0** | 172/172 | 5,425 | 73 (1.35) | 5.40 | 706 | 0 | 51 | 238 (106) | 15 | 442 | 456 | 96.19 | 5.80 |
| **Ghidra 12.2** | 172/172 | 6,532 | 99 (1.52) | 6.19 | 826 | 22 | 66 | 249 (82) | 3 | 729 | — | 95.07 | 234.75 |

**Per-arch Gondeli SLOC (`-O0` = `6,118`, `-O2` = `5,330` non-`*(`; total `12,664`):** `arm` (`3,592`) is heaviest (32-bit register pressure + unpromoted stack), followed by `aarch64` (`2,765`), `x86_64` (`2,617`), `riscv64` (`2,474`).

**Side-by-side on the 8 representative `gcc -O2` (`x86_64`) binaries (`11` non-inlined user functions; note GCC 15 `-O1..-O3/-Os` inlines `static` `classify`, `score_record`, `reverse_list`, and `flattened_fn` into `main`, so those four were additionally inspected at `-O0`):**

| Binary : Function | Gondeli `SLOC/cast/for/sw/fld/goto` | Kuna | Ghidra 12.2 | Key Visual Divergence |
| --- | :---: | :---: | :---: | --- |
| `01_control_flow:main` | 125 / 56 / 0 / 0 / 0 / 11 | 72 / 2 / 1 / 0 / 0 / 4 | 78 / 10 / 1 / 0 / 0 / 6 | Raw 64-bit reg locals + `stack_frame` + 11 gotos |
| `02_loops:main` | 14 / 5 / 0 / 0 / 0 / 0 | 7 / 0 / 0 / 0 / 0 / 0 | 9 / 0 / 0 / 0 / 0 / 0 | Redundant `result = 0ULL` + casts on `printf` |
| `02_loops:matrix_checksum` | 51 / 22 / 0 / 0 / 0 / 0 | 36 / 0 / 0 / 0 / 0 / 1 | 36 / 0 / 0 / 0 / 0 / 1 | 8 `uint64_t` reg locals cast to `(uint32_t)` on every op; 0 gotos (beats Kuna/Ghidra!) |
| `03_switches:main` | 120 / 45 / 0 / 1 / 0 / 2 | 66 / 1 / 0 / 1 / 0 / 1 | 66 / 0 / 0 / 1 / 0 / 1 | Switch recovered; bloated by un-inlined temps & `(uint32_t)` |
| `04_nested_structs:main` | 112 / 80 / 0 / 0 / **14** / 0 | 65 / 13 / 2 / 0 / 8 / 0 | 87 / 12 / 0 / 0 / **32** / 0 | `Record arr[8]` unpromoted (`stack_frame + 120`), 31 local decls |
| `05_linked_list:main` | 78 / 39 / 0 / 0 / 5 / 0 | 48 / 2 / 2 / 0 / 9 / 0 | 51 / 10 / 1 / 0 / 14 / 0 | `Node` array on `stack_frame`; `((struct Node *)RAX)->next` repeated |
| `10_recursion:fib_memo` | **34 / 12** / 0 / 0 / 0 / 0 | 14 / 0 / 0 / 0 / 0 / 0 | 18 / 1 / 0 / 0 / 0 / 0 | `stack_frame[384]` + 3 spilled vars from `OUTGOING_ARG_WINDOW = 64` |
| `10_recursion:main` | 97 / 47 / 0 / 0 / 0 / 1 | 31 / 0 / 0 / 0 / 3 / 1 | 41 / 0 / 1 / 0 / 1 / 1 | Unpromoted `TreeNode` & `memo` stack array + `(uintptr_t)` |
| `10_recursion:tree_sum` | 273 / 164 / 0 / 0 / 27 / 0 | 116 / 19 / 2 / 0 / 0 / 0 | 137 / 16 / 2 / 0 / 27 / 0 | 113 `(struct TreeNode *)` repeated casts + un-inlined loads |
| `13_cff_obfuscated:main` | 96 / 43 / 0 / 0 / 0 / 0 | 54 / 0 / 0 / 0 / 0 / 0 | 64 / 0 / 0 / 0 / 0 / 1 | `0` gotos, inflated by `(uint32_t)` + dead writes |
| `14_crypto_crc_tea:main` | 79 / 60 / 0 / 0 / 0 / 0 | 42 / 3 / 1 / 0 / 0 / 0 | 42 / 1 / 0 / 0 / 0 / 0 | 60 casts on 32-bit CRC/TEA arithmetic in 64-bit regs |
| **Total (11 funcs)** | **1,079 / 573 / 0 / 1 / 46 / 14** | **551 / 40 / 8 / 1 / 20 / 7** | **629 / 50 / 5 / 1 / 74 / 10** | Gondeli `1.96×` Kuna SLOC, `14.3×` Kuna casts |

### 2.2 Exact Reconciled SLOC Breakdown (`12,664 / 12,664` = 100%)

Using `eval_decompiler.py`'s exact comment-scrubbed non-empty line definition (reconciled `12,664 == 12,664` and `6,391 == 6,391` casts across all 172 functions):

| Line Category | Gondeli | % SLOC | Kuna | Notes / Overlapping Indicators |
| --- | ---: | ---: | ---: | --- |
| Local decls: `var_N` | 2,413 | 19.1% | 0 | All `= 0` / `= NULL` initialized at top of function |
| Local decls: other (`result`, regs, `i`) | 706 | 5.6% | 51 | `162` `result`, **`389` raw reg names** (`91` callee-saved), `13` `i` |
| Local decls: `stack_frame[N]` | 127 | 1.0% | 0 | `127 / 172` (73.8%) functions still emit a raw `stack_frame` byte array! |
| Local decls: `phi_tmp_N` | 27 | 0.2% | 0 | Parallel-copy cycle breakers (minor, 0.2%) |
| **Subtotal: local declarations** | **3,273** | **25.8%** | **51** | `1,432` are single-use decls (`1,312` `var_N`); `140` write-only; Kuna inlines/declares differently (note Kuna typedefs/unsigned land in `other`) |
| Scalar assign: `var_N = ...;` | 2,850 | 22.5% | 0 | `1,316` single-use (`1,429` single-use across all scalar assigns) |
| Scalar assign: other (`result`, regs) | 1,850 | 14.6% | 1,296 | Includes `105` **dead writes** (mostly `result = 0ULL;`), `494` exact copies, `129` cast copies, `540` RHS referencing `stack_frame`, `366` RHS containing `*(...)`, `57` `x = e; return x;` |
| Scalar assign: `phi_tmp_N = ...;` | 27 | 0.2% | 0 | `16` single-use |
| **Subtotal: scalar assignments** | **4,727** | **37.3%** | **1,296** | **Single-use decl (`1,432`) + assign (`1,429`) = `2,861` lines (22.6%!)** |
| Store: `*(T *)(...stack_frame...) = ...;` | 485 | 3.8% | 0 | Direct unpromoted stack stores |
| Store: `*(T *)(...) = ...;` (non-stack) | 140 | 1.1% | 64 | Raw pointer stores (`957` total raw derefs R+W vs Kuna `118`) |
| Indirect ptr store: `*var_k = ...;` (other) | 591 | 4.7% | 1,470 | Gondeli: nearly all `*var_k = ...;` where `var_k = (T *)(stack_frame + c)`; Kuna: remaining `other` (typed decls, `arr[i] = ...`, `+=`) |
| Field store: `p->f = ...;` / `s.f = ...;` | 51 | 0.4% | 259 | — |
| Control flow: `if` / `else if` | 710 | 5.6% | 333 | `if (x != 0)` = **`0`** (already folded by `ast_polish.rs`!) |
| Control flow: `while (true)` | **153** | 1.2% | **0** | **62.7%** of all 244 loops; ALL 153 have non-`if-break` first stmt! |
| Control flow: `while (cond)` / `for` | 9 / 15 | 0.2% | 69 / 106 | Only `6.1%` of Gondeli loops are `for` (vs Kuna `44.5%`) |
| Control flow: `do {` + `} while (...)` | 67 + 67 | 1.1% | 30 + 30 | `27.5%` of Gondeli loops |
| Control flow: `switch` / `case`+`default` | 9 / 72 | 0.6% | — / 119 | — |
| `break;` / `continue;` / `goto` / `lbl:` | 263 / 141 / 96 | 3.9% | 88 / 38 / 75 | Inflated by `while (true) { ... if (c) break; }` |
| Braces-only / `return` / sig / void call | 1,280 / 226 / 172 / 117 | 14.2% | 833 / 266 / 172 / 126 | Brace inflation tracks extra `if (...) { break; }` blocks |
| **Total** | **12,664** | **100.0%** | **5,425** | Reconciles to exact `eval_decompiler.py` sum |

### 2.3 Exact Cast Breakdown (`6,391 / 6,391` = 100%) & Literal Noise

| Cast Category | Count | % of 6,391 | Kuna | Root Cause |
| --- | ---: | ---: | ---: | --- |
| `(uintptr_t)` | **1,993** | **31.2%** | **0** | `print_c.rs:599-666,735` inserts `(uintptr_t)` around ptr arithmetic/shifts/int-to-ptr (`720` directly on `stack_frame`!) |
| `(uint32_t *)` / `(uint64_t *)` / `(uint8_t *)` / `(uint16_t *)` / `(int64_t *)` / `(int32_t *)` | 1,147 / 304 / 161 / 29 / 10 / 7 (`1,658`) | **25.9%** | 123 / 24 / 25 / — | Unpromoted `stack_frame` + untyped pointer derefs |
| Multi-level ptrs (`uint32_t **`, `uint8_t **`, `uint64_t **`, `uint8_t ***`, `uint16_t **`) | 61 / 61 / 8 / 2 / 1 (`133`) | **2.1%** | 59 | Spilled pointers on `stack_frame` |
| Scalar ints (`uint32_t` / `int32_t` / `int64_t` / `uint64_t` / `uint8_t` / `uint16_t` / `int16_t`) | 1,141 / 539 / 284 / 186 / 123 / 54 / 12 (`2,339`) | **36.6%** | 99 / 66 / 41 / 63 / 17 / 26 | **Missing 32-bit sub-register narrowing** on `x86_64`/`aarch64`/`riscv64`! (`320` adjacent double casts `(T1)(T2)`) |
| Struct ptrs (`TreeNode *`, `Node *`, `Record *`, `Node **`, `TreeNode **`, `Record **`, `Vec3 *`) | 113 / 80 / 48 / 21 / 4 / 1 / 1 (`268`) | **4.2%** | 0 | `ensure_struct_ptr_base` casts `uint64_t` base on every deref instead of typing the `HighVar` |
| **Total (`CAST_RE`)** | **6,391** | **100.0%** | **706** | Reconciles `1,993 + 1,658 + 133 + 2,339 + 268 = 6,391` |
| *Integer suffixes (non-cast visual noise)* | `2,556` `ULL` + `2,878` `U` | — | `3` `ULL` + `14` `U` | `print_c.rs:891` appends `U`/`ULL` to every small constant (`1U`, `32ULL`, `0ULL`) |

### 2.4 Why Specific High-Level Constructs Fail to Fire

1. **`stack_frame` (`127/172` funcs) & `fib_memo` (`34` vs `14` SLOC):** `crates/gndli-ir/src/stack.rs:341` defines `const OUTGOING_ARG_WINDOW: i64 = 64;` and refuses to promote **any** local stack slot inside `[call_sp, call_sp + 64)` whenever *any* `Call` or `CallOther` exists! On SysV `x86_64`/`aarch64`/`riscv64`, `fib_memo` takes 2 register args (0 stack args) and has a 32-byte frame (`[rsp+8]`, `[rsp+0x14]`, `[rsp+0x18]`) — every single spilled variable gets blocked from SSA promotion, spawning `stack_frame[384]`, 3 pointer temps, 6 casts, and 6 `*var_k` lines. Even worse, `stack.rs:285` marks *all* slots escaped whenever `any_dynamic_escape` is true (e.g. a single local array `int a[8]` prevents promoting scalar loop counter `i`!).
2. **Single-use `var_N` bloat (`2,861` lines):** Three compounding causes:
   - `crates/gndli-ir/src/merge.rs:444-530` marks `EffectOp::Load` and `EffectOp::LoadSlot` as `ValuePlacement::Implied`, **but** `crates/gndli-decomp/src/lower_effects.rs:94,146` ignores `info.is_implied()` for `Load`/`LoadSlot` and only checks it on `Assign`!
   - `merge.rs:463` excludes `ret_set` from `Implied`, emitting `result = expr; return result;` (`57` sites), and `lower_effects.rs:64` keeps `uses == 0` writes whenever `is_ret_reg` is true, emitting `105` dead `result = 0ULL;` writes and `140` write-only decls.
   - `merge.rs` runs `HighVar` coalescing *before* `Implied` classification (`merge.rs:495`), so coalescing an unrelated lifetime into the same `HighVar` triggers false clobber rejection; and `merge.rs:475` forbids cross-block single-use inlining even into immediately dominated uses.
3. **`for` loops (`15` vs `106` Kuna / `82` Ghidra):**
   - `153/244` loops are `while (true)`. `crates/gndli-decomp/src/ast_cleanup.rs:212` only lifts `while (true) { if (c) break; ... }` when `body[0]` is `if (c) break;`. Because `Load` isn't inlined and stack slots aren't promoted, `body[0]` is `var_10 = *var_9;` and `body[1]` is `if (var_10 >= 64U) break;`, defeating `while (true)` lifting on all 153 loops!
   - `canonicalize_for_stmts` (`ast_cleanup.rs:251`) only checks `out.last()` (init distance 1) and `body.last()` (step distance 1), ignores `if (i < n) { i++; continue; } break;` tail guards (as in `matrix_checksum`), and never converts the `67` `do { ... } while (cond)` loops (e.g. `i = 0; do { ... i++; } while (i < n);`).
4. **Struct fields (`308` vs `729` Ghidra; `14` vs `32` on `04_nested_structs:main`):**
   - `gndli-loader/src/dwarf.rs` imports subprogram signatures and types, **not** `DW_TAG_variable` `DW_OP_fbreg` local variable names/types (so `Record arr[8]` on `stack_frame + 120` stays untyped `uint8_t[]`).
   - `lower_fields.rs` cannot see through multi-use pointer temps like `var_9 = rec + 4; *(uint32_t *)var_9` (`score_record` misses `rec->pos.y` and `rec->samples[i]`!).
   - `ensure_struct_ptr_base` casts `((struct Node *)var)` on every deref instead of refining the `HighVar`'s `AstType` from `uint64_t` to `struct Node *` (causing `268` repeated struct-pointer casts).
   - `infer_struct_base_hints` does not fold struct-array element indexing `arr[i].field` (stride = `sizeof(struct S)`).
5. **`arr[i]` indexing (`0` vs `456` Kuna):**
   - `crates/gndli-ir/src/types.rs:902-947` only builds `PureExpr::PtrAdd` when `lhs` is already proven `Ptr(_)` (fails when base is `uint64_t` or `stack_frame` or operands are commuted `idx * 4 + base`), and `lower_effects.rs:365` only renders `base[idx]` inside `Load`/`Store` when `stride == size`, not when `base + (idx << k)` is held in a multi-use temp (e.g. `fib_memo`'s `var_7 = memo + (n << 3)` -> `&memo[n]`) or when `idx * stride` is a separate `Assign` (`var_k = idx << 2`). Also note `lower_effects.rs:369` unconditionally wraps `base` in `(elem_ty *)` even when `base` already has type `elem_ty *`.
6. **Missed arithmetic idioms & noisy names:**
   - `gndli-ir/src/opt_idioms.rs` misses split 32-bit magic-multiplier division `(uint32_t)(y * 0xcccccccdULL >> 32) >> 2` (in `classify` `-O0`), `(x << k) +/- x` (`x * 3`, `x * 5`, `x * 17`, `x * 33`, `x * 257`), and `x + x + x` (`x * 3` in `score_record` & `flattened_fn`).
   - `lower_ast.rs:275` (`is_noisy_abi_name`) only filters `in_`/`unaff_`/`extraout_`, letting `389` raw register names (`RAX`, `RDI`, `R8`, `a4`, `r4`, `x0`) leak into declarations.

### 2.5 Exact Action Plan & Quantified Projection (`L2 38/38` Preserved)

**Single canonical C11 vs. dual-mode:** Keep **one canonical ISO C11** output by default (every single transform below preserves exact two's-complement / aliasing / `-std=c11 -Wall -Wextra -Werror` semantics and `L2 38/38`!). Add an optional `--style readable` flag *only* if a later cosmetic pass (e.g. stripping `U` on non-overflowing literals or merging `if` chains) ever collides with `-Wsign-conversion` or `-Wparentheses` under GCC 15; **never** emit uncompilable pseudocode by default, and **never** regex-patch exported C text outside the AST.

| # | File(s) | Exact Change | Est. SLOC Saved | Est. Casts Saved | `L2` Safety |
| ---: | --- | --- | ---: | ---: | --- |
| **D1** | `gndli-ir/src/stack.rs` | Replace blanket `OUTGOING_ARG_WINDOW = 64` with exact ABI stack-arg count per callee (`0` for non-variadic `<= max_reg_args` calls; only reserve actual `[call_sp, call_sp + max_stack_arg_bytes)` when unknown/variadic). Replace global `any_dynamic_escape` with interval-bounded escape (use DWARF local sizes or `[base_off, next_slot_off)` so a local array never blocks sibling scalar `i`). | `-1,400` to `-1,800` | `-1,800` to `-2,200` | Exact (callee ABI & escape-sound) |
| **D2** | `gndli-ir/src/merge.rs`, `gndli-decomp/src/lower_effects.rs` | Classify single-use `Implied` *before* `HighVar` coalescing (or forbid coalescing across an `Implied` live range); allow `ret_set` values to inline into `return expr;`; drop `uses == 0 && is_ret_reg` dead writes (`lower_effects.rs:64`) unless the block actually ends in empty `Return([])`; inline `Implied` `Load`/`LoadSlot` in `lower_effects.rs:94,146` when no intervening alias/call exists. Add AST single-use copy propagation (`x = e;` -> substitute into single read if pure & no intervening write) + `prune_unused_locals` in `ast_polish.rs`. | `-2,200` to `-2,700` | `-400` to `-600` | Exact (alias/clobber checked) |
| **D3** | `gndli-ir/src/types.rs`, `gndli-decomp/src/lower_ast.rs` | **Sub-register width narrowing:** if every def of a `HighVar` is `zext(u32)`/`sext(i32)` and every use is `trunc32`, narrow its `InferredType` to `u32`/`i32` (and `u16`/`u8` similarly). Propagate `struct S *` onto the `HighVar` itself (not only inline casts). | `-100` | `-1,600` to `-2,100` | Exact (bit-width invariant verified) |
| **D4** | `gndli-ir/src/types.rs`, `gndli-decomp/src/lower_effects.rs`, `lower_expr.rs` | Recover `PtrAdd` on commuted `idx * s + base`, `uint8_t *` bases, and `Assign`-bound `idx << k` (peeling 1–2 `Implied` defs). Render `base[idx]` when `stride == elem_size` without redundant `(elem_ty *)` cast, and `&base[idx]` for multi-use address temps (`fib_memo`). | `-150` | `-500` to `-800` | Exact |
| **D5** | `gndli-decomp/src/print_c.rs`, `ast_polish.rs`, `export.rs` | Omit `(uintptr_t)` on `uint8_t[]`/`uint8_t *`/`char *` byte-offset adds (extend `print_c.rs:706` past inner casts) and fold redundant double casts `(T1)(T2)x` (`320` sites) when `T1` absorbs `T2` (`(uint64_t)(uint32_t)u32_expr`). Omit `U`/`ULL` suffixes when value fits in `int` (`<= INT32_MAX`) in non-shift/non-widening contexts (`~4,500` suffixes gone). Emit compound assignments `x += k`, `++i`, `x ^= y`. | `-300` (via `x = x + 1` -> `++x` + brace merges) | `-600` to `-900` | Exact (guarded against UB/shift overflow) |
| **D6** | `gndli-decomp/src/ast_cleanup.rs`, `ast_polish.rs` | Peel leading pure/load temps before `if (c) break;` in `while (true)` lifting; support `if (cond) { step; continue; } break;` tail guards; convert `init; do { body; step; } while (cond);` to `for` when `init` precedes and `step` is last; scan up to `k = 4` non-aliasing preceding stmts for `init`. | `-600` to `-900` | `-50` | Exact (`continue` & alias checked) |
| **D7** | `gndli-loader/src/dwarf.rs`, `gndli-decomp/src/lower_fields.rs`, `lower_ast.rs` | Import `DW_TAG_variable` `DW_OP_fbreg` stack-local names & types; propagate `struct S *` across `base + const_off` multi-use temps (`score_record`) and `sizeof(S)` strides (`arr[i].field`); map `389` raw register names in `assign_names()` to `v_N` (keeping DWARF & loop-counter `i/j/k` names); optional declaration-at-first-def for single-def locals (`C99/C11`). | `-1,200` (decl-at-def) | `-250` | Exact (block-scope dominance check) |
| **D8** | `gndli-ir/src/opt_idioms.rs` | Recognize split `(uint32_t)(x * M >> 32) >> s` magic-multiplier division (reuse `verify_unsigned_magic`), `(x << k) +/- x` -> `x * ((1<<k) +/- 1)`, and `x + x` / `x + x + x` -> `x * 2` / `x * 3`. | `-50` | `-30` | Exact (proven by `U256` verifier) |
| **Total** | | *(Accounting for overlap between D1/D2/D3/D7)* | **`-5,800` to `-6,800` (`-46%` to `-54%`)** | **`-4,900` to `-5,500` (`-77%` to `-86%`)** | **`L2 38/38` retained** |

### 2.6 Compilable Rust Backend (`--format rs`, `rust_goto_lower.rs`, `export_rs.rs`)

Running `rustc --edition 2024 --crate-type lib` on all 8 `gcc -O2` `--format rs` dumps produced **0/8** compiling (`38–169` errors/file):
- `01_control_flow.rs`: `58` errors (`40` `E0308` mismatched types, `4` `E0599` `[u8; 384]::wrapping_add`, `2` `E0618` call on `u64`, `2` `E0277` `[u8; 384]: Default`, `2` `E0277` `u64 / u32`, `5` `E0425` missing `printf`/`completed_0`/`__dso_handle`/`_plt_got`, `1` `E0369` `*mut u64 & {integer}`, plus `2` minor type/resolution errors). Plus `print_rs.rs:289` **comments out all 11 `goto`s** as `/* goto 'lbl_...; */`!
- `02_loops.rs`: `38` | `03_switches.rs`: `46` | `04_nested_structs.rs`: `58` (`+7` missing `Record`) | `05_linked_list.rs`: `45` (`+5` missing `Node`) | `10_recursion.rs`: `169` (`+27` missing `TreeNode`, `+9` `!*mut u32`) | `13_cff_obfuscated.rs`: `46` | `14_crypto_crc_tea.rs`: `39` (`+2` `E0689` ambiguous `{integer}::wrapping_sub`).
- **Semantic bug spotted in `05_linked_list.rs`:** `(((RSI as u32)).wrapping_mul(138547333)).wrapping_shr(32)` — in Rust `u32::wrapping_shr(32)` masks the shift by 31 (`0` shift!), whereas the IR widened to `u64` before `>> 32`. Must cast widened multiplicand to `u64` before shifting!

**Clean-room design (two focused new modules in `gndli-decomp`, `< 450` LOC each, plus fixes to `print_rs.rs`):**
1. **`rust_goto_lower.rs` (3-tier deterministic AST lowering before `emit_rs_func`):**
   - *Tier A (zero gotos):* pass through untouched (true for 7/11 `x86_64 -O2` functions).
   - *Tier B (structured labeled blocks/loops, Rust 1.65+):* for a label `L` whose jumps are all *forward* within the same enclosing block and never cross a sibling label, wrap statements up to `L` in `'L: { ... break 'L; ... }` followed by `L`'s continuation. For a label `L` whose jumps are all *backward* within a single-entry region, wrap `L`'s body in `'L: loop { ... continue 'L; ... break; }`.
   - *Tier C (irreducible fallback — Relooper/Stackifier state machine):* only for the minimal enclosing statement slice containing residual cross-jumping/irreducible gotos, assign deterministic dense `u32` IDs (`0` = entry, `1..=k` = labels) and emit `let mut __gndli_state: u32 = 0; loop { match __gndli_state { 0 => { ... __gndli_state = 2; } ... _ => unreachable!(), } }` (preserving all hoisted locals and `return`s). Guarantees **0** `/* goto */` comments across 100% of functions!
2. **`export_rs.rs` (whole-program Rust TU exporter, `gndli decompile --format export-rs`):**
   - Emits `#![allow(unused_mut, unused_variables, unused_assignments, dead_code, non_snake_case, non_camel_case_types, clippy::all)]` header (in *generated* artifact only, never in Gondeli source!), `#[repr(C)] #[derive(Clone, Copy)]` structs/unions/enums matching `export_types.rs` (with `MaybeUninit::zeroed()` or explicit `const fn zeroed()`), `static [mut]` `.rodata`/`.data`/`.bss` byte arrays mirroring `export_rodata.rs`, `unsafe extern "C" { ... }` blocks (Edition 2024 syntax!) for `printf`/`malloc`/`free`/`memcpy`/`puts`, and a `#[unsafe(no_mangle)] pub extern "C" fn ...` wrapper when exporting a library or `fn main()` when exporting a binary (linking against host `libc` via `rustc --edition 2024`).
   - Fixes in `print_rs.rs`: `[0u8; N]` instead of `Default::default()`; `stack_frame.as_mut_ptr().wrapping_add(off)`; `core::ptr::null_mut()` for `0` assigned to pointers; explicit `!= 0` / `!p.is_null()` / `p.is_null()` in `if`/`while`/`!`; `unsafe { ... }` blocks around pointer derefs and `extern "C"` calls; `(*p).field` instead of `p.field` on raw pointers; explicit operand-width casts for binary ops & widened shifts (`as u64` before `>> 32`); integer-typed literals (`0u64.wrapping_sub(...)`) to eliminate `E0689`.
   - **Verification:** extend `eval_decompiler.py --verify-recomp-rs` to run `rustc --edition 2024` (L0), link (L1), and verify stdout/exit parity (L2) on `core10` + `all19` `x86_64`.

### 2.7 BST CFF Unflattening (`13_cff_obfuscated:flattened_fn`)

At `-O2`, GCC 15 inlines `static flattened_fn` into `main` (partially unrolling it into `cmovne`). At `-O0` (`0x119e..0x1301`), GCC emits a **descending guarded equality/range-BST** preceded by a 1-block exit header at `0x12f0`:
- **Loop header (`0x12f0`):** `cmp [rbp-0x10], 0xff; jne 0x11c9` (fallthrough returns `acc`).
- **Dispatcher BST (`0x11c9..0x1235`):** alternating `je` and `ja` pairs: `== 0x60 -> 0x12da`, `> 0x60 -> default(0x12e9)`, `== 0x50 -> 0x12cd`, `> 0x50 -> 0x12e9`, `== 0x45 -> 0x12b0`, `> 0x45 -> 0x12e9`, `== 0x40 -> 0x129a`, `> 0x40 -> 0x12e9`, `== 0x30 -> 0x127e`, `> 0x30 -> 0x12e9`, `== 0x10 -> 0x123a`, `== 0x20 -> 0x1264`, `jmp 0x12e9`.
- **Why `gndli-ir/src/cff.rs` currently fails (0% -> 7 nested `while (true)` loops!):** `match_cascaded_dispatcher` only accepts `BinaryOp::Eq`/`Ne` against the state `PhiNode` — it aborts on the first `BinaryOp::Ugt` (`ja`), and does not handle `0x12f0` -> `0x11c9` as a multi-block dispatch DAG where exit (`0xff`) is part of the header.
- **Exact design (`gndli-ir/src/cff.rs` `match_bst_dispatcher`):**
  1. For each natural loop header `H` and candidate state `PhiNode` `s` (or peeled 1-load `LoadSlot` when `-O0` didn't promote yet), run a **bounded DFS** (`max_nodes = 128`, `max_depth = 32`) carrying a closed interval domain `Range { lo: u128, hi: u128, signed: bool }` plus `excluded: BTreeSet<u128>`.
  2. At each pure block `B` (zero non-`Assign` side effects, dominated by `H`, no external side-entry preds other than already-visited `dispatch_blocks`, no escaping defs — wait: check `dispatch_blocks_are_pure` at the end), parse `B.term`:
     - `Branch { cond, then_bb, else_bb }` where `cond` compares `s` against constant `k` (`Eq`, `Ne`, `Ult`, `Ule`, `Ugt`, `Uge`, `Slt`, `Sle`, `Sgt`, `Sge`): split the current interval into `(then_range, else_range)` (if either is empty, skip; if a branch narrows to a **singleton** `{k}`, record `state_map.insert(k, target)` directly without recursing into `target`!). Otherwise recurse on both sub-ranges.
     - `Switch { val: s, cases, default }`: record each `k` inside `range` -> `target`, recurse on `default` with `cases` added to `excluded`.
     - Any non-pure or non-`s`-comparing block reached on a remaining sub-range becomes a `default_bb` candidate (must be unique across all non-singleton leaves, or if `default_bb` varies by range, store a sorted fallback `(Range, BlockId)` list!).
  3. Also handle `0x12f0` (`s != 0xff`): `else_bb` (`0x12fd`, return) is recorded as `state_map[0xff] = 0x12fd`, so rewriting `0x60`'s `s = 0xff; jmp 0x12f0` jumps straight to `0x12fd`!
  4. **In `slice_state_value`:** also handle 2-predecessor diamond blocks where `state` is set in `then`/`else` branches and merged at `header` (`0x126c: state = 0x30; jmp 0x12f0` / `0x1275: state = 0x60; jmp 0x12f0` — already handled via direct `Terminator::Jump(header)`!).
  5. Note on `13_cff_obfuscated -O0`: ensure `CffConfig` runs **after** `promote_stack_slots` + `ssa::construct_ssa` (which `opt.rs` already does), so `[rbp-0x10]` is a `PhiNode`. Keep the existing clone + `demote_phis` + `prune_unreachable` + `ssa::construct_ssa` + `verify()` commit guard. Also add a `__attribute__((noinline))` CFF fixture (or compile `13_cff_obfuscated` at `-O0` and `-O2 -fno-inline`) in `eval/` so BST unflattening is measured on balanced `-O2` BSTs too (not just `-O0`).

---

## 3. JIT & Emulator Bottleneck Dissection (`JIT_WAVE_JMAX`)

### 3.1 Measured Tier-2 Counters & Hot-Block Anatomy (`x86_64`)

Executed via a release probe crate against `gndli-jit` (`726f8a6`, Tier-2 only, `t2_threshold = 0`, chaining enabled, cached `x86:LE:64:default` `.gisa`, same `eval/bench_jit.py` benchmarks; QEMU reference from [HILLCLIMB.md](../HILLCLIMB.md) §6):

| Bench | Insns | QEMU MIPS | T2 MIPS (% QEMU) | `t2_entries` | `cache_hits` | `t2_comp` | `chain_links` | `bailouts` | `t0_insns` | `tlb_ep_delta` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bench_fib` | 350.0M | 3,196 | **1,491.8** (46.7%) | 14 | 0 | 14 | 8 | 6 | 6 | 9 |
| `bench_crc32` | 368.8M | 2,866 | **899.1** (31.4%) | **20,073** | **20,044** | 29 | 17 | 45 | 611 | 13 |
| `bench_tea` | 1,484.0M | 3,437 | **2,450.8** (71.3%) | 16 | 0 | 16 | 11 | 6 | 6 | 10 |
| `bench_bsort` | 302.9M | 1,899 | **397.9** (21.0%) | **253,063** | **253,041** | 22 | 20 | 6 | 6 | 14 |

**Per-block `optimize_block` inspection (note `x86_64` flag register layout splits flags across TWO 8-byte pinned qword buckets: bucket `64` = `CF@0, PF@2, AF@4, ZF@6, SF@7`; bucket `65` = `TF@0, IF@1, DF@2, OF@3`):**

| Bench : Block PC | Insns | Raw -> Opt Ops | `pinned_q` (`wr`) | Loads / Stores | `undos` | `flag_wr` (all live!) | `self_loop` |
| --- | ---: | :---: | :---: | :---: | ---: | --- | :---: |
| `fib` `0x401040` | 7 | 42 -> 18 | 8 (7) | 0 / 0 | 0 | 5 (`CF,OF,SF,ZF,PF`) | `true` (50M iters) |
| `crc32` `0x401040` | 13 | 83 -> 30 | 6 (5) | 1 / 0 | 0 | 5 (`CF,OF,SF,ZF,PF`) | `false` |
| `crc32` `0x401060` | 8 | 65 -> 24 | 5 (5) | 0 / 0 | 0 | 5 (`CF,OF,SF,ZF,PF`) | `true` (only 8 iters!) |
| `crc32` `0x401075` | 3 | 21 -> 13 | 4 (3) | 0 / 0 | 0 | 5 (`CF,OF,SF,ZF,PF`) | `false` |
| `tea` `0x401040` | 23 | 314 -> 58 | 7 (7) | 0 / 0 | 0 | 5 (`CF,OF,SF,ZF,PF`) | `true` (32 iters) |
| `tea` `0x40108a` | 3 | 22 -> 14 | 4 (3) | 0 / 0 | 0 | 5 (`CF,OF,SF,ZF,PF`) | `false` |
| `bsort` `0x401080` | 4 | **17 -> 17** (0% DSE!) | 5 (4) | 2 / 0 | 0 | 5 (`CF,OF,SF,ZF,PF`) | `false` |
| `bsort` `0x401089` | 6 | 35 -> 19 | 7 (4) | 0 / 2 | 0 | 5 (`CF,OF,SF,ZF,PF`) | `false` |
| `bsort` `0x40108e` | 4 | 32 -> 16 | 5 (4) | 0 / 0 | 0 | 5 (`CF,OF,SF,ZF,PF`) | `false` |

### 3.2 Why Each Benchmark Lags QEMU (Root Causes)

1. **Hidden Chaining Bug (`253,063` & `20,073` `JitEngine::run` exits!):** In `crates/gndli-jit/src/engine.rs:581-584`, on `JitExitReason::NextBlock`, the engine records `prev_block_key = Some(key)` — the block where `JitEngine::run` *entered* the chain, **not** the block `D` whose unchained stub actually returned! Calling `cache.link_outgoing(key)` (`runtime.rs:522`) re-checks the already-linked entry block and **never links `D`**, nor does `insert_block` link pending incoming edges targeting a newly compiled block. On `bench_crc32`, the outer loop's `20,000` iterations (`reps = 20,000`) every single time bounce back to Rust; on `bench_bsort`, `253,063` outer-loop transitions (`~50%` of `4,000 * 127 = 508,000`) bounce back to Rust — and every single bounce allocates a fresh `BTreeSet<u64>` + `Vec<u64>` to diff breakpoints (`engine.rs:365-378`) even when zero breakpoints are set!
2. **Missing Multi-Block Superblock Tracing (`65.0M` tail-calls in `bench_bsort`, `15.4M` in `bench_crc32`):**
   - `bench_bsort`'s inner loop (`4,000 * 128 * 127 / 2 = 32.512M` iters, `292.6M` of `302.9M` insns = `96.6%`) ping-pongs between `0x401080` (4 insns: 2 loads + `cmp` + `jge`) and either `0x401089` (swap + tail, 6 insns) or `0x40108e` (tail, 4 insns). Because `lift_single_block` stops at `jge`, `has_self_loop` is `false` on all three blocks! Every iteration performs **2 full Tier-2 `return_call` transitions** (`65.0M` total), each executing:
     - *Epilogue:* flush 4 written pinned qwords (incl. 2 dead flag buckets!), store 4 `JitContext` fields (`insns_executed`, `icount_budget`, `next_pc`, `next_ctx_w0`), branch on `smc_var != 0`, branch on `new_budget == 0`, `return_call` exit stub -> `jmp rel32`.
     - *Prologue:* load 8 `JitContext` fields (`tier2_cranelift.rs:461-493`), **2 redundant bounds checks** (`regs_len >= min_regs_bytes`, `unique_len >= min_unique_bytes`, even though `engine.rs:437` already guaranteed `cache.max_*_bytes()`!), load 5–7 pinned qwords, branch on `budget < needed`.
     - That is `~35` host instructions + `~20` memory ops of pure plumbing per **3.3–5 guest instructions**!
   - `bench_crc32`'s inner `0x401060` self-loops for only **8 iterations** per byte (`5.12M` bytes), so it still pays `15.36M` full block transitions (`0x401060 -> 0x401075 -> 0x401040 -> 0x401060`) = 1 exit per 24 guest insns.
3. **Zero TLB Misses, Massive Inline TLB Overhead (`bench_bsort`):** `tlb_ep_delta` is only `9–14` (only 2–3 hot pages; helper calls are ~0 after warm-up). The memory cost is `tier2_emit.rs:471-600` emitting **3 branches + 10 ALU/load ops** for *every* `LoadRam`/`StoreRam` (`page_off > 4092`, **`tlb_base != 0`** — always true in `run_native`!, `entry_tag == want_tag`), totaling `~97.5M` probes (`~292M` branches) in `bench_bsort` even though `[rax]` and `[rax+4]` are 4 bytes apart on the same page!
4. **Redundant Flag Computation & Broken DSE Across Loads/Stores:**
   - `pcode_passes.rs:581,587` resets `dead_regs = scratch_reg_bytes` on **every** `LoadRam`/`StoreRam` and **every** `CBranch` (`pcode_passes.rs:568`). Hence `bsort` `0x401080` gets **0% DSE** (`17 -> 17` ops), and **every** hot block across all 4 benchmarks computes and bit-packs all **5** flags (`CF, OF, SF, ZF, PF`, including `popcnt` for `PF` and `IntSBorrow`/`IntSCarry` for `OF`) into buckets `64` and `65` via `band_imm_s + ishl_imm_s + bor`!
   - Even in `bench_fib` (50M self-loop iters, 0 memory ops, 14 `t2_entries`), `4` of `5` flags (`CF, OF, SF, PF`) written by `cmp r8d, edx` at `0x401052` are immediately overwritten by `add edx, 1` at `0x401043` on the back-edge — `~200M` wasted flag ops! And `pcode_passes.rs:547` also skips DSE completely on any instruction with an intra-op branch (e.g. `cmovcc`, ARM `IT`).
   - Additionally, `tier2_emit.rs:23` sets `MAX_PINNED_QWORDS = 24` on `x86_64` (only ~12 allocatable GPRs after `rsp`, `rbp`, `rdi` = `ctx`, with `preserve_frame_pointers = true` burning `rbp`), risking host stack spills on larger blocks/superblocks; and `bench_crc32`'s `45` bailouts (`611` `t0_insns`) come from GCC's auto-vectorized SSE2 `buf[256]` init loop in `app_main` (`16` iterations, negligible runtime).

### 3.3 Ranked Optimization Plan (`gndli-jit`, `gndli-agent`, `gndli-cli`, `gndli-system`)

| Pri | Optimization | Exact Files & `cit` Primitives | Expected Impact |
| ---: | --- | --- | --- |
| **J0** | **Fix chain-exit linking + empty-BP alloc** | `runtime.rs`: add `pending_incoming: BTreeMap<BlockKey, Vec<(BlockKey, usize)>>` and call `link_incoming(key)` inside `insert_block` (O(1) amortized, zero hot-path cost). `engine.rs`: skip `BTreeSet` diff when `emu.breakpoints().is_empty() && self.synced_emu_bps.is_empty()`. | Drops `t2_entries` from `253k`/`20k` to `< 30`; instant **+15–30%** on `bsort`, **+5–10%** on `crc32` (~60 LOC!) |
| **J1** | **Multi-block superblock tracing in Tier-2** | `gndli-jit/src/superblock.rs` (new, `< 500` LOC) + `tier2_cranelift.rs`: starting at a hot loop header (e.g. `t2_threshold` hit on a backward branch target or side exit), collect up to `max_blocks = 16` / `max_insns = 128` via bounded greedy DFS/BFS following direct `Branch`/`CBranch` edges (stopping at `Call`/`Return`/`BranchInd`/context change/breakpoints). Include both arms of small diamonds (like `bsort`'s 2-insn swap `0x401089`!). Emit one Cranelift function with internal CFG blocks, a single prologue/epilogue, pinned SSA `Variable`s across the whole region, and internal loop back-edge(s). Register every covered PC range for SMC invalidation via `JitCodeCache::invalidate_range` and per-instruction `TrapSiteRecord`s. | Eliminates `65M` tail-calls in `bsort` and `15.4M` in `crc32`: **`bsort` `~398 -> 1,000–1,400` MIPS (2.5–3.5×)**, **`crc32` `~899 -> 1,700–2,200` MIPS (2×)** |
| **J2** | **Cross-block dead-flag elimination** | `pcode_passes.rs` / `superblock.rs`: run backward bitset liveness over the superblock CFG (starting with "all flags live" only on *external* exits, NOT internal edges or back-edges!). On `fib` `0x401040`, `cmp`'s `CF/OF/SF/PF` become dead across the self-loop; emit only `ZF` (and materialize `CF/OF/SF/PF` only on the cold loop-exit edge by saving `(lhs, rhs, op)` or recomputing!). Similarly, defer flag writes across `LoadRam`/`StoreRam` into the cold `fault_blk` so normal non-faulting execution skips them while preserving exact architectural fault state! | **`fib` `~1,492 -> 2,400–2,800` MIPS (1.7×)**; additional **+25–40%** on `crc32`, `bsort`, `tea` |
| **J3** | **Inline TLB fast-path + optional `SIGSEGV` fast-mem** | *Stage A (portable, `#![forbid]`-friendly):* in `tier2_emit.rs`, delete the always-true `tlb_base != 0` branch; combine tag+cross-page check into a single compare using `(addr + size - 1)` when `addr` is aligned or cache the last `(base_reg, page_tag, addend)` inside a superblock (so `[rax]` and `[rax+4]` share 1 TLB probe when `page_off <= 4088`!); emit `slow_blk` out-of-line with Cranelift `cold_blocks` hint. *Stage B (Linux `x86_64` opt-in):* reserve a `4 GiB` (+ guard) `mmap(PROT_NONE)` region via `cit` when guest RAM fits in 32-bit flat VA with no watchpoints/SMC/MMU, emit a single unguarded load/store, record `(fault_off, cold_stub_off)` in `cit::HostPcMap::insert_slot_with_recovery`, and install a `SIGSEGV` handler calling lock-free `HostPcMap::lookup_recovery(rip)` to redirect `RIP` to the cold fallback stub (falling back cleanly to Stage A when `create_pc_map()` is `None`, paging is on, or address `>= 4 GiB`). | Stage A: **+20–35%** on `bsort`; Stage B: **+40–60%** on memory-heavy workloads (zero `unsafe` outside `gndli-jit` signal handler) |
| **J4** | **Prologue/epilogue & `icount_budget` tightening** | (1) Track **one** counter (`cur_budget`) instead of both `budget_var` and `exec_var`; compute `insns_executed += init_budget - cur_budget` once on external exit. (2) Inside a superblock, charge `icount_budget` once per **loop back-edge / exit** (batching straight-line/diamond edges up to `max_insns`). (3) Drop per-entry `regs_len`/`unique_len` runtime checks on chained entries (`engine.rs:437` already guarantees `max_*_bytes()`). (4) Drop `smc_var` branch when `opt.has_any_store == false`. (5) Cap `MAX_PINNED_QWORDS` by host ISA (`12` on `x86_64`, `20` on `aarch64`) to prevent Cranelift spills, and set `preserve_frame_pointers = false` on `x86_64` when `HostPcMap` is active (frees `rbp`). | **+15–25%** across all 4 benchmarks; cuts compiled code size ~25% |
| **J5** | **`aarch64` host Tier-2 chaining** | `tier2_cranelift.rs:95,127,276`: enable `CallConv::Tail` + `EXIT_STUB_BYTES = 16` on `#[cfg(all(target_arch = "aarch64", not(target_os = "windows")))]` using `cit::emit_patchable_aarch64_b` (`BranchPatchKind::Aarch64Branch26`) and a 3-insn fallback stub (`mov w0, #0; str w0, [x0, #EXIT_REASON]; ret`), using `0xd503201f` (`NOP`) pad instead of `0x90`. *(Note: for future multi-arch Tier-1 copy-and-patch stencils, `cit-js`'s `ops/*.ops` + `stencils/{x86_64,aarch64}/generate_stencils.py` pattern demonstrates clean offline C-to-stencil emission with `cit` relocs.)* | Brings `aarch64` Linux hosts to full direct-chained Tier-2 parity |
| **J6** | **Wire `JitEngine` into CLI, `gndli-agent`, `gndli-system`** | (1) Add `gndli-jit` to `crates/gndli-agent/Cargo.toml` and `ALLOWED_INTERNAL_DEPS["gndli-agent"]` in `scripts/lint_hygiene.py` (L5 -> L3, strictly acyclic; update [ADR 0001](../adr/0001_architecture_and_learnings.md) table). (2) Add `use_jit: bool` to `EmuRunRequest` (`session_emu.rs`), MCP `emu_run`, and `gndli emu --jit` (`args_sub.rs`, `commands.rs`), routing to `JitEngine::run` whenever `!record_ttd && trace_disabled` (and flushing `jit` on `emu_snapshot` restore). (3) In `gndli-system/src/chip.rs`, `Chip::new` (`:152`) and `Chip::run_instructions` (`:637`) **already** wire `JitEngine` when `ChipConfig::use_jit = true`; expose `--jit` on `gndli sys` / `sys_boot`, disable `allow_tlb` (or sync `tlb_epoch`) when live paging is active, and verify `Chip::restore` calls `jit.invalidate_range` / `flush` (already checked at `:830`). | Unlocks `400–2,500` MIPS in CLI, MCP, and full-system boards (up from `1–2` MIPS Tier-0) |

---

## 4. Full `gcc -static` & Rust `musl` User-Mode ELF Probe

Compiled `01_control_flow.c` and `14_crypto_crc_tea.c` with `-static -O2 -std=c11` across all 4 GCC cross-compilers plus a minimal `hello_musl.rs` (`println!("musl:385")`) with `rustc -O --target x86_64-unknown-linux-musl` (default static-PIE and `-C relocation-model=static` no-PIE), verified `exit 0` under native/`qemu-*`, and ran each under `examples/emu_run --max-insns 200000`:

| ISA | Binary | `icount` | Stop PC (Symbol) | Exact First Failure | Root Cause & Exact Fix |
| --- | --- | ---: | --- | --- | --- |
| `x86_64` | `01_control_flow` | 179,946 | `0x40e05b` (`tcache_init+0x8b`) | `unmodeled userop pshuflw (#187)` | `f2 0f 70 c8 00` (`pshuflw xmm1, xmm0, 0x0`). Implement `pshuflw` (and sibling `pshufhw`, `pshufd`, `punpck*`, `pmovmskb`, `pcmpeqb` SSE2 baseline) in `gndli-emu/src/overlay_handlers.rs` (note: `pshuflw` was patched in `gndli-sleigh` lifting, not yet handled in Tier-0!). |
| `x86_64` | `14_crypto_crc_tea` | 137,786 | `0x40e05b` (`tcache_init+0x8b`) | `unmodeled userop pshuflw (#187)` | Same glibc `malloc` `tcache_init` SSE2 path (reached *after* `main` computed output and called `printf`!). |
| `aarch64` | `01_control_flow` | 5,034 | `0x4396dc` (`strrchr+0xdc`) | `unmodeled userop NEON_umaxp (#272)` | `6e22a445` (`umaxp v5.16b, v2.16b, v2.16b`). Implement `NEON_umaxp` (and glibc string-routine companions `NEON_uminp`, `NEON_addp`, `NEON_shrn`, `NEON_cmeq`, `NEON_umaxv`, `NEON_uminv`) in `overlay_handlers.rs`. |
| `aarch64` | `14_crypto_crc_tea` | 5,034 | `0x43969c` (`strrchr+0xdc`) | `unmodeled userop NEON_umaxp (#272)` | Identical glibc `strrchr` (called during `_dl_non_dynamic_init` on `argv[0]`). |
| `arm` | `01_control_flow` | 1,350 | `0x1cd94` (`__tls_init_tp+0x4`, Thumb-2) | `unmodeled userop coprocessor_movefromRt (#8)` | `ee1d 5f70` (`mrc 15, 0, r5, cr13, cr0, {3}` = `TPIDRURO`). `SysOp::ArmSetTls` (`linux_user.rs:594`) *already* stores `cpu.seg_bases.tpidruro`! Add `coprocessor_movefromRt` handler returning `tpidruro` for `(cp=15, opc1=0, crn=13, crm=0, opc2=3)` (and `tpidrurw` for `opc2=2`). |
| `arm` | `14_crypto_crc_tea` | 1,350 | `0x1ca94` (`__tls_init_tp+0x4`) | `unmodeled userop coprocessor_movefromRt (#8)` | Identical glibc TLS init. |
| `riscv64` | `01_control_flow` | **155,212** | `0x32550` (`__pthread_kill_impl`) | `syscall exit (134)` — stderr: `*** stack smashing detected ***` | **Confirmed bug at `gndli-emu/src/linux_user.rs:518`!** `SysOp::Fstat` unconditionally writes `let zeros = [0u8; 144];` into `stat_buf`. On asm-generic `riscv64`/`aarch64`, `sizeof(struct stat) == 128` (and `88`/`104` on `arm32`), overflowing the stack by 16 bytes right into glibc's stack canary during `fstat(1, ...)` right before `write(1, "01_control_flow:...", 33)`! Fix: `match isa.arch { X86_64 => 144, Aarch64 | Riscv64 => 128, Arm | Thumb => 88, _ => 128 }`. |
| `riscv64` | `14_crypto_crc_tea` | **120,201** | `0x32570` (`__pthread_kill_impl`) | `syscall exit (134)` — `*** stack smashing detected ***` | Same `fstat` 144-byte overwrite bug! |
| `x86_64` | `hello_musl` (PIE) | 10,986 | `0x4681e` (`abort+0x7d`, `hlt`) | `halted` (aborted) | `musl` startup + Rust `std::sys::pal::unix::sanitize_standard_fds` calls **`poll(fds, 3, 0)`** (syscall `7` on `x86_64`), which is **absent** from `linux_user.rs` (`ENOSYS` -> `abort()`). Plus `hello_musl` is `ET_DYN` (static-PIE), needing `AT_PHDR`/`AT_PHENT`/`AT_PHNUM`/`AT_BASE`. |
| `x86_64` | `hello_musl` (no-PIE) | 1,363 | `0x44360e` (`abort+0x7d`, `hlt`) | `halted` (aborted, `RBX = poll`) | Confirms missing `poll` (syscall `7`) is the exact first blocker (`Sigaltstack`, `RtSigaction`, `RtSigprocmask` are already implemented at `linux_user.rs:505-508`!). |

### 4.1 Follow-On Syscalls & `auxv` Required (from `qemu-* -strace`)

Once the first blockers above are fixed, `qemu-{x86_64,aarch64,arm,riscv64} -strace` shows the complete startup syscall trace to `exit_group(0)`:
- **Missing syscalls to add in `linux_user.rs`:**
  - `poll` (`x86_64=7`, `arm=168`) / `ppoll` (`x86_64=271`, `aarch64/riscv64=73`, `arm=336`): set `revents = events & (POLLIN|POLLOUT)` for `fd in 0..=2` and `POLLNVAL` otherwise; return count of ready fds (or `0` when `events == 0`).
  - `statx` (`x86_64=332`, `aarch64/riscv64=291`, `arm=397` — currently `ENOSYS` at `:538`): used by 32-bit `arm` glibc (`statx(1, "", AT_EMPTY_PATH, ...)`). Return `ENOSYS` only for unknown fds; fill `256`-byte `struct statx` (`stx_mask`, `stx_blksize = 4096`, `stx_mode = S_IFCHR | 0o620`) for `fd in 0..=2`.
  - `ugetrlimit` (`arm=191`): forward to existing `SysOp::Prlimit64` (`8 MiB` soft stack, `RLIM_INFINITY` hard).
  - `riscv_hwprobe` (`riscv64=258`): return `0` with conservative `IMA` / `IMAFDC` mask (or `-ENOSYS`, which glibc already handles cleanly; returning `0` with empty/baseline pairs is safer for newer glibc).
  - `fstat` (`linux_user.rs:518`): also verify `fstat64` (`arm=197`, `104` bytes) and `newfstatat` with `AT_EMPTY_PATH` (`0x1000`) for `fd in 0..=2`.
  - `mprotect` (`PROT_NONE` guard pages in Rust `musl` stack-guard setup): verify `mmap(MAP_FIXED, PROT_NONE)` and `mprotect` succeed cleanly without dropping `MAP`.
- **Missing `auxv` entries in `linux_user.rs:203` & `emu_run.rs:300` (and `gndli-agent/src/session_emu.rs`):**
  - Currently `setup_initial_stack` emits only `AT_PAGESZ`, `AT_UID`, `AT_EUID`, `AT_GID`, `AT_EGID`, `AT_RANDOM` (`AT_ENTRY` is defined at `:28` but never populated by `emu_run.rs`!).
  - Add `AT_PHDR (3)`, `AT_PHENT (4)`, `AT_PHNUM (5)`, `AT_ENTRY (9)`, `AT_CLKTCK (17, 100)`, `AT_HWCAP (16, 0)`, `AT_SECURE (23, 0)`, `AT_EXECFN (31, ptr to argv[0])` via an `ElfAuxvInfo` helper on `LoadReport` (needed for static-PIE `musl` self-relocation and `PT_TLS` discovery!).
- **Missing `CallOther` note:** Also check `cpuid` leaf `1`/`7` feature bits in `overlay_handlers.rs:476` — keep AVX/AVX2/AVX-512 bits **0** so glibc IFUNC resolvers select SSE2 baseline instead of unmodeled AVX2 string routines!

---

## 5. Live MMU, GDB TCP, TTD, Loader & `.sla` v4 Audit

### 5.1 Live `AddressTranslator` Hook into `Chip` + `SoftMmu` (Zero `unsafe`, Zero Paging-Off Overhead)

**Constraint:** `gndli-emu` (`SoftMmu`, L3) enforces `#![forbid(unsafe_code)]`, while `AddressTranslator` (`X86Paging`, `Aarch64Vmsa`, `RiscvSv`) lives in `gndli-system` (L3, depends on `gndli-emu`). `SoftMmu` also serves as the backing `PhysMem` for page-table walks (`SoftMmuPhys`).

**Cleanest architecture:**
1. **Minimal trait in `gndli-emu/src/mem/mod.rs` (zero `unsafe`):**
   ```rust
   pub enum VaAccess { Read, Write, Exec }
   pub struct VaTranslation { pub paddr: u64, pub page_size: u64, pub writable: bool, pub executable: bool }
   pub trait VaTranslator: Send + Sync {
       fn is_enabled(&self) -> bool;
       fn translate(&self, space: AddressSpaceId, vaddr: u64, access: VaAccess,
                    phys_read: &mut dyn FnMut(u64, &mut [u8]) -> Result<(), MemFaultKind>,
                    phys_write: &mut dyn FnMut(u64, &[u8]) -> Result<(), MemFaultKind>)
                    -> Result<VaTranslation, MemFaultKind>;
   }
   ```
   *(Passing two closures instead of `&mut SoftMmu` breaks the borrow cleanly with **zero `unsafe`**, because `SoftMmu` extracts `let tr = self.translator.as_ref().map(Arc::clone)` or stores `spaces` separately from `translator` — actually `Arc<dyn VaTranslator>` with internal `Mutex` in `gndli-system` is `Clone`-cheap, `Send + Sync`, and keeps `SoftMmu::spaces` independently borrowable via `read_phys_raw` / `write_phys_raw`!)*
2. **Zero overhead when paging is off:** Add `paging_enabled: bool` + `translator: Option<Arc<dyn VaTranslator>>` on `SoftMmu`. Every hot path (`read_bytes`, `write_bytes`, `fast_page_read`, `fast_page_write`) checks `if !self.paging_enabled` first — **1 perfectly predicted branch**, identical TLB behavior, zero `Arc` refcount bump, zero `Mutex` lock, zero Tier-2 JIT regression!
3. **Fast JIT execution even when paging is *on*:** When `paging_enabled == true`, `fast_page_read(space, vpfn)` / `fast_page_write(space, vpfn)` translates `vaddr = vpfn << 12` on TLB miss -> gets `paddr`, fetches the underlying `PageData` for `paddr >> 12` (returning `None` if `!writable` on write or if `paddr` is an MMIO aperture or has watchpoints/CoW), and `NativeTlb` caches `tag = vaddr & ~0xfff`, `addend = host_base(ppfn) - vaddr_page_base`! Tier-2 JIT's inline TLB stays **100% unchanged** — it maps VA directly to host RAM!
4. **Coherency & snapshots:** Any `Chip` system-register write (`CR0.PG`, `CR3`, `CR4`, `SCTLR_EL1`, `TTBR0/1_EL1`, `TCR_EL1`, `satp`) or `INVLPG`/`TLBI`/`SFENCE.VMA` `SysUserOp` calls `mmu.flush_all_tlbs()` (bumping `tlb_epoch`, automatically invalidating `NativeTlb` via `sync_mmu`) and updates `mmu.set_paging_enabled(tr.is_enabled())`. Store serialized translator state inside `ChipSnapshot` (alongside `el3`/`sau`/`smm`) so CoW snapshots stay atomic and `wasm32`-clean.
   - *Caution on cross-page accesses & self-modifying code:* `SoftMmu::read_bytes`/`write_bytes` already split across `4 KiB` boundaries; translate each page independently, and key `IN_CODE_CACHE` on **physical** page (or invalidate JIT cache on `CR3`/`ASID` switch / `tlb_epoch` delta when `paging_enabled` is true; key `BlockKey` by `paddr` if supporting multi-process ASIDs without flushing!).

### 5.2 GDB TCP Listener, `gdb-multiarch` `target.xml`, & TTD over MMIO

1. **TCP listener (`crates/gndli-system/src/gdb_tcp.rs`, new `< 250` LOC, `#[cfg(not(target_arch = "wasm32"))]`):**
   - `gdb.rs` is already `1,037` LOC (close to `1,200` cap) and defines `pub trait GdbConnection { fn read_byte(&mut self) -> Result<Option<u8>, SysError>; fn write_all(&mut self, data: &[u8]) -> Result<(), SysError>; }`.
   - Implement `TcpGdbConnection(BufReader<TcpStream>, TcpStream)` (`set_nodelay(true)`, `read_byte` returns `Ok(None)` on `WouldBlock` or EOF sentinel, bounded read timeout for `Ctrl-C` `0x03` interrupt polling).
   - Bind `TcpListener::bind(addr)` (default `127.0.0.1:0` or `127.0.0.1:1234`, warn on non-loopback) and print the bound port; expose `--gdb <host:port>` on `gndli sys` and `gndli emu`.
2. **`gdb-multiarch` `target.xml` (`crates/gndli-system/src/gdb_xml.rs`):**
   - As documented at `gdb_xml.rs:212-235`, `arm` and `riscv64` already load cleanly in `gdb-multiarch`, while `gdb-multiarch` rejects:
     - **`aarch64`:** requires `cpsr` (32-bit, `regnum="33"`) in `org.gnu.gdb.aarch64.core`. SLEIGH models live `NG`, `ZR`, `CY`, `OV` as 1-byte regs. Fix: add `GdbRegBacking::PackedFlags` (alongside `Varnode(Varnode)`) in `GdbRegDesc` to pack `(NG<<31 | ZR<<30 | CY<<29 | OV<<28)` on `g`/`p` read and unpack on `G`/`P` write — **honest** architectural synthesis, not a dummy zero!
     - **`x86_64`:** requires 32-bit `eflags` (packed from `CF/PF/AF/ZF/SF/TF/IF/DF/OF` + reserved bit 1), six 32-bit segment selectors (`cs, ss, ds, es, fs, gs` — zero-extended from 16-bit SLEIGH `CS..GS`), eight 80-bit `st0..st7`, and eight 32-bit `fctrl..fop`. Alternatively, emit a `GdbXmlMode::GdbCompat` (default for TCP, keeping `StrictSleigh` for existing unit tests) where `cs..gs` are zero-extended and `st0..st7`/`fctrl..fop` use `GdbRegBacking::UnmodeledZero` (or SLEIGH `ST0..ST7` when present), verified live with `gdb-multiarch -batch -ex "target remote 127.0.0.1:$PORT" -ex "info reg"` (asserting zero `Architecture rejected target-supplied description`!).
3. **TTD routing in `GdbServer::exec_selected` (`crates/gndli-system/src/gdb.rs:662-685`):**
   - **Current bug:** when `self.ttd` is attached, `exec_selected` calls `ttd.record_run(chip.emu_mut(), insns)` directly — bypassing `chip.run_instructions` completely, so MMIO watchpoints return raw `T05` traps and never hit `BusRouter` or `SysUserOpHandler`!
   - **Fix:** add `TtdSession::record_external_event(&mut self, cursor, payload)` (or `Chip::run_instructions_traced(&mut self, max_insns: u64, ttd: Option<&mut TtdSession>) -> Result<SysExit, SysError>`). Inside `run_instructions_traced`, step `emu` inside `ttd.record_run` (so syscalls/RDTSC/checkpoints stay recorded); whenever `EmuExit::Watchpoint` hits a `BusRouter` MMIO aperture, call `dispatch_mmio_instruction`, and on MMIO **read**, push `NondetPayload::MmioRead { space, addr, data }` (already defined at `gndli-emu/src/ttd.rs:51`!) into `ttd.log_mut()` at the current `TtdCursor` before resuming the loop. During `reverse_step`/`reverse_continue`/`seek`, drive replay through a `ChipReplayBridge` so `Watchpoint` MMIO reads consume the logged `NondetPayload::MmioRead` bytes (and suppress re-mutating live peripheral side effects) and MMIO writes are skipped/replayed cleanly. Also disable `chip.jit` while `ttd.is_some()`.

### 5.3 `gndli-loader`: `.eh_frame` FDEs, Pure-Rust UPX, & Optional `pdb`

1. **`.eh_frame` FDE discovery (`crates/gndli-loader/src/eh_frame.rs`, new `< 220` LOC):**
   - `gimli = "0.31"` is already in `Cargo.toml`! In `object_load.rs`, after loading sections, if `.eh_frame` exists (ELF/Mach-O), construct `gimli::EhFrame::new(data, endian)` with `BaseAddresses::default().set_eh_frame(sec_vaddr).set_text(text_vaddr).set_got(got_vaddr)`. Iterate `eh_frame.entries(&bases)` (capped at `MAX_EH_FDES = 500_000`), parsing `CieOrFde::Fde` via `parse(|_, bases, off| eh_frame.cie_from_offset(bases, off))`, and insert missing function starts `initial_address()` + size `len()` with `ProvenanceKind::Loader` (`"eh_frame"`) into `ProgramTx` (skipping addresses already covered by `.symtab`/DWARF, normalizing ARM Thumb LSB). Critically unlocks stripped-binary function discovery on `eval/corpus_varied` and CFF clustering!
2. **Pure-Rust UPX unpacker (`crates/gndli-loader/src/upx.rs`, new `< 380` LOC, `#![forbid(unsafe_code)]`, `wasm32`-clean):**
   - `detect.rs:106` already parses `l_info` / `PackHeader` (`magic`, `version`, `format`, `method`, `level`).
   - Implement clean-room bounded bit-reader (32-bit LE word refill) for the three NRV methods (`M_NRV2B_LE32 = 2`, `M_NRV2D_LE32 = 5`, `M_NRV2E_LE32 = 8`), strictly from the published UCL/NRV bitstream specification (zero GPL UCL code copied!). Note `M_LZMA = 14` should return a clean `UnsupportedUpxMethod(14)` error (or use permissive `lzma-rs` later).
   - Enforce `MAX_UNPACK_BYTES = 128 * 1024 * 1024` (bomb guard), verify `p_info` block headers + Adler-32 checksum (reuse `flate2`/`adler2` or 15-line pure-Rust Adler-32) and `u_len`, apply x86 `E8`/`E9` (filter `0x26`/`0x49`) / ARM `BL` unfiltering when `filter != 0`, and handle multi-block ELF `p_block` concatenation to reconstruct the original ELF image. Expose via `LoadOptions::unpack_upx: bool` (default `true` for CLI/agent, fail-closed returning packed image + `LoadDiagnostic` on failure).
3. **Optional `pdb = "0.8"` (`feature = "pdb"`, default off or on for native, `wasm32`-clean via `Cursor<&[u8]>`):**
   - `pdb 0.8.0` on crates.io is dual-licensed `MIT OR Apache-2.0` (older metadata noted `MIT`) with runtime deps `fallible-iterator ^0.2` (`MIT OR Apache-2.0`), `scroll ^0.11` (`MIT`), `uuid ^1.0` (`Apache-2.0 OR MIT`) — **verify exact resolved transitive licenses via `cargo metadata` when adding**.
   - Parse global/public symbols (`dbi`, `global_symbols`, `procedure` records) and TPI struct/enum/typedef records into `ProgramTx` (`ProvenanceKind::Loader`, `"pdb"`) when `--pdb <path>` is passed (or sibling `.pdb` matched by PE CodeView `RSDS` GUID+age).

### 5.4 `gndli-sleigh` Clean-Room `.sla` v4 Reader (`137 / 137` Ghidra 12.2 Specs)

Verified against Ghidra 12.2's `Ghidra/Processors/`:
- **137 / 137** `.sla` files across **38** processor families (`12.3 MB` total on disk), **100%** carry header magic `b"sla\x04"` (`FORMAT_VERSION = 4`).
- Largest files: `AARCH64BE.sla` (`489.7 KiB`), `x86-64.sla` (`489.3 KiB` -> `4,469,963 B` zlib-inflated), `AARCH64_AppleSilicon.sla` (`485.5 KiB`), `AARCH64.sla` (`483.7 KiB` -> `4,049,277 B`), `x86.sla` (`428.9 KiB`), `hexagon.sla` (`233.2 KiB` -> `1,511,071 B`).
- **Implementation (`crates/gndli-sleigh/src/sla_v4/{mod,decode,model,exec}.rs`, ~900–1,100 LOC total across 4 files, each `< 350` LOC, `#![forbid(unsafe_code)]`, `wasm32`-clean):**
  1. Verify `b"sla\x04"` header; inflate remainder with `flate2::read::ZlibDecoder::new(cursor).take(MAX_SLA_UNCOMPRESSED + 1)` (`MAX_SLA_UNCOMPRESSED = 64 MiB` — rejects zlib bombs cleanly!).
  2. Implement `PackedDecode` per [sleigh_and_lift_design.md](./sleigh_and_lift_design.md) §3.6 (`0x40` open, `0x80` close, `0xc0` attr, `0x20` extended 7-bit ID, `ttttllll` typed values `1..=7`, `54` attribute IDs, `88` element IDs).
  3. Build decision-tree matcher + subtable/constructor/symbol/pattern-expression/construct-template tables, implementing `SleighBackend` (`backend.rs:36`) directly!
  4. In `LanguageRegistry::load_language`, prefer precompiled `.sla` (when present next to `.ldefs`) with instant load (`~5–15 ms`, ~`20 MiB` RSS vs `506 ms` / `177 MiB` for `.slaspec` PEG compilation!), falling back to `WazabinBackend` for `.slaspec`-only or agent-synthesized `SpecModel` specs.
  5. **Gate:** Load & decode-validate all **137 / 137** `.sla` files (including `Hexagon` / `MIPS` / `PowerPC` / `SPARC` / `LoongArch` / `AVR` / `8051` / `Xtensa` / `Tricore`), and diff `SlaV4Backend` vs `WazabinBackend` on all 4 core ISAs (`25,678` corpus insns, `0` mnemonic/length/P-Code diffs).

### 5.5 `gndli-query` `F1 -> F3` Promotion on the 5 Corpus CWEs

Currently `run_cwe_suite` (`cwe.rs:373`) tags all findings `FindingFidelity::F1`. `promote_finding_with_emu` (`symbex_mem.rs:175`) already exists, but has two gaps:
1. **Reachability != Vulnerability:** `reached` (`symbex_mem.rs:208`) promotes to `F3` merely when `emu.pc() == target_addr` — a *safe* input hitting `copy_and_sum_unsafe` or `alloc_size_vuln` would falsely promote! Add `pub trait SinkOracle { fn check(&self, emu: &Emulator, finding: &Finding) -> Option<String>; }` and require `oracle.check()` (or `SanitizerTrap`) for `F3` promotion.
2. **Dynamic PLT stubs for `eval/corpus_out/`:** Add a minimal `PltStubHandler` (intercepting unresolved PLT/GOT calls via breakpoint table on imported function addresses, `wasm32`-clean, **zero host OS execution**) covering `malloc`/`calloc`/`free` (wired to `AsanHeap`), `memcpy`, `strlen`, `strcmp`, `strtoul`, `snprintf`, `printf`, `getenv`, and a **virtual no-op `system()` oracle**.

| Fixture | Target Function | Symbolic / `F2` Predicate | `F3` Concrete Witness & `SinkOracle` |
| --- | --- | --- | --- |
| `15_cwe121_stack_overflow` | `copy_and_sum_unsafe(src, n)` | Reach `memcpy(buf, src, n)` with `n > 32` | Run with `n = 40` (or `main` `--trigger` + 40 `'A'`s); `memcpy` stub oracle confirms `n (40) > stack_slot_size (32)` |
| `16_cwe190_int_overflow` | `alloc_size_vuln(count, elem)` | `u64(count) * u64(elem) + 16 > u32::MAX` (solved via `Z3CliSolver` or `SmtPure`) | Run with e.g. `count = 0x10001, elem = 0x10001`; `OverflowOracle` at `ret` confirms `u64(count)*u64(elem)+16 != u64(ret_u32)` |
| `17_cwe134_format_string` | `emit_untrusted(fmt)` | Reach `raw_printf(fmt)` with writable/tainted `fmt` | Run with `fmt = "%x%x%x%n"` in synthetic RW buffer; `printf` stub oracle confirms `!in_rodata(fmt) && contains('%')` |
| `18_cwe416_uaf_pattern` | `handle_session(trigger_uaf)` | Reach `dangling->role` with `trigger_uaf != 0` | Run with `trigger_uaf = 1` and `asan_heap = true`; `malloc`/`free` stubs trigger real `EmuExit::SanitizerTrap(HeapUseAfterFree)` |
| `19_cwe078_cmd_injection` | `run_ping_wrapper(host, do_exec)` | `do_exec != 0` && `getenv("GNDLI_ALLOW_UNSAFE_SINK") == "1"` | Run with `host = "127.0.0.1;id"`, `do_exec = 1`, env `"1"`; virtual `system()` stub confirms tainted shell metachar (`;`) in `cmd` (never spawns shell!) |

---

## 6. Prioritized Phase U1–U3 Roadmap & Gates

| Phase | Track | Primary Crates / Files | Key Deliverables | Hard Exit Gate |
| --- | --- | --- | --- | --- |
| **U1** | **Decompiler Quality (`D1–D8`)** | `gndli-ir`, `gndli-decomp`, `gndli-loader/src/dwarf.rs` | Stack promo fix, `Implied` `Load`/`LoadSlot` inline, 32-bit narrowing, `PtrAdd`/`arr[i]`, `(uintptr_t)` & suffix cleanup, `for` lifting, DWARF local vars, idioms, BST CFF (`cff.rs`) | `core10` SLOC `<= 6,900` (`-45%+`), casts `<= 1,500` (`-76%+`), `for >= 75`, `arr[i] >= 180`, `L0 152/152`, `L1 38/38`, **`L2 38/38`**, `flattened_fn -O0` unflattened, blind judge lift vs R0 |
| **U1** | **Compilable Rust Backend** | `gndli-decomp/src/{rust_goto_lower,export_rs,print_rs}.rs`, `eval/` | 3-tier goto lowering, `#[repr(C)]` & `extern "C"` exporter, Edition 2024 fixes | `0` `/* goto */` comments; `core10` `x86_64` compiles (`rustc --edition 2024`), links, and passes L2 |
| **U2** | **JIT Wave J-Max (`J0–J6`)** | `gndli-jit`, `gndli-agent`, `gndli-cli`, `gndli-system`, `scripts/lint_hygiene.py` | `link_incoming` fix, superblock tracing, cross-block dead-flag elim, TLB fast-path (+ optional `SIGSEGV` `HostPcMap`), budget batching, `aarch64` chaining, CLI/MCP `--jit` | `bsort >= 1,200` MIPS, `crc32 >= 2,000` MIPS, `fib >= 2,400` MIPS, `tea >= 3,000` MIPS, `T0==T1==T2==QEMU` `11,024/11,024`, `0` RWX |
| **U2** | **Static User-Mode Linux** | `gndli-emu/src/{linux_user,overlay_handlers}.rs`, `gndli-emu/examples/emu_run.rs` | `fstat` arch-sized struct fix, `poll`/`statx`/`ugetrlimit`/`riscv_hwprobe`, `AT_PHDR/PHENT/PHNUM/ENTRY`, SSE2/NEON/`mrc` `TPIDRURO` userops | `9/9` full `gcc -static` (4 ISAs) + Rust `musl` ELFs exit `0` with byte-exact stdout vs `qemu-*` |
| **U3** | **System, Loader, `.sla` v4 & `F3`** | `gndli-emu`, `gndli-system`, `gndli-loader`, `gndli-sleigh`, `gndli-query` | Live `VaTranslator` paging, `gdb_tcp.rs` + `GdbCompat` `target.xml`, TTD MMIO routing, `.eh_frame` FDEs, pure-Rust UPX NRV2B/2D/2E, optional `pdb`, `sla_v4` reader, CWE `F1 -> F3` `SinkOracle` + `PltStubHandler` | Live paging parity, `gdb-multiarch` TCP + reverse-step over MMIO, `137/137` `.sla` v4 loaded & 4-ISA diff clean, `5/5` corpus CWEs promoted to `F3`, `UPX` roundtrip |
| **U3** | **Agentic Workflow Upgrades** | `gndli-loader`, `gndli-agent`, `gndli-query` | Page-remainder base hash-join, `SpecSynth` independent-oracle honesty, residual `v1 -> v2` diff + `StructDriftAnalyzer`, bug-finding code grounding, scoped cache invalidation, `F0` `.note.gondeli` | `0` hygiene violations, `< 1,200` LOC/file, `< 1,024 MiB` tree RSS, `100%` permissive deps, `wasm32` clean |

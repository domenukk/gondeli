# Dynamic Emulation, Multi-Tier JIT, and Full-System Rehosting Audit

- **Scope:** Wave 0 technical audit and Wave 3 integration blueprint for `gndli-emu`, `gndli-jit`, and `gndli-system`.
- **License Policy:** Gondeli is dual-licensed `MIT OR Apache-2.0`. All findings on copyleft projects (`QEMU`, `Unicorn`, `Qiling`, `PANDA`) are strictly conceptual / black-box; zero source code is copied or linked.
- **Related Docs:** [CONTRACT_W1.md](../CONTRACT_W1.md), [HILLCLIMB.md](../HILLCLIMB.md), [qemu_tcg_vs_sleigh.md](../audit/qemu_tcg_vs_sleigh.md), [0001_architecture_and_learnings.md](../adr/0001_architecture_and_learnings.md).

---

## 1. Executive Summary

Gondeli's dynamic stack (Layer 3) separates **semantic truth**, **code generation**, **executable-memory/runtime plumbing**, and **platform/multi-chip orchestration**:

1. **`gndli-emu`** runs the Tier-0 P-Code oracle interpreter directly over `gndli-sleigh::PcodeInst`, owns the split-TLB byte-permissioned SoftMMU, `< 1 ms` copy-on-write (CoW) snapshots, deterministic time-travel debugging (TTD), and inline sanitizers.
2. **`gndli-jit`** uses **`domenukk/cit`** (`0.1.0`, `MIT OR Apache-2.0`) as the **sole** executable-memory, live-patching, PC-map, QSBR, forward-edge CFI, and dynamic Wasm JIT runtime. Tier-1 uses hermetic copy-and-patch stencils (modeled on `cit-js`), Tier-2 uses `cranelift-codegen` + `cranelift-frontend` + `cranelift-native` (`0.138`, **never** `cranelift-jit`) emitting raw bytes directly into `cit::JitPageArena`, and `wasm32` uses `cit::wasm::WasmJitModuleBuilder`.
3. **`gndli-system`** provides Renode-inspired deterministic multi-chip virtual time, bus routing, MMU/IOMMU/SMMUv3 translation, security/trust domains, honest `ExecutionFidelity` accounting, a `#[repr(C)]` `cdylib` plugin ABI, GDB RSP with reverse execution, and an optional `LibAFL` (`0.16.1`, `MIT OR Apache-2.0`) fuzzing bridge.

---

## 2. Close Inspection of `domenukk/cit`

- **Repository:** `https://github.com/domenukk/cit` — inspected at commit `0450b1f4da39be0eb24184621b28097866a4385b` (published on crates.io as `cit = "0.1.0"`; verified `crates/cit/src/` has zero diff against the published crates.io `0.1.0` tarball).
- **License:** `MIT OR Apache-2.0` (`LICENSE-MIT` and `LICENSE-APACHE` at workspace root and per crate).
- **Workspace layout (`resolver = "2"`):**
  - `crates/cit` (`0.1.0`, `edition = "2021"`, `rust-version = "1.95"`): shared W^X runtime, binary-translation primitives, Wasm 2.0 + SIMD128 JIT, frontend SDK. **This is the only crate Gondeli depends on.**
  - `crates/cit-lua` (`0.1.0`, `rust-version = "1.97"`): pure-Rust Lua 5.4 runtime + JIT (reference only).
  - `crates/cit-js` (`0.1.0`, `rust-version = "1.97"`): multi-tier Boa JS JIT + copy-and-patch stencils + declarative `.ops` (architectural reference only).
- **Cargo features (`crates/cit/Cargo.toml`):**
  - `default = ["std"]`
  - `std = ["dep:parking_lot", "dep:stacker", "thiserror/std", "rustc-hash/std"]`
  - `#![no_std]` + `alloc` when `default-features = false` (via `platform::BareMetalExecOps` and optional `BareMetalDualVaOps`).
- **Dependencies of `crates/cit`:** `hashbrown 0.16` (`inline-more`), `parking_lot 0.13` (optional), `rustc-hash 2.1`, `thiserror 2.0`, `wasm-encoder 0.263`, plus `stacker 0.1` (optional, `cfg(not(target_family = "wasm"))`). Dev-only: `criterion 0.8` (non-wasm).
  - **Key detail:** `cranelift-codegen`, `cranelift-frontend`, and `cranelift-native` (`0.138`) live only in `cit`'s workspace table for `cit-lua`/`cit-js`. `cit` itself does **not** pull in Cranelift, keeping `cit` fast to compile and natively `wasm32`-clean.
  - **MSRV & workspace wiring:** Gondeli's root `Cargo.toml` is already aligned to `rust-version = "1.95"` (`edition = "2024"`), and `crates/gndli-jit/Cargo.toml` wires `cit = "0.1.0"` via the default `cit-runtime` feature (opt-out via `--no-default-features`). The workspace dev toolchain is `rustc 1.100.1`.

### 2.1 Verified Public APIs Reused by `gndli-jit`

| Subsystem | Module / `cfg` | Key Public Types & Functions | Role in `gndli-jit` |
| --- | --- | --- | --- |
| W^X Slab Arena | `cit::slab` (`not(wasm)`) | `JitPageArena`, `ExecutableSlabSlot`, `SlabPoolClass::{Hot, Cold}`, `VaWindowInfo`, `ArenaStats`, `FlushReport`, `BatchSlotSpec`, `BatchSlotLayout`, `SLAB_SIZE` (`64 KiB`), `SLOT_ALIGN` (`64`), `DEFAULT_FLUSH_HIGH_WATER_BPS` (`9_000`) | Primary code cache. `with_va_window_slab_size_and_mode` reserves a contiguous `PROT_NONE` window; `Cold` holds Tier-1 blocks & stubs, `Hot` holds Tier-2 superblocks. `try_alloc_exec_with_class` / `try_new_batch_with` pass `(rw_buf, rx_ptr)` for in-place relocation before sealing. `drop_batch` and `MAX_FREE_SLABS = 8` amortize teardown. |
| RSS & Flush Control | `cit::slab` (`not(wasm)`) | `set_release_retired_rw_ptes`, `release_rw_staging_ptes`, `needs_flush`, `window_occupancy_bps`, `create_pc_map`, `attach_qsbr`, `code_cache_flush`, `code_cache_flush_timeout`, `code_cache_flush_shared_pc_map`, `code_cache_flush_chained` | `MADV_DONTNEED` on retired `DualVa` `rw_ptr` PTEs halves steady-state `RssShmem` on Linux/Android without losing `rx_ptr` pages. `code_cache_flush_chained` unchains, waits for QSBR, removes retired PC-map entries, and scrubs/drops slabs at 90% occupancy. |
| Single-Executor Sync Elision | `cit::slab`, `cit::ffi` (`not(wasm)`) | `unsafe JitPageArena::certify_single_executor_owner`, `bind_single_executor_thread`, `is_process_single_threaded`, `SyncCoreOutcome`, `SyncCoreError`, `membarrier_sync_core_count`, `single_worker_sync_skip_count` | Elides `membarrier(PRIVATE_EXPEDITED_SYNC_CORE)` IPIs when a single OS thread executes an isolated arena (even if background compiler threads exist). Automatically re-enables `SYNC_CORE` if `> 1` QSBR worker registers. |
| Standalone W^X Allocator | `cit::alloc` (`not(wasm)`) | `MemfdExecAllocator`, `ExecAllocator`, `CodeBuf`, `AllocParams`, `Placement`, `AllocError`, `InitError`, `CodeRegistrar`, `CptRegistrar` | Standalone `[PROT_NONE \| RX \| PROT_NONE]` mappings (`memfd_create` probing Linux 6.3+ `MFD_EXEC`, Windows `CreateFileMappingW`) for oversized dispatch trampolines, save/restore veneers, or isolated test buffers. |
| Live Branch Chaining | `cit::chaining` (`not(wasm)`) | `WxPatchMode::{StrictSeal, PersistentRw}`, `BranchPatchKind::{X86Rel32, X86JccRel32, Aarch64Branch26}`, `emit_patchable_direct_jump`, `emit_patchable_x86_jmp_rel32` (`<= 8 B`), `emit_patchable_x86_jcc_rel32` (`<= 9 B`), `emit_patchable_aarch64_b` (`4 B`), `PendingBranchPatch`, `patch_branch_atomic_fast`, `patch_branches_batched`, `patch_branches_batched_with_qsbr`, `ExecutableSlabSlot::patch_branch_atomic`, `ChainTargetTable` (`Box<[AtomicU64]>`, 64-byte aligned) | Tear-free `AtomicU32::store(Release)` on naturally 4-byte-aligned branch words (`±2 GiB` x86_64, `±128 MiB` aarch64), batched per slab (zero heap alloc for `<= 16` patches) with at most one `SYNC_CORE`. `ChainTargetTable` supports zero-`mprotect` indirect chaining and platforms without direct `DualVa` patching. |
| Reverse Edges & Promotion | `cit::chaining` (`not(wasm)`) | `ReverseChainList<K>`, `DirectChainEdge`, `IndirectChainEdge`, `UnchainReport`, `UnchainedSources`, `register_direct_edge`, `register_indirect_edge`, `remove_outgoing_edges`, `retarget_edges_with_qsbr`, `unchain_target_with_qsbr`, `unchain_and_retire`, `try_unchain_and_retire`, `unchain_targets_returning_sources_with_qsbr`, `quarantined_count` | Tracks incoming edges so SMC invalidation unchains predecessors before QSBR retirement. If any direct unchain fails, `unchain_and_retire` revokes only the CPT handle and quarantines the slot unscrubbed (no UAF). `retarget_edges_with_qsbr` repoints `B@T1 -> B@T2` on tier promotion without flushing callers. |
| Zero-Overhead Hook Sites | `cit::chaining` (`not(wasm)`) | `HookSiteKind::{X86CallRel32Qword, Aarch64BlImm26}`, `PatchableHookSite`, `emit_patchable_hook_site` (`<= 15 B` x86_64, `4 B` aarch64), `enable_hook_site`, `disable_hook_site`, `active_xmc_site_count`, `xmc_traps_handled_count` | Inactive `nop5+nop3` (x86_64) or `NOP` (aarch64) toggled live to `call rel32+nop3` or `BL imm26` for GDB breakpoints, tracing, and dynamic probes without breaking TB chains or recompiling blocks. |
| Signal-Safe PC Map | `cit::pc_map` (all targets) | `HostPcMap`, `TrapSiteRecord`, `RecoverySite`, `BatchPcEntry`, `PcMapError`, `slab_va_stride`, `insert_single_site`, `insert_slot_with_recovery`, `insert_batch_with_recovery`, `remove_slots`, `remove_overlapping_slots`, `lookup`, `lookup_recovery`, `with_qsbr`, `attach_qsbr` | Wait-free, lock-free `Acquire` `AtomicPtr` snapshot lookup (`O(1)` shift by `slab_stride.trailing_zeros()` + `O(log S)` slot + `O(log K)` site). `TrapSiteRecord` carries `(native_end_off, guest_pc, pcode_sub_idx, insns_retired_in_passage, live_reg_flush_id)`. `RecoverySite` stores `1..=4` entries inline; `lookup_recovery` performs exact-PC matching for fast-mem `SIGSEGV`/`SIGBUS` redirects. |
| Epoch Reclamation | `cit::qsbr` (all targets) | `QsbrDomain`, `QsbrWorkerGuard`, `QsbrTimeout`, `register_worker`, `enter`, `quiescent`, `exit`, `retire`, `retire_value`, `retire_slot`, `try_reclaim`, `wait_for_grace_period`, `wait_for_grace_period_timeout` | Zero-`unsafe`, Miri-safe epoch reclamation using one 64-byte-aligned `AtomicU64` per worker (internal `OFFLINE_EPOCH = u64::MAX`, `PIN_UNKNOWN_EPOCH = 0`, epoch `>= 1`). Clamps idle watermark to `global_epoch` to prevent premature reclamation when a new worker enters concurrently. |
| Forward-Edge CFI | `cit::sandbox`, `cit::sandbox64` | `CodePointerTable`, `CodePointerHandle` (`20b idx \| 8b gen \| 4b kind`), `CodePointerTable64`, `CodePointerHandle64` (`32b idx \| 28b gen \| 4b kind`), `MAX_GEN_64` (`268,435,455`), `FunctionKind` (7 standard + `User0..=User7` + `Invalid = 15`), `CptError`, `find_rwx_mappings` | Out-of-heap typed indirect call tables with FIFO `VecDeque` slot recycling and permanent retirement at max generation (no wrap). `FunctionKind::user(0..=7)` isolates Tier-1, Tier-2, helper, and OSR entry classes. `find_rwx_mappings()` audits `/proc/self/maps` for `w`+`x` mappings in tests. |
| Dynamic Wasm JIT | `cit::wasm` (all targets) | `WasmJitModuleBuilder`, `BuiltWasmJitModule`, `WasmMemoryLimits::{Unshared, Shared}`, `WasmBuildError`, `WasmHostCompiler`, `WasmJitArena`, `WasmJitSlot`, `JS_HOST_BRIDGE_ESM`, `install_wasm_host_compiler`, `install_extern_c_wasm_compiler` (`wasm32`), `is_wasm_jit_available`, `mem_arg*`, `v128_const_bytes`, `emit_v128_swizzle_mask`, `V128_BSWAP{16,32,64,128}_LANES` | Emits Wasm 2.0 + SIMD128 binary modules (re-exports `wasm_encoder`) sharing host linear `memory` and `__indirect_function_table`. Fallible `try_*` builders prevent panics on malformed inputs. Usable on native hosts for deterministic unit testing of emitted `.wasm`. |
| Online Cost Arbitration | `cit::cost_duel` (all targets) | `CostDuel`, `CostDuels<N>`, `DuelArm::{First, Second}`, `DuelDecision`, `DUEL_UNMEASURED` (`-1`), `StickyLog2Band`, `StickyRatioBand` | `#[repr(C, align(64))]` two-arm online arbitrator (median-of-group-means: 8x500 us entry streak, 5x2 ms running, xorshift32 stride `[1, 256]`, `DUEL_SWITCH_MARGIN = 1.1`, `8.5 ms` transient-slowdown recheck). Sticky bands stop tier-oscillation thrashing. |
| Relocation Helpers | `cit::reloc` (all targets) | `patch_x86_64_pcrel32`, `patch_x86_64_rel32`, `patch_aarch64_branch26`, `patch_aarch64_branch19`, `patch_aarch64_adrp`, `patch_aarch64_add_lo12`, `patch_aarch64_movz_movk_64`, `patch_abs64`, `patch_riscv64_jal`, `patch_riscv64_auipc_addi`, `RelocError` | Pure safe Rust, bounds- and range-checked patchers used to resolve Cranelift `MachReloc`s and Tier-1 stencil holes directly inside `try_alloc_exec_with_class`. |
| Caches & Guards | `cit::cache`, `compile_stack`, `simd_tier`, `perf_map`, `frontend` | `CompileCache`, `DynamicL1Cache`, `DirectMappedCache`, `with_compile_stack` (`512 KiB` red zone / `16 MiB` segment), `SimdTier`, `TierToken`, `scoped_tier_cap`, `register_perf_map_symbol`, `JitFrontend`, `JitEngine` | 16-shard singleflight CLOCK compile cache with byte budget; epoch-synced 2-way `DynamicL1Cache` for `O(1)` SMC invalidation; `with_compile_stack` protects Cranelift on deep guest blocks; `perf_map` integrates Linux `perf` / Android `simpleperf`. |

### 2.2 XMC/CMODX Protocol, Stencils, and Tooling in `cit`

- **Multi-threaded `x86_64` `INT3` XMC protocol (`crates/cit/src/chaining/xmc_int3.rs`):** Implements Intel SDM Vol. 3A §8.1.3 for `HookSiteKind::X86CallRel32Qword` (8-byte-aligned `nop5+nop3 <-> call rel32+nop3`): (1) publish descriptor in seqlock-protected `ACTIVE_XMC_SITES` (`MAX_ACTIVE_XMC_SITES = 64`), (2) write `0xCC` (`INT3`) to byte 0, (3) `sync #1` (`membarrier`), (4) write trailing bytes `1..8`, (5) `sync #2`, (6) write new byte 0, (7) `sync #3`, (8) spin until `IN_HANDLER_COUNT == 0` and release slot. Late `#BP` traps arriving after slot release are rewound by checking `LIVE_XMC_RX_RANGES` (`MAX_LIVE_XMC_RX_RANGES = 256`).
  - **Seqlock release-race invariant:** In `ActiveXmcGuard::clear_now`, `slot.mode` is held at `SLOT_WRITING` across the closing even `seq` store (`Ordering::Release`) and only transitioned to `SLOT_EMPTY` (`Ordering::Release`) **afterward**, paired with a Boehm `fence(Ordering::Release)` after the odd `seq` increment. Publishing `SLOT_EMPTY` earlier would let a concurrent writer claim the slot while `seq` is odd and permanently deadlock `SIGTRAP` readers. On `sync #2` failure, the slot stays pinned (`leak_pinned`) and is reclaimed on retry so `0xCC` never becomes orphaned.
  - **AArch64 `CMODX`:** Single 4-byte naturally aligned `AtomicU32::store(Release)` (`B`/`BL` or `NOP <-> BL`) followed by `CTR_EL0`-aware `flush_icache_dual_va` (`IDC=0`/`DIC=0`) and `sync_core_if_multi_worker` — no `SIGTRAP` handler required.
- **Copy-and-patch stencil architecture (reference pattern in `cit-js`):** `crates/cit-js/stencils/{x86_64,aarch64}/{patchfree,patch}.{c,stencils}` stores offline-compiled machine-code fragments with `source_crc32`, per-stencil `ret_off`, `crc32`, raw hex bytes, and `holes=<id>:<off>:<width>`. `crates/cit-js/build_stencils/mod.rs` parses and CRC32-verifies every manifest inside a **hermetic, `std`-only `build.rs`** (zero C compiler needed at build time; any `.c` drift fails the build loudly). `crates/cit-js/ops/*.ops` further serves as a single-source-of-truth opcode spec generating the enum, reference evaluator, SMT-LIB2 encoding, effect lattice, and stencil hole table.
- **Scripts in `cit/scripts/` to emulate:**
  - `lint_hygiene.py` (184 LOC): enforces `<= 1,199` lines across code/docs/configs, bans `allow`/`expect`/`cfg_attr(allow)`/`rustfmt::skip`/`NOLINT`/`todo!`/`unimplemented!`, checks orphaned `///` doc comments, verifies relative Markdown links, bans personal/internal host paths, enforces `sys.dont_write_bytecode = True`, and bans shell control-flow (+ optional `shellcheck`).
  - `bench_honest.py` (676 LOC): compiles ephemeral harnesses inside a temporary directory (reusing workspace `target/`) with runtime-opaque inputs, bit-for-bit verified outputs across engines, and median-of-batches timings across native and V8 Wasm.
  - `test_wasm_e2e.py` (1,026 LOC): runs live Node.js (V8) Wasm-in-Wasm E2E tests by extracting `JS_HOST_BRIDGE_ESM`, verifying raw zero-glue and `wasm-bindgen` paths, `v128` SIMD128, CFI revocation/slot reuse, and Tier-0 fallback parity when the host compiler is cleared.

### 2.3 Platform Caveats

| Platform | Verified Caveats & Constraints | Mitigation in `gndli-jit` |
| --- | --- | --- |
| **Linux `x86_64`** | (1) Multi-threaded `X86CallRel32Qword` `INT3` XMC requires `target_os = "linux"`, `target_env = "gnu"`, `target_arch = "x86_64"` — returns `Unsupported` on `musl` and non-Linux OSes. (2) Installs a process-wide `SIGTRAP` handler (chaining prior disposition). (3) `MAX_LIVE_XMC_RX_RANGES = 256` slabs and `MAX_ACTIVE_XMC_SITES = 64`. (4) `membarrier(PRIVATE_EXPEDITED_SYNC_CORE)` requires Linux >= 4.14 and seccomp permission; `EPERM`/`EINVAL`/`ENOSYS` are cached and fail closed on multi-threaded processes. (5) `DualVa` doubles `RssShmem` unless RW staging PTEs are released. (6) No `.eh_frame` registration. | On `musl` MT builds, fall back to `ChainTargetTable` / re-lift for breakpoints. Serialize hook toggling to stay well below 64 concurrent sites, and pick `256 KiB`–`1 MiB` slab bodies so a `64–256 MiB` arena stays `<= 256` slabs. Enable `set_release_retired_rw_ptes(true)`. Wrap every Rust helper called from JIT in `std::panic::catch_unwind`. |
| **Linux `aarch64`** | (1) Direct `B`/`BL` reach is `±128 MiB`. (2) `slab_va_stride` widens a `64 KiB` slab to `128 KiB` on 4K/16K-page kernels and `256 KiB` on 64K-page kernels. (3) `emit_patchable_direct_jump` requires 4-byte-aligned `rx_addr`. (4) `membarrier(SYNC_CORE)` needs kernel support for MT; `flush_icache_dual_va` handles `CTR_EL0` `IDC`/`DIC`. (5) `Aarch64BlImm26` needs no `SIGTRAP` (works on `musl`). | Size `with_va_window(128 * 1024 * 1024)` (and flush via `code_cache_flush_chained` at 90%). Always query `VaWindowInfo::slab_stride` rather than hardcoding shifts. |
| **Linux `riscv64` / `s390x`** | `cit::chaining` returns `Unsupported` for inline direct-branch and hook-site patching (`BranchPatchKind` only supports `x86_64` and `aarch64`). | Route block exits through `ChainTargetTable` and use `cit::reloc::patch_riscv64_{jal,auipc_addi}` for static call/address patching. |
| **`wasm32`** | (1) `slab`, `chaining`, `ffi`, `MemfdExecAllocator` are disabled under `target_family = "wasm"`. (2) Host binary must link with `-C link-arg=--export-table -C link-arg=--growable-table`. (3) Browser/JS requires `createCitWasmBridge()` (`JS_HOST_BRIDGE_ESM`), `install_extern_c_wasm_compiler()`, and CSP `'wasm-unsafe-eval'`; `wasm32-wasip1` has no default host compiler. (4) Helper imports must be declared **before** any defined function; reserved names (`memory`, `__indirect_function_table`, `__proto__`, `constructor`, `prototype`) are rejected. (5) `WasmJitArena` uses 32-bit `CodePointerTable` (`65,536` default cap, `FAST_WASM_CPT_LEN = 1,025`, 8-bit gen). (6) No `SIGSEGV` handler; linear memory capped at `WASM_MAX_32BIT_PAGES = 65_536` (`4 GiB`). | Gate `cranelift-*` and native `cit` paths behind `not(target_family = "wasm")`. Emit explicit SoftMMU TLB checks in Wasm JIT output. Check `is_wasm_jit_available()` and fall back cleanly to Tier-0 interpreter under strict CSP or standalone WASI. |
| **Other OSes (macOS / Windows / BSD)** | Apple Silicon `MAP_JIT` forbids `MAP_FIXED` (no contiguous VA window, no flanking guard pages); Windows also lacks a contiguous VA window, so `create_pc_map()` returns `None` on both. Intel macOS, BSDs, and illumos use `SingleVaStrictMprotect` (rejects live direct branch/hook patching). `ExecutableSlabSlot`'s internal CPT is 32-bit (`20`-bit index, `8`-bit gen). | Require `ChainTargetTable` when `create_pc_map()` is `None` or direct patching returns `Unsupported`; pair `ExecutableSlabSlot` with an external `CodePointerTable64` for high-churn block dispatch handles. |

---

## 3. Audit of `icicle-emu`

- **Repository note:** `icicle-emu/icicle` (commit `4f553f2`) is only the paper-artifact wrapper repo (no root license file, uninitialized submodules). The maintained engine lives at `https://github.com/icicle-emu/icicle-emu` — inspected at commit `ee87d6c09ea525b8fb3a18d1524dc0604bbe243a`.
- **License:** `MIT OR Apache-2.0` (`LICENCE-MIT` and `LICENCE-APACHE` — note British spelling — confirmed by `README.md`, copyright CSCRC 2023). Note that individual member `Cargo.toml` manifests omit the `license =` key; if we depend on any `icicle-emu` crate, pin by commit and record license provenance explicitly. `icicle-cpu` uses `edition = "2024"`, `rust-version = "1.96.0"`.

### 3.1 Architecture & Mechanics

- **SLEIGH/P-Code to Cranelift JIT (`icicle-jit 0.3.0`, `cranelift-* 0.136.2`):**
  - Compiles multi-block `CompilationTarget` groups into `unsafe extern "C" fn(*mut Cpu, u64) -> u64` using `cranelift_jit::JITModule` (plus `wasmtime-jit-debug 34.0.2` for `perf_jitdump`).
  - Declares **five disjoint Cranelift `AliasRegionData` regions** (`TLB_REGION`, `VM_STATE`, `GUEST_MEM`, `GUEST_REGS`, `TRACER_MEM`) — a high-value optimization Gondeli will adopt so Cranelift can hoist TLB metadata and eliminate redundant guest-register reloads across guest stores.
  - Dispatches blocks via a direct-mapped `active: Box<[(u64, JitFunction); 0x10000]>` table (65,536 slots) backed by `HashMap<BlockKey, JitFunction>`. There is **no** direct TB chaining, **no** signal-safe `HostPcMap`, **no** QSBR, and **no** W^X dual-VA slab reuse; instead, `unsafe fn reset(&mut self)` swaps the entire `JITModule` and calls `free_memory()` when `dead > entry_points.len() / 2 || dead > 0x1000`.
  - `icicle-cpu/src/lifter/rewriter.rs` normalizes non-native varnode widths (anything outside `{1, 2, 4, 8, 16}` bytes), folds `ZeroExtend` + `IntToFloat` into `UintToFloat`, and lowers `f16`/`f80` via `FloatToFloat` (notably truncating 80-bit x87 floats through `f64` with a `@fixme` noting precision loss).
- **P-Code temporaries & dead-flag elimination:**
  - `unique` temporaries carry `VarId <= 0`. In addition, `icicle-vm/src/builder.rs::get_temporary_varnodes` explicitly marks SLEIGH scratch registers as non-persistent (`ARM`: `tmpCY`, `tmpOV`, `tmpNG`, `tmpZR`, `shift_carry`, `mult_addr`, `mult_dat8`, `mult_dat16`; `AArch64`: `tmpCY`, `tmpOV`, `tmpNG`, `tmpZR`, `shift_carry`, `tmp_ldXn`, `TMPS1`, `TMPD1`; `x86`: `xmmTmp1`, `xmmTmp2`).
  - `icicle-cpu/src/lifter/optimize.rs` runs bit-level `const_prop` (purging temporaries at `InstructionMarker`, folding constant `PcodeBranch`es, promoting zero-extended partial-register writes) and `dead_store_elimination` using a byte-granular `LiveBytes(u64)` bitmask. However, `Optimizer::new()` sets `single_instruction_only: true` and `Optimizer::barrier()` is an unimplemented `@todo`, so it does **not** perform cross-block lazy flag (`cc_op`) elimination. Inside `icicle-jit`, `TranslatorCtx::active_vars` maps `VarId -> VarState` (`[Option<WriteState>; 5]` for widths 1..16) to cache dirty register/flag writes in Cranelift SSA values until a block exit, helper call, or flush (`ICICLE_ALWAYS_FLUSH_VARS` disables caching for debugging).
- **Self-modifying code (SMC):**
  - `icicle-mem/src/perm.rs` reserves bit 7 (`IN_CODE_CACHE = 0b1000_0000`). Lifting clears `perm::WRITE` and sets `IN_CODE_CACHE` on fetched instruction bytes (`mmu.rs`), forcing JIT stores onto the slow path. The slow path raises `Err(MemError::SelfModifyingCode)` only when `page.data[i] != value`, avoiding spurious invalidations on idempotent writes. `Vm` calls `jit.invalidate(block_id)` and relies on whole-module `reset()` past `should_purge()`.
- **SoftMMU, permissions, shadow memory, and snapshots (`icicle-mem`):**
  - `TranslationCache` (`tlb.rs`) splits `read` and `write` into two direct-mapped tables of `1,024` entries each (`OFFSET_BITS = 12`, `4 KiB` pages), keeping read entries hot after a snapshot flushes only `write`.
  - `PageData` (`#[repr(C)]`) packs `data: [u8; 4096]` immediately followed by `perm: [u8; 4096]`. JIT checks permissions inline at `host_addr + 4096` with `band_not(splat(mask), perm) == 0` (no extra comparison). Bits: `INIT`, `READ`, `WRITE`, `EXEC`, `MAP`, `READ_WATCH`, `WRITE_WATCH`, `IN_CODE_CACHE`. Setting `track_uninitialized` enables MSan-lite detection via `INIT`.
  - Snapshots store `Page { data: UnsafeCell<Rc<PageData>>, copy_on_write, modified, executed }` in `PhysicalMemory` (plus fixed `ReadOnlyZeroPage`/`ZeroPage` at indices `0`/`1`, default cap `MAX_PAGES = 50_000` ~ `400 MiB` including `perm`). `snapshot()` clones `Vec<Page>` via `Rc::clone` and `data_mut()` calls `Rc::make_mut`. **Two gaps for Gondeli:** `Rc` is `!Send`/`!Sync` (blocks MTTCG), and cloning a flat `Vec<Page>` scales linearly with total mapped RAM rather than dirty pages.
  - `icicle-fuzzing` injects P-Code-level instrumentation via `CodeInjector` (`coverage`, `cmplog`, `compcov`, `timer`) into arbitrary `StoreRef` memory spaces, alongside a JIT-supported shadow stack.
- **`CALLOTHER` userops (two tiers):**
  1. Lift-time `PcodeOpInjector` (`icicle-cpu/src/lifter/pcodeops.rs`): rewrites `syscall`/`ecall`/`swi`/`CallSupervisor` -> `Op::Exception(Syscall)`, barriers -> no-op (`@fixme` not yet block boundaries), hints -> no-op, invalid/halt/bkpt -> exceptions, ARM `WaitForInterrupt`/`WaitForEvent` -> `ExceptionCode::Sleep`, ARM `ExclusiveAccess`/`hasExclusiveAccess`/`ClearExclusiveLocal` -> synthetic `exclusive_addr` register, and **AArch64 `ExclusiveMonitorPass` -> constant `1` / `ExclusiveMonitorsStatus` -> constant `0`** (unsound under contention or intervening stores/exceptions!).
  2. Runtime `PcodeOpHelper` (`icicle-cpu/src/exec/helpers/`): Rust callbacks for x86 (`rdtsc` returning `0`, `cpuid*`, `in`/`out`, `LOCK`/`UNLOCK`, x87 `fsin`/`fcos`/`fptan`/`f2xm1`/`fscale`, SSE), AArch64 (9 NEON compare/reduction helpers), and ARM (IRQ enable/disable, `coprocessor_movefromRt*`, NEONv7). **Zero RISC-V `CALLOTHER` helpers are registered.**
- **`.slaspec` quirks handled in Rust (no `.slaspec`/`.patch` files committed):**
  1. Ghidra 12.1 removed ARM's `ISAModeSwitch` register in favor of a `.pspec` alias (`TB -> ISAModeSwitch`); `builder.rs` falls back to `TB`.
  2. `read_pc_patcher` rewrites direct `PC` reads/writes for ARM (`pop {..., pc}`), x86, and MSP430 (`RETI`/`RETA`/`CALLA` with `use_next_pc = true`).
  3. `ignore_zero_reg_write_patcher` drops writes to `zero` on RISC-V32/64 and MIPS32/64.
  4. `dczid_el0 = 0x10` at AArch64 boot disables `DC ZVA`.
  5. `is_cpuid_patched` checks for legacy 16-byte `CPUID` return vs older unpatched memory-writing Ghidra SLEIGH.
  6. Synthetic 8-byte `NEXT_PC` register + hardcoded `ARM_MODE_CTX`/`THUMB_MODE_CTX`.
- **`sleigh/` sub-workspace:** `pcode 0.2.0` (0 deps), `sleigh-parse 0.3.0` (0 deps), `sleigh-runtime 0.1.0` (`pcode`, `sleigh-parse`, `ahash`), `sleigh-compile 0.3.0` (+ optional `ldefs`: `serde-xml-rs`, `serde`, `serde_derive`). `sleigh-compile` supports in-memory `from_data(root, HashMap<String, String>)` (suitable for `wasm32`), though it currently sets `capture_debug_info: true` unconditionally (`@todo`). **Empirical caveats on Ghidra `c5dfd33` (see [sleigh_and_lift_design.md](./sleigh_and_lift_design.md)):** upstream `sleigh-compile 0.3.0` fails `riscv.lp64d.slaspec` (`multiple ram spaces not supported` due to `csreg`), rejects `rom_space`, caps `MAX_REG_SIZE = 16` (blocking `YMM`/`ZMM`), uses `u64` context, and lacks `serde` on `SleighData`. Consequently, `gndli-sleigh` selects `wazabin-sleigh 0.1.15` (`MIT`) as Wave 1 primary behind a private `SleighBackend` facade and keeps `icicle-emu` `sleigh-*` (with a 3-patch vendor) as fallback.

---

## 4. Ecosystem Landscape Audit (Conceptual / Black-Box for Copyleft)

| Project | License | Firewall Status | Core Strength | Key Limitation for Gondeli | Adopted Concept (Clean-Room) |
| --- | --- | --- | --- | --- | --- |
| **QEMU TCG** | GPL-2.0 (overall; TCG BSD, some utils LGPL-2.1) | Black-box / external T2 oracle only (`qemu-user` 11.1.4) | Mature multi-arch SoftMMU, direct TB chaining, lazy `cc_op` flags, MTTCG + exclusive monitors, `-icount` determinism, RCU TCG plugin API | C codebase, copyleft, separate hand-written decoders decoupled from static analysis | Split R/W TLB addend fast path, lazy flag elimination, `-icount` disables MTTCG, external T2 differential oracle |
| **Wasmtime (Cranelift + Winch)** | Apache-2.0 WITH LLVM-exception (`wasmtime 52.0`, `cranelift-codegen 0.138`) | Permissive; `cranelift-{codegen,frontend,native}` direct dep | Winch single-pass baseline vs Cranelift (CLIF SSA -> e-graphs -> ISLE -> `regalloc2`), alias regions, fuel & epoch interruption | `cranelift-jit` lacks `cit`'s dual-VA slabs, live XMC/CMODX patching, `HostPcMap`, QSBR, and `wasm32` JIT | Two-tier baseline+optimizing split, Cranelift codegen only (emit into `cit`), alias regions, fuel budgeting |
| **Renode** | MIT | Permissive; reference only (C#/Mono) | Centralized virtual time, `TimeDomain`s, discrete `quant`s, deterministic multi-core/multi-node sync | C# runtime; not embeddable as pure-Rust/Wasm crate | Deterministic `VirtualTimeDomain`, fixed quanta, total-order `(SimTime, chip_id, seq)` scheduling |
| **PANDA** | GPL-2.0 (QEMU-derived) | Black-box / paper-level only | Whole-system record/replay (RRv2), `savevm` checkpoints, dynamic taint & plugin callbacks | Copyleft, heavy `savevm` snapshots, tied to QEMU internals | Event-log + sparse checkpoint TTD model for full-system replay |
| **`rr`** | MIT | Permissive; reference only (C++, Linux) | Fast `reverse-continue`/`reverse-step` via syscall/schedule log + instruction-tick counter + checkpoints | Linux user-space only; relies on host HW PMCs | `(icount)` cursor + checkpoint-and-replay reverse stepping & watchpoints |
| **Unicorn** | GPL-2.0 (QEMU-derived; LGPL headers) | Black-box / reference only | Simple embeddable CPU API, `UC_HOOK_*`, context save/restore | Copyleft; `UC_HOOK_CODE`/`BLOCK` breaks TB chains and incurs heavy callback overhead; no full system | Zero-overhead patchable hooks (`cit`) + P-Code injection instead of per-insn callbacks |
| **Qiling** | GPL-2.0 (Unicorn-based) | Black-box / reference only | OS-level syscall/FS emulation and quick scriptable hooks | Copyleft; Python overhead; weak determinism | Clean separation of OS/ABI shim (in `gndli-system`) from CPU core |
| **LibAFL** | `MIT OR Apache-2.0` (`0.16.1`, commit `64eb0ca`, MSRV `1.93.1`) | Permissive; optional dep (`libafl`, `libafl_bolts` only) | Modular `Executor` / `HasObservers` / `MapObserver` / `CmpLogObserver` / `Feedback` / `EmulatorDriver` | `libafl_qemu`/`libafl_unicorn` pull in GPL-2.0 targets (must NOT be enabled) | Direct Rust `Executor` + `MapObserver` + `CmpLogObserver` bridge driving `gndli-emu`/`gndli-jit` |

---

## 5. Integration Blueprint

### 5.1 `gndli-emu` (Layer 3) — Oracle Interpreter, SoftMMU, Snapshots, TTD, Sanitizers

- **Tier-0 P-Code Oracle Interpreter:** Executes `gndli-sleigh::PcodeInst` directly and serves as the single semantic reference for differential testing against Tier-1, Tier-2, and Wasm JIT.
  - **Address spaces & temporaries:** Indexed by `AddressSpaceId` (`Ram`, `Register`, `Unique`, `Constant`, `Overlay`, `Other`). The `Unique` scratch arena resets on every guest `DecodedInst` boundary (enforcing the `CONTRACT_W1.md` §3.2 invariant).
  - **SystemOverlaySpec dispatch:** Every `PcodeOp::CallOther` looks up `UserOpId` in the active `SystemOverlaySpec`. `Unmodeled` (the default for unregistered ops) returns `Err(EmuExit::UnmodeledOp { user_op, addr })` — never silently skipped.
  - **Floating point:** Strict IEEE-754 software execution (`f16`, `f32`, `f64`, `f80`, plus `bf16` via overlay) honoring per-vCPU rounding mode, flush-to-zero (FTZ), denormals-are-zero (DAZ), default-NaN (DN), and sticky exception flags in `Architectural` mode (with optional fast native-host FP flag tagged `Behavioral`).
  - **Instruction-atomic faults:** Buffers `REP`/string-op and multi-load/store state updates (or records undo entries) before faulting so guest `PC`/`RCX`/`RSI`/`RDI` match hardware on page faults.
  - **`wasm32` readiness:** Keep `gndli-emu` free of OS syscalls, signals, and `Rc` (use `Arc` + pure-Rust containers) so Wave 3 can enable `gndli-emu` on `wasm32-unknown-unknown` for `gndli-web`.
- **SoftMMU & `< 1 ms` CoW Snapshots:**
  - **Split TLB:** Direct-mapped `read` and `write` TLBs (`2,048` entries each, configurable `1,024..=4,096`), storing `(tag: u64, addend: usize)` where `host_addr = guest_vaddr.wrapping_add(addend)` so a hit needs one add (no offset masking). Separate `exec` check clears `write` TLB entries on snapshot and sets `IN_CODE_CACHE` on lifted code bytes.
  - **Paired `PageData` (`#[repr(C, align(64))]`):** `data: [u8; 4096]` + `perm: [u8; 4096]` (8 KiB total). Byte permission bits: `INIT (0)`, `READ (1)`, `WRITE (2)`, `EXEC (3)`, `MAP (4)`, `READ_WATCH (5)`, `WRITE_WATCH (6)`, `IN_CODE_CACHE (7)`.
  - **2-level radix page table (replacing Icicle's flat `Vec<Page>`):** Level-1 directory of `Arc<[Option<Arc<PageData>>; 1024]>` (4 MiB per L1 chunk). Taking a snapshot clones only the L1 root (`O(RAM / 4 MiB)` — `256` pointer bumps for `1 GiB` of mapped RAM, `< 5 us`!) and flushes the `write` TLB. A dirty-page log records `(pfn, prev_arc)` for fast fuzzing restores in `O(dirty_pages)` (`< 50 us` for typical `< 64` dirty pages, well under the `< 1 ms` target even for multi-GiB firmware).
  - **Optional fast-mem (native 64-bit):** For flat unsegmented single-space guests, maps a `4 GiB` + `4 GiB` guarded host VA reservation; misses/MMIO/perm faults trigger `SIGSEGV`/`SIGBUS`, resolved wait-free via `cit::HostPcMap::lookup_recovery` into the instruction's cold SoftMMU stub.
- **Deterministic Time-Travel Debugging (TTD):**
  - `TtdCursor { quantum: u64, vcpu_id: u16, icount: u64 }`.
  - **Recorder:** Takes periodic CoW checkpoints (every `K` instructions, default `1_000_000`, plus on explicit user bookmark) and appends BLAKE3-checksummed `NondetEvent` records (MMIO read values, injected IRQs, DMA writes, host syscall results, `RDTSC`/entropy reads) tagged with `TtdCursor`.
  - **Replayer:** `seek(target)` restores the nearest checkpoint `<= target`, clears the `write` TLB, replays logged `NondetEvent`s at their exact `TtdCursor`, and stops at `target.icount`. `reverse_step`, `reverse_continue`, and `reverse_watchpoint` execute in bounded windows (binary-searching checkpoint intervals for the last matching hit).
- **Sanitizers (P-Code + SoftMMU, zero target recompilation):**
  - **ASan-lite:** Allocator interceptors clear `MAP`/`READ`/`WRITE` on redzones and freed chunks (bounded quarantine).
  - **MSan-lite:** Tracks `INIT` bit per byte (set on store, checked on load when enabled).
  - **Shadow call stack:** Pushes/pops return addresses on `PcodeOp::Call`/`CallInd`/`Return` with mismatch trap.
  - **Dynamic taint (optional):** Parallel `AddressSpaceKind::Other` shadow storage injected via P-Code `CodeInjector` (matching Icicle's `StoreRef` design).

### 5.2 `gndli-jit` (Layer 3) — Multi-Tier JIT on `cit`

```text
  gndli-lift::BasicBlock (L0 P-Code)
        │
        ├─► Tier 0: gndli-emu oracle interpreter (cold, unmodeled/rare, CSP-restricted wasm32)
        │
        ├─► Tier 1: Copy-and-patch stencil baseline (x86_64 / aarch64, microsecond compile)
        │           └─► published to JitPageArena (SlabPoolClass::Cold)
        │
        ├─► Tier 2: Cranelift (cranelift-codegen 0.138, native) — superblocks + 5 AliasRegions
        │           └─► bytes -> JitPageArena (SlabPoolClass::Hot) + cit::reloc
        │           └─► CostDuel arbitrates T1 vs T2 (disabled in strict-deterministic timing mode)
        │
        └─► Wasm JIT (wasm32): cit::wasm::WasmJitModuleBuilder (Wasm 2.0 + SIMD128)
                    └─► WasmJitArena + JS_HOST_BRIDGE_ESM (or Wasmtime WasmHostCompiler)
```

- **Hard rule — no `cranelift-jit`:** `gndli-jit` depends on `cranelift-codegen`, `cranelift-frontend`, and `cranelift-native` (`0.138`, matching `cit`), gated under `#[cfg(not(target_family = "wasm"))]` and optional feature `cranelift` (default on host). Cranelift emits `MachBufferFinalized` bytes + relocations, which `gndli-jit` copies into `JitPageArena::try_alloc_exec_with_class` and patches with `cit::reloc`.
- **Arena & Window Configuration:**
  - `aarch64`: `with_va_window_slab_size_and_mode(128 MiB, 256 KiB, mode)` (fits `±128 MiB` `B`/`BL`; `256 KiB` body keeps `<= 256` active slabs on `64 MiB` used, or `512 KiB` body for `<= 256` slabs across the full `128 MiB` window).
  - `x86_64`: `with_va_window_slab_size_and_mode(256 MiB, 1 MiB, mode)` (`256` slabs max -> fits `MAX_LIVE_XMC_RX_RANGES = 256` with headroom for `HostPcMap` sparsity; configurable up to `2 GiB`).
  - Default `mode = WxPatchMode::PersistentRw` (zero RWX, zero `mprotect` storm) + `--strict-wx` flag selecting `WxPatchMode::StrictSeal`. Always call `set_release_retired_rw_ptes(true)`.
  - External `CodePointerTable64` tracks high-churn block dispatch handles (`28`-bit generation, `MAX_GEN_64 = 268,435,455`), mapping `FunctionKind::User0 = Tier1Block`, `User1 = Tier2Superblock`, `User2 = WasmBlock`, `User3 = ColdMemStub`, `RuntimeHelper = SoftMmu/Overlay`.
- **Tier-1 Copy-and-Patch Baseline:**
  - Hermetic `.stencils` manifests under `crates/gndli-jit/stencils/{x86_64,aarch64}/` verified in `build.rs` via CRC32 (exact pattern from `cit-js/build_stencils`), with offline regeneration script using `clang` (never invoked during `cargo build`).
  - Covers hot integer ALU, shifts, moves, branches, and inline TLB loads/stores; rare P-Code ops (`CALLOTHER`, `f80`, unaligned cross-page) emit a stub call into Tier-0 helper.
  - Because `clang` may not be present on every host, commit verified manifests alongside the `.c` sources; architectures without manifests (`riscv64`) promote directly from Tier-0 to Tier-2.
- **Tier-2 Cranelift Optimizing JIT:**
  - Runs under `cit::with_compile_stack` inside `cit::CompileCache` (16-shard singleflight CLOCK with byte budget). Per-vCPU fast lookup uses `cit::DynamicL1Cache` keyed by `(guest_pc, context_hash, privilege_id)` and synced to a global atomic invalidation epoch.
  - **Pre-Cranelift P-Code pass (shared with `gndli-emu`):** (a) non-native width & `UintToFloat` normalization, (b) arch-specific scratch-register temporary marking (from `SystemOverlaySpec`), (c) cross-instruction byte-level dead-flag & dead-store elimination across the superblock (respecting `InstructionMarker` fault points via `TrapSiteRecord::live_reg_flush_id` so flags are rematerialized on bailout/exception!).
  - **5 `AliasRegionData` tags** (`Tlb`, `VmState`, `GuestMem`, `GuestRegs`, `ShadowMem`) matching Icicle's proven optimization.
  - **Tier promotion (`T1 -> T2`):** Uses `ReverseChainList::retarget_edges_with_qsbr(&old_key, new_key, new_rx_addr, Some(&qsbr))` so every predecessor jumps straight into the new `Hot` slot, then retires the `Cold` Tier-1 slot via `qsbr.retire_slot`.
- **`CostDuel` Integration & Determinism:**
  - `CostDuels<16>` indexed by `StickyLog2Band` (block P-Code op count) arbitrates `DuelArm::First` (Tier-1) vs `DuelArm::Second` (Tier-2), and a second duel arbitrates Tier-0 vs Tier-1 for tiny blocks.
  - **Determinism invariant:** Because Tier-0, Tier-1, and Tier-2 are bit-for-bit semantically identical (verified by T2 differential tests) and count identical `icount` and `SimTime`, `CostDuel` only affects host wall-clock latency. Even so, strict deterministic/TTD mode disables `CostDuel` clock reads and uses a fixed `icount`-based promotion threshold (e.g. `64` -> Tier-1, `1,024` -> Tier-2) so instruction-cache/trace artifacts are 100% reproducible.
- **SMC Invalidation, Retirement, and Flush Ordering:**
  1. Guest store hits `IN_CODE_CACHE` page with `new_byte != old_byte` -> SoftMMU returns affected `AddrRange`.
  2. Bump `CompileCache` / `DynamicL1Cache` epoch (instant `O(1)` TLS invalidation).
  3. Call `chains.unchain_targets_returning_sources_with_qsbr(&affected_keys, Some(&qsbr))` (if `Err`, quarantine affected slots via `revoke_handle_only` — never scrub).
  4. Remove retired `HostPcMap` entries strictly **after** `qsbr` grace period (`HostPcMap::attach_qsbr` handles snapshot retirement automatically).
  5. Call `qsbr.retire_slot(slot)` (revokes CPT immediately; trap-scrubs and recycles after all online `QsbrWorkerGuard`s hit `quiescent()` or `exit()`).
  6. When `arena.needs_flush(DEFAULT_FLUSH_HIGH_WATER_BPS)` (90%), invoke `arena.code_cache_flush_chained(&chains, all_slots, &qsbr, pc_map.as_deref())`.
- **Single-Executor vs MTTCG:** Single-vCPU deterministic runs call `unsafe { arena.certify_single_executor_owner() }` (with `bind_single_executor_thread()` on `&mut` thread handoff) to elide `membarrier(SYNC_CORE)`. Multi-vCPU MTTCG runs register one `QsbrWorkerGuard` per vCPU thread, calling `enter()` before jumping into JIT, `quiescent()` at passage-entry `icount` checks, and `exit()` before blocking on MMIO, `WFI`, or host helpers.
- **Dynamic Wasm JIT (`cit::wasm`):**
  - Lowers hot P-Code blocks into `.wasm` 2.0 + SIMD128 modules via `WasmJitModuleBuilder::try_*`.
  - Declares all `WasmHelperBinding`s first (SoftMMU slow-path load/store, `CALLOTHER` dispatch, exit/bailout trampoline), then appends defined block functions.
  - Uses explicit inline SoftMMU TLB checks (no `SIGSEGV` recovery on `wasm32`) and `V128_BSWAP*` / `emit_v128_swizzle_mask` for big-endian guest SIMD lanes.
  - Compiles via `JS_HOST_BRIDGE_ESM` (`createCitWasmBridge()`) in browsers/Node/Deno/Bun or a custom `WasmHostCompiler` for Wasmtime; if `!is_wasm_jit_available()`, executes on `gndli-emu` Tier-0.

### 5.3 `gndli-system` (Layer 3) — Multi-Chip Fabric, MMU/IOMMU, Trust, Plugins, GDB, LibAFL

- **Deterministic Multi-Chip Virtual Time (Renode-inspired):**
  - `VirtualTimeDomain` tracks `SimTime(u128)` in picoseconds and advances in discrete `Quantum` increments (default `10_000 ns` = `10 us`, or explicit instruction budget per chip clock frequency).
  - Global `EventQueue` (min-heap keyed strictly by `(SimTime, chip_id: u16, device_id: u16, seq: u64)`) guarantees a deterministic total order across heterogeneous cores (e.g., AArch64 AP + Cortex-M controller + RISC-V coprocessor) with zero `HashMap` iteration or host-clock leakage.
  - `DeterminismMode`: `StrictQuantum` (default; deterministic round-robin across chips at quantum boundaries, required for TTD) vs `BestEffortMttcg` (opt-in multi-threaded throughput).
- **Bus Fabric, MMU/IOMMU/SMMUv3, and Trust Domains:**
  - Each chip owns its own physical `AddressSpaceId` routed through a sorted `BusRouter` (RAM, ROM, MMIO devices, cross-chip bridges, mailboxes, shared SRAM, IPC FIFOs).
  - Every memory/DMA transaction carries `BusTxn { addr, size, kind, initiator: InitiatorId, security: SecurityState, priv_level: u8, stream_id: Option<u32> }`.
  - `SecurityState` (`NonSecure`, `Secure`, `Root`, `Realm`, or `TrustDomainId(u16)`) enforces TrustZone NS gating, Cortex-M SAU/IDAU attribution, RISC-V PMP, x86 SMM SMRAM isolation, and SoC bus firewalls.
  - `AddressTranslator` trait covers CPU page tables (`Aarch64Vmsa` S1+S2, `ArmVmsa`, `ArmMpu`, `X86Paging`, `RiscvSv39`/`Sv48`/`Sv57`) and DMA `SmmuV3` (StreamID -> STE -> CD -> page walk + IOTLB + fault event queue + `TLBI_*` shootdowns).
- **Honest Execution-Fidelity Tags:**
  - Every peripheral register, MMIO region, `AddressTranslator`, and `SystemOverlaySpec` entry declares `gndli_sleigh::ExecutionFidelity::{Architectural, Behavioral, Stubbed, Unmodeled}`.
  - `RunReport` aggregates deduplicated hit counts per `(component, fidelity)`. `Stubbed` accesses are explicitly logged (never hidden); `Unmodeled` traps with `SysExit::UnmodeledAccess` unless the user explicitly attaches a stub override (which downgrades the run's reported fidelity tag).
- **Pure-Rust `cdylib` Plugin ABI (`GndliPluginV1`):**
  - Primary extension mechanism is the safe Rust `Peripheral` trait (statically linked).
  - For out-of-tree dynamic plugins (`.so`/`.dylib`/`.dll`), expose a strict `#[repr(C)]` `GndliPluginV1` vtable (zero Rust ABI across DSO boundaries): `magic`, `abi_version: u32`, `name: *const u8` + `name_len`, `create`, `destroy`, `mmio_read`, `mmio_write`, `tick`, `irq_ack`, `snapshot_len`, `snapshot_write`, `snapshot_restore`, all returning `i32` status codes and wrapped in `catch_unwind` on the Rust plugin side. Plugins that omit `snapshot_*` mark the machine `TtdUnsupported` loudly.
- **GDB RSP Server:**
  - Pure-Rust RSP state machine (or `gdbstub` crate, `MIT OR Apache-2.0`, `0.7.10` — `no_std`-friendly and zero copyleft).
  - Synthesizes GDB `target.xml` register descriptions directly from `gndli-sleigh` metadata.
  - Supports `multiprocess+` (one inferior per chip, threads per vCPU), `vCont`, `Z0`–`Z4` breakpoints/watchpoints (wired to `cit` patchable hook sites and SoftMMU `READ_WATCH`/`WRITE_WATCH`), and `bc`/`bs` reverse execution backed directly by `gndli-emu` TTD.
- **`LibAFL` Bridge:**
  - Placed behind an optional `libafl-bridge` Cargo feature (or companion crate `gndli-fuzz`) depending **solely** on `libafl` and `libafl_bolts` (`0.16.1`, `MIT OR Apache-2.0`; never `libafl_qemu` or `libafl_unicorn`).
  - Implements `Executor` + `HasObservers`: injects mutated `HasTargetBytes` into the guest buffer/MMIO source, resets the `MapObserver` edge-coverage bitmap (updated directly by P-Code-injected / JIT-inlined edge instrumentation) and optional `CmpLogObserver`, executes until stop/crash/timeout, restores the `< 1 ms` CoW snapshot, and maps exit status to `ExitKind::{Ok, Crash, Timeout, Oom}`.

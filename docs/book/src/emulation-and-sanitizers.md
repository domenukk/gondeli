# Emulation and Sanitizers

Gondeli executes the same canonical SLEIGH P-Code produced by its static lifter (`gndli-lift`). Missing instructions or privileged behaviors are declared through versioned `SystemOverlaySpec` entries or sandboxed Lua `CALLOTHER` handlers rather than forked `.slaspec` files.

## Tier-0 Interpreter and W^X Multi-Tier JIT

`gndli-emu` and `gndli-jit` organize execution across four tiers (`ExecTier`):

| Tier | Crate / Backend | Notes |
| --- | --- | --- |
| `Tier0` | `gndli-emu` P-Code interpreter | Deterministic oracle, `#![forbid(unsafe_code)]`, `wasm32`-clean. |
| `Tier1` | `gndli-jit` baseline native emitter (`cit`) | Fast compile into `SlabPoolClass::Cold`. |
| `Tier2` | `gndli-jit` + `cranelift-codegen` `0.138` | Optimizing native compiler writing into `SlabPoolClass::Hot`. |
| `Wasm` | `gndli-jit` + `cit::wasm` | Dynamic WebAssembly 2.0 + SIMD128 JIT for `wasm32-unknown-unknown`. |

Every executable page is managed strictly by `domenukk/cit` (`cranelift-jit` is never used). Host mappings are never simultaneously writable and executable (`RWX`), verified at runtime by `cit::find_rwx_mappings()`. `TierPolicy` supports both deterministic hit-count thresholds (zero host-clock reads) and adaptive `cit::CostDuels<16>` arbitration between Tier-1 and Tier-2.

```bash
# Run under Tier-0 interpreter with syscall summary
gndli emu ./prog.elf --strace

# Promote hot blocks to the W^X JIT and print tier counters
gndli emu ./prog.elf --jit --jit-stats
```

## Cross-OS User-Mode Linux Execution

`gndli-emu`'s `LinuxUserEnv` provides a clean-room `qemu-user`-style Linux ABI shim covering `x86_64`, `aarch64`, `arm`, `riscv64`, `i386`, MIPS (O32/N64), `ppc64`, and `loongarch64`. It is hermetic by default (compatible with `wasm32-unknown-unknown`) and supports dynamically linked `PT_INTERP` (`ld.so`) ELFs with a confined host `--sysroot` via `gndli run` (or the `gndli-run` multi-call applet):

```bash
# Run a statically linked ELF via gndli emu with argv and environment variables
gndli emu ./static.elf --env MODE=check -- arg1 arg2

# Run a dynamically linked cross-arch ELF against a confined read-only sysroot
gndli run ./aarch64_dyn.elf --host-fs --sysroot /path/to/aarch64-sysroot --jit -- --flag value
```

`gndli run` accepts `--sysroot DIR` (read-only) or `--rw-sysroot DIR` (read-write), both requiring explicit `--host-fs` opt-in (denied under `--secure`), along with repeatable `--env KEY=VAL`, `--jit`, `--sanitize`, and `--max-insns` (default `100000000`). It streams stdio live and propagates the guest exit code.

## Binary-Only Sanitizers and Shadow Taint

Enable one or more dynamic sanitizers on `gndli emu` (or `gndli run`) with `--sanitize MODE[,MODE...]`. Allocator hooks detect heap routines automatically, even on stripped binaries (`--deep-alloc-detect`), or accept explicit overrides.

| Mode | Detection |
| --- | --- |
| `asan` | Heap redzones (default 16 bytes), quarantine (default 256 chunks), UAF/OOB faults |
| `msan` | Uninitialized-byte reads via `SoftMmu` shadow tracking |
| `tsan` | Multi-thread data-race tracking |
| `ubsan` | Undefined behavior checks (`--ubsan-align`, `--ubsan-trap`) |
| `scs` | Shadow call stack return-address verification (default depth 4,096) |
| `mte` | Memory tagging checks |
| `lsan` | Leak detection at exit |

Allocator policies (`--alloc-mode`): `native`, `redzone`, `guard`, and `guard-underflow`.

```bash
# Combine ASan and UBSan with guard-page allocator hooks on a stripped binary
gndli emu ./stripped.elf --sanitize asan,ubsan --alloc-mode guard --deep-alloc-detect

# Override a custom allocator address manually
gndli emu ./custom.elf --sanitize asan --alloc-fn 0x401800=malloc --alloc-fn 0x401940=free
```

### Shadow Taint Tracking

`ShadowState` runs over a lazily initialized 64-way striped `AtomicShadowPlane` (zero allocations until the first write) with four modes: `Off`, `BitExact` (1 bit per guest byte, 512 bytes per 4 KiB page), `LabelU32` (4 bytes per byte backed by a deduplicated `ShadowLabelDag` capped at `1,048,576` labels), and `ConcolicSymId`. A 64-bit `reg_shadow_nonzero_mask` lets the JIT take an O(1) fast path whenever the register file is untainted.

```bash
gndli emu ./prog.elf --taint --taint-reg RDI --taint-sink-reg RAX --json
```

For coverage-guided workflows, pass `--drcov trace.drcov` to emit a standard DrCov v2 file (`DRCOV FLAVOR: gondeli`), or run `gndli fuzz` with `--engine builtin` (default) or `--engine libafl` (backed by the external `fuzz/` sub-workspace).

## Pure-Rust Concolic Solving and `SimProcedure`s

`gndli-query` pairs bounded concolic execution with a deterministic, `#![forbid(unsafe_code)]`, pure-Rust bit-blaster and two-watched-literal CDCL SAT solver (`PureRustBvSolver`, with 1-UIP conflict analysis, non-chronological backtracking, phase saving, and Luby restarts). Under `SolverBackend::Auto` (the default) or `SolverBackend::PureRust`, concolic execution and `F2` equivalence checks run with zero external binaries, including under `--secure` and on `wasm32`, and `FallbackSolver` also falls back automatically when `z3` or `bitwuzla` is absent or returns `Unknown`.

Built-in `SimProcedure` summaries model core `libc` routines (`memcpy`, `memmove`, `memset`, `memcmp`, `strlen`, `strcmp`, `strncmp`, `malloc`, `calloc`, `free`) to avoid byte-loop path explosion.

```bash
# Solve for reaching a target function using the built-in pure-Rust solver
gndli query ./prog.elf --symbex-target check_license

# Taint-guided concolic run seeded from emulation
gndli query ./prog.elf --taint-concolic --target-addr 0x4013a0 --json

# Optionally delegate solving to external z3 or bitwuzla (forbidden under --secure)
gndli query ./prog.elf --symbex-target check_license --z3
```

## CoW Snapshots and Time-Travel Debugging

`SoftMmu` supports full copy-on-write snapshots (`EmuSnapshot`, `Send + Sync`) and dirty-page logging (`begin_dirty_log` / `restore_dirty`), restoring CPU and memory state in roughly a microsecond for fuzzing loops.

Deterministic time-travel debugging (`TtdSession`, header magic `GNDLITTD`) records nondeterministic inputs into a BLAKE3-checksummed event log paired with periodic CoW checkpoints (default interval `1,000,000` instructions). It supports `reverse_step`, `reverse_continue`, `reverse_watchpoint`, and `F4` parity replay.

```bash
gndli emu ./prog.elf --record-ttd --gdb 127.0.0.1:1234
```

## GDB RSP and Synthetic DWARF Source Debugging

Both `gndli emu` and `gndli sys` expose a built-in GDB Remote Serial Protocol server supporting `target.xml`, `multiprocess+`, `vCont`, software/hardware breakpoints and watchpoints (`Z0`–`Z4`), `monitor` (`qRcmd`) commands (`help`, `info`, `ttd`), and `bc`/`bs` reverse execution when `--record-ttd` is enabled. TCP listeners (`--gdb`) are rejected under `--secure`.

To step through decompiled source lines inside GDB without original debug symbols, pass `--gdb-source DIR`. Gondeli writes `<stem>.c`, a section-header-only `<stem>.debug.elf` (`.symtab` plus DWARF v4 `.debug_line`, `SHT_NOBITS` `.text`), and a helper `load.gdb` script:

```bash
gndli emu ./stripped.elf --record-ttd --gdb 127.0.0.1:1234 --gdb-source ./dbg_out
```

Inside GDB:

```text
(gdb) target remote 127.0.0.1:1234
(gdb) monitor info
(gdb) monitor decomp 0x401120
(gdb) reverse-stepi
```

Both `--gdb-source` and `monitor decomp <addr|name>` are strictly gated on `DecompilePolicy::Allowed` and refused when `--no-decompile` is active.

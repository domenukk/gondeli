# Emulation, Sanitizers & Concolic Execution

Because Gondeli's emulator executes the same SLEIGH P-Code produced by its lifter, you can run binaries across any supported architecture without a separate CPU backend.

## Multi-Tier W^X JIT

Execution automatically tiers from a deterministic P-Code interpreter up to native machine code while keeping host memory strictly W^X (no page is ever writable and executable at the same time):

- **Interpreter (`Tier0`):** exact instruction-by-instruction stepping, full taint/sanitizer hooks, works everywhere including WebAssembly.
- **Baseline & Optimizing JIT (`--jit`):** compiles hot blocks through `cit` (fast baseline) and Cranelift (optimizing Tier-2), or a dynamic WebAssembly SIMD JIT when running inside the browser.

```bash
# Interpret with a system-call trace
gndli emu ./prog.elf --strace

# Run with the multi-tier JIT and print compilation statistics
gndli emu ./prog.elf --jit --jit-stats
```

## Cross-Architecture Linux User-Mode (`gndli emu` & `gndli run`)

Gondeli emulates Linux user-mode syscalls, signals, threads/TLS, and auxiliary vectors across `x86_64`, `i386`, `aarch64`, `arm`, `riscv64`, `mips` (O32 and N64), `ppc64` (ELFv1/v2), and `loongarch64`:

- Use **`gndli emu`** for self-contained or statically linked binaries with rich observability flags (`--taint`, `--drcov`, `--record-ttd`, `--gdb`, `--lua-script`).
- Use **`gndli run`** (or `gndli-run`) for `qemu-user`-style execution of **dynamically linked** (`PT_INTERP` / `ld.so`) Linux binaries against a confined guest `--sysroot`, with live streaming `stdin`/`stdout`/`stderr` and transparent exit-code forwarding:

```bash
# Run a static ELF with guest arguments and environment variables
gndli emu ./static_arm64.elf --env MODE=test -- input_arg

# Run a dynamically linked AArch64 ELF on an x86-64/macOS host using a guest sysroot
gndli run ./aarch64_app --host-fs --sysroot /opt/sysroots/aarch64-linux-gnu --jit -- --help
```

`--sysroot DIR` mounts the guest root filesystem read-only (symlink escapes outside `DIR` are re-rooted inside the sysroot); `--rw-sysroot DIR` allows guest writes capped at 256 MiB per file. Both require explicit `--host-fs` opt-in and are refused under `--secure`.

## Drop-In Binary-Only Sanitizers

You can turn on compiler-grade memory and thread sanitizers on **already-compiled, stripped binaries** with `--sanitize`:

| Sanitizer | Catches |
| --- | --- |
| `asan` | Heap out-of-bounds, use-after-free, double-free, invalid free (redzones + quarantine) |
| `msan` | Reads of uninitialized heap or stack memory |
| `tsan` | Unsynchronized data races across guest threads |
| `ubsan` | Misaligned loads/stores (`--ubsan-align`) and signed arithmetic overflow |
| `scs` | Return-address corruption via a separate shadow call stack |
| `mte` | Pointer tag mismatches (ARM Memory Tagging Extension semantics) |
| `lsan` | Unreachable heap allocations at program exit (`gndli emu`) |

Gondeli locates `malloc`/`free`/`calloc`/`realloc` symbols automatically and can fingerprint stripped allocators (`--deep-alloc-detect`) or accept explicit function addresses (`--alloc-fn`):

```bash
# Hunt heap OOB/UAF and undefined behavior on a stripped binary using guard pages
gndli emu ./stripped_target --sanitize asan,ubsan --alloc-mode guard --deep-alloc-detect

# Bind a custom embedded allocator manually
gndli emu ./firmware_elf --sanitize asan \
  --alloc-fn 0x401800=malloc \
  --alloc-fn 0x401940=free
```

## Byte-Level Taint Tracking & Coverage

Track how untrusted register or memory bytes propagate through arithmetic, loads/stores, and branches, or export basic-block coverage in standard DrCov v2 format (compatible with Lighthouse / Binja / Ghidra coverage plugins):

```bash
# Mark RDI tainted at entry and check whether tainted bits reach RAX
gndli emu ./prog.elf --taint --taint-reg RDI --taint-sink-reg RAX --json

# Export a DrCov trace for coverage visualization
gndli emu ./prog.elf --drcov ./run.drcov
```

For high-speed in-process fuzzing, `gndli fuzz` pairs Copy-on-Write snapshots (~1 µs restore) with either the built-in mutation engine or the `LibAFL` sub-workspace (`fuzz/`, supporting CmpLog, 8-bit hitcounters, and multi-core launching).

## Concolic Execution & Built-In SAT Solver

`gndli query` includes a built-in pure-Rust bit-vector bit-blaster and CDCL SAT solver, along with symbolic summaries (`SimProcedure`s) for standard C string and heap routines (`memcpy`, `memmove`, `memset`, `memcmp`, `strlen`, `strcmp`, `strncmp`, `malloc`, `calloc`, `free`). Concolic exploration works out of the box with no external `z3` install (and can optionally delegate to `z3` or `bitwuzla` when installed):

```bash
# Solve for an input reaching a target function or address
gndli query ./prog.elf --symbex-target unlock_vault
gndli query ./prog.elf --taint-concolic --target-addr 0x4013a0 --json

# Optionally use external Z3 instead of the built-in solver
gndli query ./prog.elf --symbex-target unlock_vault --z3
```

For interactive GDB debugging, reverse execution (`reverse-continue` / `reverse-stepi`), and decompiled-C stepping on stripped binaries, see [Debugging & Reverse Debugging](debugging-and-ttd.md). For scripting hooks in Lua, see [Lua Scripting & Hooks](lua-scripting.md).

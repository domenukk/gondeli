# User-Mode Emulation, Sanitizers & Fuzzing

Gondeli executes user-mode binaries straight from lifted SLEIGH P-Code, so every supported architecture gets the same interpreter, JIT tiers, sanitizers, taint tracker, and fuzzing engine without a separate CPU backend.

## Cross-Architecture Linux User-Mode (`gndli run` & `gndli emu`)

Gondeli emulates Linux user-mode syscalls, signals, threads/TLS, and auxiliary vectors across `x86_64`, `i386`, `aarch64`, `arm`, `riscv64`, `mips` (O32 and N64), `ppc64` (ELFv1/v2), and `loongarch64`:

- **`gndli run` (or `gndli-run`):** `qemu-user`-style execution for **dynamically linked** (`PT_INTERP` / `ld.so`) or static Linux binaries against a confined guest `--sysroot`, with live streaming `stdin`/`stdout`/`stderr` and exit-code forwarding.
- **`gndli emu` (or `gndli-emu`):** self-contained execution with full observability flags (`--strace`, `--ltrace`, `--trace-blocks`, `--drcov`, `--taint`, `--sanitize`, `--record-ttd`, `--gdb`, `--lua-script`).

```bash
# Run a dynamically linked AArch64 ELF against a read-only guest sysroot
gndli run ./aarch64_app --host-fs --sysroot /opt/sysroots/aarch64-linux-gnu --jit -- --help

# Run a dynamically linked binary with binary-only ASan and UBSan
gndli run ./target_app --host-fs --sysroot /opt/sysroots/x86_64 --sanitize asan,ubsan

# Run a static ELF with environment variables, arguments, and syscall tracing
gndli emu ./static_arm64.elf --strace --env MODE=test -- input_arg
```

`--sysroot DIR` mounts the guest root filesystem read-only (symlink paths outside `DIR` are re-rooted inside the sysroot); `--rw-sysroot DIR` enables guest writes capped at 256 MiB per file. Both require explicit `--host-fs` opt-in and are refused under `--secure`.

## Multi-Tier W^X JIT

Execution tiers automatically from the deterministic P-Code interpreter to native machine code while keeping host pages strictly **W^X** (no page is ever mapped writable and executable simultaneously):

- **Interpreter (`Tier0`):** exact instruction-by-instruction stepping, full sanitizer and taint instrumentation, deterministic everywhere including `wasm32` and `--secure`.
- **Baseline & Optimizing JIT (`--jit`):** compiles hot blocks via `cit` (fast baseline) and Cranelift (optimizing Tier-2), or a dynamic WebAssembly SIMD JIT in the browser.

```bash
# Interpret with decoded syscall trace lines
gndli emu ./prog.elf --strace=decode

# Execute under the multi-tier JIT and print compilation counters
gndli emu ./prog.elf --jit --jit-stats
```

## Drop-In Binary-Only Sanitizers

Enable memory, thread, and control-flow sanitizers on **already-compiled, stripped binaries** using `--sanitize`:

| Sanitizer | Detects |
| --- | --- |
| `asan` | Heap out-of-bounds, use-after-free, double-free, invalid free (redzones + quarantine) |
| `msan` | Reads of uninitialized heap or stack memory |
| `tsan` | Unsynchronized data races across guest threads |
| `ubsan` | Misaligned loads/stores (`--ubsan-align`) and signed arithmetic overflow (`--ubsan-trap` stops immediately) |
| `scs` | Return-address corruption using a separate shadow call stack |
| `mte` | Pointer tag mismatches (ARM Memory Tagging Extension semantics) |
| `lsan` | Unreachable heap allocations at exit (`gndli emu`) |

Gondeli detects `malloc`/`free`/`calloc`/`realloc` symbols automatically, supports heuristic allocator discovery on stripped binaries (`--deep-alloc-detect`), and accepts explicit overrides (`--alloc-fn`) and placement modes (`--alloc-mode native|redzone|guard|guard-underflow`):

```bash
# Catch heap OOB/UAF, uninitialized reads, and UB on a stripped binary with guard pages
gndli emu ./stripped_target --sanitize asan,msan,ubsan,lsan --alloc-mode guard --deep-alloc-detect

# Bind a custom embedded allocator by address
gndli emu ./firmware_elf --sanitize asan \
  --alloc-fn 0x401800=malloc \
  --alloc-fn 0x401940=free
```

## Byte-Exact Taint Tracking & Coverage

Enable unified `BitExact` shadow taint tracking to check how input bytes propagate through arithmetic, loads/stores, and branches, and export basic-block coverage in standard **DrCov v2** format:

```bash
# Seed RDI as tainted and verify whether tainted bits reach RAX
gndli emu ./prog.elf --taint --taint-reg RDI --taint-sink-reg RAX --json

# Export executed basic blocks as DrCov v2
gndli emu ./prog.elf --drcov ./run.drcov
```

For constant-time verification, pair `--taint-reg` with `--attack ct` to flag secret-dependent branches or memory addresses:

```bash
gndli emu ./crypto.elf --taint-reg RSI --attack ct --json
```

## In-Process Fuzzing (`gndli fuzz` & `LibAFL`)

`gndli fuzz` pairs ~1 µs Copy-on-Write / dirty-page snapshot resets with either the built-in deterministic mutator (`--engine builtin`, default) or the excluded `gndli-fuzz` `LibAFL` 0.16 sub-workspace (`--engine libafl`, featuring CmpLog, 8-bit hitcounters, colorization, token dictionaries, and corpus/crash directories; forbidden under `--secure`):

```bash
# Built-in snapshot fuzzer targeting parse_frame
gndli fuzz ./target.elf --at 0x401400 --stop-at 0x401520 \
  --input-at 0x700000 --input-len-reg RSI --input-max-len 256 \
  --max-iters 50000 --jit --stop-on-crash --json

# LibAFL backend with persistent corpus and crash output
gndli fuzz ./target.elf --engine libafl --at 0x401400 --stop-at 0x401520 \
  --input-at 0x700000 --input-len-reg RSI --input-max-len 256 \
  --power-schedule fast --corpus-dir ./corpus --crashes-dir ./crashes
```

## Pure-Rust CDCL Concolic Solving

`gndli query` embeds a pure-Rust bit-vector bit-blaster and CDCL SAT solver plus symbolic summaries (`SimProcedure`s) for common C string and heap routines (`memcpy`, `memmove`, `memset`, `memcmp`, `strlen`, `strcmp`, `strncmp`, `malloc`, `calloc`, `free`). Concolic execution runs out of the box with no external `z3` install, and can optionally delegate to `z3` or `bitwuzla` outside `--secure`:

```bash
# Solve for an input reaching a target handler or address
gndli query ./prog.elf --symbex-target handle_command_packet
gndli query ./prog.elf --taint-concolic --target-addr 0x4013a0 --json

# Seed concolic solving from a live emulator snapshot and replay-verify the witness
gndli query ./prog.elf --symbex-snapshot ./seed.json --target-addr 0x4013a0 --verify-replay --json

# Optionally use external Z3 or Bitwuzla
gndli query ./prog.elf --symbex-target handle_command_packet --z3
```

Next: boot full-system boards, hypervisors, and unknown firmware in [Full-System Emulation, Firmware Rehosting & Hypervisors](full-system-and-hypervisors.md), script runtime hooks in [Lua Scripting, Hooks & Custom Instructions](lua-scripting.md), or debug backwards in [GDB & Time-Travel Reverse Debugging](debugging-and-ttd.md).

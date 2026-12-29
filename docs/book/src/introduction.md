<p align="center">
  <img src="assets/logo.svg" alt="Gondeli logo: a smiling red Swiss gondola carrying a wooden sleigh" width="180">
</p>

# Introduction

Gondeli (`gndli`) is a pure-Rust, multi-architecture **emulator, firmware rehosting platform, dynamic sanitizer/fuzzer, and binary instrumentation toolkit** licensed under `MIT OR Apache-2.0`.

Most binary-testing stacks separate dynamic tools (emulators, JITs, fuzzers, sanitizers) from static tools (disassemblers, binary rewriters, query engines), forcing each side to maintain its own instruction decoder and CPU semantics. Gondeli runs both from a single SLEIGH and P-Code frontend:

- **Dynamic execution & firmware bring-up (primary):** a deterministic P-Code interpreter, a zero-`RWX` multi-tier W^X JIT (`cit` baseline, Cranelift optimizer, and browser WebAssembly JIT), cross-architecture Linux user-mode execution (`gndli run`, `gndli emu`), binary-only and kernel sanitizers, coverage-guided fuzzing, Lua 5.4 hooks and scripted MMIO peripherals, GDB time-travel reverse debugging, automated firmware rehosting, and full-system boards with two-stage hypervisors (`gndli-system`).
- **Instrumentation, diffing & optional static analysis:** ELF64 trampoline binary rewriting (`gndli rewrite`), atomic patching, disassembly, assembly, `BinDiff`/`BSim` and `jj` revision diffing, `GNDQL` Datalog and CWE queries, and optional ISO C11 and Rust (Edition 2024) decompilation when policy permits.

Because one semantics layer drives everything, any processor described by a Ghidra `.sla` or `.slaspec` specification can be emulated, instrumented, inspected, and queried without writing a separate CPU backend.

## SLEIGH Auto-Fetching

Default builds embed 13 common processor specifications from Ghidra `12.2` (`Apache-2.0`) directly inside the binary (`gndli-specs`):

| Family | Built-In Architectures |
| --- | --- |
| x86 | `x86` (32-bit), `x86-64` |
| ARM / AArch64 | `AArch64` (LE/BE), `ARMv8` AArch32, `ARMv8-M` (Cortex-M33), `ARMv7` (ARM + Thumb-2) |
| RISC-V | `rv32gc`, `rv64gc` |
| MIPS | `mips32` (LE/BE), `mips64` (LE/BE) |

The remaining 124+ Ghidra `12.2` architectures (PowerPC, LoongArch, Tricore, Xtensa, SuperH, AVR, 68k, SPARC, eBPF, MSP430, PIC, 8051, and more) auto-download on demand when you run or open a matching target. Each file is checked in memory against a compiled-in BLAKE3 digest, written atomically into `$XDG_DATA_HOME/gndli/specs` (or `$HOME/.local/share/gndli/specs`), and compiled in pure Rust from `.slaspec` on the fly.

Pre-fetch families offline with `gndli spec fetch --remote <family|all>`, mirror them via `GONDELI_SPEC_BASE_URL`, or install a local `Ghidra/Processors` tree with `gndli spec install` / `GONDELI_SLEIGH_DIR`. Automatic downloads stay disabled under `--secure` / `--secure-os`, when `--sleigh-dir` or `GONDELI_SLEIGH_DIR` is passed explicitly, and when `GONDELI_OFFLINE=1` or `GONDELI_NO_AUTO_FETCH=1` is set.

## Crate Architecture & `--no-decompile` Policy

The workspace splits cleanly into 17 crates so you can embed only what you need (see [Architecture & Formal Proofs](architecture-and-proofs.md)):

- **Execution stack:** `gndli-emu` (interpreter, `SoftMmu`, TTD, Linux user-mode, sanitizers, taint), `gndli-jit` (W^X `cit` + Cranelift + Wasm JITs), `gndli-system` (boards, MMUs, hypervisors, IOMMUs, bus firewalls, kernel sanitizers, GDB RSP, `WorldRuntime`), and `gndli-lua` (`cit-lua` 5.4 hooks and MMIO peripherals).
- **Shared frontend:** `gndli-core` (`#![no_std]` + `alloc`), `gndli-loader` (containers, patching, ELF64 rewriting), `gndli-specs`, `gndli-sleigh`, and `gndli-lift`.
- **Optional static & query stack:** `gndli-query` (`GNDQL`, CPG slicing, CDCL solver), `gndli-ir`, and `gndli-decomp`. The dynamic crates have **no** dependency on `gndli-decomp`.

For environments where decompilation is not permitted, pass **`--no-decompile`**. It monotonically disables C11 and Rust decompilation across the CLI, GDB (`--gdb-source`, `monitor decomp`), web workbench, and MCP server while keeping emulation, sanitizers, fuzzing, rehosting, Lua hooks, binary rewriting, diffing, disassembly, IR/P-Code, and `GNDQL`/CWE queries fully operational.

## Where to Go Next

- **[Getting Started](getting-started.md):** build `gndli`, install `gndli-*` command links, fetch processor specs, and configure `--no-decompile`, `--secure`, and `--secure-os`.
- **[User-Mode Emulation, Sanitizers & Fuzzing](emulation-and-sanitizers.md):** run static or dynamically linked Linux ELFs, enable binary-only sanitizers, track byte-exact taint, fuzz with `LibAFL`, and run concolic solving.
- **[Full-System Emulation, Firmware Rehosting & Hypervisors](full-system-and-hypervisors.md):** load unknown raw firmware, rehost boards automatically, extend SLEIGH specs, boot kernels/hypervisors with IOMMUs and kernel sanitizers, and run multi-machine worlds.
- **[Lua Scripting, Hooks & Custom Instructions](lua-scripting.md):** hook code, redirect control flow, implement `CALLOTHER` instructions, script MMIO peripherals, and write firmware unpack transforms.
- **[GDB & Time-Travel Reverse Debugging](debugging-and-ttd.md):** attach GDB, rewind from crashes with watchpoints and `reverse-continue`, script TTD in Python, and optionally enable source-level decompilation sidecars.
- **[Binary Instrumentation, Diffing & Static Analysis](reversing-and-decompilation.md):** rewrite ELF64 binaries with trampolines/guards, diff binaries and `jj` revisions, patch/assemble, run `GNDQL`/CWE/ROP/crypto scans, unpack firmware, and optionally decompile to C11/Rust.
- **[Python, C11, Browser & MCP Agents](sdks-and-mcp.md):** script emulation from Python or C11, run the WebAssembly workbench, and connect agents over MCP with `--no-decompile` workflows.
- **[Architecture & Formal Proofs](architecture-and-proofs.md):** inspect the 17-crate map, W^X safety boundaries, equivalence rungs, and Lean 4 proofs.
- **[CLI Flag Reference](https://github.com/domenukk/gondeli/blob/main/docs/CLI.md)** and **[Rust API Reference](https://domenukk.github.io/gondeli/api/gndli_core/index.html)**.

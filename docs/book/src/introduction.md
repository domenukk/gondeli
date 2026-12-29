<p align="center">
  <img src="assets/logo.svg" alt="Gondeli logo: a smiling red Swiss gondola carrying a wooden sleigh" width="180">
</p>

# Introduction

Gondeli (`gndli`) is a pure-Rust reverse-engineering, decompilation, and emulation toolkit licensed under `MIT OR Apache-2.0`.

Most binary-analysis stacks split static tools (disassemblers, decompilers, query engines) from dynamic tools (emulators, JITs, fuzzers), forcing each half to maintain its own instruction decoder and CPU semantics. Gondeli drives both from a single SLEIGH and P-Code frontend:

- **Static analysis:** container and firmware loading, disassembly, assembly, SSA optimization, C11 and Rust (Edition 2024) decompilation, `GNDQL` Datalog vulnerability queries, binary diffing, and patching.
- **Dynamic execution:** a deterministic P-Code interpreter, a multi-tier W^X JIT (`cit` baseline, Cranelift optimizer, and browser WebAssembly JIT), cross-architecture Linux user-mode execution, binary-only sanitizers, time-travel reverse debugging, Lua 5.4 hooks, and full-system boards with two-stage hypervisors.

Because one semantics layer feeds everything, any processor described by a Ghidra `.sla` or `.slaspec` specification can be disassembled, decompiled, queried, and emulated without writing a separate CPU backend.

## Works Out of the Box

Default builds embed 13 common processor specifications from Ghidra `12.2` (`Apache-2.0`) directly in the binary, so no external Ghidra installation is needed for everyday targets:

| Family | Built-In Architectures |
| --- | --- |
| x86 | `x86` (32-bit), `x86-64` |
| ARM / AArch64 | `AArch64` (LE/BE), `ARMv8` AArch32, `ARMv8-M` (Cortex-M33), `ARMv7` (ARM + Thumb-2) |
| RISC-V | `rv32gc`, `rv64gc` |
| MIPS | `mips32` (LE/BE), `mips64` (LE/BE) |

The remaining 124+ Ghidra `12.2` architectures (PowerPC, LoongArch, Tricore, Xtensa, SuperH, AVR, 68k, SPARC, eBPF, MSP430, PIC, 8051, and more) auto-download on demand when you open a matching binary. Each specification file is verified in memory against a compiled-in BLAKE3 digest, saved atomically into `$XDG_DATA_HOME/gndli/specs` (or `$HOME/.local/share/gndli/specs`), and compiled in pure Rust from `.slaspec` on the fly.

You can also pre-fetch specs ahead of time with `gndli spec fetch --remote <family|all>` (or point `GONDELI_SPEC_BASE_URL` at an internal HTTPS mirror, or install a local `Ghidra/Processors` tree via `gndli spec install` / `GONDELI_SLEIGH_DIR`). Automatic downloads are disabled under `--secure` / `--secure-os`, when an explicit `--sleigh-dir` or `GONDELI_SLEIGH_DIR` is supplied, and when `GONDELI_OFFLINE=1` or `GONDELI_NO_AUTO_FETCH=1` is set; see [Getting Started](getting-started.md).

## Where to Go Next

- **[Getting Started](getting-started.md):** build `gndli`, install `gndli-*` command links, add processor specs, and configure sandboxing.
- **[Reverse Engineering & Decompilation](reversing-and-decompilation.md):** disassemble, assemble, decompile to C11/Rust, run `GNDQL` and CPG slices, diff binaries, unpack UPX, and rewrite ELFs.
- **[Emulation, Sanitizers & Concolic](emulation-and-sanitizers.md):** run static or dynamically linked Linux ELFs, catch memory bugs on stripped binaries with ASan/MSan/TSan/UBSan, track byte taint, and solve path constraints.
- **[Debugging & Reverse Debugging](debugging-and-ttd.md):** attach GDB, step backwards from crashes with hardware watchpoints, and step through decompiled C lines on stripped binaries.
- **[Lua Scripting & Hooks](lua-scripting.md):** hook addresses and basic blocks, stub C functions, implement custom instructions on the fly, script MMIO peripherals, and write custom unpackers.
- **[Full-System Boards & Hypervisors](full-system-and-hypervisors.md):** boot firmware and Linux kernels, model EL2 / RISC-V H / AMD SVM hypervisors, IOMMUs, kernel sanitizers, and multi-machine topologies.
- **[Python, C11, Browser & MCP](sdks-and-mcp.md):** script Gondeli from Python or C, run the browser WebAssembly workbench, or connect coding and reversing agents over MCP.
- **[CLI Flag Reference](https://github.com/domenukk/gondeli/blob/main/docs/CLI.md)** and **[Rust API Reference](https://domenukk.github.io/gondeli/api/gndli_core/index.html)**.

<p align="center">
  <img src="docs/assets/logo.svg" alt="Gondeli logo — a smiling red Swiss gondola carrying a wooden sleigh" width="176">
</p>

# Gondeli

[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

Gondeli (`gndli`) is a pure-Rust reverse-engineering, decompilation, and emulation toolkit. It runs static analysis (disassembly, C11 and Rust decompilation, diffing, patching, and Datalog vulnerability queries) and dynamic execution (a multi-tier W^X JIT emulator, binary-only sanitizers, and full-system boards) off the same SLEIGH and P-Code frontend.

## Why Gondeli

- **One CPU spec for static and dynamic work.** Any of Ghidra's 137+ SLEIGH architectures gets disassembly, assembly, decompilation, queries, and emulation from one spec, with no separate emulator backend to maintain. Common specs (x86/x64, AArch64, ARM, RISC-V, and MIPS) are compiled into the binary, and the remaining 124+ architectures auto-download on demand (BLAKE3-verified and compiled in pure Rust).
- **Sanitizers and reverse debugging on stripped binaries.** Run unmodified targets under a zero-`RWX` multi-tier JIT (`cit` + Cranelift) with drop-in ASan/MSan/TSan/UBSan, byte-level taint, ~1 µs CoW snapshots, and time-travel GDB (`reverse-step` / `reverse-continue`).
- **User-mode ELFs to multi-machine SoCs.** Execute Linux binaries with `PT_INTERP` and confined `--sysroot` trees, or boot full kernels and bare-metal firmware with Stage-1/2 MMUs, hypervisors (EL2, RISC-V H, AMD SVM), IOMMUs, bus firewalls, and Lua-scripted peripherals.
- **Built for CLI, scripts, browsers, and agents.** Dual-licensed `MIT OR Apache-2.0` Rust accessible from the `gndli` CLI, Lua 5.4 hooks, Python and C11 SDKs, a standalone WebAssembly browser app, or an async stdio MCP server (with `--no-decompile` dynamic-only mode and `--secure-os` sandboxing).

## Quick Start

Requires Rust `1.97.1` or newer.

```bash
cargo build --release -p gndli-cli

# Disassemble, decompile to C11 or Rust, and scan for CWE patterns
./target/release/gndli objdump -dC ./prog.elf
./target/release/gndli decompile ./prog.elf --func main --format c
./target/release/gndli decompile ./prog.elf --func all --format export-rs --out ./out
./target/release/gndli query ./prog.elf --cwe-scan --format sarif

# Run under the JIT with binary-only ASan, or boot a full-system board
./target/release/gndli emu ./prog.elf --jit --sanitize asan
./target/release/gndli sys riscv64_virt --image ./fw.bin --quanta 50

# Start the stdio MCP server for coding and reversing agents
./target/release/gndli serve mcp
```

Optional setup: `just install-links` creates standalone `gndli-objdump`, `gndli-disasm`, `gndli-asm`, `gndli-run`, and `gndli-mcp` links; `gndli spec fetch --remote all` (or `gndli spec install /path/to/Ghidra/Processors`) pre-installs all 137+ processor specs offline.

## Capabilities

| Area | Included |
| --- | --- |
| **Loaders & Patching** | ELF (`.o`/`.ko`/PIE), PE/COFF, Mach-O (`MH_FILESET`), UPX, firmware images, C headers / `.gdt` archives, crash-safe binary patching |
| **Disasm & Assembly** | GNU-compatible `objdump`, Capstone-style `Disassembler` (register/branch details), Keystone-style two-tier `Assembler` |
| **Decompiler** | SSA Mid-IR, type inference, e-graph / linear-MBA deobfuscation, CFF unflattening, ISO C11 and Rust (Edition 2024) output, source overlays |
| **Queries & Diffing** | `GNDQL` Datalog & CPG slicing, SARIF CWE packs, pure-Rust or `z3` concolic execution, `BinDiff`/`BSim` matching, `jj`-backed project merge |
| **User-Mode & JIT** | Tier-0 interpreter, `cit` + Cranelift + Wasm W^X JITs, dynamic Linux user-mode, ASan/MSan/TSan/UBSan/MTE/SCS, shadow taint, TTD + GDB RSP |
| **Full-System & Fuzzing** | x86-64 / AArch64 / ARMv7 / RISC-V / Cortex-M33 boards, two-stage MMUs & IOMMUs, `WorldRuntime` clusters, Lua 5.4 hooks, `LibAFL` (`fuzz/`) |
| **SDKs, Web & Proofs** | C11 ABI ([gondeli.h](crates/gndli-ffi/include/gondeli.h)), zero-dep [Python SDK](python/README.md), standalone [Wasm workbench](crates/gndli-web/web/README.md), [Lean 4 proofs](formal/lean4/README.md) |

## Documentation

- [Gondeli Book](https://domenukk.github.io/gondeli/) — Guides for [reverse debugging](https://domenukk.github.io/gondeli/debugging-and-ttd.html), [Lua hooks & peripherals](https://domenukk.github.io/gondeli/lua-scripting.html), decompilation, sanitizers, boards, and SDKs
- [Rust API Reference](https://domenukk.github.io/gondeli/api/gndli_core/index.html) — Workspace `rustdoc` API docs
- [docs/CLI.md](docs/CLI.md) — CLI subcommand and flag reference
- [python/README.md](python/README.md) — Python SDK quickstart
- [crates/gndli-web/web/README.md](crates/gndli-web/web/README.md) — Browser WebAssembly workbench
- [platforms/README.md](platforms/README.md) — `#![no_std]` retro console and handheld emulators
- [CONTRIBUTING.md](CONTRIBUTING.md) — Coding standards and verification commands

## License

Dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), with no GPL/LGPL dependencies. Bundled Tier-1 Ghidra processor specifications in [crates/gndli-specs](crates/gndli-specs) are licensed under `Apache-2.0` (see [NOTICE](crates/gndli-specs/NOTICE)).

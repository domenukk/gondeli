<p align="center">
  <img src="assets/logo.svg" alt="Gondeli mascot logo: a red Swiss gondola carrying a wooden sleigh" width="180">
</p>

# Introduction

Gondeli (`gndli`) is a pure-Rust, clean-room toolkit for static binary reverse engineering and dynamic emulation. The entire workspace is dual-licensed under `MIT OR Apache-2.0` with zero copyleft dependencies linked.

Most analysis stacks separate static tooling (disassemblers and decompilers) from dynamic tooling (emulators and fuzzers), forcing each side to maintain its own instruction decoder and semantics. Gondeli runs both sides on one SLEIGH and P-Code frontend:

- **Static side:** binary loading, disassembly, assembly, SSA Mid-IR optimization, C11 and Rust (Edition 2024) decompilation, `GNDQL` Datalog queries, binary diffing, and atomic patching.
- **Dynamic side:** a deterministic Tier-0 P-Code interpreter, a W^X multi-tier JIT (baseline `cit`, optimizing Cranelift, and a browser WebAssembly JIT), user-mode Linux execution, binary-only sanitizers, time-travel debugging, and full-system boards with two-stage hypervisors.

Because one semantics layer feeds both pipelines, any processor described by a Ghidra `.sla` or `.slaspec` specification can be lifted and executed without writing a separate CPU backend.

## Bundled Tier-1 Processor Specs

Default builds include `gndli-specs` (`Apache-2.0`), which embeds 13 Tier-1 `.sla` v4 binaries from Ghidra `12.2_PUBLIC` along with their `.pspec`, `.cspec`, and `.ldefs` metadata:

| Family | Bundled `.sla` Targets |
| --- | --- |
| x86 | `x86`, `x86-64` |
| ARM / AArch64 | `AARCH64`, `AARCH64BE`, `ARM8_le`, `ARM8m_le`, `ARM7_le` |
| RISC-V | `riscv.ilp32d`, `riscv.lp64d` |
| MIPS | `mips32le`, `mips32be`, `mips64le`, `mips64be` |

Common targets work immediately from a single binary with no Ghidra installation. To extend coverage to the full 137-processor Ghidra spec tree, see [Getting Started](getting-started.md).

## Workspace Overview

The root Cargo workspace contains 17 crates organized into 6 acyclic layers (`L0` through `L5`). Static analysis (`L2`) and dynamic execution (`L3`) sit in parallel branches with zero direct coupling and share data through `ProgramDb` in `L0`, keeping the dependency graph five hops deep from bottom to top:

| Layer | Crates | Role |
| :---: | --- | --- |
| `L0` | `gndli-core`, `gndli-loader` | Transactional `ProgramDb`, types, symbols, WAL, container/firmware loaders, diffing, patching |
| `L1` | `gndli-specs`, `gndli-sleigh`, `gndli-lift` | Bundled Tier-1 specs, SLEIGH compiler/decoder, disassembler, assembler, P-Code lifter, CFG recovery |
| `L2` | `gndli-ir`, `gndli-decomp` | Pruned SSA Mid-IR, memory heritage, type solver, e-graph/MBA passes, C11 and Rust 2024 emitters |
| `L3` | `gndli-emu`, `gndli-jit`, `gndli-sys` | Tier-0 interpreter, SoftMMU, TTD, user-mode Linux, sanitizers, W^X JIT, full-system boards, `WorldRuntime` |
| `L4` | `gndli-query`, `gndli-lua` | Stratified-Datalog `GNDQL`, CPG slicing, CWE/SARIF, concolic/SAT solver, sandboxed Lua 5.4 runtime |
| `L5` | `gndli-agent`, `gndli-cli`, `gndli-web`, `gndli-ffi`, `gndli-sandbox-launch` | Async MCP server, `jj-lib` VCS, CLI, Wasm workbench, C11 ABI, OS sandbox launcher |

Two optional sub-workspaces live outside the root manifest so default builds remain small: `fuzz/` (`LibAFL` fuzzing harnesses) and `platforms/` (`#![no_std]` retro console and handheld emulators).

## Reading Guide

- **[Getting Started](getting-started.md):** build `gndli`, install multi-call command links, load external processor specs, and enable `--secure` / `--secure-os` sandboxing.
- **[Reversing and Decompilation](reversing-and-decompilation.md):** disassemble, assemble, decompile, query with `GNDQL`, diff, unpack, scan for ROP/crypto constants, and rewrite ELFs.
- **[Emulation and Sanitizers](emulation-and-sanitizers.md):** run static or dynamic Linux ELFs, use the W^X JIT, enable binary-only sanitizers and taint tracking, solve constraints, and debug with GDB and TTD.
- **[Full-System Boards and Hypervisors](full-system-and-hypervisors.md):** boot boards, configure two-stage hypervisors, IOMMUs, kernel sanitizers, Lua MMIO peripherals, and multi-machine worlds.
- **[SDKs, Browser Workbench, and MCP](sdks-and-mcp.md):** call Gondeli from Python, C11, WebAssembly, MCP agents, or the WebSocket collaboration relay.
- **[Architecture and Formal Proofs](architecture-and-proofs.md):** inspect the crate DAG, `unsafe` isolation, `F0`–`F5` verification rungs, CI hygiene gates, and Lean 4 proofs.

For the auto-verified catalog of every CLI flag, read [docs/CLI.md](https://github.com/domenukk/gondeli/blob/main/docs/CLI.md). Generated Rust API documentation is hosted at the [Rust API Reference](https://domenukk.github.io/gondeli/api/gndli_core/index.html).

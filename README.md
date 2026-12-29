<img src="docs/assets/logo.svg" width="128" alt="Gondeli logo" align="left" />

# Gondeli

[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

Gondeli (`gndli`) is a multi-architecture **emulator, firmware rehosting platform, dynamic sanitizer/fuzzer, and binary instrumentation toolkit** written in Rust. Driven by declarative SLEIGH processor specs (13 embedded architectures plus 124+ auto-downloaded on demand from Ghidra 12.2 with BLAKE3 verification), it also provides static disassembly, diffing, queries, and optional C11/Rust decompilation from the same CPU semantics.

<br clear="left" />

## Why Gondeli

- **User-mode & full-system emulation from one spec.** Run static or dynamically linked Linux ELFs (`gndli run`, `PT_INTERP` + confined `--sysroot`) under a zero-`RWX` multi-tier JIT (`cit` + Cranelift), or boot kernels, hypervisors (EL2, RISC-V H, AMD SVM), and unknown firmware (`gndli sys`, `gndli rehost`) across single-core, SMP, and multi-machine `WorldRuntime` topologies.
- **Binary-only & kernel sanitizers + fuzzing.** Catch memory and concurrency bugs on unmodified binaries with user-mode `ASan`/`MSan`/`TSan`/`UBSan`/`MTE`/`SCS`/`LSan` and full-system `KASAN`/`KMSAN`/`KTSAN`/`kmemleak`, paired with byte-exact taint, ~1 µs CoW snapshots, built-in/LibAFL fuzzing, and pure-Rust CDCL concolic solving.
- **Instrumentation, scripting & ISA extension.** Retrofit stack canaries, return-address guards, and custom stubs onto ELF64 binaries (`gndli rewrite`), attach fuel-bounded `cit-lua` 5.4 hooks and scripted MMIO peripherals, and recover layouts or synthesize custom SLEIGH instructions (`LoaderAgent`, `SpecSynthAgent`).
- **Reverse debugging, diffing & `--no-decompile` workflows.** Record execution for GDB time-travel debugging (`--record-ttd`, `reverse-continue`), diff binaries and `jj` revisions (`gndli diff`, BSim/FID), and run `GNDQL`/CWE queries. Pass `--no-decompile` whenever decompilation is prohibited; enable optional C11/Rust decompilation only when allowed.

## Quick Start

Requires Rust `1.97.1` or newer (no C compiler or external solver needed).

```bash
cargo build --release -p gndli-cli

# User-mode JIT emulation with ASan, or dynamic ELF execution with a sysroot
./target/release/gndli emu ./prog.elf --jit --sanitize asan
./target/release/gndli run ./aarch64_app --host-fs --sysroot /opt/sysroots/aarch64 --jit

# Full-system boot with kernel sanitizers, or automated firmware rehosting
./target/release/gndli sys aarch64_virt --kernel ./Image --kasan --kmsan --quanta 100
./target/release/gndli rehost ./fw.bin --board riscv64_virt --out ./profile.toml

# ELF64 trampoline instrumentation and time-travel GDB debugging
./target/release/gndli rewrite ./prog.elf --out ./guarded.elf --hook 0x401100:5:canary=0xdeadbeefcafebabe
./target/release/gndli emu ./prog.elf --record-ttd --gdb 127.0.0.1:1234

# Non-decompiling MCP server, CWE scan, diffing, and optional decompilation
./target/release/gndli serve mcp --no-decompile
./target/release/gndli query ./prog.elf --cwe-scan --format sarif
./target/release/gndli decompile ./prog.elf --func main --format c
```

Run `just install-links` for standalone `gndli-run`, `gndli-emu`, `gndli-system`, `gndli-mcp`, `gndli-objdump`, `gndli-disasm`, and `gndli-asm` links. Pre-fetch all 137+ specs offline with `gndli spec fetch --remote all` (or `gndli spec install /path/to/Ghidra/Processors`).

## Capabilities

| Area | Included |
| --- | --- |
| **User-Mode & Fuzzing** | Tier-0 interpreter, `cit` + Cranelift + Wasm W^X JITs, `PT_INTERP` Linux user-mode, `ASan`/`MSan`/`TSan`/`UBSan`/`MTE`/`SCS`/`LSan`, taint, `LibAFL` (`fuzz/`), CDCL concolic solver |
| **Full-System & Rehosting** | x86-64 / AArch64 / ARMv7 / RISC-V / Cortex-M33 boards, EL2 / RISC-V H / AMD SVM, IOMMUs & firewalls, `KASAN`/`KMSAN`/`KTSAN`/`kmemleak`, `LoaderAgent`, `RehostAgent`, `SpecSynthAgent`, `WorldRuntime` |
| **Instrumentation & Patching** | ELF64 trampoline `gndli rewrite` (canaries, return guards, custom stubs), atomic `gndli patch`, BPS/IPS deltas, UPX & transform-chain unpacking |
| **Scripting & Debugging** | Sandboxed `cit-lua` 5.4 hooks, custom `CALLOTHER` userops & MMIO peripherals, GDB RSP, `--record-ttd` reverse debugging, `--secure` / `--secure-os` isolation |
| **Diffing & Queries** | `BinDiff`/`BSim` + FID matching, `jj`-backed collaborative projects & revision diffing, `GNDQL` Datalog, CPG slicing, SARIF CWE scans (`--promote-f3`), ROP/crypto scans |
| **Disasm & Optional Decompiler** | GNU-compatible `objdump`, Capstone-style `Disassembler`, Keystone-style `Assembler`, SSA Mid-IR/P-Code, optional ISO C11 & Rust (Edition 2024) decompilation |
| **SDKs, Web & Proofs** | Zero-dep [Python SDK](python/README.md), C11 ABI ([gondeli.h](crates/gndli-ffi/include/gondeli.h)), standalone [Wasm workbench](crates/gndli-web/web/README.md), [Lean 4 proofs](formal/lean4/README.md) |

## Documentation

- [Gondeli Book](https://domenukk.github.io/gondeli/) — User-mode & full-system emulation, firmware rehosting, sanitizers, [Lua hooks](https://domenukk.github.io/gondeli/lua-scripting.html), [reverse debugging](https://domenukk.github.io/gondeli/debugging-and-ttd.html), instrumentation, and SDKs
- [Rust API Reference](https://domenukk.github.io/gondeli/api/gndli_core/index.html) — Workspace `rustdoc` API documentation
- [docs/CLI.md](docs/CLI.md) — CLI subcommand, flag, and sandbox reference
- [python/README.md](python/README.md) — Python SDK quickstart (emulation, TTD, full-system, MCP)
- [crates/gndli-web/web/README.md](crates/gndli-web/web/README.md) — Browser WebAssembly workbench
- [platforms/README.md](platforms/README.md) — `#![no_std]` retro console and handheld emulators
- [CONTRIBUTING.md](CONTRIBUTING.md) — Coding standards and verification commands

## License

Dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), with no copyleft dependencies. Bundled Tier-1 Ghidra processor specifications in [crates/gndli-specs](crates/gndli-specs) are licensed under `Apache-2.0` (see [NOTICE](crates/gndli-specs/NOTICE)).

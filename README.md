<p align="center">
  <img src="docs/assets/logo.svg" alt="Gondeli mascot logo — a friendly red Swiss gondola carrying a wooden sleigh" width="190">
</p>

# Gondeli

[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

Gondeli (`gndli`) is a pure-Rust binary reverse-engineering and emulation toolkit. A single SLEIGH and P-Code frontend powers both sides of the stack: static disassembly, C11 and Rust decompilation, binary diffing, and Datalog vulnerability queries on one side, and a W^X multi-tier JIT user-mode and full-system emulator on the other. Common processor specs (x86, x86-64, AArch64, ARMv7/v8, RISC-V 32/64, and MIPS 32/64) are compiled into the binary, so everything works out of the box without installing Ghidra.

## Quick Start

Requires Rust `1.97.1` or newer.

```bash
cargo build --release -p gndli-cli

# Disassemble, decompile to C11 or Rust, and scan for CWE patterns
./target/release/gndli objdump -dC ./prog.elf
./target/release/gndli decompile ./prog.elf --func main --format c
./target/release/gndli decompile ./prog.elf --func all --format export-rs --out ./out
./target/release/gndli query ./prog.elf --cwe-scan --format sarif

# Run a target under the JIT with binary-only ASan, or boot a full-system board
./target/release/gndli emu ./prog.elf --jit --sanitize asan
./target/release/gndli sys riscv64_virt --image ./fw.bin --quanta 50

# Start the stdio MCP server for coding/reversing agents
./target/release/gndli serve mcp
```

Optional setup:

```bash
# Install standalone command links (gndli-objdump, gndli-disasm, gndli-asm, gndli-mcp, ...)
just install-links

# Install the full 137-processor Ghidra spec tree into $XDG_DATA_HOME/gndli/specs
./target/release/gndli spec install /path/to/Ghidra/Processors
```

## Reverse Engineering

**Lifting and decompilation.** Gondeli loads ELF (including relocatable `.o`/`.ko` objects), PE/COFF, Mach-O (thin, universal, and `MH_FILESET` kernel collections), UPX-packed binaries, and common firmware images (Intel HEX, S-Record, UF2, Android `boot.img`, Apple IM4P/FTAB, Qualcomm MBN, and raw blobs with automatic base-address recovery). Instructions lift through SLEIGH into SSA Mid-IR, pass through memory heritage, type inference, e-graph and linear-MBA simplification, and control-flow unflattening, and structure into readable ISO C11 or Rust (Edition 2024). You can import C headers (`.h`) and Ghidra `.gdt` type archives directly, or mount partial source trees for source-to-binary drift checks.

**Disassembly, assembly, diffing, and patching.** `gndli` includes a GNU-compatible `objdump`, a Capstone-style disassembler with P-Code-derived register/branch details across all 137+ SLEIGH architectures, and a Keystone-style two-tier assembler (fast direct encoders for major ISAs backed by a general SLEIGH inverse solver with decode round-trip verification). For cross-version work, Gondeli provides masked byte-pattern scanning, `BinDiff`/`BSim` function and basic-block matching with annotation migration, and crash-safe binary patching (in-place edits, section append, code-cave detours, PE checksum updates, Mach-O ad-hoc re-signing, and BPS/IPS patches).

**Queries, collaboration, and agent workflows.** `GNDQL` runs stratified Datalog and control-dependence queries (`controls`, `unguarded_by`, program slices, and built-in CWE packs emitting SARIF 2.1.0), paired with bounded concolic execution (pure Rust, or external `z3` / `bitwuzla`). Reverse-engineering projects store symbols, types, comments, and patches in an embedded `jj-lib` repository with three-way semantic merge and an optional loopback WebSocket relay (`gndli collab`). `gndli serve mcp` exposes the engine over async JSON-RPC with compact, full, and Ghidra-compatible tool sets and prompt-injection output filtering. Passing `--no-decompile` disables source recovery everywhere for clean-room dynamic analysis, and `--secure` / `--secure-os` enforce a read-only, no-JIT, no-network sandbox.

## Emulator Framework

**Shared P-Code execution and W^X multi-tier JIT.** Because the emulator runs the same SLEIGH P-Code as the static analyzer, any processor described by a `.sla` or `.slaspec` specification can be emulated without writing a separate CPU backend, and missing instructions or system registers can be extended at runtime via `.slaspec` overlays or sandboxed Lua handlers. Cold code executes in a deterministic Tier-0 interpreter while hot blocks promote to a fast baseline JIT (`cit`) and an optimizing Cranelift Tier-2 JIT (or a dynamic Wasm-in-Wasm JIT in the browser), keeping zero `RWX` host memory mappings at every stage. Copy-on-write and dirty-page snapshots restore memory and CPU state in roughly a microsecond.

**User-mode analysis, sanitizers, and time-travel debugging.** User-mode emulation runs Linux binaries with guest `argv` and environment variables, fine-grained shadow taint tracking, DrCov coverage export, and drop-in binary-only sanitizers (`asan`, `msan`, `ubsan`, `tsan`, `lsan`, `mte`, and shadow call stack) that detect allocator routines even on stripped binaries. The built-in GDB Remote Serial Protocol server supports hardware watchpoints and deterministic reverse debugging (`reverse-step` and `reverse-continue`) backed by time-travel recordings.

**Full-system boards, SoCs, and multi-machine worlds.** `gndli-sys` boots full Linux kernels and bare-metal firmware across x86-64, AArch64 (EL1 and EL2/pKVM), ARMv7, RISC-V 64, and ARMv8-M Cortex-M33 TrustZone. It models Stage-1 and Stage-2 MMUs and IOMMUs (ARM VMSA, SMMUv3, DART, RISC-V Sv/IOMMU, x86 paging/VT-d), GICv3 and virtual GIC list registers, PCI/I2C/SPI/SPMI/GPIO buses, VirtIO block/network/GPU/input devices, privilege-aware bus firewalls, and fault-injection / side-channel probes (voltage/clock glitch sweeps, Rowhammer, weak memory ordering, speculative leakage, and constant-time verification). Above single boards, `WorldRuntime` (`gndli world`) links multiple machines and shared-RAM SMP clusters over virtual network switches with configurable latency, packet loss, partitions, and atomic cross-world snapshots.

**Lua scripting and coverage-guided fuzzing.** When built with `--features lua` or `--features lua-jit` (`cit-lua`), fuel-bounded Lua 5.4 scripts can hook addresses, basic blocks, syscalls, `CALLOTHER` instructions, and custom MMIO peripherals. The standalone `fuzz/` sub-workspace pairs sub-microsecond snapshot restore with `LibAFL` (CmpLog, 8-bit hitcount maps, multi-core broker/launcher, and stateful multi-stream fuzzing).

## Other Interfaces

**Browser workbench (`gndli-web`).** The core engine compiles to a zero-import `wasm32-unknown-unknown` module with an off-main-thread Web Worker UI, IndexedDB ISA caching, Wasm-in-Wasm JIT, and in-browser VM serial/display consoles:

```bash
cargo build -p gndli-web --target wasm32-unknown-unknown --release
./target/release/gndli web \
  --static-dir crates/gndli-web/web \
  --wasm target/wasm32-unknown-unknown/release/gndli_web.wasm
```

**C11 and Python bindings (`gndli-ffi`, `python/`).** `gndli-ffi` exports a panic-safe C11 ABI in [crates/gndli-ffi/include/gondeli.h](crates/gndli-ffi/include/gondeli.h) using opaque generational handles, wrapped by zero-dependency Python 3.10+ `ctypes` bindings in [python/](python/README.md):

```python
import gndli

code, _ = gndli.Assembler("x86_64").asm("mov eax, 42; hlt", addr=0x10000)
for insn in gndli.disasm_bytes("x86_64", code, addr=0x10000):
    print(f"{insn.address:#x}: {insn.mnemonic} {insn.op_str}")
```

## Workspace Layout

The root workspace is split into 17 crates across 6 acyclic layers (static `L0 -> L1 -> L2` and dynamic `L0 -> L1 -> L3` stay independent and meet at `L4`/`L5`):

| Layer | Crate | Purpose |
| :---: | --- | --- |
| 0 | `gndli-core` | `ProgramDb`, types, symbols, masked byte patterns, WAL (`#![no_std]` + `alloc`) |
| 0 | `gndli-loader` | ELF/PE/Mach-O/firmware/polyglot loaders, UPX, `.h`/`.gdt` types, `BinDiff`/`BSim`, patching |
| 1 | `gndli-specs` | Bundled Tier-1 Ghidra 12.2 `.sla` processor specifications (`Apache-2.0`) |
| 1 | `gndli-sleigh` | SLEIGH compiler, `.sla` decoder, Capstone-style `Disassembler`, two-tier `Assembler` |
| 1 | `gndli-lift` | P-Code lifter, shard cache, and CFG recovery |
| 2 | `gndli-ir` | SSA Mid-IR, memory heritage, type solver, e-graph/MBA simplification, CFF unflattening |
| 2 | `gndli-decomp` | Region structurer, ABI recovery, and C11 / Rust Edition 2024 emitters |
| 3 | `gndli-emu` | Tier-0 P-Code interpreter, SoftMMU, CoW snapshots, TTD, user-mode Linux, sanitizers |
| 3 | `gndli-jit` | W^X multi-tier JIT (`cit` baseline, Cranelift Tier-2, and browser Wasm JIT) |
| 3 | `gndli-sys` | Full-system boards, MMU/IOMMU, firewalls, peripherals, GDB RSP, `WorldRuntime` |
| 4 | `gndli-query` | Stratified-Datalog `GNDQL`, CPG slicing, CWE/SARIF pack, concolic execution, verifier |
| 4 | `gndli-lua` | Fuel-bounded Lua 5.4 hooks, `CALLOTHER` handlers, and scripted MMIO peripherals |
| 5 | `gndli-agent` | Async MCP server, `jj-lib` project VCS, source overlays, and analysis agents |
| 5 | `gndli-cli` | `gndli` CLI, multi-call applets, WebSocket collab relay, and local web server |
| 5 | `gndli-web` | Zero-import WebAssembly bridge and TypeScript browser workbench |
| 5 | `gndli-ffi` | C11 shared/static library (`gondeli.h`) backing the Python SDK |
| 5 | `gndli-sandbox-launch` | OS sandbox launcher (Linux Landlock/`seccomp-BPF`, macOS Seatbelt, Windows AppContainer, BSD) |

Two optional sub-workspaces live outside the root Cargo manifest so default builds stay lean: `fuzz/` (`LibAFL` harnesses) and [platforms/](platforms/README.md) (`#![no_std]` retro console and handheld emulators). Mechanized proofs of core policy, bit-vector, shadow-memory, alignment, and type-store invariants live in [formal/lean4/](formal/lean4/README.md).

## Documentation

- [docs/CLI.md](docs/CLI.md) — Full CLI subcommand and flag reference.
- [python/README.md](python/README.md) — Python SDK quickstart and API guide.
- [crates/gndli-web/web/README.md](crates/gndli-web/web/README.md) — Browser WebAssembly workbench guide.
- [platforms/README.md](platforms/README.md) — Retro platforms sub-workspace.
- [docs/adr/0001_architecture_and_learnings.md](docs/adr/0001_architecture_and_learnings.md) — Architecture decisions and invariants.
- [CONTRIBUTING.md](CONTRIBUTING.md) — Clean-room rules, coding standards, and verification commands.

## Credits & Acknowledgments

Gondeli is a clean-room codebase containing zero copyleft source code:

- **Permissive libraries & specifications:** Ghidra's SLEIGH processor specifications and `.gdt` archives (`Apache-2.0`; the Tier-1 subset is bundled in `crates/gndli-specs` with its [NOTICE](crates/gndli-specs/NOTICE)), `wazabin-sleigh`, `cit` and `cit-lua`, `llm-tool` / `llm-tool-mcp` and `md-tmpl`, Cranelift (`cranelift-codegen` / `cranelift-frontend` / `cranelift-native`), `egg`, `rustc_apfloat`, `wasmparser`, `object`, `gimli`, `pdb`, `cpp_demangle`, `rustc-demangle`, `jj-lib`, `redb`, `gdbstub`, `blake3`, and `LibAFL`.
- **Conceptual inspirations & differential test oracles:** Published research on region structuring and binary analysis (including SAILR, BinDiff, DFSan, and TaintEMU, reimplemented from scratch from papers/specifications), Lean 4 (`formal/`), and external black-box test oracles (`QEMU`, `icicle-test`, `kvm-unit-tests`, Wasmtime, and Node.js/V8) invoked only by `eval/`.

## License

Dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at your option. The bundled Tier-1 Ghidra processor specifications in [crates/gndli-specs](crates/gndli-specs) are licensed under `Apache-2.0` (see [crates/gndli-specs/NOTICE](crates/gndli-specs/NOTICE)).

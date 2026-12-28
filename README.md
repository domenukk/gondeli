# Gondeli (`gndli-*`)

[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

Gondeli is a clean-room, open-source Rust platform for binary analysis, C11 and Rust decompilation, SLEIGH/P-Code lifting, multi-tier JIT compilation, full-system and multi-chip emulation, program querying, versioned collaboration, and MCP-based agent workflows.

- **Repository:** [https://github.com/domenukk/gondeli](https://github.com/domenukk/gondeli)
- **License:** `MIT OR Apache-2.0`, zero copyleft dependencies (enforced via [deny.toml](deny.toml)).
- **Workspace:** 17 root crates across 6 acyclic layers, plus excluded `fuzz/` and `platforms/` sub-workspaces.
- **Works out of the box:** the Tier-1 Ghidra 12.2 SLEIGH specs (x86, x86-64, AArch64, ARMv7/v8, RISC-V 32/64, MIPS 32/64) are compiled into the binary via `gndli-specs`, so disassembly, decompilation, emulation, and full-system boot need no Ghidra install.
- **Safety & determinism:** `#![forbid(unsafe_code)]` on 12/17 root crates (`gndli-web` restricts `unsafe` to `abi.rs`, `gndli-sys` to `plugin.rs`, `gndli-sandbox-launch` to `linux_sys.rs` on Linux `x86_64`/`aarch64` with `#![forbid(unsafe_code)]` on all other targets, and `gndli-ffi` keeps its internal `session`/`emu`/`sys`/`world` wrappers `#![forbid(unsafe_code)]`), `#![no_std]` + `alloc` `gndli-core`, zero host RWX mappings (`cit`-only), and deterministic ordered collections.
- **Portability:** `wasm32-unknown-unknown` builds across core crates (0 external imports in `gndli_web.wasm`), `aarch64-unknown-linux-musl` and `x86_64-unknown-linux-musl` cross-builds, and zero-dependency Python 3.10+ bindings.

## Capabilities

- **Static analysis & loaders:** ELF (`ET_REL` relocatable objects, `.ARM.exidx`), PE (`.pdata`), Mach-O (`MH_FILESET`, `LC_DYLD_CHAINED_FIXUPS`, `LC_FUNCTION_STARTS`), firmware container parsers (`Intel HEX`, `S-Record`, `UF2`, `IM4P`/`complzss`, Android `boot.img`/`vendor_boot`, `FTAB`, `FWSG`, `MBN`), and raw loaders; polyglot container inspection (APK/DEX/AXML/ARSC, Wasm, Hermes, Dart AOT, IL2CPP, ASAR, `.pyc`); pure-Rust UPX unpacker (NRV2B/2D/2E); deterministic `BinDiff`/`BSim` diffing with struct-drift analysis; reversible `SourceMount` overlays; and atomic binary patching (`BPS1`, `IPS`, Fat Mach-O slice preservation, container section append, code-cave scan, `MiniAssembler`).
- **ISA & type archives:** Pure-Rust SLEIGH compiler/decoder with `.gisa` v3 caching (with v2 read-only compatibility) and Ghidra 12.2 `.sla` v4 support. 13 Tier-1 `.sla` files ship in `gndli-specs`; the full set (137/137 `.sla` v4 files, 180 language IDs, 273 `(lang, cspec)` pairs) loads externally via `--sleigh-dir`, `GONDELI_SLEIGH_DIR`, `GONDELI_GHIDRA_SLA_DIR`, or `$XDG_DATA_HOME/gndli/specs` populated via `gndli spec install`.
- **Drop-in tooling:** Capstone-style `Disassembler` and Keystone-style two-tier `SleighAssembler` APIs (Rust, C11, and Python), a GNU `objdump`-compatible `gndli objdump`, and BusyBox-style multi-call `gndli-*` applets (`gndli-objdump`, `gndli-disasm`, `gndli-asm`, `gndli-mcp`, ...) from a single binary. Zero-dependency C-header (`.h`) and Ghidra `.gdt` DB4 type-archive import (`--type-archive`, `project.import_types`, 16/16 Ghidra 12.2 `.gdt` archives verified with `skipped = 0`).
- **Decompiler:** SSA Mid-IR, memory heritage, type solver, bounded deterministic e-graph, SAILR-based region structuring, and ISO C11 / Rust Edition 2024 output (`c`, `rs`, `json`, `export-c`, `export-rs`).
- **JIT & emulation:** Tier-0 P-Code oracle interpreter, SoftMMU with CoW and dirty-page snapshots (including code-page-aware dirty-restore cache flushing), 64-way striped `SharedRamRegion` (128-bit CAS) and lock-free `AtomicShadowPlane`, Tier-1 (`cit`) / Tier-2 (Cranelift) native JIT with `0` RWX mappings, Wasm-in-Wasm browser JIT (with self-looping, superblocks, and direct linear-memory software TLB), inline and user-mode sanitizers (`asan`, `msan`, `mte`, `scs`, `tsan`, `ubsan`, `lsan`) with stripped-binary `--deep-alloc-detect`, Linux user-mode guest `argv` and `--env`, shadow taint tracking, DrCov v2 export, GDB RSP, and deterministic time-travel debugging (TTD).
- **Full-system, multi-chip & multi-server worlds:** Board presets (`aarch64_virt`, `arm_virt`, `riscv64_virt`, `cortex_m33_tz`, `dual_chip_soc`, `x86_64_pc`, all wired in `gndli sys`, `gndli-sys`, and `gndli-web`) and full-system Linux 6.18.71 boot support across 7/7 targets (`riscv64`, `aarch64`, `aarch64-el2`, `aarch64-el2-pkvm`, `x86_64-vmlinux`, `x86_64` `bzImage`, `arm_virt`), AArch64 Stage-2 -> EL2 abort routing (`HPFAR_EL2`, `ESR_EL2.ISV`, `S1PTW`), `Armv7LpaeMmu`, `Aarch64GuardedExt`, bus fabrics (`PciBus`, `I2cBus`, `SpiBus`, `SpmiBus`, `GpioController`), `VirtioGpu` + `VirtioInput` (keyboard/pointer/tablet) + `SimpleFb` RAM-backed display, incremental UART TX/RX serial terminal, interactive `gndli sys --interactive --workbench-ws` (with live `GDFB`/`GDAU`/`GDIN`/`GDKB`/`GDPT`/`GDTX` streaming) and in-browser full-system boot inside `gndli_web.wasm`, declarative multi-machine/multi-cluster `WorldRuntime` (`gndli world run|status|inspect-snapshot|serve`) with coherent shared-RAM SMP/heterogeneous clusters, stop-the-world & isolated per-core stepping, fault-injected virtual switches/routers/links (latency, jitter, drop, corrupt, partition), 5-granularity atomic snapshots (`chip`/`cluster`/`machine`/`switch`/`world`), privilege-aware bus firewalls & unified `SharedIommu`, optional `GndliPluginV1` `cdylib` peripherals (`--features dynamic-plugins`), `CoreFuzzDriver`, and `G19` microarchitectural/hardware attack models.
- **Querying & verification:** Stratified-Datalog GNDQL engine with lazy `PostDomTree`, control-dependence graph (CDG `controls` and `unguarded_by`), and `CpgSlice` extraction; built-in CWE scan pack (text/JSON/SARIF 2.1.0); bounded concolic execution (pure Rust, optional external `z3` / `bitwuzla`); fleet indexes; and F0–F5 fidelity / L0–L2 recompilation verification.
- **Lua 5.4 scripting (`gndli-lua`):** Opt-in `--features lua` / `--features lua-jit` sandboxed scripting backed by `cit-lua` (`MIT OR Apache-2.0`) with fuel caps (`--lua-script`, `--lua-fuel`; forbidden under `--secure`).
- **Multi-user collaboration & VCS:** Embedded non-colocated `jj-lib` repository (`gndli project vcs`) with `WAL -> TOML -> jj` commit ordering, sharded TOML, BLAKE3 CAS blobs, rebuildable `GNDX0004` semantic indexes (with read-only backward compatibility for legacy 64-byte Gondeli `REIX0003` files and explicit rejection of foreign 160-byte `REIX0003` headers), and an RFC 6455 WebSocket relay (`gndli collab`) with loopback-by-default binding, optional bearer token auth, `Origin` validation, `--secure` fail-closed (`403`), bounded per-client send queues, rate limiting, presence/cursor/heartbeat, `since_seq` reconnect catch-up, and conflict-to-branch parking.
- **MCP v2 agent workflow:** Typed async MCP server built on `llm-tool` / `llm-tool-mcp` (schema-derived tool definitions) with `md-tmpl` prompt templates. Compact `v2` profile (16 composite tools, including `world`), `full` (31 flat tools), and `ghidra-compat` (52 tools) over stdio JSON-RPC 2.0, with `--tools` group filtering, `Deflate-D` compact JSON (default on), monotonic `--secure` / `--no-decompile` policies, and boundary `SanitizeTokens` filtering.
- **Retro platforms (`platforms/`):** Excluded standalone `#![forbid(unsafe_code)]`, `#![no_std]` + `alloc` sub-workspace with 38 cataloged platforms (16 `Full`, 22 `CatalogOnly`, zero copyrighted ROMs/BIOS dumps) and bounded `GDFB`/`GDAU`/`GDIN` streaming over `/workbench/ws`.

## Architecture

The root workspace is organized into 6 strictly acyclic layers enforced by [scripts/lint_hygiene.py](scripts/lint_hygiene.py):

| Layer | Crate | Role | `wasm32` |
| --- | --- | --- | --- |
| 0 | `gndli-core` | `ProgramDb`, types, symbols, provenance, WAL (`#![no_std]` + `alloc`) | Yes |
| 0 | `gndli-loader` | ELF/PE/Mach-O/raw & polyglot loaders, UPX, `.gdt`/`.h` import, FID, diff | Yes |
| 1 | `gndli-specs` | Bundled Tier-1 Ghidra 12.2 `.sla`/`.pspec`/`.cspec`/`.ldefs` data (`Apache-2.0`, zero deps) | Yes |
| 1 | `gndli-sleigh` | Pure-Rust SLEIGH compiler, `.sla` v4 decoder, `.gisa` v3 cache (v2 read-only compat), system specs | Yes |
| 1 | `gndli-lift` | P-Code lifter, lift cache, CFG recovery | Yes |
| 2 | `gndli-ir` | Mid-IR SSA, memory heritage, type solver, bounded e-graph | Yes |
| 2 | `gndli-decomp` | Region structurer, call-graph ABI, C11 and Rust Edition 2024 printers | Yes |
| 3 | `gndli-emu` | Tier-0 P-Code oracle interpreter, SoftMMU, CoW/dirty snapshots, TTD, sanitizers | Yes |
| 3 | `gndli-jit` | Multi-tier JIT (`cit`, Cranelift, Wasm JIT; `cit-runtime` default) | Yes |
| 3 | `gndli-sys` | Multi-chip fabric, MMU/IOMMU, trust domains, peripherals, GDB RSP, `G19` | `--no-default-features` |
| 4 | `gndli-query` | Stratified-Datalog GNDQL, CWE pack, concolic symbex, F0–F5 verifier | Yes |
| 4 | `gndli-lua` | Sandboxed Lua 5.4 engine, hook/user-op/MMIO bridges (`cit-lua`) | Yes |
| 5 | `gndli-agent` | MCP v2 server, `jj-lib` VCS, loader/rehost/spec-synth/deobf agents | Yes (default features) |
| 5 | `gndli-cli` | CLI binary (`gndli`), RFC 6455 collab relay, static web + `/workbench/ws` server | Host |
| 5 | `gndli-web` | Zero-import WebAssembly workbench bridge + strict-TS static frontend | Yes (0 imports) |
| 5 | `gndli-ffi` | C11 ABI bindings (`146` exports) with opaque generational handles | Host |
| 5 | `gndli-sandbox-launch` | Pure-Rust Linux Landlock and seccomp-BPF fail-closed sandbox launcher | Yes (fail-closed stub) |

Static (`L0 -> L1 -> L2`) and dynamic (`L0 -> L1 -> L3`) pipelines are strictly disjoint and converge only at Layer 4 (`gndli-query`) and Layer 5 (`gndli-agent`).

## Prerequisites & Building

- **Rust toolchain:** MSRV `1.97.1` (Edition `2024`).
- **SLEIGH processor specs (optional):** Tier-1 architectures work with no setup. For other processors, point `--sleigh-dir`, `GONDELI_SLEIGH_DIR`, or `GONDELI_GHIDRA_SLA_DIR` at an upstream Ghidra `Ghidra/Processors` directory (`Apache-2.0`), or populate `$XDG_DATA_HOME/gndli/specs` with `gndli spec install`. Lookup order is explicit directory, environment, XDG, then the built-in bundle (which stays available under `--secure`).

```bash
# Build the release CLI binary (add `--features lua` or `--features lua-jit` for Lua scripting)
cargo build --release -p gndli-cli

# Works immediately for Tier-1 architectures
gndli disasm --arch x86_64 --hex 554889e5c3

# Optional: install gndli-* multi-call links into ~/.local/bin, and the full Ghidra spec set
just install-links
gndli spec install /path/to/Ghidra/Processors
```

## Quickstart Commands (`gndli`)

All 24 subcommands accept `--help`, monotonic `--secure[=BOOL]`, `--secure-os[=BOOL]` (Linux `bwrap` with `gndli-sandbox-launch` fallback and post-exec `seccomp-BPF`), `--no-decompile[=BOOL]`, and `--json` where applicable. See [docs/CLI.md](docs/CLI.md) for the complete reference.

```bash
# Inspect, load with type archives, disassemble, and decompile
gndli info prog.elf --json
gndli load prog.elf --type-archive types.h --wal proj.wal --json
gndli disasm prog.elf --func main --count 64
gndli objdump -dC prog.elf
gndli ir prog.elf --func main --opt --json
gndli decompile prog.elf --func all --type-archive types.gdt --format export-rs --out ./out

# User-mode JIT emulation, full-system boot (batch or interactive), and optional Lua script
gndli emu prog.elf --jit --max-insns 100000 --json
gndli sys riscv64_virt --image kernel.bin --quanta 20 --json
gndli sys aarch64_virt --image demo.bin --workbench-ws 127.0.0.1:8080 --display 640x480 --interactive
gndli world run topo.toml --quanta 100 --save-snapshot state.wsnap --json
gndli world serve topo.toml --bind 127.0.0.1:8090 --static-dir crates/gndli-web/web
gndli emu prog.elf --lua-script hook.lua --lua-fuel 500000

# Security queries, SARIF export, diffing, patching, assembling, fuzzing, rehosting
gndli query prog.elf --cwe-scan --format sarif --json
gndli diff old.elf new.elf --mode bsim --json
gndli patch in.elf --out out.elf --at 0x10 --hex 9090
gndli asm --arch x86_64 "nop" --json
gndli fuzz prog.elf --input-at 0x70000000 --max-iters 1000
gndli rehost fw.bin --board aarch64_virt --out profile.toml --profile-format toml

# Multi-user jj-lib project VCS and WebSocket collaboration relay
gndli project vcs init ./proj --project-name demo --name Alice --email alice@example.org
GNDLI_COLLAB_TOKEN=secret gndli collab --bind 127.0.0.1:8765 --project ./proj --json

# MCP v2 stdio server (16 composite tools) and doc check
gndli serve mcp --tools core,static,decomp --max-bytes 16384
gndli project check-docs --path docs/CLI.md --json
```

## WebAssembly Workbench (`gndli-web`)

Build the zero-import `wasm32-unknown-unknown` module and serve the bundled static UI (`crates/gndli-web/web/`, zero external CDN assets, compiled from strict TypeScript under `crates/gndli-web/web/src/`) on loopback. The workbench executes inside an off-main-thread ES-module Web Worker with a live Wasm-in-Wasm JIT, IndexedDB `.gisa` v3 caching (with v2 read-only compatibility), probe-driven ISA auto-loading, an ANSI-lite serial terminal, `VirtioGpu` + `VirtioInput` display/input forwarding, and both in-browser full-system VM boot and live `/workbench/ws` streaming. `gndli web` serves compressible assets with cached deterministic `gzip`, BLAKE3 `ETag` / `304 Not Modified`, strict CSP (`worker-src 'self'`, `script-src 'self' 'wasm-unsafe-eval'`), lazy `.gisa` v3 export via `--isa-dir` (or `GONDELI_GHIDRA_SLA_DIR`/`GONDELI_SLEIGH_DIR`), and an opt-in `--kernels-dir` catalog (forbidden under `--secure`):

```bash
rustup target add wasm32-unknown-unknown
cargo build -p gndli-web --target wasm32-unknown-unknown --release

./target/release/gndli web \
  --bind 127.0.0.1:8080 \
  --static-dir crates/gndli-web/web \
  --wasm target/wasm32-unknown-unknown/release/gndli_web.wasm \
  --isa-dir "$GONDELI_SLEIGH_DIR"
```

## C11 FFI & Python Bindings (`gndli-ffi`, `python/`)

`gndli-ffi` exposes 146 C11-compatible functions in [crates/gndli-ffi/include/gondeli.h](crates/gndli-ffi/include/gondeli.h) backed by opaque 64-bit generational handles (`gndli_handle_t`), thread-local errors (`gndli_last_error()`), `gndli_session_set_sandbox_mode`, and `catch_unwind` panic guards (`ffi_try`). Passing `""` as `sleigh_dir` to the disassembler, emulator, and machine constructors uses the built-in Tier-1 bundle. Optional forwarded Cargo features: `bundled-specs` (default), `lua`, `vcs-jj`, `polyglot`, `dynamic-plugins`.

```bash
cargo build --release -p gndli-ffi

cc -std=c11 -Wall -Wextra -Werror -pedantic \
  -Icrates/gndli-ffi/include \
  your_app.c \
  -Ltarget/release -lgndli_ffi -Wl,-rpath,target/release \
  -o your_app
```

Zero-dependency Python 3.10+ bindings (`Session`, `Emulator`, `Machine`, `Chip`, `MachineTtd`, `World`, `WorldSnapshot`, `WorldSubSnapshot`, `Disassembler`, `Assembler`, `disasm_bytes`, `assemble`, `set_global_sandbox_mode`, `__version__`, with PEP 561 `py.typed`) live under `python/`. See [python/README.md](python/README.md) for usage examples:

```bash
PYTHONPATH=python python3 -c "import gndli; print(gndli.__version__, gndli.library_version(), gndli.check_no_rwx())"
python3 -B -m unittest discover -s python/tests -v
```

## Retro Platforms Sub-Workspace (`platforms/`)

`platforms/` is intentionally excluded from the root workspace to keep core analysis crates minimal. See [platforms/README.md](platforms/README.md) for the full 38-platform catalog (16 `Full`, 22 `CatalogOnly`):

```bash
(cd platforms && cargo test --workspace -- --test-threads=2)
```

## Verification & Evaluation

Common workspace checks are defined in [justfile](justfile) and [deny.toml](deny.toml):

```bash
cargo fmt --all -- --check
python3 scripts/lint_hygiene.py --check-print-stderr --check-web-ts --gate-p-plus --check-typed-json
cargo deny check licenses bans sources
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --lib --bins -- -D warnings -D clippy::print_stderr
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo test --workspace --no-run
python3 scripts/check_rss.py --mode tree --max-mb 1024 -- cargo test --workspace
```

Differential, benchmark, and end-to-end harnesses live in `eval/` (most expect the full Ghidra spec set via `GONDELI_SLEIGH_DIR` or `--sleigh-dir`):

```bash
python3 eval/t2_qemu_parity.py --vectors 16
python3 eval/bench_jit.py --system-mode --runs 3
python3 eval/bench_realistic.py --runs 3
python3 eval/t3_sys_conformance.py
python3 eval/test_wasm_jit_e2e.py
python3 eval/test_w5_e2e.py
```

## Documentation

- [docs/CLI.md](docs/CLI.md) — Complete CLI subcommand, flag, sandbox, and collaboration reference.
- [python/README.md](python/README.md) — Python `ctypes` bindings quickstart and API overview.
- [platforms/README.md](platforms/README.md) — Standalone retro platforms sub-workspace and `GDFB`/`GDAU`/`GDIN` wire framing.
- [docs/HILLCLIMB.md](docs/HILLCLIMB.md) — North-Star scorecard, verification pyramid, and verified wave metrics.
- [docs/adr/0001_architecture_and_learnings.md](docs/adr/0001_architecture_and_learnings.md) — Architecture decisions, invariants, and clean-room license policy.
- [CONTRIBUTING.md](CONTRIBUTING.md) — Clean-room rules, coding hygiene, and verification workflow.

## Credits & Acknowledgments

Gondeli is an independent, clean-room implementation that builds on permissive open-source projects, public specifications, and published research (with zero copyleft code incorporated):

- **ISA specifications & decoding:** Ghidra's SLEIGH/P-Code processor specifications and `.gdt` type archives (`Apache-2.0`; the Tier-1 subset is redistributed in `crates/gndli-specs` with its `NOTICE`, the rest loaded at runtime), and `wazabin-sleigh` (vendored under `third_party/wazabin-sleigh`).
- **Compilation, IR & scripting:** `cit` and `cit-lua`, `llm-tool` / `llm-tool-mcp` and `md-tmpl`, Cranelift (`cranelift-codegen` / `cranelift-frontend` / `cranelift-native`), `egg`, `rustc_apfloat`, and `wasmparser`.
- **Binary formats, storage & tooling:** `object`, `gimli`, `pdb`, `cpp_demangle`, `rustc-demangle`, `jj-lib`, `redb`, `gdbstub`, `blake3`, and LibAFL (in the excluded `fuzz/` sub-workspace).
- **Verification & research:** Lean 4 (formal proofs in `formal/`), published decompilation and emulation work including SAILR, and external black-box differential/conformance suites (QEMU, `icicle-test`, `kvm-unit-tests`, Wasmtime, and Node.js/V8) used strictly by `eval/`.

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option. The bundled Tier-1 SLEIGH processor specs in [crates/gndli-specs](crates/gndli-specs) are licensed separately under `Apache-2.0` (see [crates/gndli-specs/NOTICE](crates/gndli-specs/NOTICE)).

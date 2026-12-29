# Getting Started

Gondeli requires Rust `1.97.1` or newer. No C compiler or external SMT solver is needed to build and run the core CLI.

## Building from Source

```bash
git clone https://github.com/domenukk/gondeli.git
cd gondeli
cargo build --release -p gndli-cli
./target/release/gndli --version
```

Optional Cargo features on `gndli-cli`:

| Feature | Purpose |
| --- | --- |
| `bundled-specs` (default) | Compiles 13 common x86/x64, ARM/AArch64, RISC-V, and MIPS specs into the binary |
| `lua` | Enables sandboxed Lua 5.4 via the pure-Rust `cit-lua` interpreter (works under `--secure` with `--lua-script` and `--lua-memfs`) |
| `lua-jit` | Enables `cit-lua` with its W^X Cranelift JIT compiler for faster hook execution (rejected under `--secure`) |
| `dynamic-plugins` | Enables native shared-library MMIO peripheral plugins (`--plugin`) on `gndli sys` |
| `pdb` | Enables Microsoft PDB debug-symbol loading for PE/COFF binaries |

For example, build with JIT-accelerated Lua scripting and native MMIO plugins:

```bash
cargo build --release -p gndli-cli --features lua-jit,dynamic-plugins
```

For environments requiring `--secure` with Lua scripting, build with `--features lua` instead of `lua-jit`.

## Standalone Command Links (`gndli-*`)

The single `gndli` binary can be invoked through BusyBox-style multicall symlinks:

```bash
./target/release/gndli spec install-bins --dest "$HOME/.local/bin" --force
# Or, using `just`:
just install-links
```

Installed multicall applets include:

| Link | Equivalent Command |
| --- | --- |
| `gndli-run` | `gndli run` (static or dynamic `PT_INTERP` Linux ELF execution) |
| `gndli-emu` | `gndli emu` (user-mode emulator with sanitizers, taint, TTD, GDB, Lua) |
| `gndli-system` | `gndli sys` (full-system board and hypervisor emulator) |
| `gndli-world` | `gndli world` (multi-machine deterministic `WorldRuntime` runner/server) |
| `gndli-fuzz` | `gndli fuzz` (coverage-guided binary fuzzer) |
| `gndli-patch` | `gndli patch` (atomic binary patcher, code caves, BPS/IPS deltas) |
| `gndli-diff` | `gndli diff` (`BinDiff`/`BSim` binary differ) |
| `gndli-query` | `gndli query` (`GNDQL`, CWE/SARIF, CPG slicing, ROP/crypto, concolic) |
| `gndli-mcp` | `gndli serve mcp` (defaults to compact `v2` 16-tool profile) |
| `gndli-info` | `gndli info` (container inspector and masked-byte pattern scanner) |
| `gndli-objdump` | `gndli objdump` (note: `-h` prints section headers, matching GNU `objdump`; use `--help` for usage) |
| `gndli-disasm` / `gndli-asm` | `gndli disasm` / `gndli asm` |
| `gndli-decompile` / `gndli-decomp` | `gndli decompile` (optional C11/Rust decompiler) |

## Auto-Downloaded & Offline Processor Specs (`gndli spec fetch`)

When you run or open a binary targeting any of the 124+ non-bundled Ghidra `12.2` architectures, Gondeli downloads the needed spec files automatically, verifies each file's byte length and BLAKE3 digest in memory against the compiled-in catalog, and writes them atomically into `$XDG_DATA_HOME/gndli/specs` (or `$HOME/.local/share/gndli/specs`).

To pre-fetch families explicitly ahead of time (disabled under `--secure` and `GONDELI_OFFLINE=1`):

```bash
gndli spec fetch --remote PowerPC
# Or fetch all 38 cataloged families at once:
gndli spec fetch --remote all
```

Set `GONDELI_SPEC_BASE_URL` to mirror downloads from an internal HTTPS endpoint, or install a local `Ghidra/Processors` directory once:

```bash
gndli spec install /path/to/Ghidra/Processors
```

You can also verify and install a packaged `.tar`, `.tar.gz`, or `.zip` spec bundle against a pinned BLAKE3 digest or manifest:

```bash
gndli spec fetch ./ghidra-specs.tar.gz \
  --expected-blake3 <64-hex-digest> \
  --dest "$HOME/.local/share/gndli/specs"
```

When `--sleigh-dir` is omitted, Gondeli searches in this order:

1. `GONDELI_SLEIGH_DIR`
2. `GONDELI_GHIDRA_SLA_DIR`
3. `$XDG_DATA_HOME/gndli/specs` (or `$HOME/.local/share/gndli/specs`), skipped under `--secure`
4. The 13 built-in specs compiled into `gndli`
5. On-demand BLAKE3-verified download into `$XDG_DATA_HOME/gndli/specs` (skipped under `--secure`, `GONDELI_OFFLINE=1`, or `GONDELI_NO_AUTO_FETCH=1`)

## `--no-decompile` and Sandboxing (`--secure`, `--secure-os`)

Three monotonic policy flags apply across the CLI, web server, and MCP server (once enabled, a trailing `=false` fails with exit `2`):

- **`--no-decompile` (non-decompiling mode):** disables C11 and Rust decompilation everywhere (CLI `decompile`, `verify --recomp`, `objdump -S` decompiled fallback, GDB `monitor decomp` and `--gdb-source`, web UI, and MCP `decomp`/export-C/export-RS actions) while keeping emulation, sanitizers, fuzzing, rehosting, Lua hooks, `gndli rewrite`, diffing, disassembly, IR/P-Code, and `GNDQL`/CWE/SARIF workflows active. Use this for targets where decompilation is not permitted:

```bash
gndli emu --no-decompile ./target.elf --jit --sanitize asan
gndli serve mcp --no-decompile --tools core,dynamic,query,patch,agents
```

- **`--secure` (in-process lockdown):** disables JIT compilation (including `--features lua-jit` codegen), `--lua-dir` host disk access, `--host-fs` / `--sysroot`, native plugins, external `z3`/`bitwuzla` subprocesses, GDB/network listeners, automatic spec downloads, and host writes outside an explicit `--out` path. On non-JIT `--features lua` builds, `--lua-script` and `--lua-memfs` remain available in sandboxed `cit-lua` interpreter mode. On Linux, `--secure` also installs a post-exec `seccomp-BPF` filter blocking `execve`, `RWX` mappings, and outbound sockets.
- **`--secure-os` (OS container wrapper on Linux):** implies `--secure` and re-executes `gndli` inside an unprivileged `bubblewrap` namespace (or the pure-Rust `gndli-sandbox-launch` fallback using Landlock + `seccomp-BPF`), mounting inputs read-only and committing `--out` atomically only on clean exit. Fails closed if enforcement is unavailable:

```bash
gndli emu --secure-os --no-decompile ./untrusted_target.elf --sanitize asan --max-insns 500000 --json
gndli query --secure-os --no-decompile ./untrusted_target.elf --cwe-scan --format sarif --out ./findings.sarif
```

To confine arbitrary subprocesses directly (Linux Landlock/`seccomp-BPF`, macOS Seatbelt, Windows AppContainer + Job Object, FreeBSD Capsicum, or OpenBSD `pledge`/`unveil`), build the standalone launcher:

```bash
cargo build --release -p gndli-sandbox-launch
./target/release/gndli-sandbox-launch --probe
./target/release/gndli-sandbox-launch --ro /usr --ro /lib --ro /lib64 --rw /tmp/work \
  --no-net --no-rwx -- /path/to/gndli info --secure /tmp/work/target.elf
```

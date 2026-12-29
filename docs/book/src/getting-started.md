# Getting Started

Gondeli requires Rust `1.97.1` or newer. No C compiler or external solver is required to build and run the core CLI.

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
| `bundled-specs` (default) | Compiles x86/x64, ARM/AArch64, RISC-V, and MIPS specs into the binary |
| `lua` | Enables sandboxed Lua 5.4 via the pure-Rust `cit-lua` interpreter (works under `--secure` with `--lua-script` and `--lua-memfs`) |
| `lua-jit` | Enables `cit-lua` with its W^X Cranelift JIT compiler for faster hook execution (rejected under `--secure`) |
| `pdb` | Enables Microsoft PDB debug-symbol loading for PE/COFF binaries |
| `dynamic-plugins` | Enables native shared-library MMIO peripheral plugins (`--plugin`) on `gndli sys` |

For example, to build with JIT-accelerated Lua scripting and PDB symbol support:

```bash
cargo build --release -p gndli-cli --features lua-jit,pdb
```

## Standalone Command Links (`gndli-*`)

The `gndli` binary can be invoked directly or through BusyBox-style symlinks such as `gndli-objdump`, `gndli-disasm`, `gndli-asm`, `gndli-decompile`, `gndli-run`, and `gndli-mcp`:

```bash
./target/release/gndli spec install-bins --dest "$HOME/.local/bin" --force
# Or, if you use `just`:
just install-links
```

Common command links:

| Link | Equivalent Command |
| --- | --- |
| `gndli-objdump` | `gndli objdump` (note: `-h` prints section headers, matching GNU `objdump`; use `--help` for usage) |
| `gndli-disasm` | `gndli disasm` |
| `gndli-asm` | `gndli asm` |
| `gndli-decompile` | `gndli decompile` |
| `gndli-run` | `gndli run` |
| `gndli-emu` / `gndli-system` / `gndli-world` | `gndli emu` / `gndli sys` / `gndli world` |
| `gndli-mcp` | `gndli serve mcp` |

## Adding All 137+ Ghidra Processor Specs

To pre-fetch BLAKE3-verified Ghidra 12.2 processor families directly into your user spec store (disabled under `--secure` and `GONDELI_OFFLINE=1`), run:

```bash
gndli spec fetch --remote PowerPC
# Or fetch all 38 cataloged families at once:
gndli spec fetch --remote all
```

You can also point Gondeli at a local `Ghidra/Processors` directory once:

```bash
gndli spec install /path/to/Ghidra/Processors
```

You can also verify and install a packaged `.tar`, `.tar.gz`, or `.zip` spec bundle against a pinned BLAKE3 digest or manifest:

```bash
gndli spec fetch ./ghidra-specs.tar.gz \
  --expected-blake3 <64-hex-digest> \
  --dest "$HOME/.local/share/gndli/specs"
```

When `--sleigh-dir` is not passed explicitly, Gondeli looks for processor specs in this order:

1. `GONDELI_SLEIGH_DIR`
2. `GONDELI_GHIDRA_SLA_DIR`
3. `$XDG_DATA_HOME/gndli/specs` (or `$HOME/.local/share/gndli/specs`), skipped under `--secure`
4. The built-in specs compiled into `gndli`
5. On-demand BLAKE3-verified download into `$XDG_DATA_HOME/gndli/specs` (skipped under `--secure`, `GONDELI_OFFLINE=1`, or `GONDELI_NO_AUTO_FETCH=1`)

## Sandboxing and Dynamic-Only Mode

When analyzing untrusted samples or restricting what an automated agent can do, Gondeli provides three policy flags that apply across the CLI, web server, and MCP server:

- **`--no-decompile` (dynamic-only / no-source mode):** disables C11 and Rust decompilation everywhere (CLI `decompile`, GDB `monitor decomp`, `--gdb-source`, web UI, and MCP) while keeping disassembly, P-Code/SSA inspection, `GNDQL` queries, emulation, sanitizers, fuzzing, diffing, and SARIF reporting active. Useful when you want to test or audit a binary dynamically without recovering source code.
- **`--secure` (in-process lockdown):** disables the JIT (including `--features lua-jit` codegen), `--lua-dir` host disk access, native plugins, external `z3`/`bitwuzla` subprocesses, network listeners, and host writes outside an explicit `--out` path. On non-JIT `--features lua` builds, `--lua-script` and `--lua-memfs` remain available in sandboxed `cit-lua` interpreter mode. On Linux (`x86_64`, `aarch64`, `riscv64`, `arm`, `x86`), it also installs an in-process `seccomp-BPF` filter blocking `execve`, `RWX` memory mappings, and outbound sockets.
- **`--secure-os` (OS container wrapper on Linux):** implies `--secure` and re-executes `gndli` inside an unprivileged `bubblewrap` namespace (or `gndli-sandbox-launch`), mounting input binaries read-only and committing `--out` atomically only if the command exits cleanly:

```bash
gndli query --secure-os ./untrusted_sample.elf --cwe-scan --format sarif --out ./findings.sarif
```

For confining arbitrary commands on Linux, macOS (Seatbelt), Windows (AppContainer + Job Object), FreeBSD (Capsicum), or OpenBSD (`pledge` / `unveil`), build the standalone launcher:

```bash
cargo build --release -p gndli-sandbox-launch
./target/release/gndli-sandbox-launch --probe
./target/release/gndli-sandbox-launch --ro /usr --ro /lib --ro /lib64 --rw /tmp/work \
  --no-net --no-rwx -- /path/to/gndli info --secure /tmp/work/sample.elf
```

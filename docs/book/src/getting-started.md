# Getting Started

Gondeli requires Rust `1.97.1` or newer (Edition `2024`). Optional features require no C compiler except when verifying or linking the C11 FFI header.

## Building from Source

Clone the repository and build the release `gndli` binary:

```bash
git clone https://github.com/domenukk/gondeli.git
cd gondeli
cargo build --release -p gndli-cli
./target/release/gndli --version
```

Optional Cargo features on `gndli-cli` (and `gndli-agent`):

| Feature | Effect |
| --- | --- |
| `bundled-specs` (default) | Embeds the 13 Tier-1 Ghidra `12.2_PUBLIC` `.sla` specs via `gndli-specs`. |
| `lua` | Enables fuel-bounded Lua 5.4 scripting (portable interpreter). |
| `lua-jit` | Enables Lua 5.4 with the `cit-lua` W^X Cranelift JIT backend. |
| `dynamic-plugins` | Enables native `GndliPluginV1` MMIO `cdylib` plugins on `gndli sys`. |
| `pdb` | Enables PDB debug-symbol loading in `gndli-cli`. |

Non-`wasm32` CLI builds automatically enable `vcs-jj` (embedded `jj-lib` project VCS) and `polyglot` (APK/DEX, Wasm, Hermes, Dart AOT, IL2CPP, ASAR, and `.pyc` container inspection).

```bash
# Build with Lua 5.4 JIT and PDB support
cargo build --release -p gndli-cli --features lua-jit,pdb
```

If you have `just` installed, `just probe-tools` checks which optional external tools (`gcc`, cross-compilers, `gdb-multiarch`, `qemu-user`, `z3`, `bitwuzla`, `bwrap`, `lean`) are available on your machine.

## BusyBox Multi-Call Links

The single `gndli` binary acts as standalone tools when invoked via a symlink, hardlink, or copy whose `argv[0]` basename matches an applet name. Install them with `spec install-bins` (or `just install-links`):

```bash
./target/release/gndli spec install-bins --dest "$HOME/.local/bin" --force
# Or via just:
just install-links
```

Pass `--mode symlink|hardlink|copy` to choose the link type, or `--dry-run` to preview changes without touching disk.

Common applet names:

| Applet | Equivalent `gndli` Command |
| --- | --- |
| `gndli-objdump` | `gndli objdump` (`-h` selects section headers) |
| `gndli-disasm` | `gndli disasm` |
| `gndli-asm` | `gndli asm` |
| `gndli-decomp`, `gndli-decompile` | `gndli decompile` |
| `gndli-run` | `gndli run` |
| `gndli-emu` | `gndli emu` |
| `gndli-sys` | `gndli sys` |
| `gndli-world` | `gndli world` |
| `gndli-mcp` | `gndli serve mcp` (defaults to compact `v2` profile) |
| `gndli-diff`, `gndli-query`, `gndli-fuzz`, `gndli-patch`, `gndli-info` | Matching subcommands |

Multi-call dispatch runs before `--secure-os` re-exec, so sandboxed children receive canonical `gndli` arguments.

## Installing Full Ghidra Processor Specs

Bundled Tier-1 specs cover x86, ARM/AArch64, RISC-V, and MIPS. For all 137 Ghidra processor architectures, point Gondeli at a local `Ghidra/Processors` directory or install a verified spec tree into `$XDG_DATA_HOME/gndli/specs` (defaulting to `$HOME/.local/share/gndli/specs`).

### Offline Directory Install

```bash
gndli spec install /path/to/Ghidra/Processors
# Pin the expected root digest before writing any file
gndli spec install /path/to/Ghidra/Processors --expected-blake3 <64-hex-digest>
```

`spec install` rejects symlinks and non-regular files, refuses to write inside its source directory, and verifies every copied file's BLAKE3 digest after atomic replacement.

### Verified Archive/Manifest Fetch (`spec fetch`)

When consuming a packaged spec bundle (directory, `tar`, `tar.gz`, or `zip` archive with a BLAKE3 manifest or pinned digest), use `gndli spec fetch` to verify before installing into the spec directory (unpinned bundles, symlinks, hardlinks, and path traversal are rejected):

```bash
gndli spec fetch ./ghidra-specs.tar.gz --expected-blake3 <64-hex-digest> --dest "$HOME/.local/share/gndli/specs"
gndli spec fetch ./ghidra-specs.tar.gz --manifest ./specs.manifest --verify-only --json
```

### Spec Resolution Order

When `--sleigh-dir` is omitted, `gndli` checks:

1. `GONDELI_SLEIGH_DIR`
2. `GONDELI_GHIDRA_SLA_DIR`
3. `$XDG_DATA_HOME/gndli/specs` (or `$HOME/.local/share/gndli/specs`), skipped when `--secure` is active
4. The compiled-in Tier-1 `gndli-specs` bundle

## Sandboxing and Clean-Room Policies

Gondeli enforces strict, monotonic policy flags. Once enabled earlier on the command line, a trailing `--secure=false`, `--secure-os=false`, or `--no-decompile=false` exits with code `2`.

### `--no-decompile`

Disables C11/Rust source recovery across CLI (`decompile`), `project index query` (strips `decompiled_c_zlib`), `gndli web` (`/gndli-config.json` and `X-Gndli-Decompile: forbidden`), GDB `monitor decomp`, and MCP tools. Disassembly, IR/P-Code, queries, emulation, diffing, patching, and SARIF export stay available.

### `--secure`

Activates `SandboxMode::Secure` on any CLI subcommand or MCP server:

- Rejects JIT compilation (`--jit`), external SMT solvers (`--z3`, `--bitwuzla`), dynamic plugins (`--plugin`), Lua scripts (`--lua-script`), and GDB TCP listeners (`--gdb`).
- Blocks host writes outside explicit `--out` (such as `--wal`, `--drcov`, `--backup`, `--bps-out`, `--ips-out`, `spec install`, and `spec install-bins`).
- Skips implicit XDG spec discovery and rejects symlinks, directories, FIFOs, sockets, and device nodes as regular file inputs.
- Rejects `--workbench-ws`, `gndli world serve`, WebSocket upgrades on `gndli collab`, `--allow-non-loopback`, and `--kernels-dir`.
- On Linux standalone `gndli` (`x86_64`, `aarch64`, `riscv64`, `arm`, `x86`), installs a post-exec `seccomp-BPF` filter (`PR_SET_NO_NEW_PRIVS`, `no_exec`, `no_rwx`, `no_new_exec`, and `no_net` except loopback server modes outside `--secure-os`).

### `--secure-os`

On Linux, `--secure-os` implies `--secure` and re-executes `gndli` inside an OS sandbox before parsing inputs. It prefers `bubblewrap` (`bwrap --unshare-all --unshare-user --disable-userns --die-with-parent --new-session`) and falls back to `gndli-sandbox-launch` when `bwrap` is absent. Explicit inputs are exposed read-only, and `--out` targets are staged in a `0o700` directory committed only on exit `0`.

```bash
gndli decompile --secure-os ./untrusted.elf --func main --format c --out ./out
```

`--secure-os` fails closed if neither backend is available, when enforcement fails, or on non-Linux hosts.

### Standalone `gndli-sandbox-launch`

The pure-Rust `gndli-sandbox-launch` binary (`cargo build --release -p gndli-sandbox-launch`) confines any child process directly across five OS families:

| OS | Mechanism |
| --- | --- |
| Linux (`x86_64`, `aarch64`, `riscv64`, `arm`, `x86`) | `PR_SET_NO_NEW_PRIVS`, Landlock ABI v1–v6, `seccomp-BPF` (`TSYNC`), optional `PR_SET_MDWE` |
| macOS | Seatbelt (`/usr/bin/sandbox-exec` with generated SBPL profile) |
| Windows | Per-launch AppContainer, Job Object, and process-mitigation policy |
| FreeBSD | Capsicum `cap_enter` in-process confinement |
| OpenBSD | `unveil` and `pledge` confinement |

All policy generators are pure Rust and unit-tested on every host; unsupported targets (including `wasm32`) fail closed.

```bash
# Inspect kernel sandbox capabilities as JSON
gndli-sandbox-launch --probe

# Confine a command with no network, no RWX, and explicit read-only / read-write paths
gndli-sandbox-launch --ro /usr --ro /lib --ro /lib64 --rw /tmp/work \
  --no-net --no-rwx -- /path/to/gndli info --secure /tmp/work/sample.elf
```

The launcher opens every `--ro`, `--rw`, and `--chdir` component with `O_NOFOLLOW` on Linux (rejecting symlinks), strips dangerous environment variables (`LD_*`, `DYLD_*`, `GLIBC_TUNABLES`, `BASH_FUNC_*`, `IFS`, and related loader/shell variables), and denies execute rights on `--rw` mounts.

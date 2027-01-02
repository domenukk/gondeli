# Gondeli CLI Reference (`gndli`)

Reference for every `gndli` subcommand, global flag, sandbox mode, and MCP v2 profile.
Every subcommand listed in `gndli_cli::args::ALL_SUBCOMMANDS` is automatically verified to appear
in this file by `crates/gndli-cli/tests/cli_v2_tests.rs`.

## Global Options

| Flag | Description |
| --- | --- |
| `-h`, `--help` | Print top-level or per-subcommand usage text and exit `0`. |
| `-V`, `--version` | Print the `gndli` version string and exit `0`. |
| `--json` | Emit structured JSON output (and JSON error envelopes on stderr). |
| `--format table\|json\|jsonl\|sarif` | Global output format selector (subcommand-specific `--format` on `decompile` and `query` remains accepted after the subcommand). |
| `--secure[=true\|false]` | Strictly typed `SandboxMode` (`Secure` vs `Standard`). Only `true` and `false` are accepted (`--secure=false` alone yields `Standard`; any other value or a trailing `--secure=false` downgrading an earlier `--secure` exits `2`). |
| `--secure-os[=true\|false]` | Strictly typed, monotonic OS-enforced isolation across Linux, macOS, Windows, and OpenBSD. On Linux, prefers `bubblewrap` (`bwrap --unshare-all --unshare-user --disable-userns --die-with-parent --new-session`, empty read-only `/usr/local`, read-only explicit inputs including `--rootfs` and `--lua`, `0o700`-staged `--out` files and directories), and falls back to the sibling/PATH pure-Rust `gndli-sandbox-launch` (Landlock + seccomp-BPF + `RLIMIT_*`). On macOS (`sandbox-exec` Seatbelt `(deny default)`), Windows (AppContainer + Job Object memory/CPU limits + restricted token), and OpenBSD (`unveil` + `pledge` + `RLIMIT_*`), invokes `gndli-sandbox-launch` directly. Implies `--secure`. Fails closed if no backend is available or when enforcement fails (never silently downgrades). |
| `--no-decompile[=true\|false]` | Strictly typed, monotonic `DecompilePolicy`. When enabled, rejects `decompile` (C/Rust/`export-c`/`export-rs`), `verify --recomp`, and `project vcs diff-rev --c/--rs`, strips `decompiled_c_zlib` from `project index query`, advertises `"decompile":"forbidden"` via `gndli web` (`/gndli-config.json` and `X-Gndli-Decompile`), and hides/rejects MCP `decomp`, `decompile`, `export_c`, `export_rs`, `source_overlay`, `export` (`c`/`rs`), `verify` (`recomp`), and `source` (`overlay`), while allowing `run`, `emu`, `sys`, `world`, `rehost`, `fuzz`, `rewrite`, `patch`, `diff`, `query`, `disasm`, `ir`/`pcode`, `inspect`, and `export` (`sarif`). |

### Exit Codes

- `0`: success
- `1`: runtime, I/O, loader, analysis, or sandbox violation error
- `2`: invalid CLI arguments or usage error

### Environment Variables

- `GONDELI_SLEIGH_DIR`: directory containing SLEIGH processor specs (used when `--sleigh-dir` is omitted).
- `GONDELI_GHIDRA_SLA_DIR`: secondary fallback Ghidra `Processors` directory containing SLEIGH processor specs (checked after `GONDELI_SLEIGH_DIR`; also forwarded read-only by `--secure-os` when set to a valid non-symlink directory).
- `XDG_DATA_HOME` (fallback `HOME`): when `--sleigh-dir`, `GONDELI_SLEIGH_DIR`, and `GONDELI_GHIDRA_SLA_DIR` are all unset and `--secure` is **not** active, `gndli` checks `$XDG_DATA_HOME/gndli/specs` (when `XDG_DATA_HOME` is absolute; otherwise `$HOME/.local/share/gndli/specs`) if and only if it already exists as a real non-symlink directory (populated offline via `gndli spec install`).
- `GNDLI_COLLAB_TOKEN`: optional shared bearer token for `gndli collab` when `--token` is omitted (preferred over `--token` to avoid exposing secrets in process listings).
- `GNDLI_WORLD_TOKEN`: optional shared bearer token for `gndli world serve` when `--token` is omitted.
- `RUST_LOG`: optional `tracing-subscriber` log filter (default `warn`) emitted strictly to `stderr` so `--json` stdout streams are never polluted.

### `--secure` Sandbox Policy (`SandboxMode::Secure`)

When `--secure` (or `--secure=true`) is active on any CLI subcommand or MCP server:

- **JIT compilation** (`--jit`, MCP `use_jit` / `jit`) is rejected.
- **External `z3` SMT solver** (`--z3`, MCP `use_z3` / `z3`) is rejected.
- **Dynamic plugins** (`--plugin`, `plugin`, `plugins`, `dynamic_plugin`) are rejected.
- **Lua scripting:** `--lua-script` / `--lua-path` (and `--lua-memfs`, plus inline MCP `lua_script` / `lua_memfs`) are **allowed** on non-JIT `--features lua` builds (running strictly in `cit-lua` `Interpreter` mode with zero JIT codegen and zero host disk I/O; `--secure-os` bind-mounts the script read-only). `--features lua-jit` builds, `--lua-dir` host disk access, and MCP host-file `lua_path` are rejected.
- **Workbench display, world control & collaboration servers:** `/workbench/ws` on `gndli web`, `--workbench-ws` on `gndli sys`, `gndli world serve`, and upgrades on `gndli collab` are rejected (`403 Forbidden` / runtime error); `--allow-non-loopback` on `gndli web` and `gndli collab`, `--kernels-dir` on `gndli web`, and `gndli collab --project` are also rejected. Under `--secure`, `gndli web` also emits `"secure": true` in `/gndli-config.json` and restricts CSP `connect-src` to `'self'`.
- **Subprocesses** (`execve`) are rejected. On Linux `x86_64` and `aarch64`, the standalone `gndli` binary also installs a post-exec `seccomp-BPF` filter (`gndli_sandbox_launch::apply_seccomp_only`, `PR_SET_NO_NEW_PRIVS = 1`, `no_exec: true`, `no_rwx: true`, `no_new_exec: true`, and `no_net: true` except for loopback `web`/`collab`/`serve daemon` outside `--secure-os`) after any `--secure-os` re-exec (covering both `bwrap` and `gndli-sandbox-launch` children as well as direct `gndli --secure`), failing closed if filter installation fails or on unsupported Linux architectures. Embedded `gndli_cli::run_with_io` callers are not mutated in-process.
- **GDB TCP listeners** (`--gdb`) are rejected.
- **Host writes outside explicit `--out`** (such as `--wal`, `--drcov`, `--bps-out`, `--ips-out`, `--backup`, `spec install`, `spec install-bins`, `project source-mount --project`, `project source-unmount`, and on-demand `.gisa` cache writes) are rejected or kept read-only.
- **Implicit XDG spec discovery** (`$XDG_DATA_HOME/gndli/specs`) is skipped; pass `--sleigh-dir` or set `GONDELI_SLEIGH_DIR` / `GONDELI_GHIDRA_SLA_DIR` explicitly.
- **Non-regular and symlinked inputs** (devices such as `/dev/zero`, FIFOs, sockets, directories, and symlinks) are rejected.

#### `gndli-sandbox-launch` (Multi-OS Process Sandbox)

Standalone pure-Rust launcher used by `--secure-os` across Linux (Landlock + seccomp-BPF + `PR_SET_NO_NEW_PRIVS` + `RLIMIT_*`), macOS (Seatbelt `(deny default)` + `RLIMIT_*`), Windows (AppContainer + Job Object memory/time limits + restricted token), and OpenBSD (`unveil` + `pledge` + `RLIMIT_*`):

```text
gndli-sandbox-launch [--ro <path>]... [--rw <path>]... [--no-net] [--no-rwx]
                     [--require-landlock] [--max-as-mb <MB>] [--max-cpu-secs <SECS>]
                     [--max-nofile <N>] [--chdir <dir>] [--setenv <KEY=VAL>]...
                     -- <program> [args...]
gndli-sandbox-launch --probe
```

- Sets `PR_SET_NO_NEW_PRIVS = 1`, queries Landlock ABI v1–v5 (failing closed when disabled/unsupported), opens every `--ro`/`--rw`/`--chdir` component with `O_PATH | O_CLOEXEC | O_NOFOLLOW` (rejecting empty paths and symlinked leaf or ancestor components), denies execute/symlink/socket/device-node/device-`ioctl` rights on `--rw`, and restricts TCP bind/connect on Landlock ABI v4+ under `--no-net`.
- Installs a classic-BPF `seccomp` filter (`SECCOMP_FILTER_FLAG_TSYNC`) validating `seccomp_data.arch` first (`SECCOMP_RET_KILL_PROCESS` on mismatch), blocking `x86_64` `x32` syscalls (`nr >= 0x4000_0000`), returning `ENOSYS` for `clone3` (so glibc falls back to `clone`) and `EPERM` for `clone` with any `CLONE_NEW*` namespace flag (excluding `0x80` `CSIGNAL`), denying high-risk syscalls (`ptrace`, `process_vm_*`, `process_madvise`, `pidfd_getfd`, `kcmp`, `kexec_*`, `bpf`, `perf_event_open`, `userfaultfd`, `io_uring_*`, mount/namespace/module/keyring/reboot/swap/`acct`/`quotactl*`/`syslog`/`open_by_handle_at`/`personality`) with `EPERM`, denying socket/network syscalls (including `socketpair`, `recvfrom`/`recvmsg`/`recvmmsg`, `setsockopt`/`getsockopt`, and `shutdown`) under `--no-net`, and denying `mmap`/`mprotect`/`pkey_mprotect` with `PROT_WRITE | PROT_EXEC` plus `shmat` with `SHM_EXEC` under `--no-rwx`.
- Clears the child environment (keeping `PATH=/usr/bin:/bin`, optional `TERM`/`LANG`/`LC_ALL`/`TZ`, and explicit `--setenv` entries while rejecting `LD_*`, `DYLD_*`, `BASH_FUNC_*`, `GLIBC_TUNABLES`, `GCONV_PATH`, `LOCPATH`, `NLSPATH`, `HOSTALIASES`, `RES_OPTIONS`, `LOCALDOMAIN`, `RESOLV_HOST_CONF`, `GETCONF_DIR`, `TZDIR`, `MALLOC_TRACE`, `MALLOC_CHECK_`, `NIS_PATH`, `IFS`, `BASH_ENV`, `ENV`, `CDPATH`, `SHELLOPTS`, and `BASHOPTS`). `--probe` prints a JSON capability report and exits `0` when ready (`1` otherwise; `2` on usage errors).

### BusyBox Multi-Call Standalone Commands (`argv[0]`)

A single compiled `gndli` binary also acts as standalone drop-in tools when invoked via a symlink, hardlink, or copy matching one of the applet names below (installed with `gndli spec install-bins`). Subcommand dispatch occurs before `--secure-os` re-exec so sandboxed child processes receive canonical `gndli` arguments unchanged.

| Applet Name | Equivalent Command | Notes |
| --- | --- | --- |
| `gndli-objdump` | `gndli objdump` | `-h` remains `--section-headers`; `-v`/`-V`/`--version` prints applet version |
| `gndli-disasm` | `gndli disasm` | Standalone Capstone-style SLEIGH disassembler |
| `gndli-asm` | `gndli asm` | Standalone Keystone-style two-tier assembler |
| `gndli-decomp`, `gndli-decompile` | `gndli decompile` | Direct C11/Rust decompiler |
| `gndli-emu` | `gndli emu` | User-mode P-Code/JIT emulator |
| `gndli-run` | `gndli run` | Run static or dynamic (`PT_INTERP`) Linux ELFs via user-mode emulation |
| `gndli-system` | `gndli sys` | Full-system board emulator |
| `gndli-world` | `gndli world` | Multi-machine deterministic world runner/server |
| `gndli-mcp` | `gndli serve mcp` | Defaults to compact `v2` (16-tool) profile; pass `--profile full` or `ghidra-compat` to switch |
| `gndli-diff` | `gndli diff` | BinDiff/BSim binary differ |
| `gndli-query` | `gndli query` | GNDQL / CWE / SARIF / symbex query tool |
| `gndli-fuzz` | `gndli fuzz` | Coverage-guided binary fuzzer |
| `gndli-patch` | `gndli patch` | Binary patcher, cave finder, and BPS/IPS tool |
| `gndli-info` | `gndli info` | Binary inspector and masked-byte pattern scanner |

---

## Subcommands

### `info`

Inspect container format, architecture, endianness, entry points, summary counts, and optional masked-byte pattern scans (`--scan-pattern`, repeatable, supporting exact bytes, `??`/`**` wildcards, and masked nibbles like `4?` via `gndli_core::BytePattern`). On non-`wasm32` builds, recognized polyglot runtime containers (Android APK/DEX/AXML/ARSC, Wasm, Hermes, Dart AOT, IL2CPP, Electron ASAR, Python `.pyc`) attach a `runtime` inspection summary (and pure polyglot containers report cleanly without failing on native-binary container parsing).

```text
gndli info <binary> [--base HEX] [--arch NAME] [--scan-pattern PAT]... [--secure[=BOOL]] [--json]
```

### `load`

Load a binary into `ProgramDb`, optionally importing C-header (`.h`) or Ghidra `.gdt` type archives (`--type-archive`, repeatable) and persisting commits to a write-ahead log (`--wal`).

```text
gndli load <binary> [--wal PATH] [--base HEX] [--arch NAME] [--type-archive PATH]... [--fid-db PATH] [--secure[=BOOL]] [--json]
```

- `--fid-db PATH` loads a function-ID database (a JSON `FidIndex` or a reference binary hashed via `FidIndex::from_program_view`) through the bounded, symlink-checked reader and seeds `LIB:*` library demarcations (`demarcate_program` + `seed_library_demarcations`) into the loaded `ProgramDb`; JSON output adds a `fid` summary.

### `disasm`

Disassemble a function or linear instruction sequence from a binary, or run standalone Capstone-style disassembly over raw hexadecimal bytes (`--hex`) or stdin (`--stdin`) directly through `gndli_sleigh::Disassembler`. Accepts either short architecture names or full SLEIGH language IDs (e.g. `MIPS:BE:32:default`) in `--arch`, plus `--syntax sleigh|intel|att`, `--mode arm|thumb|16|32|64|le|be`, `--detail` (semantic groups, explicit/implicit register read/write sets, parsed operands, branch targets), `--pcode`, and `--skip-data`.

```text
gndli disasm <binary> [--func NAME|ADDR] [--arch NAME] [--count N] [--sleigh-dir DIR] [--cache DIR] [--lift-cache-dir DIR] [--secure[=BOOL]] [--json]
gndli disasm --arch NAME|LANG_ID (--hex HEX | --stdin) [--addr HEX] [--count N]
             [--syntax sleigh|intel|att] [--mode arm|thumb|16|32|64|le|be]
             [--detail[=BOOL]] [--pcode[=BOOL]] [--skip-data[=BOOL]]
             [--sleigh-dir DIR] [--cache DIR] [--secure[=BOOL]] [--json]
```

### `ir`

Emit raw lowered Mid-IR (`--raw`), optimized SSA Mid-IR (`--opt`, default), or flat SLEIGH P-Code (`--pcode`) as deterministic text or structured JSON. Permitted under `--no-decompile`.

```text
gndli ir <binary> [--func NAME|ADDR|all] [--raw|--opt|--pcode] [--count N]
         [--sleigh-dir DIR] [--cache DIR] [--lift-cache-dir DIR] [--secure[=BOOL]] [--no-decompile[=BOOL]] [--json]
```

### `decompile`

Decompile one function (or `all`) to ISO C11, Rust, JSON, or a full `export-c` / `export-rs` translation unit. Pass `--type-archive` (repeatable) to import C headers (`.h`) or Ghidra `.gdt` archives before decompiling, and `--static-stdlib-mode` (`keep`, `extern`, or `idiomatic`) to control statically linked CRT/libc body emission.

```text
gndli decompile <binary> [--func NAME|ADDR|all] [--format c|rs|json|export-c|export-rs]
                [--static-stdlib-mode keep|extern|idiomatic] [-o|--out DIR]
                [--sleigh-dir DIR] [--cache DIR] [--lift-cache-dir DIR] [--type-archive PATH]... [--prefix P]
                [--secure[=BOOL]] [--json]
```

- `--lift-cache-dir DIR` (accepted on `disasm`, `ir`, `decompile`, and `mcp`) attaches an opt-in persistent `PackedShardCache` (`GLSH` v1) passage cache and flushes dirty shards on exit outside `--secure`. Empty or whitespace-only paths are rejected; under `--secure` and `--secure-os`, the cache is read-only and rejects symlinked ancestor components, symlinked target directories, and symlinked child entries.

### `emu`

Run deterministic user-mode emulation (Tier-0 interpreter or optional Tier-1/2 JIT). Retro console/handheld platforms live in the excluded standalone `platforms/` sub-workspace rather than a `gndli emu platform` subcommand (see [README.md](../README.md)).

```text
gndli emu <binary> [--entry HEX] [--max-insns N] [--jit[=BOOL]] [--gdb HOST:PORT]
          [--gdb-source DIR] [--env KEY=VAL]... [OBSERVABILITY FLAGS]
          [--sleigh-dir DIR] [--cache DIR] [--secure[=BOOL]] [--no-decompile[=BOOL]] [--json] [-- ARGS...]
```

- Guest `argv` entries after `--` (with `argv[0]` set to `<binary>`) and repeatable `--env KEY=VAL` entries (rejecting missing `=`, empty keys, or NUL bytes; capped at `1,024` entries each and `32 KiB` combined) are written into the initial SysV/Linux user stack frame (`argc`, `argv`, `envp`, `auxv`) via `LinuxUserEnv::setup_initial_stack`. For dynamic `PT_INTERP` (`ld.so`) execution, confined `--sysroot`, streaming stdio, and exit-code propagation, use `gndli run` (or `gndli-run`).
- `--gdb-source DIR` writes synthetic DWARF v4 debug sidecars (`.c`, `.debug.elf`, and `load.gdb`) and `--gdb` exposes `monitor decomp <addr|name>`; both are strictly gated on `DecompilePolicy::Allowed` and refused under `--no-decompile`.

### `sys`

Boot a full-system board preset (`aarch64_virt`, `aarch64_virt_el2`, `arm_virt`, `riscv64_virt`, `cortex_m33_tz`, `dual_chip_soc`, `x86_64_pc`).

```text
gndli sys <board> [--image BIN] [--entry HEX] [--quanta N] [--max-steps N] [--timeout-ms MS]
          [--max-ram-mb MB] [--jit[=BOOL]] [--gdb HOST:PORT] [--gdb-source DIR]
          [--el2[=BOOL]] [--smp N] [--exec-mode el1|el2]
          [--kernel PATH] [--initrd PATH] [--cmdline STR] [--dtb PATH]
          [--tap IFACE] [--slirp[=BOOL]] [--share-9p DIR[:ro|:rw]]
          [--plugin PATH[@HEX_ADDR]]... [--workbench-ws HOST:PORT]
          [--interactive[=BOOL]] [--display WxH] [--simplefb[=BOOL]] [--record-ttd[=BOOL]]
          [--kasan[=BOOL]] [--kmsan[=BOOL]] [--ktsan[=BOOL]] [--kmemleak[=BOOL]]
          [--attack none|glitch|rowhammer|weakmem|spectre|dma-toctou|stale-iotlb|revizor]
          [--lua FILE | --lua-script FILE|INLINE | --lua-path PATH] [--lua-fuel N] [--lua-memfs[=BOOL] | --lua-dir DIR]
          [--sleigh-dir DIR] [--cache DIR]
          [--secure[=BOOL]] [--secure-os[=BOOL]] [--no-decompile[=BOOL]] [--json]
```

- `--el2` selects AArch64 EL2 hypervisor execution (promoting `aarch64_virt` to `aarch64_virt_el2` and setting `--exec-mode el2`; rejected on non-AArch64 boards). `--smp N` (`1..=64`), `--exec-mode el1|el2`, `--kernel`, `--initrd`, `--cmdline`, and `--dtb` configure Linux / hypervisor boot images directly on `SysBootRequest`.
- `--plugin PATH[@HEX_ADDR]` (repeatable, up to 16 plugins) loads a native `GndliPluginV1` `cdylib` (`gndli_plugin_v1` getter, ABI v1) and maps its MMIO aperture onto `ChipId(0)` at `HEX_ADDR` (or the next free board plugin slot starting at `0x6000_0000` / `0x3000_0000` on `cortex_m33_tz`). Requires building `gndli-cli` with `--features dynamic-plugins` (non-`wasm32` only), enforces regular non-symlink files, and is **strictly forbidden under `--secure`**. The same `plugins` array is accepted by MCP `sys` (`action: "boot"`) and `sys_boot`.
- `--workbench-ws HOST:PORT` prints the live `wb_ws` (`ws://.../workbench/ws`) and `wb_ui` (`http://.../`) URLs before entering the boot loop (to `stdout` in text mode, or as a JSON listening line on `stderr` in `--json` mode to keep `stdout` valid single-document JSON), attaches `VirtioGpu` (default `640×480` unless `--display` is set, wired to the board's `virtio-mmio` IRQ) plus `VirtioInput` keyboard and tablet devices, streams `GDFB` frames and incremental `GDTX` UART TX, and receives `GDIN`/`GDKB`/`GDPT`/`GDTX` RX (forbidden under `--secure`).
- `--interactive` (or `--quanta 0`) runs unbounded in single-quantum slices until guest halt/shutdown, sleeping `2 ms` while `waiting_for_irq` with no pending input/serial RX, draining `GDKB`/`GDPT`/`GDTX` RX on every slice, and streaming incremental UART TX (`GDTX`) and flushed `VirtioGpu`/`SimpleFb` frames (`GDFB`).
- `--display WxH` selects display geometry (`1..=1920` × `1..=1080`, default `640x480` when `--workbench-ws` or `--simplefb` is active).
- `--simplefb` additionally polls a RAM-backed `SimpleFb` framebuffer (XRGB8888 converted to RGBA8888, placed near the top of board RAM) and emits `GDFB` frames when contents change.
- `--kasan`, `--kmsan`, `--ktsan`, and `--kmemleak` enable kernel-level memory and concurrency checks on guest RAM accesses without recompiling the guest (shadow-byte OOB/UAF, uninitialized reads, cross-chip data races, and an exit-time unreachable-allocation sweep). Under `--secure`, they compose cleanly with `--lua`/`--lua-script`/`--lua-memfs`, `--record-ttd`, `--max-steps`, `--timeout-ms`, and `--max-ram-mb` (capped at `256 MiB` by default under `--secure`); they cannot be combined with `--interactive`, `--display`, `--simplefb`, `--quanta 0`, `--workbench-ws`, or `--attack`.
- `--tap`, `--slirp`, and `--share-9p` attach host networking or host 9p directory shares outside `--secure` and are **strictly forbidden under `--secure` / `--secure-os`**.
- Combining `--lua`/`--lua-script`/`--lua-path` with `--interactive`, `--display`, `--simplefb`, `--quanta 0`, or `--workbench-ws` fails closed with exit `2`.
- User-mode-only observability flags (`--strace`, `--trace-blocks`, `--dump-blocks`, `--ltrace`, `--frontiers`, `--jit-stats`, `--jit-debug`, `--taint`, `--taint-reg`, `--taint-sink-reg`, `--sanitize`, `--alloc-mode`, `--deep-alloc-detect`, `--alloc-fn`, `--ubsan-align`, `--ubsan-trap`, and `--drcov`) fail closed with exit `2` on `gndli sys` instead of being silently ignored or writing a 0-BB file; `--record-ttd` is supported natively on `gndli sys` (combining `--gdb` with `--record-ttd=false` remains rejected with exit `2`).

#### Observability Flags (`emu`, plus Lua flags on `sys`)

| Flag | Description |
| --- | --- |
| `--strace[=raw\|decode\|summary]` | Record Linux user-mode syscall trace lines (bare `--strace` selects `summary`). |
| `--trace-blocks[=BOOL]` | Record and print executed basic-block address ranges. |
| `--drcov PATH` | Write a standard **DrCov v2** binary coverage trace (`DRCOV VERSION: 2`, `DRCOV FLAVOR: gondeli`, module table, packed 8-byte `(u32 start, u16 size, u16 mod_id)` BB table). |
| `--jit-stats[=BOOL]` | Report cumulative JIT tier, compile, cache, and invalidation counters. |
| `--record-ttd[=BOOL]` | Record execution in a deterministic time-travel debugging (TTD) session. |
| `--taint[=BOOL]` | Enable unified `BitExact` `ShadowState` taint propagation and `ViolationRing` tracking. |
| `--taint-reg REG` | Repeatable; seed a guest register as a `BitExact` taint source (also used as the secret register input for `--attack ct` and `--attack revizor`). |
| `--taint-sink-reg REG` | Repeatable; check a guest register as a `BitExact` taint sink after execution. |
| `--sanitize MODE[,MODE...]` | Enable one or more comma-separated dynamic sanitizers (`asan`, `msan`, `mte`, `scs`, `tsan`, `ubsan`, `lsan`, e.g. `asan,lsan` or `asan,ubsan`). |
| `--alloc-mode MODE` | Select allocator hook policy (`native`, `redzone`, `guard`, or `guard-underflow`) via `AllocHookRouter`. |
| `--alloc-fn SPEC` | Repeatable; override allocator function detection (`<symbol\|0xaddr>=<kind>[:<family>]`) feeding `AllocOverrideTable`. |
| `--ubsan-align[=BOOL]` | Enable pointer-alignment checks in `UbsanChecker` when `ubsan` is active. |
| `--ubsan-trap[=BOOL]` | Trap synchronously on the first UBSan violation when `ubsan` is active. |
| `--deep-alloc-detect[=BOOL]` | Enable Tier-2 stripped-binary allocator heuristic discovery, scanning lifted executable functions into deterministic hints for `AllocHookRouter` (rejected on `gndli sys`). |
| `--ltrace[=BOOL]` | Record library/import trace lines in emulation output. |
| `--frontiers[=BOOL]` | Report executed basic-block frontier summary. |
| `--dump-blocks[=BOOL]` | Emit executed basic-block ranges (JSON or stderr). |
| `--jit-debug[=BOOL]` | Enable verbose JIT diagnostic counters (implies `--jit-stats`). |
| `--attack MODE` | Execute a `G19` hardware fault-injection or timing/speculation resilience engine. `gndli emu` supports `none`, `rowhammer`, `weakmem`, `glitch`, `ct` (requires `--taint-reg`), `spectre`/`speculation`, `dma-toctou`, `stale-iotlb`, and `revizor` (requires `--taint-reg`); `gndli sys` supports `none`, `glitch`, `rowhammer`, `weakmem`, `spectre`/`speculation`, `dma-toctou`, `stale-iotlb`, and `revizor`. All other unexecuted modes fail closed with exit `2`, and non-`none` modes cannot be combined with `--gdb`. |
| `--lua-script PATH`, `--lua-path PATH` | Attach a sandboxed `cit-lua` 5.4 script (hooks, `CALLOTHER` user-ops, syscalls, or MMIO peripheral handlers). Requires building with `--features lua` (or `--features lua-jit`) and cannot be combined with `--gdb`. Allowed under `--secure` on non-JIT `--features lua` builds (rejected on `--features lua-jit`). |
| `--lua-fuel N` | Per-invocation Lua instruction/backedge fuel cap (`N > 0`, default `1_000_000`; requires `--lua-script` or `--lua-path`). |
| `--lua-memfs[=BOOL]` | Enable `cit-lua`'s pure in-memory virtual filesystem (`io.*`, `loadfile`, `dofile`, `os.remove`, `os.rename`, `os.tmpname`, plus `coroutine`) with zero host disk access (requires `--lua-script` or `--lua-path`; mutually exclusive with `--lua-dir`; allowed under `--secure`). |
| `--lua-dir DIR` | Confine `cit-lua` `io.*`, `loadfile`, `dofile`, `os.{remove,rename,tmpname}`, `require(...)`, and `coroutine` inside an existing non-symlink directory `DIR` (requires `--lua-script` or `--lua-path`; mutually exclusive with `--lua-memfs`; **forbidden under `--secure`**). |

### `world`

Run, inspect, or serve a declarative multi-machine / multi-cluster `WorldRuntime` topology (`TOML` or `JSON` `WorldSpec`) with coherent shared-RAM SMP/heterogeneous clusters, stop-the-world & isolated per-core stepping, fault-injected virtual switches/links, and BLAKE3-authenticated 5-granularity atomic snapshots (`chip`, `cluster`, `machine`, `switch`, `world`).

```text
gndli world run <spec.toml|json> [--quanta N] [--load-snapshot PATH] [--save-snapshot PATH]
                [--isa-dir|--sleigh-dir DIR] [--cache DIR] [--secure[=BOOL]] [--json]
gndli world status <spec.toml|json> [--isa-dir|--sleigh-dir DIR] [--cache DIR]
                   [--secure[=BOOL]] [--json]
gndli world inspect-snapshot <path> [--secure[=BOOL]] [--json]
gndli world serve <spec.toml|json> [--bind 127.0.0.1:8090] [--allow-non-loopback[=BOOL]]
                  [--token SECRET] [--allow-origin ORIGIN]... [--isa-dir|--sleigh-dir DIR]
                  [--cache DIR] [--static-dir DIR] [--wasm PATH] [--no-decompile[=BOOL]]
                  [--json]
```

- `world serve` binds strictly to loopback unless `--allow-non-loopback` is passed and is **forbidden under `--secure`**. It prints and flushes `world_api` and `world_ui` URLs immediately before serving, runs a background stepper thread ticking `WorldRuntime` when `!stopped` (sleeping `2 ms` when stopped or idle), and enforces strict `Host` and loopback/`--allow-origin` `Origin` checks plus optional constant-time `Authorization: Bearer` authentication (`--token` or `GNDLI_WORLD_TOKEN`).
- When `--static-dir` is supplied (or the default `crates/gndli-web/web` directory exists), `world serve` also serves the WebUI with cached gzip, strong BLAKE3 `ETag`/`304`, CSP, and `/gndli-config.json` (`"world_api": true`).
- REST JSON endpoints (all `Cache-Control: no-store`, responses wrapped in `{"ok":true,...}`): `GET /api/world/status`, `POST /api/world/{start,stop,reset,run,step,step-machine,step-chip,pause-chip,resume-chip,pause-machine,resume-machine,pause-cluster,resume-cluster,link-profile,snapshot,restore,snapshot-machine,restore-machine,snapshot-cluster,restore-cluster,snapshot-chip,restore-chip,serial-write,load-spec,snapshot-import,load-chip-image}`, `GET /api/world/serial?machine=...&chip=...`, `GET /api/world/snapshots`, `GET /api/world/snapshot-blob?name=...`, and `GET /api/world/frame?machine=...&chip=...` (raw `GDFB` RGBA or `204`).

### `query`

Run a stratified-Datalog GNDQL query, the built-in CWE security scan, or bounded concolic symbolic execution.

```text
gndli query [<binary>] (--file Q | --expr E | --cwe-scan [--promote-f3] | --symbex-target FN[:ADDR] | --symbex-snapshot SEED.json [--target-addr HEX] [--symbolic-reg REG] [--verify-replay[=BOOL]] | --taint-concolic [--target-addr HEX] | --cpg-slice ADDR [--dir backward|forward|both] [--func FN] [--max-hops N] [--max-nodes N] [--max-edges N] | --rop[=BOOL] [--max-prefix N] [--max-gadgets N] | --crypto-scan[=BOOL] | --fleet DIR [--expr E | --cwe-scan])
            [--format text|json|sarif] [--sleigh-dir DIR] [--cache DIR] [--z3[=BOOL]] [--bitwuzla[=BOOL]] [--secure[=BOOL]] [--json]
```

- `--format sarif` emits an OASIS SARIF 2.1.0 JSON report (requires `--cwe-scan`).
- `--promote-f3` attempts `F1 -> F3` witness promotion via `PltStubHandler` and `SinkOracle`.
- `--symbex-snapshot` seeds bounded concolic execution from a serialized `LiveSeedState` JSON snapshot (with optional concrete emulator replay verification).
- `--taint-concolic` runs taint-guided concolic exploration with LUT auto-concretization after a bounded taint-enabled emulation pass.
- `--cpg-slice ADDR` extracts a bounded, deterministic Code Property Graph slice (CFG, control-dependence, and SSA def-use edges) seeded at `ADDR` (`--dir backward` by default, or `forward`/`both`); the enclosing function is auto-detected unless `--func` is given, and `--max-hops` (`<= 64`, default 3), `--max-nodes` (default 256), and `--max-edges` (default 1024) bound the result (`truncated: true` when a budget is hit). The same slice is available as MCP `query(action="cpg_slice")`.
- `--fleet DIR` executes a fleet-wide GNDQL query (`--expr`) or CWE scan suite (`--cwe-scan`, default) over a persisted read-only `FleetIndex` directory (omit `<binary>`).
- `--z3` invokes external `z3` for `--symbex-target`, `--taint-concolic`, or `--cwe-scan --promote-f3` (plain static GNDQL/CWE queries emit a diagnostic note instead of invoking SMT).
- `--bitwuzla` invokes external `bitwuzla` (`BitwuzlaCliSolver`, mutually exclusive with `--z3`, forbidden in `--secure` mode).

### `verify`

Evaluate fidelity verification rungs (`f0..f5`), or run sandboxed L0/L1/L2 recompilation verification (`--recomp`).

```text
gndli verify <binary> [--rungs f0,f1,f2,f3,f4,f5] [--func NAME|ADDR] [--candidate NAME|ADDR] [--z3[=BOOL]]
             [--f3-input NAME=V[,NAME=V]...]... [--max-insns N] [--f4-checkpoint N] [--f4-orig PATH --f4-cand PATH]
             [--recomp [--profile faithful|c11|rust2024] [--unverified-source[=BOOL]]
                       [--oracle-bin PATH [--qemu PATH] --oracle-case ARGS... [--oracle-timeout-ms N]]]
             [--sleigh-dir DIR] [--cache DIR] [--secure[=BOOL]] [--no-decompile[=BOOL]] [--json]
```

- `f3` differentially executes `--func` vs `--candidate` in an isolated emulator with a synthetic caller frame and compares return values over each `--f3-input` vector (`argN=V` positional arguments or raw SLEIGH register names, decimal or `0x` hex); deterministic default vectors are used when none are given, and diverging inputs are shrunk to a minimal counterexample.
- `f4` compares two pre-recorded `TtdParityRun` JSON files (`--f4-orig`/`--f4-cand`) or performs a live deterministic TTD record/replay of `--func` (or the program entry) checking the replayed state digest; `--max-insns` bounds each run (default `100000`) and `--f4-checkpoint` sets the TTD checkpoint interval.
- `--recomp` invokes `VerifyRecompEngine` (host-only; forbidden under `--secure` and `--no-decompile`). `--oracle-bin PATH` (with optional `--qemu PATH`) additionally runs each `--oracle-case` argv against an external `qemu-user` reference oracle inside `bwrap`; all oracle flags require `--recomp` and are rejected under `--secure`.

### `diff`

Deterministically diff two binaries and report matched/unmatched functions and similarity in basis points.

```text
gndli diff <bin_a> <bin_b> [--mode fast|bsim] [--fid-db PATH] [--secure[=BOOL]] [--json]
```

- Both modes run through `diff_programs_with_mode_and_options`; `--fid-db PATH` seeds `LIB:*` demarcations into both programs and enables the BSim `FidMatch` stage (`BsimDiffOptions::with_fid`), reporting a `fid` summary in JSON.

- `--mode fast` (default) runs the 4-pass byte-signature matcher.
- `--mode bsim` runs the 11-stage `BinDiff`/`BSim` cascade plus `StructDriftAnalyzer` reporting.

### `unpack`

Unpack a UPX-packed ELF using the pure-Rust NRV2B/2D/2E unpacker.

```text
gndli unpack <input> -o|--out <output> [--transform NAME[:ARG]]... [--secure[=BOOL]] [--json]
```

- `--transform` (repeatable, at most 16 stages) runs an ordered payload transform chain through `ProjectSession::run_payload_transform_chain` instead of UPX auto-unpacking. `NAME` is one of `upx`, `xor`, `zlib`, `gzip`, `slice`, `ihex`, `srec`, `uf2`, `uimage`, `esp_idf`, `fit`, `emulate_unpack`, or `lua`; `ARG` is `key=value[,key=value]` (e.g. `slice:offset=16,len=256`) with `xor:HEXKEY` and `fit:IMAGE` shorthands (e.g. `--transform xor:5a --transform zlib --transform uimage`). Emulation and Lua stages are rejected under `--secure`.

### `patch`

Apply binary patches atomically via `gndli-loader`'s `patch_export_verified` (`StreamingCopyOnWrite` `O(1)`-RAM copy, atomic sibling temp file, PE checksum / Authenticode stripping, Mach-O ad-hoc re-signing, SUID/SGID/sticky stripping, and post-write readback verification reporting `blake3`), apply/emit BPS1 and IPS deltas, append container sections/segments, emit NOP sleds or detour trampolines, or scan for executable code caves.

```text
gndli patch <input> [-o|--out <output>]
            (--at HEX (--hex HEX | --asm "..." | --nop-len N | --detour HEX)
             | --apply PATCH
             | --inject NAME (--hex HEX | --payload-file PATH) [--perms r|rw|rx|rwx]
             | --caves)
            [--bps-out PATH] [--ips-out PATH] [--patch-mode in-place|grow-segment]
            [--file-offset[=BOOL]] [--fat-slice IDX] [--dry-run[=BOOL]]
            [--expected-blake3 HEX] [--backup[=BOOL]] [--verify[=BOOL]]
            [--min-len N] [--arch NAME] [--sleigh-dir DIR] [--cache DIR]
            [--secure[=BOOL]] [--json]
```

- On structured containers (ELF, PE, Mach-O), `--at` is strictly resolved as a file-backed virtual address and **never** silently falls back to a raw file offset when unmapped; pass `--file-offset` to supply a raw file offset (or slice-relative offset with `--fat-slice IDX`). Raw flat blobs treat `--at` as a byte offset.
- `--apply PATCH` auto-detects `BPS1` (`apply_bps`) and IPS `PATCH` (`apply_ips`) headers and fails closed on unknown magic.
- `--inject NAME` appends a new section/segment via `append_container_section` (default `--perms rx`).
- `--dry-run` validates inputs, `--expected-blake3`, VA resolution, and container fixups and reports the resulting `blake3` without writing any files (`--out` is optional under `--dry-run`).
- `--backup` atomically copies an existing `--out` file to `<out>.bak` before overwriting (requires `--out`). `--bps-out`, `--ips-out`, and `--backup` are forbidden under `--secure`; explicit `--out` remains allowed.
- `--verify` (or passing `--sleigh-dir` / `--cache`) with `--asm` verifies encoded bytes via `MiniAssembler::assemble_verified`.

### `asm`

Assemble multi-statement instructions (with labels, directives, and constant expressions) using the two-tier `gndli_sleigh::Assembler` (expanded Tier-1 `MiniAssembler` plus optional Tier-2 `SleighAssembler` inverse solver across all SLEIGH ISAs with round-trip decode verification). Accepts inline `<insn>` or `--file <PATH>` (`-` for stdin), output formats `hex|raw|c|py|json`, `--sleigh-asm[=BOOL]` (auto-enabled when `--sleigh-dir` or `--cache` is available), and short architecture aliases or full SLEIGH language IDs (e.g. `MIPS:BE:32:default`).

```text
gndli asm --arch <NAME|LANG_ID> [--addr HEX] [--file PATH|-] [--format hex|raw|c|py|json]
          [--sleigh-asm[=BOOL]] [--verify[=BOOL]]
          [--sleigh-dir DIR] [--cache DIR] ["<insn>"] [--secure[=BOOL]] [--json]
```

### `fuzz`

Run a bounded deterministic coverage-guided fuzzing campaign backed by `FuzzDriver` (`--engine builtin`, default) or the external `gndli-fuzz` `LibAFL 0.16` sub-workspace (`--engine libafl`, forbidden under `--secure`).

```text
gndli fuzz <binary> [--engine builtin|libafl] [--entry HEX] [--at HEX] [--run-until HEX]
           [--from-snapshot FILE] [--stop-at HEX] [--input-at HEX] [--input-len-reg REG]
           [--input-max-len N] [--max-iters N] [--max-insns N] [--timeout-ms N] [--seed N]
           [--seed-hex HEX] [--token-hex HEX] [--power-schedule fast|explore|exploit]
           [--no-calibration] [--no-cmplog] [--colorization] [--no-tokens] [--no-splice]
           [--corpus-dir DIR] [--crashes-dir DIR] [--stop-on-crash] [--jit[=BOOL]]
           [--sleigh-dir DIR] [--cache DIR] [--secure[=BOOL]] [--json]
```

- LibAFL-only options (`--timeout-ms`, `--seed-hex`, `--token-hex`, `--no-calibration`, `--colorization`, `--no-tokens`, `--power-schedule`, `--corpus-dir`, `--crashes-dir`) fail closed with exit `2` when used with `--engine builtin`.
- `--engine libafl` locates `gndli-fuzz` via `GONDELI_FUZZ_BIN`, sibling directory of `gndli`, or `PATH` (never relative CWD).

### `rehost`

Run the autonomous iterative firmware rehosting engine (`RehostAgent`) on a board preset—exporting a replayable `RehostProfile` (JSON or TOML), an honest `RehostFidelityReport`, and an optional fuzz seed config JSON—or replay an existing saved profile via `--profile <FILE>` (`RehostProfile::from_toml` / `from_json` + `apply_to_machine`).

```text
gndli rehost <binary> [--board aarch64_virt|aarch64_virt_el2|arm_virt|riscv64_virt|cortex_m33_tz|dual_chip_soc|x86_64_pc]
             [--profile FILE] [--load-addr HEX] [--entry HEX] [--uart-base HEX] [--max-rounds N]
             [--steps-per-round N] [--target-output STR] [-o|--out PATH]
             [--profile-format json|toml] [--fuzz-config-out PATH]
             [--sleigh-dir DIR] [--cache DIR] [--secure[=BOOL]] [--json]
```

### `serve`

Unified server entrypoint wrapping `mcp`, `collab`, and `web`.

```text
gndli serve mcp [MCP FLAGS...]
gndli serve collab [COLLAB FLAGS...]
gndli serve web [WEB FLAGS...]
gndli serve daemon [--target ID] [--bind 127.0.0.1:PORT] [--registry PATH [--prune-older-than SECS]] [--tap-socket PATH] [--dry-run|--once] [--secure[=BOOL]] [--json]
```

- `gndli serve daemon --registry PATH --prune-older-than SECS` first removes registry entries started more than `SECS` seconds ago (`SessionRegistry::prune_older_than`) so crashed daemons do not grow the registry without bound.

- `gndli serve mcp` defaults to **`--profile v2`** (16 compact orthogonal composite `snake_case` tools: `project`, `inspect`, `disasm`, `decomp`, `mutate`, `query`, `verify`, `emu`, `sys`, `world`, `patch`, `diff`, `source`, `agents`, `export`, `fuzz`).
- `gndli serve daemon --tap-socket PATH` accepts length-prefixed `ExternalPeer` Unix-socket connections via an active non-blocking `accept_one()` loop (capped at 16 concurrent peers) while running the collab relay.

### `project`

Inspect project metadata or manage reversible external `SourceMount` mappings (zero copies into `ProgramDb`).

```text
gndli project info <binary> [--base HEX] [--arch NAME] [--secure[=BOOL]] [--json]
gndli project source-mount <binary> --root DIR [--id ID] [--role ROLE] [--license LIC] [--path-remap FROM=TO]... [--project DIR] [--secure[=BOOL]] [--json]
gndli project source-list --project DIR [--exclude-source-role|--exclude-role ROLE]... [--secure[=BOOL]] [--json]
gndli project source-unmount --project DIR --id ID [--secure[=BOOL]] [--json]
gndli project source-audit <binary> --root DIR [--scope binary|source|both] [--func FN] [--path-remap FROM=TO]... [--exclude-source-role|--exclude-role ROLE]
                           [--tier-a FILE.json] [--layouts FILE.json] [--jni FILE.json] [--align FILE:LINE=FUNC]...
                           [--allow-tier-b [--compile-commands FILE]] [--r8-mapping PATH] [--supply-chain PATH] [--sleigh-dir DIR] [--cache DIR] [--secure[=BOOL]] [--json]
gndli project check-docs [--path docs/CLI.md] [--update[=BOOL]] [--secure[=BOOL]] [--json]
gndli project annotate <binary> --addr HEX --text STR [--key comment|bookmark] [--wal PATH] [--secure[=BOOL]] [--json]
gndli project vcs init [DIR] [--project-name STR] [--name STR] [--email STR] [--secure[=BOOL]] [--json]
gndli project vcs status|log|undo [DIR] [--limit N] [--json]
gndli project vcs commit [DIR] -m|--message STR [--binary PATH --target ID] [--secure[=BOOL]] [--json]
gndli project vcs new [DIR] [--base REV] [-m|--message STR] [--json]
gndli project vcs checkout|abandon [DIR] <rev> [--json]
gndli project vcs branch [DIR] [list | set <name> [--rev REV] | delete <name>] [--json]
gndli project vcs rebase [DIR] --rev REV --onto REV [--json]
gndli project vcs squash [DIR] --from REV --into REV [-m|--message STR] [--json]
gndli project vcs merge [DIR] <rev_a> <rev_b> [-m|--message STR] [--json]
gndli project vcs conflicts [DIR] [--json]
gndli project vcs resolve [DIR] --conflict ID (--choose ours|theirs|base | --custom TOML) [--json]
gndli project vcs recover [DIR] [--secure[=BOOL]] [--json]
gndli project vcs merge-driver <base> <ours> <theirs> [-o|--out PATH] [--secure[=BOOL]] [--json]
gndli project vcs diff-rev [DIR] <rev_a> <rev_b> [--ir] [--c] [--rs] [--sleigh-dir DIR] [--no-decompile[=BOOL]] [--json]
gndli project vcs remote-add [DIR] <name> <url> [--json]
gndli project vcs push|fetch [DIR] [--remote origin] [--bookmark main] [--secure[=BOOL]] [--json]
gndli project index build [DIR] -o|--out FILE [--no-decompile[=BOOL]] [--secure[=BOOL]] [--json]
gndli project index query --index FILE (--code-addr HEX | --code-name NAME | --symbols PREFIX | --xrefs-to HEX | --xrefs-from HEX) [--limit N] [--no-decompile[=BOOL]]
gndli project check [DIR] [--secure[=BOOL]] [--json]
gndli project workspace init [--project DIR] [--name NAME] [--secure[=BOOL]] [--json]
gndli project workspace add-target [--project DIR] --id ID --binary PATH [--label TEXT] [--role ROLE] [--base HEX] [--entry HEX] [--json]
gndli project workspace resolve [--project DIR] --addr TARGET:HEX [--secure[=BOOL]] [--json]
```

- `project source-audit --scope binary|source|both` selects which tier pipeline stages run after the base audit: Tier-A DWARF/`--tier-a` ingestion (`ingest_tier_a_into`), `SourceToBinaryAligner` (`--align`), `LayoutDriftChecker` (`--layouts`), and `link_jni_natives` (`--jni`); skipped stages are listed in `tiers.skipped_stages`. `--allow-tier-b` opts into running `compile_commands.json` entries (`--compile-commands`) through the bwrap `TierBRunner` and is rejected under `--secure`. The same pipeline is exposed as MCP `source(action="audit_tiers")`.
- `project workspace` manages multi-binary `SocWorkspace` topologies backed by `jj` (`init_jj`, `register_target` + `save_topology`, `resolve_global`); `init` and `add-target` write the project and are rejected under `--secure`, while `resolve` is read-only. Builds without the `vcs-jj` feature fail cleanly.

- `project source-mount --project DIR` persists validated `SourceMountEntry` descriptors (including `--path-remap FROM=TO` rules) atomically to `<DIR>/.gndli/source_mounts.json` (forbidden under `--secure`, as is `source-unmount`; `source-list` is read-only and allowed under `--secure`). Without `--project`, `source-mount` validates the mount ephemerally and explicitly reports `persisted: false`.
- `project vcs` uses an embedded non-colocated `jj-lib` repository under `.gndli/jj/` with lazy sharded TOML (`targets/<id>/shards/<kind>/<bucket_3hex>.toml`), BLAKE3 CAS blobs (`blobs/`), disposable rebuildable `.gndli/index.redb`, and strict `WAL -> TOML -> jj` commit ordering with crash recovery (`project vcs recover`).
- `project vcs diff-rev --ir` is allowed under `--no-decompile`; `--c` and `--rs` are rejected. `push` and `fetch` are forbidden under `--secure`.
- `project index build` writes a `GNDX0004` streaming index (with read-only backward compatibility for legacy 64-byte Gondeli `REIX0003` files and explicit rejection of foreign 160-byte `REIX0003` headers), indexing functions, symbols, and indirect xrefs directly from stored project shards (omitting `decompiled_c`, `callees`, and `stack_locals` because no binary image/ISA is lifted). `project index query` verifies the BLAKE3 footer and strips `decompiled_c_zlib` when `--no-decompile` is active.

### `mcp`

Serve the line-delimited stdio MCP v2 JSON-RPC 2.0 protocol.

```text
gndli mcp [--profile v2|full|ghidra-compat] [--tools core,static,decomp,dynamic,query,patch,agents]
          [--max-bytes N] [--sleigh-dir DIR] [--cache DIR] [--lift-cache-dir DIR] [--secure[=BOOL]] [--no-decompile[=BOOL]]
```

- `ToolGroup::Decomp` (`decomp`, `decompile`, `export_c`, `export_rs`, `source_overlay`) is split from `ToolGroup::Static` (`disasm`, `diff`, `source`, `export`) so `--tools core,static` enables disassembly, IR/P-Code, diff, and SARIF export without decompilation.
- Composite actions include `disasm` (`disasm|asm|ir|pcode`), `diff` (`diff|diff_blocks|migrate` with `mode=fast|bsim`), `query` (`gndql|cwe_scan|sarif|symbex|symbex_snapshot|taint_concolic|fleet|api_hash|cpg_slice|rop|crypto_scan`; `cwe_scan` accepts `promote_f3` and `ground_identifiers`), `verify` (`rungs|recomp`), `patch` (strictly read-only in-memory: `asm|caves|rewrite|preview|apply|inject|detour|nop`; `rewrite` instruments ELF64 prologues in memory with `stack_canary`, `return_address_guard`, `custom_machine_code`, or `none` trampolines; `preview` runs PE checksum/Authenticode and Mach-O ad-hoc re-sign fixups via `apply_patches_bytes_with_mode`, and `asm` runs `MiniAssembler::assemble_verified` whenever a compatible ISA is loaded or `verify: true`), `source` (`overlay|mount|unmount|list|audit|audit_ext|audit_tiers|resolve`, with validated `path_remap` and `exclude_roles`), `sys` (`boot|world_run`; `boot` accepts optional `plugins` path list, forbidden under `--secure`, and `kasan`/`kmsan`/`ktsan`/`kmemleak` boolean kernel-sanitizer flags), `world` (`load_spec|status|start|stop|run_quanta|step_world|step_machine|step_chip|pause_chip|resume_chip|pause_machine|resume_machine|pause_cluster|resume_cluster|set_link_profile|snapshot|restore|snapshot_machine|restore_machine|snapshot_cluster|restore_cluster|snapshot_chip|restore_chip|list_snapshots|serial_read|serial_write|reset|destroy`; strict schema with `--secure` checks on spec/snapshot paths), and `agents` (`wavefront_next|wavefront_complete|loader_analyze|loader_plan|spec_synth|deobf_probe|deobf_dyn|report_decode_problem|submit_loader_fixup|submit_spec_fixup|list_fixups|apply_fixup_and_reload|compile_repair|rehost`). Built-in MCP prompts include `firmware_bringup` and `dynamic_bug_hunt` (both fully compatible with `--no-decompile`), plus `binary_triage` and `vuln_audit`.

- `gndli mcp` (and `McpServer::new()`) defaults to **`--profile full`** (31 flat legacy tools) for backwards compatibility; pass `--profile v2` (or use `gndli serve mcp`) for the 16-tool compact profile.
- `tools/call` accepts **both** the 16 composite `v2` tool names and all 31 flat legacy tool names (subject to any active `--tools` group filter).
- **Universal MCP boundary sanitization (`OutputSanitization::SanitizeTokens`):** strips C0/C1 control scalars (preserving `\n` and `\t`), Unicode bidi overrides/isolates, zero-width invisibles, and tag characters, and neutralizes prompt-injection delimiter tokens (`<|...|>`, `<SYSTEM_MESSAGE>`, `<tool_response>`, `<USER_REQUEST>`, `<INSTRUCTIONS>`, case-insensitive) on `tools/call` and `resources/read` outputs without mutating `ProgramDb`, CLI stdout, or exported C/Rust.
- **`Deflate-D` compact JSON:** enabled by default (`compact: true`), stripping `null`, empty-array, and empty-object fields from object payloads; pass `"compact": false` in tool arguments to opt out.
- **`notifications/cancelled`:** cleanly returns no JSON-RPC response and records `params.requestId`.

### `collab`

Run the RFC 6455 loopback WebSocket collaboration relay (defaults to `127.0.0.1:8765`).

```text
gndli collab [--bind 127.0.0.1:8765] [--max-clients 32] [--project DIR]
             [--token SECRET] [--allow-origin ORIGIN]... [--require-origin[=BOOL]]
             [--allow-non-loopback[=BOOL]] [--max-payload BYTES] [--rate-limit-per-sec N]
             [--secure[=BOOL]] [--json]
```

- **Binding & sandbox:** non-loopback binds are rejected unless `--allow-non-loopback` is passed. Under `--secure`, `--allow-non-loopback` and `--project` are rejected and every incoming WebSocket upgrade fails closed with `403 Forbidden`. Rejection (`403`/`503`) writes run off `accept_loop` in a bounded pool.
- **Auth & `Origin`:** when `--token` (or `GNDLI_COLLAB_TOKEN`) is set, clients must authenticate via `Authorization: Bearer <token>` or `Sec-WebSocket-Protocol: gndli-collab-v1, bearer.<token>` (verified in constant time; commas/whitespace/control chars are rejected; the token is never echoed; failures return `401 Unauthorized`). When tokenless, `Sec-WebSocket-Protocol: gndli-collab-v1` is echoed if offered by the client. Present `Origin` headers must be loopback (`localhost`, `127.0.0.1`, `[::1]`) or match `--allow-origin` (`403 Forbidden` otherwise); duplicate or non-loopback `Host` headers on loopback listeners are rejected; pass `--require-origin` to reject requests without an `Origin` header.
- **Bounds, durability & rate limiting:** each client has a bounded non-blocking outbound send queue (slow consumers receive `1008` before socket write shutdown without stalling peers), a configurable `--max-payload` cap (default/max `4 MiB`, close `1009`), a single total-frame read deadline, a ring-buffered commit history, and a per-client token-bucket rate limit (`--rate-limit-per-sec`, default `250`, returning `error` with `code: "rate_limited"` and closing `1008` on sustained abuse). With `--project DIR`, `.gndli/relay/ws.wal` stores BLAKE3-authenticated commit/parked records with atomic compaction and restores `rev`/`seq`/`rev_commits`/`conflict_seq` on restart; `Commit` broadcasts include `shard_path`/`shard_toml` when present.
- **Multi-user protocol:** `hello` accepts `subscribe_events: true` to receive live `presence` (join/leave), `cursor` (function/address/line/selection), and `conflict_notice` broadcasts with monotonic `seq` numbers (`heartbeat` returns `heartbeat_ack`). `sync` accepts `since_rev` and optional `since_seq` for reconnect catch-up over the retained event log.
- When `--project DIR` is supplied, pushes persist through `WAL -> TOML -> jj`; stale pushes on disjoint semantic keys auto-merge into a 2-parent `jj` commit, while true conflicts are parked on a sibling `jj` bookmark (`conflict/<client>-r<base>-<seq>`), answered with `merge_required` to the author, and broadcast as `conflict_notice` to subscribed peers so live edits are never silently discarded.

### `web`

Run the loopback HTTP/1.1 static web workbench server (defaults to `127.0.0.1:8080`) plus the loopback-only `/workbench/ws` binary stream endpoint.

```text
gndli web [--bind 127.0.0.1:8080] [--static-dir crates/gndli-web/web] [--wasm PATH]
          [--isa-dir DIR] [--isa-cache-dir DIR] [--kernels-dir DIR]
          [--allow-non-loopback[=BOOL]] [--no-decompile[=BOOL]] [--secure[=BOOL]] [--json]
```

- **Hardening:** non-loopback binds require `--allow-non-loopback` (forbidden under `--secure`); `--static-dir`/`--wasm`/`--isa-dir` symlinks are rejected under `--secure`, and static files are opened with `O_NOFOLLOW`. All responses emit strict `CSP` (`default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'`, supporting the ES-module Web Worker and `WebAssembly.compile` without `'unsafe-eval'`), `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `CORP: same-origin`, `COOP: same-origin`, `COEP: require-corp`, and `X-Content-Type-Options: nosniff`. Loopback listeners validate the HTTP `Host` header against `localhost`/`127.0.0.1`/`[::1]` to block DNS rebinding, and percent-encoded slashes (`%2f`) are rejected with `403`. `--no-decompile` is exposed via `/gndli-config.json` and `X-Gndli-Decompile: forbidden`.
- **Compression & caching:** compressible assets (`.wasm`, `.js`, `.mjs`, `.css`, `.html`, `.htm`, `.gisa`, `.json`, `.svg`, `.txt`) return deterministic `Content-Encoding: gzip` when `Accept-Encoding` allows `gzip`, backed by a bounded in-memory `BTreeMap` cache (`128 MiB`) keyed by canonical path, mtime, and byte length. Static, `/gndli_web.wasm`, `/isa/*`, and `/kernels/*` responses emit strong BLAKE3 `ETag` headers, `If-None-Match` -> `304 Not Modified`, `Vary: Accept-Encoding`, and `Cache-Control: public, max-age=0, must-revalidate` (`/gndli-config.json` retains `Cache-Control: no-store`).
- **ISA & kernel catalogs:** `--isa-dir DIR` (or `GONDELI_GHIDRA_SLA_DIR` / `GONDELI_SLEIGH_DIR` when omitted outside `--secure`) serves `GET /isa/index.json` (`[{ language_id, filename, arch, bits, endian, size_bytes, etag? }]`) and `GET /isa/<safe_filename>` (strict `[A-Za-z0-9._-]`, no `..`/`/`/`\`/leading `.`/symlinks) from prebuilt `.gisa` files (v3, with read-only legacy v2 compatibility) or lazy `.gisa` v3 exports (with `hot_isa`) cached in `--isa-cache-dir` (or a private temporary directory cleaned up on exit; lazy export is rejected with `403` under `--secure`). `--kernels-dir DIR` is opt-in only, strictly forbidden under `--secure`, scoped non-recursively to a single symlink-checked directory, and serves `GET /kernels/index.json` and `GET /kernels/<safe_name>`.
- `/workbench/ws` uses a dedicated WebSocket connection pool isolated from HTTP requests, accepts RFC 6455 upgrades strictly on loopback listeners from loopback peers (preserving any buffered bytes past `\r\n\r\n`, rejecting non-loopback `Origin` headers, and returning `403 Forbidden` under `--secure`), enforces inbound rate limits and per-subscriber outbound byte caps (`32 MiB`), advertises `["GDFB","GDAU","GDIN","GDKB","GDPT","GDTX"]`, streams little-endian `GDFB` (RGBA framebuffer, `12 B` header + `<= 16 MiB`), `GDAU` (48 kHz interleaved `i16` PCM audio, `12 B` header + `<= 262,144` samples), and bidirectional `GDTX` (serial console, `12 B` header + `<= 64 KiB`), and receives `GDIN` (`12 B` gamepad), `GDKB` (`12 B` Linux evdev keyboard), and `GDPT` (`16 B` pointer/tablet) packets (inbound frames capped at `12 B + 64 KiB`).

### `debug`

Run deterministic crash root-cause analysis (`debug rca`).

```text
gndli debug rca <binary> [--crash-addr HEX] [--entry HEX] [--max-insns N]
                [--sleigh-dir DIR] [--cache DIR] [--secure[=BOOL]] [--json]
```

### `spec`

Validate a declarative `SpecModel` JSON via `SpecSynthAgent` (with `frozen = true` base checks and `T2`–`T5` oracle tiers), verify forward-only frozen-base compatibility, render `.slaspec` text, install a local SLEIGH specification directory offline (`spec install`), or install BusyBox-style `gndli-*` multi-call links/copies (`spec install-bins`; both install commands are forbidden under `--secure`).

```text
gndli spec <validate|check-frozen|render> <model.json> [--probe PROBE.json]
           [--base BASE.json] [-o|--out PATH] [--secure[=BOOL]] [--json]
gndli spec install <src-dir> [--dest DIR] [--expected-blake3 HEX] [--json]
gndli spec fetch <bundle-or-dir> [--dest DIR] [--expected-blake3 HEX] [--manifest FILE] [--verify-only[=BOOL]] [--secure[=BOOL]] [--json]
gndli spec fetch --remote <family|all> [--dest DIR] [--secure[=BOOL]] [--json]
gndli spec install-bins [--dest DIR] [--mode symlink|hardlink|copy] [--force[=BOOL]] [--dry-run[=BOOL]] [--json]
```

- `spec install` defaults `--dest` to `$XDG_DATA_HOME/gndli/specs` (or `$HOME/.local/share/gndli/specs`), rejects symlinks/non-regular files and installing into `<src-dir>` or a subdirectory of it, checks `--expected-blake3` before writing any file, and verifies each copied file's BLAKE3 digest after atomic copy.
- `spec fetch --remote <family|all>` downloads missing files for a Ghidra `12.2` processor family (or all `38` cataloged families) using the compiled-in BLAKE3 catalog (overridable via `GONDELI_SPEC_BASE_URL`), verifying exact byte length and BLAKE3 digest in memory before atomic write into `--dest` (default `$XDG_DATA_HOME/gndli/specs` or `$HOME/.local/share/gndli/specs`). Disabled under `--secure` and `GONDELI_OFFLINE=1`; cannot be combined with a positional `<bundle-or-dir>`, `--expected-blake3`, `--manifest`, or `--verify-only`.
- `spec install-bins` defaults `--dest` to the directory containing the running `gndli` binary, validates non-symlink ancestors, atomically replaces links via temporary sibling + `rename`, and supports `--dry-run` / `--json` reporting.

### `objdump`

Drop-in GNU `objdump`-compatible inspector supporting short-flag clustering (`-dC`, `-dr`, `-dCw`, `-fh`, `-xC`, `-j.text`, `-Mintel`), `-d`/`--disassemble`, `-D`/`--disassemble-all`, `--disassemble=<sym>`, repeatable `-j <sec>`/`--section=<sec>`, `-s`/`--full-contents`, `-p`/`--private-headers` (ELF `PT_*`/`DT_*`, PE optional header + data directories, Mach-O `LC_*`; included in `-x`/`--all-headers`), `-f`/`--file-headers`, `-h`/`--section-headers`/`--headers`, `-t`/`--syms`, `-T`/`--dynamic-syms`, `-r`/`--reloc` (inline under instructions when combined with `-d`/`-D`), `-C`/`--demangle`, `-S`/`--source` (interleaves DWARF source lines; any decompiled-source fallback is strictly gated on `DecompilePolicy::Allowed` and disabled under `--no-decompile`), `-z`/`--disassemble-zeroes`, `--no-show-raw-insn`, `-w`/`--wide`, `--prefix-addresses`, `-M intel|att|sleigh`, `<sym+off>` branch-target annotations, `-b binary -m <arch> --adjust-vma=<hex>`, `--start-address`, `--stop-address`, `--max-insns`, `--rust`, and multi-file positional inputs (note: `-h` selects section headers; use `--help` for usage).

```text
gndli objdump [-d|-D|--disassemble[=SYM]] [-f|--file-headers] [-h|--section-headers|--headers]
              [-p|--private-headers] [-s|--full-contents] [-t|--syms] [-T|--dynamic-syms]
              [-r|--reloc] [-C|--demangle] [-S|--source] [-x|--all-headers]
              [-w|--wide] [-z|--disassemble-zeroes] [--no-show-raw-insn] [--prefix-addresses]
              [-j SEC|--section=SEC]... [-M intel|att|sleigh]
              [-b binary -m ARCH] [--adjust-vma=HEX] [--start-address HEX] [--stop-address HEX]
              [--max-insns|--count N] [--rust]
              [--sleigh-dir DIR] [--cache DIR] [--no-decompile[=BOOL]] [--secure[=BOOL]] <binary>...
```

### `run`

Execute static or dynamically linked (`PT_INTERP` / `ld.so`) Linux ELF binaries (VM-less across Linux, macOS, Windows, and WebAssembly), Windows PE32/PE32+ executables, or macOS Mach-O binaries in user-mode emulation with streaming stdio, guest exit-code forwarding, bounded in-memory CoW VFS (`--rootfs`), mock/host networking (`--net`), Safe Mode (`--secure` / `--secure-os`), sanitizers, taint, and sandboxed Lua hooks.

```text
Usage: gndli run <binary> [--os auto|linux|windows|macos] [--rootfs TAR|TAR.GZ]
         [--net none|mock|host] [--sysroot DIR | --rw-sysroot DIR] [--host-fs[=BOOL]]
         [--env KEY=VAL]... [--clear-env[=BOOL]] [--deterministic[=BOOL]] [--jit[=BOOL]]
         [--max-steps N] [--max-insns N] [--timeout-ms MS] [--max-ram-mb MB]
         [--max-vfs-mb MB] [--max-fds N] [--max-procs N] [--max-output-bytes N]
         [--lua FILE | --lua-script FILE|INLINE] [--lua-fuel N] [--lua-memfs]
         [--asan] [--sanitize MODE[,MODE...]] [--taint] [--trace] [--dump-syscalls]
         [--strace[=raw|decode|summary]] [--trace-blocks] [--dump-blocks] [--drcov PATH]
         [--jit-stats] [--jit-debug] [--ubsan-align] [--ubsan-trap]
         [--sleigh-dir DIR] [--cache DIR] [--secure] [--secure-os] [--json]
         [-- <guest-args>...]
```

- **Safe Mode (`--secure` / `--secure-os`)**: enforces pure Tier-0 interpreter execution (`--jit` denied, zero RWX), zero host writes (`--host-fs`/`--sysroot`/`--rw-sysroot`/`--drcov`/`--lua-dir` denied; `--rootfs <tar|tar.gz>` mounted into a bounded in-memory CoW VFS rejecting tar-slip `..`, absolute paths, symlink escapes, and tar bombs), zero host network (`--net host` denied; `--net none` default, `--net mock` permitted), scrubbed host env (`--clear-env` forced ON), hard default resource caps (`max_steps=50M`, `timeout_ms=30000`, `max_ram_mb=256`, `max_vfs_mb=64`, `max_fds=128`, `max_procs=16`, `max_output_bytes=16 MiB`), and full sandboxed Lua hooking (`LuaSandbox::secure()`) + sanitizers + syscall tracing.

### `rewrite`

Instrument a little-endian ELF64 (`x86_64` or `aarch64`) binary by appending an executable `PT_LOAD` trampoline segment and detouring specified function prologues (`LEN >= 5` on `x86_64`; `LEN >= 16` and 4-byte aligned on `aarch64`) through stack-canary, return-address guard, custom machine-code, or pass-through stubs.

```text
Usage: gndli rewrite <input.elf> (--out <output.elf> | --dry-run) --hook <VA:LEN[:STUB]>... [--secure] [--json]
  --hook SPEC   Detour hook (repeatable): VA is hex, LEN is displaced prologue byte length
                STUB: none | canary=HEX | ret-guard=LOW..HIGH | hex=BYTES
  --out PATH    Destination path for the verified rewritten ELF64 (denied under --secure)
  --dry-run     Plan trampolines in memory without writing to disk
```


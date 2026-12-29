# Debugging & Reverse Debugging

Both `gndli emu` (user-mode) and `gndli sys` (full-system) include a built-in GDB Remote Serial Protocol (RSP) server. Combined with time-travel recording (`--record-ttd`) and synthetic DWARF generation (`--gdb-source`), you can debug stripped binaries backwards in time at both assembly and decompiled-C granularity using standard `gdb` or `gdb-multiarch`.

## Attaching GDB

Start any user-mode binary or full-system board with `--gdb HOST:PORT`:

```bash
# User-mode ELF paused at entry waiting for GDB
gndli emu ./target.elf --gdb 127.0.0.1:1234

# Full-system AArch64 board waiting for GDB
gndli sys aarch64_virt --image ./fw.bin --gdb 127.0.0.1:1234
```

Connect from another terminal:

```bash
gdb-multiarch -q ./target.elf \
  -ex "target remote 127.0.0.1:1234"
```

Gondeli serves the architecture's `target.xml` register description automatically, so `info registers`, hardware breakpoints (`hbreak`), and read/write watchpoints (`watch`, `rwatch`, `awatch`) work without manual architecture setup even on raw firmware blobs.

## Reverse Debugging (Time-Travel Debugging)

Pass `--record-ttd` alongside `--gdb` to record periodic Copy-on-Write CPU and memory checkpoints together with non-deterministic inputs (`RDTSC`, entropy reads, and MMIO reads). That enables GDB's standard reverse-execution commands:

| GDB Command | Shortcut | Action |
| --- | --- | --- |
| `reverse-stepi` | `rsi` | Step backwards by one machine instruction |
| `reverse-step` | `rs` | Step backwards by one source line (into calls) |
| `reverse-nexti` | `rni` | Step backwards over a call instruction |
| `reverse-next` | `rn` | Step backwards by one source line (over calls) |
| `reverse-continue` | `rc` | Run backwards until the most recent breakpoint or watchpoint hit |
| `reverse-finish` | — | Rewind to right before the current function was called |

### Walkthrough: Root-Causing Memory Corruption Backwards

Suppose a stripped binary crashes on a corrupted function pointer or heap header:

1. Start the target under TTD and GDB (optionally generating decompiled C line tables with `--gdb-source`):

   ```bash
   gndli emu ./buggy.elf --record-ttd --gdb 127.0.0.1:1234 --gdb-source ./dbg
   ```

2. Attach GDB, load the generated symbol/line sidecars, and run forward until the crash:

   ```sh
   (gdb) target remote 127.0.0.1:1234
   (gdb) source ./dbg/load.gdb
   (gdb) continue
   Program received signal SIGSEGV, Segmentation fault.
   0x000000000040138c in dispatch_request () at ./dbg/0000000000401340_sub_401340.c:19
   ```

3. Inspect which pointer or slot holds the bogus value (say `0x7fffffffedf8` holds `0x4141414141414141`), place a write watchpoint on that address, and run **`reverse-continue`**:

   ```sh
   (gdb) x/gx 0x7fffffffedf8
   0x7fffffffedf8: 0x4141414141414141
   (gdb) watch *(uint64_t *)0x7fffffffedf8
   Hardware watchpoint 1: *(uint64_t *)0x7fffffffedf8
   (gdb) reverse-continue
   Continuing.
   Hardware watchpoint 1: *(uint64_t *)0x7fffffffedf8

   Old value = 0x4141414141414141
   New value = 0x0000000000401190
   0x00000000004012a4 in copy_header () at ./dbg/0000000000401260_sub_401260.c:14
   ```

4. Gondeli rewinds to the nearest CoW checkpoint and replays deterministically to stop right on the instruction that overwrote `0x7fffffffedf8`, with registers, stack, and memory restored to that exact moment.

## Source-Level C Debugging on Stripped Binaries

Stripped binaries normally force you to debug purely in assembly. Gondeli bridges its decompiler directly into GDB in two ways:

### 1. Synthetic DWARF Sidecars (`--gdb-source DIR`)

Passing `--gdb-source ./dbg` decompiles executable functions in the target and writes three artifacts into `./dbg`:

- `<addr>_<name>.c` — the decompiled ISO C11 source file for each function.
- `<addr>_<name>.debug.elf` — a lightweight ELF sidecar containing `.symtab` and DWARF v4 `.debug_line` mappings tying every machine instruction address back to its decompiled C file and line number.
- `load.gdb` — a GDB script containing `add-symbol-file` commands with the exact `.text` load addresses.

Running `source ./dbg/load.gdb` inside GDB turns on `list`, `tui enable`, `backtrace` function names, `break <file>:<line>`, `next`, and `reverse-next` over the decompiled C code without modifying the binary under test.

### 2. Live On-Demand Decompilation (`monitor decomp`)

Even without `--gdb-source`, you can decompile any function by address or symbol name directly from the GDB prompt via `monitor`:

```sh
(gdb) monitor help
monitor commands:
  help                Show available monitor commands
  info                Show GDB server and target status
  ttd                 Show time-travel debugging cursor
  decomp <addr|name>  Decompile the function at addr or symbol name

(gdb) monitor ttd
ttd: attached (chip 0)
cursor: q0/v0/i14820
min_cursor: q0/v0/i0

(gdb) monitor decomp 0x401260
```

> Note: Both `--gdb-source` and `monitor decomp` respect `--no-decompile` and are disabled when running in dynamic-only mode. `--gdb` TCP listeners are also disabled under `--secure`.

## Scripted Time-Travel in Python

For automated root-cause analysis without GDB, the Python SDK exposes multi-chip time-travel recording (`MachineTtd`) and quantum-level world rewind (`World.reverse_quantum`):

```python
from gndli import Machine, Perm

with Machine.from_board("riscv64_virt") as m:
    c0 = m.chip(0)
    c0.mem_write(0x8000_0000, firmware_bytes)
    c0.pc = 0x8000_0000

    with m.ttd_start() as ttd:
        ttd.record(max_quanta=100)
        status = ttd.info()
        # Seek backwards or forwards to any virtual timestamp (picoseconds)
        ttd.seek(target_ps=status["current_ps"] // 2)
```

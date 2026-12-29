# GDB & Time-Travel Reverse Debugging

Both `gndli emu` (user-mode) and `gndli sys` (full-system) include a built-in GDB Remote Serial Protocol (RSP) server. Paired with deterministic time-travel recording (`--record-ttd`), you can debug stripped binaries and raw firmware backwards in time with standard `gdb` or `gdb-multiarch`—including under `--no-decompile`.

## Attaching GDB

Start a user-mode binary or full-system board with `--gdb HOST:PORT`:

```bash
# User-mode ELF paused at entry waiting for GDB (works under --no-decompile)
gndli emu --no-decompile ./target.elf --gdb 127.0.0.1:1234

# Full-system AArch64 board waiting for GDB
gndli sys --no-decompile aarch64_virt --image ./fw.bin --gdb 127.0.0.1:1234
```

Connect from another terminal:

```bash
gdb-multiarch -q ./target.elf \
  -ex "target remote 127.0.0.1:1234"
```

Gondeli serves the architecture's `target.xml` register description automatically, so `info registers`, hardware breakpoints (`hbreak`), and read/write watchpoints (`watch`, `rwatch`, `awatch`) work without manual target setup even on raw firmware blobs.

## Time-Travel Recording (`--record-ttd`)

Pass `--record-ttd` alongside `--gdb` to capture periodic Copy-on-Write CPU and memory checkpoints plus non-deterministic inputs (`RDTSC`, entropy reads, and MMIO reads). Standard GDB reverse-execution commands work directly on top of the recording:

| GDB Command | Shortcut | Action |
| --- | --- | --- |
| `reverse-stepi` | `rsi` | Step backwards by one machine instruction |
| `reverse-step` | `rs` | Step backwards by one source line (into calls) |
| `reverse-nexti` | `rni` | Step backwards over a call instruction |
| `reverse-next` | `rn` | Step backwards by one source line (over calls) |
| `reverse-continue` | `rc` | Run backwards until the most recent breakpoint or watchpoint hit |
| `reverse-finish` | — | Rewind to right before the current function was called |

### Walkthrough: Root-Causing Memory Corruption Backwards

Suppose a stripped binary crashes on a corrupted function pointer or heap header (no decompilation required):

1. Start the target under TTD and GDB:

   ```bash
   gndli emu --no-decompile ./buggy.elf --record-ttd --gdb 127.0.0.1:1234
   ```

2. Attach GDB and run forward until the fault:

   ```sh
   (gdb) target remote 127.0.0.1:1234
   (gdb) continue
   Program received signal SIGSEGV, Segmentation fault.
   0x000000000040138c in ?? ()
   ```

3. Inspect the corrupted pointer slot (say `0x7fffffffedf8` contains `0x4141414141414141`), place a hardware write watchpoint on it, and run **`reverse-continue`**:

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
   0x00000000004012a4 in ?? ()
   (gdb) x/4i $pc-8
   ```

4. Gondeli rewinds to the nearest CoW checkpoint and replays deterministically to stop on the exact instruction that overwrote `0x7fffffffedf8`, with registers, stack, and memory restored to that point.

Check the active TTD cursor at any time using `monitor`:

```sh
(gdb) monitor ttd
ttd: attached (chip 0)
cursor: q0/v0/i14820
min_cursor: q0/v0/i0
```

## Scripted Time-Travel in Python (`MachineTtd` & `World.reverse_quantum`)

For automated root-cause analysis without GDB, the Python SDK exposes multi-chip recording and timestamp seeking via `Machine.start_ttd()` (`MachineTtd`) and quantum-level rewind on multi-machine clusters via `World.reverse_quantum(count)`:

```python
from gndli import Machine, World

# Multi-chip machine TTD recording and picosecond seek
with Machine.from_board("riscv64_virt") as m:
    c0 = m.chip(0)
    c0.write_ram(0x8000_0000, firmware_bytes)
    c0.pc = 0x8000_0000

    with m.start_ttd(checkpoint_interval=1) as ttd:
        ttd.record(max_quanta=100)
        status = ttd.info()
        # Seek backwards or forwards to any recorded virtual timestamp (picoseconds)
        ttd.seek(status["current_time_ps"] // 2)

# Multi-machine WorldRuntime reverse-quantum stepping
with World.from_spec({"quantum_ps": 1000, "stopped": False}) as world:
    world.run_quanta(10)
    world.reverse_quantum(3)
```

## Optional Source-Level Debugging (When Decompilation Is Allowed)

When `--no-decompile` is **not** set, Gondeli can optionally attach decompiled C source lines and on-demand function decompilation to GDB:

### 1. Synthetic DWARF Sidecars (`--gdb-source DIR`)

Passing `--gdb-source ./dbg` writes three artifacts per executable function without modifying the binary under test:

- `<addr>_<name>.c` — decompiled ISO C11 source file.
- `<addr>_<name>.debug.elf` — ELF sidecar containing `.symtab` and DWARF v4 `.debug_line` mappings from machine addresses back to C lines.
- `load.gdb` — GDB script issuing `add-symbol-file` commands at the exact `.text` load addresses.

```bash
gndli emu ./buggy.elf --record-ttd --gdb 127.0.0.1:1234 --gdb-source ./dbg
```

Run `source ./dbg/load.gdb` inside GDB to enable `list`, `tui enable`, `break <file>:<line>`, `next`, and `reverse-next` over the generated C lines.

### 2. Live On-Demand Decompilation (`monitor decomp`)

From the GDB prompt, invoke `monitor decomp <addr|name>` to inspect a single function on demand:

```sh
(gdb) monitor help
monitor commands:
  help                Show available monitor commands
  info                Show GDB server and target status
  ttd                 Show time-travel debugging cursor
  decomp <addr|name>  Decompile the function at addr or symbol name

(gdb) monitor decomp 0x401260
```

> Note: Both `--gdb-source` and `monitor decomp` are strictly gated on `DecompilePolicy::Allowed` and rejected under `--no-decompile`. `--gdb` TCP listeners are disabled under `--secure`.

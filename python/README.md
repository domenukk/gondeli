# `gndli` Python Bindings

Zero-dependency Python 3.10+ `ctypes` bindings for `libgndli_ffi` (`MIT OR Apache-2.0`), shipping with a PEP 561 `py.typed` marker.

## Build the Native Library

From the repository root:

```bash
cargo build --release -p gndli-ffi
```

The package automatically searches `GNDLI_FFI_LIB`, `$CARGO_TARGET_DIR/{release,debug}`, and `target/{release,debug}` for `libgndli_ffi.so` / `libgndli_ffi.dylib` / `gndli_ffi.dll`.

For ISA-backed calls (disassembly, decompilation, emulation, full-system boards), set `GONDELI_SLEIGH_DIR` (or `GONDELI_GHIDRA_SLA_DIR`) to an upstream Ghidra `Ghidra/Processors` directory, or pass `sleigh_dir=` explicitly.

## Quickstart

Add `python/` to `PYTHONPATH` (or install in editable mode from `python/`):

```python
from gndli import (
    Emulator,
    Machine,
    Perm,
    Session,
    World,
    WorldSnapshot,
    __version__,
    assemble,
    check_no_rwx,
)

assert __version__ == "0.1.0.dev0"

# 1. Static analysis, type import, loader planning, and MCP v2 tool calls
with Session() as sess:
    raw = bytes([0x55, 0x48, 0x89, 0xE5, 0xB8, 0x2A, 0x00, 0x00, 0x00, 0x5D, 0xC3])
    sess.load_bytes(raw, {"arch": "x86_64", "endian": "little", "base": 0x1000, "auto_isa": False})
    sess.set_symbol(0x1000, "answer")
    sess.import_types(header="typedef struct Pair { int a; int b; } Pair;")
    plan = sess.loader_plan()
    info = sess.call_mcp("project", {"action": "info"})

# 2. Standalone JIT emulator with MiniAssembler and dirty-page CoW restore
with Emulator("x86_64") as emu:
    emu.mem_map(0x10000, 0x4000, Perm.RWX)
    emu.mem_write(0x10000, assemble("x86_64", "mov eax, 42; hlt", addr=0x10000))
    emu.pc = 0x10000
    emu.begin_dirty_log()
    emu.set_jit(True)
    emu.run(100)
    assert emu.reg_read("RAX") == 42
    assert check_no_rwx() == 0
    emu.restore_dirty(keep_active=False)

# 3. Multi-chip full-system emulation with scoped single-core reset
with Machine() as m:
    c0 = m.add_chip(0, "ap", "x86_64")
    c0.map_ram(0x10000, 0x2000, Perm.RWX)
    m.reset_chip(
        0,
        entry_pc=0x10000,
        clear_registers=True,
        reset_peripherals=False,
        init_regs={"RAX": 7},
    )
    assert c0.pc == 0x10000 and c0.reg_read("RAX") == 7

# 4. Multi-machine WorldRuntime
with World.from_spec({"quantum_ps": 1000, "stopped": False}) as world:
    status = world.status()
    world.step_world(1)
    world.run_quanta(2)
    with world.snapshot() as snap:
        blob = snap.to_bytes()
    with WorldSnapshot.from_bytes(blob) as loaded:
        world.restore(loaded)
```

## Public API Summary

- `Session`: binary loading (`load_bytes`, `load_isa_gisa`), policy (`set_no_decompile`, `set_sandbox_mode`), inspection (`project_info`, `list_functions`, `for_each_function`, `disasm`, `format_ir`, `decompile`), queries (`run_gndql`, `cwe_scan`), diff/migration (`diff_bsim`, `apply_migration`), user-mode runs (`emu_run`), type imports (`import_types`), `loader_plan`, and MCP v2 (`mcp_dispatch`, `call_mcp`).
- `Emulator` / `EmuSnapshot`: `mem_map`/`mem_unmap`/`mem_protect`/`mem_read`/`mem_write`, `reg_read`/`reg_write`, `pc`, `set_jit`, `step`/`run`, `jit_stats`, breakpoints, ISA-tagged `snapshot`/`restore`, `begin_dirty_log`/`restore_dirty` (automatically flushes JIT + decode cache when any restored/evicted page held compiled code), hooks (`hook_code`, `hook_mem`, `hook_syscall`, `hook_userop`), sanitizers, taint, and `load_elf`.
- `Machine` / `Chip` / `MachineSnapshot` / `MachineTtd`: `Machine.from_board(...)`, `add_chip`, `reset_chip(...)` / `Chip.reset(...)`, custom Python MMIO peripherals (`add_mmio`), `run_quanta`, `snapshot`/`restore`, and deterministic `start_ttd`.
- `World` / `WorldSnapshot` / `WorldSubSnapshot` (`WorldMachineSnapshot`, `WorldClusterSnapshot`, `WorldChipSnapshot`): `World(quantum_ps=...)`, `World.from_spec(spec, sleigh_dir=..., cache_dir=...)` / `World.from_spec_json(...)`, `status()`, `start()`/`stop()`/`is_stopped()`/`reset()`, `run_quanta(max_quanta)`, `step_world(quanta=1)`, `step_machine(machine, quanta=1)`, `step_chip(machine, chip_id, insns=1)`, `pause_machine`/`resume_machine`, `pause_cluster`/`resume_cluster`, `pause_chip`/`resume_chip`, `set_link_profile(switch_name, port, profile)`, `serial_write`/`serial_drain`, authenticated portable `snapshot()`/`restore(snap)` (`WorldSnapshot.to_bytes()` / `WorldSnapshot.from_bytes(data)`), and world-bound sub-snapshots (`snapshot_machine`/`restore_machine`, `snapshot_cluster`/`restore_cluster`, `snapshot_chip`/`restore_chip`).
- Utilities: `__version__`, `assemble(arch, insn, addr=0)`, `abi_version()`, `library_version()`, `check_no_rwx()`, `load_library()`, `GndliError`, `GndliStatus`, `GNDLI_ABI_VERSION`, `GNDLI_MAX_FFI_BYTES`, `MAX_LOADER_PLAN_RAW_BYTES`, `Perm`, `SandboxMode`, `SyscallAction`, `SyscallKind`, `TaintMode`.

## Running Tests

```bash
CARGO_TARGET_DIR=target python3 -B -m unittest discover -s python/tests -v
```

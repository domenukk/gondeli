# `gndli` Python SDK

Zero-dependency Python 3.10+ `ctypes` bindings for `libgndli_ffi` (`MIT OR Apache-2.0`), with full PEP 561 type annotations (`py.typed`).

## Setup

Build the shared library from the repository root:

```bash
cargo build --release -p gndli-ffi
```

The package automatically locates `libgndli_ffi` from `GNDLI_FFI_LIB`, `$CARGO_TARGET_DIR/{release,debug}`, or `target/{release,debug}`. Tier-1 architectures (x86, x86-64, AArch64, ARMv7/v8, RISC-V 32/64, MIPS 32/64) are compiled into `libgndli_ffi`; for other Ghidra processors, set `GONDELI_SLEIGH_DIR` or pass `sleigh_dir=` explicitly.

## Quickstart

Add `python/` to `PYTHONPATH` (or `pip install -e python`):

```python
from gndli import (
    Assembler,
    Disassembler,
    Emulator,
    Machine,
    Perm,
    Session,
    World,
    WorldSnapshot,
    __version__,
    check_no_rwx,
)

assert __version__ == "0.1.0.dev0"

# 1. Capstone-style disassembly and Keystone-style assembly
with Assembler("x86_64") as ks, Disassembler("x86_64", detail=True) as cs:
    code, count = ks.asm("mov eax, 42; ret", addr=0x1000)
    insns = cs.disasm(code, addr=0x1000)
    assert count == 2 and insns[0].mnemonic.lower() == "mov"

# 2. Static analysis, type import, byte-pattern search, and MCP tool calls
with Session() as sess:
    raw = bytes([0x55, 0x48, 0x89, 0xE5, 0xB8, 0x2A, 0x00, 0x00, 0x00, 0x5D, 0xC3])
    sess.load_bytes(raw, {"arch": "x86_64", "endian": "little", "base": 0x1000, "auto_isa": False})
    sess.set_symbol(0x1000, "answer")
    sess.import_types(header="typedef struct Pair { int a; int b; } Pair;")
    hits = sess.pattern_scan("48 89 ?? b8")
    info = sess.call_mcp("project", {"action": "info"})
    assert len(hits["matches"]) == 1

# 3. Standalone W^X JIT emulator with fast dirty-page restore
with Emulator("x86_64") as emu:
    emu.mem_map(0x10000, 0x4000, Perm.RWX)
    code, _ = Assembler("x86_64").asm("mov eax, 42; hlt", addr=0x10000)
    emu.mem_write(0x10000, code)
    emu.pc = 0x10000
    emu.begin_dirty_log()
    emu.set_jit(True)
    emu.run(100)
    assert emu.reg_read("RAX") == 42 and check_no_rwx() == 0
    emu.restore_dirty(keep_active=False)

# 4. Multi-chip machine and multi-machine WorldRuntime
with Machine() as m:
    c0 = m.add_chip(0, "ap", "x86_64")
    c0.map_ram(0x10000, 0x2000, Perm.RWX)
    m.reset_chip(0, entry_pc=0x10000, clear_registers=True, init_regs={"RAX": 7})
    assert c0.reg_read("RAX") == 7

with World.from_spec({"quantum_ps": 1000, "stopped": False}) as world:
    world.run_quanta(2)
    with world.snapshot() as snap:
        blob = snap.to_bytes()
    with WorldSnapshot.from_bytes(blob) as loaded:
        world.restore(loaded)
```

## Main Classes

- **`Disassembler` / `Insn` / `disasm_bytes`:** Raw-byte disassembly with syntax selection (`sleigh`, `intel`, `att`), mode switching (`ARM`/`THUMB`, 16/32/64-bit), `skip_data`, P-Code emission, and structured instruction details (groups, branch targets, explicit/implicit registers read and written).
- **`Assembler` / `assemble`:** Two-pass assembly with labels, local numeric labels, expressions, data/alignment directives, fast native encoders for major ISAs, and SLEIGH-backed inverse assembly with decode verification for 137+ architectures.
- **`Session`:** Project loading, C header and `.gdt` type-archive import, disassembly, Mid-IR, C11/Rust decompilation, masked byte-pattern scanning (`pattern_scan`), `GNDQL` and CWE scans, `BinDiff`/`BSim` diffing and annotation migration, user-mode runs, `--no-decompile` and sandbox controls, and direct MCP tool dispatch.
- **`Emulator` / `EmuSnapshot`:** Memory mapping and permissions, register access, Tier-0 and W^X JIT execution, breakpoints, code/memory/syscall/`CALLOTHER` hooks, sanitizers, shadow taint, full CoW snapshots, and sub-microsecond dirty-page restore.
- **`Machine` / `Chip` / `MachineSnapshot` / `MachineTtd`:** Board presets, Linux kernel boot (`boot_linux`), custom Python MMIO peripherals (`add_mmio`), core introspection, `kmemleak` scans, snapshots, and time-travel debugging.
- **`World` / `WorldSnapshot` / `WorldSubSnapshot`:** Multi-machine and shared-RAM cluster orchestration, virtual network link fault profiles, serial I/O, portable snapshots across 5 granularities, and reverse-quantum time travel.

## Running Tests

```bash
python3 -B -m unittest discover -s python/tests -v
```

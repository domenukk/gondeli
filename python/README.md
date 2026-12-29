# `gndli` Python SDK

Zero-dependency Python 3.10+ `ctypes` bindings for `libgndli_ffi` (`MIT OR Apache-2.0`), with full PEP 561 type annotations (`py.typed`). Drive user-mode W^X JIT emulation, sanitizers, taint, multi-chip full-system boards, time-travel debugging, multi-machine worlds, MCP tools, and disassembly/assembly from Python.

## Setup

Build the shared library from the repository root:

```bash
cargo build --release -p gndli-ffi
```

The package locates `libgndli_ffi` automatically from `GNDLI_FFI_LIB`, `$CARGO_TARGET_DIR/{release,debug}`, or `target/{release,debug}`. Thirteen Tier-1 architectures (x86, x86-64, AArch64, ARMv7/v8, RISC-V 32/64, MIPS 32/64) are compiled into `libgndli_ffi`; for other Ghidra 12.2 processors, pre-fetch into the user spec store (`gndli spec fetch --remote <family|all>`), set `GONDELI_SLEIGH_DIR`, or pass `sleigh_dir=` explicitly.

## Quickstart

Add `python/` to `PYTHONPATH` (or run `pip install -e python`):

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

# 1. Standalone W^X JIT emulator with fast dirty-page restore
with Emulator("x86_64") as emu:
    emu.mem_map(0x10000, 0x4000, Perm.RWX)
    emu.mem_write(0x10000, bytes([0xB8, 0x2A, 0x00, 0x00, 0x00, 0xF4]))  # mov eax, 42; hlt
    emu.pc = 0x10000
    emu.begin_dirty_log()
    emu.set_jit(True)
    emu.run(100)
    assert emu.reg_read("RAX") == 42 and check_no_rwx() == 0
    emu.restore_dirty(keep_active=False)

# 2. Multi-chip full-system machine and time-travel debugging (MachineTtd)
with Machine() as m:
    c0 = m.add_chip(0, "ap", "x86_64")
    c0.map_ram(0x10000, 0x2000, Perm.RWX)
    c0.write_ram(0x10000, bytes([0x48, 0xFF, 0xC1, 0xEB, 0xFB]))  # inc rcx; jmp -3
    m.reset_chip(0, entry_pc=0x10000, clear_registers=True, init_regs={"RAX": 7})
    with m.start_ttd(checkpoint_interval=1) as ttd:
        ttd.record(4)
        status = ttd.info()
        # Seek to a recorded quantum boundary (midpoint of 4 quanta)
        ttd.seek(status["current_time_ps"] // 2)

# 3. Multi-machine WorldRuntime with portable snapshots and reverse stepping
with World.from_spec({"quantum_ps": 1000, "stopped": False}) as world:
    world.run_quanta(2)
    world.reverse_quantum(1)
    with world.snapshot() as snap:
        blob = snap.to_bytes()
    with WorldSnapshot.from_bytes(blob) as loaded:
        world.restore(loaded)

# 4. ProgramDb session and direct MCP tool dispatch (supports --no-decompile policy)
with Session() as sess:
    raw = bytes([0x55, 0x48, 0x89, 0xE5, 0xB8, 0x2A, 0x00, 0x00, 0x00, 0x5D, 0xC3])
    sess.load_bytes(raw, {"arch": "x86_64", "endian": "little", "base": 0x1000, "auto_isa": False})
    sess.set_symbol(0x1000, "verify_frame_crc")
    sess.import_types(header="typedef struct Pair { int a; int b; } Pair;")
    hits = sess.pattern_scan("48 89 ?? b8")
    info = sess.call_mcp("project", {"action": "info"})
    assert len(hits["matches"]) == 1

# 5. Keystone-style assembly and Capstone-style disassembly
with Assembler("x86_64") as ks, Disassembler("x86_64", detail=True) as cs:
    code, count = ks.asm("mov eax, 42; ret", addr=0x1000)
    insns = cs.disasm(code, addr=0x1000)
    assert count == 2 and insns[0].mnemonic.lower() == "mov"
```

## Main Classes

- **`Emulator` / `EmuSnapshot`:** Memory mapping and permissions, register access, Tier-0 and W^X JIT execution, breakpoints, code/memory/syscall/`CALLOTHER` hooks, binary-only sanitizers (`set_sanitizers`), byte-exact shadow taint, full CoW snapshots, ELF loading (`load_elf`), and sub-microsecond dirty-page restore.
- **`Machine` / `Chip` / `MachineSnapshot` / `MachineTtd`:** Board presets (`from_board`), Linux kernel boot (`boot_linux`), custom Python MMIO peripherals (`add_mmio`), core introspection, `kmemleak` scans, snapshots, and deterministic time-travel recording and seek (`start_ttd`).
- **`World` / `WorldSnapshot` / `WorldSubSnapshot`:** Multi-machine and shared-RAM cluster orchestration, virtual network link fault profiles, serial I/O, portable snapshots across 5 granularities, and reverse-quantum time travel (`reverse_quantum`).
- **`Session`:** Project loading, C header and `.gdt` type-archive import, user-mode runs, `GNDQL` and CWE scans, `BinDiff`/`BSim` diffing and annotation migration, masked byte-pattern scanning (`pattern_scan`), disassembly, Mid-IR, optional C11/Rust decompilation, `--no-decompile` and sandbox controls, and direct MCP tool dispatch (`call_mcp`).
- **`Assembler` / `assemble`:** Two-pass assembly with labels, local numeric labels, expressions, data/alignment directives, native encoders for common ISAs, and SLEIGH-backed inverse assembly with decode verification for 137+ architectures.
- **`Disassembler` / `Insn` / `disasm_bytes`:** Raw-byte disassembly with syntax selection (`sleigh`, `intel`, `att`), mode switching (`ARM`/`THUMB`, 16/32/64-bit), `skip_data`, P-Code emission, and structured instruction details (groups, branch targets, explicit/implicit registers read and written).

## Running Tests

```bash
GNDLI_FFI_LIB="$PWD/target/release/libgndli_ffi.so" PYTHONPATH=python \
  python3 -B -m unittest discover -s python/tests -v
```

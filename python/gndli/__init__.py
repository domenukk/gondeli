# SPDX-License-Identifier: MIT OR Apache-2.0
"""Zero-dependency MIT/Apache-2.0 Python bindings for Gondeli (`libgndli_ffi`)."""

from __future__ import annotations

from ._ffi import (
    GNDLI_ABI_VERSION,
    GNDLI_MAX_FFI_BYTES,
    DisasmMode,
    GndliError,
    GndliStatus,
    SandboxMode,
    abi_version,
    assemble,
    check_no_rwx,
    get_global_sandbox_mode,
    library_version,
    load_library,
    pattern_scan_bytes,
    set_global_sandbox_mode,
)
from .asm import Assembler
from .disasm import Disassembler, Insn, disasm_bytes
from .emu import EmuSnapshot, Emulator, Perm, SyscallAction, SyscallKind, TaintMode
from .session import MAX_LOADER_PLAN_RAW_BYTES, Session
from .sys import Chip, Machine, MachineSnapshot, MachineTtd
from .world import (
    World,
    WorldChipSnapshot,
    WorldClusterSnapshot,
    WorldMachineSnapshot,
    WorldSnapshot,
    WorldSubSnapshot,
)

__version__ = "0.1.0.dev0"

__all__ = [
    "Assembler",
    "Chip",
    "DisasmMode",
    "Disassembler",
    "EmuSnapshot",
    "Emulator",
    "GNDLI_ABI_VERSION",
    "GNDLI_MAX_FFI_BYTES",
    "GndliError",
    "GndliStatus",
    "Insn",
    "MAX_LOADER_PLAN_RAW_BYTES",
    "Machine",
    "MachineSnapshot",
    "MachineTtd",
    "Perm",
    "SandboxMode",
    "Session",
    "SyscallAction",
    "SyscallKind",
    "TaintMode",
    "World",
    "WorldChipSnapshot",
    "WorldClusterSnapshot",
    "WorldMachineSnapshot",
    "WorldSnapshot",
    "WorldSubSnapshot",
    "__version__",
    "abi_version",
    "assemble",
    "check_no_rwx",
    "disasm_bytes",
    "get_global_sandbox_mode",
    "library_version",
    "load_library",
    "pattern_scan_bytes",
    "set_global_sandbox_mode",
]

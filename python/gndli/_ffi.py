# SPDX-License-Identifier: MIT OR Apache-2.0
"""Low-level stdlib `ctypes` loader and C11 ABI bindings for `libgndli_ffi`."""

from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
import weakref
from enum import IntEnum, IntFlag
from pathlib import Path
from typing import Any

GNDLI_ABI_VERSION = 1
GNDLI_MAX_FFI_BYTES = 256 * 1024 * 1024


class SandboxMode(IntEnum):
    """Execution sandbox mode (`GNDLI_SANDBOX_*`)."""

    STANDARD = 0
    SECURE = 1


class DisasmMode(IntFlag):
    """Decoder/assembler mode bitflags (`GNDLI_DISASM_MODE_*`)."""

    DEFAULT = 0
    ARM = 1 << 0
    THUMB = 1 << 1
    MODE16 = 1 << 2
    MODE32 = 1 << 3
    MODE64 = 1 << 4
    LITTLE_ENDIAN = 1 << 5
    BIG_ENDIAN = 1 << 6


class GndliStatus(IntEnum):
    """Status codes returned by `gndli-ffi` C11 entry points."""

    OK = 0
    INVALID_ARG = -1
    INVALID_HANDLE = -2
    NULL_POINTER = -3
    INVALID_UTF8 = -4
    TOO_LARGE = -5
    NOT_FOUND = -6
    PARSE_ERROR = -7
    RUNTIME_ERROR = -8
    POLICY_DENIED = -9
    PANIC = -99


class GndliError(RuntimeError):
    """Exception raised when a `gndli-ffi` call returns a non-zero status code."""

    def __init__(self, status: int, message: str) -> None:
        self.status = status
        try:
            self.status_enum: GndliStatus | None = GndliStatus(status)
        except ValueError:
            self.status_enum = None
        self.message = message
        label = self.status_enum.name if self.status_enum is not None else str(status)
        super().__init__(f"gndli {label} ({status}): {message}")


c_u8 = ctypes.c_uint8
c_u32 = ctypes.c_uint32
c_i32 = ctypes.c_int32
c_u64 = ctypes.c_uint64
c_usize = ctypes.c_size_t
c_char_p = ctypes.c_char_p
c_void_p = ctypes.c_void_p
c_u8_p = ctypes.POINTER(c_u8)
c_i32_p = ctypes.POINTER(c_i32)
c_u32_p = ctypes.POINTER(c_u32)
c_u64_p = ctypes.POINTER(c_u64)
c_usize_p = ctypes.POINTER(c_usize)
c_void_pp = ctypes.POINTER(c_void_p)

FUNC_CB_TYPE = ctypes.CFUNCTYPE(c_i32, c_u64, c_u64, c_u64, c_char_p, c_void_p)
CODE_CB_TYPE = ctypes.CFUNCTYPE(c_i32, c_u64, c_u32, c_void_p)
MEM_CB_TYPE = ctypes.CFUNCTYPE(c_i32, c_u64, c_u32, c_i32, c_void_p)
SYSCALL_CB_TYPE = ctypes.CFUNCTYPE(c_i32, c_u64, c_u32, c_u64, c_i32_p, c_void_p)
USEROP_CB_TYPE = ctypes.CFUNCTYPE(c_i32, c_u64, c_char_p, c_u64_p, c_usize, c_u8, c_u64_p, c_void_p)
MMIO_CB_TYPE = ctypes.CFUNCTYPE(c_i32, c_u64, c_u32, c_i32, c_u64_p, c_void_p)

_LIB_LOCK = threading.Lock()
_CACHED_LIB: ctypes.CDLL | None = None
_CACHED_PATH: Path | None = None
_CONFIGURED_LIBS: weakref.WeakSet[ctypes.CDLL] = weakref.WeakSet()


def _default_lib_names() -> tuple[str, ...]:
    if sys.platform == "darwin":
        return ("libgndli_ffi.dylib",)
    if sys.platform == "win32":
        return ("gndli_ffi.dll", "libgndli_ffi.dll")
    return ("libgndli_ffi.so",)


def _discover_library() -> Path:
    env_path = (
        os.environ.get("GNDLI_FFI_LIB", "").strip()
        or os.environ.get("GNDLI_LIB_PATH", "").strip()
    )
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"GNDLI_FFI_LIB / GNDLI_LIB_PATH does not exist: {p}")

    here = Path(__file__).resolve().parent
    repo_root = here.parent.parent
    names = _default_lib_names()
    raw_target_dir = os.environ.get("CARGO_TARGET_DIR", "").strip()
    target_dir = Path(raw_target_dir).expanduser() if raw_target_dir else repo_root / "target"
    search_dirs = (
        here,
        here.parent,
        target_dir / "release",
        target_dir / "debug",
        repo_root / "target" / "release",
        repo_root / "target" / "debug",
    )
    for d in search_dirs:
        for name in names:
            cand = d / name
            if cand.is_file():
                return cand
    tried = ", ".join(str(d) for d in search_dirs)
    raise FileNotFoundError(
        f"could not locate {names[0]}; set GNDLI_FFI_LIB or run `cargo build --release -p gndli-ffi` (searched: {tried})"
    )


def _bind(lib: ctypes.CDLL, name: str, argtypes: list[Any], restype: Any = c_i32) -> None:
    fn = getattr(lib, name)
    fn.argtypes = argtypes
    fn.restype = restype


def _configure_signatures(lib: ctypes.CDLL) -> None:
    # Core & Session ABI (26 exports)
    _bind(lib, "gndli_abi_version", [], c_u32)
    _bind(lib, "gndli_version", [], c_char_p)
    _bind(lib, "gndli_last_error", [], c_char_p)
    _bind(lib, "gndli_string_free", [c_void_p], None)
    _bind(lib, "gndli_session_new", [c_u64_p])
    _bind(lib, "gndli_session_free", [c_u64])
    _bind(lib, "gndli_session_set_sleigh_dir", [c_u64, c_char_p])
    _bind(lib, "gndli_session_set_cache_dir", [c_u64, c_char_p])
    _bind(lib, "gndli_load_bytes", [c_u64, c_void_p, c_usize, c_char_p, c_void_pp])
    _bind(lib, "gndli_load_isa_gisa", [c_u64, c_void_p, c_usize])
    _bind(lib, "gndli_project_info_json", [c_u64, c_void_pp])
    _bind(lib, "gndli_list_functions_json", [c_u64, c_usize, c_usize, c_void_pp])
    _bind(lib, "gndli_disasm_json", [c_u64, c_char_p, c_usize, c_void_pp])
    _bind(lib, "gndli_assemble", [c_char_p, c_u64, c_char_p, c_void_p, c_usize, c_usize_p])
    _bind(lib, "gndli_decompile_json", [c_u64, c_char_p, c_char_p, c_void_pp])
    _bind(lib, "gndli_cwe_scan_json", [c_u64, c_void_pp])
    _bind(lib, "gndli_run_gndql_json", [c_u64, c_char_p, c_void_pp])
    _bind(lib, "gndli_set_symbol", [c_u64, c_u64, c_char_p, c_u64_p])
    _bind(lib, "gndli_emu_run_json", [c_u64, c_char_p, c_void_pp])
    _bind(lib, "gndli_session_set_no_decompile", [c_u64, c_i32])
    _bind(lib, "gndli_session_set_sandbox_mode", [c_u64, c_u32])
    _bind(lib, "gndli_set_global_sandbox_mode", [c_u32])
    _bind(lib, "gndli_get_global_sandbox_mode", [], c_u32)
    _bind(lib, "gndli_format_ir_json", [c_u64, c_char_p, c_char_p, c_void_pp])
    _bind(lib, "gndli_diff_bsim_json", [c_u64, c_u64, c_char_p, c_void_pp])
    _bind(lib, "gndli_apply_migration_json", [c_u64, c_u64, c_char_p, c_void_pp])
    _bind(lib, "gndli_for_each_function", [c_u64, FUNC_CB_TYPE, c_void_p, c_usize_p])
    _bind(lib, "gndli_mcp_dispatch_json", [c_u64, c_char_p, c_void_pp])

    # Standalone Emulator ABI
    _bind(lib, "gndli_check_no_rwx", [c_usize_p])
    _bind(lib, "gndli_emu_new", [c_char_p, c_char_p, c_char_p, c_char_p, c_u64_p])
    _bind(lib, "gndli_emu_new_gisa", [c_void_p, c_usize, c_u64_p])
    _bind(lib, "gndli_emu_free", [c_u64])
    _bind(lib, "gndli_emu_mem_map", [c_u64, c_u64, c_u64, c_u32])
    _bind(lib, "gndli_emu_mem_unmap", [c_u64, c_u64, c_u64])
    _bind(lib, "gndli_emu_mem_protect", [c_u64, c_u64, c_u64, c_u32])
    _bind(lib, "gndli_emu_mem_read", [c_u64, c_u64, c_void_p, c_usize])
    _bind(lib, "gndli_emu_mem_write", [c_u64, c_u64, c_void_p, c_usize])
    _bind(lib, "gndli_emu_reg_read", [c_u64, c_char_p, c_u64_p, c_u64_p])
    _bind(lib, "gndli_emu_reg_write", [c_u64, c_char_p, c_u64, c_u64])
    _bind(lib, "gndli_emu_get_pc", [c_u64, c_u64_p])
    _bind(lib, "gndli_emu_set_pc", [c_u64, c_u64])
    _bind(lib, "gndli_emu_icount", [c_u64, c_u64_p])
    _bind(lib, "gndli_emu_state_digest", [c_u64, c_void_p])
    _bind(lib, "gndli_emu_set_jit", [c_u64, c_i32])
    _bind(lib, "gndli_emu_step", [c_u64, c_void_pp])
    _bind(lib, "gndli_emu_run", [c_u64, c_u64, c_void_pp])
    _bind(lib, "gndli_emu_jit_stats_json", [c_u64, c_void_pp])
    _bind(lib, "gndli_emu_bp_add", [c_u64, c_u64])
    _bind(lib, "gndli_emu_bp_remove", [c_u64, c_u64])
    _bind(lib, "gndli_emu_snapshot", [c_u64, c_u64_p])
    _bind(lib, "gndli_emu_snapshot_free", [c_u64])
    _bind(lib, "gndli_emu_restore", [c_u64, c_u64])
    _bind(lib, "gndli_emu_begin_dirty_log", [c_u64])
    _bind(lib, "gndli_emu_stop_dirty_log", [c_u64])
    _bind(lib, "gndli_emu_restore_dirty", [c_u64, c_i32, c_usize_p])
    _bind(lib, "gndli_emu_set_code_hook", [c_u64, c_void_p, c_void_p])
    _bind(lib, "gndli_emu_set_mem_hook", [c_u64, c_void_p, c_void_p])
    _bind(lib, "gndli_emu_set_syscall_hook", [c_u64, c_void_p, c_void_p])
    _bind(lib, "gndli_emu_set_userop_hook", [c_u64, c_void_p, c_void_p])
    _bind(lib, "gndli_emu_set_safe_mode_json", [c_u64, c_char_p])
    _bind(lib, "gndli_emu_set_sanitizers_json", [c_u64, c_char_p])
    _bind(lib, "gndli_emu_set_taint_mode", [c_u64, c_u32])
    _bind(lib, "gndli_emu_taint_mem", [c_u64, c_u64, c_usize, c_u32])
    _bind(lib, "gndli_emu_taint_reg", [c_u64, c_char_p, c_u32])
    _bind(lib, "gndli_emu_get_mem_taint", [c_u64, c_u64, c_usize, c_u32_p])
    _bind(lib, "gndli_emu_get_reg_taint", [c_u64, c_char_p, c_u32_p])
    _bind(lib, "gndli_emu_load_elf", [c_u64, c_void_p, c_usize, c_char_p, c_void_pp])
    _bind(lib, "gndli_emu_linux_stdio_json", [c_u64, c_void_pp])

    # Machine / Chip / TTD ABI
    _bind(lib, "gndli_machine_new", [c_u64, c_u64_p])
    _bind(lib, "gndli_machine_new_board", [c_char_p, c_char_p, c_char_p, c_i32, c_u64_p])
    _bind(lib, "gndli_machine_free", [c_u64])
    _bind(lib, "gndli_machine_add_chip", [c_u64, c_u32, c_char_p, c_char_p, c_char_p, c_char_p])
    _bind(lib, "gndli_machine_chip_ids_json", [c_u64, c_void_pp])
    _bind(lib, "gndli_machine_chip_map_ram", [c_u64, c_u32, c_u64, c_u64, c_u32])
    _bind(lib, "gndli_machine_chip_read_ram", [c_u64, c_u32, c_u64, c_void_p, c_usize])
    _bind(lib, "gndli_machine_chip_write_ram", [c_u64, c_u32, c_u64, c_void_p, c_usize])
    _bind(lib, "gndli_machine_chip_reg_read", [c_u64, c_u32, c_char_p, c_u64_p, c_u64_p])
    _bind(lib, "gndli_machine_chip_reg_write", [c_u64, c_u32, c_char_p, c_u64, c_u64])
    _bind(lib, "gndli_machine_chip_get_pc", [c_u64, c_u32, c_u64_p])
    _bind(lib, "gndli_machine_chip_set_pc", [c_u64, c_u32, c_u64])
    _bind(lib, "gndli_machine_chip_set_jit", [c_u64, c_u32, c_i32])
    _bind(lib, "gndli_machine_chip_set_halted", [c_u64, c_u32, c_i32])
    _bind(lib, "gndli_machine_chip_raise_irq", [c_u64, c_u32, c_u32])
    _bind(lib, "gndli_machine_chip_add_mmio", [c_u64, c_u32, c_u64, c_u64, c_char_p, c_void_p, c_void_p])
    _bind(lib, "gndli_machine_chip_reset", [c_u64, c_u32])
    _bind(lib, "gndli_machine_chip_reset_ex", [c_u64, c_u32, c_char_p])
    _bind(lib, "gndli_machine_chip_info_json", [c_u64, c_u32, c_void_pp])
    _bind(lib, "gndli_machine_chip_step", [c_u64, c_u32, c_u64, c_void_pp])
    _bind(lib, "gndli_machine_run_quanta", [c_u64, c_u64, c_void_pp])
    _bind(lib, "gndli_machine_reset", [c_u64])
    _bind(lib, "gndli_machine_state_digest", [c_u64, c_void_p])
    _bind(lib, "gndli_machine_snapshot", [c_u64, c_u64_p])
    _bind(lib, "gndli_machine_snapshot_free", [c_u64])
    _bind(lib, "gndli_machine_restore", [c_u64, c_u64])
    _bind(lib, "gndli_machine_ttd_start", [c_u64, c_u64, c_u64_p])
    _bind(lib, "gndli_machine_ttd_free", [c_u64])
    _bind(lib, "gndli_machine_ttd_record", [c_u64, c_u64, c_u64, c_void_pp])
    _bind(lib, "gndli_machine_ttd_seek", [c_u64, c_u64, c_u64, c_void_pp])
    _bind(lib, "gndli_machine_ttd_info_json", [c_u64, c_void_pp])
    _bind(lib, "gndli_machine_boot_linux", [c_u64, c_void_p, c_usize, c_void_p, c_usize, c_char_p, c_void_pp])
    _bind(lib, "gndli_machine_chip_introspect_json", [c_u64, c_u32, c_char_p, c_void_pp])
    _bind(lib, "gndli_machine_chip_scan_kmemleak_json", [c_u64, c_u32, c_char_p, c_void_pp])

    # Multi-machine World ABI (34 exports)
    _bind(lib, "gndli_world_new", [c_u64, c_u64_p])
    _bind(lib, "gndli_world_from_spec_json", [c_char_p, c_char_p, c_char_p, c_u64_p])
    _bind(lib, "gndli_world_free", [c_u64])
    _bind(lib, "gndli_world_status_json", [c_u64, c_void_pp])
    _bind(lib, "gndli_world_start", [c_u64])
    _bind(lib, "gndli_world_stop", [c_u64])
    _bind(lib, "gndli_world_is_stopped", [c_u64, c_i32_p])
    _bind(lib, "gndli_world_reset", [c_u64])
    _bind(lib, "gndli_world_run_quanta", [c_u64, c_u64, c_void_pp])
    _bind(lib, "gndli_world_reverse_quantum_json", [c_u64, c_u64, c_void_pp])
    _bind(lib, "gndli_world_step_world", [c_u64, c_u64, c_void_pp])
    _bind(lib, "gndli_world_step_machine", [c_u64, c_char_p, c_u64, c_void_pp])
    _bind(lib, "gndli_world_step_chip", [c_u64, c_char_p, c_u32, c_u64, c_void_pp])
    _bind(lib, "gndli_world_pause_machine", [c_u64, c_char_p])
    _bind(lib, "gndli_world_resume_machine", [c_u64, c_char_p])
    _bind(lib, "gndli_world_pause_cluster", [c_u64, c_char_p, c_char_p])
    _bind(lib, "gndli_world_resume_cluster", [c_u64, c_char_p, c_char_p])
    _bind(lib, "gndli_world_pause_chip", [c_u64, c_char_p, c_u32])
    _bind(lib, "gndli_world_resume_chip", [c_u64, c_char_p, c_u32])
    _bind(lib, "gndli_world_set_link_profile_json", [c_u64, c_char_p, c_u32, c_char_p])
    _bind(lib, "gndli_world_serial_write", [c_u64, c_char_p, c_u32, c_void_p, c_usize, c_usize_p])
    _bind(lib, "gndli_world_serial_drain", [c_u64, c_char_p, c_u32, c_void_p, c_usize, c_usize_p])
    _bind(lib, "gndli_world_snapshot", [c_u64, c_u64_p])
    _bind(lib, "gndli_world_restore", [c_u64, c_u64])
    _bind(lib, "gndli_world_snapshot_free", [c_u64])
    _bind(lib, "gndli_world_snapshot_to_bytes", [c_u64, c_void_p, c_usize, c_usize_p])
    _bind(lib, "gndli_world_snapshot_from_bytes", [c_void_p, c_usize, c_u64_p])
    _bind(lib, "gndli_world_snapshot_machine", [c_u64, c_char_p, c_u64_p])
    _bind(lib, "gndli_world_restore_machine", [c_u64, c_char_p, c_u64])
    _bind(lib, "gndli_world_snapshot_cluster", [c_u64, c_char_p, c_char_p, c_u64_p])
    _bind(lib, "gndli_world_restore_cluster", [c_u64, c_char_p, c_char_p, c_u64])
    _bind(lib, "gndli_world_snapshot_chip", [c_u64, c_char_p, c_u32, c_u64_p])
    _bind(lib, "gndli_world_restore_chip", [c_u64, c_char_p, c_u32, c_u64])
    _bind(lib, "gndli_world_sub_snapshot_free", [c_u64])

    # Standalone Disassembler, Assembler & Pattern Scanner ABI (11 exports)
    _bind(lib, "gndli_disasm_new", [c_char_p, c_char_p, c_char_p, c_u32, c_u64_p])
    _bind(lib, "gndli_disasm_new_gisa", [c_void_p, c_usize, c_u32, c_u64_p])
    _bind(lib, "gndli_disasm_free", [c_u64])
    _bind(lib, "gndli_disasm_set_mode", [c_u64, c_u32])
    _bind(lib, "gndli_disasm_bytes_json", [c_u64, c_u64, c_void_p, c_usize, c_char_p, c_void_pp])
    _bind(lib, "gndli_asm_new", [c_char_p, c_char_p, c_char_p, c_u32, c_u64_p])
    _bind(lib, "gndli_asm_new_gisa", [c_void_p, c_usize, c_u32, c_u64_p])
    _bind(lib, "gndli_asm_free", [c_u64])
    _bind(lib, "gndli_asm_assemble", [c_u64, c_u64, c_char_p, c_void_p, c_usize, c_usize_p, c_usize_p])
    _bind(lib, "gndli_pattern_scan_json", [c_u64, c_char_p, c_char_p, c_void_pp])
    _bind(lib, "gndli_pattern_scan_bytes_json", [c_void_p, c_usize, c_u64, c_char_p, c_char_p, c_void_pp])


def _configure_and_verify_locked(lib: ctypes.CDLL) -> None:
    if lib in _CONFIGURED_LIBS:
        return
    _configure_signatures(lib)
    got_abi = int(lib.gndli_abi_version())
    if got_abi != GNDLI_ABI_VERSION:
        raise RuntimeError(f"gndli ABI mismatch: expected {GNDLI_ABI_VERSION}, got {got_abi}")
    _CONFIGURED_LIBS.add(lib)


def ensure_configured(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Idempotently configure `ctypes` signatures and verify ABI version for `lib`."""
    with _LIB_LOCK:
        _configure_and_verify_locked(lib)
        return lib


def load_library(path: str | os.PathLike[str] | ctypes.CDLL | None = None) -> ctypes.CDLL:
    """Load (and cache) the `libgndli_ffi` shared library, or configure an existing `CDLL`."""
    global _CACHED_LIB, _CACHED_PATH
    if isinstance(path, ctypes.CDLL):
        return ensure_configured(path)
    resolved = Path(path).expanduser().resolve() if path is not None else _discover_library()
    with _LIB_LOCK:
        if _CACHED_LIB is not None and _CACHED_PATH == resolved:
            return _CACHED_LIB
        lib = ctypes.CDLL(str(resolved))
        _configure_and_verify_locked(lib)
        _CACHED_LIB = lib
        _CACHED_PATH = resolved
        return lib


def get_lib() -> ctypes.CDLL:
    """Return the cached `libgndli_ffi` instance, discovering it on first use."""
    with _LIB_LOCK:
        if _CACHED_LIB is not None:
            return _CACHED_LIB
    return load_library()


def resolve_lib(lib: ctypes.CDLL | None = None) -> ctypes.CDLL:
    """Return `lib` (with signatures configured) or the cached default library."""
    return ensure_configured(lib) if lib is not None else get_lib()


def last_error(lib: ctypes.CDLL | None = None) -> str:
    """Return the calling thread's last error message."""
    handle = resolve_lib(lib)
    raw = handle.gndli_last_error()
    return raw.decode("utf-8", errors="replace") if raw else ""


def check(rc: int, lib: ctypes.CDLL | None = None) -> None:
    """Raise `GndliError` if `rc != 0`."""
    if rc != 0:
        raise GndliError(rc, last_error(lib))


def take_string(ptr: c_void_p, lib: ctypes.CDLL | None = None) -> str:
    """Copy a heap-allocated FFI string and release it via `gndli_string_free`."""
    handle = resolve_lib(lib)
    if not ptr.value:
        return ""
    try:
        return ctypes.string_at(ptr.value).decode("utf-8")
    finally:
        handle.gndli_string_free(ptr)


def take_json(ptr: c_void_p, lib: ctypes.CDLL | None = None) -> Any:
    """Decode and free a JSON string returned by `gndli-ffi`."""
    text = take_string(ptr, lib)
    return json.loads(text) if text else None


def opt_cstr(val: str | os.PathLike[str] | None) -> bytes | None:
    """Encode an optional string/path as UTF-8 bytes (`None` -> `None`)."""
    if val is None:
        return None
    return os.fspath(val).encode("utf-8")


def opt_json_cstr(opts: dict[str, Any] | None) -> bytes | None:
    """Serialize an optional JSON dict to UTF-8 bytes."""
    if opts is None:
        return None
    return json.dumps(opts).encode("utf-8")


def bytes_arg(data: bytes | bytearray | memoryview) -> tuple[ctypes.Array[ctypes.c_char] | ctypes.c_char, int]:
    """Return a non-null ctypes buffer view and byte length (handles empty buffers safely)."""
    raw = bytes(data) if not isinstance(data, bytes) else data
    if not raw:
        return ctypes.c_char(b"\x00"), 0
    return ctypes.create_string_buffer(raw, len(raw)), len(raw)


def abi_version() -> int:
    """Return the compiled `gndli-ffi` ABI version."""
    return int(get_lib().gndli_abi_version())


def library_version() -> str:
    """Return the library version string."""
    raw = get_lib().gndli_version()
    return raw.decode("utf-8") if raw else ""


def check_no_rwx() -> int:
    """Return the number of live RWX mappings in the current process (`0` expected)."""
    lib = get_lib()
    out = c_usize(0)
    check(lib.gndli_check_no_rwx(ctypes.byref(out)), lib)
    return int(out.value)


def set_global_sandbox_mode(mode: SandboxMode | int, *, lib: ctypes.CDLL | None = None) -> None:
    """Monotonically tighten the process-wide global sandbox mode (`STANDARD` -> `SECURE`)."""
    if isinstance(mode, bool):
        raise TypeError("`mode` must be a SandboxMode or int, not bool")
    raw = int(mode)
    if raw < 0 or raw > 0xFFFF_FFFF:
        raise ValueError(f"sandbox mode {raw} out of uint32 range")
    handle = resolve_lib(lib)
    check(handle.gndli_set_global_sandbox_mode(raw), handle)


def get_global_sandbox_mode(*, lib: ctypes.CDLL | None = None) -> SandboxMode:
    """Return the active process-wide global `SandboxMode`."""
    handle = resolve_lib(lib)
    return SandboxMode(int(handle.gndli_get_global_sandbox_mode()))


def pattern_scan_bytes(
    data: bytes | bytearray | memoryview,
    pattern: str,
    *,
    base_addr: int = 0,
    max_matches: int | None = None,
    align: int = 1,
    lib: ctypes.CDLL | None = None,
) -> dict[str, Any]:
    """Scan raw `data` at `base_addr` for an IDA/YARA masked-byte pattern."""
    if isinstance(base_addr, bool) or not isinstance(base_addr, int):
        raise TypeError(f"base_addr must be an int, got {type(base_addr).__name__}")
    if base_addr < 0 or base_addr > 0xFFFF_FFFF_FFFF_FFFF:
        raise ValueError(f"base_addr out of uint64 range: {base_addr}")
    if "\x00" in pattern:
        raise ValueError("pattern must not contain NUL bytes")
    opts: dict[str, Any] = {}
    if max_matches is not None:
        if isinstance(max_matches, bool) or not isinstance(max_matches, int) or max_matches < 0:
            raise ValueError(f"invalid max_matches: {max_matches!r}")
        opts["max_matches"] = max_matches
    if align != 1:
        if isinstance(align, bool) or not isinstance(align, int) or align < 0:
            raise ValueError(f"invalid align: {align!r}")
        opts["align"] = align
    handle = resolve_lib(lib)
    buf, length = bytes_arg(data)
    out = c_void_p()
    check(
        handle.gndli_pattern_scan_bytes_json(
            ctypes.byref(buf),
            length,
            base_addr,
            pattern.encode("utf-8"),
            opt_json_cstr(opts if opts else None),
            ctypes.byref(out),
        ),
        handle,
    )
    return dict(take_json(out, handle))


def assemble(arch: str, insn: str, addr: int = 0) -> bytes:
    """Assemble one or more `;`- or newline-separated instructions for `arch` at `addr`."""
    if isinstance(addr, bool) or not isinstance(addr, int):
        raise TypeError(f"addr must be an int, got {type(addr).__name__}")
    if addr < 0 or addr > 0xFFFF_FFFF_FFFF_FFFF:
        raise ValueError(f"addr out of uint64 range: {addr}")
    if "\x00" in arch or "\x00" in insn:
        raise ValueError("arch and insn must not contain NUL bytes")
    lib = get_lib()
    arch_b = arch.encode("utf-8")
    insn_b = insn.encode("utf-8")
    out_len = c_usize(0)
    check(lib.gndli_assemble(arch_b, addr, insn_b, None, 0, ctypes.byref(out_len)), lib)
    needed = int(out_len.value)
    if needed == 0:
        return b""
    buf = (c_u8 * needed)()
    check(lib.gndli_assemble(arch_b, addr, insn_b, ctypes.cast(buf, c_void_p), needed, ctypes.byref(out_len)), lib)
    return bytes(buf[: int(out_len.value)])

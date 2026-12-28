# SPDX-License-Identifier: MIT OR Apache-2.0
"""Keystone-ergonomic standalone two-tier `Assembler` bindings over `gndli_asm_*`."""

from __future__ import annotations

import ctypes
import os

from ._ffi import (
    DisasmMode,
    GndliError,
    bytes_arg,
    c_u8,
    c_u64,
    c_usize,
    c_void_p,
    check,
    opt_cstr,
    resolve_lib,
)

_TIER1_ARCHES = frozenset({
    "x86",
    "i386",
    "i686",
    "ia32",
    "x86_64",
    "x64",
    "amd64",
    "x86-64",
    "aarch64",
    "arm64",
    "arm",
    "arm32",
    "armv7",
    "armv8",
    "thumb",
    "thumb2",
    "riscv32",
    "rv32",
    "rv32gc",
    "riscv64",
    "rv64",
    "rv64gc",
})


def _validate_mode(mode: DisasmMode | int) -> int:
    if isinstance(mode, bool):
        raise TypeError("`mode` must be a DisasmMode or int, not bool")
    raw = int(mode)
    if raw < 0 or raw > 0xFFFF_FFFF:
        raise ValueError(f"mode {raw} out of uint32 range")
    return raw


class Assembler:
    """Standalone Keystone-style two-tier assembler (`MiniAssembler` + SLEIGH inverse solver)."""

    def __init__(
        self,
        arch_or_lang: str,
        *,
        sleigh_dir: str | os.PathLike[str] | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        mode: DisasmMode | int = DisasmMode.DEFAULT,
        lib: ctypes.CDLL | None = None,
        _handle: int | None = None,
    ) -> None:
        self._lib = resolve_lib(lib)
        self._handle = 0
        if _handle is not None:
            self._handle = _handle
            return
        if "\x00" in arch_or_lang:
            raise ValueError("`arch_or_lang` must not contain NUL bytes")
        raw_mode = _validate_mode(mode)
        resolved_sd: str | os.PathLike[str] | None = sleigh_dir
        if resolved_sd is None and arch_or_lang.strip().lower() not in _TIER1_ARCHES:
            resolved_sd = (
                os.environ.get("GONDELI_SLEIGH_DIR")
                or os.environ.get("GONDELI_GHIDRA_SLA_DIR")
            )
        out = c_u64(0)
        check(
            self._lib.gndli_asm_new(
                opt_cstr(resolved_sd),
                opt_cstr(cache_dir),
                arch_or_lang.encode("utf-8"),
                raw_mode,
                ctypes.byref(out),
            ),
            self._lib,
        )
        self._handle = int(out.value)

    @classmethod
    def from_gisa(
        cls,
        data: bytes | bytearray | memoryview,
        *,
        mode: DisasmMode | int = DisasmMode.DEFAULT,
        lib: ctypes.CDLL | None = None,
    ) -> Assembler:
        """Create an ISA-backed assembler directly from precompiled `.gisa` bytes."""
        handle_lib = resolve_lib(lib)
        raw_mode = _validate_mode(mode)
        buf, length = bytes_arg(data)
        out = c_u64(0)
        check(
            handle_lib.gndli_asm_new_gisa(ctypes.byref(buf), length, raw_mode, ctypes.byref(out)),
            handle_lib,
        )
        return cls("", lib=handle_lib, _handle=int(out.value))

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise ValueError("Assembler is closed")
        return self._handle

    def close(self) -> None:
        if self._handle != 0:
            h = self._handle
            self._handle = 0
            check(self._lib.gndli_asm_free(h), self._lib)

    def __enter__(self) -> Assembler:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except (GndliError, OSError, AttributeError, TypeError):
            pass

    def asm(self, src: str, addr: int = 0) -> tuple[bytes, int]:
        """Assemble multi-statement `src` at `addr`, returning `(encoded_bytes, statement_count)`."""
        if isinstance(addr, bool) or not isinstance(addr, int):
            raise TypeError(f"`addr` must be an int, got {type(addr).__name__}")
        if addr < 0 or addr > 0xFFFF_FFFF_FFFF_FFFF:
            raise ValueError(f"`addr` out of uint64 range: {addr}")
        if "\x00" in src:
            raise ValueError("`src` must not contain NUL bytes")
        h = self.handle
        src_b = src.encode("utf-8")
        out_len = c_usize(0)
        out_count = c_usize(0)
        check(
            self._lib.gndli_asm_assemble(
                h, addr, src_b, None, 0, ctypes.byref(out_len), ctypes.byref(out_count)
            ),
            self._lib,
        )
        needed = int(out_len.value)
        if needed == 0:
            return b"", int(out_count.value)
        buf = (c_u8 * needed)()
        check(
            self._lib.gndli_asm_assemble(
                h,
                addr,
                src_b,
                ctypes.cast(buf, c_void_p),
                needed,
                ctypes.byref(out_len),
                ctypes.byref(out_count),
            ),
            self._lib,
        )
        return bytes(buf[: int(out_len.value)]), int(out_count.value)

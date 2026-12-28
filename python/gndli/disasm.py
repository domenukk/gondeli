# SPDX-License-Identifier: MIT OR Apache-2.0
"""Capstone-ergonomic standalone `Disassembler`, `Insn` dataclass, and `disasm_bytes` helper."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import Any

from ._ffi import (
    DisasmMode,
    GndliError,
    bytes_arg,
    c_u64,
    c_void_p,
    check,
    opt_cstr,
    opt_json_cstr,
    resolve_lib,
    take_json,
)


def _resolve_sleigh_dir(sleigh_dir: str | os.PathLike[str] | None) -> str:
    """Forward an explicit `sleigh_dir` verbatim (`""` selects the built-in Tier-1 bundle);
    otherwise use GONDELI_SLEIGH_DIR / GONDELI_GHIDRA_SLA_DIR, falling back to `""`."""
    if sleigh_dir is not None:
        return os.fspath(sleigh_dir)
    return os.environ.get("GONDELI_SLEIGH_DIR") or os.environ.get("GONDELI_GHIDRA_SLA_DIR") or ""


def _validate_mode(mode: DisasmMode | int) -> int:
    if isinstance(mode, bool):
        raise TypeError("`mode` must be a DisasmMode or int, not bool")
    raw = int(mode)
    if raw < 0 or raw > 0xFFFF_FFFF:
        raise ValueError(f"mode {raw} out of uint32 range")
    return raw


def _validate_u64(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"`{name}` must be an int, got {type(value).__name__}")
    if value < 0 or value > 0xFFFF_FFFF_FFFF_FFFF:
        raise ValueError(f"`{name}` out of uint64 range: {value}")
    return value


@dataclass(frozen=True, slots=True)
class Insn:
    """One decoded instruction returned by `Disassembler.disasm` or `disasm_bytes`."""

    address: int
    size: int
    bytes: bytes
    mnemonic: str
    op_str: str
    delay_slot_bytes: int = 0
    detail: dict[str, Any] | None = None
    pcode: list[dict[str, Any]] | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Insn:
        raw_bytes = raw.get("bytes", ())
        encoded = bytes(int(b) & 0xFF for b in raw_bytes)
        detail = raw.get("detail")
        pcode = raw.get("pcode")
        return cls(
            address=int(raw["address"]),
            size=int(raw["size"]),
            bytes=encoded,
            mnemonic=str(raw["mnemonic"]),
            op_str=str(raw.get("op_str", "")),
            delay_slot_bytes=int(raw.get("delay_slot_bytes", 0)),
            detail=dict(detail) if isinstance(detail, dict) else None,
            pcode=list(pcode) if isinstance(pcode, list) else None,
        )

    @property
    def groups(self) -> list[str]:
        return list(self.detail["groups"]) if self.detail and "groups" in self.detail else []

    @property
    def branch_target(self) -> int | None:
        if not self.detail or self.detail.get("branch_target") is None:
            return None
        return int(self.detail["branch_target"])

    @property
    def is_conditional(self) -> bool:
        return bool(self.detail.get("is_conditional", False)) if self.detail else False

    @property
    def regs_read(self) -> list[str]:
        return list(self.detail["regs_read"]) if self.detail and "regs_read" in self.detail else []

    @property
    def regs_write(self) -> list[str]:
        return (
            list(self.detail["regs_write"]) if self.detail and "regs_write" in self.detail else []
        )

    @property
    def implicit_regs_read(self) -> list[str]:
        if not self.detail or "implicit_regs_read" not in self.detail:
            return []
        return list(self.detail["implicit_regs_read"])

    @property
    def implicit_regs_write(self) -> list[str]:
        if not self.detail or "implicit_regs_write" not in self.detail:
            return []
        return list(self.detail["implicit_regs_write"])

    @property
    def operands(self) -> list[Any]:
        return list(self.detail["operands"]) if self.detail and "operands" in self.detail else []

    def __str__(self) -> str:
        return f"{self.mnemonic} {self.op_str}".strip()


class Disassembler:
    """Standalone reusable Capstone-style disassembler across all 137+ SLEIGH ISAs."""

    def __init__(
        self,
        arch_or_lang: str,
        *,
        sleigh_dir: str | os.PathLike[str] | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        mode: DisasmMode | int = DisasmMode.DEFAULT,
        syntax: str = "sleigh",
        detail: bool = False,
        pcode: bool = False,
        skip_data: bool = False,
        lowercase: bool = False,
        lib: ctypes.CDLL | None = None,
        _handle: int | None = None,
    ) -> None:
        self._lib = resolve_lib(lib)
        self._syntax = syntax
        self._detail = bool(detail)
        self._pcode = bool(pcode)
        self._skip_data = bool(skip_data)
        self._lowercase = bool(lowercase)
        self._handle = 0
        if _handle is not None:
            self._handle = _handle
            return
        if "\x00" in arch_or_lang:
            raise ValueError("`arch_or_lang` must not contain NUL bytes")
        raw_mode = _validate_mode(mode)
        resolved = _resolve_sleigh_dir(sleigh_dir)
        out = c_u64(0)
        check(
            self._lib.gndli_disasm_new(
                resolved.encode("utf-8"),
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
        syntax: str = "sleigh",
        detail: bool = False,
        pcode: bool = False,
        skip_data: bool = False,
        lowercase: bool = False,
        lib: ctypes.CDLL | None = None,
    ) -> Disassembler:
        """Create a standalone disassembler directly from precompiled `.gisa` bytes."""
        handle_lib = resolve_lib(lib)
        raw_mode = _validate_mode(mode)
        buf, length = bytes_arg(data)
        out = c_u64(0)
        check(
            handle_lib.gndli_disasm_new_gisa(ctypes.byref(buf), length, raw_mode, ctypes.byref(out)),
            handle_lib,
        )
        return cls(
            "",
            syntax=syntax,
            detail=detail,
            pcode=pcode,
            skip_data=skip_data,
            lowercase=lowercase,
            lib=handle_lib,
            _handle=int(out.value),
        )

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise ValueError("Disassembler is closed")
        return self._handle

    def close(self) -> None:
        if self._handle != 0:
            h = self._handle
            self._handle = 0
            check(self._lib.gndli_disasm_free(h), self._lib)

    def __enter__(self) -> Disassembler:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except (GndliError, OSError, AttributeError, TypeError):
            pass

    def set_mode(self, mode: DisasmMode | int) -> None:
        """Update the active `DisasmMode` flags (e.g. `ARM` vs `THUMB`, `MODE32` vs `MODE64`)."""
        raw_mode = _validate_mode(mode)
        check(self._lib.gndli_disasm_set_mode(self.handle, raw_mode), self._lib)

    def disasm(
        self,
        code: bytes | bytearray | memoryview,
        addr: int = 0,
        *,
        count: int | None = None,
        detail: bool | None = None,
        pcode: bool | None = None,
        syntax: str | None = None,
        skip_data: bool | None = None,
        mode: DisasmMode | int | None = None,
        lowercase: bool | None = None,
    ) -> list[Insn]:
        """Disassemble `code` starting at `addr` and return a list of `Insn` records."""
        base = _validate_u64(addr, "addr")
        opts: dict[str, Any] = {
            "detail": self._detail if detail is None else bool(detail),
            "include_pcode": self._pcode if pcode is None else bool(pcode),
            "syntax": self._syntax if syntax is None else syntax,
            "skip_data": self._skip_data if skip_data is None else bool(skip_data),
            "lowercase": self._lowercase if lowercase is None else bool(lowercase),
        }
        if count is not None:
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(f"invalid count: {count!r}")
            opts["count"] = count
        if mode is not None:
            opts["mode"] = _validate_mode(mode)
        buf, length = bytes_arg(code)
        out = c_void_p()
        check(
            self._lib.gndli_disasm_bytes_json(
                self.handle,
                base,
                ctypes.byref(buf),
                length,
                opt_json_cstr(opts),
                ctypes.byref(out),
            ),
            self._lib,
        )
        payload = take_json(out, self._lib)
        return [Insn.from_dict(item) for item in payload.get("instructions", ())]

    def disasm_lite(
        self,
        code: bytes | bytearray | memoryview,
        addr: int = 0,
        *,
        count: int | None = None,
    ) -> list[tuple[int, int, str, str]]:
        """Capstone-compatible lightweight disassembly returning `(address, size, mnemonic, op_str)`."""
        insns = self.disasm(code, addr, count=count, detail=False, pcode=False)
        return [(i.address, i.size, i.mnemonic, i.op_str) for i in insns]


def disasm_bytes(
    arch_or_lang: str,
    code: bytes | bytearray | memoryview,
    *,
    addr: int = 0,
    sleigh_dir: str | os.PathLike[str] | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    mode: DisasmMode | int = DisasmMode.DEFAULT,
    count: int | None = None,
    syntax: str = "sleigh",
    detail: bool = False,
    pcode: bool = False,
    skip_data: bool = False,
    lowercase: bool = False,
    lib: ctypes.CDLL | None = None,
) -> list[Insn]:
    """One-shot helper disassembling `code` at `addr` for `arch_or_lang`."""
    with Disassembler(
        arch_or_lang,
        sleigh_dir=sleigh_dir,
        cache_dir=cache_dir,
        mode=mode,
        syntax=syntax,
        detail=detail,
        pcode=pcode,
        skip_data=skip_data,
        lowercase=lowercase,
        lib=lib,
    ) as md:
        return md.disasm(code, addr, count=count)

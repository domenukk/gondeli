# SPDX-License-Identifier: MIT OR Apache-2.0
"""Multi-chip full-system `Machine`, `Chip`, snapshot, and TTD bindings."""

from __future__ import annotations

import ctypes
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ._ffi import (
    GNDLI_MAX_FFI_BYTES,
    GndliError,
    MMIO_CB_TYPE,
    bytes_arg,
    c_u64,
    c_void_p,
    check,
    opt_cstr,
    opt_json_cstr,
    resolve_lib,
    take_json,
)
from .emu import Perm


_UNSET: Any = object()


def _build_reset_opts(
    *,
    entry_pc: int | None = None,
    clear_registers: bool | None = None,
    reset_peripherals: bool | None = None,
    flush_jit: bool | None = None,
    reset_security: str | None = None,
    reset_priv_level: Any = _UNSET,
    init_regs: Mapping[str, int] | Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any] | None:
    opts: dict[str, Any] = {}
    if entry_pc is not None:
        opts["entry_pc"] = int(entry_pc)
    if clear_registers is not None:
        opts["clear_registers"] = bool(clear_registers)
    if reset_peripherals is not None:
        opts["reset_peripherals"] = bool(reset_peripherals)
    if flush_jit is not None:
        opts["flush_jit"] = bool(flush_jit)
    if reset_security is not None:
        opts["reset_security"] = reset_security
    if reset_priv_level is not _UNSET:
        opts["reset_priv_level"] = None if reset_priv_level is None else int(reset_priv_level)
    if init_regs is not None:
        if isinstance(init_regs, Mapping):
            opts["init_regs"] = [{"name": str(k), "value": int(v)} for k, v in init_regs.items()]
        else:
            opts["init_regs"] = [dict(entry) for entry in init_regs]
    return opts or None


def _resolve_sleigh(sleigh_dir: str | os.PathLike[str] | None) -> str:
    """Forward an explicit `sleigh_dir` verbatim (`""` selects the built-in Tier-1 bundle);
    otherwise use GONDELI_SLEIGH_DIR / GONDELI_GHIDRA_SLA_DIR, falling back to `""`."""
    if sleigh_dir is not None:
        return os.fspath(sleigh_dir)
    return os.environ.get("GONDELI_SLEIGH_DIR") or os.environ.get("GONDELI_GHIDRA_SLA_DIR") or ""


class MachineSnapshot:
    """Opaque CoW multi-chip machine snapshot handle."""

    def __init__(self, handle: int, lib: ctypes.CDLL) -> None:
        self._handle = handle
        self._lib = lib

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise ValueError("MachineSnapshot is closed")
        return self._handle

    def close(self) -> None:
        if self._handle != 0:
            h = self._handle
            self._handle = 0
            check(self._lib.gndli_machine_snapshot_free(h), self._lib)

    def __enter__(self) -> MachineSnapshot:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except (GndliError, OSError, AttributeError, TypeError):
            pass


class MachineTtd:
    """Deterministic multi-chip time-travel debugging session handle."""

    def __init__(self, handle: int, machine: Machine, lib: ctypes.CDLL) -> None:
        self._handle = handle
        self._machine = machine
        self._lib = lib

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise ValueError("MachineTtd is closed")
        return self._handle

    def close(self) -> None:
        if self._handle != 0:
            h = self._handle
            check(self._lib.gndli_machine_ttd_free(h), self._lib)
            self._handle = 0

    def __enter__(self) -> MachineTtd:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except (GndliError, OSError, AttributeError, TypeError):
            pass

    def record(self, max_quanta: int) -> dict[str, Any]:
        self._machine._mmio_exc = None
        out = c_void_p()
        rc = int(self._lib.gndli_machine_ttd_record(self.handle, self._machine.handle, max_quanta, ctypes.byref(out)))
        self._machine._check_mmio_exc(out)
        check(rc, self._lib)
        return dict(take_json(out, self._lib))

    def seek(self, target_ps: int) -> dict[str, Any]:
        self._machine._mmio_exc = None
        out = c_void_p()
        rc = int(self._lib.gndli_machine_ttd_seek(self.handle, self._machine.handle, target_ps, ctypes.byref(out)))
        self._machine._check_mmio_exc(out)
        check(rc, self._lib)
        return dict(take_json(out, self._lib))

    def info(self) -> dict[str, Any]:
        out = c_void_p()
        check(self._lib.gndli_machine_ttd_info_json(self.handle, ctypes.byref(out)), self._lib)
        return dict(take_json(out, self._lib))


class Chip:
    """Borrowed view of a single chip/core inside a `Machine`."""

    def __init__(self, machine: Machine, chip_id: int) -> None:
        self._machine = machine
        self.chip_id = chip_id

    @property
    def _lib(self) -> ctypes.CDLL:
        return self._machine._lib

    @property
    def _mh(self) -> int:
        return self._machine.handle

    def map_ram(self, base: int, size: int, perms: Perm | int = Perm.RWX) -> None:
        check(self._lib.gndli_machine_chip_map_ram(self._mh, self.chip_id, base, size, int(perms)), self._lib)

    def read_ram(self, addr: int, size: int) -> bytes:
        if size < 0 or size > GNDLI_MAX_FFI_BYTES:
            raise ValueError(f"size {size} out of range 0..={GNDLI_MAX_FFI_BYTES}")
        if size == 0:
            return b""
        buf = ctypes.create_string_buffer(size)
        check(self._lib.gndli_machine_chip_read_ram(self._mh, self.chip_id, addr, ctypes.byref(buf), size), self._lib)
        return buf.raw

    def write_ram(self, addr: int, data: bytes | bytearray | memoryview) -> None:
        buf, length = bytes_arg(data)
        check(self._lib.gndli_machine_chip_write_ram(self._mh, self.chip_id, addr, ctypes.byref(buf), length), self._lib)

    def reg_read(self, name: str) -> int:
        lo, hi = c_u64(0), c_u64(0)
        check(
            self._lib.gndli_machine_chip_reg_read(
                self._mh, self.chip_id, name.encode("utf-8"), ctypes.byref(lo), ctypes.byref(hi)
            ),
            self._lib,
        )
        return int(lo.value) | (int(hi.value) << 64)

    def reg_write(self, name: str, value: int) -> None:
        mask = (1 << 64) - 1
        check(
            self._lib.gndli_machine_chip_reg_write(
                self._mh, self.chip_id, name.encode("utf-8"), value & mask, (value >> 64) & mask
            ),
            self._lib,
        )

    @property
    def pc(self) -> int:
        out = c_u64(0)
        check(self._lib.gndli_machine_chip_get_pc(self._mh, self.chip_id, ctypes.byref(out)), self._lib)
        return int(out.value)

    @pc.setter
    def pc(self, value: int) -> None:
        check(self._lib.gndli_machine_chip_set_pc(self._mh, self.chip_id, value), self._lib)

    def set_jit(self, enable: bool = True) -> None:
        check(self._lib.gndli_machine_chip_set_jit(self._mh, self.chip_id, 1 if enable else 0), self._lib)

    def set_halted(self, halted: bool = True) -> None:
        check(self._lib.gndli_machine_chip_set_halted(self._mh, self.chip_id, 1 if halted else 0), self._lib)

    def raise_irq(self, irq: int) -> None:
        check(self._lib.gndli_machine_chip_raise_irq(self._mh, self.chip_id, irq), self._lib)

    def add_mmio(
        self,
        base: int,
        size: int,
        name: str,
        *,
        read: Callable[[int, int], int] | None = None,
        write: Callable[[int, int, int], None] | None = None,
    ) -> None:
        """Attach a custom Python-backed MMIO peripheral (`read(offset, size) -> int`, `write(offset, size, val)`)."""

        def _wrap(offset: int, width: int, is_write: int, val_p: Any, _ud: int | None) -> int:
            try:
                if is_write:
                    if write is not None:
                        write(int(offset), int(width), int(val_p[0]))
                    return 0
                val = read(int(offset), int(width)) if read is not None else 0
                if val_p:
                    val_p[0] = int(val) & ((1 << 64) - 1)
                return 0
            except BaseException as exc:
                self._machine._mmio_exc = exc
                return -1

        c_cb = MMIO_CB_TYPE(_wrap)
        check(
            self._lib.gndli_machine_chip_add_mmio(
                self._mh, self.chip_id, base, size, name.encode("utf-8"), ctypes.cast(c_cb, c_void_p), None
            ),
            self._lib,
        )
        self._machine._mmio_cb_refs.append(c_cb)

    def reset(
        self,
        *,
        entry_pc: int | None = None,
        clear_registers: bool | None = None,
        reset_peripherals: bool | None = None,
        flush_jit: bool | None = None,
        reset_security: str | None = None,
        reset_priv_level: Any = _UNSET,
        init_regs: Mapping[str, int] | Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        """Reset this chip, leaving peer chips and the global clock intact.

        Pass any optional keyword argument to apply structured `CoreResetOptions` via
        `gndli_machine_chip_reset_ex`. Pass `reset_priv_level=None` to clear an override.
        """
        opts = _build_reset_opts(
            entry_pc=entry_pc,
            clear_registers=clear_registers,
            reset_peripherals=reset_peripherals,
            flush_jit=flush_jit,
            reset_security=reset_security,
            reset_priv_level=reset_priv_level,
            init_regs=init_regs,
        )
        if opts is None:
            check(self._lib.gndli_machine_chip_reset(self._mh, self.chip_id), self._lib)
        else:
            check(
                self._lib.gndli_machine_chip_reset_ex(self._mh, self.chip_id, opt_json_cstr(opts)),
                self._lib,
            )

    def info(self) -> dict[str, Any]:
        out = c_void_p()
        check(self._lib.gndli_machine_chip_info_json(self._mh, self.chip_id, ctypes.byref(out)), self._lib)
        return dict(take_json(out, self._lib))

    def introspect(self, regs: Sequence[str] | None = None) -> dict[str, Any]:
        """Return structured `CoreIntrospection` metadata for this chip, sampling optional `regs`."""
        opts = {"regs": list(regs)} if regs is not None else None
        out = c_void_p()
        check(
            self._lib.gndli_machine_chip_introspect_json(
                self._mh, self.chip_id, opt_json_cstr(opts), ctypes.byref(out)
            ),
            self._lib,
        )
        return dict(take_json(out, self._lib))

    def scan_kmemleak(
        self,
        allocs: Sequence[Mapping[str, Any]],
        *,
        roots: Sequence[Mapping[str, Any]] = (),
        reg_roots: Sequence[int] = (),
        virtual: bool = False,
        ptr_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Run a conservative `kmemleak` pointer scan on this chip's memory."""
        opts: dict[str, Any] = {
            "allocs": [dict(a) for a in allocs],
            "roots": [dict(r) for r in roots],
            "reg_roots": [int(v) for v in reg_roots],
            "virtual": bool(virtual),
        }
        if ptr_bytes is not None:
            opts["ptr_bytes"] = int(ptr_bytes)
        out = c_void_p()
        check(
            self._lib.gndli_machine_chip_scan_kmemleak_json(
                self._mh, self.chip_id, opt_json_cstr(opts), ctypes.byref(out)
            ),
            self._lib,
        )
        return dict(take_json(out, self._lib))

    def step(self, insns: int = 1) -> dict[str, Any]:
        self._machine._mmio_exc = None
        out = c_void_p()
        rc = int(self._lib.gndli_machine_chip_step(self._mh, self.chip_id, insns, ctypes.byref(out)))
        self._machine._check_mmio_exc(out)
        check(rc, self._lib)
        return dict(take_json(out, self._lib))


class Machine:
    """Deterministic multi-chip full-system emulation machine."""

    def __init__(
        self,
        *,
        quantum_ps: int = 0,
        lib: ctypes.CDLL | None = None,
        _handle: int | None = None,
    ) -> None:
        self._lib = resolve_lib(lib)
        self._mmio_cb_refs: list[Any] = []
        self._mmio_exc: BaseException | None = None
        self._handle = 0
        if _handle is not None:
            self._handle = _handle
            return
        out = c_u64(0)
        check(self._lib.gndli_machine_new(quantum_ps, ctypes.byref(out)), self._lib)
        self._handle = int(out.value)

    @classmethod
    def from_board(
        cls,
        board: str,
        *,
        sleigh_dir: str | os.PathLike[str] | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        use_jit: bool = False,
        lib: ctypes.CDLL | None = None,
    ) -> Machine:
        handle_lib = resolve_lib(lib)
        out = c_u64(0)
        check(
            handle_lib.gndli_machine_new_board(
                board.encode("utf-8"),
                _resolve_sleigh(sleigh_dir).encode("utf-8"),
                opt_cstr(cache_dir),
                1 if use_jit else 0,
                ctypes.byref(out),
            ),
            handle_lib,
        )
        return cls(lib=handle_lib, _handle=int(out.value))

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise ValueError("Machine is closed")
        return self._handle

    def _check_mmio_exc(self, out: c_void_p) -> None:
        if self._mmio_exc is not None:
            if out.value:
                self._lib.gndli_string_free(out)
            exc = self._mmio_exc
            self._mmio_exc = None
            raise exc

    def close(self) -> None:
        if self._handle != 0:
            h = self._handle
            check(self._lib.gndli_machine_free(h), self._lib)
            self._handle = 0
            self._mmio_cb_refs.clear()

    def __enter__(self) -> Machine:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except (GndliError, OSError, AttributeError, TypeError):
            pass

    def add_chip(
        self,
        chip_id: int,
        name: str,
        lang: str,
        *,
        sleigh_dir: str | os.PathLike[str] | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        cspec: str | None = None,
        clock_hz: int | None = None,
        use_jit: bool = False,
        security: str | None = None,
        irq_vector: int | None = None,
    ) -> Chip:
        opts: dict[str, Any] = {}
        if cache_dir is not None:
            opts["cache_dir"] = os.fspath(cache_dir)
        if cspec is not None:
            opts["cspec"] = cspec
        if clock_hz is not None:
            opts["clock_hz"] = clock_hz
        if use_jit:
            opts["use_jit"] = True
        if security is not None:
            opts["security"] = security
        if irq_vector is not None:
            opts["irq_vector"] = irq_vector
        check(
            self._lib.gndli_machine_add_chip(
                self.handle,
                chip_id,
                name.encode("utf-8"),
                _resolve_sleigh(sleigh_dir).encode("utf-8"),
                lang.encode("utf-8"),
                opt_json_cstr(opts if opts else None),
            ),
            self._lib,
        )
        return Chip(self, chip_id)

    def chip(self, chip_id: int) -> Chip:
        return Chip(self, chip_id)

    def chip_ids(self) -> list[int]:
        out = c_void_p()
        check(self._lib.gndli_machine_chip_ids_json(self.handle, ctypes.byref(out)), self._lib)
        return [int(x) for x in take_json(out, self._lib)["chip_ids"]]

    def run_quanta(self, max_quanta: int) -> dict[str, Any]:
        self._mmio_exc = None
        out = c_void_p()
        rc = int(self._lib.gndli_machine_run_quanta(self.handle, max_quanta, ctypes.byref(out)))
        self._check_mmio_exc(out)
        check(rc, self._lib)
        return dict(take_json(out, self._lib))

    def reset_chip(
        self,
        chip_id: int,
        *,
        entry_pc: int | None = None,
        clear_registers: bool | None = None,
        reset_peripherals: bool | None = None,
        flush_jit: bool | None = None,
        reset_security: str | None = None,
        reset_priv_level: Any = _UNSET,
        init_regs: Mapping[str, int] | Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        """Reset a single chip with optional `CoreResetOptions` (delegates to `Chip.reset`)."""
        self.chip(chip_id).reset(
            entry_pc=entry_pc,
            clear_registers=clear_registers,
            reset_peripherals=reset_peripherals,
            flush_jit=flush_jit,
            reset_security=reset_security,
            reset_priv_level=reset_priv_level,
            init_regs=init_regs,
        )

    def reset(self) -> None:
        """Reset the entire machine (all chips, peripherals, and virtual clock)."""
        check(self._lib.gndli_machine_reset(self.handle), self._lib)

    def state_digest(self) -> bytes:
        buf = ctypes.create_string_buffer(32)
        check(self._lib.gndli_machine_state_digest(self.handle, ctypes.byref(buf)), self._lib)
        return buf.raw

    def snapshot(self) -> MachineSnapshot:
        out = c_u64(0)
        check(self._lib.gndli_machine_snapshot(self.handle, ctypes.byref(out)), self._lib)
        return MachineSnapshot(int(out.value), self._lib)

    def restore(self, snap: MachineSnapshot) -> None:
        check(self._lib.gndli_machine_restore(self.handle, snap.handle), self._lib)

    def start_ttd(self, checkpoint_interval: int = 1) -> MachineTtd:
        out = c_u64(0)
        check(self._lib.gndli_machine_ttd_start(self.handle, checkpoint_interval, ctypes.byref(out)), self._lib)
        return MachineTtd(int(out.value), self, self._lib)

    def boot_linux(
        self,
        image: bytes | bytearray | memoryview,
        *,
        cmdline: str = "",
        initrd: bytes | bytearray | memoryview | None = None,
        arch: str | None = None,
        ram_base: int | None = None,
        ram_size: int | None = None,
        boot_el2: bool = False,
        num_cpus: int | None = None,
    ) -> dict[str, Any]:
        """Load a Linux kernel image (plus optional initrd) onto chip 0."""
        if not isinstance(boot_el2, bool):
            raise TypeError(f"`boot_el2` must be a bool, got {type(boot_el2).__name__}")
        opts: dict[str, Any] = {}
        if arch is not None:
            opts["arch"] = arch
        if cmdline:
            opts["cmdline"] = cmdline
        if ram_base is not None:
            if isinstance(ram_base, bool) or not isinstance(ram_base, int):
                raise TypeError(f"`ram_base` must be an int, got {type(ram_base).__name__}")
            if ram_base < 0 or ram_base > 0xFFFF_FFFF_FFFF_FFFF:
                raise ValueError(f"`ram_base` out of uint64 range: {ram_base}")
            opts["ram_base"] = ram_base
        if ram_size is not None:
            if isinstance(ram_size, bool) or not isinstance(ram_size, int):
                raise TypeError(f"`ram_size` must be an int, got {type(ram_size).__name__}")
            if ram_size < 0 or ram_size > 0xFFFF_FFFF_FFFF_FFFF:
                raise ValueError(f"`ram_size` out of uint64 range: {ram_size}")
            opts["ram_size"] = ram_size
        if boot_el2:
            opts["boot_el2"] = True
        if num_cpus is not None:
            if isinstance(num_cpus, bool) or not isinstance(num_cpus, int):
                raise TypeError(f"`num_cpus` must be an int, got {type(num_cpus).__name__}")
            if num_cpus < 0 or num_cpus > 0xFFFF_FFFF:
                raise ValueError(f"`num_cpus` out of uint32 range: {num_cpus}")
            opts["num_cpus"] = num_cpus
        img_buf, img_len = bytes_arg(image)
        if initrd is not None:
            rd_buf, rd_len = bytes_arg(initrd)
            rd_ptr: Any = ctypes.byref(rd_buf)
        else:
            rd_ptr = None
            rd_len = 0
        out = c_void_p()
        check(
            self._lib.gndli_machine_boot_linux(
                self.handle,
                ctypes.byref(img_buf),
                img_len,
                rd_ptr,
                rd_len,
                opt_json_cstr(opts if opts else None),
                ctypes.byref(out),
            ),
            self._lib,
        )
        return dict(take_json(out, self._lib))

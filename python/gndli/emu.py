# SPDX-License-Identifier: MIT OR Apache-2.0
"""Ergonomic Unicorn/Qiling-like `Emulator` bindings over `gndli_emu_*`."""

from __future__ import annotations

import ctypes
import os
from collections.abc import Callable
from enum import IntEnum, IntFlag
from typing import Any

from ._ffi import (
    CODE_CB_TYPE,
    GNDLI_MAX_FFI_BYTES,
    GndliError,
    MEM_CB_TYPE,
    SYSCALL_CB_TYPE,
    USEROP_CB_TYPE,
    bytes_arg,
    c_u32,
    c_u64,
    c_usize,
    c_void_p,
    check,
    opt_cstr,
    opt_json_cstr,
    resolve_lib,
    take_json,
)


class Perm(IntFlag):
    """Memory mapping permissions (`GNDLI_PERM_*`)."""

    NONE = 0
    READ = 1 << 0
    WRITE = 1 << 1
    EXEC = 1 << 2
    UNINIT = 1 << 3
    RW = READ | WRITE
    RX = READ | EXEC
    RWX = READ | WRITE | EXEC


class TaintMode(IntEnum):
    """Shadow/taint propagation mode (`GNDLI_TAINT_*`)."""

    OFF = 0
    BITEXACT = 1
    LABEL_U32 = 2
    CONCOLIC_SYMID = 3


class SyscallKind(IntEnum):
    """Software-trap / supervisor-call instruction kind."""

    SYSCALL = 0
    SWI = 1
    SVC = 2
    ARM_SWI = 3
    ECALL = 4


class SyscallAction(IntEnum):
    """Return value contract for `hook_syscall` callbacks."""

    HANDLED = 0
    DELEGATE = 1
    EXIT = 2


class EmuSnapshot:
    """Opaque CoW emulator snapshot handle."""

    def __init__(self, handle: int, lib: ctypes.CDLL) -> None:
        self._handle = handle
        self._lib = lib

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise ValueError("EmuSnapshot is closed")
        return self._handle

    def close(self) -> None:
        if self._handle != 0:
            h = self._handle
            self._handle = 0
            check(self._lib.gndli_emu_snapshot_free(h), self._lib)

    def __enter__(self) -> EmuSnapshot:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except (GndliError, OSError, AttributeError, TypeError):
            pass


class Emulator:
    """Standalone multi-architecture Gondeli emulator with JIT, snapshots, hooks, and Linux-user."""

    def __init__(
        self,
        lang: str,
        *,
        sleigh_dir: str | os.PathLike[str] | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        cspec: str | None = None,
        safe_mode: bool = False,
        rootfs: str | os.PathLike[str] | bytes | bytearray | memoryview | None = None,
        net_mode: str | None = None,
        host_fs: bool | None = None,
        sysroot: str | os.PathLike[str] | None = None,
        max_steps: int | None = None,
        timeout_ms: int | None = None,
        max_ram_mb: int | None = None,
        max_vfs_mb: int | None = None,
        max_fds: int | None = None,
        max_procs: int | None = None,
        max_output_bytes: int | None = None,
        deterministic: bool | None = None,
        clear_env: bool | None = None,
        lua_script: str | None = None,
        lua_fuel: int | None = None,
        lua_memfs: bool | None = None,
        lib: ctypes.CDLL | None = None,
        _handle: int | None = None,
    ) -> None:
        self._lib = resolve_lib(lib)
        self._code_cb_ref: Any = None
        self._mem_cb_ref: Any = None
        self._syscall_cb_ref: Any = None
        self._userop_cb_ref: Any = None
        self._retired_cb_refs: list[Any] = []
        self._exec_depth = 0
        self._hook_exc: BaseException | None = None
        self._handle = 0
        if _handle is not None:
            self._handle = _handle
            return
        # Explicit `sleigh_dir` is forwarded verbatim (`""` = built-in Tier-1 bundle); otherwise
        # GONDELI_SLEIGH_DIR / GONDELI_GHIDRA_SLA_DIR, falling back to the bundle.
        resolved: str | os.PathLike[str] = (
            sleigh_dir
            if sleigh_dir is not None
            else (os.environ.get("GONDELI_SLEIGH_DIR") or os.environ.get("GONDELI_GHIDRA_SLA_DIR") or "")
        )
        out = c_u64(0)
        check(
            self._lib.gndli_emu_new(
                os.fspath(resolved).encode("utf-8"),
                opt_cstr(cache_dir),
                lang.encode("utf-8"),
                opt_cstr(cspec),
                ctypes.byref(out),
            ),
            self._lib,
        )
        self._handle = int(out.value)
        safe_opts = _build_safe_mode_opts(
            safe_mode=True if safe_mode else None,
            rootfs=rootfs,
            net_mode=net_mode,
            host_fs=host_fs,
            sysroot=sysroot,
            max_steps=max_steps,
            timeout_ms=timeout_ms,
            max_ram_mb=max_ram_mb,
            max_vfs_mb=max_vfs_mb,
            max_fds=max_fds,
            max_procs=max_procs,
            max_output_bytes=max_output_bytes,
            deterministic=deterministic,
            clear_env=clear_env,
            lua_script=lua_script,
            lua_fuel=lua_fuel,
            lua_memfs=lua_memfs,
        )
        if safe_opts:
            try:
                self.configure_safe_mode(**safe_opts)
            except BaseException:
                self.close()
                raise

    @classmethod
    def from_gisa(cls, data: bytes | bytearray | memoryview, *, lib: ctypes.CDLL | None = None) -> Emulator:
        """Create an emulator directly from precompiled `.gisa` bytes."""
        handle_lib = resolve_lib(lib)
        buf, length = bytes_arg(data)
        out = c_u64(0)
        check(handle_lib.gndli_emu_new_gisa(ctypes.byref(buf), length, ctypes.byref(out)), handle_lib)
        return cls("", lib=handle_lib, _handle=int(out.value))

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise ValueError("Emulator is closed")
        return self._handle

    def _retire_cb(self, ref: Any) -> None:
        if ref is not None and self._exec_depth > 0:
            self._retired_cb_refs.append(ref)

    def close(self) -> None:
        if self._handle != 0:
            h = self._handle
            check(self._lib.gndli_emu_free(h), self._lib)
            self._handle = 0
            for ref in (self._code_cb_ref, self._mem_cb_ref, self._syscall_cb_ref, self._userop_cb_ref):
                self._retire_cb(ref)
            self._code_cb_ref = None
            self._mem_cb_ref = None
            self._syscall_cb_ref = None
            self._userop_cb_ref = None

    def __enter__(self) -> Emulator:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except (GndliError, OSError, AttributeError, TypeError):
            pass

    def mem_map(self, addr: int, size: int, perms: Perm | int = Perm.RWX) -> None:
        check(self._lib.gndli_emu_mem_map(self.handle, addr, size, int(perms)), self._lib)

    def mem_unmap(self, addr: int, size: int) -> None:
        check(self._lib.gndli_emu_mem_unmap(self.handle, addr, size), self._lib)

    def mem_protect(self, addr: int, size: int, perms: Perm | int) -> None:
        check(self._lib.gndli_emu_mem_protect(self.handle, addr, size, int(perms)), self._lib)

    def mem_read(self, addr: int, size: int) -> bytes:
        if size < 0 or size > GNDLI_MAX_FFI_BYTES:
            raise ValueError(f"size {size} out of range 0..={GNDLI_MAX_FFI_BYTES}")
        if size == 0:
            return b""
        buf = ctypes.create_string_buffer(size)
        check(self._lib.gndli_emu_mem_read(self.handle, addr, ctypes.byref(buf), size), self._lib)
        return buf.raw

    def mem_write(self, addr: int, data: bytes | bytearray | memoryview) -> None:
        buf, length = bytes_arg(data)
        check(self._lib.gndli_emu_mem_write(self.handle, addr, ctypes.byref(buf), length), self._lib)

    def reg_read(self, name: str) -> int:
        lo, hi = c_u64(0), c_u64(0)
        check(
            self._lib.gndli_emu_reg_read(self.handle, name.encode("utf-8"), ctypes.byref(lo), ctypes.byref(hi)),
            self._lib,
        )
        return int(lo.value) | (int(hi.value) << 64)

    def reg_write(self, name: str, value: int) -> None:
        mask = (1 << 64) - 1
        lo = value & mask
        hi = (value >> 64) & mask
        check(self._lib.gndli_emu_reg_write(self.handle, name.encode("utf-8"), lo, hi), self._lib)

    @property
    def pc(self) -> int:
        out = c_u64(0)
        check(self._lib.gndli_emu_get_pc(self.handle, ctypes.byref(out)), self._lib)
        return int(out.value)

    @pc.setter
    def pc(self, value: int) -> None:
        check(self._lib.gndli_emu_set_pc(self.handle, value), self._lib)

    @property
    def icount(self) -> int:
        out = c_u64(0)
        check(self._lib.gndli_emu_icount(self.handle, ctypes.byref(out)), self._lib)
        return int(out.value)

    def state_digest(self) -> bytes:
        buf = ctypes.create_string_buffer(32)
        check(self._lib.gndli_emu_state_digest(self.handle, ctypes.byref(buf)), self._lib)
        return buf.raw

    def set_jit(self, enable: bool = True) -> None:
        check(self._lib.gndli_emu_set_jit(self.handle, 1 if enable else 0), self._lib)

    def _check_hook_exc(self, out: c_void_p) -> None:
        if self._hook_exc is not None:
            if out.value:
                self._lib.gndli_string_free(out)
            exc = self._hook_exc
            self._hook_exc = None
            raise exc

    def step(self) -> dict[str, Any]:
        self._hook_exc = None
        out = c_void_p()
        self._exec_depth += 1
        try:
            rc = int(self._lib.gndli_emu_step(self.handle, ctypes.byref(out)))
        finally:
            self._exec_depth -= 1
            if self._exec_depth == 0:
                self._retired_cb_refs.clear()
        self._check_hook_exc(out)
        check(rc, self._lib)
        return dict(take_json(out, self._lib))

    def run(self, max_insns: int = 1_000_000) -> dict[str, Any]:
        self._hook_exc = None
        out = c_void_p()
        self._exec_depth += 1
        try:
            rc = int(self._lib.gndli_emu_run(self.handle, max_insns, ctypes.byref(out)))
        finally:
            self._exec_depth -= 1
            if self._exec_depth == 0:
                self._retired_cb_refs.clear()
        self._check_hook_exc(out)
        check(rc, self._lib)
        return dict(take_json(out, self._lib))

    def jit_stats(self) -> dict[str, Any]:
        out = c_void_p()
        check(self._lib.gndli_emu_jit_stats_json(self.handle, ctypes.byref(out)), self._lib)
        return dict(take_json(out, self._lib))

    def bp_add(self, addr: int) -> None:
        check(self._lib.gndli_emu_bp_add(self.handle, addr), self._lib)

    def bp_remove(self, addr: int) -> None:
        check(self._lib.gndli_emu_bp_remove(self.handle, addr), self._lib)

    def snapshot(self) -> EmuSnapshot:
        out = c_u64(0)
        check(self._lib.gndli_emu_snapshot(self.handle, ctypes.byref(out)), self._lib)
        return EmuSnapshot(int(out.value), self._lib)

    def restore(self, snap: EmuSnapshot) -> None:
        check(self._lib.gndli_emu_restore(self.handle, snap.handle), self._lib)

    def begin_dirty_log(self) -> None:
        check(self._lib.gndli_emu_begin_dirty_log(self.handle), self._lib)

    def stop_dirty_log(self) -> None:
        check(self._lib.gndli_emu_stop_dirty_log(self.handle), self._lib)

    def restore_dirty(self, keep_active: bool = True) -> int:
        pages = c_usize(0)
        check(
            self._lib.gndli_emu_restore_dirty(self.handle, 1 if keep_active else 0, ctypes.byref(pages)),
            self._lib,
        )
        return int(pages.value)

    def hook_code(self, callback: Callable[[int, int], int] | None) -> None:
        """Install (or clear when `None`) a code hook `(addr, size) -> int` (`0` = continue)."""
        if callback is None:
            check(self._lib.gndli_emu_set_code_hook(self.handle, None, None), self._lib)
            self._retire_cb(self._code_cb_ref)
            self._code_cb_ref = None
            return

        def _wrap(addr: int, size: int, _ud: int | None) -> int:
            try:
                return int(callback(int(addr), int(size)))
            except BaseException as exc:
                self._hook_exc = exc
                return -1

        c_cb = CODE_CB_TYPE(_wrap)
        check(self._lib.gndli_emu_set_code_hook(self.handle, ctypes.cast(c_cb, c_void_p), None), self._lib)
        self._retire_cb(self._code_cb_ref)
        self._code_cb_ref = c_cb

    def hook_mem(self, callback: Callable[[int, int, bool], int] | None) -> None:
        """Install (or clear when `None`) a memory hook `(addr, size, is_write) -> int`."""
        if callback is None:
            check(self._lib.gndli_emu_set_mem_hook(self.handle, None, None), self._lib)
            self._retire_cb(self._mem_cb_ref)
            self._mem_cb_ref = None
            return

        def _wrap(addr: int, size: int, is_write: int, _ud: int | None) -> int:
            try:
                return int(callback(int(addr), int(size), bool(is_write)))
            except BaseException as exc:
                self._hook_exc = exc
                return -1

        c_cb = MEM_CB_TYPE(_wrap)
        check(self._lib.gndli_emu_set_mem_hook(self.handle, ctypes.cast(c_cb, c_void_p), None), self._lib)
        self._retire_cb(self._mem_cb_ref)
        self._mem_cb_ref = c_cb

    def hook_syscall(
        self,
        callback: Callable[[int, SyscallKind, int], int | tuple[int, int]] | None,
    ) -> None:
        """Install a syscall hook returning `SyscallAction` (or `(SyscallAction.EXIT, code)`)."""
        if callback is None:
            check(self._lib.gndli_emu_set_syscall_hook(self.handle, None, None), self._lib)
            self._retire_cb(self._syscall_cb_ref)
            self._syscall_cb_ref = None
            return

        def _wrap(addr: int, kind: int, vector: int, out_code_p: Any, _ud: int | None) -> int:
            try:
                res = callback(int(addr), SyscallKind(int(kind)), int(vector))
                if isinstance(res, tuple):
                    rc, code = res
                    if out_code_p:
                        out_code_p[0] = int(code)
                    return int(rc)
                return int(res)
            except BaseException as exc:
                self._hook_exc = exc
                return -1

        c_cb = SYSCALL_CB_TYPE(_wrap)
        check(self._lib.gndli_emu_set_syscall_hook(self.handle, ctypes.cast(c_cb, c_void_p), None), self._lib)
        self._retire_cb(self._syscall_cb_ref)
        self._syscall_cb_ref = c_cb

    def hook_userop(
        self,
        callback: Callable[[int, str, list[int], int], int | tuple[int, int]] | None,
    ) -> None:
        """Install a `CALLOTHER` user-op hook `(addr, name, args, out_size) -> rc | (rc, val)`."""
        if callback is None:
            check(self._lib.gndli_emu_set_userop_hook(self.handle, None, None), self._lib)
            self._retire_cb(self._userop_cb_ref)
            self._userop_cb_ref = None
            return

        def _wrap(addr: int, name_p: bytes | None, args_p: Any, nargs: int, out_sz: int, out_val_p: Any, _ud: int | None) -> int:
            try:
                name = name_p.decode("utf-8", errors="replace") if name_p else ""
                args = [int(args_p[i]) for i in range(int(nargs))] if (args_p and nargs) else []
                res = callback(int(addr), name, args, int(out_sz))
                if isinstance(res, tuple):
                    rc, val = res
                    if out_val_p:
                        out_val_p[0] = int(val)
                    return int(rc)
                return int(res)
            except BaseException as exc:
                self._hook_exc = exc
                return -1

        c_cb = USEROP_CB_TYPE(_wrap)
        check(self._lib.gndli_emu_set_userop_hook(self.handle, ctypes.cast(c_cb, c_void_p), None), self._lib)
        self._retire_cb(self._userop_cb_ref)
        self._userop_cb_ref = c_cb

    def set_sanitizers(self, opts: dict[str, Any]) -> None:
        raw = opt_json_cstr(opts)
        if raw is None:
            raise ValueError("opts must be a dict")
        check(self._lib.gndli_emu_set_sanitizers_json(self.handle, raw), self._lib)

    def set_taint_mode(self, mode: TaintMode | int) -> None:
        check(self._lib.gndli_emu_set_taint_mode(self.handle, int(mode)), self._lib)

    def taint_mem(self, addr: int, size: int, tag: int) -> None:
        check(self._lib.gndli_emu_taint_mem(self.handle, addr, size, tag), self._lib)

    def get_mem_taint(self, addr: int, size: int) -> int:
        out = c_u32(0)
        check(self._lib.gndli_emu_get_mem_taint(self.handle, addr, size, ctypes.byref(out)), self._lib)
        return int(out.value)

    def taint_reg(self, name: str, tag: int) -> None:
        check(self._lib.gndli_emu_taint_reg(self.handle, name.encode("utf-8"), tag), self._lib)

    def get_reg_taint(self, name: str) -> int:
        out = c_u32(0)
        check(self._lib.gndli_emu_get_reg_taint(self.handle, name.encode("utf-8"), ctypes.byref(out)), self._lib)
        return int(out.value)

    def configure_safe_mode(
        self,
        *,
        safe_mode: bool | None = None,
        rootfs: str | os.PathLike[str] | bytes | bytearray | memoryview | None = None,
        rootfs_tar_hex: str | None = None,
        net_mode: str | None = None,
        host_fs: bool | None = None,
        sysroot: str | os.PathLike[str] | None = None,
        max_steps: int | None = None,
        timeout_ms: int | None = None,
        max_ram_mb: int | None = None,
        max_vfs_mb: int | None = None,
        max_fds: int | None = None,
        max_procs: int | None = None,
        max_output_bytes: int | None = None,
        deterministic: bool | None = None,
        clear_env: bool | None = None,
        lua_script: str | None = None,
        lua_fuel: int | None = None,
        lua_memfs: bool | None = None,
    ) -> None:
        """Configure canonical Safe Mode, rootfs tarball, mock networking, limits, and Lua hooks."""
        opts = _build_safe_mode_opts(
            safe_mode=safe_mode,
            rootfs=rootfs,
            rootfs_tar_hex=rootfs_tar_hex,
            net_mode=net_mode,
            host_fs=host_fs,
            sysroot=sysroot,
            max_steps=max_steps,
            timeout_ms=timeout_ms,
            max_ram_mb=max_ram_mb,
            max_vfs_mb=max_vfs_mb,
            max_fds=max_fds,
            max_procs=max_procs,
            max_output_bytes=max_output_bytes,
            deterministic=deterministic,
            clear_env=clear_env,
            lua_script=lua_script,
            lua_fuel=lua_fuel,
            lua_memfs=lua_memfs,
        )
        raw = opt_json_cstr(opts)
        if raw is None:
            raise ValueError("configure_safe_mode requires at least one option")
        check(self._lib.gndli_emu_set_safe_mode_json(self.handle, raw), self._lib)

    def load_elf(
        self,
        data: bytes | bytearray | memoryview,
        *,
        argv: list[str] | None = None,
        envp: list[str] | None = None,
        stdin: bytes | None = None,
        stack_size: int | None = None,
        safe_mode: bool | None = None,
        rootfs: str | os.PathLike[str] | bytes | bytearray | memoryview | None = None,
        net_mode: str | None = None,
        host_fs: bool | None = None,
        sysroot: str | os.PathLike[str] | None = None,
        max_steps: int | None = None,
        timeout_ms: int | None = None,
        max_ram_mb: int | None = None,
        max_vfs_mb: int | None = None,
        max_fds: int | None = None,
        max_procs: int | None = None,
        max_output_bytes: int | None = None,
        deterministic: bool | None = None,
        clear_env: bool | None = None,
        lua_script: str | None = None,
        lua_fuel: int | None = None,
        lua_memfs: bool | None = None,
    ) -> dict[str, Any]:
        opts: dict[str, Any] = _build_safe_mode_opts(
            safe_mode=safe_mode,
            rootfs=rootfs,
            net_mode=net_mode,
            host_fs=host_fs,
            sysroot=sysroot,
            max_steps=max_steps,
            timeout_ms=timeout_ms,
            max_ram_mb=max_ram_mb,
            max_vfs_mb=max_vfs_mb,
            max_fds=max_fds,
            max_procs=max_procs,
            max_output_bytes=max_output_bytes,
            deterministic=deterministic,
            clear_env=clear_env,
            lua_script=lua_script,
            lua_fuel=lua_fuel,
            lua_memfs=lua_memfs,
        )
        if argv is not None:
            opts["argv"] = argv
        if envp is not None:
            opts["envp"] = envp
        if stdin is not None:
            opts["stdin_hex"] = stdin.hex()
        if stack_size is not None:
            opts["stack_size"] = stack_size
        buf, length = bytes_arg(data)
        out = c_void_p()
        check(
            self._lib.gndli_emu_load_elf(
                self.handle, ctypes.byref(buf), length, opt_json_cstr(opts if opts else None), ctypes.byref(out)
            ),
            self._lib,
        )
        return dict(take_json(out, self._lib))

    def linux_stdio(self) -> dict[str, Any]:
        out = c_void_p()
        check(self._lib.gndli_emu_linux_stdio_json(self.handle, ctypes.byref(out)), self._lib)
        info = dict(take_json(out, self._lib))
        info["stdout_bytes"] = bytes.fromhex(info.get("stdout_hex", ""))
        info["stderr_bytes"] = bytes.fromhex(info.get("stderr_hex", ""))
        return info


def _build_safe_mode_opts(
    *,
    safe_mode: bool | None = None,
    rootfs: str | os.PathLike[str] | bytes | bytearray | memoryview | None = None,
    rootfs_tar_hex: str | None = None,
    net_mode: str | None = None,
    host_fs: bool | None = None,
    sysroot: str | os.PathLike[str] | None = None,
    max_steps: int | None = None,
    timeout_ms: int | None = None,
    max_ram_mb: int | None = None,
    max_vfs_mb: int | None = None,
    max_fds: int | None = None,
    max_procs: int | None = None,
    max_output_bytes: int | None = None,
    deterministic: bool | None = None,
    clear_env: bool | None = None,
    lua_script: str | None = None,
    lua_fuel: int | None = None,
    lua_memfs: bool | None = None,
) -> dict[str, Any]:
    opts: dict[str, Any] = {}
    if safe_mode is not None:
        opts["safe_mode"] = bool(safe_mode)
    if rootfs is not None:
        if isinstance(rootfs, (bytes, bytearray, memoryview)):
            opts["rootfs_tar_hex"] = bytes(rootfs).hex()
        else:
            opts["rootfs"] = os.fspath(rootfs)
    if rootfs_tar_hex is not None:
        opts["rootfs_tar_hex"] = rootfs_tar_hex
    if net_mode is not None:
        opts["net_mode"] = net_mode
    if host_fs is not None:
        opts["host_fs"] = bool(host_fs)
    if sysroot is not None:
        opts["sysroot"] = os.fspath(sysroot)
    if max_steps is not None:
        opts["max_steps"] = int(max_steps)
    if timeout_ms is not None:
        opts["timeout_ms"] = int(timeout_ms)
    if max_ram_mb is not None:
        opts["max_ram_mb"] = int(max_ram_mb)
    if max_vfs_mb is not None:
        opts["max_vfs_mb"] = int(max_vfs_mb)
    if max_fds is not None:
        opts["max_fds"] = int(max_fds)
    if max_procs is not None:
        opts["max_procs"] = int(max_procs)
    if max_output_bytes is not None:
        opts["max_output_bytes"] = int(max_output_bytes)
    if deterministic is not None:
        opts["deterministic"] = bool(deterministic)
    if clear_env is not None:
        opts["clear_env"] = bool(clear_env)
    if lua_script is not None:
        opts["lua_script"] = lua_script
    if lua_fuel is not None:
        opts["lua_fuel"] = int(lua_fuel)
    if lua_memfs is not None:
        opts["lua_memfs"] = bool(lua_memfs)
    return opts

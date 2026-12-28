# SPDX-License-Identifier: MIT OR Apache-2.0
"""High-level `Session` wrapper over the 25-export `gndli-ffi` analysis & MCP ABI."""

from __future__ import annotations

import base64
import ctypes
import json
import os
from collections.abc import Callable
from typing import Any

from ._ffi import (
    FUNC_CB_TYPE,
    GndliError,
    GndliStatus,
    SandboxMode,
    bytes_arg,
    c_u64,
    c_usize,
    c_void_p,
    check,
    opt_cstr,
    opt_json_cstr,
    resolve_lib,
    take_json,
    take_string,
)

# 6 MiB base64-expands to 8 MiB (MCP `MAX_LINE_BYTES`); reserve 16 KiB raw (~21 KiB base64)
# for the JSON-RPC envelope and optional directory arguments.
MAX_LOADER_PLAN_RAW_BYTES = 6 * 1024 * 1024 - 16 * 1024
_MAX_RETAINED_PLAN_BYTES = MAX_LOADER_PLAN_RAW_BYTES


class Session:
    """Isolated Gondeli binary-analysis session backed by an opaque generational handle."""

    def __init__(self, *, lib: ctypes.CDLL | None = None) -> None:
        self._lib = resolve_lib(lib)
        out = c_u64(0)
        check(self._lib.gndli_session_new(ctypes.byref(out)), self._lib)
        self._handle = int(out.value)
        self._mcp_seq = 0
        self._last_loaded_bytes: bytes | None = None

    @property
    def handle(self) -> int:
        """Return the opaque generational FFI handle (raises if closed)."""
        if self._handle == 0:
            raise ValueError("Session is closed")
        return self._handle

    def close(self) -> None:
        """Release the underlying native session handle (idempotent)."""
        self._last_loaded_bytes = None
        if self._handle != 0:
            h = self._handle
            self._handle = 0
            check(self._lib.gndli_session_free(h), self._lib)

    def __enter__(self) -> Session:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except (GndliError, OSError, AttributeError, TypeError):
            pass

    def set_sleigh_dir(self, path: str | os.PathLike[str]) -> None:
        check(self._lib.gndli_session_set_sleigh_dir(self.handle, os.fspath(path).encode("utf-8")), self._lib)

    def set_cache_dir(self, path: str | os.PathLike[str]) -> None:
        check(self._lib.gndli_session_set_cache_dir(self.handle, os.fspath(path).encode("utf-8")), self._lib)

    def set_no_decompile(self, forbid: bool = True) -> None:
        """Monotonically enable (`True`) or assert (`False`) `--no-decompile` (strict `bool`)."""
        if not isinstance(forbid, bool):
            raise TypeError(f"`forbid` must be a bool, got {type(forbid).__name__}")
        check(self._lib.gndli_session_set_no_decompile(self.handle, 1 if forbid else 0), self._lib)

    def set_sandbox_mode(self, mode: SandboxMode | int) -> None:
        """Monotonically tighten the session sandbox mode (`STANDARD` -> `SECURE`)."""
        if isinstance(mode, bool):
            raise TypeError("`mode` must be a SandboxMode or int, not bool")
        raw = int(mode)
        if raw < 0 or raw > 0xFFFF_FFFF:
            raise ValueError(f"sandbox mode {raw} out of uint32 range")
        check(self._lib.gndli_session_set_sandbox_mode(self.handle, raw), self._lib)

    def load_bytes(self, data: bytes | bytearray | memoryview, opts: dict[str, Any] | None = None) -> dict[str, Any]:
        """Load an ELF/PE/Mach-O/raw binary buffer into the session's `ProgramDb`."""
        buf, length = bytes_arg(data)
        out = c_void_p()
        check(
            self._lib.gndli_load_bytes(self.handle, ctypes.byref(buf), length, opt_json_cstr(opts), ctypes.byref(out)),
            self._lib,
        )
        self._last_loaded_bytes = bytes(data) if length <= _MAX_RETAINED_PLAN_BYTES else None
        return dict(take_json(out, self._lib))

    def load_isa_gisa(self, data: bytes | bytearray | memoryview) -> None:
        buf, length = bytes_arg(data)
        check(self._lib.gndli_load_isa_gisa(self.handle, ctypes.byref(buf), length), self._lib)

    def project_info(self) -> dict[str, Any]:
        out = c_void_p()
        check(self._lib.gndli_project_info_json(self.handle, ctypes.byref(out)), self._lib)
        return dict(take_json(out, self._lib))

    def list_functions(self, offset: int = 0, limit: int = 1000) -> dict[str, Any]:
        out = c_void_p()
        check(self._lib.gndli_list_functions_json(self.handle, offset, limit, ctypes.byref(out)), self._lib)
        return dict(take_json(out, self._lib))

    def disasm(self, target: str, count: int = 32) -> dict[str, Any]:
        out = c_void_p()
        check(self._lib.gndli_disasm_json(self.handle, target.encode("utf-8"), count, ctypes.byref(out)), self._lib)
        return dict(take_json(out, self._lib))

    def decompile(self, target: str, fmt: str = "c") -> dict[str, Any]:
        out = c_void_p()
        check(
            self._lib.gndli_decompile_json(self.handle, target.encode("utf-8"), opt_cstr(fmt), ctypes.byref(out)),
            self._lib,
        )
        return dict(take_json(out, self._lib))

    def format_ir(self, target: str, mode: str = "opt") -> dict[str, Any]:
        out = c_void_p()
        check(
            self._lib.gndli_format_ir_json(self.handle, target.encode("utf-8"), opt_cstr(mode), ctypes.byref(out)),
            self._lib,
        )
        return dict(take_json(out, self._lib))

    def cwe_scan(self) -> dict[str, Any]:
        out = c_void_p()
        check(self._lib.gndli_cwe_scan_json(self.handle, ctypes.byref(out)), self._lib)
        return dict(take_json(out, self._lib))

    def pattern_scan(
        self,
        pattern: str,
        *,
        executable_only: bool = False,
        max_matches: int | None = None,
        align: int = 1,
    ) -> dict[str, Any]:
        """Scan loaded segments for an IDA/YARA-style masked-byte pattern."""
        if "\x00" in pattern:
            raise ValueError("`pattern` must not contain NUL bytes")
        opts: dict[str, Any] = {}
        if executable_only:
            opts["executable_only"] = True
        if max_matches is not None:
            if isinstance(max_matches, bool) or not isinstance(max_matches, int) or max_matches < 0:
                raise ValueError(f"invalid max_matches: {max_matches!r}")
            opts["max_matches"] = max_matches
        if align != 1:
            if isinstance(align, bool) or not isinstance(align, int) or align < 0:
                raise ValueError(f"invalid align: {align!r}")
            opts["align"] = align
        out = c_void_p()
        check(
            self._lib.gndli_pattern_scan_json(
                self.handle,
                pattern.encode("utf-8"),
                opt_json_cstr(opts if opts else None),
                ctypes.byref(out),
            ),
            self._lib,
        )
        return dict(take_json(out, self._lib))

    def run_gndql(self, query: str) -> dict[str, Any]:
        out = c_void_p()
        check(self._lib.gndli_run_gndql_json(self.handle, query.encode("utf-8"), ctypes.byref(out)), self._lib)
        return dict(take_json(out, self._lib))

    def set_symbol(self, addr: int, name: str) -> int:
        out = c_u64(0)
        check(self._lib.gndli_set_symbol(self.handle, addr, name.encode("utf-8"), ctypes.byref(out)), self._lib)
        return int(out.value)

    def emu_run(self, opts: dict[str, Any] | None = None) -> dict[str, Any]:
        out = c_void_p()
        check(self._lib.gndli_emu_run_json(self.handle, opt_json_cstr(opts), ctypes.byref(out)), self._lib)
        return dict(take_json(out, self._lib))

    def diff_bsim(self, other: Session, opts: dict[str, Any] | None = None) -> dict[str, Any]:
        out = c_void_p()
        check(
            self._lib.gndli_diff_bsim_json(self.handle, other.handle, opt_json_cstr(opts), ctypes.byref(out)),
            self._lib,
        )
        return dict(take_json(out, self._lib))

    def apply_migration(self, target: Session, opts: dict[str, Any] | None = None) -> dict[str, Any]:
        out = c_void_p()
        check(
            self._lib.gndli_apply_migration_json(self.handle, target.handle, opt_json_cstr(opts), ctypes.byref(out)),
            self._lib,
        )
        return dict(take_json(out, self._lib))

    def for_each_function(self, callback: Callable[[int, int, int, str], int]) -> tuple[int, int]:
        stashed: list[BaseException] = []

        def _trampoline(fid: int, entry: int, size: int, name_ptr: bytes | None, _ud: int | None) -> int:
            try:
                name = name_ptr.decode("utf-8", errors="replace") if name_ptr else ""
                return int(callback(fid, entry, size, name))
            except BaseException as exc:
                stashed.append(exc)
                return -1

        c_cb = FUNC_CB_TYPE(_trampoline)
        visited = c_usize(0)
        rc = int(self._lib.gndli_for_each_function(self.handle, c_cb, None, ctypes.byref(visited)))
        if stashed:
            raise stashed[0]
        if rc < 0:
            check(rc, self._lib)
        return rc, int(visited.value)

    def mcp_dispatch(self, request: dict[str, Any] | str) -> dict[str, Any] | None:
        """Dispatch a raw JSON-RPC 2.0 MCP request and return the decoded response (or `None`)."""
        payload = request if isinstance(request, str) else json.dumps(request)
        out = c_void_p()
        check(self._lib.gndli_mcp_dispatch_json(self.handle, payload.encode("utf-8"), ctypes.byref(out)), self._lib)
        text = take_string(out, self._lib)
        return json.loads(text) if text else None

    def call_mcp(
        self,
        tool: str,
        args: dict[str, Any] | None = None,
        *,
        compact: bool | None = None,
    ) -> Any:
        """Invoke an MCP tool (`tools/call`) on this session and return its decoded JSON payload.

        Raises `GndliError` if the server returns a JSON-RPC error or sets `result.isError`.
        """
        if not tool or not tool.strip():
            raise ValueError("`tool` must be a non-empty string")
        self._mcp_seq += 1
        arguments: dict[str, Any] = dict(args) if args is not None else {}
        if compact is not None:
            arguments["compact"] = compact
        resp = self.mcp_dispatch({
            "jsonrpc": "2.0",
            "id": self._mcp_seq,
            "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        })
        if resp is None:
            raise GndliError(int(GndliStatus.RUNTIME_ERROR), f"MCP tool `{tool}` returned no response")
        if "error" in resp and resp["error"] is not None:
            err = resp["error"]
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            raise GndliError(int(GndliStatus.RUNTIME_ERROR), msg)
        result = resp.get("result")
        if not isinstance(result, dict):
            return result
        content = result.get("content")
        text: str | None = None
        if isinstance(content, list) and content:
            first = content[0]
            if isinstance(first, dict) and isinstance(first.get("text"), str):
                text = first["text"]
        if result.get("isError"):
            raise GndliError(int(GndliStatus.RUNTIME_ERROR), text or f"MCP tool `{tool}` failed")
        if text is None:
            return result
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text

    def import_types(
        self,
        path: str | os.PathLike[str] | None = None,
        *,
        header: str | None = None,
        base64_data: str | None = None,
        auto: bool = False,
        type_archive_dir: str | os.PathLike[str] | None = None,
        apply_to_functions: bool | None = None,
        max_types: int | None = None,
    ) -> dict[str, Any]:
        """Import a C header (`.h`) or Ghidra `.gdt` archive into the active session.

        Wraps MCP `project` (`action="import_types"`). Pass one of `path`, `header`,
        `base64_data`, or `auto=True`.
        """
        params: dict[str, Any] = {"action": "import_types"}
        if path is not None:
            params["path"] = os.fspath(path)
        if header is not None:
            params["header"] = header
        if base64_data is not None:
            params["base64"] = base64_data
        if auto:
            params["auto"] = True
        if type_archive_dir is not None:
            params["type_archive_dir"] = os.fspath(type_archive_dir)
        if apply_to_functions is not None:
            params["apply_to_functions"] = apply_to_functions
        if max_types is not None:
            params["max_types"] = max_types
        return dict(self.call_mcp("project", params))

    def loader_plan(
        self,
        data: bytes | bytearray | memoryview | None = None,
        *,
        path: str | os.PathLike[str] | None = None,
        sleigh_dir: str | os.PathLike[str] | None = None,
        type_archive_dir: str | os.PathLike[str] | None = None,
    ) -> dict[str, Any]:
        """Compute a recommended `LoaderAgent` load plan for `data`, `path`, or the loaded binary.

        Wraps MCP `agents` (`action="loader_plan"`). When neither `data` nor `path` is passed,
        reuses the bytes from the most recent `load_bytes()` call (up to `MAX_LOADER_PLAN_RAW_BYTES`).
        """
        params: dict[str, Any] = {"action": "loader_plan"}
        if path is not None and data is not None:
            raise ValueError("specify at most one of `data` or `path`")
        if path is not None:
            params["path"] = os.fspath(path)
        else:
            if data is not None:
                nbytes = len(data)
                if isinstance(data, memoryview):
                    nbytes = data.nbytes
                if nbytes > MAX_LOADER_PLAN_RAW_BYTES:
                    raise ValueError(
                        f"`data` length {nbytes} exceeds MAX_LOADER_PLAN_RAW_BYTES "
                        f"({MAX_LOADER_PLAN_RAW_BYTES} bytes before base64 expansion); pass `path=` instead"
                    )
                raw: bytes | None = bytes(data)
            else:
                raw = self._last_loaded_bytes
            if raw is None:
                raise ValueError(
                    "specify `data` or `path` (or call `load_bytes` with at most "
                    f"{MAX_LOADER_PLAN_RAW_BYTES} bytes first)"
                )
            if len(raw) > MAX_LOADER_PLAN_RAW_BYTES:
                raise ValueError(
                    f"`data` length {len(raw)} exceeds MAX_LOADER_PLAN_RAW_BYTES "
                    f"({MAX_LOADER_PLAN_RAW_BYTES} bytes before base64 expansion); pass `path=` instead"
                )
            params["base64"] = base64.b64encode(raw).decode("ascii")
        if sleigh_dir is not None:
            params["sleigh_dir"] = os.fspath(sleigh_dir)
        if type_archive_dir is not None:
            params["type_archive_dir"] = os.fspath(type_archive_dir)
        return dict(self.call_mcp("agents", params))

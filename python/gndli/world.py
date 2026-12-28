# SPDX-License-Identifier: MIT OR Apache-2.0
"""Multi-machine deterministic `World`, snapshot, and sub-snapshot bindings."""

from __future__ import annotations

import ctypes
import json
import os
from collections.abc import Mapping
from typing import Any

from ._ffi import (
    GNDLI_MAX_FFI_BYTES,
    GndliError,
    bytes_arg,
    c_i32,
    c_u64,
    c_usize,
    c_void_p,
    check,
    opt_cstr,
    resolve_lib,
    take_json,
)


def _encode_json_or_str(value: str | Mapping[str, Any]) -> bytes:
    if isinstance(value, Mapping):
        return json.dumps(dict(value)).encode("utf-8")
    return value.encode("utf-8")


class WorldSnapshot:
    """Opaque portable full-world snapshot handle."""

    def __init__(self, handle: int, lib: ctypes.CDLL) -> None:
        self._handle = handle
        self._lib = lib

    @classmethod
    def from_bytes(
        cls,
        data: bytes | bytearray | memoryview,
        *,
        lib: ctypes.CDLL | None = None,
    ) -> WorldSnapshot:
        """Deserialize and authenticate a full-world snapshot from raw bytes."""
        handle_lib = resolve_lib(lib)
        buf, length = bytes_arg(data)
        out = c_u64(0)
        check(
            handle_lib.gndli_world_snapshot_from_bytes(
                ctypes.byref(buf), length, ctypes.byref(out)
            ),
            handle_lib,
        )
        raw = int(out.value)
        try:
            return cls(raw, handle_lib)
        except BaseException:
            if raw != 0:
                handle_lib.gndli_world_snapshot_free(raw)
            raise

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise ValueError("WorldSnapshot is closed")
        return self._handle

    def to_bytes(self) -> bytes:
        """Serialize this snapshot into its authenticated portable byte encoding."""
        h = self.handle
        out_len = c_usize(0)
        check(
            self._lib.gndli_world_snapshot_to_bytes(h, None, 0, ctypes.byref(out_len)),
            self._lib,
        )
        size = int(out_len.value)
        if size == 0:
            return b""
        buf = ctypes.create_string_buffer(size)
        written = c_usize(0)
        check(
            self._lib.gndli_world_snapshot_to_bytes(
                h, ctypes.byref(buf), size, ctypes.byref(written)
            ),
            self._lib,
        )
        return buf.raw[: int(written.value)]

    def close(self) -> None:
        if self._handle != 0:
            h = self._handle
            self._handle = 0
            check(self._lib.gndli_world_snapshot_free(h), self._lib)

    def __enter__(self) -> WorldSnapshot:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except (GndliError, OSError, AttributeError, TypeError):
            pass


class WorldSubSnapshot:
    """Opaque world-bound sub-snapshot handle (`machine`, `cluster`, or `chip`)."""

    def __init__(self, handle: int, kind: str, lib: ctypes.CDLL) -> None:
        self._handle = handle
        self.kind = kind
        self._lib = lib

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise ValueError("WorldSubSnapshot is closed")
        return self._handle

    def close(self) -> None:
        if self._handle != 0:
            h = self._handle
            self._handle = 0
            check(self._lib.gndli_world_sub_snapshot_free(h), self._lib)

    def __enter__(self) -> WorldSubSnapshot:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except (GndliError, OSError, AttributeError, TypeError):
            pass


class WorldMachineSnapshot(WorldSubSnapshot):
    """Typed subclass for per-machine world sub-snapshots."""

    def __init__(self, handle: int, lib: ctypes.CDLL) -> None:
        super().__init__(handle, "machine", lib)


class WorldClusterSnapshot(WorldSubSnapshot):
    """Typed subclass for per-cluster world sub-snapshots."""

    def __init__(self, handle: int, lib: ctypes.CDLL) -> None:
        super().__init__(handle, "cluster", lib)


class WorldChipSnapshot(WorldSubSnapshot):
    """Typed subclass for per-chip world sub-snapshots."""

    def __init__(self, handle: int, lib: ctypes.CDLL) -> None:
        super().__init__(handle, "chip", lib)


class World:
    """Deterministic multi-machine emulation world backed by `WorldRuntime`."""

    def __init__(
        self,
        *,
        quantum_ps: int = 0,
        lib: ctypes.CDLL | None = None,
        _handle: int | None = None,
    ) -> None:
        self._lib = resolve_lib(lib)
        self._handle = 0
        if _handle is not None:
            self._handle = _handle
            return
        out = c_u64(0)
        check(self._lib.gndli_world_new(quantum_ps, ctypes.byref(out)), self._lib)
        raw = int(out.value)
        try:
            self._handle = raw
        except BaseException:
            if raw != 0:
                self._lib.gndli_world_free(raw)
            raise

    @classmethod
    def from_spec(
        cls,
        spec: str | Mapping[str, Any],
        *,
        sleigh_dir: str | os.PathLike[str] | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        lib: ctypes.CDLL | None = None,
    ) -> World:
        """Create a world from a JSON or TOML `WorldSpec` string or mapping.

        `sleigh_dir` may be omitted for empty/boardless specs.
        """
        handle_lib = resolve_lib(lib)
        spec_bytes = _encode_json_or_str(spec)
        out = c_u64(0)
        check(
            handle_lib.gndli_world_from_spec_json(
                spec_bytes,
                opt_cstr(sleigh_dir),
                opt_cstr(cache_dir),
                ctypes.byref(out),
            ),
            handle_lib,
        )
        raw = int(out.value)
        try:
            return cls(lib=handle_lib, _handle=raw)
        except BaseException:
            if raw != 0:
                handle_lib.gndli_world_free(raw)
            raise

    @classmethod
    def from_spec_json(
        cls,
        spec: str | Mapping[str, Any],
        *,
        sleigh_dir: str | os.PathLike[str] | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        lib: ctypes.CDLL | None = None,
    ) -> World:
        """Alias for `World.from_spec` (accepts JSON, TOML, or a mapping)."""
        return cls.from_spec(spec, sleigh_dir=sleigh_dir, cache_dir=cache_dir, lib=lib)

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise ValueError("World is closed")
        return self._handle

    def close(self) -> None:
        if self._handle != 0:
            h = self._handle
            check(self._lib.gndli_world_free(h), self._lib)
            self._handle = 0

    def __enter__(self) -> World:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except (GndliError, OSError, AttributeError, TypeError):
            pass

    def status(self) -> dict[str, Any]:
        """Return the current `WorldStatus` JSON object."""
        out = c_void_p()
        check(self._lib.gndli_world_status_json(self.handle, ctypes.byref(out)), self._lib)
        return dict(take_json(out, self._lib))

    def start(self) -> None:
        """Start (un-stop) world scheduling."""
        check(self._lib.gndli_world_start(self.handle), self._lib)

    def stop(self) -> None:
        """Stop world scheduling."""
        check(self._lib.gndli_world_stop(self.handle), self._lib)

    def is_stopped(self) -> bool:
        """Return `True` if world scheduling is currently stopped."""
        out = c_i32(0)
        check(self._lib.gndli_world_is_stopped(self.handle, ctypes.byref(out)), self._lib)
        return bool(out.value)

    def reset(self) -> None:
        """Reset the entire world and discard buffered UART TX output."""
        check(self._lib.gndli_world_reset(self.handle), self._lib)

    def run_quanta(self, max_quanta: int) -> dict[str, Any]:
        """Run all unpaused machines and user nodes for up to `max_quanta` quanta."""
        out = c_void_p()
        check(
            self._lib.gndli_world_run_quanta(self.handle, max_quanta, ctypes.byref(out)),
            self._lib,
        )
        return dict(take_json(out, self._lib))

    def reverse_quantum(self, count: int = 1) -> dict[str, Any]:
        """Step backward by `count` quanta in this world's deterministic TTD timeline."""
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"count must be a non-negative int, got {count!r}")
        out = c_void_p()
        check(
            self._lib.gndli_world_reverse_quantum_json(self.handle, count, ctypes.byref(out)),
            self._lib,
        )
        return dict(take_json(out, self._lib))

    def step_world(self, quanta: int = 1) -> dict[str, Any]:
        """Step the world by `quanta` quanta (preserving the stopped flag)."""
        out = c_void_p()
        check(
            self._lib.gndli_world_step_world(self.handle, quanta, ctypes.byref(out)),
            self._lib,
        )
        return dict(take_json(out, self._lib))

    def step_machine(self, machine: str, quanta: int = 1) -> dict[str, Any]:
        """Step a single named machine in isolation for `quanta` quanta."""
        out = c_void_p()
        check(
            self._lib.gndli_world_step_machine(
                self.handle, machine.encode("utf-8"), quanta, ctypes.byref(out)
            ),
            self._lib,
        )
        return dict(take_json(out, self._lib))

    def step_chip(self, machine: str, chip_id: int, insns: int = 1) -> dict[str, Any]:
        """Step a single chip on `machine` in isolation for up to `insns` instructions."""
        out = c_void_p()
        check(
            self._lib.gndli_world_step_chip(
                self.handle, machine.encode("utf-8"), chip_id, insns, ctypes.byref(out)
            ),
            self._lib,
        )
        return dict(take_json(out, self._lib))

    def pause_machine(self, machine: str) -> None:
        """Pause a named machine."""
        check(self._lib.gndli_world_pause_machine(self.handle, machine.encode("utf-8")), self._lib)

    def resume_machine(self, machine: str) -> None:
        """Resume a named machine."""
        check(
            self._lib.gndli_world_resume_machine(self.handle, machine.encode("utf-8")),
            self._lib,
        )

    def pause_cluster(self, machine: str, cluster: str) -> None:
        """Pause a named cluster on `machine`."""
        check(
            self._lib.gndli_world_pause_cluster(
                self.handle, machine.encode("utf-8"), cluster.encode("utf-8")
            ),
            self._lib,
        )

    def resume_cluster(self, machine: str, cluster: str) -> None:
        """Resume a named cluster on `machine`."""
        check(
            self._lib.gndli_world_resume_cluster(
                self.handle, machine.encode("utf-8"), cluster.encode("utf-8")
            ),
            self._lib,
        )

    def pause_chip(self, machine: str, chip_id: int) -> None:
        """Pause a single chip on `machine`."""
        check(
            self._lib.gndli_world_pause_chip(self.handle, machine.encode("utf-8"), chip_id),
            self._lib,
        )

    def resume_chip(self, machine: str, chip_id: int) -> None:
        """Resume a single chip on `machine`."""
        check(
            self._lib.gndli_world_resume_chip(self.handle, machine.encode("utf-8"), chip_id),
            self._lib,
        )

    def set_link_profile(
        self, switch_name: str, port: int, profile: str | Mapping[str, Any]
    ) -> None:
        """Update the `NetLinkProfile` for `(switch_name, port)` from a dict or JSON string."""
        check(
            self._lib.gndli_world_set_link_profile_json(
                self.handle,
                switch_name.encode("utf-8"),
                port,
                _encode_json_or_str(profile),
            ),
            self._lib,
        )

    def serial_write(
        self, machine: str, chip_id: int, data: bytes | bytearray | memoryview
    ) -> int:
        """Push `data` into the UART RX queue of `(machine, chip_id)` and return bytes accepted."""
        buf, length = bytes_arg(data)
        written = c_usize(0)
        check(
            self._lib.gndli_world_serial_write(
                self.handle,
                machine.encode("utf-8"),
                chip_id,
                ctypes.byref(buf),
                length,
                ctypes.byref(written),
            ),
            self._lib,
        )
        return int(written.value)

    def serial_drain(
        self, machine: str, chip_id: int, max_bytes: int | None = None
    ) -> bytes:
        """Drain buffered UART TX bytes for `(machine, chip_id)` without losing unread bytes."""
        h = self.handle
        m_bytes = machine.encode("utf-8")
        if max_bytes is None:
            out_len = c_usize(0)
            check(
                self._lib.gndli_world_serial_drain(
                    h, m_bytes, chip_id, None, 0, ctypes.byref(out_len)
                ),
                self._lib,
            )
            cap = int(out_len.value)
            if cap == 0:
                return b""
        else:
            if max_bytes < 0 or max_bytes > GNDLI_MAX_FFI_BYTES:
                raise ValueError(f"max_bytes {max_bytes} out of range 0..={GNDLI_MAX_FFI_BYTES}")
            if max_bytes == 0:
                return b""
            cap = max_bytes
        buf = ctypes.create_string_buffer(cap)
        copied = c_usize(0)
        check(
            self._lib.gndli_world_serial_drain(
                h, m_bytes, chip_id, ctypes.byref(buf), cap, ctypes.byref(copied)
            ),
            self._lib,
        )
        return buf.raw[: int(copied.value)]

    def snapshot(self) -> WorldSnapshot:
        """Capture an atomic portable full-world snapshot."""
        out = c_u64(0)
        check(self._lib.gndli_world_snapshot(self.handle, ctypes.byref(out)), self._lib)
        raw = int(out.value)
        try:
            return WorldSnapshot(raw, self._lib)
        except BaseException:
            if raw != 0:
                self._lib.gndli_world_snapshot_free(raw)
            raise

    def restore(self, snap: WorldSnapshot) -> None:
        """Restore the entire world from `snap`."""
        check(self._lib.gndli_world_restore(self.handle, snap.handle), self._lib)

    def snapshot_machine(self, machine: str) -> WorldMachineSnapshot:
        """Capture a world-bound snapshot of `machine`."""
        out = c_u64(0)
        check(
            self._lib.gndli_world_snapshot_machine(
                self.handle, machine.encode("utf-8"), ctypes.byref(out)
            ),
            self._lib,
        )
        raw = int(out.value)
        try:
            return WorldMachineSnapshot(raw, self._lib)
        except BaseException:
            if raw != 0:
                self._lib.gndli_world_sub_snapshot_free(raw)
            raise

    def restore_machine(self, machine: str, snap: WorldSubSnapshot) -> None:
        """Restore `machine` from a machine sub-snapshot captured from this world."""
        check(
            self._lib.gndli_world_restore_machine(
                self.handle, machine.encode("utf-8"), snap.handle
            ),
            self._lib,
        )

    def snapshot_cluster(self, machine: str, cluster: str) -> WorldClusterSnapshot:
        """Capture a world-bound snapshot of `cluster` on `machine`."""
        out = c_u64(0)
        check(
            self._lib.gndli_world_snapshot_cluster(
                self.handle,
                machine.encode("utf-8"),
                cluster.encode("utf-8"),
                ctypes.byref(out),
            ),
            self._lib,
        )
        raw = int(out.value)
        try:
            return WorldClusterSnapshot(raw, self._lib)
        except BaseException:
            if raw != 0:
                self._lib.gndli_world_sub_snapshot_free(raw)
            raise

    def restore_cluster(self, machine: str, cluster: str, snap: WorldSubSnapshot) -> None:
        """Restore `cluster` on `machine` from a cluster sub-snapshot captured from this world."""
        check(
            self._lib.gndli_world_restore_cluster(
                self.handle,
                machine.encode("utf-8"),
                cluster.encode("utf-8"),
                snap.handle,
            ),
            self._lib,
        )

    def snapshot_chip(self, machine: str, chip_id: int) -> WorldChipSnapshot:
        """Capture a world-bound snapshot of `chip_id` on `machine`."""
        out = c_u64(0)
        check(
            self._lib.gndli_world_snapshot_chip(
                self.handle, machine.encode("utf-8"), chip_id, ctypes.byref(out)
            ),
            self._lib,
        )
        raw = int(out.value)
        try:
            return WorldChipSnapshot(raw, self._lib)
        except BaseException:
            if raw != 0:
                self._lib.gndli_world_sub_snapshot_free(raw)
            raise

    def restore_chip(self, machine: str, chip_id: int, snap: WorldSubSnapshot) -> None:
        """Restore `chip_id` on `machine` from a chip sub-snapshot captured from this world."""
        check(
            self._lib.gndli_world_restore_chip(
                self.handle, machine.encode("utf-8"), chip_id, snap.handle
            ),
            self._lib,
        )

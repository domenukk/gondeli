# SPDX-License-Identifier: MIT OR Apache-2.0
"""Wave 23 Safe Mode tests for Python `gndli.Emulator` untrusted execution & Lua hooking."""

from __future__ import annotations

import io
import struct
import tarfile
import tempfile
import unittest

from gndli import Emulator, GndliError

CODE_VA = 0x0040_1000
DATA_VA = 0x0040_2000
BUF_VA = 0x0040_2800


def _make_x64_elf(code: bytes, data: bytes = b"") -> bytes:
    assert len(code) <= 0x1000
    assert len(data) <= 0x0800
    img = bytearray(0x3000)
    img[0:4] = b"\x7fELF"
    img[4] = 2  # 64-bit
    img[5] = 1  # little-endian
    img[6] = 1  # version
    struct.pack_into("<HHIQQQ", img, 16, 2, 62, 1, CODE_VA, 64, 0)
    struct.pack_into("<HHH", img, 52, 64, 56, 2)
    # PT_LOAD RX (code) and PT_LOAD RW (data)
    struct.pack_into("<IIQQQQQQ", img, 64, 1, 5, 0x1000, CODE_VA, CODE_VA, 0x1000, 0x1000, 0x1000)
    struct.pack_into(
        "<IIQQQQQQ", img, 64 + 56, 1, 6, 0x2000, DATA_VA, DATA_VA, 0x1000, 0x1000, 0x1000
    )
    img[0x1000 : 0x1000 + len(code)] = code
    img[0x2000 : 0x2000 + len(data)] = data
    return bytes(img)


def _mov64(reg: int, imm: int) -> bytes:
    rex = 0x49 if reg >= 8 else 0x48
    return bytes([rex, 0xB8 + (reg & 7)]) + struct.pack("<Q", imm & 0xFFFF_FFFF_FFFF_FFFF)


def _exit_imm(status: int) -> bytes:
    return _mov64(0, 231) + _mov64(7, status) + b"\x0f\x05"


def _exit_from_rax() -> bytes:
    return b"\x48\x89\xc7" + _mov64(0, 231) + b"\x0f\x05"


def _make_tar(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, content in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(content)
            info.mode = 0o755
            tf.addfile(info, io.BytesIO(content))
    return buf.getvalue()


def _socket_htons(port: int) -> int:
    return ((port & 0xFF) << 8) | ((port >> 8) & 0xFF)


class TestSafeUntrustedPythonEmu(unittest.TestCase):
    def test_safe_mode_fail_closed_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with Emulator("x86_64", safe_mode=True) as emu:
                # JIT is strictly forbidden in safe mode.
                with self.assertRaises(GndliError):
                    emu.set_jit(True)
                # Downgrading safe_mode is forbidden.
                with self.assertRaises(GndliError):
                    emu.configure_safe_mode(safe_mode=False)
                # Host network and host FS are forbidden.
                with self.assertRaises(GndliError):
                    emu.configure_safe_mode(net_mode="host")
                with self.assertRaises(GndliError):
                    emu.configure_safe_mode(host_fs=True)
                with self.assertRaises(GndliError):
                    emu.configure_safe_mode(sysroot=tmpdir)
                # Excessive RAM / VFS caps rejected.
                with self.assertRaises(GndliError):
                    emu.configure_safe_mode(max_ram_mb=2048)
                with self.assertRaises(GndliError):
                    emu.configure_safe_mode(max_vfs_mb=1024)
                # Malicious Lua sandbox escape attempts rejected at load time.
                for bad_lua in (
                    "os.execute('id')",
                    "io.open('/etc/passwd', 'r')",
                    "boajit.compile('x')",
                    "boajit['compile']('x')",
                ):
                    with self.assertRaises(GndliError):
                        emu.configure_safe_mode(lua_script=bad_lua)

        # Constructor with net_mode='host' + safe_mode=True fails closed immediately.
        with self.assertRaises(GndliError):
            Emulator("x86_64", safe_mode=True, net_mode="host")

    def test_safe_mode_blocks_host_passwd_and_reads_rootfs_tar(self) -> None:
        # 1. Guest attempts openat(AT_FDCWD, "/etc/passwd", O_RDONLY); exits 42 if opened, 0 if denied.
        exit_bad = _exit_imm(42)
        code = (
            _mov64(0, 257)
            + _mov64(7, -100)
            + _mov64(6, DATA_VA)
            + _mov64(2, 0)
            + _mov64(10, 0)
            + b"\x0f\x05"
            + b"\x48\x85\xc0\x78"
            + bytes([len(exit_bad)])
            + exit_bad
            + _exit_imm(0)
        )
        elf = _make_x64_elf(code, b"/etc/passwd\x00")
        with Emulator("x86_64", safe_mode=True, max_steps=100_000, timeout_ms=5_000) as emu:
            emu.load_elf(elf)
            res = emu.run()
            self.assertEqual(res["exit_code"], 0)

        # 2. Guest reads `/data/msg.txt` from an in-memory `--rootfs` tarball (zero host writes).
        read_code = (
            _mov64(0, 257)
            + _mov64(7, -100)
            + _mov64(6, DATA_VA)
            + _mov64(2, 0)
            + _mov64(10, 0)
            + b"\x0f\x05"
            + b"\x48\x89\xc7"
            + _mov64(0, 0)
            + _mov64(6, BUF_VA)
            + _mov64(2, 32)
            + b"\x0f\x05"
            + b"\x48\x89\xc2"
            + _mov64(0, 1)
            + _mov64(7, 1)
            + _mov64(6, BUF_VA)
            + b"\x0f\x05"
            + _exit_imm(0)
        )
        read_elf = _make_x64_elf(read_code, b"/data/msg.txt\x00")
        rootfs_bytes = _make_tar({"bin/app": read_elf, "data/msg.txt": b"PY_SAFE_VFS\n"})

        with Emulator(
            "x86_64",
            safe_mode=True,
            rootfs=rootfs_bytes,
            max_vfs_mb=8,
            max_ram_mb=32,
        ) as emu:
            emu.load_elf(b"", argv=["/bin/app"])
            res = emu.run()
            self.assertEqual(res["exit_code"], 0)
            stdio = emu.linux_stdio()
            self.assertEqual(stdio["stdout"], "PY_SAFE_VFS\n")

        # 3. Tar-slip `../escape` archive is rejected fail-closed.
        slip_tar = _make_tar({"../escape.txt": b"nope"})
        with Emulator("x86_64", safe_mode=True, rootfs=slip_tar) as emu:
            with self.assertRaises(GndliError):
                emu.load_elf(read_elf)

    def test_safe_mode_bounds_infinite_loop_and_oom(self) -> None:
        spin_elf = _make_x64_elf(b"\xeb\xfe")
        with Emulator("x86_64", safe_mode=True, max_steps=300) as emu:
            emu.load_elf(spin_elf)
            res = emu.run(1_000_000)
            self.assertIn("step", res["exit"].lower())
            self.assertLessEqual(res["icount"], 500)

        with Emulator("x86_64", safe_mode=True, timeout_ms=100, max_steps=50_000_000) as emu:
            emu.load_elf(spin_elf)
            res = emu.run(50_000_000)
            self.assertIn("timeout", res["exit"].lower())

        # OOM via mmap(64 MiB) under max_ram_mb=8 must return ENOMEM (negative rax -> exit 0).
        exit_bad = _exit_imm(77)
        oom_code = (
            _mov64(0, 9)
            + _mov64(7, 0)
            + _mov64(6, 64 * 1024 * 1024)
            + _mov64(2, 3)
            + _mov64(10, 0x22)
            + _mov64(8, -1)
            + _mov64(9, 0)
            + b"\x0f\x05"
            + b"\x48\x85\xc0\x78"
            + bytes([len(exit_bad)])
            + exit_bad
            + _exit_imm(0)
        )
        oom_elf = _make_x64_elf(oom_code)
        with Emulator("x86_64", safe_mode=True, max_ram_mb=8) as emu:
            emu.load_elf(oom_elf)
            res = emu.run()
            self.assertEqual(res["exit_code"], 0)

    def test_safe_mode_lua_hooks_syscall_and_mock_net(self) -> None:
        # 1. Lua `on_syscall` overrides getuid() -> 33.
        uid_elf = _make_x64_elf(_mov64(0, 102) + b"\x0f\x05" + _exit_from_rax())
        lua_uid = """
function on_syscall(emu, ev)
  if ev.name == "getuid" then
    print("py_lua_getuid")
    return { return_val = 33 }
  end
end
"""
        with Emulator("x86_64", safe_mode=True, lua_script=lua_uid) as emu:
            emu.load_elf(uid_elf)
            res = emu.run()
            self.assertEqual(res["exit_code"], 33)
            stdio = emu.linux_stdio()
            self.assertIn("py_lua_getuid", stdio.get("lua_output") or "")
            self.assertTrue(
                any(s["name"] == "getuid" and s["overridden"] for s in stdio.get("syscalls", []))
            )

        # 2. Lua `on_mock_net` injects synthetic TCP reply under `net_mode="mock"`.
        sa = struct.pack("<HH4B8x", 2, _socket_htons(8080), 127, 0, 0, 1)
        net_code = (
            _mov64(0, 41)
            + _mov64(7, 2)
            + _mov64(6, 1)
            + _mov64(2, 0)
            + b"\x0f\x05"
            + b"\x49\x89\xc4"  # r12 = fd
            + _mov64(0, 42)
            + b"\x4c\x89\xe7"
            + _mov64(6, DATA_VA)
            + _mov64(2, 16)
            + b"\x0f\x05"
            + _mov64(0, 45)
            + b"\x4c\x89\xe7"
            + _mov64(6, BUF_VA)
            + _mov64(2, 32)
            + _mov64(10, 0)
            + _mov64(8, 0)
            + _mov64(9, 0)
            + b"\x0f\x05"
            + b"\x48\x89\xc2"
            + _mov64(0, 1)
            + _mov64(7, 1)
            + _mov64(6, BUF_VA)
            + b"\x0f\x05"
            + _exit_imm(0)
        )
        net_elf = _make_x64_elf(net_code, sa)
        lua_net = """
function on_mock_net(ev)
  if ev.op == "connect" then return { errno = 0 } end
  if ev.op == "recv" then return { inject_recv = "PY_MOCK_NET_OK\\n" } end
end
"""
        with Emulator("x86_64", safe_mode=True, net_mode="mock", lua_script=lua_net) as emu:
            emu.load_elf(net_elf)
            res = emu.run()
            self.assertEqual(res["exit_code"], 0)
            stdio = emu.linux_stdio()
            self.assertEqual(stdio["stdout"], "PY_MOCK_NET_OK\n")
            self.assertGreater(len(stdio.get("mock_net_events", [])), 0)

    def test_safe_mode_hooks_cannot_bypass_limits_and_post_load_updates_propagate(self) -> None:
        # 1. `hook_code` MUST NOT bypass `max_steps` in safe_mode.
        spin_elf = _make_x64_elf(b"\xeb\xfe")
        hits = 0

        def on_code(_pc: int, _size: int) -> int:
            nonlocal hits
            hits += 1
            return 0

        with Emulator("x86_64", safe_mode=True, max_steps=100, timeout_ms=5_000) as emu:
            emu.load_elf(spin_elf)
            emu.hook_code(on_code)
            res = emu.run(5_000)
            self.assertIn("step", res["exit"].lower())
            self.assertLessEqual(hits, 100)
            self.assertLessEqual(res["icount"], 100)

        # 2. `hook_syscall` loop MUST NOT reset `timeout_ms` deadline.
        # Loop: getuid(); jmp back (-12 bytes: mov rax,102 [10] + syscall [2] + jmp -14 [2])
        sc_loop_body = _mov64(0, 102) + b"\x0f\x05"
        sc_loop = sc_loop_body + b"\xeb" + bytes([(256 - (len(sc_loop_body) + 2)) & 0xFF])
        sc_elf = _make_x64_elf(sc_loop)

        def on_sc(_addr: int, _kind: int, _vec: int) -> tuple[int, int]:
            return (0, 0)

        with Emulator("x86_64", safe_mode=True, max_steps=10_000_000, timeout_ms=60) as emu:
            emu.load_elf(sc_elf)
            emu.hook_syscall(on_sc)
            res = emu.run(10_000_000)
            self.assertIn("timeout", res["exit"].lower())

        # 3. Post-`load_elf` `configure_safe_mode(lua_script=...)` propagates to attached LinuxUserEnv.
        uid_elf = _make_x64_elf(_mov64(0, 102) + b"\x0f\x05" + _exit_from_rax())
        lua_late = """
function on_syscall(emu, ev)
  if ev.name == "getuid" then
    return { return_val = 55 }
  end
end
"""
        with Emulator("x86_64", safe_mode=True) as emu:
            emu.load_elf(uid_elf)
            emu.configure_safe_mode(lua_script=lua_late)
            res = emu.run()
            self.assertEqual(res["exit_code"], 55)

        # 4. `#!` shebang entry script works via FFI `load_elf` + `rootfs`.
        interp_elf = _make_x64_elf(_exit_imm(41))
        sb_tar = _make_tar({"bin/interp": interp_elf, "app/run.sh": b"#!/bin/interp\n"})
        with Emulator("x86_64", safe_mode=True, rootfs=sb_tar) as emu:
            emu.load_elf(b"", argv=["/app/run.sh"])
            res = emu.run()
            self.assertEqual(res["exit_code"], 41)


if __name__ == "__main__":
    unittest.main()

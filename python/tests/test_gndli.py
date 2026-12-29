# SPDX-License-Identifier: MIT OR Apache-2.0
"""Live integration tests for the zero-dependency Python `gndli` bindings."""

from __future__ import annotations

import ctypes
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import tomllib
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import gndli  # noqa: E402
from gndli import (  # noqa: E402
    Emulator,
    GndliError,
    GndliStatus,
    MAX_LOADER_PLAN_RAW_BYTES,
    Machine,
    Perm,
    SandboxMode,
    Session,
    SyscallAction,
    SyscallKind,
    TaintMode,
    abi_version,
    check_no_rwx,
    library_version,
    load_library,
)
from gndli import _ffi  # noqa: E402


def _sleigh_dir() -> Path | str:
    """External SLEIGH dir from the environment, else `""` (built-in Tier-1 bundle).

    Every ISA these tests use (x86-64, AArch64, ARM, and the bundled boards) is Tier-1, so they
    run without any external Ghidra specs; only non-Tier-1 ISAs would need to skip.
    """
    for key in ("GONDELI_SLEIGH_DIR", "GONDELI_GHIDRA_SLA_DIR"):
        raw = os.environ.get(key)
        if raw and Path(raw).is_dir():
            return Path(raw)
    return ""


class TestGndliBindings(unittest.TestCase):
    def test_pyproject_metadata_and_zero_deps(self) -> None:
        meta = tomllib.loads((REPO_ROOT / "python" / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(meta["build-system"]["requires"], ["setuptools>=61"])
        self.assertEqual(meta["build-system"]["build-backend"], "setuptools.build_meta")
        self.assertEqual(meta["project"]["name"], "gndli")
        self.assertEqual(meta["project"]["version"], "0.1.0.dev0")
        self.assertEqual(meta["project"]["dependencies"], [])
        self.assertEqual(meta["project"]["license"]["text"], "MIT OR Apache-2.0")
        self.assertIn("py.typed", meta["tool"]["setuptools"]["package-data"]["gndli"])
        self.assertEqual(abi_version(), gndli.GNDLI_ABI_VERSION)
        self.assertTrue(len(library_version()) > 0)

    def test_session_roundtrip_and_policy(self) -> None:
        code = bytes([0x55, 0x48, 0x89, 0xE5, 0xB8, 0x2A, 0x00, 0x00, 0x00, 0x5D, 0xC3])
        with Session() as sess:
            rep = sess.load_bytes(code, {"arch": "x86_64", "endian": "little", "base": 0x1000, "auto_isa": False})
            self.assertIn("base_addr", rep)
            rev = sess.set_symbol(0x1000, "answer")
            self.assertGreaterEqual(rev, 1)
            info = sess.project_info()
            self.assertIsInstance(info, dict)
            sess.set_no_decompile(True)
            with self.assertRaises(GndliError) as ctx:
                sess.decompile("answer")
            self.assertEqual(ctx.exception.status_enum, GndliStatus.POLICY_DENIED)
            with self.assertRaises(GndliError):
                sess.set_no_decompile(False)
            # Idempotent close inside context manager.
            sess.close()
            sess.close()

    def test_emulator_basic_jit_snapshot_and_dirty_log(self) -> None:
        sd = _sleigh_dir()
        with tempfile.TemporaryDirectory(prefix="gndli-py-cache-") as cd:
            with Emulator("x86_64", sleigh_dir=sd, cache_dir=cd) as emu:
                emu.mem_map(0x10000, 0x4000, Perm.RWX)
                emu.mem_map(0x20000, 0x4000, Perm.RW)
                # xor eax, eax; mov ecx, 500; loop: add eax, ecx; dec ecx; jnz loop; hlt
                code = bytes([
                    0x31, 0xC0,
                    0xB9, 0xF4, 0x01, 0x00, 0x00,
                    0x01, 0xC8,
                    0xFF, 0xC9,
                    0x75, 0xFA,
                    0xF4,
                ])
                emu.mem_write(0x10000, code)
                emu.pc = 0x10000
                self.assertEqual(emu.mem_read(0x10000, len(code)), code)

                with emu.snapshot() as snap:
                    emu.begin_dirty_log()
                    emu.mem_write(0x20000, b"dirty-bytes!")
                    emu.set_jit(True)
                    res = emu.run(100_000)
                    self.assertIn("halt", res["exit"].lower())
                    self.assertEqual(emu.reg_read("RAX"), 500 * 501 // 2)
                    self.assertEqual(check_no_rwx(), 0)
                    stats = emu.jit_stats()
                    self.assertTrue(stats["enabled"])

                    restored = emu.restore_dirty(keep_active=True)
                    self.assertGreaterEqual(restored, 1)
                    self.assertEqual(emu.mem_read(0x20000, 12), b"\x00" * 12)
                    self.assertEqual(emu.pc, 0x10000)
                    self.assertEqual(emu.reg_read("RAX"), 0)

                    # Full snapshot restore also resets state.
                    emu.reg_write("RAX", 0xCAFEBABE)
                    emu.restore(snap)
                    self.assertEqual(emu.reg_read("RAX"), 0)
                    self.assertEqual(emu.pc, 0x10000)

                # Stale/closed snapshot must raise.
                with self.assertRaises(ValueError):
                    emu.restore(snap)

                # Wrong handle kind rejected at FFI boundary.
                with Session() as sess:
                    rc = emu._lib.gndli_emu_free(sess.handle)
                    self.assertEqual(rc, int(GndliStatus.INVALID_HANDLE))

    def test_emulator_hooks_reentrant_and_syscall(self) -> None:
        sd = _sleigh_dir()
        with tempfile.TemporaryDirectory(prefix="gndli-py-hooks-") as cd:
            with Emulator("x86_64", sleigh_dir=sd, cache_dir=cd) as emu:
                emu.mem_map(0x10000, 0x4000, Perm.RWX)
                emu.mem_map(0x20000, 0x1000, Perm.RW)
                # mov eax, 0x11; mov [0x20000], eax; mov ebx, [0x20000]; nop; nop; hlt
                code = bytes([
                    0xB8, 0x11, 0x00, 0x00, 0x00,
                    0x89, 0x04, 0x25, 0x00, 0x00, 0x02, 0x00,
                    0x8B, 0x1C, 0x25, 0x00, 0x00, 0x02, 0x00,
                    0x90, 0x90, 0xF4,
                ])
                emu.mem_write(0x10000, code)
                emu.pc = 0x10000

                pcs: list[int] = []
                mem_ops: list[tuple[int, int, bool]] = []

                def on_code(addr: int, _size: int) -> int:
                    pcs.append(addr)
                    # Re-entrant register read inside code hook must NOT deadlock!
                    _ = emu.reg_read("RAX")
                    return 7 if addr == 0x10014 else 0

                def on_mem(addr: int, size: int, is_write: bool) -> int:
                    mem_ops.append((addr, size, is_write))
                    return 0

                emu.hook_code(on_code)
                emu.hook_mem(on_mem)
                res = emu.run(100)
                self.assertEqual(res["exit"], "hook_stop")
                self.assertEqual(res["hook_rc"], 7)
                self.assertEqual(emu.reg_read("RBX"), 0x11)
                self.assertIn((0x20000, 4, True), mem_ops)
                self.assertIn((0x20000, 4, False), mem_ops)
                self.assertGreaterEqual(len(pcs), 4)

                # Clear code/mem hooks and test syscall hook with re-entrant RAX write.
                emu.hook_code(None)
                emu.hook_mem(None)
                # mov eax, 99; syscall; hlt
                sc_code = bytes([0xB8, 0x63, 0x00, 0x00, 0x00, 0x0F, 0x05, 0xF4])
                emu.mem_write(0x10100, sc_code)
                emu.pc = 0x10100
                seen_sc: list[tuple[int, SyscallKind]] = []

                def on_sc(addr: int, kind: SyscallKind, _vec: int) -> int:
                    seen_sc.append((addr, kind))
                    nr = emu.reg_read("RAX")
                    self.assertEqual(nr, 99)
                    emu.reg_write("RAX", 1234)
                    return int(SyscallAction.HANDLED)

                emu.hook_syscall(on_sc)
                res2 = emu.run(20)
                self.assertIn("halt", res2["exit"].lower())
                self.assertEqual(seen_sc, [(0x10105, SyscallKind.SYSCALL)])
                self.assertEqual(emu.reg_read("RAX"), 1234)
                emu.hook_syscall(None)

                # Userop hook intercepts `rdtsc` and injects a custom 64-bit return value.
                seen_ops: list[str] = []

                def on_userop(_addr: int, name: str, _args: list[int], _out_sz: int) -> int | tuple[int, int]:
                    seen_ops.append(name)
                    if name == "rdtsc":
                        return (0, 0x11223344_55667788)
                    return 1

                emu.hook_userop(on_userop)
                # rdtsc (0F 31); hlt (F4)
                emu.mem_write(0x10180, bytes([0x0F, 0x31, 0xF4]))
                emu.pc = 0x10180
                res3 = emu.run(10)
                self.assertIn("halt", res3["exit"].lower())
                self.assertIn("rdtsc", seen_ops)
                self.assertEqual(emu.reg_read("RAX") & 0xFFFF_FFFF, 0x55667788)
                self.assertEqual(emu.reg_read("RDX") & 0xFFFF_FFFF, 0x11223344)
                emu.hook_userop(None)

                # Python exception raised inside a hook propagates cleanly.
                def boom(_addr: int, _sz: int) -> int:
                    raise RuntimeError("hook_boom")

                emu.hook_code(boom)
                emu.pc = 0x10000
                with self.assertRaisesRegex(RuntimeError, "hook_boom"):
                    emu.run(5)

    def test_emulator_taint_and_sanitizers(self) -> None:
        sd = _sleigh_dir()
        with tempfile.TemporaryDirectory(prefix="gndli-py-taint-") as cd:
            with Emulator("x86_64", sleigh_dir=sd, cache_dir=cd) as emu:
                emu.mem_map(0x10000, 0x2000, Perm.RWX)
                emu.mem_map(0x20000, 0x1000, Perm.RW)
                emu.set_sanitizers({"shadow_call_stack": True, "msan_uninit": False})
                emu.set_taint_mode(TaintMode.BITEXACT)
                emu.taint_mem(0x20000, 8, 0xFF)
                self.assertNotEqual(emu.get_mem_taint(0x20000, 8), 0)
                emu.taint_reg("RAX", 0xFF)
                self.assertNotEqual(emu.get_reg_taint("RAX"), 0)
                # mov rbx, rax; hlt
                emu.mem_write(0x10000, bytes([0x48, 0x89, 0xC3, 0xF4]))
                emu.pc = 0x10000
                res = emu.run(10)
                self.assertIn("halt", res["exit"].lower())
                self.assertNotEqual(emu.get_reg_taint("RBX"), 0)

    def test_emulator_linux_user_elf(self) -> None:
        gcc = shutil.which("gcc")
        if not gcc:
            self.skipTest("gcc not installed")
        sd = _sleigh_dir()
        with tempfile.TemporaryDirectory(prefix="gndli-py-elf-") as td:
            src = Path(td) / "hello.c"
            elf = Path(td) / "hello.elf"
            src.write_text('#include <stdio.h>\nint main(int argc, char **argv){printf("hi:%d:%s\\n", argc, argv[1]); return 7;}\n', encoding="utf-8")
            subprocess.run([gcc, "-O2", "-static", str(src), "-o", str(elf)], check=True)
            elf_bytes = elf.read_bytes()
            cache = Path(td) / "cache"
            with Emulator("x86_64", sleigh_dir=sd, cache_dir=cache) as emu:
                info = emu.load_elf(elf_bytes, argv=["hello", "gondeli"])
                self.assertIn("entry", info)
                emu.set_jit(True)
                res = emu.run(50_000_000)
                stdio = emu.linux_stdio()
                if res["exit_code"] != 7:
                    pc = emu.pc
                    raw_hex = ""
                    disasm_txt = ""
                    try:
                        raw = emu.mem_read(pc, 16)
                        raw_hex = raw.hex()
                        insns = gndli.disasm_bytes("x86_64", raw, addr=pc, sleigh_dir=sd)
                        if insns:
                            disasm_txt = f"{insns[0].mnemonic} {insns[0].op_str}".strip()
                    except (GndliError, OSError, ValueError) as exc:
                        disasm_txt = f"<err: {exc}>"
                    regs = {r: hex(emu.reg_read(r)) for r in ("RAX", "RBX", "RCX", "RDX", "RSI", "RDI", "RSP", "RBP")}
                    with Emulator("x86_64", sleigh_dir=sd, cache_dir=cache) as emu_t0:
                        emu_t0.load_elf(elf_bytes, argv=["hello", "gondeli"])
                        t0_res = emu_t0.run(50_000_000)
                        t0_stdio = emu_t0.linux_stdio()
                    self.fail(
                        f"unexpected linux-user exit: res={res!r} pc={pc:#x} bytes={raw_hex} "
                        f"insn={disasm_txt!r} regs={regs} info={info!r} stdio={stdio!r} "
                        f"jit_stats={emu.jit_stats()!r} tier0_res={t0_res!r} tier0_stdio={t0_stdio!r}"
                    )
                self.assertEqual(stdio["stdout"], "hi:2:gondeli\n", f"res={res!r} stdio={stdio!r}")
                self.assertEqual(stdio["exit_code"], 7, f"res={res!r} stdio={stdio!r}")
                self.assertEqual(check_no_rwx(), 0)

    def test_machine_multichip_mmio_reset_snapshot_and_ttd(self) -> None:
        sd = _sleigh_dir()
        with tempfile.TemporaryDirectory(prefix="gndli-py-sys-") as cd:
            with Machine(quantum_ps=100_000) as m:
                c0 = m.add_chip(0, "ap0", "x86_64", sleigh_dir=sd, cache_dir=cd, clock_hz=1_000_000_000)
                c1 = m.add_chip(1, "cp1", "x86_64", sleigh_dir=sd, cache_dir=cd, clock_hz=1_000_000_000)
                self.assertEqual(m.chip_ids(), [0, 1])

                c0.map_ram(0x10000, 0x4000, Perm.RWX)
                c1.map_ram(0x10000, 0x4000, Perm.RWX)

                mmio_regs: dict[int, int] = {0x0: 0x12345678}
                mmio_writes: list[tuple[int, int, int]] = []

                def mmio_read(off: int, _sz: int) -> int:
                    return mmio_regs.get(off, 0)

                def mmio_write(off: int, sz: int, val: int) -> None:
                    mmio_regs[off] = val
                    mmio_writes.append((off, sz, val))

                c0.add_mmio(0x4000_0000, 0x1000, "py_dev", read=mmio_read, write=mmio_write)

                # chip 0: mov rax, 0x40000000; mov ebx, [rax]; add ebx, 1; mov [rax+4], ebx; hlt
                c0_code = bytes([
                    0x48, 0xC7, 0xC0, 0x00, 0x00, 0x00, 0x40,
                    0x8B, 0x18,
                    0x83, 0xC3, 0x01,
                    0x89, 0x58, 0x04,
                    0xF4,
                ])
                c0.write_ram(0x10000, c0_code)
                c0.pc = 0x10000

                # chip 1: inc rcx; jmp -3 (infinite counter)
                c1_code = bytes([0x48, 0xFF, 0xC1, 0xEB, 0xFB])
                c1.write_ram(0x10000, c1_code)
                c1.pc = 0x10000

                with m.snapshot() as snap0:
                    d0 = m.state_digest()
                    with m.start_ttd(checkpoint_interval=1) as ttd:
                        rep = ttd.record(3)
                        self.assertEqual(rep["quanta_executed"], 3)
                        self.assertEqual(c0.reg_read("RBX"), 0x12345679)
                        self.assertIn((4, 4, 0x12345679), mmio_writes)
                        c1_after = c1.reg_read("RCX")
                        self.assertGreater(c1_after, 0)

                        # Introspection.
                        info0 = c0.info()
                        self.assertEqual(info0["id"], 0)
                        self.assertEqual(info0["name"], "ap0")
                        self.assertTrue(info0["halted"])
                        self.assertTrue(any(mp["name"] == "py_dev" for mp in info0["mappings"]))

                        # TTD seek back to quantum 1 (100_000 ps).
                        ttd.seek(100_000)
                        c1_q1 = c1.reg_read("RCX")
                        self.assertLess(c1_q1, c1_after)
                        self.assertGreater(c1_q1, 0)

                    # Per-core reset clears halted/cycles on c0 without halting c1.
                    c0.reset()
                    self.assertFalse(c0.info()["halted"])
                    self.assertEqual(c0.info()["cycles"], 0)
                    self.assertEqual(c1.reg_read("RCX"), c1_q1)

                    # Snapshot restore returns exact initial digest.
                    m.restore(snap0)
                    self.assertEqual(m.state_digest(), d0)
                    self.assertEqual(c0.reg_read("RBX"), 0)
                    self.assertEqual(c1.reg_read("RCX"), 0)

                # Re-entrant call into locked machine inside MMIO callback fails cleanly without deadlock.
                reentry_err: list[int] = []

                def bad_mmio_read(_off: int, _sz: int) -> int:
                    try:
                        _ = m.chip_ids()
                    except GndliError as exc:
                        reentry_err.append(exc.status)
                    return 0x42

                c0.add_mmio(0x5000_0000, 0x1000, "reentry_dev", read=bad_mmio_read)
                # mov rax, 0x50000000; mov eax, [rax]; hlt
                c0.write_ram(0x10200, bytes([0x48, 0xC7, 0xC0, 0x00, 0x00, 0x00, 0x50, 0x8B, 0x00, 0xF4]))
                c0.pc = 0x10200
                c0.step(10)
                self.assertEqual(reentry_err, [int(GndliStatus.RUNTIME_ERROR)])
                self.assertEqual(c0.reg_read("RAX") & 0xFFFF_FFFF, 0x42)

            # Heterogeneous dual_chip_soc preset loads cleanly (aarch64 + riscv64).
            with Machine.from_board("dual_chip_soc", sleigh_dir=sd, cache_dir=cd) as soc:
                self.assertEqual(soc.chip_ids(), [0, 1])
                arches = {soc.chip(0).info()["arch"].lower(), soc.chip(1).info()["arch"].lower()}
                self.assertTrue(any("aarch64" in a for a in arches))
                self.assertTrue(any("riscv" in a for a in arches))


    def test_review_656_regressions(self) -> None:
        sd = _sleigh_dir()
        with tempfile.TemporaryDirectory(prefix="gndli-py-reg-") as cd:
            with Emulator("x86_64", sleigh_dir=sd, cache_dir=cd) as emu:
                emu.mem_map(0x10000, 0x4000, Perm.RWX)
                emu.mem_map(0x20000, 0x1000, Perm.RW)

                # MINOR-4: negative / oversized mem_read rejected before allocation.
                with self.assertRaises(ValueError):
                    emu.mem_read(0x10000, -1)
                with self.assertRaises(ValueError):
                    emu.mem_read(0x10000, gndli.GNDLI_MAX_FFI_BYTES + 1)

                # MAJOR-3: code hook dynamically installs syscall hook & clears itself without UAF/leak.
                sc_hits: list[int] = []

                def late_sc(addr: int, _kind: SyscallKind, _vec: int) -> int:
                    sc_hits.append(addr)
                    return int(SyscallAction.HANDLED)

                def installer_code(addr: int, _sz: int) -> int:
                    if addr == 0x10000:
                        emu.hook_syscall(late_sc)
                        emu.hook_code(None)
                    return 0

                # nop; syscall; hlt
                emu.mem_write(0x10000, bytes([0x90, 0x0F, 0x05, 0xF4]))
                emu.pc = 0x10000
                emu.hook_code(installer_code)
                res = emu.run(10)
                self.assertIn("halt", res["exit"].lower())
                self.assertEqual(sc_hits, [0x10001])

                # MINOR-3: syscall hook returning DELEGATE (1) does not double-fire code hook on same PC.
                seen_pcs: list[int] = []
                emu.hook_code(lambda a, _s: (seen_pcs.append(a), 0)[1])
                emu.hook_syscall(lambda _a, _k, _v: int(SyscallAction.DELEGATE))
                emu.pc = 0x10000
                res_del = emu.run(10)
                self.assertIn("unhandled syscall", res_del["exit"].lower())
                self.assertEqual(seen_pcs.count(0x10001), 1)
                emu.hook_code(None)
                emu.hook_syscall(None)

                # MAJOR-3: mem hook clears itself on first event of a 2-access instruction (`add [mem], eax`).
                mem_hits: list[tuple[int, bool]] = []

                def self_clear_mem(addr: int, _sz: int, is_wr: bool) -> int:
                    mem_hits.append((addr, is_wr))
                    emu.hook_mem(None)
                    return 0

                emu.reg_write("RAX", 5)
                # add [0x20000], eax (01 04 25 00 00 02 00); hlt (F4)
                emu.mem_write(0x10040, bytes([0x01, 0x04, 0x25, 0x00, 0x00, 0x02, 0x00, 0xF4]))
                emu.pc = 0x10040
                emu.hook_mem(self_clear_mem)
                emu.run(10)
                self.assertEqual(len(mem_hits), 1)

                # MAJOR-3: freeing emulator inside active userop callback is rejected without corrupting handle.
                close_errs: list[int] = []

                def close_in_userop(_addr: int, name: str, _args: list[int], _sz: int) -> int | tuple[int, int]:
                    if name == "rdtsc":
                        try:
                            emu.close()
                        except GndliError as exc:
                            close_errs.append(exc.status)
                        return (0, 0x99)
                    return 1

                emu.hook_userop(close_in_userop)
                emu.mem_write(0x10080, bytes([0x0F, 0x31, 0xF4]))
                emu.pc = 0x10080
                emu.run(10)
                self.assertEqual(close_errs, [int(GndliStatus.RUNTIME_ERROR)])
                self.assertEqual(emu.reg_read("RAX") & 0xFFFF_FFFF, 0x99)
                emu.hook_userop(None)

                # MAJOR-5: SMC via mem_write flushes JIT code cache cleanly.
                # xor eax, eax; mov ecx, 100; loop: add eax, 1; dec ecx; jnz loop; hlt
                loop_code = bytearray([
                    0x31, 0xC0, 0xB9, 0x64, 0x00, 0x00, 0x00,
                    0x83, 0xC0, 0x01, 0xFF, 0xC9, 0x75, 0xF9, 0xF4,
                ])
                emu.mem_write(0x10100, loop_code)
                emu.set_jit(True)
                emu.pc = 0x10100
                emu.run(100_000)
                self.assertEqual(emu.reg_read("RAX"), 100)
                # Patch `add eax, 1` -> `add eax, 3`.
                emu.mem_write(0x10109, bytes([0x03]))
                emu.pc = 0x10100
                emu.run(100_000)
                self.assertEqual(emu.reg_read("RAX"), 300)

                # MAJOR-4: cross-ISA snapshot restore rejected with INVALID_ARG.
                with emu.snapshot() as x64_snap:
                    with Emulator("aarch64", sleigh_dir=sd, cache_dir=cd) as a64:
                        with self.assertRaises(GndliError) as ctx:
                            a64.restore(x64_snap)
                        self.assertEqual(ctx.exception.status_enum, GndliStatus.INVALID_ARG)

            # MAJOR-3 + MINOR-4 + MINOR-6 on Machine: re-entrant close rejected, read_ram guard, MMIO exception propagated.
            with Machine() as m:
                c0 = m.add_chip(0, "c0", "x86_64", sleigh_dir=sd, cache_dir=cd)
                c0.map_ram(0x10000, 0x2000, Perm.RWX)
                with self.assertRaises(ValueError):
                    c0.read_ram(0x10000, -1)
                close_errs_m: list[int] = []

                def mmio_close(_off: int, _sz: int) -> int:
                    try:
                        m.close()
                    except GndliError as exc:
                        close_errs_m.append(exc.status)
                    return 0x77

                c0.add_mmio(0x4000_0000, 0x1000, "close_dev", read=mmio_close)
                c0.write_ram(0x10000, bytes([0x48, 0xC7, 0xC0, 0x00, 0x00, 0x00, 0x40, 0x8B, 0x00, 0xF4]))
                c0.pc = 0x10000
                c0.step(10)
                self.assertEqual(close_errs_m, [int(GndliStatus.RUNTIME_ERROR)])
                self.assertEqual(c0.reg_read("RAX") & 0xFFFF_FFFF, 0x77)

                def mmio_boom(_off: int, _sz: int) -> int:
                    raise RuntimeError("mmio_boom")

                c0.add_mmio(0x4000_2000, 0x1000, "boom_dev", read=mmio_boom)
                c0.set_halted(False)
                c0.write_ram(0x10100, bytes([0x48, 0xC7, 0xC0, 0x00, 0x20, 0x00, 0x40, 0x8B, 0x00, 0xF4]))
                c0.pc = 0x10100
                with self.assertRaisesRegex(RuntimeError, "mmio_boom"):
                    c0.step(10)

    def test_session_ergonomics_py_typed_and_mcp_helpers(self) -> None:
        self.assertTrue((REPO_ROOT / "python" / "gndli" / "py.typed").is_file())
        self.assertTrue((REPO_ROOT / "python" / "README.md").is_file())
        code = bytes([0x55, 0x48, 0x89, 0xE5, 0xB8, 0x2A, 0x00, 0x00, 0x00, 0x5D, 0xC3])
        with Session() as sess:
            with self.assertRaises(ValueError):
                sess.loader_plan()
            sess.load_bytes(code, {"arch": "x86_64", "endian": "little", "base": 0x1000, "auto_isa": False})
            sess.set_symbol(0x1000, "answer")
            info = sess.call_mcp("project", {"action": "info"})
            self.assertIsInstance(info, dict)
            imp = sess.import_types(header="typedef struct Pt { int x; int y; } Pt;")
            self.assertIn("revision", imp)
            with tempfile.TemporaryDirectory(prefix="gndli-py-hdr-") as td:
                hdr = Path(td) / "extra.h"
                hdr.write_text("typedef struct Box { int w; int h; } Box;\n", encoding="utf-8")
                imp_file = sess.import_types(hdr)
                self.assertIn("revision", imp_file)
            plan = sess.loader_plan()
            self.assertIsInstance(plan, dict)
            with self.assertRaises(ValueError):
                sess.loader_plan(code, path="x.bin")
            with self.assertRaises(ValueError):
                sess.call_mcp("")
            with self.assertRaises(GndliError):
                sess.call_mcp("nonexistent_tool_xyz", {})

    def test_machine_reset_chip_options_and_dirty_restore_smc(self) -> None:
        sd = _sleigh_dir()
        with tempfile.TemporaryDirectory(prefix="gndli-py-w5-") as cd:
            # 1. Machine.reset_chip options (entry_pc, clear_registers, init_regs, reset_priv_level).
            with Machine() as m:
                c0 = m.add_chip(0, "c0", "x86_64", sleigh_dir=sd, cache_dir=cd)
                c0.map_ram(0x10000, 0x2000, Perm.RWX)
                c0.reg_write("RBX", 0xDEAD)
                m.reset_chip(
                    0,
                    entry_pc=0x10040,
                    clear_registers=True,
                    reset_peripherals=False,
                    flush_jit=True,
                    reset_priv_level=0,
                    init_regs={"RAX": 0x1234},
                )
                self.assertEqual(c0.pc, 0x10040)
                self.assertEqual(c0.reg_read("RAX"), 0x1234)
                self.assertEqual(c0.reg_read("RBX"), 0)
                self.assertEqual(c0.info()["priv_level"], 0)
                # Preserve registers when clear_registers=False and clear priv override via None
                # (Chip::priv_level() returns default 1 when no override or EL3 state is set).
                c0.reset(entry_pc=0x10080, clear_registers=False, reset_priv_level=None)
                self.assertEqual(c0.pc, 0x10080)
                self.assertEqual(c0.reg_read("RAX"), 0x1234)
                self.assertEqual(c0.info()["priv_level"], 1)
                with self.assertRaises(GndliError) as ctx:
                    m.reset_chip(0, reset_priv_level=4)
                self.assertEqual(ctx.exception.status_enum, GndliStatus.INVALID_ARG)
                with self.assertRaises(GndliError) as ctx:
                    m.reset_chip(99, entry_pc=0x10000)
                self.assertEqual(ctx.exception.status_enum, GndliStatus.NOT_FOUND)

            # 2. #658 #2 regression: JIT-drained mid-run SMC + newly-written RWX page on restore_dirty.
            with Emulator("x86_64", sleigh_dir=sd, cache_dir=cd) as emu:
                emu.mem_map(0x10000, 0x4000, Perm.RWX)
                emu.mem_map(0x14000, 0x4000, Perm.RWX)
                # xor eax, eax; mov ecx, 100; loop: add eax, 1; dec ecx; jnz loop; hlt
                loop_1 = bytes([
                    0x31, 0xC0, 0xB9, 0x64, 0x00, 0x00, 0x00,
                    0x83, 0xC0, 0x01, 0xFF, 0xC9, 0x75, 0xF9, 0xF4,
                ])
                loop_2 = bytes([
                    0x31, 0xC0, 0xB9, 0x64, 0x00, 0x00, 0x00,
                    0x83, 0xC0, 0x02, 0xFF, 0xC9, 0x75, 0xF9, 0xF4,
                ])
                # mov byte ptr [0x10009], 5; jmp 0x10000 (next RIP = 0x1008D -> disp = -0x8D)
                smc_stub = bytes([
                    0xC6, 0x04, 0x25, 0x09, 0x00, 0x01, 0x00, 0x05,
                    0xE9, 0x73, 0xFF, 0xFF, 0xFF,
                ])
                emu.mem_write(0x10000, loop_1)
                emu.mem_write(0x10080, smc_stub)
                # Populate 0x14000 BEFORE dirty log without executing it (no IN_CODE_CACHE on snapshot).
                emu.mem_write(0x14000, loop_1)

                emu.set_jit(True)
                emu.pc = 0x10000
                emu.run(100_000)
                self.assertEqual(emu.reg_read("RAX"), 100)

                emu.begin_dirty_log()
                # Case A: guest writes to compiled code page 0x10000 and executes it (JIT drains SMC).
                emu.pc = 0x10080
                emu.run(100_000)
                self.assertEqual(emu.reg_read("RAX"), 500)
                # Case B: guest overwrites previously uncompiled RWX page 0x14000 and executes it under JIT.
                emu.mem_write(0x14000, loop_2)
                emu.pc = 0x14000
                emu.run(100_000)
                self.assertEqual(emu.reg_read("RAX"), 200)

                # Restore dirty pages: must flush JIT + decode cache even though SMC events were drained!
                restored = emu.restore_dirty(keep_active=False)
                self.assertGreaterEqual(restored, 2)
                emu.pc = 0x10000
                emu.run(100_000)
                self.assertEqual(emu.reg_read("RAX"), 100)
                emu.pc = 0x14000
                emu.run(100_000)
                self.assertEqual(emu.reg_read("RAX"), 100)

    @staticmethod
    def _minimal_elf64_two_funcs() -> bytes:
        buf = bytearray(0x1400)
        shstrtab = b"\x00.text\x00.shstrtab\x00.strtab\x00.symtab\x00"
        strtab = b"\x00fn_a\x00fn_b\x00"
        buf[0:4] = b"\x7fELF"
        buf[4], buf[5], buf[6] = 2, 1, 1
        struct.pack_into("<HHI", buf, 16, 2, 62, 1)
        struct.pack_into("<QQQ", buf, 24, 0x401000, 64, 0x1200)
        struct.pack_into("<HHHHHH", buf, 52, 64, 56, 1, 64, 5, 2)
        struct.pack_into("<IIQQQQQQ", buf, 64, 1, 5, 0x1000, 0x401000, 0x401000, 0x20, 0x20, 0x1000)
        buf[0x1000:0x1020] = b"\xc3" * 0x20
        buf[0x1040:0x1040 + len(shstrtab)] = shstrtab
        buf[0x1080:0x1080 + len(strtab)] = strtab
        for idx, (noff, val) in enumerate(((1, 0x401000), (6, 0x401008)), start=1):
            base = 0x1100 + idx * 24
            struct.pack_into("<IBBHQQ", buf, base, noff, (1 << 4) | 2, 0, 1, val, 8)
        shdrs = (
            (1, 1, 1, 6, 0x401000, 0x1000, 0x20, 0, 0, 0),
            (2, 7, 3, 0, 0, 0x1040, len(shstrtab), 0, 0, 0),
            (3, 17, 3, 0, 0, 0x1080, len(strtab), 0, 0, 0),
            (4, 25, 2, 0, 0, 0x1100, 3 * 24, 3, 1, 24),
        )
        for idx, name, ty, flags, addr, off, sz, link, info, entsz in shdrs:
            struct.pack_into("<IIQQQQIIQQ", buf, 0x1200 + idx * 64, name, ty, flags, addr, off, sz, link, info, 1, entsz)
        return bytes(buf)

    def test_w6b_ffi_python_hardening(self) -> None:
        lib_path = os.environ.get("GNDLI_FFI_LIB")
        if not lib_path:
            self.skipTest("GNDLI_FFI_LIB must be set")

        # 1. Empty / whitespace CARGO_TARGET_DIR must never search CWD ./{debug,release}.
        lib_name = _ffi._default_lib_names()[0]
        with tempfile.TemporaryDirectory(prefix="gndli-py-cwd-") as td:
            decoy_dir = Path(td) / "debug"
            decoy_dir.mkdir()
            decoy = decoy_dir / lib_name
            decoy.write_bytes(b"not-a-library")
            old_cwd = os.getcwd()
            try:
                os.chdir(td)
                for raw_val in ("", "   "):
                    env = dict(os.environ)
                    env.pop("GNDLI_FFI_LIB", None)
                    env["CARGO_TARGET_DIR"] = raw_val
                    with mock.patch.dict(os.environ, env, clear=True):
                        try:
                            found = _ffi._discover_library()
                        except FileNotFoundError as exc:
                            self.assertNotIn(str(decoy_dir), str(exc))
                        else:
                            self.assertNotEqual(found.resolve(), decoy.resolve())
            finally:
                os.chdir(old_cwd)

        # 2. Raw ctypes.CDLL passed to load_library or Session gets signatures configured.
        raw1 = ctypes.CDLL(lib_path)
        self.assertIs(raw1.gndli_version.restype, ctypes.c_int)
        self.assertIsNone(raw1.gndli_project_info_json.argtypes)
        cfg = load_library(raw1)
        self.assertIs(cfg, raw1)
        self.assertIs(raw1.gndli_version.restype, ctypes.c_char_p)
        self.assertIs(raw1.gndli_last_error.restype, ctypes.c_char_p)
        self.assertEqual(raw1.gndli_project_info_json.argtypes, [_ffi.c_u64, _ffi.c_void_pp])

        raw2 = ctypes.CDLL(lib_path)
        with Session(lib=raw2) as s_raw:
            self.assertIsInstance(s_raw.project_info(), dict)

        # 3. Concurrent load_library calls share the same cached library instance.
        loaded: list[ctypes.CDLL] = []
        barrier = threading.Barrier(4)

        def _worker() -> None:
            barrier.wait()
            loaded.append(load_library(lib_path))

        threads = [threading.Thread(target=_worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len({id(x) for x in loaded}), 1)

        # 4. for_each_function propagates exceptions (incl. BaseException) and checks negative status.
        class _StopBase(BaseException):
            pass

        with Session() as sess:
            sess.load_bytes(self._minimal_elf64_two_funcs(), {"auto_isa": False})
            rc, visited = sess.for_each_function(lambda _fid, _e, _sz, _n: 42)
            self.assertEqual((rc, visited), (42, 1))

            def _boom(_fid: int, _e: int, _sz: int, _n: str) -> int:
                raise RuntimeError("for_each_boom")

            with self.assertRaisesRegex(RuntimeError, "for_each_boom"):
                sess.for_each_function(_boom)

            def _base_boom(_fid: int, _e: int, _sz: int, _n: str) -> int:
                raise _StopBase("base_stop")

            with self.assertRaises(_StopBase):
                sess.for_each_function(_base_boom)

            with self.assertRaises(GndliError):
                sess.for_each_function(lambda _fid, _e, _sz, _n: -1)

            # Invalid/stale handle returns negative status and raises GndliError.
            stale = sess.handle
            sess.close()
            sess._handle = stale
            try:
                with self.assertRaises(GndliError) as ctx:
                    sess.for_each_function(lambda _fid, _e, _sz, _n: 0)
                self.assertEqual(ctx.exception.status_enum, GndliStatus.INVALID_HANDLE)
            finally:
                sess._handle = 0

        # 5. loader_plan enforces MAX_LOADER_PLAN_RAW_BYTES (< 6 MiB so base64 fits in 8 MiB MCP line).
        self.assertLess(((MAX_LOADER_PLAN_RAW_BYTES + 2) // 3) * 4, 8 * 1024 * 1024)
        oversized = bytes(MAX_LOADER_PLAN_RAW_BYTES + 1)
        with Session() as sess:
            with self.assertRaisesRegex(ValueError, "MAX_LOADER_PLAN_RAW_BYTES"):
                sess.loader_plan(oversized)
            with self.assertRaisesRegex(ValueError, "MAX_LOADER_PLAN_RAW_BYTES"):
                sess.loader_plan(memoryview(oversized))
            sess.load_bytes(oversized, {"arch": "x86_64", "endian": "little", "base": 0x1000, "auto_isa": False})
            with self.assertRaises(ValueError):
                sess.loader_plan()

        # 6. Session.set_sandbox_mode is monotonic and validates arguments.
        with Session() as sa, Session() as sb:
            sa.set_sandbox_mode(SandboxMode.STANDARD)
            sa.set_sandbox_mode(SandboxMode.SECURE)
            sa.set_sandbox_mode(SandboxMode.SECURE)
            with self.assertRaises(GndliError) as ctx:
                sa.set_sandbox_mode(SandboxMode.STANDARD)
            self.assertEqual(ctx.exception.status_enum, GndliStatus.INVALID_ARG)
            with self.assertRaises(GndliError) as ctx:
                sa.set_sandbox_mode(99)
            self.assertEqual(ctx.exception.status_enum, GndliStatus.INVALID_ARG)
            with self.assertRaises(TypeError):
                sa.set_sandbox_mode(True)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                sa.set_sandbox_mode(-1)
            with self.assertRaises(ValueError):
                sa.set_sandbox_mode(1 << 32)
            sa.load_bytes(b"\xc3", {"arch": "x86_64", "endian": "little", "base": 0x1000, "auto_isa": False})
            sb.load_bytes(b"\xc3", {"arch": "x86_64", "endian": "little", "base": 0x1000, "auto_isa": False})
            with self.assertRaises(GndliError) as ctx:
                sa.diff_bsim(sb)
            self.assertEqual(ctx.exception.status_enum, GndliStatus.INVALID_ARG)

        # 7. Emulator hook catches BaseException across ctypes and re-raises cleanly.
        sd = _sleigh_dir()
        with tempfile.TemporaryDirectory(prefix="gndli-py-w6b-") as cd:
            with Emulator("x86_64", sleigh_dir=sd, cache_dir=cd) as emu:
                emu.mem_map(0x1000, 0x1000, Perm.RWX)
                emu.mem_write(0x1000, b"\x90\xf4")
                emu.pc = 0x1000

                def _emu_base(_addr: int, _sz: int) -> int:
                    raise _StopBase("emu_base_stop")

                emu.hook_code(_emu_base)
                with self.assertRaises(_StopBase):
                    emu.run(5)

    def test_assemble_binding(self) -> None:
        from gndli import assemble

        self.assertEqual(assemble("x86_64", "nop; ret", addr=0x1000), b"\x90\xc3")
        self.assertEqual(assemble("aarch64", "nop", addr=0x4000), bytes.fromhex("1f2003d5"))
        self.assertEqual(assemble("riscv64", "nop", addr=0x2000), bytes.fromhex("13000000"))
        with self.assertRaises(GndliError) as bad_arch:
            assemble("unknown_arch", "nop")
        self.assertEqual(bad_arch.exception.status_enum, GndliStatus.INVALID_ARG)
        with self.assertRaises(GndliError):
            assemble("x86_64", "not_a_real_mnemonic")
        with self.assertRaises(ValueError):
            assemble("x86_64", "nop", addr=-1)
        with self.assertRaises(ValueError):
            assemble("x86_64", "nop", addr=1 << 64)
        with self.assertRaises(TypeError):
            assemble("x86_64", "nop", addr=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            assemble("x86_64", "nop\x00garbage")
        with self.assertRaises(ValueError):
            assemble("x86_64\x00bad", "nop")


if __name__ == "__main__":
    unittest.main()

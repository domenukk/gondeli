# SPDX-License-Identifier: MIT OR Apache-2.0
"""Wave-13 integration tests for Python Capstone/Keystone SDK, pattern scan, sandbox latch,
Linux boot, chip introspection, kmemleak, world reverse-quantum, and 5-way C11 ABI parity."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import gndli  # noqa: E402
from gndli import (  # noqa: E402
    Assembler,
    DisasmMode,
    Disassembler,
    GndliError,
    GndliStatus,
    Insn,
    Machine,
    Perm,
    SandboxMode,
    Session,
    World,
    disasm_bytes,
    get_global_sandbox_mode,
    pattern_scan_bytes,
    set_global_sandbox_mode,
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


# `crates/gndli-ffi/src/world.rs` (`WorldIsaResolver::new`) drops an empty `sleigh_dir`, so World
# specs that load ISAs still need an explicit external directory (no bundled-spec fallback yet).
WORLD_NEEDS_EXTERNAL_SPECS = (
    "World specs need an explicit external sleigh_dir (gndli-ffi world.rs WorldIsaResolver drops \"\"); "
    "set GONDELI_SLEIGH_DIR or GONDELI_GHIDRA_SLA_DIR"
)


class TestWave13Sdk(unittest.TestCase):
    def test_five_way_c11_abi_parity_against_live_library(self) -> None:
        header = (REPO_ROOT / "crates" / "gndli-ffi" / "include" / "gondeli.h").read_text(
            encoding="utf-8"
        )
        py_ffi = (REPO_ROOT / "python" / "gndli" / "_ffi.py").read_text(encoding="utf-8")

        header_syms: set[str] = set()
        for line in header.splitlines():
            stripped = line.strip()
            if (
                stripped.startswith("typedef ")
                or stripped.startswith("#")
                or stripped.startswith("*")
                or stripped.startswith("/*")
            ):
                continue
            m = re.search(r"\b(gndli_[A-Za-z0-9_]+)\s*\(", stripped)
            if m:
                header_syms.add(m.group(1))

        py_syms = set(re.findall(r'_bind\(lib,\s*"(gndli_[A-Za-z0-9_]+)"', py_ffi))
        self.assertEqual(len(header_syms), 146)
        self.assertEqual(header_syms, py_syms)

        lib = _ffi.get_lib()
        for sym in sorted(header_syms):
            self.assertTrue(hasattr(lib, sym), f"missing exported symbol in shared library: {sym}")

    def test_session_set_no_decompile_strict_bool(self) -> None:
        with Session() as sess:
            for bad in (0, 1, "false", "true", None, []):
                with self.assertRaises(TypeError):
                    sess.set_no_decompile(bad)  # type: ignore[arg-type]
            sess.set_no_decompile(False)
            sess.set_no_decompile(True)
            with self.assertRaises(GndliError):
                sess.set_no_decompile(False)

    def test_pattern_scan_bytes_and_session(self) -> None:
        blob = bytes([0x90, 0x48, 0x89, 0xE5, 0x41, 0xC3, 0x48, 0x89, 0xD8, 0x4F, 0xC3])
        rep = pattern_scan_bytes(blob, "48 89 ?? 4? c3", base_addr=0x401000)
        self.assertEqual(rep["count"], 2)
        self.assertEqual([m["addr_u64"] for m in rep["matches"]], [0x401001, 0x401006])

        rep_aligned = pattern_scan_bytes(
            blob, "48 89 ?? 4? c3", base_addr=0x401000, align=2, max_matches=1
        )
        self.assertEqual(rep_aligned["count"], 1)
        self.assertEqual(rep_aligned["matches"][0]["addr_u64"], 0x401006)

        with Session() as sess:
            sess.load_bytes(
                blob,
                {"arch": "x86_64", "endian": "little", "base": 0x1000, "auto_isa": False},
            )
            srep = sess.pattern_scan("48 89 ?? 4? c3", executable_only=True)
            self.assertEqual(srep["count"], 2)
            self.assertEqual(srep["matches"][0]["addr_u64"], 0x1001)

    def test_capstone_disassembler_and_keystone_assembler(self) -> None:
        sd = _sleigh_dir()
        with tempfile.TemporaryDirectory(prefix="gndli-py-sdk-") as cd:
            # Disassembler context manager + detail + pcode + AT&T syntax.
            x64_code = bytes([0x55, 0x48, 0x89, 0xE5, 0xC3])
            with Disassembler("x86_64", sleigh_dir=sd, cache_dir=cd, syntax="intel", detail=True) as md:
                insns = md.disasm(x64_code, 0x1000, pcode=True)
                self.assertEqual(len(insns), 3)
                self.assertIsInstance(insns[0], Insn)
                self.assertEqual(insns[0].address, 0x1000)
                self.assertEqual(insns[0].bytes, b"\x55")
                self.assertIsNotNone(insns[0].detail)
                self.assertIsNotNone(insns[0].pcode)
                self.assertIn("Ret", insns[2].groups)

                att = md.disasm(x64_code, 0x1000, syntax="att")
                self.assertTrue(any("%" in i.op_str for i in att))

                lite = md.disasm_lite(x64_code, 0x1000, count=2)
                self.assertEqual(len(lite), 2)
                self.assertEqual(lite[0][0], 0x1000)

            # One-shot disasm_bytes on AArch64.
            a64 = disasm_bytes(
                "aarch64",
                bytes.fromhex("000080d2c0035fd6"),
                addr=0x400000,
                sleigh_dir=sd,
                cache_dir=cd,
                detail=True,
                pcode=True,
            )
            self.assertEqual(len(a64), 2)
            self.assertEqual(a64[0].address, 0x400000)

            # ARM -> Thumb mode switch.
            with Disassembler("arm", sleigh_dir=sd, cache_dir=cd) as md_arm:
                md_arm.set_mode(DisasmMode.THUMB)
                t_insns = md_arm.disasm(b"\x00\xbf", 0x2000)
                self.assertEqual(len(t_insns), 1)
                self.assertEqual(t_insns[0].size, 2)

            # Keystone-like Assembler: Tier-1 zero-.sla with labels + directives.
            with Assembler("x86_64") as ks:
                enc, count = ks.asm("loop: nop; ret; .byte 0xcc", addr=0x1000)
                self.assertEqual(enc, b"\x90\xc3\xcc")
                self.assertEqual(count, 3)

            # ISA-backed Assembler on AArch64.
            with Assembler("aarch64", sleigh_dir=sd, cache_dir=cd) as ks_a64:
                enc_a64, cnt_a64 = ks_a64.asm("nop; ret", addr=0x4000)
                self.assertEqual(len(enc_a64), 8)
                self.assertEqual(cnt_a64, 2)

            # Existing one-shot `gndli.assemble` stays intact.
            self.assertEqual(gndli.assemble("x86_64", "nop; ret", addr=0x1000), b"\x90\xc3")

    def test_machine_boot_introspect_kmemleak_and_world_reverse(self) -> None:
        sd = _sleigh_dir()
        with tempfile.TemporaryDirectory(prefix="gndli-py-sysw13-") as cd:
            with Machine.from_board("aarch64_virt", sleigh_dir=sd, cache_dir=cd) as m:
                img = bytearray(0x80)
                img[0x08:0x10] = (0x0008_0000).to_bytes(8, "little")
                img[0x10:0x18] = (0x1000).to_bytes(8, "little")
                img[0x38:0x3C] = (0x644D_5241).to_bytes(4, "little")
                boot = m.boot_linux(
                    bytes(img),
                    cmdline="console=ttyAMA0",
                    initrd=b"initrd-bytes",
                    num_cpus=2,
                )
                self.assertEqual(boot["arch"], "aarch64")
                self.assertEqual(boot["num_cpus"], 2)
                self.assertIsNotNone(boot["boot_param_addr"])
                self.assertIsNotNone(boot["initrd_range"])
                with self.assertRaises(TypeError):
                    m.boot_linux(bytes(img), boot_el2="false")  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    m.boot_linux(bytes(img), num_cpus=True)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    m.boot_linux(bytes(img), ram_base=True)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    m.boot_linux(bytes(img), ram_size=True)  # type: ignore[arg-type]
                with self.assertRaises(GndliError) as bad_x64_base:
                    m.boot_linux(bytes(img), arch="x86_64", ram_base=0x1000)
                self.assertEqual(bad_x64_base.exception.status_enum, GndliStatus.INVALID_ARG)

                intr = m.chip(0).introspect(["x0"])
                self.assertEqual(intr["name"], "ap0")
                self.assertIn("x0", intr["registers"])

            with Machine() as km:
                c0 = km.add_chip(0, "k0", "x86_64", sleigh_dir=sd, cache_dir=cd)
                c0.map_ram(0x10000, 0x4000, Perm.RWX)
                c0.write_ram(0x10000, (0x12000).to_bytes(8, "little"))
                krep = c0.scan_kmemleak(
                    allocs=[
                        {"addr": 0x12000, "size": 64, "alloc_pc": 0x1000},
                        {"addr": 0x13000, "size": 64, "alloc_pc": 0x1010},
                    ],
                    roots=[{"start": 0x10000, "len": 64}],
                )
                self.assertEqual(krep["live_count"], 2)
                self.assertEqual(krep["reachable_count"], 1)
                self.assertEqual([x["addr"] for x in krep["leaks"]], [0x13000])

            with self.subTest("world_reverse_quantum"):
                if not sd:
                    self.skipTest(WORLD_NEEDS_EXTERNAL_SPECS)
                spec = {
                    "quantum_ps": 1000,
                    "machines": [
                        {
                            "name": "m0",
                            "chips": [
                                {
                                    "id": 0,
                                    "name": "c0",
                                    "isa": "x86:LE:64:default",
                                    "clock_hz": 1_000_000_000,
                                    "ram": [{"base": 0, "size": 16384}],
                                    "pc": 256,
                                }
                            ],
                        }
                    ],
                }
                with World.from_spec(spec, sleigh_dir=sd, cache_dir=cd) as w:
                    q2 = w.run_quanta(2)
                    self.assertEqual(q2["quanta_executed"], 2)
                    q4 = w.run_quanta(2)
                    self.assertEqual(q4["quanta_executed"], 2)
                    self.assertNotEqual(q4["state_digest"], q2["state_digest"])
                    rev = w.reverse_quantum(2)
                    self.assertEqual(rev["current_quantum"], 2)
                    self.assertEqual(rev["max_quantum"], 4)
                    self.assertEqual(rev["state_digest"], q2["state_digest"])

    def test_global_sandbox_latch_isolated_subprocess(self) -> None:
        # In-process non-latching checks.
        self.assertEqual(get_global_sandbox_mode(), SandboxMode.STANDARD)
        set_global_sandbox_mode(SandboxMode.STANDARD)
        with self.assertRaises(TypeError):
            set_global_sandbox_mode(True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            set_global_sandbox_mode(-1)
        with self.assertRaises(GndliError) as bad:
            set_global_sandbox_mode(99)
        self.assertEqual(bad.exception.status_enum, GndliStatus.INVALID_ARG)

        # Full Standard -> Secure latch + JIT denial verified in an isolated child process.
        sd = _sleigh_dir()
        script = (
            "import gndli\n"
            "from gndli import Emulator, GndliError, GndliStatus, Machine, SandboxMode, World\n"
            "assert gndli.get_global_sandbox_mode() == SandboxMode.STANDARD\n"
            "gndli.set_global_sandbox_mode(SandboxMode.SECURE)\n"
            "assert gndli.get_global_sandbox_mode() == SandboxMode.SECURE\n"
            "gndli.set_global_sandbox_mode(SandboxMode.SECURE)\n"
            "try:\n"
            "    gndli.set_global_sandbox_mode(SandboxMode.STANDARD)\n"
            "    raise AssertionError('downgrade must fail')\n"
            "except GndliError as e:\n"
            "    assert e.status_enum == GndliStatus.INVALID_ARG\n"
            "with Emulator('x86_64') as emu:\n"
            "    try:\n"
            "        emu.set_jit(True)\n"
            "        raise AssertionError('emu jit must fail')\n"
            "    except GndliError as e:\n"
            "        assert e.status_enum == GndliStatus.POLICY_DENIED\n"
            "try:\n"
            "    Machine.from_board('aarch64_virt', use_jit=True)\n"
            "    raise AssertionError('board jit must fail')\n"
            "except GndliError as e:\n"
            "    assert e.status_enum == GndliStatus.POLICY_DENIED\n"
            "with Machine() as m:\n"
            "    try:\n"
            "        m.add_chip(0, 'c0', 'x86_64', use_jit=True)\n"
            "        raise AssertionError('add_chip jit must fail')\n"
            "    except GndliError as e:\n"
            "        assert e.status_enum == GndliStatus.POLICY_DENIED\n"
            "    c0 = m.add_chip(0, 'c0', 'x86_64', use_jit=False)\n"
            "    try:\n"
            "        c0.set_jit(True)\n"
            "        raise AssertionError('chip set_jit must fail')\n"
            "    except GndliError as e:\n"
            "        assert e.status_enum == GndliStatus.POLICY_DENIED\n"
            "try:\n"
            "    World.from_spec({'machines': [{'name': 'm0', 'chips': [{'id': 0, 'name': 'c0', 'isa': 'x86:LE:64:default', 'use_jit': True}]}]})\n"
            "    raise AssertionError('world jit must fail')\n"
            "except GndliError as e:\n"
            "    assert e.status_enum == GndliStatus.POLICY_DENIED\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT / "python")
        if sd:
            env["GONDELI_SLEIGH_DIR"] = str(sd)
        else:
            # No external specs: the child falls back to the built-in Tier-1 bundle.
            env.pop("GONDELI_SLEIGH_DIR", None)
            env.pop("GONDELI_GHIDRA_SLA_DIR", None)
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"isolated sandbox latch subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )


if __name__ == "__main__":
    unittest.main()

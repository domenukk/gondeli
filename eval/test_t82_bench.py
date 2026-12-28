#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Unit tests for `eval/t82_bench.py` verdict gating."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

SCRIPT_PATH = Path(__file__).resolve().parent / "t82_bench.py"


def load_module():
    spec = importlib.util.spec_from_file_location("t82_bench", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class T82BenchVerdictTests(unittest.TestCase):
    def test_accepts_matching_stdout_zero_rwx_and_clean_exit(self) -> None:
        mod = load_module()
        row = {
            "stdout": "fib:0000000000000023",
            "rwx": 0,
            "exit": mod.EXPECTED_EXIT_STATUS,
        }
        self.assertTrue(mod.is_row_ok(row, "fib:0000000000000023"))

    def test_rejects_fault_even_when_stdout_matches(self) -> None:
        mod = load_module()
        row = {
            "stdout": "fib:0000000000000023",
            "rwx": 0,
            "exit": "memory fault (no_exec) at s0:0x7ffeeed8",
        }
        self.assertFalse(mod.is_row_ok(row, "fib:0000000000000023"))

    def test_rejects_nonzero_exit_rwx_and_stdout_mismatch(self) -> None:
        mod = load_module()
        base = {
            "stdout": "ok",
            "rwx": 0,
            "exit": mod.EXPECTED_EXIT_STATUS,
        }
        self.assertFalse(mod.is_row_ok({**base, "exit": "syscall exit (1)"}, "ok"))
        self.assertFalse(mod.is_row_ok({**base, "rwx": 1}, "ok"))
        self.assertFalse(mod.is_row_ok(base, "different"))
        self.assertIn("stdout=", mod.format_row_status(base, "different"))
        self.assertIn("exit=syscall exit (1)", mod.format_row_status({**base, "exit": "syscall exit (1)"}, "ok"))
        self.assertIn("rwx=1", mod.format_row_status({**base, "rwx": 1}, "ok"))
        self.assertEqual(mod.format_row_status(base, "ok"), "OK")

    def test_rejects_zero_runs(self) -> None:
        mod = load_module()
        with self.assertRaises(SystemExit):
            mod.main(["--runs", "0"])


if __name__ == "__main__":
    unittest.main()

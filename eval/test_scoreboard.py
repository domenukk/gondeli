#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Unit tests for `scripts/hillclimb_scoreboard.py` and `docs/hillclimb_ledger.json`."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "hillclimb_scoreboard.py"
LEDGER_PATH = REPO_ROOT / "docs" / "hillclimb_ledger.json"


def load_module():
    spec = importlib.util.spec_from_file_location("hillclimb_scoreboard", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SB = load_module()


class ScoreboardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = SB.load_ledger(LEDGER_PATH)

    def test_exactly_58_unique_gates_and_valid_schema(self) -> None:
        errors = SB.validate_ledger(self.ledger)
        self.assertEqual(errors, [], f"ledger schema errors: {errors}")
        gates = self.ledger["gates"]
        self.assertEqual(len(gates), 58)
        ids = [g["id"] for g in gates]
        self.assertEqual(len(set(ids)), 58)
        self.assertEqual(ids, sorted(ids))

    def test_covers_all_pillars_and_tiers_and_baseline_pass_floor(self) -> None:
        gates = self.ledger["gates"]
        pillars = {g["pillar"] for g in gates}
        tiers = {g["tier"] for g in gates}
        self.assertEqual(pillars, {"P1", "P2", "P3", "P4", "P5"})
        self.assertEqual(tiers, {"T1", "T2", "T3", "T4", "T5", "T6"})
        passed = sum(1 for g in gates if g["status"] == "PASS")
        self.assertGreaterEqual(passed, 30, f"expected >= 30 PASS baseline gates, got {passed}")

    def test_no_hardcoded_internal_paths_or_refs(self) -> None:
        for path in (SCRIPT_PATH, LEDGER_PATH):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("gondeli-refs", text, f"{path.name} must not hardcode gondeli-refs")
            self.assertNotIn("gondeli-tools", text, f"{path.name} must not hardcode gondeli-tools")

    def test_symmetric_status_rules(self) -> None:
        self.assertEqual(SB.evaluate_status(100, 100, ">="), "PASS")
        self.assertEqual(SB.evaluate_status(100.1, 100, ">="), "PASS")
        self.assertEqual(SB.evaluate_status(99.9, 100, ">="), "FAIL")
        self.assertEqual(SB.evaluate_status(1.26, 1.26, "<="), "PASS")
        self.assertEqual(SB.evaluate_status(1.27, 1.26, "<="), "FAIL")
        self.assertEqual(SB.evaluate_status(0, 0, "=="), "PASS")
        self.assertEqual(SB.evaluate_status(1, 0, "=="), "FAIL")
        self.assertEqual(SB.evaluate_status(True, True, "bool"), "PASS")
        self.assertEqual(SB.evaluate_status(False, True, "bool"), "FAIL")
        self.assertEqual(SB.evaluate_status(None, 10, ">=", "PENDING"), "PENDING")
        self.assertEqual(SB.evaluate_status(None, 10, ">=", "UNMEASURED"), "UNMEASURED")
        self.assertEqual(SB.evaluate_status(None, 10, ">=", "PASS"), "UNMEASURED")

    def test_rejects_mismatched_status_and_duplicate_id(self) -> None:
        bad = copy.deepcopy(self.ledger)
        bad["gates"][0]["status"] = "FAIL" if bad["gates"][0]["status"] == "PASS" else "PASS"
        self.assertTrue(SB.validate_ledger(bad))

        dup = copy.deepcopy(self.ledger)
        dup["gates"][1]["id"] = dup["gates"][0]["id"]
        self.assertTrue(any("duplicate" in e for e in SB.validate_ledger(dup)))

        short = copy.deepcopy(self.ledger)
        short["gates"].pop()
        self.assertTrue(any("58" in e for e in SB.validate_ledger(short)))

    def test_deterministic_roundtrip_and_immutable_target(self) -> None:
        raw_disk = LEDGER_PATH.read_text(encoding="utf-8")
        self.assertEqual(raw_disk, SB.canonical_dumps(self.ledger))

        with tempfile.TemporaryDirectory(prefix="gndli-sb-test-", dir="/tmp") as td:
            tmp_ledger = Path(td) / "ledger.json"
            tmp_ledger.write_text(raw_disk, encoding="utf-8")
            orig_target = next(g["target"] for g in self.ledger["gates"] if g["id"] == "P1-15")

            # Set to passing value and verify deterministic sorted serialization.
            r1 = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--ledger", str(tmp_ledger), "--update", "P1-15", "10", "--commit", "abc1234"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            snap1 = tmp_ledger.read_text(encoding="utf-8")

            r2 = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--ledger", str(tmp_ledger), "--update", "P1-15", "10", "--commit", "abc1234"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertEqual(snap1, tmp_ledger.read_text(encoding="utf-8"))

            loaded = json.loads(snap1)
            gate = next(g for g in loaded["gates"] if g["id"] == "P1-15")
            self.assertEqual(gate["target"], orig_target)
            self.assertEqual(gate["status"], "PASS")
            self.assertEqual(gate["measured_value"], 10)
            self.assertEqual(gate["commit"], "abc1234")

            # Clear all FAIL gates (P1-15 is now PASS) -> --check should exit 0.
            for g in loaded["gates"]:
                if g["status"] == "FAIL":
                    g["measured_value"] = None
                    g["status"] = "PENDING"
            SB.save_ledger(tmp_ledger, loaded)
            chk_ok = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--ledger", str(tmp_ledger), "--check"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(chk_ok.returncode, 0, chk_ok.stderr)

            # Introduce a FAIL -> --check must exit non-zero.
            r_fail = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--ledger", str(tmp_ledger), "--update", "P1-15", "1", "--commit", "deadbee", "--check"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(r_fail.returncode, 0)
            self.assertIn("P1-15", r_fail.stderr)

    def test_summary_outputs_all_58_rows(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--ledger", str(LEDGER_PATH), "--summary"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        rows = [ln for ln in proc.stdout.splitlines() if ln.startswith("| `P")]
        self.assertEqual(len(rows), 58)


if __name__ == "__main__":
    unittest.main()

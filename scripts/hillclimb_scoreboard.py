#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Automated 58-gate Gondeli v2-Apex hillclimb scoreboard and ledger tool.

Manages `docs/hillclimb_ledger.json` with immutable `target` fields (never reset
on `--update`), symmetric status evaluation across all gates, deterministic sorted
JSON serialization, markdown summary rendering, and strict schema validation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

EXPECTED_GATE_COUNT = 58
VALID_PILLARS = frozenset({"P1", "P2", "P3", "P4", "P5"})
VALID_TIERS = frozenset({"T1", "T2", "T3", "T4", "T5", "T6"})
VALID_STATUSES = frozenset({"PASS", "FAIL", "PENDING", "UNMEASURED"})
VALID_COMPARATORS = frozenset({">=", "<=", "==", "bool"})
REQUIRED_GATE_FIELDS = frozenset(
    {
        "id",
        "pillar",
        "tier",
        "name",
        "comparator",
        "target",
        "unit",
        "measured_value",
        "status",
        "commit",
        "evidence_cmd",
    }
)
IMMUTABLE_TOP_FIELDS = ("schema_version", "baseline_commit")
IMMUTABLE_GATE_FIELDS = ("pillar", "tier", "name", "comparator", "target", "unit", "v1_anchor")


def is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def evaluate_status(
    measured_value: Any,
    target: Any,
    comparator: str,
    unset_status: str = "UNMEASURED",
) -> str:
    """Symmetrically classify a gate's status purely from (measured_value, target, comparator)."""
    if comparator not in VALID_COMPARATORS:
        raise ValueError(f"unsupported comparator `{comparator}`")
    if measured_value is None:
        return "PENDING" if unset_status == "PENDING" else "UNMEASURED"
    if comparator == "bool":
        if not isinstance(measured_value, bool) or not isinstance(target, bool):
            raise ValueError("`bool` comparator requires boolean measured_value and target")
        return "PASS" if measured_value is target else "FAIL"
    if comparator == "==":
        if is_number(measured_value) and is_number(target):
            return "PASS" if abs(float(measured_value) - float(target)) <= 1e-9 else "FAIL"
        return "PASS" if measured_value == target else "FAIL"
    if not is_number(measured_value) or not is_number(target):
        raise ValueError(f"`{comparator}` comparator requires numeric measured_value and target")
    mv = float(measured_value)
    tv = float(target)
    if comparator == ">=":
        return "PASS" if mv >= tv else "FAIL"
    return "PASS" if mv <= tv else "FAIL"


def parse_cli_value(raw: str, comparator: str) -> Any:
    """Parse a CLI `--update <gate> <value>` argument according to the gate comparator."""
    tok = raw.strip()
    low = tok.lower()
    if low in {"null", "none", ""}:
        return None
    if comparator == "bool":
        if low in {"true", "1", "yes", "pass"}:
            return True
        if low in {"false", "0", "no", "fail"}:
            return False
        raise ValueError(f"invalid boolean value `{raw}` (expected true/false/null)")
    if comparator in {">=", "<="}:
        return _parse_num(tok)
    try:
        return _parse_num(tok)
    except ValueError:
        if low == "true":
            return True
        if low == "false":
            return False
        return tok


def _parse_num(tok: str) -> int | float:
    try:
        return int(tok, 10)
    except ValueError:
        val = float(tok)
        if not math.isfinite(val):
            raise ValueError(f"non-finite number `{tok}`") from None
        return val


def validate_ledger(data: Any) -> list[str]:
    """Validate schema invariants, uniqueness, and symmetric status consistency."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["ledger root must be a JSON object"]
    if data.get("schema_version") != 1:
        errors.append(f"schema_version must be 1 (got {data.get('schema_version')!r})")
    gates = data.get("gates")
    if not isinstance(gates, list):
        errors.append("`gates` must be a JSON list")
        return errors
    if len(gates) != EXPECTED_GATE_COUNT:
        errors.append(f"expected exactly {EXPECTED_GATE_COUNT} gates, found {len(gates)}")

    seen: set[str] = set()
    for idx, gate in enumerate(gates):
        if not isinstance(gate, dict):
            errors.append(f"gates[{idx}]: must be an object")
            continue
        missing = sorted(REQUIRED_GATE_FIELDS - set(gate))
        if missing:
            errors.append(f"gates[{idx}]: missing fields {missing}")
            continue
        gid = gate["id"]
        if not isinstance(gid, str) or not gid.strip():
            errors.append(f"gates[{idx}]: `id` must be a non-empty string")
            continue
        if gid in seen:
            errors.append(f"{gid}: duplicate gate ID")
        seen.add(gid)

        if gate["pillar"] not in VALID_PILLARS:
            errors.append(f"{gid}: invalid pillar `{gate['pillar']}`")
        if gate["tier"] not in VALID_TIERS:
            errors.append(f"{gid}: invalid tier `{gate['tier']}`")
        if gate["comparator"] not in VALID_COMPARATORS:
            errors.append(f"{gid}: invalid comparator `{gate['comparator']}`")
            continue
        if gate["status"] not in VALID_STATUSES:
            errors.append(f"{gid}: invalid status `{gate['status']}`")
            continue
        if gate["target"] is None:
            errors.append(f"{gid}: `target` must not be null")
            continue
        if not isinstance(gate["name"], str) or not gate["name"].strip():
            errors.append(f"{gid}: `name` must be a non-empty string")
        if not isinstance(gate["unit"], str):
            errors.append(f"{gid}: `unit` must be a string")
        if gate["commit"] is not None and not isinstance(gate["commit"], str):
            errors.append(f"{gid}: `commit` must be a string or null")
        if not isinstance(gate["evidence_cmd"], str) or not gate["evidence_cmd"].strip():
            errors.append(f"{gid}: `evidence_cmd` must be a non-empty string")

        try:
            expected = evaluate_status(
                gate["measured_value"],
                gate["target"],
                gate["comparator"],
                unset_status=gate["status"],
            )
        except ValueError as exc:
            errors.append(f"{gid}: {exc}")
            continue
        if gate["status"] != expected:
            errors.append(
                f"{gid}: status `{gate['status']}` disagrees with symmetric rule "
                f"(expected `{expected}` for measured={gate['measured_value']!r} "
                f"{gate['comparator']} target={gate['target']!r})"
            )
    return errors


def canonical_dumps(data: dict[str, Any]) -> str:
    """Serialize the ledger deterministically with gates ordered by ID and sorted keys."""
    normalized = dict(data)
    normalized["gates"] = sorted(data["gates"], key=lambda g: str(g["id"]))
    return json.dumps(normalized, indent=2, sort_keys=True) + "\n"


def load_ledger(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"[scoreboard] error: ledger not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write_text(path: Path, content: str) -> None:
    """Write UTF-8 text via a sibling `.tmp` file, fsync, and atomic `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    orig_mode: int | None = None
    try:
        orig_mode = stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        orig_mode = None
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            if orig_mode is not None:
                os.fchmod(fh.fileno(), orig_mode)
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def save_ledger(path: Path, data: dict[str, Any]) -> None:
    atomic_write_text(path, canonical_dumps(data))


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return bool(a == b)


def check_ratchet(prev_data: Any, curr_data: Any) -> list[str]:
    """Verify zero `PASS` status regressions and zero immutable-field drift vs `prev_data`."""
    errors: list[str] = []
    for err in validate_ledger(prev_data):
        errors.append(f"prev: {err}")
    for err in validate_ledger(curr_data):
        errors.append(f"curr: {err}")
    if errors:
        return errors

    for field in IMMUTABLE_TOP_FIELDS:
        if (field in prev_data) != (field in curr_data) or not _values_equal(prev_data.get(field), curr_data.get(field)):
            errors.append(
                f"top-level `{field}` drifted: {prev_data.get(field)!r} -> {curr_data.get(field)!r}"
            )

    prev_by_id = {g["id"]: g for g in prev_data["gates"]}
    curr_by_id = {g["id"]: g for g in curr_data["gates"]}
    for gid in sorted(set(prev_by_id) - set(curr_by_id)):
        errors.append(f"{gid}: gate removed")
    for gid in sorted(set(curr_by_id) - set(prev_by_id)):
        errors.append(f"{gid}: unexpected gate added")

    for gid in sorted(set(prev_by_id) & set(curr_by_id)):
        pg, cg = prev_by_id[gid], curr_by_id[gid]
        for field in IMMUTABLE_GATE_FIELDS:
            if (field in pg) != (field in cg) or not _values_equal(pg.get(field), cg.get(field)):
                errors.append(f"{gid}: immutable field `{field}` drifted: {pg.get(field)!r} -> {cg.get(field)!r}")
        if pg["status"] == "PASS" and cg["status"] != "PASS":
            errors.append(f"{gid}: status regression PASS -> {cg['status']}")
    return errors


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign test p-value under H0: p = 0.5 (ties excluded)."""
    if isinstance(wins, bool) or isinstance(losses, bool) or not isinstance(wins, int) or not isinstance(losses, int):
        raise ValueError("wins and losses must be non-negative integers")
    if wins < 0 or losses < 0:
        raise ValueError(f"wins and losses must be >= 0 (got {wins}, {losses})")
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    num = 2 * tail
    denom = 1 << n
    if num >= denom:
        return 1.0
    return float(Fraction(num, denom))


def current_git_sha(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else "unknown"


def update_gate(
    data: dict[str, Any],
    gate_id: str,
    raw_value: str,
    commit: str,
    unset_status: str = "UNMEASURED",
    evidence_cmd: str | None = None,
) -> dict[str, Any]:
    """Update a single gate's `measured_value` and `status` without mutating `target`."""
    if unset_status not in {"PENDING", "UNMEASURED"}:
        raise ValueError("`unset_status` must be PENDING or UNMEASURED")
    for gate in data.get("gates", []):
        if gate.get("id") == gate_id:
            parsed = parse_cli_value(raw_value, gate["comparator"])
            new_status = evaluate_status(parsed, gate["target"], gate["comparator"], unset_status)
            gate["measured_value"] = parsed
            gate["status"] = new_status
            gate["commit"] = commit if parsed is not None else gate.get("commit")
            if evidence_cmd is not None:
                gate["evidence_cmd"] = evidence_cmd
            return gate
    raise KeyError(f"unknown gate ID `{gate_id}`")


def _fmt_val(val: Any, unit: str) -> str:
    if val is None:
        return "—"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float):
        text = f"{val:g}"
    else:
        text = str(val)
    return f"{text} {unit}".strip() if unit else text


def render_summary(data: dict[str, Any]) -> str:
    """Render a deterministic markdown summary table of all 58 gates."""
    gates = sorted(data["gates"], key=lambda g: str(g["id"]))
    counts = {s: 0 for s in ("PASS", "FAIL", "PENDING", "UNMEASURED")}
    for g in gates:
        counts[g["status"]] = counts.get(g["status"], 0) + 1

    lines = [
        f"# Gondeli Hillclimb Scoreboard ({len(gates)} Gates)",
        "",
        f"- **PASS:** {counts['PASS']} / {len(gates)} | **FAIL:** {counts['FAIL']} "
        f"| **PENDING:** {counts['PENDING']} | **UNMEASURED:** {counts['UNMEASURED']}",
        f"- **Baseline commit:** `{data.get('baseline_commit', 'unknown')}`",
        "",
        "| ID | Pillar | Tier | Gate | Measured | Target | Status | Commit |",
        "| --- | :---: | :---: | --- | ---: | ---: | :---: | --- |",
    ]
    for g in gates:
        meas = _fmt_val(g["measured_value"], g["unit"])
        targ = f"{g['comparator']} {_fmt_val(g['target'], g['unit'])}"
        commit = f"`{g['commit']}`" if g.get("commit") else "—"
        lines.append(
            f"| `{g['id']}` | {g['pillar']} | {g['tier']} | {g['name']} "
            f"| {meas} | {targ} | **{g['status']}** | {commit} |"
        )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="Gondeli 58-gate hillclimb scoreboard.")
    p.add_argument(
        "--ledger",
        type=Path,
        default=repo_root / "docs" / "hillclimb_ledger.json",
        help="Path to hillclimb_ledger.json.",
    )
    p.add_argument("--summary", action="store_true", help="Print markdown scoreboard table.")
    p.add_argument("--check", action="store_true", help="Validate schema and fail on any FAIL gate.")
    p.add_argument(
        "--strict-unmeasured",
        action="store_true",
        help="With --check, also fail if any gate is UNMEASURED.",
    )
    p.add_argument(
        "--update",
        nargs=2,
        metavar=("GATE", "VALUE"),
        help="Update measured_value for GATE (pass `null` to clear; target is immutable).",
    )
    p.add_argument("--commit", default=None, help="Commit SHA recorded by --update.")
    p.add_argument(
        "--unset-status",
        default="UNMEASURED",
        choices=("PENDING", "UNMEASURED"),
        help="Status assigned when --update sets VALUE to null.",
    )
    p.add_argument("--evidence-cmd", default=None, help="Optional evidence_cmd override on --update.")
    p.add_argument(
        "--ratchet",
        type=Path,
        default=None,
        metavar="PREV_LEDGER",
        help="Fail if any gate regressed from PASS or any immutable field drifted vs PREV_LEDGER.",
    )
    p.add_argument(
        "--sign-test",
        nargs=2,
        type=int,
        default=None,
        metavar=("WINS", "LOSSES"),
        help="Compute exact two-sided binomial sign-test p-value for blind-judge W-L counts (ties excluded).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    args = parse_args(argv)
    if not (args.summary or args.check or args.update or args.ratchet is not None or args.sign_test is not None):
        args.summary = True

    if args.sign_test is not None:
        wins, losses = args.sign_test
        try:
            pval = sign_test(wins, losses)
        except ValueError as exc:
            print(f"[scoreboard] error: {exc}", file=sys.stderr)
            return 2
        sig = "yes" if pval < 0.05 else "no"
        print(
            f"[scoreboard] sign_test: W={wins} L={losses} n={wins + losses} "
            f"p={pval:.6g} (two-sided exact binomial, H0: p=0.5, sig@0.05={sig})"
        )
        if not (args.summary or args.check or args.update or args.ratchet is not None):
            return 0

    data = load_ledger(args.ledger)
    prev_data = load_ledger(args.ratchet) if args.ratchet is not None else None
    ratchet_verified = False

    if args.update:
        gate_id, raw_val = args.update
        commit = args.commit or current_git_sha(repo_root)
        try:
            updated = update_gate(
                data,
                gate_id,
                raw_val,
                commit,
                unset_status=args.unset_status,
                evidence_cmd=args.evidence_cmd,
            )
        except (KeyError, ValueError) as exc:
            print(f"[scoreboard] error: {exc}", file=sys.stderr)
            return 2
        errors = validate_ledger(data)
        if errors:
            print("[scoreboard] error: update produced invalid ledger:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 2
        if prev_data is not None:
            r_errors = check_ratchet(prev_data, data)
            if r_errors:
                print(f"[scoreboard] RATCHET FAILED ({len(r_errors)} violation(s)):", file=sys.stderr)
                for err in r_errors:
                    print(f"  - {err}", file=sys.stderr)
                return 1
            ratchet_verified = True
        save_ledger(args.ledger, data)
        print(
            f"[scoreboard] updated {updated['id']}: measured={updated['measured_value']!r} "
            f"status={updated['status']} commit={updated['commit']}"
        )

    if args.summary:
        print(render_summary(data), end="")

    if prev_data is not None:
        if not ratchet_verified:
            r_errors = check_ratchet(prev_data, data)
            if r_errors:
                print(f"[scoreboard] RATCHET FAILED ({len(r_errors)} violation(s)):", file=sys.stderr)
                for err in r_errors:
                    print(f"  - {err}", file=sys.stderr)
                return 1
        prev_status = {g["id"]: g["status"] for g in prev_data["gates"]}
        newly_pass = sum(
            1 for g in data["gates"] if g["status"] == "PASS" and prev_status.get(g["id"]) != "PASS"
        )
        print(
            f"[scoreboard] RATCHET OK: 0 regressions, 0 immutable-field drifts "
            f"({len(data['gates'])} gates, {newly_pass} newly PASS)"
        )

    if args.check:
        errors = validate_ledger(data)
        if errors:
            print(f"[scoreboard] schema FAILED ({len(errors)} error(s)):", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
        failed = [g["id"] for g in data["gates"] if g["status"] == "FAIL"]
        unmeas = [g["id"] for g in data["gates"] if g["status"] == "UNMEASURED"]
        if failed:
            print(
                f"[scoreboard] CHECK FAILED: {len(failed)} gate(s) in FAIL: {', '.join(sorted(failed))}",
                file=sys.stderr,
            )
            return 1
        if args.strict_unmeasured and unmeas:
            print(
                f"[scoreboard] CHECK FAILED: {len(unmeas)} gate(s) UNMEASURED: {', '.join(sorted(unmeas))}",
                file=sys.stderr,
            )
            return 1
        passed = sum(1 for g in data["gates"] if g["status"] == "PASS")
        print(f"[scoreboard] CHECK OK: {passed}/{len(data['gates'])} PASS, 0 FAIL")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

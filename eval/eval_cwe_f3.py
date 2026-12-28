#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Clean-room F1 -> F3 CWE witness promotion benchmark harness for `gndli-query`.

Runs `gndql --cwe-scan --promote-f3 --z3 --json` across all 19 `x86_64` corpus binaries
(`-O0` and `-O2`, plus `.stripped.elf` when `--include-stripped` is passed), reporting
`F1` vs `F2` vs `F3` counts, concrete witness summaries, and asserting `0` false `F3`
promotions on clean binaries (`01..14`) and cross-CWE checks.

SLEIGH processor specs are resolved strictly from `--processors-dir`, `--sleigh-cache`,
or the `GONDELI_SLEIGH_DIR` environment variable (fail-closed; no implicit lookups).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

SECURITY_CWES: tuple[str, ...] = (
    "CWE-121",
    "CWE-190",
    "CWE-134",
    "CWE-416",
    "CWE-078",
)

EXPECTED_CWE_BY_PREFIX: dict[str, str] = {
    "15_cwe121_stack_overflow": "CWE-121",
    "16_cwe190_int_overflow": "CWE-190",
    "17_cwe134_format_string": "CWE-134",
    "18_cwe416_uaf_pattern": "CWE-416",
    "19_cwe078_cmd_injection": "CWE-078",
}


def resolve_processors_dir(args: argparse.Namespace) -> Path | None:
    raw = args.processors_dir or os.environ.get("GONDELI_SLEIGH_DIR")
    if not raw:
        return None
    p = Path(raw).expanduser().resolve()
    if not p.is_dir():
        raise SystemExit(f"error: processors dir does not exist: {p}")
    return p


def ensure_gndql_bin(repo_root: Path, explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            raise SystemExit(f"error: --gndql-bin does not exist: {p}")
        return p
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", repo_root / "target"))
    candidate = target_dir / "release" / "examples" / "gndql"
    if candidate.is_file():
        return candidate
    print("[eval_cwe_f3] building release gndql example...", file=sys.stderr)
    subprocess.run(
        ["cargo", "build", "--release", "-p", "gndli-query", "--example", "gndql"],
        cwd=repo_root,
        check=True,
    )
    if not candidate.is_file():
        raise SystemExit(f"error: built gndql binary missing at {candidate}")
    return candidate


def run_gndql(
    gndql_bin: Path,
    binary: Path,
    processors_dir: Path | None,
    cache_dir: Path,
    use_z3: bool,
    timeout_s: float,
) -> dict[str, Any]:
    cmd = [
        str(gndql_bin),
        "--cwe-scan",
        "--promote-f3",
        "--binary",
        str(binary),
        "--cache",
        str(cache_dir),
        "--json",
    ]
    if processors_dir is not None:
        cmd.extend(["--processors-dir", str(processors_dir)])
    if use_z3:
        cmd.append("--z3")
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"gndql exited {proc.returncode} on {binary.name}: {proc.stderr.strip()}"
        )
    return json.loads(proc.stdout)


def iter_corpus_binaries(
    corpus_root: Path, opts: list[str], include_stripped: bool
) -> list[tuple[str, str, bool, Path]]:
    items: list[tuple[str, str, bool, Path]] = []
    for opt in opts:
        opt_dir = corpus_root / opt
        if not opt_dir.is_dir():
            continue
        for path in sorted(opt_dir.iterdir()):
            if not path.is_file() or not path.name.endswith(".elf"):
                continue
            is_stripped = path.name.endswith(".stripped.elf")
            if is_stripped and not include_stripped:
                continue
            stem = path.name[: -len(".stripped.elf")] if is_stripped else path.name[: -len(".elf")]
            items.append((opt, stem, is_stripped, path))
    return items


def summarize_witness(promo: dict[str, Any]) -> str:
    parts: list[str] = []
    reason = promo.get("oracle_reason")
    if reason:
        parts.append(str(reason))
    argv = promo.get("argv_used") or []
    if argv:
        parts.append(f"argv={argv}")
    env = promo.get("env_used") or {}
    if env:
        parts.append(f"env={env}")
    return "; ".join(parts)


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Evaluate F1 -> F3 CWE witness promotion.")
    parser.add_argument("--processors-dir", help="Path to Ghidra Processors directory.")
    parser.add_argument("--sleigh-cache", help="Directory for compiled .gisa cache files.")
    parser.add_argument("--gndql-bin", help="Prebuilt gndql example binary path.")
    parser.add_argument(
        "--corpus-dir",
        default=str(repo_root / "eval" / "corpus_out" / "gcc"),
        help="x86_64 corpus root containing O0/ and O2/ subdirectories.",
    )
    parser.add_argument("--opts", default="O0,O2", help="Comma-separated opt levels (default O0,O2).")
    parser.add_argument("--include-stripped", action="store_true", help="Also evaluate .stripped.elf.")
    parser.add_argument("--no-z3", action="store_true", help="Use PureRustBvSolver instead of z3.")
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-binary timeout in seconds.")
    parser.add_argument("--json-out", help="Optional path to write full JSON report.")
    args = parser.parse_args(argv)

    processors_dir = resolve_processors_dir(args)
    if processors_dir is None and not args.sleigh_cache:
        raise SystemExit(
            "error: pass --processors-dir, --sleigh-cache, or set GONDELI_SLEIGH_DIR (fail-closed)"
        )

    use_z3 = not args.no_z3 and shutil.which("z3") is not None
    if not args.no_z3 and not use_z3:
        print("[eval_cwe_f3] warning: `z3` not found in PATH; falling back to PureRustBvSolver", file=sys.stderr)

    gndql_bin = ensure_gndql_bin(repo_root, args.gndql_bin)
    corpus_root = Path(args.corpus_dir).expanduser().resolve()
    opts = [o.strip() for o in args.opts.split(",") if o.strip()]
    items = iter_corpus_binaries(corpus_root, opts, args.include_stripped)
    if not items:
        raise SystemExit(f"error: no corpus binaries found under {corpus_root} for opts={opts}")

    tmp_ctx = None
    if args.sleigh_cache:
        cache_dir = Path(args.sleigh_cache).expanduser().resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="gndli_eval_cwe_f3_")
        cache_dir = Path(tmp_ctx.name)

    t0 = time.monotonic()
    totals = {"F1": 0, "F2": 0, "F3": 0}
    promoted_cwes_by_slice: dict[str, set[str]] = {}
    false_f3: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    try:
        for opt, stem, is_stripped, path in items:
            tag = f"{opt}{':stripped' if is_stripped else ''}"
            promoted_cwes_by_slice.setdefault(tag, set())
            expected = EXPECTED_CWE_BY_PREFIX.get(stem)
            data = run_gndql(gndql_bin, path, processors_dir, cache_dir, use_z3, args.timeout)
            findings = data.get("findings", [])
            promos = data.get("promotions", [])
            core = [f for f in findings if f.get("rule_id") in SECURITY_CWES]
            counts = {"F1": 0, "F2": 0, "F3": 0}
            for f in core:
                fid = f.get("fidelity", "F1")
                if fid in counts:
                    counts[fid] += 1
                    totals[fid] += 1
                if fid == "F3":
                    rule = f.get("rule_id")
                    if expected == rule:
                        promoted_cwes_by_slice[tag].add(str(rule))
                    else:
                        false_f3.append(
                            {
                                "slice": tag,
                                "binary": path.name,
                                "rule_id": rule,
                                "expected": expected,
                                "message": f.get("message"),
                            }
                        )
            f3_summaries = [
                summarize_witness(p)
                for p in promos
                if (p.get("finding") or {}).get("fidelity") == "F3"
            ]
            rows.append(
                {
                    "slice": tag,
                    "binary": path.name,
                    "expected": expected,
                    "counts": counts,
                    "f3_witnesses": f3_summaries,
                }
            )
            if expected or counts["F3"] or counts["F2"] or counts["F1"]:
                summary = f3_summaries[0] if f3_summaries else "-"
                print(
                    f"[{tag}] {path.name:<38} F1={counts['F1']} F2={counts['F2']} F3={counts['F3']}  {summary}"
                )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    elapsed = time.monotonic() - t0
    print("-" * 88)
    print(
        f"Total ({len(items)} binaries, z3={use_z3}, {elapsed:.2f}s): "
        f"F1={totals['F1']} F2={totals['F2']} F3={totals['F3']} false_F3={len(false_f3)}"
    )
    ok = len(false_f3) == 0
    for tag, got in sorted(promoted_cwes_by_slice.items()):
        missing = sorted(set(SECURITY_CWES) - got)
        print(f"  {tag:<14}: {len(got)}/5 CWE classes promoted to F3 (missing={missing})")
        if not tag.endswith(":stripped") and len(got) < len(SECURITY_CWES):
            ok = False

    if false_f3:
        print("FALSE F3 PROMOTIONS:", file=sys.stderr)
        for item in false_f3:
            print(f"  {item}", file=sys.stderr)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.write_text(
            json.dumps(
                {
                    "totals": totals,
                    "promoted_by_slice": {k: sorted(v) for k, v in sorted(promoted_cwes_by_slice.items())},
                    "false_f3": false_f3,
                    "rows": rows,
                    "elapsed_s": round(elapsed, 3),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

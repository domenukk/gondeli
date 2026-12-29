#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Bounded live `kvm-unit-tests` (KUT) runner against `gndli-system`'s `sys_boot` example.

Executes pre-built AArch64 `.flat` images (default: `kvm-unit-tests/arm/*.flat`) using
`load_aarch64_linux` (which places raw flat binaries at `RAM_BASE + 0x80000` and passes a
generated DTB in `x0`), stops cleanly on `EXIT: STATUS=` (or timeout / instruction budget),
and reports exact `PASS` / `SKIP` / `FAIL` / `EARLY_STOP` / `TIMEOUT` / `ERROR` counts.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

EXIT_STATUS_RE = re.compile(r"EXIT:\s*STATUS=(\d+)")
SUMMARY_RE = re.compile(r"^SUMMARY:.*$", re.MULTILINE)
KUT_RAW_SKIP_STATUS = 77
DEFAULT_MAX_STEPS = 150_000_000
# Per-case default step-budget overrides (used only when `--max-steps` is omitted).
# `timer` executes 8 x 200 ms `mdelay` busy-waits (~160M virtual ticks at 100 MHz),
# which exceeds the 150M baseline and passes 18/18 at 250M.
CASE_MAX_STEPS: dict[str, int] = {
    "timer": 250_000_000,
}

# Curated 1-vCPU AArch64 subtest specs (matching `kvm-unit-tests/arm/unittests.cfg`).
DEFAULT_CASES: tuple[tuple[str, str, str], ...] = (
    ("dummy", "dummy.flat", ""),
    ("cache", "cache.flat", ""),
    ("gic-active", "gic.flat", "active"),
    ("selftest-setup", "selftest.flat", "setup smp=1 mem=128"),
    ("selftest-vectors-kernel", "selftest.flat", "vectors-kernel"),
    ("selftest-vectors-user", "selftest.flat", "vectors-user"),
    ("sieve", "sieve.flat", ""),
    ("spinlock-test", "spinlock-test.flat", ""),
    ("debug-bp", "debug.flat", "bp"),
    ("debug-wp", "debug.flat", "wp"),
    ("debug-ss", "debug.flat", "ss"),
    ("mte", "mte.flat", ""),
    ("pci-test", "pci-test.flat", ""),
    ("pmu", "pmu.flat", "cycle-counter"),
    ("psci", "psci.flat", ""),
    ("timer", "timer.flat", ""),
    ("pl031", "pl031.flat", ""),
    ("fpu", "fpu.flat", ""),
    ("micro-bench", "micro-bench.flat", ""),
)


def resolve_sleigh_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        p = explicit.expanduser().resolve()
        if p.is_dir():
            return p
        raise SystemExit(f"[test_kut] sleigh dir missing: {p}")
    for key in ("GONDELI_GHIDRA_SLA_DIR", "GONDELI_SLEIGH_DIR"):
        raw = os.environ.get(key, "").strip()
        if raw and Path(raw).expanduser().is_dir():
            return Path(raw).expanduser().resolve()
    raise SystemExit("[test_kut] set --sleigh-dir or GONDELI_GHIDRA_SLA_DIR / GONDELI_SLEIGH_DIR")


def classify_kut(serial: str, info: dict[str, Any] | None, timed_out: bool, rc: int) -> dict[str, Any]:
    passes = sum(1 for ln in serial.splitlines() if ln.startswith("PASS:"))
    fails = sum(1 for ln in serial.splitlines() if ln.startswith("FAIL:"))
    skips = sum(1 for ln in serial.splitlines() if ln.startswith("SKIP:"))
    summary_m = SUMMARY_RE.search(serial)
    summary_line = summary_m.group(0).strip() if summary_m else ""
    exit_m = EXIT_STATUS_RE.search(serial)
    kut_code: int | None = None
    if exit_m:
        raw_status = int(exit_m.group(1))
        kut_code = raw_status >> 1
        if kut_code == 0 and fails == 0:
            status = "PASS"
        elif raw_status == KUT_RAW_SKIP_STATUS and fails == 0:
            status = "SKIP"
        else:
            status = "FAIL"
    elif timed_out:
        status = "TIMEOUT"
    elif rc != 0:
        status = "ERROR"
    else:
        status = "EARLY_STOP"
    non_empty = [ln.strip() for ln in serial.splitlines() if ln.strip()]
    tail = summary_line or (non_empty[-1][:140] if non_empty else "")
    emu_exit = str(info.get("exit", "")) if info else ""
    detail = tail if tail else emu_exit
    return {
        "status": status,
        "kut_code": kut_code,
        "passes": passes,
        "fails": fails,
        "skips": skips,
        "emu_exit": emu_exit,
        "insns": int(info.get("icount", info.get("steps", info.get("insns", 0)))) if info else 0,
        "detail": detail[:200],
    }


def resolve_kut_dir(repo: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    env_raw = os.environ.get("GONDELI_KUT_DIR", "").strip()
    if env_raw:
        return Path(env_raw).expanduser().resolve()
    return (repo.parent / "gondeli-refs" / "kvm-unit-tests").resolve()


def main(argv: list[str] | None = None) -> int:
    repo = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Run AArch64 kvm-unit-tests `.flat` images on gndli-system.")
    ap.add_argument("--kut-dir", type=Path, default=None, help="Path to kvm-unit-tests checkout (or set GONDELI_KUT_DIR).")
    ap.add_argument("--sys-boot-bin", type=Path, default=None)
    ap.add_argument("--target-dir", type=Path, default=None)
    ap.add_argument("--sleigh-dir", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--arch", choices=("aarch64", "aarch64-el2"), default="aarch64")
    ap.add_argument("--only", type=str, default=None, help="Comma-separated case names (e.g. dummy,cache,sieve).")
    ap.add_argument("--ram-mib", type=int, default=128)
    ap.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help=f"Instruction budget per case (default: {DEFAULT_MAX_STEPS}, with per-case override `timer`={CASE_MAX_STEPS['timer']}).",
    )
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--no-jit", action="store_true")
    ap.add_argument("--no-fast-priv", action="store_true")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--strict", action="store_true", help="Exit 1 if any selected test fails or stops early.")
    args = ap.parse_args(argv)

    kut_dir = resolve_kut_dir(repo, args.kut_dir)
    arm_dir = kut_dir / "arm"
    if not arm_dir.is_dir():
        raise SystemExit(f"[test_kut] kvm-unit-tests arm dir not found: {arm_dir}")
    if args.only:
        want = [x.strip() for x in args.only.split(",") if x.strip()]
        known = {name for name, _, _ in DEFAULT_CASES}
        unknown = sorted(set(want) - known)
        if unknown:
            raise SystemExit(
                f"[test_kut] unknown --only case(s): {', '.join(unknown)} (known: {', '.join(sorted(known))})"
            )
        want_set = set(want)
        missing_files = [
            fname for name, fname, _ in DEFAULT_CASES if name in want_set and not (arm_dir / fname).is_file()
        ]
        if missing_files:
            raise SystemExit(f"[test_kut] missing `.flat` file(s) under {arm_dir}: {', '.join(missing_files)}")
        cases = [(name, arm_dir / fname, cmdline) for name, fname, cmdline in DEFAULT_CASES if name in want_set]
    else:
        cases = [(name, arm_dir / fname, cmdline) for name, fname, cmdline in DEFAULT_CASES if (arm_dir / fname).is_file()]
    if not cases:
        raise SystemExit(f"[test_kut] no matching `.flat` cases under {arm_dir}")

    sleigh_dir = resolve_sleigh_dir(args.sleigh_dir)
    target_dir = (
        args.target_dir.expanduser().resolve()
        if args.target_dir
        else Path(os.environ["CARGO_TARGET_DIR"]).expanduser().resolve()
        if "CARGO_TARGET_DIR" in os.environ
        else repo / "target"
    )
    sys_boot = args.sys_boot_bin.expanduser().resolve() if args.sys_boot_bin else target_dir / "release" / "examples" / "sys_boot"
    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(target_dir)
    if not sys_boot.is_file():
        subprocess.run(
            [
                "cargo", "build", "--release", "--offline", "--quiet",
                "--manifest-path", str(repo / "Cargo.toml"),
                "-p", "gndli-system", "--example", "sys_boot",
            ],
            env=env,
            check=True,
        )

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="gndli-kut-", dir="/tmp") as td:
        tdp = Path(td)
        cache_dir = args.cache_dir.expanduser().resolve() if args.cache_dir else Path("/tmp/gndli_sys_boot_isa_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        for case_name, flat, cmdline in cases:
            case_steps = args.max_steps if args.max_steps is not None else CASE_MAX_STEPS.get(case_name, DEFAULT_MAX_STEPS)
            ser_path = tdp / f"{case_name}.log"
            cmd = [
                str(sys_boot),
                "--arch", args.arch,
                "--kernel", str(flat),
                "--cmdline", cmdline,
                "--sleigh-dir", str(sleigh_dir),
                "--cache-dir", str(cache_dir),
                "--ram-mib", str(args.ram_mib),
                "--max-steps", str(case_steps),
                "--stop-marker", "EXIT: STATUS=",
                "--out-serial", str(ser_path),
                "--json",
            ]
            if not args.no_jit:
                cmd.append("--jit")
            if not args.no_fast_priv:
                cmd.append("--fast-priv")
            t0 = time.monotonic()
            timed_out = False
            rc = 0
            stdout = ""
            stderr = ""
            try:
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=args.timeout, check=False)
                rc = proc.returncode
                stdout = proc.stdout
                stderr = proc.stderr
            except subprocess.TimeoutExpired:
                timed_out = True
            wall_ms = round((time.monotonic() - t0) * 1000.0, 1)
            serial = ser_path.read_text(encoding="utf-8", errors="replace") if ser_path.is_file() else ""
            info: dict[str, Any] | None = None
            lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
            if lines and lines[-1].startswith("{"):
                try:
                    info = json.loads(lines[-1])
                except json.JSONDecodeError:
                    info = None
            cls = classify_kut(serial, info, timed_out, rc)
            if cls["status"] == "ERROR" and not cls["detail"] and stderr.strip():
                cls["detail"] = stderr.strip().splitlines()[-1][:200]
            rows.append({"name": case_name, "file": flat.name, "cmdline": cmdline, "max_steps": case_steps, "wall_ms": wall_ms, **cls})
            print(
                f"  {case_name:<24} {cls['status']:<10} p={cls['passes']:>2d} f={cls['fails']:>2d} "
                f"s={cls['skips']:>2d} {wall_ms:>7.1f} ms  {cls['detail'][:80]}"
            )

    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    summary = {
        "arch": args.arch,
        "jit": not args.no_jit,
        "max_steps": args.max_steps if args.max_steps is not None else DEFAULT_MAX_STEPS,
        "case_max_steps": {} if args.max_steps is not None else dict(CASE_MAX_STEPS),
        "total": len(rows),
        "counts": counts,
        "rows": rows,
    }
    print(f"[test_kut] total={len(rows)} arch={args.arch} jit={not args.no_jit} counts={counts}")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.strict and any(r["status"] not in ("PASS", "SKIP") for r in rows):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

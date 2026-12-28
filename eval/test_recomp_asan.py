#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""ASan + UBSan + LSan recompilation gate for Gondeli's exported C11 translation units.

Exports each selected `x86_64` corpus ELF via `--format export-c`, compiles and links
with `gcc -std=c11 -fsanitize=address,undefined -fno-omit-frame-pointer -lm`, executes
with `ASAN_OPTIONS=detect_leaks=1`, and asserts exit 0, bit-identical stdout against
the reference ELF, and zero ASan/UBSan/LSan diagnostics.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

sys.dont_write_bytecode = True

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "LeakSanitizer",
    "UndefinedBehaviorSanitizer",
    "runtime error:",
)


@dataclass
class AsanCaseResult:
    key: str
    exported: bool = False
    compiled: bool = False
    ran: bool = False
    exit_code: int | None = None
    stdout_match: bool = False
    sanitizer_clean: bool = False
    passed: bool = False
    detail: str = ""


def resolve_processors_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        if explicit.is_dir():
            return explicit.resolve()
        raise SystemExit(f"[test_recomp_asan] error: --processors-dir not found: {explicit}")
    env_val = os.environ.get("GONDELI_SLEIGH_DIR", "").strip()
    if not env_val:
        raise SystemExit(
            "[test_recomp_asan] error: set --processors-dir or $GONDELI_SLEIGH_DIR (fail-closed)"
        )
    cand = Path(env_val)
    if not cand.is_dir():
        raise SystemExit(f"[test_recomp_asan] error: $GONDELI_SLEIGH_DIR not found: {cand}")
    return cand.resolve()


def discover_x86_64_binaries(
    corpus_dir: Path, opts: list[str], selection: str
) -> list[tuple[str, Path]]:
    want = None if selection == "all" else {s.strip() for s in selection.split(",") if s.strip()}
    items: list[tuple[str, Path]] = []
    for opt in opts:
        opt_clean = opt.lstrip("-")
        opt_dir = corpus_dir / "gcc" / opt_clean
        if not opt_dir.is_dir():
            continue
        for elf in sorted(opt_dir.glob("*.elf")):
            if elf.name.endswith(".stripped.elf"):
                continue
            if want is not None and elf.stem not in want:
                continue
            items.append((f"x86_64__{opt_clean}__{elf.stem}", elf))
    return items


def defined_symbols(nm_bin: str, obj_files: list[Path]) -> set[str]:
    syms: set[str] = set()
    for obj in obj_files:
        proc = subprocess.run([nm_bin, "--defined-only", "-g", str(obj)], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            continue
        for line in proc.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 3:
                syms.add(parts[2])
    return syms


def build_export_cmd(
    gondeli_bin: Path, elf: Path, processors_dir: Path, sleigh_cache: Path | None, tu_dir: Path
) -> list[str]:
    if gondeli_bin.name == "gndli":
        cmd = [
            str(gondeli_bin),
            "decompile",
            str(elf),
            "--func",
            "all",
            "--format",
            "export-c",
            "--sleigh-dir",
            str(processors_dir),
            "--out",
            str(tu_dir),
        ]
    else:
        cmd = [
            str(gondeli_bin),
            "--binary",
            str(elf),
            "--func",
            "all",
            "--format",
            "export-c",
            "--processors-dir",
            str(processors_dir),
            "--lang",
            "x86:LE:64:default",
            "--compiler",
            "gcc",
            "--out",
            str(tu_dir),
        ]
    if sleigh_cache:
        cmd.extend(["--cache", str(sleigh_cache)])
    return cmd


def run_case(
    key: str,
    elf: Path,
    gondeli_bin: Path,
    gcc_bin: str,
    nm_bin: str,
    processors_dir: Path,
    sleigh_cache: Path | None,
    work_dir: Path,
    timeout: int,
) -> AsanCaseResult:
    res = AsanCaseResult(key=key)
    tu_dir = work_dir / key
    tu_dir.mkdir(parents=True, exist_ok=True)

    exp = subprocess.run(
        build_export_cmd(gondeli_bin, elf, processors_dir, sleigh_cache, tu_dir),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    c_files = sorted(tu_dir.glob("*.c"))
    if exp.returncode != 0 or not c_files:
        res.detail = f"export failed rc={exp.returncode}: {(exp.stderr or exp.stdout).strip()[:220]}"
        return res
    res.exported = True

    cflags = [
        "-std=c11",
        "-fsanitize=address,undefined",
        "-fno-omit-frame-pointer",
        "-g",
        f"-I{tu_dir}",
    ]
    objs: list[Path] = []
    for cf in c_files:
        obj = tu_dir / f"{cf.stem}.o"
        cp = subprocess.run([gcc_bin, *cflags, "-c", str(cf), "-o", str(obj)], capture_output=True, text=True, check=False)
        if cp.returncode != 0:
            res.detail = f"compile({cf.name}): {' | '.join(cp.stderr.strip().splitlines()[:3])}"
            return res
        objs.append(obj)

    syms = defined_symbols(nm_bin, objs)
    link_inputs = [str(o) for o in objs]
    if "main" not in syms and "gndli_main" in syms:
        drv = tu_dir / "_gndli_asan_driver.c"
        drv.write_text(
            "extern int gndli_main(int, char **);\nint main(int c, char **v) { return gndli_main(c, v); }\n",
            encoding="utf-8",
        )
        link_inputs.append(str(drv))
    elif "main" not in syms:
        res.detail = "missing `main` or `gndli_main` symbol"
        return res

    exe = tu_dir / "recomp_asan"
    lp = subprocess.run(
        [gcc_bin, "-std=c11", "-fsanitize=address,undefined", "-fno-omit-frame-pointer", *link_inputs, "-lm", "-o", str(exe)],
        capture_output=True,
        text=True,
        check=False,
    )
    if lp.returncode != 0:
        res.detail = f"link: {' | '.join(lp.stderr.strip().splitlines()[:3])}"
        return res
    res.compiled = True

    ref = subprocess.run([str(elf)], capture_output=True, timeout=5, check=False)
    run_env = dict(os.environ)
    run_env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
    run_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    try:
        got = subprocess.run([str(exe)], capture_output=True, env=run_env, timeout=10, check=False)
    except subprocess.TimeoutExpired:
        res.detail = "timeout (>10s)"
        return res

    res.ran = True
    res.exit_code = got.returncode
    stderr_text = got.stderr.decode("utf-8", errors="replace")
    res.sanitizer_clean = not any(marker in stderr_text for marker in SANITIZER_MARKERS)
    res.stdout_match = got.stdout == ref.stdout
    res.passed = res.sanitizer_clean and res.stdout_match and got.returncode == 0 and ref.returncode == 0
    if not res.passed:
        first_err = " | ".join(stderr_text.strip().splitlines()[:4])
        res.detail = (
            f"rc={got.returncode} (ref={ref.returncode}) stdout_match={res.stdout_match} "
            f"san_clean={res.sanitizer_clean} err={first_err[:240]}"
        )
    return res


def main(argv: list[str] | None = None) -> int:
    eval_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Compile and run exported C11 TUs under ASan+UBSan+LSan.")
    p.add_argument("--gondeli-bin", type=Path, required=True, help="Path to `decompile` example or `gndli` binary.")
    p.add_argument("--processors-dir", type=Path, default=None)
    p.add_argument("--sleigh-cache", type=Path, default=None)
    p.add_argument("--corpus-dir", type=Path, default=eval_dir / "corpus_out")
    p.add_argument("--programs", default="all", help="`all` or comma-separated program stems.")
    p.add_argument("--opts", default="-O0,-O2")
    p.add_argument("--timeout", type=int, default=30)
    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument("--keep-dir", type=Path, default=None)
    p.add_argument("--strict", action="store_true", help="Exit non-zero if any binary fails.")
    args = p.parse_args(argv)

    processors_dir = resolve_processors_dir(args.processors_dir)
    if not args.gondeli_bin.is_file():
        raise SystemExit(f"[test_recomp_asan] error: --gondeli-bin not found: {args.gondeli_bin}")
    gcc_bin = shutil.which("gcc")
    nm_bin = shutil.which("nm")
    if not gcc_bin or not nm_bin:
        raise SystemExit("[test_recomp_asan] error: `gcc` and `nm` must be on PATH")

    opts = [o.strip() for o in args.opts.split(",") if o.strip()]
    items = discover_x86_64_binaries(args.corpus_dir, opts, args.programs)
    if not items:
        raise SystemExit("[test_recomp_asan] error: no matching x86_64 corpus binaries found")

    tmp_ctx = None if args.keep_dir else tempfile.TemporaryDirectory(prefix="gndli-asan-", dir="/tmp")
    work_dir = args.keep_dir if args.keep_dir else Path(tmp_ctx.name)  # type: ignore[union-attr]
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        results = [
            run_case(
                key, elf, args.gondeli_bin, gcc_bin, nm_bin, processors_dir, args.sleigh_cache, work_dir, args.timeout
            )
            for key, elf in items
        ]
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    total = len(results)
    exported = sum(r.exported for r in results)
    compiled = sum(r.compiled for r in results)
    passed = sum(r.passed for r in results)
    san_errors = sum(1 for r in results if r.ran and not r.sanitizer_clean)

    print(
        f"[test_recomp_asan] ({args.programs}, x86_64, {args.opts}): "
        f"exported={exported}/{total} compiled={compiled}/{total} "
        f"passed={passed}/{total} sanitizer_errors={san_errors}"
    )
    for r in results:
        if not r.passed:
            print(f"  FAIL {r.key}: {r.detail}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "programs": args.programs,
                    "opts": opts,
                    "total": total,
                    "exported": exported,
                    "compiled": compiled,
                    "passed": passed,
                    "sanitizer_errors": san_errors,
                    "results": [asdict(r) for r in results],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return 1 if (args.strict and passed != total) else 0


if __name__ == "__main__":
    raise SystemExit(main())

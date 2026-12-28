#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Rust Edition 2024 L0/L1/L2 recompilation harness for `gndli-decomp --format export-rs`.

Exports each selected corpus ELF via `--format export-rs`, verifies zero `/* goto */` comments,
compiles with `rustc --edition 2024` (L0 compile + L1 link), runs the resulting native binary
(L1 run), and compares stdout + exit code bit-for-bit against the reference binary (L2 equiv).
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

CORE10 = [
    "01_control_flow",
    "02_loops",
    "03_switches",
    "04_nested_structs",
    "05_linked_list",
    "09_variadics",
    "10_recursion",
    "12_state_machine",
    "13_cff_obfuscated",
    "14_crypto_crc_tea",
]

ARCH_MAP = {
    "x86_64": ("gcc", "x86:LE:64:default", "gcc"),
    "aarch64": ("aarch64-linux-gnu-gcc", "AARCH64:LE:64:v8A", None),
    "arm": ("arm-linux-gnueabihf-gcc", "ARM:LE:32:v8", None),
    "riscv64": ("riscv64-linux-gnu-gcc", "RISCV:LE:64:default", None),
}


@dataclass
class CaseResult:
    key: str
    exported: bool = False
    goto_comments: int = 0
    l0_compile: bool = False
    l1_link: bool = False
    l1_run: bool = False
    l2_equiv: bool = False
    detail: str = ""


def resolve_processors_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        if explicit.is_dir():
            return explicit.resolve()
        raise SystemExit(f"[eval_recomp_rs] error: --processors-dir not found: {explicit}")
    env_val = os.environ.get("GONDELI_SLEIGH_DIR", "").strip()
    if not env_val:
        raise SystemExit(
            "[eval_recomp_rs] error: set --processors-dir or $GONDELI_SLEIGH_DIR (fail-closed)"
        )
    cand = Path(env_val)
    if not cand.is_dir():
        raise SystemExit(f"[eval_recomp_rs] error: $GONDELI_SLEIGH_DIR not found: {cand}")
    return cand.resolve()


def discover_binaries(
    corpus_dir: Path, arch: str, opts: list[str], selection: str
) -> list[tuple[str, Path]]:
    comp, _, _ = ARCH_MAP[arch]
    want = None
    if selection == "core10":
        want = set(CORE10)
    elif selection != "all":
        want = {s.strip() for s in selection.split(",") if s.strip()}
    items: list[tuple[str, Path]] = []
    for opt in opts:
        opt_dir = corpus_dir / comp / opt.lstrip("-")
        if not opt_dir.is_dir():
            continue
        for elf in sorted(opt_dir.glob("*.elf")):
            if elf.name.endswith(".stripped.elf"):
                continue
            stem = elf.stem
            if want is not None and stem not in want:
                continue
            items.append((f"{arch}__{opt.lstrip('-')}__{stem}", elf))
    return items


def run_case(
    key: str,
    elf: Path,
    decompile_bin: Path,
    rustc_bin: str,
    processors_dir: Path,
    sleigh_cache: Path | None,
    work_dir: Path,
    arch: str,
    timeout: int,
) -> CaseResult:
    res = CaseResult(key=key)
    _, lang, compiler = ARCH_MAP[arch]
    case_dir = work_dir / key
    case_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(decompile_bin),
        "--binary",
        str(elf),
        "--func",
        "all",
        "--format",
        "export-rs",
        "--processors-dir",
        str(processors_dir),
        "--lang",
        lang,
        "--out",
        str(case_dir),
    ]
    if compiler:
        cmd.extend(["--compiler", compiler])
    if sleigh_cache:
        cmd.extend(["--cache", str(sleigh_cache)])
    exp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    rs_file = case_dir / "gndli_export.rs"
    if exp.returncode != 0 or not rs_file.is_file():
        res.detail = f"export failed rc={exp.returncode}: {(exp.stderr or exp.stdout).strip()[:240]}"
        return res
    res.exported = True
    src = rs_file.read_text(encoding="utf-8")
    res.goto_comments = src.count("/* goto")

    # L0: compile to executable (or rlib if no `fn main()`).
    has_main = "\nfn main() {" in src
    out_bin = case_dir / ("recomp_rs" if has_main else "librecomp_rs.rlib")
    rcmd = [rustc_bin, "--edition", "2024", "-C", "opt-level=0"]
    if not has_main:
        rcmd.extend(["--crate-type", "lib"])
    rcmd.extend([str(rs_file), "-o", str(out_bin)])
    cp = subprocess.run(rcmd, capture_output=True, text=True, timeout=max(30, timeout), check=False)
    if cp.returncode != 0:
        first_err = " | ".join(
            ln for ln in cp.stderr.splitlines() if ln.startswith("error")
        )[:300]
        res.detail = f"rustc failed: {first_err or cp.stderr.strip()[:240]}"
        return res
    res.l0_compile = True
    if not has_main:
        res.detail = "no fn main() wrapper emitted"
        return res
    res.l1_link = True

    if arch != "x86_64":
        return res

    # Reference execution on native x86_64.
    ref = subprocess.run([str(elf)], capture_output=True, timeout=5, check=False)
    try:
        got = subprocess.run([str(out_bin)], capture_output=True, timeout=5, check=False)
    except subprocess.TimeoutExpired:
        res.detail = "L1-run timeout (>5s)"
        return res
    res.l1_run = got.returncode >= 0
    if got.returncode == ref.returncode and got.stdout == ref.stdout:
        res.l2_equiv = True
    else:
        res.detail = (
            f"L2 mismatch rc={got.returncode} (want {ref.returncode}) "
            f"got={got.stdout[:80]!r} want={ref.stdout[:80]!r}"
        )
    return res


def main(argv: list[str] | None = None) -> int:
    eval_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Verify Rust Edition 2024 L0/L1/L2 recompilation.")
    p.add_argument("--corpus-dir", type=Path, default=eval_dir / "corpus_out")
    p.add_argument("--programs", default="core10", help="core10, all, or comma list")
    p.add_argument("--arch", default="x86_64", choices=sorted(ARCH_MAP))
    p.add_argument("--opts", default="-O0,-O2")
    p.add_argument("--gondeli-bin", type=Path, required=True)
    p.add_argument("--processors-dir", type=Path, default=None)
    p.add_argument("--sleigh-cache", type=Path, default=None)
    p.add_argument("--timeout", type=int, default=30)
    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument("--keep-dir", type=Path, default=None)
    p.add_argument("--strict", action="store_true", help="exit non-zero if any case fails L2")
    args = p.parse_args(argv)

    processors_dir = resolve_processors_dir(args.processors_dir)
    if not args.gondeli_bin.is_file():
        raise SystemExit(f"[eval_recomp_rs] error: --gondeli-bin not found: {args.gondeli_bin}")
    rustc_bin = shutil.which("rustc")
    if not rustc_bin:
        raise SystemExit("[eval_recomp_rs] error: `rustc` not found in PATH")

    opts = [o.strip() for o in args.opts.split(",") if o.strip()]
    items = discover_binaries(args.corpus_dir, args.arch, opts, args.programs)
    if not items:
        raise SystemExit("[eval_recomp_rs] error: no matching corpus binaries found")

    if args.keep_dir:
        args.keep_dir.mkdir(parents=True, exist_ok=True)
        work_dir = args.keep_dir
        tmp_ctx = None
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="gndli-rs-", dir="/tmp")
        work_dir = Path(tmp_ctx.name)

    try:
        results = [
            run_case(
                k,
                elf,
                args.gondeli_bin,
                rustc_bin,
                processors_dir,
                args.sleigh_cache,
                work_dir,
                args.arch,
                args.timeout,
            )
            for k, elf in items
        ]
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    n = len(results)
    exp_n = sum(r.exported for r in results)
    l0_n = sum(r.l0_compile for r in results)
    l1l_n = sum(r.l1_link for r in results)
    l1r_n = sum(r.l1_run for r in results)
    l2_n = sum(r.l2_equiv for r in results)
    gotos = sum(r.goto_comments for r in results)

    print(
        f"[eval_recomp_rs] ({args.programs}, {args.arch}, {args.opts}): "
        f"exported={exp_n}/{n} goto_comments={gotos} "
        f"L0={l0_n}/{n} L1-link={l1l_n}/{n} L1-run={l1r_n}/{n} L2={l2_n}/{n}"
    )
    for r in results:
        if not r.l2_equiv:
            print(f"  FAIL {r.key}: {r.detail}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "programs": args.programs,
                    "arch": args.arch,
                    "opts": opts,
                    "total": n,
                    "exported": exp_n,
                    "goto_comments": gotos,
                    "l0_compile": l0_n,
                    "l1_link": l1l_n,
                    "l1_run": l1r_n,
                    "l2_equiv": l2_n,
                    "results": [asdict(r) for r in results],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    if args.strict and (l2_n != n or gotos != 0):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

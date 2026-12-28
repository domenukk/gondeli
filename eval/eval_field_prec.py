#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fail-closed struct/field recovery precision & recall benchmark vs ground-truth C.

Compares the set of distinct struct member access identifiers (`->field` and `.field`)
emitted by Gondeli across each binary's user functions against the distinct member
access identifiers in the matching ground-truth C source file, after stripping comments,
string/char literals, and `#include` directives.

Reports micro TP/FP/FN, precision, recall, and F1 (plus per-ISA breakdown) against v1
anchors (`precision=0.609`, `recall=0.438`). Fails closed when required inputs are absent.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

sys.dont_write_bytecode = True

V1_PRECISION = 0.609
V1_RECALL = 0.438

ARCH_SPECS: dict[str, tuple[str, str, str | None]] = {
    "x86_64": ("gcc", "x86:LE:64:default", "gcc"),
    "aarch64": ("aarch64-linux-gnu-gcc", "AARCH64:LE:64:v8A", None),
    "arm": ("arm-linux-gnueabihf-gcc", "ARM:LE:32:v8", None),
    "riscv64": ("riscv64-linux-gnu-gcc", "RISCV:LE:64:default", None),
}

INCLUDE_RE = re.compile(r"^\s*#\s*include[^\n]*$", re.MULTILINE)
# Single-pass C comment / string / char literal skipper (prevents `"` inside `'"'` from
# swallowing subsequent source lines and hiding genuine struct field accesses).
C_SKIP_RE = re.compile(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.DOTALL)
# Match `expr->field` or `ident.field` / `].field` / `).field` (not floats or designated init).
FIELD_RE = re.compile(r"(?:->|(?<=[A-Za-z0-9_\]\)])\.)([A-Za-z_][A-Za-z0-9_]*)\b")
IGNORE_FIELDS = {"as_ptr", "as_mut_ptr", "wrapping_add", "wrapping_sub", "wrapping_mul", "cast"}


@dataclass
class FieldCase:
    key: str
    arch: str
    program: str
    gt_count: int
    pred_count: int
    tp: int
    fp: int
    fn: int


def resolve_processors_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        if explicit.is_dir():
            return explicit.resolve()
        raise SystemExit(f"[eval_field_prec] error: --processors-dir not found: {explicit}")
    env_val = os.environ.get("GONDELI_SLEIGH_DIR", "").strip()
    if not env_val:
        raise SystemExit(
            "[eval_field_prec] error: set --processors-dir or $GONDELI_SLEIGH_DIR (fail-closed)"
        )
    cand = Path(env_val)
    if not cand.is_dir():
        raise SystemExit(f"[eval_field_prec] error: $GONDELI_SLEIGH_DIR not found: {cand}")
    return cand.resolve()


def extract_fields(code: str) -> set[str]:
    text = INCLUDE_RE.sub("", code)
    text = C_SKIP_RE.sub(" ", text)
    out: set[str] = set()
    for m in FIELD_RE.finditer(text):
        name = m.group(1)
        if name in IGNORE_FIELDS or name.startswith("_"):
            continue
        out.add(name)
    return out


def discover_items(
    eval_dir: Path, arches: list[str], opt: str
) -> list[tuple[str, str, str, Path, Path]]:
    opt_clean = opt.lstrip("-")
    suites = [
        (eval_dir / "corpus_out", eval_dir / "corpus_gen" / "src"),
        (eval_dir / "corpus_varied_out", eval_dir / "corpus_varied" / "src"),
    ]
    items: list[tuple[str, str, str, Path, Path]] = []
    for bin_root, src_root in suites:
        if not bin_root.is_dir() or not src_root.is_dir():
            continue
        for src in sorted(src_root.glob("*.c")):
            gt = extract_fields(src.read_text(encoding="utf-8", errors="replace"))
            if not gt:
                continue
            for arch in arches:
                comp = ARCH_SPECS[arch][0]
                elf = bin_root / comp / opt_clean / f"{src.stem}.elf"
                if elf.is_file():
                    items.append((f"{arch}__{opt_clean}__{src.stem}", arch, src.stem, elf, src))
    return items


def main(argv: list[str] | None = None) -> int:
    eval_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Measure Gondeli struct field recovery precision & recall.")
    p.add_argument("--arches", default="x86_64,aarch64,arm,riscv64")
    p.add_argument("--opt", default="-O2")
    p.add_argument("--gondeli-bin", type=Path, required=True)
    p.add_argument("--processors-dir", type=Path, default=None)
    p.add_argument("--timeout", type=int, default=60)
    p.add_argument("--min-precision", type=float, default=None)
    p.add_argument("--min-recall", type=float, default=None)
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args(argv)

    processors_dir = resolve_processors_dir(args.processors_dir)
    if not args.gondeli_bin.is_file():
        raise SystemExit(f"[eval_field_prec] error: --gondeli-bin not found: {args.gondeli_bin}")
    arches = [a.strip() for a in args.arches.split(",") if a.strip()]
    for arch in arches:
        if arch not in ARCH_SPECS:
            raise SystemExit(f"[eval_field_prec] error: unsupported arch `{arch}`")

    items = discover_items(eval_dir, arches, args.opt)
    if not items:
        raise SystemExit("[eval_field_prec] error: no struct-bearing corpus binaries found")

    cases: list[FieldCase] = []
    with tempfile.TemporaryDirectory(prefix="gndli-fld-", dir="/tmp") as td:
        cache_dir = Path(td)
        for key, arch, prog, elf, src in items:
            _, lang, compiler = ARCH_SPECS[arch]
            cache_file = cache_dir / f"{arch}.gisa"
            if args.gondeli_bin.name == "gndli":
                cmd = [
                    str(args.gondeli_bin),
                    "decompile",
                    str(elf),
                    "--func",
                    "all",
                    "--format",
                    "c",
                    "--sleigh-dir",
                    str(processors_dir),
                    "--cache",
                    str(cache_file),
                ]
            else:
                cmd = [
                    str(args.gondeli_bin),
                    "--binary",
                    str(elf),
                    "--func",
                    "all",
                    "--format",
                    "c",
                    "--processors-dir",
                    str(processors_dir),
                    "--lang",
                    lang,
                    "--cache",
                    str(cache_file),
                ]
                if compiler:
                    cmd.extend(["--compiler", compiler])
            try:
                proc = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=args.timeout, check=False
                )
            except subprocess.TimeoutExpired:
                raise SystemExit(f"[eval_field_prec] error: timeout decompiling {key}") from None
            if proc.returncode != 0:
                raise SystemExit(
                    f"[eval_field_prec] error: decompile failed for {key} rc={proc.returncode}"
                )
            gt = extract_fields(src.read_text(encoding="utf-8", errors="replace"))
            pred = extract_fields(proc.stdout)
            tp = len(gt & pred)
            fp = len(pred - gt)
            fn = len(gt - pred)
            cases.append(FieldCase(key, arch, prog, len(gt), len(pred), tp, fp, fn))

    tot_tp = sum(c.tp for c in cases)
    tot_fp = sum(c.fp for c in cases)
    tot_fn = sum(c.fn for c in cases)
    prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) else 0.0
    rec = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    print(
        f"[eval_field_prec] bins={len(cases)} TP={tot_tp} FP={tot_fp} FN={tot_fn} "
        f"prec={prec:.3f} (v1={V1_PRECISION:.3f}) rec={rec:.3f} (v1={V1_RECALL:.3f}) F1={f1:.3f}"
    )
    per_arch = {}
    for arch in arches:
        sub = [c for c in cases if c.arch == arch]
        tp = sum(c.tp for c in sub)
        fp = sum(c.fp for c in sub)
        fn = sum(c.fn for c in sub)
        ap = tp / (tp + fp) if (tp + fp) else 0.0
        ar = tp / (tp + fn) if (tp + fn) else 0.0
        per_arch[arch] = {"bins": len(sub), "tp": tp, "fp": fp, "fn": fn, "precision": round(ap, 4), "recall": round(ar, 4)}
        print(f"  {arch:8} (n={len(sub):2}): TP={tp:3} FP={fp:3} FN={fn:3} prec={ap:.3f} rec={ar:.3f}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "bins": len(cases),
                    "v1_anchors": {"precision": V1_PRECISION, "recall": V1_RECALL},
                    "tp": tot_tp,
                    "fp": tot_fp,
                    "fn": tot_fn,
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                    "f1": round(f1, 4),
                    "per_arch": per_arch,
                    "cases": [asdict(c) for c in cases],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    if args.min_precision is not None and prec < args.min_precision:
        return 1
    if args.min_recall is not None and rec < args.min_recall:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

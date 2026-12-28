#!/usr/bin/env python3
"""Collect native execution and external-tool baseline metrics for the Gondeli corpus."""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

EXTERNAL_TOOLS = [
    "objdump",
    "readelf",
    "nm",
    "gdb",
    "gdb-multiarch",
    "qemu-x86_64",
    "qemu-aarch64",
    "qemu-arm",
    "qemu-riscv64",
    "wasmtime",
    "analyzeHeadless",
    "rizin",
    "r2",
]


def measure_cmd_ms(cmd: list[str], runs: int) -> tuple[float, int]:
    samples: list[float] = []
    last_code = 0
    for _ in range(runs):
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, check=False)
        samples.append((time.perf_counter() - t0) * 1000.0)
        last_code = proc.returncode
    return statistics.median(samples), last_code


def main(argv: list[str] | None = None) -> int:
    eval_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Record baseline metrics for compiled corpus.")
    parser.add_argument("--corpus-dir", type=Path, default=eval_dir / "corpus_out")
    parser.add_argument("--out-file", type=Path, default=eval_dir / "baseline_out" / "baseline.json")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--opt", default="-O2")
    args = parser.parse_args(argv)

    manifest_path = args.corpus_dir / "manifest.json"
    if not manifest_path.is_file():
        print(
            f"[bench_baseline] error: missing {manifest_path}; run `python3 eval/corpus_gen/build.py` first",
            file=sys.stderr,
        )
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    host_arch = manifest["host_arch"]
    tools = {name: (shutil.which(name) is not None) for name in EXTERNAL_TOOLS}

    selected = [
        a
        for a in manifest["artifacts"]
        if a["arch"] == host_arch and a["opt"] == args.opt and not a["stripped"]
    ]
    # Keep first available native compiler per program (typically gcc).
    by_prog: dict[str, dict[str, object]] = {}
    for art in selected:
        by_prog.setdefault(str(art["program"]), art)

    rows = []
    for prog in sorted(by_prog.keys()):
        art = by_prog[prog]
        bin_path = args.corpus_dir / str(art["path"])
        exec_ms, code = measure_cmd_ms([str(bin_path)], max(1, args.runs))
        disasm_ms = None
        if tools["objdump"]:
            disasm_ms, _ = measure_cmd_ms(["objdump", "-d", str(bin_path)], 1)
        rows.append(
            {
                "program": prog,
                "compiler": art["compiler"],
                "opt": art["opt"],
                "size_bytes": art["size_bytes"],
                "exit_code": code,
                "exec_median_ms": round(exec_ms, 3),
                "objdump_ms": round(disasm_ms, 3) if disasm_ms is not None else None,
            }
        )

    report = {
        "host_arch": host_arch,
        "opt": args.opt,
        "runs": args.runs,
        "corpus_summary": manifest["summary"],
        "tools_available": tools,
        "benchmarks": rows,
        "median_exec_ms_overall": round(statistics.median(r["exec_median_ms"] for r in rows), 3)
        if rows
        else None,
    }

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    args.out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    avail = [k for k, v in tools.items() if v]
    print(f"[bench_baseline] benchmarked {len(rows)} native {args.opt} binaries -> {args.out_file}")
    print(f"  overall median exec: {report['median_exec_ms_overall']} ms")
    print(f"  tools present: {', '.join(avail) if avail else 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

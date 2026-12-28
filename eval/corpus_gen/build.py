#!/usr/bin/env python3
"""Build and determinism-verify the Gondeli C evaluation corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.dont_write_bytecode = True

COMPILERS: list[dict[str, str | None]] = [
    {"name": "gcc", "cc": "gcc", "strip": "strip", "arch": "native", "qemu": None},
    {"name": "clang", "cc": "clang", "strip": "strip", "arch": "native", "qemu": None},
    {
        "name": "aarch64-linux-gnu-gcc",
        "cc": "aarch64-linux-gnu-gcc",
        "strip": "aarch64-linux-gnu-strip",
        "arch": "aarch64",
        "qemu": "qemu-aarch64",
    },
    {
        "name": "arm-linux-gnueabihf-gcc",
        "cc": "arm-linux-gnueabihf-gcc",
        "strip": "arm-linux-gnueabihf-strip",
        "arch": "arm",
        "qemu": "qemu-arm",
    },
    {
        "name": "riscv64-linux-gnu-gcc",
        "cc": "riscv64-linux-gnu-gcc",
        "strip": "riscv64-linux-gnu-strip",
        "arch": "riscv64",
        "qemu": "qemu-riscv64",
    },
]

DEFAULT_OPTS = ["O0", "O1", "O2", "O3", "Os"]
HEADER_RE = re.compile(r"/\*\s*Category:\s*([a-z0-9_]+)(?:\s*\|\s*(CWE-\d+))?", re.I)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_arch(machine: str) -> str:
    m = machine.lower()
    if m in {"x86_64", "amd64"}:
        return "x86_64"
    if m in {"aarch64", "arm64"}:
        return "aarch64"
    return m


def probe_compiler(spec: dict[str, str | None], host_arch: str) -> dict[str, str | None] | None:
    cc_path = shutil.which(spec["cc"] or "")
    if not cc_path:
        return None
    proc = subprocess.run([cc_path, "--version"], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return None
    first_line = (proc.stdout.splitlines() or ["unknown"])[0].strip()
    strip_cmd = spec["strip"] or "strip"
    strip_path = shutil.which(strip_cmd) or shutil.which("strip")
    arch = host_arch if spec["arch"] == "native" else str(spec["arch"])
    return {
        "name": str(spec["name"]),
        "cc": cc_path,
        "strip": strip_path,
        "arch": arch,
        "qemu": spec["qemu"],
        "version": first_line,
    }


def find_qemu(qemu_name: str | None, qemu_dir: Path | None) -> str | None:
    if not qemu_name:
        return None
    candidates = [qemu_name, f"{qemu_name}-static"]
    if qemu_dir and qemu_dir.is_dir():
        for cand in candidates:
            p = qemu_dir / cand
            if p.is_file() and os.access(p, os.X_OK):
                return str(p)
    for cand in candidates:
        found = shutil.which(cand)
        if found:
            return found
    return None


def parse_program_meta(src: Path) -> tuple[str, str | None]:
    first = src.read_text(encoding="utf-8").splitlines()[0] if src.is_file() else ""
    m = HEADER_RE.search(first)
    if not m:
        return "unknown", None
    return m.group(1), m.group(2)


def compile_one(
    src: Path,
    comp: dict[str, str | None],
    opt: str,
    out_root: Path,
) -> list[dict[str, object]]:
    out_dir = out_root / str(comp["name"]) / opt
    out_dir.mkdir(parents=True, exist_ok=True)
    unstripped = out_dir / f"{src.stem}.elf"
    stripped = out_dir / f"{src.stem}.stripped.elf"

    cmd = [
        str(comp["cc"]),
        "-std=c11",
        f"-{opt}",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        "-g",
        "-o",
        str(unstripped),
        str(src),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"compile failed ({comp['name']} -{opt} {src.name}):\n{res.stderr}")

    records: list[dict[str, object]] = [
        {
            "program": src.stem,
            "compiler": comp["name"],
            "arch": comp["arch"],
            "opt": f"-{opt}",
            "stripped": False,
            "path": str(unstripped.relative_to(out_root)),
            "abs_path": unstripped,
            "size_bytes": unstripped.stat().st_size,
            "sha256": sha256_file(unstripped),
            "qemu": comp["qemu"],
        }
    ]

    if comp["strip"]:
        shutil.copy2(unstripped, stripped)
        sres = subprocess.run(
            [str(comp["strip"]), "--strip-all", str(stripped)],
            capture_output=True,
            text=True,
            check=False,
        )
        if sres.returncode == 0:
            records.append(
                {
                    "program": src.stem,
                    "compiler": comp["name"],
                    "arch": comp["arch"],
                    "opt": f"-{opt}",
                    "stripped": True,
                    "path": str(stripped.relative_to(out_root)),
                    "abs_path": stripped,
                    "size_bytes": stripped.stat().st_size,
                    "sha256": sha256_file(stripped),
                    "qemu": comp["qemu"],
                }
            )
        else:
            stripped.unlink(missing_ok=True)
    return records


def run_artifact(
    rec: dict[str, object], host_arch: str, qemu_dir: Path | None
) -> tuple[bool, str | None, int | None, bytes | None]:
    bin_path = Path(str(rec["abs_path"]))
    arch = str(rec["arch"])
    env = {"LC_ALL": "C"}
    if "QEMU_LD_PREFIX" in os.environ:
        env["QEMU_LD_PREFIX"] = os.environ["QEMU_LD_PREFIX"]
    if arch == host_arch:
        try:
            proc = subprocess.run([str(bin_path)], capture_output=True, env=env, timeout=5, check=False)
        except subprocess.TimeoutExpired:
            return True, "native", -1, b"TIMEOUT"
        return True, "native", proc.returncode, proc.stdout

    qemu_bin = find_qemu(rec.get("qemu") if isinstance(rec.get("qemu"), str) else None, qemu_dir)
    if qemu_bin:
        runner = Path(qemu_bin).name
        try:
            proc = subprocess.run(
                [qemu_bin, str(bin_path)], capture_output=True, env=env, timeout=10, check=False
            )
        except subprocess.TimeoutExpired:
            return True, runner, -1, b"TIMEOUT"
        # Skip only when QEMU lacks the target dynamic loader/sysroot; report all runtime failures.
        if (
            proc.returncode != 0
            and "QEMU_LD_PREFIX" not in os.environ
            and b"Could not open '" in proc.stderr
        ):
            return False, f"{runner}:no-sysroot", None, None
        return True, runner, proc.returncode, proc.stdout
    return False, None, None, None


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Compile and verify Gondeli C evaluation corpus.")
    parser.add_argument("--src-dir", type=Path, default=here / "src")
    parser.add_argument("--out-dir", type=Path, default=here.parent / "corpus_out")
    parser.add_argument("--opts", nargs="+", default=DEFAULT_OPTS)
    parser.add_argument("--qemu-dir", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 2))
    args = parser.parse_args(argv)

    host_arch = normalize_arch(platform.machine())
    detected = [c for s in COMPILERS if (c := probe_compiler(s, host_arch)) is not None]
    if not detected:
        print("[corpus_gen] error: no supported C compilers found in PATH", file=sys.stderr)
        return 1

    sources = sorted(args.src_dir.glob("*.c"))
    if not sources:
        print(f"[corpus_gen] error: no .c files in {args.src_dir}", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[dict[str, object]] = []

    jobs = [(src, comp, opt) for src in sources for comp in detected for opt in args.opts]
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = {pool.submit(compile_one, s, c, o, args.out_dir): (s, c, o) for s, c, o in jobs}
        for fut in as_completed(futures):
            artifacts.extend(fut.result())

    artifacts.sort(key=lambda r: (str(r["program"]), str(r["compiler"]), str(r["opt"]), bool(r["stripped"])))

    expected: dict[str, tuple[int, bytes]] = {}
    failures: list[str] = []
    verified_count = 0

    for rec in artifacts:
        ran, runner, code, stdout = run_artifact(rec, host_arch, args.qemu_dir)
        rec.pop("abs_path", None)
        rec.pop("qemu", None)
        rec["verified"] = ran
        rec["runner"] = runner
        rec["exit_code"] = code
        if ran and code is not None and stdout is not None:
            verified_count += 1
            prog = str(rec["program"])
            if code != 0:
                failures.append(f"{rec['path']}: non-zero exit code {code}")
            elif prog not in expected:
                expected[prog] = (code, stdout)
            elif expected[prog] != (code, stdout):
                failures.append(
                    f"{rec['path']}: output diverged from baseline "
                    f"(got exit={code} sha256={sha256_bytes(stdout)[:12]}, "
                    f"expected exit={expected[prog][0]} sha256={sha256_bytes(expected[prog][1])[:12]})"
                )

    programs_meta = []
    for src in sources:
        cat, cwe = parse_program_meta(src)
        exp = expected.get(src.stem)
        programs_meta.append(
            {
                "name": src.stem,
                "category": cat,
                "cwe": cwe,
                "source_sha256": sha256_file(src),
                "expected_exit_code": exp[0] if exp else None,
                "expected_stdout_sha256": sha256_bytes(exp[1]) if exp else None,
                "expected_stdout": exp[1].decode("utf-8", errors="replace") if exp else None,
            }
        )

    manifest = {
        "schema_version": 1,
        "host_arch": host_arch,
        "compilers": {str(c["name"]): str(c["version"]) for c in detected},
        "summary": {
            "program_count": len(sources),
            "compiler_count": len(detected),
            "artifact_count": len(artifacts),
            "verified_count": verified_count,
            "failed_count": len(failures),
        },
        "programs": programs_meta,
        "artifacts": artifacts,
    }

    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"[corpus_gen] programs={len(sources)} compilers={len(detected)} "
        f"artifacts={len(artifacts)} verified={verified_count} failed={len(failures)} "
        f"manifest={manifest_path}"
    )
    for c in detected:
        print(f"  compiler: {c['name']} ({c['arch']}) -> {c['version']}")
    if failures:
        for msg in failures:
            print(f"  FAIL: {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Build and determinism-verify the Gondeli varied multi-language corpus."""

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

C_COMPILERS: list[dict[str, str | None]] = [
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

DEFAULT_C_OPTS = ["O0", "O2", "O3", "Os"]
DEFAULT_EXTRA_OPTS = ["O0", "O2"]
CAT_RE = re.compile(r"Category:\s*([a-z0-9_]+)", re.I)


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


def probe_tool_version(cmd: list[str]) -> str | None:
    exe = shutil.which(cmd[0])
    if not exe:
        return None
    proc = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return None
    return (proc.stdout.splitlines() or ["unknown"])[0].strip()


def probe_c_compiler(spec: dict[str, str | None], host_arch: str) -> dict[str, str | None] | None:
    cc_name = spec["cc"] or ""
    ver = probe_tool_version([cc_name, "--version"])
    if ver is None:
        return None
    strip_name = spec["strip"] or "strip"
    strip_bin = shutil.which(strip_name) or shutil.which("strip")
    arch = host_arch if spec["arch"] == "native" else str(spec["arch"])
    return {
        "name": str(spec["name"]),
        "cc": shutil.which(cc_name),
        "strip": strip_bin,
        "arch": arch,
        "qemu": spec["qemu"],
        "version": ver,
    }


def find_qemu(qemu_name: str | None, qemu_dir: Path | None) -> str | None:
    if not qemu_name:
        return None
    for cand in (qemu_name, f"{qemu_name}-static"):
        if qemu_dir and qemu_dir.is_dir():
            p = qemu_dir / cand
            if p.is_file() and os.access(p, os.X_OK):
                return str(p)
        found = shutil.which(cand)
        if found:
            return found
    return None


def parse_category(src: Path) -> str:
    head = "\n".join(src.read_text(encoding="utf-8").splitlines()[:4])
    m = CAT_RE.search(head)
    return m.group(1) if m else "unknown"


def make_record(
    src: Path,
    lang: str,
    compiler: str,
    arch: str,
    opt: str,
    stripped: bool,
    is_static: bool,
    out_path: Path,
    out_root: Path,
    qemu: str | None,
) -> dict[str, object]:
    return {
        "program": src.stem,
        "lang": lang,
        "compiler": compiler,
        "arch": arch,
        "opt": opt,
        "stripped": stripped,
        "static": is_static,
        "path": str(out_path.relative_to(out_root)),
        "size_bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "_qemu": qemu,
    }


def strip_copy(strip_bin: str | None, src_bin: Path, dst_bin: Path) -> bool:
    if not strip_bin:
        return False
    shutil.copy2(src_bin, dst_bin)
    res = subprocess.run([strip_bin, "--strip-all", str(dst_bin)], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        dst_bin.unlink(missing_ok=True)
        return False
    return True


def compile_c_one(src: Path, comp: dict[str, str | None], opt: str, out_root: Path) -> list[dict[str, object]]:
    cname = str(comp["name"])
    arch = str(comp["arch"])
    out_dir = out_root / cname / opt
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
        "-Werror",
        "-g",
        "-o",
        str(unstripped),
        str(src),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"C compile failed ({cname} -{opt} {src.name}):\n{res.stderr}")
    recs = [make_record(src, "c11", cname, arch, f"-{opt}", False, False, unstripped, out_root, comp["qemu"])]
    if strip_copy(comp["strip"], unstripped, stripped):
        recs.append(make_record(src, "c11", cname, arch, f"-{opt}", True, False, stripped, out_root, comp["qemu"]))
    return recs


def compile_c_static(src: Path, comp: dict[str, str | None], out_root: Path) -> list[dict[str, object]]:
    cname = str(comp["name"])
    arch = str(comp["arch"])
    out_dir = out_root / "static" / cname
    out_dir.mkdir(parents=True, exist_ok=True)
    out_bin = out_dir / f"{src.stem}.elf"
    cmd = [
        str(comp["cc"]),
        "-std=c11",
        "-O2",
        "-static",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-g",
        "-o",
        str(out_bin),
        str(src),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        out_bin.unlink(missing_ok=True)
        return []
    return [make_record(src, "c11", cname, arch, "-O2", False, True, out_bin, out_root, comp["qemu"])]


def compile_cpp_one(
    src: Path, cxx_bin: str, strip_bin: str | None, host_arch: str, opt: str, no_exc: bool, out_root: Path
) -> list[dict[str, object]]:
    cname = "g++-noexc" if no_exc else "g++"
    out_dir = out_root / cname / opt
    out_dir.mkdir(parents=True, exist_ok=True)
    unstripped = out_dir / f"{src.stem}.elf"
    stripped = out_dir / f"{src.stem}.stripped.elf"
    cmd = [cxx_bin, "-std=c++17", f"-{opt}", "-Wall", "-Wextra", "-Werror", "-g"]
    if no_exc:
        cmd.append("-fno-exceptions")
    cmd.extend(["-o", str(unstripped), str(src)])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"C++ compile failed ({cname} -{opt} {src.name}):\n{res.stderr}")
    recs = [make_record(src, "cpp17", cname, host_arch, f"-{opt}", False, False, unstripped, out_root, None)]
    if strip_copy(strip_bin, unstripped, stripped):
        recs.append(make_record(src, "cpp17", cname, host_arch, f"-{opt}", True, False, stripped, out_root, None))
    return recs


def compile_rust_one(
    src: Path, rustc_bin: str, strip_bin: str | None, host_arch: str, opt: str, out_root: Path
) -> list[dict[str, object]]:
    level = opt.lstrip("O")
    out_dir = out_root / "rustc" / opt
    out_dir.mkdir(parents=True, exist_ok=True)
    unstripped = out_dir / f"{src.stem}.elf"
    stripped = out_dir / f"{src.stem}.stripped.elf"
    cmd = [rustc_bin, "--edition", "2021", "-C", f"opt-level={level}", "-g", "-o", str(unstripped), str(src)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Rust compile failed (rustc -{opt} {src.name}):\n{res.stderr}")
    recs = [make_record(src, "rust", "rustc", host_arch, f"-{opt}", False, False, unstripped, out_root, None)]
    if strip_copy(strip_bin, unstripped, stripped):
        recs.append(make_record(src, "rust", "rustc", host_arch, f"-{opt}", True, False, stripped, out_root, None))
    return recs


def compile_go_one(src: Path, go_bin: str, host_arch: str, out_root: Path) -> list[dict[str, object]]:
    out_dir = out_root / "go" / "default"
    out_dir.mkdir(parents=True, exist_ok=True)
    unstripped = out_dir / f"{src.stem}.elf"
    stripped = out_dir / f"{src.stem}.stripped.elf"
    env = {**os.environ, "CGO_ENABLED": "0"}
    recs: list[dict[str, object]] = []
    for is_stripped, dst, extra in (
        (False, unstripped, []),
        (True, stripped, ["-ldflags=-s -w"]),
    ):
        cmd = [go_bin, "build", "-trimpath", *extra, "-o", str(dst), str(src)]
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Go compile failed ({src.name}, stripped={is_stripped}):\n{res.stderr}")
        recs.append(make_record(src, "go", "go", host_arch, "default", is_stripped, True, dst, out_root, None))
    return recs


def run_artifact(
    rec: dict[str, object], out_root: Path, host_arch: str, qemu_dir: Path | None
) -> tuple[bool, str | None, int | None, bytes | None]:
    bin_path = out_root / str(rec["path"])
    arch = str(rec["arch"])
    env = {"LC_ALL": "C"}
    if "QEMU_LD_PREFIX" in os.environ:
        env["QEMU_LD_PREFIX"] = os.environ["QEMU_LD_PREFIX"]
    if arch == host_arch:
        try:
            proc = subprocess.run([str(bin_path)], capture_output=True, env=env, timeout=10, check=False)
        except subprocess.TimeoutExpired:
            return True, "native", -1, b"TIMEOUT"
        return True, "native", proc.returncode, proc.stdout
    qemu_name = rec.get("_qemu") if isinstance(rec.get("_qemu"), str) else None
    qemu_bin = find_qemu(qemu_name, qemu_dir)
    if not qemu_bin:
        return False, None, None, None
    runner = Path(qemu_bin).name
    try:
        proc = subprocess.run([qemu_bin, str(bin_path)], capture_output=True, env=env, timeout=15, check=False)
    except subprocess.TimeoutExpired:
        return True, runner, -1, b"TIMEOUT"
    return True, runner, proc.returncode, proc.stdout


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Compile and verify Gondeli varied evaluation corpus.")
    parser.add_argument("--src-dir", type=Path, default=here / "src")
    parser.add_argument("--out-dir", type=Path, default=here.parent / "corpus_varied_out")
    parser.add_argument("--opts", nargs="+", default=DEFAULT_C_OPTS)
    parser.add_argument("--qemu-dir", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 2))
    parser.add_argument("--skip-static", action="store_true")
    args = parser.parse_args(argv)

    host_arch = normalize_arch(platform.machine())
    c_compilers = [c for s in C_COMPILERS if (c := probe_c_compiler(s, host_arch)) is not None]
    if not c_compilers:
        print("[corpus_varied] error: no supported C compilers found in PATH", file=sys.stderr)
        return 1

    cxx_bin = shutil.which("g++")
    cxx_ver = probe_tool_version(["g++", "--version"]) if cxx_bin else None
    rustc_bin = shutil.which("rustc")
    rustc_ver = probe_tool_version(["rustc", "--version"]) if rustc_bin else None
    go_bin = shutil.which("go")
    go_ver = probe_tool_version(["go", "version"]) if go_bin else None
    host_strip = shutil.which("strip")

    c_sources = sorted(args.src_dir.glob("*.c"))
    cpp_sources = sorted(args.src_dir.glob("*.cpp"))
    rs_sources = sorted(args.src_dir.glob("*.rs"))
    go_sources = sorted(args.src_dir.glob("*.go"))
    all_sources = sorted(c_sources + cpp_sources + rs_sources + go_sources, key=lambda p: p.name)
    if not all_sources:
        print(f"[corpus_varied] error: no source files in {args.src_dir}", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[dict[str, object]] = []
    static_skipped = 0

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = []
        for src in c_sources:
            for comp in c_compilers:
                for opt in args.opts:
                    futs.append(("c", pool.submit(compile_c_one, src, comp, opt, args.out_dir)))
                if not args.skip_static:
                    futs.append(("c_static", pool.submit(compile_c_static, src, comp, args.out_dir)))
        if cxx_bin and cxx_ver:
            for src in cpp_sources:
                for opt in DEFAULT_EXTRA_OPTS:
                    for no_exc in (False, True):
                        futs.append((
                            "cpp",
                            pool.submit(compile_cpp_one, src, cxx_bin, host_strip, host_arch, opt, no_exc, args.out_dir),
                        ))
        if rustc_bin and rustc_ver:
            for src in rs_sources:
                for opt in DEFAULT_EXTRA_OPTS:
                    futs.append((
                        "rs",
                        pool.submit(compile_rust_one, src, rustc_bin, host_strip, host_arch, opt, args.out_dir),
                    ))
        if go_bin and go_ver:
            for src in go_sources:
                futs.append(("go", pool.submit(compile_go_one, src, go_bin, host_arch, args.out_dir)))

        for kind, fut in futs:
            res = fut.result()
            if kind == "c_static" and not res:
                static_skipped += 1
            artifacts.extend(res)

    artifacts.sort(
        key=lambda r: (
            str(r["program"]),
            str(r["compiler"]),
            bool(r["static"]),
            str(r["opt"]),
            bool(r["stripped"]),
        )
    )

    # Execute every binary (non-static + Go/static) in parallel and verify identical stdout.
    run_results: dict[str, tuple[bool, str | None, int | None, bytes | None]] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        rfuts = {pool.submit(run_artifact, rec, args.out_dir, host_arch, args.qemu_dir): str(rec["path"]) for rec in artifacts}
        for fut in as_completed(rfuts):
            run_results[rfuts[fut]] = fut.result()

    expected: dict[str, tuple[int, bytes]] = {}
    failures: list[str] = []
    verified_total = 0
    verified_non_static = 0
    non_static_total = 0
    static_c_total = 0
    static_c_verified = 0

    for rec in artifacts:
        is_c_static = rec["lang"] == "c11" and bool(rec["static"])
        if is_c_static:
            static_c_total += 1
        else:
            non_static_total += 1
        ran, runner, code, stdout = run_results[str(rec["path"])]
        rec.pop("_qemu", None)
        rec["verified"] = ran
        rec["runner"] = runner
        rec["exit_code"] = code
        if ran and code is not None and stdout is not None:
            verified_total += 1
            if is_c_static:
                static_c_verified += 1
            else:
                verified_non_static += 1
            prog = str(rec["program"])
            if code != 0:
                failures.append(f"{rec['path']}: non-zero exit code {code}")
            elif prog not in expected:
                expected[prog] = (code, stdout)
            elif expected[prog] != (code, stdout):
                failures.append(
                    f"{rec['path']}: stdout diverged "
                    f"(got sha256={sha256_bytes(stdout)[:12]}, expected {sha256_bytes(expected[prog][1])[:12]})"
                )
        elif not is_c_static:
            failures.append(f"{rec['path']}: missing runner for arch={rec['arch']}")

    lang_by_ext = {".c": "c11", ".cpp": "cpp17", ".rs": "rust", ".go": "go"}
    programs_meta = []
    for src in all_sources:
        exp = expected.get(src.stem)
        programs_meta.append(
            {
                "name": src.stem,
                "lang": lang_by_ext[src.suffix],
                "category": parse_category(src),
                "source_sha256": sha256_file(src),
                "expected_exit_code": exp[0] if exp else None,
                "expected_stdout_sha256": sha256_bytes(exp[1]) if exp else None,
                "expected_stdout": exp[1].decode("utf-8", errors="replace") if exp else None,
            }
        )

    compilers_meta: dict[str, str] = {str(c["name"]): str(c["version"]) for c in c_compilers}
    if cxx_ver:
        compilers_meta["g++"] = cxx_ver
    if rustc_ver:
        compilers_meta["rustc"] = rustc_ver
    if go_ver:
        compilers_meta["go"] = go_ver

    manifest = {
        "schema_version": 1,
        "host_arch": host_arch,
        "compilers": compilers_meta,
        "summary": {
            "program_count": len(all_sources),
            "c_compiler_count": len(c_compilers),
            "artifact_count": len(artifacts),
            "non_static_count": non_static_total,
            "verified_non_static": verified_non_static,
            "static_c_count": static_c_total,
            "static_c_verified": static_c_verified,
            "static_c_skipped": static_skipped,
            "verified_count": verified_total,
            "failed_count": len(failures),
        },
        "programs": programs_meta,
        "artifacts": artifacts,
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"[corpus_varied] programs={len(all_sources)} artifacts={len(artifacts)} "
        f"verified={verified_total}/{len(artifacts)} "
        f"(non_static={verified_non_static}/{non_static_total}, static_c={static_c_verified}/{static_c_total}) "
        f"failed={len(failures)} manifest={manifest_path.name}"
    )
    for name, ver in compilers_meta.items():
        print(f"  compiler: {name} -> {ver}")
    if failures:
        for msg in failures[:40]:
            print(f"  FAIL: {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fail-closed cross-arch L0/L1/L2 recompilation harness for Gondeli.

For each selected corpus ELF across `x86_64`, `aarch64`, `arm`, and `riscv64`:
  1. Executes the reference ELF (natively for `x86_64`, via `qemu-<arch>` otherwise)
     to capture the authoritative exit code and stdout bytes.
  2. Exports ISO C11 (`--format export-c`) and compiles + links + executes:
       - Same-ISA: `<arch>-gcc` executed natively or via `qemu-<arch>`.
       - Cross-to-`x86_64`: host `gcc` executed natively on `x86_64`.
  3. Exports Rust Edition 2024 (`--format export-rs`), verifies zero `/* goto */`
     comments, and compiles + links + executes natively on `x86_64` via `rustc`.
     (When a matching cross `rustc` target + linker is installed and passes a smoke
     probe, same-ISA Rust execution is also verified; otherwise it is reported as N/A.)

Fails closed when required tools, `--gondeli-bin`, `--processors-dir` /
`$GONDELI_SLEIGH_DIR`, or matching corpus ELFs are missing.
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
from typing import Any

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

# arch -> (corpus_compiler_dir, cross_cc, qemu_bin_or_None, sleigh_lang, cspec_compiler_or_None, rust_gnu_target)
ARCH_SPECS: dict[str, tuple[str, str, str | None, str, str | None, str]] = {
    "x86_64": ("gcc", "gcc", None, "x86:LE:64:default", "gcc", "x86_64-unknown-linux-gnu"),
    "aarch64": (
        "aarch64-linux-gnu-gcc",
        "aarch64-linux-gnu-gcc",
        "qemu-aarch64",
        "AARCH64:LE:64:v8A",
        None,
        "aarch64-unknown-linux-gnu",
    ),
    "arm": (
        "arm-linux-gnueabihf-gcc",
        "arm-linux-gnueabihf-gcc",
        "qemu-arm",
        "ARM:LE:32:v8",
        None,
        "armv7-unknown-linux-gnueabihf",
    ),
    "riscv64": (
        "riscv64-linux-gnu-gcc",
        "riscv64-linux-gnu-gcc",
        "qemu-riscv64",
        "RISCV:LE:64:default",
        None,
        "riscv64gc-unknown-linux-gnu",
    ),
}


@dataclass
class BuildRunOutcome:
    l0_compile: bool = False
    l1_link: bool = False
    l1_run: bool = False
    l2_equiv: bool = False
    detail: str = ""


@dataclass
class CaseResult:
    key: str
    arch: str
    opt: str
    program: str
    ref_ok: bool = False
    ref_rc: int | None = None
    c_exported: bool = False
    c_export_detail: str = ""
    c_same: BuildRunOutcome | None = None
    c_x64: BuildRunOutcome | None = None
    rs_exported: bool = False
    rs_goto_comments: int = 0
    rs_export_detail: str = ""
    rs_x64: BuildRunOutcome | None = None
    rs_same: BuildRunOutcome | None = None


def resolve_processors_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        if explicit.is_dir():
            return explicit.resolve()
        raise SystemExit(f"[test_cross_arch_recomp] error: --processors-dir not found: {explicit}")
    env_val = os.environ.get("GONDELI_SLEIGH_DIR", "").strip()
    if not env_val:
        raise SystemExit(
            "[test_cross_arch_recomp] error: set --processors-dir or $GONDELI_SLEIGH_DIR (fail-closed)"
        )
    cand = Path(env_val)
    if not cand.is_dir():
        raise SystemExit(f"[test_cross_arch_recomp] error: $GONDELI_SLEIGH_DIR not found: {cand}")
    return cand.resolve()


def discover_binaries(
    corpus_dir: Path, arches: list[str], opts: list[str], selection: str
) -> list[tuple[str, str, str, str, Path]]:
    want = None
    if selection == "core10":
        want = set(CORE10)
    elif selection != "all":
        want = {s.strip() for s in selection.split(",") if s.strip()}
    items: list[tuple[str, str, str, str, Path]] = []
    for arch in arches:
        comp_dir = ARCH_SPECS[arch][0]
        for opt in opts:
            opt_clean = opt.lstrip("-")
            opt_dir = corpus_dir / comp_dir / opt_clean
            if not opt_dir.is_dir():
                continue
            for elf in sorted(opt_dir.glob("*.elf")):
                if elf.name.endswith(".stripped.elf"):
                    continue
                if want is not None and elf.stem not in want:
                    continue
                items.append((f"{arch}__{opt_clean}__{elf.stem}", arch, opt_clean, elf.stem, elf))
    return items


def run_binary(
    exe: Path, qemu_bin: str | None, timeout: int
) -> tuple[bool, int | None, bytes, str]:
    cmd = [qemu_bin, str(exe)] if qemu_bin else [str(exe)]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return False, None, b"", f"timeout (>{timeout}s)"
    except OSError as exc:
        return False, None, b"", f"exec error: {exc}"
    return True, proc.returncode, proc.stdout, ""


def defined_elf_symbols(readelf_bin: str, obj_files: list[Path]) -> set[str]:
    syms: set[str] = set()
    for obj in obj_files:
        proc = subprocess.run(
            [readelf_bin, "-sW", str(obj)], capture_output=True, text=True, check=False
        )
        if proc.returncode != 0:
            continue
        for line in proc.stdout.splitlines():
            parts = line.split()
            if len(parts) < 8 or not parts[0].endswith(":"):
                continue
            if parts[6] in {"UND", "ABS", "COM"} or parts[4] == "LOCAL":
                continue
            syms.add(parts[7].split("@", 1)[0])
    return syms


def build_export_cmd(
    gondeli_bin: Path,
    elf: Path,
    arch: str,
    fmt: str,
    processors_dir: Path,
    cache_file: Path | None,
    out_dir: Path,
) -> list[str]:
    _, _, _, sleigh_lang, cspec_comp, _ = ARCH_SPECS[arch]
    if gondeli_bin.name == "gndli":
        cmd = [
            str(gondeli_bin),
            "decompile",
            str(elf),
            "--func",
            "all",
            "--format",
            fmt,
            "--sleigh-dir",
            str(processors_dir),
            "--out",
            str(out_dir),
        ]
    else:
        cmd = [
            str(gondeli_bin),
            "--binary",
            str(elf),
            "--func",
            "all",
            "--format",
            fmt,
            "--processors-dir",
            str(processors_dir),
            "--lang",
            sleigh_lang,
            "--out",
            str(out_dir),
        ]
        if cspec_comp:
            cmd.extend(["--compiler", cspec_comp])
    if cache_file is not None:
        cmd.extend(["--cache", str(cache_file)])
    return cmd


def compile_and_run_c(
    tu_dir: Path,
    c_files: list[Path],
    build_dir: Path,
    cc_bin: str,
    readelf_bin: str,
    qemu_bin: str | None,
    ref_rc: int,
    ref_stdout: bytes,
    run_timeout: int,
) -> BuildRunOutcome:
    out = BuildRunOutcome()
    build_dir.mkdir(parents=True, exist_ok=True)
    objs: list[Path] = []
    for cf in c_files:
        obj = build_dir / f"{cf.stem}.o"
        cp = subprocess.run(
            [cc_bin, "-std=c11", f"-I{tu_dir}", "-c", str(cf), "-o", str(obj)],
            capture_output=True,
            text=True,
            check=False,
        )
        if cp.returncode != 0:
            err = " | ".join(cp.stderr.strip().splitlines()[:3])
            out.detail = f"L0({cf.name}): {err[:220]}"
            return out
        objs.append(obj)
    out.l0_compile = True

    syms = defined_elf_symbols(readelf_bin, objs)
    links = [str(o) for o in objs]
    if "main" not in syms and "gndli_main" in syms:
        drv = build_dir / "_gndli_driver.c"
        drv.write_text(
            "extern int gndli_main(int, char **);\n"
            "int main(int c, char **v) { return gndli_main(c, v); }\n",
            encoding="utf-8",
        )
        links.append(str(drv))
    elif "main" not in syms:
        out.detail = "L1: missing `main` or `gndli_main` symbol"
        return out

    exe = build_dir / "recomp_c"
    lp = subprocess.run(
        [cc_bin, "-std=c11", *links, "-lm", "-o", str(exe)],
        capture_output=True,
        text=True,
        check=False,
    )
    if lp.returncode != 0:
        err = " | ".join(lp.stderr.strip().splitlines()[:3])
        out.detail = f"L1-link: {err[:220]}"
        return out
    out.l1_link = True

    ok, rc, stdout, err = run_binary(exe, qemu_bin, run_timeout)
    if not ok or rc is None:
        out.detail = f"L1-run: {err}"
        return out
    out.l1_run = rc >= 0 and rc < 128
    if rc == ref_rc and stdout == ref_stdout:
        out.l2_equiv = True
    else:
        out.detail = (
            f"L2: rc={rc} (want {ref_rc}) got={stdout[:64]!r} want={ref_stdout[:64]!r}"
        )
    return out


def compile_and_run_rs(
    rs_file: Path,
    src: str,
    build_dir: Path,
    rustc_bin: str,
    target_triple: str | None,
    linker_bin: str | None,
    qemu_bin: str | None,
    ref_rc: int,
    ref_stdout: bytes,
    run_timeout: int,
    compile_timeout: int,
) -> BuildRunOutcome:
    out = BuildRunOutcome()
    build_dir.mkdir(parents=True, exist_ok=True)
    has_main = "\nfn main() {" in src
    artifact = build_dir / ("recomp_rs" if has_main else "librecomp_rs.rlib")
    cmd = [rustc_bin, "--edition", "2024", "-C", "opt-level=0"]
    if target_triple:
        cmd.extend(["--target", target_triple])
    if linker_bin:
        cmd.extend(["-C", f"linker={linker_bin}"])
    if not has_main:
        cmd.extend(["--crate-type", "lib"])
    cmd.extend([str(rs_file), "-o", str(artifact)])
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=compile_timeout, check=False)
    except subprocess.TimeoutExpired:
        out.detail = f"L0: rustc timeout (>{compile_timeout}s)"
        return out
    if cp.returncode != 0:
        first = " | ".join(ln for ln in cp.stderr.splitlines() if ln.startswith("error"))
        out.detail = f"L0: {(first or cp.stderr.strip())[:220]}"
        return out
    out.l0_compile = True
    if not has_main:
        out.detail = "L1: no fn main() wrapper emitted"
        return out
    out.l1_link = True

    ok, rc, stdout, err = run_binary(artifact, qemu_bin, run_timeout)
    if not ok or rc is None:
        out.detail = f"L1-run: {err}"
        return out
    out.l1_run = rc >= 0 and rc < 128
    if rc == ref_rc and stdout == ref_stdout:
        out.l2_equiv = True
    else:
        out.detail = (
            f"L2: rc={rc} (want {ref_rc}) got={stdout[:64]!r} want={ref_stdout[:64]!r}"
        )
    return out


def probe_rust_cross_target(
    rustc_bin: str, target_triple: str, linker_bin: str, qemu_bin: str | None, work_dir: Path
) -> bool:
    probe_dir = work_dir / f"_probe_{target_triple}"
    probe_dir.mkdir(parents=True, exist_ok=True)
    src = probe_dir / "probe.rs"
    exe = probe_dir / "probe"
    src.write_text('fn main() { println!("ok"); }\n', encoding="utf-8")
    cp = subprocess.run(
        [rustc_bin, "--edition", "2024", "--target", target_triple, "-C", f"linker={linker_bin}", str(src), "-o", str(exe)],
        capture_output=True,
        text=True,
        check=False,
    )
    if cp.returncode != 0:
        return False
    ok, rc, out, _ = run_binary(exe, qemu_bin, 5)
    return ok and rc == 0 and out == b"ok\n"


def summarize_bucket(outcomes: list[BuildRunOutcome | None], total: int) -> dict[str, int]:
    present = [o for o in outcomes if o is not None]
    return {
        "total": total,
        "l0": sum(o.l0_compile for o in present),
        "l1_link": sum(o.l1_link for o in present),
        "l1_run": sum(o.l1_run for o in present),
        "l2": sum(o.l2_equiv for o in present),
    }


def main(argv: list[str] | None = None) -> int:
    eval_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Fail-closed 4-ISA cross-arch recompilation harness.")
    p.add_argument("--corpus-dir", type=Path, default=eval_dir / "corpus_out")
    p.add_argument("--arches", default="x86_64,aarch64,arm,riscv64")
    p.add_argument("--programs", default="all", help="core10, all, or comma-separated list")
    p.add_argument("--opts", default="-O0,-O2")
    p.add_argument("--languages", default="c,rs", help="Comma-separated subset of `c,rs`")
    p.add_argument("--gondeli-bin", type=Path, required=True)
    p.add_argument("--processors-dir", type=Path, default=None)
    p.add_argument("--no-cache", action="store_true", help="Disable per-run temporary ISA cache")
    p.add_argument("--export-timeout", type=int, default=45)
    p.add_argument("--run-timeout", type=int, default=5)
    p.add_argument("--keep-dir", type=Path, default=None)
    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument("--strict", action="store_true", help="Exit non-zero unless all C & Rust L2 pass")
    p.add_argument(
        "--strict-same-c",
        action="store_true",
        help="Exit non-zero unless all same-ISA C11 L2 pass",
    )
    args = p.parse_args(argv)

    processors_dir = resolve_processors_dir(args.processors_dir)
    if not args.gondeli_bin.is_file():
        raise SystemExit(f"[test_cross_arch_recomp] error: --gondeli-bin not found: {args.gondeli_bin}")

    arches = [a.strip() for a in args.arches.split(",") if a.strip()]
    for arch in arches:
        if arch not in ARCH_SPECS:
            raise SystemExit(f"[test_cross_arch_recomp] error: unsupported arch `{arch}`")

    langs = {s.strip() for s in args.languages.split(",") if s.strip()}
    if not langs or not langs.issubset({"c", "rs"}):
        raise SystemExit("[test_cross_arch_recomp] error: --languages must be a subset of `c,rs`")

    host_cc = shutil.which("gcc")
    readelf_bin = shutil.which("readelf")
    rustc_bin = shutil.which("rustc") if "rs" in langs else None
    if "c" in langs and (not host_cc or not readelf_bin):
        raise SystemExit("[test_cross_arch_recomp] error: `gcc` and `readelf` required for C11")
    if "rs" in langs and not rustc_bin:
        raise SystemExit("[test_cross_arch_recomp] error: `rustc` required for Rust")

    resolved_tools: dict[str, tuple[str, str | None]] = {}
    for arch in arches:
        _, cc_name, qemu_name, _, _, _ = ARCH_SPECS[arch]
        cc_path = shutil.which(cc_name)
        if not cc_path:
            raise SystemExit(f"[test_cross_arch_recomp] error: missing compiler `{cc_name}` for {arch}")
        qemu_path = None
        if qemu_name:
            qemu_path = shutil.which(qemu_name)
            if not qemu_path:
                raise SystemExit(
                    f"[test_cross_arch_recomp] error: missing emulator `{qemu_name}` for {arch}"
                )
        resolved_tools[arch] = (cc_path, qemu_path)

    opts = [o.strip() for o in args.opts.split(",") if o.strip()]
    items = discover_binaries(args.corpus_dir, arches, opts, args.programs)
    if not items:
        raise SystemExit("[test_cross_arch_recomp] error: no matching corpus binaries found")

    tmp_ctx = None if args.keep_dir else tempfile.TemporaryDirectory(prefix="gndli-xarch-", dir="/tmp")
    work_dir = args.keep_dir if args.keep_dir else Path(tmp_ctx.name)  # type: ignore[union-attr]
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = None if args.no_cache else (work_dir / "_isa_cache")
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    rs_cross_ok: dict[str, bool] = {}
    if rustc_bin:
        for arch in arches:
            if arch == "x86_64":
                rs_cross_ok[arch] = True
            else:
                cc_path, qemu_path = resolved_tools[arch]
                rs_cross_ok[arch] = probe_rust_cross_target(
                    rustc_bin, ARCH_SPECS[arch][5], cc_path, qemu_path, work_dir
                )

    results: list[CaseResult] = []
    try:
        for key, arch, opt, prog, elf in items:
            res = CaseResult(key=key, arch=arch, opt=opt, program=prog)
            cc_path, qemu_path = resolved_tools[arch]
            cache_file = (cache_dir / f"{arch}.gisa") if cache_dir is not None else None
            case_dir = work_dir / key
            case_dir.mkdir(parents=True, exist_ok=True)

            ok, ref_rc, ref_stdout, ref_err = run_binary(elf, qemu_path, args.run_timeout)
            if not ok or ref_rc is None:
                res.c_export_detail = f"ref exec failed: {ref_err}"
                results.append(res)
                continue
            res.ref_ok = True
            res.ref_rc = ref_rc

            if "c" in langs:
                c_dir = case_dir / "c_tu"
                c_dir.mkdir(parents=True, exist_ok=True)
                try:
                    exp = subprocess.run(
                        build_export_cmd(
                            args.gondeli_bin, elf, arch, "export-c", processors_dir, cache_file, c_dir
                        ),
                        capture_output=True,
                        text=True,
                        timeout=args.export_timeout,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    res.c_export_detail = f"export timeout (>{args.export_timeout}s)"
                    exp = None
                c_files = sorted(c_dir.glob("*.c")) if exp is not None else []
                if exp is None:
                    pass
                elif exp.returncode != 0 or not c_files:
                    res.c_export_detail = (
                        f"rc={exp.returncode}: {(exp.stderr or exp.stdout).strip()[:200]}"
                    )
                else:
                    res.c_exported = True
                    res.c_same = compile_and_run_c(
                        c_dir,
                        c_files,
                        case_dir / "c_same",
                        cc_path,
                        readelf_bin,  # type: ignore[arg-type]
                        qemu_path,
                        ref_rc,
                        ref_stdout,
                        args.run_timeout,
                    )
                    if arch == "x86_64":
                        res.c_x64 = res.c_same
                    else:
                        res.c_x64 = compile_and_run_c(
                            c_dir,
                            c_files,
                            case_dir / "c_x64",
                            host_cc,  # type: ignore[arg-type]
                            readelf_bin,  # type: ignore[arg-type]
                            None,
                            ref_rc,
                            ref_stdout,
                            args.run_timeout,
                        )

            if "rs" in langs and rustc_bin:
                rs_dir = case_dir / "rs_tu"
                rs_dir.mkdir(parents=True, exist_ok=True)
                try:
                    exp = subprocess.run(
                        build_export_cmd(
                            args.gondeli_bin, elf, arch, "export-rs", processors_dir, cache_file, rs_dir
                        ),
                        capture_output=True,
                        text=True,
                        timeout=args.export_timeout,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    res.rs_export_detail = f"export timeout (>{args.export_timeout}s)"
                    exp = None
                rs_file = rs_dir / "gndli_export.rs"
                if exp is None:
                    pass
                elif exp.returncode != 0 or not rs_file.is_file():
                    res.rs_export_detail = (
                        f"rc={exp.returncode}: {(exp.stderr or exp.stdout).strip()[:200]}"
                    )
                else:
                    res.rs_exported = True
                    src = rs_file.read_text(encoding="utf-8")
                    res.rs_goto_comments = src.count("/* goto")
                    res.rs_x64 = compile_and_run_rs(
                        rs_file,
                        src,
                        case_dir / "rs_x64",
                        rustc_bin,
                        None,
                        None,
                        None,
                        ref_rc,
                        ref_stdout,
                        args.run_timeout,
                        max(30, args.export_timeout),
                    )
                    if arch == "x86_64":
                        res.rs_same = res.rs_x64
                    elif rs_cross_ok.get(arch, False):
                        res.rs_same = compile_and_run_rs(
                            rs_file,
                            src,
                            case_dir / "rs_same",
                            rustc_bin,
                            ARCH_SPECS[arch][5],
                            cc_path,
                            qemu_path,
                            ref_rc,
                            ref_stdout,
                            args.run_timeout,
                            max(30, args.export_timeout),
                        )
            results.append(res)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    summary: dict[str, Any] = {}
    print(f"[test_cross_arch_recomp] programs={args.programs} opts={args.opts} langs={','.join(sorted(langs))}")
    for arch in arches:
        sub = [r for r in results if r.arch == arch]
        n = len(sub)
        entry: dict[str, Any] = {"total": n, "ref_ok": sum(r.ref_ok for r in sub)}
        parts = [f"ref={entry['ref_ok']}/{n}"]
        if "c" in langs:
            cs = summarize_bucket([r.c_same for r in sub], n)
            cx = summarize_bucket([r.c_x64 for r in sub], n)
            entry["c_same"] = cs
            entry["c_x64"] = cx
            parts.append(f"C-same L0={cs['l0']} L1={cs['l1_link']} run={cs['l1_run']} L2={cs['l2']}/{n}")
            parts.append(f"C-x64 L0={cx['l0']} L1={cx['l1_link']} run={cx['l1_run']} L2={cx['l2']}/{n}")
        if "rs" in langs:
            rx = summarize_bucket([r.rs_x64 for r in sub], n)
            gotos = sum(r.rs_goto_comments for r in sub)
            entry["rs_x64"] = rx
            entry["rs_goto_comments"] = gotos
            parts.append(f"RS-x64 L0={rx['l0']} L1={rx['l1_link']} run={rx['l1_run']} L2={rx['l2']}/{n} (gotos={gotos})")
            if rs_cross_ok.get(arch, False):
                rs_s = summarize_bucket([r.rs_same for r in sub], n)
                entry["rs_same"] = rs_s
                if arch != "x86_64":
                    parts.append(f"RS-same L2={rs_s['l2']}/{n}")
            else:
                entry["rs_same"] = None
                parts.append(f"RS-same=N/A({ARCH_SPECS[arch][5]})")
        summary[arch] = entry
        print(f"  {arch:8}: " + " | ".join(parts))

    failures: list[str] = []
    for r in results:
        if not r.ref_ok:
            failures.append(f"  FAIL {r.key} [ref]: {r.c_export_detail}")
            continue
        if "c" in langs:
            if not r.c_exported:
                failures.append(f"  FAIL {r.key} [c-export]: {r.c_export_detail}")
            else:
                if r.c_same and not r.c_same.l2_equiv:
                    failures.append(f"  FAIL {r.key} [c-same]: {r.c_same.detail}")
                if r.arch != "x86_64" and r.c_x64 and not r.c_x64.l2_equiv:
                    failures.append(f"  FAIL {r.key} [c-x64]: {r.c_x64.detail}")
        if "rs" in langs:
            if not r.rs_exported:
                failures.append(f"  FAIL {r.key} [rs-export]: {r.rs_export_detail}")
            elif r.rs_x64 and not r.rs_x64.l2_equiv:
                failures.append(f"  FAIL {r.key} [rs-x64]: {r.rs_x64.detail}")
            if r.rs_goto_comments > 0:
                failures.append(f"  FAIL {r.key} [rs-goto]: {r.rs_goto_comments} goto comments")
    for ln in failures:
        print(ln)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "corpus_dir": str(args.corpus_dir),
                    "arches": arches,
                    "programs": args.programs,
                    "opts": opts,
                    "languages": sorted(langs),
                    "rust_cross_available": rs_cross_ok,
                    "summary": summary,
                    "results": [asdict(r) for r in results],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    if args.strict and failures:
        return 1
    if args.strict_same_c and "c" in langs:
        for r in results:
            if not r.ref_ok or not r.c_exported or not (r.c_same and r.c_same.l2_equiv):
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

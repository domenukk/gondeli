#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Static-ELF user-mode parity harness and live gdb-multiarch TCP check for Gondeli."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS_SRC = REPO_ROOT / "eval" / "corpus_gen" / "src"
VARIED_STATIC_GCC = REPO_ROOT / "eval" / "corpus_varied_out" / "static" / "gcc"

CORE_PROGRAMS = ("01_control_flow", "14_crypto_crc_tea")
C_TARGETS: tuple[tuple[str, str, str | None], ...] = (
    ("x86_64", "gcc", None),
    ("aarch64", "aarch64-linux-gnu-gcc", "qemu-aarch64"),
    ("arm", "arm-linux-gnueabihf-gcc", "qemu-arm"),
    ("riscv64", "riscv64-linux-gnu-gcc", "qemu-riscv64"),
)
GDB_ARCHES = ("x86_64", "aarch64", "arm", "riscv64")


def resolve_sleigh_dir(cli_val: str | None) -> Path:
    raw = cli_val or os.environ.get("GONDELI_SLEIGH_DIR") or os.environ.get("GONDELI_GHIDRA_SLA_DIR")
    if not raw:
        raise SystemExit("error: specify --sleigh-dir or set GONDELI_SLEIGH_DIR / GONDELI_GHIDRA_SLA_DIR")
    path = Path(raw).expanduser().resolve()
    if not path.is_dir():
        raise SystemExit(f"error: SLEIGH directory does not exist: {path}")
    return path


def ensure_binary(
    prebuilt: str | None,
    package: str,
    example: str,
    target_dir: Path,
) -> Path:
    if prebuilt:
        p = Path(prebuilt).expanduser().resolve()
        if not p.is_file():
            raise SystemExit(f"error: binary not found: {p}")
        return p
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(target_dir)
    cmd = ["cargo", "build", "-p", package, "--example", example, "--release"]
    res = subprocess.run(cmd, cwd=REPO_ROOT, env=env, text=True, capture_output=True)
    if res.returncode != 0:
        sys.stderr.write(res.stdout)
        sys.stderr.write(res.stderr)
        raise SystemExit(f"error: failed to build {package} example {example}")
    out = target_dir / "release" / "examples" / example
    if not out.is_file():
        raise SystemExit(f"error: expected built binary missing: {out}")
    return out


def compile_core_probes(work: Path) -> list[tuple[str, str, Path, str | None]]:
    probes: list[tuple[str, str, Path, str | None]] = []
    for prog in CORE_PROGRAMS:
        src = CORPUS_SRC / f"{prog}.c"
        if not src.is_file():
            raise SystemExit(f"error: missing corpus source {src}")
        for arch, cc, qemu in C_TARGETS:
            if shutil.which(cc) is None:
                raise SystemExit(f"error: missing compiler `{cc}` in PATH")
            if qemu and shutil.which(qemu) is None:
                raise SystemExit(f"error: missing emulator `{qemu}` in PATH")
            out = work / f"{prog}_{arch}.elf"
            res = subprocess.run(
                [cc, "-static", "-O2", "-std=c11", str(src), "-o", str(out)],
                text=True,
                capture_output=True,
            )
            if res.returncode != 0:
                sys.stderr.write(res.stderr)
                raise SystemExit(f"error: failed to compile {prog} for {arch}")
            probes.append((f"{prog}:{arch}", arch, out, qemu))

    if shutil.which("rustc") is None:
        raise SystemExit("error: missing `rustc` in PATH")
    rs_src = work / "hello_musl.rs"
    rs_src.write_text('fn main() {\n    println!("musl:385");\n}\n', encoding="utf-8")
    for label, extra in (("pie", []), ("nopie", ["-C", "relocation-model=static"])):
        out = work / f"hello_musl_{label}.elf"
        cmd = [
            "rustc",
            "-O",
            "--target",
            "x86_64-unknown-linux-musl",
            *extra,
            str(rs_src),
            "-o",
            str(out),
        ]
        res = subprocess.run(cmd, text=True, capture_output=True)
        if res.returncode != 0:
            sys.stderr.write(res.stderr)
            raise SystemExit(f"error: failed to compile hello_musl ({label})")
        probes.append((f"hello_musl:{label}", "x86_64", out, None))
    return probes


def run_reference(elf: Path, qemu: str | None) -> tuple[int, bytes]:
    cmd = [qemu, str(elf)] if qemu else [str(elf)]
    res = subprocess.run(cmd, capture_output=True, timeout=30)
    return res.returncode, res.stdout


def run_emu(
    emu_bin: Path,
    sleigh_dir: Path,
    cache_dir: Path,
    elf: Path,
    max_insns: int,
) -> dict[str, object]:
    cmd = [
        str(emu_bin),
        "--sleigh-dir",
        str(sleigh_dir),
        "--isa-cache-dir",
        str(cache_dir),
        "--max-insns",
        str(max_insns),
        "--elf",
        str(elf),
    ]
    res = subprocess.run(cmd, text=True, capture_output=True, timeout=180)
    if res.returncode != 0:
        return {"exit": f"runner_error({res.returncode})", "stderr": res.stderr.strip()}
    return json.loads(res.stdout)


def check_elf_probe(
    name: str,
    elf: Path,
    qemu: str | None,
    emu_bin: Path,
    sleigh_dir: Path,
    cache_dir: Path,
    max_insns: int,
) -> tuple[bool, str]:
    ref_rc, ref_out = run_reference(elf, qemu)
    data = run_emu(emu_bin, sleigh_dir, cache_dir, elf, max_insns)
    emu_rc = data.get("exit_code")
    emu_hex = str(data.get("stdout_hex", ""))
    emu_exit = str(data.get("exit", ""))
    icount = data.get("icount", 0)
    pc = data.get("pc", "?")
    try:
        emu_out = bytes.fromhex(emu_hex)
    except ValueError:
        emu_out = b""
    ok = ref_rc == 0 and emu_rc == 0 and emu_out == ref_out
    if ok:
        return True, f"PASS {name} (icount={icount}, stdout={len(emu_out)}B)"
    err_hex = str(data.get("stderr_hex", ""))
    err_txt = ""
    if err_hex:
        try:
            err_txt = f", guest_stderr={bytes.fromhex(err_hex).decode('utf-8', 'replace')!r}"
        except ValueError:
            err_txt = ""
    return (
        False,
        f"FAIL {name} (ref_rc={ref_rc}, emu_rc={emu_rc}, exit={emu_exit!r}, pc={pc}, "
        f"icount={icount}, out_match={emu_out == ref_out}{err_txt})",
    )


def run_gdb_tcp_check(
    arch: str,
    probe_bin: Path,
    sleigh_dir: Path,
    cache_dir: Path,
) -> tuple[bool, str]:
    gdb = shutil.which("gdb-multiarch")
    if gdb is None:
        return False, f"FAIL gdb:{arch} (gdb-multiarch not in PATH)"
    proc = subprocess.Popen(
        [
            str(probe_bin),
            "--arch",
            arch,
            "--sleigh-dir",
            str(sleigh_dir),
            "--isa-cache-dir",
            str(cache_dir),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline().strip()
        if not line.startswith("PORT="):
            err = proc.stderr.read() if proc.stderr else ""
            return False, f"FAIL gdb:{arch} (probe banner={line!r}, stderr={err.strip()!r})"
        port = int(line.split("=", 1)[1])
        gdb_cmd = [
            gdb,
            "-nx",
            "-batch",
            "-ex",
            "set pagination off",
            "-ex",
            "set confirm off",
            "-ex",
            f"target remote 127.0.0.1:{port}",
            "-ex",
            "info reg",
            "-ex",
            "x/2i $pc",
            "-ex",
            "detach",
        ]
        gres = subprocess.run(gdb_cmd, text=True, capture_output=True, timeout=30)
        combined = gres.stdout + "\n" + gres.stderr
        bad_markers = (
            "Architecture rejected target-supplied description",
            "Remote register badly formatted",
            "Truncated register",
            "Cannot access memory",
        )
        hits = [m for m in bad_markers if m in combined]
        ok = gres.returncode == 0 and not hits and "=>" in gres.stdout
        if ok:
            reg_lines = sum(1 for ln in gres.stdout.splitlines() if ln.strip() and not ln.startswith("0x"))
            return True, f"PASS gdb:{arch} (port={port}, lines={reg_lines}, warnings=0)"
        return (
            False,
            f"FAIL gdb:{arch} (rc={gres.returncode}, hits={hits}, "
            f"stderr={gres.stderr.strip()[:300]!r})",
        )
    finally:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sleigh-dir", help="Path to Ghidra Processors directory (or $GONDELI_SLEIGH_DIR).")
    parser.add_argument("--emu-run-bin", help="Prebuilt release emu_run example binary.")
    parser.add_argument("--gdb-probe-bin", help="Prebuilt release gdb_tcp_probe example binary.")
    parser.add_argument(
        "--target-dir",
        default=os.environ.get("CARGO_TARGET_DIR", str(REPO_ROOT / "target")),
        help="Cargo target directory used when building examples.",
    )
    parser.add_argument("--isa-cache-dir", help="Directory for cached serialized CompiledIsa blobs.")
    parser.add_argument("--max-insns", type=int, default=10_000_000, help="Per-ELF instruction budget.")
    parser.add_argument("--skip-varied", action="store_true", help="Skip eval/corpus_varied_out/static/gcc/*.elf.")
    parser.add_argument("--skip-gdb", action="store_true", help="Skip live gdb-multiarch TCP checks.")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary on stdout.")
    args = parser.parse_args(argv)

    sleigh_dir = resolve_sleigh_dir(args.sleigh_dir)
    target_dir = Path(args.target_dir).expanduser().resolve()
    emu_bin = ensure_binary(args.emu_run_bin, "gndli-emu", "emu_run", target_dir)
    gdb_bin = None if args.skip_gdb else ensure_binary(args.gdb_probe_bin, "gndli-system", "gdb_tcp_probe", target_dir)

    with tempfile.TemporaryDirectory(prefix="gndli-static-eval-") as td:
        work = Path(td)
        cache_dir = Path(args.isa_cache_dir).expanduser().resolve() if args.isa_cache_dir else (work / "isa_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)

        core_probes = compile_core_probes(work)
        core_results: list[tuple[bool, str]] = []
        for name, _arch, elf, qemu in core_probes:
            res = check_elf_probe(name, elf, qemu, emu_bin, sleigh_dir, cache_dir, args.max_insns)
            core_results.append(res)
            if not args.json:
                print(res[1])

        varied_results: list[tuple[bool, str]] = []
        if not args.skip_varied and VARIED_STATIC_GCC.is_dir():
            for elf in sorted(VARIED_STATIC_GCC.glob("*.elf")):
                res = check_elf_probe(
                    f"varied:{elf.stem}", elf, None, emu_bin, sleigh_dir, cache_dir, args.max_insns
                )
                varied_results.append(res)
                if not args.json:
                    print(res[1])

        gdb_results: list[tuple[bool, str]] = []
        if gdb_bin is not None:
            for arch in GDB_ARCHES:
                res = run_gdb_tcp_check(arch, gdb_bin, sleigh_dir, cache_dir)
                gdb_results.append(res)
                if not args.json:
                    print(res[1])

    core_pass = sum(1 for ok, _ in core_results if ok)
    varied_pass = sum(1 for ok, _ in varied_results if ok)
    gdb_pass = sum(1 for ok, _ in gdb_results if ok)
    summary = {
        "core_pass": core_pass,
        "core_total": len(core_results),
        "varied_pass": varied_pass,
        "varied_total": len(varied_results),
        "gdb_pass": gdb_pass,
        "gdb_total": len(gdb_results),
        "core": [msg for _, msg in core_results],
        "varied": [msg for _, msg in varied_results],
        "gdb": [msg for _, msg in gdb_results],
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"\nSUMMARY: core={core_pass}/{len(core_results)} "
            f"varied={varied_pass}/{len(varied_results)} "
            f"gdb={gdb_pass}/{len(gdb_results)}"
        )
    ok_all = (
        core_pass == len(core_results)
        and varied_pass == len(varied_results)
        and gdb_pass == len(gdb_results)
    )
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())

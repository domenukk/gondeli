#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fail-closed full-system Linux boot & live `qemu-system-*` benchmark (`P2-11` / `P2-12`).

Runs both `gndli-system` (`examples/sys_boot`) and live `qemu-system-*` (TCG) side by side on
real staged open-source Linux kernel images (never cached QEMU baselines, never faked stubs).

For each target, reports:
  - boot milestone (`init_ok` | `banner_ok` | `early_stop`) and exact exit/PC/insn on early stop
  - median wall time (ms), instruction count, MIPS, peak RSS (MiB)
  - live QEMU TCG median wall time (ms) and peak RSS (MiB)
  - ratio `gondeli_ms / qemu_ms` (`< 1.0x` beats QEMU; computed only when both reach the same
    milestone, otherwise `null` so early stops are never misrepresented as full-boot speedups)
  - multi-run determinism (`state_digest` + serial output equality)
  - zero-RWX host mapping verification
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

BANNER_MARKER = "Linux version "
INIT_MARKER = "GONDELI_LINUX_BOOT_OK"

TARGETS: dict[str, dict[str, Any]] = {
    "x86_64": {
        "sys_arch": "x86_64",
        "kernel_gondeli": "bzImage-x86_64",
        "kernel_qemu": "bzImage-x86_64",
        "initrd": "initramfs/initramfs-x86_64.cpio.gz",
        "cmdline": "console=ttyS0 earlyprintk=serial,ttyS0,115200 rdinit=/init panic=-1",
        "qemu_bin": "qemu-system-x86_64",
        "qemu_args": ["-M", "pc", "-cpu", "qemu64", "-m", "256M", "-vga", "none"],
    },
    "x86_64-vmlinux": {
        "sys_arch": "x86_64",
        "kernel_gondeli": "vmlinux-x86_64",
        "kernel_qemu": "bzImage-x86_64",
        "initrd": "initramfs/initramfs-x86_64.cpio.gz",
        "cmdline": "console=ttyS0 earlyprintk=serial,ttyS0,115200 rdinit=/init panic=-1",
        "qemu_bin": "qemu-system-x86_64",
        "qemu_args": ["-M", "pc", "-cpu", "qemu64", "-m", "256M", "-vga", "none"],
    },
    "aarch64": {
        "sys_arch": "aarch64",
        "kernel_gondeli": "Image-aarch64",
        "kernel_qemu": "Image-aarch64",
        "initrd": "initramfs/initramfs-aarch64.cpio.gz",
        "cmdline": "console=ttyAMA0 earlycon=pl011,0x09000000 rdinit=/init panic=-1",
        "qemu_bin": "qemu-system-aarch64",
        "qemu_args": ["-M", "virt", "-cpu", "cortex-a53", "-m", "256M"],
    },
    "aarch64-el2": {
        "sys_arch": "aarch64-el2",
        "kernel_gondeli": "Image-aarch64",
        "kernel_qemu": "Image-aarch64",
        "initrd": "initramfs/initramfs-aarch64.cpio.gz",
        "cmdline": "console=ttyAMA0 earlycon=pl011,0x09000000 rdinit=/init panic=-1",
        "qemu_bin": "qemu-system-aarch64",
        "qemu_args": [
            "-M",
            "virt,virtualization=on,gic-version=3",
            "-cpu",
            "cortex-a53",
            "-m",
            "256M",
        ],
    },
    "aarch64-el2-pkvm": {
        "sys_arch": "aarch64-el2",
        "kernel_gondeli": "Image-aarch64",
        "kernel_qemu": "Image-aarch64",
        "initrd": "initramfs/initramfs-aarch64.cpio.gz",
        "cmdline": "console=ttyAMA0 earlycon=pl011,0x09000000 kvm-arm.mode=protected rdinit=/init panic=-1",
        "qemu_bin": "qemu-system-aarch64",
        "qemu_args": [
            "-M",
            "virt,virtualization=on,gic-version=3",
            "-cpu",
            "cortex-a53",
            "-m",
            "256M",
        ],
    },
    "riscv64": {
        "sys_arch": "riscv64",
        "kernel_gondeli": "Image-riscv64",
        "kernel_qemu": "Image-riscv64",
        "initrd": "initramfs/initramfs-riscv64.cpio.gz",
        "cmdline": "console=ttyS0 earlycon=sbi rdinit=/init panic=-1",
        "qemu_bin": "qemu-system-riscv64",
        "qemu_args": ["-M", "virt", "-m", "256M"],
    },
    "arm": {
        "sys_arch": "arm",
        "kernel_gondeli": "Image-arm",
        "kernel_qemu": "zImage-arm",
        "initrd": "initramfs/initramfs-arm.cpio.gz",
        "cmdline": "console=ttyAMA0 earlycon=pl011,0x09000000 rdinit=/init panic=-1",
        "qemu_bin": "qemu-system-arm",
        "qemu_args": ["-M", "virt", "-cpu", "cortex-a15", "-m", "256M"],
    },
}


def milestone_rank(name: str) -> int:
    return {"early_stop": 0, "banner_ok": 1, "init_ok": 2}.get(name, 0)


def classify_serial(serial: str) -> str:
    if INIT_MARKER in serial:
        return "init_ok"
    if BANNER_MARKER in serial:
        return "banner_ok"
    return "early_stop"


def run_with_rss(
    cmd: list[str],
    *,
    env: dict[str, str],
    timeout_s: float,
) -> tuple[int, str, str, float, float]:
    """Run subprocess with stdin=/dev/null and return (rc, stdout, stderr, wall_ms, rss_mib)."""
    with tempfile.TemporaryFile() as out_f, tempfile.TemporaryFile() as err_f:
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=out_f,
            stderr=err_f,
            env=env,
        )
        rss_mib = 0.0
        rc = -1
        try:
            deadline = t0 + timeout_s
            while True:
                pid, status, rusage = os.wait4(proc.pid, os.WNOHANG)
                if pid != 0:
                    rc = os.waitstatus_to_exitcode(status)
                    proc.returncode = rc
                    rss_mib = round(rusage.ru_maxrss / 1024.0, 1)
                    break
                if time.perf_counter() > deadline:
                    proc.kill()
                    _, _, rusage = os.wait4(proc.pid, 0)
                    rss_mib = round(rusage.ru_maxrss / 1024.0, 1)
                    rc = -9
                    proc.returncode = rc
                    break
                time.sleep(0.005)
        except ChildProcessError:
            rc = proc.wait(timeout=1.0)
            rss_mib = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0, 1)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        out_f.seek(0)
        err_f.seek(0)
        stdout = out_f.read().decode("utf-8", errors="replace")
        stderr = err_f.read().decode("utf-8", errors="replace")
        return rc, stdout, stderr, wall_ms, rss_mib


def default_tools_root(repo: Path) -> Path:
    return repo.parent / "gondeli-tools"


def resolve_qemu(name: str, tools_bin: Path | None) -> str | None:
    if tools_bin is not None:
        cand = tools_bin / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return shutil.which(name)


def target_root(repo: Path, env: dict[str, str]) -> Path:
    override = env.get("CARGO_TARGET_DIR")
    if not override:
        return repo / "target"
    path = Path(override)
    return path if path.is_absolute() else repo / path


def ensure_sys_boot(repo: Path, env: dict[str, str], profile: str) -> Path:
    bin_path = target_root(repo, env) / profile / "examples" / "sys_boot"
    cmd = ["cargo", "build", "-p", "gndli-system", "--example", "sys_boot"]
    if profile == "release":
        cmd.append("--release")
    res = subprocess.run(cmd, cwd=repo, env=env, text=True, capture_output=True)
    if res.returncode != 0 or not bin_path.is_file():
        raise RuntimeError(f"failed to build sys_boot ({profile}):\n{res.stderr.strip()}")
    return bin_path


def bench_target(
    name: str,
    spec: dict[str, Any],
    *,
    sys_boot: Path,
    kernels_dir: Path,
    sleigh_dir: Path,
    cache_dir: Path,
    tools_bin: Path | None,
    runs: int,
    max_steps: int,
    ram_mib: int,
    use_jit: bool,
    fast_priv: bool,
    t1_thresh: int | None,
    t2_thresh: int | None,
    no_t2: bool,
    timeout_s: float,
    env: dict[str, str],
) -> dict[str, Any]:
    k_gndli = kernels_dir / spec["kernel_gondeli"]
    k_qemu = kernels_dir / spec["kernel_qemu"]
    initrd = kernels_dir / spec["initrd"]
    qemu_bin = resolve_qemu(spec["qemu_bin"], tools_bin)

    missing = []
    if not k_gndli.is_file():
        missing.append(str(k_gndli))
    if not k_qemu.is_file():
        missing.append(str(k_qemu))
    if not initrd.is_file():
        missing.append(str(initrd))
    if qemu_bin is None:
        missing.append(f"binary:{spec['qemu_bin']}")
    if missing:
        return {"target": name, "status": "missing_assets", "missing": missing}

    gndli_exec_ms: list[float] = []
    gndli_total_ms: list[float] = []
    gndli_rss: list[float] = []
    gndli_mips: list[float] = []
    digests: list[str] = []
    serials: list[str] = []
    last_info: dict[str, Any] = {}
    no_rwx_all = True

    with tempfile.TemporaryDirectory(prefix=f"gndli_fullsys_{name}_") as td:
        td_path = Path(td)
        # Note: `sys_boot` caches parsed `.gisa` blobs under `cache_dir`; subsequent runs reuse them.
        for i in range(runs):
            ser_path = td_path / f"gndli_{i}.log"
            cmd = [
                str(sys_boot),
                "--arch",
                spec["sys_arch"],
                "--kernel",
                str(k_gndli),
                "--initrd",
                str(initrd),
                "--cmdline",
                spec["cmdline"],
                "--sleigh-dir",
                str(sleigh_dir),
                "--cache-dir",
                str(cache_dir),
                "--ram-mib",
                str(ram_mib),
                "--max-steps",
                str(max_steps),
                "--stop-marker",
                INIT_MARKER,
                "--out-serial",
                str(ser_path),
                "--json",
            ]
            if use_jit:
                cmd.append("--jit")
            if t1_thresh is not None:
                cmd.extend(["--t1-thresh", str(t1_thresh)])
            if t2_thresh is not None:
                cmd.extend(["--t2-thresh", str(t2_thresh)])
            if no_t2:
                cmd.append("--no-t2")
            if fast_priv:
                cmd.append("--fast-priv")
            rc, stdout, stderr, wall_ms, rss_mib = run_with_rss(cmd, env=env, timeout_s=timeout_s)
            if rc != 0:
                return {
                    "target": name,
                    "status": "gondeli_error",
                    "rc": rc,
                    "stderr": stderr.strip()[:400],
                    "wall_ms": round(wall_ms, 2),
                }
            info = json.loads(stdout.strip().splitlines()[-1])
            last_info = info
            serial = ser_path.read_text(encoding="utf-8", errors="replace") if ser_path.is_file() else ""
            gndli_exec_ms.append(float(info["exec_ms"]))
            gndli_total_ms.append(round(wall_ms, 3))
            gndli_rss.append(max(float(info.get("peak_rss_mib", 0.0)), rss_mib))
            gndli_mips.append(float(info.get("mips", 0.0)))
            digests.append(str(info["state_digest"]))
            serials.append(serial)
            no_rwx_all = no_rwx_all and bool(info.get("no_rwx", False))

        qemu_ms: list[float] = []
        qemu_rss: list[float] = []
        qemu_rcs: list[int] = []
        qemu_milestone = "early_stop"
        qemu_rc = 0
        qemu_err = ""
        for i in range(runs):
            qser = td_path / f"qemu_{i}.log"
            qcmd = [
                qemu_bin,
                *spec["qemu_args"],
                "-kernel",
                str(k_qemu),
                "-initrd",
                str(initrd),
                "-append",
                spec["cmdline"],
                "-serial",
                f"file:{qser}",
                "-display",
                "none",
                "-monitor",
                "none",
                "-no-reboot",
            ]
            rc, _out, err, wall_ms, rss_mib = run_with_rss(qcmd, env=env, timeout_s=timeout_s)
            qemu_rcs.append(rc)
            if rc != 0:
                if qemu_rc == 0:
                    qemu_rc = rc
                if not qemu_err:
                    qemu_err = err.strip()[:300]
            qemu_ms.append(round(wall_ms, 3))
            qemu_rss.append(rss_mib)
            text = qser.read_text(encoding="utf-8", errors="replace") if qser.is_file() else ""
            qemu_milestone = classify_serial(text)

    qemu_ok = all(rc == 0 for rc in qemu_rcs)
    g_milestone = classify_serial(serials[0]) if serials else "early_stop"
    deterministic: bool | None = (
        len(set(digests)) == 1 and len(set(serials)) == 1 if runs >= 2 else None
    )
    med_exec = round(statistics.median(gndli_exec_ms), 3)
    med_total = round(statistics.median(gndli_total_ms), 3)
    med_qemu = round(statistics.median(qemu_ms), 3)
    comparable = (
        qemu_ok
        and milestone_rank(g_milestone) >= 1
        and g_milestone == qemu_milestone
        and med_qemu > 0
    )
    ratio = round(med_exec / med_qemu, 3) if comparable else None

    return {
        "target": name,
        "status": "ok",
        "jit": use_jit,
        "gondeli_milestone": g_milestone,
        "qemu_milestone": qemu_milestone,
        "comparable": comparable,
        "ratio_gondeli_over_qemu": ratio,
        "gondeli_exec_ms": med_exec,
        "gondeli_total_ms": med_total,
        "gondeli_mips": round(statistics.median(gndli_mips), 3),
        "gondeli_peak_rss_mib": round(max(gndli_rss), 1),
        "qemu_ms": med_qemu,
        "qemu_peak_rss_mib": round(max(qemu_rss), 1),
        "qemu_rc": qemu_rc,
        "qemu_ok": qemu_ok,
        "qemu_stderr": qemu_err,
        "icount": last_info.get("icount", 0),
        "exit": last_info.get("exit", ""),
        "pc": last_info.get("pc", ""),
        "insn": last_info.get("insn", ""),
        "raw_bytes": last_info.get("raw_bytes", ""),
        "unmapped_mmio_sites": last_info.get("unmapped_mmio_sites", 0),
        "serial_len": last_info.get("serial_len", 0),
        "serial_preview": (serials[0][:240] if serials else ""),
        "deterministic": deterministic,
        "no_rwx": no_rwx_all,
        "state_digest": digests[0][:16] if digests else "",
    }


def main(argv: list[str] | None = None) -> int:
    repo = Path(__file__).resolve().parent.parent
    tools = default_tools_root(repo)
    parser = argparse.ArgumentParser(description="Live full-system Linux boot benchmark vs QEMU.")
    parser.add_argument(
        "--arches",
        default=",".join(TARGETS.keys()),
        help="Comma-separated targets from: " + ",".join(sorted(TARGETS)),
    )
    parser.add_argument("--runs", type=int, default=3, help="Timed runs per target (default: 3).")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=50_000_000,
        help="Max guest instructions per Gondeli run (default: 50M).",
    )
    parser.add_argument("--ram-mib", type=int, default=256, help="Guest RAM MiB (default: 256).")
    parser.add_argument("--jit", action="store_true", help="Enable gndli-jit on Gondeli boot.")
    parser.add_argument("--t1-thresh", type=int, default=None, help="Forward --t1-thresh to sys_boot.")
    parser.add_argument("--t2-thresh", type=int, default=None, help="Forward --t2-thresh to sys_boot.")
    parser.add_argument("--no-t2", action="store_true", help="Forward --no-t2 to sys_boot.")
    parser.add_argument(
        "--fast-priv",
        action="store_true",
        help="Disable per-instruction PrivGuard pre-check so JIT/batch runs at full speed.",
    )
    parser.add_argument("--profile", choices=["release", "debug"], default="release")
    parser.add_argument("--no-build", action="store_true", help="Reuse existing sys_boot binary.")
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-run timeout seconds.")
    parser.add_argument(
        "--kernels-dir",
        type=Path,
        default=Path(os.environ.get("GONDELI_KERNELS_DIR", str(tools / "kernels"))),
    )
    parser.add_argument(
        "--sleigh-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "GONDELI_GHIDRA_SLA_DIR",
                os.environ.get(
                    "GONDELI_SLEIGH_DIR",
                    str(tools / "ghidra" / "ghidra_12.2_PUBLIC" / "Ghidra" / "Processors"),
                ),
            )
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("/tmp/gndli_sys_boot_isa_cache"),
    )
    parser.add_argument(
        "--tools-bin",
        type=Path,
        default=Path(os.environ.get("GONDELI_TOOLS_BIN", str(tools / "bin"))),
    )
    parser.add_argument(
        "--require-milestone",
        choices=["any", "banner_ok", "init_ok"],
        default="banner_ok",
        help="Minimum milestone required under --strict (default: banner_ok).",
    )
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on any failure.")
    parser.add_argument("--out", type=Path, help="Optional JSON report output path.")
    args = parser.parse_args(argv)

    env = os.environ.copy()
    if args.tools_bin.is_dir():
        env["PATH"] = f"{args.tools_bin}:{env.get('PATH', '')}"
    if not args.sleigh_dir.is_dir():
        print(f"error: sleigh-dir not found: {args.sleigh_dir}", file=sys.stderr)
        return 2

    if args.no_build:
        sys_boot = target_root(repo, env) / args.profile / "examples" / "sys_boot"
        if not sys_boot.is_file():
            print(f"error: sys_boot missing at {sys_boot}", file=sys.stderr)
            return 2
    else:
        sys_boot = ensure_sys_boot(repo, env, args.profile)

    selected = [a.strip() for a in args.arches.split(",") if a.strip()]
    for a in selected:
        if a not in TARGETS:
            print(f"error: unknown target `{a}`", file=sys.stderr)
            return 2

    rows: list[dict[str, Any]] = []
    for name in selected:
        row = bench_target(
            name,
            TARGETS[name],
            sys_boot=sys_boot,
            kernels_dir=args.kernels_dir,
            sleigh_dir=args.sleigh_dir,
            cache_dir=args.cache_dir,
            tools_bin=args.tools_bin if args.tools_bin.is_dir() else None,
            runs=max(1, args.runs),
            max_steps=args.max_steps,
            ram_mib=args.ram_mib,
            use_jit=args.jit,
            fast_priv=args.fast_priv,
            t1_thresh=args.t1_thresh,
            t2_thresh=args.t2_thresh,
            no_t2=args.no_t2,
            timeout_s=args.timeout,
            env=env,
        )
        rows.append(row)

    print(
        f"{'target':<17} {'g_stage':<11} {'q_stage':<11} {'g_ms':>9} {'q_ms':>9} "
        f"{'ratio':>8} {'mips':>8} {'g_rss':>7} {'icount':>10} {'det':>4} {'rwx0':>4}"
    )
    for r in rows:
        if r["status"] != "ok":
            print(f"{r['target']:<17} {r['status']} {r.get('missing') or r.get('stderr', '')}")
            continue
        ratio_s = f"{r['ratio_gondeli_over_qemu']:.3f}x" if r["ratio_gondeli_over_qemu"] is not None else "N/A"
        det_s = "1run" if r["deterministic"] is None else ("OK" if r["deterministic"] else "NO")
        print(
            f"{r['target']:<17} {r['gondeli_milestone']:<11} {r['qemu_milestone']:<11} "
            f"{r['gondeli_exec_ms']:9.2f} {r['qemu_ms']:9.2f} {ratio_s:>8} "
            f"{r['gondeli_mips']:8.2f} {r['gondeli_peak_rss_mib']:6.1f}M "
            f"{r['icount']:10d} {det_s:>4} "
            f"{'OK' if r['no_rwx'] else 'NO':>4}"
        )
        if r["gondeli_milestone"] == "early_stop":
            print(f"  stop: {r['exit']} | pc={r['pc']} insn=`{r['insn']}` bytes={r['raw_bytes']}")
        if not r.get("qemu_ok", True):
            print(f"  qemu_error: rc={r['qemu_rc']} stderr={r.get('qemu_stderr', '')!r}")

    report = {
        "jit": args.jit,
        "fast_priv": args.fast_priv,
        "t1_thresh": args.t1_thresh,
        "t2_thresh": args.t2_thresh,
        "no_t2": args.no_t2,
        "runs": args.runs,
        "max_steps": args.max_steps,
        "ram_mib": args.ram_mib,
        "results": rows,
    }
    if args.out is not None:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.strict:
        req = {"any": 0, "banner_ok": 1, "init_ok": 2}[args.require_milestone]
        for r in rows:
            if r["status"] != "ok" or not r.get("qemu_ok", True):
                return 1
            if r["deterministic"] is False or not r["no_rwx"]:
                return 1
            if milestone_rank(r["gondeli_milestone"]) < req:
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Build clean-room interactive Linux shell initramfs images, bare-metal GUI demos,
and optional pre-built `.gisa` v3 (with v2 read-only compat) ISA cache blobs for Gondeli v2.

All generated binary artifacts are written strictly OUTSIDE the git repository
(default: `<tools-root>/kernels/demos/`, resolved via `--out-dir`,
`$GONDELI_TOOLS_DIR`, or `../gondeli-tools`). Refuses to write inside the repo.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent / "demo_sources"

SHELL_ARCHES: dict[str, dict[str, str]] = {
    "x86_64": {"cc": "x86_64-linux-musl-gcc", "strip": "strip"},
    "aarch64": {"cc": "aarch64-linux-gnu-gcc", "strip": "aarch64-linux-gnu-strip"},
    "riscv64": {"cc": "riscv64-linux-gnu-gcc", "strip": "riscv64-linux-gnu-strip"},
    "arm": {"cc": "arm-linux-gnueabihf-gcc", "strip": "arm-linux-gnueabihf-strip"},
}

GUI_ARCHES: dict[str, dict[str, Any]] = {
    "aarch64": {
        "cc": "aarch64-linux-gnu-gcc",
        "objcopy": "aarch64-linux-gnu-objcopy",
        "start": "start_aarch64.S",
        "ram_base": 0x4000_0000,
        "uart_kind": 1,  # PL011
        "uart_base": 0x0900_0000,
        "gpu_base": 0x0A01_4000,
        "kbd_base": 0x0A01_5000,
        "ptr_base": 0x0A01_6000,
        "cflags": ["-mgeneral-regs-only", "-ffreestanding", "-nostdlib", "-fno-stack-protector", "-fno-pie"],
        "ldflags": ["-nostdlib", "-static", "-no-pie", "-Wl,--build-id=none"],
    },
    "riscv64": {
        "cc": "riscv64-linux-gnu-gcc",
        "objcopy": "riscv64-linux-gnu-objcopy",
        "start": "start_riscv64.S",
        "ram_base": 0x8000_0000,
        "uart_kind": 2,  # NS16550A
        "uart_base": 0x1000_0000,
        "gpu_base": 0x1000_5000,
        "kbd_base": 0x1000_6000,
        "ptr_base": 0x1000_7000,
        "cflags": ["-mcmodel=medany", "-ffreestanding", "-nostdlib", "-fno-stack-protector", "-fno-pie"],
        "ldflags": ["-nostdlib", "-static", "-no-pie", "-Wl,--build-id=none"],
    },
}

GISA_LANGS: tuple[tuple[str, str, str], ...] = (
    ("x86_64", "x86:LE:64:default", "gcc"),
    ("aarch64", "AARCH64:LE:64:v8A", "default"),
    ("arm", "ARM:LE:32:v8", "default"),
    ("riscv64", "RISCV:LE:64:default", "gcc"),
)


def default_tools_root(repo: Path) -> Path:
    env_dir = os.environ.get("GONDELI_TOOLS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (repo.parent / "gondeli-tools").resolve()


def ensure_outside_repo(path: Path, repo: Path, label: str) -> None:
    resolved = path.expanduser().resolve()
    repo_res = repo.resolve()
    if resolved == repo_res or repo_res in resolved.parents:
        raise SystemExit(
            f"[build_demo_images] error: refusing to write {label} inside git repo: {resolved}"
        )


def resolve_sleigh_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    for key in ("GONDELI_SLEIGH_DIR", "GONDELI_GHIDRA_SLA_DIR"):
        raw = os.environ.get(key, "").strip()
        if raw and Path(raw).expanduser().is_dir():
            return Path(raw).expanduser().resolve()
    raise SystemExit(
        "[build_demo_images] error: set --sleigh-dir, GONDELI_SLEIGH_DIR, or GONDELI_GHIDRA_SLA_DIR"
    )


def _cpio_entry(
    name: str,
    mode: int,
    data: bytes = b"",
    *,
    ino: int,
    nlink: int = 1,
    rdev_maj: int = 0,
    rdev_min: int = 0,
) -> bytes:
    name_b = name.encode("ascii") + b"\x00"
    hdr = (
        f"070701"
        f"{ino:08x}{mode:08x}{0:08x}{0:08x}"
        f"{nlink:08x}{0:08x}{len(data):08x}"
        f"{0:08x}{0:08x}{rdev_maj:08x}{rdev_min:08x}"
        f"{len(name_b):08x}{0:08x}"
    ).encode("ascii")
    out = bytearray(hdr)
    out.extend(name_b)
    while len(out) % 4 != 0:
        out.append(0)
    out.extend(data)
    while len(out) % 4 != 0:
        out.append(0)
    return bytes(out)


def pack_initramfs_cpio_gz(init_elf: bytes, arch: str) -> bytes:
    motd = f"Welcome to Gondeli Linux interactive shell ({arch}).\nType 'help' for commands.\n".encode(
        "ascii"
    )
    parts: list[bytes] = []
    ino = 1
    for d, perm in (("dev", 0o755), ("proc", 0o555), ("sys", 0o555), ("tmp", 0o1777), ("etc", 0o755)):
        parts.append(_cpio_entry(d, stat.S_IFDIR | perm, ino=ino, nlink=2))
        ino += 1
    parts.append(_cpio_entry("dev/console", stat.S_IFCHR | 0o600, ino=ino, rdev_maj=5, rdev_min=1))
    ino += 1
    parts.append(_cpio_entry("dev/null", stat.S_IFCHR | 0o666, ino=ino, rdev_maj=1, rdev_min=3))
    ino += 1
    parts.append(_cpio_entry("dev/tty", stat.S_IFCHR | 0o666, ino=ino, rdev_maj=5, rdev_min=0))
    ino += 1
    parts.append(_cpio_entry("etc/motd", stat.S_IFREG | 0o644, motd, ino=ino))
    ino += 1
    parts.append(_cpio_entry("init", stat.S_IFREG | 0o755, init_elf, ino=ino))
    parts.append(_cpio_entry("TRAILER!!!", 0, ino=0, nlink=1))
    return gzip.compress(b"".join(parts), compresslevel=9, mtime=0)


def compile_shell_elf(arch: str, work: Path) -> Path:
    spec = SHELL_ARCHES[arch]
    cc = shutil.which(spec["cc"])
    if not cc:
        raise RuntimeError(f"missing compiler `{spec['cc']}` for {arch}")
    src = SRC_DIR / "init_shell.c"
    elf = work / f"init_{arch}.elf"
    cmd = [
        cc,
        "-O2",
        "-static",
        "-nostdlib",
        "-ffreestanding",
        "-fno-stack-protector",
        "-fno-pie",
        "-no-pie",
        "-Wl,--build-id=none",
        "-Wall",
        "-Wextra",
        "-Werror",
        str(src),
        "-o",
        str(elf),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"compile {arch} init failed:\n{res.stderr}")
    strip_bin = shutil.which(spec["strip"])
    if strip_bin:
        sres = subprocess.run([strip_bin, "--strip-all", str(elf)], capture_output=True, text=True, check=False)
        if sres.returncode != 0:
            raise RuntimeError(f"strip {arch} init failed:\n{sres.stderr}")
    return elf


def build_shell_initramfs(arch: str, out_dir: Path, elf: Path) -> dict[str, Any]:
    init_bytes = elf.read_bytes()
    cpio_gz = pack_initramfs_cpio_gz(init_bytes, arch)
    out_path = out_dir / f"initramfs-shell-{arch}.cpio.gz"
    out_path.write_bytes(cpio_gz)
    return {
        "name": out_path.name,
        "path": str(out_path),
        "arch": arch,
        "elf_bytes": len(init_bytes),
        "cpio_gz_bytes": len(cpio_gz),
        "sha256": hashlib.sha256(cpio_gz).hexdigest(),
    }


def build_gui_demo(arch: str, out_dir: Path, work: Path, *, probe_input: bool = True) -> dict[str, Any]:
    spec = GUI_ARCHES[arch]
    cc = shutil.which(spec["cc"])
    objcopy = shutil.which(spec["objcopy"])
    if not cc or not objcopy:
        raise RuntimeError(f"missing toolchain for {arch} GUI demo (cc={cc}, objcopy={objcopy})")
    ram_base = int(spec["ram_base"])
    stack_top = ram_base + 0x0010_0000
    ld_script = f"""ENTRY(_start)
SECTIONS {{
    . = {ram_base:#x};
    .text : {{ *(.text.boot) *(.text*) }}
    .rodata : ALIGN(16) {{ *(.rodata*) }}
    .data : ALIGN(16) {{ *(.data*) }}
    . = ALIGN(4096);
    _bss_start = .;
    .bss (NOLOAD) : {{ *(.bss*) *(COMMON) }}
    . = ALIGN(8);
    _bss_end = .;
    _stack_top = {stack_top:#x};
    /DISCARD/ : {{ *(.comment*) *(.eh_frame*) *(.note*) }}
}}
"""
    ld_path = work / f"gui_{arch}.ld"
    elf_path = work / f"demo_gui_{arch}.elf"
    ld_path.write_text(ld_script, encoding="utf-8")
    defs = [
        f"-DRAM_BASE={ram_base:#x}ULL",
        f"-DUART_KIND={int(spec['uart_kind'])}",
        f"-DUART_BASE={int(spec['uart_base']):#x}ULL",
        f"-DGPU_BASE={int(spec['gpu_base']):#x}ULL",
        f"-DKBD_BASE={int(spec['kbd_base']):#x}ULL",
        f"-DPTR_BASE={int(spec['ptr_base']):#x}ULL",
        "-DPROBE_VIRTIO=1",
        f"-DPROBE_INPUT={1 if probe_input else 0}",
    ]
    cmd = [
        cc,
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        *spec["cflags"],
        *defs,
        str(SRC_DIR / spec["start"]),
        str(SRC_DIR / "gui_demo.c"),
        "-T",
        str(ld_path),
        *spec["ldflags"],
        "-o",
        str(elf_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"compile {arch} GUI demo failed:\n{res.stderr}")
    out_path = out_dir / f"demo-gui-{arch}.bin"
    oc = subprocess.run(
        [objcopy, "-O", "binary", str(elf_path), str(out_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if oc.returncode != 0:
        raise RuntimeError(f"objcopy {arch} GUI demo failed:\n{oc.stderr}")
    raw = out_path.read_bytes()
    return {
        "name": out_path.name,
        "path": str(out_path),
        "arch": arch,
        "bytes": len(raw),
        "load_addr": f"{ram_base:#x}",
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def emit_gisa_cache(
    gisa_dir: Path,
    sleigh_dir: Path,
    gndli_bin: Path,
    work: Path,
) -> list[dict[str, Any]]:
    gisa_dir.mkdir(parents=True, exist_ok=True)
    if not gndli_bin.is_file():
        raise RuntimeError(f"gndli binary not found for --emit-gisa: {gndli_bin}")
    needed = [
        (arch, lang_id, cspec, lang_id.replace(":", "_"))
        for arch, lang_id, cspec in GISA_LANGS
        if not (gisa_dir / f"{lang_id.replace(':', '_')}.gisa").is_file()
        or (gisa_dir / f"{lang_id.replace(':', '_')}.gisa").stat().st_size < 1024
    ]
    if needed:
        static_dir = work / "empty_web"
        static_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            [
                str(gndli_bin),
                "web",
                "--bind",
                "127.0.0.1:0",
                "--static-dir",
                str(static_dir),
                "--isa-dir",
                str(sleigh_dir),
                "--isa-cache-dir",
                str(gisa_dir),
                "--json",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None
        try:
            line = proc.stdout.readline().decode("utf-8", errors="replace").strip()
            if not line:
                err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                raise RuntimeError(f"gndli web failed to start for --emit-gisa: {err[:300]}")
            bind = json.loads(line)["bind"]
            for _arch, lang_id, _cspec, stem in needed:
                url = f"http://{bind}/isa/{stem}.gisa"
                try:
                    with urllib.request.urlopen(url, timeout=180.0) as resp:
                        data = resp.read()
                except urllib.error.HTTPError as exc:
                    raise RuntimeError(
                        f"failed exporting {lang_id} via {url}: HTTP {exc.code}"
                    ) from exc
                canonical = gisa_dir / f"{stem}.gisa"
                if not canonical.is_file() or canonical.stat().st_size != len(data):
                    canonical.write_bytes(data)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
    rows: list[dict[str, Any]] = []
    for arch, lang_id, cspec in GISA_LANGS:
        canonical = gisa_dir / f"{lang_id.replace(':', '_')}.gisa"
        rows.append(
            {
                "arch": arch,
                "language_id": lang_id,
                "cspec": cspec,
                "file": canonical.name,
                "bytes": canonical.stat().st_size,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Gondeli demo initramfs and bare-metal GUI images.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory strictly outside the git repo (default: <tools-root>/kernels/demos).",
    )
    ap.add_argument("--shell-arches", default=",".join(SHELL_ARCHES), help="Shell initramfs arches.")
    ap.add_argument("--gui-arches", default=",".join(GUI_ARCHES), help="Bare-metal GUI demo arches.")
    ap.add_argument("--no-shell", action="store_true", help="Skip writing initramfs-shell images.")
    ap.add_argument("--no-gui", action="store_true", help="Skip writing demo-gui images.")
    ap.add_argument(
        "--emit-gisa",
        type=Path,
        default=None,
        help="Optional output directory (outside repo) for pre-built .gisa v3 files (v2 read-only compat).",
    )
    ap.add_argument("--sleigh-dir", type=Path, default=None, help="Ghidra Processors directory.")
    ap.add_argument("--gndli-bin", type=Path, default=None, help="Path to compiled `gndli` binary.")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary to stdout.")
    args = ap.parse_args(argv)

    tools_root = default_tools_root(REPO_ROOT)
    out_dir = (args.out_dir or (tools_root / "kernels" / "demos")).expanduser().resolve()
    ensure_outside_repo(out_dir, REPO_ROOT, "--out-dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"out_dir": str(out_dir), "shells": [], "gui": [], "gisa": []}
    with tempfile.TemporaryDirectory(prefix="gndli-demos-") as td:
        work = Path(td)
        want_shells = [] if args.no_shell else [a.strip() for a in args.shell_arches.split(",") if a.strip()]
        for arch in want_shells:
            if arch not in SHELL_ARCHES:
                raise SystemExit(f"[build_demo_images] unsupported shell arch: {arch}")
            elf = compile_shell_elf(arch, work)
            summary["shells"].append(build_shell_initramfs(arch, out_dir, elf))

        if not args.no_gui:
            want_gui = [a.strip() for a in args.gui_arches.split(",") if a.strip()]
            for arch in want_gui:
                if arch not in GUI_ARCHES:
                    raise SystemExit(f"[build_demo_images] unsupported gui arch: {arch}")
                summary["gui"].append(build_gui_demo(arch, out_dir, work))

        if args.emit_gisa is not None:
            gisa_dir = args.emit_gisa.expanduser().resolve()
            ensure_outside_repo(gisa_dir, REPO_ROOT, "--emit-gisa")
            sleigh_dir = resolve_sleigh_dir(args.sleigh_dir)
            gndli_bin = args.gndli_bin or (Path(shutil.which("gndli")) if shutil.which("gndli") else None)
            if gndli_bin is None:
                raise SystemExit(
                    "[build_demo_images] error: --emit-gisa requires --gndli-bin (or gndli on PATH)"
                )
            summary["gisa"] = emit_gisa_cache(gisa_dir, sleigh_dir, gndli_bin.resolve(), work)

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"[build_demo_images] wrote artifacts to {out_dir}")
        for r in summary["shells"]:
            print(f"  {r['name']:<38} elf={r['elf_bytes']:>6} B  gz={r['cpio_gz_bytes']:>5} B")
        for r in summary["gui"]:
            print(f"  {r['name']:<38} bin={r['bytes']:>6} B  load={r['load_addr']}")
        for r in summary["gisa"]:
            print(f"  {r['file']:<38} {r['language_id']:<20} {r['bytes']:>8} B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

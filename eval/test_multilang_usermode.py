#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""4-arch multi-language Linux usermode parity (`P3-08`) + multi-process `fork`/`execve` suite.

Compiles and runs static `C`, `C++`, `Rust`, and `Go` binaries from `eval/corpus_varied/src/`
across `x86_64`, `aarch64`, `arm`, and `riscv64` (honestly reporting `UNAVAILABLE` for any
cross-compiler not installed on the host, never fabricating skips as passes), plus a real
4-arch `fork` + `pipe` + `execve` + `wait4` multi-process probe.

Every executed binary is verified bit-for-bit on `(exit_code, stdout)` against live native
execution (`x86_64`) or live `qemu-<arch>` (`aarch64`, `arm`, `riscv64`), and with `0` RWX
host mappings.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
VARIED_SRC = REPO_ROOT / "eval" / "corpus_varied" / "src"
VARIED_STATIC = REPO_ROOT / "eval" / "corpus_varied_out" / "static"

ARCHES: tuple[dict[str, Any], ...] = (
    {
        "arch": "x86_64",
        "cc": "gcc",
        "cxx": "g++",
        "qemu": None,
        "rust_target": "x86_64-unknown-linux-musl",
        "rust_flags": [],
        "goarch": "amd64",
        "go_env": {},
        "static_c_dir": "gcc",
    },
    {
        "arch": "aarch64",
        "cc": "aarch64-linux-gnu-gcc",
        "cxx": "aarch64-linux-gnu-g++",
        "qemu": "qemu-aarch64",
        "rust_target": "aarch64-unknown-linux-musl",
        "rust_flags": ["-C", "linker=rust-lld", "-C", "target-feature=+crt-static"],
        "goarch": "arm64",
        "go_env": {},
        "static_c_dir": "aarch64-linux-gnu-gcc",
    },
    {
        "arch": "arm",
        "cc": "arm-linux-gnueabihf-gcc",
        "cxx": "arm-linux-gnueabihf-g++",
        "qemu": "qemu-arm",
        "rust_target": "armv7-unknown-linux-musleabihf",
        "rust_flags": ["-C", "linker=rust-lld", "-C", "target-feature=+crt-static"],
        "goarch": "arm",
        "go_env": {"GOARM": "7"},
        "static_c_dir": "arm-linux-gnueabihf-gcc",
    },
    {
        "arch": "riscv64",
        "cc": "riscv64-linux-gnu-gcc",
        "cxx": "riscv64-linux-gnu-g++",
        "qemu": "qemu-riscv64",
        "rust_target": "riscv64gc-unknown-linux-musl",
        "rust_flags": ["-C", "linker=rust-lld", "-C", "target-feature=+crt-static"],
        "goarch": "riscv64",
        "go_env": {},
        "static_c_dir": "riscv64-linux-gnu-gcc",
    },
)

C_PROGS = ("v01_json_lexer", "v03_sha256")
CPP_PROGS = ("v11_cpp_vtable", "v12_cpp_templates")
RUST_PROGS = ("v13_rs_enums", "v14_rs_slices")
GO_PROGS = ("v15_go_slices", "v16_go_iface")

FORK_CHILD_C = r"""
#include <stdio.h>
int main(int argc, char **argv) {
    printf("child_exec:%d:%s\n", argc, argc > 1 ? argv[1] : "none");
    fflush(stdout);
    return 42;
}
"""

FORK_PARENT_C = r"""
#define _GNU_SOURCE
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include <fcntl.h>

static volatile int shared_var = 100;

int main(int argc, char **argv) {
    const char *helper = argc > 1 ? argv[1] : "/bin/child_helper";
    int fds[2] = {-1, -1};
    if (pipe2(fds, 0) != 0) {
        fprintf(stderr, "pipe2 failed: %d\n", errno);
        return 10;
    }
    pid_t pid = fork();
    if (pid < 0) {
        fprintf(stderr, "fork failed: %d\n", errno);
        return 11;
    }
    if (pid == 0) {
        shared_var = 999;
        close(fds[0]);
        const char msg[] = "cow_ok";
        if (write(fds[1], msg, sizeof(msg) - 1) != (ssize_t)(sizeof(msg) - 1)) {
            _exit(12);
        }
        close(fds[1]);
        char *const cargv[] = {(char *)helper, (char *)"token77", NULL};
        char *const cenvp[] = {NULL};
        execve(helper, cargv, cenvp);
        _exit(13);
    }
    close(fds[1]);
    int status = 0;
    pid_t got = waitpid(pid, &status, 0);
    if (got != pid) {
        fprintf(stderr, "waitpid failed: got=%d expect=%d errno=%d\n", (int)got, (int)pid, errno);
        return 14;
    }
    char buf[32];
    memset(buf, 0, sizeof(buf));
    ssize_t n = read(fds[0], buf, sizeof(buf) - 1);
    close(fds[0]);
    if (n <= 0) {
        fprintf(stderr, "read failed: n=%zd errno=%d\n", n, errno);
        return 15;
    }
    int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    printf("parent:var=%d:pipe=%s:child_rc=%d\n", shared_var, buf, code);
    return 0;
}
"""


@dataclass
class Probe:
    label: str
    lang: str
    arch: str
    elf: Path
    qemu: str | None
    argv: list[str]
    exec_images: list[tuple[str, Path]]
    expect_ref: bool = True


def installed_rust_targets() -> set[str]:
    if shutil.which("rustup") is None:
        return set()
    res = subprocess.run(["rustup", "target", "list", "--installed"], text=True, capture_output=True)
    if res.returncode != 0:
        return set()
    return {ln.strip() for ln in res.stdout.splitlines() if ln.strip()}


def ensure_emu_run(prebuilt: Path | None, target_dir: Path) -> Path:
    if prebuilt is not None:
        if not prebuilt.is_file():
            raise SystemExit(f"[test_multilang] error: --emu-run-bin missing: {prebuilt}")
        return prebuilt.resolve()
    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(target_dir)
    subprocess.run(
        ["cargo", "build", "--release", "--quiet", "-p", "gndli-emu", "--example", "emu_run"],
        cwd=REPO_ROOT, env=env, check=True,
    )
    out = target_dir / "release" / "examples" / "emu_run"
    if not out.is_file():
        raise SystemExit(f"[test_multilang] error: built emu_run missing: {out}")
    return out


def build_jit_runner(target_dir: Path, work: Path) -> Path:
    crate = work / "ml_jit_runner"
    (crate / "src").mkdir(parents=True, exist_ok=True)
    lock_src = REPO_ROOT / "Cargo.lock"
    if lock_src.is_file():
        shutil.copy2(lock_src, crate / "Cargo.lock")
    (crate / "Cargo.toml").write_text(
        f"""[package]
name = "gndli-ml-runner"
version = "0.1.0"
edition = "2024"
[workspace]
[dependencies]
gndli-core = {{ path = "{(REPO_ROOT / 'crates/gndli-core').as_posix()}" }}
gndli-loader = {{ path = "{(REPO_ROOT / 'crates/gndli-loader').as_posix()}" }}
gndli-sleigh = {{ path = "{(REPO_ROOT / 'crates/gndli-sleigh').as_posix()}" }}
gndli-emu = {{ path = "{(REPO_ROOT / 'crates/gndli-emu').as_posix()}" }}
gndli-jit = {{ path = "{(REPO_ROOT / 'crates/gndli-jit').as_posix()}", default-features = false, features = ["cit-runtime", "cranelift"] }}
gndli-lift = {{ path = "{(REPO_ROOT / 'crates/gndli-lift').as_posix()}" }}
serde = {{ version = "1", features = ["derive"] }}
serde_json = "1"
[patch.crates-io]
wazabin-sleigh = {{ path = "{(REPO_ROOT / 'third_party/wazabin-sleigh').as_posix()}" }}
uluru = {{ path = "{(REPO_ROOT / 'third_party/uluru-mit').as_posix()}" }}
""",
        encoding="utf-8",
    )
    (crate / "src" / "main.rs").write_text(
        r"""
use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use gndli_core::{Address, ArchId, Perms};
use gndli_emu::{
    DEFAULT_STACK_TOP, ElfAuxvInfo, EmuExit, Emulator, LinuxUserEnv, NondetSource, PagePerm,
    SoftMmu, SyscallHandler, SyscallKind,
};
use gndli_jit::{JitConfig, JitEngine, TierPolicy, check_no_rwx};
use gndli_loader::{LoadOptions, load_bytes};
use gndli_sleigh::{IsaInfo, LanguageRegistry};
use serde::Serialize;

struct Shared(Arc<Mutex<LinuxUserEnv>>);
impl SyscallHandler for Shared {
    fn handle_syscall(
        &mut self, cpu: &mut gndli_emu::CpuState, mmu: &mut SoftMmu, isa: &IsaInfo,
        addr: Address, kind: SyscallKind, nondet: Option<&mut dyn NondetSource>,
    ) -> Result<Option<i32>, EmuExit> {
        self.0.lock().map_err(|_| EmuExit::HostTrap("poisoned".into()))?
            .handle_syscall(cpu, mmu, isa, addr, kind, nondet)
    }
}

#[derive(Serialize)]
struct Out {
    exit: String,
    exit_code: Option<i32>,
    icount: u64,
    tier1_insns: u64,
    tier2_insns: u64,
    pc: String,
    stdout_hex: String,
    stderr_hex: String,
    rwx: usize,
}

fn hex(b: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(b.len() * 2);
    for &x in b { s.push(H[(x >> 4) as usize] as char); s.push(H[(x & 15) as usize] as char); }
    s
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut sleigh_dir = PathBuf::new();
    let mut cache_dir = PathBuf::new();
    let mut elf = PathBuf::new();
    let mut max_insns: u64 = 200_000_000;
    let mut guest_args: Vec<String> = Vec::new();
    let mut exec_imgs: Vec<(String, PathBuf)> = Vec::new();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--sleigh-dir" => { sleigh_dir = PathBuf::from(&args[i + 1]); i += 2; }
            "--isa-cache-dir" => { cache_dir = PathBuf::from(&args[i + 1]); i += 2; }
            "--elf" => { elf = PathBuf::from(&args[i + 1]); i += 2; }
            "--max-insns" => { max_insns = args[i + 1].parse().expect("max"); i += 2; }
            "--arg" => { guest_args.push(args[i + 1].clone()); i += 2; }
            "--exec-image" => {
                let (gp, hp) = args[i + 1].split_once('=').expect("exec-image");
                exec_imgs.push((gp.to_string(), PathBuf::from(hp)));
                i += 2;
            }
            other => panic!("unknown arg {other}"),
        }
    }
    let bytes = fs::read(&elf).expect("read elf");
    let aux = ElfAuxvInfo::parse(&bytes);
    let mut opts = LoadOptions::new().with_load_dwarf(false).with_load_dwarf_lines(false);
    if let Some(info) = aux && info.is_pie && info.min_load_vaddr == 0 {
        opts = opts.with_base_addr(0x0040_0000);
    }
    let (db, rep) = load_bytes(&bytes, &opts).expect("load elf");
    let (lang, cspec) = match rep.arch {
        ArchId::X86_64 => ("x86:LE:64:default", Some("gcc")),
        ArchId::Aarch64 => ("AARCH64:LE:64:v8A", Some("default")),
        ArchId::Arm | ArchId::Thumb => ("ARM:LE:32:v8", Some("default")),
        ArchId::Riscv64 => ("RISCV:LE:64:default", Some("gcc")),
        other => panic!("unsupported arch {other}"),
    };
    let isa = Arc::new(
        LanguageRegistry::load_or_refresh_cached(&sleigh_dir, &cache_dir, lang, cspec).expect("isa"),
    );
    let mut emu = Emulator::from_compiled_isa(isa);
    let view = db.view();
    emu.mmu_mut().load_from_program_view(&view).expect("map");
    let sp = emu.isa_info().default_space;
    let stack_size = 2 * 1024 * 1024u64;
    emu.mmu_mut().map_range(Address::new(sp, DEFAULT_STACK_TOP - stack_size), stack_size, PagePerm::RW | PagePerm::INIT).expect("stack");
    let mut max_end = 0x1000_0000u64;
    for seg in view.segments() {
        if seg.perms.intersects(Perms::RWX) && seg.range.end > max_end { max_end = seg.range.end; }
    }
    let mut linux = LinuxUserEnv::new();
    linux.set_brk_base(max_end + 0x10000);
    for (gp, hp) in exec_imgs {
        linux.register_exec_image(gp, fs::read(hp).expect("read exec img"));
    }
    let argv_owned = if guest_args.is_empty() { vec![elf.to_string_lossy().into_owned()] } else { guest_args };
    let argv_refs: Vec<&str> = argv_owned.iter().map(String::as_str).collect();
    let extra_auxv = aux.map(|info| info.to_auxv_pairs(rep.base_addr.wrapping_sub(info.min_load_vaddr))).unwrap_or_default();
    let entry = rep.entry_points.first().map(|a| a.offset).unwrap_or(rep.base_addr);
    let isa_info = emu.isa_info().clone();
    let mut cpu = emu.cpu().clone();
    linux.setup_initial_stack(&mut cpu, emu.mmu_mut(), &isa_info, DEFAULT_STACK_TOP - 0x1000, &argv_refs, &[], &extra_auxv).expect("stk");
    *emu.cpu_mut() = cpu;
    let (norm, bctx, _) = gndli_lift::normalize_arm_interwork(emu.isa_info(), Address::new(sp, entry), emu.context());
    let (mut ectx, _, _) = gndli_lift::apply_context_paints(&view, norm, bctx);
    if matches!(rep.arch, ArchId::Thumb) || (matches!(rep.arch, ArchId::Arm) && (entry & 1) != 0) {
        let (m, v) = gndli_lift::tmode_mask_and_value(emu.isa_info(), true);
        ectx = ectx.apply_commit(m, v);
    }
    emu.set_context(ectx);
    emu.set_pc(norm);
    let shared = Arc::new(Mutex::new(linux));
    emu.set_syscall_handler(Some(Box::new(Shared(Arc::clone(&shared)))));

    let mut cfg = JitConfig::default();
    cfg.enable_t1 = matches!(rep.arch, ArchId::X86_64);
    cfg.enable_t2 = true;
    cfg.policy = TierPolicy::Deterministic {
        t1_threshold: if cfg.enable_t1 { 8 } else { u64::MAX },
        t2_threshold: if cfg.enable_t1 { 64 } else { 16 },
    };
    let mut eng = JitEngine::new(cfg).expect("jit");
    let ex = eng.run(&mut emu, max_insns).expect("run");
    let st = *eng.stats();
    let rwx = eng.check_no_rwx().len() + check_no_rwx().len();
    let g = shared.lock().expect("lock");
    let ec = match ex { EmuExit::SyscallExit(c) => Some(c), _ => None };
    println!("{}", serde_json::to_string(&Out {
        exit: format!("{ex}"),
        exit_code: ec,
        icount: emu.icount(),
        tier1_insns: st.tier1_insns,
        tier2_insns: st.tier2_insns,
        pc: format!("{:#x}", emu.pc().offset),
        stdout_hex: hex(g.stdout()),
        stderr_hex: hex(g.stderr()),
        rwx,
    }).expect("json"));
}
""",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(target_dir)
    build_cmd = ["cargo", "build", "--release", "--quiet", "--manifest-path", str(crate / "Cargo.toml")]
    if lock_src.is_file():
        build_cmd.insert(3, "--offline")
    subprocess.run(build_cmd, env=env, check=True)
    return target_dir / "release" / "gndli-ml-runner"


def compile_matrix(
    work: Path, arches_filter: set[str], langs_filter: set[str]
) -> tuple[list[Probe], list[dict[str, str]], list[dict[str, str]]]:
    probes: list[Probe] = []
    unavailable: list[dict[str, str]] = []
    compile_failures: list[dict[str, str]] = []
    rs_targets = installed_rust_targets()
    has_rustc = shutil.which("rustc") is not None
    has_go = shutil.which("go") is not None

    for spec in ARCHES:
        arch = str(spec["arch"])
        if arch not in arches_filter:
            continue
        qemu = spec["qemu"]
        if qemu and shutil.which(str(qemu)) is None:
            unavailable.append({"lang": "all", "arch": arch, "reason": f"missing {qemu}"})
            continue
        adir = work / arch
        adir.mkdir(parents=True, exist_ok=True)

        if "c" in langs_filter:
            cc = shutil.which(str(spec["cc"]))
            for prog in C_PROGS:
                prebuilt = VARIED_STATIC / str(spec["static_c_dir"]) / f"{prog}.elf"
                if prebuilt.is_file():
                    probes.append(Probe(f"c:{arch}:{prog}", "c", arch, prebuilt, qemu, [], []))
                elif cc:
                    out = adir / f"{prog}.elf"
                    subprocess.run([cc, "-static", "-O2", "-std=c11", str(VARIED_SRC / f"{prog}.c"), "-o", str(out)], check=True)
                    probes.append(Probe(f"c:{arch}:{prog}", "c", arch, out, qemu, [], []))
                else:
                    unavailable.append({"lang": "c", "arch": arch, "reason": f"missing {spec['cc']}"})
                    break

        if "cpp" in langs_filter:
            cxx = shutil.which(str(spec["cxx"]))
            if not cxx:
                unavailable.append({"lang": "cpp", "arch": arch, "reason": f"missing {spec['cxx']}"})
            else:
                for prog in CPP_PROGS:
                    out = adir / f"{prog}.elf"
                    res = subprocess.run(
                        [cxx, "-static", "-O2", "-std=c++17", str(VARIED_SRC / f"{prog}.cpp"), "-o", str(out)],
                        capture_output=True, text=True,
                    )
                    if res.returncode != 0:
                        tail = res.stderr.strip().splitlines()[-1] if res.stderr.strip() else "err"
                        compile_failures.append({"lang": "cpp", "arch": arch, "prog": prog, "reason": f"{spec['cxx']} static link failed: {tail}"})
                        break
                    probes.append(Probe(f"cpp:{arch}:{prog}", "cpp", arch, out, qemu, [], []))

        if "rust" in langs_filter:
            rt = str(spec["rust_target"])
            if not has_rustc or rt not in rs_targets:
                unavailable.append({"lang": "rust", "arch": arch, "reason": f"missing rust target {rt}"})
            else:
                for prog in RUST_PROGS:
                    out = adir / f"{prog}.elf"
                    res = subprocess.run(
                        ["rustc", "-O", "--target", rt, *list(spec["rust_flags"]), str(VARIED_SRC / f"{prog}.rs"), "-o", str(out)],
                        capture_output=True, text=True,
                    )
                    if res.returncode != 0:
                        tail = res.stderr.strip().splitlines()[-1] if res.stderr.strip() else "err"
                        compile_failures.append({"lang": "rust", "arch": arch, "prog": prog, "reason": f"rustc {rt} failed: {tail}"})
                        break
                    probes.append(Probe(f"rust:{arch}:{prog}", "rust", arch, out, qemu, [], []))

        if "go" in langs_filter:
            if not has_go:
                unavailable.append({"lang": "go", "arch": arch, "reason": "missing go"})
            else:
                genv = {**os.environ, "CGO_ENABLED": "0", "GOOS": "linux", "GOARCH": str(spec["goarch"]), **dict(spec["go_env"])}
                for prog in GO_PROGS:
                    out = adir / f"{prog}.elf"
                    res = subprocess.run(
                        ["go", "build", "-o", str(out), str(VARIED_SRC / f"{prog}.go")],
                        env=genv, capture_output=True, text=True,
                    )
                    if res.returncode != 0:
                        tail = res.stderr.strip().splitlines()[-1] if res.stderr.strip() else "err"
                        compile_failures.append({"lang": "go", "arch": arch, "prog": prog, "reason": f"go build {spec['goarch']} failed: {tail}"})
                        break
                    probes.append(Probe(f"go:{arch}:{prog}", "go", arch, out, qemu, [], []))

        if "fork" in langs_filter:
            cc = shutil.which(str(spec["cc"]))
            if not cc:
                unavailable.append({"lang": "fork", "arch": arch, "reason": f"missing {spec['cc']}"})
            else:
                child_c = adir / "child_helper.c"
                parent_c = adir / "fork_parent.c"
                child_elf = adir / "child_helper.elf"
                parent_elf = adir / "fork_parent.elf"
                child_c.write_text(FORK_CHILD_C, encoding="utf-8")
                parent_c.write_text(FORK_PARENT_C, encoding="utf-8")
                subprocess.run([cc, "-static", "-O2", str(child_c), "-o", str(child_elf)], check=True)
                subprocess.run([cc, "-static", "-O2", str(parent_c), "-o", str(parent_elf)], check=True)
                probes.append(
                    Probe(
                        f"fork:{arch}:fork_exec_pipe",
                        "fork",
                        arch,
                        parent_elf,
                        qemu,
                        ["fork_parent", str(child_elf)],
                        [(str(child_elf), child_elf)],
                    )
                )

    return probes, unavailable, compile_failures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sleigh-dir", type=Path, default=None)
    ap.add_argument("--isa-cache-dir", type=Path, default=None)
    ap.add_argument("--target-dir", type=Path, default=None)
    ap.add_argument("--emu-run-bin", type=Path, default=None)
    ap.add_argument("--jit", action="store_true", help="Run via JitEngine instead of Tier-0 emu_run.")
    ap.add_argument("--strict", action="store_true", help="Fail if any toolchain is unavailable or any compilation fails.")
    ap.add_argument("--arches", default="x86_64,aarch64,arm,riscv64")
    ap.add_argument("--langs", default="c,cpp,rust,go,fork")
    ap.add_argument("--max-insns", type=int, default=200_000_000)
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    sleigh_raw = (
        str(args.sleigh_dir)
        if args.sleigh_dir
        else (
            os.environ.get("GONDELI_SLEIGH_DIR", "").strip()
            or os.environ.get("GONDELI_GHIDRA_SLA_DIR", "").strip()
        )
    )
    if not sleigh_raw or not Path(sleigh_raw).is_dir():
        raise SystemExit("[test_multilang] error: set --sleigh-dir or $GONDELI_SLEIGH_DIR (fail-closed)")
    sleigh_dir = Path(sleigh_raw).resolve()
    arches_filter = {a.strip() for a in args.arches.split(",") if a.strip()}
    langs_filter = {l.strip() for l in args.langs.split(",") if l.strip()}
    target_dir = args.target_dir or Path(os.environ.get("CARGO_TARGET_DIR", str(REPO_ROOT / "target")))

    with tempfile.TemporaryDirectory(prefix="gndli-multilang-", dir="/tmp") as td:
        work = Path(td)
        cache_dir = args.isa_cache_dir.resolve() if args.isa_cache_dir else (work / "isa_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        runner = build_jit_runner(target_dir, work) if args.jit else ensure_emu_run(args.emu_run_bin, target_dir)
        probes, unavailable, compile_failures = compile_matrix(work, arches_filter, langs_filter)
        if not probes:
            raise SystemExit("[test_multilang] error: zero probes compiled")

        rows: list[dict[str, Any]] = []
        passed = 0
        for pr in probes:
            ref_cmd = ([pr.qemu, str(pr.elf)] if pr.qemu else [str(pr.elf)]) + pr.argv[1:]
            if pr.lang == "fork" and pr.qemu:
                # Without binfmt_misc, qemu-<arch> cannot intercept cross-arch `execve` to the
                # helper ELF; verify parent `fork`+`pipe` and child helper separately under QEMU
                # and compare Gondeli's combined output bit-for-bit against the composed oracle.
                child_ref = subprocess.run([pr.qemu, str(pr.exec_images[0][1]), "token77"], capture_output=True, timeout=30)
                parent_ref = subprocess.run(ref_cmd, capture_output=True, timeout=30)
                parent_ok = parent_ref.returncode == 0 and b"parent:var=100:pipe=cow_ok:" in parent_ref.stdout
                child_ok = child_ref.returncode == 42 and child_ref.stdout == b"child_exec:2:token77\n"
                expected_out = child_ref.stdout + b"parent:var=100:pipe=cow_ok:child_rc=42\n"
                expected_rc = 0 if (parent_ok and child_ok) else -1
                ref_stdout = expected_out
                ref_rc = expected_rc
            else:
                ref = subprocess.run(ref_cmd, capture_output=True, timeout=30)
                ref_stdout = ref.stdout
                ref_rc = ref.returncode
            gcmd = [
                str(runner), "--sleigh-dir", str(sleigh_dir), "--isa-cache-dir", str(cache_dir),
                "--max-insns", str(args.max_insns), "--elf", str(pr.elf),
            ]
            for a in pr.argv:
                gcmd.extend(["--arg", a])
            for gp, hp in pr.exec_images:
                gcmd.extend(["--exec-image", f"{gp}={hp}"])
            try:
                gres = subprocess.run(gcmd, capture_output=True, text=True, timeout=args.timeout)
                if gres.returncode != 0:
                    data: dict[str, Any] = {"exit": f"runner_rc({gres.returncode})", "stderr": gres.stderr.strip()[-300:]}
                else:
                    data = json.loads(gres.stdout)
            except subprocess.TimeoutExpired:
                data = {"exit": f"timeout({args.timeout}s)"}
            emu_out = bytes.fromhex(str(data.get("stdout_hex", ""))) if data.get("stdout_hex") else b""
            emu_rc = data.get("exit_code")
            rwx = int(data.get("rwx", 0))
            t2_insns = int(data.get("tier2_insns", 0))
            jit_ok = (not args.jit) or (t2_insns > 0)
            ok = ref_rc == emu_rc == 0 and emu_out == ref_stdout and rwx == 0 and jit_ok
            t2_note = f" t2={t2_insns}" if args.jit else ""
            if ok:
                passed += 1
                print(f"PASS {pr.label:<30} icount={data.get('icount', 0):>10}{t2_note} out={len(emu_out)}B rwx={rwx}")
            else:
                gerr = ""
                if data.get("stderr_hex"):
                    gerr = f" stderr={bytes.fromhex(str(data['stderr_hex'])).decode('utf-8', 'replace')[:160]!r}"
                elif data.get("stderr"):
                    gerr = f" rerr={str(data['stderr'])[:160]!r}"
                if args.jit and not jit_ok:
                    gerr += " (expected tier2_insns > 0 under --jit)"
                print(
                    f"FAIL {pr.label:<30} ref_rc={ref_rc} emu_rc={emu_rc} "
                    f"exit={data.get('exit')!r} pc={data.get('pc', '?')} "
                    f"icount={data.get('icount', 0)}{t2_note} out_match={emu_out == ref_stdout} rwx={rwx}{gerr}"
                )
            rows.append({
                "label": pr.label, "lang": pr.lang, "arch": pr.arch, "ok": ok,
                "ref_rc": ref_rc, "emu_rc": emu_rc, "exit": data.get("exit"),
                "icount": data.get("icount", 0), "tier2_insns": t2_insns,
                "out_match": emu_out == ref_stdout, "rwx": rwx,
            })

        if unavailable:
            print("\nUnavailable toolchains (honestly skipped, not counted as passed):")
            for u in unavailable:
                print(f"  UNAVAILABLE {u['lang']}:{u['arch']} ({u['reason']})")
        if compile_failures:
            print("\nCompile failures:")
            for cf in compile_failures:
                print(f"  COMPILE_FAIL {cf['lang']}:{cf['arch']}:{cf['prog']} ({cf['reason']})")
        print(
            f"\n[test_multilang] {passed}/{len(rows)} PASS "
            f"(unavailable={len(unavailable)}, compile_failures={len(compile_failures)})"
        )
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(
                    {
                        "passed": passed,
                        "total": len(rows),
                        "unavailable": unavailable,
                        "compile_failures": compile_failures,
                        "rows": rows,
                    },
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
        strict_ok = (not args.strict) or (not unavailable and not compile_failures)
        return 0 if (passed == len(rows) and strict_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())

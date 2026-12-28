#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Live-QEMU T8.2 multi-arch benchmark (cold-start, steady-state, SMC).

ALWAYS executes live `qemu-<arch>` alongside Gondeli for every target — never reads
a stale cached QEMU baseline — verifies bit-exact stdout against live QEMU, checks for
zero RWX host mappings, and reports per-target wall ms, MIPS, and live geomean ratios
(`gondeli_ms / qemu_ms`; `< 1.0x` beats QEMU).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

CRT_COMMON = r"""
#include <stdint.h>
#include <stddef.h>
static void print_hex64(uint64_t v) {
    static const char h[] = "0123456789abcdef";
    char b[16];
    for (int i = 15; i >= 0; --i) { b[i] = h[v & 0xf]; v >>= 4; }
    sys_write(1, b, 16);
}
static void print_str(const char *s) {
    size_t n = 0; while (s[n]) n++;
    sys_write(1, s, n);
}
static inline uint32_t opaque_u32(uint32_t v) { volatile uint32_t x = v; return x; }
int app_main(void);
static void __attribute__((noreturn, noinline, used)) crt_entry(void) { sys_exit(app_main()); }
"""

ARCH_CRT: dict[str, str] = {
    "x86_64": r"""
static inline long sys_write(int fd, const void *buf, unsigned long len) {
    long ret;
    __asm__ volatile("syscall" : "=a"(ret) : "a"(1), "D"(fd), "S"(buf), "d"(len) : "rcx", "r11", "memory");
    return ret;
}
static inline void __attribute__((noreturn)) sys_exit(int code) {
    __asm__ volatile("syscall" : : "a"(231), "D"(code) : "rcx", "r11", "memory");
    __builtin_unreachable();
}
""" + CRT_COMMON + r"""
__asm__(".global _start\n_start:\n  xor %rbp, %rbp\n  and $-16, %rsp\n  call crt_entry\n");
""",
    "aarch64": r"""
static inline long sys_write(int fd, const void *buf, unsigned long len) {
    register long x0 __asm__("x0") = fd;
    register long x1 __asm__("x1") = (long)buf;
    register long x2 __asm__("x2") = (long)len;
    register long x8 __asm__("x8") = 64;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x8) : "memory");
    return x0;
}
static inline void __attribute__((noreturn)) sys_exit(int code) {
    register long x0 __asm__("x0") = code;
    register long x8 __asm__("x8") = 94;
    __asm__ volatile("svc #0" : : "r"(x0), "r"(x8) : "memory");
    __builtin_unreachable();
}
""" + CRT_COMMON + r"""
__asm__(".global _start\n_start:\n  mov x29, #0\n  mov x30, #0\n  bl crt_entry\n");
""",
    "arm": r"""
static inline long sys_write(int fd, const void *buf, unsigned long len) {
    register long r0 __asm__("r0") = fd;
    register long r1 __asm__("r1") = (long)buf;
    register long r2 __asm__("r2") = (long)len;
    register long r7 __asm__("r7") = 4;
    __asm__ volatile("svc #0" : "+r"(r0) : "r"(r1), "r"(r2), "r"(r7) : "memory");
    return r0;
}
static inline void __attribute__((noreturn)) sys_exit(int code) {
    register long r0 __asm__("r0") = code;
    register long r7 __asm__("r7") = 248;
    __asm__ volatile("svc #0" : : "r"(r0), "r"(r7) : "memory");
    __builtin_unreachable();
}
""" + CRT_COMMON + r"""
__asm__(".global _start\n_start:\n  bic sp, sp, #7\n  bl crt_entry\n");
""",
    "riscv64": r"""
static inline long sys_write(int fd, const void *buf, unsigned long len) {
    register long a0 __asm__("a0") = fd;
    register long a1 __asm__("a1") = (long)buf;
    register long a2 __asm__("a2") = (long)len;
    register long a7 __asm__("a7") = 64;
    __asm__ volatile("ecall" : "+r"(a0) : "r"(a1), "r"(a2), "r"(a7) : "memory");
    return a0;
}
static inline void __attribute__((noreturn)) sys_exit(int code) {
    register long a0 __asm__("a0") = code;
    register long a7 __asm__("a7") = 94;
    __asm__ volatile("ecall" : : "r"(a0), "r"(a7) : "memory");
    __builtin_unreachable();
}
""" + CRT_COMMON + r"""
__asm__(".global _start\n_start:\n  andi sp, sp, -16\n  call crt_entry\n");
""",
}

SMC_SNIPPETS: dict[str, str] = {
    "x86_64": r"""
/* mov eax, imm32; ret */
static uint8_t __attribute__((section(".smc,\"awx\",@progbits #"), aligned(16))) smc_fn[8] = {
    0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3, 0x90, 0x90
};
int app_main(void) {
    uint32_t (*fn)(void) = (uint32_t (*)(void))(void *)smc_fn;
    uint64_t acc = 0;
    uint32_t n = opaque_u32(ITERS_PLACEHOLDERu);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t v = i * 3u + 1u;
        smc_fn[1] = (uint8_t)(v & 0xffu);
        smc_fn[2] = (uint8_t)((v >> 8) & 0xffu);
        acc += fn();
    }
    print_str("smc:"); print_hex64(acc); print_str("\n"); return 0;
}
""",
    "riscv64": r"""
/* uncompressed: addi a0, zero, imm; jalr zero, ra, 0 */
__asm__(".section .smc,\"awx\",@progbits\n.align 4\n.option push\n.option norvc\n.global smc_fn\nsmc_fn:\n  addi a0, zero, 1\n  jalr zero, ra, 0\n.option pop\n.text\n");
extern uint32_t smc_fn[2];
int app_main(void) {
    uint32_t (*fn)(void) = (uint32_t (*)(void))(void *)smc_fn;
    uint64_t acc = 0;
    uint32_t n = opaque_u32(ITERS_PLACEHOLDERu);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t imm = (i & 0x3ffu);
        smc_fn[0] = (imm << 20) | (10u << 7) | 0x13u;
        __asm__ volatile("fence.i" ::: "memory");
        acc += fn();
    }
    print_str("smc:"); print_hex64(acc); print_str("\n"); return 0;
}
""",
    "aarch64": r"""
__asm__(".section .smc,\"awx\",@progbits\n.align 4\n.global smc_fn\nsmc_fn:\n  mov w0, #1\n  ret\n.text\n");
extern uint32_t smc_fn[2];
int app_main(void) {
    uint32_t (*fn)(void) = (uint32_t (*)(void))(void *)smc_fn;
    uint64_t acc = 0;
    uint32_t n = opaque_u32(ITERS_PLACEHOLDERu);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t imm = (i & 0x3ffu);
        smc_fn[0] = 0x52800000u | (imm << 5);
        __asm__ volatile("ic ivau, %0\n dsb ish\n isb\n" :: "r"(smc_fn) : "memory");
        acc += fn();
    }
    print_str("smc:"); print_hex64(acc); print_str("\n"); return 0;
}
""",
    "arm": r"""
__asm__(".section .smc,\"awx\",%progbits\n.align 4\n.arm\n.global smc_fn\nsmc_fn:\n  mov r0, #1\n  bx lr\n.text\n");
extern uint32_t smc_fn[2];
int app_main(void) {
    uint32_t (*fn)(void) = (uint32_t (*)(void))(void *)smc_fn;
    uint64_t acc = 0;
    uint32_t n = opaque_u32(ITERS_PLACEHOLDERu);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t imm = (i & 0xffu);
        smc_fn[0] = 0xe3a00000u | imm;
        register long r0 __asm__("r0") = (long)smc_fn;
        register long r1 __asm__("r1") = (long)(smc_fn + 2);
        register long r2 __asm__("r2") = 0;
        register long r7 __asm__("r7") = 0x0f0002;
        __asm__ volatile("svc #0" : "+r"(r0) : "r"(r1), "r"(r2), "r"(r7) : "memory");
        acc += fn();
    }
    print_str("smc:"); print_hex64(acc); print_str("\n"); return 0;
}
""",
}

WORKLOADS: dict[str, str] = {
    "cold_noop": r"""
int app_main(void) {{
    uint64_t acc = 0;
    for (uint32_t i = 0; i < opaque_u32({iters}u); ++i) acc += i ^ 0x5a5au;
    print_str("cold:"); print_hex64(acc); print_str("\n"); return 0;
}}
""",
    "steady_fib": r"""
static uint64_t __attribute__((noinline)) fib(uint32_t n) {{
    uint64_t a = 1, b = 2, acc = 0;
    for (uint32_t i = 0; i < n; ++i) {{ uint64_t c = a + b; a = b; b = c; acc ^= c; }}
    return acc;
}}
int app_main(void) {{
    print_str("fib:"); print_hex64(fib(opaque_u32({iters}u))); print_str("\n"); return 0;
}}
""",
    "steady_crc32": r"""
static uint32_t __attribute__((noinline)) crc32(const uint8_t *buf, uint32_t len, uint32_t reps) {{
    uint32_t crc = 0xffffffffu;
    for (uint32_t r = 0; r < reps; ++r)
        for (uint32_t i = 0; i < len; ++i) {{
            crc ^= buf[i];
            for (int b = 0; b < 8; ++b) crc = (crc >> 1) ^ (0xedb88320u & -(crc & 1u));
        }}
    return ~crc;
}}
int app_main(void) {{
    uint8_t buf[128];
    for (uint32_t i = 0; i < 128; ++i) buf[i] = (uint8_t)(i * 29u + 7u);
    print_str("crc:"); print_hex64(crc32(buf, 128, opaque_u32({iters}u))); print_str("\n"); return 0;
}}
""",
    "steady_tea": r"""
static uint64_t __attribute__((noinline)) tea(uint32_t blocks) {{
    uint32_t v0 = 0x12345678u, v1 = 0x9abcdef0u;
    for (uint32_t b = 0; b < blocks; ++b) {{
        uint32_t s = 0;
        for (int i = 0; i < 32; ++i) {{
            s += 0x9e3779b9u;
            v0 += ((v1 << 4) + 0xa56babcd) ^ (v1 + s) ^ ((v1 >> 5) + 0x11223344);
            v1 += ((v0 << 4) + 0x55667788) ^ (v0 + s) ^ ((v0 >> 5) + 0xabcdef01);
        }}
    }}
    return ((uint64_t)v0 << 32) | v1;
}}
int app_main(void) {{
    print_str("tea:"); print_hex64(tea(opaque_u32({iters}u))); print_str("\n"); return 0;
}}
""",
}

ARCH_SPEC: dict[str, dict[str, Any]] = {
    "x86_64": {
        "cc": "gcc",
        "cflags": ["-no-pie"],
        "qemu": "qemu-x86_64",
        "lang": "x86:LE:64:default",
        "cspec": "gcc",
        "use_t1": True,
        "iters": {"cold_noop": 2_000, "steady_fib": 20_000_000, "steady_crc32": 10_000, "steady_tea": 800_000, "smc_patch": 500},
    },
    "aarch64": {
        "cc": "aarch64-linux-gnu-gcc",
        "cflags": ["-no-pie"],
        "qemu": "qemu-aarch64",
        "lang": "AARCH64:LE:64:v8A",
        "cspec": "default",
        "use_t1": False,
        "iters": {"cold_noop": 2_000, "steady_fib": 8_000_000, "steady_crc32": 4_000, "steady_tea": 300_000, "smc_patch": 200},
    },
    "arm": {
        "cc": "arm-linux-gnueabihf-gcc",
        "cflags": ["-no-pie", "-marm"],
        "qemu": "qemu-arm",
        "lang": "ARM:LE:32:v7",
        "cspec": "default",
        "use_t1": False,
        "iters": {"cold_noop": 2_000, "steady_fib": 8_000_000, "steady_crc32": 4_000, "steady_tea": 300_000, "smc_patch": 200},
    },
    "riscv64": {
        "cc": "riscv64-linux-gnu-gcc",
        "cflags": ["-no-pie"],
        "qemu": "qemu-riscv64",
        "lang": "RISCV:LE:64:default",
        "cspec": "gcc",
        "use_t1": False,
        "iters": {"cold_noop": 2_000, "steady_fib": 8_000_000, "steady_crc32": 4_000, "steady_tea": 300_000, "smc_patch": 200},
    },
}

RUST_RUNNER = r"""
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use gndli_core::{Address, Perms};
use gndli_emu::{
    DEFAULT_STACK_TOP, EmuExit, Emulator, LinuxUserEnv, NondetSource, PagePerm, SoftMmu,
    SyscallHandler, SyscallKind,
};
use gndli_jit::{JitConfig, JitEngine, TierPolicy, check_no_rwx};
use gndli_loader::{LoadOptions, load_bytes};
use gndli_sleigh::{CompiledIsa, IsaInfo, LanguageRegistry};
use serde::Serialize;

const EXPECTED_EXIT_STATUS: &str = "syscall exit (0)";

struct SharedEnv(Arc<Mutex<LinuxUserEnv>>);
impl SyscallHandler for SharedEnv {
    fn handle_syscall(
        &mut self, cpu: &mut gndli_emu::CpuState, mmu: &mut SoftMmu, isa: &IsaInfo,
        addr: Address, kind: SyscallKind, nondet: Option<&mut dyn NondetSource>,
    ) -> Result<Option<i32>, EmuExit> {
        self.0.lock().map_err(|_| EmuExit::HostTrap("poisoned".into()))?
            .handle_syscall(cpu, mmu, isa, addr, kind, nondet)
    }
}

#[derive(Serialize)]
struct TargetOut {
    name: String,
    backend: String,
    unique_base: u64,
    insns: u64,
    elapsed_ms: f64,
    mips: f64,
    exit: String,
    stdout: String,
    rwx: usize,
}

fn load_isa(sleigh_dir: &Path, cache_dir: &Path, lang: &str, cspec: &str) -> Arc<CompiledIsa> {
    Arc::new(
        LanguageRegistry::load_or_refresh_cached(sleigh_dir, cache_dir, lang, Some(cspec))
            .expect("load isa"),
    )
}

fn run_elf(bytes: &[u8], isa: Arc<CompiledIsa>, use_t1: bool) -> (u64, f64, String, String, usize) {
    let (db, rep) = load_bytes(bytes, &LoadOptions::new().with_load_dwarf(false).with_load_dwarf_lines(false)).expect("load");
    let is_32 = isa.info().addr_bits <= 32;
    let stack_top = if is_32 { 0xbf80_0000u64 } else { DEFAULT_STACK_TOP };
    let mut emu = Emulator::from_compiled_isa(isa);
    let view = db.view();
    emu.mmu_mut().load_from_program_view(&view).expect("map");
    let sp = emu.isa_info().default_space;
    emu.mmu_mut().map_range(Address::new(sp, stack_top - 2 * 1024 * 1024), 2 * 1024 * 1024, PagePerm::RW | PagePerm::INIT).expect("stack");
    let mut max_end = if is_32 { 0x0100_0000u64 } else { 0x1000_0000u64 };
    for seg in view.segments() {
        if seg.perms.intersects(Perms::RWX) && seg.range.end > max_end { max_end = seg.range.end; }
    }
    let mut linux = LinuxUserEnv::new();
    linux.set_brk_base(max_end + 0x10000);
    let info = emu.isa_info().clone();
    let mut cpu = emu.cpu().clone();
    linux.setup_initial_stack(&mut cpu, emu.mmu_mut(), &info, stack_top - 0x1000, &["t82"], &[], &[]).expect("stack");
    *emu.cpu_mut() = cpu;
    let entry = rep.entry_points.first().map(|a| a.offset).unwrap_or(rep.base_addr);
    emu.set_pc(Address::new(sp, entry));
    let shared = Arc::new(Mutex::new(linux));
    emu.set_syscall_handler(Some(Box::new(SharedEnv(Arc::clone(&shared)))));

    let mut cfg = JitConfig::default();
    cfg.enable_t1 = use_t1;
    cfg.enable_t2 = true;
    cfg.enable_chaining = true;
    cfg.arena_bytes = 32 * 1024 * 1024;
    cfg.slab_bytes = 256 * 1024;
    cfg.policy = TierPolicy::Deterministic {
        t1_threshold: if use_t1 { 0 } else { u64::MAX },
        t2_threshold: if use_t1 { 32 } else { 0 },
    };
    let mut eng = JitEngine::new(cfg).expect("jit");
    let t0 = Instant::now();
    let ex = eng.run(&mut emu, 5_000_000_000).expect("run");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ic = emu.icount();
    let out = String::from_utf8_lossy(shared.lock().expect("lock").stdout()).trim().to_string();
    let rwx = eng.check_no_rwx().len() + check_no_rwx().len();
    (ic, ms, format!("{ex}"), out, rwx)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let sleigh_dir = PathBuf::from(&args[1]);
    let cache_dir = PathBuf::from(&args[2]);
    let lang = &args[3];
    let cspec = &args[4];
    let use_t1 = args[5] == "1";
    let runs: usize = args[6].parse().expect("runs");
    let out_json = PathBuf::from(&args[7]);
    let isa = load_isa(&sleigh_dir, &cache_dir, lang, cspec);
    let backend = isa.backend_tag().to_string();
    let unique_base = isa.info().unique_base;
    let mut results = Vec::new();
    for ep in &args[8..] {
        let p = PathBuf::from(ep);
        let name = p.file_stem().expect("stem").to_string_lossy().into_owned();
        let bytes = fs::read(&p).expect("read");
        let mut samples = Vec::with_capacity(runs);
        let (mut last_ic, mut last_ex, mut last_out, mut rwx) = (0u64, String::new(), String::new(), 0usize);
        let mut failed_exit: Option<String> = None;
        let mut first_out: Option<String> = None;
        for _ in 0..runs {
            let (ic, ms, ex, out, rw) = run_elf(&bytes, Arc::clone(&isa), use_t1);
            samples.push(ms);
            last_ic = ic;
            if ex != EXPECTED_EXIT_STATUS && failed_exit.is_none() {
                failed_exit = Some(ex.clone());
            }
            match &first_out {
                None => first_out = Some(out.clone()),
                Some(prev) if *prev != out && failed_exit.is_none() => {
                    failed_exit = Some("nondeterministic stdout across runs".to_string());
                }
                Some(_) => {}
            }
            last_ex = ex;
            last_out = out;
            rwx = rwx.max(rw);
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        let med = samples[samples.len() / 2];
        let mips = if med > 0.0 { (last_ic as f64) / (med / 1000.0) / 1e6 } else { 0.0 };
        results.push(TargetOut {
            name,
            backend: backend.clone(),
            unique_base,
            insns: last_ic,
            elapsed_ms: med,
            mips,
            exit: failed_exit.unwrap_or(last_ex),
            stdout: last_out,
            rwx,
        });
    }
    fs::write(out_json, serde_json::to_string_pretty(&results).expect("json")).expect("write");
}
"""


EXPECTED_EXIT_STATUS = "syscall exit (0)"


def is_row_ok(row: dict[str, Any], expected_stdout: str) -> bool:
    """Return True only when stdout matches, zero RWX mappings exist, and exit is status 0."""
    return (
        row["stdout"] == expected_stdout
        and int(row["rwx"]) == 0
        and row["exit"] == EXPECTED_EXIT_STATUS
    )


def format_row_status(row: dict[str, Any], expected_stdout: str) -> str:
    """Return 'OK' or a diagnostic 'FAIL (...)' listing every failed check."""
    reasons: list[str] = []
    if row["exit"] != EXPECTED_EXIT_STATUS:
        reasons.append(f"exit={row['exit']}")
    if row["stdout"] != expected_stdout:
        reasons.append(f"stdout={row['stdout']!r} expected={expected_stdout!r}")
    if int(row["rwx"]) != 0:
        reasons.append(f"rwx={int(row['rwx'])}")
    return "OK" if not reasons else f"FAIL ({'; '.join(reasons)})"


def resolve_sleigh_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        if explicit.is_dir():
            return explicit.resolve()
        raise SystemExit(f"[t82_bench] error: --sleigh-dir does not exist: {explicit}")
    val = os.environ.get("GONDELI_SLEIGH_DIR", "").strip()
    if not val:
        raise SystemExit("[t82_bench] error: set --sleigh-dir or $GONDELI_SLEIGH_DIR (fail-closed)")
    cand = Path(val)
    if not cand.is_dir():
        raise SystemExit(f"[t82_bench] error: $GONDELI_SLEIGH_DIR does not exist: {cand}")
    return cand.resolve()


def geomean(vals: list[float]) -> float | None:
    pos = [v for v in vals if v > 0.0]
    return math.exp(sum(math.log(v) for v in pos) / len(pos)) if pos else None


def time_qemu(qemu_bin: str, elf: Path, runs: int) -> tuple[float, int, str]:
    times: list[float] = []
    rc = 0
    out = ""
    for _ in range(runs):
        t0 = time.perf_counter()
        proc = subprocess.run([qemu_bin, str(elf)], capture_output=True, text=True, check=False, timeout=120)
        times.append((time.perf_counter() - t0) * 1000.0)
        rc = proc.returncode
        out = proc.stdout.strip()
    return statistics.median(times), rc, out


def build_runner(repo: Path, td: Path, target_dir: Path) -> Path:
    crate_dir = td / "t82_runner"
    (crate_dir / "src").mkdir(parents=True, exist_ok=True)
    (crate_dir / "Cargo.toml").write_text(
        f"""[package]
name = "gndli-t82-runner"
version = "0.1.0"
edition = "2024"
[workspace]
[dependencies]
gndli-core = {{ path = "{(repo / 'crates/gndli-core').as_posix()}" }}
gndli-loader = {{ path = "{(repo / 'crates/gndli-loader').as_posix()}" }}
gndli-sleigh = {{ path = "{(repo / 'crates/gndli-sleigh').as_posix()}" }}
gndli-emu = {{ path = "{(repo / 'crates/gndli-emu').as_posix()}" }}
gndli-jit = {{ path = "{(repo / 'crates/gndli-jit').as_posix()}", default-features = false, features = ["cit-runtime", "cranelift"] }}
serde = {{ version = "1", features = ["derive"] }}
serde_json = "1"
[patch.crates-io]
wazabin-sleigh = {{ path = "{(repo / 'third_party/wazabin-sleigh').as_posix()}" }}
""",
        encoding="utf-8",
    )
    (crate_dir / "src" / "main.rs").write_text(RUST_RUNNER, encoding="utf-8")
    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(target_dir)
    subprocess.run(
        ["cargo", "build", "--release", "--quiet", "--manifest-path", str(crate_dir / "Cargo.toml")],
        env=env,
        check=True,
    )
    return target_dir / "release" / "gndli-t82-runner"


def main(argv: list[str] | None = None) -> int:
    repo = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="Live-QEMU T8.2 multi-arch benchmark (never uses cached QEMU baselines).")
    p.add_argument("--sleigh-dir", type=Path, default=None)
    p.add_argument("--isa-cache-dir", type=Path, default=None)
    p.add_argument("--target-dir", type=Path, default=None)
    p.add_argument("--runner-bin", type=Path, default=None, help="Optional prebuilt gndli-t82-runner binary.")
    p.add_argument("--arches", default="x86_64,aarch64,arm,riscv64")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--quick", action="store_true", help="Scale down steady iteration counts for fast verification.")
    p.add_argument("--skip-smc", action="store_true")
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args(argv)
    if args.runs < 1:
        raise SystemExit(f"[t82_bench] error: --runs must be >= 1 (got {args.runs})")

    sleigh_dir = resolve_sleigh_dir(args.sleigh_dir)
    arches = [a.strip() for a in args.arches.split(",") if a.strip()]
    for a in arches:
        if a not in ARCH_SPEC:
            raise SystemExit(f"[t82_bench] error: unsupported arch `{a}`")

    with tempfile.TemporaryDirectory(prefix="gndli-t82-", dir="/tmp") as td:
        tdp = Path(td)
        compiled: dict[str, list[tuple[str, str, Path, float, str]]] = {}
        for arch in arches:
            spec = ARCH_SPEC[arch]
            cc = shutil.which(str(spec["cc"]))
            qemu = shutil.which(str(spec["qemu"]))
            if not cc or not qemu:
                raise SystemExit(
                    f"[t82_bench] error: missing live toolchain for {arch} "
                    f"(need {spec['cc']} and {spec['qemu']} on PATH; fail-closed)"
                )
            adir = tdp / arch
            adir.mkdir(parents=True, exist_ok=True)
            scale = 4 if args.quick else 1
            names = ["cold_noop", "steady_fib", "steady_crc32", "steady_tea"]
            if not args.skip_smc:
                names.append("smc_patch")
            entries: list[tuple[str, str, Path, float, str]] = []
            for wname in names:
                iters = max(1, int(spec["iters"][wname]) // (scale if wname.startswith("steady_") else 1))
                cat = "cold" if wname.startswith("cold_") else ("smc" if wname.startswith("smc_") else "steady")
                if wname == "smc_patch":
                    body = SMC_SNIPPETS[arch].replace("ITERS_PLACEHOLDER", str(iters))
                else:
                    body = WORKLOADS[wname].format(iters=iters)
                c_path = adir / f"{wname}.c"
                elf_path = adir / f"{wname}.elf"
                c_path.write_text(ARCH_CRT[arch] + body, encoding="utf-8")
                subprocess.run(
                    [
                        cc, "-nostdlib", "-static", "-ffreestanding", "-fno-builtin",
                        "-fno-stack-protector", "-O2", "-Wl,--build-id=none", "-Wl,--no-warn-rwx-segments",
                        *list(spec["cflags"]), str(c_path), "-o", str(elf_path),
                    ],
                    check=True,
                )
                q_ms, q_rc, q_out = time_qemu(qemu, elf_path, args.runs)
                if q_rc != 0:
                    raise SystemExit(f"[t82_bench] error: live {spec['qemu']} failed on {arch}/{wname} rc={q_rc}")
                entries.append((wname, cat, elf_path, q_ms, q_out))
            compiled[arch] = entries

        target_dir = args.target_dir or (
            Path(os.environ["CARGO_TARGET_DIR"]) if "CARGO_TARGET_DIR" in os.environ else tdp / "target"
        )
        runner = args.runner_bin if (args.runner_bin and args.runner_bin.is_file()) else build_runner(repo, tdp, target_dir)
        cache_dir = args.isa_cache_dir or (tdp / "isa_cache")

        rows: list[dict[str, Any]] = []
        ok = True
        print(f"{'Target':<24} {'Cat':<7} {'Gondeli(ms)':>11} {'QEMU(ms)':>9} {'Ratio':>7} {'Gondeli MIPS':>12} {'QEMU MIPS':>10} {'Status':<6}")
        print("-" * 92)
        for arch, entries in compiled.items():
            spec = ARCH_SPEC[arch]
            out_json = tdp / f"res_{arch}.json"
            subprocess.run(
                [
                    str(runner), str(sleigh_dir), str(cache_dir),
                    str(spec["lang"]), str(spec["cspec"]), "1" if spec["use_t1"] else "0",
                    str(args.runs), str(out_json), *[str(e[2]) for e in entries],
                ],
                check=True,
            )
            got_by_name = {r["name"]: r for r in json.loads(out_json.read_text(encoding="utf-8"))}
            for wname, cat, _, q_ms, q_out in entries:
                gr = got_by_name[wname]
                g_ms = float(gr["elapsed_ms"])
                insns = int(gr["insns"])
                g_mips = float(gr["mips"])
                q_mips = (insns / (q_ms / 1000.0) / 1e6) if q_ms > 0.0 else 0.0
                ratio = (g_ms / q_ms) if q_ms > 0.0 else float("inf")
                match = is_row_ok(gr, q_out)
                if not match:
                    ok = False
                label = f"{arch}/{wname}"
                status = format_row_status(gr, q_out)
                print(
                    f"{label:<24} {cat:<7} {g_ms:>11.2f} {q_ms:>9.2f} {ratio:>6.2f}x "
                    f"{g_mips:>12.1f} {q_mips:>10.1f} {status}"
                )
                rows.append({
                    "target": label, "arch": arch, "workload": wname, "category": cat,
                    "backend": gr["backend"], "unique_base": int(gr["unique_base"]),
                    "insns": insns, "gondeli_ms": round(g_ms, 3), "qemu_ms": round(q_ms, 3),
                    "ratio": round(ratio, 4), "gondeli_mips": round(g_mips, 2),
                    "qemu_mips": round(q_mips, 2), "rwx": int(gr["rwx"]), "exit": gr["exit"], "ok": match,
                })

        cat_gm: dict[str, float | None] = {}
        for cat in ("cold", "steady", "smc"):
            cat_gm[cat] = geomean([r["ratio"] for r in rows if r["category"] == cat and r["ok"]])
        combined_gm = geomean([r["ratio"] for r in rows if r["ok"]])
        passed = sum(1 for r in rows if r["ok"])
        parts = [f"{c}={v:.3f}x" for c, v in cat_gm.items() if v is not None]
        if combined_gm is not None:
            parts.append(f"combined={combined_gm:.3f}x")
        print(f"\n[t82_bench] {passed}/{len(rows)} OK | live-QEMU geomean ratios: {', '.join(parts)}")

        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(
                    {
                        "total": len(rows), "passed": passed,
                        "geomean": {k: (round(v, 4) if v is not None else None) for k, v in {**cat_gm, "combined": combined_gm}.items()},
                        "rows": rows,
                    },
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

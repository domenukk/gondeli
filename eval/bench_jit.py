#!/usr/bin/env python3
"""T6 JIT MIPS benchmark (x86_64 + cross-ISA + system-mode) and CoW snapshot latency."""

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

ARCH_SPEC: dict[str, dict[str, object]] = {
    "x86_64": {
        "cc": "gcc",
        "cflags": ["-no-pie"],
        "qemu": "qemu-x86_64",
        "lang": "x86:LE:64:default",
        "cspec": "gcc",
        "native": True,
        "benches": [
            ("bench_fib", 50_000_000),
            ("bench_crc32", 20_000),
            ("bench_tea", 2_000_000),
            ("bench_bsort", 4_000),
        ],
    },
    "aarch64": {
        "cc": "aarch64-linux-gnu-gcc",
        "cflags": ["-no-pie"],
        "qemu": "qemu-aarch64",
        "lang": "AARCH64:LE:64:v8A",
        "cspec": "default",
        "native": False,
        "benches": [
            ("bench_fib", 15_000_000),
            ("bench_crc32", 5_000),
            ("bench_tea", 500_000),
            ("bench_bsort", 2_000),
        ],
    },
    "arm": {
        "cc": "arm-linux-gnueabihf-gcc",
        "cflags": ["-no-pie", "-marm"],
        "qemu": "qemu-arm",
        "lang": "ARM:LE:32:v7",
        "cspec": "default",
        "native": False,
        "benches": [
            ("bench_fib", 15_000_000),
            ("bench_crc32", 5_000),
            ("bench_tea", 500_000),
            ("bench_bsort", 2_000),
        ],
    },
    "riscv64": {
        "cc": "riscv64-linux-gnu-gcc",
        "cflags": ["-no-pie"],
        "qemu": "qemu-riscv64",
        "lang": "RISCV:LE:64:default",
        "cspec": "gcc",
        "native": False,
        "benches": [
            ("bench_fib", 15_000_000),
            ("bench_crc32", 5_000),
            ("bench_tea", 500_000),
            ("bench_bsort", 2_000),
        ],
    },
}

BENCH_TEMPLATES: dict[str, str] = {
    "bench_fib": r"""
static uint64_t __attribute__((noinline)) fib_loop(uint32_t iters) {{
    uint64_t a = 1, b = 2, acc = 0;
    for (uint32_t i = 0; i < iters; ++i) {{ uint64_t c = a + b; a = b; b = c; acc ^= c; }}
    return acc;
}}
int app_main(void) {{
    uint64_t r = fib_loop(opaque_u32({iters}u));
    print_str("bench_fib:"); print_hex64(r); print_str("\n"); return 0;
}}
""",
    "bench_crc32": r"""
static uint32_t __attribute__((noinline)) crc32_b(const uint8_t *buf, uint32_t len, uint32_t reps) {{
    uint32_t crc = 0xffffffffu;
    for (uint32_t r = 0; r < reps; ++r)
        for (uint32_t i = 0; i < len; ++i) {{
            crc ^= buf[i];
            for (int b = 0; b < 8; ++b) crc = (crc >> 1) ^ (0xedb88320u & -(crc & 1u));
        }}
    return ~crc;
}}
int app_main(void) {{
    uint8_t buf[256];
    for (uint32_t i = 0; i < 256; ++i) buf[i] = (uint8_t)(i * 37u + 13u);
    uint32_t r = crc32_b(buf, opaque_u32(256), opaque_u32({iters}u));
    print_str("bench_crc32:"); print_hex64(r); print_str("\n"); return 0;
}}
""",
    "bench_tea": r"""
static uint64_t __attribute__((noinline)) tea_b(uint32_t blocks) {{
    uint32_t v0 = 0x12345678u, v1 = 0x9abcdef0u;
    const uint32_t k0 = 0xa56babcd, k1 = 0x11223344, k2 = 0x55667788, k3 = 0xabcdef01, d = 0x9e3779b9u;
    for (uint32_t b = 0; b < blocks; ++b) {{
        uint32_t sum = 0;
        for (int i = 0; i < 32; ++i) {{
            sum += d;
            v0 += ((v1 << 4) + k0) ^ (v1 + sum) ^ ((v1 >> 5) + k1);
            v1 += ((v0 << 4) + k2) ^ (v0 + sum) ^ ((v0 >> 5) + k3);
        }}
    }}
    return ((uint64_t)v0 << 32) | v1;
}}
int app_main(void) {{
    uint64_t r = tea_b(opaque_u32({iters}u));
    print_str("bench_tea:"); print_hex64(r); print_str("\n"); return 0;
}}
""",
    "bench_bsort": r"""
static uint32_t __attribute__((noinline)) bsort_b(uint32_t reps) {{
    int32_t a[128]; uint32_t s = 0xdeadbeefu, acc = 0;
    for (uint32_t r = 0; r < reps; ++r) {{
        for (int i = 0; i < 128; ++i) {{ s ^= s << 13; s ^= s >> 17; s ^= s << 5; a[i] = (int32_t)s; }}
        for (int i = 0; i < 128; ++i)
            for (int j = 0; j + 1 < 128 - i; ++j)
                if (a[j] > a[j + 1]) {{ int32_t t = a[j]; a[j] = a[j + 1]; a[j + 1] = t; }}
        acc ^= (uint32_t)a[0] + (uint32_t)a[127];
    }}
    return acc;
}}
int app_main(void) {{
    uint32_t r = bsort_b(opaque_u32({iters}u));
    print_str("bench_bsort:"); print_hex64(r); print_str("\n"); return 0;
}}
""",
}

RUST_BENCH = r"""
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use gndli_core::{Address, AddressSpaceId, Perms};
use gndli_emu::{
    DEFAULT_STACK_TOP, EmuExit, Emulator, LinuxUserEnv, NondetSource, PagePerm, SoftMmu,
    SyscallHandler, SyscallKind,
};
use gndli_jit::{JitConfig, JitEngine, TierPolicy, check_no_rwx};
use gndli_loader::{LoadOptions, load_bytes};
use gndli_sleigh::{CompiledIsa, IsaInfo, LanguageRegistry};
use serde::Serialize;

struct SharedLinuxEnv(Arc<Mutex<LinuxUserEnv>>);
impl SyscallHandler for SharedLinuxEnv {
    fn handle_syscall(
        &mut self, cpu: &mut gndli_emu::CpuState, mmu: &mut SoftMmu, isa: &IsaInfo,
        addr: Address, kind: SyscallKind, nondet: Option<&mut dyn NondetSource>,
    ) -> Result<Option<i32>, EmuExit> {
        self.0.lock().expect("lock").handle_syscall(cpu, mmu, isa, addr, kind, nondet)
    }
}

#[derive(Serialize)]
struct TierResult {
    tier: String,
    insns: u64,
    elapsed_ms: f64,
    mips: f64,
    exit: String,
    stdout: String,
    compiles: u64,
    chain_links: u64,
    t2_entries: u64,
    bailouts: u64,
    promotions: u64,
    t0_insns: u64,
    t1_insns: u64,
    t2_insns: u64,
}

#[derive(Serialize)]
struct CowRow {
    dirty_pages: usize,
    snap_med_us: f64,
    restore_med_us: f64,
    dirty_restore_med_us: f64,
}

#[derive(Serialize)]
struct SysRow {
    mode: String,
    insns: u64,
    elapsed_ms: f64,
    mips: f64,
}

#[derive(Serialize)]
struct BenchReport {
    rwx_mappings: Vec<String>,
    peak_rss_mib: f64,
    cow: Vec<CowRow>,
    benchmarks: Vec<(String, Vec<TierResult>)>,
    sys_rows: Vec<SysRow>,
}

fn load_isa(sleigh_dir: &Path, cache_dir: &Path, lang: &str, cspec: &str) -> Arc<CompiledIsa> {
    Arc::new(
        LanguageRegistry::load_or_refresh_cached(sleigh_dir, cache_dir, lang, Some(cspec))
            .expect("load isa"),
    )
}

fn load_elf(elf_bytes: &[u8], isa: Arc<CompiledIsa>) -> (Emulator, Arc<Mutex<LinuxUserEnv>>) {
    let (db, report) = load_bytes(elf_bytes, &LoadOptions::new().with_load_dwarf(false).with_load_dwarf_lines(false)).expect("load elf");
    let is_32 = isa.info().addr_bits <= 32;
    let stack_top = if is_32 { 0xbf80_0000u64 } else { DEFAULT_STACK_TOP };
    let mut emu = Emulator::from_compiled_isa(isa);
    let view = db.view();
    emu.mmu_mut().load_from_program_view(&view).expect("map elf");
    let sp = emu.isa_info().default_space;
    let stack_size = 2 * 1024 * 1024u64;
    emu.mmu_mut().map_range(Address::new(sp, stack_top - stack_size), stack_size, PagePerm::RW | PagePerm::INIT).expect("stack");
    let mut max_end = if is_32 { 0x0100_0000u64 } else { 0x1000_0000u64 };
    for seg in view.segments() {
        if seg.perms.intersects(Perms::RWX) && seg.range.end > max_end { max_end = seg.range.end; }
    }
    let mut linux = LinuxUserEnv::new();
    linux.set_brk_base(max_end + 0x10000);
    let info = emu.isa_info().clone();
    let mut cpu = emu.cpu().clone();
    linux.setup_initial_stack(&mut cpu, emu.mmu_mut(), &info, stack_top - 0x1000, &["bench"], &[], &[]).expect("stack frame");
    *emu.cpu_mut() = cpu;
    let entry = report.entry_points.first().map(|a| a.offset).unwrap_or(report.base_addr);
    emu.set_pc(Address::new(sp, entry));
    let shared = Arc::new(Mutex::new(linux));
    emu.set_syscall_handler(Some(Box::new(SharedLinuxEnv(Arc::clone(&shared)))));
    (emu, shared)
}

fn cfg_for(t1: bool, t2: bool) -> JitConfig {
    let mut c = JitConfig::default();
    c.enable_t1 = t1;
    c.enable_t2 = t2;
    c.enable_chaining = true;
    c.arena_bytes = 64 * 1024 * 1024;
    c.slab_bytes = 256 * 1024;
    c.policy = TierPolicy::Deterministic {
        t1_threshold: if t1 { 0 } else { u64::MAX },
        t2_threshold: if t2 && !t1 { 0 } else if t2 { 32 } else { u64::MAX },
    };
    c
}

fn bench_cow(iters: usize) -> Vec<CowRow> {
    if iters == 0 { return Vec::new(); }
    let mut mmu = SoftMmu::new();
    let sp = AddressSpaceId(0);
    mmu.map_range(Address::new(sp, 0x1000_0000), 128 * 1024 * 1024, PagePerm::RW | PagePerm::INIT).expect("map 128m");
    let snap = mmu.snapshot();
    let mut rows = Vec::new();
    for &dp in &[1usize, 16, 64, 256] {
        let mut st = Vec::with_capacity(iters);
        let mut rt = Vec::with_capacity(iters);
        let mut dt = Vec::with_capacity(iters);
        for it in 0..iters {
            for p in 0..dp {
                mmu.write_bytes(Address::new(sp, 0x1000_0000 + (p as u64) * 4096), &[(it & 0xff) as u8]).expect("w");
            }
            let t0 = Instant::now();
            let s = mmu.snapshot();
            st.push(t0.elapsed().as_nanos() as u64);
            let t1 = Instant::now();
            mmu.restore(&snap);
            rt.push(t1.elapsed().as_nanos() as u64);
            drop(s);
        }
        mmu.begin_dirty_log();
        for it in 0..iters {
            for p in 0..dp {
                mmu.write_bytes(Address::new(sp, 0x1000_0000 + (p as u64) * 4096), &[(it & 0xff) as u8]).expect("w");
            }
            let t0 = Instant::now();
            let n = mmu.restore_dirty(true);
            dt.push(t0.elapsed().as_nanos() as u64);
            assert_eq!(n, dp);
        }
        mmu.stop_dirty_log();
        st.sort_unstable(); rt.sort_unstable(); dt.sort_unstable();
        rows.push(CowRow {
            dirty_pages: dp,
            snap_med_us: st[iters / 2] as f64 / 1000.0,
            restore_med_us: rt[iters / 2] as f64 / 1000.0,
            dirty_restore_med_us: dt[iters / 2] as f64 / 1000.0,
        });
    }
    rows
}

fn vm_hwm_mib() -> f64 {
    fs::read_to_string("/proc/self/status").ok().and_then(|s| {
        s.lines().find_map(|l| l.strip_prefix("VmHWM:").and_then(|r| r.split_whitespace().next()?.parse::<f64>().ok()).map(|kb| kb / 1024.0))
    }).unwrap_or(0.0)
}

#[cfg(feature = "sys")]
fn bench_system(isa: Arc<CompiledIsa>) -> Vec<SysRow> {
    use gndli_sleigh::Decoder;
    use gndli_system::{Chip, ChipConfig, ChipId};
    // Bare-metal x86_64 tight loop: add rax, rbx; sub rcx, 1; jne -9; hlt
    let code: [u8; 10] = [0x48, 0x01, 0xd8, 0x48, 0x83, 0xe9, 0x01, 0x75, 0xf7, 0xf4];
    let mut rows = Vec::new();
    for (label, use_jit, iters, limit) in [
        ("Chip Tier-0", false, 500_000u64, 5_000_000u64),
        ("Chip JIT", true, 50_000_000u64, 500_000_000u64),
    ] {
        let mut cfg = ChipConfig::new(ChipId(0), "bench");
        cfg.use_jit = use_jit;
        let dec: Arc<dyn Decoder> = Arc::clone(&isa) as Arc<dyn Decoder>;
        let mut chip = Chip::new(cfg, dec).expect("chip");
        chip.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT).expect("ram");
        chip.load_bytes(0x1000, &code).expect("load");
        let sp = chip.emu_mut().isa_info().default_space;
        chip.emu_mut().set_pc(Address::new(sp, 0x1000));
        chip.emu_mut().set_reg("RAX", 0).expect("rax");
        chip.emu_mut().set_reg("RBX", 3).expect("rbx");
        chip.emu_mut().set_reg("RCX", u128::from(iters)).expect("rcx");
        let t0 = Instant::now();
        let _ = chip.run_instructions(limit).expect("run");
        let dt = t0.elapsed().as_secs_f64();
        let got = chip.emu_mut().get_reg("RAX").expect("rax");
        assert_eq!(got, u128::from(iters * 3), "system-mode {label} mismatch");
        let ic = chip.emu_mut().icount();
        rows.push(SysRow {
            mode: label.to_string(), insns: ic, elapsed_ms: dt * 1000.0,
            mips: (ic as f64) / dt / 1e6,
        });
    }
    rows
}

#[cfg(not(feature = "sys"))]
fn bench_system(_isa: Arc<CompiledIsa>) -> Vec<SysRow> { Vec::new() }

fn main() {
    let args: Vec<String> = env::args().collect();
    let sleigh_dir = PathBuf::from(&args[1]);
    let cache_dir = PathBuf::from(&args[2]);
    let lang = &args[3];
    let cspec = &args[4];
    let t0_limit: u64 = args[5].parse().expect("t0_limit");
    let cow_iters: usize = args[6].parse().expect("cow_iters");
    let run_sys = args[7] == "1";
    let run_all_tiers = args[8] == "1";
    let runs: usize = args[9].parse::<usize>().expect("runs").max(1);
    let out_json = PathBuf::from(&args[10]);
    let elf_paths: Vec<PathBuf> = args[11..].iter().map(PathBuf::from).collect();

    let cow = bench_cow(cow_iters);
    let isa = load_isa(&sleigh_dir, &cache_dir, lang, cspec);
    let sys_rows = if run_sys { bench_system(Arc::clone(&isa)) } else { Vec::new() };
    let mut rwx = Vec::new();
    let mut benchmarks = Vec::new();

    for ep in elf_paths {
        let name = ep.file_stem().expect("stem").to_string_lossy().into_owned();
        let bytes = fs::read(&ep).expect("read elf");
        let mut tiers = Vec::new();
        let plan: Vec<(&str, Option<JitConfig>, u64)> = if run_all_tiers {
            vec![
                ("Tier-0", None, t0_limit),
                ("Tier-1", Some(cfg_for(true, false)), 5_000_000_000u64),
                ("Tier-2", Some(cfg_for(false, true)), 5_000_000_000u64),
                ("T1->T2", Some(cfg_for(true, true)), 5_000_000_000u64),
            ]
        } else {
            vec![
                ("Tier-0", None, t0_limit),
                ("Tier-2", Some(cfg_for(false, true)), 5_000_000_000u64),
            ]
        };
        for (label, cfg, limit) in plan {
            let n_runs = if cfg.is_some() { runs } else { 1 };
            let mut dts = Vec::with_capacity(n_runs);
            let mut last = None;
            for _ in 0..n_runs {
                let (mut emu, env) = load_elf(&bytes, Arc::clone(&isa));
                let t0 = Instant::now();
                let (ex, st) = if let Some(c) = cfg {
                    let mut eng = JitEngine::new(c).expect("jit");
                    let ex = eng.run(&mut emu, limit).expect("run");
                    for m in eng.check_no_rwx() { if !rwx.contains(&m) { rwx.push(m); } }
                    (ex, Some(eng.stats().clone()))
                } else {
                    (emu.run(limit), None)
                };
                dts.push(t0.elapsed().as_secs_f64());
                let ic = emu.icount();
                let out = String::from_utf8_lossy(env.lock().expect("lock").stdout()).trim().to_string();
                last = Some((ex, st, ic, out));
            }
            dts.sort_by(|a, b| a.total_cmp(b));
            let dt = dts[dts.len() / 2];
            let (ex, st, ic, out) = last.expect("at least one run");
            let (comp, ch, t2e, bail, promo, t0i, t1i, t2i) = match st {
                Some(s) => (
                    s.tier1_compiles + s.tier2_compiles, s.chain_links, s.tier2_entries,
                    s.bailouts, s.promotions, s.tier0_insns, s.tier1_insns, s.tier2_insns,
                ),
                None => (0, 0, 0, 0, 0, ic, 0, 0),
            };
            tiers.push(TierResult {
                tier: label.to_string(), insns: ic, elapsed_ms: dt * 1000.0,
                mips: (ic as f64) / dt / 1e6, exit: format!("{ex}"), stdout: out,
                compiles: comp, chain_links: ch, t2_entries: t2e, bailouts: bail,
                promotions: promo, t0_insns: t0i, t1_insns: t1i, t2_insns: t2i,
            });
        }
        benchmarks.push((name, tiers));
    }
    for m in check_no_rwx() { if !rwx.contains(&m) { rwx.push(m); } }
    let report = BenchReport { rwx_mappings: rwx, peak_rss_mib: vm_hwm_mib(), cow, benchmarks, sys_rows };
    fs::write(out_json, serde_json::to_string_pretty(&report).expect("json")).expect("write");
}
"""


EXPECTED_EXIT_STATUS = "syscall exit (0)"


def resolve_sleigh_dir(explicit: Path | None) -> Path:
    if explicit:
        return explicit.resolve()
    env_dir = os.environ.get("GONDELI_SLEIGH_DIR")
    if env_dir:
        return Path(env_dir).resolve()
    raise SystemExit("[bench_jit] error: set --sleigh-dir or GONDELI_SLEIGH_DIR")


def time_cmd(cmd: list[str], runs: int) -> tuple[float, int, str]:
    ts = []
    rc = 0
    out = ""
    for _ in range(runs):
        t0 = time.perf_counter()
        p = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
        ts.append((time.perf_counter() - t0) * 1000.0)
        rc = p.returncode
        out = p.stdout.strip()
    return statistics.median(ts), rc, out


def compile_and_measure_arch(
    arch: str, tdp: Path, runs: int
) -> tuple[list[Path], dict[str, dict[str, object]]] | None:
    spec = ARCH_SPEC[arch]
    cc = shutil.which(str(spec["cc"]))
    if not cc:
        print(f"=== Skipping {arch}: {spec['cc']} not found on PATH ===")
        return None
    qemu_bin = shutil.which(str(spec["qemu"]))
    adir = tdp / arch
    adir.mkdir(parents=True, exist_ok=True)
    elfs: list[Path] = []
    ext_meta: dict[str, dict[str, object]] = {}
    crt = ARCH_CRT[arch]
    for name, iters in spec["benches"]:  # type: ignore[union-attr]
        c_path = adir / f"{name}.c"
        elf_path = adir / f"{name}.elf"
        c_path.write_text(crt + BENCH_TEMPLATES[name].format(iters=iters), encoding="utf-8")
        subprocess.run(
            [
                cc, "-nostdlib", "-static", "-ffreestanding", "-fno-builtin",
                "-fno-stack-protector", "-O2", "-Wl,--build-id=none",
                *list(spec["cflags"]),  # type: ignore[arg-type]
                str(c_path), "-o", str(elf_path),
            ],
            check=True,
        )
        elfs.append(elf_path)
        nat_ms = None
        expected_out = ""
        if spec["native"]:
            nat_ms, nrc, expected_out = time_cmd([str(elf_path)], runs)
            if nrc != 0:
                raise SystemExit(f"[bench_jit] native {arch}/{name} failed rc={nrc}")
        q_ms = None
        if qemu_bin:
            q_ms, qrc, qout = time_cmd([qemu_bin, str(elf_path)], runs)
            if qrc != 0 or (expected_out and qout != expected_out):
                raise SystemExit(f"[bench_jit] qemu {arch}/{name} mismatch rc={qrc}")
            expected_out = expected_out or qout
        ext_meta[name] = {
            "native_ms": round(nat_ms, 3) if nat_ms is not None else None,
            "qemu_ms": round(q_ms, 3) if q_ms is not None else None,
            "stdout": expected_out,
        }
    return elfs, ext_meta


def main(argv: list[str] | None = None) -> int:
    repo = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="T6 JIT MIPS & CoW snapshot latency benchmark.")
    ap.add_argument("--sleigh-dir", type=Path, default=None)
    ap.add_argument("--isa-cache-dir", type=Path, default=None)
    ap.add_argument("--target-dir", type=Path, default=None)
    ap.add_argument("--arches", default="x86_64,aarch64,arm,riscv64")
    ap.add_argument("--tier0-limit", type=int, default=5_000_000)
    ap.add_argument("--cow-iters", type=int, default=1000)
    ap.add_argument("--skip-cow", action="store_true")
    ap.add_argument("--system-mode", action="store_true")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    sleigh_dir = resolve_sleigh_dir(args.sleigh_dir)
    arches = [a.strip() for a in args.arches.split(",") if a.strip()]
    for a in arches:
        if a not in ARCH_SPEC:
            raise SystemExit(f"[bench_jit] unsupported arch: {a}")

    with tempfile.TemporaryDirectory(prefix="gndli-bench-jit-") as td:
        tdp = Path(td)
        compiled: dict[str, tuple[list[Path], dict[str, dict[str, object]]]] = {}
        for a in arches:
            res = compile_and_measure_arch(a, tdp, args.runs)
            if res is not None:
                compiled[a] = res

        crate_dir = tdp / "runner"
        (crate_dir / "src").mkdir(parents=True)
        sys_dep = (
            f'gndli-system = {{ path = "{(repo / "crates/gndli-system").as_posix()}" }}\n'
            if args.system_mode
            else ""
        )
        feat_blk = "[features]\nsys = [\"dep:gndli-system\"]\n" if args.system_mode else "[features]\nsys = []\n"
        if args.system_mode:
            sys_dep = f'gndli-system = {{ path = "{(repo / "crates/gndli-system").as_posix()}", optional = true }}\n'
        (crate_dir / "Cargo.toml").write_text(
            f"""[package]
name = "gndli-bench-jit-runner"
version = "0.1.0"
edition = "2024"
[workspace]
{feat_blk}[dependencies]
gndli-core = {{ path = "{(repo / 'crates/gndli-core').as_posix()}" }}
gndli-loader = {{ path = "{(repo / 'crates/gndli-loader').as_posix()}" }}
gndli-sleigh = {{ path = "{(repo / 'crates/gndli-sleigh').as_posix()}" }}
gndli-emu = {{ path = "{(repo / 'crates/gndli-emu').as_posix()}" }}
gndli-jit = {{ path = "{(repo / 'crates/gndli-jit').as_posix()}" }}
{sys_dep}serde = {{ version = "1", features = ["derive"] }}
serde_json = "1"
[patch.crates-io]
wazabin-sleigh = {{ path = "{(repo / 'third_party/wazabin-sleigh').as_posix()}" }}
""",
            encoding="utf-8",
        )
        (crate_dir / "src" / "main.rs").write_text(RUST_BENCH, encoding="utf-8")
        target_dir = args.target_dir or (
            Path(os.environ["CARGO_TARGET_DIR"]) if "CARGO_TARGET_DIR" in os.environ else tdp / "target"
        )
        cache_dir = args.isa_cache_dir or (tdp / "isa_cache")
        env = dict(os.environ)
        env["CARGO_TARGET_DIR"] = str(target_dir)
        build_cmd = [
            "cargo", "build", "--release", "--quiet",
            "--manifest-path", str(crate_dir / "Cargo.toml"),
        ]
        if args.system_mode:
            build_cmd += ["--features", "sys"]
        subprocess.run(build_cmd, env=env, check=True)
        runner_bin = target_dir / "release" / "gndli-bench-jit-runner"

        ok = True
        full_json: dict[str, object] = {
            "ratio_convention": "gondeli_mips / qemu_mips (higher is better)",
            "arches": {},
        }
        all_mips_ratios: list[float] = []
        first = True
        for arch, (elfs, ext_meta) in compiled.items():
            spec = ARCH_SPEC[arch]
            out_json = tdp / f"report_{arch}.json"
            cow_n = 0 if (args.skip_cow or not first) else args.cow_iters
            run_sys = "1" if (args.system_mode and arch == "x86_64") else "0"
            all_tiers = "1" if arch == "x86_64" else "0"
            subprocess.run(
                [
                    str(runner_bin), str(sleigh_dir), str(cache_dir),
                    str(spec["lang"]), str(spec["cspec"]), str(args.tier0_limit),
                    str(cow_n), run_sys, all_tiers, str(args.runs), str(out_json),
                    *[str(e) for e in elfs],
                ],
                env=env, check=True,
            )
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            if first and rep["cow"]:
                print("=== CoW Snapshot Latency (128 MiB RAM) ===")
                for row in rep["cow"]:
                    print(
                        f"  dirty={row['dirty_pages']:3d} pages: snap={row['snap_med_us']:6.2f} us  "
                        f"restore={row['restore_med_us']:6.2f} us  dirty_restore={row['dirty_restore_med_us']:6.2f} us"
                    )
                    if row["restore_med_us"] >= 1000.0 or row["dirty_restore_med_us"] >= 1000.0:
                        ok = False
                print(f"  peak_rss={rep['peak_rss_mib']:.1f} MiB  rwx_mappings={len(rep['rwx_mappings'])}")
            if rep["rwx_mappings"]:
                print(f"  [FAIL] {arch} RWX mappings: {rep['rwx_mappings']}")
                ok = False
            if arch == "x86_64" and rep["peak_rss_mib"] >= 512.0:
                ok = False

            if rep["sys_rows"]:
                print("\n=== System-Mode Chip (gndli-system tight loop) ===")
                for sr in rep["sys_rows"]:
                    print(f"  {sr['mode']:<14} insns={sr['insns']:>12d}  ms={sr['elapsed_ms']:>8.2f}  MIPS={sr['mips']:>9.2f}")

            arch_ratios: list[float] = []
            if arch == "x86_64":
                print("\n=== T6 JIT MIPS (x86_64 pure-syscall ELFs; Ratio = T1->T2 / QEMU, higher is better) ===")
                print(f"{'Bench':<12} {'Insns':>12} {'Native(ms)':>10} {'QEMU(MIPS)':>11} {'T0(MIPS)':>9} {'T1(MIPS)':>9} {'T2(MIPS)':>9} {'T1->T2':>9} {'Ratio':>7} {'T2ent':>6} {'T12e':>5} {'T1ch':>5} {'T2ch':>5}")
                for name, tiers in rep["benchmarks"]:
                    by_t = {t["tier"]: t for t in tiers}
                    insns = by_t["Tier-2"]["insns"]
                    meta = ext_meta[name]
                    q_mips = (insns / (float(meta["qemu_ms"]) / 1000.0) / 1e6) if meta["qemu_ms"] else 0.0  # type: ignore[arg-type]
                    ratio = (float(by_t["T1->T2"]["mips"]) / q_mips) if q_mips > 0.0 else 0.0
                    if ratio > 0.0:
                        arch_ratios.append(ratio)
                    has_oracle = meta["native_ms"] is not None or meta["qemu_ms"] is not None
                    for tn in ("Tier-1", "Tier-2", "T1->T2"):
                        if by_t[tn]["exit"] != EXPECTED_EXIT_STATUS:
                            print(f"  [FAIL] {name} {tn}: exit {by_t[tn]['exit']!r} != {EXPECTED_EXIT_STATUS!r}")
                            ok = False
                        if has_oracle and by_t[tn]["stdout"] != meta["stdout"]:
                            print(f"  [FAIL] {name} {tn}: stdout {by_t[tn]['stdout']!r} != {meta['stdout']!r}")
                            ok = False
                    print(
                        f"{name:<12} {insns:>12d} {float(meta['native_ms']):>10.2f} {q_mips:>11.1f} "  # type: ignore[arg-type]
                        f"{by_t['Tier-0']['mips']:>9.2f} {by_t['Tier-1']['mips']:>9.2f} {by_t['Tier-2']['mips']:>9.2f} "
                        f"{by_t['T1->T2']['mips']:>9.2f} {ratio:>6.2f}x {by_t['Tier-2']['t2_entries']:>6d} "
                        f"{by_t['T1->T2']['t2_entries']:>5d} "
                        f"{by_t['Tier-1']['chain_links']:>5d} {by_t['Tier-2']['chain_links']:>5d}"
                    )
            else:
                print(f"\n=== Cross-ISA JIT MIPS ({arch}; Ratio = T2 / QEMU, higher is better) ===")
                print(f"{'Bench':<12} {'Insns':>12} {'QEMU(MIPS)':>11} {'T0(MIPS)':>9} {'T2(MIPS)':>9} {'Ratio':>7} {'T2ent':>6} {'T2ch':>5} {'Bail':>5}")
                for name, tiers in rep["benchmarks"]:
                    by_t = {t["tier"]: t for t in tiers}
                    insns = by_t["Tier-2"]["insns"]
                    meta = ext_meta[name]
                    q_mips = (insns / (float(meta["qemu_ms"]) / 1000.0) / 1e6) if meta["qemu_ms"] else 0.0  # type: ignore[arg-type]
                    ratio = (float(by_t["Tier-2"]["mips"]) / q_mips) if q_mips > 0.0 else 0.0
                    if ratio > 0.0:
                        arch_ratios.append(ratio)
                    has_oracle = meta["native_ms"] is not None or meta["qemu_ms"] is not None
                    if by_t["Tier-2"]["exit"] != EXPECTED_EXIT_STATUS:
                        print(f"  [FAIL] {arch}/{name} Tier-2: exit {by_t['Tier-2']['exit']!r} != {EXPECTED_EXIT_STATUS!r}")
                        ok = False
                    if has_oracle and by_t["Tier-2"]["stdout"] != meta["stdout"]:
                        print(f"  [FAIL] {arch}/{name} Tier-2: stdout {by_t['Tier-2']['stdout']!r} != {meta['stdout']!r}")
                        ok = False
                    print(
                        f"{name:<12} {insns:>12d} {q_mips:>11.1f} {by_t['Tier-0']['mips']:>9.2f} "
                        f"{by_t['Tier-2']['mips']:>9.2f} {ratio:>6.2f}x {by_t['Tier-2']['t2_entries']:>6d} "
                        f"{by_t['Tier-2']['chain_links']:>5d} {by_t['Tier-2']['bailouts']:>5d}"
                    )
            arch_gm = math.exp(sum(math.log(r) for r in arch_ratios) / len(arch_ratios)) if arch_ratios else None
            if arch_gm is not None:
                wins = sum(1 for r in arch_ratios if r >= 1.0)
                print(f"  [{arch}] geomean MIPS ratio vs QEMU: {arch_gm:.3f}x ({wins}/{len(arch_ratios)} >= 1.00x, higher is better)")
                all_mips_ratios.extend(arch_ratios)
            full_json["arches"][arch] = {"external": ext_meta, "mips_ratio_geomean": arch_gm, **rep}  # type: ignore[index]
            first = False

        if all_mips_ratios:
            overall_gm = math.exp(sum(math.log(r) for r in all_mips_ratios) / len(all_mips_ratios))
            wins = sum(1 for r in all_mips_ratios if r >= 1.0)
            full_json["overall_mips_ratio_geomean"] = round(overall_gm, 4)
            print(f"\n[bench_jit] OVERALL geomean MIPS ratio vs QEMU: {overall_gm:.3f}x ({wins}/{len(all_mips_ratios)} >= 1.00x, higher is better)")

        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(full_json, indent=2) + "\n", encoding="utf-8")
        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

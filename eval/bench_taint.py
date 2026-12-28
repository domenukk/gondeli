#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fail-closed inline JIT shadow/taint benchmark (`P3-06` & `P3-07`).

Measures across alternating trials and repeated runs (median + stdev + min/max):
  1. `off_base`        : default `ShadowTagMode::Off` JIT execution
  2. `off_explicit`    : explicitly enabled `ShadowTagMode::Off` (verifies 0 extra compiled bytes
                         and computes `off_overhead_pct = (off_explicit / off_base - 1) * 100`)
  3. `bitexact_clean`  : `ShadowTagMode::BitExact` with zero tainted regs/memory (fast guard)
  4. `bitexact_active` : `ShadowTagMode::BitExact` with actively tainted input data flowing
                         through the hot loop in inline Tier-2 JIT (verified against Tier-0
                         shadow parity and Kleene cancellation `x ^ x -> 0`).

Ratio convention: `elapsed_ms / off_base_ms` (lower is better; `<= 1.50x` meets `P3-07`).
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
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

CRT_X64 = r"""
#include <stdint.h>
#include <stddef.h>
#define SEED_ADDR 0x00600000UL
static inline long sys_write(int fd, const void *buf, unsigned long len) {
    long ret;
    __asm__ volatile("syscall" : "=a"(ret) : "a"(1), "D"(fd), "S"(buf), "d"(len) : "rcx", "r11", "memory");
    return ret;
}
static inline void __attribute__((noreturn)) sys_exit(int code) {
    __asm__ volatile("syscall" : : "a"(231), "D"(code) : "rcx", "r11", "memory");
    __builtin_unreachable();
}
static void print_hex64(uint64_t v) {
    static const char h[] = "0123456789abcdef";
    char b[16];
    for (int i = 15; i >= 0; --i) { b[i] = h[v & 0xf]; v >>= 4; }
    sys_write(1, b, 16);
}
static inline uint64_t read_seed(uint64_t off) {
    return *(const volatile uint64_t *)(SEED_ADDR + off);
}
static inline void write_sink(uint64_t off, uint64_t v) {
    *(volatile uint64_t *)(SEED_ADDR + 0x80 + off) = v;
}
int app_main(void);
static void __attribute__((noreturn, noinline, used)) crt_entry(void) { sys_exit(app_main()); }
__asm__(".global _start\n_start:\n  xor %rbp, %rbp\n  and $-16, %rsp\n  call crt_entry\n");
"""

WORKLOADS: dict[str, tuple[str, int, bool]] = {
    # (C body, default_iters, expect_sink_tainted)
    "fib_taint": (
        r"""
static uint64_t __attribute__((noinline)) fib(uint64_t a, uint64_t b, uint32_t n) {
    uint64_t acc = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint64_t c = a + b;
        a = b;
        b = c;
        acc ^= c;
    }
    return acc;
}
int app_main(void) {
    uint64_t a = read_seed(0);
    uint64_t b = read_seed(8);
    uint32_t n = (uint32_t)read_seed(16);
    uint64_t r = fib(a, b, n);
    write_sink(0, r);
    print_hex64(r);
    return 0;
}
""",
        40_000_000,
        True,
    ),
    "tea_taint": (
        r"""
static uint64_t __attribute__((noinline)) tea(uint32_t v0, uint32_t v1, uint32_t blocks) {
    for (uint32_t b = 0; b < blocks; ++b) {
        uint32_t s = 0;
        for (int i = 0; i < 32; ++i) {
            s += 0x9e3779b9u;
            v0 += ((v1 << 4) + 0xa56babcd) ^ (v1 + s) ^ ((v1 >> 5) + 0x11223344);
            v1 += ((v0 << 4) + 0x55667788) ^ (v0 + s) ^ ((v0 >> 5) + 0xabcdef01);
        }
    }
    return ((uint64_t)v0 << 32) | v1;
}
int app_main(void) {
    uint32_t v0 = (uint32_t)read_seed(0);
    uint32_t v1 = (uint32_t)read_seed(8);
    uint32_t blocks = (uint32_t)read_seed(16);
    uint64_t r = tea(v0, v1, blocks);
    write_sink(0, r);
    print_hex64(r);
    return 0;
}
""",
        1_200_000,
        True,
    ),
    "crc32_taint": (
        r"""
static uint32_t __attribute__((noinline)) crc32(const uint8_t *buf, uint32_t len, uint32_t reps, uint32_t init) {
    uint32_t crc = init;
    for (uint32_t r = 0; r < reps; ++r) {
        for (uint32_t i = 0; i < len; ++i) {
            crc ^= buf[i];
            for (int b = 0; b < 8; ++b) {
                crc = (crc >> 1) ^ (0xedb88320u & -(crc & 1u));
            }
        }
    }
    return ~crc;
}
int app_main(void) {
    uint8_t *buf = (uint8_t *)(SEED_ADDR + 0x100);
    uint32_t init = (uint32_t)read_seed(0);
    uint32_t reps = (uint32_t)read_seed(16);
    uint32_t r = crc32(buf, 128, reps, init);
    write_sink(0, r);
    print_hex64(r);
    return 0;
}
""",
        12_000,
        True,
    ),
    "kleene_cancel": (
        r"""
static uint64_t __attribute__((noinline)) run(uint64_t secret, uint32_t n) {
    uint64_t acc = 0x13579bdfULL;
    for (uint32_t i = 0; i < n; ++i) {
        uint64_t x = secret + i;
        __asm__ volatile("" : "+r"(x));
        uint64_t cleared = x ^ x;
        acc = ((acc << 5) + acc) ^ cleared ^ (uint64_t)i;
    }
    return acc;
}
int app_main(void) {
    uint64_t s = read_seed(0);
    uint32_t n = (uint32_t)read_seed(16);
    uint64_t r = run(s, n);
    write_sink(0, r);
    print_hex64(r);
    return 0;
}
""",
        40_000_000,
        False,
    ),
}

RUST_RUNNER = r"""
use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use gndli_core::{Address, Perms, ShadowTagMode};
use gndli_emu::{
    DEFAULT_STACK_TOP, EmuExit, Emulator, LinuxUserEnv, NondetSource, PagePerm, SoftMmu,
    SyscallHandler, SyscallKind,
};
use gndli_jit::{JitConfig, JitEngine, TierPolicy, check_no_rwx};
use gndli_loader::{LoadOptions, load_bytes};
use gndli_sleigh::{CompiledIsa, IsaInfo, LanguageRegistry};
use serde::Serialize;

const SEED_ADDR: u64 = 0x0060_0000;
const SINK_ADDR: u64 = SEED_ADDR + 0x80;
const BUF_ADDR: u64 = SEED_ADDR + 0x100;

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
struct RunSample {
    ms: f64,
    cpu_ms: Option<f64>,
    insns: u64,
    t0_insns: u64,
    t2_insns: u64,
    t2_entries: u64,
    bailouts: u64,
    code_bytes: usize,
    sink_tainted: bool,
    stdout: String,
    exit: String,
    rwx: usize,
}

#[cfg(target_os = "linux")]
fn thread_cpu_ns() -> Option<u128> {
    let mut ts = std::mem::MaybeUninit::<libc::timespec>::uninit();
    // SAFETY: `ts` is a valid, properly aligned writable `timespec` slot on the stack,
    // and `CLOCK_THREAD_CPUTIME_ID` is a valid Linux POSIX clock identifier.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, ts.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    // SAFETY: `clock_gettime` returned 0, guaranteeing `ts` is fully initialized.
    let ts = unsafe { ts.assume_init() };
    if ts.tv_sec < 0 || ts.tv_nsec < 0 {
        return None;
    }
    Some((ts.tv_sec as u128) * 1_000_000_000u128 + (ts.tv_nsec as u128))
}

#[cfg(not(target_os = "linux"))]
fn thread_cpu_ns() -> Option<u128> {
    None
}

fn elapsed_cpu_ms(start: Option<u128>, end: Option<u128>) -> Option<f64> {
    match (start, end) {
        (Some(a), Some(b)) => Some(b.saturating_sub(a) as f64 / 1_000_000.0),
        _ => None,
    }
}

#[derive(Serialize)]
struct BenchOut {
    name: String,
    parity_ok: bool,
    parity_detail: String,
    off_base_bytes: usize,
    off_explicit_bytes: usize,
    trials: Vec<TrialOut>,
}

#[derive(Serialize)]
struct TrialOut {
    off_base: Vec<f64>,
    off_explicit: Vec<f64>,
    bitexact_clean: Vec<f64>,
    bitexact_active: Vec<f64>,
    off_base_cpu: Vec<Option<f64>>,
    off_explicit_cpu: Vec<Option<f64>>,
    bitexact_clean_cpu: Vec<Option<f64>>,
    bitexact_active_cpu: Vec<Option<f64>>,
    active_t0_insns: u64,
    active_t2_insns: u64,
    active_sink_tainted: bool,
    clean_sink_tainted: bool,
    rwx: usize,
    ok: bool,
    detail: String,
}

fn setup_emu(bytes: &[u8], isa: Arc<CompiledIsa>, iters: u64, mode: &str) -> (Emulator, Arc<Mutex<LinuxUserEnv>>) {
    let (db, rep) = load_bytes(bytes, &LoadOptions::new().with_load_dwarf(false).with_load_dwarf_lines(false)).expect("load");
    let mut emu = Emulator::from_compiled_isa(isa);
    let view = db.view();
    emu.mmu_mut().load_from_program_view(&view).expect("map");
    let sp = emu.isa_info().default_space;
    emu.mmu_mut().map_range(Address::new(sp, DEFAULT_STACK_TOP - 2 * 1024 * 1024), 2 * 1024 * 1024, PagePerm::RW | PagePerm::INIT).expect("stack");
    emu.mmu_mut().map_range(Address::new(sp, SEED_ADDR), 0x1000, PagePerm::RW | PagePerm::INIT).expect("seed");
    emu.mmu_mut().write_bytes(Address::new(sp, SEED_ADDR), &0x1234_5678u64.to_le_bytes()).expect("s0");
    emu.mmu_mut().write_bytes(Address::new(sp, SEED_ADDR + 8), &0x9abc_def0u64.to_le_bytes()).expect("s1");
    emu.mmu_mut().write_bytes(Address::new(sp, SEED_ADDR + 16), &iters.to_le_bytes()).expect("n");
    let mut buf = [0u8; 128];
    for (i, b) in buf.iter_mut().enumerate() { *b = ((i * 29 + 7) & 0xff) as u8; }
    emu.mmu_mut().write_bytes(Address::new(sp, BUF_ADDR), &buf).expect("buf");

    let mut max_end = 0x1000_0000u64;
    for seg in view.segments() {
        if seg.perms.intersects(Perms::RWX) && seg.range.end > max_end { max_end = seg.range.end; }
    }
    let mut linux = LinuxUserEnv::new();
    linux.set_brk_base(max_end + 0x10000);
    let info = emu.isa_info().clone();
    let mut cpu = emu.cpu().clone();
    linux.setup_initial_stack(&mut cpu, emu.mmu_mut(), &info, DEFAULT_STACK_TOP - 0x1000, &["taint"], &[], &[]).expect("stk");
    *emu.cpu_mut() = cpu;
    let entry = rep.entry_points.first().map(|a| a.offset).unwrap_or(rep.base_addr);
    emu.set_pc(Address::new(sp, entry));
    let shared = Arc::new(Mutex::new(linux));
    emu.set_syscall_handler(Some(Box::new(SharedEnv(Arc::clone(&shared)))));

    match mode {
        "off_base" => {}
        "off_explicit" => emu.set_shadow_mode(ShadowTagMode::Off),
        "bitexact_clean" => emu.set_shadow_mode(ShadowTagMode::BitExact),
        "bitexact_active" => {
            emu.set_shadow_mode(ShadowTagMode::BitExact);
            emu.shadow().set_mem_range(SEED_ADDR, 8, 1);
            emu.shadow().set_mem_range(BUF_ADDR, 128, 1);
        }
        other => panic!("unknown mode {other}"),
    }
    (emu, shared)
}

fn run_one(bytes: &[u8], isa: Arc<CompiledIsa>, iters: u64, mode: &str, use_jit: bool) -> RunSample {
    let (mut emu, shared) = setup_emu(bytes, isa, iters, mode);
    if !use_jit {
        let c0 = thread_cpu_ns();
        let t0 = Instant::now();
        let ex = emu.run(500_000_000);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let cpu_ms = elapsed_cpu_ms(c0, thread_cpu_ns());
        let out = String::from_utf8_lossy(shared.lock().expect("lock").stdout()).trim().to_string();
        let sink_tainted = emu.shadow_mut().get_mem_range(SINK_ADDR, 8) != 0;
        return RunSample {
            ms, cpu_ms, insns: emu.icount(), t0_insns: emu.icount(), t2_insns: 0, t2_entries: 0,
            bailouts: 0, code_bytes: 0, sink_tainted, stdout: out, exit: format!("{ex}"), rwx: 0,
        };
    }
    let mut cfg = JitConfig::default();
    cfg.enable_t1 = false;
    cfg.enable_t2 = true;
    cfg.enable_chaining = true;
    cfg.policy = TierPolicy::Deterministic { t1_threshold: u64::MAX, t2_threshold: 0 };
    let mut eng = JitEngine::new(cfg).expect("jit");
    if mode == "off_explicit" {
        eng.set_shadow_mode(ShadowTagMode::Off);
    }
    let c0 = thread_cpu_ns();
    let t0 = Instant::now();
    let ex = eng.run(&mut emu, 5_000_000_000).expect("run");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let cpu_ms = elapsed_cpu_ms(c0, thread_cpu_ns());
    let st = *eng.stats();
    let code_bytes = eng.code_cache().map_or(0, |c| {
        // Sum entry slots via `active_slots`? Use exact `len()` of compiled code in cache via stats.
        let _ = c;
        0usize
    });
    let out = String::from_utf8_lossy(shared.lock().expect("lock").stdout()).trim().to_string();
    let sink_tainted = emu.shadow_mut().get_mem_range(SINK_ADDR, 8) != 0;
    let rwx = eng.check_no_rwx().len() + check_no_rwx().len();
    RunSample {
        ms, cpu_ms, insns: emu.icount(), t0_insns: st.tier0_insns, t2_insns: st.tier2_insns,
        t2_entries: st.tier2_entries, bailouts: st.bailouts, code_bytes: st.active_slots.max(code_bytes),
        sink_tainted, stdout: out, exit: format!("{ex}"), rwx,
    }
}

fn check_off_codegen_bytes(bytes: &[u8], isa: Arc<CompiledIsa>, explicit: bool, sym_pcs: &[u64]) -> usize {
    let (mut emu, _) = setup_emu(bytes, isa, 4, if explicit { "off_explicit" } else { "off_base" });
    let mut cfg = JitConfig::default();
    cfg.enable_t1 = false;
    cfg.enable_t2 = true;
    cfg.enable_chaining = false;
    cfg.policy = TierPolicy::Deterministic { t1_threshold: u64::MAX, t2_threshold: 0 };
    let mut eng = JitEngine::new(cfg).expect("jit");
    if explicit { eng.set_shadow_mode(ShadowTagMode::Off); }
    let ctx = emu.context();
    let digest = emu.spec_digest();
    let _ = eng.run(&mut emu, 100_000).expect("run");
    let cache = eng.code_cache().expect("cache");
    let mut total = 0usize;
    let mut found = 0usize;
    for &pc in sym_pcs {
        let key = gndli_jit::CompactBlockKey::new(pc, ctx, &digest);
        if let Some(blk) = cache.get(&key) {
            total += blk.slot.len();
            found += 1;
        }
    }
    assert!(found >= 2, "expected >= 2 compiled function blocks (got {found})");
    total
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let sleigh_dir = PathBuf::from(&args[1]);
    let cache_dir = PathBuf::from(&args[2]);
    let trials: usize = args[3].parse().expect("trials");
    let runs: usize = args[4].parse().expect("runs");
    let out_json = PathBuf::from(&args[5]);
    let isa = Arc::new(
        LanguageRegistry::load_or_refresh_cached(&sleigh_dir, &cache_dir, "x86:LE:64:default", Some("gcc"))
            .expect("load isa"),
    );

    let mut outputs = Vec::new();
    let modes = ["off_base", "off_explicit", "bitexact_clean", "bitexact_active"];
    for spec in &args[6..] {
        let parts: Vec<&str> = spec.split('|').collect();
        let name = parts[0].to_string();
        let elf_path = PathBuf::from(parts[1]);
        let iters: u64 = parts[2].parse().expect("iters");
        let expect_taint = parts[3] == "1";
        let sym_pcs: Vec<u64> = parts
            .get(4)
            .unwrap_or(&"")
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).expect("pc hex"))
            .collect();
        let bytes = fs::read(&elf_path).expect("read elf");

        let off_base_bytes = check_off_codegen_bytes(&bytes, Arc::clone(&isa), false, &sym_pcs);
        let off_explicit_bytes = check_off_codegen_bytes(&bytes, Arc::clone(&isa), true, &sym_pcs);

        // Exact Tier-0 vs Tier-2 shadow parity check on small iteration count.
        let small = iters.min(8).max(2);
        let ref_t0 = run_one(&bytes, Arc::clone(&isa), small, "bitexact_active", false);
        let got_t2 = run_one(&bytes, Arc::clone(&isa), small, "bitexact_active", true);
        let parity_ok = ref_t0.stdout == got_t2.stdout
            && ref_t0.exit == got_t2.exit
            && ref_t0.sink_tainted == got_t2.sink_tainted
            && got_t2.sink_tainted == expect_taint;
        let parity_detail = if parity_ok {
            format!("t0_sink={} t2_sink={} expect={expect_taint}", ref_t0.sink_tainted, got_t2.sink_tainted)
        } else {
            format!(
                "MISMATCH t0(out={},taint={}) t2(out={},taint={}) expect={expect_taint}",
                ref_t0.stdout, ref_t0.sink_tainted, got_t2.stdout, got_t2.sink_tainted
            )
        };

        let mut trial_outs = Vec::with_capacity(trials);
        for t in 0..trials {
            let mut off_base = Vec::with_capacity(runs);
            let mut off_explicit = Vec::with_capacity(runs);
            let mut bitexact_clean = Vec::with_capacity(runs);
            let mut bitexact_active = Vec::with_capacity(runs);
            let mut off_base_cpu = Vec::with_capacity(runs);
            let mut off_explicit_cpu = Vec::with_capacity(runs);
            let mut bitexact_clean_cpu = Vec::with_capacity(runs);
            let mut bitexact_active_cpu = Vec::with_capacity(runs);
            let mut active_t0 = 0u64;
            let mut active_t2 = 0u64;
            let mut active_sink = false;
            let mut clean_sink = false;
            let mut rwx = 0usize;
            let mut ok = true;
            let mut detail = String::new();
            let mut ref_out: Option<String> = None;

            for r in 0..runs {
                // Rotate mode execution order per (trial, run) to cancel frequency/thermal drift.
                for m_idx in 0..modes.len() {
                    let mode = modes[(m_idx + t + r) % modes.len()];
                    let s = run_one(&bytes, Arc::clone(&isa), iters, mode, true);
                    if s.exit != "syscall exit (0)" {
                        ok = false;
                        detail = format!("{mode} exit={}", s.exit);
                    }
                    match &ref_out {
                        None => ref_out = Some(s.stdout.clone()),
                        Some(prev) if *prev != s.stdout => {
                            ok = false;
                            detail = format!("{mode} stdout mismatch {} != {}", s.stdout, prev);
                        }
                        _ => {}
                    }
                    rwx = rwx.max(s.rwx);
                    match mode {
                        "off_base" => {
                            off_base.push(s.ms);
                            off_base_cpu.push(s.cpu_ms);
                        }
                        "off_explicit" => {
                            off_explicit.push(s.ms);
                            off_explicit_cpu.push(s.cpu_ms);
                        }
                        "bitexact_clean" => {
                            bitexact_clean.push(s.ms);
                            bitexact_clean_cpu.push(s.cpu_ms);
                            clean_sink |= s.sink_tainted;
                        }
                        "bitexact_active" => {
                            bitexact_active.push(s.ms);
                            bitexact_active_cpu.push(s.cpu_ms);
                            active_t0 = s.t0_insns;
                            active_t2 = s.t2_insns;
                            active_sink = s.sink_tainted;
                        }
                        _ => {}
                    }
                }
            }
            if active_sink != expect_taint || clean_sink || rwx != 0 || active_t2 == 0 {
                ok = false;
                if detail.is_empty() {
                    detail = format!("active_sink={active_sink} clean_sink={clean_sink} rwx={rwx} t2={active_t2}");
                }
            }
            trial_outs.push(TrialOut {
                off_base, off_explicit, bitexact_clean, bitexact_active,
                off_base_cpu, off_explicit_cpu, bitexact_clean_cpu, bitexact_active_cpu,
                active_t0_insns: active_t0, active_t2_insns: active_t2,
                active_sink_tainted: active_sink, clean_sink_tainted: clean_sink,
                rwx, ok, detail,
            });
        }
        outputs.push(BenchOut {
            name, parity_ok, parity_detail, off_base_bytes, off_explicit_bytes, trials: trial_outs,
        });
    }
    fs::write(out_json, serde_json::to_string_pretty(&outputs).expect("json")).expect("write");
}
"""


def geomean(vals: list[float]) -> float | None:
    pos = [v for v in vals if v > 0.0]
    return math.exp(sum(math.log(v) for v in pos) / len(pos)) if pos else None


def summarize(samples: list[float]) -> dict[str, float]:
    s = sorted(samples)
    med = statistics.median(s)
    sd = statistics.stdev(s) if len(s) >= 2 else 0.0
    return {"median": med, "stdev": sd, "min": s[0], "max": s[-1]}


def compute_clock_metrics(item: dict[str, Any], suffix: str) -> dict[str, Any] | None:
    """Compute per-workload stats and trial-median ratios for `wall` (`""`) or `cputime` (`"_cpu"`)."""
    keys = (f"off_base{suffix}", f"off_explicit{suffix}", f"bitexact_clean{suffix}", f"bitexact_active{suffix}")
    for tr in item["trials"]:
        if any(x is None for k in keys for x in tr[k]):
            return None
        if statistics.median(tr[keys[0]]) <= 0.0:
            return None
    ob_all = [float(x) for tr in item["trials"] for x in tr[keys[0]]]
    oe_all = [float(x) for tr in item["trials"] for x in tr[keys[1]]]
    cl_all = [float(x) for tr in item["trials"] for x in tr[keys[2]]]
    ac_all = [float(x) for tr in item["trials"] for x in tr[keys[3]]]
    off_trial_ratios = [
        (statistics.median(tr[keys[1]]) / statistics.median(tr[keys[0]]) - 1.0) * 100.0
        for tr in item["trials"]
    ]
    cl_trial_ratios = [
        statistics.median(tr[keys[2]]) / statistics.median(tr[keys[0]])
        for tr in item["trials"]
    ]
    ac_trial_ratios = [
        statistics.median(tr[keys[3]]) / statistics.median(tr[keys[0]])
        for tr in item["trials"]
    ]
    return {
        "off_base_ms": summarize(ob_all),
        "off_explicit_ms": summarize(oe_all),
        "bitexact_clean_ms": summarize(cl_all),
        "bitexact_active_ms": summarize(ac_all),
        "off_overhead_pct": round(statistics.median(off_trial_ratios), 3),
        "clean_ratio_median": round(statistics.median(cl_trial_ratios), 4),
        "clean_ratio_stdev": round(statistics.stdev(cl_trial_ratios) if len(cl_trial_ratios) >= 2 else 0.0, 4),
        "active_ratio_median": round(statistics.median(ac_trial_ratios), 4),
        "active_ratio_stdev": round(statistics.stdev(ac_trial_ratios) if len(ac_trial_ratios) >= 2 else 0.0, 4),
    }


def summarize_clock_group(
    metrics: list[dict[str, Any]], max_active_ratio: float, max_off_overhead_pct: float
) -> dict[str, Any]:
    gm_clean = geomean([m["clean_ratio_median"] for m in metrics])
    gm_active = geomean([m["active_ratio_median"] for m in metrics])
    med_off = statistics.median([m["off_overhead_pct"] for m in metrics])
    strict_ok = gm_active is not None and gm_active <= max_active_ratio and med_off <= max_off_overhead_pct
    return {
        "off_overhead_pct_median": round(med_off, 3),
        "clean_ratio_geomean": round(gm_clean, 4) if gm_clean is not None else None,
        "active_ratio_geomean": round(gm_active, 4) if gm_active is not None else None,
        "strict_ok": strict_ok,
    }


def main(argv: list[str] | None = None) -> int:
    repo = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sleigh-dir", type=Path, default=None)
    ap.add_argument("--isa-cache-dir", type=Path, default=None)
    ap.add_argument("--target-dir", type=Path, default=None)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument(
        "--clock",
        choices=("wall", "cputime"),
        default="wall",
        help="Primary clock for table and --strict gate (`wall` = Instant::now, default; `cputime` = Linux CLOCK_THREAD_CPUTIME_ID). Both are always reported when available.",
    )
    ap.add_argument("--max-active-ratio", type=float, default=1.50)
    ap.add_argument("--max-off-overhead-pct", type=float, default=3.0)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.trials < 1 or args.runs < 1:
        raise SystemExit("[bench_taint] error: --trials and --runs must be >= 1")
    sleigh_raw = (
        str(args.sleigh_dir)
        if args.sleigh_dir
        else (
            os.environ.get("GONDELI_SLEIGH_DIR", "").strip()
            or os.environ.get("GONDELI_GHIDRA_SLA_DIR", "").strip()
        )
    )
    if not sleigh_raw or not Path(sleigh_raw).is_dir():
        raise SystemExit("[bench_taint] error: set --sleigh-dir or $GONDELI_SLEIGH_DIR (fail-closed)")
    sleigh_dir = Path(sleigh_raw).resolve()
    gcc = shutil.which("gcc")
    if not gcc:
        raise SystemExit("[bench_taint] error: gcc not found on PATH (fail-closed)")

    with tempfile.TemporaryDirectory(prefix="gndli-bench-taint-", dir="/tmp") as td:
        tdp = Path(td)
        specs: list[str] = []
        scale = 4 if args.quick else 1
        for name, (body, iters, expect_taint) in WORKLOADS.items():
            c_path = tdp / f"{name}.c"
            elf_path = tdp / f"{name}.elf"
            c_path.write_text(CRT_X64 + body, encoding="utf-8")
            subprocess.run(
                [
                    gcc, "-nostdlib", "-static", "-no-pie", "-ffreestanding", "-fno-builtin",
                    "-fno-stack-protector", "-O2", "-Wl,--build-id=none", str(c_path), "-o", str(elf_path),
                ],
                check=True,
            )
            eff_iters = max(16, iters // scale)
            nm_out = subprocess.check_output(["nm", "-n", "--defined-only", str(elf_path)], text=True)
            sym_pcs = [
                f"0x{ln.split()[0]}"
                for ln in nm_out.splitlines()
                if len(ln.split()) >= 3 and ln.split()[1] in ("T", "t")
            ]
            specs.append(f"{name}|{elf_path}|{eff_iters}|{1 if expect_taint else 0}|{','.join(sym_pcs)}")

        crate_dir = tdp / "runner"
        (crate_dir / "src").mkdir(parents=True)
        lock_src = repo / "Cargo.lock"
        if lock_src.is_file():
            shutil.copy2(lock_src, crate_dir / "Cargo.lock")
        (crate_dir / "Cargo.toml").write_text(
            f"""[package]
name = "gndli-bench-taint-runner"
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
[target.'cfg(target_os = "linux")'.dependencies]
libc = {{ version = "0.2", default-features = false }}
[patch.crates-io]
wazabin-sleigh = {{ path = "{(repo / 'third_party/wazabin-sleigh').as_posix()}" }}
uluru = {{ path = "{(repo / 'third_party/uluru-mit').as_posix()}" }}
""",
            encoding="utf-8",
        )
        (crate_dir / "src" / "main.rs").write_text(RUST_RUNNER, encoding="utf-8")
        target_dir = args.target_dir or (
            Path(os.environ["CARGO_TARGET_DIR"]) if "CARGO_TARGET_DIR" in os.environ else tdp / "target"
        )
        cache_dir = args.isa_cache_dir or (tdp / "isa_cache")
        env = dict(os.environ)
        env["CARGO_TARGET_DIR"] = str(target_dir)
        build_cmd = ["cargo", "build", "--release", "--quiet", "--manifest-path", str(crate_dir / "Cargo.toml")]
        if lock_src.is_file():
            build_cmd.insert(3, "--offline")
        subprocess.run(build_cmd, env=env, check=True)
        runner = target_dir / "release" / "gndli-bench-taint-runner"
        out_json = tdp / "raw.json"
        subprocess.run(
            [str(runner), str(sleigh_dir), str(cache_dir), str(args.trials), str(args.runs), str(out_json), *specs],
            env=env, check=True,
        )
        raw: list[dict[str, Any]] = json.loads(out_json.read_text(encoding="utf-8"))

        print(
            f"{'Workload':<15} {'Off(ms)':>8} {'OffExp%':>8} {'Clean(x)':>13} "
            f"{'Active(x)':>13} {'dBytes':>6} {'T2/T0':>12} {'Parity':<6}"
        )
        print("-" * 88)
        rows: list[dict[str, Any]] = []
        wall_metrics_all: list[dict[str, Any]] = []
        cpu_metrics_all: list[dict[str, Any]] = []
        cpu_available = True
        ok_all = True
        for item in raw:
            wm = compute_clock_metrics(item, "")
            if wm is None:
                raise SystemExit(f"[bench_taint] error: non-positive wall-clock off_base median for {item['name']}")
            cm = compute_clock_metrics(item, "_cpu")
            wall_metrics_all.append(wm)
            if cm is not None:
                cpu_metrics_all.append(cm)
            else:
                cpu_available = False
            if args.clock == "cputime":
                if cm is None:
                    raise SystemExit(
                        "[bench_taint] error: --clock cputime unavailable (requires Linux CLOCK_THREAD_CPUTIME_ID)"
                    )
                pm = cm
            else:
                pm = wm
            s_ob = pm["off_base_ms"]
            off_pct = pm["off_overhead_pct"]
            cl_r = pm["clean_ratio_median"]
            cl_sd = pm["clean_ratio_stdev"]
            ac_r = pm["active_ratio_median"]
            ac_sd = pm["active_ratio_stdev"]
            dbytes = int(item["off_explicit_bytes"]) - int(item["off_base_bytes"])
            trials_ok = all(tr["ok"] for tr in item["trials"])
            t0 = item["trials"][-1]["active_t0_insns"]
            t2 = item["trials"][-1]["active_t2_insns"]
            row_ok = bool(item["parity_ok"]) and trials_ok and dbytes == 0
            if not row_ok:
                ok_all = False
            print(
                f"{item['name']:<15} {s_ob['median']:>8.2f} {off_pct:>+7.2f}% "
                f"{cl_r:>6.3f}+/-{cl_sd:<4.3f}x {ac_r:>6.3f}+/-{ac_sd:<4.3f}x "
                f"{dbytes:>6d} {t2:>7d}/{t0:<4d} {'OK' if row_ok else 'FAIL'}"
            )
            if not row_ok:
                print(f"  detail: parity={item['parity_detail']} trials={[tr['detail'] for tr in item['trials'] if tr['detail']]}")
            rows.append({
                "workload": item["name"],
                "parity_ok": item["parity_ok"],
                "parity_detail": item["parity_detail"],
                **pm,
                "wall": wm,
                "cputime": cm,
                "off_extra_bytes": dbytes,
                "active_t0_insns": t0,
                "active_t2_insns": t2,
                "ok": row_ok,
            })

        wall_sum = summarize_clock_group(wall_metrics_all, args.max_active_ratio, args.max_off_overhead_pct)
        cpu_sum = (
            summarize_clock_group(cpu_metrics_all, args.max_active_ratio, args.max_off_overhead_pct)
            if cpu_available and len(cpu_metrics_all) == len(rows)
            else None
        )
        gm_clean = geomean([r["clean_ratio_median"] for r in rows])
        gm_active = geomean([r["active_ratio_median"] for r in rows])
        med_off = statistics.median([r["off_overhead_pct"] for r in rows])
        passed = sum(1 for r in rows if r["ok"])
        strict_ok = (
            gm_active is not None
            and gm_active <= args.max_active_ratio
            and med_off <= args.max_off_overhead_pct
        )
        if args.strict and not strict_ok:
            ok_all = False
        gm_clean_s = f"{gm_clean:.3f}x" if gm_clean is not None else "n/a"
        gm_active_s = f"{gm_active:.3f}x" if gm_active is not None else "n/a"
        strict_note = (
            f" | strict={'PASS' if strict_ok else 'FAIL'} "
            f"(active_geomean<={args.max_active_ratio:.2f}x, off_median<={args.max_off_overhead_pct:.2f}%)"
            if args.strict
            else ""
        )
        print(
            f"\n[bench_taint] {passed}/{len(rows)} OK | clock={args.clock} | lower ms is better | "
            f"off_overhead_median={med_off:+.2f}% clean_geomean={gm_clean_s} active_geomean={gm_active_s}"
            f"{strict_note}"
        )
        alt_name, alt_sum = ("cputime", cpu_sum) if args.clock == "wall" else ("wall", wall_sum)
        if alt_sum is not None:
            ac_s = f"{alt_sum['clean_ratio_geomean']:.3f}x" if alt_sum["clean_ratio_geomean"] is not None else "n/a"
            aa_s = f"{alt_sum['active_ratio_geomean']:.3f}x" if alt_sum["active_ratio_geomean"] is not None else "n/a"
            print(
                f"[bench_taint] companion clock={alt_name} | "
                f"off_overhead_median={alt_sum['off_overhead_pct_median']:+.2f}% "
                f"clean_geomean={ac_s} active_geomean={aa_s} "
                f"(strict_ok={alt_sum['strict_ok']})"
            )
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(
                    {
                        "ratio_convention": "elapsed_ms / off_base_ms (lower is better)",
                        "clock": args.clock,
                        "trials": args.trials,
                        "runs_per_trial": args.runs,
                        "passed": passed,
                        "total": len(rows),
                        "strict": args.strict,
                        "strict_ok": strict_ok,
                        "max_active_ratio": args.max_active_ratio,
                        "max_off_overhead_pct": args.max_off_overhead_pct,
                        "off_overhead_pct_median": round(med_off, 3),
                        "clean_ratio_geomean": round(gm_clean, 4) if gm_clean is not None else None,
                        "active_ratio_geomean": round(gm_active, 4) if gm_active is not None else None,
                        "wall_summary": wall_sum,
                        "cputime_summary": cpu_sum,
                        "rows": rows,
                    },
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
        return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())

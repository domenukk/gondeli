#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""World, SMP cluster, snapshot, switch, and sanitizer-filter benchmark for Gondeli v2.

Compiles a small offline Rust harness against the workspace `gndli-{core,sleigh,emu,jit,sys}`
crates and measures across repeated runs (reporting medians):
  1. Shared-RAM SMP 1/2/4-core throughput (`ParallelMttcg` + `SharedRamRegion`, RV64)
     - `total_mips`, `per_core_mips`, `speedup_vs_1core`: higher is better
     - `median_ms`: lower is better
  2. `WorldSnapshot` capture / restore / `to_bytes` / `from_bytes` latency & wire size
     - `small` (2 x 16 MiB) and `256mib` (2 x 128 MiB multi-machine, zero-page skipping)
     - `*_ms`, `wire_bytes`: lower is better
  3. Single-core `FastCoreSnapshot` capture / restore latency inside a 4-core machine
     - `capture_us`, `restore_us`: lower is better
  4. `VirtualNetSwitch` learned-unicast frame throughput (64 B and 1500 B Ethernet frames)
     - `frames_per_sec`: higher is better; `ns_per_frame`, `median_ms`: lower is better
  5. `SanitizerFastFilter` clean-access throughput (in-range Bloom & out-of-range bounds)
     - `mchecks_per_sec`: higher is better; `ns_per_check`, `false_positive_rate`: lower is better
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

RATIO_CONVENTIONS: dict[str, str] = {
    "median_ms": "lower is better",
    "capture_ms": "lower is better",
    "restore_ms": "lower is better",
    "to_bytes_ms": "lower is better",
    "from_bytes_ms": "lower is better",
    "capture_us": "lower is better",
    "restore_us": "lower is better",
    "wire_bytes": "lower is better",
    "ns_per_frame": "lower is better",
    "ns_per_check": "lower is better",
    "false_positive_rate": "lower is better",
    "total_mips": "higher is better",
    "per_core_mips": "higher is better",
    "speedup_vs_1core": "total_mips(N) / total_mips(1) (higher is better)",
    "ratio_vs_default_64b": "total_mips(layout, mode, N) / total_mips(default_64b, mode, N) (higher is better)",
    "frames_per_sec": "higher is better",
    "mchecks_per_sec": "higher is better",
}

RUST_RUNNER = r"""#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use gndli_core::Address;
use gndli_emu::{FilterSpan, PagePerm, SanitizerFastFilter, SharedRamRegion};
use gndli_sleigh::{CompiledIsa, Decoder, LanguageRegistry};
use gndli_system::{
    Chip, ChipConfig, ChipId, Machine, NetPortId, ParallelMttcg, SimTime, VcpuState,
    VirtualNetSwitch, WorldRuntime, WorldSharedRamLink, WorldSnapshot, riscv64_virt_map,
    riscv64_virt_with_ram,
};
use serde::Serialize;

const RAM_BASE: u64 = 0x8000_0000;
const SHARED_DATA_BASE: u64 = 0x8001_0000;
const PAGE_SIZE: u64 = 4096;
const MIB: u64 = 1024 * 1024;

// Verified RV64 loop (4 insns/iter):
//   0x00: addi a0, a0, 1      (0x0015_0513)
//   0x04: sd   a0, 0(a1)      (0x00a5_b023)
//   0x08: addi a2, a2, -1     (0xfff6_0613)
//   0x0c: bnez a2, -12        (0xfe06_1ae3)
//   0x10: ebreak              (0x0010_0073)
const RV64_SMP_LOOP: [u32; 5] = [
    0x0015_0513,
    0x00a5_b023,
    0xfff6_0613,
    0xfe06_1ae3,
    0x0010_0073,
];

fn encode_words(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn set_reg(chip: &mut Chip, name: &str, val: u64) {
    let info = chip.emu().isa_info().clone();
    chip.emu_mut()
        .cpu_mut()
        .set_reg(&info, name, u128::from(val))
        .expect("set_reg");
}

fn get_reg(chip: &Chip, name: &str) -> u64 {
    let info = chip.emu().isa_info().clone();
    chip.emu().cpu().get_reg(&info, name).expect("get_reg") as u64
}

#[derive(Serialize)]
struct SmpRow {
    mode: String,
    cores: u32,
    iters_per_core: u64,
    total_insns: u64,
    samples_ms: Vec<f64>,
}

#[derive(Serialize)]
struct SmpBreakdownRow {
    layout: String,
    stride_bytes: u64,
    mode: String,
    cores: u32,
    iters_per_core: u64,
    total_insns: u64,
    samples_ms: Vec<f64>,
}

#[derive(Serialize)]
struct WorldSnapRow {
    label: String,
    mapped_mib: u64,
    dirty_pages_per_machine: u64,
    wire_bytes: usize,
    capture_ms: Vec<f64>,
    restore_ms: Vec<f64>,
    to_bytes_ms: Vec<f64>,
    from_bytes_ms: Vec<f64>,
}

#[derive(Serialize)]
struct FastCoreRow {
    dirty_pages: u64,
    include_peripherals: bool,
    capture_us: Vec<f64>,
    restore_us: Vec<f64>,
}

#[derive(Serialize)]
struct SwitchRow {
    frame_bytes: usize,
    frames: usize,
    samples_ms: Vec<f64>,
}

#[derive(Serialize)]
struct FilterRow {
    regime: String,
    checks: u64,
    false_positives: u64,
    samples_ms: Vec<f64>,
}

#[derive(Serialize)]
struct RawReport {
    smp: Vec<SmpRow>,
    smp_breakdown: Vec<SmpBreakdownRow>,
    world_snapshot: Vec<WorldSnapRow>,
    fast_core_snapshot: Vec<FastCoreRow>,
    virtual_net_switch: Vec<SwitchRow>,
    sanitizer_fast_filter: Vec<FilterRow>,
}

struct SmpRunSpec {
    label: &'static str,
    mode: &'static str,
    use_jit: bool,
    iters: u64,
    cores: u32,
    stride_bytes: u64,
    runs: usize,
}

struct SmpRunResult {
    total_insns: u64,
    samples_ms: Vec<f64>,
}

fn bench_smp_case(isa: &Arc<CompiledIsa>, code: &[u8], spec: &SmpRunSpec) -> SmpRunResult {
    let mut samples = Vec::with_capacity(spec.runs);
    let mut last_insns = 0u64;
    for _ in 0..spec.runs {
        let shared = SharedRamRegion::new(16 * MIB);
        shared.write_bytes(0, code).expect("write loop");
        let mut runner = ParallelMttcg::new();
        runner
            .attach_shared_ram("dram", RAM_BASE, shared.clone())
            .expect("attach shared");
        for cid in 0..spec.cores {
            let mut cfg = ChipConfig::new(ChipId(cid as u16), format!("cpu{cid}"));
            cfg.use_jit = spec.use_jit;
            let dec: Arc<dyn Decoder> = isa.clone();
            let mut chip = Chip::new(cfg, dec).expect("chip");
            let space = chip.default_space();
            chip.emu_mut().set_pc(Address::new(space, RAM_BASE));
            set_reg(&mut chip, "a0", 0);
            set_reg(
                &mut chip,
                "a1",
                SHARED_DATA_BASE + u64::from(cid) * spec.stride_bytes,
            );
            set_reg(&mut chip, "a2", spec.iters);
            runner
                .add_vcpu(cid, chip, VcpuState::Running)
                .expect("add_vcpu");
        }
        let budget = spec.iters.saturating_mul(4).saturating_add(16);
        let t0 = Instant::now();
        let rep = runner.run_rounds(1, budget).expect("run_rounds");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        for cid in 0..spec.cores {
            let mut buf = [0u8; 8];
            shared
                .read_bytes_raw(0x1_0000 + u64::from(cid) * spec.stride_bytes, &mut buf)
                .expect("read counter");
            let got = u64::from_le_bytes(buf);
            assert_eq!(
                got, spec.iters,
                "smp {} {} cores={} cpu{cid} counter mismatch",
                spec.label, spec.mode, spec.cores
            );
        }
        last_insns = rep.total_insns;
        samples.push(ms);
    }
    SmpRunResult {
        total_insns: last_insns,
        samples_ms: samples,
    }
}

struct SmpBenchOutput {
    smp: Vec<SmpRow>,
    breakdown: Vec<SmpBreakdownRow>,
}

fn bench_smp(isa: &Arc<CompiledIsa>, runs: usize, quick: bool) -> SmpBenchOutput {
    const DEFAULT_STRIDE: u64 = 64;
    const SAME_LINE_STRIDE: u64 = 8;
    let code = encode_words(&RV64_SMP_LOOP);
    let mut rows = Vec::new();
    let mut breakdown = Vec::new();
    let modes = [
        ("tier0", false, if quick { 4_000u64 } else { 15_000u64 }),
        ("jit", true, if quick { 20_000u64 } else { 100_000u64 }),
    ];
    for (mode, use_jit, iters) in modes {
        for cores in [1u32, 2, 4] {
            let res = bench_smp_case(
                isa,
                &code,
                &SmpRunSpec {
                    label: "default_64b",
                    mode,
                    use_jit,
                    iters,
                    cores,
                    stride_bytes: DEFAULT_STRIDE,
                    runs,
                },
            );
            rows.push(SmpRow {
                mode: mode.to_string(),
                cores,
                iters_per_core: iters,
                total_insns: res.total_insns,
                samples_ms: res.samples_ms,
            });
        }
    }
    // Breakdown contrasting same cache line (8 B) vs disjoint 4 KiB pages (4096 B) to separate
    // per-page/stripe lock contention from hardware MESI false sharing.
    let layouts = [("same_line", SAME_LINE_STRIDE), ("disjoint_page", PAGE_SIZE)];
    for (layout, stride_bytes) in layouts {
        for (mode, use_jit, iters) in modes {
            for cores in [1u32, 2, 4] {
                let res = bench_smp_case(
                    isa,
                    &code,
                    &SmpRunSpec {
                        label: layout,
                        mode,
                        use_jit,
                        iters,
                        cores,
                        stride_bytes,
                        runs,
                    },
                );
                breakdown.push(SmpBreakdownRow {
                    layout: layout.to_string(),
                    stride_bytes,
                    mode: mode.to_string(),
                    cores,
                    iters_per_core: iters,
                    total_insns: res.total_insns,
                    samples_ms: res.samples_ms,
                });
            }
        }
    }
    SmpBenchOutput {
        smp: rows,
        breakdown,
    }
}

fn build_two_machine_world(
    isa: &Arc<CompiledIsa>,
    ram_mib_each: u64,
    dirty_pages: u64,
    shared_bytes: u64,
) -> (WorldRuntime, SharedRamRegion) {
    let mut world = WorldRuntime::new();
    for (idx, name) in ["srv-a", "srv-b"].iter().enumerate() {
        let dec: Arc<dyn Decoder> = isa.clone();
        let mut m = riscv64_virt_with_ram(dec, ram_mib_each * MIB).expect("board");
        let chip = m.chip_mut(ChipId(0)).expect("chip0");
        for p in 0..dirty_pages {
            let off = riscv64_virt_map::RAM_BASE + p * PAGE_SIZE * 4;
            let pat = ((idx as u64) << 32) | (p.wrapping_mul(0x9e37_79b9) + 1);
            chip.load_phys(off, &pat.to_le_bytes()).expect("seed page");
        }
        world.add_machine(*name, m).expect("add machine");
    }
    world
        .add_switch(VirtualNetSwitch::new("sw0"))
        .expect("add switch");
    let shared = SharedRamRegion::new(shared_bytes);
    shared
        .write_bytes_raw(0, b"WORLD_SNAP_BENCH_SEED")
        .expect("seed shared");
    let link = WorldSharedRamLink {
        name: "cxl0".to_string(),
        size: shared_bytes,
        attachments: Vec::new(),
    };
    world
        .add_world_shared_ram(link, shared.clone())
        .expect("add world shared");
    world.stop_world();
    (world, shared)
}

fn bench_world_snapshots(isa: &Arc<CompiledIsa>, runs: usize) -> Vec<WorldSnapRow> {
    let mut rows = Vec::new();
    let specs = [
        ("small_32mib", 16u64, 4u64, 64 * 1024u64),
        ("large_256mib", 128u64, 16u64, MIB),
    ];
    for (label, ram_each, dirty_pages, shared_bytes) in specs {
        let (mut world, shared) = build_two_machine_world(isa, ram_each, dirty_pages, shared_bytes);
        let base_digest = world.state_digest();
        let mut cap_ms = Vec::with_capacity(runs);
        let mut rest_ms = Vec::with_capacity(runs);
        let mut enc_ms = Vec::with_capacity(runs);
        let mut dec_ms = Vec::with_capacity(runs);
        let mut wire_bytes = 0usize;

        for r in 0..runs {
            let tc = Instant::now();
            let snap = world.snapshot().expect("snapshot");
            cap_ms.push(tc.elapsed().as_secs_f64() * 1000.0);

            let te = Instant::now();
            let bytes = snap.to_bytes().expect("to_bytes");
            enc_ms.push(te.elapsed().as_secs_f64() * 1000.0);
            wire_bytes = bytes.len();

            let td = Instant::now();
            let decoded = WorldSnapshot::from_bytes(&bytes).expect("from_bytes");
            dec_ms.push(td.elapsed().as_secs_f64() * 1000.0);

            let marker = (0xdead_0000_0000_0000u64) | (r as u64 + 1);
            world
                .machine_mut("srv-a")
                .expect("srv-a")
                .chip_mut(ChipId(0))
                .expect("c0")
                .load_phys(riscv64_virt_map::RAM_BASE, &marker.to_le_bytes())
                .expect("mutate");
            shared
                .write_bytes_raw(0, &marker.to_le_bytes())
                .expect("mutate shared");

            let tr = Instant::now();
            world.restore(&snap).expect("restore in-mem");
            rest_ms.push(tr.elapsed().as_secs_f64() * 1000.0);
            assert_eq!(world.state_digest(), base_digest, "{label} in-mem restore digest");

            shared
                .write_bytes_raw(0, b"MUTATED_WIRE_CHECK!!")
                .expect("mutate shared wire");
            world.restore(&decoded).expect("restore wire");
            assert_eq!(world.state_digest(), base_digest, "{label} wire restore digest");
        }
        rows.push(WorldSnapRow {
            label: label.to_string(),
            mapped_mib: ram_each * 2,
            dirty_pages_per_machine: dirty_pages,
            wire_bytes,
            capture_ms: cap_ms,
            restore_ms: rest_ms,
            to_bytes_ms: enc_ms,
            from_bytes_ms: dec_ms,
        });
    }
    rows
}

fn bench_fast_core_snapshot(isa: &Arc<CompiledIsa>, runs: usize, quick: bool) -> Vec<FastCoreRow> {
    let mut machine = Machine::new();
    let shared = SharedRamRegion::new(16 * MIB);
    machine.add_shared_ram("shared", shared).expect("add shared");
    for cid in 0..4u16 {
        let dec: Arc<dyn Decoder> = isa.clone();
        let mut chip = Chip::new(ChipConfig::new(ChipId(cid), format!("cpu{cid}")), dec).expect("chip");
        chip.map_ram(RAM_BASE, 16 * MIB, PagePerm::RWX | PagePerm::INIT)
            .expect("map ram");
        chip.load_phys(RAM_BASE, &[0x5au8; 64]).expect("seed");
        set_reg(&mut chip, "a0", 0x100 + u64::from(cid));
        machine.add_chip(chip).expect("add chip");
        machine
            .attach_shared_ram_to_chip("shared", ChipId(cid), 0x9000_0000)
            .expect("attach shared");
    }
    let mut world = WorldRuntime::new();
    world.add_machine("quad", machine).expect("add quad");
    world.stop_world();

    let samples = if quick { 20 } else { runs.saturating_mul(25).max(50) };
    let mut rows = Vec::new();
    for (dirty_pages, include_periph) in [(1u64, false), (16, false), (1, true)] {
        let mut cap_us = Vec::with_capacity(samples);
        let mut rest_us = Vec::with_capacity(samples);
        let base_snap = world
            .capture_fast_chip("quad", ChipId(0), include_periph)
            .expect("capture base");
        for i in 0..samples {
            let c0 = world
                .machine_mut("quad")
                .expect("quad")
                .chip_mut(ChipId(0))
                .expect("c0");
            for p in 0..dirty_pages {
                let b = [((i + p as usize) & 0xff) as u8; 8];
                c0.load_phys(RAM_BASE + p * PAGE_SIZE, &b).expect("dirty");
            }
            set_reg(c0, "a0", 0xbeef_0000 + i as u64);
            let tr = Instant::now();
            let _pages = world
                .restore_fast_chip("quad", ChipId(0), &base_snap)
                .expect("restore fast");
            rest_us.push(tr.elapsed().as_secs_f64() * 1_000_000.0);

            let tc = Instant::now();
            let _snap = world
                .capture_fast_chip("quad", ChipId(0), include_periph)
                .expect("capture fast");
            cap_us.push(tc.elapsed().as_secs_f64() * 1_000_000.0);
        }
        let quad = world.machine("quad").expect("quad");
        assert_eq!(get_reg(quad.chip(ChipId(0)).expect("c0"), "a0"), 0x100);
        assert_eq!(get_reg(quad.chip(ChipId(1)).expect("c1"), "a0"), 0x101);
        rows.push(FastCoreRow {
            dirty_pages,
            include_peripherals: include_periph,
            capture_us: cap_us,
            restore_us: rest_us,
        });
    }
    rows
}

fn make_eth_frame(dst: [u8; 6], src: [u8; 6], size: usize) -> Vec<u8> {
    let mut frame = vec![0x42u8; size.max(14)];
    frame[0..6].copy_from_slice(&dst);
    frame[6..12].copy_from_slice(&src);
    frame[12] = 0x08;
    frame[13] = 0x00;
    frame
}

fn bench_switch(runs: usize, quick: bool) -> Vec<SwitchRow> {
    let frames = if quick { 4_000usize } else { 20_000usize };
    let batch = 64usize;
    let mac_a = [0x02, 0x00, 0x00, 0x00, 0x00, 0x01];
    let mac_b = [0x02, 0x00, 0x00, 0x00, 0x00, 0x02];
    let mut rows = Vec::new();
    for frame_bytes in [64usize, 1500] {
        let mut samples = Vec::with_capacity(runs);
        let template = make_eth_frame(mac_b, mac_a, frame_bytes);
        let learn_b = make_eth_frame(mac_a, mac_b, 64);
        for _ in 0..runs {
            let mut sw = VirtualNetSwitch::new("bench-sw");
            assert!(sw.add_port(NetPortId(0), "p0", false));
            assert!(sw.add_port(NetPortId(1), "p1", false));
            assert!(sw.enqueue(NetPortId(1), SimTime::ZERO, learn_b.clone()));
            let _w = sw.deliver_due(SimTime::ZERO);
            let _d = sw.drain_port_egress(NetPortId(0));

            let mut now = 1u128;
            let mut delivered = 0usize;
            let t0 = Instant::now();
            let mut sent = 0usize;
            while sent < frames {
                let chunk = (frames - sent).min(batch);
                for _ in 0..chunk {
                    assert!(sw.enqueue(NetPortId(0), SimTime(now), template.clone()));
                }
                let _proc = sw.deliver_due(SimTime(now));
                delivered += sw.drain_port_egress(NetPortId(1)).len();
                sent += chunk;
                now += 1;
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(delivered, frames, "switch dropped frames");
            samples.push(ms);
        }
        rows.push(SwitchRow {
            frame_bytes,
            frames,
            samples_ms: samples,
        });
    }
    rows
}

fn bench_filter(runs: usize, quick: bool) -> Vec<FilterRow> {
    let filter = SanitizerFastFilter::new();
    let spans: Vec<FilterSpan> = (0..1_024u64)
        .map(|i| FilterSpan::new(0x1000_0000 + i * 0x4_0000, 64))
        .collect();
    filter.rebuild_from(spans.iter().copied());
    for sp in &spans {
        assert!(filter.may_need_check(sp.addr, 8), "false negative on inserted span");
    }

    let checks = if quick { 2_000_000u64 } else { 10_000_000u64 };
    let mut rows = Vec::new();
    for (regime, base, stride, mask) in [
        ("in_range_bloom", 0x1000_1000u64, 0x2000u64, 0x0fff_e000u64),
        ("out_of_range_bounds", 0x4000_0000u64, 0x1000u64, 0x0fff_f000u64),
    ] {
        let mut samples = Vec::with_capacity(runs);
        let mut last_fp = 0u64;
        for r in 0..runs {
            let mut fp = 0u64;
            let mut off = (r as u64).wrapping_mul(stride) & mask;
            let t0 = Instant::now();
            for _ in 0..checks {
                let mut addr = base + off;
                if (addr & 0x3_f000) == 0 && regime == "in_range_bloom" {
                    addr += PAGE_SIZE;
                }
                if filter.may_need_check(addr, 8) {
                    fp += 1;
                }
                off = off.wrapping_add(stride) & mask;
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            last_fp = fp;
            samples.push(ms);
        }
        rows.push(FilterRow {
            regime: regime.to_string(),
            checks,
            false_positives: last_fp,
            samples_ms: samples,
        });
    }
    rows
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let sleigh_dir = PathBuf::from(&args[1]);
    let cache_dir = PathBuf::from(&args[2]);
    let runs: usize = args[3].parse().expect("runs");
    let quick = args[4] == "1";
    let out_json = PathBuf::from(&args[5]);

    let isa = Arc::new(
        LanguageRegistry::load_or_refresh_cached(
            &sleigh_dir,
            &cache_dir,
            "RISCV:LE:64:default",
            Some("gcc"),
        )
        .expect("load rv64 isa"),
    );

    let smp_out = bench_smp(&isa, runs, quick);
    let report = RawReport {
        smp: smp_out.smp,
        smp_breakdown: smp_out.breakdown,
        world_snapshot: bench_world_snapshots(&isa, runs),
        fast_core_snapshot: bench_fast_core_snapshot(&isa, runs, quick),
        virtual_net_switch: bench_switch(runs, quick),
        sanitizer_fast_filter: bench_filter(runs, quick),
    };
    fs::write(
        out_json,
        serde_json::to_string_pretty(&report).expect("serialize"),
    )
    .expect("write json");
}
"""


def resolve_sleigh_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        cand = explicit.expanduser().resolve()
        if cand.is_dir():
            return cand
        raise SystemExit(f"[bench_world] sleigh dir does not exist: {cand}")
    for key in ("GONDELI_SLEIGH_DIR", "GONDELI_GHIDRA_SLA_DIR"):
        raw = os.environ.get(key, "").strip()
        if raw and Path(raw).expanduser().is_dir():
            return Path(raw).expanduser().resolve()
    raise SystemExit(
        "[bench_world] set --sleigh-dir or GONDELI_SLEIGH_DIR / GONDELI_GHIDRA_SLA_DIR (fail-closed)"
    )


def summarize(raw: dict[str, Any]) -> dict[str, Any]:
    default_mips: dict[tuple[str, int], float] = {}
    base_mips: dict[str, float] = {}
    smp_out: list[dict[str, Any]] = []
    for row in raw["smp"]:
        med_ms = statistics.median(row["samples_ms"])
        insns = int(row["total_insns"])
        total_mips = (insns / 1_000_000.0) / (med_ms / 1000.0) if med_ms > 0 else 0.0
        cores = int(row["cores"])
        per_core = total_mips / max(1, cores)
        default_mips[(str(row["mode"]), cores)] = total_mips
        if cores == 1:
            base_mips[row["mode"]] = total_mips
        ref = base_mips.get(row["mode"], 0.0)
        smp_out.append({
            "mode": row["mode"],
            "cores": cores,
            "iters_per_core": row["iters_per_core"],
            "total_insns": insns,
            "median_ms": round(med_ms, 3),
            "total_mips": round(total_mips, 3),
            "per_core_mips": round(per_core, 3),
            "speedup_vs_1core": round(total_mips / ref, 3) if ref > 0 else 0.0,
        })

    bd_base_mips: dict[tuple[str, str], float] = {}
    smp_breakdown_out: list[dict[str, Any]] = []
    for row in raw.get("smp_breakdown", []):
        med_ms = statistics.median(row["samples_ms"])
        insns = int(row["total_insns"])
        total_mips = (insns / 1_000_000.0) / (med_ms / 1000.0) if med_ms > 0 else 0.0
        cores = int(row["cores"])
        per_core = total_mips / max(1, cores)
        layout = str(row["layout"])
        mode = str(row["mode"])
        if cores == 1:
            bd_base_mips[(layout, mode)] = total_mips
        ref_1c = bd_base_mips.get((layout, mode), 0.0)
        ref_def = default_mips.get((mode, cores), 0.0)
        smp_breakdown_out.append({
            "layout": layout,
            "stride_bytes": int(row["stride_bytes"]),
            "mode": mode,
            "cores": cores,
            "iters_per_core": row["iters_per_core"],
            "total_insns": insns,
            "median_ms": round(med_ms, 3),
            "total_mips": round(total_mips, 3),
            "per_core_mips": round(per_core, 3),
            "speedup_vs_1core": round(total_mips / ref_1c, 3) if ref_1c > 0 else 0.0,
            "ratio_vs_default_64b": round(total_mips / ref_def, 3) if ref_def > 0 else 0.0,
        })

    snap_out = [
        {
            "label": r["label"],
            "mapped_mib": r["mapped_mib"],
            "dirty_pages_per_machine": r["dirty_pages_per_machine"],
            "wire_bytes": r["wire_bytes"],
            "capture_ms": round(statistics.median(r["capture_ms"]), 3),
            "restore_ms": round(statistics.median(r["restore_ms"]), 3),
            "to_bytes_ms": round(statistics.median(r["to_bytes_ms"]), 3),
            "from_bytes_ms": round(statistics.median(r["from_bytes_ms"]), 3),
        }
        for r in raw["world_snapshot"]
    ]

    fast_out = [
        {
            "dirty_pages": r["dirty_pages"],
            "include_peripherals": r["include_peripherals"],
            "capture_us": round(statistics.median(r["capture_us"]), 3),
            "restore_us": round(statistics.median(r["restore_us"]), 3),
        }
        for r in raw["fast_core_snapshot"]
    ]

    sw_out: list[dict[str, Any]] = []
    for r in raw["virtual_net_switch"]:
        med_ms = statistics.median(r["samples_ms"])
        frames = int(r["frames"])
        fps = frames / (med_ms / 1000.0) if med_ms > 0 else 0.0
        ns_pf = (med_ms * 1_000_000.0) / frames if frames > 0 else 0.0
        sw_out.append({
            "frame_bytes": r["frame_bytes"],
            "frames": frames,
            "median_ms": round(med_ms, 3),
            "frames_per_sec": round(fps, 1),
            "ns_per_frame": round(ns_pf, 1),
        })

    flt_out: list[dict[str, Any]] = []
    for r in raw["sanitizer_fast_filter"]:
        med_ms = statistics.median(r["samples_ms"])
        checks = int(r["checks"])
        fp = int(r["false_positives"])
        mcps = (checks / 1_000_000.0) / (med_ms / 1000.0) if med_ms > 0 else 0.0
        ns_pc = (med_ms * 1_000_000.0) / checks if checks > 0 else 0.0
        flt_out.append({
            "regime": r["regime"],
            "checks": checks,
            "median_ms": round(med_ms, 3),
            "mchecks_per_sec": round(mcps, 2),
            "ns_per_check": round(ns_pc, 2),
            "false_positives": fp,
            "false_positive_rate": round(fp / checks, 6) if checks > 0 else 0.0,
        })

    return {
        "ratio_conventions": RATIO_CONVENTIONS,
        "smp": smp_out,
        "smp_breakdown": smp_breakdown_out,
        "world_snapshot": snap_out,
        "fast_core_snapshot": fast_out,
        "virtual_net_switch": sw_out,
        "sanitizer_fast_filter": flt_out,
    }


def print_report(rep: dict[str, Any]) -> None:
    print("\n=== Shared-RAM SMP Throughput (ParallelMttcg, RV64) ===")
    print("  [higher is better: total_mips, per_core_mips, speedup_vs_1core | lower: median_ms]")
    for r in rep["smp"]:
        print(
            f"  {r['mode']:<5} {r['cores']}c  insns={r['total_insns']:>9d}  "
            f"med={r['median_ms']:8.3f} ms  total={r['total_mips']:7.2f} MIPS  "
            f"per_core={r['per_core_mips']:7.2f} MIPS  speedup={r['speedup_vs_1core']:5.2f}x"
        )

    if rep.get("smp_breakdown"):
        print("\n=== Shared-RAM SMP Layout Breakdown (same_line 8 B vs disjoint_page 4096 B) ===")
        print(
            "  [higher is better: total_mips, per_core_mips, speedup_vs_1core, "
            "ratio_vs_default_64b | lower: median_ms]"
        )
        for r in rep["smp_breakdown"]:
            print(
                f"  {r['layout']:<13} ({r['stride_bytes']:>4d} B)  {r['mode']:<5} {r['cores']}c  "
                f"med={r['median_ms']:8.3f} ms  total={r['total_mips']:7.2f} MIPS  "
                f"speedup={r['speedup_vs_1core']:5.2f}x  vs_64b={r['ratio_vs_default_64b']:5.2f}x"
            )

    print("\n=== WorldSnapshot Multi-Machine Latency [lower is better] ===")
    for r in rep["world_snapshot"]:
        print(
            f"  {r['label']:<13} mapped={r['mapped_mib']:>3d} MiB  dirty={r['dirty_pages_per_machine']:>2d}p/m  "
            f"cap={r['capture_ms']:7.3f} ms  rest={r['restore_ms']:7.3f} ms  "
            f"to_bytes={r['to_bytes_ms']:7.3f} ms  from_bytes={r['from_bytes_ms']:7.3f} ms  "
            f"wire={r['wire_bytes'] / 1024:7.1f} KiB"
        )

    print("\n=== Single-Core FastCoreSnapshot (4-Core Machine) [lower is better] ===")
    for r in rep["fast_core_snapshot"]:
        print(
            f"  dirty={r['dirty_pages']:>2d}p  periph={str(r['include_peripherals']):<5}  "
            f"capture={r['capture_us']:8.3f} us  restore={r['restore_us']:8.3f} us"
        )

    print("\n=== VirtualNetSwitch Throughput [higher frames/s, lower ns/frame] ===")
    for r in rep["virtual_net_switch"]:
        print(
            f"  {r['frame_bytes']:>4d} B  frames={r['frames']:>6d}  med={r['median_ms']:7.3f} ms  "
            f"{r['frames_per_sec']:>11.1f} frames/s  ({r['ns_per_frame']:6.1f} ns/frame)"
        )

    print("\n=== SanitizerFastFilter Clean-Access Throughput [higher Mchecks/s, lower ns/check] ===")
    for r in rep["sanitizer_fast_filter"]:
        print(
            f"  {r['regime']:<20} checks={r['checks']:>9d}  med={r['median_ms']:7.3f} ms  "
            f"{r['mchecks_per_sec']:7.2f} Mchecks/s  ({r['ns_per_check']:5.2f} ns/check)  "
            f"fp={r['false_positives']} ({r['false_positive_rate'] * 100:.4f}%)"
        )


def main(argv: list[str] | None = None) -> int:
    repo = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Benchmark Gondeli v2 world, SMP, snapshot, switch, and filter.")
    ap.add_argument("--sleigh-dir", type=Path, default=None)
    ap.add_argument("--isa-cache-dir", type=Path, default=None)
    ap.add_argument("--target-dir", type=Path, default=None)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.runs < 1:
        raise SystemExit("[bench_world] --runs must be >= 1")
    sleigh_dir = resolve_sleigh_dir(args.sleigh_dir)

    with tempfile.TemporaryDirectory(prefix="gndli-bench-world-", dir="/tmp") as td:
        tdp = Path(td)
        crate_dir = tdp / "runner"
        (crate_dir / "src").mkdir(parents=True)
        lock_src = repo / "Cargo.lock"
        if lock_src.is_file():
            shutil.copy2(lock_src, crate_dir / "Cargo.lock")
        (crate_dir / "Cargo.toml").write_text(
            f"""[package]
name = "gndli-bench-world-runner"
version = "0.1.0"
edition = "2024"
[workspace]
[dependencies]
gndli-core = {{ path = "{(repo / 'crates/gndli-core').as_posix()}" }}
gndli-sleigh = {{ path = "{(repo / 'crates/gndli-sleigh').as_posix()}" }}
gndli-emu = {{ path = "{(repo / 'crates/gndli-emu').as_posix()}" }}
gndli-jit = {{ path = "{(repo / 'crates/gndli-jit').as_posix()}", default-features = false, features = ["cit-runtime", "cranelift"] }}
gndli-system = {{ path = "{(repo / 'crates/gndli-system').as_posix()}" }}
serde = {{ version = "1", features = ["derive"] }}
serde_json = "1"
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
        build_cmd = [
            "cargo", "build", "--release", "--quiet",
            "--manifest-path", str(crate_dir / "Cargo.toml"),
        ]
        if lock_src.is_file():
            build_cmd.insert(3, "--offline")
        subprocess.run(build_cmd, env=env, check=True)
        runner = target_dir / "release" / "gndli-bench-world-runner"
        out_json = tdp / "raw.json"
        subprocess.run(
            [str(runner), str(sleigh_dir), str(cache_dir), str(args.runs), "1" if args.quick else "0", str(out_json)],
            env=env, check=True,
        )
        rep = summarize(json.loads(out_json.read_text(encoding="utf-8")))
        print_report(rep)
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

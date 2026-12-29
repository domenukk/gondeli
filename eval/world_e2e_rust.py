#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Embedded Rust E2E harness invoked by `eval/test_world_e2e.py`.

Covers the full-world, SMP/heterogeneous cluster, cross-core SMC, pause/stop/step-chip,
5-granularity snapshot, multi-server router + `NetLinkProfile`, `NullModemLink`,
`WorldDmaLink` (`SharedIommu` + `SharedFabricFirewall` + auto-wired taint),
`WorldSnapshot` wire round-trip + tamper + `WorldTtdSession` reverse-seek, and
multi-process `WorldPeerBridge` over loopback TCP scenarios.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

RUST_E2E_SRC = r"""#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use gndli_core::Address;
use gndli_emu::{Emulator, EmulatorConfig, PagePerm, SharedRamRegion};
use gndli_sleigh::{CompiledIsa, Decoder, LanguageRegistry};
use gndli_system::{
    AccessKind, AccessPerms, BusFirewall, BusTxn, Chip, ChipCluster, ChipConfig, ChipId, ClusterKind, FirewallAction,
    FirewallPolicy, FirewallRule, Machine, NetLinkProfile, NetPortId, NullModemEndpoint,
    NullModemLink, PeerFrame, RouterPort, SecurityState, SharedFabricFirewall, SharedIommu,
    SharedSmmu, StaticRoute, StreamTableEntry, TaintBoundaryKind, Uart16550,
    UserProcessChipNode, VirtualNetSwitch, VirtualRouter, WorldDmaLink, WorldExit, WorldGateTaintPolicy,
    WorldPeerBridge, WorldRuntime, WorldSharedRamLink, WorldSnapshot,
    WorldTaintTracker, WorldTtdSession, aarch64_virt_map, dual_chip_map, dual_chip_soc,
    riscv64_virt, riscv64_virt_map,
};
use serde::Serialize;

const MIB: u64 = 1024 * 1024;
const RV_RAM: u64 = riscv64_virt_map::RAM_BASE;

// Verified RV64 instructions:
//   addi a0, a0, 1  = 0x0015_0513
//   sd   a0, 0(a1)  = 0x00a5_b023
//   sb   a0, 0(a1)  = 0x00a5_8023
//   j    -8         = 0xff9f_f06f
//   li   a0, 42     = 0x02a0_0513
//   li   a0, 99     = 0x0630_0513
//   nop             = 0x0000_0013
//   ebreak          = 0x0010_0073
const RV_INC_STORE_LOOP: [u32; 3] = [0x0015_0513, 0x00a5_b023, 0xff9f_f06f];
const RV_SMC_INIT: [u32; 3] = [0x02a0_0513, 0x0000_0013, 0xff9f_f06f];
const RV_LI_A0_99: u32 = 0x0630_0513;
const RV_UART_TX_ONE: [u32; 2] = [0x00a5_8023, 0x0010_0073];
const RV_NOP_LOOP: [u32; 1] = [0x0000_006f];

// Verified AArch64 instructions:
//   add x0, x0, #1  = 0x9100_0400
//   str x0, [x1]    = 0xf900_0020
//   b   -8          = 0x17ff_fffe
const A64_INC_STORE_LOOP: [u32; 3] = [0x9100_0400, 0xf900_0020, 0x17ff_fffe];

#[derive(Serialize)]
struct CheckItem {
    name: String,
    ok: bool,
    detail: String,
}

fn enc(words: &[u32]) -> Vec<u8> {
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

fn read_u64_shared(shared: &SharedRamRegion, off: u64) -> u64 {
    let mut buf = [0u8; 8];
    shared.read_bytes_raw(off, &mut buf).expect("read shared");
    u64::from_le_bytes(buf)
}

fn build_rv_smp_machine(
    rv_isa: &Arc<CompiledIsa>,
    cores: u16,
    use_jit: bool,
    code: &[u8],
    with_priv_ram: bool,
) -> (Machine, SharedRamRegion) {
    let mut m = Machine::new();
    let shared = SharedRamRegion::new(16 * MIB);
    shared.write_bytes(0, code).expect("write code");
    m.add_shared_ram("dram", shared.clone()).expect("add shared");
    let mut ids = Vec::new();
    for cid in 0..cores {
        let mut cfg = ChipConfig::new(ChipId(cid), format!("cpu{cid}"));
        cfg.use_jit = use_jit;
        let dec: Arc<dyn Decoder> = rv_isa.clone();
        let mut chip = Chip::new(cfg, dec).expect("chip");
        if with_priv_ram {
            chip.map_ram(0x8200_0000, 64 * 1024, PagePerm::RWX | PagePerm::INIT)
                .expect("map priv");
        }
        let sp = chip.default_space();
        chip.emu_mut().set_pc(Address::new(sp, RV_RAM));
        set_reg(&mut chip, "a0", 0);
        set_reg(&mut chip, "a1", RV_RAM + 0x1_0000 + u64::from(cid) * 64);
        m.add_chip(chip).expect("add chip");
        ids.push(ChipId(cid));
    }
    let cluster = ChipCluster::new("smp", ClusterKind::HomogeneousSmp, ids);
    m.add_cluster(cluster).expect("add cluster");
    m.attach_shared_ram_to_cluster("dram", "smp", RV_RAM)
        .expect("attach cluster shared");
    (m, shared)
}

fn make_ipv4_eth(
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    src_ip: [u8; 4],
    dst_ip: [u8; 4],
    payload: &[u8],
) -> Vec<u8> {
    let mut f = Vec::with_capacity(34 + payload.len());
    f.extend_from_slice(&dst_mac);
    f.extend_from_slice(&src_mac);
    f.extend_from_slice(&0x0800u16.to_be_bytes());
    let total_len = (20 + payload.len()) as u16;
    f.push(0x45);
    f.push(0x00);
    f.extend_from_slice(&total_len.to_be_bytes());
    f.extend_from_slice(&[0, 0, 0, 0, 64, 17, 0, 0]);
    f.extend_from_slice(&src_ip);
    f.extend_from_slice(&dst_ip);
    f.extend_from_slice(payload);
    f
}

fn chk(out: &mut Vec<CheckItem>, name: &str, ok: bool, detail: impl Into<String>) {
    out.push(CheckItem {
        name: name.to_string(),
        ok,
        detail: detail.into(),
    });
}

fn test_smp_and_hetero(out: &mut Vec<CheckItem>, rv: &Arc<CompiledIsa>, a64: &Arc<CompiledIsa>) {
    let code = enc(&RV_INC_STORE_LOOP);
    for cores in [2u16, 4u16] {
        let (m, shared) = build_rv_smp_machine(rv, cores, false, &code, false);
        let mut w = WorldRuntime::new();
        w.add_machine("smp", m).expect("add");
        let _rep = w.run_quanta(2).expect("run");
        let mut all_ok = true;
        let mut vals = Vec::new();
        for cid in 0..cores {
            let v = read_u64_shared(&shared, 0x1_0000 + u64::from(cid) * 64);
            let mut peer_buf = [0u8; 8];
            let peer = ChipId((cid + 1) % cores);
            w.machine("smp")
                .expect("m")
                .chip(peer)
                .expect("peer")
                .read_phys(RV_RAM + 0x1_0000 + u64::from(cid) * 64, &mut peer_buf)
                .expect("peer read");
            let pv = u64::from_le_bytes(peer_buf);
            if v == 0 || pv != v {
                all_ok = false;
            }
            vals.push(v);
        }
        chk(
            out,
            &format!("smp_{cores}core_coherent"),
            all_ok,
            format!("vals={vals:?}"),
        );
    }

    // Heterogeneous AP (AArch64) + coprocessor (RISC-V64) sharing coherent SharedRamRegion.
    let mut soc = dual_chip_soc(a64.clone(), rv.clone())
        .expect("dual_chip_soc");
    let shared = SharedRamRegion::new(64 * 1024);
    soc.add_shared_ram("ipc_dram", shared.clone())
        .expect("add shared");
    let cl = ChipCluster::new(
        "hetero",
        ClusterKind::Heterogeneous,
        vec![dual_chip_map::AP_CHIP, dual_chip_map::COPROC_CHIP],
    );
    soc.add_cluster(cl).expect("add hetero");
    soc.attach_shared_ram_to_cluster("ipc_dram", "hetero", 0x6000_0000)
        .expect("attach hetero");
    let ap_code = enc(&A64_INC_STORE_LOOP);
    let rv_code = enc(&RV_INC_STORE_LOOP);
    {
        let ap = soc.chip_mut(dual_chip_map::AP_CHIP).expect("ap");
        ap.load_phys(aarch64_virt_map::RAM_BASE, &ap_code).expect("ap load");
        let sp = ap.default_space();
        ap.emu_mut()
            .set_pc(Address::new(sp, aarch64_virt_map::RAM_BASE));
        set_reg(ap, "x0", 10);
        set_reg(ap, "x1", 0x6000_0000);
    }
    {
        let cp = soc.chip_mut(dual_chip_map::COPROC_CHIP).expect("cp");
        cp.load_phys(RV_RAM, &rv_code).expect("cp load");
        let sp = cp.default_space();
        cp.emu_mut().set_pc(Address::new(sp, RV_RAM));
        set_reg(cp, "a0", 100);
        set_reg(cp, "a1", 0x6000_0040);
    }
    let mut w = WorldRuntime::new();
    w.add_machine("soc", soc).expect("add soc");
    let _rep = w.run_quanta(2).expect("run soc");
    let v_ap = read_u64_shared(&shared, 0);
    let v_cp = read_u64_shared(&shared, 0x40);
    chk(
        out,
        "hetero_cluster_shared_ram",
        v_ap > 10 && v_cp > 100,
        format!("ap={v_ap} cp={v_cp}"),
    );
}

fn test_cross_core_smc(out: &mut Vec<CheckItem>, rv: &Arc<CompiledIsa>) {
    let init_code = enc(&RV_SMC_INIT);
    let (m, shared) = build_rv_smp_machine(rv, 2, true, &init_code, false);
    let mut w = WorldRuntime::new();
    w.add_machine("smc", m).expect("add smc");
    w.pause_chip("smc", ChipId(0)).expect("pause c0");
    let _r1 = w.run_quanta(2).expect("run 1");
    let before = get_reg(w.machine("smc").expect("m").chip(ChipId(1)).expect("c1"), "a0");
    let ep_before = shared.smc_epoch();

    // Core 0 writes patched instruction `li a0, 99` into shared code page.
    {
        let c0 = w.machine_mut("smc").expect("m").chip_mut(ChipId(0)).expect("c0");
        let sp = c0.default_space();
        c0.emu_mut()
            .mmu_mut()
            .write_bytes(Address::new(sp, RV_RAM), &RV_LI_A0_99.to_le_bytes())
            .expect("patch");
    }
    let ep_after = shared.smc_epoch();
    let _r2 = w.run_quanta(2).expect("run 2");
    let after = get_reg(w.machine("smc").expect("m").chip(ChipId(1)).expect("c1"), "a0");
    chk(
        out,
        "cross_core_smc_invalidation",
        before == 42 && after == 99 && ep_after > ep_before,
        format!("before={before} after={after} epoch={ep_before}->{ep_after}"),
    );
}

fn test_pause_stop_step_and_snapshots(out: &mut Vec<CheckItem>, rv: &Arc<CompiledIsa>) {
    let code = enc(&RV_INC_STORE_LOOP);
    let (m, shared) = build_rv_smp_machine(rv, 2, false, &code, true);
    let mut w = WorldRuntime::new();
    w.add_machine("smp", m).expect("add");
    let _r0 = w.run_quanta(1).expect("warmup");

    let c0_ic0 = w.machine("smp").expect("m").chip(ChipId(0)).expect("c0").emu().icount();
    let c1_ic0 = w.machine("smp").expect("m").chip(ChipId(1)).expect("c1").emu().icount();
    w.pause_chip("smp", ChipId(1)).expect("pause c1");
    let _r1 = w.run_quanta(2).expect("run paused");
    let c0_ic1 = w.machine("smp").expect("m").chip(ChipId(0)).expect("c0").emu().icount();
    let c1_ic1 = w.machine("smp").expect("m").chip(ChipId(1)).expect("c1").emu().icount();
    chk(
        out,
        "pause_one_core_peers_run",
        c0_ic1 > c0_ic0 && c1_ic1 == c1_ic0,
        format!("c0:{c0_ic0}->{c0_ic1} c1:{c1_ic0}->{c1_ic1}"),
    );

    w.resume_chip("smp", ChipId(1)).expect("resume c1");
    w.stop_world();
    let t_stopped = w.time().now();
    let rs = w.run_quanta(5).expect("run stopped");
    let c0_ic2 = w.machine("smp").expect("m").chip(ChipId(0)).expect("c0").emu().icount();
    let c1_ic2 = w.machine("smp").expect("m").chip(ChipId(1)).expect("c1").emu().icount();
    chk(
        out,
        "stop_world_blocks_run",
        w.is_world_stopped()
            && rs.exit == WorldExit::Stopped
            && rs.quanta_executed == 0
            && w.time().now() == t_stopped
            && c0_ic2 == c0_ic1
            && c1_ic2 == c1_ic1,
        format!("exit={:?} q={}", rs.exit, rs.quanta_executed),
    );

    let _sx = w.step_chip_isolated("smp", ChipId(0), 6).expect("step c0");
    let c0_ic3 = w.machine("smp").expect("m").chip(ChipId(0)).expect("c0").emu().icount();
    let c1_ic3 = w.machine("smp").expect("m").chip(ChipId(1)).expect("c1").emu().icount();
    chk(
        out,
        "step_chip_isolated",
        c0_ic3 == c0_ic2 + 6 && c1_ic3 == c1_ic2 && w.time().now() == t_stopped,
        format!("c0:{c0_ic2}->{c0_ic3} c1:{c1_ic2}->{c1_ic3}"),
    );

    let sw_rep = w.step_world(2).expect("step_world");
    chk(
        out,
        "step_world_preserves_stopped",
        sw_rep.quanta_executed == 2 && w.is_world_stopped() && w.time().now() > t_stopped,
        format!("q={} stopped={}", sw_rep.quanta_executed, w.is_world_stopped()),
    );

    // Per-core and per-cluster snapshot isolation.
    {
        let m = w.machine_mut("smp").expect("m");
        m.chip_mut(ChipId(0))
            .expect("c0")
            .load_phys(0x8200_0000, &0x1111_1111u32.to_le_bytes())
            .expect("p0");
        m.chip_mut(ChipId(1))
            .expect("c1")
            .load_phys(0x8200_0000, &0x2222_2222u32.to_le_bytes())
            .expect("p1");
    }
    shared
        .write_bytes_raw(0x2_0000, &0xaaaa_aaaau32.to_le_bytes())
        .expect("sh0");
    let chip_snap = w.snapshot_chip("smp", ChipId(0)).expect("snap chip");
    let cl_snap = w.snapshot_cluster("smp", "smp").expect("snap cluster");

    {
        let m = w.machine_mut("smp").expect("m");
        m.chip_mut(ChipId(0))
            .expect("c0")
            .load_phys(0x8200_0000, &0xdead_beefu32.to_le_bytes())
            .expect("p0m");
        m.chip_mut(ChipId(1))
            .expect("c1")
            .load_phys(0x8200_0000, &0xbeef_cafeu32.to_le_bytes())
            .expect("p1m");
    }
    shared
        .write_bytes_raw(0x2_0000, &0xbbbb_bbbbu32.to_le_bytes())
        .expect("shm");

    w.restore_chip("smp", ChipId(0), &chip_snap)
        .expect("restore chip");
    let mut b0 = [0u8; 4];
    let mut b1 = [0u8; 4];
    let mut bs = [0u8; 4];
    w.machine("smp").expect("m").chip(ChipId(0)).expect("c0").read_phys(0x8200_0000, &mut b0).expect("r0");
    w.machine("smp").expect("m").chip(ChipId(1)).expect("c1").read_phys(0x8200_0000, &mut b1).expect("r1");
    shared.read_bytes_raw(0x2_0000, &mut bs).expect("rs");
    chk(
        out,
        "snapshot_chip_leaves_peers_and_shared_intact",
        u32::from_le_bytes(b0) == 0x1111_1111
            && u32::from_le_bytes(b1) == 0xbeef_cafe
            && u32::from_le_bytes(bs) == 0xbbbb_bbbb,
        format!(
            "c0={:#x} c1={:#x} sh={:#x}",
            u32::from_le_bytes(b0),
            u32::from_le_bytes(b1),
            u32::from_le_bytes(bs)
        ),
    );

    w.restore_cluster("smp", &cl_snap).expect("restore cluster");
    w.machine("smp").expect("m").chip(ChipId(0)).expect("c0").read_phys(0x8200_0000, &mut b0).expect("r0");
    w.machine("smp").expect("m").chip(ChipId(1)).expect("c1").read_phys(0x8200_0000, &mut b1).expect("r1");
    shared.read_bytes_raw(0x2_0000, &mut bs).expect("rs");
    chk(
        out,
        "snapshot_cluster_restores_all_members_and_shared",
        u32::from_le_bytes(b0) == 0x1111_1111
            && u32::from_le_bytes(b1) == 0x2222_2222
            && u32::from_le_bytes(bs) == 0xaaaa_aaaa,
        format!(
            "c0={:#x} c1={:#x} sh={:#x}",
            u32::from_le_bytes(b0),
            u32::from_le_bytes(b1),
            u32::from_le_bytes(bs)
        ),
    );
}

fn make_idle_user_node(rv: &Arc<CompiledIsa>, id: u16, name: &str) -> UserProcessChipNode {
    let mut emu = Emulator::new(rv.clone(), EmulatorConfig::default());
    let sp = emu.isa_info().default_space;
    emu.mmu_mut()
        .map_range(Address::new(sp, 0x10000), 4096, PagePerm::RWX | PagePerm::INIT)
        .expect("map");
    emu.mmu_mut()
        .write_bytes(Address::new(sp, 0x10000), &enc(&RV_NOP_LOOP))
        .expect("write");
    emu.set_pc(Address::new(sp, 0x10000));
    UserProcessChipNode::new(ChipId(id), name, emu)
}

fn test_router_and_link_profiles(out: &mut Vec<CheckItem>, rv: &Arc<CompiledIsa>) {
    let q_ps = 1_000_000u128;
    let mut w = WorldRuntime::with_quantum_ps(q_ps);
    w.set_prng_seed(0x1234_5678);
    w.add_user_node("client", make_idle_user_node(rv, 0, "client"))
        .expect("client");
    w.add_user_node("server", make_idle_user_node(rv, 1, "server"))
        .expect("server");
    w.add_switch(VirtualNetSwitch::new("sw_a")).expect("sw_a");
    w.add_switch(VirtualNetSwitch::new("sw_b")).expect("sw_b");
    w.connect_user_node("sw_a", NetPortId(0), "client", false)
        .expect("conn c");
    w.connect_user_node("sw_b", NetPortId(0), "server", false)
        .expect("conn s");
    let mac_c = [0x02, 0, 0, 0, 1, 1];
    let mac_s = [0x02, 0, 0, 0, 2, 2];
    let mac_ra = [0x02, 0, 0, 0, 1, 0xfe];
    let mac_rb = [0x02, 0, 0, 0, 2, 0xfe];
    let router = VirtualRouter {
        name: "r0".to_string(),
        ports: vec![
            RouterPort { switch: "sw_a".to_string(), port: NetPortId(1), mac: mac_ra, vlan_id: None },
            RouterPort { switch: "sw_b".to_string(), port: NetPortId(1), mac: mac_rb, vlan_id: None },
        ],
        routes: vec![
            StaticRoute {
                dst_mac: [0; 6],
                dst_ip_prefix: Some([10, 0, 2, 0]),
                prefix_len: 24,
                egress_switch: "sw_b".to_string(),
                next_hop_mac: mac_s,
            },
            StaticRoute {
                dst_mac: [0; 6],
                dst_ip_prefix: Some([10, 0, 1, 0]),
                prefix_len: 24,
                egress_switch: "sw_a".to_string(),
                next_hop_mac: mac_c,
            },
        ],
        forwarded: 0,
    };
    w.add_router(router).expect("add router");

    let pkt = make_ipv4_eth(mac_ra, mac_c, [10, 0, 1, 2], [10, 0, 2, 2], b"HELLO_ROUTED");
    assert!(w.user_node_mut("client").expect("c").push_tx_frame(pkt.clone()));
    let _r = w.run_quanta(2).expect("route");
    let rx = w.user_node_mut("server").expect("s").pop_rx_frame();
    let routed_ok = rx.as_ref().is_some_and(|f| {
        f.len() >= 34 && f[0..6] == mac_s && f[6..12] == mac_rb && &f[34..] == b"HELLO_ROUTED"
    });
    chk(out, "router_l3_forwarding", routed_ok, format!("rx_len={:?}", rx.as_ref().map(Vec::len)));

    // Latency profile: delay by 3 quanta.
    w.set_link_profile(
        "sw_a",
        NetPortId(0),
        NetLinkProfile { latency_ps: q_ps * 3, ..Default::default() },
    )
    .expect("set latency");
    assert!(w.user_node_mut("client").expect("c").push_tx_frame(pkt.clone()));
    let _r1 = w.run_quanta(1).expect("q1");
    let early = w.user_node_mut("server").expect("s").pop_rx_frame();
    let _r2 = w.run_quanta(4).expect("q4");
    let late = w.user_node_mut("server").expect("s").pop_rx_frame();
    chk(
        out,
        "link_profile_latency",
        early.is_none() && late.is_some(),
        format!("early={} late={}", early.is_some(), late.is_some()),
    );

    // 100% drop profile.
    w.set_link_profile(
        "sw_a",
        NetPortId(0),
        NetLinkProfile { drop_bps: 10_000, ..Default::default() },
    )
    .expect("set drop");
    assert!(w.user_node_mut("client").expect("c").push_tx_frame(pkt.clone()));
    let _r3 = w.run_quanta(2).expect("drop");
    chk(
        out,
        "link_profile_drop_100pct",
        w.user_node_mut("server").expect("s").pop_rx_frame().is_none(),
        "",
    );

    // Partition toggle: cut blocks, heal resumes.
    w.set_link_profile("sw_a", NetPortId(0), NetLinkProfile::default())
        .expect("reset prof");
    w.partition_link("sw_a", NetPortId(0), true).expect("cut");
    assert!(w.user_node_mut("client").expect("c").push_tx_frame(
        make_ipv4_eth(mac_ra, mac_c, [10, 0, 1, 2], [10, 0, 2, 2], b"BLOCKED")
    ));
    let _r4 = w.run_quanta(2).expect("cut run");
    let blocked = w.user_node_mut("server").expect("s").pop_rx_frame().is_none();
    w.partition_link("sw_a", NetPortId(0), false).expect("heal");
    assert!(w.user_node_mut("client").expect("c").push_tx_frame(
        make_ipv4_eth(mac_ra, mac_c, [10, 0, 1, 2], [10, 0, 2, 2], b"HEALED")
    ));
    let _r5 = w.run_quanta(2).expect("heal run");
    let healed = w
        .user_node_mut("server")
        .expect("s")
        .pop_rx_frame()
        .is_some_and(|f| f.len() >= 34 && &f[34..] == b"HEALED");
    chk(
        out,
        "link_profile_partition_toggle",
        blocked && healed,
        format!("blocked={blocked} healed={healed}"),
    );
}

fn test_null_modem_dma_taint_and_ttd(out: &mut Vec<CheckItem>, rv: &Arc<CompiledIsa>) {
    let mut w = WorldRuntime::with_quantum_ps(1_000_000);
    let tracker = Arc::new(Mutex::new(WorldTaintTracker::new(
        WorldGateTaintPolicy::audit_only(),
    )));
    w.attach_taint_tracker(Some(Arc::clone(&tracker)));

    let mut ma = riscv64_virt(rv.clone()).expect("ma");
    {
        let c = ma.chip_mut(ChipId(0)).expect("c");
        c.load_phys(RV_RAM, &enc(&RV_UART_TX_ONE)).expect("load tx");
        c.load_phys(RV_RAM + 0x1000, b"DMA_PAYLOAD_1234").expect("load dma");
        let sp = c.default_space();
        c.emu_mut().set_pc(Address::new(sp, RV_RAM));
        set_reg(c, "a0", u64::from(b'Z'));
        set_reg(c, "a1", riscv64_virt_map::UART_BASE);
    }
    let mut mb = riscv64_virt(rv.clone()).expect("mb");
    {
        let c = mb.chip_mut(ChipId(0)).expect("c");
        c.set_security(SecurityState::Secure);
        c.load_phys(RV_RAM, &enc(&RV_INC_STORE_LOOP)).expect("load loop");
        let sp = c.default_space();
        c.emu_mut().set_pc(Address::new(sp, RV_RAM));
        set_reg(c, "a0", 0);
        set_reg(c, "a1", RV_RAM + 0x4000);
    }
    let smmu = SharedSmmu::new("smmu0", 128);
    smmu.configure_stream(7, StreamTableEntry::bypass())
        .expect("cfg stream 7");
    mb.add_iommu("iommu0", SharedIommu::from_smmu(smmu));
    let mut fw = BusFirewall::new(FirewallPolicy::DefaultAllow);
    fw.add_rule(FirewallRule::new(
        "deny_carveout",
        RV_RAM + 0x2000,
        4096,
        AccessPerms::RWX,
        FirewallAction::Deny,
    ));
    mb.set_fabric_firewall(Some(SharedFabricFirewall::from_firewall(fw)));

    w.add_machine("node_a", ma).expect("add a");
    w.add_machine("node_b", mb).expect("add b");
    w.add_null_modem(NullModemLink {
        name: "nm0".to_string(),
        a: NullModemEndpoint { machine: "node_a".to_string(), chip: ChipId(0) },
        b: NullModemEndpoint { machine: "node_b".to_string(), chip: ChipId(0) },
        bytes_a_to_b: 0,
        bytes_b_to_a: 0,
    })
    .expect("add nm");
    w.add_dma_link(WorldDmaLink {
        name: "dma_ok".to_string(),
        src_machine: "node_a".to_string(),
        src_chip: ChipId(0),
        dst_machine: "node_b".to_string(),
        dst_chip: ChipId(0),
        dst_iommu: "iommu0".to_string(),
        stream_id: 7,
        security: SecurityState::NonSecure,
        transfers: 0,
        bytes_transferred: 0,
    })
    .expect("dma_ok");
    w.add_dma_link(WorldDmaLink {
        name: "dma_bad".to_string(),
        src_machine: "node_a".to_string(),
        src_chip: ChipId(0),
        dst_machine: "node_b".to_string(),
        dst_chip: ChipId(0),
        dst_iommu: "iommu0".to_string(),
        stream_id: 99,
        security: SecurityState::NonSecure,
        transfers: 0,
        bytes_transferred: 0,
    })
    .expect("dma_bad");

    let shared = SharedRamRegion::new(64 * 1024);
    shared.write_bytes_raw(0, b"WORLD_SHM_OK").expect("shm");
    w.add_world_shared_ram(
        WorldSharedRamLink { name: "wshm".to_string(), size: 64 * 1024, attachments: Vec::new() },
        shared.clone(),
    )
    .expect("add wshm");

    // Step 1 quantum so node_a emits 'Z' over UART null-modem to node_b.
    let _r = w.step_machine_isolated("node_a", 1).expect("step a");
    let _rw = w.run_quanta(1).expect("pump nm");
    let rx_byte = w
        .machine("node_b")
        .expect("b")
        .chip(ChipId(0))
        .expect("c")
        .bus()
        .device_as::<Uart16550>(riscv64_virt_map::UART_BASE)
        .map(Uart16550::rx_len)
        .unwrap_or(0);
    let mut rx_buf = [0u8; 1];
    let txn = BusTxn::cpu(
        ChipId(0),
        riscv64_virt_map::UART_BASE,
        1,
        AccessKind::Read,
        SecurityState::Secure,
        1,
    );
    let read_ok = w
        .machine_mut("node_b")
        .expect("b")
        .chip_mut(ChipId(0))
        .expect("c")
        .bus_mut()
        .read(&txn, &mut rx_buf)
        .is_ok();
    let read_val = rx_buf[0];
    chk(
        out,
        "null_modem_uart_cross_connect",
        rx_byte >= 1 && read_ok && read_val == b'Z',
        format!("rx_len={rx_byte} ok={read_ok} byte={read_val:#x}"),
    );

    // Pause node_a so TTD runs smoothly on node_b.
    w.pause_machine("node_a").expect("pause a");

    // Cross-machine DMA through SharedIommu + SharedFabricFirewall + auto-wired taint.
    let dma_ok = w
        .dma_link_transfer("dma_ok", RV_RAM + 0x1000, RV_RAM + 0x1000, 16)
        .is_ok();
    let mut dst_buf = [0u8; 16];
    w.machine("node_b")
        .expect("b")
        .chip(ChipId(0))
        .expect("c")
        .read_phys(RV_RAM + 0x1000, &mut dst_buf)
        .expect("read dst");
    let dma_fw_denied = w
        .dma_link_transfer("dma_ok", RV_RAM + 0x1000, RV_RAM + 0x2000, 16)
        .is_err();
    let dma_iommu_denied = w
        .dma_link_transfer("dma_bad", RV_RAM + 0x1000, RV_RAM + 0x1000, 16)
        .is_err();
    let taint_events = tracker
        .lock()
        .expect("lock")
        .events()
        .iter()
        .filter(|e| matches!(e.kind, TaintBoundaryKind::DmaStream { stream_id: 7, is_write: true }))
        .count();
    chk(
        out,
        "world_dma_iommu_firewall",
        dma_ok && &dst_buf == b"DMA_PAYLOAD_1234" && dma_fw_denied && dma_iommu_denied,
        format!("ok={dma_ok} fw_deny={dma_fw_denied} iommu_deny={dma_iommu_denied}"),
    );
    chk(
        out,
        "world_auto_wired_taint",
        taint_events >= 1,
        format!("dma_taint_events={taint_events}"),
    );

    // TTD record + stop_world + WorldSnapshot to_bytes/from_bytes + tamper + exact restore + reverse seek.
    let mut ttd = WorldTtdSession::new(&mut w, 2).expect("ttd");
    let _r2 = ttd.record_quanta(&mut w, 2).expect("rec 2");
    let t2 = ttd.current_time();
    let d2 = w.state_digest();
    let _r4 = ttd.record_quanta(&mut w, 4).expect("rec 4");
    let d6_running = w.state_digest();

    w.stop_world();
    let d6_stopped = w.state_digest();
    let snap = w.snapshot().expect("snap");
    let bytes = snap.to_bytes().expect("to_bytes");
    let mut tampered = bytes.clone();
    let mid = tampered.len() / 2;
    tampered[mid] ^= 0x01;
    let tamper_rejected = WorldSnapshot::from_bytes(&tampered).is_err();

    shared.write_bytes_raw(0, b"CORRUPTED!!!").expect("mut");
    w.machine_mut("node_b")
        .expect("b")
        .chip_mut(ChipId(0))
        .expect("c")
        .load_phys(RV_RAM + 0x1000, &[0u8; 16])
        .expect("mut b");
    w.start_world();
    let decoded = WorldSnapshot::from_bytes(&bytes).expect("from_bytes");
    w.restore(&decoded).expect("restore");
    let restored_ok = w.state_digest() == d6_stopped && w.is_world_stopped();
    chk(
        out,
        "world_snapshot_wire_roundtrip_and_tamper",
        d6_running != d2 && tamper_rejected && restored_ok,
        format!("bytes={} tamper_rej={tamper_rejected} restored={restored_ok}", bytes.len()),
    );

    ttd.seek_time(&mut w, t2).expect("seek t2");
    chk(
        out,
        "world_ttd_reverse_seek",
        w.time().now() == t2 && w.state_digest() == d2,
        format!("t={} want={}", w.time().now().0, t2.0),
    );
}

fn run_peer_client(port: u16) -> i32 {
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().expect("addr");
    let bridge = WorldPeerBridge::connect_tcp(addr, false).expect("connect");
    let mut w = WorldRuntime::new();
    w.add_ipc_channel("ipc0", "", "").expect("ipc");
    w.add_peer_bridge(bridge);
    let mut saw_msg = false;
    let mut saw_stopped = false;
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        let _n = w.poll_peer_bridges().expect("poll");
        if w.ipc_channel("ipc0")
            .and_then(|c| c.queue.front())
            .is_some_and(|m| m == b"CROSS_PROC_PING")
        {
            saw_msg = true;
        }
        if w.is_world_stopped() {
            saw_stopped = true;
        } else if saw_msg && saw_stopped {
            return 0;
        }
        thread::sleep(Duration::from_millis(5));
    }
    2
}

fn test_multiprocess_peer_bridge(out: &mut Vec<CheckItem>) {
    let non_loop: SocketAddr = "203.0.113.1:9".parse().expect("addr");
    let refused_non_loopback = WorldPeerBridge::connect_tcp(non_loop, false).is_err();
    let listener = WorldPeerBridge::bind_tcp_loopback(0).expect("bind");
    let port = listener.local_addr().expect("local_addr").port();
    let exe = env::current_exe().expect("exe");
    let mut child = Command::new(exe)
        .arg("--peer-client")
        .arg(port.to_string())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn peer child");

    let (stream, _peer_addr) = listener.accept().expect("accept");
    let mut parent = WorldPeerBridge::from_tcp(stream).expect("from_tcp");
    parent
        .send(&PeerFrame::IpcMsg {
            channel: "ipc0".to_string(),
            data: b"CROSS_PROC_PING".to_vec(),
        })
        .expect("send ipc");
    parent.send(&PeerFrame::Stop).expect("send stop");
    parent
        .send(&PeerFrame::SnapshotReq { id: 42 })
        .expect("send snap req");

    let mut got_done = false;
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline && !got_done {
        for frame in parent.try_recv().expect("recv") {
            if frame == (PeerFrame::SnapshotDone { id: 42, ok: true }) {
                got_done = true;
            }
        }
        thread::sleep(Duration::from_millis(5));
    }
    if got_done {
        parent.send(&PeerFrame::Start).expect("send start");
    }
    let status = child.wait().expect("wait");
    chk(
        out,
        "multiprocess_peer_bridge_loopback",
        refused_non_loopback && got_done && status.success(),
        format!("refused_non_loop={refused_non_loopback} snap_done={got_done} child_rc={:?}", status.code()),
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.get(1).map(String::as_str) == Some("--peer-client") {
        let port: u16 = args[2].parse().expect("port");
        std::process::exit(run_peer_client(port));
    }
    let sleigh_dir = PathBuf::from(&args[1]);
    let cache_dir = PathBuf::from(&args[2]);
    let out_json = PathBuf::from(&args[3]);
    let rv = Arc::new(
        LanguageRegistry::load_or_refresh_cached(
            &sleigh_dir,
            &cache_dir,
            "RISCV:LE:64:default",
            Some("gcc"),
        )
        .expect("rv64 isa"),
    );
    let a64 = Arc::new(
        LanguageRegistry::load_or_refresh_cached(
            &sleigh_dir,
            &cache_dir,
            "AARCH64:LE:64:v8A",
            Some("default"),
        )
        .expect("aarch64 isa"),
    );

    let mut checks = Vec::new();
    test_smp_and_hetero(&mut checks, &rv, &a64);
    test_cross_core_smc(&mut checks, &rv);
    test_pause_stop_step_and_snapshots(&mut checks, &rv);
    test_router_and_link_profiles(&mut checks, &rv);
    test_null_modem_dma_taint_and_ttd(&mut checks, &rv);
    test_multiprocess_peer_bridge(&mut checks);
    fs::write(
        out_json,
        serde_json::to_string_pretty(&checks).expect("json"),
    )
    .expect("write");
}
"""


def run_rust_world_e2e(
    repo: Path,
    work: Path,
    sleigh_dir: Path,
    cache_dir: Path,
    target_dir: Path,
) -> list[dict[str, Any]]:
    """Build (offline) and execute the embedded Rust world E2E harness."""
    crate_dir = work / "world_e2e_rust"
    (crate_dir / "src").mkdir(parents=True)
    lock_src = repo / "Cargo.lock"
    if lock_src.is_file():
        shutil.copy2(lock_src, crate_dir / "Cargo.lock")
    (crate_dir / "Cargo.toml").write_text(
        f"""[package]
name = "gndli-world-e2e-runner"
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
    (crate_dir / "src" / "main.rs").write_text(RUST_E2E_SRC, encoding="utf-8")
    env = {**os.environ, "CARGO_TARGET_DIR": str(target_dir)}
    build_cmd = [
        "cargo", "build", "--release", "--quiet",
        "--manifest-path", str(crate_dir / "Cargo.toml"),
    ]
    if lock_src.is_file():
        build_cmd.insert(3, "--offline")
    res = subprocess.run(build_cmd, env=env, capture_output=True, text=True, timeout=300.0, check=False)
    if res.returncode != 0:
        return [{"name": "rust_harness_build", "ok": False, "detail": res.stderr[-1200:]}]
    runner = target_dir / "release" / "gndli-world-e2e-runner"
    out_json = work / "rust_e2e.json"
    run = subprocess.run(
        [str(runner), str(sleigh_dir), str(cache_dir), str(out_json)],
        env=env, capture_output=True, text=True, timeout=180.0, check=False,
    )
    if run.returncode != 0:
        return [{"name": "rust_harness_run", "ok": False, "detail": (run.stderr or run.stdout)[-1200:]}]
    return list(json.loads(out_json.read_text(encoding="utf-8")))

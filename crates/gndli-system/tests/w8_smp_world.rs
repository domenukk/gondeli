// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-8 integration tests covering shared-RAM 4-core SMP, heterogeneous multi-ISA clusters,
//! per-core/cluster/machine/world stop-start-step, `ParallelMttcg` sharded budgets & shared RAM,
//! 5-granularity atomic snapshots (`chip`/`cluster`/`machine`/`switch|user_node`/`world`),
//! `SnapshotV4` with shared RAM, `NetLinkProfile` latency/jitter/drop/corrupt/duplicate/partition,
//! `VirtualNetSwitch` VLAN isolation, `VirtualRouter` L2/L3 forwarding, `NullModemLink`,
//! `WorldDmaLink`, `WorldIrqLink`, `WorldGpioLink`, `WorldSharedRamLink`, auto-wired
//! `WorldTaintTracker`, `WorldSpec` JSON/TOML, `WorldTtdSession`, and `WorldPeerBridge`.

#![forbid(unsafe_code)]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex};

use gndli_core::{Address, ArchId};
use gndli_emu::{Emulator, EmulatorConfig, PagePerm, SharedRamRegion};
use gndli_system::{
    AccessKind, AccessPerms, BusFirewall, BusTxn, Chip, ChipCluster, ChipConfig, ChipId,
    ClockDomain, ClusterKind, CoreRunState, FirewallAction, FirewallPolicy, FirewallRule,
    GpioController, GpioPinDir, GpioTrigger, Machine, NetLinkProfile, NetPortId, NullModemEndpoint,
    NullModemLink, ParallelMttcg, PeerFrame, Pl011Uart, RouterPort, SecurityState,
    SharedFabricFirewall, SharedIommu, SharedSmmu, SnapshotV4, StaticRoute, StreamTableEntry,
    SysExit, UserProcessChipNode, VcpuCluster, VcpuState, VirtualNetSwitch, VirtualRouter,
    WorldDmaLink, WorldExit, WorldGateTaintPolicy, WorldGpioLink, WorldIrqLink, WorldPeerBridge,
    WorldRuntime, WorldSharedRamAttachment, WorldSharedRamLink, WorldSnapshot, WorldSpec,
    WorldTaintTracker,
};

mod common_apex;
use common_apex::{RAM, ToyDecoder};

fn make_chip(id: u16, name: &str, arch: ArchId, code: &[u8]) -> Chip {
    let dec = ToyDecoder::new(arch, arch == ArchId::Aarch64);
    let mut cfg = ChipConfig::new(ChipId(id), name);
    cfg.clock_hz = 1_000_000;
    let mut c = Chip::new(cfg, dec).unwrap();
    c.map_ram(0x1000, 0x2000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    c.load_phys(0x1000, code).unwrap();
    c.emu_mut().set_pc(Address::new(RAM, 0x1000));
    c
}

#[test]
fn shared_ram_4core_smp_heterogeneous_cluster_and_mttcg() {
    // 4-core homogeneous SMP sharing one SharedRamRegion + VcpuCluster snapshot/restore.
    let shared = SharedRamRegion::new(0x4000);
    shared.write_bytes_raw(0x10, b"INIT").unwrap();
    let mut vcluster = VcpuCluster::new(4);
    vcluster
        .attach_shared_ram("dram", 0x10_0000, shared.clone())
        .unwrap();
    for i in 0..4u32 {
        let chip = make_chip(i as u16, &format!("cpu{i}"), ArchId::Aarch64, &[0x01; 32]);
        let st = if i == 0 {
            VcpuState::Running
        } else {
            VcpuState::Off
        };
        vcluster.add_vcpu(i, u64::from(i), chip, st).unwrap();
    }
    // Core 0 sees shared RAM write immediately via SoftMmu.
    let mut buf = [0u8; 4];
    vcluster
        .vcpu(0)
        .unwrap()
        .read_phys(0x10_0010, &mut buf)
        .unwrap();
    assert_eq!(&buf, b"INIT");
    let vsnap = vcluster.snapshot().unwrap();
    shared.write_bytes_raw(0x10, b"MUT!").unwrap();
    // Restoring vcluster restores shared RAM atomically.
    vcluster.restore(&vsnap).unwrap();
    vcluster
        .vcpu(0)
        .unwrap()
        .read_phys(0x10_0010, &mut buf)
        .unwrap();
    assert_eq!(&buf, b"INIT");

    // Machine with heterogeneous cluster (AArch64 + RISC-V) + SnapshotV4 + sharded ParallelMttcg.
    let mut m = Machine::with_quantum_ps(1_000_000); // 1 us -> 1 cycle @ 1 MHz
    m.add_chip(make_chip(0, "ap0", ArchId::Aarch64, &[0x01; 64]))
        .unwrap();
    m.add_chip(make_chip(1, "coproc0", ArchId::Riscv64, &[0x0d; 64]))
        .unwrap();
    m.add_chip(make_chip(2, "aux0", ArchId::X86_64, &[0x01; 64]))
        .unwrap();
    let mram = SharedRamRegion::new(0x4000);
    mram.write_bytes_raw(0x0, &[0x01, 0x01, 0x02]).unwrap();
    m.add_shared_ram("sys-dram", mram.clone()).unwrap();
    let mut cluster = ChipCluster::new(
        "big-little",
        ClusterKind::Heterogeneous,
        vec![ChipId(0), ChipId(1)],
    );
    cluster.clock_domain = Some(ClockDomain {
        name: "clk0".into(),
        hz: 1_000_000,
    });
    m.add_cluster(cluster).unwrap();
    m.attach_shared_ram_to_cluster("sys-dram", "big-little", 0x20_0000)
        .unwrap();

    // Pause chip 1 while chip 0 and 2 run.
    m.pause_chip(ChipId(1)).unwrap();
    assert_eq!(m.chip_run_state(ChipId(1)), Some(CoreRunState::Paused));
    assert_eq!(m.chip_run_state(ChipId(0)), Some(CoreRunState::Running));
    let rep = m.run_quanta(2).unwrap();
    assert_eq!(rep.exit, SysExit::QuantumLimit);
    assert!(m.chip(ChipId(0)).unwrap().emu().icount() >= 2);
    assert_eq!(m.chip(ChipId(1)).unwrap().emu().icount(), 0);
    assert!(m.chip(ChipId(2)).unwrap().emu().icount() >= 2);

    // Pause whole machine -> run_quanta returns Paused and does not advance time.
    let now_before = m.time().now();
    m.pause_all();
    assert!(m.is_paused());
    let prep = m.run_quanta(5).unwrap();
    assert_eq!(prep.exit, SysExit::Paused);
    assert_eq!(m.time().now(), now_before);

    // Isolated step on paused chip 1 advances ONLY chip 1.
    let c0_ic = m.chip(ChipId(0)).unwrap().emu().icount();
    let _ex = m.step_chip_isolated(ChipId(1), 3).unwrap();
    assert_eq!(m.chip(ChipId(1)).unwrap().emu().icount(), 3);
    assert_eq!(m.chip(ChipId(0)).unwrap().emu().icount(), c0_ic);
    assert_eq!(m.time().now(), now_before);

    // Cluster snapshot/restore does not clobber non-member chip 2, and restores shared RAM.
    let csnap = m.snapshot_cluster("big-little").unwrap();
    let _ex2 = m.step_chip_isolated(ChipId(2), 5).unwrap();
    let c2_after = m.chip(ChipId(2)).unwrap().emu().icount();
    let _ex0 = m.step_chip_isolated(ChipId(0), 4).unwrap();
    mram.write_bytes_raw(0x100, b"DIRTY").unwrap();
    m.restore_cluster(&csnap).unwrap();
    assert_eq!(m.chip(ChipId(0)).unwrap().emu().icount(), c0_ic);
    assert_eq!(m.chip(ChipId(2)).unwrap().emu().icount(), c2_after);
    let mut z = [0u8; 5];
    mram.read_bytes_raw(0x100, &mut z).unwrap();
    assert_eq!(z, [0; 5]);

    // SnapshotV4 preserves shared RAM and pause state.
    mram.write_bytes_raw(0x200, b"V4OK!").unwrap();
    let v4_bytes = SnapshotV4::capture(&mut m).unwrap().to_bytes().unwrap();
    mram.write_bytes_raw(0x200, b"XXXXX").unwrap();
    m.resume_all();
    SnapshotV4::from_bytes(&v4_bytes)
        .unwrap()
        .apply_to(&mut m)
        .unwrap();
    assert!(m.is_paused());
    assert_eq!(m.chip_run_state(ChipId(1)), Some(CoreRunState::Paused));
    mram.read_bytes_raw(0x200, &mut z).unwrap();
    assert_eq!(&z, b"V4OK!");

    // ParallelMttcg with shared RAM and sharded per-vCPU block budgets.
    let mut runner = ParallelMttcg::new();
    let pr = SharedRamRegion::new(0x1000);
    runner.attach_shared_ram("ram", 0x30_0000, pr).unwrap();
    for i in 0..2u32 {
        runner
            .add_vcpu(
                i,
                make_chip(i as u16, &format!("mt{i}"), ArchId::Aarch64, &[0x01; 64]),
                if i == 0 {
                    VcpuState::Running
                } else {
                    VcpuState::Off
                },
            )
            .unwrap();
    }
    runner.set_vcpu_block_budget(0, 4);
    runner.set_vcpu_block_budget(1, 2);
    assert_eq!(runner.psci_cpu_on(1, 0x1000, 0x99), 0);
    let mrep = runner.run_rounds(3, 10).unwrap();
    assert_eq!(mrep.rounds_executed, 3);
    assert_eq!(mrep.per_vcpu_insns.get(&0), Some(&12));
    assert_eq!(mrep.per_vcpu_insns.get(&1), Some(&6));
}

#[test]
fn world_stop_start_5_granularity_snapshots_and_topologies() {
    let mut world = WorldRuntime::with_quantum_ps(1_000_000);
    world.set_prng_seed(0x1234_5678);

    // Client machine with UART + GPIO + cluster.
    let mut client = Machine::with_quantum_ps(1_000_000);
    let mut c0 = make_chip(0, "c0", ArchId::Aarch64, &[0x01; 64]);
    c0.map_peripheral(0x9000, Box::new(Pl011Uart::new("u0", Some(1))))
        .unwrap();
    let mut g_src = GpioController::new("gpio0", 16, None);
    g_src.set_direction(2, GpioPinDir::Output);
    c0.map_peripheral(0xa000, Box::new(g_src)).unwrap();
    client.add_chip(c0).unwrap();
    client
        .add_chip(make_chip(1, "c1", ArchId::Aarch64, &[0x01; 64]))
        .unwrap();
    client
        .add_cluster(ChipCluster::new(
            "cl0",
            ClusterKind::HomogeneousSmp,
            vec![ChipId(0), ChipId(1)],
        ))
        .unwrap();
    world.add_machine("client", client).unwrap();

    // Server machine with UART + GPIO + SMMU + fabric firewall.
    let mut server = Machine::with_quantum_ps(1_000_000);
    let mut s0 = make_chip(0, "s0", ArchId::Riscv64, &[0x0d; 64]);
    s0.map_peripheral(0x9000, Box::new(Pl011Uart::new("u1", Some(2))))
        .unwrap();
    let mut g_dst = GpioController::new("gpio1", 16, Some(33));
    g_dst.set_direction(5, GpioPinDir::Input);
    g_dst.set_trigger(5, GpioTrigger::Rising);
    g_dst.set_irq_enabled(5, true);
    s0.map_peripheral(0xa000, Box::new(g_dst)).unwrap();
    server.add_chip(s0).unwrap();
    let smmu = SharedSmmu::new("srv-smmu", 16);
    smmu.configure_stream(1, StreamTableEntry::bypass())
        .unwrap();
    server.add_iommu("srv-smmu", SharedIommu::from_smmu(smmu));
    let mut fw = BusFirewall::new(FirewallPolicy::DefaultAllow);
    fw.add_rule(FirewallRule {
        name: "deny-2800".into(),
        start: 0x2800,
        size: 0x100,
        perms: AccessPerms::WRITE,
        action: FirewallAction::Deny,
        rule_id: 9,
        ..Default::default()
    });
    server.set_fabric_firewall(Some(SharedFabricFirewall::from_firewall(fw)));
    world.add_machine("server", server).unwrap();

    // Two user nodes on separate switches bridged by VirtualRouter, plus VLAN check.
    for (name, id) in [("u_cli", 10u16), ("u_srv", 11), ("u_vlan", 12)] {
        let mut emu = Emulator::new(
            ToyDecoder::new(ArchId::X86_64, false),
            EmulatorConfig::default(),
        );
        emu.mmu_mut()
            .map_range(
                Address::new(RAM, 0x1000),
                0x1000,
                PagePerm::RWX | PagePerm::INIT,
            )
            .unwrap();
        emu.mmu_mut()
            .write_phys_raw(Address::new(RAM, 0x1000), &[0x01; 64])
            .unwrap();
        emu.set_pc(Address::new(RAM, 0x1000));
        world
            .add_user_node(name, UserProcessChipNode::new(ChipId(id), name, emu))
            .unwrap();
    }
    world.add_switch(VirtualNetSwitch::new("sw_a")).unwrap();
    world.add_switch(VirtualNetSwitch::new("sw_b")).unwrap();
    world
        .connect_user_node("sw_a", NetPortId(1), "u_cli", true)
        .unwrap();
    world
        .connect_user_node("sw_a", NetPortId(2), "u_vlan", true)
        .unwrap();
    world
        .connect_user_node("sw_b", NetPortId(1), "u_srv", true)
        .unwrap();
    world
        .set_link_profile(
            "sw_a",
            NetPortId(2),
            NetLinkProfile {
                vlan_id: Some(20),
                ..Default::default()
            },
        )
        .unwrap();
    world
        .add_router(VirtualRouter {
            name: "rtr0".into(),
            ports: vec![
                RouterPort {
                    switch: "sw_a".into(),
                    port: NetPortId(9),
                    mac: [0x02, 0xaa, 0, 0, 0, 1],
                    vlan_id: None,
                },
                RouterPort {
                    switch: "sw_b".into(),
                    port: NetPortId(9),
                    mac: [0x02, 0xbb, 0, 0, 0, 1],
                    vlan_id: None,
                },
            ],
            routes: vec![StaticRoute {
                dst_mac: [0; 6],
                dst_ip_prefix: Some([10, 0, 2, 0]),
                prefix_len: 24,
                egress_switch: "sw_b".into(),
                next_hop_mac: [0x02, 0x22, 0, 0, 0, 2],
            }],
            forwarded: 0,
        })
        .unwrap();

    // Null-modem, cross-machine DMA, IRQ, GPIO, shared RAM, and taint tracker.
    let taint = Arc::new(Mutex::new(WorldTaintTracker::new(
        WorldGateTaintPolicy::audit_only(),
    )));
    world.attach_taint_tracker(Some(Arc::clone(&taint)));
    world
        .add_null_modem(NullModemLink {
            name: "nm0".into(),
            a: NullModemEndpoint {
                machine: "client".into(),
                chip: ChipId(0),
            },
            b: NullModemEndpoint {
                machine: "server".into(),
                chip: ChipId(0),
            },
            bytes_a_to_b: 0,
            bytes_b_to_a: 0,
        })
        .unwrap();
    world
        .add_dma_link(WorldDmaLink {
            name: "pcie0".into(),
            src_machine: "client".into(),
            src_chip: ChipId(0),
            dst_machine: "server".into(),
            dst_chip: ChipId(0),
            dst_iommu: "srv-smmu".into(),
            stream_id: 1,
            security: SecurityState::NonSecure,
            transfers: 0,
            bytes_transferred: 0,
        })
        .unwrap();
    world
        .add_irq_link(WorldIrqLink {
            name: "irq0".into(),
            src_machine: "client".into(),
            src_chip: ChipId(0),
            src_irq: 1,
            dst_machine: "server".into(),
            dst_chip: ChipId(0),
            dst_irq: 44,
            delivered: 0,
        })
        .unwrap();
    world
        .add_gpio_link(WorldGpioLink {
            name: "gp0".into(),
            src_machine: "client".into(),
            src_chip: ChipId(0),
            src_gpio_base: 0xa000,
            src_pin: 2,
            dst_machine: "server".into(),
            dst_chip: ChipId(0),
            dst_gpio_base: 0xa000,
            dst_pin: 5,
            last_level: None,
        })
        .unwrap();
    let wsram = SharedRamRegion::new(0x2000);
    wsram.write_bytes_raw(0x0, b"CXL_OK").unwrap();
    world
        .add_world_shared_ram(
            WorldSharedRamLink {
                name: "cxl0".into(),
                size: 0x2000,
                attachments: vec![
                    WorldSharedRamAttachment {
                        machine: "client".into(),
                        chip: ChipId(0),
                        base: 0x40_0000,
                    },
                    WorldSharedRamAttachment {
                        machine: "server".into(),
                        chip: ChipId(0),
                        base: 0x50_0000,
                    },
                ],
            },
            wsram.clone(),
        )
        .unwrap();

    // Stop-the-world / isolated single-core step / step_world.
    world.stop_world();
    assert!(world.is_world_stopped());
    let r_stop = world.run_quanta(3).unwrap();
    assert_eq!(r_stop.exit, WorldExit::Stopped);
    assert_eq!(world.time().now().as_ps(), 0);

    let _ex = world.step_chip_isolated("client", ChipId(0), 2).unwrap();
    assert_eq!(
        world
            .machine("client")
            .unwrap()
            .chip(ChipId(0))
            .unwrap()
            .emu()
            .icount(),
        2
    );
    assert_eq!(
        world
            .machine("client")
            .unwrap()
            .chip(ChipId(1))
            .unwrap()
            .emu()
            .icount(),
        0
    );
    assert_eq!(
        world
            .machine("server")
            .unwrap()
            .chip(ChipId(0))
            .unwrap()
            .emu()
            .icount(),
        0
    );
    assert_eq!(world.time().now().as_ps(), 0);

    let r_step = world.step_world(1).unwrap();
    assert!(world.is_world_stopped());
    assert_eq!(r_step.quanta_executed, 1);

    // Trigger cross-machine DMA (allowed & firewall-denied), IRQ, and GPIO.
    world
        .machine_mut("client")
        .unwrap()
        .chip_mut(ChipId(0))
        .unwrap()
        .load_phys(0x1800, b"DMA_DATA")
        .unwrap();
    world.dma_link_transfer("pcie0", 0x1800, 0x1900, 8).unwrap();
    let mut dst_buf = [0u8; 8];
    world
        .machine("server")
        .unwrap()
        .chip(ChipId(0))
        .unwrap()
        .read_phys(0x1900, &mut dst_buf)
        .unwrap();
    assert_eq!(&dst_buf, b"DMA_DATA");
    assert!(world.dma_link_transfer("pcie0", 0x1800, 0x2800, 8).is_err());
    world.trigger_irq_link("irq0").unwrap();
    world
        .machine_mut("client")
        .unwrap()
        .chip_mut(ChipId(0))
        .unwrap()
        .bus_mut()
        .device_as_mut::<GpioController>(0xa000)
        .unwrap()
        .set_output(2, true);
    // Write a byte to client PL011 TX (offset 0) for null-modem forwarding.
    let wt = BusTxn::cpu(
        ChipId(0),
        0x9000,
        1,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    );
    world
        .machine_mut("client")
        .unwrap()
        .chip_mut(ChipId(0))
        .unwrap()
        .bus_mut()
        .write(&wt, b"Z")
        .unwrap();

    // Send IPv4 frame u_cli -> rtr0 -> u_srv; confirm u_vlan (VLAN 20) does NOT see it.
    let mut frame = vec![0u8; 42];
    frame[0..6].copy_from_slice(&[0x02, 0xaa, 0, 0, 0, 1]);
    frame[6..12].copy_from_slice(&[0x02, 0x11, 0, 0, 0, 1]);
    frame[12..14].copy_from_slice(&0x0800u16.to_be_bytes());
    frame[30..34].copy_from_slice(&[10, 0, 2, 9]);
    world.start_world();
    world.partition_link("sw_a", NetPortId(1), true).unwrap();
    assert!(
        world
            .user_node_mut("u_cli")
            .unwrap()
            .push_tx_frame(frame.clone())
    );
    let _r1 = world.run_quanta(2).unwrap();
    assert_eq!(world.user_node("u_srv").unwrap().rx_frame_len(), 0);

    world.partition_link("sw_a", NetPortId(1), false).unwrap();
    assert!(world.user_node_mut("u_cli").unwrap().push_tx_frame(frame));
    let _r2 = world.run_quanta(3).unwrap();
    assert_eq!(world.user_node("u_vlan").unwrap().rx_frame_len(), 0);
    let rx = world
        .user_node_mut("u_srv")
        .unwrap()
        .pop_rx_frame()
        .unwrap();
    assert_eq!(&rx[0..6], &[0x02, 0x22, 0, 0, 0, 2]);
    assert_eq!(&rx[6..12], &[0x02, 0xbb, 0, 0, 0, 1]);
    // GPIO link propagated rising edge -> server GPIO IRQ 33 asserted.
    assert!(
        world
            .machine("server")
            .unwrap()
            .chip(ChipId(0))
            .unwrap()
            .bus()
            .device_as::<GpioController>(0xa000)
            .unwrap()
            .pin_level(5)
    );
    // Auto-taint recorded RX delivery.
    assert!(!taint.lock().unwrap().events().is_empty());

    // Status JSON & digest parity + 5-granularity snapshots + bytes round-trip.
    let status = world.status();
    assert_eq!(status.digest_hex.len(), 64);
    assert_eq!(status.machines.len(), 2);
    assert_eq!(status.world_shared_ram.len(), 1);
    let _chip_s = world.snapshot_chip("client", ChipId(0)).unwrap();
    let _cl_s = world.snapshot_cluster("client", "cl0").unwrap();
    let _mach_s = world.snapshot_machine("client").unwrap();
    let sw_s = world.snapshot_switch("sw_a").unwrap();
    world.restore_switch("sw_a", &sw_s).unwrap();
    let u_s = world.snapshot_user_node("u_cli").unwrap();
    world.restore_user_node("u_cli", &u_s).unwrap();

    let digest_before = world.state_digest();
    let wsnap = world.snapshot().unwrap();
    let bytes = wsnap.to_bytes().unwrap();
    // Tampered byte must fail BLAKE3 verification.
    let mut bad = bytes.clone();
    bad[0] ^= 0xff;
    assert!(WorldSnapshot::from_bytes(&bad).is_err());

    wsram.write_bytes_raw(0x0, b"CHANGED").unwrap();
    let _r3 = world.run_quanta(2).unwrap();
    world.stop_world();
    assert_ne!(world.state_digest(), digest_before);

    let decoded = WorldSnapshot::from_bytes(&bytes).unwrap();
    world.restore(&decoded).unwrap();
    assert_eq!(world.state_digest(), digest_before);
    let mut cxl_chk = [0u8; 6];
    wsram.read_bytes_raw(0x0, &mut cxl_chk).unwrap();
    assert_eq!(&cxl_chk, b"CXL_OK");

    // WorldSpec JSON & TOML round-trip.
    let toml_text = r#"
quantum_ps = 1000000
stopped = true

[[machines]]
name = "m0"

[[machines.chips]]
id = 0
name = "cpu0"
isa = "toy"
pci_base = 0x10000000
i2c_base = 0x20000000
spi_base = 0x20001000
spmi_base = 0x20002000

[[switches]]
name = "lan0"
"#;
    let spec = WorldSpec::from_str_auto(toml_text).unwrap();
    let json = spec.to_json().unwrap();
    let spec2 = WorldSpec::from_str_auto(&json).unwrap();
    assert_eq!(spec, spec2);
    let built =
        WorldRuntime::from_spec(&spec2, |_| Ok(ToyDecoder::new(ArchId::Aarch64, false))).unwrap();
    assert!(built.is_world_stopped());
    assert_eq!(built.machine_names(), vec!["m0".to_string()]);

    // WorldPeerBridge loopback-only enforcement & round-trip.
    let non_lo = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(8, 8, 8, 8)), 12345);
    assert!(WorldPeerBridge::connect_tcp(non_lo, false).is_err());
    let listener = WorldPeerBridge::bind_tcp_loopback(0).unwrap();
    let addr = listener.local_addr().unwrap();
    let mut cli_br = WorldPeerBridge::connect_tcp(addr, false).unwrap();
    let (srv_stream, _peer) = listener.accept().unwrap();
    let mut srv_br = WorldPeerBridge::from_tcp(srv_stream).unwrap();
    cli_br.send(&PeerFrame::Stop).unwrap();
    cli_br.send(&PeerFrame::Ack).unwrap();
    let mut received = Vec::new();
    for _ in 0..50 {
        received.extend(srv_br.try_recv().unwrap());
        if received.len() >= 2 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(received, vec![PeerFrame::Stop, PeerFrame::Ack]);
}

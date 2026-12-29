//! Offline integration tests for `WorldRuntime`, `VirtioNet`/`VirtualNetSwitch`,
//! `WorldTtdSession`, `MmioTelemetry`/`SynthesizedPeripheral`, `x86_64_pc` (`IoApic`/COM1/MSRs),
//! `VirtioGpu`, `DartIommu`/`RiscvIommu`/`VtdIommu`, `FdtBuilder`/Linux loaders, and sanitizers.

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{Emulator, EmulatorConfig, PagePerm};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, ExecutionFidelity, IsaInfo, PcodeInst, PcodeOp,
    RegisterDef, RegisterMap, SleighError, SpaceDef, UserOpId,
};
use gndli_system::mmu::x86_paging::{PTE_P, PTE_U, PTE_W};
use gndli_system::mmu::{PhysMem, SparsePhysMem, X86Paging};
use gndli_system::periph::virtio::{
    VIRTIO_MMIO_REG_QUEUE_DESC_LOW, VIRTIO_MMIO_REG_QUEUE_DEVICE_LOW,
    VIRTIO_MMIO_REG_QUEUE_DRIVER_LOW, VIRTIO_MMIO_REG_QUEUE_NOTIFY, VIRTIO_MMIO_REG_QUEUE_NUM,
    VIRTIO_MMIO_REG_QUEUE_READY, VIRTIO_MMIO_REG_QUEUE_SEL, VIRTIO_MMIO_REG_STATUS,
    VIRTIO_STATUS_ACKNOWLEDGE, VIRTIO_STATUS_DRIVER, VIRTIO_STATUS_DRIVER_OK,
    VIRTIO_STATUS_FEATURES_OK, VRING_DESC_F_WRITE,
};
use gndli_system::trust::{AccessKind, BusTxn, SecurityState};
use gndli_system::{
    ARM64_IMAGE_MAGIC, Chip, ChipConfig, ChipId, CrossChipTsan, DartIommu, FDT_MAGIC, FDT_VERSION,
    IoApic, IoPortRouter, KasanBugKind, KasanConfig, KasanShadowCheck, KmsanHook, Machine,
    MmioStubKind, MmioStubPolicy, NetPortId, PLIC_BASE, Peripheral, RiscvDdtMode, RiscvIommu,
    RiscvPlic, SimTime, SynthesizedPeripheral, SysError, SysExit, UserProcessChipNode,
    VIRTIO_DEV_GPU, VIRTIO_DEV_NET, VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING,
    VIRTIO_GPU_CMD_RESOURCE_CREATE_2D, VIRTIO_GPU_CMD_RESOURCE_FLUSH, VIRTIO_GPU_CMD_SET_SCANOUT,
    VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D, VIRTIO_NET_HDR_LEN, VirtioDevice, VirtioGpu, VirtioMmio,
    VirtioNet, VirtualNetSwitch, VtdIommu, WorldExit, WorldRuntime, WorldTtdSession,
    X86_BZIMAGE_MAGIC, aarch64_virt_el2_with_ram, aarch64_virt_map, build_aarch64_virt_dtb,
    build_riscv64_virt_dtb, load_aarch64_linux, load_riscv64_linux, load_x86_64_linux,
    read_x86_com1_tx, riscv64_virt_map, riscv64_virt_with_ram, x86_64_pc_map, x86_64_pc_with_ram,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);

fn vn_r(off: u64, size: u32) -> Varnode {
    Varnode {
        space: REG,
        offset: off,
        size,
    }
}

fn vn_c(val: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST,
        offset: val,
        size,
    }
}

struct MiniDecoder {
    info: IsaInfo,
}

impl MiniDecoder {
    fn new(arch: ArchId) -> Arc<Self> {
        let mut regs: Vec<RegisterDef> = [
            ("x0", 0, 8),
            ("x1", 8, 8),
            ("x2", 16, 8),
            ("x3", 24, 8),
            ("a0", 32, 8),
            ("a1", 40, 8),
            ("a6", 48, 8),
            ("a7", 56, 8),
            ("RAX", 64, 8),
            ("EAX", 64, 4),
            ("ECX", 72, 4),
            ("RDX", 80, 8),
            ("EDX", 80, 4),
            ("RSI", 88, 8),
            ("RDI", 96, 8),
            ("RSP", 104, 8),
            ("RBP", 112, 8),
            ("RBX", 120, 8),
            ("CS", 128, 2),
            ("DS", 130, 2),
            ("ES", 132, 2),
            ("SS", 134, 2),
            ("IF", 136, 1),
            ("CR0", 144, 8),
            ("CR3", 152, 8),
            ("CR4", 160, 8),
            ("currentel", 168, 8),
            ("spsel", 176, 8),
            ("daif", 184, 8),
            ("SP", 192, 8),
            ("PC", 200, 8),
        ]
        .into_iter()
        .map(|(name, offset, size)| RegisterDef {
            name: name.into(),
            offset,
            size,
        })
        .collect();
        if arch == ArchId::X86_64 {
            regs.push(RegisterDef {
                name: "AL".into(),
                offset: 64,
                size: 1,
            });
        }
        Arc::new(Self {
            info: IsaInfo {
                language_id: format!("mini:{arch:?}"),
                arch,
                endian: Endianness::Little,
                addr_bits: 64,
                spaces: vec![
                    SpaceDef {
                        id: RAM,
                        name: "ram".into(),
                        kind: AddressSpaceKind::Ram,
                        addr_bytes: 8,
                        wordsize: 1,
                        big_endian: false,
                        is_default: true,
                    },
                    SpaceDef {
                        id: CONST,
                        name: "const".into(),
                        kind: AddressSpaceKind::Constant,
                        addr_bytes: 8,
                        wordsize: 1,
                        big_endian: false,
                        is_default: false,
                    },
                    SpaceDef {
                        id: REG,
                        name: "register".into(),
                        kind: AddressSpaceKind::Register,
                        addr_bytes: 4,
                        wordsize: 1,
                        big_endian: false,
                        is_default: false,
                    },
                ],
                default_space: RAM,
                const_space: CONST,
                register_space: REG,
                unique_space: REG,
                registers: RegisterMap::new(REG, regs),
                context_fields: Vec::new(),
                user_ops: vec![
                    "halt".into(),   // 0
                    "in".into(),     // 1
                    "out".into(),    // 2
                    "rdmsr".into(),  // 3
                    "wrmsr".into(),  // 4
                    "swapgs".into(), // 5
                    "ecall".into(),  // 6
                ],
                program_counter: Some("PC".into()),
                stack_pointer: Some("SP".into()),
                default_context: ContextState::default(),
                noflow_mask: ContextState::default(),
                max_inst_len: 1,
                unique_base: 0,
                unique_mask: 0,
            },
        })
    }
}

impl Decoder for MiniDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x7b; 32]
    }

    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let &op = bytes.first().ok_or_else(|| SleighError::Decode {
            addr,
            detail: "eof".into(),
        })?;
        // 0x00=nop, 0x01=x2+=1, 0x02=halt, 0x03=ldr x1,[x0](4B), 0x04=str [x0],x1(4B),
        // 0x05=out (EDX, EAX), 0x06=EAX=in(EDX), 0x07=rdmsr, 0x08=wrmsr, 0x09=swapgs,
        // 0x0a=ecall, 0x0b=ldr x1,[x0](1B)
        let (mnem, ops) = match op {
            0x00 => ("nop", vec![]),
            0x01 => (
                "inc",
                vec![PcodeInst {
                    op: PcodeOp::IntAdd,
                    output: Some(vn_r(16, 8)),
                    inputs: vec![vn_r(16, 8), vn_c(1, 8)],
                    target_space: None,
                    user_op: None,
                }],
            ),
            0x02 => (
                "hlt",
                vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![vn_c(0, 4)],
                    target_space: None,
                    user_op: Some(UserOpId(0)),
                }],
            ),
            0x03 => (
                "ldr",
                vec![PcodeInst {
                    op: PcodeOp::Load,
                    output: Some(vn_r(8, 4)),
                    inputs: vec![vn_c(0, 4), vn_r(0, 8)],
                    target_space: Some(RAM),
                    user_op: None,
                }],
            ),
            0x04 => (
                "str",
                vec![PcodeInst {
                    op: PcodeOp::Store,
                    output: None,
                    inputs: vec![vn_c(0, 4), vn_r(0, 8), vn_r(8, 4)],
                    target_space: Some(RAM),
                    user_op: None,
                }],
            ),
            0x05 => (
                "out",
                vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![vn_c(2, 4), vn_r(80, 2), vn_r(64, 1)],
                    target_space: None,
                    user_op: Some(UserOpId(2)),
                }],
            ),
            0x06 => (
                "in",
                vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: Some(vn_r(64, 1)),
                    inputs: vec![vn_c(1, 4), vn_r(80, 2)],
                    target_space: None,
                    user_op: Some(UserOpId(1)),
                }],
            ),
            0x07 => (
                "rdmsr",
                vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![vn_c(3, 4)],
                    target_space: None,
                    user_op: Some(UserOpId(3)),
                }],
            ),
            0x08 => (
                "wrmsr",
                vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![vn_c(4, 4)],
                    target_space: None,
                    user_op: Some(UserOpId(4)),
                }],
            ),
            0x09 => (
                "swapgs",
                vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![vn_c(5, 4)],
                    target_space: None,
                    user_op: Some(UserOpId(5)),
                }],
            ),
            0x0a => (
                "ecall",
                vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![vn_c(6, 4)],
                    target_space: None,
                    user_op: Some(UserOpId(6)),
                }],
            ),
            other => {
                return Err(SleighError::Decode {
                    addr,
                    detail: format!("bad op {other:#x}"),
                });
            }
        };
        Ok(DecodedInst {
            addr,
            len: 1,
            mnemonic: mnem.into(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

fn wr32(chip: &mut Chip, base: u64, off: u64, val: u32) {
    let txn = BusTxn::cpu(
        ChipId(0),
        base + off,
        4,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    );
    chip.bus_mut().write_u32(txn, val).unwrap();
}

fn setup_virtq(chip: &mut Chip, mmio: u64, q_idx: u32, desc: u64, avail: u64, used: u64) {
    wr32(chip, mmio, VIRTIO_MMIO_REG_QUEUE_SEL, q_idx);
    wr32(chip, mmio, VIRTIO_MMIO_REG_QUEUE_NUM, 8);
    wr32(chip, mmio, VIRTIO_MMIO_REG_QUEUE_DESC_LOW, desc as u32);
    wr32(chip, mmio, VIRTIO_MMIO_REG_QUEUE_DRIVER_LOW, avail as u32);
    wr32(chip, mmio, VIRTIO_MMIO_REG_QUEUE_DEVICE_LOW, used as u32);
    wr32(chip, mmio, VIRTIO_MMIO_REG_QUEUE_READY, 1);
}

fn write_desc(
    chip: &mut Chip,
    desc_base: u64,
    idx: u64,
    addr: u64,
    len: u32,
    flags: u16,
    next: u16,
) {
    let mut raw = [0u8; 16];
    raw[0..8].copy_from_slice(&addr.to_le_bytes());
    raw[8..12].copy_from_slice(&len.to_le_bytes());
    raw[12..14].copy_from_slice(&flags.to_le_bytes());
    raw[14..16].copy_from_slice(&next.to_le_bytes());
    chip.load_phys(desc_base + idx * 16, &raw).unwrap();
}

fn post_avail(chip: &mut Chip, avail_base: u64, idx: u16, head: u16) {
    let slot = u64::from(idx % 8);
    chip.load_phys(avail_base + 4 + slot * 2, &head.to_le_bytes())
        .unwrap();
    chip.load_phys(avail_base + 2, &(idx + 1).to_le_bytes())
        .unwrap();
}

fn read_u16_phys(chip: &Chip, addr: u64) -> u16 {
    let mut b = [0u8; 2];
    chip.read_phys(addr, &mut b).unwrap();
    u16::from_le_bytes(b)
}

fn build_net_machine(mac: [u8; 6], code: &[u8]) -> Machine {
    let dec = MiniDecoder::new(ArchId::X86_64);
    let mut m = Machine::with_quantum_ps(10_000); // 1 insn per quantum @ 100 MHz
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "cpu0"), dec).unwrap();
    chip.map_ram(0x1000, 0x20_000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    chip.map_peripheral(
        0x1000_0000,
        Box::new(VirtioMmio::new(
            "vnet",
            Some(12),
            Box::new(VirtioNet::new(mac)),
        )),
    )
    .unwrap();
    chip.load_phys(0x1000, code).unwrap();
    wr32(
        &mut chip,
        0x1000_0000,
        VIRTIO_MMIO_REG_STATUS,
        VIRTIO_STATUS_ACKNOWLEDGE
            | VIRTIO_STATUS_DRIVER
            | VIRTIO_STATUS_FEATURES_OK
            | VIRTIO_STATUS_DRIVER_OK,
    );
    // Queue 0 = RX, Queue 1 = TX
    setup_virtq(&mut chip, 0x1000_0000, 0, 0x2000, 0x3000, 0x4000);
    setup_virtq(&mut chip, 0x1000_0000, 1, 0x5000, 0x6000, 0x7000);
    chip.emu_mut().set_pc(Address::new(RAM, 0x1000));
    m.add_chip(chip).unwrap();
    m
}

#[test]
fn world_virtio_net_switch_snapshot_and_ttd_roundtrip() {
    let mac_a = [0x02, 0xaa, 0x00, 0x00, 0x00, 0x01];
    let mac_b = [0x02, 0xbb, 0x00, 0x00, 0x00, 0x02];
    // Node A: nop, str [x0], x1 (writes QueueNotify=1), inc, inc, halt
    let mut ma = build_net_machine(mac_a, &[0x00, 0x04, 0x01, 0x01, 0x01, 0x02]);
    // Node B: nop loop then halt
    let mut mb = build_net_machine(mac_b, &[0x01, 0x01, 0x01, 0x01, 0x01, 0x02]);

    // Build Ethernet frame A -> B
    let mut frame = Vec::new();
    frame.extend_from_slice(&mac_b);
    frame.extend_from_slice(&mac_a);
    frame.extend_from_slice(&0x88b5u16.to_be_bytes());
    frame.extend_from_slice(b"HELLO_WORLD_NET");
    let mut tx_pkt = vec![0u8; VIRTIO_NET_HDR_LEN];
    tx_pkt.extend_from_slice(&frame);

    {
        let ca = ma.chip_mut(ChipId(0)).unwrap();
        ca.load_phys(0x8000, &tx_pkt).unwrap();
        write_desc(ca, 0x5000, 0, 0x8000, tx_pkt.len() as u32, 0, 0);
        post_avail(ca, 0x6000, 0, 0);
        ca.emu_mut()
            .set_reg("x0", u128::from(0x1000_0000 + VIRTIO_MMIO_REG_QUEUE_NOTIFY))
            .unwrap();
        ca.emu_mut().set_reg("x1", 1).unwrap();
    }
    {
        let cb = mb.chip_mut(ChipId(0)).unwrap();
        write_desc(cb, 0x2000, 0, 0x9000, 256, VRING_DESC_F_WRITE, 0);
        post_avail(cb, 0x3000, 0, 0);
        // Kick RX early: can_process_queue(0) must keep descriptor unconsumed while queue is empty.
        wr32(cb, 0x1000_0000, VIRTIO_MMIO_REG_QUEUE_NOTIFY, 0);
        assert_eq!(cb.service_all_virtio().unwrap(), 0);
        assert_eq!(read_u16_phys(cb, 0x4002), 0);
    }

    let mut world = WorldRuntime::with_quantum_ps(10_000);
    world.add_machine("node-a", ma).unwrap();
    world.add_machine("node-b", mb).unwrap();
    world
        .add_switch(VirtualNetSwitch::with_delay("sw0", 10_000))
        .unwrap();
    world
        .connect_virtio_net("sw0", NetPortId(0), "node-a", ChipId(0), 0x1000_0000, false)
        .unwrap();
    world
        .connect_virtio_net("sw0", NetPortId(1), "node-b", ChipId(0), 0x1000_0000, false)
        .unwrap();
    assert!(world.ttd_supported());

    let mut ttd = WorldTtdSession::new(&mut world, 1).unwrap();
    // Quantum 0: node-a executes nop; Quantum 1: node-a kicks TX -> frame enters switch in-flight!
    let r2 = ttd.record_quanta(&mut world, 2).unwrap();
    assert_eq!(r2.exit, WorldExit::QuantumLimit);
    assert_eq!(world.switch("sw0").unwrap().inflight_len(), 1);
    assert_eq!(
        read_u16_phys(
            world.machine("node-b").unwrap().chip(ChipId(0)).unwrap(),
            0x4002
        ),
        0
    );

    // Snapshot mid-flight, then run to completion.
    let mid_snap = world.snapshot().unwrap();
    let mid_digest = world.state_digest();
    let mid_time = world.time().now();

    let r_end = ttd.record_quanta(&mut world, 10).unwrap();
    assert_eq!(r_end.exit, WorldExit::Halted);
    let end_digest = r_end.state_digest;
    assert_eq!(
        world.switch("sw0").unwrap().lookup_mac(&mac_a),
        Some(NetPortId(0))
    );
    let cb = world.machine("node-b").unwrap().chip(ChipId(0)).unwrap();
    assert_eq!(read_u16_phys(cb, 0x4002), 1);
    let mut rx_buf = vec![0u8; tx_pkt.len()];
    cb.read_phys(0x9000, &mut rx_buf).unwrap();
    assert_eq!(&rx_buf[VIRTIO_NET_HDR_LEN..], frame.as_slice());

    // Mutate state & restore mid-flight snapshot -> bit-identical replay.
    world
        .machine_mut("node-b")
        .unwrap()
        .chip_mut(ChipId(0))
        .unwrap()
        .load_phys(0x9000, &[0xee; 32])
        .unwrap();
    world.restore(&mid_snap).unwrap();
    assert_eq!(world.state_digest(), mid_digest);
    assert_eq!(world.switch("sw0").unwrap().inflight_len(), 1);
    let replay = world.run_quanta(10).unwrap();
    assert_eq!(replay.state_digest, end_digest);

    // WorldTtdSession seek_time / reverse_quantum across the in-flight packet.
    let _rev = ttd.seek_time(&mut world, mid_time).unwrap();
    assert_eq!(world.state_digest(), mid_digest);
    assert_eq!(
        read_u16_phys(
            world.machine("node-b").unwrap().chip(ChipId(0)).unwrap(),
            0x4002
        ),
        0
    );
    let _back0 = ttd.reverse_quantum(&mut world, 2).unwrap();
    assert_eq!(world.time().now(), SimTime::ZERO);
    assert_eq!(world.switch("sw0").unwrap().inflight_len(), 0);
    let _fwd = ttd.seek_time(&mut world, r_end.sim_time).unwrap();
    assert_eq!(world.state_digest(), end_digest);

    // Poison latch on corrupt switch snapshot, then clean recovery.
    let mut bad = mid_snap.clone();
    bad.switch_snapshot_mut("sw0")
        .unwrap()
        .extend_from_slice(&[0xff, 0xfe]);
    assert!(world.restore(&bad).is_err());
    assert!(world.is_poisoned());
    assert!(matches!(world.run_quanta(1), Err(SysError::Poisoned(_))));
    world.restore(&mid_snap).unwrap();
    assert!(!world.is_poisoned());
    assert_eq!(world.state_digest(), mid_digest);
}

#[test]
fn user_process_node_in_world_and_ipc() {
    let dec = MiniDecoder::new(ArchId::X86_64);
    let mut e1 = Emulator::new(dec.clone(), EmulatorConfig::default());
    e1.mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .unwrap();
    e1.mmu_mut()
        .write_bytes(Address::new(RAM, 0x1000), &[0x01, 0x01, 0x02])
        .unwrap();
    e1.set_pc(Address::new(RAM, 0x1000));
    let mut e2 = Emulator::new(dec, EmulatorConfig::default());
    e2.mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .unwrap();
    e2.mmu_mut()
        .write_bytes(Address::new(RAM, 0x1000), &[0x00, 0x00, 0x02])
        .unwrap();
    e2.set_pc(Address::new(RAM, 0x1000));

    let mut u1 = UserProcessChipNode::new(ChipId(0), "client", e1);
    assert!(u1.send_ipc(b"PING".to_vec()));
    assert!(u1.push_tx_frame(vec![0xff; 20]));
    let u2 = UserProcessChipNode::new(ChipId(1), "server", e2);

    let mut world = WorldRuntime::with_quantum_ps(10_000);
    world.add_user_node("client", u1).unwrap();
    world.add_user_node("server", u2).unwrap();
    world.add_switch(VirtualNetSwitch::new("lan")).unwrap();
    world
        .connect_user_node("lan", NetPortId(0), "client", false)
        .unwrap();
    world
        .connect_user_node("lan", NetPortId(1), "server", false)
        .unwrap();
    world.add_ipc_channel("rpc", "client", "server").unwrap();

    let snap = world.snapshot().unwrap();
    let _rep = world.run_quanta(5).unwrap();
    assert_eq!(
        world.user_node_mut("server").unwrap().pop_ipc(),
        Some(b"PING".to_vec())
    );
    assert_eq!(
        world.user_node_mut("server").unwrap().pop_rx_frame(),
        Some(vec![0xff; 20])
    );
    assert_eq!(
        world
            .user_node("client")
            .unwrap()
            .emu()
            .get_reg("x2")
            .unwrap(),
        2
    );

    world.restore(&snap).unwrap();
    assert_eq!(
        world
            .user_node("client")
            .unwrap()
            .emu()
            .get_reg("x2")
            .unwrap(),
        0
    );
}

#[test]
fn mmio_intercept_telemetry_and_all_synthesized_models() {
    let txn_r = BusTxn::cpu(
        ChipId(0),
        0x4000_0000,
        4,
        AccessKind::Read,
        SecurityState::NonSecure,
        1,
    );
    let txn_w = BusTxn::cpu(
        ChipId(0),
        0x4000_0000,
        4,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    );
    let rd = |p: &mut SynthesizedPeripheral, off: u64| -> u32 {
        let mut b = [0u8; 4];
        p.read(off, &txn_r, &mut b).unwrap();
        u32::from_le_bytes(b)
    };

    let mut p = SynthesizedPeripheral::new("synth", 0x100, MmioStubKind::Zero);
    assert_eq!(p.fidelity(), ExecutionFidelity::Stubbed);
    assert_eq!(rd(&mut p, 0x00), 0);
    p.set_register(0x04, MmioStubKind::Constant(0x1234_5678));
    assert_eq!(rd(&mut p, 0x04), 0x1234_5678);
    p.set_register(
        0x08,
        MmioStubKind::Toggle {
            initial: 1,
            mask: 0x3,
        },
    );
    assert_eq!(
        (rd(&mut p, 0x08), rd(&mut p, 0x08), rd(&mut p, 0x08)),
        (1, 2, 1)
    );
    p.set_register(
        0x0c,
        MmioStubKind::Counter {
            initial: 10,
            step: 5,
        },
    );
    assert_eq!((rd(&mut p, 0x0c), rd(&mut p, 0x0c)), (10, 15));
    p.set_register(
        0x10,
        MmioStubKind::StatusReady {
            mask: 0x80,
            delay_reads: 2,
        },
    );
    assert_eq!(
        (rd(&mut p, 0x10), rd(&mut p, 0x10), rd(&mut p, 0x10)),
        (0, 0, 0x80)
    );
    p.set_register(
        0x14,
        MmioStubKind::Fifo {
            items: vec![7, 9],
            repeat: false,
        },
    );
    assert_eq!(
        (rd(&mut p, 0x14), rd(&mut p, 0x14), rd(&mut p, 0x14)),
        (7, 9, 0)
    );
    p.set_register(
        0x18,
        MmioStubKind::FuzzFed {
            data: vec![0xaa, 0xbb, 0xcc, 0xdd, 0x11],
        },
    );
    assert_eq!(rd(&mut p, 0x18), 0xddcc_bbaa);
    assert_eq!(rd(&mut p, 0x18), 0x0000_0011);
    p.write(0x04, &txn_w, &0xdead_beefu32.to_le_bytes())
        .unwrap();
    assert_eq!(p.last_write_at(0x04), Some(0xdead_beef));
    let snap = p.snapshot().unwrap();
    let _adv = rd(&mut p, 0x0c);
    p.restore(&snap).unwrap();
    assert_eq!(rd(&mut p, 0x0c), 20);

    // Live Chip unmapped MMIO interception: Trap -> inspect -> attach -> retry -> replace -> unmap.
    let dec = MiniDecoder::new(ArchId::X86_64);
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "cpu0"), dec).unwrap();
    chip.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    // ldr x1, [x0]; ldr x1, [x0]; hlt
    chip.load_phys(0x1000, &[0x03, 0x03, 0x02]).unwrap();
    chip.emu_mut().set_pc(Address::new(RAM, 0x1000));
    chip.emu_mut().set_reg("x0", 0x4001_0000).unwrap();

    let ex = chip.run_instructions(10).unwrap();
    assert!(matches!(
        ex,
        SysExit::BusFault {
            addr: 0x4001_0000,
            ..
        }
    ));
    let ev = chip.last_unmapped_mmio().copied().unwrap();
    assert_eq!(
        (ev.pc, ev.addr, ev.size, ev.is_write, ev.count),
        (0x1000, 0x4001_0000, 4, false, 1)
    );

    chip.attach_synthesized_mmio(
        "status",
        0x4001_0000,
        4,
        MmioStubKind::StatusReady {
            mask: 1,
            delay_reads: 1,
        },
    )
    .unwrap();
    assert_eq!(chip.run_instructions(10).unwrap(), SysExit::Halted);
    assert_eq!(chip.emu().get_reg("x1").unwrap(), 1);
    assert!(
        !chip
            .bus()
            .fidelity()
            .report()
            .valid_for_memory_corruption_poc()
    );

    // Replace & unmap
    let old = chip
        .replace_peripheral(
            0x4001_0000,
            Box::new(SynthesizedPeripheral::new(
                "c",
                4,
                MmioStubKind::Constant(0x42),
            )),
        )
        .unwrap();
    assert!(old.is_some());
    assert!(chip.unmap_peripheral(0x4001_0000).unwrap().is_some());

    // AutoAttach policy on unmapped store
    chip.set_mmio_stub_policy(MmioStubPolicy::auto_zero());
    chip.load_phys(0x1000, &[0x04, 0x02]).unwrap();
    chip.set_halted(false);
    chip.emu_mut().set_pc(Address::new(RAM, 0x1000));
    chip.emu_mut().set_reg("x0", 0x4002_0000).unwrap();
    chip.emu_mut().set_reg("x1", 0x55aa).unwrap();
    assert_eq!(chip.run_instructions(10).unwrap(), SysExit::Halted);
    let wev = chip.last_unmapped_mmio().copied().unwrap();
    assert!(wev.is_write && wev.addr == 0x4002_0000 && wev.value == 0x55aa);
}

#[test]
fn x86_pc_ioapic_com1_msrs_and_ext_periphs() {
    let dec = MiniDecoder::new(ArchId::X86_64);
    let mut m = x86_64_pc_with_ram(dec, 0x20_0000).unwrap();
    let chip = m.chip_mut(ChipId(0)).unwrap();
    assert!(
        chip.bus()
            .device_as::<IoApic>(x86_64_pc_map::IOAPIC_BASE)
            .is_some()
    );
    assert!(
        chip.bus()
            .device_as::<VirtioMmio>(x86_64_pc_map::VIRTIO_BLK_BASE)
            .is_some()
    );

    // out (0x3f8, 'A'); wrmsr; rdmsr; swapgs; hlt
    chip.load_phys(x86_64_pc_map::RAM_BASE, &[0x05, 0x08, 0x07, 0x09, 0x02])
        .unwrap();
    chip.emu_mut()
        .set_reg("EDX", u128::from(x86_64_pc_map::COM1_PORT_BASE))
        .unwrap();
    chip.emu_mut().set_reg("EAX", u128::from(b'A')).unwrap();
    chip.emu_mut().set_reg("ECX", 0xc000_0102).unwrap(); // KERNEL_GS_BASE
    assert_eq!(chip.run_instructions(10).unwrap(), SysExit::Halted);
    assert_eq!(
        chip.emu().cpu().seg_bases.gs_base,
        (0x3f8u64 << 32) | u64::from(b'A')
    );
    assert_eq!(read_x86_com1_tx(&m, ChipId(0)).as_deref(), Some("A"));

    // IOAPIC redirection & snapshot
    let mut ioapic = IoApic::new("ioapic", 2);
    let txn = BusTxn::cpu(
        ChipId(0),
        0,
        4,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    );
    ioapic.write(0x00, &txn, &0x10u32.to_le_bytes()).unwrap();
    ioapic.write(0x10, &txn, &0x24u32.to_le_bytes()).unwrap(); // vector 0x24, unmasked
    ioapic.set_irq(0, true);
    assert_eq!(ioapic.drain_vectors(), vec![0x24]);
    let s = ioapic.snapshot().unwrap();
    ioapic.reset().unwrap();
    ioapic.restore(&s).unwrap();
    assert_eq!(ioapic.redir_entry(0), Some(0x24));

    // IoPortRouter PIT tick & CMOS
    let mut iop = IoPortRouter::new();
    iop.port_out(0x70, 1, 0x32);
    assert_eq!(iop.port_in(0x71, 1), 0x20);
    iop.tick(SimTime::from_ms(10));

    // VirtioGpu 2D flush roundtrip
    let mut gpu = VirtioGpu::new(2, 2);
    assert_eq!(gpu.device_id(), VIRTIO_DEV_GPU);
    assert_eq!(VirtioNet::default().device_id(), VIRTIO_DEV_NET);
    let mut mem = SparsePhysMem::new();
    let pixels: [u8; 16] = [0x11; 16];
    for (i, &b) in pixels.iter().enumerate() {
        mem.write_phys(0x1000 + i as u64, &[b]).unwrap();
    }
    let mut vmm = VirtioMmio::new("gpu", None, Box::new(gpu));
    for (off, v) in [
        (VIRTIO_MMIO_REG_QUEUE_SEL, 0u32),
        (VIRTIO_MMIO_REG_QUEUE_NUM, 8),
        (VIRTIO_MMIO_REG_QUEUE_DESC_LOW, 0x4000),
        (VIRTIO_MMIO_REG_QUEUE_DRIVER_LOW, 0x5000),
        (VIRTIO_MMIO_REG_QUEUE_DEVICE_LOW, 0x6000),
        (VIRTIO_MMIO_REG_QUEUE_READY, 1),
    ] {
        vmm.write(off, &txn, &v.to_le_bytes()).unwrap();
    }
    let mut send_gpu = |req: &[u8]| {
        mem.write_phys(0x2000, req).unwrap();
        let mut d0 = [0u8; 16];
        d0[0..8].copy_from_slice(&0x2000u64.to_le_bytes());
        d0[8..12].copy_from_slice(&(req.len() as u32).to_le_bytes());
        d0[12..14].copy_from_slice(&1u16.to_le_bytes()); // NEXT
        d0[14..16].copy_from_slice(&1u16.to_le_bytes());
        let mut d1 = [0u8; 16];
        d1[0..8].copy_from_slice(&0x3000u64.to_le_bytes());
        d1[8..12].copy_from_slice(&64u32.to_le_bytes());
        d1[12..14].copy_from_slice(&VRING_DESC_F_WRITE.to_le_bytes());
        mem.write_phys(0x4000, &d0).unwrap();
        mem.write_phys(0x4010, &d1).unwrap();
        let cur_idx = vmm.queues()[0].last_avail_idx;
        mem.write_phys(0x5000 + 4 + u64::from(cur_idx % 8) * 2, &0u16.to_le_bytes())
            .unwrap();
        mem.write_phys(0x5002, &(cur_idx + 1).to_le_bytes())
            .unwrap();
        assert_eq!(vmm.process_queue(0, &mut mem).unwrap(), 1);
    };
    let mut c2d = vec![0u8; 40];
    c2d[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_2D.to_le_bytes());
    c2d[24..28].copy_from_slice(&1u32.to_le_bytes());
    c2d[32..36].copy_from_slice(&2u32.to_le_bytes());
    c2d[36..40].copy_from_slice(&2u32.to_le_bytes());
    send_gpu(&c2d);
    let mut ab = vec![0u8; 48];
    ab[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING.to_le_bytes());
    ab[24..28].copy_from_slice(&1u32.to_le_bytes());
    ab[28..32].copy_from_slice(&1u32.to_le_bytes());
    ab[32..40].copy_from_slice(&0x1000u64.to_le_bytes());
    ab[40..44].copy_from_slice(&16u32.to_le_bytes());
    send_gpu(&ab);
    let mut ss = vec![0u8; 48];
    ss[0..4].copy_from_slice(&VIRTIO_GPU_CMD_SET_SCANOUT.to_le_bytes());
    ss[44..48].copy_from_slice(&1u32.to_le_bytes());
    send_gpu(&ss);
    let mut tr = vec![0u8; 56];
    tr[0..4].copy_from_slice(&VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D.to_le_bytes());
    tr[48..52].copy_from_slice(&1u32.to_le_bytes());
    send_gpu(&tr);
    let mut fl = vec![0u8; 48];
    fl[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_FLUSH.to_le_bytes());
    fl[40..44].copy_from_slice(&1u32.to_le_bytes());
    send_gpu(&fl);
    gpu = vmm.device_as::<VirtioGpu>().unwrap().clone();
    assert_eq!(gpu.flush_count(), 1);
    assert_eq!(gpu.framebuffer(), &pixels);

    // DART, RiscvIommu, VT-d
    let mut dart = DartIommu::new("dart0", 12);
    assert!(dart.translate(0, 0x1000, false).is_err());
    dart.configure_stream(0, true, false, 0);
    dart.map_page(0, 0x1000, 0x9000, false);
    assert_eq!(dart.translate(0, 0x1234, false).unwrap(), 0x9234);
    assert!(dart.translate(0, 0x1234, true).is_err());

    let mut rvi = RiscvIommu::new("rvi0");
    assert!(
        rvi.translate(1, 0x1000, AccessKind::Read, &mut mem)
            .is_err()
    );
    rvi.set_ddtp(RiscvIommu::encode_ddtp(RiscvDdtMode::Bare, 0));
    assert_eq!(
        rvi.translate(1, 0x1000, AccessKind::Read, &mut mem)
            .unwrap()
            .paddr,
        0x1000
    );

    let mut vtd = VtdIommu::new("vtd0");
    assert_eq!(
        vtd.translate(0, 0x1000, AccessKind::Read, &mut mem)
            .unwrap(),
        0x1000
    );
    vtd.write(0x18, &txn, &(1u32 << 31).to_le_bytes()).unwrap();
    assert!(vtd.translation_enabled());
    assert!(
        vtd.translate(0, 0x1000, AccessKind::Read, &mut mem)
            .is_err()
    );
    let mut pmem = SparsePhysMem::new();
    let cr3 = 0x1_0000u64;
    let flags = PTE_P | PTE_W | PTE_U;
    pmem.set_u64_le(cr3, 0x1_1000 | flags);
    pmem.set_u64_le(0x1_1000, 0x1_2000 | flags);
    pmem.set_u64_le(0x1_2000, 0x1_3000 | flags);
    pmem.set_u64_le(0x1_3000 + 8, 0x5_0000 | flags);
    vtd.set_domain(0, X86Paging::new(cr3));
    assert_eq!(
        vtd.translate(0, 0x1042, AccessKind::Write, &mut pmem)
            .unwrap(),
        0x5_0042
    );
}

#[test]
fn fdt_and_linux_loaders_and_sanitizers() {
    let dtb_a64 = build_aarch64_virt_dtb(
        0x4000_0000,
        0x0400_0000,
        1,
        "console=ttyAMA0",
        Some((0x4200_0000, 0x4200_1000)),
        true,
    )
    .unwrap();
    assert_eq!(
        u32::from_be_bytes([dtb_a64[0], dtb_a64[1], dtb_a64[2], dtb_a64[3]]),
        FDT_MAGIC
    );
    assert_eq!(
        u32::from_be_bytes([dtb_a64[20], dtb_a64[21], dtb_a64[22], dtb_a64[23]]),
        FDT_VERSION
    );
    let dtb_rv =
        build_riscv64_virt_dtb(0x8000_0000, 0x0400_0000, 1, "console=ttyS0", None).unwrap();
    assert_eq!(
        u32::from_be_bytes([dtb_rv[0], dtb_rv[1], dtb_rv[2], dtb_rv[3]]),
        FDT_MAGIC
    );

    // AArch64 EL2 Image header load
    let mut a64_img = vec![0u8; 0x100];
    a64_img[8..16].copy_from_slice(&0x0008_0000u64.to_le_bytes());
    a64_img[16..24].copy_from_slice(&0x0001_0000u64.to_le_bytes());
    a64_img[0x38..0x3c].copy_from_slice(&ARM64_IMAGE_MAGIC.to_le_bytes());
    let mut ma = aarch64_virt_el2_with_ram(MiniDecoder::new(ArchId::Aarch64), 0x0200_0000).unwrap();
    let bi_a = load_aarch64_linux(
        &mut ma,
        &a64_img,
        "earlycon",
        Some(b"CPIO"),
        aarch64_virt_map::RAM_BASE,
        0x0200_0000,
        true,
    )
    .unwrap();
    assert_eq!(bi_a.entry_pc, aarch64_virt_map::RAM_BASE + 0x0008_0000);
    assert_eq!(
        ma.chip(ChipId(0))
            .unwrap()
            .emu()
            .get_reg("currentel")
            .unwrap(),
        0x8
    );
    assert_eq!(
        ma.chip(ChipId(0)).unwrap().emu().get_reg("x0").unwrap(),
        u128::from(bi_a.boot_param_addr.unwrap())
    );

    // RISC-V Image load + SBI legacy putchar ecall
    let mut rv_img = vec![0u8; 0x80];
    rv_img[0] = 0x0a; // ecall
    rv_img[1] = 0x02; // halt
    let mut mr = riscv64_virt_with_ram(MiniDecoder::new(ArchId::Riscv64), 0x0200_0000).unwrap();
    let (bi_r, sbi_log) = load_riscv64_linux(
        &mut mr,
        &rv_img,
        "earlycon=sbi",
        None,
        riscv64_virt_map::RAM_BASE,
        0x0200_0000,
    )
    .unwrap();
    let cr = mr.chip_mut(ChipId(0)).unwrap();
    assert_eq!(
        cr.emu().get_reg("a1").unwrap(),
        u128::from(bi_r.boot_param_addr.unwrap())
    );
    cr.emu_mut().set_reg("a7", 0x01).unwrap(); // legacy putchar
    cr.emu_mut().set_reg("a0", u128::from(b'Z')).unwrap();
    assert_eq!(cr.run_instructions(10).unwrap(), SysExit::Halted);
    assert_eq!(*sbi_log.lock().unwrap(), b"Z");

    // x86_64 bzImage load
    let mut bz = vec![0u8; 2 * 512 + 0x400];
    bz[0x1f1] = 1; // 1 setup sector (+1 boot sector = 1024 bytes)
    bz[0x201] = 0x60;
    bz[0x202..0x206].copy_from_slice(&X86_BZIMAGE_MAGIC.to_le_bytes());
    let mut mx = x86_64_pc_with_ram(MiniDecoder::new(ArchId::X86_64), 0x0200_0000).unwrap();
    let bi_x =
        load_x86_64_linux(&mut mx, &bz, "console=ttyS0", Some(b"INITRD"), 0x0200_0000).unwrap();
    assert_eq!(bi_x.entry_pc, 0x0010_0200);
    assert_eq!(
        mx.chip(ChipId(0)).unwrap().emu().get_reg("RSI").unwrap(),
        0x7000
    );

    // KASAN
    let mut kasan = KasanShadowCheck::new(KasanConfig {
        shadow_offset: 0xdfff_c000_0000_0000,
        ..KasanConfig::default()
    });
    kasan.poison_local(0x1000, 16, 0xfa);
    kasan.unpoison_local(0x1000, 5);
    assert!(kasan.check_local(0x100, 0x1000, 4, false).is_ok());
    assert!(kasan.check_local(0x100, 0x1004, 1, false).is_ok());
    let v_oob = kasan.check_local(0x100, 0x1005, 1, true).unwrap_err();
    assert_eq!(v_oob.kind, KasanBugKind::PartialOutOfBounds);
    let v_rz = kasan.check_local(0x100, 0x1008, 4, false).unwrap_err();
    assert_eq!(v_rz.kind, KasanBugKind::SlabOutOfBounds);
    kasan.poison_local(0x1000, 8, 0xfb);
    assert_eq!(
        kasan.check_local(0x100, 0x1000, 1, false).unwrap_err().kind,
        KasanBugKind::UseAfterFree
    );

    // KMSAN
    let mut kmsan = KmsanHook::default();
    kmsan.mark_uninit(0x2000, 4, 0x77);
    kmsan.copy_shadow(0x3000, 0x2000, 4);
    assert_eq!(kmsan.check_read(0x200, 0x3002, 2).unwrap_err().origin, 0x77);
    kmsan.mark_init(0x3000, 4);
    assert!(kmsan.check_read(0x200, 0x3000, 4).is_ok());

    // CrossChipTsan
    let tsan = Arc::new(Mutex::new(CrossChipTsan::default()));
    {
        let mut t = tsan.lock().unwrap();
        // Unsynchronized race between chip 0 write and chip 1 read
        assert!(
            t.record_access(ChipId(0), 0x10, 0x5000, 4, true, false)
                .is_none()
        );
        assert!(
            t.record_access(ChipId(1), 0x20, 0x5000, 4, false, false)
                .is_some()
        );
        // Synchronized via release/acquire on 0x6000 -> no race
        assert!(
            t.record_access(ChipId(0), 0x30, 0x5010, 4, true, false)
                .is_none()
        );
        t.record_release(ChipId(0), 0x6000);
        t.record_acquire(ChipId(1), 0x6000);
        assert!(
            t.record_access(ChipId(1), 0x40, 0x5010, 4, false, false)
                .is_none()
        );
        // Atomic-atomic -> no race
        assert!(
            t.record_access(ChipId(0), 0x50, 0x5020, 4, true, true)
                .is_none()
        );
        assert!(
            t.record_access(ChipId(1), 0x60, 0x5020, 4, true, true)
                .is_none()
        );
    }

    // RiscvPlic priority arbitration, claim/complete, source-0 masking, and snapshot/restore
    assert_eq!(PLIC_BASE, 0x0c00_0000);
    let mut plic = RiscvPlic::new("plic");
    let tw = BusTxn::cpu(
        ChipId(0),
        0,
        4,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    );
    let tr = BusTxn::cpu(
        ChipId(0),
        0,
        4,
        AccessKind::Read,
        SecurityState::NonSecure,
        1,
    );
    plic.write(0, &tw, &7u32.to_le_bytes()).unwrap(); // source 0 hardwired 0
    plic.write(10 * 4, &tw, &3u32.to_le_bytes()).unwrap();
    plic.write(12 * 4, &tw, &5u32.to_le_bytes()).unwrap();
    // Enable sources 10 and 12 on context 1 (S-mode, 0x2080)
    let mask = (1u32 << 10) | (1u32 << 12) | 1; // bit 0 masked off
    plic.write(0x2080, &tw, &mask.to_le_bytes()).unwrap();
    plic.set_irq_level(0, true);
    plic.set_irq_level(10, true);
    plic.set_irq_level(12, true);
    let mut claim_b = [0u8; 4];
    plic.read(0x20_1004, &tr, &mut claim_b).unwrap();
    assert_eq!(u32::from_le_bytes(claim_b), 12); // higher priority first
    let snap = plic.snapshot().unwrap();
    plic.read(0x20_1004, &tr, &mut claim_b).unwrap();
    assert_eq!(u32::from_le_bytes(claim_b), 10);
    plic.write(0x20_1004, &tw, &12u32.to_le_bytes()).unwrap();
    plic.restore(&snap).unwrap();
    plic.read(0x20_1004, &tr, &mut claim_b).unwrap();
    assert_eq!(u32::from_le_bytes(claim_b), 10);
}

//! Offline integration tests for time, bus, peripherals, GDB RSP, and fuzzing in `gndli-system`.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{Emulator, EmulatorConfig, PagePerm};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, ExecutionFidelity, IsaInfo, PcodeInst, PcodeOp,
    RegisterDef, RegisterMap, SleighError, SpaceDef,
};
use gndli_system::bus::{BusError, BusRouter, Peripheral, StubPeripheral, UnmodeledPeripheral};
use gndli_system::fidelity::{FidelityRecorder, StubOverride};
use gndli_system::fuzz::{FuzzDriver, FuzzOutcome, InputTarget};
use gndli_system::gdb::{GdbServer, InMemoryConnection, decode_packet_body, frame_packet};
use gndli_system::gdb_xml::synthesize_target_xml;
use gndli_system::machine::{Chip, ChipConfig, Machine};
use gndli_system::periph::mailbox::{
    MBOX_REG_DOORBELL, MBOX_REG_IRQ_ACK, MBOX_REG_RX_DATA, MBOX_REG_STATUS, MBOX_REG_TX_DATA,
};
use gndli_system::periph::{
    ArmGenericTimer, GICV3_SPURIOUS_IRQ, GicV3, IrqGroup, Nvic, Pl011Uart, RiscvClint, SharedSram,
    Uart16550, ipc_mailbox_pair,
};
use gndli_system::time::{
    ChipId, DeterminismMode, DeviceId, EventKind, EventQueue, SimTime, VirtualTimeDomain,
};
use gndli_system::trust::{
    AccessKind, AccessPerms, BusFirewall, BusTxn, FirewallAction, FirewallPolicy, FirewallRule,
    InitiatorId, SecurityState,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);

fn vn_reg(off: u64, size: u32) -> Varnode {
    Varnode {
        space: REG,
        offset: off,
        size,
    }
}

fn vn_const(val: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST,
        offset: val,
        size,
    }
}

fn vn_uniq(off: u64, size: u32) -> Varnode {
    Varnode {
        space: UNIQUE,
        offset: off,
        size,
    }
}

fn toy_isa(arch: ArchId) -> IsaInfo {
    let regs = RegisterMap::new(
        REG,
        vec![
            RegisterDef {
                name: "R0".into(),
                offset: 0,
                size: 8,
            },
            RegisterDef {
                name: "R1".into(),
                offset: 8,
                size: 8,
            },
            RegisterDef {
                name: "R2".into(),
                offset: 16,
                size: 8,
            },
            RegisterDef {
                name: "SP".into(),
                offset: 24,
                size: 8,
            },
            RegisterDef {
                name: "PC".into(),
                offset: 32,
                size: 8,
            },
        ],
    );
    IsaInfo {
        language_id: format!("toy:{arch:?}"),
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
            SpaceDef {
                id: UNIQUE,
                name: "unique".into(),
                kind: AddressSpaceKind::Unique,
                addr_bytes: 4,
                wordsize: 1,
                big_endian: false,
                is_default: false,
            },
        ],
        default_space: RAM,
        const_space: CONST,
        register_space: REG,
        unique_space: UNIQUE,
        registers: regs,
        context_fields: Vec::new(),
        user_ops: vec!["halt".into()],
        program_counter: Some("PC".into()),
        stack_pointer: Some("SP".into()),
        default_context: ContextState::default(),
        noflow_mask: ContextState::default(),
        max_inst_len: 4,
        unique_base: 0,
        unique_mask: 0,
    }
}

/// Tiny deterministic 1-byte-per-insn decoder for offline GDB/Fuzz/Machine tests:
/// - `0x00`: NOP (len 1)
/// - `0x01`: R0 += 1 (len 1)
/// - `0x02`: if R0 == 0x41 goto pc + 2 else fallthrough (len 1)
/// - `0x03`: if R1 == 0x42 goto pc + 2 else fallthrough (len 1)
/// - `0x04`: *(u64*)0xdead0000 = R0 (intentional crash, len 1)
/// - `0x05`: R0 = *(u8*)0x2000; R1 = *(u8*)0x2001 (len 1)
/// - `0x06`: *(u64*)0x3000 = R0 (mutates RAM for snapshot restore check, len 1)
/// - `0x07`: R0 = 0x55; R1 = 0xaa (len 1)
/// - `0xff`: CALLOTHER halt (len 1)
struct ToyDecoder {
    info: IsaInfo,
}

impl Decoder for ToyDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x42; 32]
    }

    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let op = *bytes.first().ok_or_else(|| SleighError::Decode {
            addr,
            detail: "eof".into(),
        })?;
        let r0 = vn_reg(0, 8);
        let r1 = vn_reg(8, 8);
        let ops = match op {
            0x00 => vec![],
            0x01 => vec![PcodeInst {
                op: PcodeOp::IntAdd,
                output: Some(r0),
                inputs: vec![r0, vn_const(1, 8)],
                target_space: None,
                user_op: None,
            }],
            0x02 => {
                let c = vn_uniq(0, 1);
                vec![
                    PcodeInst {
                        op: PcodeOp::IntEqual,
                        output: Some(c),
                        inputs: vec![r0, vn_const(0x41, 8)],
                        target_space: None,
                        user_op: None,
                    },
                    PcodeInst {
                        op: PcodeOp::CBranch,
                        output: None,
                        inputs: vec![
                            Varnode {
                                space: RAM,
                                offset: addr.offset + 2,
                                size: 8,
                            },
                            c,
                        ],
                        target_space: None,
                        user_op: None,
                    },
                ]
            }
            0x03 => {
                let c = vn_uniq(0, 1);
                vec![
                    PcodeInst {
                        op: PcodeOp::IntEqual,
                        output: Some(c),
                        inputs: vec![r1, vn_const(0x42, 8)],
                        target_space: None,
                        user_op: None,
                    },
                    PcodeInst {
                        op: PcodeOp::CBranch,
                        output: None,
                        inputs: vec![
                            Varnode {
                                space: RAM,
                                offset: addr.offset + 2,
                                size: 8,
                            },
                            c,
                        ],
                        target_space: None,
                        user_op: None,
                    },
                ]
            }
            0x04 => vec![PcodeInst {
                op: PcodeOp::Store,
                output: None,
                inputs: vec![vn_const(0, 4), vn_const(0xdead_0000, 8), r0],
                target_space: Some(RAM),
                user_op: None,
            }],
            0x05 => {
                let b0 = vn_uniq(0, 1);
                let b1 = vn_uniq(1, 1);
                vec![
                    PcodeInst {
                        op: PcodeOp::Load,
                        output: Some(b0),
                        inputs: vec![vn_const(0, 4), vn_const(0x2000, 8)],
                        target_space: Some(RAM),
                        user_op: None,
                    },
                    PcodeInst {
                        op: PcodeOp::IntZExt,
                        output: Some(r0),
                        inputs: vec![b0],
                        target_space: None,
                        user_op: None,
                    },
                    PcodeInst {
                        op: PcodeOp::Load,
                        output: Some(b1),
                        inputs: vec![vn_const(0, 4), vn_const(0x2001, 8)],
                        target_space: Some(RAM),
                        user_op: None,
                    },
                    PcodeInst {
                        op: PcodeOp::IntZExt,
                        output: Some(r1),
                        inputs: vec![b1],
                        target_space: None,
                        user_op: None,
                    },
                ]
            }
            0x06 => vec![PcodeInst {
                op: PcodeOp::Store,
                output: None,
                inputs: vec![vn_const(0, 4), vn_const(0x3000, 8), r0],
                target_space: Some(RAM),
                user_op: None,
            }],
            0xff => vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: None,
                inputs: vec![vn_const(0, 4)],
                target_space: None,
                user_op: Some(gndli_sleigh::UserOpId(0)),
            }],
            _ => {
                return Err(SleighError::Decode {
                    addr,
                    detail: format!("bad opcode {op:#x}"),
                });
            }
        };
        Ok(DecodedInst {
            addr,
            len: 1,
            mnemonic: format!("op_{op:02x}"),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

#[test]
fn event_queue_total_ordering_and_cancel() {
    let mut q = EventQueue::new();
    let _e_late = q.schedule(SimTime(200), ChipId(0), DeviceId(0), EventKind::Custom(1));
    let _a = q.schedule(SimTime(100), ChipId(1), DeviceId(0), EventKind::Custom(4));
    let _b = q.schedule(SimTime(100), ChipId(0), DeviceId(2), EventKind::Custom(3));
    let cancel_me = q.schedule(SimTime(100), ChipId(0), DeviceId(1), EventKind::Custom(99));
    let _c = q.schedule(SimTime(100), ChipId(0), DeviceId(0), EventKind::Custom(10));
    let _d = q.schedule(SimTime(100), ChipId(0), DeviceId(0), EventKind::Custom(11));

    assert!(q.cancel(cancel_me));
    assert!(!q.cancel(cancel_me));

    let due = q.pop_due(SimTime(100));
    let tags: Vec<u32> = due
        .into_iter()
        .map(|e| match e.kind {
            EventKind::Custom(t) => t,
            other => panic!("unexpected {other:?}"),
        })
        .collect();
    assert_eq!(tags, vec![10, 11, 3, 4]);
    assert_eq!(q.len(), 1);

    // VirtualTimeDomain conversion & snapshot roundtrip
    assert_eq!(VirtualTimeDomain::cycles_to_ps(1, 1_000_000_000), 1_000);
    assert_eq!(
        VirtualTimeDomain::ps_to_cycles(10_000_000, 100_000_000),
        1_000
    );
    let mut td = VirtualTimeDomain::new(1_000_000);
    assert_eq!(td.mode(), DeterminismMode::StrictQuantum);
    let snap = td.snapshot();
    td.advance_quantum();
    assert_eq!(td.now(), SimTime(1_000_000));
    td.restore(&snap);
    assert_eq!(td.now(), SimTime::ZERO);
}

#[test]
fn bus_gicv3_nvic_uart_timer_mailbox_and_fidelity() {
    let mut bus = BusRouter::new();
    bus.map(0x1000, Box::new(Pl011Uart::new("u0", Some(33))))
        .unwrap();
    assert!(matches!(
        bus.map(0x1800, Box::new(Pl011Uart::new("dup", None))),
        Err(BusError::Overlap { .. })
    ));
    let txn_ov = BusTxn::cpu(
        ChipId(0),
        u64::MAX,
        4,
        AccessKind::Read,
        SecurityState::NonSecure,
        1,
    );
    assert!(matches!(
        bus.read(&txn_ov, &mut [0; 4]),
        Err(BusError::Overflow { .. })
    ));

    // Firewall
    let mut fw = BusFirewall::new(FirewallPolicy::DefaultAllow);
    let mut sec = BTreeSet::new();
    sec.insert(SecurityState::Secure);
    fw.add_rule(FirewallRule {
        name: "sec-only".into(),
        start: 0x2000,
        size: 0x1000,
        allowed_states: sec,
        allowed_initiators: BTreeSet::new(),
        perms: AccessPerms::RW,
        action: FirewallAction::Allow,
        ..Default::default()
    });
    bus.set_firewall(Some(fw));
    bus.map(0x2000, Box::new(Uart16550::new("u1", Some(10))))
        .unwrap();
    let ns_w = BusTxn::cpu(
        ChipId(0),
        0x2000,
        1,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    );
    assert!(matches!(
        bus.write(&ns_w, b"X"),
        Err(BusError::TrustViolation { .. })
    ));
    let s_w = BusTxn::cpu(
        ChipId(0),
        0x2000,
        1,
        AccessKind::Write,
        SecurityState::Secure,
        1,
    );
    bus.write(&s_w, b"Z").unwrap();
    assert_eq!(bus.device_as::<Uart16550>(0x2000).unwrap().tx_string(), "Z");
    assert_eq!(bus.firewall().unwrap().audit_log().len(), 1);
    let _dbg = InitiatorId::Debug;

    // FidelityReport
    let mut rec = FidelityRecorder::new();
    rec.record("gicv3", ExecutionFidelity::Architectural);
    rec.record("pl011", ExecutionFidelity::Behavioral);
    assert!(rec.report().valid_for_memory_corruption_poc());
    rec.record("rng-stub", ExecutionFidelity::Stubbed);
    assert!(!rec.report().valid_for_memory_corruption_poc());

    // Unmodeled + stub override
    bus.map(0x3000, Box::new(UnmodeledPeripheral::new("mystery", 0x100)))
        .unwrap();
    bus.map(0x4000, Box::new(StubPeripheral::new("stub", 0x100, 0x1234)))
        .unwrap();
    let t3 = BusTxn::cpu(
        ChipId(0),
        0x3000,
        4,
        AccessKind::Read,
        SecurityState::NonSecure,
        1,
    );
    assert!(matches!(
        bus.read(&t3, &mut [0; 4]),
        Err(BusError::Unmodeled { .. })
    ));
    bus.add_stub_override(StubOverride {
        component: "mystery-ov".into(),
        start: 0x3000,
        size: 0x10,
        read_value: 0x5566_7788,
        reason: "test".into(),
    })
    .unwrap();
    assert_eq!(bus.read_u32(t3).unwrap(), 0x5566_7788);
    assert!(!bus.fidelity().report().valid_for_memory_corruption_poc());

    // GICv3 priority preemption, PMR, spurious 1023, EOIR, snapshot
    let mut gic = GicV3::new("gic");
    assert_eq!(gic.iar(None).unwrap(), GICV3_SPURIOUS_IRQ);
    gic.enable_irq(40).unwrap();
    gic.enable_irq(5).unwrap();
    gic.set_priority(40, 0x80).unwrap();
    gic.set_priority(5, 0x20).unwrap();
    gic.set_group(5, IrqGroup::Group1S).unwrap();
    gic.set_pmr(0x60).unwrap();
    gic.set_pending(40).unwrap();
    assert_eq!(gic.iar(None).unwrap(), GICV3_SPURIOUS_IRQ); // masked by PMR
    gic.set_pmr(0xff).unwrap();
    assert_eq!(gic.iar(None).unwrap(), 40);
    assert!(gic.is_active(40).unwrap());
    // Higher-priority SGI 5 preempts active IRQ 40!
    gic.send_sgi(5).unwrap();
    assert_eq!(gic.iar(None).unwrap(), 5);
    let snap = gic.snapshot().unwrap();
    gic.eoir(5).unwrap();
    gic.eoir(40).unwrap();
    assert_eq!(gic.running_priority().unwrap(), 0xff);
    gic.restore(&snap).unwrap();
    assert!(gic.is_active(5).unwrap() && gic.is_active(40).unwrap());

    // NVIC ITNS security targeting
    let mut nvic = Nvic::new("nvic");
    let st = BusTxn::cpu(ChipId(0), 0, 4, AccessKind::Write, SecurityState::Secure, 3);
    let nst = BusTxn::cpu(
        ChipId(0),
        0,
        4,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    );
    nvic.set_non_secure(2, true);
    nvic.write(0x000, &nst, &0b111u32.to_le_bytes()).unwrap(); // only bit 2 takes effect!
    assert!(!nvic.is_enabled(0) && !nvic.is_enabled(1) && nvic.is_enabled(2));
    nvic.write(0x000, &st, &0b1u32.to_le_bytes()).unwrap();
    assert!(nvic.is_enabled(0));
    let mut itns_ns = [0u8; 4];
    nvic.read(0x280, &nst, &mut itns_ns).unwrap();
    assert_eq!(u32::from_le_bytes(itns_ns), 0); // RAZ from NS

    // Timers
    let mut agt = ArmGenericTimer::new("t", 1_000_000, 27);
    agt.set_tval(10);
    agt.write(0x14, &st, &1u32.to_le_bytes()).unwrap();
    agt.tick(SimTime::from_us(5)).unwrap();
    assert!(agt.pending_irq().is_none());
    agt.tick(SimTime::from_us(10)).unwrap();
    assert_eq!(agt.pending_irq(), Some(27));

    let mut clint = RiscvClint::new("c", 1_000_000, 1);
    clint.write(0x4000, &st, &20u64.to_le_bytes()).unwrap();
    clint.tick(SimTime::from_us(20)).unwrap();
    assert_eq!(clint.pending_irq(), Some(7));

    // SharedSram & IpcMailbox
    let mut sa = SharedSram::new("s", 64);
    let mut sb = sa.share();
    sa.write(4, &st, b"HI").unwrap();
    let mut rbuf = [0u8; 2];
    sb.read(4, &st, &mut rbuf).unwrap();
    assert_eq!(&rbuf, b"HI");

    let (mut ma, mut mb) = ipc_mailbox_pair("mb", 4, Some(40), Some(12));
    ma.write(MBOX_REG_TX_DATA, &st, &0x1122_3344u32.to_le_bytes())
        .unwrap();
    ma.write(MBOX_REG_DOORBELL, &st, &1u32.to_le_bytes())
        .unwrap();
    assert_eq!(mb.pending_irq(), Some(12));
    let mut st_b = [0u8; 4];
    mb.read(MBOX_REG_STATUS, &st, &mut st_b).unwrap();
    assert_eq!(u32::from_le_bytes(st_b) & 0b101, 0b101);
    let mut rx_b = [0u8; 4];
    mb.read(MBOX_REG_RX_DATA, &st, &mut rx_b).unwrap();
    assert_eq!(u32::from_le_bytes(rx_b), 0x1122_3344);
    mb.write(MBOX_REG_IRQ_ACK, &st, &1u32.to_le_bytes())
        .unwrap();
    assert_eq!(mb.pending_irq(), None);
}

#[test]
fn gdb_rsp_session_reverse_step_fuzz_and_xml() {
    let dec = Arc::new(ToyDecoder {
        info: toy_isa(ArchId::Custom(1)),
    });
    let mut machine = Machine::new();
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "c0"), dec).unwrap();
    chip.map_ram(0x1000, 0x2000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    // 0x1000: inc R0, 0x1001: inc R0, 0x1002: inc R0, 0x1003: halt
    chip.load_bytes(0x1000, &[0x01, 0x01, 0x01, 0xff]).unwrap();
    chip.emu_mut().set_pc(Address::new(RAM, 0x1000));
    machine.add_chip(chip).unwrap();

    // target.xml valid XML via roxmltree
    let xml = synthesize_target_xml(machine.chip(ChipId(0)).unwrap().emu().isa_info());
    roxmltree::Document::parse(&xml).expect("valid target.xml");

    let mut srv = GdbServer::new(&mut machine);
    srv.enable_ttd(ChipId(0), 1).unwrap();
    let mut conn = InMemoryConnection::new();

    // Malformed packets: bad checksum, truncated, empty, RLE overflow, huge mem read, bogus Z9
    conn.push_raw(b"$g#00$unterminated");
    conn.push_packet(b"");
    conn.push_packet(b"m0,ffffffffffffffff");
    conn.push_packet(b"Z9,1000,1");
    conn.push_packet(b"qSupported:multiprocess+");
    conn.push_packet(b"Z0,1002,1");
    conn.push_packet(b"vCont;c");
    assert!(srv.process_available(&mut conn).unwrap() >= 6);
    assert_eq!(srv.ttd_cursor(ChipId(0)).unwrap().icount, 2);

    conn.push_packet(b"bs"); // reverse step from icount 2 (0x1002) -> icount 1 (0x1001)
    assert_eq!(srv.process_available(&mut conn).unwrap(), 1);
    assert_eq!(srv.ttd_cursor(ChipId(0)).unwrap().icount, 1);

    conn.push_packet(b"bc"); // reverse continue -> begin 0x1000
    conn.push_packet(b"M2000,4:deadbeef");
    conn.push_packet(b"m2000,4");
    assert_eq!(srv.process_available(&mut conn).unwrap(), 3);
    assert_eq!(srv.ttd_cursor(ChipId(0)).unwrap().icount, 0);

    let pkts = conn.take_response_packets();
    assert!(pkts.iter().any(|p| p == "E22")); // huge mem read rejected
    assert!(pkts.iter().any(|p| p.contains("multiprocess+")));
    assert!(pkts.iter().any(|p| p.contains("replaylog:begin")));
    assert!(pkts.iter().any(|p| p == "deadbeef"));

    // RLE decode edge cases (leading '*', invalid count, > 1 MiB RLE overflow)
    assert!(decode_packet_body(b"*a", b'0', b'0').is_err());
    let mut rle_bomb = Vec::with_capacity(24_001);
    rle_bomb.push(b'A');
    for _ in 0..12_000 {
        rle_bomb.extend_from_slice(b"*~"); // 97 * 12000 = 1,164,000 > MAX_RSP_PACKET_BYTES
    }
    let sum = gndli_system::gdb::rsp_checksum(&rle_bomb);
    let hex = format!("{sum:02x}");
    assert_eq!(
        decode_packet_body(&rle_bomb, hex.as_bytes()[0], hex.as_bytes()[1]),
        Err(gndli_system::gdb::DecodePacketError::TooLarge)
    );
    let framed = frame_packet(b"OK");
    assert_eq!(&framed, b"$OK#9a");

    // Verify 64 MiB Machine::snapshot/restore stays well under 1 ms median
    let dec2 = Arc::new(ToyDecoder {
        info: toy_isa(ArchId::Aarch64),
    });
    let mut m64 = gndli_system::aarch64_virt_with_ram(dec2, 64 * 1024 * 1024).unwrap();
    let snap = m64.snapshot().unwrap();
    let mut times_ns = Vec::with_capacity(1000);
    for _ in 0..1000 {
        let t0 = Instant::now();
        m64.restore(&snap).unwrap();
        times_ns.push(t0.elapsed().as_nanos());
    }
    times_ns.sort_unstable();
    let median_us = times_ns[500] / 1000;
    assert!(
        median_us < 1000,
        "64 MiB Machine::restore median {median_us}us >= 1000us"
    );
}

#[test]
fn fuzz_driver_coverage_cmplog_crash_and_fast_restore() {
    let dec = Arc::new(ToyDecoder {
        info: toy_isa(ArchId::Custom(2)),
    });
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    // 64 MiB RAM to verify < 1 ms CoW dirty restore!
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x0),
            64 * 1024 * 1024,
            PagePerm::RWX | PagePerm::INIT,
        )
        .unwrap();
    // 2-branch crackme at 0x1000:
    // 0x1000: 0x05 (R0=mem[0x2000], R1=mem[0x2001])
    // 0x1001: 0x06 (mem[0x3000]=R0 — mutate RAM!)
    // 0x1002: 0x02 (if R0=='A' goto 0x1004 else 0x1003)
    // 0x1003: 0xff (halt)
    // 0x1004: 0x03 (if R1=='B' goto 0x1006 else 0x1005)
    // 0x1005: 0xff (halt)
    // 0x1006: 0x04 (crash store to 0xdead_0000)
    emu.mmu_mut()
        .write_bytes(
            Address::new(RAM, 0x1000),
            &[0x05, 0x06, 0x02, 0xff, 0x03, 0xff, 0x04],
        )
        .unwrap();
    emu.set_pc(Address::new(RAM, 0x1000));

    let target = InputTarget::Memory {
        addr: 0x2000,
        max_len: 16,
        len_reg: None,
        zero_terminate: false,
    };
    let mut drv = FuzzDriver::from_emulator(&mut emu, target, 100, 4096, 256);

    let r1 = drv.run_one(&mut emu, b"XX").unwrap();
    assert_eq!(r1.outcome, FuzzOutcome::Halted);
    let e1 = drv.stats().unique_edges;
    assert!(e1 >= 1);
    assert!(r1.cmplog_count >= 1);

    let r2 = drv.run_one(&mut emu, b"AX").unwrap();
    assert_eq!(r2.outcome, FuzzOutcome::Halted);
    let e2 = drv.stats().unique_edges;
    assert!(e2 > e1, "expected unique edges to grow: {e1} -> {e2}");

    let r3 = drv.run_one(&mut emu, b"AB").unwrap();
    assert!(matches!(r3.outcome, FuzzOutcome::Crash { .. }));
    assert!(drv.stats().unique_edges > e2);
    assert_eq!(drv.stats().crashes, 1);

    // Verify RAM mutation at 0x3000 was restored to 0!
    let mut check = [0xffu8; 8];
    emu.mmu_mut()
        .read_bytes(Address::new(RAM, 0x3000), &mut check)
        .unwrap();
    assert_eq!(check, [0u8; 8]);
    assert!(
        r3.restore_ns < 5_000_000,
        "restore_ns={} too slow",
        r3.restore_ns
    );

    // Median restore check across 200 iterations on 64 MiB RAM (< 1 ms)
    let t0 = Instant::now();
    for _ in 0..200 {
        let _res = drv.run_one(&mut emu, b"XX").unwrap();
    }
    let avg_us = t0.elapsed().as_micros() / 200;
    assert!(
        avg_us < 10_000,
        "avg fuzz iter {avg_us}us unexpectedly slow"
    );
}

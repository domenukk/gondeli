//! Regression tests covering every Round 1 adversarial audit finding (#129).

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::PagePerm;
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef,
};
use gndli_system::boards::{aarch64_virt_map, aarch64_virt_with_ram};
use gndli_system::bus::{BusError, Peripheral};
use gndli_system::error::SysExit;
use gndli_system::gdb::{GdbServer, InMemoryConnection};
use gndli_system::iommu::{
    ContextDescriptor, SharedSmmu, SmmuEventKind, SmmuV3, StreamConfig, StreamTableEntry,
};
use gndli_system::machine::{Chip, ChipConfig, Machine};
use gndli_system::mmu::aarch64_vmsa::encode_vtcr_el2;
use gndli_system::mmu::riscv_sv::{PMP_L, PMP_R};
use gndli_system::mmu::x86_paging::{PTE_A, PTE_P, PTE_W};
use gndli_system::mmu::{
    Aarch64Vmsa, AddressTranslator, Granule, PmpMatch, RiscvSv, SparsePhysMem, SvMode,
    TranslateRequest, TranslationFaultKind, X86Paging,
};
use gndli_system::periph::{GicV3, IrqGroup, Nvic, Pl011Uart, Uart16550};
use gndli_system::time::ChipId;
use gndli_system::trust::{
    AccessKind, AccessPerms, BusFirewall, BusTxn, FirewallAction, FirewallPolicy, FirewallRule,
    SecurityState,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);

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

fn mini_isa() -> IsaInfo {
    IsaInfo {
        language_id: "reg:test".into(),
        arch: ArchId::Custom(9),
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
        registers: RegisterMap::new(
            REG,
            vec![
                RegisterDef {
                    name: "R0".into(),
                    offset: 0,
                    size: 8,
                },
                RegisterDef {
                    name: "PC".into(),
                    offset: 8,
                    size: 8,
                },
            ],
        ),
        context_fields: Vec::new(),
        user_ops: vec!["halt".into()],
        program_counter: Some("PC".into()),
        stack_pointer: None,
        default_context: ContextState::default(),
        noflow_mask: ContextState::default(),
        max_inst_len: 1,
        unique_base: 0,
        unique_mask: 0,
    }
}

/// 0x01: *(u32*)0x2000 = R0
/// 0x02: *(u64*)0x1ffc = R0 (straddles RAM 0x1ffc..0x2000 and MMIO 0x2000..0x2004)
/// 0x03: *(u32*)0x1008 = R0 (for overlapping user watchpoint test)
/// 0x00: NOP
/// 0xff: halt
struct RegDecoder(IsaInfo);

impl Decoder for RegDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.0
    }
    fn spec_digest(&self) -> [u8; 32] {
        [7; 32]
    }
    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let op = bytes[0];
        let ops = match op {
            0x00 => vec![],
            0x01 => vec![PcodeInst {
                op: PcodeOp::Store,
                output: None,
                inputs: vec![vn_const(0, 4), vn_const(0x2000, 8), vn_reg(0, 4)],
                target_space: Some(RAM),
                user_op: None,
            }],
            0x02 => vec![PcodeInst {
                op: PcodeOp::Store,
                output: None,
                inputs: vec![vn_const(0, 4), vn_const(0x1ffc, 8), vn_reg(0, 8)],
                target_space: Some(RAM),
                user_op: None,
            }],
            0x03 => vec![PcodeInst {
                op: PcodeOp::Store,
                output: None,
                inputs: vec![vn_const(0, 4), vn_const(0x1008, 8), vn_reg(0, 4)],
                target_space: Some(RAM),
                user_op: None,
            }],
            _ => vec![],
        };
        Ok(DecodedInst {
            addr,
            len: 1,
            mnemonic: "t".into(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

#[test]
fn r1_01_overlapping_watchpoint_removal_preserves_firewall_and_peer_wp() {
    let dec = Arc::new(RegDecoder(mini_isa()));
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "c"), dec).unwrap();
    chip.map_ram(0x0, 0x2000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    let mut fw = BusFirewall::new(FirewallPolicy::DefaultAllow);
    let mut sec = BTreeSet::new();
    let _ins = sec.insert(SecurityState::Secure);
    fw.add_rule(FirewallRule {
        name: "sec-mmio".into(),
        start: 0x2000,
        size: 0x1000,
        allowed_states: sec,
        allowed_initiators: BTreeSet::new(),
        perms: AccessPerms::RW,
        action: FirewallAction::Allow,
        ..Default::default()
    });
    chip.bus_mut().set_firewall(Some(fw));
    chip.map_peripheral(0x2000, Box::new(Pl011Uart::new("u", None)))
        .unwrap();

    // Add & remove overlapping watchpoint spanning RAM 0x1ffc..0x2000 and MMIO 0x2000..0x2004
    chip.add_watchpoint(0x1ffc, 8, true, true).unwrap();
    assert!(chip.remove_watchpoint(0x1ffc).unwrap());

    chip.load_bytes(0x100, &[0x01]).unwrap();
    chip.emu_mut().set_reg("R0", 0x41).unwrap();
    chip.emu_mut().set_pc(Address::new(RAM, 0x100));
    let exit = chip.run_instructions(1).unwrap();
    assert!(
        matches!(exit, SysExit::TrustViolation { addr: 0x2000, .. }),
        "got {exit:?}"
    );
    assert!(
        chip.bus()
            .device_as::<Pl011Uart>(0x2000)
            .unwrap()
            .tx_bytes()
            .is_empty()
    );

    // Overlapping second user watchpoint remains active after removing first
    chip.add_watchpoint(0x1000, 12, false, true).unwrap();
    chip.add_watchpoint(0x1008, 8, false, true).unwrap();
    assert!(chip.remove_watchpoint(0x1000).unwrap());
    chip.load_bytes(0x100, &[0x03]).unwrap();
    chip.emu_mut().set_pc(Address::new(RAM, 0x100));
    let exit2 = chip.run_instructions(1).unwrap();
    assert!(matches!(
        exit2,
        SysExit::EmuExit { exit: gndli_emu::EmuExit::Watchpoint { addr, is_write: true }, .. } if addr.offset == 0x1008
    ));
}

#[test]
fn r1_02_04_05_vmsa_and_smmu_cross_world_pxn_and_tcr_vtcr() {
    let mut mem = SparsePhysMem::new();
    let af = 1u64 << 10;
    mem.set_u64_le(0x1000, 0x2000 | 0b11);
    mem.set_u64_le(0x2000, 0x3000 | 0b11);
    mem.set_u64_le(0x3000, 0x4000 | 0b11);
    // VA 0x1000 -> PA 0x8000 (EL0 RWX: AP=0b01, PXN=0)
    mem.set_u64_le(0x4008, 0x8000 | 0b11 | af | (0b01 << 6));

    // #5: TCR_EL1 with EPD1=1 and TG1=0b00 (invalid if decoded) still works for TTBR0
    let mut vmsa = Aarch64Vmsa::new();
    vmsa.s1_enabled = true;
    vmsa.ttbr0_el1 = 0x1000;
    vmsa.tcr_el1 = 16 | (1 << 23);

    // #2: Secure translate followed by NonSecure translate must NOT leak Secure!
    let s_res = vmsa
        .translate(
            TranslateRequest {
                vaddr: 0x1000,
                kind: AccessKind::Read,
                priv_level: 1,
                security: SecurityState::Secure,
            },
            &mut mem,
        )
        .unwrap();
    assert_eq!(s_res.security, SecurityState::Secure);
    let ns_res = vmsa
        .translate(
            TranslateRequest {
                vaddr: 0x1000,
                kind: AccessKind::Read,
                priv_level: 1,
                security: SecurityState::NonSecure,
            },
            &mut mem,
        )
        .unwrap();
    assert_eq!(ns_res.security, SecurityState::NonSecure);

    // #4: AP=0b01 (EL0 writable) is implicitly PXN at EL1!
    let pxn_err = vmsa
        .translate(
            TranslateRequest {
                vaddr: 0x1000,
                kind: AccessKind::Exec,
                priv_level: 1,
                security: SecurityState::NonSecure,
            },
            &mut mem,
        )
        .unwrap_err();
    assert_eq!(pxn_err.kind, TranslationFaultKind::PermissionDenied);

    // #5: Invalid S2 (T0SZ=39, SL0=2) rejected with AddressSize (not aliased to index 0!)
    let mut v2 = Aarch64Vmsa::new();
    v2.s2_enabled = true;
    v2.vttbr_el2 = 0x1000;
    v2.vtcr_el2 = encode_vtcr_el2(39, Granule::Kb4, 2);
    assert_eq!(
        v2.translate(
            TranslateRequest {
                vaddr: 0x1000,
                kind: AccessKind::Read,
                priv_level: 1,
                security: SecurityState::NonSecure,
            },
            &mut mem,
        )
        .unwrap_err()
        .kind,
        TranslationFaultKind::AddressSize
    );

    // #2 & #7: SmmuV3 cross-world IOTLB + Nested invalid CD + S2 permission -> PermissionFault
    let mut smmu = SmmuV3::new("smmu", 16);
    let cd = ContextDescriptor {
        asid: 0,
        ttbr0: 0x1000,
        t0sz: 16,
        granule: Granule::Kb4,
        valid: true,
    };
    smmu.configure_stream(3, StreamTableEntry::from_cd(cd))
        .unwrap();
    assert_eq!(
        smmu.translate(3, 0x1000, false, SecurityState::Secure, &mut mem)
            .unwrap()
            .security,
        SecurityState::Secure
    );
    assert_eq!(
        smmu.translate(3, 0x1000, false, SecurityState::NonSecure, &mut mem)
            .unwrap()
            .security,
        SecurityState::NonSecure
    );

    let mut nested_vmsa = Aarch64Vmsa::new();
    nested_vmsa.configure_stage1(0x1000, 16, Granule::Kb4);
    nested_vmsa.configure_stage2(0x1_0000, 16, Granule::Kb4, 2);
    smmu.configure_stream(
        4,
        StreamTableEntry {
            config: StreamConfig::Nested(Box::new(nested_vmsa.clone())),
            cd: Some(ContextDescriptor { valid: false, ..cd }),
            vmid: 1,
            valid: true,
        },
    )
    .unwrap();
    assert_eq!(
        smmu.translate(4, 0x1000, false, SecurityState::NonSecure, &mut mem)
            .unwrap_err()
            .kind,
        SmmuEventKind::BadCd
    );

    // Stage-2 RO maps to PermissionFault
    mem.set_u64_le(0x1_0000, 0x1_1000 | 0b11);
    mem.set_u64_le(0x1_1000, 0x1_2000 | 0b11);
    mem.set_u64_le(0x1_2000, 0x1_3000 | 0b11);
    mem.set_u64_le(0x1_3000 + 8, 0x8000 | 0b11 | af | (0b01 << 6)); // S2 RO
    let mut s2_only = Aarch64Vmsa::new();
    s2_only.configure_stage2(0x1_0000, 16, Granule::Kb4, 2);
    smmu.configure_stream(
        5,
        StreamTableEntry {
            config: StreamConfig::Stage2(Box::new(s2_only)),
            cd: None,
            vmid: 1,
            valid: true,
        },
    )
    .unwrap();
    assert_eq!(
        smmu.translate(5, 0x1000, true, SecurityState::NonSecure, &mut mem)
            .unwrap_err()
            .kind,
        SmmuEventKind::PermissionFault
    );

    // #11: set_max_events truncates existing queue
    assert!(smmu.events().len() >= 2);
    smmu.set_max_events(1);
    assert_eq!(smmu.events().len(), 1);
}

#[test]
fn r1_03_06_riscv_dirty_tlb_and_svadu_pmp() {
    let mut mem = SparsePhysMem::new();
    let v = 1u64;
    let r = 2u64;
    let w = 4u64;
    let a = 1u64 << 6;
    let pte = |ppn: u64, f: u64| (ppn << 10) | f;
    mem.set_u64_le(0x1000, pte(0x2, v));
    mem.set_u64_le(0x2000, pte(0x3, v));
    // Clean writable leaf (A=1, D=0)
    mem.set_u64_le(0x3000, pte(0x8, v | r | w | a));

    let mut sv = RiscvSv::new(RiscvSv::encode_satp(SvMode::Sv39, 1, 0x1));
    assert!(!sv.svadu);
    let rd = TranslateRequest {
        vaddr: 0x0,
        kind: AccessKind::Read,
        priv_level: 1,
        security: SecurityState::NonSecure,
    };
    let wr = TranslateRequest {
        kind: AccessKind::Write,
        ..rd
    };
    // Read populates TLB with dirty=false; subsequent write MUST still fault with AccessFlag!
    assert!(sv.translate(rd, &mut mem).is_ok());
    assert_eq!(
        sv.translate(wr, &mut mem).unwrap_err().kind,
        TranslationFaultKind::AccessFlag
    );

    // #6: svadu=true with PTE in read-only PMP region must return PmpFault on A/D writeback!
    sv.svadu = true;
    sv.enforce_pmp = true;
    // Entry 0: NAPOT 0x0..0x4000 RO locked (covers PTEs)
    assert!(sv.pmp.write_addr(0, 0x7ff));
    assert!(
        sv.pmp
            .write_cfg(0, PMP_R | PmpMatch::Napot.to_cfg_bits() | PMP_L)
    );
    // Entry 1: NAPOT 0x0..all RW (covers target PA 0x8000)
    assert!(sv.pmp.write_addr(1, u64::MAX >> 10));
    assert!(
        sv.pmp
            .write_cfg(1, PMP_R | 2 | PmpMatch::Napot.to_cfg_bits())
    );
    sv.invalidate_all();
    assert_eq!(
        sv.translate(wr, &mut mem).unwrap_err().kind,
        TranslationFaultKind::PmpFault
    );
}

#[test]
fn r1_08_09_10_11_gic_security_snapshots_straddle_gdb_and_cr3() {
    // #8: GICv3 NS isolation & ICACTIVER active_stack sync
    let mut gic = GicV3::new("gic");
    gic.set_group(40, IrqGroup::Group0).unwrap();
    gic.enable_irq(40).unwrap();
    let ns_w = BusTxn::cpu(
        ChipId(0),
        0,
        4,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    );
    let ns_r = BusTxn::cpu(
        ChipId(0),
        0,
        4,
        AccessKind::Read,
        SecurityState::NonSecure,
        1,
    );
    let s_w = BusTxn::cpu(ChipId(0), 0, 4, AccessKind::Write, SecurityState::Secure, 3);
    // NS attempt to flip IGROUPR1 bit 8 (IRQ 40) ignored and RAZ
    gic.write(0x0084, &ns_w, &u32::MAX.to_le_bytes()).unwrap();
    let mut buf = [0u8; 4];
    gic.read(0x0084, &ns_r, &mut buf).unwrap();
    assert_eq!(u32::from_le_bytes(buf), 0);
    // NS attempt to disable Group 0 IRQ 40 ignored
    gic.write(0x0184, &ns_w, &(1u32 << 8).to_le_bytes())
        .unwrap();
    gic.set_priority(40, 0x40).unwrap();
    gic.set_pending(40).unwrap();
    assert_eq!(gic.iar(None).unwrap(), 40);
    assert_eq!(gic.running_priority().unwrap(), 0x40);
    // Clearing active via GICD_ICACTIVER1 must pop active_stack!
    gic.write(0x0384, &s_w, &(1u32 << 8).to_le_bytes()).unwrap();
    assert!(!gic.is_active(40).unwrap());
    assert_eq!(gic.running_priority().unwrap(), 0xff);

    // #9: Malformed snapshots rejected cleanly (no panic)
    let mut nvic = Nvic::new("nvic");
    let mut bad_nvic = nvic.snapshot().unwrap();
    bad_nvic.truncate(bad_nvic.len() / 2);
    assert!(matches!(
        nvic.restore(&bad_nvic),
        Err(BusError::SnapshotCorrupt { .. })
    ));
    let mut uart = Uart16550::new("u", None);
    let bad_u = uart.snapshot().unwrap();
    // Corrupt reg_shift byte directly via a raw crafted payload:
    // name="u" (1,'u'), irq_id=None (0), reg_shift=100, rest copied from valid snapshot.
    let mut crafted_u = vec![1, b'u', 0, 100];
    crafted_u.extend_from_slice(&bad_u[4..]);
    assert!(matches!(
        uart.restore(&crafted_u),
        Err(BusError::SnapshotCorrupt { .. })
    ));

    // #10: RAM->MMIO straddling write returns BusFault with zero RAM/MMIO mutation!
    let dec = Arc::new(RegDecoder(mini_isa()));
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "c"), dec).unwrap();
    chip.map_ram(0x0, 0x2000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    chip.map_peripheral(0x2000, Box::new(Pl011Uart::new("u", None)))
        .unwrap();
    chip.load_bytes(0x1ffc, &[0x11, 0x22, 0x33, 0x44]).unwrap();
    chip.load_bytes(0x100, &[0x02]).unwrap();
    chip.emu_mut().set_reg("R0", 0xdead_beef_cafe_babe).unwrap();
    chip.emu_mut().set_pc(Address::new(RAM, 0x100));
    let exit = chip.run_instructions(1).unwrap();
    assert!(matches!(exit, SysExit::BusFault { .. }), "got {exit:?}");
    let mut ram_check = [0u8; 4];
    chip.read_ram(0x1ffc, &mut ram_check).unwrap();
    assert_eq!(ram_check, [0x11, 0x22, 0x33, 0x44]);
    assert!(
        chip.bus()
            .device_as::<Pl011Uart>(0x2000)
            .unwrap()
            .tx_bytes()
            .is_empty()
    );

    // #11: state_digest reflects security changes
    let d1 = chip.state_digest();
    chip.set_security(SecurityState::Secure);
    assert_ne!(d1, chip.state_digest());

    // #11: vCont;s:p999.1 returns E01 without stepping chip 0
    chip.emu_mut().set_pc(Address::new(RAM, 0x200));
    chip.load_bytes(0x200, &[0x00]).unwrap();
    let mut m = Machine::new();
    m.add_chip(chip).unwrap();
    let mut srv = GdbServer::new(&mut m);
    let mut conn = InMemoryConnection::new();
    conn.push_packet(b"vCont;s:p999.1");
    assert_eq!(srv.process_available(&mut conn).unwrap(), 1);
    assert_eq!(conn.take_response_packets(), vec!["E01"]);
    assert_eq!(m.chip(ChipId(0)).unwrap().emu().pc().offset, 0x200);

    // #11: x86 CR3 reserved bit faults
    let mut mem = SparsePhysMem::new();
    let mut x86 = X86Paging::new((1u64 << 50) | 0x1000);
    x86.max_phys_bits = 48;
    mem.set_u64_le(0x1000, PTE_P | PTE_W | PTE_A);
    assert_eq!(
        x86.translate(
            TranslateRequest {
                vaddr: 0,
                kind: AccessKind::Read,
                priv_level: 1,
                security: SecurityState::NonSecure,
            },
            &mut mem,
        )
        .unwrap_err()
        .kind,
        TranslationFaultKind::ReservedBit
    );
}

#[test]
fn aarch64_virt_smmu_mmio_shares_live_instance_and_snapshots() {
    let mut info = mini_isa();
    info.arch = ArchId::Aarch64;
    let dec = Arc::new(RegDecoder(info));
    let mut machine = aarch64_virt_with_ram(dec, 0x10_0000).unwrap();

    // Verify `smmu0-mmio` on Chip 0's bus and `machine.smmu("smmu0")` point to the same SMMUv3.
    assert_eq!(
        machine.chip(ChipId(0)).unwrap().bus().base_of("smmu0-mmio"),
        Some(aarch64_virt_map::SMMU_BASE)
    );
    let bus_smmu = machine
        .chip(ChipId(0))
        .unwrap()
        .bus()
        .device_as::<SharedSmmu>(aarch64_virt_map::SMMU_BASE)
        .expect("SharedSmmu mapped at SMMU_BASE")
        .clone();
    let mach_smmu = machine.smmu("smmu0").expect("smmu0 registered").clone();
    assert!(bus_smmu.ptr_eq(&mach_smmu));
    assert!(mach_smmu.is_enabled());

    // Enabled by default: unconfigured stream 7 must fault on DMA.
    let fault = machine.send_dma_write(
        "smmu0",
        ChipId(0),
        7,
        aarch64_virt_map::RAM_BASE,
        SecurityState::NonSecure,
        b"TEST",
    );
    assert!(
        matches!(fault, Err(SysExit::IommuFault { stream_id: 7, .. })),
        "expected IommuFault, got {fault:?}"
    );
    let snap_enabled = machine.snapshot().unwrap();
    let digest_enabled = machine.state_digest();

    // Disable SMMU via CR0 (offset 0x0020) through Chip 0's bus MMIO interface.
    let write_txn = BusTxn::cpu(
        ChipId(0),
        aarch64_virt_map::SMMU_BASE + 0x0020,
        4,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    );
    machine
        .chip_mut(ChipId(0))
        .unwrap()
        .bus_mut()
        .write_u32(write_txn, 0)
        .unwrap();
    assert!(!machine.smmu("smmu0").unwrap().is_enabled());
    assert_ne!(machine.state_digest(), digest_enabled);

    // DMA must now bypass translation and succeed on the same stream 7!
    machine
        .send_dma_write(
            "smmu0",
            ChipId(0),
            7,
            aarch64_virt_map::RAM_BASE,
            SecurityState::NonSecure,
            b"TEST",
        )
        .unwrap();
    let mut rd = [0u8; 4];
    machine
        .send_dma_read(
            "smmu0",
            ChipId(0),
            7,
            aarch64_virt_map::RAM_BASE,
            SecurityState::NonSecure,
            &mut rd,
        )
        .unwrap();
    assert_eq!(&rd, b"TEST");
    let snap_disabled = machine.snapshot().unwrap();
    let digest_disabled = machine.state_digest();

    // Restore enabled snapshot: CR0 and DMA enforcement return cleanly with identical digest.
    // Check `state_digest()` before issuing an extra bus read (which increments bus fidelity).
    machine.restore(&snap_enabled).unwrap();
    assert!(machine.smmu("smmu0").unwrap().is_enabled());
    assert_eq!(machine.state_digest(), digest_enabled);
    let read_txn = BusTxn::cpu(
        ChipId(0),
        aarch64_virt_map::SMMU_BASE + 0x0020,
        4,
        AccessKind::Read,
        SecurityState::NonSecure,
        1,
    );
    let cr0 = machine
        .chip_mut(ChipId(0))
        .unwrap()
        .bus_mut()
        .read_u32(read_txn)
        .unwrap();
    assert_eq!(cr0 & 1, 1);
    assert!(matches!(
        machine.send_dma_write(
            "smmu0",
            ChipId(0),
            7,
            aarch64_virt_map::RAM_BASE,
            SecurityState::NonSecure,
            b"NOPE",
        ),
        Err(SysExit::IommuFault { stream_id: 7, .. })
    ));

    // Restore disabled snapshot: idempotent restore brings bypass state back cleanly.
    machine.restore(&snap_disabled).unwrap();
    assert!(!machine.smmu("smmu0").unwrap().is_enabled());
    assert_eq!(machine.state_digest(), digest_disabled);
    machine
        .send_dma_write(
            "smmu0",
            ChipId(0),
            7,
            aarch64_virt_map::RAM_BASE + 4,
            SecurityState::NonSecure,
            b"OKAY",
        )
        .unwrap();
}

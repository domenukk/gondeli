// SPDX-License-Identifier: MIT OR Apache-2.0
//! Regression tests closing all 7 remaining Wave-8 `gndli-system` polish minors.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{Emulator, EmulatorConfig, PagePerm, SharedRamRegion};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef,
};
use gndli_system::periph::virtio::VIRTIO_MMIO_SIZE;
use gndli_system::periph::virtio_net::NetPortId;
use gndli_system::{
    ARM_SCTLR_M, ARM_TTBCR_EAE, Aarch64GuardedExt, Aarch64Vmsa, AccessKind, AccessPerms,
    Armv7LpaeMmu, BusTxn, Chip, ChipConfig, ChipId, ChipTranslator, ContextDescriptor,
    FirewallAction, FirewallPolicy, FirewallRule, Granule, GuardedLevel, Machine, Peripheral,
    PhysMem, RegionFirewallPeriph, RegisterFirewallPeriph, SecurityState, SharedFabricFirewall,
    SharedIommu, SmmuCommand, SmmuEventKind, SmmuV3, SnapshotV4, SparsePhysMem, StreamConfig,
    StreamTableEntry, SysExit, UserProcessChipNode, VIRTIO_NET_HDR_LEN, VirtioDevice, VirtioMmio,
    VirtioNet, VirtqChain, VirtualNetSwitch, WorldGateTaintPolicy, WorldRuntime,
    WorldSharedRamAttachment, WorldSharedRamLink, WorldSnapshot, WorldTaintTracker,
};
#[cfg(not(target_arch = "wasm32"))]
use gndli_system::{PeerFrame, WorldPeerBridge};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const NET_BASE: u64 = 0x1000_0000;

struct ToyMemDecoder {
    info: IsaInfo,
}

impl ToyMemDecoder {
    fn new(arch: ArchId) -> Arc<Self> {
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
                    name: "PC".into(),
                    offset: 16,
                    size: 8,
                },
            ],
        );
        let info = IsaInfo {
            language_id: "toy:mem".into(),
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
            registers: regs,
            context_fields: Vec::new(),
            user_ops: Vec::new(),
            program_counter: Some("PC".into()),
            stack_pointer: None,
            default_context: ContextState::default(),
            noflow_mask: ContextState::default(),
            max_inst_len: 1,
            unique_base: 0,
            unique_mask: 0,
        };
        Arc::new(Self { info })
    }
}

fn vn(space: AddressSpaceId, offset: u64, size: u32) -> Varnode {
    Varnode {
        space,
        offset,
        size,
    }
}

impl Decoder for ToyMemDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x77; 32]
    }

    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let &op = bytes.first().ok_or_else(|| SleighError::Decode {
            addr,
            detail: "empty".into(),
        })?;
        let r0_4 = vn(REG, 0, 4);
        let r1_8 = vn(REG, 8, 8);
        let sp0 = vn(CONST, 0, 4);
        let one_4 = vn(CONST, 1, 4);
        let load = PcodeInst {
            op: PcodeOp::Load,
            output: Some(r0_4),
            inputs: vec![sp0, r1_8],
            target_space: Some(RAM),
            user_op: None,
        };
        let add = PcodeInst {
            op: PcodeOp::IntAdd,
            output: Some(r0_4),
            inputs: vec![r0_4, one_4],
            target_space: None,
            user_op: None,
        };
        let store = PcodeInst {
            op: PcodeOp::Store,
            output: None,
            inputs: vec![sp0, r1_8, r0_4],
            target_space: Some(RAM),
            user_op: None,
        };
        let (mnemonic, ops) = match op {
            0x01 => ("str", vec![store]),
            0x02 => ("ldr", vec![load]),
            0x03 => ("inc", vec![load, add, store]),
            _ => ("nop", Vec::new()),
        };
        Ok(DecodedInst {
            addr,
            len: 1,
            mnemonic: mnemonic.into(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

fn read_u32_chip(chip: &Chip, addr: u64) -> u32 {
    let mut b = [0u8; 4];
    chip.read_phys(addr, &mut b).unwrap();
    u32::from_le_bytes(b)
}

fn build_4lvl_table(mem: &mut SparsePhysMem, l0: u64, l1: u64, l2: u64, l3: u64, leaf: u64) {
    mem.set_u64_le(l0, l1 | 0b11);
    mem.set_u64_le(l1, l2 | 0b11);
    mem.set_u64_le(l2, l3 | 0b11);
    mem.set_u64_le(l3, leaf);
}

#[test]
fn item1_rmw_carveout_and_world_shared_ram_sync() {
    let fw = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    // 0x2000: read-only carveout in fabric firewall.
    fw.add_rule(FirewallRule {
        name: "ro-fw".into(),
        start: 0x2000,
        size: 0x1000,
        allowed_states: BTreeSet::from([SecurityState::NonSecure]),
        perms: AccessPerms::READ,
        action: FirewallAction::Allow,
        rule_id: 1,
        ..Default::default()
    });
    // 0x3000: RW in fabric firewall, but RO in guarded_ext.
    fw.add_rule(FirewallRule {
        name: "rw-fw-ro-ext".into(),
        start: 0x3000,
        size: 0x1000,
        allowed_states: BTreeSet::from([SecurityState::NonSecure]),
        perms: AccessPerms::RW,
        action: FirewallAction::Allow,
        rule_id: 2,
        ..Default::default()
    });
    // 0x4000: RW everywhere (RMW must succeed).
    fw.add_rule(FirewallRule {
        name: "rw-ok".into(),
        start: 0x4000,
        size: 0x1000,
        allowed_states: BTreeSet::from([SecurityState::NonSecure]),
        perms: AccessPerms::RW,
        action: FirewallAction::Allow,
        rule_id: 3,
        ..Default::default()
    });

    let mut chip = Chip::new(
        ChipConfig::new(ChipId(0), "ap0"),
        ToyMemDecoder::new(ArchId::Aarch64),
    )
    .unwrap();
    chip.map_ram(0x1000, 0x4000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    // 0x1000: ldr, 0x1001: inc
    chip.load_phys(0x1000, &[0x02, 0x03]).unwrap();
    chip.load_phys(0x2000, &0x1234_5678u32.to_le_bytes())
        .unwrap();
    chip.load_phys(0x3000, &0xdead_beefu32.to_le_bytes())
        .unwrap();
    chip.load_phys(0x4000, &41u32.to_le_bytes()).unwrap();
    let mut ext = Aarch64GuardedExt::new();
    ext.add_ro_range(0x3000, 0x1000, true).unwrap();
    chip.set_guarded_ext(Some(ext));

    let mut m = Machine::new();
    m.add_chip(chip).unwrap();
    m.set_fabric_firewall(Some(fw));

    // Read-only fabric firewall: load succeeds, RMW fails without mutating RAM.
    {
        let c = m.chip_mut(ChipId(0)).unwrap();
        c.emu_mut().set_pc(Address::new(RAM, 0x1000));
        c.emu_mut().set_reg("R1", 0x2000).unwrap();
    }
    let _ex_r = m.step_chip(ChipId(0), 1).unwrap();
    assert_eq!(
        m.chip(ChipId(0)).unwrap().emu().get_reg("R0").unwrap() as u32,
        0x1234_5678
    );
    let ex_rmw_fw = m.step_chip(ChipId(0), 1).unwrap();
    assert!(matches!(ex_rmw_fw, SysExit::TrustViolation { .. }));
    assert_eq!(
        read_u32_chip(m.chip(ChipId(0)).unwrap(), 0x2000),
        0x1234_5678
    );

    // RW fabric firewall + guarded_ext RO range: load succeeds, RMW fails without mutating RAM.
    {
        let c = m.chip_mut(ChipId(0)).unwrap();
        c.emu_mut().set_pc(Address::new(RAM, 0x1000));
        c.emu_mut().set_reg("R1", 0x3000).unwrap();
    }
    let _ex_r2 = m.step_chip(ChipId(0), 1).unwrap();
    assert_eq!(
        m.chip(ChipId(0)).unwrap().emu().get_reg("R0").unwrap() as u32,
        0xdead_beef
    );
    let ex_rmw_ext = m.step_chip(ChipId(0), 1).unwrap();
    assert!(matches!(ex_rmw_ext, SysExit::TrustViolation { .. }));
    assert_eq!(
        read_u32_chip(m.chip(ChipId(0)).unwrap(), 0x3000),
        0xdead_beef
    );

    // RW carveout: RMW succeeds and increments value.
    {
        let c = m.chip_mut(ChipId(0)).unwrap();
        c.emu_mut().set_pc(Address::new(RAM, 0x1001));
        c.emu_mut().set_reg("R1", 0x4000).unwrap();
    }
    let _ex_ok = m.step_chip(ChipId(0), 1).unwrap();
    assert_eq!(read_u32_chip(m.chip(ChipId(0)).unwrap(), 0x4000), 42);

    // World shared RAM auto-syncs firewall carveouts in both add_ and attach_ paths.
    let mut world = WorldRuntime::new();
    for (name, base) in [("m0", 0x8_0000u64), ("m1", 0x9_0000u64)] {
        let mut c = Chip::new(
            ChipConfig::new(ChipId(0), "c0"),
            ToyMemDecoder::new(ArchId::Aarch64),
        )
        .unwrap();
        c.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
            .unwrap();
        c.load_phys(0x1000, &[0x01]).unwrap();
        let mfw = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
        mfw.add_rule(FirewallRule {
            name: "deny-wsram".into(),
            start: base,
            size: 0x1000,
            allowed_states: BTreeSet::from([SecurityState::Secure]),
            perms: AccessPerms::RWX,
            action: FirewallAction::Allow,
            rule_id: 9,
            ..Default::default()
        });
        let mut mach = Machine::new();
        mach.add_chip(c).unwrap();
        mach.set_fabric_firewall(Some(mfw));
        world.add_machine(name, mach).unwrap();
    }
    let sram = SharedRamRegion::new(0x2000);
    world
        .add_world_shared_ram(
            WorldSharedRamLink {
                name: "ws0".into(),
                size: 0x2000,
                attachments: vec![WorldSharedRamAttachment {
                    machine: "m0".into(),
                    chip: ChipId(0),
                    base: 0x8_0000,
                }],
            },
            sram,
        )
        .unwrap();
    assert!(
        world
            .machine("m0")
            .unwrap()
            .chip(ChipId(0))
            .unwrap()
            .is_firewall_carveout(0x8_0000)
    );
    world
        .attach_world_shared_ram("ws0", "m1", ChipId(0), 0x9_0000)
        .unwrap();
    assert!(
        world
            .machine("m1")
            .unwrap()
            .chip(ChipId(0))
            .unwrap()
            .is_firewall_carveout(0x9_0000)
    );
}

#[test]
fn item2_armv7_lpae_translator_ctx_and_snapshots() {
    let mut lpae = Armv7LpaeMmu::new();
    lpae.sctlr = ARM_SCTLR_M;
    lpae.ttbcr = ARM_TTBCR_EAE;
    lpae.ttbr0 = 0x1_0000;
    lpae.mair0 = 0x0000_00aa;
    let lpae_arc = Arc::new(Mutex::new(lpae));

    let mut chip = Chip::new(
        ChipConfig::new(ChipId(0), "arm0"),
        ToyMemDecoder::new(ArchId::Arm),
    )
    .unwrap();
    chip.map_ram(0x1_0000, 0x2_0000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    // L1 -> L2 -> L3, VA 0x1000 -> PA 0x2_0000, AF=1, AP[2:1]=00 (priv RW only, no user).
    chip.load_phys(0x1_0000, &(0x1_1000u64 | 0b11).to_le_bytes())
        .unwrap();
    chip.load_phys(0x1_1000, &(0x1_2000u64 | 0b11).to_le_bytes())
        .unwrap();
    chip.load_phys(0x1_2008, &(0x2_0000u64 | (1 << 10) | 0b11).to_le_bytes())
        .unwrap();
    chip.load_phys(0x2_0000, &0x5566_7788u32.to_le_bytes())
        .unwrap();

    chip.set_priv_level(Some(1));
    chip.set_security(SecurityState::Secure);
    chip.set_armv7_lpae_translator(Arc::clone(&lpae_arc))
        .unwrap();
    assert!(matches!(
        chip.translator(),
        Some(ChipTranslator::Armv7Lpae(_))
    ));

    let mut buf = [0u8; 4];
    chip.emu_mut()
        .mmu_mut()
        .read_bytes(Address::new(RAM, 0x1000), &mut buf)
        .unwrap();
    assert_eq!(u32::from_le_bytes(buf), 0x5566_7788);

    // Dropping to PL0 must propagate via sync_mmu_mode() into retained tr.ctx and deny read.
    chip.set_priv_level(Some(0));
    chip.flush_all_tlbs().unwrap();
    assert!(
        chip.emu_mut()
            .mmu_mut()
            .read_bytes(Address::new(RAM, 0x1000), &mut buf)
            .is_err()
    );
    chip.set_priv_level(Some(1));

    // ChipSnapshot, FastCoreSnapshot, and SnapshotV4 all preserve Armv7LpaeMmu state.
    let csnap = chip.snapshot().unwrap();
    let fsnap = chip.capture_fast_core_snapshot(false).unwrap();
    lpae_arc.lock().unwrap().mair0 = 0x1111_2222;
    chip.restore(&csnap).unwrap();
    assert_eq!(lpae_arc.lock().unwrap().mair0, 0x0000_00aa);

    lpae_arc.lock().unwrap().mair0 = 0x3333_4444;
    let _pages = chip.restore_fast_core_snapshot(&fsnap).unwrap();
    assert_eq!(lpae_arc.lock().unwrap().mair0, 0x0000_00aa);

    let mut m = Machine::new();
    m.add_chip(chip).unwrap();
    let v4 = SnapshotV4::capture(&mut m).unwrap().to_bytes().unwrap();
    lpae_arc.lock().unwrap().mair0 = 0x5555_6666;
    SnapshotV4::from_bytes(&v4)
        .unwrap()
        .apply_to(&mut m)
        .unwrap();
    assert_eq!(lpae_arc.lock().unwrap().mair0, 0x0000_00aa);
}

#[test]
fn item3_guarded_ext_no_el_collision_and_ro_watchpoints() {
    let mut g = Aarch64GuardedExt::new();
    assert_eq!(g.active_guarded_level(), GuardedLevel::None);
    g.set_enabled(true).unwrap();
    for lvl in [GuardedLevel::Gl0, GuardedLevel::Gl1, GuardedLevel::Gl2] {
        g.enter_guarded(lvl, 0x1000, 0).unwrap();
        assert_eq!(g.active_guarded_level(), lvl);
        assert_eq!(g.effective_priv_level(0), 0);
        assert_eq!(g.effective_priv_level(1), 1);
    }

    // EL0 + GL1 must never satisfy an EL2-only firewall rule, and BusTxn keeps guarded_level.
    let fw = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    fw.add_rule(FirewallRule {
        name: "el2-only".into(),
        start: 0x2000,
        size: 0x1000,
        perms: AccessPerms::RWX,
        action: FirewallAction::Allow,
        min_priv_level: 2,
        rule_id: 1,
        ..Default::default()
    });
    let mut chip = Chip::new(
        ChipConfig::new(ChipId(0), "a0"),
        ToyMemDecoder::new(ArchId::Aarch64),
    )
    .unwrap();
    chip.map_ram(0x1000, 0x2000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    chip.load_phys(0x1000, &[0x02]).unwrap();
    let mut gl1 = Aarch64GuardedExt::new();
    gl1.set_enabled(true).unwrap();
    gl1.enter_guarded(GuardedLevel::Gl1, 0x1000, 0).unwrap();
    chip.set_guarded_ext(Some(gl1));
    chip.set_priv_level(Some(0));
    chip.emu_mut().set_pc(Address::new(RAM, 0x1000));
    chip.emu_mut().set_reg("R1", 0x2000).unwrap();
    let mut m = Machine::new();
    m.add_chip(chip).unwrap();
    m.set_fabric_firewall(Some(fw.clone()));
    let ex = m.step_chip(ChipId(0), 1).unwrap();
    assert!(matches!(ex, SysExit::TrustViolation { .. }));
    let rec = fw.lock().audit_log().back().cloned().unwrap();
    assert_eq!(rec.txn.priv_level, 0);
    assert_eq!(rec.txn.guarded_level, GuardedLevel::Gl1);

    // Without ANY BusFirewall, set_guarded_ext auto-arms write watchpoints for ro_ranges.
    let mut solo = Chip::new(
        ChipConfig::new(ChipId(1), "solo"),
        ToyMemDecoder::new(ArchId::Aarch64),
    )
    .unwrap();
    solo.map_ram(0x1000, 0x2000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    solo.load_phys(0x1000, &[0x02, 0x01]).unwrap();
    solo.load_phys(0x2000, &0xcafe_babeu32.to_le_bytes())
        .unwrap();
    let mut ro_ext = Aarch64GuardedExt::new();
    ro_ext.add_ro_range(0x2000, 0x1000, true).unwrap();
    solo.set_guarded_ext(Some(ro_ext));
    solo.emu_mut().set_pc(Address::new(RAM, 0x1000));
    solo.emu_mut().set_reg("R1", 0x2000).unwrap();
    solo.emu_mut().set_reg("R0", 0x1111_1111).unwrap();
    let _r = solo.run_instructions(1).unwrap();
    assert_eq!(solo.emu().get_reg("R0").unwrap() as u32, 0xcafe_babe);
    solo.emu_mut().set_reg("R0", 0x2222_2222).unwrap();
    let w_ex = solo.run_instructions(1).unwrap();
    assert!(matches!(w_ex, SysExit::TrustViolation { .. }));
    assert_eq!(read_u32_chip(&solo, 0x2000), 0xcafe_babe);

    // Clearing fabric firewall carveouts preserves guarded_ext ro_range watchpoints.
    let _n = solo.set_firewall_carveouts(&[]).unwrap();
    let w_ex2 = solo.run_instructions(1).unwrap();
    assert!(matches!(w_ex2, SysExit::TrustViolation { .. }));

    // Detaching guarded_ext clears the watchpoint so writes succeed.
    solo.set_guarded_ext(None);
    let _w_ok = solo.run_instructions(1).unwrap();
    assert_eq!(read_u32_chip(&solo, 0x2000), 0x2222_2222);

    // Setting guarded_ext BEFORE map_ram still auto-arms on map_ram, and reset() clears it.
    let mut pre = Chip::new(
        ChipConfig::new(ChipId(2), "pre"),
        ToyMemDecoder::new(ArchId::Aarch64),
    )
    .unwrap();
    let mut pre_ext = Aarch64GuardedExt::new();
    pre_ext.add_ro_range(0x2000, 0x1000, false).unwrap();
    pre.set_guarded_ext(Some(pre_ext));
    pre.map_ram(0x1000, 0x2000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    assert!(pre.is_firewall_carveout(0x2000));
    pre.reset().unwrap();
    assert!(!pre.is_firewall_carveout(0x2000));
}

fn program_deny_slot0(periph: &mut dyn Peripheral, base: u32, size: u32) {
    let sec_w = BusTxn::cpu(ChipId(0), 0, 4, AccessKind::Write, SecurityState::Secure, 3);
    periph.write(0x100, &sec_w, &base.to_le_bytes()).unwrap();
    periph.write(0x108, &sec_w, &size.to_le_bytes()).unwrap();
    // enable | RWX | NS | min_priv=0 | max_priv=3 (u8::MAX) | deny
    let attr: u32 = 1 | (0b111 << 1) | (1 << 4) | (3 << 10) | (1 << 12);
    periph.write(0x110, &sec_w, &attr.to_le_bytes()).unwrap();
}

#[test]
fn item4_firewall_periph_unique_rule_id_bases() {
    let fw = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    let mut r0 = RegionFirewallPeriph::new("r0", 4, fw.clone());
    let mut r1 = RegionFirewallPeriph::new("r1", 4, fw.clone());
    assert_ne!(r0.rule_id_base(), r1.rule_id_base());
    program_deny_slot0(&mut r0, 0x1_0000, 0x1000);
    program_deny_slot0(&mut r1, 0x2_0000, 0x1000);

    let p1 = BusTxn::cpu(
        ChipId(0),
        0x1_0000,
        4,
        AccessKind::Read,
        SecurityState::NonSecure,
        1,
    );
    let p2 = BusTxn::cpu(
        ChipId(0),
        0x2_0000,
        4,
        AccessKind::Read,
        SecurityState::NonSecure,
        1,
    );
    assert!(fw.check(&p1).is_err());
    assert!(fw.check(&p2).is_err());
    r0.reset().unwrap();
    assert!(fw.check(&p1).is_ok());
    assert!(fw.check(&p2).is_err());

    let mut g0 = RegisterFirewallPeriph::new("g0", 4, fw.clone());
    let mut g1 = RegisterFirewallPeriph::new("g1", 4, fw.clone());
    assert_ne!(g0.rule_id_base(), g1.rule_id_base());
    program_deny_slot0(&mut g0, 0x3_0000, 0x1000);
    program_deny_slot0(&mut g1, 0x4_0000, 0x1000);
    let p3 = BusTxn::cpu(
        ChipId(0),
        0x3_0000,
        4,
        AccessKind::Read,
        SecurityState::NonSecure,
        1,
    );
    let p4 = BusTxn::cpu(
        ChipId(0),
        0x4_0000,
        4,
        AccessKind::Read,
        SecurityState::NonSecure,
        1,
    );
    assert!(fw.check(&p3).is_err());
    assert!(fw.check(&p4).is_err());

    // Deterministic constructor & bounds clamping.
    let fw_a = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    let fw_b = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    let mut da = RegionFirewallPeriph::with_rule_id_base("det", 2, fw_a.clone(), 0x1500_0000);
    let mut db = RegionFirewallPeriph::with_rule_id_base("det", 2, fw_b.clone(), 0x1500_0000);
    program_deny_slot0(&mut da, 0x5_0000, 0x1000);
    program_deny_slot0(&mut db, 0x5_0000, 0x1000);
    assert_eq!(
        fw_a.snapshot_bytes().unwrap(),
        fw_b.snapshot_bytes().unwrap()
    );
    let clamped_lo = RegionFirewallPeriph::with_rule_id_base("lo", 2, fw_a.clone(), 0);
    assert_eq!(clamped_lo.rule_id_base(), 1);
    let clamped_hi = RegisterFirewallPeriph::with_rule_id_base("hi", 2, fw_a, u32::MAX);
    assert_eq!(clamped_hi.rule_id_base(), u32::MAX - 120);
}

#[test]
fn item5_smmuv3_nested_security_cmdq_isolation_and_tlbi_nh_all() {
    let af = 1u64 << 10;
    let s2_rw = af | (0b11 << 6) | 0b11;
    let s1_rw = af | 0b11;

    // 5c: TlbiNhAll invalidates Stage-1 only, leaving pure Stage-2 IOTLB entries intact.
    let mut mem = SparsePhysMem::new();
    build_4lvl_table(&mut mem, 0x1000, 0x2000, 0x3000, 0x4000, 0x8000 | s1_rw);
    build_4lvl_table(
        &mut mem,
        0x1_1000,
        0x1_2000,
        0x1_3000,
        0x1_4000,
        0x9000 | s2_rw,
    );
    let mut smmu = SmmuV3::new("smmu0", 16);
    smmu.configure_stream(
        1,
        StreamTableEntry::from_cd(ContextDescriptor {
            asid: 1,
            ttbr0: 0x1000,
            t0sz: 16,
            granule: Granule::Kb4,
            valid: true,
        }),
    )
    .unwrap();
    let mut s2_vmsa = Aarch64Vmsa::new();
    s2_vmsa.configure_stage2(0x1_1000 | (7u64 << 48), 16, Granule::Kb4, 2);
    smmu.configure_stream(
        2,
        StreamTableEntry {
            config: StreamConfig::Stage2(Box::new(s2_vmsa)),
            cd: None,
            vmid: 7,
            valid: true,
        },
    )
    .unwrap();
    assert_eq!(
        smmu.translate(1, 0, false, SecurityState::NonSecure, &mut mem)
            .unwrap()
            .paddr,
        0x8000
    );
    assert_eq!(
        smmu.translate(2, 0, false, SecurityState::NonSecure, &mut mem)
            .unwrap()
            .paddr,
        0x9000
    );
    assert_eq!(smmu.iotlb_len(), 2);
    mem.set_u64_le(0x4000, 0);
    mem.set_u64_le(0x1_4000, 0);
    smmu.submit_command(SmmuCommand::TlbiNhAll);
    assert_eq!(
        smmu.translate(1, 0, false, SecurityState::NonSecure, &mut mem)
            .unwrap_err()
            .kind,
        SmmuEventKind::TranslationFault
    );
    assert_eq!(
        smmu.translate(2, 0, false, SecurityState::NonSecure, &mut mem)
            .unwrap()
            .paddr,
        0x9000
    );
    smmu.submit_command(SmmuCommand::TlbiS12Vmall { vmid: 7 });
    assert!(
        smmu.translate(2, 0, false, SecurityState::NonSecure, &mut mem)
            .is_err()
    );

    // 5a & 5b: Nested STE (0b111) in Secure bank preserves security state; NS CMDQ and S_CMDQ stay isolated.
    let mut mem2 = SparsePhysMem::new();
    // Stage-2 table (at 0x2_0000..0x2_3000) maps IPA 0x0 -> PA 0x3_0000, IPA 0x1000 -> PA 0x3_1000, IPA 0x2000 -> PA 0x3_2000.
    build_4lvl_table(
        &mut mem2,
        0x2_0000,
        0x2_1000,
        0x2_2000,
        0x2_3000,
        0x3_0000 | s2_rw,
    );
    mem2.set_u64_le(0x2_3008, 0x3_1000 | s2_rw);
    mem2.set_u64_le(0x2_3010, 0x3_2000 | s2_rw);
    mem2.set_u64_le(0x2_3018, 0x3_3000 | s2_rw);
    mem2.set_u64_le(0x2_3020, 0x3_4000 | s2_rw);
    mem2.set_u64_le(0x2_3028, 0x3_5000 | s2_rw);
    // CD at IPA 0x0 (PA 0x3_0000): valid (bit 31), T0SZ=16, TG0=00 (4K), ASID=3, TTBR0=IPA 0x1000.
    mem2.set_u64_le(0x3_0000, 16 | (1 << 31) | (3u64 << 48));
    mem2.set_u64_le(0x3_0008, 0x1000);
    // Stage-1 tables at IPAs 0x1000..0x4000 (PAs 0x3_1000..0x3_4000) -> IPA 0x5000 (PA 0x3_5000).
    mem2.set_u64_le(0x3_1000, 0x2000 | 0b11);
    mem2.set_u64_le(0x3_2000, 0x3000 | 0b11);
    mem2.set_u64_le(0x3_3000, 0x4000 | 0b11);
    mem2.set_u64_le(0x3_4000, 0x5000 | s1_rw);
    // Note: CD IPA 0x0 is rejected as zero by decode_cd, so place CD at IPA 0x6000 (PA 0x3_6000).
    mem2.set_u64_le(0x2_3030, 0x3_6000 | s2_rw);
    mem2.set_u64_le(0x3_6000, 16 | (1 << 31) | (3u64 << 48));
    mem2.set_u64_le(0x3_6008, 0x1000);

    // Secure STRTAB at 0x4_0000, stream 0: V=1, Config=0b111 (Nested), CD_ptr=0x6000.
    let ste_dw0 = 1u64 | (0b111 << 1) | 0x6000;
    let ste_dw2 = 5u64 | (16u64 << 32) | (2u64 << 38); // vmid=5, S2T0SZ=16, S2SL0=2, S2TG=00
    let ste_dw3 = 0x2_0000u64;
    mem2.set_u64_le(0x4_0000, ste_dw0);
    mem2.set_u64_le(0x4_0010, ste_dw2);
    mem2.set_u64_le(0x4_0018, ste_dw3);

    // NS STRTAB at 0x5_0000, stream 0: Stage-1 (0b101) -> PA 0x6_0000.
    mem2.set_u64_le(0x5_0000, 1u64 | (0b101 << 1) | 0x5_1000);
    mem2.set_u64_le(0x5_1000, 16 | (1 << 31) | (2u64 << 48));
    mem2.set_u64_le(0x5_1008, 0x5_2000);
    build_4lvl_table(
        &mut mem2,
        0x5_2000,
        0x5_3000,
        0x5_4000,
        0x5_5000,
        0x6_0000 | s1_rw,
    );

    let mut smmu2 = SmmuV3::new("smmu1", 16);
    let sec_w = BusTxn::cpu(ChipId(0), 0, 8, AccessKind::Write, SecurityState::Secure, 1);
    let ns_w = BusTxn::cpu(
        ChipId(0),
        0,
        8,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    );
    smmu2
        .write(0x8080, &sec_w, &0x4_0000u64.to_le_bytes())
        .unwrap();
    smmu2.write(0x8088, &sec_w, &4u32.to_le_bytes()).unwrap();
    smmu2
        .write(0x0080, &ns_w, &0x5_0000u64.to_le_bytes())
        .unwrap();
    smmu2.write(0x0088, &ns_w, &4u32.to_le_bytes()).unwrap();

    let tr_sec = smmu2
        .translate(0, 0, false, SecurityState::Secure, &mut mem2)
        .unwrap();
    assert_eq!(tr_sec.paddr, 0x3_5000);
    assert_eq!(tr_sec.security, SecurityState::Secure);
    let tr_ns = smmu2
        .translate(0, 0, false, SecurityState::NonSecure, &mut mem2)
        .unwrap();
    assert_eq!(tr_ns.paddr, 0x6_0000);

    // Revoke both L3 leaves, then issue CFGI_ALL on NS CMDQ only.
    mem2.set_u64_le(0x3_4000, 0);
    mem2.set_u64_le(0x5_5000, 0);
    // NS CMDQ at 0x7_0000 (log2size=4 -> 16 entries), entry 0 = CMD_CFGI_ALL (0x04).
    mem2.set_u64_le(0x7_0000, 0x04);
    smmu2
        .write(0x0090, &ns_w, &(0x7_0000u64 | 4).to_le_bytes())
        .unwrap();
    smmu2.write(0x0098, &ns_w, &1u32.to_le_bytes()).unwrap();
    assert_eq!(smmu2.process_cmdq(&mut mem2), 1);

    // NS translation invalidated; Secure translation MUST remain cached and unaffected.
    assert!(
        smmu2
            .translate(0, 0, false, SecurityState::NonSecure, &mut mem2)
            .is_err()
    );
    assert_eq!(
        smmu2
            .translate(0, 0, false, SecurityState::Secure, &mut mem2)
            .unwrap()
            .paddr,
        0x3_5000
    );

    // Re-populate NS IOTLB and issue CFGI_ALL on Secure S_CMDQ only.
    mem2.set_u64_le(0x5_5000, 0x6_0000 | s1_rw);
    assert_eq!(
        smmu2
            .translate(0, 0, false, SecurityState::NonSecure, &mut mem2)
            .unwrap()
            .paddr,
        0x6_0000
    );
    mem2.set_u64_le(0x5_5000, 0);
    mem2.set_u64_le(0x7_1000, 0x04);
    smmu2
        .write(0x8090, &sec_w, &(0x7_1000u64 | 4).to_le_bytes())
        .unwrap();
    smmu2.write(0x8098, &sec_w, &1u32.to_le_bytes()).unwrap();
    assert_eq!(smmu2.process_cmdq(&mut mem2), 1);
    assert!(
        smmu2
            .translate(0, 0, false, SecurityState::Secure, &mut mem2)
            .is_err()
    );
    assert_eq!(
        smmu2
            .translate(0, 0, false, SecurityState::NonSecure, &mut mem2)
            .unwrap()
            .paddr,
        0x6_0000
    );
}

#[cfg(not(target_arch = "wasm32"))]
fn recv_frames(br: &mut WorldPeerBridge, want: usize) -> Vec<PeerFrame> {
    let mut out = Vec::new();
    for _ in 0..100 {
        out.extend(br.try_recv().unwrap());
        if out.len() >= want {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn item6_world_peer_bridge_step_snapshot_and_bad_serial() {
    let mut world = WorldRuntime::new();
    let mut m0 = Machine::new();
    m0.add_chip(
        Chip::new(
            ChipConfig::new(ChipId(0), "c0"),
            ToyMemDecoder::new(ArchId::Aarch64),
        )
        .unwrap(),
    )
    .unwrap();
    m0.pause_chip(ChipId(0)).unwrap();
    world.add_machine("m0", m0).unwrap();
    world.add_ipc_channel("ipc0", "", "").unwrap();

    let listener = WorldPeerBridge::bind_tcp_loopback(0).unwrap();
    let addr = listener.local_addr().unwrap();
    let mut cli = WorldPeerBridge::connect_tcp(addr, false).unwrap();
    let (srv_stream, _peer) = listener.accept().unwrap();
    let srv = WorldPeerBridge::from_tcp(srv_stream).unwrap();
    world.add_peer_bridge(srv);

    // Step(5) while stopped advances 5 quanta and keeps stopped=true.
    world.stop_world();
    let q_ps = world.time().quantum_ps();
    let t0 = world.time().now().as_ps();
    cli.send(&PeerFrame::Step(5)).unwrap();
    for _ in 0..50 {
        if world.poll_peer_bridges().unwrap() > 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(recv_frames(&mut cli, 1), vec![PeerFrame::Ack]);
    assert_eq!(world.time().now().as_ps(), t0 + 5 * q_ps);
    assert!(world.is_world_stopped());

    // SnapshotReq emits SnapshotData (with valid bytes + digest) followed by SnapshotDone.
    cli.send(&PeerFrame::SnapshotReq { id: 99 }).unwrap();
    for _ in 0..50 {
        if world.poll_peer_bridges().unwrap() > 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let frames = recv_frames(&mut cli, 2);
    assert_eq!(frames.len(), 2);
    match &frames[0] {
        PeerFrame::SnapshotData {
            id,
            digest,
            bytes: Some(raw),
            detail: None,
        } => {
            assert_eq!(*id, 99);
            assert_eq!(blake3::hash(raw).as_bytes(), digest);
            let _decoded = WorldSnapshot::from_bytes(raw).unwrap();
        }
        other => panic!("unexpected snapshot payload frame: {other:?}"),
    }
    assert_eq!(frames[1], PeerFrame::SnapshotDone { id: 99, ok: true });

    // Invalid SerialBytes emits ErrorAck and does NOT drop remaining frames or abort run_quanta.
    world.start_world();
    cli.send(&PeerFrame::SerialBytes {
        machine: "m0".into(),
        chip: ChipId(99),
        data: b"x".to_vec(),
    })
    .unwrap();
    cli.send(&PeerFrame::SerialBytes {
        machine: "missing".into(),
        chip: ChipId(0),
        data: b"y".to_vec(),
    })
    .unwrap();
    cli.send(&PeerFrame::IpcMsg {
        channel: "ipc0".into(),
        data: b"SURVIVED".to_vec(),
    })
    .unwrap();
    for _ in 0..50 {
        let _rep = world.run_quanta(1).unwrap();
        if !world.ipc_channel("ipc0").unwrap().queue.is_empty() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        world.ipc_channel("ipc0").unwrap().queue.front().unwrap(),
        b"SURVIVED"
    );
    let errs = recv_frames(&mut cli, 2);
    assert_eq!(errs.len(), 2);
    assert!(errs.iter().all(|f| matches!(f, PeerFrame::ErrorAck { .. })));
}

fn queue_virtio_tx(world: &mut WorldRuntime, machine: &str, frame: &[u8]) {
    let mut mem = SparsePhysMem::new();
    let mut buf = vec![0u8; VIRTIO_NET_HDR_LEN + frame.len()];
    buf[VIRTIO_NET_HDR_LEN..].copy_from_slice(frame);
    mem.write_phys(0x1000, &buf).unwrap();
    let chain = VirtqChain {
        head: 0,
        readable: vec![(0x1000, buf.len() as u32)],
        writable: Vec::new(),
    };
    let net = world
        .machine_mut(machine)
        .unwrap()
        .chip_mut(ChipId(0))
        .unwrap()
        .bus_mut()
        .device_as_mut::<VirtioMmio>(NET_BASE)
        .unwrap()
        .device_as_mut::<VirtioNet>()
        .unwrap();
    let _used = net.process_chain(1, &chain, &mut mem).unwrap();
}

#[test]
fn item7_snapshot_v4_clear_absent_rx_taint_src_and_user_node_perms() {
    // 7a: SnapshotV4::apply_to resets/clears absent iommus, fabric_firewall, and shared_rams.
    let mut m = Machine::new();
    m.add_chip(
        Chip::new(
            ChipConfig::new(ChipId(0), "c0"),
            ToyMemDecoder::new(ArchId::Aarch64),
        )
        .unwrap(),
    )
    .unwrap();
    let base_snap = SnapshotV4::capture(&mut m).unwrap();

    let mut smmu = SmmuV3::new("io0", 8);
    smmu.configure_stream(1, StreamTableEntry::bypass())
        .unwrap();
    let sio = SharedIommu::from_smmu(gndli_system::SharedSmmu::from_smmu(smmu));
    m.add_iommu("io0", sio.clone());
    let fw = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    fw.add_rule(FirewallRule {
        name: "stale-locked".into(),
        start: 0x1000,
        size: 0x1000,
        perms: AccessPerms::RWX,
        action: FirewallAction::Deny,
        rule_id: 42,
        locked: true,
        ..Default::default()
    });
    m.set_fabric_firewall(Some(fw.clone()));
    let sram = SharedRamRegion::new(0x1000);
    sram.write_bytes_raw(0, b"SECRET").unwrap();
    m.add_shared_ram("sh0", sram.clone()).unwrap();

    base_snap.apply_to(&mut m).unwrap();
    let mut pmem = SparsePhysMem::new();
    assert!(
        sio.dma_read(1, 0, SecurityState::NonSecure, &mut pmem, &mut [0; 4])
            .is_err()
    );
    assert!(fw.lock().rules().is_empty());
    let mut raw = [0u8; 6];
    sram.read_bytes_raw(0, &mut raw).unwrap();
    assert_eq!(&raw, &[0u8; 6]);

    // 7b: allow_rx_taint uses actual source security state (Secure -> Secure allowed, NS -> Secure denied).
    let mut world = WorldRuntime::new();
    let tracker = Arc::new(Mutex::new(WorldTaintTracker::new(
        WorldGateTaintPolicy::strict_world_gate(),
    )));
    world.attach_taint_tracker(Some(Arc::clone(&tracker)));
    world.add_switch(VirtualNetSwitch::new("sw0")).unwrap();
    for (name, port, sec, mac) in [
        ("sec_tx", 0u32, SecurityState::Secure, [0x02, 0, 0, 0, 0, 1]),
        (
            "ns_tx",
            1u32,
            SecurityState::NonSecure,
            [0x02, 0, 0, 0, 0, 2],
        ),
        ("sec_rx", 2u32, SecurityState::Secure, [0x02, 0, 0, 0, 0, 3]),
    ] {
        let mut cfg = ChipConfig::new(ChipId(0), name);
        cfg.initial_security = sec;
        let mut c = Chip::new(cfg, ToyMemDecoder::new(ArchId::Aarch64)).unwrap();
        let dev = VirtioMmio::new(format!("net-{name}"), None, Box::new(VirtioNet::new(mac)));
        assert_eq!(dev.size(), VIRTIO_MMIO_SIZE);
        c.map_peripheral(NET_BASE, Box::new(dev)).unwrap();
        let mut mach = Machine::new();
        mach.add_chip(c).unwrap();
        world.add_machine(name, mach).unwrap();
        world
            .connect_virtio_net("sw0", NetPortId(port), name, ChipId(0), NET_BASE, false)
            .unwrap();
    }
    // Unicast frame from sec_tx -> sec_rx (broadcast so no MAC pre-learning needed).
    let mut frame_sec = vec![0xff; 6];
    frame_sec.extend_from_slice(&[0x02, 0, 0, 0, 0, 1, 0x08, 0x00, 0xaa, 0xbb]);
    queue_virtio_tx(&mut world, "sec_tx", &frame_sec);
    let now = world.time().now();
    world.collect_tx_frames(now);
    world.deliver_rx_frames(now).unwrap();
    let rx_pending_after_sec = world
        .machine_mut("sec_rx")
        .unwrap()
        .chip_mut(ChipId(0))
        .unwrap()
        .bus_mut()
        .device_as_mut::<VirtioMmio>(NET_BASE)
        .unwrap()
        .device_as_mut::<VirtioNet>()
        .unwrap()
        .rx_pending();
    assert_eq!(rx_pending_after_sec, 1);

    let mut frame_ns = vec![0xff; 6];
    frame_ns.extend_from_slice(&[0x02, 0, 0, 0, 0, 2, 0x08, 0x00, 0xcc, 0xdd]);
    queue_virtio_tx(&mut world, "ns_tx", &frame_ns);
    world.collect_tx_frames(now);
    world.deliver_rx_frames(now).unwrap();
    let rx_pending_after_ns = world
        .machine_mut("sec_rx")
        .unwrap()
        .chip_mut(ChipId(0))
        .unwrap()
        .bus_mut()
        .device_as_mut::<VirtioMmio>(NET_BASE)
        .unwrap()
        .device_as_mut::<VirtioNet>()
        .unwrap()
        .rx_pending();
    assert_eq!(rx_pending_after_ns, 1);
    let events = tracker.lock().unwrap().events().to_vec();
    assert!(
        events
            .iter()
            .any(|e| e.from_security == SecurityState::Secure
                && e.to_security == SecurityState::Secure
                && !e.denied)
    );
    assert!(
        events
            .iter()
            .any(|e| e.from_security == SecurityState::NonSecure
                && e.to_security == SecurityState::Secure
                && e.denied)
    );

    // 7c: UserProcessChipNode wire restore preserves exact per-page perms and unmaps new pages.
    let mut uworld = WorldRuntime::new();
    let mut emu = Emulator::new(
        ToyMemDecoder::new(ArchId::Aarch64),
        EmulatorConfig::default(),
    );
    let ro = PagePerm::MAP | PagePerm::READ | PagePerm::INIT;
    let rx = PagePerm::MAP | PagePerm::READ | PagePerm::EXEC | PagePerm::INIT;
    let rw_uninit = PagePerm::MAP | PagePerm::READ | PagePerm::WRITE;
    emu.mmu_mut()
        .map_range(Address::new(RAM, 0x1000), 0x1000, ro)
        .unwrap();
    emu.mmu_mut()
        .write_phys_raw(Address::new(RAM, 0x1000), b"RODATA")
        .unwrap();
    emu.mmu_mut()
        .map_range(Address::new(RAM, 0x2000), 0x1000, rx)
        .unwrap();
    emu.mmu_mut()
        .write_phys_raw(Address::new(RAM, 0x2000), &[0x90; 4])
        .unwrap();
    emu.mmu_mut()
        .map_range(Address::new(RAM, 0x3000), 0x1000, rw_uninit)
        .unwrap();
    uworld
        .add_user_node("u0", UserProcessChipNode::new(ChipId(0), "u0", emu))
        .unwrap();
    let digest_before = uworld.state_digest();
    let wire = uworld.snapshot().unwrap().to_bytes().unwrap();

    // Mutate after snapshot: unmap 0x1000, widen 0x2000, dirty 0x3000, map 0x4000.
    {
        let mmu = uworld.user_node_mut("u0").unwrap().emu_mut().mmu_mut();
        mmu.unmap_range(Address::new(RAM, 0x1000), 0x1000).unwrap();
        mmu.protect_range(Address::new(RAM, 0x2000), 0x1000, PagePerm::RW)
            .unwrap();
        mmu.write_phys_raw(Address::new(RAM, 0x3000), b"DIRTY")
            .unwrap();
        mmu.map_range(
            Address::new(RAM, 0x4000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .unwrap();
        mmu.write_phys_raw(Address::new(RAM, 0x4000), b"POST")
            .unwrap();
    }

    let decoded = WorldSnapshot::from_bytes(&wire).unwrap();
    uworld.restore(&decoded).unwrap();
    let mmu = uworld.user_node_mut("u0").unwrap().emu_mut().mmu_mut();
    assert_eq!(mmu.page_perm_slice(RAM, 4), None);
    assert!(
        mmu.read_bytes(Address::new(RAM, 0x4000), &mut [0; 4])
            .is_err()
    );
    assert_eq!(mmu.page_perm_slice(RAM, 1).unwrap()[0], ro.bits());
    assert_eq!(mmu.page_perm_slice(RAM, 2).unwrap()[0], rx.bits());
    assert_eq!(mmu.page_perm_slice(RAM, 3).unwrap()[0], rw_uninit.bits());
    let mut chk = [0u8; 6];
    mmu.read_bytes(Address::new(RAM, 0x1000), &mut chk).unwrap();
    assert_eq!(&chk, b"RODATA");
    assert!(mmu.write_bytes(Address::new(RAM, 0x1000), b"X").is_err());
    assert!(mmu.write_bytes(Address::new(RAM, 0x2000), b"X").is_err());
    assert_eq!(uworld.state_digest(), digest_before);
}

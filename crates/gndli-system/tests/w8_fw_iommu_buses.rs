// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-8 integration tests covering privilege-aware `BusFirewall`, `SharedFabricFirewall`,
//! unified `SharedIommu` (`SmmuV3`, `DartIommu`, `RiscvIommu`, `VtdIommu`, `SartFilter`,
//! `UatIommu`, `S2Mpu`), `RegionFirewallPeriph`, `RegisterFirewallPeriph`, `RmeGpt`,
//! `VirtioMmio` DMA gating, `PeerBusBridge`, `Machine::sync_firewall_ram_carveouts`,
//! `Machine::reset` IOMMU resets, `PciBus`, `I2cBus`, `SpiBus`, `SpmiBus`, `GpioController`,
//! `Armv7LpaeMmu`, and `Aarch64GuardedExt`.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{PagePerm, SharedRamRegion};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef,
};
use gndli_system::periph::virtio::{
    VIRTIO_MMIO_REG_QUEUE_DESC_LOW, VIRTIO_MMIO_REG_QUEUE_DEVICE_LOW,
    VIRTIO_MMIO_REG_QUEUE_DRIVER_LOW, VIRTIO_MMIO_REG_QUEUE_NOTIFY, VIRTIO_MMIO_REG_QUEUE_NUM,
    VIRTIO_MMIO_REG_QUEUE_READY, VIRTIO_MMIO_REG_QUEUE_SEL,
};
use gndli_system::{
    ARM_SCTLR_M, ARM_TTBCR_EAE, Aarch64El3, Aarch64GuardedExt, AccessKind, AccessPerms,
    AddressTranslator, Armv7LpaeMmu, BusError, BusFirewall, BusTxn, Chip, ChipConfig, ChipId,
    DartIommu, ExceptionLevel, FirewallAction, FirewallPolicy, FirewallRule, FirewalledPhysMem,
    GpioController, GpioPinDir, GpioTrigger, GptGpi, GuardedLevel, I2cBus, I2cRegDevice,
    InitiatorId, IommuMmioGate, Machine, PCI_ECAM_DEFAULT_SIZE, PciBar, PciBarKind, PciBdf, PciBus,
    PciDevice, PciDmaConfig, PeerBusBridge, Peripheral, PhysMem, RegionFirewallPeriph,
    RegisterFirewallPeriph, RiscvIommu, RmeGpt, S2Mpu, S2MpuRegion, SartFilter, SartRegion, ScrEl3,
    SecurityState, SharedFabricFirewall, SharedIommu, SharedSmmu, SmmuV3, SparsePhysMem, SpiBus,
    SpiMemDevice, SpmiBus, SpmiRegDevice, StreamTableEntry, SysExit, TranslateRequest,
    TranslationFaultKind, UatIommu, VirtioDmaConfig, VirtioMmio, VirtioRng, VtdIommu,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);

struct StoreDecoder {
    info: IsaInfo,
}

impl StoreDecoder {
    fn new() -> Arc<Self> {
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
            language_id: "toy:store".into(),
            arch: ArchId::Aarch64,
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

impl Decoder for StoreDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x88; 32]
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
        let ops = match op {
            0x01 => vec![PcodeInst {
                op: PcodeOp::Store,
                output: None,
                inputs: vec![
                    Varnode {
                        space: CONST,
                        offset: 0,
                        size: 4,
                    },
                    Varnode {
                        space: REG,
                        offset: 8,
                        size: 8,
                    },
                    Varnode {
                        space: REG,
                        offset: 0,
                        size: 4,
                    },
                ],
                target_space: Some(RAM),
                user_op: None,
            }],
            _ => Vec::new(),
        };
        Ok(DecodedInst {
            addr,
            len: 1,
            mnemonic: if op == 0x01 { "str" } else { "nop" }.into(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

#[test]
fn firewall_privilege_vmid_stream_lock_and_audit() {
    let mut fw = BusFirewall::new(FirewallPolicy::DefaultAllow);
    fw.set_max_audit_entries(2);
    let mut vmids = BTreeSet::new();
    let _ins1 = vmids.insert(7);
    let mut sids = BTreeSet::new();
    let _ins2 = sids.insert(3);
    let rule = FirewallRule {
        name: "el2-region".into(),
        start: 0x4000,
        size: 0x1000,
        allowed_states: BTreeSet::from([SecurityState::NonSecure]),
        allowed_initiators: BTreeSet::new(),
        perms: AccessPerms::RW,
        action: FirewallAction::Allow,
        min_priv_level: 2,
        max_priv_level: 3,
        allowed_vmids: Some(vmids),
        allowed_stream_ids: Some(sids),
        rule_id: 42,
        locked: false,
        dma_only: false,
        ..Default::default()
    };
    fw.upsert_rule(rule.clone()).unwrap();

    let el1 = BusTxn::cpu(
        ChipId(0),
        0x4000,
        4,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    )
    .with_vmid(7)
    .with_stream_id(3);
    assert!(fw.check(&el1).is_err());

    let wrong_vmid = BusTxn::cpu(
        ChipId(0),
        0x4000,
        4,
        AccessKind::Write,
        SecurityState::NonSecure,
        2,
    )
    .with_vmid(9)
    .with_stream_id(3);
    assert!(fw.check(&wrong_vmid).is_err());

    let straddle = BusTxn::cpu(
        ChipId(0),
        0x3ffe,
        4,
        AccessKind::Write,
        SecurityState::NonSecure,
        2,
    )
    .with_vmid(7)
    .with_stream_id(3);
    assert!(fw.check(&straddle).is_err());
    // Bounded VecDeque evicted oldest (cap = 2).
    assert_eq!(fw.audit_log().len(), 2);
    assert_eq!(fw.audit_log().front().unwrap().seq, 1);

    let ok_txn = BusTxn::cpu(
        ChipId(0),
        0x4010,
        4,
        AccessKind::Write,
        SecurityState::NonSecure,
        2,
    )
    .with_vmid(7)
    .with_stream_id(3);
    assert_eq!(fw.check_ro(&ok_txn).unwrap(), Some(0));

    // Upsert update before lock, then lock and reject further upsert/remove.
    let mut updated = rule;
    updated.locked = true;
    fw.upsert_rule(updated.clone()).unwrap();
    assert!(fw.upsert_rule(updated).is_err());
    assert!(fw.remove_rule(42).is_err());

    let shared = SharedFabricFirewall::from_firewall(fw);
    let snap = shared.snapshot_bytes().unwrap();
    let shared2 = SharedFabricFirewall::new(FirewallPolicy::DefaultDeny);
    shared2.restore_bytes(&snap).unwrap();
    assert_eq!(shared2.check_ro(&ok_txn).unwrap(), Some(0));
}

#[test]
fn iommu_mmio_gates_and_smmu_dart_walks() {
    let el1_w = BusTxn::cpu(
        ChipId(0),
        0,
        4,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    );
    let el2_w = BusTxn::cpu(
        ChipId(0),
        0,
        4,
        AccessKind::Write,
        SecurityState::NonSecure,
        2,
    );
    let sec_w = BusTxn::cpu(ChipId(0), 0, 4, AccessKind::Write, SecurityState::Secure, 1);

    // SMMUv3 EL2-locked control + Secure bank + CMDQ/EVENTQ rings + linear STRTAB bypass STE.
    let mut smmu = SmmuV3::new("smmu0", 16);
    smmu.set_mmio_gate(IommuMmioGate::locked_el2());
    assert!(matches!(
        smmu.write(0x0020, &el1_w, &0u32.to_le_bytes()),
        Err(BusError::TrustViolation { .. })
    ));
    assert!(smmu.write(0x0020, &el2_w, &0x0du32.to_le_bytes()).is_ok());
    // Maint write (CMDQ_PROD 0x0098) remains allowed at EL1.
    assert!(smmu.write(0x0098, &el1_w, &0u32.to_le_bytes()).is_ok());
    // Secure bank rejects NonSecure, accepts Secure.
    assert!(matches!(
        smmu.write(0x8020, &el2_w, &1u32.to_le_bytes()),
        Err(BusError::TrustViolation { .. })
    ));
    assert!(smmu.write(0x8020, &sec_w, &1u32.to_le_bytes()).is_ok());
    assert_eq!(smmu.secure_cr0(), 1);

    let mut mem = SparsePhysMem::new();
    mem.write_slice(0x2_0000, b"HELLO");
    // Linear STRTAB at 0x1_0000, log2size = 4 (16 entries).
    let ste0_w0: u64 = 1 | (0b100 << 1); // Valid=1, Config=Bypass (0b100)
    mem.set_u64_le(0x1_0000, ste0_w0);
    smmu.write(0x0080, &el2_w, &0x1_0000u64.to_le_bytes())
        .unwrap();
    smmu.write(0x0088, &el2_w, &4u32.to_le_bytes()).unwrap();
    let tr = smmu
        .translate(0, 0x2_0000, false, SecurityState::NonSecure, &mut mem)
        .unwrap();
    assert_eq!(tr.paddr, 0x2_0000);

    // DART EL2-locked control, EL1 TLB-inval maint, guest-RAM 2-level 4 KiB walk.
    let mut dart = DartIommu::new("dart0", 12);
    dart.set_mmio_gate(IommuMmioGate::locked_el2());
    assert!(matches!(
        dart.write(0x0100, &el1_w, &(1u32 << 8).to_le_bytes()),
        Err(BusError::TrustViolation { .. })
    ));
    assert!(dart.write(0x0020, &el1_w, &1u32.to_le_bytes()).is_ok());
    assert_eq!(dart.tlb_invalidations(), 1);
    // Program SID 0 TCR = translate (bit 7), TTBR0 = 0x3_0000 | valid(bit 31, shifted << 12).
    dart.write(0x0100, &el2_w, &(1u32 << 7).to_le_bytes())
        .unwrap();
    let ttbr_reg = (1u32 << 31) | (0x3_0000u32 >> 12);
    dart.write(0x0200, &el2_w, &ttbr_reg.to_le_bytes()).unwrap();
    // L0[0] -> L1 at 0x3_1000, L1[2] -> 0x4_2000 (RW).
    mem.set_u64_le(0x3_0000, 0x3_1000 | 0b11);
    mem.set_u64_le(0x3_1000 + 2 * 8, 0x4_2000 | 0b11);
    let pa = dart.translate_with_mem(0, 0x2123, true, &mut mem).unwrap();
    assert_eq!(pa, 0x4_2123);

    // VtdIommu and RiscvIommu enforce EL2 gate.
    let mut vtd = VtdIommu::new("vtd0");
    vtd.set_mmio_gate(IommuMmioGate::locked_el2());
    assert!(vtd.write(0x0018, &el1_w, &0u32.to_le_bytes()).is_err());
    let mut rvi_full = RiscvIommu::new("rv_full");
    rvi_full.set_mmio_gate(IommuMmioGate::locked_el2());
    assert!(rvi_full.write(0x0010, &el1_w, &1u64.to_le_bytes()).is_err());
    assert!(rvi_full.write(0x0040, &el1_w, &1u32.to_le_bytes()).is_ok());
}

#[test]
fn extra_iommus_shared_enum_firewall_periphs_and_gpt() {
    let mut mem = SparsePhysMem::new();
    mem.write_slice(0x8000, b"ABCD");

    let mut sart = SartFilter::new("sart0", 4);
    sart.set_region(
        0,
        SartRegion {
            paddr: 0x8000,
            size: 0x1000,
            flags: 0x03, // valid | read
        },
    )
    .unwrap();
    let shared_sart = SharedIommu::from_sart(sart);
    let mut buf = [0u8; 4];
    shared_sart
        .dma_read(0, 0x8000, SecurityState::NonSecure, &mut mem, &mut buf)
        .unwrap();
    assert_eq!(&buf, b"ABCD");
    assert!(
        shared_sart
            .dma_write(0, 0x8000, SecurityState::NonSecure, &mut mem, b"WXYZ")
            .is_err()
    );

    // UatIommu 3-level 16 KiB walk.
    let mut uat = UatIommu::new("uat0");
    uat.set_context_ttbr(1, 0x10_0000);
    mem.set_u64_le(0x10_0000, 0x11_0000 | 0b11);
    mem.set_u64_le(0x11_0000, 0x12_0000 | 0b11);
    mem.set_u64_le(0x12_0000 + 8, 0x13_0000 | 0b11);
    assert_eq!(
        uat.translate(1, 0x4000 + 0x55, true, &mut mem).unwrap(),
        0x13_0055
    );
    let shared_uat = SharedIommu::from_uat(uat);
    let snap = shared_uat.snapshot_bytes().unwrap();
    shared_uat.restore_bytes(&snap).unwrap();

    // S2Mpu permission-only walker.
    let mut s2mpu = S2Mpu::new("s2mpu0");
    s2mpu
        .set_region(
            5,
            S2MpuRegion {
                start: 0x8000,
                size: 0x1000,
                perms: AccessPerms::READ,
                locked: true,
            },
        )
        .unwrap();
    let shared_s2 = SharedIommu::from_s2mpu(s2mpu);
    assert!(
        shared_s2
            .dma_read(5, 0x8000, SecurityState::NonSecure, &mut mem, &mut buf)
            .is_ok()
    );
    assert!(
        shared_s2
            .dma_write(5, 0x8000, SecurityState::NonSecure, &mut mem, b"NOPE")
            .is_err()
    );

    // RegionFirewallPeriph & RegisterFirewallPeriph sticky lock bits.
    let fw = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    let mut rfp = RegionFirewallPeriph::new("rfp0", 4, fw.clone());
    let mut regfp = RegisterFirewallPeriph::new("regfp0", 4, fw.clone());
    let txn = BusTxn::cpu(ChipId(0), 0, 4, AccessKind::Write, SecurityState::Secure, 3);
    rfp.write(0x100, &txn, &0x20_0000u32.to_le_bytes()).unwrap();
    rfp.write(0x108, &txn, &0x1000u32.to_le_bytes()).unwrap();
    // enable | RW | Secure-only (bit 5) | lock (bit 31)
    let attr: u32 = 1 | (0b011 << 1) | (1 << 5) | (3 << 10) | (1 << 31);
    rfp.write(0x110, &txn, &attr.to_le_bytes()).unwrap();
    assert!(matches!(
        rfp.write(0x110, &txn, &0u32.to_le_bytes()),
        Err(BusError::TrustViolation { .. })
    ));
    let ns_txn = BusTxn::cpu(
        ChipId(0),
        0x20_0000,
        4,
        AccessKind::Read,
        SecurityState::NonSecure,
        1,
    );
    assert!(fw.check(&ns_txn).is_err());

    regfp
        .write(0x100, &txn, &0x30_0000u32.to_le_bytes())
        .unwrap();
    regfp.write(0x108, &txn, &0x100u32.to_le_bytes()).unwrap();
    regfp.write(0x110, &txn, &attr.to_le_bytes()).unwrap();
    assert!(regfp.write(0x100, &txn, &0u32.to_le_bytes()).is_err());

    // RmeGpt tied to Aarch64El3 + FirewalledPhysMem.
    let mut gpt = RmeGpt::new(12);
    gpt.set_enabled(true);
    gpt.set_granule(0x8000, GptGpi::Secure);
    let el3_ns = Aarch64El3::new(ExceptionLevel::El1, SecurityState::NonSecure);
    assert!(gpt.check_with_el3(0x8000, false, &el3_ns, None).is_err());
    let el3_s = Aarch64El3::new(ExceptionLevel::El1, SecurityState::Secure);
    assert!(gpt.check_with_el3(0x8000, false, &el3_s, None).is_ok());
    let mut el3_sif = Aarch64El3::new(ExceptionLevel::El1, SecurityState::Secure);
    el3_sif.scr_el3 |= ScrEl3::SIF;
    gpt.set_granule(0x9000, GptGpi::NonSecure);
    assert!(gpt.check_with_el3(0x9000, true, &el3_sif, None).is_err());

    let mut wrapped = FirewalledPhysMem::new(
        &mut mem,
        InitiatorId::Dma {
            chip: ChipId(1),
            stream_id: 2,
        },
        SecurityState::NonSecure,
        0,
    )
    .with_gpt(&gpt);
    assert!(wrapped.read_phys(0x8000, &mut buf).is_err());
}

#[test]
fn virtio_dma_carveouts_peer_bridge_and_machine_reset() {
    let dec = StoreDecoder::new();
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "ap0"), dec).unwrap();
    chip.map_ram(0x1000, 0x4000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    // Program instruction at 0x1000: store R0 -> [R1]
    chip.load_phys(0x1000, &[0x01]).unwrap();
    chip.emu_mut().set_pc(Address::new(RAM, 0x1000));
    chip.emu_mut().set_reg("R0", 0xdead_beef).unwrap();
    chip.emu_mut().set_reg("R1", 0x3000).unwrap();

    // Map VirtioRng with firewall blocking writes to 0x3000..0x4000 from NonSecure.
    let fw = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    fw.add_rule(FirewallRule {
        name: "secure-ram".into(),
        start: 0x3000,
        size: 0x1000,
        allowed_states: BTreeSet::from([SecurityState::Secure]),
        perms: AccessPerms::RWX,
        action: FirewallAction::Allow,
        rule_id: 1,
        ..Default::default()
    });
    let mut vmio = VirtioMmio::new("rng0", None, Box::new(VirtioRng::new(7)));
    vmio.set_dma_config(Some(VirtioDmaConfig {
        iommu: None,
        firewall: Some(fw.clone()),
        stream_id: 1,
        security: SecurityState::NonSecure,
        iommu_required: false,
    }));
    chip.map_peripheral(0x1_0000, Box::new(vmio)).unwrap();

    let mut machine = Machine::new();
    machine.set_fabric_firewall(Some(fw.clone()));
    machine.add_chip(chip).unwrap();
    assert!(machine.sync_firewall_ram_carveouts().unwrap() >= 1);

    // CPU NS store to carveout 0x3000 traps with TrustViolation.
    let ex = machine.step_chip(ChipId(0), 1).unwrap();
    assert!(matches!(ex, SysExit::TrustViolation { addr: 0x3000, .. }));

    // VirtioRng DMA to 0x3000 fails closed via firewall.
    let c = machine.chip_mut(ChipId(0)).unwrap();
    let desc_base = 0x2000u64;
    let avail_base = 0x2400u64;
    let used_base = 0x2800u64;
    let mut desc = [0u8; 16];
    desc[0..8].copy_from_slice(&0x3000u64.to_le_bytes());
    desc[8..12].copy_from_slice(&4u32.to_le_bytes());
    desc[12..14].copy_from_slice(&2u16.to_le_bytes()); // VRING_DESC_F_WRITE
    c.load_phys(desc_base, &desc).unwrap();
    let mut avail = [0u8; 6];
    avail[2..4].copy_from_slice(&1u16.to_le_bytes()); // idx = 1
    c.load_phys(avail_base, &avail).unwrap();
    let wt = BusTxn::cpu(
        ChipId(0),
        0,
        4,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    );
    {
        let dev = c.bus_mut().device_as_mut::<VirtioMmio>(0x1_0000).unwrap();
        for (reg, val) in [
            (VIRTIO_MMIO_REG_QUEUE_SEL, 0u32),
            (VIRTIO_MMIO_REG_QUEUE_NUM, 4),
            (VIRTIO_MMIO_REG_QUEUE_DESC_LOW, desc_base as u32),
            (VIRTIO_MMIO_REG_QUEUE_DRIVER_LOW, avail_base as u32),
            (VIRTIO_MMIO_REG_QUEUE_DEVICE_LOW, used_base as u32),
            (VIRTIO_MMIO_REG_QUEUE_READY, 1),
            (VIRTIO_MMIO_REG_QUEUE_NOTIFY, 0),
        ] {
            dev.write(reg, &wt, &val.to_le_bytes()).unwrap();
        }
    }
    let _res = c.service_all_virtio();
    let mut check = [0u8; 4];
    c.read_phys(0x3000, &mut check).unwrap();
    assert_eq!(check, [0, 0, 0, 0]);

    // PeerBusBridge + Machine::send_dma_write_from + Machine::reset resets all IOMMUs.
    let smmu = SharedSmmu::new("smmu0", 8);
    smmu.configure_stream(1, StreamTableEntry::bypass())
        .unwrap();
    machine.add_iommu("smmu0", SharedIommu::from_smmu(smmu.clone()));
    assert!(
        machine
            .send_dma_write_from(
                ChipId(2),
                "smmu0",
                ChipId(0),
                1,
                0x3000,
                SecurityState::NonSecure,
                b"EVIL",
            )
            .is_err()
    );
    // Multi-page straddling DMA write [0x2ff0..0x3010) fails on page 2 without mutating page 1.
    assert!(
        machine
            .send_dma_write_from(
                ChipId(2),
                "smmu0",
                ChipId(0),
                1,
                0x2ff0,
                SecurityState::NonSecure,
                &[0xaa; 32],
            )
            .is_err()
    );
    let mut page1_tail = [0u8; 16];
    machine
        .chip(ChipId(0))
        .unwrap()
        .read_phys(0x2ff0, &mut page1_tail)
        .unwrap();
    assert_eq!(page1_tail, [0u8; 16]);

    machine
        .send_dma_write_from(
            ChipId(2),
            "smmu0",
            ChipId(0),
            1,
            0x2900,
            SecurityState::NonSecure,
            b"GOOD",
        )
        .unwrap();

    let sram = SharedRamRegion::new(0x1000);
    let mut bridge = PeerBusBridge::new("peer-dma", ChipId(1), 1, 0, sram.clone())
        .with_size(0x1000)
        .with_iommu(Some(SharedIommu::from_smmu(smmu.clone())))
        .with_iommu_required(true);
    bridge.write(0x10, &wt, b"PEER").unwrap();
    let mut out = [0u8; 4];
    sram.read_bytes_raw(0x10, &mut out).unwrap();
    assert_eq!(&out, b"PEER");

    machine.reset().unwrap();
    assert!(
        smmu.translate(
            1,
            0x2900,
            false,
            SecurityState::NonSecure,
            &mut SparsePhysMem::new()
        )
        .is_err()
    );
}

#[test]
fn pci_serial_gpio_lpae_and_guarded_ext() {
    // PCI ECAM + BAR sizing + BME/DMA + INTx/MSI + snapshot.
    let mut pci = PciBus::new("pci0", 2);
    assert_eq!(PCI_ECAM_DEFAULT_SIZE, 16 * 1024 * 1024);
    let bdf = PciBdf::new(0, 1, 0);
    let mut dev = PciDevice::new(0x1234, 0x5678);
    dev.set_bar(PciBar {
        index: 0,
        kind: PciBarKind::Memory32,
        base: 0x4000_0000,
        size: 0x1000,
        prefetchable: false,
    })
    .unwrap();
    let fw = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    dev.set_dma_config(Some(PciDmaConfig {
        iommu: None,
        firewall: Some(fw),
        stream_id: 1,
        security: SecurityState::NonSecure,
        iommu_required: false,
    }));
    pci.add_device(bdf, dev).unwrap();
    let txn = BusTxn::cpu(
        ChipId(0),
        0,
        4,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    );
    let bar_off = bdf.ecam_offset() + 0x10;
    pci.write(bar_off, &txn, &0xffff_ffffu32.to_le_bytes())
        .unwrap();
    let mut mask = [0u8; 4];
    pci.read(bar_off, &txn, &mut mask).unwrap();
    assert_eq!(u32::from_le_bytes(mask) & !0xf, 0xffff_f000);
    // DMA denied when BME=0, succeeds when BME=1.
    let mut mem = SparsePhysMem::new();
    assert!(pci.dma_write(bdf, 0x100, &mut mem, b"HI").is_err());
    pci.write(bdf.ecam_offset() + 0x04, &txn, &0x0006u32.to_le_bytes())
        .unwrap();
    pci.dma_write(bdf, 0x100, &mut mem, b"HI").unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_c = Arc::clone(&hits);
    pci.set_msi_callback(Some(Arc::new(move |_ev| {
        let _prev = hits_c.fetch_add(1, Ordering::Relaxed);
    })));
    pci.trigger_msi(bdf, 0xfee0_0000, 0x22);
    assert_eq!(hits.load(Ordering::Relaxed), 1);
    let pci_snap = pci.snapshot().unwrap();
    pci.restore(&pci_snap).unwrap();

    // I2C, SPI, SPMI.
    let mut i2c = I2cBus::new("i2c0");
    i2c.attach(Box::new(I2cRegDevice::new(0x50).with_reg(0x01, 0xab)))
        .unwrap();
    let mut rx = [0u8; 1];
    i2c.write_read(0x50, &[0x01], &mut rx).unwrap();
    assert_eq!(rx[0], 0xab);
    let i2c_snap = i2c.snapshot_bytes().unwrap();
    i2c.restore_bytes(&i2c_snap).unwrap();

    let mut spi = SpiBus::new("spi0");
    spi.attach(0, Box::new(SpiMemDevice::loopback())).unwrap();
    let mut srx = [0u8; 3];
    spi.transfer(0, b"XYZ", &mut srx).unwrap();
    assert_eq!(&srx, b"XYZ");

    let mut spmi = SpmiBus::new("spmi0");
    spmi.attach(2, Box::new(SpmiRegDevice::new().with_reg(0x0102, 0x5c)))
        .unwrap();
    let mut pmrx = [0u8; 1];
    spmi.ext_reg_read(2, 0x0102, &mut pmrx).unwrap();
    assert_eq!(pmrx[0], 0x5c);

    // GPIO.
    let mut gpio = GpioController::new("gpio0", 32, Some(77));
    gpio.set_direction(3, GpioPinDir::Input);
    gpio.set_trigger(3, GpioTrigger::Rising);
    gpio.set_irq_enabled(3, true);
    let log = Arc::new(Mutex::new(Vec::new()));
    let log_c = Arc::clone(&log);
    gpio.set_callback(Some(Arc::new(move |ev| {
        if let Ok(mut g) = log_c.lock() {
            g.push(ev.pin);
        }
    })));
    assert!(gpio.set_input(3, true));
    assert_eq!(gpio.pending_irq(), Some(77));
    assert_eq!(*log.lock().unwrap(), vec![3]);
    let gsnap = gpio.snapshot().unwrap();
    gpio.clear_irq(3);
    gpio.restore(&gsnap).unwrap();
    assert_eq!(gpio.pending_irq(), Some(77));

    // ARMv7-A LPAE 3-level 40-bit PA translation.
    let mut lpae = Armv7LpaeMmu::new();
    lpae.sctlr = ARM_SCTLR_M;
    lpae.ttbcr = ARM_TTBCR_EAE;
    lpae.ttbr0 = 0x1_0000;
    lpae.mair0 = 0x0000_00ff;
    let mut pmem = SparsePhysMem::new();
    let high_pa: u64 = 0x0000_0008_0000_0000; // 32 GiB (40-bit PA)
    pmem.set_u64_le(0x1_0000, 0x1_1000 | 0b11); // L1 -> L2
    pmem.set_u64_le(0x1_1000, 0x1_2000 | 0b11); // L2 -> L3
    pmem.set_u64_le(0x1_2000 + 8, high_pa | (1 << 10) | (1 << 5) | 0b11); // L3[1]: AF=1, NS=1, RW priv
    let req = TranslateRequest {
        vaddr: 0x1234,
        kind: AccessKind::Write,
        priv_level: 1,
        security: SecurityState::Secure,
    };
    let res = lpae.translate(req, &mut pmem).unwrap();
    assert_eq!(res.paddr, high_pa | 0x234);
    assert_eq!(res.security, SecurityState::NonSecure);
    assert_eq!(lpae.mair_attr(0), 0xff);
    let user_req = TranslateRequest {
        vaddr: 0x1234,
        kind: AccessKind::Read,
        priv_level: 0,
        security: SecurityState::Secure,
    };
    assert_eq!(
        lpae.translate(user_req, &mut pmem).unwrap_err().kind,
        TranslationFaultKind::PermissionDenied
    );
    lpae.tlbi_all();
    let lsnap = lpae.snapshot().unwrap();
    lpae.restore(&lsnap).unwrap();

    // Aarch64GuardedExt.
    let mut g = Aarch64GuardedExt::new();
    g.set_enabled(true).unwrap();
    g.set_perm_remap(0b1111).unwrap();
    assert!(!g.decode_perm(0, false).read);
    assert!(g.decode_perm(0, true).read);
    g.add_ro_range(0x5000_0000, 0x1000, true).unwrap();
    assert!(g.check_phys_write(0x5000_0000, 4).is_err());
    g.set_umask(0b11);
    g.allow_el0_sysreg(0x1234, 0).unwrap();
    assert!(g.check_el0_sysreg(0x1234, 0).is_ok());
    g.lock();
    assert!(g.set_enabled(false).is_err());
    assert!(g.set_perm_remap(0).is_err());
    assert_eq!(g.set_umask(0xffff) & !0b11, 0);
    g.enter_guarded(GuardedLevel::Gl1, 0x1000, 0x05).unwrap();
    assert_eq!(g.level(), GuardedLevel::Gl1);
    assert!(g.exit_guarded(GuardedLevel::Gl2).is_err());
    let ret = g.exit_guarded(GuardedLevel::None).unwrap();
    assert_eq!(ret.pc, 0x1000);
    let gs = g.snapshot().unwrap();
    g.restore(&gs).unwrap();
}

#[test]
fn audit_m1_to_m6_regressions() {
    use gndli_system::{IommuPhysMem, SnapshotV4};

    // M1: multi-byte straddling store from allowed carveout 0x1ffe into denied carveout 0x2000,
    // plus SharedRamRegion carveout coverage.
    let fw = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    fw.add_rule(FirewallRule {
        name: "allowed-lo".into(),
        start: 0x1000,
        size: 0x1000,
        allowed_states: BTreeSet::from([SecurityState::NonSecure]),
        perms: AccessPerms::RWX,
        action: FirewallAction::Allow,
        rule_id: 1,
        ..Default::default()
    });
    fw.add_rule(FirewallRule {
        name: "denied-hi".into(),
        start: 0x2000,
        size: 0x1000,
        allowed_states: BTreeSet::from([SecurityState::Secure]),
        perms: AccessPerms::RWX,
        action: FirewallAction::Allow,
        rule_id: 2,
        ..Default::default()
    });
    fw.add_rule(FirewallRule {
        name: "denied-shared".into(),
        start: 0x8_0000,
        size: 0x1000,
        allowed_states: BTreeSet::from([SecurityState::Secure]),
        perms: AccessPerms::RWX,
        action: FirewallAction::Allow,
        rule_id: 3,
        ..Default::default()
    });
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "ap0"), StoreDecoder::new()).unwrap();
    chip.map_ram(0x1000, 0x3000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    chip.load_phys(0x1000, &[0x01, 0x01, 0x01]).unwrap();
    chip.emu_mut().set_pc(Address::new(RAM, 0x1000));
    chip.emu_mut().set_reg("R0", 0x1122_3344).unwrap();
    chip.emu_mut().set_reg("R1", 0x1ffe).unwrap(); // 4-byte store straddles into 0x2000
    let mut m = Machine::new();
    m.add_chip(chip).unwrap();
    let sram = SharedRamRegion::new(0x2000);
    m.add_shared_ram("sh0", sram.clone()).unwrap();
    m.set_fabric_firewall(Some(fw.clone()));
    m.attach_shared_ram_to_chip("sh0", ChipId(0), 0x8_0000)
        .unwrap();
    assert!(m.chip(ChipId(0)).unwrap().is_firewall_carveout(0x8_0000));
    let ex_straddle = m.step_chip(ChipId(0), 1).unwrap();
    assert!(matches!(ex_straddle, SysExit::TrustViolation { .. }));
    let mut after = [0u8; 4];
    m.chip(ChipId(0))
        .unwrap()
        .read_phys(0x1ffe, &mut after)
        .unwrap();
    assert_eq!(after, [0; 4]);
    // Store into protected SharedRamRegion traps.
    m.chip_mut(ChipId(0))
        .unwrap()
        .emu_mut()
        .set_reg("R1", 0x8_0010)
        .unwrap();
    let ex_sh = m.step_chip(ChipId(0), 1).unwrap();
    assert!(matches!(ex_sh, SysExit::TrustViolation { .. }));

    // M2: Machine::restore and SnapshotV4::apply_to re-arm firewall carveouts after rule removal.
    let msnap = m.snapshot().unwrap();
    let v4 = SnapshotV4::capture(&mut m).unwrap().to_bytes().unwrap();
    let _rem = fw.remove_rule(2).unwrap();
    let _n = m.sync_firewall_ram_carveouts().unwrap();
    assert!(!m.chip(ChipId(0)).unwrap().is_firewall_carveout(0x2000));
    m.restore(&msnap).unwrap();
    assert!(m.chip(ChipId(0)).unwrap().is_firewall_carveout(0x2000));
    let _rem2 = fw.remove_rule(2).unwrap();
    let _n2 = m.sync_firewall_ram_carveouts().unwrap();
    SnapshotV4::from_bytes(&v4)
        .unwrap()
        .apply_to(&mut m)
        .unwrap();
    assert!(m.chip(ChipId(0)).unwrap().is_firewall_carveout(0x2000));

    // M3: PCI & PeerBusBridge multi-page DMA write atomicity + dual firewall on VirtioMmio.
    let smmu = SharedSmmu::new("io0", 8);
    smmu.configure_stream(1, StreamTableEntry::bypass())
        .unwrap();
    let shared_io = SharedIommu::from_smmu(smmu);
    let pci_fw = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    pci_fw.add_rule(FirewallRule {
        name: "block-p2".into(),
        start: 0x1000,
        size: 0x1000,
        perms: AccessPerms::WRITE,
        action: FirewallAction::Deny,
        rule_id: 10,
        ..Default::default()
    });
    let mut pdev = PciDevice::new(0x1111, 0x2222);
    pdev.write_config(0x04, &0x0006u16.to_le_bytes()).unwrap();
    pdev.set_dma_config(Some(PciDmaConfig {
        iommu: Some(shared_io.clone()),
        firewall: Some(pci_fw.clone()),
        stream_id: 1,
        security: SecurityState::NonSecure,
        iommu_required: true,
    }));
    let mut pmem = SparsePhysMem::new();
    assert!(pdev.dma_write(0x0ff0, &mut pmem, &[0xbb; 32]).is_err());
    for off in 0x0ff0..0x1000 {
        assert_eq!(pmem.get_u8(off), 0);
    }
    let peer_ram = SharedRamRegion::new(0x2000);
    let mut bridge = PeerBusBridge::new("br0", ChipId(1), 1, 0, peer_ram.clone())
        .with_iommu(Some(shared_io.clone()))
        .with_firewall(Some(pci_fw.clone()));
    let txn = BusTxn::cpu(
        ChipId(1),
        0x0ff0,
        32,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    );
    assert!(bridge.write(0x0ff0, &txn, &[0xcc; 32]).is_err());
    let mut tail = [0u8; 16];
    peer_ram.read_bytes_raw(0x0ff0, &mut tail).unwrap();
    assert_eq!(tail, [0; 16]);
    // Dual firewall check via FirewalledPhysMem::with_secondary_firewall & IommuPhysMem.
    let allow_all = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    let mut fwm = FirewalledPhysMem::new(
        &mut pmem,
        InitiatorId::Dma {
            chip: ChipId(0),
            stream_id: 1,
        },
        SecurityState::NonSecure,
        0,
    )
    .with_firewall(&allow_all)
    .with_secondary_firewall(&pci_fw);
    fwm.enable_staging();
    let mut iom = IommuPhysMem::new(
        Some(&shared_io),
        true,
        1,
        SecurityState::NonSecure,
        &mut fwm,
    );
    assert!(iom.write_phys(0x0ff0, &[0xdd; 32]).is_err());
    assert_eq!(pmem.get_u8(0x0ff0), 0);

    // M4: IommuMmioGate::locked_secure blocks NonSecure EL1 maintenance writes.
    let ns_el1 = BusTxn::cpu(
        ChipId(0),
        0,
        4,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    );
    let s_el1 = BusTxn::cpu(ChipId(0), 0, 4, AccessKind::Write, SecurityState::Secure, 1);
    let mut smmu_s = SmmuV3::new("smmu-s", 4);
    smmu_s.set_mmio_gate(IommuMmioGate::locked_secure());
    assert!(smmu_s.write(0x0098, &ns_el1, &0u32.to_le_bytes()).is_err());
    assert!(smmu_s.write(0x0098, &s_el1, &0u32.to_le_bytes()).is_ok());
    let mut dart_s = DartIommu::new("dart-s", 12);
    dart_s.set_mmio_gate(IommuMmioGate::locked_secure());
    assert!(dart_s.write(0x0020, &ns_el1, &1u32.to_le_bytes()).is_err());
    let mut rv_s = RiscvIommu::new("rv-s");
    rv_s.set_mmio_gate(IommuMmioGate::locked_secure());
    assert!(rv_s.write(0x0040, &ns_el1, &1u32.to_le_bytes()).is_err());
    // TrustDomain rejected on locked_el2.
    let td_el1 = BusTxn::cpu(
        ChipId(0),
        0,
        4,
        AccessKind::Write,
        SecurityState::TrustDomain(1),
        1,
    );
    assert!(
        IommuMmioGate::locked_el2()
            .check_write(&td_el1, 0, true, "t")
            .is_err()
    );

    // M5: upper-address / stream-ID truncation aliasing rejected.
    let mut s2 = S2Mpu::new("s2");
    s2.set_mpt_base(0, 0x1_0000);
    pmem.set_u64_le(0x1_0000, 1 | (1 << 2));
    assert!(s2.check_access(0, 1u64 << 30, 4, false, &mut pmem).is_err());
    let sh_s2 = SharedIommu::from_s2mpu(s2);
    let mut b = [0u8; 4];
    assert!(
        sh_s2
            .dma_read(0x1_0000, 0, SecurityState::NonSecure, &mut pmem, &mut b)
            .is_err()
    );
    let mut dart_w = DartIommu::new("dart-w", 12);
    dart_w.configure_stream(0, true, false, 0x2_0000);
    assert!(
        dart_w
            .translate_with_mem(0, 1u64 << 32, false, &mut pmem)
            .is_err()
    );
    let mut gpt = RmeGpt::new(12);
    gpt.set_enabled(true);
    gpt.set_l0_base(0x3_0000);
    pmem.set_u64_le(0x3_0000, 0b0001 | (0xf << 4));
    assert_eq!(
        gpt.lookup_gpi(1u64 << 40, Some(&mut pmem)).unwrap(),
        GptGpi::NoAccess
    );

    // M6: RegionFirewallPeriph::restore reconciles locked+enabled and unlocked slots.
    let rfw_shared = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    let mut rfp = RegionFirewallPeriph::new("rfp", 2, rfw_shared.clone());
    let sec_w = BusTxn::cpu(ChipId(0), 0, 4, AccessKind::Write, SecurityState::Secure, 3);
    rfp.write(0x100, &sec_w, &0x5_0000u32.to_le_bytes())
        .unwrap();
    rfp.write(0x108, &sec_w, &0x1000u32.to_le_bytes()).unwrap();
    let locked_attr: u32 = 1 | (0b011 << 1) | (1 << 5) | (3 << 10) | (1 << 31);
    rfp.write(0x110, &sec_w, &locked_attr.to_le_bytes())
        .unwrap();
    let snap_locked = rfp.snapshot().unwrap();
    rfp.reset().unwrap();
    let probe = BusTxn::cpu(
        ChipId(0),
        0x5_0000,
        4,
        AccessKind::Read,
        SecurityState::NonSecure,
        1,
    );
    assert!(rfw_shared.check(&probe).is_ok());
    rfp.restore(&snap_locked).unwrap();
    assert!(rfw_shared.check(&probe).is_err());
    // Restoring unlocked snapshot over locked slot clears the rule.
    let snap_empty = {
        let scratch_fw = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
        let tmp = RegionFirewallPeriph::new("rfp", 2, scratch_fw);
        tmp.snapshot().unwrap()
    };
    assert!(rfw_shared.check(&probe).is_err());
    rfp.restore(&snap_empty).unwrap();
    assert!(rfw_shared.check(&probe).is_ok());
}

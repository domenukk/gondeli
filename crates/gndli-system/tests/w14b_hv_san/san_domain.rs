// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tests for live [`Chip`] / [`Machine`] `SysSanitizerSuite` (`KASAN`, `KMSAN`, `KTSAN`,
//! `kmemleak`) detection and [`DomainSlotTable`] zero-flush domain switching.

use std::sync::{Arc, Mutex};

use gndli_core::{
    Address, AddressSpaceId, AddressSpaceKind, AlignedVpn, ArchId, Endianness, MmuMode,
    NB_MMU_MODES, Varnode,
};
use gndli_emu::PagePerm;
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};
use gndli_system::kmemleak::KmemleakScanner;
use gndli_system::machine::{Chip, ChipConfig, Machine};
use gndli_system::smp::{DomainSlotKey, DomainSlotTable, DomainSwitchOutcome};
use gndli_system::sys_sanitizers::{
    KasanBugKind, KasanConfig, KasanState, KmsanState, KtsanConfig, KtsanState, SysSanitizerConfig,
    SysSanitizerSuite,
};
use gndli_system::time::ChipId;

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);

const CODE_BASE: u64 = 0x1000;
const DATA_BASE: u64 = 0x2000;
const RAM_SIZE: u64 = 0x4000;
const KASAN_SLAB_REDZONE: u8 = 0xfa;
const KASAN_UAF_POISON: u8 = 0xfb;
const KMSAN_ORIGIN: u32 = 0x1337;

const OP_LOAD_U64: u8 = 0x01;
const OP_STORE_U64: u8 = 0x02;
const OP_HALT: u8 = 0xff;

const REG_R0_OFF: u64 = 0;
const REG_R1_OFF: u64 = 8;
const REG_SP_OFF: u64 = 16;
const REG_PC_OFF: u64 = 24;
const WORD_BYTES: u32 = 8;
const SPACE_ID_BYTES: u32 = 4;

fn vn_reg(off: u64) -> Varnode {
    Varnode {
        space: REG,
        offset: off,
        size: WORD_BYTES,
    }
}

fn vn_const(val: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST,
        offset: val,
        size,
    }
}

fn make_toy_decoder() -> Arc<dyn Decoder> {
    let regs = RegisterMap::new(
        REG,
        vec![
            RegisterDef {
                name: "R0".into(),
                offset: REG_R0_OFF,
                size: WORD_BYTES,
            },
            RegisterDef {
                name: "R1".into(),
                offset: REG_R1_OFF,
                size: WORD_BYTES,
            },
            RegisterDef {
                name: "SP".into(),
                offset: REG_SP_OFF,
                size: WORD_BYTES,
            },
            RegisterDef {
                name: "PC".into(),
                offset: REG_PC_OFF,
                size: WORD_BYTES,
            },
        ],
    );
    let info = IsaInfo {
        language_id: "toy:w14b".into(),
        arch: ArchId::X86_64,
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
        max_inst_len: 1,
        unique_base: 0,
        unique_mask: 0,
    };
    Arc::new(ToyMemDecoder { info })
}

struct ToyMemDecoder {
    info: IsaInfo,
}

impl Decoder for ToyMemDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x5a; 32]
    }

    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let opcode = *bytes.first().ok_or_else(|| SleighError::Decode {
            addr,
            detail: "eof".into(),
        })?;
        let r0 = vn_reg(REG_R0_OFF);
        let r1 = vn_reg(REG_R1_OFF);
        let ops = match opcode {
            OP_LOAD_U64 => vec![PcodeInst {
                op: PcodeOp::Load,
                output: Some(r1),
                inputs: vec![vn_const(0, SPACE_ID_BYTES), r0],
                target_space: Some(RAM),
                user_op: None,
            }],
            OP_STORE_U64 => vec![PcodeInst {
                op: PcodeOp::Store,
                output: None,
                inputs: vec![vn_const(0, SPACE_ID_BYTES), r0, r1],
                target_space: Some(RAM),
                user_op: None,
            }],
            OP_HALT => vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: None,
                inputs: vec![vn_const(0, SPACE_ID_BYTES)],
                target_space: None,
                user_op: Some(UserOpId(0)),
            }],
            _ => {
                return Err(SleighError::Decode {
                    addr,
                    detail: format!("unknown opcode {opcode:#x}"),
                });
            }
        };
        Ok(DecodedInst {
            addr,
            len: 1,
            mnemonic: format!("toy_{opcode:02x}"),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

fn make_chip(id: u16, name: &str) -> Chip {
    let dec = make_toy_decoder();
    let mut chip = Chip::new(ChipConfig::new(ChipId(id), name), dec).expect("create chip");
    chip.map_ram(CODE_BASE, RAM_SIZE, PagePerm::RWX | PagePerm::INIT)
        .expect("map ram");
    chip.emu_mut().set_pc(Address::new(RAM, CODE_BASE));
    chip
}

#[test]
fn live_chip_kasan_kmsan_and_kmemleak_detection() {
    let mut chip = make_chip(0, "cpu0");
    // Program: load [R0] (hits KMSAN + KASAN), then store [R0] (initializes KMSAN), then load [R0] again.
    chip.load_phys(
        CODE_BASE,
        &[OP_LOAD_U64, OP_STORE_U64, OP_LOAD_U64, OP_HALT],
    )
    .expect("load code");

    let mut cfg = SysSanitizerConfig::from_flags(true, true, false, true);
    assert!(cfg.any_enabled());
    cfg.kasan = Some(KasanConfig {
        region_start: DATA_BASE,
        region_end: DATA_BASE + 0x1000,
        ..KasanConfig::default()
    });

    let suite = SysSanitizerSuite::new(cfg).into_shared();
    {
        let mut guard = suite.lock().expect("lock suite");
        let kasan = guard.kasan.as_mut().expect("kasan enabled");
        kasan.poison_local(DATA_BASE, 16, KASAN_SLAB_REDZONE);
        kasan.poison_local(DATA_BASE + 0x100, 8, KASAN_UAF_POISON);

        let kmsan = guard.kmsan.as_mut().expect("kmsan enabled");
        kmsan.mark_uninit(DATA_BASE, 8, KMSAN_ORIGIN);

        let kmem = guard.kmemleak.as_mut().expect("kmemleak enabled");
        kmem.add_root(DATA_BASE + 0x400, 0x20);
        assert!(kmem.alloc(DATA_BASE + 0x500, 0x40, CODE_BASE, 1));
        assert!(kmem.alloc(DATA_BASE + 0x600, 0x40, CODE_BASE + 1, 1));
    }

    // Write pointer to DATA_BASE + 0x500 into root span; leave DATA_BASE + 0x600 leaked.
    chip.load_phys(DATA_BASE + 0x400, &(DATA_BASE + 0x500).to_le_bytes())
        .expect("write root ptr");

    chip.attach_sanitizer_suite(Some(Arc::clone(&suite)));
    chip.emu_mut()
        .set_reg("R0", u128::from(DATA_BASE))
        .expect("set R0");
    chip.emu_mut().set_reg("R1", 0x1234).expect("set R1");

    // Step load (poisoned KASAN + uninit KMSAN).
    let _exit1 = chip.run_instructions(1).expect("step 1");
    // Unpoison KASAN before store + second load so only KMSAN init-clearing is observed.
    suite
        .lock()
        .expect("lock suite")
        .kasan
        .as_mut()
        .expect("kasan")
        .unpoison_local(DATA_BASE, 16);
    let _exit2 = chip.run_instructions(2).expect("step 2-3");

    let kmem_report = chip
        .scan_kmemleak_suite(&suite, &[])
        .expect("scan kmemleak")
        .expect("kmemleak report");
    assert_eq!(kmem_report.live_count, 2);
    assert_eq!(kmem_report.reachable_count, 1);
    assert_eq!(kmem_report.leaks.len(), 1);
    assert_eq!(kmem_report.leaks[0].addr, DATA_BASE + 0x600);

    let report = suite.lock().expect("lock suite").report();
    assert!(report.kasan_enabled && report.kmsan_enabled && report.kmemleak_enabled);
    assert!(!report.ktsan_enabled);
    assert_eq!(report.observed_reads, 2);
    assert_eq!(report.observed_writes, 1);
    assert_eq!(report.kasan_violations.len(), 1);
    assert_eq!(report.kasan_violations[0].addr, DATA_BASE);
    assert_eq!(
        report.kasan_violations[0].kind,
        KasanBugKind::SlabOutOfBounds
    );
    assert_eq!(report.kasan_violations[0].pc, CODE_BASE);
    // Second load happened after the store initialized DATA_BASE, so only 1 KMSAN violation.
    assert_eq!(report.kmsan_violations.len(), 1);
    assert_eq!(report.kmsan_violations[0].origin, KMSAN_ORIGIN);
    assert_eq!(report.total_findings(), 3);

    // Clear reports preserves configuration and clears counters.
    suite.lock().expect("lock suite").clear_reports();
    assert_eq!(
        suite.lock().expect("lock suite").report().total_findings(),
        0
    );

    // Verify type aliases compile as expected.
    let _kasan_alias = KasanState::new(KasanConfig::default());
    let _kmsan_alias = KmsanState::default();
    let _ktsan_alias = KtsanState::default();
    let _kmem_alias = KmemleakScanner::default();

    chip.attach_sanitizer_suite(None);
}

#[test]
fn live_machine_ktsan_cross_chip_race_and_kmemleak_all() {
    let mut machine = Machine::new();
    let cfg = SysSanitizerConfig {
        kasan: None,
        kmsan_max_reports: None,
        ktsan: Some(KtsanConfig {
            watch_start: DATA_BASE,
            watch_end: DATA_BASE + 0x100,
            ..KtsanConfig::default()
        }),
        kmemleak_ptr_bytes: Some(8),
    };
    let suite: Arc<Mutex<SysSanitizerSuite>> = machine.enable_sanitizers(cfg);

    let mut cpu0 = make_chip(0, "cpu0");
    let mut cpu1 = make_chip(1, "cpu1");
    cpu0.load_phys(CODE_BASE, &[OP_STORE_U64])
        .expect("cpu0 code");
    cpu1.load_phys(CODE_BASE, &[OP_LOAD_U64])
        .expect("cpu1 code");
    cpu0.emu_mut()
        .set_reg("R0", u128::from(DATA_BASE + 0x10))
        .expect("r0");
    cpu0.emu_mut().set_reg("R1", 0x99).expect("r1");
    cpu1.emu_mut()
        .set_reg("R0", u128::from(DATA_BASE + 0x10))
        .expect("r0");

    machine.add_chip(cpu0).expect("add cpu0");
    machine.add_chip(cpu1).expect("add cpu1");

    // Step cpu0 (write) then cpu1 (unsynchronized read) -> cross-chip KTSAN race.
    let _e0 = machine
        .chip_mut(ChipId(0))
        .expect("cpu0")
        .run_instructions(1)
        .expect("run 0");
    let _e1 = machine
        .chip_mut(ChipId(1))
        .expect("cpu1")
        .run_instructions(1)
        .expect("run 1");

    let all_scans = machine.scan_kmemleak_all().expect("scan all");
    assert_eq!(all_scans.len(), 2);

    let report = machine
        .sanitizer_report()
        .expect("report")
        .expect("some report");
    assert_eq!(report.ktsan_races.len(), 1);
    assert_eq!(report.ktsan_races[0].first.chip, ChipId(0));
    assert_eq!(report.ktsan_races[0].second.chip, ChipId(1));
    assert_eq!(report.ktsan_races[0].first.addr, DATA_BASE + 0x10);
    assert!(machine.sanitizer_suite().is_some());

    // Synchronized access via release/acquire produces no second race.
    {
        let mut guard = suite.lock().expect("lock");
        let ktsan = guard.ktsan.as_mut().expect("ktsan");
        ktsan.record_release(ChipId(0), DATA_BASE + 0x80);
        ktsan.record_acquire(ChipId(1), DATA_BASE + 0x80);
    }
    machine
        .chip_mut(ChipId(1))
        .expect("cpu1")
        .emu_mut()
        .set_pc(Address::new(RAM, CODE_BASE));
    let _e2 = machine
        .chip_mut(ChipId(1))
        .expect("cpu1")
        .run_instructions(1)
        .expect("run 1 sync");
    let report2 = machine
        .sanitizer_report()
        .expect("report")
        .expect("some report");
    assert_eq!(report2.ktsan_races.len(), 1);
}

#[test]
fn domain_slot_table_switches_without_flushing_softmmu_on_hits() {
    let mut chip = make_chip(0, "hv-cpu");
    let mut slots = DomainSlotTable::new(2);
    let vpn = AlignedVpn::from_va(DATA_BASE);

    let dom_a = DomainSlotKey {
        vmid: 1,
        asid: 10,
        mode: MmuMode::KERNEL,
        ttbr_or_root: 0x0010_0000,
    };
    let dom_b = DomainSlotKey {
        vmid: 2,
        asid: 20,
        mode: MmuMode::SECURE_KERNEL,
        ttbr_or_root: 0x0020_0000,
    };
    let dom_c = DomainSlotKey {
        vmid: 3,
        asid: 30,
        mode: MmuMode::HYP,
        ttbr_or_root: 0x0030_0000,
    };

    // Cold installs flush fail-closed and assign distinct TLB banks.
    let rep_a = chip
        .switch_domain_slot(&mut slots, dom_a)
        .expect("install A");
    assert_eq!(
        rep_a.outcome,
        DomainSwitchOutcome::Installed {
            slot: 0,
            evicted: None
        }
    );
    assert!(rep_a.flushed_tlb);
    let rep_b = chip
        .switch_domain_slot(&mut slots, dom_b)
        .expect("install B");
    assert_eq!(
        rep_b.outcome,
        DomainSwitchOutcome::Installed {
            slot: 1,
            evicted: None
        }
    );
    assert!(rep_b.flushed_tlb);
    assert_ne!(rep_a.tlb_bank, rep_b.tlb_bank);

    // Populate read TLB in bank B, then hit A (no flush!) and populate bank A.
    let mut scratch = [0u8; 4];
    chip.read_ram(DATA_BASE, &mut scratch).expect("warm bank B");
    assert!(
        chip.emu()
            .mmu()
            .has_read_tlb_entry(RAM, vpn, rep_b.tlb_bank)
    );
    let epoch_before = chip.emu().mmu().data_tlb_epoch();

    let hit_a = chip.switch_domain_slot(&mut slots, dom_a).expect("hit A");
    assert_eq!(hit_a.outcome, DomainSwitchOutcome::Hit { slot: 0 });
    assert!(!hit_a.flushed_tlb);
    assert_eq!(chip.emu().mmu().data_tlb_epoch(), epoch_before);
    chip.read_ram(DATA_BASE, &mut scratch).expect("warm bank A");

    // Ping-pong back to B: zero flush, both banks remain resident!
    let hit_b = chip.switch_domain_slot(&mut slots, dom_b).expect("hit B");
    assert_eq!(hit_b.outcome, DomainSwitchOutcome::Hit { slot: 1 });
    assert!(!hit_b.flushed_tlb);
    assert_eq!(chip.emu().mmu().data_tlb_epoch(), epoch_before);
    assert!(
        chip.emu()
            .mmu()
            .has_read_tlb_entry(RAM, vpn, rep_a.tlb_bank)
    );
    assert!(
        chip.emu()
            .mmu()
            .has_read_tlb_entry(RAM, vpn, rep_b.tlb_bank)
    );

    // Third domain evicts LRU (dom_a) and flushes fail-closed.
    let rep_c = chip.switch_domain_slot(&mut slots, dom_c).expect("evict A");
    assert_eq!(
        rep_c.outcome,
        DomainSwitchOutcome::Installed {
            slot: 0,
            evicted: Some(dom_a)
        }
    );
    assert!(rep_c.flushed_tlb);
    assert_ne!(chip.emu().mmu().data_tlb_epoch(), epoch_before);

    // Invalidate VMID 2 flushes; invalidating absent VMID 99 is a no-op.
    assert_eq!(
        chip.invalidate_domain_vmid(&mut slots, 2).expect("inv 2"),
        1
    );
    assert_eq!(
        chip.invalidate_domain_vmid(&mut slots, 99).expect("inv 99"),
        0
    );

    // Reject oversized DomainSlotTable (> NB_MMU_MODES).
    let mut oversized = DomainSlotTable::new(NB_MMU_MODES + 1);
    assert!(chip.switch_domain_slot(&mut oversized, dom_a).is_err());

    // Machine-level wrapper routes to per-chip DomainSlotTable.
    let mut machine = Machine::new();
    machine.add_chip(chip).expect("add");
    let m1 = machine
        .switch_chip_domain(ChipId(0), dom_a)
        .expect("machine install");
    assert!(m1.flushed_tlb);
    let m2 = machine
        .switch_chip_domain(ChipId(0), dom_a)
        .expect("machine hit");
    assert!(!m2.flushed_tlb);
    assert_eq!(machine.domain_slots(ChipId(0)).expect("slots").hits(), 1);
}

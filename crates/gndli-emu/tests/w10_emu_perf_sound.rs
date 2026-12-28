// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-10 `gndli-emu` regression tests covering:
//! - `Emulator::restore_dirty_from` restoring `SoftMmu` metadata (`check_uninit`, `strict_wx`,
//!   `mte_enabled`, `mte_tags`) and flushing TLBs only when needed,
//! - `SoftMmu::data_tlb_epoch` staying invariant across `set_mmu_mode` while advancing on real
//!   invalidations and CoW breaks,
//! - `SoftMmu::fast_page_read_rw` rejecting `L1Chunk`-shared CoW snapshots, active `DirtyLog`,
//!   `check_uninit`, `IN_CODE_CACHE`, and write watchpoints,
//! - `SoftMmu::load_from_program_view` rounding unmapped head/tail segment boundaries to 4 KiB
//!   while preserving exact per-segment permissions on shared pages,
//! - `try_fast_x86_rep` backward (`DF == 1`) `REP MOVSB` / `REP STOSB` and overlapping replication.

#![forbid(unsafe_code)]

use std::sync::Arc;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, MmuMode, Perms,
    ProgramDb, Provenance, ProvenanceKind, Segment, ShadowTagMode, Varnode,
};
use gndli_emu::{
    AtomicShadowPlane, BitExactPageSlot, CodeInjector, CpuState, CxxEhBudget, EmuExit, Emulator,
    EmulatorConfig, PAGE_SIZE, PagePerm, SoftMmu, Tsan4B, UbKind, UbsanChecker, UserSanitizerKind,
    UserSanitizerSuite, mte_tag_ptr,
};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const UNIQ: AddressSpaceId = AddressSpaceId(3);

const fn vn(space: AddressSpaceId, offset: u64, size: u32) -> Varnode {
    Varnode {
        space,
        offset,
        size,
    }
}

fn op(
    opcode: PcodeOp,
    output: Option<Varnode>,
    inputs: Vec<Varnode>,
    target_space: Option<AddressSpaceId>,
) -> PcodeInst {
    PcodeInst {
        op: opcode,
        output,
        inputs,
        target_space,
        user_op: None,
    }
}

fn x64_tiny_isa() -> IsaInfo {
    let regs = [
        ("RAX", 0, 8),
        ("RCX", 8, 8),
        ("RDX", 16, 8),
        ("RSI", 48, 8),
        ("RDI", 56, 8),
        ("DF", 0x20a, 1),
        ("RIP", 0x288, 8),
    ]
    .into_iter()
    .map(|(name, offset, size)| RegisterDef {
        name: name.to_string(),
        offset,
        size,
    })
    .collect::<Vec<_>>();
    IsaInfo {
        language_id: "x86:LE:64:w10test".to_string(),
        arch: ArchId::X86_64,
        endian: Endianness::Little,
        addr_bits: 64,
        spaces: vec![
            SpaceDef {
                id: RAM,
                name: "ram".to_string(),
                kind: AddressSpaceKind::Ram,
                addr_bytes: 8,
                wordsize: 1,
                is_default: true,
                big_endian: false,
            },
            SpaceDef {
                id: CONST,
                name: "const".to_string(),
                kind: AddressSpaceKind::Constant,
                addr_bytes: 8,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: REG,
                name: "register".to_string(),
                kind: AddressSpaceKind::Register,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: UNIQ,
                name: "unique".to_string(),
                kind: AddressSpaceKind::Unique,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
        ],
        default_space: RAM,
        const_space: CONST,
        register_space: REG,
        unique_space: UNIQ,
        unique_base: 0x1000,
        unique_mask: 0,
        max_inst_len: 15,
        registers: RegisterMap::new(REG, regs),
        user_ops: Vec::new(),
        context_fields: Vec::new(),
        default_context: ContextState::ZERO,
        noflow_mask: ContextState::ZERO,
        program_counter: Some("RIP".to_string()),
        stack_pointer: None,
    }
}

struct RepDecoder(IsaInfo);

impl Decoder for RepDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.0
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x10; 32]
    }

    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let rax = vn(REG, 0, 8);
        let rcx = vn(REG, 8, 8);
        let rsi = vn(REG, 48, 8);
        let rdi = vn(REG, 56, 8);
        let df = vn(REG, 0x20a, 1);
        let next = addr.offset + 2;
        if bytes.starts_with(&[0xf3, 0xaa]) {
            let ops = vec![
                op(
                    PcodeOp::IntEqual,
                    Some(vn(UNIQ, 0, 1)),
                    vec![rcx, vn(CONST, 0, 8)],
                    None,
                ),
                op(
                    PcodeOp::CBranch,
                    None,
                    vec![vn(RAM, next, 8), vn(UNIQ, 0, 1)],
                    None,
                ),
                op(PcodeOp::IntSub, Some(rcx), vec![rcx, vn(CONST, 1, 8)], None),
                op(PcodeOp::Copy, Some(vn(UNIQ, 8, 8)), vec![rdi], None),
                op(
                    PcodeOp::IntAdd,
                    Some(vn(UNIQ, 16, 8)),
                    vec![rdi, vn(CONST, 1, 8)],
                    None,
                ),
                op(PcodeOp::IntZExt, Some(vn(UNIQ, 24, 8)), vec![df], None),
                op(
                    PcodeOp::IntMult,
                    Some(vn(UNIQ, 32, 8)),
                    vec![vn(CONST, 2, 8), vn(UNIQ, 24, 8)],
                    None,
                ),
                op(
                    PcodeOp::IntSub,
                    Some(rdi),
                    vec![vn(UNIQ, 16, 8), vn(UNIQ, 32, 8)],
                    None,
                ),
                op(
                    PcodeOp::SubPiece,
                    Some(vn(UNIQ, 40, 1)),
                    vec![rax, vn(CONST, 0, 4)],
                    None,
                ),
                op(
                    PcodeOp::Store,
                    None,
                    vec![vn(CONST, 0, 8), vn(UNIQ, 8, 8), vn(UNIQ, 40, 1)],
                    Some(RAM),
                ),
                op(PcodeOp::Branch, None, vec![vn(RAM, addr.offset, 8)], None),
            ];
            return Ok(DecodedInst {
                addr,
                len: 2,
                mnemonic: "STOSB.REP".to_string(),
                operands_text: "RDI".to_string(),
                ops,
                delay_slot_bytes: 0,
                next_context: ctx,
                context_commits: Vec::new(),
            });
        }
        let ops = vec![
            op(
                PcodeOp::IntEqual,
                Some(vn(UNIQ, 0, 1)),
                vec![rcx, vn(CONST, 0, 8)],
                None,
            ),
            op(
                PcodeOp::CBranch,
                None,
                vec![vn(RAM, next, 8), vn(UNIQ, 0, 1)],
                None,
            ),
            op(PcodeOp::IntSub, Some(rcx), vec![rcx, vn(CONST, 1, 8)], None),
            op(PcodeOp::Copy, Some(vn(UNIQ, 8, 8)), vec![rdi], None),
            op(
                PcodeOp::IntAdd,
                Some(vn(UNIQ, 16, 8)),
                vec![rdi, vn(CONST, 1, 8)],
                None,
            ),
            op(PcodeOp::IntZExt, Some(vn(UNIQ, 24, 8)), vec![df], None),
            op(
                PcodeOp::IntMult,
                Some(vn(UNIQ, 32, 8)),
                vec![vn(CONST, 2, 8), vn(UNIQ, 24, 8)],
                None,
            ),
            op(
                PcodeOp::IntSub,
                Some(rdi),
                vec![vn(UNIQ, 16, 8), vn(UNIQ, 32, 8)],
                None,
            ),
            op(PcodeOp::Copy, Some(vn(UNIQ, 40, 8)), vec![rsi], None),
            op(
                PcodeOp::IntAdd,
                Some(vn(UNIQ, 48, 8)),
                vec![rsi, vn(CONST, 1, 8)],
                None,
            ),
            op(PcodeOp::IntZExt, Some(vn(UNIQ, 56, 8)), vec![df], None),
            op(
                PcodeOp::IntMult,
                Some(vn(UNIQ, 64, 8)),
                vec![vn(CONST, 2, 8), vn(UNIQ, 56, 8)],
                None,
            ),
            op(
                PcodeOp::IntSub,
                Some(rsi),
                vec![vn(UNIQ, 48, 8), vn(UNIQ, 64, 8)],
                None,
            ),
            op(
                PcodeOp::Load,
                Some(vn(UNIQ, 72, 1)),
                vec![vn(CONST, 0, 8), vn(UNIQ, 40, 8)],
                Some(RAM),
            ),
            op(
                PcodeOp::Copy,
                Some(vn(UNIQ, 80, 1)),
                vec![vn(UNIQ, 72, 1)],
                None,
            ),
            op(
                PcodeOp::Store,
                None,
                vec![vn(CONST, 0, 8), vn(UNIQ, 8, 8), vn(UNIQ, 80, 1)],
                Some(RAM),
            ),
            op(PcodeOp::Branch, None, vec![vn(RAM, addr.offset, 8)], None),
        ];
        Ok(DecodedInst {
            addr,
            len: 2,
            mnemonic: "MOVSB.REP".to_string(),
            operands_text: "RDI,RSI".to_string(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

#[test]
fn restore_dirty_from_restores_softmmu_metadata_and_mte_tags() {
    let mut emu = Emulator::new(
        Arc::new(RepDecoder(x64_tiny_isa())),
        EmulatorConfig::default(),
    );
    let base = Address::new(RAM, 0x10000);
    emu.mmu_mut()
        .map_range(base, PAGE_SIZE as u64, PagePerm::RW | PagePerm::INIT)
        .expect("map");
    emu.mmu_mut().set_check_uninit(true);
    emu.mmu_mut().set_strict_wx(true);
    emu.mmu_mut().set_mte_enabled(true);
    emu.mmu_mut().set_granule_tag(base, 16, 0x5);
    let snap = emu.snapshot();

    emu.mmu_mut().begin_dirty_log();
    emu.mmu_mut().set_check_uninit(false);
    emu.mmu_mut().set_strict_wx(false);
    emu.mmu_mut().set_mte_enabled(false);
    emu.mmu_mut().set_granule_tag(base, 16, 0x9);
    emu.mmu_mut()
        .set_granule_tag(Address::new(RAM, 0x10020), 16, 0x3);
    let epoch_before = emu.mmu().tlb_epoch();

    let _rep = emu.restore_dirty_from(&snap, false);
    assert!(emu.mmu().check_uninit());
    assert!(emu.mmu().strict_wx());
    assert!(emu.mmu().mte_enabled());
    assert_eq!(emu.mmu().get_granule_tag(base), 0x5);
    assert_eq!(emu.mmu().get_granule_tag(Address::new(RAM, 0x10020)), 0);
    assert_ne!(emu.mmu().tlb_epoch(), epoch_before);

    // Mismatched MTE tag must fault immediately after restore (no stale TLB bypass).
    let mut b = [0u8; 1];
    assert!(
        emu.mmu_mut()
            .read_bytes(Address::new(RAM, mte_tag_ptr(base.offset, 0x9)), &mut b)
            .is_err()
    );
    assert!(
        emu.mmu_mut()
            .read_bytes(Address::new(RAM, mte_tag_ptr(base.offset, 0x5)), &mut b)
            .is_ok()
    );

    // Unchanged metadata + 0 dirty pages + keep_active=false must not bump tlb_epoch.
    emu.mmu_mut().begin_dirty_log();
    let epoch_steady = emu.mmu().tlb_epoch();
    let _rep2 = emu.restore_dirty_from(&snap, false);
    assert_eq!(emu.mmu().tlb_epoch(), epoch_steady);
}

#[test]
fn data_tlb_epoch_ignores_mode_switches_and_tracks_real_invalidations() {
    let mut mmu = SoftMmu::new();
    let addr = Address::new(RAM, 0x2000);
    mmu.map_range(addr, PAGE_SIZE as u64, PagePerm::RW | PagePerm::INIT)
        .expect("map");
    let d0 = mmu.data_tlb_epoch();
    let t0 = mmu.tlb_epoch();
    mmu.set_mmu_mode(MmuMode(1));
    assert_ne!(mmu.tlb_epoch(), t0);
    assert_eq!(mmu.data_tlb_epoch(), d0);
    mmu.set_mmu_mode(MmuMode::USER);
    assert_eq!(mmu.data_tlb_epoch(), d0);

    // Snapshot + CoW write must advance data_tlb_epoch.
    let _snap = mmu.snapshot();
    let d1 = mmu.data_tlb_epoch();
    assert_ne!(d1, d0);
    mmu.write_bytes(addr, &[0x42]).expect("cow write");
    assert_ne!(mmu.data_tlb_epoch(), d1);
}

#[test]
fn fast_page_read_rw_respects_l1_chunk_cow_and_dirty_log() {
    let mut mmu = SoftMmu::new();
    let addr = Address::new(RAM, 0x4000);
    mmu.map_range(addr, PAGE_SIZE as u64, PagePerm::RW | PagePerm::INIT)
        .expect("map");
    // Canonical zero page is shared (`strong_count >= 2`).
    assert_eq!(
        mmu.fast_page_read_rw(RAM, 4).map(|r| r.also_writable),
        Some(false)
    );
    // Break CoW via write; now uniquely owned and writable.
    mmu.write_bytes(addr, &[0x77]).expect("write");
    assert_eq!(
        mmu.fast_page_read_rw(RAM, 4).map(|r| r.also_writable),
        Some(true)
    );
    // Taking a snapshot clones only `Arc<L1Chunk>` (inner `PageData` count stays 1); must report false!
    let snap = mmu.snapshot();
    assert_eq!(
        mmu.fast_page_read_rw(RAM, 4).map(|r| r.also_writable),
        Some(false)
    );
    drop(snap);
    assert_eq!(
        mmu.fast_page_read_rw(RAM, 4).map(|r| r.also_writable),
        Some(true)
    );
    // Active dirty log must forbid unlogged inline writes.
    mmu.begin_dirty_log();
    assert_eq!(
        mmu.fast_page_read_rw(RAM, 4).map(|r| r.also_writable),
        Some(false)
    );
    mmu.stop_dirty_log();
    assert_eq!(
        mmu.fast_page_read_rw(RAM, 4).map(|r| r.also_writable),
        Some(true)
    );
    // Code-cache mark forbids inline writes.
    mmu.mark_code_range(addr, 4).expect("mark");
    assert_eq!(
        mmu.fast_page_read_rw(RAM, 4).map(|r| r.also_writable),
        Some(false)
    );
}

#[test]
fn load_from_program_view_page_aligns_tail_for_fast_tlb_and_keeps_shared_page_perms() {
    let mut db = ProgramDb::new(ArchId::Aarch64, Endianness::Little);
    {
        let mut tx = db.begin();
        let bss = Segment::new(
            AddrRange::new(RAM, 0x49c188, 0x4a6e18).expect("range"),
            Perms::RW,
            ".data",
            None,
            true,
            Arc::<[u8]>::from([0x5au8; 8].as_slice()),
            Provenance::certain(ProvenanceKind::Loader, "test"),
        )
        .expect("seg");
        tx.add_segment(bss).expect("add");
        let rx = Segment::new(
            AddrRange::new(RAM, 0x500000, 0x500100).expect("range"),
            Perms::RX,
            ".text",
            None,
            true,
            Arc::<[u8]>::from([0x90u8; 4].as_slice()),
            Provenance::certain(ProvenanceKind::Loader, "test"),
        )
        .expect("rx");
        let rw = Segment::new(
            AddrRange::new(RAM, 0x500100, 0x500200).expect("range"),
            Perms::RW,
            ".sdata",
            None,
            true,
            Arc::<[u8]>::from([0x11u8; 4].as_slice()),
            Provenance::certain(ProvenanceKind::Loader, "test"),
        )
        .expect("rw");
        tx.add_segment(rx).expect("add rx");
        tx.add_segment(rw).expect("add rw");
        tx.commit().expect("commit");
    }
    let mut mmu = SoftMmu::new();
    mmu.load_from_program_view(&db.view()).expect("load");
    assert!(mmu.fast_page_read(RAM, 0x49c).is_some());
    assert!(mmu.fast_page_read(RAM, 0x4a6).is_some());
    // Shared page keeps exact RX vs RW separation.
    assert!(mmu.write_bytes(Address::new(RAM, 0x500000), &[0]).is_err());
    assert!(
        mmu.write_bytes(Address::new(RAM, 0x500100), &[0x22])
            .is_ok()
    );

    // A segment starting strictly inside page 0 (`0 < start < 4096`) must never map NULL (0x0).
    let mut db0 = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    {
        let mut tx = db0.begin();
        let low = Segment::new(
            AddrRange::new(RAM, 0x200, 0x300).expect("range"),
            Perms::RW,
            ".low",
            None,
            true,
            Arc::<[u8]>::from([0x33u8; 4].as_slice()),
            Provenance::certain(ProvenanceKind::Loader, "test"),
        )
        .expect("low");
        tx.add_segment(low).expect("add low");
        tx.commit().expect("commit");
    }
    let mut mmu0 = SoftMmu::new();
    mmu0.load_from_program_view(&db0.view()).expect("load0");
    let mut byte = [0u8; 1];
    assert!(mmu0.read_bytes(Address::new(RAM, 0), &mut byte).is_err());
    assert!(mmu0.read_bytes(Address::new(RAM, 0x200), &mut byte).is_ok());
    assert_eq!(byte[0], 0x33);
}

#[test]
fn fast_rep_backward_df1_movsb_and_stosb_match_single_step_oracle() {
    let run_case = |code: [u8; 2], rsi: u64, rdi: u64, rcx: u64, df: u64| {
        let build = || {
            let mut emu = Emulator::new(
                Arc::new(RepDecoder(x64_tiny_isa())),
                EmulatorConfig::default(),
            );
            emu.mmu_mut()
                .map_range(
                    Address::new(RAM, 0x1000),
                    0x4000,
                    PagePerm::RWX | PagePerm::INIT,
                )
                .expect("map");
            emu.mmu_mut()
                .write_bytes_raw(Address::new(RAM, 0x1000), &code, true)
                .expect("code");
            let seed: Vec<u8> = (0..0x3000usize)
                .map(|i| ((i * 37 + 13) & 0xff) as u8)
                .collect();
            emu.mmu_mut()
                .write_bytes_raw(Address::new(RAM, 0x2000), &seed, true)
                .expect("seed");
            emu.set_pc(Address::new(RAM, 0x1000));
            emu.set_reg("RAX", 0xef).expect("rax");
            emu.set_reg("RSI", u128::from(rsi)).expect("rsi");
            emu.set_reg("RDI", u128::from(rdi)).expect("rdi");
            emu.set_reg("RCX", u128::from(rcx)).expect("rcx");
            emu.set_reg("DF", u128::from(df)).expect("df");
            emu
        };
        let mut fast = build();
        let mut slow = build();
        assert_eq!(fast.step_insn_with_budget(rcx + 16), EmuExit::StepLimit);
        for _ in 0..=rcx {
            assert_eq!(slow.step_insn(), EmuExit::StepLimit);
        }
        assert_eq!(fast.pc(), slow.pc());
        assert_eq!(fast.icount(), slow.icount());
        assert_eq!(
            fast.get_reg("RCX").expect("c"),
            slow.get_reg("RCX").expect("c")
        );
        assert_eq!(
            fast.get_reg("RDI").expect("d"),
            slow.get_reg("RDI").expect("d")
        );
        assert_eq!(
            fast.get_reg("RSI").expect("s"),
            slow.get_reg("RSI").expect("s")
        );
        let mut bf = vec![0u8; 0x3000];
        let mut bs = vec![0u8; 0x3000];
        fast.mmu_mut()
            .read_bytes(Address::new(RAM, 0x2000), &mut bf)
            .expect("rf");
        slow.mmu_mut()
            .read_bytes(Address::new(RAM, 0x2000), &mut bs)
            .expect("rs");
        assert_eq!(bf, bs);
    };
    // Cross-page backward non-overlapping MOVSB and STOSB.
    run_case([0xf3, 0xa4], 0x3010, 0x4020, 64, 1);
    run_case([0xf3, 0xaa], 0x2000, 0x3010, 64, 1);
    // Backward non-replicating overlap (dst > src, like `bzImage` upward relocation).
    run_case([0xf3, 0xa4], 0x2020, 0x2024, 16, 1);
    // Backward self-replicating overlap (dst < src, must fall back and replicate).
    run_case([0xf3, 0xa4], 0x2024, 0x2020, 16, 1);
}

#[test]
fn bitexact_page_mut_rejects_external_strong_and_weak_handles() {
    let mut plane = AtomicShadowPlane::new(ShadowTagMode::BitExact);
    assert!(matches!(
        plane.bitexact_page_mut(3),
        BitExactPageSlot::Unallocated
    ));
    plane.store(0x3000, 1);
    assert!(matches!(
        plane.bitexact_page_mut(3),
        BitExactPageSlot::Exclusive(_)
    ));
    // External strong handle blocks exclusive access.
    let strong = plane.bitexact_page_arc(3).expect("materialized page");
    assert!(matches!(
        plane.bitexact_page_mut(3),
        BitExactPageSlot::Shared
    ));
    // Downgrading to `Weak` and dropping the strong handle must STILL block exclusive access.
    let weak = Arc::downgrade(&strong);
    drop(strong);
    assert!(matches!(
        plane.bitexact_page_mut(3),
        BitExactPageSlot::Shared
    ));
    // Once the last `Weak` is dropped, `Arc::get_mut` grants exclusive access again.
    drop(weak);
    assert!(matches!(
        plane.bitexact_page_mut(3),
        BitExactPageSlot::Exclusive(_)
    ));
}

#[test]
fn user_sanitizer_suite_tracks_pc_alignment_arith_and_cxx_eh_findings() {
    let isa = x64_tiny_isa();
    let cpu = CpuState::new(&isa);
    let dummy_dec = DecodedInst {
        addr: Address::new(RAM, 0x4010),
        len: 4,
        mnemonic: "OP".to_string(),
        operands_text: String::new(),
        ops: Vec::new(),
        delay_slot_bytes: 0,
        next_context: ContextState::ZERO,
        context_commits: Vec::new(),
    };

    let ub = UbsanChecker::new();
    assert!(!ub.checks_alignment());
    let mut eh = CxxEhBudget::new(2, 2, 1);
    eh.enter_throw(0x4000).expect("throw 1");
    let mut suite = UserSanitizerSuite {
        tsan: Some(Tsan4B::new()),
        ubsan: Some(ub),
        cxx_eh: Some(eh),
        active_tid: 1,
    };
    assert!(suite.is_active());

    // `on_insn_start` sets the tracked PC (no longer hardcoded 0); default skips misalignment.
    suite.on_insn_start(Address::new(RAM, 0x4010), &dummy_dec, &cpu);
    suite.on_mem_read(Address::new(RAM, 0), 4);
    suite.on_mem_read(Address::new(RAM, 0x2002), 4);
    assert!(
        suite
            .all_findings()
            .iter()
            .any(|f| f.pc == 0x4010 && f.aux == UbKind::NullDeref as u32)
    );
    assert!(
        !suite
            .all_findings()
            .iter()
            .any(|f| f.aux == UbKind::MisalignedAccess as u32)
    );

    // Enabling alignment checking reports misaligned accesses at the tracked PC.
    suite.ubsan.as_mut().expect("ub").set_check_alignment(true);
    suite.on_insn_start(Address::new(RAM, 0x4014), &dummy_dec, &cpu);
    suite.on_mem_write(Address::new(RAM, 0x2002), 4);

    // `TSan4B` records the tracked PC on a concurrent race.
    suite.active_tid = 2;
    suite.on_insn_start(Address::new(RAM, 0x4018), &dummy_dec, &cpu);
    suite.on_mem_write(Address::new(RAM, 0x2002), 4);

    // `on_arith` checks div-by-zero, `INT_MIN / -1`, and OOB shifts (not wrapping `IntAdd`).
    suite.on_arith(Address::new(RAM, 0x4020), PcodeOp::IntDiv, 10, 0, 4);
    suite.on_arith(
        Address::new(RAM, 0x4024),
        PcodeOp::IntSDiv,
        i32::MIN as u32 as u64,
        u32::MAX as u64,
        4,
    );
    suite.on_arith(Address::new(RAM, 0x4028), PcodeOp::IntLeft, 1, 32, 4);
    suite.on_arith(
        Address::new(RAM, 0x402c),
        PcodeOp::IntAdd,
        i32::MAX as u64,
        1,
        4,
    );

    // `CxxEhBudget::step_unwind` overflow in `on_pcode_op` is retained and exposed in `all_findings`.
    let call_op = op(PcodeOp::Call, None, vec![vn(RAM, 0x5000, 8)], None);
    suite.on_pcode_op(Address::new(RAM, 0x4030), &call_op, None); // step 1/1 ok
    suite.on_pcode_op(Address::new(RAM, 0x4034), &call_op, None); // exceeds max_steps=1

    let findings = suite.all_findings();
    assert!(
        findings
            .iter()
            .any(|f| f.pc == 0x4014 && f.aux == UbKind::MisalignedAccess as u32)
    );
    assert!(
        findings
            .iter()
            .any(|f| f.kind == UserSanitizerKind::DataRace && f.pc == 0x4018)
    );
    assert!(
        findings
            .iter()
            .any(|f| f.pc == 0x4020 && f.aux == UbKind::DivByZero as u32)
    );
    assert!(
        findings
            .iter()
            .any(|f| f.pc == 0x4024 && f.aux == UbKind::SignedDivOverflow as u32)
    );
    assert!(
        findings
            .iter()
            .any(|f| f.pc == 0x4028 && f.aux == UbKind::ShiftOutOfBounds as u32)
    );
    assert!(!findings.iter().any(|f| {
        f.kind == UserSanitizerKind::UndefinedBehavior && f.aux == UbKind::SignedAddOverflow as u32
    }));
    assert!(findings.iter().any(|f| {
        f.kind == UserSanitizerKind::CxxEhBudgetExceeded && f.pc == 0x4034 && f.aux == 3
    }));

    // Empty suite reports inactive so Tier-0 keeps fast paths.
    assert!(!UserSanitizerSuite::default().is_active());
}

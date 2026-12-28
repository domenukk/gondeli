//! Unit tests covering Wave 0 metadata, `pcode_opt`, `tiering`, `tier1_x86` execution semantics,
//! `runtime::JitCodeCache` (W^X, chaining, breakpoints, SMC, flush, CPT64, `HostPcMap`), and
//! `wasm_jit` `.wasm` emission (validated independently of `gndli-emu` internals).

use gndli_core::{
    AddrRange, Address, AddressSpaceId, AddressSpaceKind, ArchId, BlockId, Endianness, Varnode,
};
use gndli_lift::{BasicBlock, LiftedInst};
use gndli_sleigh::{
    ContextState, DecodedInst, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap, SpaceDef,
};

use crate::{
    CRATE_NAME, DIRECT_DEPS, ExecTier, JitConfig, LAYER, OptInstKind, OptOptions, TierController,
    TierPolicy, check_no_rwx, crate_version, eval_const_alu, optimize_block,
};

pub(crate) const CONST_SP: AddressSpaceId = AddressSpaceId(0);
pub(crate) const RAM_SP: AddressSpaceId = AddressSpaceId(1);
pub(crate) const REG_SP: AddressSpaceId = AddressSpaceId(2);
pub(crate) const UNIQ_SP: AddressSpaceId = AddressSpaceId(3);
pub(crate) const CSR_SP: AddressSpaceId = AddressSpaceId(4);

pub(crate) fn synthetic_isa() -> IsaInfo {
    IsaInfo {
        language_id: "synth:LE:64:default".to_string(),
        arch: ArchId::X86_64,
        endian: Endianness::Little,
        addr_bits: 64,
        spaces: vec![
            SpaceDef {
                id: CONST_SP,
                name: "const".to_string(),
                kind: AddressSpaceKind::Constant,
                addr_bytes: 8,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: RAM_SP,
                name: "ram".to_string(),
                kind: AddressSpaceKind::Ram,
                addr_bytes: 8,
                wordsize: 1,
                is_default: true,
                big_endian: false,
            },
            SpaceDef {
                id: REG_SP,
                name: "register".to_string(),
                kind: AddressSpaceKind::Register,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: UNIQ_SP,
                name: "unique".to_string(),
                kind: AddressSpaceKind::Unique,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: CSR_SP,
                name: "csreg".to_string(),
                kind: AddressSpaceKind::Other,
                addr_bytes: 4,
                wordsize: 8,
                is_default: false,
                big_endian: false,
            },
        ],
        default_space: RAM_SP,
        const_space: CONST_SP,
        register_space: REG_SP,
        unique_space: UNIQ_SP,
        registers: RegisterMap::new(
            REG_SP,
            vec![
                RegisterDef {
                    name: "R0".to_string(),
                    offset: 0,
                    size: 8,
                },
                RegisterDef {
                    name: "R1".to_string(),
                    offset: 8,
                    size: 8,
                },
                RegisterDef {
                    name: "R2".to_string(),
                    offset: 16,
                    size: 8,
                },
                RegisterDef {
                    name: "CF".to_string(),
                    offset: 64,
                    size: 1,
                },
                RegisterDef {
                    name: "ZF".to_string(),
                    offset: 65,
                    size: 1,
                },
                RegisterDef {
                    name: "RIP".to_string(),
                    offset: 128,
                    size: 8,
                },
            ],
        ),
        context_fields: Vec::new(),
        user_ops: vec!["syscall".to_string()],
        program_counter: Some("RIP".to_string()),
        stack_pointer: None,
        default_context: ContextState::ZERO,
        noflow_mask: ContextState::ZERO,
        max_inst_len: 15,
        unique_base: 0,
        unique_mask: 0,
    }
}

pub(crate) fn c_vn(val: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST_SP,
        offset: val,
        size,
    }
}

pub(crate) fn r_vn(off: u64, size: u32) -> Varnode {
    Varnode {
        space: REG_SP,
        offset: off,
        size,
    }
}

pub(crate) fn u_vn(off: u64, size: u32) -> Varnode {
    Varnode {
        space: UNIQ_SP,
        offset: off,
        size,
    }
}

#[cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]
pub(crate) fn ram_vn(off: u64) -> Varnode {
    Varnode {
        space: RAM_SP,
        offset: off,
        size: 8,
    }
}

pub(crate) fn p_op(op: PcodeOp, out: Option<Varnode>, inputs: Vec<Varnode>) -> PcodeInst {
    PcodeInst {
        op,
        output: out,
        inputs,
        target_space: None,
        user_op: None,
    }
}

pub(crate) fn make_inst(pc: u64, len: u8, ops: Vec<PcodeInst>) -> LiftedInst {
    let raw = vec![0x90u8; usize::from(len)];
    let dec = DecodedInst {
        addr: Address {
            space: RAM_SP,
            offset: pc,
        },
        len,
        mnemonic: "op".to_string(),
        operands_text: String::new(),
        ops,
        delay_slot_bytes: 0,
        next_context: ContextState::ZERO,
        context_commits: Vec::new(),
    };
    LiftedInst::from_decoded([0u8; 32], ContextState::ZERO, &raw, dec).expect("valid inst")
}

pub(crate) fn make_block(insts: Vec<LiftedInst>) -> BasicBlock {
    let start = insts[0].decoded.addr.offset;
    let end = insts
        .last()
        .expect("non-empty")
        .decoded
        .fallthrough_addr()
        .offset;
    BasicBlock {
        id: BlockId(start),
        range: AddrRange {
            space: RAM_SP,
            start,
            end,
        },
        insts,
        edges: Vec::new(),
    }
}

#[test]
fn smoke_metadata_gndli_jit() {
    assert_eq!(CRATE_NAME, "gndli-jit");
    assert_eq!(LAYER, 3);
    assert!(!crate_version().is_empty());
    assert_eq!(DIRECT_DEPS.len(), 4);
    assert!(check_no_rwx().is_empty());
}

#[test]
fn pcode_opt_const_fold_and_dse_respects_fault_boundary() {
    let isa = synthetic_isa();
    // Inst 0: u0 = 3 + 4; u1 = u0 * 2; R0 = u1; CF = 1 (dead because inst 2 overwrites CF with no fault)
    let i0 = make_inst(
        0x1000,
        4,
        vec![
            p_op(
                PcodeOp::IntAdd,
                Some(u_vn(0x10000, 8)),
                vec![c_vn(3, 8), c_vn(4, 8)],
            ),
            p_op(
                PcodeOp::IntMult,
                Some(u_vn(0x10008, 8)),
                vec![u_vn(0x10000, 8), c_vn(2, 8)],
            ),
            p_op(PcodeOp::Copy, Some(r_vn(0, 8)), vec![u_vn(0x10008, 8)]),
            p_op(PcodeOp::Copy, Some(r_vn(64, 1)), vec![c_vn(1, 1)]),
        ],
    );
    // Inst 1: CF = 0 (overwrites CF from inst 0)
    let i1 = make_inst(
        0x1004,
        4,
        vec![p_op(PcodeOp::Copy, Some(r_vn(64, 1)), vec![c_vn(0, 1)])],
    );
    let blk = make_block(vec![i0, i1]);
    let opt = optimize_block(&blk, &isa, OptOptions::default()).expect("optimized");
    assert_eq!(opt.min_unique_bytes, 16);
    assert!(opt.opt_op_count < opt.raw_op_count);
    let OptInstKind::Ops { ops: ops0, .. } = &opt.insts[0].kind else {
        panic!("expected ops");
    };
    // Both unique ops and dead CF write are eliminated, leaving only `R0 = Copy(14)`.
    assert_eq!(ops0.len(), 1);
    assert_eq!(
        eval_const_alu(PcodeOp::IntAdd, 8, 3, 8, Some((4, 8))),
        Some(7)
    );

    // Now place a faulting Load between CF = 1 and CF = 0: CF = 1 MUST survive!
    let j0 = make_inst(
        0x2000,
        4,
        vec![p_op(PcodeOp::Copy, Some(r_vn(64, 1)), vec![c_vn(1, 1)])],
    );
    let j1 = make_inst(
        0x2004,
        4,
        vec![PcodeInst {
            op: PcodeOp::Load,
            output: Some(r_vn(8, 8)),
            inputs: vec![c_vn(1, 4), r_vn(0, 8)],
            target_space: Some(RAM_SP),
            user_op: None,
        }],
    );
    let j2 = make_inst(
        0x2008,
        4,
        vec![p_op(PcodeOp::Copy, Some(r_vn(64, 1)), vec![c_vn(0, 1)])],
    );
    let blk2 = make_block(vec![j0, j1, j2]);
    let opt2 = optimize_block(&blk2, &isa, OptOptions::default()).expect("optimized");
    let OptInstKind::Ops { ops: j0_ops, .. } = &opt2.insts[0].kind else {
        panic!("expected ops");
    };
    assert_eq!(
        j0_ops.len(),
        1,
        "CF write before faulting Load must remain live"
    );
}

#[test]
fn pcode_opt_collects_undo_slots_and_bails_on_pc_read() {
    let isa = synthetic_isa();
    // push-like: R1 = R1 - 8; *[ram]R1 = R0
    let push = make_inst(
        0x3000,
        1,
        vec![
            p_op(
                PcodeOp::IntSub,
                Some(r_vn(8, 8)),
                vec![r_vn(8, 8), c_vn(8, 8)],
            ),
            PcodeInst {
                op: PcodeOp::Store,
                output: None,
                inputs: vec![c_vn(1, 4), r_vn(8, 8), r_vn(0, 8)],
                target_space: Some(RAM_SP),
                user_op: None,
            },
        ],
    );
    let opt = optimize_block(&make_block(vec![push]), &isa, OptOptions::default()).expect("opt");
    let OptInstKind::Ops {
        undo_slots,
        has_store,
        ..
    } = &opt.insts[0].kind
    else {
        panic!("expected ops");
    };
    assert!(*has_store);
    assert_eq!(undo_slots.len(), 1);
    assert_eq!(undo_slots[0].reg_offset, 8);
    assert_eq!(undo_slots[0].size, 8);

    // Direct read of RIP bails out cleanly.
    let pc_rd = make_inst(
        0x3001,
        4,
        vec![p_op(PcodeOp::Copy, Some(r_vn(0, 8)), vec![r_vn(128, 8)])],
    );
    let opt_pc =
        optimize_block(&make_block(vec![pc_rd]), &isa, OptOptions::default()).expect("opt");
    assert!(!opt_pc.has_compilable_prefix);
}

#[test]
fn tier_controller_deterministic_and_adaptive() {
    let cfg = JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: 4,
            t2_threshold: 16,
        },
        deterministic: true,
        ..JitConfig::default()
    };
    let mut ctrl = TierController::new();
    assert_eq!(
        ctrl.target_tier(&cfg, 3, ExecTier::Tier0, 10, true, true).0,
        ExecTier::Tier0
    );
    assert_eq!(
        ctrl.target_tier(&cfg, 4, ExecTier::Tier0, 10, true, true).0,
        ExecTier::Tier1
    );
    assert_eq!(
        ctrl.target_tier(&cfg, 16, ExecTier::Tier1, 10, true, true)
            .0,
        ExecTier::Tier2
    );

    let acfg = JitConfig {
        policy: TierPolicy::Adaptive {
            t1_warmup: 2,
            t2_min_hits: 5,
        },
        deterministic: false,
        ..JitConfig::default()
    };
    let (tier, sample) = ctrl.target_tier(&acfg, 5, ExecTier::Tier1, 32, true, true);
    assert!(matches!(tier, ExecTier::Tier1 | ExecTier::Tier2));
    if let Some(s) = sample {
        ctrl.record_sample(s, 100);
    }
    ctrl.reset();
}

#[cfg(feature = "cit-runtime")]
#[test]
fn wasm_jit_emits_valid_deterministic_wasm() {
    let isa = synthetic_isa();
    let i0 = make_inst(
        0x4000,
        4,
        vec![
            p_op(
                PcodeOp::IntAdd,
                Some(r_vn(16, 8)),
                vec![r_vn(0, 8), r_vn(8, 8)],
            ),
            p_op(
                PcodeOp::IntCarry,
                Some(r_vn(64, 1)),
                vec![r_vn(0, 8), r_vn(8, 8)],
            ),
            p_op(
                PcodeOp::IntSRight,
                Some(r_vn(0, 8)),
                vec![r_vn(0, 8), c_vn(70, 1)],
            ),
        ],
    );
    let blk = make_block(vec![i0]);
    let m1 = crate::compile_block_to_wasm(&blk, &isa).expect("wasm compile 1");
    let m2 = crate::compile_block_to_wasm(&blk, &isa).expect("wasm compile 2");
    assert!(m1.wasm_bytes.starts_with(b"\0asm\x01\x00\x00\x00"));
    assert_eq!(m1.wasm_bytes, m2.wasm_bytes);
    assert_eq!(m1.helpers.len(), 3);
    assert_eq!(m1.exports.len(), 1);
    assert_eq!(m1.exports[0].name, "run");

    // Print base/hex only when testing interactively; validate via `wasmtime`/`node` when present.
    if let Ok(path) = std::env::var("GNDLI_DUMP_TEST_WASM") {
        std::fs::write(&path, &m1.wasm_bytes).expect("write test wasm");
    }
}

#[test]
fn inline_byte_set_and_intra_branch_div_undo_slots() {
    let mut set = crate::byte_set::InlineByteSet::default();
    set.insert(0);
    set.insert(511);
    set.insert(8208);
    set.insert(8400);
    set.insert(16392);
    assert!(set.contains(0) && set.contains(511) && set.contains(8208) && set.contains(16392));
    assert!(!set.contains(1) && !set.contains(8192) && !set.contains(16393));
    set.remove(8208);
    set.remove(16392);
    assert!(!set.contains(8208) && !set.contains(16392) && set.contains(8400));
    set.clear();
    assert!(!set.contains(0) && !set.contains(8400));

    // RISC-V `div`-like conditional reg write before `IntSDiv` must collect undo slot `R0`.
    let ops = vec![
        crate::OptOp::CBranch {
            target: crate::BranchTarget::IntraOp(3),
            cond: crate::OptOperand::Reg { offset: 8, size: 8 },
        },
        crate::OptOp::Alu {
            op: PcodeOp::Copy,
            dst: crate::OptDest::Reg { offset: 0, size: 8 },
            lhs: crate::OptOperand::Const {
                value: u64::MAX,
                size: 8,
            },
            rhs: None,
        },
        crate::OptOp::Branch {
            target: crate::BranchTarget::IntraOp(4),
        },
        crate::OptOp::DivRem {
            op: PcodeOp::IntSDiv,
            dst: crate::OptDest::Reg { offset: 0, size: 8 },
            lhs: crate::OptOperand::Reg {
                offset: 16,
                size: 8,
            },
            rhs: crate::OptOperand::Reg { offset: 8, size: 8 },
        },
    ];
    let mut min_regs = 0usize;
    let undo = crate::pcode_passes::collect_undo_slots(&ops, true, &mut min_regs)
        .expect("collect undo slots");
    assert_eq!(
        undo,
        vec![crate::UndoSlot {
            reg_offset: 0,
            size: 8
        }]
    );
}

#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
#[test]
fn cache_slab_stride_alignment_and_batched_pc_map_lookup() {
    use cit::{SlabPoolClass, TrapSiteRecord};
    let cfg = JitConfig {
        enable_host_pc_map: true,
        ..JitConfig::default()
    };
    let mut cache = crate::JitCodeCache::new(&cfg, None).expect("new cache");
    if let Some(info) = cache.arena().window_info() {
        // On 4 KiB host pages, 256 KiB trims to 248 KiB (256 KiB stride -> 128 slabs in 32 MiB)
        // instead of wasting 50% in a 512 KiB stride (64 slabs).
        if info.slab_capacity == 248 * 1024 {
            assert_eq!(info.max_slabs, 128);
        }
    }
    let mut stats = crate::JitStats::default();
    let (slot, ()) = cache
        .alloc_slot(
            16,
            ExecTier::Tier1,
            SlabPoolClass::Cold,
            &mut stats,
            |dst, _| {
                dst.fill(0x90);
                Ok(())
            },
        )
        .expect("alloc slot");
    let rx = slot.as_ptr().addr();
    let key = crate::BlockKey::new(0x1000, ContextState::default(), &[7u8; 32]);
    let spec = crate::InsertBlockSpec {
        key,
        tier: ExecTier::Tier1,
        byte_len: 4,
        insn_count: 1,
        pcode_ops: 1,
        min_regs_bytes: 0,
        min_unique_bytes: 0,
        slot,
        trap_sites: vec![TrapSiteRecord {
            native_end_off: 16,
            guest_pc: 0x1000,
            pcode_sub_idx: 0,
            insns_retired_in_passage: 0,
            live_reg_flush_id: 0,
        }],
        hook_site: None,
        chain_exits: Vec::new(),
        extra_ranges: Vec::new(),
    };
    let promoted = cache.insert_block(spec, &mut stats).expect("insert");
    assert!(!promoted);
    let rec = cache.lookup_host_pc(rx).expect("batched lookup flushes");
    assert_eq!(rec.guest_pc, 0x1000);
    let inv = cache
        .invalidate_range(0x1000, 4, &mut stats)
        .expect("invalidate");
    assert_eq!(inv, 1);
    assert!(cache.lookup_host_pc(rx).is_none());
}

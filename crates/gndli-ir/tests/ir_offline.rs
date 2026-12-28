//! Offline unit and integration tests for `gndli-ir` lowering, verifier, SSA, dom, and stack.

use std::collections::BTreeMap;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, AddressSpaceKind, ArchId, DEFAULT_RAM_SPACE, Endianness,
    ProgramDb, Provenance, ProvenanceKind, Varnode,
};
use gndli_ir::{
    BinaryOp, BlockId, CastKind, DomTree, EffectOp, IrError, MidBlock, MidFunc, OptConfig, PhiNode,
    PureExpr, Terminator, ValueInfo, ValueOrigin, build_mid_func_with_info, construct_ssa,
    lower_function_with_info, promote_stack_slots,
};
use gndli_lift::{BasicBlock, CfgEdge, CfgEdgeKind, LiftKey, LiftedFunction, LiftedInst};
use gndli_sleigh::{
    CallingConvSpec, CompilerSpec, ContextState, DecodedInst, IsaInfo, ParamEntry, PcodeInst,
    PcodeOp, RegisterDef, RegisterMap, SpaceDef, StackPointerSpec, StorageLocation, UserOpId,
};

const RAM: AddressSpaceId = DEFAULT_RAM_SPACE;
const REG: AddressSpaceId = AddressSpaceId(1);
const CONST: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);
const CSREG: AddressSpaceId = AddressSpaceId(4);

fn make_isa(arch: ArchId) -> (IsaInfo, CompilerSpec) {
    let regs = match arch {
        ArchId::Riscv64 => vec![
            RegisterDef {
                name: "zero".into(),
                offset: 0,
                size: 8,
            },
            RegisterDef {
                name: "sp".into(),
                offset: 16,
                size: 8,
            },
            RegisterDef {
                name: "a0".into(),
                offset: 80,
                size: 8,
            },
            RegisterDef {
                name: "a1".into(),
                offset: 88,
                size: 8,
            },
        ],
        ArchId::Aarch64 => vec![
            RegisterDef {
                name: "x0".into(),
                offset: 0,
                size: 8,
            },
            RegisterDef {
                name: "w0".into(),
                offset: 0,
                size: 4,
            },
            RegisterDef {
                name: "x1".into(),
                offset: 8,
                size: 8,
            },
            RegisterDef {
                name: "sp".into(),
                offset: 248,
                size: 8,
            },
            RegisterDef {
                name: "xzr".into(),
                offset: 256,
                size: 8,
            },
            RegisterDef {
                name: "wzr".into(),
                offset: 256,
                size: 4,
            },
        ],
        _ => vec![
            RegisterDef {
                name: "RAX".into(),
                offset: 0,
                size: 8,
            },
            RegisterDef {
                name: "EAX".into(),
                offset: 0,
                size: 4,
            },
            RegisterDef {
                name: "AX".into(),
                offset: 0,
                size: 2,
            },
            RegisterDef {
                name: "AL".into(),
                offset: 0,
                size: 1,
            },
            RegisterDef {
                name: "AH".into(),
                offset: 1,
                size: 1,
            },
            RegisterDef {
                name: "RBX".into(),
                offset: 8,
                size: 8,
            },
            RegisterDef {
                name: "RCX".into(),
                offset: 16,
                size: 8,
            },
            RegisterDef {
                name: "RDX".into(),
                offset: 24,
                size: 8,
            },
            RegisterDef {
                name: "RSP".into(),
                offset: 32,
                size: 8,
            },
            RegisterDef {
                name: "RBP".into(),
                offset: 40,
                size: 8,
            },
            RegisterDef {
                name: "RSI".into(),
                offset: 48,
                size: 8,
            },
            RegisterDef {
                name: "RDI".into(),
                offset: 56,
                size: 8,
            },
            RegisterDef {
                name: "CF".into(),
                offset: 0x200,
                size: 1,
            },
            RegisterDef {
                name: "PF".into(),
                offset: 0x202,
                size: 1,
            },
            RegisterDef {
                name: "ZF".into(),
                offset: 0x206,
                size: 1,
            },
            RegisterDef {
                name: "SF".into(),
                offset: 0x207,
                size: 1,
            },
            RegisterDef {
                name: "OF".into(),
                offset: 0x20b,
                size: 1,
            },
        ],
    };
    let info = IsaInfo {
        language_id: format!("{arch:?}:LE:64"),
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
                is_default: true,
                big_endian: false,
            },
            SpaceDef {
                id: REG,
                name: "register".into(),
                kind: AddressSpaceKind::Register,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: CONST,
                name: "const".into(),
                kind: AddressSpaceKind::Constant,
                addr_bytes: 8,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: UNIQUE,
                name: "unique".into(),
                kind: AddressSpaceKind::Unique,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: CSREG,
                name: "csreg".into(),
                kind: AddressSpaceKind::Other,
                addr_bytes: 2,
                wordsize: 8,
                is_default: false,
                big_endian: false,
            },
        ],
        default_space: RAM,
        const_space: CONST,
        register_space: REG,
        unique_space: UNIQUE,
        registers: RegisterMap::new(REG, regs),
        context_fields: Vec::new(),
        user_ops: vec!["trap".into(), "rdtsc".into()],
        program_counter: None,
        stack_pointer: Some(if arch == ArchId::X86_64 { "RSP" } else { "sp" }.into()),
        default_context: ContextState::ZERO,
        noflow_mask: ContextState::ZERO,
        max_inst_len: 15,
        unique_base: 0,
        unique_mask: 0,
    };
    let (sp_name, p0, p1, r0, extrapop) = match arch {
        ArchId::Riscv64 => ("sp", "a0", "a1", "a0", 0),
        ArchId::Aarch64 => ("sp", "x0", "x1", "x0", 0),
        _ => ("RSP", "RDI", "RSI", "RAX", 8),
    };
    let cc = CallingConvSpec {
        name: "default".into(),
        is_default: true,
        stack_pointer: Some(sp_name.into()),
        stack_shift: extrapop,
        stack_align: Some(16),
        extrapop: Some(extrapop),
        return_address: Vec::new(),
        params: vec![
            ParamEntry {
                min_size: 1,
                max_size: 8,
                align: None,
                metatype: None,
                location: StorageLocation::Register { name: p0.into() },
                group_id: None,
            },
            ParamEntry {
                min_size: 1,
                max_size: 8,
                align: None,
                metatype: None,
                location: StorageLocation::Register { name: p1.into() },
                group_id: None,
            },
        ],
        returns: vec![ParamEntry {
            min_size: 1,
            max_size: 8,
            align: None,
            metatype: None,
            location: StorageLocation::Register { name: r0.into() },
            group_id: None,
        }],
        killed_by_call: Vec::new(),
        unaffected: Vec::new(),
    };
    let mut prototypes = BTreeMap::new();
    prototypes.insert("default".into(), cc.clone());
    let cspec = CompilerSpec {
        stack_pointer: Some(StackPointerSpec {
            register: sp_name.into(),
            space: "ram".into(),
            growth_positive: false,
        }),
        return_address: Vec::new(),
        default_proto: Some(cc),
        prototypes,
        call_fixups: Vec::new(),
        call_other_fixups: Vec::new(),
    };
    (info, cspec)
}

fn vn(space: AddressSpaceId, offset: u64, size: u32) -> Varnode {
    Varnode {
        space,
        offset,
        size,
    }
}

fn inst(off: u64, len: u8, ops: Vec<PcodeInst>) -> LiftedInst {
    let addr = Address::new(RAM, off);
    LiftedInst {
        key: LiftKey {
            spec_digest: [0; 32],
            addr,
            context: ContextState::ZERO,
            bytes_len: len,
            bytes_hash: [0; 32],
        },
        decoded: DecodedInst {
            addr,
            len,
            mnemonic: "op".into(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ContextState::ZERO,
            context_commits: Vec::new(),
        },
    }
}

fn pop(op: PcodeOp, output: Option<Varnode>, inputs: Vec<Varnode>) -> PcodeInst {
    PcodeInst {
        op,
        output,
        inputs,
        target_space: None,
        user_op: None,
    }
}

fn make_lifted(entry_off: u64, bbs: Vec<BasicBlock>) -> LiftedFunction {
    let mut blocks = BTreeMap::new();
    for b in bbs {
        blocks.insert((b.range.start_addr(), ContextState::ZERO), b);
    }
    LiftedFunction {
        entry: Address::new(RAM, entry_off),
        entry_context: ContextState::ZERO,
        blocks,
        diagnostics: Vec::new(),
    }
}

#[test]
fn lower_subregister_and_zero_reg_and_wordsize() {
    let (info, cspec) = make_isa(ArchId::X86_64);
    let db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let view = db.view();
    let rdi = info.registers.varnode_by_name("RDI").unwrap();
    let rax = info.registers.varnode_by_name("RAX").unwrap();
    let ah = info.registers.varnode_by_name("AH").unwrap();
    let al = info.registers.varnode_by_name("AL").unwrap();

    // RAX = RDI; AH = AL; return RAX
    let bb = BasicBlock {
        id: BlockId(0),
        range: AddrRange::new(RAM, 0x1000, 0x1004).unwrap(),
        insts: vec![inst(
            0x1000,
            4,
            vec![
                pop(PcodeOp::Copy, Some(rax), vec![rdi]),
                pop(PcodeOp::Copy, Some(ah), vec![al]),
                pop(PcodeOp::Return, None, vec![vn(CONST, 0, 8)]),
            ],
        )],
        edges: vec![CfgEdge {
            kind: CfgEdgeKind::Return,
            target: None,
            target_context: None,
        }],
    };
    let lifted = make_lifted(0x1000, vec![bb]);
    let mid = lower_function_with_info(&lifted, &info, Some(&cspec), &view).unwrap();
    mid.verify().unwrap();
    // Should contain Extract(0, 8, ..) and Insert(8, 64, ..).
    let has_extract = mid.exprs.iter().any(|e| {
        matches!(
            e,
            PureExpr::Extract {
                low_bit: 0,
                bits: 8,
                ..
            }
        )
    });
    let has_insert = mid.exprs.iter().any(|e| {
        matches!(
            e,
            PureExpr::Insert {
                low_bit: 8,
                bits: 64,
                ..
            }
        )
    });
    assert!(has_extract && has_insert, "expected subreg Extract/Insert");

    // RISC-V zero register read = 0, write discarded, and csreg wordsize=8 scaling.
    let (rv_info, rv_cspec) = make_isa(ArchId::Riscv64);
    let zero = rv_info.registers.varnode_by_name("zero").unwrap();
    let a0 = rv_info.registers.varnode_by_name("a0").unwrap();
    let a1 = rv_info.registers.varnode_by_name("a1").unwrap();
    let rv_bb = BasicBlock {
        id: BlockId(0),
        range: AddrRange::new(RAM, 0x2000, 0x2004).unwrap(),
        insts: vec![inst(
            0x2000,
            4,
            vec![
                pop(PcodeOp::IntAdd, Some(zero), vec![a1, vn(CONST, 99, 8)]),
                pop(PcodeOp::IntAdd, Some(a0), vec![zero, vn(CONST, 7, 8)]),
                PcodeInst {
                    op: PcodeOp::Load,
                    output: Some(a1),
                    inputs: vec![vn(CONST, u64::from(CSREG.0), 4), vn(CONST, 3, 2)],
                    target_space: Some(CSREG),
                    user_op: None,
                },
                pop(PcodeOp::Return, None, vec![vn(CONST, 0, 8)]),
            ],
        )],
        edges: vec![CfgEdge {
            kind: CfgEdgeKind::Return,
            target: None,
            target_context: None,
        }],
    };
    let rv_mid = lower_function_with_info(
        &make_lifted(0x2000, vec![rv_bb]),
        &rv_info,
        Some(&rv_cspec),
        &view,
    )
    .unwrap();
    rv_mid.verify().unwrap();
    // csreg offset 3 * wordsize 8 = 24.
    let has_scaled = rv_mid.effects.iter().any(|e| match e {
        EffectOp::Load {
            space,
            addr,
            volatile,
            ..
        } if *space == CSREG => {
            *volatile
                && matches!(
                    rv_mid.exprs[addr.index()],
                    PureExpr::Const { value: 24, .. }
                )
        }
        _ => false,
    });
    assert!(
        has_scaled,
        "csreg load must be scaled by wordsize 8 and marked volatile"
    );
    // No write to `zero` register.
    assert!(
        !rv_mid.values.iter().any(|v| v.source == Some(zero)),
        "RISC-V zero must never be materialized as a value"
    );
}

#[test]
fn lower_intra_instruction_rep_and_cmov_branches() {
    let (info, cspec) = make_isa(ArchId::X86_64);
    let db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let view = db.view();
    let rcx = info.registers.varnode_by_name("RCX").unwrap();
    let rax = info.registers.varnode_by_name("RAX").unwrap();
    let rdi = info.registers.varnode_by_name("RDI").unwrap();
    let zf = info.registers.varnode_by_name("ZF").unwrap();
    let u0 = vn(UNIQUE, 0x100, 1);

    // 1. cmovcc using code-space inst_next skip (addr 0x1000, len 3 -> inst_next 0x1003).
    let cmov = inst(
        0x1000,
        3,
        vec![
            pop(PcodeOp::BoolNegate, Some(u0), vec![zf]),
            pop(PcodeOp::CBranch, None, vec![vn(RAM, 0x1003, 8), u0]),
            pop(PcodeOp::Copy, Some(rax), vec![rdi]),
        ],
    );
    // 2. rep loop using code-space inst_next & inst_start (addr 0x1003, len 2).
    let rep = inst(
        0x1003,
        2,
        vec![
            pop(PcodeOp::IntEqual, Some(u0), vec![rcx, vn(CONST, 0, 8)]),
            pop(PcodeOp::CBranch, None, vec![vn(RAM, 0x1005, 8), u0]),
            pop(PcodeOp::IntSub, Some(rcx), vec![rcx, vn(CONST, 1, 8)]),
            pop(PcodeOp::IntAdd, Some(rax), vec![rax, vn(CONST, 1, 8)]),
            pop(PcodeOp::Branch, None, vec![vn(RAM, 0x1003, 8)]),
        ],
    );
    // 3. relative Constant-space CBranch (+2 skips assignment).
    let rel = inst(
        0x1005,
        2,
        vec![
            pop(PcodeOp::CBranch, None, vec![vn(CONST, 2, 4), zf]),
            pop(PcodeOp::IntAdd, Some(rax), vec![rax, vn(CONST, 5, 8)]),
            pop(PcodeOp::Return, None, vec![vn(CONST, 0, 8)]),
        ],
    );
    let bb = BasicBlock {
        id: BlockId(1),
        range: AddrRange::new(RAM, 0x1000, 0x1007).unwrap(),
        insts: vec![cmov, rep, rel],
        edges: vec![CfgEdge {
            kind: CfgEdgeKind::Return,
            target: None,
            target_context: None,
        }],
    };
    let mid = lower_function_with_info(&make_lifted(0x1000, vec![bb]), &info, Some(&cspec), &view)
        .unwrap();
    mid.verify().unwrap();
    assert!(
        mid.blocks.len() >= 5,
        "expected expanded intra-instruction sub-blocks"
    );
    let dom = DomTree::compute(&mid);
    assert!(
        !dom.natural_loops().is_empty(),
        "rep loop must produce a natural loop"
    );
}

#[test]
fn verifier_catches_deliberate_bugs() {
    let (info, cspec) = make_isa(ArchId::X86_64);
    let db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let view = db.view();
    let rax = info.registers.varnode_by_name("RAX").unwrap();
    let rdi = info.registers.varnode_by_name("RDI").unwrap();
    let bb = BasicBlock {
        id: BlockId(0),
        range: AddrRange::new(RAM, 0x1000, 0x1002).unwrap(),
        insts: vec![inst(
            0x1000,
            2,
            vec![
                pop(PcodeOp::IntAdd, Some(rax), vec![rdi, vn(CONST, 1, 8)]),
                pop(PcodeOp::Return, None, vec![vn(CONST, 0, 8)]),
            ],
        )],
        edges: vec![CfgEdge {
            kind: CfgEdgeKind::Return,
            target: None,
            target_context: None,
        }],
    };
    let valid =
        lower_function_with_info(&make_lifted(0x1000, vec![bb]), &info, Some(&cspec), &view)
            .unwrap();
    valid.verify().unwrap();

    // 1. Missing entry block.
    let mut bad_entry = valid.clone();
    bad_entry.entry = BlockId(999);
    assert!(matches!(
        bad_entry.verify(),
        Err(IrError::MissingEntryBlock(_))
    ));

    // 2. Duplicate SSA value definition.
    let mut bad_dup = valid.clone();
    let first_dst = bad_dup
        .effects
        .iter()
        .find_map(|e| match e {
            EffectOp::Assign { dst, .. } => Some(*dst),
            _ => None,
        })
        .unwrap();
    let c = bad_dup.const_expr(64, 42);
    let eid = bad_dup.alloc_effect(
        EffectOp::Assign {
            dst: first_dst,
            expr: c,
        },
        None,
    );
    bad_dup
        .blocks
        .get_mut(&BlockId(0))
        .unwrap()
        .effects
        .push(eid);
    assert!(matches!(
        bad_dup.verify(),
        Err(IrError::MultipleValueDefinitions { .. })
    ));

    // 3. Use-before-def dominance violation in same block.
    let mut bad_dom = valid.clone();
    let v_late = bad_dom.alloc_value(ValueInfo::new(64, ValueOrigin::Synthetic));
    let v_early = bad_dom.alloc_value(ValueInfo::new(64, ValueOrigin::Synthetic));
    let e_use = bad_dom.value_expr(v_late);
    let e_c = bad_dom.const_expr(64, 3);
    let eff_early = bad_dom.alloc_effect(
        EffectOp::Assign {
            dst: v_early,
            expr: e_use,
        },
        None,
    );
    let eff_late = bad_dom.alloc_effect(
        EffectOp::Assign {
            dst: v_late,
            expr: e_c,
        },
        None,
    );
    let blk = bad_dom.blocks.get_mut(&BlockId(0)).unwrap();
    blk.effects.push(eff_early);
    blk.effects.push(eff_late);
    assert!(matches!(
        bad_dom.verify(),
        Err(IrError::ValueDominanceViolation { .. })
    ));

    // 4. Expr cycle detection.
    let mut bad_cyc = valid.clone();
    let idx_a = bad_cyc.const_expr(64, 1);
    let idx_b = bad_cyc.alloc_expr(PureExpr::Unary {
        op: gndli_ir::UnaryOp::BitNot,
        bits: 64,
        arg: idx_a,
    });
    bad_cyc.exprs[idx_a.index()] = PureExpr::Unary {
        op: gndli_ir::UnaryOp::Neg,
        bits: 64,
        arg: idx_b,
    };
    let v_x = bad_cyc.alloc_value(ValueInfo::new(64, ValueOrigin::Synthetic));
    let eff_c = bad_cyc.alloc_effect(
        EffectOp::Assign {
            dst: v_x,
            expr: idx_a,
        },
        None,
    );
    bad_cyc
        .blocks
        .get_mut(&BlockId(0))
        .unwrap()
        .effects
        .push(eff_c);
    assert!(matches!(bad_cyc.verify(), Err(IrError::ExprCycle(_))));

    // 5. Invalid Extract width.
    let mut bad_w = valid.clone();
    let c8 = bad_w.const_expr(8, 1);
    let ext = bad_w.alloc_expr(PureExpr::Extract {
        low_bit: 4,
        bits: 8,
        src: c8,
    });
    let v_w = bad_w.alloc_value(ValueInfo::new(8, ValueOrigin::Synthetic));
    let eff_w = bad_w.alloc_effect(
        EffectOp::Assign {
            dst: v_w,
            expr: ext,
        },
        None,
    );
    bad_w
        .blocks
        .get_mut(&BlockId(0))
        .unwrap()
        .effects
        .push(eff_w);
    assert!(matches!(bad_w.verify(), Err(IrError::InvalidWidth(_))));

    // 6. Malformed phi incoming preds.
    let mut bad_phi = valid.clone();
    let vp = bad_phi.alloc_value(ValueInfo::new(64, ValueOrigin::Phi(BlockId(0))));
    bad_phi
        .blocks
        .get_mut(&BlockId(0))
        .unwrap()
        .phis
        .push(PhiNode {
            dst: vp,
            incoming: vec![(BlockId(99), first_dst)],
        });
    assert!(matches!(
        bad_phi.verify(),
        Err(IrError::InvalidPhiPredecessors { .. })
    ));

    // 7. JSON serialization roundtrip.
    let json = serde_json::to_string(&valid).unwrap();
    let decoded: MidFunc = serde_json::from_str(&json).unwrap();
    assert_eq!(valid, decoded);
}

#[test]
fn stack_slot_promotion_and_escape_guard() {
    let (info, cspec) = make_isa(ArchId::X86_64);
    let db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let view = db.view();
    let rsp = info.registers.varnode_by_name("RSP").unwrap();
    let rdi = info.registers.varnode_by_name("RDI").unwrap();
    let rsi = info.registers.varnode_by_name("RSI").unwrap();
    let rax = info.registers.varnode_by_name("RAX").unwrap();
    let u_p1 = vn(UNIQUE, 0x10, 8);
    let u_p2 = vn(UNIQUE, 0x20, 8);

    // Frame size 0x80 (call_sp = -0x80, outgoing-arg guard protects [-0x80, -0x40)).
    // Non-escaping slot at entry_sp - 0x20 (below escaped -0x10 and above outgoing-arg window).
    // Escaping slot at entry_sp - 0x10 (passed to external call); adjacent higher slot at
    // entry_sp - 0x8 must ALSO be marked escaped (aggregate/struct aliasing soundness).
    let bb0 = BasicBlock {
        id: BlockId(0),
        range: AddrRange::new(RAM, 0x1000, 0x1010).unwrap(),
        insts: vec![inst(
            0x1000,
            16,
            vec![
                pop(PcodeOp::IntSub, Some(rsp), vec![rsp, vn(CONST, 0x80, 8)]),
                pop(PcodeOp::IntAdd, Some(u_p1), vec![rsp, vn(CONST, 0x60, 8)]), // entry_sp - 0x20
                PcodeInst {
                    op: PcodeOp::Store,
                    output: None,
                    inputs: vec![vn(CONST, 0, 4), u_p1, rsi],
                    target_space: Some(RAM),
                    user_op: None,
                },
                pop(PcodeOp::IntAdd, Some(u_p2), vec![rsp, vn(CONST, 0x70, 8)]), // entry_sp - 0x10
                PcodeInst {
                    op: PcodeOp::Store,
                    output: None,
                    inputs: vec![vn(CONST, 0, 4), u_p2, vn(CONST, 7, 8)],
                    target_space: Some(RAM),
                    user_op: None,
                },
                pop(PcodeOp::IntAdd, Some(u_p1), vec![rsp, vn(CONST, 0x78, 8)]), // entry_sp - 0x08
                PcodeInst {
                    op: PcodeOp::Store,
                    output: None,
                    inputs: vec![vn(CONST, 0, 4), u_p1, vn(CONST, 9, 8)],
                    target_space: Some(RAM),
                    user_op: None,
                },
                pop(PcodeOp::Copy, Some(rdi), vec![u_p2]),
                pop(PcodeOp::Call, None, vec![vn(RAM, 0x5000, 8)]),
            ],
        )],
        edges: vec![CfgEdge {
            kind: CfgEdgeKind::CallFallthrough,
            target: Some(Address::new(RAM, 0x1010)),
            target_context: Some(ContextState::ZERO),
        }],
    };
    let bb1 = BasicBlock {
        id: BlockId(1),
        range: AddrRange::new(RAM, 0x1010, 0x1018).unwrap(),
        insts: vec![inst(
            0x1010,
            8,
            vec![
                // After extrapop 8, rsp == entry_sp - 0x78; + 0x58 == entry_sp - 0x20.
                pop(PcodeOp::IntAdd, Some(u_p1), vec![rsp, vn(CONST, 0x58, 8)]),
                PcodeInst {
                    op: PcodeOp::Load,
                    output: Some(rax),
                    inputs: vec![vn(CONST, 0, 4), u_p1],
                    target_space: Some(RAM),
                    user_op: None,
                },
                pop(PcodeOp::Return, None, vec![vn(CONST, 0, 8)]),
            ],
        )],
        edges: vec![CfgEdge {
            kind: CfgEdgeKind::Return,
            target: None,
            target_context: None,
        }],
    };
    let lifted = make_lifted(0x1000, vec![bb0, bb1]);
    let cfg = OptConfig {
        enable_egraph: false,
        ..Default::default()
    };
    let mid = build_mid_func_with_info(&lifted, &info, Some(&cspec), &view, &cfg).unwrap();
    mid.verify().unwrap();
    assert!(
        !mid.load_guards.is_empty(),
        "escaping stack slot must emit LoadGuard"
    );
    let escaped_slot = mid.slots.iter().find(|s| s.stack_offset == -0x10).unwrap();
    assert!(escaped_slot.escaped, "slot -0x10 must be marked escaped");
    let adjacent_slot = mid.slots.iter().find(|s| s.stack_offset == -0x8).unwrap();
    assert!(
        adjacent_slot.escaped,
        "adjacent higher slot -0x8 must be marked escaped when -0x10 escapes"
    );
    let clean_slot = mid.slots.iter().find(|s| s.stack_offset == -0x20).unwrap();
    assert!(
        !clean_slot.escaped,
        "slot -0x20 below escaped -0x10 and above outgoing window must remain clean"
    );
    // Return expression must now be directly propagated to RSI param (promoted out of memory!).
    let ret_val = match &mid.blocks[&BlockId(1)].term {
        Terminator::Return(vs) => vs[0],
        other => panic!("expected Return, got {other:?}"),
    };
    assert!(
        matches!(mid.exprs[ret_val.index()], PureExpr::Value(v) if mid.values[v.index()].source == Some(rsi)),
        "non-escaping slot -0x20 should promote and forward RSI directly, got {:?}",
        mid.exprs[ret_val.index()]
    );
    // Keep unused helper check.
    let mut dummy = mid.clone();
    let _st = promote_stack_slots(&mut dummy).unwrap();
}

#[test]
fn ssa_direct_construction_and_entry_backedge() {
    let mut func = MidFunc {
        name: "loop_entry".into(),
        entry_addr: Address::new(RAM, 0x100),
        addr_bits: 64,
        big_endian: false,
        entry: BlockId(0),
        entry_mem: gndli_ir::MemVer(0),
        mem_versions: 1,
        values: Vec::new(),
        exprs: Vec::new(),
        effects: Vec::new(),
        origin_addrs: Vec::new(),
        slots: Vec::new(),
        load_guards: Vec::new(),
        high_vars: Vec::new(),
        blocks: BTreeMap::new(),
        params: Vec::new(),
        returns: Vec::new(),
        diagnostics: Vec::new(),
        sp_reg: None,
        fp_reg: None,
        extrapop: 0,
        stack_growth_positive: false,
        default_space: RAM,
        register_space: REG,
        unique_space: UNIQUE,
        const_space: CONST,
    };
    let x = func.alloc_value(ValueInfo::new(64, ValueOrigin::Synthetic));
    func.params.push(x);
    let vx = func.value_expr(x);
    let one = func.const_expr(64, 1);
    let inc = func.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Add,
        bits: 64,
        lhs: vx,
        rhs: one,
    });
    let e_inc = func.alloc_effect(EffectOp::Assign { dst: x, expr: inc }, None);
    let ten = func.const_expr(64, 10);
    let vx2 = func.value_expr(x);
    let cond = func.alloc_expr(PureExpr::Binary {
        op: BinaryOp::ULt,
        bits: 1,
        lhs: vx2,
        rhs: ten,
    });
    let r = AddrRange::new(RAM, 0x100, 0x104).unwrap();
    func.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            phis: Vec::new(),
            mem_phi: None,
            effects: vec![e_inc],
            term: Terminator::Branch {
                cond,
                then_bb: BlockId(0),
                else_bb: BlockId(1),
            },
            origin_range: r,
            is_internal: false,
        },
    );
    let vx3 = func.value_expr(x);
    func.blocks.insert(
        BlockId(1),
        MidBlock {
            id: BlockId(1),
            phis: Vec::new(),
            mem_phi: None,
            effects: Vec::new(),
            term: Terminator::Return(vec![vx3]),
            origin_range: r,
            is_internal: false,
        },
    );
    construct_ssa(&mut func).unwrap();
    func.verify().unwrap();
    assert_ne!(
        func.entry,
        BlockId(0),
        "entry loop header must receive synthetic preheader"
    );
    assert!(
        !func.blocks[&BlockId(0)].phis.is_empty(),
        "loop header must have a phi for x"
    );
    let _p = Provenance::certain(ProvenanceKind::Loader, "test");
    let _u = UserOpId(0);
    let _c = CastKind::ZExt;
}

#[test]
fn aarch64_zero_reg_and_callother_trap() {
    let (info, cspec) = make_isa(ArchId::Aarch64);
    let db = ProgramDb::new(ArchId::Aarch64, Endianness::Little);
    let view = db.view();
    let xzr = info.registers.varnode_by_name("xzr").unwrap();
    let x0 = info.registers.varnode_by_name("x0").unwrap();
    let bb = BasicBlock {
        id: BlockId(0),
        range: AddrRange::new(RAM, 0x3000, 0x3004).unwrap(),
        insts: vec![inst(
            0x3000,
            4,
            vec![
                pop(PcodeOp::IntAdd, Some(xzr), vec![x0, vn(CONST, 1, 8)]),
                pop(PcodeOp::Copy, Some(x0), vec![xzr]),
                PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![vn(CONST, 0, 4)],
                    target_space: None,
                    user_op: Some(UserOpId(0)),
                },
            ],
        )],
        edges: vec![CfgEdge {
            kind: CfgEdgeKind::Trap,
            target: None,
            target_context: None,
        }],
    };
    let mid = lower_function_with_info(&make_lifted(0x3000, vec![bb]), &info, Some(&cspec), &view)
        .unwrap();
    mid.verify().unwrap();
    assert!(matches!(mid.blocks[&BlockId(0)].term, Terminator::Trap(_)));
}

#[test]
fn cc_float_entries_before_int_do_not_starve_call_args_or_rets() {
    let (mut info, mut cspec) = make_isa(ArchId::X86_64);
    let mut regs = info.registers.all().to_vec();
    for i in 0..8u64 {
        regs.push(RegisterDef {
            name: format!("XMM{i}_Qa"),
            offset: 0x1200 + i * 64,
            size: 8,
        });
    }
    info.registers = RegisterMap::new(REG, regs);
    let mut params = Vec::new();
    for i in 0..8 {
        params.push(ParamEntry {
            min_size: 4,
            max_size: 8,
            align: None,
            metatype: Some("float".into()),
            location: StorageLocation::Register {
                name: format!("XMM{i}_Qa"),
            },
            group_id: None,
        });
    }
    for name in ["RDI", "RSI", "RDX", "RCX", "R8", "R9"] {
        params.push(ParamEntry {
            min_size: 1,
            max_size: 8,
            align: None,
            metatype: None,
            location: StorageLocation::Register { name: name.into() },
            group_id: None,
        });
    }
    let returns = vec![
        ParamEntry {
            min_size: 4,
            max_size: 8,
            align: None,
            metatype: Some("float".into()),
            location: StorageLocation::Register {
                name: "XMM0_Qa".into(),
            },
            group_id: None,
        },
        ParamEntry {
            min_size: 1,
            max_size: 8,
            align: None,
            metatype: None,
            location: StorageLocation::Register { name: "RAX".into() },
            group_id: None,
        },
    ];
    let cc = cspec.default_proto.as_mut().unwrap();
    cc.params = params;
    cc.returns = returns;

    let db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let view = db.view();
    let rdi = info.registers.varnode_by_name("RDI").unwrap();
    let rsi = info.registers.varnode_by_name("RSI").unwrap();
    let rax = info.registers.varnode_by_name("RAX").unwrap();
    let bb0 = BasicBlock {
        id: BlockId(0),
        range: AddrRange::new(RAM, 0x4000, 0x400c).unwrap(),
        insts: vec![inst(
            0x4000,
            12,
            vec![
                pop(PcodeOp::Copy, Some(rdi), vec![vn(CONST, 11, 8)]),
                pop(PcodeOp::Copy, Some(rsi), vec![vn(CONST, 22, 8)]),
                pop(PcodeOp::Call, None, vec![vn(RAM, 0x6000, 8)]),
            ],
        )],
        edges: vec![CfgEdge {
            kind: CfgEdgeKind::CallFallthrough,
            target: Some(Address::new(RAM, 0x400c)),
            target_context: Some(ContextState::ZERO),
        }],
    };
    let bb1 = BasicBlock {
        id: BlockId(1),
        range: AddrRange::new(RAM, 0x400c, 0x4010).unwrap(),
        insts: vec![inst(
            0x400c,
            4,
            vec![
                pop(PcodeOp::IntAdd, Some(rax), vec![rax, vn(CONST, 1, 8)]),
                pop(PcodeOp::Return, None, vec![vn(CONST, 0, 8)]),
            ],
        )],
        edges: vec![CfgEdge {
            kind: CfgEdgeKind::Return,
            target: None,
            target_context: None,
        }],
    };
    let mid = lower_function_with_info(
        &make_lifted(0x4000, vec![bb0, bb1]),
        &info,
        Some(&cspec),
        &view,
    )
    .unwrap();
    mid.verify().unwrap();
    let (call_args, call_rets) = mid
        .effects
        .iter()
        .find_map(|e| match e {
            EffectOp::Call { args, rets, .. } => Some((args.len(), rets.clone())),
            _ => None,
        })
        .expect("expected Call effect");
    assert_eq!(call_args, 2, "RDI and RSI must both be passed as Call args");
    assert_eq!(
        mid.values[call_rets[0].index()].source,
        Some(rax),
        "RAX must be the primary Call return register, not XMM0_Qa"
    );
}

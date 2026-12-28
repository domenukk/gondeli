//! Round 1 adversarial & hillclimb regression tests for `gndli-decomp`.

use std::process::Command;

use gndli_core::{
    AddrRange, Address, ArchId, BlockId, Confidence, DEFAULT_RAM_SPACE, Endianness, FuncId,
    Function, Perms, ProgramDb, Provenance, ProvenanceKind, Segment, Symbol, SymbolId, SymbolKind,
};
use gndli_decomp::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstVar,
    PolishConfig, polish_ast,
};
use gndli_decomp::export::{ExemptionKind, ExportConfig, F0Status, export_tu};
use gndli_decomp::mirror::{CfgMirror, CondAtom, CondExpr, MirrorNode, MirrorTerm, NodeId, VarKey};
use gndli_decomp::print_c::{PrintCConfig, emit_c_func, format_c_expr};
use gndli_decomp::structure::{StructuringConfig, structure_cfg};

fn addr(off: u64) -> Address {
    Address::new(DEFAULT_RAM_SPACE, off)
}

fn prov() -> Provenance {
    Provenance {
        kind: ProvenanceKind::Loader,
        confidence: Confidence(10_000),
        revision: 0,
        source_note: "r1-test".to_string(),
    }
}

fn leaf(id: u32, ops: usize, term: MirrorTerm) -> MirrorNode {
    MirrorNode::leaf(
        NodeId(id),
        BlockId(u64::from(id)),
        addr(0x1000 + u64::from(id) * 0x10),
        ops,
        term,
    )
}

#[test]
fn cyclomatic_complexity_counts_multi_exit_cfgs() {
    // 60 early-return `if`s -> 61 decisions + 1 = 61 (not 1!).
    let mut nodes = Vec::new();
    let depth = 60u32;
    for i in 0..depth {
        let exit_id = 1000 + i;
        nodes.push(leaf(
            i,
            1,
            MirrorTerm::Branch {
                cond: CondExpr::Atom(CondAtom(i + 1)),
                then_bb: NodeId(exit_id),
                else_bb: NodeId(i + 1),
            },
        ));
        nodes.push(leaf(exit_id, 1, MirrorTerm::Return));
    }
    nodes.push(leaf(depth, 1, MirrorTerm::Return));

    let mirror = CfgMirror::new(addr(0x1000), NodeId(0), nodes).unwrap();
    assert_eq!(mirror.cyclomatic_complexity(), depth + 1);
}

#[test]
fn pointer_operand_in_bit_shift_is_coerced_to_uintptr() {
    let ptr_var = AstExpr::var("p", AstType::ptr(AstType::uint(8)), None);
    let shl = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Shl,
            lhs: Box::new(ptr_var),
            rhs: Box::new(AstExpr::int_lit(6, 32, false, None)),
        },
        AstType::uint(64),
        None,
    );
    let rendered = format_c_expr(&shl);
    assert!(
        rendered.contains("(uintptr_t)p << 6"),
        "expected uintptr_t cast on pointer shift, got: {rendered}"
    );
}

#[test]
fn arm_mapping_symbols_are_exempt_and_never_emitted() {
    let mut db = ProgramDb::new(ArchId::Arm, Endianness::Little);
    {
        let mut tx = db.begin();
        tx.add_segment(
            Segment::initialized(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x100).unwrap(),
                Perms::RX,
                ".text",
                None,
                vec![0; 0x100],
                prov(),
            )
            .unwrap(),
        )
        .unwrap();
        tx.put_function(Function::new(FuncId(1), addr(0x1000), "$t", prov()))
            .unwrap();
        tx.put_function(Function::new(FuncId(2), addr(0x1010), "$a.0", prov()))
            .unwrap();
        tx.put_function(Function::new(FuncId(3), addr(0x1020), "$d", prov()))
            .unwrap();
        tx.put_symbol(Symbol {
            id: SymbolId(1),
            name: "$d".to_string(),
            addr: addr(0x1020),
            size: 4,
            kind: SymbolKind::Data,
            ty: None,
            provenance: prov(),
        })
        .unwrap();
        tx.commit().unwrap();
    }
    let view = db.view();
    let tu = export_tu(&view, &[], &ExportConfig::default()).unwrap();
    assert!(!tu.source.contains("extern uint32_t _d;"));
    for fid in [FuncId(1), FuncId(2), FuncId(3)] {
        assert!(matches!(
            tu.accounting.entries[&fid].status,
            F0Status::Exempt {
                kind: ExemptionKind::DataInCode,
                ..
            }
        ));
    }
}

#[test]
fn rodata_materializes_and_rewrites_one_past_end_and_sibling_string() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut ro = vec![0u8; 0x40];
    let msg = b"hello-ro\0";
    ro[0x10..0x10 + msg.len()].copy_from_slice(msg);
    {
        let mut tx = db.begin();
        tx.add_segment(
            Segment::initialized(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2000, ro.len() as u64).unwrap(),
                Perms::READ,
                ".rodata",
                None,
                ro,
                prov(),
            )
            .unwrap(),
        )
        .unwrap();
        tx.commit().unwrap();
    }
    let view = db.view();

    // Base `0x2010` already substituted as StrLit, while end pointer `0x2018` (`+8`) stayed IntLit.
    let func = AstFunc {
        name: "ro_diff".to_string(),
        original_name: "ro_diff".to_string(),
        entry: addr(0x1000),
        ret_ty: AstType::uint(64),
        ret_type_id: None,
        params: Vec::new(),
        variadic: false,
        locals: Vec::new(),
        body: vec![AstStmt::new(
            AstStmtKind::Return(Some(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Sub,
                    lhs: Box::new(AstExpr::int_lit(0x2018, 64, false, None)),
                    rhs: Box::new(AstExpr::new(
                        AstExprKind::StrLit("hello-ro".to_string()),
                        AstType::c_str(),
                        None,
                    )),
                },
                AstType::uint(64),
                None,
            ))),
            Some(addr(0x1000)),
        )],
        lifted_op_count: 5,
        calling_conv: None,
        arity_mismatch_count: 0,
    };

    let tu = export_tu(&view, &[func], &ExportConfig::default()).unwrap();
    assert!(
        tu.source
            .contains("static const uint8_t gndli_rodata_2000[64]"),
        "expected materialized rodata array:\n{}",
        tu.source
    );
    assert!(
        !tu.source.contains("0x2018") && !tu.source.contains("8216"),
        "raw one-past-end VA should be rewritten:\n{}",
        tu.source
    );
    assert!(
        !tu.source.contains("\"hello-ro\""),
        "sibling string literal should be rewritten into same rodata array:\n{}",
        tu.source
    );

    if Command::new("gcc")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        let tmp = std::env::temp_dir().join(format!("gndli_r1_ro_{}.c", std::process::id()));
        std::fs::write(&tmp, &tu.source).unwrap();
        let out = Command::new("gcc")
            .args(["-std=c11", "-Werror", "-fsyntax-only"])
            .arg(&tmp)
            .output()
            .unwrap();
        let _rm = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "gcc rejected rodata TU:\n{}\n{}",
            String::from_utf8_lossy(&out.stderr),
            tu.source
        );
    }
}

#[test]
fn interleaved_ne_and_lt_switch_recovers_as_single_switch() {
    // GCC `-O0` pattern: `if (x != 2) { if (x < 3) { if (x != 1) { if (x == 0) ... } } }`
    let v = VarKey(5);
    let cfg = CfgMirror::new(
        addr(0x1000),
        NodeId(0),
        vec![
            leaf(
                0,
                0,
                MirrorTerm::Branch {
                    cond: CondExpr::EqConst { var: v, value: 2 }.negated(),
                    then_bb: NodeId(1),
                    else_bb: NodeId(12),
                },
            ),
            leaf(
                1,
                0,
                MirrorTerm::Branch {
                    cond: CondExpr::LtConst {
                        var: v,
                        value: 3,
                        signed: false,
                    },
                    then_bb: NodeId(2),
                    else_bb: NodeId(20),
                },
            ),
            leaf(
                2,
                0,
                MirrorTerm::Branch {
                    cond: CondExpr::EqConst { var: v, value: 1 }.negated(),
                    then_bb: NodeId(3),
                    else_bb: NodeId(11),
                },
            ),
            leaf(
                3,
                0,
                MirrorTerm::Branch {
                    cond: CondExpr::EqConst { var: v, value: 0 },
                    then_bb: NodeId(10),
                    else_bb: NodeId(20),
                },
            ),
            leaf(10, 1, MirrorTerm::Return),
            leaf(11, 1, MirrorTerm::Return),
            leaf(12, 1, MirrorTerm::Return),
            leaf(20, 1, MirrorTerm::Return),
        ],
    )
    .unwrap();

    let res = structure_cfg(&cfg, None, &StructuringConfig::default()).unwrap();
    assert_eq!(res.stats.switch_count, 1);
    assert_eq!(res.stats.goto_count, 0);
}

#[test]
fn polish_elides_widening_cast_and_lifts_while_true_break_to_for() {
    let u32_t = AstType::uint(32);
    let u64_t = AstType::uint(64);
    let mut func = AstFunc {
        name: "widen_for".to_string(),
        original_name: "widen_for".to_string(),
        entry: addr(0x1000),
        ret_ty: u64_t.clone(),
        ret_type_id: None,
        params: Vec::new(),
        variadic: false,
        locals: vec![
            AstVar {
                name: "var_1".to_string(),
                ty: u32_t.clone(),
                type_id: None,
                stack_offset: None,
            },
            AstVar {
                name: "acc".to_string(),
                ty: u64_t.clone(),
                type_id: None,
                stack_offset: None,
            },
        ],
        body: vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: AstExpr::var("var_1", u32_t.clone(), None),
                    rhs: AstExpr::int_lit(0, 32, false, None),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::While {
                    cond: AstExpr::bool_lit(true, None),
                    body: vec![
                        AstStmt::new(
                            AstStmtKind::If {
                                cond: AstExpr::new(
                                    AstExprKind::Binary {
                                        op: AstBinaryOp::Ge,
                                        lhs: Box::new(AstExpr::var("var_1", u32_t.clone(), None)),
                                        rhs: Box::new(AstExpr::int_lit(10, 32, false, None)),
                                    },
                                    AstType::Bool,
                                    None,
                                ),
                                then_body: vec![AstStmt::new(AstStmtKind::Break, None)],
                                else_body: None,
                            },
                            None,
                        ),
                        AstStmt::new(
                            AstStmtKind::Assign {
                                lhs: AstExpr::var("acc", u64_t.clone(), None),
                                rhs: AstExpr::new(
                                    AstExprKind::Cast {
                                        target: u64_t.clone(),
                                        expr: Box::new(AstExpr::var("var_1", u32_t.clone(), None)),
                                    },
                                    u64_t.clone(),
                                    None,
                                ),
                            },
                            None,
                        ),
                        AstStmt::new(
                            AstStmtKind::Assign {
                                lhs: AstExpr::var("var_1", u32_t.clone(), None),
                                rhs: AstExpr::new(
                                    AstExprKind::Binary {
                                        op: AstBinaryOp::Add,
                                        lhs: Box::new(AstExpr::var("var_1", u32_t.clone(), None)),
                                        rhs: Box::new(AstExpr::int_lit(1, 32, false, None)),
                                    },
                                    u32_t,
                                    None,
                                ),
                            },
                            None,
                        ),
                    ],
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Return(Some(AstExpr::var("acc", u64_t, None))),
                None,
            ),
        ],
        lifted_op_count: 10,
        calling_conv: None,
        arity_mismatch_count: 0,
    };

    polish_ast(&mut func, None, &PolishConfig::default());
    let (code, _) = emit_c_func(&func, &PrintCConfig::default());
    assert!(
        code.contains("for (uint32_t i = 0; i < 10; ++i)"),
        "got:\n{code}"
    );
    assert!(
        code.contains("acc = i;"),
        "widening cast should be elided:\n{code}"
    );
}

#[test]
fn seq_collapse_preserves_return_block_id() {
    use gndli_decomp::mirror::Region;

    let cfg = CfgMirror::new(
        addr(0x1000),
        NodeId(0),
        vec![
            leaf(0, 2, MirrorTerm::Jump(NodeId(1))),
            leaf(1, 2, MirrorTerm::Return),
        ],
    )
    .unwrap();
    let res = structure_cfg(&cfg, None, &StructuringConfig::default()).unwrap();
    let Region::Seq(items) = res.region else {
        panic!("expected Seq, got {:?}", res.region);
    };
    let Some(Region::Return { block_id, .. }) = items.last() else {
        panic!("expected trailing Return, got {items:?}");
    };
    assert_eq!(
        *block_id,
        BlockId(1),
        "Return must reference tail block 1, not merged entry block 0"
    );
}

#[test]
fn stack_offset_folds_and_snprintf_uses_char_ptr() {
    let arr_ty = AstType::Array {
        elem: Box::new(AstType::uint(8)),
        len: 384,
    };
    let raw = AstExpr::new(
        AstExprKind::Cast {
            target: AstType::ptr(AstType::uint(32)),
            expr: Box::new(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Add,
                    lhs: Box::new(AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::Add,
                            lhs: Box::new(AstExpr::var("stack_frame", arr_ty.clone(), None)),
                            rhs: Box::new(AstExpr::int_lit(256, 64, false, None)),
                        },
                        AstType::uint(64),
                        None,
                    )),
                    rhs: Box::new(AstExpr::int_lit(0xffff_ffff_ffff_ffd8, 64, false, None)),
                },
                AstType::uint(64),
                None,
            )),
        },
        AstType::ptr(AstType::uint(32)),
        None,
    );
    let mut func = AstFunc {
        name: "stk".to_string(),
        original_name: "stk".to_string(),
        entry: addr(0x1000),
        ret_ty: AstType::Void,
        ret_type_id: None,
        params: Vec::new(),
        variadic: false,
        locals: vec![AstVar {
            name: "stack_frame".to_string(),
            ty: arr_ty,
            type_id: None,
            stack_offset: None,
        }],
        body: vec![AstStmt::new(AstStmtKind::Expr(raw), None)],
        lifted_op_count: 2,
        calling_conv: None,
        arity_mismatch_count: 0,
    };
    polish_ast(&mut func, None, &PolishConfig::default());
    let (code, _) = emit_c_func(&func, &PrintCConfig::default());
    assert!(
        code.contains("(uint32_t *)(stack_frame + 216)"),
        "got:\n{code}"
    );
    assert!(!code.contains("uintptr_t"), "redundant uintptr_t:\n{code}");

    let db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let abi = gndli_decomp::calls::AbiInfo::builtin_for_arch(ArchId::X86_64, 64);
    let proto = gndli_decomp::calls::resolve_known_proto(&db.view(), None, "snprintf", &abi)
        .expect("snprintf proto");
    assert_eq!(proto.params[0].ty, AstType::c_mut_str());
    assert_eq!(
        gndli_decomp::print_c::format_c_type(&proto.params[0].ty),
        "char *"
    );
}

#[test]
fn natural_loop_follow_id_equals_max_body_plus_one_preserves_backedge() {
    use gndli_decomp::mirror::{CondAtom, CondExpr, Region};

    // Nodes: 0 (entry) -> 8 (loop header) <-> 7 (loop body), both exiting to 9 (follow = max(7,8)+1).
    let cfg = CfgMirror::new(
        addr(0x1000),
        NodeId(0),
        vec![
            leaf(0, 1, MirrorTerm::Jump(NodeId(8))),
            leaf(
                8,
                2,
                MirrorTerm::Branch {
                    cond: CondExpr::Atom(CondAtom(1)),
                    then_bb: NodeId(7),
                    else_bb: NodeId(9),
                },
            ),
            leaf(
                7,
                2,
                MirrorTerm::Branch {
                    cond: CondExpr::Atom(CondAtom(2)),
                    then_bb: NodeId(9),
                    else_bb: NodeId(8),
                },
            ),
            leaf(9, 1, MirrorTerm::Return),
        ],
    )
    .unwrap();
    let cfg_opts = StructuringConfig {
        enable_sailr: false,
        ..StructuringConfig::default()
    };
    let res = structure_cfg(&cfg, None, &cfg_opts).unwrap();
    assert!(
        res.stats.loop_count >= 1,
        "expected structured loop: {:#?}",
        res.region
    );
    // Both branch atoms (1 and 2) must survive; previously `cont_id == NodeId(9)` collided with
    // `follow` and `redirect(9, brk_id)` clobbered the back-edge into a second `break`.
    let dbg = format!("{:?}", res.region);
    assert!(dbg.contains("CondAtom(1)"), "missing atom 1: {dbg}");
    assert!(dbg.contains("CondAtom(2)"), "missing atom 2: {dbg}");
    assert!(!matches!(res.region, Region::Trap { .. }));
}

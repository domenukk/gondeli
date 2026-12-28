//! Offline tests for `gndli-decomp` covering CFG structuring, SAILR deoptimization,
//! bounded combing, AST polish, C11/Rust emission, `SourceMap` validity, variadic format
//! parsing, Tarjan SCC wavefront, basic-block slicing, determinism, and C11 TU export
//! (verified with `gcc -std=c11 -Wall -Werror` when `gcc` is in `PATH`).

use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;

use gndli_core::{
    AddrRange, Address, ArchId, BlockId, Confidence, DEFAULT_RAM_SPACE, Endianness, FieldDef,
    FuncId, Function, ParamDef, Perms, ProgramDb, Provenance, ProvenanceKind, Segment, Symbol,
    SymbolId, SymbolKind, TypeDef,
};
use gndli_decomp::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp, AstVar,
    PolishConfig, compute_metrics, polish_ast,
};
use gndli_decomp::calls::{
    is_scanf_family, parse_format_string, recover_variadic_args, tarjan_call_graph_wavefront,
    variadic_fmt_arg_index,
};
use gndli_decomp::deopt::{DeoptConfig, recover_jump_tables};
use gndli_decomp::export::{ExemptionKind, ExportConfig, F0Status, export_tu};
use gndli_decomp::mirror::{
    CfgMirror, CondAtom, CondExpr, JumpTableHint, MirrorNode, MirrorTerm, NodeId, PhiConstHint,
    Region, VarKey,
};
use gndli_decomp::print_c::{
    PrintCConfig, emit_c_func, escape_c_string, format_c_expr, format_c_int_literal,
};
use gndli_decomp::print_rs::emit_rs_func;
use gndli_decomp::slice::{SliceBlockDesc, SliceBudget, slice_blocks};
use gndli_decomp::structure::{StructuringConfig, structure_cfg};

fn addr(off: u64) -> Address {
    Address::new(DEFAULT_RAM_SPACE, off)
}

fn prov() -> Provenance {
    Provenance {
        kind: ProvenanceKind::Loader,
        confidence: Confidence(10_000),
        revision: 0,
        source_note: "test".to_string(),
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

fn cond(id: u32) -> CondExpr {
    CondExpr::Atom(CondAtom(id))
}

#[test]
fn structure_if_else_and_if_then() {
    let mirror = CfgMirror::new(
        addr(0x1000),
        NodeId(0),
        vec![
            leaf(
                0,
                1,
                MirrorTerm::Branch {
                    cond: cond(1),
                    then_bb: NodeId(1),
                    else_bb: NodeId(2),
                },
            ),
            leaf(1, 2, MirrorTerm::Jump(NodeId(3))),
            leaf(2, 2, MirrorTerm::Jump(NodeId(3))),
            leaf(3, 1, MirrorTerm::Return),
        ],
    )
    .expect("valid diamond CFG");

    let res = structure_cfg(&mirror, None, &StructuringConfig::default()).expect("structure");
    assert_eq!(res.stats.goto_count, 0);
    assert_eq!(res.stats.if_count, 1);
    assert_eq!(res.stats.cyclomatic_complexity, 2);
}

#[test]
fn structure_while_and_do_while_loops() {
    // `while (c1) { body }`
    let while_cfg = CfgMirror::new(
        addr(0x1000),
        NodeId(0),
        vec![
            leaf(0, 1, MirrorTerm::Jump(NodeId(1))),
            leaf(
                1,
                0,
                MirrorTerm::Branch {
                    cond: cond(1),
                    then_bb: NodeId(2),
                    else_bb: NodeId(3),
                },
            ),
            leaf(2, 3, MirrorTerm::Jump(NodeId(1))),
            leaf(3, 1, MirrorTerm::Return),
        ],
    )
    .expect("valid while CFG");
    let res = structure_cfg(&while_cfg, None, &StructuringConfig::default()).expect("structure");
    assert_eq!(res.stats.goto_count, 0);
    assert_eq!(res.stats.loop_count, 1);

    // `do { body } while (c2)`
    let do_cfg = CfgMirror::new(
        addr(0x1000),
        NodeId(0),
        vec![
            leaf(
                0,
                2,
                MirrorTerm::Branch {
                    cond: cond(2),
                    then_bb: NodeId(0),
                    else_bb: NodeId(1),
                },
            ),
            leaf(1, 1, MirrorTerm::Return),
        ],
    )
    .expect("valid do-while CFG");
    let res2 = structure_cfg(&do_cfg, None, &StructuringConfig::default()).expect("structure");
    assert_eq!(res2.stats.goto_count, 0);
    assert_eq!(res2.stats.loop_count, 1);
}

#[test]
fn structure_loop_with_break_and_continue() {
    // header(0) -> if c0 then body(1) else exit(4)
    // body(1) -> if c1 then exit(4) [break] else mid(2)
    // mid(2) -> if c2 then header(0) [continue] else latch(3)
    // latch(3) -> header(0)
    let cfg = CfgMirror::new(
        addr(0x1000),
        NodeId(0),
        vec![
            leaf(
                0,
                0,
                MirrorTerm::Branch {
                    cond: cond(0),
                    then_bb: NodeId(1),
                    else_bb: NodeId(4),
                },
            ),
            leaf(
                1,
                1,
                MirrorTerm::Branch {
                    cond: cond(1),
                    then_bb: NodeId(4),
                    else_bb: NodeId(2),
                },
            ),
            leaf(
                2,
                1,
                MirrorTerm::Branch {
                    cond: cond(2),
                    then_bb: NodeId(0),
                    else_bb: NodeId(3),
                },
            ),
            leaf(3, 1, MirrorTerm::Jump(NodeId(0))),
            leaf(4, 1, MirrorTerm::Return),
        ],
    )
    .expect("valid loop");

    let res = structure_cfg(&cfg, None, &StructuringConfig::default()).expect("structure");
    assert_eq!(
        res.stats.goto_count, 0,
        "expected break/continue with 0 gotos"
    );
    assert_eq!(res.stats.loop_count, 1);
}

#[test]
fn structure_short_circuit_and_or() {
    let and_cfg = CfgMirror::new(
        addr(0x1000),
        NodeId(0),
        vec![
            leaf(
                0,
                1,
                MirrorTerm::Branch {
                    cond: cond(1),
                    then_bb: NodeId(1),
                    else_bb: NodeId(3),
                },
            ),
            leaf(
                1,
                0, // pure cond
                MirrorTerm::Branch {
                    cond: cond(2),
                    then_bb: NodeId(2),
                    else_bb: NodeId(3),
                },
            ),
            leaf(2, 2, MirrorTerm::Jump(NodeId(3))),
            leaf(3, 1, MirrorTerm::Return),
        ],
    )
    .expect("valid and CFG");
    let res = structure_cfg(&and_cfg, None, &StructuringConfig::default()).expect("structure");
    assert_eq!(res.stats.goto_count, 0);
    assert_eq!(res.stats.if_count, 1, "c1 && c2 should fold into 1 if");

    let or_cfg = CfgMirror::new(
        addr(0x1000),
        NodeId(0),
        vec![
            leaf(
                0,
                1,
                MirrorTerm::Branch {
                    cond: cond(1),
                    then_bb: NodeId(2),
                    else_bb: NodeId(1),
                },
            ),
            leaf(
                1,
                0,
                MirrorTerm::Branch {
                    cond: cond(2),
                    then_bb: NodeId(2),
                    else_bb: NodeId(3),
                },
            ),
            leaf(2, 2, MirrorTerm::Jump(NodeId(3))),
            leaf(3, 1, MirrorTerm::Return),
        ],
    )
    .expect("valid or CFG");
    let res2 = structure_cfg(&or_cfg, None, &StructuringConfig::default()).expect("structure");
    assert_eq!(res2.stats.goto_count, 0);
    assert_eq!(res2.stats.if_count, 1, "c1 || c2 should fold into 1 if");
}

#[test]
fn sailr_deopt_reduces_gotos_on_shared_error_epilogue() {
    // Classic GCC cross-jump / tail-duplication CFG: two outer arms each jump to a shared
    // error epilogue (4) OR merge cleanly at (7):
    // 0 -> if c0 then 1 else 2
    // 1 -> if c1 then 4 else 5; 5 -> 7
    // 2 -> if c2 then 4 else 6; 6 -> 7
    // 4 -> return (shared error epilogue, 2 preds inside separate branches)
    // 7 -> return
    let cfg = CfgMirror::new(
        addr(0x1000),
        NodeId(0),
        vec![
            leaf(
                0,
                1,
                MirrorTerm::Branch {
                    cond: cond(0),
                    then_bb: NodeId(1),
                    else_bb: NodeId(2),
                },
            ),
            leaf(
                1,
                2,
                MirrorTerm::Branch {
                    cond: cond(1),
                    then_bb: NodeId(4),
                    else_bb: NodeId(5),
                },
            ),
            leaf(
                2,
                2,
                MirrorTerm::Branch {
                    cond: cond(2),
                    then_bb: NodeId(4),
                    else_bb: NodeId(6),
                },
            ),
            leaf(4, 1, MirrorTerm::Return),
            leaf(5, 2, MirrorTerm::Jump(NodeId(7))),
            leaf(6, 2, MirrorTerm::Jump(NodeId(7))),
            leaf(7, 1, MirrorTerm::Return),
        ],
    )
    .expect("valid shared-epilogue CFG");

    let naive_cfg = StructuringConfig {
        enable_sailr: false,
        enable_combing: false,
        ..StructuringConfig::default()
    };
    let naive = structure_cfg(&cfg, None, &naive_cfg).expect("naive");
    assert!(
        naive.stats.goto_count >= 1,
        "naive structurer should keep at least 1 goto on shared epilogue"
    );

    let sailr = structure_cfg(&cfg, None, &StructuringConfig::default()).expect("sailr");
    assert_eq!(
        sailr.stats.goto_count, 0,
        "SAILR should eliminate all gotos"
    );
    assert!(sailr.stats.goto_count < naive.stats.goto_count);
    assert!(sailr.stats.deopt_accepted >= 1);
}

#[test]
fn sailr_recovers_switch_chain_and_ro_jump_table() {
    let v = VarKey(7);
    let chain_cfg = CfgMirror::new(
        addr(0x1000),
        NodeId(0),
        vec![
            leaf(
                0,
                0,
                MirrorTerm::Branch {
                    cond: CondExpr::EqConst { var: v, value: 0 },
                    then_bb: NodeId(10),
                    else_bb: NodeId(1),
                },
            ),
            leaf(
                1,
                0,
                MirrorTerm::Branch {
                    cond: CondExpr::EqConst { var: v, value: 1 },
                    then_bb: NodeId(11),
                    else_bb: NodeId(2),
                },
            ),
            leaf(
                2,
                0,
                MirrorTerm::Branch {
                    cond: CondExpr::EqConst { var: v, value: 2 },
                    then_bb: NodeId(12),
                    else_bb: NodeId(13),
                },
            ),
            leaf(10, 1, MirrorTerm::Return),
            leaf(11, 1, MirrorTerm::Return),
            leaf(12, 1, MirrorTerm::Return),
            leaf(13, 1, MirrorTerm::Return),
        ],
    )
    .expect("valid switch chain");

    let res = structure_cfg(&chain_cfg, None, &StructuringConfig::default()).expect("structure");
    assert_eq!(res.stats.switch_count, 1);
    assert_eq!(res.stats.goto_count, 0);

    // RO jump table test.
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut table_bytes = Vec::new();
    for target in [0x1010u32, 0x1020, 0x1030] {
        table_bytes.extend_from_slice(&target.to_le_bytes());
    }
    {
        let mut tx = db.begin();
        let seg = Segment::initialized(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x3000, table_bytes.len() as u64).unwrap(),
            Perms::READ,
            ".rodata",
            None,
            table_bytes,
            prov(),
        )
        .unwrap();
        tx.add_segment(seg).unwrap();
        tx.commit().unwrap();
    }
    let view = db.view();

    let mut jt_mirror = CfgMirror::new(
        addr(0x1000),
        NodeId(0),
        vec![
            leaf(
                0,
                1,
                MirrorTerm::Indirect {
                    target: CondAtom(9),
                    jump_table: Some(JumpTableHint {
                        selector: CondAtom(1),
                        table_addr: addr(0x3000),
                        base_addr: 0,
                        entry_size: 4,
                        signed_entries: false,
                        max_entries: 3,
                        default_target: None,
                    }),
                },
            ),
            leaf(1, 1, MirrorTerm::Return),
            leaf(2, 1, MirrorTerm::Return),
            leaf(3, 1, MirrorTerm::Return),
        ],
    )
    .unwrap();
    let count = recover_jump_tables(&mut jt_mirror, &view);
    assert_eq!(count, 1);
    let res = structure_cfg(&jt_mirror, Some(&view), &StructuringConfig::default()).unwrap();
    assert_eq!(res.stats.switch_count, 1);
    assert_eq!(res.stats.goto_count, 0);
}

#[test]
fn sailr_const_deprop_and_irreducible_combing() {
    // Irreducible double-entry loop:
    // 0 -> if c0 then 1 else 2
    // 1 -> 2
    // 2 -> if c1 then 1 else 3
    // 3 -> return
    let irred = CfgMirror::new(
        addr(0x1000),
        NodeId(0),
        vec![
            leaf(
                0,
                1,
                MirrorTerm::Branch {
                    cond: cond(0),
                    then_bb: NodeId(1),
                    else_bb: NodeId(2),
                },
            ),
            leaf(1, 1, MirrorTerm::Jump(NodeId(2))),
            leaf(
                2,
                1,
                MirrorTerm::Branch {
                    cond: cond(1),
                    then_bb: NodeId(1),
                    else_bb: NodeId(3),
                },
            ),
            leaf(3, 1, MirrorTerm::Return),
        ],
    )
    .unwrap();

    let combed = structure_cfg(
        &irred,
        None,
        &StructuringConfig {
            enable_sailr: false,
            enable_combing: true,
            ..StructuringConfig::default()
        },
    )
    .unwrap();
    assert_eq!(
        combed.stats.goto_count, 0,
        "combing should resolve 2-entry cycle"
    );
    assert!(combed.stats.combed_regions >= 1);

    // Without combing, still terminates cleanly with explicit goto (no panic/hang).
    let no_comb = structure_cfg(
        &irred,
        None,
        &StructuringConfig {
            enable_sailr: false,
            enable_combing: false,
            ..StructuringConfig::default()
        },
    )
    .unwrap();
    assert!(no_comb.stats.goto_count >= 1);

    // Constant depropagation hint: pred 1 sets v=0 -> merge 2 branches on v==0 -> jumps to 3.
    let mut merge = leaf(
        2,
        0,
        MirrorTerm::Branch {
            cond: CondExpr::EqConst {
                var: VarKey(1),
                value: 0,
            },
            then_bb: NodeId(3),
            else_bb: NodeId(4),
        },
    );
    let mut inc = BTreeMap::new();
    inc.insert(NodeId(1), 0);
    merge.phi_consts.push(PhiConstHint {
        var: VarKey(1),
        incoming: inc,
    });
    let mut cd_cfg = CfgMirror::new(
        addr(0x1000),
        NodeId(0),
        vec![
            leaf(
                0,
                1,
                MirrorTerm::Branch {
                    cond: cond(0),
                    then_bb: NodeId(1),
                    else_bb: NodeId(2),
                },
            ),
            leaf(1, 1, MirrorTerm::Jump(NodeId(2))),
            merge,
            leaf(3, 1, MirrorTerm::Return),
            leaf(4, 1, MirrorTerm::Return),
        ],
    )
    .unwrap();
    let report = gndli_decomp::deopt::run_deopt_passes(&mut cd_cfg, None, &DeoptConfig::default());
    assert!(report.const_deprops_applied >= 1);
    assert_eq!(
        cd_cfg.get(NodeId(1)).unwrap().term,
        MirrorTerm::Jump(NodeId(3))
    );
}

#[test]
fn ast_polish_for_loop_strings_booleans_and_casts() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    {
        let mut tx = db.begin();
        tx.add_segment(
            Segment::initialized(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x4000, 14).unwrap(),
                Perms::READ,
                ".rodata",
                None,
                b"hello, %d!\n\0\0\0".to_vec(),
                prov(),
            )
            .unwrap(),
        )
        .unwrap();
        tx.commit().unwrap();
    }
    let view = db.view();

    let i32_t = AstType::sint(32);
    let mut func = AstFunc {
        name: "demo".to_string(),
        original_name: "demo".to_string(),
        entry: addr(0x1000),
        ret_ty: i32_t.clone(),
        ret_type_id: None,
        params: vec![AstVar {
            name: "n".to_string(),
            ty: i32_t.clone(),
            type_id: None,
            stack_offset: None,
        }],
        variadic: false,
        locals: vec![
            AstVar {
                name: "var_1".to_string(),
                ty: i32_t.clone(),
                type_id: None,
                stack_offset: None,
            },
            AstVar {
                name: "unused_local".to_string(),
                ty: i32_t.clone(),
                type_id: None,
                stack_offset: None,
            },
        ],
        body: vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: AstExpr::var("var_1", i32_t.clone(), Some(addr(0x1000))),
                    rhs: AstExpr::new(
                        AstExprKind::Cast {
                            target: i32_t.clone(),
                            expr: Box::new(AstExpr::int_lit(0, 32, true, None)),
                        },
                        i32_t.clone(),
                        None,
                    ),
                },
                Some(addr(0x1000)),
            ),
            AstStmt::new(
                AstStmtKind::While {
                    // `!(var_1 >= n) != 0` -> `var_1 < n`
                    cond: AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::Ne,
                            lhs: Box::new(AstExpr::new(
                                AstExprKind::Unary {
                                    op: AstUnaryOp::LogNot,
                                    arg: Box::new(AstExpr::new(
                                        AstExprKind::Binary {
                                            op: AstBinaryOp::Ge,
                                            lhs: Box::new(AstExpr::var(
                                                "var_1",
                                                i32_t.clone(),
                                                None,
                                            )),
                                            rhs: Box::new(AstExpr::var("n", i32_t.clone(), None)),
                                        },
                                        AstType::Bool,
                                        None,
                                    )),
                                },
                                AstType::Bool,
                                None,
                            )),
                            rhs: Box::new(AstExpr::int_lit(0, 32, true, None)),
                        },
                        AstType::Bool,
                        None,
                    ),
                    body: vec![
                        AstStmt::new(
                            AstStmtKind::Expr(AstExpr::new(
                                AstExprKind::Call {
                                    callee: Box::new(AstExpr::new(
                                        AstExprKind::Global {
                                            name: "printf".to_string(),
                                            addr: addr(0x2000),
                                        },
                                        AstType::Void,
                                        None,
                                    )),
                                    args: vec![
                                        AstExpr::int_lit(0x4000, 64, false, None),
                                        AstExpr::var("var_1", i32_t.clone(), None),
                                    ],
                                    target_addr: Some(addr(0x2000)),
                                },
                                i32_t.clone(),
                                Some(addr(0x1010)),
                            )),
                            Some(addr(0x1010)),
                        ),
                        AstStmt::new(
                            AstStmtKind::Assign {
                                lhs: AstExpr::var("var_1", i32_t.clone(), None),
                                rhs: AstExpr::new(
                                    AstExprKind::Binary {
                                        op: AstBinaryOp::Add,
                                        lhs: Box::new(AstExpr::var("var_1", i32_t.clone(), None)),
                                        rhs: Box::new(AstExpr::int_lit(1, 32, true, None)),
                                    },
                                    i32_t.clone(),
                                    None,
                                ),
                            },
                            Some(addr(0x1018)),
                        ),
                    ],
                },
                Some(addr(0x1004)),
            ),
            AstStmt::new(
                AstStmtKind::Return(Some(AstExpr::int_lit(0, 32, true, None))),
                Some(addr(0x1020)),
            ),
        ],
        lifted_op_count: 12,
        calling_conv: None,
        arity_mismatch_count: 0,
    };

    polish_ast(&mut func, Some(&view), &PolishConfig::default());
    let (c_code, smap) = emit_c_func(&func, &PrintCConfig::default());
    assert!(
        c_code.contains("for (int32_t i = 0; i < n; ++i)"),
        "got:\n{c_code}"
    );
    assert!(c_code.contains("\"hello, %d!\\n\""), "got:\n{c_code}");
    assert!(!c_code.contains("unused_local"));
    assert!(!c_code.contains("(int32_t)0"));
    assert!(smap.is_valid(c_code.len()));
    assert!(!smap.spans.is_empty());

    let (rs_code, rs_map) = emit_rs_func(&func);
    assert!(
        rs_code.contains("pub fn demo(n: i32) -> i32"),
        "got:\n{rs_code}"
    );
    assert!(rs_code.contains("for i in 0..n"), "got:\n{rs_code}");
    assert!(!rs_code.contains("wrapping_add"), "got:\n{rs_code}");
    assert!(rs_map.is_valid(rs_code.len()));

    let metrics = compute_metrics(&func, &c_code, 2);
    assert_eq!(metrics.cast_count, 0);
    assert_eq!(metrics.goto_count, 0);
    assert!(!metrics.collapsed_empty);

    // Byte-identical determinism across consecutive runs.
    let (c_code_2, smap_2) = emit_c_func(&func, &PrintCConfig::default());
    assert_eq!(c_code, c_code_2);
    assert_eq!(smap, smap_2);
}

#[test]
fn print_c_precedence_literals_and_escaping() {
    let i32_t = AstType::sint(32);
    let a = AstExpr::var("a", i32_t.clone(), None);
    let b = AstExpr::var("b", i32_t.clone(), None);
    let c = AstExpr::var("c", i32_t.clone(), None);

    let mul_add = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs: Box::new(a.clone()),
            rhs: Box::new(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Mul,
                    lhs: Box::new(b.clone()),
                    rhs: Box::new(c.clone()),
                },
                i32_t.clone(),
                None,
            )),
        },
        i32_t.clone(),
        None,
    );
    assert_eq!(format_c_expr(&mul_add), "a + b * c");

    let add_mul = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Mul,
            lhs: Box::new(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Add,
                    lhs: Box::new(a),
                    rhs: Box::new(b),
                },
                i32_t.clone(),
                None,
            )),
            rhs: Box::new(c),
        },
        i32_t,
        None,
    );
    assert_eq!(format_c_expr(&add_mul), "(a + b) * c");

    assert_eq!(
        format_c_int_literal(i64::MIN as u64 as u128, &AstType::sint(64)),
        "(-9223372036854775807LL - 1)"
    );
    assert_eq!(
        format_c_int_literal(i32::MIN as u32 as u128, &AstType::sint(32)),
        "(-2147483647 - 1)"
    );
    assert_eq!(format_c_int_literal(42, &AstType::uint(32)), "42U");
    assert_eq!(format_c_int_literal(42, &AstType::uint(64)), "42ULL");

    // Ensure `\x1b` followed by hex digit `a` is split across adjacent C11 string literals.
    assert_eq!(escape_c_string("\x1ba\n"), "\"\\x1b\" \"a\\n\"");
}

#[test]
fn calls_variadic_format_and_tarjan_scc() {
    assert_eq!(variadic_fmt_arg_index("printf"), Some(0));
    assert_eq!(variadic_fmt_arg_index("fprintf@plt"), Some(1));
    assert_eq!(variadic_fmt_arg_index("snprintf"), Some(2));
    assert!(!is_scanf_family("printf"));
    assert!(is_scanf_family("sscanf"));

    let tys = parse_format_string("%d %u %x %lld %zu %s %.2f %p %c %% %*s", false, 64);
    assert_eq!(tys.len(), 11);
    assert_eq!(tys[0], AstType::sint(32));
    assert_eq!(tys[1], AstType::uint(32));
    assert_eq!(tys[2], AstType::uint(32));
    assert_eq!(tys[3], AstType::sint(64));
    assert_eq!(tys[4], AstType::uint(64));
    assert_eq!(tys[5], AstType::c_str());
    assert_eq!(tys[6], AstType::Float { bits: 64 });
    assert_eq!(tys[7], AstType::const_ptr(AstType::Void));
    assert_eq!(tys[8], AstType::sint(32));
    assert_eq!(tys[9], AstType::sint(32)); // `*` width
    assert_eq!(tys[10], AstType::c_str());

    let scanf_tys = parse_format_string("%d %*d %lld", true, 64);
    assert_eq!(scanf_tys.len(), 2);
    assert_eq!(scanf_tys[0], AstType::ptr(AstType::sint(32)));
    assert_eq!(scanf_tys[1], AstType::ptr(AstType::sint(64)));

    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    {
        let mut tx = db.begin();
        tx.add_segment(
            Segment::initialized(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x5000, 6).unwrap(),
                Perms::READ,
                ".rodata",
                None,
                b"%d=%s\0".to_vec(),
                prov(),
            )
            .unwrap(),
        )
        .unwrap();
        tx.commit().unwrap();
    }
    let rec = recover_variadic_args(&db.view(), "printf", addr(0x5000), 64).unwrap();
    assert_eq!(rec.len(), 2);

    // Call graph: A -> B, B <-> C (SCC), C -> D (leaf). Wavefront must yield D, {B,C}, A.
    let (a, b, c, d) = (addr(0x10), addr(0x20), addr(0x30), addr(0x40));
    let mut cg: BTreeMap<Address, BTreeSet<Address>> = BTreeMap::new();
    cg.insert(a, [b].into_iter().collect());
    cg.insert(b, [c].into_iter().collect());
    cg.insert(c, [b, d].into_iter().collect());
    cg.insert(d, BTreeSet::new());
    let waves = tarjan_call_graph_wavefront(&cg);
    assert_eq!(waves, vec![vec![d], vec![b, c], vec![a]]);
}

#[test]
fn slice_respects_basic_block_boundaries() {
    let blocks = vec![
        SliceBlockDesc {
            id: BlockId(0),
            addr: addr(0x1000),
            bytes: 16,
            ops: 40,
            succs: vec![BlockId(1)],
        },
        SliceBlockDesc {
            id: BlockId(1),
            addr: addr(0x1010),
            bytes: 20,
            ops: 50,
            succs: vec![BlockId(2)],
        },
        SliceBlockDesc {
            id: BlockId(2),
            addr: addr(0x1024),
            bytes: 32,
            ops: 150, // single oversized block stays intact
            succs: vec![],
        },
    ];
    let slices = slice_blocks(
        &blocks,
        SliceBudget {
            max_bytes: Some(100),
            max_ops: Some(100),
        },
    );
    assert_eq!(slices.len(), 2);
    assert_eq!(slices[0].blocks, vec![BlockId(0), BlockId(1)]);
    assert_eq!(slices[0].external_out_edges, vec![BlockId(2)]);
    assert!(!slices[0].exceeds_single_block_budget);
    assert_eq!(slices[1].blocks, vec![BlockId(2)]);
    assert!(slices[1].exceeds_single_block_budget);
}

#[test]
fn export_tu_compiles_with_gcc_c11_and_accounts_f0() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    {
        let mut tx = db.begin();
        tx.add_segment(
            Segment::initialized(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x100).unwrap(),
                Perms::RX,
                ".text",
                None,
                vec![0x90; 0x100],
                prov(),
            )
            .unwrap(),
        )
        .unwrap();

        // Self-referential struct `Node { int32_t val; struct Node *next; }`.
        let i32_id = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: true,
            })
            .unwrap();
        let node_id = tx.declare_struct("Node");
        let node_ptr = tx
            .intern_type(TypeDef::Pointer {
                pointee: node_id,
                size: 8,
            })
            .unwrap();
        tx.define_struct(
            node_id,
            vec![
                FieldDef {
                    name: "val".to_string(),
                    offset: 0,
                    ty: i32_id,
                },
                FieldDef {
                    name: "next".to_string(),
                    offset: 8,
                    ty: node_ptr,
                },
            ],
            16,
            8,
            false,
        )
        .unwrap();

        let proto_id = tx
            .intern_type(TypeDef::FuncProto {
                ret: i32_id,
                params: vec![
                    ParamDef {
                        name: Some("x".to_string()),
                        ty: i32_id,
                    },
                    ParamDef {
                        name: Some("y".to_string()),
                        ty: i32_id,
                    },
                ],
                variadic: false,
                calling_conv: None,
            })
            .unwrap();

        tx.put_function(
            Function::new(FuncId(1), addr(0x1000), "add", prov()).with_signature(Some(proto_id)),
        )
        .unwrap();
        tx.put_function(
            Function::new(FuncId(2), addr(0x1040), "puts@plt", prov()).with_thunk(true),
        )
        .unwrap();
        tx.put_function(Function::new(FuncId(3), addr(0x1080), "_start", prov()))
            .unwrap();
        tx.put_symbol(Symbol {
            id: SymbolId(1),
            name: "g_counter".to_string(),
            addr: addr(0x2000),
            size: 4,
            kind: SymbolKind::Data,
            ty: Some(i32_id),
            provenance: prov(),
        })
        .unwrap();
        tx.commit().unwrap();
    }
    let view = db.view();

    let i32_t = AstType::sint(32);
    let add_fn = AstFunc {
        name: "add".to_string(),
        original_name: "add".to_string(),
        entry: addr(0x1000),
        ret_ty: i32_t.clone(),
        ret_type_id: None,
        params: vec![
            AstVar {
                name: "x".to_string(),
                ty: i32_t.clone(),
                type_id: None,
                stack_offset: None,
            },
            AstVar {
                name: "y".to_string(),
                ty: i32_t.clone(),
                type_id: None,
                stack_offset: None,
            },
        ],
        variadic: false,
        locals: Vec::new(),
        body: vec![AstStmt::new(
            AstStmtKind::Return(Some(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Add,
                    lhs: Box::new(AstExpr::var("x", i32_t.clone(), None)),
                    rhs: Box::new(AstExpr::var("y", i32_t.clone(), None)),
                },
                i32_t,
                None,
            ))),
            Some(addr(0x1000)),
        )],
        lifted_op_count: 5,
        calling_conv: None,
        arity_mismatch_count: 0,
    };

    let cfg = ExportConfig::default();
    let tu1 = export_tu(&view, std::slice::from_ref(&add_fn), &cfg).unwrap();
    let tu2 = export_tu(&view, &[add_fn], &cfg).unwrap();
    assert_eq!(tu1.header, tu2.header, "header must be byte-identical");
    assert_eq!(tu1.source, tu2.source, "source must be byte-identical");
    assert!(tu1.source.contains("struct Node;"));
    assert!(
        tu1.source
            .contains("int32_t gndli_add(int32_t x, int32_t y)")
    );
    assert_eq!(tu1.accounting.exported_count(), 1);
    assert_eq!(tu1.accounting.exempt_count(), 2);
    assert!(matches!(
        tu1.accounting.entries[&FuncId(2)].status,
        F0Status::Exempt {
            kind: ExemptionKind::Thunk,
            ..
        }
    ));
    assert!(matches!(
        tu1.accounting.entries[&FuncId(3)].status,
        F0Status::Exempt {
            kind: ExemptionKind::CompilerRuntime,
            ..
        }
    ));

    // Compile with `gcc -std=c11 -fsyntax-only -Wall -Werror` if available in PATH.
    if let Ok(status) = Command::new("gcc").arg("--version").output()
        && status.status.success()
    {
        let tmp = std::env::temp_dir().join(format!("gndli_decomp_tu_{}.c", std::process::id()));
        std::fs::write(&tmp, &tu1.source).unwrap();
        let out = Command::new("gcc")
            .args(["-std=c11", "-fsyntax-only", "-Wall", "-Wextra", "-Werror"])
            .arg(&tmp)
            .output()
            .unwrap();
        let _rm = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "gcc rejected exported TU:\n{}\n--- SOURCE ---\n{}",
            String::from_utf8_lossy(&out.stderr),
            tu1.source
        );
    }

    // Smoke-check `Region::Seq` flattening.
    let flat = Region::seq(vec![Region::Seq(vec![Region::Break]), Region::Continue]);
    assert!(matches!(flat, Region::Seq(items) if items.len() == 2));
}

#[test]
fn nested_loop_never_captures_outer_continue_and_all_gotos_defined() {
    // Outer loop header 0 -> if c0 then 1 else 5 (return)
    // Inner loop header 1 -> if c1 then 2 else 3
    // 2 -> if c2 then 0 (outer continue!) else 1 (inner continue)
    // 3 -> 4 (inner break -> outer latch) -> 0
    let cfg = CfgMirror::new(
        addr(0x1000),
        NodeId(0),
        vec![
            leaf(
                0,
                1,
                MirrorTerm::Branch {
                    cond: cond(0),
                    then_bb: NodeId(1),
                    else_bb: NodeId(5),
                },
            ),
            leaf(
                1,
                1,
                MirrorTerm::Branch {
                    cond: cond(1),
                    then_bb: NodeId(2),
                    else_bb: NodeId(3),
                },
            ),
            leaf(
                2,
                1,
                MirrorTerm::Branch {
                    cond: cond(2),
                    then_bb: NodeId(0),
                    else_bb: NodeId(1),
                },
            ),
            leaf(3, 1, MirrorTerm::Jump(NodeId(4))),
            leaf(4, 1, MirrorTerm::Jump(NodeId(0))),
            leaf(5, 1, MirrorTerm::Return),
        ],
    )
    .unwrap();

    let res = structure_cfg(&cfg, None, &StructuringConfig::default()).unwrap();
    // Every `Region::Goto(id)` MUST have a matching `Region::Label(id)` in `res.region`.
    let mut gotos = BTreeSet::new();
    let mut labels = BTreeSet::new();
    let mut stack = vec![&res.region];
    while let Some(r) = stack.pop() {
        match r {
            Region::Goto(id) => {
                gotos.insert(*id);
            }
            Region::Label(id) => {
                labels.insert(*id);
            }
            Region::Seq(items) => stack.extend(items.iter()),
            Region::IfThen { then_body, .. } => stack.push(then_body),
            Region::IfElse {
                then_body,
                else_body,
                ..
            } => {
                stack.push(then_body);
                stack.push(else_body);
            }
            Region::While { header, body, .. } => {
                if let Some(h) = header {
                    stack.push(h);
                }
                stack.push(body);
            }
            Region::DoWhile { body, .. } | Region::InfLoop { body } => stack.push(body),
            Region::For {
                init, step, body, ..
            } => {
                stack.push(init);
                stack.push(step);
                stack.push(body);
            }
            Region::Switch { arms, default, .. } => {
                for arm in arms {
                    stack.push(&arm.body);
                }
                if let Some(d) = default {
                    stack.push(d);
                }
            }
            _ => {}
        }
    }
    for g in gotos {
        assert!(labels.contains(&g), "dangling goto target {g:?}");
    }
}

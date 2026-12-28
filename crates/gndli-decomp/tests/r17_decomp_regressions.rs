// SPDX-License-Identifier: MIT OR Apache-2.0
//! R17–R18 regression tests for dense flow-bit & CFG-structuring scaling, sound unsigned
//! interval wrapping elision, acyclic/self-loop Rust state-machine elimination, `extern_c`
//! nested `Member(Index)` lvalue writes & width casts, local data `Global` materialization,
//! indirect-call `gndli_rd_*` unaligned scalar wrappers, and display-idiom soundness guards.

use std::time::Instant;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, Confidence, DEFAULT_RAM_SPACE, Endianness, Perms,
    ProgramDb, Provenance, ProvenanceKind, Segment, SymbolKind,
};
use gndli_decomp::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp, AstVar,
    PolishConfig, polish_ast,
};
use gndli_decomp::{
    CfgMirror, CondAtom, CondExpr, ExportRsOptions, MirrorNode, MirrorTerm, NodeId, PrintCConfig,
    PrintRsOptions, StructuringConfig, emit_c_func, emit_rs_func, emit_rs_func_with_opts,
    export_rs_tu, structure_cfg,
};

fn av(name: &str, ty: AstType) -> AstVar {
    AstVar {
        name: name.to_string(),
        ty,
        type_id: None,
        stack_offset: None,
    }
}

fn ev(name: &str, ty: AstType) -> AstExpr {
    AstExpr::var(name.to_string(), ty, None)
}

fn lit(v: u128, bits: u16, signed: bool) -> AstExpr {
    AstExpr::int_lit(v, bits, signed, None)
}

fn bin(op: AstBinaryOp, l: AstExpr, r: AstExpr, ty: AstType) -> AstExpr {
    AstExpr::new(
        AstExprKind::Binary {
            op,
            lhs: Box::new(l),
            rhs: Box::new(r),
        },
        ty,
        None,
    )
}

fn cast(target: AstType, expr: AstExpr) -> AstExpr {
    AstExpr::new(
        AstExprKind::Cast {
            target: target.clone(),
            expr: Box::new(expr),
        },
        target,
        None,
    )
}

fn st(kind: AstStmtKind) -> AstStmt {
    AstStmt::new(kind, None)
}

fn mk_func(
    name: &str,
    ret_ty: AstType,
    params: Vec<AstVar>,
    locals: Vec<AstVar>,
    body: Vec<AstStmt>,
) -> AstFunc {
    AstFunc {
        name: name.to_string(),
        original_name: name.to_string(),
        entry: Address::new(AddressSpaceId(0), 0x1000),
        ret_ty,
        ret_type_id: None,
        params,
        variadic: false,
        locals,
        body,
        lifted_op_count: 16,
        calling_conv: None,
        arity_mismatch_count: 0,
    }
}

#[test]
fn structure_cfg_and_polish_scale_on_large_functions() {
    let sp = AddressSpaceId(0);
    let n = 400u32;
    let mut nodes = Vec::with_capacity(n as usize + 1);
    for i in 0..n {
        let addr = Address::new(sp, 0x1000 + u64::from(i) * 4);
        let term = if i + 1 == n {
            MirrorTerm::Return
        } else if i % 4 == 0 && i + 2 < n {
            MirrorTerm::Branch {
                cond: CondExpr::Atom(CondAtom(i)),
                then_bb: NodeId(i + 1),
                else_bb: NodeId(i + 2),
            }
        } else {
            MirrorTerm::Jump(NodeId(i + 1))
        };
        nodes.push(MirrorNode::leaf(
            NodeId(i),
            gndli_ir::BlockId(u64::from(i)),
            addr,
            2,
            term,
        ));
    }
    let mirror = CfgMirror::new(Address::new(sp, 0x1000), NodeId(0), nodes).unwrap();
    let t0 = Instant::now();
    let res = structure_cfg(&mirror, None, &StructuringConfig::default()).unwrap();
    assert!(
        t0.elapsed().as_secs_f64() < 2.0,
        "400-node CFG structuring took too long: {:?}",
        t0.elapsed()
    );
    assert_eq!(res.stats.goto_count, 0);

    // 600-local AST with 150 branches & partial-register masks must polish well under 2s.
    let mut locals = Vec::new();
    let mut body = Vec::new();
    for i in 0..600usize {
        locals.push(av(&format!("v_{i}"), AstType::uint(64)));
    }
    for i in 0..150usize {
        let vn = format!("v_{i}");
        body.push(st(AstStmtKind::Label(format!("L_{i}"))));
        let mask_rhs = bin(
            AstBinaryOp::BitOr,
            bin(
                AstBinaryOp::BitAnd,
                ev(&vn, AstType::uint(64)),
                lit(0xffff_ffff_ffff_ff00, 64, false),
                AstType::uint(64),
            ),
            lit(1, 64, false),
            AstType::uint(64),
        );
        body.push(st(AstStmtKind::If {
            cond: bin(
                AstBinaryOp::Eq,
                ev("v_0", AstType::uint(64)),
                lit(i as u128, 64, false),
                AstType::Bool,
            ),
            then_body: vec![st(AstStmtKind::Assign {
                lhs: ev(&vn, AstType::uint(64)),
                rhs: mask_rhs,
            })],
            else_body: None,
        }));
    }
    body.push(st(AstStmtKind::Return(Some(ev("v_0", AstType::uint(64))))));
    let mut f = mk_func("big_polish", AstType::uint(64), Vec::new(), locals, body);
    let t1 = Instant::now();
    polish_ast(&mut f, None, &PolishConfig::default());
    assert!(
        t1.elapsed().as_secs_f64() < 2.0,
        "600-local polish_ast took too long: {:?}",
        t1.elapsed()
    );
}

#[test]
fn readable_rust_bounds_elide_safe_wrapping_and_keep_unsafe_wrapping() {
    let f = mk_func(
        "guarded_sub",
        AstType::uint(64),
        vec![
            av("len", AstType::uint(64)),
            av("off", AstType::uint(64)),
            av("x", AstType::uint(32)),
        ],
        Vec::new(),
        vec![
            st(AstStmtKind::If {
                cond: bin(
                    AstBinaryOp::Lt,
                    ev("len", AstType::uint(64)),
                    lit(16, 64, false),
                    AstType::Bool,
                ),
                then_body: vec![st(AstStmtKind::Return(Some(lit(0, 64, false))))],
                else_body: None,
            }),
            st(AstStmtKind::If {
                cond: bin(
                    AstBinaryOp::Lt,
                    ev("len", AstType::uint(64)),
                    ev("off", AstType::uint(64)),
                    AstType::Bool,
                ),
                then_body: vec![st(AstStmtKind::Return(Some(lit(1, 64, false))))],
                else_body: None,
            }),
            st(AstStmtKind::Assign {
                lhs: ev("x", AstType::uint(32)),
                rhs: bin(
                    AstBinaryOp::Add,
                    ev("x", AstType::uint(32)),
                    lit(15, 32, false),
                    AstType::uint(32),
                ),
            }),
            st(AstStmtKind::Return(Some(bin(
                AstBinaryOp::BitXor,
                bin(
                    AstBinaryOp::Sub,
                    ev("len", AstType::uint(64)),
                    ev("off", AstType::uint(64)),
                    AstType::uint(64),
                ),
                bin(
                    AstBinaryOp::BitXor,
                    bin(
                        AstBinaryOp::Sub,
                        ev("len", AstType::uint(64)),
                        lit(16, 64, false),
                        AstType::uint(64),
                    ),
                    cast(AstType::uint(64), ev("x", AstType::uint(32))),
                    AstType::uint(64),
                ),
                AstType::uint(64),
            )))),
        ],
    );
    let (rs, _) = emit_rs_func(&f);
    assert!(
        rs.contains("len - off"),
        "expected len - off without wrapping_sub:\n{rs}"
    );
    assert!(
        rs.contains("len - 16"),
        "expected len - 16 without wrapping_sub:\n{rs}"
    );
    assert!(
        rs.contains("x.wrapping_add(15)"),
        "unbounded x + 15 must retain wrapping_add:\n{rs}"
    );
}

#[test]
fn extern_c_rust_nested_member_index_lvalue_and_width_cast() {
    let node_ty = AstType::Named {
        name: "Node".to_string(),
        kind: "struct".to_string(),
        type_id: None,
    };
    let node_ptr = AstType::ptr(node_ty.clone());
    let indexed = AstExpr::new(
        AstExprKind::Index {
            base: Box::new(ev("p", node_ptr.clone())),
            index: Box::new(ev("i", AstType::uint(64))),
        },
        node_ty,
        None,
    );
    let lhs_val = AstExpr::new(
        AstExprKind::Member {
            base: Box::new(indexed),
            field: "value".to_string(),
            is_arrow: false,
        },
        AstType::uint(32),
        None,
    );
    let lhs_wide = AstExpr::new(
        AstExprKind::Member {
            base: Box::new(ev("p", node_ptr.clone())),
            field: "delta".to_string(),
            is_arrow: true,
        },
        AstType::uint(64),
        None,
    );
    let f = mk_func(
        "write_node",
        AstType::Void,
        vec![
            av("p", node_ptr),
            av("i", AstType::uint(64)),
            av("w", AstType::uint(64)),
        ],
        Vec::new(),
        vec![
            st(AstStmtKind::Assign {
                lhs: lhs_val,
                rhs: lit(42, 32, false),
            }),
            st(AstStmtKind::Assign {
                lhs: lhs_wide,
                rhs: ev("w", AstType::uint(64)),
            }),
        ],
    );
    let (rs, _) = emit_rs_func_with_opts(
        &f,
        &PrintRsOptions {
            extern_c: true,
            exact_wrapping: true,
            wrap_unsafe: true,
            ..PrintRsOptions::default()
        },
    );
    assert!(
        !rs.contains("read_unaligned"),
        "nested Member(Index) LHS must not emit read_unaligned copy:\n{rs}"
    );
    assert!(
        rs.contains("write_unaligned((&raw mut"),
        "expected raw-ptr write_unaligned on Member LHS:\n{rs}"
    );
    assert!(
        rs.contains("as *mut () as *mut u64"),
        "expected explicit width cast on 64-bit Member write_unaligned:\n{rs}"
    );
}

#[test]
fn export_rs_materializes_bare_local_data_global_instead_of_extern() {
    let mut db = ProgramDb::new(gndli_core::ArchId::X86_64, Endianness::Little);
    let sp = DEFAULT_RAM_SPACE;
    let prov = Provenance::new(ProvenanceKind::Loader, Confidence(10_000), 0, "test").unwrap();
    {
        let mut tx = db.begin();
        let mut data = vec![0u8; 32];
        data[16..24].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        let seg = Segment::initialized(
            AddrRange::from_len(sp, 0x2000, 32).unwrap(),
            Perms::READ,
            ".rodata",
            None,
            data,
            prov.clone(),
        )
        .unwrap();
        tx.add_segment(seg).unwrap();
        tx.add_symbol(
            "tlv.0",
            Address::new(sp, 0x2010),
            11,
            SymbolKind::Data,
            None,
            prov,
        )
        .unwrap();
        tx.commit().unwrap();
    }
    let view = db.view();

    let f = mk_func(
        "read_tlv",
        AstType::uint(64),
        Vec::new(),
        Vec::new(),
        vec![st(AstStmtKind::Return(Some(AstExpr::new(
            AstExprKind::Global {
                name: "tlv_0".to_string(),
                addr: Address::new(sp, 0x2010),
            },
            AstType::uint(64),
            None,
        ))))],
    );
    let tu = export_rs_tu(
        &view,
        &[f],
        &ExportRsOptions {
            emit_main_wrapper: false,
            ..ExportRsOptions::default()
        },
    )
    .unwrap();
    assert!(
        !tu.source.contains("static mut tlv_0"),
        "local data global must be materialized, not declared extern:\n{}",
        tu.source
    );
    assert!(
        tu.source.contains("gndli_rodata_2000"),
        "expected reference to materialized rodata span:\n{}",
        tu.source
    );
}

#[test]
fn indirect_call_unaligned_deref_arg_uses_gndli_rd_helper() {
    let deref_arg = AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg: Box::new(ev("p", AstType::ptr(AstType::uint(64)))),
        },
        AstType::uint(64),
        None,
    );
    let call = AstExpr::new(
        AstExprKind::Call {
            callee: Box::new(ev("fp", AstType::uint(64))),
            args: vec![lit(1, 64, false), deref_arg],
            target_addr: None,
        },
        AstType::uint(64),
        None,
    );
    let f = mk_func(
        "call_ind",
        AstType::uint(64),
        vec![
            av("fp", AstType::uint(64)),
            av("p", AstType::ptr(AstType::uint(64))),
        ],
        Vec::new(),
        vec![st(AstStmtKind::Return(Some(call)))],
    );
    let (c, _) = emit_c_func(
        &f,
        &PrintCConfig {
            unaligned_mem_access: true,
            ..PrintCConfig::default()
        },
    );
    assert!(
        c.contains("gndli_rd_u64("),
        "indirect call must wrap unaligned scalar deref arg in gndli_rd_u64:\n{c}"
    );
}

#[test]
fn rust_lowering_eliminates_dag_state_machine_and_negates_while_guard() {
    // Nested loop containing backward goto + forward jump to shared exit inside `else`
    // (mirrors `case_12` `lz77_compress` & `case_08` `12_state_machine`).
    let f = mk_func(
        "dag_sm",
        AstType::Void,
        vec![av("n", AstType::uint(32))],
        Vec::new(),
        vec![st(AstStmtKind::While {
            cond: bin(
                AstBinaryOp::Ge,
                ev("n", AstType::uint(32)),
                lit(2, 32, false),
                AstType::Bool,
            ),
            body: vec![
                st(AstStmtKind::Label("lbl_loop".to_string())),
                st(AstStmtKind::If {
                    cond: bin(
                        AstBinaryOp::Eq,
                        ev("n", AstType::uint(32)),
                        lit(5, 32, false),
                        AstType::Bool,
                    ),
                    then_body: vec![st(AstStmtKind::Continue)],
                    else_body: Some(vec![st(AstStmtKind::If {
                        cond: bin(
                            AstBinaryOp::Eq,
                            ev("n", AstType::uint(32)),
                            lit(3, 32, false),
                            AstType::Bool,
                        ),
                        then_body: vec![st(AstStmtKind::Break)],
                        else_body: None,
                    })]),
                }),
                st(AstStmtKind::Goto("lbl_loop".to_string())),
            ],
        })],
    );
    let (rs, _) = emit_rs_func(&f);
    assert!(
        !rs.contains("__cfg_state"),
        "expected zero __cfg_state after labeled-loop + DAG lowering:\n{rs}"
    );
    assert!(
        rs.contains("if n < 2") || rs.contains("if !(n >= 2)"),
        "expected negated while-guard exit (not empty if/else):\n{rs}"
    );
}

#[test]
fn monotone_loop_bounds_preserve_wrapping_on_wraparound_and_wide_cmp() {
    // `i = 0u8; do { i = i + 1; } while i != 0` wraps 255 + 1 -> 0; must keep `wrapping_add`.
    let f_wrap = mk_func(
        "wrap_u8",
        AstType::uint(8),
        Vec::new(),
        vec![av("i", AstType::uint(8))],
        vec![
            st(AstStmtKind::Assign {
                lhs: ev("i", AstType::uint(8)),
                rhs: lit(0, 8, false),
            }),
            st(AstStmtKind::DoWhile {
                body: vec![st(AstStmtKind::Assign {
                    lhs: ev("i", AstType::uint(8)),
                    rhs: bin(
                        AstBinaryOp::Add,
                        ev("i", AstType::uint(8)),
                        lit(1, 8, false),
                        AstType::uint(8),
                    ),
                })],
                cond: bin(
                    AstBinaryOp::Ne,
                    ev("i", AstType::uint(8)),
                    lit(0, 8, false),
                    AstType::Bool,
                ),
            }),
            st(AstStmtKind::Return(Some(ev("i", AstType::uint(8))))),
        ],
    );
    let (rs_wrap, _) = emit_rs_func(&f_wrap);
    assert!(
        rs_wrap.contains("wrapping_add(1)"),
        "post-step c1 == c0 wraparound loop must keep wrapping_add:\n{rs_wrap}"
    );

    // `i: u8` compared against `IntLit(0x105)` typed `u32` (never exits at 5); must keep wrapping_add.
    let f_wide = mk_func(
        "wide_cmp",
        AstType::uint(8),
        Vec::new(),
        vec![av("i", AstType::uint(8))],
        vec![
            st(AstStmtKind::Assign {
                lhs: ev("i", AstType::uint(8)),
                rhs: lit(0, 8, false),
            }),
            st(AstStmtKind::While {
                cond: bin(
                    AstBinaryOp::Ne,
                    ev("i", AstType::uint(8)),
                    lit(0x105, 32, false),
                    AstType::Bool,
                ),
                body: vec![st(AstStmtKind::Assign {
                    lhs: ev("i", AstType::uint(8)),
                    rhs: bin(
                        AstBinaryOp::Add,
                        ev("i", AstType::uint(8)),
                        lit(1, 8, false),
                        AstType::uint(8),
                    ),
                })],
            }),
            st(AstStmtKind::Return(Some(ev("i", AstType::uint(8))))),
        ],
    );
    let (rs_wide, _) = emit_rs_func(&f_wide);
    assert!(
        rs_wide.contains("wrapping_add(1)"),
        "wide u32 constant 0x105 comparison must not truncate to 5:\n{rs_wide}"
    );
}

#[test]
fn export_rs_does_not_rewrite_one_past_end_bare_global_deref() {
    let mut db = ProgramDb::new(gndli_core::ArchId::X86_64, Endianness::Little);
    let sp = DEFAULT_RAM_SPACE;
    let prov = Provenance::new(ProvenanceKind::Loader, Confidence(10_000), 0, "test").unwrap();
    {
        let mut tx = db.begin();
        let seg = Segment::initialized(
            AddrRange::from_len(sp, 0x2000, 16).unwrap(),
            Perms::READ,
            ".rodata",
            None,
            vec![0u8; 16],
            prov.clone(),
        )
        .unwrap();
        tx.add_segment(seg).unwrap();
        tx.add_symbol(
            "end_sym",
            Address::new(sp, 0x2010),
            4,
            SymbolKind::Data,
            None,
            prov,
        )
        .unwrap();
        tx.commit().unwrap();
    }
    let view = db.view();
    let f = mk_func(
        "read_end",
        AstType::uint(32),
        Vec::new(),
        Vec::new(),
        vec![st(AstStmtKind::Return(Some(AstExpr::new(
            AstExprKind::Global {
                name: "end_sym".to_string(),
                addr: Address::new(sp, 0x2010),
            },
            AstType::uint(32),
            None,
        ))))],
    );
    let tu = export_rs_tu(
        &view,
        &[f],
        &ExportRsOptions {
            emit_main_wrapper: false,
            ..ExportRsOptions::default()
        },
    )
    .unwrap();
    let fn_body = tu.source.split("fn gndli_read_end").nth(1).unwrap();
    assert!(
        fn_body.contains("end_sym") && !fn_body.contains("gndli_rodata_2000"),
        "one-past-the-end bare Global deref must not be rewritten into span:\n{fn_body}"
    );
}

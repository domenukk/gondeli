// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unit regression tests for Wave-10 IR, typing, spill-promotion, biased-pointer, split-u64,
//! CFG/goto-elimination, expression-simplification, C11 printing, and `#1178` MINOR soundness.

use gndli_core::{Address, ArchId, Endianness, FieldDef, ProgramDb, TypeDef};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp, AstVar,
    MAX_AST_DEPTH,
};
use crate::print_c::{PrintCConfig, emit_c_func};

fn v(name: &str, ty: AstType) -> AstExpr {
    AstExpr::var(name.to_string(), ty, None)
}

fn lit(val: u128, bits: u16, signed: bool) -> AstExpr {
    AstExpr::int_lit(val, bits, signed, None)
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

fn bin(op: AstBinaryOp, lhs: AstExpr, rhs: AstExpr, ty: AstType) -> AstExpr {
    AstExpr::new(
        AstExprKind::Binary {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        },
        ty,
        None,
    )
}

fn deref(arg: AstExpr, ty: AstType) -> AstExpr {
    AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg: Box::new(arg),
        },
        ty,
        None,
    )
}

fn addr_of(arg: AstExpr, ty: AstType) -> AstExpr {
    AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg: Box::new(arg),
        },
        ty,
        None,
    )
}

fn assign(lhs: AstExpr, rhs: AstExpr) -> AstStmt {
    AstStmt::new(AstStmtKind::Assign { lhs, rhs }, None)
}

fn vdecl(name: &str, ty: AstType, init: AstExpr) -> AstStmt {
    AstStmt::new(
        AstStmtKind::VarDecl {
            var: vd(name, ty),
            init: Some(init),
        },
        None,
    )
}

fn vd(name: &str, ty: AstType) -> AstVar {
    AstVar {
        name: name.to_string(),
        ty,
        type_id: None,
        stack_offset: None,
    }
}

fn mk_fn(params: Vec<AstVar>, locals: Vec<AstVar>, ret_ty: AstType, body: Vec<AstStmt>) -> AstFunc {
    AstFunc {
        name: "f".to_string(),
        original_name: "f".to_string(),
        entry: Address::new(gndli_core::DEFAULT_RAM_SPACE, 0x1000),
        ret_ty,
        ret_type_id: None,
        params,
        variadic: false,
        locals,
        body,
        lifted_op_count: 1,
        calling_conv: None,
        arity_mismatch_count: 0,
    }
}

fn sf_local(len: u64) -> AstVar {
    vd(
        "stack_frame",
        AstType::Array {
            elem: Box::new(AstType::uint(8)),
            len,
        },
    )
}

fn sf_add(off: u64, ptr_bits: u16) -> AstExpr {
    bin(
        AstBinaryOp::Add,
        v(
            "stack_frame",
            AstType::Array {
                elem: Box::new(AstType::uint(8)),
                len: 384,
            },
        ),
        lit(u128::from(off), ptr_bits, false),
        AstType::ptr(AstType::uint(8)),
    )
}

#[test]
fn w10_minor1_simplify_deref_addr_forwards_is_lhs() {
    let sty = AstType::Named {
        kind: "struct".to_string(),
        name: "S".to_string(),
        type_id: None,
    };
    let const_sp = AstType::const_ptr(sty.clone());
    let mut_sp = AstType::ptr(sty.clone());
    let lhs_member = AstExpr::new(
        AstExprKind::Member {
            base: Box::new(deref(
                cast(mut_sp.clone(), v("p", const_sp.clone())),
                sty.clone(),
            )),
            field: "x".to_string(),
            is_arrow: false,
        },
        AstType::uint(32),
        None,
    );
    let rhs_member = lhs_member.clone();
    let arr_ty = AstType::Array {
        elem: Box::new(AstType::uint(32)),
        len: 4,
    };
    let const_ap = AstType::const_ptr(arr_ty.clone());
    let mut_ap = AstType::ptr(arr_ty.clone());
    let lhs_idx = AstExpr::new(
        AstExprKind::Index {
            base: Box::new(deref(cast(mut_ap, v("ap", const_ap.clone())), arr_ty)),
            index: Box::new(lit(0, 32, false)),
        },
        AstType::uint(32),
        None,
    );
    let mut f = mk_fn(
        vec![vd("p", const_sp), vd("ap", const_ap)],
        vec![],
        AstType::uint(32),
        vec![
            assign(lhs_member, lit(1, 32, false)),
            assign(lhs_idx, lit(2, 32, false)),
            AstStmt::new(AstStmtKind::Return(Some(rhs_member)), None),
        ],
    );
    crate::display_refine::simplify_deref_addr(&mut f);
    // LHS member & index MUST retain the non-const cast; RHS read may strip it.
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    let lines: Vec<&str> = c.lines().collect();
    assert!(
        lines
            .iter()
            .any(|l| l.contains("= 1;") && l.contains("(struct S *)p")),
        "stripped const-away cast on LHS Member: {c}"
    );
    assert!(
        lines
            .iter()
            .any(|l| l.contains("= 2;") && l.contains("ap") && l.contains("(*)[4])")),
        "stripped const-away cast on LHS Index: {c}"
    );
    assert!(
        lines
            .iter()
            .any(|l| l.contains("return") && !l.contains("(struct S *)p")),
        "expected RHS read to drop redundant cast: {c}"
    );
}

#[test]
fn w10_minor3_is_const_lvalue_nested_member_and_array() {
    let db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let view = db.view();
    let inner_ty = AstType::Named {
        kind: "struct".to_string(),
        name: "Inner".to_string(),
        type_id: None,
    };
    let outer_ty = AstType::Named {
        kind: "struct".to_string(),
        name: "Outer".to_string(),
        type_id: None,
    };
    let cp = AstType::const_ptr(outer_ty);
    let a = AstExpr::new(
        AstExprKind::Member {
            base: Box::new(v("p", cp.clone())),
            field: "a".to_string(),
            is_arrow: true,
        },
        inner_ty,
        None,
    );
    let b = AstExpr::new(
        AstExprKind::Member {
            base: Box::new(a),
            field: "b".to_string(),
            is_arrow: false,
        },
        AstType::uint(32),
        None,
    );
    let addr_b = cast(
        AstType::uint(64),
        addr_of(b, AstType::ptr(AstType::uint(32))),
    );
    let mut f = mk_fn(
        vec![vd("p", cp)],
        vec![],
        AstType::uint(32),
        vec![
            vdecl("q", AstType::uint(64), addr_b),
            AstStmt::new(
                AstStmtKind::Return(Some(deref(
                    cast(
                        AstType::const_ptr(AstType::uint(32)),
                        v("q", AstType::uint(64)),
                    ),
                    AstType::uint(32),
                ))),
                None,
            ),
        ],
    );
    crate::display_type_opt::retype_ptr_only_int_locals(&mut f, &view);
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(
        c.contains("const uint32_t *q"),
        "nested &const_p->a.b lost const qualifier: {c}"
    );
}

#[test]
fn w10_spill_promote_preserves_ptr_and_rejects_overlap_or_escape() {
    // 1. Clean 32-bit pointer spill via alias `p = (uint32_t **)(stack_frame + 196)`.
    let u32p = AstType::ptr(AstType::uint(32));
    let u32pp = AstType::ptr(u32p.clone());
    let mut f = mk_fn(
        vec![vd("dist", u32p.clone())],
        vec![sf_local(384)],
        u32p.clone(),
        vec![
            vdecl("slot", u32pp.clone(), cast(u32pp.clone(), sf_add(196, 32))),
            assign(
                deref(
                    cast(u32p.clone(), v("slot", u32pp.clone())),
                    AstType::uint(32),
                ),
                cast(AstType::uint(32), v("dist", u32p.clone())),
            ),
            assign(
                v("dist", u32p.clone()),
                bin(
                    AstBinaryOp::Add,
                    v("dist", u32p.clone()),
                    lit(4, 32, false),
                    u32p.clone(),
                ),
            ),
            assign(
                v("dist", u32p.clone()),
                cast(
                    u32p.clone(),
                    deref(cast(u32p.clone(), v("slot", u32pp)), AstType::uint(32)),
                ),
            ),
            AstStmt::new(AstStmtKind::Return(Some(v("dist", u32p.clone()))), None),
        ],
    );
    crate::display_spill_promote::promote_stack_frame_spills(&mut f, 4);
    assert!(
        f.locals.iter().any(|l| l.name == "spill_1" && l.ty == u32p),
        "expected pointer-typed spill_1, got: {:?}",
        f.locals
    );
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(!c.contains("stack_frame + 196"), "spill not promoted: {c}");

    // 2. Overlapping accesses [16, 20) and [18, 22) must fail closed.
    let mut ov = mk_fn(
        vec![],
        vec![sf_local(384)],
        AstType::uint(32),
        vec![
            assign(
                deref(cast(u32p.clone(), sf_add(16, 32)), AstType::uint(32)),
                lit(1, 32, false),
            ),
            AstStmt::new(
                AstStmtKind::Return(Some(deref(
                    cast(u32p.clone(), sf_add(18, 32)),
                    AstType::uint(32),
                ))),
                None,
            ),
        ],
    );
    crate::display_spill_promote::promote_stack_frame_spills(&mut ov, 4);
    assert!(!ov.locals.iter().any(|l| l.name.starts_with("spill_")));

    // 3. Address-taken `&(*(u32 *)(stack_frame + 16))` must fail closed.
    let mut esc = mk_fn(
        vec![],
        vec![sf_local(384)],
        u32p.clone(),
        vec![
            assign(
                deref(cast(u32p.clone(), sf_add(16, 32)), AstType::uint(32)),
                lit(1, 32, false),
            ),
            AstStmt::new(
                AstStmtKind::Return(Some(addr_of(
                    deref(cast(u32p.clone(), sf_add(16, 32)), AstType::uint(32)),
                    u32p,
                ))),
                None,
            ),
        ],
    );
    crate::display_spill_promote::promote_stack_frame_spills(&mut esc, 4);
    assert!(!esc.locals.iter().any(|l| l.name.starts_with("spill_")));
}

#[test]
fn w10_aligned_ptr_mask_folds_aligned_and_rejects_unaligned() {
    let u32p = AstType::ptr(AstType::uint(32));
    let mask = 0xffff_ffff_ffff_fff8u128;
    let make = |init_off: u64| {
        let upd = cast(
            u32p.clone(),
            bin(
                AstBinaryOp::BitAnd,
                bin(
                    AstBinaryOp::Add,
                    cast(AstType::uint(64), v("p", u32p.clone())),
                    lit(11, 64, false),
                    AstType::uint(64),
                ),
                lit(mask, 64, false),
                AstType::uint(64),
            ),
        );
        mk_fn(
            vec![],
            vec![sf_local(384)],
            u32p.clone(),
            vec![
                vdecl("p", u32p.clone(), cast(u32p.clone(), sf_add(init_off, 64))),
                assign(v("p", u32p.clone()), upd),
                AstStmt::new(AstStmtKind::Return(Some(v("p", u32p.clone()))), None),
            ],
        )
    };
    let mut ok = make(256);
    crate::display_align_opt::fold_aligned_ptr_masks(&mut ok, 8, ArchId::Aarch64);
    let (c_ok, _) = emit_c_func(&ok, &PrintCConfig::default());
    assert!(
        !c_ok.contains("fffffff8"),
        "aligned mask not folded: {c_ok}"
    );
    assert!(c_ok.contains("p += 2;"), "expected scaled +2 step: {c_ok}");

    let mut bad = make(252);
    crate::display_align_opt::fold_aligned_ptr_masks(&mut bad, 8, ArchId::Aarch64);
    let (c_bad, _) = emit_c_func(&bad, &PrintCConfig::default());
    assert!(
        c_bad.contains("fffffff8"),
        "unaligned base was unsoundly folded: {c_bad}"
    );
}

#[test]
fn w10_biased_ptr_rejects_sub_ptr_width_unsigned_wrap() {
    let u8p = AstType::ptr(AstType::uint(8));
    let make = |idx_ty: AstType| {
        mk_fn(
            vec![vd("dst", u8p.clone()), vd("i", idx_ty.clone())],
            vec![],
            AstType::Void,
            vec![
                vdecl(
                    "p",
                    u8p.clone(),
                    bin(
                        AstBinaryOp::Sub,
                        v("dst", u8p.clone()),
                        lit(2, 64, false),
                        u8p.clone(),
                    ),
                ),
                assign(
                    AstExpr::new(
                        AstExprKind::Index {
                            base: Box::new(v("p", u8p.clone())),
                            index: Box::new(v("i", idx_ty)),
                        },
                        AstType::uint(8),
                        None,
                    ),
                    lit(7, 8, false),
                ),
            ],
        )
    };
    let db64 = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut f_u32 = make(AstType::uint(32));
    crate::display_bias_opt::run_bias_and_pair_opts(&mut f_u32, &db64.view());
    let (c_u32, _) = emit_c_func(&f_u32, &PrintCConfig::default());
    assert!(
        c_u32.contains("dst - 2"),
        "64-bit target folded u32 index (wrap risk): {c_u32}"
    );

    let mut f_u64 = make(AstType::uint(64));
    crate::display_bias_opt::run_bias_and_pair_opts(&mut f_u64, &db64.view());
    let (c_u64, _) = emit_c_func(&f_u64, &PrintCConfig::default());
    assert!(
        c_u64.contains("dst[i - 2] = 7;"),
        "expected dst[i - 2] on u64 index: {c_u64}"
    );
}

#[test]
fn w10_split_u64_pair_folds_le_and_skips_be() {
    let u64p = AstType::ptr(AstType::uint(64));
    let u32p = AstType::ptr(AstType::uint(32));
    let u8p = AstType::ptr(AstType::uint(8));
    let make = || {
        let sum = bin(
            AstBinaryOp::Add,
            v("a", AstType::uint(64)),
            v("b", AstType::uint(64)),
            AstType::uint(64),
        );
        mk_fn(
            vec![
                vd("p", u64p.clone()),
                vd("a", AstType::uint(64)),
                vd("b", AstType::uint(64)),
            ],
            vec![],
            AstType::uint(64),
            vec![
                vdecl(
                    "phi",
                    u8p.clone(),
                    cast(
                        u8p.clone(),
                        bin(
                            AstBinaryOp::Add,
                            cast(AstType::uint(32), v("p", u64p.clone())),
                            lit(4, 32, false),
                            AstType::uint(32),
                        ),
                    ),
                ),
                vdecl("lo", AstType::uint(64), sum.clone()),
                vdecl(
                    "hi",
                    AstType::uint(64),
                    cast(
                        AstType::uint(32),
                        bin(AstBinaryOp::Shr, sum, lit(32, 32, false), AstType::uint(64)),
                    ),
                ),
                assign(
                    deref(cast(u32p.clone(), v("p", u64p.clone())), AstType::uint(32)),
                    v("lo", AstType::uint(64)),
                ),
                assign(
                    deref(cast(u32p.clone(), v("phi", u8p.clone())), AstType::uint(32)),
                    v("hi", AstType::uint(64)),
                ),
                AstStmt::new(
                    AstStmtKind::Return(Some(bin(
                        AstBinaryOp::BitOr,
                        bin(
                            AstBinaryOp::Shl,
                            v("hi", AstType::uint(64)),
                            lit(32, 32, false),
                            AstType::uint(64),
                        ),
                        cast(AstType::uint(32), v("lo", AstType::uint(64))),
                        AstType::uint(64),
                    ))),
                    None,
                ),
            ],
        )
    };
    let db_le = ProgramDb::new(ArchId::Arm, Endianness::Little);
    let mut f_le = make();
    crate::display_bias_opt::run_bias_and_pair_opts(&mut f_le, &db_le.view());
    let (c_le, _) = emit_c_func(&f_le, &PrintCConfig::default());
    assert!(
        c_le.contains("*p = lo;") && c_le.contains("return lo;") && !c_le.contains("phi"),
        "LE split u64 store/recombine not folded: {c_le}"
    );

    let db_be = ProgramDb::new(ArchId::Arm, Endianness::Big);
    let mut f_be = make();
    crate::display_bias_opt::run_bias_and_pair_opts(&mut f_be, &db_be.view());
    let (c_be, _) = emit_c_func(&f_be, &PrintCConfig::default());
    assert!(
        c_be.contains("phi"),
        "BE split u64 must not fold as LE: {c_be}"
    );
}

#[test]
fn w10_flow_const_prune_and_nan_safe_negate() {
    // `if (x) { return 1; } else { if (x != 1) { return 2; } return 3; }` -> drops `if (x != 1)`.
    let mut f = mk_fn(
        vec![vd("x", AstType::uint(64))],
        vec![],
        AstType::uint(32),
        vec![AstStmt::new(
            AstStmtKind::If {
                cond: v("x", AstType::uint(64)),
                then_body: vec![AstStmt::new(
                    AstStmtKind::Return(Some(lit(1, 32, false))),
                    None,
                )],
                else_body: Some(vec![
                    AstStmt::new(
                        AstStmtKind::If {
                            cond: bin(
                                AstBinaryOp::Ne,
                                v("x", AstType::uint(64)),
                                lit(1, 64, false),
                                AstType::Bool,
                            ),
                            then_body: vec![AstStmt::new(
                                AstStmtKind::Return(Some(lit(2, 32, false))),
                                None,
                            )],
                            else_body: None,
                        },
                        None,
                    ),
                    AstStmt::new(AstStmtKind::Return(Some(lit(3, 32, false))), None),
                ]),
            },
            None,
        )],
    );
    assert!(crate::strip_goto_const::prune_flow_const_branches(&mut f));
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(!c.contains("x != 1"), "dead check x != 1 survived: {c}");

    // Label inside else must clear `x == 0` fact.
    let mut fl = mk_fn(
        vec![vd("x", AstType::uint(64))],
        vec![],
        AstType::uint(32),
        vec![AstStmt::new(
            AstStmtKind::If {
                cond: v("x", AstType::uint(64)),
                then_body: vec![AstStmt::new(AstStmtKind::Goto("L".to_string()), None)],
                else_body: Some(vec![
                    AstStmt::new(AstStmtKind::Label("L".to_string()), None),
                    AstStmt::new(
                        AstStmtKind::If {
                            cond: bin(
                                AstBinaryOp::Ne,
                                v("x", AstType::uint(64)),
                                lit(1, 64, false),
                                AstType::Bool,
                            ),
                            then_body: vec![AstStmt::new(
                                AstStmtKind::Return(Some(lit(2, 32, false))),
                                None,
                            )],
                            else_body: None,
                        },
                        None,
                    ),
                ]),
            },
            None,
        )],
    );
    assert!(!crate::strip_goto_const::prune_flow_const_branches(&mut fl));

    // `safe_negate_cond` preserves NaN for float `<`.
    let fcmp = bin(
        AstBinaryOp::Lt,
        v("a", AstType::Float { bits: 64 }),
        v("b", AstType::Float { bits: 64 }),
        AstType::Bool,
    );
    let neg = crate::strip_goto_const::safe_negate_cond(fcmp);
    assert!(matches!(
        neg.kind,
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            ..
        }
    ));
}

#[test]
fn w10_expr_simplify_signedness_and_depth_guard() {
    let db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let view = db.view();
    // Unsigned `(u << 5) + u` -> `u * 33`; signed `(s << 5) + s` stays untouched (no UB!).
    // `(uint32_t)s == 4` -> `s == 4`; `(uint32_t)s == 0x80000000` stays cast!
    let mut f = mk_fn(
        vec![vd("u", AstType::uint(32)), vd("s", AstType::sint(32))],
        vec![],
        AstType::uint(32),
        vec![
            vdecl(
                "r1",
                AstType::uint(32),
                bin(
                    AstBinaryOp::Add,
                    bin(
                        AstBinaryOp::Shl,
                        v("u", AstType::uint(32)),
                        lit(5, 32, false),
                        AstType::uint(32),
                    ),
                    v("u", AstType::uint(32)),
                    AstType::uint(32),
                ),
            ),
            vdecl(
                "r2",
                AstType::sint(32),
                bin(
                    AstBinaryOp::Add,
                    bin(
                        AstBinaryOp::Shl,
                        v("s", AstType::sint(32)),
                        lit(5, 32, false),
                        AstType::sint(32),
                    ),
                    v("s", AstType::sint(32)),
                    AstType::sint(32),
                ),
            ),
            AstStmt::new(
                AstStmtKind::If {
                    cond: bin(
                        AstBinaryOp::Eq,
                        cast(AstType::uint(32), v("s", AstType::sint(32))),
                        lit(4, 32, false),
                        AstType::Bool,
                    ),
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Return(Some(v("r1", AstType::uint(32)))),
                        None,
                    )],
                    else_body: None,
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::If {
                    cond: bin(
                        AstBinaryOp::Eq,
                        cast(AstType::uint(32), v("s", AstType::sint(32))),
                        lit(0x8000_0000, 32, false),
                        AstType::Bool,
                    ),
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Return(Some(lit(0, 32, false))),
                        None,
                    )],
                    else_body: None,
                },
                None,
            ),
            AstStmt::new(AstStmtKind::Return(Some(v("r2", AstType::sint(32)))), None),
        ],
    );
    crate::display_expr_extra::run_extra_display_cleanups(&mut f, &view);
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(c.contains("u * 33"), "unsigned *33 not folded: {c}");
    assert!(!c.contains("s * 33"), "signed *33 unsoundly folded: {c}");
    assert!(
        c.contains("if (s == 4)"),
        "nonneg i32 eq cast not peeled: {c}"
    );
    assert!(
        c.contains("(uint32_t)s == 0x80000000"),
        "high-bit i32 eq cast unsoundly peeled: {c}"
    );

    // Deep AST fails closed without panicking.
    let mut deep = vec![AstStmt::new(
        AstStmtKind::Return(Some(lit(0, 32, false))),
        None,
    )];
    for _ in 0..(MAX_AST_DEPTH - 20) {
        deep = vec![AstStmt::new(AstStmtKind::Block(deep), None)];
    }
    let mut df = mk_fn(vec![], vec![sf_local(64)], AstType::uint(32), deep);
    crate::display_spill_promote::promote_stack_frame_spills(&mut df, 8);
    assert!(!crate::strip_goto_const::prune_flow_const_branches(&mut df));
}

#[test]
fn w10_subint_promo_char_lit_and_guarded_var_shift() {
    // `u8 << 16` may drop `(uint32_t)` in safe context; `u8 << 24` MUST keep `(uint32_t)`.
    let f = mk_fn(
        vec![
            vd("b", AstType::uint(8)),
            vd("dst", AstType::c_mut_str()),
            vd("raw", AstType::ptr(AstType::uint(8))),
        ],
        vec![],
        AstType::uint(32),
        vec![
            assign(
                AstExpr::new(
                    AstExprKind::Index {
                        base: Box::new(v("dst", AstType::c_mut_str())),
                        index: Box::new(lit(0, 32, false)),
                    },
                    AstType::sint(8),
                    None,
                ),
                lit(61, 8, false),
            ),
            assign(
                AstExpr::new(
                    AstExprKind::Index {
                        base: Box::new(v("raw", AstType::ptr(AstType::uint(8)))),
                        index: Box::new(lit(0, 32, false)),
                    },
                    AstType::uint(8),
                    None,
                ),
                lit(61, 8, false),
            ),
            vdecl(
                "lo",
                AstType::uint(32),
                bin(
                    AstBinaryOp::Shl,
                    cast(AstType::uint(32), v("b", AstType::uint(8))),
                    lit(16, 32, false),
                    AstType::uint(32),
                ),
            ),
            AstStmt::new(
                AstStmtKind::Return(Some(bin(
                    AstBinaryOp::BitOr,
                    bin(
                        AstBinaryOp::Shl,
                        cast(AstType::uint(32), v("b", AstType::uint(8))),
                        lit(24, 32, false),
                        AstType::uint(32),
                    ),
                    v("lo", AstType::uint(32)),
                    AstType::uint(32),
                ))),
                None,
            ),
        ],
    );
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(
        c.contains("dst[0] = '=';"),
        "expected char lit on char*: {c}"
    );
    assert!(
        c.contains("raw[0] = 61;"),
        "uint8_t* should stay numeric: {c}"
    );
    assert!(
        c.contains("lo = b << 16;"),
        "expected u8<<16 cast peeled: {c}"
    );
    assert!(
        c.contains("(uint32_t)b << 24"),
        "u8<<24 must retain (uint32_t) to avoid signed-int UB: {c}"
    );

    // Guarded variable shift in `unaligned_mem_access` mode.
    let sf = mk_fn(
        vec![vd("x", AstType::uint(32)), vd("k", AstType::uint(8))],
        vec![],
        AstType::uint(32),
        vec![AstStmt::new(
            AstStmtKind::Return(Some(bin(
                AstBinaryOp::Shl,
                v("x", AstType::uint(32)),
                v("k", AstType::uint(8)),
                AstType::uint(32),
            ))),
            None,
        )],
    );
    let (cs, _) = emit_c_func(
        &sf,
        &PrintCConfig {
            unaligned_mem_access: true,
            ..PrintCConfig::default()
        },
    );
    assert!(cs.contains(">= 32ULL ? 0U"), "expected guarded shift: {cs}");
}

#[test]
fn w10_ir_meet_type_preserves_struct_ptr_over_offset0_scalar_ptr() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut tx = db.begin();
    let u32_id = tx
        .intern_type(TypeDef::Int {
            bits: 32,
            signed: false,
        })
        .expect("u32");
    let u32p_id = tx
        .intern_type(TypeDef::Pointer {
            pointee: u32_id,
            size: 8,
        })
        .expect("u32*");
    let node_id = tx
        .intern_type(TypeDef::Struct {
            name: "Node".to_string(),
            size: 16,
            align: 8,
            is_packed: false,
            fields: vec![FieldDef {
                name: "value".to_string(),
                offset: 0,
                ty: u32_id,
            }],
        })
        .expect("Node");
    tx.commit().expect("commit");
    let view = db.view();
    let store = view.types();
    let node_ptr = gndli_ir::InferredType::Ptr(Box::new(gndli_ir::InferredType::Concrete(node_id)));
    let scalar_ptr = gndli_ir::InferredType::Concrete(u32p_id);
    assert_eq!(
        gndli_ir::meet_type(&node_ptr, &scalar_ptr, gndli_ir::TypeLock::Soft, store),
        None,
        "struct pointer was downgraded to offset-0 uint32_t*"
    );
    assert_eq!(
        gndli_ir::meet_type(&scalar_ptr, &node_ptr, gndli_ir::TypeLock::Soft, store),
        Some(node_ptr),
        "offset-0 uint32_t* should upgrade to struct pointer"
    );
}

#[test]
fn w10_mod8_neg_offset_guard_prunes_aligned_and_rejects_unaligned() {
    let make = |init_val: u128| {
        mk_fn(
            vec![],
            vec![vd("y", AstType::uint(32))],
            AstType::uint(32),
            vec![
                vdecl("x", AstType::uint(32), lit(init_val, 32, false)),
                AstStmt::new(
                    AstStmtKind::If {
                        cond: bin(
                            AstBinaryOp::BitAnd,
                            bin(
                                AstBinaryOp::Shr,
                                v("x", AstType::uint(32)),
                                lit(31, 32, false),
                                AstType::uint(32),
                            ),
                            lit(1, 32, false),
                            AstType::uint(32),
                        ),
                        then_body: vec![
                            assign(
                                v("y", AstType::uint(32)),
                                bin(
                                    AstBinaryOp::Add,
                                    v("x", AstType::uint(32)),
                                    lit(8, 32, false),
                                    AstType::uint(32),
                                ),
                            ),
                            AstStmt::new(
                                AstStmtKind::If {
                                    cond: bin(
                                        AstBinaryOp::Le,
                                        cast(AstType::sint(32), v("y", AstType::uint(32))),
                                        lit(0, 32, true),
                                        AstType::Bool,
                                    ),
                                    then_body: vec![AstStmt::new(
                                        AstStmtKind::Return(Some(lit(1, 32, false))),
                                        None,
                                    )],
                                    else_body: Some(vec![AstStmt::new(
                                        AstStmtKind::Return(Some(lit(99, 32, false))),
                                        None,
                                    )]),
                                },
                                None,
                            ),
                        ],
                        else_body: None,
                    },
                    None,
                ),
                AstStmt::new(AstStmtKind::Return(Some(lit(0, 32, false))), None),
            ],
        )
    };
    // -56 (0xffffffc8) is 0 mod 8 -> `y <= 0` is always true, `return 99` is pruned.
    let mut ok = make(0xffff_ffc8);
    assert!(crate::display_align_opt::prune_mod8_neg_offset_guards(
        &mut ok
    ));
    let (c_ok, _) = emit_c_func(&ok, &PrintCConfig::default());
    assert!(!c_ok.contains("99"), "dead mod8 branch kept: {c_ok}");

    // -4 (0xfffffffc) is NOT 0 mod 8 -> `y = 4 > 0`, MUST NOT prune `return 99`!
    let mut bad = make(0xffff_fffc);
    assert!(!crate::display_align_opt::prune_mod8_neg_offset_guards(
        &mut bad
    ));
    let (c_bad, _) = emit_c_func(&bad, &PrintCConfig::default());
    assert!(
        c_bad.contains("99"),
        "non-mod8 branch unsoundly pruned: {c_bad}"
    );
}

#[test]
fn w10_hi64_u128_collapse_and_unqual_ptr_cmp() {
    let hi_val = bin(
        AstBinaryOp::BitOr,
        lit(0x1234, 128, false),
        bin(
            AstBinaryOp::Shl,
            cast(AstType::uint(128), v("x", AstType::uint(64))),
            lit(64, 32, false),
            AstType::uint(128),
        ),
        AstType::uint(128),
    );
    let mut f = mk_fn(
        vec![vd("x", AstType::uint(64))],
        vec![],
        AstType::uint(64),
        vec![
            vdecl("q", AstType::uint(128), hi_val.clone()),
            AstStmt::new(
                AstStmtKind::Return(Some(cast(
                    AstType::uint(64),
                    bin(
                        AstBinaryOp::Shr,
                        v("q", AstType::uint(128)),
                        lit(64, 32, false),
                        AstType::uint(128),
                    ),
                ))),
                None,
            ),
        ],
    );
    crate::display_c_types::collapse_hi64_only_u128_locals(&mut f);
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(!c.contains("__int128"), "hi64-only u128 not collapsed: {c}");

    // Reading the low lane must keep `__int128`.
    let mut fl = mk_fn(
        vec![vd("x", AstType::uint(64))],
        vec![],
        AstType::uint(64),
        vec![
            vdecl("q", AstType::uint(128), hi_val),
            AstStmt::new(
                AstStmtKind::Return(Some(cast(AstType::uint(64), v("q", AstType::uint(128))))),
                None,
            ),
        ],
    );
    crate::display_c_types::collapse_hi64_only_u128_locals(&mut fl);
    let (cl, _) = emit_c_func(&fl, &PrintCConfig::default());
    assert!(
        cl.contains("__int128"),
        "low-lane u128 unsoundly collapsed: {cl}"
    );

    // Comparing `uint8_t *` and `const uint8_t *` omits `(uintptr_t)` in readable C11.
    let pc = mk_fn(
        vec![
            vd("p", AstType::ptr(AstType::uint(8))),
            vd("end", AstType::const_ptr(AstType::uint(8))),
        ],
        vec![],
        AstType::Bool,
        vec![AstStmt::new(
            AstStmtKind::Return(Some(bin(
                AstBinaryOp::Ne,
                v("p", AstType::ptr(AstType::uint(8))),
                v("end", AstType::const_ptr(AstType::uint(8))),
                AstType::Bool,
            ))),
            None,
        )],
    );
    let (cpc, _) = emit_c_func(&pc, &PrintCConfig::default());
    assert!(
        cpc.contains("return p != end;"),
        "expected uncast T* != const T*: {cpc}"
    );
}

#[test]
fn w10_export_stack_stage_out_of_order_and_alias() {
    let db = ProgramDb::new(ArchId::Aarch64, Endianness::Little);
    let view = db.view();
    let ram = view.default_space().expect("ram").id;
    let callee_addr = Address::new(ram, 0x2000);
    let mut callee = mk_fn(
        vec![vd("a", AstType::uint(64))],
        vec![sf_local(384)],
        AstType::uint(64),
        vec![AstStmt::new(
            AstStmtKind::Return(Some(deref(
                cast(AstType::ptr(AstType::uint(64)), sf_add(256, 64)),
                AstType::uint(64),
            ))),
            None,
        )],
    );
    callee.name = "callee".to_string();
    callee.entry = callee_addr;
    let u32p = AstType::ptr(AstType::uint(32));
    let u64p = AstType::ptr(AstType::uint(64));
    let caller = mk_fn(
        vec![],
        vec![sf_local(384)],
        AstType::uint(64),
        vec![
            vdecl("sp0", u32p.clone(), cast(u32p.clone(), sf_add(208, 64))),
            assign(
                deref(cast(u32p.clone(), sf_add(216, 64)), AstType::uint(32)),
                lit(3, 32, false),
            ),
            assign(
                deref(cast(u64p, sf_add(224, 64)), AstType::uint(64)),
                lit(77, 64, false),
            ),
            assign(
                deref(v("sp0", u32p), AstType::uint(32)),
                lit(999, 32, false),
            ),
            AstStmt::new(
                AstStmtKind::Expr(AstExpr::new(
                    AstExprKind::Call {
                        callee: Box::new(AstExpr::new(
                            AstExprKind::Global {
                                name: "callee".to_string(),
                                addr: callee_addr,
                            },
                            AstType::Void,
                            None,
                        )),
                        args: vec![lit(1, 64, false)],
                        target_addr: Some(callee_addr),
                    },
                    AstType::uint(64),
                    None,
                )),
                None,
            ),
            AstStmt::new(AstStmtKind::Return(Some(lit(0, 64, false))), None),
        ],
    );
    let mut funcs = vec![caller, callee];
    let names = std::collections::BTreeMap::new();
    let hdr = crate::export_stack_args::instrument_stack_args(&view, &names, &mut funcs);
    assert!(!hdr.is_empty());
    let (cc, _) = emit_c_func(&funcs[0], &PrintCConfig::default());
    assert!(
        cc.contains("stack_frame + 208ULL, 24ULL"),
        "expected full 24-byte out-of-order + alias stage: {cc}"
    );
}

#[test]
fn w10_strip_goto_preserves_nested_label_after_unconditional_goto() {
    let body = vec![
        AstStmt::new(
            AstStmtKind::If {
                cond: v("c", AstType::Bool),
                then_body: vec![AstStmt::new(AstStmtKind::Goto("lbl_908".to_string()), None)],
                else_body: None,
            },
            None,
        ),
        AstStmt::new(AstStmtKind::Return(Some(lit(1, 32, false))), None),
        AstStmt::new(
            AstStmtKind::If {
                cond: v("d", AstType::Bool),
                then_body: vec![
                    assign(v("x", AstType::uint(32)), lit(7, 32, false)),
                    AstStmt::new(AstStmtKind::Label("lbl_908".to_string()), None),
                    AstStmt::new(AstStmtKind::Return(Some(lit(2, 32, false))), None),
                ],
                else_body: None,
            },
            None,
        ),
    ];
    let out = crate::strip_goto::strip_strict_goto(body);
    let f = mk_fn(
        vec![vd("c", AstType::Bool), vd("d", AstType::Bool)],
        vec![vd("x", AstType::uint(32))],
        AstType::uint(32),
        out,
    );
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(
        !c.contains("goto lbl_908") || c.contains("lbl_908:"),
        "dangling goto lbl_908 after dead-code pruning: {c}"
    );
    assert!(c.contains("return 2;"), "lost lbl_908 body: {c}");
}

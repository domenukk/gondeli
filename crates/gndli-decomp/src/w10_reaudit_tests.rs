// SPDX-License-Identifier: MIT OR Apache-2.0
//! Regression tests for the Wave-10 re-audit fixes (`#1310`, refs `#1307`, `#1308`, `#1309`).

use gndli_core::{ArchId, Endianness, FieldDef, ProgramDb, TypeDef, new_fast_map};

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstStmt, AstStmtKind, AstType};
use crate::w10_audit_tests::{
    addr_of, assign, bin, call, cast, deref, emit, expr_s, g, idx, if_s, lit, mk_fn, ret, v, vd,
    vdecl,
};

fn mem(base: AstExpr, field: &str, ty: AstType) -> AstExpr {
    AstExpr::new(
        AstExprKind::Member {
            base: Box::new(base),
            field: field.to_string(),
            is_arrow: false,
        },
        ty,
        None,
    )
}

#[test]
fn b1_m1_m2_cf_const_and_block_scope() {
    // B1: `int64_t x; if (x == (i32)-1) { if (x == (i32)-1) return 1; else return 2; }`
    let eq_neg1 = || {
        bin(
            AstBinaryOp::Eq,
            v("x", AstType::sint(64)),
            lit(0xffff_ffff, 32, true),
            AstType::Bool,
        )
    };
    let mut fb1 = mk_fn(
        vec![vd("x", AstType::sint(64))],
        vec![],
        AstType::uint(32),
        vec![
            if_s(
                eq_neg1(),
                vec![if_s(
                    eq_neg1(),
                    vec![ret(lit(1, 32, false))],
                    Some(vec![ret(lit(2, 32, false))]),
                )],
                None,
            ),
            ret(lit(0, 32, false)),
        ],
    );
    crate::strip_goto_const::prune_flow_const_branches(&mut fb1);
    let cb1 = emit(&fb1);
    assert!(cb1.contains("return 1;"), "B1 pruned true branch: {cb1}");
    assert!(!cb1.contains("return 2;"), "B1 kept false branch: {cb1}");

    // M1a: `int8_t a = -2; int64_t y = a + IntLit(1, uint(8));` must NOT fold to -1LL.
    let mut fm1a = mk_fn(
        vec![],
        vec![],
        AstType::uint(32),
        vec![
            vdecl("a", AstType::sint(8), lit(0xfe, 8, true)),
            vdecl(
                "y",
                AstType::sint(64),
                bin(
                    AstBinaryOp::Add,
                    v("a", AstType::sint(8)),
                    lit(1, 8, false),
                    AstType::sint(32),
                ),
            ),
            if_s(
                bin(
                    AstBinaryOp::Eq,
                    v("y", AstType::sint(64)),
                    lit(u128::from(u64::MAX), 64, true),
                    AstType::Bool,
                ),
                vec![ret(lit(1, 32, false))],
                Some(vec![ret(lit(2, 32, false))]),
            ),
        ],
    );
    crate::strip_goto_const::prune_flow_const_branches(&mut fm1a);
    let cm1a = emit(&fm1a);
    assert!(
        cm1a.contains("return 1;") && cm1a.contains("return 2;"),
        "M1a: {cm1a}"
    );

    // M1b: `IntLit(1u128 << 64, Bool)` must not fold; M1c: `u32_max + IntLit(1, sint(64))` must not fold.
    let mut fm1c = mk_fn(
        vec![],
        vec![],
        AstType::uint(32),
        vec![
            vdecl("x", AstType::uint(32), lit(0xffff_ffff, 32, false)),
            vdecl(
                "y",
                AstType::sint(64),
                bin(
                    AstBinaryOp::Add,
                    v("x", AstType::uint(32)),
                    lit(1, 64, true),
                    AstType::sint(64),
                ),
            ),
            if_s(
                bin(
                    AstBinaryOp::Eq,
                    v("y", AstType::sint(64)),
                    lit(0, 64, true),
                    AstType::Bool,
                ),
                vec![ret(lit(1, 32, false))],
                Some(vec![ret(lit(2, 32, false))]),
            ),
            if_s(
                AstExpr::new(AstExprKind::IntLit(1u128 << 64), AstType::Bool, None),
                vec![ret(lit(3, 32, false))],
                Some(vec![ret(lit(4, 32, false))]),
            ),
        ],
    );
    crate::strip_goto_const::prune_flow_const_branches(&mut fm1c);
    let cm1c = emit(&fm1c);
    assert!(
        cm1c.contains("return 1;") && cm1c.contains("return 2;") && cm1c.contains("return 4;"),
        "M1b/c: {cm1c}"
    );

    // M2: `strip_strict_goto` must keep `Block` wrapping a top-level `VarDecl`.
    let body = vec![
        vdecl("x", AstType::sint(32), lit(1, 32, true)),
        AstStmt::new(
            AstStmtKind::Block(vec![
                vdecl("x", AstType::sint(32), lit(2, 32, true)),
                expr_s(call(
                    "use_x",
                    0x2000,
                    vec![v("x", AstType::sint(32))],
                    AstType::Void,
                )),
            ]),
            None,
        ),
    ];
    let out = crate::strip_goto::strip_strict_goto(body);
    assert!(
        matches!(out.get(1).map(|s| &s.kind), Some(AstStmtKind::Block(_))),
        "M2 unwrapped VarDecl Block: {out:?}"
    );
}

#[test]
fn b2_non_arrow_member_write_and_addr_taken() {
    let sty = AstType::Named {
        kind: "struct".to_string(),
        name: "S".to_string(),
        type_id: None,
    };
    let sx = || mem(v("s", sty.clone()), "x", AstType::uint(32));
    // `&s.x` must mark `s` as address-taken; `&p[0]` on a pointer must NOT mark `p`.
    let at = crate::ast_simplify::collect_addr_taken(&[
        expr_s(addr_of(sx(), AstType::ptr(AstType::uint(32)))),
        expr_s(addr_of(
            idx(
                v("p", AstType::ptr(AstType::uint(32))),
                lit(0, 64, false),
                AstType::uint(32),
            ),
            AstType::ptr(AstType::uint(32)),
        )),
    ]);
    assert!(at.contains("s"), "B2 missed &s.x");
    assert!(!at.contains("p"), "B2 falsely marked pointer p in &p[0]");

    // `L: if (s.x != 0) { s.x = 0; if (d) goto L; r(); } else { e(); }` must NOT re-test `s.x`.
    let mut body = vec![
        AstStmt::new(AstStmtKind::Label("L".to_string()), None),
        if_s(
            bin(AstBinaryOp::Ne, sx(), lit(0, 32, false), AstType::Bool),
            vec![
                assign(sx(), lit(0, 32, false)),
                if_s(
                    v("d", AstType::uint(32)),
                    vec![AstStmt::new(AstStmtKind::Goto("L".to_string()), None)],
                    None,
                ),
                expr_s(call("r", 0x2010, vec![], AstType::Void)),
            ],
            Some(vec![expr_s(call("e", 0x2020, vec![], AstType::Void))]),
        ),
    ];
    let mut gotos = new_fast_map();
    gotos.insert("L".to_string(), 1);
    crate::strip_goto_loops::run_extra_goto_transforms(&mut body, &mut gotos);
    let c = emit(&mk_fn(
        vec![vd("d", AstType::uint(32))],
        vec![vd("s", sty)],
        AstType::Void,
        body,
    ));
    assert_eq!(
        c.matches("s.x != 0").count(),
        1,
        "B2 duplicated s.x check: {c}"
    );
}

#[test]
fn m3_m4_and_d1_12_bias_and_zero_init() {
    let db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let view = db.view();
    let i8p = AstType::ptr(AstType::sint(8));
    let u8p = AstType::ptr(AstType::uint(8));
    let u32p = AstType::ptr(AstType::uint(32));

    // M3a: `int8_t *base; uint8_t *p = (uint8_t *)(base - 4); return (int32_t)p[i];`
    let mut f3a = mk_fn(
        vec![vd("base", i8p.clone()), vd("i", AstType::uint(64))],
        vec![],
        AstType::sint(32),
        vec![
            vdecl(
                "p",
                u8p.clone(),
                cast(
                    u8p.clone(),
                    bin(
                        AstBinaryOp::Sub,
                        v("base", i8p),
                        lit(4, 64, false),
                        u8p.clone(),
                    ),
                ),
            ),
            ret(cast(
                AstType::sint(32),
                idx(
                    v("p", u8p.clone()),
                    v("i", AstType::uint(64)),
                    AstType::uint(8),
                ),
            )),
        ],
    );
    crate::display_bias_opt::run_bias_and_pair_opts(&mut f3a, &view);
    assert!(
        !emit(&f3a).contains("base[i - 4"),
        "M3a flipped byte sign: {}",
        emit(&f3a)
    );

    // M3b: `*(((uint32_t *)(base - 4)) + 4)` must NOT become `*(base + 0)`.
    let mut f3b = mk_fn(
        vec![vd("base", u8p.clone())],
        vec![],
        AstType::uint(32),
        vec![ret(deref(
            bin(
                AstBinaryOp::Add,
                cast(
                    u32p.clone(),
                    bin(
                        AstBinaryOp::Sub,
                        v("base", u8p.clone()),
                        lit(4, 64, false),
                        u8p.clone(),
                    ),
                ),
                lit(4, 64, false),
                u32p.clone(),
            ),
            AstType::uint(32),
        ))],
    );
    crate::display_bias_opt::run_bias_and_pair_opts(&mut f3b, &view);
    assert!(
        emit(&f3b).contains("(uint32_t *)"),
        "M3b dropped u32* load: {}",
        emit(&f3b)
    );

    // M4: `end = base + IntLit(0x7fff_fffc, sint(32))` with `step = 4` must NOT bump to INT32_MIN.
    let mut f4 = mk_fn(
        vec![vd("base", u32p.clone())],
        vec![],
        AstType::Void,
        vec![
            vdecl(
                "end",
                u32p.clone(),
                cast(
                    u32p.clone(),
                    bin(
                        AstBinaryOp::Add,
                        v("base", u32p.clone()),
                        lit(0x7fff_fffc, 32, true),
                        AstType::uint(64),
                    ),
                ),
            ),
            vdecl(
                "p",
                u32p.clone(),
                cast(
                    u32p.clone(),
                    bin(
                        AstBinaryOp::Sub,
                        v("base", u32p.clone()),
                        lit(4, 64, false),
                        AstType::uint(64),
                    ),
                ),
            ),
            AstStmt::new(
                AstStmtKind::DoWhile {
                    body: vec![
                        assign(
                            v("p", u32p.clone()),
                            cast(
                                u32p.clone(),
                                bin(
                                    AstBinaryOp::Add,
                                    v("p", u32p.clone()),
                                    lit(4, 64, false),
                                    AstType::uint(64),
                                ),
                            ),
                        ),
                        assign(
                            deref(v("p", u32p.clone()), AstType::uint(32)),
                            lit(0, 32, false),
                        ),
                    ],
                    cond: bin(
                        AstBinaryOp::Ne,
                        v("p", u32p.clone()),
                        v("end", u32p),
                        AstType::Bool,
                    ),
                },
                None,
            ),
        ],
    );
    crate::display_bias_opt::run_bias_and_pair_opts(&mut f4, &view);
    let c4 = emit(&f4);
    assert!(
        !c4.contains("-2147483647"),
        "M4 overflowed sint(32) end offset: {c4}"
    );

    // Non-vacuous D1-12: `uint8_t arr[16] = {0}; arr[12] = 5; uint64_t *p = (uint64_t *)arr; p[1] = 0;`
    let arr16 = AstType::Array {
        elem: Box::new(AstType::uint(8)),
        len: 16,
    };
    let u64p = AstType::ptr(AstType::uint(64));
    let mut f12 = mk_fn(
        vec![],
        vec![vd("arr", arr16.clone())],
        AstType::Void,
        vec![
            assign(
                idx(
                    v("arr", arr16.clone()),
                    lit(12, 64, false),
                    AstType::uint(8),
                ),
                lit(5, 8, false),
            ),
            vdecl("p", u64p.clone(), cast(u64p.clone(), v("arr", arr16))),
            assign(
                idx(v("p", u64p), lit(1, 64, false), AstType::uint(64)),
                lit(0, 64, false),
            ),
        ],
    );
    crate::display_align_opt::drop_redundant_zero_init_array_stores(&mut f12, 8);
    assert!(
        emit(&f12).contains("p[1] = 0"),
        "D1-12 dropped p[1] = 0: {}",
        emit(&f12)
    );
}

#[test]
fn m5_m6_m7_m8_m9_m10_m11_d2_residuals() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut tx = db.begin();
    let ch_id = tx
        .intern_type(TypeDef::Int {
            bits: 8,
            signed: true,
        })
        .expect("ch");
    let chp_id = tx
        .intern_type(TypeDef::Pointer {
            pointee: ch_id,
            size: 8,
        })
        .expect("ch*");
    let u32_id = tx
        .intern_type(TypeDef::Int {
            bits: 32,
            signed: false,
        })
        .expect("u32");
    let fn_id = tx
        .intern_type(TypeDef::FuncProto {
            ret: u32_id,
            params: vec![],
            variadic: false,
            calling_conv: None,
        })
        .expect("fn");
    let fnp_id = tx
        .intern_type(TypeDef::Pointer {
            pointee: fn_id,
            size: 8,
        })
        .expect("fn*");
    let ops_id = tx
        .intern_type(TypeDef::Struct {
            name: "Ops".to_string(),
            size: 16,
            align: 8,
            is_packed: false,
            fields: vec![
                FieldDef {
                    name: "run".to_string(),
                    offset: 0,
                    ty: fnp_id,
                },
                FieldDef {
                    name: "seed".to_string(),
                    offset: 8,
                    ty: u32_id,
                },
            ],
        })
        .expect("Ops");
    tx.commit().expect("commit");
    let view = db.view();

    // M5: `uint64_t u = a; int64_t x; if ((u + x) & 0xffU)` must NOT narrow `u` to `uint32_t`.
    let mut f5 = mk_fn(
        vec![vd("a", AstType::uint(32)), vd("x", AstType::sint(64))],
        vec![],
        AstType::uint(32),
        vec![
            vdecl("u", AstType::uint(64), v("a", AstType::uint(32))),
            if_s(
                bin(
                    AstBinaryOp::BitAnd,
                    bin(
                        AstBinaryOp::Add,
                        v("u", AstType::uint(64)),
                        v("x", AstType::sint(64)),
                        AstType::uint(64),
                    ),
                    lit(0xff, 64, false),
                    AstType::uint(64),
                ),
                vec![ret(lit(1, 32, false))],
                None,
            ),
            ret(lit(0, 32, false)),
        ],
    );
    crate::display_refine::refine_display_post_struct(&mut f5, &view);
    assert!(
        emit(&f5).contains("uint64_t u"),
        "M5 narrowed u + i64: {}",
        emit(&f5)
    );

    // M6: `&((int8_t *)s)[0]` keeps `(int8_t *)`; addr-taken param `sa` stays `int8_t *`.
    let i8p = AstType::ptr(AstType::sint(8));
    let mut ps = vd("s", i8p.clone());
    ps.type_id = Some(chp_id);
    let mut psa = vd("sa", i8p.clone());
    psa.type_id = Some(chp_id);
    let mut f6 = mk_fn(
        vec![ps, psa],
        vec![],
        AstType::Void,
        vec![
            expr_s(call(
                "take_i8p",
                0x3000,
                vec![addr_of(
                    idx(
                        cast(i8p.clone(), v("s", i8p.clone())),
                        lit(0, 64, false),
                        AstType::sint(8),
                    ),
                    i8p.clone(),
                )],
                AstType::Void,
            )),
            expr_s(call(
                "take_pp",
                0x3010,
                vec![addr_of(v("sa", i8p.clone()), AstType::ptr(i8p))],
                AstType::Void,
            )),
        ],
    );
    crate::display_c_types::apply_c_only_display_types(&mut f6, &view, 64);
    let c6 = emit(&f6);
    assert!(
        c6.contains("(int8_t *)s"),
        "M6 stripped cast under AddrOf: {c6}"
    );
    assert!(
        c6.contains("int8_t *sa"),
        "M6 retyped addr-taken param: {c6}"
    );

    // M7: `Mul(idx_u32, IntLit(8, uint(32)))` with `rp.ty = uint(64)` and `IntLit(8, sint(64))`.
    let adj_ty = AstType::ptr(AstType::Array {
        elem: Box::new(AstType::sint(32)),
        len: 2,
    });
    let i32p = AstType::ptr(AstType::sint(32));
    let mut f7 = mk_fn(
        vec![vd("adj", adj_ty.clone()), vd("i", AstType::uint(32))],
        vec![],
        AstType::Void,
        vec![
            vdecl(
                "r1",
                i32p.clone(),
                cast(
                    i32p.clone(),
                    bin(
                        AstBinaryOp::Add,
                        v("adj", adj_ty.clone()),
                        bin(
                            AstBinaryOp::Mul,
                            v("i", AstType::uint(32)),
                            lit(8, 32, false),
                            AstType::uint(64),
                        ),
                        AstType::uint(64),
                    ),
                ),
            ),
            vdecl(
                "r2",
                i32p.clone(),
                cast(
                    i32p.clone(),
                    bin(
                        AstBinaryOp::Add,
                        v("adj", adj_ty),
                        bin(
                            AstBinaryOp::Mul,
                            v("i", AstType::uint(32)),
                            lit(8, 64, true),
                            AstType::uint(64),
                        ),
                        AstType::uint(64),
                    ),
                ),
            ),
        ],
    );
    crate::display_c_types::apply_c_only_display_types(&mut f7, &view, 64);
    assert!(
        !emit(&f7).contains("adj[i]"),
        "M7 folded narrow Mul: {}",
        emit(&f7)
    );

    // M8: `int64_t k = -1` (fits i32) must NOT be inlined into `x == k`.
    let mut f8 = mk_fn(
        vec![vd("x", AstType::uint(32))],
        vec![],
        AstType::Bool,
        vec![
            vdecl("k", AstType::sint(64), lit(u128::from(u64::MAX), 64, true)),
            ret(bin(
                AstBinaryOp::Eq,
                v("x", AstType::uint(32)),
                v("k", AstType::sint(64)),
                AstType::Bool,
            )),
        ],
    );
    crate::display_expr_extra::run_extra_display_cleanups(&mut f8, &view);
    assert!(
        emit(&f8).contains("int64_t k ="),
        "M8 inlined i32-fitting s64: {}",
        emit(&f8)
    );

    // M9: `do { uint32_t x = 1; t = foo(); x = t; } while (t != 0);` must keep `while (t != 0)`.
    let mut f9 = mk_fn(
        vec![],
        vec![vd("x", AstType::uint(32)), vd("t", AstType::uint(32))],
        AstType::uint(32),
        vec![
            AstStmt::new(
                AstStmtKind::DoWhile {
                    body: vec![
                        vdecl("x", AstType::uint(32), lit(1, 32, false)),
                        assign(
                            v("t", AstType::uint(32)),
                            call("foo", 0x3020, vec![], AstType::uint(32)),
                        ),
                        assign(v("x", AstType::uint(32)), v("t", AstType::uint(32))),
                    ],
                    cond: bin(
                        AstBinaryOp::Ne,
                        v("t", AstType::uint(32)),
                        lit(0, 32, false),
                        AstType::Bool,
                    ),
                },
                None,
            ),
            ret(v("x", AstType::uint(32))),
        ],
    );
    crate::display_expr_extra::run_extra_display_cleanups(&mut f9, &view);
    assert!(
        emit(&f9).contains("while (t != 0)"),
        "M9 rewrote shadowed x: {}",
        emit(&f9)
    );

    // M10: `uint64_t x = *(p + 1);` must block retyping `p` to `int32_t *`.
    let u32p = AstType::ptr(AstType::uint(32));
    let mut f10 = mk_fn(
        vec![vd("arr", i32p.clone())],
        vec![],
        AstType::uint(64),
        vec![
            vdecl("p", u32p.clone(), cast(u32p.clone(), v("arr", i32p))),
            ret(cast(
                AstType::uint(64),
                deref(
                    bin(
                        AstBinaryOp::Add,
                        v("p", u32p.clone()),
                        lit(4, 64, false),
                        u32p.clone(),
                    ),
                    AstType::uint(32),
                ),
            )),
        ],
    );
    crate::display_ptr_retype::retype_same_width_signed_ptrs(&mut f10, 64);
    assert!(
        emit(&f10).contains("uint32_t *p"),
        "M10 retyped *(p + 1): {}",
        emit(&f10)
    );

    // M11: dynamic write `*(u32 *)(v + i) = 1`, unpromoted `foo(v2)`, and narrow step `(u32)v3 + 16`.
    let ops_arr = AstType::Array {
        elem: Box::new(AstType::Named {
            kind: "struct".to_string(),
            name: "Ops".to_string(),
            type_id: Some(ops_id),
        }),
        len: 2,
    };
    let u64p = AstType::ptr(AstType::uint(64));
    let mut f11 = mk_fn(
        vec![vd("i", AstType::uint(64))],
        vec![],
        AstType::uint(32),
        vec![
            vdecl(
                "v1",
                u64p.clone(),
                cast(u64p.clone(), g("table", 0x7000, ops_arr.clone())),
            ),
            assign(
                deref(
                    cast(
                        u32p.clone(),
                        bin(
                            AstBinaryOp::Add,
                            v("v1", u64p.clone()),
                            v("i", AstType::uint(64)),
                            AstType::uint(64),
                        ),
                    ),
                    AstType::uint(32),
                ),
                lit(1, 32, false),
            ),
            vdecl(
                "v2",
                u64p.clone(),
                cast(u64p.clone(), g("table", 0x7000, ops_arr.clone())),
            ),
            expr_s(call(
                "foo",
                0x3030,
                vec![v("v2", u64p.clone())],
                AstType::Void,
            )),
            vdecl(
                "v3",
                u64p.clone(),
                cast(u64p.clone(), g("table", 0x7000, ops_arr.clone())),
            ),
            assign(
                v("v3", u64p.clone()),
                cast(
                    u64p.clone(),
                    bin(
                        AstBinaryOp::Add,
                        cast(
                            AstType::uint(64),
                            cast(AstType::uint(32), v("v3", u64p.clone())),
                        ),
                        lit(16, 64, false),
                        AstType::uint(64),
                    ),
                ),
            ),
            vdecl(
                "v4",
                u64p.clone(),
                cast(u64p.clone(), g("table", 0x7000, ops_arr)),
            ),
            assign(
                v("v4", u64p.clone()),
                cast(
                    u64p.clone(),
                    g(
                        "wrong",
                        0x7100,
                        AstType::Array {
                            elem: Box::new(AstType::sint(32)),
                            len: 4,
                        },
                    ),
                ),
            ),
            expr_s(deref(
                cast(
                    u32p.clone(),
                    bin(
                        AstBinaryOp::Add,
                        v("v2", u64p.clone()),
                        lit(8, 64, false),
                        AstType::uint(64),
                    ),
                ),
                AstType::uint(32),
            )),
            expr_s(deref(
                cast(
                    u32p.clone(),
                    bin(
                        AstBinaryOp::Add,
                        v("v3", u64p.clone()),
                        lit(8, 64, false),
                        AstType::uint(64),
                    ),
                ),
                AstType::uint(32),
            )),
            expr_s(deref(
                cast(
                    u32p.clone(),
                    bin(
                        AstBinaryOp::Add,
                        v("v4", u64p.clone()),
                        lit(8, 64, false),
                        AstType::uint(64),
                    ),
                ),
                AstType::uint(32),
            )),
            ret(deref(
                cast(
                    u32p,
                    bin(
                        AstBinaryOp::Add,
                        v("v1", u64p),
                        lit(8, 64, false),
                        AstType::uint(64),
                    ),
                ),
                AstType::uint(32),
            )),
        ],
    );
    crate::vtable_promote::promote_vtable_calls(&mut f11, &view);
    let c11 = emit(&f11);
    assert!(
        !c11.contains("const struct Ops *"),
        "M11 retyped unsafe vtable cursor: {c11}"
    );
}

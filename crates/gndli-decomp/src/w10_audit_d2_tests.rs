// SPDX-License-Identifier: MIT OR Apache-2.0
//! Regression tests for Wave-10 adversarial audit fixes (`#1253` `D2-*` and `#1258`).

use gndli_core::{ArchId, Endianness, FieldDef, ProgramDb, TypeDef, new_fast_map, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstStmt, AstStmtKind, AstSwitchArm, AstType, AstUnaryOp,
};
use crate::w10_audit_tests::{
    addr_of, assign, bin, call, cast, deref, emit, expr_s, g, idx, if_s, lit, mk_fn, ret, un, v,
    vd, vdecl,
};

#[test]
fn d2_1_2_3_19_collapse_hi64_u128_guards() {
    let u128t = AstType::uint(128);
    let u64t = AstType::uint(64);
    let hi_shl = |x: AstExpr| {
        bin(
            AstBinaryOp::Shl,
            cast(u128t.clone(), x),
            lit(64, 32, false),
            u128t.clone(),
        )
    };
    let hi_shr = |n: &str| {
        bin(
            AstBinaryOp::Shr,
            v(n, u128t.clone()),
            lit(64, 32, false),
            u128t.clone(),
        )
    };

    // D2-1: `arr[(uint64_t)(v >> 64)] = 42` must rewrite `v >> 64` on non-Var LHS.
    let mut f1 = mk_fn(
        vec![
            vd("arr", AstType::ptr(AstType::uint(32))),
            vd("h", u64t.clone()),
        ],
        vec![],
        AstType::Void,
        vec![
            vdecl("v", u128t.clone(), hi_shl(v("h", u64t.clone()))),
            assign(
                idx(
                    v("arr", AstType::ptr(AstType::uint(32))),
                    cast(u64t.clone(), hi_shr("v")),
                    AstType::uint(32),
                ),
                lit(42, 32, false),
            ),
        ],
    );
    crate::display_c_types::collapse_hi64_only_u128_locals(&mut f1);
    let c1 = emit(&f1);
    assert!(
        !c1.contains(">> 64") && c1.contains("arr[v] = 42"),
        "D2-1: {c1}"
    );

    // D2-2a: signed `int64_t a` cast to `u128` in `BitOr` must NOT be dropped as lo-only.
    let mut f2a = mk_fn(
        vec![vd("a", AstType::sint(64))],
        vec![],
        u64t.clone(),
        vec![
            vdecl(
                "v",
                u128t.clone(),
                bin(
                    AstBinaryOp::BitOr,
                    cast(u128t.clone(), v("a", AstType::sint(64))),
                    hi_shl(lit(0, 64, false)),
                    u128t.clone(),
                ),
            ),
            ret(cast(u64t.clone(), hi_shr("v"))),
        ],
    );
    crate::display_c_types::collapse_hi64_only_u128_locals(&mut f2a);
    assert!(
        emit(&f2a).contains("__int128"),
        "D2-2a dropped signed cast: {}",
        emit(&f2a)
    );

    // D2-2b: signed `IntLit(-1, i64)` must sign-extend to `UINT64_MAX` in upper 64 bits.
    let mut f2b = mk_fn(
        vec![],
        vec![],
        u64t.clone(),
        vec![
            vdecl("v", u128t.clone(), lit(u128::from(u64::MAX), 64, true)),
            ret(cast(u64t.clone(), hi_shr("v"))),
        ],
    );
    crate::display_c_types::collapse_hi64_only_u128_locals(&mut f2b);
    let c2b = emit(&f2b);
    assert!(
        c2b.contains("0xffffffffffffffff"),
        "D2-2b did not sext -1LL: {c2b}"
    );

    // D2-3: bare `~(v >> 64)` without enclosing `<= 64`-bit cast must NOT collapse `v`.
    let mut f3 = mk_fn(
        vec![vd("h", u64t.clone())],
        vec![],
        u128t.clone(),
        vec![
            vdecl("v", u128t.clone(), hi_shl(v("h", u64t))),
            ret(un(AstUnaryOp::BitNot, hi_shr("v"), u128t)),
        ],
    );
    crate::display_c_types::collapse_hi64_only_u128_locals(&mut f3);
    assert!(
        emit(&f3).contains("__int128"),
        "D2-3 narrowed bare ~(v >> 64): {}",
        emit(&f3)
    );
}

#[test]
fn d2_4_narrow_u32_in_u64_bitand_context() {
    let db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let view = db.view();
    // `~(u & 0xffU)` is a 64-bit value context -> must stay `uint64_t`.
    let mut f_bad = mk_fn(
        vec![vd("x", AstType::uint(32))],
        vec![],
        AstType::uint(64),
        vec![
            vdecl("u", AstType::uint(64), v("x", AstType::uint(32))),
            ret(un(
                AstUnaryOp::BitNot,
                bin(
                    AstBinaryOp::BitAnd,
                    v("u", AstType::uint(64)),
                    lit(0xff, 64, false),
                    AstType::uint(64),
                ),
                AstType::uint(64),
            )),
        ],
    );
    crate::display_refine::refine_display_post_struct(&mut f_bad, &view);
    assert!(
        emit(&f_bad).contains("uint64_t u"),
        "D2-4 narrowed ~(u & 0xff): {}",
        emit(&f_bad)
    );

    // `if (!(u & 1))` is a boolean context -> may narrow `u` to `uint32_t`.
    let mut f_ok = mk_fn(
        vec![vd("x", AstType::uint(32))],
        vec![],
        AstType::uint(32),
        vec![
            vdecl("u", AstType::uint(64), v("x", AstType::uint(32))),
            if_s(
                un(
                    AstUnaryOp::LogNot,
                    bin(
                        AstBinaryOp::BitAnd,
                        v("u", AstType::uint(64)),
                        lit(1, 64, false),
                        AstType::uint(64),
                    ),
                    AstType::Bool,
                ),
                vec![ret(lit(1, 32, false))],
                None,
            ),
            ret(cast(AstType::uint(32), v("u", AstType::uint(64)))),
        ],
    );
    crate::display_refine::refine_display_post_struct(&mut f_ok, &view);
    assert!(
        !emit(&f_ok).contains("uint64_t u"),
        "D2-4 blocked bool-ctx narrow: {}",
        emit(&f_ok)
    );
}

#[test]
fn d2_5_6_7_c_only_display_types_guards() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut tx = db.begin();
    let ch_id = tx
        .intern_type(TypeDef::Int {
            bits: 8,
            signed: true,
        })
        .expect("char");
    let chp_id = tx
        .intern_type(TypeDef::Pointer {
            pointee: ch_id,
            size: 8,
        })
        .expect("char*");
    tx.commit().expect("commit");
    let view = db.view();

    let mut p_s = vd("s", AstType::ptr(AstType::sint(8)));
    p_s.type_id = Some(chp_id);
    let mut p_cs = vd("cs", AstType::const_ptr(AstType::sint(8)));
    p_cs.type_id = Some(chp_id);
    let mut f = mk_fn(
        vec![p_s, p_cs],
        vec![],
        AstType::uint(32),
        vec![
            // NULL-only `int8_t *` must NOT be promoted to `char *`.
            vdecl("np", AstType::ptr(AstType::sint(8)), lit(0, 64, false)),
            // `free((void *)cs)` must keep `(void *)` on `const char *`.
            expr_s(call(
                "free",
                0x4000,
                vec![cast(
                    AstType::ptr(AstType::Void),
                    v("cs", AstType::const_ptr(AstType::sint(8))),
                )],
                AstType::Void,
            )),
            // `(char *)cs` must keep `(char *)`.
            expr_s(call(
                "sink",
                0x4010,
                vec![
                    cast(
                        AstType::c_mut_str(),
                        v("cs", AstType::const_ptr(AstType::sint(8))),
                    ),
                    v("np", AstType::ptr(AstType::sint(8))),
                ],
                AstType::Void,
            )),
            // `*(uint8_t *)s` must keep `(uint8_t *)` on x86_64 (signed char).
            ret(cast(
                AstType::uint(32),
                deref(
                    cast(
                        AstType::ptr(AstType::uint(8)),
                        v("s", AstType::ptr(AstType::sint(8))),
                    ),
                    AstType::uint(8),
                ),
            )),
        ],
    );
    crate::display_c_types::apply_c_only_display_types(&mut f, &view, 64);
    let c = emit(&f);
    assert!(c.contains("const char *cs"), "D2-5 dropped const: {c}");
    assert!(
        c.contains("int8_t *np"),
        "D2-5 promoted NULL-only local: {c}"
    );
    assert!(
        c.contains("(uint8_t *)s"),
        "D2-5 stripped (uint8_t *) on x86_64: {c}"
    );
    assert!(
        c.contains("(char *)cs"),
        "D2-5 stripped (char *) from const char *: {c}"
    );
    assert!(
        c.contains("free((void *)cs)"),
        "D2-6 stripped (void *) on const char *: {c}"
    );

    // D2-7: `u128 (*adj)[4]` with stride 32, 32-bit `Mul` on 64-bit, and uncast `Add` in call.
    let adj128_ty = AstType::ptr(AstType::Array {
        elem: Box::new(AstType::uint(128)),
        len: 4,
    });
    let adj32_ty = AstType::ptr(AstType::Array {
        elem: Box::new(AstType::uint(32)),
        len: 10,
    });
    let mut f7 = mk_fn(
        vec![
            vd("a128", adj128_ty.clone()),
            vd("a32", adj32_ty.clone()),
            vd("i", AstType::uint(64)),
            vd("i32", AstType::uint(32)),
        ],
        vec![],
        AstType::Void,
        vec![
            vdecl(
                "r1",
                AstType::ptr(AstType::uint(128)),
                cast(
                    AstType::ptr(AstType::uint(128)),
                    bin(
                        AstBinaryOp::Add,
                        v("a128", adj128_ty),
                        bin(
                            AstBinaryOp::Mul,
                            v("i", AstType::uint(64)),
                            lit(32, 64, false),
                            AstType::uint(64),
                        ),
                        AstType::uint(64),
                    ),
                ),
            ),
            vdecl(
                "r2",
                AstType::ptr(AstType::uint(32)),
                cast(
                    AstType::ptr(AstType::uint(32)),
                    bin(
                        AstBinaryOp::Add,
                        v("a32", adj32_ty.clone()),
                        cast(
                            AstType::uint(64),
                            bin(
                                AstBinaryOp::Mul,
                                v("i32", AstType::uint(32)),
                                lit(40, 32, false),
                                AstType::uint(32),
                            ),
                        ),
                        AstType::uint(64),
                    ),
                ),
            ),
            expr_s(call(
                "printf",
                0x4020,
                vec![bin(
                    AstBinaryOp::Add,
                    v("a32", adj32_ty),
                    bin(
                        AstBinaryOp::Mul,
                        v("i", AstType::uint(64)),
                        lit(40, 64, false),
                        AstType::uint(64),
                    ),
                    AstType::uint(64),
                )],
                AstType::sint(32),
            )),
        ],
    );
    crate::display_c_types::apply_c_only_display_types(&mut f7, &view, 64);
    let c7 = emit(&f7);
    assert!(!c7.contains("a128[i]"), "D2-7 folded u128 stride 32: {c7}");
    assert!(!c7.contains("a32[i32]"), "D2-7 dropped u32 mul wrap: {c7}");
    assert!(
        !c7.contains("printf(a32[i])"),
        "D2-7 rewrote uncast Add in call: {c7}"
    );
}

#[test]
fn d2_8_9_10_11_18_expr_extra_guards() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut tx = db.begin();
    let u32_id = tx
        .intern_type(TypeDef::Int {
            bits: 32,
            signed: false,
        })
        .expect("u32");
    let s_id = tx
        .intern_type(TypeDef::Struct {
            name: "S".to_string(),
            size: 8,
            align: 4,
            is_packed: false,
            fields: vec![FieldDef {
                name: "x".to_string(),
                offset: 0,
                ty: u32_id,
            }],
        })
        .expect("S");
    tx.commit().expect("commit");
    let view = db.view();

    // D2-8: `uint8_t k = 1` stays a local (no `x < 1U`); `bool b = 2` becomes `true` (not `0`).
    let mut f8 = mk_fn(
        vec![vd("x", AstType::sint(32))],
        vec![],
        AstType::Bool,
        vec![
            vdecl("k", AstType::uint(8), lit(1, 8, false)),
            vdecl("b", AstType::Bool, lit(2, 32, false)),
            if_s(
                bin(
                    AstBinaryOp::Lt,
                    v("x", AstType::sint(32)),
                    v("k", AstType::uint(8)),
                    AstType::Bool,
                ),
                vec![ret(v("b", AstType::Bool))],
                None,
            ),
            ret(AstExpr::new(
                AstExprKind::BoolLit(false),
                AstType::Bool,
                None,
            )),
        ],
    );
    crate::display_expr_extra::run_extra_display_cleanups(&mut f8, &view);
    let c8 = emit(&f8);
    assert!(c8.contains("uint8_t k = 1"), "D2-8 inlined uint8_t: {c8}");
    assert!(
        c8.contains("return true;"),
        "D2-8 corrupted bool k = 2: {c8}"
    );

    // D2-9: `DoWhile` with preceding `continue` must NOT rewrite `while (t != 0)` -> `while (x != 0)`.
    let mut f9 = mk_fn(
        vec![vd("c", AstType::uint(32))],
        vec![vd("t", AstType::uint(32)), vd("x", AstType::uint(32))],
        AstType::uint(32),
        vec![
            AstStmt::new(
                AstStmtKind::DoWhile {
                    body: vec![
                        if_s(
                            v("c", AstType::uint(32)),
                            vec![
                                assign(v("x", AstType::uint(32)), lit(99, 32, false)),
                                AstStmt::new(AstStmtKind::Continue, None),
                            ],
                            None,
                        ),
                        assign(
                            v("t", AstType::uint(32)),
                            call("foo", 0x5000, vec![], AstType::uint(32)),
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
        "D2-9 rewrote across continue: {}",
        emit(&f9)
    );

    // D2-10: `malloc` local cast only to `const struct S *` or used in `Switch.selector` stays `void *`.
    let cs_ptr = AstType::const_ptr(AstType::Named {
        kind: "struct".to_string(),
        name: "S".to_string(),
        type_id: Some(s_id),
    });
    let s_ptr = AstType::ptr(AstType::Named {
        kind: "struct".to_string(),
        name: "S".to_string(),
        type_id: Some(s_id),
    });
    let mut f10 = mk_fn(
        vec![],
        vec![],
        AstType::Void,
        vec![
            vdecl(
                "p",
                AstType::ptr(AstType::Void),
                call(
                    "malloc",
                    0x5010,
                    vec![lit(8, 64, false)],
                    AstType::ptr(AstType::Void),
                ),
            ),
            expr_s(call(
                "rd",
                0x5020,
                vec![cast(cs_ptr, v("p", AstType::ptr(AstType::Void)))],
                AstType::Void,
            )),
            expr_s(call(
                "free",
                0x5030,
                vec![v("p", AstType::ptr(AstType::Void))],
                AstType::Void,
            )),
            vdecl(
                "q",
                AstType::ptr(AstType::Void),
                call(
                    "malloc",
                    0x5010,
                    vec![lit(8, 64, false)],
                    AstType::ptr(AstType::Void),
                ),
            ),
            expr_s(call(
                "wr",
                0x5040,
                vec![cast(s_ptr, v("q", AstType::ptr(AstType::Void)))],
                AstType::Void,
            )),
            AstStmt::new(
                AstStmtKind::Switch {
                    selector: cast(AstType::uint(64), v("q", AstType::ptr(AstType::Void))),
                    arms: vec![AstSwitchArm {
                        values: vec![0],
                        body: vec![AstStmt::new(AstStmtKind::Break, None)],
                        falls_through: false,
                    }],
                    default: None,
                },
                None,
            ),
        ],
    );
    crate::display_expr_extra::run_extra_display_cleanups(&mut f10, &view);
    let c10 = emit(&f10);
    assert!(
        c10.contains("void *p") && c10.contains("void *q"),
        "D2-10: {c10}"
    );

    // D2-11: `(uint32_t)i32_x == (int8_t)-1` must NOT become `i32_x == 255`.
    // D2-18: call named `f` at a DIFFERENT address must keep `(uint64_t)` arg cast.
    let mut f11 = mk_fn(
        vec![vd("x", AstType::sint(32))],
        vec![],
        AstType::Bool,
        vec![
            expr_s(call(
                "f",
                0x9999,
                vec![cast(AstType::uint(64), v("x", AstType::sint(32)))],
                AstType::Bool,
            )),
            ret(bin(
                AstBinaryOp::Eq,
                cast(AstType::uint(32), v("x", AstType::sint(32))),
                lit(0xff, 8, true),
                AstType::Bool,
            )),
        ],
    );
    crate::display_expr_extra::run_extra_display_cleanups(&mut f11, &view);
    let c11 = emit(&f11);
    assert!(!c11.contains("x == 255"), "D2-11 turned -1 into 255: {c11}");
    assert!(
        c11.contains("f((uint64_t)x)"),
        "D2-18 stripped non-self call cast: {c11}"
    );
}

#[test]
fn d2_12_13_14_15_16_17_21_and_1258_guards() {
    let i32p = AstType::ptr(AstType::sint(32));
    let u32p = AstType::ptr(AstType::uint(32));
    // D2-12: `Index`, mutual `*p + *q`, and `foo(p + 4)` all block retyping to `int32_t *`.
    let mut f12 = mk_fn(
        vec![vd("arr", i32p.clone())],
        vec![],
        AstType::uint(64),
        vec![
            vdecl(
                "p",
                u32p.clone(),
                cast(u32p.clone(), v("arr", i32p.clone())),
            ),
            vdecl(
                "q",
                u32p.clone(),
                cast(u32p.clone(), v("arr", i32p.clone())),
            ),
            vdecl(
                "r",
                u32p.clone(),
                cast(u32p.clone(), v("arr", i32p.clone())),
            ),
            vdecl(
                "s",
                u32p.clone(),
                cast(u32p.clone(), v("arr", i32p.clone())),
            ),
            expr_s(call(
                "foo",
                0x6000,
                vec![bin(
                    AstBinaryOp::Add,
                    v("r", u32p.clone()),
                    lit(4, 64, false),
                    u32p.clone(),
                )],
                AstType::Void,
            )),
            vdecl(
                "sum",
                AstType::uint(32),
                bin(
                    AstBinaryOp::Add,
                    deref(v("p", u32p.clone()), AstType::uint(32)),
                    deref(v("q", u32p.clone()), AstType::uint(32)),
                    AstType::uint(32),
                ),
            ),
            ret(cast(
                AstType::uint(64),
                idx(v("s", u32p), lit(0, 64, false), AstType::uint(32)),
            )),
        ],
    );
    crate::display_ptr_retype::retype_same_width_signed_ptrs(&mut f12, 64);
    let c12 = emit(&f12);
    for nm in ["uint32_t *p", "uint32_t *q", "uint32_t *r", "uint32_t *s"] {
        assert!(c12.contains(nm), "D2-12 retyped {nm}: {c12}");
    }

    // D2-13: `ptr_elem_bytes` respects explicit `ptr_bytes` (no TypeStore guessing).
    let vpp = AstType::ptr(AstType::ptr(AstType::Void));
    assert_eq!(crate::struct_promote::ptr_elem_bytes(&vpp, 4), Some(4));
    assert_eq!(crate::struct_promote::ptr_elem_bytes(&vpp, 8), Some(8));

    // D2-14: 40-long chain fails closed; `VarDecl.init` bad value invalidates; `free(const S *)` rejected.
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut tx = db.begin();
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
    let mut stmts = Vec::new();
    let mut cursors = new_fast_map();
    for i in 0..40 {
        cursors.insert(format!("c{i}"), (ops_id, 16, false));
        let rhs = if i + 1 < 40 {
            v(&format!("c{}", i + 1), AstType::uint(64))
        } else {
            lit(0x1234, 64, false)
        };
        stmts.push(assign(v(&format!("c{i}"), AstType::uint(64)), rhs));
    }
    let mut invalid = new_fast_set();
    crate::struct_promote_retype::check_cursor_assigns_fixpoint(
        &stmts,
        view.types(),
        &new_fast_map(),
        &mut cursors,
        &mut invalid,
        64,
    );
    assert!(
        cursors.is_empty(),
        "D2-14 chain did not fail closed: {cursors:?}"
    );

    let mut c_vd = new_fast_map();
    c_vd.insert("n".to_string(), (ops_id, 16, false));
    let mut inv_vd = new_fast_set();
    crate::struct_promote_retype::check_cursor_assigns_fixpoint(
        &[vdecl("n", AstType::uint(64), lit(0x1234, 64, false))],
        view.types(),
        &new_fast_map(),
        &mut c_vd,
        &mut inv_vd,
        64,
    );
    assert!(c_vd.is_empty(), "D2-14 missed VarDecl.init");

    let mut c_free = new_fast_map();
    c_free.insert("p".to_string(), (ops_id, 16, true));
    let mut env_f = new_fast_map();
    env_f.insert("p".to_string(), AstType::ptr(AstType::Void));
    let mut prom = new_fast_set();
    prom.insert("p".to_string());
    let f_free = mk_fn(
        vec![],
        vec![vd("p", AstType::ptr(AstType::Void))],
        AstType::Void,
        vec![expr_s(call(
            "free",
            0x6010,
            vec![v("p", AstType::ptr(AstType::Void))],
            AstType::Void,
        ))],
    );
    assert!(
        crate::struct_promote_retype::compute_retype_set(
            &f_free,
            &c_free,
            &env_f,
            &prom,
            view.types(),
            64
        )
        .is_empty(),
        "D2-14 allowed uncast free(const S *)"
    );

    // D2-21: `propagate_self_ref_cursors` ORs `is_const` and rejects `(uint32_t)cur`.
    let mut c21 = new_fast_map();
    c21.insert("m".to_string(), (ops_id, 16, false));
    c21.insert("k".to_string(), (ops_id, 16, true));
    crate::struct_promote_check::propagate_self_ref_cursors(
        &[
            assign(v("x", AstType::uint(64)), v("m", AstType::uint(64))),
            assign(v("x", AstType::uint(64)), v("k", AstType::uint(64))),
            assign(
                v("bad", AstType::uint(64)),
                cast(AstType::uint(32), v("m", AstType::uint(64))),
            ),
        ],
        view.types(),
        &mut c21,
        &new_fast_set(),
        64,
    );
    assert_eq!(
        c21.get("x").map(|t| t.2),
        Some(true),
        "D2-21 did not OR is_const"
    );
    assert!(!c21.contains_key("bad"), "D2-21 peeled narrowing cast");

    // D2-15: written-through `uint64_t *` vtable cursor must NOT be retyped to `const struct Ops *`.
    let ops_arr = AstType::Array {
        elem: Box::new(AstType::Named {
            kind: "struct".to_string(),
            name: "Ops".to_string(),
            type_id: Some(ops_id),
        }),
        len: 2,
    };
    let u64p = AstType::ptr(AstType::uint(64));
    let mut f15 = mk_fn(
        vec![],
        vec![],
        AstType::uint(32),
        vec![
            vdecl(
                "vt",
                u64p.clone(),
                cast(u64p.clone(), g("table", 0x7000, ops_arr)),
            ),
            assign(
                deref(
                    cast(
                        AstType::ptr(AstType::uint(32)),
                        bin(
                            AstBinaryOp::Add,
                            v("vt", u64p.clone()),
                            lit(8, 64, false),
                            AstType::uint(64),
                        ),
                    ),
                    AstType::uint(32),
                ),
                lit(1, 32, false),
            ),
            ret(deref(
                cast(
                    AstType::ptr(AstType::uint(32)),
                    bin(
                        AstBinaryOp::Add,
                        v("vt", u64p),
                        lit(8, 64, false),
                        AstType::uint(64),
                    ),
                ),
                AstType::uint(32),
            )),
        ],
    );
    crate::vtable_promote::promote_vtable_calls(&mut f15, &view);
    assert!(
        !emit(&f15).contains("const struct Ops *vt"),
        "D2-15 retyped written cursor: {}",
        emit(&f15)
    );

    // D2-17: `&const_char[1]` must stay `const` (not retype int local to mutable `int8_t *`).
    let mut f17 = mk_fn(
        vec![vd("cs", AstType::c_str())],
        vec![],
        AstType::uint(8),
        vec![
            vdecl(
                "p",
                AstType::uint(64),
                cast(
                    AstType::uint(64),
                    addr_of(
                        idx(
                            v("cs", AstType::c_str()),
                            lit(1, 64, false),
                            AstType::uint(8),
                        ),
                        AstType::ptr(AstType::uint(8)),
                    ),
                ),
            ),
            ret(deref(
                cast(AstType::ptr(AstType::uint(8)), v("p", AstType::uint(64))),
                AstType::uint(8),
            )),
        ],
    );
    crate::display_type_opt::retype_ptr_only_int_locals(&mut f17, &view);
    let c17 = emit(&f17);
    assert!(
        !c17.contains("uint8_t *p =") || c17.contains("const uint8_t *p ="),
        "D2-17 dropped const: {c17}"
    );

    // #1258: `*(uint32_t *)(prev + 4) = 0xffffffffU` must NOT emit `(uint32_t)prev[1] = ...`.
    let mut f1258 = mk_fn(
        vec![
            vd("prev", i32p.clone()),
            vd("cprev", AstType::const_ptr(AstType::sint(32))),
        ],
        vec![],
        AstType::Void,
        vec![
            assign(
                deref(
                    cast(
                        AstType::ptr(AstType::uint(32)),
                        bin(
                            AstBinaryOp::Add,
                            v("prev", i32p),
                            lit(4, 64, false),
                            AstType::uint(64),
                        ),
                    ),
                    AstType::uint(32),
                ),
                lit(0xffff_ffff, 32, false),
            ),
            assign(
                deref(
                    cast(
                        AstType::ptr(AstType::uint(32)),
                        bin(
                            AstBinaryOp::Add,
                            v("cprev", AstType::const_ptr(AstType::sint(32))),
                            lit(4, 64, false),
                            AstType::uint(64),
                        ),
                    ),
                    AstType::uint(32),
                ),
                lit(0, 32, false),
            ),
        ],
    );
    let env1258 = crate::display_type_opt::collect_consistent_env(&f1258);
    crate::display_expr_opt::simplify_display_exprs_stmts(&mut f1258.body, &env1258, 8, 0);
    let c1258 = emit(&f1258);
    assert!(
        !c1258.contains("(uint32_t)prev[1] ="),
        "#1258 emitted invalid LHS cast: {c1258}"
    );
    assert!(
        c1258.contains("prev[1] ="),
        "#1258 should emit prev[1] =: {c1258}"
    );
    assert!(
        !c1258.contains("cprev[1] ="),
        "#1258 wrote through const ptr: {c1258}"
    );
}

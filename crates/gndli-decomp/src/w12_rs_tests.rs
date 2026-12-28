// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-12 readable-Rust retyping, DWARF display-type, literal, `Wrapping`, and bounds tests.

use std::collections::BTreeMap;

use gndli_core::{ArchId, Endianness, FieldDef, ProgramDb, TypeDef, new_fast_map, new_fast_set};

use crate::ast::{
    AstBinaryOp as Op, AstExpr, AstExprKind as EK, AstStmtKind as SK, AstType, AstUnaryOp as UOp,
};
use crate::print_rs::{emit_rs_func_with_opts, rs_usize_ty};
#[cfg(not(target_arch = "wasm32"))]
use crate::w12_soundness_tests::assert_rustc_2024_ok;
use crate::w12_soundness_tests::{
    assign, av, bin, cast, decl, eopts, lit, mk_fn, ropts, s, st, u, un, v,
};

#[test]
fn w12_post_loop_recheck_and_const_ptr_and_bool() {
    // Post-loop recheck: positive and negative (mutated ptr after guard).
    let mk_rc = |mutate_p: bool| {
        let pu8 = AstType::ptr(u(8));
        let mut lb = vec![
            st(SK::If {
                cond: bin(
                    Op::Ne,
                    un(UOp::Deref, v("p", pu8.clone()), u(8)),
                    un(UOp::Deref, v("q", pu8.clone()), u(8)),
                    AstType::Bool,
                ),
                then_body: vec![st(SK::Break)],
                else_body: None,
            }),
            assign(
                v("n", u(32)),
                bin(Op::Add, v("n", u(32)), lit(1, 32, false), u(32)),
            ),
        ];
        if mutate_p {
            lb.push(assign(
                v("p", pu8.clone()),
                bin(Op::Add, v("p", pu8.clone()), lit(1, 64, false), pu8.clone()),
            ));
        }
        mk_fn(
            "rc",
            u(32),
            vec![
                av("p", pu8.clone()),
                av("q", pu8.clone()),
                av("lim", u(32)),
                av("n", u(32)),
                av("best", u(32)),
            ],
            vec![],
            vec![
                st(SK::DoWhile {
                    body: lb,
                    cond: bin(Op::Ne, v("lim", u(32)), v("n", u(32)), AstType::Bool),
                }),
                st(SK::If {
                    cond: bin(
                        Op::Eq,
                        un(UOp::Deref, v("p", pu8.clone()), u(8)),
                        un(UOp::Deref, v("q", pu8), u(8)),
                        AstType::Bool,
                    ),
                    then_body: vec![st(SK::If {
                        cond: bin(Op::Lt, v("best", u(32)), v("lim", u(32)), AstType::Bool),
                        then_body: vec![
                            assign(v("best", u(32)), v("lim", u(32))),
                            st(SK::Return(Some(v("best", u(32))))),
                        ],
                        else_body: None,
                    })],
                    else_body: Some(vec![st(SK::If {
                        cond: bin(Op::Gt, v("n", u(32)), v("best", u(32)), AstType::Bool),
                        then_body: vec![
                            st(SK::If {
                                cond: bin(Op::Eq, v("lim", u(32)), v("n", u(32)), AstType::Bool),
                                then_body: vec![
                                    assign(v("best", u(32)), v("lim", u(32))),
                                    st(SK::Return(Some(v("best", u(32))))),
                                ],
                                else_body: None,
                            }),
                            assign(v("best", u(32)), v("n", u(32))),
                        ],
                        else_body: None,
                    })]),
                }),
                st(SK::Return(Some(v("best", u(32))))),
            ],
        )
    };
    let mut rc_ok = mk_rc(false);
    crate::display_w12_ptr::fold_redundant_post_loop_rechecks(&mut rc_ok);
    let c1 = crate::print_c::emit_c_func(&rc_ok, &crate::PrintCConfig::default()).0;
    assert!(!c1.contains("*p == *q"), "recheck not folded:\n{c1}");

    let mut rc_bad = mk_rc(true);
    crate::display_w12_ptr::fold_redundant_post_loop_rechecks(&mut rc_bad);
    let c2 = crate::print_c::emit_c_func(&rc_bad, &crate::PrintCConfig::default()).0;
    assert!(
        c2.contains("*p == *q"),
        "unsoundly folded recheck after p write:\n{c2}"
    );

    // Read-only `*mut u8` -> `*const u8`, rejected on write.
    let cp = AstType::const_ptr(u(8));
    let mp = AstType::ptr(u(8));
    let mk_cp = |write_through: bool| {
        let mut body = vec![decl(
            "cur",
            mp.clone(),
            cast(mp.clone(), v("src", cp.clone())),
        )];
        if write_through {
            body.push(assign(
                un(UOp::Deref, v("cur", mp.clone()), u(8)),
                lit(1, 8, false),
            ));
        }
        body.push(st(SK::If {
            cond: bin(
                Op::Eq,
                v("cur", mp.clone()),
                bin(Op::Add, v("src", cp.clone()), lit(4, 64, false), cp.clone()),
                AstType::Bool,
            ),
            then_body: vec![st(SK::Return(Some(lit(0, 8, false))))],
            else_body: None,
        }));
        body.push(st(SK::Return(Some(un(
            UOp::Deref,
            v("cur", mp.clone()),
            u(8),
        )))));
        mk_fn("cpf", u(8), vec![av("src", cp.clone())], vec![], body)
    };
    let r_ro = emit_rs_func_with_opts(&mk_cp(false), &ropts(64)).0;
    assert!(
        !r_ro.contains("cast_mut"),
        "spurious cast_mut remained:\n{r_ro}"
    );
    let r_rw = emit_rs_func_with_opts(&mk_cp(true), &ropts(64)).0;
    assert!(
        r_rw.contains("cast_mut"),
        "written ptr must stay *mut:\n{r_rw}"
    );

    // Bool promotion: positive and negative (assigned 2).
    let mk_bf = |bad_val: u128| {
        mk_fn(
            "bf",
            s(32),
            vec![av("a", u(32)), av("b", u(32))],
            vec![av("flag", u(32))],
            vec![
                assign(
                    v("flag", u(32)),
                    cast(
                        u(32),
                        bin(Op::Lt, v("a", u(32)), v("b", u(32)), AstType::Bool),
                    ),
                ),
                st(SK::If {
                    cond: bin(Op::Eq, v("a", u(32)), lit(0, 32, false), AstType::Bool),
                    then_body: vec![assign(v("flag", u(32)), lit(bad_val, 32, false))],
                    else_body: None,
                }),
                st(SK::If {
                    cond: bin(
                        Op::Eq,
                        cast(u(8), v("flag", u(32))),
                        lit(0, 8, false),
                        AstType::Bool,
                    ),
                    then_body: vec![st(SK::Return(Some(lit(1, 32, true))))],
                    else_body: None,
                }),
                st(SK::Return(Some(lit(0, 32, true)))),
            ],
        )
    };
    let rb_ok = emit_rs_func_with_opts(&mk_bf(1), &ropts(64)).0;
    assert!(rb_ok.contains("if !flag"), "expected bool flag:\n{rb_ok}");
    let rb_bad = emit_rs_func_with_opts(&mk_bf(2), &ropts(64)).0;
    assert!(
        !rb_bad.contains("if !flag"),
        "must not promote flag assigned 2:\n{rb_bad}"
    );
}

#[test]
fn w12_dwarf_size_t_and_char_ptr_signedness_guard() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut tx = db.begin();
    let u64_id = tx
        .intern_type(TypeDef::Int {
            bits: 64,
            signed: false,
        })
        .expect("u64");
    let sz_id = tx
        .intern_type(TypeDef::Typedef {
            name: "size_t".to_string(),
            target: u64_id,
        })
        .expect("size_t");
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
    let sigs = BTreeMap::new();

    // Write-only `char *` on x86_64 becomes `*mut u8` with `b'='` and `b'\0'`; `size_t` -> `usize`.
    let mut p_len = av("len", u(64));
    p_len.type_id = Some(sz_id);
    let mut p_dst = av("dst", AstType::ptr(s(8)));
    p_dst.type_id = Some(chp_id);
    let mut f_wo = mk_fn(
        "wo",
        u(64),
        vec![p_dst.clone(), p_len.clone()],
        vec![],
        vec![
            assign(
                un(UOp::Deref, v("dst", AstType::ptr(s(8))), s(8)),
                lit(61, 8, false),
            ),
            assign(
                AstExpr::new(
                    EK::Index {
                        base: Box::new(v("dst", AstType::ptr(s(8)))),
                        index: Box::new(lit(1, 64, false)),
                    },
                    s(8),
                    None,
                ),
                lit(0, 8, false),
            ),
            st(SK::Return(Some(v("len", u(64))))),
        ],
    );
    f_wo.ret_type_id = Some(sz_id);
    crate::display_rs_types::apply_rs_only_display_types(&mut f_wo, &view, 64, &sigs);
    let r_wo = emit_rs_func_with_opts(&f_wo, &ropts(64)).0;
    assert!(
        r_wo.contains("dst: *mut u8, len: usize) -> usize"),
        "{r_wo}"
    );
    assert!(
        r_wo.contains("= b'=';") && r_wo.contains("= b'\\0';"),
        "{r_wo}"
    );

    // Mismatched `ptr_bits == 32` must NOT map 64-bit `size_t` to `usize`.
    let mut f_32 = mk_fn(
        "m32",
        u(64),
        vec![p_len],
        vec![],
        vec![st(SK::Return(Some(v("len", u(64)))))],
    );
    crate::display_rs_types::apply_rs_only_display_types(&mut f_32, &view, 32, &sigs);
    assert_eq!(f_32.params[0].ty, u(64));

    // Sign-extended read of `char *` on x86_64 MUST stay `*mut i8`!
    let mut f_rd = mk_fn(
        "rd",
        s(32),
        vec![p_dst],
        vec![],
        vec![st(SK::Return(Some(cast(
            s(32),
            un(UOp::Deref, v("dst", AstType::ptr(s(8))), s(8)),
        ))))],
    );
    crate::display_rs_types::apply_rs_only_display_types(&mut f_rd, &view, 64, &sigs);
    assert_eq!(f_rd.params[0].ty, AstType::ptr(s(8)));
}

#[test]
fn w12_literals_narrow_bitand_rustc_fixes_and_wrapping() {
    // 1. `u8` integer-only local stays `48` (not `b'0'`); `u8` from `*p` prints `b'*'`.
    // 2. `x as u64 & 1 != 0` -> `x & 1 != 0`, while `b as u64 & 0x100` stays `as u64`.
    // 3. `0u32.wrapping_sub(x)` (E0689), `x.wrapping_neg()` (E0600), `b"hi\0".as_ptr()` (E0308),
    //    `x.wrapping_add(0xfffffffb)` -> `x.wrapping_sub(5)`, ternary `0xfffffffffffffffb` -> `-5`.
    let f = mk_fn(
        "lit_hyg",
        s(32),
        vec![
            av("x", u(32)),
            av("b", u(8)),
            av("p", AstType::const_ptr(u(8))),
        ],
        vec![],
        vec![
            decl("st_v", u(8), lit(16, 8, false)),
            decl(
                "ch",
                u(8),
                un(UOp::Deref, v("p", AstType::const_ptr(u(8))), u(8)),
            ),
            decl(
                "s_ptr",
                AstType::const_ptr(u(8)),
                AstExpr::new(EK::StrLit("hi".to_string()), AstType::c_str(), None),
            ),
            decl(
                "zsub",
                u(32),
                bin(Op::Sub, lit(0, 32, false), v("x", u(32)), u(32)),
            ),
            decl("uneg", u(32), un(UOp::Neg, v("x", u(32)), u(32))),
            decl(
                "sneg",
                u(32),
                bin(Op::Add, v("x", u(32)), lit(0xffff_fffb, 32, false), u(32)),
            ),
            st(SK::If {
                cond: bin(Op::Ne, v("st_v", u(8)), lit(48, 8, false), AstType::Bool),
                then_body: vec![st(SK::Expr(v("s_ptr", AstType::const_ptr(u(8)))))],
                else_body: None,
            }),
            st(SK::If {
                cond: bin(Op::Eq, v("ch", u(8)), lit(42, 8, false), AstType::Bool),
                then_body: vec![st(SK::Return(Some(cast(s(32), v("zsub", u(32))))))],
                else_body: None,
            }),
            st(SK::If {
                cond: bin(
                    Op::BitAnd,
                    cast(u(64), v("x", u(32))),
                    lit(1, 64, false),
                    u(64),
                ),
                then_body: vec![st(SK::Return(Some(cast(s(32), v("uneg", u(32))))))],
                else_body: None,
            }),
            st(SK::If {
                cond: bin(
                    Op::BitAnd,
                    cast(u(64), v("b", u(8))),
                    lit(0x100, 64, false),
                    u(64),
                ),
                then_body: vec![st(SK::Return(Some(cast(s(32), v("sneg", u(32))))))],
                else_body: None,
            }),
            st(SK::Return(Some(AstExpr::new(
                EK::Ternary {
                    cond: Box::new(bin(Op::Eq, v("x", u(32)), lit(0, 32, false), AstType::Bool)),
                    then_expr: Box::new(lit(0, 64, false)),
                    else_expr: Box::new(lit(0xffff_ffff_ffff_fffb, 64, false)),
                },
                u(64),
                None,
            )))),
        ],
    );
    let rs = emit_rs_func_with_opts(&f, &ropts(64)).0;
    assert!(!rs.contains("b'0'"), "state 48 rendered as b'0':\n{rs}");
    assert!(
        rs.contains("ch == b'*'"),
        "mem byte did not render as b'*':\n{rs}"
    );
    assert!(
        rs.contains("0u32.wrapping_sub(x)"),
        "E0689 not fixed:\n{rs}"
    );
    assert!(rs.contains("x.wrapping_neg()"), "E0600 not fixed:\n{rs}");
    assert!(rs.contains(r#"b"hi\0".as_ptr()"#), "E0308 not fixed:\n{rs}");
    assert!(
        rs.contains("x.wrapping_sub(5)"),
        "small neg add not folded:\n{rs}"
    );
    assert!(
        rs.contains("if x & 1 != 0"),
        "narrow bitand not peeled:\n{rs}"
    );
    assert!(
        rs.contains("b as u64 & 0x100"),
        "wide mask unsoundly peeled:\n{rs}"
    );
    assert!(
        rs.contains("if x == 0 { 0 } else { -5 }"),
        "ternary lit not narrowed:\n{rs}"
    );
    #[cfg(not(target_arch = "wasm32"))]
    assert_rustc_2024_ok("lit_hyg", &rs);

    // `usize` group must NOT promote when `ptr_bits == 0`.
    let fu = mk_fn(
        "u0",
        rs_usize_ty(),
        vec![av("n", rs_usize_ty())],
        vec![],
        vec![
            decl("k", u(32), lit(0, 32, false)),
            assign(
                v("k", u(32)),
                bin(Op::Add, v("k", u(32)), lit(1, 32, false), u(32)),
            ),
            st(SK::Return(Some(v("k", u(32))))),
        ],
    );
    let ru0 = emit_rs_func_with_opts(&fu, &ropts(0)).0;
    assert!(
        ru0.contains("let mut k: u32 = 0;"),
        "promoted on ptr_bits=0:\n{ru0}"
    );

    // `Wrapping` on a TEA-like loop + `rustc --edition 2024` + `W` name-collision fallback.
    let tea_step = |a: &str, b: &str, k0: u128, k1: u128| {
        let t0 = bin(
            Op::Add,
            bin(Op::Shl, v(b, u(32)), lit(4, 32, false), u(32)),
            lit(k0, 32, false),
            u(32),
        );
        let t1 = bin(
            Op::Add,
            bin(Op::Shr, v(b, u(32)), lit(5, 32, false), u(32)),
            lit(k1, 32, false),
            u(32),
        );
        let t2 = bin(Op::Add, v(b, u(32)), v("sum", u(32)), u(32));
        assign(
            v(a, u(32)),
            bin(
                Op::Add,
                v(a, u(32)),
                bin(Op::BitXor, bin(Op::BitXor, t0, t1, u(32)), t2, u(32)),
                u(32),
            ),
        )
    };
    let mut f_tea = mk_fn(
        "tea_like",
        u(32),
        vec![],
        vec![],
        vec![
            decl("v0", u(32), lit(0x1122_3344, 32, false)),
            decl("v1", u(32), lit(0x5566_7788, 32, false)),
            decl("sum", u(32), lit(0, 32, false)),
            st(SK::DoWhile {
                body: vec![
                    assign(
                        v("sum", u(32)),
                        bin(Op::Add, v("sum", u(32)), lit(0x9e37_79b9, 32, false), u(32)),
                    ),
                    tea_step("v0", "v1", 0x0123_4567, 0x89ab_cdef),
                    tea_step("v1", "v0", 0xfedc_ba98, 0x7654_3210),
                ],
                cond: bin(
                    Op::Ne,
                    v("sum", u(32)),
                    lit(0xc6ef_3720, 32, false),
                    AstType::Bool,
                ),
            }),
            st(SK::Return(Some(bin(
                Op::BitXor,
                v("v0", u(32)),
                v("v1", u(32)),
                u(32),
            )))),
        ],
    );
    let r_tea = emit_rs_func_with_opts(&f_tea, &ropts(64)).0;
    assert!(r_tea.contains("use core::num::Wrapping as W;"), "{r_tea}");
    assert!(!r_tea.contains(".wrapping_add("), "{r_tea}");
    #[cfg(not(target_arch = "wasm32"))]
    assert_rustc_2024_ok("tea_wrap", &r_tea);

    let r_tea_ex = emit_rs_func_with_opts(&f_tea, &eopts(64)).0;
    assert!(!r_tea_ex.contains("core::num::Wrapping"), "{r_tea_ex}");

    // Collision with param named `W` must not emit `as W;`.
    f_tea.params.push(av("W", u(32)));
    let r_tea_col = emit_rs_func_with_opts(&f_tea, &ropts(64)).0;
    assert!(!r_tea_col.contains("as W;"), "{r_tea_col}");
}

#[test]
fn w12_ptr_array_loop_secondary_and_bounded_signed_trunc() {
    let arr_ty = AstType::Array {
        elem: Box::new(u(32)),
        len: 8,
    };
    let pu32 = AstType::ptr(u(32));
    let mk_pl = |step: u128| {
        let addr_idx = |k: u128| {
            un(
                UOp::AddrOf,
                AstExpr::new(
                    EK::Index {
                        base: Box::new(v("arr", arr_ty.clone())),
                        index: Box::new(lit(k, 64, false)),
                    },
                    u(32),
                    None,
                ),
                pu32.clone(),
            )
        };
        mk_fn(
            "pl",
            u(8),
            vec![],
            vec![av("arr", arr_ty.clone())],
            vec![
                decl("acc", u(8), lit(10, 8, false)),
                decl("p", pu32.clone(), addr_idx(1)),
                st(SK::While {
                    cond: AstExpr::bool_lit(true, None),
                    body: vec![
                        decl(
                            "q",
                            pu32.clone(),
                            bin(
                                Op::Add,
                                v("p", pu32.clone()),
                                lit(4, 64, false),
                                pu32.clone(),
                            ),
                        ),
                        st(SK::If {
                            cond: bin(Op::Eq, v("q", pu32.clone()), addr_idx(8), AstType::Bool),
                            then_body: vec![st(SK::Break)],
                            else_body: None,
                        }),
                        assign(
                            v("acc", u(8)),
                            bin(Op::Add, v("acc", u(8)), lit(step, 8, false), u(8)),
                        ),
                        assign(v("p", pu32.clone()), v("q", pu32.clone())),
                    ],
                }),
                st(SK::Return(Some(v("acc", u(8))))),
            ],
        )
    };
    // 10 + 7 * 7 = 59 <= 255 -> `acc += 7`.
    let r_ok = emit_rs_func_with_opts(&mk_pl(7), &ropts(64)).0;
    assert!(
        r_ok.contains("acc += 7;"),
        "expected bounded acc += 7:\n{r_ok}"
    );
    // 10 + 7 * 40 = 290 > 255 -> MUST stay `wrapping_add(40)`.
    let r_ov = emit_rs_func_with_opts(&mk_pl(40), &ropts(64)).0;
    assert!(
        r_ov.contains("acc.wrapping_add(40)"),
        "must keep wrapping_add on overflow:\n{r_ov}"
    );

    // Bounded signed trunc add: `v = 0` -> `(v - 9) as i16`; unbounded param `p` stays `wrapping_sub`.
    let fb = mk_fn(
        "bst",
        u(16),
        vec![av("p", s(32))],
        vec![],
        vec![
            decl("v0", s(32), lit(0, 32, true)),
            decl(
                "a",
                u(16),
                bin(Op::Sub, v("v0", s(32)), lit(9, 32, false), u(32)),
            ),
            decl(
                "b",
                u(16),
                bin(Op::Sub, v("p", s(32)), lit(9, 32, false), u(32)),
            ),
            st(SK::Return(Some(bin(
                Op::BitXor,
                v("a", u(16)),
                v("b", u(16)),
                u(16),
            )))),
        ],
    );
    let rb = emit_rs_func_with_opts(&fb, &ropts(64)).0;
    assert!(
        rb.contains("(v0 - 9) as u16"),
        "expected bounded (v0 - 9) as u16:\n{rb}"
    );
    assert!(
        rb.contains("wrapping_sub(9)"),
        "unbounded p must keep wrapping_sub:\n{rb}"
    );
}

#[test]
fn w12_struct_cursor_step_alias_and_const_guard() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut tx = db.begin();
    let u64_id = tx
        .intern_type(TypeDef::Int {
            bits: 64,
            signed: false,
        })
        .expect("u64");
    let node_id = tx
        .intern_type(TypeDef::Struct {
            name: "Item".to_string(),
            size: 16,
            align: 8,
            is_packed: false,
            fields: vec![
                FieldDef {
                    name: "a".to_string(),
                    offset: 0,
                    ty: u64_id,
                },
                FieldDef {
                    name: "b".to_string(),
                    offset: 8,
                    ty: u64_id,
                },
            ],
        })
        .expect("Item");
    tx.commit().expect("commit");
    let view = db.view();
    let pu32 = AstType::ptr(u(32));
    let body = vec![decl(
        "nxt",
        pu32.clone(),
        bin(Op::Add, v("cur", pu32.clone()), lit(16, 64, false), pu32),
    )];
    let mut aliases = new_fast_map();
    aliases.insert("nxt".to_string(), ("cur".to_string(), 16));

    // Non-const `cur` -> non-const `nxt` at stride 16 is retained.
    let mut cursors = new_fast_map();
    cursors.insert("cur".to_string(), (node_id, 16, false));
    cursors.insert("nxt".to_string(), (node_id, 16, false));
    let mut invalid = new_fast_set();
    crate::struct_promote_retype::check_cursor_assigns_fixpoint(
        &body,
        view.types(),
        &aliases,
        &mut cursors,
        &mut invalid,
        64,
    );
    assert!(cursors.contains_key("nxt"), "step alias should stay valid");

    // Const `cur` -> non-const `nxt` MUST be rejected.
    let mut c_cursors = new_fast_map();
    c_cursors.insert("cur".to_string(), (node_id, 16, true));
    c_cursors.insert("nxt".to_string(), (node_id, 16, false));
    let mut c_invalid = new_fast_set();
    crate::struct_promote_retype::check_cursor_assigns_fixpoint(
        &body,
        view.types(),
        &aliases,
        &mut c_cursors,
        &mut c_invalid,
        64,
    );
    assert!(
        !c_cursors.contains_key("nxt"),
        "const->mut cursor must be rejected"
    );
}

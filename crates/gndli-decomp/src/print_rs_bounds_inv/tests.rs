// SPDX-License-Identifier: MIT OR Apache-2.0
//! Regression tests for Wave-10 adversarial audit findings `BD-1..BD-8`, `CF-1..CF-7`,
//! and related bounds / control-flow minors.

use gndli_core::{Address, AddressSpaceId};

use crate::ast::{
    AstBinaryOp as Op, AstExpr, AstExprKind as EK, AstFunc, AstStmt, AstStmtKind as SK, AstType,
    AstUnaryOp as UOp, AstVar,
};
use crate::print_rs::{PrintRsOptions, emit_rs_func_with_opts, rs_usize_ty};
use crate::rust_goto_lower::RsStmt;
use crate::rust_sm_util::{has_unlabeled_bc_under_lblock, rs_stmt_count, wrap_labeled_while};

fn u8t() -> AstType {
    AstType::uint(8)
}
fn i8t() -> AstType {
    AstType::sint(8)
}
fn u16t() -> AstType {
    AstType::uint(16)
}
fn u32t() -> AstType {
    AstType::uint(32)
}
fn i32t() -> AstType {
    AstType::sint(32)
}
fn u64t() -> AstType {
    AstType::uint(64)
}
fn i64t() -> AstType {
    AstType::sint(64)
}
fn f64t() -> AstType {
    AstType::Float { bits: 64 }
}
fn arr_ty(elem: AstType, len: u64) -> AstType {
    AstType::Array {
        elem: Box::new(elem),
        len,
    }
}
fn av(n: &str, ty: AstType) -> AstVar {
    AstVar {
        name: n.to_string(),
        ty,
        type_id: None,
        stack_offset: None,
    }
}
fn v(n: &str, ty: AstType) -> AstExpr {
    AstExpr::var(n.to_string(), ty, None)
}
fn lit(val: u128, bits: u16, signed: bool) -> AstExpr {
    AstExpr::int_lit(val, bits, signed, None)
}
fn cast(t: AstType, e: AstExpr) -> AstExpr {
    AstExpr::new(
        EK::Cast {
            target: t.clone(),
            expr: Box::new(e),
        },
        t,
        None,
    )
}
fn bin(op: Op, l: AstExpr, r: AstExpr, ty: AstType) -> AstExpr {
    AstExpr::new(
        EK::Binary {
            op,
            lhs: Box::new(l),
            rhs: Box::new(r),
        },
        ty,
        None,
    )
}
fn un(op: UOp, a: AstExpr, ty: AstType) -> AstExpr {
    AstExpr::new(
        EK::Unary {
            op,
            arg: Box::new(a),
        },
        ty,
        None,
    )
}
fn cmp(op: Op, l: AstExpr, r: AstExpr) -> AstExpr {
    bin(op, l, r, AstType::Bool)
}
fn idx(b: AstExpr, i: AstExpr, ty: AstType) -> AstExpr {
    AstExpr::new(
        EK::Index {
            base: Box::new(b),
            index: Box::new(i),
        },
        ty,
        None,
    )
}
fn call_g(name: &str, args: Vec<AstExpr>, ret_ty: AstType) -> AstExpr {
    let g = AstExpr::new(
        EK::Global {
            name: name.to_string(),
            addr: Address::new(AddressSpaceId(0), 0x2000),
        },
        AstType::Void,
        None,
    );
    AstExpr::new(
        EK::Call {
            callee: Box::new(g),
            args,
            target_addr: None,
        },
        ret_ty,
        None,
    )
}
fn st(k: SK) -> AstStmt {
    AstStmt::new(k, None)
}
fn decl(n: &str, ty: AstType, e: AstExpr) -> AstStmt {
    st(SK::VarDecl {
        var: av(n, ty),
        init: Some(e),
    })
}
fn asgn(n: &str, ty: AstType, e: AstExpr) -> AstStmt {
    st(SK::Assign {
        lhs: v(n, ty),
        rhs: e,
    })
}
fn ret(e: AstExpr) -> AstStmt {
    st(SK::Return(Some(e)))
}
fn ifs(c: AstExpr, t: Vec<AstStmt>, e: Option<Vec<AstStmt>>) -> AstStmt {
    st(SK::If {
        cond: c,
        then_body: t,
        else_body: e,
    })
}
fn mk_fn(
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
        lifted_op_count: 1,
        calling_conv: None,
        arity_mismatch_count: 0,
    }
}
fn opts(exact: bool, ptr_bits: u16) -> PrintRsOptions {
    PrintRsOptions {
        exact_wrapping: exact,
        wrap_unsafe: true,
        ptr_bits,
        ..PrintRsOptions::default()
    }
}
fn emit64(f: &AstFunc) -> String {
    emit_rs_func_with_opts(f, &opts(false, 64)).0
}

#[test]
fn bd1_negative_index_addr_does_not_inflate_ptr_min_off() {
    let at = arr_ty(u8t(), 8);
    let pu8 = AstType::ptr(u8t());
    let neg1 = lit(u64::MAX as u128, 64, true);
    let f = mk_fn(
        "bd1",
        u8t(),
        vec![],
        vec![av("arr", at.clone())],
        vec![
            decl(
                "p",
                pu8.clone(),
                un(
                    UOp::AddrOf,
                    idx(v("arr", at), lit(1, 64, false), u8t()),
                    pu8.clone(),
                ),
            ),
            decl(
                "q",
                pu8.clone(),
                un(
                    UOp::AddrOf,
                    idx(v("p", pu8.clone()), neg1.clone(), u8t()),
                    pu8.clone(),
                ),
            ),
            ret(idx(v("q", pu8), neg1, u8t())),
        ],
    );
    let out = emit64(&f);
    assert!(
        out.contains("q.wrapping_sub(1)"),
        "expected q.wrapping_sub(1):\n{out}"
    );
}

#[test]
fn bd2_ptr_byte_add_does_not_count_as_element_stride() {
    let at = arr_ty(u32t(), 8);
    let pu32 = AstType::ptr(u32t());
    let neg2 = lit((-2i64) as u64 as u128, 64, true);
    let f = mk_fn(
        "bd2",
        u32t(),
        vec![],
        vec![av("arr", at.clone())],
        vec![
            decl(
                "p",
                pu32.clone(),
                un(
                    UOp::AddrOf,
                    idx(v("arr", at), lit(1, 64, false), u32t()),
                    pu32.clone(),
                ),
            ),
            decl(
                "q",
                pu32.clone(),
                cast(
                    pu32.clone(),
                    bin(
                        Op::Add,
                        cast(u64t(), v("p", pu32.clone())),
                        lit(1, 64, false),
                        u64t(),
                    ),
                ),
            ),
            ret(idx(v("q", pu32), neg2, u32t())),
        ],
    );
    let out = emit64(&f);
    assert!(
        out.contains("wrapping_sub(2)"),
        "expected wrapping_sub(2):\n{out}"
    );
}

#[test]
fn bd3_loop_local_vardecl_not_treated_as_loop_invariant() {
    let bound = bin(
        Op::Add,
        bin(Op::BitAnd, v("t", u32t()), lit(15, 32, false), u32t()),
        lit(3, 32, false),
        u32t(),
    );
    let body = vec![
        decl("t", u32t(), call_g("read_next", vec![], u32t())),
        decl(
            "nxt",
            u32t(),
            bin(Op::Add, v("i", u32t()), lit(1, 32, false), u32t()),
        ),
        asgn("i", u32t(), v("nxt", u32t())),
        ifs(
            cmp(Op::Eq, v("nxt", u32t()), bound),
            vec![st(SK::Break)],
            None,
        ),
    ];
    let f = mk_fn(
        "bd3",
        u32t(),
        vec![],
        vec![],
        vec![
            decl("i", u32t(), lit(0, 32, false)),
            st(SK::While {
                cond: AstExpr::new(EK::BoolLit(true), AstType::Bool, None),
                body,
            }),
            ret(v("i", u32t())),
        ],
    );
    let out = emit64(&f);
    assert!(
        out.contains("wrapping_add(1)"),
        "loop-local t treated invariant:\n{out}"
    );

    // Duplicate `let nxt` inside the loop must also reject `via_tmp`.
    let body2 = vec![
        decl(
            "nxt",
            u32t(),
            bin(Op::Add, v("i", u32t()), lit(1, 32, false), u32t()),
        ),
        asgn("i", u32t(), v("nxt", u32t())),
        decl("nxt", u32t(), call_g("read_next", vec![], u32t())),
        ifs(
            cmp(Op::Eq, v("nxt", u32t()), lit(5, 32, false)),
            vec![st(SK::Break)],
            None,
        ),
    ];
    let f2 = mk_fn(
        "bd3_dup",
        u32t(),
        vec![],
        vec![],
        vec![
            decl("i", u32t(), lit(0, 32, false)),
            st(SK::While {
                cond: AstExpr::new(EK::BoolLit(true), AstType::Bool, None),
                body: body2,
            }),
            ret(v("i", u32t())),
        ],
    );
    let o2 = emit64(&f2);
    assert!(
        o2.contains("wrapping_add(1)"),
        "duplicate nxt accepted:\n{o2}"
    );
}

#[test]
fn bd4_ptr_gt_and_sub_use_strict_peel() {
    let pu8 = AstType::ptr(u8t());
    let p_trunc = cast(u64t(), cast(u32t(), v("p", pu8.clone())));
    let q_u64 = cast(u64t(), v("q", pu8.clone()));
    let f1 = mk_fn(
        "bd4a",
        u64t(),
        vec![av("p", pu8.clone()), av("q", pu8.clone())],
        vec![],
        vec![
            ifs(
                cmp(Op::Gt, cast(u64t(), v("p", pu8.clone())), q_u64.clone()),
                vec![ret(bin(Op::Sub, p_trunc, q_u64, u64t()))],
                None,
            ),
            ret(lit(0, 64, false)),
        ],
    );
    let o1 = emit64(&f1);
    assert!(
        o1.contains("wrapping_sub"),
        "truncated ptr sub dropped wrapping:\n{o1}"
    );

    let at = arr_ty(u8t(), 16);
    let f2 = mk_fn(
        "bd4b",
        u64t(),
        vec![av("p", pu8.clone())],
        vec![av("arr", at.clone())],
        vec![
            ifs(
                cmp(
                    Op::Gt,
                    cast(u32t(), v("p", pu8.clone())),
                    cast(u32t(), v("arr", at.clone())),
                ),
                vec![ret(bin(
                    Op::Sub,
                    cast(u64t(), v("p", pu8)),
                    cast(u64t(), v("arr", at)),
                    u64t(),
                ))],
                None,
            ),
            ret(lit(0, 64, false)),
        ],
    );
    let o2 = emit64(&f2);
    assert!(
        o2.contains("wrapping_sub"),
        "u32-truncated ptr cmp refined ptr_gt:\n{o2}"
    );
}

#[test]
fn bd5_narrow_rs_cmp_rejects_mixed_zext_sext_and_intlit() {
    // `(a_i8 as u16) == (b_i8 as u32)` is `false` for `a = b = -1`.
    let f1 = mk_fn(
        "bd5a",
        AstType::Bool,
        vec![av("a", i8t()), av("b", i8t())],
        vec![],
        vec![ret(cmp(
            Op::Eq,
            cast(u16t(), v("a", i8t())),
            cast(u32t(), v("b", i8t())),
        ))],
    );
    let o1 = emit64(&f1);
    assert!(
        !o1.contains("return a == b;"),
        "unsoundly narrowed to a == b:\n{o1}"
    );

    // `Cast(u64, IntLit(0xffffffff, i32)) == Cast(u64, b_i32)` must not peel `IntLit`.
    let f2 = mk_fn(
        "bd5b",
        AstType::Bool,
        vec![av("b", i32t())],
        vec![],
        vec![ret(cmp(
            Op::Eq,
            cast(u64t(), lit(0xffff_ffff, 32, true)),
            cast(u64t(), v("b", i32t())),
        ))],
    );
    let o2 = emit64(&f2);
    assert!(
        !o2.contains("== b;") || o2.contains("as u64"),
        "peeled IntLit in cmp:\n{o2}"
    );
}

#[test]
fn bd6_signed_counter_checks_common_cmp_width() {
    let f = mk_fn(
        "bd6",
        u32t(),
        vec![],
        vec![],
        vec![
            decl("i", i32t(), lit(0, 32, true)),
            decl("j", u32t(), lit(0, 32, false)),
            st(SK::DoWhile {
                body: vec![
                    asgn(
                        "j",
                        u32t(),
                        bin(Op::Add, v("j", u32t()), lit(1, 32, false), u32t()),
                    ),
                    asgn(
                        "i",
                        i32t(),
                        bin(Op::Add, v("i", i32t()), lit(1, 32, true), i32t()),
                    ),
                ],
                cond: cmp(Op::Ne, v("i", i32t()), lit(0x1_0000_0001, 64, true)),
            }),
            ret(v("j", u32t())),
        ],
    );
    let out = emit64(&f);
    assert!(
        out.contains("j.wrapping_add(1)"),
        "masked 64-bit do_cond to i32:\n{out}"
    );
}

#[test]
fn bd7_match_sext_add_step_rejects_narrowing_outer_cast() {
    let inc = bin(Op::Add, v("s", u64t()), lit(1, 64, false), u64t());
    let shl = bin(Op::Shl, cast(i64t(), inc), lit(48, 64, false), i64t());
    let shr = bin(Op::Shr, shl, lit(48, 64, false), i64t());
    let narrowed = cast(u64t(), cast(i8t(), shr));
    let f = mk_fn(
        "bd7",
        u64t(),
        vec![],
        vec![],
        vec![
            decl("i", i32t(), lit(0, 32, true)),
            decl("s", u64t(), lit(120, 64, false)),
            st(SK::DoWhile {
                body: vec![
                    asgn("s", u64t(), narrowed),
                    asgn(
                        "i",
                        i32t(),
                        bin(Op::Add, v("i", i32t()), lit(1, 32, true), i32t()),
                    ),
                ],
                cond: cmp(Op::Ne, v("i", i32t()), lit(20, 32, true)),
            }),
            ret(bin(Op::Add, v("s", u64t()), lit(1, 64, false), u64t())),
        ],
    );
    let out = emit64(&f);
    assert!(
        out.contains("wrapping_add(1)"),
        "peeled narrowing i8 cast:\n{out}"
    );
}

#[test]
fn bd8_shadowed_vardecl_and_for_range_do_not_leak() {
    // Shadowed `let x = 5` inside `if` must not tighten outer `x`.
    let f1 = mk_fn(
        "bd8_if",
        u32t(),
        vec![av("x", u32t()), av("c", AstType::Bool)],
        vec![],
        vec![
            ifs(
                v("c", AstType::Bool),
                vec![
                    decl("x", u32t(), lit(5, 32, false)),
                    st(SK::Expr(call_g(
                        "use_u",
                        vec![v("x", u32t())],
                        AstType::Void,
                    ))),
                ],
                Some(vec![
                    decl("x", u32t(), lit(5, 32, false)),
                    st(SK::Expr(call_g(
                        "use_u",
                        vec![v("x", u32t())],
                        AstType::Void,
                    ))),
                ]),
            ),
            ret(bin(Op::Add, v("x", u32t()), lit(1, 32, false), u32t())),
        ],
    );
    let o1 = emit64(&f1);
    assert!(
        o1.contains("x.wrapping_add(1)"),
        "shadowed x leaked out of if:\n{o1}"
    );

    // Shadowed `let x = 5` in loop body after `x = 0` must not prove `x >= 1`.
    let f2 = mk_fn(
        "bd8_loop",
        u32t(),
        vec![av("c", AstType::Bool)],
        vec![],
        vec![
            decl("x", u32t(), lit(1, 32, false)),
            st(SK::While {
                cond: v("c", AstType::Bool),
                body: vec![
                    st(SK::Expr(call_g(
                        "use_u",
                        vec![bin(Op::Sub, v("x", u32t()), lit(1, 32, false), u32t())],
                        AstType::Void,
                    ))),
                    asgn("x", u32t(), lit(0, 32, false)),
                    decl("x", u32t(), lit(5, 32, false)),
                    st(SK::Expr(call_g(
                        "use_u",
                        vec![v("x", u32t())],
                        AstType::Void,
                    ))),
                ],
            }),
            ret(v("x", u32t())),
        ],
    );
    let o2 = emit64(&f2);
    assert!(
        o2.contains("x.wrapping_sub(1)"),
        "shadowed x leaked on back-edge:\n{o2}"
    );

    // `ForRange` IV shadowing outer `i` must kill outer `i` range on entry.
    let f3 = mk_fn(
        "bd8_for",
        u32t(),
        vec![av("n", u32t())],
        vec![],
        vec![
            decl("i", u32t(), lit(5, 32, false)),
            st(SK::For {
                init: Some(Box::new(decl("i", u32t(), lit(0, 32, false)))),
                cond: Some(cmp(Op::Lt, v("i", u32t()), v("n", u32t()))),
                step: Some(Box::new(asgn(
                    "i",
                    u32t(),
                    bin(Op::Add, v("i", u32t()), lit(1, 32, false), u32t()),
                ))),
                body: vec![st(SK::Expr(call_g(
                    "use_u",
                    vec![bin(Op::Sub, v("i", u32t()), lit(1, 32, false), u32t())],
                    AstType::Void,
                )))],
            }),
            ret(v("i", u32t())),
        ],
    );
    let o3 = emit64(&f3);
    assert!(
        o3.contains("i.wrapping_sub(1)"),
        "outer i=5 leaked into ForRange:\n{o3}"
    );

    // `ptr_bits == 0` treats `usize` width as unknown (keeps `wrapping_add` on `usize`).
    let f4 = mk_fn(
        "bd_ptr0",
        rs_usize_ty(),
        vec![av("u", rs_usize_ty())],
        vec![],
        vec![
            ifs(
                cmp(Op::Lt, v("u", rs_usize_ty()), lit(10, 64, false)),
                vec![ret(bin(
                    Op::Add,
                    v("u", rs_usize_ty()),
                    lit(1, 64, false),
                    rs_usize_ty(),
                ))],
                None,
            ),
            ret(v("u", rs_usize_ty())),
        ],
    );
    let o4 = emit_rs_func_with_opts(&f4, &opts(false, 0)).0;
    assert!(
        o4.contains("wrapping_add"),
        "ptr_bits=0 assumed usize width:\n{o4}"
    );
}

#[test]
fn cf1_long_else_if_and_many_forward_labels_preserved() {
    // 70-branch `if / else if` chain preserves branch 70 in both readable and exact modes.
    let mut chain = vec![ret(lit(999, 32, false))];
    for k in (0..70u128).rev() {
        chain = vec![ifs(
            cmp(Op::Eq, v("x", u32t()), lit(k, 32, false)),
            vec![ret(lit(1000 + k, 32, false))],
            Some(chain),
        )];
    }
    let f = mk_fn("cf1_elif", u32t(), vec![av("x", u32t())], vec![], chain);
    for exact in [false, true] {
        let out = emit_rs_func_with_opts(&f, &opts(exact, 64)).0;
        assert!(
            out.contains("1069"),
            "exact={exact} dropped branch 70:\n{out}"
        );
        assert!(
            out.contains("999"),
            "exact={exact} dropped final else:\n{out}"
        );
        assert!(
            !out.contains("nesting depth limit reached"),
            "exact={exact} hit depth limit on else-if chain"
        );
    }

    // 66 sequential forward labels must not drop `let x = 1` before `if x != 0 { goto ... }`.
    let mut body = Vec::new();
    for k in 0..66 {
        let lbl = format!("L_{k}");
        body.push(ifs(
            cmp(Op::Eq, v("a", u32t()), lit(k, 32, false)),
            vec![st(SK::Goto(lbl.clone()))],
            None,
        ));
        body.push(st(SK::Label(lbl)));
    }
    body.push(decl("x", u32t(), lit(1, 32, false)));
    body.push(ifs(
        cmp(Op::Ne, v("x", u32t()), lit(0, 32, false)),
        vec![st(SK::Goto("L_end".to_string()))],
        None,
    ));
    body.push(st(SK::Label("L_end".to_string())));
    body.push(ret(v("x", u32t())));
    let fg = mk_fn("cf1_lbl", u32t(), vec![av("a", u32t())], vec![], body);
    for exact in [false, true] {
        let out = emit_rs_func_with_opts(&fg, &opts(exact, 64)).0;
        assert!(
            !out.contains("nesting depth limit reached"),
            "exact={exact} dropped stmt after 66 labels"
        );
        assert!(out.contains("x = 1"), "exact={exact} lost x = 1");
    }
}

#[test]
fn cf2_cf3_cf4_for_range_guards() {
    // CF-2: `while i < n - i` must not fold to `for i in 0..n - i`.
    let f2 = mk_fn(
        "cf2",
        AstType::Void,
        vec![av("n", u32t())],
        vec![],
        vec![
            decl("i", u32t(), lit(0, 32, false)),
            st(SK::While {
                cond: cmp(
                    Op::Lt,
                    v("i", u32t()),
                    bin(Op::Sub, v("n", u32t()), v("i", u32t()), u32t()),
                ),
                body: vec![
                    st(SK::Expr(call_g(
                        "use_u",
                        vec![v("i", u32t())],
                        AstType::Void,
                    ))),
                    asgn(
                        "i",
                        u32t(),
                        bin(Op::Add, v("i", u32t()), lit(1, 32, false), u32t()),
                    ),
                ],
            }),
        ],
    );
    let o2 = emit64(&f2);
    assert!(
        !o2.contains("for i in "),
        "CF-2 folded self-ref bound:\n{o2}"
    );

    // CF-3: `let p = &n; while i < n { poke(p); i += 1; }` must not fold.
    let pu32 = AstType::ptr(u32t());
    let f3 = mk_fn(
        "cf3",
        AstType::Void,
        vec![],
        vec![],
        vec![
            decl("n", u32t(), lit(10, 32, false)),
            decl(
                "p",
                pu32.clone(),
                un(UOp::AddrOf, v("n", u32t()), pu32.clone()),
            ),
            decl("i", u32t(), lit(0, 32, false)),
            st(SK::While {
                cond: cmp(Op::Lt, v("i", u32t()), v("n", u32t())),
                body: vec![
                    st(SK::Expr(call_g("poke", vec![v("p", pu32)], AstType::Void))),
                    asgn(
                        "i",
                        u32t(),
                        bin(Op::Add, v("i", u32t()), lit(1, 32, false), u32t()),
                    ),
                ],
            }),
        ],
    );
    let o3 = emit64(&f3);
    assert!(
        !o3.contains("for i in "),
        "CF-3 folded addr-taken bound:\n{o3}"
    );

    // CF-4: `while i < 10 { let mut i = 5; use(i); i += 1; }` must not fold.
    let f4 = mk_fn(
        "cf4",
        AstType::Void,
        vec![],
        vec![],
        vec![
            decl("i", u32t(), lit(0, 32, false)),
            st(SK::While {
                cond: cmp(Op::Lt, v("i", u32t()), lit(10, 32, false)),
                body: vec![
                    decl("i", u32t(), lit(5, 32, false)),
                    st(SK::Expr(call_g(
                        "use_u",
                        vec![v("i", u32t())],
                        AstType::Void,
                    ))),
                    asgn(
                        "i",
                        u32t(),
                        bin(Op::Add, v("i", u32t()), lit(1, 32, false), u32t()),
                    ),
                ],
            }),
        ],
    );
    let o4 = emit64(&f4);
    assert!(!o4.contains("for i in "), "CF-4 folded shadowed IV:\n{o4}");
}

#[test]
fn cf5_dowhile_cond_scope_respected() {
    // Trailing block `let x = 0` inside `DoWhile.body` must not unwrap and shadow `cond`'s `x`.
    let f1 = mk_fn(
        "cf5_blk",
        AstType::Void,
        vec![av("x", u32t())],
        vec![],
        vec![st(SK::DoWhile {
            body: vec![st(SK::Block(vec![
                decl("x", u32t(), lit(0, 32, false)),
                st(SK::Expr(call_g(
                    "use_u",
                    vec![v("x", u32t())],
                    AstType::Void,
                ))),
            ]))],
            cond: cmp(Op::Ne, v("x", u32t()), lit(0, 32, false)),
        })],
    );
    let o1 = emit64(&f1);
    let x_pos = o1.find("let x").expect("let x emitted");
    let brk_pos = o1.find("break").expect("break emitted");
    assert!(
        o1[x_pos..brk_pos].contains('}'),
        "CF-5 leaked shadowed x into DoWhile cond:\n{o1}"
    );

    // `while i < n` inside `DoWhile` where `DoWhile.cond` reads `i` must not fold to `for i in`.
    let f2 = mk_fn(
        "cf5_for",
        AstType::Void,
        vec![av("n", u32t())],
        vec![],
        vec![st(SK::DoWhile {
            body: vec![
                decl("i", u32t(), lit(0, 32, false)),
                st(SK::While {
                    cond: cmp(Op::Lt, v("i", u32t()), v("n", u32t())),
                    body: vec![
                        st(SK::Expr(call_g(
                            "use_u",
                            vec![v("i", u32t())],
                            AstType::Void,
                        ))),
                        asgn(
                            "i",
                            u32t(),
                            bin(Op::Add, v("i", u32t()), lit(1, 32, false), u32t()),
                        ),
                    ],
                }),
            ],
            cond: cmp(Op::Lt, v("i", u32t()), lit(5, 32, false)),
        })],
    );
    let o2 = emit64(&f2);
    assert!(
        !o2.contains("for i in "),
        "CF-5 folded i read in DoWhile cond:\n{o2}"
    );
}

#[test]
fn cf6_hoisted_struct_with_field_addr_not_sunk() {
    let sty = AstType::Named {
        kind: "struct".to_string(),
        name: "Pair".to_string(),
        type_id: None,
    };
    let pu32 = AstType::ptr(u32t());
    let field_a = AstExpr::new(
        EK::Member {
            base: Box::new(v("s", sty.clone())),
            field: "a".to_string(),
            is_arrow: false,
        },
        u32t(),
        None,
    );
    let f = mk_fn(
        "cf6",
        u32t(),
        vec![av("c", AstType::Bool)],
        vec![av("s", sty)],
        vec![
            decl("p", pu32.clone(), cast(pu32.clone(), lit(0, 64, false))),
            ifs(
                v("c", AstType::Bool),
                vec![asgn(
                    "p",
                    pu32.clone(),
                    un(UOp::AddrOf, field_a, pu32.clone()),
                )],
                None,
            ),
            ret(un(UOp::Deref, v("p", pu32), u32t())),
        ],
    );
    let out = emit64(&f);
    let s_pos = out
        .find("let mut s")
        .or_else(|| out.find("let s"))
        .expect("s declared");
    let if_pos = out.find("if c").expect("if c emitted");
    assert!(s_pos < if_pos, "CF-6 sunk struct s inside if:\n{out}");
}

#[test]
fn cf7_float_while_and_dowhile_nan_safe_and_sm_utils() {
    let cond = cmp(Op::Lt, v("x", f64t()), v("y", f64t()));
    let wrapped = wrap_labeled_while("w0".to_string(), &cond, vec![]);
    let RsStmt::LabeledLoop { body, .. } = &wrapped[0] else {
        panic!("expected LabeledLoop");
    };
    let RsStmt::If { cond: neg, .. } = &body[0] else {
        panic!("expected guard If");
    };
    assert!(
        matches!(
            neg.kind,
            EK::Unary {
                op: UOp::LogNot,
                ..
            }
        ),
        "CF-7 flipped float `<` to `>=`: {neg:?}"
    );

    // Part 2 #5: `DoWhile` readable arm must keep NaN-safe `!(x < y)`.
    let f = mk_fn(
        "cf7_dw",
        AstType::Void,
        vec![av("x", f64t()), av("y", f64t())],
        vec![],
        vec![st(SK::DoWhile {
            body: vec![st(SK::Expr(call_g("tick", vec![], AstType::Void)))],
            cond,
        })],
    );
    let out = emit64(&f);
    assert!(
        !out.contains("x >= y"),
        "DoWhile negated float `<` to `>=`:\n{out}"
    );
    assert!(out.contains("!(x < y)"), "expected !(x < y):\n{out}");

    // Part 2 #3: `rs_stmt_count` recurses into `StateMachine`; `has_unlabeled_bc_under_lblock`
    // fails closed past depth 128.
    let sm = vec![RsStmt::StateMachine {
        arms: vec![(
            0,
            vec![RsStmt::Comment("a".into()), RsStmt::BreakStateMachine],
        )],
    }];
    assert!(rs_stmt_count(&sm, 100) >= 3);
    assert!(has_unlabeled_bc_under_lblock(&[], false, 129));
}

#[test]
fn bd4b_ptr_gt_rejects_u128_comparison() {
    let pu8 = AstType::ptr(u8t());
    let u128t = AstType::uint(128);
    let lhs = cast(u128t.clone(), cast(i64t(), v("p", pu8.clone())));
    let rhs = cast(u128t, cast(u64t(), v("q", pu8.clone())));
    let f = mk_fn(
        "bd4_u128",
        u64t(),
        vec![av("p", pu8.clone()), av("q", pu8.clone())],
        vec![],
        vec![
            ifs(
                cmp(Op::Gt, lhs, rhs),
                vec![ret(bin(
                    Op::Sub,
                    cast(u64t(), v("p", pu8.clone())),
                    cast(u64t(), v("q", pu8)),
                    u64t(),
                ))],
                None,
            ),
            ret(lit(0, 64, false)),
        ],
    );
    let out = emit64(&f);
    assert!(
        out.contains("wrapping_sub"),
        "u128 ptr cmp refined ptr_gt:\n{out}"
    );
}

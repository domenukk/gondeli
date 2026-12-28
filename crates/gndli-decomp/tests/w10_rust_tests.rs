// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-10 Rust decompiler backend soundness, idiom, and `rustc --edition 2024` regression tests.

use gndli_core::{Address, AddressSpaceId};
use gndli_decomp::{
    AstBinaryOp as Op, AstExpr, AstExprKind as EK, AstFunc, AstStmt, AstStmtKind as SK, AstType,
    AstUnaryOp as UOp, AstVar, PrintRsOptions, emit_rs_func, emit_rs_func_with_opts,
};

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
fn f64t() -> AstType {
    AstType::Float { bits: 64 }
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
fn cmp(op: Op, l: AstExpr, r: AstExpr) -> AstExpr {
    bin(op, l, r, AstType::Bool)
}
fn deref(a: AstExpr, ty: AstType) -> AstExpr {
    AstExpr::new(
        EK::Unary {
            op: UOp::Deref,
            arg: Box::new(a),
        },
        ty,
        None,
    )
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
fn xor_all(items: Vec<AstExpr>, ty: AstType) -> AstExpr {
    let mut it = items.into_iter();
    let first = it.next().expect("non-empty");
    it.fold(first, |acc, x| bin(Op::BitXor, acc, x, ty.clone()))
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
fn exact_opts() -> PrintRsOptions {
    PrintRsOptions {
        exact_wrapping: true,
        wrap_unsafe: true,
        ..PrintRsOptions::default()
    }
}

#[test]
fn trailing_zero_shl_and_mul_overflow_boundaries() {
    let shl2 = bin(Op::Shl, v("x", u64t()), lit(2, 32, false), u64t());
    let mul16 = bin(Op::Mul, v("x", u64t()), lit(16, 64, false), u64t());
    let body = vec![
        decl(
            "a",
            u64t(),
            bin(Op::Add, shl2.clone(), lit(3, 64, false), u64t()),
        ),
        decl("b", u64t(), bin(Op::Add, shl2, lit(4, 64, false), u64t())),
        decl(
            "c",
            u64t(),
            bin(Op::Add, mul16.clone(), lit(15, 64, false), u64t()),
        ),
        decl("d", u64t(), bin(Op::Add, mul16, lit(16, 64, false), u64t())),
        ret(xor_all(
            vec![
                v("a", u64t()),
                v("b", u64t()),
                v("c", u64t()),
                v("d", u64t()),
            ],
            u64t(),
        )),
    ];
    let f = mk_fn("tz_bounds", u64t(), vec![av("x", u64t())], vec![], body);
    let (rs, _) = emit_rs_func(&f);
    assert!(rs.contains("(x << 2) + 3"), "shl2 + 3 safe:\n{rs}");
    assert!(rs.contains(".wrapping_add(4)"), "shl2 + 4 wraps:\n{rs}");
    assert!(
        rs.contains("x.wrapping_mul(16) + 15"),
        "mul16 + 15 safe:\n{rs}"
    );
    assert!(rs.contains(".wrapping_add(16)"), "mul16 + 16 wraps:\n{rs}");

    let (ex, _) = emit_rs_func_with_opts(&f, &exact_opts());
    assert!(
        ex.contains(".wrapping_add(3u64)") && ex.contains(".wrapping_add(15u64)"),
        "{ex}"
    );
}

#[test]
fn for_range_secondary_iv_sentinel_and_clamp_bounds() {
    let max32 = u128::from(u32::MAX);
    let lp = st(SK::For {
        init: Some(Box::new(decl("i", u32t(), lit(0, 32, false)))),
        cond: Some(cmp(Op::Le, v("i", u32t()), lit(31, 32, false))),
        step: Some(Box::new(asgn(
            "i",
            u32t(),
            bin(Op::Add, v("i", u32t()), lit(1, 32, false), u32t()),
        ))),
        body: vec![
            asgn(
                "acc",
                u32t(),
                bin(Op::Add, v("acc", u32t()), lit(197, 32, false), u32t()),
            ),
            asgn(
                "big",
                u32t(),
                bin(Op::Add, v("big", u32t()), lit(100, 32, false), u32t()),
            ),
            ifs(
                v("flag", AstType::Bool),
                vec![asgn("best", u32t(), v("i", u32t()))],
                None,
            ),
        ],
    });
    let body = vec![
        decl("acc", u32t(), lit(11, 32, false)),
        decl("big", u32t(), lit(max32 - 50, 32, false)),
        decl("best", u32t(), lit(max32, 32, false)),
        lp,
        ifs(
            cmp(Op::Eq, v("best", u32t()), lit(max32, 32, false)),
            vec![ret(lit(0, 32, false))],
            None,
        ),
        decl("cl", u32t(), v("n", u32t())),
        ifs(
            cmp(Op::Ge, v("cl", u32t()), lit(18, 32, false)),
            vec![asgn("cl", u32t(), lit(18, 32, false))],
            None,
        ),
        ret(xor_all(
            vec![
                bin(Op::Mul, v("best", u32t()), lit(40, 32, false), u32t()),
                bin(Op::Add, v("cl", u32t()), lit(1, 32, false), u32t()),
                v("acc", u32t()),
                v("big", u32t()),
            ],
            u32t(),
        )),
    ];
    let f = mk_fn(
        "bounds_ext",
        u32t(),
        vec![av("flag", AstType::Bool), av("n", u32t())],
        vec![],
        body,
    );
    let (rs, _) = emit_rs_func(&f);
    assert!(
        rs.contains("acc += 197;"),
        "secondary IV step > 64 safe:\n{rs}"
    );
    assert!(
        rs.contains("big.wrapping_add(100)"),
        "overflowing IV wraps:\n{rs}"
    );
    assert!(rs.contains("best * 40"), "sentinel-eliminated best:\n{rs}");
    assert!(
        rs.contains("cl = cl.min(18);"),
        "clamp folds to .min(18):\n{rs}"
    );
    assert!(rs.contains("cl + 1"), "clamped cl + 1 safe:\n{rs}");
}

#[test]
fn ptr_gt_sub_and_ptr_min_off_and_signed_cond_bounds() {
    let p32 = AstType::ptr(u32t());
    let arr_t = AstType::Array {
        elem: Box::new(u32t()),
        len: 4,
    };
    let pq = bin(
        Op::Sub,
        cast(u64t(), v("p", p32.clone())),
        cast(u64t(), v("q", p32.clone())),
        u64t(),
    );
    let diff = bin(Op::Sub, pq, lit(1, 64, false), u64t());
    let addr1 = AstExpr::new(
        EK::Unary {
            op: UOp::AddrOf,
            arg: Box::new(idx(v("arr", arr_t.clone()), lit(1, 64, false), u32t())),
        },
        p32.clone(),
        None,
    );
    let u_xor = bin(
        Op::BitXor,
        bin(Op::Sub, v("u", u32t()), lit(1, 32, false), u32t()),
        bin(Op::Add, v("u", u32t()), lit(1, 32, false), u32t()),
        u32t(),
    );
    let body = vec![
        decl("cur", p32.clone(), addr1),
        decl(
            "ok_p",
            u32t(),
            idx(v("cur", p32.clone()), lit(u128::MAX, 64, true), u32t()),
        ),
        decl(
            "oob_p",
            u32t(),
            idx(v("cur", p32.clone()), lit(u128::MAX - 1, 64, true), u32t()),
        ),
        ifs(
            cmp(Op::Gt, v("p", p32.clone()), v("q", p32.clone())),
            vec![ret(diff.clone())],
            None,
        ),
        ifs(
            cmp(Op::Gt, cast(i32t(), v("u", u32t())), lit(0, 32, true)),
            vec![ret(cast(u64t(), u_xor))],
            None,
        ),
        ret(xor_all(
            vec![
                diff,
                cast(u64t(), v("ok_p", u32t())),
                cast(u64t(), v("oob_p", u32t())),
            ],
            u64t(),
        )),
    ];
    let f = mk_fn(
        "ptr_bounds",
        u64t(),
        vec![av("p", p32.clone()), av("q", p32), av("u", u32t())],
        vec![av("arr", arr_t)],
        body,
    );
    let (rs, _) = emit_rs_func(&f);
    assert!(rs.contains("*cur.sub(1)"), "cur[-1] in bounds:\n{rs}");
    assert!(
        rs.contains("*cur.wrapping_sub(2)"),
        "cur[-2] OOB wraps:\n{rs}"
    );
    assert!(
        rs.contains("return p as u64 - q as u64 - 1;"),
        "p > q safe:\n{rs}"
    );
    assert!(
        rs.contains("wrapping_sub(q as u64)"),
        "unguarded p - q wraps:\n{rs}"
    );
    assert!(
        rs.contains("u - 1") && rs.contains("u + 1"),
        "(u as i32) > 0 safe:\n{rs}"
    );
}

#[test]
fn inductive_ge_survives_loop_exit() {
    let body = vec![
        ifs(
            cmp(Op::Lt, v("len", u64t()), lit(3, 64, false)),
            vec![ret(lit(0, 64, false))],
            None,
        ),
        decl("k", u64t(), lit(3, 64, false)),
        st(SK::While {
            cond: AstExpr::bool_lit(true, None),
            body: vec![
                decl(
                    "nxt",
                    u64t(),
                    bin(Op::Add, v("k", u64t()), lit(3, 64, false), u64t()),
                ),
                ifs(
                    cmp(Op::Lt, v("len", u64t()), v("nxt", u64t())),
                    vec![st(SK::Break)],
                    None,
                ),
                asgn("k", u64t(), v("nxt", u64t())),
            ],
        }),
        ret(bin(Op::Sub, v("len", u64t()), v("k", u64t()), u64t())),
    ];
    let (rs, _) = emit_rs_func(&mk_fn(
        "ind_ge",
        u64t(),
        vec![av("len", u64t())],
        vec![],
        body,
    ));
    assert!(
        rs.contains("return len - k;"),
        "expected inductive len >= k:\n{rs}"
    );
}

#[test]
fn nan_safe_float_negation_and_no_float_min() {
    let lt_ab = cmp(Op::Lt, v("a", f64t()), v("b", f64t()));
    let gt_cd = cmp(Op::Gt, v("c", f64t()), v("d", f64t()));
    let tern = AstExpr::new(
        EK::Ternary {
            cond: Box::new(lt_ab.clone()),
            then_expr: Box::new(v("a", f64t())),
            else_expr: Box::new(v("b", f64t())),
        },
        f64t(),
        None,
    );
    let body = vec![
        ifs(
            cmp(Op::LogAnd, lt_ab.clone(), gt_cd),
            vec![],
            Some(vec![ret(v("a", f64t()))]),
        ),
        st(SK::While {
            cond: AstExpr::bool_lit(true, None),
            body: vec![ifs(lt_ab, vec![st(SK::Break)], None), ret(v("b", f64t()))],
        }),
        ret(tern),
    ];
    let params = vec![
        av("a", f64t()),
        av("b", f64t()),
        av("c", f64t()),
        av("d", f64t()),
    ];
    let (rs, _) = emit_rs_func(&mk_fn("nan_guard", f64t(), params, vec![], body));
    assert!(
        !rs.contains("a >= b") && !rs.contains("c <= d"),
        "NaN cmp flipped:\n{rs}"
    );
    assert!(
        !rs.contains(".min("),
        "float ternary must not fold to .min():\n{rs}"
    );
}

#[test]
fn usize_promotion_respects_ptr_bits_and_wrap() {
    let pu8 = AstType::ptr(u8t());
    let k_plus = bin(Op::Add, v("k", u64t()), lit(1, 64, false), u64t());
    let f64_idx = mk_fn(
        "idx64",
        u8t(),
        vec![av("p", pu8.clone()), av("off", u64t())],
        vec![],
        vec![
            decl("k", u64t(), v("off", u64t())),
            ret(bin(
                Op::BitXor,
                idx(v("p", pu8.clone()), v("k", u64t()), u8t()),
                idx(v("p", pu8.clone()), k_plus, u8t()),
                u8t(),
            )),
        ],
    );
    let opts_pb = |ptr_bits: u16| PrintRsOptions {
        wrap_unsafe: true,
        ptr_bits,
        ..PrintRsOptions::default()
    };
    let (rs64, _) = emit_rs_func_with_opts(&f64_idx, &opts_pb(64));
    assert!(
        rs64.contains("let k = off as usize;") && rs64.contains("*p.add(k)"),
        "{rs64}"
    );
    for pb in [0u16, 32u16] {
        let (rs32, _) = emit_rs_func_with_opts(&f64_idx, &opts_pb(pb));
        assert!(
            !rs32.contains("off as usize"),
            "ptr_bits={pb} truncated u64:\n{rs32}"
        );
    }
    let f32_inc = mk_fn(
        "idx32_inc",
        u8t(),
        vec![av("p", pu8.clone())],
        vec![],
        vec![
            decl("k", u32t(), lit(0, 32, false)),
            asgn(
                "k",
                u32t(),
                bin(Op::Add, v("k", u32t()), lit(1, 32, false), u32t()),
            ),
            ret(bin(
                Op::BitXor,
                idx(v("p", pu8.clone()), v("k", u32t()), u8t()),
                idx(v("p", pu8), v("k", u32t()), u8t()),
                u8t(),
            )),
        ],
    );
    let (rs32i, _) = emit_rs_func_with_opts(&f32_inc, &opts_pb(32));
    assert!(
        rs32i.contains("k: u32"),
        "u32 arith stays u32 on ptr_bits=32:\n{rs32i}"
    );
}

#[test]
fn retype_soundness_unmasked_widen_and_zext_guard() {
    let b_u32 = || cast(u32t(), v("b", u8t()));
    let m_u32 = || cast(u32t(), v("m", u8t()));
    let r_expr = bin(
        Op::BitOr,
        bin(
            Op::BitOr,
            b_u32(),
            bin(Op::Shl, b_u32(), lit(8, 32, false), u32t()),
            u32t(),
        ),
        bin(
            Op::BitOr,
            m_u32(),
            bin(Op::Shl, m_u32(), lit(10, 32, false), u32t()),
            u32t(),
        ),
        u32t(),
    );
    let s_plus = cast(
        u64t(),
        bin(Op::Add, v("s", u32t()), lit(1, 32, false), u32t()),
    );
    let body = vec![
        decl("b", u8t(), cast(u8t(), v("x", u32t()))),
        decl(
            "m",
            u8t(),
            cast(
                u8t(),
                bin(Op::BitAnd, v("x", u32t()), lit(7, 32, false), u32t()),
            ),
        ),
        decl("s", u32t(), cast(u32t(), v("y", i32t()))),
        decl("r", u32t(), r_expr),
        ret(bin(
            Op::BitXor,
            cast(u64t(), v("r", u32t())),
            s_plus,
            u64t(),
        )),
    ];
    let (rs, _) = emit_rs_func(&mk_fn(
        "rg",
        u64t(),
        vec![av("x", u32t()), av("y", i32t())],
        vec![],
        body,
    ));
    assert!(
        rs.contains("x & 0xff") || rs.contains("x as u8"),
        "unmasked u8 leaked:\n{rs}"
    );
    assert!(
        rs.contains("let m = x & 7;") && !rs.contains("m as u32"),
        "masked u8:\n{rs}"
    );
    assert!(
        rs.contains("let s = y as u32;"),
        "s must stay u32 for zext:\n{rs}"
    );
}

#[test]
fn idioms_from_bytes_rotate_masked_peel_scaled_ptr_and_sext_cmp() {
    let pu8 = AstType::ptr(u8t());
    let pi8 = AstType::ptr(i8t());
    let b32 = |k: u128| cast(u32t(), idx(v("buf", pu8.clone()), lit(k, 64, false), u8t()));
    let b16 = |k: u128| cast(u16t(), idx(v("buf", pu8.clone()), lit(k, 64, false), u8t()));
    let s16 = |k: u128| {
        cast(
            u16t(),
            idx(v("sbuf", pi8.clone()), lit(k, 64, false), i8t()),
        )
    };
    let shl = |e: AstExpr, k: u128, t: AstType| bin(Op::Shl, e, lit(k, 32, false), t);
    let be32 = bin(
        Op::BitOr,
        shl(b32(0), 24, u32t()),
        bin(
            Op::BitOr,
            shl(b32(1), 16, u32t()),
            bin(Op::BitOr, shl(b32(2), 8, u32t()), b32(3), u32t()),
            u32t(),
        ),
        u32t(),
    );
    let le16 = bin(Op::BitOr, shl(b16(5), 8, u16t()), b16(4), u16t());
    let bad_s = bin(Op::BitOr, shl(s16(1), 8, u16t()), s16(0), u16t());
    let rot = bin(
        Op::BitOr,
        bin(Op::Shr, v("x", u32t()), lit(30, 32, false), u32t()),
        shl(v("x", u32t()), 2, u32t()),
        u32t(),
    );
    let mk_scaled = |off: AstExpr| {
        let addr = bin(
            Op::Add,
            cast(u64t(), v("buf", pu8.clone())),
            cast(u64t(), off),
            u64t(),
        );
        deref(cast(AstType::ptr(u32t()), addr), u32t())
    };
    let sc_ok = mk_scaled(shl(
        bin(Op::BitAnd, v("x", u32t()), lit(7, 32, false), u32t()),
        2,
        u32t(),
    ));
    let sc_bad = mk_scaled(shl(v("x", u32t()), 2, u32t()));
    let ws = || cast(u64t(), cast(i32t(), v("w", u64t())));
    let sx = || cast(u64t(), cast(i32t(), v("x", u32t())));
    let sy = || cast(u64t(), cast(i32t(), v("y", u32t())));
    let body = vec![
        ifs(
            cast(u8t(), v("cond", AstType::Bool)),
            vec![ret(lit(1, 64, false))],
            None,
        ),
        ifs(
            cmp(Op::LogAnd, cmp(Op::Eq, sx(), sy()), cmp(Op::Lt, sx(), sy())),
            vec![ret(lit(2, 64, false))],
            None,
        ),
        decl("a", u32t(), be32),
        decl("c", u16t(), le16),
        decl("d", u16t(), bad_s),
        decl("r", u32t(), rot),
        decl("s1", u32t(), sc_ok),
        decl("s2", u32t(), sc_bad),
        decl(
            "m1",
            u64t(),
            bin(Op::BitAnd, ws(), lit(0xff, 64, false), u64t()),
        ),
        decl(
            "m2",
            u64t(),
            bin(Op::BitAnd, ws(), lit(0x1_ffff_ffff, 64, false), u64t()),
        ),
        ret(xor_all(
            vec![
                v("m1", u64t()),
                v("m2", u64t()),
                cast(u64t(), v("a", u32t())),
                cast(u64t(), v("r", u32t())),
                cast(u64t(), v("s1", u32t())),
                cast(u64t(), v("s2", u32t())),
                cast(u64t(), v("c", u16t())),
                cast(u64t(), v("d", u16t())),
            ],
            u64t(),
        )),
    ];
    let params = vec![
        av("buf", pu8),
        av("sbuf", pi8),
        av("x", u32t()),
        av("y", u32t()),
        av("w", u64t()),
        av("cond", AstType::Bool),
    ];
    let f = mk_fn("idioms", u64t(), params, vec![], body);
    let (rs, _) = emit_rs_func(&f);
    assert!(rs.contains("if cond {"), "bool cast peeled:\n{rs}");
    assert!(
        rs.contains("x == y") && rs.contains("x as i32 as u64) <"),
        "sext cmp:\n{rs}"
    );
    assert!(rs.contains("u32::from_be_bytes(["), "from_be_bytes:\n{rs}");
    assert_eq!(
        rs.matches("from_le_bytes").count(),
        1,
        "le16 ok, i8 rejected:\n{rs}"
    );
    assert!(rs.contains("x.rotate_left(2)"), "rotate_left:\n{rs}");
    assert!(
        rs.contains("*buf.cast::<u32>().add((x & 7) as usize)"),
        "scaled ok:\n{rs}"
    );
    assert!(
        rs.contains("buf.add((x << 2) as usize)"),
        "unbounded << 2 kept:\n{rs}"
    );
    assert!(rs.contains("let m1 = w & 0xff;"), "dead sext peeled:\n{rs}");
    assert!(
        rs.contains("w as i32 as u64 & 0x1ffffffff"),
        "wide mask kept:\n{rs}"
    );

    let (ex, _) = emit_rs_func_with_opts(&f, &exact_opts());
    assert!(
        !ex.contains("from_be_bytes") && !ex.contains("rotate_left"),
        "exact:\n{ex}"
    );
}

#[test]
fn while_to_for_range_accepts_clean_and_rejects_hazards() {
    let mk_loop = |mut body: Vec<AstStmt>, post: Vec<AstStmt>| {
        body.push(asgn(
            "i",
            i32t(),
            bin(Op::Add, v("i", i32t()), lit(1, 32, true), i32t()),
        ));
        let mut top = vec![
            decl("sum", i32t(), lit(0, 32, true)),
            decl("i", i32t(), lit(0, 32, true)),
            st(SK::While {
                cond: cmp(Op::Lt, v("i", i32t()), v("n", i32t())),
                body,
            }),
        ];
        top.extend(post);
        mk_fn(
            "wl",
            i32t(),
            vec![av("n", i32t()), av("c", AstType::Bool)],
            vec![],
            top,
        )
    };
    let add_s = asgn(
        "sum",
        i32t(),
        bin(Op::Add, v("sum", i32t()), v("i", i32t()), i32t()),
    );
    let ret_s = vec![ret(v("sum", i32t()))];
    assert!(
        emit_rs_func(&mk_loop(vec![add_s.clone()], ret_s.clone()))
            .0
            .contains("for i in 0..n")
    );
    let cont = ifs(v("c", AstType::Bool), vec![st(SK::Continue)], None);
    assert!(
        !emit_rs_func(&mk_loop(vec![cont, add_s.clone()], ret_s.clone()))
            .0
            .contains("for i in")
    );
    let mut_i = asgn(
        "i",
        i32t(),
        bin(Op::Add, v("i", i32t()), lit(2, 32, true), i32t()),
    );
    assert!(
        !emit_rs_func(&mk_loop(vec![mut_i], ret_s.clone()))
            .0
            .contains("for i in")
    );
    let mut_n = asgn("n", i32t(), lit(3, 32, true));
    assert!(
        !emit_rs_func(&mk_loop(vec![mut_n], ret_s))
            .0
            .contains("for i in")
    );
    assert!(
        !emit_rs_func(&mk_loop(vec![add_s], vec![ret(v("i", i32t()))]))
            .0
            .contains("for i in")
    );
}

#[test]
fn if_tree_match_ptr_cmp_prec_call_coercion_and_rustc_2024() {
    let set_r = |k: u128| vec![asgn("r", i32t(), lit(k, 32, true))];
    let eq = |k: u128| cmp(Op::Eq, v("op", u32t()), lit(k, 32, false));
    let oob = cmp(
        Op::LogOr,
        cmp(Op::Lt, v("op", u32t()), lit(2, 32, false)),
        cmp(Op::Gt, v("op", u32t()), lit(4, 32, false)),
    );
    let lo = ifs(
        eq(5),
        set_r(50),
        Some(vec![ifs(oob, set_r(99), Some(set_r(24)))]),
    );
    let hi = ifs(eq(9), set_r(90), Some(set_r(99)));
    let mid = ifs(
        cmp(Op::Le, cast(i32t(), v("op", u32t())), lit(5, 32, true)),
        vec![lo],
        Some(vec![hi]),
    );
    let tree = ifs(eq(1), set_r(10), Some(vec![mid]));
    let pm_t = AstType::ptr(u8t());
    let pc_t = AstType::const_ptr(u32t());
    let qm_t = AstType::ptr(i32t());
    let mut opts = PrintRsOptions {
        wrap_unsafe: true,
        ptr_bits: 64,
        ..PrintRsOptions::default()
    };
    opts.fn_sigs.insert(
        "take_c".to_string(),
        (
            i32t(),
            vec![AstType::const_ptr(u8t()), AstType::const_ptr(AstType::Void)],
            false,
        ),
    );
    let body = vec![
        decl("r", i32t(), lit(0, 32, true)),
        tree,
        ifs(
            cmp(
                Op::Lt,
                cast(u64t(), v("pm", pm_t.clone())),
                cast(u64t(), v("pc", pc_t.clone())),
            ),
            vec![asgn(
                "r",
                i32t(),
                call_g(
                    "take_c",
                    vec![v("pm", pm_t.clone()), v("qm", qm_t.clone())],
                    i32t(),
                ),
            )],
            None,
        ),
        ifs(
            cmp(
                Op::Eq,
                cast(u64t(), v("pm", pm_t.clone())),
                cast(u64t(), v("qm", qm_t.clone())),
            ),
            vec![ret(lit(0, 32, true))],
            None,
        ),
        ret(v("r", i32t())),
    ];
    let f = mk_fn(
        "dispatch",
        i32t(),
        vec![
            av("op", u32t()),
            av("pm", pm_t),
            av("pc", pc_t),
            av("qm", qm_t),
        ],
        vec![],
        body,
    );
    let (rs, _) = emit_rs_func_with_opts(&f, &opts);
    assert!(
        rs.contains("match op {") && rs.contains("2..=4 => r = 24,"),
        "{rs}"
    );
    assert!(rs.contains("_ => r = 99,"), "{rs}");
    assert!(
        rs.contains("(pm as usize) < pc as usize"),
        "parens before <:\n{rs}"
    );
    assert!(rs.contains("take_c(pm, qm.cast())"), "call coercion:\n{rs}");
    assert!(rs.contains("pm == qm.cast()"), "same-mut ptr cmp:\n{rs}");

    let src =
        format!("unsafe extern \"C\" {{ fn take_c(a: *const u8, b: *const ()) -> i32; }}\n{rs}\n");
    let tmp_dir = std::env::temp_dir().join(format!("gndli_w10_rs_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("mkdir");
    let rs_path = tmp_dir.join("snippet.rs");
    let out_path = tmp_dir.join("libsnippet.rlib");
    std::fs::write(&rs_path, src).expect("write");
    let res = std::process::Command::new("rustc")
        .args([
            "--edition",
            "2024",
            "--crate-type",
            "lib",
            "-A",
            "unused_assignments",
            "-D",
            "warnings",
        ])
        .arg(&rs_path)
        .arg("-o")
        .arg(&out_path)
        .output();
    let _cleanup = std::fs::remove_dir_all(&tmp_dir);
    if let Ok(out) = res {
        assert!(
            out.status.success(),
            "rustc failed:\n{}\n{rs}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn deep_nesting_and_if_dowhile_and_trailing_void_return() {
    let mut deep = vec![st(SK::Return(None))];
    for _ in 0..160 {
        deep = vec![st(SK::Block(deep))];
    }
    let (rs_deep, _) = emit_rs_func(&mk_fn("deep_void", AstType::Void, vec![], vec![], deep));
    assert!(rs_deep.contains("pub fn deep_void()"));

    let cond = cmp(Op::Ne, v("n", u32t()), lit(0, 32, false));
    let dw = st(SK::DoWhile {
        body: vec![asgn(
            "n",
            u32t(),
            bin(Op::Sub, v("n", u32t()), lit(1, 32, false), u32t()),
        )],
        cond: cond.clone(),
    });
    let f_dw = mk_fn(
        "dw",
        AstType::Void,
        vec![av("n", u32t())],
        vec![],
        vec![ifs(cond, vec![dw], None), st(SK::Return(None))],
    );
    let (rs_dw, _) = emit_rs_func(&f_dw);
    assert!(
        rs_dw.contains("while n != 0 {") && rs_dw.contains("n -= 1;"),
        "{rs_dw}"
    );
    assert!(
        !rs_dw.contains("return;"),
        "trailing void return dropped:\n{rs_dw}"
    );
}

#[test]
fn two_forward_labels_peel_outermost_first_without_dangling_state() {
    // Peeling `L1` before `L2` previously stranded `goto L2` as an empty Tier-C state.
    let body = vec![
        ifs(
            cmp(Op::Eq, v("n", u32t()), lit(1, 32, false)),
            vec![st(SK::Goto("L1".into()))],
            None,
        ),
        ifs(
            cmp(Op::Eq, v("n", u32t()), lit(2, 32, false)),
            vec![st(SK::Goto("L2".into()))],
            None,
        ),
        ret(lit(0, 32, false)),
        st(SK::Label("L1".into())),
        ret(lit(10, 32, false)),
        st(SK::Label("L2".into())),
        ret(lit(20, 32, false)),
    ];
    let f = mk_fn("two_fwd", u32t(), vec![av("n", u32t())], vec![], body);
    for (label, opts) in [
        ("readable", PrintRsOptions::default()),
        ("exact", exact_opts()),
    ] {
        let (rs, _) = emit_rs_func_with_opts(&f, &opts);
        assert!(!rs.contains("__cfg_state"), "{label}: unexpected SM:\n{rs}");
        assert!(
            rs.contains("break 'b_L1;") && rs.contains("break 'b_L2;"),
            "{label}: both forward labels must resolve:\n{rs}"
        );
    }
}

#[test]
fn shadowed_and_addr_taken_locals_are_not_retyped() {
    let pu8 = AstType::ptr(u8t());
    let f = mk_fn(
        "no_retype",
        u8t(),
        vec![av("p", pu8.clone()), av("off", u64t())],
        vec![],
        vec![
            decl("k", u64t(), v("off", u64t())),
            st(SK::Block(vec![decl("k", u64t(), lit(1, 64, false))])),
            decl("a", u64t(), v("off", u64t())),
            st(SK::Expr(AstExpr::new(
                EK::Unary {
                    op: UOp::AddrOf,
                    arg: Box::new(v("a", u64t())),
                },
                AstType::ptr(u64t()),
                None,
            ))),
            ret(xor_all(
                vec![
                    idx(v("p", pu8.clone()), v("k", u64t()), u8t()),
                    idx(v("p", pu8.clone()), v("k", u64t()), u8t()),
                    idx(v("p", pu8.clone()), v("a", u64t()), u8t()),
                    idx(v("p", pu8), v("a", u64t()), u8t()),
                ],
                u8t(),
            )),
        ],
    );
    let (rs, _) = emit_rs_func_with_opts(
        &f,
        &PrintRsOptions {
            wrap_unsafe: true,
            ptr_bits: 64,
            ..PrintRsOptions::default()
        },
    );
    assert!(
        rs.contains("k as usize") && rs.contains("a as usize"),
        "shadowed/addr-taken locals must not be retyped to usize:\n{rs}"
    );
}

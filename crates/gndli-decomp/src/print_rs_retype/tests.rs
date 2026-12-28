// SPDX-License-Identifier: MIT OR Apache-2.0
//! Regression tests for Wave-10 adversarial audit findings `PR-1..PR-6`, `RT-1..RT-3`,
//! `ID-1..ID-2`, and related `print_rs*` / `print_rs_retype` minors.

use gndli_core::{Address, AddressSpaceId};

use crate::ast::{
    AstBinaryOp as Op, AstExpr, AstExprKind as EK, AstFunc, AstStmt, AstStmtKind as SK, AstType,
    AstUnaryOp as UOp, AstVar,
};
use crate::print_rs::{PrintRsOptions, emit_rs_func_with_opts, rs_usize_ty};
use crate::print_rs_call::is_rs_postfix_str;

fn u8t() -> AstType {
    AstType::uint(8)
}
fn i8t() -> AstType {
    AstType::sint(8)
}
fn u16t() -> AstType {
    AstType::uint(16)
}
fn i16t() -> AstType {
    AstType::sint(16)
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
fn tern(c: AstExpr, t: AstExpr, e: AstExpr, ty: AstType) -> AstExpr {
    AstExpr::new(
        EK::Ternary {
            cond: Box::new(c),
            then_expr: Box::new(t),
            else_expr: Box::new(e),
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
fn glob(name: &str, ty: AstType) -> AstExpr {
    AstExpr::new(
        EK::Global {
            name: name.to_string(),
            addr: Address::new(AddressSpaceId(0), 0x2000),
        },
        ty,
        None,
    )
}
fn call_g(name: &str, args: Vec<AstExpr>, ret_ty: AstType) -> AstExpr {
    AstExpr::new(
        EK::Call {
            callee: Box::new(glob(name, AstType::Void)),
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
fn readable_opts(ptr_bits: u16) -> PrintRsOptions {
    PrintRsOptions {
        exact_wrapping: false,
        wrap_unsafe: true,
        ptr_bits,
        ..PrintRsOptions::default()
    }
}
fn emit64(f: &AstFunc) -> String {
    emit_rs_func_with_opts(f, &readable_opts(64)).0
}

#[test]
fn pr1_shift_rhs_peeled_cast_keeps_parens() {
    // `a >> Cast(i64, b & 0x3f)` must not drop parens around `b & 0x3f`.
    let mask = bin(Op::BitAnd, v("b", u32t()), lit(0x3f, 32, false), u32t());
    let sh = bin(Op::Shr, v("a", i64t()), cast(i64t(), mask), i64t());
    let f = mk_fn(
        "pr1",
        i64t(),
        vec![av("a", i64t()), av("b", u32t())],
        vec![],
        vec![ret(sh)],
    );
    let out = emit64(&f);
    assert!(
        out.contains(">> (b & 0x3f)") || out.contains(">> (b & 63)"),
        "expected parenthesized shift rhs, got:\n{out}"
    );
    assert!(!out.contains(">> b &"), "precedence bug in:\n{out}");
}

#[test]
fn pr2_nested_ptr_arith_width_isize_and_unsafe() {
    let pu8 = AstType::ptr(u8t());
    // (a) `p + (x_u8 as u64) + 300` must not add 300 in `u8`.
    let s1 = bin(
        Op::Add,
        bin(
            Op::Add,
            cast(u64t(), v("p", pu8.clone())),
            cast(u64t(), v("x", u8t())),
            u64t(),
        ),
        lit(300, 64, false),
        u64t(),
    );
    let f1 = mk_fn(
        "pr2a_u8",
        pu8.clone(),
        vec![av("p", pu8.clone()), av("x", u8t())],
        vec![],
        vec![ret(cast(pu8.clone(), s1))],
    );
    let o1 = emit64(&f1);
    assert!(!o1.contains("(x + 300)"), "narrow u8 add leaked:\n{o1}");
    assert!(o1.contains("unsafe {"), "missing unsafe block:\n{o1}");

    // (a2) `p + (x_u32 as u64) + 8` must not add 8 in `u32` (wraps at u32::MAX - 7).
    let s2 = bin(
        Op::Add,
        bin(
            Op::Add,
            cast(u64t(), v("p", pu8.clone())),
            cast(u64t(), v("x", u32t())),
            u64t(),
        ),
        lit(8, 64, false),
        u64t(),
    );
    let f2 = mk_fn(
        "pr2a_u32",
        pu8.clone(),
        vec![av("p", pu8.clone()), av("x", u32t())],
        vec![],
        vec![ret(cast(pu8.clone(), s2))],
    );
    let o2 = emit64(&f2);
    assert!(!o2.contains("(x + 8)"), "narrow u32 add leaked:\n{o2}");

    // (b) `p + k + 0xffff_ffff_ffff_fff8u64` exceeds `isize::MAX` -> must keep `wrapping_add`.
    let s3 = bin(
        Op::Add,
        bin(
            Op::Add,
            cast(u64t(), v("p", pu8.clone())),
            v("k", u64t()),
            u64t(),
        ),
        lit(0xffff_ffff_ffff_fff8, 64, false),
        u64t(),
    );
    let f3 = mk_fn(
        "pr2b",
        pu8.clone(),
        vec![av("p", pu8.clone()), av("k", u64t())],
        vec![],
        vec![ret(cast(pu8.clone(), s3))],
    );
    let o3 = emit64(&f3);
    assert!(
        o3.contains("wrapping_add") || o3.contains("wrapping_sub"),
        "expected wrapping ptr offset above isize::MAX:\n{o3}"
    );
    assert!(
        !o3.contains(".add(0xfffffffffffffff8") && !o3.contains(".add(k as usize)"),
        "unbounded .add leaked:\n{o3}"
    );

    // (c) `Cast(u64, p) + 4` emits `unsafe {` when `wrap_unsafe: true`.
    let s4 = bin(
        Op::Add,
        cast(u64t(), v("p", pu8.clone())),
        lit(4, 64, false),
        u64t(),
    );
    let f4 = mk_fn(
        "pr2c",
        pu8.clone(),
        vec![av("p", pu8.clone())],
        vec![],
        vec![ret(cast(pu8, s4))],
    );
    let o4 = emit64(&f4);
    assert!(
        !o4.contains(".add(") || o4.contains("unsafe {"),
        "unsafe .add without unsafe block:\n{o4}"
    );
}

#[test]
fn pr3_ternary_coercion_preserves_intermediate_type_and_depth() {
    // `Ternary(c, 0u8, x_i8, u8)` coerced to `u32` must truncate `x_i8` via `u8` (not `x as u32`).
    let t1 = tern(
        v("c", AstType::Bool),
        lit(0, 8, false),
        v("x", i8t()),
        u8t(),
    );
    let f1 = mk_fn(
        "pr3a",
        u32t(),
        vec![av("c", AstType::Bool), av("x", i8t())],
        vec![],
        vec![ret(t1)],
    );
    let o1 = emit64(&f1);
    assert!(
        !o1.contains("else { x as u32 }"),
        "bypassed u8 truncation:\n{o1}"
    );
    assert!(o1.contains("as u8"), "missing u8 coercion:\n{o1}");

    // `Ternary(c, x_u8, y_u32, u8)` coerced to `bool` must not test `y != 0` directly.
    let t2 = tern(v("c", AstType::Bool), v("x", u8t()), v("y", u32t()), u8t());
    let f2 = mk_fn(
        "pr3b",
        AstType::Bool,
        vec![av("c", AstType::Bool), av("x", u8t()), av("y", u32t())],
        vec![],
        vec![ret(t2)],
    );
    let o2 = emit64(&f2);
    assert!(
        !o2.contains("else { y != 0 }"),
        "bypassed u8 truncation before bool:\n{o2}"
    );

    // `let z: u64 = Ternary(c, a_u8, b_u64, u8); return z + 1;` — `z` must not receive raw `b_u64`
    // while claiming `z` is in `[0, 255]`.
    let t3 = tern(v("c", AstType::Bool), v("a", u8t()), v("b", u64t()), u8t());
    let f3 = mk_fn(
        "pr3c",
        u64t(),
        vec![av("c", AstType::Bool), av("a", u8t()), av("b", u64t())],
        vec![],
        vec![
            decl("z", u64t(), t3),
            ret(bin(Op::Add, v("z", u64t()), lit(1, 64, false), u64t())),
        ],
    );
    let o3 = emit64(&f3);
    assert!(
        o3.contains("b as u8") || o3.contains("wrapping_add"),
        "unsound ternary range/coercion:\n{o3}"
    );

    // Deeply nested `Ternary` inside `cond` must not overflow the stack.
    let mut cond = v("c", AstType::Bool);
    for _ in 0..80 {
        cond = tern(
            cond,
            v("c", AstType::Bool),
            v("c", AstType::Bool),
            AstType::Bool,
        );
    }
    let f4 = mk_fn(
        "pr3d",
        AstType::Bool,
        vec![av("c", AstType::Bool)],
        vec![],
        vec![ret(cond)],
    );
    let o4 = emit64(&f4);
    assert!(!o4.is_empty());
}

#[test]
fn pr4_null_ptr_casts_and_static_byte_deref() {
    let pu8 = AstType::ptr(u8t());
    let pu32 = AstType::ptr(u32t());
    let mut opts = readable_opts(64);
    opts.fn_sigs.insert(
        "sink".to_string(),
        (AstType::Void, vec![pu32.clone()], false),
    );
    opts.mut_statics.insert("G".to_string());
    opts.global_tys.insert("G".to_string(), pu8.clone());

    let null_u8 = cast(pu8.clone(), lit(0, 64, false));
    let double_null = cast(pu32.clone(), null_u8.clone());
    let f = mk_fn(
        "pr4",
        AstType::Bool,
        vec![av("p", pu32.clone())],
        vec![],
        vec![
            st(SK::Expr(call_g(
                "sink",
                vec![null_u8.clone()],
                AstType::Void,
            ))),
            decl("q", pu32.clone(), double_null),
            st(SK::Expr(call_g(
                "sink",
                vec![v("q", pu32.clone())],
                AstType::Void,
            ))),
            ret(cmp(Op::Eq, v("p", pu32), null_u8)),
        ],
    );
    let out = emit_rs_func_with_opts(&f, &opts).0;
    assert!(
        !out.contains("null_mut().cast"),
        "ambiguous null cast:\n{out}"
    );
    assert!(
        !out.contains("null().cast"),
        "ambiguous const null cast:\n{out}"
    );
    assert!(
        out.contains("q: *mut u32"),
        "double-cast null dropped type:\n{out}"
    );

    // 20-deep cast around `IntLit(0)` must fail closed and keep `: *mut u32`.
    let mut deep_null = lit(0, 64, false);
    for _ in 0..20 {
        deep_null = cast(pu8.clone(), deep_null);
    }
    let fd = mk_fn(
        "pr4_deep",
        AstType::Void,
        vec![],
        vec![],
        vec![
            decl("q", pu8.clone(), deep_null),
            st(SK::Expr(call_g(
                "sink",
                vec![v("q", pu8.clone())],
                AstType::Void,
            ))),
        ],
    );
    let od = emit_rs_func_with_opts(&fd, &opts).0;
    assert!(od.contains("q: *mut u8"), "deep null dropped type:\n{od}");

    // Scaled byte deref on `mut_statics` global must parenthesize base before `.cast`.
    let scaled = bin(
        Op::Shl,
        bin(Op::BitAnd, v("x", u32t()), lit(7, 32, false), u32t()),
        lit(2, 32, false),
        u32t(),
    );
    let addr = bin(
        Op::Add,
        cast(u64t(), glob("G", pu8)),
        cast(u64t(), scaled),
        u64t(),
    );
    let load = un(UOp::Deref, cast(AstType::ptr(u32t()), addr), u32t());
    let fg = mk_fn(
        "pr4_glob",
        u32t(),
        vec![av("x", u32t())],
        vec![],
        vec![ret(load)],
    );
    let og = emit_rs_func_with_opts(&fg, &opts).0;
    assert!(
        !og.contains("as *mut u8.cast") && !og.contains("as *mut u8.add"),
        "unparenthesized static base:\n{og}"
    );
}

#[test]
fn pr5_ptr_bits_32_usize_and_ptr_cast_guard() {
    let pu8 = AstType::ptr(u8t());
    let opts32 = readable_opts(32);

    // `u64` def must not be promoted to `usize` when `ptr_bits == 32`.
    let f1 = mk_fn(
        "pr5_u64_def",
        u8t(),
        vec![av("p", pu8.clone()), av("x", u64t())],
        vec![],
        vec![
            decl("i", u32t(), v("x", u64t())),
            ret(bin(
                Op::BitXor,
                idx(v("p", pu8.clone()), v("i", u32t()), u8t()),
                idx(v("p", pu8.clone()), v("i", u32t()), u8t()),
                u8t(),
            )),
        ],
    );
    let o1 = emit_rs_func_with_opts(&f1, &opts32).0;
    assert!(
        !o1.contains("let i = x as usize"),
        "promoted u64 def on 32-bit:\n{o1}"
    );

    // `IndexAddSub` (`i - 1`) must not be promoted to `usize` when `ptr_bits == 32`.
    let f2 = mk_fn(
        "pr5_idx_sub",
        u8t(),
        vec![av("p", pu8.clone()), av("x", u32t())],
        vec![],
        vec![
            decl("i", u32t(), v("x", u32t())),
            ret(bin(
                Op::BitXor,
                idx(v("p", pu8.clone()), v("i", u32t()), u8t()),
                idx(
                    v("p", pu8.clone()),
                    bin(Op::Sub, v("i", u32t()), lit(1, 32, false), u32t()),
                    u8t(),
                ),
                u8t(),
            )),
        ],
    );
    let o2 = emit_rs_func_with_opts(&f2, &opts32).0;
    assert!(
        !o2.contains("let i = x as usize"),
        "promoted IndexAddSub on 32-bit:\n{o2}"
    );

    // `IntLit` with `ty = rs_usize_ty()` must not print a `u64` suffix.
    let ulit = AstExpr::new(EK::IntLit(7), rs_usize_ty(), None);
    let f3 = mk_fn(
        "pr5_lit",
        u64t(),
        vec![],
        vec![],
        vec![ret(cast(
            u64t(),
            bin(Op::Add, ulit, v("n", rs_usize_ty()), rs_usize_ty()),
        ))],
    );
    let o3 = emit_rs_func_with_opts(&f3, &opts32).0;
    assert!(
        !o3.contains("7u64"),
        "usize IntLit emitted u64 suffix:\n{o3}"
    );

    // `(x_i64 as *mut u8) < 5` must not tighten `x` via int-cast refinement.
    let f4 = mk_fn(
        "pr5_ptrcast",
        u64t(),
        vec![av("x", i64t())],
        vec![],
        vec![
            ifs(
                cmp(Op::Lt, cast(pu8, v("x", i64t())), lit(5, 64, false)),
                vec![ret(bin(
                    Op::Add,
                    cast(u64t(), v("x", i64t())),
                    lit(1, 64, false),
                    u64t(),
                ))],
                None,
            ),
            ret(lit(0, 64, false)),
        ],
    );
    let o4 = emit64(&f4);
    assert!(
        o4.contains("wrapping_add"),
        "ptr cast tightened int range:\n{o4}"
    );
}

#[test]
fn pr6_log_and_wraps_peeled_bool_or() {
    let or_e = bin(
        Op::LogOr,
        v("p", AstType::Bool),
        v("q", AstType::Bool),
        AstType::Bool,
    );
    let and_e = bin(
        Op::LogAnd,
        cast(u32t(), or_e),
        v("e", AstType::Bool),
        AstType::Bool,
    );
    let f = mk_fn(
        "pr6",
        AstType::Bool,
        vec![
            av("p", AstType::Bool),
            av("q", AstType::Bool),
            av("e", AstType::Bool),
        ],
        vec![],
        vec![ret(and_e)],
    );
    let out = emit64(&f);
    assert!(
        out.contains("(p || q) && e"),
        "missing parens around ||:\n{out}"
    );
}

#[test]
fn rt1_retype_checks_cast_target_width() {
    let pi32 = AstType::ptr(i32t());
    let pu32 = AstType::ptr(u32t());
    let pu8 = AstType::ptr(u8t());

    // `p: *mut i32; let mut x: u32 = *(p as *mut u8); if c { x = 0; } return x as i32;`
    let f1 = mk_fn(
        "rt1a",
        i32t(),
        vec![av("p", pi32.clone()), av("c", AstType::Bool)],
        vec![],
        vec![
            decl(
                "x",
                u32t(),
                un(UOp::Deref, cast(pu8.clone(), v("p", pi32)), u8t()),
            ),
            ifs(
                v("c", AstType::Bool),
                vec![asgn("x", u32t(), lit(0, 32, false))],
                None,
            ),
            ret(cast(i32t(), v("x", u32t()))),
        ],
    );
    let o1 = emit64(&f1);
    assert!(!o1.contains("= *p;"), "widened 1B load to 4B load:\n{o1}");
    assert!(o1.contains("u8"), "lost u8 pointee cast:\n{o1}");

    // `p: *mut u32; let x: u8 = *(p as *mut u8); return x as u32 + x as u32;`
    let f2 = mk_fn(
        "rt1b",
        u32t(),
        vec![av("p", pu32.clone())],
        vec![],
        vec![
            decl("x", u8t(), un(UOp::Deref, cast(pu8, v("p", pu32)), u8t())),
            ret(bin(
                Op::Add,
                cast(u32t(), v("x", u8t())),
                cast(u32t(), v("x", u8t())),
                u32t(),
            )),
        ],
    );
    let o2 = emit64(&f2);
    assert!(
        !o2.contains("*p &"),
        "widened 1B load to 4B masked load:\n{o2}"
    );
    assert!(o2.contains("u8"), "lost u8 pointee cast:\n{o2}");

    // `let x: u32 = (a_i32 as u8) + 1; return x as i32;`
    let f3 = mk_fn(
        "rt1c",
        i32t(),
        vec![av("a", i32t())],
        vec![],
        vec![
            decl(
                "x",
                u32t(),
                bin(
                    Op::Add,
                    cast(u8t(), v("a", i32t())),
                    lit(1, 32, false),
                    u32t(),
                ),
            ),
            ret(cast(i32t(), v("x", u32t()))),
        ],
    );
    let o3 = emit64(&f3);
    assert!(
        !o3.contains("= a + 1"),
        "dropped u8 truncation on add:\n{o3}"
    );
    assert!(o3.contains("as u8"), "missing u8 truncation:\n{o3}");
}

#[test]
fn rt2_retype_wide_eq_lit_and_sext_peer() {
    // (a) `t: u32 = x_u8 as u32; t == 0x1_0000_0005u64` must not become `t == 5`.
    let f1 = mk_fn(
        "rt2a",
        AstType::Bool,
        vec![av("x", u8t())],
        vec![],
        vec![
            decl("t", u32t(), cast(u32t(), v("x", u8t()))),
            ret(cmp(Op::Eq, v("t", u32t()), lit(0x1_0000_0005, 64, false))),
        ],
    );
    let o1 = emit64(&f1);
    assert!(!o1.contains("== 5;"), "truncated wide eq literal:\n{o1}");

    // (b) `t: i32 = x_u32 as i32; t == 0xffff_ffffu64` must not flip `t` to `u32` (`-1i32 as u64 != 0xffffffff`).
    let f2 = mk_fn(
        "rt2b",
        AstType::Bool,
        vec![av("x", u32t())],
        vec![],
        vec![
            decl("t", i32t(), cast(i32t(), v("x", u32t()))),
            ret(cmp(Op::Eq, v("t", i32t()), lit(0xffff_ffff, 64, false))),
        ],
    );
    let o2 = emit64(&f2);
    assert!(
        o2.contains("as i32"),
        "flipped i32 to u32 across wide u64 eq:\n{o2}"
    );

    // (c) `t: i64 = x_i8 as i64; t == (y_i8 as u16)` must not become `t == y`.
    let f3 = mk_fn(
        "rt2c",
        AstType::Bool,
        vec![av("x", i8t()), av("y", i8t())],
        vec![],
        vec![
            decl("t", i64t(), cast(i64t(), v("x", i8t()))),
            ret(cmp(Op::Eq, v("t", i64t()), cast(u16t(), v("y", i8t())))),
        ],
    );
    let o3 = emit64(&f3);
    assert!(!o3.contains("t == y"), "unsound sext peer narrowing:\n{o3}");
}

#[test]
fn rt3_retype_width_sensitive_parents_and_fn_sig_trunc() {
    let pu8 = AstType::ptr(u8t());
    // (a1) `arr[b + 1u8]` must not widen `b: u8 -> u32`.
    let f1 = mk_fn(
        "rt3a1",
        u32t(),
        vec![av("arr", pu8.clone()), av("x", u8t())],
        vec![],
        vec![
            decl("b", u8t(), v("x", u8t())),
            ret(bin(
                Op::BitXor,
                cast(u32t(), v("b", u8t())),
                bin(
                    Op::BitXor,
                    cast(u32t(), v("b", u8t())),
                    cast(
                        u32t(),
                        idx(
                            v("arr", pu8),
                            bin(Op::Add, v("b", u8t()), lit(1, 8, false), u8t()),
                            u8t(),
                        ),
                    ),
                    u32t(),
                ),
                u32t(),
            )),
        ],
    );
    let o1 = emit64(&f1);
    assert!(
        !o1.contains("let b = x as u32"),
        "widened b across u8 index add:\n{o1}"
    );

    // (a2) `(!(b >> 2u8)) as u32` must not widen `b: u8 -> u32`.
    let f2 = mk_fn(
        "rt3a2",
        u32t(),
        vec![av("x", u8t())],
        vec![],
        vec![
            decl("b", u8t(), v("x", u8t())),
            ret(bin(
                Op::BitXor,
                cast(u32t(), v("b", u8t())),
                cast(
                    u32t(),
                    un(
                        UOp::BitNot,
                        bin(Op::Shr, v("b", u8t()), lit(2, 8, false), u8t()),
                        u8t(),
                    ),
                ),
                u32t(),
            )),
        ],
    );
    let o2 = emit64(&f2);
    assert!(
        !o2.contains("let b = x as u32"),
        "widened b across BitNot(Shr):\n{o2}"
    );

    // (a3) `((b & 15u8) - 1u8) as u32` must not widen `b: u8 -> u32`.
    let f3 = mk_fn(
        "rt3a3",
        u32t(),
        vec![av("x", u8t())],
        vec![],
        vec![
            decl("b", u8t(), v("x", u8t())),
            ret(bin(
                Op::BitXor,
                cast(u32t(), v("b", u8t())),
                cast(
                    u32t(),
                    bin(
                        Op::Sub,
                        bin(Op::BitAnd, v("b", u8t()), lit(15, 8, false), u8t()),
                        lit(1, 8, false),
                        u8t(),
                    ),
                ),
                u32t(),
            )),
        ],
    );
    let o3 = emit64(&f3);
    assert!(
        !o3.contains("let b = x as u32"),
        "widened b across Sub(BitAnd):\n{o3}"
    );

    // (b) `t: u64 = x_u32 as u64; return !(t & 0xffu64);` must not demote `BitNot` to `u32`.
    let f4 = mk_fn(
        "rt3b",
        u64t(),
        vec![av("x", u32t())],
        vec![],
        vec![
            decl("t", u64t(), cast(u64t(), v("x", u32t()))),
            ret(un(
                UOp::BitNot,
                bin(Op::BitAnd, v("t", u64t()), lit(0xff, 64, false), u64t()),
                u64t(),
            )),
        ],
    );
    let o4 = emit64(&f4);
    assert!(
        !o4.contains("!(t & 0xff) as u64"),
        "demoted BitNot to u32:\n{o4}"
    );

    // (c) `fn_sigs["get_u32"] -> u32` with `Call.ty = u8` must preserve `u8` truncation.
    let mut opts = readable_opts(64);
    opts.fn_sigs
        .insert("get_u32".to_string(), (u32t(), vec![], false));
    let f5 = mk_fn(
        "rt3c",
        u32t(),
        vec![],
        vec![],
        vec![
            decl("b", u8t(), call_g("get_u32", vec![], u8t())),
            ret(bin(
                Op::Add,
                cast(u32t(), v("b", u8t())),
                cast(u32t(), v("b", u8t())),
                u32t(),
            )),
        ],
    );
    let o5 = emit_rs_func_with_opts(&f5, &opts).0;
    assert!(
        !o5.contains("let b = get_u32();"),
        "leaked upper 24 bits of get_u32:\n{o5}"
    );
    assert!(
        o5.contains("as u8") || o5.contains("& 0xff") || o5.contains("b: u8"),
        "missing truncation on get_u32:\n{o5}"
    );
}

#[test]
fn id1_sext_shift_pair_preserves_parens() {
    let or_ab = bin(Op::BitOr, v("a", i16t()), v("b", i16t()), i16t());
    let shl = bin(Op::Shl, cast(i32t(), or_ab), lit(16, 32, false), i32t());
    let shr = bin(Op::Shr, shl, lit(16, 32, false), i32t());
    let masked = bin(Op::BitAnd, cast(i16t(), shr), lit(255, 16, true), i16t());
    let f = mk_fn(
        "id1",
        i16t(),
        vec![av("a", i16t()), av("b", i16t())],
        vec![],
        vec![ret(masked)],
    );
    let out = emit64(&f);
    assert!(
        !out.contains("a | b &"),
        "missing parens on sext shift pair:\n{out}"
    );
    assert!(
        out.contains("(a | b)"),
        "expected parenthesized (a | b):\n{out}"
    );
}

#[test]
fn id2_if_tree_to_match_skips_shadowed_var() {
    let inner = st(SK::Block(vec![
        decl("x", i32t(), v("y", i32t())),
        ifs(
            cmp(Op::Lt, v("x", i32t()), lit(0, 32, true)),
            vec![asgn("r", i32t(), lit(10, 32, true))],
            Some(vec![ifs(
                cmp(Op::Eq, v("x", i32t()), lit(1, 32, true)),
                vec![asgn("r", i32t(), lit(20, 32, true))],
                Some(vec![ifs(
                    cmp(Op::Eq, v("x", i32t()), lit(2, 32, true)),
                    vec![asgn("r", i32t(), lit(30, 32, true))],
                    Some(vec![asgn("r", i32t(), lit(40, 32, true))]),
                )]),
            )]),
        ),
    ]));
    let f = mk_fn(
        "id2",
        i32t(),
        vec![av("x", u32t()), av("y", i32t())],
        vec![],
        vec![
            decl("r", i32t(), lit(0, 32, true)),
            inner,
            ret(bin(
                Op::Add,
                v("r", i32t()),
                cast(i32t(), v("x", u32t())),
                i32t(),
            )),
        ],
    );
    let out = emit64(&f);
    assert!(
        out.contains("10"),
        "dropped `x < 0` arm on shadowed i32:\n{out}"
    );
}

#[test]
fn minors_untyped_init_postfix_raw_and_float_not() {
    // Part 1 #3: `is_rs_postfix_str` rejects `{a}` and `a..b`.
    assert!(!is_rs_postfix_str("{a}"));
    assert!(!is_rs_postfix_str("a..b"));
    assert!(is_rs_postfix_str("foo.bar()"));

    // Part 1 #2 + Part 2 #4: `Cast(u64, IntLit(5))` and nested `Ternary` of `IntLit`s keep `: T`.
    let nested_t = tern(
        v("c", AstType::Bool),
        tern(
            v("d", AstType::Bool),
            lit(1, 8, false),
            lit(2, 8, false),
            u8t(),
        ),
        lit(3, 8, false),
        u8t(),
    );
    let f1 = mk_fn(
        "minor_init",
        u64t(),
        vec![av("c", AstType::Bool), av("d", AstType::Bool)],
        vec![],
        vec![
            decl("x", u64t(), cast(u64t(), lit(5, 64, false))),
            decl("y", u8t(), nested_t),
            ret(bin(
                Op::Add,
                v("x", u64t()),
                cast(u64t(), v("y", u8t())),
                u64t(),
            )),
        ],
    );
    let o1 = emit64(&f1);
    assert!(
        o1.contains("x: u64") || o1.contains("5u64"),
        "lost u64 type:\n{o1}"
    );
    assert!(
        o1.contains("y: u8") || o1.contains("1u8"),
        "lost u8 type:\n{o1}"
    );

    // Part 1 #1: local referenced inside `AstExprKind::Raw` is not retyped.
    let f2 = mk_fn(
        "minor_raw",
        u64t(),
        vec![av("a", u8t())],
        vec![],
        vec![
            decl("raw_v", u64t(), cast(u64t(), v("a", u8t()))),
            ret(AstExpr::new(EK::Raw("raw_v".to_string()), u64t(), None)),
        ],
    );
    let o2 = emit64(&f2);
    assert!(
        o2.contains("a as u64"),
        "retyped local mentioned in Raw:\n{o2}"
    );

    // Part 2 #5: `!(f_f64)` emits `== 0.0`, not `== 0`.
    let f3 = mk_fn(
        "minor_fnot",
        AstType::Bool,
        vec![av("f", f64t())],
        vec![],
        vec![ret(un(UOp::LogNot, v("f", f64t()), AstType::Bool))],
    );
    let o3 = emit64(&f3);
    assert!(o3.contains("== 0.0"), "expected float == 0.0:\n{o3}");
}

#[test]
fn reaudit_id1b_rt3d_and_minors() {
    // ID-1b: `((((x_u16 as u8) as i32) << 16) >> 16) as u16 >> 1` must not emit `x & 0xff >> 1`.
    for xty in [u16t(), i16t()] {
        let shl = bin(
            Op::Shl,
            cast(i32t(), cast(u8t(), v("x", xty.clone()))),
            lit(16, 32, false),
            i32t(),
        );
        let shr = bin(Op::Shr, shl, lit(16, 32, false), i32t());
        let expr = bin(Op::Shr, cast(u16t(), shr), lit(1, 16, false), u16t());
        let f = mk_fn("id1b", u16t(), vec![av("x", xty)], vec![], vec![ret(expr)]);
        let out = emit64(&f);
        assert!(!out.contains("& 0xff >>"), "ID-1b prec bug:\n{out}");
        assert!(!out.contains("& 0xff as"), "ID-1b cast prec bug:\n{out}");
    }

    // RT-3d: `let t: u32 = a_u8 as u32; return (if c { t } else { y_u32 }) == 0;` must not narrow
    // `t` to `u8` (which would coerce `y_u32` to `u8`).
    let ft = mk_fn(
        "rt3d",
        AstType::Bool,
        vec![av("c", AstType::Bool), av("a", u8t()), av("y", u32t())],
        vec![],
        vec![
            decl("t", u32t(), cast(u32t(), v("a", u8t()))),
            ret(cmp(
                Op::Eq,
                tern(
                    v("c", AstType::Bool),
                    v("t", u32t()),
                    v("y", u32t()),
                    u32t(),
                ),
                lit(0, 32, false),
            )),
        ],
    );
    let ot = emit64(&ft);
    assert!(
        !ot.contains("y as u8"),
        "RT-3d narrowed ternary branch:\n{ot}"
    );

    // MINOR 1: 5 nested `Cast(u64, x_u8)` + 300 must not peel twice and add 300 in `u8`.
    let pu8 = AstType::ptr(u8t());
    let mut off = v("x", u8t());
    for _ in 0..5 {
        off = cast(u64t(), off);
    }
    let sum = bin(
        Op::Add,
        bin(Op::Add, cast(u64t(), v("p", pu8.clone())), off, u64t()),
        lit(300, 64, false),
        u64t(),
    );
    let fp = mk_fn(
        "pr2_5cast",
        pu8.clone(),
        vec![av("p", pu8.clone()), av("x", u8t())],
        vec![],
        vec![ret(cast(pu8.clone(), sum))],
    );
    let op = emit64(&fp);
    assert!(!op.contains("(x + 300)"), "double-peeled 5 casts:\n{op}");

    // MINOR 2: cross-type ptr cmp against null must emit `0usize`, not `null_mut() as usize`.
    let pu32 = AstType::ptr(u32t());
    let null_u8 = cast(pu8, lit(0, 64, false));
    let fn_cmp = mk_fn(
        "pr4_null_cmp",
        AstType::Bool,
        vec![av("p", pu32.clone())],
        vec![],
        vec![ret(bin(
            Op::LogAnd,
            cmp(Op::Eq, v("p", pu32.clone()), null_u8.clone()),
            cmp(Op::Lt, null_u8, v("p", pu32)),
            AstType::Bool,
        ))],
    );
    let oc = emit64(&fn_cmp);
    assert!(
        !oc.contains("null_mut()) as usize"),
        "E0641 null cast:\n{oc}"
    );
    assert!(
        !oc.contains("null_mut() as usize"),
        "E0641 null cast:\n{oc}"
    );
    assert!(oc.contains("0usize"), "expected 0usize in ptr cmp:\n{oc}");
}

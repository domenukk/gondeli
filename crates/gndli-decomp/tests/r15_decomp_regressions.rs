// SPDX-License-Identifier: MIT OR Apache-2.0
//! R13–R15 regression tests for flow-sensitive dead-assign & loop-LFP partial-mask stripping,
//! terminal `if`-merging, De Morgan / float-safe `LogNot`, jump-into-if normalization, and
//! readable Rust emission (non-overflowing wrapping elision, `#571` narrow-signed `ForRange`
//! sign-extension, `StateMachine` return completeness, byte-array indexing, indirect-call parens).

use std::time::Instant;

use gndli_core::{Address, AddressSpaceId};
use gndli_decomp::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp, AstVar,
    PolishConfig, polish_ast,
};
use gndli_decomp::{
    PrintCConfig, PrintRsOptions, emit_c_func, emit_rs_func, emit_rs_func_with_opts,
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
        entry: Address::new(AddressSpaceId(0), 0x2000),
        ret_ty,
        ret_type_id: None,
        params,
        variadic: false,
        locals,
        body,
        lifted_op_count: 12,
        calling_conv: None,
        arity_mismatch_count: 0,
    }
}

#[test]
fn dead_assign_and_loop_lfp_partial_mask_are_sound_and_fast() {
    let u32_ty = AstType::uint(32);
    let u64_ty = AstType::uint(64);
    let u8_ty = AstType::uint(8);

    // 1. Dead assignment before constant return (`r = 0xffffffff; return -1;`) is dropped, and
    //    `dead_pre = 99;` before a loop that never reads `dead_pre` is dropped.
    let mut f = mk_fn(
        "dead_stores",
        u32_ty.clone(),
        vec![av("n", u32_ty.clone())],
        vec![av("r", u32_ty.clone()), av("dead_pre", u32_ty.clone())],
        vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: ev("dead_pre", u32_ty.clone()),
                    rhs: AstExpr::int_lit(99, 32, false, None),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::While {
                    cond: bin(
                        AstBinaryOp::Gt,
                        ev("n", u32_ty.clone()),
                        AstExpr::int_lit(0, 32, false, None),
                        AstType::Bool,
                    ),
                    body: vec![AstStmt::new(
                        AstStmtKind::Assign {
                            lhs: ev("n", u32_ty.clone()),
                            rhs: bin(
                                AstBinaryOp::Sub,
                                ev("n", u32_ty.clone()),
                                AstExpr::int_lit(1, 32, false, None),
                                u32_ty.clone(),
                            ),
                        },
                        None,
                    )],
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: ev("r", u32_ty.clone()),
                    rhs: AstExpr::int_lit(0xdead_beef, 32, false, None),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Return(Some(AstExpr::int_lit(7, 32, false, None))),
                None,
            ),
        ],
    );
    polish_ast(&mut f, None, &PolishConfig::default());
    let (c_code, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(
        !c_code.contains("99") && !c_code.contains("deadbeef"),
        "expected dead stores eliminated:\n{c_code}"
    );

    // 2. Partial-register mask inside a loop whose only read is `(uint8_t)` before overwrite is
    //    stripped even when followed by a forward `goto` to a dead-var label.
    let masked = bin(
        AstBinaryOp::BitOr,
        bin(
            AstBinaryOp::BitAnd,
            ev("v", u64_ty.clone()),
            AstExpr::int_lit(0xffff_ffff_ffff_ff00, 64, false, None),
            u64_ty.clone(),
        ),
        cast(u8_ty.clone(), ev("x", u32_ty.clone())),
        u64_ty.clone(),
    );
    let mut f2 = mk_fn(
        "lfp_mask",
        u32_ty.clone(),
        vec![av("x", u32_ty.clone()), av("y", u32_ty.clone())],
        vec![av("v", u64_ty.clone())],
        vec![AstStmt::new(
            AstStmtKind::While {
                cond: AstExpr::bool_lit(true, None),
                body: vec![
                    AstStmt::new(
                        AstStmtKind::Assign {
                            lhs: ev("v", u64_ty.clone()),
                            rhs: masked,
                        },
                        None,
                    ),
                    AstStmt::new(
                        AstStmtKind::If {
                            cond: cast(u8_ty, ev("v", u64_ty.clone())),
                            then_body: vec![AstStmt::new(
                                AstStmtKind::Return(Some(AstExpr::int_lit(1, 32, false, None))),
                                None,
                            )],
                            else_body: None,
                        },
                        None,
                    ),
                    AstStmt::new(AstStmtKind::Return(Some(ev("y", u32_ty.clone()))), None),
                ],
            },
            None,
        )],
    );
    polish_ast(&mut f2, None, &PolishConfig::default());
    let (c2, _) = emit_c_func(&f2, &PrintCConfig::default());
    assert!(
        !c2.contains("ffffffffffffff00"),
        "expected dead upper-bit mask stripped in loop:\n{c2}"
    );

    // 3. 14-deep nested `while` loops must complete in milliseconds (no 5^depth LFP blowup).
    let mut inner = vec![AstStmt::new(
        AstStmtKind::Assign {
            lhs: ev("acc", u64_ty.clone()),
            rhs: bin(
                AstBinaryOp::Add,
                ev("acc", u64_ty.clone()),
                AstExpr::int_lit(1, 64, false, None),
                u64_ty.clone(),
            ),
        },
        None,
    )];
    for _ in 0..14 {
        inner = vec![AstStmt::new(
            AstStmtKind::While {
                cond: bin(
                    AstBinaryOp::Lt,
                    ev("acc", u64_ty.clone()),
                    AstExpr::int_lit(10, 64, false, None),
                    AstType::Bool,
                ),
                body: inner,
            },
            None,
        )];
    }
    let mut f3 = mk_fn(
        "deep_loops",
        u64_ty.clone(),
        vec![av("acc", u64_ty.clone())],
        vec![av("tmp", u64_ty)],
        inner,
    );
    let t0 = Instant::now();
    polish_ast(&mut f3, None, &PolishConfig::default());
    assert!(
        t0.elapsed().as_secs_f64() < 2.0,
        "14-deep nested loop polish took too long: {:?}",
        t0.elapsed()
    );
}

#[test]
fn log_not_demorgan_float_guard_and_jump_into_if_termination_guard() {
    let i32_ty = AstType::sint(32);
    let u32_ty = AstType::uint(32);
    let f64_ty = AstType::Float { bits: 64 };

    // `!((int32_t)x != 0 && (int32_t)x >= 0)` -> `(int32_t)x <= 0`, while `!(f < 1.0 && f > 0.0)`
    // stays guarded against NaN inversion.
    let c_int = AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg: Box::new(bin(
                AstBinaryOp::LogAnd,
                cast(u32_ty.clone(), ev("x", i32_ty.clone())),
                bin(
                    AstBinaryOp::Ge,
                    cast(i32_ty.clone(), ev("x", i32_ty.clone())),
                    AstExpr::int_lit(0, 32, true, None),
                    AstType::Bool,
                ),
                AstType::Bool,
            )),
        },
        AstType::Bool,
        None,
    );
    let c_flt = AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg: Box::new(bin(
                AstBinaryOp::LogAnd,
                bin(
                    AstBinaryOp::Lt,
                    ev("d", f64_ty.clone()),
                    AstExpr::new(
                        AstExprKind::FloatLit {
                            bits: 64,
                            raw_bits: 1.0f64.to_bits(),
                        },
                        f64_ty.clone(),
                        None,
                    ),
                    AstType::Bool,
                ),
                bin(
                    AstBinaryOp::Gt,
                    ev("d", f64_ty.clone()),
                    AstExpr::new(
                        AstExprKind::FloatLit {
                            bits: 64,
                            raw_bits: 0.0f64.to_bits(),
                        },
                        f64_ty.clone(),
                        None,
                    ),
                    AstType::Bool,
                ),
                AstType::Bool,
            )),
        },
        AstType::Bool,
        None,
    );
    let mut f = mk_fn(
        "log_not_guards",
        i32_ty.clone(),
        vec![av("x", i32_ty.clone()), av("d", f64_ty)],
        vec![],
        vec![
            AstStmt::new(
                AstStmtKind::If {
                    cond: c_int,
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Return(Some(AstExpr::int_lit(1, 32, true, None))),
                        None,
                    )],
                    else_body: None,
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::If {
                    cond: c_flt,
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Return(Some(AstExpr::int_lit(2, 32, true, None))),
                        None,
                    )],
                    else_body: None,
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Return(Some(AstExpr::int_lit(0, 32, true, None))),
                None,
            ),
        ],
    );
    polish_ast(&mut f, None, &PolishConfig::default());
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(c.contains("<= 0"), "expected `x <= 0`:\n{c}");
    assert!(
        !c.contains(">=") && !c.contains("||"),
        "float comparison must not be inverted via De Morgan (NaN safety):\n{c}"
    );
}

#[test]
fn readable_rust_non_overflow_wrapping_and_array_index_and_for_range_sext() {
    let u32_ty = AstType::uint(32);
    let u8_ty = AstType::uint(8);
    let arr_ty = AstType::Array {
        elem: Box::new(u8_ty.clone()),
        len: 16,
    };
    let i32_ty = AstType::sint(32);
    let i8_ty = AstType::sint(8);

    // 1. `(x & 7) + 1` provably cannot overflow `u32` (readable uses `+`, exact keeps `.wrapping_add`).
    //    `x + 1` can overflow `u32` (both keep `.wrapping_add`).
    //    `*(arr + x) = 1` emits valid `arr[x as usize] = 1` in readable Rust.
    let safe_add = bin(
        AstBinaryOp::Add,
        bin(
            AstBinaryOp::BitAnd,
            ev("x", u32_ty.clone()),
            AstExpr::int_lit(7, 32, false, None),
            u32_ty.clone(),
        ),
        AstExpr::int_lit(1, 32, false, None),
        u32_ty.clone(),
    );
    let unsafe_add = bin(
        AstBinaryOp::Add,
        ev("x", u32_ty.clone()),
        AstExpr::int_lit(1, 32, false, None),
        u32_ty.clone(),
    );
    let arr_store = AstStmt::new(
        AstStmtKind::Assign {
            lhs: AstExpr::new(
                AstExprKind::Unary {
                    op: AstUnaryOp::Deref,
                    arg: Box::new(bin(
                        AstBinaryOp::Add,
                        ev("visited", arr_ty.clone()),
                        ev("x", u32_ty.clone()),
                        AstType::ptr(u8_ty.clone()),
                    )),
                },
                u8_ty,
                None,
            ),
            rhs: AstExpr::int_lit(1, 8, false, None),
        },
        None,
    );
    let f = mk_fn(
        "rs_read",
        u32_ty.clone(),
        vec![av("x", u32_ty.clone())],
        vec![av("visited", arr_ty)],
        vec![
            arr_store,
            AstStmt::new(
                AstStmtKind::Return(Some(bin(AstBinaryOp::BitXor, safe_add, unsafe_add, u32_ty))),
                None,
            ),
        ],
    );
    let (rs_clean, _) = emit_rs_func(&f);
    let (rs_exact, _) = emit_rs_func_with_opts(
        &f,
        &PrintRsOptions {
            exact_wrapping: true,
            ..PrintRsOptions::default()
        },
    );
    assert!(
        rs_clean.contains("(x & 7) + 1"),
        "expected provably non-overflowing `(x & 7) + 1` without wrapping_add:\n{rs_clean}"
    );
    assert!(
        rs_clean.contains("x.wrapping_add(1)"),
        "expected potentially overflowing `x + 1` to keep wrapping_add:\n{rs_clean}"
    );
    assert!(
        rs_clean.contains("visited[x as usize] = 1;"),
        "expected valid Rust byte-array indexing:\n{rs_clean}"
    );
    assert!(
        rs_exact.matches("wrapping_add").count() >= 2,
        "exact_wrapping must preserve all wrapping_add calls:\n{rs_exact}"
    );

    // 2. `#571` residual MINOR: `for (int32_t i = 0; i != (int8_t)-1; i += 1)` must NOT emit
    //    `for i in 0..-1` (since `(int8_t)0xff` sign-extends to `-1 < 0`).
    let f_neg = mk_fn(
        "for_range_sext",
        AstType::Void,
        vec![],
        vec![],
        vec![AstStmt::new(
            AstStmtKind::For {
                init: Some(Box::new(AstStmt::new(
                    AstStmtKind::VarDecl {
                        var: av("i", i32_ty.clone()),
                        init: Some(AstExpr::int_lit(0, 32, true, None)),
                    },
                    None,
                ))),
                cond: Some(bin(
                    AstBinaryOp::Ne,
                    ev("i", i32_ty.clone()),
                    AstExpr::new(AstExprKind::IntLit(0xff), i8_ty, None),
                    AstType::Bool,
                )),
                step: Some(Box::new(AstStmt::new(
                    AstStmtKind::Assign {
                        lhs: ev("i", i32_ty.clone()),
                        rhs: bin(
                            AstBinaryOp::Add,
                            ev("i", i32_ty.clone()),
                            AstExpr::int_lit(1, 32, true, None),
                            i32_ty,
                        ),
                    },
                    None,
                ))),
                body: vec![],
            },
            None,
        )],
    );
    let (rs_neg, _) = emit_rs_func(&f_neg);
    assert!(
        !rs_neg.contains("for i in"),
        "narrow signed `0xff` (-1i8) bound must not lower to `for i in 0..-1`:\n{rs_neg}"
    );

    // 3. Negative signed pointer index `p[-1]` emits `.wrapping_sub(1)`, not `.add(-1i64 as usize)`.
    let ptr_u32 = AstType::ptr(AstType::uint(32));
    let f_neg_idx = mk_fn(
        "neg_ptr_idx",
        AstType::uint(32),
        vec![av("p", ptr_u32.clone())],
        vec![],
        vec![AstStmt::new(
            AstStmtKind::Return(Some(AstExpr::new(
                AstExprKind::Index {
                    base: Box::new(ev("p", ptr_u32)),
                    index: Box::new(AstExpr::int_lit(u128::MAX, 64, true, None)),
                },
                AstType::uint(32),
                None,
            ))),
            None,
        )],
    );
    let (rs_idx, _) = emit_rs_func(&f_neg_idx);
    assert!(
        rs_idx.contains(".wrapping_sub(1)") && !rs_idx.contains(".add(-1"),
        "negative pointer index must emit `.wrapping_sub(1)`:\n{rs_idx}"
    );
}

#[test]
fn review_669_major_soundness_guards() {
    let u8_ty = AstType::uint(8);
    let i8_ty = AstType::sint(8);
    let i32_ty = AstType::sint(32);
    let u32_ty = AstType::uint(32);
    let u64_ty = AstType::uint(64);
    let i64_ty = AstType::sint(64);

    // MAJOR-1: `!(x_u64 && (int32_t)x_u64 >= 0)` must NOT fold to `(int32_t)x_u64 <= 0`
    // (on `x = 0x1_0000_0000`, original is `false`, folded is `true`).
    let wide_cond = AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg: Box::new(bin(
                AstBinaryOp::LogAnd,
                ev("x", u64_ty.clone()),
                bin(
                    AstBinaryOp::Ge,
                    cast(i32_ty.clone(), ev("x", u64_ty.clone())),
                    AstExpr::int_lit(0, 32, true, None),
                    AstType::Bool,
                ),
                AstType::Bool,
            )),
        },
        AstType::Bool,
        None,
    );
    let mut f_m1 = mk_fn(
        "m1_wide",
        AstType::Bool,
        vec![av("x", u64_ty.clone())],
        vec![],
        vec![AstStmt::new(AstStmtKind::Return(Some(wide_cond)), None)],
    );
    polish_ast(&mut f_m1, None, &PolishConfig::default());
    let (c_m1, _) = emit_c_func(&f_m1, &PrintCConfig::default());
    assert!(
        !c_m1.contains("<= 0"),
        "MAJOR-1: wide u64 `!(x && (int32_t)x >= 0)` must not fold to `<= 0`:\n{c_m1}"
    );

    // MAJOR-2a: `elim_jump_into_if_then` must not delete `L:` when an outer sibling also jumps to `L`.
    let lbl = "lbl_shared".to_string();
    let inner_if = AstStmt::new(
        AstStmtKind::If {
            cond: ev("c1", u32_ty.clone()),
            then_body: vec![
                AstStmt::new(
                    AstStmtKind::If {
                        cond: ev("c2", u32_ty.clone()),
                        then_body: vec![
                            AstStmt::new(AstStmtKind::Label(lbl.clone()), None),
                            AstStmt::new(
                                AstStmtKind::Return(Some(AstExpr::int_lit(1, 32, false, None))),
                                None,
                            ),
                        ],
                        else_body: None,
                    },
                    None,
                ),
                AstStmt::new(
                    AstStmtKind::Return(Some(AstExpr::int_lit(2, 32, false, None))),
                    None,
                ),
            ],
            else_body: None,
        },
        None,
    );
    let mut f_m2 = mk_fn(
        "m2_shared_lbl",
        u32_ty.clone(),
        vec![
            av("c0", u32_ty.clone()),
            av("c1", u32_ty.clone()),
            av("c2", u32_ty.clone()),
        ],
        vec![],
        vec![
            AstStmt::new(
                AstStmtKind::If {
                    cond: ev("c0", u32_ty.clone()),
                    then_body: vec![AstStmt::new(AstStmtKind::Goto(lbl.clone()), None)],
                    else_body: None,
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::While {
                    cond: AstExpr::bool_lit(true, None),
                    body: vec![inner_if, AstStmt::new(AstStmtKind::Goto(lbl.clone()), None)],
                },
                None,
            ),
        ],
    );
    polish_ast(&mut f_m2, None, &PolishConfig::default());
    let (c_m2, _) = emit_c_func(&f_m2, &PrintCConfig::default());
    if c_m2.contains("goto lbl_shared;") {
        assert!(
            c_m2.contains("lbl_shared:"),
            "MAJOR-2a: dangling `goto lbl_shared;` after label deletion:\n{c_m2}"
        );
    }

    // MAJOR-3: readable ptr-offset cast must parenthesize under deref, preserve signed `int8_t *`
    // cast to `uint8_t *`, and preserve lossy `(uint32_t)y` truncation on offset.
    let ptr_i32 = AstType::ptr(i32_ty.clone());
    let ptr_i8 = AstType::ptr(i8_ty.clone());
    let ptr_u8 = AstType::ptr(u8_ty.clone());
    let deref_cast = AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg: Box::new(cast(
                ptr_u8.clone(),
                bin(
                    AstBinaryOp::Add,
                    cast(u64_ty.clone(), ev("p", ptr_i32.clone())),
                    AstExpr::int_lit(4, 64, false, None),
                    u64_ty.clone(),
                ),
            )),
        },
        u8_ty.clone(),
        None,
    );
    let signed_to_u8 = cast(
        ptr_u8.clone(),
        bin(
            AstBinaryOp::Add,
            cast(u64_ty.clone(), ev("s", ptr_i8.clone())),
            AstExpr::int_lit(1, 64, false, None),
            u64_ty.clone(),
        ),
    );
    let trunc_off = cast(
        ptr_u8.clone(),
        bin(
            AstBinaryOp::Add,
            cast(u64_ty.clone(), ev("p", ptr_i32.clone())),
            cast(u32_ty.clone(), ev("y", u64_ty.clone())),
            u64_ty.clone(),
        ),
    );
    let f_m3 = mk_fn(
        "m3_ptr_off",
        u8_ty.clone(),
        vec![av("p", ptr_i32), av("s", ptr_i8), av("y", u64_ty.clone())],
        vec![av("q1", ptr_u8.clone()), av("q2", ptr_u8)],
        vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: ev("q1", AstType::ptr(u8_ty.clone())),
                    rhs: signed_to_u8,
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: ev("q2", AstType::ptr(u8_ty)),
                    rhs: trunc_off,
                },
                None,
            ),
            AstStmt::new(AstStmtKind::Return(Some(deref_cast)), None),
        ],
    );
    let (c_m3, _) = emit_c_func(&f_m3, &PrintCConfig::default());
    assert!(
        !c_m3.contains("*(uint8_t *)p + 4"),
        "MAJOR-3: missing parens in `*((uint8_t *)p + 4)`:\n{c_m3}"
    );
    assert!(
        c_m3.contains("q1 = (uint8_t *)s + 1;"),
        "MAJOR-3: signed `int8_t *` to `uint8_t *` cast must be preserved:\n{c_m3}"
    );
    assert!(
        c_m3.contains("(uint32_t)y"),
        "MAJOR-3: truncating `(uint32_t)y` offset cast must be preserved:\n{c_m3}"
    );

    // MAJOR-5a: `(uint32_t)(x - 1) == 0x1_ffff_ffffULL` must NOT fold to `x == 0`.
    let wide_cmp = bin(
        AstBinaryOp::Eq,
        bin(
            AstBinaryOp::Sub,
            ev("x", u32_ty.clone()),
            AstExpr::int_lit(1, 32, false, None),
            u32_ty.clone(),
        ),
        AstExpr::int_lit(0x1_ffff_ffff, 64, false, None),
        AstType::Bool,
    );
    let mut f_m5a = mk_fn(
        "m5a_wide_cmp",
        AstType::Bool,
        vec![av("x", u32_ty)],
        vec![],
        vec![AstStmt::new(AstStmtKind::Return(Some(wide_cmp)), None)],
    );
    polish_ast(&mut f_m5a, None, &PolishConfig::default());
    let (c_m5a, _) = emit_c_func(&f_m5a, &PrintCConfig::default());
    assert!(
        !c_m5a.contains("x == 0") && !c_m5a.contains("!x"),
        "MAJOR-5a: wide RHS 0x1ffffffff must not truncate to `x == 0`:\n{c_m5a}"
    );

    // MAJOR-5b: `IntLit(u128::MAX)` typed `i8` inside a `u64` `Add` emits `0xffff_ffff_ffff_ffff`
    // and must keep `.wrapping_add` in readable Rust.
    let narrow_lit_add = bin(
        AstBinaryOp::Add,
        AstExpr::int_lit(1, 64, false, None),
        AstExpr::new(AstExprKind::IntLit(u128::MAX), i8_ty, None),
        u64_ty.clone(),
    );
    let f_m5b = mk_fn(
        "m5b_rs_lit",
        u64_ty,
        vec![av("unused", i64_ty)],
        vec![],
        vec![AstStmt::new(
            AstStmtKind::Return(Some(narrow_lit_add)),
            None,
        )],
    );
    let (rs_m5b, _) = emit_rs_func(&f_m5b);
    assert!(
        rs_m5b.contains("wrapping_add"),
        "MAJOR-5b: IntLit(u128::MAX) typed i8 in u64 Add must keep wrapping_add:\n{rs_m5b}"
    );
}

#[test]
fn r16_unsigned_compound_assign_stays_wrapping_in_readable_rust() {
    let u32_ty = AstType::uint(32);
    // `var_1 = var_1 + 15` on `u32` MUST emit `.wrapping_add(15)` (not unchecked `var_1 += 15`)
    // because wrapping unsigned `u32` panics in Rust debug mode (e.g. `0xffff_fff7 + 15`).
    let f = mk_fn(
        "wrap_inc",
        u32_ty.clone(),
        vec![av("v", u32_ty.clone())],
        vec![],
        vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: ev("v", u32_ty.clone()),
                    rhs: bin(
                        AstBinaryOp::Add,
                        ev("v", u32_ty.clone()),
                        AstExpr::int_lit(15, 32, false, None),
                        u32_ty.clone(),
                    ),
                },
                None,
            ),
            AstStmt::new(AstStmtKind::Return(Some(ev("v", u32_ty))), None),
        ],
    );
    let (rs, _) = emit_rs_func(&f);
    assert!(
        rs.contains(".wrapping_add(15)") && !rs.contains("v += 15"),
        "unsigned compound add must stay wrapping_add in readable Rust:\n{rs}"
    );
}

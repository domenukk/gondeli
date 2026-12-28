//! Gate R regression tests for three silent semantic miscompilations in `gndli-decomp`:
//! 1. `strip_goto::slice_has_unscoped_bc` ignoring `Continue` inside `Switch` (both
//!    `wrap_backward_goto_loops` and `collect_small_exit_blocks`).
//! 2. `ast_readability::flatten_early_returns` and `ast_simplify::clean_dead_stmts` dropping
//!    narrowing/sign/bool conversions on `lhs` when folding `r = x; return r;` / early returns.
//! 3. `rust_goto_lower::lower_single_structured` omitting the `'sw_{depth}` labeled-block wrap
//!    on a `Switch` `default` arm containing an interior `break;`.

use gndli_core::{Address, AddressSpaceId};
use gndli_decomp::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstSwitchArm, AstType,
    AstUnaryOp, AstVar, PolishConfig, PrintCConfig, emit_c_func, emit_rs_func, polish_ast,
};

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

fn var(name: &str, ty: AstType) -> AstExpr {
    AstExpr::var(
        name.to_string(),
        ty,
        Some(Address::new(AddressSpaceId(0), 0x1000)),
    )
}

fn av(name: &str, ty: AstType) -> AstVar {
    AstVar {
        name: name.to_string(),
        ty,
        type_id: None,
        stack_offset: None,
    }
}

fn add_one(name: &str, ty: AstType) -> AstStmt {
    AstStmt::new(
        AstStmtKind::Assign {
            lhs: var(name, ty.clone()),
            rhs: AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Add,
                    lhs: Box::new(var(name, ty.clone())),
                    rhs: Box::new(AstExpr::int_lit(
                        1,
                        ty.bit_width(),
                        matches!(ty, AstType::Int { signed: true, .. }),
                        None,
                    )),
                },
                ty,
                None,
            ),
        },
        None,
    )
}

fn lt_expr(lhs: AstExpr, rhs: AstExpr) -> AstExpr {
    AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Lt,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        },
        AstType::Bool,
        None,
    )
}

fn switch_with_continue(selector: &str) -> AstStmt {
    AstStmt::new(
        AstStmtKind::Switch {
            selector: var(selector, AstType::uint(32)),
            arms: vec![AstSwitchArm {
                values: vec![1],
                body: vec![AstStmt::new(AstStmtKind::Continue, None)],
                falls_through: false,
            }],
            default: Some(vec![AstStmt::new(AstStmtKind::Break, None)]),
        },
        None,
    )
}

fn call_side_effect(callee: &str, arg: AstExpr) -> AstStmt {
    AstStmt::new(
        AstStmtKind::Expr(AstExpr::new(
            AstExprKind::Call {
                callee: Box::new(AstExpr::new(
                    AstExprKind::Global {
                        name: callee.to_string(),
                        addr: Address::new(AddressSpaceId(0), 0x2000),
                    },
                    AstType::Void,
                    None,
                )),
                args: vec![arg],
                target_addr: Some(Address::new(AddressSpaceId(0), 0x2000)),
            },
            AstType::Void,
            None,
        )),
        None,
    )
}

#[test]
fn strip_goto_does_not_wrap_backward_loop_with_switch_continue() {
    let u32_ty = AstType::uint(32);
    let body = vec![
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: var("sum", u32_ty.clone()),
                rhs: AstExpr::int_lit(0, 32, false, None),
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::For {
                init: Some(Box::new(AstStmt::new(
                    AstStmtKind::Assign {
                        lhs: var("i", u32_ty.clone()),
                        rhs: AstExpr::int_lit(0, 32, false, None),
                    },
                    None,
                ))),
                cond: Some(lt_expr(var("i", u32_ty.clone()), var("n", u32_ty.clone()))),
                step: Some(Box::new(add_one("i", u32_ty.clone()))),
                body: vec![
                    AstStmt::new(AstStmtKind::Label("L_retry".to_string()), None),
                    add_one("sum", u32_ty.clone()),
                    switch_with_continue("mode"),
                    AstStmt::new(
                        AstStmtKind::If {
                            cond: lt_expr(
                                var("sum", u32_ty.clone()),
                                AstExpr::int_lit(3, 32, false, None),
                            ),
                            then_body: vec![AstStmt::new(
                                AstStmtKind::Goto("L_retry".to_string()),
                                None,
                            )],
                            else_body: None,
                        },
                        None,
                    ),
                ],
            },
            None,
        ),
        AstStmt::new(AstStmtKind::Return(Some(var("sum", u32_ty.clone()))), None),
    ];
    let mut f = mk_func(
        "repro_switch_continue",
        u32_ty.clone(),
        vec![av("n", u32_ty.clone()), av("mode", u32_ty.clone())],
        vec![av("i", u32_ty.clone()), av("sum", u32_ty)],
        body,
    );
    polish_ast(&mut f, None, &PolishConfig::default());
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(
        !c.contains("while (true)"),
        "wrap_backward_goto_loops hijacked outer continue inside switch:\n{c}"
    );
    assert!(
        c.contains("goto L_retry;"),
        "expected goto L_retry preserved when switch holds outer continue:\n{c}"
    );
}

#[test]
fn strip_goto_does_not_tail_dup_switch_continue_across_loop_scope() {
    let u32_ty = AstType::uint(32);
    // Keep a `return 0;` between the inner `while` and `L_tail` so `goto L_tail;` is not
    // converted to `break;`, forcing `collect_small_exit_blocks` to evaluate `L_tail`.
    let body = vec![
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: var("sum", u32_ty.clone()),
                rhs: AstExpr::int_lit(0, 32, false, None),
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::While {
                cond: lt_expr(var("sum", u32_ty.clone()), var("n", u32_ty.clone())),
                body: vec![
                    add_one("sum", u32_ty.clone()),
                    AstStmt::new(
                        AstStmtKind::While {
                            cond: var("flag", AstType::Bool),
                            body: vec![
                                call_side_effect("ping", var("sum", u32_ty.clone())),
                                AstStmt::new(
                                    AstStmtKind::If {
                                        cond: var("jump", AstType::Bool),
                                        then_body: vec![AstStmt::new(
                                            AstStmtKind::Goto("L_tail".to_string()),
                                            None,
                                        )],
                                        else_body: None,
                                    },
                                    None,
                                ),
                                AstStmt::new(AstStmtKind::Break, None),
                            ],
                        },
                        None,
                    ),
                    AstStmt::new(
                        AstStmtKind::Return(Some(AstExpr::int_lit(0, 32, false, None))),
                        None,
                    ),
                    AstStmt::new(AstStmtKind::Label("L_tail".to_string()), None),
                    switch_with_continue("mode"),
                    AstStmt::new(AstStmtKind::Return(Some(var("sum", u32_ty.clone()))), None),
                ],
            },
            None,
        ),
        AstStmt::new(AstStmtKind::Return(Some(var("sum", u32_ty.clone()))), None),
    ];
    let mut f = mk_func(
        "repro_tail_dup_switch_continue",
        u32_ty.clone(),
        vec![
            av("n", u32_ty.clone()),
            av("mode", u32_ty.clone()),
            av("flag", AstType::Bool),
            av("jump", AstType::Bool),
        ],
        vec![av("sum", u32_ty)],
        body,
    );
    polish_ast(&mut f, None, &PolishConfig::default());
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert_eq!(
        c.matches("switch (mode)").count(),
        1,
        "tail_duplicate_small_exits duplicated switch-containing-continue into inner loop:\n{c}"
    );
    assert!(
        c.contains("goto L_tail;"),
        "expected cross-scope goto L_tail preserved:\n{c}"
    );
}

#[test]
fn flatten_early_returns_preserves_narrow_sign_and_bool_lhs_type() {
    let u32_ty = AstType::uint(32);
    for (ret_ty, local_ty, param_ty, expected_cast) in [
        (
            u32_ty.clone(),
            AstType::uint(8),
            u32_ty.clone(),
            "(uint8_t)x",
        ),
        (
            u32_ty.clone(),
            AstType::sint(8),
            u32_ty.clone(),
            "(int8_t)x",
        ),
        (u32_ty.clone(), AstType::Bool, u32_ty.clone(), "(bool)x"),
        (
            AstType::sint(64),
            u32_ty.clone(),
            AstType::sint(32),
            "(uint32_t)x",
        ),
    ] {
        // Two non-pure statements in `then_body` keep `then_body.len() >= 2` so
        // `flatten_early_returns` fires on `else { r = x; }`.
        let body = vec![
            AstStmt::new(
                AstStmtKind::If {
                    cond: var("c", AstType::Bool),
                    then_body: vec![
                        call_side_effect("ping", var("x", param_ty.clone())),
                        AstStmt::new(
                            AstStmtKind::Assign {
                                lhs: var("r", local_ty.clone()),
                                rhs: AstExpr::int_lit(1, 32, false, None),
                            },
                            None,
                        ),
                    ],
                    else_body: Some(vec![AstStmt::new(
                        AstStmtKind::Assign {
                            lhs: var("r", local_ty.clone()),
                            rhs: var("x", param_ty.clone()),
                        },
                        None,
                    )]),
                },
                None,
            ),
            AstStmt::new(AstStmtKind::Return(Some(var("r", local_ty.clone()))), None),
        ];
        let mut f = mk_func(
            "repro_flatten_ret",
            ret_ty,
            vec![av("c", AstType::Bool), av("x", param_ty)],
            vec![av("r", local_ty)],
            body,
        );
        polish_ast(&mut f, None, &PolishConfig::default());
        let (c, _) = emit_c_func(&f, &PrintCConfig::default());
        assert!(
            c.contains(&format!("return {expected_cast};")),
            "flatten_early_returns dropped lhs conversion ({expected_cast}):\n{c}"
        );
        assert!(
            !c.contains("return x;"),
            "flatten_early_returns emitted bare `return x;` instead of {expected_cast}:\n{c}"
        );
    }
}

#[test]
fn eliminate_ret_copy_preserves_narrow_sign_and_bool_lhs_type() {
    for (ret_ty, local_ty, param_ty, expected_cast) in [
        (
            AstType::uint(32),
            AstType::uint(8),
            AstType::uint(32),
            "(uint8_t)x",
        ),
        (
            AstType::uint(32),
            AstType::sint(8),
            AstType::uint(32),
            "(int8_t)x",
        ),
        (
            AstType::uint(32),
            AstType::Bool,
            AstType::uint(32),
            "(bool)x",
        ),
        (
            AstType::sint(64),
            AstType::uint(32),
            AstType::sint(32),
            "(uint32_t)x",
        ),
    ] {
        let body = vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: var("r", local_ty.clone()),
                    rhs: var("x", param_ty.clone()),
                },
                None,
            ),
            AstStmt::new(AstStmtKind::Return(Some(var("r", local_ty.clone()))), None),
        ];
        let mut f = mk_func(
            "repro_ret_copy",
            ret_ty,
            vec![av("x", param_ty)],
            vec![av("r", local_ty)],
            body,
        );
        polish_ast(&mut f, None, &PolishConfig::default());
        let (c, _) = emit_c_func(&f, &PrintCConfig::default());
        assert!(
            c.contains(&format!("return {expected_cast};")),
            "clean_dead_stmts dropped lhs conversion ({expected_cast}):\n{c}"
        );
    }
}

#[test]
fn rust_goto_lower_wraps_switch_default_with_interior_break() {
    let i32_ty = AstType::sint(32);
    let body = vec![
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: var("i", i32_ty.clone()),
                rhs: AstExpr::int_lit(0, 32, true, None),
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: var("sum", i32_ty.clone()),
                rhs: AstExpr::int_lit(0, 32, true, None),
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::While {
                cond: lt_expr(var("i", i32_ty.clone()), var("n", i32_ty.clone())),
                body: vec![
                    AstStmt::new(
                        AstStmtKind::Switch {
                            selector: var("mode", i32_ty.clone()),
                            arms: vec![AstSwitchArm {
                                values: vec![1],
                                body: vec![
                                    AstStmt::new(
                                        AstStmtKind::If {
                                            cond: var("skip", AstType::Bool),
                                            then_body: vec![AstStmt::new(
                                                AstStmtKind::Goto("L_done".to_string()),
                                                None,
                                            )],
                                            else_body: None,
                                        },
                                        None,
                                    ),
                                    AstStmt::new(
                                        AstStmtKind::Assign {
                                            lhs: var("sum", i32_ty.clone()),
                                            rhs: AstExpr::int_lit(10, 32, true, None),
                                        },
                                        None,
                                    ),
                                    AstStmt::new(AstStmtKind::Label("L_done".to_string()), None),
                                    AstStmt::new(AstStmtKind::Break, None),
                                ],
                                falls_through: false,
                            }],
                            default: Some(vec![
                                AstStmt::new(
                                    AstStmtKind::If {
                                        cond: var("flag", AstType::Bool),
                                        then_body: vec![AstStmt::new(AstStmtKind::Break, None)],
                                        else_body: None,
                                    },
                                    None,
                                ),
                                AstStmt::new(
                                    AstStmtKind::Assign {
                                        lhs: var("sum", i32_ty.clone()),
                                        rhs: AstExpr::int_lit(20, 32, true, None),
                                    },
                                    None,
                                ),
                                AstStmt::new(AstStmtKind::Break, None),
                            ]),
                        },
                        None,
                    ),
                    add_one("i", i32_ty.clone()),
                ],
            },
            None,
        ),
        AstStmt::new(AstStmtKind::Return(Some(var("sum", i32_ty.clone()))), None),
    ];
    let f = mk_func(
        "repro_default_break",
        i32_ty.clone(),
        vec![
            av("n", i32_ty.clone()),
            av("mode", i32_ty.clone()),
            av("skip", AstType::Bool),
            av("flag", AstType::Bool),
        ],
        vec![av("i", i32_ty.clone()), av("sum", i32_ty)],
        body,
    );
    let (rs, _) = emit_rs_func(&f);
    assert!(
        rs.contains("_ =>") && rs.contains("'sw_"),
        "expected labeled 'sw_ block wrapping default arm interior break:\n{rs}"
    );
    assert!(
        !rs.contains("break;"),
        "bare `break;` inside match default arm escapes enclosing while loop:\n{rs}"
    );
}

/// Gate R: `replace_var_in_stmt_shallow` must not short-circuit `rhs` substitution when a
/// non-`Var` `Assign` LHS (`*ptr`, `arr[i]`) also mentions the propagated parameter alias.
#[test]
fn propagate_param_alias_rewrites_both_lhs_and_rhs() {
    let u8_ty = AstType::uint(8);
    let u32_ty = AstType::uint(32);
    let u64_ty = AstType::uint(64);
    let u8_ptr = AstType::Ptr {
        pointee: Box::new(u8_ty.clone()),
        is_const: false,
    };
    let u32_ptr = AstType::Ptr {
        pointee: Box::new(u32_ty.clone()),
        is_const: false,
    };
    let deref_at = |base_name: &str, idx_name: &str| {
        let base_u64 = AstExpr::new(
            AstExprKind::Cast {
                target: u64_ty.clone(),
                expr: Box::new(var(base_name, u8_ptr.clone())),
            },
            u64_ty.clone(),
            None,
        );
        let addr = AstExpr::new(
            AstExprKind::Binary {
                op: AstBinaryOp::Add,
                lhs: Box::new(base_u64),
                rhs: Box::new(var(idx_name, u8_ty.clone())),
            },
            u64_ty.clone(),
            None,
        );
        let ptr = AstExpr::new(
            AstExprKind::Cast {
                target: u32_ptr.clone(),
                expr: Box::new(addr),
            },
            u32_ptr.clone(),
            None,
        );
        AstExpr::new(
            AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                arg: Box::new(ptr),
            },
            u32_ty.clone(),
            None,
        )
    };
    let body = vec![
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: var("var_4", u8_ty.clone()),
                rhs: var("plen", u8_ty.clone()),
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: deref_at("out", "var_4"),
                rhs: deref_at("payload", "var_4"),
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: AstExpr::new(
                    AstExprKind::Index {
                        base: Box::new(var("out", u8_ptr.clone())),
                        index: Box::new(var("var_4", u8_ty.clone())),
                    },
                    u8_ty.clone(),
                    None,
                ),
                rhs: AstExpr::new(
                    AstExprKind::Index {
                        base: Box::new(var("payload", u8_ptr.clone())),
                        index: Box::new(var("var_4", u8_ty.clone())),
                    },
                    u8_ty.clone(),
                    None,
                ),
            },
            None,
        ),
    ];
    let mut f = mk_func(
        "repro_alias",
        AstType::Void,
        vec![
            av("out", u8_ptr.clone()),
            av("payload", u8_ptr),
            av("plen", u8_ty.clone()),
        ],
        vec![av("var_4", u8_ty)],
        body,
    );
    polish_ast(&mut f, None, &PolishConfig::default());
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(
        !c.contains("var_"),
        "expected alias local substituted on both LHS and RHS in C:\n{c}"
    );
    assert!(
        c.matches("plen").count() >= 5,
        "expected `plen` param plus all 4 LHS/RHS occurrences in C:\n{c}"
    );
    let (rs, _) = emit_rs_func(&f);
    assert!(
        !rs.contains("var_"),
        "expected alias local substituted on both LHS and RHS in Rust:\n{rs}"
    );
    assert!(
        rs.matches("plen").count() >= 5,
        "expected `plen` param plus all 4 LHS/RHS occurrences in Rust:\n{rs}"
    );
}

fn call_expr(name: &str, args: Vec<AstExpr>, ret_ty: AstType) -> AstExpr {
    AstExpr::new(
        AstExprKind::Call {
            callee: Box::new(AstExpr::new(
                AstExprKind::Global {
                    name: name.to_string(),
                    addr: Address::new(AddressSpaceId(0), 0x2000),
                },
                AstType::ptr(AstType::Void),
                None,
            )),
            args,
            target_addr: Some(Address::new(AddressSpaceId(0), 0x2000)),
        },
        ret_ty,
        None,
    )
}

fn global_expr(name: &str, offset: u64, ty: AstType) -> AstExpr {
    AstExpr::new(
        AstExprKind::Global {
            name: name.to_string(),
            addr: Address::new(AddressSpaceId(0), offset),
        },
        ty,
        None,
    )
}

fn addr_of(name: &str, ty: AstType) -> AstExpr {
    AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg: Box::new(var(name, ty.clone())),
        },
        AstType::ptr(ty),
        None,
    )
}

/// Gate R: `prop_stmts` must preserve signedness when propagating a same-width copy
/// (`int32_t s = u; if (s < 0)` must not become dead unsigned `if (u < 0)`).
#[test]
fn prop_stmts_preserves_signedness_cast_in_c_and_rust() {
    let u32_ty = AstType::uint(32);
    let i32_ty = AstType::sint(32);
    let body = vec![
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: var("s", i32_ty.clone()),
                rhs: var("u", u32_ty.clone()),
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::If {
                cond: lt_expr(
                    var("s", i32_ty.clone()),
                    AstExpr::int_lit(0, 32, true, None),
                ),
                then_body: vec![AstStmt::new(
                    AstStmtKind::Return(Some(AstExpr::int_lit(1, 32, true, None))),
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
    ];
    let mut f = mk_func(
        "check_sign",
        i32_ty.clone(),
        vec![av("u", u32_ty)],
        vec![av("s", i32_ty)],
        body,
    );
    polish_ast(&mut f, None, &PolishConfig::default());
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(
        !c.contains("if (u < 0)"),
        "signedness cast dropped in C11:\n{c}"
    );
    assert!(
        c.contains("int32_t"),
        "expected signed cast/local preserved in C11:\n{c}"
    );
    let (rs, _) = emit_rs_func(&f);
    assert!(
        !rs.contains("if u < 0"),
        "signedness cast dropped in Rust:\n{rs}"
    );
    assert!(
        rs.contains("as i32") || rs.contains("i32"),
        "expected signed cast/local preserved in Rust:\n{rs}"
    );
}

/// Gate R: `prop_stmts` must not hoist reads of globals or address-taken locals past calls.
#[test]
fn prop_stmts_does_not_hoist_global_or_addr_taken_across_call() {
    let u32_ty = AstType::uint(32);

    // Case A: global read.
    let body_g = vec![
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: var("tmp", u32_ty.clone()),
                rhs: global_expr("g_counter", 0x4000, u32_ty.clone()),
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::Expr(call_expr("mutate_global", vec![], AstType::Void)),
            None,
        ),
        AstStmt::new(AstStmtKind::Return(Some(var("tmp", u32_ty.clone()))), None),
    ];
    let mut fg = mk_func(
        "read_before_global_mut",
        u32_ty.clone(),
        vec![],
        vec![av("tmp", u32_ty.clone())],
        body_g,
    );
    polish_ast(&mut fg, None, &PolishConfig::default());
    let (cg, _) = emit_c_func(&fg, &PrintCConfig::default());
    let (rg, _) = emit_rs_func(&fg);
    let g_pos_c = cg.find("g_counter").expect("g_counter in C");
    let m_pos_c = cg.find("mutate_global").expect("mutate_global in C");
    assert!(
        g_pos_c < m_pos_c,
        "global read hoisted past call in C:\n{cg}"
    );
    let g_pos_r = rg.find("g_counter").expect("g_counter in Rust");
    let m_pos_r = rg.find("mutate_global").expect("mutate_global in Rust");
    assert!(
        g_pos_r < m_pos_r,
        "global read hoisted past call in Rust:\n{rg}"
    );

    // Case B: address-taken local read.
    let body_a = vec![
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: var("x", u32_ty.clone()),
                rhs: AstExpr::int_lit(1, 32, false, None),
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: var("tmp", u32_ty.clone()),
                rhs: var("x", u32_ty.clone()),
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::Expr(call_expr(
                "mutate_ptr",
                vec![addr_of("x", u32_ty.clone())],
                AstType::Void,
            )),
            None,
        ),
        AstStmt::new(AstStmtKind::Return(Some(var("tmp", u32_ty.clone()))), None),
    ];
    let mut fa = mk_func(
        "read_before_addr_mut",
        u32_ty.clone(),
        vec![],
        vec![av("x", u32_ty.clone()), av("tmp", u32_ty)],
        body_a,
    );
    polish_ast(&mut fa, None, &PolishConfig::default());
    let (ca, _) = emit_c_func(&fa, &PrintCConfig::default());
    let (ra, _) = emit_rs_func(&fa);
    assert!(
        ca.contains("return var_2;") || ca.contains("return tmp;"),
        "addr-taken read hoisted past mutate_ptr in C:\n{ca}"
    );
    assert!(
        ra.contains("return var_2;") || ra.contains("return tmp;"),
        "addr-taken read hoisted past mutate_ptr in Rust:\n{ra}"
    );
}

/// Gate R: `clean_dead_stmts` must not drop `x = 1;` when `x` is address-taken and overwritten
/// by a call or dereference that may observe `x` through an alias.
#[test]
fn clean_dead_stmts_keeps_addr_taken_and_impure_overwrite() {
    let u32_ty = AstType::uint(32);
    let u32_ptr = AstType::ptr(u32_ty.clone());
    let body = vec![
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: var("p", u32_ptr.clone()),
                rhs: addr_of("x", u32_ty.clone()),
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::Expr(call_expr(
                "save_ptr",
                vec![var("p", u32_ptr.clone())],
                AstType::Void,
            )),
            None,
        ),
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: var("x", u32_ty.clone()),
                rhs: AstExpr::int_lit(7, 32, false, None),
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: var("x", u32_ty.clone()),
                rhs: call_expr("read_saved_ptr", vec![], u32_ty.clone()),
            },
            None,
        ),
        AstStmt::new(AstStmtKind::Return(Some(var("x", u32_ty.clone()))), None),
    ];
    let mut f = mk_func(
        "overwrite_addr_taken",
        u32_ty.clone(),
        vec![],
        vec![av("x", u32_ty), av("p", u32_ptr)],
        body,
    );
    polish_ast(&mut f, None, &PolishConfig::default());
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    let (rs, _) = emit_rs_func(&f);
    assert!(
        c.contains("= 7"),
        "dropped observed store `x = 7` in C:\n{c}"
    );
    assert!(
        rs.contains("= 7"),
        "dropped observed store `x = 7` in Rust:\n{rs}"
    );
}

/// Gate R: `fuse_adjacent_ifs` must not merge consecutive `if`s whose condition reads a global
/// or a local whose address was taken in an enclosing scope when the first body may mutate memory.
#[test]
fn fuse_adjacent_ifs_respects_global_and_outer_addr_taken() {
    let i32_ty = AstType::sint(32);
    let u32_ty = AstType::uint(32);
    let u32_ptr = AstType::ptr(u32_ty.clone());

    // Case A: global condition.
    let body_g = vec![
        AstStmt::new(
            AstStmtKind::If {
                cond: global_expr("g_flag", 0x4004, AstType::Bool),
                then_body: vec![AstStmt::new(
                    AstStmtKind::Expr(call_expr("mutate_global", vec![], AstType::Void)),
                    None,
                )],
                else_body: None,
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::If {
                cond: global_expr("g_flag", 0x4004, AstType::Bool),
                then_body: vec![AstStmt::new(
                    AstStmtKind::Expr(call_expr("on_still_set", vec![], AstType::Void)),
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
    ];
    let mut fg = mk_func("fuse_global", i32_ty.clone(), vec![], vec![], body_g);
    polish_ast(&mut fg, None, &PolishConfig::default());
    let (cg, _) = emit_c_func(&fg, &PrintCConfig::default());
    assert!(
        cg.matches("if (").count() >= 2,
        "fused adjacent global `if`s across call in C:\n{cg}"
    );

    // Case B: address taken in outer scope, adjacent `if`s nested inside `if (flag)`.
    let body_o = vec![
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: var("p", u32_ptr.clone()),
                rhs: addr_of("x", u32_ty.clone()),
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: var("x", u32_ty.clone()),
                rhs: AstExpr::int_lit(1, 32, false, None),
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::If {
                cond: var("flag", AstType::Bool),
                then_body: vec![
                    AstStmt::new(
                        AstStmtKind::If {
                            cond: AstExpr::new(
                                AstExprKind::Binary {
                                    op: AstBinaryOp::Ne,
                                    lhs: Box::new(var("x", u32_ty.clone())),
                                    rhs: Box::new(AstExpr::int_lit(0, 32, false, None)),
                                },
                                AstType::Bool,
                                None,
                            ),
                            then_body: vec![AstStmt::new(
                                AstStmtKind::Assign {
                                    lhs: AstExpr::new(
                                        AstExprKind::Unary {
                                            op: AstUnaryOp::Deref,
                                            arg: Box::new(var("p", u32_ptr.clone())),
                                        },
                                        u32_ty.clone(),
                                        None,
                                    ),
                                    rhs: AstExpr::int_lit(0, 32, false, None),
                                },
                                None,
                            )],
                            else_body: None,
                        },
                        None,
                    ),
                    AstStmt::new(
                        AstStmtKind::If {
                            cond: AstExpr::new(
                                AstExprKind::Binary {
                                    op: AstBinaryOp::Ne,
                                    lhs: Box::new(var("x", u32_ty.clone())),
                                    rhs: Box::new(AstExpr::int_lit(0, 32, false, None)),
                                },
                                AstType::Bool,
                                None,
                            ),
                            then_body: vec![AstStmt::new(
                                AstStmtKind::Expr(call_expr("on_still_set", vec![], AstType::Void)),
                                None,
                            )],
                            else_body: None,
                        },
                        None,
                    ),
                ],
                else_body: None,
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::Return(Some(AstExpr::int_lit(0, 32, true, None))),
            None,
        ),
    ];
    let mut fo = mk_func(
        "fuse_outer_addr_taken",
        i32_ty,
        vec![av("flag", AstType::Bool)],
        vec![av("x", u32_ty), av("p", u32_ptr)],
        body_o,
    );
    polish_ast(&mut fo, None, &PolishConfig::default());
    let (co, _) = emit_c_func(&fo, &PrintCConfig::default());
    assert!(
        co.matches("if (").count() >= 3,
        "fused nested adjacent `if`s on outer addr-taken var in C:\n{co}"
    );
}

#[test]
fn split_leading_do_while_preserves_switch_continue_and_eager_bool_rhs() {
    let i32_ty = AstType::sint(32);
    let u8_ty = AstType::uint(8);
    // 1. Switch arm `continue;` targets the outer loop; `split_leading_do_while` must NOT wrap
    //    the switch into an inner `do { ... } while (gc);` that hijacks `continue;`.
    let body_sw = vec![AstStmt::new(
        AstStmtKind::While {
            cond: AstExpr::bool_lit(true, None),
            body: vec![
                AstStmt::new(
                    AstStmtKind::Switch {
                        selector: var("x", i32_ty.clone()),
                        arms: vec![gndli_decomp::ast::AstSwitchArm {
                            values: vec![1],
                            body: vec![
                                AstStmt::new(
                                    AstStmtKind::Assign {
                                        lhs: var("x", i32_ty.clone()),
                                        rhs: AstExpr::int_lit(2, 32, true, None),
                                    },
                                    None,
                                ),
                                AstStmt::new(AstStmtKind::Continue, None),
                            ],
                            falls_through: false,
                        }],
                        default: None,
                    },
                    None,
                ),
                AstStmt::new(
                    AstStmtKind::If {
                        cond: AstExpr::new(
                            AstExprKind::Binary {
                                op: AstBinaryOp::Ne,
                                lhs: Box::new(var("gc", i32_ty.clone())),
                                rhs: Box::new(AstExpr::int_lit(0, 32, true, None)),
                            },
                            AstType::Bool,
                            None,
                        ),
                        then_body: vec![AstStmt::new(AstStmtKind::Continue, None)],
                        else_body: None,
                    },
                    None,
                ),
                AstStmt::new(AstStmtKind::Return(Some(var("x", i32_ty.clone()))), None),
            ],
        },
        None,
    )];
    let mut f_sw = mk_func(
        "switch_continue_outer",
        i32_ty.clone(),
        vec![av("x", i32_ty.clone()), av("gc", i32_ty.clone())],
        vec![],
        body_sw,
    );
    polish_ast(&mut f_sw, None, &PolishConfig::default());
    let (c_sw, _) = emit_c_func(&f_sw, &PrintCConfig::default());
    let (r_sw, _) = emit_rs_func(&f_sw);
    assert!(
        !c_sw.contains("do {"),
        "split_leading_do_while hijacked switch `continue` in C:\n{c_sw}"
    );
    assert!(
        r_sw.matches("loop {").count() == 1,
        "split_leading_do_while hijacked switch `continue` in Rust:\n{r_sw}"
    );

    // 2. Eager `((uint8_t)a & (uint8_t)(bump() != 0)) == 1` (and `|`) must NOT become
    //    short-circuiting `&&` / `||` when the RHS is impure.
    let i32_ptr = AstType::ptr(i32_ty.clone());
    for (bop, bad_op) in [(AstBinaryOp::BitAnd, "&&"), (AstBinaryOp::BitOr, "||")] {
        let lhs_cmp = AstExpr::new(
            AstExprKind::Binary {
                op: AstBinaryOp::Ne,
                lhs: Box::new(var("a", i32_ty.clone())),
                rhs: Box::new(AstExpr::int_lit(0, 32, true, None)),
            },
            AstType::Bool,
            None,
        );
        let lhs_b = AstExpr::new(
            AstExprKind::Cast {
                target: u8_ty.clone(),
                expr: Box::new(lhs_cmp),
            },
            u8_ty.clone(),
            None,
        );
        let impure_cmp = AstExpr::new(
            AstExprKind::Binary {
                op: AstBinaryOp::Ne,
                lhs: Box::new(AstExpr::new(
                    AstExprKind::Unary {
                        op: AstUnaryOp::Deref,
                        arg: Box::new(var("p", i32_ptr.clone())),
                    },
                    i32_ty.clone(),
                    None,
                )),
                rhs: Box::new(AstExpr::int_lit(0, 32, true, None)),
            },
            AstType::Bool,
            None,
        );
        let rhs_b = AstExpr::new(
            AstExprKind::Cast {
                target: u8_ty.clone(),
                expr: Box::new(impure_cmp),
            },
            u8_ty.clone(),
            None,
        );
        let eager = AstExpr::new(
            AstExprKind::Binary {
                op: AstBinaryOp::Eq,
                lhs: Box::new(AstExpr::new(
                    AstExprKind::Binary {
                        op: bop,
                        lhs: Box::new(lhs_b),
                        rhs: Box::new(rhs_b),
                    },
                    u8_ty.clone(),
                    None,
                )),
                rhs: Box::new(AstExpr::int_lit(1, 8, false, None)),
            },
            AstType::Bool,
            None,
        );
        let mut f_eb = mk_func(
            "eager_bool_impure_rhs",
            i32_ty.clone(),
            vec![av("a", i32_ty.clone()), av("p", i32_ptr.clone())],
            vec![],
            vec![AstStmt::new(
                AstStmtKind::If {
                    cond: eager,
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Return(Some(AstExpr::int_lit(1, 32, true, None))),
                        None,
                    )],
                    else_body: Some(vec![AstStmt::new(
                        AstStmtKind::Return(Some(AstExpr::int_lit(0, 32, true, None))),
                        None,
                    )]),
                },
                None,
            )],
        );
        polish_ast(&mut f_eb, None, &PolishConfig::default());
        let (c_eb, _) = emit_c_func(&f_eb, &PrintCConfig::default());
        let (r_eb, _) = emit_rs_func(&f_eb);
        assert!(
            !c_eb.contains(bad_op),
            "Rule 3 turned impure eager `{bop:?}` into `{bad_op}` in C:\n{c_eb}"
        );
        assert!(
            !r_eb.contains(bad_op),
            "Rule 3 turned impure eager `{bop:?}` into `{bad_op}` in Rust:\n{r_eb}"
        );
    }
}

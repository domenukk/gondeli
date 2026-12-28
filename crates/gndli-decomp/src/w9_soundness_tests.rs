// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unit regression tests for Wave-9 ABI, display-type, Rust statement cleanup, and loop-bound
//! soundness invariants.

use gndli_core::{Address, ArchId, Endianness, ProgramDb};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp, AstVar,
    MAX_AST_DEPTH,
};
use crate::calls::AbiInfo;
use crate::print_c::{PrintCConfig, emit_c_func};
use crate::print_rs::{PrintRsOptions, emit_rs_func, emit_rs_func_with_opts};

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

fn db_with_ram(arch: ArchId) -> ProgramDb {
    ProgramDb::new(arch, Endianness::Little)
}

#[test]
fn w9_win64_abi_selection_and_callee_saved_registers() {
    assert!(AbiInfo::is_win64_conv_name("windows"));
    assert!(AbiInfo::is_win64_conv_name("win64"));
    assert!(AbiInfo::is_win64_conv_name("__fastcall"));
    assert!(AbiInfo::is_win64_conv_name("ms_abi"));
    assert!(!AbiInfo::is_win64_conv_name("sysv"));
    assert!(!AbiInfo::is_win64_conv_name("gcc"));

    let w64 = AbiInfo::builtin_for_arch_and_cc(ArchId::X86_64, 64, Some("win64"));
    assert_eq!(w64.int_arg_regs, vec!["RCX", "RDX", "R8", "R9"]);
    assert_eq!(w64.int_ret_regs, vec!["RAX"]);
    assert!(w64.is_unaffected_name("rdi"));
    assert!(w64.is_unaffected_name("rsi"));

    let sysv = AbiInfo::builtin_for_arch_and_cc(ArchId::X86_64, 64, Some("gcc"));
    assert_eq!(sysv.int_arg_regs[0], "RDI");
    assert_eq!(sysv.int_arg_regs[1], "RSI");
    assert!(!sysv.is_unaffected_name("rdi"));
}

#[test]
fn w9_retype_ptr_only_32bit_and_rejects_narrow_or_arith() {
    let db = db_with_ram(ArchId::Arm);
    let view = db.view();
    let arr_ty = AstType::Array {
        elem: Box::new(AstType::sint(32)),
        len: 8,
    };
    let end_expr = AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg: Box::new(AstExpr::new(
                AstExprKind::Index {
                    base: Box::new(v("data", arr_ty.clone())),
                    index: Box::new(lit(8, 32, false)),
                },
                AstType::sint(32),
                None,
            )),
        },
        AstType::ptr(AstType::sint(32)),
        None,
    );
    let mut func = mk_fn(
        vec![vd("cur", AstType::ptr(AstType::sint(32)))],
        vec![
            vd("data", arr_ty),
            vd("end_p", AstType::uint(32)),
            vd("bad_arith", AstType::uint(32)),
        ],
        AstType::sint(32),
        vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("end_p", AstType::uint(32)),
                    rhs: cast(AstType::uint(32), end_expr.clone()),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("bad_arith", AstType::uint(32)),
                    rhs: cast(AstType::uint(32), end_expr),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::If {
                    cond: bin(
                        AstBinaryOp::Eq,
                        cast(AstType::uint(32), v("cur", AstType::ptr(AstType::sint(32)))),
                        v("end_p", AstType::uint(32)),
                        AstType::Bool,
                    ),
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Return(Some(lit(1, 32, true))),
                        None,
                    )],
                    else_body: None,
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Return(Some(cast(
                    AstType::sint(32),
                    bin(
                        AstBinaryOp::BitXor,
                        v("bad_arith", AstType::uint(32)),
                        lit(7, 32, false),
                        AstType::uint(32),
                    ),
                ))),
                None,
            ),
        ],
    );
    crate::display_type_opt::retype_ptr_only_int_locals(&mut func, &view);
    let end_local = func
        .locals
        .iter()
        .find(|l| l.name == "end_p")
        .expect("end_p");
    let bad_local = func
        .locals
        .iter()
        .find(|l| l.name == "bad_arith")
        .expect("bad_arith");
    assert_eq!(end_local.ty, AstType::ptr(AstType::sint(32)));
    assert_eq!(bad_local.ty, AstType::uint(32));

    // On 64-bit, a narrowing `(uint32_t)p` must NOT be peeled to treat the local as a pointer.
    let db64 = db_with_ram(ArchId::X86_64);
    let mut f64 = mk_fn(
        vec![vd("p", AstType::ptr(AstType::uint(8)))],
        vec![vd("trunc_p", AstType::uint(64))],
        AstType::Void,
        vec![AstStmt::new(
            AstStmtKind::Assign {
                lhs: v("trunc_p", AstType::uint(64)),
                rhs: cast(
                    AstType::uint(64),
                    cast(AstType::uint(32), v("p", AstType::ptr(AstType::uint(8)))),
                ),
            },
            None,
        )],
    );
    crate::display_type_opt::retype_ptr_only_int_locals(&mut f64, &db64.view());
    assert_eq!(f64.locals[0].ty, AstType::uint(64));
}

#[test]
fn w9_bool_promotion_printf_narrow_and_mask_guards() {
    let printf_call = |fmt: &str, arg: AstExpr| {
        AstStmt::new(
            AstStmtKind::Expr(AstExpr::new(
                AstExprKind::Call {
                    callee: Box::new(AstExpr::new(
                        AstExprKind::Global {
                            name: "printf".to_string(),
                            addr: Address::new(gndli_core::DEFAULT_RAM_SPACE, 0x2000),
                        },
                        AstType::ptr(AstType::Void),
                        None,
                    )),
                    args: vec![
                        AstExpr::new(AstExprKind::StrLit(fmt.to_string()), AstType::c_str(), None),
                        arg,
                    ],
                    target_addr: None,
                },
                AstType::sint(32),
                None,
            )),
            None,
        )
    };
    let mut func = mk_fn(
        vec![
            vd("a", AstType::uint(32)),
            vd("b", AstType::uint(32)),
            vd("ptr_stale", AstType::ptr(AstType::uint(8))),
        ],
        vec![
            vd("flag_ok", AstType::uint(8)),
            vd("flag_bad", AstType::uint(8)),
            vd("u_ok", AstType::uint(64)),
            vd("u_wide", AstType::uint(64)),
            vd("u_pos", AstType::uint(64)),
        ],
        AstType::sint(32),
        vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("flag_ok", AstType::uint(8)),
                    rhs: cast(
                        AstType::uint(8),
                        bin(
                            AstBinaryOp::Lt,
                            v("a", AstType::uint(32)),
                            v("b", AstType::uint(32)),
                            AstType::Bool,
                        ),
                    ),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("flag_bad", AstType::uint(8)),
                    rhs: cast(
                        AstType::uint(8),
                        bin(
                            AstBinaryOp::Lt,
                            v("a", AstType::uint(32)),
                            v("b", AstType::uint(32)),
                            AstType::Bool,
                        ),
                    ),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("u_ok", AstType::uint(64)),
                    rhs: v("a", AstType::uint(32)),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("u_wide", AstType::uint(64)),
                    rhs: v("a", AstType::uint(32)),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("u_pos", AstType::uint(64)),
                    rhs: v("a", AstType::uint(32)),
                },
                None,
            ),
            printf_call("%08x", v("u_ok", AstType::uint(64))),
            printf_call("%016llx", v("u_wide", AstType::uint(64))),
            printf_call("%1$x", v("u_pos", AstType::uint(64))),
            AstStmt::new(
                AstStmtKind::If {
                    cond: v("flag_ok", AstType::uint(8)),
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Return(Some(cast(
                            AstType::sint(32),
                            v("flag_bad", AstType::uint(8)),
                        ))),
                        None,
                    )],
                    else_body: None,
                },
                None,
            ),
            // Stale `Var.ty == u32` on a declared pointer `ptr_stale` must keep its cast.
            AstStmt::new(
                AstStmtKind::If {
                    cond: bin(
                        AstBinaryOp::BitAnd,
                        cast(AstType::uint(8), v("ptr_stale", AstType::uint(32))),
                        lit(1, 32, false),
                        AstType::uint(32),
                    ),
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Return(Some(lit(2, 32, true))),
                        None,
                    )],
                    else_body: None,
                },
                None,
            ),
            AstStmt::new(AstStmtKind::Return(Some(lit(0, 32, true))), None),
        ],
    );
    crate::display_type_opt::refine_display_types(&mut func);
    let ty_of = |n: &str| {
        func.locals
            .iter()
            .find(|l| l.name == n)
            .expect(n)
            .ty
            .clone()
    };
    assert_eq!(ty_of("flag_ok"), AstType::Bool);
    assert_eq!(ty_of("flag_bad"), AstType::uint(8));
    assert_eq!(ty_of("u_ok"), AstType::uint(32));
    assert_eq!(ty_of("u_wide"), AstType::uint(64));
    assert_eq!(ty_of("u_pos"), AstType::uint(64));
    let (c_code, _) = emit_c_func(&func, &PrintCConfig::default());
    assert!(
        c_code.contains("(uint8_t)ptr_stale"),
        "stale ptr cast dropped: {c_code}"
    );
}

#[test]
fn w9_rust_stmt_opt_and_lockstep_loop_bounds_sound() {
    // 1. Dead tail after terminator, empty `if`, and terminating-`then` `else` flattening.
    let func = mk_fn(
        vec![vd("c", AstType::Bool)],
        vec![vd("x", AstType::uint(32))],
        AstType::uint(32),
        vec![AstStmt::new(
            AstStmtKind::If {
                cond: v("c", AstType::Bool),
                then_body: vec![
                    AstStmt::new(AstStmtKind::Return(Some(lit(1, 32, false))), None),
                    AstStmt::new(AstStmtKind::Return(Some(lit(9, 32, false))), None),
                ],
                else_body: Some(vec![AstStmt::new(
                    AstStmtKind::Return(Some(lit(2, 32, false))),
                    None,
                )]),
            },
            None,
        )],
    );
    let (rs, _) = emit_rs_func(&func);
    assert!(!rs.contains("return 9"), "dead tail kept: {rs}");
    assert!(!rs.contains("} else {"), "redundant else kept: {rs}");

    // 2. Lockstep secondary induction variable in continue-free tail drops wrapping_add,
    //    while `exact_wrapping: true` preserves wrapping_add, and overflowing step stays wrapping.
    let loop_fn = mk_fn(
        vec![],
        vec![
            vd("i", AstType::uint(32)),
            vd("acc", AstType::uint(32)),
            vd("big", AstType::uint(32)),
        ],
        AstType::uint(32),
        vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("i", AstType::uint(32)),
                    rhs: lit(0, 32, false),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("acc", AstType::uint(32)),
                    rhs: lit(7, 32, false),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("big", AstType::uint(32)),
                    rhs: lit(u128::from(u32::MAX) - 10, 32, false),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::While {
                    cond: AstExpr::bool_lit(true, None),
                    body: vec![
                        AstStmt::new(
                            AstStmtKind::Assign {
                                lhs: v("acc", AstType::uint(32)),
                                rhs: bin(
                                    AstBinaryOp::Add,
                                    v("acc", AstType::uint(32)),
                                    lit(19, 32, false),
                                    AstType::uint(32),
                                ),
                            },
                            None,
                        ),
                        AstStmt::new(
                            AstStmtKind::Assign {
                                lhs: v("big", AstType::uint(32)),
                                rhs: bin(
                                    AstBinaryOp::Add,
                                    v("big", AstType::uint(32)),
                                    lit(5, 32, false),
                                    AstType::uint(32),
                                ),
                            },
                            None,
                        ),
                        AstStmt::new(
                            AstStmtKind::If {
                                cond: bin(
                                    AstBinaryOp::Eq,
                                    bin(
                                        AstBinaryOp::Add,
                                        v("i", AstType::uint(32)),
                                        lit(1, 32, false),
                                        AstType::uint(32),
                                    ),
                                    lit(64, 32, false),
                                    AstType::Bool,
                                ),
                                then_body: vec![AstStmt::new(
                                    AstStmtKind::Return(Some(v("acc", AstType::uint(32)))),
                                    None,
                                )],
                                else_body: None,
                            },
                            None,
                        ),
                        AstStmt::new(
                            AstStmtKind::Assign {
                                lhs: v("i", AstType::uint(32)),
                                rhs: bin(
                                    AstBinaryOp::Add,
                                    v("i", AstType::uint(32)),
                                    lit(1, 32, false),
                                    AstType::uint(32),
                                ),
                            },
                            None,
                        ),
                    ],
                },
                None,
            ),
            AstStmt::new(AstStmtKind::Return(Some(v("big", AstType::uint(32)))), None),
        ],
    );
    let (rs_clean, _) = emit_rs_func(&loop_fn);
    assert!(
        rs_clean.contains("acc += 19"),
        "expected safe acc += 19: {rs_clean}"
    );
    assert!(
        rs_clean.contains("big.wrapping_add(5)"),
        "overflowing big must wrap: {rs_clean}"
    );
    let (rs_exact, _) = emit_rs_func_with_opts(
        &loop_fn,
        &PrintRsOptions {
            exact_wrapping: true,
            ..PrintRsOptions::default()
        },
    );
    assert!(
        rs_exact.contains("wrapping_add"),
        "exact_wrapping must wrap: {rs_exact}"
    );

    // 3. Depth guard: deeply nested AST does not panic in `refine_display_types`.
    let mut deep = vec![AstStmt::new(
        AstStmtKind::Return(Some(lit(0, 32, true))),
        None,
    )];
    for _ in 0..(MAX_AST_DEPTH + 4) {
        deep = vec![AstStmt::new(AstStmtKind::Block(deep), None)];
    }
    let mut deep_fn = mk_fn(
        vec![],
        vec![vd("b", AstType::uint(8))],
        AstType::sint(32),
        deep,
    );
    crate::display_type_opt::refine_display_types(&mut deep_fn);
}

#[test]
fn w9_direct_bool_ptr_split_and_rs_roundtrip_mask_precedence() {
    let p_ty = AstType::ptr(AstType::uint(32));
    let mut func = mk_fn(
        vec![vd("a", AstType::uint(32)), vd("b", AstType::uint(32))],
        vec![vd("p", p_ty.clone())],
        AstType::uint(32),
        vec![
            AstStmt::new(
                AstStmtKind::If {
                    cond: bin(
                        AstBinaryOp::Eq,
                        v("a", AstType::uint(32)),
                        lit(0, 32, false),
                        AstType::Bool,
                    ),
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Assign {
                            lhs: v("p", p_ty.clone()),
                            rhs: cast(
                                p_ty.clone(),
                                cast(
                                    AstType::uint(8),
                                    bin(
                                        AstBinaryOp::Lt,
                                        v("a", AstType::uint(32)),
                                        v("b", AstType::uint(32)),
                                        AstType::Bool,
                                    ),
                                ),
                            ),
                        },
                        None,
                    )],
                    else_body: Some(vec![AstStmt::new(
                        AstStmtKind::Assign {
                            lhs: v("p", p_ty.clone()),
                            rhs: cast(
                                p_ty.clone(),
                                cast(
                                    AstType::uint(8),
                                    bin(
                                        AstBinaryOp::Gt,
                                        v("a", AstType::uint(32)),
                                        v("b", AstType::uint(32)),
                                        AstType::Bool,
                                    ),
                                ),
                            ),
                        },
                        None,
                    )]),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::If {
                    cond: cast(AstType::uint(8), v("p", p_ty)),
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Return(Some(lit(1, 32, false))),
                        None,
                    )],
                    else_body: None,
                },
                None,
            ),
            AstStmt::new(AstStmtKind::Return(Some(lit(0, 32, false))), None),
        ],
    );
    crate::display_cf_opt::strip_if_else_partial_rmw(&mut func);
    let (c_code, _) = emit_c_func(&func, &PrintCConfig::default());
    assert!(c_code.contains("cmp_1"), "expected cmp_1 split: {c_code}");
    assert!(
        !c_code.contains("(uint8_t)p"),
        "ptr bool cast remained: {c_code}"
    );

    // `u32 -> u8 -> u32` inside `((b as u8) as u32) << 1` must stay parenthesized so `<<` does not
    // bind tighter than `&`, while `exact_wrapping` keeps explicit casts.
    let mask_fn = mk_fn(
        vec![vd("a", AstType::uint(32)), vd("b", AstType::uint(32))],
        vec![],
        AstType::uint(32),
        vec![AstStmt::new(
            AstStmtKind::Return(Some(bin(
                AstBinaryOp::BitOr,
                bin(
                    AstBinaryOp::Shl,
                    cast(
                        AstType::uint(32),
                        cast(AstType::uint(8), v("b", AstType::uint(32))),
                    ),
                    lit(1, 32, false),
                    AstType::uint(32),
                ),
                v("a", AstType::uint(32)),
                AstType::uint(32),
            ))),
            None,
        )],
    );
    let (rs_m, _) = emit_rs_func(&mask_fn);
    assert!(
        rs_m.contains("(b & 0xff) << 1"),
        "expected parenthesized mask before shift: {rs_m}"
    );
    let (rs_m_exact, _) = emit_rs_func_with_opts(
        &mask_fn,
        &PrintRsOptions {
            exact_wrapping: true,
            ..PrintRsOptions::default()
        },
    );
    assert!(
        !rs_m_exact.contains("0xff"),
        "exact_wrapping must preserve cast: {rs_m_exact}"
    );
}

#[test]
fn review_1149_major1_and_major2_printf_mask_and_u32_narrow() {
    use crate::display_type_opt::printf_u32_arg_mask;

    // Valid ISO C11 format string: arg 0 (%08x) and arg 2 (%u) are 32-bit; arg 1 (%lld) is wide.
    assert_eq!(
        printf_u32_arg_mask("%08x %lld %u"),
        (1u64 << 0) | (1u64 << 2)
    );
    // arg_idx == 63 with `%*d` / `%*.*d` must fail closed (0) without shift overflow/wrap to bit 0/1.
    let prefix63 = "%lld ".repeat(63);
    assert_eq!(printf_u32_arg_mask(&format!("{prefix63}%*d")), 0);
    assert_eq!(printf_u32_arg_mask(&format!("{prefix63}%*.*d")), 0);
    // Unknown flags/modifiers/conversions and truncated specifiers must fail closed.
    assert_eq!(printf_u32_arg_mask("%'*lld %d"), 0);
    assert_eq!(printf_u32_arg_mask("%I64d %d"), 0);
    assert_eq!(printf_u32_arg_mask("%[a] %d"), 0);
    assert_eq!(printf_u32_arg_mask("%hld"), 0);
    assert_eq!(printf_u32_arg_mask("%d %"), 0);
    assert_eq!(printf_u32_arg_mask("%d %12"), 0);

    // MAJOR-2: signed `-1` literal (`IntLit(0xffff_ffff, 32, true)`) in `u == -1` and
    // unconstrained `~(u & 0xffU)` must prevent narrowing `uint64_t u` to `uint32_t`.
    let printf_u = |name: &str| {
        AstStmt::new(
            AstStmtKind::Expr(AstExpr::new(
                AstExprKind::Call {
                    callee: Box::new(AstExpr::new(
                        AstExprKind::Global {
                            name: "printf".to_string(),
                            addr: Address::new(gndli_core::DEFAULT_RAM_SPACE, 0x2000),
                        },
                        AstType::ptr(AstType::Void),
                        None,
                    )),
                    args: vec![
                        AstExpr::new(
                            AstExprKind::StrLit("%x".to_string()),
                            AstType::c_str(),
                            None,
                        ),
                        v(name, AstType::uint(64)),
                    ],
                    target_addr: None,
                },
                AstType::sint(32),
                None,
            )),
            None,
        )
    };
    let mut f = mk_fn(
        vec![vd("src", AstType::uint(32))],
        vec![
            vd("u_neg", AstType::uint(64)),
            vd("u_and", AstType::uint(64)),
        ],
        AstType::uint(64),
        vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("u_neg", AstType::uint(64)),
                    rhs: v("src", AstType::uint(32)),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("u_and", AstType::uint(64)),
                    rhs: v("src", AstType::uint(32)),
                },
                None,
            ),
            printf_u("u_neg"),
            printf_u("u_and"),
            AstStmt::new(
                AstStmtKind::If {
                    cond: bin(
                        AstBinaryOp::Eq,
                        v("u_neg", AstType::uint(64)),
                        lit(0xffff_ffff, 32, true),
                        AstType::Bool,
                    ),
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Return(Some(lit(1, 64, false))),
                        None,
                    )],
                    else_body: None,
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Return(Some(AstExpr::new(
                    AstExprKind::Unary {
                        op: AstUnaryOp::BitNot,
                        arg: Box::new(bin(
                            AstBinaryOp::BitAnd,
                            v("u_and", AstType::uint(64)),
                            lit(0xff, 32, false),
                            AstType::uint(64),
                        )),
                    },
                    AstType::uint(64),
                    None,
                ))),
                None,
            ),
        ],
    );
    crate::display_type_opt::refine_display_types(&mut f);
    assert_eq!(f.locals[0].ty, AstType::uint(64), "u == -1 must stay u64");
    assert_eq!(
        f.locals[1].ty,
        AstType::uint(64),
        "~(u & 0xffU) must stay u64"
    );
}

#[test]
fn review_1149_major4_shadowed_var_stale_bool_and_addr_of_const() {
    let u8p = AstType::ptr(AstType::uint(8));
    let cu32p = AstType::const_ptr(AstType::uint(32));
    let u32p = AstType::ptr(AstType::uint(32));
    let mut f = mk_fn(
        vec![
            vd("x", u8p),
            vd("n", AstType::uint(32)),
            vd("cp", cu32p.clone()),
        ],
        vec![vd("flag", AstType::uint(8))],
        u32p.clone(),
        vec![
            // Inner block shadows `x` as `uint32_t`.
            AstStmt::new(
                AstStmtKind::Block(vec![AstStmt::new(
                    AstStmtKind::VarDecl {
                        var: vd("x", AstType::uint(32)),
                        init: Some(lit(0, 32, false)),
                    },
                    None,
                )]),
                None,
            ),
            // Outer `x` with stale `Var.ty == u32` must NOT lose `(uint8_t)`.
            AstStmt::new(
                AstStmtKind::If {
                    cond: bin(
                        AstBinaryOp::BitAnd,
                        cast(AstType::uint(8), v("x", AstType::uint(32))),
                        lit(1, 32, false),
                        AstType::uint(32),
                    ),
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Return(Some(lit(0, 64, false))),
                        None,
                    )],
                    else_body: None,
                },
                None,
            ),
            // `flag = (uint8_t)n` where `n` is `uint32_t` with stale `Var.ty == Bool` must stay `u8`.
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("flag", AstType::uint(8)),
                    rhs: cast(AstType::uint(8), v("n", AstType::Bool)),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::If {
                    cond: v("flag", AstType::uint(8)),
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Return(Some(lit(0, 64, false))),
                        None,
                    )],
                    else_body: None,
                },
                None,
            ),
            // `&*(uint32_t *)cp` must keep the `(uint32_t *)` cast when under `AddrOf`.
            AstStmt::new(
                AstStmtKind::Return(Some(AstExpr::new(
                    AstExprKind::Unary {
                        op: AstUnaryOp::AddrOf,
                        arg: Box::new(AstExpr::new(
                            AstExprKind::Unary {
                                op: AstUnaryOp::Deref,
                                arg: Box::new(cast(u32p.clone(), v("cp", cu32p))),
                            },
                            AstType::uint(32),
                            None,
                        )),
                    },
                    u32p,
                    None,
                ))),
                None,
            ),
        ],
    );
    crate::display_refine::simplify_deref_addr(&mut f);
    crate::display_type_opt::refine_display_types(&mut f);
    assert_eq!(
        f.locals[0].ty,
        AstType::uint(8),
        "stale Bool Var must not promote"
    );
    let (c_code, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(
        c_code.contains("(uint8_t)x"),
        "shadowed outer x lost cast: {c_code}"
    );
    assert!(
        c_code.contains("(uint32_t *)cp"),
        "AddrOf stripped const-cast: {c_code}"
    );
}

#[test]
fn review_1149_major5_m1_m3_loop_shadow_win64_view_and_float_nan() {
    use crate::rust_goto_lower::RsStmt;

    // MAJOR-5: `'l: loop { 'l: { if c { break 'l; } if d { continue 'l; } return 1; } break; }`
    // must NOT be unwrapped because `'l: { ... }` stays live and does not shadow `continue 'l;`.
    let mut stmts = vec![RsStmt::LabeledLoop {
        label: "l".to_string(),
        body: vec![
            RsStmt::LabeledBlock {
                label: "l".to_string(),
                body: vec![
                    RsStmt::If {
                        cond: v("c", AstType::Bool),
                        then_body: vec![RsStmt::Break(Some("l".to_string()))],
                        else_body: None,
                    },
                    RsStmt::If {
                        cond: v("d", AstType::Bool),
                        then_body: vec![RsStmt::Continue(Some("l".to_string()))],
                        else_body: None,
                    },
                    RsStmt::Return(Some(lit(1, 32, false))),
                ],
            },
            RsStmt::Break(None),
        ],
    }];
    crate::rust_stmt_opt::cleanup_readable_rs_stmts(&mut stmts);
    assert!(
        matches!(stmts.first(), Some(RsStmt::LabeledLoop { .. })),
        "labeled-block shadowing unwrapped enclosing loop: {stmts:?}"
    );

    // M3: `if (x < y) {} else { return 1; }` on `f64` must stay `!(x < y)`, not `x >= y`.
    let mut fstmts = vec![RsStmt::If {
        cond: bin(
            AstBinaryOp::Lt,
            v("x", AstType::Float { bits: 64 }),
            v("y", AstType::Float { bits: 64 }),
            AstType::Bool,
        ),
        then_body: Vec::new(),
        else_body: Some(vec![RsStmt::Return(Some(lit(1, 32, true)))]),
    }];
    crate::rust_stmt_opt::cleanup_readable_rs_stmts(&mut fstmts);
    assert!(
        matches!(
            fstmts.first(),
            Some(RsStmt::If {
                cond: AstExpr {
                    kind: AstExprKind::Unary {
                        op: AstUnaryOp::LogNot,
                        ..
                    },
                    ..
                },
                ..
            })
        ),
        "float < flipped across NaN: {fstmts:?}"
    );

    // M1: mixing one `ms_abi` helper with a `gcc` function keeps view ABI as SysV.
    let mut db = db_with_ram(ArchId::X86_64);
    let def_sp = db.view().default_space().expect("ram").id;
    let mut tx = db.begin();
    tx.put_function(gndli_core::Function {
        id: gndli_core::FuncId(1),
        name: "sysv_fn".to_string(),
        entry: Address::new(def_sp, 0x1000),
        size: Some(16),
        signature: None,
        calling_conv: Some("gcc".to_string()),
        is_thunk: false,
        is_noreturn: false,
        provenance: gndli_core::Provenance::certain(gndli_core::ProvenanceKind::Loader, "test"),
    })
    .expect("fn1");
    tx.put_function(gndli_core::Function {
        id: gndli_core::FuncId(2),
        name: "ms_helper".to_string(),
        entry: Address::new(def_sp, 0x1020),
        size: Some(16),
        signature: None,
        calling_conv: Some("ms_abi".to_string()),
        is_thunk: false,
        is_noreturn: false,
        provenance: gndli_core::Provenance::certain(gndli_core::ProvenanceKind::Loader, "test"),
    })
    .expect("fn2");
    tx.commit().expect("commit");
    assert_eq!(AbiInfo::builtin_for_view(&db.view()).int_arg_regs[0], "RDI");

    // MAJOR-6: 15-level shared ExprId DAG (32,768 tree paths > 4,096 step cap) still discovers
    // its leaf `ValueId` via memoized `collect_active_expr_vals`.
    let mut mid = gndli_ir::MidFunc {
        name: "dag".to_string(),
        entry_addr: Address::new(def_sp, 0x1000),
        addr_bits: 64,
        big_endian: false,
        entry: gndli_core::BlockId(0),
        entry_mem: gndli_ir::MemVer(0),
        mem_versions: 1,
        values: Vec::new(),
        exprs: Vec::new(),
        effects: Vec::new(),
        origin_addrs: Vec::new(),
        slots: Vec::new(),
        load_guards: Vec::new(),
        high_vars: Vec::new(),
        blocks: std::collections::BTreeMap::new(),
        params: Vec::new(),
        returns: Vec::new(),
        diagnostics: Vec::new(),
        sp_reg: None,
        fp_reg: None,
        extrapop: 0,
        stack_growth_positive: false,
        default_space: def_sp,
        register_space: gndli_core::AddressSpaceId(2),
        unique_space: gndli_core::AddressSpaceId(3),
        const_space: gndli_core::AddressSpaceId(4),
    };
    let leaf_v = mid.alloc_value(gndli_ir::ValueInfo::new(
        64,
        gndli_ir::ValueOrigin::Synthetic,
    ));
    let mut cur = mid.value_expr(leaf_v);
    for _ in 0..16 {
        cur = mid.alloc_expr(gndli_ir::PureExpr::Binary {
            op: gndli_ir::BinaryOp::Add,
            bits: 64,
            lhs: cur,
            rhs: cur,
        });
    }
    let mut stack = Vec::new();
    let mut seen = gndli_core::new_fast_set();
    let mut active = gndli_core::new_fast_set();
    crate::lower_ast::collect_active_expr_vals(&mid, cur, &mut stack, &mut seen, &mut active);
    assert!(
        active.contains(&leaf_v),
        "leaf beyond 4096 DAG paths missed"
    );

    // M5: `refine_from_cond` on `Eq` with a wider expression must not widen a tighter range.
    let mut rstate = crate::print_rs_bounds::RsRangeState::default();
    rstate.set_range("k", crate::print_rs_bounds::URange { lo: 2, hi: 5 }, 32);
    let mut env = std::collections::BTreeMap::new();
    env.insert("k".to_string(), AstType::uint(32));
    env.insert("m".to_string(), AstType::uint(32));
    let opts = PrintRsOptions::default();
    let empty_set = std::collections::BTreeSet::new();
    let base_ranges = rstate.clone();
    let ret_ty = AstType::Void;
    let empty_meta = crate::print_rs_w12::RsReadableMeta::default();
    let ctx = crate::print_rs::RsCtx {
        opts: &opts,
        env: &env,
        ret_ty: &ret_ty,
        mutated: &empty_set,
        addr_taken: &empty_set,
        ranges: &base_ranges,
        meta: &empty_meta,
    };
    let cond_eq = bin(
        AstBinaryOp::Eq,
        v("k", AstType::uint(32)),
        bin(
            AstBinaryOp::BitAnd,
            v("m", AstType::uint(32)),
            lit(0xff, 32, false),
            AstType::uint(32),
        ),
        AstType::Bool,
    );
    crate::print_rs_bounds::refine_from_cond(&cond_eq, true, &mut rstate, &ctx);
    assert_eq!(
        rstate.ranges.get("k").copied(),
        Some(crate::print_rs_bounds::URange { lo: 2, hi: 5 }),
        "Eq widened tighter range"
    );

    // MAJOR-3: `is_pair_return_ast_ty` accepts only 64-bit ints/unknowns on 32-bit targets
    // (rejecting Ptr, Array, Float64, enum, and 64-bit targets).
    let store = gndli_core::TypeStore::new();
    use crate::lower_effects::is_pair_return_ast_ty;
    assert!(is_pair_return_ast_ty(32, &store, &AstType::uint(64), None));
    assert!(is_pair_return_ast_ty(32, &store, &AstType::sint(64), None));
    assert!(is_pair_return_ast_ty(
        32,
        &store,
        &AstType::Unknown { bits: 64 },
        None
    ));
    assert!(!is_pair_return_ast_ty(64, &store, &AstType::uint(64), None));
    assert!(!is_pair_return_ast_ty(
        32,
        &store,
        &AstType::ptr(AstType::Void),
        None
    ));
    assert!(!is_pair_return_ast_ty(
        32,
        &store,
        &AstType::Float { bits: 64 },
        None
    ));
    assert!(!is_pair_return_ast_ty(
        32,
        &store,
        &AstType::Array {
            elem: Box::new(AstType::uint(32)),
            len: 2,
        },
        None,
    ));
    assert!(!is_pair_return_ast_ty(32, &store, &AstType::c_str(), None));
    assert!(!is_pair_return_ast_ty(
        32,
        &store,
        &AstType::Named {
            kind: "enum".to_string(),
            name: "E".to_string(),
            type_id: None,
        },
        None,
    ));
}

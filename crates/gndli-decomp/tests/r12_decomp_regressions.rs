// SPDX-License-Identifier: MIT OR Apache-2.0
//! R11/R12 regression tests for AST bit-range simplification, nested infinite-loop flattening,
//! struct-cursor promotion safety, 32-bit pointer export guards, and readable Rust emission.

use gndli_core::{Address, AddressSpaceId, ArchId, Endianness, ProgramDb};
use gndli_decomp::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstVar,
    PolishConfig, polish_ast,
};
use gndli_decomp::{
    ExportConfig, PrintCConfig, PrintRsOptions, emit_c_func, emit_rs_func, emit_rs_func_with_opts,
    export_tu,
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
        lifted_op_count: 8,
        calling_conv: None,
        arity_mismatch_count: 0,
    }
}

#[test]
fn flatten_nested_inf_loops_and_bit_range_simplify() {
    let u32_ty = AstType::uint(32);
    let u8_ty = AstType::uint(8);
    // 1. Nested `while (true) { while (true) { x = step; if (x != 1) break; y = 2; } return x; }`
    //    flattens into a single `while (true)` with `if (x == 1) { y = 2; continue; }`.
    let inner = AstStmt::new(
        AstStmtKind::While {
            cond: AstExpr::bool_lit(true, None),
            body: vec![
                AstStmt::new(
                    AstStmtKind::Assign {
                        lhs: ev("x", u32_ty.clone()),
                        rhs: AstExpr::new(
                            AstExprKind::Binary {
                                op: AstBinaryOp::Add,
                                lhs: Box::new(ev("x", u32_ty.clone())),
                                rhs: Box::new(AstExpr::int_lit(1, 32, false, None)),
                            },
                            u32_ty.clone(),
                            None,
                        ),
                    },
                    None,
                ),
                AstStmt::new(
                    AstStmtKind::If {
                        cond: AstExpr::new(
                            AstExprKind::Binary {
                                op: AstBinaryOp::Ne,
                                lhs: Box::new(ev("x", u32_ty.clone())),
                                rhs: Box::new(AstExpr::int_lit(1, 32, false, None)),
                            },
                            AstType::Bool,
                            None,
                        ),
                        then_body: vec![AstStmt::new(AstStmtKind::Break, None)],
                        else_body: None,
                    },
                    None,
                ),
                AstStmt::new(
                    AstStmtKind::Assign {
                        lhs: ev("y", u32_ty.clone()),
                        rhs: AstExpr::int_lit(2, 32, false, None),
                    },
                    None,
                ),
            ],
        },
        None,
    );
    let mut f = mk_fn(
        "flat_loop",
        u32_ty.clone(),
        vec![av("x", u32_ty.clone())],
        vec![av("y", u32_ty.clone())],
        vec![AstStmt::new(
            AstStmtKind::While {
                cond: AstExpr::bool_lit(true, None),
                body: vec![
                    inner,
                    AstStmt::new(AstStmtKind::Return(Some(ev("y", u32_ty.clone()))), None),
                ],
            },
            None,
        )],
    );
    polish_ast(&mut f, None, &PolishConfig::default());
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert_eq!(
        c.matches("while (true)").count(),
        1,
        "expected nested while(true) to flatten:\n{c}"
    );
    assert!(c.contains("continue;"), "expected continue in C:\n{c}");

    // 2. `((uint32_t)a << 16 | (uint32_t)b << 8 | c) & 0x3f` -> `c & 0x3f`, and
    //    `((uint32_t)a << 16 | (uint32_t)b << 8) >> 18` -> `a >> 2`.
    let a32 = AstExpr::new(
        AstExprKind::Cast {
            target: u32_ty.clone(),
            expr: Box::new(ev("a", u8_ty.clone())),
        },
        u32_ty.clone(),
        None,
    );
    let b32 = AstExpr::new(
        AstExprKind::Cast {
            target: u32_ty.clone(),
            expr: Box::new(ev("b", u8_ty.clone())),
        },
        u32_ty.clone(),
        None,
    );
    let c32 = AstExpr::new(
        AstExprKind::Cast {
            target: u32_ty.clone(),
            expr: Box::new(ev("c", u8_ty.clone())),
        },
        u32_ty.clone(),
        None,
    );
    let sh16 = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Shl,
            lhs: Box::new(a32),
            rhs: Box::new(AstExpr::int_lit(16, 32, false, None)),
        },
        u32_ty.clone(),
        None,
    );
    let sh8 = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Shl,
            lhs: Box::new(b32),
            rhs: Box::new(AstExpr::int_lit(8, 32, false, None)),
        },
        u32_ty.clone(),
        None,
    );
    let hi = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::BitOr,
            lhs: Box::new(sh16),
            rhs: Box::new(sh8),
        },
        u32_ty.clone(),
        None,
    );
    let all = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::BitOr,
            lhs: Box::new(hi.clone()),
            rhs: Box::new(c32),
        },
        u32_ty.clone(),
        None,
    );
    let lo6 = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::BitAnd,
            lhs: Box::new(all),
            rhs: Box::new(AstExpr::int_lit(0x3f, 32, false, None)),
        },
        u32_ty.clone(),
        None,
    );
    let top6 = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Shr,
            lhs: Box::new(hi),
            rhs: Box::new(AstExpr::int_lit(18, 32, false, None)),
        },
        u32_ty.clone(),
        None,
    );
    let mut fb = mk_fn(
        "bit_ranges",
        u32_ty.clone(),
        vec![
            av("a", u8_ty.clone()),
            av("b", u8_ty.clone()),
            av("c", u8_ty),
        ],
        vec![],
        vec![AstStmt::new(
            AstStmtKind::Return(Some(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::BitXor,
                    lhs: Box::new(lo6),
                    rhs: Box::new(top6),
                },
                u32_ty,
                None,
            ))),
            None,
        )],
    );
    polish_ast(&mut fb, None, &PolishConfig::default());
    let (cb, _) = emit_c_func(&fb, &PrintCConfig::default());
    assert!(
        !cb.contains("<< 16") && !cb.contains("<< 8") && !cb.contains(">> 18"),
        "expected disjoint bit ranges to simplify:\n{cb}"
    );
    assert!(
        cb.contains("a >> 2") && cb.contains("0x3f"),
        "expected `a >> 2` and `0x3f`:\n{cb}"
    );
}

#[test]
fn readable_rust_preserves_wrapping_and_drops_gratuitous_unsafe() {
    let u32_ty = AstType::uint(32);
    let i32_ty = AstType::sint(32);
    let mul = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Mul,
            lhs: Box::new(ev("x", u32_ty.clone())),
            rhs: Box::new(AstExpr::int_lit(33, 32, false, None)),
        },
        u32_ty.clone(),
        None,
    );
    let sub = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Sub,
            lhs: Box::new(mul),
            rhs: Box::new(AstExpr::int_lit(1, 32, false, None)),
        },
        u32_ty.clone(),
        None,
    );
    let f = mk_fn(
        "pure_hash",
        u32_ty.clone(),
        vec![av("x", u32_ty)],
        vec![],
        vec![AstStmt::new(AstStmtKind::Return(Some(sub)), None)],
    );
    let (rs, _) = emit_rs_func(&f);
    assert!(
        !rs.contains("unsafe {"),
        "pure function should not emit gratuitous unsafe:\n{rs}"
    );
    assert!(
        rs.contains(".wrapping_mul(33)") && rs.contains(".wrapping_sub(1)"),
        "unsigned Mul/Sub must preserve wrapping semantics in readable Rust:\n{rs}"
    );

    // Exact wrapping mode keeps explicit suffixes and `unsafe`.
    let (rs_ex, _) = emit_rs_func_with_opts(
        &f,
        &PrintRsOptions {
            wrap_unsafe: true,
            exact_wrapping: true,
            ..PrintRsOptions::default()
        },
    );
    assert!(rs_ex.contains("unsafe {"), "got:\n{rs_ex}");
    assert!(rs_ex.contains(".wrapping_mul(33u32)"), "got:\n{rs_ex}");

    // Signed subtraction uses clean infix `-` and clarifying parens around `^` inside `>=`.
    let xor_cmp = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Ge,
            lhs: Box::new(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::BitXor,
                    lhs: Box::new(ev("a", i32_ty.clone())),
                    rhs: Box::new(ev("b", i32_ty.clone())),
                },
                i32_ty.clone(),
                None,
            )),
            rhs: Box::new(AstExpr::int_lit(51, 32, true, None)),
        },
        AstType::Bool,
        None,
    );
    let fc = mk_fn(
        "signed_cmp",
        AstType::Bool,
        vec![av("a", i32_ty.clone()), av("b", i32_ty)],
        vec![],
        vec![AstStmt::new(AstStmtKind::Return(Some(xor_cmp)), None)],
    );
    let (rsc, _) = emit_rs_func(&fc);
    assert!(
        rsc.contains("(a ^ b) >= 51"),
        "expected clarifying parens around `^` inside `>=`:\n{rsc}"
    );
}

#[test]
fn export_ptr32_preserves_signed_cmp_and_call_arg_casts() {
    let db = ProgramDb::new(ArchId::Arm, Endianness::Little);
    let u32_ty = AstType::uint(32);
    let i32_ty = AstType::sint(32);
    let u32_ptr = AstType::ptr(u32_ty.clone());
    let u8_ty = AstType::uint(8);
    let sf_ty = AstType::Array {
        elem: Box::new(u8_ty),
        len: 64,
    };
    let callee = mk_fn(
        "take_u32",
        i32_ty.clone(),
        vec![av("a", u32_ty.clone())],
        vec![],
        vec![AstStmt::new(
            AstStmtKind::Return(Some(AstExpr::int_lit(0, 32, true, None))),
            None,
        )],
    );
    let mut callee_entry = callee;
    callee_entry.entry = Address::new(AddressSpaceId(0), 0x1100);
    // `p` holds `stack_frame + 8` (promoted to `uint8_t *`), while `v` is compared as `(int32_t)v < 0`
    // and passed as `(uint32_t)v` to `take_u32(uint32_t)` — neither may be turned into `uint8_t *`.
    let sf_plus_8 = AstExpr::new(
        AstExprKind::Cast {
            target: u32_ty.clone(),
            expr: Box::new(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Add,
                    lhs: Box::new(ev("stack_frame", sf_ty.clone())),
                    rhs: Box::new(AstExpr::int_lit(8, 32, false, None)),
                },
                u32_ty.clone(),
                None,
            )),
        },
        u32_ty.clone(),
        None,
    );
    let caller = mk_fn(
        "main",
        i32_ty.clone(),
        vec![],
        vec![av("stack_frame", sf_ty), av("v", u32_ptr.clone())],
        vec![
            AstStmt::new(
                AstStmtKind::VarDecl {
                    var: av("p", u32_ty.clone()),
                    init: Some(sf_plus_8),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::If {
                    cond: AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::Lt,
                            lhs: Box::new(AstExpr::new(
                                AstExprKind::Cast {
                                    target: i32_ty.clone(),
                                    expr: Box::new(ev("v", u32_ptr.clone())),
                                },
                                i32_ty.clone(),
                                None,
                            )),
                            rhs: Box::new(AstExpr::int_lit(0, 32, true, None)),
                        },
                        AstType::Bool,
                        None,
                    ),
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Expr(AstExpr::new(
                            AstExprKind::Call {
                                callee: Box::new(AstExpr::new(
                                    AstExprKind::Global {
                                        name: "take_u32".to_string(),
                                        addr: Address::new(AddressSpaceId(0), 0x1100),
                                    },
                                    AstType::ptr(AstType::Void),
                                    None,
                                )),
                                args: vec![AstExpr::new(
                                    AstExprKind::Cast {
                                        target: u32_ty,
                                        expr: Box::new(ev("v", u32_ptr)),
                                    },
                                    AstType::uint(32),
                                    None,
                                )],
                                target_addr: Some(Address::new(AddressSpaceId(0), 0x1100)),
                            },
                            i32_ty,
                            None,
                        )),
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
    let view = db.view();
    let funcs = [caller, callee_entry];
    let tu = export_tu(&view, &funcs, &ExportConfig::default()).expect("export_tu");
    assert!(
        tu.source.contains("uint8_t *p"),
        "expected pointer-only local `p` widened to `uint8_t *`:\n{}",
        tu.source
    );
    assert!(
        tu.source.contains("(int32_t)(uintptr_t)v < 0"),
        "signed comparison cast must be preserved:\n{}",
        tu.source
    );
    assert!(
        !tu.source.contains("gndli_take_u32((uint8_t *)v)"),
        "call argument cast to uint32_t must not be rewritten to uint8_t *:\n{}",
        tu.source
    );
}

#[test]
fn review_565_for_range_and_unsigned_shr_guards() {
    let i32_ty = AstType::sint(32);
    let u32_ty = AstType::uint(32);
    let u64_ty = AstType::uint(64);
    let u8_ty = AstType::uint(8);
    let i128_ty = AstType::sint(128);
    let mk_for =
        |vt: AstType, start: AstExpr, op: AstBinaryOp, end: AstExpr, body: Vec<AstStmt>| {
            let step = AstStmt::new(
                AstStmtKind::Assign {
                    lhs: ev("i", vt.clone()),
                    rhs: AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::Add,
                            lhs: Box::new(ev("i", vt.clone())),
                            rhs: Box::new(AstExpr::int_lit(
                                1,
                                vt.bit_width(),
                                matches!(vt, AstType::Int { signed: true, .. }),
                                None,
                            )),
                        },
                        vt.clone(),
                        None,
                    ),
                },
                None,
            );
            AstStmt::new(
                AstStmtKind::For {
                    init: Some(Box::new(AstStmt::new(
                        AstStmtKind::VarDecl {
                            var: av("i", vt.clone()),
                            init: Some(start),
                        },
                        None,
                    ))),
                    cond: Some(AstExpr::new(
                        AstExprKind::Binary {
                            op,
                            lhs: Box::new(ev("i", vt)),
                            rhs: Box::new(end),
                        },
                        AstType::Bool,
                        None,
                    )),
                    step: Some(Box::new(step)),
                    body,
                },
                None,
            )
        };

    // 1a. Switch with interior `break` and `continue` must NOT lower to `ForRange` (avoids E0695).
    let sw_body = vec![AstStmt::new(
        AstStmtKind::Switch {
            selector: ev("x", i32_ty.clone()),
            arms: vec![gndli_decomp::ast::AstSwitchArm {
                values: vec![1],
                body: vec![
                    AstStmt::new(
                        AstStmtKind::If {
                            cond: AstExpr::new(
                                AstExprKind::Binary {
                                    op: AstBinaryOp::Eq,
                                    lhs: Box::new(ev("i", i32_ty.clone())),
                                    rhs: Box::new(AstExpr::int_lit(2, 32, true, None)),
                                },
                                AstType::Bool,
                                None,
                            ),
                            then_body: vec![AstStmt::new(AstStmtKind::Break, None)],
                            else_body: None,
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
    )];
    let f_sw = mk_fn(
        "for_sw",
        AstType::Void,
        vec![av("n", i32_ty.clone()), av("x", i32_ty.clone())],
        vec![],
        vec![mk_for(
            i32_ty.clone(),
            AstExpr::int_lit(0, 32, true, None),
            AstBinaryOp::Lt,
            ev("n", i32_ty.clone()),
            sw_body,
        )],
    );
    let (rs_sw, _) = emit_rs_func(&f_sw);
    assert!(
        !rs_sw.contains("for i in "),
        "switch continue/break must not produce unlabeled ForRange:\n{rs_sw}"
    );
    assert!(
        rs_sw.contains("break 'step_") && !rs_sw.contains("continue;"),
        "expected labeled step break with no unlabeled continue:\n{rs_sw}"
    );

    // 1b. Signed `for (int32_t i = 0; i != -1; i += 1)` must NOT emit `for i in 0..-1`.
    let f_ne = mk_fn(
        "for_signed_ne",
        AstType::Void,
        vec![],
        vec![],
        vec![mk_for(
            i32_ty.clone(),
            AstExpr::int_lit(0, 32, true, None),
            AstBinaryOp::Ne,
            AstExpr::int_lit(0xffff_ffff, 32, true, None),
            vec![],
        )],
    );
    let (rs_ne, _) = emit_rs_func(&f_ne);
    assert!(
        !rs_ne.contains("for i in "),
        "signed `i != -1` must not become empty 0..-1 range:\n{rs_ne}"
    );

    // 1c. Mixed signedness `int32_t i < uint32_t n` and `Global` bound must NOT emit `ForRange`.
    let f_mix = mk_fn(
        "for_mixed",
        AstType::Void,
        vec![av("n", u32_ty.clone())],
        vec![],
        vec![mk_for(
            i32_ty.clone(),
            AstExpr::int_lit(0, 32, true, None),
            AstBinaryOp::Lt,
            ev("n", u32_ty.clone()),
            vec![],
        )],
    );
    let (rs_mix, _) = emit_rs_func(&f_mix);
    assert!(
        !rs_mix.contains("for i in "),
        "mixed signedness bound must not emit ForRange:\n{rs_mix}"
    );
    let f_glob = mk_fn(
        "for_global",
        AstType::Void,
        vec![],
        vec![],
        vec![mk_for(
            i32_ty.clone(),
            AstExpr::int_lit(0, 32, true, None),
            AstBinaryOp::Lt,
            AstExpr::new(
                AstExprKind::Global {
                    name: "g_limit".to_string(),
                    addr: Address::new(AddressSpaceId(0), 0x3000),
                },
                i32_ty.clone(),
                None,
            ),
            vec![],
        )],
    );
    let (rs_glob, _) = emit_rs_func(&f_glob);
    assert!(
        !rs_glob.contains("for i in "),
        "Global bound must not be snapshotted into ForRange:\n{rs_glob}"
    );

    // 1d. `i128` `Le` must not panic with shift/subtract overflow.
    let f_128 = mk_fn(
        "for_i128",
        AstType::Void,
        vec![],
        vec![],
        vec![mk_for(
            i128_ty.clone(),
            AstExpr::int_lit(0, 128, true, None),
            AstBinaryOp::Le,
            AstExpr::int_lit(i128::MAX as u128, 128, true, None),
            vec![],
        )],
    );
    let (rs_128, _) = emit_rs_func(&f_128);
    assert!(!rs_128.contains("for i in "), "got:\n{rs_128}");

    // 1e. `exact_wrapping: true` never emits `for i in`.
    let f_ok = mk_fn(
        "for_exact",
        AstType::Void,
        vec![av("n", i32_ty.clone())],
        vec![],
        vec![mk_for(
            i32_ty.clone(),
            AstExpr::int_lit(0, 32, true, None),
            AstBinaryOp::Lt,
            ev("n", i32_ty.clone()),
            vec![],
        )],
    );
    let (rs_ex, _) = emit_rs_func_with_opts(
        &f_ok,
        &PrintRsOptions {
            wrap_unsafe: true,
            exact_wrapping: true,
            ..PrintRsOptions::default()
        },
    );
    assert!(!rs_ex.contains("for i in "), "got:\n{rs_ex}");

    // 2. `((int32_t)a | 1u) >> 1` with unsigned result/lhs must stay a logical (unsigned) shift,
    //    and `((uint64_t)y << 2) >> 40` folds cleanly to `0`.
    let or_u32 = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::BitOr,
            lhs: Box::new(ev("a", i32_ty.clone())),
            rhs: Box::new(AstExpr::int_lit(1, 32, false, None)),
        },
        u32_ty.clone(),
        None,
    );
    let shr_u32 = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Shr,
            lhs: Box::new(or_u32),
            rhs: Box::new(AstExpr::int_lit(1, 32, false, None)),
        },
        u32_ty.clone(),
        None,
    );
    let mut f_shr = mk_fn(
        "logical_shr",
        u32_ty,
        vec![av("a", i32_ty)],
        vec![],
        vec![AstStmt::new(AstStmtKind::Return(Some(shr_u32)), None)],
    );
    polish_ast(&mut f_shr, None, &PolishConfig::default());
    let (c_shr, _) = emit_c_func(&f_shr, &PrintCConfig::default());
    assert!(
        c_shr.contains("(uint32_t)a"),
        "dropped unsigned cast on logical shift:\n{c_shr}"
    );
    let (rs_shr, _) = emit_rs_func_with_opts(
        &f_shr,
        &PrintRsOptions {
            wrap_unsafe: true,
            exact_wrapping: true,
            ..PrintRsOptions::default()
        },
    );
    assert!(
        rs_shr.contains("(a as u32)).wrapping_shr(1u32)"),
        "expected unsigned wrapping_shr in Rust:\n{rs_shr}"
    );

    let y_wide = AstExpr::new(
        AstExprKind::Cast {
            target: u64_ty.clone(),
            expr: Box::new(ev("y", u8_ty.clone())),
        },
        u64_ty.clone(),
        None,
    );
    let sh_over = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Shr,
            lhs: Box::new(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Shl,
                    lhs: Box::new(y_wide),
                    rhs: Box::new(AstExpr::int_lit(2, 32, false, None)),
                },
                u64_ty.clone(),
                None,
            )),
            rhs: Box::new(AstExpr::int_lit(40, 32, false, None)),
        },
        u64_ty.clone(),
        None,
    );
    let mut f_over = mk_fn(
        "overshr_zero",
        u64_ty,
        vec![av("y", u8_ty)],
        vec![],
        vec![AstStmt::new(AstStmtKind::Return(Some(sh_over)), None)],
    );
    polish_ast(&mut f_over, None, &PolishConfig::default());
    let (c_over, _) = emit_c_func(&f_over, &PrintCConfig::default());
    assert!(
        c_over.contains("return 0;"),
        "expected overshift of u8 to fold to 0:\n{c_over}"
    );

    // 3. `rs_needs_unsafe` checks `env` for pointer-typed params even when node `ty` is Unknown.
    let stale_p = ev("p", AstType::Unknown { bits: 64 });
    let add_p = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs: Box::new(stale_p),
            rhs: Box::new(AstExpr::int_lit(4, 64, false, None)),
        },
        AstType::uint(64),
        None,
    );
    let f_ptr = mk_fn(
        "ptr_add_stale",
        AstType::ptr(AstType::uint(32)),
        vec![av("p", AstType::ptr(AstType::uint(32)))],
        vec![],
        vec![AstStmt::new(AstStmtKind::Return(Some(add_p)), None)],
    );
    let (rs_ptr, _) = emit_rs_func(&f_ptr);
    assert!(
        rs_ptr.contains("unsafe {"),
        "stale-typed pointer Var in add must retain unsafe block:\n{rs_ptr}"
    );
}

#[test]
fn narrow_signed_operands_in_wide_bit_ops_and_div_mul_types() {
    let i32_ty = AstType::sint(32);
    let u8_ty = AstType::uint(8);
    let u32_ty = AstType::uint(32);
    let u64_ty = AstType::uint(64);
    let a = ev("a", i32_ty.clone());
    let x = AstExpr::new(
        AstExprKind::Cast {
            target: u64_ty.clone(),
            expr: Box::new(ev("b", u8_ty.clone())),
        },
        u64_ty.clone(),
        None,
    );
    let bin = |op: AstBinaryOp, lhs: AstExpr, rhs: AstExpr, ty: AstType| {
        AstExpr::new(
            AstExprKind::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            },
            ty,
            None,
        )
    };
    let mask_hi = AstExpr::int_lit(0x1_0000_0000, 64, false, None);
    let x_or_a = bin(AstBinaryOp::BitOr, x, a.clone(), u64_ty.clone());

    let cases = [
        (
            "and_hi",
            bin(AstBinaryOp::BitAnd, a, mask_hi.clone(), u64_ty.clone()),
        ),
        (
            "or_and_hi",
            bin(AstBinaryOp::BitAnd, x_or_a.clone(), mask_hi, u64_ty.clone()),
        ),
        (
            "or_shr32",
            bin(
                AstBinaryOp::Shr,
                x_or_a.clone(),
                AstExpr::int_lit(32, 32, false, None),
                u64_ty.clone(),
            ),
        ),
        (
            "shl8_shr8",
            bin(
                AstBinaryOp::Shr,
                bin(
                    AstBinaryOp::Shl,
                    x_or_a.clone(),
                    AstExpr::int_lit(8, 32, false, None),
                    u64_ty.clone(),
                ),
                AstExpr::int_lit(8, 32, false, None),
                u64_ty.clone(),
            ),
        ),
        (
            "shl2_shr34",
            bin(
                AstBinaryOp::Shr,
                bin(
                    AstBinaryOp::Shl,
                    x_or_a,
                    AstExpr::int_lit(2, 32, false, None),
                    u64_ty.clone(),
                ),
                AstExpr::int_lit(34, 32, false, None),
                u64_ty.clone(),
            ),
        ),
    ];
    for (name, expr) in cases {
        let mut f = mk_fn(
            name,
            u64_ty.clone(),
            vec![av("a", i32_ty.clone()), av("b", u8_ty.clone())],
            vec![],
            vec![AstStmt::new(AstStmtKind::Return(Some(expr)), None)],
        );
        polish_ast(&mut f, None, &PolishConfig::default());
        let (c_code, _) = emit_c_func(&f, &PrintCConfig::default());
        let (rs_code, _) = emit_rs_func_with_opts(
            &f,
            &PrintRsOptions {
                exact_wrapping: true,
                ..PrintRsOptions::default()
            },
        );
        assert!(
            !c_code.contains("return 0;") && !c_code.contains("return 0ULL;"),
            "{name}: C11 must not fold narrow signed bit op to 0:\n{c_code}"
        );
        assert!(
            c_code.contains("a"),
            "{name}: C11 must preserve narrow signed operand `a`:\n{c_code}"
        );
        assert!(
            !rs_code.contains("return 0") && !rs_code.lines().any(|l| l.trim() == "0"),
            "{name}: Rust must not fold narrow signed bit op to 0:\n{rs_code}"
        );
        if name == "shl8_shr8" {
            assert!(
                c_code.contains("<< 8") && c_code.contains(">> 8"),
                "{name}: C11 must preserve `<< 8 >> 8` masking sign bits:\n{c_code}"
            );
        }
    }

    // Mismatched intermediate `dv.ty` in `x - (x / d) * d` must not rewrite to `x % d`.
    let xv = ev("x", u64_ty.clone());
    let d_lit = AstExpr::int_lit(7, 64, false, None);
    let bad_div = bin(AstBinaryOp::Div, xv.clone(), d_lit.clone(), u32_ty.clone());
    let bad_mul = bin(AstBinaryOp::Mul, bad_div, d_lit.clone(), u64_ty.clone());
    let bad_sub = bin(AstBinaryOp::Sub, xv.clone(), bad_mul, u64_ty.clone());
    let mut f_bad = mk_fn(
        "bad_rem",
        u64_ty.clone(),
        vec![av("x", u64_ty.clone())],
        vec![],
        vec![AstStmt::new(AstStmtKind::Return(Some(bad_sub)), None)],
    );
    polish_ast(&mut f_bad, None, &PolishConfig::default());
    let (c_bad, _) = emit_c_func(&f_bad, &PrintCConfig::default());
    assert!(
        !c_bad.contains('%'),
        "mismatched dv.ty must not collapse to `%`:\n{c_bad}"
    );

    // Matching-type `x - (x / d) * d` still collapses to `x % d`.
    let ok_div = bin(AstBinaryOp::Div, xv.clone(), d_lit.clone(), u64_ty.clone());
    let ok_mul = bin(AstBinaryOp::Mul, ok_div, d_lit, u64_ty.clone());
    let ok_sub = bin(AstBinaryOp::Sub, xv, ok_mul, u64_ty.clone());
    let mut f_ok = mk_fn(
        "ok_rem",
        u64_ty.clone(),
        vec![av("x", u64_ty.clone())],
        vec![],
        vec![AstStmt::new(AstStmtKind::Return(Some(ok_sub)), None)],
    );
    polish_ast(&mut f_ok, None, &PolishConfig::default());
    let (c_ok, _) = emit_c_func(&f_ok, &PrintCConfig::default());
    assert!(
        c_ok.contains('%'),
        "matching-type x - (x / d) * d should collapse to `%`:\n{c_ok}"
    );

    // Wide unsigned `lhs` inside a narrower unsigned `Shr` must not be truncated before shifting:
    // `(u64_x >> 8) & 0xff00_0000` (in `uint32_t`) must keep bits 32..39 of `u64_x`.
    let x64 = ev("x", u64_ty.clone());
    let wide_shr = bin(
        AstBinaryOp::Shr,
        x64,
        AstExpr::int_lit(8, 32, false, None),
        u32_ty.clone(),
    );
    let wide_shr_and = bin(
        AstBinaryOp::BitAnd,
        wide_shr,
        AstExpr::int_lit(0xff00_0000, 32, false, None),
        u32_ty.clone(),
    );
    let mut f_wide_shr = mk_fn(
        "wide_shr_mask",
        u32_ty,
        vec![av("x", u64_ty)],
        vec![],
        vec![AstStmt::new(AstStmtKind::Return(Some(wide_shr_and)), None)],
    );
    polish_ast(&mut f_wide_shr, None, &PolishConfig::default());
    let (c_wshr, _) = emit_c_func(&f_wide_shr, &PrintCConfig::default());
    assert!(
        !c_wshr.contains("return 0;") && !c_wshr.contains("return 0U;") && c_wshr.contains(">> 8"),
        "wide unsigned Shr in narrower result type must not be prematurely truncated:\n{c_wshr}"
    );
}

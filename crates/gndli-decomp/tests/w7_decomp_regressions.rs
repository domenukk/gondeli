// SPDX-License-Identifier: MIT OR Apache-2.0
//! Regression tests for Wave-7 R21–R22 structural decompiler, Rust emitter, and C11 cast rules.

#![forbid(unsafe_code)]

use gndli_core::Address;
use gndli_decomp::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp, AstVar,
    PrintCConfig, PrintRsOptions, emit_c_func, emit_rs_func, emit_rs_func_with_opts,
};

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

fn var_decl(name: &str, ty: AstType) -> AstVar {
    AstVar {
        name: name.to_string(),
        ty,
        type_id: None,
        stack_offset: None,
    }
}

#[test]
fn rs_aligned_ptr_and_nested_ptr_arith_sound() {
    let p_ty = AstType::ptr(AstType::uint(32));
    let sf_ty = AstType::Array {
        elem: Box::new(AstType::uint(8)),
        len: 384,
    };
    let aligned = cast(
        p_ty.clone(),
        bin(
            AstBinaryOp::BitAnd,
            bin(
                AstBinaryOp::Add,
                cast(AstType::uint(64), v("p", p_ty.clone())),
                lit(11, 64, false),
                AstType::uint(64),
            ),
            lit(0xffff_ffff_ffff_fff8, 64, false),
            AstType::uint(64),
        ),
    );
    // Narrowing u32 mask must NOT be rewritten to map_addr on 64-bit pointers.
    let bad_narrow = cast(
        p_ty.clone(),
        cast(
            AstType::uint(32),
            bin(
                AstBinaryOp::BitAnd,
                cast(AstType::uint(64), v("p", p_ty.clone())),
                lit(0xffff_ffff_ffff_fff8, 64, false),
                AstType::uint(64),
            ),
        ),
    );
    // In-bounds array offset coerced to u64 uses `.add(192)` (not `.wrapping_add`).
    let in_bounds = bin(
        AstBinaryOp::Add,
        cast(AstType::uint(64), v("sf", sf_ty.clone())),
        lit(192, 64, false),
        AstType::uint(64),
    );
    // Out-of-bounds array offset coerced to u64 MUST keep `.wrapping_add(400)`.
    let oob = bin(
        AstBinaryOp::Add,
        cast(AstType::uint(64), v("sf", sf_ty.clone())),
        lit(400, 64, false),
        AstType::uint(64),
    );
    // Nested `(sf + 256) + (off as i32 as u64)` -> `.add(256).wrapping_offset(...)`.
    let nested = AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg: Box::new(cast(
                p_ty.clone(),
                bin(
                    AstBinaryOp::Add,
                    bin(
                        AstBinaryOp::Add,
                        cast(AstType::uint(64), v("sf", sf_ty.clone())),
                        lit(256, 64, false),
                        AstType::uint(64),
                    ),
                    cast(
                        AstType::uint(64),
                        cast(AstType::sint(32), v("off", AstType::uint(32))),
                    ),
                    AstType::uint(64),
                ),
            )),
        },
        AstType::uint(32),
        None,
    );
    let func = mk_fn(
        vec![
            var_decl("p", p_ty.clone()),
            var_decl("off", AstType::uint(32)),
        ],
        vec![
            var_decl("sf", sf_ty),
            var_decl("a", p_ty.clone()),
            var_decl("b", p_ty),
            var_decl("c", AstType::uint(64)),
            var_decl("d", AstType::uint(64)),
            var_decl("e", AstType::uint(32)),
        ],
        AstType::Void,
        vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("a", AstType::ptr(AstType::uint(32))),
                    rhs: aligned,
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("b", AstType::ptr(AstType::uint(32))),
                    rhs: bad_narrow,
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("c", AstType::uint(64)),
                    rhs: in_bounds,
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("d", AstType::uint(64)),
                    rhs: oob,
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("e", AstType::uint(32)),
                    rhs: nested,
                },
                None,
            ),
        ],
    );
    let (rs, _) = emit_rs_func(&func);
    assert!(
        rs.contains("p.map_addr(|a| a.wrapping_add(11) & !7)"),
        "got:\n{rs}"
    );
    assert!(
        rs.contains("b = ") && rs.contains("as u32) as usize"),
        "narrowing cast must stay:\n{rs}"
    );
    assert!(rs.contains("sf.as_mut_ptr().add(192)"), "got:\n{rs}");
    assert!(
        rs.contains(".wrapping_add(400)"),
        "OOB array add must stay wrapping:\n{rs}"
    );
    assert!(
        rs.contains("sf.as_mut_ptr().add(256).wrapping_offset"),
        "got:\n{rs}"
    );

    let (rs_exact, _) = emit_rs_func_with_opts(
        &func,
        &PrintRsOptions {
            exact_wrapping: true,
            wrap_unsafe: true,
            ..PrintRsOptions::default()
        },
    );
    assert!(
        !rs_exact.contains("map_addr"),
        "exact_wrapping must not rewrite:\n{rs_exact}"
    );
    assert!(
        rs_exact.contains("wrapping_add(192"),
        "exact_wrapping must keep wrapping_add:\n{rs_exact}"
    );
}

#[test]
fn rs_narrow_bin_and_cmp_preserve_soundness() {
    let func = mk_fn(
        vec![
            var_decl("a", AstType::uint(32)),
            var_decl("b", AstType::uint(32)),
            var_decl("sx", AstType::sint(32)),
            var_decl("by", AstType::uint(8)),
            var_decl("arr", AstType::ptr(AstType::uint(8))),
        ],
        vec![
            var_decl("r1", AstType::uint(32)),
            var_decl("r2", AstType::sint(32)),
            var_decl("r3", AstType::uint(8)),
            var_decl("r4", AstType::uint(8)),
            var_decl("r5", AstType::uint(32)),
            var_decl("r6", AstType::uint(32)),
        ],
        AstType::Bool,
        vec![
            // `(a as u64 / b as u64) as u32` -> `a / b`
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("r1", AstType::uint(32)),
                    rhs: cast(
                        AstType::uint(32),
                        bin(
                            AstBinaryOp::Div,
                            cast(AstType::uint(64), v("a", AstType::uint(32))),
                            cast(AstType::uint(64), v("b", AstType::uint(32))),
                            AstType::uint(64),
                        ),
                    ),
                },
                None,
            ),
            // `((sx as u32) - 9) as i32` -> `sx - 9`
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("r2", AstType::sint(32)),
                    rhs: cast(
                        AstType::sint(32),
                        bin(
                            AstBinaryOp::Sub,
                            cast(AstType::uint(32), v("sx", AstType::sint(32))),
                            lit(9, 32, false),
                            AstType::uint(32),
                        ),
                    ),
                },
                None,
            ),
            // `(a & 0xff) as u8` -> `a as u8`
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("r3", AstType::uint(8)),
                    rhs: cast(
                        AstType::uint(8),
                        bin(
                            AstBinaryOp::BitAnd,
                            v("a", AstType::uint(32)),
                            lit(0xff, 32, false),
                            AstType::uint(32),
                        ),
                    ),
                },
                None,
            ),
            // `arr[(by & 0x3f)]` where `by: u8` widened to `u32` -> `(by & 0x3f) as usize`
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("r4", AstType::uint(8)),
                    rhs: AstExpr::new(
                        AstExprKind::Index {
                            base: Box::new(v("arr", AstType::ptr(AstType::uint(8)))),
                            index: Box::new(bin(
                                AstBinaryOp::BitAnd,
                                v("by", AstType::uint(8)),
                                lit(0x3f, 32, false),
                                AstType::uint(32),
                            )),
                        },
                        AstType::uint(8),
                        None,
                    ),
                },
                None,
            ),
            // Shift >= 32 must NOT narrow `(a as u64 << 32) as u32`.
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("r5", AstType::uint(32)),
                    rhs: cast(
                        AstType::uint(32),
                        bin(
                            AstBinaryOp::Shl,
                            cast(AstType::uint(64), v("a", AstType::uint(32))),
                            lit(32, 32, false),
                            AstType::uint(64),
                        ),
                    ),
                },
                None,
            ),
            // Out-of-range u64 literal must NOT narrow `a == 0x1_0000_0001u64`.
            AstStmt::new(
                AstStmtKind::If {
                    cond: bin(
                        AstBinaryOp::Eq,
                        v("a", AstType::uint(32)),
                        lit(0x1_0000_0001, 64, false),
                        AstType::Bool,
                    ),
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Assign {
                            lhs: v("r6", AstType::uint(32)),
                            rhs: lit(1, 32, false),
                        },
                        None,
                    )],
                    else_body: None,
                },
                None,
            ),
            // In-range `u64` literal `a == 1u64` narrows to `a == 1`.
            AstStmt::new(
                AstStmtKind::Return(Some(bin(
                    AstBinaryOp::Eq,
                    v("a", AstType::uint(32)),
                    lit(1, 64, false),
                    AstType::Bool,
                ))),
                None,
            ),
        ],
    );
    let (rs, _) = emit_rs_func(&func);
    assert!(rs.contains("r1 = a / b;"), "got:\n{rs}");
    assert!(rs.contains("r2 = sx - 9;"), "got:\n{rs}");
    assert!(rs.contains("r3 = a as u8;"), "got:\n{rs}");
    assert!(rs.contains("arr.add((by & 0x3f) as usize)"), "got:\n{rs}");
    assert!(
        rs.contains("<< 32") && rs.contains("as u32"),
        "shift 32 must stay 64-bit:\n{rs}"
    );
    assert!(
        rs.contains("0x100000001"),
        "out-of-range literal must stay 64-bit:\n{rs}"
    );
    assert!(
        rs.contains("return a == 1;"),
        "in-range literal must narrow:\n{rs}"
    );
}

#[test]
fn rs_flipped_const_loop_guard_and_temp_step_sound() {
    // `i = 0u32; while 10 < i { i = i + 1; }` is NOT `i < 10`; must stay wrapping_add.
    let bad_flip = mk_fn(
        vec![],
        vec![var_decl("i", AstType::uint(32))],
        AstType::uint(32),
        vec![
            AstStmt::new(
                AstStmtKind::While {
                    cond: bin(
                        AstBinaryOp::Lt,
                        lit(10, 32, false),
                        v("i", AstType::uint(32)),
                        AstType::Bool,
                    ),
                    body: vec![AstStmt::new(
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
                    )],
                },
                None,
            ),
            AstStmt::new(AstStmtKind::Return(Some(v("i", AstType::uint(32)))), None),
        ],
    );
    let (rs_bad, _) = emit_rs_func(&bad_flip);
    assert!(
        rs_bad.contains("wrapping_add"),
        "flipped 10 < i must keep wrapping_add:\n{rs_bad}"
    );

    // `i = 0u32; loop { if i == n { return i; } let t = i + 1; i = t; }` proves `i + 1` safe.
    let temp_step = mk_fn(
        vec![var_decl("n", AstType::uint(32))],
        vec![var_decl("i", AstType::uint(32))],
        AstType::uint(32),
        vec![AstStmt::new(
            AstStmtKind::While {
                cond: AstExpr::new(AstExprKind::BoolLit(true), AstType::Bool, None),
                body: vec![
                    AstStmt::new(
                        AstStmtKind::If {
                            cond: bin(
                                AstBinaryOp::Eq,
                                v("i", AstType::uint(32)),
                                v("n", AstType::uint(32)),
                                AstType::Bool,
                            ),
                            then_body: vec![AstStmt::new(
                                AstStmtKind::Return(Some(v("i", AstType::uint(32)))),
                                None,
                            )],
                            else_body: None,
                        },
                        None,
                    ),
                    AstStmt::new(
                        AstStmtKind::VarDecl {
                            var: var_decl("t", AstType::uint(32)),
                            init: Some(bin(
                                AstBinaryOp::Add,
                                v("i", AstType::uint(32)),
                                lit(1, 32, false),
                                AstType::uint(32),
                            )),
                        },
                        None,
                    ),
                    AstStmt::new(
                        AstStmtKind::Assign {
                            lhs: v("i", AstType::uint(32)),
                            rhs: v("t", AstType::uint(32)),
                        },
                        None,
                    ),
                ],
            },
            None,
        )],
    );
    let (rs_ok, _) = emit_rs_func(&temp_step);
    assert!(
        rs_ok.contains("let t = i + 1;"),
        "temp-step counter must prove i + 1 safe:\n{rs_ok}"
    );
}

#[test]
fn c_subint_promo_and_export_sub_ubsan_guard() {
    let bp = AstType::ptr(AstType::uint(8));
    let func = mk_fn(
        vec![
            var_decl("b", AstType::uint(8)),
            var_decl("p", bp.clone()),
            var_decl("n", AstType::uint(64)),
        ],
        vec![
            var_decl("s1", AstType::uint(32)),
            var_decl("s2", AstType::uint(32)),
            var_decl("q", bp.clone()),
        ],
        AstType::Void,
        vec![
            // `(uint32_t)b << 16` safe to peel (`255 << 16` fits in signed `int`).
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("s1", AstType::uint(32)),
                    rhs: bin(
                        AstBinaryOp::Shl,
                        cast(AstType::uint(32), v("b", AstType::uint(8))),
                        lit(16, 32, false),
                        AstType::uint(32),
                    ),
                },
                None,
            ),
            // `(uint32_t)b << 24` MUST keep cast to avoid signed `int` shift-overflow UB.
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("s2", AstType::uint(32)),
                    rhs: bin(
                        AstBinaryOp::Shl,
                        cast(AstType::uint(32), v("b", AstType::uint(8))),
                        lit(24, 32, false),
                        AstType::uint(32),
                    ),
                },
                None,
            ),
            // Dynamic byte-pointer subtraction: clean `p - n` in readable mode, `(uintptr_t)p - n` in export mode.
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("q", bp.clone()),
                    rhs: cast(
                        bp.clone(),
                        bin(
                            AstBinaryOp::Sub,
                            v("p", bp),
                            v("n", AstType::uint(64)),
                            AstType::uint(64),
                        ),
                    ),
                },
                None,
            ),
        ],
    );
    let (c_read, _) = emit_c_func(&func, &PrintCConfig::default());
    assert!(c_read.contains("s1 = b << 16;"), "got:\n{c_read}");
    assert!(c_read.contains("s2 = (uint32_t)b << 24;"), "got:\n{c_read}");
    assert!(c_read.contains("q = p - n;"), "got:\n{c_read}");

    let (c_exp, _) = emit_c_func(
        &func,
        &PrintCConfig {
            unaligned_mem_access: true,
            ..PrintCConfig::default()
        },
    );
    assert!(
        c_exp.contains("(uintptr_t)p - n"),
        "export mode must guard dynamic ptr sub with uintptr_t:\n{c_exp}"
    );
}

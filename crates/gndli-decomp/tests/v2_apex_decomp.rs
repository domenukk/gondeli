//! Offline tests for Gondeli v2-Apex decompiler improvements:
//! - `strip_strict_goto` (fallthrough, jump-over-return, backward-goto loop wrap, tail dup)
//! - AST-printer-driven line wrapping (`<= 160` chars) preserving `SourceMap::is_valid`
//! - `<= RustPrec::Cast` parentheses before `<`, `<=`, `<<`
//! - `StaticStdlibMode::{Keep, Extern, Idiomatic}` F0 `LibraryFid` exemption
//! - Readability passes (128-bit lane collapse, partial-reg masks, sub-32-bit cast preservation,
//!   magic-multiplier divisibility `% 5 == 0`, FourCC hex literal, signed `/ 2`).

use gndli_core::{
    Address, ArchId, Confidence, Endianness, FuncId, Function, ProgramDb, Provenance,
    ProvenanceKind,
};
use gndli_decomp::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp, AstVar,
    DecompileConfig, ExemptionKind, ExportConfig, F0Status, PolishConfig, PrintCConfig,
    StaticStdlibMode, emit_c_func, emit_rs_func, export_tu, polish_ast,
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
        entry: Address::new(gndli_core::AddressSpaceId(0), 0x1000),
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
        Some(Address::new(gndli_core::AddressSpaceId(0), 0x1000)),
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

#[test]
fn strip_strict_goto_folds_jump_over_return_and_backward_loop() {
    let body = vec![
        AstStmt::new(
            AstStmtKind::If {
                cond: AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::Eq,
                        lhs: Box::new(var("x", AstType::uint(32))),
                        rhs: Box::new(AstExpr::int_lit(0, 32, false, None)),
                    },
                    AstType::Bool,
                    None,
                ),
                then_body: vec![AstStmt::new(AstStmtKind::Goto("L_ok".to_string()), None)],
                else_body: None,
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::Return(Some(AstExpr::int_lit(1, 32, false, None))),
            None,
        ),
        AstStmt::new(AstStmtKind::Label("L_ok".to_string()), None),
        AstStmt::new(AstStmtKind::Label("L_loop".to_string()), None),
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: var("x", AstType::uint(32)),
                rhs: AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::Add,
                        lhs: Box::new(var("x", AstType::uint(32))),
                        rhs: Box::new(AstExpr::int_lit(1, 32, false, None)),
                    },
                    AstType::uint(32),
                    None,
                ),
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::If {
                cond: AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::Lt,
                        lhs: Box::new(var("x", AstType::uint(32))),
                        rhs: Box::new(AstExpr::int_lit(10, 32, false, None)),
                    },
                    AstType::Bool,
                    None,
                ),
                then_body: vec![AstStmt::new(AstStmtKind::Goto("L_loop".to_string()), None)],
                else_body: None,
            },
            None,
        ),
        AstStmt::new(AstStmtKind::Return(Some(var("x", AstType::uint(32)))), None),
    ];
    let mut f = mk_func(
        "f",
        AstType::uint(32),
        vec![av("x", AstType::uint(32))],
        vec![],
        body,
    );
    polish_ast(&mut f, None, &PolishConfig::default());
    let (c, sm) = emit_c_func(&f, &PrintCConfig::default());
    assert!(sm.is_valid(c.len()));
    assert!(
        !c.contains("goto "),
        "expected all gotos eliminated, got:\n{c}"
    );
    assert!(
        c.contains("while") || c.contains("do {"),
        "expected structured loop:\n{c}"
    );
}

#[test]
fn rust_printer_parenthesizes_cast_before_lt_le_shl() {
    let cast_x = AstExpr::new(
        AstExprKind::Cast {
            target: AstType::uint(32),
            expr: Box::new(var("x", AstType::uint(64))),
        },
        AstType::uint(32),
        None,
    );
    let cmp_lt = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Lt,
            lhs: Box::new(cast_x.clone()),
            rhs: Box::new(var("y", AstType::uint(32))),
        },
        AstType::Bool,
        None,
    );
    let shl_1 = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Shl,
            lhs: Box::new(cast_x),
            rhs: Box::new(AstExpr::int_lit(1, 32, false, None)),
        },
        AstType::uint(32),
        None,
    );
    let body = vec![
        AstStmt::new(
            AstStmtKind::If {
                cond: cmp_lt,
                then_body: vec![AstStmt::new(AstStmtKind::Return(Some(shl_1)), None)],
                else_body: None,
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::Return(Some(AstExpr::int_lit(0, 32, false, None))),
            None,
        ),
    ];
    let f = mk_func(
        "cast_cmp",
        AstType::uint(32),
        vec![av("x", AstType::uint(64)), av("y", AstType::uint(32))],
        vec![],
        body,
    );
    let (rs, _) = emit_rs_func(&f);
    assert!(
        rs.contains("(x as u32) < y"),
        "missing parens before <: {rs}"
    );
    assert!(
        rs.contains("(x as u32) << 1"),
        "missing parens before <<: {rs}"
    );
}

#[test]
fn line_wrapping_keeps_long_expressions_within_160_chars() {
    let mut acc = var("a0", AstType::uint(64));
    let mut params = vec![av("a0", AstType::uint(64))];
    for i in 1..20u32 {
        let nm = format!("long_operand_{i:02}");
        params.push(av(&nm, AstType::uint(64)));
        acc = AstExpr::new(
            AstExprKind::Binary {
                op: AstBinaryOp::Add,
                lhs: Box::new(acc),
                rhs: Box::new(var(&nm, AstType::uint(64))),
            },
            AstType::uint(64),
            None,
        );
    }
    let body = vec![AstStmt::new(
        AstStmtKind::Return(Some(acc)),
        Some(Address::new(gndli_core::AddressSpaceId(0), 0x1004)),
    )];
    let f = mk_func("sum20", AstType::uint(64), params, vec![], body);
    let (c, sm) = emit_c_func(&f, &PrintCConfig::default());
    assert!(sm.is_valid(c.len()));
    let c_body_max = c.lines().skip(1).map(str::len).max().unwrap_or(0);
    assert!(
        c_body_max <= 160,
        "C line exceeded 160 chars ({c_body_max}):\n{c}"
    );
    let (rs, rsm) = emit_rs_func(&f);
    assert!(rsm.is_valid(rs.len()));
    let rs_body_max = rs.lines().skip(1).map(str::len).max().unwrap_or(0);
    assert!(
        rs_body_max <= 160,
        "Rust line exceeded 160 chars ({rs_body_max}):\n{rs}"
    );
}

#[test]
fn static_stdlib_mode_defaults_to_keep_and_extern_exempts_libc() {
    assert_eq!(
        DecompileConfig::default().static_stdlib_mode,
        StaticStdlibMode::Keep
    );
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance {
        kind: ProvenanceKind::Loader,
        confidence: Confidence(10_000),
        revision: 0,
        source_note: "test".to_string(),
    };
    {
        let mut tx = db.begin();
        tx.put_function(Function::new(
            FuncId(1),
            Address::new(gndli_core::AddressSpaceId(0), 0x1000),
            "strlen",
            prov,
        ))
        .expect("put_function");
        tx.commit().expect("commit");
    }
    let view = db.view();
    let f_strlen = mk_func(
        "strlen",
        AstType::uint(64),
        vec![av("s", AstType::c_str())],
        vec![],
        vec![AstStmt::new(
            AstStmtKind::Return(Some(AstExpr::int_lit(0, 64, false, None))),
            None,
        )],
    );
    let keep = export_tu(
        &view,
        std::slice::from_ref(&f_strlen),
        &ExportConfig::default(),
    )
    .expect("keep");
    assert_eq!(keep.accounting.exported_count(), 1);
    let ext = export_tu(
        &view,
        &[f_strlen],
        &ExportConfig {
            static_stdlib_mode: StaticStdlibMode::Extern,
            ..ExportConfig::default()
        },
    )
    .expect("extern");
    assert_eq!(ext.accounting.exported_count(), 0);
    assert!(ext.accounting.entries.values().any(|e| matches!(
        e.status,
        F0Status::Exempt {
            kind: ExemptionKind::LibraryFid,
            ..
        }
    )));
}

#[test]
fn readability_preserves_narrow_c_promotion_and_folds_magic_mod() {
    // `(uint16_t)((uint16_t)a + (uint16_t)b)` must NOT drop outer `(uint16_t)`.
    let add16 = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs: Box::new(var("a", AstType::uint(16))),
            rhs: Box::new(var("b", AstType::uint(16))),
        },
        AstType::uint(16),
        None,
    );
    let narrow = AstExpr::new(
        AstExprKind::Cast {
            target: AstType::uint(16),
            expr: Box::new(add16),
        },
        AstType::uint(16),
        None,
    );
    let wide = AstExpr::new(
        AstExprKind::Cast {
            target: AstType::uint(32),
            expr: Box::new(narrow),
        },
        AstType::uint(32),
        None,
    );
    // `x * 0xcccccccdU < 0x33333334U` -> `x % 5 == 0`.
    let mod5 = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Lt,
            lhs: Box::new(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Mul,
                    lhs: Box::new(var("x", AstType::uint(32))),
                    rhs: Box::new(AstExpr::int_lit(0xcccc_cccd, 32, false, None)),
                },
                AstType::uint(32),
                None,
            )),
            rhs: Box::new(AstExpr::int_lit(0x3333_3334, 32, false, None)),
        },
        AstType::Bool,
        None,
    );
    let body = vec![
        AstStmt::new(
            AstStmtKind::If {
                cond: mod5,
                then_body: vec![AstStmt::new(
                    AstStmtKind::Return(Some(AstExpr::new(
                        AstExprKind::Unary {
                            op: AstUnaryOp::BitNot,
                            arg: Box::new(wide.clone()),
                        },
                        AstType::uint(32),
                        None,
                    ))),
                    None,
                )],
                else_body: None,
            },
            None,
        ),
        AstStmt::new(AstStmtKind::Return(Some(wide)), None),
    ];
    let mut f = mk_func(
        "promo_mod",
        AstType::uint(32),
        vec![
            av("a", AstType::uint(16)),
            av("b", AstType::uint(16)),
            av("x", AstType::uint(32)),
        ],
        vec![],
        body,
    );
    polish_ast(&mut f, None, &PolishConfig::default());
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(
        c.contains("(uint16_t)(a + b)"),
        "dropped sub-int cast:\n{c}"
    );
    assert!(c.contains("x % 5 == 0"), "did not fold magic mod 5:\n{c}");
}

#[test]
fn audit_305_regressions_all_eight_findings() {
    let a = AstExpr::var("a", AstType::Bool, None);
    let b = AstExpr::var("b", AstType::Bool, None);
    let c = AstExpr::var("c", AstType::Bool, None);
    // MAJOR #1: `(a || b) && c` and `a && (b || c)` must keep parens around `||` in readable Rust.
    let or_ab = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::LogOr,
            lhs: Box::new(a.clone()),
            rhs: Box::new(b.clone()),
        },
        AstType::Bool,
        None,
    );
    let and_lhs = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::LogAnd,
            lhs: Box::new(or_ab.clone()),
            rhs: Box::new(c.clone()),
        },
        AstType::Bool,
        None,
    );
    let and_rhs = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::LogAnd,
            lhs: Box::new(c),
            rhs: Box::new(or_ab),
        },
        AstType::Bool,
        None,
    );
    let f1 = mk_func(
        "and_or",
        AstType::Bool,
        vec![
            av("a", AstType::Bool),
            av("b", AstType::Bool),
            av("c", AstType::Bool),
        ],
        vec![],
        vec![
            AstStmt::new(
                AstStmtKind::If {
                    cond: and_lhs,
                    then_body: vec![AstStmt::new(AstStmtKind::Return(Some(a)), None)],
                    else_body: None,
                },
                None,
            ),
            AstStmt::new(AstStmtKind::Return(Some(and_rhs)), None),
        ],
    );
    let (rs1, _) = emit_rs_func(&f1);
    assert!(
        rs1.contains("(a || b) && c"),
        "lost LHS LogOr parens:\n{rs1}"
    );
    assert!(
        rs1.contains("c && (a || b)"),
        "lost RHS LogOr parens:\n{rs1}"
    );

    // MAJOR #2: `(bool)x` must NOT be treated as 1-bit demand for partial-reg mask stripping.
    let masked = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::BitOr,
            lhs: Box::new(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::BitAnd,
                    lhs: Box::new(var("old", AstType::uint(64))),
                    rhs: Box::new(AstExpr::int_lit(0xffff_ffff_ffff_ff00, 64, false, None)),
                },
                AstType::uint(64),
                None,
            )),
            rhs: Box::new(AstExpr::new(
                AstExprKind::Cast {
                    target: AstType::uint(64),
                    expr: Box::new(var("y", AstType::uint(8))),
                },
                AstType::uint(64),
                None,
            )),
        },
        AstType::uint(64),
        None,
    );
    let mut f2 = mk_func(
        "bool_demand",
        AstType::uint(8),
        vec![av("old", AstType::uint(64)), av("y", AstType::uint(8))],
        vec![av("x", AstType::uint(64))],
        vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: var("x", AstType::uint(64)),
                    rhs: masked,
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::If {
                    cond: AstExpr::new(
                        AstExprKind::Cast {
                            target: AstType::Bool,
                            expr: Box::new(var("x", AstType::uint(64))),
                        },
                        AstType::Bool,
                        None,
                    ),
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Return(Some(AstExpr::int_lit(1, 8, false, None))),
                        None,
                    )],
                    else_body: None,
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Return(Some(AstExpr::new(
                    AstExprKind::Cast {
                        target: AstType::uint(8),
                        expr: Box::new(var("x", AstType::uint(64))),
                    },
                    AstType::uint(8),
                    None,
                ))),
                None,
            ),
        ],
    );
    polish_ast(&mut f2, None, &PolishConfig::default());
    let (c2, _) = emit_c_func(&f2, &PrintCConfig::default());
    assert!(
        c2.contains("0xffffffffffffff00"),
        "dropped upper bits on (bool)x:\n{c2}"
    );

    // MAJOR #4: arithmetic `(int32_t)x >> 31` with unsigned result type must NOT fold to `x / 2`.
    let ashr = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Shr,
            lhs: Box::new(var("x", AstType::sint(32))),
            rhs: Box::new(AstExpr::int_lit(31, 32, false, None)),
        },
        AstType::uint(32),
        None,
    );
    let add_x = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs: Box::new(ashr),
            rhs: Box::new(var("x", AstType::sint(32))),
        },
        AstType::sint(32),
        None,
    );
    let div_cand = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Shr,
            lhs: Box::new(add_x),
            rhs: Box::new(AstExpr::int_lit(1, 32, false, None)),
        },
        AstType::sint(32),
        None,
    );
    let mut f4 = mk_func(
        "no_ashr_div2",
        AstType::sint(32),
        vec![av("x", AstType::sint(32))],
        vec![],
        vec![AstStmt::new(AstStmtKind::Return(Some(div_cand)), None)],
    );
    polish_ast(&mut f4, None, &PolishConfig::default());
    let (c4, _) = emit_c_func(&f4, &PrintCConfig::default());
    assert!(
        !c4.contains("/ 2"),
        "falsely folded arithmetic >> 31:\n{c4}"
    );

    // MAJOR #5: `((x & ~u64::MAX) | (int32_t)y) & u64::MAX` must NOT drop `& u64::MAX`.
    let hi_mask = u128::MAX ^ u128::from(u64::MAX);
    let signed_or = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::BitAnd,
            lhs: Box::new(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::BitOr,
                    lhs: Box::new(AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::BitAnd,
                            lhs: Box::new(var("x", AstType::uint(128))),
                            rhs: Box::new(AstExpr::int_lit(hi_mask, 128, false, None)),
                        },
                        AstType::uint(128),
                        None,
                    )),
                    rhs: Box::new(var("y", AstType::sint(32))),
                },
                AstType::uint(128),
                None,
            )),
            rhs: Box::new(AstExpr::int_lit(u128::from(u64::MAX), 128, false, None)),
        },
        AstType::uint(128),
        None,
    );
    let mut f5 = mk_func(
        "keep_u64_mask",
        AstType::uint(128),
        vec![av("x", AstType::uint(128)), av("y", AstType::sint(32))],
        vec![],
        vec![AstStmt::new(AstStmtKind::Return(Some(signed_or)), None)],
    );
    polish_ast(&mut f5, None, &PolishConfig::default());
    let (c5, _) = emit_c_func(&f5, &PrintCConfig::default());
    assert!(
        c5.contains("18446744073709551615") || c5.contains("0xffffffffffffffff"),
        "dropped u64 mask on signed y:\n{c5}"
    );

    // MAJOR #6: `(uint8_t)((uint32_t)x - 1) < 1` must NOT fold to `x == 1`.
    let sub1 = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Sub,
            lhs: Box::new(var("x", AstType::uint(32))),
            rhs: Box::new(AstExpr::int_lit(1, 32, false, None)),
        },
        AstType::uint(32),
        None,
    );
    let narrow_sub = AstExpr::new(
        AstExprKind::Cast {
            target: AstType::uint(8),
            expr: Box::new(sub1),
        },
        AstType::uint(8),
        None,
    );
    let lt1 = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Lt,
            lhs: Box::new(narrow_sub),
            rhs: Box::new(AstExpr::int_lit(1, 8, false, None)),
        },
        AstType::Bool,
        None,
    );
    let mut f6 = mk_func(
        "keep_narrow_sub",
        AstType::Bool,
        vec![av("x", AstType::uint(32))],
        vec![],
        vec![AstStmt::new(AstStmtKind::Return(Some(lt1)), None)],
    );
    polish_ast(&mut f6, None, &PolishConfig::default());
    let (c6, _) = emit_c_func(&f6, &PrintCConfig::default());
    assert!(
        !c6.contains("x == 1"),
        "falsely folded narrowing (u8)(x - 1) < 1:\n{c6}"
    );

    // MAJOR #3 & MINOR #7: `intrinsic_vpsllw` keeps `v` prefix and masks lane to `uint16_t`.
    let db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let view = db.view();
    let call_v = AstExpr::new(
        AstExprKind::Call {
            callee: Box::new(AstExpr::new(
                AstExprKind::Global {
                    name: "intrinsic_vpsllw".to_string(),
                    addr: Address::default(),
                },
                AstType::Void,
                None,
            )),
            args: vec![var("v", AstType::uint(128)), var("c", AstType::uint(64))],
            target_addr: None,
        },
        AstType::uint(128),
        None,
    );
    let fv = mk_func(
        "use_vpsllw",
        AstType::uint(128),
        vec![av("v", AstType::uint(128)), av("c", AstType::uint(64))],
        vec![],
        vec![AstStmt::new(AstStmtKind::Return(Some(call_v)), None)],
    );
    let tu = export_tu(&view, &[fv], &ExportConfig::default()).expect("export");
    assert!(
        tu.source.contains("unsigned __int128 intrinsic_vpsllw("),
        "missing v-prefixed name:\n{}",
        tu.source
    );
    assert!(
        tu.source.contains("(uint16_t)((uint32_t)(uint16_t)"),
        "missing uint16_t lane mask:\n{}",
        tu.source
    );

    // MINOR #8: `AddrOf(Global(fn_sym))` parenthesized before `<` when rendered as `foo as *const ()`.
    let mut opts = gndli_decomp::PrintRsOptions::default();
    opts.fn_syms.insert("foo".to_string());
    let fn_ptr = AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg: Box::new(AstExpr::new(
                AstExprKind::Global {
                    name: "foo".to_string(),
                    addr: Address::default(),
                },
                AstType::Void,
                None,
            )),
        },
        AstType::const_ptr(AstType::Void),
        None,
    );
    let f8 = mk_func(
        "fn_ptr_lt",
        AstType::Bool,
        vec![av("p", AstType::const_ptr(AstType::Void))],
        vec![],
        vec![AstStmt::new(
            AstStmtKind::Return(Some(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Lt,
                    lhs: Box::new(fn_ptr),
                    rhs: Box::new(var("p", AstType::const_ptr(AstType::Void))),
                },
                AstType::Bool,
                None,
            ))),
            None,
        )],
    );
    let (rs8, _) = gndli_decomp::emit_rs_func_with_opts(&f8, &opts);
    assert!(
        rs8.contains("(foo as *const ())") && !rs8.contains("foo as *const () <"),
        "missing parens around fn-ptr `as` before <:\n{rs8}"
    );
}

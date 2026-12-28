//! Offline unit tests for Gondeli v2-Ultra decompiler passes: 3-tier Rust goto lowering
//! (zero `/* goto */` comments, backward-label break/continue non-capture, Tier C flattening,
//! shift widening fix) and C11 polish passes (compound assigns, hex/char literals, decl sinking).

use gndli_core::{Address, ArchId, Endianness, ProgramDb};
use gndli_decomp::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstVar,
    ExportRsOptions, PolishConfig, PrintCConfig, emit_c_func, emit_rs_func, export_rs_tu,
    polish_ast,
};

fn base_func(name: &str, ret_ty: AstType, locals: Vec<AstVar>, body: Vec<AstStmt>) -> AstFunc {
    AstFunc {
        name: name.to_string(),
        original_name: name.to_string(),
        entry: Address::default(),
        ret_ty,
        ret_type_id: None,
        params: vec![AstVar {
            name: "n".to_string(),
            ty: AstType::uint(32),
            type_id: None,
            stack_offset: None,
        }],
        variadic: false,
        locals,
        body,
        lifted_op_count: 10,
        calling_conv: None,
        arity_mismatch_count: 0,
    }
}

#[test]
fn rust_goto_lower_zero_comments_for_forward_and_irreducible() {
    let body = vec![
        AstStmt::new(
            AstStmtKind::If {
                cond: AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::Eq,
                        lhs: Box::new(AstExpr::var("n", AstType::uint(32), None)),
                        rhs: Box::new(AstExpr::int_lit(1, 32, false, None)),
                    },
                    AstType::Bool,
                    None,
                ),
                then_body: vec![AstStmt::new(AstStmtKind::Goto("L_end".into()), None)],
                else_body: Some(vec![
                    AstStmt::new(AstStmtKind::Label("L_mid".into()), None),
                    AstStmt::new(
                        AstStmtKind::Return(Some(AstExpr::int_lit(7, 32, false, None))),
                        None,
                    ),
                ]),
            },
            None,
        ),
        AstStmt::new(AstStmtKind::Goto("L_mid".into()), None),
        AstStmt::new(AstStmtKind::Label("L_end".into()), None),
        AstStmt::new(
            AstStmtKind::Return(Some(AstExpr::int_lit(42, 32, false, None))),
            None,
        ),
    ];
    let f = base_func("irred", AstType::uint(32), Vec::new(), body);
    let (rs, _) = emit_rs_func(&f);
    assert!(!rs.contains("/* goto"), "unexpected goto comment:\n{rs}");
    assert!(
        rs.contains("'b_L_end:") && rs.contains("return 7;") && rs.contains("return 42;"),
        "expected structured labeled block / return inlining:\n{rs}"
    );
}

#[test]
fn rust_export_widens_shift_and_emits_edition_2024() {
    // `(n as u32 * 0x8421085u64) >> 32` must widen before `wrapping_shr(32)`.
    let mul = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Mul,
            lhs: Box::new(AstExpr::var("n", AstType::uint(32), None)),
            rhs: Box::new(AstExpr::int_lit(0x0842_1085, 32, false, None)),
        },
        AstType::uint(32),
        None,
    );
    let shr = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Shr,
            lhs: Box::new(mul),
            rhs: Box::new(AstExpr::int_lit(32, 32, false, None)),
        },
        AstType::uint(32),
        None,
    );
    let f = base_func(
        "shift_hi",
        AstType::uint(32),
        vec![AstVar {
            name: "stack_frame".into(),
            ty: AstType::Array {
                elem: Box::new(AstType::uint(8)),
                len: 64,
            },
            type_id: None,
            stack_offset: None,
        }],
        vec![AstStmt::new(AstStmtKind::Return(Some(shr)), None)],
    );
    let db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let tu = export_rs_tu(&db.view(), &[f], &ExportRsOptions::default()).unwrap();
    assert!(
        tu.source.contains("[0u8; 64]"),
        "expected [0u8; 64]:\n{}",
        tu.source
    );
    assert!(
        tu.source.contains("as u64)).wrapping_shr(32u32)"),
        "expected u64 widening:\n{}",
        tu.source
    );
    assert!(
        tu.source.contains("#[unsafe(no_mangle)]"),
        "expected Edition 2024 no_mangle:\n{}",
        tu.source
    );
    assert!(!tu.source.contains("/* goto"));
}

#[test]
fn c11_polish_compound_assign_and_decl_sinking() {
    let mut f = base_func(
        "counter",
        AstType::uint(32),
        vec![
            AstVar {
                name: "var_1".into(),
                ty: AstType::uint(32),
                type_id: None,
                stack_offset: None,
            },
            AstVar {
                name: "var_2".into(),
                ty: AstType::uint(32),
                type_id: None,
                stack_offset: None,
            },
        ],
        vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: AstExpr::var("var_1", AstType::uint(32), None),
                    rhs: AstExpr::int_lit(0, 32, false, None),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: AstExpr::var("var_2", AstType::uint(32), None),
                    rhs: AstExpr::int_lit(0, 32, false, None),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::While {
                    cond: AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::Lt,
                            lhs: Box::new(AstExpr::var("var_2", AstType::uint(32), None)),
                            rhs: Box::new(AstExpr::var("n", AstType::uint(32), None)),
                        },
                        AstType::Bool,
                        None,
                    ),
                    body: vec![
                        AstStmt::new(
                            AstStmtKind::Assign {
                                lhs: AstExpr::var("var_1", AstType::uint(32), None),
                                rhs: AstExpr::new(
                                    AstExprKind::Binary {
                                        op: AstBinaryOp::Add,
                                        lhs: Box::new(AstExpr::var(
                                            "var_1",
                                            AstType::uint(32),
                                            None,
                                        )),
                                        rhs: Box::new(AstExpr::var(
                                            "var_2",
                                            AstType::uint(32),
                                            None,
                                        )),
                                    },
                                    AstType::uint(32),
                                    None,
                                ),
                            },
                            None,
                        ),
                        AstStmt::new(
                            AstStmtKind::Assign {
                                lhs: AstExpr::var("var_2", AstType::uint(32), None),
                                rhs: AstExpr::new(
                                    AstExprKind::Binary {
                                        op: AstBinaryOp::Add,
                                        lhs: Box::new(AstExpr::var(
                                            "var_2",
                                            AstType::uint(32),
                                            None,
                                        )),
                                        rhs: Box::new(AstExpr::int_lit(1, 32, false, None)),
                                    },
                                    AstType::uint(32),
                                    None,
                                ),
                            },
                            None,
                        ),
                    ],
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Return(Some(AstExpr::var("var_1", AstType::uint(32), None))),
                None,
            ),
        ],
    );
    polish_ast(&mut f, None, &PolishConfig::default());
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(
        c.contains("for (uint32_t i = 0; i < n; ++i)"),
        "expected clean for loop:\n{c}"
    );
    assert!(c.contains("var_1 += i;"), "expected compound assign:\n{c}");
}

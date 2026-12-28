// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unit regression tests for `#1002` soundness audit fixes across display passes and SM lowering.

use gndli_core::{Address, ArchId, Endianness, FieldDef, ProgramDb, TypeDef};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp, AstVar,
};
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

fn deref(arg: AstExpr, ty: AstType) -> AstExpr {
    AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg: Box::new(arg),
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

#[test]
fn review_1002_major1_indexed_alias_invalidation_and_purity() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let s_id = {
        let mut tx = db.begin();
        let u32_id = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: false,
            })
            .expect("intern u32");
        let arr_id = tx
            .intern_type(TypeDef::Array {
                elem: u32_id,
                len: 8,
            })
            .expect("intern array");
        let t = tx
            .intern_type(TypeDef::Struct {
                name: "S".to_string(),
                fields: vec![FieldDef {
                    name: "items".to_string(),
                    ty: arr_id,
                    offset: 0,
                }],
                size: 32,
                align: 4,
                is_packed: false,
            })
            .expect("intern struct");
        tx.commit().expect("commit");
        t
    };
    let s_ptr = AstType::ptr(AstType::Named {
        kind: "struct".to_string(),
        name: "S".to_string(),
        type_id: Some(s_id),
    });
    let u8p = AstType::ptr(AstType::uint(8));
    // `p = base + idx * 4; if (flag) { idx = 99; out = *(u32 *)p; }`
    let mut func = mk_fn(
        vec![
            vd("base", s_ptr.clone()),
            vd("idx", AstType::uint(64)),
            vd("flag", AstType::Bool),
        ],
        vec![vd("out", AstType::uint(32))],
        AstType::uint(32),
        vec![
            AstStmt::new(
                AstStmtKind::VarDecl {
                    var: vd("p", u8p.clone()),
                    init: Some(cast(
                        u8p.clone(),
                        bin(
                            AstBinaryOp::Add,
                            cast(AstType::uint(64), v("base", s_ptr)),
                            bin(
                                AstBinaryOp::Mul,
                                v("idx", AstType::uint(64)),
                                lit(4, 64, false),
                                AstType::uint(64),
                            ),
                            AstType::uint(64),
                        ),
                    )),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::If {
                    cond: v("flag", AstType::Bool),
                    then_body: vec![
                        AstStmt::new(
                            AstStmtKind::Assign {
                                lhs: v("idx", AstType::uint(64)),
                                rhs: lit(99, 64, false),
                            },
                            None,
                        ),
                        AstStmt::new(
                            AstStmtKind::Assign {
                                lhs: v("out", AstType::uint(32)),
                                rhs: deref(v("p", u8p), AstType::uint(32)),
                            },
                            None,
                        ),
                    ],
                    else_body: None,
                },
                None,
            ),
            AstStmt::new(AstStmtKind::Return(Some(v("out", AstType::uint(32)))), None),
        ],
    );
    crate::display_ptr_opt::refine_ptr_pre_struct(&mut func, &db.view());
    let (c, _) = emit_c_func(&func, &PrintCConfig::default());
    assert!(
        c.contains("*(uint32_t *)p") || c.contains("uint8_t *p ="),
        "alias must not be substituted past idx mutation:\n{c}"
    );
}

#[test]
fn review_1002_major2_major3_major4_major9_soundness() {
    let db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let view = db.view();
    // MAJOR-2: `uint32_t v = 0xffffffc8; return (uint64_t)(v + 8);` must NOT retype `v` to `int32_t`.
    let mut f2 = mk_fn(
        vec![],
        vec![vd("s", AstType::sint(32))],
        AstType::uint(64),
        vec![
            AstStmt::new(
                AstStmtKind::VarDecl {
                    var: vd("x", AstType::uint(32)),
                    init: Some(lit(0xffff_ffc8, 32, false)),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("s", AstType::sint(32)),
                    rhs: cast(AstType::sint(32), v("x", AstType::uint(32))),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Return(Some(cast(
                    AstType::uint(64),
                    bin(
                        AstBinaryOp::Add,
                        v("x", AstType::uint(32)),
                        lit(8, 32, false),
                        AstType::uint(32),
                    ),
                ))),
                None,
            ),
        ],
    );
    crate::display_ptr_opt::refine_ptr_post_struct(&mut f2, &view);
    let (c2, _) = emit_c_func(&f2, &PrintCConfig::default());
    assert!(
        c2.contains("uint32_t x ="),
        "MAJOR-2: must not retype x to int32_t when x + 8 widens to uint64_t:\n{c2}"
    );

    // MAJOR-3: derived stack_frame pointer escaping into `foo(p0)` must prevent dropping `*p1 = 42`.
    let sf_ty = AstType::Array {
        elem: Box::new(AstType::uint(8)),
        len: 64,
    };
    let u32p = AstType::ptr(AstType::uint(32));
    let mut f3 = mk_fn(
        vec![],
        vec![vd("stack_frame", sf_ty.clone())],
        AstType::Void,
        vec![
            AstStmt::new(
                AstStmtKind::VarDecl {
                    var: vd("p0", u32p.clone()),
                    init: Some(cast(
                        u32p.clone(),
                        bin(
                            AstBinaryOp::Add,
                            v("stack_frame", sf_ty.clone()),
                            lit(0, 64, false),
                            AstType::uint(64),
                        ),
                    )),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::VarDecl {
                    var: vd("p1", u32p.clone()),
                    init: Some(cast(
                        u32p.clone(),
                        bin(
                            AstBinaryOp::Add,
                            v("stack_frame", sf_ty),
                            lit(16, 64, false),
                            AstType::uint(64),
                        ),
                    )),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: deref(v("p1", u32p.clone()), AstType::uint(32)),
                    rhs: lit(42, 32, false),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Expr(AstExpr::new(
                    AstExprKind::Call {
                        callee: Box::new(AstExpr::new(
                            AstExprKind::Global {
                                name: "foo".to_string(),
                                addr: Address::new(gndli_core::DEFAULT_RAM_SPACE, 0x2000),
                            },
                            AstType::Void,
                            None,
                        )),
                        args: vec![v("p0", u32p)],
                        target_addr: None,
                    },
                    AstType::Void,
                    None,
                )),
                None,
            ),
        ],
    );
    crate::display_spill_opt::drop_dead_stack_frame_spills(&mut f3, 8);
    let (c3, _) = emit_c_func(&f3, &PrintCConfig::default());
    assert!(
        c3.contains("*p1 = 42;"),
        "MAJOR-3: escaped derived pointer p0 must keep *p1 = 42:\n{c3}"
    );

    // MAJOR-4: `while (cond) { c = 0; if (a) c = (c & ~0xff) | b1; else c = (c & ~0xff) | b2; if (!(u8)c) {} } return c;`
    let mut f4 = mk_fn(
        vec![
            vd("cond", AstType::Bool),
            vd("a", AstType::Bool),
            vd("b1", AstType::Bool),
            vd("b2", AstType::Bool),
        ],
        vec![vd("c", AstType::uint(64))],
        AstType::uint(64),
        vec![
            AstStmt::new(
                AstStmtKind::While {
                    cond: v("cond", AstType::Bool),
                    body: vec![
                        AstStmt::new(
                            AstStmtKind::Assign {
                                lhs: v("c", AstType::uint(64)),
                                rhs: lit(0, 64, false),
                            },
                            None,
                        ),
                        AstStmt::new(
                            AstStmtKind::If {
                                cond: v("a", AstType::Bool),
                                then_body: vec![AstStmt::new(
                                    AstStmtKind::Assign {
                                        lhs: v("c", AstType::uint(64)),
                                        rhs: bin(
                                            AstBinaryOp::BitOr,
                                            bin(
                                                AstBinaryOp::BitAnd,
                                                v("c", AstType::uint(64)),
                                                lit(0xffff_ffff_ffff_ff00, 64, false),
                                                AstType::uint(64),
                                            ),
                                            cast(AstType::uint(8), v("b1", AstType::Bool)),
                                            AstType::uint(64),
                                        ),
                                    },
                                    None,
                                )],
                                else_body: Some(vec![AstStmt::new(
                                    AstStmtKind::Assign {
                                        lhs: v("c", AstType::uint(64)),
                                        rhs: bin(
                                            AstBinaryOp::BitOr,
                                            bin(
                                                AstBinaryOp::BitAnd,
                                                v("c", AstType::uint(64)),
                                                lit(0xffff_ffff_ffff_ff00, 64, false),
                                                AstType::uint(64),
                                            ),
                                            cast(AstType::uint(8), v("b2", AstType::Bool)),
                                            AstType::uint(64),
                                        ),
                                    },
                                    None,
                                )]),
                            },
                            None,
                        ),
                        AstStmt::new(
                            AstStmtKind::If {
                                cond: cast(AstType::uint(8), v("c", AstType::uint(64))),
                                then_body: vec![],
                                else_body: None,
                            },
                            None,
                        ),
                    ],
                },
                None,
            ),
            AstStmt::new(AstStmtKind::Return(Some(v("c", AstType::uint(64)))), None),
        ],
    );
    crate::display_cf_opt::strip_if_else_partial_rmw(&mut f4);
    let (c4, _) = emit_c_func(&f4, &PrintCConfig::default());
    assert!(
        !c4.contains("cmp_1"),
        "MAJOR-4: c is live after non-infinite while loop exit, must not rewrite:\n{c4}"
    );
}

#[test]
fn review_1002_major5_major6_major7_major8_and_m1() {
    // MAJOR-5a: `(((0xffu8 as i8) as u32) >> 1) as u8` must NOT narrow to `x >> 1`.
    let x_u8 = v("x", AstType::uint(8));
    let f5 = mk_fn(
        vec![
            vd("x", AstType::uint(8)),
            vd("y", AstType::uint(8)),
            vd("arr", AstType::ptr(AstType::uint(8))),
            vd("vp", AstType::ptr(AstType::uint(8))),
        ],
        vec![
            vd("r_shr", AstType::uint(8)),
            vd("r_idx", AstType::uint(8)),
            vd("r_prec", AstType::uint(8)),
            vd("r_void", AstType::ptr(AstType::Void)),
        ],
        AstType::Bool,
        vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("r_shr", AstType::uint(8)),
                    rhs: cast(
                        AstType::uint(8),
                        bin(
                            AstBinaryOp::Shr,
                            cast(AstType::uint(32), cast(AstType::sint(8), x_u8.clone())),
                            lit(1, 32, false),
                            AstType::uint(32),
                        ),
                    ),
                },
                None,
            ),
            // MAJOR-5b: `arr[((x | y) as u32) & 0x3f]` must parenthesize `(x | y)`.
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("r_idx", AstType::uint(8)),
                    rhs: AstExpr::new(
                        AstExprKind::Index {
                            base: Box::new(v("arr", AstType::ptr(AstType::uint(8)))),
                            index: Box::new(bin(
                                AstBinaryOp::BitAnd,
                                cast(
                                    AstType::uint(32),
                                    bin(
                                        AstBinaryOp::BitOr,
                                        x_u8.clone(),
                                        v("y", AstType::uint(8)),
                                        AstType::uint(8),
                                    ),
                                ),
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
            // MAJOR-5c: `(((x | y) & 0xffu32) as u8) & 1u8` must parenthesize `(x | y)`.
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("r_prec", AstType::uint(8)),
                    rhs: bin(
                        AstBinaryOp::BitAnd,
                        cast(
                            AstType::uint(8),
                            bin(
                                AstBinaryOp::BitAnd,
                                cast(
                                    AstType::uint(32),
                                    bin(
                                        AstBinaryOp::BitOr,
                                        x_u8.clone(),
                                        v("y", AstType::uint(8)),
                                        AstType::uint(8),
                                    ),
                                ),
                                lit(0xff, 32, false),
                                AstType::uint(32),
                            ),
                        ),
                        lit(1, 8, false),
                        AstType::uint(8),
                    ),
                },
                None,
            ),
            // M1: `*mut u8` -> `*mut ()` emits explicit `.cast::<()>()`.
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("r_void", AstType::ptr(AstType::Void)),
                    rhs: cast(
                        AstType::ptr(AstType::Void),
                        v("vp", AstType::ptr(AstType::uint(8))),
                    ),
                },
                None,
            ),
            // MAJOR-6: `(x_i8 as i64) < 5u64` must NOT narrow to signed `i8 < 5`.
            AstStmt::new(
                AstStmtKind::Return(Some(bin(
                    AstBinaryOp::Lt,
                    cast(AstType::sint(64), cast(AstType::sint(8), x_u8)),
                    lit(5, 64, false),
                    AstType::Bool,
                ))),
                None,
            ),
        ],
    );
    let (rs, _) = emit_rs_func(&f5);
    assert!(
        rs.contains("as i8") && rs.contains("as u32"),
        "MAJOR-5a: i8 sign-extension before shr must stay:\n{rs}"
    );
    assert!(
        rs.contains("((x | y) & 0x3f) as usize"),
        "MAJOR-5b: precedence parens around (x | y) in narrowed usize:\n{rs}"
    );
    assert!(
        rs.contains("(x | y) as u8 & 1")
            || rs.contains("((x | y) & 1)")
            || rs.contains("(x | y) & 1"),
        "MAJOR-5c: precedence parens around (x | y) when stripping & 0xff:\n{rs}"
    );
    assert!(
        !rs.contains("r_prec = x | y & 1;"),
        "MAJOR-5c: broken precedence:\n{rs}"
    );
    assert!(
        rs.contains("vp.cast::<()>()"),
        "M1: explicit turbofish .cast::<()>():\n{rs}"
    );
    assert!(
        rs.contains("as u64") && rs.contains("< 5"),
        "MAJOR-6: unsigned comparison must not flip to signed i8 < 5:\n{rs}"
    );

    // MAJOR-8: `(uint64_t)(((uint32_t)b >> 1) - 10)` and `((uint32_t)b << 20) << 4` must keep `(uint32_t)`.
    let f8 = mk_fn(
        vec![
            vd("b", AstType::uint(8)),
            vd("arr", AstType::ptr(AstType::uint(8))),
        ],
        vec![
            vd("w1", AstType::uint(64)),
            vd("w2", AstType::uint(32)),
            vd("w3", AstType::uint(8)),
        ],
        AstType::Void,
        vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("w1", AstType::uint(64)),
                    rhs: cast(
                        AstType::uint(64),
                        bin(
                            AstBinaryOp::Sub,
                            bin(
                                AstBinaryOp::Shr,
                                cast(AstType::uint(32), v("b", AstType::uint(8))),
                                lit(1, 32, false),
                                AstType::uint(32),
                            ),
                            lit(10, 32, false),
                            AstType::uint(32),
                        ),
                    ),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("w2", AstType::uint(32)),
                    rhs: bin(
                        AstBinaryOp::Shl,
                        bin(
                            AstBinaryOp::Shl,
                            cast(AstType::uint(32), v("b", AstType::uint(8))),
                            lit(20, 32, false),
                            AstType::uint(32),
                        ),
                        lit(4, 32, false),
                        AstType::uint(32),
                    ),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("w3", AstType::uint(8)),
                    rhs: AstExpr::new(
                        AstExprKind::Index {
                            base: Box::new(v("arr", AstType::ptr(AstType::uint(8)))),
                            index: Box::new(bin(
                                AstBinaryOp::Shr,
                                cast(AstType::uint(32), v("b", AstType::uint(8))),
                                lit(2, 32, false),
                                AstType::uint(32),
                            )),
                        },
                        AstType::uint(8),
                        None,
                    ),
                },
                None,
            ),
        ],
    );
    let (c8, _) = emit_c_func(&f8, &PrintCConfig::default());
    assert!(
        c8.contains("(uint32_t)b >> 1"),
        "MAJOR-8: sub-int shift feeding subtraction must keep (uint32_t):\n{c8}"
    );
    assert!(
        c8.contains("(uint32_t)b << 20"),
        "MAJOR-8: chained shift must keep (uint32_t):\n{c8}"
    );
    assert!(
        c8.contains("arr[b >> 2]"),
        "MAJOR-8: safe array-index shift still peels (uint32_t):\n{c8}"
    );

    // MAJOR-7d: truncating `let t: u32 = i_u64 + 1; i_u64 = t;` must NOT prove `i_u64 + 1` safe.
    let f7 = mk_fn(
        vec![vd("n", AstType::uint(64))],
        vec![vd("i", AstType::uint(64))],
        AstType::uint(64),
        vec![AstStmt::new(
            AstStmtKind::While {
                cond: AstExpr::new(AstExprKind::BoolLit(true), AstType::Bool, None),
                body: vec![
                    AstStmt::new(
                        AstStmtKind::If {
                            cond: bin(
                                AstBinaryOp::Eq,
                                v("i", AstType::uint(64)),
                                v("n", AstType::uint(64)),
                                AstType::Bool,
                            ),
                            then_body: vec![AstStmt::new(
                                AstStmtKind::Return(Some(v("i", AstType::uint(64)))),
                                None,
                            )],
                            else_body: None,
                        },
                        None,
                    ),
                    AstStmt::new(
                        AstStmtKind::VarDecl {
                            var: vd("t", AstType::uint(32)),
                            init: Some(bin(
                                AstBinaryOp::Add,
                                v("i", AstType::uint(64)),
                                lit(1, 64, false),
                                AstType::uint(64),
                            )),
                        },
                        None,
                    ),
                    AstStmt::new(
                        AstStmtKind::Assign {
                            lhs: v("i", AstType::uint(64)),
                            rhs: v("t", AstType::uint(32)),
                        },
                        None,
                    ),
                ],
            },
            None,
        )],
    );
    let (rs7, _) = emit_rs_func_with_opts(
        &f7,
        &PrintRsOptions {
            wrap_unsafe: true,
            exact_wrapping: false,
            ..PrintRsOptions::default()
        },
    );
    assert!(
        rs7.contains("wrapping_add"),
        "MAJOR-7d: truncating u32 temp must keep wrapping_add on u64:\n{rs7}"
    );
}

#[test]
fn review_1002_major7abc_major9a_major10_and_m6() {
    use crate::rust_goto_lower::RsStmt;
    // MAJOR-9a: `uint64_t t = (p + 15) & !7; q = p; p = (u32 *)t; t = 5; return t;`
    // must NOT delete `VarDecl t`!
    let u32p = AstType::ptr(AstType::uint(32));
    let mut f9 = mk_fn(
        vec![vd("p", u32p.clone())],
        vec![vd("q", u32p.clone())],
        AstType::uint(64),
        vec![
            AstStmt::new(
                AstStmtKind::VarDecl {
                    var: vd("t", AstType::uint(64)),
                    init: Some(bin(
                        AstBinaryOp::BitAnd,
                        bin(
                            AstBinaryOp::Add,
                            cast(AstType::uint(64), v("p", u32p.clone())),
                            lit(15, 64, false),
                            AstType::uint(64),
                        ),
                        lit(0xffff_ffff_ffff_fff8, 64, false),
                        AstType::uint(64),
                    )),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("q", u32p.clone()),
                    rhs: v("p", u32p.clone()),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("p", u32p.clone()),
                    rhs: cast(u32p, v("t", AstType::uint(64))),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v("t", AstType::uint(64)),
                    rhs: lit(5, 64, false),
                },
                None,
            ),
            AstStmt::new(AstStmtKind::Return(Some(v("t", AstType::uint(64)))), None),
        ],
    );
    crate::display_spill_opt::inline_single_use_ptr_align(&mut f9, 64);
    let (c9, _) = emit_c_func(&f9, &PrintCConfig::default());
    assert!(
        c9.contains("uint64_t t ="),
        "MAJOR-9a: reassigned VarDecl t must not be deleted:\n{c9}"
    );

    // MAJOR-10: `ast_within_depth` fails closed on deeply nested `Block`s.
    let mut deep = AstStmt::new(AstStmtKind::Block(vec![]), None);
    for _ in 0..crate::ast::MAX_AST_DEPTH {
        deep = AstStmt::new(AstStmtKind::Block(vec![deep]), None);
    }
    assert!(
        !crate::display_ptr_opt::ast_within_depth(&[deep]),
        "MAJOR-10: ast_within_depth must fail closed at MAX_AST_DEPTH"
    );

    // M6: `rewrite_sm_target_to_break` fails closed past depth 128.
    let mut rdeep = RsStmt::SetStateContinue(1);
    for _ in 0..140 {
        rdeep = RsStmt::Block(vec![rdeep]);
    }
    assert!(
        !crate::rust_sm_util::rewrite_sm_target_to_break(&mut [rdeep], 1, "lbl", 0),
        "M6: rewrite_sm_target_to_break must fail closed past depth 128"
    );

    // MAJOR-7a/b: `v = 256u64; loop { t = v as i8; v = t - 1; if t == 1 { if flag { continue; } return; } }`
    // must keep `wrapping_sub`.
    let f7a = mk_fn(
        vec![vd("flag", AstType::Bool)],
        vec![vd("t", AstType::sint(8))],
        AstType::Void,
        vec![
            AstStmt::new(
                AstStmtKind::VarDecl {
                    var: vd("n", AstType::uint(64)),
                    init: Some(lit(256, 64, false)),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::While {
                    cond: AstExpr::new(AstExprKind::BoolLit(true), AstType::Bool, None),
                    body: vec![
                        AstStmt::new(
                            AstStmtKind::Assign {
                                lhs: v("t", AstType::sint(8)),
                                rhs: cast(AstType::sint(8), v("n", AstType::uint(64))),
                            },
                            None,
                        ),
                        AstStmt::new(
                            AstStmtKind::Assign {
                                lhs: v("n", AstType::uint(64)),
                                rhs: bin(
                                    AstBinaryOp::Sub,
                                    cast(AstType::uint(64), v("t", AstType::sint(8))),
                                    lit(1, 64, false),
                                    AstType::uint(64),
                                ),
                            },
                            None,
                        ),
                        AstStmt::new(
                            AstStmtKind::If {
                                cond: bin(
                                    AstBinaryOp::Eq,
                                    v("t", AstType::sint(8)),
                                    lit(1, 8, true),
                                    AstType::Bool,
                                ),
                                then_body: vec![
                                    AstStmt::new(
                                        AstStmtKind::If {
                                            cond: v("flag", AstType::Bool),
                                            then_body: vec![AstStmt::new(
                                                AstStmtKind::Continue,
                                                None,
                                            )],
                                            else_body: None,
                                        },
                                        None,
                                    ),
                                    AstStmt::new(AstStmtKind::Return(None), None),
                                ],
                                else_body: None,
                            },
                            None,
                        ),
                        AstStmt::new(
                            AstStmtKind::Assign {
                                lhs: v("n", AstType::uint(64)),
                                rhs: bin(
                                    AstBinaryOp::Sub,
                                    v("n", AstType::uint(64)),
                                    lit(1, 64, false),
                                    AstType::uint(64),
                                ),
                            },
                            None,
                        ),
                    ],
                },
                None,
            ),
        ],
    );
    let (rs7a, _) = emit_rs_func(&f7a);
    assert!(
        rs7a.contains("wrapping_sub"),
        "MAJOR-7a/b: narrow/escaping countdown must keep wrapping_sub:\n{rs7a}"
    );
}

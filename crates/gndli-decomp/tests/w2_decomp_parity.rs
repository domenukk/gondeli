// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline regression tests for Wave-2 decompiler parity & readability (`#428`):
//! - `stdlib_archive` (`lookup_stdlib_entry`, `classify_crt_boilerplate`, `classify_user_op`)
//! - `vtable_promote::promote_vtable_calls` (typed cursor + structural layout fallback)
//! - `ast_struct_opt` (common-head hoist, nested-`if` identical-`else` collapse, leading loop split)
//! - Split 64-bit add-with-carry high-word collapse
//! - C11 `printf` `%x` hex formatting, `NULL` pointer-cast literal, byte-ptr indexing
//! - Rust OOB `&arr[len]` -> `arr.as_mut_ptr().wrapping_add(len)` and `ast_switch` trailing pin.

#![forbid(unsafe_code)]

use gndli_core::{
    Address, ArchId, DEFAULT_RAM_SPACE, Endianness, FieldDef, ParamDef, ProgramDb, TypeDef, TypeId,
};
use gndli_decomp::stdlib_archive::{
    CrtBoilerplateKind, UserOpSemantic, classify_crt_boilerplate, classify_user_op,
    lookup_stdlib_entry,
};
use gndli_decomp::vtable_promote::promote_vtable_calls;
use gndli_decomp::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstSwitchArm, AstType,
    AstUnaryOp, AstVar, PolishConfig, PrintCConfig, emit_c_func, emit_rs_func, polish_ast,
};

fn mk_var(name: &str, ty: AstType) -> AstVar {
    AstVar {
        name: name.to_string(),
        ty,
        type_id: None,
        stack_offset: None,
    }
}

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
        entry: Address::new(DEFAULT_RAM_SPACE, 0x1000),
        ret_ty,
        ret_type_id: None,
        params,
        locals,
        body,
        variadic: false,
        calling_conv: None,
        arity_mismatch_count: 0,
        lifted_op_count: 12,
    }
}

fn evar(name: &str, ty: AstType) -> AstExpr {
    AstExpr::var(name.to_string(), ty, None)
}

#[test]
fn stdlib_archive_and_classifiers_cover_expected_entries() {
    let entry = lookup_stdlib_entry("strnlen@GLIBC_2.2.5").expect("strnlen");
    assert_eq!(entry.params.len(), 2);
    assert!(!entry.variadic);
    assert!(lookup_stdlib_entry("open").expect("open").variadic);
    assert!(lookup_stdlib_entry("no_such_fn_xyz").is_none());

    assert_eq!(
        classify_crt_boilerplate("_start"),
        Some(CrtBoilerplateKind::Startup)
    );
    assert_eq!(
        classify_crt_boilerplate("frame_dummy"),
        Some(CrtBoilerplateKind::RuntimeHook)
    );
    assert_eq!(
        classify_crt_boilerplate("__stack_chk_fail@GLIBC_2.4"),
        Some(CrtBoilerplateKind::MitigationOrUnwind)
    );
    assert_eq!(classify_crt_boilerplate("user_func"), None);

    assert_eq!(classify_user_op("endbr64"), UserOpSemantic::BenignHint);
    assert_eq!(classify_user_op("mfence"), UserOpSemantic::MemoryBarrier);
    assert_eq!(classify_user_op("trap"), UserOpSemantic::Trap);
    assert_eq!(classify_user_op("custom_op"), UserOpSemantic::Opaque);
}

#[test]
fn vtable_promote_infers_unique_struct_by_layout_and_promotes_call() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    {
        let mut tx = db.begin();
        let u32_ty = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: false,
            })
            .expect("u32");
        let proto = tx
            .intern_type(TypeDef::FuncProto {
                ret: u32_ty,
                params: vec![
                    ParamDef {
                        name: Some("a".to_string()),
                        ty: u32_ty,
                    },
                    ParamDef {
                        name: Some("b".to_string()),
                        ty: u32_ty,
                    },
                ],
                variadic: false,
                calling_conv: None,
            })
            .expect("proto");
        let fp_ty = tx
            .intern_type(TypeDef::Pointer {
                pointee: proto,
                size: 8,
            })
            .expect("fp");
        let _ops: TypeId = tx
            .intern_type(TypeDef::Struct {
                name: "Ops".to_string(),
                size: 16,
                align: 8,
                is_packed: false,
                fields: vec![
                    FieldDef {
                        name: "apply".to_string(),
                        offset: 0,
                        ty: fp_ty,
                    },
                    FieldDef {
                        name: "seed".to_string(),
                        offset: 8,
                        ty: u32_ty,
                    },
                ],
            })
            .expect("ops");
        tx.commit().expect("commit");
    }
    let view = db.view();
    let tbl = AstExpr::new(
        AstExprKind::Global {
            name: "tbl".to_string(),
            addr: Address::new(DEFAULT_RAM_SPACE, 0x2000),
        },
        AstType::const_ptr(AstType::uint(8)),
        None,
    );
    let cur = evar("cur", AstType::uint(64));
    let seed_rd = AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg: Box::new(AstExpr::new(
                AstExprKind::Cast {
                    target: AstType::ptr(AstType::uint(32)),
                    expr: Box::new(AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::Add,
                            lhs: Box::new(cur.clone()),
                            rhs: Box::new(AstExpr::int_lit(8, 64, false, None)),
                        },
                        AstType::uint(64),
                        None,
                    )),
                },
                AstType::ptr(AstType::uint(32)),
                None,
            )),
        },
        AstType::uint(32),
        None,
    );
    let fp_deref = AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg: Box::new(AstExpr::new(
                AstExprKind::Cast {
                    target: AstType::ptr(AstType::uint(64)),
                    expr: Box::new(cur.clone()),
                },
                AstType::ptr(AstType::uint(64)),
                None,
            )),
        },
        AstType::uint(64),
        None,
    );
    let call = AstExpr::new(
        AstExprKind::Call {
            callee: Box::new(fp_deref),
            args: vec![seed_rd, AstExpr::int_lit(7, 32, false, None)],
            target_addr: None,
        },
        AstType::uint(32),
        None,
    );
    let step = AstStmt::new(
        AstStmtKind::Assign {
            lhs: cur.clone(),
            rhs: AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Add,
                    lhs: Box::new(cur),
                    rhs: Box::new(AstExpr::int_lit(16, 64, false, None)),
                },
                AstType::uint(64),
                None,
            ),
        },
        None,
    );
    let mut f = mk_func(
        "run_ops",
        AstType::uint(32),
        vec![],
        vec![],
        vec![
            AstStmt::new(
                AstStmtKind::VarDecl {
                    var: mk_var("cur", AstType::uint(64)),
                    init: Some(tbl),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: evar("r", AstType::uint(32)),
                    rhs: call,
                },
                None,
            ),
            step,
            AstStmt::new(
                AstStmtKind::Return(Some(evar("r", AstType::uint(32)))),
                None,
            ),
        ],
    );
    let st = promote_vtable_calls(&mut f, &view);
    assert_eq!(st.calls_promoted, 1);
    assert_eq!(st.fields_promoted, 1);
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(c.contains("cur->apply(cur->seed, 7)"), "got:\n{c}");
    assert!(
        c.contains("++cur;"),
        "expected stride step promoted to ++cur:\n{c}"
    );
}

#[test]
fn struct_opt_splits_add64_hi_merges_else_and_hoists_common_head() {
    // Nested `if (a) { t = check(); if (t) { return 1; } else { return 2; } } else { return 1; }`
    let chk = AstExpr::new(
        AstExprKind::Call {
            callee: Box::new(AstExpr::new(
                AstExprKind::Global {
                    name: "check".to_string(),
                    addr: Address::default(),
                },
                AstType::Void,
                None,
            )),
            args: vec![],
            target_addr: None,
        },
        AstType::uint(32),
        None,
    );
    let call_s = |tag: &str, off: u64| {
        AstStmt::new(
            AstStmtKind::Expr(AstExpr::new(
                AstExprKind::Call {
                    callee: Box::new(AstExpr::new(
                        AstExprKind::Global {
                            name: "puts".to_string(),
                            addr: Address::default(),
                        },
                        AstType::Void,
                        None,
                    )),
                    args: vec![AstExpr::new(
                        AstExprKind::StrLit(tag.to_string()),
                        AstType::c_str(),
                        None,
                    )],
                    target_addr: None,
                },
                AstType::sint(32),
                None,
            )),
            Some(Address::new(DEFAULT_RAM_SPACE, off)),
        )
    };
    let ret1_a = call_s("safe", 0x1010);
    let ret1_b = call_s("safe", 0x1020);
    let ret2 = call_s("trig", 0x1030);
    let nested = AstStmt::new(
        AstStmtKind::If {
            cond: evar("a", AstType::Bool),
            then_body: vec![
                AstStmt::new(
                    AstStmtKind::Assign {
                        lhs: evar("t", AstType::uint(32)),
                        rhs: chk,
                    },
                    None,
                ),
                AstStmt::new(
                    AstStmtKind::If {
                        cond: evar("t", AstType::uint(32)),
                        then_body: vec![ret1_a],
                        else_body: Some(vec![ret2]),
                    },
                    None,
                ),
            ],
            else_body: Some(vec![ret1_b]),
        },
        None,
    );
    let mut f = mk_func(
        "fold_else",
        AstType::sint(32),
        vec![mk_var("a", AstType::Bool)],
        vec![mk_var("t", AstType::uint(32))],
        vec![nested],
    );
    polish_ast(&mut f, None, &PolishConfig::default());
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert_eq!(
        c.matches("puts(\"safe\")").count(),
        1,
        "expected deduplicated else:\n{c}"
    );
    assert!(c.contains("&&"), "expected short-circuit &&:\n{c}");

    // Split 64-bit add-with-carry high word: `(u32)(b >> 32) + ((u32)(a >> 32) + (u8)((u32)a + (u32)b < (u32)a))`
    let u64t = AstType::uint(64);
    let u32t = AstType::uint(32);
    let a = evar("a", u64t.clone());
    let b = evar("b", u64t.clone());
    let lo = |e: &AstExpr| {
        AstExpr::new(
            AstExprKind::Cast {
                target: u32t.clone(),
                expr: Box::new(e.clone()),
            },
            u32t.clone(),
            None,
        )
    };
    let hi = |e: &AstExpr| {
        AstExpr::new(
            AstExprKind::Cast {
                target: u32t.clone(),
                expr: Box::new(AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::Shr,
                        lhs: Box::new(e.clone()),
                        rhs: Box::new(AstExpr::int_lit(32, 32, false, None)),
                    },
                    u64t.clone(),
                    None,
                )),
            },
            u32t.clone(),
            None,
        )
    };
    let carry = AstExpr::new(
        AstExprKind::Cast {
            target: AstType::uint(8),
            expr: Box::new(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Lt,
                    lhs: Box::new(AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::Add,
                            lhs: Box::new(lo(&a)),
                            rhs: Box::new(lo(&b)),
                        },
                        u32t.clone(),
                        None,
                    )),
                    rhs: Box::new(lo(&a)),
                },
                AstType::Bool,
                None,
            )),
        },
        AstType::uint(8),
        None,
    );
    let expr = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs: Box::new(hi(&b)),
            rhs: Box::new(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Add,
                    lhs: Box::new(hi(&a)),
                    rhs: Box::new(carry),
                },
                u32t.clone(),
                None,
            )),
        },
        u32t.clone(),
        None,
    );
    let mut f2 = mk_func(
        "add_hi",
        u32t,
        vec![mk_var("a", u64t.clone()), mk_var("b", u64t)],
        vec![],
        vec![AstStmt::new(AstStmtKind::Return(Some(expr)), None)],
    );
    polish_ast(&mut f2, None, &PolishConfig::default());
    let (c2, _) = emit_c_func(&f2, &PrintCConfig::default());
    assert!(
        c2.contains("a + b") && c2.contains(">> 32") && !c2.contains("< "),
        "expected folded 64-bit add high word:\n{c2}"
    );
}

#[test]
fn print_c_printf_hex_null_and_rs_oob_array_end_ptr() {
    let printf_call = AstExpr::new(
        AstExprKind::Call {
            callee: Box::new(AstExpr::new(
                AstExprKind::Global {
                    name: "printf".to_string(),
                    addr: Address::default(),
                },
                AstType::Void,
                None,
            )),
            args: vec![
                AstExpr::new(
                    AstExprKind::StrLit("%08x %p\n".to_string()),
                    AstType::c_str(),
                    None,
                ),
                AstExpr::int_lit(328, 64, false, None),
                AstExpr::new(
                    AstExprKind::Cast {
                        target: AstType::ptr(AstType::c_mut_str()),
                        expr: Box::new(AstExpr::int_lit(0, 64, false, None)),
                    },
                    AstType::ptr(AstType::c_mut_str()),
                    None,
                ),
            ],
            target_addr: None,
        },
        AstType::sint(32),
        None,
    );
    // Trailing fallthrough arm with `default: None` stays pinned at the end (#425 MINOR #1).
    let sw = AstStmt::new(
        AstStmtKind::Switch {
            selector: evar("x", AstType::uint(32)),
            arms: vec![
                AstSwitchArm {
                    values: vec![5],
                    body: vec![],
                    falls_through: false,
                },
                AstSwitchArm {
                    values: vec![1],
                    body: vec![],
                    falls_through: false,
                },
                AstSwitchArm {
                    values: vec![0],
                    body: vec![],
                    falls_through: true,
                },
            ],
            default: None,
        },
        None,
    );
    let arr_ty = AstType::Array {
        elem: Box::new(AstType::uint(32)),
        len: 8,
    };
    let end_ptr = AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg: Box::new(AstExpr::new(
                AstExprKind::Index {
                    base: Box::new(evar("vals", arr_ty.clone())),
                    index: Box::new(AstExpr::int_lit(8, 64, false, None)),
                },
                AstType::uint(32),
                None,
            )),
        },
        AstType::ptr(AstType::uint(32)),
        None,
    );
    let mut f = mk_func(
        "fmt_and_end",
        AstType::ptr(AstType::uint(32)),
        vec![mk_var("x", AstType::uint(32))],
        vec![mk_var("vals", arr_ty)],
        vec![
            AstStmt::new(AstStmtKind::Expr(printf_call), None),
            sw,
            AstStmt::new(AstStmtKind::Return(Some(end_ptr)), None),
        ],
    );
    polish_ast(&mut f, None, &PolishConfig::default());
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(
        c.contains("0x148") && !c.contains("0x148ULL"),
        "expected 32-bit hex (no ULL suffix) for %08x:\n{c}"
    );
    assert!(c.contains("NULL"), "expected NULL for (char **)0:\n{c}");
    let p1 = c.find("case 1:").expect("case 1");
    let p5 = c.find("case 5:").expect("case 5");
    let p0 = c.find("case 0:").expect("case 0");
    assert!(
        p1 < p5 && p5 < p0,
        "trailing fallthrough arm must stay pinned:\n{c}"
    );

    let (rs, _) = emit_rs_func(&f);
    assert!(
        rs.contains("vals.as_mut_ptr().wrapping_add(8)") && !rs.contains("vals[8]"),
        "expected UB-free wrapping_add for one-past-the-end array addr:\n{rs}"
    );
}

#[test]
fn review_456_guards_impure_head_do_scope_narrow_inline_and_null_deref() {
    let side_call = |name: &str| {
        AstExpr::new(
            AstExprKind::Call {
                callee: Box::new(AstExpr::new(
                    AstExprKind::Global {
                        name: name.to_string(),
                        addr: Address::default(),
                    },
                    AstType::Void,
                    None,
                )),
                args: vec![],
                target_addr: None,
            },
            AstType::sint(32),
            None,
        )
    };
    // MAJOR #1: impure `if (side()) { x = 1; } else { x = 1; }` MUST NOT delete `side()`.
    let impure_if = AstStmt::new(
        AstStmtKind::If {
            cond: side_call("side"),
            then_body: vec![AstStmt::new(
                AstStmtKind::Assign {
                    lhs: evar("x", AstType::sint(32)),
                    rhs: AstExpr::int_lit(1, 32, true, None),
                },
                None,
            )],
            else_body: Some(vec![AstStmt::new(
                AstStmtKind::Assign {
                    lhs: evar("x", AstType::sint(32)),
                    rhs: AstExpr::int_lit(1, 32, true, None),
                },
                None,
            )]),
        },
        None,
    );
    // MAJOR #3: narrowing `uint8_t b = 0x100u;` MUST NOT inline into `if (a && 0x100u)`.
    let call_p = |tag: &str| {
        AstStmt::new(
            AstStmtKind::Expr(AstExpr::new(
                AstExprKind::Call {
                    callee: Box::new(AstExpr::new(
                        AstExprKind::Global {
                            name: "puts".to_string(),
                            addr: Address::default(),
                        },
                        AstType::Void,
                        None,
                    )),
                    args: vec![AstExpr::new(
                        AstExprKind::StrLit(tag.to_string()),
                        AstType::c_str(),
                        None,
                    )],
                    target_addr: None,
                },
                AstType::sint(32),
                None,
            )),
            None,
        )
    };
    let narrow_if = AstStmt::new(
        AstStmtKind::If {
            cond: evar("a", AstType::Bool),
            then_body: vec![
                AstStmt::new(
                    AstStmtKind::VarDecl {
                        var: mk_var("nb", AstType::uint(8)),
                        init: Some(AstExpr::int_lit(0x100, 32, false, None)),
                    },
                    None,
                ),
                AstStmt::new(
                    AstStmtKind::If {
                        cond: evar("nb", AstType::uint(8)),
                        then_body: vec![call_p("same")],
                        else_body: Some(vec![call_p("diff")]),
                    },
                    None,
                ),
            ],
            else_body: Some(vec![call_p("same")]),
        },
        None,
    );
    // MAJOR #2: `while (true) { int k = side(); if (k < 5) continue; break; }` must keep `k` in scope.
    let loop_scope = AstStmt::new(
        AstStmtKind::While {
            cond: AstExpr::bool_lit(true, None),
            body: vec![
                AstStmt::new(
                    AstStmtKind::VarDecl {
                        var: mk_var("k", AstType::sint(32)),
                        init: Some(side_call("next_k")),
                    },
                    None,
                ),
                AstStmt::new(
                    AstStmtKind::If {
                        cond: AstExpr::new(
                            AstExprKind::Binary {
                                op: AstBinaryOp::Lt,
                                lhs: Box::new(evar("k", AstType::sint(32))),
                                rhs: Box::new(AstExpr::int_lit(5, 32, true, None)),
                            },
                            AstType::Bool,
                            None,
                        ),
                        then_body: vec![AstStmt::new(AstStmtKind::Continue, None)],
                        else_body: None,
                    },
                    None,
                ),
                AstStmt::new(AstStmtKind::Break, None),
            ],
        },
        None,
    );
    // MAJOR #5: `*(int32_t *)0` must keep `(int32_t *)0`, NOT `*NULL`.
    let null_deref = AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg: Box::new(AstExpr::new(
                AstExprKind::Cast {
                    target: AstType::ptr(AstType::sint(32)),
                    expr: Box::new(AstExpr::int_lit(0, 64, false, None)),
                },
                AstType::ptr(AstType::sint(32)),
                None,
            )),
        },
        AstType::sint(32),
        None,
    );
    let mut f = mk_func(
        "r456",
        AstType::sint(32),
        vec![mk_var("a", AstType::Bool)],
        vec![mk_var("x", AstType::sint(32))],
        vec![
            impure_if,
            narrow_if,
            loop_scope,
            AstStmt::new(AstStmtKind::Return(Some(null_deref)), None),
        ],
    );
    polish_ast(&mut f, None, &PolishConfig::default());
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(c.contains("side()"), "must preserve impure if cond:\n{c}");
    assert!(
        !c.contains("} while (k < 5)"),
        "must not hoist VarDecl k out of scope into do-while cond:\n{c}"
    );
    assert!(
        !c.contains("a &&"),
        "must not inline narrowing uint8_t init into &&:\n{c}"
    );
    assert!(
        !c.contains("*NULL"),
        "must keep typed cast on dereferenced null pointer:\n{c}"
    );
}

#[test]
fn r10_vtable_for_step_void_ptr_and_no_noop_retype() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let vt_tid = {
        let mut tx = db.begin();
        let void_tid = tx.intern_type(TypeDef::Void).expect("void");
        let void_ptr = tx
            .intern_type(TypeDef::Pointer {
                pointee: void_tid,
                size: 8,
            })
            .expect("void*");
        let u32_tid = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: false,
            })
            .expect("u32");
        let vt_tid = tx
            .intern_type(TypeDef::Struct {
                name: "OpsVoid".to_string(),
                size: 16,
                align: 8,
                is_packed: false,
                fields: vec![
                    FieldDef {
                        name: "combine".to_string(),
                        offset: 0,
                        ty: void_ptr,
                    },
                    FieldDef {
                        name: "seed".to_string(),
                        offset: 8,
                        ty: u32_tid,
                    },
                ],
            })
            .expect("OpsVoid");
        tx.commit().expect("commit");
        vt_tid
    };
    let view = db.view();
    let vt_ast = AstType::Named {
        kind: "struct".to_string(),
        name: "OpsVoid".to_string(),
        type_id: Some(vt_tid),
    };
    let evar = |n: &str, ty: AstType| AstExpr::var(n.to_string(), ty, None);

    // 1. When 0 calls/fields are promoted, `VarDecl` cursor `cur` must NOT be retyped to pointer.
    let mut f_noop = mk_func(
        "noop_vt",
        AstType::Void,
        vec![mk_var("tbl", AstType::const_ptr(vt_ast.clone()))],
        Vec::new(),
        vec![AstStmt::new(
            AstStmtKind::VarDecl {
                var: mk_var("cur", AstType::uint(64)),
                init: Some(AstExpr::new(
                    AstExprKind::Cast {
                        target: AstType::uint(64),
                        expr: Box::new(evar("tbl", AstType::const_ptr(vt_ast.clone()))),
                    },
                    AstType::uint(64),
                    None,
                )),
            },
            None,
        )],
    );
    let st_noop = promote_vtable_calls(&mut f_noop, &view);
    assert_eq!(st_noop.calls_promoted, 0);
    assert_eq!(st_noop.fields_promoted, 0);
    match &f_noop.body[0].kind {
        AstStmtKind::VarDecl { var, .. } => assert!(var.ty.is_int_or_bool()),
        other => panic!("expected VarDecl, got {other:?}"),
    }

    // 2. When promoted (`void *` callable field), `For { step }` cursor `cur = cur + 16` -> `cur + 1`.
    let callee_deref = AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg: Box::new(AstExpr::new(
                AstExprKind::Cast {
                    target: AstType::ptr(AstType::uint(64)),
                    expr: Box::new(evar("cur", AstType::uint(64))),
                },
                AstType::ptr(AstType::uint(64)),
                None,
            )),
        },
        AstType::uint(64),
        None,
    );
    let for_stmt = AstStmt::new(
        AstStmtKind::For {
            init: Some(Box::new(AstStmt::new(
                AstStmtKind::VarDecl {
                    var: mk_var("cur", AstType::uint(64)),
                    init: Some(evar("tbl", AstType::const_ptr(vt_ast.clone()))),
                },
                None,
            ))),
            cond: None,
            step: Some(Box::new(AstStmt::new(
                AstStmtKind::Assign {
                    lhs: evar("cur", AstType::uint(64)),
                    rhs: AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::Add,
                            lhs: Box::new(evar("cur", AstType::uint(64))),
                            rhs: Box::new(AstExpr::int_lit(16, 64, false, None)),
                        },
                        AstType::uint(64),
                        None,
                    ),
                },
                None,
            ))),
            body: vec![AstStmt::new(
                AstStmtKind::Expr(AstExpr::new(
                    AstExprKind::Call {
                        callee: Box::new(callee_deref),
                        args: vec![AstExpr::int_lit(1, 32, false, None)],
                        target_addr: None,
                    },
                    AstType::uint(32),
                    None,
                )),
                None,
            )],
        },
        None,
    );
    // 3. `((OpsVoid *)((uintptr_t)tbl + 32))->seed` -> `tbl[2].seed`.
    let indexed_mem = AstExpr::new(
        AstExprKind::Member {
            base: Box::new(AstExpr::new(
                AstExprKind::Cast {
                    target: AstType::const_ptr(vt_ast.clone()),
                    expr: Box::new(AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::Add,
                            lhs: Box::new(evar("tbl", AstType::const_ptr(vt_ast.clone()))),
                            rhs: Box::new(AstExpr::int_lit(32, 64, false, None)),
                        },
                        AstType::uint(64),
                        None,
                    )),
                },
                AstType::const_ptr(vt_ast.clone()),
                None,
            )),
            field: "seed".to_string(),
            is_arrow: true,
        },
        AstType::uint(32),
        None,
    );
    let mut f_ok = mk_func(
        "ok_vt",
        AstType::uint(32),
        vec![mk_var("tbl", AstType::const_ptr(vt_ast))],
        Vec::new(),
        vec![
            for_stmt,
            AstStmt::new(AstStmtKind::Return(Some(indexed_mem)), None),
        ],
    );
    let st_ok = promote_vtable_calls(&mut f_ok, &view);
    assert_eq!(st_ok.calls_promoted, 1);
    let (c, _) = emit_c_func(&f_ok, &PrintCConfig::default());
    assert!(c.contains("cur->combine(1)"), "expected vtable call:\n{c}");
    assert!(
        c.contains("cur = cur + 1") || c.contains("++cur"),
        "expected scaled For step:\n{c}"
    );
    assert!(c.contains("tbl[2].seed"), "expected indexed member:\n{c}");
    let (rs, _) = emit_rs_func(&f_ok);
    assert!(
        rs.contains(".add(1)") && !rs.contains("byte_add(1)"),
        "expected element-stride .add(1) in readable Rust:\n{rs}"
    );
}

#[test]
fn r10_prune_after_inf_loop_widen64_and_rs_readability() {
    let evar = |n: &str, ty: AstType| AstExpr::var(n.to_string(), ty, None);
    let inf_loop = AstStmt::new(
        AstStmtKind::While {
            cond: AstExpr::bool_lit(true, None),
            body: vec![AstStmt::new(
                AstStmtKind::Return(Some(AstExpr::int_lit(7, 32, true, None))),
                None,
            )],
        },
        None,
    );
    let dead_ret = AstStmt::new(
        AstStmtKind::Return(Some(AstExpr::int_lit(99, 32, true, None))),
        None,
    );
    let mut f_inf = mk_func(
        "inf_fn",
        AstType::sint(32),
        Vec::new(),
        Vec::new(),
        vec![inf_loop, dead_ret],
    );
    polish_ast(&mut f_inf, None, &PolishConfig::default());
    let (c_inf, _) = emit_c_func(&f_inf, &PrintCConfig::default());
    assert!(
        !c_inf.contains("return 99"),
        "dead stmt after infinite loop should be pruned:\n{c_inf}"
    );

    // 64-bit Mul of two non-literal 32-bit operands must widen LHS in C11.
    let mul64 = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Mul,
            lhs: Box::new(evar("a", AstType::uint(32))),
            rhs: Box::new(evar("b", AstType::uint(32))),
        },
        AstType::uint(64),
        None,
    );
    let f_mul = mk_func(
        "mul64_fn",
        AstType::uint(64),
        vec![
            mk_var("a", AstType::uint(32)),
            mk_var("b", AstType::uint(32)),
        ],
        vec![mk_var("tmp", AstType::uint(32))],
        vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: evar("tmp", AstType::uint(32)),
                    rhs: AstExpr::new(
                        AstExprKind::Cast {
                            target: AstType::uint(32),
                            expr: Box::new(AstExpr::new(
                                AstExprKind::Unary {
                                    op: AstUnaryOp::Deref,
                                    arg: Box::new(evar("p", AstType::ptr(AstType::uint(16)))),
                                },
                                AstType::uint(16),
                                None,
                            )),
                        },
                        AstType::uint(32),
                        None,
                    ),
                },
                None,
            ),
            AstStmt::new(AstStmtKind::Return(Some(mul64)), None),
        ],
    );
    let (c_mul, _) = emit_c_func(&f_mul, &PrintCConfig::default());
    assert!(
        c_mul.contains("(uint64_t)a * b"),
        "expected widened 64-bit mul:\n{c_mul}"
    );
    let (rs_mul, _) = emit_rs_func(&f_mul);
    assert!(
        rs_mul.contains("let mut tmp = 0u32;"),
        "expected concise hoisted local:\n{rs_mul}"
    );
    assert!(
        !rs_mul.contains("((*p) as u32)"),
        "expected no redundant outer parens on deref cast:\n{rs_mul}"
    );
    assert!(
        rs_mul.contains("tmp = *p as u32;"),
        "expected clean deref cast:\n{rs_mul}"
    );
}

#[test]
fn review_481_signed_u32_mul_widens_unsigned() {
    let evar = |n: &str, ty: AstType| AstExpr::var(n.to_string(), ty, None);
    // Signed i64 result of u32 * u32 must widen via `(uint64_t)` to avoid signed overflow UB.
    let smul = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Mul,
            lhs: Box::new(evar("a", AstType::uint(32))),
            rhs: Box::new(evar("b", AstType::uint(32))),
        },
        AstType::sint(64),
        None,
    );
    let f_smul = mk_func(
        "r481_mul",
        AstType::sint(64),
        vec![
            mk_var("a", AstType::uint(32)),
            mk_var("b", AstType::uint(32)),
        ],
        Vec::new(),
        vec![AstStmt::new(AstStmtKind::Return(Some(smul)), None)],
    );
    let (c_smul, _) = emit_c_func(&f_smul, &PrintCConfig::default());
    assert!(
        c_smul.contains("(uint64_t)a * b"),
        "expected unsigned 64-bit widening for u32*u32:\n{c_smul}"
    );
    // Signed i64 result of i32 * i32 should still widen via `(int64_t)`.
    let imul = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Mul,
            lhs: Box::new(evar("a", AstType::sint(32))),
            rhs: Box::new(evar("b", AstType::sint(32))),
        },
        AstType::sint(64),
        None,
    );
    let f_imul = mk_func(
        "r481_imul",
        AstType::sint(64),
        vec![
            mk_var("a", AstType::sint(32)),
            mk_var("b", AstType::sint(32)),
        ],
        Vec::new(),
        vec![AstStmt::new(AstStmtKind::Return(Some(imul)), None)],
    );
    let (c_imul, _) = emit_c_func(&f_imul, &PrintCConfig::default());
    assert!(
        c_imul.contains("(int64_t)a * b"),
        "expected signed 64-bit widening for i32*i32:\n{c_imul}"
    );
}

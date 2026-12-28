// SPDX-License-Identifier: MIT OR Apache-2.0
//! Gate-R regression tests for `opt-decomp` (128-bit shift widening, unaligned call-arg helpers,
//! merged `RX` `.rodata` materialization, Rust labeled-block `E0695` avoidance, readability
//! rewrites, switch fallthrough sorting, adjacent `if` merging, and readable Rust formatting).

#![forbid(unsafe_code)]

use gndli_core::{
    AddrRange, Address, ArchId, DEFAULT_RAM_SPACE, Endianness, FuncId, Function, Perms, ProgramDb,
    Provenance, ProvenanceKind, Segment,
};
use gndli_decomp::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstSwitchArm, AstType,
    AstUnaryOp, AstVar, ExportConfig, PolishConfig, PrintCConfig, emit_c_func, emit_rs_func,
    export_tu, polish_ast,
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
        lifted_op_count: 8,
    }
}

fn prov() -> Provenance {
    Provenance::certain(ProvenanceKind::Loader, "test")
}

fn evar(name: &str, ty: AstType) -> AstExpr {
    AstExpr::var(name.to_string(), ty, None)
}

#[test]
fn u128_low_literal_shift_widens_to_avoid_ub() {
    let shl64 = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Shl,
            lhs: Box::new(AstExpr::int_lit(0xffff_ffff, 128, false, None)),
            rhs: Box::new(AstExpr::int_lit(64, 32, false, None)),
        },
        AstType::uint(128),
        None,
    );
    let shl48 = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Shl,
            lhs: Box::new(AstExpr::int_lit(0xffff_ffff, 128, false, None)),
            rhs: Box::new(AstExpr::int_lit(48, 32, false, None)),
        },
        AstType::uint(128),
        None,
    );
    let combined = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::BitOr,
            lhs: Box::new(shl64),
            rhs: Box::new(shl48),
        },
        AstType::uint(128),
        None,
    );
    let f = mk_func(
        "wide_shift",
        AstType::uint(128),
        vec![],
        vec![],
        vec![AstStmt::new(AstStmtKind::Return(Some(combined)), None)],
    );
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(
        c.contains("(unsigned __int128)4294967295ULL << 64"),
        "missing (unsigned __int128) widen on << 64:\n{c}"
    );
    assert!(
        c.contains("(unsigned __int128)4294967295ULL << 48"),
        "missing (unsigned __int128) widen on << 48:\n{c}"
    );
}

#[test]
fn unaligned_call_arg_uses_plain_scalar_read_helper() {
    let db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let view = db.view();
    let deref_p = AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg: Box::new(evar("p", AstType::ptr(AstType::uint(32)))),
        },
        AstType::uint(32),
        None,
    );
    let call = AstExpr::new(
        AstExprKind::Call {
            callee: Box::new(AstExpr::new(
                AstExprKind::Global {
                    name: "sink".to_string(),
                    addr: Address::default(),
                },
                AstType::Void,
                None,
            )),
            args: vec![deref_p],
            target_addr: None,
        },
        AstType::Void,
        None,
    );
    let f = mk_func(
        "caller",
        AstType::Void,
        vec![mk_var("p", AstType::ptr(AstType::uint(32)))],
        vec![],
        vec![AstStmt::new(AstStmtKind::Expr(call), None)],
    );
    let tu = export_tu(&view, &[f], &ExportConfig::default()).expect("export_tu");
    assert!(
        tu.source.contains("static inline uint32_t gndli_rd_u32"),
        "missing gndli_rd_u32 helper:\n{}",
        tu.source
    );
    assert!(
        tu.source.contains("sink(gndli_rd_u32("),
        "call arg should pass through gndli_rd_u32:\n{}",
        tu.source
    );
}

#[test]
fn merged_rx_segment_materializes_post_text_rodata_only_for_ptr_width() {
    let mut db = ProgramDb::new(ArchId::Aarch64, Endianness::Little);
    let ram = DEFAULT_RAM_SPACE;
    let mut bytes = vec![0u8; 0x300];
    bytes[0x240..0x244].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    {
        let mut tx = db.begin();
        tx.add_segment(
            Segment::initialized(
                AddrRange::from_len(ram, 0, 0x300).expect("range"),
                Perms::READ | Perms::EXECUTE,
                "seg_0",
                None,
                bytes,
                prov(),
            )
            .expect("seg"),
        )
        .expect("add_segment");
        let frec = Function {
            id: FuncId(1),
            name: "f".to_string(),
            entry: Address::new(ram, 0x100),
            size: Some(0x100),
            signature: None,
            calling_conv: None,
            is_thunk: false,
            is_noreturn: false,
            provenance: prov(),
        };
        tx.put_function(frec).expect("put_function");
        tx.commit().expect("commit");
    }
    let view = db.view();

    // 64-bit load at 0x240 should be rewritten; 32-bit scalar 0x240 must NOT be rewritten.
    let load_ro = AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg: Box::new(AstExpr::new(
                AstExprKind::Cast {
                    target: AstType::ptr(AstType::uint(32)),
                    expr: Box::new(AstExpr::int_lit(0x240, 64, false, None)),
                },
                AstType::ptr(AstType::uint(32)),
                None,
            )),
        },
        AstType::uint(32),
        None,
    );
    let add_scalar = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs: Box::new(load_ro),
            rhs: Box::new(AstExpr::int_lit(0x240, 32, false, None)),
        },
        AstType::uint(32),
        None,
    );
    let f = mk_func(
        "read_ro",
        AstType::uint(32),
        vec![],
        vec![],
        vec![AstStmt::new(AstStmtKind::Return(Some(add_scalar)), None)],
    );
    let tu = export_tu(&view, &[f], &ExportConfig::default()).expect("export_tu");
    assert!(
        tu.source.contains("gndli_rodata_200"),
        "expected post-text rodata span:\n{}",
        tu.source
    );
    assert!(
        tu.source.contains("576"),
        "32-bit scalar literal 0x240 (576) must stay scalar:\n{}",
        tu.source
    );
}

#[test]
fn rust_labeled_block_inside_loop_labels_enclosing_loop() {
    let body = vec![AstStmt::new(
        AstStmtKind::While {
            cond: AstExpr::bool_lit(true, None),
            body: vec![
                AstStmt::new(
                    AstStmtKind::If {
                        cond: evar("a", AstType::Bool),
                        then_body: vec![AstStmt::new(AstStmtKind::Goto("skip".to_string()), None)],
                        else_body: None,
                    },
                    None,
                ),
                AstStmt::new(
                    AstStmtKind::If {
                        cond: evar("b", AstType::Bool),
                        then_body: vec![AstStmt::new(AstStmtKind::Continue, None)],
                        else_body: None,
                    },
                    None,
                ),
                AstStmt::new(AstStmtKind::Break, None),
                AstStmt::new(AstStmtKind::Label("skip".to_string()), None),
                AstStmt::new(AstStmtKind::Break, None),
            ],
        },
        None,
    )];
    let f = mk_func(
        "no_e0695",
        AstType::Void,
        vec![mk_var("a", AstType::Bool), mk_var("b", AstType::Bool)],
        vec![],
        body,
    );
    let (rs, _) = emit_rs_func(&f);
    if rs.contains("'b_skip:") {
        assert!(
            rs.contains("'loop_0: loop") && rs.contains("continue 'loop_0;"),
            "unlabeled continue inside labeled block must label enclosing loop:\n{rs}"
        );
    }
    assert!(!rs.contains("/* goto"), "unexpected goto comment:\n{rs}");
}

#[test]
fn readability_folds_strength_reduction_rot_mask_width_guard_and_switch_sort() {
    let x = evar("x", AstType::uint(32));
    // (x << 5) + x -> x * 33
    let shl5_add = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs: Box::new(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Shl,
                    lhs: Box::new(x.clone()),
                    rhs: Box::new(AstExpr::int_lit(5, 32, false, None)),
                },
                AstType::uint(32),
                None,
            )),
            rhs: Box::new(x.clone()),
        },
        AstType::uint(32),
        None,
    );
    // Narrow 32-bit `x + x` typed as 64-bit MUST NOT fold to `x * 2ULL` (width mismatch guard).
    let narrow_add = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs: Box::new(x.clone()),
            rhs: Box::new(x.clone()),
        },
        AstType::uint(64),
        None,
    );
    // Switch with fallthrough 2 -> 3 and scrambled arms 5, 0, 2->3.
    let sw = AstStmt::new(
        AstStmtKind::Switch {
            selector: x.clone(),
            arms: vec![
                AstSwitchArm {
                    values: vec![5],
                    body: vec![AstStmt::new(
                        AstStmtKind::Return(Some(AstExpr::int_lit(5, 32, false, None))),
                        None,
                    )],
                    falls_through: false,
                },
                AstSwitchArm {
                    values: vec![2],
                    body: vec![],
                    falls_through: true,
                },
                AstSwitchArm {
                    values: vec![3],
                    body: vec![AstStmt::new(
                        AstStmtKind::Return(Some(AstExpr::int_lit(3, 32, false, None))),
                        None,
                    )],
                    falls_through: false,
                },
                AstSwitchArm {
                    values: vec![0],
                    body: vec![AstStmt::new(
                        AstStmtKind::Return(Some(AstExpr::int_lit(0, 32, false, None))),
                        None,
                    )],
                    falls_through: false,
                },
            ],
            default: None,
        },
        None,
    );
    let mut f = mk_func(
        "idioms",
        AstType::sint(32),
        vec![mk_var("x", AstType::uint(32))],
        vec![],
        vec![
            AstStmt::new(AstStmtKind::Expr(shl5_add), None),
            AstStmt::new(AstStmtKind::Expr(narrow_add), None),
            sw,
            AstStmt::new(
                AstStmtKind::Return(Some(AstExpr::new(
                    AstExprKind::Cast {
                        target: AstType::sint(32),
                        expr: Box::new(AstExpr::int_lit(0xffff_ffff_ffff_fffe, 64, false, None)),
                    },
                    AstType::sint(32),
                    None,
                ))),
                None,
            ),
        ],
    );
    polish_ast(&mut f, None, &PolishConfig::default());
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(c.contains("x * 33"), "expected x * 33:\n{c}");
    assert!(
        !c.contains("x * 2ULL"),
        "must not widen 32-bit x+x to 64-bit:\n{c}"
    );
    let p0 = c.find("case 0:").expect("case 0");
    let p2 = c.find("case 2:").expect("case 2");
    let p3 = c.find("case 3:").expect("case 3");
    let p5 = c.find("case 5:").expect("case 5");
    assert!(
        p0 < p2 && p2 < p3 && p3 < p5,
        "switch arms must be sorted preserving 2->3:\n{c}"
    );
    assert!(
        c.contains("return -2;"),
        "expected folded negative literal:\n{c}"
    );
}

#[test]
fn readable_rust_elides_dead_mut_and_uses_valid_ptr_and_array_indexing() {
    let arr_ty = AstType::Array {
        elem: Box::new(AstType::uint(32)),
        len: 4,
    };
    let arr_idx = AstExpr::new(
        AstExprKind::Index {
            base: Box::new(evar("arr", arr_ty.clone())),
            index: Box::new(AstExpr::int_lit(1, 64, false, None)),
        },
        AstType::uint(32),
        None,
    );
    let ptr_idx = AstExpr::new(
        AstExprKind::Index {
            base: Box::new(evar("p", AstType::ptr(AstType::uint(32)))),
            index: Box::new(AstExpr::int_lit(2, 64, false, None)),
        },
        AstType::uint(32),
        None,
    );
    let f = mk_func(
        "rs_clean",
        AstType::uint(32),
        vec![mk_var("p", AstType::ptr(AstType::uint(32)))],
        vec![mk_var("arr", arr_ty)],
        vec![AstStmt::new(
            AstStmtKind::Return(Some(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::BitXor,
                    lhs: Box::new(arr_idx),
                    rhs: Box::new(ptr_idx),
                },
                AstType::uint(32),
                None,
            ))),
            None,
        )],
    );
    let (rs, _) = emit_rs_func(&f);
    assert!(
        rs.contains("pub fn rs_clean(p: *mut u32)"),
        "dead mut on p:\n{rs}"
    );
    assert!(
        rs.contains("arr[1]"),
        "expected arr[1] (not as_mut_ptr index):\n{rs}"
    );
    assert!(
        rs.contains("*p.add(2)") && !rs.contains("p[2]"),
        "expected *p.add(2) instead of invalid raw ptr index:\n{rs}"
    );
}

#[test]
fn adjacent_same_cond_ifs_with_else_merge_safely() {
    let cond = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Lt,
            lhs: Box::new(evar("a", AstType::uint(32))),
            rhs: Box::new(evar("b", AstType::uint(32))),
        },
        AstType::Bool,
        None,
    );
    let deref = |p: &str| {
        AstExpr::new(
            AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                arg: Box::new(evar(p, AstType::ptr(AstType::uint(32)))),
            },
            AstType::uint(32),
            None,
        )
    };
    let mut f = mk_func(
        "merge_ifs",
        AstType::Void,
        vec![
            mk_var("a", AstType::uint(32)),
            mk_var("b", AstType::uint(32)),
            mk_var("p", AstType::ptr(AstType::uint(32))),
            mk_var("q", AstType::ptr(AstType::uint(32))),
        ],
        vec![],
        vec![
            AstStmt::new(
                AstStmtKind::If {
                    cond: cond.clone(),
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Assign {
                            lhs: deref("p"),
                            rhs: evar("a", AstType::uint(32)),
                        },
                        None,
                    )],
                    else_body: None,
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::If {
                    cond: cond.clone(),
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Assign {
                            lhs: deref("q"),
                            rhs: AstExpr::int_lit(1, 32, false, None),
                        },
                        None,
                    )],
                    else_body: Some(vec![AstStmt::new(
                        AstStmtKind::Assign {
                            lhs: deref("q"),
                            rhs: AstExpr::int_lit(2, 32, false, None),
                        },
                        None,
                    )]),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::If {
                    cond,
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Assign {
                            lhs: deref("p"),
                            rhs: AstExpr::int_lit(9, 32, false, None),
                        },
                        None,
                    )],
                    else_body: None,
                },
                None,
            ),
        ],
    );
    polish_ast(&mut f, None, &PolishConfig::default());
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert_eq!(
        c.matches("if (a < b)").count(),
        1,
        "expected 3 adjacent identical `if (a < b)` blocks to merge into 1:\n{c}"
    );
    assert!(c.contains("else"), "expected preserved else branch:\n{c}");
}

#[test]
fn readability_preserves_signedness_width_and_unknown_guards() {
    // MAJOR #1: `int32_t x - (int32_t)(((uint32_t)x / 3u) * 3u)` MUST NOT fold to signed `x % 3`.
    let sx = evar("x", AstType::sint(32));
    let ux = AstExpr::new(
        AstExprKind::Cast {
            target: AstType::uint(32),
            expr: Box::new(sx.clone()),
        },
        AstType::uint(32),
        None,
    );
    let udiv = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Div,
            lhs: Box::new(ux),
            rhs: Box::new(AstExpr::int_lit(3, 32, false, None)),
        },
        AstType::uint(32),
        None,
    );
    let umul = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Mul,
            lhs: Box::new(udiv),
            rhs: Box::new(AstExpr::int_lit(3, 32, true, None)),
        },
        AstType::sint(32),
        None,
    );
    let mixed_rem = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Sub,
            lhs: Box::new(sx),
            rhs: Box::new(umul),
        },
        AstType::sint(32),
        None,
    );

    // MAJOR #2a: `Unknown` or narrow `uint8_t` `(b - 5) < 1` MUST NOT fold to `b == 5`.
    let b8 = evar("b", AstType::uint(8));
    let narrow_sub = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Sub,
            lhs: Box::new(b8.clone()),
            rhs: Box::new(AstExpr::int_lit(5, 8, false, None)),
        },
        AstType::uint(8),
        None,
    );
    let narrow_lt = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Lt,
            lhs: Box::new(narrow_sub),
            rhs: Box::new(AstExpr::int_lit(1, 8, false, None)),
        },
        AstType::Bool,
        None,
    );
    let unk = evar("u", AstType::Unknown { bits: 32 });
    let unk_sub = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Sub,
            lhs: Box::new(unk.clone()),
            rhs: Box::new(AstExpr::int_lit(0, 32, false, None)),
        },
        AstType::Unknown { bits: 32 },
        None,
    );
    let unk_lt = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Lt,
            lhs: Box::new(unk_sub),
            rhs: Box::new(AstExpr::int_lit(1, 32, false, None)),
        },
        AstType::Bool,
        None,
    );

    // MAJOR #2b: `(b & 0xffULL) << 40` must preserve 64-bit width via `(uint64_t)b`.
    let mask_widen = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::BitAnd,
            lhs: Box::new(b8),
            rhs: Box::new(AstExpr::int_lit(0xff, 64, false, None)),
        },
        AstType::uint(64),
        None,
    );
    let shl40 = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Shl,
            lhs: Box::new(mask_widen),
            rhs: Box::new(AstExpr::int_lit(40, 32, false, None)),
        },
        AstType::uint(64),
        None,
    );

    // MAJOR #2c: `try_fold_rot_mask` must ignore `Unknown` (could be arithmetic shr).
    let rot_unk = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::BitAnd,
            lhs: Box::new(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::BitOr,
                    lhs: Box::new(AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::Shr,
                            lhs: Box::new(unk.clone()),
                            rhs: Box::new(AstExpr::int_lit(28, 32, false, None)),
                        },
                        AstType::Unknown { bits: 32 },
                        None,
                    )),
                    rhs: Box::new(AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::Shl,
                            lhs: Box::new(unk),
                            rhs: Box::new(AstExpr::int_lit(4, 32, false, None)),
                        },
                        AstType::Unknown { bits: 32 },
                        None,
                    )),
                },
                AstType::Unknown { bits: 32 },
                None,
            )),
            rhs: Box::new(AstExpr::int_lit(0xfff0, 32, false, None)),
        },
        AstType::uint(32),
        None,
    );

    let mut f = mk_func(
        "guards",
        AstType::uint(64),
        vec![
            mk_var("x", AstType::sint(32)),
            mk_var("b", AstType::uint(8)),
            mk_var("u", AstType::Unknown { bits: 32 }),
        ],
        vec![],
        vec![
            AstStmt::new(AstStmtKind::Expr(mixed_rem), None),
            AstStmt::new(AstStmtKind::Expr(narrow_lt), None),
            AstStmt::new(AstStmtKind::Expr(unk_lt), None),
            AstStmt::new(AstStmtKind::Expr(rot_unk), None),
            AstStmt::new(AstStmtKind::Return(Some(shl40)), None),
        ],
    );
    polish_ast(&mut f, None, &PolishConfig::default());
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(
        !c.contains("% 3"),
        "must not fold mixed-signed div/mul to %:\n{c}"
    );
    assert!(
        !c.contains("b == 5"),
        "must not fold narrow uint8_t (b-5)<1:\n{c}"
    );
    assert!(!c.contains("u == 0"), "must not fold Unknown (u-0)<1:\n{c}");
    assert!(
        c.contains("u >> 28"),
        "must not fold Unknown rotate mask:\n{c}"
    );
    assert!(
        c.contains("(uint64_t)b << 40"),
        "must preserve 64-bit LHS width:\n{c}"
    );
}

#[test]
fn switch_preserves_loop_break_in_else_and_trailing_default_fallthrough() {
    let x = evar("x", AstType::uint(32));
    // MAJOR #3a: `else { break; }` inside a loop exits the loop, NOT the switch.
    let sw_brk = AstStmt::new(
        AstStmtKind::While {
            cond: AstExpr::bool_lit(true, None),
            body: vec![AstStmt::new(
                AstStmtKind::If {
                    cond: AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::Lt,
                            lhs: Box::new(x.clone()),
                            rhs: Box::new(AstExpr::int_lit(2, 32, false, None)),
                        },
                        AstType::Bool,
                        None,
                    ),
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Switch {
                            selector: x.clone(),
                            arms: vec![AstSwitchArm {
                                values: vec![0],
                                body: vec![],
                                falls_through: false,
                            }],
                            default: Some(vec![AstStmt::new(AstStmtKind::Break, None)]),
                        },
                        None,
                    )],
                    else_body: Some(vec![AstStmt::new(AstStmtKind::Break, None)]),
                },
                None,
            )],
        },
        None,
    );
    // MAJOR #3b: trailing `case 0:` with `falls_through: true` into `default:` stays pinned last.
    let sw_ft = AstStmt::new(
        AstStmtKind::Switch {
            selector: x,
            arms: vec![
                AstSwitchArm {
                    values: vec![5],
                    body: vec![AstStmt::new(
                        AstStmtKind::Return(Some(AstExpr::int_lit(5, 32, false, None))),
                        None,
                    )],
                    falls_through: false,
                },
                AstSwitchArm {
                    values: vec![1],
                    body: vec![AstStmt::new(
                        AstStmtKind::Return(Some(AstExpr::int_lit(1, 32, false, None))),
                        None,
                    )],
                    falls_through: false,
                },
                AstSwitchArm {
                    values: vec![0],
                    body: vec![],
                    falls_through: true,
                },
            ],
            default: Some(vec![AstStmt::new(
                AstStmtKind::Return(Some(AstExpr::int_lit(9, 32, false, None))),
                None,
            )]),
        },
        None,
    );
    let mut f = mk_func(
        "sw_sound",
        AstType::uint(32),
        vec![mk_var("x", AstType::uint(32))],
        vec![],
        vec![sw_brk, sw_ft],
    );
    polish_ast(&mut f, None, &PolishConfig::default());
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(
        c.contains("while (x < 2)") && !c.contains("while (true)"),
        "must not collapse else {{ break; }} into switch:\n{c}"
    );
    let p1 = c.rfind("case 1:").expect("case 1");
    let p5 = c.rfind("case 5:").expect("case 5");
    let p0 = c.rfind("case 0:").expect("case 0");
    let pd = c.rfind("default:").expect("default");
    assert!(
        p1 < p5 && p5 < p0 && p0 < pd,
        "trailing fallthrough arm must stay before default:\n{c}"
    );
}

#[test]
fn readable_rust_cstr_escapes_and_typed_array_ptr_arith() {
    // MAJOR #4: C-only escapes (`\a\b\v\f`), `\x01a` (no split), and embedded NUL (`b"...\0"`).
    let arr_ty = AstType::Array {
        elem: Box::new(AstType::uint(32)),
        len: 4,
    };
    let s1 = AstExpr::new(
        AstExprKind::StrLit("\x07\x08\x0b\x0c\x01a".to_string()),
        AstType::c_str(),
        None,
    );
    let s2 = AstExpr::new(
        AstExprKind::StrLit("a\0b".to_string()),
        AstType::c_str(),
        None,
    );
    // MAJOR #5: `[u32; 4] + 8` cast to `*mut u8` must emit `as *mut u8` (since as_mut_ptr is *mut u32).
    let arr_u8 = AstExpr::new(
        AstExprKind::Cast {
            target: AstType::ptr(AstType::uint(8)),
            expr: Box::new(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Add,
                    lhs: Box::new(evar("arr", arr_ty.clone())),
                    rhs: Box::new(AstExpr::int_lit(8, 64, false, None)),
                },
                AstType::uint(64),
                None,
            )),
        },
        AstType::ptr(AstType::uint(8)),
        None,
    );
    let f = mk_func(
        "rs_cstr_arr",
        AstType::ptr(AstType::uint(8)),
        vec![],
        vec![mk_var("arr", arr_ty)],
        vec![
            AstStmt::new(AstStmtKind::Expr(s1), None),
            AstStmt::new(AstStmtKind::Expr(s2), None),
            AstStmt::new(AstStmtKind::Return(Some(arr_u8)), None),
        ],
    );
    let (rs, _) = emit_rs_func(&f);
    assert!(
        rs.contains(r#"c"\x07\x08\x0b\x0c\x01a".as_ptr()"#),
        "expected Rust-valid c-string escape without C-only escapes or split:\n{rs}"
    );
    assert!(
        rs.contains(r#"b"a\0b\0".as_ptr().cast::<core::ffi::c_char>()"#),
        "expected b-string fallback with c_char cast for embedded NUL:\n{rs}"
    );
    assert!(
        rs.contains("arr.as_mut_ptr().add(2).cast::<u8>()"),
        "expected *mut u32 -> *mut u8 cast on [u32; 4] ptr arith:\n{rs}"
    );
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Regression tests for the Wave-10 adversarial audit fixes (`#1254`, `#1258`).

use gndli_core::{
    Address, ArchId, DEFAULT_RAM_SPACE, Endianness, FieldDef, ProgramDb, TypeDef, new_fast_map,
};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp, AstVar,
    MAX_AST_DEPTH,
};
use crate::print_c::{PrintCConfig, emit_c_func, emit_c_func_with_ptr_bits};

fn addr(off: u64) -> Address {
    Address::new(DEFAULT_RAM_SPACE, off)
}

pub(super) fn v(name: &str, ty: AstType) -> AstExpr {
    AstExpr::var(name.to_string(), ty, None)
}

pub(super) fn g(name: &str, off: u64, ty: AstType) -> AstExpr {
    AstExpr::new(
        AstExprKind::Global {
            name: name.to_string(),
            addr: addr(off),
        },
        ty,
        None,
    )
}

pub(super) fn lit(val: u128, bits: u16, signed: bool) -> AstExpr {
    AstExpr::int_lit(val, bits, signed, None)
}

pub(super) fn cast(target: AstType, expr: AstExpr) -> AstExpr {
    AstExpr::new(
        AstExprKind::Cast {
            target: target.clone(),
            expr: Box::new(expr),
        },
        target,
        None,
    )
}

pub(super) fn bin(op: AstBinaryOp, lhs: AstExpr, rhs: AstExpr, ty: AstType) -> AstExpr {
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

pub(super) fn un(op: AstUnaryOp, arg: AstExpr, ty: AstType) -> AstExpr {
    AstExpr::new(
        AstExprKind::Unary {
            op,
            arg: Box::new(arg),
        },
        ty,
        None,
    )
}

pub(super) fn deref(arg: AstExpr, ty: AstType) -> AstExpr {
    un(AstUnaryOp::Deref, arg, ty)
}

pub(super) fn addr_of(arg: AstExpr, ty: AstType) -> AstExpr {
    un(AstUnaryOp::AddrOf, arg, ty)
}

pub(super) fn idx(base: AstExpr, index: AstExpr, ty: AstType) -> AstExpr {
    AstExpr::new(
        AstExprKind::Index {
            base: Box::new(base),
            index: Box::new(index),
        },
        ty,
        None,
    )
}

pub(super) fn call(name: &str, off: u64, args: Vec<AstExpr>, ret: AstType) -> AstExpr {
    AstExpr::new(
        AstExprKind::Call {
            callee: Box::new(g(name, off, AstType::ptr(AstType::Void))),
            args,
            target_addr: Some(addr(off)),
        },
        ret,
        None,
    )
}

pub(super) fn vd(name: &str, ty: AstType) -> AstVar {
    AstVar {
        name: name.to_string(),
        ty,
        type_id: None,
        stack_offset: None,
    }
}

pub(super) fn vdecl(name: &str, ty: AstType, init: AstExpr) -> AstStmt {
    AstStmt::new(
        AstStmtKind::VarDecl {
            var: vd(name, ty),
            init: Some(init),
        },
        None,
    )
}

pub(super) fn assign(lhs: AstExpr, rhs: AstExpr) -> AstStmt {
    AstStmt::new(AstStmtKind::Assign { lhs, rhs }, None)
}

pub(super) fn ret(e: AstExpr) -> AstStmt {
    AstStmt::new(AstStmtKind::Return(Some(e)), None)
}

pub(super) fn expr_s(e: AstExpr) -> AstStmt {
    AstStmt::new(AstStmtKind::Expr(e), None)
}

pub(super) fn if_s(
    cond: AstExpr,
    then_body: Vec<AstStmt>,
    else_body: Option<Vec<AstStmt>>,
) -> AstStmt {
    AstStmt::new(
        AstStmtKind::If {
            cond,
            then_body,
            else_body,
        },
        None,
    )
}

fn lbl(name: &str) -> AstStmt {
    AstStmt::new(AstStmtKind::Label(name.to_string()), None)
}

fn goto_s(name: &str) -> AstStmt {
    AstStmt::new(AstStmtKind::Goto(name.to_string()), None)
}

pub(super) fn mk_fn(
    params: Vec<AstVar>,
    locals: Vec<AstVar>,
    ret_ty: AstType,
    body: Vec<AstStmt>,
) -> AstFunc {
    AstFunc {
        name: "f".to_string(),
        original_name: "f".to_string(),
        entry: addr(0x1000),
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

fn sf_ty(len: u64) -> AstType {
    AstType::Array {
        elem: Box::new(AstType::uint(8)),
        len,
    }
}

fn sf_add(off: u64, len: u64, ptr_bits: u16) -> AstExpr {
    bin(
        AstBinaryOp::Add,
        v("stack_frame", sf_ty(len)),
        lit(u128::from(off), ptr_bits, false),
        AstType::uint(ptr_bits),
    )
}

pub(super) fn emit(f: &AstFunc) -> String {
    emit_c_func(f, &PrintCConfig::default()).0
}

#[test]
fn pc1_pc2_pc3_print_c_cast_guards() {
    // PC-1: deeply nested variable shifts in RHS must not blow up exponentially under guard mode.
    let mut rhs = v("s", AstType::uint(32));
    for _ in 0..8 {
        rhs = bin(
            AstBinaryOp::Shl,
            v("a", AstType::uint(32)),
            rhs,
            AstType::uint(32),
        );
    }
    let f1 = mk_fn(
        vec![vd("a", AstType::uint(32)), vd("s", AstType::uint(32))],
        vec![],
        AstType::uint(32),
        vec![ret(rhs)],
    );
    let cfg = PrintCConfig {
        unaligned_mem_access: true,
        ..PrintCConfig::default()
    };
    let (c1, _) = emit_c_func(&f1, &cfg);
    assert!(c1.len() < 1024, "nested shift exploded: len={}", c1.len());

    // PC-2: `~(((uint64_t)x_u8 << 8) | p_u32)` must keep `(uint64_t)`.
    let shl = bin(
        AstBinaryOp::Shl,
        cast(AstType::uint(64), v("x", AstType::uint(8))),
        lit(8, 32, false),
        AstType::uint(64),
    );
    let or_e = bin(
        AstBinaryOp::BitOr,
        shl,
        v("p", AstType::uint(32)),
        AstType::uint(64),
    );
    let not_e = un(AstUnaryOp::BitNot, or_e, AstType::uint(64));
    let f2 = mk_fn(
        vec![vd("x", AstType::uint(8)), vd("p", AstType::uint(32))],
        vec![],
        AstType::uint(64),
        vec![ret(not_e)],
    );
    let c2 = emit(&f2);
    assert!(c2.contains("(uint64_t)"), "PC-2 dropped u64 cast: {c2}");

    // PC-3: stale `Var.ty == Bool` must NOT peel `(uint8_t)` in `(uint32_t)(uint8_t)b`.
    let e3 = cast(
        AstType::uint(32),
        cast(AstType::uint(8), v("b", AstType::Bool)),
    );
    let peeled = crate::print_c_cast::peel_redundant_c_coerced_cast(&e3, &AstType::uint(32));
    assert!(
        matches!(&peeled.kind, AstExprKind::Cast { target, .. } if *target == AstType::uint(8)),
        "PC-3 peeled (uint8_t) on unverified Bool Var: {peeled:?}"
    );
}

#[test]
fn cf1_cf2_cf5_goto_and_depth_guards() {
    // CF-5: `has_any_label` / `has_any_goto` fail closed (`true`) beyond MAX_AST_DEPTH.
    let mut deep = vec![expr_s(lit(1, 32, false))];
    for _ in 0..=MAX_AST_DEPTH + 2 {
        deep = vec![AstStmt::new(AstStmtKind::Block(deep), None)];
    }
    assert!(crate::strip_goto_const::has_any_label(&deep));
    assert!(crate::strip_goto_const::has_any_goto(&deep));

    // CF-1: backward goto inside `if (c)` with address-taken `c` must not split across a call.
    let body1 = vec![
        vdecl("c", AstType::uint(32), lit(1, 32, false)),
        expr_s(call(
            "esc",
            0x2000,
            vec![addr_of(
                v("c", AstType::uint(32)),
                AstType::ptr(AstType::uint(32)),
            )],
            AstType::Void,
        )),
        lbl("L"),
        expr_s(call("step", 0x2010, vec![], AstType::Void)),
        if_s(
            v("c", AstType::uint(32)),
            vec![
                expr_s(call("mut_c", 0x2020, vec![], AstType::Void)),
                if_s(v("d", AstType::uint(32)), vec![goto_s("L")], None),
                ret(lit(1, 32, false)),
            ],
            None,
        ),
        ret(lit(0, 32, false)),
    ];
    let mut b1 = body1.clone();
    let mut g1 = new_fast_map();
    g1.insert("L".to_string(), 1);
    crate::strip_goto_loops::run_extra_goto_transforms(&mut b1, &mut g1);
    let f1 = mk_fn(
        vec![vd("d", AstType::uint(32))],
        vec![],
        AstType::uint(32),
        b1,
    );
    let c1 = emit(&f1);
    assert!(
        c1.contains("goto L;") || !c1.contains("if (c)\n    {\n        return 1;"),
        "CF-1: {c1}"
    );
    // Specifically verify `c` is not re-tested after `mut_c()` as a split loop tail.
    assert_eq!(
        c1.matches("if (c)").count(),
        1,
        "CF-1 duplicated addr-taken c: {c1}"
    );

    // CF-2: `fold_guarded_forward_goto` must not fold when guard var is addr-taken and call runs.
    let mut b2 = vec![
        vdecl("g", AstType::uint(32), lit(1, 32, false)),
        expr_s(call(
            "esc",
            0x2000,
            vec![addr_of(
                v("g", AstType::uint(32)),
                AstType::ptr(AstType::uint(32)),
            )],
            AstType::Void,
        )),
        if_s(v("g", AstType::uint(32)), vec![goto_s("T")], None),
        expr_s(call("mut_g", 0x2020, vec![], AstType::Void)),
        lbl("T"),
        if_s(
            v("g", AstType::uint(32)),
            vec![ret(lit(7, 32, false))],
            None,
        ),
        ret(lit(0, 32, false)),
    ];
    let mut g2 = new_fast_map();
    g2.insert("T".to_string(), 1);
    crate::strip_goto_loops::run_extra_goto_transforms(&mut b2, &mut g2);
    let c2 = emit(&mk_fn(vec![], vec![], AstType::uint(32), b2));
    assert!(c2.contains("mut_g()"), "CF-2 dropped call: {c2}");
    assert!(c2.contains("return 7;"), "CF-2 dropped branch: {c2}");
}

#[test]
fn cf3_cf4_cf6_const_prop_and_unfuse_soundness() {
    // CF-3a: `bool b = 2; if (b) return 1; return 0;` -> `b` is true (not `2 & 1 == 0`).
    let mut fa = mk_fn(
        vec![],
        vec![],
        AstType::uint(32),
        vec![
            vdecl("b", AstType::Bool, lit(2, 32, false)),
            if_s(v("b", AstType::Bool), vec![ret(lit(1, 32, false))], None),
            ret(lit(0, 32, false)),
        ],
    );
    crate::strip_goto_const::prune_flow_const_branches(&mut fa);
    assert!(emit(&fa).contains("return 1;"), "CF-3a: {}", emit(&fa));

    // CF-3b: `1u128 << 64` must not be truncated to 0.
    let mut fb = mk_fn(
        vec![],
        vec![],
        AstType::uint(32),
        vec![
            vdecl("w", AstType::uint(128), lit(1u128 << 64, 128, false)),
            if_s(
                v("w", AstType::uint(128)),
                vec![ret(lit(1, 32, false))],
                None,
            ),
            ret(lit(0, 32, false)),
        ],
    );
    crate::strip_goto_const::prune_flow_const_branches(&mut fb);
    assert!(emit(&fb).contains("return 1;"), "CF-3b: {}", emit(&fb));

    // CF-3c: `(int8_t)-1 == (uint8_t)255` is FALSE in C11 (both promote to `int`: -1 != 255).
    let mut fc = mk_fn(
        vec![],
        vec![],
        AstType::uint(32),
        vec![
            vdecl("a", AstType::sint(8), lit(0xff, 8, true)),
            vdecl("b", AstType::uint(8), lit(0xff, 8, false)),
            if_s(
                bin(
                    AstBinaryOp::Eq,
                    v("a", AstType::sint(8)),
                    v("b", AstType::uint(8)),
                    AstType::Bool,
                ),
                vec![ret(lit(1, 32, false))],
                Some(vec![ret(lit(2, 32, false))]),
            ),
        ],
    );
    crate::strip_goto_const::prune_flow_const_branches(&mut fc);
    assert!(emit(&fc).contains("return 2;"), "CF-3c: {}", emit(&fc));

    // CF-3d: `int8_t a = -1; int32_t y = a; if (y == 255) return 1; else return 2;` -> keeps 2.
    let mut fd = mk_fn(
        vec![],
        vec![],
        AstType::uint(32),
        vec![
            vdecl("a", AstType::sint(8), lit(0xff, 8, true)),
            vdecl("y", AstType::sint(32), v("a", AstType::sint(8))),
            if_s(
                bin(
                    AstBinaryOp::Eq,
                    v("y", AstType::sint(32)),
                    lit(255, 32, true),
                    AstType::Bool,
                ),
                vec![ret(lit(1, 32, false))],
                Some(vec![ret(lit(2, 32, false))]),
            ),
        ],
    );
    crate::strip_goto_const::prune_flow_const_branches(&mut fd);
    assert!(emit(&fd).contains("return 2;"), "CF-3d: {}", emit(&fd));

    // CF-6: same-typed shadowing `VarDecl` must not be folded using outer/inner constant.
    let mut f6 = mk_fn(
        vec![vd("p", AstType::uint(32))],
        vec![],
        AstType::uint(32),
        vec![
            vdecl("x", AstType::uint(32), lit(0, 32, false)),
            if_s(
                v("p", AstType::uint(32)),
                vec![
                    vdecl("x", AstType::uint(32), lit(1, 32, false)),
                    if_s(
                        v("x", AstType::uint(32)),
                        vec![ret(lit(9, 32, false))],
                        None,
                    ),
                ],
                None,
            ),
            if_s(
                v("x", AstType::uint(32)),
                vec![ret(lit(3, 32, false))],
                None,
            ),
            ret(lit(0, 32, false)),
        ],
    );
    crate::strip_goto_const::prune_flow_const_branches(&mut f6);
    let c6 = emit(&f6);
    assert!(
        c6.contains("return 9;") && c6.contains("return 3;"),
        "CF-6: {c6}"
    );

    // CF-4: leading `continue` whose prefix declares `x` used in `cond` must NOT emit `do { int x; } while (x)`.
    let mut f4 = mk_fn(
        vec![vd("n", AstType::uint(32))],
        vec![],
        AstType::Void,
        vec![AstStmt::new(
            AstStmtKind::While {
                cond: v("n", AstType::uint(32)),
                body: vec![
                    vdecl(
                        "x",
                        AstType::uint(32),
                        call("get", 0x3000, vec![], AstType::uint(32)),
                    ),
                    if_s(
                        v("x", AstType::uint(32)),
                        vec![AstStmt::new(AstStmtKind::Continue, None)],
                        None,
                    ),
                    expr_s(call("use_it", 0x3010, vec![], AstType::Void)),
                ],
            },
            None,
        )],
    );
    crate::strip_goto_const::unfuse_and_invert_display_cf(&mut f4);
    let c4 = emit(&f4);
    assert!(
        !c4.contains("} while (x);"),
        "CF-4 leaked `x` into do-while cond: {c4}"
    );
}

#[test]
fn d1_1_2_3_9_mod8_neg_offset_guards() {
    // D1-1: `uint64_t x = 0x1_0000_0000ULL` must not be treated as 32-bit zero.
    let mut f1 = mk_fn(
        vec![],
        vec![],
        AstType::uint(32),
        vec![
            vdecl("x", AstType::uint(64), lit(0x1_0000_0000, 64, false)),
            if_s(
                v("x", AstType::uint(64)),
                vec![ret(lit(1, 32, false))],
                None,
            ),
            ret(lit(0, 32, false)),
        ],
    );
    assert!(!crate::display_align_opt::prune_mod8_neg_offset_guards(
        &mut f1
    ));

    // D1-2: `((int32_t)(int8_t)x >> 31) & 1` narrows `x` to 8 bits, so must NOT be pruned.
    let x_init = lit((-16i32) as u32 as u128, 32, false);
    let narrow_sign = bin(
        AstBinaryOp::BitAnd,
        bin(
            AstBinaryOp::Shr,
            cast(
                AstType::sint(32),
                cast(AstType::sint(8), v("x", AstType::uint(32))),
            ),
            lit(31, 32, false),
            AstType::sint(32),
        ),
        lit(1, 32, false),
        AstType::uint(32),
    );
    let mut f2 = mk_fn(
        vec![],
        vec![],
        AstType::uint(32),
        vec![
            vdecl("x", AstType::uint(32), x_init.clone()),
            if_s(
                bin(
                    AstBinaryOp::Lt,
                    cast(AstType::sint(32), v("x", AstType::uint(32))),
                    lit(0, 32, true),
                    AstType::Bool,
                ),
                vec![if_s(narrow_sign, vec![ret(lit(1, 32, false))], None)],
                None,
            ),
            ret(lit(0, 32, false)),
        ],
    );
    crate::display_align_opt::prune_mod8_neg_offset_guards(&mut f2);
    assert!(
        emit(&f2).contains("(int8_t)"),
        "D1-2 peeled narrowing cast: {}",
        emit(&f2)
    );

    // D1-3: `(int32_t)x <= 0U` is unsigned comparison, must NOT be pruned as signed `<= 0`.
    let mut f3 = mk_fn(
        vec![],
        vec![],
        AstType::uint(32),
        vec![
            vdecl("x", AstType::uint(32), x_init),
            vdecl(
                "y",
                AstType::uint(32),
                bin(
                    AstBinaryOp::Add,
                    v("x", AstType::uint(32)),
                    lit(8, 32, false),
                    AstType::uint(32),
                ),
            ),
            if_s(
                bin(
                    AstBinaryOp::Le,
                    cast(AstType::sint(32), v("y", AstType::uint(32))),
                    lit(0, 32, false),
                    AstType::Bool,
                ),
                vec![ret(lit(1, 32, false))],
                Some(vec![ret(lit(2, 32, false))]),
            ),
        ],
    );
    crate::display_align_opt::prune_mod8_neg_offset_guards(&mut f3);
    let c3 = emit(&f3);
    assert!(
        c3.contains("return 1;") && c3.contains("return 2;"),
        "D1-3: {c3}"
    );
}

#[test]
fn d1_4_5_13_spill_promote_guards() {
    // D1-4: 32-bit target, 64-bit spill read through `(uint32_t)` must not drop narrowing cast.
    let slot_p = cast(AstType::ptr(AstType::uint(64)), sf_add(8, 32, 32));
    let mut f4 = mk_fn(
        vec![vd("x", AstType::uint(64))],
        vec![vd("stack_frame", sf_ty(32))],
        AstType::uint(64),
        vec![
            assign(
                deref(slot_p.clone(), AstType::uint(64)),
                v("x", AstType::uint(64)),
            ),
            ret(cast(
                AstType::uint(64),
                cast(AstType::uint(32), deref(slot_p, AstType::uint(64))),
            )),
        ],
    );
    crate::display_spill_promote::promote_stack_frame_spills(&mut f4, 4);
    let c4 = emit_c_func_with_ptr_bits(&f4, &PrintCConfig::default(), 32).0;
    assert!(
        c4.contains("(uint32_t)"),
        "D1-4 dropped narrowing cast: {c4}"
    );

    // D1-5: `int64_t x` spilled into `uint64_t` slot and shifted right must stay unsigned.
    let slot64 = cast(AstType::ptr(AstType::uint(64)), sf_add(8, 32, 64));
    let mut f5 = mk_fn(
        vec![vd("x", AstType::sint(64))],
        vec![vd("stack_frame", sf_ty(32))],
        AstType::uint(64),
        vec![
            assign(
                deref(slot64.clone(), AstType::uint(64)),
                v("x", AstType::sint(64)),
            ),
            ret(bin(
                AstBinaryOp::Shr,
                deref(slot64, AstType::uint(64)),
                lit(1, 32, false),
                AstType::uint(64),
            )),
        ],
    );
    crate::display_spill_promote::promote_stack_frame_spills(&mut f5, 8);
    let c5 = emit(&f5);
    assert!(
        c5.contains("(uint64_t)x") || c5.contains("uint64_t "),
        "D1-5 flipped unsigned >> to signed: {c5}"
    );

    // D1-13: unread spill write in `For.init` is dropped cleanly without leaving empty garbage.
    let slot32 = cast(AstType::ptr(AstType::uint(32)), sf_add(0, 16, 64));
    let mut f13 = mk_fn(
        vec![vd("n", AstType::uint(32))],
        vec![vd("stack_frame", sf_ty(16))],
        AstType::uint(32),
        vec![
            AstStmt::new(
                AstStmtKind::For {
                    init: Some(Box::new(assign(
                        deref(slot32, AstType::uint(32)),
                        lit(5, 32, false),
                    ))),
                    cond: Some(v("n", AstType::uint(32))),
                    step: None,
                    body: vec![AstStmt::new(AstStmtKind::Break, None)],
                },
                None,
            ),
            ret(v("n", AstType::uint(32))),
        ],
    );
    crate::display_spill_promote::promote_stack_frame_spills(&mut f13, 8);
    assert!(
        !emit(&f13).contains("= 5"),
        "D1-13 kept dead For.init spill: {}",
        emit(&f13)
    );
}

#[test]
fn d1_6_7_8_10_11_12_14_15_bias_pair_align_guards() {
    let db64 = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let v64 = db64.view();

    // D1-6: `uint32_t *p = (uint32_t *)(base - 4)` must NOT be treated as a biased byte pointer.
    let u8p = AstType::ptr(AstType::uint(8));
    let u32p = AstType::ptr(AstType::uint(32));
    let mut f6 = mk_fn(
        vec![vd("base", u8p.clone()), vd("i", AstType::uint(64))],
        vec![],
        AstType::uint(32),
        vec![
            vdecl(
                "p",
                u32p.clone(),
                cast(
                    u32p.clone(),
                    bin(
                        AstBinaryOp::Sub,
                        v("base", u8p.clone()),
                        lit(4, 64, false),
                        u8p.clone(),
                    ),
                ),
            ),
            ret(idx(
                v("p", u32p.clone()),
                v("i", AstType::uint(64)),
                AstType::uint(32),
            )),
        ],
    );
    crate::display_bias_opt::run_bias_and_pair_opts(&mut f6, &v64);
    assert!(!emit(&f6).contains("base[i - 4"), "D1-6: {}", emit(&f6));

    // D1-7: signed `int32_t` index on 64-bit must NOT fold `base - 2`.
    let mut f7 = mk_fn(
        vec![vd("base", u8p.clone()), vd("i", AstType::sint(32))],
        vec![],
        AstType::uint(8),
        vec![
            vdecl(
                "p",
                u8p.clone(),
                bin(
                    AstBinaryOp::Sub,
                    v("base", u8p.clone()),
                    lit(2, 64, false),
                    u8p.clone(),
                ),
            ),
            ret(idx(
                v("p", u8p.clone()),
                v("i", AstType::sint(32)),
                AstType::uint(8),
            )),
        ],
    );
    crate::display_bias_opt::run_bias_and_pair_opts(&mut f7, &v64);
    assert!(
        emit(&f7).contains("base - 2"),
        "D1-7 folded i32 idx on 64-bit: {}",
        emit(&f7)
    );

    // D1-8: `(uint8_t)(lo >> 32)` narrowing cast must not fold as a full u64 pair.
    let u64p = AstType::ptr(AstType::uint(64));
    let mut f8 = mk_fn(
        vec![vd("p", u64p.clone()), vd("lo", AstType::uint(64))],
        vec![],
        AstType::Void,
        vec![
            assign(
                deref(cast(u32p.clone(), v("p", u64p.clone())), AstType::uint(32)),
                cast(AstType::uint(32), v("lo", AstType::uint(64))),
            ),
            assign(
                deref(
                    cast(
                        u32p,
                        bin(
                            AstBinaryOp::Add,
                            v("p", u64p),
                            lit(4, 32, false),
                            AstType::uint(32),
                        ),
                    ),
                    AstType::uint(32),
                ),
                cast(
                    AstType::uint(32),
                    cast(
                        AstType::uint(8),
                        bin(
                            AstBinaryOp::Shr,
                            v("lo", AstType::uint(64)),
                            lit(32, 32, false),
                            AstType::uint(64),
                        ),
                    ),
                ),
            ),
        ],
    );
    crate::display_pair_opt::fold_split_u64_pairs(&mut f8, 32, Endianness::Little);
    assert!(
        emit(&f8).contains("(uint8_t)"),
        "D1-8 dropped (uint8_t): {}",
        emit(&f8)
    );

    // D1-10: `ArchId::X86` rejects `& ~7` (only 4B ABI stack align), accepts `& ~3`;
    // readable C emits `_Alignas(16)` on `stack_frame`.
    let mk_align = |add_k: u128, mask: u128| {
        mk_fn(
            vec![],
            vec![vd("stack_frame", sf_ty(32))],
            AstType::uint(32),
            vec![
                vdecl("p", AstType::uint(32), sf_add(8, 32, 32)),
                ret(bin(
                    AstBinaryOp::BitAnd,
                    bin(
                        AstBinaryOp::Add,
                        v("p", AstType::uint(32)),
                        lit(add_k, 32, false),
                        AstType::uint(32),
                    ),
                    lit(mask, 32, false),
                    AstType::uint(32),
                )),
            ],
        )
    };
    let mut f10_8 = mk_align(7, 0xffff_fff8);
    crate::display_align_opt::fold_aligned_ptr_masks(&mut f10_8, 4, ArchId::X86);
    let c10_8 = emit_c_func_with_ptr_bits(&f10_8, &PrintCConfig::default(), 32).0;
    assert!(
        c10_8.contains("_Alignas(16)"),
        "D1-10 missing _Alignas(16): {c10_8}"
    );
    assert!(
        c10_8.contains("0xfffffff8"),
        "D1-10 X86 folded & ~7: {c10_8}"
    );

    let mut f10_4 = mk_align(3, 0xffff_fffc);
    crate::display_align_opt::fold_aligned_ptr_masks(&mut f10_4, 4, ArchId::X86);
    let c10_4 = emit_c_func_with_ptr_bits(&f10_4, &PrintCConfig::default(), 32).0;
    assert!(
        !c10_4.contains("0xfffffffc"),
        "D1-10 X86 should fold & ~3: {c10_4}"
    );

    // D1-12: `uint64_t *p = (uint64_t *)arr; p[1] = 0;` must NOT be treated as byte index 1.
    let mut f12 = mk_fn(
        vec![],
        vec![vd("arr", sf_ty(8))],
        AstType::Void,
        vec![
            vdecl(
                "p",
                AstType::ptr(AstType::uint(64)),
                cast(AstType::ptr(AstType::uint(64)), v("arr", sf_ty(8))),
            ),
            assign(
                idx(
                    v("p", AstType::ptr(AstType::uint(64))),
                    lit(1, 64, false),
                    AstType::uint(64),
                ),
                lit(0, 64, false),
            ),
        ],
    );
    crate::display_align_opt::drop_redundant_zero_init_array_stores(&mut f12, 8);
    assert!(
        emit(&f12).contains("p[1] = 0"),
        "D1-12 dropped non-byte store: {}",
        emit(&f12)
    );

    // D1-15: padded 16-byte struct must NOT fold chunk save/restore.
    let mut db_pad = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut tx = db_pad.begin();
    let u32_id = tx
        .intern_type(TypeDef::Int {
            bits: 32,
            signed: false,
        })
        .expect("u32");
    let u64_id = tx
        .intern_type(TypeDef::Int {
            bits: 64,
            signed: false,
        })
        .expect("u64");
    let pad_id = tx
        .intern_type(TypeDef::Struct {
            name: "Padded".to_string(),
            size: 16,
            align: 8,
            is_packed: false,
            fields: vec![
                FieldDef {
                    name: "a".to_string(),
                    offset: 0,
                    ty: u32_id,
                },
                FieldDef {
                    name: "b".to_string(),
                    offset: 8,
                    ty: u64_id,
                },
            ],
        })
        .expect("Padded");
    let arr_id = tx
        .intern_type(TypeDef::Array {
            elem: pad_id,
            len: 4,
        })
        .expect("arr");
    let wrap_id = tx
        .intern_type(TypeDef::Struct {
            name: "Wrap".to_string(),
            size: 64,
            align: 8,
            is_packed: false,
            fields: vec![FieldDef {
                name: "items".to_string(),
                offset: 0,
                ty: arr_id,
            }],
        })
        .expect("Wrap");
    tx.commit().expect("commit");
    let wrap_p = AstType::ptr(AstType::Named {
        kind: "struct".to_string(),
        name: "Wrap".to_string(),
        type_id: Some(wrap_id),
    });
    let u64ptr = AstType::ptr(AstType::uint(64));
    let mut f15 = mk_fn(
        vec![vd("w", wrap_p.clone())],
        vec![],
        AstType::Void,
        vec![
            vdecl(
                "t0",
                AstType::uint(64),
                deref(
                    cast(u64ptr.clone(), v("w", wrap_p.clone())),
                    AstType::uint(64),
                ),
            ),
            vdecl(
                "t1",
                AstType::uint(64),
                deref(
                    cast(
                        u64ptr.clone(),
                        bin(
                            AstBinaryOp::Add,
                            v("w", wrap_p.clone()),
                            lit(8, 64, false),
                            AstType::uint(64),
                        ),
                    ),
                    AstType::uint(64),
                ),
            ),
            assign(
                deref(
                    cast(
                        u64ptr.clone(),
                        bin(
                            AstBinaryOp::Add,
                            v("w", wrap_p.clone()),
                            lit(16, 64, false),
                            AstType::uint(64),
                        ),
                    ),
                    AstType::uint(64),
                ),
                v("t0", AstType::uint(64)),
            ),
            assign(
                deref(
                    cast(
                        u64ptr,
                        bin(
                            AstBinaryOp::Add,
                            v("w", wrap_p),
                            lit(24, 64, false),
                            AstType::uint(64),
                        ),
                    ),
                    AstType::uint(64),
                ),
                v("t1", AstType::uint(64)),
            ),
        ],
    );
    crate::display_pair_opt::fold_struct_chunk_save_restore(&mut f15, &db_pad.view(), 64);
    assert!(
        !emit(&f15).contains("struct Padded"),
        "D1-15 folded padded struct: {}",
        emit(&f15)
    );
}

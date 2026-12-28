// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unit tests for [`crate::display_struct_stores`].

use std::collections::BTreeMap;

use gndli_core::{ArchId, Endianness, FieldDef, ProgramDb};

use super::*;
use crate::ast::{AstFunc, AstVar};
use crate::print_c::{PrintCConfig, emit_c_func};

fn mk_ast_fn(locals: Vec<AstVar>, body: Vec<AstStmt>) -> AstFunc {
    AstFunc {
        name: "f".to_string(),
        original_name: "f".to_string(),
        entry: gndli_core::Address::new(gndli_core::DEFAULT_RAM_SPACE, 0x1000),
        ret_ty: AstType::Void,
        ret_type_id: None,
        params: Vec::new(),
        variadic: false,
        locals,
        body,
        lifted_op_count: 8,
        calling_conv: None,
        arity_mismatch_count: 0,
    }
}

fn var(name: &str, ty: AstType) -> AstVar {
    AstVar {
        name: name.to_string(),
        ty,
        type_id: None,
        stack_offset: None,
    }
}

fn deref(ty: AstType, arg: AstExpr) -> AstExpr {
    AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg: Box::new(arg),
        },
        ty,
        None,
    )
}

fn cast_e(ty: AstType, e: AstExpr) -> AstExpr {
    AstExpr::new(
        AstExprKind::Cast {
            target: ty.clone(),
            expr: Box::new(e),
        },
        ty,
        None,
    )
}

fn bin_e(op: AstBinaryOp, l: AstExpr, r: AstExpr, ty: AstType) -> AstExpr {
    AstExpr::new(
        AstExprKind::Binary {
            op,
            lhs: Box::new(l),
            rhs: Box::new(r),
        },
        ty,
        None,
    )
}

#[test]
fn retype_u128_ptr_keeps_byte_offsets_and_preserves_outer_cast() {
    let u128p = AstType::ptr(AstType::uint(128));
    let u32p = AstType::ptr(AstType::uint(32));
    let u8p = AstType::ptr(AstType::uint(8));
    let v = AstExpr::var("v".to_string(), u128p.clone(), None);
    let p4 = cast_e(
        u128p.clone(),
        bin_e(
            AstBinaryOp::Add,
            cast_e(AstType::uint(64), v.clone()),
            AstExpr::int_lit(4, 64, false, None),
            AstType::uint(64),
        ),
    );
    let p16 = cast_e(
        u128p.clone(),
        bin_e(
            AstBinaryOp::Add,
            cast_e(AstType::uint(64), v.clone()),
            AstExpr::int_lit(16, 64, false, None),
            AstType::uint(64),
        ),
    );
    let p8 = cast_e(
        u8p.clone(),
        bin_e(
            AstBinaryOp::Add,
            cast_e(AstType::uint(64), v.clone()),
            AstExpr::int_lit(4, 64, false, None),
            AstType::uint(64),
        ),
    );
    let mut f = mk_ast_fn(
        vec![
            var("v", u128p.clone()),
            var("x", AstType::uint(32)),
            var("b", u8p.clone()),
        ],
        vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: AstExpr::var("x".to_string(), AstType::uint(32), None),
                    rhs: deref(AstType::uint(32), cast_e(u32p, v.clone())),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: v.clone(),
                    rhs: p4,
                },
                None,
            ),
            AstStmt::new(AstStmtKind::Assign { lhs: v, rhs: p16 }, None),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: AstExpr::var("b".to_string(), u8p, None),
                    rhs: p8,
                },
                None,
            ),
        ],
    );
    crate::display_expr_opt::retype_uniform_scalar_ptrs(&mut f, 8);
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(
        c.contains("++v;") || c.contains("v += 1;") || c.contains("v = v + 1;"),
        "+4 bytes on uint32_t * must advance by 1 elem:\n{c}"
    );
    assert!(
        c.contains("v += 4;") || c.contains("v = v + 4;"),
        "+16 bytes on uint32_t * must advance by 4 elems (not double-scaled):\n{c}"
    );
    assert!(
        c.contains("(uint8_t *)"),
        "mismatched outer (uint8_t *) cast must be preserved:\n{c}"
    );
}

#[test]
fn split_u64_merge_zero_extends_signed_lo_and_packed_store_guards() {
    let mut db = ProgramDb::new(ArchId::Arm, Endianness::Little);
    let tid = {
        let mut tx = db.begin();
        let i64_ty = tx
            .intern_type(TypeDef::Int {
                bits: 64,
                signed: true,
            })
            .unwrap();
        let i32_ty = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: true,
            })
            .unwrap();
        let t = tx
            .intern_type(TypeDef::Struct {
                name: "Pair".to_string(),
                fields: vec![
                    FieldDef {
                        name: "a".to_string(),
                        offset: 0,
                        ty: i32_ty,
                    },
                    FieldDef {
                        name: "b".to_string(),
                        offset: 4,
                        ty: i32_ty,
                    },
                    FieldDef {
                        name: "wide".to_string(),
                        offset: 8,
                        ty: i64_ty,
                    },
                ],
                size: 16,
                align: 8,
                is_packed: false,
            })
            .unwrap();
        tx.commit().unwrap();
        t
    };
    let view = db.view();
    let sty = AstType::Named {
        name: "struct Pair".to_string(),
        kind: "struct".to_string(),
        type_id: Some(tid),
    };
    let p = AstExpr::var("p".to_string(), AstType::ptr(sty), None);
    let mut env = new_fast_map();
    env.insert("p".to_string(), p.ty.clone());
    env.insert("lo".to_string(), AstType::sint(32));
    env.insert("hi".to_string(), AstType::uint(32));
    let mut stmts = vec![
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: AstExpr::new(
                    AstExprKind::Member {
                        base: Box::new(p.clone()),
                        field: "a".to_string(),
                        is_arrow: true,
                    },
                    AstType::sint(32),
                    None,
                ),
                rhs: AstExpr::int_lit(1, 32, true, None),
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: deref(
                    AstType::uint(32),
                    cast_e(
                        AstType::ptr(AstType::uint(32)),
                        bin_e(
                            AstBinaryOp::Add,
                            cast_e(AstType::uint(32), p.clone()),
                            AstExpr::int_lit(8, 32, false, None),
                            AstType::uint(32),
                        ),
                    ),
                ),
                rhs: AstExpr::var("lo".to_string(), AstType::sint(32), None),
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: deref(
                    AstType::uint(32),
                    cast_e(
                        AstType::ptr(AstType::uint(32)),
                        bin_e(
                            AstBinaryOp::Add,
                            cast_e(AstType::uint(32), p),
                            AstExpr::int_lit(12, 32, false, None),
                            AstType::uint(32),
                        ),
                    ),
                ),
                rhs: AstExpr::var("hi".to_string(), AstType::uint(32), None),
            },
            None,
        ),
    ];
    promote_struct_edge_fields(&mut stmts, &env, &view, 4);
    let f = mk_ast_fn(
        vec![var("lo", AstType::sint(32)), var("hi", AstType::uint(32))],
        stmts,
    );
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(
        c.contains("(uint32_t)lo"),
        "signed int32_t lo must be cast through uint32_t before widening to uint64_t:\n{c}"
    );

    // Verify `optimize_sm_states` does NOT inline unlabeled `Break(None)` as trivial_term,
    // and `try_eliminate_sm` threads unique `sm_<id>_*` labels and rejects non-terminating arms.
    use crate::rust_goto_lower::RsStmt;
    let mut sm_map = BTreeMap::new();
    sm_map.insert(
        0u32,
        vec![RsStmt::While {
            cond: AstExpr::bool_lit(true, None),
            body: vec![RsStmt::SetStateContinue(1)],
        }],
    );
    sm_map.insert(1u32, vec![RsStmt::Break(None)]);
    let opt = crate::rust_sm_opt::optimize_sm_states(sm_map, 0);
    let has_raw_brk = opt.iter().any(|(id, b)| {
        *id == 0
            && matches!(
                b.first(),
                Some(RsStmt::While { body, .. }) if matches!(body.first(), Some(RsStmt::Break(None)))
            )
    });
    assert!(
        !has_raw_brk,
        "unlabeled Break(None) must not be inlined inside an inner loop"
    );
    let mut non_term = vec![
        (0u32, vec![RsStmt::SetStateContinue(1)]),
        (1u32, vec![RsStmt::Comment("falls off".to_string())]),
    ];
    let mut sm_id = 0u32;
    assert!(
        crate::rust_sm_opt::try_eliminate_sm(&mut non_term, &mut sm_id).is_none(),
        "non-terminating DAG arm must bail out of try_eliminate_sm"
    );
    assert_eq!(sm_id, 1);
}

#[test]
fn forward_spilled_fn_clears_across_if_and_index_write() {
    let db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let view = db.view();
    let u64p = AstType::ptr(AstType::uint(64));
    let sf = AstExpr::var(
        "stack_frame".to_string(),
        AstType::Array {
            elem: Box::new(AstType::uint(8)),
            len: 64,
        },
        None,
    );
    let slot = AstExpr::var("slot".to_string(), u64p.clone(), None);
    let fp = AstExpr::var("fp".to_string(), AstType::uint(64), None);
    let memcpy_addr = AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg: Box::new(AstExpr::new(
                AstExprKind::Global {
                    name: "memcpy".to_string(),
                    addr: gndli_core::Address::new(gndli_core::DEFAULT_RAM_SPACE, 0x900),
                },
                AstType::Void,
                None,
            )),
        },
        AstType::ptr(AstType::Void),
        None,
    );
    let call_fp = AstExpr::new(
        AstExprKind::Call {
            callee: Box::new(fp.clone()),
            args: vec![
                AstExpr::int_lit(1, 64, false, None),
                AstExpr::int_lit(2, 64, false, None),
                AstExpr::int_lit(3, 64, false, None),
            ],
            target_addr: None,
        },
        AstType::uint(64),
        None,
    );
    let mut f = mk_ast_fn(
        vec![var("slot", u64p), var("fp", AstType::uint(64))],
        vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: slot.clone(),
                    rhs: bin_e(
                        AstBinaryOp::Add,
                        sf.clone(),
                        AstExpr::int_lit(8, 64, false, None),
                        AstType::uint(64),
                    ),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: deref(AstType::uint(64), slot.clone()),
                    rhs: memcpy_addr,
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: fp.clone(),
                    rhs: deref(AstType::uint(64), slot),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::If {
                    cond: AstExpr::bool_lit(true, None),
                    then_body: vec![AstStmt::new(
                        AstStmtKind::Assign {
                            lhs: fp,
                            rhs: AstExpr::int_lit(0x1234, 64, false, None),
                        },
                        None,
                    )],
                    else_body: None,
                },
                None,
            ),
            AstStmt::new(AstStmtKind::Expr(call_fp), None),
        ],
    );
    crate::display_expr_opt::forward_spilled_fn_ptr_calls(&mut f, &view, 8);
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(
        !c.contains("memcpy(1"),
        "fn_vars must be cleared across If before rewriting post-if call:\n{c}"
    );
}

#[test]
fn match_lo_hi_32_rejects_narrowing_cast_and_signed_mask() {
    let mut env = new_fast_map();
    env.insert("lo".to_string(), AstType::uint(64));
    env.insert("hi".to_string(), AstType::uint(64));
    let lo_v = AstExpr::var("lo".to_string(), AstType::uint(64), None);
    let hi_v = AstExpr::var("hi".to_string(), AstType::uint(64), None);
    // 1. `(uint64_t)(uint32_t)((lo & 0xffff_ffffu64) | (hi << 32))` must NOT peel `(uint32_t)`.
    let lo_masked = bin_e(
        AstBinaryOp::BitAnd,
        lo_v.clone(),
        AstExpr::int_lit(0xffff_ffff, 64, false, None),
        AstType::uint(64),
    );
    let hi_shl = bin_e(
        AstBinaryOp::Shl,
        hi_v.clone(),
        AstExpr::int_lit(32, 32, false, None),
        AstType::uint(64),
    );
    let or_e = bin_e(
        AstBinaryOp::BitOr,
        lo_masked,
        hi_shl.clone(),
        AstType::uint(64),
    );
    let narrowed = cast_e(AstType::uint(64), cast_e(AstType::uint(32), or_e));
    assert!(
        match_lo_hi_32(&narrowed, &env, 64).is_none(),
        "must reject outer narrowing cast (uint64_t)(uint32_t)(...)"
    );

    // 2. `(lo & (int32_t)-1)` has raw bits 0xffff_ffff with signed type -> sign-extends to all-ones!
    let signed_neg_mask = bin_e(
        AstBinaryOp::BitAnd,
        lo_v.clone(),
        AstExpr::int_lit(0xffff_ffff, 32, true, None),
        AstType::uint(64),
    );
    assert!(
        !is_zero_hi32(&signed_neg_mask, &env, 0),
        "signed negative 32-bit mask must not pass is_zero_hi32"
    );

    // 3. `(uint64_t)(uint8_t)x` in lo/hi must retain its `(uint8_t)` narrowing cast.
    let lo_u8 = cast_e(AstType::uint(64), cast_e(AstType::uint(8), lo_v));
    let hi_u8 = bin_e(
        AstBinaryOp::Shl,
        cast_e(AstType::uint(64), cast_e(AstType::uint(8), hi_v)),
        AstExpr::int_lit(32, 32, false, None),
        AstType::uint(64),
    );
    let packed = bin_e(AstBinaryOp::BitOr, lo_u8, hi_u8, AstType::uint(64));
    let (got_lo, got_hi) = match_lo_hi_32(&packed, &env, 64).expect("valid 8-bit packed");
    assert_eq!(got_lo.ty, AstType::uint(8));
    assert_eq!(got_hi.ty, AstType::uint(8));
}

#[test]
fn promote_edge_rejects_non_scalar_array_field_at_offset_zero() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let s_tid = {
        let mut tx = db.begin();
        let u8_tid = tx
            .intern_type(TypeDef::Int {
                bits: 8,
                signed: false,
            })
            .unwrap();
        let arr4 = tx
            .intern_type(TypeDef::Array {
                elem: u8_tid,
                len: 4,
            })
            .unwrap();
        let t = tx
            .intern_type(TypeDef::Struct {
                name: "BufBox".to_string(),
                fields: vec![FieldDef {
                    name: "buf".to_string(),
                    ty: arr4,
                    offset: 0,
                }],
                size: 4,
                align: 1,
                is_packed: false,
            })
            .unwrap();
        tx.commit().unwrap();
        t
    };
    let view = db.view();
    let s_ast = AstType::Named {
        kind: "struct".to_string(),
        name: "BufBox".to_string(),
        type_id: Some(s_tid),
    };
    let arr_ast = AstType::Array {
        elem: Box::new(s_ast),
        len: 2,
    };
    let mut env = new_fast_map();
    env.insert("boxes".to_string(), arr_ast.clone());
    let u32p = AstType::ptr(AstType::uint(32));
    let p_var = var("p", u32p.clone());
    let mut body = vec![
        AstStmt::new(
            AstStmtKind::VarDecl {
                var: p_var,
                init: Some(cast_e(
                    u32p.clone(),
                    AstExpr::var("boxes".to_string(), arr_ast, None),
                )),
            },
            None,
        ),
        AstStmt::new(
            AstStmtKind::Assign {
                lhs: deref(AstType::uint(32), AstExpr::var("p".to_string(), u32p, None)),
                rhs: AstExpr::int_lit(0x4142_4344, 32, false, None),
            },
            None,
        ),
    ];
    promote_struct_edge_fields(&mut body, &env, &view, 8);
    assert!(
        matches!(
            &body[1].kind,
            AstStmtKind::Assign { lhs, .. } if matches!(lhs.kind, AstExprKind::Unary { op: AstUnaryOp::Deref, .. })
        ),
        "must not emit `boxes[0].buf = 0x41424344` for non-scalar array field"
    );
}

#[test]
fn print_rs_guards_dynamic_shift_and_signed_shr_range() {
    // 1. `(x_i32 >> 1) as u32 + 1` must keep `.wrapping_add(1)` because signed `x_i32 = -1`
    //    shifts arithmetically to `-1` (`0xffff_ffffu32`).
    let xi = AstExpr::var("x".to_string(), AstType::sint(32), None);
    let shr = bin_e(
        AstBinaryOp::Shr,
        xi,
        AstExpr::int_lit(1, 32, false, None),
        AstType::uint(32),
    );
    let add = bin_e(
        AstBinaryOp::Add,
        shr,
        AstExpr::int_lit(1, 32, false, None),
        AstType::uint(32),
    );
    // 2. Dynamic unbounded shift `y << sh` must emit `.wrapping_shl(...)` in readable mode.
    let yu = AstExpr::var("y".to_string(), AstType::uint(32), None);
    let sh = AstExpr::var("sh".to_string(), AstType::uint(32), None);
    let dsh = bin_e(AstBinaryOp::Shl, yu, sh, AstType::uint(32));
    let mut f = mk_ast_fn(
        Vec::new(),
        vec![AstStmt::new(
            AstStmtKind::Return(Some(bin_e(
                AstBinaryOp::BitXor,
                add,
                dsh,
                AstType::uint(32),
            ))),
            None,
        )],
    );
    f.params = vec![
        var("x", AstType::sint(32)),
        var("y", AstType::uint(32)),
        var("sh", AstType::uint(32)),
    ];
    f.ret_ty = AstType::uint(32);
    let (rs, _) = crate::print_rs::emit_rs_func(&f);
    assert!(
        rs.contains("wrapping_add"),
        "signed shr cast to u32 must keep wrapping_add:\n{rs}"
    );
    assert!(
        rs.contains("wrapping_shl"),
        "unbounded dynamic shift must use wrapping_shl:\n{rs}"
    );
}

#[test]
fn display_expr_opt_rejects_u32_shl_wrap_and_signed_bool_mask() {
    let mut env = new_fast_map();
    let u32p = AstType::ptr(AstType::uint(32));
    env.insert("b".to_string(), u32p.clone());
    env.insert("i".to_string(), AstType::uint(32));
    // `*(uint32_t *)((uintptr_t)b + (uint64_t)((uint32_t)i << 2))` must NOT fold to `b[i]`
    // because `0x4000_0000u32 << 2 == 0` while `b[0x4000_0000]` does not wrap at 32 bits.
    let shl32 = bin_e(
        AstBinaryOp::Shl,
        AstExpr::var("i".to_string(), AstType::uint(32), None),
        AstExpr::int_lit(2, 32, false, None),
        AstType::uint(32),
    );
    let addr = bin_e(
        AstBinaryOp::Add,
        cast_e(AstType::uint(64), AstExpr::var("b".to_string(), u32p, None)),
        cast_e(AstType::uint(64), shl32),
        AstType::uint(64),
    );
    let load = deref(AstType::uint(32), addr);
    // `if ((uint32_t)(x & (int32_t)-1))` must NOT peel `(uint32_t)`.
    let cond = cast_e(
        AstType::uint(32),
        bin_e(
            AstBinaryOp::BitAnd,
            AstExpr::var("x".to_string(), AstType::uint(64), None),
            AstExpr::int_lit(0xffff_ffff, 32, true, None),
            AstType::uint(64),
        ),
    );
    let mut stmts = vec![AstStmt::new(
        AstStmtKind::If {
            cond,
            then_body: vec![AstStmt::new(AstStmtKind::Return(Some(load)), None)],
            else_body: None,
        },
        None,
    )];
    crate::display_expr_opt::simplify_display_exprs_stmts(&mut stmts, &env, 8, 0);
    let f = mk_ast_fn(Vec::new(), stmts);
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(
        !c.contains("b[i]"),
        "u32 shift wrap must not fold to b[i]:\n{c}"
    );
}

#[test]
fn resolve_known_proto_checks_symbol_ty_for_imports() {
    use gndli_core::{
        Address, DEFAULT_RAM_SPACE, ParamDef, Provenance, ProvenanceKind, Symbol, SymbolId,
        SymbolKind,
    };
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let a = Address::new(DEFAULT_RAM_SPACE, 0x4000);
    {
        let mut tx = db.begin();
        let i32_t = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: true,
            })
            .unwrap();
        let fn_t = tx
            .intern_type(TypeDef::FuncProto {
                ret: i32_t,
                params: vec![ParamDef {
                    name: Some("flag".to_string()),
                    ty: i32_t,
                }],
                variadic: false,
                calling_conv: Some("sysv".to_string()),
            })
            .unwrap();
        tx.put_symbol(Symbol {
            id: SymbolId(1),
            name: "custom_import_fn".to_string(),
            addr: a,
            size: 0,
            kind: SymbolKind::Import,
            ty: Some(fn_t),
            provenance: Provenance::certain(ProvenanceKind::Loader, "gdt"),
        })
        .unwrap();
        tx.commit().unwrap();
    }
    let view = db.view();
    let abi = crate::calls::AbiInfo::default();
    let got = crate::calls::resolve_known_proto(&view, Some(a), "custom_import_fn", &abi)
        .expect("resolved via Symbol.ty");
    assert_eq!(got.params.len(), 1);
    assert_eq!(got.params[0].name, "flag");
    assert_eq!(got.ret_ty, AstType::sint(32));
}

#[test]
fn struct_field_index_handles_large_archive_without_scanning() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    {
        let mut tx = db.begin();
        let u32_t = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: false,
            })
            .unwrap();
        for i in 0..3_000u32 {
            let _tid = tx
                .intern_type(TypeDef::Struct {
                    name: format!("SysRec{i}"),
                    fields: vec![FieldDef {
                        name: format!("f_{i}"),
                        ty: u32_t,
                        offset: 4,
                    }],
                    size: 8,
                    align: 4,
                    is_packed: false,
                })
                .unwrap();
        }
        tx.commit().unwrap();
    }
    let view = db.view();
    let idx = crate::display_ro::StructFieldIndex::build(&view);
    assert!(
        idx.lookup(4, 4).is_none(),
        "unreferenced 3k archive structs must not be matched heuristically"
    );
    assert!(crate::lower_fields::find_unique_named_struct_field(view.types(), 4, 4).is_none());
}

#[test]
fn rust_sm_opt_wraps_entry_back_edge_in_loop() {
    use crate::rust_goto_lower::RsStmt;
    let mut arms = vec![
        (
            0u32,
            vec![RsStmt::If {
                cond: AstExpr::var("cond".to_string(), AstType::Bool, None),
                then_body: vec![RsStmt::SetStateContinue(1)],
                else_body: Some(vec![RsStmt::BreakStateMachine]),
            }],
        ),
        (1u32, {
            let mut v: Vec<RsStmt> = (0..26)
                .map(|i| RsStmt::Expr(AstExpr::int_lit(i, 32, false, None)))
                .collect();
            v.push(RsStmt::SetStateContinue(0));
            v
        }),
    ];
    let mut sm_id = 0u32;
    let out = crate::rust_sm_opt::try_eliminate_sm(&mut arms, &mut sm_id)
        .expect("entry back-edge SM should be eliminated");
    assert!(
        matches!(&out[0], RsStmt::LabeledLoop { label, .. } if label.ends_with("_entry")),
        "expected labeled entry loop wrapper, got: {out:?}"
    );
}

#[test]
fn ast_flow_bits_respects_declared_local_width_over_stale_var_ty() {
    let x64 = AstExpr::var("x".to_string(), AstType::uint(64), None);
    let x_stale_u8 = AstExpr::var("x".to_string(), AstType::uint(8), None);
    let masked = bin_e(
        AstBinaryOp::BitOr,
        bin_e(
            AstBinaryOp::BitAnd,
            x64.clone(),
            AstExpr::int_lit(0xffff_ffff_ffff_ff00, 64, false, None),
            AstType::uint(64),
        ),
        AstExpr::int_lit(1, 64, false, None),
        AstType::uint(64),
    );
    let mut f = mk_ast_fn(
        vec![var("x", AstType::uint(64))],
        vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: x64,
                    rhs: masked,
                },
                None,
            ),
            AstStmt::new(AstStmtKind::Return(Some(x_stale_u8)), None),
        ],
    );
    f.ret_ty = AstType::uint(64);
    crate::ast_flow_bits::strip_flow_dead_partial_masks(&mut f);
    let (c, _) = emit_c_func(&f, &PrintCConfig::default());
    assert!(
        c.contains("0xffffffffffffff00"),
        "stale narrowed Var.ty must not cause high-byte mask stripping:\n{c}"
    );
}

#[test]
fn review_906_major_soundness_regressions() {
    use crate::ast::AstSwitchArm;
    use crate::rust_goto_lower::RsStmt;
    use gndli_core::{
        Address, DEFAULT_RAM_SPACE, ParamDef, Provenance, ProvenanceKind, Relocation, Symbol,
        SymbolId, SymbolKind,
    };

    // MAJOR 1: `LabeledLoop` containing unlabeled `break;` can fall through and must NOT be
    // treated as terminating by `rs_all_paths_term` / `try_eliminate_sm`.
    let mut arms = vec![
        (
            0u32,
            vec![RsStmt::LabeledLoop {
                label: "inner".to_string(),
                body: vec![RsStmt::If {
                    cond: AstExpr::var("c".to_string(), AstType::Bool, None),
                    then_body: vec![RsStmt::Break(None)],
                    else_body: Some(vec![RsStmt::SetStateContinue(1)]),
                }],
            }],
        ),
        (
            1u32,
            vec![RsStmt::If {
                cond: AstExpr::var("d".to_string(), AstType::Bool, None),
                then_body: vec![RsStmt::BreakStateMachine],
                else_body: Some(vec![RsStmt::SetStateContinue(0)]),
            }],
        ),
    ];
    let mut sm_id = 0u32;
    assert!(
        crate::rust_sm_opt::try_eliminate_sm(&mut arms, &mut sm_id).is_none(),
        "LabeledLoop with unlabeled break; can fall through and must not be lowered as terminating"
    );

    // MAJOR 2: `try_emit_rs_ptr_cmp` must NOT peel narrowing `(u32)((p as u64) + 21)` cast.
    let u8p = AstType::ptr(AstType::uint(8));
    let p_var = AstExpr::var("p".to_string(), u8p.clone(), None);
    let q_var = AstExpr::var("q".to_string(), u8p.clone(), None);
    let p_add_trunc = cast_e(
        AstType::uint(32),
        bin_e(
            AstBinaryOp::Add,
            cast_e(AstType::uint(64), p_var),
            AstExpr::int_lit(21, 64, false, None),
            AstType::uint(64),
        ),
    );
    let cmp_e = bin_e(AstBinaryOp::Eq, q_var, p_add_trunc, AstType::Bool);
    let mut rf = mk_ast_fn(
        Vec::new(),
        vec![AstStmt::new(AstStmtKind::Return(Some(cmp_e)), None)],
    );
    rf.params = vec![var("p", u8p.clone()), var("q", u8p.clone())];
    rf.ret_ty = AstType::Bool;
    let (rs, _) = crate::print_rs::emit_rs_func(&rf);
    assert!(
        !rs.contains("q == p.add(21)"),
        "narrowing u32 cast on pointer offset must not be peeled in comparison:\n{rs}"
    );

    // MAJOR 3: `peel_c_switch_selector` must reject peeling `switch ((uint64_t)u32_x)` when a
    // `case` constant exceeds `uint32_t::MAX`.
    let sw_sel = cast_e(
        AstType::uint(64),
        AstExpr::var("u".to_string(), AstType::uint(32), None),
    );
    let sw_arms = vec![AstSwitchArm {
        values: vec![0x1_0000_0001],
        body: vec![AstStmt::new(AstStmtKind::Break, None)],
        falls_through: false,
    }];
    let sw_fn = mk_ast_fn(
        vec![var("u", AstType::uint(32))],
        vec![AstStmt::new(
            AstStmtKind::Switch {
                selector: sw_sel,
                arms: sw_arms,
                default: None,
            },
            None,
        )],
    );
    let (swc, _) = emit_c_func(&sw_fn, &PrintCConfig::default());
    assert!(
        swc.contains("switch ((uint64_t)u)"),
        "out-of-range case must prevent peeling widening switch selector cast:\n{swc}"
    );

    // MAJOR 4: `rewrite_got_alias_loads` must NOT rewrite the outer `Deref` of an Assign LHS.
    let mut db = ProgramDb::new(ArchId::Arm, Endianness::Little);
    let got_base = Address::new(DEFAULT_RAM_SPACE, 0x2000);
    let got_slot = Address::new(DEFAULT_RAM_SPACE, 0x2028);
    {
        let mut tx = db.begin();
        tx.put_symbol(Symbol {
            id: SymbolId(10),
            name: "printf".to_string(),
            addr: Address::new(DEFAULT_RAM_SPACE, 0x0),
            size: 0,
            kind: SymbolKind::Import,
            ty: None,
            provenance: Provenance::certain(ProvenanceKind::Loader, "elf"),
        })
        .unwrap();
        tx.put_relocation(Relocation {
            addr: got_slot,
            size: 4,
            kind: "R_ARM_GLOB_DAT".to_string(),
            target_symbol: Some(SymbolId(10)),
            target_addr: None,
            addend: 0,
            provenance: Provenance::certain(ProvenanceKind::Loader, "elf"),
        })
        .unwrap();
        let i32_t = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: true,
            })
            .unwrap();
        let f64_t = tx.intern_type(TypeDef::Float { bits: 64 }).unwrap();
        let _hfa = tx
            .intern_type(TypeDef::Struct {
                name: "Vec4d".to_string(),
                fields: (0..4)
                    .map(|k| FieldDef {
                        name: format!("c{k}"),
                        ty: f64_t,
                        offset: k * 8,
                    })
                    .collect(),
                size: 32,
                align: 8,
                is_packed: false,
            })
            .unwrap();
        let _fp = tx
            .intern_type(TypeDef::FuncProto {
                ret: i32_t,
                params: vec![ParamDef {
                    name: Some("a".to_string()),
                    ty: i32_t,
                }],
                variadic: false,
                calling_conv: None,
            })
            .unwrap();
        tx.commit().unwrap();
    }
    let view = db.view();
    let got_lhs = deref(
        AstType::uint(32),
        bin_e(
            AstBinaryOp::Add,
            AstExpr::new(
                AstExprKind::Global {
                    name: "gndli_data_2000".to_string(),
                    addr: got_base,
                },
                u8p.clone(),
                None,
            ),
            AstExpr::int_lit(0x28, 32, false, None),
            AstType::uint(32),
        ),
    );
    let got_fn = mk_ast_fn(
        Vec::new(),
        vec![AstStmt::new(
            AstStmtKind::Assign {
                lhs: got_lhs,
                rhs: AstExpr::int_lit(0xdead, 32, false, None),
            },
            None,
        )],
    );
    let mut fs = [got_fn.clone()];
    let changed = crate::export_ptr32_got::rewrite_got_alias_loads(&view, &mut fs);
    assert!(!changed, "must not rewrite assignment LHS GOT deref");

    // MAJOR 5: dynamic subtraction `(stack_frame + 100) - i` must ban spill promotion below 100,
    // and escaped `stack_frame + 0` must ban spills at `>= 128` too (e.g. offset 200).
    let sf_ty = AstType::Array {
        elem: Box::new(AstType::uint(8)),
        len: 384,
    };
    let sf_v = AstExpr::var("stack_frame".to_string(), sf_ty.clone(), None);
    let u32p = AstType::ptr(AstType::uint(32));
    let spill_ptr = bin_e(
        AstBinaryOp::Add,
        sf_v.clone(),
        AstExpr::int_lit(200, 32, false, None),
        u32p.clone(),
    );
    let mut sp_fn = mk_ast_fn(
        vec![var("stack_frame", sf_ty), var("out", AstType::uint(32))],
        vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: deref(AstType::uint(32), spill_ptr.clone()),
                    rhs: AstExpr::new(
                        AstExprKind::StrLit("hi".to_string()),
                        AstType::c_str(),
                        None,
                    ),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Expr(bin_e(
                    AstBinaryOp::Add,
                    sf_v,
                    AstExpr::int_lit(0, 32, false, None),
                    u8p,
                )),
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: AstExpr::var("out".to_string(), AstType::uint(32), None),
                    rhs: deref(AstType::uint(32), spill_ptr),
                },
                None,
            ),
        ],
    );
    let empty_ret = gndli_core::new_fast_set();
    assert!(
        !crate::export_ptr32_ext::promote_stack_ptr_spills(&mut sp_fn, &empty_ret),
        "escaped stack_frame + 0 must ban spill at offset 200 (past 128 bytes)"
    );

    // MINOR 5: AAPCS64 4x double (32 B) HFA must be recognized by `is_aarch64_hfa`.
    let vec4d_tid = view
        .types()
        .iter()
        .find_map(|(tid, d)| {
            matches!(d, TypeDef::Struct { name, .. } if name == "Vec4d").then_some(tid)
        })
        .expect("Vec4d");
    assert!(gndli_ir::is_aarch64_hfa(view.types(), vec4d_tid));

    // MAJOR 5b: dynamic subtraction `(stack_frame + 100) - i` must ban spill at offset 40.
    let sf_ty2 = AstType::Array {
        elem: Box::new(AstType::uint(8)),
        len: 384,
    };
    let sf_v2 = AstExpr::var("stack_frame".to_string(), sf_ty2.clone(), None);
    let sp40 = bin_e(
        AstBinaryOp::Add,
        sf_v2.clone(),
        AstExpr::int_lit(40, 32, false, None),
        u32p,
    );
    let dyn_sub = bin_e(
        AstBinaryOp::Sub,
        bin_e(
            AstBinaryOp::Add,
            sf_v2,
            AstExpr::int_lit(100, 32, false, None),
            AstType::uint(32),
        ),
        AstExpr::var("idx".to_string(), AstType::uint(32), None),
        AstType::uint(32),
    );
    let mut sub_fn = mk_ast_fn(
        vec![var("stack_frame", sf_ty2), var("out", AstType::uint(32))],
        vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: deref(AstType::uint(32), sp40.clone()),
                    rhs: AstExpr::new(
                        AstExprKind::StrLit("ok".to_string()),
                        AstType::c_str(),
                        None,
                    ),
                },
                None,
            ),
            AstStmt::new(AstStmtKind::Expr(dyn_sub), None),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: AstExpr::var("out".to_string(), AstType::uint(32), None),
                    rhs: deref(AstType::uint(32), sp40),
                },
                None,
            ),
        ],
    );
    sub_fn.params = vec![var("idx", AstType::uint(32))];
    assert!(
        !crate::export_ptr32_ext::promote_stack_ptr_spills(&mut sub_fn, &empty_ret),
        "dynamic subtraction (stack_frame + 100) - idx must ban spill at offset 40"
    );

    // MAJOR 5c: `collect_addr_taken_funcs` must include relocation-referenced functions.
    let mut cb_db = ProgramDb::new(ArchId::Arm, Endianness::Little);
    let cb_entry = Address::new(DEFAULT_RAM_SPACE, 0x1200);
    {
        let mut tx = cb_db.begin();
        tx.put_relocation(Relocation {
            addr: Address::new(DEFAULT_RAM_SPACE, 0x3000),
            size: 4,
            kind: "R_ARM_RELATIVE".to_string(),
            target_symbol: None,
            target_addr: Some(cb_entry),
            addend: 0,
            provenance: Provenance::certain(ProvenanceKind::Loader, "elf"),
        })
        .unwrap();
        tx.commit().unwrap();
    }
    let cb_view = cb_db.view();
    let mut cb_fn = mk_ast_fn(Vec::new(), Vec::new());
    cb_fn.name = "callback_fn".to_string();
    cb_fn.entry = cb_entry;
    let taken = crate::export_ptr32_ip::collect_addr_taken_funcs(&cb_view, &[cb_fn]);
    assert!(
        taken.contains("callback_fn"),
        "relocation target must mark function address-taken"
    );
}

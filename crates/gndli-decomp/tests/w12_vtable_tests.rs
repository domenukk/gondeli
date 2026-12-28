// SPDX-License-Identifier: MIT OR Apache-2.0
//! Regression tests for `vtable_promote` dereference width, signedness, type kind, 32-bit pointer
//! size, write-LHS, and `AddrOf` constness checks.

#![forbid(unsafe_code)]

use gndli_core::{
    Address, ArchId, DEFAULT_RAM_SPACE, Endianness, FieldDef, ProgramDb, TypeDef, TypeId,
};
use gndli_decomp::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp, AstVar,
};
use gndli_decomp::print_c::{PrintCConfig, emit_c_func};
use gndli_decomp::print_rs::{PrintRsOptions, emit_rs_func_with_opts};
use gndli_decomp::vtable_promote::promote_vtable_calls;

struct OpsFixture {
    db: ProgramDb,
    ops_id: TypeId,
}

fn addr(off: u64) -> Address {
    Address::new(DEFAULT_RAM_SPACE, off)
}

fn fld(name: &str, offset: u64, ty: TypeId) -> FieldDef {
    FieldDef {
        name: name.to_string(),
        offset,
        ty,
    }
}

fn v(name: &str, ty: AstType) -> AstExpr {
    AstExpr::var(name.to_string(), ty, None)
}

fn g(name: &str, off: u64, ty: AstType) -> AstExpr {
    AstExpr::new(
        AstExprKind::Global {
            name: name.to_string(),
            addr: addr(off),
        },
        ty,
        None,
    )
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

fn addr_of(arg: AstExpr, ty: AstType) -> AstExpr {
    AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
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

fn vdecl(name: &str, ty: AstType, init: AstExpr) -> AstStmt {
    AstStmt::new(
        AstStmtKind::VarDecl {
            var: vd(name, ty),
            init: Some(init),
        },
        None,
    )
}

fn assign(lhs: AstExpr, rhs: AstExpr) -> AstStmt {
    AstStmt::new(AstStmtKind::Assign { lhs, rhs }, None)
}

fn ret(e: AstExpr) -> AstStmt {
    AstStmt::new(AstStmtKind::Return(Some(e)), None)
}

fn if_s(cond: AstExpr, then_body: Vec<AstStmt>) -> AstStmt {
    AstStmt::new(
        AstStmtKind::If {
            cond,
            then_body,
            else_body: None,
        },
        None,
    )
}

fn mk_fn(params: Vec<AstVar>, ret_ty: AstType, body: Vec<AstStmt>) -> AstFunc {
    AstFunc {
        name: "f".to_string(),
        original_name: "f".to_string(),
        entry: addr(0x1000),
        ret_ty,
        ret_type_id: None,
        params,
        variadic: false,
        locals: vec![],
        body,
        lifted_op_count: 10,
        calling_conv: None,
        arity_mismatch_count: 0,
    }
}

fn emit_c(f: &AstFunc) -> String {
    emit_c_func(f, &PrintCConfig::default()).0
}

fn emit_rs(f: &AstFunc, ptr_bits: u16) -> String {
    let opts = PrintRsOptions {
        wrap_unsafe: true,
        exact_wrapping: false,
        ptr_bits,
        ..PrintRsOptions::default()
    };
    emit_rs_func_with_opts(f, &opts).0
}

fn make_ops_64() -> OpsFixture {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut tx = db.begin();
    let u32_id = tx
        .intern_type(TypeDef::Int {
            bits: 32,
            signed: false,
        })
        .expect("u32");
    let i32_id = tx
        .intern_type(TypeDef::Int {
            bits: 32,
            signed: true,
        })
        .expect("i32");
    let u64_id = tx
        .intern_type(TypeDef::Int {
            bits: 64,
            signed: false,
        })
        .expect("u64");
    let f32_id = tx.intern_type(TypeDef::Float { bits: 32 }).expect("f32");
    let fn_id = tx
        .intern_type(TypeDef::FuncProto {
            ret: u32_id,
            params: vec![],
            variadic: false,
            calling_conv: None,
        })
        .expect("fn");
    let fnp_id = tx
        .intern_type(TypeDef::Pointer {
            pointee: fn_id,
            size: 8,
        })
        .expect("fn*");
    let ops_id = tx
        .intern_type(TypeDef::Struct {
            name: "Ops".to_string(),
            size: 32,
            align: 8,
            is_packed: false,
            fields: vec![
                fld("combine", 0, fnp_id),
                fld("flags", 8, u64_id),
                fld("seed", 16, u32_id),
                fld("scale", 20, f32_id),
                fld("bias", 24, i32_id),
            ],
        })
        .expect("Ops");
    tx.commit().expect("commit");
    OpsFixture { db, ops_id }
}

fn make_ops_32() -> OpsFixture {
    let mut db = ProgramDb::new(ArchId::Arm, Endianness::Little);
    let mut tx = db.begin();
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
    let u32p_id = tx
        .intern_type(TypeDef::Pointer {
            pointee: u32_id,
            size: 4,
        })
        .expect("u32*");
    let u32p64_id = tx
        .intern_type(TypeDef::Pointer {
            pointee: u32_id,
            size: 8,
        })
        .expect("u32*64");
    let fn_id = tx
        .intern_type(TypeDef::FuncProto {
            ret: u32_id,
            params: vec![],
            variadic: false,
            calling_conv: None,
        })
        .expect("fn");
    let fnp_id = tx
        .intern_type(TypeDef::Pointer {
            pointee: fn_id,
            size: 4,
        })
        .expect("fn*");
    let ops_id = tx
        .intern_type(TypeDef::Struct {
            name: "Ops32".to_string(),
            size: 24,
            align: 4,
            is_packed: false,
            fields: vec![
                fld("combine", 0, fnp_id),
                fld("data", 4, u32p_id),
                fld("wide", 8, u64_id),
                fld("wide_ptr", 16, u32p64_id),
            ],
        })
        .expect("Ops32");
    tx.commit().expect("commit");
    OpsFixture { db, ops_id }
}

fn ops_named(name: &str, tid: TypeId) -> AstType {
    AstType::Named {
        kind: "struct".to_string(),
        name: name.to_string(),
        type_id: Some(tid),
    }
}

fn deref_off(
    var_name: &str,
    var_ty: AstType,
    off: u128,
    elem_ty: AstType,
    ptr_bits: u16,
) -> AstExpr {
    let base_addr = if off == 0 {
        v(var_name, var_ty)
    } else {
        bin(
            AstBinaryOp::Add,
            cast(AstType::uint(ptr_bits), v(var_name, var_ty)),
            lit(off, ptr_bits, false),
            AstType::uint(ptr_bits),
        )
    };
    deref(cast(AstType::ptr(elem_ty.clone()), base_addr), elem_ty)
}

#[test]
fn rejects_narrow_resigned_and_float_mismatch_reads_and_retypes() {
    let fix = make_ops_64();
    let view = fix.db.view();
    let ops_ty = ops_named("Ops", fix.ops_id);
    let ops_arr = AstType::Array {
        elem: Box::new(ops_ty.clone()),
        len: 2,
    };
    let u64p = AstType::ptr(AstType::uint(64));

    // 1. Untyped cursor with narrow `*(uint8_t *)(vt + 8) == 0` on `uint64_t flags`:
    //    must neither rewrite to `vt->flags` nor retype `vt` to `const struct Ops *`.
    let mut f_narrow = mk_fn(
        vec![],
        AstType::uint(32),
        vec![
            vdecl(
                "vt",
                u64p.clone(),
                cast(u64p.clone(), g("table", 0x7000, ops_arr.clone())),
            ),
            if_s(
                bin(
                    AstBinaryOp::Eq,
                    deref_off("vt", u64p.clone(), 8, AstType::uint(8), 64),
                    lit(0, 8, false),
                    AstType::Bool,
                ),
                vec![ret(lit(1, 32, false))],
            ),
            ret(deref_off("vt", u64p.clone(), 16, AstType::uint(32), 64)),
        ],
    );
    let st = promote_vtable_calls(&mut f_narrow, &view);
    assert_eq!(st.fields_promoted, 0);
    let c = emit_c(&f_narrow);
    assert!(!c.contains("vt->flags"), "widened narrow read: {c}");
    assert!(
        !c.contains("const struct Ops *vt"),
        "retyped cursor with narrow read: {c}"
    );

    // 2. Signed-vs-unsigned reads, float-vs-int mismatches, and stale `addr_ty` pointee on an
    //    already-typed `const struct Ops *p`.
    let cptr = AstType::const_ptr(ops_ty);
    let stale_addr_deref = deref(
        cast(
            AstType::ptr(AstType::uint(8)),
            bin(
                AstBinaryOp::Add,
                cast(AstType::uint(64), v("p", cptr.clone())),
                lit(8, 64, false),
                AstType::uint(64),
            ),
        ),
        AstType::uint(64),
    );
    let mut f_sign = mk_fn(
        vec![vd("p", cptr.clone())],
        AstType::uint(32),
        vec![
            if_s(
                bin(
                    AstBinaryOp::Lt,
                    deref_off("p", cptr.clone(), 8, AstType::sint(32), 64),
                    lit(0, 32, true),
                    AstType::Bool,
                ),
                vec![ret(lit(1, 32, false))],
            ),
            if_s(
                bin(
                    AstBinaryOp::Lt,
                    deref_off("p", cptr.clone(), 16, AstType::sint(32), 64),
                    lit(0, 32, true),
                    AstType::Bool,
                ),
                vec![ret(lit(2, 32, false))],
            ),
            if_s(
                bin(
                    AstBinaryOp::Eq,
                    deref_off("p", cptr.clone(), 20, AstType::uint(32), 64),
                    lit(0, 32, false),
                    AstType::Bool,
                ),
                vec![ret(lit(3, 32, false))],
            ),
            if_s(
                bin(
                    AstBinaryOp::Eq,
                    deref_off("p", cptr.clone(), 16, AstType::Float { bits: 32 }, 64),
                    deref_off("p", cptr.clone(), 20, AstType::Float { bits: 32 }, 64),
                    AstType::Bool,
                ),
                vec![ret(lit(4, 32, false))],
            ),
            if_s(
                bin(
                    AstBinaryOp::Eq,
                    stale_addr_deref,
                    lit(0, 64, false),
                    AstType::Bool,
                ),
                vec![ret(lit(5, 32, false))],
            ),
            // `Unknown { bits: 32 }` must not match signed `int32_t bias`.
            if_s(
                bin(
                    AstBinaryOp::Eq,
                    deref_off("p", cptr.clone(), 24, AstType::Unknown { bits: 32 }, 64),
                    lit(0, 32, false),
                    AstType::Bool,
                ),
                vec![ret(lit(6, 32, false))],
            ),
            ret(lit(0, 32, false)),
        ],
    );
    let st_sign = promote_vtable_calls(&mut f_sign, &view);
    assert_eq!(
        st_sign.fields_promoted, 1,
        "only matching f32 scale should promote"
    );
    let cs = emit_c(&f_sign);
    assert!(!cs.contains("p->flags"), "re-signed/widened flags: {cs}");
    assert!(!cs.contains("p->seed"), "re-signed/float-punned seed: {cs}");
    assert!(!cs.contains("p->bias"), "unknown matched signed bias: {cs}");
    assert!(
        cs.contains("p->scale"),
        "matching float field skipped: {cs}"
    );

    // 3. Untyped cursor with signed-vs-unsigned `*(int32_t *)(vt + 16)` must not retype.
    let mut f_vt_sign = mk_fn(
        vec![],
        AstType::sint(32),
        vec![
            vdecl(
                "vt",
                u64p.clone(),
                cast(u64p.clone(), g("table", 0x7000, ops_arr)),
            ),
            ret(deref_off("vt", u64p, 16, AstType::sint(32), 64)),
        ],
    );
    let st_vs = promote_vtable_calls(&mut f_vt_sign, &view);
    assert_eq!(st_vs.fields_promoted, 0);
    assert!(!emit_c(&f_vt_sign).contains("const struct Ops *vt"));
}

#[test]
fn handles_lhs_stores_and_addr_of_constness_in_c_and_rust() {
    let fix = make_ops_64();
    let view = fix.db.view();
    let ops_ty = ops_named("Ops", fix.ops_id);
    let ops_arr = AstType::Array {
        elem: Box::new(ops_ty.clone()),
        len: 2,
    };
    let cptr = AstType::const_ptr(ops_ty.clone());
    let mptr = AstType::ptr(ops_ty);

    // 1. `const struct Ops *p`: neither narrow nor full-width LHS store may be rewritten.
    let mut f_const = mk_fn(
        vec![vd("p", cptr.clone())],
        AstType::Void,
        vec![
            assign(
                deref_off("p", cptr.clone(), 8, AstType::uint(8), 64),
                lit(1, 8, false),
            ),
            assign(
                deref_off("p", cptr.clone(), 8, AstType::uint(64), 64),
                lit(2, 64, false),
            ),
        ],
    );
    let st_c = promote_vtable_calls(&mut f_const, &view);
    assert_eq!(st_c.fields_promoted, 0);
    let cc = emit_c(&f_const);
    let rc = emit_rs(&f_const, 64);
    assert!(!cc.contains("p->flags"), "const LHS rewritten in C: {cc}");
    assert!(
        !rc.contains("(*p).flags"),
        "const LHS rewritten in Rust: {rc}"
    );

    // 2. Mutable `struct Ops *p`: narrow LHS store stays 1-byte; matching full-width store
    //    promotes with a non-const `struct Ops *` base in AST, C, and Rust.
    let mut f_mut = mk_fn(
        vec![vd("p", mptr.clone())],
        AstType::Void,
        vec![
            assign(
                deref_off("p", mptr.clone(), 8, AstType::uint(8), 64),
                lit(1, 8, false),
            ),
            assign(
                deref_off("p", mptr.clone(), 8, AstType::uint(64), 64),
                lit(2, 64, false),
            ),
        ],
    );
    let st_m = promote_vtable_calls(&mut f_mut, &view);
    assert_eq!(st_m.fields_promoted, 1);
    assert!(
        matches!(
            &f_mut.body[0].kind,
            AstStmtKind::Assign { lhs, .. }
                if matches!(lhs.kind, AstExprKind::Unary { .. }) && lhs.ty == AstType::uint(8)
        ),
        "narrow store was rewritten: {:?}",
        f_mut.body[0]
    );
    match &f_mut.body[1].kind {
        AstStmtKind::Assign { lhs, .. } => match &lhs.kind {
            AstExprKind::Member { base, field, .. } => {
                assert_eq!(field, "flags");
                assert!(
                    matches!(
                        base.ty,
                        AstType::Ptr {
                            is_const: false,
                            ..
                        }
                    ),
                    "mutable cursor base became const: {:?}",
                    base.ty
                );
            }
            other => panic!("expected promoted Member LHS, got {other:?}"),
        },
        other => panic!("expected Assign, got {other:?}"),
    }
    let cm = emit_c(&f_mut);
    let rm = emit_rs(&f_mut, 64);
    assert!(
        cm.contains("p->flags = 2"),
        "C missing full-width store: {cm}"
    );
    assert!(!cm.contains("p->flags = 1"), "C widened narrow store: {cm}");
    assert!(!cm.contains("const struct Ops"), "C added const: {cm}");
    assert!(rm.contains("(*p).flags = 2"), "Rust missing store: {rm}");
    assert!(!rm.contains("(*p).flags = 1"), "Rust widened store: {rm}");
    assert!(rm.contains("p: *mut Ops"), "Rust lost *mut Ops: {rm}");

    // 3. `AddrOf`: rejected on `const` cursor, `const`-typed `AddrOf`, narrow deref, and untyped
    //    cursor (which would be retyped `const`); allowed on mutable cursor with exact field type.
    let mut f_addr_const = mk_fn(
        vec![vd("p", cptr.clone())],
        AstType::ptr(AstType::uint(32)),
        vec![ret(addr_of(
            deref_off("p", cptr, 16, AstType::uint(32), 64),
            AstType::ptr(AstType::uint(32)),
        ))],
    );
    assert_eq!(
        promote_vtable_calls(&mut f_addr_const, &view).fields_promoted,
        0
    );
    assert!(!emit_rs(&f_addr_const, 64).contains("&raw mut (*p).seed"));

    let mut f_addr_const_ty = mk_fn(
        vec![vd("p", mptr.clone())],
        AstType::const_ptr(AstType::uint(32)),
        vec![ret(addr_of(
            deref_off("p", mptr.clone(), 16, AstType::uint(32), 64),
            AstType::const_ptr(AstType::uint(32)),
        ))],
    );
    assert_eq!(
        promote_vtable_calls(&mut f_addr_const_ty, &view).fields_promoted,
        0
    );

    let mut f_addr_mut = mk_fn(
        vec![vd("p", mptr.clone())],
        AstType::ptr(AstType::uint(32)),
        vec![ret(addr_of(
            deref_off("p", mptr.clone(), 16, AstType::uint(32), 64),
            AstType::ptr(AstType::uint(32)),
        ))],
    );
    assert_eq!(
        promote_vtable_calls(&mut f_addr_mut, &view).fields_promoted,
        1
    );
    assert!(emit_c(&f_addr_mut).contains("&p->seed"));
    assert!(emit_rs(&f_addr_mut, 64).contains("&raw mut (*p).seed"));

    let mut f_addr_narrow = mk_fn(
        vec![vd("p", mptr.clone())],
        AstType::ptr(AstType::uint(8)),
        vec![ret(addr_of(
            deref_off("p", mptr, 8, AstType::uint(8), 64),
            AstType::ptr(AstType::uint(8)),
        ))],
    );
    assert_eq!(
        promote_vtable_calls(&mut f_addr_narrow, &view).fields_promoted,
        0
    );

    let u64p = AstType::ptr(AstType::uint(64));
    let mut f_addr_untyped = mk_fn(
        vec![],
        AstType::ptr(AstType::uint(32)),
        vec![
            vdecl(
                "vt",
                u64p.clone(),
                cast(u64p.clone(), g("table", 0x7000, ops_arr)),
            ),
            vdecl(
                "s",
                AstType::uint(32),
                deref_off("vt", u64p.clone(), 16, AstType::uint(32), 64),
            ),
            ret(addr_of(
                deref_off("vt", u64p, 16, AstType::uint(32), 64),
                AstType::ptr(AstType::uint(32)),
            )),
        ],
    );
    assert_eq!(
        promote_vtable_calls(&mut f_addr_untyped, &view).fields_promoted,
        0
    );
    assert!(!emit_c(&f_addr_untyped).contains("const struct Ops *vt"));
}

#[test]
fn respects_32bit_ptr_bytes_and_keeps_valid_seed_and_combine() {
    // 32-bit target (`ptr_bytes == 4`).
    let fix32 = make_ops_32();
    let view32 = fix32.db.view();
    let cptr32 = AstType::const_ptr(ops_named("Ops32", fix32.ops_id));
    let u32p = AstType::ptr(AstType::uint(32));
    let call_ok = AstExpr::new(
        AstExprKind::Call {
            callee: Box::new(deref_off("p", cptr32.clone(), 0, AstType::uint(32), 32)),
            args: vec![],
            target_addr: None,
        },
        AstType::uint(32),
        None,
    );
    let call_wide = AstExpr::new(
        AstExprKind::Call {
            callee: Box::new(deref_off("p", cptr32.clone(), 0, AstType::uint(64), 32)),
            args: vec![],
            target_addr: None,
        },
        AstType::uint(32),
        None,
    );
    let mut f32 = mk_fn(
        vec![vd("p", cptr32.clone())],
        AstType::uint(32),
        vec![
            // Valid 4-byte `uint32_t *` field read at +4.
            vdecl(
                "d",
                u32p.clone(),
                deref_off("p", cptr32.clone(), 4, u32p.clone(), 32),
            ),
            // Narrow 2-byte read of 4-byte pointer field at +4 -> rejected.
            vdecl(
                "n",
                AstType::uint(16),
                deref_off("p", cptr32.clone(), 4, AstType::uint(16), 32),
            ),
            // 4-byte pointer read of 8-byte `uint64_t wide` at +8 -> rejected.
            vdecl(
                "w",
                u32p.clone(),
                deref_off("p", cptr32.clone(), 8, u32p.clone(), 32),
            ),
            // 4-byte pointer read of 8-byte `wide_ptr` at +16 -> rejected (not `bit_width()==64`).
            vdecl("wp", u32p.clone(), deref_off("p", cptr32, 16, u32p, 32)),
            vdecl("a", AstType::uint(32), call_ok),
            vdecl("b", AstType::uint(32), call_wide),
            ret(v("a", AstType::uint(32))),
        ],
    );
    let st32 = promote_vtable_calls(&mut f32, &view32);
    assert_eq!(st32.fields_promoted, 1);
    assert_eq!(st32.calls_promoted, 1);
    let c32 = emit_c(&f32);
    assert!(
        c32.contains("p->data"),
        "32-bit ptr field not promoted: {c32}"
    );
    assert!(
        !c32.contains("p->wide"),
        "32-bit ptr matched 8-byte field: {c32}"
    );
    assert!(
        c32.contains("p->combine()"),
        "32-bit fn ptr call not promoted: {c32}"
    );

    // 64-bit valid `vt->seed` (both `uint32_t` and `Unknown { bits: 32 }`) and `vt->combine(...)`
    // on an untyped cursor still promote.
    let fix64 = make_ops_64();
    let view64 = fix64.db.view();
    let ops_arr = AstType::Array {
        elem: Box::new(ops_named("Ops", fix64.ops_id)),
        len: 4,
    };
    let u64p = AstType::ptr(AstType::uint(64));
    let combine_call = AstExpr::new(
        AstExprKind::Call {
            callee: Box::new(deref_off("vt", u64p.clone(), 0, AstType::uint(64), 64)),
            args: vec![v("s", AstType::uint(32)), v("u", AstType::uint(32))],
            target_addr: None,
        },
        AstType::uint(32),
        None,
    );
    let mut f64 = mk_fn(
        vec![],
        AstType::uint(32),
        vec![
            vdecl(
                "vt",
                u64p.clone(),
                cast(u64p.clone(), g("table", 0x7000, ops_arr)),
            ),
            vdecl(
                "s",
                AstType::uint(32),
                deref_off("vt", u64p.clone(), 16, AstType::uint(32), 64),
            ),
            vdecl(
                "u",
                AstType::uint(32),
                deref_off("vt", u64p, 16, AstType::Unknown { bits: 32 }, 64),
            ),
            ret(combine_call),
        ],
    );
    let st64 = promote_vtable_calls(&mut f64, &view64);
    assert_eq!(st64.fields_promoted, 2);
    assert_eq!(st64.calls_promoted, 1);
    let c64 = emit_c(&f64);
    assert!(
        c64.contains("const struct Ops *vt"),
        "valid cursor not retyped: {c64}"
    );
    assert!(c64.contains("vt->seed"), "seed not promoted: {c64}");
    assert!(
        c64.contains("vt->combine(s, u)"),
        "combine not promoted: {c64}"
    );
}

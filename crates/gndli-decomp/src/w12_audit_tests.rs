// SPDX-License-Identifier: MIT OR Apache-2.0
//! Regression tests for Wave-12 adversarial audit findings (`#1357`, `#1358`, `#1359`:
//! `B1`–`B8`, `M1`–`M17`, and `m2`–`m4`).

use std::collections::BTreeMap;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, ArchId, Endianness, FieldDef, Perms, ProgramDb, Provenance,
    ProvenanceKind, Segment, SymbolKind, TypeDef,
};

use crate::ast::{
    AstBinaryOp as Op, AstExpr, AstExprKind as EK, AstStmtKind as SK, AstSwitchArm, AstType,
    AstUnaryOp as UOp,
};
use crate::print_rs::{PrintRsOptions, emit_rs_func_with_opts, rs_usize_ty};
use crate::rust_goto_lower::RsStmt;
use crate::w12_soundness_tests::{
    assign, av, bin, cast, decl, eopts, lit, mk_fn, ropts, s, st, u, un, v,
};

fn call(name: &str, args: Vec<AstExpr>, ret: AstType) -> AstExpr {
    AstExpr::new(
        EK::Call {
            callee: Box::new(AstExpr::new(
                EK::Global {
                    name: name.to_string(),
                    addr: Address::new(AddressSpaceId(0), 0x2000),
                },
                AstType::ptr(AstType::Void),
                None,
            )),
            args,
            target_addr: None,
        },
        ret,
        None,
    )
}

fn idx(base: AstExpr, index: AstExpr, ty: AstType) -> AstExpr {
    AstExpr::new(
        EK::Index {
            base: Box::new(base),
            index: Box::new(index),
        },
        ty,
        None,
    )
}

pub(crate) fn emit_c(f: &crate::ast::AstFunc) -> String {
    crate::print_c::emit_c_func(f, &crate::PrintCConfig::default()).0
}

#[test]
fn b1_m5_char_ptr_rhs_sext_and_cast_i8_store() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut tx = db.begin();
    let ch = tx
        .intern_type(TypeDef::Int {
            bits: 8,
            signed: true,
        })
        .expect("i8");
    let chp = tx
        .intern_type(TypeDef::Pointer {
            pointee: ch,
            size: 8,
        })
        .expect("char*");
    tx.commit().expect("commit");
    let view = db.view();
    let sigs = BTreeMap::new();
    let pi8 = AstType::ptr(s(8));
    let mut p = av("p", pi8.clone());
    p.type_id = Some(chp);

    // B1: `p = p + (int64_t)(*p); *p = 0;` must NOT promote `p` to `*mut u8`.
    let mut f_b1 = mk_fn(
        "b1",
        AstType::Void,
        vec![p.clone()],
        vec![],
        vec![
            assign(
                v("p", pi8.clone()),
                bin(
                    Op::Add,
                    v("p", pi8.clone()),
                    cast(s(64), un(UOp::Deref, v("p", pi8.clone()), s(8))),
                    pi8.clone(),
                ),
            ),
            assign(un(UOp::Deref, v("p", pi8.clone()), s(8)), lit(0, 8, true)),
        ],
    );
    crate::display_rs_types::apply_rs_only_display_types(&mut f_b1, &view, 64, &sigs);
    assert_eq!(f_b1.params[0].ty, pi8, "B1: promoted p despite *p in rhs");

    // M5: `*(int8_t *)(p + 1) = c_i8;` must coerce RHS to `u8`, not emit `*p.add(1) = c;`.
    let mut f_m5 = mk_fn(
        "m5",
        AstType::Void,
        vec![p, av("c", s(8))],
        vec![],
        vec![assign(
            un(
                UOp::Deref,
                cast(
                    pi8.clone(),
                    bin(Op::Add, v("p", pi8), lit(1, 64, false), u(64)),
                ),
                s(8),
            ),
            v("c", s(8)),
        )],
    );
    crate::display_rs_types::apply_rs_only_display_types(&mut f_m5, &view, 64, &sigs);
    let rs = emit_rs_func_with_opts(&f_m5, &ropts(64)).0;
    assert!(rs.contains("c as u8"), "M5: expected `c as u8`:\n{rs}");
    #[cfg(not(target_arch = "wasm32"))]
    crate::w12_soundness_tests::assert_rustc_2024_ok("m5", &rs);
}

#[test]
fn b2_b3_usize_width_and_32bit_semantics() {
    let uty = rs_usize_ty();
    // B2a: `ptr_bits=32`, `Binary(Add, i, 1u64, u64) > 0xffff_ffffu64` must stay 64-bit!
    let f_b2a = mk_fn(
        "b2a",
        AstType::Bool,
        vec![av("n", uty.clone())],
        vec![],
        vec![
            decl("i", u(32), v("n", uty.clone())),
            st(SK::Return(Some(bin(
                Op::Gt,
                bin(Op::Add, v("i", u(32)), lit(1, 64, false), u(64)),
                lit(0xffff_ffff, 64, false),
                AstType::Bool,
            )))),
        ],
    );
    let r_b2a = emit_rs_func_with_opts(&f_b2a, &ropts(32)).0;
    assert!(
        r_b2a.contains("as u64"),
        "B2a: narrowed u64 add to usize:\n{r_b2a}"
    );

    // B2b: `Ternary(c, -1i32, i, i32)` coerced to `i64` must NOT turn `-1i32` into `0xffffffffusize`.
    let f_b2b = mk_fn(
        "b2b",
        s(64),
        vec![av("c", AstType::Bool), av("n", uty.clone())],
        vec![],
        vec![
            decl("i", u(32), v("n", uty.clone())),
            st(SK::Return(Some(cast(
                s(64),
                AstExpr::new(
                    EK::Ternary {
                        cond: Box::new(v("c", AstType::Bool)),
                        then_expr: Box::new(lit(0xffff_ffff, 32, true)),
                        else_expr: Box::new(v("i", u(32))),
                    },
                    s(32),
                    None,
                ),
            )))),
        ],
    );
    let r_b2b = emit_rs_func_with_opts(&f_b2b, &ropts(32)).0;
    assert!(
        !r_b2b.contains("0xffffffffusize"),
        "B2b: corrupted i32 ternary arm:\n{r_b2b}"
    );
    assert!(r_b2b.contains("-1"), "B2b: lost -1:\n{r_b2b}");

    // B3a: `ptr_bits=32`, `(n << s) == 0` must NOT widen `n: usize` to `u64`.
    let f_b3a = mk_fn(
        "b3a",
        AstType::Bool,
        vec![av("n", uty.clone()), av("sh", u(32))],
        vec![],
        vec![st(SK::Return(Some(bin(
            Op::Eq,
            bin(Op::Shl, v("n", uty.clone()), v("sh", u(32)), uty.clone()),
            lit(0, 32, false),
            AstType::Bool,
        ))))],
    );
    let r_b3a = emit_rs_func_with_opts(&f_b3a, &ropts(32)).0;
    assert!(
        !r_b3a.contains("as u64"),
        "B3a: widened 32-bit usize shift to u64:\n{r_b3a}"
    );

    // B3b: `ptr_bits=32`, `Ternary(c, 0x1_0000_0001u64, 0u64)` -> `usize` truncates to `1`.
    let f_b3b = mk_fn(
        "b3b",
        uty.clone(),
        vec![av("c", AstType::Bool)],
        vec![],
        vec![st(SK::Return(Some(AstExpr::new(
            EK::Ternary {
                cond: Box::new(v("c", AstType::Bool)),
                then_expr: Box::new(lit(0x1_0000_0001, 64, false)),
                else_expr: Box::new(lit(0, 64, false)),
            },
            u(64),
            None,
        ))))],
    );
    let r_b3b = emit_rs_func_with_opts(&f_b3b, &ropts(32)).0;
    assert!(
        !r_b3b.contains("100000001"),
        "B3b: untruncated 64-bit lit in 32-bit usize:\n{r_b3b}"
    );

    // B3c: `ptr_bits=32`, `Neg(n: usize, ty: u64)` widens to `u64` before `wrapping_neg`.
    let f_b3c = mk_fn(
        "b3c",
        u(64),
        vec![av("n", uty.clone())],
        vec![],
        vec![st(SK::Return(Some(un(
            UOp::Neg,
            v("n", uty.clone()),
            u(64),
        ))))],
    );
    let r_b3c = emit_rs_func_with_opts(&f_b3c, &ropts(32)).0;
    assert!(r_b3c.contains("(n as u64).wrapping_neg()"), "B3c:\n{r_b3c}");

    // B3d: `ptr_bits=32`, `((x_u64 as usize) << 1) as i64` keeps 32-bit truncation;
    //      `ptr_bits=64`, `(a_u128 + b_u128) as usize` emits `as usize` (not bare `u64`).
    let f_b3d = mk_fn(
        "b3d",
        s(64),
        vec![av("x", u(64))],
        vec![],
        vec![st(SK::Return(Some(cast(
            s(64),
            bin(
                Op::Shl,
                cast(uty.clone(), v("x", u(64))),
                lit(1, 32, false),
                uty.clone(),
            ),
        ))))],
    );
    let r_b3d = emit_rs_func_with_opts(&f_b3d, &ropts(32)).0;
    assert!(
        r_b3d.contains("as usize"),
        "B3d: dropped 32-bit usize trunc:\n{r_b3d}"
    );

    let f_b3e = mk_fn(
        "b3e",
        uty.clone(),
        vec![av("a", u(64)), av("b", u(64))],
        vec![],
        vec![st(SK::Return(Some(bin(
            Op::Add,
            cast(u(128), v("a", u(64))),
            cast(u(128), v("b", u(64))),
            u(128),
        ))))],
    );
    let r_b3e = emit_rs_func_with_opts(&f_b3e, &ropts(64)).0;
    #[cfg(not(target_arch = "wasm32"))]
    crate::w12_soundness_tests::assert_rustc_2024_ok("b3e", &r_b3e);

    // B3b switch: `ptr_bits=32` `match n: usize` masks `0x1_0000_0005` to `5`.
    let f_sw = mk_fn(
        "b3sw",
        u(32),
        vec![av("n", uty.clone())],
        vec![],
        vec![st(SK::Switch {
            selector: v("n", uty),
            arms: vec![AstSwitchArm {
                values: vec![0x1_0000_0005],
                body: vec![st(SK::Return(Some(lit(1, 32, false))))],
                falls_through: false,
            }],
            default: Some(vec![st(SK::Return(Some(lit(0, 32, false))))]),
        })],
    );
    let r_sw = emit_rs_func_with_opts(&f_sw, &ropts(32)).0;
    assert!(
        !r_sw.contains("100000005"),
        "B3sw: unmasked 64-bit pat:\n{r_sw}"
    );
}

#[test]
fn b4_b5_b6_b7_b8_display_blockers() {
    let db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let view = db.view();

    // B4: `(p - 4) + idx` must NOT be reassociated to `p + (idx - 4)` without `idx >= 4` proof.
    let pu8 = AstType::ptr(u(8));
    let mut f_b4 = mk_fn(
        "b4",
        pu8.clone(),
        vec![av("p", pu8.clone()), av("idx", u(64))],
        vec![],
        vec![st(SK::Return(Some(bin(
            Op::Add,
            bin(Op::Sub, v("p", pu8.clone()), lit(4, 64, false), pu8.clone()),
            v("idx", u(64)),
            pu8.clone(),
        ))))],
    );
    crate::display_w12::run_display_w12_cleanups(&mut f_b4, &view);
    let c_b4 = emit_c(&f_b4);
    assert!(
        !c_b4.contains("idx - 4"),
        "B4: unsoundly reassociated:\n{c_b4}"
    );

    // B5: `mut -> const` struct-cursor step emits `.add(1).cast_const()`, NOT `.byte_add(1)`.
    let sty = AstType::Named {
        kind: "struct".to_string(),
        name: "Pair".to_string(),
        type_id: None,
    };
    let f_b5 = mk_fn(
        "b5",
        AstType::const_ptr(sty.clone()),
        vec![av("cur", AstType::ptr(sty.clone()))],
        vec![],
        vec![st(SK::Return(Some(bin(
            Op::Add,
            v("cur", u(64)),
            lit(1, 64, false),
            AstType::const_ptr(sty),
        ))))],
    );
    let r_b5 = emit_rs_func_with_opts(&f_b5, &ropts(64)).0;
    assert!(
        r_b5.contains("cur.add(1).cast_const()") && !r_b5.contains("byte_add"),
        "B5: wrong stride:\n{r_b5}"
    );

    // B6: `prune_orphaned_div_temps` keeps `VarDecl(m)` when impure `m = foo();` or `For.step` stays.
    let mut f_b6 = mk_fn(
        "b6",
        s(32),
        vec![av("x", s(32))],
        vec![],
        vec![
            decl(
                "q",
                s(32),
                bin(Op::Div, v("x", s(32)), lit(3, 32, true), s(32)),
            ),
            decl(
                "m",
                s(32),
                bin(Op::Mul, v("q", s(32)), lit(3, 32, true), s(32)),
            ),
            decl(
                "r",
                s(32),
                bin(Op::Sub, v("x", s(32)), v("m", s(32)), s(32)),
            ),
            assign(v("m", s(32)), call("side_fx", vec![], s(32))),
            st(SK::Return(Some(v("r", s(32))))),
        ],
    );
    crate::display_w12_div::run_display_div_and_lit_opts(&mut f_b6);
    let c_b6 = emit_c(&f_b6);
    assert!(
        c_b6.contains("int32_t m"),
        "B6: dropped VarDecl(m) with impure assign:\n{c_b6}"
    );

    // B7 + M16: DWARF global `const uint32_t tbl[4]` used as `*(tbl + 4)` (1-B read) or negative
    // `IntLit(0xf0, i8)` or writable `uint8_t *` alias MUST NOT be rewritten.
    let mut gdb = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let taddr = Address::new(AddressSpaceId(0), 0x4000);
    let mut tx = gdb.begin();
    let u32_id = tx
        .intern_type(TypeDef::Int {
            bits: 32,
            signed: false,
        })
        .expect("u32");
    let arr_id = tx
        .intern_type(TypeDef::Array {
            elem: u32_id,
            len: 4,
        })
        .expect("u32[4]");
    tx.add_segment(
        Segment::initialized(
            AddrRange::from_len(AddressSpaceId(0), 0x4000, 0x100).expect("range"),
            Perms::READ,
            ".rodata",
            None,
            vec![0u8; 0x100],
            Provenance::certain(ProvenanceKind::Loader, "test"),
        )
        .expect("seg"),
    )
    .expect("add_seg");
    tx.add_symbol(
        "tbl",
        taddr,
        16,
        SymbolKind::Data,
        Some(arr_id),
        Provenance::certain(ProvenanceKind::Loader, "test"),
    )
    .expect("add_sym");
    let waddr = Address::new(AddressSpaceId(0), 0x5000);
    let s16_id = tx
        .intern_type(TypeDef::Struct {
            name: "Rec".to_string(),
            size: 16,
            align: 4,
            is_packed: false,
            fields: vec![FieldDef {
                name: "a".to_string(),
                offset: 0,
                ty: u32_id,
            }],
        })
        .expect("Rec");
    tx.add_segment(
        Segment::initialized(
            AddrRange::from_len(AddressSpaceId(0), 0x5000, 0x100).expect("wrange"),
            Perms::READ | Perms::WRITE,
            ".data",
            None,
            vec![0u8; 0x100],
            Provenance::certain(ProvenanceKind::Loader, "test"),
        )
        .expect("wseg"),
    )
    .expect("add_wseg");
    tx.add_symbol(
        "wtbl",
        waddr,
        64,
        SymbolKind::Data,
        None,
        Provenance::certain(ProvenanceKind::Loader, "test"),
    )
    .expect("add_wsym");
    tx.commit().expect("commit");
    let gview = gdb.view();
    let g_u8 = AstExpr::new(
        EK::Global {
            name: "tbl".to_string(),
            addr: taddr,
        },
        AstType::const_ptr(u(8)),
        None,
    );
    let mut f_b7 = mk_fn(
        "b7",
        u(8),
        vec![],
        vec![],
        vec![st(SK::Return(Some(un(
            UOp::Deref,
            bin(
                Op::Add,
                g_u8.clone(),
                lit(4, 64, false),
                AstType::const_ptr(u(8)),
            ),
            u(8),
        ))))],
    );
    crate::display_w12_ptr::fold_typed_global_array_end_ptrs(&mut f_b7, &gview, 64);
    let c_b7 = emit_c(&f_b7);
    assert!(!c_b7.contains("&tbl[1]"), "B7: widened 1-B deref:\n{c_b7}");

    let mut f_b7n = mk_fn(
        "b7n",
        AstType::Bool,
        vec![av("p", AstType::const_ptr(u(32)))],
        vec![],
        vec![st(SK::If {
            cond: bin(
                Op::Eq,
                v("p", AstType::const_ptr(u(32))),
                bin(Op::Add, g_u8, lit(0xf0, 8, true), AstType::const_ptr(u(8))),
                AstType::Bool,
            ),
            then_body: vec![st(SK::Return(Some(AstExpr::bool_lit(true, None))))],
            else_body: Some(vec![st(SK::Return(Some(AstExpr::bool_lit(false, None))))]),
        })],
    );
    crate::display_w12_ptr::fold_typed_global_array_end_ptrs(&mut f_b7n, &gview, 64);
    let c_b7n = emit_c(&f_b7n);
    assert!(
        !c_b7n.contains("&tbl["),
        "B7: folded negative i8 offset:\n{c_b7n}"
    );

    // M16: writable untyped global with `uint8_t *` alias must NOT fold; clean `const Rec *`
    // cursor folds to `&wtbl[4]` while keeping `wtbl` non-const (`seg_const == false`).
    let rec_ty = AstType::Named {
        kind: "struct".to_string(),
        name: "Rec".to_string(),
        type_id: Some(s16_id),
    };
    let wg = AstExpr::new(
        EK::Global {
            name: "wtbl".to_string(),
            addr: waddr,
        },
        pu8.clone(),
        None,
    );
    let mut f_m16_bad = mk_fn(
        "m16b",
        AstType::Void,
        vec![],
        vec![],
        vec![
            decl("c", AstType::const_ptr(rec_ty.clone()), wg.clone()),
            decl(
                "p",
                pu8.clone(),
                bin(Op::Add, wg.clone(), lit(16, 64, false), pu8.clone()),
            ),
            assign(
                un(UOp::Deref, v("p", pu8.clone()), u(8)),
                lit(0xff, 8, false),
            ),
        ],
    );
    crate::display_w12_ptr::fold_typed_global_array_end_ptrs(&mut f_m16_bad, &gview, 64);
    assert!(
        !emit_c(&f_m16_bad).contains("&wtbl["),
        "M16: folded with u8* alias"
    );

    let mut f_m16_ok = mk_fn(
        "m16o",
        AstType::Bool,
        vec![],
        vec![],
        vec![
            decl("c", AstType::const_ptr(rec_ty.clone()), wg.clone()),
            st(SK::If {
                cond: bin(
                    Op::Eq,
                    v("c", AstType::const_ptr(rec_ty)),
                    bin(Op::Add, wg, lit(64, 64, false), pu8),
                    AstType::Bool,
                ),
                then_body: vec![st(SK::Return(Some(AstExpr::bool_lit(true, None))))],
                else_body: Some(vec![st(SK::Return(Some(AstExpr::bool_lit(false, None))))]),
            }),
        ],
    );
    crate::display_w12_ptr::fold_typed_global_array_end_ptrs(&mut f_m16_ok, &gview, 64);
    assert!(
        emit_c(&f_m16_ok).contains("&wtbl[4]"),
        "M16: clean end ptr didn't fold"
    );
    let r_m16_ok = emit_rs_func_with_opts(&f_m16_ok, &ropts(64)).0;
    assert!(
        r_m16_ok.contains("cast_const"),
        "M16: falsely marked writable wtbl const:\n{r_m16_ok}"
    );

    // B8: `then_body[..lbl_idx]` shadowing `x` (or `addr_taken` local) blocks label redirection.
    let mut f_b8 = mk_fn(
        "b8",
        s(32),
        vec![av("g", s(32)), av("x", s(32))],
        vec![],
        vec![st(SK::While {
            cond: AstExpr::bool_lit(true, None),
            body: vec![st(SK::If {
                cond: bin(Op::Lt, v("g", s(32)), lit(0, 32, true), AstType::Bool),
                then_body: vec![
                    decl("x", s(32), lit(42, 32, true)),
                    assign(v("g", s(32)), lit(0, 32, true)),
                    st(SK::Goto("L".to_string())),
                    st(SK::Label("L".to_string())),
                    st(SK::Return(Some(v("x", s(32))))),
                ],
                else_body: Some(vec![st(SK::Return(Some(v("x", s(32)))))]),
            })],
        })],
    );
    crate::display_w12::run_display_w12_cleanups(&mut f_b8, &view);
    assert!(
        emit_c(&f_b8).contains("goto L;"),
        "B8: redirected past shadowed x"
    );
}

#[test]
fn m1_m2_m3_m4_cf_and_printer_majors() {
    // M1: `let x: i32 = IntLit(0xff, i8)` emits `255` (NOT `-1`); `Shr(0x8000_0000u32, 1, i32)` is
    // logical `0x4000_0000`; `Shl(1u8, 256u32, u8)` must NOT fold to `1`.
    let f_m1 = mk_fn(
        "m1",
        s(32),
        vec![],
        vec![],
        vec![
            decl("x", s(32), lit(0xff, 8, true)),
            st(SK::If {
                cond: bin(Op::Eq, v("x", s(32)), lit(255, 32, true), AstType::Bool),
                then_body: vec![st(SK::Return(Some(lit(11, 32, true))))],
                else_body: None,
            }),
            st(SK::Return(Some(lit(22, 32, true)))),
        ],
    );
    let r_m1 = emit_rs_func_with_opts(&f_m1, &ropts(64)).0;
    assert!(
        r_m1.contains("return 11"),
        "M1a: pruned live 255 branch:\n{r_m1}"
    );

    let f_m1b = mk_fn(
        "m1b",
        s(32),
        vec![],
        vec![],
        vec![
            st(SK::If {
                cond: bin(
                    Op::Eq,
                    bin(Op::Shl, lit(1, 8, false), lit(256, 32, false), u(8)),
                    lit(0, 64, false),
                    AstType::Bool,
                ),
                then_body: vec![st(SK::Return(Some(lit(33, 32, true))))],
                else_body: None,
            }),
            st(SK::Return(Some(lit(44, 32, true)))),
        ],
    );
    let r_m1b = emit_rs_func_with_opts(&f_m1b, &ropts(64)).0;
    assert!(
        r_m1b.contains("return 33"),
        "M1b: pruned live shl>=128 branch:\n{r_m1b}"
    );

    // M3 + m3 + m4: `Cast(i32, Cast(u32, x / 10))` as `i64` must parenthesize;
    // safe shift of negative `IntLit` must be suffixed; pointer `Index` in `.wrapping_add`
    // must parenthesize `(*k.add(1)).wrapping_add(y)`.
    let f_m3 = mk_fn(
        "m3",
        s(64),
        vec![
            av("x", s(32)),
            av("k", AstType::const_ptr(u(32))),
            av("y", u(32)),
            av("sh", u(32)),
        ],
        vec![],
        vec![
            decl(
                "d",
                s(64),
                cast(
                    s(32),
                    cast(u(32), bin(Op::Div, v("x", s(32)), lit(10, 32, true), s(32))),
                ),
            ),
            decl(
                "w",
                u(32),
                bin(
                    Op::Add,
                    idx(v("k", AstType::const_ptr(u(32))), lit(1, 64, false), u(32)),
                    v("y", u(32)),
                    u(32),
                ),
            ),
            decl(
                "sv",
                u(32),
                cast(
                    u(32),
                    bin(
                        Op::Shr,
                        lit((-288_230_376_151_719_938i64) as u64 as u128, 64, true),
                        bin(Op::BitAnd, v("sh", u(32)), lit(0x3f, 32, false), u(32)),
                        s(64),
                    ),
                ),
            ),
            st(SK::Return(Some(bin(
                Op::BitXor,
                v("d", s(64)),
                cast(s(64), bin(Op::BitXor, v("w", u(32)), v("sv", u(32)), u(32))),
                s(64),
            )))),
        ],
    );
    let r_m3 = emit_rs_func_with_opts(&f_m3, &ropts(64)).0;
    assert!(r_m3.contains("(x / 10) as i64"), "M3:\n{r_m3}");
    assert!(r_m3.contains("(*k.add(1)).wrapping_add(y)"), "m4:\n{r_m3}");
    #[cfg(not(target_arch = "wasm32"))]
    crate::w12_soundness_tests::assert_rustc_2024_ok("m3", &r_m3);

    // M2: `let y = W(if x.0 == 0 { 1 } else { 2 });` gets explicit `: W<u32>` annotation.
    let f_m2 = mk_fn(
        "m2",
        u(32),
        vec![],
        vec![],
        vec![
            decl("x", u(32), lit(1, 32, false)),
            assign(
                v("x", u(32)),
                bin(Op::Add, v("x", u(32)), lit(3, 32, false), u(32)),
            ),
            assign(
                v("x", u(32)),
                bin(Op::Mul, v("x", u(32)), lit(5, 32, false), u(32)),
            ),
            assign(
                v("x", u(32)),
                bin(Op::Add, v("x", u(32)), lit(7, 32, false), u(32)),
            ),
            assign(
                v("x", u(32)),
                bin(Op::Mul, v("x", u(32)), lit(9, 32, false), u(32)),
            ),
            decl(
                "y",
                u(32),
                AstExpr::new(
                    EK::Ternary {
                        cond: Box::new(bin(
                            Op::Eq,
                            v("x", u(32)),
                            lit(0, 32, false),
                            AstType::Bool,
                        )),
                        then_expr: Box::new(lit(1, 32, false)),
                        else_expr: Box::new(lit(2, 32, false)),
                    },
                    u(32),
                    None,
                ),
            ),
            assign(
                v("y", u(32)),
                bin(Op::Add, v("y", u(32)), v("x", u(32)), u(32)),
            ),
            assign(
                v("y", u(32)),
                bin(Op::Mul, v("y", u(32)), lit(11, 32, false), u(32)),
            ),
            st(SK::Return(Some(v("y", u(32))))),
        ],
    );
    let r_m2 = emit_rs_func_with_opts(&f_m2, &ropts(64)).0;
    assert!(
        r_m2.contains("let mut y: W<u32> ="),
        "M2: missing `: W<u32>`:\n{r_m2}"
    );
    #[cfg(not(target_arch = "wasm32"))]
    crate::w12_soundness_tests::assert_rustc_2024_ok("m2", &r_m2);

    // m2: mixed `StrLit` and non-`StrLit` `*const u8` ternary compiles without `E0308`.
    let f_min2 = mk_fn(
        "min2",
        AstType::const_ptr(u(8)),
        vec![av("c", AstType::Bool)],
        vec![],
        vec![st(SK::Return(Some(AstExpr::new(
            EK::Ternary {
                cond: Box::new(v("c", AstType::Bool)),
                then_expr: Box::new(AstExpr::new(
                    EK::StrLit("->".to_string()),
                    AstType::c_str(),
                    None,
                )),
                else_expr: Box::new(AstExpr::new(
                    EK::IntLit(0x2035),
                    AstType::const_ptr(u(8)),
                    None,
                )),
            },
            AstType::c_str(),
            None,
        ))))],
    );
    let r_min2 = emit_rs_func_with_opts(&f_min2, &ropts(64)).0;
    #[cfg(not(target_arch = "wasm32"))]
    crate::w12_soundness_tests::assert_rustc_2024_ok("min2", &r_min2);

    // M4: `rs_slices_eq_mapped` rejects `Break(from_break)` matching `Break(from_break)` and
    // `Continue(loop_a)` matching `Continue(loop_a)` when `loop_a != loop_b`.
    let em = crate::rust_cf_rotate::ExitMap {
        from_break: "b1",
        to_cont: "outer",
        loop_a: Some("la"),
        loop_b: Some("lb"),
    };
    let ba = [RsStmt::Break(Some("b1".to_string()))];
    let bb = [RsStmt::Break(Some("b1".to_string()))];
    let co = [RsStmt::Continue(Some("outer".to_string()))];
    let ca = [RsStmt::Continue(Some("la".to_string()))];
    let cb = [RsStmt::Continue(Some("lb".to_string()))];
    assert!(!crate::rust_cf_rotate::rs_slices_eq_mapped(
        &ba,
        &bb,
        Some(&em),
        0
    ));
    assert!(crate::rust_cf_rotate::rs_slices_eq_mapped(
        &ba,
        &co,
        Some(&em),
        0
    ));
    assert!(!crate::rust_cf_rotate::rs_slices_eq_mapped(
        &ca,
        &ca,
        Some(&em),
        0
    ));
    assert!(crate::rust_cf_rotate::rs_slices_eq_mapped(
        &ca,
        &cb,
        Some(&em),
        0
    ));
}

#[test]
fn m6_m7_m8_m9_m10_m11_retype_and_bounds_majors() {
    let cp = AstType::const_ptr(u(8));
    let mp = AstType::ptr(u(8));

    // M6: `ConstSeed` calling `unk(q)` must NOT promote `q` to `*const u8`.
    let f_m6 = mk_fn(
        "m6",
        u(8),
        vec![av("ro", cp.clone())],
        vec![],
        vec![
            decl("q", mp.clone(), cast(mp.clone(), v("ro", cp.clone()))),
            decl(
                "p",
                mp.clone(),
                cast(
                    mp.clone(),
                    call("unk_mut", vec![v("q", mp.clone())], cp.clone()),
                ),
            ),
            st(SK::Return(Some(un(UOp::Deref, v("p", mp.clone()), u(8))))),
        ],
    );
    let r_m6 = emit_rs_func_with_opts(&f_m6, &ropts(64)).0;
    assert!(
        r_m6.contains("ro.cast_mut()"),
        "M6: promoted q escaping via ConstSeed:\n{r_m6}"
    );

    // M7: `Array`-typed `p->buf` must NOT promote `p` to `*const S`.
    let sty = AstType::Named {
        kind: "struct".to_string(),
        name: "Buf".to_string(),
        type_id: None,
    };
    let arr16 = AstType::Array {
        elem: Box::new(u(8)),
        len: 16,
    };
    let f_m7 = mk_fn(
        "m7",
        AstType::Void,
        vec![av("ro", AstType::const_ptr(sty.clone()))],
        vec![],
        vec![
            decl(
                "p",
                AstType::ptr(sty.clone()),
                cast(
                    AstType::ptr(sty.clone()),
                    v("ro", AstType::const_ptr(sty.clone())),
                ),
            ),
            st(SK::Expr(call(
                "use_buf",
                vec![AstExpr::new(
                    EK::Member {
                        base: Box::new(v("p", AstType::ptr(sty))),
                        field: "buf".to_string(),
                        is_arrow: true,
                    },
                    arr16,
                    None,
                )],
                AstType::Void,
            ))),
        ],
    );
    let r_m7 = emit_rs_func_with_opts(&f_m7, &ropts(64)).0;
    assert!(
        r_m7.contains("ro.cast_mut()"),
        "M7: promoted p with array-field escape:\n{r_m7}"
    );

    // M8: `(u8 *)(const u8 *)p` escape must NOT promote `p`.
    let f_m8 = mk_fn(
        "m8",
        mp.clone(),
        vec![av("ro", cp.clone())],
        vec![],
        vec![
            decl("p", mp.clone(), cast(mp.clone(), v("ro", cp.clone()))),
            st(SK::Return(Some(cast(
                mp.clone(),
                cast(cp.clone(), v("p", mp)),
            )))),
        ],
    );
    let r_m8 = emit_rs_func_with_opts(&f_m8, &ropts(64)).0;
    assert!(
        r_m8.contains("ro.cast_mut()"),
        "M8: promoted p escaping via *const cast:\n{r_m8}"
    );

    // M9: `x = (unk(y) != 0) ? 1 : 2` must NOT promote `y` to `usize`.
    let uty = rs_usize_ty();
    let f_m9 = mk_fn(
        "m9",
        uty.clone(),
        vec![av("n", uty)],
        vec![],
        vec![
            decl("y", u(64), lit(7, 64, false)),
            decl(
                "x",
                u(64),
                AstExpr::new(
                    EK::Ternary {
                        cond: Box::new(bin(
                            Op::Ne,
                            call("unk", vec![v("y", u(64))], u(32)),
                            lit(0, 32, false),
                            AstType::Bool,
                        )),
                        then_expr: Box::new(lit(1, 64, false)),
                        else_expr: Box::new(lit(2, 64, false)),
                    },
                    u(64),
                    None,
                ),
            ),
            st(SK::Return(Some(v("x", u(64))))),
        ],
    );
    let r_m9 = emit_rs_func_with_opts(&f_m9, &ropts(64)).0;
    assert!(
        r_m9.contains("let y: u64 = 7;"),
        "M9: promoted y inside Ternary.cond unk:\n{r_m9}"
    );

    // M10: `exact_wrapping: true, extern_c: true` preserves `i8` on `Deref(c_mut_str())`.
    let f_m10 = mk_fn(
        "m10",
        s(32),
        vec![av("p", AstType::c_mut_str())],
        vec![],
        vec![st(SK::Return(Some(cast(
            s(32),
            un(UOp::Deref, v("p", AstType::c_mut_str()), s(8)),
        ))))],
    );
    let mut eo = eopts(64);
    eo.extern_c = true;
    let r_m10 = emit_rs_func_with_opts(&f_m10, &eo).0;
    assert!(
        r_m10.contains("*const i8"),
        "M10: flipped i8->u8 in exact_wrapping:\n{r_m10}"
    );

    // M10b: `foo("hi")` where `foo` takes explicit `Ptr(u8, const)` emits `b"hi\0".as_ptr()`.
    let mut ro = PrintRsOptions {
        wrap_unsafe: true,
        ptr_bits: 64,
        ..PrintRsOptions::default()
    };
    ro.fn_sigs
        .insert("foo".to_string(), (AstType::Void, vec![cp], false));
    let f_m10b = mk_fn(
        "m10b",
        AstType::Void,
        vec![],
        vec![],
        vec![st(SK::Expr(call(
            "foo",
            vec![AstExpr::new(
                EK::StrLit("hi".to_string()),
                AstType::c_str(),
                None,
            )],
            AstType::Void,
        )))],
    );
    let r_m10b = emit_rs_func_with_opts(&f_m10b, &ro).0;
    assert!(r_m10b.contains(r#"b"hi\0".as_ptr()"#), "M10b:\n{r_m10b}");

    // M11: unmasked `IntLit(260, u8)` on `arr: [u32; 4]` must NOT bound `acc` to 4 trips.
    let arr4 = AstType::Array {
        elem: Box::new(u(32)),
        len: 4,
    };
    let pu32 = AstType::ptr(u(32));
    let f_m11 = mk_fn(
        "m11",
        u(8),
        vec![],
        vec![av("arr", arr4.clone())],
        vec![
            decl("acc", u(8), lit(0, 8, false)),
            decl("p", pu32.clone(), v("arr", arr4.clone())),
            st(SK::While {
                cond: AstExpr::bool_lit(true, None),
                body: vec![
                    assign(
                        v("p", pu32.clone()),
                        bin(
                            Op::Add,
                            v("p", pu32.clone()),
                            lit(4, 64, false),
                            pu32.clone(),
                        ),
                    ),
                    st(SK::If {
                        cond: bin(
                            Op::Eq,
                            v("p", pu32.clone()),
                            un(
                                UOp::AddrOf,
                                idx(
                                    v("arr", arr4),
                                    AstExpr::new(EK::IntLit(260), u(8), None),
                                    u(32),
                                ),
                                pu32,
                            ),
                            AstType::Bool,
                        ),
                        then_body: vec![st(SK::Break)],
                        else_body: None,
                    }),
                    assign(
                        v("acc", u(8)),
                        bin(Op::Add, v("acc", u(8)), lit(1, 8, false), u(8)),
                    ),
                ],
            }),
            st(SK::Return(Some(v("acc", u(8))))),
        ],
    );
    let r_m11 = emit_rs_func_with_opts(&f_m11, &ropts(64)).0;
    assert!(
        r_m11.contains("acc.wrapping_add(1)"),
        "M11: trusted unmasked 260u8:\n{r_m11}"
    );
}

#[test]
fn reaudit_m1_cast_wrapped_end_ptr_and_m1_cstr_ternary() {
    let arr300 = AstType::Array {
        elem: Box::new(u(32)),
        len: 300,
    };
    let pu32 = AstType::ptr(u(32));
    let addr_at = |k: u128| {
        un(
            UOp::AddrOf,
            idx(v("arr", arr300.clone()), lit(k, 64, false), u(32)),
            pu32.clone(),
        )
    };
    for shadow in [false, true] {
        let mut lbody = vec![if shadow {
            decl("end", pu32.clone(), addr_at(280))
        } else {
            assign(v("end", pu32.clone()), addr_at(280))
        }];
        lbody.push(assign(
            v("p", pu32.clone()),
            bin(
                Op::Add,
                v("p", pu32.clone()),
                lit(4, 64, false),
                pu32.clone(),
            ),
        ));
        lbody.push(st(SK::If {
            cond: bin(
                Op::Eq,
                v("p", pu32.clone()),
                cast(pu32.clone(), v("end", pu32.clone())),
                AstType::Bool,
            ),
            then_body: vec![st(SK::Break)],
            else_body: None,
        }));
        lbody.push(assign(
            v("acc", u(8)),
            bin(Op::Add, v("acc", u(8)), lit(1, 8, false), u(8)),
        ));
        let f = mk_fn(
            "m1_end",
            u(8),
            vec![],
            vec![av("arr", arr300.clone())],
            vec![
                decl("acc", u(8), lit(0, 8, false)),
                decl("p", pu32.clone(), v("arr", arr300.clone())),
                decl("end", pu32.clone(), addr_at(2)),
                st(SK::While {
                    cond: AstExpr::bool_lit(true, None),
                    body: lbody,
                }),
                st(SK::Return(Some(v("acc", u(8))))),
            ],
        );
        let rs = emit_rs_func_with_opts(&f, &ropts(64)).0;
        assert!(
            rs.contains("acc.wrapping_add(1)"),
            "M1 (shadow={shadow}): bypassed mods/decls via Cast(end):\n{rs}"
        );
    }

    // m1: `Ternary(c, p_mut_u8, StrLit("hi"))` coerced to `*mut i32` and `StrLit` -> `*mut u8`.
    let f_t = mk_fn(
        "m1_cstr",
        AstType::ptr(s(32)),
        vec![av("c", AstType::Bool), av("p", AstType::ptr(u(8)))],
        vec![],
        vec![st(SK::Return(Some(AstExpr::new(
            EK::Ternary {
                cond: Box::new(v("c", AstType::Bool)),
                then_expr: Box::new(v("p", AstType::ptr(u(8)))),
                else_expr: Box::new(AstExpr::new(
                    EK::StrLit("hi".to_string()),
                    AstType::c_str(),
                    None,
                )),
            },
            AstType::ptr(u(8)),
            None,
        ))))],
    );
    let rt = emit_rs_func_with_opts(&f_t, &ropts(64)).0;
    #[cfg(not(target_arch = "wasm32"))]
    crate::w12_soundness_tests::assert_rustc_2024_ok("m1_cstr", &rt);
}

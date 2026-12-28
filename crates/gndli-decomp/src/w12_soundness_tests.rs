// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-12 soundness, edge-case, and `rustc --edition 2024` compilation regression tests.

use gndli_core::{Address, AddressSpaceId, ArchId, Endianness, ProgramDb, TypeDef};

use crate::ast::{
    AstBinaryOp as Op, AstExpr, AstExprKind as EK, AstFunc, AstStmt, AstStmtKind as SK, AstType,
    AstUnaryOp as UOp, AstVar,
};
use crate::print_rs::{PrintRsOptions, emit_rs_func_with_opts};

pub(crate) fn u(bits: u16) -> AstType {
    AstType::uint(bits)
}
pub(crate) fn s(bits: u16) -> AstType {
    AstType::sint(bits)
}
pub(crate) fn av(name: &str, ty: AstType) -> AstVar {
    AstVar {
        name: name.to_string(),
        ty,
        type_id: None,
        stack_offset: None,
    }
}
pub(crate) fn v(name: &str, ty: AstType) -> AstExpr {
    AstExpr::var(name.to_string(), ty, None)
}
pub(crate) fn lit(val: u128, bits: u16, signed: bool) -> AstExpr {
    AstExpr::int_lit(val, bits, signed, None)
}
pub(crate) fn cast(target: AstType, expr: AstExpr) -> AstExpr {
    AstExpr::new(
        EK::Cast {
            target: target.clone(),
            expr: Box::new(expr),
        },
        target,
        None,
    )
}
pub(crate) fn bin(op: Op, lhs: AstExpr, rhs: AstExpr, ty: AstType) -> AstExpr {
    AstExpr::new(
        EK::Binary {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        },
        ty,
        None,
    )
}
pub(crate) fn un(op: UOp, arg: AstExpr, ty: AstType) -> AstExpr {
    AstExpr::new(
        EK::Unary {
            op,
            arg: Box::new(arg),
        },
        ty,
        None,
    )
}
pub(crate) fn st(kind: SK) -> AstStmt {
    AstStmt::new(kind, None)
}
pub(crate) fn decl(name: &str, ty: AstType, init: AstExpr) -> AstStmt {
    st(SK::VarDecl {
        var: av(name, ty),
        init: Some(init),
    })
}
pub(crate) fn assign(lhs: AstExpr, rhs: AstExpr) -> AstStmt {
    st(SK::Assign { lhs, rhs })
}
fn call0(name: &str, args: Vec<AstExpr>, ret: AstType) -> AstExpr {
    AstExpr::new(
        EK::Call {
            callee: Box::new(AstExpr::new(
                EK::Global {
                    name: name.to_string(),
                    addr: Address::new(AddressSpaceId(0), 0x1000),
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
pub(crate) fn mk_fn(
    name: &str,
    ret_ty: AstType,
    params: Vec<AstVar>,
    locals: Vec<AstVar>,
    body: Vec<AstStmt>,
) -> AstFunc {
    AstFunc {
        name: name.to_string(),
        original_name: name.to_string(),
        entry: Address::new(AddressSpaceId(0), 0x400),
        ret_ty,
        ret_type_id: None,
        params,
        variadic: false,
        locals,
        body,
        lifted_op_count: 10,
        calling_conv: None,
        arity_mismatch_count: 0,
    }
}
pub(crate) fn ropts(ptr_bits: u16) -> PrintRsOptions {
    PrintRsOptions {
        wrap_unsafe: true,
        exact_wrapping: false,
        ptr_bits,
        ..PrintRsOptions::default()
    }
}
pub(crate) fn eopts(ptr_bits: u16) -> PrintRsOptions {
    PrintRsOptions {
        wrap_unsafe: true,
        exact_wrapping: true,
        ptr_bits,
        ..PrintRsOptions::default()
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn assert_rustc_2024_ok(tag: &str, code: &str) {
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    let src = dir.join(format!("gndli_w12_test_{tag}_{pid}.rs"));
    let out = dir.join(format!("gndli_w12_test_{tag}_{pid}.rmeta"));
    if let Err(e) = std::fs::write(&src, code) {
        panic!("failed to write temp rs file: {e}");
    }
    let res = std::process::Command::new("rustc")
        .args([
            "--edition",
            "2024",
            "--crate-type",
            "lib",
            "--emit=metadata",
            "-o",
        ])
        .arg(&out)
        .arg(&src)
        .output();
    let _r1 = std::fs::remove_file(&src);
    let _r2 = std::fs::remove_file(&out);
    match res {
        Ok(o) => assert!(
            o.status.success(),
            "rustc --edition 2024 rejected `{tag}`:\n--- code ---\n{code}\n--- stderr ---\n{}",
            String::from_utf8_lossy(&o.stderr)
        ),
        Err(e) => panic!("failed to invoke rustc: {e}"),
    }
}

#[test]
fn w12_aligned_stack_frame_and_rustc_compile() {
    let sf_ty = AstType::Array {
        elem: Box::new(u(8)),
        len: 64,
    };
    let sf_store = assign(
        un(
            UOp::Deref,
            cast(
                AstType::ptr(u(64)),
                bin(
                    Op::Add,
                    v("stack_frame", sf_ty.clone()),
                    lit(16, 64, false),
                    u(64),
                ),
            ),
            u(64),
        ),
        cast(
            u(64),
            bin(
                Op::Add,
                v("stack_frame", sf_ty.clone()),
                lit(32, 64, false),
                u(64),
            ),
        ),
    );
    let f = mk_fn(
        "sf_ok",
        u(64),
        vec![],
        vec![av("stack_frame", sf_ty.clone())],
        vec![
            sf_store,
            st(SK::Return(Some(cast(
                u(64),
                un(
                    UOp::AddrOf,
                    v("stack_frame", sf_ty.clone()),
                    AstType::ptr(sf_ty.clone()),
                ),
            )))),
        ],
    );
    let rs = emit_rs_func_with_opts(&f, &ropts(64)).0;
    assert!(
        rs.contains("#[repr(align(16))]"),
        "missing align(16):\n{rs}"
    );
    assert!(
        rs.contains("struct StackFrame([u8; 64]);"),
        "missing struct:\n{rs}"
    );
    assert!(
        rs.contains("&raw mut *stack_frame"),
        "missing deref addrof:\n{rs}"
    );
    #[cfg(not(target_arch = "wasm32"))]
    assert_rustc_2024_ok("stack_frame", &rs);

    // Collision avoidance when `StackFrame` and `stack_frame_buf` are already in scope.
    let mut f_col = f.clone();
    f_col.params.push(av("stack_frame_buf", u(32)));
    f_col.params.push(av(
        "other",
        AstType::ptr(AstType::Named {
            kind: "struct".to_string(),
            name: "StackFrame".to_string(),
            type_id: None,
        }),
    ));
    let rs_col = emit_rs_func_with_opts(&f_col, &ropts(64)).0;
    assert!(
        rs_col.contains("struct AlignedStackFrame([u8; 64]);"),
        "{rs_col}"
    );
    assert!(rs_col.contains("let mut stack_frame_buf_1 ="), "{rs_col}");

    // `exact_wrapping: true` stays untouched.
    let rs_ex = emit_rs_func_with_opts(&f, &eopts(64)).0;
    assert!(!rs_ex.contains("repr(align(16))"), "{rs_ex}");
}

#[test]
fn w12_div_magic_and_div2_exhaustive_and_ast_guards() {
    // Exhaustive 8-bit check for signed `/ 2` and signed `/ 3` (magic 0x56 = 86, shift 8).
    assert!(gndli_ir::verify_signed_magic(8, 0x56, 8, 3));
    for raw in 0u16..=255 {
        let x = raw as u8 as i8;
        let d2 = (((x as u8) >> 7).wrapping_add(x as u8) as i8) >> 1;
        assert_eq!(d2, x / 2, "div2 mismatch at {x}");
        let hi = (((x as i16) * 0x56) as u16 >> 8) as i8;
        let d3 = hi.wrapping_sub(x >> 7);
        assert_eq!(d3, x / 3, "div3 mismatch at {x}");
        assert_eq!(
            x.wrapping_sub(d3.wrapping_mul(3)),
            x % 3,
            "rem3 mismatch at {x}"
        );
    }
    // 32-bit boundary check for `0x55555556` and `/ 2`.
    assert!(gndli_ir::verify_signed_magic(32, 0x5555_5556, 32, 3));
    for x in [
        i32::MIN,
        i32::MIN + 1,
        -4,
        -3,
        -2,
        -1,
        0,
        1,
        2,
        3,
        4,
        i32::MAX - 1,
        i32::MAX,
    ] {
        let d2 = (((x as u32) >> 31).wrapping_add(x as u32) as i32) >> 1;
        assert_eq!(d2, x / 2, "i32 div2 mismatch at {x}");
        let hi = (((x as i64) * 0x5555_5556) as u64 >> 32) as i32;
        let d3 = hi.wrapping_sub(x >> 31);
        assert_eq!(d3, x / 3, "i32 div3 mismatch at {x}");
        assert_eq!(
            x.wrapping_sub(d3.wrapping_mul(3)),
            x % 3,
            "i32 rem3 mismatch at {x}"
        );
    }

    // Positive AST fold: `/ 3`, `% 3` (even after `q` is reassigned), `/ 2`, and orphan pruning.
    let mk_div_fn = |zero_ext: bool, sh: u128, reassign_x: bool| {
        let mul_lhs = if zero_ext {
            cast(u(64), cast(u(32), v("x", s(32))))
        } else {
            v("x", s(32))
        };
        let hi = cast(
            u(32),
            bin(
                Op::Shr,
                bin(Op::Mul, mul_lhs, lit(0x5555_5556, 64, false), u(64)),
                lit(sh, 64, false),
                u(64),
            ),
        );
        let sg = bin(
            Op::Shr,
            cast(s(32), v("y", u(32))),
            lit(31, 32, false),
            s(32),
        );
        let d2 = bin(
            Op::Shr,
            cast(
                s(32),
                bin(
                    Op::Add,
                    bin(Op::Shr, v("y", u(32)), lit(31, 32, false), u(32)),
                    v("x", s(32)),
                    u(32),
                ),
            ),
            lit(1, 32, false),
            s(32),
        );
        let mut body = vec![
            decl("y", u(32), v("x", s(32))),
            decl("q", s(32), bin(Op::Sub, hi, sg, u(32))),
            decl(
                "m",
                s(32),
                bin(
                    Op::Mul,
                    cast(u(32), v("q", s(32))),
                    lit(3, 32, false),
                    u(32),
                ),
            ),
            assign(v("q", s(32)), v("z", s(32))),
            decl("h", s(32), d2),
        ];
        if reassign_x {
            body.push(assign(v("x", s(32)), lit(9, 32, true)));
        }
        body.push(decl(
            "r",
            s(32),
            bin(Op::Sub, v("x", s(32)), v("m", s(32)), u(32)),
        ));
        body.push(st(SK::Return(Some(bin(
            Op::Add,
            bin(Op::Add, v("r", s(32)), v("h", s(32)), s(32)),
            v("q", s(32)),
            s(32),
        )))));
        mk_fn(
            "df",
            s(32),
            vec![av("x", s(32)), av("z", s(32))],
            vec![],
            body,
        )
    };
    let mut ok = mk_div_fn(false, 32, false);
    crate::display_w12_div::run_display_div_and_lit_opts(&mut ok);
    let c = crate::print_c::emit_c_func(&ok, &crate::PrintCConfig::default()).0;
    assert!(
        c.contains("int32_t r = x % 3;"),
        "expected clean `x % 3`:\n{c}"
    );
    assert!(c.contains("x / 2"), "expected `x / 2`:\n{c}");
    assert!(!c.contains("0x55555556"), "magic remained:\n{c}");
    assert!(!c.contains("uint32_t y"), "orphan y remained:\n{c}");
    assert!(!c.contains("int32_t m"), "orphan m remained:\n{c}");
    assert!(
        c.contains("int32_t q = z;"),
        "overwritten q not folded:\n{c}"
    );

    // Negative: zero-extended `x` must NOT fold.
    let mut zext = mk_div_fn(true, 32, false);
    crate::display_w12_div::run_display_div_and_lit_opts(&mut zext);
    let cz = crate::print_c::emit_c_func(&zext, &crate::PrintCConfig::default()).0;
    assert!(
        cz.contains("0x55555556"),
        "unsoundly folded zext magic div:\n{cz}"
    );

    // Negative: logical `>> 33` must NOT fold.
    let mut sh33 = mk_div_fn(false, 33, false);
    crate::display_w12_div::run_display_div_and_lit_opts(&mut sh33);
    let cs = crate::print_c::emit_c_func(&sh33, &crate::PrintCConfig::default()).0;
    assert!(cs.contains("0x55555556"), "unsoundly folded lshr 33:\n{cs}");

    // Negative: `x` reassigned before `x - m` must NOT fold to `x % 3`.
    let mut rx = mk_div_fn(false, 32, true);
    crate::display_w12_div::run_display_div_and_lit_opts(&mut rx);
    let cr = crate::print_c::emit_c_func(&rx, &crate::PrintCConfig::default()).0;
    assert!(
        !cr.contains("x % 3"),
        "unsoundly folded rem after x write:\n{cr}"
    );

    // Negative: `addr_taken` `x` must NOT fold.
    let mut at = mk_div_fn(false, 32, false);
    at.body.insert(
        0,
        st(SK::Expr(call0(
            "sink",
            vec![un(UOp::AddrOf, v("x", s(32)), AstType::ptr(s(32)))],
            AstType::Void,
        ))),
    );
    crate::display_w12_div::run_display_div_and_lit_opts(&mut at);
    let ca = crate::print_c::emit_c_func(&at, &crate::PrintCConfig::default()).0;
    assert!(
        ca.contains("0x55555556"),
        "unsoundly folded addr_taken x:\n{ca}"
    );

    // Widened signed `i32 << 1` -> `* 2`, while `i64 << 1` stays `<< 1`.
    let mut shf = mk_fn(
        "shf",
        u(64),
        vec![av("a", s(32)), av("b", s(64))],
        vec![],
        vec![st(SK::Return(Some(bin(
            Op::Add,
            bin(Op::Shl, v("a", s(32)), lit(1, 64, false), u(64)),
            bin(Op::Shl, v("b", s(64)), lit(1, 64, false), u(64)),
            u(64),
        ))))],
    );
    crate::display_w12_div::run_display_div_and_lit_opts(&mut shf);
    let csh = crate::print_c::emit_c_func(&shf, &crate::PrintCConfig::default()).0;
    assert!(
        csh.contains("(int64_t)a * 2"),
        "expected widened mul:\n{csh}"
    );
    assert!(
        csh.contains("b << 1"),
        "i64 shift must not become signed mul:\n{csh}"
    );
}

#[test]
fn w12_cf_dead_branch_nan_shadow_and_exit_tail() {
    // Dominating condition + constant branch pruned; float condition preserved (NaN-safe!).
    let f = mk_fn(
        "cf_prune",
        s(32),
        vec![av("x", u(32)), av("fl", AstType::Float { bits: 64 })],
        vec![],
        vec![
            st(SK::If {
                cond: bin(
                    Op::Eq,
                    bin(Op::BitAnd, v("x", u(32)), lit(1, 32, false), u(32)),
                    lit(0, 32, false),
                    AstType::Bool,
                ),
                then_body: vec![
                    decl("k", u(32), lit(0, 32, false)),
                    st(SK::If {
                        cond: bin(
                            Op::Eq,
                            bin(Op::Add, v("k", u(32)), lit(1, 32, false), u(32)),
                            lit(32, 32, false),
                            AstType::Bool,
                        ),
                        then_body: vec![st(SK::Return(Some(lit(99, 32, true))))],
                        else_body: None,
                    }),
                    st(SK::If {
                        cond: bin(
                            Op::Eq,
                            bin(Op::BitAnd, v("x", u(32)), lit(1, 32, false), u(32)),
                            lit(0, 32, false),
                            AstType::Bool,
                        ),
                        then_body: vec![st(SK::Return(Some(lit(1, 32, true))))],
                        else_body: None,
                    }),
                    st(SK::Return(Some(lit(77, 32, true)))),
                ],
                else_body: None,
            }),
            st(SK::If {
                cond: bin(
                    Op::Lt,
                    v("fl", AstType::Float { bits: 64 }),
                    AstExpr::new(
                        EK::FloatLit {
                            bits: 64,
                            raw_bits: 0,
                        },
                        AstType::Float { bits: 64 },
                        None,
                    ),
                    AstType::Bool,
                ),
                then_body: vec![st(SK::If {
                    cond: bin(
                        Op::Lt,
                        v("fl", AstType::Float { bits: 64 }),
                        AstExpr::new(
                            EK::FloatLit {
                                bits: 64,
                                raw_bits: 0,
                            },
                            AstType::Float { bits: 64 },
                            None,
                        ),
                        AstType::Bool,
                    ),
                    then_body: vec![st(SK::Return(Some(lit(2, 32, true))))],
                    else_body: Some(vec![st(SK::Return(Some(lit(3, 32, true))))]),
                })],
                else_body: None,
            }),
            st(SK::Return(Some(lit(0, 32, true)))),
        ],
    );
    let rs = emit_rs_func_with_opts(&f, &ropts(64)).0;
    assert!(
        !rs.contains("return 99"),
        "const-false branch not pruned:\n{rs}"
    );
    assert!(
        !rs.contains("return 77"),
        "dominated dead tail not pruned:\n{rs}"
    );
    assert!(
        rs.contains("return 3"),
        "float branch must stay untouched (NaN-safe):\n{rs}"
    );
    let rs_ex = emit_rs_func_with_opts(&f, &eopts(64)).0;
    assert!(
        rs_ex.contains("99i32") && rs_ex.contains("77i32"),
        "exact mode changed:\n{rs_ex}"
    );

    // Duplicated post-loop terminating tail -> `break`, rejected when shadowed in loop.
    let mk_tail = |shadow: bool| {
        let mut lbody = Vec::new();
        if shadow {
            lbody.push(decl("a", u(32), lit(5, 32, false)));
        }
        lbody.push(st(SK::If {
            cond: bin(Op::Eq, v("n", u(32)), lit(0, 32, false), AstType::Bool),
            then_body: vec![
                st(SK::Expr(call0(
                    "log_it",
                    vec![v("a", u(32))],
                    AstType::Void,
                ))),
                st(SK::Return(Some(lit(0, 32, true)))),
            ],
            else_body: None,
        }));
        lbody.push(assign(
            v("n", u(32)),
            bin(Op::Sub, v("n", u(32)), lit(1, 32, false), u(32)),
        ));
        mk_fn(
            "tf",
            s(32),
            vec![av("n", u(32)), av("a", u(32))],
            vec![],
            vec![
                st(SK::While {
                    cond: AstExpr::bool_lit(true, None),
                    body: lbody,
                }),
                st(SK::Expr(call0(
                    "log_it",
                    vec![v("a", u(32))],
                    AstType::Void,
                ))),
                st(SK::Return(Some(lit(0, 32, true)))),
            ],
        )
    };
    let mut t_ok = mk_tail(false);
    let db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let view = db.view();
    crate::display_w12::run_display_w12_cleanups(&mut t_ok, &view);
    let c_ok = crate::print_c::emit_c_func(&t_ok, &crate::PrintCConfig::default()).0;
    assert_eq!(
        c_ok.matches("log_it(").count(),
        1,
        "expected single log_it:\n{c_ok}"
    );

    let mut t_sh = mk_tail(true);
    crate::display_w12::run_display_w12_cleanups(&mut t_sh, &view);
    let c_sh = crate::print_c::emit_c_func(&t_sh, &crate::PrintCConfig::default()).0;
    assert_eq!(
        c_sh.matches("log_it(").count(),
        2,
        "shadowed tail must not fold:\n{c_sh}"
    );
}

#[test]
fn w12_redirect_guarded_loop_label_and_dead_store() {
    let db = ProgramDb::new(ArchId::Aarch64, Endianness::Little);
    let view = db.view();
    let mk_loop = |set_val: i32, post_write: bool| {
        let mut then_b = vec![
            assign(v("g", s(32)), lit(set_val as u32 as u128, 32, true)),
            st(SK::Goto("lbl_join".to_string())),
            st(SK::Label("lbl_join".to_string())),
            assign(
                v("acc", u(32)),
                bin(Op::Add, v("acc", u(32)), lit(1, 32, false), u(32)),
            ),
        ];
        if post_write {
            then_b.push(assign(v("g", s(32)), lit((-1i32) as u32 as u128, 32, true)));
        }
        then_b.push(st(SK::Label("lbl_else".to_string())));
        then_b.push(assign(
            v("acc", u(32)),
            bin(Op::Add, v("acc", u(32)), lit(2, 32, false), u(32)),
        ));
        then_b.push(st(SK::If {
            cond: bin(Op::Eq, v("acc", u(32)), lit(10, 32, false), AstType::Bool),
            then_body: vec![st(SK::Return(Some(v("acc", u(32)))))],
            else_body: None,
        }));
        let else_b = vec![
            assign(
                v("acc", u(32)),
                bin(Op::Add, v("acc", u(32)), lit(2, 32, false), u(32)),
            ),
            st(SK::If {
                cond: bin(Op::Eq, v("acc", u(32)), lit(10, 32, false), AstType::Bool),
                then_body: vec![st(SK::Return(Some(v("acc", u(32)))))],
                else_body: None,
            }),
        ];
        mk_fn(
            "rl",
            u(32),
            vec![av("g", s(32)), av("acc", u(32))],
            vec![],
            vec![st(SK::While {
                cond: AstExpr::bool_lit(true, None),
                body: vec![
                    st(SK::If {
                        cond: bin(Op::Lt, v("g", s(32)), lit(0, 32, true), AstType::Bool),
                        then_body: then_b,
                        else_body: Some(else_b),
                    }),
                    st(SK::Goto("lbl_else".to_string())),
                ],
            })],
        )
    };
    let mut ok = mk_loop(0, false);
    crate::display_w12::run_display_w12_cleanups(&mut ok, &view);
    let co = crate::print_c::emit_c_func(&ok, &crate::PrintCConfig::default()).0;
    assert!(
        !co.contains("lbl_else"),
        "expected lbl_else redirected:\n{co}"
    );

    let mut bad_val = mk_loop(-1, false);
    crate::display_w12::run_display_w12_cleanups(&mut bad_val, &view);
    let cb1 = crate::print_c::emit_c_func(&bad_val, &crate::PrintCConfig::default()).0;
    assert!(
        cb1.contains("lbl_else"),
        "must not redirect when g stays -1:\n{cb1}"
    );

    let mut bad_pw = mk_loop(0, true);
    crate::display_w12::run_display_w12_cleanups(&mut bad_pw, &view);
    let cb2 = crate::print_c::emit_c_func(&bad_pw, &crate::PrintCConfig::default()).0;
    assert!(
        cb2.contains("lbl_else"),
        "must not redirect on post-label write:\n{cb2}"
    );

    // Dead local store inside a loop followed by another loop with `break`.
    let mut ds = mk_fn(
        "ds",
        u(32),
        vec![av("n", u(32))],
        vec![av("dead", u(32))],
        vec![
            st(SK::While {
                cond: bin(Op::Gt, v("n", u(32)), lit(0, 32, false), AstType::Bool),
                body: vec![
                    assign(v("dead", u(32)), v("n", u(32))),
                    assign(
                        v("n", u(32)),
                        bin(Op::Sub, v("n", u(32)), lit(1, 32, false), u(32)),
                    ),
                ],
            }),
            st(SK::While {
                cond: AstExpr::bool_lit(true, None),
                body: vec![st(SK::Break)],
            }),
            st(SK::Return(Some(v("n", u(32))))),
        ],
    );
    crate::display_w12::run_display_w12_cleanups(&mut ds, &view);
    let cd = crate::print_c::emit_c_func(&ds, &crate::PrintCConfig::default()).0;
    assert!(!cd.contains("dead = n"), "dead store survived:\n{cd}");
}

#[test]
fn m12_m13_m14_m15_m17_display_majors() {
    let db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let view = db.view();

    // M12: `(int64_t)(c ? 0ULL : 0xfffffffffffffffbULL) < 1U` keeps `(int64_t)` cast in C11.
    let mut f_m12 = mk_fn(
        "m12",
        AstType::Bool,
        vec![av("c", AstType::Bool)],
        vec![],
        vec![st(SK::Return(Some(bin(
            Op::Lt,
            cast(
                s(64),
                AstExpr::new(
                    EK::Ternary {
                        cond: Box::new(v("c", AstType::Bool)),
                        then_expr: Box::new(lit(0, 64, false)),
                        else_expr: Box::new(lit(0xffff_ffff_ffff_fffb, 64, false)),
                    },
                    u(64),
                    None,
                ),
            ),
            lit(1, 32, false),
            AstType::Bool,
        ))))],
    );
    crate::display_w12_div::run_display_div_and_lit_opts(&mut f_m12);
    assert!(
        crate::w12_audit_tests::emit_c(&f_m12).contains("(int64_t)"),
        "M12: dropped (int64_t):\n{}",
        crate::w12_audit_tests::emit_c(&f_m12)
    );

    // M13: `q = x / 254; m = q * IntLit(0xfe, i8); x - m` must NOT fold to `x % 254`.
    let mut f_m13 = mk_fn(
        "m13",
        s(32),
        vec![av("x", s(32))],
        vec![],
        vec![
            decl(
                "q",
                s(32),
                bin(Op::Div, v("x", s(32)), lit(254, 32, true), s(32)),
            ),
            decl(
                "m",
                s(32),
                bin(Op::Mul, v("q", s(32)), lit(0xfe, 8, true), s(32)),
            ),
            st(SK::Return(Some(bin(
                Op::Sub,
                v("x", s(32)),
                v("m", s(32)),
                s(32),
            )))),
        ],
    );
    crate::display_w12_div::run_display_div_and_lit_opts(&mut f_m13);
    assert!(
        !crate::w12_audit_tests::emit_c(&f_m13).contains("% 254"),
        "M13: folded negative i8 k:\n{}",
        crate::w12_audit_tests::emit_c(&f_m13)
    );

    // M14: uncast `Shr(Add(Shr(y: u32, 31, u32), x: i32, ty: i32), 1, ty: i32)` must NOT fold.
    let mut f_m14 = mk_fn(
        "m14",
        s(32),
        vec![av("x", s(32))],
        vec![],
        vec![
            decl("y", u(32), v("x", s(32))),
            st(SK::Return(Some(bin(
                Op::Shr,
                bin(
                    Op::Add,
                    bin(Op::Shr, v("y", u(32)), lit(31, 32, false), u(32)),
                    v("x", s(32)),
                    s(32),
                ),
                lit(1, 32, false),
                s(32),
            )))),
        ],
    );
    crate::display_w12_div::run_display_div_and_lit_opts(&mut f_m14);
    assert!(
        !crate::w12_audit_tests::emit_c(&f_m14).contains("x / 2"),
        "M14: folded uncast unsigned add:\n{}",
        crate::w12_audit_tests::emit_c(&f_m14)
    );

    // M15: `g = IntLit(0xff, i8)` on `g: i64` (`g > 0`) must NOT be treated as `-1`.
    let mut f_m15 = mk_fn(
        "m15",
        s(32),
        vec![av("g", s(64))],
        vec![],
        vec![st(SK::While {
            cond: AstExpr::bool_lit(true, None),
            body: vec![st(SK::If {
                cond: bin(Op::Gt, v("g", s(64)), lit(0, 64, true), AstType::Bool),
                then_body: vec![
                    assign(v("g", s(64)), lit(0xff, 8, true)),
                    st(SK::Goto("L".to_string())),
                    st(SK::Label("L".to_string())),
                    st(SK::Return(Some(lit(1, 32, true)))),
                ],
                else_body: Some(vec![st(SK::Return(Some(lit(1, 32, true))))]),
            })],
        })],
    );
    crate::display_w12::run_display_w12_cleanups(&mut f_m15, &view);
    assert!(
        crate::w12_audit_tests::emit_c(&f_m15).contains("goto L;"),
        "M15: trusted narrow i8 lit:\n{}",
        crate::w12_audit_tests::emit_c(&f_m15)
    );

    // M17: `x = 42; Raw("x");` must NOT drop `x = 42;`.
    let mut f_m17 = mk_fn(
        "m17",
        AstType::Void,
        vec![],
        vec![av("x", u(32))],
        vec![
            assign(v("x", u(32)), lit(42, 32, false)),
            st(SK::Expr(AstExpr::new(
                EK::Raw("x".to_string()),
                u(32),
                None,
            ))),
        ],
    );
    crate::display_w12::run_display_w12_cleanups(&mut f_m17, &view);
    assert!(
        crate::w12_audit_tests::emit_c(&f_m17).contains("x = 42"),
        "M17: dropped store before Raw:\n{}",
        crate::w12_audit_tests::emit_c(&f_m17)
    );

    // Silence unused FieldDef? Keep a quick m14 struct-cursor negative-offset check (`sz=12`).
    let mut sdb = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut tx = sdb.begin();
    let u32_id = tx
        .intern_type(TypeDef::Int {
            bits: 32,
            signed: false,
        })
        .expect("u32");
    let s12 = tx
        .intern_type(TypeDef::Struct {
            name: "Tri".to_string(),
            size: 12,
            align: 4,
            is_packed: false,
            fields: vec![gndli_core::FieldDef {
                name: "a".to_string(),
                offset: 0,
                ty: u32_id,
            }],
        })
        .expect("Tri");
    tx.commit().expect("commit");
    let sview = sdb.view();
    let pu32 = AstType::ptr(u(32));
    let body = vec![decl(
        "nxt",
        pu32.clone(),
        bin(
            Op::Add,
            v("cur", pu32.clone()),
            lit(u64::MAX as u128 - 3, 64, false),
            pu32,
        ),
    )];
    let mut cursors = gndli_core::new_fast_map();
    cursors.insert("cur".to_string(), (s12, 12, false));
    cursors.insert("nxt".to_string(), (s12, 12, false));
    let mut invalid = gndli_core::new_fast_set();
    let aliases = gndli_core::new_fast_map();
    crate::struct_promote_retype::check_cursor_assigns_fixpoint(
        &body,
        sview.types(),
        &aliases,
        &mut cursors,
        &mut invalid,
        64,
    );
    assert!(
        !cursors.contains_key("nxt"),
        "rejected wrapped -4 offset on sz=12"
    );
}

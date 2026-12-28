//! Offline tests for optimization passes, flag recovery, magic division, e-graph MBA & soundness,
//! type lattice + `void *` deref validation, `HighVar` merging, and CFF unflattening.

use std::collections::BTreeMap;
use std::time::Instant;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, ArchId, DEFAULT_RAM_SPACE, Endianness, FieldDef, Function,
    ParamDef, ProgramDb, Provenance, ProvenanceKind, TypeDef,
};
use gndli_ir::opt_rules::{
    eval_binary_const, eval_unary_const, verify_signed_magic, verify_unsigned_magic,
};
use gndli_ir::{
    BinaryOp, BlockId, CastKind, CffConfig, EffectOp, EgraphConfig, ExprId, InferredType,
    IrDiagnosticKind, MemVer, MidBlock, MidFunc, OptConfig, PhiNode, PureExpr, Terminator,
    TypeLock, UnaryOp, ValueId, ValueInfo, ValueOrigin, ValuePlacement, compute_known_bits,
    infer_types, merge_variables, optimize_func, simplify_expr_egraph, unflatten_cff,
    validate_no_synthetic_void_ptr_deref,
};

const RAM: AddressSpaceId = DEFAULT_RAM_SPACE;
const REG: AddressSpaceId = AddressSpaceId(1);
const CONST: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);

fn empty_func(name: &str) -> MidFunc {
    let mut blocks = BTreeMap::new();
    blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            phis: Vec::new(),
            mem_phi: None,
            effects: Vec::new(),
            term: Terminator::Return(Vec::new()),
            origin_range: AddrRange::new(RAM, 0x1000, 0x1010).unwrap(),
            is_internal: false,
        },
    );
    MidFunc {
        name: name.into(),
        entry_addr: Address::new(RAM, 0x1000),
        addr_bits: 64,
        big_endian: false,
        entry: BlockId(0),
        entry_mem: MemVer(0),
        mem_versions: 1,
        values: Vec::new(),
        exprs: Vec::new(),
        effects: Vec::new(),
        origin_addrs: Vec::new(),
        slots: Vec::new(),
        load_guards: Vec::new(),
        high_vars: Vec::new(),
        blocks,
        params: Vec::new(),
        returns: Vec::new(),
        diagnostics: Vec::new(),
        sp_reg: None,
        fp_reg: None,
        extrapop: 0,
        stack_growth_positive: false,
        default_space: RAM,
        register_space: REG,
        unique_space: UNIQUE,
        const_space: CONST,
    }
}

fn add_param(func: &mut MidFunc, bits: u16, hint: &str) -> ValueId {
    let idx = func.params.len();
    let mut info = ValueInfo::new(bits, ValueOrigin::Param(idx));
    info.name_hint = Some(hint.into());
    let id = func.alloc_value(info);
    func.params.push(id);
    id
}

fn assign(func: &mut MidFunc, bb: BlockId, bits: u16, expr: ExprId) -> ValueId {
    let v = func.alloc_value(ValueInfo::new(bits, ValueOrigin::Synthetic));
    let eid = func.alloc_effect(EffectOp::Assign { dst: v, expr }, None);
    func.values[v.index()].origin = ValueOrigin::Effect(eid);
    func.blocks.get_mut(&bb).unwrap().effects.push(eid);
    v
}

fn bin(func: &mut MidFunc, op: BinaryOp, bits: u16, lhs: ExprId, rhs: ExprId) -> ExprId {
    func.alloc_expr(PureExpr::Binary { op, bits, lhs, rhs })
}

#[test]
fn flag_idiom_recovery_cmp_jle_and_je() {
    let mut f = empty_func("flags");
    let a = add_param(&mut f, 64, "a");
    let b = add_param(&mut f, 64, "b");
    let ea = f.value_expr(a);
    let eb = f.value_expr(b);
    let diff = bin(&mut f, BinaryOp::Sub, 64, ea, eb);
    let res = assign(&mut f, BlockId(0), 64, diff);
    let eres = f.value_expr(res);
    let z64 = f.const_expr(64, 0);
    let zf_1 = bin(&mut f, BinaryOp::Eq, 1, eres, z64);
    let zf_8 = f.alloc_expr(PureExpr::Cast {
        bits: 8,
        kind: CastKind::ZExt,
        src: zf_1,
    });
    let zf = assign(&mut f, BlockId(0), 8, zf_8);

    let eres2 = f.value_expr(res);
    let z64_2 = f.const_expr(64, 0);
    let sf_1 = bin(&mut f, BinaryOp::SLt, 1, eres2, z64_2);
    let sf_8 = f.alloc_expr(PureExpr::Cast {
        bits: 8,
        kind: CastKind::ZExt,
        src: sf_1,
    });
    let sf = assign(&mut f, BlockId(0), 8, sf_8);

    let ea2 = f.value_expr(a);
    let eb2 = f.value_expr(b);
    let of_1 = bin(&mut f, BinaryOp::SBorrow, 1, ea2, eb2);
    let of_8 = f.alloc_expr(PureExpr::Cast {
        bits: 8,
        kind: CastKind::ZExt,
        src: of_1,
    });
    let of = assign(&mut f, BlockId(0), 8, of_8);

    let esf = f.value_expr(sf);
    let eof = f.value_expr(of);
    let sf_ne_of = bin(&mut f, BinaryOp::Ne, 1, esf, eof);
    let ezf = f.value_expr(zf);
    let z8 = f.const_expr(8, 0);
    let zf_b = bin(&mut f, BinaryOp::Ne, 1, ezf, z8);
    let jle = bin(&mut f, BinaryOp::BoolOr, 1, sf_ne_of, zf_b);
    let out = assign(&mut f, BlockId(0), 1, jle);
    let eout = f.value_expr(out);
    f.blocks.get_mut(&BlockId(0)).unwrap().term = Terminator::Return(vec![eout]);
    f.returns.push(out);
    f.verify().unwrap();

    let cfg = OptConfig {
        enable_egraph: false,
        ..Default::default()
    };
    optimize_func(&mut f, &cfg).unwrap();
    f.verify().unwrap();

    let has_sle = f.blocks[&BlockId(0)].effects.iter().any(|&eid| {
        if let EffectOp::Assign { expr, .. } = f.effects[eid.index()] {
            matches!(
                f.exprs[expr.index()],
                PureExpr::Binary {
                    op: BinaryOp::SLe,
                    ..
                }
            )
        } else {
            false
        }
    });
    assert!(has_sle, "expected (SF != OF) || ZF to fold into SLe");
}

#[test]
fn division_by_constant_magic_multiplier_recovery() {
    // 32-bit unsigned division by 10: magic = 0xCCCCCCCD, shift = 35 (32 + 3).
    assert!(verify_unsigned_magic(32, 0xCCCC_CCCD, 35, 10));
    assert!(!verify_unsigned_magic(32, 0xCCCC_CCCC, 35, 10));
    // 64-bit unsigned division by 10: magic = 0xCCCCCCCCCCCCCCCD, shift = 67 (64 + 3).
    assert!(verify_unsigned_magic(64, 0xCCCC_CCCC_CCCC_CCCD, 67, 10));
    // 32-bit signed division by 10: magic = 0x66666667, shift = 34 (32 + 2).
    assert!(verify_signed_magic(32, 0x6666_6667, 34, 10));

    // Exhaustive spot-check across 16-bit for magic div by 3: magic = 0xAAAB, shift = 17.
    assert!(verify_unsigned_magic(16, 0xAAAB, 17, 3));
    for n in 0u128..=65535 {
        assert_eq!((n * 0xAAAB) >> 17, n / 3);
    }

    let mut f = empty_func("udiv10");
    let x = add_param(&mut f, 32, "x");
    let ex = f.value_expr(x);
    let zx = f.alloc_expr(PureExpr::Cast {
        bits: 64,
        kind: CastKind::ZExt,
        src: ex,
    });
    let m = f.const_expr(64, 0xCCCC_CCCD);
    let prod = bin(&mut f, BinaryOp::Mul, 64, zx, m);
    let hi = f.alloc_expr(PureExpr::Extract {
        low_bit: 32,
        bits: 32,
        src: prod,
    });
    let sh3 = f.const_expr(32, 3);
    let q = bin(&mut f, BinaryOp::LShr, 32, hi, sh3);
    let out = assign(&mut f, BlockId(0), 32, q);
    let eout = f.value_expr(out);
    f.blocks.get_mut(&BlockId(0)).unwrap().term = Terminator::Return(vec![eout]);
    f.returns.push(out);

    // Also test 32-bit signed div by 10.
    let y = add_param(&mut f, 32, "y");
    let ey = f.value_expr(y);
    let sy = f.alloc_expr(PureExpr::Cast {
        bits: 64,
        kind: CastKind::SExt,
        src: ey,
    });
    let ms = f.const_expr(64, 0x6666_6667);
    let sprod = bin(&mut f, BinaryOp::Mul, 64, sy, ms);
    let shi = f.alloc_expr(PureExpr::Extract {
        low_bit: 32,
        bits: 32,
        src: sprod,
    });
    let sh2 = f.const_expr(32, 2);
    let sq0 = bin(&mut f, BinaryOp::AShr, 32, shi, sh2);
    let ey2 = f.value_expr(y);
    let sh31 = f.const_expr(32, 31);
    let sgn = bin(&mut f, BinaryOp::LShr, 32, ey2, sh31);
    let sq = bin(&mut f, BinaryOp::Add, 32, sq0, sgn);
    let sout = assign(&mut f, BlockId(0), 32, sq);
    f.returns.push(sout);
    f.verify().unwrap();

    let cfg = OptConfig {
        enable_egraph: false,
        ..Default::default()
    };
    optimize_func(&mut f, &cfg).unwrap();
    f.verify().unwrap();

    let has_udiv = f.effects.iter().any(|e| match e {
        EffectOp::Assign { dst, expr } if *dst == out => {
            matches!(
                f.exprs[expr.index()],
                PureExpr::Binary {
                    op: BinaryOp::UDiv,
                    ..
                }
            )
        }
        _ => false,
    });
    let has_sdiv = f.effects.iter().any(|e| match e {
        EffectOp::Assign { dst, expr } if *dst == sout => {
            matches!(
                f.exprs[expr.index()],
                PureExpr::Binary {
                    op: BinaryOp::SDiv,
                    ..
                }
            )
        }
        _ => false,
    });
    assert!(
        has_udiv,
        "expected unsigned magic division by 10 to fold to UDiv"
    );
    assert!(
        has_sdiv,
        "expected signed magic division by 10 to fold to SDiv"
    );
}

#[test]
fn rotate_bswap_cse_known_bits_and_const_branch() {
    let mut f = empty_func("idioms");
    let x = add_param(&mut f, 32, "x");
    let ex1 = f.value_expr(x);
    let ex2 = f.value_expr(x);
    let c5 = f.const_expr(32, 5);
    let c27 = f.const_expr(32, 27);
    let l = bin(&mut f, BinaryOp::Shl, 32, ex1, c5);
    let r = bin(&mut f, BinaryOp::LShr, 32, ex2, c27);
    let rol = bin(&mut f, BinaryOp::BitOr, 32, l, r);
    let v_rol = assign(&mut f, BlockId(0), 32, rol);

    // Duplicate pure expression in separate ExprIds -> CSE should eliminate second.
    let ex3 = f.value_expr(x);
    let c7 = f.const_expr(32, 7);
    let mul1 = bin(&mut f, BinaryOp::Mul, 32, ex3, c7);
    let v1 = assign(&mut f, BlockId(0), 32, mul1);
    let ex4 = f.value_expr(x);
    let c7_2 = f.const_expr(32, 7);
    let mul2 = bin(&mut f, BinaryOp::Mul, 32, c7_2, ex4); // commuted!
    let v2 = assign(&mut f, BlockId(0), 32, mul2);
    let ev1 = f.value_expr(v1);
    let ev2 = f.value_expr(v2);
    let sum = bin(&mut f, BinaryOp::Add, 32, ev1, ev2);
    let v_sum = assign(&mut f, BlockId(0), 32, sum);

    // Known-bits: (x | 0x3) & 0x1 == 0x1.
    let ex5 = f.value_expr(x);
    let m3 = f.const_expr(32, 3);
    let or3 = bin(&mut f, BinaryOp::BitOr, 32, ex5, m3);
    let m1 = f.const_expr(32, 1);
    let and1 = bin(&mut f, BinaryOp::BitAnd, 32, or3, m1);
    let v_kb = assign(&mut f, BlockId(0), 32, and1);
    let kb = compute_known_bits(&f);
    assert_eq!(kb[&v_kb].as_const(), Some(1));

    // Constant branch folding: block 0 -> if 1 == 1 { block 1 } else { block 2 (dead) }.
    let t_cond = f.const_expr(1, 1);
    f.blocks.get_mut(&BlockId(0)).unwrap().term = Terminator::Branch {
        cond: t_cond,
        then_bb: BlockId(1),
        else_bb: BlockId(2),
    };
    let erol = f.value_expr(v_rol);
    let esum = f.value_expr(v_sum);
    let range = AddrRange::new(RAM, 0x1010, 0x1020).unwrap();
    f.blocks.insert(
        BlockId(1),
        MidBlock {
            id: BlockId(1),
            phis: Vec::new(),
            mem_phi: None,
            effects: Vec::new(),
            term: Terminator::Return(vec![erol, esum]),
            origin_range: range,
            is_internal: false,
        },
    );
    f.blocks.insert(
        BlockId(2),
        MidBlock {
            id: BlockId(2),
            phis: Vec::new(),
            mem_phi: None,
            effects: Vec::new(),
            term: Terminator::Trap("dead".into()),
            origin_range: range,
            is_internal: false,
        },
    );
    f.returns.extend([v_rol, v_sum]);
    f.verify().unwrap();

    let cfg = OptConfig {
        enable_egraph: false,
        ..Default::default()
    };
    let stats = optimize_func(&mut f, &cfg).unwrap();
    f.verify().unwrap();
    assert!(
        !f.blocks.contains_key(&BlockId(2)),
        "dead branch must be pruned"
    );
    assert!(stats.cse_hits >= 1, "commuted CSE must fire");
    let has_rol = f.effects.iter().any(|e| match e {
        EffectOp::Assign { expr, .. } => {
            matches!(
                f.exprs[expr.index()],
                PureExpr::Binary {
                    op: BinaryOp::Rol,
                    ..
                }
            )
        }
        _ => false,
    });
    assert!(has_rol, "expected Rol recognition");
}

#[test]
fn egraph_mba_simplification_and_adversarial_bomb() {
    let mut f = empty_func("mba");
    let x = add_param(&mut f, 64, "x");
    let y = add_param(&mut f, 64, "y");
    let cfg = EgraphConfig::default();

    // 1. (x | y) - (x & y) -> x ^ y
    let ex1 = f.value_expr(x);
    let ey1 = f.value_expr(y);
    let or1 = bin(&mut f, BinaryOp::BitOr, 64, ex1, ey1);
    let ex2 = f.value_expr(x);
    let ey2 = f.value_expr(y);
    let and1 = bin(&mut f, BinaryOp::BitAnd, 64, ex2, ey2);
    let mba1 = bin(&mut f, BinaryOp::Sub, 64, or1, and1);
    let res1 = simplify_expr_egraph(&mut f, mba1, &cfg);
    assert!(res1.simplified, "expected (x|y)-(x&y) to simplify");
    assert!(matches!(
        f.exprs[res1.expr.index()],
        PureExpr::Binary {
            op: BinaryOp::BitXor,
            ..
        }
    ));

    // 2. (x ^ y) + 2 * (x & y) -> x + y
    let ex3 = f.value_expr(x);
    let ey3 = f.value_expr(y);
    let xor1 = bin(&mut f, BinaryOp::BitXor, 64, ex3, ey3);
    let ex4 = f.value_expr(x);
    let ey4 = f.value_expr(y);
    let and2 = bin(&mut f, BinaryOp::BitAnd, 64, ex4, ey4);
    let two = f.const_expr(64, 2);
    let mul2 = bin(&mut f, BinaryOp::Mul, 64, two, and2);
    let mba2 = bin(&mut f, BinaryOp::Add, 64, xor1, mul2);
    let res2 = simplify_expr_egraph(&mut f, mba2, &cfg);
    assert!(res2.simplified, "expected (x^y)+2*(x&y) to simplify");
    assert!(matches!(
        f.exprs[res2.expr.index()],
        PureExpr::Binary {
            op: BinaryOp::Add,
            ..
        }
    ));

    // 3. Adversarial 100-term MBA bomb (balanced tree) must hit budget cleanly in < 50 ms.
    let mut vars = Vec::new();
    for i in 0..100 {
        vars.push(add_param(&mut f, 64, &format!("p{i}")));
    }
    let mut layer: Vec<ExprId> = vars.iter().map(|&v| f.value_expr(v)).collect();
    while layer.len() > 1 {
        let mut next = Vec::new();
        let mut i = 0;
        while i + 1 < layer.len() {
            let a = layer[i];
            let b = layer[i + 1];
            let t_or = bin(&mut f, BinaryOp::BitOr, 64, a, b);
            let t_and = bin(&mut f, BinaryOp::BitAnd, 64, a, b);
            let t_xor = bin(&mut f, BinaryOp::BitXor, 64, t_or, t_and);
            let t_add = bin(&mut f, BinaryOp::Add, 64, t_xor, t_and);
            next.push(t_add);
            i += 2;
        }
        if i < layer.len() {
            next.push(layer[i]);
        }
        layer = next;
    }
    let bomb = layer[0];
    let start = Instant::now();
    let bomb_res = simplify_expr_egraph(&mut f, bomb, &cfg);
    let elapsed_ms = start.elapsed().as_millis();
    assert!(
        bomb_res.budget_exhausted,
        "100-term MBA bomb must hit node/iter/time budget"
    );
    assert!(
        elapsed_ms < 50,
        "100-term MBA bomb took {elapsed_ms} ms (>= 50 ms)"
    );

    // 4. Medium MBA expression entering `egg` directly with tight `node_limit` hits budget cleanly.
    let tight_cfg = EgraphConfig {
        node_limit: 128,
        iter_limit: 12,
        time_limit_ms: 25,
        max_input_nodes: 256,
        inline_depth: 128,
    };
    let mut sub = f.value_expr(vars[0]);
    for &v in &vars[1..32] {
        let ev = f.value_expr(v);
        let t_or = bin(&mut f, BinaryOp::BitOr, 64, sub, ev);
        let t_and = bin(&mut f, BinaryOp::BitAnd, 64, sub, ev);
        sub = bin(&mut f, BinaryOp::Add, 64, t_or, t_and);
    }
    let t_start = Instant::now();
    let tight_res = simplify_expr_egraph(&mut f, sub, &tight_cfg);
    assert!(tight_res.budget_exhausted, "tight node_limit must trigger");
    assert!(t_start.elapsed().as_millis() < 50);
}

fn eval_tree(f: &MidFunc, id: ExprId, env: &BTreeMap<ValueId, u128>) -> u128 {
    match &f.exprs[id.index()] {
        PureExpr::Const { value, .. } => *value,
        PureExpr::Value(v) => env[v],
        PureExpr::Unary { op, bits, arg } => {
            let ab = f.expr_bits(*arg).unwrap();
            let a = eval_tree(f, *arg, env);
            eval_unary_const(*op, *bits, ab, a).unwrap()
        }
        PureExpr::Binary { op, bits, lhs, rhs } => {
            let lb = f.expr_bits(*lhs).unwrap();
            let rb = f.expr_bits(*rhs).unwrap();
            let a = eval_tree(f, *lhs, env);
            let b = eval_tree(f, *rhs, env);
            eval_binary_const(*op, *bits, lb, a, rb, b).unwrap()
        }
        other => panic!("unexpected expr in eval_tree: {other:?}"),
    }
}

#[test]
fn egraph_soundness_across_widths_1_8_16_32_64() {
    let cfg = EgraphConfig::default();
    let sample_patterns: &[u128] = &[0, 1, 2, 3, 7, 0x55, 0xAA, 0xFF, 0x1234_5678, u128::MAX];
    for &w in &[1u16, 8, 16, 32, 64] {
        let mut f = empty_func("sound");
        let x = add_param(&mut f, w, "x");
        let y = add_param(&mut f, w, "y");
        let mask = gndli_ir::bit_mask(w);
        let ex = |f: &mut MidFunc| f.value_expr(x);
        let ey = |f: &mut MidFunc| f.value_expr(y);

        let a = ex(&mut f);
        let b = ey(&mut f);
        let e1 = bin(&mut f, BinaryOp::BitOr, w, a, b);
        let a = ex(&mut f);
        let b = ey(&mut f);
        let e2 = bin(&mut f, BinaryOp::BitAnd, w, a, b);
        let expr_xor = bin(&mut f, BinaryOp::Sub, w, e1, e2);

        let a = ex(&mut f);
        let b = ey(&mut f);
        let e3 = bin(&mut f, BinaryOp::BitXor, w, a, b);
        let a = ex(&mut f);
        let b = ey(&mut f);
        let e4 = bin(&mut f, BinaryOp::BitAnd, w, a, b);
        let c1 = f.const_expr(w, 1);
        let e5 = bin(&mut f, BinaryOp::Shl, w, e4, c1);
        let expr_add = bin(&mut f, BinaryOp::Add, w, e3, e5);

        let a = ex(&mut f);
        let na = f.alloc_expr(PureExpr::Unary {
            op: UnaryOp::BitNot,
            bits: w,
            arg: a,
        });
        let expr_neg = f.alloc_expr(PureExpr::Unary {
            op: UnaryOp::Neg,
            bits: w,
            arg: na,
        });

        let a = ex(&mut f);
        let b = ey(&mut f);
        let eq = bin(&mut f, BinaryOp::Eq, 1, a, b);
        let neq = f.alloc_expr(PureExpr::Unary {
            op: UnaryOp::BoolNot,
            bits: 1,
            arg: eq,
        });

        for root in [expr_xor, expr_add, expr_neg, neq] {
            let res = simplify_expr_egraph(&mut f, root, &cfg);
            assert_eq!(f.expr_bits(root), f.expr_bits(res.expr));
            for &px in sample_patterns {
                for &py in sample_patterns {
                    let mut env = BTreeMap::new();
                    env.insert(x, px & mask);
                    env.insert(y, py & mask);
                    assert_eq!(
                        eval_tree(&f, root, &env),
                        eval_tree(&f, res.expr, &env),
                        "soundness mismatch at width {w} for x={px:#x}, y={py:#x}"
                    );
                }
            }
        }
    }
}

#[test]
fn type_lattice_struct_field_access_and_void_ptr_guard() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::User, "user-annotated");
    let (ptr_point, ptr_void) = {
        let mut tx = db.begin();
        let i32_t = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: true,
            })
            .unwrap();
        let u64_t = tx
            .intern_type(TypeDef::Int {
                bits: 64,
                signed: false,
            })
            .unwrap();
        let void_t = tx.intern_type(TypeDef::Void).unwrap();
        let st_id = tx.declare_struct("Point");
        tx.define_struct(
            st_id,
            vec![
                FieldDef {
                    name: "x".into(),
                    offset: 0,
                    ty: i32_t,
                },
                FieldDef {
                    name: "y".into(),
                    offset: 8,
                    ty: u64_t,
                },
            ],
            16,
            8,
            false,
        )
        .unwrap();
        let ptr_pt = tx
            .intern_type(TypeDef::Pointer {
                pointee: st_id,
                size: 8,
            })
            .unwrap();
        let ptr_v = tx
            .intern_type(TypeDef::Pointer {
                pointee: void_t,
                size: 8,
            })
            .unwrap();
        let proto = tx
            .intern_type(TypeDef::FuncProto {
                ret: u64_t,
                params: vec![
                    ParamDef {
                        name: Some("pt".into()),
                        ty: ptr_pt,
                    },
                    ParamDef {
                        name: Some("raw".into()),
                        ty: ptr_v,
                    },
                ],
                variadic: false,
                calling_conv: None,
            })
            .unwrap();
        let fid = tx.alloc_func_id();
        tx.put_function(
            Function::new(fid, Address::new(RAM, 0x1000), "read_pt", prov)
                .with_signature(Some(proto)),
        )
        .unwrap();
        tx.commit().unwrap();
        (ptr_pt, ptr_v)
    };
    let view = db.view();

    let mut f = empty_func("read_pt");
    let pt = add_param(&mut f, 64, "pt");
    let raw = add_param(&mut f, 64, "raw");
    let ept = f.value_expr(pt);
    let off8 = f.const_expr(64, 8);
    let addr_y = bin(&mut f, BinaryOp::Add, 64, ept, off8);
    let dst_y = f.alloc_value(ValueInfo::new(64, ValueOrigin::Synthetic));
    let load_y = f.alloc_effect(
        EffectOp::Load {
            dst: dst_y,
            space: RAM,
            addr: addr_y,
            size: 8,
            mem: MemVer(0),
            volatile: false,
        },
        None,
    );
    f.values[dst_y.index()].origin = ValueOrigin::Effect(load_y);
    f.blocks.get_mut(&BlockId(0)).unwrap().effects.push(load_y);

    // Dereference `raw` (void *) at offset 4 -> must trigger validator!
    let eraw = f.value_expr(raw);
    let off4 = f.const_expr(64, 4);
    let addr_bad = bin(&mut f, BinaryOp::Add, 64, eraw, off4);
    let dst_bad = f.alloc_value(ValueInfo::new(32, ValueOrigin::Synthetic));
    let load_bad = f.alloc_effect(
        EffectOp::Load {
            dst: dst_bad,
            space: RAM,
            addr: addr_bad,
            size: 4,
            mem: MemVer(0),
            volatile: false,
        },
        None,
    );
    f.values[dst_bad.index()].origin = ValueOrigin::Effect(load_bad);
    f.blocks
        .get_mut(&BlockId(0))
        .unwrap()
        .effects
        .push(load_bad);
    f.verify().unwrap();

    let stats = infer_types(&mut f, &view).unwrap();
    f.verify().unwrap();
    assert_eq!(f.values[pt.index()].type_lock, TypeLock::Hard);
    assert_eq!(f.values[pt.index()].ty, InferredType::Concrete(ptr_point));
    assert_eq!(f.values[raw.index()].ty, InferredType::Concrete(ptr_void));
    assert_eq!(stats.field_accesses, 1);
    assert_eq!(f.values[dst_y.index()].ty, InferredType::Uint(64));
    match f.effects[load_y.index()] {
        EffectOp::Load { addr, .. } => match &f.exprs[addr.index()] {
            PureExpr::FieldAccess {
                field_name,
                field_offset,
                ..
            } => {
                assert_eq!(field_name, "y");
                assert_eq!(*field_offset, 8);
            }
            other => panic!("expected FieldAccess, got {other:?}"),
        },
        _ => panic!("expected Load"),
    }
    let bad_diags = validate_no_synthetic_void_ptr_deref(&f, &view);
    assert_eq!(bad_diags.len(), 1);
    assert_eq!(bad_diags[0].kind, IrDiagnosticKind::SyntheticVoidPtrDeref);
}

#[test]
fn high_var_merge_and_implied_marking() {
    let mut f = empty_func("merge");
    let x = add_param(&mut f, 64, "x");
    let ex = f.value_expr(x);
    let c1 = f.const_expr(64, 1);
    let add = bin(&mut f, BinaryOp::Add, 64, ex, c1);
    // Single-use pure temp -> Implied.
    let tmp = assign(&mut f, BlockId(0), 64, add);
    let etmp = f.value_expr(tmp);
    let c2 = f.const_expr(64, 2);
    let mul = bin(&mut f, BinaryOp::Mul, 64, etmp, c2);
    // Multi-use -> Explicit.
    let multi = assign(&mut f, BlockId(0), 64, mul);
    let em1 = f.value_expr(multi);
    let em2 = f.value_expr(multi);
    let out = bin(&mut f, BinaryOp::Add, 64, em1, em2);
    let ret = assign(&mut f, BlockId(0), 64, out);
    let eret = f.value_expr(ret);
    f.blocks.get_mut(&BlockId(0)).unwrap().term = Terminator::Return(vec![eret]);
    f.returns.push(ret);
    f.verify().unwrap();

    let stats = merge_variables(&mut f).unwrap();
    assert!(stats.high_vars >= 1);
    assert_eq!(f.values[tmp.index()].placement, ValuePlacement::Implied);
    assert_eq!(f.values[multi.index()].placement, ValuePlacement::Explicit);
    assert_eq!(f.values[ret.index()].placement, ValuePlacement::Implied);
}

#[test]
fn synthetic_cff_unflattening_preserves_verify() {
    // entry(0) -> dispatch(1) switching on state phi:
    //   1 -> bb_a(2): acc = x + 1; state = 2; jump dispatch(1)
    //   2 -> bb_b(3): acc = acc * 3; state = 3; jump dispatch(1)
    //   3 -> bb_c(4): return acc
    //   default -> bb_c(4)
    let mut f = empty_func("cff");
    let r = AddrRange::new(RAM, 0x1000, 0x1020).unwrap();
    let x = add_param(&mut f, 64, "x");
    let c_s1 = f.const_expr(32, 1);
    let s_init = assign(&mut f, BlockId(0), 32, c_s1);
    f.blocks.get_mut(&BlockId(0)).unwrap().term = Terminator::Jump(BlockId(1));

    let s_phi = f.alloc_value(ValueInfo::new(32, ValueOrigin::Phi(BlockId(1))));
    let a_phi = f.alloc_value(ValueInfo::new(64, ValueOrigin::Phi(BlockId(1))));

    // Pre-create blocks 2, 3, 4.
    for id in [1u64, 2, 3, 4] {
        f.blocks.insert(
            BlockId(id),
            MidBlock {
                id: BlockId(id),
                phis: Vec::new(),
                mem_phi: None,
                effects: Vec::new(),
                term: Terminator::Trap("init".into()),
                origin_range: r,
                is_internal: false,
            },
        );
    }

    let ex = f.value_expr(x);
    let one = f.const_expr(64, 1);
    let e_a1 = bin(&mut f, BinaryOp::Add, 64, ex, one);
    let a1 = assign(&mut f, BlockId(2), 64, e_a1);
    let c_s2 = f.const_expr(32, 2);
    let s2 = assign(&mut f, BlockId(2), 32, c_s2);
    f.blocks.get_mut(&BlockId(2)).unwrap().term = Terminator::Jump(BlockId(1));

    let ea_phi = f.value_expr(a_phi);
    let three = f.const_expr(64, 3);
    let e_a2 = bin(&mut f, BinaryOp::Mul, 64, ea_phi, three);
    let a2 = assign(&mut f, BlockId(3), 64, e_a2);
    let c_s3 = f.const_expr(32, 3);
    let s3 = assign(&mut f, BlockId(3), 32, c_s3);
    f.blocks.get_mut(&BlockId(3)).unwrap().term = Terminator::Jump(BlockId(1));

    let eret = f.value_expr(a_phi);
    f.blocks.get_mut(&BlockId(4)).unwrap().term = Terminator::Return(vec![eret]);
    f.returns.push(a_phi);

    let mut cases = BTreeMap::new();
    cases.insert(1, BlockId(2));
    cases.insert(2, BlockId(3));
    cases.insert(3, BlockId(4));
    let es_phi = f.value_expr(s_phi);
    {
        let disp = f.blocks.get_mut(&BlockId(1)).unwrap();
        disp.phis.push(PhiNode {
            dst: s_phi,
            incoming: vec![(BlockId(0), s_init), (BlockId(2), s2), (BlockId(3), s3)],
        });
        disp.phis.push(PhiNode {
            dst: a_phi,
            incoming: vec![(BlockId(0), x), (BlockId(2), a1), (BlockId(3), a2)],
        });
        disp.term = Terminator::Switch {
            val: es_phi,
            cases,
            default: BlockId(4),
        };
    }
    f.verify().unwrap();

    let res = unflatten_cff(&mut f, &CffConfig::default()).unwrap();
    f.verify().unwrap();
    assert_eq!(res.dispatchers_unflattened, 1);
    assert!(res.edges_rewired >= 3);
    assert!(
        !f.blocks.contains_key(&BlockId(1)),
        "dispatcher block must be pruned"
    );
    assert_eq!(f.blocks[&BlockId(0)].term, Terminator::Jump(BlockId(2)));
    assert_eq!(f.blocks[&BlockId(2)].term, Terminator::Jump(BlockId(3)));
    assert_eq!(f.blocks[&BlockId(3)].term, Terminator::Jump(BlockId(4)));
}

#[test]
fn trunc_insert_and_structural_bitand_self_fold() {
    let mut f = empty_func("subreg_fold");
    let old = add_param(&mut f, 64, "old");
    let x32 = add_param(&mut f, 32, "x32");
    let e_old = f.value_expr(old);
    let e_x = f.value_expr(x32);
    let ins = f.alloc_expr(PureExpr::Insert {
        low_bit: 0,
        bits: 64,
        dst: e_old,
        src: e_x,
    });
    let merged = assign(&mut f, BlockId(0), 64, ins);
    let e_m1 = f.value_expr(merged);
    let tr = f.alloc_expr(PureExpr::Cast {
        bits: 32,
        kind: CastKind::Trunc,
        src: e_m1,
    });
    let v_tr = assign(&mut f, BlockId(0), 32, tr);

    // `test eax, eax` with distinct ExprIds for the same ValueId extract.
    let e_o1 = f.value_expr(old);
    let e_o2 = f.value_expr(old);
    let ext1 = f.alloc_expr(PureExpr::Extract {
        low_bit: 0,
        bits: 32,
        src: e_o1,
    });
    let ext2 = f.alloc_expr(PureExpr::Extract {
        low_bit: 0,
        bits: 32,
        src: e_o2,
    });
    let self_and = bin(&mut f, BinaryOp::BitAnd, 32, ext1, ext2);
    let v_and = assign(&mut f, BlockId(0), 32, self_and);

    let er1 = f.value_expr(v_tr);
    let er2 = f.value_expr(v_and);
    f.blocks.get_mut(&BlockId(0)).unwrap().term = Terminator::Return(vec![er1, er2]);
    f.returns.extend([v_tr, v_and]);
    f.verify().unwrap();

    let cfg = OptConfig {
        enable_egraph: false,
        ..Default::default()
    };
    optimize_func(&mut f, &cfg).unwrap();
    f.verify().unwrap();

    let Terminator::Return(ref rets) = f.blocks[&BlockId(0)].term else {
        panic!("expected Return");
    };
    assert_eq!(f.exprs[rets[0].index()], PureExpr::Value(x32));
    // `v_and` must be a direct Extract, not BitAnd.
    let has_bitand = f.blocks[&BlockId(0)].effects.iter().any(|&eid| {
        matches!(
            f.effects[eid.index()],
            EffectOp::Assign { expr, .. }
                if matches!(f.exprs[expr.index()], PureExpr::Binary { op: BinaryOp::BitAnd, .. })
        )
    });
    assert!(
        !has_bitand,
        "BitAnd(Extract(x), Extract(x)) must fold to Extract(x)"
    );
}

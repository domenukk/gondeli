//! Offline unit tests for Gondeli v2-Ultra IR passes: BST CFF unflattening (balanced, signed,
//! and side-effect safety) and arithmetic idioms (split 32-bit magic div, multiply folding).

use std::collections::BTreeMap;

use gndli_core::{AddrRange, Address, AddressSpaceId, DEFAULT_RAM_SPACE};
use gndli_ir::{
    BinaryOp, BlockId, CastKind, CffConfig, EffectOp, ExprId, MemVer, MidBlock, MidFunc, OptConfig,
    PhiNode, PureExpr, Terminator, ValueId, ValueInfo, ValueOrigin, optimize_func, unflatten_cff,
};

const RAM: AddressSpaceId = DEFAULT_RAM_SPACE;
const REG: AddressSpaceId = AddressSpaceId(1);
const CONST: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);

fn mk_func(name: &str) -> MidFunc {
    let mut f = MidFunc {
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
        blocks: BTreeMap::new(),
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
    };
    add_bb(&mut f, 0);
    f
}

fn add_bb(f: &mut MidFunc, id: u32) -> BlockId {
    let bb = BlockId(u64::from(id));
    f.blocks.insert(
        bb,
        MidBlock {
            id: bb,
            phis: Vec::new(),
            mem_phi: None,
            effects: Vec::new(),
            term: Terminator::Return(Vec::new()),
            origin_range: AddrRange::new(
                RAM,
                0x1000 + u64::from(id) * 0x10,
                0x1010 + u64::from(id) * 0x10,
            )
            .unwrap(),
            is_internal: false,
        },
    );
    bb
}

fn def_assign(f: &mut MidFunc, bb: BlockId, bits: u16, expr: ExprId) -> ValueId {
    let v = f.alloc_value(ValueInfo::new(bits, ValueOrigin::Synthetic));
    let eid = f.alloc_effect(EffectOp::Assign { dst: v, expr }, None);
    f.values[v.index()].origin = ValueOrigin::Effect(eid);
    f.blocks.get_mut(&bb).unwrap().effects.push(eid);
    v
}

#[test]
fn bst_cff_balanced_unflattens_and_verifies() {
    // 4-state balanced BST dispatcher:
    //   bb0 (entry): s=10, acc=1 -> bb1
    //   bb1 (header): s_phi, acc_phi; if s <= 20 -> bb2 else bb3
    //   bb2: if s == 10 -> bb10 else bb20
    //   bb3: if s == 30 -> bb30 else bb_exit (40)
    //   bb10: acc = acc + 5; s = 30 -> bb1
    //   bb30: acc = acc * 3; s = 20 -> bb1
    //   bb20: acc = acc + 2; s = 40 -> bb1
    //   bb_exit: return acc
    let mut f = mk_func("balanced_bst");
    let b0 = BlockId(0);
    let b1 = add_bb(&mut f, 1);
    let b2 = add_bb(&mut f, 2);
    let b3 = add_bb(&mut f, 3);
    let b10 = add_bb(&mut f, 10);
    let b20 = add_bb(&mut f, 20);
    let b30 = add_bb(&mut f, 30);
    let bexit = add_bb(&mut f, 40);

    let s0 = f.const_expr(32, 10);
    let sv0 = def_assign(&mut f, b0, 32, s0);
    let a0 = f.const_expr(32, 1);
    let av0 = def_assign(&mut f, b0, 32, a0);
    f.blocks.get_mut(&b0).unwrap().term = Terminator::Jump(b1);

    let s_phi = f.alloc_value(ValueInfo::new(32, ValueOrigin::Phi(b1)));
    let a_phi = f.alloc_value(ValueInfo::new(32, ValueOrigin::Phi(b1)));
    let es = f.value_expr(s_phi);
    let ea = f.value_expr(a_phi);
    let c20 = f.const_expr(32, 20);
    let cmp1 = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::ULe,
        bits: 1,
        lhs: es,
        rhs: c20,
    });
    f.blocks.get_mut(&b1).unwrap().term = Terminator::Branch {
        cond: cmp1,
        then_bb: b2,
        else_bb: b3,
    };

    let c10 = f.const_expr(32, 10);
    let cmp2 = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Eq,
        bits: 1,
        lhs: es,
        rhs: c10,
    });
    f.blocks.get_mut(&b2).unwrap().term = Terminator::Branch {
        cond: cmp2,
        then_bb: b10,
        else_bb: b20,
    };

    let c30 = f.const_expr(32, 30);
    let cmp3 = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Eq,
        bits: 1,
        lhs: es,
        rhs: c30,
    });
    f.blocks.get_mut(&b3).unwrap().term = Terminator::Branch {
        cond: cmp3,
        then_bb: b30,
        else_bb: bexit,
    };

    let c5 = f.const_expr(32, 5);
    let add5 = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Add,
        bits: 32,
        lhs: ea,
        rhs: c5,
    });
    let av10 = def_assign(&mut f, b10, 32, add5);
    let sv10 = def_assign(&mut f, b10, 32, c30);
    f.blocks.get_mut(&b10).unwrap().term = Terminator::Jump(b1);

    let c2 = f.const_expr(32, 2);
    let add2 = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Add,
        bits: 32,
        lhs: ea,
        rhs: c2,
    });
    let av20 = def_assign(&mut f, b20, 32, add2);
    let c40 = f.const_expr(32, 40);
    let sv20 = def_assign(&mut f, b20, 32, c40);
    f.blocks.get_mut(&b20).unwrap().term = Terminator::Jump(b1);

    let c3 = f.const_expr(32, 3);
    let mul3 = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Mul,
        bits: 32,
        lhs: ea,
        rhs: c3,
    });
    let av30 = def_assign(&mut f, b30, 32, mul3);
    let sv30 = def_assign(&mut f, b30, 32, c20);
    f.blocks.get_mut(&b30).unwrap().term = Terminator::Jump(b1);

    f.blocks.get_mut(&bexit).unwrap().term = Terminator::Return(vec![ea]);
    f.returns.push(a_phi);
    f.blocks.get_mut(&b1).unwrap().phis = vec![
        PhiNode {
            dst: s_phi,
            incoming: vec![(b0, sv0), (b10, sv10), (b20, sv20), (b30, sv30)],
        },
        PhiNode {
            dst: a_phi,
            incoming: vec![(b0, av0), (b10, av10), (b20, av20), (b30, av30)],
        },
    ];
    f.verify().unwrap();

    let res = unflatten_cff(
        &mut f,
        &CffConfig {
            min_cases: 2,
            force: true,
            ..CffConfig::default()
        },
    )
    .unwrap();
    assert_eq!(res.dispatchers_unflattened, 1);
    assert!(
        res.blocks_pruned >= 3,
        "expected dispatcher blocks pruned, got {res:?}"
    );
    f.verify().unwrap();
}

#[test]
fn bst_cff_rejects_side_effecting_dispatcher() {
    let mut f = mk_func("impure_bst");
    let b0 = BlockId(0);
    let b1 = add_bb(&mut f, 1);
    let b2 = add_bb(&mut f, 2);
    let b10 = add_bb(&mut f, 10);
    let bexit = add_bb(&mut f, 40);

    let c10 = f.const_expr(32, 10);
    let sv0 = def_assign(&mut f, b0, 32, c10);
    f.blocks.get_mut(&b0).unwrap().term = Terminator::Jump(b1);

    let s_phi = f.alloc_value(ValueInfo::new(32, ValueOrigin::Phi(b1)));
    let es = f.value_expr(s_phi);
    let c20 = f.const_expr(32, 20);
    // Side-effecting Store inside dispatcher header `b1` MUST block unflattening!
    let addr = f.const_expr(64, 0x2000);
    let out_m = f.alloc_mem();
    let st = f.alloc_effect(
        EffectOp::Store {
            out_mem: out_m,
            in_mem: f.entry_mem,
            space: RAM,
            addr,
            val: es,
            size: 4,
            volatile: false,
        },
        None,
    );
    f.blocks.get_mut(&b1).unwrap().effects.push(st);
    let cmp1 = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::ULe,
        bits: 1,
        lhs: es,
        rhs: c20,
    });
    f.blocks.get_mut(&b1).unwrap().term = Terminator::Branch {
        cond: cmp1,
        then_bb: b2,
        else_bb: bexit,
    };
    let cmp2 = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Eq,
        bits: 1,
        lhs: es,
        rhs: c10,
    });
    f.blocks.get_mut(&b2).unwrap().term = Terminator::Branch {
        cond: cmp2,
        then_bb: b10,
        else_bb: bexit,
    };
    let c30 = f.const_expr(32, 30);
    let sv10 = def_assign(&mut f, b10, 32, c30);
    f.blocks.get_mut(&b10).unwrap().term = Terminator::Jump(b1);
    f.blocks.get_mut(&bexit).unwrap().term = Terminator::Return(vec![es]);
    f.blocks.get_mut(&b1).unwrap().phis = vec![PhiNode {
        dst: s_phi,
        incoming: vec![(b0, sv0), (b10, sv10)],
    }];

    let res = unflatten_cff(
        &mut f,
        &CffConfig {
            min_cases: 1,
            force: true,
            ..CffConfig::default()
        },
    )
    .unwrap();
    assert_eq!(res.dispatchers_unflattened, 0);
}

#[test]
fn mul_and_split_magic_div_idioms_fold() {
    let mut f = mk_func("idioms");
    let x = f.alloc_value(ValueInfo::new(32, ValueOrigin::Param(0)));
    f.params.push(x);
    let ex = f.value_expr(x);
    let sh5 = f.const_expr(32, 5);
    let shifted = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Shl,
        bits: 32,
        lhs: ex,
        rhs: sh5,
    });
    let mul33 = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Add,
        bits: 32,
        lhs: shifted,
        rhs: ex,
    });
    let r1 = def_assign(&mut f, BlockId(0), 32, mul33);

    // Split 32-bit unsigned div by 5: Trunc(32, (ZExt(x) * 0xcccccccd) >> 32) >> 2.
    let zx = f.alloc_expr(PureExpr::Cast {
        bits: 64,
        kind: CastKind::ZExt,
        src: ex,
    });
    let magic = f.const_expr(64, 0xcccc_cccd);
    let prod = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Mul,
        bits: 64,
        lhs: zx,
        rhs: magic,
    });
    let c32 = f.const_expr(64, 32);
    let hi = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::LShr,
        bits: 64,
        lhs: prod,
        rhs: c32,
    });
    let tr = f.alloc_expr(PureExpr::Cast {
        bits: 32,
        kind: CastKind::Trunc,
        src: hi,
    });
    let c2 = f.const_expr(32, 2);
    let q = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::LShr,
        bits: 32,
        lhs: tr,
        rhs: c2,
    });
    let r2 = def_assign(&mut f, BlockId(0), 32, q);

    let er1 = f.value_expr(r1);
    let er2 = f.value_expr(r2);
    let sum = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Add,
        bits: 32,
        lhs: er1,
        rhs: er2,
    });
    f.blocks.get_mut(&BlockId(0)).unwrap().term = Terminator::Return(vec![sum]);

    let cfg = OptConfig {
        enable_egraph: false,
        ..OptConfig::default()
    };
    let _stats = optimize_func(&mut f, &cfg).unwrap();
    let has_mul33 = f.exprs.iter().any(|e| matches!(e, PureExpr::Binary { op: BinaryOp::Mul, rhs, .. } if matches!(f.exprs[rhs.index()], PureExpr::Const { value: 33, .. })));
    let has_div5 = f.exprs.iter().any(|e| matches!(e, PureExpr::Binary { op: BinaryOp::UDiv, rhs, .. } if matches!(f.exprs[rhs.index()], PureExpr::Const { value: 5, .. })));
    assert!(has_mul33, "expected (x << 5) + x -> x * 33");
    assert!(has_div5, "expected split 32-bit magic div by 5 -> UDiv 5");
}

#[test]
fn warren_add_shift_magic_div_folds_and_rejects_invalid() {
    let build = |magic_val: u128| {
        let mut f = mk_func("wdiv");
        let x = f.alloc_value(ValueInfo::new(32, ValueOrigin::Param(0)));
        f.params.push(x);
        let ex = f.value_expr(x);
        let zx = f.alloc_expr(PureExpr::Cast {
            bits: 64,
            kind: CastKind::ZExt,
            src: ex,
        });
        let m = f.const_expr(64, magic_val);
        let prod = f.alloc_expr(PureExpr::Binary {
            op: BinaryOp::Mul,
            bits: 64,
            lhs: zx,
            rhs: m,
        });
        let c32 = f.const_expr(64, 32);
        let hi = f.alloc_expr(PureExpr::Binary {
            op: BinaryOp::LShr,
            bits: 64,
            lhs: prod,
            rhs: c32,
        });
        let t = f.alloc_expr(PureExpr::Cast {
            bits: 32,
            kind: CastKind::Trunc,
            src: hi,
        });
        let diff = f.alloc_expr(PureExpr::Binary {
            op: BinaryOp::Sub,
            bits: 32,
            lhs: ex,
            rhs: t,
        });
        let c1 = f.const_expr(32, 1);
        let half = f.alloc_expr(PureExpr::Binary {
            op: BinaryOp::LShr,
            bits: 32,
            lhs: diff,
            rhs: c1,
        });
        let sum = f.alloc_expr(PureExpr::Binary {
            op: BinaryOp::Add,
            bits: 32,
            lhs: half,
            rhs: t,
        });
        let c4 = f.const_expr(32, 4);
        let q = f.alloc_expr(PureExpr::Binary {
            op: BinaryOp::LShr,
            bits: 32,
            lhs: sum,
            rhs: c4,
        });
        f.blocks.get_mut(&BlockId(0)).unwrap().term = Terminator::Return(vec![q]);
        let cfg = OptConfig {
            enable_egraph: false,
            ..OptConfig::default()
        };
        let _stats = optimize_func(&mut f, &cfg).unwrap();
        f
    };
    let ok_f = build(0x0842_1085);
    assert!(
        ok_f.exprs.iter().any(|e| matches!(
            e,
            PureExpr::Binary { op: BinaryOp::UDiv, rhs, .. }
                if matches!(ok_f.exprs[rhs.index()], PureExpr::Const { value: 31, .. })
        )),
        "expected Warren add-shift 0x08421085 >> 4 to fold to UDiv 31"
    );
    let bad_f = build(0x0842_1086);
    assert!(
        !bad_f.exprs.iter().any(|e| matches!(
            e,
            PureExpr::Binary {
                op: BinaryOp::UDiv,
                ..
            }
        )),
        "invalid add-shift multiplier 0x08421086 must not fold to UDiv"
    );
}

#[test]
fn implied_value_depth_cap_breaks_long_chains() {
    let mut f = mk_func("long_chain");
    let x = f.alloc_value(ValueInfo::new(32, ValueOrigin::Param(0)));
    f.params.push(x);
    let c31 = f.const_expr(32, 31);
    let mut cur = x;
    let mut chain = Vec::new();
    for i in 0..40u128 {
        let ec = f.value_expr(cur);
        let mul = f.alloc_expr(PureExpr::Binary {
            op: BinaryOp::Mul,
            bits: 32,
            lhs: ec,
            rhs: c31,
        });
        let ci = f.const_expr(32, i + 1);
        let add = f.alloc_expr(PureExpr::Binary {
            op: BinaryOp::Add,
            bits: 32,
            lhs: mul,
            rhs: ci,
        });
        cur = def_assign(&mut f, BlockId(0), 32, add);
        chain.push(cur);
    }
    let er = f.value_expr(cur);
    f.blocks.get_mut(&BlockId(0)).unwrap().term = Terminator::Return(vec![er]);
    let _m = gndli_ir::merge_variables(&mut f).unwrap();
    let explicit_cnt = chain
        .iter()
        .filter(|v| !f.values[v.index()].is_implied())
        .count();
    assert!(
        explicit_cnt >= 2,
        "40-step chain must split into explicit locals to avoid lowering depth truncation (explicit={explicit_cnt})"
    );
}

#[test]
fn warren_magic_add_matches_extract_zero_of_lshr() {
    let mut f = mk_func("udiv31_extract");
    let x = f.alloc_value(ValueInfo::new(32, ValueOrigin::Param(0)));
    f.params.push(x);
    let ex = f.value_expr(x);
    let xz = f.alloc_expr(PureExpr::Cast {
        kind: CastKind::ZExt,
        bits: 64,
        src: ex,
    });
    let cm = f.const_expr(64, 0x0842_1085);
    let mul = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Mul,
        bits: 64,
        lhs: xz,
        rhs: cm,
    });
    let c32 = f.const_expr(64, 32);
    let hi64 = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::LShr,
        bits: 64,
        lhs: mul,
        rhs: c32,
    });
    let t = f.alloc_expr(PureExpr::Extract {
        low_bit: 0,
        bits: 32,
        src: hi64,
    });
    let sub = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Sub,
        bits: 32,
        lhs: ex,
        rhs: t,
    });
    let c1 = f.const_expr(32, 1);
    let half = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::LShr,
        bits: 32,
        lhs: sub,
        rhs: c1,
    });
    let sum = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Add,
        bits: 32,
        lhs: half,
        rhs: t,
    });
    let c4 = f.const_expr(32, 4);
    let q = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::LShr,
        bits: 32,
        lhs: sum,
        rhs: c4,
    });
    f.blocks.get_mut(&BlockId(0)).unwrap().term = Terminator::Return(vec![q]);
    let cfg = OptConfig {
        enable_egraph: false,
        ..OptConfig::default()
    };
    let _stats = optimize_func(&mut f, &cfg).unwrap();
    assert!(
        f.exprs.iter().any(|e| matches!(
            e,
            PureExpr::Binary { op: BinaryOp::UDiv, rhs, .. }
                if matches!(f.exprs[rhs.index()], PureExpr::Const { value: 31, .. })
        )),
        "expected Extract(0,32) of LShr(mul,32) Warren add-shift to fold to UDiv 31"
    );
}

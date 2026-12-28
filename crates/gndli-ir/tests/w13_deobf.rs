//! Wave-13 integration tests for IR MBA/e-graph fixes, bounded pure-Rust SiMBA linear-MBA
//! simplification, and CFF unflattening improvements.

use std::collections::BTreeMap;

use gndli_core::{AddrRange, Address, AddressSpaceId, DEFAULT_RAM_SPACE};
use gndli_ir::{
    BinaryOp, BlockId, CastKind, CffConfig, EffectOp, EgraphConfig, ExprId, IrDiagnosticKind,
    MAX_SIMBA_VARS, MemVer, MidBlock, MidFunc, OptConfig, PhiNode, PureExpr, SimbaConfig,
    Terminator, UnaryOp, ValueId, ValueInfo, ValueOrigin, bit_mask, mask_u128, optimize_func,
    run_egraph_pass, run_simba_pass, simplify_expr_egraph, simplify_expr_simba, unflatten_cff,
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
    let _entry = add_bb(&mut f, 0);
    f
}

fn add_bb(f: &mut MidFunc, id: u32) -> BlockId {
    let bb = BlockId(u64::from(id));
    let _prev = f.blocks.insert(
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
            .expect("valid block range"),
            is_internal: false,
        },
    );
    bb
}

fn add_param(f: &mut MidFunc, bits: u16) -> ValueId {
    let idx = f.params.len();
    let v = f.alloc_value(ValueInfo::new(bits, ValueOrigin::Param(idx)));
    f.params.push(v);
    v
}

fn def_assign(f: &mut MidFunc, bb: BlockId, bits: u16, expr: ExprId) -> ValueId {
    let v = f.alloc_value(ValueInfo::new(bits, ValueOrigin::Synthetic));
    let eid = f.alloc_effect(EffectOp::Assign { dst: v, expr }, None);
    f.values[v.index()].origin = ValueOrigin::Effect(eid);
    f.blocks.get_mut(&bb).expect("block").effects.push(eid);
    v
}

fn bin(f: &mut MidFunc, op: BinaryOp, bits: u16, lhs: ExprId, rhs: ExprId) -> ExprId {
    f.alloc_expr(PureExpr::Binary { op, bits, lhs, rhs })
}

fn un(f: &mut MidFunc, op: UnaryOp, bits: u16, arg: ExprId) -> ExprId {
    f.alloc_expr(PureExpr::Unary { op, bits, arg })
}

fn eval_expr(f: &MidFunc, id: ExprId, env: &BTreeMap<ValueId, u128>) -> u128 {
    match f.exprs[id.index()] {
        PureExpr::Const { bits, value } => mask_u128(value, bits),
        PureExpr::Value(v) => {
            if let Some(&val) = env.get(&v) {
                return mask_u128(val, f.values[v.index()].bits);
            }
            for eff in &f.effects {
                if let EffectOp::Assign { dst, expr } = *eff
                    && dst == v
                {
                    return eval_expr(f, expr, env);
                }
            }
            panic!("unbound value {v}");
        }
        PureExpr::Unary { op, bits, arg } => {
            let a = eval_expr(f, arg, env);
            match op {
                UnaryOp::BitNot => (!a) & bit_mask(bits),
                UnaryOp::Neg => a.wrapping_neg() & bit_mask(bits),
                UnaryOp::BoolNot => u128::from(a == 0),
                other => panic!("unexpected unary op {other:?}"),
            }
        }
        PureExpr::Binary { op, bits, lhs, rhs } => {
            let l = eval_expr(f, lhs, env);
            let r = eval_expr(f, rhs, env);
            let m = bit_mask(bits);
            match op {
                BinaryOp::Add => l.wrapping_add(r) & m,
                BinaryOp::Sub => l.wrapping_sub(r) & m,
                BinaryOp::Mul => l.wrapping_mul(r) & m,
                BinaryOp::Shl => l.wrapping_shl(r as u32) & m,
                BinaryOp::BitAnd => (l & r) & m,
                BinaryOp::BitOr => (l | r) & m,
                BinaryOp::BitXor => (l ^ r) & m,
                other => panic!("unexpected binary op {other:?}"),
            }
        }
        ref other => panic!("unexpected expr {other:?}"),
    }
}

#[test]
fn egraph_tree_cost_handles_shared_dag_subexpressions() {
    let mut f = mk_func("shared_dag_mba");
    let b0 = BlockId(0);
    let vx = add_param(&mut f, 32);
    let vy = add_param(&mut f, 32);
    let ex = f.value_expr(vx);
    let ey = f.value_expr(vy);

    // Build `(x ^ y) + ((x & y) + (x & y))` reusing the exact same `ExprId` for `(x & y)` so
    // the memoized DAG has fewer unique nodes than the expanded tree `AstSize`.
    let e_and = bin(&mut f, BinaryOp::BitAnd, 32, ex, ey);
    let e_xor = bin(&mut f, BinaryOp::BitXor, 32, ex, ey);
    let e_2and = bin(&mut f, BinaryOp::Add, 32, e_and, e_and);
    let root = bin(&mut f, BinaryOp::Add, 32, e_xor, e_2and);
    let out = def_assign(&mut f, b0, 32, root);
    f.returns.push(out);

    let res = simplify_expr_egraph(&mut f, root, &EgraphConfig::default());
    assert!(
        res.simplified,
        "expected shared-DAG MBA to simplify (before={}, after={})",
        res.before_cost, res.after_cost
    );
    assert!(res.after_cost < res.before_cost);
    for x in [0u128, 1, 0x5555_aaaa, 0xffff_ffff, 0x1234_5678] {
        for y in [0u128, 1, 0xaaaa_5555, 0xffff_ffff, 0x9abc_def0] {
            let env = BTreeMap::from([(vx, x), (vy, y)]);
            assert_eq!(
                eval_expr(&f, res.expr, &env),
                x.wrapping_add(y) & bit_mask(32)
            );
        }
    }
}

#[test]
fn egraph_is_worth_saturating_admits_two_op_identities() {
    let mut f = mk_func("two_op_identities");
    let b0 = BlockId(0);
    let vx = add_param(&mut f, 32);
    let vy = add_param(&mut f, 32);
    let ex = f.value_expr(vx);
    let ey = f.value_expr(vy);
    let one = f.const_expr(32, 1);

    let not_x = un(&mut f, UnaryOp::BitNot, 32, ex);
    let e1 = bin(&mut f, BinaryOp::Add, 32, not_x, one); // ~x + 1 -> -x
    let e2 = un(&mut f, UnaryOp::BitNot, 32, not_x); // ~(~x) -> x
    let e3 = bin(&mut f, BinaryOp::BitAnd, 32, ex, not_x); // x & ~x -> 0
    let neg_y = un(&mut f, UnaryOp::Neg, 32, ey);
    let e4 = bin(&mut f, BinaryOp::Add, 32, ex, neg_y); // x + (-y) -> x - y

    let r1 = def_assign(&mut f, b0, 32, e1);
    let r2 = def_assign(&mut f, b0, 32, e2);
    let r3 = def_assign(&mut f, b0, 32, e3);
    let r4 = def_assign(&mut f, b0, 32, e4);
    f.returns.extend([r1, r2, r3, r4]);

    let hits = run_egraph_pass(&mut f, &EgraphConfig::default());
    assert_eq!(hits, 4, "all four 2-op identities should be simplified");

    let env = BTreeMap::from([(vx, 0x1234_5678u128), (vy, 0x00ab_cdefu128)]);
    let mask = bit_mask(32);
    let effs: Vec<ExprId> = f.blocks[&b0]
        .effects
        .iter()
        .map(|eid| match f.effects[eid.index()] {
            EffectOp::Assign { expr, .. } => expr,
            _ => panic!("expected assign"),
        })
        .collect();
    assert_eq!(
        eval_expr(&f, effs[0], &env),
        (0x1234_5678u128).wrapping_neg() & mask
    );
    assert_eq!(eval_expr(&f, effs[1], &env), 0x1234_5678u128);
    assert_eq!(eval_expr(&f, effs[2], &env), 0);
    assert_eq!(
        eval_expr(&f, effs[3], &env),
        (0x1234_5678u128).wrapping_sub(0x00ab_cdefu128) & mask
    );
    assert!(f.verify().is_ok());
}

#[test]
fn egraph_branch_decrements_remaining_exprs_budget() {
    let mut f = mk_func("branch_budget");
    let sink = add_bb(&mut f, 200);
    // Create 70 chained blocks each branching on a distinct `~(~p_i)` condition (> 64 cap).
    for i in 0u32..70 {
        let bb = if i == 0 {
            BlockId(0)
        } else {
            BlockId(u64::from(i))
        };
        let next = if i + 1 < 70 {
            add_bb(&mut f, i + 1)
        } else {
            sink
        };
        let vp = add_param(&mut f, 8);
        let ep = f.value_expr(vp);
        let n1 = un(&mut f, UnaryOp::BitNot, 8, ep);
        let n2 = un(&mut f, UnaryOp::BitNot, 8, n1);
        f.blocks.get_mut(&bb).expect("bb").term = Terminator::Branch {
            cond: n2,
            then_bb: next,
            else_bb: sink,
        };
    }

    let simplified = run_egraph_pass(&mut f, &EgraphConfig::default());
    assert!(
        simplified <= 64,
        "branch conditions must respect 64-expr per-function budget, simplified={simplified}"
    );
    assert!(
        f.diagnostics
            .iter()
            .any(|d| d.kind == IrDiagnosticKind::RewriteBudgetExhausted),
        "expected RewriteBudgetExhausted diagnostic once branch budget is hit"
    );
}

#[test]
fn simba_exhaustive_2var_and_3var_soundness() {
    // 2-variable linear MBA identities verified exhaustively on all 4-bit inputs (256 pairs)
    // and across diverse 8-bit values.
    let mut f = mk_func("simba_2var");
    let b0 = BlockId(0);
    let vx = add_param(&mut f, 8);
    let vy = add_param(&mut f, 8);
    let ex = f.value_expr(vx);
    let ey = f.value_expr(vy);

    let c2 = f.const_expr(8, 2);
    let c3 = f.const_expr(8, 3);
    let c5 = f.const_expr(8, 5);
    let c6 = f.const_expr(8, 6);
    let c10 = f.const_expr(8, 10);
    let c4 = f.const_expr(8, 4);

    let x_xor_y = bin(&mut f, BinaryOp::BitXor, 8, ex, ey);
    let x_and_y = bin(&mut f, BinaryOp::BitAnd, 8, ex, ey);
    let x_or_y = bin(&mut f, BinaryOp::BitOr, 8, ex, ey);
    let not_y = un(&mut f, UnaryOp::BitNot, 8, ey);

    // 1. `3*(x ^ y) + 6*(x & y) - 2*x - 2*y == x + y`
    let t1 = bin(&mut f, BinaryOp::Mul, 8, c3, x_xor_y);
    let t2 = bin(&mut f, BinaryOp::Mul, 8, c6, x_and_y);
    let t3 = bin(&mut f, BinaryOp::Mul, 8, c2, ex);
    let t4 = bin(&mut f, BinaryOp::Mul, 8, c2, ey);
    let s1 = bin(&mut f, BinaryOp::Add, 8, t1, t2);
    let s2 = bin(&mut f, BinaryOp::Sub, 8, s1, t3);
    let mba_add = bin(&mut f, BinaryOp::Sub, 8, s2, t4);

    // 2. `(x | y) - (x & ~y) == y`
    let x_and_ny = bin(&mut f, BinaryOp::BitAnd, 8, ex, not_y);
    let mba_y = bin(&mut f, BinaryOp::Sub, 8, x_or_y, x_and_ny);

    // 3. `5*(x ^ y) + 10*(x & y) - 4*x - 4*y == x + y`
    let u1 = bin(&mut f, BinaryOp::Mul, 8, c5, x_xor_y);
    let u2 = bin(&mut f, BinaryOp::Mul, 8, c10, x_and_y);
    let u3 = bin(&mut f, BinaryOp::Mul, 8, c4, ex);
    let u4 = bin(&mut f, BinaryOp::Mul, 8, c4, ey);
    let u5 = bin(&mut f, BinaryOp::Add, 8, u1, u2);
    let u6 = bin(&mut f, BinaryOp::Sub, 8, u5, u3);
    let mba_add2 = bin(&mut f, BinaryOp::Sub, 8, u6, u4);

    // 4. `((x | y) + (x & y)) - ((x ^ y) + 2*(x & y)) == 0`
    let lhs_z = bin(&mut f, BinaryOp::Add, 8, x_or_y, x_and_y);
    let two_and = bin(&mut f, BinaryOp::Mul, 8, c2, x_and_y);
    let rhs_z = bin(&mut f, BinaryOp::Add, 8, x_xor_y, two_and);
    let mba_zero = bin(&mut f, BinaryOp::Sub, 8, lhs_z, rhs_z);

    let cfg = SimbaConfig::default();
    let cases = [mba_add, mba_y, mba_add2, mba_zero];
    let mut simplified_exprs = Vec::new();
    for root in cases {
        let res = simplify_expr_simba(&mut f, root, &cfg);
        assert!(
            res.simplified && res.after_cost < res.before_cost,
            "expected SiMBA simplification: before={} after={}",
            res.before_cost,
            res.after_cost
        );
        let _d = def_assign(&mut f, b0, 8, res.expr);
        simplified_exprs.push((root, res.expr));
    }

    // Exhaustive over all 65,536 (x, y) pairs in 8-bit arithmetic!
    for x in 0u128..256 {
        for y in 0u128..256 {
            let env = BTreeMap::from([(vx, x), (vy, y)]);
            for &(orig, simp) in &simplified_exprs {
                assert_eq!(eval_expr(&f, orig, &env), eval_expr(&f, simp, &env));
            }
        }
    }

    // 3-variable identity on 4-bit exhaustive (4,096 triples):
    // `(x ^ y ^ z) + 2*((x & y) | (y & z) | (x & z)) == x + y + z`
    let mut f3 = mk_func("simba_3var");
    let va = add_param(&mut f3, 4);
    let vb = add_param(&mut f3, 4);
    let vc = add_param(&mut f3, 4);
    let (ea, eb, ec) = (f3.value_expr(va), f3.value_expr(vb), f3.value_expr(vc));
    let xor_ab = bin(&mut f3, BinaryOp::BitXor, 4, ea, eb);
    let xor_abc = bin(&mut f3, BinaryOp::BitXor, 4, xor_ab, ec);
    let ab = bin(&mut f3, BinaryOp::BitAnd, 4, ea, eb);
    let bc = bin(&mut f3, BinaryOp::BitAnd, 4, eb, ec);
    let ac = bin(&mut f3, BinaryOp::BitAnd, 4, ea, ec);
    let maj0 = bin(&mut f3, BinaryOp::BitOr, 4, ab, bc);
    let maj = bin(&mut f3, BinaryOp::BitOr, 4, maj0, ac);
    let two4 = f3.const_expr(4, 2);
    let two_maj = bin(&mut f3, BinaryOp::Mul, 4, two4, maj);
    let mba3 = bin(&mut f3, BinaryOp::Add, 4, xor_abc, two_maj);

    let res3 = simplify_expr_simba(&mut f3, mba3, &cfg);
    assert!(
        res3.simplified && res3.after_cost <= 5,
        "expected 3-var MBA to collapse to a + b + c (before={}, after={})",
        res3.before_cost,
        res3.after_cost
    );
    for a in 0u128..16 {
        for b in 0u128..16 {
            for c in 0u128..16 {
                let env = BTreeMap::from([(va, a), (vb, b), (vc, c)]);
                assert_eq!(eval_expr(&f3, mba3, &env), eval_expr(&f3, res3.expr, &env));
            }
        }
    }
}

#[test]
fn simba_4var_bounds_and_opt_config_wiring() {
    assert_eq!(MAX_SIMBA_VARS, 4);
    let mut f = mk_func("simba_4var_and_wired");
    let b0 = BlockId(0);
    let v0 = add_param(&mut f, 32);
    let v1 = add_param(&mut f, 32);
    let v2 = add_param(&mut f, 32);
    let v3 = add_param(&mut f, 32);
    let (e0, e1, e2, e3) = (
        f.value_expr(v0),
        f.value_expr(v1),
        f.value_expr(v2),
        f.value_expr(v3),
    );
    let c2 = f.const_expr(32, 2);

    // 4-var: `((v0 ^ v1) + 2*(v0 & v1)) + ((v2 | v3) + (v2 & v3)) == v0 + v1 + v2 + v3`
    let p01_xor = bin(&mut f, BinaryOp::BitXor, 32, e0, e1);
    let p01_and = bin(&mut f, BinaryOp::BitAnd, 32, e0, e1);
    let p01_2and = bin(&mut f, BinaryOp::Mul, 32, c2, p01_and);
    let sum01 = bin(&mut f, BinaryOp::Add, 32, p01_xor, p01_2and);
    let p23_or = bin(&mut f, BinaryOp::BitOr, 32, e2, e3);
    let p23_and = bin(&mut f, BinaryOp::BitAnd, 32, e2, e3);
    let sum23 = bin(&mut f, BinaryOp::Add, 32, p23_or, p23_and);
    let root4 = bin(&mut f, BinaryOp::Add, 32, sum01, sum23);
    let out = def_assign(&mut f, b0, 32, root4);
    f.returns.push(out);

    let mut f_disabled = f.clone();
    let _st_off = optimize_func(
        &mut f_disabled,
        &OptConfig {
            enable_egraph: false,
            ..OptConfig::default()
        },
    )
    .expect("opt disabled");

    let stats_on = optimize_func(
        &mut f,
        &OptConfig {
            enable_egraph: true,
            ..OptConfig::default()
        },
    )
    .expect("opt enabled");
    assert!(stats_on.exprs_simplified > 0);
    assert!(f.verify().is_ok());

    let simp_root = match f.effects[f.blocks[&b0].effects[0].index()] {
        EffectOp::Assign { expr, .. } => expr,
        _ => panic!("expected assign"),
    };
    let env = BTreeMap::from([
        (v0, 0x1111_2222u128),
        (v1, 0x3333_4444u128),
        (v2, 0x5555_6666u128),
        (v3, 0x7777_8888u128),
    ]);
    let expected = (0x1111_2222u128 + 0x3333_4444 + 0x5555_6666 + 0x7777_8888) & bit_mask(32);
    assert_eq!(eval_expr(&f, simp_root, &env), expected);

    // 5-variable flat linear MBA expression must stay safely untouched (bounded at MAX_SIMBA_VARS = 4).
    let mut f5 = mk_func("simba_5var_rejected");
    let b5 = BlockId(0);
    let vs: Vec<ValueId> = (0..5).map(|_| add_param(&mut f5, 32)).collect();
    let e5: Vec<ExprId> = vs.iter().map(|&v| f5.value_expr(v)).collect();
    let x01 = bin(&mut f5, BinaryOp::BitXor, 32, e5[0], e5[1]);
    let x012 = bin(&mut f5, BinaryOp::BitXor, 32, x01, e5[2]);
    let x0123 = bin(&mut f5, BinaryOp::BitXor, 32, x012, e5[3]);
    let x_all = bin(&mut f5, BinaryOp::BitXor, 32, x0123, e5[4]);
    let a01 = bin(&mut f5, BinaryOp::BitAnd, 32, e5[0], e5[1]);
    let a23 = bin(&mut f5, BinaryOp::BitAnd, 32, e5[2], e5[3]);
    let sum_a = bin(&mut f5, BinaryOp::Add, 32, a01, a23);
    let root5 = bin(&mut f5, BinaryOp::Add, 32, x_all, sum_a);
    let _o5 = def_assign(&mut f5, b5, 32, root5);
    assert_eq!(run_simba_pass(&mut f5, &SimbaConfig::default()), 0);
}

fn build_switch_cff_func(computed_updates: bool, branch_arm_pred: bool) -> MidFunc {
    // 3-state switch dispatcher:
    //   b0: state = 0x10 -> b1 (header)
    //   b1: switch state { 0x10 => b10, 0x20 => b20, 0x30 => b30, default => bexit }
    //   b10: next = (state ^ 0x30) or 0x20; jump or branch(cond ? b1 : bexit)
    //   b20: next = (state + 0x10) or 0x30 -> b1
    //   b30: next = 0x40 -> b1
    //   bexit: return
    let mut f = mk_func("switch_cff");
    let b0 = BlockId(0);
    let b1 = add_bb(&mut f, 1);
    let b10 = add_bb(&mut f, 10);
    let b20 = add_bb(&mut f, 20);
    let b30 = add_bb(&mut f, 30);
    let bexit = add_bb(&mut f, 40);

    let flag = add_param(&mut f, 1);
    let c10 = f.const_expr(32, 0x10);
    let c20 = f.const_expr(32, 0x20);
    let c30 = f.const_expr(32, 0x30);
    let c40 = f.const_expr(32, 0x40);
    let sv0 = def_assign(&mut f, b0, 32, c10);
    f.blocks.get_mut(&b0).expect("b0").term = Terminator::Jump(b1);

    let s_phi = f.alloc_value(ValueInfo::new(32, ValueOrigin::Phi(b1)));
    let es = f.value_expr(s_phi);
    f.blocks.get_mut(&b1).expect("b1").term = Terminator::Switch {
        val: es,
        cases: BTreeMap::from([(0x10, b10), (0x20, b20), (0x30, b30)]),
        default: bexit,
    };

    let sv10 = if computed_updates {
        let xor_e = bin(&mut f, BinaryOp::BitXor, 32, es, c30); // 0x10 ^ 0x30 = 0x20
        def_assign(&mut f, b10, 32, xor_e)
    } else {
        def_assign(&mut f, b10, 32, c20)
    };
    f.blocks.get_mut(&b10).expect("b10").term = if branch_arm_pred {
        Terminator::Branch {
            cond: f.value_expr(flag),
            then_bb: b1,
            else_bb: bexit,
        }
    } else {
        Terminator::Jump(b1)
    };

    let sv20 = if computed_updates {
        let add_e = bin(&mut f, BinaryOp::Add, 32, es, c10); // 0x20 + 0x10 = 0x30
        def_assign(&mut f, b20, 32, add_e)
    } else {
        def_assign(&mut f, b20, 32, c30)
    };
    f.blocks.get_mut(&b20).expect("b20").term = Terminator::Jump(b1);

    let sv30 = def_assign(&mut f, b30, 32, c40);
    f.blocks.get_mut(&b30).expect("b30").term = Terminator::Jump(b1);

    f.blocks.get_mut(&b1).expect("b1").phis.push(PhiNode {
        dst: s_phi,
        incoming: vec![(b0, sv0), (b10, sv10), (b20, sv20), (b30, sv30)],
    });
    f.blocks.get_mut(&bexit).expect("bexit").term = Terminator::Return(Vec::new());
    f.verify().expect("initial CFF IR must be valid");
    f
}

#[test]
fn cff_max_dispatchers_zero_is_noop() {
    let mut f = build_switch_cff_func(false, false);
    let before = f.clone();
    let cfg = CffConfig {
        max_dispatchers: 0,
        ..CffConfig::default()
    };
    let res = unflatten_cff(&mut f, &cfg).expect("unflatten_cff");
    assert_eq!(res.dispatchers_unflattened, 0);
    assert_eq!(res.edges_rewired, 0);
    assert_eq!(f.blocks.len(), before.blocks.len());
}

#[test]
fn cff_branch_arm_and_computed_state_updates() {
    // 1. Branch arm entering dispatcher header directly.
    let mut f_br = build_switch_cff_func(false, true);
    let res_br = unflatten_cff(&mut f_br, &CffConfig::default()).expect("unflatten branch arm");
    assert_eq!(res_br.dispatchers_unflattened, 1);
    assert!(res_br.edges_rewired >= 4);
    assert!(
        matches!(
            f_br.blocks[&BlockId(10)].term,
            Terminator::Branch {
                then_bb: BlockId(20),
                else_bb: BlockId(40),
                ..
            }
        ),
        "expected b10 branch arm to rewire directly to b20 while preserving else_bb=b40, got {:?}",
        f_br.blocks[&BlockId(10)].term
    );
    assert!(f_br.verify().is_ok());

    // 2. Computed state updates (`state ^ 0x30`, `state + 0x10`).
    let mut f_comp = build_switch_cff_func(true, false);
    let res_comp =
        unflatten_cff(&mut f_comp, &CffConfig::default()).expect("unflatten computed states");
    assert_eq!(res_comp.dispatchers_unflattened, 1);
    assert_eq!(res_comp.edges_rewired, 4);
    assert!(matches!(
        f_comp.blocks[&BlockId(10)].term,
        Terminator::Jump(BlockId(20))
    ));
    assert!(matches!(
        f_comp.blocks[&BlockId(20)].term,
        Terminator::Jump(BlockId(30))
    ));
    assert!(matches!(
        f_comp.blocks[&BlockId(30)].term,
        Terminator::Jump(BlockId(40))
    ));
    assert!(!f_comp.blocks.contains_key(&BlockId(1)));
    assert!(f_comp.verify().is_ok());
}

#[test]
fn cff_skips_unrewritable_loop_and_unflattens_second_dispatcher() {
    // Loop 1 (b1): Switch dispatcher whose incoming state values are opaque params (0 rewrites).
    // Loop 2 (b100): Valid 3-case constant-state CFF dispatcher reachable after Loop 1 exits.
    let mut f = mk_func("two_loops");
    let b0 = BlockId(0);
    let b1 = add_bb(&mut f, 1);
    let b2 = add_bb(&mut f, 2);
    let b3 = add_bb(&mut f, 3);
    let b4 = add_bb(&mut f, 4);
    let b50 = add_bb(&mut f, 50);
    let b100 = add_bb(&mut f, 100);
    let b110 = add_bb(&mut f, 110);
    let b120 = add_bb(&mut f, 120);
    let b130 = add_bb(&mut f, 130);
    let bexit = add_bb(&mut f, 200);

    let opaque0 = add_param(&mut f, 32);
    let opaque1 = add_param(&mut f, 32);
    let opaque2 = add_param(&mut f, 32);
    let opaque3 = add_param(&mut f, 32);

    f.blocks.get_mut(&b0).expect("b0").term = Terminator::Jump(b1);
    let phi1 = f.alloc_value(ValueInfo::new(32, ValueOrigin::Phi(b1)));
    let e_phi1 = f.value_expr(phi1);
    f.blocks.get_mut(&b1).expect("b1").term = Terminator::Switch {
        val: e_phi1,
        cases: BTreeMap::from([(1, b2), (2, b3), (3, b4)]),
        default: b50,
    };
    f.blocks.get_mut(&b2).expect("b2").term = Terminator::Jump(b1);
    f.blocks.get_mut(&b3).expect("b3").term = Terminator::Jump(b1);
    f.blocks.get_mut(&b4).expect("b4").term = Terminator::Jump(b1);
    f.blocks.get_mut(&b1).expect("b1").phis.push(PhiNode {
        dst: phi1,
        incoming: vec![(b0, opaque0), (b2, opaque1), (b3, opaque2), (b4, opaque3)],
    });

    // Loop 2 starts from b50 -> b100.
    let c1 = f.const_expr(32, 1);
    let c2 = f.const_expr(32, 2);
    let c3 = f.const_expr(32, 3);
    let c9 = f.const_expr(32, 9);
    let sv_init = def_assign(&mut f, b50, 32, c1);
    f.blocks.get_mut(&b50).expect("b50").term = Terminator::Jump(b100);

    let phi2 = f.alloc_value(ValueInfo::new(32, ValueOrigin::Phi(b100)));
    let e_phi2 = f.value_expr(phi2);
    f.blocks.get_mut(&b100).expect("b100").term = Terminator::Switch {
        val: e_phi2,
        cases: BTreeMap::from([(1, b110), (2, b120), (3, b130)]),
        default: bexit,
    };
    let sv110 = def_assign(&mut f, b110, 32, c2);
    f.blocks.get_mut(&b110).expect("b110").term = Terminator::Jump(b100);
    let sv120 = def_assign(&mut f, b120, 32, c3);
    f.blocks.get_mut(&b120).expect("b120").term = Terminator::Jump(b100);
    let sv130 = def_assign(&mut f, b130, 32, c9);
    f.blocks.get_mut(&b130).expect("b130").term = Terminator::Jump(b100);
    f.blocks.get_mut(&b100).expect("b100").phis.push(PhiNode {
        dst: phi2,
        incoming: vec![(b50, sv_init), (b110, sv110), (b120, sv120), (b130, sv130)],
    });
    f.blocks.get_mut(&bexit).expect("bexit").term = Terminator::Return(Vec::new());
    f.verify().expect("valid two-loop IR");

    let res = unflatten_cff(&mut f, &CffConfig::default()).expect("unflatten second loop");
    assert_eq!(res.dispatchers_unflattened, 1);
    assert_eq!(res.edges_rewired, 4);
    assert!(f.blocks.contains_key(&b1), "opaque loop 1 stays intact");
    assert!(!f.blocks.contains_key(&b100), "rewritable loop 2 pruned");
    assert!(matches!(
        f.blocks[&b110].term,
        Terminator::Jump(BlockId(120))
    ));
    assert!(matches!(
        f.blocks[&b120].term,
        Terminator::Jump(BlockId(130))
    ));
    assert!(matches!(
        f.blocks[&b130].term,
        Terminator::Jump(BlockId(200))
    ));
    assert!(f.verify().is_ok());
}

#[test]
fn cff_masked_and_sext_branch_dispatchers_do_not_miscompile_computed_updates() {
    // Regression A: 64-bit state phi tested via `(state & 0xff) == k` in a cascaded dispatcher.
    // Entering with `state = 0x501` matches `(state & 0xff) == 1` -> `arm1`. Computing
    // `next = state ^ 0x502` produces `3` at runtime (entering `arm3`), NOT `1 ^ 0x502 = 0x503`
    // (which would wrongly jump to `bexit` if `pred_states[arm1]` assumed full `state == 1`).
    let mut f = mk_func("masked_cascade_cff");
    let b0 = BlockId(0);
    let b1 = add_bb(&mut f, 1);
    let b2 = add_bb(&mut f, 2);
    let b3 = add_bb(&mut f, 3);
    let arm1 = add_bb(&mut f, 10);
    let arm2 = add_bb(&mut f, 20);
    let arm3 = add_bb(&mut f, 30);
    let bexit = add_bb(&mut f, 40);

    let c_init = f.const_expr(64, 0x501);
    let sv0 = def_assign(&mut f, b0, 64, c_init);
    f.blocks.get_mut(&b0).expect("b0").term = Terminator::Jump(b1);

    let s_phi = f.alloc_value(ValueInfo::new(64, ValueOrigin::Phi(b1)));
    let es = f.value_expr(s_phi);
    let mask_ff = f.const_expr(64, 0xff);
    let masked = bin(&mut f, BinaryOp::BitAnd, 64, es, mask_ff);

    let c1 = f.const_expr(64, 1);
    let c2 = f.const_expr(64, 2);
    let c3 = f.const_expr(64, 3);
    let c_done = f.const_expr(64, 99);
    let cmp1 = bin(&mut f, BinaryOp::Eq, 1, masked, c1);
    f.blocks.get_mut(&b1).expect("b1").term = Terminator::Branch {
        cond: cmp1,
        then_bb: arm1,
        else_bb: b2,
    };
    let cmp2 = bin(&mut f, BinaryOp::Eq, 1, masked, c2);
    f.blocks.get_mut(&b2).expect("b2").term = Terminator::Branch {
        cond: cmp2,
        then_bb: arm2,
        else_bb: b3,
    };
    let cmp3 = bin(&mut f, BinaryOp::Eq, 1, masked, c3);
    f.blocks.get_mut(&b3).expect("b3").term = Terminator::Branch {
        cond: cmp3,
        then_bb: arm3,
        else_bb: bexit,
    };

    // arm1 computes `state ^ 0x502` (runtime `0x501 ^ 0x502 = 3`, NOT `1 ^ 0x502 = 0x503`).
    let c502 = f.const_expr(64, 0x502);
    let xor_next = bin(&mut f, BinaryOp::BitXor, 64, es, c502);
    let sv1 = def_assign(&mut f, arm1, 64, xor_next);
    f.blocks.get_mut(&arm1).expect("arm1").term = Terminator::Jump(b1);
    let sv2 = def_assign(&mut f, arm2, 64, c_done);
    f.blocks.get_mut(&arm2).expect("arm2").term = Terminator::Jump(b1);
    let sv3 = def_assign(&mut f, arm3, 64, c2);
    f.blocks.get_mut(&arm3).expect("arm3").term = Terminator::Jump(b1);

    f.blocks.get_mut(&b1).expect("b1").phis.push(PhiNode {
        dst: s_phi,
        incoming: vec![(b0, sv0), (arm1, sv1), (arm2, sv2), (arm3, sv3)],
    });
    f.blocks.get_mut(&bexit).expect("bexit").term = Terminator::Return(Vec::new());
    f.verify().expect("valid masked CFF");

    let _res = unflatten_cff(&mut f, &CffConfig::default()).expect("unflatten masked");
    // `arm1` MUST keep jumping to dispatcher `b1` (never miscompiled to `bexit` via `1 ^ 0x502`)!
    assert_eq!(
        f.blocks[&arm1].term,
        Terminator::Jump(b1),
        "masked branch dispatcher must not fold state ^ 0x502 using truncated low byte"
    );
    assert!(f.verify().is_ok());

    // Regression B: 32-bit state phi tested via `SExt(64, state) == 0xffff_ffff_8000_0000`.
    // Must not inject a 64-bit sign-extended value into `pred_states` for a 32-bit ValueId.
    let mut fs = mk_func("sext_cascade_cff");
    let sb0 = BlockId(0);
    let sb1 = add_bb(&mut fs, 1);
    let sb2 = add_bb(&mut fs, 2);
    let sb3 = add_bb(&mut fs, 3);
    let sarm1 = add_bb(&mut fs, 10);
    let sarm2 = add_bb(&mut fs, 20);
    let sarm3 = add_bb(&mut fs, 30);
    let sbexit = add_bb(&mut fs, 40);

    let init32 = fs.const_expr(32, 0x8000_0000);
    let ssv0 = def_assign(&mut fs, sb0, 32, init32);
    fs.blocks.get_mut(&sb0).expect("sb0").term = Terminator::Jump(sb1);

    let ss_phi = fs.alloc_value(ValueInfo::new(32, ValueOrigin::Phi(sb1)));
    let ses = fs.value_expr(ss_phi);
    let sext_s = fs.alloc_expr(PureExpr::Cast {
        bits: 64,
        kind: CastKind::SExt,
        src: ses,
    });
    let k1 = fs.const_expr(64, 0xffff_ffff_8000_0000);
    let k2 = fs.const_expr(64, 0x0000_0000_0000_0002);
    let k3 = fs.const_expr(64, 0x0000_0000_0000_0003);
    let scmp1 = bin(&mut fs, BinaryOp::Eq, 1, sext_s, k1);
    fs.blocks.get_mut(&sb1).expect("sb1").term = Terminator::Branch {
        cond: scmp1,
        then_bb: sarm1,
        else_bb: sb2,
    };
    let scmp2 = bin(&mut fs, BinaryOp::Eq, 1, sext_s, k2);
    fs.blocks.get_mut(&sb2).expect("sb2").term = Terminator::Branch {
        cond: scmp2,
        then_bb: sarm2,
        else_bb: sb3,
    };
    let scmp3 = bin(&mut fs, BinaryOp::Eq, 1, sext_s, k3);
    fs.blocks.get_mut(&sb3).expect("sb3").term = Terminator::Branch {
        cond: scmp3,
        then_bb: sarm3,
        else_bb: sbexit,
    };

    // sarm1 computes `(zext_64(state) ^ 0x8000_0002) as u32` -> 2 at runtime, whereas a 64-bit
    // sign-extended `0xffff_ffff_8000_0000` in `pred_states` would produce `0xffff_ffff_0000_0002`
    // before truncation if not rejected.
    let zext_s = fs.alloc_expr(PureExpr::Cast {
        bits: 64,
        kind: CastKind::ZExt,
        src: ses,
    });
    let c_xor64 = fs.const_expr(64, 0x8000_0002);
    let xored64 = bin(&mut fs, BinaryOp::BitXor, 64, zext_s, c_xor64);
    let trunc32 = fs.alloc_expr(PureExpr::Cast {
        bits: 32,
        kind: CastKind::Trunc,
        src: xored64,
    });
    let ssv1 = def_assign(&mut fs, sarm1, 32, trunc32);
    fs.blocks.get_mut(&sarm1).expect("sarm1").term = Terminator::Jump(sb1);
    let c32_3 = fs.const_expr(32, 3);
    let c32_9 = fs.const_expr(32, 9);
    let ssv2 = def_assign(&mut fs, sarm2, 32, c32_3);
    fs.blocks.get_mut(&sarm2).expect("sarm2").term = Terminator::Jump(sb1);
    let ssv3 = def_assign(&mut fs, sarm3, 32, c32_9);
    fs.blocks.get_mut(&sarm3).expect("sarm3").term = Terminator::Jump(sb1);

    fs.blocks.get_mut(&sb1).expect("sb1").phis.push(PhiNode {
        dst: ss_phi,
        incoming: vec![(sb0, ssv0), (sarm1, ssv1), (sarm2, ssv2), (sarm3, ssv3)],
    });
    fs.blocks.get_mut(&sbexit).expect("sbexit").term = Terminator::Return(Vec::new());
    fs.verify().expect("valid sext CFF");

    let _sres = unflatten_cff(&mut fs, &CffConfig::default()).expect("unflatten sext");
    assert_eq!(
        fs.blocks[&sarm1].term,
        Terminator::Jump(sb1),
        "SExt-widened branch dispatcher must not populate 64-bit known state for 32-bit phi"
    );
    assert!(fs.verify().is_ok());
}

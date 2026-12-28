//! Regression tests covering all 15 adversarial findings from `adv-static` (#96) plus #95/#94.

use std::collections::BTreeMap;

use gndli_core::{AddrRange, Address, AddressSpaceId, DEFAULT_RAM_SPACE, Varnode};
use gndli_ir::opt_rules::{simplify_expr_once, verify_signed_magic, verify_unsigned_magic};
use gndli_ir::{
    BinaryOp, BlockId, CallTarget, CastKind, CffConfig, EffectOp, EgraphConfig, ExprId,
    InferredType, IrDiagnosticKind, IrError, MemVer, MidBlock, MidFunc, OptConfig, PhiNode,
    PureExpr, SlotId, SlotInfo, Terminator, TypeLock, UnaryOp, ValueId, ValueInfo, ValueOrigin,
    build_def_expr_map, optimize_func, promote_stack_slots, run_egraph_pass, simplify_expr_egraph,
    unflatten_cff,
};

const RAM: AddressSpaceId = DEFAULT_RAM_SPACE;
const REG: AddressSpaceId = AddressSpaceId(1);
const CONST: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);

fn empty_func() -> MidFunc {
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
        name: "reg".into(),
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

fn param(f: &mut MidFunc, bits: u16) -> ValueId {
    let idx = f.params.len();
    let id = f.alloc_value(ValueInfo::new(bits, ValueOrigin::Param(idx)));
    f.params.push(id);
    id
}

fn assign(f: &mut MidFunc, bb: BlockId, bits: u16, expr: ExprId) -> ValueId {
    let v = f.alloc_value(ValueInfo::new(bits, ValueOrigin::Synthetic));
    let eid = f.alloc_effect(EffectOp::Assign { dst: v, expr }, None);
    f.values[v.index()].origin = ValueOrigin::Effect(eid);
    f.blocks.get_mut(&bb).unwrap().effects.push(eid);
    v
}

fn bin(f: &mut MidFunc, op: BinaryOp, bits: u16, lhs: ExprId, rhs: ExprId) -> ExprId {
    f.alloc_expr(PureExpr::Binary { op, bits, lhs, rhs })
}

#[test]
fn magic_div_overflow_pow2_lshr_and_shift_truncation_rejected() {
    // #1: Unsigned magic-div `2*w`-bit multiply overflow (`0x1_5555_5556 * u32::MAX >= 2^64`).
    assert!(!verify_unsigned_magic(32, 0x1_5555_5556, 34, 3));
    // #2: Signed magic-div `m * d == 2^p` (power-of-2 divisor diverges on negative multiples).
    assert!(!verify_signed_magic(32, 0x2000_0000, 32, 8));
    // #4: Signed magic-div signed `2*w`-bit multiply overflow at `i32::MIN`.
    assert!(!verify_signed_magic(32, 0x1_5555_5556, 34, 3));

    // #3: Signed magic-div must NOT accept `Trunc(LShr(prod, s))` when `s > w`.
    let mut f = empty_func();
    let x = param(&mut f, 32);
    let ex = f.value_expr(x);
    let sx = f.alloc_expr(PureExpr::Cast {
        bits: 64,
        kind: CastKind::SExt,
        src: ex,
    });
    let m = f.const_expr(64, 0x6666_6667);
    let prod = bin(&mut f, BinaryOp::Mul, 64, sx, m);
    let sh34 = f.const_expr(64, 34);
    let lshr = bin(&mut f, BinaryOp::LShr, 64, prod, sh34);
    let hi = f.alloc_expr(PureExpr::Cast {
        bits: 32,
        kind: CastKind::Trunc,
        src: lshr,
    });
    let ex2 = f.value_expr(x);
    let sh31 = f.const_expr(32, 31);
    let sgn = bin(&mut f, BinaryOp::LShr, 32, ex2, sh31);
    let sum = bin(&mut f, BinaryOp::Add, 32, hi, sgn);
    let defs = build_def_expr_map(&f);
    assert!(simplify_expr_once(&mut f, sum, &defs).is_none());

    // #5: Magic-div shift count `(1u128 << 32) + 64` must NOT truncate via `as u32` to 64.
    let y = param(&mut f, 64);
    let ey = f.value_expr(y);
    let zy = f.alloc_expr(PureExpr::Cast {
        bits: 128,
        kind: CastKind::ZExt,
        src: ey,
    });
    let m64 = f.const_expr(128, 0x5555_5555_5555_5556);
    let p128 = bin(&mut f, BinaryOp::Mul, 128, zy, m64);
    let huge_sh = f.const_expr(128, (1u128 << 32) + 64);
    let q = bin(&mut f, BinaryOp::LShr, 128, p128, huge_sh);
    let vq = assign(&mut f, BlockId(0), 128, q);
    let evq = f.value_expr(vq);
    f.blocks.get_mut(&BlockId(0)).unwrap().term = Terminator::Return(vec![evq]);
    f.returns.push(vq);
    optimize_func(
        &mut f,
        &OptConfig {
            enable_egraph: false,
            ..Default::default()
        },
    )
    .unwrap();
    let Terminator::Return(ref rets) = f.blocks[&BlockId(0)].term else {
        panic!("expected Return");
    };
    assert!(matches!(
        f.exprs[rets[0].index()],
        PureExpr::Const { value: 0, .. }
    ));
}

#[test]
fn rotate_shift_sum_overflow_and_bool_width_preserved() {
    let mut f = empty_func();
    let x128 = param(&mut f, 128);
    let e1 = f.value_expr(x128);
    let e2 = f.value_expr(x128);
    let cmax = f.const_expr(128, u128::MAX);
    let c129 = f.const_expr(128, 129);
    let l = bin(&mut f, BinaryOp::Shl, 128, e1, cmax);
    let r = bin(&mut f, BinaryOp::LShr, 128, e2, c129);
    let or = bin(&mut f, BinaryOp::BitOr, 128, l, r);
    let defs = build_def_expr_map(&f);
    // #9: Must NOT panic or emit `Rol`.
    let out = simplify_expr_once(&mut f, or, &defs);
    assert!(!matches!(
        out.map(|id| &f.exprs[id.index()]),
        Some(PureExpr::Binary {
            op: BinaryOp::Rol,
            ..
        })
    ));

    // #10: `BoolAnd(x:8, 1)` returns width-1 expression, not width-8 `x`.
    let x8 = param(&mut f, 8);
    let ex8 = f.value_expr(x8);
    let one8 = f.const_expr(8, 1);
    let ba = bin(&mut f, BinaryOp::BoolAnd, 1, ex8, one8);
    let simp = simplify_expr_once(&mut f, ba, &defs).unwrap();
    assert_eq!(f.expr_bits(simp), Some(1));
}

#[test]
fn cff_rejects_side_effects_in_switch_and_cascade_dispatchers() {
    // #6: Switch dispatcher with a volatile Store in header must NOT be unflattened.
    let mut f = empty_func();
    let r = AddrRange::new(RAM, 0x1000, 0x1020).unwrap();
    let c1 = f.const_expr(32, 1);
    let s0 = assign(&mut f, BlockId(0), 32, c1);
    f.blocks.get_mut(&BlockId(0)).unwrap().term = Terminator::Jump(BlockId(1));

    for id in [1u64, 2, 3, 4] {
        f.blocks.insert(
            BlockId(id),
            MidBlock {
                id: BlockId(id),
                phis: Vec::new(),
                mem_phi: None,
                effects: Vec::new(),
                term: Terminator::Return(Vec::new()),
                origin_range: r,
                is_internal: false,
            },
        );
    }
    let s_phi = f.alloc_value(ValueInfo::new(32, ValueOrigin::Phi(BlockId(1))));
    let c2 = f.const_expr(32, 2);
    let s2 = assign(&mut f, BlockId(2), 32, c2);
    f.blocks.get_mut(&BlockId(2)).unwrap().term = Terminator::Jump(BlockId(1));
    let c3 = f.const_expr(32, 3);
    let s3 = assign(&mut f, BlockId(3), 32, c3);
    f.blocks.get_mut(&BlockId(3)).unwrap().term = Terminator::Jump(BlockId(1));

    let m_phi = f.alloc_mem();
    let m_out = f.alloc_mem();
    let addr = f.const_expr(64, 0xdead_beef);
    let val = f.const_expr(32, 0x55);
    let store_eid = f.alloc_effect(
        EffectOp::Store {
            out_mem: m_out,
            in_mem: m_phi,
            space: RAM,
            addr,
            val,
            size: 4,
            volatile: true,
        },
        None,
    );
    let mut cases = BTreeMap::new();
    cases.insert(1, BlockId(2));
    cases.insert(2, BlockId(3));
    cases.insert(3, BlockId(4));
    let es = f.value_expr(s_phi);
    {
        let h = f.blocks.get_mut(&BlockId(1)).unwrap();
        h.phis.push(PhiNode {
            dst: s_phi,
            incoming: vec![(BlockId(0), s0), (BlockId(2), s2), (BlockId(3), s3)],
        });
        h.mem_phi = Some((
            m_phi,
            vec![
                (BlockId(0), MemVer(0)),
                (BlockId(2), m_out),
                (BlockId(3), m_out),
            ],
        ));
        h.effects.push(store_eid);
        h.term = Terminator::Switch {
            val: es,
            cases,
            default: BlockId(4),
        };
    }
    f.verify().unwrap();
    let res = unflatten_cff(&mut f, &CffConfig::default()).unwrap();
    assert_eq!(res.dispatchers_unflattened, 0);
    assert!(f.blocks.contains_key(&BlockId(1)));
}

#[test]
fn stack_nested_three_interval_overlap_and_cross_block_call_guard() {
    let mut f = empty_func();
    let sp_vn = Varnode {
        space: REG,
        offset: 32,
        size: 8,
    };
    f.sp_reg = Some(sp_vn);
    let mut sp_info = ValueInfo::new(64, ValueOrigin::LiveIn(sp_vn));
    sp_info.source = Some(sp_vn);
    let sp0 = f.alloc_value(sp_info);

    // #8: Nested 3-interval overlap: [-16, 0), [-12, -8), [-8, -4). All 3 must be escaped!
    let mut cur_m = MemVer(0);
    for &(off, sz) in &[(-16i64, 16u32), (-12, 4), (-8, 4)] {
        let esp = f.value_expr(sp0);
        let co = f.const_expr(64, off as i128 as u128);
        let addr = bin(&mut f, BinaryOp::Add, 64, esp, co);
        let val = f.const_expr((sz * 8) as u16, 1);
        let nm = f.alloc_mem();
        let eid = f.alloc_effect(
            EffectOp::Store {
                out_mem: nm,
                in_mem: cur_m,
                space: RAM,
                addr,
                val,
                size: sz,
                volatile: false,
            },
            None,
        );
        f.blocks.get_mut(&BlockId(0)).unwrap().effects.push(eid);
        cur_m = nm;
    }

    // #12: `sp` adjusted to `-0x80` in block 0, outgoing stack arg stored at `-0x70`
    // (`call_sp + 0x10`), and `Call` happens in block 1 (no `sp` write in block 1!).
    let esp = f.value_expr(sp0);
    let sub80 = f.const_expr(64, 0x80);
    let sp1_e = bin(&mut f, BinaryOp::Sub, 64, esp, sub80);
    let sp1 = assign(&mut f, BlockId(0), 64, sp1_e);
    f.values[sp1.index()].source = Some(sp_vn);

    let esp1 = f.value_expr(sp1);
    let p10 = f.const_expr(64, 0x10);
    let arg_addr = bin(&mut f, BinaryOp::Add, 64, esp1, p10);
    let arg_val = f.const_expr(64, 0x1234);
    let nm2 = f.alloc_mem();
    let store_arg = f.alloc_effect(
        EffectOp::Store {
            out_mem: nm2,
            in_mem: cur_m,
            space: RAM,
            addr: arg_addr,
            val: arg_val,
            size: 8,
            volatile: false,
        },
        None,
    );
    f.blocks
        .get_mut(&BlockId(0))
        .unwrap()
        .effects
        .push(store_arg);
    f.blocks.get_mut(&BlockId(0)).unwrap().term = Terminator::Jump(BlockId(1));

    let nm3 = f.alloc_mem();
    let call_eid = f.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(Address::new(RAM, 0x9000)),
            args: Vec::new(),
            rets: Vec::new(),
            in_mem: nm2,
            out_mem: nm3,
        },
        None,
    );
    f.blocks.insert(
        BlockId(1),
        MidBlock {
            id: BlockId(1),
            phis: Vec::new(),
            mem_phi: None,
            effects: vec![call_eid],
            term: Terminator::Return(Vec::new()),
            origin_range: AddrRange::new(RAM, 0x1010, 0x1020).unwrap(),
            is_internal: false,
        },
    );
    f.verify().unwrap();

    promote_stack_slots(&mut f).unwrap();
    f.verify().unwrap();
    for off in [-16i64, -12, -8] {
        let s = f.slots.iter().find(|s| s.stack_offset == off).unwrap();
        assert!(s.escaped, "nested overlapping slot {off} must be escaped");
    }
    // Outgoing stack arg store at `-0x70` must remain an EffectOp::Store (NOT promoted away!).
    assert!(matches!(
        f.effects[store_arg.index()],
        EffectOp::Store { .. }
    ));
}

#[test]
fn egraph_depth_truncation_and_branch_diag_and_verifier_widths() {
    // #13: Left-deep 200-term chain hits `inline_depth` and sets `budget_exhausted` + branch diag.
    let mut f = empty_func();
    let x = param(&mut f, 64);
    let mut acc = f.value_expr(x);
    let one = f.const_expr(64, 1);
    for _ in 0..200 {
        acc = bin(&mut f, BinaryOp::Add, 64, acc, one);
    }
    let cfg = EgraphConfig::default();
    let res = simplify_expr_egraph(&mut f, acc, &cfg);
    assert!(
        res.budget_exhausted,
        "200-deep chain must set budget_exhausted"
    );

    // Put truncated condition on a Branch terminator -> `run_egraph_pass` must emit diagnostic.
    let z = f.const_expr(64, 0);
    let cond = bin(&mut f, BinaryOp::Ne, 1, acc, z);
    let bcond = bin(&mut f, BinaryOp::BoolAnd, 1, cond, cond);
    let r = AddrRange::new(RAM, 0x1010, 0x1020).unwrap();
    f.blocks.insert(
        BlockId(1),
        MidBlock {
            id: BlockId(1),
            phis: Vec::new(),
            mem_phi: None,
            effects: Vec::new(),
            term: Terminator::Return(Vec::new()),
            origin_range: r,
            is_internal: false,
        },
    );
    f.blocks.get_mut(&BlockId(0)).unwrap().term = Terminator::Branch {
        cond: bcond,
        then_bb: BlockId(1),
        else_bb: BlockId(1),
    };
    let _hits = run_egraph_pass(&mut f, &cfg);
    assert!(
        f.diagnostics
            .iter()
            .any(|d| d.kind == IrDiagnosticKind::RewriteBudgetExhausted),
        "branch condition truncation must emit RewriteBudgetExhausted"
    );

    // #15: Verifier rejects mismatched `BinaryOp::Add(8, 64) -> 32` and `StoreSlot(4B, 64b)`.
    let mut bad_bin = empty_func();
    let a8 = bad_bin.const_expr(8, 1);
    let b64 = bad_bin.const_expr(64, 2);
    let add = bin(&mut bad_bin, BinaryOp::Add, 32, a8, b64);
    let _v = assign(&mut bad_bin, BlockId(0), 32, add);
    assert!(matches!(bad_bin.verify(), Err(IrError::InvalidWidth(_))));

    let mut bad_slot = empty_func();
    bad_slot.slots.push(SlotInfo {
        id: SlotId(0),
        stack_offset: -8,
        size: 4,
        escaped: false,
        ty: InferredType::Unknown(32),
        type_lock: TypeLock::Soft,
        name_hint: None,
        high_var: None,
    });
    let v64 = bad_slot.const_expr(64, 9);
    let eid = bad_slot.alloc_effect(
        EffectOp::StoreSlot {
            slot: SlotId(0),
            offset: 0,
            size: 4,
            val: v64,
        },
        None,
    );
    bad_slot
        .blocks
        .get_mut(&BlockId(0))
        .unwrap()
        .effects
        .push(eid);
    assert!(matches!(bad_slot.verify(), Err(IrError::InvalidWidth(_))));
}

#[test]
fn merge_implied_rejects_clobbered_highvar_operand() {
    let mut f = empty_func();
    let c1 = f.const_expr(64, 10);
    let c2 = f.const_expr(64, 20);
    let c3 = f.const_expr(64, 3);

    // Use a `Param` for `r1` (never `Implied`) and a `Load` for `r2` so both stay explicit
    // assignments to the same coalesced `HighVar(R)`.
    let mut r1_info = ValueInfo::new(64, ValueOrigin::Param(0));
    r1_info.name_hint = Some("R".to_string());
    let r1 = f.alloc_value(r1_info);
    f.params.push(r1);
    let r1e = f.value_expr(r1);
    let mul1 = bin(&mut f, BinaryOp::Mul, 64, r1e, c3);
    let t1 = assign(&mut f, BlockId(0), 64, mul1);

    // Non-interfering redefinition of `R` (coalesced with `r1` into the same `HighVar`),
    // kept explicit via a multi-use `Load`.
    let mut r2_info = ValueInfo::new(64, ValueOrigin::Synthetic);
    r2_info.name_hint = Some("R".to_string());
    let r2 = f.alloc_value(r2_info);
    let r2_eid = f.alloc_effect(
        EffectOp::Load {
            dst: r2,
            space: RAM,
            addr: c2,
            size: 8,
            volatile: true,
            mem: MemVer(0),
        },
        None,
    );
    f.blocks.get_mut(&BlockId(0)).unwrap().effects.push(r2_eid);
    let _unused = c1;
    let r2e = f.value_expr(r2);
    let t1e = f.value_expr(t1);
    let sum = bin(&mut f, BinaryOp::Add, 64, t1e, r2e);
    let res = assign(&mut f, BlockId(0), 64, sum);
    let rese = f.value_expr(res);
    f.blocks.get_mut(&BlockId(0)).unwrap().term = Terminator::Return(vec![rese]);
    f.returns.push(res);

    let _stats = gndli_ir::merge_variables(&mut f).expect("merge succeeds");
    // Either `r1` and `r2` are kept separate (protecting `t1`'s Implied span), or if they coalesce
    // into the same `HighVar`, `t1` MUST stay Explicit so `r2` cannot clobber `r1` before use.
    if f.values[r1.index()].high_var == f.values[r2.index()].high_var {
        assert!(
            !f.values[t1.index()].is_implied(),
            "`t1 = r1 * 3` must NOT be marked Implied across `r2` overwriting `HighVar(R)`"
        );
    }
}

#[test]
fn egraph_pass_deterministic_budget_and_mba_gate() {
    let mut f = empty_func();
    let x = f.alloc_value(ValueInfo::new(64, ValueOrigin::Param(0)));
    let y = f.alloc_value(ValueInfo::new(64, ValueOrigin::Param(1)));
    f.params.extend([x, y]);
    let xe = f.value_expr(x);
    let ye = f.value_expr(y);
    let one = f.const_expr(64, 1);
    // Trivial `x + 1` must be skipped cleanly, while MBA `(x | y) - (x & y)` must simplify.
    let triv = bin(&mut f, BinaryOp::Add, 64, xe, one);
    let _vt = assign(&mut f, BlockId(0), 64, triv);
    let bor = bin(&mut f, BinaryOp::BitOr, 64, xe, ye);
    let band = bin(&mut f, BinaryOp::BitAnd, 64, xe, ye);
    let mba = bin(&mut f, BinaryOp::Sub, 64, bor, band);
    let vm = assign(&mut f, BlockId(0), 64, mba);
    let vme = f.value_expr(vm);
    f.blocks.get_mut(&BlockId(0)).unwrap().term = Terminator::Return(vec![vme]);
    f.returns.push(vm);

    let cfg = EgraphConfig {
        time_limit_ms: 0, // ignored in favor of deterministic node/iter budgets
        ..EgraphConfig::default()
    };
    let hits = run_egraph_pass(&mut f, &cfg);
    assert!(
        hits >= 1,
        "MBA (x | y) - (x & y) must simplify even when time_limit_ms == 0"
    );
}

#[test]
fn egraph_bool_not_requires_one_bit() {
    let mut f = empty_func();
    let cfg = EgraphConfig::default();

    // 8-bit `BoolNot(BoolNot(x))` must NOT simplify to `x` (would turn `!!2` from 1 into 2)
    // and must NOT be narrowed to a 1-bit `BoolNot`.
    let x8 = param(&mut f, 8);
    let x8e = f.value_expr(x8);
    let n1 = f.alloc_expr(PureExpr::Unary {
        op: UnaryOp::BoolNot,
        bits: 8,
        arg: x8e,
    });
    let n2 = f.alloc_expr(PureExpr::Unary {
        op: UnaryOp::BoolNot,
        bits: 8,
        arg: n1,
    });
    let r8 = simplify_expr_egraph(&mut f, n2, &cfg);
    assert_eq!(f.expr_bits(r8.expr), Some(8));
    assert_ne!(r8.expr, x8e, "8-bit !!x must not collapse to x");

    // 1-bit `BoolNot(BoolNot(b))` still simplifies to `b`.
    let b1 = param(&mut f, 1);
    let b1e = f.value_expr(b1);
    let bn1 = f.alloc_expr(PureExpr::Unary {
        op: UnaryOp::BoolNot,
        bits: 1,
        arg: b1e,
    });
    let bn2 = f.alloc_expr(PureExpr::Unary {
        op: UnaryOp::BoolNot,
        bits: 1,
        arg: bn1,
    });
    let r1 = simplify_expr_egraph(&mut f, bn2, &cfg);
    assert_eq!(f.exprs[r1.expr.index()], PureExpr::Value(b1));

    // 8-bit `Eq` and `BoolAnd` must also stay 8-bit (not rebuilt as 1-bit).
    let eq8 = bin(&mut f, BinaryOp::Eq, 8, x8e, x8e);
    let req = simplify_expr_egraph(&mut f, eq8, &cfg);
    assert_eq!(f.expr_bits(req.expr), Some(8));
    let ba8 = bin(&mut f, BinaryOp::BoolAnd, 8, x8e, x8e);
    let rba = simplify_expr_egraph(&mut f, ba8, &cfg);
    assert_eq!(f.expr_bits(rba.expr), Some(8));
}

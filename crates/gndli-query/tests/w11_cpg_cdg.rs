// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-11 regression tests for lazy binary-native `PostDomTree`, `ControlDepGraph`,
//! `extract_cpg_slice`, lazy `GNDQL` `postdom`/`controls`/`unguarded_by` predicates, and
//! `facts_uaf` `analysis_truncated` diagnostics (`P2-NEW-4`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, ArchId, BlockId, DEFAULT_RAM_SPACE, Endianness, Function,
    Perms, ProgramDb, Provenance, ProvenanceKind, Segment, Symbol, SymbolKind,
};
use gndli_ir::{
    BinaryOp, CallTarget, EffectId, EffectOp, ExprId, MemVer, MidBlock, MidFunc, PhiNode, PureExpr,
    Terminator, ValueId, ValueInfo, ValueOrigin,
};
use gndli_query::{
    Atom, CfgEdge, CfgEdgeKind, ControlDepEdge, ControlDepGraph, CpgEdgeKind, CpgNodeId,
    CpgSliceConfig, CpgSliceDirection, DatalogEngine, FactStore, PostDomTree, QueryBudget,
    QueryError, REL_CONTROLS, REL_POSTDOM, REL_UNGUARDED_BY, cpg_seeds_at_addr, extract_cpg_slice,
    extract_facts, run_query,
};

const fn addr(off: u64) -> Address {
    Address::new(DEFAULT_RAM_SPACE, off)
}

fn empty_mid(name: &str, entry_off: u64) -> MidFunc {
    MidFunc {
        name: name.to_string(),
        entry_addr: addr(entry_off),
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
        extrapop: 8,
        stack_growth_positive: false,
        default_space: DEFAULT_RAM_SPACE,
        register_space: AddressSpaceId(1),
        unique_space: AddressSpaceId(2),
        const_space: AddressSpaceId(3),
    }
}

fn add_param(mid: &mut MidFunc, bits: u16) -> ValueId {
    let idx = mid.params.len();
    let v = mid.alloc_value(ValueInfo::new(bits, ValueOrigin::Param(idx)));
    mid.params.push(v);
    v
}

fn add_expr(mid: &mut MidFunc, expr: PureExpr) -> ExprId {
    let id = ExprId(mid.exprs.len() as u32);
    mid.exprs.push(expr);
    id
}

fn add_effect(mid: &mut MidFunc, eff: EffectOp, origin: Option<Address>) -> EffectId {
    let id = EffectId(mid.effects.len() as u32);
    mid.effects.push(eff);
    mid.origin_addrs.push(origin);
    id
}

fn put_block(mid: &mut MidFunc, id: u64, start: u64, len: u64, term: Terminator) {
    let bb = BlockId(id);
    let _prev = mid.blocks.insert(
        bb,
        MidBlock {
            id: bb,
            phis: Vec::new(),
            mem_phi: None,
            effects: Vec::new(),
            term,
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, start, len).expect("range"),
            is_internal: false,
        },
    );
}

fn make_empty_db() -> ProgramDb {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");
    let mut tx = db.begin();
    tx.add_segment(
        Segment::zero_filled(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x1_0000).expect("range"),
            Perms::RX,
            ".text",
            prov,
        )
        .expect("seg"),
    )
    .expect("add .text");
    tx.commit().expect("commit");
    db
}

#[test]
fn diamond_if_else_postdom_and_cdg() {
    let mut mid = empty_mid("diamond", 0x1000);
    let c = add_param(&mut mid, 1);
    let ce = add_expr(&mut mid, PureExpr::Value(c));
    put_block(
        &mut mid,
        0,
        0x1000,
        0x10,
        Terminator::Branch {
            cond: ce,
            then_bb: BlockId(1),
            else_bb: BlockId(2),
        },
    );
    put_block(&mut mid, 1, 0x1010, 0x10, Terminator::Jump(BlockId(3)));
    put_block(&mut mid, 2, 0x1020, 0x10, Terminator::Jump(BlockId(3)));
    put_block(&mut mid, 3, 0x1030, 0x10, Terminator::Return(Vec::new()));

    let pdom = PostDomTree::compute(&mid);
    assert_eq!(pdom.len(), 4);
    assert!(pdom.synthetic_exits().is_empty());
    assert_eq!(pdom.exit_children(), &[BlockId(3)]);
    assert_eq!(pdom.ipdom(BlockId(3)), None);
    assert_eq!(pdom.ipdom(BlockId(0)), Some(BlockId(3)));
    assert_eq!(pdom.ipdom(BlockId(1)), Some(BlockId(3)));
    assert_eq!(pdom.ipdom(BlockId(2)), Some(BlockId(3)));
    assert_eq!(
        pdom.children(BlockId(3)),
        &[BlockId(0), BlockId(1), BlockId(2)]
    );
    assert!(pdom.post_dominates(BlockId(3), BlockId(0)));
    assert!(pdom.post_dominates(BlockId(0), BlockId(0)));
    assert!(!pdom.strictly_post_dominates(BlockId(0), BlockId(0)));
    assert!(!pdom.post_dominates(BlockId(1), BlockId(0)));
    assert!(!pdom.post_dominates(BlockId(99), BlockId(0)));

    let cdg = ControlDepGraph::from_postdom(&mid, &pdom);
    assert_eq!(
        cdg.edges(),
        &[
            ControlDepEdge {
                guard: BlockId(0),
                dependent: BlockId(1),
                kind: CfgEdgeKind::CondTrue,
            },
            ControlDepEdge {
                guard: BlockId(0),
                dependent: BlockId(2),
                kind: CfgEdgeKind::CondFalse,
            },
        ]
    );
    assert!(!cdg.controls(BlockId(0), BlockId(3)));
    assert!(cdg.is_unguarded_by(BlockId(3), BlockId(0)));
    assert!(!cdg.is_unguarded_by(BlockId(1), BlockId(0)));
}

#[test]
fn nested_loops_postdom_and_cdg() {
    // 0 -> 1 (outer hdr) -> 2 (inner hdr) | 5 (exit)
    // 2 -> 3 (inner body) | 4 (outer latch)
    // 3 -> 2, 4 -> 1
    let mut mid = empty_mid("nested_loops", 0x1000);
    let c = add_param(&mut mid, 1);
    let ce = add_expr(&mut mid, PureExpr::Value(c));
    put_block(&mut mid, 0, 0x1000, 0x10, Terminator::Jump(BlockId(1)));
    put_block(
        &mut mid,
        1,
        0x1010,
        0x10,
        Terminator::Branch {
            cond: ce,
            then_bb: BlockId(2),
            else_bb: BlockId(5),
        },
    );
    put_block(
        &mut mid,
        2,
        0x1020,
        0x10,
        Terminator::Branch {
            cond: ce,
            then_bb: BlockId(3),
            else_bb: BlockId(4),
        },
    );
    put_block(&mut mid, 3, 0x1030, 0x10, Terminator::Jump(BlockId(2)));
    put_block(&mut mid, 4, 0x1040, 0x10, Terminator::Jump(BlockId(1)));
    put_block(&mut mid, 5, 0x1050, 0x10, Terminator::Return(Vec::new()));

    let pdom = PostDomTree::compute(&mid);
    assert_eq!(pdom.ipdom(BlockId(0)), Some(BlockId(1)));
    assert_eq!(pdom.ipdom(BlockId(1)), Some(BlockId(5)));
    assert_eq!(pdom.ipdom(BlockId(2)), Some(BlockId(4)));
    assert_eq!(pdom.ipdom(BlockId(3)), Some(BlockId(2)));
    assert_eq!(pdom.ipdom(BlockId(4)), Some(BlockId(1)));
    assert_eq!(pdom.ipdom(BlockId(5)), None);

    let cdg = ControlDepGraph::from_postdom(&mid, &pdom);
    // Outer header 1 directly controls 2, 4, and itself (1); NOT 3 (directly) and NOT 5.
    assert!(cdg.controls(BlockId(1), BlockId(1)));
    assert!(cdg.controls(BlockId(1), BlockId(2)));
    assert!(cdg.controls(BlockId(1), BlockId(4)));
    assert!(!cdg.controls(BlockId(1), BlockId(3)));
    assert!(!cdg.controls(BlockId(1), BlockId(5)));
    // Inner header 2 directly controls 3 and itself (2).
    assert!(cdg.controls(BlockId(2), BlockId(2)));
    assert!(cdg.controls(BlockId(2), BlockId(3)));
    assert!(!cdg.controls(BlockId(2), BlockId(4)));
    // Transitively, outer header 1 guards inner body 3!
    assert!(cdg.transitively_controls(BlockId(1), BlockId(3)));
    assert!(cdg.is_unguarded_by(BlockId(5), BlockId(1)));
    assert!(cdg.is_unguarded_by(BlockId(0), BlockId(1)));
}

#[test]
fn early_return_and_degenerate_branch() {
    // 0: if (!ok) goto 1 (ret) else goto 2 -> 3 (ret)
    let mut mid = empty_mid("early_ret", 0x1000);
    let c = add_param(&mut mid, 1);
    let ce = add_expr(&mut mid, PureExpr::Value(c));
    put_block(
        &mut mid,
        0,
        0x1000,
        0x10,
        Terminator::Branch {
            cond: ce,
            then_bb: BlockId(1),
            else_bb: BlockId(2),
        },
    );
    put_block(&mut mid, 1, 0x1010, 0x10, Terminator::Return(Vec::new()));
    // Degenerate branch (both arms target 3) must NOT make block 2 control block 3.
    put_block(
        &mut mid,
        2,
        0x1020,
        0x10,
        Terminator::Branch {
            cond: ce,
            then_bb: BlockId(3),
            else_bb: BlockId(3),
        },
    );
    put_block(&mut mid, 3, 0x1030, 0x10, Terminator::Return(Vec::new()));

    let pdom = PostDomTree::compute(&mid);
    assert_eq!(pdom.ipdom(BlockId(0)), None);
    assert_eq!(pdom.ipdom(BlockId(1)), None);
    assert_eq!(pdom.ipdom(BlockId(2)), Some(BlockId(3)));
    assert_eq!(pdom.ipdom(BlockId(3)), None);

    let cdg = ControlDepGraph::from_postdom(&mid, &pdom);
    assert!(cdg.controls(BlockId(0), BlockId(1)));
    assert!(cdg.controls(BlockId(0), BlockId(2)));
    assert!(cdg.controls(BlockId(0), BlockId(3)));
    assert!(!cdg.controls(BlockId(2), BlockId(3)));
}

#[test]
fn infinite_loops_chained_sccs_and_unreachable_blocks_are_total() {
    // 0 -> 1 (ret) | 2 (feeds into infinite loop 3 <-> 4)
    // Unreachable 10 -> 1 (reaches real exit)
    // Unreachable infinite self-loop 20 -> 20
    let mut mid = empty_mid("inf_loop", 0x1000);
    let c = add_param(&mut mid, 1);
    let ce = add_expr(&mut mid, PureExpr::Value(c));
    put_block(
        &mut mid,
        0,
        0x1000,
        0x10,
        Terminator::Branch {
            cond: ce,
            then_bb: BlockId(1),
            else_bb: BlockId(2),
        },
    );
    put_block(&mut mid, 1, 0x1010, 0x10, Terminator::Return(Vec::new()));
    put_block(&mut mid, 2, 0x1020, 0x10, Terminator::Jump(BlockId(4)));
    put_block(&mut mid, 3, 0x1030, 0x10, Terminator::Jump(BlockId(4)));
    put_block(&mut mid, 4, 0x1040, 0x10, Terminator::Jump(BlockId(3)));
    put_block(&mut mid, 10, 0x10a0, 0x10, Terminator::Jump(BlockId(1)));
    put_block(&mut mid, 20, 0x1140, 0x10, Terminator::Jump(BlockId(20)));

    let pdom = PostDomTree::compute(&mid);
    assert_eq!(pdom.len(), 7);
    // Only sink SCCs {3, 4} (rep 3) and {20} (rep 20) are synthetically anchored; 2 is NOT a sink!
    assert_eq!(pdom.synthetic_exits(), &[BlockId(3), BlockId(20)]);
    for &bb in pdom.blocks() {
        assert!(pdom.post_dominates(bb, bb), "tree must be total for {bb:?}");
    }
    assert_eq!(pdom.ipdom(BlockId(3)), None);
    assert_eq!(pdom.ipdom(BlockId(4)), Some(BlockId(3)));
    assert_eq!(pdom.ipdom(BlockId(2)), Some(BlockId(4)));
    assert_eq!(pdom.ipdom(BlockId(10)), Some(BlockId(1)));
    assert_eq!(pdom.ipdom(BlockId(20)), None);

    let cdg = ControlDepGraph::from_postdom(&mid, &pdom);
    // Unconditional loop blocks 3, 4, 20 must NOT emit spurious self/jump control edges.
    assert!(cdg.dependents_of(BlockId(3)).is_empty());
    assert!(cdg.dependents_of(BlockId(4)).is_empty());
    assert!(cdg.dependents_of(BlockId(20)).is_empty());
    // Guard 0 controls both the returning branch (1) and the non-returning path (2, 4, 3).
    assert!(cdg.controls(BlockId(0), BlockId(1)));
    assert!(cdg.controls(BlockId(0), BlockId(2)));
    assert!(cdg.controls(BlockId(0), BlockId(3)));
    assert!(cdg.controls(BlockId(0), BlockId(4)));
    assert!(!cdg.controls(BlockId(0), BlockId(10)));
    assert!(!cdg.controls(BlockId(0), BlockId(20)));
}

#[test]
fn switch_cdg_preserves_case_and_default_polarities() {
    let mut mid = empty_mid("sw", 0x1000);
    let v = add_param(&mut mid, 32);
    let ve = add_expr(&mut mid, PureExpr::Value(v));
    let mut cases = BTreeMap::new();
    cases.insert(1, BlockId(1));
    cases.insert(2, BlockId(1));
    cases.insert(7, BlockId(2));
    put_block(
        &mut mid,
        0,
        0x1000,
        0x10,
        Terminator::Switch {
            val: ve,
            cases,
            default: BlockId(3),
        },
    );
    put_block(&mut mid, 1, 0x1010, 0x10, Terminator::Jump(BlockId(4)));
    put_block(&mut mid, 2, 0x1020, 0x10, Terminator::Jump(BlockId(4)));
    put_block(&mut mid, 3, 0x1030, 0x10, Terminator::Jump(BlockId(4)));
    put_block(&mut mid, 4, 0x1040, 0x10, Terminator::Return(Vec::new()));

    let cdg = ControlDepGraph::compute(&mid);
    assert_eq!(
        cdg.edges(),
        &[
            ControlDepEdge {
                guard: BlockId(0),
                dependent: BlockId(1),
                kind: CfgEdgeKind::SwitchCase(Some(1)),
            },
            ControlDepEdge {
                guard: BlockId(0),
                dependent: BlockId(1),
                kind: CfgEdgeKind::SwitchCase(Some(2)),
            },
            ControlDepEdge {
                guard: BlockId(0),
                dependent: BlockId(2),
                kind: CfgEdgeKind::SwitchCase(Some(7)),
            },
            ControlDepEdge {
                guard: BlockId(0),
                dependent: BlockId(3),
                kind: CfgEdgeKind::SwitchDefault,
            },
        ]
    );
    assert!(!cdg.controls(BlockId(0), BlockId(4)));
}

#[test]
fn lazy_datalog_postdom_controls_and_unguarded_by() {
    // Nested guard: 0 -> 1 | 3; 1 -> 2 | 3; 2 -> 3; 3 -> ret.
    // 0 directly controls 1; 1 directly controls 2; 0 transitively guards 2; 3 is unguarded!
    let mut mid = empty_mid("guarded", 0x1000);
    let c = add_param(&mut mid, 1);
    let ce = add_expr(&mut mid, PureExpr::Value(c));
    put_block(
        &mut mid,
        0,
        0x1000,
        0x10,
        Terminator::Branch {
            cond: ce,
            then_bb: BlockId(1),
            else_bb: BlockId(3),
        },
    );
    put_block(
        &mut mid,
        1,
        0x1010,
        0x10,
        Terminator::Branch {
            cond: ce,
            then_bb: BlockId(2),
            else_bb: BlockId(3),
        },
    );
    put_block(&mut mid, 2, 0x1020, 0x10, Terminator::Jump(BlockId(3)));
    put_block(&mut mid, 3, 0x1030, 0x10, Terminator::Return(Vec::new()));

    // Second unrelated function to verify ground-function demand filtering.
    let mut other = empty_mid("other", 0x2000);
    let c2 = add_param(&mut other, 1);
    let ce2 = add_expr(&mut other, PureExpr::Value(c2));
    put_block(
        &mut other,
        0,
        0x2000,
        0x10,
        Terminator::Branch {
            cond: ce2,
            then_bb: BlockId(1),
            else_bb: BlockId(2),
        },
    );
    put_block(&mut other, 1, 0x2010, 0x10, Terminator::Jump(BlockId(2)));
    put_block(&mut other, 2, 0x2020, 0x10, Terminator::Return(Vec::new()));

    let db = make_empty_db();
    let store = extract_facts(&db.view(), &[(&mid, None), (&other, None)]);

    // Truly lazy: `extract_facts` and unrelated queries do NOT populate lazy CPG relations.
    assert!(store.relation(REL_POSTDOM).is_none());
    assert!(store.relation(REL_CONTROLS).is_none());
    assert!(store.relation(REL_UNGUARDED_BY).is_none());
    let engine = DatalogEngine::default();
    let (after_plain, _) = engine
        .run(&store, "select F, B from block(F, B, _, _).")
        .expect("plain query");
    assert!(after_plain.relation(REL_POSTDOM).is_none());
    assert!(after_plain.relation(REL_CONTROLS).is_none());
    assert!(after_plain.relation(REL_UNGUARDED_BY).is_none());

    // Round-trip through FactStore binary codec (no MidFunc in memory).
    let restored = FactStore::from_bytes(&store.to_bytes().expect("enc")).expect("dec");
    let budget = QueryBudget::default();

    // `controls` (direct) with ground func filter only materializes 0x1000.
    let (ctrl_store, ctrl_rep) = engine
        .run(&restored, "select G, D from controls(0x1000, G, D).")
        .expect("controls");
    assert_eq!(
        ctrl_rep.results[0].rows,
        vec![
            vec![Atom::Uint(0), Atom::Uint(1)],
            vec![Atom::Uint(1), Atom::Uint(2)],
        ]
    );
    assert_eq!(ctrl_store.relation(REL_CONTROLS).expect("rel").len(), 2);
    assert!(ctrl_store.relation(REL_POSTDOM).is_none());
    assert!(ctrl_store.relation(REL_UNGUARDED_BY).is_none());

    // `postdom` (reflexive): strict post-dominators of block 0 in 0x1000 is {3}.
    let pd = run_query(
        &restored,
        "select D from postdom(0x1000, D, 0) where D != 0.",
        &budget,
    )
    .expect("postdom");
    assert_eq!(pd[0].rows, vec![vec![Atom::Uint(3)]]);

    // `unguarded_by(func, target_bb, guard_bb)`: in 0x1000, blocks NOT guarded by 0 are {0, 3}
    // (block 2 IS transitively guarded by 0 via 1!).
    let ug = run_query(
        &restored,
        "select T from unguarded_by(0x1000, T, 0).",
        &budget,
    )
    .expect("unguarded_by");
    assert_eq!(ug[0].rows, vec![vec![Atom::Uint(0)], vec![Atom::Uint(3)]]);

    // Arity mismatch is rejected cleanly when CFG schema is present.
    let err = run_query(&restored, "select G, D from controls(G, D).", &budget).unwrap_err();
    assert!(matches!(err, QueryError::ArityMismatch { .. }));

    // User-defined fact/rule shadows the lazy relation without clobbering.
    let shadowed = run_query(
        &restored,
        "fact controls(\"a\", \"b\"). select X, Y from controls(X, Y).",
        &budget,
    )
    .expect("shadowed");
    assert_eq!(
        shadowed[0].rows,
        vec![vec![Atom::Str("a".into()), Atom::Str("b".into())]]
    );

    // Budget cap is enforced on lazy materialization.
    let tight = QueryBudget {
        max_facts_per_relation: 2,
        ..QueryBudget::default()
    };
    let berr = run_query(
        &restored,
        "select F, T, G from unguarded_by(F, T, G).",
        &tight,
    );
    assert!(matches!(berr, Err(QueryError::BudgetExhausted { .. })));
}

#[test]
fn cpg_slice_combines_cfg_cdg_data_respects_caps_and_is_deterministic() {
    let mut mid = empty_mid("slice_fn", 0x1000);
    let p0 = add_param(&mut mid, 64);
    let p1 = add_param(&mut mid, 1);
    let v_sum = mid.alloc_value(ValueInfo::new(64, ValueOrigin::Effect(EffectId(0))));
    let v_phi = mid.alloc_value(ValueInfo::new(64, ValueOrigin::Phi(BlockId(3))));

    let e_p0 = add_expr(&mut mid, PureExpr::Value(p0));
    let e_p1 = add_expr(&mut mid, PureExpr::Value(p1));
    let e_one = add_expr(&mut mid, PureExpr::Const { value: 1, bits: 64 });
    let e_add = add_expr(
        &mut mid,
        PureExpr::Binary {
            op: BinaryOp::Add,
            bits: 64,
            lhs: e_p0,
            rhs: e_one,
        },
    );
    let e_sum = add_expr(&mut mid, PureExpr::Value(v_sum));
    let e_phi = add_expr(&mut mid, PureExpr::Value(v_phi));

    let eff_add = add_effect(
        &mut mid,
        EffectOp::Assign {
            dst: v_sum,
            expr: e_add,
        },
        Some(addr(0x1014)),
    );
    let eff_sink = add_effect(
        &mut mid,
        EffectOp::Store {
            out_mem: MemVer(1),
            in_mem: MemVer(0),
            space: DEFAULT_RAM_SPACE,
            addr: e_p0,
            val: e_sum,
            size: 8,
            volatile: false,
        },
        Some(addr(0x1018)),
    );
    mid.mem_versions = 2;

    put_block(
        &mut mid,
        0,
        0x1000,
        0x10,
        Terminator::Branch {
            cond: e_p1,
            then_bb: BlockId(1),
            else_bb: BlockId(2),
        },
    );
    put_block(&mut mid, 1, 0x1010, 0x10, Terminator::Jump(BlockId(3)));
    put_block(&mut mid, 2, 0x1020, 0x10, Terminator::Jump(BlockId(3)));
    put_block(&mut mid, 3, 0x1030, 0x10, Terminator::Return(vec![e_phi]));
    mid.blocks.get_mut(&BlockId(1)).expect("b1").effects = vec![eff_add, eff_sink];
    mid.blocks.get_mut(&BlockId(3)).expect("b3").phis = vec![PhiNode {
        dst: v_phi,
        incoming: vec![(BlockId(1), v_sum), (BlockId(2), p0)],
    }];

    // Address-based seed lookup finds `eff_sink` directly.
    let seeds = cpg_seeds_at_addr(&mid, addr(0x1018));
    assert_eq!(seeds, vec![CpgNodeId::Effect(eff_sink)]);

    // 0-hop returns strictly the seed with 0 edges and not truncated.
    let s0 = extract_cpg_slice(
        &mid,
        &seeds,
        &CpgSliceConfig {
            max_hops: 0,
            ..CpgSliceConfig::default()
        },
    );
    assert_eq!(s0.nodes.len(), 1);
    assert_eq!(s0.nodes[0].addr, addr(0x1018));
    assert!(s0.edges.is_empty());
    assert!(!s0.truncated);

    // 3-hop backward slice from `eff_sink` reaches `v_sum`, `eff_add`, `p0`, `Block(1)`,
    // CDG guard `Block(0)`, and branch condition `p1`, with NO `Block(2)` or `Block(3)`.
    let back = extract_cpg_slice(
        &mid,
        &seeds,
        &CpgSliceConfig {
            max_hops: 3,
            direction: CpgSliceDirection::Backward,
            ..CpgSliceConfig::default()
        },
    );
    assert!(!back.truncated);
    let has_node = |id| back.nodes.iter().any(|n| n.id == id);
    assert!(has_node(CpgNodeId::Effect(eff_add)));
    assert!(has_node(CpgNodeId::Value(v_sum)));
    assert!(has_node(CpgNodeId::Value(p0)));
    assert!(has_node(CpgNodeId::Value(p1)));
    assert!(has_node(CpgNodeId::Block(BlockId(0))));
    assert!(!has_node(CpgNodeId::Block(BlockId(2))));
    assert!(!has_node(CpgNodeId::Block(BlockId(3))));
    assert!(
        back.edges
            .iter()
            .any(|e| matches!(e.kind, CpgEdgeKind::Controls(CfgEdgeKind::CondTrue)))
    );
    assert!(back.edges.iter().any(|e| e.kind == CpgEdgeKind::DataDep));
    assert!(
        back.edges
            .iter()
            .any(|e| matches!(e.kind, CpgEdgeKind::Cfg(_)))
    );

    // Hard node & edge caps never exceed limits and keep all edge endpoints in `nodes`.
    for (max_nodes, max_edges) in [(0, 10), (3, 100), (100, 2)] {
        let capped = extract_cpg_slice(
            &mid,
            &seeds,
            &CpgSliceConfig {
                max_hops: 5,
                max_nodes,
                max_edges,
                ..CpgSliceConfig::default()
            },
        );
        assert!(capped.nodes.len() <= max_nodes);
        assert!(capped.edges.len() <= max_edges);
        assert!(capped.truncated);
        for e in &capped.edges {
            assert!(capped.nodes.iter().any(|n| n.id == e.src));
            assert!(capped.nodes.iter().any(|n| n.id == e.dst));
        }
    }

    // Determinism across repeated runs, reversed seed order, and reversed CFG edge order.
    let s_a = extract_cpg_slice(
        &mid,
        &[CpgNodeId::Effect(eff_sink), CpgNodeId::Value(v_phi)],
        &CpgSliceConfig::default(),
    );
    let s_b = extract_cpg_slice(
        &mid,
        &[
            CpgNodeId::Value(v_phi),
            CpgNodeId::Effect(eff_sink),
            CpgNodeId::Value(v_phi),
        ],
        &CpgSliceConfig::default(),
    );
    assert_eq!(s_a, s_b);

    let blocks = [BlockId(3), BlockId(1), BlockId(0), BlockId(2)];
    let edges = [
        CfgEdge {
            src: BlockId(0),
            dst: BlockId(2),
            kind: CfgEdgeKind::CondFalse,
        },
        CfgEdge {
            src: BlockId(2),
            dst: BlockId(3),
            kind: CfgEdgeKind::Jump,
        },
        CfgEdge {
            src: BlockId(0),
            dst: BlockId(1),
            kind: CfgEdgeKind::CondTrue,
        },
        CfgEdge {
            src: BlockId(1),
            dst: BlockId(3),
            kind: CfgEdgeKind::Jump,
        },
    ];
    let mut rev_blocks = blocks;
    rev_blocks.reverse();
    let mut rev_edges = edges;
    rev_edges.reverse();
    assert_eq!(
        PostDomTree::from_cfg(&blocks, &edges),
        PostDomTree::from_cfg(&rev_blocks, &rev_edges)
    );
    assert_eq!(
        ControlDepGraph::from_cfg(&blocks, &edges),
        ControlDepGraph::from_cfg(&rev_blocks, &rev_edges)
    );
}

#[test]
fn uaf_step_cap_emits_deterministic_analysis_truncated_fact() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");
    let mut tx = db.begin();
    tx.add_segment(
        Segment::zero_filled(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x2_0000).expect("range"),
            Perms::RX,
            ".text",
            prov.clone(),
        )
        .expect("seg"),
    )
    .expect("add .text");
    let sid = tx.alloc_symbol_id();
    tx.put_symbol(Symbol {
        id: sid,
        name: "free".to_string(),
        addr: addr(0x1_f000),
        size: 16,
        kind: SymbolKind::Import,
        ty: None,
        provenance: prov.clone(),
    })
    .expect("sym");
    let fid = tx.alloc_func_id();
    tx.put_function(Function::new(fid, addr(0x1_f000), "free", prov).with_thunk(true))
        .expect("fn");
    tx.commit().expect("commit");

    // Chain of 2,060 blocks after `free(p)` exceeds MAX_UAF_STEPS = 2,048.
    let chain_len = 2_060u64;
    let mut mid = empty_mid("long_after_free", 0x1000);
    let p = add_param(&mut mid, 64);
    let ep = add_expr(&mut mid, PureExpr::Value(p));
    let free_eff = add_effect(
        &mut mid,
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x1_f000)),
            args: vec![ep],
            rets: Vec::new(),
            in_mem: MemVer(0),
            out_mem: MemVer(1),
        },
        Some(addr(0x1004)),
    );
    mid.mem_versions = 2;
    for i in 0..chain_len {
        let term = if i + 1 < chain_len {
            Terminator::Jump(BlockId(i + 1))
        } else {
            Terminator::Return(Vec::new())
        };
        put_block(&mut mid, i, 0x1000 + i * 8, 8, term);
    }
    mid.blocks
        .get_mut(&BlockId(0))
        .expect("b0")
        .effects
        .push(free_eff);

    let store = extract_facts(&db.view(), &[(&mid, None)]);
    let rows = run_query(
        &store,
        "select F, S, K, L from analysis_truncated(F, S, K, L).",
        &QueryBudget::default(),
    )
    .expect("query");
    assert_eq!(
        rows[0].rows,
        vec![vec![
            Atom::Addr(addr(0x1000)),
            Atom::Addr(addr(0x1004)),
            Atom::Str("uaf_reachability".to_string()),
            Atom::Uint(2_048),
        ]]
    );
}

#[test]
fn lazy_cpg_merges_mixed_addr_uint_int_func_atoms_and_filters_unguarded_args() {
    // Q1: `block` uses `Atom::Addr(0x1000)`, while `cfg_edge` mixes `Atom::Uint(0x1000)` and
    // `Atom::Int(0x1000)` (plus an inline `fact cfg_edge(0x1000, ...)`). All must merge into one
    // canonical CFG whose emitted tuples use `Atom::Addr(0x1000)` without conflicting duplicates.
    let mut store = FactStore::default();
    for bb in 0u64..=3 {
        let _b = store.insert_fact(
            "block",
            vec![
                Atom::Addr(addr(0x1000)),
                Atom::Uint(u128::from(bb)),
                Atom::Addr(addr(0x1000 + bb * 0x10)),
                Atom::Addr(addr(0x1010 + bb * 0x10)),
            ],
        );
    }
    let _e0 = store.insert_fact(
        "cfg_edge",
        vec![
            Atom::Uint(0x1000),
            Atom::Uint(0),
            Atom::Uint(1),
            Atom::Str("cond_true".into()),
        ],
    );
    let _e1 = store.insert_fact(
        "cfg_edge",
        vec![
            Atom::Int(0x1000),
            Atom::Uint(0),
            Atom::Uint(2),
            Atom::Str("cond_false".into()),
        ],
    );
    let _e2 = store.insert_fact(
        "cfg_edge",
        vec![
            Atom::Addr(addr(0x1000)),
            Atom::Uint(1),
            Atom::Uint(3),
            Atom::Str("jump".into()),
        ],
    );
    // Distinct non-default address space must NOT merge with DEFAULT_RAM_SPACE 0x1000.
    let alt_fn = Address::new(AddressSpaceId(7), 0x1000);
    let _alt = store.insert_fact(
        "block",
        vec![
            Atom::Addr(alt_fn),
            Atom::Uint(0),
            Atom::Addr(alt_fn),
            Atom::Addr(alt_fn),
        ],
    );

    let engine = DatalogEngine::default();
    let (out, rep) = engine
        .run(
            &store,
            "fact cfg_edge(0x1000, 2, 3, \"jump\"). \
             select F, G, D from controls(F, G, D). \
             select D from postdom(0x1000, D, 0) where D != 0.",
        )
        .expect("mixed func atoms");
    assert_eq!(
        rep.results[0].rows,
        vec![
            vec![Atom::Addr(addr(0x1000)), Atom::Uint(0), Atom::Uint(1)],
            vec![Atom::Addr(addr(0x1000)), Atom::Uint(0), Atom::Uint(2)],
        ]
    );
    assert_eq!(rep.results[1].rows, vec![vec![Atom::Uint(3)]]);
    assert_eq!(out.relation(REL_CONTROLS).expect("controls").len(), 2);

    // Without any `Atom::Addr`, `display_func` deterministically picks the smallest raw `Atom`.
    let mut no_addr = FactStore::default();
    let _u = no_addr.insert_fact(
        "cfg_edge",
        vec![
            Atom::Uint(0x2000),
            Atom::Uint(0),
            Atom::Uint(1),
            Atom::Str("cond_true".into()),
        ],
    );
    let _i = no_addr.insert_fact(
        "cfg_edge",
        vec![
            Atom::Int(0x2000),
            Atom::Uint(0),
            Atom::Uint(2),
            Atom::Str("cond_false".into()),
        ],
    );
    let rows = run_query(
        &no_addr,
        "select F, G, D from controls(F, G, D).",
        &QueryBudget::default(),
    )
    .expect("no_addr");
    assert_eq!(
        rows[0].rows,
        vec![
            vec![Atom::Int(0x2000), Atom::Uint(0), Atom::Uint(1)],
            vec![Atom::Int(0x2000), Atom::Uint(0), Atom::Uint(2)],
        ]
    );

    // q2: 350-block chain would exceed default 100,000 cap (350^2 = 122,500) without arg filters,
    // but succeeds cleanly when `guard_bb` or `target_bb` is ground.
    let mut big = empty_mid("big_chain", 0x3000);
    let n = 350u64;
    for i in 0..n {
        let term = if i + 1 < n {
            Terminator::Jump(BlockId(i + 1))
        } else {
            Terminator::Return(Vec::new())
        };
        put_block(&mut big, i, 0x3000 + i * 4, 4, term);
    }
    let db = make_empty_db();
    let big_store = extract_facts(&db.view(), &[(&big, None)]);
    let (ug_store, ug_rep) = engine
        .run(&big_store, "select T from unguarded_by(0x3000, T, 0).")
        .expect("ground guard filter");
    assert_eq!(ug_rep.results[0].rows.len(), n as usize);
    assert_eq!(
        ug_store.relation(REL_UNGUARDED_BY).expect("ug").len(),
        n as usize
    );
    let ug_tgt = run_query(
        &big_store,
        "select G from unguarded_by(0x3000, 5, G).",
        &QueryBudget::default(),
    )
    .expect("ground target filter");
    assert_eq!(ug_tgt[0].rows.len(), n as usize);
}

#[test]
fn cpg_slice_forward_non_block_seed_without_data_and_skips_nop() {
    let mut mid = empty_mid("fwd_bridge", 0x1000);
    let p0 = add_param(&mut mid, 64);
    let v1 = mid.alloc_value(ValueInfo::new(64, ValueOrigin::Effect(EffectId(0))));
    let ep0 = add_expr(&mut mid, PureExpr::Value(p0));
    let eff = add_effect(
        &mut mid,
        EffectOp::Assign { dst: v1, expr: ep0 },
        Some(addr(0x1004)),
    );
    let nop = add_effect(&mut mid, EffectOp::Nop, Some(addr(0x1008)));
    put_block(&mut mid, 0, 0x1000, 0x10, Terminator::Jump(BlockId(1)));
    put_block(&mut mid, 1, 0x1010, 0x10, Terminator::Return(Vec::new()));
    mid.blocks.get_mut(&BlockId(0)).expect("b0").effects = vec![eff, nop];

    // q1: Forward CFG-only slice from an Effect seed bridges to Block(0) and reaches Block(1),
    // keeping canonical `Block(0) -> Effect(eff)` edge orientation.
    let fwd = extract_cpg_slice(
        &mid,
        &[CpgNodeId::Effect(eff)],
        &CpgSliceConfig {
            max_hops: 2,
            direction: CpgSliceDirection::Forward,
            include_cfg: true,
            include_cdg: false,
            include_data: false,
            ..CpgSliceConfig::default()
        },
    );
    assert!(
        fwd.nodes
            .iter()
            .any(|n| n.id == CpgNodeId::Block(BlockId(0)))
    );
    assert!(
        fwd.nodes
            .iter()
            .any(|n| n.id == CpgNodeId::Block(BlockId(1)))
    );
    assert!(fwd.edges.iter().any(|e| {
        e.src == CpgNodeId::Block(BlockId(0))
            && e.dst == CpgNodeId::Effect(eff)
            && e.kind == CpgEdgeKind::Contains
    }));

    // q3: `EffectOp::Nop` is excluded from node anchors consistently.
    let nop_slice = extract_cpg_slice(&mid, &[CpgNodeId::Effect(nop)], &CpgSliceConfig::default());
    assert!(nop_slice.seeds.is_empty());
    assert!(nop_slice.nodes.is_empty());
}

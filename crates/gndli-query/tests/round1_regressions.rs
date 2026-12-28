//! Regression tests for Round 1 adversarial audit findings (`#128`).

use std::collections::BTreeMap;
use std::time::Instant;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, ArchId, BlockId, DEFAULT_RAM_SPACE, Endianness, Function,
    Perms, ProgramDb, Provenance, ProvenanceKind, Segment, Symbol, SymbolKind,
};
use gndli_decomp::{ExemptionKind, F0Accounting, F0Entry, F0Status};
use gndli_ir::{
    CallTarget, EffectOp, InferredType, MemVer, MidBlock, MidFunc, PureExpr, SlotId, SlotInfo,
    Terminator, TypeLock, ValueInfo, ValueOrigin,
};
use gndli_query::{
    Atom, ConcolicConfig, ConcolicEngine, FactStore, PinnedSpan, PureRustBvSolver, QueryBudget,
    QueryError, SolverResult, SymArena, SymBinaryOp, SymExprId, SymSolver, SymTarget,
    encode_smtlib2, extract_facts, parse_program, run_cwe_suite, run_query, verify_f0, verify_f2,
    verify_f5,
};

const fn addr(off: u64) -> Address {
    Address::new(DEFAULT_RAM_SPACE, off)
}

struct AlwaysUnknown;

impl SymSolver for AlwaysUnknown {
    fn check_sat(&self, _: &SymArena, _: &[SymExprId], _: u64) -> SolverResult {
        SolverResult::Unknown("always unknown".to_string())
    }
}

fn blank_mid(name: &str, param_bits: &[u16]) -> MidFunc {
    let mut mid = MidFunc {
        name: name.to_string(),
        entry_addr: addr(0x1000),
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
        default_space: DEFAULT_RAM_SPACE,
        register_space: AddressSpaceId(1),
        unique_space: AddressSpaceId(2),
        const_space: AddressSpaceId(3),
    };
    for (i, &bits) in param_bits.iter().enumerate() {
        let v = mid.alloc_value(ValueInfo::new(bits, ValueOrigin::Param(i)));
        mid.params.push(v);
    }
    mid
}

#[test]
fn f2_empty_and_dangling_candidate_are_inconclusive() {
    let mut orig = blank_mid("orig", &[32]);
    let pe = orig.value_expr(orig.params[0]);
    orig.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            phis: vec![],
            mem_phi: None,
            effects: vec![],
            term: Terminator::Return(vec![pe]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 4).unwrap(),
            is_internal: false,
        },
    );

    let empty_cand = blank_mid("empty", &[32]);
    let out = verify_f2(
        &orig,
        &empty_cand,
        &PureRustBvSolver::default(),
        &ConcolicConfig::default(),
    );
    assert!(
        out.status.is_inconclusive(),
        "empty cand must be Inconclusive, got {:?}",
        out.status
    );
    assert!(!out.status.is_verified());

    let mut dangling = blank_mid("dangling", &[32]);
    dangling.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            phis: vec![],
            mem_phi: None,
            effects: vec![],
            term: Terminator::Jump(BlockId(99)),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 4).unwrap(),
            is_internal: false,
        },
    );
    let out2 = verify_f2(
        &orig,
        &dangling,
        &PureRustBvSolver::default(),
        &ConcolicConfig::default(),
    );
    assert!(
        out2.status.is_inconclusive(),
        "dangling cand must be Inconclusive, got {:?}",
        out2.status
    );
}

#[test]
fn f2_store_width_mismatch_with_unknown_solver_is_inconclusive() {
    let make_store = |sz: u32| {
        let mut m = blank_mid("st", &[32]);
        let dst = m.const_expr(64, 0x3000);
        let val = m.const_expr(32, 1);
        let m1 = m.alloc_mem();
        let e = m.alloc_effect(
            EffectOp::Store {
                out_mem: m1,
                in_mem: MemVer(0),
                space: DEFAULT_RAM_SPACE,
                addr: dst,
                val,
                size: sz,
                volatile: false,
            },
            Some(addr(0x1000)),
        );
        m.blocks.insert(
            BlockId(0),
            MidBlock {
                id: BlockId(0),
                phis: vec![],
                mem_phi: None,
                effects: vec![e],
                term: Terminator::Return(vec![]),
                origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 4).unwrap(),
                is_internal: false,
            },
        );
        m
    };
    let out = verify_f2(
        &make_store(1),
        &make_store(4),
        &AlwaysUnknown,
        &ConcolicConfig::default(),
    );
    assert!(
        out.status.is_inconclusive(),
        "expected Inconclusive, got {:?}",
        out.status
    );
}

#[test]
fn switch_default_arm_reports_budget_exhausted() {
    let mut m = blank_mid("sw", &[32]);
    let pe = m.value_expr(m.params[0]);
    let mut cases = BTreeMap::new();
    for i in 0..40u128 {
        cases.insert(i, BlockId(1));
    }
    m.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            phis: vec![],
            mem_phi: None,
            effects: vec![],
            term: Terminator::Switch {
                val: pe,
                cases,
                default: BlockId(1),
            },
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 4).unwrap(),
            is_internal: false,
        },
    );
    m.blocks.insert(
        BlockId(1),
        MidBlock {
            id: BlockId(1),
            phis: vec![],
            mem_phi: None,
            effects: vec![],
            term: Terminator::Return(vec![]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1004, 4).unwrap(),
            is_internal: false,
        },
    );
    let cfg = ConcolicConfig {
        max_expr_nodes: 20,
        ..Default::default()
    };
    let rep = ConcolicEngine::new(cfg)
        .explore(&m, SymTarget::Return, &PureRustBvSolver::default())
        .unwrap();
    assert!(rep.budget_exhausted);
}

#[test]
fn f5_rejects_extra_unreferenced_overlapping_spans() {
    let orig = vec![PinnedSpan {
        name: "f".to_string(),
        addr: addr(0x1000),
        size: 0x40,
    }];
    let cand = vec![
        PinnedSpan {
            name: "f".to_string(),
            addr: addr(0x1000),
            size: 0x40,
        },
        PinnedSpan {
            name: "evil".to_string(),
            addr: addr(0x1010),
            size: 0x10,
        },
    ];
    let (out, _plan) = verify_f5(&orig, &cand);
    assert!(out.status.is_fail());
}

#[test]
fn f0_rejects_oversized_thunk() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");
    let mut tx = db.begin();
    tx.add_segment(
        Segment::zero_filled(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x200).unwrap(),
            Perms::RX,
            ".text",
            prov.clone(),
        )
        .unwrap(),
    )
    .unwrap();
    let fid = tx.alloc_func_id();
    tx.put_function(
        Function::new(fid, addr(0x1000), "big_thunk", prov)
            .with_thunk(true)
            .with_size(Some(200)),
    )
    .unwrap();
    tx.commit().unwrap();
    let view = db.view();
    let mut acct = F0Accounting::default();
    acct.entries.insert(
        fid,
        F0Entry {
            func_id: fid,
            name: "big_thunk".to_string(),
            entry: addr(0x1000),
            status: F0Status::Exempt {
                kind: ExemptionKind::Thunk,
                evidence: "is_thunk".to_string(),
            },
        },
    );
    assert!(verify_f0(&view, &acct).status.is_fail());
}

#[test]
fn addr_uint_join_index_and_space_transitivity() {
    let mut store = FactStore::default();
    store.insert_fact("fn_at", vec![Atom::Addr(addr(0x1000)), Atom::from("main")]);
    store.insert_fact(
        "fn_at",
        vec![
            Atom::Addr(Address::new(AddressSpaceId(1), 0x1000)),
            Atom::from("other_space"),
        ],
    );
    let res = run_query(&store, "?- fn_at(0x1000, N).", &QueryBudget::default()).unwrap();
    assert_eq!(res[0].rows, vec![vec![Atom::from("main")]]);
    let res2 = run_query(
        &store,
        "select N from fn_at(A, N) where A = 0x1000.",
        &QueryBudget::default(),
    )
    .unwrap();
    assert_eq!(res2[0].rows, vec![vec![Atom::from("main")]]);
    // Non-default address space is NOT equal to raw integer 0x1000.
    let s1 = Atom::Addr(Address::new(AddressSpaceId(1), 0x1000));
    assert!(!s1.value_eq(&Atom::Uint(0x1000)));
}

#[test]
fn projected_cartesian_blowup_hits_join_step_budget() {
    let mut store = FactStore::default();
    for i in 0..400i128 {
        store.insert_fact("a", vec![Atom::Int(i)]);
    }
    let budget = QueryBudget {
        max_total_facts: 10_000,
        ..Default::default()
    };
    let t0 = Instant::now();
    let err = run_query(
        &store,
        "select X from a(X), a(Y), a(Z) order by X asc.",
        &budget,
    )
    .expect_err("must hit max_join_steps");
    assert!(matches!(
        err,
        QueryError::BudgetExhausted { ref kind, .. } if kind == "max_join_steps"
    ));
    assert!(t0.elapsed().as_millis() < 2_000);
}

#[test]
fn smt_concat_overflow_and_conflicting_var_widths_rejected() {
    let mut a = SymArena::default();
    let hi = a.var("h", 64).unwrap();
    let lo = a.var("l", 65).unwrap();
    assert!(matches!(a.concat(hi, lo), Err(QueryError::SolverError(_))));

    let mut a2 = SymArena::default();
    let x8 = a2.var_with_id(0, "x", 8).unwrap();
    let x32 = a2.var_with_id(1, "x", 32).unwrap();
    let c8 = a2.bv_const(8, 1).unwrap();
    let c32 = a2.bv_const(32, 1).unwrap();
    let e1 = a2.binary(SymBinaryOp::Eq, x8, c8).unwrap();
    let e2 = a2.binary(SymBinaryOp::Eq, x32, c32).unwrap();
    assert!(matches!(
        encode_smtlib2(&a2, &[e1, e2]),
        Err(QueryError::SolverError(_))
    ));
}

#[test]
fn escaped_scalar_slots_do_not_cause_cwe121_fp() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");
    let mut tx = db.begin();
    tx.add_segment(
        Segment::zero_filled(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x1000).unwrap(),
            Perms::RX,
            ".text",
            prov.clone(),
        )
        .unwrap(),
    )
    .unwrap();
    let mut ro = vec![0u8; 0x100];
    ro[0..6].copy_from_slice(b"const\0");
    ro[16..22].copy_from_slice(b"short\0");
    tx.add_segment(
        Segment::initialized(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2000, 0x100).unwrap(),
            Perms::RX, // merged RX non-writable segment (aarch64/arm style)
            "seg_0",
            None,
            ro,
            prov.clone(),
        )
        .unwrap(),
    )
    .unwrap();
    for (name, off) in [("strcpy", 0x1800), ("memcpy", 0x1810)] {
        let sid = tx.alloc_symbol_id();
        tx.put_symbol(Symbol {
            id: sid,
            name: name.to_string(),
            addr: addr(off),
            size: 16,
            kind: SymbolKind::Import,
            ty: None,
            provenance: prov.clone(),
        })
        .unwrap();
        let fid = tx.alloc_func_id();
        tx.put_function(Function::new(fid, addr(off), name, prov.clone()).with_thunk(true))
            .unwrap();
    }
    tx.commit().unwrap();
    let view = db.view();

    let mut mid = blank_mid("safe_buf", &[]);
    // Escaped scalar slots of size 1 at -32, -24, -19 (simulating char buf[32]).
    for (i, off) in [-32i64, -24, -19].into_iter().enumerate() {
        mid.slots.push(SlotInfo {
            id: SlotId(i as u32),
            stack_offset: off,
            size: 1,
            escaped: true,
            ty: InferredType::Unknown(8),
            type_lock: TypeLock::Soft,
            name_hint: None,
            high_var: None,
        });
    }
    let buf0 = mid.alloc_expr(PureExpr::AddrOf {
        bits: 64,
        slot: SlotId(0),
    });
    let buf8 = mid.alloc_expr(PureExpr::PtrSub {
        bits: 64,
        base: buf0,
        offset: 8,
    });
    let s_const = mid.const_expr(64, 0x2000);
    let s_short = mid.const_expr(64, 0x2010);
    let c5 = mid.const_expr(64, 5);
    let m1 = mid.alloc_mem();
    let m2 = mid.alloc_mem();
    let e0 = mid.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x1800)),
            args: vec![buf0, s_const],
            rets: vec![],
            in_mem: MemVer(0),
            out_mem: m1,
        },
        Some(addr(0x1004)),
    );
    let e1 = mid.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x1810)),
            args: vec![buf8, s_short, c5],
            rets: vec![],
            in_mem: m1,
            out_mem: m2,
        },
        Some(addr(0x1008)),
    );
    mid.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            phis: vec![],
            mem_phi: None,
            effects: vec![e0, e1],
            term: Terminator::Return(vec![]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x10).unwrap(),
            is_internal: false,
        },
    );
    let store = extract_facts(&view, &[(&mid, None)]);
    let findings = run_cwe_suite(&store, &QueryBudget::default()).unwrap();
    assert!(
        !findings.iter().any(|f| f.rule_id == "CWE-121"),
        "expected no CWE-121 FP, got {findings:?}"
    );
}

#[test]
fn oversized_source_rejected_without_panicking() {
    let huge = " ".repeat(8 * 1024 * 1024 + 1);
    assert!(matches!(
        parse_program(&huge),
        Err(QueryError::ParseError { .. })
    ));
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-14B integration tests for the pure-Rust bit-blasting CDCL SAT solver, `SolverBackend`
//! automatic fallback, `verify_f2_auto`, and core libc `SimProcedure` summaries.

use std::collections::BTreeMap;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, ArchId, BlockId, DEFAULT_RAM_SPACE, Endianness, ProgramDb,
    Provenance, ProvenanceKind, SymbolKind,
};
use gndli_ir::{
    BinaryOp, CallTarget, EffectId, EffectOp, MemVer, MidBlock, MidFunc, PureExpr, Terminator,
    ValueId, ValueInfo, ValueOrigin,
};
use gndli_query::{
    ConcolicConfig, ConcolicEngine, HeapFault, PureRustBvSolver, RungStatus, SatBudget,
    SimHeapState, SimProcConfig, SimProcContext, SimProcKind, SimProcRegistry, SolverBackend,
    SolverResult, StandaloneSimProcParts, SymArena, SymBinaryOp, SymExprId, SymMem, SymSolver,
    SymTarget, SymUnaryOp, apply_builtin, verify_f2_auto, verify_f2_with_backend,
};

const fn addr(off: u64) -> Address {
    Address::new(DEFAULT_RAM_SPACE, off)
}

fn make_mid(name: &str, param_bits: &[u16]) -> (MidFunc, Vec<ValueId>) {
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
    let mut ps = Vec::new();
    for (i, &bits) in param_bits.iter().enumerate() {
        let v = mid.alloc_value(ValueInfo::new(bits, ValueOrigin::Param(i)));
        mid.params.push(v);
        ps.push(v);
    }
    (mid, ps)
}

#[test]
fn pure_rust_cdcl_bitblaster_sat_and_unsat() {
    let solver = PureRustBvSolver::default();

    // 1. Coupled 32-bit bitwise + arithmetic: (x ^ y) == 0x1234_5678 && (x + y) == 0x9abc_def0
    // (solvable since (sum - xor) = 2 * (x & y) is even and ((sum - xor)/2) & xor == 0)
    let mut a = SymArena::default();
    let x = a.var("x", 32).expect("x");
    let y = a.var("y", 32).expect("y");
    let xr = a.binary(SymBinaryOp::BitXor, x, y).expect("xor");
    let sm = a.binary(SymBinaryOp::Add, x, y).expect("add");
    let k_xor = a.bv_const(32, 0x0f0f_0f0f).expect("kx");
    let k_sum = a.bv_const(32, 0x0f0f_0f0f + 2 * 0x1010_1010).expect("ks");
    let c1 = a.binary(SymBinaryOp::Eq, xr, k_xor).expect("c1");
    let c2 = a.binary(SymBinaryOp::Eq, sm, k_sum).expect("c2");
    match solver.check_sat(&a, &[c1, c2], 2_000) {
        SolverResult::Sat(m) => {
            assert!(a.verify_model(&[c1, c2], &m));
            assert_eq!(m["x"] ^ m["y"], 0x0f0f_0f0f);
            assert_eq!(
                (m["x"] + m["y"]) & 0xffff_ffff,
                0x0f0f_0f0f + 2 * 0x1010_1010
            );
        }
        other => panic!("expected Sat, got {other:?}"),
    }

    // 2. Provable UNSAT: (x ^ y) and (x + y) with opposite parity (impossible: (x^y) & 1 == (x+y) & 1).
    let mut a_un = SymArena::default();
    let ux = a_un.var("x", 16).expect("x");
    let uy = a_un.var("y", 16).expect("y");
    let uxr = a_un.binary(SymBinaryOp::BitXor, ux, uy).expect("xor");
    let usm = a_un.binary(SymBinaryOp::Add, ux, uy).expect("add");
    let uk1 = a_un.bv_const(16, 0x1234).expect("k1");
    let uk2 = a_un.bv_const(16, 0x1235).expect("k2");
    let uc1 = a_un.binary(SymBinaryOp::Eq, uxr, uk1).expect("uc1");
    let uc2 = a_un.binary(SymBinaryOp::Eq, usm, uk2).expect("uc2");
    assert_eq!(
        solver.check_sat(&a_un, &[uc1, uc2], 2_000),
        SolverResult::Unsat
    );

    // 3. Shifts, signed/unsigned comparisons, extensions, concat/extract, mul, udiv/urem, neg/not.
    let mut b = SymArena::default();
    let v = b.var("v", 16).expect("v");
    let sh = b.bv_const(16, 3).expect("sh");
    let shl = b.binary(SymBinaryOp::Shl, v, sh).expect("shl");
    let tgt = b.bv_const(16, 0x02a0).expect("tgt");
    let eq_sh = b.binary(SymBinaryOp::Eq, shl, tgt).expect("eq_sh");
    let zero16 = b.bv_const(16, 0).expect("z");
    let is_neg = b.binary(SymBinaryOp::SLt, v, zero16).expect("slt");
    match solver.check_sat(&b, &[eq_sh, is_neg], 2_000) {
        SolverResult::Sat(m) => {
            assert!(b.verify_model(&[eq_sh, is_neg], &m));
            assert_eq!((m["v"] << 3) & 0xffff, 0x02a0);
            assert!((m["v"] & 0x8000) != 0);
        }
        other => panic!("expected Sat for shift+slt, got {other:?}"),
    }

    // 4. Tight conflict budget fails closed with Unknown, never spurious Unsat.
    let tiny_solver = PureRustBvSolver {
        seed: 1,
        max_trials: 0,
        sat_budget: SatBudget {
            max_vars: 8,
            max_clauses: 8,
            max_conflicts: 1,
            max_propagations: 1,
            max_mul_bits: 4,
            max_div_bits: 4,
        },
    };
    let mut c = SymArena::default();
    let p = c.var("p", 32).expect("p");
    let q = c.var("q", 32).expect("q");
    let prod = c.binary(SymBinaryOp::Mul, p, q).expect("mul");
    let k = c.bv_const(32, 0x0001_0003).expect("k");
    let eq = c.binary(SymBinaryOp::Eq, prod, k).expect("eq");
    assert!(matches!(
        tiny_solver.check_sat(&c, &[eq], 100),
        SolverResult::Unknown(_)
    ));

    // 5. Concat/extract/sext/zext/ite + unary neg/not + bool ops.
    let mut d = SymArena::default();
    let lo = d.var("lo", 8).expect("lo");
    let hi = d.var("hi", 8).expect("hi");
    let joined = d.concat(hi, lo).expect("concat");
    let ext = d.extract(4, 8, joined).expect("extract");
    let want = d.bv_const(8, 0xbc).expect("want");
    let e_ext = d.binary(SymBinaryOp::Eq, ext, want).expect("e_ext");
    let neg_lo = d.unary(SymUnaryOp::Neg, lo).expect("neg");
    let se = d.sext(16, neg_lo).expect("sext");
    let dz = d.bv_const(16, 0).expect("z");
    let lo_nz = d.binary(SymBinaryOp::Ne, se, dz).expect("nz");
    let both = d.binary(SymBinaryOp::BoolAnd, e_ext, lo_nz).expect("and");
    match SolverBackend::PureRust
        .build_solver()
        .check_sat(&d, &[both], 2_000)
    {
        SolverResult::Sat(m) => assert!(d.verify_model(&[both], &m)),
        other => panic!("expected Sat, got {other:?}"),
    }

    // 6. Auto & Z3 backends both succeed out of the box (falling back to pure-Rust if z3 absent).
    for backend in [
        SolverBackend::Auto,
        SolverBackend::PureRust,
        SolverBackend::Z3,
    ] {
        assert_eq!(
            backend.build_solver().check_sat(&a_un, &[uc1, uc2], 2_000),
            SolverResult::Unsat
        );
    }

    // 7. Two-variable division & remainder.
    let mut dv = SymArena::default();
    let num = dv.var("num", 8).expect("num");
    let den = dv.var("den", 8).expect("den");
    let qv = dv.binary(SymBinaryOp::UDiv, num, den).expect("udiv");
    let rv = dv.binary(SymBinaryOp::URem, num, den).expect("urem");
    let dv5 = dv.bv_const(8, 5).expect("5");
    let dv3 = dv.bv_const(8, 3).expect("3");
    let dv4 = dv.bv_const(8, 4).expect("4");
    let eq_q = dv.binary(SymBinaryOp::Eq, qv, dv5).expect("eqq");
    let eq_r = dv.binary(SymBinaryOp::Eq, rv, dv3).expect("eqr");
    let den_gt = dv.binary(SymBinaryOp::UGt, den, dv4).expect("dgt");
    match solver.check_sat(&dv, &[eq_q, eq_r, den_gt], 2_000) {
        SolverResult::Sat(m) => assert!(dv.verify_model(&[eq_q, eq_r, den_gt], &m)),
        other => panic!("expected Sat for udiv/urem, got {other:?}"),
    }
}

#[test]
fn verify_f2_auto_proves_bitwise_equivalence_and_finds_divergence() {
    // orig(x, y) = (x ^ y) + 2 * (x & y); cand(x, y) = x + y (8-bit, identical mod 256).
    let (mut orig, op) = make_mid("orig", &[8, 8]);
    let ox = orig.value_expr(op[0]);
    let oy = orig.value_expr(op[1]);
    let oxor = orig.alloc_expr(PureExpr::Binary {
        op: BinaryOp::BitXor,
        bits: 8,
        lhs: ox,
        rhs: oy,
    });
    let oand = orig.alloc_expr(PureExpr::Binary {
        op: BinaryOp::BitAnd,
        bits: 8,
        lhs: ox,
        rhs: oy,
    });
    let one = orig.const_expr(8, 1);
    let twice = orig.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Shl,
        bits: 8,
        lhs: oand,
        rhs: one,
    });
    let ores = orig.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Add,
        bits: 8,
        lhs: oxor,
        rhs: twice,
    });
    let _b = orig.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            origin_range: AddrRange::new(DEFAULT_RAM_SPACE, 0x1000, 0x1010).expect("range"),
            phis: Vec::new(),
            mem_phi: None,
            effects: Vec::new(),
            term: Terminator::Return(vec![ores]),
            is_internal: false,
        },
    );

    let (mut cand, cp) = make_mid("cand", &[8, 8]);
    let cx = cand.value_expr(cp[0]);
    let cy = cand.value_expr(cp[1]);
    let cres = cand.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Add,
        bits: 8,
        lhs: cx,
        rhs: cy,
    });
    let _cb = cand.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            origin_range: AddrRange::new(DEFAULT_RAM_SPACE, 0x1000, 0x1010).expect("range"),
            phis: Vec::new(),
            mem_phi: None,
            effects: Vec::new(),
            term: Terminator::Return(vec![cres]),
            is_internal: false,
        },
    );

    let out = verify_f2_with_backend(
        &orig,
        &cand,
        SolverBackend::PureRust,
        &ConcolicConfig::default(),
    );
    assert!(matches!(out.status, RungStatus::Pass { .. }), "got {out:?}");
    let out_auto = verify_f2_auto(&orig, &cand, &ConcolicConfig::default());
    assert!(
        matches!(out_auto.status, RungStatus::Pass { .. }),
        "got {out_auto:?}"
    );

    // Divergent candidate: x ^ y != x + y.
    let (mut bad, bp) = make_mid("bad", &[8, 8]);
    let bx = bad.value_expr(bp[0]);
    let by = bad.value_expr(bp[1]);
    let bres = bad.alloc_expr(PureExpr::Binary {
        op: BinaryOp::BitXor,
        bits: 8,
        lhs: bx,
        rhs: by,
    });
    let _bb = bad.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            origin_range: AddrRange::new(DEFAULT_RAM_SPACE, 0x1000, 0x1010).expect("range"),
            phis: Vec::new(),
            mem_phi: None,
            effects: Vec::new(),
            term: Terminator::Return(vec![bres]),
            is_internal: false,
        },
    );
    let fail = verify_f2_with_backend(
        &orig,
        &bad,
        SolverBackend::PureRust,
        &ConcolicConfig::default(),
    );
    assert!(
        matches!(fail.status, RungStatus::Fail { .. }),
        "got {fail:?}"
    );
}

fn run_sp(
    kind: SimProcKind,
    arena: &mut SymArena,
    mem: &mut SymMem,
    heap: &mut SimHeapState,
    args: &[SymExprId],
    fresh: &mut u32,
) -> gndli_query::SimProcOutcome {
    let mut pc = Vec::new();
    let cfg = SimProcConfig::default();
    let mut ctx = SimProcContext::standalone(StandaloneSimProcParts {
        arena,
        mem,
        heap,
        path_condition: &mut pc,
        space: DEFAULT_RAM_SPACE,
        view: None,
        args,
        ret_bits: 64,
        config: &cfg,
        fresh,
    });
    apply_builtin(kind, &mut ctx).expect("simproc apply")
}

#[test]
fn core_simprocs_and_concolic_wiring() {
    let mut arena = SymArena::default();
    let mut mem = SymMem::new(false);
    let mut heap = SimHeapState::new();
    let mut fresh = 0u32;

    // malloc + calloc + free + double-free + invalid-free.
    let sz32 = arena.bv_const(64, 32).expect("32");
    let m1 = run_sp(
        SimProcKind::Malloc,
        &mut arena,
        &mut mem,
        &mut heap,
        &[sz32],
        &mut fresh,
    );
    let p1 = m1.return_val.expect("ptr");
    let p1_addr = arena.as_const(p1).expect("const").1 as u64;
    assert!(p1_addr >= SimProcConfig::default().heap_base);

    let nm = arena.bv_const(64, 4).expect("4");
    let es = arena.bv_const(64, 4).expect("4");
    let c1 = run_sp(
        SimProcKind::Calloc,
        &mut arena,
        &mut mem,
        &mut heap,
        &[nm, es],
        &mut fresh,
    );
    let cp = arena.as_const(c1.return_val.expect("cp")).expect("c").1 as u64;
    let z = mem
        .load(&mut arena, None, DEFAULT_RAM_SPACE, cp, 4)
        .expect("ld")
        .expect("some");
    assert_eq!(arena.as_const(z), Some((32, 0)));

    // calloc overflow -> NULL.
    let huge = arena.bv_const(64, u128::from(u64::MAX)).expect("huge");
    let ov = run_sp(
        SimProcKind::Calloc,
        &mut arena,
        &mut mem,
        &mut heap,
        &[huge, es],
        &mut fresh,
    );
    assert_eq!(arena.as_const(ov.return_val.expect("null")), Some((64, 0)));

    assert!(
        run_sp(
            SimProcKind::Free,
            &mut arena,
            &mut mem,
            &mut heap,
            &[p1],
            &mut fresh
        )
        .heap_fault
        .is_none()
    );
    assert_eq!(
        run_sp(
            SimProcKind::Free,
            &mut arena,
            &mut mem,
            &mut heap,
            &[p1],
            &mut fresh
        )
        .heap_fault,
        Some(HeapFault::DoubleFree { ptr: p1_addr })
    );
    let bad_p = arena.bv_const(64, 0x1234).expect("bad");
    assert_eq!(
        run_sp(
            SimProcKind::Free,
            &mut arena,
            &mut mem,
            &mut heap,
            &[bad_p],
            &mut fresh
        )
        .heap_fault,
        Some(HeapFault::InvalidFree { ptr: 0x1234 })
    );

    // memset + memcpy + overlapping memmove.
    let buf = 0x2000u64;
    mem.write_concrete(addr(buf), b"ABCDEF");
    let dst_a = arena.bv_const(64, u128::from(buf + 2)).expect("d");
    let src_a = arena.bv_const(64, u128::from(buf)).expect("s");
    let n4 = arena.bv_const(64, 4).expect("n");
    let _mv = run_sp(
        SimProcKind::Memmove,
        &mut arena,
        &mut mem,
        &mut heap,
        &[dst_a, src_a, n4],
        &mut fresh,
    );
    let mut got = [0u8; 6];
    for (i, slot) in got.iter_mut().enumerate() {
        let b = mem
            .load(&mut arena, None, DEFAULT_RAM_SPACE, buf + i as u64, 1)
            .expect("l")
            .expect("s");
        *slot = arena.as_const(b).expect("c").1 as u8;
    }
    assert_eq!(&got, b"ABABCD");

    let copy_dst = arena.bv_const(64, 0x2100).expect("cd");
    let _cp_out = run_sp(
        SimProcKind::Memcpy,
        &mut arena,
        &mut mem,
        &mut heap,
        &[copy_dst, src_a, n4],
        &mut fresh,
    );
    let fill_c = arena.bv_const(32, u128::from(b'Z')).expect("Z");
    let n2 = arena.bv_const(64, 2).expect("2");
    let _ms = run_sp(
        SimProcKind::Memset,
        &mut arena,
        &mut mem,
        &mut heap,
        &[copy_dst, fill_c, n2],
        &mut fresh,
    );

    // Symbolic memcmp & strcmp & strncmp & strlen solved in a single pass with CDCL bit-blaster.
    let sym_buf = 0x3000u64;
    for i in 0..4u64 {
        let v = arena.var(format!("k_{i}"), 8).expect("v");
        mem.store(&mut arena, DEFAULT_RAM_SPACE, sym_buf + i, 1, v)
            .expect("st");
    }
    let nul = arena.bv_const(8, 0).expect("nul");
    mem.store(&mut arena, DEFAULT_RAM_SPACE, sym_buf + 4, 1, nul)
        .expect("st");
    mem.write_concrete(addr(0x3100), b"PASS\0");

    let pa = arena.bv_const(64, u128::from(sym_buf)).expect("pa");
    let pb = arena.bv_const(64, 0x3100).expect("pb");
    let cmp = run_sp(
        SimProcKind::Memcmp,
        &mut arena,
        &mut mem,
        &mut heap,
        &[pa, pb, n4],
        &mut fresh,
    );
    let z32 = arena.bv_const(32, 0).expect("z");
    let four64 = arena.bv_const(64, 4).expect("4");
    let cmp_eq = arena
        .binary(SymBinaryOp::Eq, cmp.return_val.expect("rv"), z32)
        .expect("eq");
    let slen = run_sp(
        SimProcKind::Strlen,
        &mut arena,
        &mut mem,
        &mut heap,
        &[pa],
        &mut fresh,
    );
    let len_eq = arena
        .binary(SymBinaryOp::Eq, slen.return_val.expect("rv"), four64)
        .expect("eq");
    let scmp = run_sp(
        SimProcKind::Strcmp,
        &mut arena,
        &mut mem,
        &mut heap,
        &[pa, pb],
        &mut fresh,
    );
    let scmp_eq = arena
        .binary(SymBinaryOp::Eq, scmp.return_val.expect("rv"), z32)
        .expect("eq");
    let sncmp = run_sp(
        SimProcKind::Strncmp,
        &mut arena,
        &mut mem,
        &mut heap,
        &[pa, pb, n2],
        &mut fresh,
    );
    let sncmp_eq = arena
        .binary(SymBinaryOp::Eq, sncmp.return_val.expect("rv"), z32)
        .expect("eq");

    let solver = PureRustBvSolver::default();
    match solver.check_sat(&arena, &[cmp_eq, len_eq, scmp_eq, sncmp_eq], 2_000) {
        SolverResult::Sat(m) => {
            let solved: Vec<u8> = (0..4).map(|i| m[&format!("k_{i}")] as u8).collect();
            assert_eq!(&solved, b"PASS");
        }
        other => panic!("expected Sat PASS, got {other:?}"),
    }

    // Registry symbol normalization & ConcolicEngine direct call wiring.
    let reg = SimProcRegistry::default();
    assert!(reg.resolve("malloc@plt").is_some());
    assert!(reg.resolve("__imp_memcpy").is_some());
    assert_eq!(
        SimProcKind::from_symbol("plt.sec.strlen"),
        Some(SimProcKind::Strlen)
    );

    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    {
        let mut tx = db.begin();
        let _id = tx
            .add_symbol(
                "malloc@plt",
                addr(0x4000),
                0,
                SymbolKind::Import,
                None,
                Provenance::certain(ProvenanceKind::Loader, "test"),
            )
            .expect("add_symbol");
        tx.commit().expect("commit");
    }
    let view = db.view();
    let (mut func, _ps) = make_mid("caller", &[]);
    let ret_v = func.alloc_value(ValueInfo::new(64, ValueOrigin::Effect(EffectId(0))));
    let sz_e = func.const_expr(64, 16);
    let call_eff = func.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x4000)),
            args: vec![sz_e],
            rets: vec![ret_v],
            in_mem: MemVer(0),
            out_mem: MemVer(1),
        },
        Some(addr(0x1004)),
    );
    let ret_e = func.value_expr(ret_v);
    let _b = func.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            origin_range: AddrRange::new(DEFAULT_RAM_SPACE, 0x1000, 0x1010).expect("range"),
            phis: Vec::new(),
            mem_phi: None,
            effects: vec![call_eff],
            term: Terminator::Return(vec![ret_e]),
            is_internal: false,
        },
    );
    let engine = ConcolicEngine::default();
    let mut sum_arena = SymArena::default();
    let (summaries, _rep) = engine
        .summarize_paths(&func, &mut sum_arena, &solver)
        .expect("summarize");
    assert!(!summaries[0].complete); // without view, malloc@plt unresolved
    let rep_auto = engine
        .explore_auto(&func, Some(&view), SymTarget::Return)
        .expect("explore_auto");
    assert_eq!(rep_auto.witnesses.len(), 1);
}

#[test]
fn audit_regressions_width_conflict_depth_and_simprocs() {
    let solver = PureRustBvSolver::default();

    // 1. BLOCKER 1 panic counterexample: conflicting widths for variable `x`.
    let mut a1 = SymArena::default();
    let x8 = a1.var("x", 8).expect("x8");
    let x16 = a1.var("x", 16).expect("x16");
    let y16 = a1.var("y", 16).expect("y16");
    let cat = a1.concat(x16, x8).expect("cat");
    let y24 = a1.zext(24, y16).expect("zext");
    let ne = a1.binary(SymBinaryOp::Ne, cat, y24).expect("ne");
    let c200 = a1.bv_const(8, 200).expect("200");
    let ule = a1.binary(SymBinaryOp::ULe, x8, c200).expect("ule");
    assert!(matches!(
        solver.check_sat(&a1, &[ne, ule], 1_000),
        SolverResult::Unknown(_)
    ));

    // 2. BLOCKER 1 spurious-Unsat counterexample.
    let mut a2 = SymArena::default();
    let ax8 = a2.var("x", 8).expect("x8");
    let ax16 = a2.var("x", 16).expect("x16");
    let ay = a2.var("y", 16).expect("y");
    let ylo = a2.extract(0, 8, ay).expect("ylo");
    let yhi = a2.extract(8, 8, ay).expect("yhi");
    let e1 = a2.binary(SymBinaryOp::Eq, ylo, ax8).expect("e1");
    let xr = a2.binary(SymBinaryOp::BitXor, ax16, ay).expect("xr");
    let c100 = a2.bv_const(16, 0x100).expect("100");
    let e2 = a2.binary(SymBinaryOp::Eq, xr, c100).expect("e2");
    let z8 = a2.bv_const(8, 0).expect("z8");
    let e3 = a2.binary(SymBinaryOp::Eq, yhi, z8).expect("e3");
    assert!(matches!(
        solver.check_sat(&a2, &[e1, e2, e3], 1_000),
        SolverResult::Unknown(_)
    ));

    // 3. MAJOR 5: deep 10,000-node linear chain must not stack-overflow.
    let mut deep = SymArena::default();
    let mut cur = deep.var("d", 8).expect("d");
    let one8 = deep.bv_const(8, 1).expect("1");
    for _ in 0..10_000 {
        cur = deep.binary(SymBinaryOp::Add, cur, one8).expect("add");
    }
    let zero8 = deep.bv_const(8, 0).expect("0");
    let eq0 = deep.binary(SymBinaryOp::Eq, cur, zero8).expect("eq0");
    let res = solver.check_sat(&deep, &[eq0], 2_000);
    assert!(matches!(
        res,
        SolverResult::Sat(_) | SolverResult::Unknown(_)
    ));

    // 4. MAJOR 2: 8-bit symbolic malloc size must not narrow path_condition to `n <= 0`.
    let mut arena = SymArena::default();
    let mut mem = SymMem::new(false);
    let mut heap = SimHeapState::new();
    let mut pc = Vec::new();
    let mut fresh = 0u32;
    let cfg = SimProcConfig::default();
    let n8 = arena.var("n", 8).expect("n");
    let c10 = arena.bv_const(8, 10).expect("10");
    let n_eq_10 = arena.binary(SymBinaryOp::Eq, n8, c10).expect("eq");
    pc.push(n_eq_10);
    let out_m = {
        let args = [n8];
        let mut ctx = SimProcContext::standalone(StandaloneSimProcParts {
            arena: &mut arena,
            mem: &mut mem,
            heap: &mut heap,
            path_condition: &mut pc,
            space: DEFAULT_RAM_SPACE,
            view: None,
            args: &args,
            ret_bits: 64,
            config: &cfg,
            fresh: &mut fresh,
        });
        apply_builtin(SimProcKind::Malloc, &mut ctx).expect("malloc")
    };
    assert!(!out_m.complete);
    assert_eq!(pc.len(), 1); // no `n <= 0` constraint pushed
    assert!(matches!(
        solver.check_sat(&arena, &pc, 1_000),
        SolverResult::Sat(_)
    ));

    // 5. MAJOR 3: truncated memcmp/strlen/strcmp/strncmp return symbolic tail, never fabricated 0/len.
    let small_cfg = SimProcConfig {
        max_scan_bytes: 8,
        ..SimProcConfig::default()
    };
    let s1 = 0x6000u64;
    let s2 = 0x6100u64;
    mem.write_concrete(addr(s1), b"AAAAAAAAAAAAX\0");
    mem.write_concrete(addr(s2), b"AAAAAAAAAAAAY\0");
    let ps1 = arena.bv_const(64, u128::from(s1)).expect("s1");
    let ps2 = arena.bv_const(64, u128::from(s2)).expect("s2");
    let n14 = arena.bv_const(64, 14).expect("14");
    for (kind, args) in [
        (SimProcKind::Memcmp, vec![ps1, ps2, n14]),
        (SimProcKind::Strcmp, vec![ps1, ps2]),
        (SimProcKind::Strncmp, vec![ps1, ps2, n14]),
        (SimProcKind::Strlen, vec![ps1]),
    ] {
        let mut ctx = SimProcContext::standalone(StandaloneSimProcParts {
            arena: &mut arena,
            mem: &mut mem,
            heap: &mut heap,
            path_condition: &mut pc,
            space: DEFAULT_RAM_SPACE,
            view: None,
            args: &args,
            ret_bits: 64,
            config: &small_cfg,
            fresh: &mut fresh,
        });
        let r = apply_builtin(kind, &mut ctx).expect("sp");
        assert!(!r.complete, "{kind:?} should be incomplete on truncation");
        assert!(
            arena.as_const(r.return_val.expect("rv")).is_none(),
            "{kind:?} must not fabricate a concrete result on truncation"
        );
    }

    // 6. MAJOR 4: 32-bit malloc stays non-null in 32-bit space and 32-bit calloc detects u32 overflow.
    let mut heap32 = SimHeapState::new();
    let sz16 = arena.bv_const(32, 16).expect("16");
    let m32 = {
        let args = [sz16];
        let mut ctx = SimProcContext::standalone(StandaloneSimProcParts {
            arena: &mut arena,
            mem: &mut mem,
            heap: &mut heap32,
            path_condition: &mut pc,
            space: DEFAULT_RAM_SPACE,
            view: None,
            args: &args,
            ret_bits: 32,
            config: &cfg,
            fresh: &mut fresh,
        });
        apply_builtin(SimProcKind::Malloc, &mut ctx).expect("m32")
    };
    let p32 = arena.as_const(m32.return_val.expect("rv")).expect("const");
    assert_eq!(p32.0, 32);
    assert_ne!(p32.1 & 0xffff_ffff, 0);
    assert!(p32.1 <= u128::from(u32::MAX));

    let c64k = arena.bv_const(32, 0x1_0000).expect("64k");
    let ov32 = {
        let args = [c64k, c64k];
        let mut ctx = SimProcContext::standalone(StandaloneSimProcParts {
            arena: &mut arena,
            mem: &mut mem,
            heap: &mut heap32,
            path_condition: &mut pc,
            space: DEFAULT_RAM_SPACE,
            view: None,
            args: &args,
            ret_bits: 32,
            config: &cfg,
            fresh: &mut fresh,
        });
        apply_builtin(SimProcKind::Calloc, &mut ctx).expect("c32")
    };
    assert_eq!(
        arena.as_const(ov32.return_val.expect("null")),
        Some((32, 0))
    );

    // 7. MINOR 3: heap_base == 0 never returns NULL; _memset resolves; __memcpy_chk is excluded;
    // leading non-matching symbol `$x` does not mask `free@plt`; ConcolicReport surfaces HeapFault.
    let zero_cfg = SimProcConfig {
        heap_base: 0,
        ..SimProcConfig::default()
    };
    let mut hz = SimHeapState::new();
    let ptr_z = hz.allocate(8, &zero_cfg).expect("alloc");
    assert_ne!(ptr_z, 0);
    assert_eq!(
        SimProcKind::from_symbol("_memset"),
        Some(SimProcKind::Memset)
    );
    assert_eq!(
        SimProcKind::from_symbol("_memcmp"),
        Some(SimProcKind::Memcmp)
    );
    assert_eq!(
        SimProcKind::from_symbol("_strncmp"),
        Some(SimProcKind::Strncmp)
    );
    assert_eq!(SimProcKind::from_symbol("__memcpy_chk"), None);
    assert!(
        SimProcRegistry::default()
            .resolve("__memcpy_chk@plt")
            .is_none()
    );

    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    {
        let mut tx = db.begin();
        let prov = Provenance::certain(ProvenanceKind::Loader, "test");
        let _s0 = tx
            .add_symbol("$x", addr(0x5000), 0, SymbolKind::Label, None, prov.clone())
            .expect("s0");
        let _s1 = tx
            .add_symbol("free@plt", addr(0x5000), 0, SymbolKind::Import, None, prov)
            .expect("s1");
        tx.commit().expect("commit");
    }
    let view = db.view();
    let (mut func, _ps) = make_mid("bad_free", &[]);
    let bad_ptr = func.const_expr(64, 0xdead);
    let eff = func.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x5000)),
            args: vec![bad_ptr],
            rets: Vec::new(),
            in_mem: MemVer(0),
            out_mem: MemVer(1),
        },
        Some(addr(0x1004)),
    );
    let _b = func.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            origin_range: AddrRange::new(DEFAULT_RAM_SPACE, 0x1000, 0x1010).expect("range"),
            phis: Vec::new(),
            mem_phi: None,
            effects: vec![eff],
            term: Terminator::Return(Vec::new()),
            is_internal: false,
        },
    );
    let rep = ConcolicEngine::default()
        .explore_auto(&func, Some(&view), SymTarget::Return)
        .expect("explore");
    assert_eq!(
        rep.heap_faults,
        vec![HeapFault::InvalidFree { ptr: 0xdead }]
    );
}

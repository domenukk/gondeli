//! Offline tests for SMT solvers (`PureRustBvSolver` + `Z3CliSolver`), `ConcolicEngine`,
//! `promote_finding_with_emu`, and the F0–F5 equivalence/anti-gaming verifier.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, AddressSpaceKind, ArchId, BlockId, DEFAULT_RAM_SPACE,
    Endianness, FuncId, Function, Perms, ProgramDb, Provenance, ProvenanceKind, RevisionId,
    Segment, Varnode,
};
use gndli_decomp::{ExemptionKind, F0Accounting, F0Entry, F0Status};
use gndli_emu::{Emulator, EmulatorConfig, NondetPayload, PagePerm, TtdCursor, TtdLog};
use gndli_ir::{
    BinaryOp, EffectOp, MemVer, MidBlock, MidFunc, PhiNode, PureExpr, Terminator, ValueId,
    ValueInfo, ValueOrigin,
};
use gndli_query::{
    ConcolicConfig, ConcolicEngine, DiffInput, DiffTrace, Finding, FindingFidelity, PinnedSpan,
    PureRustBvSolver, Rung, RungStatus, Severity, SolverResult, SymArena, SymBinaryOp, SymMem,
    SymSolver, SymTarget, TtdParityRun, VerifyReport, Z3CliSolver, encode_smtlib2,
    escape_smt_ident, promote_finding_with_emu, verify_f0, verify_f1, verify_f2, verify_f3,
    verify_f4, verify_f4_replay, verify_f5,
};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef,
};

const fn addr(off: u64) -> Address {
    Address::new(DEFAULT_RAM_SPACE, off)
}

fn z3_available() -> bool {
    let mut arena = SymArena::default();
    let x = arena.var("x", 8).expect("var");
    let c = arena.bv_const(8, 1).expect("const");
    let eq = arena.binary(SymBinaryOp::Eq, x, c).expect("eq");
    matches!(
        Z3CliSolver::from_path().check_sat(&arena, &[eq], 2_000),
        SolverResult::Sat(_)
    )
}

#[test]
fn solvers_basic_bv_constraints() {
    let mut solvers: Vec<(&str, Box<dyn SymSolver>)> =
        vec![("pure", Box::new(PureRustBvSolver::default()))];
    if z3_available() {
        solvers.push(("z3", Box::new(Z3CliSolver::from_path())));
    }

    for (label, solver) in solvers {
        // 1. x == 0xdeadbeef
        let mut a = SymArena::default();
        let x = a.var("x", 32).unwrap();
        let c = a.bv_const(32, 0xdead_beef).unwrap();
        let eq = a.binary(SymBinaryOp::Eq, x, c).unwrap();
        assert!(
            matches!(solver.check_sat(&a, &[eq], 1_000), SolverResult::Sat(m) if m["x"] == 0xdead_beef),
            "{label}: eq failed"
        );

        // 2. x ^ 0x55 == 0xaa
        let mut a = SymArena::default();
        let x = a.var("x", 8).unwrap();
        let c55 = a.bv_const(8, 0x55).unwrap();
        let caa = a.bv_const(8, 0xaa).unwrap();
        let xr = a.binary(SymBinaryOp::BitXor, x, c55).unwrap();
        let eq = a.binary(SymBinaryOp::Eq, xr, caa).unwrap();
        assert!(
            matches!(solver.check_sat(&a, &[eq], 1_000), SolverResult::Sat(m) if m["x"] == 0xff),
            "{label}: xor failed"
        );

        // 3. a + b == 100 && a > 60
        let mut ar = SymArena::default();
        let va = ar.var("a", 32).unwrap();
        let vb = ar.var("b", 32).unwrap();
        let c100 = ar.bv_const(32, 100).unwrap();
        let c60 = ar.bv_const(32, 60).unwrap();
        let sum = ar.binary(SymBinaryOp::Add, va, vb).unwrap();
        let e1 = ar.binary(SymBinaryOp::Eq, sum, c100).unwrap();
        let e2 = ar.binary(SymBinaryOp::UGt, va, c60).unwrap();
        match solver.check_sat(&ar, &[e1, e2], 1_000) {
            SolverResult::Sat(m) => {
                assert!(ar.verify_model(&[e1, e2], &m));
                assert!(m["a"] > 60);
            }
            other => panic!("{label}: a+b==100 && a>60 got {other:?}"),
        }

        // 4. x * 3 == 99
        let mut a = SymArena::default();
        let x = a.var("x", 32).unwrap();
        let c3 = a.bv_const(32, 3).unwrap();
        let c99 = a.bv_const(32, 99).unwrap();
        let prod = a.binary(SymBinaryOp::Mul, x, c3).unwrap();
        let eq = a.binary(SymBinaryOp::Eq, prod, c99).unwrap();
        assert!(
            matches!(solver.check_sat(&a, &[eq], 1_000), SolverResult::Sat(m) if m["x"] == 33),
            "{label}: mul odd failed"
        );

        // 5. signed: x <s 0 && x >s -5 (8-bit)
        let mut a = SymArena::default();
        let x = a.var("x", 8).unwrap();
        let c0 = a.bv_const(8, 0).unwrap();
        let cm5 = a.bv_const(8, (-5i8) as u8 as u128).unwrap();
        let p1 = a.binary(SymBinaryOp::SLt, x, c0).unwrap();
        let p2 = a.binary(SymBinaryOp::SGt, x, cm5).unwrap();
        match solver.check_sat(&a, &[p1, p2], 1_000) {
            SolverResult::Sat(m) => assert!(a.verify_model(&[p1, p2], &m)),
            other => panic!("{label}: signed failed: {other:?}"),
        }

        // 6. unsat: x > 10 && x < 5
        let mut a = SymArena::default();
        let x = a.var("x", 32).unwrap();
        let c10 = a.bv_const(32, 10).unwrap();
        let c5 = a.bv_const(32, 5).unwrap();
        let p1 = a.binary(SymBinaryOp::UGt, x, c10).unwrap();
        let p2 = a.binary(SymBinaryOp::ULt, x, c5).unwrap();
        assert_eq!(solver.check_sat(&a, &[p1, p2], 1_000), SolverResult::Unsat);
    }
}

#[test]
fn pure_vs_z3_soundness_crosscheck() {
    if !z3_available() {
        return;
    }
    let pure = PureRustBvSolver::default();
    let z3 = Z3CliSolver::from_path();
    let mut seed = 0xcafe_babe_0001u64;
    let ops = [
        SymBinaryOp::Eq,
        SymBinaryOp::Ne,
        SymBinaryOp::ULt,
        SymBinaryOp::ULe,
        SymBinaryOp::UGt,
        SymBinaryOp::UGe,
        SymBinaryOp::SLt,
        SymBinaryOp::SGt,
    ];
    for _ in 0..80 {
        let mut a = SymArena::default();
        let x = a.var("x", 16).unwrap();
        let mut cs = Vec::new();
        for _ in 0..3 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let op = ops[(seed >> 40) as usize % ops.len()];
            let val = (seed >> 16) as u128 & 0xffff;
            let k = a.bv_const(16, val).unwrap();
            let lhs = if (seed & 3) == 0 {
                let m = a.bv_const(16, ((seed >> 8) as u128) | 1).unwrap();
                a.binary(SymBinaryOp::BitXor, x, m).unwrap()
            } else {
                x
            };
            cs.push(a.binary(op, lhs, k).unwrap());
        }
        let pr = pure.check_sat(&a, &cs, 500);
        let zr = z3.check_sat(&a, &cs, 1_000);
        match (&pr, &zr) {
            (SolverResult::Sat(m), _) => {
                assert!(a.verify_model(&cs, m), "pure returned invalid Sat");
            }
            (SolverResult::Unsat, SolverResult::Sat(zm)) => {
                panic!("SOUNDNESS BUG: pure returned Unsat but z3 returned Sat({zm:?})");
            }
            _ => {}
        }
    }
}

#[test]
fn smt_injection_missing_z3_and_timeout_safety() {
    assert!(escape_smt_ident("|; (exit)|").is_err());
    assert!(escape_smt_ident("a\\b").is_err());
    assert!(escape_smt_ident("a\nb").is_err());
    assert!(escape_smt_ident("a\0b").is_err());
    assert!(escape_smt_ident("").is_err());
    assert_eq!(escape_smt_ident("; (exit)").unwrap(), "|; (exit)|");

    // Collision avoidance with internal node symbol prefix.
    let mut a = SymArena::default();
    let v = a.var("__gndli_n0", 8).unwrap();
    let c = a.bv_const(8, 7).unwrap();
    let eq = a.binary(SymBinaryOp::Eq, v, c).unwrap();
    let (script, _) = encode_smtlib2(&a, &[eq]).unwrap();
    assert!(script.contains("|__gndli_n_0|") || script.contains("|__gndli_n_1|"));

    // Missing z3 returns Unknown without panic.
    let missing = Z3CliSolver::new("/nonexistent/gndli/z3");
    assert!(matches!(
        missing.check_sat(&a, &[eq], 200),
        SolverResult::Unknown(_)
    ));

    if z3_available() {
        let z3 = Z3CliSolver::from_path();
        assert!(
            matches!(z3.check_sat(&a, &[eq], 1_000), SolverResult::Sat(m) if m["__gndli_n0"] == 7)
        );

        // Safely quoted `; (exit)` identifier.
        let mut a2 = SymArena::default();
        let bad = a2.var("; (exit) (assert false)", 8).unwrap();
        let c42 = a2.bv_const(8, 42).unwrap();
        let eq2 = a2.binary(SymBinaryOp::Eq, bad, c42).unwrap();
        assert!(matches!(
            z3.check_sat(&a2, &[eq2], 1_000),
            SolverResult::Sat(m) if m["; (exit) (assert false)"] == 42
        ));

        // Hard 64-bit semiprime factoring with 150 ms timeout must abort cleanly.
        let mut a3 = SymArena::default();
        let x = a3.var("x", 64).unwrap();
        let y = a3.var("y", 64).unwrap();
        let p = a3
            .bv_const(64, 1_000_000_007u128 * 1_000_000_009u128)
            .unwrap();
        let one = a3.bv_const(64, 1).unwrap();
        let prod = a3.binary(SymBinaryOp::Mul, x, y).unwrap();
        let c1 = a3.binary(SymBinaryOp::Eq, prod, p).unwrap();
        let c2 = a3.binary(SymBinaryOp::UGt, x, one).unwrap();
        let c3 = a3.binary(SymBinaryOp::UGt, y, one).unwrap();
        let t0 = Instant::now();
        let res = z3.check_sat(&a3, &[c1, c2, c3], 150);
        assert!(
            matches!(res, SolverResult::Unknown(_)),
            "expected timeout Unknown, got {res:?}"
        );
        assert!(t0.elapsed().as_millis() < 2_500);
    }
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
fn concolic_crackme_and_symmem() {
    let mut arena = SymArena::default();
    let mut mem = SymMem::new(false);
    let val = arena.bv_const(32, 0x1122_3344).unwrap();
    mem.store(&mut arena, DEFAULT_RAM_SPACE, 0x5000, 4, val)
        .unwrap();
    let loaded = mem
        .load(&mut arena, None, DEFAULT_RAM_SPACE, 0x5000, 4)
        .unwrap()
        .unwrap();
    assert_eq!(arena.as_const(loaded), Some((32, 0x1122_3344)));

    // 2-branch crackme: if (x ^ 0x1337 == 0xdead) { if (y + 10 == 42) -> bb2 }
    let (mut mid, ps) = make_mid("crackme", &[32, 32]);
    let xe = mid.value_expr(ps[0]);
    let ye = mid.value_expr(ps[1]);
    let k1 = mid.const_expr(32, 0x1337);
    let k2 = mid.const_expr(32, 0xdead);
    let xr = mid.alloc_expr(PureExpr::Binary {
        op: BinaryOp::BitXor,
        bits: 32,
        lhs: xe,
        rhs: k1,
    });
    let c1 = mid.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Eq,
        bits: 1,
        lhs: xr,
        rhs: k2,
    });
    let k10 = mid.const_expr(32, 10);
    let k42 = mid.const_expr(32, 42);
    let sm = mid.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Add,
        bits: 32,
        lhs: ye,
        rhs: k10,
    });
    let c2 = mid.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Eq,
        bits: 1,
        lhs: sm,
        rhs: k42,
    });
    let zero = mid.const_expr(32, 0);
    let one = mid.const_expr(32, 1);

    mid.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            phis: vec![],
            mem_phi: None,
            effects: vec![],
            term: Terminator::Branch {
                cond: c1,
                then_bb: BlockId(1),
                else_bb: BlockId(3),
            },
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 4).unwrap(),
            is_internal: false,
        },
    );
    mid.blocks.insert(
        BlockId(1),
        MidBlock {
            id: BlockId(1),
            phis: vec![],
            mem_phi: None,
            effects: vec![],
            term: Terminator::Branch {
                cond: c2,
                then_bb: BlockId(2),
                else_bb: BlockId(3),
            },
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1004, 4).unwrap(),
            is_internal: false,
        },
    );
    mid.blocks.insert(
        BlockId(2),
        MidBlock {
            id: BlockId(2),
            phis: vec![],
            mem_phi: None,
            effects: vec![],
            term: Terminator::Return(vec![one]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1008, 4).unwrap(),
            is_internal: false,
        },
    );
    mid.blocks.insert(
        BlockId(3),
        MidBlock {
            id: BlockId(3),
            phis: vec![],
            mem_phi: None,
            effects: vec![],
            term: Terminator::Return(vec![zero]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x100c, 4).unwrap(),
            is_internal: false,
        },
    );

    let engine = ConcolicEngine::default();
    let rep = engine
        .explore(
            &mid,
            SymTarget::Block(BlockId(2)),
            &PureRustBvSolver::default(),
        )
        .unwrap();
    assert_eq!(rep.witnesses.len(), 1);
    assert_eq!(rep.witnesses[0].model["param_0"], 0x1337 ^ 0xdead);
    assert_eq!(rep.witnesses[0].model["param_1"], 32);

    // Promote finding via a tiny mock-ISA Emulator!
    let mut emu = Emulator::new(
        Arc::new(MockBranchDecoder::new()),
        EmulatorConfig::default(),
    );
    emu.mmu_mut()
        .map_range(addr(0x1000), 0x1000, PagePerm::RX | PagePerm::INIT)
        .unwrap();
    emu.mmu_mut()
        .write_bytes_raw(addr(0x1000), &[0, 0, 0, 0, 0, 0, 0, 0], true)
        .unwrap();
    let base_finding = Finding {
        id: "F-1".to_string(),
        rule_id: "CWE-121".to_string(),
        cwe: Some("CWE-121".to_string()),
        title: "test".to_string(),
        severity: Severity::High,
        fidelity: FindingFidelity::F1,
        func_addr: addr(0x1000),
        site_addr: addr(0x1004),
        message: "test".to_string(),
        evidence: vec![],
    };
    let promoted = promote_finding_with_emu(
        &base_finding,
        &rep.witnesses[0],
        &mut emu,
        addr(0x1004),
        16,
        None,
        |e, w| {
            e.set_pc(addr(0x1000));
            e.set_reg("R0", w.model["param_0"])?;
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(promoted.fidelity, FindingFidelity::F3);

    // Wrong witness must NOT promote to F3 (stays F2).
    let mut bad_w = rep.witnesses[0].clone();
    bad_w.model.insert("param_0".to_string(), 0);
    let not_reached = promote_finding_with_emu(
        &base_finding,
        &bad_w,
        &mut emu,
        addr(0x1004),
        16,
        None,
        |e, w| {
            e.set_pc(addr(0x1000));
            e.set_reg("R0", w.model["param_0"])?;
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(not_reached.fidelity, FindingFidelity::F2);

    // Also verify live F4 deterministic TTD replay on the same mock emulator.
    emu.set_pc(addr(0x1000));
    emu.set_reg("R0", 0x1337 ^ 0xdead).unwrap();
    let snap = emu.snapshot();
    let (f4_out, _dig, _log) = verify_f4_replay(&mut emu, &snap, 2, 1).unwrap();
    assert!(f4_out.status.is_verified());
}

struct MockBranchDecoder {
    info: IsaInfo,
}

impl MockBranchDecoder {
    fn new() -> Self {
        let regs = RegisterMap::new(
            AddressSpaceId(1),
            vec![
                RegisterDef {
                    name: "R0".to_string(),
                    offset: 0,
                    size: 8,
                },
                RegisterDef {
                    name: "PC".to_string(),
                    offset: 8,
                    size: 8,
                },
                RegisterDef {
                    name: "SP".to_string(),
                    offset: 16,
                    size: 8,
                },
            ],
        );
        let info = IsaInfo {
            language_id: "MOCK:LE:64:default".to_string(),
            arch: ArchId::Custom(99),
            endian: Endianness::Little,
            addr_bits: 64,
            spaces: vec![
                SpaceDef {
                    id: DEFAULT_RAM_SPACE,
                    name: "ram".to_string(),
                    kind: AddressSpaceKind::Ram,
                    addr_bytes: 8,
                    wordsize: 1,
                    big_endian: false,
                    is_default: true,
                },
                SpaceDef {
                    id: AddressSpaceId(1),
                    name: "register".to_string(),
                    kind: AddressSpaceKind::Register,
                    addr_bytes: 4,
                    wordsize: 1,
                    big_endian: false,
                    is_default: false,
                },
                SpaceDef {
                    id: AddressSpaceId(2),
                    name: "unique".to_string(),
                    kind: AddressSpaceKind::Unique,
                    addr_bytes: 4,
                    wordsize: 1,
                    big_endian: false,
                    is_default: false,
                },
                SpaceDef {
                    id: AddressSpaceId(3),
                    name: "const".to_string(),
                    kind: AddressSpaceKind::Constant,
                    addr_bytes: 8,
                    wordsize: 1,
                    big_endian: false,
                    is_default: false,
                },
            ],
            default_space: DEFAULT_RAM_SPACE,
            const_space: AddressSpaceId(3),
            register_space: AddressSpaceId(1),
            unique_space: AddressSpaceId(2),
            registers: regs,
            context_fields: vec![],
            user_ops: vec![],
            program_counter: Some("PC".to_string()),
            stack_pointer: Some("SP".to_string()),
            default_context: ContextState::default(),
            noflow_mask: ContextState::default(),
            max_inst_len: 4,
            unique_base: 0,
            unique_mask: 0,
        };
        Self { info }
    }
}

impl Decoder for MockBranchDecoder {
    fn decode(
        &self,
        pc: Address,
        _bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let r0 = Varnode {
            space: AddressSpaceId(1),
            offset: 0,
            size: 8,
        };
        let tmp = Varnode {
            space: AddressSpaceId(2),
            offset: 0,
            size: 1,
        };
        let ops = if pc.offset == 0x1000 {
            vec![
                PcodeInst {
                    op: PcodeOp::IntEqual,
                    output: Some(tmp),
                    inputs: vec![
                        r0,
                        Varnode {
                            space: AddressSpaceId(3),
                            offset: 0x1337 ^ 0xdead,
                            size: 8,
                        },
                    ],
                    target_space: None,
                    user_op: None,
                },
                PcodeInst {
                    op: PcodeOp::CBranch,
                    output: None,
                    inputs: vec![
                        Varnode {
                            space: DEFAULT_RAM_SPACE,
                            offset: 0x1004,
                            size: 8,
                        },
                        tmp,
                    ],
                    target_space: None,
                    user_op: None,
                },
                PcodeInst {
                    op: PcodeOp::Branch,
                    output: None,
                    inputs: vec![Varnode {
                        space: DEFAULT_RAM_SPACE,
                        offset: 0x1008,
                        size: 8,
                    }],
                    target_space: None,
                    user_op: None,
                },
            ]
        } else {
            vec![]
        };
        Ok(DecodedInst {
            addr: pc,
            len: 4,
            mnemonic: "NOP".to_string(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: vec![],
        })
    }

    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x42; 32]
    }
}

#[test]
fn verify_f0_f1_f2_f3_f4_f5() {
    // --- F0 ---
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");
    let mut tx = db.begin();
    tx.add_segment(
        Segment::zero_filled(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x100).unwrap(),
            Perms::RX,
            ".text",
            prov.clone(),
        )
        .unwrap(),
    )
    .unwrap();
    let f1 = tx.alloc_func_id();
    let f2 = tx.alloc_func_id();
    tx.put_function(Function::new(f1, addr(0x1000), "real_fn", prov.clone()).with_size(Some(50)))
        .unwrap();
    tx.put_function(Function::new(f2, addr(0x1040), "plt_fn", prov.clone()).with_thunk(true))
        .unwrap();
    tx.commit().unwrap();
    let view = db.view();

    let mut acct = F0Accounting::default();
    acct.entries.insert(
        f1,
        F0Entry {
            func_id: f1,
            name: "real_fn".into(),
            entry: addr(0x1000),
            status: F0Status::Exported {
                symbol: "gndli_real_fn".into(),
            },
        },
    );
    assert!(verify_f0(&view, &acct).status.is_fail()); // missing f2

    acct.entries.insert(
        f2,
        F0Entry {
            func_id: f2,
            name: "plt_fn".into(),
            entry: addr(0x1040),
            status: F0Status::Exempt {
                kind: ExemptionKind::Thunk,
                evidence: "is_thunk".into(),
            },
        },
    );
    assert!(verify_f0(&view, &acct).status.is_verified());

    // Bogus thunk exemption on non-thunk real_fn.
    let mut bogus = acct.clone();
    bogus.entries.insert(
        f1,
        F0Entry {
            func_id: f1,
            name: "real_fn".into(),
            entry: addr(0x1000),
            status: F0Status::Exempt {
                kind: ExemptionKind::Thunk,
                evidence: "fake".into(),
            },
        },
    );
    assert!(verify_f0(&view, &bogus).status.is_fail());

    // Phantom entry.
    let mut phantom = acct.clone();
    phantom.entries.insert(
        FuncId(999),
        F0Entry {
            func_id: FuncId(999),
            name: "ghost".into(),
            entry: addr(0x1080),
            status: F0Status::Exported {
                symbol: "ghost".into(),
            },
        },
    );
    assert!(verify_f0(&view, &phantom).status.is_fail());

    // --- F1 & F2 ---
    let (mut m_add_xx, p_a) = make_mid("add_xx", &[32]);
    let xe = m_add_xx.value_expr(p_a[0]);
    let sum = m_add_xx.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Add,
        bits: 32,
        lhs: xe,
        rhs: xe,
    });
    m_add_xx.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            phis: vec![],
            mem_phi: None,
            effects: vec![],
            term: Terminator::Return(vec![sum]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 4).unwrap(),
            is_internal: false,
        },
    );

    let (mut m_shl, p_b) = make_mid("shl1", &[32]);
    let xe = m_shl.value_expr(p_b[0]);
    let one = m_shl.const_expr(32, 1);
    let sh = m_shl.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Shl,
        bits: 32,
        lhs: xe,
        rhs: one,
    });
    m_shl.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            phis: vec![],
            mem_phi: None,
            effects: vec![],
            term: Terminator::Return(vec![sh]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 4).unwrap(),
            is_internal: false,
        },
    );

    assert_eq!(verify_f1(&m_add_xx, &m_add_xx).score_bps, Some(10_000));
    assert!(verify_f1(&m_add_xx, &m_shl).score_bps.unwrap() < 10_000);

    if z3_available() {
        let z3 = Z3CliSolver::from_path();
        let cfg = ConcolicConfig::default();
        assert!(verify_f2(&m_add_xx, &m_shl, &z3, &cfg).status.is_verified());

        // (x | y) - (x & y) == x ^ y
        let (mut m_mba, pm) = make_mid("mba", &[32, 32]);
        let (mx, my) = (m_mba.value_expr(pm[0]), m_mba.value_expr(pm[1]));
        let or = m_mba.alloc_expr(PureExpr::Binary {
            op: BinaryOp::BitOr,
            bits: 32,
            lhs: mx,
            rhs: my,
        });
        let and = m_mba.alloc_expr(PureExpr::Binary {
            op: BinaryOp::BitAnd,
            bits: 32,
            lhs: mx,
            rhs: my,
        });
        let sub = m_mba.alloc_expr(PureExpr::Binary {
            op: BinaryOp::Sub,
            bits: 32,
            lhs: or,
            rhs: and,
        });
        m_mba.blocks.insert(
            BlockId(0),
            MidBlock {
                id: BlockId(0),
                phis: vec![],
                mem_phi: None,
                effects: vec![],
                term: Terminator::Return(vec![sub]),
                origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 4).unwrap(),
                is_internal: false,
            },
        );
        let (mut m_xor, px) = make_mid("xor", &[32, 32]);
        let (xx, xy) = (m_xor.value_expr(px[0]), m_xor.value_expr(px[1]));
        let xr = m_xor.alloc_expr(PureExpr::Binary {
            op: BinaryOp::BitXor,
            bits: 32,
            lhs: xx,
            rhs: xy,
        });
        m_xor.blocks.insert(
            BlockId(0),
            MidBlock {
                id: BlockId(0),
                phis: vec![],
                mem_phi: None,
                effects: vec![],
                term: Terminator::Return(vec![xr]),
                origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 4).unwrap(),
                is_internal: false,
            },
        );
        assert!(verify_f2(&m_mba, &m_xor, &z3, &cfg).status.is_verified());

        // x /s 2 != x >>s 1 (counterexample must be negative odd!)
        let (mut m_div, pd) = make_mid("sdiv", &[32]);
        let (dx, d2) = (m_div.value_expr(pd[0]), m_div.const_expr(32, 2));
        let dv = m_div.alloc_expr(PureExpr::Binary {
            op: BinaryOp::SDiv,
            bits: 32,
            lhs: dx,
            rhs: d2,
        });
        m_div.blocks.insert(
            BlockId(0),
            MidBlock {
                id: BlockId(0),
                phis: vec![],
                mem_phi: None,
                effects: vec![],
                term: Terminator::Return(vec![dv]),
                origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 4).unwrap(),
                is_internal: false,
            },
        );
        let (mut m_ashr, pa) = make_mid("ashr", &[32]);
        let (ax, a1) = (m_ashr.value_expr(pa[0]), m_ashr.const_expr(32, 1));
        let av = m_ashr.alloc_expr(PureExpr::Binary {
            op: BinaryOp::AShr,
            bits: 32,
            lhs: ax,
            rhs: a1,
        });
        m_ashr.blocks.insert(
            BlockId(0),
            MidBlock {
                id: BlockId(0),
                phis: vec![],
                mem_phi: None,
                effects: vec![],
                term: Terminator::Return(vec![av]),
                origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 4).unwrap(),
                is_internal: false,
            },
        );
        match verify_f2(&m_div, &m_ashr, &z3, &cfg).status {
            RungStatus::Fail {
                counterexample: Some(cx),
                ..
            } => {
                let raw = cx.inputs["param_0"] as u32 as i32;
                assert!(
                    raw < 0 && raw % 2 != 0,
                    "expected negative odd cx, got {raw}"
                );
            }
            other => panic!("expected Fail with cx, got {other:?}"),
        }
    }

    // Truncated loop -> Inconclusive (and is_verified() == false!).
    let (mut m_loop, pl) = make_mid("loop_fn", &[32]);
    let zero_v = m_loop.alloc_value(ValueInfo::new(32, ValueOrigin::Synthetic));
    let phi_v = m_loop.alloc_value(ValueInfo::new(32, ValueOrigin::Phi(BlockId(1))));
    let next_v = m_loop.alloc_value(ValueInfo::new(32, ValueOrigin::Synthetic));
    let zc = m_loop.const_expr(32, 0);
    let e_init = m_loop.alloc_effect(
        EffectOp::Assign {
            dst: zero_v,
            expr: zc,
        },
        Some(addr(0x1000)),
    );
    let pe = m_loop.value_expr(phi_v);
    let one_c = m_loop.const_expr(32, 1);
    let inc = m_loop.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Add,
        bits: 32,
        lhs: pe,
        rhs: one_c,
    });
    let e_inc = m_loop.alloc_effect(
        EffectOp::Assign {
            dst: next_v,
            expr: inc,
        },
        Some(addr(0x1004)),
    );
    let lim_e = m_loop.value_expr(pl[0]);
    let cond = m_loop.alloc_expr(PureExpr::Binary {
        op: BinaryOp::ULt,
        bits: 1,
        lhs: pe,
        rhs: lim_e,
    });
    m_loop.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            phis: vec![],
            mem_phi: None,
            effects: vec![e_init],
            term: Terminator::Jump(BlockId(1)),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 4).unwrap(),
            is_internal: false,
        },
    );
    m_loop.blocks.insert(
        BlockId(1),
        MidBlock {
            id: BlockId(1),
            phis: vec![PhiNode {
                dst: phi_v,
                incoming: vec![(BlockId(0), zero_v), (BlockId(1), next_v)],
            }],
            mem_phi: None,
            effects: vec![e_inc],
            term: Terminator::Branch {
                cond,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1004, 4).unwrap(),
            is_internal: false,
        },
    );
    m_loop.blocks.insert(
        BlockId(2),
        MidBlock {
            id: BlockId(2),
            phis: vec![],
            mem_phi: None,
            effects: vec![],
            term: Terminator::Return(vec![pe]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1008, 4).unwrap(),
            is_internal: false,
        },
    );
    let loop_out = verify_f2(
        &m_loop,
        &m_loop,
        &PureRustBvSolver::default(),
        &ConcolicConfig {
            max_loop_unroll: 3,
            ..Default::default()
        },
    );
    assert!(loop_out.status.is_inconclusive());
    assert!(!loop_out.status.is_verified());

    // --- F3 ---
    let mk_in = |x: u128| DiffInput {
        args: BTreeMap::from([("x".to_string(), x)]),
        stdin: Vec::new(),
    };
    let orig = |inp: &DiffInput, _max: u64| {
        Ok(DiffTrace {
            ret: Some(inp.args["x"] * 2),
            ..Default::default()
        })
    };
    let cand_ok = |inp: &DiffInput, _max: u64| {
        Ok(DiffTrace {
            ret: Some(inp.args["x"] + inp.args["x"]),
            ..Default::default()
        })
    };
    assert!(
        verify_f3(orig, cand_ok, &[mk_in(0), mk_in(7), mk_in(99)], 100)
            .status
            .is_verified()
    );

    let cand_bug = |inp: &DiffInput, _max: u64| {
        let x = inp.args["x"];
        Ok(DiffTrace {
            ret: Some(if x >= 1337 { 0 } else { x * 2 }),
            ..Default::default()
        })
    };
    match verify_f3(orig, cand_bug, &[mk_in(1), mk_in(1_000_000)], 100).status {
        RungStatus::Fail {
            counterexample: Some(cx),
            ..
        } => {
            assert_eq!(cx.inputs["x"], 1337, "expected shrunk counterexample 1337");
            assert!(cx.shrink_steps > 0);
        }
        other => panic!("expected F3 Fail, got {other:?}"),
    }

    // --- F4 ---
    let mut log1 = TtdLog::new();
    log1.push(TtdCursor::at_icount(5), NondetPayload::Rdtsc(1234));
    let mut log2 = TtdLog::new();
    log2.push(TtdCursor::at_icount(5), NondetPayload::Rdtsc(9999));
    let r1 = TtdParityRun {
        log_bytes: log1.to_bytes().unwrap(),
        final_digest: [1; 32],
        target_icount: 10,
        stdout: b"ok".to_vec(),
        exit_code: 0,
    };
    let r2 = TtdParityRun {
        log_bytes: log2.to_bytes().unwrap(),
        ..r1.clone()
    };
    assert!(verify_f4(&r1, &r1).status.is_verified());
    assert!(verify_f4(&r1, &r2).status.is_fail());
    let mut tampered = r1.clone();
    tampered.log_bytes[0] ^= 0xff;
    assert!(verify_f4(&r1, &tampered).status.is_fail());

    // --- F5 ---
    let orig_s = vec![
        PinnedSpan {
            name: "foo".into(),
            addr: addr(0x1000),
            size: 32,
        },
        PinnedSpan {
            name: "bar".into(),
            addr: addr(0x1020),
            size: 16,
        },
    ];
    let cand_fit = vec![
        PinnedSpan {
            name: "foo".into(),
            addr: addr(0x1000),
            size: 32,
        },
        PinnedSpan {
            name: "bar".into(),
            addr: addr(0x1020),
            size: 12,
        },
    ];
    let (o_fit, plan) = verify_f5(&orig_s, &cand_fit);
    assert!(o_fit.status.is_verified());
    assert!(plan.linker_script.contains(".text.foo 0x1000"));
    assert_eq!(plan.total_orig_bytes, 48);
    assert_eq!(plan.total_cand_bytes, 44);

    let cand_big = vec![
        PinnedSpan {
            name: "foo".into(),
            addr: addr(0x1000),
            size: 33,
        },
        PinnedSpan {
            name: "bar".into(),
            addr: addr(0x1020),
            size: 12,
        },
    ];
    assert!(verify_f5(&orig_s, &cand_big).0.status.is_fail());

    // --- VerifyReport ---
    let rep = VerifyReport::new(
        RevisionId {
            seq: 1,
            digest: [0; 32],
        },
        "foo",
        vec![o_fit, loop_out],
    );
    assert_eq!(rep.highest_passed_rung(), Some(Rung::F5));
    assert_eq!(rep.digest, rep.compute_digest());
}

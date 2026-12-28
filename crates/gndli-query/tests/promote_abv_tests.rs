//! Unit and corpus integration tests for `QF_ABV` symbolic arrays, bounded inter-procedural
//! symbex (depth `<= 2`), `PltStubHandler`, `SinkOracle`, and `F1 -> F3` CWE promotion.

use std::collections::BTreeMap;
use std::env;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, AddressSpaceKind, ArchId, DEFAULT_RAM_SPACE, Endianness,
    Perms,
};
use gndli_decomp::classify_exemption;
use gndli_emu::{Emulator, EmulatorConfig, PagePerm, SanitizerKind};
use gndli_ir::{
    BinaryOp, CallTarget, EffectId, EffectOp, MemVer, MidBlock, MidFunc, OptConfig, PureExpr,
    Terminator, ValueInfo, ValueOrigin, build_mid_func,
};
use gndli_lift::{Lifter, LruLiftCache, lift_function};
use gndli_loader::{LoadOptions, load_file};
use gndli_query::{
    ConcolicConfig, ConcolicEngine, Cwe078Oracle, Cwe121Oracle, Cwe134Oracle, Cwe190Oracle,
    Cwe416Oracle, Finding, FindingFidelity, MAX_INTERPROC_CALL_DEPTH, PltCallEvent, PltStubHandler,
    PltTrace, ProbeArg, ProbeInput, PromotionConfig, PureRustBvSolver, QueryBudget, Severity,
    SinkOracle, SolverResult, SymArena, SymBinaryOp, SymMem, SymSolver, SymTarget, Witness,
    Z3CliSolver, contains_format_specifier, contains_shell_metachar, default_oracle_for_finding,
    encode_smtlib2, evaluate_probe, extract_facts_with_isa, promote_cwe_findings,
    promote_finding_with_emu, run_cwe_suite,
};
use gndli_sleigh::{
    CompiledIsa, ContextState, DecodedInst, Decoder, IsaInfo, LanguageRegistry, RegisterDef,
    RegisterMap, SpaceDef,
};

fn addr(off: u64) -> Address {
    Address::new(DEFAULT_RAM_SPACE, off)
}

fn has_z3() -> bool {
    match std::process::Command::new("z3").arg("-version").output() {
        Ok(o) => o.status.success(),
        Err(_err) => false,
    }
}

fn blank_mid(name: &str, entry: u64, param_bits: &[u16]) -> MidFunc {
    let mut m = MidFunc {
        name: name.to_string(),
        entry_addr: addr(entry),
        addr_bits: 64,
        big_endian: false,
        entry: gndli_core::BlockId(0),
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
        let v = m.alloc_value(ValueInfo::new(bits, ValueOrigin::Param(i)));
        m.params.push(v);
    }
    m
}

#[test]
fn qf_abv_arena_logic_and_z3_solve() {
    let mut arena = SymArena::new(4096);
    let x = arena.var("x", 32).unwrap();
    let c = arena.bv_const(32, 7).unwrap();
    let bv_only = arena.binary(SymBinaryOp::Eq, x, c).unwrap();
    let (bv_script, _) = encode_smtlib2(&arena, &[bv_only]).unwrap();
    assert!(bv_script.contains("(set-logic QF_BV)"));
    assert!(!bv_script.contains("QF_ABV"));

    // Read-over-write simplification.
    let buf = arena.array_var("buf").unwrap();
    let i1 = arena.bv_const(64, 1).unwrap();
    let i2 = arena.bv_const(64, 2).unwrap();
    let v42 = arena.bv_const(8, 0x42).unwrap();
    let buf1 = arena.store(buf, i1, v42).unwrap();
    let sel_same = arena.select(buf1, i1).unwrap();
    assert_eq!(arena.as_const(sel_same), Some((8, 0x42)));
    let sel_diff = arena.select(buf1, i2).unwrap();
    assert_eq!(sel_diff, arena.select(buf, i2).unwrap());

    // buf[idx] == 0x42 && idx < 4.
    let idx = arena.var("idx", 64).unwrap();
    let elem = arena.select(buf, idx).unwrap();
    let eq_42 = arena.binary(SymBinaryOp::Eq, elem, v42).unwrap();
    let four = arena.bv_const(64, 4).unwrap();
    let lt_4 = arena.binary(SymBinaryOp::ULt, idx, four).unwrap();

    let (abv_script, _) = encode_smtlib2(&arena, &[eq_42, lt_4]).unwrap();
    assert!(abv_script.contains("(set-logic QF_ABV)"));
    assert!(abv_script.contains("(Array (_ BitVec 64) (_ BitVec 8))"));

    // PureRustBvSolver stays sound (returns Unknown on QF_ABV).
    let pure = PureRustBvSolver::default().check_sat(&arena, &[eq_42, lt_4], 200);
    assert!(matches!(pure, SolverResult::Unknown(_)));

    if has_z3() {
        let z3 = Z3CliSolver::from_path();
        let res = z3.check_sat(&arena, &[eq_42, lt_4], 2_000);
        let SolverResult::Sat(model) = res else {
            panic!("expected z3 Sat for buf[idx] == 0x42 && idx < 4, got {res:?}");
        };
        let solved_idx = model["idx"];
        assert!(solved_idx < 4, "idx={solved_idx} >= 4");
        let key = format!("buf[{solved_idx:#x}]");
        let byte = model
            .get(&key)
            .or_else(|| model.get("buf[default]"))
            .copied()
            .unwrap_or(0);
        assert_eq!(byte, 0x42, "model={model:?}");

        // Store + select constraint across concrete & symbolic indices.
        let v99 = arena.bv_const(8, 0x99).unwrap();
        let b2 = arena.store(buf, i2, v99).unwrap();
        let s2 = arena.select(b2, idx).unwrap();
        let eq_99 = arena.binary(SymBinaryOp::Eq, s2, v99).unwrap();
        let i0 = arena.bv_const(64, 0).unwrap();
        let v01 = arena.bv_const(8, 1).unwrap();
        let s0 = arena.select(buf, i0).unwrap();
        let eq_01 = arena.binary(SymBinaryOp::Eq, s0, v01).unwrap();
        let ne_0 = arena.binary(SymBinaryOp::Ne, idx, i0).unwrap();
        let res2 = z3.check_sat(&arena, &[eq_99, eq_01, lt_4, ne_0], 2_000);
        assert!(matches!(res2, SolverResult::Sat(_)), "got {res2:?}");
    }
}

#[test]
fn symmem_symbolic_load_store_with_z3() {
    if !has_z3() {
        return;
    }
    let mut arena = SymArena::new(4096);
    let mut mem = SymMem::new(false);
    let base = arena.bv_const(64, 0x2000).unwrap();
    let idx = arena.var("idx", 64).unwrap();
    let ptr = arena.binary(SymBinaryOp::Add, base, idx).unwrap();
    let v42 = arena.bv_const(8, 0x42).unwrap();
    mem.write_concrete(addr(0x2002), &[0x42]);
    let loaded = mem.load_sym(&mut arena, DEFAULT_RAM_SPACE, ptr, 1).unwrap();
    let eq = arena.binary(SymBinaryOp::Eq, loaded, v42).unwrap();
    let four = arena.bv_const(64, 4).unwrap();
    let lt = arena.binary(SymBinaryOp::ULt, idx, four).unwrap();
    let res = Z3CliSolver::from_path().check_sat(&arena, &[eq, lt], 2_000);
    let SolverResult::Sat(m) = res else {
        panic!("expected Sat, got {res:?}");
    };
    assert!(m["idx"] < 4);
}

#[test]
fn interproc_two_level_guard_solved() {
    // inner(a): return (a ^ 0x5a) == 0x33   (a == 0x69)
    let mut inner = blank_mid("inner", 0x3000, &[32]);
    let a = inner.alloc_expr(PureExpr::Value(inner.params[0]));
    let c5a = inner.const_expr(32, 0x5a);
    let c33 = inner.const_expr(32, 0x33);
    let xr = inner.alloc_expr(PureExpr::Binary {
        op: BinaryOp::BitXor,
        bits: 32,
        lhs: a,
        rhs: c5a,
    });
    let eq = inner.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Eq,
        bits: 1,
        lhs: xr,
        rhs: c33,
    });
    inner.blocks.insert(
        gndli_core::BlockId(0),
        MidBlock {
            id: gndli_core::BlockId(0),
            phis: vec![],
            mem_phi: None,
            effects: vec![],
            term: Terminator::Return(vec![eq]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x3000, 4).unwrap(),
            is_internal: false,
        },
    );

    // check(x): return inner(x + 1)   (x == 0x68)
    let mut check = blank_mid("check", 0x2000, &[32]);
    let x = check.alloc_expr(PureExpr::Value(check.params[0]));
    let one = check.const_expr(32, 1);
    let xp1 = check.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Add,
        bits: 32,
        lhs: x,
        rhs: one,
    });
    let r_inner = check.alloc_value(ValueInfo::new(
        1,
        ValueOrigin::CallRet {
            call: EffectId(0),
            index: 0,
        },
    ));
    let m1 = check.alloc_mem();
    let call_in = check.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x3000)),
            args: vec![xp1],
            rets: vec![r_inner],
            in_mem: MemVer(0),
            out_mem: m1,
        },
        Some(addr(0x2000)),
    );
    let r_in_e = check.alloc_expr(PureExpr::Value(r_inner));
    check.blocks.insert(
        gndli_core::BlockId(0),
        MidBlock {
            id: gndli_core::BlockId(0),
            phis: vec![],
            mem_phi: None,
            effects: vec![call_in],
            term: Terminator::Return(vec![r_in_e]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2000, 4).unwrap(),
            is_internal: false,
        },
    );

    // caller(p0): if check(p0) { goto bb1 (site 0x1008) } else { return 0 }
    let mut caller = blank_mid("caller", 0x1000, &[32]);
    let p0 = caller.alloc_expr(PureExpr::Value(caller.params[0]));
    let r_chk = caller.alloc_value(ValueInfo::new(
        1,
        ValueOrigin::CallRet {
            call: EffectId(0),
            index: 0,
        },
    ));
    let cm1 = caller.alloc_mem();
    let call_chk = caller.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x2000)),
            args: vec![p0],
            rets: vec![r_chk],
            in_mem: MemVer(0),
            out_mem: cm1,
        },
        Some(addr(0x1000)),
    );
    let cond = caller.alloc_expr(PureExpr::Value(r_chk));
    let zero = caller.const_expr(32, 0);
    caller.blocks.insert(
        gndli_core::BlockId(0),
        MidBlock {
            id: gndli_core::BlockId(0),
            phis: vec![],
            mem_phi: None,
            effects: vec![call_chk],
            term: Terminator::Branch {
                cond,
                then_bb: gndli_core::BlockId(1),
                else_bb: gndli_core::BlockId(2),
            },
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 8).unwrap(),
            is_internal: false,
        },
    );
    caller.blocks.insert(
        gndli_core::BlockId(1),
        MidBlock {
            id: gndli_core::BlockId(1),
            phis: vec![],
            mem_phi: None,
            effects: vec![],
            term: Terminator::Return(vec![zero]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1008, 4).unwrap(),
            is_internal: false,
        },
    );
    caller.blocks.insert(
        gndli_core::BlockId(2),
        MidBlock {
            id: gndli_core::BlockId(2),
            phis: vec![],
            mem_phi: None,
            effects: vec![],
            term: Terminator::Return(vec![zero]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x100c, 4).unwrap(),
            is_internal: false,
        },
    );

    let mut callees = BTreeMap::new();
    callees.insert(addr(0x2000), &check);
    callees.insert(addr(0x3000), &inner);
    let solver = PureRustBvSolver::default();

    // Depth 2 inlines check -> inner and solves p0 == 0x68.
    assert_eq!(MAX_INTERPROC_CALL_DEPTH, 2);
    let cfg = ConcolicConfig {
        max_call_depth: 2,
        ..ConcolicConfig::default()
    };
    let rep = ConcolicEngine::new(cfg)
        .explore_interproc(
            &caller,
            None,
            &callees,
            SymTarget::Site(addr(0x1008)),
            &solver,
        )
        .unwrap();
    assert_eq!(rep.witnesses.len(), 1);
    assert_eq!(rep.witnesses[0].model["param_0"], 0x68);

    // Depth 0 leaves check uninterpreted (param_0 is NOT constrained to 0x68).
    let rep0 = ConcolicEngine::default()
        .explore_interproc(
            &caller,
            None,
            &callees,
            SymTarget::Site(addr(0x1008)),
            &solver,
        )
        .unwrap();
    assert!(!rep0.witnesses.is_empty());
    assert!(!rep0.witnesses[0].model.contains_key("param_0"));
}

struct RejectOracle;
impl SinkOracle for RejectOracle {
    fn check(&self, _emu: &Emulator, _trace: &PltTrace, _finding: &Finding) -> Option<String> {
        None
    }
}

struct AcceptOracle;
impl SinkOracle for AcceptOracle {
    fn check(&self, _emu: &Emulator, _trace: &PltTrace, _finding: &Finding) -> Option<String> {
        Some("oracle triggered".to_string())
    }
}

struct TinyDecoder {
    info: IsaInfo,
}

impl TinyDecoder {
    fn new() -> Self {
        let regs = RegisterMap::new(
            AddressSpaceId(1),
            vec![RegisterDef {
                name: "PC".to_string(),
                offset: 0,
                size: 8,
            }],
        );
        let spaces = vec![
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
                name: "const".to_string(),
                kind: AddressSpaceKind::Constant,
                addr_bytes: 8,
                wordsize: 1,
                big_endian: false,
                is_default: false,
            },
            SpaceDef {
                id: AddressSpaceId(3),
                name: "unique".to_string(),
                kind: AddressSpaceKind::Unique,
                addr_bytes: 4,
                wordsize: 1,
                big_endian: false,
                is_default: false,
            },
        ];
        Self {
            info: IsaInfo {
                language_id: "tiny:LE:64:default".to_string(),
                arch: ArchId::X86_64,
                endian: Endianness::Little,
                addr_bits: 64,
                default_space: DEFAULT_RAM_SPACE,
                register_space: AddressSpaceId(1),
                const_space: AddressSpaceId(2),
                unique_space: AddressSpaceId(3),
                unique_base: 0,
                unique_mask: 0,
                spaces,
                registers: regs,
                program_counter: Some("PC".to_string()),
                stack_pointer: None,
                default_context: ContextState::default(),
                noflow_mask: ContextState::default(),
                context_fields: vec![],
                user_ops: vec![],
                max_inst_len: 4,
            },
        }
    }
}

impl Decoder for TinyDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }
    fn spec_digest(&self) -> [u8; 32] {
        [0; 32]
    }
    fn decode(
        &self,
        pc: Address,
        _bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, gndli_sleigh::SleighError> {
        Ok(DecodedInst {
            addr: pc,
            len: 4,
            delay_slot_bytes: 0,
            mnemonic: "NOP".to_string(),
            operands_text: String::new(),
            ops: vec![],
            next_context: ctx,
            context_commits: vec![],
        })
    }
}

#[test]
fn promote_with_oracle_requires_match_and_oracles_reject_safe() {
    let mut emu = Emulator::new(Arc::new(TinyDecoder::new()), EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(addr(0x1000), 0x1000, PagePerm::RX | PagePerm::INIT)
        .unwrap();
    let f = Finding {
        id: "F-1".into(),
        rule_id: "CWE-121".into(),
        cwe: Some("CWE-121".into()),
        title: "t".into(),
        severity: Severity::High,
        fidelity: FindingFidelity::F1,
        func_addr: addr(0x1000),
        site_addr: addr(0x1004),
        message: "m".into(),
        evidence: vec![],
    };
    let w = Witness {
        target: SymTarget::Site(addr(0x1004)),
        model: BTreeMap::new(),
        path_blocks: vec![],
        path_constraints: 0,
    };
    let stayed = promote_finding_with_emu(
        &f,
        &w,
        &mut emu,
        addr(0x1004),
        8,
        Some(&RejectOracle),
        |e, _| {
            e.set_pc(addr(0x1000));
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(stayed.fidelity, FindingFidelity::F2);

    let fired = promote_finding_with_emu(
        &f,
        &w,
        &mut emu,
        addr(0x1004),
        8,
        Some(&AcceptOracle),
        |e, _| {
            e.set_pc(addr(0x1000));
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(fired.fidelity, FindingFidelity::F3);

    // Format specifier & shell metachar helpers.
    assert!(contains_format_specifier("%x%n"));
    assert!(!contains_format_specifier("hello 100%% ok%"));
    assert!(contains_shell_metachar("127.0.0.1;id"));
    assert!(contains_shell_metachar("$(whoami)"));
    assert!(!contains_shell_metachar("echo host=127.0.0.1"));

    // Oracle trace checks (safe vs vuln).
    let mut trace = PltTrace::default();
    trace.readonly_ranges.push((0x2000, 0x3000));
    trace.mark_tainted(0x5000, 64);
    trace.events.push(PltCallEvent {
        callee: "printf".into(),
        raw_callee: "printf".into(),
        is_fortified: false,
        addr: addr(0x7000_0000),
        ret_addr: addr(0x1010),
        args: vec![0x2010],
        str_args: BTreeMap::from([(0, "%s %d".into())]),
        stack_slot_hint: None,
    });
    assert!(Cwe134Oracle.check(&emu, &trace, &f).is_none());
    trace.events.push(PltCallEvent {
        callee: "printf".into(),
        raw_callee: "printf".into(),
        is_fortified: false,
        addr: addr(0x7000_0000),
        ret_addr: addr(0x1014),
        args: vec![0x5000],
        str_args: BTreeMap::from([(0, "%x%n".into())]),
        stack_slot_hint: None,
    });
    assert!(Cwe134Oracle.check(&emu, &trace, &f).is_some());

    trace.events.push(PltCallEvent {
        callee: "system".into(),
        raw_callee: "system".into(),
        is_fortified: false,
        addr: addr(0x7000_0010),
        ret_addr: addr(0x1018),
        args: vec![0x5000],
        str_args: BTreeMap::from([(0, "echo host=127.0.0.1".into())]),
        stack_slot_hint: None,
    });
    assert!(Cwe078Oracle.check(&emu, &trace, &f).is_none());
    trace.events.push(PltCallEvent {
        callee: "system".into(),
        raw_callee: "system".into(),
        is_fortified: false,
        addr: addr(0x7000_0010),
        ret_addr: addr(0x101c),
        args: vec![0x5000],
        str_args: BTreeMap::from([(0, "echo host=127.0.0.1;id".into())]),
        stack_slot_hint: None,
    });
    assert!(Cwe078Oracle.check(&emu, &trace, &f).is_some());

    trace.sanitizer_trap = Some((SanitizerKind::AsanUseAfterFree, 0x6000_0010, "uaf".into()));
    assert!(Cwe416Oracle.check(&emu, &trace, &f).is_some());
    assert!(Cwe121Oracle.check(&emu, &trace, &f).is_none());
    assert!(Cwe190Oracle.check(&emu, &trace, &f).is_none());
}

fn load_x86_64_isa(sleigh_dir: &Path) -> Arc<CompiledIsa> {
    let cache_dir = env::temp_dir().join("gndli_query_test_isa_cache");
    Arc::new(
        LanguageRegistry::load_or_refresh_cached(
            sleigh_dir,
            &cache_dir,
            "x86:LE:64:default",
            Some("gcc"),
        )
        .expect("load x86_64"),
    )
}

fn load_and_lift(
    isa: &Arc<CompiledIsa>,
    bin: &Path,
) -> (gndli_core::ProgramDb, Vec<MidFunc>, Vec<Finding>) {
    let (db, _) = load_file(bin, &LoadOptions::default()).expect("load ELF");
    let view = db.view();
    let lifter = Lifter::from_compiled_isa(Arc::clone(isa), LruLiftCache::new(32_768));
    let opt_cfg = OptConfig {
        verify_after_build: false,
        enable_egraph: false,
        ..OptConfig::default()
    };
    let mut mids = Vec::new();
    for f in view.functions() {
        if classify_exemption(f, &view).is_none()
            && view
                .segment_at(f.entry)
                .is_some_and(|s| s.perms.contains(Perms::EXECUTE))
            && let Ok(lf) = lift_function(&lifter, &view, f.entry, None)
            && !lf.blocks.is_empty()
            && let Ok(mf) = build_mid_func(&lf, isa, &view, &opt_cfg)
        {
            mids.push(mf);
        }
    }
    let pairs: Vec<(&MidFunc, Option<&gndli_decomp::DecompileOutput>)> =
        mids.iter().map(|m| (m, None)).collect();
    let store = extract_facts_with_isa(&view, Some(isa), &pairs);
    let findings = run_cwe_suite(&store, &QueryBudget::default()).expect("cwe suite");
    drop(view);
    (db, mids, findings)
}

#[test]
fn corpus_all_five_cwes_promote_f3_o0_and_o2_with_zero_false_f3() {
    let Some(sleigh_dir) = env::var_os("GONDELI_SLEIGH_DIR").map(PathBuf::from) else {
        return;
    };
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root")
        .to_path_buf();
    let isa = load_x86_64_isa(&sleigh_dir);
    let solver: Box<dyn SymSolver> = if has_z3() {
        Box::new(Z3CliSolver::from_path())
    } else {
        Box::new(PureRustBvSolver::default())
    };
    let cfg = PromotionConfig::default();

    let vuln_cases = [
        ("15_cwe121_stack_overflow.elf", "CWE-121"),
        ("16_cwe190_int_overflow.elf", "CWE-190"),
        ("17_cwe134_format_string.elf", "CWE-134"),
        ("18_cwe416_uaf_pattern.elf", "CWE-416"),
        ("19_cwe078_cmd_injection.elf", "CWE-078"),
    ];

    // Virtual `system()` must NEVER execute host commands; `getenv()` never reads `std::env`.
    let marker = env::temp_dir().join(format!("gndli_must_not_exist_{}", std::process::id()));
    let _rm = std::fs::remove_file(&marker);
    let mut vemu = Emulator::from_compiled_isa(Arc::clone(&isa));
    vemu.mmu_mut()
        .map_range(addr(0x4000_0000), 0x2000, PagePerm::RW | PagePerm::INIT)
        .unwrap();
    let cmd_str = format!("touch {}\0", marker.display());
    vemu.mmu_mut()
        .write_bytes_raw(addr(0x4000_0100), cmd_str.as_bytes(), true)
        .unwrap();
    vemu.mmu_mut()
        .write_bytes_raw(addr(0x4000_0200), b"PATH\0", true)
        .unwrap();
    let mut stubs = PltStubHandler::new(&isa);
    stubs.register_stub(&mut vemu, addr(0x7000_0000), "system@plt");
    stubs.register_stub(&mut vemu, addr(0x7000_0010), "getenv@plt");
    stubs
        .abi()
        .setup_call(&mut vemu, addr(0x7000_0000), 0x4000_1800, 0x7fff_0000)
        .unwrap();
    stubs.abi().write_arg(&mut vemu, 0, 0x4000_0100);
    assert!(
        stubs
            .handle_breakpoint(&mut vemu, addr(0x7000_0000))
            .unwrap()
    );
    assert_eq!(stubs.abi().read_ret(&vemu), 0);
    assert_eq!(vemu.pc(), addr(0x7fff_0000));
    assert!(!marker.exists(), "PltStubHandler spawned a host command!");

    stubs
        .abi()
        .setup_call(&mut vemu, addr(0x7000_0010), 0x4000_1800, 0x7fff_0000)
        .unwrap();
    stubs.abi().write_arg(&mut vemu, 0, 0x4000_0200);
    assert!(
        stubs
            .handle_breakpoint(&mut vemu, addr(0x7000_0010))
            .unwrap()
    );
    assert_eq!(stubs.abi().read_ret(&vemu), 0);
    assert!(stubs.trace().missing_env_keys.contains("PATH"));

    let mut discovered_cwe078_env: BTreeMap<String, String> = BTreeMap::new();
    for opt in ["O0", "O2"] {
        let dir = repo_root.join("eval/corpus_out/gcc").join(opt);
        if !dir.is_dir() {
            continue;
        }
        for (name, expected_cwe) in vuln_cases {
            let path = dir.join(name);
            let (db, mids, findings) = load_and_lift(&isa, &path);
            let view = db.view();
            let refs: Vec<&MidFunc> = mids.iter().collect();
            let results =
                promote_cwe_findings(&view, &isa, &refs, &findings, solver.as_ref(), &cfg);
            let f3_hits: Vec<_> = results
                .iter()
                .filter(|r| r.finding.fidelity >= FindingFidelity::F3)
                .map(|r| (r.finding.rule_id.as_str(), r.oracle_reason.as_deref()))
                .collect();
            assert!(
                f3_hits.iter().any(|(cwe, _)| *cwe == expected_cwe),
                "[{opt}] {name}: expected {expected_cwe} promoted to F3, got results={results:?}"
            );
            for (cwe, _) in &f3_hits {
                assert_eq!(
                    *cwe, expected_cwe,
                    "[{opt}] {name}: unexpected false F3 for {cwe}"
                );
            }
            if expected_cwe == "CWE-078"
                && discovered_cwe078_env.is_empty()
                && let Some(r) = results
                    .iter()
                    .find(|r| r.finding.fidelity >= FindingFidelity::F3)
            {
                discovered_cwe078_env = r.env_used.clone();
            }
        }
    }

    // Verify safe inputs on all 5 CWEs (O0) NEVER trigger F3.
    let o0 = repo_root.join("eval/corpus_out/gcc/O0");
    let safe_checks: Vec<(&str, &str, ProbeInput)> = vec![
        (
            "15_cwe121_stack_overflow.elf",
            "CWE-121",
            ProbeInput::Direct {
                args: vec![
                    ProbeArg::Bytes {
                        bytes: b"abcd\0".to_vec(),
                        tainted: true,
                    },
                    ProbeArg::Int(4),
                ],
                env: BTreeMap::new(),
            },
        ),
        (
            "16_cwe190_int_overflow.elf",
            "CWE-190",
            ProbeInput::Direct {
                args: vec![ProbeArg::Int(2), ProbeArg::Int(4)],
                env: BTreeMap::new(),
            },
        ),
        (
            "16_cwe190_int_overflow.elf",
            "CWE-190",
            ProbeInput::Direct {
                args: vec![ProbeArg::Int(0xffff_ffff), ProbeArg::Int(1)],
                env: BTreeMap::new(),
            },
        ),
        (
            "17_cwe134_format_string.elf",
            "CWE-134",
            ProbeInput::Direct {
                args: vec![ProbeArg::Bytes {
                    bytes: b"hello\0".to_vec(),
                    tainted: true,
                }],
                env: BTreeMap::new(),
            },
        ),
        (
            "18_cwe416_uaf_pattern.elf",
            "CWE-416",
            ProbeInput::Direct {
                args: vec![ProbeArg::Int(0)],
                env: BTreeMap::new(),
            },
        ),
        (
            "19_cwe078_cmd_injection.elf",
            "CWE-078",
            ProbeInput::Direct {
                args: vec![
                    ProbeArg::Bytes {
                        bytes: b"127.0.0.1;id\0".to_vec(),
                        tainted: true,
                    },
                    ProbeArg::Int(0),
                ],
                env: BTreeMap::new(),
            },
        ),
        (
            "19_cwe078_cmd_injection.elf",
            "CWE-078",
            ProbeInput::Direct {
                args: vec![
                    ProbeArg::Bytes {
                        bytes: b"127.0.0.1\0".to_vec(),
                        tainted: true,
                    },
                    ProbeArg::Int(1),
                ],
                env: discovered_cwe078_env.clone(),
            },
        ),
    ];
    for (name, cwe, input) in safe_checks {
        let (db, mids, findings) = load_and_lift(&isa, &o0.join(name));
        let view = db.view();
        for f in findings.iter().filter(|f| f.rule_id == cwe) {
            let Some(mf) = mids.iter().find(|m| m.entry_addr == f.func_addr) else {
                continue;
            };
            let orc = default_oracle_for_finding(f).unwrap();
            let out =
                evaluate_probe(&view, &isa, mf, f, &input, orc.as_ref(), 50_000, true).unwrap();
            assert!(
                out.oracle_reason.is_none(),
                "false F3 on safe input for {name} ({cwe}): {:?}",
                out.oracle_reason
            );
        }
    }

    // Verify exact 32-bit (0x10001 * 0x10001) wraparound triggers CWE-190.
    let (db190, mids190, f190) = load_and_lift(&isa, &o0.join("16_cwe190_int_overflow.elf"));
    let v190 = db190.view();
    let f190_item = f190.iter().find(|f| f.rule_id == "CWE-190").unwrap();
    let mf190 = mids190
        .iter()
        .find(|m| m.entry_addr == f190_item.func_addr)
        .unwrap();
    let orc190 = default_oracle_for_finding(f190_item).unwrap();
    let out190 = evaluate_probe(
        &v190,
        &isa,
        mf190,
        f190_item,
        &ProbeInput::Direct {
            args: vec![ProbeArg::Int(0x1_0001), ProbeArg::Int(0x1_0001)],
            env: BTreeMap::new(),
        },
        orc190.as_ref(),
        50_000,
        true,
    )
    .unwrap();
    let reason190 = out190.oracle_reason.expect("expected 32-bit overflow");
    assert!(reason190.contains("32-bit"), "got: {reason190}");

    // Verify clean corpus binaries (01..14) at O0 produce 0 F3 findings.
    for entry in std::fs::read_dir(&o0).expect("read O0") {
        let path = entry.expect("dir entry").path();
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if !fname.ends_with(".elf") || fname.ends_with(".stripped.elf") {
            continue;
        }
        let prefix: u32 = match fname.split('_').next() {
            Some(p) => match p.parse() {
                Ok(n) => n,
                Err(_err) => continue,
            },
            None => continue,
        };
        if !(1..=14).contains(&prefix) {
            continue;
        }
        let (db, mids, findings) = load_and_lift(&isa, &path);
        let view = db.view();
        let refs: Vec<&MidFunc> = mids.iter().collect();
        let results = promote_cwe_findings(&view, &isa, &refs, &findings, solver.as_ref(), &cfg);
        let f3: Vec<_> = results
            .iter()
            .filter(|r| r.finding.fidelity >= FindingFidelity::F3)
            .collect();
        assert!(f3.is_empty(), "false F3 on clean binary {fname}: {f3:?}");
    }
}

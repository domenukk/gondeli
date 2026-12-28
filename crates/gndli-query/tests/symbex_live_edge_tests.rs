//! Regression tests for `#357` audit findings covering `FleetIndex` fail-closed/read-only guards,
//! `BinaryOp::BoolXor` width semantics, `gndli_ir::fmt` edge cases, and `symbex_live` edge cases
//! (same-page code+data perms, overlapping/unconstrained symbolic regs, duplicate SMT var names,
//! later-slice-wins merging, paged-MMU witness replay, and `concolic_from_snapshot_func`).

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_core::{
    AddrRange, Address, AddressSpaceId, ArchId, BlockId, DEFAULT_RAM_SPACE, Endianness, Perms,
    ProgramDb, Provenance, ProvenanceKind, RevisionId, Segment, TypeDef,
};
use gndli_emu::{
    Emulator, MemFaultKind, PagePerm, PhysReadCallback, PhysWriteCallback, VaAccess, VaTranslation,
    VaTranslator,
};
use gndli_ir::{
    BinaryOp, EffectOp, InferredType, IrFormatOptions, MemVer, MidBlock, MidFunc, PureExpr,
    Terminator, TypeLock, ValueInfo, ValueOrigin, format_mid_func_view, lower_function_with_info,
};
use gndli_lift::{Lifter, LruLiftCache, lift_function};
use gndli_query::{
    Atom, ConcolicConfig, ConcolicEngine, FactStore, FleetIndex, LiveMemSlice, LiveSeedState,
    LiveSymbexConfig, PureRustBvSolver, QueryError, SymTarget, SymbolicMemRange,
    compute_binary_digest, concolic_from_emu, concolic_from_snapshot, concolic_from_snapshot_func,
};
use gndli_sleigh::{CompiledIsa, LanguageRegistry};

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let seq = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!("gndli_edge_{tag}_{}_{seq}", std::process::id()));
    let _rm = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

fn make_store(val: u64) -> FactStore {
    let mut s = FactStore::new(RevisionId {
        seq: val,
        digest: [val as u8; 32],
    });
    let _ins = s.insert_fact("p", vec![Atom::Uint(u128::from(val))]);
    s
}

fn resolve_sla_dir() -> Option<PathBuf> {
    env::var_os("GONDELI_SLEIGH_DIR")
        .or_else(|| env::var_os("GONDELI_GHIDRA_SLA_DIR"))
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
}

fn load_x86_64(sleigh_dir: &std::path::Path) -> Arc<CompiledIsa> {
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

#[test]
fn fleet_index_readonly_dangling_symlink_and_put_guards() {
    let dir = temp_dir("fleet_guards");
    let mut idx = FleetIndex::open(&dir).expect("open");
    assert!(!idx.is_read_only());
    let s1 = make_store(1);
    let d1 = compute_binary_digest(b"b1");
    let meta = idx.put("a", d1, &s1).expect("put a");
    idx.save().expect("save");

    // Read-only instance refuses all mutations while serving cache hits.
    let mut ro = FleetIndex::open_readonly(&dir).expect("open_readonly");
    assert!(ro.is_read_only());
    assert!(matches!(
        ro.put("b", d1, &s1),
        Err(QueryError::CodecError(_))
    ));
    assert!(matches!(ro.save(), Err(QueryError::CodecError(_))));
    assert!(matches!(
        ro.prune_unreferenced(),
        Err(QueryError::CodecError(_))
    ));
    assert!(matches!(ro.try_remove("a"), Err(QueryError::CodecError(_))));
    assert!(!ro.remove("a"));
    assert_eq!(ro.len(), 1);
    let (hit_s, hit) = ro
        .get_or_extract("a", d1, || panic!("must hit"))
        .expect("hit on ro");
    assert!(hit && hit_s == s1);
    let d2 = compute_binary_digest(b"b2");
    assert!(matches!(
        ro.get_or_extract("b", d2, || panic!("must fail before extract")),
        Err(QueryError::CodecError(_))
    ));

    // `put` enforces `max_store_bytes` even when the blob already exists on disk.
    let mut tiny = FleetIndex::open(&dir)
        .expect("open")
        .with_max_store_bytes(16);
    assert!(matches!(
        tiny.put("a2", d2, &s1),
        Err(QueryError::CodecError(_))
    ));

    // `put` atomically repairs a corrupted regular blob file on disk.
    let blob_path = dir.join("stores").join(format!(
        "{}.gfs",
        blake3::Hash::from_bytes(meta.fact_digest).to_hex()
    ));
    fs::write(&blob_path, b"corrupt").expect("corrupt");
    let mut rw = FleetIndex::open(&dir).expect("open rw");
    let _m = rw.put("a", d1, &s1).expect("repair");
    assert_eq!(rw.get_if_fresh("a", d1).expect("read"), Some(s1.clone()));

    // `put` rejects a directory or symlink at `blob_path`.
    #[cfg(unix)]
    {
        fs::remove_file(&blob_path).expect("rm blob");
        std::os::unix::fs::symlink("/nonexistent/target", &blob_path).expect("symlink");
        assert!(matches!(
            rw.put("a3", d2, &s1),
            Err(QueryError::CodecError(_))
        ));
        fs::remove_file(&blob_path).expect("rm symlink");

        // Dangling `manifest.gfi` symlink fails loudly on `FleetIndex::open`.
        let sym_dir = temp_dir("fleet_dangling");
        std::os::unix::fs::symlink(sym_dir.join("missing.gfi"), sym_dir.join("manifest.gfi"))
            .expect("dangling manifest");
        assert!(matches!(
            FleetIndex::open(&sym_dir),
            Err(QueryError::CodecError(_))
        ));
        let _rm2 = fs::remove_dir_all(&sym_dir);
    }

    let _rm = fs::remove_dir_all(&dir);
}

#[test]
fn symbex_bool_xor_wide_operands_returns_1bit_semantics() {
    let ram = DEFAULT_RAM_SPACE;
    let build = |rhs_val: u128| -> MidFunc {
        let mut f = MidFunc {
            name: "bxor".into(),
            entry_addr: Address::new(ram, 0x1000),
            addr_bits: 64,
            big_endian: false,
            entry: BlockId(0),
            entry_mem: MemVer(0),
            mem_versions: 1,
            values: vec![ValueInfo::new(1, ValueOrigin::Synthetic)],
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
            default_space: ram,
            register_space: AddressSpaceId(1),
            unique_space: AddressSpaceId(2),
            const_space: AddressSpaceId(3),
        };
        let lhs = f.const_expr(8, 0x02);
        let rhs = f.const_expr(8, rhs_val);
        let xor = f.alloc_expr(PureExpr::Binary {
            op: BinaryOp::BoolXor,
            bits: 1,
            lhs,
            rhs,
        });
        let eid = f.alloc_effect(
            EffectOp::Assign {
                dst: gndli_ir::ValueId(0),
                expr: xor,
            },
            None,
        );
        let cond = f.value_expr(gndli_ir::ValueId(0));
        f.blocks.insert(
            BlockId(0),
            MidBlock {
                id: BlockId(0),
                phis: vec![],
                mem_phi: None,
                effects: vec![eid],
                term: Terminator::Branch {
                    cond,
                    then_bb: BlockId(1),
                    else_bb: BlockId(2),
                },
                origin_range: AddrRange::new(ram, 0x1000, 0x1004).unwrap(),
                is_internal: false,
            },
        );
        for id in [1, 2] {
            f.blocks.insert(
                BlockId(id),
                MidBlock {
                    id: BlockId(id),
                    phis: vec![],
                    mem_phi: None,
                    effects: vec![],
                    term: Terminator::Return(vec![]),
                    origin_range: AddrRange::new(ram, 0x1004 + id, 0x1005 + id).unwrap(),
                    is_internal: false,
                },
            );
        }
        f
    };
    let eng = ConcolicEngine::new(ConcolicConfig::default());
    let solver = PureRustBvSolver::default();
    // 0x02 (truthy) ^^ 0x01 (truthy) == false -> must NOT reach bb#1 (then_bb).
    let r_false = eng
        .explore(&build(0x01), SymTarget::Block(BlockId(1)), &solver)
        .expect("explore");
    assert!(r_false.witnesses.is_empty());
    // 0x02 (truthy) ^^ 0x00 (falsy) == true -> MUST reach bb#1.
    let r_true = eng
        .explore(&build(0x00), SymTarget::Block(BlockId(1)), &solver)
        .expect("explore");
    assert_eq!(r_true.witnesses.len(), 1);
}

#[test]
fn fmt_non_default_space_and_unnamed_typedef_opaque() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut tx = db.begin();
    let u32_id = tx
        .intern_type(TypeDef::Int {
            bits: 32,
            signed: false,
        })
        .expect("u32");
    let td_id = tx
        .intern_type(TypeDef::Typedef {
            name: String::new(),
            target: u32_id,
        })
        .expect("typedef");
    let op_id = tx
        .intern_type(TypeDef::Opaque {
            name: String::new(),
        })
        .expect("opaque");
    let _rev = tx.commit().expect("commit");
    let view = db.view();

    let sp = AddressSpaceId(9);
    let mut v0 = ValueInfo::new(32, ValueOrigin::Param(0));
    v0.ty = InferredType::Concrete(td_id);
    v0.type_lock = TypeLock::Soft;
    let mut v1 = ValueInfo::new(64, ValueOrigin::Param(1));
    v1.ty = InferredType::Concrete(op_id);
    let f = MidFunc {
        name: "alt".into(),
        entry_addr: Address::new(sp, 0x10),
        addr_bits: 64,
        big_endian: false,
        entry: BlockId(0),
        entry_mem: MemVer(0),
        mem_versions: 1,
        values: vec![v0, v1],
        exprs: vec![],
        effects: vec![],
        origin_addrs: vec![],
        slots: vec![],
        load_guards: vec![],
        high_vars: vec![],
        blocks: BTreeMap::from([(
            BlockId(0),
            MidBlock {
                id: BlockId(0),
                phis: vec![],
                mem_phi: None,
                effects: vec![],
                term: Terminator::Return(vec![]),
                origin_range: AddrRange::new(sp, 0x10, 0x20).unwrap(),
                is_internal: false,
            },
        )]),
        params: vec![gndli_ir::ValueId(0), gndli_ir::ValueId(1)],
        returns: vec![],
        diagnostics: vec![],
        sp_reg: None,
        fp_reg: None,
        extrapop: 0,
        stack_growth_positive: false,
        default_space: DEFAULT_RAM_SPACE,
        register_space: AddressSpaceId(1),
        unique_space: AddressSpaceId(2),
        const_space: AddressSpaceId(3),
    };
    let fv = format_mid_func_view(&f, None, Some(&view), &IrFormatOptions::default());
    assert!(fv.params[0].ty.starts_with("typedef#"));
    assert!(fv.params[1].ty.starts_with("opaque#"));
    assert_eq!(fv.blocks[0].start_addr, "s9:0x10");
    assert_eq!(fv.blocks[0].end_addr, "s9:0x20");
}

struct OffsetTranslator {
    va_base: u64,
    pa_base: u64,
    len: u64,
}

impl VaTranslator for OffsetTranslator {
    fn is_enabled(&self) -> bool {
        true
    }

    fn translate(
        &self,
        _space: AddressSpaceId,
        vaddr: u64,
        _access: VaAccess,
        _phys_read: PhysReadCallback<'_>,
        _phys_write: PhysWriteCallback<'_>,
    ) -> Result<VaTranslation, MemFaultKind> {
        if vaddr >= self.va_base && vaddr < self.va_base + self.len {
            let paddr = self.pa_base + (vaddr - self.va_base);
            Ok(VaTranslation {
                paddr,
                page_size: 4096,
                writable: true,
                executable: true,
            })
        } else {
            Err(MemFaultKind::Unmapped)
        }
    }
}

#[test]
fn live_symbex_major_edge_cases_under_sla4() {
    let Some(sleigh_dir) = resolve_sla_dir() else {
        return;
    };
    let isa = load_x86_64(&sleigh_dir);
    let ram = isa.info().default_space;
    let solver = PureRustBvSolver::default();
    let cfg = LiveSymbexConfig::default();

    // Code: `cmp byte ptr [rdi], 0x47; jne +1; ret; ret`
    let code: Vec<u8> = vec![
        0x80, 0x3f, 0x47, // 0x1000: cmp byte ptr [rdi], 0x47
        0x75, 0x01, // 0x1003: jne 0x1006
        0xc3, // 0x1005: ret (WIN)
        0xc3, // 0x1006: ret (FAIL)
    ];

    // MAJOR 1: symbolic buffer at 0x1100 shares 4 KiB page with code at 0x1000.
    let mut s_same = LiveSeedState::new(ArchId::X86_64, Address::new(ram, 0x1000));
    s_same
        .mem_slices
        .push(LiveMemSlice::new(Address::new(ram, 0x1000), code.clone()));
    s_same.regs.insert("RDI".into(), 0x1100);
    s_same.regs.insert("RSP".into(), 0x1800);
    s_same
        .symbolic_mem_ranges
        .push(SymbolicMemRange::with_label(
            Address::new(ram, 0x1100),
            1,
            "b",
        ));
    let rep_same = concolic_from_snapshot(
        &s_same,
        &isa,
        SymTarget::Site(Address::new(ram, 0x1005)),
        &solver,
        &cfg,
    )
    .expect("same-page");
    let w_same = rep_same
        .verified_witnesses()
        .next()
        .expect("same-page replay must keep EXEC");
    assert_eq!(w_same.mem_writes[0].bytes, vec![0x47]);

    // MAJOR 2a: overlapping symbolic registers rejected loudly.
    let mut s_ov = s_same.clone();
    s_ov.symbolic_regs.insert("RAX".into());
    s_ov.symbolic_regs.insert("AL".into());
    assert!(matches!(
        concolic_from_snapshot(&s_ov, &isa, SymTarget::Return, &solver, &cfg),
        Err(QueryError::SolverError(_))
    ));

    // MAJOR 2b: unconstrained symbolic sub-register inherits concrete byte from enclosing reg.
    let mut s_sub = s_same.clone();
    s_sub.regs.insert("RBX".into(), 0x1122_3344_5566_7788);
    s_sub.symbolic_regs.insert("BL".into());
    let rep_sub = concolic_from_snapshot(
        &s_sub,
        &isa,
        SymTarget::Site(Address::new(ram, 0x1005)),
        &solver,
        &cfg,
    )
    .expect("subreg");
    let w_sub = rep_sub.verified_witnesses().next().expect("subreg witness");
    assert_eq!(w_sub.reg_assignments.get("BL").copied(), Some(0x88));

    // MAJOR 3: colliding SMT var names rejected loudly (duplicate label & overlapping unlabeled).
    let mut s_dup = s_same.clone();
    s_dup.symbolic_mem_ranges.push(SymbolicMemRange::with_label(
        Address::new(ram, 0x1120),
        1,
        "b",
    ));
    assert!(matches!(
        concolic_from_snapshot(&s_dup, &isa, SymTarget::Return, &solver, &cfg),
        Err(QueryError::SolverError(_))
    ));
    let mut s_dup2 = s_same.clone();
    s_dup2.symbolic_mem_ranges = vec![
        SymbolicMemRange::new(Address::new(ram, 0x1100), 4),
        SymbolicMemRange::new(Address::new(ram, 0x1102), 4),
    ];
    assert!(matches!(
        concolic_from_snapshot(&s_dup2, &isa, SymTarget::Return, &solver, &cfg),
        Err(QueryError::SolverError(_))
    ));

    // MAJOR 4: later-slice-wins even when earlier slice starts higher & is <= 4096 while later > 4096.
    // Code: `mov al, [rsi]; cmp byte ptr [rdi], al; jne +1; ret; ret`
    let cmp_code: Vec<u8> = vec![
        0x8a, 0x06, // mov al, [rsi]
        0x38, 0x07, // cmp [rdi], al
        0x75, 0x01, // jne 0x1007
        0xc3, // 0x1006: ret (WIN)
        0xc3, // 0x1007: ret (FAIL)
    ];
    let mut big_later = vec![0u8; 4098];
    big_later[2] = 0x5a;
    let mut s_prec = LiveSeedState::new(ArchId::X86_64, Address::new(ram, 0x1000));
    s_prec
        .mem_slices
        .push(LiveMemSlice::new(Address::new(ram, 0x1000), cmp_code));
    s_prec.mem_slices.push(LiveMemSlice::new(
        Address::new(ram, 0x20002),
        vec![0xaa, 0xbb],
    ));
    s_prec
        .mem_slices
        .push(LiveMemSlice::new(Address::new(ram, 0x20000), big_later));
    s_prec.regs.insert("RSI".into(), 0x20002);
    s_prec.regs.insert("RDI".into(), 0x30000);
    s_prec
        .symbolic_mem_ranges
        .push(SymbolicMemRange::with_label(
            Address::new(ram, 0x30000),
            1,
            "x",
        ));
    let rep_prec = concolic_from_snapshot(
        &s_prec,
        &isa,
        SymTarget::Site(Address::new(ram, 0x1006)),
        &solver,
        &cfg,
    )
    .expect("precedence");
    let w_prec = rep_prec.verified_witnesses().next().expect("prec witness");
    assert_eq!(w_prec.mem_writes[0].bytes, vec![0x5a]);

    // Slice crossing u64::MAX rejected loudly.
    let mut s_ovf = s_same.clone();
    s_ovf.mem_slices.push(LiveMemSlice::new(
        Address::new(ram, u64::MAX - 2),
        vec![1; 8],
    ));
    assert!(matches!(
        concolic_from_snapshot(&s_ovf, &isa, SymTarget::Return, &solver, &cfg),
        Err(QueryError::SolverError(_))
    ));

    // MAJOR 5: paged-MMU replay translates witness VA -> PA and gathers backward target in page.
    let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
    // Physical: 0x1000 (code), 0x20000 (data). Virtual: 0x8000_0000 + PA.
    let mut pcode = vec![0x90u8; 0x20];
    // 0x8000_1000: ret (WIN — reached via backward `je` from 0x8000_1013!)
    pcode[0] = 0xc3;
    // 0x8000_1010: cmp byte ptr [rdi], 0x33; je 0x8000_1000; ret
    pcode[0x10] = 0x80;
    pcode[0x11] = 0x3f;
    pcode[0x12] = 0x33;
    pcode[0x13] = 0x74;
    pcode[0x14] = 0xeb; // 0x15 + (-21) = 0x00
    pcode[0x15] = 0xc3;
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x1000),
            0x1000,
            PagePerm::RX | PagePerm::INIT,
        )
        .unwrap();
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, 0x1000), &pcode, true)
        .unwrap();
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x20000),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .unwrap();
    emu.mmu_mut()
        .set_translator(Some(Arc::new(OffsetTranslator {
            va_base: 0x8000_0000,
            pa_base: 0,
            len: 0x10_0000,
        })));
    emu.set_reg("RDI", 0x8002_0000).unwrap();
    emu.set_pc(Address::new(ram, 0x8000_1010));
    let prep = concolic_from_emu(
        &emu,
        &isa,
        &[],
        &[SymbolicMemRange::with_label(
            Address::new(ram, 0x8002_0000),
            1,
            "v",
        )],
        SymTarget::Site(Address::new(ram, 0x8000_1000)),
        &solver,
        &cfg,
    )
    .expect("paged");
    let pw = prep.verified_witnesses().next().expect("paged replay");
    assert_eq!(pw.mem_writes[0].bytes, vec![0x33]);

    // MINOR 5: direct `concolic_from_snapshot_func` smoke check + arch mismatch check.
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut tx = db.begin();
    tx.add_segment(
        Segment::new(
            AddrRange::from_len(ram, 0x1000, code.len() as u64).unwrap(),
            Perms::RX,
            ".text",
            None,
            false,
            code,
            Provenance::certain(ProvenanceKind::Loader, "test"),
        )
        .unwrap(),
    )
    .unwrap();
    let _rev = tx.commit().unwrap();
    let view = db.view();
    let lifter = Lifter::from_compiled_isa(Arc::clone(&isa), LruLiftCache::new(256));
    let lf = lift_function(&lifter, &view, Address::new(ram, 0x1000), None).expect("lift");
    let mf = lower_function_with_info(&lf, isa.info(), isa.compiler_spec(), &view).expect("lower");
    let frep = concolic_from_snapshot_func(
        &s_same,
        &mf,
        isa.info(),
        Some(&view),
        SymTarget::Site(Address::new(ram, 0x1005)),
        &solver,
        &ConcolicConfig::default(),
    )
    .expect("snapshot_func");
    assert!(!frep.witnesses.is_empty());
    assert!(frep.witnesses[0].replay.is_none());
    let mut bad_arch = s_same;
    bad_arch.arch = ArchId::Riscv64;
    assert!(matches!(
        concolic_from_snapshot_func(
            &bad_arch,
            &mf,
            isa.info(),
            Some(&view),
            SymTarget::Return,
            &solver,
            &ConcolicConfig::default(),
        ),
        Err(QueryError::SolverError(_))
    ));
}

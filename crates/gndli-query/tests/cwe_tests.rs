//! Offline CPG fact extraction, CWE rule suite, and `TaintSpec` tests.

use std::collections::BTreeMap;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, ArchId, BlockId, DEFAULT_RAM_SPACE, Endianness, Function,
    Perms, ProgramDb, Provenance, ProvenanceKind, Segment, Symbol, SymbolKind,
};
use gndli_ir::{
    BinaryOp, CallTarget, EffectOp, InferredType, MemVer, MidBlock, MidFunc, PureExpr, SlotId,
    SlotInfo, Terminator, TypeLock, ValueId, ValueInfo, ValueOrigin,
};
use gndli_query::{
    FindingFidelity, QueryBudget, TaintSpec, extract_facts, normalize_callee_name, run_cwe_suite,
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

fn make_db_with_imports(
    imports: &[(&str, u64)],
    ro_strings: &[(&str, u64)],
    add_rwx: bool,
) -> ProgramDb {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");
    let mut tx = db.begin();
    tx.add_segment(
        Segment::zero_filled(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x1000).expect("range"),
            Perms::RX,
            ".text",
            prov.clone(),
        )
        .expect("seg"),
    )
    .expect("add .text");

    let mut ro = vec![0u8; 0x1000];
    for &(s, off) in ro_strings {
        let rel = (off - 0x2000) as usize;
        ro[rel..rel + s.len()].copy_from_slice(s.as_bytes());
        ro[rel + s.len()] = 0;
    }
    tx.add_segment(
        Segment::initialized(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2000, 0x1000).expect("range"),
            Perms::READ,
            ".rodata",
            None,
            ro,
            prov.clone(),
        )
        .expect("rodata"),
    )
    .expect("add .rodata");

    if add_rwx {
        tx.add_segment(
            Segment::zero_filled(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x3000, 0x1000).expect("range"),
                Perms::RWX,
                ".rwx_blob",
                prov.clone(),
            )
            .expect("rwx"),
        )
        .expect("add rwx");
    }

    for &(name, off) in imports {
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
        .expect("put sym");
        let fid = tx.alloc_func_id();
        tx.put_function(Function::new(fid, addr(off), name, prov.clone()).with_thunk(true))
            .expect("put fn");
    }
    tx.commit().expect("commit");
    db
}

fn add_slot(mid: &mut MidFunc, offset: i64, size: u32) -> SlotId {
    let id = SlotId(mid.slots.len() as u32);
    mid.slots.push(SlotInfo {
        id,
        stack_offset: offset,
        size,
        escaped: true,
        ty: InferredType::Unknown(size * 8),
        type_lock: TypeLock::Soft,
        name_hint: Some(format!("buf_{}", id.0)),
        high_var: None,
    });
    id
}

fn add_param(mid: &mut MidFunc, bits: u16) -> ValueId {
    let idx = mid.params.len();
    let v = mid.alloc_value(ValueInfo::new(bits, ValueOrigin::Param(idx)));
    mid.params.push(v);
    v
}

#[test]
fn callee_name_normalization() {
    assert_eq!(normalize_callee_name("printf@plt"), "printf");
    assert_eq!(normalize_callee_name("strcpy@@GLIBC_2.2.5"), "strcpy");
    assert_eq!(normalize_callee_name("__isoc99_scanf"), "scanf");
    assert_eq!(normalize_callee_name("__snprintf_chk"), "snprintf");
    assert_eq!(normalize_callee_name("__printf_chk@plt"), "printf");
    assert_eq!(normalize_callee_name("imp.memcpy"), "memcpy");
    assert_eq!(normalize_callee_name("_system"), "system");
}

#[test]
fn cwe121_vuln_vs_safe_stack_copy() {
    let db = make_db_with_imports(
        &[("strcpy@plt", 0x1800), ("memcpy@plt", 0x1810)],
        &[("hi", 0x2000), ("0123456789abcdef0123456789", 0x2010)],
        false,
    );
    let view = db.view();
    let mut mid = empty_mid("copy_cases", 0x1100);
    let slot = add_slot(&mut mid, -16, 16);
    let p_src = add_param(&mut mid, 64);
    let p_len = add_param(&mut mid, 64);
    let buf_e = mid.alloc_expr(PureExpr::AddrOf { bits: 64, slot });
    let src_e = mid.value_expr(p_src);
    let len_e = mid.value_expr(p_len);
    let short_str = mid.const_expr(64, 0x2000);
    let long_str = mid.const_expr(64, 0x2010);
    let small_len = mid.const_expr(64, 8);
    let big_len = mid.const_expr(64, 64);

    let m0 = MemVer(0);
    let m1 = mid.alloc_mem();
    let m2 = mid.alloc_mem();
    let m3 = mid.alloc_mem();
    let m4 = mid.alloc_mem();
    let m5 = mid.alloc_mem();
    let m6 = mid.alloc_mem();
    let e_safe_strcpy = mid.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x1800)),
            args: vec![buf_e, short_str],
            rets: vec![],
            in_mem: m0,
            out_mem: m1,
        },
        Some(addr(0x1104)),
    );
    let e_vuln_strcpy = mid.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x1800)),
            args: vec![buf_e, src_e],
            rets: vec![],
            in_mem: m1,
            out_mem: m2,
        },
        Some(addr(0x1108)),
    );
    let e_over_strcpy = mid.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x1800)),
            args: vec![buf_e, long_str],
            rets: vec![],
            in_mem: m2,
            out_mem: m3,
        },
        Some(addr(0x110c)),
    );
    let e_safe_memcpy = mid.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x1810)),
            args: vec![buf_e, src_e, small_len],
            rets: vec![],
            in_mem: m3,
            out_mem: m4,
        },
        Some(addr(0x1110)),
    );
    let e_vuln_memcpy_dyn = mid.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x1810)),
            args: vec![buf_e, src_e, len_e],
            rets: vec![],
            in_mem: m4,
            out_mem: m5,
        },
        Some(addr(0x1114)),
    );
    let e_vuln_memcpy_big = mid.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x1810)),
            args: vec![buf_e, src_e, big_len],
            rets: vec![],
            in_mem: m5,
            out_mem: m6,
        },
        Some(addr(0x1118)),
    );
    mid.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            phis: vec![],
            mem_phi: None,
            effects: vec![
                e_safe_strcpy,
                e_vuln_strcpy,
                e_over_strcpy,
                e_safe_memcpy,
                e_vuln_memcpy_dyn,
                e_vuln_memcpy_big,
            ],
            term: Terminator::Return(vec![]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1100, 0x20).expect("r"),
            is_internal: false,
        },
    );

    let store = extract_facts(&view, &[(&mid, None)]);
    let findings = run_cwe_suite(&store, &QueryBudget::default()).expect("suite ok");
    let cwe121_sites: Vec<u64> = findings
        .iter()
        .filter(|f| f.rule_id == "CWE-121")
        .map(|f| {
            assert_eq!(f.fidelity, FindingFidelity::F1);
            f.site_addr.offset
        })
        .collect();
    assert_eq!(cwe121_sites, vec![0x1108, 0x110c, 0x1114, 0x1118]);
}

#[test]
fn cwe190_134_416_078_and_rwx() {
    let db = make_db_with_imports(
        &[
            ("malloc@plt", 0x1800),
            ("free@plt", 0x1810),
            ("printf@plt", 0x1820),
            ("__printf_chk@plt", 0x1830),
            ("system@plt", 0x1840),
        ],
        &[("%s\n", 0x2000), ("/bin/true", 0x2010)],
        true,
    );
    let view = db.view();

    // CWE-190: mul flowing into malloc.
    let mut f_190 = empty_mid("alloc_mul", 0x1100);
    let n = add_param(&mut f_190, 64);
    let sz = add_param(&mut f_190, 64);
    let ne = f_190.value_expr(n);
    let sze = f_190.value_expr(sz);
    let prod_e = f_190.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Mul,
        bits: 64,
        lhs: ne,
        rhs: sze,
    });
    let prod_v = f_190.alloc_value(ValueInfo::new(64, ValueOrigin::Synthetic));
    let e0 = f_190.alloc_effect(
        EffectOp::Assign {
            dst: prod_v,
            expr: prod_e,
        },
        Some(addr(0x1100)),
    );
    let pv_e = f_190.value_expr(prod_v);
    let m1 = f_190.alloc_mem();
    let e1 = f_190.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x1800)),
            args: vec![pv_e],
            rets: vec![],
            in_mem: MemVer(0),
            out_mem: m1,
        },
        Some(addr(0x1108)),
    );
    f_190.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            phis: vec![],
            mem_phi: None,
            effects: vec![e0, e1],
            term: Terminator::Return(vec![]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1100, 0x10).expect("r"),
            is_internal: false,
        },
    );

    // CWE-134: printf("%s\n", p) [safe], printf(p) [vuln], __printf_chk(1, "%s\n", p) [safe], __printf_chk(1, p) [vuln].
    let mut f_134 = empty_mid("fmt_cases", 0x1200);
    let p = add_param(&mut f_134, 64);
    let pe = f_134.value_expr(p);
    let fmt_c = f_134.const_expr(64, 0x2000);
    let flag1 = f_134.const_expr(32, 1);
    let mut m = MemVer(0);
    let mut effs = Vec::new();
    for (callee, args, site) in [
        (0x1820, vec![fmt_c, pe], 0x1200),
        (0x1820, vec![pe], 0x1204),
        (0x1830, vec![flag1, fmt_c, pe], 0x1208),
        (0x1830, vec![flag1, pe], 0x120c),
    ] {
        let nm = f_134.alloc_mem();
        effs.push(f_134.alloc_effect(
            EffectOp::Call {
                target: CallTarget::Direct(addr(callee)),
                args,
                rets: vec![],
                in_mem: m,
                out_mem: nm,
            },
            Some(addr(site)),
        ));
        m = nm;
    }
    f_134.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            phis: vec![],
            mem_phi: None,
            effects: effs,
            term: Terminator::Return(vec![]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1200, 0x10).expect("r"),
            is_internal: false,
        },
    );

    // CWE-416: vuln `free(p); *p;` vs safe `free(p); slot = malloc(); load slot; *slot;`.
    let mut f_416_vuln = empty_mid("uaf_vuln", 0x1300);
    let ptr = add_param(&mut f_416_vuln, 64);
    let ptre = f_416_vuln.value_expr(ptr);
    let m1 = f_416_vuln.alloc_mem();
    let ef = f_416_vuln.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x1810)),
            args: vec![ptre],
            rets: vec![],
            in_mem: MemVer(0),
            out_mem: m1,
        },
        Some(addr(0x1300)),
    );
    let dst = f_416_vuln.alloc_value(ValueInfo::new(32, ValueOrigin::Synthetic));
    let el = f_416_vuln.alloc_effect(
        EffectOp::Load {
            dst,
            space: DEFAULT_RAM_SPACE,
            addr: ptre,
            size: 4,
            mem: m1,
            volatile: false,
        },
        Some(addr(0x1308)),
    );
    f_416_vuln.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            phis: vec![],
            mem_phi: None,
            effects: vec![ef, el],
            term: Terminator::Return(vec![]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1300, 0x10).expect("r"),
            is_internal: false,
        },
    );

    let mut f_416_safe = empty_mid("uaf_safe", 0x1400);
    let slot = add_slot(&mut f_416_safe, -8, 8);
    let p0 = add_param(&mut f_416_safe, 64);
    let p0e = f_416_safe.value_expr(p0);
    let s1 = f_416_safe.alloc_effect(
        EffectOp::StoreSlot {
            slot,
            offset: 0,
            size: 8,
            val: p0e,
        },
        Some(addr(0x1400)),
    );
    let m1 = f_416_safe.alloc_mem();
    let cf = f_416_safe.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x1810)),
            args: vec![p0e],
            rets: vec![],
            in_mem: MemVer(0),
            out_mem: m1,
        },
        Some(addr(0x1404)),
    );
    let c16 = f_416_safe.const_expr(64, 16);
    let p_new = f_416_safe.alloc_value(ValueInfo::new(64, ValueOrigin::Synthetic));
    let m2 = f_416_safe.alloc_mem();
    let cm = f_416_safe.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x1800)),
            args: vec![c16],
            rets: vec![p_new],
            in_mem: m1,
            out_mem: m2,
        },
        Some(addr(0x1408)),
    );
    let p_new_e = f_416_safe.value_expr(p_new);
    let s2 = f_416_safe.alloc_effect(
        EffectOp::StoreSlot {
            slot,
            offset: 0,
            size: 8,
            val: p_new_e,
        },
        Some(addr(0x140c)),
    );
    let reloaded = f_416_safe.alloc_value(ValueInfo::new(64, ValueOrigin::Synthetic));
    let ls = f_416_safe.alloc_effect(
        EffectOp::LoadSlot {
            dst: reloaded,
            slot,
            offset: 0,
            size: 8,
        },
        Some(addr(0x1410)),
    );
    let rel_e = f_416_safe.value_expr(reloaded);
    let out_v = f_416_safe.alloc_value(ValueInfo::new(32, ValueOrigin::Synthetic));
    let ld = f_416_safe.alloc_effect(
        EffectOp::Load {
            dst: out_v,
            space: DEFAULT_RAM_SPACE,
            addr: rel_e,
            size: 4,
            mem: m2,
            volatile: false,
        },
        Some(addr(0x1414)),
    );
    f_416_safe.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            phis: vec![],
            mem_phi: None,
            effects: vec![s1, cf, cm, s2, ls, ld],
            term: Terminator::Return(vec![]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1400, 0x20).expect("r"),
            is_internal: false,
        },
    );

    // CWE-078: system("/bin/true") [safe], system(param) [vuln].
    let mut f_078 = empty_mid("cmd_cases", 0x1500);
    let cmd = add_param(&mut f_078, 64);
    let cmde = f_078.value_expr(cmd);
    let const_cmd = f_078.const_expr(64, 0x2010);
    let m1 = f_078.alloc_mem();
    let m2 = f_078.alloc_mem();
    let c_safe = f_078.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x1840)),
            args: vec![const_cmd],
            rets: vec![],
            in_mem: MemVer(0),
            out_mem: m1,
        },
        Some(addr(0x1500)),
    );
    let c_vuln = f_078.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x1840)),
            args: vec![cmde],
            rets: vec![],
            in_mem: m1,
            out_mem: m2,
        },
        Some(addr(0x1508)),
    );
    f_078.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            phis: vec![],
            mem_phi: None,
            effects: vec![c_safe, c_vuln],
            term: Terminator::Return(vec![]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1500, 0x10).expect("r"),
            is_internal: false,
        },
    );

    let store = extract_facts(
        &view,
        &[
            (&f_190, None),
            (&f_134, None),
            (&f_416_vuln, None),
            (&f_416_safe, None),
            (&f_078, None),
        ],
    );
    // Determinism check.
    let store2 = extract_facts(
        &view,
        &[
            (&f_078, None),
            (&f_416_safe, None),
            (&f_134, None),
            (&f_416_vuln, None),
            (&f_190, None),
        ],
    );
    assert_eq!(store.digest(), store2.digest());

    let findings = run_cwe_suite(&store, &QueryBudget::default()).expect("suite ok");
    for f in &findings {
        assert_eq!(f.fidelity, FindingFidelity::F1, "must never exceed F1");
    }
    let has = |rule: &str, site: u64| {
        findings
            .iter()
            .any(|f| f.rule_id == rule && f.site_addr.offset == site)
    };
    assert!(has("CWE-190", 0x1108));
    assert!(!has("CWE-134", 0x1200));
    assert!(has("CWE-134", 0x1204));
    assert!(!has("CWE-134", 0x1208));
    assert!(has("CWE-134", 0x120c));
    assert!(has("CWE-416", 0x1308));
    assert!(
        !findings
            .iter()
            .any(|f| f.rule_id == "CWE-416" && f.func_addr.offset == 0x1400),
        "reassigned pointer must not trigger CWE-416"
    );
    assert!(!has("CWE-078", 0x1500));
    assert!(has("CWE-078", 0x1508));
    assert!(has("CWE-693/RWX", 0x3000));
}

#[test]
fn taint_spec_source_sink_and_sanitizer() {
    let db = make_db_with_imports(
        &[("getenv", 0x1800), ("sanitize", 0x1810), ("system", 0x1820)],
        &[("CMD", 0x2000)],
        false,
    );
    let view = db.view();

    let mut mid = empty_mid("taint_fn", 0x1100);
    let k = mid.const_expr(64, 0x2000);
    let raw = mid.alloc_value(ValueInfo::new(64, ValueOrigin::Synthetic));
    let m1 = mid.alloc_mem();
    let e0 = mid.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x1800)),
            args: vec![k],
            rets: vec![raw],
            in_mem: MemVer(0),
            out_mem: m1,
        },
        Some(addr(0x1100)),
    );
    let raw_e = mid.value_expr(raw);
    let m2 = mid.alloc_mem();
    let e1 = mid.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x1820)),
            args: vec![raw_e],
            rets: vec![],
            in_mem: m1,
            out_mem: m2,
        },
        Some(addr(0x1108)),
    );
    mid.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            phis: vec![],
            mem_phi: None,
            effects: vec![e0, e1],
            term: Terminator::Return(vec![]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1100, 0x10).expect("r"),
            is_internal: false,
        },
    );

    let store = extract_facts(&view, &[(&mid, None)]);
    let spec = TaintSpec {
        name: "env_to_system".to_string(),
        sources: vec!["getenv".to_string()],
        sinks: vec!["system".to_string()],
        sanitizers: vec!["sanitize".to_string()],
        max_hops: 8,
    };
    let res = spec.run(&store, &QueryBudget::default()).expect("taint ok");
    assert_eq!(res.rows.len(), 1);

    // When `getenv` itself is listed as a sanitizer, flow is suppressed.
    let spec_san = TaintSpec {
        sanitizers: vec!["getenv".to_string()],
        ..spec
    };
    let res2 = spec_san
        .run(&store, &QueryBudget::default())
        .expect("taint san ok");
    assert!(res2.rows.is_empty());
}

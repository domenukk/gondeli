//! Integration tests for Wave-2 `gndli-query` parity (`#393`):
//! - `G30` `SourceMount` Tier-A (R8 `mapping.txt`, Go `.gopclntab`/DWARF/`.debug_macro`/BTF hooks),
//!   `ConfigFlagInferrer`, JNI `Java_*`/`RegisterNatives` linker, `miscompile` & `supply-chain`
//!   audits, `AnalysisScope`, and `exclude_source_roles`.
//! - `G30` Tier-B `compile_commands.json` parser, Rust DWARF field projection, and `bwrap` runner.
//! - Non-circular `VerifyRecompEngine` (L0/L1/L2 inside `bwrap`), `provenance.json`,
//!   `.note.gondeli`, `ExternalOracle`, and `MmioRecorder`.
//! - 7-stage `deobf_dyn` (`.init_array`, `W^X` OEP, `.eh_frame` FDEs, `|S|<=3` probe, `BRANCHIND` slice).

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_core::{
    AddrRange, Address, AddressSpaceId, ArchId, BlockId, DEFAULT_RAM_SPACE, DecompilePolicy,
    Endianness, FieldDef, Perms, ProgramDb, Provenance, ProvenanceKind, RevisionId, Segment,
    SourceCopyleftKind, SourceRole, SymbolKind, TypeDef,
};
use gndli_emu::{Emulator, PagePerm};
use gndli_ir::{
    BinaryOp, EffectOp, MemVer, MidBlock, MidFunc, PureExpr, Terminator, ValueId, ValueInfo,
    ValueOrigin,
};
use gndli_query::{
    AnalysisScope, BinaryFlagEvidence, BtfFieldRecord, BtfTypeRecord, BuildProfile, ConfigFlagHint,
    ConfigFlagInferrer, DebugMacroRecord, DefaultTierAIngestor, DexNativeMethod, DiffOracleCase,
    DwarfLineRecord, ExternalOracle, FindingFidelity, GoPclnEntry, InferredFlagValue,
    InitArrayConfig, JniLinkKind, LayoutDriftChecker, MAX_PROBE_REGS, MacroCatalog,
    MiscompileCheck, MiscompileKind, MmioRecorder, PureRustBvSolver, QemuOracleCase,
    QemuOracleResult, R8Mapping, RegSubsetProbeConfig, RegisteredNativeBinding, Rung, RungOutcome,
    RungStatus, SourceMountEntry, SourceMountRegistry, SourceSpan, SourceSpanIndex,
    SupplyChainInput, SymTarget, TierABundle, TierBRunner, TierBRunnerConfig, VerifyRecompConfig,
    VerifyRecompEngine, VerifyRecompInputs, WxOepConfig, WxOepReason, audit_miscompile,
    audit_supply_chain, cluster_eh_frame_fdes, decode_gondeli_elf_note, detect_wx_oep,
    encode_gondeli_elf_note, encode_jni_mangled, fail_closed_if_unverified, find_bwrap,
    ingest_tier_a_into, jni_long_symbol, jni_short_symbol, link_jni_natives,
    parse_compile_commands_json, parse_eh_frame_fdes, parse_init_array_pointers,
    parse_rust_dwarf_field_projection, probe_reg_subsets, run_init_array_overlay,
    slice_all_branchind,
};
use gndli_sleigh::{CompiledIsa, LanguageRegistry};

static NEXT_TMP: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let seq = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
    let d = env::temp_dir().join(format!("gndli_w2q_{tag}_{}_{seq}", std::process::id()));
    let _rm = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).expect("mkdir");
    d
}

fn empty_mid(name: &str) -> MidFunc {
    MidFunc {
        name: name.into(),
        entry_addr: Address::new(DEFAULT_RAM_SPACE, 0x1000),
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
    }
}

#[test]
fn g30_r8_mapping_parser_and_tier_a_ingestion() {
    let mapping_txt = r#"
# {"id":"com.android.tools.r8.mapping","version":"2.2"}
com.example.Crypto -> a.b:
# {"id":"sourceFile","fileName":"Crypto.java"}
    int keyLen -> a
    1:5:byte[] encrypt(byte[],int):42:46 -> b
    6:9:void helper():10 -> c
    # {"id":"com.android.tools.r8.synthesized"}
"#;
    let map = R8Mapping::parse(mapping_txt, SourceRole::FirstParty, false).expect("parse r8");
    assert_eq!(map.headers.len(), 1);
    let cls = map.deobfuscate_class("a.b").expect("class");
    assert_eq!(cls.original_name, "com.example.Crypto");
    assert_eq!(cls.source_file.as_deref(), Some("Crypto.java"));
    assert_eq!(
        map.deobfuscate_field("a.b", "a").unwrap().original_name,
        "keyLen"
    );
    let enc = map.deobfuscate_method("a.b", "b", Some(3));
    assert_eq!(enc.len(), 1);
    assert_eq!(enc[0].original_name, "encrypt");
    assert_eq!(enc[0].orig_lines, Some((42, 46)));
    assert!(!enc[0].is_synthesized);
    let syn = map.deobfuscate_method("a.b", "c", Some(7));
    assert!(syn[0].is_synthesized);
    assert!(map.deobfuscate_method("a.b", "b", Some(99)).is_empty());

    // Malformed lines rejected loudly.
    assert!(R8Mapping::parse("    int orphan -> x\n", SourceRole::Unknown, true).is_err());
    assert!(R8Mapping::parse("com.Foo -> a\n", SourceRole::Unknown, true).is_err());
    assert!(R8Mapping::parse("com.Foo:\n", SourceRole::Unknown, true).is_err());
    assert!(
        R8Mapping::parse(
            "com.Foo -> a:\n    int bad( -> x\n",
            SourceRole::Unknown,
            true
        )
        .is_err()
    );

    // Tier-A ingestion respects AnalysisScope, excluded roles, and path confinement.
    let mut reg = SourceMountRegistry::new();
    assert_eq!(reg.scope(), AnalysisScope::Binary);
    reg.mount(SourceMountEntry {
        id: "src".into(),
        root_label: "/repo".into(),
        role: SourceRole::FirstParty,
        license: SourceCopyleftKind::Permissive,
        path_remap: vec![("/build".into(), "/repo".into())],
    })
    .expect("mount");

    let bundle = TierABundle {
        mount_id: Some("src".into()),
        role: SourceRole::FirstParty,
        unverified_source: false,
        go_pclntab: vec![GoPclnEntry {
            pc: Address::new(DEFAULT_RAM_SPACE, 0x1000),
            name: "main.main".into(),
            file: "/build/main.go".into(),
            line: 12,
        }],
        dwarf_lines: vec![
            DwarfLineRecord {
                pc: Address::new(DEFAULT_RAM_SPACE, 0x2000),
                file: "/build/inner.c".into(),
                line: 5,
                col: 1,
                inline_caller: Some(Box::new(DwarfLineRecord {
                    pc: Address::new(DEFAULT_RAM_SPACE, 0x2000),
                    file: "/build/outer.c".into(),
                    line: 20,
                    col: 3,
                    inline_caller: None,
                })),
            },
            DwarfLineRecord {
                pc: Address::new(DEFAULT_RAM_SPACE, 0x3000),
                file: "/etc/passwd".into(),
                line: 1,
                col: 0,
                inline_caller: None,
            },
        ],
        debug_macros: vec![DebugMacroRecord {
            name: "BUF_SZ".into(),
            params: None,
            value: "64".into(),
            file: "/build/defs.h".into(),
            line: 3,
        }],
        btf_types: vec![BtfTypeRecord {
            id: 7,
            name: "pkt".into(),
            size_bytes: 8,
            fields: vec![BtfFieldRecord {
                name: "len".into(),
                bit_offset: 32,
                size_bytes: Some(4),
            }],
            is_union: false,
        }],
    };
    let mut spans = SourceSpanIndex::new();
    let mut macros = MacroCatalog::new();
    let mut layouts = Vec::new();
    let ingestor = DefaultTierAIngestor;
    // Default Binary scope ingests nothing.
    let s0 = ingest_tier_a_into(
        &ingestor,
        &bundle,
        &reg,
        &mut spans,
        &mut macros,
        &mut layouts,
    )
    .expect("binary scope");
    assert_eq!(s0.spans_inserted, 0);

    // Enable Both scope.
    reg.set_scope(AnalysisScope::Both);
    let s1 = ingest_tier_a_into(
        &ingestor,
        &bundle,
        &reg,
        &mut spans,
        &mut macros,
        &mut layouts,
    )
    .expect("both scope");
    assert_eq!(s1.spans_inserted, 2);
    assert_eq!(s1.rejected_paths, 1);
    assert_eq!(s1.macros_inserted, 1);
    assert_eq!(s1.layouts_inserted, 1);
    assert_eq!(macros.get("BUF_SZ")[0].value, "64");
    assert_eq!(
        spans.spans_for_pc(Address::new(DEFAULT_RAM_SPACE, 0x2000))[0]
            .frames
            .len(),
        2
    );

    // Excluded role ingests nothing.
    let leak_reg = reg.with_excluded_roles([SourceRole::FirstParty]);
    let s2 = ingest_tier_a_into(
        &ingestor,
        &bundle,
        &leak_reg,
        &mut spans,
        &mut macros,
        &mut layouts,
    )
    .expect("excluded");
    assert_eq!(s2.spans_inserted, 0);

    // BTF layout checks cleanly against ProgramDb TypeStore.
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut tx = db.begin();
    let u32_id = tx
        .intern_type(TypeDef::Int {
            bits: 32,
            signed: false,
        })
        .unwrap();
    let _pkt = tx
        .intern_type(TypeDef::Struct {
            name: "pkt".into(),
            fields: vec![FieldDef {
                name: "len".into(),
                ty: u32_id,
                offset: 4,
            }],
            size: 8,
            align: 4,
            is_packed: false,
        })
        .unwrap();
    let _rev = tx.commit().unwrap();
    let chk = LayoutDriftChecker::check_struct(&layouts[0], db.view().types());
    assert_eq!(chk.status, gndli_query::AlignmentStatus::VerifiedExact);
}

#[test]
fn g30_config_flag_inferrer_jni_linker_and_audits() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut tx = db.begin();
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");
    let _s0 = tx
        .add_symbol(
            "__asan_report_load4",
            Address::new(DEFAULT_RAM_SPACE, 0x1000),
            0,
            SymbolKind::Import,
            None,
            prov.clone(),
        )
        .unwrap();
    let _s1 = tx
        .add_symbol(
            "Java_com_example_Foo_1Bar_open",
            Address::new(DEFAULT_RAM_SPACE, 0x2000),
            0,
            SymbolKind::Export,
            None,
            prov.clone(),
        )
        .unwrap();
    let _s2 = tx
        .add_symbol(
            "Java_com_example_Foo_1Bar_enc___3BI",
            Address::new(DEFAULT_RAM_SPACE, 0x2100),
            0,
            SymbolKind::Export,
            None,
            prov.clone(),
        )
        .unwrap();
    let _s3 = tx
        .add_symbol(
            "Java_com_example_Foo_1Bar_amb",
            Address::new(DEFAULT_RAM_SPACE, 0x2200),
            0,
            SymbolKind::Export,
            None,
            prov,
        )
        .unwrap();
    let _rev = tx.commit().unwrap();
    let view = db.view();

    let mut reg = SourceMountRegistry::new()
        .with_scope(AnalysisScope::Both)
        .with_excluded_roles([SourceRole::Leak]);

    let mut catalog = MacroCatalog::new();
    catalog
        .scan_str("a.h", SourceRole::FirstParty, "#ifdef CONFIG_X\n#endif\n")
        .unwrap();
    let mut ev = BinaryFlagEvidence::from_view(&view);
    ev.hints = vec![
        ConfigFlagHint {
            flag: "CONFIG_KASAN".into(),
            expected_value: Some("1".into()),
            required_symbols: vec!["__asan_report_load4".into()],
            forbidden_symbols: vec![],
            expected_struct_size: None,
            role: SourceRole::FirstParty,
            unverified_source: false,
        },
        ConfigFlagHint {
            flag: "CONFIG_OFF".into(),
            expected_value: None,
            required_symbols: vec!["missing_sym".into()],
            forbidden_symbols: vec![],
            expected_struct_size: None,
            role: SourceRole::FirstParty,
            unverified_source: true,
        },
        ConfigFlagHint {
            flag: "CONFIG_CONFLICT".into(),
            expected_value: None,
            required_symbols: vec!["__asan_report_load4".into(), "missing_sym".into()],
            forbidden_symbols: vec![],
            expected_struct_size: None,
            role: SourceRole::FirstParty,
            unverified_source: false,
        },
        ConfigFlagHint {
            flag: "CONFIG_LEAK".into(),
            expected_value: None,
            required_symbols: vec!["__asan_report_load4".into()],
            forbidden_symbols: vec![],
            expected_struct_size: None,
            role: SourceRole::Leak,
            unverified_source: false,
        },
    ];
    let inferred = ConfigFlagInferrer::infer(&catalog, &ev, &reg);
    assert_eq!(
        inferred["CONFIG_KASAN"].value,
        InferredFlagValue::Defined(Some("1".into()))
    );
    assert_eq!(inferred["CONFIG_OFF"].value, InferredFlagValue::Undefined);
    assert_eq!(
        inferred["CONFIG_CONFLICT"].value,
        InferredFlagValue::Conflicting
    );
    assert_eq!(inferred["CONFIG_X"].value, InferredFlagValue::Unknown);
    assert!(!inferred.contains_key("CONFIG_LEAK"));

    // JNI mangling & linker.
    assert_eq!(encode_jni_mangled("a_b;[c"), "a_1b_2_3c");
    assert_eq!(
        jni_short_symbol("com.example.Foo_Bar", "open"),
        "Java_com_example_Foo_1Bar_open"
    );
    assert_eq!(
        jni_long_symbol("com.example.Foo_Bar", "enc", "([BI)V").as_deref(),
        Some("Java_com_example_Foo_1Bar_enc___3BI")
    );
    let dex = vec![
        DexNativeMethod {
            class_name: "com.example.Foo_Bar".into(),
            method_name: "open".into(),
            descriptor: "()V".into(),
            file: None,
            line: 0,
            role: SourceRole::FirstParty,
        },
        DexNativeMethod {
            class_name: "com.example.Foo_Bar".into(),
            method_name: "enc".into(),
            descriptor: "([BI)V".into(),
            file: None,
            line: 0,
            role: SourceRole::FirstParty,
        },
        DexNativeMethod {
            class_name: "com.example.Foo_Bar".into(),
            method_name: "amb".into(),
            descriptor: "(I)V".into(),
            file: None,
            line: 0,
            role: SourceRole::FirstParty,
        },
        DexNativeMethod {
            class_name: "com.example.Foo_Bar".into(),
            method_name: "amb".into(),
            descriptor: "(J)V".into(),
            file: None,
            line: 0,
            role: SourceRole::FirstParty,
        },
        DexNativeMethod {
            class_name: "com.example.Dyn".into(),
            method_name: "run".into(),
            descriptor: "()I".into(),
            file: None,
            line: 0,
            role: SourceRole::FirstParty,
        },
    ];
    let registered = vec![RegisteredNativeBinding {
        class_name: "Lcom/example/Dyn;".into(),
        method_name: "run".into(),
        descriptor: "()I".into(),
        fn_ptr: Address::new(DEFAULT_RAM_SPACE, 0x3000),
    }];
    let links = link_jni_natives(&dex, &view, &registered, &reg);
    assert_eq!(links.len(), 5);
    assert!(
        links
            .iter()
            .any(|l| l.kind == JniLinkKind::RegisterNatives && l.native_addr.offset == 0x3000)
    );
    assert!(
        links
            .iter()
            .any(|l| l.kind == JniLinkKind::StaticLongOverloaded && l.native_addr.offset == 0x2100)
    );
    assert!(
        links
            .iter()
            .any(|l| l.dex.method_name == "amb" && l.unverified_source)
    );

    // Miscompile & supply-chain audits.
    let mid = empty_mid("f");
    let span = SourceSpan {
        file: "a.c".into(),
        line: 10,
        col: 1,
        role: SourceRole::FirstParty,
        unverified_source: true,
    };
    let mc = audit_miscompile(
        &mid,
        &[
            MiscompileCheck {
                site: Address::new(DEFAULT_RAM_SPACE, 0x1000),
                span: span.clone(),
                kind: MiscompileKind::VolatileElided,
                source_note: "volatile write".into(),
            },
            MiscompileCheck {
                site: Address::new(DEFAULT_RAM_SPACE, 0x1000),
                span,
                kind: MiscompileKind::BarrierElided,
                source_note: "mb()".into(),
            },
        ],
        &reg,
    );
    assert_eq!(mc.len(), 2);
    assert_ne!(mc[0].id, mc[1].id);
    assert_eq!(mc[0].fidelity, FindingFidelity::F0);

    let sc = audit_supply_chain(
        &SupplyChainInput {
            expected_artifacts: BTreeMap::from([
                ("a.o".into(), [1u8; 32]),
                ("b.o".into(), [2u8; 32]),
            ]),
            observed_artifacts: BTreeMap::from([
                ("a.o".into(), [9u8; 32]),
                ("extra.o".into(), [3u8; 32]),
            ]),
            unmapped_binary_symbols: vec![
                ("_start".into(), Address::new(DEFAULT_RAM_SPACE, 0x400)),
                ("backdoor".into(), Address::new(DEFAULT_RAM_SPACE, 0x500)),
            ],
            allowed_symbol_prefixes: vec!["_start".into()],
            role: SourceRole::FirstParty,
            unverified_source: false,
        },
        &reg,
    );
    assert_eq!(sc.len(), 4);

    // Binary scope suppresses both audits.
    reg.set_scope(AnalysisScope::Binary);
    assert!(audit_miscompile(&mid, &[], &reg).is_empty());
    assert!(link_jni_natives(&dex, &view, &registered, &reg).is_empty());
}

#[test]
fn g30_tier_b_compile_commands_and_bwrap_guards() {
    let cc_json = r#"[
        {"directory": "/src", "file": "a.c", "command": "gcc -O2 -DMSG=\"hi there\" -c a.c"},
        {"directory": "/src", "file": "b.c", "arguments": ["gcc", "-c", "b.c"]}
    ]"#;
    let entries = parse_compile_commands_json(cc_json).expect("parse cc");
    assert_eq!(entries.len(), 2);
    assert_eq!(
        entries[0].resolved_argv().unwrap(),
        vec!["gcc", "-O2", "-DMSG=hi there", "-c", "a.c"]
    );
    let bad_cc = r#"[{"directory":"/src","file":"a.c","command":"gcc a.c; id"}]"#;
    assert!(
        parse_compile_commands_json(bad_cc).unwrap()[0]
            .resolved_argv()
            .is_err()
    );
    let bad_q = r#"[{"directory":"/src","file":"a.c","command":"gcc 'unterminated"}]"#;
    assert!(
        parse_compile_commands_json(bad_q).unwrap()[0]
            .resolved_argv()
            .is_err()
    );

    let proj =
        parse_rust_dwarf_field_projection("STRUCT Foo 16\nFIELD Foo x 0 8\nFIELD Foo y 8 4\n")
            .expect("proj");
    assert_eq!(proj.len(), 1);
    assert_eq!(proj[0].fields.len(), 2);
    assert!(!proj[0].unverified_source);
    assert!(parse_rust_dwarf_field_projection("BOGUS 1 2").is_err());

    let src_dir = temp_dir("tb_src");
    let work_dir = temp_dir("tb_work");
    let argv = vec!["/bin/true".to_string()];
    // Denied without --allow-untrusted-build.
    let r_def = TierBRunner::new(TierBRunnerConfig::default());
    assert!(r_def.build_plan(&src_dir, &work_dir, &argv).is_err());
    // Denied under --secure even with allow_untrusted_build.
    let r_sec = TierBRunner::new(TierBRunnerConfig {
        secure: true,
        allow_untrusted_build: true,
        ..TierBRunnerConfig::default()
    });
    assert!(r_sec.build_plan(&src_dir, &work_dir, &argv).is_err());
    // Rejects binding into /usr/local.
    let r_local = TierBRunner::new(TierBRunnerConfig {
        allow_untrusted_build: true,
        extra_ro_binds: vec![(src_dir.clone(), "/usr/local/evil".into())],
        ..TierBRunnerConfig::default()
    });
    assert!(r_local.build_plan(&src_dir, &work_dir, &argv).is_err());
    // Rejects missing bwrap.
    let r_missing = TierBRunner::new(TierBRunnerConfig {
        allow_untrusted_build: true,
        bwrap_path: Some(PathBuf::from("/nonexistent/bwrap")),
        ..TierBRunnerConfig::default()
    });
    assert!(r_missing.build_plan(&src_dir, &work_dir, &argv).is_err());

    if find_bwrap().is_some() {
        let runner = TierBRunner::new(TierBRunnerConfig {
            allow_untrusted_build: true,
            ..TierBRunnerConfig::default()
        });
        let plan = runner.build_plan(&src_dir, &work_dir, &argv).expect("plan");
        assert!(plan.args.contains(&"--unshare-all".to_string()));
        assert!(plan.args.contains(&"--remount-ro".to_string()));
        assert!(plan.args.contains(&"--clearenv".to_string()));
        let out = runner.run_command(&src_dir, &work_dir, &argv).expect("run");
        assert_eq!(out.exit_code, 0);
        // Confirm /usr/local is empty inside bwrap.
        let ls = runner
            .run_command(
                &src_dir,
                &work_dir,
                &["/bin/ls".into(), "-A".into(), "/usr/local".into()],
            )
            .expect("ls /usr/local");
        assert_eq!(ls.exit_code, 0);
        assert!(ls.stdout.is_empty());
        let layouts = runner
            .run_rust_dwarf_field_projection(
                &src_dir,
                &work_dir,
                &[
                    "/usr/bin/printf".into(),
                    "STRUCT Bar 8\\nFIELD Bar a 0 4\\n".into(),
                ],
            )
            .expect("proj run");
        assert_eq!(layouts[0].name, "Bar");
    }

    let _r1 = fs::remove_dir_all(&src_dir);
    let _r2 = fs::remove_dir_all(&work_dir);
}

struct StubOracle;
impl ExternalOracle for StubOracle {
    fn run_case(
        &self,
        _case: &QemuOracleCase,
    ) -> Result<QemuOracleResult, gndli_query::QueryError> {
        Ok(QemuOracleResult {
            exit_code: 7,
            stdout: b"ok:hi\n".to_vec(),
            stderr: Vec::new(),
        })
    }
}

#[test]
fn verify_recomp_engine_bwrap_provenance_elf_note_and_mmio() {
    let mut rec = MmioRecorder::new();
    rec.record_read(Address::new(DEFAULT_RAM_SPACE, 0x4000_0000), 4, 1, false);
    rec.record_write(Address::new(DEFAULT_RAM_SPACE, 0x4000_0004), 4, 0x41, true);
    assert_eq!(rec.events().len(), 2);
    assert!(!rec.is_truncated());
    let d = rec.digest();
    assert_ne!(d, [0u8; 32]);

    let pass = RungOutcome {
        rung: Rung::F0,
        status: RungStatus::Pass {
            detail: "ok".into(),
        },
        score_bps: Some(10_000),
    };
    let downgraded = fail_closed_if_unverified(true, pass.clone());
    assert!(downgraded.status.is_inconclusive());
    assert!(
        fail_closed_if_unverified(false, pass.clone())
            .status
            .is_verified()
    );

    // Policy & --secure guards.
    let e_sec = VerifyRecompEngine::new(VerifyRecompConfig {
        secure: true,
        ..VerifyRecompConfig::default()
    });
    assert!(
        e_sec
            .verify_source("int main(void){return 0;}", &VerifyRecompInputs::default())
            .is_err()
    );
    let e_nodec = VerifyRecompEngine::new(VerifyRecompConfig {
        policy: DecompilePolicy::Forbidden,
        ..VerifyRecompConfig::default()
    });
    assert!(
        e_nodec
            .verify_source("int main(void){return 0;}", &VerifyRecompInputs::default())
            .is_err()
    );

    // unverified_source fails closed as Inconclusive without invoking bwrap.
    let e_unv = VerifyRecompEngine::new(VerifyRecompConfig {
        unverified_source: true,
        bwrap_path: Some(PathBuf::from("/nonexistent/bwrap")),
        ..VerifyRecompConfig::default()
    });
    let r_unv = e_unv
        .verify_source("int main(void){return 0;}", &VerifyRecompInputs::default())
        .expect("unverified");
    assert!(r_unv.l2_status.is_inconclusive());
    let decoded_le = decode_gondeli_elf_note(&r_unv.elf_note, false).expect("decode note");
    assert_eq!(decoded_le, r_unv.provenance);
    let note_be = encode_gondeli_elf_note(&r_unv.provenance, true).expect("encode be");
    assert_eq!(
        decode_gondeli_elf_note(&note_be, true).expect("decode be"),
        r_unv.provenance
    );
    assert!(decode_gondeli_elf_note(&note_be[..8], true).is_err());
    let mut bad_type = r_unv.elf_note.clone();
    bad_type[8] ^= 0xff;
    assert!(decode_gondeli_elf_note(&bad_type, false).is_err());

    if find_bwrap().is_some() && Path::new("/usr/bin/gcc").is_file() {
        let eng = VerifyRecompEngine::new(VerifyRecompConfig {
            profile: BuildProfile::StrictIsoC11,
            ..VerifyRecompConfig::default()
        });
        let c_src = "#include <stdio.h>\nint main(void){char b[16];if(!fgets(b,16,stdin))return 1;printf(\"ok:%s\\n\",b);return 7;}\n";
        let inputs = VerifyRecompInputs {
            f0_outcome: Some(&pass),
            revision: RevisionId {
                seq: 3,
                digest: [3u8; 32],
            },
            recorded_cases: &[DiffOracleCase {
                case: QemuOracleCase {
                    name: "c1".into(),
                    args: vec![],
                    stdin: b"hi".to_vec(),
                },
                expected: QemuOracleResult {
                    exit_code: 7,
                    stdout: b"ok:hi\n".to_vec(),
                    stderr: vec![],
                },
            }],
            oracle: Some(&StubOracle),
            oracle_cases: &[QemuOracleCase {
                name: "c2".into(),
                args: vec![],
                stdin: b"hi".to_vec(),
            }],
            mmio: Some(&rec),
        };
        let rep = eng.verify_source(c_src, &inputs).expect("verify c");
        assert!(
            rep.l1_status.is_verified(),
            "stderr: {}",
            rep.compiler_stderr
        );
        assert!(rep.l2_status.is_verified());
        assert!(
            rep.provenance.f0_passed && rep.provenance.l1_compiled && rep.provenance.l2_matched
        );
        assert_eq!(rep.mmio_digest, Some(d));

        // 0 cases -> L2 Inconclusive.
        let r0 = eng
            .verify_source(c_src, &VerifyRecompInputs::default())
            .expect("0 cases");
        assert!(r0.l1_status.is_verified());
        assert!(r0.l2_status.is_inconclusive());

        // Mismatch -> L2 Fail.
        let bad_case = VerifyRecompInputs {
            recorded_cases: &[DiffOracleCase {
                case: QemuOracleCase {
                    name: "m".into(),
                    args: vec![],
                    stdin: b"hi".to_vec(),
                },
                expected: QemuOracleResult {
                    exit_code: 0,
                    stdout: vec![],
                    stderr: vec![],
                },
            }],
            ..VerifyRecompInputs::default()
        };
        assert!(
            eng.verify_source(c_src, &bad_case)
                .expect("mismatch")
                .l2_status
                .is_fail()
        );

        // Unused variable fails StrictIsoC11 `-Werror`.
        let r_err = eng
            .verify_source(
                "int main(void){int x=1;return 0;}\n",
                &VerifyRecompInputs::default(),
            )
            .expect("werror");
        assert!(r_err.l1_status.is_fail());
        assert!(r_err.l2_status.is_inconclusive());
    }

    // Live Rust2024 profile inside bwrap if rustc sysroot is available.
    if find_bwrap().is_some()
        && let Ok(out) = Command::new("rustc").args(["--print", "sysroot"]).output()
        && out.status.success()
    {
        let sysroot = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim().to_string());
        if sysroot.is_dir() && !sysroot.symlink_metadata().unwrap().file_type().is_symlink() {
            let eng = VerifyRecompEngine::new(VerifyRecompConfig {
                profile: BuildProfile::Rust2024,
                rustc_sysroot: Some(sysroot),
                ..VerifyRecompConfig::default()
            });
            let rs_src = "fn main() { println!(\"rs2024\"); }\n";
            let inputs = VerifyRecompInputs {
                recorded_cases: &[DiffOracleCase {
                    case: QemuOracleCase {
                        name: "r1".into(),
                        args: vec![],
                        stdin: vec![],
                    },
                    expected: QemuOracleResult {
                        exit_code: 0,
                        stdout: b"rs2024\n".to_vec(),
                        stderr: vec![],
                    },
                }],
                ..VerifyRecompInputs::default()
            };
            let rep = eng.verify_source(rs_src, &inputs).expect("verify rs");
            assert!(
                rep.l1_status.is_verified(),
                "stderr: {}",
                rep.compiler_stderr
            );
            assert!(rep.l2_status.is_verified());
        }
    }
}

#[test]
fn deobf_dyn_five_stages_unit_and_sla4() {
    // 1. `.eh_frame` CIE v1 (`zR`, `DW_EH_PE_pcrel | sdata4` = 0x1b) + 3 FDEs.
    let mut eh = Vec::new();
    // CIE body: cie_id=0 (4), ver=1 (1), aug="zR\0" (3), caf=1 (1), daf=0x78 (1), rar=16 (1), aug_len=1 (1), enc=0x1b (1) => 13 bytes
    eh.extend_from_slice(&13u32.to_le_bytes());
    eh.extend_from_slice(&0u32.to_le_bytes());
    eh.push(1);
    eh.extend_from_slice(b"zR\0");
    eh.extend_from_slice(&[1, 0x78, 16, 1, 0x1b]);
    let sec_base = 0x4000u64;
    for target in [0x1000u64, 0x1010, 0x1020] {
        let id_off = eh.len() + 4;
        eh.extend_from_slice(&12u32.to_le_bytes()); // cie_ptr (4) + loc (4) + range (4)
        eh.extend_from_slice(&(id_off as u32).to_le_bytes());
        let field_addr = sec_base + (id_off as u64) + 4;
        let rel = (target as i64 - field_addr as i64) as i32;
        eh.extend_from_slice(&rel.to_le_bytes());
        eh.extend_from_slice(&12u32.to_le_bytes());
    }
    eh.extend_from_slice(&0u32.to_le_bytes());
    let fdes = parse_eh_frame_fdes(&eh, Address::new(DEFAULT_RAM_SPACE, sec_base), 8, false)
        .expect("parse eh_frame");
    assert_eq!(fdes.len(), 3);
    assert_eq!(fdes[0].range.start, 0x1000);
    let clusters = cluster_eh_frame_fdes(&fdes, 32, 8, 2);
    assert_eq!(clusters.len(), 1);
    assert_eq!(clusters[0].stub_count, 3);

    // Reject DW_EH_PE_indirect (0x9b).
    let mut bad_eh = eh.clone();
    bad_eh[16] = 0x9b;
    assert!(
        parse_eh_frame_fdes(&bad_eh, Address::new(DEFAULT_RAM_SPACE, sec_base), 8, false).is_err()
    );

    // 2. `parse_init_array_pointers` skips 0 and u64::MAX.
    let mut init_bytes = Vec::new();
    for v in [0u64, 0x1000, u64::MAX, 0x2000] {
        init_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut tx = db.begin();
    tx.add_segment(
        Segment::new(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x5000, init_bytes.len() as u64).unwrap(),
            Perms::READ,
            ".init_array",
            None,
            false,
            init_bytes,
            Provenance::certain(ProvenanceKind::Loader, "test"),
        )
        .unwrap(),
    )
    .unwrap();
    let _rev = tx.commit().unwrap();
    let ptrs = parse_init_array_pointers(
        &db.view(),
        AddrRange::from_len(DEFAULT_RAM_SPACE, 0x5000, 32).unwrap(),
        8,
        false,
        16,
    );
    assert_eq!(
        ptrs,
        vec![
            Address::new(DEFAULT_RAM_SPACE, 0x1000),
            Address::new(DEFAULT_RAM_SPACE, 0x2000),
        ]
    );

    // 3. `probe_reg_subsets` (`|S| <= 3`) & `slice_all_branchind`.
    let mut f = empty_mid("probe");
    let v0 = f.alloc_value(ValueInfo::new(8, ValueOrigin::Param(0)));
    let v1 = f.alloc_value(ValueInfo::new(8, ValueOrigin::Param(1)));
    let v2 = f.alloc_value(ValueInfo::new(8, ValueOrigin::Param(2)));
    let v3 = f.alloc_value(ValueInfo::new(64, ValueOrigin::Synthetic));
    f.params = vec![v0, v1, v2];
    let (e0, e1) = (f.value_expr(v0), f.value_expr(v1));
    let exor = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::BitXor,
        bits: 8,
        lhs: e0,
        rhs: e1,
    });
    let c42 = f.const_expr(8, 0x42);
    let eeq = f.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Eq,
        bits: 1,
        lhs: exor,
        rhs: c42,
    });
    let base = f.const_expr(64, 0x8000);
    let z0 = f.alloc_expr(PureExpr::Cast {
        bits: 64,
        kind: gndli_ir::CastKind::ZExt,
        src: e0,
    });
    let addr = f.alloc_expr(PureExpr::PtrAdd {
        bits: 64,
        base,
        index: z0,
        stride: 8,
    });
    let load_eid = f.alloc_effect(
        EffectOp::Load {
            dst: v3,
            space: DEFAULT_RAM_SPACE,
            addr,
            size: 8,
            mem: MemVer(0),
            volatile: false,
        },
        None,
    );
    let ev3 = f.value_expr(v3);
    f.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            phis: vec![],
            mem_phi: None,
            effects: vec![],
            term: Terminator::Branch {
                cond: eeq,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
            origin_range: AddrRange::new(DEFAULT_RAM_SPACE, 0x1000, 0x1004).unwrap(),
            is_internal: false,
        },
    );
    f.blocks.insert(
        BlockId(1),
        MidBlock {
            id: BlockId(1),
            phis: vec![],
            mem_phi: None,
            effects: vec![load_eid],
            term: Terminator::Indirect(ev3),
            origin_range: AddrRange::new(DEFAULT_RAM_SPACE, 0x1004, 0x1008).unwrap(),
            is_internal: false,
        },
    );
    f.blocks.insert(
        BlockId(2),
        MidBlock {
            id: BlockId(2),
            phis: vec![],
            mem_phi: None,
            effects: vec![],
            term: Terminator::Return(vec![]),
            origin_range: AddrRange::new(DEFAULT_RAM_SPACE, 0x1008, 0x1009).unwrap(),
            is_internal: false,
        },
    );
    let seeds = BTreeMap::from([(v0, 0u128), (v1, 0u128), (v2, 0u128)]);
    let prep = probe_reg_subsets(
        &f,
        &[v0, v1, v2],
        &seeds,
        SymTarget::Block(BlockId(1)),
        &PureRustBvSolver::default(),
        &RegSubsetProbeConfig::default(),
    )
    .expect("probe");
    // Minimal hits are {v0} and {v1}; {v0,v1,v2} skipped because minimal_only=true.
    let hit_sets: BTreeSet<Vec<ValueId>> = prep.hits.iter().map(|h| h.subset.clone()).collect();
    assert!(hit_sets.contains(&vec![v0]));
    assert!(hit_sets.contains(&vec![v1]));
    assert!(!hit_sets.contains(&vec![v2]));
    assert!(!hit_sets.contains(&vec![v0, v1, v2]));

    // Exceeding MAX_PROBE_REGS fails loudly.
    let mut big_f = empty_mid("big");
    let mut many = Vec::new();
    for _ in 0..=MAX_PROBE_REGS {
        many.push(big_f.alloc_value(ValueInfo::new(8, ValueOrigin::Synthetic)));
    }
    assert!(
        probe_reg_subsets(
            &big_f,
            &many,
            &BTreeMap::new(),
            SymTarget::Return,
            &PureRustBvSolver::default(),
            &RegSubsetProbeConfig::default(),
        )
        .is_err()
    );

    let slices = slice_all_branchind(&f, 1024, 32);
    assert_eq!(slices.len(), 1);
    assert_eq!(slices[0].mem_loads, vec![load_eid]);
    assert!(slices[0].constants.contains(&0x8000));
    assert!(slices[0].input_values.contains(&v0));
    assert!(!slices[0].truncated);

    // 4 & 5. Live `.init_array` overlay & `W^X` OEP detector under `.sla` v4.
    let Some(sla_dir) = env::var_os("GONDELI_SLEIGH_DIR")
        .or_else(|| env::var_os("GONDELI_GHIDRA_SLA_DIR"))
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
    else {
        return;
    };
    let cache_dir = env::temp_dir().join("gndli_query_test_isa_cache");
    let isa: Arc<CompiledIsa> = Arc::new(
        LanguageRegistry::load_or_refresh_cached(
            &sla_dir,
            &cache_dir,
            "x86:LE:64:default",
            Some("gcc"),
        )
        .expect("load x86_64"),
    );
    let ram = isa.info().default_space;
    let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x1000),
            0x1000,
            PagePerm::RX | PagePerm::INIT,
        )
        .unwrap();
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x2000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .unwrap();
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x70000),
            0x2000,
            PagePerm::RW | PagePerm::INIT,
        )
        .unwrap();
    // ctor at 0x1000: mov dword ptr [0x2000], 0xdeadbeef (via rdi); ret
    let ctor: Vec<u8> = vec![
        0x48, 0xc7, 0xc7, 0x00, 0x20, 0x00, 0x00, // mov rdi, 0x2000
        0xc7, 0x07, 0xef, 0xbe, 0xad, 0xde, // mov dword ptr [rdi], 0xdeadbeef
        0xc3, // ret
    ];
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, 0x1000), &ctor, true)
        .unwrap();
    let mut icfg = InitArrayConfig::new(Address::new(ram, 0x9000_0000));
    icfg.stack_top = Some(0x71000);
    let ires = run_init_array_overlay(
        &mut emu,
        &[Address::new(ram, 0x1000), Address::new(ram, 0xdead_0000)],
        &icfg,
    )
    .expect("init_array");
    assert!(ires.outcomes[0].reached_sentinel && ires.outcomes[0].kept_state);
    assert!(!ires.outcomes[1].reached_sentinel && !ires.outcomes[1].kept_state);
    let mut got = [0u8; 4];
    emu.mmu()
        .read_bytes_ro(Address::new(ram, 0x2000), &mut got)
        .unwrap();
    assert_eq!(got, 0xdead_beef_u32.to_le_bytes());

    // `detect_wx_oep`: unpacker writes 0xc3 (`ret`) at 0x2100 and jumps to it (breakpoint at 0x2100?
    // no, let `ret` return to sentinel 0x9000_0000 after executing the written 0xc3!).
    let unpacker: Vec<u8> = vec![
        0x48, 0xc7, 0xc7, 0x00, 0x21, 0x00, 0x00, // mov rdi, 0x2100
        0xc6, 0x07, 0xc3, // mov byte ptr [rdi], 0xc3
        0xff, 0xe7, // jmp rdi
    ];
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, 0x1100), &unpacker, true)
        .unwrap();
    emu.set_pc(Address::new(ram, 0x1100));
    emu.add_breakpoint(Address::new(ram, 0x9000_0000));
    emu.mmu_mut()
        .write_bytes_raw(
            Address::new(ram, 0x70ff8),
            &0x9000_0000_u64.to_le_bytes(),
            true,
        )
        .unwrap();
    emu.set_reg("RSP", 0x70ff8).unwrap();
    let (cands, _exit, _insns) = detect_wx_oep(&mut emu, &WxOepConfig::default());
    assert!(
        cands
            .iter()
            .any(|c| c.entry == Address::new(ram, 0x2100)
                && c.reason == WxOepReason::WrittenThenExec),
        "expected OEP at 0x2100, got {cands:?}"
    );
}

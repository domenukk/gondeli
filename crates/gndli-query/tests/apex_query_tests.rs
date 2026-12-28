//! Integration tests for `SARIF 2.1.0`, `G30` `SourceMount`, `deobf`, `FleetQuery`, and
//! `FastMap`-backed `GNDQL` determinism.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    AddrRange, Address, AddressSpaceId, BlockId, DEFAULT_RAM_SPACE, FieldDef, RevisionId,
    SourceCopyleftKind, SourceRole, TypeDef, TypeStore,
};
use gndli_ir::{
    BinaryOp, CallTarget, EffectOp, MemVer, MidBlock, MidFunc, PureExpr, SlotId, Terminator,
    ValueInfo, ValueOrigin,
};
use gndli_query::{
    AlignmentStatus, ApiHashAlgo, Atom, COMMON_API_NAMES, FactStore, Finding, FindingFidelity,
    FleetQuery, LayoutDrift, LayoutDriftChecker, MAX_SOURCE_BYTES, MacroCatalog, QueryBudget,
    SARIF_SCHEMA_URL, SARIF_VERSION, SarifOptions, SarifRegion, Severity, SourceAuditInput,
    SourceAuditKind, SourceCheckHint, SourceFieldLayout, SourceMountEntry, SourceMountError,
    SourceMountRegistry, SourceScope, SourceSpan, SourceSpanChain, SourceSpanIndex,
    SourceStructLayout, SourceToBinaryAligner, StubBlock, audit_source_vs_binary,
    classify_source_line, cluster_contiguous_stubs, cluster_mid_stubs, eval_program,
    findings_to_sarif, findings_to_sarif_with_options, fleet_cwe_suite, fleet_query, hash_api_name,
    parse_file_line_selector, parse_program, parse_struct_field_selector, resolve_api_hash,
    run_query, scan_func_api_hashes, structuring_score,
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

fn make_block(id: u64, start: u64, end: u64, term: Terminator) -> MidBlock {
    MidBlock {
        id: BlockId(id),
        phis: Vec::new(),
        mem_phi: None,
        effects: Vec::new(),
        term,
        origin_range: AddrRange::new(DEFAULT_RAM_SPACE, start, end).expect("range"),
        is_internal: false,
    }
}

fn span(file: &str, line: u32, role: SourceRole, unverified: bool) -> SourceSpan {
    SourceSpan {
        file: file.to_string(),
        line,
        col: 1,
        role,
        unverified_source: unverified,
    }
}

#[test]
fn sarif_export_schema_rules_and_options() {
    let empty = findings_to_sarif("0.1.0-dev", "bin/empty.elf", &[]);
    assert_eq!(empty["$schema"], SARIF_SCHEMA_URL);
    assert_eq!(empty["version"], SARIF_VERSION);
    assert_eq!(empty["runs"][0]["tool"]["driver"]["name"], "gondeli");
    assert_eq!(empty["runs"][0]["tool"]["driver"]["version"], "0.1.0-dev");
    assert_eq!(
        empty["runs"][0]["tool"]["driver"]["rules"]
            .as_array()
            .expect("rules")
            .len(),
        0
    );
    assert_eq!(
        empty["runs"][0]["results"]
            .as_array()
            .expect("results")
            .len(),
        0
    );

    let findings = vec![
        Finding {
            id: "CWE-121-aaaaaaaaaaaa".to_string(),
            rule_id: "CWE-121".to_string(),
            cwe: Some("CWE-121".to_string()),
            title: "Stack-based Buffer Overflow".to_string(),
            severity: Severity::High,
            fidelity: FindingFidelity::F3,
            func_addr: addr(0x401000),
            site_addr: addr(0x401020),
            message: "strcpy overflow".to_string(),
            evidence: vec!["gndql:CWE-121:strcpy".to_string()],
        },
        Finding {
            id: "G30/DeadZeroize-bbbbbbbbbbbb".to_string(),
            rule_id: "G30/DeadZeroize".to_string(),
            cwe: Some("CWE-14".to_string()),
            title: "Potential Dead-Store-Eliminated Buffer Zeroization".to_string(),
            severity: Severity::Medium,
            fidelity: FindingFidelity::F0,
            func_addr: addr(0xffff_8000_0000_1000),
            site_addr: addr(0xffff_8000_0000_1080),
            message: "memset eliminated".to_string(),
            evidence: vec!["source:key.c:42".to_string()],
        },
        Finding {
            id: "CWE-121-cccccccccccc".to_string(),
            rule_id: "CWE-121".to_string(),
            cwe: Some("CWE-121".to_string()),
            title: "Stack-based Buffer Overflow".to_string(),
            severity: Severity::Low,
            fidelity: FindingFidelity::F1,
            func_addr: addr(0x401100),
            site_addr: addr(0x401110),
            message: "second hit".to_string(),
            evidence: Vec::new(),
        },
    ];

    let mut witnesses = BTreeMap::new();
    witnesses.insert(
        "CWE-121-aaaaaaaaaaaa".to_string(),
        serde_json::json!({ "argv1": "AAAA..." }),
    );
    let mut regions = BTreeMap::new();
    regions.insert(
        "G30/DeadZeroize-bbbbbbbbbbbb".to_string(),
        (
            "src/key.c".to_string(),
            SarifRegion {
                start_line: 42,
                start_column: Some(5),
                end_line: Some(42),
                end_column: Some(30),
                snippet: Some("memset(key, 0, 32);".to_string()),
            },
        ),
    );
    let opts = SarifOptions {
        witnesses: Some(&witnesses),
        regions: Some(&regions),
    };
    let doc = findings_to_sarif_with_options("0.2.0", "file:///app.elf", &findings, &opts);
    let doc2 = findings_to_sarif_with_options("0.2.0", "file:///app.elf", &findings, &opts);
    assert_eq!(doc, doc2);

    let rules = doc["runs"][0]["tool"]["driver"]["rules"]
        .as_array()
        .expect("rules");
    assert_eq!(rules.len(), 2);
    assert_eq!(rules[0]["id"], "CWE-121");
    assert!(rules[0]["fullDescription"]["text"].is_string());
    assert_eq!(rules[1]["id"], "G30/DeadZeroize");

    let results = doc["runs"][0]["results"].as_array().expect("results");
    assert_eq!(results.len(), 3);
    for r in results {
        let rid = r["ruleId"].as_str().expect("ruleId");
        let ridx = r["ruleIndex"].as_u64().expect("ruleIndex") as usize;
        assert_eq!(rules[ridx]["id"], rid);
        assert!(r["properties"]["fidelity"].is_string());
        assert!(r["properties"].get("witness").is_some());
    }
    assert_eq!(results[0]["level"], "error");
    assert_eq!(results[0]["properties"]["fidelity"], "F3");
    assert_eq!(results[0]["properties"]["cwe"], "CWE-121");
    assert_eq!(results[0]["properties"]["witness"]["argv1"], "AAAA...");
    assert_eq!(
        results[0]["locations"][0]["physicalLocation"]["address"]["absoluteAddress"],
        0x401020
    );

    assert_eq!(results[1]["level"], "warning");
    assert_eq!(results[1]["properties"]["fidelity"], "F0");
    assert_eq!(
        results[1]["locations"][0]["physicalLocation"]["address"]["absoluteAddress"],
        -1
    );
    assert_eq!(
        results[1]["locations"][0]["physicalLocation"]["address"]["properties"]["addressHex"],
        "0xffff800000001080"
    );
    assert_eq!(
        results[1]["locations"][0]["physicalLocation"]["region"]["startLine"],
        42
    );
    assert_eq!(results[2]["level"], "note");
    assert!(results[2]["properties"]["witness"].is_null());

    // SARIF 2.1.0 §3.30.7: clamp endLine >= startLine and same-line endColumn >= startColumn.
    let bad_reg = BTreeMap::from([(
        "CWE-121-aaaaaaaaaaaa".to_string(),
        (
            "a.c".to_string(),
            SarifRegion {
                start_line: 10,
                start_column: Some(8),
                end_line: Some(5),
                end_column: Some(2),
                snippet: None,
            },
        ),
    )]);
    let clamped = findings_to_sarif_with_options(
        "0.2.0",
        "file:///app.elf",
        &findings[..1],
        &SarifOptions {
            witnesses: None,
            regions: Some(&bad_reg),
        },
    );
    let rj = &clamped["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"];
    assert_eq!(
        (&rj["startLine"], &rj["endLine"], &rj["endColumn"]),
        (&10.into(), &10.into(), &8.into())
    );
}

#[test]
fn source_mount_traversal_and_role_exclusion() {
    let mut reg = SourceMountRegistry::new();
    assert_eq!(reg.scope(), SourceScope::Binary);
    assert!(!reg.scope().includes_source());
    assert!(reg.scope().includes_binary());

    // Reject invalid IDs (empty, whitespace, NUL), roots, and escaping remaps.
    for bad_id in ["", "  ", "has space", "a\tb", "bad\0id"] {
        assert_eq!(
            reg.mount(SourceMountEntry {
                id: bad_id.to_string(),
                root_label: "/opt/proj".to_string(),
                role: SourceRole::FirstParty,
                license: SourceCopyleftKind::Permissive,
                path_remap: Vec::new(),
            }),
            Err(SourceMountError::EmptyMountId),
        );
    }
    for bad_root in [
        "",
        "/",
        "/opt/../etc",
        "proj\0x",
        "//server/share",
        "C:/src",
    ] {
        assert!(
            matches!(
                reg.mount(SourceMountEntry {
                    id: "bad".to_string(),
                    root_label: bad_root.to_string(),
                    role: SourceRole::FirstParty,
                    license: SourceCopyleftKind::Permissive,
                    path_remap: Vec::new(),
                }),
                Err(SourceMountError::InvalidRoot(_))
            ),
            "expected InvalidRoot for {bad_root:?}"
        );
    }
    for (from, to) in [
        ("/build", "/etc"),
        ("/build", "../outside"),
        ("/build", "a\0b"),
        ("/build/../x", "sub"),
        ("/build", "/opt/proj_evil"),
    ] {
        assert!(
            matches!(
                reg.mount(SourceMountEntry {
                    id: "badremap".to_string(),
                    root_label: "/opt/proj".to_string(),
                    role: SourceRole::FirstParty,
                    license: SourceCopyleftKind::Permissive,
                    path_remap: vec![(from.to_string(), to.to_string())],
                }),
                Err(SourceMountError::InvalidRemap { .. })
            ),
            "expected InvalidRemap for ({from:?}, {to:?})"
        );
    }

    reg.mount(SourceMountEntry {
        id: "main".to_string(),
        root_label: "/opt/proj/".to_string(),
        role: SourceRole::FirstParty,
        license: SourceCopyleftKind::Permissive,
        path_remap: vec![
            ("/build".to_string(), String::new()),
            ("/build/vendor".to_string(), "third_party".to_string()),
        ],
    })
    .expect("mount main");
    reg.mount(SourceMountEntry {
        id: "leaked".to_string(),
        root_label: "/opt/leak".to_string(),
        role: SourceRole::Leak,
        license: SourceCopyleftKind::Proprietary,
        path_remap: Vec::new(),
    })
    .expect("mount leaked");

    assert_eq!(
        reg.resolve_path("main", "src/./core.c").expect("ok"),
        "/opt/proj/src/core.c"
    );
    assert_eq!(
        reg.resolve_path("main", "/build/src/core.c").expect("ok"),
        "/opt/proj/src/core.c"
    );
    assert_eq!(
        reg.resolve_path("main", "/build/vendor/lib.c").expect("ok"),
        "/opt/proj/third_party/lib.c"
    );
    assert_eq!(
        reg.resolve_path("main", "/opt/proj/inc/a.h").expect("ok"),
        "/opt/proj/inc/a.h"
    );

    for bad_path in [
        "",
        "..",
        "../../etc/passwd",
        "src/../../etc/passwd",
        "src/a/../b.c",
        "..\\..\\etc\\passwd",
        "src/file\0.c",
        "/etc/passwd",
        "/opt/proj_evil/secret.c",
        "/build/../../etc/passwd",
        "//host/share/x.c",
        "C:\\Windows\\win.ini",
    ] {
        assert!(
            matches!(
                reg.resolve_path("main", bad_path),
                Err(SourceMountError::PathTraversal { .. })
            ),
            "expected PathTraversal for {bad_path:?}"
        );
    }

    assert_eq!(reg.entries().len(), 2);
    reg.exclude_role(SourceRole::Leak);
    assert_eq!(reg.entries().len(), 1);
    assert_eq!(reg.entries()[0].id, "main");
    assert!(reg.get("leaked").is_none());
    assert!(matches!(
        reg.resolve_path("leaked", "secret.c"),
        Err(SourceMountError::MountNotFound(_))
    ));

    let removed = reg.unmount("main").expect("unmount");
    assert_eq!(removed.id, "main");
    assert!(reg.get("main").is_none());
    assert_eq!(reg.total_len(), 1);

    // Deserializing a crafted registry with traversal or mismatched key is rejected.
    let bad_json = serde_json::json!({
        "mounts": {
            "x": {
                "id": "x",
                "root_label": "/opt/../etc",
                "role": "FirstParty",
                "license": "Permissive",
                "path_remap": []
            }
        }
    });
    assert!(serde_json::from_value::<SourceMountRegistry>(bad_json).is_err());
    let mismatch_json = serde_json::json!({
        "mounts": {
            "k1": {
                "id": "k2",
                "root_label": "/opt/proj",
                "role": "FirstParty",
                "license": "Permissive",
                "path_remap": []
            }
        }
    });
    assert!(serde_json::from_value::<SourceMountRegistry>(mismatch_json).is_err());
}

#[test]
fn span_index_macro_catalog_and_layout_drift() {
    let mut idx = SourceSpanIndex::new();
    idx.insert(SourceSpanChain {
        pc: addr(0x1000),
        frames: vec![
            span("inline.h", 10, SourceRole::FirstParty, false),
            span("caller.c", 50, SourceRole::FirstParty, false),
        ],
        spelling_span: Some(span("defs.h", 3, SourceRole::FirstParty, false)),
        expansion_span: Some(span("caller.c", 50, SourceRole::FirstParty, false)),
        icf_group: Some(7),
    });
    idx.insert(SourceSpanChain {
        pc: addr(0x1004),
        frames: vec![span("inline.h", 10, SourceRole::Leak, false)],
        spelling_span: None,
        expansion_span: None,
        icf_group: Some(7),
    });

    assert_eq!(
        idx.pcs_for_file_line("inline.h", 10),
        vec![addr(0x1000), addr(0x1004)]
    );
    assert_eq!(idx.pcs_for_file_line("defs.h", 3), vec![addr(0x1000)]);
    assert_eq!(idx.pcs_in_icf_group(7), vec![addr(0x1000), addr(0x1004)]);
    assert_eq!(idx.select_pcs("@caller.c:50"), Some(vec![addr(0x1000)]));
    assert_eq!(parse_file_line_selector("../etc/passwd:1"), None);
    assert_eq!(parse_file_line_selector("foo.c:0"), None);
    assert_eq!(
        parse_struct_field_selector("@Packet.len"),
        Some(("Packet", "len"))
    );
    assert_eq!(parse_struct_field_selector("bad-name.len"), None);

    let mut excluded = BTreeSet::new();
    excluded.insert(SourceRole::Leak);
    assert_eq!(
        idx.pcs_for_file_line_filtered("inline.h", 10, &excluded),
        vec![addr(0x1000)]
    );
    assert!(
        idx.spans_for_pc_filtered(addr(0x1004), &excluded)
            .is_empty()
    );
    assert_eq!(
        idx.pcs_in_icf_group_filtered(7, &excluded),
        vec![addr(0x1000)]
    );
    assert_eq!(
        idx.select_pcs_filtered("@inline.h:10", &excluded),
        Some(vec![addr(0x1000)])
    );

    let aligned_ok =
        SourceToBinaryAligner::align_function(addr(0x1000), "caller.c", 50, false, &idx, &excluded);
    assert_eq!(aligned_ok.status, AlignmentStatus::VerifiedExact);
    let aligned_unverified =
        SourceToBinaryAligner::align_function(addr(0x1000), "caller.c", 50, true, &idx, &excluded);
    assert_eq!(aligned_unverified.status, AlignmentStatus::Inconclusive);
    let aligned_leak =
        SourceToBinaryAligner::align_function(addr(0x1004), "inline.h", 10, false, &idx, &excluded);
    assert_eq!(aligned_leak.status, AlignmentStatus::Inconclusive);

    // MacroCatalog scanning & MAX_SOURCE_BYTES guard.
    let mut macros = MacroCatalog::new();
    let header = "\
#define BUF_SZ 64 // trailing comment
#define ADD(a, b) \\
    ((a) + (b))
#define WRAPPED (1 + 2)
#define GREET \"caf\u{00e9}\"
/*
#define IGNORED_IN_COMMENT 999
*/
#ifdef CONFIG_TLS
#ifndef NDEBUG
#if defined(FEAT_A) && !defined FEAT_B
#elif defined(FEAT_C)
#endif
#endif
#endif
";
    let count = macros
        .scan_str("cfg.h", SourceRole::FirstParty, header)
        .expect("scan");
    assert_eq!(count, 4);
    assert_eq!(macros.get("BUF_SZ")[0].value, "64");
    assert_eq!(macros.get("BUF_SZ")[0].params, None);
    assert_eq!(
        macros.get("ADD")[0].params,
        Some(vec!["a".to_string(), "b".to_string()])
    );
    assert!(macros.get("ADD")[0].value.contains("((a) + (b))"));
    assert_eq!(macros.get("WRAPPED")[0].params, None);
    assert_eq!(macros.get("WRAPPED")[0].value, "(1 + 2)");
    assert_eq!(macros.get("GREET")[0].value, "\"caf\u{00e9}\"");
    assert!(macros.get("IGNORED_IN_COMMENT").is_empty());
    for flag in ["CONFIG_TLS", "NDEBUG", "FEAT_A", "FEAT_B", "FEAT_C"] {
        assert!(macros.config_flags().contains(flag), "missing flag {flag}");
    }

    macros
        .scan_str(
            "leak.h",
            SourceRole::Leak,
            "#define SECRET_K 1\n#ifdef LEAK_ONLY_FLAG\n#endif\n#ifdef CONFIG_TLS\n#endif\n",
        )
        .expect("scan leak");
    assert!(macros.get_filtered("SECRET_K", &excluded).is_empty());
    assert!(!macros.defines_filtered(&excluded).contains_key("SECRET_K"));
    assert!(macros.defines_filtered(&excluded).contains_key("BUF_SZ"));
    let vis_flags = macros.config_flags_filtered(&excluded);
    assert!(!vis_flags.contains("LEAK_ONLY_FLAG") && vis_flags.contains("CONFIG_TLS"));

    let huge = "a".repeat(MAX_SOURCE_BYTES + 1);
    assert!(matches!(
        macros.scan_str("huge.h", SourceRole::FirstParty, &huge),
        Err(SourceMountError::SourceTooLarge { .. })
    ));

    // LayoutDriftChecker exact, drifted, missing, and unverified fail-closed.
    let mut types = TypeStore::new();
    let u32_ty = types
        .intern(TypeDef::Int {
            bits: 32,
            signed: false,
        })
        .expect("u32");
    let pkt_id = types.declare_struct("Packet");
    types
        .define_struct(
            pkt_id,
            vec![
                FieldDef {
                    name: "tag".to_string(),
                    offset: 0,
                    ty: u32_ty,
                },
                FieldDef {
                    name: "len".to_string(),
                    offset: 8,
                    ty: u32_ty,
                },
            ],
            12,
            4,
            false,
        )
        .expect("define Packet");
    types
        .intern(TypeDef::Typedef {
            name: "packet_t".to_string(),
            target: pkt_id,
        })
        .expect("typedef");

    assert_eq!(
        LayoutDriftChecker::check_field("packet_t", "len", 8, &types),
        LayoutDrift::VerifiedExact
    );
    assert_eq!(
        LayoutDriftChecker::check_field("Packet", "len", 4, &types),
        LayoutDrift::Drifted {
            field: "len".to_string(),
            source_off: 4,
            binary_off: 8,
        }
    );
    assert_eq!(
        LayoutDriftChecker::check_field("Packet", "missing", 0, &types),
        LayoutDrift::Missing
    );
    let (_, fd) = LayoutDriftChecker::lookup_struct_field("@Packet.len", &types).expect("lookup");
    assert_eq!(fd.offset, 8);

    let unverified_report = LayoutDriftChecker::check_struct(
        &SourceStructLayout {
            name: "Packet".to_string(),
            fields: vec![SourceFieldLayout {
                name: "tag".to_string(),
                offset: 0,
                size: Some(4),
            }],
            size: Some(12),
            unverified_source: true,
        },
        &types,
    );
    assert_eq!(unverified_report.status, AlignmentStatus::Inconclusive);

    let sz_drift = LayoutDriftChecker::check_struct(
        &SourceStructLayout {
            name: "Packet".to_string(),
            fields: vec![SourceFieldLayout {
                name: "tag".to_string(),
                offset: 0,
                size: Some(8),
            }],
            size: Some(999),
            unverified_source: false,
        },
        &types,
    );
    assert_eq!(sz_drift.status, AlignmentStatus::Drifted);
    assert!(sz_drift.drifts.contains(&LayoutDrift::Drifted {
        field: "tag.<sizeof>".into(),
        source_off: 8,
        binary_off: 4
    }));
    assert!(sz_drift.drifts.contains(&LayoutDrift::Drifted {
        field: "<sizeof>".into(),
        source_off: 999,
        binary_off: 12
    }));
}

#[test]
fn audit_ub_elision_dead_zeroize_and_constant_time() {
    let mut reg = SourceMountRegistry::new();
    reg.exclude_role(SourceRole::Leak);

    // 1. UB-elision: unguarded deref vs guarded deref.
    let mut unguarded = empty_mid("deref_raw", 0x2000);
    let p_val = unguarded.alloc_value(ValueInfo::new(64, ValueOrigin::Param(0)));
    unguarded.params.push(p_val);
    let out_val = unguarded.alloc_value(ValueInfo::new(32, ValueOrigin::Synthetic));
    let p_expr = unguarded.value_expr(p_val);
    let load_eid = unguarded.alloc_effect(
        EffectOp::Load {
            dst: out_val,
            space: DEFAULT_RAM_SPACE,
            addr: p_expr,
            size: 4,
            mem: MemVer(0),
            volatile: false,
        },
        Some(addr(0x2004)),
    );
    let mut b0 = make_block(0, 0x2000, 0x2010, Terminator::Return(Vec::new()));
    b0.effects.push(load_eid);
    unguarded.blocks.insert(BlockId(0), b0);

    let ub_input = SourceAuditInput {
        checks: vec![SourceCheckHint {
            pc: addr(0x2004),
            span: span("foo.c", 12, SourceRole::FirstParty, false),
            source_line: "if (ptr == NULL) return -1;".to_string(),
            kind: SourceAuditKind::UbElision,
        }],
        secret_params: Vec::new(),
        callee_names: BTreeMap::new(),
    };
    assert_eq!(
        classify_source_line("if (ptr == NULL) return -1;"),
        Some(SourceAuditKind::UbElision)
    );
    assert_eq!(
        classify_source_line("memset(key, 0, sizeof(key));"),
        Some(SourceAuditKind::DeadZeroize)
    );
    // Default Binary scope hides source audits.
    assert!(audit_source_vs_binary(&unguarded, &ub_input, &reg).is_empty());

    reg.set_scope(SourceScope::Both);
    let ub_hits = audit_source_vs_binary(&unguarded, &ub_input, &reg);
    assert_eq!(ub_hits.len(), 1);
    assert_eq!(ub_hits[0].rule_id, "G30/UbElision");
    assert_eq!(ub_hits[0].fidelity, FindingFidelity::F1);

    // Guarded version with dominating Branch in entry block -> clean.
    let mut guarded = empty_mid("deref_checked", 0x2100);
    let gp = guarded.alloc_value(ValueInfo::new(64, ValueOrigin::Param(0)));
    let gout = guarded.alloc_value(ValueInfo::new(32, ValueOrigin::Synthetic));
    let gp_expr = guarded.value_expr(gp);
    let zero = guarded.const_expr(64, 0);
    let cond = guarded.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Ne,
        bits: 1,
        lhs: gp_expr,
        rhs: zero,
    });
    let gload = guarded.alloc_effect(
        EffectOp::Load {
            dst: gout,
            space: DEFAULT_RAM_SPACE,
            addr: gp_expr,
            size: 4,
            mem: MemVer(0),
            volatile: false,
        },
        Some(addr(0x2114)),
    );
    guarded.blocks.insert(
        BlockId(0),
        make_block(
            0,
            0x2100,
            0x2110,
            Terminator::Branch {
                cond,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
        ),
    );
    let mut gb1 = make_block(1, 0x2110, 0x2120, Terminator::Return(Vec::new()));
    gb1.effects.push(gload);
    guarded.blocks.insert(BlockId(1), gb1);
    guarded.blocks.insert(
        BlockId(2),
        make_block(2, 0x2120, 0x2128, Terminator::Return(Vec::new())),
    );
    let ub_clean_input = SourceAuditInput {
        checks: vec![SourceCheckHint {
            pc: addr(0x2114),
            span: span("foo.c", 12, SourceRole::FirstParty, false),
            source_line: "if (ptr != NULL)".to_string(),
            kind: SourceAuditKind::UbElision,
        }],
        secret_params: Vec::new(),
        callee_names: BTreeMap::new(),
    };
    assert!(audit_source_vs_binary(&guarded, &ub_clean_input, &reg).is_empty());

    // 2. DeadZeroize: eliminated vs preserved explicit_bzero / zero store.
    let mut dse_mid = empty_mid("clear_dse", 0x3000);
    let nop = dse_mid.alloc_effect(EffectOp::Nop, Some(addr(0x3008)));
    let mut db0 = make_block(0, 0x3000, 0x3010, Terminator::Return(Vec::new()));
    db0.effects.push(nop);
    dse_mid.blocks.insert(BlockId(0), db0);
    let dse_input = SourceAuditInput {
        checks: vec![SourceCheckHint {
            pc: addr(0x3008),
            span: span("key.c", 20, SourceRole::FirstParty, true),
            source_line: "memset(buf, 0, 32);".to_string(),
            kind: SourceAuditKind::DeadZeroize,
        }],
        secret_params: Vec::new(),
        callee_names: BTreeMap::new(),
    };
    let dse_hits = audit_source_vs_binary(&dse_mid, &dse_input, &reg);
    assert_eq!(dse_hits.len(), 1);
    assert_eq!(dse_hits[0].rule_id, "G30/DeadZeroize");
    assert_eq!(dse_hits[0].fidelity, FindingFidelity::F0);

    let mut kept_mid = empty_mid("clear_kept", 0x3100);
    let buf_e = kept_mid.const_expr(64, 0x7000);
    let z_e = kept_mid.const_expr(32, 0);
    let len_e = kept_mid.const_expr(64, 32);
    let call_eid = kept_mid.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x9000)),
            args: vec![buf_e, z_e, len_e],
            rets: Vec::new(),
            in_mem: MemVer(0),
            out_mem: MemVer(1),
        },
        Some(addr(0x3108)),
    );
    let mut kb0 = make_block(0, 0x3100, 0x3110, Terminator::Return(Vec::new()));
    kb0.effects.push(call_eid);
    kept_mid.blocks.insert(BlockId(0), kb0);
    let mut callees = BTreeMap::new();
    callees.insert(addr(0x9000), "memset".to_string());
    let kept_input = SourceAuditInput {
        checks: vec![SourceCheckHint {
            pc: addr(0x3108),
            span: span("key.c", 20, SourceRole::FirstParty, false),
            source_line: "memset(buf, 0, 32);".to_string(),
            kind: SourceAuditKind::DeadZeroize,
        }],
        secret_params: Vec::new(),
        callee_names: callees,
    };
    assert!(audit_source_vs_binary(&kept_mid, &kept_input, &reg).is_empty());

    // 3. NonConstantTime: secret -> slot -> branch & memory addr vs clean bitwise select.
    let mut leaky = empty_mid("ct_bad", 0x4000);
    let sec = leaky.alloc_value(ValueInfo::new(64, ValueOrigin::Param(0)));
    leaky.params.push(sec);
    let reloaded = leaky.alloc_value(ValueInfo::new(64, ValueOrigin::Synthetic));
    let tmp = leaky.alloc_value(ValueInfo::new(64, ValueOrigin::Synthetic));
    let sec_e = leaky.value_expr(sec);
    let st_slot = leaky.alloc_effect(
        EffectOp::StoreSlot {
            slot: SlotId(0),
            offset: 0,
            size: 8,
            val: sec_e,
        },
        Some(addr(0x4000)),
    );
    let ld_slot = leaky.alloc_effect(
        EffectOp::LoadSlot {
            dst: reloaded,
            slot: SlotId(0),
            offset: 0,
            size: 8,
        },
        Some(addr(0x4004)),
    );
    let rel_e = leaky.value_expr(reloaded);
    let base_e = leaky.const_expr(64, 0x8000);
    let idx_addr = leaky.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Add,
        bits: 64,
        lhs: base_e,
        rhs: rel_e,
    });
    let ld_tab = leaky.alloc_effect(
        EffectOp::Load {
            dst: tmp,
            space: DEFAULT_RAM_SPACE,
            addr: idx_addr,
            size: 1,
            mem: MemVer(0),
            volatile: false,
        },
        Some(addr(0x4008)),
    );
    let mut lb0 = make_block(
        0,
        0x4000,
        0x4010,
        Terminator::Branch {
            cond: rel_e,
            then_bb: BlockId(1),
            else_bb: BlockId(2),
        },
    );
    lb0.effects.extend([st_slot, ld_slot, ld_tab]);
    leaky.blocks.insert(BlockId(0), lb0);
    leaky.blocks.insert(
        BlockId(1),
        make_block(1, 0x4010, 0x4014, Terminator::Return(Vec::new())),
    );
    leaky.blocks.insert(
        BlockId(2),
        make_block(2, 0x4014, 0x4018, Terminator::Return(Vec::new())),
    );

    let ct_input = SourceAuditInput {
        checks: Vec::new(),
        secret_params: vec![(0, span("aes.c", 5, SourceRole::FirstParty, false))],
        callee_names: BTreeMap::new(),
    };
    let ct_hits = audit_source_vs_binary(&leaky, &ct_input, &reg);
    assert_eq!(ct_hits.len(), 2);
    assert!(ct_hits.iter().all(|f| f.rule_id == "G30/NonConstantTime"));

    // Leak-role secret annotation is suppressed.
    let leak_ct = SourceAuditInput {
        checks: Vec::new(),
        secret_params: vec![(0, span("leak.c", 5, SourceRole::Leak, false))],
        callee_names: BTreeMap::new(),
    };
    assert!(audit_source_vs_binary(&leaky, &leak_ct, &reg).is_empty());

    // Storing secret value into a public constant address is NOT a secret-dependent address.
    let mut clean_ct = empty_mid("ct_ok", 0x4100);
    let csec = clean_ct.alloc_value(ValueInfo::new(64, ValueOrigin::Param(0)));
    clean_ct.params.push(csec);
    let csec_e = clean_ct.value_expr(csec);
    let pub_addr = clean_ct.const_expr(64, 0x8000);
    let st_pub = clean_ct.alloc_effect(
        EffectOp::Store {
            out_mem: MemVer(1),
            in_mem: MemVer(0),
            space: DEFAULT_RAM_SPACE,
            addr: pub_addr,
            val: csec_e,
            size: 8,
            volatile: false,
        },
        Some(addr(0x4100)),
    );
    let mut cb0 = make_block(0, 0x4100, 0x4108, Terminator::Return(Vec::new()));
    cb0.effects.push(st_pub);
    clean_ct.blocks.insert(BlockId(0), cb0);
    assert!(audit_source_vs_binary(&clean_ct, &ct_input, &reg).is_empty());
}

#[test]
fn deobf_api_hashes_structuring_score_and_stub_clusters() {
    assert!(COMMON_API_NAMES.len() >= 150);
    let mut unique = BTreeSet::new();
    for pair in COMMON_API_NAMES.windows(2) {
        assert!(pair[0] < pair[1], "table not strictly sorted: {pair:?}");
    }
    for &name in COMMON_API_NAMES {
        assert!(unique.insert(name), "duplicate api name: {name}");
        for algo in ApiHashAlgo::ALL {
            let h = hash_api_name(algo, name);
            assert_ne!(h, 0);
            assert_ne!(h, u32::MAX);
        }
    }

    // Independent reference vectors verified in Python.
    let vectors = [
        ("printf", 0xd5a7_3c1e, 0x156b_2bb8, 0xe76f_b4aa, 0xfab3_7686),
        ("malloc", 0x5b7e_2b9a, 0x0d39_ad3d, 0x558c_274d, 0x4a7b_33ee),
        (
            "LoadLibraryA",
            0xec0e_4e8e,
            0x5fbf_f0fb,
            0x53b2_070f,
            0x808f_342f,
        ),
        (
            "GetProcAddress",
            0x7c0d_fcaa,
            0xcf31_bb1f,
            0xf8f4_5725,
            0x261c_88ed,
        ),
        (
            "VirtualAlloc",
            0x91af_ca54,
            0x382c_0f97,
            0x0328_5501,
            0xc17e_7ebd,
        ),
        ("system", 0x692f_ada7, 0x1cee_e48a, 0x491e_0a9c, 0x7cea_9974),
        ("", 0x0000_0000, 0x0000_1505, 0x811c_9dc5, 0x0000_0000),
    ];
    for (name, ror, djb, fnv, mm3) in vectors {
        assert_eq!(hash_api_name(ApiHashAlgo::Ror13, name), ror, "ror13 {name}");
        assert_eq!(hash_api_name(ApiHashAlgo::Djb2, name), djb, "djb2 {name}");
        assert_eq!(
            hash_api_name(ApiHashAlgo::Fnv1a32, name),
            fnv,
            "fnv1a {name}"
        );
        assert_eq!(
            hash_api_name(ApiHashAlgo::Murmur3_32, name),
            mm3,
            "mm3 {name}"
        );
        if !name.is_empty() {
            assert!(resolve_api_hash(ApiHashAlgo::Ror13, ror).contains(&name));
            assert!(resolve_api_hash(ApiHashAlgo::Djb2, djb).contains(&name));
            assert!(resolve_api_hash(ApiHashAlgo::Fnv1a32, fnv).contains(&name));
            assert!(resolve_api_hash(ApiHashAlgo::Murmur3_32, mm3).contains(&name));
        }
    }
    assert!(resolve_api_hash(ApiHashAlgo::Ror13, 0x1337_babe).is_empty());

    // Scan MidFunc with 32-bit, zero-extended 64-bit, and sign-extended 64-bit constants.
    let mut mid = empty_mid("resolve", 0x5000);
    let e_gpa = mid.const_expr(32, 0x7c0d_fcaa);
    let e_va = mid.const_expr(64, 0xffff_ffff_91af_ca54);
    let e_zero = mid.const_expr(32, 0);
    let dst = mid.alloc_value(ValueInfo::new(32, ValueOrigin::Synthetic));
    let call_id = mid.alloc_effect(
        EffectOp::Call {
            target: CallTarget::Direct(addr(0x6000)),
            args: vec![e_gpa, e_va, e_zero],
            rets: vec![dst],
            in_mem: MemVer(0),
            out_mem: MemVer(1),
        },
        Some(addr(0x5010)),
    );
    let mut b0 = make_block(0, 0x5000, 0x5020, Terminator::Return(Vec::new()));
    b0.effects.push(call_id);
    mid.blocks.insert(BlockId(0), b0);
    let hits = scan_func_api_hashes(&mid);
    assert!(hits.iter().any(|h| h.algo == ApiHashAlgo::Ror13
        && h.candidates.iter().any(|c| c == "GetProcAddress")
        && h.site == Some(addr(0x5010))));
    assert!(hits.iter().any(|h| h.algo == ApiHashAlgo::Ror13
        && h.candidates.iter().any(|c| c == "VirtualAlloc")
        && h.site == Some(addr(0x5010))));

    assert!((structuring_score(2, 1, 3, 0, 0) - 6.0).abs() < 1e-12);
    assert!((structuring_score(2, 1, 3, 1, 1) - 2.0).abs() < 1e-12);
    assert!((structuring_score(0, 0, 0, 0, 0) - 0.0).abs() < 1e-12);
    assert!(structuring_score(usize::MAX, usize::MAX, 0, usize::MAX, 0).is_finite());

    let stubs = vec![
        StubBlock {
            range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 8).expect("r"),
            is_non_returning: false,
            is_indirect_tail: true,
        },
        StubBlock {
            range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1010, 8).expect("r"),
            is_non_returning: true,
            is_indirect_tail: false,
        },
        StubBlock {
            range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1018, 8).expect("r"),
            is_non_returning: false,
            is_indirect_tail: false,
        },
        StubBlock {
            range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2000, 8).expect("r"),
            is_non_returning: true,
            is_indirect_tail: false,
        },
    ];
    let clusters = cluster_contiguous_stubs(&stubs, 16, 2);
    assert_eq!(clusters.len(), 1);
    assert_eq!(clusters[0].stub_count, 2);
    assert_eq!(clusters[0].range.start, 0x1000);
    assert_eq!(clusters[0].range.end, 0x1018);
    assert_eq!(clusters[0].total_bytes, 16);

    let mut stub_mid = empty_mid("obf", 0x7000);
    let tgt = stub_mid.const_expr(64, 0xdead);
    stub_mid.blocks.insert(
        BlockId(0),
        make_block(0, 0x7000, 0x7006, Terminator::Indirect(tgt)),
    );
    stub_mid.blocks.insert(
        BlockId(1),
        make_block(1, 0x7008, 0x700c, Terminator::Trap("ud2".to_string())),
    );
    assert_eq!(cluster_mid_stubs(&stub_mid, 8, 2).len(), 1);
}

#[test]
fn fleet_query_and_fastmap_determinism() {
    let mut s_a = FactStore::new(RevisionId::default());
    s_a.insert_fact(
        "segment",
        vec![
            Atom::Addr(addr(0x1000)),
            Atom::Addr(addr(0x2000)),
            Atom::Str("RWX".to_string()),
            Atom::Str(".rwx".to_string()),
        ],
    );
    let mut s_b = FactStore::new(RevisionId::default());
    s_b.insert_fact(
        "segment",
        vec![
            Atom::Addr(addr(0x1000)),
            Atom::Addr(addr(0x2000)),
            Atom::Str("R-X".to_string()),
            Atom::Str(".text".to_string()),
        ],
    );
    let mut s_c = FactStore::new(RevisionId::default());
    s_c.insert_fact(
        "call_norm",
        vec![
            Atom::Addr(addr(0x4000)),
            Atom::Addr(addr(0x4010)),
            Atom::Str("gets".to_string()),
        ],
    );

    let targets: Vec<(String, &FactStore)> = vec![
        ("z_bin".to_string(), &s_c),
        ("a_bin".to_string(), &s_a),
        ("m_bin".to_string(), &s_b),
    ];
    let budget = QueryBudget::default();
    let r1 = fleet_cwe_suite(&targets, &budget).expect("fleet cwe");
    let r2 = FleetQuery::new(budget)
        .run_cwe_suite(&targets)
        .expect("fleet cwe 2");
    assert_eq!(r1, r2);
    let keys: Vec<&str> = r1.keys().map(String::as_str).collect();
    assert_eq!(keys, vec!["a_bin", "m_bin", "z_bin"]);
    assert_eq!(r1["a_bin"].len(), 1);
    assert_eq!(r1["a_bin"][0].rule_id, "CWE-693/RWX");
    assert!(r1["m_bin"].is_empty());
    assert_eq!(r1["z_bin"].len(), 1);
    assert_eq!(r1["z_bin"][0].rule_id, "DangerousApi");

    let q_res = fleet_query(
        &targets,
        "select Start, Name from segment(Start, _, _, Name).",
        &budget,
    )
    .expect("fleet query");
    assert_eq!(q_res["a_bin"][0].rows.len(), 1);
    assert_eq!(q_res["z_bin"][0].rows.len(), 0);

    // Duplicate target label keeps the last slice entry deterministically.
    let dup_targets = vec![("dup".to_string(), &s_a), ("dup".to_string(), &s_b)];
    let dup_res = fleet_cwe_suite(&dup_targets, &budget).expect("dup");
    assert!(dup_res["dup"].is_empty());

    // Custom query as findings + deterministic JSON digest across sequential and parallel builds.
    let custom = FleetQuery::new(budget)
        .run_query_as_findings(
            &targets,
            "Custom/Rwx",
            "RWX segment",
            Severity::Medium,
            "select S, S, N from segment(S, _, \"RWX\", N).",
        )
        .expect("custom");
    assert_eq!(custom["a_bin"].len(), 1);
    assert_eq!(custom["m_bin"].len(), 0);
    assert_eq!(
        FleetQuery::is_parallel_enabled(),
        cfg!(feature = "parallel")
    );
    let json_bytes = serde_json::to_vec(&r1).expect("json");
    let expected_json = serde_json::to_vec(&r2).expect("json2");
    assert_eq!(json_bytes, expected_json);

    // FastMap-backed Datalog stays deterministic for recursion, aggregation, and queries.
    let src = r#"
        edge(1, 2). edge(2, 3). edge(3, 4). edge(1, 4). edge(4, 2).
        rule reach(X, Y) :- edge(X, Y).
        rule reach(X, Z) :- reach(X, Y), edge(Y, Z).
        rule deg(X, count()) :- edge(X, _).
        rule hi(X, max(Y)) :- edge(X, Y).
        select X, Y from reach(X, Y).
        select X, C from deg(X, C).
        select X, M from hi(X, M).
    "#;
    let prog = parse_program(src).expect("parse");
    let empty = FactStore::new(RevisionId::default());
    let (st1, rep1) = eval_program(&empty, &prog, &budget).expect("eval 1");
    let (st2, rep2) = eval_program(&empty, &prog, &budget).expect("eval 2");
    assert_eq!(st1.digest(), st2.digest());
    assert_eq!(rep1, rep2);
    // Rows without ORDER BY are strictly sorted ascending.
    assert!(rep1.results[0].rows.windows(2).all(|w| w[0] < w[1]));
    let limited = run_query(&st1, "select X, Y from reach(X, Y) limit 3.", &budget).expect("limit");
    assert_eq!(limited[0].rows.len(), 3);
}

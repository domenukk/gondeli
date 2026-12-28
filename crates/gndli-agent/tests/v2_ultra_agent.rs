//! Offline integration tests for `gndli-agent` v2-Ultra workflow upgrades:
//! - Scoped cache invalidation (`set_comment` preserves `mid_cache` & `decomp_cache`,
//!   while `set_symbol` and `dwarf.local.*` invalidate them)
//! - `SpecSynth` independent-oracle honesty (`SelfHostedBehavioral` vs `Unavailable` vs `Independent`)
//! - `LoaderAgent::infer_base_candidates` & MCP `loader_agent_analyze` `base_find`
//! - Read-only deterministic `export_rs` MCP preview
//! - `emu_run` `use_jit` routing & `emu_snapshot` restore flushing JIT
//! - `ground_finding_identifiers` & `cwe_scan` `promote_f3` / `ground_identifiers`

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use gndli_agent::{
    EmuRunRequest, LoaderAgent, McpServer, MutationOp, ProjectSession, SpecOracleStatus,
    SpecProbeVector, SpecSynthAgent, SpecSynthProbe, ground_finding_identifiers,
};
use gndli_core::{
    AddrRange, Address, AddressSpaceKind, ArchId, DEFAULT_RAM_SPACE, Endianness, Perms, ProgramDb,
    Provenance, ProvenanceKind, Segment,
};
use gndli_sleigh::{
    CompileConfig, SpecConstructor, SpecModel, SpecRegisterGroup, SpecSpace, SpecToken,
    SpecTokenField,
};
use serde_json::{Value, json};

const TINY_SLASPEC: &str = r#"
define endian=little;
define alignment=1;
define space ram type=ram_space size=4 default;
define space register type=register_space size=4;
define register offset=0x00 size=4 [ r0 r1 sp pc ];
define register offset=0x20 size=4 [ contextreg ];
define token op8(8) op=(0,7);
:nop is op=0x00 { }
:inc_r0 is op=0x01 { r0 = r0 + 1; }
:ret is op=0x03 { local dst:4 = *[ram]:4 sp; sp = sp + 4; return [dst]; }
"#;

fn mcp_call(srv: &mut McpServer, id: u64, name: &str, args: Value) -> (Value, bool) {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": { "name": name, "arguments": args }
    })
    .to_string();
    let raw = srv.handle_request_str(&req).unwrap();
    let resp: Value = serde_json::from_str(&raw).unwrap();
    let result = &resp["result"];
    let is_err = result["isError"].as_bool().unwrap_or(false);
    let text = result["content"][0]["text"].as_str().unwrap_or("{}");
    let parsed: Value = serde_json::from_str(text).unwrap_or_else(|_| json!({ "raw": text }));
    (parsed, is_err)
}

fn make_toy_session() -> (Arc<ProjectSession>, gndli_core::FuncId) {
    let mut db = ProgramDb::new(ArchId::Custom(0), Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");
    let fid = {
        let mut tx = db.begin();
        let seg = Segment::initialized(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 3).unwrap(),
            Perms::RWX,
            ".text",
            Some(0),
            vec![0x01, 0x01, 0x03],
            prov.clone(),
        )
        .unwrap();
        tx.add_segment(seg).unwrap();
        let fid = tx
            .add_function(
                Address::new(DEFAULT_RAM_SPACE, 0x1000),
                "tiny_fn",
                Some(3),
                None,
                prov,
            )
            .unwrap();
        let _rev = tx.commit().unwrap();
        fid
    };

    let sess = Arc::new(ProjectSession::new());
    let _r = sess.load_db(db, None).unwrap();
    let _isa = sess
        .load_isa_slaspec_str(
            "tiny.slaspec",
            TINY_SLASPEC,
            CompileConfig {
                language_id: "tiny:LE:32:test".to_string(),
                arch: Some(ArchId::Custom(0)),
                endian_override: Some(Endianness::Little),
                ..CompileConfig::default()
            },
        )
        .unwrap();
    (sess, fid)
}

fn make_toy_spec_model() -> SpecModel {
    SpecModel {
        name: "toy8".to_string(),
        version: 1,
        endian: Endianness::Little,
        alignment: 2,
        spaces: vec![
            SpecSpace {
                name: "ram".to_string(),
                kind: AddressSpaceKind::Ram,
                size: 4,
                wordsize: 1,
                is_default: true,
            },
            SpecSpace {
                name: "register".to_string(),
                kind: AddressSpaceKind::Register,
                size: 4,
                wordsize: 1,
                is_default: false,
            },
        ],
        register_groups: vec![SpecRegisterGroup {
            offset: 0,
            size: 4,
            names: vec!["r0".to_string(), "r1".to_string(), "pc".to_string()],
        }],
        context: None,
        tokens: vec![SpecToken {
            name: "instr".to_string(),
            bits: 16,
            endian: None,
            fields: vec![
                SpecTokenField {
                    name: "op".to_string(),
                    low_bit: 0,
                    high_bit: 7,
                    signed: false,
                    hex: true,
                },
                SpecTokenField {
                    name: "imm".to_string(),
                    low_bit: 8,
                    high_bit: 15,
                    signed: false,
                    hex: true,
                },
            ],
        }],
        attach_variables: Vec::new(),
        attach_values: Vec::new(),
        attach_names: Vec::new(),
        user_ops: Vec::new(),
        constructors: vec![
            SpecConstructor {
                table: None,
                display: "nop".to_string(),
                pattern: "op=0x00".to_string(),
                actions: None,
                body: String::new(),
            },
            SpecConstructor {
                table: None,
                display: "addi r0, imm".to_string(),
                pattern: "op=0x02 & imm".to_string(),
                actions: None,
                body: "r0 = r0 + imm;".to_string(),
            },
        ],
        extra_lines: Vec::new(),
    }
}

#[test]
fn scoped_cache_invalidation_preserves_mid_and_decomp_on_comment_only() {
    let (sess, fid) = make_toy_session();
    let mid_before = sess.build_mid_for_func(fid).unwrap();
    let dec_before = sess.decompile_function(fid).unwrap();

    // Pure comment mutation must NOT wipe mid_cache or decomp_cache.
    let _m = sess
        .apply_mutation(&MutationOp::SetComment {
            addr: "0x1000".to_string(),
            text: "increments r0".to_string(),
            key: None,
        })
        .unwrap();
    let mid_after_comment = sess.build_mid_for_func(fid).unwrap();
    let dec_after_comment = sess.decompile_function(fid).unwrap();
    assert!(Arc::ptr_eq(&mid_before, &mid_after_comment));
    assert!(Arc::ptr_eq(&dec_before, &dec_after_comment));

    // A `dwarf.local.*` annotation affects stack layout and MUST invalidate.
    let _m2 = sess
        .apply_mutation(&MutationOp::SetComment {
            addr: "0x1000".to_string(),
            text: "0:0:x".to_string(),
            key: Some("dwarf.local.0".to_string()),
        })
        .unwrap();
    let dec_after_dwarf = sess.decompile_function(fid).unwrap();
    assert!(!Arc::ptr_eq(&dec_after_comment, &dec_after_dwarf));

    // `set_symbol` MUST also invalidate.
    let _m3 = sess
        .apply_mutation(&MutationOp::SetSymbol {
            addr: "0x1000".to_string(),
            name: "tiny_renamed".to_string(),
            kind: Some("function".to_string()),
            size: None,
        })
        .unwrap();
    let dec_after_sym = sess.decompile_function(fid).unwrap();
    assert!(!Arc::ptr_eq(&dec_after_dwarf, &dec_after_sym));
}

#[test]
fn spec_synth_independent_oracle_honesty_rule() {
    let model = make_toy_spec_model();

    // 1. Self-hosted Tier-0 vectors with no external_oracle -> SelfHostedBehavioral + Unavailable.
    let mut exp = BTreeMap::new();
    let _e = exp.insert("r0".to_string(), 7);
    let self_probe = SpecSynthProbe {
        language_id: Some("toy8:LE:32:test".to_string()),
        external_oracle: None,
        frozen_base: None,
        oracle_tiers: None,
        vectors: vec![SpecProbeVector {
            name: "addi".to_string(),
            addr: 0x1000,
            bytes: vec![0x02, 0x07],
            expected_mnemonic: Some("addi".to_string()),
            expected_len: Some(2),
            initial_regs: BTreeMap::new(),
            expected_regs: exp,
            max_insns: 1,
        }],
    };
    let rep_self = SpecSynthAgent::validate_spec_model(&model, &self_probe);
    assert!(rep_self.passed, "{rep_self:#?}");
    assert!(!rep_self.independent_oracle_verified);
    assert!(matches!(
        rep_self.independent_oracle,
        SpecOracleStatus::Unavailable { .. }
    ));
    assert!(matches!(
        rep_self.rungs[5].oracle_status,
        Some(SpecOracleStatus::SelfHostedBehavioral { vectors_checked: 1 })
    ));

    // 2. Zero semantic vectors -> Unavailable on both Rung 6 and report.
    let empty_sem = SpecSynthProbe {
        language_id: Some("toy8:LE:32:test".to_string()),
        external_oracle: None,
        frozen_base: None,
        oracle_tiers: None,
        vectors: vec![SpecProbeVector {
            name: "nop".to_string(),
            addr: 0x1000,
            bytes: vec![0x00, 0x00],
            expected_mnemonic: Some("nop".to_string()),
            expected_len: Some(2),
            initial_regs: BTreeMap::new(),
            expected_regs: BTreeMap::new(),
            max_insns: 1,
        }],
    };
    let rep_empty = SpecSynthAgent::validate_spec_model(&model, &empty_sem);
    assert!(rep_empty.passed, "{rep_empty:#?}");
    assert!(!rep_empty.independent_oracle_verified);
    assert!(matches!(
        rep_empty.rungs[5].oracle_status,
        Some(SpecOracleStatus::Unavailable { .. })
    ));

    // 3. Explicit external oracle + passing semantic vector -> Independent.
    let ext_probe = SpecSynthProbe {
        external_oracle: Some("objdump-2.42+hw-trace".to_string()),
        ..self_probe
    };
    let rep_ext = SpecSynthAgent::validate_spec_model(&model, &ext_probe);
    assert!(rep_ext.passed);
    assert!(rep_ext.independent_oracle_verified);
    assert!(matches!(
        rep_ext.independent_oracle,
        SpecOracleStatus::Independent {
            vectors_checked: 1,
            ..
        }
    ));
}

#[test]
fn loader_agent_base_find_export_rs_and_emu_jit_snapshot() {
    let (sess, _fid) = make_toy_session();
    let mut srv = McpServer::with_session(Arc::clone(&sess));

    // 1. Read-only deterministic export_rs via MCP (zero file-write parameters).
    let (r1, e1) = mcp_call(&mut srv, 1, "export_rs", json!({ "max_bytes": 65536 }));
    assert!(!e1, "export_rs #1 failed: {r1}");
    let (r2, e2) = mcp_call(&mut srv, 2, "export_rs", json!({ "max_bytes": 65536 }));
    assert!(!e2, "export_rs #2 failed: {r2}");
    assert_eq!(r1["read_only"], true);
    assert_eq!(r1["edition"], "2024");
    assert_eq!(r1["source_digest"], r2["source_digest"]);
    assert!(r1["source"].as_str().unwrap_or("").contains("tiny_fn"));

    // 2. loader_agent_analyze includes base_find for raw Cortex-M vector table.
    let mut fw = vec![0u8; 512];
    for (i, w) in [0x2002_0000u32, 0x0800_0101, 0x0800_0121, 0x0800_0121]
        .iter()
        .enumerate()
    {
        fw[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    let hex_fw = gndli_agent::encode_hex(&fw);
    let (la, la_err) = mcp_call(
        &mut srv,
        3,
        "loader_agent_analyze",
        json!({ "hex": hex_fw }),
    );
    assert!(!la_err, "loader_agent_analyze failed: {la}");
    assert!(la["base_find"].is_array());
    assert!(!LoaderAgent::infer_base_candidates(&fw, Some(ArchId::Thumb), None).is_empty());

    // 3. cwe_scan accepts promote_f3 and ground_identifiers flags cleanly.
    let (cwe, cwe_err) = mcp_call(
        &mut srv,
        4,
        "cwe_scan",
        json!({ "promote_f3": true, "ground_identifiers": true }),
    );
    assert!(!cwe_err, "cwe_scan failed: {cwe}");
    assert_eq!(cwe["promote_f3"], true);
    assert!(ground_finding_identifiers("fn foo() {}", "calls `foo`").is_empty());
    assert_eq!(
        ground_finding_identifiers("fn foo() {}", "calls `bar`"),
        vec!["bar".to_string()]
    );

    // 4. emu_run with use_jit=true, trace_enabled=true fallback, and snapshot restore flush.
    let sum_jit = sess
        .emu_run(EmuRunRequest {
            raw_bytes: Some(vec![0x01, 0x01, 0x01]),
            base: Some(0x2000),
            max_insns: 1,
            reset: true,
            use_jit: true,
            linux_user: Some(false),
            ..EmuRunRequest::default()
        })
        .unwrap();
    assert!(sum_jit.jit_used);
    assert_eq!(sum_jit.icount, 1);

    let created = sess.emu_snapshot("create", Some("s0")).unwrap();
    assert_eq!(created["icount"], 1);

    let sum_more = sess
        .emu_run(EmuRunRequest {
            max_insns: 1,
            use_jit: true,
            linux_user: Some(false),
            ..EmuRunRequest::default()
        })
        .unwrap();
    assert_eq!(sum_more.icount, 2);

    let restored = sess.emu_snapshot("restore", Some("s0")).unwrap();
    assert_eq!(restored["icount"], 1);

    // When trace_enabled=true, must NOT route to JIT even if use_jit=true.
    let sum_trace = sess
        .emu_run(EmuRunRequest {
            max_insns: 1,
            use_jit: true,
            trace_enabled: true,
            linux_user: Some(false),
            ..EmuRunRequest::default()
        })
        .unwrap();
    assert!(!sum_trace.jit_used);
}

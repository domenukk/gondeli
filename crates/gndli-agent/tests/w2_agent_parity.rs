//! Integration tests for Wave-2 `gndli-agent` parity (`#386`):
//! - `--profile=ghidra-compat` (52 routes + `--no-decompile` gating)
//! - Single-flight decompile cache coalescing
//! - `NoInvalidation` for comments/bookmarks + `TypeId`-scoped invalidation
//! - Finding Jaccard `>= 0.6` deduplication
//! - `ActiveProgramGuard` mid-flight active-program protection
//! - `SourceOverlay` line-level diff markers, watch badges, and TTD register snapshots
//! - Closed-loop compilation repair reopening `WavefrontScheduler`
//! - `SpecSynth` `frozen = true` base constructor bumps & `T2`–`T5` independent-oracle split

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use gndli_agent::{
    AgentWorkspace, AnalysisPolicy, DEFAULT_FINDING_JACCARD_THRESHOLD, DiffMarker, Finding,
    FrozenBaseSpec, GHIDRA_COMPAT_TOOL_NAMES, McpProfile, McpServer, MutationOp, OracleTierRequest,
    ProjectSession, SingleFlightDecompileCache, SourceOverlay, SpecOracleStatus, SpecProbeVector,
    SpecSynthAgent, SpecSynthProbe, WatchBadge, WavefrontConfig, check_frozen_base_compatibility,
    deduplicate_findings,
};
use gndli_core::{
    AddrRange, Address, AddressSpaceKind, ArchId, DEFAULT_RAM_SPACE, Endianness, FuncId, Perms,
    ProgramDb, Provenance, ProvenanceKind, RevisionId, Segment,
};
use gndli_decomp::{SourceMap, SourceSpan};
use gndli_loader::{BinaryFormat, LoadOptions};
use gndli_query::{FindingFidelity, Severity};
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

fn make_toy_session() -> Arc<ProjectSession> {
    let sess = Arc::new(ProjectSession::new());
    let opts = LoadOptions {
        base_addr: Some(0x1000),
        arch: Some(ArchId::Custom(0)),
        endian: Some(Endianness::Little),
        entry_points: vec![0x1000],
        raw_perms: Perms::RWX,
        format_override: Some(BinaryFormat::Raw),
        ..LoadOptions::default()
    };
    let (_r, _, _) = sess
        .load_binary_bytes(&[0x01, 0x01, 0x03], &opts, false)
        .unwrap();
    let _isa = sess
        .load_isa_slaspec_str("toy", TINY_SLASPEC, CompileConfig::default())
        .unwrap();
    sess
}

fn mcp_req(srv: &mut McpServer, id: u64, method: &str, params: Value) -> Value {
    let line =
        json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }).to_string();
    serde_json::from_str(&srv.handle_request_str(&line).unwrap()).unwrap()
}

#[test]
fn ghidra_compat_profile_and_no_decompile_and_bookmark_invalidation() {
    let sess = make_toy_session();
    let mut srv = McpServer::with_session(Arc::clone(&sess)).with_profile(McpProfile::GhidraCompat);
    let list = mcp_req(&mut srv, 1, "tools/list", json!({}));
    assert_eq!(
        list["result"]["tools"].as_array().unwrap().len(),
        GHIDRA_COMPAT_TOOL_NAMES.len()
    );
    assert_eq!(GHIDRA_COMPAT_TOOL_NAMES.len(), 52);

    // Calling a compat route (`get_program_info`) works.
    let info = mcp_req(
        &mut srv,
        2,
        "tools/call",
        json!({ "name": "get_program_info", "arguments": {} }),
    );
    assert_eq!(info["result"]["isError"].as_bool(), None);

    // Injection attempt in `get_xrefs_to` is rejected by `parse_address`.
    let inj = mcp_req(
        &mut srv,
        3,
        "tools/call",
        json!({ "name": "get_xrefs_to", "arguments": { "address": "0x0. select A from f(A)" } }),
    );
    assert_eq!(inj["result"]["isError"], true);

    let sym = mcp_req(
        &mut srv,
        30,
        "tools/call",
        json!({ "name": "get_symbol_at", "arguments": { "address": "0x9999" } }),
    );
    let sym_txt = sym["result"]["content"][0]["text"].as_str().unwrap_or("{}");
    let sym_val: Value = serde_json::from_str(sym_txt).unwrap();
    assert_eq!(sym_val["total"].as_u64(), Some(0));

    // `get_function_by_address` matches exact address (even when function is renamed), not name substring.
    let f_hit = mcp_req(
        &mut srv,
        31,
        "tools/call",
        json!({ "name": "get_function_by_address", "arguments": { "address": "0x1000" } }),
    );
    let f_val: Value =
        serde_json::from_str(f_hit["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(f_val["total"].as_u64(), Some(1));
    let f_miss = mcp_req(
        &mut srv,
        32,
        "tools/call",
        json!({ "name": "get_function_by_address", "arguments": { "address": "0x2000" } }),
    );
    let fm_val: Value =
        serde_json::from_str(f_miss["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(fm_val["total"].as_u64(), Some(0));

    // `get_xrefs_to` uses 4-ary `call_edge(From, Site, Name, To)` without ArityMismatch.
    let xr = mcp_req(
        &mut srv,
        33,
        "tools/call",
        json!({ "name": "get_xrefs_to", "arguments": { "address": "0x1000" } }),
    );
    assert_eq!(xr["result"]["isError"].as_bool(), None, "xr={xr}");

    // Under `--no-decompile`, the 5 decomp compat routes are hidden (47 left) and rejected.
    let mut nd_srv = srv.with_analysis_policy(AnalysisPolicy::no_decompile());
    let nd_list = mcp_req(&mut nd_srv, 4, "tools/list", json!({}));
    let names: BTreeSet<&str> = nd_list["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert_eq!(names.len(), 47);
    assert!(!names.contains("decompile_function"));
    assert!(names.contains("get_pcode"));
    let dec = mcp_req(
        &mut nd_srv,
        5,
        "tools/call",
        json!({ "name": "decompile_function", "arguments": { "name": "0x1000" } }),
    );
    assert_eq!(dec["result"]["isError"], true);

    // Bookmark mutation triggers `NoInvalidation` (preserves cached MidFunc).
    let fid = sess.view().unwrap().functions().next().unwrap().id;
    let _m = sess.build_mid_for_func(fid).unwrap();
    assert!(sess.is_mid_cached(fid).unwrap());
    let _bm = sess
        .batch_mutate(&[MutationOp::SetComment {
            addr: "0x1000".into(),
            key: Some("bookmark.entry".into()),
            text: "interesting".into(),
        }])
        .unwrap();
    assert!(sess.is_mid_cached(fid).unwrap());
}

#[test]
fn single_flight_coalesces_and_active_guard_blocks_reload_and_switch() {
    let sess = make_toy_session();
    let fid = sess.view().unwrap().functions().next().unwrap().id;
    let rev = sess.revision().unwrap();
    let real_out = sess.decompile_function(fid).unwrap();

    // Single-flight coalesces 4 concurrent threads onto 1 leader execution.
    let sf = Arc::new(SingleFlightDecompileCache::new());
    let calls = Arc::new(AtomicUsize::new(0));
    let barrier = Arc::new(Barrier::new(4));
    let release = Arc::new(Barrier::new(2));
    let mut handles = Vec::new();
    for _ in 0..4 {
        let sf_c = Arc::clone(&sf);
        let calls_c = Arc::clone(&calls);
        let bar_c = Arc::clone(&barrier);
        let rel_c = Arc::clone(&release);
        let out_c = Arc::clone(&real_out);
        handles.push(std::thread::spawn(move || {
            let _ = bar_c.wait(); // HYGIENE: barrier wait result unused
            sf_c.get_or_try_run(
                (
                    RevisionId {
                        seq: rev.seq + 1,
                        digest: rev.digest,
                    },
                    FuncId(99),
                ),
                || {
                    let _p = calls_c.fetch_add(1, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(25));
                    let _ = rel_c; // HYGIENE: keep unused arc clear
                    Ok(out_c)
                },
            )
            .unwrap()
        }));
    }
    for h in handles {
        let got = h.join().unwrap();
        assert_eq!(got.c_code, real_out.c_code);
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(sf.coalesced_count(), 3);
    assert_eq!(sf.in_flight_count(), 0);

    // Mid-flight active-program guard prevents reload, switch, and removal.
    let mut ws = AgentWorkspace::new();
    let s1 = ws.create_session("a").unwrap();
    let _s2 = ws.create_session("b").unwrap();
    ws.set_active("a").unwrap();
    {
        let _g = s1.acquire_active_guard();
        assert_eq!(s1.active_op_count(), 1);
        assert!(
            s1.load_binary_bytes(&[0x00], &LoadOptions::default(), false)
                .is_err()
        );
        assert!(ws.set_active("b").is_err());
    }
    ws.set_active("b").unwrap();
    {
        let _g = s1.acquire_active_guard();
        assert!(ws.remove_session("a").is_err());
    }
    ws.remove_session("a").unwrap();
}

#[test]
fn overlay_diff_watch_ttd_and_finding_dedup_and_compile_repair() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::Loader, "t");
    {
        let mut tx = db.begin();
        let seg = Segment::initialized(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 8).unwrap(),
            Perms::RX,
            ".text",
            Some(0),
            vec![0x90; 8],
            prov,
        )
        .unwrap();
        tx.add_segment(seg).unwrap();
        tx.commit().unwrap();
    }
    let view = db.view();
    let mut sm = SourceMap::default();
    sm.spans.push(SourceSpan {
        line: 1,
        col_start: 1,
        col_end: 10,
        byte_start: 0,
        byte_end: 10,
        addr: Address::new(DEFAULT_RAM_SPACE, 0x1000),
    });
    sm.spans.push(SourceSpan {
        line: 2,
        col_start: 1,
        col_end: 10,
        byte_start: 11,
        byte_end: 20,
        addr: Address::new(DEFAULT_RAM_SPACE, 0x1004),
    });
    let mut ov = SourceOverlay::build(
        Address::new(DEFAULT_RAM_SPACE, 0x1000),
        "f",
        "int a = 1;\nint b = 2;\nreturn a + b;",
        &sm,
        &view,
        &BTreeMap::new(),
        &[],
    );
    ov.apply_line_diff("int a = 1;\nint b = 9;\nreturn a + b;");
    assert_eq!(ov.lines[0].diff_marker, Some(DiffMarker::Unchanged));
    assert_eq!(ov.lines[1].diff_marker, Some(DiffMarker::Modified));
    assert_eq!(ov.lines[2].diff_marker, Some(DiffMarker::Unchanged));
    ov.attach_watch_badges(&[WatchBadge {
        label: "a".into(),
        addr: Address::new(DEFAULT_RAM_SPACE, 0x1000),
        value_hex: "0x1".into(),
        size: 4,
    }]);
    assert_eq!(ov.lines[0].watch_badges.len(), 1);
    let mut regs = BTreeMap::new();
    let mut rmap = BTreeMap::new();
    let _r = rmap.insert("RAX".into(), 0x42u128);
    let _s = regs.insert(Address::new(DEFAULT_RAM_SPACE, 0x1004), rmap);
    ov.attach_ttd_reg_snapshots(&regs);
    assert_eq!(
        ov.lines[1].ttd_regs.get("RAX").map(String::as_str),
        Some("0x42")
    );

    // Jaccard finding dedup keeps highest-fidelity representative.
    let mk_finding = |id: &str, fid: FindingFidelity, msg: &str| Finding {
        id: id.into(),
        rule_id: "cwe121".into(),
        cwe: Some("CWE-121".into()),
        title: "stack buffer overflow".into(),
        severity: Severity::High,
        fidelity: fid,
        func_addr: Address::new(DEFAULT_RAM_SPACE, 0x1000),
        site_addr: Address::new(DEFAULT_RAM_SPACE, 0x1010),
        message: msg.into(),
        evidence: vec!["memcpy".into(), "unbounded".into()],
    };
    let rep = deduplicate_findings(
        vec![
            mk_finding("f1", FindingFidelity::F1, "unbounded memcpy stack overflow"),
            mk_finding(
                "f2",
                FindingFidelity::F3,
                "unbounded memcpy stack overflow!",
            ),
            Finding {
                id: "f3".into(),
                rule_id: "cwe134".into(),
                cwe: Some("CWE-134".into()),
                title: "format string".into(),
                severity: Severity::High,
                fidelity: FindingFidelity::F1,
                func_addr: Address::new(DEFAULT_RAM_SPACE, 0x2000),
                site_addr: Address::new(DEFAULT_RAM_SPACE, 0x2020),
                message: "printf uncontrolled user format string".into(),
                evidence: vec!["printf".into()],
            },
        ],
        DEFAULT_FINDING_JACCARD_THRESHOLD,
    );
    assert_eq!(rep.kept.len(), 2);
    assert_eq!(rep.dropped_count, 1);
    assert_eq!(rep.kept[0].id, "f2");

    // Closed-loop compilation repair reopens completed wavefront function.
    let sess = make_toy_session();
    let batch = sess
        .wavefront_next(WavefrontConfig::default(), true)
        .unwrap()
        .unwrap();
    let _done = sess.wavefront_complete(&batch.token, false).unwrap();
    assert!(
        sess.wavefront_next(WavefrontConfig::default(), false)
            .unwrap()
            .is_none()
    );
    let mut line_map = BTreeMap::new();
    let _lm = line_map.insert(
        ("gndli_export.c".into(), 12),
        Address::new(DEFAULT_RAM_SPACE, 0x1000),
    );
    let plan = sess
        .plan_and_apply_compile_repair(
            "gndli_export.c:12:5: error: undeclared identifier 'x'\n",
            &line_map,
            true,
        )
        .unwrap();
    assert_eq!(plan.error_count, 1);
    assert_eq!(plan.reopened_funcs.len(), 1);
    let reopened_batch = sess
        .wavefront_next(WavefrontConfig::default(), false)
        .unwrap();
    assert!(reopened_batch.is_some());
}

#[test]
fn spec_synth_frozen_base_and_oracle_tier_split() {
    let nop = SpecConstructor {
        table: None,
        display: "nop".into(),
        pattern: "op=0x00".into(),
        actions: None,
        body: String::new(),
    };
    let inc = SpecConstructor {
        table: None,
        display: "inc_r0".into(),
        pattern: "op=0x01".into(),
        actions: None,
        body: "r0 = r0 + 1;".into(),
    };
    let base_model = SpecModel {
        name: "tiny_frozen".into(),
        version: 1,
        endian: Endianness::Little,
        alignment: 1,
        spaces: vec![
            SpecSpace {
                name: "ram".into(),
                kind: AddressSpaceKind::Ram,
                size: 4,
                wordsize: 1,
                is_default: true,
            },
            SpecSpace {
                name: "register".into(),
                kind: AddressSpaceKind::Register,
                size: 4,
                wordsize: 1,
                is_default: false,
            },
        ],
        register_groups: vec![SpecRegisterGroup {
            offset: 0,
            size: 4,
            names: vec!["r0".into(), "pc".into()],
        }],
        context: None,
        tokens: vec![SpecToken {
            name: "op8".into(),
            bits: 8,
            endian: None,
            fields: vec![SpecTokenField {
                name: "op".into(),
                low_bit: 0,
                high_bit: 7,
                signed: false,
                hex: true,
            }],
        }],
        attach_variables: Vec::new(),
        attach_values: Vec::new(),
        attach_names: Vec::new(),
        user_ops: Vec::new(),
        constructors: vec![nop.clone()],
        extra_lines: Vec::new(),
    };
    let frozen = FrozenBaseSpec {
        frozen: true,
        base_version: 1,
        base_digest_hex: None,
        base_constructors: vec![nop.clone()],
    };

    // Same version rejected.
    assert!(check_frozen_base_compatibility(&frozen, &base_model).is_err());

    // Mutating or duplicating a frozen constructor rejected even with bumped version.
    let mut mutated = base_model.clone();
    mutated.version = 2;
    mutated.constructors[0].body = "r0 = 0;".into();
    assert!(check_frozen_base_compatibility(&frozen, &mutated).is_err());

    let mut duped = base_model.clone();
    duped.version = 2;
    duped.constructors.push(nop);
    assert!(check_frozen_base_compatibility(&frozen, &duped).is_err());

    // Wrong `base_digest_hex` rejected.
    let bad_digest = FrozenBaseSpec {
        base_digest_hex: Some("0".repeat(64)),
        ..frozen.clone()
    };
    let mut v2 = base_model.clone();
    v2.version = 2;
    v2.constructors.push(inc);
    assert!(check_frozen_base_compatibility(&bad_digest, &v2).is_err());
    assert!(check_frozen_base_compatibility(&frozen, &v2).is_ok());

    let probe = SpecSynthProbe {
        frozen_base: Some(frozen),
        oracle_tiers: Some(OracleTierRequest {
            t2_decode: Some("objdump".into()),
            t4_fullsys: Some("qemu-system".into()),
            t5_query_abi: Some("eval_query".into()),
            ..OracleTierRequest::default()
        }),
        vectors: vec![SpecProbeVector {
            name: "nop".into(),
            addr: 0x1000,
            bytes: vec![0x00],
            expected_mnemonic: Some("nop".into()),
            expected_len: Some(1),
            initial_regs: BTreeMap::new(),
            expected_regs: BTreeMap::new(),
            max_insns: 1,
        }],
        ..SpecSynthProbe::default()
    };
    let rep = SpecSynthAgent::validate_spec_model(&v2, &probe);
    assert!(rep.passed, "rungs={:?}", rep.rungs);
    assert!(matches!(
        rep.oracle_tiers.t2_decode,
        SpecOracleStatus::Independent { .. }
    ));
    assert!(matches!(
        rep.oracle_tiers.t3_semantics,
        SpecOracleStatus::Unavailable { .. }
    ));
    assert!(matches!(
        rep.oracle_tiers.t4_fullsys,
        SpecOracleStatus::Unavailable { .. }
    ));
    assert!(matches!(
        rep.oracle_tiers.t5_query_abi,
        SpecOracleStatus::Unavailable { .. }
    ));
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-14 wiring tests: `FidIndex` demarcation + `BSim` `FidMatch` on MCP `diff` (`fid_db`),
//! lifted block-span migration preserving interior comments on modified functions, and
//! multi-stage payload transform chain spec parsing.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use gndli_agent::{
    AgentTransformStage, AgentWorkspace, McpProfile, McpServer, ProjectSession, SandboxMode,
    fid_index_from_bytes, fid_seed_db, load_fid_index_checked, parse_transform_chain,
    parse_transform_spec,
};
use gndli_core::{
    AddrRange, Address, Annotation, ArchId, Confidence, DEFAULT_RAM_SPACE, Endianness, Perms,
    ProgramDb, Provenance, ProvenanceKind, Segment, SymbolKind,
};
use gndli_loader::{
    BsimDiffOptions, FidIndex, LIB_BOUNDARY_KEY, MigrationOptions, PayloadTransform,
    diff_programs_bsim,
};
use gndli_sleigh::CompileConfig;
use serde_json::{Value, json};

const TINY_SLASPEC: &str = r#"
define endian=little;
define alignment=1;
define space ram type=ram_space size=4 default;
define space register type=register_space size=4;
define register offset=0x00 size=4 [ r0 r1 sp pc ];
define register offset=0x20 size=4 [ contextreg ];
define token op8(8) op=(0,7);
define token imm8(8) val=(0,7);
:nop is op=0x00 { }
:inc_r0 is op=0x01 { r0 = r0 + 1; }
:ret is op=0x03 { local dst:4 = *[ram]:4 sp; sp = sp + 4; return [dst]; }
:cmp_42_jmp is op=0x05; val {
    local eq:1 = (r0 == 0x42);
    if (eq) goto 0x1004;
}
"#;

const LIB_FUNC_BYTES: [u8; 24] = [
    0x55, 0x48, 0x89, 0xe5, 0x48, 0x89, 0x7d, 0xf8, 0x48, 0x89, 0x75, 0xf0, 0x48, 0x8b, 0x45, 0xf8,
    0x48, 0x8b, 0x55, 0xf0, 0x48, 0x01, 0xd0, 0xc3,
];

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gndli_w14w_diff_{tag}_{}", std::process::id()));
    let _rm = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

fn mcp_call(srv: &mut McpServer, id: u64, args: Value) -> (Value, bool) {
    let line = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": { "name": "diff", "arguments": args }
    })
    .to_string();
    let raw = srv.handle_request_str(&line).expect("jsonrpc response");
    let resp: Value = serde_json::from_str(&raw).expect("valid json");
    let result = &resp["result"];
    let is_err = result["isError"].as_bool().unwrap_or(false);
    let text = result["content"][0]["text"].as_str().unwrap_or("{}");
    let parsed: Value = serde_json::from_str(text).unwrap_or_else(|_| json!({ "raw": text }));
    (parsed, is_err)
}

fn x86_db(base: u64, code: &[u8], fn_name: &str, prov: &Provenance) -> ProgramDb {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut tx = db.begin();
    let seg = Segment::initialized(
        AddrRange::from_len(DEFAULT_RAM_SPACE, base, code.len() as u64).expect("range"),
        Perms::RX,
        ".text",
        Some(0),
        code.to_vec(),
        prov.clone(),
    )
    .expect("seg");
    tx.add_segment(seg).expect("add seg");
    let entry = Address::new(DEFAULT_RAM_SPACE, base);
    let _fid = tx
        .add_function(entry, fn_name, Some(code.len() as u64), None, prov.clone())
        .expect("fn");
    let _sid = tx
        .add_symbol(
            fn_name,
            entry,
            code.len() as u64,
            SymbolKind::Function,
            None,
            prov.clone(),
        )
        .expect("sym");
    let _c = tx.commit().expect("commit");
    db
}

fn loader_prov() -> Provenance {
    Provenance::new(
        ProvenanceKind::Loader,
        Confidence::new_clamped(5_000),
        0,
        "auto",
    )
    .expect("prov")
}

fn write_fid_json(dir: &std::path::Path) -> PathBuf {
    let reference = x86_db(
        0x1000,
        &LIB_FUNC_BYTES,
        "lib_add_ptrs",
        &Provenance::certain(ProvenanceKind::User, "ref"),
    );
    let fid = FidIndex::from_program_view(&reference.view(), Some("libref"));
    assert_eq!(fid.len(), 1);
    let path = dir.join("libref.fid.json");
    fs::write(&path, serde_json::to_vec(&fid).expect("ser")).expect("write fid");
    path
}

#[test]
fn fid_db_loads_seeds_and_wires_into_mcp_diff() {
    let dir = temp_dir("fid");
    let fid_path = write_fid_json(&dir);

    let fid = load_fid_index_checked(&fid_path, SandboxMode::Secure).expect("load fid");
    assert_eq!(fid.len(), 1);
    assert!(fid_index_from_bytes(b"  []", None).is_err());
    assert!(fid_index_from_bytes(b"[{\"bogus\":1}]", None).is_err());

    let mut target = x86_db(0x401000, &LIB_FUNC_BYTES, "sub_401000", &loader_prov());
    let dem = fid_seed_db(&mut target, &fid).expect("seed");
    assert_eq!(dem.library_matches, 1);
    assert_eq!(dem.libraries, vec!["libref".to_string()]);
    assert!(dem.seeded >= 1);
    let view = target.view();
    let entry = Address::new(DEFAULT_RAM_SPACE, 0x401000);
    assert!(
        view.annotations_at(entry)
            .iter()
            .any(|a| a.key == LIB_BOUNDARY_KEY && a.text.contains("lib_add_ptrs")),
        "missing LIB:* annotation"
    );

    let mut ws = AgentWorkspace::new();
    let s1 = ws.create_session("v1").expect("v1");
    let s2 = ws.create_session("v2").expect("v2");
    let _r1 = s1
        .load_db(
            x86_db(0x401000, &LIB_FUNC_BYTES, "sub_401000", &loader_prov()),
            None,
        )
        .expect("load v1");
    let _r2 = s2
        .load_db(
            x86_db(0x402000, &LIB_FUNC_BYTES, "sub_402000", &loader_prov()),
            None,
        )
        .expect("load v2");
    let mut srv = McpServer::with_workspace(ws).with_profile(McpProfile::V2Compact);
    let fid_s = fid_path.to_str().expect("utf8");
    for (idx, mode) in ["bsim", "fast"].into_iter().enumerate() {
        let (dv, err) = mcp_call(
            &mut srv,
            idx as u64 + 1,
            json!({ "target_a": "v1", "target_b": "v2", "mode": mode, "fid_db": fid_s }),
        );
        assert!(!err, "dv={dv}");
        assert_eq!(dv["mode"], mode);
        assert_eq!(dv["fid"]["index_entries"], 1, "dv={dv}");
        assert_eq!(dv["fid"]["side_a"]["library_matches"], 1, "dv={dv}");
        assert_eq!(dv["fid"]["side_b"]["library_matches"], 1, "dv={dv}");
        assert_eq!(dv["fid"]["side_b"]["seeded"], 0, "sessions are not mutated");
    }
    // Sessions are never mutated by `diff`.
    assert_eq!(
        s1.view().expect("v").functions().next().expect("f").name,
        "sub_401000"
    );
    // Without `fid_db` no `fid` key is emitted.
    let (plain, err) = mcp_call(&mut srv, 3, json!({ "target_a": "v1", "target_b": "v2" }));
    assert!(!err, "plain={plain}");
    assert!(plain.get("fid").is_none(), "plain={plain}");
    // Missing FID path is an error, not a silent no-op.
    let missing = dir.join("missing.json");
    let (_m, merr) = mcp_call(
        &mut srv,
        4,
        json!({ "target_a": "v1", "target_b": "v2", "fid_db": missing.to_str().expect("utf8") }),
    );
    assert!(merr);
    let _rm = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn fid_db_symlink_rejected_under_secure() {
    let dir = temp_dir("fid_secure");
    let fid_path = write_fid_json(&dir);
    let link = dir.join("link.fid.json");
    std::os::unix::fs::symlink(&fid_path, &link).expect("symlink");
    assert!(load_fid_index_checked(&link, SandboxMode::Secure).is_err());
    assert!(load_fid_index_checked(&link, SandboxMode::Standard).is_ok());
    let _rm = fs::remove_dir_all(&dir);
}

fn toy_session(
    code: &[u8],
    fn_name: &str,
    prov: &Provenance,
    comment: bool,
) -> Arc<ProjectSession> {
    let sess = Arc::new(ProjectSession::new());
    let mut db = ProgramDb::new(ArchId::Custom(0), Endianness::Little);
    {
        let mut tx = db.begin();
        let seg = Segment::initialized(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, code.len() as u64).expect("range"),
            Perms::RX,
            ".text",
            Some(0),
            code.to_vec(),
            prov.clone(),
        )
        .expect("seg");
        tx.add_segment(seg).expect("add seg");
        let entry = Address::new(DEFAULT_RAM_SPACE, 0x1000);
        let _fid = tx
            .add_function(entry, fn_name, Some(code.len() as u64), None, prov.clone())
            .expect("fn");
        if comment {
            tx.put_annotation(Annotation {
                addr: Address::new(DEFAULT_RAM_SPACE, 0x1005),
                key: "comment".into(),
                text: "interior: second increment".into(),
                provenance: prov.clone(),
            })
            .expect("ann");
        }
        let _c = tx.commit().expect("commit");
    }
    let _r = sess.load_db(db, None).expect("load db");
    let _isa = sess
        .load_isa_slaspec_str("toy", TINY_SLASPEC, CompileConfig::default())
        .expect("compile tiny slaspec");
    sess
}

/// v1: `cmp_42_jmp; nop; ret; inc; inc; ret` — v2 changes the fallthrough `nop` to `inc`, so the
/// byte prefix diverges at offset 2 while the `0x1004` block stays byte-identical.
const V1_CODE: [u8; 7] = [0x05, 0x00, 0x00, 0x03, 0x01, 0x01, 0x03];
const V2_CODE: [u8; 7] = [0x05, 0x00, 0x01, 0x03, 0x01, 0x01, 0x03];

fn interior_comment(sess: &ProjectSession) -> Option<String> {
    sess.view()
        .expect("view")
        .annotations_at(Address::new(DEFAULT_RAM_SPACE, 0x1005))
        .iter()
        .find(|a| a.key == "comment")
        .map(|a| a.text.clone())
}

#[test]
fn migrate_preserves_interior_comment_of_modified_function() {
    let user = Provenance::certain(ProvenanceKind::User, "analyst");
    let v1 = toy_session(&V1_CODE, "parse_header", &user, true);

    // Baseline: plain `migrate_from` (no block mappings) drops the interior comment.
    let baseline = toy_session(&V2_CODE, "parse_header", &loader_prov(), false);
    let report = diff_programs_bsim(
        &v1.view().expect("v1"),
        &baseline.view().expect("b"),
        &BsimDiffOptions::default(),
    );
    let (plan, _applied) = baseline
        .migrate_from(
            &v1.view().expect("v1"),
            &report,
            &MigrationOptions::default(),
            false,
        )
        .expect("baseline migrate");
    assert!(
        plan.entries
            .iter()
            .any(|e| e.status == gndli_loader::MigrationStatus::ModifiedWithPrior),
        "plan={plan:?}"
    );
    assert_eq!(interior_comment(&baseline), None);

    // MCP `diff(action="migrate")` lifts both sides and relocates the comment via block spans.
    let mut ws = AgentWorkspace::from_session(Arc::clone(&v1));
    let v2 = toy_session(&V2_CODE, "parse_header", &loader_prov(), false);
    ws.insert_session("v2", Arc::clone(&v2)).expect("ins v2");
    let mut srv = McpServer::with_workspace(ws).with_profile(McpProfile::V2Compact);
    let (dry, dry_err) = mcp_call(
        &mut srv,
        10,
        json!({ "action": "migrate", "target_a": "default", "target_b": "v2", "dry_run": true }),
    );
    assert!(!dry_err, "dry={dry}");
    assert!(dry.get("block_mapping").is_none(), "dry={dry}");
    let (mv, merr) = mcp_call(
        &mut srv,
        11,
        json!({ "action": "migrate", "target_a": "default", "target_b": "v2" }),
    );
    assert!(!merr, "mv={mv}");
    assert_eq!(mv["block_mapping"]["candidates"], 1, "mv={mv}");
    assert_eq!(mv["block_mapping"]["mapped_functions"], 1, "mv={mv}");
    assert_eq!(mv["block_mapping"]["lift_failures"], 0, "mv={mv}");
    assert_eq!(
        interior_comment(&v2).as_deref(),
        Some("interior: second increment"),
        "mv={mv}"
    );
}

#[test]
fn diff_blocks_reports_enriched_block_features() {
    let user = Provenance::certain(ProvenanceKind::User, "analyst");
    let mut ws = AgentWorkspace::from_session(toy_session(&V1_CODE, "f", &user, false));
    ws.insert_session("b", toy_session(&V2_CODE, "f", &user, false))
        .expect("ins b");
    let mut srv = McpServer::with_workspace(ws).with_profile(McpProfile::V2Compact);
    let (db_res, err) = mcp_call(
        &mut srv,
        20,
        json!({ "action": "diff_blocks", "target_a": "default", "target_b": "b", "func_a": "f" }),
    );
    assert!(!err, "db={db_res}");
    assert_eq!(db_res["blocks_a"], 3, "db={db_res}");
    assert_eq!(db_res["blocks_b"], 3, "db={db_res}");
}

#[test]
fn transform_spec_grammar_and_session_chain() {
    assert_eq!(
        parse_transform_spec("xor:5a").expect("xor"),
        AgentTransformStage::Loader(PayloadTransform::XorDecode(vec![0x5a]))
    );
    assert_eq!(
        parse_transform_spec(" slice:offset=1,len=5 ").expect("slice"),
        AgentTransformStage::Loader(PayloadTransform::Slice { offset: 1, len: 5 })
    );
    assert!(matches!(
        parse_transform_spec("fit:kernel").expect("fit"),
        AgentTransformStage::Loader(PayloadTransform::FitExtract { image_name: Some(ref n) }) if n == "kernel"
    ));
    for bad in [
        "",
        ":x",
        "zlib:foo",
        "slice:offset=1,offset=2",
        "slice:=3",
        "nope",
        "xor",
    ] {
        assert!(parse_transform_spec(bad).is_err(), "accepted `{bad}`");
    }
    let empty: [&str; 0] = [];
    assert!(parse_transform_chain(&empty).is_err());
    let too_many = vec!["upx"; gndli_agent::MAX_TRANSFORM_CHAIN_STAGES + 1];
    assert!(parse_transform_chain(&too_many).is_err());

    let plain = b"\x00HELLO\x00";
    let encoded: Vec<u8> = plain.iter().map(|b| b ^ 0x5a).collect();
    let stages = parse_transform_chain(&["xor:5a", "slice:offset=1,len=5"]).expect("chain");
    let sess = ProjectSession::new();
    let rep = sess
        .run_payload_transform_chain(&encoded, &stages)
        .expect("run chain");
    assert_eq!(rep.bytes, b"HELLO");
    assert_eq!(rep.stages_applied, 2);

    sess.set_sandbox_mode(SandboxMode::Secure).expect("secure");
    let emu = parse_transform_chain(&["emulate_unpack:arch=x86_64,out_addr=0x2000,out_len=4"])
        .expect("emu parse");
    assert!(sess.run_payload_transform_chain(&encoded, &emu).is_err());
}

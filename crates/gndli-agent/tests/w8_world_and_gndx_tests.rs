// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-8 regressions: `GNDX0004` magic migration (legacy 64-byte `REIX0003` read + foreign
//! 160-byte `REIX0003` rejection), MCP v2 `world` tool, and `--secure` path checks.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_agent::{
    AnalysisPolicy, IndexedSymbol, McpProfile, McpServer, ProjectSession, REIX_LEGACY_MAGIC,
    REIX_LEGACY_VERSION, REIX_MAGIC, REIX_VERSION, ReixFuncInput, ReixReader, ReixWriter, ReixXref,
    SandboxMode, V2_TOOL_NAMES, v2_tool_definitions,
};
use serde_json::{Value, json};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TmpDir(PathBuf);

impl TmpDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("gndli-w8-agent-{tag}-{}-{seq}", std::process::id()));
        let _rm = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _rm = fs::remove_dir_all(&self.0);
    }
}

fn call_tool(srv: &mut McpServer, id: u64, name: &str, args: Value) -> (Value, bool) {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": {"name": name, "arguments": args}
    });
    let resp: Value = serde_json::from_str(&srv.handle_request_str(&req.to_string()).expect("rpc"))
        .expect("json");
    let res = &resp["result"];
    let is_err = res["isError"].as_bool().unwrap_or(false);
    let text = res["content"][0]["text"].as_str().unwrap_or("{}");
    let payload: Value = serde_json::from_str(text).unwrap_or_else(|_e| json!({"text": text}));
    (payload, is_err)
}

#[test]
fn gndx0004_written_legacy_reix0003_read_and_foreign_160_rejected() {
    assert_eq!(REIX_MAGIC, b"GNDX0004");
    assert_eq!(REIX_VERSION, 4);
    assert_eq!(REIX_LEGACY_MAGIC, b"REIX0003");
    assert_eq!(REIX_LEGACY_VERSION, 3);

    let tmp = TmpDir::new("gndx");
    let path = tmp.0.join("sample.gndx");
    let mut w = ReixWriter::create(&path, AnalysisPolicy::new()).expect("create");
    w.write_function(ReixFuncInput {
        target_id: "ap".to_string(),
        func_id: 1,
        entry: 0x1000,
        size: 0x20,
        name: "entry_fn".to_string(),
        decompiled_c: Some("int entry_fn(void) { return 42; }\n".to_string()),
        ..ReixFuncInput::default()
    })
    .expect("write fn");
    w.push_symbol(IndexedSymbol {
        target_id: "ap".to_string(),
        addr: 0x1000,
        size: 0x20,
        name: "entry_fn".to_string(),
        kind: "function".to_string(),
    });
    w.push_xref(ReixXref {
        target_id: "ap".to_string(),
        from: 0x1004,
        to: 0x2000,
        kind: "read".to_string(),
    });
    let rep = w.finish().expect("finish");
    let raw = fs::read(&path).expect("read");
    assert_eq!(&raw[0..8], b"GNDX0004");
    assert_eq!(u32::from_le_bytes(raw[8..12].try_into().expect("v")), 4);

    let mut r = ReixReader::open(&path).expect("open gndx");
    r.verify().expect("verify gndx");
    assert!(!r.header().is_legacy());
    assert_eq!(r.blake3(), rep.blake3);
    assert_eq!(r.query_code_by_name("entry_fn").expect("q").len(), 1);

    // Rewrite header to legacy 64-byte Gondeli REIX0003 (version 3) + fresh BLAKE3 footer.
    let mut legacy = raw.clone();
    legacy[0..8].copy_from_slice(b"REIX0003");
    legacy[8..12].copy_from_slice(&3u32.to_le_bytes());
    let body_len = legacy.len() - 32;
    let digest = blake3::hash(&legacy[..body_len]);
    legacy[body_len..].copy_from_slice(digest.as_bytes());
    let legacy_path = tmp.0.join("legacy.reix");
    fs::write(&legacy_path, &legacy).expect("write legacy");

    let mut lr = ReixReader::open(&legacy_path).expect("open legacy");
    assert!(lr.header().is_legacy());
    assert_eq!(lr.header().version, 3);
    lr.verify().expect("verify legacy");
    let recs = lr.query_code_by_addr(0x1000).expect("legacy query");
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].name, "entry_fn");

    // Empty legacy 64-byte Gondeli REIX0003 is also accepted.
    let empty_path = tmp.0.join("empty.gndx");
    let ew = ReixWriter::create(&empty_path, AnalysisPolicy::new()).expect("empty");
    let _erep = ew.finish().expect("empty fin");
    let mut empty_legacy = fs::read(&empty_path).expect("read empty");
    empty_legacy[0..8].copy_from_slice(b"REIX0003");
    empty_legacy[8..12].copy_from_slice(&3u32.to_le_bytes());
    let elen = empty_legacy.len() - 32;
    let edig = blake3::hash(&empty_legacy[..elen]);
    empty_legacy[elen..].copy_from_slice(edig.as_bytes());
    let empty_legacy_path = tmp.0.join("empty_legacy.reix");
    fs::write(&empty_legacy_path, &empty_legacy).expect("write empty legacy");
    let mut elr = ReixReader::open(&empty_legacy_path).expect("open empty legacy");
    elr.verify().expect("verify empty legacy");

    // Foreign 160-byte REIX0003 variants must all fail with the exact actionable error.
    let expected = "foreign REIX0003 semantic index format; expected Gondeli GNDX0004";

    // Variant A: zeroed 160-byte foreign header (version 0).
    let mut f_zero = vec![0u8; 256];
    f_zero[0..8].copy_from_slice(b"REIX0003");
    let fp_zero = tmp.0.join("foreign_zero.reix");
    fs::write(&fp_zero, &f_zero).expect("write f_zero");
    let err_a = ReixReader::open(&fp_zero)
        .err()
        .expect("reject zero")
        .to_string();
    assert!(err_a.contains(expected), "err_a={err_a}");

    // Variant B: header_size=160 stored in flags slot with version=3.
    let mut f_hdr = vec![0u8; 256];
    f_hdr[0..8].copy_from_slice(b"REIX0003");
    f_hdr[8..12].copy_from_slice(&3u32.to_le_bytes());
    f_hdr[12..16].copy_from_slice(&160u32.to_le_bytes());
    let fp_hdr = tmp.0.join("foreign_hdr.reix");
    fs::write(&fp_hdr, &f_hdr).expect("write f_hdr");
    let err_b = ReixReader::open(&fp_hdr)
        .err()
        .expect("reject hdr160")
        .to_string();
    assert!(err_b.contains(expected), "err_b={err_b}");

    // Variant C: version=3, flags=0, func_count=0, dir_offset=160 (foreign 160-byte header).
    let mut f_off = vec![0u8; 256];
    f_off[0..8].copy_from_slice(b"REIX0003");
    f_off[8..12].copy_from_slice(&3u32.to_le_bytes());
    f_off[40..48].copy_from_slice(&160u64.to_le_bytes());
    f_off[48..56].copy_from_slice(&160u64.to_le_bytes());
    f_off[56..64].copy_from_slice(&180u64.to_le_bytes());
    let fp_off = tmp.0.join("foreign_off.reix");
    fs::write(&fp_off, &f_off).expect("write f_off");
    let err_c = ReixReader::open(&fp_off)
        .err()
        .expect("reject off160")
        .to_string();
    assert!(err_c.contains(expected), "err_c={err_c}");

    // Variant D: legacy REIX0003 with matching header offsets but mismatched sym_len prefix.
    let mut f_tbl = legacy;
    let sym_off = u64::from_le_bytes(f_tbl[48..56].try_into().expect("so")) as usize;
    f_tbl[sym_off..sym_off + 8].copy_from_slice(&999_999u64.to_le_bytes());
    let fp_tbl = tmp.0.join("foreign_tbl.reix");
    fs::write(&fp_tbl, &f_tbl).expect("write f_tbl");
    let err_d = ReixReader::open(&fp_tbl)
        .err()
        .expect("reject tbl")
        .to_string();
    assert!(err_d.contains(expected), "err_d={err_d}");
}

#[test]
fn mcp_world_tool_schema_lifecycle_and_secure_checks() {
    assert!(V2_TOOL_NAMES.contains(&"world"));
    let defs = v2_tool_definitions();
    let world_def = defs
        .iter()
        .find(|d| d["name"] == "world")
        .expect("world tool def");
    assert_eq!(world_def["inputSchema"]["additionalProperties"], false);
    let actions = world_def["inputSchema"]["properties"]["action"]["enum"]
        .as_array()
        .expect("action enum");
    for required in [
        "load_spec",
        "status",
        "start",
        "stop",
        "run_quanta",
        "step_world",
        "step_machine",
        "step_chip",
        "pause_chip",
        "resume_chip",
        "pause_machine",
        "resume_machine",
        "pause_cluster",
        "resume_cluster",
        "set_link_profile",
        "snapshot",
        "restore",
        "snapshot_machine",
        "restore_machine",
        "snapshot_chip",
        "restore_chip",
        "serial_read",
        "serial_write",
        "reset",
        "destroy",
    ] {
        assert!(
            actions.iter().any(|a| a == required),
            "missing MCP world action `{required}`"
        );
    }

    let tmp = TmpDir::new("mcp-world");
    let mut srv = McpServer::new().with_profile(McpProfile::V2Compact);

    // Status before load fails cleanly.
    let (_v, err) = call_tool(&mut srv, 1, "world", json!({"action": "status"}));
    assert!(err);

    // Unknown argument rejected by strict schema validation.
    let (_v, err) = call_tool(
        &mut srv,
        2,
        "world",
        json!({"action": "status", "unexpected_key": 123}),
    );
    assert!(err);

    // Load an empty JSON world spec (no SLA required).
    let (v, err) = call_tool(
        &mut srv,
        3,
        "world",
        json!({"action": "load_spec", "spec": "{\"quantum_ps\": 1000}"}),
    );
    assert!(!err, "load_spec failed: {v}");
    assert_eq!(v["status"]["stopped"], false);

    // Stop / step / start / snapshot / list / restore / reset / destroy.
    let (v, err) = call_tool(&mut srv, 4, "world", json!({"action": "stop"}));
    assert!(!err, "stop: {v}");
    assert_eq!(v["status"]["stopped"], true);

    let snap_path = tmp.0.join("w.snap");
    let (v, err) = call_tool(
        &mut srv,
        5,
        "world",
        json!({"action": "snapshot", "name": "s1", "path": snap_path.to_str().unwrap()}),
    );
    assert!(!err, "snapshot: {v}");
    assert!(snap_path.is_file());

    let (v, err) = call_tool(&mut srv, 6, "world", json!({"action": "list_snapshots"}));
    assert!(!err, "list: {v}");
    assert_eq!(v["world"], json!(["s1"]));

    let (v, err) = call_tool(&mut srv, 7, "world", json!({"action": "start"}));
    assert!(!err, "start: {v}");
    assert_eq!(v["status"]["stopped"], false);

    let (v, err) = call_tool(
        &mut srv,
        8,
        "world",
        json!({"action": "restore", "name": "s1"}),
    );
    assert!(!err, "restore name: {v}");
    assert_eq!(v["status"]["stopped"], true);

    let (v, err) = call_tool(
        &mut srv,
        9,
        "world",
        json!({"action": "restore", "path": snap_path.to_str().unwrap()}),
    );
    assert!(!err, "restore path: {v}");

    let (v, err) = call_tool(&mut srv, 10, "world", json!({"action": "destroy"}));
    assert!(!err, "destroy: {v}");
    assert_eq!(v["destroyed"], true);

    // --secure mode rejects snapshot writes to disk and symlink spec/snapshot reads.
    let mut sec_srv = McpServer::new()
        .with_profile(McpProfile::V2Compact)
        .with_sandbox(SandboxMode::Secure);
    let (_v, err) = call_tool(
        &mut sec_srv,
        11,
        "world",
        json!({"action": "load_spec", "spec": "{}"}),
    );
    assert!(!err);
    let (v, err) = call_tool(
        &mut sec_srv,
        12,
        "world",
        json!({"action": "snapshot", "path": tmp.0.join("sec.snap").to_str().unwrap()}),
    );
    assert!(err, "secure snapshot write should fail: {v}");
    #[cfg(unix)]
    {
        let real_spec = tmp.0.join("real.json");
        fs::write(&real_spec, "{}").expect("write spec");
        let link_spec = tmp.0.join("link.json");
        std::os::unix::fs::symlink(&real_spec, &link_spec).expect("symlink");
        let (v, err) = call_tool(
            &mut sec_srv,
            13,
            "world",
            json!({"action": "load_spec", "path": link_spec.to_str().unwrap()}),
        );
        assert!(err, "secure symlink load_spec should fail: {v}");
    }

    // Also verify session direct API rejects snapshot restore when missing.
    let sess = ProjectSession::new();
    let _st = sess.world_load_spec("{}", None, None).expect("load");
    assert!(sess.world_restore(Some("nope"), None).is_err());
}

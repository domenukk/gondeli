// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-14A wiring tests: CPG slicing on `ProjectSession` + MCP `query(action="cpg_slice")`,
//! dynamic verification rungs `F3`/`F4` (session + MCP), and `--secure` rejection of the
//! external `qemu-user` recompilation oracle.

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::sync::Arc;

use gndli_agent::gndli_loader::{BinaryFormat, LoadOptions};
use gndli_agent::{
    AgentWorkspace, BuildProfile, CpgSliceDir, CpgSliceRequest, DiffInput, DynRungOptions,
    McpProfile, McpServer, ProjectSession, QemuOracleCase, RecompOracleRequest, SandboxMode,
};
use gndli_core::{ArchId, Endianness, Perms};
use gndli_query::{Rung, RungStatus};
use serde_json::{Value, json};

const BASE: u64 = 0x1000;
const ADD_LEA: u64 = BASE;
const ADD_MOV: u64 = BASE + 0x10;
const SUB_BUG: u64 = BASE + 0x20;

/// `lea eax,[rdi+rsi]; ret` / `mov eax,edi; add eax,esi; ret` / `mov eax,edi; sub eax,esi; ret`.
fn code() -> Vec<u8> {
    let mut c = vec![0x90u8; 0x30];
    c[0x00..0x04].copy_from_slice(&[0x8d, 0x04, 0x37, 0xc3]);
    c[0x10..0x15].copy_from_slice(&[0x89, 0xf8, 0x01, 0xf0, 0xc3]);
    c[0x20..0x25].copy_from_slice(&[0x89, 0xf8, 0x29, 0xf0, 0xc3]);
    c
}

fn load_into(sess: &ProjectSession) {
    let opts = LoadOptions {
        base_addr: Some(BASE),
        arch: Some(ArchId::X86_64),
        endian: Some(Endianness::Little),
        entry_points: vec![ADD_LEA, ADD_MOV, SUB_BUG],
        raw_perms: Perms::RWX,
        format_override: Some(BinaryFormat::Raw),
        ..LoadOptions::default()
    };
    let (_rep, _isa, _note) = sess
        .load_binary_bytes(&code(), &opts, true)
        .expect("load raw x86_64");
}

fn session(sandbox: SandboxMode) -> Arc<ProjectSession> {
    let sess = Arc::new(ProjectSession::new());
    sess.set_sandbox_mode(sandbox).expect("sandbox");
    load_into(&sess);
    sess
}

fn hex(addr: u64) -> String {
    format!("{addr:#x}")
}

fn rung(r: &str) -> Vec<String> {
    vec![r.to_string()]
}

fn only_status(
    sess: &ProjectSession,
    r: &str,
    func: Option<u64>,
    cand: Option<u64>,
    opts: &DynRungOptions,
) -> RungStatus {
    let f = func.map(hex);
    let c = cand.map(hex);
    let report = sess
        .verify_rungs_with(&rung(r), f.as_deref(), c.as_deref(), None, false, opts)
        .expect("verify_rungs_with");
    assert_eq!(report.outcomes.len(), 1, "{report:?}");
    report.outcomes[0].status.clone()
}

fn input(a: u128, b: u128) -> DiffInput {
    DiffInput {
        args: [("arg0".to_string(), a), ("arg1".to_string(), b)]
            .into_iter()
            .collect(),
        stdin: Vec::new(),
    }
}

#[test]
fn f3_differential_execution_passes_equivalent_and_fails_buggy_candidates() {
    let sess = session(SandboxMode::Standard);
    let opts = DynRungOptions {
        f3_inputs: vec![input(3, 4), input(0xffff_ffff, 1)],
        ..DynRungOptions::default()
    };
    let st = only_status(&sess, "f3", Some(ADD_LEA), Some(ADD_MOV), &opts);
    assert!(matches!(st, RungStatus::Pass { .. }), "{st:?}");

    // Built-in default vectors are used when no inputs are supplied.
    let st = only_status(
        &sess,
        "f3",
        Some(ADD_LEA),
        Some(ADD_MOV),
        &DynRungOptions::default(),
    );
    assert!(matches!(st, RungStatus::Pass { .. }), "{st:?}");

    let st = only_status(&sess, "f3", Some(ADD_LEA), Some(SUB_BUG), &opts);
    match st {
        RungStatus::Fail { counterexample, .. } => {
            let cx = counterexample.expect("shrunk counterexample");
            assert!(cx.inputs.values().any(|&v| v != 0), "{cx:?}");
        }
        other => panic!("expected F3 failure, got {other:?}"),
    }

    // Missing candidate is inconclusive, not an error.
    let st = only_status(&sess, "f3", Some(ADD_LEA), None, &opts);
    assert!(matches!(st, RungStatus::Inconclusive { .. }), "{st:?}");
}

#[test]
fn f4_live_ttd_replay_is_deterministic_and_options_are_validated() {
    let sess = session(SandboxMode::Standard);
    let st = only_status(
        &sess,
        "f4",
        Some(ADD_MOV),
        None,
        &DynRungOptions {
            max_insns: Some(64),
            f4_checkpoint_interval: Some(1),
            ..DynRungOptions::default()
        },
    );
    assert!(matches!(st, RungStatus::Pass { .. }), "{st:?}");

    let bad = DynRungOptions {
        max_insns: Some(0),
        ..DynRungOptions::default()
    };
    assert!(
        sess.verify_rungs_with(&rung("f4"), None, None, None, false, &bad)
            .is_err()
    );
    let bad = DynRungOptions {
        f4_checkpoint_interval: Some(0),
        ..DynRungOptions::default()
    };
    assert!(
        sess.verify_rungs_with(&rung("f4"), None, None, None, false, &bad)
            .is_err()
    );
    // Plain `verify_rungs` keeps working and now accepts f3/f4.
    let rep = sess
        .verify_rungs(&rung("f3"), None, None, None, false)
        .expect("verify_rungs f3");
    assert_eq!(rep.outcomes[0].rung, Rung::F3);
}

#[test]
fn cpg_slice_backward_forward_and_bounds() {
    let sess = session(SandboxMode::Standard);
    let mut req = CpgSliceRequest {
        addr: hex(ADD_MOV + 2),
        ..CpgSliceRequest::default()
    };
    let back = sess.extract_cpg_slice(&req).expect("backward slice");
    assert_eq!(back.func_addr, hex(ADD_MOV));
    assert_eq!(back.direction, "backward");
    assert!(!back.seeds.is_empty());
    assert!(!back.nodes.is_empty());

    req.direction = CpgSliceDir::Forward;
    req.func = Some(hex(ADD_MOV));
    let fwd = sess.extract_cpg_slice(&req).expect("forward slice");
    assert_eq!(fwd.direction, "forward");
    assert!(!fwd.nodes.is_empty());

    req.max_hops = Some(0);
    let seeds_only = sess.extract_cpg_slice(&req).expect("seed-only slice");
    assert!(seeds_only.nodes.iter().all(|n| n.hop == 0));

    req.max_hops = Some(10_000);
    assert!(sess.extract_cpg_slice(&req).is_err());

    let missing = CpgSliceRequest {
        addr: "0xdead0000".to_string(),
        ..CpgSliceRequest::default()
    };
    assert!(sess.extract_cpg_slice(&missing).is_err());
    assert_eq!(CpgSliceDir::parse("fwd").unwrap(), CpgSliceDir::Forward);
    assert!(CpgSliceDir::parse("sideways").is_err());
}

fn call_tool(srv: &mut McpServer, id: u64, name: &str, args: Value) -> (Value, bool) {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": { "name": name, "arguments": args }
    });
    let raw = srv
        .handle_request_str(&req.to_string())
        .expect("json-rpc response");
    let resp: Value = serde_json::from_str(&raw).expect("valid json");
    let is_err = resp["result"]["isError"].as_bool().unwrap_or(false);
    let text = resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or("{}");
    let parsed = serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_string()));
    (parsed, is_err)
}

#[test]
fn mcp_query_cpg_slice_and_verify_dynamic_rungs() {
    let ws = AgentWorkspace::new();
    load_into(&ws.active_session());
    let mut srv = McpServer::with_workspace(ws).with_profile(McpProfile::V2Compact);

    let (slice, err) = call_tool(
        &mut srv,
        1,
        "query",
        json!({ "action": "cpg_slice", "addr": hex(ADD_MOV + 2), "direction": "both",
                "max_hops": 2, "compact": false }),
    );
    assert!(!err, "cpg_slice failed: {slice}");
    assert_eq!(slice["func_addr"], hex(ADD_MOV));
    assert_eq!(slice["direction"], "both");
    assert!(slice["nodes"].as_array().is_some_and(|n| !n.is_empty()));

    let (missing, err) = call_tool(&mut srv, 2, "query", json!({ "action": "cpg_slice" }));
    assert!(err, "cpg_slice without addr must fail: {missing}");

    let (rep, err) = call_tool(
        &mut srv,
        3,
        "verify",
        json!({ "action": "rungs", "rungs": ["f3", "f4"], "func": hex(ADD_LEA),
                "cand_func": hex(SUB_BUG), "max_insns": 256,
                "f3_inputs": [{ "args": { "arg0": 9, "arg1": 2 } }], "compact": false }),
    );
    assert!(!err, "verify rungs failed: {rep}");
    let outcomes = rep["outcomes"].as_array().expect("outcomes");
    let f3 = outcomes.iter().find(|o| o["rung"] == "F3").expect("F3");
    assert_eq!(f3["status"], "Fail", "{f3}");
    let f4 = outcomes.iter().find(|o| o["rung"] == "F4").expect("F4");
    assert_eq!(f4["status"], "Pass", "{f4}");
}

#[test]
fn qemu_oracle_is_rejected_under_secure() {
    let sess = session(SandboxMode::Secure);
    let req = RecompOracleRequest {
        binary: PathBuf::from("/bin/true"),
        cases: vec![QemuOracleCase {
            name: "c0".to_string(),
            args: Vec::new(),
            stdin: Vec::new(),
        }],
        ..RecompOracleRequest::default()
    };
    let err = sess
        .verify_recomp_with_oracle_dto(BuildProfile::Faithful, false, &req)
        .expect_err("secure must reject oracle");
    assert!(err.to_string().contains("sandbox violation"), "{err}");

    let open = session(SandboxMode::Standard);
    let empty = RecompOracleRequest::default();
    assert!(
        open.verify_recomp_with_oracle_dto(BuildProfile::Faithful, false, &empty)
            .is_err()
    );
}

// `FidIndex` / BSim / lifted-block migration and payload transform-chain wiring (A2.2/A2.3/A2.6).
#[path = "w14_wire/diff.rs"]
mod diff;
// `SourceMount` tiers, overlay enrichment, and `SocWorkspace` wiring (A3.2/A4.5/A4.6).
#[path = "w14_wire/source_tiers.rs"]
mod source_tiers;

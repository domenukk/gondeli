//! Integration tests for Gate P+ `gndli-agent` wiring, `wasm32` contract gates,
//! `--no-decompile` / `--secure` enforcement on `verify_recomp`, `alloc_mode`, and `#445` MINOR #3.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_agent::{
    AgentError, BuildProfile, DecompilePolicy, DeobfAgent, EmuRunRequest, FrozenBaseSpec,
    McpProfile, McpServer, MutationOp, ProjectSession, SandboxMode, SmtBackend, SourceMountEntry,
    SpecSynthAgent, SpecSynthProbe, TaintConcolicConfig,
};
use gndli_core::{AddressSpaceKind, ArchId, Endianness, Perms, SourceCopyleftKind, SourceRole};
use gndli_loader::{BinaryFormat, LoadOptions};
use gndli_query::{FactStore, FleetIndex};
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

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "gndli_agent_gate_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn mcp_req(srv: &mut McpServer, id: u64, method: &str, params: Value) -> Value {
    let line =
        json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }).to_string();
    serde_json::from_str(&srv.handle_request_str(&line).unwrap()).unwrap()
}

#[test]
fn verify_recomp_enforces_no_decompile_and_secure_and_narrows_schema() {
    let sess = make_toy_session();
    sess.set_decompile_policy(DecompilePolicy::Forbidden)
        .unwrap();

    // Direct API rejected under `--no-decompile`.
    let err = sess
        .verify_recomp(BuildProfile::Faithful, false, None, None)
        .unwrap_err();
    assert!(
        err.to_string()
            .to_ascii_lowercase()
            .contains("no-decompile")
            || matches!(
                err,
                AgentError::Core(gndli_core::ProgramError::PolicyDenied(_))
            ),
        "err={err}"
    );

    // MCP v2 narrows `verify.action` to `["rungs"]` and retains `source.audit_ext`.
    let mut srv = McpServer::with_session(Arc::clone(&sess)).with_profile(McpProfile::V2Compact);
    let list = mcp_req(&mut srv, 1, "tools/list", json!({}));
    let tools = list["result"]["tools"].as_array().unwrap();
    let verify_tool = tools.iter().find(|t| t["name"] == "verify").unwrap();
    assert_eq!(
        verify_tool["inputSchema"]["properties"]["action"]["enum"],
        json!(["rungs"])
    );
    let source_tool = tools.iter().find(|t| t["name"] == "source").unwrap();
    let src_actions: Vec<&str> = source_tool["inputSchema"]["properties"]["action"]["enum"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(src_actions.contains(&"audit_ext"));
    assert!(!src_actions.contains(&"overlay"));

    // MCP `verify { action: "recomp" }` returns `policy_denied`.
    let resp = mcp_req(
        &mut srv,
        2,
        "tools/call",
        json!({ "name": "verify", "arguments": { "action": "recomp", "profile": "c11" } }),
    );
    assert_eq!(resp["result"]["isError"], true);
    let txt = resp["result"]["content"][0]["text"].as_str().unwrap();
    let body: Value = serde_json::from_str(txt).unwrap();
    assert_eq!(body["code"], "policy_denied");

    // Unknown `verify.action` is rejected.
    let bad = mcp_req(
        &mut srv,
        3,
        "tools/call",
        json!({ "name": "verify", "arguments": { "action": "bogus" } }),
    );
    assert_eq!(bad["result"]["isError"], true);

    // `--secure` also rejects `verify_recomp`.
    let sec = make_toy_session();
    sec.set_sandbox_mode(SandboxMode::Secure).unwrap();
    let sec_err = sec
        .verify_recomp(BuildProfile::Rust2024, false, None, None)
        .unwrap_err();
    assert!(
        sec_err.to_string().contains("sandbox violation"),
        "sec_err={sec_err}"
    );
}

#[test]
fn deobf_dyn_taint_concolic_fleet_audit_ext_alloc_mode_and_polyglot() {
    let dir = temp_dir("wiring");
    let sess = make_toy_session();

    // 1. `DeobfAgent::probe_dyn` and MCP `agents.deobf_dyn`.
    let dyn_rep = DeobfAgent::probe_dyn(&sess, Some("0x1000"), false, 64).unwrap();
    assert!(dyn_rep["init_array_pointers"].is_array());
    assert_eq!(dyn_rep["eh_frame_fde_count"], 0);
    assert!(dyn_rep["branchind_slices"].is_array());

    let mut srv = McpServer::with_session(Arc::clone(&sess)).with_profile(McpProfile::V2Compact);
    let mcp_dyn = mcp_req(
        &mut srv,
        10,
        "tools/call",
        json!({ "name": "agents", "arguments": { "action": "deobf_dyn", "func": "0x1000" } }),
    );
    assert_ne!(mcp_dyn["result"]["isError"], true, "mcp_dyn={mcp_dyn}");

    // 2. `taint_concolic` returns `NoEmulator` before emulation, then runs cleanly after `emu_run`.
    let no_emu = sess
        .taint_concolic(
            None,
            None,
            SmtBackend::PureRust,
            &TaintConcolicConfig::default(),
        )
        .unwrap_err();
    assert!(matches!(no_emu, AgentError::NoEmulator), "err={no_emu}");

    let _summary = sess
        .emu_run(EmuRunRequest {
            max_insns: 16,
            reset: true,
            taint: true,
            alloc_mode: Some("redzone".to_string()),
            ..EmuRunRequest::default()
        })
        .unwrap();
    let tc = sess.taint_concolic(
        None,
        None,
        SmtBackend::PureRust,
        &TaintConcolicConfig::default(),
    );
    assert!(tc.is_ok(), "taint_concolic failed: {tc:?}");

    // Invalid `alloc_mode` is rejected.
    assert!(
        sess.emu_run(EmuRunRequest {
            max_insns: 4,
            reset: true,
            alloc_mode: Some("bogus".to_string()),
            ..EmuRunRequest::default()
        })
        .is_err()
    );

    // 3. `FleetIndex` directory query (1-entry store) + MCP `query.fleet` + symlink guard.
    let fleet_dir = dir.join("fleet");
    let mut idx = FleetIndex::open(&fleet_dir).unwrap();
    let store = FactStore::default();
    let _meta = idx.put("sample-a", [0x11u8; 32], &store).unwrap();
    idx.save().unwrap();
    let fq = sess.fleet_query_dir(&fleet_dir, None, true).unwrap();
    assert_eq!(fq["mode"], "fleet_cwe_scan");
    assert_eq!(fq["target_count"], 1);

    let mcp_fq = mcp_req(
        &mut srv,
        11,
        "tools/call",
        json!({
            "name": "query",
            "arguments": { "action": "fleet", "index_dir": fleet_dir.to_str().unwrap(), "cwe_scan": true }
        }),
    );
    assert_ne!(mcp_fq["result"]["isError"], true, "mcp_fq={mcp_fq}");

    // 4. `audit_sources_ext` with R8 mapping + MCP `source.audit_ext` + symlink guard.
    let r8_path = dir.join("mapping.txt");
    fs::write(
        &r8_path,
        "com.example.Foo -> a:\n    1:1:void bar():10 -> b\n",
    )
    .unwrap();
    let ext = sess
        .audit_sources_ext(Some(&r8_path), None, &[], None, None, &[])
        .unwrap();
    assert_eq!(ext["r8_mapping"]["classes"], 1, "ext={ext}");

    let mcp_ext = mcp_req(
        &mut srv,
        12,
        "tools/call",
        json!({
            "name": "source",
            "arguments": { "action": "audit_ext", "r8_mapping": r8_path.to_str().unwrap() }
        }),
    );
    assert_ne!(mcp_ext["result"]["isError"], true, "mcp_ext={mcp_ext}");

    #[cfg(unix)]
    {
        let sec = make_toy_session();
        sec.set_sandbox_mode(SandboxMode::Secure).unwrap();
        let sym_r8 = dir.join("sym_r8.txt");
        std::os::unix::fs::symlink(&r8_path, &sym_r8).unwrap();
        assert!(
            sec.audit_sources_ext(Some(&sym_r8), None, &[], None, None, &[])
                .unwrap_err()
                .to_string()
                .contains("sandbox violation")
        );
        let sym_fleet = dir.join("sym_fleet");
        std::os::unix::fs::symlink(&fleet_dir, &sym_fleet).unwrap();
        assert!(
            sec.fleet_query_dir(&sym_fleet, None, true)
                .unwrap_err()
                .to_string()
                .contains("sandbox violation")
        );
    }

    // 5. Polyglot probe on minimal valid Wasm module (when `polyglot` feature enabled).
    #[cfg(feature = "polyglot")]
    {
        let inspected = gndli_agent::inspect_polyglot_bytes(b"\0asm\x01\0\0\0")
            .expect("wasm magic should be detected")
            .expect("wasm header should inspect cleanly");
        assert_eq!(
            inspected["kind"].as_str().unwrap().to_ascii_lowercase(),
            "wasm"
        );
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn spec_synth_rejects_sleigh_include_before_frozen_base_check() {
    let nop = SpecConstructor {
        table: None,
        display: "nop".into(),
        pattern: "op=0x00".into(),
        actions: None,
        body: String::new(),
    };
    let model = SpecModel {
        name: "bad_include".into(),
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
        extra_lines: vec!["@include \"/etc/passwd\"".into()],
    };
    let probe = SpecSynthProbe {
        frozen_base: Some(FrozenBaseSpec {
            frozen: true,
            base_version: 1,
            base_digest_hex: Some("0".repeat(64)),
            base_constructors: vec![nop],
        }),
        ..SpecSynthProbe::default()
    };
    let report = SpecSynthAgent::validate_spec_model(&model, &probe);
    assert!(!report.passed);
    assert_eq!(report.rungs[0].name, "render");
    assert!(
        report.rungs[0].detail.contains("@include"),
        "detail={}",
        report.rungs[0].detail
    );
}

#[test]
fn review_508_alloc_hooks_shadow_mode_wx_oep_snapshot_and_mounts() {
    // 1. MAJOR #1: `--alloc-mode redzone` populates hooks from symbols and installs breakpoints.
    let sess = Arc::new(ProjectSession::new());
    let mut code = vec![0x01u8; 64]; // `inc_r0` sled
    code[63] = 0x03; // `ret`
    let opts = LoadOptions {
        base_addr: Some(0x1000),
        arch: Some(ArchId::Custom(0)),
        endian: Some(Endianness::Little),
        entry_points: vec![0x1000],
        raw_perms: Perms::RWX,
        format_override: Some(BinaryFormat::Raw),
        ..LoadOptions::default()
    };
    let (_r, _, _) = sess.load_binary_bytes(&code, &opts, false).unwrap();
    let _isa = sess
        .load_isa_slaspec_str("toy", TINY_SLASPEC, CompileConfig::default())
        .unwrap();
    let _m = sess
        .batch_mutate(&[
            MutationOp::SetSymbol {
                addr: "0x1010".to_string(),
                name: "malloc".to_string(),
                kind: None,
                size: None,
            },
            MutationOp::SetSymbol {
                addr: "0x1020".to_string(),
                name: "free".to_string(),
                kind: None,
                size: None,
            },
        ])
        .unwrap();

    // Without `alloc_mode`, no allocator hooks are installed.
    let _s0 = sess
        .emu_run(EmuRunRequest {
            max_insns: 1,
            reset: true,
            ..EmuRunRequest::default()
        })
        .unwrap();
    assert!(sess.emu_alloc_hooks().unwrap().is_empty());

    // MAJOR #2: without `taint: true`, `taint_concolic` reports `shadow_mode == "Off"` + `note`.
    let tc_off = sess
        .taint_concolic(
            None,
            None,
            SmtBackend::PureRust,
            &TaintConcolicConfig::default(),
        )
        .unwrap();
    assert_eq!(tc_off["shadow_mode"], "Off", "tc_off={tc_off}");
    assert!(
        tc_off["note"].is_string(),
        "expected note when shadow Off: {tc_off}"
    );

    // With `alloc_mode: Some("redzone")` and `taint: true`, both hooks+breakpoints AND BitExact shadow are active.
    let mut regs = std::collections::BTreeMap::new();
    let _pr = regs.insert("r0".to_string(), 0);
    let s1 = sess
        .emu_run(EmuRunRequest {
            max_insns: 1,
            reset: true,
            regs,
            taint: true,
            alloc_mode: Some("redzone".to_string()),
            ..EmuRunRequest::default()
        })
        .unwrap();
    assert_eq!(s1.pc, "0x1001");
    assert_eq!(s1.icount, 1);

    let hooks = sess.emu_alloc_hooks().unwrap();
    assert!(
        hooks.contains(&(0x1010, true)),
        "expected malloc hook+breakpoint at 0x1010, got {hooks:?}"
    );
    assert!(
        hooks.contains(&(0x1020, true)),
        "expected free hook+breakpoint at 0x1020, got {hooks:?}"
    );

    let tc_on = sess
        .taint_concolic(
            None,
            None,
            SmtBackend::PureRust,
            &TaintConcolicConfig::default(),
        )
        .unwrap();
    assert_eq!(tc_on["shadow_mode"], "BitExact", "tc_on={tc_on}");
    assert!(tc_on.get("note").is_none(), "unexpected Off note: {tc_on}");

    // 2. MAJOR #3: `deobf_dyn_probe` runs `detect_wx_oep` on a snapshot without mutating live `emu`.
    let dyn_rep = sess.deobf_dyn_probe(None, false, 64).unwrap();
    assert!(dyn_rep["wx_oep"].is_object());
    let s2 = sess
        .emu_run(EmuRunRequest {
            max_insns: 1,
            reset: false,
            regs: std::collections::BTreeMap::new(),
            ..EmuRunRequest::default()
        })
        .unwrap();
    assert_eq!(s2.pc, "0x1002", "deobf_dyn_probe must not advance live PC");
    assert_eq!(s2.icount, 2, "deobf_dyn_probe must not advance live icount");

    // 3. MINOR #1: `audit_sources_ext` inherits previously mounted `inner.source_mounts`.
    let _mounted = sess
        .mount_source(SourceMountEntry {
            id: "app".to_string(),
            root_label: "src".to_string(),
            role: SourceRole::FirstParty,
            license: SourceCopyleftKind::Permissive,
            path_remap: Vec::new(),
        })
        .unwrap();
    let ext = sess
        .audit_sources_ext(None, None, &[], None, None, &[])
        .unwrap();
    assert_eq!(ext["mounted_sources"], 1, "ext={ext}");
}

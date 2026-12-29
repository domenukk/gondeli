// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-6B regression tests for `gndli-agent` security, concurrency, MCP v2, cache, and compat.

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_agent::{
    AgentError, AgentWorkspace, AnalysisPolicy, DecompileAllOptions, EmuRunRequest, McpProfile,
    McpServer, MutationOp, ProjectSession, ResponseBudget, SandboxMode, SessionRegistry,
    SocWorkspace, StaticStdlibMode, sanitize_str, tool_definitions, truncate_json_value,
    v2_tool_definitions,
};
use gndli_core::{
    AddrRange, Address, ArchId, DEFAULT_RAM_SPACE, Endianness, FixupId, FuncId, Function,
    IndirectEdge, Perms, ProgramDb, Provenance, ProvenanceKind, Relocation, Segment, SocTargetNode,
    SocTargetRole, SocTopology, Symbol, SymbolKind, TargetId, TypeDef,
};
use gndli_loader::{LoadOptions, MigrationOptions};
use gndli_sleigh::CompileConfig;
use serde_json::{Value, json};

static DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("gndli-w6-agent-{tag}-{}-{seq}", std::process::id()));
    let _rm = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

const TOY_SLASPEC: &str = r#"
define endian=little;
define alignment=1;
define space ram type=ram_space size=8 default;
define space register type=register_space size=4;
define register offset=0x0 size=8 [ pc sp r0 r1 ];
define token opbyte (8)
    op = (0,7)
;
:nop is op=0x90 { }
:ret is op=0xc3 { return [r0]; }
"#;

fn make_toy_session() -> Arc<ProjectSession> {
    let sess = Arc::new(ProjectSession::new());
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");
    let mut tx = db.begin();
    tx.add_segment(Segment {
        name: ".text".to_string(),
        range: AddrRange::new(DEFAULT_RAM_SPACE, 0x1000, 0x1010).expect("range"),
        perms: Perms::RX,
        file_offset: None,
        initialized_len: 4,
        zero_fill: false,
        bytes: vec![0x90, 0xc3, 0x90, 0xc3].into(),
        provenance: prov.clone(),
    })
    .expect("seg");
    tx.put_function(Function {
        id: FuncId(1),
        entry: Address::new(DEFAULT_RAM_SPACE, 0x1000),
        name: "foo::bar".to_string(),
        size: Some(2),
        signature: None,
        is_noreturn: false,
        is_thunk: false,
        calling_conv: None,
        provenance: prov.clone(),
    })
    .expect("fn1");
    tx.put_function(Function {
        id: FuncId(2),
        entry: Address::new(DEFAULT_RAM_SPACE, 0x1002),
        name: "_start".to_string(),
        size: Some(2),
        signature: None,
        is_noreturn: true,
        is_thunk: false,
        calling_conv: None,
        provenance: prov.clone(),
    })
    .expect("fn2");
    tx.put_symbol(Symbol {
        id: gndli_core::SymbolId(1),
        name: "foo::bar".to_string(),
        addr: Address::new(DEFAULT_RAM_SPACE, 0x1000),
        size: 2,
        kind: SymbolKind::Function,
        ty: None,
        provenance: prov.clone(),
    })
    .expect("sym");
    let _tid = tx.intern_type(TypeDef::Struct {
        name: "MyClass".to_string(),
        fields: Vec::new(),
        size: 8,
        align: 8,
        is_packed: false,
    });
    tx.put_indirect_edge(IndirectEdge {
        from: Address::new(DEFAULT_RAM_SPACE, 0x1000),
        to: Address::new(DEFAULT_RAM_SPACE, 0x2000),
        provenance: prov.clone(),
    })
    .expect("edge");
    tx.put_relocation(Relocation {
        addr: Address::new(DEFAULT_RAM_SPACE, 0x1004),
        size: 8,
        kind: "R_X86_64_64".to_string(),
        target_symbol: None,
        target_addr: Some(Address::new(DEFAULT_RAM_SPACE, 0x2000)),
        addend: 0,
        provenance: prov,
    })
    .expect("reloc");
    let _rev = tx.commit().expect("commit");
    let _r = sess.load_db(db, None).expect("load_db");
    let _isa = sess
        .load_isa_slaspec_str("toy", TOY_SLASPEC, CompileConfig::default())
        .expect("load toy isa");
    sess
}

fn mcp_rpc(srv: &mut McpServer, id: u64, method: &str, params: Value) -> Value {
    let line = serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method,
        "params": params
    }))
    .expect("ser");
    let resp = srv.handle_request_str(&line).expect("resp");
    serde_json::from_str(&resp).expect("de")
}

#[test]
fn sandbox_mode_is_monotonic_everywhere() {
    let sess = Arc::new(ProjectSession::new());
    sess.set_sandbox_mode(SandboxMode::Secure).expect("secure");
    let err = sess
        .set_sandbox_mode(SandboxMode::Standard)
        .expect_err("must reject downgrade");
    assert_eq!(err.code(), "sandbox_violation");

    // AgentWorkspace::insert_session and set_sandbox_mode never downgrade a Secure session.
    let mut ws = AgentWorkspace::new();
    ws.insert_session("sec", Arc::clone(&sess)).expect("insert");
    assert_eq!(sess.sandbox_mode().expect("mode"), SandboxMode::Secure);
    ws.set_sandbox_mode(SandboxMode::Secure);
    ws.set_sandbox_mode(SandboxMode::Standard);
    assert_eq!(ws.sandbox_mode(), SandboxMode::Secure);

    // SocWorkspace::register_target preserves Secure session and rejects downgrade.
    let mut soc = SocWorkspace::new(SocTopology::new("test")).expect("soc");
    soc.register_target(
        SocTargetNode::new(
            TargetId::new("t0").expect("tid"),
            "t0",
            SocTargetRole::default(),
            ArchId::X86_64,
            Endianness::Little,
        ),
        Arc::clone(&sess),
    )
    .expect("reg");
    assert_eq!(sess.sandbox_mode().expect("mode"), SandboxMode::Secure);
    soc.set_sandbox_mode(SandboxMode::Secure).expect("soc sec");
    assert!(soc.set_sandbox_mode(SandboxMode::Standard).is_err());

    // McpServer::with_sandbox never downgrades Secure.
    let srv = McpServer::new()
        .with_sandbox(SandboxMode::Secure)
        .with_sandbox(SandboxMode::Standard);
    assert_eq!(srv.sandbox(), SandboxMode::Secure);
}

#[test]
fn emu_base_u64_max_does_not_overflow_and_taint_uses_single_engine() {
    let sess = make_toy_session();
    // Must not panic on `base + 1` overflow (may return memory fault or Ok depending on MMU).
    let res = sess.emu_run(EmuRunRequest {
        raw_bytes: Some(vec![0x90]),
        base: Some(u64::MAX),
        max_insns: 1,
        reset: true,
        linux_user: Some(false),
        ..EmuRunRequest::default()
    });
    let _res = res;

    // `taint: true` enables BitExact shadow without attaching duplicate SharedTaintTracker.
    let summary = sess
        .emu_run(EmuRunRequest {
            max_insns: 1,
            reset: true,
            taint: true,
            linux_user: Some(false),
            ..EmuRunRequest::default()
        })
        .expect("emu_run taint");
    assert_eq!(summary.taint_sinks, 0);
}

#[test]
fn ensure_idle_enforced_under_lock_on_mutators() {
    let sess = make_toy_session();
    let view = sess.view().expect("view");
    let diff =
        gndli_loader::diff_programs_bsim(&view, &view, &gndli_loader::BsimDiffOptions::default());
    let _guard = sess.acquire_active_guard();

    assert!(
        sess.batch_mutate(&[MutationOp::SetComment {
            addr: "0x1000".to_string(),
            text: "hi".to_string(),
            key: None,
        }])
        .is_err()
    );
    assert!(
        sess.load_binary_bytes(&[0x90], &LoadOptions::default(), false)
            .is_err()
    );
    assert!(
        sess.load_db(ProgramDb::new(ArchId::X86_64, Endianness::Little), None)
            .is_err()
    );
    assert!(sess.import_c_header("typedef int t_i32;", None).is_err());
    assert!(
        sess.import_type_archive_bytes(b"typedef int t_i32;", None)
            .is_err()
    );
    assert!(
        sess.migrate_from(&view, &diff, &MigrationOptions::default(), false)
            .is_err()
    );
    // Dry-run migrate is read-only and remains allowed.
    assert!(
        sess.migrate_from(&view, &diff, &MigrationOptions::default(), true)
            .is_ok()
    );
    assert!(sess.symbiosis_commit(false).is_err());
    assert!(sess.apply_fixup_and_reload(FixupId(1), None, None).is_err());
}

#[test]
fn session_registry_concurrent_locking_and_symlink_lock_rejection() {
    let dir = temp_dir("reg");
    let path = dir.join("registry.json");
    let reg = Arc::new(SessionRegistry::new(&path));
    let mut handles = Vec::new();
    for i in 0..8usize {
        let r = Arc::clone(&reg);
        handles.push(std::thread::spawn(move || {
            r.register_auto_port(&format!("target-{i}"), i as u32, None, 0)
                .expect("register")
        }));
    }
    let mut ports = BTreeSet::new();
    for h in handles {
        let entry = h.join().expect("join");
        assert!(ports.insert(entry.port), "duplicate port {}", entry.port);
    }
    assert_eq!(reg.list().expect("list").len(), 8);

    #[cfg(unix)]
    {
        let dir2 = temp_dir("reg_sym");
        let real = dir2.join("real.lock");
        fs::write(&real, b"").expect("write");
        let reg_path = dir2.join("reg.json");
        let lock_path = dir2.join("reg.json.lock");
        std::os::unix::fs::symlink(&real, &lock_path).expect("symlink");
        let reg2 = SessionRegistry::new(&reg_path);
        assert!(reg2.register_auto_port("t", 1, None, 0).is_err());
        let _rm = fs::remove_dir_all(&dir2);
    }
    let _rm = fs::remove_dir_all(&dir);
}

#[test]
fn gisa_file_path_not_created_as_directory_and_packed_cache_and_load_opts() {
    let dir = temp_dir("cache");
    let gisa_file = dir.join("x86_64.gisa");
    let sess = ProjectSession::with_paths(None, Some(gisa_file.clone()));
    let _rev = sess
        .load_db(ProgramDb::new(ArchId::X86_64, Endianness::Little), None)
        .expect("load");
    // Missing sleigh_dir returns Err, and must NOT create a directory named `x86_64.gisa/`.
    let _isa = sess.ensure_isa();
    assert!(
        !gisa_file.is_dir(),
        "must not create dir named x86_64.gisa/"
    );

    // PackedShardCache wiring.
    assert!(!sess.is_packed_lift_cache_active().expect("active"));
    let shard_dir = dir.join("shards");
    sess.enable_packed_lift_cache(&shard_dir, Some(4))
        .expect("enable packed");
    assert!(sess.is_packed_lift_cache_active().expect("active"));
    let _saved = sess.save_lift_cache().expect("save");
    sess.set_lift_cache_dir(None).expect("clear");
    assert!(!sess.is_packed_lift_cache_active().expect("active"));

    // StaticStdlibMode + sys_virtio_gpu_framebuffer default.
    sess.set_static_stdlib_mode(StaticStdlibMode::Extern)
        .expect("mode");
    assert!(sess.sys_virtio_gpu_framebuffer().expect("gpu").is_none());

    // load_binary_file applies options.type_archive_paths.
    let bin = dir.join("raw.bin");
    let hdr = dir.join("defs.h");
    fs::write(&bin, [0x90u8, 0xc3]).expect("bin");
    fs::write(&hdr, "typedef unsigned int w6_custom_u32;").expect("hdr");
    let opts = LoadOptions {
        arch: Some(ArchId::X86_64),
        endian: Some(Endianness::Little),
        base_addr: Some(0x1000),
        type_archive_paths: vec![hdr],
        ..LoadOptions::default()
    };
    let (_rep, _, _) = sess
        .load_binary_file(&bin, &opts, false)
        .expect("load_file");
    let view = sess.view().expect("view");
    let has_ty = view.types().iter().any(|(_, td)| match td {
        TypeDef::Typedef { name, .. } => name == "w6_custom_u32",
        _ => false,
    });
    assert!(has_ty, "expected type_archive_paths header to be imported");

    let _rm = fs::remove_dir_all(&dir);
}

#[test]
fn disasm_policy_pcode_gating_resources_budget_and_shrink_cursor() {
    let sess = make_toy_session();
    let policy = AnalysisPolicy {
        decompile: gndli_agent::DecompilePolicy::Allowed,
        allow_ir_output: true,
        allow_disasm: false,
    };
    sess.set_analysis_policy(policy).expect("policy");
    let mut srv = McpServer::with_session(Arc::clone(&sess))
        .with_profile(McpProfile::V2Compact)
        .with_budget(ResponseBudget::new(4096, 8192));

    // Unknown disasm action rejected (not falling through to disasm).
    let bad = mcp_rpc(
        &mut srv,
        1,
        "tools/call",
        json!({"name": "disasm", "arguments": {"action": "bogus", "addr": "0x1000"}}),
    );
    assert_eq!(bad["result"]["isError"], true, "bad={bad}");

    // P-Code output omits mnemonic/operands/bytes when allow_disasm=false.
    let pcode = mcp_rpc(
        &mut srv,
        2,
        "tools/call",
        json!({"name": "disasm", "arguments": {"action": "pcode", "addr": "0x1000", "count": 1}}),
    );
    let inner_txt = pcode["result"]["content"][0]["text"].as_str().expect("txt");
    let inner: Value = serde_json::from_str(inner_txt).expect("json");
    let inst0 = &inner["structured"]["instructions"][0];
    assert!(inst0.get("mnemonic").is_none(), "leaked mnemonic: {inst0}");
    assert!(inst0.get("operands").is_none(), "leaked operands: {inst0}");
    assert!(inst0.get("bytes").is_none(), "leaked bytes: {inst0}");

    // resources/read enforces max_bytes and Deflate-D.
    let rr = mcp_rpc(
        &mut srv,
        3,
        "resources/read",
        json!({"uri": "gondeli://project/info", "max_bytes": 180, "compact": true}),
    );
    let rr_line = serde_json::to_string(&rr).expect("ser");
    assert!(
        rr_line.len() <= 200,
        "expected budgeted resources/read: {rr_line}"
    );

    // shrink_array_field lo == 0 sets next_cursor = null instead of looping.
    let huge_item = "x".repeat(500);
    let page = json!({
        "items": [{"blob": huge_item}],
        "total": 10,
        "next_cursor": "1",
        "truncated": false
    });
    let shrunk = truncate_json_value(page, 120);
    assert!(shrunk["next_cursor"].is_null(), "loop cursor: {shrunk}");
    assert_eq!(shrunk["truncated"], true);

    // Emit-rust / wavefront exemption filtering check + no stale `decomp_cache_has_rust`.
    let dec_c = sess
        .decompile_function_with_format(FuncId(1), false)
        .expect("dec_c");
    assert!(
        dec_c.rs_code.is_empty(),
        "expected empty rs_code for C-only"
    );
    let dec_rs_before = sess.decompile_function(FuncId(1)).expect("dec_rs_before");
    assert!(
        !dec_rs_before.rs_code.is_empty(),
        "expected populated rs_code before C-only wavefront"
    );
    let all_no_crt = sess
        .decompile_program_wavefront(DecompileAllOptions {
            emit_rust: false,
            include_crt: false,
        })
        .expect("wavefront");
    assert!(!all_no_crt.contains_key(&Address::new(DEFAULT_RAM_SPACE, 0x1002)));
    let dec_rs_after = sess.decompile_function(FuncId(1)).expect("dec_rs_after");
    assert!(
        !dec_rs_after.rs_code.is_empty(),
        "C-only wavefront must not leave stale decomp_cache_has_rust returning empty rs_code"
    );

    // Non-string lua_script is rejected with invalid_argument in Standard mode too.
    let mut std_srv =
        McpServer::with_session(make_toy_session()).with_profile(McpProfile::V2Compact);
    let bad_lua = mcp_rpc(
        &mut std_srv,
        4,
        "tools/call",
        json!({"name": "emu", "arguments": {"action": "run", "lua_script": 123}}),
    );
    assert_eq!(bad_lua["result"]["isError"], true, "bad_lua={bad_lua}");
    assert!(
        bad_lua["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .contains("invalid_argument"),
        "bad_lua={bad_lua}"
    );

    // diff use_lifted=true with no ISA returns an explicit error instead of silent empty map.
    let no_isa_a = Arc::new(ProjectSession::with_paths(
        Some(PathBuf::from("/nonexistent-sleigh-w6")),
        None,
    ));
    let _r1 = no_isa_a
        .load_db(ProgramDb::new(ArchId::X86_64, Endianness::Little), None)
        .expect("a");
    let no_isa_b = Arc::new(ProjectSession::with_paths(
        Some(PathBuf::from("/nonexistent-sleigh-w6")),
        None,
    ));
    let _r2 = no_isa_b
        .load_db(ProgramDb::new(ArchId::X86_64, Endianness::Little), None)
        .expect("b");
    let mut ws_no_isa = AgentWorkspace::from_session(no_isa_a);
    ws_no_isa.insert_session("b", no_isa_b).expect("ins");
    let mut srv_no_isa = McpServer::with_workspace(ws_no_isa).with_profile(McpProfile::V2Compact);
    let lift_err = mcp_rpc(
        &mut srv_no_isa,
        5,
        "tools/call",
        json!({"name": "diff", "arguments": {"target_a": "default", "target_b": "b", "mode": "bsim", "use_lifted": true}}),
    );
    assert_eq!(lift_err["result"]["isError"], true, "lift_err={lift_err}");
}

#[test]
fn schemas_ghidra_compat_hints_and_sanitize() {
    assert_eq!(v2_tool_definitions().len(), 16);
    let flat = tool_definitions();
    let arr = flat.as_array().expect("flat array");
    assert_eq!(arr.len(), 31);
    for t in arr {
        assert!(
            t["inputSchema"]["properties"].get("compact").is_some(),
            "missing compact on {}",
            t["name"]
        );
        if t["name"] == "sys_boot" {
            let boards = t["inputSchema"]["properties"]["board"]["enum"]
                .as_array()
                .expect("boards");
            assert!(boards.iter().any(|b| b == "x86_64_pc"));
        }
    }
    for t in v2_tool_definitions() {
        let name = t["name"].as_str().unwrap_or("");
        if name == "export" || name == "patch" {
            let props = t["inputSchema"]["properties"].as_object().expect("props");
            for forbidden in ["path", "out", "output"] {
                assert!(!props.contains_key(forbidden), "{name} exposes {forbidden}");
            }
        }
    }

    // Profile-aware exhaustive hints.
    let v2_h = AgentError::NoProjectLoaded
        .hint_for_profile(McpProfile::V2Compact)
        .expect("v2");
    let full_h = AgentError::NoProjectLoaded
        .hint_for_profile(McpProfile::Full)
        .expect("full");
    let gc_h = AgentError::NoProjectLoaded
        .hint_for_profile(McpProfile::GhidraCompat)
        .expect("gc");
    assert!(v2_h.contains("project"));
    assert!(full_h.contains("load_binary"));
    assert!(gc_h.contains("load_program"));
    assert!(AgentError::LockPoisoned("x".into()).hint().is_some());
    assert!(AgentError::Io(std::io::Error::other("x")).hint().is_some());

    // ghidra-compat routes.
    let sess = make_toy_session();
    let mut srv = McpServer::with_session(sess).with_profile(McpProfile::GhidraCompat);
    let cls = mcp_rpc(
        &mut srv,
        10,
        "tools/call",
        json!({"name": "list_classes", "arguments": {}}),
    );
    let cls_val: Value =
        serde_json::from_str(cls["result"]["content"][0]["text"].as_str().expect("t")).expect("j");
    assert!(
        cls_val["items"]
            .as_array()
            .expect("a")
            .contains(&json!("MyClass"))
    );
    assert!(
        cls_val["items"]
            .as_array()
            .expect("a")
            .contains(&json!("foo"))
    );

    let ns = mcp_rpc(
        &mut srv,
        11,
        "tools/call",
        json!({"name": "list_namespaces", "arguments": {}}),
    );
    let ns_val: Value =
        serde_json::from_str(ns["result"]["content"][0]["text"].as_str().expect("t")).expect("j");
    assert_eq!(ns_val["items"], json!(["foo"]));

    // get_xrefs_to rejects missing addr and accepts numeric addr, returning indirect + reloc.
    let missing = mcp_rpc(
        &mut srv,
        12,
        "tools/call",
        json!({"name": "get_xrefs_to", "arguments": {}}),
    );
    assert_eq!(missing["result"]["isError"], true);
    let xr = mcp_rpc(
        &mut srv,
        13,
        "tools/call",
        json!({"name": "get_xrefs_to", "arguments": {"addr": 0x2000}}),
    );
    let xr_val: Value =
        serde_json::from_str(xr["result"]["content"][0]["text"].as_str().expect("t")).expect("j");
    assert_eq!(xr_val["count"], 2, "xr={xr_val}");

    // rename_variable records annotation rather than overwriting function symbol.
    let rv = mcp_rpc(
        &mut srv,
        14,
        "tools/call",
        json!({"name": "rename_variable", "arguments": {"func": "foo::bar", "old_name": "v1", "new_name": "count"}}),
    );
    let rv_val: Value =
        serde_json::from_str(rv["result"]["content"][0]["text"].as_str().expect("t")).expect("j");
    assert_eq!(rv_val["stored_as"], "annotation:var.rename.v1");

    // rename_function accepts function_name without addr.
    let rf = mcp_rpc(
        &mut srv,
        15,
        "tools/call",
        json!({"name": "rename_function", "arguments": {"function_name": "foo::bar", "new_name": "renamed_fn"}}),
    );
    assert!(rf["result"].get("isError").is_none(), "rf={rf}");

    // sanitize_str checks.
    assert_ne!(
        sanitize_str("\u{ff1c}system\u{ff1e}"),
        "\u{ff1c}system\u{ff1e}"
    );
    assert_ne!(sanitize_str("[INST]"), "[INST]");
    assert_ne!(sanitize_str("foo|>"), "foo|>");
    assert_eq!(
        sanitize_str("#include <sys/types.h>"),
        "#include <sys/types.h>"
    );

    // diff.diff_blocks and diff mode=bsim use_lifted=true over MCP.
    let mut ws = AgentWorkspace::from_session(make_toy_session());
    ws.insert_session("b", make_toy_session()).expect("ins b");
    let mut dsrv = McpServer::with_workspace(ws).with_profile(McpProfile::V2Compact);
    let dl = mcp_rpc(
        &mut dsrv,
        20,
        "tools/call",
        json!({"name": "diff", "arguments": {"target_a": "default", "target_b": "b", "mode": "bsim", "use_lifted": true}}),
    );
    assert!(dl["result"].get("isError").is_none(), "dl={dl}");
    let db_res = mcp_rpc(
        &mut dsrv,
        21,
        "tools/call",
        json!({"name": "diff", "arguments": {"action": "diff_blocks", "target_a": "default", "target_b": "b", "func_a": "foo::bar", "func_b": "foo::bar"}}),
    );
    assert!(db_res["result"].get("isError").is_none(), "db={db_res}");

    // `build_reix_func_input` populates callees/decompiled_c when ISA is present.
    let reix_sess = make_toy_session();
    let ri = reix_sess
        .build_reix_func_input("default", FuncId(1), true)
        .expect("reix input");
    assert!(ri.callees.contains(&"0x2000".to_string()), "ri={ri:?}");
    assert!(ri.decompiled_c.is_some(), "expected decompiled_c");
}

#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
#[test]
fn mcp_vcs_actions_work_and_respect_secure_mode() {
    use gndli_agent::{JjProjectRepo, VcsIdentity};

    let dir = temp_dir("mcp_vcs");
    let _repo =
        JjProjectRepo::init(&dir, "demo".to_string(), VcsIdentity::default()).expect("init vcs");
    let sess = make_toy_session();
    let ws = AgentWorkspace::from_session(sess).with_project_dir(Some(dir.clone()));
    let mut srv = McpServer::with_workspace(ws).with_profile(McpProfile::V2Compact);

    let committed = mcp_rpc(
        &mut srv,
        40,
        "tools/call",
        json!({"name": "project", "arguments": {"action": "vcs_commit", "message": "initial"}}),
    );
    assert!(
        committed["result"].get("isError").is_none(),
        "c={committed}"
    );

    let log = mcp_rpc(
        &mut srv,
        41,
        "tools/call",
        json!({"name": "project", "arguments": {"action": "vcs_log", "limit": 5}}),
    );
    assert!(log["result"].get("isError").is_none(), "log={log}");
    let log_body: Value =
        serde_json::from_str(log["result"]["content"][0]["text"].as_str().expect("t")).expect("j");
    assert!(
        log_body["count"].as_u64().unwrap_or(0) >= 1,
        "log={log_body}"
    );

    let bm = mcp_rpc(
        &mut srv,
        42,
        "tools/call",
        json!({"name": "project", "arguments": {"action": "vcs_bookmarks"}}),
    );
    assert!(bm["result"].get("isError").is_none(), "bm={bm}");

    let rec = mcp_rpc(
        &mut srv,
        43,
        "tools/call",
        json!({"name": "project", "arguments": {"action": "vcs_recover"}}),
    );
    assert!(rec["result"].get("isError").is_none(), "rec={rec}");

    let mut sec_srv = McpServer::with_workspace(
        AgentWorkspace::from_session(make_toy_session()).with_project_dir(Some(dir.clone())),
    )
    .with_profile(McpProfile::V2Compact)
    .with_sandbox(SandboxMode::Secure);
    let denied = mcp_rpc(
        &mut sec_srv,
        44,
        "tools/call",
        json!({"name": "project", "arguments": {"action": "vcs_commit", "message": "nope"}}),
    );
    assert_eq!(denied["result"]["isError"], true, "denied={denied}");

    // MAJOR #1a: `--tools` omitting `ToolGroup::Decomp` blocks `project.vcs_diff(include_decomp: true)`.
    let mut no_decomp_groups = BTreeSet::new();
    let _g = no_decomp_groups.insert(gndli_agent::ToolGroup::Core);
    let mut restricted_srv = McpServer::with_workspace(
        AgentWorkspace::from_session(make_toy_session()).with_project_dir(Some(dir.clone())),
    )
    .with_profile(McpProfile::V2Compact)
    .with_tool_groups(Some(no_decomp_groups));
    let diff_denied = mcp_rpc(
        &mut restricted_srv,
        45,
        "tools/call",
        json!({
            "name": "project",
            "arguments": {"action": "vcs_diff", "rev_a": "@-", "rev_b": "@", "include_decomp": true}
        }),
    );
    assert_eq!(diff_denied["result"]["isError"], true, "dd={diff_denied}");
    assert!(
        diff_denied["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .contains("policy_denied"),
        "dd={diff_denied}"
    );

    // MAJOR #1b: `--secure` rejects symlink `sleigh_dir` on `project.vcs_diff` and symlink `.gndli/jj`.
    #[cfg(unix)]
    {
        let real_sd = temp_dir("real_sd");
        let link_sd = dir.join("sleigh_link");
        std::os::unix::fs::symlink(&real_sd, &link_sd).expect("symlink sd");
        let sd_denied = mcp_rpc(
            &mut sec_srv,
            46,
            "tools/call",
            json!({
                "name": "project",
                "arguments": {
                    "action": "vcs_diff",
                    "rev_a": "@",
                    "rev_b": "@",
                    "include_ir": true,
                    "sleigh_dir": link_sd.to_string_lossy()
                }
            }),
        );
        assert_eq!(sd_denied["result"]["isError"], true, "sd={sd_denied}");
        assert!(
            sd_denied["result"]["content"][0]["text"]
                .as_str()
                .unwrap_or("")
                .contains("sandbox_violation"),
            "sd={sd_denied}"
        );
        let _rm_sd = fs::remove_dir_all(&real_sd);

        let sym_proj = temp_dir("sym_proj");
        fs::create_dir_all(sym_proj.join(".gndli")).expect("mkdir .gndli");
        std::os::unix::fs::symlink(dir.join(".gndli/jj"), sym_proj.join(".gndli/jj"))
            .expect("symlink jj");
        let jj_denied = mcp_rpc(
            &mut sec_srv,
            47,
            "tools/call",
            json!({
                "name": "project",
                "arguments": {
                    "action": "vcs_status",
                    "project_dir": sym_proj.to_string_lossy()
                }
            }),
        );
        assert_eq!(jj_denied["result"]["isError"], true, "jj={jj_denied}");
        assert!(
            jj_denied["result"]["content"][0]["text"]
                .as_str()
                .unwrap_or("")
                .contains("sandbox_violation"),
            "jj={jj_denied}"
        );
        let _rm_sp = fs::remove_dir_all(&sym_proj);
    }

    let _rm = fs::remove_dir_all(&dir);
}

#[cfg(feature = "lua")]
#[test]
fn mcp_lua_emu_hooks_and_secure_rejection_and_raii_cleanup() {
    let sess = make_toy_session();
    let mut srv = McpServer::with_session(Arc::clone(&sess)).with_profile(McpProfile::V2Compact);

    // Inline Lua hook runs on MCP emu.run and prints.
    let ok = mcp_rpc(
        &mut srv,
        30,
        "tools/call",
        json!({
            "name": "emu",
            "arguments": {
                "action": "run",
                "max_insns": 2,
                "reset": true,
                "linux_user": false,
                "lua_script": "print('hello-mcp-lua')"
            }
        }),
    );
    assert!(ok["result"].get("isError").is_none(), "ok={ok}");
    let body: Value =
        serde_json::from_str(ok["result"]["content"][0]["text"].as_str().expect("t")).expect("j");
    assert!(
        body["lua"]["output"]
            .as_str()
            .unwrap_or("")
            .contains("hello-mcp-lua"),
        "body={body}"
    );

    // Lua runtime error in hook triggers RAII cleanup and leaves emulator usable.
    let bad = mcp_rpc(
        &mut srv,
        31,
        "tools/call",
        json!({
            "name": "emu",
            "arguments": {
                "action": "run",
                "max_insns": 2,
                "reset": true,
                "linux_user": false,
                "lua_script": "gndli.on_code(0x1000, function() error('boom') end)"
            }
        }),
    );
    assert_eq!(bad["result"]["isError"], true, "bad={bad}");
    // Subsequent plain emu run still works cleanly.
    let after = sess
        .emu_run(EmuRunRequest {
            max_insns: 1,
            reset: true,
            linux_user: Some(false),
            ..EmuRunRequest::default()
        })
        .expect("after lua err");
    assert_eq!(after.icount, 1);

    // `--secure` allows inline Lua (and `lua_memfs`) under non-JIT `--features lua`, while
    // rejecting `lua-jit` builds and rejecting host-file `lua_path` over MCP.
    let mut sec_srv = McpServer::with_session(make_toy_session())
        .with_profile(McpProfile::V2Compact)
        .with_sandbox(SandboxMode::Secure);
    let sec_inline = mcp_rpc(
        &mut sec_srv,
        32,
        "tools/call",
        json!({
            "name": "emu",
            "arguments": {
                "action": "run",
                "max_insns": 1,
                "reset": true,
                "linux_user": false,
                "lua_memfs": true,
                "lua_script": "local f = io.open('t.txt', 'wb'); f:write('ok-memfs'); f:close(); local r = io.open('t.txt', 'rb'); print(r:read('a')); r:close()"
            }
        }),
    );
    #[cfg(not(feature = "lua-jit"))]
    {
        assert!(
            sec_inline["result"].get("isError").is_none(),
            "sec_inline={sec_inline}"
        );
        let body: Value = serde_json::from_str(
            sec_inline["result"]["content"][0]["text"]
                .as_str()
                .expect("t"),
        )
        .expect("j");
        assert!(
            body["lua"]["output"]
                .as_str()
                .unwrap_or("")
                .contains("ok-memfs"),
            "body={body}"
        );
        assert_eq!(body["lua"]["execution_mode"], "Interpreter");
    }
    #[cfg(feature = "lua-jit")]
    {
        assert_eq!(
            sec_inline["result"]["isError"], true,
            "sec_inline={sec_inline}"
        );
        assert!(
            sec_inline["result"]["content"][0]["text"]
                .as_str()
                .unwrap_or("")
                .contains("sandbox_violation"),
            "sec_inline={sec_inline}"
        );
    }

    let denied_path = mcp_rpc(
        &mut sec_srv,
        33,
        "tools/call",
        json!({
            "name": "emu",
            "arguments": {
                "action": "run",
                "max_insns": 1,
                "lua_path": "/etc/passwd"
            }
        }),
    );
    assert_eq!(
        denied_path["result"]["isError"], true,
        "denied_path={denied_path}"
    );
    assert!(
        denied_path["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .contains("sandbox_violation"),
        "denied_path={denied_path}"
    );
}

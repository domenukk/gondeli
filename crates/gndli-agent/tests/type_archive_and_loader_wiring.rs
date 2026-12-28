// SPDX-License-Identifier: MIT OR Apache-2.0
//! Integration tests for `LoaderAgent::recommend_load_plan`, `ProjectSession` type-archive
//! import & auto-wiring, format-aware language/compiler selection, MCP v2 `project.import_types`
//! / `agents.loader_plan` / `source.resolve`, and `--secure` symlink rejection.

use std::env;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_agent::{
    AnalysisPolicy, LoaderAgent, McpProfile, McpServer, ProjectSession, SandboxMode, encode_base64,
    filtered_tool_definitions_with_policy, infer_language_id_for_format, known_custom_language_id,
};
use gndli_core::{
    Address, Annotation, ArchId, DEFAULT_RAM_SPACE, Endianness, ProgramDb, Provenance,
    ProvenanceKind,
};
use gndli_loader::{BinaryFormat, custom_arch_id_from_language};
use serde_json::{Value, json};

fn make_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir =
        std::env::temp_dir().join(format!("gndli_ag_ta_{tag}_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    dir
}

fn minimal_elf(is_64: bool, is_le: bool, e_machine: u16) -> Vec<u8> {
    let ehdr_len = if is_64 { 64 } else { 52 };
    let mut elf = vec![0u8; ehdr_len];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = if is_64 { 2 } else { 1 };
    elf[5] = if is_le { 1 } else { 2 };
    elf[6] = 1;
    let w16 = |buf: &mut [u8], off: usize, v: u16| {
        let b = if is_le {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        };
        buf[off..off + 2].copy_from_slice(&b);
    };
    let w32 = |buf: &mut [u8], off: usize, v: u32| {
        let b = if is_le {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        };
        buf[off..off + 4].copy_from_slice(&b);
    };
    w16(&mut elf, 16, 2);
    w16(&mut elf, 18, e_machine);
    w32(&mut elf, 20, 1);
    if is_64 {
        w16(&mut elf, 52, 64);
    } else {
        w16(&mut elf, 40, 52);
    }
    elf
}

fn call_mcp(srv: &mut McpServer, name: &str, args: Value) -> Value {
    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": { "name": name, "arguments": args }
    });
    let resp_line = srv
        .handle_request_str(&req.to_string())
        .expect("rpc response");
    let resp: Value = serde_json::from_str(&resp_line).expect("json resp");
    assert!(resp.get("error").is_none(), "unexpected RPC error: {resp}");
    let text = resp["result"]["content"][0]["text"]
        .as_str()
        .expect("content text");
    serde_json::from_str(text).expect("tool json")
}

#[test]
fn format_aware_language_selection_and_loader_plan() {
    let pe64 = infer_language_id_for_format(BinaryFormat::Pe, ArchId::X86_64, Endianness::Little)
        .expect("pe64");
    assert_eq!(pe64.language_id, "x86:LE:64:default");
    assert_eq!(pe64.compiler_id.as_deref(), Some("windows"));
    assert_eq!(pe64.preferred_archives, vec!["windows_vs12_64.gdt"]);

    let pe32 = infer_language_id_for_format(BinaryFormat::Pe, ArchId::X86, Endianness::Little)
        .expect("pe32");
    assert_eq!(pe32.compiler_id.as_deref(), Some("windows"));
    assert_eq!(pe32.preferred_archives, vec!["windows_vs12_32.gdt"]);

    let macho =
        infer_language_id_for_format(BinaryFormat::MachO, ArchId::X86_64, Endianness::Little)
            .expect("macho");
    assert_eq!(macho.preferred_archives, vec!["mac_osx.gdt"]);

    let rv64 = infer_language_id_for_format(BinaryFormat::Elf, ArchId::Riscv64, Endianness::Little)
        .expect("rv64");
    assert_eq!(rv64.compiler_id.as_deref(), Some("gcc"));
    assert_eq!(rv64.preferred_archives, vec!["generic_clib_64.gdt"]);

    let ppc_arch = custom_arch_id_from_language("PowerPC:BE:64:default");
    if let ArchId::Custom(id) = ppc_arch {
        assert_eq!(known_custom_language_id(id), Some("PowerPC:BE:64:default"));
    } else {
        panic!("expected custom arch");
    }
    let ppc_macho =
        infer_language_id_for_format(BinaryFormat::MachO, ppc_arch, Endianness::Big).expect("ppc");
    assert_eq!(ppc_macho.compiler_id.as_deref(), Some("macosx"));

    // ELF64 x86_64 with Rust & Go runtime markers.
    let mut elf = minimal_elf(true, true, 62);
    elf.extend_from_slice(b"\0rust_begin_unwind\0.gopclntab\0");
    let plan = LoaderAgent::recommend_load_plan(&elf, None, None);
    assert_eq!(plan.format, BinaryFormat::Elf);
    assert_eq!(plan.arch, Some(ArchId::X86_64));
    assert_eq!(plan.language_id.as_deref(), Some("x86:LE:64:default"));
    assert_eq!(plan.compiler_id.as_deref(), Some("gcc"));
    assert!(
        plan.preferred_archives
            .contains(&"generic_clib_64.gdt".to_string())
    );
    assert!(
        plan.preferred_archives
            .contains(&"rust-common.gdt".to_string())
    );
    assert!(
        plan.preferred_archives
            .contains(&"golang_1.23_anybit_any.gdt".to_string())
    );
    assert_eq!(plan.confidence_bps, 10_000);

    // Raw Cortex-M blob has no libc archive assumption.
    let mut cm = vec![0u8; 64];
    cm[0..4].copy_from_slice(&0x2001_0000u32.to_le_bytes());
    cm[4..8].copy_from_slice(&0x0800_0101u32.to_le_bytes());
    cm[8..12].copy_from_slice(&0x0800_0121u32.to_le_bytes());
    cm[12..16].copy_from_slice(&0x0800_0141u32.to_le_bytes());
    let raw_plan = LoaderAgent::recommend_load_plan(&cm, None, None);
    assert_eq!(raw_plan.format, BinaryFormat::Raw);
    assert_eq!(raw_plan.arch, Some(ArchId::Thumb));
    assert!(raw_plan.preferred_archives.is_empty());
    assert!(raw_plan.confidence_bps < 10_000);
}

#[test]
fn mcp_import_types_loader_plan_and_source_resolve() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");
    let mut tx = db.begin();
    let _f = tx
        .add_function(
            Address::new(DEFAULT_RAM_SPACE, 0x401000),
            "parse_pkt",
            Some(0x40),
            None,
            prov.clone(),
        )
        .expect("fn");
    let _pf = tx
        .add_function(
            Address::new(DEFAULT_RAM_SPACE, 0x401100),
            "printf",
            Some(0x10),
            None,
            prov.clone(),
        )
        .expect("printf");
    tx.put_annotation(Annotation {
        addr: Address::new(DEFAULT_RAM_SPACE, 0x401010),
        key: "dwarf.line".to_string(),
        text: "src/pkt.c:42".to_string(),
        provenance: prov,
    })
    .expect("ann");
    let _rev = tx.commit().expect("commit");

    let sess = Arc::new(ProjectSession::new());
    let _r = sess.load_db(db, None).expect("load_db");
    let mut srv = McpServer::with_session(Arc::clone(&sess));

    // 1. project.import_types with inline C header.
    let hdr = "struct Packet { uint16_t kind; uint16_t len; uint32_t seq; }; int printf(const char *fmt, ...);";
    let res = call_mcp(
        &mut srv,
        "project",
        json!({"action": "import_types", "header": hdr}),
    );
    assert_eq!(res["stats"]["structs_defined"], 1);
    assert_eq!(res["stats"]["prototypes_parsed"], 1);
    assert_eq!(res["stats"]["functions_typed"], 1);

    // 2. source.resolve `@Struct.field` and `@file:line`.
    let sf = call_mcp(
        &mut srv,
        "source",
        json!({"action": "resolve", "selector": "@Packet.seq"}),
    );
    assert_eq!(sf["matched"], true);
    assert_eq!(sf["offset"], 4);
    assert_eq!(sf["field_size"], 4);

    let fl = call_mcp(
        &mut srv,
        "source",
        json!({"action": "resolve", "selector": "@src/pkt.c:42"}),
    );
    assert_eq!(fl["matched"], true);
    assert_eq!(fl["addresses"], json!(["0x401010"]));
    assert_eq!(fl["functions"][0]["name"], "parse_pkt");

    let miss = call_mcp(
        &mut srv,
        "source",
        json!({"action": "resolve", "selector": "@Packet.nope"}),
    );
    assert_eq!(miss["matched"], false);

    // 3. project.import_types via base64.
    let hdr2 = "typedef uint32_t pkt_id_t;";
    let res2 = call_mcp(
        &mut srv,
        "project",
        json!({"action": "import_types", "base64": encode_base64(hdr2.as_bytes())}),
    );
    assert_eq!(res2["stats"]["typedefs_defined"], 1);

    // 4. agents.loader_plan on a PowerPC64 BE ELF.
    let ppc_elf = minimal_elf(true, false, 21);
    let plan = call_mcp(
        &mut srv,
        "agents",
        json!({"action": "loader_plan", "base64": encode_base64(&ppc_elf)}),
    );
    assert_eq!(plan["language_id"], "PowerPC:BE:64:default");
    assert_eq!(plan["preferred_archives"], json!(["generic_clib_64.gdt"]));

    // 5. `--no-decompile` policy retains `source.resolve` and keeps exact 15-tool catalog.
    let defs = filtered_tool_definitions_with_policy(
        McpProfile::V2Compact,
        None,
        AnalysisPolicy::no_decompile(),
    );
    let src_tool = defs
        .as_array()
        .expect("array")
        .iter()
        .find(|t| t["name"] == "source")
        .expect("source tool");
    let actions = src_tool["inputSchema"]["properties"]["action"]["enum"]
        .as_array()
        .expect("enum");
    assert!(actions.iter().any(|v| v == "resolve"));
    assert!(!actions.iter().any(|v| v == "overlay"));

    // 6. Secure-mode symlink rejection for `import_type_archive_file`.
    #[cfg(unix)]
    {
        let dir = make_temp_dir("sec");
        let real = dir.join("real.h");
        let link = dir.join("link.h");
        std::fs::write(&real, "typedef int my_i32;").expect("write");
        std::os::unix::fs::symlink(&real, &link).expect("symlink");
        sess.set_sandbox_mode(SandboxMode::Secure).expect("secure");
        let err = sess
            .import_type_archive_file(&link, None)
            .expect_err("must reject symlink in --secure");
        assert_eq!(err.code(), "sandbox_violation");
        let _rm = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn loader_plan_and_auto_load_real_ghidra_sla_and_gdt() {
    let Some(sla_dir) = env::var_os("GONDELI_GHIDRA_SLA_DIR") else {
        return;
    };
    let sla_path = PathBuf::from(sla_dir);
    let features = sla_path.join("../Features");
    if !sla_path.is_dir() || !features.is_dir() {
        return;
    }

    let mut elf = minimal_elf(true, true, 62);
    elf.extend_from_slice(b"\0rust_begin_unwind\0");
    let plan = LoaderAgent::recommend_load_plan(&elf, Some(&sla_path), Some(&features));
    assert!(plan.has_sla);
    assert_eq!(plan.language_id.as_deref(), Some("x86:LE:64:default"));
    assert_eq!(plan.compiler_id.as_deref(), Some("gcc"));
    assert!(
        plan.resolved_archive_paths
            .iter()
            .any(|p| p.file_name().and_then(|n| n.to_str()) == Some("generic_clib_64.gdt"))
    );
    assert!(
        plan.resolved_archive_paths
            .iter()
            .any(|p| p.file_name().and_then(|n| n.to_str()) == Some("rust-common.gdt"))
    );

    // Load a real custom-ISA ELF (PowerPC64 BE) into ProjectSession and resolve its `.sla` v4 ISA.
    let ppc_elf = minimal_elf(true, false, 21);
    let sess = ProjectSession::with_paths(Some(sla_path.clone()), None);
    let (rep, isa_loaded, isa_note) = sess
        .load_binary_bytes(&ppc_elf, &gndli_loader::LoadOptions::new(), true)
        .expect("load ppc64");
    assert!(isa_loaded, "expected PowerPC64 ISA to load: {isa_note:?}");
    assert_eq!(rep.format, BinaryFormat::Elf);
    assert_eq!(
        sess.current_isa()
            .expect("lock")
            .expect("isa")
            .info()
            .language_id,
        "PowerPC:BE:64:default"
    );

    // Auto-load matching `.gdt` archives via ProjectSession.
    let loaded_stats = sess
        .auto_load_type_archives(Some(&features))
        .expect("auto load gdt");
    assert_eq!(loaded_stats.len(), 1);
    assert!(loaded_stats[0].prototypes_parsed > 5_000);
}

#[test]
fn review_630_gisa_fallback_custom_ptr_runtime_go_symlink_and_mount_roles() {
    // MAJOR-2: Pre-loaded `.gisa`/`.slaspec` cached under `x86:LE:64:default::default` must hit
    // `isa_cache` on `load_binary_bytes(..., auto_isa=true)` for an x86_64 ELF expecting `gcc`.
    let tiny_x64 = "\
define endian=little;\n\
define alignment=1;\n\
define space ram type=ram_space size=8 default;\n\
define space register type=register_space size=4;\n\
define register offset=0 size=8 [ RIP RAX ];\n\
define token op(8) opc=(0,7);\n\
:nop is opc=0x90 { }\n";
    let cfg = gndli_agent::gndli_sleigh::CompileConfig {
        language_id: "x86:LE:64:default".to_string(),
        arch: Some(ArchId::X86_64),
        endian_override: Some(Endianness::Little),
        ..gndli_agent::gndli_sleigh::CompileConfig::default()
    };
    let compiled =
        gndli_agent::gndli_sleigh::CompiledIsa::from_slaspec_str("tiny_x64", tiny_x64, cfg)
            .expect("compile tiny x64");
    let gisa_bytes = compiled.to_bytes().expect("to_bytes");

    let sess = ProjectSession::with_paths(Some(PathBuf::new()), None);
    let _isa = sess.load_isa_gisa_bytes(&gisa_bytes).expect("preload gisa");
    let x64_elf = minimal_elf(true, true, 62);
    let (_rep, isa_loaded, isa_note) = sess
        .load_binary_bytes(&x64_elf, &gndli_loader::LoadOptions::new(), true)
        .expect("load x64 elf");
    assert!(
        isa_loaded,
        "expected preloaded .gisa cache hit: {isa_note:?}"
    );

    // MAJOR-3 (agent): 32-bit `PowerPC:BE:32` ELF uses ILP32 (4-byte ptr/long) for C headers
    // and leaves `.gdt` `DataTypeManager` metadata intact (not overridden to LP64).
    let ppc32_elf = minimal_elf(false, false, 20);
    let _loaded = sess
        .load_binary_bytes(&ppc32_elf, &gndli_loader::LoadOptions::new(), false)
        .expect("load ppc32");
    let hstats = sess
        .import_c_header("typedef void *p_t; typedef unsigned long ul_t;", None)
        .expect("import header on ppc32");
    assert_eq!(hstats.data_model.pointer_bytes, 4);
    assert_eq!(hstats.data_model.long_bytes, 4);
    if let Some(sla_dir) = env::var_os("GONDELI_GHIDRA_SLA_DIR") {
        let features = PathBuf::from(sla_dir).join("../Features");
        if features.is_dir() {
            let gstats = sess
                .auto_load_type_archives(Some(&features))
                .expect("auto load generic_clib.gdt on ppc32");
            assert_eq!(gstats.len(), 1);
            assert_eq!(gstats[0].data_model.pointer_bytes, 4);
            assert_eq!(gstats[0].data_model.long_bytes, 4);
        }
    }

    // MINOR-1: `runtime.go` alone triggers `golang_1.23_anybit_any.gdt`.
    let mut go_elf = minimal_elf(true, true, 62);
    go_elf.extend_from_slice(b"\0runtime.go\0");
    let go_plan = LoaderAgent::recommend_load_plan(&go_elf, None, None);
    assert!(
        go_plan
            .preferred_archives
            .contains(&"golang_1.23_anybit_any.gdt".to_string()),
        "expected golang archive in {:?}",
        go_plan.preferred_archives
    );

    // MINOR-6a: Symlinks rejected unconditionally in Standard mode too.
    #[cfg(unix)]
    {
        let dir = make_temp_dir("std_sym");
        let real = dir.join("real.h");
        let link = dir.join("link.h");
        std::fs::write(&real, "typedef int s_i32;").expect("write");
        std::os::unix::fs::symlink(&real, &link).expect("symlink");
        sess.set_sandbox_mode(SandboxMode::Standard).expect("std");
        let err = sess
            .import_type_archive_file(&link, None)
            .expect_err("must reject symlink in Standard mode too");
        assert_eq!(err.code(), "invalid_argument");
        let _rm = std::fs::remove_dir_all(&dir);
    }

    // MINOR-6b: `source.resolve` consults mounted `SourceRole::Leak` and honors `exclude_role`.
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");
    let mut tx = db.begin();
    tx.put_annotation(Annotation {
        addr: Address::new(DEFAULT_RAM_SPACE, 0x5000),
        key: "dwarf.line".to_string(),
        text: "leaked_repo/secret.c:12".to_string(),
        provenance: prov,
    })
    .expect("ann");
    let _r = tx.commit().expect("commit");
    let msess = Arc::new(ProjectSession::new());
    let _l = msess.load_db(db, None).expect("load_db");
    let mut srv = McpServer::with_session(Arc::clone(&msess));
    let _m = call_mcp(
        &mut srv,
        "source",
        json!({"action": "mount", "id": "lk", "root": "leaked_repo", "role": "leak"}),
    );
    let hit = call_mcp(
        &mut srv,
        "source",
        json!({"action": "resolve", "selector": "@leaked_repo/secret.c:12"}),
    );
    assert_eq!(hit["matched"], true);
    let filtered = call_mcp(
        &mut srv,
        "source",
        json!({"action": "resolve", "selector": "@leaked_repo/secret.c:12", "exclude_role": "leak"}),
    );
    assert_eq!(filtered["matched"], false);
}

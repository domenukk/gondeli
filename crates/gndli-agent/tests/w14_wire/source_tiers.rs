// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-14A wiring tests: scoped source audits with Tier-A/Tier-B/alignment/layout/JNI stages
//! (`A3.2`, `C3`), decompile-gated overlay enrichment (`A4.5`), and `SocWorkspace` topology
//! commands (`A4.6`).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_agent::{
    DecompilePolicy, DexNativeArg, DwarfLineArg, JniLinkInput, McpProfile, McpServer, MutationOp,
    OverlayEnrichRequest, ProjectSession, RegisteredNativeArg, SandboxMode, SourceAlignArg,
    SourceAuditScope, SourceStructLayout, SourceTierRequest, SourceTierStage, TierAInput,
    TierBRequest, TtdRegSnapshotArg, WatchBadgeArg,
};
use gndli_core::{
    AddrRange, Address, ArchId, Confidence, DEFAULT_RAM_SPACE, Endianness, FieldDef, Perms,
    ProgramDb, Provenance, ProvenanceKind, Segment, SourceRole, TypeDef,
};
use serde_json::{Value, json};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("gndli-w14-src-{tag}-{}-{n}", std::process::id()));
    let _rm = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn toy_session() -> Arc<ProjectSession> {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::new(ProvenanceKind::Loader, Confidence::MAX, 1, "test").expect("prov");
    let mut tx = db.begin();
    tx.add_segment(
        Segment::new(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x100).expect("range"),
            Perms::READ | Perms::EXECUTE,
            ".text",
            Some(0),
            false,
            vec![0x90u8; 0x100],
            prov.clone(),
        )
        .expect("seg"),
    )
    .expect("add text");
    let _f1 = tx
        .add_function(
            Address::new(DEFAULT_RAM_SPACE, 0x1000),
            "target_fn",
            Some(0x20),
            None,
            prov.clone(),
        )
        .expect("fn");
    let _f2 = tx
        .add_function(
            Address::new(DEFAULT_RAM_SPACE, 0x1040),
            "Java_com_example_Crypto_check",
            Some(0x10),
            None,
            prov,
        )
        .expect("jni fn");
    let i32_t = tx
        .intern_type(TypeDef::Int {
            bits: 32,
            signed: true,
        })
        .expect("i32");
    let cfg = tx.declare_struct("cfg");
    tx.define_struct(
        cfg,
        vec![
            FieldDef {
                name: "a".to_string(),
                offset: 0,
                ty: i32_t,
            },
            FieldDef {
                name: "b".to_string(),
                offset: 4,
                ty: i32_t,
            },
        ],
        8,
        4,
        false,
    )
    .expect("define cfg");
    let _rev = tx.commit().expect("commit");
    let sess = Arc::new(ProjectSession::new());
    let _rev = sess.load_db(db, None).expect("load_db");
    sess
}

/// Writes `src/vuln.c` under a fresh root and tags `0x1000` with a compile-time DWARF line.
fn source_fixture(sess: &ProjectSession, tag: &str) -> PathBuf {
    let root = temp_dir(tag);
    let src = root.join("src");
    std::fs::create_dir_all(&src).expect("mkdir src");
    std::fs::write(
        src.join("vuln.c"),
        "void f(int *p) {\n    if (p == NULL) return;\n    *p = 1;\n}\n",
    )
    .expect("write vuln.c");
    let _out = sess
        .apply_mutation(&MutationOp::SetComment {
            addr: "0x1000".to_string(),
            text: "/build/orig/src/vuln.c:2".to_string(),
            key: Some("dwarf.line".to_string()),
        })
        .expect("dwarf.line");
    root
}

fn remap() -> Vec<(String, String)> {
    vec![("/build/orig".to_string(), String::new())]
}

#[test]
fn scoped_audit_c3_remap_and_scope_gating() {
    let sess = toy_session();
    let root = source_fixture(&sess, "scope");

    // C3: the compile-time path is remapped, so the source hint links to the DWARF PC.
    let mut req = SourceTierRequest::new(&root, SourceRole::FirstParty);
    req.path_remap = remap();
    let both = sess.source_audit_tiers_dto(&req).expect("both");
    assert_eq!(both.scope, SourceAuditScope::Both);
    assert_eq!(both.audit.files_scanned, 1);
    assert!(
        both.hints_verified >= 1,
        "remap must verify hints: {both:?}"
    );
    let ta = both.tiers.tier_a.as_ref().expect("tier-a ran");
    assert_eq!(ta.binary_dwarf_records, 1);
    assert_eq!(ta.stats.spans_inserted, 1);
    assert_eq!(ta.stats.rejected_paths, 0);
    assert!(both.tiers.skipped_stages.is_empty());

    // Without the remap the absolute compile path escapes the root: unverified + rejected.
    let plain = sess
        .source_audit_tiers_dto(&SourceTierRequest::new(&root, SourceRole::FirstParty))
        .expect("plain");
    assert_eq!(plain.hints_verified, 0);
    assert_eq!(
        plain
            .tiers
            .tier_a
            .as_ref()
            .expect("tier-a")
            .stats
            .rejected_paths,
        1
    );

    // `--scope binary` never reads the source tree.
    req.scope = SourceAuditScope::Binary;
    let bin = sess.source_audit_tiers_dto(&req).expect("binary");
    assert_eq!(bin.audit.files_scanned, 0);
    assert_eq!(bin.audit.hints_collected, 0);
    assert!(bin.tiers.tier_a.is_none());
    for stage in [
        SourceTierStage::SourceWalk,
        SourceTierStage::TierA,
        SourceTierStage::Alignment,
        SourceTierStage::JniLink,
    ] {
        assert!(bin.tiers.skipped_stages.contains(&stage), "{stage:?}");
    }

    // `--scope source` walks sources + Tier-A but skips binary comparisons.
    req.scope = SourceAuditScope::Source;
    let src = sess.source_audit_tiers_dto(&req).expect("source");
    assert_eq!(src.audit.files_scanned, 1);
    assert_eq!(src.audit.functions_audited, 0);
    assert!(src.tiers.tier_a.is_some());
    assert!(
        src.tiers
            .skipped_stages
            .contains(&SourceTierStage::BinaryAudit)
    );
    assert!(
        src.tiers
            .skipped_stages
            .contains(&SourceTierStage::LayoutDrift)
    );

    // Legacy DTO entry point keeps `both` semantics.
    let legacy = sess
        .audit_sources_with_remap_dto(&root, SourceRole::FirstParty, None, &[], remap())
        .expect("legacy");
    assert_eq!(legacy.files_scanned, 1);
    let _rm = std::fs::remove_dir_all(&root);
}

#[test]
fn tier_a_alignment_layout_drift_and_jni_linking() {
    let sess = toy_session();
    let root = source_fixture(&sess, "tiers");
    let mut req = SourceTierRequest::new(&root, SourceRole::FirstParty);
    req.path_remap = remap();
    req.tier_a = Some(TierAInput {
        dwarf_lines: vec![DwarfLineArg {
            pc: "0x1040".to_string(),
            file: "/build/orig/src/jni.c".to_string(),
            line: 7,
            col: 3,
        }],
        ..TierAInput::default()
    });
    req.align = vec![
        SourceAlignArg::parse_cli("/build/orig/src/vuln.c:2=target_fn").expect("align"),
        SourceAlignArg::parse_cli("/build/orig/src/vuln.c:3=target_fn").expect("align"),
        SourceAlignArg::parse_cli("/build/orig/src/jni.c:7=0x1040").expect("align"),
    ];
    let layouts: Vec<SourceStructLayout> = serde_json::from_value(json!([
        {"name": "cfg", "fields": [{"name": "a", "offset": 0, "size": 4},
                                   {"name": "b", "offset": 4, "size": 4}],
         "size": 8, "unverified_source": false},
        {"name": "cfg", "fields": [{"name": "b", "offset": 8, "size": null}],
         "size": null, "unverified_source": false},
        {"name": "nope", "fields": [{"name": "x", "offset": 0, "size": null}],
         "size": null, "unverified_source": false}
    ]))
    .expect("layouts");
    req.layouts = layouts;
    req.jni = Some(JniLinkInput {
        dex_methods: vec![
            DexNativeArg {
                class_name: "com.example.Crypto".to_string(),
                method_name: "check".to_string(),
                descriptor: "()Z".to_string(),
                file: None,
                line: 0,
                role: None,
            },
            DexNativeArg {
                class_name: "com.example.Crypto".to_string(),
                method_name: "reg".to_string(),
                descriptor: "()V".to_string(),
                file: None,
                line: 0,
                role: Some("first_party".to_string()),
            },
        ],
        registered: vec![RegisteredNativeArg {
            class_name: "com/example/Crypto".to_string(),
            method_name: "reg".to_string(),
            descriptor: "()V".to_string(),
            fn_ptr: "0x1080".to_string(),
        }],
    });
    let res = sess.source_audit_tiers_dto(&req).expect("tiers");
    let ta = res.tiers.tier_a.as_ref().expect("tier-a");
    assert_eq!(ta.supplied_records, 1);
    assert_eq!(ta.stats.spans_inserted, 2);

    let statuses: Vec<String> = res
        .tiers
        .alignments
        .iter()
        .map(|a| format!("{:?}", a.status))
        .collect();
    assert_eq!(
        statuses,
        ["VerifiedExact", "Inconclusive", "VerifiedExact"],
        "{:?}",
        res.tiers.alignments
    );
    assert_eq!(
        res.tiers.alignments[0].matched_pc.as_deref(),
        Some("0x1000")
    );

    let layout_status: Vec<String> = res
        .tiers
        .layouts
        .iter()
        .map(|l| format!("{:?}", l.report.status))
        .collect();
    assert_eq!(layout_status, ["VerifiedExact", "Drifted", "Inconclusive"]);

    assert_eq!(res.tiers.jni_links.len(), 2, "{:?}", res.tiers.jni_links);
    let check = res
        .tiers
        .jni_links
        .iter()
        .find(|l| l.method_name == "check")
        .expect("static link");
    assert_eq!(check.native_addr, "0x1040");
    assert_eq!(
        check.native_symbol.as_deref(),
        Some("Java_com_example_Crypto_check")
    );
    let reg = res
        .tiers
        .jni_links
        .iter()
        .find(|l| l.method_name == "reg")
        .expect("RegisterNatives link");
    assert_eq!(reg.native_addr, "0x1080");

    // Path traversal in an alignment request is rejected (confined by the audit mount).
    let mut bad = SourceTierRequest::new(&root, SourceRole::FirstParty);
    bad.align = vec![SourceAlignArg {
        file: "../../etc/passwd".to_string(),
        line: 1,
        func: "target_fn".to_string(),
        unverified_source: false,
    }];
    assert!(sess.source_audit_tiers_dto(&bad).is_err());
    assert!(SourceAlignArg::parse_cli("nofile=fn").is_err());
    assert!(SourceAlignArg::parse_cli("f.c:0=fn").is_err());
    let _rm = std::fs::remove_dir_all(&root);
}

fn write_compile_commands(root: &Path) -> PathBuf {
    let path = root.join("compile_commands.json");
    std::fs::write(
        &path,
        r#"[{"directory": "/sandbox/src", "file": "src/vuln.c", "arguments": ["/bin/true"]}]"#,
    )
    .expect("write compile_commands.json");
    path
}

#[test]
fn tier_b_is_opt_in_and_rejected_under_secure() {
    let sess = toy_session();
    let root = source_fixture(&sess, "tierb");
    let cc = write_compile_commands(&root);

    // Without explicit opt-in: fail closed.
    let mut req = SourceTierRequest::new(&root, SourceRole::FirstParty);
    req.tier_b = Some(TierBRequest {
        compile_commands: cc.clone(),
        allow_untrusted_build: false,
    });
    let err = sess
        .source_audit_tiers_dto(&req)
        .expect_err("opt-in required");
    assert!(err.to_string().contains("--allow-tier-b"), "{err}");

    // With opt-in on a standard host: entries are parsed and run (or fail closed without bwrap).
    req.tier_b = Some(TierBRequest {
        compile_commands: cc.clone(),
        allow_untrusted_build: true,
    });
    let ok = sess.source_audit_tiers_dto(&req).expect("tier-b standard");
    let tb = ok.tiers.tier_b.as_ref().expect("tier-b report");
    assert_eq!(tb.entries_total, 1);
    assert_eq!(tb.entries_run, 1);
    assert!(tb.cleanup_error.is_none());
    let entry = &tb.entries[0];
    assert_eq!(entry.file, "src/vuln.c");
    assert!(entry.ok || entry.error.is_some() || entry.exit_code.is_some());

    // `--secure`: hard-rejected before any subprocess or file parsing.
    sess.set_sandbox_mode(SandboxMode::Secure).expect("secure");
    let err = sess
        .source_audit_tiers_dto(&req)
        .expect_err("secure rejects tier-b");
    assert!(err.to_string().contains("sandbox violation"), "{err}");

    // Secure sessions still run the read-only tiers.
    req.tier_b = None;
    req.path_remap = remap();
    let sec = sess
        .source_audit_tiers_dto(&req)
        .expect("secure read-only tiers");
    assert!(sec.hints_verified >= 1);
    let _rm = std::fs::remove_dir_all(&root);
}

fn call_tool(srv: &mut McpServer, id: u64, name: &str, args: Value) -> (Value, bool) {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": {"name": name, "arguments": args}
    });
    let raw = srv
        .handle_request_str(&req.to_string())
        .expect("expected response");
    let resp: Value = serde_json::from_str(&raw).expect("valid JSON-RPC response");
    let result = resp.get("result").expect("tools/call result");
    let is_err = result
        .get("isError")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let text = result["content"][0]["text"]
        .as_str()
        .expect("content[0].text");
    let parsed = serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_string()));
    (parsed, is_err)
}

#[test]
fn mcp_source_audit_tiers_and_overlay_enrich_policy() {
    let sess = toy_session();
    let root = source_fixture(&sess, "mcp");
    let root_s = root.to_string_lossy().into_owned();
    let mut srv = McpServer::with_session(Arc::clone(&sess)).with_profile(McpProfile::V2Compact);
    let (res, err) = call_tool(
        &mut srv,
        1,
        "source",
        json!({
            "action": "audit_tiers",
            "root": root_s,
            "path_remap": [["/build/orig", ""]],
            "scope": "both",
            "align": [{"file": "/build/orig/src/vuln.c", "line": 2, "func": "target_fn"}],
            "layouts": [{"name": "cfg", "fields": [{"name": "a", "offset": 0, "size": 4}],
                         "size": 8, "unverified_source": false}],
            "jni": {"dex_methods": [{"class_name": "com.example.Crypto", "method_name": "check",
                                     "descriptor": "()Z"}]}
        }),
    );
    assert!(!err, "audit_tiers failed: {res}");
    assert_eq!(res["scope"], "both");
    assert_eq!(res["files_scanned"], 1);
    assert_eq!(res["tiers"]["alignments"][0]["status"], "VerifiedExact");
    assert_eq!(res["tiers"]["layouts"][0]["status"], "VerifiedExact");
    assert_eq!(res["tiers"]["jni_links"][0]["native_addr"], "0x1040");

    let (bin, err) = call_tool(
        &mut srv,
        2,
        "source",
        json!({"action": "audit_tiers", "root": root_s, "scope": "binary"}),
    );
    assert!(!err, "binary scope failed: {bin}");
    assert_eq!(bin["files_scanned"], 0);

    // `allow_tier_b` without secure but without a database file fails on read, not policy.
    let (missing, err) = call_tool(
        &mut srv,
        3,
        "source",
        json!({"action": "audit_tiers", "root": root_s, "compile_commands": "cc.json"}),
    );
    assert!(
        err,
        "compile_commands without allow_tier_b must fail: {missing}"
    );
    assert!(missing.to_string().contains("allow-tier-b"), "{missing}");

    // `--secure` MCP server: Tier-B hard-rejected.
    let mut secure = McpServer::with_session(Arc::clone(&sess))
        .with_profile(McpProfile::V2Compact)
        .with_sandbox(SandboxMode::Secure);
    let (denied, err) = call_tool(
        &mut secure,
        4,
        "source",
        json!({"action": "audit_tiers", "root": root_s, "allow_tier_b": true}),
    );
    assert!(err, "secure tier-b must fail: {denied}");
    assert!(denied.to_string().contains("sandbox violation"), "{denied}");

    // `--no-decompile`: overlay_enrich fails closed at both the MCP and the session layer.
    let mut nodecomp = McpServer::with_session(Arc::clone(&sess))
        .with_profile(McpProfile::V2Compact)
        .with_decompile_policy(DecompilePolicy::Forbidden);
    let (blocked, err) = call_tool(
        &mut nodecomp,
        5,
        "source",
        json!({"action": "overlay_enrich", "func": "target_fn", "previous_code": ""}),
    );
    assert!(err, "overlay_enrich must be blocked: {blocked}");
    let blocked_s = blocked.to_string().to_ascii_lowercase();
    assert!(blocked_s.contains("decompil"), "{blocked}");
    let session_err = sess
        .source_overlay_enriched_dto("target_fn", &OverlayEnrichRequest::default())
        .expect_err("session-level fail closed");
    assert!(
        session_err
            .to_string()
            .to_ascii_lowercase()
            .contains("decompil"),
        "{session_err}"
    );
    let _rm = std::fs::remove_dir_all(&root);
}

fn minimal_elf64_x86_64(code: &[u8]) -> Vec<u8> {
    let hdr_len = 64 + 56;
    let mut elf = vec![0u8; hdr_len + code.len()];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    elf[5] = 1;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&2u16.to_le_bytes());
    elf[18..20].copy_from_slice(&62u16.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&0x0040_0078u64.to_le_bytes());
    elf[32..40].copy_from_slice(&64u64.to_le_bytes());
    elf[52..54].copy_from_slice(&64u16.to_le_bytes());
    elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    elf[56..58].copy_from_slice(&1u16.to_le_bytes());
    elf[64..68].copy_from_slice(&1u32.to_le_bytes());
    elf[68..72].copy_from_slice(&5u32.to_le_bytes());
    elf[80..88].copy_from_slice(&0x0040_0000u64.to_le_bytes());
    elf[88..96].copy_from_slice(&0x0040_0000u64.to_le_bytes());
    let len = elf.len() as u64;
    elf[96..104].copy_from_slice(&len.to_le_bytes());
    elf[104..112].copy_from_slice(&len.to_le_bytes());
    elf[112..120].copy_from_slice(&0x1000u64.to_le_bytes());
    elf[hdr_len..].copy_from_slice(code);
    elf
}

fn sleigh_dir() -> Option<PathBuf> {
    std::env::var_os("GONDELI_SLEIGH_DIR")
        .or_else(|| std::env::var_os("GONDELI_GHIDRA_SLA_DIR"))
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
}

#[test]
fn overlay_enrich_applies_diff_badges_and_ttd_regs_when_decompile_allowed() {
    let Some(sla) = sleigh_dir() else {
        return;
    };
    let cache = temp_dir("overlay-cache");
    let sess = ProjectSession::with_paths(Some(sla), Some(cache.clone()));
    // mov eax, 1 ; ret
    let elf = minimal_elf64_x86_64(&[0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3]);
    let _rep = sess
        .load_binary_bytes(&elf, &gndli_loader::LoadOptions::default(), true)
        .expect("load elf");
    let entry = "0x400078";
    let req = OverlayEnrichRequest {
        previous_code: Some(String::new()),
        watch_badges: vec![WatchBadgeArg {
            label: "eax".to_string(),
            addr: entry.to_string(),
            value_hex: "0x1".to_string(),
            size: 4,
        }],
        ttd_regs: vec![TtdRegSnapshotArg {
            addr: entry.to_string(),
            regs: [("RAX".to_string(), "0x1".to_string())]
                .into_iter()
                .collect(),
        }],
    };
    let dto = sess
        .source_overlay_enriched_dto(entry, &req)
        .expect("overlay_enrich");
    assert!(dto.diffed);
    assert!(dto.line_count > 0);
    assert!(
        dto.lines
            .iter()
            .all(|l| l.diff_marker == Some(gndli_agent::DiffMarker::Added))
    );
    let entry_lines = dto
        .lines
        .iter()
        .filter(|l| l.addrs.iter().any(|a| a == entry))
        .count();
    assert_eq!(dto.badged_lines, entry_lines);
    assert_eq!(dto.ttd_reg_lines, entry_lines);
    for l in dto.lines.iter().filter(|l| !l.ttd_regs.is_empty()) {
        assert_eq!(l.ttd_regs.get("RAX").map(String::as_str), Some("0x1"));
    }

    // Oversized badge widths are rejected before decompilation.
    let bad = OverlayEnrichRequest {
        watch_badges: vec![WatchBadgeArg {
            label: "huge".to_string(),
            addr: entry.to_string(),
            value_hex: "0x0".to_string(),
            size: 0,
        }],
        ..OverlayEnrichRequest::default()
    };
    assert!(sess.source_overlay_enriched_dto(entry, &bad).is_err());

    // Tightening to `--no-decompile` afterwards fails closed.
    sess.set_decompile_policy(DecompilePolicy::Forbidden)
        .expect("forbid");
    assert!(sess.source_overlay_enriched_dto(entry, &req).is_err());
    let _rm = std::fs::remove_dir_all(&cache);
}

#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
#[test]
fn soc_workspace_init_add_target_resolve_and_secure_rejections() {
    use gndli_agent::{
        SocAddTargetRequest, soc_workspace_add_target, soc_workspace_init, soc_workspace_resolve,
    };
    use gndli_core::SocTargetRole;

    let dir = temp_dir("ws");
    let project = dir.join("proj");
    let bin = dir.join("fw.elf");
    std::fs::write(&bin, minimal_elf64_x86_64(&[0x90, 0xc3])).expect("write elf");

    // Writes are rejected under `--secure` before touching the filesystem.
    let err = soc_workspace_init(&project, "soc", SandboxMode::Secure).expect_err("secure init");
    assert!(err.to_string().contains("sandbox violation"), "{err}");
    assert!(!project.exists());

    let init = soc_workspace_init(&project, "soc", SandboxMode::Standard).expect("init");
    assert_eq!(init.name, "soc");
    assert_eq!(init.targets, 0);

    let req = SocAddTargetRequest {
        project: &project,
        id: "fw",
        binary: &bin,
        label: Some("Firmware"),
        role: SocTargetRole::Bootloader,
        base_addr: None,
        entry_point: None,
    };
    let err = soc_workspace_add_target(&req, SandboxMode::Secure).expect_err("secure add");
    assert!(err.to_string().contains("sandbox violation"), "{err}");
    let added = soc_workspace_add_target(&req, SandboxMode::Standard).expect("add-target");
    assert_eq!(added.targets, 1);
    assert_eq!(added.target.id, "fw");
    assert_eq!(added.target.arch, ArchId::X86_64);
    assert_eq!(added.target.role, SocTargetRole::Bootloader);
    assert!(added.target.image_digest.is_some());
    assert!(soc_workspace_add_target(&req, SandboxMode::Standard).is_err());

    // Resolution is read-only and allowed under `--secure`.
    let resolved =
        soc_workspace_resolve(&project, "fw:0x400078", SandboxMode::Secure).expect("resolve");
    assert_eq!(resolved.target.id, "fw");
    assert_eq!(resolved.offset, "0x400078");
    assert_eq!(resolved.offset_from_base.as_deref(), Some("0x78"));
    assert!(!resolved.session_attached);
    assert!(soc_workspace_resolve(&project, "ghost:0x10", SandboxMode::Standard).is_err());
    assert!(soc_workspace_resolve(&project, "no-colon", SandboxMode::Standard).is_err());
    let _rm = std::fs::remove_dir_all(&dir);
}

#[cfg(not(all(feature = "vcs-jj", not(target_arch = "wasm32"))))]
#[test]
fn soc_workspace_fails_cleanly_without_vcs_jj() {
    let dir = temp_dir("ws-nojj");
    let err = gndli_agent::soc_workspace_init(&dir, "soc", SandboxMode::Standard)
        .expect_err("unsupported");
    assert!(
        err.to_string()
            .contains(gndli_agent::SOC_WORKSPACE_UNSUPPORTED),
        "{err}"
    );
    let err = gndli_agent::soc_workspace_resolve(&dir, "fw:0x10", SandboxMode::Standard)
        .expect_err("unsupported");
    assert!(err.to_string().contains("vcs-jj"), "{err}");
    let _rm = std::fs::remove_dir_all(&dir);
}

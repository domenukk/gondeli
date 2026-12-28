// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-14A CLI wiring tests for scoped `project source-audit` tiers (`A3.2`) and
//! `project workspace init|add-target|resolve` (`A4.6`), including `--secure` rejections.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_agent::SourceAuditScope;
use gndli_cli::args::{CliCommand, ProjectAction, parse_args};
use gndli_cli::args_ws::WorkspaceSubcmd;
use gndli_cli::error::{EXIT_OK, EXIT_RUNTIME, EXIT_USAGE};
use gndli_cli::run_with_io;
use gndli_core::SocTargetRole;
use serde_json::Value;

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "gndli_w14_src_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn minimal_elf64(code: &[u8]) -> Vec<u8> {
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

fn run(argv: &[&str]) -> (i32, String, String) {
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_with_io(argv.iter().copied(), &mut out, &mut err);
    (
        code,
        String::from_utf8_lossy(&out).into_owned(),
        String::from_utf8_lossy(&err).into_owned(),
    )
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn source_audit_tier_flags_parse_and_validate() {
    match parse_args([
        "project",
        "source-audit",
        "a.elf",
        "--root",
        "src",
        "--scope",
        "source",
        "--tier-a",
        "t.json",
        "--layouts",
        "l.json",
        "--jni",
        "j.json",
        "--align",
        "src/a.c:3=main",
        "--allow-tier-b",
        "--compile-commands",
        "cc.json",
    ])
    .unwrap()
    {
        CliCommand::Project(ProjectAction::SourceAudit { tiers, .. }) => {
            assert_eq!(tiers.scope, SourceAuditScope::Source);
            assert_eq!(tiers.tier_a, Some(PathBuf::from("t.json")));
            assert_eq!(tiers.layouts, Some(PathBuf::from("l.json")));
            assert_eq!(tiers.jni, Some(PathBuf::from("j.json")));
            assert_eq!(tiers.align.len(), 1);
            assert_eq!(tiers.align[0].line, 3);
            assert_eq!(tiers.align[0].func, "main");
            assert!(tiers.allow_tier_b);
            assert_eq!(tiers.compile_commands, Some(PathBuf::from("cc.json")));
        }
        other => panic!("unexpected {other:?}"),
    }
    // Defaults preserve legacy `both` behavior.
    match parse_args(["project", "source-audit", "a.elf", "--root", "src"]).unwrap() {
        CliCommand::Project(ProjectAction::SourceAudit { tiers, .. }) => {
            assert_eq!(tiers.scope, SourceAuditScope::Both);
            assert!(!tiers.allow_tier_b);
        }
        other => panic!("unexpected {other:?}"),
    }
    for bad in [
        &["--compile-commands", "cc.json"][..],
        &["--scope", "everything"][..],
        &["--scope", "binary", "--tier-a", "t.json"][..],
        &["--scope", "binary", "--allow-tier-b"][..],
        &["--align", "missing-line=main"][..],
    ] {
        let mut argv = vec!["project", "source-audit", "a.elf", "--root", "src"];
        argv.extend_from_slice(bad);
        assert!(
            parse_args(argv.clone()).is_err(),
            "expected usage error for {argv:?}"
        );
    }
}

#[test]
fn source_audit_scopes_tier_a_and_secure_tier_b_rejection() {
    let dir = temp_dir("audit");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        src.join("vuln.c"),
        "void f(int *p) {\n    if (p == NULL) return;\n    *p = 1;\n}\n",
    )
    .unwrap();
    let elf = dir.join("a.elf");
    fs::write(&elf, minimal_elf64(&[0x90, 0xc3])).unwrap();
    let tier_a = dir.join("tier_a.json");
    fs::write(
        &tier_a,
        r#"{"dwarf_lines": [{"pc": "0x400078", "file": "/build/src/vuln.c", "line": 2}]}"#,
    )
    .unwrap();
    let layouts = dir.join("layouts.json");
    fs::write(
        &layouts,
        r#"[{"name": "missing_struct", "fields": [{"name": "x", "offset": 0, "size": null}], "size": null, "unverified_source": false}]"#,
    )
    .unwrap();

    // `--scope binary`: source tree untouched.
    let (code, out, err) = run(&[
        "project",
        "source-audit",
        s(&elf),
        "--root",
        s(&dir),
        "--scope",
        "binary",
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "stderr: {err}");
    let v: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["scope"], "binary");
    assert_eq!(v["files_scanned"], 0);
    assert!(v["tiers"]["tier_a"].is_null());

    // `--scope both` + supplied Tier-A remapped through `--path-remap` + layout drift + align.
    let (code, out, err) = run(&[
        "project",
        "source-audit",
        s(&elf),
        "--root",
        s(&dir),
        "--path-remap",
        "/build=",
        "--tier-a",
        s(&tier_a),
        "--layouts",
        s(&layouts),
        "--align",
        "/build/src/vuln.c:2=0x400078",
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "stderr: {err}");
    let v: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["scope"], "both");
    assert_eq!(v["files_scanned"], 1);
    assert_eq!(v["tiers"]["tier_a"]["supplied_records"], 1);
    assert_eq!(v["tiers"]["tier_a"]["stats"]["spans_inserted"], 1);
    assert!(v["hints_verified"].is_u64());
    assert_eq!(v["tiers"]["layouts"][0]["status"], "Inconclusive");
    assert_eq!(v["tiers"]["alignments"][0]["status"], "VerifiedExact");

    // Text mode prints the tier summary.
    let (code, out, err) = run(&[
        "project",
        "source-audit",
        s(&elf),
        "--root",
        s(&dir),
        "--scope",
        "source",
        "--tier-a",
        s(&tier_a),
    ]);
    assert_eq!(code, EXIT_OK, "stderr: {err}");
    assert!(out.contains("scope=source"), "{out}");
    assert!(out.contains("tier-a:"), "{out}");

    // `--secure --allow-tier-b`: hard-rejected before loading anything.
    let cc = dir.join("compile_commands.json");
    fs::write(
        &cc,
        r#"[{"directory": "/", "file": "src/vuln.c", "arguments": ["/bin/true"]}]"#,
    )
    .unwrap();
    let (code, _out, err) = run(&[
        "--secure",
        "project",
        "source-audit",
        s(&elf),
        "--root",
        s(&dir),
        "--allow-tier-b",
        "--compile-commands",
        s(&cc),
    ]);
    assert_eq!(code, EXIT_RUNTIME);
    assert!(err.contains("sandbox violation"), "stderr: {err}");

    // Standard mode with explicit opt-in parses and runs the bounded compile database.
    let (code, out, err) = run(&[
        "project",
        "source-audit",
        s(&elf),
        "--root",
        s(&dir),
        "--allow-tier-b",
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "stderr: {err}");
    let v: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["tiers"]["tier_b"]["entries_total"], 1);
    assert_eq!(v["tiers"]["tier_b"]["entries_run"], 1);

    // `--compile-commands` without opt-in is a usage error.
    let (code, _out, _err) = run(&[
        "project",
        "source-audit",
        s(&elf),
        "--root",
        s(&dir),
        "--compile-commands",
        s(&cc),
    ]);
    assert_eq!(code, EXIT_USAGE);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn workspace_subcommands_parse() {
    match parse_args([
        "project",
        "workspace",
        "init",
        "--project",
        "p",
        "--name",
        "soc",
    ])
    .unwrap()
    {
        CliCommand::Project(ProjectAction::Workspace(w)) => {
            assert_eq!(w.project, PathBuf::from("p"));
            assert_eq!(
                w.cmd,
                WorkspaceSubcmd::Init {
                    name: Some("soc".to_string())
                }
            );
        }
        other => panic!("unexpected {other:?}"),
    }
    match parse_args([
        "project",
        "workspace",
        "add-target",
        "-C",
        "p",
        "--id",
        "tee",
        "--binary",
        "tee.elf",
        "--role",
        "secure-monitor",
        "--base",
        "0x1000",
        "--entry",
        "0x1040",
        "--label",
        "TEE",
        "--json",
    ])
    .unwrap()
    {
        CliCommand::Project(ProjectAction::Workspace(w)) => {
            assert!(w.json);
            assert_eq!(
                w.cmd,
                WorkspaceSubcmd::AddTarget {
                    id: "tee".to_string(),
                    binary: PathBuf::from("tee.elf"),
                    label: Some("TEE".to_string()),
                    role: SocTargetRole::SecureMonitor,
                    base: Some(0x1000),
                    entry: Some(0x1040),
                }
            );
        }
        other => panic!("unexpected {other:?}"),
    }
    match parse_args(["project", "workspace", "resolve", "--addr", "tee:0x10"]).unwrap() {
        CliCommand::Project(ProjectAction::Workspace(w)) => {
            assert_eq!(w.project, PathBuf::from("."));
            assert_eq!(
                w.cmd,
                WorkspaceSubcmd::Resolve {
                    addr: "tee:0x10".to_string()
                }
            );
        }
        other => panic!("unexpected {other:?}"),
    }
    for bad in [
        &["project", "workspace"][..],
        &["project", "workspace", "frobnicate"][..],
        &["project", "workspace", "add-target", "--binary", "x.elf"][..],
        &["project", "workspace", "add-target", "--id", "x"][..],
        &[
            "project",
            "workspace",
            "add-target",
            "--id",
            "x",
            "--binary",
            "b",
            "--role",
            "zz",
        ][..],
        &["project", "workspace", "resolve"][..],
        &["project", "workspace", "init", "--addr", "a:1"][..],
    ] {
        assert!(
            parse_args(bad.to_vec()).is_err(),
            "expected usage error for {bad:?}"
        );
    }
}

#[test]
fn workspace_init_add_target_resolve_and_secure_rejections() {
    let dir = temp_dir("ws");
    let project = dir.join("soc");
    let elf = dir.join("fw.elf");
    fs::write(&elf, minimal_elf64(&[0x90, 0xc3])).unwrap();

    // Writes are rejected under `--secure`.
    let (code, _out, err) = run(&[
        "--secure",
        "project",
        "workspace",
        "init",
        "--project",
        s(&project),
    ]);
    assert_eq!(code, EXIT_RUNTIME);
    assert!(err.contains("sandbox violation"), "stderr: {err}");
    assert!(!project.exists());

    let (code, out, err) = run(&[
        "project",
        "workspace",
        "init",
        "--project",
        s(&project),
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "stderr: {err}");
    let v: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["name"], "soc");
    assert_eq!(v["targets"], 0);

    let (code, _out, err) = run(&[
        "--secure",
        "project",
        "workspace",
        "add-target",
        "--project",
        s(&project),
        "--id",
        "fw",
        "--binary",
        s(&elf),
    ]);
    assert_eq!(code, EXIT_RUNTIME);
    assert!(err.contains("sandbox violation"), "stderr: {err}");

    let (code, out, err) = run(&[
        "project",
        "workspace",
        "add-target",
        "--project",
        s(&project),
        "--id",
        "fw",
        "--binary",
        s(&elf),
        "--role",
        "bootloader",
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "stderr: {err}");
    let v: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["targets"], 1);
    assert_eq!(v["target"]["id"], "fw");
    assert_eq!(v["target"]["role"], "bootloader");
    assert!(v["target"]["image_digest"].is_string());
    let topo = fs::read_to_string(project.join("soc_topology.toml")).unwrap();
    assert!(topo.contains("fw"), "{topo}");

    // Duplicate registration fails.
    let (code, _out, _err) = run(&[
        "project",
        "workspace",
        "add-target",
        "--project",
        s(&project),
        "--id",
        "fw",
        "--binary",
        s(&elf),
    ]);
    assert_eq!(code, EXIT_RUNTIME);

    // Read-only resolution is allowed under `--secure`.
    let (code, out, err) = run(&[
        "--secure",
        "project",
        "workspace",
        "resolve",
        "--project",
        s(&project),
        "--addr",
        "fw:0x400078",
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "stderr: {err}");
    let v: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["target"]["id"], "fw");
    assert_eq!(v["offset_from_base"], "0x78");

    let (code, out, err) = run(&[
        "project",
        "workspace",
        "resolve",
        "--project",
        s(&project),
        "--addr",
        "fw:0x400079",
    ]);
    assert_eq!(code, EXIT_OK, "stderr: {err}");
    assert!(out.contains("from_base=0x79"), "{out}");

    let (code, _out, _err) = run(&[
        "project",
        "workspace",
        "resolve",
        "--project",
        s(&project),
        "--addr",
        "ghost:0x1",
    ]);
    assert_eq!(code, EXIT_RUNTIME);
    fs::remove_dir_all(&dir).unwrap();
}

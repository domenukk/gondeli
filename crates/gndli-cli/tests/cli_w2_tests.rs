//! Integration tests for Wave-2 `gndli-cli` `G22` ergonomics (`#386`):
//! - `debug rca`, `spec`, `objdump` (incl. `-h` section headers), `project annotate`, `serve daemon`
//! - Global `--format table|json|jsonl|sarif`
//! - Extended `EmuObservabilityFlags` (`--ltrace`, `--frontiers`, `--dump-blocks`, `--jit-debug`, `--attack`)
//! - `--bitwuzla` (mutual exclusion with `--z3` + `--secure` block)
//! - `--profile ghidra-compat` (52 tools via stdio MCP)
//! - `docs_gen::sync_cli_docs` helper

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_agent::{McpProfile, TARGET_PORT_END, TARGET_PORT_START};
use gndli_cli::args::{CliCommand, ServeTarget, parse_args};
use gndli_cli::docs_gen::sync_cli_docs;
use gndli_cli::error::{EXIT_OK, EXIT_RUNTIME, EXIT_USAGE};
use gndli_cli::run_with_io;
use serde_json::{Value, json};

fn gndli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_gndli")
}

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "gndli_cli_w2_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn minimal_elf() -> Vec<u8> {
    let mut elf = vec![0u8; 64 + 56 + 8];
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
    elf
}

#[test]
fn parses_and_runs_w2_cli_commands() {
    let dir = temp_dir("ops");
    let elf_path = dir.join("t.elf");
    fs::write(&elf_path, minimal_elf()).unwrap();

    // Extended observability flags + global `--format json` + `--bitwuzla`.
    match parse_args([
        "--format",
        "json",
        "emu",
        "t.elf",
        "--ltrace",
        "--frontiers",
        "--dump-blocks",
        "--jit-debug",
        "--attack",
        "overflow",
    ])
    .unwrap()
    {
        CliCommand::Emu(e) => {
            assert!(e.json);
            assert!(e.obs.ltrace);
            assert!(e.obs.frontiers);
            assert!(e.obs.dump_blocks);
            assert!(e.obs.jit_debug);
            assert!(e.obs.jit_stats);
            assert_eq!(e.obs.attack.as_deref(), Some("overflow"));
        }
        other => panic!("unexpected {other:?}"),
    }
    assert!(parse_args(["emu", "t.elf", "--attack", "bogus"]).is_err());
    for mode in [
        "spectre-v1",
        "spectre-v2",
        "spectre-v4",
        "spectre_v4",
        "bhi",
        "ghostrace",
        "lvi",
        "mds",
        "sls",
        "dmp",
        "tiktag",
        "rowhammer",
        "glitch",
        "dma-toctou",
        "weakmem",
        "stale-iotlb",
        "ct",
        "revizor",
    ] {
        assert!(
            parse_args(["sys", "riscv64_virt", "--attack", mode]).is_ok(),
            "expected G19 --attack `{mode}` to parse"
        );
    }
    assert!(parse_args(["--format", "xml", "info", "t.elf"]).is_err());
    assert!(parse_args(["query", "t.elf", "--cwe-scan", "--z3", "--bitwuzla"]).is_err());

    // `--bitwuzla` rejected under `--secure`.
    let mut out = Vec::new();
    let mut err = Vec::new();
    assert_eq!(
        run_with_io(
            [
                "--secure",
                "query",
                elf_path.to_str().unwrap(),
                "--cwe-scan",
                "--bitwuzla",
            ],
            &mut out,
            &mut err,
        ),
        EXIT_RUNTIME
    );
    assert!(String::from_utf8_lossy(&err).contains("sandbox violation"));

    // `debug rca`.
    out.clear();
    err.clear();
    assert_eq!(
        run_with_io(
            [
                "debug",
                "rca",
                elf_path.to_str().unwrap(),
                "--crash-addr",
                "0x18",
                "--json",
            ],
            &mut out,
            &mut err,
        ),
        EXIT_OK
    );
    let rca: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(rca["classification"], "null_page_deref");

    // `objdump -f -h -t` (`-h` must NOT trigger help!).
    out.clear();
    err.clear();
    assert_eq!(
        run_with_io(
            ["objdump", "-f", "-h", "-t", elf_path.to_str().unwrap()],
            &mut out,
            &mut err
        ),
        EXIT_OK,
        "err={}",
        String::from_utf8_lossy(&err)
    );
    let od = String::from_utf8_lossy(&out);
    assert!(od.contains("Sections:"));
    assert!(od.contains("SYMBOL TABLE:"));

    // `project annotate`.
    out.clear();
    err.clear();
    assert_eq!(
        run_with_io(
            [
                "project",
                "annotate",
                elf_path.to_str().unwrap(),
                "--addr",
                "0x400078",
                "--key",
                "bookmark.main",
                "--text",
                "entry",
                "--json",
            ],
            &mut out,
            &mut err,
        ),
        EXIT_OK
    );
    let ann: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(ann["key"], "bookmark.main");

    // `serve daemon --dry-run --registry`.
    let reg_path = dir.join("reg.json");
    out.clear();
    err.clear();
    assert_eq!(
        run_with_io(
            [
                "serve",
                "daemon",
                "--target",
                "modem-a",
                "--registry",
                reg_path.to_str().unwrap(),
                "--dry-run",
                "--json",
            ],
            &mut out,
            &mut err,
        ),
        EXIT_OK,
        "err={}",
        String::from_utf8_lossy(&err)
    );
    let dm: Value = serde_json::from_slice(&out).unwrap();
    let port = dm["port"].as_u64().unwrap() as u16;
    assert!((TARGET_PORT_START..=TARGET_PORT_END).contains(&port));
    assert_eq!(dm["registered"], false);
    assert!(
        !reg_path.exists(),
        "dry-run must not write session registry"
    );
    // IPv6 loopback daemon bind is bracketed as `[::1]:<port>`.
    out.clear();
    assert_eq!(
        run_with_io(
            [
                "serve",
                "daemon",
                "--bind",
                "[::1]:18123",
                "--dry-run",
                "--json"
            ],
            &mut out,
            &mut err,
        ),
        EXIT_OK
    );
    let dm6: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(dm6["bind"], "[::1]:18123");

    // Global `--format jsonl` emits compact single-line JSON; `--format sarif` rejected on `info`.
    out.clear();
    err.clear();
    assert_eq!(
        run_with_io(
            ["--format", "jsonl", "info", elf_path.to_str().unwrap()],
            &mut out,
            &mut err,
        ),
        EXIT_OK
    );
    let jsonl = String::from_utf8(out.clone()).unwrap();
    assert_eq!(
        jsonl.lines().count(),
        1,
        "expected single-line JSONL: {jsonl}"
    );
    assert_eq!(
        run_with_io(
            ["--format", "sarif", "info", elf_path.to_str().unwrap()],
            &mut out,
            &mut err,
        ),
        EXIT_USAGE
    );

    // `spec render` + `spec check-frozen`.
    let model_path = dir.join("m.json");
    let base_path = dir.join("b.json");
    let model_json = json!({
        "name": "m",
        "version": 2,
        "endian": "Little",
        "alignment": 1,
        "spaces": [
            {"name": "ram", "kind": "Ram", "size": 4, "wordsize": 1, "is_default": true},
            {"name": "register", "kind": "Register", "size": 4, "wordsize": 1, "is_default": false}
        ],
        "register_groups": [{"offset": 0, "size": 4, "names": ["r0", "pc"]}],
        "context": null,
        "tokens": [{"name": "op8", "bits": 8, "endian": null, "fields": [{"name": "op", "low_bit": 0, "high_bit": 7, "signed": false, "hex": true}]}],
        "attach_variables": [],
        "attach_values": [],
        "attach_names": [],
        "user_ops": [],
        "constructors": [{"table": null, "display": "nop", "pattern": "op=0x00", "actions": null, "body": ""}],
        "extra_lines": []
    });
    let base_json = json!({
        "frozen": true,
        "base_version": 1,
        "base_constructors": [{"table": null, "display": "nop", "pattern": "op=0x00", "actions": null, "body": ""}]
    });
    fs::write(&model_path, serde_json::to_vec(&model_json).unwrap()).unwrap();
    fs::write(&base_path, serde_json::to_vec(&base_json).unwrap()).unwrap();
    out.clear();
    err.clear();
    assert_eq!(
        run_with_io(
            [
                "spec",
                "check-frozen",
                model_path.to_str().unwrap(),
                "--base",
                base_path.to_str().unwrap(),
                "--json",
            ],
            &mut out,
            &mut err,
        ),
        EXIT_OK,
        "err={}",
        String::from_utf8_lossy(&err)
    );
    // `spec render --out` rejected under `--secure`.
    let spec_out = dir.join("out.slaspec");
    assert_eq!(
        run_with_io(
            [
                "--secure",
                "spec",
                "render",
                model_path.to_str().unwrap(),
                "--out",
                spec_out.to_str().unwrap(),
            ],
            &mut out,
            &mut err,
        ),
        EXIT_RUNTIME
    );

    // `serve mcp --profile ghidra-compat` advertises 52 tools.
    match parse_args(["serve", "mcp", "--profile", "ghidra-compat"]).unwrap() {
        CliCommand::Serve(ServeTarget::Mcp(m)) => assert_eq!(m.profile, McpProfile::GhidraCompat),
        other => panic!("unexpected {other:?}"),
    }
    let mut child = Command::new(gndli_bin())
        .args(["serve", "mcp", "--profile", "ghidra-compat"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\"}\n")
        .unwrap();
    let res = child.wait_with_output().unwrap();
    assert_eq!(res.status.code(), Some(EXIT_OK));
    let list: Value = serde_json::from_slice(&res.stdout).unwrap();
    assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 52);

    // `docs_gen::sync_cli_docs` appends missing headings deterministically.
    let (synced, added) = sync_cli_docs("# Empty\n");
    assert_eq!(added, gndli_cli::args::ALL_SUBCOMMANDS.len());
    assert!(synced.contains("### `debug`"));
    assert!(synced.contains("### `objdump`"));

    // Invalid `--z3 --bitwuzla` returns exit 2.
    err.clear();
    assert_eq!(
        run_with_io(
            [
                "query",
                elf_path.to_str().unwrap(),
                "--cwe-scan",
                "--z3",
                "--bitwuzla"
            ],
            &mut out,
            &mut err,
        ),
        EXIT_USAGE
    );

    fs::remove_dir_all(&dir).unwrap();
}

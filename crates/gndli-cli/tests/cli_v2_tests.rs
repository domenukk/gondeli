//! Gondeli v2-Apex `G22` CLI, `--secure`, `EmuObservabilityFlags`, `DrCov v2`, and `docs/CLI.md` tests.

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_agent::{McpProfile, SandboxMode, ToolGroup};
use gndli_cli::args::{
    ALL_SUBCOMMANDS, CliCommand, PatchAction, ProjectAction, QueryFormat, SanitizeMode,
    ServeTarget, parse_args,
};
use gndli_cli::error::{EXIT_OK, EXIT_RUNTIME, EXIT_USAGE};
use gndli_cli::run_with_io;
use serde_json::Value;

fn gndli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_gndli")
}

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "gndli_cli_v2_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn docs_cli_md_covers_every_subcommand() {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let doc_path = repo_root.join("docs/CLI.md");
    let mut doc = fs::read_to_string(&doc_path).expect("docs/CLI.md must exist at repo root");
    if std::env::var_os("GNDLI_UPDATE_CLI_DOCS").as_deref() == Some(std::ffi::OsStr::new("1")) {
        let (updated, added) = gndli_cli::docs_gen::sync_cli_docs(&doc);
        if added > 0 {
            fs::write(&doc_path, &updated).expect("write updated docs/CLI.md");
            doc = updated;
        }
    }
    assert_eq!(ALL_SUBCOMMANDS.len(), 24);
    for &sub in ALL_SUBCOMMANDS {
        let heading = format!("### `{sub}`");
        assert!(
            doc.contains(&heading),
            "docs/CLI.md is missing section `{heading}` (re-run with GNDLI_UPDATE_CLI_DOCS=1)"
        );
    }
}

#[test]
fn strict_secure_flag_parsing_no_false_positive() {
    match parse_args(["--secure=false", "info", "a.elf"]).unwrap() {
        CliCommand::Info(a) => assert_eq!(a.sandbox, SandboxMode::Standard),
        other => panic!("unexpected {other:?}"),
    }
    match parse_args(["info", "a.elf", "--secure=false"]).unwrap() {
        CliCommand::Info(a) => assert_eq!(a.sandbox, SandboxMode::Standard),
        other => panic!("unexpected {other:?}"),
    }
    match parse_args(["--secure", "info", "a.elf"]).unwrap() {
        CliCommand::Info(a) => assert_eq!(a.sandbox, SandboxMode::Secure),
        other => panic!("unexpected {other:?}"),
    }
    match parse_args(["mcp", "--secure=true"]).unwrap() {
        CliCommand::Mcp(a) => assert_eq!(a.sandbox, SandboxMode::Secure),
        other => panic!("unexpected {other:?}"),
    }
    for bad in [
        "--secure=",
        "--secure=0",
        "--secure=1",
        "--secure=yes",
        "--secure=no",
        "--secure=maybe",
    ] {
        assert!(
            parse_args([bad, "info", "a.elf"]).is_err(),
            "expected usage error for `{bad}`"
        );
    }

    // Strict bool on --jit=false and --z3=false too.
    match parse_args(["emu", "a.elf", "--jit=false"]).unwrap() {
        CliCommand::Emu(e) => assert!(!e.jit),
        other => panic!("unexpected {other:?}"),
    }
    match parse_args(["query", "a.elf", "--cwe-scan", "--z3=false"]).unwrap() {
        CliCommand::Query(q) => assert!(!q.z3),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn parses_g22_subcommands_and_observability_flags() {
    match parse_args([
        "emu",
        "a.elf",
        "--strace=decode",
        "--trace-blocks",
        "--drcov",
        "cov.drcov",
        "--jit-stats",
        "--record-ttd",
        "--taint",
        "--sanitize",
        "asan",
    ])
    .unwrap()
    {
        CliCommand::Emu(e) => {
            assert_eq!(e.obs.strace.as_deref(), Some("decode"));
            assert!(e.obs.trace_blocks);
            assert_eq!(e.obs.drcov, Some(PathBuf::from("cov.drcov")));
            assert!(e.obs.jit_stats);
            assert!(e.obs.record_ttd);
            assert!(e.obs.taint);
            assert_eq!(e.obs.sanitize, Some(SanitizeMode::Asan));
        }
        other => panic!("unexpected {other:?}"),
    }

    match parse_args(["sys", "riscv64_virt", "--strace", "--sanitize=scs"]).unwrap() {
        CliCommand::Sys(s) => {
            assert_eq!(s.obs.strace.as_deref(), Some("summary"));
            assert_eq!(s.obs.sanitize, Some(SanitizeMode::Scs));
        }
        other => panic!("unexpected {other:?}"),
    }

    for (raw, expected) in [
        ("tsan", SanitizeMode::Tsan),
        ("ubsan", SanitizeMode::Ubsan),
        ("lsan", SanitizeMode::Lsan),
    ] {
        match parse_args(["emu", "a.elf", "--sanitize", raw, "--deep-alloc-detect"]).unwrap() {
            CliCommand::Emu(e) => {
                assert_eq!(e.obs.sanitize, Some(expected));
                assert!(e.obs.deep_alloc_detect);
            }
            other => panic!("unexpected {other:?}"),
        }
    }
    match parse_args(["disasm", "a.elf", "--lift-cache-dir", "/tmp/lc"]).unwrap() {
        CliCommand::Disasm(d) => assert_eq!(d.lift_cache_dir, Some(PathBuf::from("/tmp/lc"))),
        other => panic!("unexpected {other:?}"),
    }
    match parse_args(["ir", "a.elf", "--lift-cache-dir=/tmp/lc2"]).unwrap() {
        CliCommand::Ir(i) => assert_eq!(i.lift_cache_dir, Some(PathBuf::from("/tmp/lc2"))),
        other => panic!("unexpected {other:?}"),
    }
    match parse_args(["decompile", "a.elf", "--lift-cache-dir", "/tmp/lc3"]).unwrap() {
        CliCommand::Decompile(d) => assert_eq!(d.lift_cache_dir, Some(PathBuf::from("/tmp/lc3"))),
        other => panic!("unexpected {other:?}"),
    }
    match parse_args(["mcp", "--lift-cache-dir", "/tmp/lc4"]).unwrap() {
        CliCommand::Mcp(m) => assert_eq!(m.lift_cache_dir, Some(PathBuf::from("/tmp/lc4"))),
        other => panic!("unexpected {other:?}"),
    }
    for bad in [
        vec!["disasm", "a.elf", "--lift-cache-dir="],
        vec!["disasm", "a.elf", "--lift-cache-dir", ""],
        vec!["ir", "a.elf", "--lift-cache-dir="],
        vec!["decompile", "a.elf", "--lift-cache-dir="],
        vec!["mcp", "--lift-cache-dir="],
        vec!["mcp", "--lift-cache-dir", "   "],
    ] {
        assert!(parse_args(&bad).is_err(), "expected error for {bad:?}");
    }

    match parse_args(["query", "a.elf", "--cwe-scan", "--format", "sarif"]).unwrap() {
        CliCommand::Query(q) => assert_eq!(q.format, QueryFormat::Sarif),
        other => panic!("unexpected {other:?}"),
    }
    assert!(
        parse_args([
            "query",
            "a.elf",
            "--expr",
            "select A from f(A).",
            "--format",
            "sarif"
        ])
        .is_err()
    );

    match parse_args([
        "patch", "in.elf", "--out", "out.elf", "--at", "0x10", "--hex", "9090",
    ])
    .unwrap()
    {
        CliCommand::Patch(p) => {
            assert_eq!(
                p.action,
                PatchAction::Hex {
                    at: 0x10,
                    hex: "9090".to_string()
                }
            );
        }
        other => panic!("unexpected {other:?}"),
    }
    match parse_args(["patch", "in.elf", "--caves", "--min-len", "32"]).unwrap() {
        CliCommand::Patch(p) => assert_eq!(p.action, PatchAction::Caves { min_len: 32 }),
        other => panic!("unexpected {other:?}"),
    }

    match parse_args(["asm", "--arch", "x86_64", "--addr", "0x1000", "nop"]).unwrap() {
        CliCommand::Asm(a) => {
            assert_eq!(a.addr, 0x1000);
            assert_eq!(a.insn, "nop");
        }
        other => panic!("unexpected {other:?}"),
    }

    match parse_args([
        "fuzz",
        "a.elf",
        "--entry",
        "0x401000",
        "--stop-at",
        "0x401020",
        "--input-at",
        "0x500000",
        "--max-iters",
        "250",
        "--seed",
        "7",
    ])
    .unwrap()
    {
        CliCommand::Fuzz(f) => {
            assert_eq!(f.entry, Some(0x40_1000));
            assert_eq!(f.stop_at, vec![0x40_1020]);
            assert_eq!(f.input_at, Some(0x50_0000));
            assert_eq!(f.max_iters, 250);
            assert_eq!(f.seed, 7);
        }
        other => panic!("unexpected {other:?}"),
    }

    // `serve mcp` defaults to V2Compact; `mcp` defaults to Full.
    match parse_args(["serve", "mcp", "--tools", "core,patch"]).unwrap() {
        CliCommand::Serve(ServeTarget::Mcp(m)) => {
            assert_eq!(m.profile, McpProfile::V2Compact);
            let groups = m.tools.unwrap();
            assert!(groups.contains(&ToolGroup::Core));
            assert!(groups.contains(&ToolGroup::Patch));
            assert_eq!(groups.len(), 2);
        }
        other => panic!("unexpected {other:?}"),
    }
    match parse_args(["mcp"]).unwrap() {
        CliCommand::Mcp(m) => assert_eq!(m.profile, McpProfile::Full),
        other => panic!("unexpected {other:?}"),
    }

    match parse_args(["project", "info", "a.elf"]).unwrap() {
        CliCommand::Project(ProjectAction::Info(_)) => {}
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn secure_mode_rejects_jit_z3_wal_drcov_and_mcp_calls() {
    let mut out = Vec::new();
    let mut err = Vec::new();
    assert_eq!(
        run_with_io(["--secure", "emu", "a.elf", "--jit"], &mut out, &mut err),
        EXIT_RUNTIME
    );
    assert!(String::from_utf8_lossy(&err).contains("sandbox violation"));

    err.clear();
    assert_eq!(
        run_with_io(
            ["--secure", "query", "a.elf", "--cwe-scan", "--z3"],
            &mut out,
            &mut err
        ),
        EXIT_RUNTIME
    );
    assert!(String::from_utf8_lossy(&err).contains("sandbox violation"));

    err.clear();
    assert_eq!(
        run_with_io(
            ["--secure", "load", "a.elf", "--wal", "/tmp/w.wal"],
            &mut out,
            &mut err
        ),
        EXIT_RUNTIME
    );
    assert!(String::from_utf8_lossy(&err).contains("sandbox violation"));

    err.clear();
    assert_eq!(
        run_with_io(
            ["--secure", "emu", "a.elf", "--drcov", "/tmp/c.drcov"],
            &mut out,
            &mut err
        ),
        EXIT_RUNTIME
    );
    assert!(String::from_utf8_lossy(&err).contains("sandbox violation"));

    // Invalid boolean value returns exit 2.
    err.clear();
    assert_eq!(
        run_with_io(["--secure=1", "info", "a.elf"], &mut out, &mut err),
        EXIT_USAGE
    );

    // `gndli serve mcp --secure` advertises 15 tools and rejects use_jit / use_z3.
    let mut child = Command::new(gndli_bin())
        .args(["serve", "mcp", "--secure"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let payload = concat!(
        r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"emu","arguments":{"use_jit":true}}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"symbex_reach","arguments":{"func":"main","use_z3":true}}}"#,
        "\n",
    );
    child
        .stdin
        .take()
        .unwrap()
        .write_all(payload.as_bytes())
        .unwrap();
    let res = child.wait_with_output().unwrap();
    assert_eq!(res.status.code(), Some(EXIT_OK));
    let lines: Vec<&str> = std::str::from_utf8(&res.stdout).unwrap().lines().collect();
    assert_eq!(lines.len(), 3);
    let list: Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 16);
    let jit_r: Value = serde_json::from_str(lines[1]).unwrap();
    assert_eq!(jit_r["result"]["isError"], true);
    let z3_r: Value = serde_json::from_str(lines[2]).unwrap();
    assert_eq!(z3_r["result"]["isError"], true);

    // Patch hex roundtrip + `--secure` allows explicit `--out`.
    let dir = temp_dir("patch");
    let inp = dir.join("in.bin");
    let outp = dir.join("out.bin");
    fs::write(&inp, [0x00, 0x11, 0x22, 0x33]).unwrap();
    let mut pout = Vec::new();
    let mut perr = Vec::new();
    assert_eq!(
        run_with_io(
            [
                "--secure",
                "patch",
                inp.to_str().unwrap(),
                "--out",
                outp.to_str().unwrap(),
                "--at",
                "0x1",
                "--hex",
                "aabb",
                "--json",
            ],
            &mut pout,
            &mut perr,
        ),
        EXIT_OK,
        "stderr: {}",
        String::from_utf8_lossy(&perr)
    );
    assert_eq!(fs::read(&outp).unwrap(), vec![0x00, 0xaa, 0xbb, 0x33]);

    // `gndli asm` for x86_64 & aarch64.
    let mut aout = Vec::new();
    let mut aerr = Vec::new();
    assert_eq!(
        run_with_io(
            [
                "asm", "--arch", "x86_64", "--addr", "0x1000", "nop", "--json"
            ],
            &mut aout,
            &mut aerr,
        ),
        EXIT_OK,
        "stderr: {}",
        String::from_utf8_lossy(&aerr)
    );
    let asm_val: Value = serde_json::from_slice(&aout).unwrap();
    assert_eq!(asm_val["hex"], "90");

    // `gndli patch --asm` + `--bps-out`.
    let out_asm = dir.join("out_asm.bin");
    let bps_path = dir.join("delta.bps");
    aout.clear();
    aerr.clear();
    assert_eq!(
        run_with_io(
            [
                "patch",
                inp.to_str().unwrap(),
                "--out",
                out_asm.to_str().unwrap(),
                "--bps-out",
                bps_path.to_str().unwrap(),
                "--arch",
                "x86_64",
                "--at",
                "0x2",
                "--asm",
                "nop; ret",
            ],
            &mut aout,
            &mut aerr,
        ),
        EXIT_OK,
        "stderr: {}",
        String::from_utf8_lossy(&aerr)
    );
    assert_eq!(fs::read(&out_asm).unwrap(), vec![0x00, 0x11, 0x90, 0xc3]);
    assert!(fs::read(&bps_path).unwrap().starts_with(b"BPS1"));

    // `--secure` rejects `--bps-out`.
    aerr.clear();
    assert_eq!(
        run_with_io(
            [
                "--secure",
                "patch",
                inp.to_str().unwrap(),
                "--bps-out",
                bps_path.to_str().unwrap(),
                "--at",
                "0x0",
                "--hex",
                "90",
            ],
            &mut aout,
            &mut aerr,
        ),
        EXIT_RUNTIME
    );

    // `gndli query --cwe-scan --format sarif` on a minimal ELF.
    let mut elf = vec![0u8; 64 + 56 + 32];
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
    let elf_len = elf.len() as u64;
    elf[96..104].copy_from_slice(&elf_len.to_le_bytes());
    elf[104..112].copy_from_slice(&elf_len.to_le_bytes());
    elf[112..120].copy_from_slice(&0x1000u64.to_le_bytes());
    for b in &mut elf[120..152] {
        *b = 0x90;
    }
    let elf_path = dir.join("caves.elf");
    fs::write(&elf_path, &elf).unwrap();

    // `patch --caves` finds the 32-byte NOP sled.
    aout.clear();
    aerr.clear();
    assert_eq!(
        run_with_io(
            [
                "patch",
                elf_path.to_str().unwrap(),
                "--caves",
                "--min-len",
                "16",
                "--json"
            ],
            &mut aout,
            &mut aerr,
        ),
        EXIT_OK,
        "stderr: {}",
        String::from_utf8_lossy(&aerr)
    );
    let caves: Value = serde_json::from_slice(&aout).unwrap();
    assert!(caves["count"].as_u64().unwrap() >= 1);

    // `query --cwe-scan --format sarif` emits valid SARIF 2.1.0.
    aout.clear();
    aerr.clear();
    assert_eq!(
        run_with_io(
            [
                "query",
                elf_path.to_str().unwrap(),
                "--cwe-scan",
                "--format",
                "sarif"
            ],
            &mut aout,
            &mut aerr,
        ),
        EXIT_OK,
        "stderr: {}",
        String::from_utf8_lossy(&aerr)
    );
    let sarif: Value = serde_json::from_slice(&aout).unwrap();
    assert_eq!(sarif["version"], "2.1.0");
    assert!(sarif["runs"][0]["results"].is_array());

    // `project source-mount` succeeds on a valid directory without copying.
    let src_dir = dir.join("src");
    fs::create_dir_all(&src_dir).unwrap();
    aout.clear();
    aerr.clear();
    assert_eq!(
        run_with_io(
            [
                "project",
                "source-mount",
                elf_path.to_str().unwrap(),
                "--root",
                src_dir.to_str().unwrap(),
                "--role",
                "first_party",
                "--json",
            ],
            &mut aout,
            &mut aerr,
        ),
        EXIT_OK,
        "stderr: {}",
        String::from_utf8_lossy(&aerr)
    );
    let sm: Value = serde_json::from_slice(&aout).unwrap();
    assert_eq!(sm["count"], 1);

    // #294 MAJOR #2: `--secure` rejects symlink directories for `project source-mount` / `source-audit`.
    #[cfg(unix)]
    {
        fs::write(
            src_dir.join("a.c"),
            "void f(void *p) { memset(p, 0, 8); }\n",
        )
        .unwrap();
        let sym_dir = dir.join("sym_src");
        std::os::unix::fs::symlink(&src_dir, &sym_dir).unwrap();
        for sub in ["source-mount", "source-audit"] {
            aerr.clear();
            let code = run_with_io(
                [
                    "--secure",
                    "project",
                    sub,
                    elf_path.to_str().unwrap(),
                    "--root",
                    sym_dir.to_str().unwrap(),
                ],
                &mut aout,
                &mut aerr,
            );
            assert_eq!(
                code, EXIT_RUNTIME,
                "expected sandbox violation for `--secure project {sub}` on symlink dir"
            );
            assert!(
                String::from_utf8_lossy(&aerr).contains("sandbox violation"),
                "stderr: {}",
                String::from_utf8_lossy(&aerr)
            );
        }
    }

    // #294 MAJOR #3: trailing `--secure=false` cannot downgrade an earlier `--secure`.
    for argv in [
        &["--secure", "info", "a.elf", "--secure=false"][..],
        &["--secure", "--secure=false", "info", "a.elf"][..],
        &["info", "a.elf", "--secure", "--secure=false"][..],
        &["--secure", "serve", "mcp", "--secure=false"][..],
        &[
            "--secure",
            "asm",
            "--arch",
            "x86_64",
            "nop",
            "--secure=false",
        ][..],
    ] {
        aerr.clear();
        assert_eq!(
            run_with_io(argv.iter().copied(), &mut aout, &mut aerr),
            EXIT_USAGE,
            "expected downgrade rejection for {argv:?}"
        );
    }
    // Upgrading `--secure=false` -> `--secure` remains allowed.
    match parse_args(["--secure=false", "info", "a.elf", "--secure"]).unwrap() {
        CliCommand::Info(a) => assert_eq!(a.sandbox, SandboxMode::Secure),
        other => panic!("unexpected {other:?}"),
    }

    fs::remove_dir_all(&dir).unwrap();
}

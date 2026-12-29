//! Argument parser and CLI exit-code tests for `gndli-cli`.

use std::path::PathBuf;

use gndli_agent::SandboxMode;
use gndli_cli::args::{
    CliCommand, DecompileFormat, QueryMode, SysBoard, parse_arch, parse_args, parse_hex_u64,
    resolve_sleigh_dir_for,
};
use gndli_cli::error::{EXIT_OK, EXIT_USAGE};
use gndli_cli::{CRATE_NAME, DIRECT_DEPS, LAYER, cli_version, run_with_io};
use gndli_core::ArchId;

#[test]
fn wave0_metadata_and_version() {
    assert_eq!(CRATE_NAME, "gndli-cli");
    assert_eq!(LAYER, 5);
    assert_eq!(DIRECT_DEPS, &["gndli-core", "gndli-loader", "gndli-agent"]);
    assert!(!cli_version().is_empty());
}

#[test]
fn help_and_version_flags() {
    assert_eq!(parse_args(["--help"]).unwrap(), CliCommand::Help(None));
    assert_eq!(parse_args(["-h"]).unwrap(), CliCommand::Help(None));
    assert_eq!(parse_args(["--version"]).unwrap(), CliCommand::Version);
    assert_eq!(parse_args(["-V"]).unwrap(), CliCommand::Version);
    assert_eq!(
        parse_args(["info", "--help"]).unwrap(),
        CliCommand::Help(Some("info"))
    );
    assert_eq!(
        parse_args(["help", "web"]).unwrap(),
        CliCommand::Help(Some("web"))
    );

    let mut out = Vec::new();
    let mut err = Vec::new();
    assert_eq!(run_with_io(["--help"], &mut out, &mut err), EXIT_OK);
    assert!(String::from_utf8(out).unwrap().contains("gndli"));
    assert!(err.is_empty());

    let mut out = Vec::new();
    let mut err = Vec::new();
    assert_eq!(run_with_io(["--version"], &mut out, &mut err), EXIT_OK);
    assert!(String::from_utf8(out).unwrap().contains(cli_version()));
}

#[test]
fn parse_every_subcommand() {
    match parse_args([
        "info",
        "prog.elf",
        "--base",
        "0x400000",
        "--arch=aarch64",
        "--json",
    ])
    .unwrap()
    {
        CliCommand::Info(a) => {
            assert_eq!(a.binary, PathBuf::from("prog.elf"));
            assert_eq!(a.base, Some(0x40_0000));
            assert_eq!(a.arch, Some(ArchId::Aarch64));
            assert!(a.json);
        }
        other => panic!("unexpected {other:?}"),
    }

    match parse_args(["load", "fw.bin", "--wal", "proj.wal", "--base", "8000000"]).unwrap() {
        CliCommand::Load(a) => {
            assert_eq!(a.wal, Some(PathBuf::from("proj.wal")));
            assert_eq!(a.base, Some(0x0800_0000));
        }
        other => panic!("unexpected {other:?}"),
    }

    match parse_args([
        "disasm",
        "a.out",
        "--func",
        "main",
        "--count",
        "32",
        "--sleigh-dir",
        "/tmp/sleigh",
        "--cache",
        "/tmp/cache",
        "--json",
    ])
    .unwrap()
    {
        CliCommand::Disasm(a) => {
            assert_eq!(a.func.as_deref(), Some("main"));
            assert_eq!(a.count, 32);
            assert_eq!(a.sleigh_dir, Some(PathBuf::from("/tmp/sleigh")));
            assert_eq!(a.cache, Some(PathBuf::from("/tmp/cache")));
            assert!(a.json);
        }
        other => panic!("unexpected {other:?}"),
    }

    match parse_args([
        "decompile",
        "a.out",
        "--func",
        "all",
        "--format",
        "export-c",
        "--out",
        "/tmp/out",
        "--prefix",
        "g_",
    ])
    .unwrap()
    {
        CliCommand::Decompile(a) => {
            assert_eq!(a.func, "all");
            assert_eq!(a.format, DecompileFormat::ExportC);
            assert_eq!(a.out, Some(PathBuf::from("/tmp/out")));
            assert_eq!(a.prefix.as_deref(), Some("g_"));
        }
        other => panic!("unexpected {other:?}"),
    }

    match parse_args(["emu", "a.out", "--entry", "0x1000", "--max-insns", "500"]).unwrap() {
        CliCommand::Emu(a) => {
            assert_eq!(a.entry, Some(0x1000));
            assert_eq!(a.max_insns, 500);
        }
        other => panic!("unexpected {other:?}"),
    }

    for (raw, expected) in [
        ("aarch64_virt", SysBoard::Aarch64Virt),
        ("riscv64_virt", SysBoard::Riscv64Virt),
        ("cortex_m33_tz", SysBoard::CortexM33Tz),
        ("dual_chip_soc", SysBoard::DualChipSoc),
    ] {
        match parse_args(["sys", raw, "--quanta", "42"]).unwrap() {
            CliCommand::Sys(a) => {
                assert_eq!(a.board, expected);
                assert_eq!(a.quanta, 42);
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    match parse_args(["query", "a.out", "--cwe-scan", "--z3", "--json"]).unwrap() {
        CliCommand::Query(a) => {
            assert_eq!(a.mode, QueryMode::CweScan);
            assert!(a.z3);
            assert!(a.json);
        }
        other => panic!("unexpected {other:?}"),
    }
    match parse_args(["query", "a.out", "--expr", "funcs(x)"]).unwrap() {
        CliCommand::Query(a) => assert_eq!(a.mode, QueryMode::Expr("funcs(x)".to_string())),
        other => panic!("unexpected {other:?}"),
    }
    match parse_args(["query", "a.out", "--file", "q.gndql"]).unwrap() {
        CliCommand::Query(a) => assert_eq!(a.mode, QueryMode::File(PathBuf::from("q.gndql"))),
        other => panic!("unexpected {other:?}"),
    }
    match parse_args(["query", "a.out", "--symbex-target", "main:0x1234", "--z3"]).unwrap() {
        CliCommand::Query(a) => {
            assert_eq!(
                a.mode,
                QueryMode::SymbexTarget {
                    func: "main".to_string(),
                    target_addr: Some("0x1234".to_string()),
                }
            );
            assert!(a.z3);
        }
        other => panic!("unexpected {other:?}"),
    }
    match parse_args(["query", "a.out", "--symbex-target", "main"]).unwrap() {
        CliCommand::Query(a) => {
            assert_eq!(
                a.mode,
                QueryMode::SymbexTarget {
                    func: "main".to_string(),
                    target_addr: None,
                }
            );
            assert!(!a.z3);
        }
        other => panic!("unexpected {other:?}"),
    }
    let query_help = gndli_cli::args::usage(Some("query"));
    assert!(query_help.contains("--symbex-target"));
    assert!(query_help.contains("do not invoke SMT"));

    match parse_args(["verify", "a.out", "--rungs", "f0,f1,f2"]).unwrap() {
        CliCommand::Verify(a) => assert_eq!(a.rungs, vec!["f0", "f1", "f2"]),
        other => panic!("unexpected {other:?}"),
    }

    match parse_args(["--json", "diff", "a.elf", "b.elf"]).unwrap() {
        CliCommand::Diff(a) => {
            assert_eq!(a.bin_a, PathBuf::from("a.elf"));
            assert_eq!(a.bin_b, PathBuf::from("b.elf"));
            assert!(a.json);
        }
        other => panic!("unexpected {other:?}"),
    }

    match parse_args(["mcp", "--max-bytes", "8192"]).unwrap() {
        CliCommand::Mcp(a) => assert_eq!(a.max_bytes, 8192),
        other => panic!("unexpected {other:?}"),
    }

    match parse_args(["collab"]).unwrap() {
        CliCommand::Collab(a) => {
            assert_eq!(a.bind, "127.0.0.1:8765");
            assert_eq!(a.max_clients, 32);
        }
        other => panic!("unexpected {other:?}"),
    }

    match parse_args(["web", "--wasm", "/tmp/x.wasm"]).unwrap() {
        CliCommand::Web(a) => {
            assert_eq!(a.bind, "127.0.0.1:8080");
            assert_eq!(a.static_dir, PathBuf::from("crates/gndli-web/web"));
            assert_eq!(a.wasm, Some(PathBuf::from("/tmp/x.wasm")));
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn invalid_invocations_return_exit_2() {
    let bad_cases: &[&[&str]] = &[
        &[],
        &["nope"],
        &["--bogus", "info", "a"],
        &["info"],
        &["info", "a", "extra"],
        &["info", "a", "--base", "not_hex"],
        &["info", "a", "--arch", "pdp11"],
        &["sys", "unknown_board"],
        &["query", "a"],
        &["query", "a", "--cwe-scan", "--expr", "x"],
        &["query", "a", "--cwe-scan", "--symbex-target", "main"],
        &["query", "a", "--symbex-target", "main:"],
        &["query", "a", "--symbex-target", ":0x10"],
        &["query", "a", "--symbex-target", ""],
        &["verify", "a", "--rungs", "f9"],
        &["decompile", "a", "--format", "xml"],
        &["diff", "only_one"],
        &["collab", "--max-clients", "0"],
        &["mcp", "--max-bytes", "0"],
    ];

    for case in bad_cases {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with_io(*case, &mut out, &mut err);
        assert_eq!(code, EXIT_USAGE, "expected exit 2 for {case:?}");
        assert!(!err.is_empty(), "expected stderr message for {case:?}");
    }
}

#[test]
fn json_error_envelope_on_usage_error() {
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_with_io(["--json", "bogus"], &mut out, &mut err);
    assert_eq!(code, EXIT_USAGE);
    let val: serde_json::Value = serde_json::from_slice(&err).unwrap();
    assert_eq!(val["ok"], false);
    assert_eq!(val["kind"], "usage");
    assert_eq!(val["exit_code"], 2);
}

#[test]
fn helpers_parse_hex_arch_and_sleigh_flag() {
    assert_eq!(parse_hex_u64("0x1a2b", "--base").unwrap(), 0x1a2b);
    assert_eq!(parse_hex_u64("DEADBEEF", "--entry").unwrap(), 0xdead_beef);
    assert!(parse_hex_u64("0x", "--base").is_err());

    assert_eq!(parse_arch("x86_64").unwrap(), ArchId::X86_64);
    assert_eq!(parse_arch("rv64").unwrap(), ArchId::Riscv64);
    assert_eq!(parse_arch("thumb").unwrap(), ArchId::Thumb);

    let explicit = PathBuf::from("/tmp/custom-sleigh");
    assert_eq!(
        resolve_sleigh_dir_for(Some(&explicit), SandboxMode::Standard),
        Some(explicit)
    );
}

#[test]
fn resolve_sleigh_dir_ignores_xdg_and_honors_explicit_overrides() {
    use std::process::Command;

    const CHILD_ENV: &str = "GNDLI_ARGS_TEST_SLEIGH_CHILD";
    const EXPECTED_ENV: &str = "GNDLI_ARGS_TEST_SLEIGH_EXPECTED";

    if let Ok(mode) = std::env::var(CHILD_ENV) {
        let expected = std::env::var_os(EXPECTED_ENV)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        match mode.as_str() {
            "xdg_only" => {
                assert_eq!(resolve_sleigh_dir_for(None, SandboxMode::Standard), None);
                assert_eq!(resolve_sleigh_dir_for(None, SandboxMode::Secure), None);
                assert_eq!(
                    resolve_sleigh_dir_for(Some(std::path::Path::new("")), SandboxMode::Standard),
                    None
                );
            }
            "env_override" => {
                assert_eq!(
                    resolve_sleigh_dir_for(None, SandboxMode::Standard),
                    expected
                );
                assert_eq!(resolve_sleigh_dir_for(None, SandboxMode::Secure), expected);
            }
            "cli_wins" => {
                let cli_path = expected.as_deref().expect("cli path");
                assert_eq!(
                    resolve_sleigh_dir_for(Some(cli_path), SandboxMode::Standard),
                    expected
                );
            }
            other => panic!("unexpected child mode: {other}"),
        }
        return;
    }

    let root = std::env::temp_dir().join(format!("gndli_args_xdg_{}", std::process::id()));
    let _rm = std::fs::remove_dir_all(&root);
    let xdg_home = root.join("xdg");
    let xdg_specs = xdg_home.join("gndli").join("specs");
    let env_dir = root.join("env_sleigh");
    let ghidra_dir = root.join("ghidra_sla");
    let cli_dir = root.join("cli_sleigh");
    std::fs::create_dir_all(&xdg_specs).expect("mkdir xdg specs");

    let exe = std::env::current_exe().expect("current_exe");
    struct Case<'a> {
        mode: &'a str,
        sleigh_env: Option<&'a PathBuf>,
        ghidra_env: Option<&'a PathBuf>,
        expected: Option<&'a PathBuf>,
    }
    for case in [
        Case {
            mode: "xdg_only",
            sleigh_env: None,
            ghidra_env: None,
            expected: None,
        },
        Case {
            mode: "env_override",
            sleigh_env: Some(&env_dir),
            ghidra_env: Some(&ghidra_dir),
            expected: Some(&env_dir),
        },
        Case {
            mode: "env_override",
            sleigh_env: None,
            ghidra_env: Some(&ghidra_dir),
            expected: Some(&ghidra_dir),
        },
        Case {
            mode: "cli_wins",
            sleigh_env: Some(&env_dir),
            ghidra_env: None,
            expected: Some(&cli_dir),
        },
    ] {
        let mut cmd = Command::new(&exe);
        let _args = cmd
            .args([
                "--exact",
                "resolve_sleigh_dir_ignores_xdg_and_honors_explicit_overrides",
                "--nocapture",
            ])
            .env_remove("GONDELI_SLEIGH_DIR")
            .env_remove("GONDELI_GHIDRA_SLA_DIR")
            .env_remove(EXPECTED_ENV)
            .env("XDG_DATA_HOME", &xdg_home)
            .env("HOME", &root)
            .env(CHILD_ENV, case.mode);
        if let Some(p) = case.sleigh_env {
            let _e = cmd.env("GONDELI_SLEIGH_DIR", p);
        }
        if let Some(p) = case.ghidra_env {
            let _e = cmd.env("GONDELI_GHIDRA_SLA_DIR", p);
        }
        if let Some(p) = case.expected {
            let _e = cmd.env(EXPECTED_ENV, p);
        }
        let out = cmd.output().expect("spawn child");
        assert!(
            out.status.success(),
            "mode={} failed: stderr={}",
            case.mode,
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let _cleanup = std::fs::remove_dir_all(&root);
}

#[test]
fn parses_v2_ultra_flags_and_unpack() {
    use gndli_cli::args::{CliCommand, DecompileFormat, parse_args};

    let cmd = parse_args(["unpack", "packed.elf", "--out", "plain.elf", "--json"]).unwrap();
    match cmd {
        CliCommand::Unpack(u) => {
            assert_eq!(u.input, PathBuf::from("packed.elf"));
            assert_eq!(u.out, PathBuf::from("plain.elf"));
            assert!(u.json);
        }
        other => panic!("unexpected {other:?}"),
    }
    assert!(parse_args(["unpack", "packed.elf"]).is_err());

    let emu = parse_args(["emu", "prog.elf", "--jit", "--gdb", "127.0.0.1:2345"]).unwrap();
    match emu {
        CliCommand::Emu(e) => {
            assert!(e.jit);
            assert_eq!(e.gdb.as_deref(), Some("127.0.0.1:2345"));
        }
        other => panic!("unexpected {other:?}"),
    }

    let sys = parse_args(["sys", "riscv64_virt", "--jit", "--gdb", ":3333"]).unwrap();
    match sys {
        CliCommand::Sys(s) => {
            assert!(s.jit);
            assert_eq!(s.gdb.as_deref(), Some(":3333"));
        }
        other => panic!("unexpected {other:?}"),
    }

    let dec = parse_args([
        "decompile",
        "prog.elf",
        "--format",
        "export-rs",
        "--out",
        "o",
    ])
    .unwrap();
    match dec {
        CliCommand::Decompile(d) => {
            assert_eq!(d.format, DecompileFormat::ExportRs);
            assert_eq!(d.out, Some(PathBuf::from("o")));
        }
        other => panic!("unexpected {other:?}"),
    }

    let q = parse_args(["query", "prog.elf", "--cwe-scan", "--promote-f3", "--z3"]).unwrap();
    match q {
        CliCommand::Query(qa) => {
            assert!(qa.promote_f3);
            assert!(qa.z3);
        }
        other => panic!("unexpected {other:?}"),
    }
    assert!(
        parse_args([
            "query",
            "prog.elf",
            "--expr",
            "select A from function(A,_,_,_).",
            "--promote-f3"
        ])
        .is_err()
    );

    let ld = parse_args([
        "load",
        "prog.elf",
        "--type-archive",
        "a.h",
        "--type-archive=b.gdt",
    ])
    .unwrap();
    match ld {
        CliCommand::Load(a) => {
            assert_eq!(
                a.type_archives,
                vec![PathBuf::from("a.h"), PathBuf::from("b.gdt")]
            );
        }
        other => panic!("unexpected {other:?}"),
    }

    let dc = parse_args(["decompile", "prog.elf", "--type-archive", "types.h"]).unwrap();
    match dc {
        CliCommand::Decompile(d) => {
            assert_eq!(d.type_archives, vec![PathBuf::from("types.h")]);
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn load_type_archive_imports_into_wal_and_rejects_bad_paths() {
    let dir = std::env::temp_dir().join(format!("gndli_cli_ta_{}", std::process::id()));
    let _rm = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let bin = dir.join("code.bin");
    std::fs::write(&bin, [0x90u8, 0xc3]).expect("write bin");
    let hdr = dir.join("types.h");
    std::fs::write(
        &hdr,
        "typedef struct CliWidget { int a; long b; } CliWidget;\n",
    )
    .expect("write hdr");
    let wal_plain = dir.join("plain.wal");
    let wal_ta = dir.join("ta.wal");

    struct RunRes {
        code: i32,
        out: String,
        err: String,
    }
    let run = |args: &[&str]| -> RunRes {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with_io(args.iter().copied(), &mut out, &mut err);
        RunRes {
            code,
            out: String::from_utf8_lossy(&out).into_owned(),
            err: String::from_utf8_lossy(&err).into_owned(),
        }
    };

    let r0 = run(&[
        "load",
        bin.to_str().expect("utf8"),
        "--arch",
        "x86_64",
        "--base",
        "0x1000",
        "--wal",
        wal_plain.to_str().expect("utf8"),
        "--json",
    ]);
    assert_eq!(r0.code, EXIT_OK, "err={}", r0.err);
    let r1 = run(&[
        "load",
        bin.to_str().expect("utf8"),
        "--arch",
        "x86_64",
        "--base",
        "0x1000",
        "--wal",
        wal_ta.to_str().expect("utf8"),
        "--type-archive",
        hdr.to_str().expect("utf8"),
        "--json",
    ]);
    assert_eq!(r1.code, EXIT_OK, "err={}", r1.err);
    assert!(r1.out.contains("type_archive"), "out={}", r1.out);
    let v0: serde_json::Value = serde_json::from_str(&r0.out).expect("json0");
    let v1: serde_json::Value = serde_json::from_str(&r1.out).expect("json1");
    assert!(
        v1["info"]["revision"].as_u64().expect("rev1")
            > v0["info"]["revision"].as_u64().expect("rev0")
    );

    // Missing archive fails loudly (never silently ignored).
    let missing = dir.join("does_not_exist.h");
    let rm = run(&[
        "load",
        bin.to_str().expect("utf8"),
        "--arch",
        "x86_64",
        "--type-archive",
        missing.to_str().expect("utf8"),
    ]);
    assert_ne!(rm.code, EXIT_OK);

    // Invalid syntax archive fails loudly.
    let bad = dir.join("bad.h");
    std::fs::write(&bad, "struct Broken { int x[1 / 0]; };\n").expect("write bad");
    let rb = run(&[
        "load",
        bin.to_str().expect("utf8"),
        "--arch",
        "x86_64",
        "--type-archive",
        bad.to_str().expect("utf8"),
    ]);
    assert_ne!(rb.code, EXIT_OK);

    #[cfg(unix)]
    {
        let link = dir.join("link.h");
        std::os::unix::fs::symlink(&hdr, &link).expect("symlink");
        let rl = run(&[
            "load",
            bin.to_str().expect("utf8"),
            "--arch",
            "x86_64",
            "--type-archive",
            link.to_str().expect("utf8"),
        ]);
        assert_ne!(rl.code, EXIT_OK);
    }

    let _cleanup = std::fs::remove_dir_all(&dir);
}

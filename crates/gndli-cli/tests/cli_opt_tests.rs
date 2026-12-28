//! CLI integration tests for `--no-decompile`, `--secure-os` (live `bwrap`), `gndli ir`,
//! `gndli rehost`, `gndli diff --mode bsim`, `gndli fuzz --engine libafl`, `x86_64_pc`,
//! and `gndli query --symbex-snapshot`.

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_agent::{DecompilePolicy, IrOutputMode, SandboxMode};
use gndli_cli::args::{
    CliCommand, FuzzEngine, QueryMode, RehostProfileFormat, SysBoard, parse_args,
};
use gndli_cli::error::{EXIT_OK, EXIT_RUNTIME, EXIT_USAGE};
use gndli_cli::run_with_io;
use gndli_cli::sandbox_os::{OS_SANDBOX_ENV, find_bwrap};
use gndli_loader::DiffMode;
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
        "gndli_cli_opt_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn minimal_x86_64_elf(code_byte: u8) -> Vec<u8> {
    let mut elf = vec![0u8; 64 + 56 + 16];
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
    for b in &mut elf[120..136] {
        *b = code_byte;
    }
    elf
}

#[test]
fn parse_new_flags_subcommands_and_monotonic_policies() {
    // `--no-decompile` strict bool and monotonic downgrade rejection.
    match parse_args(["--no-decompile", "decompile", "a.elf"]).unwrap() {
        CliCommand::Decompile(d) => assert_eq!(d.decompile_policy, DecompilePolicy::Forbidden),
        other => panic!("unexpected {other:?}"),
    }
    match parse_args(["--no-decompile=false", "decompile", "a.elf"]).unwrap() {
        CliCommand::Decompile(d) => assert_eq!(d.decompile_policy, DecompilePolicy::Allowed),
        other => panic!("unexpected {other:?}"),
    }
    for argv in [
        &["--no-decompile", "--no-decompile=false", "info", "a.elf"][..],
        &["--no-decompile", "info", "a.elf", "--no-decompile=false"][..],
        &["--no-decompile", "serve", "mcp", "--no-decompile=false"][..],
        &["--no-decompile=1", "info", "a.elf"][..],
        &["--no-decompile=yes", "info", "a.elf"][..],
        &["--secure-os", "--secure-os=false", "info", "a.elf"][..],
        &["--secure-os", "--secure=false", "info", "a.elf"][..],
        &["--secure-os=1", "info", "a.elf"][..],
    ] {
        assert!(parse_args(argv.iter().copied()).is_err(), "argv={argv:?}");
    }
    match parse_args(["--secure-os", "info", "a.elf"]).unwrap() {
        CliCommand::Info(i) => assert_eq!(i.sandbox, SandboxMode::Secure),
        other => panic!("unexpected {other:?}"),
    }

    // `gndli ir` modes and mutual exclusion.
    match parse_args(["ir", "a.elf", "--func", "main", "--raw"]).unwrap() {
        CliCommand::Ir(a) => {
            assert_eq!(a.func, "main");
            assert_eq!(a.mode, IrOutputMode::Raw);
        }
        other => panic!("unexpected {other:?}"),
    }
    match parse_args(["ir", "a.elf", "--pcode"]).unwrap() {
        CliCommand::Ir(a) => assert_eq!(a.mode, IrOutputMode::Pcode),
        other => panic!("unexpected {other:?}"),
    }
    assert!(parse_args(["ir", "a.elf", "--raw", "--opt"]).is_err());

    // `gndli diff --mode bsim`.
    match parse_args(["diff", "a.elf", "b.elf", "--mode", "bsim"]).unwrap() {
        CliCommand::Diff(d) => assert_eq!(d.mode, DiffMode::Bsim),
        other => panic!("unexpected {other:?}"),
    }
    assert!(parse_args(["diff", "a.elf", "b.elf", "--mode", "bogus"]).is_err());

    // `gndli sys x86_64_pc`.
    match parse_args(["sys", "x86_64_pc"]).unwrap() {
        CliCommand::Sys(s) => assert_eq!(s.board, SysBoard::X86_64Pc),
        other => panic!("unexpected {other:?}"),
    }

    // `gndli rehost`.
    match parse_args([
        "rehost",
        "fw.bin",
        "--board",
        "x86_64_pc",
        "--max-rounds",
        "12",
        "--target-output",
        "BOOT_OK",
        "--out",
        "prof.toml",
        "--profile-format",
        "toml",
    ])
    .unwrap()
    {
        CliCommand::Rehost(r) => {
            assert_eq!(r.board, SysBoard::X86_64Pc);
            assert_eq!(r.max_rounds, 12);
            assert_eq!(r.target_output.as_deref(), Some("BOOT_OK"));
            assert_eq!(r.profile_format, RehostProfileFormat::Toml);
        }
        other => panic!("unexpected {other:?}"),
    }

    // `gndli fuzz` new flags.
    match parse_args([
        "fuzz",
        "a.elf",
        "--engine",
        "libafl",
        "--from-snapshot",
        "s.gndlsnp",
        "--at",
        "0x401000",
        "--run-until",
        "0x400ff0",
        "--no-cmplog",
        "--no-splice",
        "--colorization",
        "--power-schedule",
        "explore",
        "--stop-on-crash",
    ])
    .unwrap()
    {
        CliCommand::Fuzz(f) => {
            assert_eq!(f.engine, FuzzEngine::LibAfl);
            assert_eq!(f.at, Some(0x40_1000));
            assert_eq!(f.run_until, Some(0x40_0ff0));
            assert!(!f.enable_cmplog);
            assert!(!f.enable_splice);
            assert!(f.enable_colorization);
            assert_eq!(f.power_schedule, "explore");
            assert!(f.stop_on_crash);
        }
        other => panic!("unexpected {other:?}"),
    }

    // `gndli query --symbex-snapshot`.
    match parse_args([
        "query",
        "a.elf",
        "--symbex-snapshot",
        "seed.json",
        "--target-addr",
        "0x401010",
        "--symbolic-reg",
        "RDI",
        "--verify-replay=false",
    ])
    .unwrap()
    {
        CliCommand::Query(q) => match q.mode {
            QueryMode::SymbexSnapshot {
                ref seed_path,
                ref target_addr,
                ref symbolic_regs,
                verify_replay,
            } => {
                assert_eq!(seed_path, &PathBuf::from("seed.json"));
                assert_eq!(target_addr.as_deref(), Some("0x401010"));
                assert_eq!(symbolic_regs, &vec!["RDI".to_string()]);
                assert!(!verify_replay);
            }
            other => panic!("unexpected {other:?}"),
        },
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn no_decompile_and_fuzz_libafl_and_bsim_diff_runtime() {
    let dir = temp_dir("runtime");
    let elf_a = dir.join("a.elf");
    let elf_b = dir.join("b.elf");
    fs::write(&elf_a, minimal_x86_64_elf(0x90)).unwrap();
    fs::write(&elf_b, minimal_x86_64_elf(0x90)).unwrap();

    // `--no-decompile` rejects decompile across all formats (C, Rs, export-c, export-rs).
    for fmt in ["c", "rs", "json", "export-c", "export-rs"] {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with_io(
            [
                "--no-decompile",
                "decompile",
                elf_a.to_str().unwrap(),
                "--format",
                fmt,
            ],
            &mut out,
            &mut err,
        );
        assert_eq!(code, EXIT_RUNTIME, "fmt={fmt}");
        assert!(
            String::from_utf8_lossy(&err).contains("no-decompile"),
            "fmt={fmt} err={}",
            String::from_utf8_lossy(&err)
        );
    }

    // Downgrade fails with exit code 2.
    let mut out = Vec::new();
    let mut err = Vec::new();
    assert_eq!(
        run_with_io(
            [
                "--no-decompile",
                "info",
                elf_a.to_str().unwrap(),
                "--no-decompile=false"
            ],
            &mut out,
            &mut err,
        ),
        EXIT_USAGE
    );

    // `gndli diff --mode bsim` succeeds on minimal ELFs.
    out.clear();
    err.clear();
    assert_eq!(
        run_with_io(
            [
                "diff",
                elf_a.to_str().unwrap(),
                elf_b.to_str().unwrap(),
                "--mode",
                "bsim",
                "--json",
            ],
            &mut out,
            &mut err,
        ),
        EXIT_OK,
        "err={}",
        String::from_utf8_lossy(&err)
    );
    let dv: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(dv["mode"], "bsim");

    // `gndli fuzz --engine libafl` blocked under `--secure`.
    out.clear();
    err.clear();
    assert_eq!(
        run_with_io(
            [
                "--secure",
                "fuzz",
                elf_a.to_str().unwrap(),
                "--engine",
                "libafl",
                "--input-at",
                "0x70000000",
            ],
            &mut out,
            &mut err,
        ),
        EXIT_RUNTIME
    );
    assert!(String::from_utf8_lossy(&err).contains("sandbox violation"));

    // Embedded `run_with_io` with `--secure-os` fails closed (never silently runs unsandboxed).
    out.clear();
    err.clear();
    assert_eq!(
        run_with_io(
            ["--secure-os", "info", elf_a.to_str().unwrap()],
            &mut out,
            &mut err,
        ),
        EXIT_RUNTIME
    );
    assert!(String::from_utf8_lossy(&err).contains("OS sandbox"));

    // `gndli serve mcp --no-decompile` hides `decomp` (14 tools) and rejects `decomp`.
    let mut child = Command::new(gndli_bin())
        .args(["serve", "mcp", "--no-decompile"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let payload = concat!(
        r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"decomp","arguments":{"func":"main"}}}"#,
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
    assert_eq!(lines.len(), 2);
    let list: Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 15);
    let dec: Value = serde_json::from_str(lines[1]).unwrap();
    assert_eq!(dec["result"]["isError"], true);

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn secure_os_live_bwrap_isolates_and_stages_out() {
    let Some(_bwrap) = find_bwrap() else {
        return;
    };
    let dir = temp_dir("bwrap");
    let inp = dir.join("in.bin");
    let outp = dir.join("out.bin");
    let elf = dir.join("tiny.elf");
    fs::write(&inp, [0x00, 0x11, 0x22, 0x33]).unwrap();
    fs::write(&elf, minimal_x86_64_elf(0x90)).unwrap();

    // 1. `gndli --secure-os info <elf> --json` succeeds inside bwrap.
    let info_out = Command::new(gndli_bin())
        .args(["--secure-os", "info", elf.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(
        info_out.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&info_out.stderr)
    );
    let iv: Value = serde_json::from_slice(&info_out.stdout).unwrap();
    assert_eq!(iv["format"], "ELF");

    // 1b. `gndli fuzz --engine libafl` with nonexistent `GONDELI_FUZZ_BIN` fails loudly (never falls back to builtin).
    let missing_fuzz = Command::new(gndli_bin())
        .env("GONDELI_FUZZ_BIN", "/nonexistent/gndli-fuzz")
        .args([
            "fuzz",
            elf.to_str().unwrap(),
            "--engine",
            "libafl",
            "--input-at",
            "0x70000000",
        ])
        .output()
        .unwrap();
    assert_eq!(missing_fuzz.status.code(), Some(EXIT_RUNTIME));
    assert!(
        String::from_utf8_lossy(&missing_fuzz.stderr).contains("gndli-fuzz"),
        "stderr: {}",
        String::from_utf8_lossy(&missing_fuzz.stderr)
    );

    // 2. `gndli --secure-os patch --out` writes through isolated staging dir and commits cleanly.
    let patch_out = Command::new(gndli_bin())
        .args([
            "--secure-os",
            "patch",
            inp.to_str().unwrap(),
            "--out",
            outp.to_str().unwrap(),
            "--at",
            "0x1",
            "--hex",
            "aabb",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        patch_out.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&patch_out.stderr)
    );
    assert_eq!(fs::read(&outp).unwrap(), vec![0x00, 0xaa, 0xbb, 0x33]);
    let stray: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with(".gndli-os-stage-")
        })
        .collect();
    assert!(stray.is_empty(), "leftover staging dir: {stray:?}");

    // 3. `gndli --secure-os serve mcp` cannot read unbound host files (`/etc/passwd`),
    //    even if a caller tries to spoof `GNDLI_SECURE_OS_ACTIVE=1` from the host!
    let mut child = Command::new(gndli_bin())
        .env(OS_SANDBOX_ENV, "1")
        .args(["--secure-os", "serve", "mcp"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let payload = concat!(
        r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"project","arguments":{"action":"load","path":"/etc/passwd"}}}"#,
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
    let line = std::str::from_utf8(&res.stdout)
        .unwrap()
        .lines()
        .next()
        .unwrap();
    let rv: Value = serde_json::from_str(line).unwrap();
    assert_eq!(rv["result"]["isError"], true, "rv={rv}");

    fs::remove_dir_all(&dir).unwrap();
}

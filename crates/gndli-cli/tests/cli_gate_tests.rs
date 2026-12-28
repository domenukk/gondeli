//! CLI integration tests for Gate P+ wiring, `tracing` stderr isolation, `#445` `debug rca`
//! dynamic-fault recomputation, `project check-docs`, polyglot `info`, and `sandbox_os` flags.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_cli::args::{CliCommand, ProjectAction, QueryMode, parse_args};
use gndli_cli::error::{EXIT_OK, EXIT_RUNTIME, EXIT_USAGE};
use gndli_cli::run_with_io;
use gndli_cli::sandbox_os::build_bwrap_plan;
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
        "gndli_cli_gate_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn minimal_elf_with_code(code: &[u8]) -> Vec<u8> {
    let mut elf = vec![0u8; 64 + 56 + code.len().max(8)];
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
    elf[120..120 + code.len()].copy_from_slice(code);
    elf
}

#[test]
fn parses_gate_p_flags_and_enforces_policies() {
    let dir = temp_dir("parse");
    let elf_path = dir.join("t.elf");
    fs::write(&elf_path, minimal_elf_with_code(&[0x90, 0xc3])).unwrap();

    // `verify --recomp --profile --unverified-source`.
    match parse_args([
        "verify",
        "a.elf",
        "--recomp",
        "--profile",
        "rust2024",
        "--unverified-source",
    ])
    .unwrap()
    {
        CliCommand::Verify(v) => {
            assert!(v.recomp);
            assert_eq!(v.profile, "rust2024");
            assert!(v.unverified_source);
        }
        other => panic!("unexpected {other:?}"),
    }
    assert!(parse_args(["verify", "a.elf", "--recomp", "--profile", "bogus"]).is_err());

    // `--no-decompile` and `--secure` reject `verify --recomp`.
    let mut out = Vec::new();
    let mut err = Vec::new();
    assert_eq!(
        run_with_io(
            [
                "--no-decompile",
                "verify",
                elf_path.to_str().unwrap(),
                "--recomp"
            ],
            &mut out,
            &mut err,
        ),
        EXIT_RUNTIME
    );
    assert!(
        String::from_utf8_lossy(&err)
            .to_ascii_lowercase()
            .contains("no-decompile"),
        "err={}",
        String::from_utf8_lossy(&err)
    );

    out.clear();
    err.clear();
    assert_eq!(
        run_with_io(
            ["--secure", "verify", elf_path.to_str().unwrap(), "--recomp"],
            &mut out,
            &mut err,
        ),
        EXIT_RUNTIME
    );
    assert!(
        String::from_utf8_lossy(&err).contains("sandbox violation"),
        "err={}",
        String::from_utf8_lossy(&err)
    );

    // `query --fleet` and `query --taint-concolic`.
    match parse_args(["query", "--fleet", "/tmp/idx"]).unwrap() {
        CliCommand::Query(q) => {
            assert!(q.binary.as_os_str().is_empty());
            assert_eq!(
                q.mode,
                QueryMode::Fleet {
                    index_dir: PathBuf::from("/tmp/idx"),
                    expr: None,
                    cwe_scan: true,
                }
            );
        }
        other => panic!("unexpected {other:?}"),
    }
    match parse_args(["query", "--expr", "f(x)", "--fleet", "/tmp/idx"]).unwrap() {
        CliCommand::Query(q) => assert_eq!(
            q.mode,
            QueryMode::Fleet {
                index_dir: PathBuf::from("/tmp/idx"),
                expr: Some("f(x)".to_string()),
                cwe_scan: false,
            }
        ),
        other => panic!("unexpected {other:?}"),
    }
    assert!(parse_args(["query", "extra.elf", "--fleet", "/tmp/idx"]).is_err());
    assert!(parse_args(["query", "--fleet", "/tmp/idx", "--file", "q.gndql"]).is_err());

    match parse_args([
        "query",
        "a.elf",
        "--taint-concolic",
        "--target-addr",
        "0x1000",
    ])
    .unwrap()
    {
        CliCommand::Query(q) => assert_eq!(
            q.mode,
            QueryMode::TaintConcolic {
                target_addr: Some("0x1000".to_string()),
            }
        ),
        other => panic!("unexpected {other:?}"),
    }
    assert!(
        parse_args([
            "query",
            "a.elf",
            "--taint-concolic",
            "--symbolic-reg",
            "rax"
        ])
        .is_err()
    );

    // `emu --alloc-mode`.
    for (raw, expected) in [
        ("native", "native"),
        ("redzone", "redzone"),
        ("guard", "guard"),
        ("guard-underflow", "guard-underflow"),
        ("guard_underflow", "guard-underflow"),
    ] {
        match parse_args(["emu", "a.elf", "--alloc-mode", raw]).unwrap() {
            CliCommand::Emu(e) => assert_eq!(e.obs.alloc_mode.as_deref(), Some(expected)),
            other => panic!("unexpected {other:?}"),
        }
    }
    assert!(parse_args(["emu", "a.elf", "--alloc-mode", "preload"]).is_err());
    assert!(parse_args(["emu", "a.elf", "--alloc-mode", "bogus"]).is_err());

    // `project source-audit --r8-mapping --supply-chain`.
    match parse_args([
        "project",
        "source-audit",
        "a.elf",
        "--root",
        "src",
        "--r8-mapping",
        "m.txt",
        "--supply-chain",
        "sc.json",
    ])
    .unwrap()
    {
        CliCommand::Project(ProjectAction::SourceAudit {
            r8_mapping,
            supply_chain,
            ..
        }) => {
            assert_eq!(r8_mapping, Some(PathBuf::from("m.txt")));
            assert_eq!(supply_chain, Some(PathBuf::from("sc.json")));
        }
        other => panic!("unexpected {other:?}"),
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn check_docs_polyglot_info_tracing_stderr_fleet_and_sandbox_os() {
    let dir = temp_dir("runtime");
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..");
    let cli_doc = repo_root.join("docs").join("CLI.md");

    // 1. `project check-docs` succeeds on real repo `docs/CLI.md`.
    let mut out = Vec::new();
    let mut err = Vec::new();
    assert_eq!(
        run_with_io(
            [
                "project",
                "check-docs",
                "--path",
                cli_doc.to_str().unwrap(),
                "--json"
            ],
            &mut out,
            &mut err,
        ),
        EXIT_OK,
        "err={}",
        String::from_utf8_lossy(&err)
    );
    let ok_val: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(ok_val["ok"], true);
    assert_eq!(ok_val["missing"].as_array().unwrap().len(), 0);

    // 2. Truncated doc fails check, rejected on `--secure --update`, repaired by `--update`.
    let trunc_doc = dir.join("CLI_trunc.md");
    fs::write(&trunc_doc, "# CLI\n\n### `info`\n").unwrap();
    out.clear();
    err.clear();
    assert_eq!(
        run_with_io(
            [
                "project",
                "check-docs",
                "--path",
                trunc_doc.to_str().unwrap()
            ],
            &mut out,
            &mut err,
        ),
        EXIT_RUNTIME
    );
    assert!(String::from_utf8_lossy(&err).contains("missing subcommand"));

    out.clear();
    err.clear();
    assert_eq!(
        run_with_io(
            [
                "--secure",
                "project",
                "check-docs",
                "--path",
                trunc_doc.to_str().unwrap(),
                "--update",
            ],
            &mut out,
            &mut err,
        ),
        EXIT_RUNTIME
    );
    assert!(String::from_utf8_lossy(&err).contains("sandbox violation"));

    out.clear();
    err.clear();
    assert_eq!(
        run_with_io(
            [
                "project",
                "check-docs",
                "--path",
                trunc_doc.to_str().unwrap(),
                "--update",
                "--json",
            ],
            &mut out,
            &mut err,
        ),
        EXIT_OK,
        "err={}",
        String::from_utf8_lossy(&err)
    );
    let upd: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(upd["updated"], true);
    assert!(upd["added"].as_u64().unwrap() >= 20);

    out.clear();
    err.clear();
    assert_eq!(
        run_with_io(
            [
                "project",
                "check-docs",
                "--path",
                trunc_doc.to_str().unwrap()
            ],
            &mut out,
            &mut err,
        ),
        EXIT_OK
    );

    // 3. Polyglot `info` on minimal valid Wasm module (`\0asm\x01\0\0\0`).
    let wasm_path = dir.join("min.wasm");
    fs::write(&wasm_path, b"\0asm\x01\0\0\0").unwrap();
    out.clear();
    err.clear();
    assert_eq!(
        run_with_io(
            ["info", wasm_path.to_str().unwrap(), "--json"],
            &mut out,
            &mut err,
        ),
        EXIT_OK,
        "err={}",
        String::from_utf8_lossy(&err)
    );
    let winfo: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(winfo["arch"], "polyglot");
    assert!(winfo["runtime"].is_object(), "winfo={winfo}");

    // 4. `query --fleet` fails closed on empty dir (missing `manifest.gfi`) & symlink under `--secure`.
    let empty_fleet = dir.join("empty_fleet");
    fs::create_dir_all(&empty_fleet).unwrap();
    out.clear();
    err.clear();
    assert_eq!(
        run_with_io(
            ["query", "--fleet", empty_fleet.to_str().unwrap(), "--json"],
            &mut out,
            &mut err,
        ),
        EXIT_RUNTIME
    );
    #[cfg(unix)]
    {
        let sym_fleet = dir.join("sym_fleet");
        std::os::unix::fs::symlink(&empty_fleet, &sym_fleet).unwrap();
        out.clear();
        err.clear();
        assert_eq!(
            run_with_io(
                ["--secure", "query", "--fleet", sym_fleet.to_str().unwrap()],
                &mut out,
                &mut err,
            ),
            EXIT_RUNTIME
        );
        assert!(String::from_utf8_lossy(&err).contains("sandbox violation"));
    }

    // 5. `RUST_LOG=debug` writes tracing strictly to stderr, never polluting `--json` stdout.
    let elf_path = dir.join("noop.elf");
    fs::write(&elf_path, minimal_elf_with_code(&[0x90, 0xc3])).unwrap();
    let child = Command::new(gndli_bin())
        .env("RUST_LOG", "debug")
        .args(["info", elf_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(child.status.code(), Some(EXIT_OK));
    let parsed: Value = serde_json::from_slice(&child.stdout)
        .expect("stdout must remain clean JSON even with RUST_LOG=debug");
    assert_eq!(parsed["arch"], "x86_64");

    // 6. `sandbox_os` plan handles `--fleet`, `--r8-mapping`, `--supply-chain`, and `--alloc-mode`.
    let exe = std::env::current_exe().unwrap();
    let fleet_argv = vec![
        "--secure-os".to_string(),
        "query".to_string(),
        "--fleet".to_string(),
        empty_fleet.to_string_lossy().into_owned(),
        "--json".to_string(),
    ];
    let fleet_cmd = parse_args(&fleet_argv).unwrap();
    let fleet_plan = build_bwrap_plan(&exe, &fleet_argv, &fleet_cmd).unwrap();
    assert!(
        fleet_plan
            .binds
            .iter()
            .any(|b| b.read_only && b.host == empty_fleet)
    );

    let r8_path = dir.join("map.txt");
    let sc_path = dir.join("sc.json");
    let src_dir = dir.join("src");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(&r8_path, "com.example.A -> a:\n").unwrap();
    fs::write(&sc_path, "{}").unwrap();
    let audit_argv = vec![
        "--secure-os".to_string(),
        "project".to_string(),
        "source-audit".to_string(),
        elf_path.to_string_lossy().into_owned(),
        "--root".to_string(),
        src_dir.to_string_lossy().into_owned(),
        "--r8-mapping".to_string(),
        r8_path.to_string_lossy().into_owned(),
        "--supply-chain".to_string(),
        sc_path.to_string_lossy().into_owned(),
    ];
    let audit_cmd = parse_args(&audit_argv).unwrap();
    let audit_plan = build_bwrap_plan(&exe, &audit_argv, &audit_cmd).unwrap();
    for expected in [&elf_path, &src_dir, &r8_path, &sc_path] {
        assert!(
            audit_plan
                .binds
                .iter()
                .any(|b| b.read_only && &b.host == expected),
            "missing bind for {}",
            expected.display()
        );
    }

    let emu_argv = vec![
        "--secure-os".to_string(),
        "emu".to_string(),
        elf_path.to_string_lossy().into_owned(),
        "--alloc-mode".to_string(),
        "redzone".to_string(),
    ];
    let emu_cmd = parse_args(&emu_argv).unwrap();
    let emu_plan = build_bwrap_plan(&exe, &emu_argv, &emu_cmd).unwrap();
    assert!(emu_plan.binds.iter().any(|b| b.host == elf_path));
    assert_eq!(
        emu_plan
            .binds
            .iter()
            .filter(|b| b.guest.starts_with("/sandbox/in/"))
            .count(),
        1
    );

    // 6b. Default `project check-docs` (no `--path`) works under live `--secure-os` from repo root,
    //     and symlink rejection holds on `--update`.
    #[cfg(unix)]
    {
        let sym_doc = dir.join("sym_cli.md");
        std::os::unix::fs::symlink(&trunc_doc, &sym_doc).unwrap();
        out.clear();
        err.clear();
        assert_eq!(
            run_with_io(
                [
                    "project",
                    "check-docs",
                    "--path",
                    sym_doc.to_str().unwrap(),
                    "--update"
                ],
                &mut out,
                &mut err,
            ),
            EXIT_RUNTIME
        );
        assert!(String::from_utf8_lossy(&err).contains("sandbox violation"));
    }
    if gndli_cli::sandbox_os::find_bwrap().is_some() {
        let out_bwrap = Command::new(gndli_bin())
            .current_dir(&repo_root)
            .args(["--secure-os", "project", "check-docs", "--json"])
            .output()
            .unwrap();
        assert_eq!(
            out_bwrap.status.code(),
            Some(EXIT_OK),
            "stderr={}",
            String::from_utf8_lossy(&out_bwrap.stderr)
        );
        let parsed_bwrap: Value = serde_json::from_slice(&out_bwrap.stdout).unwrap();
        assert_eq!(parsed_bwrap["ok"], true);
    }

    // 7. Unknown `--alloc-mode` usage exit code.
    out.clear();
    err.clear();
    assert_eq!(
        run_with_io(
            ["emu", elf_path.to_str().unwrap(), "--alloc-mode", "invalid"],
            &mut out,
            &mut err,
        ),
        EXIT_USAGE
    );

    // 8. `#445` MINOR #1: `debug rca` recomputes classification from `final_fault_addr` after
    //    dynamic `emu_run` when `GONDELI_SLEIGH_DIR` is configured (`xor eax, eax; jmp rax`).
    if let Ok(sleigh_dir) = std::env::var("GONDELI_SLEIGH_DIR")
        && !sleigh_dir.is_empty()
    {
        let null_jmp_elf = dir.join("null_jmp.elf");
        // x86_64: `31 c0` (xor eax, eax); `ff e0` (jmp rax) -> jumps from 0x400078 (code) to 0x0.
        fs::write(
            &null_jmp_elf,
            minimal_elf_with_code(&[0x31, 0xc0, 0xff, 0xe0]),
        )
        .unwrap();
        out.clear();
        err.clear();
        let rc = run_with_io(
            [
                "debug",
                "rca",
                null_jmp_elf.to_str().unwrap(),
                "--sleigh-dir",
                &sleigh_dir,
                "--max-insns",
                "8",
                "--json",
            ],
            &mut out,
            &mut err,
        );
        assert_eq!(rc, EXIT_OK, "err={}", String::from_utf8_lossy(&err));
        let rca: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(rca["fault_addr"], "0x0", "rca={rca}");
        assert_eq!(
            rca["classification"], "null_page_deref",
            "expected classification recomputed from dynamic PC 0x0, got {rca}"
        );
        assert!(rca["segment"].is_null(), "rca={rca}");
    }

    fs::remove_dir_all(&dir).unwrap();
}

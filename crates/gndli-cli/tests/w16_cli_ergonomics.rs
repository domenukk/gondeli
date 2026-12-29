// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-16 CLI ergonomics and unification tests covering:
//! - Shared `EmuObservabilityFlags` + Lua flag parsing across `run`, `emu`, `sys`, `world run`, and `rehost`
//! - Fail-closed rejection of unsupported observability/Lua combinations (exit 2)
//! - Clean rejection of `--lua-dir` under `--secure` and `--secure-os` across all execution commands
//! - Grouped emulation-first top-level `--help` output, `serve world`, and preserved aliases
//! - `arm_virt` acceptance on `sys` / `rehost` and `project check-docs`
//! - Native `--strace`, `--trace-blocks`, `--drcov`, and `--jit-stats` support on `gndli run`

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_cli::args::{
    ALL_SUBCOMMANDS, CliCommand, EmuObservabilityFlags, SanitizeMode, ServeTarget, SysBoard,
    WorldCommand, parse_args, usage,
};
use gndli_cli::commands::execute_with_err;
use gndli_cli::docs_gen::sync_cli_docs;
use gndli_cli::error::{EXIT_OK, EXIT_RUNTIME, EXIT_USAGE};
use gndli_cli::run_with_io;
use gndli_cli::sandbox_os::build_bwrap_plan;
use serde_json::Value;

static DIR_SEQ: AtomicU64 = AtomicU64::new(0);

const BASE_ADDR: u64 = 0x0040_0000;
const ELF64_HDR_LEN: usize = 64;
const ELF64_PHDR_LEN: usize = 56;
const ELF64_CODE_OFF: usize = ELF64_HDR_LEN + ELF64_PHDR_LEN;
const ENTRY_ADDR: u64 = BASE_ADDR + ELF64_CODE_OFF as u64;

const EXEC_PREFIXES: &[(&str, &[&str])] = &[
    ("gndli run", &["run", "prog.elf"]),
    ("gndli emu", &["emu", "prog.elf"]),
    ("gndli sys", &["sys", "aarch64_virt"]),
    ("gndli world run", &["world", "run", "net.toml"]),
    ("gndli rehost", &["rehost", "fw.bin"]),
];

struct CliRun {
    code: i32,
    stdout: String,
    stderr: String,
}

fn run_cli(argv: &[&str]) -> CliRun {
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_with_io(argv.iter().copied(), &mut out, &mut err);
    CliRun {
        code,
        stdout: String::from_utf8(out).expect("utf8 stdout"),
        stderr: String::from_utf8(err).expect("utf8 stderr"),
    }
}

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "gndli_w16_cli_{label}_{}_{seq}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn extract_obs(cmd: CliCommand) -> EmuObservabilityFlags {
    match cmd {
        CliCommand::Run(r) => {
            assert_eq!(r.sanitize_modes, r.obs.sanitize_modes);
            r.obs
        }
        CliCommand::Emu(e) => e.obs,
        CliCommand::Sys(s) => s.obs,
        CliCommand::World(WorldCommand::Run(w)) => w.obs,
        CliCommand::Rehost(r) => r.obs,
        other => panic!("unexpected command variant: {other:?}"),
    }
}

fn make_hello_exit_elf(msg: &[u8], exit_code: u8) -> Vec<u8> {
    let mut code: Vec<u8> = Vec::new();
    code.extend_from_slice(&[0xb8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1 (SYS_write)
    code.extend_from_slice(&[0xbf, 0x01, 0x00, 0x00, 0x00]); // mov edi, 1
    code.extend_from_slice(&[0x48, 0xbe]); // movabs rsi, msg_va
    code.extend_from_slice(&0u64.to_le_bytes());
    code.push(0xba); // mov edx, len
    code.extend_from_slice(&(msg.len() as u32).to_le_bytes());
    code.extend_from_slice(&[0x0f, 0x05]); // syscall
    code.extend_from_slice(&[0xb8, 0xe7, 0x00, 0x00, 0x00]); // mov eax, 231 (SYS_exit_group)
    code.extend_from_slice(&[0x6a, exit_code, 0x5f, 0x0f, 0x05]); // push code; pop rdi; syscall
    let msg_va = ENTRY_ADDR + code.len() as u64;
    code[12..20].copy_from_slice(&msg_va.to_le_bytes());
    code.extend_from_slice(msg);

    let total = ELF64_CODE_OFF + code.len();
    let mut elf = vec![0u8; total];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    elf[5] = 1;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    elf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&ENTRY_ADDR.to_le_bytes());
    elf[32..40].copy_from_slice(&(ELF64_HDR_LEN as u64).to_le_bytes());
    elf[52..54].copy_from_slice(&(ELF64_HDR_LEN as u16).to_le_bytes());
    elf[54..56].copy_from_slice(&(ELF64_PHDR_LEN as u16).to_le_bytes());
    elf[56..58].copy_from_slice(&1u16.to_le_bytes());
    elf[64..68].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    elf[68..72].copy_from_slice(&5u32.to_le_bytes()); // PF_RX
    elf[80..88].copy_from_slice(&BASE_ADDR.to_le_bytes());
    elf[88..96].copy_from_slice(&BASE_ADDR.to_le_bytes());
    elf[96..104].copy_from_slice(&(total as u64).to_le_bytes());
    elf[104..112].copy_from_slice(&(total as u64).to_le_bytes());
    elf[112..120].copy_from_slice(&0x1000u64.to_le_bytes());
    elf[ELF64_CODE_OFF..].copy_from_slice(&code);
    elf
}

#[test]
fn shared_obs_and_lua_flags_parse_across_all_exec_commands() {
    let shared_flags = [
        "--lua-script",
        "hook.lua",
        "--lua-fuel",
        "42000",
        "--lua-memfs",
        "--record-ttd",
        "--strace=decode",
        "--sanitize",
        "asan,ubsan",
        "--jit-stats",
        "--drcov",
        "cov.drcov",
        "--trace-blocks",
    ];
    let mut reference: Option<EmuObservabilityFlags> = None;
    for &(label, prefix) in EXEC_PREFIXES {
        let mut argv: Vec<&str> = prefix.to_vec();
        argv.extend_from_slice(&shared_flags);
        let parsed = parse_args(&argv).unwrap_or_else(|e| panic!("{label}: {e}"));
        let obs = extract_obs(parsed);
        assert_eq!(obs.lua_script, Some(PathBuf::from("hook.lua")), "{label}");
        assert_eq!(obs.lua_fuel, Some(42_000), "{label}");
        assert!(obs.lua_memfs, "{label}");
        assert_eq!(obs.lua_dir, None, "{label}");
        assert!(obs.record_ttd, "{label}");
        assert_eq!(obs.strace.as_deref(), Some("decode"), "{label}");
        assert_eq!(obs.sanitize, Some(SanitizeMode::Asan), "{label}");
        assert_eq!(
            obs.sanitize_modes,
            vec![SanitizeMode::Asan, SanitizeMode::Ubsan],
            "{label}"
        );
        assert!(obs.jit_stats, "{label}");
        assert_eq!(obs.drcov, Some(PathBuf::from("cov.drcov")), "{label}");
        assert!(obs.trace_blocks, "{label}");
        if let Some(ref expected) = reference {
            assert_eq!(&obs, expected, "{label} differed from baseline parse");
        } else {
            reference = Some(obs);
        }

        // `--lua-path` alias and `--lua-dir` parse identically across all 5 commands.
        let mut dir_argv: Vec<&str> = prefix.to_vec();
        dir_argv.extend_from_slice(&["--lua-path=alt.lua", "--lua-dir", "work"]);
        let dir_obs = extract_obs(parse_args(&dir_argv).expect("parse lua-dir"));
        assert_eq!(
            dir_obs.lua_script,
            Some(PathBuf::from("alt.lua")),
            "{label}"
        );
        assert_eq!(dir_obs.lua_dir, Some(PathBuf::from("work")), "{label}");
        assert!(!dir_obs.lua_memfs, "{label}");
    }

    // Invalid Lua flag combinations fail uniformly with EXIT_USAGE across all 5 commands.
    let invalid_sets: &[&[&str]] = &[
        &["--lua-fuel", "10"],
        &["--lua-memfs"],
        &["--lua-dir", "work"],
        &["--lua-script", "h.lua", "--lua-memfs", "--lua-dir", "work"],
        &["--lua-script", "h.lua", "--lua-fuel", "0"],
    ];
    for &(label, prefix) in EXEC_PREFIXES {
        for &bad in invalid_sets {
            let mut argv: Vec<&str> = prefix.to_vec();
            argv.extend_from_slice(bad);
            let res = run_cli(&argv);
            assert_eq!(
                res.code, EXIT_USAGE,
                "{label} {bad:?}: stderr={}",
                res.stderr
            );
        }
    }
}

#[test]
fn unsupported_obs_combinations_fail_closed_with_usage_error() {
    let dir = temp_dir("unsupported");
    let script = dir.join("h.lua");
    let drcov = dir.join("cov.drcov");
    fs::write(&script, "local x = 1\n").expect("write script");
    let script_s = script.to_string_lossy().into_owned();
    let drcov_s = drcov.to_string_lossy().into_owned();

    for extra in [
        vec!["--record-ttd"],
        vec!["--lua-script", &script_s],
        vec!["--taint"],
        vec!["--sanitize", "lsan"],
        vec!["--attack", "glitch"],
    ] {
        let mut argv = vec!["run", "missing.elf"];
        argv.extend_from_slice(&extra);
        let res = run_cli(&argv);
        assert_eq!(res.code, EXIT_USAGE, "run {extra:?}: {}", res.stderr);
        assert!(
            res.stderr.contains("gndli run") && res.stderr.contains("not supported"),
            "run {extra:?}: {}",
            res.stderr
        );
    }

    for &(label, prefix) in &[
        ("gndli world run", &["world", "run", "missing.toml"][..]),
        ("gndli rehost", &["rehost", "missing.bin"][..]),
    ] {
        for extra in [
            vec!["--strace"],
            vec!["--trace-blocks"],
            vec!["--drcov", &drcov_s],
            vec!["--jit-stats"],
            vec!["--record-ttd"],
            vec!["--sanitize", "asan"],
            vec!["--lua-script", &script_s],
        ] {
            let mut argv: Vec<&str> = prefix.to_vec();
            argv.extend_from_slice(&extra);
            let res = run_cli(&argv);
            assert_eq!(res.code, EXIT_USAGE, "{label} {extra:?}: {}", res.stderr);
            assert!(
                res.stderr.contains(label) && res.stderr.contains("not supported"),
                "{label} {extra:?}: {}",
                res.stderr
            );
        }
        assert!(
            !drcov.exists(),
            "{label} must not create --drcov on rejection"
        );
    }

    // `--secure` rejects `--drcov` as a sandbox violation across all 5 execution commands.
    for &(label, prefix) in EXEC_PREFIXES {
        let mut argv = vec!["--secure"];
        argv.extend_from_slice(prefix);
        argv.extend_from_slice(&["--drcov", &drcov_s]);
        let res = run_cli(&argv);
        assert_eq!(res.code, EXIT_RUNTIME, "{label}: {}", res.stderr);
        assert!(
            res.stderr.contains("sandbox violation"),
            "{label}: {}",
            res.stderr
        );
    }

    fs::remove_dir_all(&dir).expect("cleanup");
}

#[test]
fn secure_rejects_lua_dir_across_all_exec_commands() {
    let dir = temp_dir("lua_dir_sec");
    let script = dir.join("ok.lua");
    fs::write(&script, "local x = 1\n").expect("write script");
    let s = script.to_string_lossy().into_owned();
    let d = dir.to_string_lossy().into_owned();

    for &(label, prefix) in EXEC_PREFIXES {
        for flag in ["--secure", "--secure-os"] {
            let mut argv = vec![flag];
            argv.extend_from_slice(prefix);
            argv.extend_from_slice(&["--lua-script", &s, "--lua-dir", &d]);
            let res = run_cli(&argv);
            assert_eq!(res.code, EXIT_RUNTIME, "{label} {flag}: {}", res.stderr);
            assert!(
                res.stderr.contains("sandbox violation") && res.stderr.contains("--lua-dir"),
                "{label} {flag}: expected --lua-dir sandbox violation, got: {}",
                res.stderr
            );
        }

        // Trailing `--secure` also fails closed.
        let mut trailing: Vec<&str> = prefix.to_vec();
        trailing.extend_from_slice(&["--lua-script", &s, "--lua-dir", &d, "--secure"]);
        let res = run_cli(&trailing);
        assert_eq!(res.code, EXIT_RUNTIME, "{label} trailing: {}", res.stderr);
        assert!(
            res.stderr.contains("sandbox violation") && res.stderr.contains("--lua-dir"),
            "{label} trailing: {}",
            res.stderr
        );

        // Direct `execute_with_err` invocation (bypassing `lib.rs`) also rejects `--lua-dir`.
        let parsed = parse_args(&trailing).expect("parse trailing secure");
        let mut out = Vec::new();
        let mut err = Vec::new();
        let exec_err = execute_with_err(parsed, &mut out, &mut err)
            .expect_err("direct execute_with_err must reject --lua-dir under --secure");
        let msg = exec_err.to_string();
        assert!(
            msg.contains("sandbox violation") && msg.contains("--lua-dir"),
            "{label} direct: {msg}"
        );
    }

    fs::remove_dir_all(&dir).expect("cleanup");
}

#[test]
fn top_level_help_is_grouped_emulation_first_and_preserves_aliases() {
    let help = usage(None);
    let headings = [
        "Emulation & Rehosting:",
        "Bug Finding & Instrumentation:",
        "Projects, Specs & Servers:",
        "Inspection & Static Analysis:",
    ];
    let positions: Vec<usize> = headings
        .iter()
        .map(|h| help.find(h).unwrap_or_else(|| panic!("missing `{h}`")))
        .collect();
    for pair in positions.windows(2) {
        assert!(pair[0] < pair[1], "group headings out of order: {help}");
    }
    let env_pos = help.find("Environment:").expect("Environment heading");
    assert!(positions[3] < env_pos);

    let expected_groups: &[(&[&str], usize, usize)] = &[
        (
            &["run", "emu", "sys", "world", "rehost", "debug"],
            positions[0],
            positions[1],
        ),
        (
            &["fuzz", "rewrite", "patch", "asm", "query", "diff", "verify"],
            positions[1],
            positions[2],
        ),
        (
            &["project", "spec", "serve", "mcp", "web", "collab"],
            positions[2],
            positions[3],
        ),
        (
            &[
                "info",
                "load",
                "disasm",
                "objdump",
                "ir",
                "unpack",
                "decompile",
            ],
            positions[3],
            env_pos,
        ),
    ];
    let mut seen = 0usize;
    for &(members, start, end) in expected_groups {
        let section = &help[start..end];
        for &cmd in members {
            let needle = format!("\n  {cmd} ");
            assert!(
                section.contains(&needle),
                "expected `{cmd}` inside section:\n{section}"
            );
            seen += 1;
        }
    }
    assert_eq!(seen, ALL_SUBCOMMANDS.len());

    assert!(help.contains("serve mcp|web|collab|world|daemon"));
    assert!(usage(Some("serve")).contains("mcp|web|collab|world|daemon"));

    // `serve world` aliases `world serve` and remains blocked under `--secure` / `--secure-os`.
    match parse_args(["serve", "world", "net.toml", "--bind", "127.0.0.1:0"]).expect("serve world")
    {
        CliCommand::Serve(ServeTarget::World(w)) => {
            assert_eq!(w.spec, Some(PathBuf::from("net.toml")));
            assert_eq!(w.bind, "127.0.0.1:0");
        }
        other => panic!("unexpected {other:?}"),
    }
    let sec_world = run_cli(&["--secure", "serve", "world", "net.toml"]);
    assert_eq!(sec_world.code, EXIT_RUNTIME);
    assert!(sec_world.stderr.contains("sandbox violation"));
    let exe = std::env::current_exe().expect("current_exe");
    let sw_argv = ["--secure-os", "serve", "world", "net.toml"].map(String::from);
    let sw_cmd = parse_args(&sw_argv).expect("parse serve world secure-os");
    let sw_err = build_bwrap_plan(&exe, &sw_argv, &sw_cmd).expect_err("reject serve world");
    assert!(sw_err.to_string().contains("sandbox violation"));

    // Existing aliases remain intact.
    assert!(matches!(
        parse_args(["mcp"]).expect("mcp"),
        CliCommand::Mcp(_)
    ));
    assert!(matches!(
        parse_args(["web"]).expect("web"),
        CliCommand::Web(_)
    ));
    assert!(matches!(
        parse_args(["collab"]).expect("collab"),
        CliCommand::Collab(_)
    ));
    assert!(matches!(
        parse_args(["objdump", "-d", "a.elf"]).expect("objdump"),
        CliCommand::Objdump(_)
    ));

    // `sync_cli_docs` emits sections in emulation-first order.
    let (synced, added) = sync_cli_docs("# Empty\n");
    assert_eq!(added, ALL_SUBCOMMANDS.len());
    let run_idx = synced.find("### `run`").expect("run heading");
    let decomp_idx = synced.find("### `decompile`").expect("decompile heading");
    assert!(run_idx < decomp_idx);

    // No guardrail-triggering or internal-wave phrases in any CLI usage string.
    let forbidden = ["attack simulation", "clean-room", "g19", "malware"];
    let mut topics: Vec<Option<&str>> = vec![None];
    topics.extend(ALL_SUBCOMMANDS.iter().copied().map(Some));
    for topic in topics {
        let lower = usage(topic).to_ascii_lowercase();
        for phrase in forbidden {
            assert!(
                !lower.contains(phrase),
                "usage({topic:?}) contains forbidden phrase `{phrase}`"
            );
        }
    }
}

#[test]
fn sys_and_rehost_accept_arm_virt_and_check_docs_passes() {
    assert!(usage(Some("sys")).contains("arm_virt"));
    assert!(usage(Some("rehost")).contains("arm_virt"));

    match parse_args(["sys", "arm_virt"]).expect("parse sys arm_virt") {
        CliCommand::Sys(s) => {
            assert_eq!(s.board, SysBoard::ArmVirt);
            assert_eq!(s.board.as_str(), "arm_virt");
        }
        other => panic!("unexpected {other:?}"),
    }
    match parse_args(["rehost", "fw.bin", "--board", "arm_virt"]).expect("parse rehost arm_virt") {
        CliCommand::Rehost(r) => assert_eq!(r.board, SysBoard::ArmVirt),
        other => panic!("unexpected {other:?}"),
    }

    // `gndli-cli` must not prematurely reject `arm_virt` with a usage error.
    let res = run_cli(&["sys", "arm_virt", "--quanta", "1"]);
    assert_ne!(
        res.code, EXIT_USAGE,
        "gndli-cli prematurely rejected arm_virt: {}",
        res.stderr
    );

    // `project check-docs` passes on `docs/CLI.md`.
    let docs_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/CLI.md");
    let check = run_cli(&[
        "project",
        "check-docs",
        "--path",
        docs_path.to_str().expect("utf8 docs path"),
        "--json",
    ]);
    assert_eq!(check.code, EXIT_OK, "stderr={}", check.stderr);
    let parsed: Value = serde_json::from_str(&check.stdout).expect("json check-docs");
    assert_eq!(parsed["ok"], true);
}

#[test]
fn run_supports_strace_trace_blocks_drcov_and_jit_stats_on_static_elf() {
    let dir = temp_dir("run_obs");
    let elf_path = dir.join("hi.elf");
    let cov_path = dir.join("hi.drcov");
    fs::write(&elf_path, make_hello_exit_elf(b"hi\n", 0)).expect("write elf");
    let elf_s = elf_path.to_string_lossy().into_owned();
    let cov_s = cov_path.to_string_lossy().into_owned();

    // Baseline JSON omits optional observability fields and text mode keeps stderr empty.
    let base_text = run_cli(&["run", &elf_s]);
    assert_eq!(base_text.code, EXIT_OK, "stderr={}", base_text.stderr);
    assert_eq!(base_text.stdout, "hi\n");
    assert!(base_text.stderr.is_empty(), "stderr={}", base_text.stderr);

    let base_json = run_cli(&["run", &elf_s, "--json"]);
    assert_eq!(base_json.code, EXIT_OK);
    let bv: Value = serde_json::from_str(&base_json.stdout).expect("base json");
    assert!(bv.get("strace").is_none());
    assert!(bv.get("drcov_path").is_none());
    assert!(bv.get("executed_blocks").is_none());
    assert!(bv.get("jit_stats").is_none());

    // Observability flags emit real strace, blocks, DrCov v2, and Tier-0/JIT counters.
    let obs_json = run_cli(&[
        "run",
        &elf_s,
        "--strace=summary",
        "--trace-blocks",
        "--drcov",
        &cov_s,
        "--jit-stats",
        "--json",
    ]);
    assert_eq!(obs_json.code, EXIT_OK, "stderr={}", obs_json.stderr);
    let ov: Value = serde_json::from_str(&obs_json.stdout).expect("obs json");
    let strace = ov["strace"].as_array().expect("strace array");
    assert!(
        strace
            .iter()
            .any(|line| line.as_str().is_some_and(|s| s.contains("exit(0)"))),
        "strace={strace:?}"
    );
    let blocks = ov["executed_blocks"].as_array().expect("executed_blocks");
    assert!(!blocks.is_empty(), "expected non-empty executed_blocks");
    assert!(ov["drcov_blocks"].as_u64().unwrap_or(0) >= 1);
    assert!(ov["jit_stats"]["tier0_insns"].as_u64().unwrap_or(0) > 0);
    let cov_bytes = fs::read(&cov_path).expect("read drcov");
    assert!(cov_bytes.starts_with(b"DRCOV VERSION: 2\n"));

    fs::remove_dir_all(&dir).expect("cleanup");
}

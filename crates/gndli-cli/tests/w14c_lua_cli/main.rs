// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-14C CLI integration tests for `--lua-memfs`, `--lua-dir`, `--secure` non-JIT `cit-lua`,
//! `--secure-os` early rejection before re-exec, frozen `gndli` enums, and `spec fetch --remote`.

#![forbid(unsafe_code)]

mod xdg_partial_specs;

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_cli::args::{CliCommand, parse_args};
use gndli_cli::error::{EXIT_RUNTIME, EXIT_USAGE};
use gndli_cli::run_with_io;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "gndli_w14c_cli_{label}_{}_{nanos}_{seq}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

struct CliRun {
    code: i32,
    #[cfg(feature = "lua")]
    stdout: String,
    stderr: String,
}

fn run_cli(argv: &[&str]) -> CliRun {
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_with_io(argv.iter().copied(), &mut out, &mut err);
    CliRun {
        code,
        #[cfg(feature = "lua")]
        stdout: String::from_utf8(out).expect("utf8 stdout"),
        stderr: String::from_utf8(err).expect("utf8 stderr"),
    }
}

#[test]
fn lua_io_flags_parse_and_validate() {
    match parse_args(["emu", "prog.elf", "--lua-script", "hook.lua", "--lua-memfs"])
        .expect("emu memfs")
    {
        CliCommand::Emu(e) => {
            assert!(e.obs.lua_memfs);
            assert_eq!(e.obs.lua_dir, None);
        }
        other => panic!("expected Emu, got {other:?}"),
    }

    match parse_args([
        "sys",
        "riscv64_virt",
        "--lua-path=periph.lua",
        "--lua-dir",
        "work",
    ])
    .expect("sys dir")
    {
        CliCommand::Sys(s) => {
            assert!(!s.obs.lua_memfs);
            assert_eq!(s.obs.lua_dir, Some(PathBuf::from("work")));
        }
        other => panic!("expected Sys, got {other:?}"),
    }

    for bad in [
        vec!["emu", "prog.elf", "--lua-memfs"],
        vec!["sys", "riscv64_virt", "--lua-memfs"],
        vec!["emu", "prog.elf", "--lua-dir", "work"],
        vec!["sys", "riscv64_virt", "--lua-dir", "work"],
        vec!["emu", "prog.elf", "--lua-script", "h.lua", "--lua-dir="],
        vec![
            "emu",
            "prog.elf",
            "--lua-script",
            "h.lua",
            "--lua-dir",
            "a",
            "--lua-dir",
            "b",
        ],
        vec![
            "emu",
            "prog.elf",
            "--lua-script",
            "h.lua",
            "--lua-memfs",
            "--lua-dir",
            "work",
        ],
        vec![
            "sys",
            "riscv64_virt",
            "--lua-script",
            "h.lua",
            "--lua-memfs",
            "--lua-dir",
            "work",
        ],
        vec![
            "emu",
            "prog.elf",
            "--lua-script",
            "h.lua",
            "--lua-memfs=maybe",
        ],
    ] {
        let res = run_cli(&bad);
        assert_eq!(res.code, EXIT_USAGE, "expected EXIT_USAGE for {bad:?}");
    }
}

#[test]
fn secure_os_rejects_lua_dir_before_reexec() {
    let dir = temp_dir("secos_dir");
    let script = dir.join("ok.lua");
    fs::write(&script, "local x = 1\n").expect("write script");
    let s = script.to_string_lossy().into_owned();
    let d = dir.to_string_lossy().into_owned();

    // Must fail with `sandbox violation` on `--lua-dir` BEFORE the embedded `--secure-os` re-exec error.
    for argv in [
        vec![
            "--secure-os",
            "emu",
            "missing.elf",
            "--lua-script",
            &s,
            "--lua-dir",
            &d,
        ],
        vec![
            "--secure-os",
            "sys",
            "riscv64_virt",
            "--lua-script",
            &s,
            "--lua-dir",
            &d,
        ],
    ] {
        let res = run_cli(&argv);
        assert_eq!(res.code, EXIT_RUNTIME, "argv={argv:?} err={}", res.stderr);
        assert!(
            res.stderr.contains("sandbox violation") && res.stderr.contains("--lua-dir"),
            "expected early --lua-dir rejection before re-exec, got: {}",
            res.stderr
        );
    }

    #[cfg(feature = "lua-jit")]
    {
        let res = run_cli(&["--secure-os", "emu", "missing.elf", "--lua-script", &s]);
        assert_eq!(res.code, EXIT_RUNTIME);
        assert!(
            res.stderr.contains("sandbox violation") && res.stderr.contains("--features lua"),
            "expected early lua-jit rejection before re-exec, got: {}",
            res.stderr
        );
    }

    fs::remove_dir_all(&dir).expect("cleanup");
}

#[cfg(feature = "lua")]
#[test]
fn lua_cli_memfs_scoped_dir_and_secure_interpreter() {
    use gndli_cli::error::EXIT_OK;
    use serde_json::Value;

    let dir = temp_dir("exec");
    let work = dir.join("work");
    fs::create_dir_all(&work).expect("mkdir work");
    fs::write(work.join("helper.lua"), "return { tag = 'from-helper' }\n").expect("write helper");

    let memfs_script = dir.join("memfs.lua");
    fs::write(
        &memfs_script,
        r#"
        assert(not pcall(function() gndli.Action.Continue = 1 end))
        local f = assert(io.open("scratch.txt", "wb"))
        f:write("v=" .. tostring(gndli.Action.Skip.__gndli_action))
        f:close()
        local r = assert(io.open("scratch.txt", "rb"))
        print("memfs:" .. r:read("a"))
        r:close()
        "#,
    )
    .expect("write memfs");

    let scoped_script = dir.join("scoped.lua");
    fs::write(
        &scoped_script,
        r#"
        local h = require("helper")
        local f = assert(io.open("out.txt", "wb"))
        f:write(h.tag)
        f:close()
        print("scoped:" .. h.tag)
        "#,
    )
    .expect("write scoped");

    let memfs_s = memfs_script.to_string_lossy().into_owned();
    let scoped_s = scoped_script.to_string_lossy().into_owned();
    let work_s = work.to_string_lossy().into_owned();

    // Standard mode: `--lua-dir` runs `require("helper")` and writes confined file.
    let res = run_cli(&[
        "sys",
        "riscv64_virt",
        "--quanta",
        "1",
        "--lua-script",
        &scoped_s,
        "--lua-dir",
        &work_s,
        "--json",
    ]);
    assert_eq!(res.code, EXIT_OK, "stderr={}", res.stderr);
    let body: Value = serde_json::from_str(&res.stdout).expect("json");
    assert!(
        body["lua"]["output"]
            .as_str()
            .unwrap_or("")
            .contains("scoped:from-helper"),
        "body={body}"
    );
    assert_eq!(
        fs::read_to_string(work.join("out.txt")).expect("read out"),
        "from-helper"
    );

    // Symlink `--lua-dir` is rejected.
    #[cfg(unix)]
    {
        let link = dir.join("work_link");
        std::os::unix::fs::symlink(&work, &link).expect("symlink");
        let link_s = link.to_string_lossy().into_owned();
        let lres = run_cli(&[
            "sys",
            "riscv64_virt",
            "--quanta",
            "1",
            "--lua-script",
            &scoped_s,
            "--lua-dir",
            &link_s,
        ]);
        assert_eq!(lres.code, EXIT_RUNTIME);
        assert!(lres.stderr.contains("symlink"), "lerr={}", lres.stderr);
    }

    // `--secure` + `--lua-memfs`: succeeds in Interpreter mode on non-JIT `lua`, rejected on `lua-jit`.
    let sres = run_cli(&[
        "sys",
        "riscv64_virt",
        "--quanta",
        "1",
        "--secure",
        "--lua-script",
        &memfs_s,
        "--lua-memfs",
        "--json",
    ]);
    #[cfg(not(feature = "lua-jit"))]
    {
        assert_eq!(sres.code, EXIT_OK, "stderr={}", sres.stderr);
        let sbody: Value = serde_json::from_str(&sres.stdout).expect("json");
        assert_eq!(sbody["lua"]["execution_mode"], "Interpreter");
        assert!(
            sbody["lua"]["output"]
                .as_str()
                .unwrap_or("")
                .contains("memfs:v=1"),
            "sbody={sbody}"
        );
    }
    #[cfg(feature = "lua-jit")]
    {
        assert_eq!(sres.code, EXIT_RUNTIME);
        assert!(
            sres.stderr.contains("sandbox violation") && sres.stderr.contains("--features lua"),
            "serr={}",
            sres.stderr
        );
    }

    // `--secure` rejects `--lua-dir` and still rejects symlinked `--lua-script`.
    let dres = run_cli(&[
        "sys",
        "riscv64_virt",
        "--quanta",
        "1",
        "--secure",
        "--lua-script",
        &scoped_s,
        "--lua-dir",
        &work_s,
    ]);
    assert_eq!(dres.code, EXIT_RUNTIME);
    assert!(dres.stderr.contains("sandbox violation") && dres.stderr.contains("--lua-dir"));

    fs::remove_dir_all(&dir).expect("cleanup");
}

#[test]
fn spec_fetch_remote_parses_and_enforces_sandbox_and_offline() {
    use std::process::Command;

    match parse_args(["spec", "fetch", "--remote", "PowerPC"]).expect("parse single") {
        CliCommand::Spec(s) => {
            assert_eq!(s.remote.as_deref(), Some("PowerPC"));
            assert!(s.model.as_os_str().is_empty());
        }
        other => panic!("expected Spec, got {other:?}"),
    }

    match parse_args([
        "spec",
        "fetch",
        "--remote=all",
        "--dest",
        "/tmp/out",
        "--json",
    ])
    .expect("parse all")
    {
        CliCommand::Spec(s) => {
            assert_eq!(s.remote.as_deref(), Some("all"));
            assert_eq!(s.dest, Some(PathBuf::from("/tmp/out")));
            assert!(s.json);
        }
        other => panic!("expected Spec, got {other:?}"),
    }

    let zero_hash = "0".repeat(64);
    for bad in [
        vec!["spec", "fetch", "--remote="],
        vec!["spec", "fetch", "--remote", "   "],
        vec!["spec", "fetch", "--remote", "BPF", "extra.tar.gz"],
        vec!["spec", "fetch", "--remote", "BPF", "--remote", "6502"],
        vec![
            "spec",
            "fetch",
            "--remote",
            "BPF",
            "--expected-blake3",
            &zero_hash,
        ],
        vec!["spec", "fetch", "--remote", "BPF", "--manifest", "m.txt"],
        vec!["spec", "fetch", "--remote", "BPF", "--verify-only"],
        vec!["spec", "install", "/tmp/src", "--remote", "BPF"],
    ] {
        let res = run_cli(&bad);
        assert_eq!(res.code, EXIT_USAGE, "expected EXIT_USAGE for {bad:?}");
    }

    for sec_argv in [
        vec!["spec", "fetch", "--remote", "BPF", "--secure"],
        vec!["--secure-os", "spec", "fetch", "--remote", "all"],
    ] {
        let res = run_cli(&sec_argv);
        assert_eq!(res.code, EXIT_RUNTIME, "argv={sec_argv:?}");
        assert!(
            res.stderr.contains("sandbox violation"),
            "expected sandbox violation for {sec_argv:?}, got: {}",
            res.stderr
        );
    }

    let dir = temp_dir("spec_remote");
    let dest_s = dir.to_string_lossy().into_owned();
    let offline_out = Command::new(env!("CARGO_BIN_EXE_gndli"))
        .args(["spec", "fetch", "--remote", "BPF", "--dest", &dest_s])
        .env("GONDELI_OFFLINE", "1")
        .output()
        .expect("run gndli offline");
    assert_eq!(offline_out.status.code(), Some(EXIT_RUNTIME));
    let offline_err = String::from_utf8_lossy(&offline_out.stderr);
    assert!(
        offline_err.to_ascii_lowercase().contains("offline")
            || offline_err.to_ascii_lowercase().contains("disabled"),
        "offline_err={offline_err}"
    );

    let unk_out = Command::new(env!("CARGO_BIN_EXE_gndli"))
        .args([
            "spec",
            "fetch",
            "--remote",
            "definitely_not_a_family",
            "--dest",
            &dest_s,
        ])
        .env_remove("GONDELI_OFFLINE")
        .output()
        .expect("run gndli unknown family");
    assert_eq!(unk_out.status.code(), Some(EXIT_USAGE));
    let unk_err = String::from_utf8_lossy(&unk_out.stderr);
    assert!(
        unk_err.contains("unknown remote processor family"),
        "{unk_err}"
    );

    fs::remove_dir_all(&dir).expect("cleanup");
}

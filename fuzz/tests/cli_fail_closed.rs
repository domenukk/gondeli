// SPDX-License-Identifier: MIT OR Apache-2.0
//! Process-level CLI integration checks verifying fail-closed exit codes, `--secure`,
//! `--sancov-8bit`, multi-core `--launcher` dispatch, and `gndli-fuzz-stateful` fault injection.

#![forbid(unsafe_code)]

use std::fs;
use std::net::{Ipv4Addr, TcpListener};
use std::path::PathBuf;
use std::process::Command;

use gndli_fuzz::{ChannelId, FuzzReport, TraceFrame};

fn reserve_free_port() -> u16 {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("bind ephemeral port");
    listener.local_addr().expect("local addr").port()
}

fn resolve_test_sleigh_dir() -> Option<PathBuf> {
    std::env::var_os("GONDELI_SLEIGH_DIR")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("GONDELI_GHIDRA_SLA_DIR").filter(|v| !v.is_empty()))
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
}

#[test]
fn unsupported_and_secure_flags_exit_nonzero_with_message() {
    let bin = env!("CARGO_BIN_EXE_gndli-fuzz");
    for (args, expected_substr) in [
        (&["--fuzztruction-net"][..], "gndli-fuzz-stateful"),
        (&["--fault-rate-bps", "500"][..], "gndli-fuzz-stateful"),
        (&["--launcher", "--cores", "0,0"][..], "duplicate core"),
        (&["--launcher", "--broker-port", "0"][..], "broker_port"),
        (&["--secure", "--jit"][..], "--secure"),
        (&["--secure", "--lua-mutator", "m.lua"][..], "--secure"),
        (&["--secure", "--launcher"][..], "--secure"),
        (&["--secure", "--cores", "0"][..], "--secure"),
        (&["--secure", "--broker-port", "1400"][..], "--secure"),
        (&["--secure", "--secure=false"][..], "downgrade"),
        (&["--secure=1"][..], "invalid boolean"),
        (&["--nautilus"][..], "grammar_file"),
        (&["--map-size", "999999999"][..], "map_size"),
        (&["--input-max-len", "999999999"][..], "input_max_len"),
        (&["--cmplog-capacity", "999999999"][..], "cmplog_capacity"),
    ] {
        let out = Command::new(bin)
            .args(args)
            .env_remove("GONDELI_SLEIGH_DIR")
            .env_remove("GONDELI_GHIDRA_SLA_DIR")
            .output()
            .expect("spawn gndli-fuzz");
        assert!(
            !out.status.success(),
            "expected non-zero exit for {args:?}, stdout={}, stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(expected_substr),
            "expected stderr for {args:?} to contain `{expected_substr}`, got `{stderr}`"
        );
    }
}

#[cfg(not(feature = "lua"))]
#[test]
fn lua_mutator_flag_exits_nonzero_without_lua_feature() {
    let bin = env!("CARGO_BIN_EXE_gndli-fuzz");
    let out = Command::new(bin)
        .args(["--lua-mutator", "nonexistent.lua"])
        .env_remove("GONDELI_SLEIGH_DIR")
        .env_remove("GONDELI_GHIDRA_SLA_DIR")
        .output()
        .expect("spawn gndli-fuzz");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("--features lua"),
        "expected feature hint in stderr, got `{stderr}`"
    );
}

#[test]
fn stateful_binary_injects_fuzztruction_net_faults_deterministically() {
    let bin = env!("CARGO_BIN_EXE_gndli-fuzz-stateful");
    let dir = std::env::temp_dir().join(format!("gndli-stateful-cli-{}", std::process::id()));
    let _rm = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    let trace_in = dir.join("trace.json");
    let trace_out = dir.join("faulted.json");
    let frames = vec![
        TraceFrame {
            channel: ChannelId::Socket(80),
            bytes: b"GET / HTTP/1.1".to_vec(),
        },
        TraceFrame {
            channel: ChannelId::Ipc(1),
            bytes: b"PING".to_vec(),
        },
    ];
    fs::write(
        &trace_in,
        serde_json::to_vec_pretty(&frames).expect("encode frames"),
    )
    .expect("write trace");

    let out = Command::new(bin)
        .args([
            "inject-faults",
            "--trace",
            trace_in.to_str().expect("utf8 path"),
            "--rate-bps",
            "10000",
            "--seed",
            "42",
            "--out",
            trace_out.to_str().expect("utf8 out"),
        ])
        .output()
        .expect("spawn gndli-fuzz-stateful");
    assert!(
        out.status.success(),
        "gndli-fuzz-stateful failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mutated: Vec<TraceFrame> =
        serde_json::from_slice(&fs::read(&trace_out).expect("read out")).expect("parse out");
    assert_ne!(mutated, frames, "expected deterministic fault mutation");
    let _rm2 = fs::remove_dir_all(&dir);
}

#[test]
fn multicore_launcher_and_sancov_8bit_cli_run_when_sleigh_present() {
    let Some(sleigh_dir) = resolve_test_sleigh_dir() else {
        return;
    };
    let bin = env!("CARGO_BIN_EXE_gndli-fuzz");
    // Simple x86_64 `hlt` (`0xf4`) so every iteration exits cleanly in 1 instruction.
    let port = reserve_free_port();
    let out = Command::new(bin)
        .args([
            "--processors-dir",
            sleigh_dir.to_str().expect("utf8 sleigh dir"),
            "--raw-hex",
            "f4",
            "--input-at",
            "0x2000",
            "--input-max-len",
            "16",
            "--max-iters",
            "12",
            "--max-insns",
            "16",
            "--sancov-8bit",
            "--launcher",
            "--cores",
            "0",
            "--broker-port",
            &port.to_string(),
            "--no-calibration",
            "--json",
        ])
        .output()
        .expect("spawn gndli-fuzz --launcher");
    assert!(
        out.status.success(),
        "gndli-fuzz --launcher failed: stdout={}, stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let report: FuzzReport = serde_json::from_slice(&out.stdout).unwrap_or_else(|err| {
        panic!(
            "expected single valid JSON report from launcher root, err={err}, stdout={}",
            String::from_utf8_lossy(&out.stdout)
        )
    });
    assert!(
        report.executions >= 12,
        "expected >= 12 executions, got {report:?}"
    );
    assert!(
        report.sancov_8bit_edges.is_some(),
        "expected sancov_8bit_edges to be populated: {report:?}"
    );

    // Multi-core (2 workers on cores 0-1 when host has >= 2 cores) exercises LLMP broker sync
    // and aggregates both workers into a single JSON report.
    if gndli_fuzz::parse_cores("0-1")
        .and_then(|c| gndli_fuzz::validate_cores_available(&c))
        .is_ok()
    {
        let port_mc = reserve_free_port();
        let out_mc = Command::new(bin)
            .args([
                "--processors-dir",
                sleigh_dir.to_str().expect("utf8 sleigh dir"),
                "--raw-hex",
                "f4",
                "--input-at",
                "0x2000",
                "--input-max-len",
                "16",
                "--max-iters",
                "10",
                "--max-insns",
                "16",
                "--cores",
                "0-1",
                "--broker-port",
                &port_mc.to_string(),
                "--no-calibration",
                "--json",
            ])
            .output()
            .expect("spawn 2-core gndli-fuzz");
        assert!(
            out_mc.status.success(),
            "2-core gndli-fuzz failed: stdout={}, stderr={}",
            String::from_utf8_lossy(&out_mc.stdout),
            String::from_utf8_lossy(&out_mc.stderr)
        );
        let report_mc: FuzzReport = serde_json::from_slice(&out_mc.stdout).unwrap_or_else(|err| {
            panic!(
                "expected single JSON report from 2-core launcher root, err={err}, stdout={}",
                String::from_utf8_lossy(&out_mc.stdout)
            )
        });
        assert!(
            report_mc.executions >= 20,
            "expected >= 20 combined executions across 2 cores, got {report_mc:?}"
        );
    }

    // Unavailable core ID must fail closed instead of hanging the broker.
    let port2 = reserve_free_port();
    let bad_core = Command::new(bin)
        .args([
            "--processors-dir",
            sleigh_dir.to_str().expect("utf8 sleigh dir"),
            "--raw-hex",
            "f4",
            "--input-at",
            "0x2000",
            "--launcher",
            "--cores",
            "99999",
            "--broker-port",
            &port2.to_string(),
        ])
        .output()
        .expect("spawn bad core");
    assert!(!bad_core.status.success());
    let stderr = String::from_utf8_lossy(&bad_core.stderr);
    assert!(
        stderr.contains("unavailable"),
        "expected unavailable-core error, got `{stderr}`"
    );

    // --secure Tier-0 run succeeds cleanly and refuses to write missing --isa-cache.
    let tmp = std::env::temp_dir().join(format!("gndli-sec-cli-{}", std::process::id()));
    let _rm = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("mkdir");
    let cache_path = tmp.join("should_not_exist.gisa");
    let sec_out = Command::new(bin)
        .args([
            "--processors-dir",
            sleigh_dir.to_str().expect("utf8 sleigh dir"),
            "--isa-cache",
            cache_path.to_str().expect("utf8 cache"),
            "--secure",
            "--sancov-8bit",
            "--raw-hex",
            "f4",
            "--input-at",
            "0x2000",
            "--max-iters",
            "8",
            "--max-insns",
            "16",
            "--no-calibration",
            "--json",
        ])
        .output()
        .expect("spawn secure run");
    assert!(
        sec_out.status.success(),
        "gndli-fuzz --secure failed: {}",
        String::from_utf8_lossy(&sec_out.stderr)
    );
    assert!(
        !cache_path.exists(),
        "--secure must not write missing --isa-cache file"
    );
    let _rm2 = fs::remove_dir_all(&tmp);
}

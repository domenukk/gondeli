// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-14A CLI wiring tests: `gndli query --cpg-slice`, `gndli verify --rungs f3,f4`
//! dynamic-rung flags, `--secure` rejection of the external qemu oracle, and
//! `gndli serve daemon --prune-older-than` argument validation.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_cli::args::{CliCommand, QueryMode, parse_args};
use gndli_cli::error::{EXIT_OK, EXIT_USAGE};
use gndli_cli::run_with_io;
use serde_json::Value;

const ENTRY: &str = "0x400078";

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "gndli_w14_wire_cli_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Minimal x86-64 ELF whose entry (`0x400078`) is `lea eax,[rdi+rsi]; ret`.
fn minimal_elf() -> Vec<u8> {
    let code = [0x8du8, 0x04, 0x37, 0xc3];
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
    elf[120..120 + code.len()].copy_from_slice(&code);
    elf
}

fn run(args: &[&str]) -> (i32, String, String) {
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_with_io(args.iter().copied(), &mut out, &mut err);
    (
        code,
        String::from_utf8_lossy(&out).into_owned(),
        String::from_utf8_lossy(&err).into_owned(),
    )
}

#[test]
fn parses_cpg_slice_and_dynamic_verify_flags() {
    match parse_args([
        "query",
        "a.elf",
        "--cpg-slice",
        ENTRY,
        "--dir",
        "forward",
        "--max-hops",
        "2",
    ])
    .unwrap()
    {
        CliCommand::Query(q) => match q.mode {
            QueryMode::CpgSlice(req) => {
                assert_eq!(req.addr, ENTRY);
                assert_eq!(req.direction, gndli_agent::CpgSliceDir::Forward);
                assert_eq!(req.max_hops, Some(2));
            }
            other => panic!("unexpected mode {other:?}"),
        },
        other => panic!("unexpected {other:?}"),
    }
    assert!(parse_args(["query", "a.elf", "--expr", "x", "--dir", "forward"]).is_err());
    assert!(parse_args(["query", "a.elf", "--cpg-slice", ENTRY, "--dir", "up"]).is_err());

    match parse_args([
        "verify",
        "a.elf",
        "--rungs",
        "f3,f4",
        "--f3-input",
        "arg0=1,arg1=0x10",
        "--max-insns",
        "500",
        "--f4-checkpoint",
        "8",
    ])
    .unwrap()
    {
        CliCommand::Verify(v) => {
            assert_eq!(v.ext.f3_inputs.len(), 1);
            assert_eq!(v.ext.f3_inputs[0].get("arg1"), Some(&0x10));
            assert_eq!(v.ext.max_insns, Some(500));
            assert_eq!(v.ext.f4_checkpoint, Some(8));
        }
        other => panic!("unexpected {other:?}"),
    }
    assert!(parse_args(["verify", "a.elf", "--f3-input", "arg0"]).is_err());
    assert!(parse_args(["verify", "a.elf", "--f4-orig", "o.json"]).is_err());
    // Oracle flags require --recomp and are rejected under --secure at parse time.
    assert!(
        parse_args([
            "verify",
            "a.elf",
            "--oracle-bin",
            "/bin/true",
            "--oracle-case",
            "x"
        ])
        .is_err()
    );
    assert!(
        parse_args([
            "--secure",
            "verify",
            "a.elf",
            "--recomp",
            "--oracle-bin",
            "/bin/true",
            "--oracle-case",
            "x"
        ])
        .is_err()
    );
    assert!(parse_args(["serve", "daemon", "--prune-older-than", "60"]).is_err());
}

#[test]
fn cpg_slice_and_dynamic_rungs_end_to_end() {
    let dir = temp_dir("e2e");
    let elf = dir.join("t.elf");
    fs::write(&elf, minimal_elf()).unwrap();
    let elf_s = elf.to_str().unwrap();

    let (code, out, err) = run(&["query", elf_s, "--cpg-slice", ENTRY, "--json"]);
    assert_eq!(code, EXIT_OK, "stderr={err}");
    let v: Value = serde_json::from_str(&out).expect("json slice");
    assert_eq!(v["func_addr"], ENTRY);
    assert_eq!(v["direction"], "backward");
    assert!(v["nodes"].as_array().is_some_and(|n| !n.is_empty()));

    let (code, out, err) = run(&["query", elf_s, "--cpg-slice", ENTRY, "--dir", "forward"]);
    assert_eq!(code, EXIT_OK, "stderr={err}");
    assert!(out.contains("cpg_slice func="), "{out}");

    let (code, out, err) = run(&[
        "verify",
        elf_s,
        "--rungs",
        "f3,f4",
        "--func",
        ENTRY,
        "--candidate",
        ENTRY,
        "--f3-input",
        "arg0=5,arg1=6",
        "--max-insns",
        "128",
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "stderr={err}");
    let v: Value = serde_json::from_str(&out).expect("json report");
    let outcomes = v["outcomes"].as_array().expect("outcomes");
    assert_eq!(outcomes.len(), 2, "{v}");
    for o in outcomes {
        assert!(o["status"].get("Pass").is_some(), "{o}");
    }

    let (code, _out, err) = run(&[
        "--secure",
        "verify",
        elf_s,
        "--recomp",
        "--oracle-bin",
        "/bin/true",
        "--oracle-case",
        "x",
    ]);
    assert_eq!(code, EXIT_USAGE, "stderr={err}");
    assert!(err.contains("sandbox violation"), "{err}");
    fs::remove_dir_all(&dir).unwrap();
}

// `gndli diff/load --fid-db` and `gndli unpack --transform` CLI wiring (A2.2/A2.6).
#[path = "w14_wire_cli/diff.rs"]
mod diff;
// `gndli project source-audit` tiers and `gndli project workspace` CLI wiring (A3.2/A4.6).
#[path = "w14_wire_cli/source_tiers.rs"]
mod source_tiers;

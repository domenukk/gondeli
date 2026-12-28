// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-14 CLI wiring tests: `gndli diff --fid-db`, `gndli load --fid-db`, and multi-stage
//! `gndli unpack --transform` chains.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};

use gndli_cli::args::{CliCommand, parse_args};
use gndli_cli::error::{EXIT_OK, EXIT_USAGE};
use gndli_cli::run_with_io;
use gndli_core::{
    AddrRange, Address, ArchId, DEFAULT_RAM_SPACE, Endianness, Perms, ProgramDb, Provenance,
    ProvenanceKind, Segment,
};
use gndli_loader::FidIndex;
use serde_json::Value;

/// ELF64 header + one program header.
const ELF_HDR_LEN: usize = 64 + 56;
const ELF_VADDR: u64 = 0x0040_0000;
const EM_X86_64: u16 = 62;

const LIB_FUNC_BYTES: [u8; 24] = [
    0x55, 0x48, 0x89, 0xe5, 0x48, 0x89, 0x7d, 0xf8, 0x48, 0x89, 0x75, 0xf0, 0x48, 0x8b, 0x45, 0xf8,
    0x48, 0x8b, 0x55, 0xf0, 0x48, 0x01, 0xd0, 0xc3,
];

fn temp_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("gndli_w14w_diff_cli_{tag}_{}", std::process::id()));
    let _rm = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

fn run_cli(args: &[&str]) -> (i32, String, String) {
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_with_io(args.iter().copied(), &mut out, &mut err);
    (
        code,
        String::from_utf8_lossy(&out).into_owned(),
        String::from_utf8_lossy(&err).into_owned(),
    )
}

fn minimal_elf64(code: &[u8]) -> Vec<u8> {
    let mut elf = vec![0u8; ELF_HDR_LEN + code.len()];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    elf[5] = 1;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&2u16.to_le_bytes());
    elf[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    let entry = ELF_VADDR + ELF_HDR_LEN as u64;
    elf[24..32].copy_from_slice(&entry.to_le_bytes());
    elf[32..40].copy_from_slice(&64u64.to_le_bytes());
    elf[52..54].copy_from_slice(&64u16.to_le_bytes());
    elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    elf[56..58].copy_from_slice(&1u16.to_le_bytes());
    let ph = 64;
    elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes());
    elf[ph + 4..ph + 8].copy_from_slice(&5u32.to_le_bytes());
    elf[ph + 16..ph + 24].copy_from_slice(&ELF_VADDR.to_le_bytes());
    elf[ph + 24..ph + 32].copy_from_slice(&ELF_VADDR.to_le_bytes());
    let total = elf.len() as u64;
    elf[ph + 32..ph + 40].copy_from_slice(&total.to_le_bytes());
    elf[ph + 40..ph + 48].copy_from_slice(&total.to_le_bytes());
    elf[ph + 48..ph + 56].copy_from_slice(&0x1000u64.to_le_bytes());
    elf[ELF_HDR_LEN..].copy_from_slice(code);
    elf
}

/// Write a JSON `FidIndex` whose single entry matches the ELF entry function bytes.
fn write_fid_json(dir: &Path) -> PathBuf {
    let prov = Provenance::certain(ProvenanceKind::User, "ref");
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut tx = db.begin();
    let seg = Segment::initialized(
        AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, LIB_FUNC_BYTES.len() as u64).expect("range"),
        Perms::RX,
        ".text",
        Some(0),
        LIB_FUNC_BYTES.to_vec(),
        prov.clone(),
    )
    .expect("seg");
    tx.add_segment(seg).expect("add seg");
    let _f = tx
        .add_function(
            Address::new(DEFAULT_RAM_SPACE, 0x1000),
            "lib_add_ptrs",
            Some(LIB_FUNC_BYTES.len() as u64),
            None,
            prov,
        )
        .expect("fn");
    let _c = tx.commit().expect("commit");
    let fid = FidIndex::from_program_view(&db.view(), Some("libref"));
    let path = dir.join("libref.fid.json");
    fs::write(&path, serde_json::to_vec(&fid).expect("ser")).expect("write");
    path
}

#[test]
fn parse_fid_db_and_transform_flags() {
    let cmd =
        parse_args(["diff", "a", "b", "--mode", "bsim", "--fid-db", "lib.json"]).expect("diff");
    let CliCommand::Diff(d) = cmd else {
        panic!("expected diff")
    };
    assert_eq!(d.fid_db, Some(PathBuf::from("lib.json")));
    let cmd = parse_args(["load", "bin", "--fid-db=lib.json"]).expect("load");
    let CliCommand::Load(l) = cmd else {
        panic!("expected load")
    };
    assert_eq!(l.fid_db, Some(PathBuf::from("lib.json")));
    let cmd = parse_args([
        "unpack",
        "in",
        "-o",
        "out",
        "--transform",
        "xor:5a",
        "--transform",
        "slice:offset=1,len=5",
    ])
    .expect("unpack");
    let CliCommand::Unpack(u) = cmd else {
        panic!("expected unpack")
    };
    assert_eq!(u.transforms, vec!["xor:5a", "slice:offset=1,len=5"]);
    assert!(parse_args(["unpack", "in", "-o", "out", "--transform", "zlib:bogus"]).is_err());
    assert!(parse_args(["unpack", "in", "-o", "out", "--transform", "nope"]).is_err());
    let (code, _o, _e) = run_cli(&["unpack", "in", "-o", "out", "--transform", "nope"]);
    assert_eq!(code, EXIT_USAGE);
}

#[test]
fn diff_and_load_with_fid_db() {
    let dir = temp_dir("fid");
    let fid = write_fid_json(&dir);
    let elf_a = dir.join("a.elf");
    let elf_b = dir.join("b.elf");
    fs::write(&elf_a, minimal_elf64(&LIB_FUNC_BYTES)).expect("write a");
    fs::write(&elf_b, minimal_elf64(&LIB_FUNC_BYTES)).expect("write b");
    let a_s = elf_a.to_str().expect("a");
    let b_s = elf_b.to_str().expect("b");
    let fid_s = fid.to_str().expect("fid");
    for mode in ["bsim", "fast"] {
        let (code, out, err) = run_cli(&[
            "diff", a_s, b_s, "--mode", mode, "--fid-db", fid_s, "--json",
        ]);
        assert_eq!(code, EXIT_OK, "err={err}");
        let v: Value = serde_json::from_str(&out).expect("json");
        assert_eq!(v["mode"], mode);
        assert_eq!(v["fid"]["index_entries"], 1, "out={out}");
        assert!(
            v["fid"]["side_a"].get("library_matches").is_some(),
            "out={out}"
        );
    }
    let (code, out, _e) = run_cli(&["diff", a_s, b_s, "--json"]);
    assert_eq!(code, EXIT_OK);
    let v: Value = serde_json::from_str(&out).expect("json");
    assert!(v.get("fid").is_none());

    let (code, out, err) = run_cli(&["load", a_s, "--fid-db", fid_s, "--json"]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let v: Value = serde_json::from_str(&out).expect("json");
    assert_eq!(v["fid"]["index_entries"], 1, "out={out}");
    let (code, out, _e) = run_cli(&["load", a_s, "--fid-db", fid_s]);
    assert_eq!(code, EXIT_OK);
    assert!(out.contains("fid:"), "out={out}");

    let bogus = dir.join("empty.json");
    fs::write(&bogus, b"[]").expect("write");
    let (code, _o, _e) = run_cli(&["diff", a_s, b_s, "--fid-db", bogus.to_str().expect("b")]);
    assert_ne!(code, EXIT_OK);
    let _rm = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn fid_db_symlink_rejected_in_secure_mode() {
    let dir = temp_dir("fid_secure");
    let fid = write_fid_json(&dir);
    let elf = dir.join("a.elf");
    fs::write(&elf, minimal_elf64(&LIB_FUNC_BYTES)).expect("write");
    let link = dir.join("link.json");
    std::os::unix::fs::symlink(&fid, &link).expect("symlink");
    let elf_s = elf.to_str().expect("e");
    let (code, _o, _e) = run_cli(&[
        "--secure",
        "load",
        elf_s,
        "--fid-db",
        link.to_str().expect("l"),
    ]);
    assert_ne!(code, EXIT_OK);
    let (code, _o, err) = run_cli(&[
        "--secure",
        "load",
        elf_s,
        "--fid-db",
        fid.to_str().expect("f"),
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let _rm = fs::remove_dir_all(&dir);
}

#[test]
fn unpack_transform_chain_writes_decoded_payload() {
    let dir = temp_dir("unpack");
    let plain = b"\x00HELLO\x00";
    let encoded: Vec<u8> = plain.iter().map(|b| b ^ 0x5a).collect();
    let input = dir.join("payload.bin");
    let output = dir.join("decoded.bin");
    fs::write(&input, &encoded).expect("write");
    let (code, out, err) = run_cli(&[
        "unpack",
        input.to_str().expect("i"),
        "--out",
        output.to_str().expect("o"),
        "--transform",
        "xor:5a",
        "--transform",
        "slice:offset=1,len=5",
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let v: Value = serde_json::from_str(&out).expect("json");
    assert_eq!(v["stages_applied"], 2);
    assert_eq!(v["output_bytes"], 5);
    assert_eq!(fs::read(&output).expect("read"), b"HELLO");

    let (code, _o, _e) = run_cli(&[
        "--secure",
        "unpack",
        input.to_str().expect("i"),
        "--out",
        dir.join("emu.bin").to_str().expect("o"),
        "--transform",
        "emulate_unpack:arch=x86_64,out_addr=0x2000,out_len=4",
    ]);
    assert_ne!(code, EXIT_OK);
    let _rm = fs::remove_dir_all(&dir);
}

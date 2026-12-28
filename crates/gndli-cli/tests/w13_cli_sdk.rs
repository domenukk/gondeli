// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-13 CLI SDK integration tests: drop-in GNU `objdump`, BusyBox `argv[0]` multi-call,
//! `spec install-bins`, upgraded `disasm --hex` & `asm`, `--secure` web/sandbox/patch hardening,
//! and new `sys`/`emu`/`info`/`rehost` flag wiring.

#![forbid(unsafe_code)]

use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_agent::SandboxMode;
use gndli_agent::gndli_sleigh::{DisasmMode, DisasmSyntax};
use gndli_cli::args::{
    AsmOutputFormat, CliCommand, InstallBinsMode, ObjdumpSyntax, SanitizeMode, SpecAction,
    SysBoard, parse_args,
};
use gndli_cli::error::{EXIT_OK, EXIT_RUNTIME, EXIT_USAGE};
use gndli_cli::sandbox_os::build_bwrap_plan;
use gndli_cli::web_srv::{WebConfig, WebServer};
use gndli_cli::{run_with_argv0_io, run_with_io};
use serde_json::Value;

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "gndli_w13_cli_{tag}_{}_{seq}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_cli(args: &[&str]) -> (i32, String, String) {
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_with_io(args, &mut out, &mut err);
    (
        code,
        String::from_utf8_lossy(&out).into_owned(),
        String::from_utf8_lossy(&err).into_owned(),
    )
}

fn run_argv0(args: &[&str]) -> (i32, String, String) {
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_with_argv0_io(args, &mut out, &mut err);
    (
        code,
        String::from_utf8_lossy(&out).into_owned(),
        String::from_utf8_lossy(&err).into_owned(),
    )
}

fn sleigh_dir() -> Option<PathBuf> {
    for var in ["GONDELI_SLEIGH_DIR", "GONDELI_GHIDRA_SLA_DIR"] {
        if let Some(val) = std::env::var_os(var).filter(|v| !v.is_empty()) {
            let p = PathBuf::from(val);
            if p.is_dir() {
                return Some(p);
            }
        }
    }
    None
}

/// Minimal ELF64 little-endian executable containing a single `PT_LOAD` segment at `0x400000`
/// with `code` placed at offset `0x80` (`vaddr = 0x400080`).
fn minimal_elf64(machine: u16, code: &[u8]) -> Vec<u8> {
    let mut buf = vec![0u8; 0x80 + code.len()];
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2; // ELFCLASS64
    buf[5] = 1; // ELFDATA2LSB
    buf[6] = 1; // EV_CURRENT
    buf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    buf[18..20].copy_from_slice(&machine.to_le_bytes());
    buf[20..24].copy_from_slice(&1u32.to_le_bytes());
    let entry: u64 = 0x40_0080;
    buf[24..32].copy_from_slice(&entry.to_le_bytes());
    buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    buf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    buf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    buf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

    let p = 64usize;
    let total = buf.len() as u64;
    buf[p..p + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    buf[p + 4..p + 8].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    buf[p + 8..p + 16].copy_from_slice(&0u64.to_le_bytes()); // p_offset
    buf[p + 16..p + 24].copy_from_slice(&0x40_0000u64.to_le_bytes()); // p_vaddr
    buf[p + 24..p + 32].copy_from_slice(&0x40_0000u64.to_le_bytes()); // p_paddr
    buf[p + 32..p + 40].copy_from_slice(&total.to_le_bytes()); // p_filesz
    buf[p + 40..p + 48].copy_from_slice(&total.to_le_bytes()); // p_memsz
    buf[p + 48..p + 56].copy_from_slice(&0x1000u64.to_le_bytes()); // p_align
    buf[0x80..0x80 + code.len()].copy_from_slice(code);
    buf
}

#[test]
fn objdump_clustering_headers_contents_raw_and_multifile() {
    let dir = temp_dir("objdump");
    let elf_a = dir.join("a.elf");
    let elf_b = dir.join("b.elf");
    let raw_bin = dir.join("raw.bin");
    fs::write(&elf_a, minimal_elf64(62, &[0x55, 0x48, 0x89, 0xe5, 0xc3])).unwrap();
    fs::write(&elf_b, minimal_elf64(183, &[0xc0, 0x03, 0x5f, 0xd6])).unwrap();
    fs::write(
        &raw_bin,
        [
            0x90, 0x90, 0xc3, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x90,
        ],
    )
    .unwrap();

    // Short-flag clustering parsing checks.
    match parse_args([
        "objdump",
        "-dCwsz",
        "-j.text",
        "-Mintel",
        "--no-show-raw-insn",
        "--prefix-addresses",
        "--adjust-vma=0x1000",
        "a.elf",
        "b.elf",
    ])
    .unwrap()
    {
        CliCommand::Objdump(o) => {
            assert!(o.disassemble);
            assert!(o.demangle);
            assert!(o.wide);
            assert!(o.full_contents);
            assert!(o.disassemble_zeroes);
            assert!(o.no_show_raw_insn);
            assert!(o.prefix_addresses);
            assert_eq!(o.sections, vec![".text"]);
            assert_eq!(o.syntax, ObjdumpSyntax::Intel);
            assert_eq!(o.adjust_vma, 0x1000);
            assert_eq!(
                o.binaries,
                vec![PathBuf::from("a.elf"), PathBuf::from("b.elf")]
            );
        }
        other => panic!("unexpected {other:?}"),
    }

    // `-p` private headers & `-x` includes private headers, `-s` full contents, multi-file.
    let (code, out, err) = run_cli(&[
        "objdump",
        "-fps",
        elf_a.to_str().unwrap(),
        elf_b.to_str().unwrap(),
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    assert!(out.contains("Program Header:"), "out={out}");
    assert!(out.contains("LOAD"), "out={out}");
    assert!(out.contains("Contents of section"), "out={out}");
    assert!(out.contains("a.elf"), "out={out}");
    assert!(out.contains("b.elf"), "out={out}");

    // `-x` on ELF emits private headers too.
    let (code, out, err) = run_cli(&["objdump", "-xC", elf_a.to_str().unwrap()]);
    assert_eq!(code, EXIT_OK, "err={err}");
    assert!(out.contains("Program Header:"), "out={out}");

    // `-b binary` requires `-m <arch>`; `-b binary -m x86_64 --adjust-vma=0x1000 -s` works.
    let (code, _, _) = run_cli(&["objdump", "-b", "binary", raw_bin.to_str().unwrap()]);
    assert_eq!(code, EXIT_USAGE);
    let (code, out, err) = run_cli(&[
        "objdump",
        "-b",
        "binary",
        "-m",
        "x86_64",
        "--adjust-vma=0x1000",
        "-fs",
        raw_bin.to_str().unwrap(),
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    assert!(out.contains("00001000 9090c300"), "out={out}");

    // With SLEIGH specs: `-M att`, `--no-show-raw-insn`, `-z` zero elision, `-S --no-decompile`.
    if let Some(sla) = sleigh_dir() {
        let cache = dir.join("cache");
        let (code, out, err) = run_cli(&[
            "objdump",
            "-d",
            "-M",
            "att",
            "--no-show-raw-insn",
            "--sleigh-dir",
            sla.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            elf_a.to_str().unwrap(),
        ]);
        assert_eq!(code, EXIT_OK, "err={err}");
        assert!(
            out.contains("%rbp") || out.contains("%rsp"),
            "AT&T expected: {out}"
        );

        // Zero elision without `-z` vs full disasm with `-z`.
        let (code_elide, out_elide, err) = run_cli(&[
            "objdump",
            "-D",
            "-b",
            "binary",
            "-m",
            "x86_64",
            "--sleigh-dir",
            sla.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            raw_bin.to_str().unwrap(),
        ]);
        assert_eq!(code_elide, EXIT_OK, "err={err}");
        assert!(
            out_elide.contains("\t..."),
            "expected zero elision: {out_elide}"
        );

        let (code_z, out_z, err) = run_cli(&[
            "objdump",
            "-Dz",
            "-b",
            "binary",
            "-m",
            "x86_64",
            "--sleigh-dir",
            sla.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            raw_bin.to_str().unwrap(),
        ]);
        assert_eq!(code_z, EXIT_OK, "err={err}");
        assert!(
            !out_z.contains("\t..."),
            "unexpected elision under -z: {out_z}"
        );

        // `-S` under `--no-decompile` MUST NOT emit decompiled C lines.
        let (code_s, out_s, err) = run_cli(&[
            "--no-decompile",
            "objdump",
            "-S",
            "--sleigh-dir",
            sla.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            elf_a.to_str().unwrap(),
        ]);
        assert_eq!(code_s, EXIT_OK, "err={err}");
        assert!(out_s.contains("Disassembly of section"), "out={out_s}");
        assert!(
            !out_s.contains("; return "),
            "decompiled code leaked: {out_s}"
        );

        // `-xd` emits standalone `RELOCATION RECORDS:` alongside disassembly.
        let (code_xd, out_xd, err) = run_cli(&[
            "objdump",
            "-xd",
            "--sleigh-dir",
            sla.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            elf_a.to_str().unwrap(),
        ]);
        assert_eq!(code_xd, EXIT_OK, "err={err}");
        assert!(out_xd.contains("RELOCATION RECORDS:"), "out={out_xd}");
        assert!(out_xd.contains("Disassembly of section"), "out={out_xd}");

        // Regression (#1496 M1): `objdump -d -b binary -m thumb` sets TMode=1 and decodes Thumb
        // (`00 bf 70 47` -> `nop; bx lr`) instead of ARM32 garbage.
        let thumb_bin = dir.join("thumb.bin");
        fs::write(&thumb_bin, [0x00u8, 0xbf, 0x70, 0x47]).unwrap();
        let (code_th, out_th, err) = run_cli(&[
            "objdump",
            "-d",
            "-b",
            "binary",
            "-m",
            "thumb",
            "--sleigh-dir",
            sla.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            thumb_bin.to_str().unwrap(),
        ]);
        assert_eq!(code_th, EXIT_OK, "err={err}");
        let th_lower = out_th.to_ascii_lowercase();
        assert!(th_lower.contains("nop"), "expected Thumb nop: {out_th}");
        assert!(th_lower.contains("bx"), "expected Thumb bx lr: {out_th}");
        assert!(
            !th_lower.contains("ldrbmi"),
            "decoded Thumb bytes as ARM32: {out_th}"
        );
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn multicall_argv0_and_spec_install_bins() {
    let dir = temp_dir("multicall");
    let elf = dir.join("prog.elf");
    fs::write(&elf, minimal_elf64(62, &[0x90, 0xc3])).unwrap();

    // `gndli-objdump -h` dispatches to `objdump -h` (section headers, NOT help).
    let (code, out, err) =
        run_argv0(&["/usr/local/bin/gndli-objdump", "-h", elf.to_str().unwrap()]);
    assert_eq!(code, EXIT_OK, "err={err}");
    assert!(out.contains("Sections:"), "out={out}");

    // `gndli-objdump -v` prints applet version.
    let (code, out, err) = run_argv0(&["gndli-objdump", "-v"]);
    assert_eq!(code, EXIT_OK, "err={err}");
    assert!(out.starts_with("gndli-objdump (gndli "), "out={out}");

    // `gndli-asm` dispatches to `asm`.
    let (code, out, err) = run_argv0(&["gndli-asm", "--arch", "x86_64", "nop; ret"]);
    assert_eq!(code, EXIT_OK, "err={err}");
    assert_eq!(out.trim(), "90c3");

    // `gndli-info` dispatches to `info`.
    let (code, out, err) = run_argv0(&["gndli-info", elf.to_str().unwrap(), "--json"]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let iv: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(iv["format"], "ELF");

    // `gndli spec install-bins` dry-run, symlink install, idempotency, copy --force, and `--secure`.
    let dest = dir.join("bins");
    match parse_args([
        "spec",
        "install-bins",
        "--dest",
        dest.to_str().unwrap(),
        "--mode",
        "symlink",
        "--dry-run",
        "--json",
    ])
    .unwrap()
    {
        CliCommand::Spec(s) => {
            assert_eq!(s.action, SpecAction::InstallBins);
            assert_eq!(s.install_mode, InstallBinsMode::Symlink);
            assert!(s.dry_run);
        }
        other => panic!("unexpected {other:?}"),
    }

    let (code, out, err) = run_cli(&[
        "spec",
        "install-bins",
        "--dest",
        dest.to_str().unwrap(),
        "--dry-run",
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let dv: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(dv["dry_run"], true);
    assert!(!dest.exists(), "dry-run must not create dest dir");

    #[cfg(unix)]
    {
        let (code, out, err) = run_cli(&[
            "spec",
            "install-bins",
            "--dest",
            dest.to_str().unwrap(),
            "--mode",
            "symlink",
            "--json",
        ]);
        assert_eq!(code, EXIT_OK, "err={err}");
        let sv: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(sv["installed"], sv["total"]);
        assert!(
            dest.join("gndli-objdump")
                .symlink_metadata()
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert!(
            dest.join("gndli-mcp")
                .symlink_metadata()
                .unwrap()
                .file_type()
                .is_symlink()
        );

        // Second run is idempotent (`unchanged == total`).
        let (code, out2, err) = run_cli(&[
            "spec",
            "install-bins",
            "--dest",
            dest.to_str().unwrap(),
            "--mode",
            "symlink",
            "--json",
        ]);
        assert_eq!(code, EXIT_OK, "err={err}");
        let sv2: Value = serde_json::from_str(&out2).unwrap();
        assert_eq!(sv2["unchanged"], sv2["total"]);

        // `--secure` forbids host writes in `spec install-bins`.
        let (code_sec, _, err_sec) = run_cli(&[
            "--secure",
            "spec",
            "install-bins",
            "--dest",
            dest.to_str().unwrap(),
        ]);
        assert_eq!(code_sec, EXIT_RUNTIME, "err={err_sec}");

        // Symlink ancestor in `--dest` is rejected.
        let real_d = dir.join("real_d");
        fs::create_dir_all(&real_d).unwrap();
        let sym_d = dir.join("sym_d");
        std::os::unix::fs::symlink(&real_d, &sym_d).unwrap();
        let (code_sym, _, _) = run_cli(&[
            "spec",
            "install-bins",
            "--dest",
            sym_d.join("sub").to_str().unwrap(),
        ]);
        assert_eq!(code_sym, EXIT_RUNTIME);
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn upgraded_disasm_and_asm_formats_and_file() {
    let dir = temp_dir("disasm_asm");

    // `asm` --format c, py, raw, json and --file with labels/directives.
    let (code, out_c, err) = run_cli(&["asm", "--arch", "x86_64", "--format", "c", "nop; ret"]);
    assert_eq!(code, EXIT_OK, "err={err}");
    assert_eq!(
        out_c.trim(),
        "const unsigned char shellcode[2] = {0x90, 0xc3};"
    );

    let (code, out_py, err) = run_cli(&["asm", "--arch", "x86_64", "--format", "py", "nop; ret"]);
    assert_eq!(code, EXIT_OK, "err={err}");
    assert_eq!(out_py.trim(), "shellcode = b\"\\x90\\xc3\"");

    let mut raw_out = Vec::new();
    let mut raw_err = Vec::new();
    let code = run_with_io(
        ["asm", "--arch", "x86_64", "--format", "raw", "nop; ret"],
        &mut raw_out,
        &mut raw_err,
    );
    assert_eq!(code, EXIT_OK);
    assert_eq!(raw_out, vec![0x90, 0xc3]);

    let asm_src = dir.join("prog.s");
    fs::write(&asm_src, "start:\n  nop\n  .byte 0xc3\n").unwrap();
    let (code, out_f, err) = run_cli(&[
        "asm",
        "--arch",
        "x86_64",
        "--file",
        asm_src.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let fv: Value = serde_json::from_str(&out_f).unwrap();
    assert_eq!(fv["hex"], "90c3");
    assert_eq!(fv["len"], 2);

    // Combining `--file` with positional `<insn>` fails with EXIT_USAGE.
    let (code, _, _) = run_cli(&[
        "asm",
        "--arch",
        "x86_64",
        "--file",
        asm_src.to_str().unwrap(),
        "nop",
    ]);
    assert_eq!(code, EXIT_USAGE);

    // `disasm` flag parsing check.
    match parse_args([
        "disasm",
        "--arch",
        "x86_64",
        "--hex",
        "554889e5c3",
        "--syntax",
        "att",
        "--mode",
        "64,le",
        "--detail",
        "--pcode",
        "--skip-data",
        "--json",
    ])
    .unwrap()
    {
        CliCommand::Disasm(d) => {
            assert_eq!(d.syntax, DisasmSyntax::Att);
            assert_eq!(d.mode, DisasmMode::MODE64 | DisasmMode::LITTLE_ENDIAN);
            assert!(d.detail);
            assert!(d.pcode);
            assert!(d.skip_data);
        }
        other => panic!("unexpected {other:?}"),
    }

    match parse_args([
        "asm",
        "--arch",
        "x86_64",
        "--format",
        "c",
        "--sleigh-asm=false",
        "nop",
    ])
    .unwrap()
    {
        CliCommand::Asm(a) => {
            assert_eq!(a.format, AsmOutputFormat::C);
            assert_eq!(a.sleigh_asm, Some(false));
        }
        other => panic!("unexpected {other:?}"),
    }

    // Live SLEIGH `disasm --hex` with `--syntax att --detail --pcode`.
    if let Some(sla) = sleigh_dir() {
        let cache = dir.join("cache");
        let (code, out, err) = run_cli(&[
            "disasm",
            "--arch",
            "x86_64",
            "--hex",
            "554889e5c3",
            "--addr",
            "0x1000",
            "--syntax",
            "att",
            "--detail",
            "--pcode",
            "--sleigh-dir",
            sla.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            "--json",
        ]);
        assert_eq!(code, EXIT_OK, "err={err}");
        let dv: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(dv["syntax"], "att");
        assert_eq!(dv["count"], 3);
        assert!(dv["instructions"][0]["detail"].is_object());
        assert!(dv["instructions"][0]["pcode"].is_array());

        // Regression (#1496 M2): `gndli asm --arch thumb` with `--sleigh-dir` / `--verify`
        // must set `DisasmMode::THUMB` and emit 2-byte Thumb `nop` (`00bf`), never ARM32 (`00f020e3`).
        let (code_t1, out_t1, err) = run_cli(&[
            "asm",
            "--arch",
            "thumb",
            "--sleigh-dir",
            sla.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            "nop",
        ]);
        assert_eq!(code_t1, EXIT_OK, "err={err}");
        assert_eq!(out_t1.trim(), "00bf", "expected 2-byte Thumb nop");

        let (code_t2, out_t2, err) = run_cli(&[
            "asm",
            "--arch",
            "thumb",
            "--verify",
            "--sleigh-dir",
            sla.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            "nop",
            "--json",
        ]);
        assert_eq!(code_t2, EXIT_OK, "err={err}");
        let tv: Value = serde_json::from_str(&out_t2).unwrap();
        assert_eq!(tv["hex"], "00bf");
        assert_eq!(tv["verified"], true);
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn new_flags_info_pattern_sys_emu_lua_and_docs_check() {
    let dir = temp_dir("flags");
    let elf = dir.join("pat.elf");
    fs::write(&elf, minimal_elf64(62, &[0x48, 0x89, 0xe5, 0x90, 0xc3])).unwrap();

    // `gndli info --scan-pattern` finds masked nibble/wildcard pattern via `BytePattern`.
    let (code, out, err) = run_cli(&[
        "info",
        elf.to_str().unwrap(),
        "--scan-pattern",
        "48 8? ?? 90 c3",
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let iv: Value = serde_json::from_str(&out).unwrap();
    let hits = iv["pattern_matches"]
        .as_array()
        .expect("pattern_matches array");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["addr"], "0x400080");
    assert_eq!(hits[0]["len"], 5);

    // Invalid `--scan-pattern` fails with EXIT_USAGE.
    let (code, _, _) = run_cli(&["info", elf.to_str().unwrap(), "--scan-pattern", "zz"]);
    assert_eq!(code, EXIT_USAGE);

    // `gndli sys`: `aarch64_virt_el2`, `--el2`, `--smp`, `--exec-mode`, `--kernel`, `--initrd`, `--cmdline`, `--dtb`, `--lua-path`.
    match parse_args([
        "sys",
        "aarch64_virt",
        "--el2",
        "--smp",
        "4",
        "--kernel",
        "Image",
        "--initrd",
        "initrd.cpio",
        "--cmdline",
        "console=ttyAMA0",
        "--dtb",
        "virt.dtb",
        "--lua-path",
        "hook.lua",
        "--attack",
        "spectre",
    ])
    .unwrap()
    {
        CliCommand::Sys(s) => {
            assert_eq!(s.board, SysBoard::Aarch64VirtEl2);
            assert_eq!(s.smp, Some(4));
            assert_eq!(s.exec_mode.as_deref(), Some("el2"));
            assert_eq!(s.kernel, Some(PathBuf::from("Image")));
            assert_eq!(s.initrd, Some(PathBuf::from("initrd.cpio")));
            assert_eq!(s.cmdline.as_deref(), Some("console=ttyAMA0"));
            assert_eq!(s.dtb, Some(PathBuf::from("virt.dtb")));
            assert_eq!(s.obs.lua_script, Some(PathBuf::from("hook.lua")));
            assert_eq!(s.obs.attack.as_deref(), Some("spectre"));
        }
        other => panic!("unexpected {other:?}"),
    }
    assert!(parse_args(["sys", "riscv64_virt", "--el2"]).is_err());
    assert!(parse_args(["sys", "aarch64_virt", "--smp", "0"]).is_err());
    assert!(parse_args(["sys", "aarch64_virt", "--smp", "65"]).is_err());

    // Combining `--lua-script` / `--lua-path` with `--interactive`, `--display`, `--simplefb` fails closed!
    let lua_file = dir.join("h.lua");
    fs::write(&lua_file, "function on_insn() end\n").unwrap();
    for extra in ["--interactive", "--display=640x480", "--simplefb"] {
        let (code, _, _) = run_cli(&[
            "sys",
            "riscv64_virt",
            "--lua-path",
            lua_file.to_str().unwrap(),
            extra,
        ]);
        assert_eq!(code, EXIT_USAGE, "extra={extra}");
    }

    // `gndli emu`: comma-separated `--sanitize`, repeatable `--alloc-fn`, `--ubsan-align`, `--ubsan-trap`, `--attack revizor`.
    match parse_args([
        "emu",
        "a.elf",
        "--sanitize",
        "asan,lsan,ubsan",
        "--alloc-fn",
        "my_alloc=alloc",
        "--alloc-fn",
        "my_free=free",
        "--ubsan-align",
        "--ubsan-trap",
        "--taint-reg",
        "RDI",
        "--attack",
        "revizor",
        "--lua-path",
        "script.lua",
    ])
    .unwrap()
    {
        CliCommand::Emu(e) => {
            assert_eq!(e.obs.sanitize, Some(SanitizeMode::Asan));
            assert_eq!(
                e.obs.sanitize_modes,
                vec![SanitizeMode::Asan, SanitizeMode::Lsan, SanitizeMode::Ubsan]
            );
            assert_eq!(e.obs.sanitize_csv().as_deref(), Some("asan,lsan,ubsan"));
            assert_eq!(e.obs.alloc_fns, vec!["my_alloc=alloc", "my_free=free"]);
            assert!(e.obs.ubsan_align);
            assert!(e.obs.ubsan_trap);
            assert_eq!(e.obs.attack.as_deref(), Some("revizor"));
            assert_eq!(e.obs.lua_script, Some(PathBuf::from("script.lua")));
        }
        other => panic!("unexpected {other:?}"),
    }

    // `rehost --profile` parses cleanly and rejects combining with `--out` / `--fuzz-config-out`.
    match parse_args(["rehost", "fw.bin", "--profile", "saved.toml"]).unwrap() {
        CliCommand::Rehost(r) => assert_eq!(r.profile, Some(PathBuf::from("saved.toml"))),
        other => panic!("unexpected {other:?}"),
    }
    assert!(
        parse_args([
            "rehost",
            "fw.bin",
            "--profile",
            "saved.toml",
            "--out",
            "o.json"
        ])
        .is_err()
    );
    assert!(
        parse_args([
            "rehost",
            "fw.bin",
            "--profile",
            "saved.toml",
            "--fuzz-config-out",
            "f.json",
        ])
        .is_err()
    );

    // `project check-docs` passes on live `docs/CLI.md`.
    let docs_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/CLI.md");
    let (code, out, err) = run_cli(&[
        "project",
        "check-docs",
        "--path",
        docs_path.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let cv: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(cv["ok"], true);

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn web_secure_config_json_and_csp_and_symlink_hardening() {
    let dir = temp_dir("web_sec");
    fs::write(dir.join("index.html"), "<html></html>").unwrap();

    // `--secure` web server emits `"secure": true` and `connect-src 'self'` (no `ws:`/`localhost:*`).
    let handle = WebServer::start(
        "127.0.0.1:0",
        WebConfig {
            static_dir: dir.clone(),
            sandbox: SandboxMode::Secure,
            ..WebConfig::default()
        },
    )
    .unwrap();
    let addr = handle.local_addr();
    let mut stream = TcpStream::connect(addr).unwrap();
    write!(
        stream,
        "GET /gndli-config.json HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
        addr.port()
    )
    .unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    drop(handle);

    assert!(resp.contains("HTTP/1.1 200 OK"), "resp={resp}");
    assert!(resp.contains("connect-src 'self';"), "resp={resp}");
    assert!(!resp.contains("ws: wss:"), "insecure CSP leaked: {resp}");
    let body = resp.split("\r\n\r\n").nth(1).unwrap();
    let cfg: Value = serde_json::from_str(body).unwrap();
    assert_eq!(cfg["secure"], true);

    // `#1381` minor: `patch --out <dir>/missing/..` fails without creating stray `missing/`.
    let inp = dir.join("in.bin");
    fs::write(&inp, [0x01, 0x02, 0x03, 0x04]).unwrap();
    let bad_out = dir.join("missing").join("..");
    let (code, _, _) = run_cli(&[
        "patch",
        inp.to_str().unwrap(),
        "--out",
        bad_out.to_str().unwrap(),
        "--at",
        "0x0",
        "--hex",
        "90",
    ]);
    assert_eq!(code, EXIT_RUNTIME);
    assert!(
        !dir.join("missing").exists(),
        "stray missing/ dir was created"
    );

    // `#1381` minor: `sandbox_os` `bind_output_path` rejects `missing/..` without creating `missing/`,
    // and `bind_input_path` rejects symlinked ancestor directories.
    #[cfg(unix)]
    {
        let exe = std::env::current_exe().unwrap();
        let argv = vec![
            "--secure-os".to_string(),
            "patch".to_string(),
            inp.to_string_lossy().into_owned(),
            "--out".to_string(),
            bad_out.to_string_lossy().into_owned(),
            "--at".to_string(),
            "0x0".to_string(),
            "--hex".to_string(),
            "90".to_string(),
        ];
        let cmd = parse_args(&argv).unwrap();
        assert!(build_bwrap_plan(&exe, &argv, &cmd).is_err());
        assert!(
            !dir.join("missing").exists(),
            "sandbox_os created stray missing/"
        );

        let real_sub = dir.join("real_sub");
        fs::create_dir_all(&real_sub).unwrap();
        fs::write(real_sub.join("f.bin"), [0x90]).unwrap();
        let sym_sub = dir.join("sym_sub");
        std::os::unix::fs::symlink(&real_sub, &sym_sub).unwrap();
        let sym_in = sym_sub.join("f.bin");
        let argv2 = vec![
            "--secure-os".to_string(),
            "info".to_string(),
            sym_in.to_string_lossy().into_owned(),
        ];
        let cmd2 = parse_args(&argv2).unwrap();
        assert!(build_bwrap_plan(&exe, &argv2, &cmd2).is_err());

        // Clustered objdump flag ending in `-M` (`-dM intel`) binds the binary cleanly under `--secure-os`.
        let argv3 = vec![
            "--secure-os".to_string(),
            "objdump".to_string(),
            "-dM".to_string(),
            "intel".to_string(),
            inp.to_string_lossy().into_owned(),
        ];
        let cmd3 = parse_args(&argv3).unwrap();
        let plan3 = build_bwrap_plan(&exe, &argv3, &cmd3).unwrap();
        assert!(plan3.binds.iter().any(|b| b.host == inp));
    }

    fs::remove_dir_all(&dir).unwrap();
}

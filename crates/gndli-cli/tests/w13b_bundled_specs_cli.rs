// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-13B CLI regression tests: `gndli disasm --hex`, `asm --verify`, `objdump -d`,
//! `decompile` (incl. `--secure`), `emu`, and `sys` all work out of the box from the compiled-in
//! Tier-1 `gndli-specs` bundle with `GONDELI_SLEIGH_DIR` / `GONDELI_GHIDRA_SLA_DIR` unset and a
//! clean `XDG_DATA_HOME` / `HOME`, write nothing to the host, and keep explicit overrides strict.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Deserialize;

static SEQ: AtomicU64 = AtomicU64::new(0);

/// Hermetic scratch layout: empty `XDG_DATA_HOME` and `HOME`, plus a separate input directory.
struct Sandbox {
    root: PathBuf,
    xdg: PathBuf,
    home: PathBuf,
    inputs: PathBuf,
}

impl Sandbox {
    fn new(tag: &str) -> Self {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("gndli_w13b_cli_{tag}_{}_{seq}", std::process::id()));
        if root.exists() {
            fs::remove_dir_all(&root).expect("clear stale sandbox");
        }
        let xdg = root.join("xdg");
        let home = root.join("home");
        let inputs = root.join("inputs");
        for dir in [&xdg, &home, &inputs] {
            fs::create_dir_all(dir).expect("create sandbox dir");
        }
        Self {
            root,
            xdg,
            home,
            inputs,
        }
    }

    fn input(&self, name: &str, bytes: &[u8]) -> String {
        let path = self.inputs.join(name);
        fs::write(&path, bytes).expect("write input");
        path.to_str().expect("utf-8 path").to_string()
    }

    /// Run `gndli` offline with both SLEIGH env vars removed and clean XDG/HOME directories.
    fn run(&self, args: &[&str]) -> (i32, String, String) {
        let output = Command::new(env!("CARGO_BIN_EXE_gndli"))
            .args(args)
            .env_remove("GONDELI_SLEIGH_DIR")
            .env_remove("GONDELI_GHIDRA_SLA_DIR")
            .env("GONDELI_OFFLINE", "1")
            .env("XDG_DATA_HOME", &self.xdg)
            .env("HOME", &self.home)
            .current_dir(&self.inputs)
            .output()
            .expect("spawn gndli");
        (
            output.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        )
    }

    fn assert_no_host_writes(&self) {
        for dir in [&self.xdg, &self.home] {
            let entries: Vec<_> = fs::read_dir(dir).expect("read dir").collect();
            assert!(entries.is_empty(), "unexpected host writes in {dir:?}");
        }
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.root) {
            assert!(
                err.kind() == std::io::ErrorKind::NotFound,
                "cleanup {}: {err}",
                self.root.display()
            );
        }
    }
}

#[derive(Deserialize)]
struct AsmJson {
    hex: String,
    verified: bool,
}

#[derive(Deserialize)]
struct EmuJson {
    exit_code: Option<i64>,
}

#[derive(Deserialize)]
struct SysJson {
    board: String,
    quanta_executed: u64,
}

/// Minimal ELF64 little-endian `ET_EXEC` with one `PT_LOAD` and `code` at `0x400080` (entry).
fn minimal_elf64(machine: u16, code: &[u8]) -> Vec<u8> {
    let mut buf = vec![0u8; 0x80 + code.len()];
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2;
    buf[5] = 1;
    buf[6] = 1;
    buf[16..18].copy_from_slice(&2u16.to_le_bytes());
    buf[18..20].copy_from_slice(&machine.to_le_bytes());
    buf[20..24].copy_from_slice(&1u32.to_le_bytes());
    buf[24..32].copy_from_slice(&0x40_0080u64.to_le_bytes());
    buf[32..40].copy_from_slice(&64u64.to_le_bytes());
    buf[52..54].copy_from_slice(&64u16.to_le_bytes());
    buf[54..56].copy_from_slice(&56u16.to_le_bytes());
    buf[56..58].copy_from_slice(&1u16.to_le_bytes());
    let p = 64usize;
    let total = buf.len() as u64;
    buf[p..p + 4].copy_from_slice(&1u32.to_le_bytes());
    buf[p + 4..p + 8].copy_from_slice(&5u32.to_le_bytes());
    buf[p + 16..p + 24].copy_from_slice(&0x40_0000u64.to_le_bytes());
    buf[p + 24..p + 32].copy_from_slice(&0x40_0000u64.to_le_bytes());
    buf[p + 32..p + 40].copy_from_slice(&total.to_le_bytes());
    buf[p + 40..p + 48].copy_from_slice(&total.to_le_bytes());
    buf[p + 48..p + 56].copy_from_slice(&0x1000u64.to_le_bytes());
    buf[0x80..].copy_from_slice(code);
    buf
}

#[test]
fn disasm_hex_and_asm_verify_use_bundled_specs() {
    let sb = Sandbox::new("disasm");
    let (code, out, err) = sb.run(&["disasm", "--arch", "x86_64", "--hex", "554889e5c3"]);
    assert_eq!(code, 0, "err={err}");
    let upper = out.to_ascii_uppercase();
    assert!(
        upper.contains("PUSH RBP") && upper.contains("RET"),
        "out={out}"
    );

    // Full SLEIGH language IDs resolve through the in-memory registry as well.
    let (code, out, err) = sb.run(&["disasm", "--arch", "x86:LE:64:default", "--hex", "c3"]);
    assert_eq!(code, 0, "err={err}");
    assert!(out.to_ascii_uppercase().contains("RET"), "out={out}");

    // `--secure` permits the compiled-in bundle (zero host filesystem access).
    let (code, out, err) = sb.run(&[
        "--secure", "disasm", "--arch", "aarch64", "--hex", "c0035fd6",
    ]);
    assert_eq!(code, 0, "err={err}");
    assert!(out.to_ascii_lowercase().contains("ret"), "out={out}");

    let (code, out, err) = sb.run(&["asm", "--arch", "x86_64", "--verify", "--json", "nop; ret"]);
    assert_eq!(code, 0, "err={err}");
    let asm: AsmJson = serde_json::from_str(&out).expect("asm json");
    assert_eq!(asm.hex, "90c3");
    assert!(asm.verified);

    // Non-Tier-1 language IDs and explicit invalid `--sleigh-dir` keep failing loudly.
    let (code, _out, err) = sb.run(&["disasm", "--arch", "z80:LE:16:default", "--hex", "00"]);
    assert_ne!(code, 0);
    assert!(err.contains("requires --sleigh-dir"), "err={err}");
    let missing = sb.root.join("no_such_specs");
    let (code, _out, err) = sb.run(&[
        "disasm",
        "--sleigh-dir",
        missing.to_str().expect("utf-8"),
        "--arch",
        "x86_64",
        "--hex",
        "c3",
    ]);
    assert_ne!(code, 0);
    assert!(err.contains("does not exist"), "err={err}");
    sb.assert_no_host_writes();
}

#[test]
fn objdump_decompile_and_emu_work_without_sleigh_dir() {
    let sb = Sandbox::new("analysis");
    // push rbp; mov rbp, rsp; mov eax, 42; pop rbp; ret
    let elf = sb.input(
        "ret42.elf",
        &minimal_elf64(
            62,
            &[0x55, 0x48, 0x89, 0xe5, 0xb8, 0x2a, 0, 0, 0, 0x5d, 0xc3],
        ),
    );
    let (code, out, err) = sb.run(&["objdump", "-d", &elf]);
    assert_eq!(code, 0, "err={err}");
    let upper = out.to_ascii_uppercase();
    assert!(
        upper.contains("MOV EAX,0X2A") && upper.contains("RET"),
        "out={out}"
    );

    for secure in [false, true] {
        let mut args = vec!["decompile", elf.as_str(), "--func", "all"];
        if secure {
            args.insert(0, "--secure");
        }
        let (code, out, err) = sb.run(&args);
        assert_eq!(code, 0, "secure={secure} err={err}");
        assert!(out.contains("return 42;"), "secure={secure} out={out}");
    }

    // mov eax, 60; xor edi, edi; syscall
    let exit_elf = sb.input(
        "exit0.elf",
        &minimal_elf64(62, &[0xb8, 0x3c, 0, 0, 0, 0x31, 0xff, 0x0f, 0x05]),
    );
    let (code, out, err) = sb.run(&["emu", &exit_elf, "--max-insns", "100", "--json"]);
    assert_eq!(code, 0, "err={err}");
    let emu: EmuJson = serde_json::from_str(&out).expect("emu json");
    assert_eq!(emu.exit_code, Some(0));
    sb.assert_no_host_writes();
}

#[test]
fn sys_boards_boot_from_bundled_specs() {
    let sb = Sandbox::new("sys");
    let rv_loop = sb.input("rv_loop.bin", &[0x6f, 0x00, 0x00, 0x00]); // j .
    let a64_loop = sb.input("a64_loop.bin", &[0x00, 0x00, 0x00, 0x14]); // b .
    for (board, image, secure) in [
        ("riscv64_virt", rv_loop.as_str(), false),
        ("aarch64_virt", a64_loop.as_str(), true),
    ] {
        let mut args = vec!["sys", board, "--image", image, "--quanta", "1", "--json"];
        if secure {
            args.insert(0, "--secure");
        }
        let (code, out, err) = sb.run(&args);
        assert_eq!(code, 0, "board={board} err={err}");
        let sys: SysJson = serde_json::from_str(&out).expect("sys json");
        assert_eq!(sys.board, board);
        assert_eq!(sys.quanta_executed, 1);
    }
    assert!(Path::new(&rv_loop).is_file());
    sb.assert_no_host_writes();
}

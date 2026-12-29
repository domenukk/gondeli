// SPDX-License-Identifier: MIT OR Apache-2.0
//! End-to-end CLI regression tests confirming that a partial `$XDG_DATA_HOME/gndli/specs`
//! directory (containing only `BPF`) acts as a soft lookup rather than a strict `explicit_sleigh_dir`
//! override: matching XDG languages load directly, missing Tier-1 ISAs fall back to the compiled-in
//! bundle, missing unbundled remote languages auto-fetch into the same XDG store, `--secure`
//! ignores XDG, and explicit `--sleigh-dir` / `GONDELI_SLEIGH_DIR` overrides still fail closed.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use gndli_cli::error::EXIT_OK;
use serde::Deserialize;

use super::temp_dir;

const ELF_HEADER_BYTES: usize = 0x40;
const ELF_PHDR_BYTES: usize = 0x38;
const ELF_CODE_OFFSET: usize = 0x80;
const ELF_CLASS_64: u8 = 2;
const ELF_DATA_LSB: u8 = 1;
const ELF_VERSION_CURRENT: u8 = 1;
const ELF_TYPE_EXEC: u16 = 2;
const ELF_MACHINE_X86_64: u16 = 62;
const ELF_LOAD_VADDR: u64 = 0x40_0000;
const ELF_ENTRY_VADDR: u64 = ELF_LOAD_VADDR + ELF_CODE_OFFSET as u64;
const ELF_PAGE_ALIGN: u64 = 0x1000;
const PT_LOAD: u32 = 1;
const PF_RX: u32 = 5;
const BPF_RET_IMM_ZERO_HEX: &str = "0600000000000000";
const M6502_NOP_HEX: &str = "ea";
const X86_NOP_HEX: &str = "90";

const STUB_BPF_LDEFS: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<language_definitions>
  <language processor="BPF"
            endian="little"
            size="32"
            variant="default"
            version="1.0"
            slafile="BPF_le.sla"
            processorspec="BPF.pspec"
            id="BPF:LE:32:default">
    <description>BPF processor 32-bit little-endian</description>
    <compiler name="default" spec="BPF.cspec" id="default"/>
  </language>
</language_definitions>
"#;

struct BinOutput {
    code: i32,
    stdout: String,
    stderr: String,
}

struct CliEnv<'a> {
    xdg: &'a Path,
    home: &'a Path,
    cwd: &'a Path,
    offline: bool,
    base_url: Option<&'a str>,
    sleigh_dir_env: Option<&'a Path>,
}

#[derive(Deserialize)]
struct SysSummary {
    board: String,
    exit: String,
    state_digest: String,
}

#[derive(Deserialize)]
struct DebugRcaDynamic {
    exit: String,
}

#[derive(Deserialize)]
struct DebugRcaSummary {
    dynamic: Option<DebugRcaDynamic>,
    notes: Vec<String>,
}

fn run_gndli(env: &CliEnv<'_>, args: &[&str]) -> BinOutput {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_gndli"));
    let _base = cmd
        .args(args)
        .env_remove("GONDELI_SLEIGH_DIR")
        .env_remove("GONDELI_GHIDRA_SLA_DIR")
        .env_remove("GONDELI_OFFLINE")
        .env_remove("GONDELI_NO_AUTO_FETCH")
        .env_remove("GONDELI_SPEC_BASE_URL")
        .env("XDG_DATA_HOME", env.xdg)
        .env("HOME", env.home)
        .current_dir(env.cwd);
    if env.offline {
        let _off = cmd.env("GONDELI_OFFLINE", "1");
    }
    if let Some(url) = env.base_url {
        let _u = cmd.env("GONDELI_SPEC_BASE_URL", url);
    }
    if let Some(dir) = env.sleigh_dir_env {
        let _sd = cmd.env("GONDELI_SLEIGH_DIR", dir);
    }
    let output = cmd.output().expect("spawn gndli");
    BinOutput {
        code: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

fn minimal_x86_64_elf(code: &[u8]) -> Vec<u8> {
    let mut buf = vec![0u8; ELF_CODE_OFFSET + code.len()];
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = ELF_CLASS_64;
    buf[5] = ELF_DATA_LSB;
    buf[6] = ELF_VERSION_CURRENT;
    buf[16..18].copy_from_slice(&ELF_TYPE_EXEC.to_le_bytes());
    buf[18..20].copy_from_slice(&ELF_MACHINE_X86_64.to_le_bytes());
    buf[20..24].copy_from_slice(&u32::from(ELF_VERSION_CURRENT).to_le_bytes());
    buf[24..32].copy_from_slice(&ELF_ENTRY_VADDR.to_le_bytes());
    buf[32..40].copy_from_slice(&(ELF_HEADER_BYTES as u64).to_le_bytes());
    buf[52..54].copy_from_slice(&(ELF_HEADER_BYTES as u16).to_le_bytes());
    buf[54..56].copy_from_slice(&(ELF_PHDR_BYTES as u16).to_le_bytes());
    buf[56..58].copy_from_slice(&1u16.to_le_bytes());
    let total = buf.len() as u64;
    let p = ELF_HEADER_BYTES;
    buf[p..p + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
    buf[p + 4..p + 8].copy_from_slice(&PF_RX.to_le_bytes());
    buf[p + 16..p + 24].copy_from_slice(&ELF_LOAD_VADDR.to_le_bytes());
    buf[p + 24..p + 32].copy_from_slice(&ELF_LOAD_VADDR.to_le_bytes());
    buf[p + 32..p + 40].copy_from_slice(&total.to_le_bytes());
    buf[p + 40..p + 48].copy_from_slice(&total.to_le_bytes());
    buf[p + 48..p + 56].copy_from_slice(&ELF_PAGE_ALIGN.to_le_bytes());
    buf[ELF_CODE_OFFSET..].copy_from_slice(code);
    buf
}

struct TestElves {
    ret_elf: String,
    exit_elf: String,
}

fn write_test_elves(dir: &Path) -> TestElves {
    // push rbp; mov rbp, rsp; pop rbp; ret
    let ret_path = dir.join("ret.elf");
    fs::write(
        &ret_path,
        minimal_x86_64_elf(&[0x55, 0x48, 0x89, 0xe5, 0x5d, 0xc3]),
    )
    .expect("write ret.elf");
    // mov eax, 60; xor edi, edi; syscall
    let exit_path = dir.join("exit0.elf");
    fs::write(
        &exit_path,
        minimal_x86_64_elf(&[0xb8, 0x3c, 0x00, 0x00, 0x00, 0x31, 0xff, 0x0f, 0x05]),
    )
    .expect("write exit0.elf");
    TestElves {
        ret_elf: ret_path.to_str().expect("utf8 ret.elf").to_string(),
        exit_elf: exit_path.to_str().expect("utf8 exit0.elf").to_string(),
    }
}

fn assert_bundled_tier1_suite(env: &CliEnv<'_>, ret_elf: &str, exit_elf: &str) {
    let d1 = run_gndli(env, &["disasm", "--arch", "x86_64", "--hex", X86_NOP_HEX]);
    assert_eq!(d1.code, EXIT_OK, "x86_64 stderr={}", d1.stderr);
    assert!(
        d1.stdout.to_ascii_uppercase().contains("NOP"),
        "{}",
        d1.stdout
    );

    let d2 = run_gndli(
        env,
        &[
            "disasm",
            "--arch",
            "x86:LE:64:default",
            "--hex",
            X86_NOP_HEX,
        ],
    );
    assert_eq!(d2.code, EXIT_OK, "x86:LE:64:default stderr={}", d2.stderr);
    assert!(
        d2.stdout.to_ascii_uppercase().contains("NOP"),
        "{}",
        d2.stdout
    );

    let sys = run_gndli(env, &["sys", "aarch64_virt", "--quanta", "1", "--json"]);
    assert_eq!(sys.code, EXIT_OK, "sys stderr={}", sys.stderr);
    let sys_json: SysSummary = serde_json::from_str(&sys.stdout).expect("sys json");
    assert_eq!(sys_json.board, "aarch64_virt");
    assert!(!sys_json.exit.is_empty(), "empty exit: {}", sys.stdout);
    assert!(
        !sys_json.state_digest.is_empty(),
        "empty state_digest: {}",
        sys.stdout
    );

    let asm = run_gndli(env, &["asm", "--arch", "x86_64", "--sleigh-asm", "nop"]);
    assert_eq!(asm.code, EXIT_OK, "asm stderr={}", asm.stderr);
    assert_eq!(asm.stdout.trim(), X86_NOP_HEX);

    let fd = run_gndli(env, &["disasm", ret_elf]);
    assert_eq!(fd.code, EXIT_OK, "file disasm stderr={}", fd.stderr);
    assert!(
        fd.stdout.to_ascii_uppercase().contains("RET"),
        "{}",
        fd.stdout
    );

    let rca = run_gndli(env, &["debug", "rca", exit_elf, "--json"]);
    assert_eq!(rca.code, EXIT_OK, "debug rca stderr={}", rca.stderr);
    let rca_json: DebugRcaSummary = serde_json::from_str(&rca.stdout).expect("rca json");
    assert!(
        rca_json
            .dynamic
            .as_ref()
            .is_some_and(|d| !d.exit.is_empty()),
        "expected dynamic enrichment in debug rca, stdout={}",
        rca.stdout
    );
    assert!(
        !rca_json
            .notes
            .iter()
            .any(|n| n.contains("ISA load skipped")),
        "unexpected ISA load skip: {:?}",
        rca_json.notes
    );
}

#[test]
fn partial_xdg_dir_preserves_bundled_tier1_and_explicit_fail_closed() {
    let root = temp_dir("xdg_partial_synth");
    let xdg = root.join("xdg");
    let home = root.join("home");
    let work = root.join("work");
    let specs_dir = xdg.join("gndli").join("specs");
    let bpf_lang_dir = specs_dir.join("BPF").join("data").join("languages");
    fs::create_dir_all(&bpf_lang_dir).expect("mkdir bpf");
    fs::create_dir_all(&home).expect("mkdir home");
    fs::create_dir_all(&work).expect("mkdir work");
    fs::write(bpf_lang_dir.join("BPF.ldefs"), STUB_BPF_LDEFS).expect("write BPF.ldefs");

    let elves = write_test_elves(&work);
    let env = CliEnv {
        xdg: &xdg,
        home: &home,
        cwd: &work,
        offline: true,
        base_url: None,
        sleigh_dir_env: None,
    };

    assert_bundled_tier1_suite(&env, &elves.ret_elf, &elves.exit_elf);
    assert!(!specs_dir.join("x86").exists());

    // Matching language in XDG with missing/broken SLA/slaspec surfaces a load error directly.
    let broken = run_gndli(
        &env,
        &[
            "disasm",
            "--arch",
            "BPF:LE:32:default",
            "--hex",
            BPF_RET_IMM_ZERO_HEX,
        ],
    );
    assert_ne!(broken.code, EXIT_OK);
    assert!(
        broken.stderr.contains("SLEIGH load failed"),
        "stderr={}",
        broken.stderr
    );

    // `--secure` ignores XDG completely while keeping bundled Tier-1 specs working.
    let sec_x64 = run_gndli(
        &env,
        &[
            "--secure",
            "disasm",
            "--arch",
            "x86_64",
            "--hex",
            X86_NOP_HEX,
        ],
    );
    assert_eq!(sec_x64.code, EXIT_OK, "stderr={}", sec_x64.stderr);
    let sec_bpf = run_gndli(
        &env,
        &[
            "--secure",
            "disasm",
            "--arch",
            "BPF:LE:32:default",
            "--hex",
            BPF_RET_IMM_ZERO_HEX,
        ],
    );
    assert_ne!(sec_bpf.code, EXIT_OK);
    assert!(
        sec_bpf.stderr.contains("--secure"),
        "stderr={}",
        sec_bpf.stderr
    );

    // Explicit `--sleigh-dir` and `GONDELI_SLEIGH_DIR` pointing to the partial dir fail closed.
    let specs_s = specs_dir.to_str().expect("utf8 specs_dir");
    for arch in ["x86_64", "x86:LE:64:default"] {
        let exp = run_gndli(
            &env,
            &[
                "disasm",
                "--sleigh-dir",
                specs_s,
                "--arch",
                arch,
                "--hex",
                X86_NOP_HEX,
            ],
        );
        assert_ne!(
            exp.code, EXIT_OK,
            "expected explicit fail-closed for {arch}"
        );
    }
    let env_override = CliEnv {
        sleigh_dir_env: Some(&specs_dir),
        ..env
    };
    let exp_env = run_gndli(
        &env_override,
        &["disasm", "--arch", "x86_64", "--hex", X86_NOP_HEX],
    );
    assert_ne!(exp_env.code, EXIT_OK);

    fs::remove_dir_all(&root).expect("cleanup");
}

fn host_processors_dir() -> Option<PathBuf> {
    ["GONDELI_SLEIGH_DIR", "GONDELI_GHIDRA_SLA_DIR"]
        .into_iter()
        .find_map(|key| std::env::var_os(key).filter(|v| !v.is_empty()))
        .map(PathBuf::from)
        .filter(|p| p.join("BPF/data/languages/BPF.ldefs").is_file())
        .filter(|p| p.join("6502/data/languages/6502.ldefs").is_file())
}

fn copy_dir_without_sla(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).expect("mkdir dst");
    let mut entries: Vec<_> = fs::read_dir(src)
        .expect("read src")
        .collect::<Result<Vec<_>, _>>()
        .expect("dir entry");
    entries.sort_by_key(fs::DirEntry::file_name);
    for entry in entries {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let sp = entry.path();
        let dp = dst.join(&name);
        if sp.is_dir() {
            copy_dir_without_sla(&sp, &dp);
        } else if !name_str.ends_with(".sla") && !name_str.ends_with(".sla.lock") {
            let _copied = fs::copy(&sp, &dp).expect("copy spec file");
        }
    }
}

#[test]
fn partial_xdg_dir_loads_real_bpf_and_autofetches_6502() {
    let Some(src_procs) = host_processors_dir() else {
        return;
    };

    let root = temp_dir("xdg_partial_real");
    let xdg = root.join("xdg");
    let home = root.join("home");
    let work = root.join("work");
    let mirror = root.join("mirror");
    let bpf_only_explicit = root.join("bpf_only_explicit");
    let specs_dir = xdg.join("gndli").join("specs");
    fs::create_dir_all(&home).expect("mkdir home");
    fs::create_dir_all(&work).expect("mkdir work");
    copy_dir_without_sla(
        &src_procs.join("BPF/data/languages"),
        &specs_dir.join("BPF/data/languages"),
    );
    copy_dir_without_sla(
        &src_procs.join("BPF/data/languages"),
        &bpf_only_explicit.join("BPF/data/languages"),
    );
    copy_dir_without_sla(
        &src_procs.join("6502/data/languages"),
        &mirror.join("6502/data/languages"),
    );

    let elves = write_test_elves(&work);
    let mirror_url = format!("file://{}", mirror.display());

    // (a) `BPF:LE:32:default` (exact and case-insensitive) loads directly from XDG even offline.
    let offline_env = CliEnv {
        xdg: &xdg,
        home: &home,
        cwd: &work,
        offline: true,
        base_url: None,
        sleigh_dir_env: None,
    };
    for bpf_id in ["BPF:LE:32:default", "bpf:le:32:default"] {
        let bpf = run_gndli(
            &offline_env,
            &["disasm", "--arch", bpf_id, "--hex", BPF_RET_IMM_ZERO_HEX],
        );
        assert_eq!(bpf.code, EXIT_OK, "{bpf_id} stderr={}", bpf.stderr);
        assert!(!bpf.stdout.trim().is_empty(), "{bpf_id} empty stdout");
    }

    // (b) Bundled Tier-1 commands succeed via fallback without fetching `x86` into XDG.
    let online_env = CliEnv {
        xdg: &xdg,
        home: &home,
        cwd: &work,
        offline: false,
        base_url: Some(&mirror_url),
        sleigh_dir_env: None,
    };
    assert_bundled_tier1_suite(&online_env, &elves.ret_elf, &elves.exit_elf);
    assert!(!specs_dir.join("x86").exists());

    // (c) Raw `6502:LE:16:default` auto-fetches from the `file://` mirror into the same XDG store.
    let m6502 = run_gndli(
        &online_env,
        &[
            "disasm",
            "--arch",
            "6502:LE:16:default",
            "--hex",
            M6502_NOP_HEX,
        ],
    );
    assert_eq!(m6502.code, EXIT_OK, "6502 stderr={}", m6502.stderr);
    assert!(
        m6502.stdout.to_ascii_uppercase().contains("NOP"),
        "stdout={}",
        m6502.stdout
    );
    assert!(specs_dir.join("6502/data/languages/6502.slaspec").is_file());

    // (d) `--secure` ignores populated XDG `BPF` while still allowing bundled `x86_64`.
    let sec_bpf = run_gndli(
        &online_env,
        &[
            "--secure",
            "disasm",
            "--arch",
            "BPF:LE:32:default",
            "--hex",
            BPF_RET_IMM_ZERO_HEX,
        ],
    );
    assert_ne!(sec_bpf.code, EXIT_OK);
    assert!(
        sec_bpf.stderr.contains("--secure"),
        "stderr={}",
        sec_bpf.stderr
    );
    let sec_x64 = run_gndli(
        &online_env,
        &[
            "--secure",
            "disasm",
            "--arch",
            "x86_64",
            "--hex",
            X86_NOP_HEX,
        ],
    );
    assert_eq!(sec_x64.code, EXIT_OK, "stderr={}", sec_x64.stderr);

    // (e) Explicit `--sleigh-dir <bpf_only_explicit>` fails closed for `x86_64`, `x86:LE:64:default`,
    // and `6502:LE:16:default`, and does not trigger auto-fetch into an empty XDG directory.
    let empty_xdg = root.join("empty_xdg");
    fs::create_dir_all(&empty_xdg).expect("mkdir empty_xdg");
    let exp_env = CliEnv {
        xdg: &empty_xdg,
        ..online_env
    };
    let bpf_exp_s = bpf_only_explicit.to_str().expect("utf8 bpf_only_explicit");
    struct DisasmProbe<'a> {
        arch: &'a str,
        hex: &'a str,
    }
    for probe in [
        DisasmProbe {
            arch: "x86_64",
            hex: X86_NOP_HEX,
        },
        DisasmProbe {
            arch: "x86:LE:64:default",
            hex: X86_NOP_HEX,
        },
        DisasmProbe {
            arch: "6502:LE:16:default",
            hex: M6502_NOP_HEX,
        },
    ] {
        let out = run_gndli(
            &exp_env,
            &[
                "disasm",
                "--sleigh-dir",
                bpf_exp_s,
                "--arch",
                probe.arch,
                "--hex",
                probe.hex,
            ],
        );
        assert_ne!(
            out.code, EXIT_OK,
            "expected explicit fail-closed for {}",
            probe.arch
        );
    }
    assert!(!empty_xdg.join("gndli/specs").exists());

    // (f) Corrupt `.slaspec` for a matching XDG language surfaces a parse/compile error.
    let corrupt_xdg = root.join("corrupt_xdg");
    let corrupt_bpf = corrupt_xdg.join("gndli/specs/BPF/data/languages");
    copy_dir_without_sla(&src_procs.join("BPF/data/languages"), &corrupt_bpf);
    fs::write(corrupt_bpf.join("BPF_le.slaspec"), "<<<corrupt sleigh>>>\n")
        .expect("corrupt slaspec");
    let corrupt_env = CliEnv {
        xdg: &corrupt_xdg,
        ..online_env
    };
    let corrupt_out = run_gndli(
        &corrupt_env,
        &[
            "disasm",
            "--arch",
            "BPF:LE:32:default",
            "--hex",
            BPF_RET_IMM_ZERO_HEX,
        ],
    );
    assert_ne!(corrupt_out.code, EXIT_OK);
    assert!(
        corrupt_out.stderr.contains("SLEIGH load failed"),
        "stderr={}",
        corrupt_out.stderr
    );

    fs::remove_dir_all(&root).expect("cleanup");
}

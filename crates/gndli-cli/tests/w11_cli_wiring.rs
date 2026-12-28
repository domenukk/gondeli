// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-11 CLI integration tests: `patch`, `objdump`, `project source-*`, `disasm --hex`,
//! `asm --verify`, `emu` guest `argv`/`--env`/`--taint-reg`, `spec install`, and post-exec seccomp.

#![forbid(unsafe_code)]

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_cli::args::{CliCommand, ObjdumpSyntax, parse_args, wants_json};
use gndli_cli::error::{EXIT_OK, EXIT_RUNTIME, EXIT_USAGE};
use gndli_cli::run_with_io;
use gndli_cli::sandbox_os::build_bwrap_plan;
use serde_json::Value;

fn gndli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_gndli")
}

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "gndli_w11_cli_{tag}_{}_{nanos}",
        std::process::id()
    ));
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

fn minimal_elf64(machine: u16, code: &[u8]) -> Vec<u8> {
    let hdr_len = 64 + 56;
    let mut elf = vec![0u8; hdr_len + code.len()];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    elf[5] = 1;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&2u16.to_le_bytes());
    elf[18..20].copy_from_slice(&machine.to_le_bytes());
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
    elf[hdr_len..].copy_from_slice(code);
    elf
}

fn sleigh_dir() -> Option<PathBuf> {
    std::env::var_os("GONDELI_SLEIGH_DIR")
        .or_else(|| std::env::var_os("GONDELI_GHIDRA_SLA_DIR"))
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
}

#[test]
fn patch_strict_va_dry_run_backup_nop_detour_ips_bps_apply_inject() {
    let dir = temp_dir("patch");
    let elf = minimal_elf64(62, &[0x90; 32]);
    let elf_path = dir.join("in.elf");
    fs::write(&elf_path, &elf).unwrap();
    let elf_s = elf_path.to_str().unwrap();
    let orig_b3 = blake3::hash(&elf).to_hex().to_string();

    // Unmapped VA `< len` is rejected without `--file-offset`.
    let out_p = dir.join("out.elf");
    let out_s = out_p.to_str().unwrap();
    let (code, _, err) = run_cli(&[
        "patch", elf_s, "--out", out_s, "--at", "0x78", "--hex", "cc",
    ]);
    assert_ne!(code, EXIT_OK, "unmapped ELF VA 0x78 must fail: {err}");
    assert!(!out_p.exists());

    // `--dry-run` writes nothing and does not require `--out`.
    let (code, out, err) = run_cli(&[
        "patch",
        elf_s,
        "--at",
        "0x400078",
        "--hex",
        "c3",
        "--expected-blake3",
        &orig_b3,
        "--dry-run",
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let dv: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(dv["dry_run"], true);
    assert_eq!(dv["file_offset"], "0x78");
    assert_eq!(dv["bytes_written"], 0);
    assert_eq!(dv["output_len"], elf.len() as u64);
    assert_eq!(dv["readback_verified"], false);
    assert!(!out_p.exists());

    // `--expected-blake3` mismatch fails closed.
    let zeros = "0".repeat(64);
    let (code, _, _) = run_cli(&[
        "patch",
        elf_s,
        "--out",
        out_s,
        "--at",
        "0x400078",
        "--hex",
        "c3",
        "--expected-blake3",
        &zeros,
    ]);
    assert_ne!(code, EXIT_OK);
    assert!(!out_p.exists());

    // Streaming `--file-offset` path + readback + `--backup` on overwrite.
    let (code, out, err) = run_cli(&[
        "patch",
        elf_s,
        "--out",
        out_s,
        "--file-offset",
        "--at",
        "0x78",
        "--hex",
        "c3",
        "--expected-blake3",
        &orig_b3,
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let sv: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(sv["readback_verified"], true);
    assert_eq!(sv["spans_verified"], 1);
    assert_eq!(sv["blake3"], dv["blake3"]);
    assert!(sv.get("sha256").is_none());

    // Overwrite `out.elf` with `--backup` + `--detour` + `--bps-out` + `--ips-out`.
    let bps = dir.join("d.bps");
    let ips = dir.join("d.ips");
    let (code, out, err) = run_cli(&[
        "patch",
        elf_s,
        "--out",
        out_s,
        "--backup",
        "--at",
        "0x400078",
        "--detour",
        "0x400088",
        "--bps-out",
        bps.to_str().unwrap(),
        "--ips-out",
        ips.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let bv: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(bv["bytes_hex"], "e90b000000");
    let bak = dir.join("out.elf.bak");
    assert_eq!(fs::read(&bak).unwrap()[0x78], 0xc3);
    assert!(fs::read(&ips).unwrap().starts_with(b"PATCH"));

    // `--apply` round-trips both BPS and IPS.
    for (tag, delta) in [("bps", &bps), ("ips", &ips)] {
        let applied = dir.join(format!("applied_{tag}.elf"));
        let (code, out, err) = run_cli(&[
            "patch",
            elf_s,
            "--apply",
            delta.to_str().unwrap(),
            "--out",
            applied.to_str().unwrap(),
            "--json",
        ]);
        assert_eq!(code, EXIT_OK, "{tag}: err={err}");
        let av: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(av["delta_format"], tag);
        assert_eq!(av["readback_verified"], true);
        assert_eq!(fs::read(&applied).unwrap(), fs::read(&out_p).unwrap());
    }

    // `--nop-len` and `--inject`.
    let nop_out = dir.join("nop.elf");
    let (code, _, err) = run_cli(&[
        "patch",
        out_s,
        "--out",
        nop_out.to_str().unwrap(),
        "--at",
        "0x400078",
        "--nop-len",
        "5",
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    assert_eq!(&fs::read(&nop_out).unwrap()[0x78..0x7d], &[0x90; 5]);

    let inj_out = dir.join("inj.elf");
    let (code, out, err) = run_cli(&[
        "patch",
        elf_s,
        "--out",
        inj_out.to_str().unwrap(),
        "--inject",
        ".gndli",
        "--hex",
        "9090c3",
        "--perms",
        "rx",
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let iv: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(iv["payload_len"], 3);
    assert_eq!(iv["readback_verified"], true);

    // `--fat-slice` on non-fat ELF is rejected; `--secure` rejects `--ips-out` and `--backup`.
    let (code, _, _) = run_cli(&[
        "patch",
        elf_s,
        "--dry-run",
        "--fat-slice",
        "0",
        "--at",
        "0x400078",
        "--hex",
        "90",
    ]);
    assert_ne!(code, EXIT_OK);
    let (code, _, _) = run_cli(&[
        "--secure",
        "patch",
        elf_s,
        "--ips-out",
        ips.to_str().unwrap(),
        "--at",
        "0x400078",
        "--hex",
        "90",
    ]);
    assert_eq!(code, EXIT_RUNTIME);
    let (code, _, _) = run_cli(&[
        "--secure", "patch", elf_s, "--out", out_s, "--backup", "--at", "0x400078", "--hex", "90",
    ]);
    assert_eq!(code, EXIT_RUNTIME);

    // M6: path aliasing (`foo.bak --out foo --backup`, `--out == --bps-out`, `--bps-out == input`)
    // and premature `.bak` overwrite on failing OOB patch + dir `.bak` rejection.
    let foo = dir.join("foo");
    let foo_bak = dir.join("foo.bak");
    fs::write(&foo, b"AAAA").unwrap();
    fs::write(&foo_bak, b"BBBB").unwrap();
    let hb = blake3::hash(b"BBBB").to_hex().to_string();
    let (code, _, _) = run_cli(&[
        "patch",
        foo_bak.to_str().unwrap(),
        "--out",
        foo.to_str().unwrap(),
        "--backup",
        "--expected-blake3",
        &hb,
        "--file-offset",
        "--at",
        "0",
        "--hex",
        "58",
    ]);
    assert_eq!(code, EXIT_USAGE);
    assert_eq!(fs::read(&foo).unwrap(), b"AAAA");
    assert_eq!(fs::read(&foo_bak).unwrap(), b"BBBB");

    let (code, _, _) = run_cli(&[
        "patch",
        elf_s,
        "--out",
        out_s,
        "--bps-out",
        out_s,
        "--at",
        "0x400078",
        "--hex",
        "90",
    ]);
    assert_eq!(code, EXIT_USAGE);
    let (code, _, _) = run_cli(&[
        "patch",
        elf_s,
        "--bps-out",
        elf_s,
        "--at",
        "0x400078",
        "--hex",
        "90",
    ]);
    assert_eq!(code, EXIT_USAGE);

    // OOB patch with `--backup` must NOT clobber existing `foo.bak` or create missing parent dir.
    let (code, _, _) = run_cli(&[
        "patch",
        elf_s,
        "--out",
        foo.to_str().unwrap(),
        "--backup",
        "--file-offset",
        "--at",
        "0x999999",
        "--hex",
        "90",
    ]);
    assert_ne!(code, EXIT_OK);
    assert_eq!(fs::read(&foo_bak).unwrap(), b"BBBB");
    let missing_parent = dir.join("should_not_exist");
    let (code, _, _) = run_cli(&[
        "patch",
        elf_s,
        "--out",
        missing_parent.join("o.bin").to_str().unwrap(),
        "--file-offset",
        "--at",
        "0x999999",
        "--hex",
        "90",
    ]);
    assert_ne!(code, EXIT_OK);
    assert!(!missing_parent.exists());

    // Directory `.bak` is rejected upfront.
    let bar = dir.join("bar");
    fs::write(&bar, b"CCCC").unwrap();
    fs::create_dir_all(dir.join("bar.bak")).unwrap();
    let (code, _, _) = run_cli(&[
        "patch",
        elf_s,
        "--out",
        bar.to_str().unwrap(),
        "--backup",
        "--file-offset",
        "--at",
        "0x78",
        "--hex",
        "90",
    ]);
    assert_eq!(code, EXIT_RUNTIME);
    assert_eq!(fs::read(&bar).unwrap(), b"CCCC");

    // M11 + m16: `--apply --fat-slice`, `--caves --out`, `--detour --file-offset` on ELF rejected.
    let (code, _, _) = run_cli(&[
        "patch",
        elf_s,
        "--apply",
        ips.to_str().unwrap(),
        "--fat-slice",
        "0",
        "--out",
        out_s,
    ]);
    assert_eq!(code, EXIT_USAGE);
    let (code, _, _) = run_cli(&["patch", elf_s, "--caves", "--out", out_s]);
    assert_eq!(code, EXIT_USAGE);
    let (code, _, _) = run_cli(&[
        "patch",
        elf_s,
        "--file-offset",
        "--at",
        "0x78",
        "--detour",
        "0x400088",
        "--dry-run",
    ]);
    assert_eq!(code, EXIT_USAGE);

    // m18: `--secure-os patch --dry-run --out <newdir>/out.bin` does not create `<newdir>`.
    let dry_parent = dir.join("dry_no_mkdir");
    let dry_argv = vec![
        "--secure-os".to_string(),
        "patch".to_string(),
        elf_s.to_string(),
        "--out".to_string(),
        dry_parent.join("out.bin").to_string_lossy().into_owned(),
        "--dry-run".to_string(),
        "--at".to_string(),
        "0x400078".to_string(),
        "--hex".to_string(),
        "90".to_string(),
    ];
    let dry_cmd = parse_args(&dry_argv).unwrap();
    let dry_plan =
        build_bwrap_plan(&std::env::current_exe().unwrap(), &dry_argv, &dry_cmd).unwrap();
    assert!(dry_plan.staged_out_file.is_none());
    assert!(!dry_parent.exists());

    // M10: symlinked ancestor in `--out` is rejected.
    #[cfg(unix)]
    {
        let victim = dir.join("victim");
        fs::create_dir_all(&victim).unwrap();
        let sym = dir.join("sym");
        std::os::unix::fs::symlink(&victim, &sym).unwrap();
        let (code, _, _) = run_cli(&[
            "patch",
            elf_s,
            "--out",
            sym.join("sub/out.bin").to_str().unwrap(),
            "--file-offset",
            "--at",
            "0x78",
            "--hex",
            "90",
        ]);
        assert_ne!(code, EXIT_OK);
        assert!(!victim.join("sub").exists());

        // `<missing>/../<symlink>/<target>` must also fail without creating either directory.
        let escape_out = dir.join("missing/../sym/escaped/out.bin");
        let (code, _, _) = run_cli(&[
            "patch",
            elf_s,
            "--out",
            escape_out.to_str().unwrap(),
            "--file-offset",
            "--at",
            "0x78",
            "--hex",
            "90",
        ]);
        assert_ne!(code, EXIT_OK);
        assert!(!dir.join("missing").exists());
        assert!(!victim.join("escaped").exists());
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn objdump_flags_syntax_and_sandbox_dash_c() {
    let dir = temp_dir("objdump");
    let x64_path = dir.join("x64.elf");
    fs::write(&x64_path, minimal_elf64(62, &[0x90, 0x90, 0x90, 0xc3])).unwrap();
    let a64_path = dir.join("a64.elf");
    fs::write(&a64_path, minimal_elf64(183, &[0x1f, 0x20, 0x03, 0xd5])).unwrap();

    // `-M att` is accepted on x86_64 and rejected on aarch64; unknown flavors fail with EXIT_USAGE.
    let (code, _, err) = run_cli(&["objdump", "-f", "-M", "att", x64_path.to_str().unwrap()]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let (code, _, _) = run_cli(&["objdump", "-f", "-M", "att", a64_path.to_str().unwrap()]);
    assert_eq!(code, EXIT_USAGE);
    let (code, _, err) = run_cli(&["objdump", "-M", "bogus", x64_path.to_str().unwrap()]);
    assert_eq!(code, EXIT_USAGE, "err={err}");

    // `-M intel` is accepted on x86_64 and rejected on aarch64.
    let (code, out, err) = run_cli(&[
        "objdump",
        "-f",
        "-T",
        "-r",
        "-C",
        "-M",
        "intel",
        x64_path.to_str().unwrap(),
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    assert!(out.contains("DYNAMIC SYMBOL TABLE:"));
    assert!(out.contains("RELOCATION RECORDS:"));

    let (code, _, _) = run_cli(&["objdump", "-f", "-M", "intel", a64_path.to_str().unwrap()]);
    assert_eq!(code, EXIT_USAGE);

    // `--start-address >= --stop-address` and `--max-insns 0` fail with EXIT_USAGE.
    let (code, _, _) = run_cli(&[
        "objdump",
        "-d",
        "--start-address",
        "0x400080",
        "--stop-address",
        "0x400080",
        x64_path.to_str().unwrap(),
    ]);
    assert_eq!(code, EXIT_USAGE);
    let (code, _, _) = run_cli(&[
        "objdump",
        "-d",
        "--max-insns",
        "0",
        x64_path.to_str().unwrap(),
    ]);
    assert_eq!(code, EXIT_USAGE);

    // m1: `--rust=false` does not enable Rust emission.
    let (code, out, err) = run_cli(&["objdump", "--rust=false", x64_path.to_str().unwrap()]);
    assert_eq!(code, EXIT_OK, "err={err}");
    assert!(!out.contains("Rust Edition 2024"), "out={out}");

    // `--no-decompile` rejects `objdump --rust`.
    let (code, _, _) = run_cli(&[
        "--no-decompile",
        "objdump",
        "--rust",
        x64_path.to_str().unwrap(),
    ]);
    assert_eq!(code, EXIT_RUNTIME);

    // `objdump -C` is boolean (must NOT swallow the following flag/binary in `wants_json` or `bwrap`).
    assert!(wants_json(["objdump", "-C", "--json", "a.elf"]));
    assert!(!wants_json(["project", "vcs", "status", "-C", "--json"]));
    let argv = vec![
        "--secure-os".to_string(),
        "objdump".to_string(),
        "-C".to_string(),
        "-t".to_string(),
        x64_path.to_string_lossy().into_owned(),
    ];
    let cmd = parse_args(&argv).unwrap();
    match &cmd {
        CliCommand::Objdump(o) => {
            assert!(o.demangle);
            assert_eq!(o.syntax, ObjdumpSyntax::Sleigh);
        }
        other => panic!("unexpected {other:?}"),
    }
    let plan = build_bwrap_plan(&std::env::current_exe().unwrap(), &argv, &cmd).unwrap();
    assert!(plan.binds.iter().any(|b| b.host == x64_path));

    // Also test `-d --max-insns` truncation and `--rust` when SLEIGH specs are present.
    if let Some(sla) = sleigh_dir() {
        let cache = dir.join("cache");
        let (code, out, err) = run_cli(&[
            "objdump",
            "-d",
            "--max-insns",
            "2",
            "--sleigh-dir",
            sla.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            x64_path.to_str().unwrap(),
        ]);
        assert_eq!(code, EXIT_OK, "err={err}");
        assert!(out.contains("Disassembly of section"), "out={out}");
        assert!(out.contains("truncated at --max-insns=2"), "out={out}");

        let (code, out, err) = run_cli(&[
            "objdump",
            "--rust",
            "--sleigh-dir",
            sla.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            x64_path.to_str().unwrap(),
        ]);
        assert_eq!(code, EXIT_OK, "err={err}");
        assert!(
            out.starts_with("// "),
            "standalone --rust must start with comment: {out}"
        );

        // M1: newline in binary filename cannot break out of `//` comment header.
        #[cfg(unix)]
        {
            let nl_path = dir.join("bad\nINJECTED_RUST.elf");
            fs::write(&nl_path, minimal_elf64(62, &[0xc3])).unwrap();
            let (code, out, err) = run_cli(&[
                "objdump",
                "--rust",
                "--sleigh-dir",
                sla.to_str().unwrap(),
                "--cache",
                cache.to_str().unwrap(),
                nl_path.to_str().unwrap(),
            ]);
            assert_eq!(code, EXIT_OK, "err={err}");
            assert!(
                !out.lines().any(|l| l.starts_with("INJECTED_RUST")),
                "comment injection: {out}"
            );
        }
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn project_source_mount_persistence_list_unmount_and_remap() {
    let dir = temp_dir("srcmount");
    let proj = dir.join("proj");
    let src = dir.join("src");
    fs::create_dir_all(&proj).unwrap();
    fs::create_dir_all(src.join("sub")).unwrap();
    let elf = dir.join("a.elf");
    fs::write(&elf, minimal_elf64(62, &[0xc3])).unwrap();

    // Ephemeral mount reports `persisted: false`.
    let (code, out, err) = run_cli(&[
        "project",
        "source-mount",
        elf.to_str().unwrap(),
        "--root",
        src.to_str().unwrap(),
        "--path-remap",
        "/build=sub",
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let ev: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(ev["persisted"], false);
    assert_eq!(ev["mounted"]["path_remap"].as_array().unwrap().len(), 1);

    // Persisted mount writes `.gndli/source_mounts.json`.
    let (code, out, err) = run_cli(&[
        "project",
        "source-mount",
        elf.to_str().unwrap(),
        "--root",
        src.to_str().unwrap(),
        "--id",
        "app",
        "--path-remap",
        "/build=sub",
        "--project",
        proj.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let pv: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(pv["persisted"], true);
    assert!(proj.join(".gndli/source_mounts.json").is_file());

    // `source-list` works even under `--secure`.
    let (code, out, err) = run_cli(&[
        "--secure",
        "project",
        "source-list",
        "--project",
        proj.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let lv: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(lv["count"], 1);
    assert_eq!(lv["mounts"][0]["id"], "app");

    // M10: trailing-slash symlink `--project link/` is rejected under `--secure`.
    #[cfg(unix)]
    {
        let proj_link = dir.join("proj_link");
        std::os::unix::fs::symlink(&proj, &proj_link).unwrap();
        let with_slash = format!("{}/", proj_link.display());
        let (code, _, _) = run_cli(&[
            "--secure",
            "project",
            "source-list",
            "--project",
            &with_slash,
            "--json",
        ]);
        assert_eq!(code, EXIT_RUNTIME);
    }

    // m9/m10: duplicate `--path-remap` is rejected.
    let (code, _, _) = run_cli(&[
        "project",
        "source-mount",
        elf.to_str().unwrap(),
        "--root",
        src.to_str().unwrap(),
        "--path-remap",
        "/b=sub",
        "--path-remap",
        "/b=.",
    ]);
    assert_eq!(code, EXIT_USAGE);

    // `--secure` rejects `source-unmount` and `source-mount --project`.
    let (code, _, _) = run_cli(&[
        "--secure",
        "project",
        "source-unmount",
        "--project",
        proj.to_str().unwrap(),
        "--id",
        "app",
    ]);
    assert_eq!(code, EXIT_RUNTIME);

    // `source-unmount` removes the persisted mount.
    let (code, out, err) = run_cli(&[
        "project",
        "source-unmount",
        "--project",
        proj.to_str().unwrap(),
        "--id",
        "app",
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let uv: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(uv["count"], 0);

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn disasm_hex_asm_verify_emu_argv_env_and_taint_reg() {
    // Argument parsing & validation checks.
    assert!(parse_args(["disasm", "--hex", "90"]).is_err());
    assert!(parse_args(["disasm", "a.bin", "--arch", "x86_64", "--hex", "90"]).is_err());
    assert!(parse_args(["disasm", "a.bin", "--addr", "0x1000"]).is_err());
    assert!(parse_args(["emu", "a.bin", "--env", "NOEQ"]).is_err());
    assert!(parse_args(["emu", "a.bin", "--env", "=val"]).is_err());
    assert!(parse_args(["emu", "a.bin", "extra_without_dash"]).is_err());

    match parse_args([
        "emu",
        "a.bin",
        "--env",
        "K=V",
        "--taint-reg",
        "RDI",
        "--taint-sink-reg",
        "RAX",
        "--attack",
        "ct",
        "--",
        "-flag",
        "arg2",
    ])
    .unwrap()
    {
        CliCommand::Emu(e) => {
            assert_eq!(e.argv, vec!["-flag", "arg2"]);
            assert_eq!(e.env, vec!["K=V"]);
            assert_eq!(e.obs.taint_regs, vec!["RDI"]);
            assert_eq!(e.obs.taint_sink_regs, vec!["RAX"]);
        }
        other => panic!("unexpected {other:?}"),
    }

    // `emu --attack ct` without `--taint-reg` fails closed with EXIT_USAGE; `sys` rejects `--taint-reg`.
    let (code, _, _) = run_cli(&["emu", "missing.elf", "--attack", "ct"]);
    assert_eq!(code, EXIT_USAGE);
    let (code, _, _) = run_cli(&["sys", "aarch64_virt", "--taint-reg", "x0"]);
    assert_eq!(code, EXIT_USAGE);

    // `disasm --hex` and `asm --verify` and `emu -- arg1 arg2` with SLEIGH specs.
    if let Some(sla) = sleigh_dir() {
        let dir = temp_dir("disasm_emu");
        let cache = dir.join("cache");
        let (code, out, err) = run_cli(&[
            "disasm",
            "--arch",
            "x86_64",
            "--hex",
            "90c3",
            "--addr",
            "0x401000",
            "--sleigh-dir",
            sla.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            "--json",
        ]);
        assert_eq!(code, EXIT_OK, "err={err}");
        let dv: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(dv["count"], 2);
        assert_eq!(dv["instructions"][0]["addr"], "0x401000");

        // Raw hex starting with ELF magic `7f454c46` is NOT misparsed as an ELF header.
        let (code, out, err) = run_cli(&[
            "disasm",
            "--arch",
            "x86_64",
            "--hex",
            "7f454c46",
            "--sleigh-dir",
            sla.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            "--json",
        ]);
        assert_eq!(code, EXIT_OK, "err={err}");
        let mv: Value = serde_json::from_str(&out).unwrap();
        assert!(mv["count"].as_u64().unwrap() >= 1);

        let (code, out, err) = run_cli(&[
            "asm",
            "--arch",
            "x86_64",
            "--verify",
            "--sleigh-dir",
            sla.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            "nop; ret",
            "--json",
        ]);
        assert_eq!(code, EXIT_OK, "err={err}");
        let av: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(av["hex"], "90c3");
        assert_eq!(av["verified"], true);

        // m11: `--verify=false` explicitly opts out even when `--sleigh-dir` is given.
        let (code, out, err) = run_cli(&[
            "asm",
            "--arch",
            "x86_64",
            "--verify=false",
            "--sleigh-dir",
            sla.to_str().unwrap(),
            "nop",
            "--json",
        ]);
        assert_eq!(code, EXIT_OK, "err={err}");
        let ov: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(ov["verified"], false);

        // M9: `patch --dry-run --asm --cache <empty>` must not write `.gisa` to disk.
        let dry_cache = dir.join("dry_cache");
        fs::create_dir_all(&dry_cache).unwrap();
        let raw_in = dir.join("raw.bin");
        fs::write(&raw_in, [0x00, 0x00]).unwrap();
        let (code, _, err) = run_cli(&[
            "patch",
            raw_in.to_str().unwrap(),
            "--dry-run",
            "--arch",
            "x86_64",
            "--at",
            "0",
            "--asm",
            "nop",
            "--sleigh-dir",
            sla.to_str().unwrap(),
            "--cache",
            dry_cache.to_str().unwrap(),
        ]);
        assert_eq!(code, EXIT_OK, "err={err}");
        assert_eq!(fs::read_dir(&dry_cache).unwrap().count(), 0);

        // `gndli emu` passes `argc = 3` (`[bin, "a", "b"]`) on the initial Linux stack.
        let prog = dir.join("argc.elf");
        fs::write(
            &prog,
            minimal_elf64(
                62,
                &[
                    0x48, 0x8b, 0x3c, 0x24, 0xb8, 0x3c, 0x00, 0x00, 0x00, 0x0f, 0x05,
                ],
            ),
        )
        .unwrap();
        let (code, out, err) = run_cli(&[
            "emu",
            prog.to_str().unwrap(),
            "--env",
            "HELLO=world",
            "--sleigh-dir",
            sla.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            "--json",
            "--",
            "a",
            "b",
        ]);
        assert_eq!(code, EXIT_OK, "err={err}");
        let ev: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(ev["exit_code"], 3, "out={out}");

        fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn spec_install_verifies_blake3_and_rejects_symlinks_and_secure() {
    let dir = temp_dir("spec_install");
    let src = dir.join("src");
    let dst = dir.join("dst");
    fs::create_dir_all(src.join("x86/data")).unwrap();
    fs::write(
        src.join("x86/data/test.ldefs"),
        b"<language_definitions/>\n",
    )
    .unwrap();

    // `--secure` rejects `spec install`.
    let (code, _, _) = run_cli(&[
        "--secure",
        "spec",
        "install",
        src.to_str().unwrap(),
        "--dest",
        dst.to_str().unwrap(),
    ]);
    assert_eq!(code, EXIT_RUNTIME);
    assert!(!dst.exists());

    // Self-install into subdirectory of `src` AND `src`-inside-`dest` (M2) are rejected.
    let (code, _, _) = run_cli(&[
        "spec",
        "install",
        src.to_str().unwrap(),
        "--dest",
        src.join("nested").to_str().unwrap(),
    ]);
    assert_eq!(code, EXIT_RUNTIME);
    let (code, _, _) = run_cli(&[
        "spec",
        "install",
        src.to_str().unwrap(),
        "--dest",
        dir.to_str().unwrap(),
    ]);
    assert_eq!(code, EXIT_RUNTIME);

    // Wrong `--expected-blake3` fails before creating `dst`.
    let zeros = "0".repeat(64);
    let (code, _, _) = run_cli(&[
        "spec",
        "install",
        src.to_str().unwrap(),
        "--dest",
        dst.to_str().unwrap(),
        "--expected-blake3",
        &zeros,
    ]);
    assert_eq!(code, EXIT_RUNTIME);
    assert!(!dst.exists());

    // Install succeeds and reports deterministic tree BLAKE3; re-install with matching digest verifies.
    let (code, out, err) = run_cli(&[
        "spec",
        "install",
        src.to_str().unwrap(),
        "--dest",
        dst.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let iv: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(iv["files_installed"], 1);
    let digest = iv["blake3"].as_str().unwrap().to_string();
    assert!(dst.join("x86/data/test.ldefs").is_file());

    let dst2 = dir.join("dst2");
    let (code, out, err) = run_cli(&[
        "spec",
        "install",
        src.to_str().unwrap(),
        "--dest",
        dst2.to_str().unwrap(),
        "--expected-blake3",
        &digest,
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let iv2: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(iv2["verified"], true);

    // Symlink inside `src` is rejected.
    #[cfg(unix)]
    {
        let link = src.join("x86/link.ldefs");
        std::os::unix::fs::symlink(src.join("x86/data/test.ldefs"), &link).unwrap();
        let dst3 = dir.join("dst3");
        let (code, _, _) = run_cli(&[
            "spec",
            "install",
            src.to_str().unwrap(),
            "--dest",
            dst3.to_str().unwrap(),
        ]);
        assert_eq!(code, EXIT_RUNTIME);
        assert!(!dst3.exists());
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn secure_binary_installs_post_exec_seccomp_and_forwards_ghidra_sla_dir() {
    // Spawn `gndli --secure mcp`, wait for a ping response so startup completed, and verify
    // `/proc/<pid>/status` reports `NoNewPrivs: 1` and `Seccomp: 2` (SECCOMP_MODE_FILTER).
    let mut child = Command::new(gndli_bin())
        .args(["mcp", "--secure"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn gndli mcp --secure");
    let mut stdin = child.stdin.take().expect("stdin");
    let mut reader = BufReader::new(child.stdout.take().expect("stdout"));
    writeln!(stdin, r#"{{"jsonrpc":"2.0","id":1,"method":"ping"}}"#).unwrap();
    stdin.flush().unwrap();
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    assert!(line.contains("\"result\""), "ping failed: {line}");

    let status = fs::read_to_string(format!("/proc/{}/status", child.id())).expect("proc status");
    let has_nnp = status
        .lines()
        .any(|l| l.starts_with("NoNewPrivs:") && l.trim_end().ends_with('1'));
    let has_seccomp = status
        .lines()
        .any(|l| l.starts_with("Seccomp:") && l.trim_end().ends_with('2'));
    drop(stdin);
    let _exit = child.wait().expect("wait");
    assert!(has_nnp, "expected NoNewPrivs: 1 in /proc/pid/status");
    assert!(has_seccomp, "expected Seccomp: 2 in /proc/pid/status");

    // Verify `build_bwrap_plan` forwards `GONDELI_GHIDRA_SLA_DIR` when set to a non-symlink dir.
    if let Some(sla) = std::env::var_os("GONDELI_GHIDRA_SLA_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| {
            fs::symlink_metadata(p).is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir())
        })
    {
        let argv = vec![
            "--secure-os".to_string(),
            "disasm".to_string(),
            "--arch".to_string(),
            "x86_64".to_string(),
            "--hex".to_string(),
            "90".to_string(),
        ];
        let cmd = parse_args(&argv).unwrap();
        let plan = build_bwrap_plan(&std::env::current_exe().unwrap(), &argv, &cmd).unwrap();
        assert!(
            plan.bwrap_args
                .iter()
                .any(|a| a == "GONDELI_GHIDRA_SLA_DIR"),
            "expected GONDELI_GHIDRA_SLA_DIR in bwrap_args: {:?}",
            plan.bwrap_args
        );
        assert!(plan.binds.iter().any(|b| b.read_only && b.host == sla));
    }
}

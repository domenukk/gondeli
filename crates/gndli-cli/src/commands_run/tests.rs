// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unit tests for `gndli run` parsing, Safe Mode policy, and multi-OS user execution.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_agent::SandboxMode;

use super::cmd_run;
use super::parse::{RunArgs, RunNetMode, RunTargetOs, parse_run};
use super::safe::{
    DEFAULT_SAFE_RUN_MAX_RAM_MB, DEFAULT_SAFE_RUN_MAX_STEPS, DEFAULT_SAFE_RUN_TIMEOUT_MS,
    resolve_run_limits, validate_run_safe_policy,
};
use crate::args::CliCommand;
use crate::args_sub::GlobalPolicy;
use crate::obs::{EmuObservabilityFlags, SanitizeMode};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_bin(name: &str, bytes: &[u8]) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("gndli-w21-cli-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join(name);
    std::fs::write(&path, bytes).expect("write bin");
    path
}

fn run_args(binary: PathBuf, jit: bool, sandbox: SandboxMode, host_fs: bool) -> RunArgs {
    RunArgs {
        binary,
        target_os: RunTargetOs::Auto,
        argv: Vec::new(),
        env: vec!["K=V".to_string()],
        clear_env: false,
        rootfs: None,
        net_mode: RunNetMode::None,
        sysroot: None,
        rw_sysroot: None,
        host_fs,
        jit,
        sanitize_modes: Vec::new(),
        obs: EmuObservabilityFlags::default(),
        max_insns: 100_000,
        max_steps: None,
        timeout_ms: None,
        max_ram_mb: None,
        max_vfs_mb: None,
        max_fds: None,
        max_procs: None,
        max_output_bytes: None,
        deterministic: false,
        dump_syscalls: false,
        sleigh_dir: Some(Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data")),
        cache: None,
        json: false,
        sandbox,
    }
}

fn put32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn minimal_pe64_hello() -> Vec<u8> {
    let funcs = [
        "GetStdHandle",
        "WriteFile",
        "HeapAlloc",
        "GetProcessHeap",
        "ExitProcess",
    ];
    let mut rdata = vec![0u8; 0x1000];
    let (ilt, iat_off, dll_off) = (40usize, 88usize, 136usize);
    rdata[dll_off..dll_off + 13].copy_from_slice(b"kernel32.dll\0");
    let (mut cur, mut iat) = (150usize, Vec::new());
    for (i, f) in funcs.iter().enumerate() {
        rdata[cur + 2..cur + 2 + f.len()].copy_from_slice(f.as_bytes());
        let raw = u64::from(0x2000u32 + cur as u32).to_le_bytes();
        rdata[ilt + i * 8..ilt + i * 8 + 8].copy_from_slice(&raw);
        rdata[iat_off + i * 8..iat_off + i * 8 + 8].copy_from_slice(&raw);
        iat.push(0x2000u32 + (iat_off + i * 8) as u32);
        cur = (cur + 2 + f.len() + 2) & !1;
    }
    for (o, v) in [(0, ilt), (12, dll_off), (16, iat_off)] {
        put32(&mut rdata, o, 0x2000 + v as u32);
    }
    let mut code = vec![
        0x48, 0x83, 0xec, 0x38, 0xb9, 20, 0, 0, 0, 0xff, 0xc9, 0x75, 0xfc,
    ];
    let call = |c: &mut Vec<u8>, t: u32| {
        let d = (t as i32).wrapping_sub((0x1000 + c.len() as u32 + 6) as i32);
        c.extend_from_slice(&[0xff, 0x15]);
        c.extend_from_slice(&d.to_le_bytes());
    };
    let lea = |c: &mut Vec<u8>, reg: u8, t: u32| {
        let d = (t as i32).wrapping_sub((0x1000 + c.len() as u32 + 7) as i32);
        c.extend_from_slice(&[0x48 | ((reg >> 3) << 2), 0x8d, 0x05 | ((reg & 7) << 3)]);
        c.extend_from_slice(&d.to_le_bytes());
    };
    call(&mut code, iat[3]);
    code.extend_from_slice(&[0x48, 0x89, 0xc1, 0xba, 8, 0, 0, 0, 0x41, 0xb8, 32, 0, 0, 0]);
    call(&mut code, iat[2]);
    code.extend_from_slice(&[0xb9, 0xf5, 0xff, 0xff, 0xff]);
    call(&mut code, iat[0]);
    code.extend_from_slice(&[0x48, 0x89, 0xc1]);
    lea(&mut code, 2, 0x3000);
    code.extend_from_slice(&[0x41, 0xb8, 8, 0, 0, 0]);
    lea(&mut code, 9, 0x3080);
    code.extend_from_slice(&[0x48, 0xc7, 0x44, 0x24, 0x20, 0, 0, 0, 0]);
    call(&mut code, iat[1]);
    code.extend_from_slice(&[0x31, 0xc9]);
    call(&mut code, iat[4]);

    let mut img = vec![0u8; 0x2000];
    img[0..2].copy_from_slice(b"MZ");
    put32(&mut img, 0x3c, 0x80);
    img[0x80..0x88].copy_from_slice(&[b'P', b'E', 0, 0, 0x64, 0x86, 3, 0]);
    img[0x94..0x9a].copy_from_slice(&[240, 0, 0x22, 0, 0x0b, 0x02]);
    img[0xb0..0xb8].copy_from_slice(&0x0000_0001_4000_0000u64.to_le_bytes());
    let hdr = [
        (0xa8, 0x1000),
        (0xb8, 0x1000),
        (0xbc, 0x0200),
        (0xd0, 0x4000),
        (0xd4, 0x0400),
        (0x104, 16),
        (0x110, 0x2000),
        (0x114, 40),
    ];
    for (o, v) in hdr {
        put32(&mut img, o, v);
    }
    let secs: [(&[u8; 8], u32, u32, u32, u32); 3] = [
        (b".text\0\0\0", 0x1000, 0x0600, 0x0400, 0x6000_0020),
        (b".rdata\0\0", 0x2000, 0x1000, 0x0a00, 0x4000_0040),
        (b".data\0\0\0", 0x3000, 0x0600, 0x1a00, 0xc000_0040),
    ];
    for (i, (n, va, rs, rp, ch)) in secs.into_iter().enumerate() {
        let p = 0x188 + i * 40;
        img[p..p + 8].copy_from_slice(n);
        for (o, v) in [(8, 0x1000), (12, va), (16, rs), (20, rp), (36, ch)] {
            put32(&mut img, p + o, v);
        }
    }
    img[0x0400..0x0400 + code.len()].copy_from_slice(&code);
    img[0x0a00..0x0a00 + rdata.len()].copy_from_slice(&rdata);
    img[0x1a00..0x1a08].copy_from_slice(b"PE-JIT!\n");
    img
}

fn minimal_macho64(is_arm64: bool, code: &[u8], data: &[u8]) -> Vec<u8> {
    let mut cmds = Vec::new();
    for (nm, va, vs, fo, fs, pr) in [
        ("__TEXT", 0x1_0000_0000u64, 0x2000u64, 0u64, 0x2000u64, 5u32),
        ("__DATA", 0x1_0000_4000, 0x1000, 0x2000, 0x1000, 3),
    ] {
        cmds.extend_from_slice(&0x19u32.to_le_bytes());
        cmds.extend_from_slice(&72u32.to_le_bytes());
        let mut b = [0u8; 16];
        b[..nm.len()].copy_from_slice(nm.as_bytes());
        cmds.extend_from_slice(&b);
        for w in [va, vs, fo, fs] {
            cmds.extend_from_slice(&w.to_le_bytes());
        }
        for w in [pr, pr, 0, 0] {
            cmds.extend_from_slice(&w.to_le_bytes());
        }
    }
    cmds.extend_from_slice(&0x8000_0028u32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(&0x1000u64.to_le_bytes());
    cmds.extend_from_slice(&0u64.to_le_bytes());
    let mut img = vec![0u8; 0x3000];
    let cpu = if is_arm64 {
        0x0100_000cu32
    } else {
        0x0100_0007
    };
    for (o, v) in [
        (0, 0xfeed_facf),
        (4, cpu),
        (12, 2),
        (16, 3),
        (20, cmds.len() as u32),
    ] {
        put32(&mut img, o, v);
    }
    img[32..32 + cmds.len()].copy_from_slice(&cmds);
    img[0x1000..0x1000 + code.len()].copy_from_slice(code);
    img[0x2000..0x2000 + data.len()].copy_from_slice(data);
    img
}

#[test]
fn cli_run_safe_mode_flags_and_policy_invariants() {
    let gp = GlobalPolicy::default();
    let parsed = parse_run(
        &[
            "--secure".into(),
            "--rootfs".into(),
            "alpine.tar.gz".into(),
            "--net".into(),
            "mock".into(),
            "--max-steps".into(),
            "100000".into(),
            "--timeout-ms".into(),
            "5000".into(),
            "--max-ram-mb".into(),
            "64".into(),
            "--max-vfs-mb".into(),
            "32".into(),
            "--max-fds".into(),
            "32".into(),
            "--max-procs".into(),
            "4".into(),
            "--max-output-bytes".into(),
            "4096".into(),
            "--deterministic".into(),
            "--clear-env".into(),
            "--asan".into(),
            "--taint".into(),
            "--trace".into(),
            "--dump-syscalls".into(),
            "--lua-script".into(),
            "function on_syscall(emu, ev) return nil end".into(),
            "--lua-memfs".into(),
            "/bin/app".into(),
        ],
        false,
        gp,
    )
    .expect("parse safe run");
    let CliCommand::Run(args) = parsed else {
        panic!("expected CliCommand::Run");
    };
    assert_eq!(args.rootfs, Some(PathBuf::from("alpine.tar.gz")));
    assert_eq!(args.net_mode, RunNetMode::Mock);
    assert_eq!(args.max_steps, Some(100_000));
    assert_eq!(args.timeout_ms, Some(5_000));
    assert_eq!(args.max_ram_mb, Some(64));
    assert_eq!(args.max_vfs_mb, Some(32));
    assert_eq!(args.max_fds, Some(32));
    assert_eq!(args.max_procs, Some(4));
    assert_eq!(args.max_output_bytes, Some(4096));
    assert!(args.deterministic);
    assert!(args.clear_env);
    assert!(args.dump_syscalls);
    assert!(args.obs.taint);
    assert!(args.obs.trace_blocks);
    assert!(args.obs.lua_inline.is_some());
    assert!(args.obs.lua_script.is_none());
    assert!(args.obs.lua_memfs);
    assert!(args.sanitize_modes.contains(&SanitizeMode::Asan));

    // Safe mode rejects --net host, --jit, and --host-fs.
    let mut bad_net = args.clone();
    bad_net.net_mode = RunNetMode::Host;
    assert!(validate_run_safe_policy(&bad_net).is_err());

    let mut bad_jit = args.clone();
    bad_jit.jit = true;
    assert!(validate_run_safe_policy(&bad_jit).is_err());

    let mut bad_fs = args;
    bad_fs.host_fs = true;
    assert!(validate_run_safe_policy(&bad_fs).is_err());

    // Secure defaults apply even when flags are omitted.
    let defaults = run_args(PathBuf::from("/bin/app"), false, SandboxMode::Secure, false);
    let lim = resolve_run_limits(&defaults);
    assert_eq!(lim.max_steps, 100_000.min(DEFAULT_SAFE_RUN_MAX_STEPS));
    assert_eq!(lim.timeout_ms, Some(DEFAULT_SAFE_RUN_TIMEOUT_MS));
    assert_eq!(
        lim.max_ram_bytes,
        Some(DEFAULT_SAFE_RUN_MAX_RAM_MB * 1024 * 1024)
    );
    assert!(lim.clear_env);
    assert!(lim.deterministic);
}

#[test]
fn cli_run_auto_detects_pe64_and_macho_tier0_and_jit_parity() {
    let gp = GlobalPolicy::default();
    let parsed = parse_run(&["--os=windows".into(), "a.exe".into()], false, gp).expect("os");
    assert!(matches!(
        parsed,
        CliCommand::Run(RunArgs {
            target_os: RunTargetOs::Windows,
            ..
        })
    ));
    assert!(parse_run(&["--os=bogus".into(), "a".into()], false, gp).is_err());

    let pe_path = temp_bin("hello.exe", &minimal_pe64_hello());
    let x64_code: Vec<u8> = [
        &[
            0xb9, 20, 0, 0, 0, 0xff, 0xc9, 0x75, 0xfc, 0xb8, 4, 0, 0, 2, 0xbf, 1, 0, 0, 0, 0x48,
            0xbe,
        ][..],
        &0x1_0000_4000u64.to_le_bytes(),
        &[
            0xba, 8, 0, 0, 0, 0x0f, 0x05, 0xb8, 3, 0, 0, 1, 0x0f, 0x05, 0x31, 0xc0, 0xc3,
        ],
    ]
    .concat();
    let mac_x64 = temp_bin("mac_x64", &minimal_macho64(false, &x64_code, b"MAC-X64\n"));
    let a64_words: [u32; 13] = [
        0xd280_0289,
        0xf100_0529,
        0x54ff_ffe1,
        0xd280_0020,
        0xd288_0001,
        0xf2c0_0021,
        0xd280_0102,
        0xd280_0090,
        0xd400_1001,
        0xd280_0290,
        0xd400_1001,
        0xd280_0000,
        0xd65f_03c0,
    ];
    let a64_code: Vec<u8> = a64_words.into_iter().flat_map(u32::to_le_bytes).collect();
    let mac_a64 = temp_bin("mac_a64", &minimal_macho64(true, &a64_code, b"MAC-A64\n"));

    for (path, expected) in [
        (&pe_path, &b"PE-JIT!\n"[..]),
        (&mac_x64, b"MAC-X64\n"),
        (&mac_a64, b"MAC-A64\n"),
    ] {
        for jit in [false, true] {
            let (mut out, mut err) = (Vec::new(), Vec::new());
            cmd_run(
                &run_args(path.clone(), jit, SandboxMode::Standard, false),
                false,
                &mut out,
                &mut err,
            )
            .expect("run");
            assert_eq!(out, expected, "path={} jit={jit}", path.display());
        }
    }
    let (mut out, mut err) = (Vec::new(), Vec::new());
    assert!(
        cmd_run(
            &run_args(pe_path.clone(), true, SandboxMode::Secure, false),
            false,
            &mut out,
            &mut err
        )
        .is_err()
    );
    assert!(
        cmd_run(
            &run_args(pe_path.clone(), false, SandboxMode::Secure, true),
            false,
            &mut out,
            &mut err
        )
        .is_err()
    );
    for p in [&pe_path, &mac_x64, &mac_a64] {
        let _rm = p.parent().map(std::fs::remove_dir_all);
    }
}

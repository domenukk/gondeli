// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-14B CLI integration tests: `gndli run` (`gndli-run` applet), `sandbox_os` flag
//! classification & `Workspace` default-dir binding, and `--gdb-source` / `monitor decomp`.

#![forbid(unsafe_code)]

use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use gndli_agent::gndli_system::gdb::{decode_packet_body, frame_packet};
use gndli_cli::args::{CliCommand, parse_args};
use gndli_cli::error::{EXIT_OK, EXIT_RUNTIME, EXIT_USAGE};
use gndli_cli::multicall::{MulticallDispatch, lookup_applet, resolve_multicall_argv};
use gndli_cli::sandbox_os::build_bwrap_plan;
use gndli_cli::{run_with_argv0_io, run_with_io};
use serde_json::Value;

static DIR_SEQ: AtomicU64 = AtomicU64::new(0);

const BASE_ADDR: u64 = 0x0040_0000;
const ENTRY_ADDR: u64 = 0x0040_0078;
const ELF64_HDR_LEN: usize = 64;
const ELF64_PHDR_LEN: usize = 56;
const ELF64_CODE_OFF: usize = ELF64_HDR_LEN + ELF64_PHDR_LEN;
const ELF64_SHDR_LEN: usize = 64;
const ELF64_SYM_LEN: usize = 24;
const PAGE_ALIGN: u64 = 0x1000;
const EM_X86_64: u16 = 62;
const ET_EXEC: u16 = 2;
const PT_LOAD: u32 = 1;
const PF_RX: u32 = 5;
const HEX_RADIX: u32 = 16;

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "gndli_w14b_cli_{label}_{}_{seq}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Build a minimal static x86-64 ELF64 that writes `msg` to stdout (fd 1) and calls
/// `exit_group(exit_code)` (`syscall` 231).
fn make_hello_exit_elf(msg: &[u8], exit_code: u8) -> Vec<u8> {
    let msg_va = ENTRY_ADDR + 36;
    let mut code: Vec<u8> = Vec::new();
    // mov eax, 1 (SYS_write); mov edi, 1; movabs rsi, msg_va; mov edx, len; syscall
    code.extend_from_slice(&[0xb8, 0x01, 0x00, 0x00, 0x00]); // 5
    code.extend_from_slice(&[0xbf, 0x01, 0x00, 0x00, 0x00]); // 10
    code.extend_from_slice(&[0x48, 0xbe]); // 12
    code.extend_from_slice(&msg_va.to_le_bytes()); // 20
    code.push(0xba); // 21
    code.extend_from_slice(&(msg.len() as u32).to_le_bytes()); // 25
    code.extend_from_slice(&[0x0f, 0x05]); // 27
    // mov eax, 231 (SYS_exit_group); mov edi, exit_code; syscall
    code.extend_from_slice(&[0xb8, 0xe7, 0x00, 0x00, 0x00]); // 32 (4 bytes short of 36)
    code.extend_from_slice(&[0x6a, exit_code, 0x5f]); // push imm8; pop rdi (35)
    code.push(0x90); // nop (36)
    assert_eq!(code.len(), 36);
    // Patch syscall right before msg (adjust msg_va to +38).
    code.extend_from_slice(&[0x0f, 0x05]); // 38
    let fixed_msg_va = ENTRY_ADDR + code.len() as u64;
    code[12..20].copy_from_slice(&fixed_msg_va.to_le_bytes());
    code.extend_from_slice(msg);

    let total = ELF64_CODE_OFF + code.len();
    let mut elf = vec![0u8; total];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    elf[5] = 1;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
    elf[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&ENTRY_ADDR.to_le_bytes());
    elf[32..40].copy_from_slice(&(ELF64_HDR_LEN as u64).to_le_bytes());
    elf[52..54].copy_from_slice(&(ELF64_HDR_LEN as u16).to_le_bytes());
    elf[54..56].copy_from_slice(&(ELF64_PHDR_LEN as u16).to_le_bytes());
    elf[56..58].copy_from_slice(&1u16.to_le_bytes());
    elf[64..68].copy_from_slice(&PT_LOAD.to_le_bytes());
    elf[68..72].copy_from_slice(&PF_RX.to_le_bytes());
    elf[80..88].copy_from_slice(&BASE_ADDR.to_le_bytes());
    elf[88..96].copy_from_slice(&BASE_ADDR.to_le_bytes());
    elf[96..104].copy_from_slice(&(total as u64).to_le_bytes());
    elf[104..112].copy_from_slice(&(total as u64).to_le_bytes());
    elf[112..120].copy_from_slice(&PAGE_ALIGN.to_le_bytes());
    elf[ELF64_CODE_OFF..].copy_from_slice(&code);
    elf
}

/// Build a minimal x86-64 ELF64 containing a named `answer` function (`mov eax, 42; ret`) and
/// a `.symtab` section so `gndli` resolves `answer` cleanly.
fn make_named_func_elf() -> Vec<u8> {
    let text_va = 0x0040_1000u64;
    let text_off = 0x1000usize;
    let code = [0xb8u8, 0x2a, 0x00, 0x00, 0x00, 0xc3];
    let shstrtab = b"\x00.text\x00.shstrtab\x00.strtab\x00.symtab\x00";
    let strtab = b"\x00answer\x00";
    let shstr_off = 0x1040usize;
    let str_off = 0x1080usize;
    let sym_off = 0x1100usize;
    let shdr_off = 0x1200usize;
    let mut elf = vec![0u8; shdr_off + 5 * ELF64_SHDR_LEN];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    elf[5] = 1;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
    elf[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&text_va.to_le_bytes());
    elf[32..40].copy_from_slice(&(ELF64_HDR_LEN as u64).to_le_bytes());
    elf[40..48].copy_from_slice(&(shdr_off as u64).to_le_bytes());
    elf[52..54].copy_from_slice(&(ELF64_HDR_LEN as u16).to_le_bytes());
    elf[54..56].copy_from_slice(&(ELF64_PHDR_LEN as u16).to_le_bytes());
    elf[56..58].copy_from_slice(&1u16.to_le_bytes());
    elf[58..60].copy_from_slice(&(ELF64_SHDR_LEN as u16).to_le_bytes());
    elf[60..62].copy_from_slice(&5u16.to_le_bytes());
    elf[62..64].copy_from_slice(&2u16.to_le_bytes());
    // PT_LOAD
    elf[64..68].copy_from_slice(&PT_LOAD.to_le_bytes());
    elf[68..72].copy_from_slice(&PF_RX.to_le_bytes());
    elf[72..80].copy_from_slice(&(text_off as u64).to_le_bytes());
    elf[80..88].copy_from_slice(&text_va.to_le_bytes());
    elf[88..96].copy_from_slice(&text_va.to_le_bytes());
    elf[96..104].copy_from_slice(&(code.len() as u64).to_le_bytes());
    elf[104..112].copy_from_slice(&(code.len() as u64).to_le_bytes());
    elf[112..120].copy_from_slice(&PAGE_ALIGN.to_le_bytes());
    elf[text_off..text_off + code.len()].copy_from_slice(&code);
    elf[shstr_off..shstr_off + shstrtab.len()].copy_from_slice(shstrtab);
    elf[str_off..str_off + strtab.len()].copy_from_slice(strtab);
    // sym[1] = answer
    let s = sym_off + ELF64_SYM_LEN;
    elf[s..s + 4].copy_from_slice(&1u32.to_le_bytes());
    elf[s + 4] = (1 << 4) | 2; // STB_GLOBAL | STT_FUNC
    elf[s + 6..s + 8].copy_from_slice(&1u16.to_le_bytes());
    elf[s + 8..s + 16].copy_from_slice(&text_va.to_le_bytes());
    elf[s + 16..s + 24].copy_from_slice(&(code.len() as u64).to_le_bytes());
    let write_shdr = |buf: &mut [u8],
                      idx: usize,
                      name: u32,
                      ty: u32,
                      flags: u64,
                      addr: u64,
                      off: usize,
                      sz: usize,
                      link: u32,
                      info: u32,
                      entsz: usize| {
        let b = shdr_off + idx * ELF64_SHDR_LEN;
        buf[b..b + 4].copy_from_slice(&name.to_le_bytes());
        buf[b + 4..b + 8].copy_from_slice(&ty.to_le_bytes());
        buf[b + 8..b + 16].copy_from_slice(&flags.to_le_bytes());
        buf[b + 16..b + 24].copy_from_slice(&addr.to_le_bytes());
        buf[b + 24..b + 32].copy_from_slice(&(off as u64).to_le_bytes());
        buf[b + 32..b + 40].copy_from_slice(&(sz as u64).to_le_bytes());
        buf[b + 40..b + 44].copy_from_slice(&link.to_le_bytes());
        buf[b + 44..b + 48].copy_from_slice(&info.to_le_bytes());
        buf[b + 48..b + 56].copy_from_slice(&1u64.to_le_bytes());
        buf[b + 56..b + 64].copy_from_slice(&(entsz as u64).to_le_bytes());
    };
    write_shdr(&mut elf, 1, 1, 1, 6, text_va, text_off, code.len(), 0, 0, 0);
    write_shdr(&mut elf, 2, 7, 3, 0, 0, shstr_off, shstrtab.len(), 0, 0, 0);
    write_shdr(&mut elf, 3, 17, 3, 0, 0, str_off, strtab.len(), 0, 0, 0);
    write_shdr(
        &mut elf,
        4,
        25,
        2,
        0,
        0,
        sym_off,
        2 * ELF64_SYM_LEN,
        3,
        1,
        ELF64_SYM_LEN,
    );
    elf
}

struct CliRunResult {
    code: i32,
    stdout: String,
    stderr: String,
}

fn run_cli(args: &[&str]) -> CliRunResult {
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_with_io(args.iter().copied(), &mut out, &mut err);
    CliRunResult {
        code,
        stdout: String::from_utf8_lossy(&out).into_owned(),
        stderr: String::from_utf8_lossy(&err).into_owned(),
    }
}

fn hex_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for &b in s.as_bytes() {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn hex_decode_utf8(raw: &[u8]) -> String {
    let bytes: Vec<u8> = raw
        .chunks(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), HEX_RADIX).unwrap())
        .collect();
    String::from_utf8(bytes).unwrap()
}

fn send_rsp(stream: &mut TcpStream, body: &[u8]) -> Vec<u8> {
    stream.write_all(&frame_packet(body)).unwrap();
    stream.flush().unwrap();
    let mut buf = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        stream.read_exact(&mut byte).unwrap();
        if byte[0] == b'+' && buf.is_empty() {
            continue;
        }
        buf.push(byte[0]);
        if let Some(hash) = buf.iter().position(|&c| c == b'#')
            && buf.len() >= hash + 3
        {
            stream.write_all(b"+").unwrap();
            let start = usize::from(buf.first() == Some(&b'$'));
            return decode_packet_body(&buf[start..hash], buf[hash + 1], buf[hash + 2]).unwrap();
        }
    }
}

#[test]
fn run_parses_flags_and_multicall_applet() {
    assert!(lookup_applet("/usr/local/bin/gndli-run").is_some());
    assert_eq!(
        resolve_multicall_argv(
            "gndli-run",
            vec!["prog.elf".into(), "--".into(), "a".into()]
        ),
        MulticallDispatch::Invoke(vec![
            "run".into(),
            "prog.elf".into(),
            "--".into(),
            "a".into()
        ])
    );
    assert_eq!(
        resolve_multicall_argv("gndli-run", vec!["--version".into()]),
        MulticallDispatch::PrintVersion("gndli-run")
    );

    let cmd = parse_args([
        "run",
        "prog.elf",
        "--sysroot",
        "/srv/root",
        "--host-fs",
        "--env",
        "FOO=bar",
        "--jit",
        "--sanitize",
        "asan,ubsan",
        "--max-insns",
        "1234",
        "--",
        "-x",
        "arg1",
    ])
    .unwrap();
    match cmd {
        CliCommand::Run(r) => {
            assert_eq!(r.binary, PathBuf::from("prog.elf"));
            assert_eq!(r.sysroot, Some(PathBuf::from("/srv/root")));
            assert!(r.rw_sysroot.is_none());
            assert!(r.host_fs);
            assert_eq!(r.env, vec!["FOO=bar"]);
            assert!(r.jit);
            assert_eq!(r.sanitize_modes.len(), 2);
            assert_eq!(r.max_insns, 1234);
            assert_eq!(r.argv, vec!["-x", "arg1"]);
        }
        other => panic!("unexpected {other:?}"),
    }

    assert!(parse_args(["run", "prog.elf", "--sysroot", "/a", "--rw-sysroot", "/b"]).is_err());
    assert!(parse_args(["run", "prog.elf", "--env", "NOEQUALS"]).is_err());
    let mut out = Vec::new();
    let mut err = Vec::new();
    let rc = run_with_argv0_io(["gndli-run", "--sysroot", ""], &mut out, &mut err);
    assert_eq!(rc, EXIT_USAGE);
}

#[test]
fn run_executes_static_elf_and_propagates_exit_code() {
    let dir = temp_dir("run_exec");
    let elf_path = dir.join("hello.elf");
    fs::write(&elf_path, make_hello_exit_elf(b"hi-run\n", 7)).unwrap();
    let elf_s = elf_path.to_str().unwrap();

    let res = run_cli(&["run", elf_s]);
    assert_eq!(res.code, 7, "stderr={}", res.stderr);
    assert_eq!(res.stdout, "hi-run\n");
    assert!(
        res.stderr.is_empty(),
        "non-zero exit must be silent, got: {}",
        res.stderr
    );

    let res_json = run_cli(&["run", elf_s, "--json"]);
    assert_eq!(res_json.code, 7);
    let parsed: Value = serde_json::from_str(&res_json.stdout).unwrap();
    assert_eq!(parsed["exit_code"], 7);
    assert_eq!(parsed["stdout"], "hi-run\n");
    assert_eq!(parsed["stderr"], "");

    // Multi-call argv0 dispatch runs the same ELF cleanly.
    let mut out = Vec::new();
    let mut err = Vec::new();
    let rc = run_with_argv0_io(["/bin/gndli-run", elf_s], &mut out, &mut err);
    assert_eq!(rc, 7);
    assert_eq!(out, b"hi-run\n");

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn run_denies_host_fs_and_jit_under_secure_and_requires_opt_in() {
    let dir = temp_dir("run_sec");
    let sysroot = dir.join("sysroot");
    fs::create_dir_all(&sysroot).unwrap();
    let elf_path = dir.join("ok.elf");
    fs::write(&elf_path, make_hello_exit_elf(b"", 0)).unwrap();
    let elf_s = elf_path.to_str().unwrap();
    let sr_s = sysroot.to_str().unwrap();

    let no_opt = run_cli(&["run", elf_s, "--sysroot", sr_s]);
    assert_eq!(no_opt.code, EXIT_RUNTIME);
    assert!(no_opt.stderr.contains("allow_host_fs"), "{}", no_opt.stderr);

    let sec_fs = run_cli(&["--secure", "run", elf_s, "--host-fs"]);
    assert_eq!(sec_fs.code, EXIT_RUNTIME);
    assert!(
        sec_fs.stderr.contains("sandbox") || sec_fs.stderr.contains("denied"),
        "{}",
        sec_fs.stderr
    );

    let sec_sr = run_cli(&["--secure", "run", elf_s, "--sysroot", sr_s, "--host-fs"]);
    assert_eq!(sec_sr.code, EXIT_RUNTIME);

    let sec_jit = run_cli(&["--secure", "run", elf_s, "--jit"]);
    assert_eq!(sec_jit.code, EXIT_RUNTIME);

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn sandbox_os_classifies_run_sysroot_gdb_source_and_workspace_default_dir() {
    let dir = temp_dir("sbx_flags");
    let sysroot = dir.join("sr");
    let out_dir = dir.join("gdbsrc");
    fs::create_dir_all(&sysroot).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    let elf_path = dir.join("prog.elf");
    fs::write(&elf_path, make_hello_exit_elf(b"", 0)).unwrap();
    let exe = std::env::current_exe().unwrap();

    // `run --sysroot <sr> <elf>` binds both read-only and never confuses `--sysroot` with positional.
    let run_argv = vec![
        "--secure-os".into(),
        "run".into(),
        "--sysroot".into(),
        sysroot.to_string_lossy().into_owned(),
        elf_path.to_string_lossy().into_owned(),
        "--".into(),
        "--not-a-host-file".into(),
    ];
    let run_cmd = parse_args(&run_argv).unwrap();
    let run_plan = build_bwrap_plan(&exe, &run_argv, &run_cmd).unwrap();
    assert!(
        run_plan
            .binds
            .iter()
            .any(|b| b.read_only && b.host == sysroot)
    );
    assert!(
        run_plan
            .binds
            .iter()
            .any(|b| b.read_only && b.host == elf_path)
    );
    assert!(run_plan.binds.iter().all(|b| b.read_only));

    // `emu --gdb-source <dir> <elf>` classifies `--gdb-source` as a value flag, not positional 0.
    let emu_argv = vec![
        "--secure-os".into(),
        "emu".into(),
        "--gdb-source".into(),
        out_dir.to_string_lossy().into_owned(),
        elf_path.to_string_lossy().into_owned(),
    ];
    let emu_cmd = parse_args(&emu_argv).unwrap();
    let emu_plan = build_bwrap_plan(&exe, &emu_argv, &emu_cmd).unwrap();
    assert!(
        emu_plan
            .binds
            .iter()
            .any(|b| b.read_only && b.host == elf_path)
    );

    // `project workspace resolve` without `--project` binds default `.` and passes `--project <guest>`.
    let ws_argv = vec![
        "--secure-os".into(),
        "project".into(),
        "workspace".into(),
        "resolve".into(),
        "--addr".into(),
        "ap0:0x1000".into(),
    ];
    let ws_cmd = parse_args(&ws_argv).unwrap();
    let ws_plan = build_bwrap_plan(&exe, &ws_argv, &ws_cmd).unwrap();
    let cwd = std::env::current_dir().unwrap();
    assert!(
        ws_plan.binds.iter().any(|b| b.read_only && b.host == cwd),
        "expected default cwd bind for project workspace"
    );
    assert!(
        ws_plan.bwrap_args.iter().any(|a| a == "--project"),
        "expected --project flag before rewritten default workspace dir"
    );

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn gdb_source_emits_sidecars_and_respects_no_decompile() {
    let dir = temp_dir("gdb_src");
    let elf_path = dir.join("ans.elf");
    let out_dir = dir.join("sidecars");
    fs::write(&elf_path, make_named_func_elf()).unwrap();
    let elf_s = elf_path.to_str().unwrap();
    let out_s = out_dir.to_str().unwrap();

    // Refused under `--no-decompile` on both `emu` and `sys`.
    let denied_emu = run_cli(&["--no-decompile", "emu", elf_s, "--gdb-source", out_s]);
    assert_eq!(denied_emu.code, EXIT_RUNTIME);
    assert!(denied_emu.stderr.to_ascii_lowercase().contains("decomp"));
    assert!(!out_dir.exists());

    let denied_sys = run_cli(&[
        "--no-decompile",
        "sys",
        "aarch64_virt",
        "--gdb-source",
        out_s,
    ]);
    assert_eq!(denied_sys.code, EXIT_RUNTIME);
    assert!(denied_sys.stderr.to_ascii_lowercase().contains("decomp"));

    // Refused under `--secure` (host write).
    let denied_sec = run_cli(&["--secure", "emu", elf_s, "--gdb-source", out_s]);
    assert_eq!(denied_sec.code, EXIT_RUNTIME);

    // Allowed: emits `.c`, `.debug.elf`, and `load.gdb`.
    let ok = run_cli(&["emu", elf_s, "--gdb-source", out_s, "--max-insns", "2"]);
    assert_eq!(ok.code, EXIT_OK, "stderr={}", ok.stderr);
    let load_gdb = fs::read_to_string(out_dir.join("load.gdb")).unwrap();
    assert!(load_gdb.contains("add-symbol-file"), "{load_gdb}");
    let entries: Vec<String> = fs::read_dir(&out_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    let debug_elf = entries
        .iter()
        .find(|n| n.ends_with(".debug.elf"))
        .expect("expected .debug.elf");
    assert!(entries.iter().any(|n| n.ends_with(".c")));
    let elf_bytes = fs::read(out_dir.join(debug_elf)).unwrap();
    assert_eq!(&elf_bytes[0..4], b"\x7fELF");

    fs::remove_dir_all(&dir).unwrap();
}

struct LineNotifyWriter {
    tx: Option<mpsc::Sender<String>>,
    buf: Vec<u8>,
}

impl Write for LineNotifyWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.buf.extend_from_slice(data);
        if let Some(pos) = self.buf.iter().position(|&b| b == b'\n')
            && let Some(tx) = self.tx.take()
        {
            let line = String::from_utf8_lossy(&self.buf[..pos]).into_owned();
            let _sent = tx.send(line);
        }
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn query_gdb_monitor(no_decompile: bool, elf_path: &Path) -> String {
    let (tx, rx) = mpsc::channel();
    let path_s = elf_path.to_string_lossy().into_owned();
    let handle = thread::spawn(move || {
        let mut argv = vec!["emu", "--gdb", "127.0.0.1:0", "--json"];
        if no_decompile {
            argv.insert(0, "--no-decompile");
        }
        argv.push(&path_s);
        let mut out = LineNotifyWriter {
            tx: Some(tx),
            buf: Vec::new(),
        };
        let mut err = Vec::new();
        run_with_io(argv, &mut out, &mut err)
    });
    let first_line = rx.recv_timeout(Duration::from_secs(15)).unwrap();
    let info: Value = serde_json::from_str(&first_line).unwrap();
    let bind = info["bind"]
        .as_str()
        .or_else(|| info["addr"].as_str())
        .unwrap_or_else(|| panic!("unexpected gdb startup JSON: {first_line}"));
    let mut stream = TcpStream::connect(bind).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let reply = send_rsp(
        &mut stream,
        format!("qRcmd,{}", hex_encode("decomp answer")).as_bytes(),
    );
    let _kill = send_rsp(&mut stream, b"D");
    drop(stream);
    let _rc = handle.join().unwrap();
    hex_decode_utf8(&reply)
}

#[test]
fn gdb_monitor_decomp_works_and_respects_no_decompile() {
    let dir = temp_dir("gdb_mon");
    let elf_path = dir.join("ans.elf");
    fs::write(&elf_path, make_named_func_elf()).unwrap();

    let allowed = query_gdb_monitor(false, &elf_path);
    assert!(
        allowed.contains("answer") && allowed.contains("return"),
        "expected decompiled C, got: {allowed}"
    );

    let denied = query_gdb_monitor(true, &elf_path);
    assert!(
        denied.to_ascii_lowercase().contains("decomp")
            || denied.to_ascii_lowercase().contains("error"),
        "expected policy denial, got: {denied}"
    );
    assert!(!denied.contains("return 42"), "leaked code: {denied}");

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn sys_kernel_sanitizers_boot_and_report_json() {
    let bad = run_cli(&["sys", "aarch64_virt", "--kasan", "--interactive"]);
    assert_eq!(bad.code, EXIT_USAGE);

    let ok = run_cli(&[
        "sys",
        "aarch64_virt",
        "--quanta",
        "1",
        "--kasan",
        "--kmsan",
        "--ktsan",
        "--kmemleak",
        "--json",
    ]);
    assert_eq!(ok.code, EXIT_OK, "stderr={}", ok.stderr);
    let parsed: Value = serde_json::from_str(&ok.stdout).unwrap();
    let san = &parsed["sanitizers"];
    assert_eq!(san["kasan_enabled"], true);
    assert_eq!(san["kmsan_enabled"], true);
    assert_eq!(san["ktsan_enabled"], true);
    assert_eq!(san["kmemleak_enabled"], true);
    assert_eq!(parsed["jit_used"], false);
}

#[test]
fn rewrite_elf64_and_secure_rejection() {
    let dir = temp_dir("rewrite");
    let in_path = dir.join("in.elf");
    let out_path = dir.join("out.elf");
    // Entry 0x0040_1000: `mov eax, 42 (5 bytes); ret (1 byte)` -> displaced_len = 5.
    fs::write(&in_path, make_named_func_elf()).unwrap();
    let in_s = in_path.to_str().unwrap();
    let out_s = out_path.to_str().unwrap();

    // Missing --hook fails with usage error.
    let no_hook = run_cli(&["rewrite", in_s, "--out", out_s]);
    assert_eq!(no_hook.code, EXIT_USAGE);

    // `--secure` refuses writing --out.
    let sec = run_cli(&[
        "--secure",
        "rewrite",
        in_s,
        "--out",
        out_s,
        "--hook",
        "0x401000:5:canary=0xdeadbeef",
    ]);
    assert_eq!(sec.code, EXIT_RUNTIME);
    assert!(!out_path.exists());

    // `--dry-run` works even under `--secure` and reports cave/trampoline JSON.
    let dry = run_cli(&[
        "--secure",
        "rewrite",
        in_s,
        "--dry-run",
        "--hook",
        "0x401000:5:none",
        "--json",
    ]);
    assert_eq!(dry.code, EXIT_OK, "stderr={}", dry.stderr);
    let dj: Value = serde_json::from_str(&dry.stdout).unwrap();
    assert_eq!(dj["dry_run"], true);
    assert_eq!(dj["trampolines"].as_array().unwrap().len(), 1);
    assert!(!out_path.exists());

    // Real write succeeds and grows the ELF with a trampoline cave.
    let ok = run_cli(&[
        "rewrite",
        in_s,
        "--out",
        out_s,
        "--hook",
        "0x401000:5:canary=0x1122334455667788",
        "--json",
    ]);
    assert_eq!(ok.code, EXIT_OK, "stderr={}", ok.stderr);
    let oj: Value = serde_json::from_str(&ok.stdout).unwrap();
    assert_eq!(oj["dry_run"], false);
    let written = fs::read(&out_path).unwrap();
    assert_eq!(&written[0..4], b"\x7fELF");
    assert!(written.len() as u64 == oj["output_len"].as_u64().unwrap());

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn query_rop_and_crypto_scan_and_spec_fetch() {
    let dir = temp_dir("rop_crypto_spec");
    let elf_path = dir.join("scan.elf");
    let mut blob = make_hello_exit_elf(b"expand 32-byte k", 0);
    // Append a `pop rdi; ret` gadget (5f c3) inside the PT_LOAD executable segment.
    blob.extend_from_slice(&[0x5f, 0xc3]);
    let new_len = blob.len() as u64;
    blob[96..104].copy_from_slice(&new_len.to_le_bytes());
    blob[104..112].copy_from_slice(&new_len.to_le_bytes());
    fs::write(&elf_path, &blob).unwrap();
    let elf_s = elf_path.to_str().unwrap();

    let rop = run_cli(&["query", elf_s, "--rop", "--max-prefix", "4", "--json"]);
    assert_eq!(rop.code, EXIT_OK, "stderr={}", rop.stderr);
    let rj: Value = serde_json::from_str(&rop.stdout).unwrap();
    assert!(rj["count"].as_u64().unwrap() >= 1, "rop={rj}");

    let crypto = run_cli(&["query", elf_s, "--crypto-scan", "--json"]);
    assert_eq!(crypto.code, EXIT_OK, "stderr={}", crypto.stderr);
    let cj: Value = serde_json::from_str(&crypto.stdout).unwrap();
    assert!(
        cj["hits"]
            .as_array()
            .unwrap()
            .iter()
            .any(|h| h["name"].as_str().is_some_and(|n| n.contains("ChaCha"))),
        "crypto={cj}"
    );

    // `--max-prefix` without `--rop` rejected.
    assert_eq!(
        run_cli(&["query", elf_s, "--crypto-scan", "--max-prefix", "4"]).code,
        EXIT_USAGE
    );

    // `spec fetch`: build a manifest-pinned spec directory, verify under `--secure`, then install.
    let src_dir = dir.join("specs_src");
    let dst_dir = dir.join("specs_dst");
    fs::create_dir_all(src_dir.join("Toy")).unwrap();
    fs::write(src_dir.join("Toy/toy.txt"), b"toy-spec-v1\n").unwrap();
    let mut files = std::collections::BTreeMap::new();
    let _prev = files.insert("Toy/toy.txt".to_string(), b"toy-spec-v1\n".to_vec());
    let mf = gndli_agent::gndli_sleigh::spec_fetch::build_spec_manifest("1.0", &files).unwrap();
    let mf_text = gndli_agent::gndli_sleigh::spec_fetch::format_spec_manifest(&mf);
    let mf_path = dir.join("manifest.toml");
    fs::write(&mf_path, mf_text).unwrap();

    // Unpinned `spec fetch` fails closed.
    let unpinned = run_cli(&[
        "spec",
        "fetch",
        src_dir.to_str().unwrap(),
        "--dest",
        dst_dir.to_str().unwrap(),
    ]);
    assert_eq!(unpinned.code, EXIT_USAGE);

    // `--verify-only` succeeds even under `--secure`.
    let ver = run_cli(&[
        "--secure",
        "spec",
        "fetch",
        src_dir.to_str().unwrap(),
        "--manifest",
        mf_path.to_str().unwrap(),
        "--verify-only",
        "--json",
    ]);
    assert_eq!(ver.code, EXIT_OK, "stderr={}", ver.stderr);
    let vj: Value = serde_json::from_str(&ver.stdout).unwrap();
    assert_eq!(vj["files_verified"], 1);

    // `--secure` without `--verify-only` is refused.
    let sec_inst = run_cli(&[
        "--secure",
        "spec",
        "fetch",
        src_dir.to_str().unwrap(),
        "--manifest",
        mf_path.to_str().unwrap(),
        "--dest",
        dst_dir.to_str().unwrap(),
    ]);
    assert_eq!(sec_inst.code, EXIT_RUNTIME);
    assert!(!dst_dir.exists());

    // Normal install copies and verifies.
    let inst = run_cli(&[
        "spec",
        "fetch",
        src_dir.to_str().unwrap(),
        "--manifest",
        mf_path.to_str().unwrap(),
        "--dest",
        dst_dir.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(inst.code, EXIT_OK, "stderr={}", inst.stderr);
    let ij: Value = serde_json::from_str(&inst.stdout).unwrap();
    assert_eq!(ij["files_installed"], 1);
    assert_eq!(
        fs::read(dst_dir.join("Toy/toy.txt")).unwrap(),
        b"toy-spec-v1\n"
    );

    // `sandbox_os` classifies `spec fetch --manifest` and `rewrite --hook`.
    let exe = std::env::current_exe().unwrap();
    let sf_argv = vec![
        "--secure-os".into(),
        "spec".into(),
        "fetch".into(),
        "--manifest".into(),
        mf_path.to_string_lossy().into_owned(),
        "--verify-only".into(),
        src_dir.to_string_lossy().into_owned(),
    ];
    let sf_cmd = parse_args(&sf_argv).unwrap();
    let sf_plan = build_bwrap_plan(&exe, &sf_argv, &sf_cmd).unwrap();
    assert!(
        sf_plan
            .binds
            .iter()
            .any(|b| b.read_only && b.host == mf_path)
    );
    assert!(
        sf_plan
            .binds
            .iter()
            .any(|b| b.read_only && b.host == src_dir)
    );

    // `--max-prefix` and `--max-gadgets` enforce upper bounds.
    assert_eq!(
        run_cli(&["query", elf_s, "--rop", "--max-prefix", "999999"]).code,
        EXIT_USAGE
    );
    assert_eq!(
        run_cli(&["query", elf_s, "--rop", "--max-gadgets", "999999"]).code,
        EXIT_USAGE
    );

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn review_1648_regressions_gdb_escape_run_ubsan_and_early_secure_os_reject() {
    let dir = temp_dir("r1648");
    let ans_path = dir.join("ans.elf");
    fs::write(&ans_path, make_named_func_elf()).unwrap();
    let ans_s = ans_path.to_str().unwrap();

    // MAJOR 1: `--gdb-source` rejects control characters (newline injection) in out_dir.
    let bad_dir = dir.join("dbg\nshell id\n#");
    let bad_res = run_cli(&[
        "emu",
        ans_s,
        "--gdb-source",
        bad_dir.to_str().unwrap(),
        "--max-insns",
        "1",
    ]);
    assert_eq!(bad_res.code, EXIT_USAGE, "stderr={}", bad_res.stderr);
    assert!(!bad_dir.exists());

    // MAJOR 1: quotes inside out_dir are escaped in `load.gdb` (single line, no injection).
    let quoted_dir = dir.join("dbg\"quoted");
    let q_res = run_cli(&[
        "emu",
        ans_s,
        "--gdb-source",
        quoted_dir.to_str().unwrap(),
        "--max-insns",
        "1",
    ]);
    assert_eq!(q_res.code, EXIT_OK, "stderr={}", q_res.stderr);
    let load_gdb = fs::read_to_string(quoted_dir.join("load.gdb")).unwrap();
    assert!(load_gdb.contains("dbg\\\"quoted"), "{load_gdb}");
    let add_lines: Vec<&str> = load_gdb
        .lines()
        .filter(|l| l.starts_with("add-symbol-file "))
        .collect();
    assert_eq!(add_lines.len(), 1, "{load_gdb}");

    // MAJOR 2: `--sanitize ubsan` reports findings (not silently dropped); `lsan` is rejected.
    let ubsan_elf = dir.join("ub.elf");
    // xor edx, edx (31 d2); mov eax, 1 (b8 01 00 00 00); xor ecx, ecx (31 c9);
    // div ecx (f7 f1) -> triggers IntDiv divide-by-zero in UbsanChecker::on_arith;
    // mov eax, 231 (b8 e7 00 00 00); xor edi, edi (31 ff); syscall (0f 05).
    let ub_code: [u8; 20] = [
        0x31, 0xd2, 0xb8, 0x01, 0x00, 0x00, 0x00, 0x31, 0xc9, 0xf7, 0xf1, 0xb8, 0xe7, 0x00, 0x00,
        0x00, 0x31, 0xff, 0x0f, 0x05,
    ];
    let total = ELF64_CODE_OFF + ub_code.len();
    let mut elf = vec![0u8; total];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    elf[5] = 1;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
    elf[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&ENTRY_ADDR.to_le_bytes());
    elf[32..40].copy_from_slice(&(ELF64_HDR_LEN as u64).to_le_bytes());
    elf[52..54].copy_from_slice(&(ELF64_HDR_LEN as u16).to_le_bytes());
    elf[54..56].copy_from_slice(&(ELF64_PHDR_LEN as u16).to_le_bytes());
    elf[56..58].copy_from_slice(&1u16.to_le_bytes());
    elf[64..68].copy_from_slice(&PT_LOAD.to_le_bytes());
    elf[68..72].copy_from_slice(&PF_RX.to_le_bytes());
    elf[80..88].copy_from_slice(&BASE_ADDR.to_le_bytes());
    elf[88..96].copy_from_slice(&BASE_ADDR.to_le_bytes());
    elf[96..104].copy_from_slice(&(total as u64).to_le_bytes());
    elf[104..112].copy_from_slice(&(total as u64).to_le_bytes());
    elf[112..120].copy_from_slice(&PAGE_ALIGN.to_le_bytes());
    elf[ELF64_CODE_OFF..].copy_from_slice(&ub_code);
    fs::write(&ubsan_elf, &elf).unwrap();
    let ub_s = ubsan_elf.to_str().unwrap();

    let ub_json = run_cli(&["run", ub_s, "--sanitize", "ubsan", "--json"]);
    let parsed: Value = serde_json::from_str(&ub_json.stdout).unwrap();
    let findings = parsed["sanitizer_findings"]
        .as_array()
        .unwrap_or_else(|| panic!("expected sanitizer_findings array: {parsed}"));
    assert!(!findings.is_empty(), "expected UBSan finding: {parsed}");

    let ub_text = run_cli(&["run", ub_s, "--sanitize", "ubsan"]);
    assert!(
        ub_text.stderr.contains("sanitizer:"),
        "expected sanitizer line on stderr, got: {}",
        ub_text.stderr
    );

    let lsan_res = run_cli(&["run", ub_s, "--sanitize", "lsan"]);
    assert_eq!(lsan_res.code, EXIT_USAGE, "stderr={}", lsan_res.stderr);

    // MINOR 2: `--secure-os run --rw-sysroot` fails before re-exec (never reaches embedded re-exec error).
    let sr = dir.join("sr");
    fs::create_dir_all(&sr).unwrap();
    let early = run_cli(&[
        "--secure-os",
        "run",
        ub_s,
        "--rw-sysroot",
        sr.to_str().unwrap(),
    ]);
    assert_eq!(early.code, EXIT_RUNTIME);
    assert!(
        early.stderr.contains("sandbox violation"),
        "expected early sandbox violation before --secure-os re-exec, got: {}",
        early.stderr
    );

    fs::remove_dir_all(&dir).unwrap();
}

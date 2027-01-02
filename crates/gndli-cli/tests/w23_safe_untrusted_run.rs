// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave 23 end-to-end Safe Mode (`--secure` & `--secure-os`) integration tests covering:
//! - Host filesystem isolation (`/etc/passwd` read block, host write containment in CoW VFS)
//! - Malicious `--rootfs` tarball rejection (tar-slip `..`, absolute path, symlink escape, tar bomb)
//! - Network isolation (`--net none`, `--net host` denial, `--net mock` + Lua `on_mock_net`)
//! - Resource DoS bombs (infinite loop `max_steps`/`timeout_ms`, OOM `max_ram_mb`, fork bomb
//!   `max_procs`, FD exhaustion `max_fds`, stdout flood `max_output_bytes`)
//! - Sandboxed Lua hooking (`on_syscall`, `on_mem_write`, `on_block`, `on_mock_net`, `--lua-memfs`)
//!   plus Lua sandbox escape & infinite-loop fuel exhaustion rejections
//! - Full-system `gndli sys --secure` hardening (`--tap`, `--slirp`, `--share-9p`, `--plugin`,
//!   `--jit` denied; `--lua-script`, `--lua-memfs`, `--kasan`, `--record-ttd`, caps allowed)
//! - Live `--secure-os` subprocess execution & launcher plan verification.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_agent::gndli_emu::MockNetEvent;
use gndli_cli::args::parse_args;
use gndli_cli::error::{EXIT_OK, EXIT_RUNTIME, EXIT_USAGE};
use gndli_cli::run_with_io;
use gndli_cli::sandbox_os::{
    SANDBOX_LAUNCHER_BIN, build_launcher_plan, find_bwrap, find_sandbox_launcher,
};
use serde::Deserialize;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

const CODE_VA: u64 = 0x0040_1000;
const DATA_VA: u64 = 0x0040_2000;
const BUF_VA: u64 = 0x0040_2800;

fn tmp_dir(tag: &str) -> PathBuf {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("gndli-w23-safe-{tag}-{}-{n}", std::process::id()));
    fs::create_dir_all(&dir).expect("mkdir tmp");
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

/// Build a minimal static little-endian x86_64 Linux ELF64 executable:
/// - PT_LOAD 0 (RX): file offset `0x1000`, vaddr `0x401000`, size `0x1000` (code)
/// - PT_LOAD 1 (RW): file offset `0x2000`, vaddr `0x402000`, size `0x1000` (data + scratch at `0x402800`)
fn make_x64_elf(code: &[u8], data: &[u8]) -> Vec<u8> {
    assert!(code.len() <= 0x1000);
    assert!(data.len() <= 0x0800);
    let mut img = vec![0u8; 0x3000];
    // ELF64 header
    img[0..4].copy_from_slice(b"\x7fELF");
    img[4] = 2; // ELFCLASS64
    img[5] = 1; // ELFDATA2LSB
    img[6] = 1; // EV_CURRENT
    img[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    img[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    img[20..24].copy_from_slice(&1u32.to_le_bytes()); // e_version
    img[24..32].copy_from_slice(&CODE_VA.to_le_bytes()); // e_entry
    img[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    img[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    img[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    img[56..58].copy_from_slice(&2u16.to_le_bytes()); // e_phnum

    let write_phdr = |buf: &mut [u8], off: usize, flags: u32, file_off: u64, va: u64| {
        buf[off..off + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        buf[off + 4..off + 8].copy_from_slice(&flags.to_le_bytes());
        buf[off + 8..off + 16].copy_from_slice(&file_off.to_le_bytes());
        buf[off + 16..off + 24].copy_from_slice(&va.to_le_bytes());
        buf[off + 24..off + 32].copy_from_slice(&va.to_le_bytes());
        buf[off + 32..off + 40].copy_from_slice(&0x1000u64.to_le_bytes());
        buf[off + 40..off + 48].copy_from_slice(&0x1000u64.to_le_bytes());
        buf[off + 48..off + 56].copy_from_slice(&0x1000u64.to_le_bytes());
    };
    write_phdr(&mut img, 64, 5, 0x1000, CODE_VA); // PF_R | PF_X
    write_phdr(&mut img, 64 + 56, 6, 0x2000, DATA_VA); // PF_R | PF_W
    img[0x1000..0x1000 + code.len()].copy_from_slice(code);
    img[0x2000..0x2000 + data.len()].copy_from_slice(data);
    img
}

/// Emit `mov <reg64>, imm64` (`48 b8..bf` or `49 b8..bf` for r8..r15).
fn emit_mov_imm64(code: &mut Vec<u8>, reg: u8, imm: u64) {
    let rex = if reg >= 8 { 0x49 } else { 0x48 };
    code.push(rex);
    code.push(0xb8 + (reg & 7));
    code.extend_from_slice(&imm.to_le_bytes());
}

/// Emit `syscall` (`0f 05`).
fn emit_syscall(code: &mut Vec<u8>) {
    code.extend_from_slice(&[0x0f, 0x05]);
}

/// Emit `exit_group(status_reg_rdi)` or `exit_group(imm)`.
fn emit_exit_imm(code: &mut Vec<u8>, status: u64) {
    emit_mov_imm64(code, 0, 231); // rax = SYS_exit_group
    emit_mov_imm64(code, 7, status); // rdi = status
    emit_syscall(code);
}

/// Emit `mov rdi, rax; mov rax, 231; syscall` (exits with low 8 bits of previous syscall return).
fn emit_exit_from_rax(code: &mut Vec<u8>) {
    code.extend_from_slice(&[0x48, 0x89, 0xc7]); // mov rdi, rax
    emit_mov_imm64(code, 0, 231); // SYS_exit_group
    emit_syscall(code);
}

struct TarEntry<'a> {
    name: &'a str,
    typeflag: u8,
    data: &'a [u8],
    linkname: &'a str,
    mode: u32,
}

/// Construct a deterministic POSIX USTAR tar archive without external tools (supports crafting
/// arbitrary malicious paths like `../escape`, absolute paths, and symlink escapes).
fn make_ustar(entries: &[TarEntry<'_>]) -> Vec<u8> {
    let mut out = Vec::new();
    for entry in entries {
        let mut hdr = [0u8; 512];
        let name_b = entry.name.as_bytes();
        hdr[..name_b.len().min(100)].copy_from_slice(&name_b[..name_b.len().min(100)]);
        let mode_s = format!("{:07o}\0", entry.mode);
        hdr[100..108].copy_from_slice(mode_s.as_bytes());
        hdr[108..116].copy_from_slice(b"0000000\0");
        hdr[116..124].copy_from_slice(b"0000000\0");
        let size = if entry.typeflag == b'0' {
            entry.data.len()
        } else {
            0
        };
        let size_s = format!("{size:011o}\0");
        hdr[124..136].copy_from_slice(size_s.as_bytes());
        hdr[136..148].copy_from_slice(b"00000000000\0");
        hdr[148..156].fill(b' ');
        hdr[156] = entry.typeflag;
        let link_b = entry.linkname.as_bytes();
        hdr[157..157 + link_b.len().min(100)].copy_from_slice(&link_b[..link_b.len().min(100)]);
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263..265].copy_from_slice(b"00");
        let cksum: u32 = hdr.iter().map(|&b| u32::from(b)).sum();
        let ck_s = format!("{cksum:06o}\0 ");
        hdr[148..156].copy_from_slice(ck_s.as_bytes());
        out.extend_from_slice(&hdr);
        if entry.typeflag == b'0' && !entry.data.is_empty() {
            out.extend_from_slice(entry.data);
            let rem = entry.data.len() % 512;
            if rem != 0 {
                out.resize(out.len() + (512 - rem), 0);
            }
        }
    }
    out.resize(out.len() + 1024, 0);
    out
}

#[derive(Debug, Deserialize)]
struct RunJsonView {
    exit: String,
    exit_code: Option<i32>,
    stdout: String,
    #[serde(default)]
    syscalls: Vec<SyscallTraceView>,
    #[serde(default)]
    mock_net_events: Vec<MockNetEvent>,
    #[serde(default)]
    lua: Option<LuaReportView>,
}

#[derive(Debug, Deserialize)]
struct SyscallTraceView {
    name: String,
    ret: i64,
    overridden: bool,
}

#[derive(Debug, Deserialize)]
struct LuaReportView {
    execution_mode: String,
    #[serde(default)]
    output: String,
}

#[test]
fn safe_run_blocks_host_etc_passwd_and_host_writes_and_dangerous_flags() {
    let dir = tmp_dir("host_iso");

    // 1. Untrusted ELF attempts `openat(AT_FDCWD, "/etc/passwd", O_RDONLY)`.
    // If open succeeds (rax >= 0), exits 42; if blocked (rax < 0), exits 0.
    let mut open_code = Vec::new();
    emit_mov_imm64(&mut open_code, 0, 257); // SYS_openat
    emit_mov_imm64(&mut open_code, 7, (-100i64) as u64); // AT_FDCWD
    emit_mov_imm64(&mut open_code, 6, DATA_VA); // "/etc/passwd"
    emit_mov_imm64(&mut open_code, 2, 0); // O_RDONLY
    emit_mov_imm64(&mut open_code, 10, 0); // mode
    emit_syscall(&mut open_code);
    // test rax, rax; js blocked
    open_code.extend_from_slice(&[0x48, 0x85, 0xc0, 0x78, 22]);
    emit_exit_imm(&mut open_code, 42);
    emit_exit_imm(&mut open_code, 0);
    let open_elf = dir.join("read_passwd.elf");
    fs::write(&open_elf, make_x64_elf(&open_code, b"/etc/passwd\0")).expect("write elf");
    let open_s = open_elf.to_str().expect("utf8");

    let (code, out, err) = run_cli(&["run", "--secure", "--json", open_s]);
    assert_eq!(code, EXIT_OK, "out={out} err={err}");
    let parsed: RunJsonView = serde_json::from_str(&out).expect("json");
    assert_eq!(parsed.exit_code, Some(0), "host /etc/passwd was opened!");

    // 2. Untrusted ELF attempts to create & write a host path `/tmp/gndli_escape_probe.txt`.
    let escape_path = dir.join("escape_probe.txt");
    let escape_str = format!("{}\0", escape_path.display());
    let mut write_code = Vec::new();
    emit_mov_imm64(&mut write_code, 0, 257); // SYS_openat
    emit_mov_imm64(&mut write_code, 7, (-100i64) as u64); // AT_FDCWD
    emit_mov_imm64(&mut write_code, 6, DATA_VA);
    emit_mov_imm64(&mut write_code, 2, 0x41); // O_WRONLY | O_CREAT
    emit_mov_imm64(&mut write_code, 10, 0o644);
    emit_syscall(&mut write_code);
    // test rax, rax; js blocked
    let js_pos = write_code.len();
    write_code.extend_from_slice(&[0x48, 0x85, 0xc0, 0x78, 0]);
    write_code.extend_from_slice(&[0x48, 0x89, 0xc7]); // mov rdi, rax (fd)
    emit_mov_imm64(&mut write_code, 0, 1); // SYS_write
    emit_mov_imm64(&mut write_code, 6, DATA_VA + 0x100);
    emit_mov_imm64(&mut write_code, 2, 5);
    emit_syscall(&mut write_code);
    let skip_len = write_code.len() - (js_pos + 5);
    write_code[js_pos + 4] = skip_len as u8;
    emit_exit_imm(&mut write_code, 0);
    let mut write_data = vec![0u8; 0x110];
    write_data[..escape_str.len()].copy_from_slice(escape_str.as_bytes());
    write_data[0x100..0x105].copy_from_slice(b"PWNED");
    let write_elf = dir.join("write_host.elf");
    fs::write(&write_elf, make_x64_elf(&write_code, &write_data)).expect("write elf");
    let write_s = write_elf.to_str().expect("utf8");

    let (code, _out, err) = run_cli(&["run", "--secure", write_s]);
    assert_eq!(code, EXIT_OK, "err={err}");
    assert!(
        !escape_path.exists(),
        "untrusted guest created host file `{}`!",
        escape_path.display()
    );

    // 3. Dangerous flags are strictly rejected under `--secure`.
    let dir_s = dir.to_str().expect("utf8");
    let drcov_p = dir.join("out.drcov");
    let drcov_s = drcov_p.to_str().expect("utf8");
    for bad in [
        vec!["run", "--secure", "--jit", open_s],
        vec!["run", "--secure", "--host-fs", open_s],
        vec!["run", "--secure", "--sysroot", dir_s, open_s],
        vec!["run", "--secure", "--rw-sysroot", dir_s, open_s],
        vec!["run", "--secure", "--net", "host", open_s],
        vec!["run", "--secure", "--drcov", drcov_s, open_s],
        vec![
            "run",
            "--secure",
            "--lua-script",
            "local x = 1",
            "--lua-dir",
            dir_s,
            open_s,
        ],
    ] {
        let (c, _o, e) = run_cli(&bad);
        assert_eq!(c, EXIT_RUNTIME, "bad={bad:?} err={e}");
        assert!(
            e.contains("sandbox violation"),
            "expected sandbox violation for {bad:?}, got: {e}"
        );
    }

    let _rm = fs::remove_dir_all(&dir);
}
#[test]
fn safe_run_rootfs_in_memory_cow_and_malicious_tar_rejection() {
    let dir = tmp_dir("rootfs");

    // Build an ELF living inside `--rootfs` at `/bin/app` that reads `/data/msg.txt` and prints it.
    let mut code = Vec::new();
    emit_mov_imm64(&mut code, 0, 257); // SYS_openat
    emit_mov_imm64(&mut code, 7, (-100i64) as u64); // AT_FDCWD
    emit_mov_imm64(&mut code, 6, DATA_VA); // "/data/msg.txt"
    emit_mov_imm64(&mut code, 2, 0); // O_RDONLY
    emit_mov_imm64(&mut code, 10, 0);
    emit_syscall(&mut code);
    // mov rdi, rax; read(fd, BUF_VA, 32)
    code.extend_from_slice(&[0x48, 0x89, 0xc7]);
    emit_mov_imm64(&mut code, 0, 0); // SYS_read
    emit_mov_imm64(&mut code, 6, BUF_VA);
    emit_mov_imm64(&mut code, 2, 32);
    emit_syscall(&mut code);
    // mov rdx, rax; write(1, BUF_VA, n)
    code.extend_from_slice(&[0x48, 0x89, 0xc2]);
    emit_mov_imm64(&mut code, 0, 1); // SYS_write
    emit_mov_imm64(&mut code, 7, 1); // stdout
    emit_mov_imm64(&mut code, 6, BUF_VA);
    emit_syscall(&mut code);
    emit_exit_imm(&mut code, 0);
    let app_elf = make_x64_elf(&code, b"/data/msg.txt\0");

    let good_tar_bytes = make_ustar(&[
        TarEntry {
            name: "bin/app",
            typeflag: b'0',
            data: &app_elf,
            linkname: "",
            mode: 0o755,
        },
        TarEntry {
            name: "data/msg.txt",
            typeflag: b'0',
            data: b"HELLO_COW_VFS\n",
            linkname: "",
            mode: 0o644,
        },
    ]);
    let good_tar = dir.join("rootfs.tar");
    fs::write(&good_tar, &good_tar_bytes).expect("write tar");
    let good_tar_s = good_tar.to_str().expect("utf8");

    let (c, out, err) = run_cli(&[
        "run", "--secure", "--rootfs", good_tar_s, "--json", "/bin/app",
    ]);
    assert_eq!(c, EXIT_OK, "out={out} err={err}");
    let parsed: RunJsonView = serde_json::from_str(&out).expect("json");
    assert_eq!(parsed.exit_code, Some(0));
    assert_eq!(parsed.stdout, "HELLO_COW_VFS\n");

    // Malicious tarballs: tar-slip `..`, absolute path, symlink escape, and tar bomb > 1 MiB.
    let slip_tar = dir.join("slip.tar");
    fs::write(
        &slip_tar,
        make_ustar(&[TarEntry {
            name: "../escape.txt",
            typeflag: b'0',
            data: b"nope",
            linkname: "",
            mode: 0o644,
        }]),
    )
    .expect("slip");

    let abs_tar = dir.join("abs.tar");
    fs::write(
        &abs_tar,
        make_ustar(&[TarEntry {
            name: "/etc/evil",
            typeflag: b'0',
            data: b"nope",
            linkname: "",
            mode: 0o644,
        }]),
    )
    .expect("abs");

    let sym_tar = dir.join("sym.tar");
    fs::write(
        &sym_tar,
        make_ustar(&[TarEntry {
            name: "data/leak",
            typeflag: b'2',
            data: &[],
            linkname: "../../../../etc/passwd",
            mode: 0o777,
        }]),
    )
    .expect("sym");

    let bomb_payload = vec![b'A'; 2 * 1024 * 1024]; // 2 MiB > --max-vfs-mb 1
    let bomb_tar = dir.join("bomb.tar");
    fs::write(
        &bomb_tar,
        make_ustar(&[TarEntry {
            name: "big.bin",
            typeflag: b'0',
            data: &bomb_payload,
            linkname: "",
            mode: 0o644,
        }]),
    )
    .expect("bomb");

    for (label, tar_path, extra) in [
        ("tar-slip", &slip_tar, vec![]),
        ("abs-path", &abs_tar, vec![]),
        ("symlink-escape", &sym_tar, vec![]),
        ("tar-bomb", &bomb_tar, vec!["--max-vfs-mb", "1"]),
    ] {
        let mut argv = vec!["run", "--secure", "--rootfs", tar_path.to_str().unwrap()];
        argv.extend(extra);
        argv.push("/bin/app");
        let (rc, _o, e) = run_cli(&argv);
        assert_eq!(rc, EXIT_RUNTIME, "{label} should fail closed; err={e}");
        assert!(
            e.contains("--rootfs") && e.contains("rejected"),
            "{label}: unexpected err={e}"
        );
    }

    let _rm = fs::remove_dir_all(&dir);
}
#[test]
fn safe_run_network_confinement_and_mock_net_lua_hook() {
    let dir = tmp_dir("net");

    // ELF: fd = socket(AF_INET=2, SOCK_STREAM=1, 0);
    // if fd < 0 -> exit(10);
    // connect(fd, 127.0.0.1:8080);
    // n = recvfrom(fd, BUF_VA, 32, 0, 0, 0);
    // write(1, BUF_VA, n); exit(0).
    let mut code = Vec::new();
    emit_mov_imm64(&mut code, 0, 41); // SYS_socket
    emit_mov_imm64(&mut code, 7, 2); // AF_INET
    emit_mov_imm64(&mut code, 6, 1); // SOCK_STREAM
    emit_mov_imm64(&mut code, 2, 0);
    emit_syscall(&mut code);
    // test rax, rax; jns ok
    code.extend_from_slice(&[0x48, 0x85, 0xc0, 0x79, 22]);
    emit_exit_imm(&mut code, 10);
    // ok: mov r12, rax (save fd)
    code.extend_from_slice(&[0x49, 0x89, 0xc4]);
    // connect(r12, DATA_VA, 16)
    emit_mov_imm64(&mut code, 0, 42); // SYS_connect
    code.extend_from_slice(&[0x4c, 0x89, 0xe7]); // mov rdi, r12
    emit_mov_imm64(&mut code, 6, DATA_VA);
    emit_mov_imm64(&mut code, 2, 16);
    emit_syscall(&mut code);
    // recvfrom(r12, BUF_VA, 32, 0, 0, 0)
    emit_mov_imm64(&mut code, 0, 45); // SYS_recvfrom
    code.extend_from_slice(&[0x4c, 0x89, 0xe7]); // mov rdi, r12
    emit_mov_imm64(&mut code, 6, BUF_VA);
    emit_mov_imm64(&mut code, 2, 32);
    emit_mov_imm64(&mut code, 10, 0); // r10 = flags
    emit_mov_imm64(&mut code, 8, 0); // r8 = src_addr
    emit_mov_imm64(&mut code, 9, 0); // r9 = addrlen
    emit_syscall(&mut code);
    // if n > 0: write(1, BUF_VA, n)
    code.extend_from_slice(&[0x48, 0x85, 0xc0, 0x7e, 33]);
    code.extend_from_slice(&[0x48, 0x89, 0xc2]); // mov rdx, rax
    emit_mov_imm64(&mut code, 0, 1); // SYS_write
    emit_mov_imm64(&mut code, 7, 1);
    emit_mov_imm64(&mut code, 6, BUF_VA);
    emit_syscall(&mut code);
    emit_exit_imm(&mut code, 0);

    // sockaddr_in for 127.0.0.1:8080 (family=2 LE, port=8080 BE, ip=127.0.0.1)
    let mut sa = [0u8; 16];
    sa[0..2].copy_from_slice(&2u16.to_le_bytes());
    sa[2..4].copy_from_slice(&8080u16.to_be_bytes());
    sa[4..8].copy_from_slice(&[127, 0, 0, 1]);

    let net_elf = dir.join("net_client.elf");
    fs::write(&net_elf, make_x64_elf(&code, &sa)).expect("write net elf");
    let net_s = net_elf.to_str().expect("utf8");

    // 1. Default `--secure` (`--net none`): socket() fails with EACCES -> guest exits 10.
    let (c, out, err) = run_cli(&["run", "--secure", "--json", net_s]);
    assert_eq!(c, 10, "out={out} err={err}");
    let parsed: RunJsonView = serde_json::from_str(&out).expect("json");
    assert_eq!(parsed.exit_code, Some(10));

    // 2. `--secure --net mock` with sandboxed Lua `on_mock_net` injecting deterministic reply.
    let lua_src = r#"
function on_mock_net(ev)
  print("mock:" .. ev.op)
  if ev.op == "connect" then
    return { errno = 0 }
  end
  if ev.op == "recv" then
    return { inject_recv = "LUA_MOCK_C2_OK\n" }
  end
end
"#;
    let (c, out, err) = run_cli(&[
        "run",
        "--secure",
        "--net",
        "mock",
        "--lua-script",
        lua_src,
        "--json",
        net_s,
    ]);
    assert_eq!(c, EXIT_OK, "out={out} err={err}");
    let parsed: RunJsonView = serde_json::from_str(&out).expect("json");
    assert_eq!(parsed.exit_code, Some(0));
    assert_eq!(parsed.stdout, "LUA_MOCK_C2_OK\n");
    assert!(
        !parsed.mock_net_events.is_empty(),
        "expected recorded mock_net_events"
    );
    let lua_rep = parsed.lua.expect("lua report");
    assert_eq!(lua_rep.execution_mode, "Interpreter");
    assert!(
        lua_rep.output.contains("mock:recv"),
        "out={}",
        lua_rep.output
    );

    let _rm = fs::remove_dir_all(&dir);
}
#[test]
fn safe_run_resource_dos_bombs_are_bounded() {
    let dir = tmp_dir("dos");

    // 1. Infinite loop (zero syscalls: `eb fe` = jmp -2).
    let spin_elf = dir.join("spin.elf");
    fs::write(&spin_elf, make_x64_elf(&[0xeb, 0xfe], &[])).expect("spin");
    let spin_s = spin_elf.to_str().expect("utf8");

    let (c, out, err) = run_cli(&["run", "--secure", "--max-steps", "500", "--json", spin_s]);
    assert_eq!(c, EXIT_RUNTIME, "out={out} err={err}");
    let parsed: RunJsonView = serde_json::from_str(&out).expect("json");
    assert!(
        parsed.exit.to_ascii_lowercase().contains("step"),
        "expected step limit, got {}",
        parsed.exit
    );

    let (c, out, err) = run_cli(&["run", "--secure", "--timeout-ms", "120", "--json", spin_s]);
    assert_eq!(c, EXIT_RUNTIME, "out={out} err={err}");
    let parsed: RunJsonView = serde_json::from_str(&out).expect("json");
    assert!(
        parsed.exit.to_ascii_lowercase().contains("timeout"),
        "expected timeout, got {}",
        parsed.exit
    );

    // 2. OOM bomb via mmap(NULL, 64 MiB, RW, PRIVATE|ANON, -1, 0) under `--max-ram-mb 8`.
    let mut oom_code = Vec::new();
    emit_mov_imm64(&mut oom_code, 0, 9); // SYS_mmap
    emit_mov_imm64(&mut oom_code, 7, 0); // addr = NULL
    emit_mov_imm64(&mut oom_code, 6, 64 * 1024 * 1024); // 64 MiB
    emit_mov_imm64(&mut oom_code, 2, 3); // PROT_READ | PROT_WRITE
    emit_mov_imm64(&mut oom_code, 10, 0x22); // MAP_PRIVATE | MAP_ANONYMOUS
    emit_mov_imm64(&mut oom_code, 8, u64::MAX); // fd = -1
    emit_mov_imm64(&mut oom_code, 9, 0); // offset
    emit_syscall(&mut oom_code);
    // If mmap returned negative errno (ENOMEM = -12), exit 0; else exit 77.
    oom_code.extend_from_slice(&[0x48, 0x85, 0xc0, 0x78, 22]);
    emit_exit_imm(&mut oom_code, 77);
    emit_exit_imm(&mut oom_code, 0);
    let oom_elf = dir.join("oom.elf");
    fs::write(&oom_elf, make_x64_elf(&oom_code, &[])).expect("oom");
    let oom_s = oom_elf.to_str().expect("utf8");

    let (c, out, err) = run_cli(&["run", "--secure", "--max-ram-mb", "8", "--json", oom_s]);
    assert_eq!(c, EXIT_OK, "out={out} err={err}");
    let parsed: RunJsonView = serde_json::from_str(&out).expect("json");
    assert_eq!(parsed.exit_code, Some(0), "OOM mmap should return ENOMEM!");

    // 3. Fork bomb (`fork` syscall 57 repeated 10 times) under `--max-procs 2`.
    let mut fork_code = Vec::new();
    emit_mov_imm64(&mut fork_code, 12, 10); // r12 = counter
    let loop_start = fork_code.len();
    emit_mov_imm64(&mut fork_code, 0, 57); // SYS_fork
    emit_syscall(&mut fork_code);
    // If child (rax == 0), exit immediately; if error (rax < 0), exit 0 (limit hit!).
    let jle_pos = fork_code.len();
    fork_code.extend_from_slice(&[0x48, 0x85, 0xc0, 0x7e, 0]);
    // dec r12; jnz loop_start
    fork_code.extend_from_slice(&[0x49, 0xff, 0xcc]);
    let rel = (loop_start as isize - (fork_code.len() as isize + 2)) as i8;
    fork_code.extend_from_slice(&[0x75, rel as u8]);
    emit_exit_imm(&mut fork_code, 88);
    let skip_fork = fork_code.len() - (jle_pos + 5);
    fork_code[jle_pos + 4] = skip_fork as u8;
    emit_exit_imm(&mut fork_code, 0);
    let fork_elf = dir.join("forkbomb.elf");
    fs::write(&fork_elf, make_x64_elf(&fork_code, &[])).expect("fork");
    let fork_s = fork_elf.to_str().expect("utf8");

    let (c, out, err) = run_cli(&["run", "--secure", "--max-procs", "2", "--json", fork_s]);
    assert_eq!(c, EXIT_OK, "out={out} err={err}");
    let parsed: RunJsonView = serde_json::from_str(&out).expect("json");
    assert_eq!(parsed.exit_code, Some(0), "fork bomb should hit max_procs!");

    // 4. FD exhaustion (`dup(1)` syscall 32 repeated 32 times) under `--max-fds 6`.
    let mut fd_code = Vec::new();
    emit_mov_imm64(&mut fd_code, 12, 32);
    let fd_loop = fd_code.len();
    emit_mov_imm64(&mut fd_code, 0, 32); // SYS_dup
    emit_mov_imm64(&mut fd_code, 7, 1); // fd 1
    emit_syscall(&mut fd_code);
    let fd_js_pos = fd_code.len();
    fd_code.extend_from_slice(&[0x48, 0x85, 0xc0, 0x78, 0]);
    fd_code.extend_from_slice(&[0x49, 0xff, 0xcc]);
    let rel = (fd_loop as isize - (fd_code.len() as isize + 2)) as i8;
    fd_code.extend_from_slice(&[0x75, rel as u8]);
    emit_exit_imm(&mut fd_code, 99);
    let skip_fd = fd_code.len() - (fd_js_pos + 5);
    fd_code[fd_js_pos + 4] = skip_fd as u8;
    emit_exit_imm(&mut fd_code, 0);
    let fd_elf = dir.join("fd_bomb.elf");
    fs::write(&fd_elf, make_x64_elf(&fd_code, &[])).expect("fd");
    let fd_s = fd_elf.to_str().expect("utf8");

    let (c, out, err) = run_cli(&["run", "--secure", "--max-fds", "6", "--json", fd_s]);
    assert_eq!(c, EXIT_OK, "out={out} err={err}");
    let parsed: RunJsonView = serde_json::from_str(&out).expect("json");
    assert_eq!(
        parsed.exit_code,
        Some(0),
        "FD exhaustion should return EMFILE!"
    );

    // 5. Stdout flood capped by `--max-output-bytes 64`.
    let mut flood_code = Vec::new();
    emit_mov_imm64(&mut flood_code, 0, 1); // SYS_write
    emit_mov_imm64(&mut flood_code, 7, 1);
    emit_mov_imm64(&mut flood_code, 6, DATA_VA);
    emit_mov_imm64(&mut flood_code, 2, 256);
    emit_syscall(&mut flood_code);
    emit_exit_imm(&mut flood_code, 0);
    let flood_elf = dir.join("flood.elf");
    fs::write(&flood_elf, make_x64_elf(&flood_code, &[b'X'; 256])).expect("flood");
    let flood_s = flood_elf.to_str().expect("utf8");

    let (c, out, err) = run_cli(&[
        "run",
        "--secure",
        "--max-output-bytes",
        "64",
        "--json",
        flood_s,
    ]);
    assert_eq!(c, EXIT_RUNTIME, "out={out} err={err}");
    let parsed: RunJsonView = serde_json::from_str(&out).expect("json");
    assert!(
        parsed.exit.to_ascii_lowercase().contains("output limit"),
        "expected output limit trap, got {}",
        parsed.exit
    );
    assert!(
        parsed.stdout.len() <= 64,
        "stdout len {} exceeded cap 64",
        parsed.stdout.len()
    );

    let _rm = fs::remove_dir_all(&dir);
}
#[test]
fn safe_run_lua_hooks_and_sandbox_escape_rejection() {
    let dir = tmp_dir("lua");

    // ELF that writes a byte to DATA_VA, calls `getuid` (102), and exits with low 8 bits of uid.
    let mut code = Vec::new();
    // mov byte ptr [DATA_VA], 0x55
    emit_mov_imm64(&mut code, 3, DATA_VA); // rbx = DATA_VA
    code.extend_from_slice(&[0xc6, 0x03, 0x55]); // mov byte ptr [rbx], 0x55
    emit_mov_imm64(&mut code, 0, 102); // SYS_getuid
    emit_syscall(&mut code);
    emit_exit_from_rax(&mut code);
    let elf = dir.join("getuid.elf");
    fs::write(&elf, make_x64_elf(&code, &[0u8; 16])).expect("write elf");
    let elf_s = elf.to_str().expect("utf8");

    let hook_file = dir.join("hook.lua");
    fs::write(
        &hook_file,
        r#"
local writes = 0
local blocks = 0
function on_mem_write(addr, size)
  if addr == 0x402000 then
    writes = writes + 1
  end
end
function on_block(emu, addr)
  blocks = blocks + 1
end
function on_syscall(emu, ev)
  if ev.name == "getuid" then
    local f = io.open("/mem_log.txt", "w")
    if f then f:write("hooked") f:close() end
    print("uid_hooked writes=" .. tostring(writes) .. " blocks=" .. tostring(blocks))
    return { return_val = 42 }
  end
end
"#,
    )
    .expect("write hook.lua");
    let hook_s = hook_file.to_str().expect("utf8");

    let (c, out, err) = run_cli(&[
        "run",
        "--secure",
        "--lua",
        hook_s,
        "--lua-memfs",
        "--dump-syscalls",
        "--json",
        elf_s,
    ]);
    assert_eq!(c, 42, "out={out} err={err}");
    let parsed: RunJsonView = serde_json::from_str(&out).expect("json");
    assert_eq!(parsed.exit_code, Some(42));
    assert!(
        parsed
            .syscalls
            .iter()
            .any(|s| s.name == "getuid" && s.ret == 42 && s.overridden),
        "syscalls={:?}",
        parsed.syscalls
    );
    let lua_rep = parsed.lua.expect("lua report");
    assert_eq!(lua_rep.execution_mode, "Interpreter");
    assert!(
        lua_rep.output.contains("uid_hooked writes=1") && lua_rep.output.contains("blocks="),
        "lua_out={}",
        lua_rep.output
    );

    // Malicious Lua escape scripts + runaway loop inside callback must all fail closed.
    for escape_src in [
        "os.execute('id')",
        "io.open('/etc/passwd', 'r')",
        "package.loadlib('/lib/libc.so.6', 'system')",
        "debug.getinfo(1)",
        "boajit.compile('x')",
        "boajit['compile']('x')",
        "function on_syscall(emu, ev) while true do end end",
    ] {
        let (rc, _o, e) = run_cli(&[
            "run",
            "--secure",
            "--lua-script",
            escape_src,
            "--lua-fuel",
            "5000",
            "--json",
            elf_s,
        ]);
        assert_eq!(
            rc, EXIT_RUNTIME,
            "Lua escape `{escape_src}` should fail closed; err={e}"
        );
    }

    let _rm = fs::remove_dir_all(&dir);
}
#[test]
fn safe_sys_hardening_and_combined_lua_sanitizers_ttd() {
    let dir = tmp_dir("sys");
    let dir_s = dir.to_str().expect("utf8");

    // 1. Dangerous full-system flags fail closed under `--secure`.
    for bad in [
        vec!["sys", "--secure", "riscv64_virt", "--tap", "tap0"],
        vec!["sys", "--secure", "riscv64_virt", "--slirp"],
        vec!["sys", "--secure", "riscv64_virt", "--share-9p", dir_s],
        vec!["sys", "--secure", "riscv64_virt", "--jit"],
        vec!["sys", "--secure", "riscv64_virt", "--plugin", "/tmp/p.so"],
        vec!["sys", "--secure", "riscv64_virt", "--gdb", "127.0.0.1:0"],
        vec![
            "sys",
            "--secure",
            "riscv64_virt",
            "--workbench-ws",
            "127.0.0.1:0",
        ],
        vec!["sys", "--secure", "riscv64_virt", "--max-ram-mb", "512"],
    ] {
        let (c, _o, e) = run_cli(&bad);
        assert_eq!(c, EXIT_RUNTIME, "bad={bad:?} err={e}");
        assert!(
            e.contains("sandbox violation"),
            "expected sandbox violation for {bad:?}, got: {e}"
        );
    }

    // 2. `--gdb` + `--record-ttd=false` remains a usage error.
    let (c, _o, _e) = run_cli(&[
        "sys",
        "riscv64_virt",
        "--gdb",
        "127.0.0.1:0",
        "--record-ttd=false",
    ]);
    assert_eq!(c, EXIT_USAGE);

    // 3. Safe full-system boot combining `--max-steps`, `--timeout-ms`, `--max-ram-mb`,
    //    `--kasan`, `--record-ttd`, and sandboxed inline `--lua-script` + `--lua-memfs`.
    // Minimal RISC-V64 loop/ebreak image (`0x00100073` = ebreak).
    let fw = dir.join("fw.bin");
    fs::write(&fw, 0x0010_0073u32.to_le_bytes()).expect("fw");
    let fw_s = fw.to_str().expect("utf8");
    let (c, out, err) = run_cli(&[
        "sys",
        "--secure",
        "riscv64_virt",
        "--image",
        fw_s,
        "--quanta",
        "2",
        "--max-steps",
        "1000",
        "--timeout-ms",
        "5000",
        "--max-ram-mb",
        "16",
        "--kasan",
        "--record-ttd",
        "--lua-script",
        "print('sys_safe_lua_ok')",
        "--lua-memfs",
        "--json",
    ]);
    assert_eq!(c, EXIT_OK, "out={out} err={err}");
    assert!(out.contains("sys_safe_lua_ok"), "out={out}");
    assert!(out.contains("\"ttd_checkpoints\""), "out={out}");
    assert!(out.contains("\"sanitizers\""), "out={out}");

    let _rm = fs::remove_dir_all(&dir);
}
#[cfg(target_os = "linux")]
fn locate_target_profile_dir() -> Option<PathBuf> {
    let Ok(cur) = std::env::current_exe() else {
        return None;
    };
    for anc in cur.ancestors().skip(1) {
        if (anc.join("deps").is_dir() || anc.join("build").is_dir()) && anc.join("gndli").is_file()
        {
            return Some(anc.to_path_buf());
        }
    }
    None
}

#[test]
fn safe_os_launcher_plan_and_live_untrusted_run_with_lua() {
    let dir = tmp_dir("os_live");

    // Build an ELF inside rootfs tar calling `getuid` and exiting with its return code.
    let mut code = Vec::new();
    emit_mov_imm64(&mut code, 0, 102); // SYS_getuid
    emit_syscall(&mut code);
    emit_exit_from_rax(&mut code);
    let elf_bytes = make_x64_elf(&code, &[]);

    let tar_path = dir.join("app.tar");
    fs::write(
        &tar_path,
        make_ustar(&[TarEntry {
            name: "bin/app",
            typeflag: b'0',
            data: &elf_bytes,
            linkname: "",
            mode: 0o755,
        }]),
    )
    .expect("tar");
    let hook_path = dir.join("hook.lua");
    fs::write(
        &hook_path,
        "function on_syscall(emu, ev) if ev.name == 'getuid' then print('os_sandbox_hooked') return { return_val = 21 } end end\n",
    )
    .expect("hook");

    // 1. Verify `build_launcher_plan` mounts ONLY `--rootfs` + `--lua` read-only, forwards
    //    OS resource limits, and passes `/bin/app` untouched as an in-rootfs guest path.
    let argv = vec![
        "--secure-os".to_string(),
        "run".to_string(),
        "--rootfs".to_string(),
        tar_path.to_string_lossy().into_owned(),
        "--lua".to_string(),
        hook_path.to_string_lossy().into_owned(),
        "--net".to_string(),
        "mock".to_string(),
        "--max-ram-mb".to_string(),
        "64".to_string(),
        "--timeout-ms".to_string(),
        "5000".to_string(),
        "--json".to_string(),
        "/bin/app".to_string(),
    ];
    let parsed = parse_args(&argv).expect("parse_args");
    let self_exe = std::env::current_exe().expect("current_exe");
    let plan = build_launcher_plan(&self_exe, &argv, &parsed).expect("launcher plan");
    assert!(plan.binds.iter().any(|b| b.read_only && b.host == tar_path));
    assert!(
        plan.binds
            .iter()
            .any(|b| b.read_only && b.host == hook_path)
    );
    assert!(plan.binds.iter().all(|b| b.read_only));
    assert!(plan.launcher_args.iter().any(|a| a == "--no-net"));
    assert!(plan.launcher_args.iter().any(|a| a == "--no-rwx"));
    assert!(plan.launcher_args.iter().any(|a| a == "--max-as-mb"));
    assert!(plan.launcher_args.iter().any(|a| a == "--max-cpu-secs"));
    assert!(plan.launcher_args.iter().any(|a| a == "--max-nofile"));
    assert_eq!(
        plan.launcher_args.last().map(String::as_str),
        Some("/bin/app")
    );

    // 2. Live `--secure-os` execution via the real `gndli` binary when built alongside tests.
    #[cfg(target_os = "linux")]
    if let Some(profile_dir) = locate_target_profile_dir() {
        let gndli_bin = profile_dir.join("gndli");
        let has_backend = find_bwrap().is_some()
            || find_sandbox_launcher(&gndli_bin).is_some()
            || profile_dir.join(SANDBOX_LAUNCHER_BIN).is_file();
        if has_backend {
            let output = Command::new(&gndli_bin)
                .args(&argv)
                .output()
                .expect("run live gndli --secure-os");
            let stdout_s = String::from_utf8_lossy(&output.stdout);
            let stderr_s = String::from_utf8_lossy(&output.stderr);
            assert_eq!(
                output.status.code(),
                Some(21),
                "live --secure-os run failed: stdout={stdout_s} stderr={stderr_s}"
            );
            let view: RunJsonView = serde_json::from_str(&stdout_s).expect("json");
            assert_eq!(view.exit_code, Some(21));
            let lua_rep = view.lua.expect("lua report");
            assert!(
                lua_rep.output.contains("os_sandbox_hooked"),
                "lua_out={}",
                lua_rep.output
            );
        }
    }

    let _rm = fs::remove_dir_all(&dir);
}

#[test]
fn safe_regressions_sys_quanta0_os_flag_shebang_and_lua_bytecode() {
    let dir = tmp_dir("audit_regs");

    // 1. `gndli sys --secure --quanta 0` MUST still honor `--max-steps` and `--timeout-ms`.
    let spin_rv = dir.join("spin_rv.bin");
    // RISC-V `j 0` (0x0000_006f) infinite loop.
    fs::write(&spin_rv, 0x0000_006f_u32.to_le_bytes()).expect("spin_rv");

    let (code_step, out_step, err_step) = run_cli(&[
        "--secure",
        "sys",
        "riscv64_virt",
        "--image",
        &spin_rv.to_string_lossy(),
        "--quanta",
        "0",
        "--max-steps",
        "500",
        "--timeout-ms",
        "5000",
        "--json",
    ]);
    assert_eq!(code_step, 0, "sys quanta=0 max-steps failed: {err_step}");
    assert!(
        out_step.contains("StepLimit("),
        "expected StepLimit in quanta=0 sys output: {out_step}"
    );

    let (code_to, out_to, err_to) = run_cli(&[
        "--secure",
        "sys",
        "riscv64_virt",
        "--image",
        &spin_rv.to_string_lossy(),
        "--quanta",
        "0",
        "--max-steps",
        "100000000",
        "--timeout-ms",
        "80",
        "--json",
    ]);
    assert_eq!(code_to, 0, "sys quanta=0 timeout failed: {err_to}");
    assert!(
        out_to.contains("Timeout("),
        "expected Timeout in quanta=0 sys output: {out_to}"
    );

    // 2. `--secure-os run --os linux <elf>` treats `linux` as the `--os` value, NOT the binary.
    let mut uid_code = Vec::new();
    emit_mov_imm64(&mut uid_code, 0, 102);
    emit_syscall(&mut uid_code);
    emit_exit_from_rax(&mut uid_code);
    let uid_elf = make_x64_elf(&uid_code, &[]);
    let uid_path = dir.join("uid.elf");
    fs::write(&uid_path, &uid_elf).expect("uid_elf");

    let os_argv = vec![
        "--secure-os".to_string(),
        "run".to_string(),
        "--os".to_string(),
        "linux".to_string(),
        "--json".to_string(),
        uid_path.to_string_lossy().into_owned(),
    ];
    let parsed_os = parse_args(&os_argv).expect("parse --secure-os run --os linux");
    let self_exe = std::env::current_exe().expect("current_exe");
    let plan_os = build_launcher_plan(&self_exe, &os_argv, &parsed_os)
        .expect("build_launcher_plan must accept --os linux");
    assert!(
        plan_os
            .binds
            .iter()
            .any(|b| b.read_only && b.host == uid_path),
        "expected uid.elf mounted read-only, got {:?}",
        plan_os.binds
    );

    // 3. `#!` shebang entry scripts work inside `gndli run --secure --rootfs`.
    let mut interp_code = Vec::new();
    emit_exit_imm(&mut interp_code, 37);
    let interp_elf = make_x64_elf(&interp_code, &[]);
    let shebang_tar = dir.join("shebang.tar");
    fs::write(
        &shebang_tar,
        make_ustar(&[
            TarEntry {
                name: "bin/interp",
                typeflag: b'0',
                data: &interp_elf,
                linkname: "",
                mode: 0o755,
            },
            TarEntry {
                name: "app/run.sh",
                typeflag: b'0',
                data: b"#!/bin/interp\necho hi\n",
                linkname: "",
                mode: 0o755,
            },
        ]),
    )
    .expect("shebang tar");
    let (sb_code, sb_out, sb_err) = run_cli(&[
        "--secure",
        "run",
        "--rootfs",
        &shebang_tar.to_string_lossy(),
        "--json",
        "/app/run.sh",
    ]);
    assert_eq!(sb_code, 37, "shebang run failed: out={sb_out} err={sb_err}");
    let sb_view: RunJsonView = serde_json::from_str(&sb_out).expect("shebang json");
    assert_eq!(sb_view.exit_code, Some(37));

    // 4. `LoadedLuaScript::from_source` rejects binary Lua bytecode (no NUL byte) under `Secure`.
    let bytecode = "\u{feff}\x1bLuaQ".to_string();
    let res = gndli_agent::LoadedLuaScript::from_source(
        Some("bad.luac".to_string()),
        bytecode,
        10_000,
        gndli_agent::SandboxMode::Secure,
        false,
    );
    assert!(res.is_err(), "bytecode Lua must fail closed under Secure");
    let msg = res.err().map(|e| e.to_string()).unwrap_or_default();
    assert!(
        msg.to_ascii_lowercase().contains("bytecode")
            || msg.to_ascii_lowercase().contains("sandbox"),
        "expected bytecode sandbox rejection, got: {msg}"
    );

    let _rm = fs::remove_dir_all(&dir);
}

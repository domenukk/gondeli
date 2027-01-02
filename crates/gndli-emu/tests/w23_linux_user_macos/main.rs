// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave 23 tests for portable VM-less Linux-on-macOS user-mode emulation:
//! sockets (`Disabled`/`Mock`/`Host`), `poll`/`select`/`epoll`, `SyscallHook`/`MockNetEvent`,
//! TTY `ioctl`s, `eventfd`/`timerfd`/`signalfd`/`memfd`, writable `CowVfs` + OCI/rootfs tarballs,
//! confined RW sysroot, `MAP_SHARED` writeback, `#!` shebangs, cooperative `fork`+`pipe2`+`dup2`+
//! `execve`/`execveat`+`wait4`/`waitid`, and `UntrustedLimits` resource DoS caps.

#![forbid(unsafe_code)]

mod vfs_proc_limits;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use flate2::Compression;
use flate2::write::GzEncoder;
use gndli_core::{Address, AddressSpaceId, ArchId, Endianness};
use gndli_emu::{
    CowVfs, CpuState, EmuExit, HostFsMode, HostFsPolicy, LinuxNetMode, LinuxUserConfig,
    LinuxUserConfigError, LinuxUserEnv, MockNetAction, MockNetEvent, MockSockAddr, PagePerm,
    SoftMmu, SyscallEvent, SyscallHandler, SyscallHook, SyscallHookAction, SyscallKind,
    UntrustedLimits,
};
use gndli_sleigh::{ContextState, IsaInfo, RegisterDef, RegisterMap};

const RAM: AddressSpaceId = AddressSpaceId(0);
const REG_SPACE: AddressSpaceId = AddressSpaceId(2);
const BUF_A: u64 = 0x20_0000;
const BUF_B: u64 = 0x21_0000;
const BUF_C: u64 = 0x22_0000;
const BUF_D: u64 = 0x23_0000;

const EPERM: i64 = -1;
const ENOENT: i64 = -2;
const EBADF: i64 = -9;
const ECHILD: i64 = -10;
const EAGAIN: i64 = -11;
const ENOMEM: i64 = -12;
const EACCES: i64 = -13;
const EEXIST: i64 = -17;
const EMFILE: i64 = -24;
const ENOTTY: i64 = -25;
const ENOSPC: i64 = -28;
const ECONNREFUSED: i64 = -111;

const AT_FDCWD: u64 = (-100i64) as u64;
const O_RDONLY: u64 = 0;
const O_WRONLY: u64 = 1;
const O_RDWR: u64 = 2;
const O_CREAT: u64 = 0x40;
const O_TRUNC: u64 = 0x200;
const O_APPEND: u64 = 0x400;
const O_CLOEXEC: u64 = 0x8_0000;
const PROT_RW: u64 = 3;
const MAP_SHARED: u64 = 1;
const MAP_PRIV_ANON: u64 = 0x22;
const AF_UNIX: u64 = 1;
const AF_INET: u64 = 2;
const AF_INET6: u64 = 10;
const SOCK_STREAM: u64 = 1;
const SOCK_DGRAM: u64 = 2;
const SOCK_NONBLOCK: u64 = 0x800;
const SOCK_CLOEXEC: u64 = 0x8_0000;
const SOL_SOCKET: u64 = 1;
const SO_REUSEADDR: u64 = 2;
const SO_TYPE: u64 = 3;
const SHUT_WR: u64 = 1;
const MSG_PEEK: u64 = 2;
const EPOLL_CTL_ADD: u64 = 1;
const EPOLL_CTL_DEL: u64 = 2;
const EPOLL_CTL_MOD: u64 = 3;
const EPOLLIN: u32 = 1;
const EPOLLOUT: u32 = 4;

// Syscall numbers (x86_64, asm-generic aarch64/riscv64, ARM32 EABI).
const X64_READ: u64 = 0;
const X64_WRITE: u64 = 1;
const X64_CLOSE: u64 = 3;
const X64_POLL: u64 = 7;
const X64_LSEEK: u64 = 8;
const X64_MMAP: u64 = 9;
const X64_MUNMAP: u64 = 11;
const X64_BRK: u64 = 12;
const X64_RT_SIGPROCMASK: u64 = 14;
const X64_IOCTL: u64 = 16;
const X64_SELECT: u64 = 23;
const X64_MSYNC: u64 = 26;
const X64_DUP2: u64 = 33;
const X64_GETPID: u64 = 39;
const X64_SOCKET: u64 = 41;
const X64_CONNECT: u64 = 42;
const X64_ACCEPT: u64 = 43;
const X64_SENDTO: u64 = 44;
const X64_RECVFROM: u64 = 45;
const X64_SENDMSG: u64 = 46;
const X64_RECVMSG: u64 = 47;
const X64_SHUTDOWN: u64 = 48;
const X64_BIND: u64 = 49;
const X64_LISTEN: u64 = 50;
const X64_GETSOCKNAME: u64 = 51;
const X64_GETPEERNAME: u64 = 52;
const X64_SOCKETPAIR: u64 = 53;
const X64_SETSOCKOPT: u64 = 54;
const X64_GETSOCKOPT: u64 = 55;
const X64_FORK: u64 = 57;
const X64_EXECVE: u64 = 59;
const X64_EXIT: u64 = 60;
const X64_WAIT4: u64 = 61;
const X64_KILL: u64 = 62;
const X64_FCNTL: u64 = 72;
const X64_TRUNCATE: u64 = 76;
const X64_FTRUNCATE: u64 = 77;
const X64_GETCWD: u64 = 79;
const X64_CHDIR: u64 = 80;
const X64_RENAME: u64 = 82;
const X64_MKDIR: u64 = 83;
const X64_RMDIR: u64 = 84;
const X64_UNLINK: u64 = 87;
const X64_SYMLINK: u64 = 88;
const X64_READLINK: u64 = 89;
const X64_CHMOD: u64 = 90;
const X64_EPOLL_WAIT: u64 = 232;
const X64_EPOLL_CTL: u64 = 233;
const X64_WAITID: u64 = 247;
const X64_OPENAT: u64 = 257;
const X64_NEWFSTATAT: u64 = 262;
const X64_UNLINKAT: u64 = 263;
const X64_UTIMENSAT: u64 = 280;
const X64_TIMERFD_CREATE: u64 = 283;
const X64_TIMERFD_SETTIME: u64 = 286;
const X64_TIMERFD_GETTIME: u64 = 287;
const X64_ACCEPT4: u64 = 288;
const X64_SIGNALFD4: u64 = 289;
const X64_EVENTFD2: u64 = 290;
const X64_EPOLL_CREATE1: u64 = 291;
const X64_DUP3: u64 = 292;
const X64_PIPE2: u64 = 293;
const X64_RENAMEAT2: u64 = 316;
const X64_MEMFD_CREATE: u64 = 319;
const X64_EXECVEAT: u64 = 322;

const GEN_EPOLL_CREATE1: u64 = 20;
const GEN_EPOLL_CTL: u64 = 21;
const GEN_EPOLL_PWAIT: u64 = 22;
const GEN_SOCKET: u64 = 198;
const GEN_SOCKETPAIR: u64 = 199;
const GEN_BIND: u64 = 200;
const GEN_LISTEN: u64 = 201;
const GEN_CONNECT: u64 = 203;
const GEN_GETSOCKNAME: u64 = 204;
const GEN_SENDTO: u64 = 206;
const GEN_RECVFROM: u64 = 207;
const GEN_ACCEPT4: u64 = 242;

const ARM_SOCKET: u64 = 281;
const ARM_SOCKETPAIR: u64 = 288;
const ARM_SEND: u64 = 289;
const ARM_RECV: u64 = 291;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("gndli-w23-{tag}-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&p).expect("create tempdir");
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let res = std::fs::remove_dir_all(&self.0);
        debug_assert!(res.is_ok() || !self.0.exists());
    }
}

fn mock_isa(arch: ArchId, reg_names: &[&str], addr_bits: u32) -> IsaInfo {
    let reg_sz = if addr_bits <= 32 { 4 } else { 8 };
    let defs: Vec<RegisterDef> = reg_names
        .iter()
        .enumerate()
        .map(|(i, &name)| RegisterDef {
            name: name.to_string(),
            offset: (i * 8) as u64,
            size: reg_sz,
        })
        .collect();
    IsaInfo {
        language_id: format!("mock:{arch}"),
        arch,
        endian: Endianness::Little,
        addr_bits,
        spaces: Vec::new(),
        default_space: RAM,
        const_space: AddressSpaceId(1),
        register_space: REG_SPACE,
        unique_space: AddressSpaceId(3),
        registers: RegisterMap::new(REG_SPACE, defs),
        context_fields: Vec::new(),
        user_ops: Vec::new(),
        program_counter: None,
        stack_pointer: None,
        default_context: ContextState::ZERO,
        noflow_mask: ContextState::ZERO,
        max_inst_len: 16,
        unique_base: 0,
        unique_mask: 0,
    }
}

fn x64_isa() -> IsaInfo {
    mock_isa(
        ArchId::X86_64,
        &["RAX", "RDI", "RSI", "RDX", "R10", "R8", "R9", "RSP", "RIP"],
        64,
    )
}

struct Harness {
    env: LinuxUserEnv,
    cpu: CpuState,
    mmu: SoftMmu,
    isa: IsaInfo,
    num_reg: &'static str,
    ret_reg: &'static str,
    arg_regs: [&'static str; 6],
    kind: SyscallKind,
}

impl Harness {
    fn for_arch(arch: ArchId, env: LinuxUserEnv) -> Self {
        let (isa, num_reg, ret_reg, arg_regs, kind) = match arch {
            ArchId::X86_64 => (
                x64_isa(),
                "RAX",
                "RAX",
                ["RDI", "RSI", "RDX", "R10", "R8", "R9"],
                SyscallKind::Syscall,
            ),
            ArchId::Aarch64 => (
                mock_isa(
                    ArchId::Aarch64,
                    &["x8", "x0", "x1", "x2", "x3", "x4", "x5", "sp", "pc"],
                    64,
                ),
                "x8",
                "x0",
                ["x0", "x1", "x2", "x3", "x4", "x5"],
                SyscallKind::Svc(0),
            ),
            ArchId::Riscv64 => (
                mock_isa(
                    ArchId::Riscv64,
                    &["a7", "a0", "a1", "a2", "a3", "a4", "a5", "sp", "pc"],
                    64,
                ),
                "a7",
                "a0",
                ["a0", "a1", "a2", "a3", "a4", "a5"],
                SyscallKind::Ecall,
            ),
            ArchId::Arm => (
                mock_isa(
                    ArchId::Arm,
                    &["r7", "r0", "r1", "r2", "r3", "r4", "r5", "sp", "pc"],
                    32,
                ),
                "r7",
                "r0",
                ["r0", "r1", "r2", "r3", "r4", "r5"],
                SyscallKind::ArmSwi(0),
            ),
            other => panic!("unsupported arch {other}"),
        };
        let mut mmu = SoftMmu::new();
        let perm = PagePerm::RW | PagePerm::INIT;
        mmu.map_range(Address::new(RAM, BUF_A), 0x8_0000, perm)
            .expect("map scratch");
        let mut cpu = CpuState::new(&isa);
        cpu.pc = Address::new(RAM, 0x1000);
        Self {
            env,
            cpu,
            mmu,
            isa,
            num_reg,
            ret_reg,
            arg_regs,
            kind,
        }
    }

    fn sys_res(&mut self, nr: u64, args: &[u64]) -> Result<Option<i32>, EmuExit> {
        self.cpu
            .set_reg(&self.isa, self.num_reg, u128::from(nr))
            .expect("num");
        for (i, reg) in self.arg_regs.iter().enumerate() {
            let v = args.get(i).copied().unwrap_or(0);
            self.cpu
                .set_reg(&self.isa, reg, u128::from(v))
                .expect("arg");
        }
        self.env.handle_syscall(
            &mut self.cpu,
            &mut self.mmu,
            &self.isa,
            Address::new(RAM, 0x1000),
            self.kind,
            None,
        )
    }

    fn sys(&mut self, nr: u64, args: &[u64]) -> i64 {
        assert_eq!(self.sys_res(nr, args).expect("syscall ok"), None);
        let raw = self.cpu.get_reg(&self.isa, self.ret_reg).expect("ret") as u64;
        if self.isa.addr_bits <= 32 {
            i64::from(raw as u32 as i32)
        } else {
            raw as i64
        }
    }

    fn put(&mut self, addr: u64, bytes: &[u8]) {
        self.mmu
            .write_bytes(Address::new(RAM, addr), bytes)
            .expect("put");
    }

    fn put_cstr(&mut self, addr: u64, s: &str) {
        let mut v = s.as_bytes().to_vec();
        v.push(0);
        self.put(addr, &v);
    }

    fn get(&mut self, addr: u64, len: usize) -> Vec<u8> {
        let mut v = vec![0u8; len];
        self.mmu
            .read_bytes(Address::new(RAM, addr), &mut v)
            .expect("get");
        v
    }

    fn u32_at(&mut self, addr: u64) -> u32 {
        self.mmu
            .read_int(Address::new(RAM, addr), 4, Endianness::Little)
            .expect("u32") as u32
    }

    fn u64_at(&mut self, addr: u64) -> u64 {
        self.mmu
            .read_int(Address::new(RAM, addr), 8, Endianness::Little)
            .expect("u64") as u64
    }

    fn set_u32(&mut self, addr: u64, v: u32) {
        self.mmu
            .write_int(
                Address::new(RAM, addr),
                u128::from(v),
                4,
                Endianness::Little,
            )
            .expect("w32");
    }

    fn set_u64(&mut self, addr: u64, v: u64) {
        self.mmu
            .write_int(
                Address::new(RAM, addr),
                u128::from(v),
                8,
                Endianness::Little,
            )
            .expect("w64");
    }

    fn open_x64(&mut self, path: &str, flags: u64) -> i64 {
        self.put_cstr(BUF_A, path);
        self.sys(X64_OPENAT, &[AT_FDCWD, BUF_A, flags, 0o644])
    }

    fn bind_loopback(&mut self, nr_bind: u64, nr_gsn: u64, fd: i64) -> u16 {
        self.put(BUF_A, &sockaddr_in([127, 0, 0, 1], 0));
        assert_eq!(self.sys(nr_bind, &[fd as u64, BUF_A, 16]), 0);
        self.set_u32(BUF_B, 16);
        assert_eq!(self.sys(nr_gsn, &[fd as u64, BUF_A, BUF_B]), 0);
        let raw = self.get(BUF_A, 16);
        u16::from_be_bytes([raw[2], raw[3]])
    }
}

fn sockaddr_in(ip: [u8; 4], port: u16) -> [u8; 16] {
    let mut raw = [0u8; 16];
    raw[0..2].copy_from_slice(&(AF_INET as u16).to_le_bytes());
    raw[2..4].copy_from_slice(&port.to_be_bytes());
    raw[4..8].copy_from_slice(&ip);
    raw
}

fn sockaddr_un(path: &str) -> Vec<u8> {
    let mut raw = vec![0u8; 2 + path.len() + 1];
    raw[0..2].copy_from_slice(&(AF_UNIX as u16).to_le_bytes());
    raw[2..2 + path.len()].copy_from_slice(path.as_bytes());
    raw
}

fn build_tar(entries: &[(&str, tar::EntryType, &[u8], Option<&str>)]) -> Vec<u8> {
    let mut b = tar::Builder::new(Vec::new());
    for &(path, etype, data, link) in entries {
        let mut hdr = tar::Header::new_gnu();
        hdr.set_entry_type(etype);
        hdr.set_size(data.len() as u64);
        hdr.set_mode(if etype == tar::EntryType::Directory {
            0o755
        } else {
            0o644
        });
        let raw = hdr.as_gnu_mut().expect("gnu");
        raw.name.fill(0);
        let pb = path.as_bytes();
        let name_len = pb.len().min(raw.name.len());
        raw.name[..name_len].copy_from_slice(&pb[..name_len]);
        if let Some(target) = link {
            raw.linkname.fill(0);
            let tb = target.as_bytes();
            let link_len = tb.len().min(raw.linkname.len());
            raw.linkname[..link_len].copy_from_slice(&tb[..link_len]);
        }
        hdr.set_cksum();
        b.append(&hdr, data).expect("append");
    }
    b.into_inner().expect("finish tar")
}

fn gzip(raw: &[u8]) -> Vec<u8> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(raw).expect("gz write");
    enc.finish().expect("gz finish")
}

fn minimal_x64_elf(code: &[u8]) -> Vec<u8> {
    const BASE: u64 = 0x40_0000;
    const OFF: u64 = 0x1000;
    let mut img = vec![0u8; (OFF as usize) + code.len().max(16)];
    img[0..7].copy_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1]);
    img[16..18].copy_from_slice(&2u16.to_le_bytes());
    img[18..20].copy_from_slice(&62u16.to_le_bytes());
    img[20..24].copy_from_slice(&1u32.to_le_bytes());
    img[24..32].copy_from_slice(&(BASE + OFF).to_le_bytes());
    img[32..40].copy_from_slice(&64u64.to_le_bytes());
    img[52..54].copy_from_slice(&64u16.to_le_bytes());
    img[54..56].copy_from_slice(&56u16.to_le_bytes());
    img[56..58].copy_from_slice(&1u16.to_le_bytes());
    let ph = &mut img[64..120];
    ph[0..4].copy_from_slice(&1u32.to_le_bytes());
    ph[4..8].copy_from_slice(&5u32.to_le_bytes());
    ph[8..16].copy_from_slice(&OFF.to_le_bytes());
    ph[16..24].copy_from_slice(&(BASE + OFF).to_le_bytes());
    ph[24..32].copy_from_slice(&(BASE + OFF).to_le_bytes());
    ph[32..40].copy_from_slice(&(code.len() as u64).to_le_bytes());
    ph[40..48].copy_from_slice(&(code.len() as u64).to_le_bytes());
    ph[48..56].copy_from_slice(&0x1000u64.to_le_bytes());
    img[OFF as usize..OFF as usize + code.len()].copy_from_slice(code);
    img
}

// ============================================================================================
// 1. Fail-closed LinuxNetMode & UntrustedLimits API
// ============================================================================================

#[test]
fn net_mode_defaults_fail_closed_and_sandbox_policy_enforced() {
    assert_eq!(LinuxNetMode::default(), LinuxNetMode::Disabled);
    assert_eq!(LinuxNetMode::parse("none"), Ok(LinuxNetMode::Disabled));
    assert_eq!(LinuxNetMode::parse("mock"), Ok(LinuxNetMode::Mock));
    assert_eq!(LinuxNetMode::parse("HOST"), Ok(LinuxNetMode::Host));
    assert!(matches!(
        LinuxNetMode::parse("bogus"),
        Err(LinuxUserConfigError::InvalidNetMode(_))
    ));
    assert!(LinuxNetMode::Disabled.is_safe_mode_allowed());
    assert!(LinuxNetMode::Mock.is_safe_mode_allowed());
    assert!(!LinuxNetMode::Host.is_safe_mode_allowed());

    let mut env = LinuxUserEnv::with_config(&LinuxUserConfig {
        host_fs: HostFsMode::HermeticOnly,
        allow_host_fs: false,
        policy: HostFsPolicy::DeniedBySandbox,
    })
    .expect("sandboxed config");
    assert_eq!(
        env.set_net_mode(LinuxNetMode::Host),
        Err(LinuxUserConfigError::DeniedBySandbox)
    );
    assert_eq!(
        env.set_allow_local_socketpair(true),
        Err(LinuxUserConfigError::DeniedBySandbox)
    );
    assert_eq!(env.set_net_mode(LinuxNetMode::Mock), Ok(()));

    for (arch, nr_sock, nr_pair) in [
        (ArchId::X86_64, X64_SOCKET, X64_SOCKETPAIR),
        (ArchId::Aarch64, GEN_SOCKET, GEN_SOCKETPAIR),
        (ArchId::Riscv64, GEN_SOCKET, GEN_SOCKETPAIR),
        (ArchId::Arm, ARM_SOCKET, ARM_SOCKETPAIR),
    ] {
        let mut h = Harness::for_arch(arch, LinuxUserEnv::new());
        assert_eq!(h.sys(nr_sock, &[AF_INET, SOCK_STREAM, 0]), EACCES);
        assert_eq!(h.sys(nr_sock, &[AF_INET6, SOCK_DGRAM, 0]), EACCES);
        assert_eq!(h.sys(nr_sock, &[AF_UNIX, SOCK_STREAM, 0]), EACCES);
        assert_eq!(h.sys(nr_pair, &[AF_UNIX, SOCK_STREAM, 0, BUF_A]), EACCES);
    }

    let limits = UntrustedLimits::secure_default();
    assert!(limits.scrub_env && limits.deterministic);
    let envp = limits.build_guest_env(&["FOO=bar".to_string(), "INVALID".to_string()]);
    assert!(envp.contains(&"FOO=bar".to_string()));
    assert!(!envp.contains(&"INVALID".to_string()));
    assert!(envp.iter().any(|e| e.starts_with("PATH=")));
    assert!(envp.iter().any(|e| e.starts_with("HOME=")));
}

// ============================================================================================
// 2. Portable Linux sockets (`Mock` + `Host`) and `poll`/`select`/`epoll` across 4 arches
// ============================================================================================

#[test]
fn mock_tcp_udp_unix_and_epoll_work_across_x64_a64_rv64_arm() {
    let mut env = LinuxUserEnv::new();
    env.set_net_mode(LinuxNetMode::Mock).expect("mock");
    let mut h = Harness::for_arch(ArchId::X86_64, env);

    let srv = h.sys(X64_SOCKET, &[AF_INET, SOCK_STREAM, 0]);
    h.set_u32(BUF_A, 1);
    assert_eq!(
        h.sys(
            X64_SETSOCKOPT,
            &[srv as u64, SOL_SOCKET, SO_REUSEADDR, BUF_A, 4]
        ),
        0
    );
    h.set_u32(BUF_B, 4);
    assert_eq!(
        h.sys(
            X64_GETSOCKOPT,
            &[srv as u64, SOL_SOCKET, SO_TYPE, BUF_A, BUF_B]
        ),
        0
    );
    assert_eq!(h.u32_at(BUF_A), SOCK_STREAM as u32);

    let port = h.bind_loopback(X64_BIND, X64_GETSOCKNAME, srv);
    assert!(port >= 49_152);
    assert_eq!(h.sys(X64_LISTEN, &[srv as u64, 8]), 0);

    let cli = h.sys(X64_SOCKET, &[AF_INET, SOCK_STREAM, 0]);
    h.put(BUF_A, &sockaddr_in([127, 0, 0, 1], port));
    assert_eq!(h.sys(X64_CONNECT, &[cli as u64, BUF_A, 16]), 0);

    // x86-64 12-byte packed epoll_event!
    let ep = h.sys(X64_EPOLL_CREATE1, &[O_CLOEXEC]);
    h.set_u32(BUF_A, EPOLLIN);
    h.set_u64(BUF_A + 4, 0xDEAD_BEEF_CAFE_BABE);
    assert_eq!(
        h.sys(
            X64_EPOLL_CTL,
            &[ep as u64, EPOLL_CTL_ADD, srv as u64, BUF_A]
        ),
        0
    );
    assert_eq!(h.sys(X64_EPOLL_WAIT, &[ep as u64, BUF_B, 8, 0]), 1);
    assert_ne!(h.u32_at(BUF_B) & EPOLLIN, 0);
    assert_eq!(h.u64_at(BUF_B + 4), 0xDEAD_BEEF_CAFE_BABE);

    h.set_u32(BUF_B, 16);
    let acc = h.sys(
        X64_ACCEPT4,
        &[srv as u64, BUF_A, BUF_B, SOCK_NONBLOCK | SOCK_CLOEXEC],
    );
    assert!(acc > cli);
    h.set_u32(BUF_B, 16);
    assert_eq!(h.sys(X64_GETPEERNAME, &[acc as u64, BUF_A, BUF_B]), 0);

    // sendto + MSG_PEEK + recvfrom + sendmsg/recvmsg + poll + select + shutdown EOF.
    h.put(BUF_A, b"hello-mock-tcp");
    assert_eq!(h.sys(X64_SENDTO, &[cli as u64, BUF_A, 14, 0, 0, 0]), 14);
    assert_eq!(
        h.sys(X64_RECVFROM, &[acc as u64, BUF_B, 14, MSG_PEEK, 0, 0]),
        14
    );
    assert_eq!(h.get(BUF_B, 14), b"hello-mock-tcp");
    assert_eq!(h.sys(X64_RECVFROM, &[acc as u64, BUF_C, 14, 0, 0, 0]), 14);
    assert_eq!(h.get(BUF_C, 14), b"hello-mock-tcp");

    h.put(BUF_A, b"PING");
    h.set_u64(BUF_B, BUF_A);
    h.set_u64(BUF_B + 8, 4);
    h.put(BUF_C, &[0u8; 56]);
    h.set_u64(BUF_C + 16, BUF_B);
    h.set_u64(BUF_C + 24, 1);
    assert_eq!(h.sys(X64_SENDMSG, &[acc as u64, BUF_C, 0]), 4);
    h.set_u64(BUF_B, BUF_D);
    h.set_u64(BUF_B + 8, 8);
    assert_eq!(h.sys(X64_RECVMSG, &[cli as u64, BUF_C, 0]), 4);
    assert_eq!(h.get(BUF_D, 4), b"PING");

    h.put(BUF_A, b"X");
    assert_eq!(h.sys(X64_SENDTO, &[acc as u64, BUF_A, 1, 0, 0, 0]), 1);
    h.set_u32(BUF_A, cli as u32);
    h.put(BUF_A + 4, &[1, 0, 0, 0]);
    assert_eq!(h.sys(X64_POLL, &[BUF_A, 1, 0]), 1);
    let mut rset = [0u8; 16];
    rset[(cli as usize) / 8] |= 1u8 << ((cli as usize) % 8);
    h.put(BUF_A, &rset);
    assert_eq!(h.sys(X64_SELECT, &[(cli + 1) as u64, BUF_A, 0, 0, 0]), 1);
    assert_eq!(h.sys(X64_RECVFROM, &[cli as u64, BUF_B, 1, 0, 0, 0]), 1);
    assert_eq!(h.sys(X64_SHUTDOWN, &[acc as u64, SHUT_WR]), 0);
    assert_eq!(h.sys(X64_RECVFROM, &[cli as u64, BUF_B, 16, 0, 0, 0]), 0);

    h.set_u32(BUF_A, EPOLLOUT);
    h.set_u64(BUF_A + 4, 77);
    assert_eq!(
        h.sys(
            X64_EPOLL_CTL,
            &[ep as u64, EPOLL_CTL_MOD, srv as u64, BUF_A]
        ),
        0
    );
    assert_eq!(
        h.sys(X64_EPOLL_CTL, &[ep as u64, EPOLL_CTL_DEL, srv as u64, 0]),
        0
    );

    // UDP loopback + AF_UNIX named bind/listen/connect/accept.
    let u1 = h.sys(X64_SOCKET, &[AF_INET, SOCK_DGRAM, 0]);
    let u2 = h.sys(X64_SOCKET, &[AF_INET, SOCK_DGRAM, 0]);
    let uport = h.bind_loopback(X64_BIND, X64_GETSOCKNAME, u1);
    h.put(BUF_B, &sockaddr_in([127, 0, 0, 1], uport));
    h.put(BUF_A, b"udp-datagram");
    assert_eq!(h.sys(X64_SENDTO, &[u2 as u64, BUF_A, 12, 0, BUF_B, 16]), 12);
    h.set_u32(BUF_D, 16);
    assert_eq!(
        h.sys(X64_RECVFROM, &[u1 as u64, BUF_C, 32, 0, BUF_A, BUF_D]),
        12
    );
    assert_eq!(h.get(BUF_C, 12), b"udp-datagram");

    let usrv = h.sys(X64_SOCKET, &[AF_UNIX, SOCK_STREAM, 0]);
    let uaddr = sockaddr_un("/tmp/gndli.sock");
    h.put(BUF_A, &uaddr);
    assert_eq!(
        h.sys(X64_BIND, &[usrv as u64, BUF_A, uaddr.len() as u64]),
        0
    );
    assert_eq!(h.sys(X64_LISTEN, &[usrv as u64, 4]), 0);
    let ucli = h.sys(X64_SOCKET, &[AF_UNIX, SOCK_STREAM, 0]);
    assert_eq!(
        h.sys(X64_CONNECT, &[ucli as u64, BUF_A, uaddr.len() as u64]),
        0
    );
    let uacc = h.sys(X64_ACCEPT, &[usrv as u64, 0, 0]);
    h.put(BUF_B, b"unix-named");
    assert_eq!(h.sys(X64_SENDTO, &[ucli as u64, BUF_B, 10, 0, 0, 0]), 10);
    assert_eq!(h.sys(X64_RECVFROM, &[uacc as u64, BUF_C, 10, 0, 0, 0]), 10);
    assert_eq!(h.get(BUF_C, 10), b"unix-named");

    // AArch64 & RISC-V 64 (16-byte aligned epoll_event!) + ARM32 socketpair/send/recv.
    for arch in [ArchId::Aarch64, ArchId::Riscv64] {
        let mut e = LinuxUserEnv::new();
        e.set_net_mode(LinuxNetMode::Mock).expect("mock");
        let mut ah = Harness::for_arch(arch, e);
        let s = ah.sys(GEN_SOCKET, &[AF_INET, SOCK_STREAM, 0]);
        let p = ah.bind_loopback(GEN_BIND, GEN_GETSOCKNAME, s);
        assert_eq!(ah.sys(GEN_LISTEN, &[s as u64, 4]), 0);
        let c = ah.sys(GEN_SOCKET, &[AF_INET, SOCK_STREAM, 0]);
        ah.put(BUF_A, &sockaddr_in([127, 0, 0, 1], p));
        assert_eq!(ah.sys(GEN_CONNECT, &[c as u64, BUF_A, 16]), 0);
        let epfd = ah.sys(GEN_EPOLL_CREATE1, &[0]);
        ah.set_u32(BUF_A, EPOLLIN);
        ah.set_u64(BUF_A + 8, 0x1122_3344_5566_7788);
        assert_eq!(
            ah.sys(
                GEN_EPOLL_CTL,
                &[epfd as u64, EPOLL_CTL_ADD, s as u64, BUF_A]
            ),
            0
        );
        assert_eq!(ah.sys(GEN_EPOLL_PWAIT, &[epfd as u64, BUF_B, 4, 0, 0]), 1);
        assert_eq!(ah.u64_at(BUF_B + 8), 0x1122_3344_5566_7788);
        let a = ah.sys(GEN_ACCEPT4, &[s as u64, 0, 0, 0]);
        ah.put(BUF_A, b"A64RV64");
        assert_eq!(ah.sys(GEN_SENDTO, &[c as u64, BUF_A, 7, 0, 0, 0]), 7);
        assert_eq!(ah.sys(GEN_RECVFROM, &[a as u64, BUF_B, 7, 0, 0, 0]), 7);
        assert_eq!(ah.get(BUF_B, 7), b"A64RV64");
    }

    let mut arm_env = LinuxUserEnv::new();
    arm_env.set_net_mode(LinuxNetMode::Mock).expect("mock");
    let mut ah = Harness::for_arch(ArchId::Arm, arm_env);
    assert_eq!(ah.sys(ARM_SOCKETPAIR, &[AF_UNIX, SOCK_STREAM, 0, BUF_A]), 0);
    let (f0, f1) = (ah.u32_at(BUF_A) as u64, ah.u32_at(BUF_A + 4) as u64);
    ah.put(BUF_B, b"arm32!");
    assert_eq!(ah.sys(ARM_SEND, &[f0, BUF_B, 6, 0]), 6);
    assert_eq!(ah.sys(ARM_RECV, &[f1, BUF_C, 6, 0]), 6);
    assert_eq!(ah.get(BUF_C, 6), b"arm32!");
}

#[test]
fn host_net_mode_loopback_tcp_udp_and_unix_socketpair() {
    let mut env = LinuxUserEnv::new();
    env.set_net_mode(LinuxNetMode::Host).expect("host net");
    let mut h = Harness::for_arch(ArchId::X86_64, env);

    let srv = h.sys(X64_SOCKET, &[AF_INET, SOCK_STREAM, 0]);
    let port = h.bind_loopback(X64_BIND, X64_GETSOCKNAME, srv);
    assert!(port > 0);
    assert_eq!(h.sys(X64_LISTEN, &[srv as u64, 4]), 0);

    let cli = h.sys(X64_SOCKET, &[AF_INET, SOCK_STREAM, 0]);
    h.put(BUF_A, &sockaddr_in([127, 0, 0, 1], port));
    assert_eq!(h.sys(X64_CONNECT, &[cli as u64, BUF_A, 16]), 0);
    let acc = h.sys(X64_ACCEPT, &[srv as u64, 0, 0]);
    assert!(acc > cli);
    h.put(BUF_A, b"host-loopback");
    assert_eq!(h.sys(X64_SENDTO, &[cli as u64, BUF_A, 13, 0, 0, 0]), 13);
    assert_eq!(h.sys(X64_RECVFROM, &[acc as u64, BUF_B, 13, 0, 0, 0]), 13);
    assert_eq!(h.get(BUF_B, 13), b"host-loopback");

    #[cfg(unix)]
    {
        assert_eq!(h.sys(X64_SOCKETPAIR, &[AF_UNIX, SOCK_STREAM, 0, BUF_A]), 0);
        let (p0, p1) = (h.u32_at(BUF_A) as u64, h.u32_at(BUF_A + 4) as u64);
        h.put(BUF_B, b"unix-pair");
        assert_eq!(h.sys(X64_WRITE, &[p0, BUF_B, 9]), 9);
        assert_eq!(h.sys(X64_READ, &[p1, BUF_C, 9]), 9);
        assert_eq!(h.get(BUF_C, 9), b"unix-pair");
    }
}

// ============================================================================================
// 3. SyscallHook, MockNetEvent interception, and structured syscall_trace
// ============================================================================================

struct TestHook {
    sent: Vec<Vec<u8>>,
}

impl SyscallHook for TestHook {
    fn on_syscall_enter(
        &mut self,
        ev: &SyscallEvent,
        _cpu: &mut CpuState,
        _mmu: &mut SoftMmu,
        _isa: &IsaInfo,
    ) -> SyscallHookAction {
        if ev.name == "getpid" {
            return SyscallHookAction::OverrideReturn(4242);
        }
        SyscallHookAction::Continue
    }

    fn on_mock_net(&mut self, ev: &MockNetEvent) -> MockNetAction {
        match ev {
            MockNetEvent::Connect {
                addr:
                    MockSockAddr::Ipv4 {
                        ip: [93, 184, 216, 34],
                        port: 80,
                    },
                ..
            } => MockNetAction::OverrideErrno(0),
            MockNetEvent::Send { data, .. } => {
                self.sent.push(data.clone());
                MockNetAction::InjectRecv(b"HTTP/1.0 200 MOCK\r\n".to_vec())
            }
            _ => MockNetAction::Continue,
        }
    }
}

#[test]
fn syscall_hook_overrides_syscalls_and_mocks_external_connection() {
    let hook = Arc::new(Mutex::new(TestHook { sent: Vec::new() }));
    let mut env = LinuxUserEnv::new();
    env.set_net_mode(LinuxNetMode::Mock).expect("mock");
    env.set_syscall_hook(Some(hook.clone()));
    env.set_syscall_trace_limit(64);
    let mut h = Harness::for_arch(ArchId::X86_64, env);

    assert_eq!(h.sys(X64_GETPID, &[]), 4242);
    let sock = h.sys(X64_SOCKET, &[AF_INET, SOCK_STREAM, 0]);
    h.put(BUF_A, &sockaddr_in([10, 0, 0, 1], 443));
    assert_eq!(h.sys(X64_CONNECT, &[sock as u64, BUF_A, 16]), ECONNREFUSED);

    h.put(BUF_A, &sockaddr_in([93, 184, 216, 34], 80));
    assert_eq!(h.sys(X64_CONNECT, &[sock as u64, BUF_A, 16]), 0);
    h.put(BUF_A, b"GET / HTTP/1.0\r\n\r\n");
    assert_eq!(h.sys(X64_SENDTO, &[sock as u64, BUF_A, 18, 0, 0, 0]), 18);
    assert_eq!(h.sys(X64_RECVFROM, &[sock as u64, BUF_B, 32, 0, 0, 0]), 19);
    assert_eq!(h.get(BUF_B, 19), b"HTTP/1.0 200 MOCK\r\n");
    assert_eq!(
        hook.lock().expect("hook").sent,
        vec![b"GET / HTTP/1.0\r\n\r\n".to_vec()]
    );
    assert!(
        h.env
            .syscall_trace()
            .iter()
            .any(|e| e.name == "getpid" && e.overridden && e.ret == 4242)
    );
    assert!(!h.env.mock_net_events().is_empty());
}

// ============================================================================================
// 4. TTY ioctls + eventfd2 + timerfd + signalfd4 + memfd_create
// ============================================================================================

#[test]
fn tty_ioctls_and_modern_linux_fds_work_end_to_end() {
    let mut env = LinuxUserEnv::new();
    env.mount_cow_vfs(CowVfs::new(4 * 1024 * 1024));
    let mut h = Harness::for_arch(ArchId::X86_64, env);

    // TCGETS / TCSETS / TIOCGWINSZ / TIOCSWINSZ / TIOCGPGRP / TIOCSPGRP.
    assert_eq!(h.sys(X64_IOCTL, &[1, 0x5401, BUF_A]), 0);
    let lflag = h.u32_at(BUF_A + 12);
    assert_ne!(lflag, 0);
    h.set_u32(BUF_A + 12, lflag & !0x8);
    assert_eq!(h.sys(X64_IOCTL, &[1, 0x5402, BUF_A]), 0);
    assert_eq!(h.sys(X64_IOCTL, &[1, 0x5401, BUF_B]), 0);
    assert_eq!(h.u32_at(BUF_B + 12), lflag & !0x8);

    assert_eq!(h.sys(X64_IOCTL, &[1, 0x5413, BUF_A]), 0);
    assert_eq!(h.get(BUF_A, 4), [24, 0, 80, 0]);
    h.put(BUF_A, &[50, 0, 132, 0, 0, 0, 0, 0]);
    assert_eq!(h.sys(X64_IOCTL, &[1, 0x5414, BUF_A]), 0);
    assert_eq!(h.sys(X64_IOCTL, &[1, 0x5413, BUF_B]), 0);
    assert_eq!(h.get(BUF_B, 4), [50, 0, 132, 0]);

    h.set_u32(BUF_A, 2222);
    assert_eq!(h.sys(X64_IOCTL, &[1, 0x5410, BUF_A]), 0);
    assert_eq!(h.sys(X64_IOCTL, &[1, 0x540F, BUF_B]), 0);
    assert_eq!(h.u32_at(BUF_B), 2222);

    let tty_fd = h.open_x64("/dev/tty", O_RDWR);
    assert_eq!(h.sys(X64_IOCTL, &[tty_fd as u64, 0x5401, BUF_B]), 0);
    let reg_fd = h.open_x64("/tmp/not_a_tty", O_RDWR | O_CREAT);
    assert_eq!(h.sys(X64_IOCTL, &[reg_fd as u64, 0x5401, BUF_B]), ENOTTY);

    assert_eq!(h.sys(X64_PIPE2, &[BUF_A, 0]), 0);
    let (pr, pw) = (h.u32_at(BUF_A) as u64, h.u32_at(BUF_A + 4) as u64);
    h.put(BUF_B, b"12345");
    assert_eq!(h.sys(X64_WRITE, &[pw, BUF_B, 5]), 5);
    assert_eq!(h.sys(X64_IOCTL, &[pr, 0x541B, BUF_C]), 0); // FIONREAD
    assert_eq!(h.u32_at(BUF_C), 5);
    assert_eq!(h.sys(X64_IOCTL, &[pr, 0x5451, 0]), 0); // FIOCLEX
    assert_eq!(h.sys(X64_FCNTL, &[pr, 1, 0]), 1);
    assert_eq!(h.sys(X64_IOCTL, &[pr, 0x5450, 0]), 0); // FIONCLEX
    assert_eq!(h.sys(X64_FCNTL, &[pr, 1, 0]), 0);

    // eventfd2 (EFD_SEMAPHORE).
    let efd = h.sys(X64_EVENTFD2, &[2, 1]);
    assert_eq!(h.sys(X64_READ, &[efd as u64, BUF_A, 8]), 8);
    assert_eq!(h.u64_at(BUF_A), 1);
    h.set_u64(BUF_A, 5);
    assert_eq!(h.sys(X64_WRITE, &[efd as u64, BUF_A, 8]), 8);
    assert_eq!(h.sys(X64_READ, &[efd as u64, BUF_B, 8]), 8);
    assert_eq!(h.u64_at(BUF_B), 1);

    // timerfd deterministic virtual clock expiration.
    let tfd = h.sys(X64_TIMERFD_CREATE, &[1, 0]);
    h.cpu.icount = 1_000;
    h.set_u64(BUF_A, 0);
    h.set_u64(BUF_A + 8, 100);
    h.set_u64(BUF_A + 16, 0);
    h.set_u64(BUF_A + 24, 500);
    assert_eq!(h.sys(X64_TIMERFD_SETTIME, &[tfd as u64, 0, BUF_A, 0]), 0);
    assert_eq!(h.sys(X64_TIMERFD_GETTIME, &[tfd as u64, BUF_B]), 0);
    assert_eq!(h.u64_at(BUF_B + 24), 500);
    h.cpu.icount = 1_750;
    assert_eq!(h.sys(X64_READ, &[tfd as u64, BUF_C, 8]), 8);
    assert_eq!(h.u64_at(BUF_C), 3);

    // signalfd4 receiving blocked SIGUSR1 (10) from kill().
    h.set_u64(BUF_A, 1u64 << 9);
    assert_eq!(h.sys(X64_RT_SIGPROCMASK, &[0, BUF_A, 0, 8]), 0);
    let sfd = h.sys(X64_SIGNALFD4, &[u64::MAX, BUF_A, 8, 0]);
    assert_eq!(h.sys(X64_KILL, &[1000, 10]), 0);
    assert_eq!(h.sys(X64_READ, &[sfd as u64, BUF_B, 128]), 128);
    assert_eq!(h.u32_at(BUF_B), 10);

    // memfd_create + MAP_SHARED writeback + F_ADD_SEALS(F_SEAL_WRITE).
    h.put_cstr(BUF_A, "test-memfd");
    let mfd = h.sys(X64_MEMFD_CREATE, &[BUF_A, 2]);
    assert_eq!(h.sys(X64_FTRUNCATE, &[mfd as u64, 4096]), 0);
    let mapped = h.sys(X64_MMAP, &[0, 4096, PROT_RW, MAP_SHARED, mfd as u64, 0]);
    assert!(mapped > 0);
    h.put(mapped as u64, b"SHARED_MEMFD");
    assert_eq!(h.sys(X64_MSYNC, &[mapped as u64, 4096, 4]), 0);
    assert_eq!(h.sys(X64_LSEEK, &[mfd as u64, 0, 0]), 0);
    assert_eq!(h.sys(X64_READ, &[mfd as u64, BUF_B, 12]), 12);
    assert_eq!(h.get(BUF_B, 12), b"SHARED_MEMFD");
    assert_eq!(h.sys(X64_FCNTL, &[mfd as u64, 1033, 0x0008]), 0);
    assert_eq!(h.sys(X64_FCNTL, &[mfd as u64, 1034, 0]), 0x0008);
    h.put(BUF_A, b"NOPE");
    assert_eq!(h.sys(X64_WRITE, &[mfd as u64, BUF_A, 4]), EPERM);
}

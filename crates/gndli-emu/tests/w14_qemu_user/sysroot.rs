// SPDX-License-Identifier: MIT OR Apache-2.0
//! (b) Confined `--sysroot` host filesystem (`..`/symlink escape rejection) and streaming stdio.

use super::*;

// ---------------------------------------------------------------------------------------------
// (b) confined --sysroot host filesystem
// ---------------------------------------------------------------------------------------------

struct Harness {
    env: LinuxUserEnv,
    cpu: CpuState,
    mmu: SoftMmu,
    isa: IsaInfo,
}

impl Harness {
    fn new(env: LinuxUserEnv) -> Self {
        let isa = x64_isa();
        Self {
            env,
            cpu: CpuState::new(&isa),
            mmu: scratch_mmu(),
            isa,
        }
    }

    fn sys(&mut self, nr: u64, args: &[u64]) -> i64 {
        syscall(
            &mut self.env,
            &mut self.cpu,
            &mut self.mmu,
            &self.isa,
            &X64,
            nr,
            args,
        )
    }

    fn open(&mut self, path: &str, flags: u64) -> i64 {
        put_cstr(&mut self.mmu, PATH_BUF, path);
        self.sys(NR_OPENAT, &[AT_FDCWD, PATH_BUF, flags, 0o644])
    }

    fn read_all(&mut self, fd: i64) -> Vec<u8> {
        let n = self.sys(NR_READ, &[fd as u64, DATA_BUF, 0x1000]);
        assert!(n >= 0, "read failed: {n}");
        read_mem(&mut self.mmu, DATA_BUF, n as usize)
    }

    fn stat_word(&mut self, off: u64, width: usize) -> u64 {
        self.mmu
            .read_int(Address::new(RAM, STAT_BUF + off), width, Endianness::Little)
            .expect("stat field") as u64
    }
}

fn sysroot_env(root: &Path, writable: bool) -> LinuxUserEnv {
    let host_fs = if writable {
        HostFsMode::SysrootReadWrite(root.to_path_buf())
    } else {
        HostFsMode::SysrootReadOnly(root.to_path_buf())
    };
    LinuxUserEnv::with_config(&LinuxUserConfig {
        host_fs,
        allow_host_fs: true,
        policy: HostFsPolicy::Permitted,
    })
    .expect("sysroot env")
}

/// `<tmp>/outside_secret.txt` plus `<tmp>/sysroot/{etc/passwd, etc/hosts, lib/real-ld.so}`.
fn build_sysroot(tmp: &TempDir) -> PathBuf {
    std::fs::write(tmp.path().join("outside_secret.txt"), SECRET).expect("secret");
    let root = tmp.path().join("sysroot");
    std::fs::create_dir_all(root.join("etc")).expect("etc");
    std::fs::create_dir_all(root.join("lib")).expect("lib");
    std::fs::create_dir_all(root.join("lib64")).expect("lib64");
    std::fs::write(root.join("etc").join("passwd"), b"root:x:0:0:guest\n").expect("passwd");
    std::fs::write(root.join("etc").join("hosts"), b"127.0.0.1 localhost\n").expect("hosts");
    std::fs::write(root.join("lib").join("real-ld.so"), b"REAL-LD").expect("ld");
    root
}

#[test]
fn host_fs_config_gating_fails_closed() {
    let tmp = TempDir::new("gate");
    let root = build_sysroot(&tmp);
    let without_opt_in = LinuxUserConfig {
        host_fs: HostFsMode::SysrootReadOnly(root.clone()),
        ..LinuxUserConfig::default()
    };
    assert_eq!(
        LinuxUserEnv::with_config(&without_opt_in).err(),
        Some(LinuxUserConfigError::HostFsNotAllowed)
    );
    let sandboxed = LinuxUserConfig {
        host_fs: HostFsMode::SysrootReadOnly(root.clone()),
        allow_host_fs: true,
        policy: HostFsPolicy::DeniedBySandbox,
    };
    assert_eq!(
        LinuxUserEnv::with_config(&sandboxed).err(),
        Some(LinuxUserConfigError::DeniedBySandbox)
    );
    let missing = LinuxUserConfig {
        host_fs: HostFsMode::SysrootReadOnly(tmp.path().join("does-not-exist")),
        allow_host_fs: true,
        policy: HostFsPolicy::Permitted,
    };
    assert!(matches!(
        LinuxUserEnv::with_config(&missing),
        Err(LinuxUserConfigError::InvalidSysroot { .. })
    ));
    // Hermetic default: the same absolute path resolves to nothing.
    let mut h = Harness::new(LinuxUserEnv::new());
    assert_eq!(h.env.host_fs_mode(), &HostFsMode::HermeticOnly);
    let passwd = root.join("etc").join("passwd");
    assert_eq!(h.open(passwd.to_str().expect("utf8"), O_RDONLY), ENOENT);
    assert_eq!(h.open("/etc/passwd", O_RDONLY), ENOENT);
}

#[test]
fn sysroot_rejects_dotdot_escapes_and_serves_confined_files() {
    let tmp = TempDir::new("dotdot");
    let root = build_sysroot(&tmp);
    let mut h = Harness::new(sysroot_env(&root, false));
    for escape in [
        "/../outside_secret.txt",
        "../../outside_secret.txt",
        "/etc/../../../outside_secret.txt",
        "/etc/passwd/../../../../outside_secret.txt",
    ] {
        assert_eq!(h.open(escape, O_RDONLY), ENOENT, "escape via {escape}");
    }
    // Host-absolute paths are guest paths inside the sysroot, never host paths.
    let host_secret = tmp.path().join("outside_secret.txt");
    assert_eq!(
        h.open(host_secret.to_str().expect("utf8"), O_RDONLY),
        ENOENT
    );

    let fd = h.open("/etc/../etc/./passwd", O_RDONLY);
    assert!(fd >= 3, "open passwd: {fd}");
    assert_eq!(h.read_all(fd), b"root:x:0:0:guest\n");
    assert_eq!(h.sys(NR_FSTAT, &[fd as u64, STAT_BUF]), 0);
    assert_eq!(h.stat_word(X64_STAT_MODE_OFF, 4) & S_IFMT, S_IFREG);
    assert_eq!(h.stat_word(X64_STAT_SIZE_OFF, 8), 17);
    assert_eq!(h.sys(NR_LSEEK, &[fd as u64, 5, 0]), 5);
    assert_eq!(h.read_all(fd), b"x:0:0:guest\n");
    assert_eq!(h.sys(NR_PREAD64, &[fd as u64, DATA_BUF, 4, 0]), 4);
    assert_eq!(read_mem(&mut h.mmu, DATA_BUF, 4), b"root");
    assert_eq!(h.sys(NR_WRITE, &[fd as u64, DATA_BUF, 4]), -9);
    assert_eq!(h.sys(NR_CLOSE, &[fd as u64]), 0);
    assert_eq!(h.sys(NR_READ, &[fd as u64, DATA_BUF, 4]), -9);

    // Read-only sysroot: write intents fail with EROFS, existence checks work.
    assert_eq!(h.open("/etc/passwd", O_WRONLY), EROFS);
    assert_eq!(h.open("/etc/new", O_WRONLY | O_CREAT), EROFS);
    put_cstr(&mut h.mmu, PATH_BUF, "/etc/passwd");
    assert_eq!(h.sys(NR_FACCESSAT, &[AT_FDCWD, PATH_BUF, R_OK]), 0);
    assert_eq!(h.sys(NR_FACCESSAT, &[AT_FDCWD, PATH_BUF, W_OK]), EROFS);
    put_cstr(&mut h.mmu, PATH_BUF, "/../../etc");
    assert_eq!(h.sys(NR_NEWFSTATAT, &[AT_FDCWD, PATH_BUF, STAT_BUF, 0]), 0);
    assert_eq!(h.stat_word(X64_STAT_MODE_OFF, 4) & S_IFMT, S_IFDIR);

    let dfd = h.open("/etc", O_RDONLY | O_DIRECTORY);
    assert!(dfd >= 3);
    let n = h.sys(NR_GETDENTS64, &[dfd as u64, DATA_BUF, 0x1000]);
    assert!(n > 0);
    let names = parse_dirents(&read_mem(&mut h.mmu, DATA_BUF, n as usize));
    assert_eq!(names, [".", "..", "hosts", "passwd"]);
    assert_eq!(h.sys(NR_GETDENTS64, &[dfd as u64, DATA_BUF, 0x1000]), 0);
    // `openat(dirfd, "../..", ...)` relative to a directory stays confined too.
    put_cstr(&mut h.mmu, PATH_BUF, "../../outside_secret.txt");
    assert_eq!(
        h.sys(NR_OPENAT, &[dfd as u64, PATH_BUF, O_RDONLY, 0]),
        ENOENT
    );
    put_cstr(&mut h.mmu, PATH_BUF, "hosts");
    let hosts = h.sys(NR_OPENAT, &[dfd as u64, PATH_BUF, O_RDONLY, 0]);
    assert_eq!(h.read_all(hosts), b"127.0.0.1 localhost\n");
}

fn parse_dirents(buf: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off + 19 <= buf.len() {
        let reclen = usize::from(u16::from_le_bytes([buf[off + 16], buf[off + 17]]));
        let name = &buf[off + 19..off + reclen];
        let end = name.iter().position(|&b| b == 0).unwrap_or(name.len());
        out.push(String::from_utf8_lossy(&name[..end]).into_owned());
        off += reclen;
    }
    out
}

#[cfg(unix)]
#[test]
fn sysroot_symlinks_are_rerooted_and_never_escape() {
    use std::os::unix::fs::symlink;
    let tmp = TempDir::new("symlink");
    let root = build_sysroot(&tmp);
    let host_secret = tmp.path().join("outside_secret.txt");
    symlink(&host_secret, root.join("abs_escape")).expect("abs symlink");
    symlink("../outside_secret.txt", root.join("rel_escape")).expect("rel symlink");
    symlink(
        "../../../../../../outside_secret.txt",
        root.join("etc").join("deep"),
    )
    .expect("deep");
    symlink(tmp.path(), root.join("dir_escape")).expect("dir symlink");
    symlink("/lib/real-ld.so", root.join("lib64").join("ld.so")).expect("ld symlink");
    symlink("loop", root.join("loop")).expect("loop symlink");
    let mut h = Harness::new(sysroot_env(&root, false));
    for escape in [
        "/abs_escape",
        "/rel_escape",
        "/etc/deep",
        "/dir_escape/outside_secret.txt",
        "/dir_escape/../outside_secret.txt",
    ] {
        let ret = h.open(escape, O_RDONLY);
        assert!(
            ret == ENOENT || ret == EACCES,
            "symlink escape via {escape} returned {ret}"
        );
    }
    // Absolute in-sysroot symlinks (the `/lib64/ld-linux*.so` pattern) resolve inside.
    let fd = h.open("/lib64/ld.so", O_RDONLY);
    assert!(fd >= 3, "re-rooted ld.so symlink: {fd}");
    assert_eq!(h.read_all(fd), b"REAL-LD");
    assert_eq!(h.open("/loop", O_RDONLY), -40);
    // readlinkat reports the raw target without following it.
    put_cstr(&mut h.mmu, PATH_BUF, "/lib64/ld.so");
    let n = h.sys(NR_READLINKAT, &[AT_FDCWD, PATH_BUF, DATA_BUF, 0x100]);
    assert_eq!(
        read_mem(&mut h.mmu, DATA_BUF, n as usize),
        b"/lib/real-ld.so"
    );
    // No escape ever surfaced the secret.
    assert!(!h.env.stdout().windows(SECRET.len()).any(|w| w == SECRET));
}

#[test]
fn sysroot_read_write_mode_creates_files_strictly_inside() {
    let tmp = TempDir::new("rw");
    let root = build_sysroot(&tmp);
    let mut h = Harness::new(sysroot_env(&root, true));
    let fd = h.open("/../../created.txt", O_WRONLY | O_CREAT | O_TRUNC);
    assert!(fd >= 3, "create: {fd}");
    mmu_put(&mut h.mmu, DATA_BUF, b"written");
    assert_eq!(h.sys(NR_WRITE, &[fd as u64, DATA_BUF, 7]), 7);
    assert_eq!(h.sys(NR_CLOSE, &[fd as u64]), 0);
    assert_eq!(
        std::fs::read(root.join("created.txt")).expect("inside"),
        b"written"
    );
    assert!(!tmp.path().join("created.txt").exists());
    let fd = h.open("/created.txt", O_RDONLY);
    assert_eq!(h.read_all(fd), b"written");
}

#[test]
fn hermetic_guest_files_back_file_mmap_for_ld_so() {
    let mut env = LinuxUserEnv::new();
    let mut lib = vec![0u8; 0x2000];
    lib[..4].copy_from_slice(b"\x7fELF");
    lib[0x1000..0x1004].copy_from_slice(b"PAGE");
    env.register_guest_file("/lib/../lib/libfoo.so", lib);
    let mut h = Harness::new(env);
    let fd = h.open("/lib/libfoo.so", O_RDONLY);
    assert!(fd >= 3);
    let base = h.sys(NR_MMAP, &[0, 0x2000, PROT_READ, MAP_PRIVATE, fd as u64, 0]);
    assert!(base > 0, "mmap: {base}");
    assert_eq!(read_mem(&mut h.mmu, base as u64, 4), b"\x7fELF");
    assert_eq!(read_mem(&mut h.mmu, base as u64 + 0x1000, 4), b"PAGE");
    let off = h.sys(
        NR_MMAP,
        &[0, 0x1000, PROT_READ, MAP_PRIVATE, fd as u64, 0x1000],
    );
    assert_eq!(read_mem(&mut h.mmu, off as u64, 4), b"PAGE");
    // Virtual parent directories exist; writes are refused.
    put_cstr(&mut h.mmu, PATH_BUF, "/lib");
    assert_eq!(h.sys(NR_NEWFSTATAT, &[AT_FDCWD, PATH_BUF, STAT_BUF, 0]), 0);
    assert_eq!(h.stat_word(X64_STAT_MODE_OFF, 4) & S_IFMT, S_IFDIR);
    assert_eq!(h.open("/lib/libfoo.so", O_WRONLY), EROFS);
    assert_eq!(h.open("/lib/missing.so", O_RDONLY), ENOENT);
}

// ---------------------------------------------------------------------------------------------
// streaming stdio
// ---------------------------------------------------------------------------------------------

#[test]
fn streaming_stdio_sinks_and_stdin_source() {
    let mut env = LinuxUserEnv::new();
    let err_sink = Arc::new(Mutex::new(Vec::new()));
    env.set_stderr_sink(Some(Arc::new(Mutex::new(RecordingSink(Arc::clone(
        &err_sink,
    ))))));
    env.set_stdin(b"AB".to_vec());
    env.set_stdin_source(Some(Arc::new(Mutex::new(gndli_emu::ReaderSource::new(
        std::io::Cursor::new(b"live-input".to_vec()),
    )))));
    let mut h = Harness::new(env);
    mmu_put(&mut h.mmu, DATA_BUF, b"oops");
    assert_eq!(h.sys(NR_WRITE, &[2, DATA_BUF, 4]), 4);
    assert_eq!(*err_sink.lock().expect("sink"), b"oops");
    assert_eq!(h.env.stderr(), b"oops");
    assert_eq!(h.sys(NR_READ, &[0, DATA_BUF, 16]), 2);
    assert_eq!(read_mem(&mut h.mmu, DATA_BUF, 2), b"AB");
    assert_eq!(h.sys(NR_READ, &[0, DATA_BUF, 16]), 10);
    assert_eq!(read_mem(&mut h.mmu, DATA_BUF, 10), b"live-input");
    assert_eq!(h.sys(NR_READ, &[0, DATA_BUF, 16]), 0);
    let writer = gndli_emu::WriterSink::new(Vec::new());
    assert!(!writer.failed());
    assert!(writer.into_inner().is_empty());
}

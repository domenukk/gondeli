// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave 23 tests (part 2): writable `CowVfs` overlay, confined RW host sysroot, `MAP_SHARED`
//! writeback, OCI/rootfs tarballs + adversarial rejection, `#!` shebangs, cooperative `fork`+
//! `pipe2`+`dup2`+`execve`/`execveat`+`wait4`/`waitid`, and `UntrustedLimits` enforcement.

use std::sync::Arc;

use gndli_core::{Address, ArchId, Endianness};
use gndli_emu::{
    CowVfs, CpuState, ElfExecRequest, EmuExit, Emulator, EmulatorConfig, HostFsMode, HostFsPolicy,
    LinuxUserConfig, LinuxUserEnv, PagePerm, SoftMmu, UntrustedLimits, VfsError, is_shebang_script,
    load_rootfs_tar, load_rootfs_tar_path, parse_shebang, run_emulator_with_limits,
};
use gndli_sleigh::{ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, SleighError};

use super::*;

// ============================================================================================
// 5. Writable CowVfs overlay + Confined RW host sysroot + MAP_SHARED writeback
// ============================================================================================

#[test]
fn cow_vfs_overlay_mutations_and_map_shared_never_touch_readonly_host_sysroot() {
    let tmp = TempDir::new("cow-overlay");
    let root = tmp.path().join("ro");
    std::fs::create_dir_all(root.join("etc")).expect("mkdir");
    std::fs::write(root.join("etc/host.txt"), b"ORIGINAL").expect("write");

    let mut env = LinuxUserEnv::with_config(&LinuxUserConfig {
        host_fs: HostFsMode::SysrootReadOnly(root.clone()),
        allow_host_fs: true,
        policy: HostFsPolicy::Permitted,
    })
    .expect("ro sysroot");
    env.mount_cow_vfs(CowVfs::new(16 * 1024));
    let mut h = Harness::for_arch(ArchId::X86_64, env);

    let zfd = h.open_x64("/dev/zero", O_RDONLY);
    h.put(BUF_B, &[0xff; 8]);
    assert_eq!(h.sys(X64_READ, &[zfd as u64, BUF_B, 8]), 8);
    assert_eq!(h.get(BUF_B, 8), [0u8; 8]);
    let ufd = h.open_x64("/dev/urandom", O_RDONLY);
    assert_eq!(h.sys(X64_READ, &[ufd as u64, BUF_B, 16]), 16);

    // Copy-up + MAP_SHARED writeback on munmap; host disk stays untouched!
    let fd = h.open_x64("/etc/host.txt", O_RDWR);
    let m = h.sys(X64_MMAP, &[0, 4096, PROT_RW, MAP_SHARED, fd as u64, 0]);
    h.put(m as u64, b"MUTATED!");
    assert_eq!(h.sys(X64_MUNMAP, &[m as u64, 4096]), 0);
    assert_eq!(
        h.env.read_guest_file("/etc/host.txt").as_deref(),
        Some(&b"MUTATED!"[..])
    );
    assert_eq!(
        std::fs::read(root.join("etc/host.txt")).expect("host"),
        b"ORIGINAL"
    );

    h.put_cstr(BUF_A, "/work");
    assert_eq!(h.sys(X64_MKDIR, &[BUF_A, 0o755]), 0);
    assert_eq!(h.sys(X64_CHDIR, &[BUF_A]), 0);
    assert!(h.sys(X64_GETCWD, &[BUF_B, 64]) > 0);
    assert_eq!(h.get(BUF_B, 6), b"/work\0");

    let fa = h.open_x64("a.txt", O_RDWR | O_CREAT | O_APPEND);
    h.put(BUF_B, b"alpha");
    assert_eq!(h.sys(X64_WRITE, &[fa as u64, BUF_B, 5]), 5);
    assert_eq!(h.sys(X64_CLOSE, &[fa as u64]), 0);
    assert_eq!(h.sys(X64_CHMOD, &[BUF_A, 0o600]), 0);
    assert_eq!(h.sys(X64_TRUNCATE, &[BUF_A, 3]), 0);
    assert_eq!(
        h.env.read_guest_file("/work/a.txt").as_deref(),
        Some(&b"alp"[..])
    );
    assert_eq!(h.sys(X64_UTIMENSAT, &[AT_FDCWD, BUF_A, 0, 0]), 0);

    let fb = h.open_x64("b.txt", O_RDWR | O_CREAT);
    h.put(BUF_C, b"beta");
    assert_eq!(h.sys(X64_WRITE, &[fb as u64, BUF_C, 4]), 4);
    assert_eq!(h.sys(X64_CLOSE, &[fb as u64]), 0);
    h.put_cstr(BUF_A, "a.txt");
    h.put_cstr(BUF_B, "b.txt");
    assert_eq!(
        h.sys(X64_RENAMEAT2, &[AT_FDCWD, BUF_A, AT_FDCWD, BUF_B, 1]),
        EEXIST
    );
    assert_eq!(
        h.sys(X64_RENAMEAT2, &[AT_FDCWD, BUF_A, AT_FDCWD, BUF_B, 2]),
        0
    );
    assert_eq!(
        h.env.read_guest_file("/work/a.txt").as_deref(),
        Some(&b"beta"[..])
    );
    assert_eq!(
        h.env.read_guest_file("/work/b.txt").as_deref(),
        Some(&b"alp"[..])
    );

    h.put_cstr(BUF_C, "/work/sym");
    assert_eq!(h.sys(X64_SYMLINK, &[BUF_A, BUF_C]), 0);
    assert_eq!(h.sys(X64_READLINK, &[BUF_C, BUF_D, 64]), 5);
    assert_eq!(h.get(BUF_D, 5), b"a.txt");
    h.put_cstr(BUF_D, "/etc/host.txt");
    assert_eq!(h.sys(X64_UNLINK, &[BUF_D]), 0);
    assert_eq!(h.sys(X64_NEWFSTATAT, &[AT_FDCWD, BUF_D, BUF_B, 0]), ENOENT);
    assert!(root.join("etc/host.txt").exists());

    let fh = h.open_x64("/work/huge", O_WRONLY | O_CREAT);
    assert_eq!(h.sys(X64_FTRUNCATE, &[fh as u64, 32 * 1024]), ENOSPC);

    // MAP_SHARED writeback on process exit!
    let fe = h.open_x64("/work/a.txt", O_RDWR);
    let me = h.sys(X64_MMAP, &[0, 4096, PROT_RW, MAP_SHARED, fe as u64, 0]);
    h.put(me as u64, b"EXIT");
    assert_eq!(h.sys_res(X64_EXIT, &[0]).expect("exit ok"), Some(0));
    assert_eq!(
        h.env.read_guest_file("/work/a.txt").as_deref(),
        Some(&b"EXIT"[..])
    );
}

#[test]
fn host_rw_sysroot_confined_mutations_and_escape_rejection() {
    let tmp = TempDir::new("rw-host");
    let root = tmp.path().join("sysroot");
    std::fs::create_dir_all(&root).expect("mkdir");
    std::fs::write(tmp.path().join("outside.txt"), b"KEEP").expect("outside");

    let env = LinuxUserEnv::with_config(&LinuxUserConfig {
        host_fs: HostFsMode::SysrootReadWrite(root.clone()),
        allow_host_fs: true,
        policy: HostFsPolicy::Permitted,
    })
    .expect("rw sysroot");
    let mut h = Harness::for_arch(ArchId::X86_64, env);

    h.put_cstr(BUF_A, "/sub");
    assert_eq!(h.sys(X64_MKDIR, &[BUF_A, 0o755]), 0);
    assert!(root.join("sub").is_dir());

    let fd = h.open_x64("/sub/f1", O_RDWR | O_CREAT | O_TRUNC);
    h.put(BUF_B, b"hello-rw");
    assert_eq!(h.sys(X64_WRITE, &[fd as u64, BUF_B, 8]), 8);
    assert_eq!(h.sys(X64_FTRUNCATE, &[fd as u64, 5]), 0);
    assert_eq!(h.sys(X64_CLOSE, &[fd as u64]), 0);
    assert_eq!(std::fs::read(root.join("sub/f1")).expect("read"), b"hello");

    h.put_cstr(BUF_B, "/sub/f2");
    assert_eq!(h.sys(X64_RENAME, &[BUF_A, BUF_B]), 0);
    assert_eq!(h.sys(X64_UNLINKAT, &[AT_FDCWD, BUF_B, 0]), 0);
    h.put_cstr(BUF_A, "/sub");
    assert_eq!(h.sys(X64_RMDIR, &[BUF_A]), 0);
    assert!(!root.join("sub").exists());

    h.put_cstr(BUF_A, "/../../outside.txt");
    assert_eq!(h.sys(X64_UNLINK, &[BUF_A]), ENOENT);
    assert_eq!(
        std::fs::read(tmp.path().join("outside.txt")).expect("keep"),
        b"KEEP"
    );
}

// ============================================================================================
// 6. OCI / Rootfs Tarball Loading & Tar-Slip / Bomb Rejection
// ============================================================================================

#[test]
fn rootfs_tar_gz_and_oci_whiteouts_and_adversarial_rejections() {
    let plain = build_tar(&[
        ("etc/", tar::EntryType::Directory, b"", None),
        ("etc/motd", tar::EntryType::Regular, b"hello-tar\n", None),
        (
            "etc/motd_link",
            tar::EntryType::Symlink,
            b"",
            Some("/etc/motd"),
        ),
    ]);
    let tmp = TempDir::new("tarpath");
    let tar_path = tmp.path().join("rootfs.tar.gz");
    std::fs::write(&tar_path, gzip(&plain)).expect("write");
    let (vfs, rep) = load_rootfs_tar_path(&tar_path, 1024 * 1024).expect("load tar.gz");
    assert_eq!((rep.files_loaded, rep.symlinks_loaded), (1, 1));
    assert_eq!(
        vfs.read_file("/etc/motd_link").as_deref(),
        Some(&b"hello-tar\n"[..])
    );
    assert!(vfs.exists("/dev/null") && vfs.exists("/dev/urandom"));

    // Multi-layer Docker manifest.json + whiteouts + OCI runtime config.
    let l1 = gzip(&build_tar(&[
        ("app/old.txt", tar::EntryType::Regular, b"remove-me", None),
        ("app/keep.txt", tar::EntryType::Regular, b"keep", None),
        ("cache/stale.dat", tar::EntryType::Regular, b"stale", None),
    ]));
    let l2 = build_tar(&[
        ("app/.wh.old.txt", tar::EntryType::Regular, b"", None),
        ("cache/.wh..wh..opq", tar::EntryType::Regular, b"", None),
        ("cache/fresh.dat", tar::EntryType::Regular, b"fresh", None),
    ]);
    let cfg = br#"{"config":{"Entrypoint":["/bin/app"],"Cmd":["--run"],"Env":["A=1"],"WorkingDir":"/app"}}"#;
    let mani = br#"[{"Config":"config.json","Layers":["l1.tar.gz","l2.tar"]}]"#;
    let oci = build_tar(&[
        ("manifest.json", tar::EntryType::Regular, mani, None),
        ("config.json", tar::EntryType::Regular, cfg, None),
        ("l1.tar.gz", tar::EntryType::Regular, &l1, None),
        ("l2.tar", tar::EntryType::Regular, &l2, None),
    ]);
    let (oci_vfs, oci_rep) = load_rootfs_tar(&oci, 4 * 1024 * 1024).expect("load oci");
    assert_eq!((oci_rep.layers_unpacked, oci_rep.whiteouts_applied), (2, 2));
    assert_eq!(oci_rep.oci_entrypoint, vec!["/bin/app"]);
    assert_eq!(oci_rep.oci_workdir.as_deref(), Some("/app"));
    assert_eq!(oci_vfs.read_file("/app/old.txt"), None);
    assert_eq!(
        oci_vfs.read_file("/app/keep.txt").as_deref(),
        Some(&b"keep"[..])
    );
    assert_eq!(oci_vfs.read_file("/cache/stale.dat"), None);
    assert_eq!(
        oci_vfs.read_file("/cache/fresh.dat").as_deref(),
        Some(&b"fresh"[..])
    );

    // OCI Image Layout (index.json + oci-layout + blobs/sha256/...).
    let idx = br#"{"manifests":[{"digest":"sha256:aaaa"}]}"#;
    let mblob = br#"{"layers":[{"digest":"sha256:bbbb"}]}"#;
    let oci_layout = build_tar(&[
        (
            "oci-layout",
            tar::EntryType::Regular,
            br#"{"imageLayoutVersion":"1.0.0"}"#,
            None,
        ),
        ("index.json", tar::EntryType::Regular, idx, None),
        ("blobs/sha256/aaaa", tar::EntryType::Regular, mblob, None),
        ("blobs/sha256/bbbb", tar::EntryType::Regular, &l1, None),
    ]);
    let (lvfs, lrep) = load_rootfs_tar(&oci_layout, 4 * 1024 * 1024).expect("load oci layout");
    assert_eq!(lrep.layers_unpacked, 1);
    assert_eq!(
        lvfs.read_file("/app/keep.txt").as_deref(),
        Some(&b"keep"[..])
    );

    // Adversarial tarballs: `../`, leading `/`, escaping symlink, symlink-then-write, gzip bomb.
    let bad_dotdot = build_tar(&[("../escape", tar::EntryType::Regular, b"pwn", None)]);
    assert!(matches!(
        load_rootfs_tar(&bad_dotdot, 1 << 20),
        Err(VfsError::PathTraversal { .. })
    ));

    let bad_abs = build_tar(&[("/etc/cron.d/pwn", tar::EntryType::Regular, b"pwn", None)]);
    assert!(matches!(
        load_rootfs_tar(&bad_abs, 1 << 20),
        Err(VfsError::PathTraversal { .. })
    ));

    let bad_sym = build_tar(&[(
        "a/link",
        tar::EntryType::Symlink,
        b"",
        Some("../../../etc/passwd"),
    )]);
    assert!(matches!(
        load_rootfs_tar(&bad_sym, 1 << 20),
        Err(VfsError::SymlinkEscape { .. })
    ));

    let bad_sw = build_tar(&[
        ("link", tar::EntryType::Symlink, b"", Some("/etc")),
        ("link/pwn", tar::EntryType::Regular, b"owned", None),
    ]);
    assert!(matches!(
        load_rootfs_tar(&bad_sw, 1 << 20),
        Err(VfsError::SymlinkEscape { .. })
    ));

    let big = vec![b'A'; 64 * 1024];
    let bomb = gzip(&build_tar(&[(
        "bomb.bin",
        tar::EntryType::Regular,
        &big,
        None,
    )]));
    assert!(matches!(
        load_rootfs_tar(&bomb, 8 * 1024),
        Err(VfsError::QuotaExceeded { .. })
    ));
}

// ============================================================================================
// 7. Cooperative fork + pipe2 + dup2 + execve/execveat + #! shebang + wait4/waitid
// ============================================================================================

#[test]
fn shebang_execve_execveat_and_cooperative_fork_pipe_dup2_waitid() {
    assert!(is_shebang_script(b"#!/bin/sh -e\necho hi\n"));
    assert_eq!(
        parse_shebang(b"#!/bin/sh -e\necho hi\n"),
        Some(("/bin/sh".to_string(), Some("-e".to_string())))
    );

    let elf = minimal_x64_elf(&[0x90, 0x90, 0x90, 0x90]);
    let tar = build_tar(&[
        ("bin/interp", tar::EntryType::Regular, &elf, None),
        (
            "app/run.sh",
            tar::EntryType::Regular,
            b"#!/bin/interp -x\nbody\n",
            None,
        ),
    ]);
    let mut env = LinuxUserEnv::new();
    env.load_rootfs_tar(&tar, 4 * 1024 * 1024)
        .expect("load rootfs");

    let isa = x64_isa();
    let (mut cpu, mut mmu) = (CpuState::new(&isa), SoftMmu::new());
    let script = env.read_guest_file("/app/run.sh").expect("read script");
    let rep = env
        .load_elf_executable(
            &mut cpu,
            &mut mmu,
            &isa,
            &ElfExecRequest {
                image: &script,
                argv: &["/app/run.sh", "arg1"],
                envp: &[],
            },
        )
        .expect("load shebang");
    assert_eq!(rep.initial_pc, 0x40_1000);
    assert_eq!(
        mmu.read_int(Address::new(RAM, rep.initial_sp), 8, Endianness::Little)
            .expect("argc"),
        4
    );

    // Cooperative fork + pipe2(O_CLOEXEC) + dup2(pw, 1) + parent reads BEFORE waitid!
    let mut h = Harness::for_arch(ArchId::X86_64, env);
    assert_eq!(h.sys(X64_PIPE2, &[BUF_A, O_CLOEXEC]), 0);
    let (pr, pw) = (h.u32_at(BUF_A) as u64, h.u32_at(BUF_A + 4) as u64);
    let cpid = h.sys(X64_FORK, &[]);
    assert!(cpid > 1000);
    assert_eq!(h.sys(X64_CLOSE, &[pw]), 0);
    assert_eq!(h.sys_res(X64_READ, &[pr, BUF_B, 32]).expect("yield"), None);
    assert_eq!(h.cpu.get_reg(&h.isa, "RAX").expect("child rax"), 0);
    assert_eq!(h.sys(X64_CLOSE, &[pr]), 0);
    assert_eq!(h.sys(X64_DUP2, &[pw, 1]), 1);
    assert_eq!(h.sys(X64_CLOSE, &[pw]), 0);
    h.put(BUF_C, b"from-child-pipe");
    assert_eq!(h.sys(X64_WRITE, &[1, BUF_C, 15]), 15);
    assert!(h.env.stdout().is_empty());
    assert_eq!(h.sys_res(X64_EXIT, &[42]).expect("resume parent"), None);
    assert_eq!(h.sys(X64_READ, &[pr, BUF_B, 32]), 15);
    assert_eq!(h.get(BUF_B, 15), b"from-child-pipe");
    assert_eq!(h.sys(X64_WAITID, &[1, cpid as u64, BUF_D, 4]), 0);
    assert_eq!(
        (h.u32_at(BUF_D), h.u32_at(BUF_D + 16), h.u32_at(BUF_D + 24)),
        (17, cpid as u32, 42)
    );

    // execveat closes O_CLOEXEC `pr` while keeping non-cloexec dup3 fd 10!
    assert_eq!(h.sys(X64_DUP3, &[pr, 10, 0]), 10);
    h.put_cstr(BUF_A, "/app/run.sh");
    h.set_u64(BUF_B, BUF_A);
    h.set_u64(BUF_B + 8, 0);
    h.set_u64(BUF_C, 0);
    assert_eq!(
        h.sys_res(X64_EXECVEAT, &[AT_FDCWD, BUF_A, BUF_B, BUF_C, 0])
            .expect("execveat"),
        None
    );
    assert_eq!(h.cpu.pc.offset, 0x40_1000);
    assert_eq!(h.sys(X64_CLOSE, &[pr]), EBADF);
    assert_eq!(h.sys(X64_CLOSE, &[10]), 0);
    // `execveat` replaced the guest address space; remap scratch buffer for a chained `execve`.
    h.mmu
        .map_range(
            Address::new(RAM, BUF_A),
            0x4_0000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("remap scratch");
    h.put_cstr(BUF_A, "/bin/interp");
    h.set_u64(BUF_B, BUF_A);
    h.set_u64(BUF_B + 8, 0);
    h.set_u64(BUF_C, 0);
    assert_eq!(
        h.sys_res(X64_EXECVE, &[BUF_A, BUF_B, BUF_C])
            .expect("execve"),
        None
    );
    assert_eq!(h.cpu.pc.offset, 0x40_1000);
}

// ============================================================================================
// 8. Hard UntrustedLimits enforcement (RAM, FDs, procs, output, steps, wall-clock timeout)
// ============================================================================================

struct SpinDecoder(IsaInfo);

impl Decoder for SpinDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.0
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0u8; 32]
    }

    fn decode(
        &self,
        addr: Address,
        _bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let target = gndli_core::Varnode::new(addr.space, addr.offset, 8).expect("varnode");
        Ok(DecodedInst {
            addr,
            len: 2,
            mnemonic: "JMP".to_string(),
            operands_text: ".".to_string(),
            ops: vec![PcodeInst {
                op: PcodeOp::Branch,
                output: None,
                inputs: vec![target],
                target_space: None,
                user_op: None,
            }],
            next_context: ctx,
            context_commits: Vec::new(),
            delay_slot_bytes: 0,
        })
    }
}

#[test]
fn untrusted_limits_enforce_ram_fds_procs_output_steps_and_timeout() {
    let mut limits = UntrustedLimits::secure_default();
    limits.max_ram_bytes = Some(640 * 1024);
    limits.max_fds = 5;
    limits.max_procs = 2;
    limits.max_output_bytes = 10;
    limits.max_steps = Some(100);

    let mut env = LinuxUserEnv::new();
    env.set_limits(limits);
    env.mount_cow_vfs(CowVfs::new(4096));
    let mut h = Harness::for_arch(ArchId::X86_64, env);

    assert_eq!(
        h.sys(
            X64_MMAP,
            &[0, 512 * 1024, PROT_RW, MAP_PRIV_ANON, u64::MAX, 0]
        ),
        ENOMEM
    );
    let cur_brk = h.sys(X64_BRK, &[0]);
    assert_eq!(h.sys(X64_BRK, &[(cur_brk as u64) + 512 * 1024]), cur_brk);

    assert!(h.sys(X64_EVENTFD2, &[0, 0]) >= 3);
    assert!(h.sys(X64_EVENTFD2, &[0, 0]) >= 3);
    assert_eq!(h.sys(X64_EVENTFD2, &[0, 0]), EMFILE);

    assert!(h.sys(X64_FORK, &[]) > 1000);
    assert_eq!(h.sys(X64_FORK, &[]), EAGAIN);

    h.put(BUF_A, b"12345678");
    assert_eq!(h.sys(X64_WRITE, &[1, BUF_A, 8]), 8);
    let flood = h.sys_res(X64_WRITE, &[1, BUF_A, 8]);
    assert!(matches!(flood, Err(EmuExit::HostTrap(ref m)) if m.contains("output limit")));
    assert_eq!(h.env.stdout(), b"1234567812");

    h.cpu.icount = 500;
    assert_eq!(h.sys_res(X64_GETPID, &[]), Err(EmuExit::StepLimit));

    h.cpu.icount = 0;
    limits.max_steps = None;
    h.env.set_limits(limits);
    assert_eq!(h.sys(X64_WAIT4, &[99999, 0, 1]), ECHILD);

    // Zero-syscall infinite loop stopped by both `max_steps` and wall-clock `timeout_ms`!
    let dec: Arc<dyn Decoder> = Arc::new(SpinDecoder(x64_isa()));
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x1000,
            PagePerm::RX | PagePerm::INIT,
        )
        .expect("map spin");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM, 0x1000), &[0xeb, 0xfe], true)
        .expect("write spin");
    emu.set_pc(Address::new(RAM, 0x1000));

    let step_lim = UntrustedLimits {
        max_steps: Some(250),
        timeout_ms: None,
        ..UntrustedLimits::default()
    };
    assert_eq!(
        run_emulator_with_limits(&mut emu, &step_lim, None),
        EmuExit::StepLimit
    );
    assert_eq!(emu.icount(), 250);

    let time_lim = UntrustedLimits {
        max_steps: None,
        timeout_ms: Some(15),
        ..UntrustedLimits::default()
    };
    let exit = run_emulator_with_limits(&mut emu, &time_lim, None);
    assert!(matches!(exit, EmuExit::HostTrap(ref m) if m.contains("timeout exceeded")));
}

// ============================================================================================
// 9. Adversarial security & DoS regression tests (Wave 23 audit findings #1-#8)
// ============================================================================================

struct PayloadCaptureHook {
    seen_len: usize,
}

impl gndli_emu::SyscallHook for PayloadCaptureHook {
    fn on_mock_net(&mut self, ev: &gndli_emu::MockNetEvent) -> gndli_emu::MockNetAction {
        if let gndli_emu::MockNetEvent::Send { data, .. } = ev {
            self.seen_len = data.len();
        }
        gndli_emu::MockNetAction::Continue
    }
}

#[test]
fn audit_epoll_cycles_align_overflow_clone_cap_and_waitid_regressions() {
    const ENOTDIR: i64 = -20;
    const EINVAL: i64 = -22;
    const ELOOP: i64 = -40;
    const X64_MPROTECT: u64 = 10;
    const X64_CLONE: u64 = 56;
    const CLONE_VM_THREAD: u64 = 0x1_0100;

    let mut env = LinuxUserEnv::new();
    let mut lim = UntrustedLimits::secure_default();
    lim.max_procs = 3;
    env.set_limits(lim);
    env.set_syscall_trace_limit(64);
    env.mount_cow_vfs(CowVfs::new(4096));
    let mut h = Harness::for_arch(ArchId::X86_64, env);

    // 1. Epoll 2-node cycle rejected with ELOOP and >5 nesting depth rejected with EINVAL.
    let ep1 = h.sys(X64_EPOLL_CREATE1, &[0]);
    let ep2 = h.sys(X64_EPOLL_CREATE1, &[0]);
    h.set_u32(BUF_A, EPOLLIN);
    h.set_u64(BUF_A + 4, 1);
    assert_eq!(
        h.sys(
            X64_EPOLL_CTL,
            &[ep1 as u64, EPOLL_CTL_ADD, ep2 as u64, BUF_A]
        ),
        0
    );
    assert_eq!(
        h.sys(
            X64_EPOLL_CTL,
            &[ep2 as u64, EPOLL_CTL_ADD, ep1 as u64, BUF_A]
        ),
        ELOOP
    );
    assert_eq!(h.sys(X64_EPOLL_WAIT, &[ep1 as u64, BUF_B, 4, 0]), 0);

    let mut chain = Vec::new();
    for _ in 0..7 {
        chain.push(h.sys(X64_EPOLL_CREATE1, &[0]));
    }
    for i in 0..5 {
        assert_eq!(
            h.sys(
                X64_EPOLL_CTL,
                &[chain[i] as u64, EPOLL_CTL_ADD, chain[i + 1] as u64, BUF_A]
            ),
            0
        );
    }
    assert_eq!(
        h.sys(
            X64_EPOLL_CTL,
            &[chain[5] as u64, EPOLL_CTL_ADD, chain[6] as u64, BUF_A]
        ),
        EINVAL
    );
    assert_eq!(h.sys(X64_EPOLL_WAIT, &[chain[0] as u64, BUF_B, 4, 0]), 0);

    // 2. Guest-controlled u64::MAX page-alignment overflow never panics across mmap/munmap/mprotect/msync/brk.
    let ffd = h.open_x64("/tmp/align.bin", O_RDWR | O_CREAT);
    assert_eq!(
        h.sys(
            X64_MMAP,
            &[0, u64::MAX, PROT_RW, MAP_PRIV_ANON, u64::MAX, 0]
        ),
        ENOMEM
    );
    assert_eq!(
        h.sys(X64_MMAP, &[0, u64::MAX, PROT_RW, MAP_SHARED, ffd as u64, 0]),
        ENOMEM
    );
    assert!(h.sys(X64_MUNMAP, &[0x1000, u64::MAX]) < 0);
    assert!(h.sys(X64_MPROTECT, &[0x1000, u64::MAX, PROT_RW]) < 0);
    assert_eq!(h.sys(X64_MSYNC, &[0x1000, u64::MAX, 4]), ENOMEM);
    let brk0 = h.sys(X64_BRK, &[0]);
    assert_eq!(h.sys(X64_BRK, &[u64::MAX]), brk0);

    // 3. clone(CLONE_VM | CLONE_THREAD) respects `max_procs` (3 total -> 2 spawns then EAGAIN).
    assert!(h.sys(X64_CLONE, &[CLONE_VM_THREAD, BUF_B, 0, 0, 0]) > 1000);
    assert!(h.sys(X64_CLONE, &[CLONE_VM_THREAD, BUF_B, 0, 0, 0]) > 1000);
    assert_eq!(h.sys(X64_CLONE, &[CLONE_VM_THREAD, BUF_B, 0, 0, 0]), EAGAIN);

    // 8a. waitid invalid idtype returns EINVAL and flows through syscall_trace.
    assert_eq!(h.sys(X64_WAITID, &[99, 0, BUF_A, 4]), EINVAL);
    assert!(
        h.env
            .syscall_trace()
            .iter()
            .any(|e| e.name == "waitid" && e.ret == EINVAL)
    );

    // 8b. CowVfs rename rejects nonexistent or non-directory destination parent cleanly.
    h.put_cstr(BUF_A, "/tmp/align.bin");
    h.put_cstr(BUF_B, "/no_such_dir/moved");
    assert_eq!(h.sys(X64_RENAME, &[BUF_A, BUF_B]), ENOENT);
    h.put_cstr(BUF_C, "/tmp/align.bin/child");
    assert_eq!(h.sys(X64_RENAME, &[BUF_A, BUF_C]), ENOTDIR);
}

#[test]
fn audit_vfs_inode_quota_mock_net_caps_tar_whiteouts_and_socketpair_sandbox() {
    const EMSGSIZE: i64 = -90;

    // 4. CowVfs metadata/path/whiteout accounting stops empty-dir, 0-byte-file, and whiteout floods.
    let mut env = LinuxUserEnv::new();
    env.mount_cow_vfs(CowVfs::new(2048));
    let mut h = Harness::for_arch(ArchId::X86_64, env);
    let long_seg = "x".repeat(200);
    let mut hit_dir_enospc = false;
    for i in 0..32 {
        let p = format!("/d_{i}_{long_seg}");
        h.put_cstr(BUF_A, &p);
        if h.sys(X64_MKDIR, &[BUF_A, 0o755]) == ENOSPC {
            hit_dir_enospc = true;
            break;
        }
    }
    assert!(hit_dir_enospc, "mkdir metadata flood must hit ENOSPC");

    let mut env2 = LinuxUserEnv::new();
    env2.mount_cow_vfs(CowVfs::new(2048));
    let mut h2 = Harness::for_arch(ArchId::X86_64, env2);
    let mut hit_file_enospc = false;
    for i in 0..32 {
        let p = format!("/f_{i}_{long_seg}");
        if h2.open_x64(&p, O_WRONLY | O_CREAT) == ENOSPC {
            hit_file_enospc = true;
            break;
        }
    }
    assert!(hit_file_enospc, "0-byte file inode flood must hit ENOSPC");

    let mut env3 = LinuxUserEnv::new();
    for i in 0..32 {
        let p = format!("/ghost_{i}_{long_seg}");
        env3.register_guest_file(&p, Vec::new());
    }
    env3.mount_cow_vfs(CowVfs::new(2048));
    let mut h3 = Harness::for_arch(ArchId::X86_64, env3);
    let mut hit_wh_enospc = false;
    for i in 0..32 {
        let p = format!("/ghost_{i}_{long_seg}");
        h3.put_cstr(BUF_A, &p);
        if h3.sys(X64_UNLINK, &[BUF_A]) == ENOSPC {
            hit_wh_enospc = true;
            break;
        }
    }
    assert!(hit_wh_enospc, "whiteout tombstone flood must hit ENOSPC");

    // 5. Mock UDP single-dgram EMSGSIZE (>65535), dgram queue byte cap (EAGAIN), and event cap.
    let hook = Arc::new(std::sync::Mutex::new(PayloadCaptureHook { seen_len: 0 }));
    let mut nenv = LinuxUserEnv::new();
    nenv.set_net_mode(gndli_emu::LinuxNetMode::Mock)
        .expect("mock");
    nenv.set_syscall_hook(Some(hook.clone()));
    let mut nh = Harness::for_arch(ArchId::X86_64, nenv);
    let u1 = nh.sys(X64_SOCKET, &[AF_INET, SOCK_DGRAM, 0]);
    let u2 = nh.sys(X64_SOCKET, &[AF_INET, SOCK_DGRAM, 0]);
    let uport = nh.bind_loopback(X64_BIND, X64_GETSOCKNAME, u1);
    nh.put(BUF_B, &sockaddr_in([127, 0, 0, 1], uport));
    assert_eq!(
        nh.sys(X64_SENDTO, &[u2 as u64, BUF_A, 70_000, 0, BUF_B, 16]),
        EMSGSIZE
    );
    let mut hit_dgram_cap = false;
    for _ in 0..32 {
        if nh.sys(X64_SENDTO, &[u2 as u64, BUF_A, 60_000, 0, BUF_B, 16]) == EAGAIN {
            hit_dgram_cap = true;
            break;
        }
    }
    assert!(hit_dgram_cap, "UDP dgram queue byte cap must hit EAGAIN");
    // Hook still sees full 8 KiB payload while recorded MockNetEvent::Send is capped at 4 KiB.
    assert_eq!(nh.sys(X64_SOCKETPAIR, &[AF_UNIX, SOCK_STREAM, 0, BUF_C]), 0);
    let p0 = nh.u32_at(BUF_C) as u64;
    assert_eq!(nh.sys(X64_SENDTO, &[p0, BUF_A, 8_192, 0, 0, 0]), 8_192);
    assert_eq!(hook.lock().expect("hook").seen_len, 8_192);
    let last_send = nh
        .env
        .mock_net_events()
        .iter()
        .rev()
        .find_map(|e| match e {
            gndli_emu::MockNetEvent::Send { data, .. } => Some(data.len()),
            _ => None,
        })
        .expect("recorded send");
    assert!(last_send <= 4_096);

    // 6a. Repeated-path gzip bomb hitting BoundedStream returns VfsError::QuotaExceeded!
    let chunk = vec![b'Z'; 4096];
    let entries: Vec<(&str, tar::EntryType, &[u8], Option<&str>)> = (0..1_200)
        .map(|_| ("same.txt", tar::EntryType::Regular, chunk.as_slice(), None))
        .collect();
    let repeat_bomb = gzip(&build_tar(&entries));
    assert!(matches!(
        load_rootfs_tar(&repeat_bomb, 16 * 1024),
        Err(VfsError::QuotaExceeded { .. })
    ));

    // 6b. OCI whiteouts `.wh..` and `.wh...` rejected as PathTraversal (never wipe parent).
    let base_layer = build_tar(&[
        ("a/keep.txt", tar::EntryType::Regular, b"safe", None),
        ("a/b/item.txt", tar::EntryType::Regular, b"x", None),
    ]);
    for bad_wh in ["a/b/.wh...", "a/b/.wh.."] {
        let evil_layer = build_tar(&[(bad_wh, tar::EntryType::Regular, b"", None)]);
        let mani = br#"[{"Layers":["l1.tar","l2.tar"]}]"#;
        let bundle = build_tar(&[
            ("manifest.json", tar::EntryType::Regular, mani, None),
            ("l1.tar", tar::EntryType::Regular, &base_layer, None),
            ("l2.tar", tar::EntryType::Regular, &evil_layer, None),
        ]);
        assert!(matches!(
            load_rootfs_tar(&bundle, 1024 * 1024),
            Err(VfsError::PathTraversal { .. })
        ));
    }

    // 7. Defense-in-depth: sys_socketpair fails closed with EACCES when Host + secure.
    let mut senv = LinuxUserEnv::new();
    senv.set_net_mode(gndli_emu::LinuxNetMode::Host)
        .expect("host");
    senv.set_secure(true);
    let mut sh = Harness::for_arch(ArchId::X86_64, senv);
    assert_eq!(
        sh.sys(X64_SOCKETPAIR, &[AF_UNIX, SOCK_STREAM, 0, BUF_A]),
        EACCES
    );
}

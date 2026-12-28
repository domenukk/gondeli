// SPDX-License-Identifier: MIT OR Apache-2.0
//! Live subprocess integration tests for `gndli-sandbox-launch`.
//!
//! Every confinement check executes inside a freshly spawned child process so the test runner
//! itself is never sandboxed.

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod linux_tests {
    use core::ptr;
    use std::collections::BTreeSet;
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Output};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use gndli_sandbox_launch::{EXIT_OK, EXIT_RUNTIME, EXIT_USAGE, SandboxPolicy, apply_sandbox};

    const HELPER_ENV: &str = "GNDLI_SBX_TEST_MODE";
    const ARG_A_ENV: &str = "GNDLI_SBX_ARG_A";
    const ARG_B_ENV: &str = "GNDLI_SBX_ARG_B";
    const ARG_C_ENV: &str = "GNDLI_SBX_ARG_C";
    const SECRET_ENV: &str = "GNDLI_SBX_SHOULD_NOT_LEAK";
    const HELPER_TEST_NAME: &str = "linux_tests::subprocess_probe_dispatch";

    static DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    fn launcher_bin() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_gndli-sandbox-launch"))
    }

    fn make_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0u128, |d| d.as_nanos());
        let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "gndli_sbx_it_{tag}_{}_{seq}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn system_lib_ro_dirs() -> BTreeSet<PathBuf> {
        let mut dirs = BTreeSet::new();
        for cand in [
            "/usr/lib",
            "/usr/lib64",
            "/lib",
            "/lib64",
            "/etc/ld.so.cache",
        ] {
            if let Ok(canon) = fs::canonicalize(cand) {
                dirs.insert(canon);
            }
        }
        dirs
    }

    fn host_page_size() -> usize {
        // SAFETY: `sysconf(_SC_PAGESIZE)` takes no pointers and is always safe to call.
        let raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        assert!(raw > 0, "sysconf(_SC_PAGESIZE) failed: {raw}");
        raw as usize
    }

    fn spawn_sandboxed_helper(
        mode: &str,
        extra_flags: &[String],
        env_args: &[(&str, &str)],
    ) -> Output {
        let test_exe = fs::canonicalize(std::env::current_exe().expect("current_exe"))
            .expect("canonicalize test_exe");
        let mut cmd = Command::new(launcher_bin());
        cmd.env(SECRET_ENV, "top-secret-value");
        for sys_dir in system_lib_ro_dirs() {
            cmd.arg("--ro").arg(sys_dir);
        }
        cmd.arg("--ro").arg(&test_exe);
        cmd.args(extra_flags);
        cmd.arg("--setenv").arg(format!("{HELPER_ENV}={mode}"));
        for &(k, v) in env_args {
            cmd.arg("--setenv").arg(format!("{k}={v}"));
        }
        cmd.arg("--")
            .arg(&test_exe)
            .arg("--exact")
            .arg(HELPER_TEST_NAME)
            .arg("--nocapture");
        cmd.output().expect("spawn gndli-sandbox-launch")
    }

    fn assert_helper_ok(out: &Output, mode: &str) {
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let marker = format!("PROBE_OK:{mode}");
        assert!(
            out.status.success() && stdout.contains(&marker),
            "helper `{mode}` failed: status={:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            out.status
        );
    }

    #[test]
    fn subprocess_probe_dispatch() {
        let Ok(mode) = std::env::var(HELPER_ENV) else {
            return;
        };
        match mode.as_str() {
            "fs_ro_rw_and_unlisted" => {
                assert!(
                    std::env::var_os(SECRET_ENV).is_none(),
                    "unlisted parent env var leaked into sandboxed child"
                );
                assert_eq!(std::env::current_dir().expect("cwd"), Path::new("/"));

                let ro_file = PathBuf::from(std::env::var(ARG_A_ENV).expect("ARG_A"));
                let rw_dir = PathBuf::from(std::env::var(ARG_B_ENV).expect("ARG_B"));
                let secret_file = PathBuf::from(std::env::var(ARG_C_ENV).expect("ARG_C"));

                // `--ro` allows reading and denies writing with EACCES.
                let data = fs::read_to_string(&ro_file).expect("read --ro file");
                assert_eq!(data, "hello-ro");
                let write_err = OpenOptions::new()
                    .write(true)
                    .open(&ro_file)
                    .expect_err("write to --ro file must fail");
                assert_eq!(
                    write_err.raw_os_error(),
                    Some(libc::EACCES),
                    "err={write_err}"
                );
                let trunc_err = OpenOptions::new()
                    .write(true)
                    .truncate(true)
                    .open(&ro_file)
                    .expect_err("truncate on --ro file must fail");
                assert_eq!(trunc_err.raw_os_error(), Some(libc::EACCES));

                // `--rw` allows creating, writing, renaming, reading, and removing files,
                // and denies creating symlinks.
                let tmp_out = rw_dir.join("out.tmp");
                let final_out = rw_dir.join("out.txt");
                let mut f = fs::File::create(&tmp_out).expect("create in --rw dir");
                f.write_all(b"written-ok").expect("write in --rw dir");
                drop(f);
                fs::rename(&tmp_out, &final_out).expect("rename in --rw dir");
                assert_eq!(
                    fs::read_to_string(&final_out).expect("read back"),
                    "written-ok"
                );
                let sym_err = std::os::unix::fs::symlink(&final_out, rw_dir.join("link"))
                    .expect_err("symlink creation in --rw dir must fail");
                assert_eq!(sym_err.raw_os_error(), Some(libc::EACCES));

                // Unlisted path read is denied with EACCES.
                let unlisted_err =
                    fs::read(&secret_file).expect_err("read of unlisted file must fail");
                assert_eq!(
                    unlisted_err.raw_os_error(),
                    Some(libc::EACCES),
                    "err={unlisted_err}"
                );
            }
            "no_net" => {
                // SAFETY: `socket` takes integer constants and no pointers; on failure returns -1.
                let fd = unsafe { libc::socket(libc::AF_INET, libc::SOCK_STREAM, 0) };
                assert_eq!(fd, -1, "socket(AF_INET) must be denied under --no-net");
                let err = std::io::Error::last_os_error();
                assert_eq!(err.raw_os_error(), Some(libc::EPERM), "err={err}");

                // SAFETY: `socket` takes integer constants and no pointers.
                let ufd = unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_STREAM, 0) };
                assert_eq!(ufd, -1, "socket(AF_UNIX) must be denied under --no-net");
                assert_eq!(
                    std::io::Error::last_os_error().raw_os_error(),
                    Some(libc::EPERM)
                );

                // `recvmsg`/`recvfrom` are also denied to block `SCM_RIGHTS` fd passing over any
                // inherited socket; seccomp intercepts before the kernel inspects fd or pointers.
                // SAFETY: `SYS_recvmsg` with invalid fd `-1` and NULL `msghdr` is intercepted by
                // seccomp (and would return `EBADF`/`EFAULT` otherwise without touching memory).
                let rm = unsafe {
                    libc::syscall(
                        libc::SYS_recvmsg,
                        -1 as libc::c_long,
                        ptr::null_mut::<libc::c_void>(),
                        0 as libc::c_long,
                    )
                };
                assert_eq!(rm, -1, "recvmsg must be denied under --no-net");
                assert_eq!(
                    std::io::Error::last_os_error().raw_os_error(),
                    Some(libc::EPERM)
                );
                // SAFETY: `SYS_recvfrom` with invalid fd `-1` and NULL buffers/length `0`.
                let rf = unsafe {
                    libc::syscall(
                        libc::SYS_recvfrom,
                        -1 as libc::c_long,
                        ptr::null_mut::<libc::c_void>(),
                        0usize,
                        0 as libc::c_long,
                        ptr::null_mut::<libc::c_void>(),
                        ptr::null_mut::<libc::c_void>(),
                    )
                };
                assert_eq!(rf, -1, "recvfrom must be denied under --no-net");
                assert_eq!(
                    std::io::Error::last_os_error().raw_os_error(),
                    Some(libc::EPERM)
                );
            }
            "dangerous_syscalls" => {
                // SAFETY: `ptrace(PTRACE_TRACEME, 0, NULL, NULL)` passes null pointers and is
                // intercepted by seccomp before tracing starts.
                let prc = unsafe {
                    libc::ptrace(
                        libc::PTRACE_TRACEME,
                        0,
                        ptr::null_mut::<libc::c_void>(),
                        ptr::null_mut::<libc::c_void>(),
                    )
                };
                assert_eq!(prc, -1, "ptrace must be denied");
                assert_eq!(
                    std::io::Error::last_os_error().raw_os_error(),
                    Some(libc::EPERM)
                );

                // SAFETY: `unshare(CLONE_NEWUSER)` takes only an integer flag.
                let urc = unsafe { libc::unshare(libc::CLONE_NEWUSER) };
                assert_eq!(urc, -1, "unshare must be denied");
                assert_eq!(
                    std::io::Error::last_os_error().raw_os_error(),
                    Some(libc::EPERM)
                );

                // `clone(CLONE_NEWUSER | SIGCHLD)` must fail with `EPERM`, `clone3` must fail
                // with `ENOSYS` (so glibc falls back to `clone`), and normal threads still work.
                let ns_flags = libc::c_long::from(libc::CLONE_NEWUSER | libc::SIGCHLD);
                // SAFETY: Raw `SYS_clone` with `CLONE_NEWUSER` and NULL stack/tid pointers is
                // denied by seccomp with `EPERM` before creating a child.
                let crc = unsafe {
                    libc::syscall(
                        libc::SYS_clone,
                        ns_flags,
                        ptr::null_mut::<libc::c_void>(),
                        ptr::null_mut::<libc::c_void>(),
                        ptr::null_mut::<libc::c_void>(),
                        0 as libc::c_long,
                    )
                };
                assert_eq!(crc, -1, "clone(CLONE_NEWUSER) must be denied");
                assert_eq!(
                    std::io::Error::last_os_error().raw_os_error(),
                    Some(libc::EPERM)
                );

                // SAFETY: Raw `SYS_clone3` with NULL `cl_args` and size 0 is rejected by seccomp
                // with `ENOSYS` before inspecting arguments.
                let c3rc = unsafe {
                    libc::syscall(libc::SYS_clone3, ptr::null_mut::<libc::c_void>(), 0usize)
                };
                assert_eq!(c3rc, -1, "clone3 must return ENOSYS");
                assert_eq!(
                    std::io::Error::last_os_error().raw_os_error(),
                    Some(libc::ENOSYS)
                );

                let joined = std::thread::spawn(|| 42u32)
                    .join()
                    .expect("std::thread::spawn must still succeed");
                assert_eq!(joined, 42);

                #[cfg(target_arch = "x86_64")]
                {
                    let x32_getpid = (gndli_sandbox_launch::seccomp::X32_SYSCALL_BIT
                        as libc::c_long)
                        | libc::SYS_getpid;
                    // SAFETY: Invokes `getpid` with the x32 ABI bit set; seccomp rejects it with
                    // `EPERM` without dereferencing any pointers.
                    let xrc = unsafe { libc::syscall(x32_getpid) };
                    assert_eq!(xrc, -1, "x32 syscall must be denied");
                    assert_eq!(
                        std::io::Error::last_os_error().raw_os_error(),
                        Some(libc::EPERM)
                    );
                }
            }
            "no_rwx" => {
                let page = host_page_size();
                let rwx_prot =
                    libc::c_long::from(libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC);
                let anon_flags = libc::c_long::from(libc::MAP_PRIVATE | libc::MAP_ANONYMOUS);
                // Invoke raw `SYS_mmap` so we observe the kernel's exact `EPERM` even under musl
                // (whose `mmap(3)` wrapper remaps `-EPERM` to `-ENOMEM` for `start == NULL`).
                // SAFETY: Anonymous private `SYS_mmap` with `fd = -1` and `offset = 0`; expected
                // to fail with `EPERM` under `--no-rwx`.
                let raw_rwx = unsafe {
                    libc::syscall(
                        libc::SYS_mmap,
                        ptr::null_mut::<libc::c_void>(),
                        page,
                        rwx_prot,
                        anon_flags,
                        -1 as libc::c_long,
                        0 as libc::c_long,
                    )
                };
                assert_eq!(raw_rwx, -1, "RWX SYS_mmap must be denied");
                assert_eq!(
                    std::io::Error::last_os_error().raw_os_error(),
                    Some(libc::EPERM)
                );
                // SAFETY: Anonymous private `mmap` with `fd = -1` and `offset = 0`; expected to
                // fail under `--no-rwx`.
                let rwx = unsafe {
                    libc::mmap(
                        ptr::null_mut(),
                        page,
                        libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                        -1,
                        0,
                    )
                };
                assert_eq!(rwx, libc::MAP_FAILED, "RWX mmap must be denied");

                // RW mmap remains allowed, and upgrading it to RWX via mprotect/pkey_mprotect fails.
                // SAFETY: Anonymous private `PROT_READ | PROT_WRITE` mapping of one OS page.
                let rw = unsafe {
                    libc::mmap(
                        ptr::null_mut(),
                        page,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                        -1,
                        0,
                    )
                };
                assert_ne!(rw, libc::MAP_FAILED, "RW mmap must succeed");

                // SAFETY: `rw` is a valid page-aligned anonymous mapping of length `page`.
                let mrc = unsafe { libc::mprotect(rw, page, libc::PROT_WRITE | libc::PROT_EXEC) };
                assert_eq!(mrc, -1, "WX mprotect must be denied");
                assert_eq!(
                    std::io::Error::last_os_error().raw_os_error(),
                    Some(libc::EPERM)
                );

                // SAFETY: `rw` is a valid page-aligned mapping of length `page`; `pkey = 0`.
                let pkrc = unsafe {
                    libc::syscall(
                        libc::SYS_pkey_mprotect,
                        rw,
                        page,
                        rwx_prot,
                        0 as libc::c_long,
                    )
                };
                assert_eq!(pkrc, -1, "RWX pkey_mprotect must be denied");
                assert_eq!(
                    std::io::Error::last_os_error().raw_os_error(),
                    Some(libc::EPERM)
                );

                // `shmat(..., SHM_EXEC)` (with or without `SHM_RDONLY`) must be denied with EPERM.
                for shm_flg in [libc::SHM_EXEC, libc::SHM_EXEC | libc::SHM_RDONLY] {
                    // SAFETY: `SYS_shmat` with `shmid = -1` and NULL addr is intercepted by
                    // seccomp with `EPERM` (and would return `EINVAL` otherwise).
                    let src = unsafe {
                        libc::syscall(
                            libc::SYS_shmat,
                            -1 as libc::c_long,
                            ptr::null_mut::<libc::c_void>(),
                            libc::c_long::from(shm_flg),
                        )
                    };
                    assert_eq!(src, -1, "shmat(SHM_EXEC) must be denied (flg={shm_flg:#o})");
                    assert_eq!(
                        std::io::Error::last_os_error().raw_os_error(),
                        Some(libc::EPERM)
                    );
                }
                // Also verify against a real `IPC_PRIVATE` segment when SysV SHM is enabled.
                const SHM_MODE_RWX_OWNER: libc::c_int = 0o700;
                // SAFETY: `shmget(IPC_PRIVATE, page, ...)` takes only integer arguments.
                let shmid = unsafe {
                    libc::shmget(
                        libc::IPC_PRIVATE,
                        page,
                        libc::IPC_CREAT | SHM_MODE_RWX_OWNER,
                    )
                };
                if shmid >= 0 {
                    // SAFETY: `shmat` on `shmid` with `SHM_EXEC` is denied by seccomp; if it ever
                    // succeeded we detach before asserting and always remove `shmid`.
                    let attached = unsafe { libc::shmat(shmid, ptr::null(), libc::SHM_EXEC) };
                    let attach_err = std::io::Error::last_os_error().raw_os_error();
                    let failed_ptr = (-1isize) as *mut libc::c_void;
                    if attached != failed_ptr {
                        // SAFETY: `attached` was just returned by `shmat`.
                        let _dt = unsafe { libc::shmdt(attached) };
                    }
                    // SAFETY: `IPC_RMID` ignores the `buf` pointer (NULL) and marks `shmid` removed.
                    let _rm = unsafe { libc::shmctl(shmid, libc::IPC_RMID, ptr::null_mut()) };
                    assert_eq!(attached, failed_ptr, "real shmat(SHM_EXEC) must fail");
                    assert_eq!(attach_err, Some(libc::EPERM));
                }

                // SAFETY: `rw` was returned by `mmap` with exact length `page` and is unused after.
                let unmap_rc = unsafe { libc::munmap(rw, page) };
                assert_eq!(unmap_rc, 0);
            }
            "self_sandbox_no_exec" => {
                let policy = SandboxPolicy {
                    no_net: true,
                    no_rwx: true,
                    no_exec: true,
                    require_landlock: true,
                    reject_symlinks: true,
                    tsync: true,
                    ..SandboxPolicy::default()
                };
                let applied = apply_sandbox(&policy).expect("apply_sandbox in child");
                assert!(applied.no_new_privs);
                assert!(applied.landlock_abi.is_some());
                assert!(applied.seccomp_insns > 0);

                let prog = c"/usr/bin/true";
                let argv = [prog.as_ptr(), ptr::null()];
                let envp = [ptr::null()];
                // SAFETY: `prog`, `argv`, and `envp` are valid NUL-terminated C arrays; seccomp
                // denies `execve` with `EPERM` before replacing the process image.
                let erc = unsafe { libc::execve(prog.as_ptr(), argv.as_ptr(), envp.as_ptr()) };
                assert_eq!(erc, -1, "execve must be denied under no_exec");
                assert_eq!(
                    std::io::Error::last_os_error().raw_os_error(),
                    Some(libc::EPERM)
                );
            }
            "seccomp_only_no_exec" => {
                let cfg = gndli_sandbox_launch::SeccompConfig {
                    no_net: false,
                    no_rwx: true,
                    no_exec: true,
                    no_new_exec: false,
                    deny_errno: gndli_sandbox_launch::seccomp::ERRNO_EPERM,
                };
                let applied = gndli_sandbox_launch::apply_seccomp_only(&cfg, true)
                    .expect("apply_seccomp_only in child");
                assert!(applied.no_new_privs);
                assert!(applied.landlock_abi.is_none());
                assert_eq!(applied.landlock_rules_added, 0);
                assert!(applied.seccomp_insns > 0);

                // Filesystem access must remain intact (no empty Landlock ruleset installed).
                let status =
                    fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
                assert!(status.contains("Seccomp:\t2"), "status={status}");

                let prog = c"/usr/bin/true";
                let argv = [prog.as_ptr(), ptr::null()];
                let envp = [ptr::null()];
                // SAFETY: `prog`, `argv`, and `envp` are valid NUL-terminated C arrays; seccomp
                // denies `execve` with `EPERM` before replacing the process image.
                let erc = unsafe { libc::execve(prog.as_ptr(), argv.as_ptr(), envp.as_ptr()) };
                assert_eq!(erc, -1, "execve must be denied under seccomp-only no_exec");
                assert_eq!(
                    std::io::Error::last_os_error().raw_os_error(),
                    Some(libc::EPERM)
                );
            }
            other => panic!("unknown helper mode `{other}`"),
        }
        let mut out = std::io::stdout().lock();
        let line = format!("PROBE_OK:{mode}\n");
        out.write_all(line.as_bytes()).expect("write marker");
        out.flush().expect("flush marker");
    }

    fn require_ready_probe() -> bool {
        let report = gndli_sandbox_launch::probe();
        if !report.ready {
            // Confirm `/sys/kernel/security/lsm` genuinely lacks Landlock before skipping.
            let lsm = fs::read_to_string("/sys/kernel/security/lsm").unwrap_or_default();
            assert!(
                !lsm.split(',').any(|s| s.trim() == "landlock") || !report.seccomp_filter_supported,
                "probe reported not ready despite landlock in LSM list `{lsm}`: {report:?}"
            );
            return false;
        }
        true
    }

    #[test]
    fn probe_cli_reports_json_and_matches_library() {
        let report = gndli_sandbox_launch::probe();
        let out = Command::new(launcher_bin())
            .arg("--probe")
            .output()
            .expect("run --probe");
        let expected_code = if report.ready { EXIT_OK } else { EXIT_RUNTIME };
        assert_eq!(out.status.code(), Some(expected_code));
        let stdout = String::from_utf8(out.stdout).expect("utf8 stdout");
        assert!(stdout.contains(&format!("\"ready\":{}", report.ready)));
        assert!(stdout.contains("\"platform_supported\":true"));
        assert!(stdout.contains(&format!(
            "\"seccomp_filter_supported\":{}",
            report.seccomp_filter_supported
        )));
    }

    #[test]
    fn landlock_enforces_ro_rw_unlisted_and_sanitizes_env() {
        if !require_ready_probe() {
            return;
        }
        let root = make_temp_dir("fs");
        let ro_dir = root.join("ro");
        let rw_dir = root.join("rw");
        let secret_dir = root.join("secret");
        fs::create_dir_all(&ro_dir).unwrap();
        fs::create_dir_all(&rw_dir).unwrap();
        fs::create_dir_all(&secret_dir).unwrap();
        let ro_file = ro_dir.join("data.txt");
        let secret_file = secret_dir.join("hidden.txt");
        fs::write(&ro_file, "hello-ro").unwrap();
        fs::write(&secret_file, "do-not-read").unwrap();

        let flags = vec![
            "--ro".to_string(),
            ro_file.to_string_lossy().into_owned(),
            "--rw".to_string(),
            rw_dir.to_string_lossy().into_owned(),
            "--chdir".to_string(),
            "/".to_string(),
        ];
        let ro_s = ro_file.to_string_lossy().into_owned();
        let rw_s = rw_dir.to_string_lossy().into_owned();
        let sec_s = secret_file.to_string_lossy().into_owned();
        let out = spawn_sandboxed_helper(
            "fs_ro_rw_and_unlisted",
            &flags,
            &[(ARG_A_ENV, &ro_s), (ARG_B_ENV, &rw_s), (ARG_C_ENV, &sec_s)],
        );
        assert_helper_ok(&out, "fs_ro_rw_and_unlisted");
        assert_eq!(
            fs::read_to_string(rw_dir.join("out.txt")).unwrap(),
            "written-ok"
        );
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn seccomp_no_net_denies_socket_with_eperm() {
        if !require_ready_probe() {
            return;
        }
        let out = spawn_sandboxed_helper("no_net", &["--no-net".to_string()], &[]);
        assert_helper_ok(&out, "no_net");
    }

    #[test]
    fn seccomp_denies_ptrace_unshare_and_x32_with_eperm() {
        if !require_ready_probe() {
            return;
        }
        let out = spawn_sandboxed_helper("dangerous_syscalls", &[], &[]);
        assert_helper_ok(&out, "dangerous_syscalls");
    }

    #[test]
    fn seccomp_no_rwx_denies_mmap_and_mprotect_wx_with_eperm() {
        if !require_ready_probe() {
            return;
        }
        let out = spawn_sandboxed_helper("no_rwx", &["--no-rwx".to_string()], &[]);
        assert_helper_ok(&out, "no_rwx");
    }

    #[test]
    fn in_process_self_sandbox_no_exec_denies_execve() {
        if !require_ready_probe() {
            return;
        }
        let test_exe = std::env::current_exe().expect("current_exe");
        let out = Command::new(&test_exe)
            .env(HELPER_ENV, "self_sandbox_no_exec")
            .args(["--exact", HELPER_TEST_NAME, "--nocapture"])
            .output()
            .expect("spawn self-sandbox helper");
        assert_helper_ok(&out, "self_sandbox_no_exec");
    }

    #[test]
    fn seccomp_only_no_exec_denies_execve_and_preserves_fs() {
        if !gndli_sandbox_launch::probe().seccomp_filter_supported {
            return;
        }
        let test_exe = std::env::current_exe().expect("current_exe");
        let out = Command::new(&test_exe)
            .env(HELPER_ENV, "seccomp_only_no_exec")
            .args(["--exact", HELPER_TEST_NAME, "--nocapture"])
            .output()
            .expect("spawn seccomp-only helper");
        assert_helper_ok(&out, "seccomp_only_no_exec");
    }

    #[test]
    fn rejects_empty_paths_and_symlinks_fail_closed() {
        let empty_out = Command::new(launcher_bin())
            .args(["--ro", "", "--", "/usr/bin/true"])
            .output()
            .expect("run empty --ro");
        assert_eq!(empty_out.status.code(), Some(EXIT_USAGE));

        if !require_ready_probe() {
            return;
        }
        let root = make_temp_dir("sym");
        let real_dir = root.join("real");
        fs::create_dir_all(&real_dir).unwrap();
        let real_file = real_dir.join("f.txt");
        fs::write(&real_file, "ok").unwrap();
        let link_file = root.join("link_f");
        let link_dir = root.join("link_d");
        std::os::unix::fs::symlink(&real_file, &link_file).unwrap();
        std::os::unix::fs::symlink(&real_dir, &link_dir).unwrap();

        // Final-component symlink rejected.
        let out_leaf = Command::new(launcher_bin())
            .arg("--ro")
            .arg(&link_file)
            .args(["--", "/usr/bin/true"])
            .output()
            .expect("run symlink leaf");
        assert_eq!(out_leaf.status.code(), Some(EXIT_RUNTIME));
        assert!(
            String::from_utf8_lossy(&out_leaf.stderr).contains("symlink"),
            "stderr={}",
            String::from_utf8_lossy(&out_leaf.stderr)
        );

        // Symlinked ancestor component rejected (even with `..`).
        let out_anc = Command::new(launcher_bin())
            .arg("--ro")
            .arg(link_dir.join("f.txt"))
            .args(["--", "/usr/bin/true"])
            .output()
            .expect("run symlink ancestor");
        assert_eq!(out_anc.status.code(), Some(EXIT_RUNTIME));
        assert!(String::from_utf8_lossy(&out_anc.stderr).contains("symlink"));

        let out_dotdot = Command::new(launcher_bin())
            .arg("--ro")
            .arg(link_dir.join("..").join("real").join("f.txt"))
            .args(["--", "/usr/bin/true"])
            .output()
            .expect("run symlink dotdot");
        assert_eq!(out_dotdot.status.code(), Some(EXIT_RUNTIME));
        assert!(String::from_utf8_lossy(&out_dotdot.stderr).contains("symlink"));

        // Trailing `/` and `/.` on a regular file must fail with ENOTDIR, not succeed.
        for suffix in ["/", "/."] {
            let bad = format!("{}{suffix}", real_file.display());
            let out_file_slash = Command::new(launcher_bin())
                .args(["--ro", &bad, "--", "/usr/bin/true"])
                .output()
                .expect("run trailing slash on file");
            assert_eq!(
                out_file_slash.status.code(),
                Some(EXIT_RUNTIME),
                "expected failure for `{bad}`"
            );
            let stderr_s = String::from_utf8_lossy(&out_file_slash.stderr);
            assert!(
                stderr_s.contains("Not a directory"),
                "expected ENOTDIR for `{bad}`, got: {stderr_s}"
            );
        }

        fs::remove_dir_all(&root).unwrap();
    }
}

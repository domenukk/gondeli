// SPDX-License-Identifier: MIT OR Apache-2.0
//! Minimal `unsafe` Linux syscall boundary for `PR_SET_NO_NEW_PRIVS`, Landlock, and seccomp-BPF.
//!
//! This is the ONLY module in `gndli-sandbox-launch` permitted to contain `unsafe` code.

use core::ffi::c_void;
use core::mem::{MaybeUninit, align_of, offset_of, size_of};
use core::ptr;
use std::ffi::CString;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::path::{Component, Path};

use crate::error::SandboxError;
use crate::landlock::{
    LANDLOCK_CREATE_RULESET_VERSION, LANDLOCK_RULE_PATH_BENEATH, LandlockPathBeneathAttr,
    LandlockRulesetAttr,
};
use crate::policy::validate_path;
use crate::seccomp::{
    BPF_ABS, BPF_ALU, BPF_AND, BPF_JEQ, BPF_JGE, BPF_JMP, BPF_K, BPF_LD, BPF_MAX_INSNS, BPF_RET,
    BPF_W, CLONE_NEWCGROUP_BIT, CLONE_NEWIPC_BIT, CLONE_NEWNET_BIT, CLONE_NEWNS_BIT,
    CLONE_NEWPID_BIT, CLONE_NEWUSER_BIT, CLONE_NEWUTS_BIT, EM_386, EM_AARCH64, EM_ARM, EM_RISCV,
    EM_X86_64, ERRNO_ENOSYS, ERRNO_EPERM, PROT_EXEC_BIT, PROT_WRITE_BIT, SECCOMP_RET_ALLOW,
    SECCOMP_RET_DATA, SECCOMP_RET_ERRNO, SECCOMP_RET_KILL_PROCESS, SHM_EXEC_BIT, SHM_RDONLY_BIT,
    SeccompData, SockFilter,
};

// Compile-time verification that our portable `#[repr(C)]` types and constants match `libc`.
const _: () = assert!(size_of::<SeccompData>() == size_of::<libc::seccomp_data>());
const _: () = assert!(align_of::<SeccompData>() == align_of::<libc::seccomp_data>());
const _: () = assert!(offset_of!(SeccompData, nr) == offset_of!(libc::seccomp_data, nr));
const _: () = assert!(offset_of!(SeccompData, arch) == offset_of!(libc::seccomp_data, arch));
const _: () = assert!(
    offset_of!(SeccompData, instruction_pointer)
        == offset_of!(libc::seccomp_data, instruction_pointer)
);
const _: () = assert!(offset_of!(SeccompData, args) == offset_of!(libc::seccomp_data, args));
const _: () = assert!(BPF_MAX_INSNS == libc::BPF_MAXINSNS as usize);
const _: () = assert!(BPF_LD as u32 == libc::BPF_LD);
const _: () = assert!(BPF_ALU as u32 == libc::BPF_ALU);
const _: () = assert!(BPF_JMP as u32 == libc::BPF_JMP);
const _: () = assert!(BPF_RET as u32 == libc::BPF_RET);
const _: () = assert!(BPF_W as u32 == libc::BPF_W);
const _: () = assert!(BPF_ABS as u32 == libc::BPF_ABS);
const _: () = assert!(BPF_AND as u32 == libc::BPF_AND);
const _: () = assert!(BPF_JEQ as u32 == libc::BPF_JEQ);
const _: () = assert!(BPF_JGE as u32 == libc::BPF_JGE);
const _: () = assert!(BPF_K as u32 == libc::BPF_K);
const _: () = assert!(SECCOMP_RET_KILL_PROCESS == libc::SECCOMP_RET_KILL_PROCESS);
const _: () = assert!(SECCOMP_RET_ERRNO == libc::SECCOMP_RET_ERRNO);
const _: () = assert!(SECCOMP_RET_ALLOW == libc::SECCOMP_RET_ALLOW);
const _: () = assert!(SECCOMP_RET_DATA == libc::SECCOMP_RET_DATA);
const _: () = assert!(ERRNO_EPERM as libc::c_int == libc::EPERM);
const _: () = assert!(ERRNO_ENOSYS as libc::c_int == libc::ENOSYS);
const _: () = assert!(PROT_WRITE_BIT as libc::c_int == libc::PROT_WRITE);
const _: () = assert!(PROT_EXEC_BIT as libc::c_int == libc::PROT_EXEC);
const _: () = assert!(SHM_RDONLY_BIT as libc::c_int == libc::SHM_RDONLY);
const _: () = assert!(SHM_EXEC_BIT as libc::c_int == libc::SHM_EXEC);
const _: () = assert!(CLONE_NEWNS_BIT as libc::c_int == libc::CLONE_NEWNS);
const _: () = assert!(CLONE_NEWCGROUP_BIT as libc::c_int == libc::CLONE_NEWCGROUP);
const _: () = assert!(CLONE_NEWUTS_BIT as libc::c_int == libc::CLONE_NEWUTS);
const _: () = assert!(CLONE_NEWIPC_BIT as libc::c_int == libc::CLONE_NEWIPC);
const _: () = assert!(CLONE_NEWUSER_BIT as libc::c_int == libc::CLONE_NEWUSER);
const _: () = assert!(CLONE_NEWPID_BIT as libc::c_int == libc::CLONE_NEWPID);
const _: () = assert!(CLONE_NEWNET_BIT as libc::c_int == libc::CLONE_NEWNET);
const _: () = assert!(EM_386 == libc::EM_386 as u32);
const _: () = assert!(EM_ARM == libc::EM_ARM as u32);
const _: () = assert!(EM_X86_64 == libc::EM_X86_64 as u32);
const _: () = assert!(EM_AARCH64 == libc::EM_AARCH64 as u32);
const _: () = assert!(EM_RISCV == libc::EM_RISCV as u32);

/// Linux `PR_SET_MDWE` `prctl` option (Memory-Deny-Write-Execute, Linux >= 6.3).
const PR_SET_MDWE_OPTION: libc::c_int = 65;
const _: () = assert!(PR_SET_MDWE_OPTION == libc::PR_SET_MDWE);

/// Linux `PR_MDWE_REFUSE_EXEC_GAIN` flag (deny `W+X` mappings and `PROT_EXEC` gain).
const PR_MDWE_REFUSE_EXEC_GAIN_FLAG: libc::c_ulong = 1;
const _: () =
    assert!(PR_MDWE_REFUSE_EXEC_GAIN_FLAG == libc::PR_MDWE_REFUSE_EXEC_GAIN as libc::c_ulong);

/// Lowest file descriptor closed by [`close_fds_from`] (`3`, preserving stdio `0..=2`).
pub(crate) const FIRST_NON_STDIO_FD: RawFd = 3;

/// Linux `SYS_close_range` syscall number (identical on every supported architecture).
const SYS_CLOSE_RANGE_NR: libc::c_long = 436;
const _: () = assert!(SYS_CLOSE_RANGE_NR == libc::SYS_close_range);

/// Default upper fd bound used when `close_range` is unavailable and `getrlimit` fails.
const DEFAULT_FALLBACK_MAX_FD: RawFd = 4_096;

/// Minimum upper fd bound swept in the `close(2)` fallback loop.
const MIN_FALLBACK_MAX_FD: RawFd = 1_024;

/// Maximum upper fd bound swept in the `close(2)` fallback loop to keep exec latency bounded.
const MAX_FALLBACK_MAX_FD: RawFd = 65_536;

/// Kernel `struct sock_fprog` passed to `seccomp(SECCOMP_SET_MODE_FILTER, ...)`.
#[repr(C)]
struct SockFprog {
    len: libc::c_ushort,
    filter: *const SockFilter,
}

/// File descriptor opened with `O_PATH | O_CLOEXEC` along with its verified directory bit.
pub(crate) struct OpenedPath {
    pub(crate) fd: OwnedFd,
    pub(crate) is_dir: bool,
}

/// Lower `RLIMIT_CORE` to zero and enforce any optional OS resource limits in `policy`.
///
/// Each requested limit is clamped to the process's current hard limit (`rlim_max`) so
/// `setrlimit` never fails with `EPERM` when an outer supervisor has already tightened it.
pub(crate) fn apply_rlimits(policy: &crate::policy::SandboxPolicy) -> io::Result<()> {
    set_rlimit_capped(libc::RLIMIT_CORE, 0)?;
    if let Some(bytes) = policy.max_as_bytes {
        set_rlimit_capped(libc::RLIMIT_AS, bytes)?;
    }
    if let Some(secs) = policy.max_cpu_secs {
        set_rlimit_capped(libc::RLIMIT_CPU, secs)?;
    }
    if let Some(nofile) = policy.max_nofile {
        set_rlimit_capped(libc::RLIMIT_NOFILE, nofile)?;
    }
    Ok(())
}

#[cfg(target_env = "gnu")]
type RlimitResource = libc::__rlimit_resource_t;
#[cfg(not(target_env = "gnu"))]
type RlimitResource = libc::c_int;

fn set_rlimit_capped(resource: RlimitResource, limit: u64) -> io::Result<()> {
    let mut current = MaybeUninit::<libc::rlimit>::uninit();
    // SAFETY: `current.as_mut_ptr()` points to valid writable storage for `libc::rlimit`.
    let rc = unsafe { libc::getrlimit(resource, current.as_mut_ptr()) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `getrlimit` returned 0, so `current` is fully initialized.
    let cur = unsafe { current.assume_init() };
    let desired = libc::rlim_t::try_from(limit).unwrap_or(libc::RLIM_INFINITY);
    let capped = if cur.rlim_max == libc::RLIM_INFINITY {
        desired
    } else {
        desired.min(cur.rlim_max)
    };
    let next = libc::rlimit {
        rlim_cur: capped,
        rlim_max: capped,
    };
    // SAFETY: `&next` points to an initialized `libc::rlimit` for the duration of the call.
    let set_rc = unsafe { libc::setrlimit(resource, &next) };
    if set_rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Enable `PR_SET_NO_NEW_PRIVS = 1` on the calling thread (irreversible).
pub(crate) fn set_no_new_privs() -> io::Result<()> {
    let one: libc::c_ulong = 1;
    let zero: libc::c_ulong = 0;
    // SAFETY: `PR_SET_NO_NEW_PRIVS` accepts `unsigned long` arguments `(1, 0, 0, 0)` and no
    // pointers.
    let rc = unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, one, zero, zero, zero) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Enable `PR_SET_MDWE(PR_MDWE_REFUSE_EXEC_GAIN)` (irreversible, inherited across `fork`).
///
/// Returns `Ok(false)` when the kernel predates Linux 6.3 and rejects the option with `EINVAL`,
/// and an error for any other failure (for example `EPERM` when incompatible MDWE flags are
/// already locked in).
pub(crate) fn set_mdwe_refuse_exec_gain() -> io::Result<bool> {
    let zero: libc::c_ulong = 0;
    // SAFETY: `PR_SET_MDWE` accepts `unsigned long` arguments `(flags, 0, 0, 0)` and no pointers.
    let rc = unsafe {
        libc::prctl(
            PR_SET_MDWE_OPTION,
            PR_MDWE_REFUSE_EXEC_GAIN_FLAG,
            zero,
            zero,
            zero,
        )
    };
    if rc == 0 {
        return Ok(true);
    }
    let err = io::Error::last_os_error();
    if err.raw_os_error() == Some(libc::EINVAL) {
        Ok(false)
    } else {
        Err(err)
    }
}

/// Query `PR_GET_NO_NEW_PRIVS` on the calling thread.
pub(crate) fn get_no_new_privs() -> io::Result<bool> {
    let zero: libc::c_ulong = 0;
    // SAFETY: `PR_GET_NO_NEW_PRIVS` accepts `unsigned long` arguments `(0, 0, 0, 0)` and no
    // pointers.
    let rc = unsafe { libc::prctl(libc::PR_GET_NO_NEW_PRIVS, zero, zero, zero, zero) };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(rc != 0)
    }
}

/// Query the highest Landlock ABI version supported by the running kernel.
pub(crate) fn probe_landlock_abi() -> io::Result<u32> {
    let flags = libc::c_ulong::from(LANDLOCK_CREATE_RULESET_VERSION);
    // SAFETY: With `LANDLOCK_CREATE_RULESET_VERSION`, the kernel requires a NULL attr pointer
    // and size 0, returning the ABI version (or -1 with errno set) without creating an fd.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_landlock_create_ruleset,
            ptr::null::<c_void>(),
            0usize,
            flags,
        )
    };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    u32::try_from(rc).map_err(|err| io::Error::other(format!("invalid Landlock ABI {rc}: {err}")))
}

/// Non-destructively check whether `seccomp` supports both `ERRNO` and `KILL_PROCESS` actions.
pub(crate) fn probe_seccomp_filter() -> bool {
    let op = libc::c_ulong::from(libc::SECCOMP_GET_ACTION_AVAIL);
    let flags: libc::c_ulong = 0;
    for action in [SECCOMP_RET_ERRNO, SECCOMP_RET_KILL_PROCESS] {
        let mut val: u32 = action;
        let val_ptr: *mut u32 = &mut val;
        // SAFETY: `SECCOMP_GET_ACTION_AVAIL` reads a single aligned `u32` pointed to by `val_ptr`
        // with `flags = 0` and does not modify process state.
        let rc = unsafe { libc::syscall(libc::SYS_seccomp, op, flags, val_ptr) };
        if rc != 0 {
            return false;
        }
    }
    true
}

/// Change the current working directory to an already-opened directory fd (including `O_PATH`).
pub(crate) fn fchdir_fd(fd: &OwnedFd) -> io::Result<()> {
    // SAFETY: `fd` is a live `OwnedFd` referencing an already-verified directory.
    let rc = unsafe { libc::fchdir(fd.as_raw_fd()) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Close all inherited file descriptors `>= first_fd` (`first_fd >= 3`) prior to `execve`,
/// preferring Linux `close_range(first_fd, u32::MAX, 0)` and falling back to a bounded
/// `close(2)` loop when the kernel or outer seccomp filter rejects `close_range`.
pub(crate) fn close_fds_from(first_fd: RawFd) -> io::Result<()> {
    if first_fd < FIRST_NON_STDIO_FD {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("refusing to close stdio fd {first_fd}"),
        ));
    }
    let start_u32 = u32::try_from(first_fd)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, format!("invalid fd: {err}")))?;
    let flags: libc::c_uint = 0;
    // SAFETY: `SYS_close_range` takes three integer arguments `(first, last, flags)` with no
    // pointers, closing all open file descriptors in `first..=u32::MAX` (`first >= 3`).
    let rc = unsafe { libc::syscall(SYS_CLOSE_RANGE_NR, start_u32, u32::MAX, flags) };
    if rc == 0 {
        return Ok(());
    }
    let err = io::Error::last_os_error();
    match err.raw_os_error() {
        Some(libc::ENOSYS | libc::EINVAL | libc::EPERM) => {
            if !close_fds_via_proc(first_fd) {
                let max_fd = fallback_max_fd().max(first_fd);
                for fd in first_fd..=max_fd {
                    // SAFETY: Closing arbitrary non-stdio integer fds (`>= 3`) is safe; closed or
                    // invalid descriptors simply return `EBADF` which is ignored.
                    let _rc = unsafe { libc::close(fd) };
                }
            }
            Ok(())
        }
        _ => Err(err),
    }
}

/// Enumerate open fds via `/proc/self/fd` (when available) so descriptors above
/// `MAX_FALLBACK_MAX_FD` are closed in `O(open_fds)` without guessing an upper bound.
fn close_fds_via_proc(first_fd: RawFd) -> bool {
    let Ok(entries) = std::fs::read_dir("/proc/self/fd") else {
        return false;
    };
    let mut to_close = Vec::new();
    for entry in entries.flatten() {
        if let Some(name) = entry.file_name().to_str()
            && let Ok(fd) = name.parse::<RawFd>()
            && fd >= first_fd
        {
            to_close.push(fd);
        }
    }
    // `entries` was dropped at the end of the loop, closing its own directory descriptor first.
    for fd in to_close {
        // SAFETY: Every collected `fd` satisfies `fd >= first_fd >= 3`; if the `ReadDir` fd
        // itself was already closed by `drop(entries)`, `close` returns `EBADF` harmlessly.
        let _rc = unsafe { libc::close(fd) };
    }
    true
}

fn fallback_max_fd() -> RawFd {
    let mut rl = MaybeUninit::<libc::rlimit>::uninit();
    // SAFETY: `rl.as_mut_ptr()` points to valid writable storage for `libc::rlimit`.
    let rc = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, rl.as_mut_ptr()) };
    if rc != 0 {
        return DEFAULT_FALLBACK_MAX_FD;
    }
    // SAFETY: `getrlimit` returned 0, guaranteeing `rl` is fully initialized.
    let limit = unsafe { rl.assume_init() };
    let capped = limit
        .rlim_cur
        .min(MAX_FALLBACK_MAX_FD as libc::rlim_t)
        .max(MIN_FALLBACK_MAX_FD as libc::rlim_t);
    RawFd::try_from(capped).unwrap_or(DEFAULT_FALLBACK_MAX_FD)
}

struct PathStep<'a> {
    bytes: &'a [u8],
    extra_flags: libc::c_int,
}

/// Open `path` with `O_PATH | O_CLOEXEC` (and `O_NOFOLLOW` on every component when
/// `reject_symlinks` is `true`, verifying `fstat` is not `S_IFLNK` because Linux
/// `open(O_PATH | O_NOFOLLOW)` returns an fd to the symlink itself instead of `ELOOP`).
pub(crate) fn open_path_for_landlock(
    path: &Path,
    reject_symlinks: bool,
) -> Result<OpenedPath, SandboxError> {
    validate_path(path)?;
    if !reject_symlinks {
        let c_path = to_cstring(path.as_os_str().as_bytes(), path)?;
        let fd = openat_path(
            libc::AT_FDCWD,
            &c_path,
            libc::O_PATH | libc::O_CLOEXEC,
            path,
        )?;
        let mode = fstat_mode(fd.as_raw_fd(), path)?;
        return Ok(OpenedPath {
            fd,
            is_dir: (mode & libc::S_IFMT) == libc::S_IFDIR,
        });
    }

    let base_flags = libc::O_PATH | libc::O_CLOEXEC | libc::O_NOFOLLOW;
    let mut cur_fd: Option<OwnedFd> = None;
    let mut is_dir = false;

    for comp in path.components() {
        let dirfd = cur_fd.as_ref().map_or(libc::AT_FDCWD, AsRawFd::as_raw_fd);
        let step = match comp {
            Component::RootDir => PathStep {
                bytes: b"/",
                extra_flags: libc::O_DIRECTORY,
            },
            Component::CurDir => {
                if cur_fd.is_some() {
                    continue;
                }
                PathStep {
                    bytes: b".",
                    extra_flags: libc::O_DIRECTORY,
                }
            }
            Component::ParentDir => PathStep {
                bytes: b"..",
                extra_flags: libc::O_DIRECTORY,
            },
            Component::Normal(seg) => PathStep {
                bytes: seg.as_bytes(),
                extra_flags: 0,
            },
            Component::Prefix(_) => {
                return Err(SandboxError::Usage(format!(
                    "unsupported path prefix in `{}`",
                    path.display()
                )));
            }
        };
        let c_seg = to_cstring(step.bytes, path)?;
        let next_fd = openat_path(dirfd, &c_seg, base_flags | step.extra_flags, path)?;
        let mode = fstat_mode(next_fd.as_raw_fd(), path)?;
        let file_type = mode & libc::S_IFMT;
        if file_type == libc::S_IFLNK {
            return Err(SandboxError::SymlinkRejected {
                path: path.to_path_buf(),
            });
        }
        is_dir = file_type == libc::S_IFDIR;
        cur_fd = Some(next_fd);
    }

    let fd = cur_fd.ok_or(SandboxError::EmptyPath)?;
    // `Path::components()` strips trailing `/` and `/.`, so enforce `ENOTDIR` when the caller's
    // raw path syntactically designates a directory.
    let raw_bytes = path.as_os_str().as_bytes();
    let requires_dir = raw_bytes.ends_with(b"/") || raw_bytes.ends_with(b"/.");
    if requires_dir && !is_dir {
        return Err(SandboxError::PathOpen {
            path: path.to_path_buf(),
            source: io::Error::from_raw_os_error(libc::ENOTDIR),
        });
    }
    Ok(OpenedPath { fd, is_dir })
}

fn to_cstring(bytes: &[u8], full_path: &Path) -> Result<CString, SandboxError> {
    CString::new(bytes).map_err(|_nul| SandboxError::InteriorNul {
        path: full_path.to_path_buf(),
    })
}

fn openat_path(
    dirfd: RawFd,
    name: &CString,
    flags: libc::c_int,
    full_path: &Path,
) -> Result<OwnedFd, SandboxError> {
    // SAFETY: `name` is a valid NUL-terminated C string, `dirfd` is either `AT_FDCWD` or a live
    // `OwnedFd`, and `flags` never includes `O_CREAT`/`O_TMPFILE` so no mode argument is read.
    let raw = unsafe { libc::openat(dirfd, name.as_ptr(), flags) };
    if raw < 0 {
        return Err(SandboxError::PathOpen {
            path: full_path.to_path_buf(),
            source: io::Error::last_os_error(),
        });
    }
    // SAFETY: `openat` succeeded and returned a freshly owned, unique file descriptor.
    Ok(unsafe { OwnedFd::from_raw_fd(raw) })
}

fn fstat_mode(fd: RawFd, full_path: &Path) -> Result<libc::mode_t, SandboxError> {
    let mut st = MaybeUninit::<libc::stat>::uninit();
    // SAFETY: `fd` is a valid open file descriptor (including `O_PATH` on Linux >= 3.6) and
    // `st.as_mut_ptr()` points to writable, properly aligned storage for `libc::stat`.
    let rc = unsafe { libc::fstat(fd, st.as_mut_ptr()) };
    if rc != 0 {
        return Err(SandboxError::PathOpen {
            path: full_path.to_path_buf(),
            source: io::Error::last_os_error(),
        });
    }
    // SAFETY: `fstat` returned 0, guaranteeing `st` is fully initialized.
    let initialized = unsafe { st.assume_init() };
    Ok(initialized.st_mode)
}

/// Create a Landlock ruleset file descriptor (always `O_CLOEXEC` per kernel contract).
pub(crate) fn landlock_create_ruleset(
    attr: &LandlockRulesetAttr,
    size: usize,
) -> io::Result<OwnedFd> {
    if size > size_of::<LandlockRulesetAttr>() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Landlock ruleset attr size exceeds struct size",
        ));
    }
    let attr_ptr: *const LandlockRulesetAttr = attr;
    let flags: libc::c_ulong = 0;
    // SAFETY: `attr_ptr` is valid for reads of `size <= size_of::<LandlockRulesetAttr>()` bytes
    // for the duration of the syscall, and `flags` is 0.
    let rc = unsafe { libc::syscall(libc::SYS_landlock_create_ruleset, attr_ptr, size, flags) };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    let raw = RawFd::try_from(rc)
        .map_err(|err| io::Error::other(format!("invalid Landlock ruleset fd {rc}: {err}")))?;
    // SAFETY: `landlock_create_ruleset` succeeded and returned a new owned file descriptor.
    Ok(unsafe { OwnedFd::from_raw_fd(raw) })
}

/// Add a `LANDLOCK_RULE_PATH_BENEATH` rule to `ruleset_fd`.
pub(crate) fn landlock_add_path_rule(
    ruleset_fd: &OwnedFd,
    attr: &LandlockPathBeneathAttr,
) -> io::Result<()> {
    let attr_ptr: *const LandlockPathBeneathAttr = attr;
    let fd_arg = libc::c_long::from(ruleset_fd.as_raw_fd());
    let rule_type = libc::c_ulong::from(LANDLOCK_RULE_PATH_BENEATH);
    let flags: libc::c_ulong = 0;
    // SAFETY: `ruleset_fd` is a live Landlock ruleset fd, `attr_ptr` points to a valid packed
    // 12-byte `landlock_path_beneath_attr` holding a live `parent_fd`, and `flags` is 0.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_landlock_add_rule,
            fd_arg,
            rule_type,
            attr_ptr,
            flags,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Enforce `ruleset_fd` on the calling thread (requires `PR_SET_NO_NEW_PRIVS`).
pub(crate) fn landlock_restrict_self(ruleset_fd: &OwnedFd) -> io::Result<()> {
    let fd_arg = libc::c_long::from(ruleset_fd.as_raw_fd());
    let flags: libc::c_ulong = 0;
    // SAFETY: `ruleset_fd` is a live Landlock ruleset fd and `flags` is 0.
    let rc = unsafe { libc::syscall(libc::SYS_landlock_restrict_self, fd_arg, flags) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Install a classic-BPF seccomp filter on the calling thread (or all threads when `tsync`).
pub(crate) fn install_seccomp_filter(program: &[SockFilter], tsync: bool) -> io::Result<()> {
    if program.is_empty() || program.len() > BPF_MAX_INSNS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid seccomp-BPF program length {}", program.len()),
        ));
    }
    let len = libc::c_ushort::try_from(program.len()).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("seccomp-BPF program length overflow: {err}"),
        )
    })?;
    let fprog = SockFprog {
        len,
        filter: program.as_ptr(),
    };
    let op = libc::c_ulong::from(libc::SECCOMP_SET_MODE_FILTER);
    let flags: libc::c_ulong = if tsync {
        libc::SECCOMP_FILTER_FLAG_TSYNC
    } else {
        0
    };
    let fprog_ptr: *const SockFprog = &fprog;
    // SAFETY: `fprog_ptr` points to a valid `sock_fprog` whose `filter` buffer stays alive and
    // readable for `len` contiguous `SockFilter` elements throughout the syscall; the kernel
    // copies the BPF instructions before returning.
    let rc = unsafe { libc::syscall(libc::SYS_seccomp, op, flags, fprog_ptr) };
    if rc == 0 {
        Ok(())
    } else if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        // With `SECCOMP_FILTER_FLAG_TSYNC`, a positive return value is the TID of the thread
        // whose filter state prevented synchronization.
        Err(io::Error::other(format!(
            "seccomp TSYNC could not synchronize sibling thread {rc}"
        )))
    }
}

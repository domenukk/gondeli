// SPDX-License-Identifier: MIT OR Apache-2.0
//! Minimal `unsafe` macOS boundary for the Seatbelt launcher.
//!
//! Lowers `RLIMIT_CORE` to zero, marks inherited non-stdio descriptors close-on-exec, and replaces the
//! current process with `/usr/bin/sandbox-exec -p <generated SBPL> -- <program> [args...]` in a
//! sanitized environment (no `DYLD_*`/`LD_*`). This is the ONLY macOS module containing `unsafe`.

use core::ffi::c_int;
use std::ffi::OsString;
use std::io;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::cli::LaunchSpec;
use crate::error::SandboxError;
use crate::launch_env::{
    DEFAULT_SAFE_PATH, FORWARDED_ENV_KEYS, is_loader_env_key, sanitized_environment,
};
use crate::policy::SandboxPolicy;
use crate::seatbelt::{SANDBOX_EXEC_PATH, generate_sbpl, sandbox_exec_args};

/// Darwin `RLIMIT_CPU` resource identifier (`<sys/resource.h>`).
const RLIMIT_CPU_RESOURCE: c_int = 0;
/// Darwin `RLIMIT_CORE` resource identifier (`<sys/resource.h>`).
const RLIMIT_CORE_RESOURCE: c_int = 4;
/// Darwin `RLIMIT_NOFILE` resource identifier (`<sys/resource.h>`).
const RLIMIT_NOFILE_RESOURCE: c_int = 8;
/// Darwin `RLIM_INFINITY` sentinel.
const RLIM_INFINITY_U64: u64 = u64::MAX;
/// Lowest file descriptor marked close-on-exec before exec (`3`, preserving stdio `0..=2`).
const FIRST_NON_STDIO_FD: c_int = 3;
/// Default upper fd bound used when `getrlimit(RLIMIT_NOFILE)` fails.
const DEFAULT_FALLBACK_MAX_FD: c_int = 4_096;
/// Minimum upper fd bound swept by the `FD_CLOEXEC` loop.
const MIN_FALLBACK_MAX_FD: u64 = 1_024;
/// Maximum upper fd bound swept by the `FD_CLOEXEC` loop to keep exec latency bounded.
const MAX_FALLBACK_MAX_FD: u64 = 65_536;
/// Darwin `F_SETFD` `fcntl` command (`<fcntl.h>`).
const F_SETFD_CMD: c_int = 2;
/// Darwin `FD_CLOEXEC` descriptor flag (`<fcntl.h>`).
const FD_CLOEXEC_FLAG: c_int = 1;
/// Separator between `PATH` entries.
const PATH_LIST_SEPARATOR: char = ':';

/// Darwin `struct rlimit` (`rlim_t` is `__uint64_t`).
#[repr(C)]
struct Rlimit {
    rlim_cur: u64,
    rlim_max: u64,
}

// SAFETY: These are the standard libSystem prototypes from `<sys/resource.h>` and `<fcntl.h>`;
// all arguments are plain integers or pointers to caller-owned `#[repr(C)]` storage.
unsafe extern "C" {
    fn setrlimit(resource: c_int, rlp: *const Rlimit) -> c_int;
    fn getrlimit(resource: c_int, rlp: *mut Rlimit) -> c_int;
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
}

/// Irreversibly lower `RLIMIT_CORE` to zero and enforce optional `RLIMIT_CPU` / `RLIMIT_NOFILE`.
fn apply_rlimits(policy: &SandboxPolicy) -> io::Result<()> {
    set_rlimit_capped(RLIMIT_CORE_RESOURCE, 0)?;
    if let Some(secs) = policy.max_cpu_secs {
        set_rlimit_capped(RLIMIT_CPU_RESOURCE, secs)?;
    }
    if let Some(nofile) = policy.max_nofile {
        set_rlimit_capped(RLIMIT_NOFILE_RESOURCE, nofile)?;
    }
    Ok(())
}

fn set_rlimit_capped(resource: c_int, desired: u64) -> io::Result<()> {
    let mut current = Rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `&mut current` points to valid writable `struct rlimit` storage.
    let rc = unsafe { getrlimit(resource, &mut current) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    let capped = if current.rlim_max == RLIM_INFINITY_U64 {
        desired
    } else {
        desired.min(current.rlim_max)
    };
    let next = Rlimit {
        rlim_cur: capped,
        rlim_max: capped,
    };
    // SAFETY: `&next` points to a valid initialized `struct rlimit` for the call's duration.
    let set_rc = unsafe { setrlimit(resource, &next) };
    if set_rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Mark every inherited descriptor `>= 3` (up to a bounded `RLIMIT_NOFILE`-derived limit)
/// close-on-exec, so nothing leaks into `sandbox-exec` while a failed `exec` leaves every
/// std-owned descriptor intact (preserving Rust I/O safety).
fn mark_inherited_fds_cloexec() {
    let mut limit = Rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `&mut limit` points to writable, properly aligned `struct rlimit` storage.
    let rc = unsafe { getrlimit(RLIMIT_NOFILE_RESOURCE, &mut limit) };
    let max_fd = if rc == 0 {
        let capped = limit
            .rlim_cur
            .clamp(MIN_FALLBACK_MAX_FD, MAX_FALLBACK_MAX_FD);
        c_int::try_from(capped).unwrap_or(DEFAULT_FALLBACK_MAX_FD)
    } else {
        DEFAULT_FALLBACK_MAX_FD
    };
    for fd in FIRST_NON_STDIO_FD..=max_fd {
        // SAFETY: `F_SETFD` only sets the close-on-exec flag and never closes or invalidates the
        // descriptor (so owners stay valid); unused descriptors return `EBADF`, which is ignored.
        let _rc = unsafe { fcntl(fd, F_SETFD_CMD, FD_CLOEXEC_FLAG) };
    }
}

/// Resolve `path` to its canonical real path (Seatbelt matches real paths), rejecting a final
/// symlink component when `reject_symlinks` is set.
fn canonical_path(path: &Path, reject_symlinks: bool) -> Result<PathBuf, SandboxError> {
    let meta = std::fs::symlink_metadata(path).map_err(|source| SandboxError::PathOpen {
        path: path.to_path_buf(),
        source,
    })?;
    if reject_symlinks && meta.file_type().is_symlink() {
        return Err(SandboxError::SymlinkRejected {
            path: path.to_path_buf(),
        });
    }
    std::fs::canonicalize(path).map_err(|source| SandboxError::PathOpen {
        path: path.to_path_buf(),
        source,
    })
}

/// Resolve the program to an absolute canonical path (searching [`DEFAULT_SAFE_PATH`] when it
/// contains no `/`).
fn resolve_program(program: &Path, reject_symlinks: bool) -> Result<PathBuf, SandboxError> {
    let has_separator = program.as_os_str().as_encoded_bytes().contains(&b'/');
    if has_separator {
        return canonical_path(program, reject_symlinks);
    }
    for dir in DEFAULT_SAFE_PATH.split(PATH_LIST_SEPARATOR) {
        let candidate = Path::new(dir).join(program);
        if candidate.is_file() {
            return canonical_path(&candidate, reject_symlinks);
        }
    }
    Err(SandboxError::PathOpen {
        path: program.to_path_buf(),
        source: io::Error::from(io::ErrorKind::NotFound),
    })
}

fn canonical_policy(policy: &SandboxPolicy) -> Result<SandboxPolicy, SandboxError> {
    let mut out = policy.clone();
    out.ro_paths = policy
        .ro_paths
        .iter()
        .map(|p| canonical_path(p, policy.reject_symlinks))
        .collect::<Result<_, _>>()?;
    out.rw_paths = policy
        .rw_paths
        .iter()
        .map(|p| canonical_path(p, policy.reject_symlinks))
        .collect::<Result<_, _>>()?;
    Ok(out)
}

/// Replace the current process with `sandbox-exec` running `spec.program` under a generated
/// deny-by-default Seatbelt profile. Only returns on failure.
pub(crate) fn exec_seatbelt(spec: &LaunchSpec) -> SandboxError {
    let policy = match canonical_policy(&spec.policy) {
        Ok(p) => p,
        Err(err) => return err,
    };
    let program = match resolve_program(&spec.program, spec.policy.reject_symlinks) {
        Ok(p) => p,
        Err(err) => return err,
    };
    let profile = match generate_sbpl(&policy, &program) {
        Ok(p) => p,
        Err(err) => return err,
    };
    let chdir = match spec.chdir.as_deref() {
        Some(dir) => match canonical_path(dir, spec.policy.reject_symlinks) {
            Ok(d) if d.is_dir() => Some(d),
            Ok(_not_dir) => {
                return SandboxError::Usage(format!(
                    "--chdir target `{}` is not a directory",
                    dir.display()
                ));
            }
            Err(err) => return err,
        },
        None => None,
    };

    let mut cmd = Command::new(SANDBOX_EXEC_PATH);
    cmd.args(sandbox_exec_args(&profile, &program, &spec.args));
    cmd.env_clear();
    let env = sanitized_environment(
        DEFAULT_SAFE_PATH,
        FORWARDED_ENV_KEYS,
        &spec.env,
        |key: &str| -> Option<OsString> { std::env::var_os(key) },
    );
    for entry in env.iter().filter(|e| !is_loader_env_key(&e.key)) {
        cmd.env(&entry.key, &entry.value);
    }
    if let Some(dir) = chdir {
        cmd.current_dir(dir);
    }
    if let Err(source) = apply_rlimits(&spec.policy) {
        return SandboxError::PlatformSandbox {
            mechanism: "setrlimit",
            source,
        };
    }
    mark_inherited_fds_cloexec();
    let source = cmd.exec();
    SandboxError::Exec {
        program: PathBuf::from(SANDBOX_EXEC_PATH),
        source,
    }
}

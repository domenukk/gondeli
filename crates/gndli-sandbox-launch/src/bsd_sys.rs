// SPDX-License-Identifier: MIT OR Apache-2.0
//! Minimal `unsafe` FreeBSD (Capsicum `cap_enter`) and OpenBSD (`unveil` + `pledge`) boundary.
//!
//! Uses raw `extern "C"` declarations against the system libc (no new dependencies). This is
//! the ONLY BSD module containing `unsafe`.

#[cfg(target_os = "freebsd")]
pub(crate) use capsicum::cap_enter_checked;
#[cfg(target_os = "openbsd")]
pub(crate) use openbsd::{apply_unveil_pledge, exec_openbsd};

#[cfg(target_os = "freebsd")]
mod capsicum {
    use core::ffi::c_int;
    use std::io;

    use crate::error::SandboxError;

    // SAFETY: `cap_enter(2)` takes no arguments and returns `0` or `-1` with `errno` set.
    unsafe extern "C" {
        fn cap_enter() -> c_int;
    }

    /// Irreversibly enter Capsicum capability mode.
    pub(crate) fn cap_enter_checked() -> Result<(), SandboxError> {
        // SAFETY: `cap_enter` has no arguments and only changes the process credential state.
        let rc = unsafe { cap_enter() };
        if rc == 0 {
            Ok(())
        } else {
            Err(SandboxError::PlatformSandbox {
                mechanism: "cap_enter",
                source: io::Error::last_os_error(),
            })
        }
    }
}

#[cfg(target_os = "openbsd")]
mod openbsd {
    use core::ffi::{c_char, c_int};
    use std::ffi::{CString, OsString};
    use std::io;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::process::CommandExt;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use crate::bsd_policy::{UnveilRule, pledge_promises, unveil_rules};
    use crate::cli::LaunchSpec;
    use crate::error::SandboxError;
    use crate::launch_env::{DEFAULT_SAFE_PATH, FORWARDED_ENV_KEYS, sanitized_environment};
    use crate::policy::SandboxPolicy;

    /// Lowest file descriptor closed before exec (`3`, preserving stdio `0..=2`).
    const FIRST_NON_STDIO_FD: c_int = 3;
    /// Separator between `PATH` entries.
    const PATH_LIST_SEPARATOR: char = ':';
    /// OpenBSD `EBADF` errno value (`<sys/errno.h>`).
    const EBADF: i32 = 9;

    /// OpenBSD `RLIMIT_CPU` resource identifier (`<sys/resource.h>`).
    const RLIMIT_CPU_RESOURCE: c_int = 0;
    /// OpenBSD `RLIMIT_CORE` resource identifier (`<sys/resource.h>`).
    const RLIMIT_CORE_RESOURCE: c_int = 4;
    /// OpenBSD `RLIMIT_NOFILE` resource identifier (`<sys/resource.h>`).
    const RLIMIT_NOFILE_RESOURCE: c_int = 8;
    /// OpenBSD `RLIM_INFINITY`.
    const RLIM_INFINITY_U64: u64 = u64::MAX;

    /// OpenBSD `struct rlimit` (`rlim_t` is `unsigned long long`).
    #[repr(C)]
    struct Rlimit {
        rlim_cur: u64,
        rlim_max: u64,
    }

    // SAFETY: Prototypes match OpenBSD `<unistd.h>` and `<sys/resource.h>`: `pledge(2)`,
    // `unveil(2)`, `closefrom(2)`, `getrlimit(2)`, `setrlimit(2)`; string arguments are
    // NUL-terminated C strings or NULL and rlimit pointers reference caller-owned storage.
    unsafe extern "C" {
        fn pledge(promises: *const c_char, execpromises: *const c_char) -> c_int;
        fn unveil(path: *const c_char, permissions: *const c_char) -> c_int;
        fn closefrom(fd: c_int) -> c_int;
        fn getrlimit(resource: c_int, rlp: *mut Rlimit) -> c_int;
        fn setrlimit(resource: c_int, rlp: *const Rlimit) -> c_int;
    }

    fn set_rlimit_capped(resource: c_int, desired: u64) -> io::Result<()> {
        let mut current = Rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `&mut current` points to valid writable `struct rlimit` storage.
        if unsafe { getrlimit(resource, &mut current) } != 0 {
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
        if unsafe { setrlimit(resource, &next) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn apply_rlimits(policy: &SandboxPolicy) -> Result<(), SandboxError> {
        set_rlimit_capped(RLIMIT_CORE_RESOURCE, 0).map_err(|source| {
            SandboxError::PlatformSandbox {
                mechanism: "setrlimit(RLIMIT_CORE)",
                source,
            }
        })?;
        if let Some(secs) = policy.max_cpu_secs {
            set_rlimit_capped(RLIMIT_CPU_RESOURCE, secs).map_err(|source| {
                SandboxError::PlatformSandbox {
                    mechanism: "setrlimit(RLIMIT_CPU)",
                    source,
                }
            })?;
        }
        if let Some(nofile) = policy.max_nofile {
            set_rlimit_capped(RLIMIT_NOFILE_RESOURCE, nofile).map_err(|source| {
                SandboxError::PlatformSandbox {
                    mechanism: "setrlimit(RLIMIT_NOFILE)",
                    source,
                }
            })?;
        }
        Ok(())
    }

    fn cstring(bytes: &[u8], path: &Path) -> Result<CString, SandboxError> {
        CString::new(bytes).map_err(|_nul| SandboxError::InteriorNul {
            path: path.to_path_buf(),
        })
    }

    fn platform(mechanism: &'static str) -> SandboxError {
        SandboxError::PlatformSandbox {
            mechanism,
            source: io::Error::last_os_error(),
        }
    }

    fn apply_unveil(rules: &[UnveilRule], reject_symlinks: bool) -> Result<(), SandboxError> {
        for rule in rules {
            let meta =
                std::fs::symlink_metadata(&rule.path).map_err(|source| SandboxError::PathOpen {
                    path: rule.path.clone(),
                    source,
                })?;
            if reject_symlinks && meta.file_type().is_symlink() {
                return Err(SandboxError::SymlinkRejected {
                    path: rule.path.clone(),
                });
            }
            let c_path = cstring(rule.path.as_os_str().as_bytes(), &rule.path)?;
            let c_perm = cstring(rule.permissions.as_bytes(), &rule.path)?;
            // SAFETY: Both arguments are valid NUL-terminated C strings alive for the call.
            if unsafe { unveil(c_path.as_ptr(), c_perm.as_ptr()) } != 0 {
                return Err(platform("unveil"));
            }
        }
        // SAFETY: `unveil(NULL, NULL)` locks the unveil list; no pointers are dereferenced.
        if unsafe { unveil(core::ptr::null(), core::ptr::null()) } != 0 {
            return Err(platform("unveil(NULL, NULL)"));
        }
        Ok(())
    }

    /// Apply `unveil` for every policy path, lock the list, then `pledge` the current process.
    pub(crate) fn apply_unveil_pledge(policy: &SandboxPolicy) -> Result<(), SandboxError> {
        apply_unveil(&unveil_rules(policy, None), policy.reject_symlinks)?;
        let promises = pledge_promises(policy, false);
        let c_promises = cstring(promises.as_bytes(), Path::new(""))?;
        // SAFETY: `c_promises` is a valid NUL-terminated C string; NULL keeps execpromises.
        if unsafe { pledge(c_promises.as_ptr(), core::ptr::null()) } != 0 {
            return Err(platform("pledge"));
        }
        Ok(())
    }

    fn resolve_program(program: &Path) -> Result<PathBuf, SandboxError> {
        if program.as_os_str().as_bytes().contains(&b'/') {
            return Ok(program.to_path_buf());
        }
        DEFAULT_SAFE_PATH
            .split(PATH_LIST_SEPARATOR)
            .map(|dir| Path::new(dir).join(program))
            .find(|candidate| candidate.is_file())
            .ok_or_else(|| SandboxError::PathOpen {
                path: program.to_path_buf(),
                source: io::Error::from(io::ErrorKind::NotFound),
            })
    }

    /// Unveil the policy paths and program, set `execpromises`, and replace the process image.
    /// Only returns on failure.
    pub(crate) fn exec_openbsd(spec: &LaunchSpec) -> SandboxError {
        let program = match resolve_program(&spec.program) {
            Ok(p) => p,
            Err(err) => return err,
        };
        let mut cmd = Command::new(&program);
        cmd.args(&spec.args);
        cmd.env_clear();
        let env = sanitized_environment(
            DEFAULT_SAFE_PATH,
            FORWARDED_ENV_KEYS,
            &spec.env,
            |key: &str| -> Option<OsString> { std::env::var_os(key) },
        );
        for entry in &env {
            cmd.env(&entry.key, &entry.value);
        }
        if let Some(dir) = spec.chdir.as_deref() {
            cmd.current_dir(dir);
        }
        if let Err(err) = apply_rlimits(&spec.policy) {
            return err;
        }
        let rules = unveil_rules(&spec.policy, Some(&program));
        if let Err(err) = apply_unveil(&rules, spec.policy.reject_symlinks) {
            return err;
        }
        let promises = pledge_promises(&spec.policy, true);
        let c_promises = match cstring(promises.as_bytes(), &program) {
            Ok(c) => c,
            Err(err) => return err,
        };
        // SAFETY: NULL leaves the launcher's own promises unchanged; `c_promises` is a valid
        // NUL-terminated C string applied to the exec'd image.
        if unsafe { pledge(core::ptr::null(), c_promises.as_ptr()) } != 0 {
            return platform("pledge(NULL, execpromises)");
        }
        // SAFETY: `closefrom(3)` closes every descriptor `>= 3`, preserving stdio.
        if unsafe { closefrom(FIRST_NON_STDIO_FD) } != 0 {
            let err = io::Error::last_os_error();
            // `EBADF` only means no descriptor `>= 3` was open.
            if err.raw_os_error() != Some(EBADF) {
                return SandboxError::PlatformSandbox {
                    mechanism: "closefrom",
                    source: err,
                };
            }
        }
        let source = cmd.exec();
        SandboxError::Exec { program, source }
    }
}

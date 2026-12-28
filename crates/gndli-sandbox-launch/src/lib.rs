// SPDX-License-Identifier: MIT OR Apache-2.0
//! Layer 5 pure-Rust Linux Landlock and seccomp-BPF fail-closed sandbox launcher.
//!
//! All modules in this crate enforce `#![forbid(unsafe_code)]` except the minimal Linux syscall
//! boundary in `linux_sys.rs` (compiled strictly on Linux `x86_64` and `aarch64`). On all other
//! platforms, [`apply_sandbox`] and [`exec_sandboxed`] fail closed with
//! [`SandboxError::UnsupportedPlatform`].

#![cfg_attr(
    not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )),
    forbid(unsafe_code)
)]

pub mod cli;
pub mod error;
pub mod landlock;
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod linux_sys;
pub mod policy;
pub mod seccomp;

pub use cli::{CliAction, LaunchSpec, exec_sandboxed, parse_args, run, run_with_io, usage};
pub use error::{EXIT_OK, EXIT_RUNTIME, EXIT_USAGE, SandboxError};
pub use policy::{AccessMode, AppliedSandbox, EnvEntry, ProbeReport, SandboxPolicy};
pub use seccomp::{SeccompConfig, SeccompData, SockFilter, SyscallTable, TargetArch};

/// Architecture layer assigned to this crate (`0..=5`).
pub const LAYER: u8 = 5;

/// Canonical crate identifier.
pub const CRATE_NAME: &str = "gndli-sandbox-launch";

/// Direct internal workspace dependencies of `gndli-sandbox-launch`.
pub const DIRECT_DEPS: &[&str] = &[];

/// Return the crate package version string.
#[must_use]
pub const fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Non-destructively probe whether the running host supports Landlock and seccomp-BPF.
#[must_use]
pub fn probe() -> ProbeReport {
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        let landlock_abi = match linux_sys::probe_landlock_abi() {
            Ok(abi) if abi >= landlock::LANDLOCK_ABI_V1 => Some(abi),
            // Non-destructive probe reports `None` when Landlock is disabled or ABI is 0.
            Ok(_zero) => None,
            Err(_err) => None,
        };
        let landlock_net_supported =
            landlock_abi.is_some_and(|abi| abi >= landlock::LANDLOCK_ABI_V4);
        let seccomp_filter_supported = linux_sys::probe_seccomp_filter();
        let no_new_privs_active = linux_sys::get_no_new_privs().unwrap_or(false);
        let ready = landlock_abi.is_some() && seccomp_filter_supported;
        ProbeReport {
            platform_supported: true,
            arch: std::env::consts::ARCH,
            landlock_abi,
            landlock_net_supported,
            seccomp_filter_supported,
            no_new_privs_active,
            ready,
        }
    }
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    {
        ProbeReport {
            platform_supported: false,
            arch: std::env::consts::ARCH,
            landlock_abi: None,
            landlock_net_supported: false,
            seccomp_filter_supported: false,
            no_new_privs_active: false,
            ready: false,
        }
    }
}

/// Irreversibly apply `PR_SET_NO_NEW_PRIVS`, Landlock, and seccomp-BPF.
///
/// Note on threads: `landlock_restrict_self(..., 0)` and `PR_SET_NO_NEW_PRIVS` confine the calling
/// thread (and any threads/processes it subsequently creates), whereas seccomp with
/// `policy.tsync = true` synchronizes across all existing threads in the process. Multi-threaded
/// callers should invoke `apply_sandbox` before spawning worker threads (as the CLI launcher does).
///
/// Fails closed if `PR_SET_NO_NEW_PRIVS` fails, if Landlock is unavailable while
/// `policy.require_landlock` is `true` (the default), if any configured path is empty, missing,
/// or a symlink (when `policy.reject_symlinks` is `true`), or if seccomp-BPF installation fails.
pub fn apply_sandbox(policy: &SandboxPolicy) -> Result<AppliedSandbox, SandboxError> {
    policy.validate()?;
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        use std::io;

        // Build the BPF filter before mutating process state so invalid configs fail early.
        let seccomp_cfg = SeccompConfig {
            no_net: policy.no_net,
            no_rwx: policy.no_rwx,
            no_exec: policy.no_exec,
            no_new_exec: false,
            deny_errno: seccomp::ERRNO_EPERM,
        };
        let bpf_prog = seccomp::build_host_filter(&seccomp_cfg)?;

        // 1. Mandatory `PR_SET_NO_NEW_PRIVS = 1` (required for unprivileged Landlock & seccomp).
        linux_sys::set_no_new_privs().map_err(SandboxError::NoNewPrivs)?;

        // 2. Landlock filesystem (and ABI v4+ TCP) confinement.
        let abi_opt = match linux_sys::probe_landlock_abi() {
            Ok(abi) if abi >= landlock::LANDLOCK_ABI_V1 => Some(abi),
            Ok(zero) => {
                if policy.require_landlock {
                    return Err(SandboxError::LandlockUnavailable(io::Error::new(
                        io::ErrorKind::Unsupported,
                        format!("kernel reported unsupported Landlock ABI {zero}"),
                    )));
                }
                None
            }
            Err(err) => {
                if policy.require_landlock {
                    return Err(SandboxError::LandlockUnavailable(err));
                }
                None
            }
        };

        let mut rules_added = 0usize;
        let mut net_restricted = false;
        if let Some(abi) = abi_opt {
            let handled_fs = landlock::handled_fs_for_abi(abi);
            let handled_net = landlock::handled_net_for_abi(abi, policy.no_net);
            net_restricted = handled_net != 0;
            let attr = landlock::LandlockRulesetAttr {
                handled_access_fs: handled_fs,
                handled_access_net: handled_net,
            };
            let ruleset_fd =
                linux_sys::landlock_create_ruleset(&attr, landlock::ruleset_attr_size(abi))
                    .map_err(SandboxError::LandlockCreate)?;

            add_path_rules(
                &ruleset_fd,
                &policy.ro_paths,
                AccessMode::ReadOnly,
                policy.reject_symlinks,
                abi,
            )?;
            add_path_rules(
                &ruleset_fd,
                &policy.rw_paths,
                AccessMode::ReadWrite,
                policy.reject_symlinks,
                abi,
            )?;
            rules_added = policy.ro_paths.len() + policy.rw_paths.len();

            linux_sys::landlock_restrict_self(&ruleset_fd)
                .map_err(SandboxError::LandlockRestrict)?;
        }

        // 3. seccomp-BPF syscall filter (installed after Landlock ruleset is sealed).
        linux_sys::install_seccomp_filter(&bpf_prog, policy.tsync)
            .map_err(SandboxError::SeccompInstall)?;

        Ok(AppliedSandbox {
            no_new_privs: true,
            landlock_abi: abi_opt,
            landlock_rules_added: rules_added,
            landlock_net_restricted: net_restricted,
            seccomp_insns: bpf_prog.len(),
        })
    }
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    {
        Err(SandboxError::UnsupportedPlatform {
            detail: "Landlock and seccomp-BPF require Linux x86_64 or aarch64",
        })
    }
}

/// Irreversibly apply `PR_SET_NO_NEW_PRIVS` and a `seccomp-BPF` filter **without** installing a
/// Landlock filesystem ruleset.
///
/// Intended for post-`execve` in-process hardening (such as closing `execve`/`execveat` with
/// `no_exec: true` and `no_rwx: true` inside a child that is already running under `bwrap`,
/// `gndli-sandbox-launch`, or `gndli --secure`), where installing an empty Landlock ruleset via
/// [`apply_sandbox`] would deny all filesystem access. Fails closed on unsupported platforms or
/// when `PR_SET_NO_NEW_PRIVS` / `seccomp` installation fails.
pub fn apply_seccomp_only(
    config: &SeccompConfig,
    tsync: bool,
) -> Result<AppliedSandbox, SandboxError> {
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        let bpf_prog = seccomp::build_host_filter(config)?;
        linux_sys::set_no_new_privs().map_err(SandboxError::NoNewPrivs)?;
        linux_sys::install_seccomp_filter(&bpf_prog, tsync)
            .map_err(SandboxError::SeccompInstall)?;
        Ok(AppliedSandbox {
            no_new_privs: true,
            landlock_abi: None,
            landlock_rules_added: 0,
            landlock_net_restricted: false,
            seccomp_insns: bpf_prog.len(),
        })
    }
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    {
        let _unused = (config, tsync);
        Err(SandboxError::UnsupportedPlatform {
            detail: "seccomp-BPF requires Linux x86_64 or aarch64",
        })
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn add_path_rules(
    ruleset_fd: &std::os::fd::OwnedFd,
    paths: &[std::path::PathBuf],
    mode: AccessMode,
    reject_symlinks: bool,
    abi: u32,
) -> Result<(), SandboxError> {
    use std::os::fd::AsRawFd;

    for path in paths {
        let opened = linux_sys::open_path_for_landlock(path, reject_symlinks)?;
        let rule = landlock::LandlockPathBeneathAttr {
            allowed_access: landlock::allowed_fs_for_rule(mode, opened.is_dir, abi),
            parent_fd: opened.fd.as_raw_fd(),
        };
        linux_sys::landlock_add_path_rule(ruleset_fd, &rule).map_err(|source| {
            SandboxError::LandlockAddRule {
                path: path.clone(),
                source,
            }
        })?;
    }
    Ok(())
}

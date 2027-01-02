// SPDX-License-Identifier: MIT OR Apache-2.0
//! Layer 5 pure-Rust fail-closed sandbox launcher.
//!
//! * Linux (`x86_64`, `aarch64`, `riscv64`, `arm`, `x86`): `PR_SET_NO_NEW_PRIVS`, Landlock
//!   (ABI v1–v6 with graceful downgrade), seccomp-BPF, and optional `PR_SET_MDWE`.
//! * macOS: Seatbelt (`/usr/bin/sandbox-exec -p <generated SBPL>`) launcher.
//! * Windows: AppContainer + Job Object + process-mitigation-policy launcher.
//! * FreeBSD: Capsicum `cap_enter` in-process confinement.
//! * OpenBSD: `unveil` + `pledge` in-process confinement and launcher.
//!
//! All modules enforce `#![forbid(unsafe_code)]` except the minimal OS syscall boundaries
//! (`linux_sys.rs`, `macos_sys.rs`, `windows_sys.rs`, `bsd_sys.rs`), each compiled only on its
//! own target. Every policy generator (seccomp tables, Landlock masks, SBPL, Windows plan,
//! `pledge`/`unveil` plan) is pure and unit-tested on every host. On all other platforms
//! (including `wasm32`, where the whole crate forbids `unsafe`), [`apply_sandbox`] and
//! [`exec_sandboxed`] fail closed with [`SandboxError::UnsupportedPlatform`].

#![cfg_attr(
    not(any(
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_arch = "riscv64",
                target_arch = "arm",
                target_arch = "x86"
            )
        ),
        target_os = "macos",
        target_os = "windows",
        target_os = "freebsd",
        target_os = "openbsd"
    )),
    forbid(unsafe_code)
)]

pub mod bsd_policy;
#[cfg(any(target_os = "freebsd", target_os = "openbsd"))]
mod bsd_sys;
pub mod cli;
pub mod error;
pub mod landlock;
pub mod launch_env;
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "arm",
        target_arch = "x86"
    )
))]
mod linux_sys;
#[cfg(target_os = "macos")]
mod macos_sys;
pub mod policy;
pub mod seatbelt;
pub mod seccomp;
pub mod windows_policy;
#[cfg(target_os = "windows")]
mod windows_sys;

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
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "arm",
            target_arch = "x86"
        )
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
    #[cfg(target_os = "macos")]
    {
        let ready = std::path::Path::new(seatbelt::SANDBOX_EXEC_PATH).is_file();
        ProbeReport {
            platform_supported: true,
            arch: std::env::consts::ARCH,
            landlock_abi: None,
            landlock_net_supported: false,
            seccomp_filter_supported: false,
            no_new_privs_active: false,
            ready,
        }
    }
    #[cfg(any(target_os = "windows", target_os = "freebsd", target_os = "openbsd"))]
    {
        ProbeReport {
            platform_supported: true,
            arch: std::env::consts::ARCH,
            landlock_abi: None,
            landlock_net_supported: false,
            seccomp_filter_supported: false,
            no_new_privs_active: false,
            ready: true,
        }
    }
    #[cfg(not(any(
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_arch = "riscv64",
                target_arch = "arm",
                target_arch = "x86"
            )
        ),
        target_os = "macos",
        target_os = "windows",
        target_os = "freebsd",
        target_os = "openbsd"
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

/// Irreversibly confine the calling process according to `policy`.
///
/// On Linux this applies `PR_SET_NO_NEW_PRIVS`, Landlock (with ABI v6 abstract-UNIX-socket and
/// signal scoping when available), and seccomp-BPF. On FreeBSD it enters Capsicum capability
/// mode (requiring empty `ro_paths`/`rw_paths`, since capability mode revokes all global
/// namespace access). On OpenBSD it applies `unveil` for every path followed by `pledge`.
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
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "arm",
            target_arch = "x86"
        )
    ))]
    {
        apply_linux_sandbox(policy)
    }
    #[cfg(target_os = "freebsd")]
    {
        bsd_policy::check_capsicum_policy(policy)?;
        bsd_sys::cap_enter_checked()?;
        Ok(non_linux_applied())
    }
    #[cfg(target_os = "openbsd")]
    {
        bsd_sys::apply_unveil_pledge(policy)?;
        Ok(non_linux_applied())
    }
    #[cfg(not(any(
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_arch = "riscv64",
                target_arch = "arm",
                target_arch = "x86"
            )
        ),
        target_os = "freebsd",
        target_os = "openbsd"
    )))]
    {
        Err(SandboxError::UnsupportedPlatform {
            detail: "in-process confinement requires Linux (Landlock + seccomp-BPF), FreeBSD (Capsicum), or OpenBSD (pledge/unveil)",
        })
    }
}

/// Summary reported by the FreeBSD/OpenBSD in-process backends (no Linux layers installed).
#[cfg(any(target_os = "freebsd", target_os = "openbsd"))]
const fn non_linux_applied() -> AppliedSandbox {
    AppliedSandbox {
        no_new_privs: false,
        landlock_abi: None,
        landlock_rules_added: 0,
        landlock_net_restricted: false,
        landlock_scoped: 0,
        mdwe_refuse_exec_gain: false,
        seccomp_insns: 0,
    }
}

#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "arm",
        target_arch = "x86"
    )
))]
fn apply_linux_sandbox(policy: &SandboxPolicy) -> Result<AppliedSandbox, SandboxError> {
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

    // 2. Landlock filesystem (ABI v4+ TCP, ABI v6+ IPC scope) confinement.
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
    let mut scoped = 0u64;
    if let Some(abi) = abi_opt {
        let attr = landlock::ruleset_attr_for_abi(abi, policy.no_net);
        net_restricted = attr.handled_access_net != 0;
        scoped = attr.scoped;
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

        linux_sys::landlock_restrict_self(&ruleset_fd).map_err(SandboxError::LandlockRestrict)?;
    }

    // 3. seccomp-BPF syscall filter (installed after Landlock ruleset is sealed).
    linux_sys::install_seccomp_filter(&bpf_prog, policy.tsync)
        .map_err(SandboxError::SeccompInstall)?;

    Ok(AppliedSandbox {
        no_new_privs: true,
        landlock_abi: abi_opt,
        landlock_rules_added: rules_added,
        landlock_net_restricted: net_restricted,
        landlock_scoped: scoped,
        mdwe_refuse_exec_gain: false,
        seccomp_insns: bpf_prog.len(),
    })
}

/// Irreversibly apply `PR_SET_NO_NEW_PRIVS` and a `seccomp-BPF` filter **without** installing a
/// Landlock filesystem ruleset.
///
/// Intended for post-`execve` in-process hardening (such as closing `execve`/`execveat` with
/// `no_exec: true` and `no_rwx: true` inside a child that is already running under `bwrap`,
/// `gndli-sandbox-launch`, or `gndli --secure`), where installing an empty Landlock ruleset via
/// [`apply_sandbox`] would deny all filesystem access. When `config.no_new_exec` is set, also
/// enables `PR_SET_MDWE(PR_MDWE_REFUSE_EXEC_GAIN)` (silently skipped on kernels < 6.3 that
/// reject it with `EINVAL`). Fails closed on unsupported platforms or when
/// `PR_SET_NO_NEW_PRIVS` / `PR_SET_MDWE` / `seccomp` installation fails.
pub fn apply_seccomp_only(
    config: &SeccompConfig,
    tsync: bool,
) -> Result<AppliedSandbox, SandboxError> {
    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "arm",
            target_arch = "x86"
        )
    ))]
    {
        let bpf_prog = seccomp::build_host_filter(config)?;
        linux_sys::set_no_new_privs().map_err(SandboxError::NoNewPrivs)?;
        let mdwe = if config.no_new_exec {
            linux_sys::set_mdwe_refuse_exec_gain().map_err(SandboxError::Mdwe)?
        } else {
            false
        };
        linux_sys::install_seccomp_filter(&bpf_prog, tsync)
            .map_err(SandboxError::SeccompInstall)?;
        Ok(AppliedSandbox {
            no_new_privs: true,
            landlock_abi: None,
            landlock_rules_added: 0,
            landlock_net_restricted: false,
            landlock_scoped: 0,
            mdwe_refuse_exec_gain: mdwe,
            seccomp_insns: bpf_prog.len(),
        })
    }
    #[cfg(not(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "arm",
            target_arch = "x86"
        )
    )))]
    {
        let _unused = (config, tsync);
        Err(SandboxError::UnsupportedPlatform {
            detail: "seccomp-BPF requires Linux x86_64, aarch64, riscv64, arm, or x86",
        })
    }
}

#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "arm",
        target_arch = "x86"
    )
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

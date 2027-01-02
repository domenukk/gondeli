// SPDX-License-Identifier: MIT OR Apache-2.0
//! Declarative sandbox policy, capability probe report, and enforcement summary types.

#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::error::SandboxError;

/// Filesystem access mode granted to a single Landlock path rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessMode {
    /// Read (and execute for binaries/shared objects) access without write or mutation rights.
    ReadOnly,
    /// Read and write access (create, truncate, remove, rename within permitted trees) without
    /// execute, device-node, socket, symlink, or device-`ioctl` rights.
    ReadWrite,
}

/// Explicit `KEY=VALUE` environment variable forwarded to the sandboxed child process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnvEntry {
    /// Environment variable name (non-empty, free of `=` and NUL).
    pub key: OsString,
    /// Environment variable value (free of NUL).
    pub value: OsString,
}

/// Declarative fail-closed confinement policy applied to the current process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SandboxPolicy {
    /// Paths granted read-only (plus execute) access via Landlock.
    pub ro_paths: Vec<PathBuf>,
    /// Paths granted read-write (non-execute) access via Landlock.
    pub rw_paths: Vec<PathBuf>,
    /// Deny network syscalls via seccomp-BPF and TCP bind/connect via Landlock ABI v4+.
    pub no_net: bool,
    /// Deny `mmap`/`mprotect`/`pkey_mprotect` with `PROT_WRITE | PROT_EXEC` and `shmat` with `SHM_EXEC`.
    pub no_rwx: bool,
    /// Deny `execve` and `execveat` via seccomp-BPF (for in-process self-sandboxing only).
    pub no_exec: bool,
    /// Fail closed when Landlock is disabled or unsupported by the running kernel (default `true`).
    pub require_landlock: bool,
    /// Reject symlinks on every path component via `O_PATH | O_CLOEXEC | O_NOFOLLOW` (default `true`).
    pub reject_symlinks: bool,
    /// Pass `SECCOMP_FILTER_FLAG_TSYNC` so the filter applies across all threads (default `true`).
    pub tsync: bool,
    /// Optional OS address-space / memory ceiling in bytes (`RLIMIT_AS` / Job memory limit).
    pub max_as_bytes: Option<u64>,
    /// Optional OS CPU time ceiling in seconds (`RLIMIT_CPU` / Job user-time limit).
    pub max_cpu_secs: Option<u64>,
    /// Optional OS open file descriptor ceiling (`RLIMIT_NOFILE`).
    pub max_nofile: Option<u64>,
}

impl Default for SandboxPolicy {
    fn default() -> Self {
        Self {
            ro_paths: Vec::new(),
            rw_paths: Vec::new(),
            no_net: false,
            no_rwx: false,
            no_exec: false,
            require_landlock: true,
            reject_symlinks: true,
            tsync: true,
            max_as_bytes: None,
            max_cpu_secs: None,
            max_nofile: None,
        }
    }
}

impl SandboxPolicy {
    /// Validate that every configured path is non-empty and free of interior NUL bytes,
    /// and that any configured resource limit is strictly positive.
    pub fn validate(&self) -> Result<(), SandboxError> {
        for path in self.ro_paths.iter().chain(self.rw_paths.iter()) {
            validate_path(path)?;
        }
        if self.max_as_bytes == Some(0) {
            return Err(SandboxError::Usage(
                "max_as_bytes must be > 0 when specified".to_string(),
            ));
        }
        if self.max_cpu_secs == Some(0) {
            return Err(SandboxError::Usage(
                "max_cpu_secs must be > 0 when specified".to_string(),
            ));
        }
        if self.max_nofile == Some(0) {
            return Err(SandboxError::Usage(
                "max_nofile must be > 0 when specified".to_string(),
            ));
        }
        Ok(())
    }
}

/// Validate that `path` is non-empty and contains no interior NUL byte.
pub fn validate_path(path: &Path) -> Result<(), SandboxError> {
    let bytes = path.as_os_str().as_encoded_bytes();
    if bytes.is_empty() {
        return Err(SandboxError::EmptyPath);
    }
    if bytes.contains(&0) {
        return Err(SandboxError::InteriorNul {
            path: path.to_path_buf(),
        });
    }
    Ok(())
}

/// Summary of the confinement layers actually installed by [`crate::apply_sandbox`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppliedSandbox {
    /// Whether `PR_SET_NO_NEW_PRIVS` was enabled.
    pub no_new_privs: bool,
    /// Active Landlock ABI version if a Landlock ruleset was enforced.
    pub landlock_abi: Option<u32>,
    /// Number of Landlock `path_beneath` rules added to the enforced ruleset.
    pub landlock_rules_added: usize,
    /// Whether Landlock ABI v4+ TCP bind/connect restrictions were included in the ruleset.
    pub landlock_net_restricted: bool,
    /// Landlock ABI v6+ IPC scopes (`LANDLOCK_SCOPE_*`) enforced by the ruleset (`0` if none).
    pub landlock_scoped: u64,
    /// Whether `PR_SET_MDWE(PR_MDWE_REFUSE_EXEC_GAIN)` was enabled (Linux >= 6.3, `no_new_exec`).
    pub mdwe_refuse_exec_gain: bool,
    /// Number of classic-BPF instructions installed in the seccomp filter.
    pub seccomp_insns: usize,
}

/// Non-destructive host capability probe returned by [`crate::probe`] and `--probe`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbeReport {
    /// Whether this binary was compiled for a supported Linux target (`x86_64`, `aarch64`,
    /// `riscv64`, `arm`, or `x86`).
    pub platform_supported: bool,
    /// Target architecture identifier string.
    pub arch: &'static str,
    /// Highest Landlock ABI version reported by the running kernel, if enabled.
    pub landlock_abi: Option<u32>,
    /// Whether Landlock ABI v4+ TCP bind/connect restriction is supported.
    pub landlock_net_supported: bool,
    /// Whether `seccomp` filter actions (`ERRNO` and `KILL_PROCESS`) are available.
    pub seccomp_filter_supported: bool,
    /// Whether `PR_GET_NO_NEW_PRIVS` is already set on the probing process.
    pub no_new_privs_active: bool,
    /// `true` when both Landlock and seccomp-BPF can be enforced on this host.
    pub ready: bool,
}

impl ProbeReport {
    /// Serialize the probe report as a single deterministic JSON object line (without newline).
    #[must_use]
    pub fn to_json(&self) -> String {
        let abi_json = match self.landlock_abi {
            Some(v) => v.to_string(),
            None => "null".to_string(),
        };
        format!(
            "{{\"ready\":{},\"platform_supported\":{},\"arch\":\"{}\",\"landlock_abi\":{abi_json},\"landlock_net_supported\":{},\"seccomp_filter_supported\":{},\"no_new_privs_active\":{}}}",
            self.ready,
            self.platform_supported,
            self.arch,
            self.landlock_net_supported,
            self.seccomp_filter_supported,
            self.no_new_privs_active,
        )
    }
}

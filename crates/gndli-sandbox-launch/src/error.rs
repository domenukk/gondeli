// SPDX-License-Identifier: MIT OR Apache-2.0
//! Error types and canonical process exit codes for `gndli-sandbox-launch`.

#![forbid(unsafe_code)]

use core::fmt;
use std::io;
use std::path::PathBuf;

/// Exit code returned on success (or when `--probe` reports a ready host).
pub const EXIT_OK: i32 = 0;

/// Exit code returned on runtime, enforcement, platform-support, or `execve` failure.
pub const EXIT_RUNTIME: i32 = 1;

/// Exit code returned on invalid CLI arguments or malformed policy inputs.
pub const EXIT_USAGE: i32 = 2;

/// Fail-closed error produced while validating, probing, installing, or launching a sandbox.
#[derive(Debug)]
pub enum SandboxError {
    /// The current OS or CPU architecture does not support Landlock + seccomp-BPF enforcement.
    UnsupportedPlatform {
        /// Human-readable description of the unsupported target.
        detail: &'static str,
    },
    /// Invalid CLI flag, argument combination, or environment entry.
    Usage(String),
    /// An empty filesystem path or program name was supplied.
    EmptyPath,
    /// A filesystem path contained an interior NUL byte.
    InteriorNul {
        /// Offending path.
        path: PathBuf,
    },
    /// A filesystem path (or one of its ancestor components) was a symbolic link in strict mode.
    SymlinkRejected {
        /// Offending path.
        path: PathBuf,
    },
    /// Opening or inspecting a configured filesystem path failed.
    PathOpen {
        /// Path that failed to open or `fstat`.
        path: PathBuf,
        /// Underlying OS error.
        source: io::Error,
    },
    /// `prctl(PR_SET_NO_NEW_PRIVS, 1)` failed.
    NoNewPrivs(io::Error),
    /// Landlock is disabled or unsupported by the running kernel while required by policy.
    LandlockUnavailable(io::Error),
    /// `landlock_create_ruleset` failed.
    LandlockCreate(io::Error),
    /// `landlock_add_rule` failed for a configured path.
    LandlockAddRule {
        /// Path whose rule could not be added.
        path: PathBuf,
        /// Underlying OS error.
        source: io::Error,
    },
    /// `landlock_restrict_self` failed.
    LandlockRestrict(io::Error),
    /// Constructing or validating the classic-BPF seccomp program failed.
    SeccompBuild(String),
    /// Installing the seccomp-BPF filter via `seccomp(SECCOMP_SET_MODE_FILTER, ...)` failed.
    SeccompInstall(io::Error),
    /// `prctl(PR_SET_MDWE, PR_MDWE_REFUSE_EXEC_GAIN)` failed with an error other than `EINVAL`.
    Mdwe(io::Error),
    /// A non-Linux OS confinement primitive (Seatbelt, Job Object/AppContainer, Capsicum,
    /// `pledge`/`unveil`) failed.
    PlatformSandbox {
        /// Name of the failing primitive (for example `cap_enter` or `CreateJobObjectW`).
        mechanism: &'static str,
        /// Underlying OS error.
        source: io::Error,
    },
    /// Replacing the process image via `execve` failed after confinement was installed.
    Exec {
        /// Target program path.
        program: PathBuf,
        /// Underlying OS error.
        source: io::Error,
    },
    /// General I/O error (for example changing the working directory or writing probe output).
    Io(io::Error),
}

impl SandboxError {
    /// Return the canonical process exit code for this error.
    #[must_use]
    pub const fn exit_code(&self) -> i32 {
        match self {
            Self::Usage(_) | Self::EmptyPath | Self::InteriorNul { .. } => EXIT_USAGE,
            Self::UnsupportedPlatform { .. }
            | Self::SymlinkRejected { .. }
            | Self::PathOpen { .. }
            | Self::NoNewPrivs(_)
            | Self::LandlockUnavailable(_)
            | Self::LandlockCreate(_)
            | Self::LandlockAddRule { .. }
            | Self::LandlockRestrict(_)
            | Self::SeccompBuild(_)
            | Self::SeccompInstall(_)
            | Self::Mdwe(_)
            | Self::PlatformSandbox { .. }
            | Self::Exec { .. }
            | Self::Io(_) => EXIT_RUNTIME,
        }
    }
}

impl fmt::Display for SandboxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedPlatform { detail } => {
                write!(f, "unsupported platform: {detail}")
            }
            Self::Usage(msg) => f.write_str(msg),
            Self::EmptyPath => f.write_str("sandbox path must not be empty"),
            Self::InteriorNul { path } => {
                write!(
                    f,
                    "sandbox path `{}` contains an interior NUL byte",
                    path.display()
                )
            }
            Self::SymlinkRejected { path } => {
                write!(
                    f,
                    "sandbox violation: symlink path `{}` is forbidden in strict mode",
                    path.display()
                )
            }
            Self::PathOpen { path, source } => {
                write!(
                    f,
                    "failed to open sandbox path `{}`: {source}",
                    path.display()
                )
            }
            Self::NoNewPrivs(err) => {
                write!(f, "prctl(PR_SET_NO_NEW_PRIVS) failed: {err}")
            }
            Self::LandlockUnavailable(err) => {
                write!(
                    f,
                    "Landlock is unavailable or disabled on this kernel (refusing to run unconfined): {err}"
                )
            }
            Self::LandlockCreate(err) => write!(f, "landlock_create_ruleset failed: {err}"),
            Self::LandlockAddRule { path, source } => {
                write!(
                    f,
                    "landlock_add_rule failed for `{}`: {source}",
                    path.display()
                )
            }
            Self::LandlockRestrict(err) => write!(f, "landlock_restrict_self failed: {err}"),
            Self::SeccompBuild(msg) => write!(f, "failed to build seccomp-BPF filter: {msg}"),
            Self::SeccompInstall(err) => write!(f, "failed to install seccomp-BPF filter: {err}"),
            Self::Mdwe(err) => write!(f, "prctl(PR_SET_MDWE) failed: {err}"),
            Self::PlatformSandbox { mechanism, source } => {
                write!(f, "OS sandbox primitive `{mechanism}` failed: {source}")
            }
            Self::Exec { program, source } => {
                write!(f, "failed to exec `{}`: {source}", program.display())
            }
            Self::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl std::error::Error for SandboxError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::PathOpen { source, .. }
            | Self::LandlockAddRule { source, .. }
            | Self::PlatformSandbox { source, .. }
            | Self::Exec { source, .. } => Some(source),
            Self::NoNewPrivs(err)
            | Self::LandlockUnavailable(err)
            | Self::LandlockCreate(err)
            | Self::LandlockRestrict(err)
            | Self::SeccompInstall(err)
            | Self::Mdwe(err)
            | Self::Io(err) => Some(err),
            Self::UnsupportedPlatform { .. }
            | Self::Usage(_)
            | Self::EmptyPath
            | Self::InteriorNul { .. }
            | Self::SymlinkRejected { .. }
            | Self::SeccompBuild(_) => None,
        }
    }
}

impl From<io::Error> for SandboxError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

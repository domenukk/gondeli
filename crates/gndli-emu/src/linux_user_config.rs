// SPDX-License-Identifier: MIT OR Apache-2.0
//! Host-filesystem confinement policy and streaming stdio hooks for [`LinuxUserEnv`].
//!
//! [`LinuxUserEnv`] is hermetic by default: no guest syscall ever touches the host filesystem.
//! A caller may opt into a confined `--sysroot` view ([`HostFsMode::SysrootReadOnly`] or
//! [`HostFsMode::SysrootReadWrite`]) only when [`LinuxUserConfig::allow_host_fs`] is `true`
//! **and** the surrounding sandbox policy ([`HostFsPolicy`]) permits it. Every other
//! combination fails closed with a typed [`LinuxUserConfigError`].
//!
//! [`LinuxUserEnv`]: crate::linux_user::LinuxUserEnv

use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use crate::linux_user::LinuxUserEnv;

/// Guest view of the host filesystem.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum HostFsMode {
    /// No host filesystem access (only in-memory registered guest files are visible).
    #[default]
    HermeticOnly,
    /// Read-only chroot-style view rooted at the given host directory.
    SysrootReadOnly(PathBuf),
    /// Read-write chroot-style view rooted at the given host directory.
    SysrootReadWrite(PathBuf),
}

impl HostFsMode {
    /// Return the configured sysroot directory, if any.
    #[must_use]
    pub fn sysroot(&self) -> Option<&PathBuf> {
        match self {
            Self::HermeticOnly => None,
            Self::SysrootReadOnly(root) | Self::SysrootReadWrite(root) => Some(root),
        }
    }

    /// Return `true` when guest writes may reach the host sysroot.
    #[must_use]
    pub const fn is_writable(&self) -> bool {
        matches!(self, Self::SysrootReadWrite(_))
    }
}

/// Sandbox decision on whether any host-filesystem access is permissible at all.
///
/// Callers embedding the emulator inside a stricter sandbox (for example an agent session in a
/// locked-down sandbox mode) must pass [`HostFsPolicy::DeniedBySandbox`], which makes any
/// attempt to enable host filesystem access fail closed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HostFsPolicy {
    /// The embedding sandbox allows the caller to opt into host filesystem access.
    #[default]
    Permitted,
    /// The embedding sandbox forbids host filesystem access.
    DeniedBySandbox,
}

/// Construction-time configuration for [`crate::linux_user::LinuxUserEnv`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LinuxUserConfig {
    /// Requested guest filesystem view (default: [`HostFsMode::HermeticOnly`]).
    pub host_fs: HostFsMode,
    /// Explicit opt-in for host filesystem access (default: `false`).
    pub allow_host_fs: bool,
    /// Sandbox policy gating any host filesystem access (default: permitted).
    pub policy: HostFsPolicy,
}

impl LinuxUserConfig {
    /// Validate the gating rules without touching the host filesystem.
    ///
    /// # Errors
    ///
    /// Returns [`LinuxUserConfigError`] when a sysroot is requested without `allow_host_fs`,
    /// when `allow_host_fs` is set while the sandbox policy denies it, or when host filesystem
    /// access is requested on `wasm32`.
    pub fn validate(&self) -> Result<(), LinuxUserConfigError> {
        if self.allow_host_fs && self.policy == HostFsPolicy::DeniedBySandbox {
            return Err(LinuxUserConfigError::DeniedBySandbox);
        }
        if self.host_fs.sysroot().is_none() {
            return Ok(());
        }
        if !self.allow_host_fs {
            return Err(LinuxUserConfigError::HostFsNotAllowed);
        }
        if cfg!(target_arch = "wasm32") {
            return Err(LinuxUserConfigError::UnsupportedTarget);
        }
        Ok(())
    }
}

/// Typed failure while applying a [`LinuxUserConfig`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LinuxUserConfigError {
    /// A sysroot was requested but `allow_host_fs` was not set.
    #[error("host filesystem sysroot requested without allow_host_fs = true")]
    HostFsNotAllowed,
    /// `allow_host_fs` was set but the embedding sandbox policy forbids it.
    #[error("host filesystem access denied by sandbox policy")]
    DeniedBySandbox,
    /// Host filesystem access is not available on this target (`wasm32`).
    #[error("host filesystem access is unsupported on this target")]
    UnsupportedTarget,
    /// The sysroot directory could not be canonicalized or is not a directory.
    #[error("invalid sysroot `{path}`: {reason}")]
    InvalidSysroot {
        /// Display form of the requested sysroot.
        path: String,
        /// Human-readable failure reason.
        reason: String,
    },
}

/// Live consumer of guest `stdout` / `stderr` bytes (in addition to buffered capture).
pub trait GuestOutputSink: Send {
    /// Receive `data` written by the guest to file descriptor `fd` (`1` or `2`).
    fn on_guest_output(&mut self, fd: i32, data: &[u8]);
}

/// Live provider of guest `stdin` bytes, consulted after the buffered `stdin` is exhausted.
pub trait GuestInputSource: Send {
    /// Fill `buf` with up to `buf.len()` bytes and return the count (`0` = end of input).
    fn read_guest_input(&mut self, buf: &mut [u8]) -> usize;
}

// PUBLIC-SDK: embedder adapter (CLI/FFI front ends stream guest stdout/stderr to a writer).
/// [`GuestOutputSink`] adapter forwarding every guest write to a [`std::io::Write`].
pub struct WriterSink<W: std::io::Write + Send> {
    writer: W,
    error: Option<std::io::ErrorKind>,
}

impl<W: std::io::Write + Send> WriterSink<W> {
    /// Wrap `writer`.
    pub const fn new(writer: W) -> Self {
        Self {
            writer,
            error: None,
        }
    }

    /// Return the kind of the first failed forwarded write, if any (later writes are skipped;
    /// the guest still sees its write succeed because the buffered capture is authoritative).
    #[must_use]
    pub const fn error(&self) -> Option<std::io::ErrorKind> {
        self.error
    }

    /// Consume the adapter and return the wrapped writer.
    pub fn into_inner(self) -> W {
        self.writer
    }
}

impl<W: std::io::Write + Send> GuestOutputSink for WriterSink<W> {
    fn on_guest_output(&mut self, _fd: i32, data: &[u8]) {
        if self.error.is_some() {
            return;
        }
        if let Err(err) = self
            .writer
            .write_all(data)
            .and_then(|()| self.writer.flush())
        {
            self.error = Some(err.kind());
        }
    }
}

// PUBLIC-SDK: embedder adapter (CLI/FFI front ends feed live guest stdin from a reader).
/// [`GuestInputSource`] adapter pulling guest `stdin` from a [`std::io::Read`].
pub struct ReaderSource<R: std::io::Read + Send> {
    reader: R,
    error: Option<std::io::ErrorKind>,
}

impl<R: std::io::Read + Send> ReaderSource<R> {
    /// Wrap `reader`.
    pub const fn new(reader: R) -> Self {
        Self {
            reader,
            error: None,
        }
    }

    /// Return the kind of the read error that ended the input stream, if any.
    #[must_use]
    pub const fn error(&self) -> Option<std::io::ErrorKind> {
        self.error
    }
}

impl<R: std::io::Read + Send> GuestInputSource for ReaderSource<R> {
    fn read_guest_input(&mut self, buf: &mut [u8]) -> usize {
        if self.error.is_some() {
            return 0;
        }
        loop {
            match self.reader.read(buf) {
                Ok(n) => return n,
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
                Err(err) => {
                    // A failed source ends guest input like a closed pipe; the cause is kept.
                    self.error = Some(err.kind());
                    return 0;
                }
            }
        }
    }
}

/// Shared handle to a [`GuestOutputSink`].
pub type SharedOutputSink = Arc<Mutex<dyn GuestOutputSink>>;

/// Shared handle to a [`GuestInputSource`].
pub type SharedInputSource = Arc<Mutex<dyn GuestInputSource>>;

/// Optional streaming stdio hooks attached to a [`crate::linux_user::LinuxUserEnv`].
#[derive(Clone, Default)]
pub(crate) struct StdioHooks {
    pub stdout: Option<SharedOutputSink>,
    pub stderr: Option<SharedOutputSink>,
    pub stdin: Option<SharedInputSource>,
}

impl fmt::Debug for StdioHooks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StdioHooks")
            .field("stdout", &self.stdout.is_some())
            .field("stderr", &self.stderr.is_some())
            .field("stdin", &self.stdin.is_some())
            .finish()
    }
}

impl StdioHooks {
    /// Forward `data` written to `fd` (`1`/`2`) to the matching live sink, if any.
    pub fn emit(&self, fd: i32, data: &[u8]) {
        let sink = match fd {
            1 => self.stdout.as_ref(),
            2 => self.stderr.as_ref(),
            _ => None,
        };
        if let Some(shared) = sink
            && let Ok(mut guard) = shared.lock()
        {
            guard.on_guest_output(fd, data);
        }
    }

    /// Pull up to `max` live `stdin` bytes (empty when no source is attached or at EOF).
    pub fn pull_stdin(&self, max: usize) -> Vec<u8> {
        let Some(shared) = self.stdin.as_ref() else {
            return Vec::new();
        };
        let Ok(mut guard) = shared.lock() else {
            return Vec::new();
        };
        let mut buf = vec![0u8; max];
        let n = guard.read_guest_input(&mut buf).min(max);
        buf.truncate(n);
        buf
    }
}

impl LinuxUserEnv {
    /// Create a new environment and apply `config` (see [`LinuxUserEnv::apply_config`]).
    ///
    /// # Errors
    ///
    /// Propagates [`LinuxUserConfigError`] from [`LinuxUserEnv::apply_config`].
    pub fn with_config(config: &LinuxUserConfig) -> Result<Self, LinuxUserConfigError> {
        let mut env = Self::new();
        env.apply_config(config)?;
        Ok(env)
    }

    /// Validate and apply `config`, (re)binding the guest filesystem view.
    ///
    /// On failure the previous filesystem view is left untouched.
    ///
    /// # Errors
    ///
    /// Returns [`LinuxUserConfigError`] when [`LinuxUserConfig::validate`] rejects the gating
    /// combination or the sysroot cannot be canonicalized as a directory.
    pub fn apply_config(&mut self, config: &LinuxUserConfig) -> Result<(), LinuxUserConfigError> {
        config.validate()?;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.fs.host = match &config.host_fs {
                HostFsMode::HermeticOnly => None,
                HostFsMode::SysrootReadOnly(root) => {
                    Some(crate::linux_user_hostfs::ConfinedRoot::new(root, false)?)
                }
                HostFsMode::SysrootReadWrite(root) => {
                    Some(crate::linux_user_hostfs::ConfinedRoot::new(root, true)?)
                }
            };
        }
        self.host_fs_mode = config.host_fs.clone();
        Ok(())
    }

    /// Return the active guest filesystem view.
    #[must_use]
    pub const fn host_fs_mode(&self) -> &HostFsMode {
        &self.host_fs_mode
    }

    /// Register an in-memory read-only guest file visible to `openat`/`stat`/`mmap` and to the
    /// `PT_INTERP` loader at absolute guest path `guest_path` (works on every target,
    /// including `wasm32`, and takes precedence over the host sysroot).
    pub fn register_guest_file(&mut self, guest_path: &str, bytes: Vec<u8>) {
        let norm = crate::linux_user_fs::normalize_guest_path(guest_path);
        let _prev = self.fs.virtual_files.insert(norm, Arc::new(bytes));
    }

    /// Attach (or detach with `None`) a live sink receiving guest `stdout` writes.
    pub fn set_stdout_sink(&mut self, sink: Option<SharedOutputSink>) {
        self.stdio.stdout = sink;
    }

    /// Attach (or detach with `None`) a live sink receiving guest `stderr` writes.
    pub fn set_stderr_sink(&mut self, sink: Option<SharedOutputSink>) {
        self.stdio.stderr = sink;
    }

    /// Attach (or detach with `None`) a live `stdin` source consulted once the buffered
    /// `stdin` (see [`LinuxUserEnv::set_stdin`]) is exhausted.
    pub fn set_stdin_source(&mut self, source: Option<SharedInputSource>) {
        self.stdio.stdin = source;
    }
}

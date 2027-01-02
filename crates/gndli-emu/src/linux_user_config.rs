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
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::linux_user::LinuxUserEnv;
use crate::linux_user_hooks::{MockNetEvent, SharedSyscallHook, SyscallTraceEntry};
use crate::linux_user_limits::UntrustedLimits;
use crate::linux_user_vfs::{
    CowVfs, RootfsLoadReport, VfsError, load_rootfs_tar, load_rootfs_tar_path,
};

/// Canonical network isolation mode for [`LinuxUserEnv`].
///
/// Defaults to [`LinuxNetMode::Disabled`] (fail-closed: all guest `socket`/`socketpair` calls
/// return `EACCES`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LinuxNetMode {
    /// No networking allowed; guest `socket`/`socketpair` fails closed with `EACCES`.
    #[default]
    Disabled,
    /// Pure-Rust in-memory loopback TCP/UDP/Unix socket engine with hook interception (zero host sockets).
    Mock,
    /// Portable host networking via `std::net` / Unix domain sockets (denied in secure mode and on `wasm32`).
    Host,
}

impl LinuxNetMode {
    /// Parse a canonical CLI/config network mode string (`"none"`, `"mock"`, `"host"`).
    ///
    /// # Errors
    ///
    /// Returns [`LinuxUserConfigError::InvalidNetMode`] for unrecognized values.
    pub fn parse(raw: &str) -> Result<Self, LinuxUserConfigError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Self::Disabled),
            "mock" => Ok(Self::Mock),
            "host" => Ok(Self::Host),
            other => Err(LinuxUserConfigError::InvalidNetMode(other.to_string())),
        }
    }

    /// Return the canonical string representation (`"none"`, `"mock"`, `"host"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "none",
            Self::Mock => "mock",
            Self::Host => "host",
        }
    }

    /// Return `true` when this mode opens real host OS sockets.
    #[must_use]
    pub const fn allows_host_sockets(self) -> bool {
        matches!(self, Self::Host)
    }

    /// Return `true` when this mode is permissible under `--secure` / `--secure-os`.
    #[must_use]
    pub const fn is_safe_mode_allowed(self) -> bool {
        !matches!(self, Self::Host)
    }
}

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
    /// Unknown `--net` mode string.
    #[error("invalid network mode `{0}` (expected none, mock, or host)")]
    InvalidNetMode(String),
}

impl LinuxUserConfigError {
    /// Return `true` when this error represents a sandbox policy denial.
    #[must_use]
    pub const fn is_sandbox_denial(&self) -> bool {
        matches!(self, Self::DeniedBySandbox)
    }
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
        if config.policy == HostFsPolicy::DeniedBySandbox && self.net.mode == LinuxNetMode::Host {
            return Err(LinuxUserConfigError::DeniedBySandbox);
        }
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
        self.sandbox_policy = config.policy;
        if config.policy == HostFsPolicy::DeniedBySandbox {
            self.secure = true;
            self.net.allow_disabled_unix_socketpair = false;
        }
        Ok(())
    }

    /// Return the active guest filesystem view.
    #[must_use]
    pub const fn host_fs_mode(&self) -> &HostFsMode {
        &self.host_fs_mode
    }

    /// Configure the guest networking mode (`Disabled`, `Mock`, or `Host`).
    ///
    /// # Errors
    ///
    /// Fails closed with [`LinuxUserConfigError::DeniedBySandbox`] when `Host` is requested under
    /// [`HostFsPolicy::DeniedBySandbox`], or [`LinuxUserConfigError::UnsupportedTarget`] on `wasm32`.
    pub fn set_net_mode(&mut self, mode: LinuxNetMode) -> Result<(), LinuxUserConfigError> {
        if mode == LinuxNetMode::Host {
            if self.sandbox_policy == HostFsPolicy::DeniedBySandbox || self.secure {
                return Err(LinuxUserConfigError::DeniedBySandbox);
            }
            if cfg!(target_arch = "wasm32") {
                return Err(LinuxUserConfigError::UnsupportedTarget);
            }
        }
        self.net.mode = mode;
        Ok(())
    }

    /// Return the active [`LinuxNetMode`].
    #[must_use]
    pub const fn net_mode(&self) -> LinuxNetMode {
        self.net.mode
    }

    /// Explicitly allow or deny in-process `AF_UNIX` `socketpair` while `net_mode == Disabled`.
    ///
    /// Always defaults to `false` (strict fail-closed). Fails closed with
    /// [`LinuxUserConfigError::DeniedBySandbox`] when `allow == true` under secure mode.
    ///
    /// # Errors
    ///
    /// Returns [`LinuxUserConfigError::DeniedBySandbox`] if enabling under sandbox denial.
    pub fn set_allow_local_socketpair(&mut self, allow: bool) -> Result<(), LinuxUserConfigError> {
        if allow && (self.sandbox_policy == HostFsPolicy::DeniedBySandbox || self.secure) {
            return Err(LinuxUserConfigError::DeniedBySandbox);
        }
        self.net.allow_disabled_unix_socketpair = allow;
        Ok(())
    }

    /// Apply hard resource and determinism limits ([`UntrustedLimits`]).
    pub fn set_limits(&mut self, limits: UntrustedLimits) {
        self.limits = limits;
        self.deadline.reset();
        if let Some(ref mut vfs) = self.fs.cow_vfs {
            vfs.set_max_bytes(limits.max_vfs_bytes);
        }
    }

    /// Borrow the active [`UntrustedLimits`].
    #[must_use]
    pub const fn limits(&self) -> &UntrustedLimits {
        &self.limits
    }

    /// Arm the internal wall-clock/step deadline tracker starting at the current point.
    pub fn start_deadline(&mut self) {
        self.deadline.arm(0);
    }

    /// Mount a bounded in-memory [`CowVfs`] overlay (over any read-only host sysroot or standalone).
    pub fn mount_cow_vfs(&mut self, mut vfs: CowVfs) {
        vfs.ensure_standard_devices();
        let cap = vfs.max_bytes().min(self.limits.max_vfs_bytes);
        vfs.set_max_bytes(cap);
        self.fs.cow_vfs = Some(vfs);
    }

    /// Borrow the mounted [`CowVfs`], if one has been mounted.
    #[must_use]
    pub const fn cow_vfs(&self) -> Option<&CowVfs> {
        self.fs.cow_vfs.as_ref()
    }

    /// Mutably borrow the mounted [`CowVfs`], initializing a bounded overlay if none exists yet.
    pub fn cow_vfs_mut(&mut self) -> &mut CowVfs {
        let cap = self.limits.max_vfs_bytes;
        self.fs.cow_vfs.get_or_insert_with(|| CowVfs::new(cap))
    }

    /// Load a `.tar`, `.tar.gz`/`.tgz`, or OCI image tarball from memory and mount it as the active [`CowVfs`].
    ///
    /// # Errors
    ///
    /// Propagates [`VfsError`] on path traversal, symlink escape, quota overflow, or invalid archive.
    pub fn load_rootfs_tar(
        &mut self,
        bytes: &[u8],
        max_bytes: usize,
    ) -> Result<RootfsLoadReport, VfsError> {
        let cap = max_bytes.min(self.limits.max_vfs_bytes);
        let (vfs, report) = load_rootfs_tar(bytes, cap)?;
        if let Some(ref wd) = report.oci_workdir {
            self.cwd = crate::linux_user_vfs::normalize_vfs_path(wd);
        }
        self.fs.cow_vfs = Some(vfs);
        Ok(report)
    }

    /// Load a `.tar`, `.tar.gz`/`.tgz`, or OCI image tarball from host file `path` and mount it as the active [`CowVfs`].
    ///
    /// # Errors
    ///
    /// Propagates [`VfsError`] on I/O error, path traversal, symlink escape, quota overflow, or `wasm32`.
    pub fn load_rootfs_tar_path(
        &mut self,
        path: &Path,
        max_bytes: usize,
    ) -> Result<RootfsLoadReport, VfsError> {
        let cap = max_bytes.min(self.limits.max_vfs_bytes);
        let (vfs, report) = load_rootfs_tar_path(path, cap)?;
        if let Some(ref wd) = report.oci_workdir {
            self.cwd = crate::linux_user_vfs::normalize_vfs_path(wd);
        }
        self.fs.cow_vfs = Some(vfs);
        Ok(report)
    }

    /// Read a guest file from the active filesystem view (`CowVfs`, virtual files, or confined sysroot).
    #[must_use]
    pub fn read_guest_file(&self, path: &str) -> Option<Vec<u8>> {
        let abs = if path.starts_with('/') {
            path.to_string()
        } else {
            format!("/{path}")
        };
        if let Ok(bytes) = self.fs.read_whole_file(&abs) {
            return Some(bytes);
        }
        None
    }

    /// Set the guest working directory (`getcwd` / relative path base).
    pub fn set_cwd(&mut self, cwd: &str) {
        self.cwd = crate::linux_user_vfs::normalize_vfs_path(cwd);
    }

    /// Return the current guest working directory.
    #[must_use]
    pub fn cwd(&self) -> &str {
        &self.cwd
    }

    /// Attach or detach a [`crate::SyscallHook`] intercepting guest syscalls and mock sockets.
    pub fn set_syscall_hook(&mut self, hook: Option<SharedSyscallHook>) {
        self.syscall_hook.set(hook);
    }

    /// Enable (when `max_entries > 0`) or disable (`0`) the structured syscall trace log.
    pub fn set_syscall_trace_limit(&mut self, max_entries: usize) {
        self.syscall_trace_limit = max_entries;
    }

    /// Borrow recorded structured syscall trace entries.
    #[must_use]
    pub fn syscall_trace(&self) -> &[SyscallTraceEntry] {
        &self.syscall_trace
    }

    /// Clear all recorded syscall trace entries.
    pub fn clear_syscall_trace(&mut self) {
        self.syscall_trace.clear();
    }

    /// Borrow recorded `LinuxNetMode::Mock` socket events.
    #[must_use]
    pub fn mock_net_events(&self) -> &[MockNetEvent] {
        &self.net.mock_events
    }

    /// Clear recorded `LinuxNetMode::Mock` socket events.
    pub fn clear_mock_net_events(&mut self) {
        self.net.mock_events.clear();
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

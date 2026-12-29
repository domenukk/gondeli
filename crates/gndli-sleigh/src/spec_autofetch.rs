// SPDX-License-Identifier: MIT OR Apache-2.0
//! BLAKE3-verified on-demand downloader for Ghidra `12.2` processor specifications.
//!
//! Fetches missing specification files for a pinned
//! [`RemoteProcessorFamily`](crate::spec_catalog::RemoteProcessorFamily) using `curl`
//! restricted to HTTPS (`--proto =https --proto-redir =https --tlsv1.2`) by default. A `file://`
//! base URL is permitted **only** when explicitly configured via `GONDELI_SPEC_BASE_URL` (or
//! [`RemoteFetchOptions::base_url`]) for offline mirrors and hermetic tests.
//!
//! Every downloaded file has its exact byte length and constant-time BLAKE3 digest verified in
//! memory; all missing files of a family must pass verification before any file is written
//! atomically to disk with symlink-safe directory creation (including macOS trusted root symlinks
//! `/tmp`, `/var`, and `/etc`). On `wasm32`, all fetch entry points compile cleanly and fail
//! closed with [`RemoteFetchError::UnsupportedTarget`].

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[cfg(not(target_arch = "wasm32"))]
use crate::spec_catalog::list_remote_families;

/// Default upstream base URL pointing to the pinned Ghidra `12.2` `Processors/` tree.
// PUBLIC-SDK: exported for documentation, CLI output, and callers inspecting the upstream pin.
pub const DEFAULT_SPEC_BASE_URL: &str = "https://raw.githubusercontent.com/NationalSecurityAgency/ghidra/Ghidra_12.2_build/Ghidra/Processors";

/// Environment variable overriding [`DEFAULT_SPEC_BASE_URL`] (also required to opt into `file://`).
// PUBLIC-SDK: shared environment-variable name for CLI and documentation.
pub const ENV_SPEC_BASE_URL: &str = "GONDELI_SPEC_BASE_URL";

/// Environment variable disabling all remote spec downloads (`1`, `true`, or `yes`).
// PUBLIC-SDK: shared environment-variable name for CLI and documentation.
pub const ENV_OFFLINE: &str = "GONDELI_OFFLINE";

/// Environment variable disabling implicit on-demand spec auto-downloads (`1`, `true`, or `yes`).
// PUBLIC-SDK: shared environment-variable name for CLI and documentation.
pub const ENV_NO_AUTO_FETCH: &str = "GONDELI_NO_AUTO_FETCH";

/// Maximum permitted byte length of a single downloaded specification file (`16 MiB`).
// PUBLIC-SDK: shared upper bound passed to `curl --max-filesize` and enforced on stdout reads.
pub const MAX_REMOTE_FILE_BYTES: usize = 16 * 1024 * 1024;

/// Default per-file transfer timeout passed to `curl --max-time`, in seconds.
// PUBLIC-SDK: shared transfer timeout constant.
pub const DEFAULT_FETCH_TIMEOUT_SECS: u32 = 30;

/// Errors returned by [`crate::spec_autofetch`] operations.
#[derive(Debug, Error)]
pub enum RemoteFetchError {
    /// Query did not match any known Ghidra `12.2` processor family, language prefix, or alias.
    #[error("unknown remote processor family or language `{0}`")]
    UnknownFamily(String),
    /// Fetch was blocked by sandbox mode (`--secure`), offline policy, or auto-fetch opt-out.
    #[error("remote spec fetching is disabled: {0}")]
    Disabled(String),
    /// Configured `GONDELI_SPEC_BASE_URL` (or override) used a forbidden scheme or invalid syntax.
    #[error("invalid spec base URL `{url}`: {reason}")]
    InvalidBaseUrl {
        /// Offending base URL string.
        url: String,
        /// Rejection reason.
        reason: String,
    },
    /// Transfer failed (missing `curl`, non-zero exit status, timeout, or HTTP error).
    #[error("download failed for `{subject}`: {reason}")]
    DownloadFailed {
        /// `<Family>/<rel_path>` label.
        subject: String,
        /// Diagnostic message.
        reason: String,
    },
    /// Downloaded payload byte count did not match the pinned catalog size (or exceeded limits).
    #[error("size mismatch for `{subject}`: expected {expected} bytes, got {actual} bytes")]
    SizeMismatch {
        /// `<Family>/<rel_path>` label.
        subject: String,
        /// Expected exact byte length.
        expected: u64,
        /// Observed byte length.
        actual: u64,
    },
    /// Computed BLAKE3 digest differed from the pinned catalog entry.
    #[error("BLAKE3 digest mismatch for `{subject}`: expected {expected}, got {actual}")]
    DigestMismatch {
        /// `<Family>/<rel_path>` label.
        subject: String,
        /// Expected lowercase 64-char hex digest.
        expected: String,
        /// Actual computed lowercase 64-char hex digest.
        actual: String,
    },
    /// Destination path contained a symlink, traversal component, or non-regular file.
    #[error("unsafe spec path `{path}`: {reason}")]
    UnsafePath {
        /// Offending path string.
        path: String,
        /// Rejection reason.
        reason: String,
    },
    /// Cumulative staged bytes for one family exceeded the safety ceiling.
    #[error("spec family `{family}` exceeds staged download limit of {limit} bytes")]
    FamilyTooLarge {
        /// Family name.
        family: String,
        /// Configured byte ceiling.
        limit: usize,
    },
    /// Remote downloading is unavailable on `wasm32`.
    #[error("remote spec fetching is unsupported on wasm32")]
    UnsupportedTarget,
    /// Host filesystem or process I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Policy and endpoint options for [`fetch_remote_family_with_options`] and
/// [`fetch_all_remote_families_with_options`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RemoteFetchOptions {
    /// Optional explicit base URL override (equivalent to setting `GONDELI_SPEC_BASE_URL`).
    pub base_url: Option<String>,
    /// When `true`, abort immediately with [`RemoteFetchError::Disabled`] (set under `--secure`).
    pub sandbox_secure: bool,
    /// When `true`, also refuse when `GONDELI_NO_AUTO_FETCH=1` is set (used for implicit
    /// on-demand auto-fetch; leave `false` for explicit user `gndli spec fetch --remote`).
    pub is_auto_fetch: bool,
    /// When `true`, abort immediately with [`RemoteFetchError::Disabled`].
    pub offline: bool,
}

/// Summary returned after fetching and verifying a single
/// [`RemoteProcessorFamily`](crate::spec_catalog::RemoteProcessorFamily).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteFamilyFetchReport {
    /// Canonical Ghidra processor family name (e.g. `"PowerPC"`, `"BPF"`).
    pub family: String,
    /// Destination root directory where `<family>/<rel_path>` files reside.
    pub dest_dir: String,
    /// Number of files newly downloaded, BLAKE3-verified, and atomically written.
    pub files_downloaded: usize,
    /// Number of files already present with matching size and BLAKE3 digest.
    pub files_skipped: usize,
    /// Total bytes newly downloaded and written.
    pub bytes_downloaded: u64,
    /// Total bytes across all pinned files in the family (downloaded + skipped).
    pub total_bytes: u64,
}

/// Summary returned after fetching and verifying all 38 remote processor families.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteAllFetchReport {
    /// Destination root directory where all `<family>/<rel_path>` files reside.
    pub dest_dir: String,
    /// Per-family fetch reports in canonical sorted order.
    pub families: Vec<RemoteFamilyFetchReport>,
    /// Total files newly downloaded across all families.
    pub files_downloaded: usize,
    /// Total files already present and verified across all families.
    pub files_skipped: usize,
    /// Total bytes newly downloaded across all families.
    pub bytes_downloaded: u64,
    /// Total bytes across all pinned files in the catalog.
    pub total_bytes: u64,
}

#[cfg(not(target_arch = "wasm32"))]
fn env_flag_enabled(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|val| {
        let lossy = val.to_string_lossy();
        let trimmed = lossy.trim();
        trimmed == "1"
            || trimmed.eq_ignore_ascii_case("true")
            || trimmed.eq_ignore_ascii_case("yes")
    })
}

/// Return `true` when `GONDELI_OFFLINE` is enabled (`1`, `true`, or `yes`), or on `wasm32`.
// PUBLIC-SDK: exposed for CLI and callers checking offline mode.
#[must_use]
pub fn is_spec_fetch_offline() -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        true
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        env_flag_enabled(ENV_OFFLINE)
    }
}

/// Return `true` when implicit on-demand spec auto-fetching is disabled (`GONDELI_OFFLINE` or
/// `GONDELI_NO_AUTO_FETCH` enabled, or on `wasm32`).
#[must_use]
pub fn is_spec_auto_fetch_disabled() -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        true
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        env_flag_enabled(ENV_OFFLINE) || env_flag_enabled(ENV_NO_AUTO_FETCH)
    }
}

/// Return the default user-local spec store (`$XDG_DATA_HOME/gndli/specs` when `XDG_DATA_HOME` is
/// absolute, else `$HOME/.local/share/gndli/specs`), or `None` on `wasm32` / unset environment.
// PUBLIC-SDK: exposed for callers needing the default XDG spec installation path.
#[must_use]
pub fn default_remote_specs_dir() -> Option<PathBuf> {
    #[cfg(target_arch = "wasm32")]
    {
        None
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
            let base = PathBuf::from(xdg);
            if base.is_absolute() {
                return Some(base.join("gndli/specs"));
            }
        }
        let base = PathBuf::from(std::env::var_os("HOME").filter(|v| !v.is_empty())?);
        base.is_absolute()
            .then(|| base.join(".local/share/gndli/specs"))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn check_fetch_policy(options: &RemoteFetchOptions) -> Result<(), RemoteFetchError> {
    if options.sandbox_secure {
        return Err(RemoteFetchError::Disabled(
            "forbidden in --secure mode".to_string(),
        ));
    }
    if options.offline || is_spec_fetch_offline() {
        return Err(RemoteFetchError::Disabled(format!("{ENV_OFFLINE} is set")));
    }
    if options.is_auto_fetch && env_flag_enabled(ENV_NO_AUTO_FETCH) {
        return Err(RemoteFetchError::Disabled(format!(
            "{ENV_NO_AUTO_FETCH} is set"
        )));
    }
    Ok(())
}

/// Download, BLAKE3-verify in memory, and atomically install one processor family (matched by
/// family name, alias, or Ghidra language ID) into `dest_dir`.
///
/// Honors `GONDELI_SPEC_BASE_URL` (defaulting to [`DEFAULT_SPEC_BASE_URL`]; `file://` is allowed
/// only when `GONDELI_SPEC_BASE_URL` explicitly starts with `file://`) and fails closed when
/// `GONDELI_OFFLINE=1` or on `wasm32`. Already-present verified files are skipped.
// PUBLIC-SDK: primary entry point for `gndli spec fetch --remote <family>`.
pub fn fetch_remote_family(
    query: &str,
    dest_dir: &Path,
) -> Result<RemoteFamilyFetchReport, RemoteFetchError> {
    fetch_remote_family_with_options(query, dest_dir, &RemoteFetchOptions::default())
}

/// Download, BLAKE3-verify, and atomically install all 38 processor families into `dest_dir`.
///
/// Honors `GONDELI_SPEC_BASE_URL` and fails closed when `GONDELI_OFFLINE=1` or on `wasm32`.
// PUBLIC-SDK: primary entry point for `gndli spec fetch --remote all`.
pub fn fetch_all_remote_families(
    dest_dir: &Path,
) -> Result<RemoteAllFetchReport, RemoteFetchError> {
    fetch_all_remote_families_with_options(dest_dir, &RemoteFetchOptions::default())
}

/// Variant of [`fetch_remote_family`] accepting explicit [`RemoteFetchOptions`].
pub fn fetch_remote_family_with_options(
    query: &str,
    dest_dir: &Path,
    options: &RemoteFetchOptions,
) -> Result<RemoteFamilyFetchReport, RemoteFetchError> {
    #[cfg(target_arch = "wasm32")]
    {
        let _unused = (query, dest_dir, options);
        Err(RemoteFetchError::UnsupportedTarget)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        check_fetch_policy(options)?;
        let family = crate::spec_catalog::resolve_family_for_lang_or_arch(query)
            .ok_or_else(|| RemoteFetchError::UnknownFamily(query.trim().to_string()))?;
        let base = host::resolve_base_url(options.base_url.as_deref())?;
        host::fetch_family_verified(family, dest_dir, &base)
    }
}

/// Variant of [`fetch_all_remote_families`] accepting explicit [`RemoteFetchOptions`].
// PUBLIC-SDK: options-enabled variant of `fetch_all_remote_families`.
pub fn fetch_all_remote_families_with_options(
    dest_dir: &Path,
    options: &RemoteFetchOptions,
) -> Result<RemoteAllFetchReport, RemoteFetchError> {
    #[cfg(target_arch = "wasm32")]
    {
        let _unused = (dest_dir, options);
        Err(RemoteFetchError::UnsupportedTarget)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        check_fetch_policy(options)?;
        let base = host::resolve_base_url(options.base_url.as_deref())?;
        let all = list_remote_families();
        let mut reports = Vec::with_capacity(all.len());
        let mut files_downloaded = 0usize;
        let mut files_skipped = 0usize;
        let mut bytes_downloaded = 0u64;
        let mut total_bytes = 0u64;
        for family in all {
            let rep = host::fetch_family_verified(family, dest_dir, &base)?;
            files_downloaded = files_downloaded.saturating_add(rep.files_downloaded);
            files_skipped = files_skipped.saturating_add(rep.files_skipped);
            bytes_downloaded = bytes_downloaded.saturating_add(rep.bytes_downloaded);
            total_bytes = total_bytes.saturating_add(rep.total_bytes);
            reports.push(rep);
        }
        Ok(RemoteAllFetchReport {
            dest_dir: dest_dir.display().to_string(),
            families: reports,
            files_downloaded,
            files_skipped,
            bytes_downloaded,
            total_bytes,
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod host {
    use std::fs::{self, OpenOptions};
    use std::io::{ErrorKind, Read as _, Write as _};
    use std::path::{Component, Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{
        DEFAULT_FETCH_TIMEOUT_SECS, DEFAULT_SPEC_BASE_URL, ENV_SPEC_BASE_URL,
        MAX_REMOTE_FILE_BYTES, RemoteFamilyFetchReport, RemoteFetchError,
    };
    use crate::spec_catalog::{RemoteProcessorFamily, RemoteSpecFile};
    use crate::spec_fetch::{
        DEFAULT_SPEC_MAX_DEPTH, SpecFetchError, normalize_rel_path, verify_single_file_bytes,
    };

    const HTTPS_SCHEME: &str = "https://";
    const FILE_SCHEME: &str = "file://";
    const MAX_FAMILY_TOTAL_BYTES: usize = 64 * 1024 * 1024;
    const MAX_CURL_STDERR_BYTES: usize = 4 * 1024;
    const MAX_TMP_ATTEMPTS: u32 = 128;

    #[cfg(target_os = "macos")]
    const OS_TRUSTED_ROOT_SYMLINKS: &[&str] = &["tmp", "var", "etc"];
    #[cfg(not(target_os = "macos"))]
    const OS_TRUSTED_ROOT_SYMLINKS: &[&str] = &[];

    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum FetchProtocol {
        Https,
        File,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(super) struct ValidatedBaseUrl {
        pub(super) url: String,
        pub(super) protocol: FetchProtocol,
    }

    #[derive(Clone, Copy, Debug)]
    pub(super) struct TrustedRootPolicy<'a> {
        pub(super) root: &'a Path,
        pub(super) names: &'a [&'static str],
    }

    impl TrustedRootPolicy<'static> {
        pub(super) fn os_default() -> Self {
            Self {
                root: Path::new("/"),
                names: OS_TRUSTED_ROOT_SYMLINKS,
            }
        }
    }

    fn dl_err(subject: &str, reason: impl Into<String>) -> RemoteFetchError {
        RemoteFetchError::DownloadFailed {
            subject: subject.to_string(),
            reason: reason.into(),
        }
    }

    fn size_err(subject: &str, expected: u64, actual: u64) -> RemoteFetchError {
        RemoteFetchError::SizeMismatch {
            subject: subject.to_string(),
            expected,
            actual,
        }
    }

    fn url_err(url: impl Into<String>, reason: impl Into<String>) -> RemoteFetchError {
        RemoteFetchError::InvalidBaseUrl {
            url: url.into(),
            reason: reason.into(),
        }
    }

    fn bad_family_len(family: &str) -> RemoteFetchError {
        RemoteFetchError::FamilyTooLarge {
            family: family.to_string(),
            limit: MAX_FAMILY_TOTAL_BYTES,
        }
    }

    fn map_spec_err(err: SpecFetchError) -> RemoteFetchError {
        match err {
            SpecFetchError::DigestMismatch {
                subject,
                expected,
                actual,
            } => RemoteFetchError::DigestMismatch {
                subject,
                expected,
                actual,
            },
            SpecFetchError::UnsafePath { path, reason } => {
                RemoteFetchError::UnsafePath { path, reason }
            }
            SpecFetchError::Io(io_err) => RemoteFetchError::Io(io_err),
            other => dl_err("spec", other.to_string()),
        }
    }

    fn unsafe_path(path: &Path, reason: &str) -> RemoteFetchError {
        RemoteFetchError::UnsafePath {
            path: path.display().to_string(),
            reason: reason.to_string(),
        }
    }

    pub(super) fn resolve_base_url(
        override_url: Option<&str>,
    ) -> Result<ValidatedBaseUrl, RemoteFetchError> {
        let (raw, explicit) = match override_url {
            Some(u) => (u.to_string(), true),
            None => match std::env::var_os(ENV_SPEC_BASE_URL) {
                Some(val) if !val.is_empty() => {
                    let s = val.into_string().map_err(|_os| {
                        url_err(
                            format!("<non-UTF-8 {ENV_SPEC_BASE_URL}>"),
                            "base URL must be valid UTF-8",
                        )
                    })?;
                    (s, true)
                }
                _ => (DEFAULT_SPEC_BASE_URL.to_string(), false),
            },
        };
        validate_base_url(&raw, explicit)
    }

    pub(super) fn validate_base_url(
        raw: &str,
        explicit: bool,
    ) -> Result<ValidatedBaseUrl, RemoteFetchError> {
        let trimmed = raw.trim().trim_end_matches('/');
        if trimmed.is_empty()
            || trimmed
                .chars()
                .any(|c| c.is_control() || c.is_ascii_whitespace() || c == '?' || c == '#')
        {
            return Err(url_err(
                raw,
                "base URL must be non-empty and contain no whitespace, control chars, `?`, or `#`",
            ));
        }
        let (protocol, body) = if let Some(rest) = trimmed.strip_prefix(HTTPS_SCHEME) {
            (FetchProtocol::Https, rest)
        } else if let Some(rest) = trimmed.strip_prefix(FILE_SCHEME) {
            if !explicit {
                return Err(url_err(
                    raw,
                    format!("`file://` requires explicit `{ENV_SPEC_BASE_URL}` configuration"),
                ));
            }
            (FetchProtocol::File, rest)
        } else {
            return Err(url_err(
                raw,
                format!(
                    "only `https://` URLs are permitted (or `file://` when explicitly set via `{ENV_SPEC_BASE_URL}`)"
                ),
            ));
        };
        if body.is_empty() || body.split('/').any(|seg| seg == "..") {
            return Err(url_err(raw, "base URL host/path is empty or contains `..`"));
        }
        Ok(ValidatedBaseUrl {
            url: trimmed.to_string(),
            protocol,
        })
    }

    fn is_trusted_root_symlink(path: &Path, policy: TrustedRootPolicy<'_>) -> bool {
        if policy.names.is_empty() {
            return false;
        }
        let Ok(rel) = path.strip_prefix(policy.root) else {
            return false;
        };
        let Some(name) = rel.to_str().filter(|n| policy.names.contains(n)) else {
            return false;
        };
        let Ok(target) = fs::read_link(path) else {
            return false;
        };
        let expected_rel = format!("private/{name}");
        let private_dir = policy.root.join("private");
        let expected_abs = private_dir.join(name);
        if target != Path::new(&expected_rel) && target != expected_abs {
            return false;
        }
        let is_real_dir = |p: &Path| {
            fs::symlink_metadata(p).is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir())
        };
        is_real_dir(&private_dir) && is_real_dir(&expected_abs)
    }

    fn walk_dir_no_symlink(
        dir: &Path,
        policy: TrustedRootPolicy<'_>,
        create: bool,
    ) -> Result<(), RemoteFetchError> {
        if dir.as_os_str().is_empty() || dir.components().any(|c| matches!(c, Component::ParentDir))
        {
            return Err(unsafe_path(dir, "empty path or `..` component disallowed"));
        }
        let mut cur = PathBuf::new();
        for comp in dir.components() {
            cur.push(comp);
            match fs::symlink_metadata(&cur) {
                Ok(m) if m.file_type().is_symlink() && is_trusted_root_symlink(&cur, policy) => {}
                Ok(m) if m.file_type().is_symlink() => {
                    return Err(unsafe_path(&cur, "symlink directory disallowed"));
                }
                Ok(m) if !m.is_dir() => {
                    return Err(unsafe_path(&cur, "path component is not a directory"));
                }
                Ok(_) => {}
                Err(e) if e.kind() == ErrorKind::NotFound && create => fs::create_dir(&cur)?,
                Err(e) if e.kind() == ErrorKind::NotFound => break,
                Err(e) => return Err(RemoteFetchError::Io(e)),
            }
        }
        Ok(())
    }

    fn read_regular_nofollow_bounded(
        path: &Path,
        max_bytes: usize,
    ) -> Result<Vec<u8>, RemoteFetchError> {
        let mut oo = OpenOptions::new();
        let _r = oo.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            let _f = oo.custom_flags(o_nofollow_const());
        }
        let file = oo.open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(unsafe_path(path, "must be a regular file"));
        }
        read_stream_bounded(file, max_bytes)
    }

    #[cfg(unix)]
    const fn o_nofollow_const() -> i32 {
        #[cfg(all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
            )
        ))]
        {
            const O_NOFOLLOW_LINUX_ARM_PPC: i32 = 0x8000;
            O_NOFOLLOW_LINUX_ARM_PPC
        }
        #[cfg(all(
            any(target_os = "linux", target_os = "android"),
            not(any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
            ))
        ))]
        {
            const O_NOFOLLOW_LINUX_GENERIC: i32 = 0x20000;
            O_NOFOLLOW_LINUX_GENERIC
        }
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "dragonfly",
        ))]
        {
            const O_NOFOLLOW_BSD_DARWIN: i32 = 0x0100;
            O_NOFOLLOW_BSD_DARWIN
        }
        #[cfg(not(any(
            target_os = "linux",
            target_os = "android",
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "dragonfly",
        )))]
        {
            0
        }
    }

    fn read_stream_bounded<R: std::io::Read>(
        reader: R,
        max_bytes: usize,
    ) -> Result<Vec<u8>, RemoteFetchError> {
        let mut buf = Vec::new();
        let cap = (max_bytes as u64).saturating_add(1);
        let _n = reader.take(cap).read_to_end(&mut buf)?;
        Ok(buf)
    }

    fn write_atomic_no_symlink(
        dest: &Path,
        data: &[u8],
        policy: TrustedRootPolicy<'_>,
    ) -> Result<(), RemoteFetchError> {
        let parent = dest
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        walk_dir_no_symlink(parent, policy, true)?;
        match fs::symlink_metadata(dest) {
            Ok(m) if m.file_type().is_symlink() || !m.is_file() => {
                return Err(unsafe_path(dest, "destination is not a regular file"));
            }
            Ok(_) => {}
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(RemoteFetchError::Io(e)),
        }
        let pid = std::process::id();
        for _ in 0..MAX_TMP_ATTEMPTS {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let cand = parent.join(format!(".gndli-remote-{pid}-{seq}.tmp"));
            match OpenOptions::new().write(true).create_new(true).open(&cand) {
                Ok(mut f) => {
                    let res = f.write_all(data).and_then(|()| f.sync_data());
                    drop(f);
                    if let Err(err) = res.and_then(|()| fs::rename(&cand, dest)) {
                        let _rm = fs::remove_file(&cand);
                        return Err(RemoteFetchError::Io(err));
                    }
                    return Ok(());
                }
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(RemoteFetchError::Io(e)),
            }
        }
        Err(RemoteFetchError::Io(std::io::Error::new(
            ErrorKind::AlreadyExists,
            "temporary filenames exhausted",
        )))
    }

    fn fetch_file_bytes(
        base: &ValidatedBaseUrl,
        subject: &str,
        expected_size: u32,
    ) -> Result<Vec<u8>, RemoteFetchError> {
        let size_usize = usize::try_from(expected_size)
            .map_err(|_e| size_err(subject, u64::from(expected_size), 0))?;
        if size_usize > MAX_REMOTE_FILE_BYTES {
            return Err(size_err(
                subject,
                MAX_REMOTE_FILE_BYTES as u64,
                u64::from(expected_size),
            ));
        }
        let url = format!("{}/{subject}", base.url);
        let mut cmd = Command::new("curl");
        let proto_args: &[&str] = match base.protocol {
            FetchProtocol::Https => &[
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--tlsv1.2",
                "-fsSL",
            ],
            FetchProtocol::File => &["--proto", "=file", "--proto-redir", "=file", "-fsS"],
        };
        let _a = cmd
            .args(proto_args)
            .args(["--max-time", &DEFAULT_FETCH_TIMEOUT_SECS.to_string()])
            .args(["--max-filesize", &MAX_REMOTE_FILE_BYTES.to_string()])
            .args(["--", &url])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd
            .spawn()
            .map_err(|err| dl_err(subject, format!("failed to spawn `curl`: {err}")))?;
        let (Some(stdout_pipe), Some(stderr_pipe)) = (child.stdout.take(), child.stderr.take())
        else {
            let (_k, _w) = (child.kill(), child.wait());
            return Err(dl_err(subject, "missing curl stdio pipe"));
        };
        let (stdout_res, stderr_res) = std::thread::scope(|scope| {
            let err_h = scope.spawn(|| read_stream_bounded(stderr_pipe, MAX_CURL_STDERR_BYTES));
            let out = read_stream_bounded(stdout_pipe, MAX_REMOTE_FILE_BYTES);
            let err = err_h.join().unwrap_or_else(|_panic| Ok(Vec::new()));
            (out, err)
        });
        let stdout = stdout_res?;
        if stdout.len() > MAX_REMOTE_FILE_BYTES {
            let (_k, _w) = (child.kill(), child.wait());
            return Err(size_err(
                subject,
                u64::from(expected_size),
                stdout.len() as u64,
            ));
        }
        let status = child.wait()?;
        if !status.success() {
            let stderr_bytes = stderr_res.unwrap_or_default();
            let detail = String::from_utf8_lossy(&stderr_bytes);
            let trimmed = detail.trim();
            let reason = if trimmed.is_empty() {
                format!("curl exited with status {status}")
            } else {
                format!("curl exited with status {status}: {trimmed}")
            };
            return Err(dl_err(subject, reason));
        }
        Ok(stdout)
    }

    struct PendingSpecFile<'a> {
        spec: &'a RemoteSpecFile,
        subject: String,
        target: PathBuf,
    }

    struct StagedSpecFile {
        target: PathBuf,
        bytes: Vec<u8>,
    }

    fn is_existing_verified(
        target: &Path,
        spec: &RemoteSpecFile,
        subject: &str,
    ) -> Result<bool, RemoteFetchError> {
        let meta = match fs::symlink_metadata(target) {
            Ok(m) => m,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(RemoteFetchError::Io(e)),
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(unsafe_path(target, "existing target is not a regular file"));
        }
        let Ok(cap) = usize::try_from(spec.size) else {
            return Ok(false);
        };
        if meta.len() != u64::from(spec.size) {
            return Ok(false);
        }
        let bytes = match read_regular_nofollow_bounded(target, cap) {
            Ok(b) => b,
            Err(RemoteFetchError::Io(e)) if e.kind() == ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(e),
        };
        Ok(
            bytes.len() == cap
                && verify_single_file_bytes(&bytes, spec.blake3_hex, subject).is_ok(),
        )
    }

    pub(super) fn fetch_family_verified(
        family: &RemoteProcessorFamily,
        dest_dir: &Path,
        base: &ValidatedBaseUrl,
    ) -> Result<RemoteFamilyFetchReport, RemoteFetchError> {
        let policy = TrustedRootPolicy::os_default();
        let safe_family = normalize_rel_path(family.family, 0).map_err(map_spec_err)?;
        walk_dir_no_symlink(dest_dir, policy, false)?;
        let family_dir = dest_dir.join(&safe_family);
        walk_dir_no_symlink(&family_dir, policy, false)?;

        let mut pending = Vec::new();
        let mut files_skipped = 0usize;
        let mut total_bytes = 0u64;
        for spec in family.files {
            let safe_rel =
                normalize_rel_path(spec.rel_path, DEFAULT_SPEC_MAX_DEPTH).map_err(map_spec_err)?;
            let mut target = family_dir.clone();
            for seg in safe_rel.split('/') {
                target.push(seg);
            }
            if let Some(parent) = target.parent() {
                walk_dir_no_symlink(parent, policy, false)?;
            }
            let subject = format!("{safe_family}/{safe_rel}");
            total_bytes = total_bytes.saturating_add(u64::from(spec.size));
            if is_existing_verified(&target, spec, &subject)? {
                files_skipped = files_skipped.saturating_add(1);
            } else {
                pending.push(PendingSpecFile {
                    spec,
                    subject,
                    target,
                });
            }
        }

        // Download and verify every missing file in memory before touching disk.
        let mut staged = Vec::with_capacity(pending.len());
        let mut staged_bytes = 0usize;
        for item in pending {
            let expected_usize =
                usize::try_from(item.spec.size).map_err(|_e| bad_family_len(&safe_family))?;
            staged_bytes = staged_bytes
                .checked_add(expected_usize)
                .ok_or_else(|| bad_family_len(&safe_family))?;
            if staged_bytes > MAX_FAMILY_TOTAL_BYTES {
                return Err(bad_family_len(&safe_family));
            }
            let bytes = fetch_file_bytes(base, &item.subject, item.spec.size)?;
            if bytes.len() as u64 != u64::from(item.spec.size) {
                return Err(size_err(
                    &item.subject,
                    u64::from(item.spec.size),
                    bytes.len() as u64,
                ));
            }
            let _digest = verify_single_file_bytes(&bytes, item.spec.blake3_hex, &item.subject)
                .map_err(map_spec_err)?;
            staged.push(StagedSpecFile {
                target: item.target,
                bytes,
            });
        }

        let mut files_downloaded = 0usize;
        let mut bytes_downloaded = 0u64;
        for item in staged {
            write_atomic_no_symlink(&item.target, &item.bytes, policy)?;
            files_downloaded = files_downloaded.saturating_add(1);
            bytes_downloaded = bytes_downloaded.saturating_add(item.bytes.len() as u64);
        }

        Ok(RemoteFamilyFetchReport {
            family: safe_family,
            dest_dir: dest_dir.display().to_string(),
            files_downloaded,
            files_skipped,
            bytes_downloaded,
            total_bytes,
        })
    }

    #[cfg(test)]
    mod tests {
        use std::sync::atomic::{AtomicU64, Ordering};

        use super::*;
        use crate::spec_fetch::blake3_hex;

        static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

        fn make_tmp(tag: &str) -> PathBuf {
            let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "gndli_spec_af_unit_{tag}_{}_{n}",
                std::process::id()
            ));
            if dir.exists() {
                fs::remove_dir_all(&dir).expect("clear stale tmp");
            }
            fs::create_dir_all(&dir).expect("create tmp");
            dir
        }

        #[test]
        fn base_url_validation_enforces_https_and_explicit_file() {
            assert_eq!(
                validate_base_url("https://example.invalid/specs/", false)
                    .expect("https ok")
                    .protocol,
                FetchProtocol::Https
            );
            assert!(validate_base_url("http://example.invalid/specs", true).is_err());
            assert!(validate_base_url("ftp://example.invalid/specs", true).is_err());
            assert!(validate_base_url("file:///tmp/specs", false).is_err());
            assert_eq!(
                validate_base_url("file:///tmp/specs/", true)
                    .expect("explicit file ok")
                    .url,
                "file:///tmp/specs"
            );
            assert!(validate_base_url("https://example.invalid/a/../b", true).is_err());
            assert!(validate_base_url("https://example.invalid/a?x=1", true).is_err());
            assert!(validate_base_url("https://example.invalid/a#frag", true).is_err());
            assert!(validate_base_url("https://", true).is_err());
        }

        #[test]
        fn synthetic_family_file_fetch_and_atomic_tamper_rejection() {
            let root = make_tmp("synth");
            let mirror = root.join("mirror");
            let lang = mirror.join("MiniIsa/data/languages");
            fs::create_dir_all(&lang).expect("mkdir mirror");

            let f1_bytes = b"<language_definitions></language_definitions>\n";
            let f2_bytes = b"define endian=little;\ndefine alignment=1;\n";
            fs::write(lang.join("mini.ldefs"), f1_bytes).expect("write f1");
            fs::write(lang.join("mini.slaspec"), f2_bytes).expect("write f2");

            let h1: &'static str = Box::leak(blake3_hex(f1_bytes).into_boxed_str());
            let h2: &'static str = Box::leak(blake3_hex(f2_bytes).into_boxed_str());
            let files: &'static [RemoteSpecFile] = Box::leak(
                vec![
                    RemoteSpecFile {
                        rel_path: "data/languages/mini.ldefs",
                        blake3_hex: h1,
                        size: f1_bytes.len() as u32,
                    },
                    RemoteSpecFile {
                        rel_path: "data/languages/mini.slaspec",
                        blake3_hex: h2,
                        size: f2_bytes.len() as u32,
                    },
                ]
                .into_boxed_slice(),
            );
            let fam = RemoteProcessorFamily {
                family: "MiniIsa",
                language_prefixes: &["MiniIsa"],
                files,
            };

            let base = validate_base_url(&format!("file://{}", mirror.display()), true)
                .expect("file base");
            let dest = root.join("dest/specs");

            // Tamper file 2 (same length) before fetching: must reject with 0 files written!
            let mut tampered = f2_bytes.to_vec();
            tampered[0] ^= 0x01;
            fs::write(lang.join("mini.slaspec"), &tampered).expect("write tampered");
            let err = fetch_family_verified(&fam, &dest, &base).expect_err("tamper must fail");
            assert!(
                matches!(err, RemoteFetchError::DigestMismatch { .. }),
                "err={err}"
            );
            assert!(
                !dest.exists(),
                "no files or dirs should be written on tamper"
            );

            // Restore valid file 2 and fetch: both files installed.
            fs::write(lang.join("mini.slaspec"), f2_bytes).expect("restore f2");
            let rep1 = fetch_family_verified(&fam, &dest, &base).expect("fetch ok");
            assert_eq!(rep1.files_downloaded, 2);
            assert_eq!(rep1.files_skipped, 0);
            assert_eq!(
                fs::read(dest.join("MiniIsa/data/languages/mini.ldefs")).expect("read f1"),
                f1_bytes
            );

            // Second fetch skips all verified files.
            let rep2 = fetch_family_verified(&fam, &dest, &base).expect("refetch ok");
            assert_eq!(rep2.files_downloaded, 0);
            assert_eq!(rep2.files_skipped, 2);

            // Corrupt local f1: re-fetched and repaired.
            fs::write(dest.join("MiniIsa/data/languages/mini.ldefs"), b"bad").expect("corrupt");
            let rep3 = fetch_family_verified(&fam, &dest, &base).expect("repair ok");
            assert_eq!(rep3.files_downloaded, 1);
            assert_eq!(rep3.files_skipped, 1);
            assert_eq!(
                fs::read(dest.join("MiniIsa/data/languages/mini.ldefs")).expect("read repaired"),
                f1_bytes
            );

            fs::remove_dir_all(&root).expect("cleanup");
        }

        #[cfg(unix)]
        #[test]
        fn macos_trusted_root_symlink_policy_accepts_only_verified_targets() {
            let root = make_tmp("macos_sym");
            let fake_root = root.join("fsroot");
            let priv_tmp = fake_root.join("private/tmp");
            let evil = root.join("evil");
            fs::create_dir_all(&priv_tmp).expect("mkdir private/tmp");
            fs::create_dir_all(&evil).expect("mkdir evil");
            std::os::unix::fs::symlink("private/tmp", fake_root.join("tmp")).expect("link tmp");
            std::os::unix::fs::symlink(&evil, fake_root.join("var")).expect("link spoofed var");
            std::os::unix::fs::symlink(&evil, fake_root.join("other")).expect("link other");

            let policy = TrustedRootPolicy {
                root: &fake_root,
                names: &["tmp", "var", "etc"],
            };
            let allowed = fake_root.join("tmp/gndli/specs");
            walk_dir_no_symlink(&allowed, policy, true).expect("trusted private/tmp allowed");
            assert!(priv_tmp.join("gndli/specs").is_dir());

            // Spoofed `var -> evil` and non-allowlisted `other -> evil` must both fail.
            assert!(walk_dir_no_symlink(&fake_root.join("var/specs"), policy, true).is_err());
            assert!(walk_dir_no_symlink(&fake_root.join("other/specs"), policy, true).is_err());

            // Non-root symlink under `tmp` must also fail.
            std::os::unix::fs::symlink(&evil, priv_tmp.join("nested_link")).expect("nested");
            assert!(
                walk_dir_no_symlink(&fake_root.join("tmp/nested_link/specs"), policy, true)
                    .is_err()
            );

            fs::remove_dir_all(&root).expect("cleanup");
        }
    }
}

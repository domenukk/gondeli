//! Strictly typed execution sandbox policy ([`SandboxMode`]).
//!
//! `SandboxMode::Secure` fails closed on JIT compilation, external SMT solvers (`z3`),
//! dynamic plugins, subprocesses (`execve`), host writes outside an explicit `--out`,
//! and non-regular (or symlinked) input files.

use std::ffi::{OsStr, OsString};
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

pub use gndli_core::{AnalysisPolicy, DecompilePolicy};
use serde::{Deserialize, Serialize};

use crate::error::{AgentError, SANDBOX_VIOLATION_PREFIX};

fn sandbox_err(msg: impl std::fmt::Display) -> AgentError {
    AgentError::InvalidArgument(format!("{SANDBOX_VIOLATION_PREFIX}{msg}"))
}

/// Execution confinement policy shared across `gndli-agent` and `gndli-cli`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxMode {
    /// Standard local execution mode.
    #[default]
    Standard,
    /// Hardened fail-closed sandbox mode (`--secure`).
    Secure,
}

impl SandboxMode {
    /// Return `true` when hardened confinement is active.
    #[inline]
    #[must_use]
    pub const fn is_secure(self) -> bool {
        matches!(self, Self::Secure)
    }

    /// Return the canonical lowercase string name (`"standard"` or `"secure"`).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Secure => "secure",
        }
    }

    /// Strictly parse a boolean `--secure` / `--secure=true` / `--secure=false` flag.
    ///
    /// Rejects ambiguous values such as `1`, `0`, `yes`, `no`, or empty strings so
    /// `--secure=false` can never silently evaluate to [`SandboxMode::Secure`].
    pub fn parse_bool_flag(flag: &str, inline: Option<&str>) -> Result<Self, String> {
        match parse_strict_bool(flag, inline)? {
            true => Ok(Self::Secure),
            false => Ok(Self::Standard),
        }
    }

    /// Merge a newly parsed [`SandboxMode`] into an existing policy, rejecting downgrades
    /// from [`Self::Secure`] back to [`Self::Standard`].
    ///
    /// This allows `--secure=false` alone to select [`Self::Standard`] while preventing
    /// trailing `--secure=false` arguments from overriding an earlier `--secure` (e.g. in a
    /// wrapper script executing `gndli --secure "$@"`).
    pub fn merge(self, next: Self) -> Result<Self, String> {
        match (self, next) {
            (Self::Secure, Self::Standard) => Err(
                "cannot downgrade --secure to --secure=false after --secure was enabled"
                    .to_string(),
            ),
            (Self::Secure, Self::Secure) | (Self::Standard, Self::Secure) => Ok(Self::Secure),
            (Self::Standard, Self::Standard) => Ok(Self::Standard),
        }
    }

    /// Reject JIT execution when [`Self::Secure`] is active.
    pub fn check_jit(self) -> Result<(), AgentError> {
        if self.is_secure() {
            return Err(sandbox_err(
                "JIT execution (--jit / use_jit) is forbidden in --secure mode",
            ));
        }
        Ok(())
    }

    /// Reject external `z3` SMT invocation when [`Self::Secure`] is active.
    pub fn check_z3(self) -> Result<(), AgentError> {
        if self.is_secure() {
            return Err(sandbox_err(
                "external z3 solver (--z3 / use_z3) is forbidden in --secure mode",
            ));
        }
        Ok(())
    }

    /// Reject external `bitwuzla` SMT invocation when [`Self::Secure`] is active.
    pub fn check_bitwuzla(self) -> Result<(), AgentError> {
        if self.is_secure() {
            return Err(sandbox_err(
                "external bitwuzla solver (--bitwuzla / use_bitwuzla) is forbidden in --secure mode",
            ));
        }
        Ok(())
    }

    /// Reject dynamic plugin loading (`dlopen` / `libloading`) when [`Self::Secure`] is active.
    pub fn check_dynamic_plugins(self) -> Result<(), AgentError> {
        if self.is_secure() {
            return Err(sandbox_err(
                "dynamic plugins are forbidden in --secure mode",
            ));
        }
        Ok(())
    }

    /// Reject spawning child processes (`execve`) when [`Self::Secure`] is active.
    pub fn check_subprocess(self, action: &str) -> Result<(), AgentError> {
        if self.is_secure() {
            return Err(sandbox_err(format_args!(
                "subprocess execution ({action}) is forbidden in --secure mode"
            )));
        }
        Ok(())
    }

    /// Reject host filesystem writes outside an explicit `--out` destination in [`Self::Secure`].
    pub fn check_host_write(self, purpose: &str) -> Result<(), AgentError> {
        if self.is_secure() {
            return Err(sandbox_err(format_args!(
                "host write ({purpose}) outside explicit --out is forbidden in --secure mode"
            )));
        }
        Ok(())
    }

    /// Verify `path` points to a regular file (and neither `path` nor any ancestor component is an
    /// untrusted symlink when [`Self::Secure`] is active).
    pub fn check_regular_input(self, path: &Path) -> Result<(), AgentError> {
        if self.is_secure() {
            let validated = validate_no_symlink_path(path, false).map_err(|err| match err {
                NoSymlinkPathError::Symlink(p) => sandbox_err(format_args!(
                    "symlink input `{}` is forbidden in --secure mode",
                    p.display()
                )),
                NoSymlinkPathError::ParentAfterMissing(p) => sandbox_err(format_args!(
                    "`..` after missing component in input `{}` is forbidden in --secure mode",
                    p.display()
                )),
                NoSymlinkPathError::NotADirectory(p) => sandbox_err(format_args!(
                    "non-directory ancestor `{}` in input `{}` is forbidden in --secure mode",
                    p.display(),
                    path.display()
                )),
                NoSymlinkPathError::Io(io_err) => AgentError::Io(io_err),
            })?;
            if !validated.missing.is_empty() || validated.existing.as_os_str().is_empty() {
                return Err(AgentError::Io(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("input `{}` does not exist", path.display()),
                )));
            }
            let lmeta = fs::symlink_metadata(&validated.existing)?;
            if lmeta.file_type().is_symlink() {
                return Err(sandbox_err(format_args!(
                    "symlink input `{}` is forbidden in --secure mode",
                    path.display()
                )));
            }
            if !lmeta.is_file() {
                return Err(sandbox_err(format_args!(
                    "non-regular input `{}` is forbidden in --secure mode",
                    path.display()
                )));
            }
        }
        Ok(())
    }

    /// Verify `path` points to a real directory (not a symlink or non-directory, and with no
    /// untrusted symlink ancestors) when [`Self::Secure`] is active.
    pub fn check_regular_dir(self, path: &Path) -> Result<(), AgentError> {
        if self.is_secure() {
            let validated = validate_no_symlink_path(path, false).map_err(|err| match err {
                NoSymlinkPathError::Symlink(p) => sandbox_err(format_args!(
                    "symlink directory `{}` is forbidden in --secure mode",
                    p.display()
                )),
                NoSymlinkPathError::ParentAfterMissing(p) => sandbox_err(format_args!(
                    "`..` after missing component in directory `{}` is forbidden in --secure mode",
                    p.display()
                )),
                NoSymlinkPathError::NotADirectory(p) => sandbox_err(format_args!(
                    "non-directory ancestor `{}` in directory `{}` is forbidden in --secure mode",
                    p.display(),
                    path.display()
                )),
                NoSymlinkPathError::Io(io_err) => AgentError::Io(io_err),
            })?;
            if !validated.missing.is_empty() || validated.existing.as_os_str().is_empty() {
                return Err(AgentError::Io(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("directory `{}` does not exist", path.display()),
                )));
            }
            let lmeta = fs::symlink_metadata(&validated.existing)?;
            if lmeta.file_type().is_symlink() {
                return Err(sandbox_err(format_args!(
                    "symlink directory `{}` is forbidden in --secure mode",
                    path.display()
                )));
            }
            if !lmeta.is_dir() {
                return Err(sandbox_err(format_args!(
                    "non-directory `{}` is forbidden in --secure mode",
                    path.display()
                )));
            }
        }
        Ok(())
    }
}

/// SMT solver backend selection for concolic execution and `F1 -> F3` CWE promotion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmtBackend {
    /// Built-in pure-Rust bitvector solver (default; always permitted in `--secure` mode).
    #[default]
    PureRust,
    /// External `z3` CLI solver (forbidden in `--secure` mode).
    Z3,
    /// External `bitwuzla` CLI solver (forbidden in `--secure` mode).
    Bitwuzla,
}

impl SmtBackend {
    /// Return the canonical lowercase identifier (`"pure_rust"`, `"z3"`, or `"bitwuzla"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PureRust => "pure_rust",
            Self::Z3 => "z3",
            Self::Bitwuzla => "bitwuzla",
        }
    }

    /// Verify this backend is permitted under `sandbox`.
    pub fn check_sandbox(self, sandbox: SandboxMode) -> Result<(), AgentError> {
        match self {
            Self::PureRust => Ok(()),
            Self::Z3 => sandbox.check_z3(),
            Self::Bitwuzla => sandbox.check_bitwuzla(),
        }
    }

    /// Construct the corresponding [`gndli_query::SymSolver`] after checking `sandbox`.
    pub fn build_solver(
        self,
        sandbox: SandboxMode,
    ) -> Result<Box<dyn gndli_query::SymSolver>, AgentError> {
        self.check_sandbox(sandbox)?;
        match self {
            Self::PureRust => Ok(Box::new(gndli_query::PureRustBvSolver::default())),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Z3 => Ok(Box::new(gndli_query::Z3CliSolver::from_path())),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Bitwuzla => Ok(Box::new(gndli_query::BitwuzlaCliSolver::from_path())),
            #[cfg(target_arch = "wasm32")]
            Self::Z3 => Err(AgentError::Unsupported(
                "external z3 solver is unsupported on wasm32".to_string(),
            )),
            #[cfg(target_arch = "wasm32")]
            Self::Bitwuzla => Err(AgentError::Unsupported(
                "external bitwuzla solver is unsupported on wasm32".to_string(),
            )),
        }
    }
}

/// Strictly parse an optional `=true` / `=false` suffix on a boolean CLI flag.
pub fn parse_strict_bool(flag: &str, inline: Option<&str>) -> Result<bool, String> {
    match inline {
        None => Ok(true),
        Some(raw) if raw.eq_ignore_ascii_case("true") => Ok(true),
        Some(raw) if raw.eq_ignore_ascii_case("false") => Ok(false),
        Some(other) => Err(format!(
            "invalid boolean value `{other}` for {flag} (expected `true` or `false`)"
        )),
    }
}

/// Strictly parse a `--no-decompile` / `--no-decompile=true` / `--no-decompile=false` flag.
pub fn parse_no_decompile_flag(
    flag: &str,
    inline: Option<&str>,
) -> Result<DecompilePolicy, String> {
    DecompilePolicy::parse_no_decompile_flag(flag, inline).map_err(|e| e.to_string())
}

/// Merge a newly parsed [`DecompilePolicy`] into `current`, rejecting downgrades.
pub fn merge_decompile_policy(
    current: DecompilePolicy,
    next: DecompilePolicy,
) -> Result<DecompilePolicy, String> {
    current.merge(next).map_err(|e| e.to_string())
}

/// Compute the stricter monotonic meet of two [`SandboxMode`] values (`Secure` dominates).
#[must_use]
pub const fn strict_meet_sandbox(a: SandboxMode, b: SandboxMode) -> SandboxMode {
    if a.is_secure() || b.is_secure() {
        SandboxMode::Secure
    } else {
        SandboxMode::Standard
    }
}

/// Compute the stricter monotonic meet of two [`AnalysisPolicy`] values (a restriction
/// active in either operand remains active in the result; never downgrades).
#[must_use]
pub const fn strict_meet_policy(a: AnalysisPolicy, b: AnalysisPolicy) -> AnalysisPolicy {
    AnalysisPolicy {
        decompile: if a.decompile.is_forbidden() || b.decompile.is_forbidden() {
            DecompilePolicy::Forbidden
        } else {
            DecompilePolicy::Allowed
        },
        allow_ir_output: a.allow_ir_output && b.allow_ir_output,
        allow_disasm: a.allow_disasm && b.allow_disasm,
    }
}

/// An OS-provided root-level directory symlink permitted during no-symlink ancestor walks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrustedRootSymlink {
    /// Single component name directly beneath the trusted root (e.g. `"tmp"`).
    pub name: &'static str,
    /// Exact expected relative link target (e.g. `"private/tmp"`).
    pub rel_target: &'static str,
    /// Directory components beneath the trusted root forming the resolved target; every component
    /// must exist as a real non-symlink directory (e.g. `&["private", "tmp"]`).
    pub target_components: &'static [&'static str],
}

/// The three standard macOS root-level directory symlinks (`/tmp`, `/var`, `/etc` ->
/// `private/<name>`).
///
/// Active automatically only on `cfg(target_os = "macos")` via [`NoSymlinkPolicy::os_default`];
/// exposed as a constant so parameterized validation tests can exercise the exact table on
/// non-macOS hosts.
pub const MACOS_TRUSTED_ROOT_SYMLINKS: &[TrustedRootSymlink] = &[
    TrustedRootSymlink {
        name: "tmp",
        rel_target: "private/tmp",
        target_components: &["private", "tmp"],
    },
    TrustedRootSymlink {
        name: "var",
        rel_target: "private/var",
        target_components: &["private", "var"],
    },
    TrustedRootSymlink {
        name: "etc",
        rel_target: "private/etc",
        target_components: &["private", "etc"],
    },
];

/// Platform policy for trusted OS root symlinks:
/// - **macOS:** strictly `/tmp`, `/var`, and `/etc` pointing to `private/<name>` (or
///   `/private/<name>`), with `/private` and `/private/<name>` verified to be real non-symlink
///   directories.
/// - **Linux and all other OSes:** empty (fail-closed). `/tmp`, `/var`, and `/etc` are real
///   directories on Linux, and neither `TMPDIR` nor legacy `/var/run` / `/var/lock` symlinks are
///   exempted so user-created symlinked ancestors and `--secure` checks cannot be bypassed.
#[cfg(target_os = "macos")]
const TRUSTED_OS_ROOT_SYMLINKS: &[TrustedRootSymlink] = MACOS_TRUSTED_ROOT_SYMLINKS;

#[cfg(not(target_os = "macos"))]
const TRUSTED_OS_ROOT_SYMLINKS: &[TrustedRootSymlink] = &[];

/// Policy controlling trusted OS root-symlink handling in [`validate_no_symlink_path_with`].
#[derive(Clone, Copy, Debug)]
pub struct NoSymlinkPolicy<'a> {
    /// Filesystem root directory against which `trusted` entries are matched (normally `"/"`).
    pub trusted_root: &'a Path,
    /// Allowlisted OS root-level directory symlinks.
    pub trusted: &'a [TrustedRootSymlink],
    /// Whether a verified trusted root symlink is accepted when it is the final component of the
    /// path (used for directory-parent checks such as `/tmp` for `/tmp/out.bin`, never for leaf
    /// file destinations).
    pub allow_trusted_leaf: bool,
}

impl NoSymlinkPolicy<'static> {
    /// Return the platform-default no-symlink ancestor policy rooted at `"/"`.
    #[must_use]
    pub fn os_default(allow_trusted_leaf: bool) -> Self {
        Self {
            trusted_root: Path::new("/"),
            trusted: TRUSTED_OS_ROOT_SYMLINKS,
            allow_trusted_leaf,
        }
    }
}

/// Result of validating a path without traversing untrusted symbolic links.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidatedNoSymlinkPath {
    /// Normalized, symlink-free existing prefix (with any verified trusted OS root symlink
    /// already rewritten to its real directory target, e.g. `/private/tmp`).
    pub existing: PathBuf,
    /// Remaining non-existent `Normal` path segments to create or inspect (never contains `..`).
    pub missing: Vec<OsString>,
}

/// Failure returned by [`validate_no_symlink_path`] / [`validate_no_symlink_path_with`].
#[derive(Debug)]
pub enum NoSymlinkPathError {
    /// Encountered an untrusted symbolic link component at the given path.
    Symlink(PathBuf),
    /// Encountered a `..` component after a non-existent path component.
    ParentAfterMissing(PathBuf),
    /// Encountered a non-directory component with additional path components following it.
    NotADirectory(PathBuf),
    /// Underlying filesystem or `current_dir` I/O error.
    Io(io::Error),
}

/// Resolve `candidate` if and only if it is an immediate child of `root` listed in `table`, its
/// raw `read_link` target exactly equals `entry.rel_target` or `root.join(entry.rel_target)`, and
/// every component in `entry.target_components` beneath `root` is a real non-symlink directory.
#[must_use]
pub fn resolve_trusted_os_root_symlink_with(
    candidate: &Path,
    root: &Path,
    table: &[TrustedRootSymlink],
) -> Option<PathBuf> {
    if table.is_empty() || candidate.parent() != Some(root) {
        return None;
    }
    let file_name = candidate.file_name()?;
    let entry = table.iter().find(|e| OsStr::new(e.name) == file_name)?;
    let Ok(target) = fs::read_link(candidate) else {
        return None;
    };
    let expected_abs = root.join(entry.rel_target);
    if target.as_os_str() != OsStr::new(entry.rel_target)
        && target.as_os_str() != expected_abs.as_os_str()
    {
        return None;
    }
    let mut resolved = root.to_path_buf();
    for part in entry.target_components {
        resolved.push(part);
        let Ok(meta) = fs::symlink_metadata(&resolved) else {
            return None;
        };
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return None;
        }
    }
    Some(resolved)
}

/// Walk `path` component-by-component from root (anchoring relative paths against `base_cwd`, or
/// [`std::env::current_dir`] when `None`), rejecting untrusted symlinks, non-directory
/// intermediates, and any `..` following a non-existent component.
///
/// Checking `..` against the already-verified existing prefix preserves `link/..` rejection (the
/// symlink fails before `..` is processed), permits `real_dir/../ok`, clamps `/..` at root, and
/// rejects `missing/../link_dir/target` before any directory is created (matching POSIX `ENOENT`).
pub fn validate_no_symlink_path_with(
    path: &Path,
    base_cwd: Option<&Path>,
    policy: NoSymlinkPolicy<'_>,
) -> Result<ValidatedNoSymlinkPath, NoSymlinkPathError> {
    if path.as_os_str().is_empty() {
        return Ok(ValidatedNoSymlinkPath {
            existing: PathBuf::new(),
            missing: Vec::new(),
        });
    }
    let anchored = if path.is_absolute() {
        path.to_path_buf()
    } else {
        match base_cwd {
            Some(dir) if dir.is_absolute() => dir.join(path),
            Some(dir) => std::env::current_dir()
                .map_err(NoSymlinkPathError::Io)?
                .join(dir)
                .join(path),
            None => std::env::current_dir()
                .map_err(NoSymlinkPathError::Io)?
                .join(path),
        }
    };
    let comps: Vec<Component<'_>> = anchored
        .components()
        .filter(|c| !matches!(c, Component::CurDir))
        .collect();
    let mut cur = PathBuf::new();
    let mut missing: Vec<OsString> = Vec::new();
    for (idx, comp) in comps.iter().enumerate() {
        let has_more = idx + 1 < comps.len();
        match *comp {
            Component::Prefix(prefix) => cur.push(prefix.as_os_str()),
            Component::RootDir => cur.push(Component::RootDir.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !missing.is_empty() {
                    return Err(NoSymlinkPathError::ParentAfterMissing(path.to_path_buf()));
                }
                if cur.parent().is_some() {
                    let _popped = cur.pop();
                }
            }
            Component::Normal(seg) => {
                if !missing.is_empty() {
                    missing.push(seg.to_os_string());
                    continue;
                }
                let next = cur.join(seg);
                match fs::symlink_metadata(&next) {
                    Ok(meta) if meta.file_type().is_symlink() => {
                        let can_trust = has_more || policy.allow_trusted_leaf;
                        if can_trust
                            && let Some(resolved) = resolve_trusted_os_root_symlink_with(
                                &next,
                                policy.trusted_root,
                                policy.trusted,
                            )
                        {
                            cur = resolved;
                        } else {
                            return Err(NoSymlinkPathError::Symlink(next));
                        }
                    }
                    Ok(meta) => {
                        if has_more && !meta.is_dir() {
                            return Err(NoSymlinkPathError::NotADirectory(next));
                        }
                        cur = next;
                    }
                    Err(err) if err.kind() == io::ErrorKind::NotFound => {
                        missing.push(seg.to_os_string());
                    }
                    Err(err) => return Err(NoSymlinkPathError::Io(err)),
                }
            }
        }
    }
    Ok(ValidatedNoSymlinkPath {
        existing: cur,
        missing,
    })
}

/// Validate `path` with the platform-default [`NoSymlinkPolicy::os_default`] and the process
/// working directory for relative paths.
pub fn validate_no_symlink_path(
    path: &Path,
    allow_trusted_leaf: bool,
) -> Result<ValidatedNoSymlinkPath, NoSymlinkPathError> {
    validate_no_symlink_path_with(path, None, NoSymlinkPolicy::os_default(allow_trusted_leaf))
}

/// Platform `O_NOFOLLOW` open flag constant (zero `unsafe`, verified against target OS headers).
#[cfg(unix)]
#[must_use]
pub(crate) const fn o_nofollow_flag() -> i32 {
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

/// Create `dir` and any missing parent directories step-by-step without traversing untrusted
/// symlinks or `..` after missing segments, returning the resolved symlink-free directory path.
pub(crate) fn ensure_dir_no_symlink(dir: &Path, purpose: &str) -> Result<PathBuf, AgentError> {
    let validated = validate_no_symlink_path(dir, true).map_err(|err| match err {
        NoSymlinkPathError::Symlink(p) => AgentError::InvalidArgument(format!(
            "refusing to create {purpose} directory through symlink `{}`",
            p.display()
        )),
        NoSymlinkPathError::ParentAfterMissing(p) => AgentError::InvalidArgument(format!(
            "refusing `..` after missing component in {purpose} directory `{}`",
            p.display()
        )),
        NoSymlinkPathError::NotADirectory(p) => AgentError::InvalidArgument(format!(
            "refusing to create {purpose} directory through non-directory `{}`",
            p.display()
        )),
        NoSymlinkPathError::Io(io_err) => AgentError::Io(io_err),
    })?;
    let mut step = validated.existing;
    if !step.as_os_str().is_empty() {
        let meta = fs::symlink_metadata(&step)?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(AgentError::InvalidArgument(format!(
                "refusing to use non-directory or symlink `{}` for {purpose}",
                step.display()
            )));
        }
    }
    for seg in &validated.missing {
        step.push(seg);
        match fs::create_dir(&step) {
            Ok(()) => {}
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(AgentError::Io(err)),
        }
        let meta = fs::symlink_metadata(&step)?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(AgentError::InvalidArgument(format!(
                "refusing to traverse symlink or non-directory `{}` for {purpose}",
                step.display()
            )));
        }
    }
    let _post = validate_no_symlink_path(&step, false).map_err(|err| match err {
        NoSymlinkPathError::Symlink(p) => AgentError::InvalidArgument(format!(
            "refusing to use symlink `{}` for {purpose}",
            p.display()
        )),
        NoSymlinkPathError::ParentAfterMissing(p) => AgentError::InvalidArgument(format!(
            "refusing `..` after missing component in {purpose} directory `{}`",
            p.display()
        )),
        NoSymlinkPathError::NotADirectory(p) => AgentError::InvalidArgument(format!(
            "refusing non-directory `{}` for {purpose}",
            p.display()
        )),
        NoSymlinkPathError::Io(io_err) => AgentError::Io(io_err),
    })?;
    Ok(step)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_bool_parsing_rejects_ambiguous_values() {
        assert_eq!(
            SandboxMode::parse_bool_flag("--secure", None).unwrap(),
            SandboxMode::Secure
        );
        assert_eq!(
            SandboxMode::parse_bool_flag("--secure", Some("true")).unwrap(),
            SandboxMode::Secure
        );
        assert_eq!(
            SandboxMode::parse_bool_flag("--secure", Some("TRUE")).unwrap(),
            SandboxMode::Secure
        );
        assert_eq!(
            SandboxMode::parse_bool_flag("--secure", Some("false")).unwrap(),
            SandboxMode::Standard
        );
        assert_eq!(
            SandboxMode::parse_bool_flag("--secure", Some("False")).unwrap(),
            SandboxMode::Standard
        );
        for bad in ["", "1", "0", "yes", "no", "on", "off", "maybe", "false "] {
            assert!(
                SandboxMode::parse_bool_flag("--secure", Some(bad)).is_err(),
                "expected rejection for `{bad}`"
            );
        }
    }

    #[test]
    fn secure_mode_blocks_forbidden_capabilities() {
        assert!(SandboxMode::Standard.check_jit().is_ok());
        assert!(SandboxMode::Standard.check_z3().is_ok());
        assert!(SandboxMode::Standard.check_dynamic_plugins().is_ok());
        assert!(SandboxMode::Standard.check_subprocess("z3").is_ok());
        assert!(SandboxMode::Standard.check_host_write("cache").is_ok());

        assert!(SandboxMode::Secure.check_jit().is_err());
        assert!(SandboxMode::Secure.check_z3().is_err());
        assert!(SandboxMode::Secure.check_dynamic_plugins().is_err());
        assert!(SandboxMode::Secure.check_subprocess("z3").is_err());
        assert!(SandboxMode::Secure.check_host_write("cache").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn trusted_root_symlink_and_parent_dir_validation() {
        use std::os::unix::fs::symlink;
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let raw_root =
            std::env::temp_dir().join(format!("gndli_sandbox_path_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&raw_root).unwrap();
        // Canonicalize the synthetic root so on macOS `/var/folders/...` does not sit above our
        // overridden `trusted_root` as an un-allowlisted `/var` symlink.
        let root = fs::canonicalize(&raw_root).unwrap();
        let priv_dir = root.join("private");
        let priv_tmp = priv_dir.join("tmp");
        let priv_var = priv_dir.join("var");
        let evil = root.join("evil");
        fs::create_dir_all(&priv_tmp).unwrap();
        fs::create_dir_all(&priv_var).unwrap();
        fs::create_dir_all(&evil).unwrap();

        // Relative `tmp -> private/tmp` and absolute `var -> <root>/private/var` succeed.
        symlink("private/tmp", root.join("tmp")).unwrap();
        symlink(&priv_var, root.join("var")).unwrap();
        // `etc -> evil` is rejected even though `etc` is in the table.
        symlink(&evil, root.join("etc")).unwrap();
        symlink(&evil, priv_tmp.join("user_link")).unwrap();

        let no_leaf = NoSymlinkPolicy {
            trusted_root: &root,
            trusted: MACOS_TRUSTED_ROOT_SYMLINKS,
            allow_trusted_leaf: false,
        };
        let with_leaf = NoSymlinkPolicy {
            allow_trusted_leaf: true,
            ..no_leaf
        };

        let ok_tmp =
            validate_no_symlink_path_with(&root.join("tmp/sub/out.bin"), None, no_leaf).unwrap();
        assert_eq!(ok_tmp.existing, priv_tmp);
        assert_eq!(
            ok_tmp.missing,
            vec![OsString::from("sub"), OsString::from("out.bin")]
        );
        let ok_var =
            validate_no_symlink_path_with(&root.join("var/folders/x"), None, no_leaf).unwrap();
        assert_eq!(ok_var.existing, priv_var);

        // Leaf `/tmp` is rejected when `allow_trusted_leaf == false`, accepted as a dir parent.
        assert!(matches!(
            validate_no_symlink_path_with(&root.join("tmp"), None, no_leaf),
            Err(NoSymlinkPathError::Symlink(_))
        ));
        let leaf_ok = validate_no_symlink_path_with(&root.join("tmp"), None, with_leaf).unwrap();
        assert_eq!(leaf_ok.existing, priv_tmp);
        assert!(leaf_ok.missing.is_empty());

        // `tmp/../var/ok` resolves `tmp` -> `private/tmp`, pops to `private`, enters `private/var`.
        let crossed =
            validate_no_symlink_path_with(&root.join("tmp/../var/ok"), None, no_leaf).unwrap();
        assert_eq!(crossed.existing, priv_var);
        assert_eq!(crossed.missing, vec![OsString::from("ok")]);

        // Bad target and nested user symlink are rejected.
        assert!(matches!(
            validate_no_symlink_path_with(&root.join("etc/hosts"), None, no_leaf),
            Err(NoSymlinkPathError::Symlink(_))
        ));
        assert!(matches!(
            validate_no_symlink_path_with(&root.join("tmp/user_link/out.bin"), None, no_leaf),
            Err(NoSymlinkPathError::Symlink(_))
        ));

        // `missing/..` and root-clamping `/..`.
        assert!(matches!(
            validate_no_symlink_path_with(
                Path::new("missing/../user_link/out.bin"),
                Some(&priv_tmp),
                no_leaf,
            ),
            Err(NoSymlinkPathError::ParentAfterMissing(_))
        ));
        let at_root = validate_no_symlink_path_with(Path::new("/../.."), None, no_leaf).unwrap();
        assert_eq!(at_root.existing, PathBuf::from("/"));

        // Reject `<root>/tmp -> private/tmp` when `<root>/private` is itself a symlink.
        let root2 = root.join("sym_priv_root");
        let real_priv = root.join("real_priv");
        fs::create_dir_all(real_priv.join("tmp")).unwrap();
        fs::create_dir_all(&root2).unwrap();
        symlink(&real_priv, root2.join("private")).unwrap();
        symlink("private/tmp", root2.join("tmp")).unwrap();
        assert_eq!(
            resolve_trusted_os_root_symlink_with(
                &root2.join("tmp"),
                &root2,
                MACOS_TRUSTED_ROOT_SYMLINKS,
            ),
            None
        );

        fs::remove_dir_all(&root).unwrap();
    }
}

//! `G30` Tier-B `compile_commands.json` parser, Rust DWARF field-projection parser, and
//! host-only hermetic Linux `bubblewrap` (`bwrap`) runner.
//!
//! Masking `/usr/local` as an empty read-only tmpfs, clearing host env (`--clearenv`), using
//! `--unshare-all --die-with-parent --new-session`, and failing closed whenever `secure == true`,
//! `allow_untrusted_build == false`, `bwrap` is absent, or the host OS is not Linux.

#[cfg(not(target_arch = "wasm32"))]
use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::fs::{self, File};
#[cfg(not(target_arch = "wasm32"))]
use std::io::{Read as _, Write as _};
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::process::{Child, Command, Stdio};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::thread;
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::QueryError;
use crate::source_mount::MAX_SOURCE_BYTES;
use crate::source_mount_audit::{SourceFieldLayout, SourceStructLayout};

/// Maximum entries accepted from a single `compile_commands.json` file.
pub const MAX_COMPILE_COMMANDS: usize = 131_072;

/// Default per-invocation wall-clock timeout for sandboxed Tier-B / verify commands (15 s).
pub const DEFAULT_BWRAP_TIMEOUT_MS: u64 = 15_000;

/// Default path checked first for Linux `bubblewrap`.
#[cfg(not(target_arch = "wasm32"))]
pub const DEFAULT_BWRAP_PATH: &str = "/usr/bin/bwrap";

#[cfg(not(target_arch = "wasm32"))]
const MAX_CAPTURE_BYTES: u64 = 4 * 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Single compilation-database entry parsed from `compile_commands.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompileCommandEntry {
    /// Working directory recorded by the build system.
    pub directory: String,
    /// Primary source translation unit file.
    pub file: String,
    /// Optional explicit argument vector (preferred over `command`).
    #[serde(default)]
    pub arguments: Option<Vec<String>>,
    /// Optional shell-quoted command string (tokenized without invoking a shell).
    #[serde(default)]
    pub command: Option<String>,
    /// Optional output object path.
    #[serde(default)]
    pub output: Option<String>,
}

impl CompileCommandEntry {
    /// Resolve this entry's command line into a validated argument vector (rejecting empty
    /// commands, NUL bytes, unterminated quotes, and unquoted shell metacharacters).
    pub fn resolved_argv(&self) -> Result<Vec<String>, QueryError> {
        if let Some(ref args) = self.arguments {
            if args.is_empty() {
                return Err(QueryError::CodecError(
                    "compile_commands entry has empty `arguments`".to_string(),
                ));
            }
            for a in args {
                if a.contains('\0') {
                    return Err(QueryError::CodecError(
                        "compile_commands argument contains NUL byte".to_string(),
                    ));
                }
            }
            return Ok(args.clone());
        }
        let cmd = self.command.as_deref().ok_or_else(|| {
            QueryError::CodecError(
                "compile_commands entry missing both `arguments` and `command`".to_string(),
            )
        })?;
        tokenize_compile_command(cmd)
    }
}

/// Parse a `compile_commands.json` document (bounded by [`MAX_SOURCE_BYTES`] and
/// [`MAX_COMPILE_COMMANDS`]).
pub fn parse_compile_commands_json(json: &str) -> Result<Vec<CompileCommandEntry>, QueryError> {
    if json.len() > MAX_SOURCE_BYTES {
        return Err(QueryError::CodecError(format!(
            "compile_commands.json size {} exceeds limit {MAX_SOURCE_BYTES}",
            json.len()
        )));
    }
    let entries: Vec<CompileCommandEntry> = serde_json::from_str(json)
        .map_err(|err| QueryError::CodecError(format!("parse compile_commands.json: {err}")))?;
    if entries.len() > MAX_COMPILE_COMMANDS {
        return Err(QueryError::BudgetExhausted {
            kind: "compile_commands_entries".to_string(),
            limit: MAX_COMPILE_COMMANDS,
        });
    }
    Ok(entries)
}

/// Parse structured Rust DWARF field-projection text:
/// - `STRUCT <name> <size_bytes>`
/// - `FIELD <struct_name> <field_name> <offset_bytes> <size_bytes>`
pub fn parse_rust_dwarf_field_projection(
    text: &str,
) -> Result<Vec<SourceStructLayout>, QueryError> {
    if text.len() > MAX_SOURCE_BYTES {
        return Err(QueryError::CodecError(format!(
            "field projection size {} exceeds limit {MAX_SOURCE_BYTES}",
            text.len()
        )));
    }
    let mut structs: std::collections::BTreeMap<String, SourceStructLayout> =
        std::collections::BTreeMap::new();
    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["STRUCT", name, size_s] => {
                let size = size_s.parse::<u64>().map_err(|_e| {
                    QueryError::CodecError(format!(
                        "field projection line {}: invalid struct size `{size_s}`",
                        idx + 1
                    ))
                })?;
                let _prev = structs.insert(
                    (*name).to_string(),
                    SourceStructLayout {
                        name: (*name).to_string(),
                        fields: Vec::new(),
                        size: Some(size),
                        unverified_source: false,
                    },
                );
            }
            ["FIELD", st_name, field_name, off_s, sz_s] => {
                let offset = off_s.parse::<u64>().map_err(|_e| {
                    QueryError::CodecError(format!(
                        "field projection line {}: invalid field offset `{off_s}`",
                        idx + 1
                    ))
                })?;
                let size = sz_s.parse::<u64>().map_err(|_e| {
                    QueryError::CodecError(format!(
                        "field projection line {}: invalid field size `{sz_s}`",
                        idx + 1
                    ))
                })?;
                let entry =
                    structs
                        .entry((*st_name).to_string())
                        .or_insert_with(|| SourceStructLayout {
                            name: (*st_name).to_string(),
                            fields: Vec::new(),
                            size: None,
                            unverified_source: false,
                        });
                entry.fields.push(SourceFieldLayout {
                    name: (*field_name).to_string(),
                    offset,
                    size: Some(size),
                });
            }
            _ => {
                return Err(QueryError::CodecError(format!(
                    "field projection line {}: malformed record",
                    idx + 1
                )));
            }
        }
    }
    Ok(structs.into_values().collect())
}

fn tokenize_compile_command(cmd: &str) -> Result<Vec<String>, QueryError> {
    if cmd.contains('\0') {
        return Err(QueryError::CodecError(
            "compile command contains NUL byte".to_string(),
        ));
    }
    let mut args = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = cmd.chars().peekable();
    while let Some(ch) = chars.next() {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            } else if ch == '\\' && q == '"' {
                let escaped = chars.next().ok_or_else(|| {
                    QueryError::CodecError("unterminated escape in compile command".to_string())
                })?;
                cur.push(escaped);
            } else {
                cur.push(ch);
            }
            continue;
        }
        match ch {
            '\'' | '"' => {
                quote = Some(ch);
                in_token = true;
            }
            '\\' => {
                let escaped = chars.next().ok_or_else(|| {
                    QueryError::CodecError("unterminated escape in compile command".to_string())
                })?;
                cur.push(escaped);
                in_token = true;
            }
            ';' | '|' | '&' | '`' | '$' | '(' | ')' | '<' | '>' | '\n' | '\r' => {
                return Err(QueryError::CodecError(format!(
                    "disallowed shell metacharacter `{}` in compile command",
                    ch.escape_default()
                )));
            }
            c if c.is_ascii_whitespace() => {
                if in_token {
                    args.push(core::mem::take(&mut cur));
                    in_token = false;
                }
            }
            other => {
                cur.push(other);
                in_token = true;
            }
        }
    }
    if quote.is_some() {
        return Err(QueryError::CodecError(
            "unterminated quote in compile command".to_string(),
        ));
    }
    if in_token {
        args.push(cur);
    }
    if args.is_empty() {
        return Err(QueryError::CodecError("empty compile command".to_string()));
    }
    Ok(args)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct ChildGuard(Option<Child>);

#[cfg(not(target_arch = "wasm32"))]
impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _kill = child.kill();
            let _wait = child.wait();
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct TempDirGuard(PathBuf);

#[cfg(not(target_arch = "wasm32"))]
impl TempDirGuard {
    pub(crate) fn create(prefix: &str) -> Result<Self, QueryError> {
        let base = std::env::temp_dir();
        let pid = std::process::id();
        for _ in 0..64 {
            let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.subsec_nanos());
            let dir = base.join(format!("{prefix}_{pid}_{seq}_{nanos}"));
            match fs::create_dir(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(QueryError::VerifyError(format!(
                        "create temp dir {}: {err}",
                        dir.display()
                    )));
                }
            }
        }
        Err(QueryError::VerifyError(format!(
            "failed to allocate unique temp dir with prefix `{prefix}`"
        )))
    }

    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

/// Read a regular non-symlink file strictly bounded by `max_bytes` (rejects symlinks, FIFOs,
/// directories, and files exceeding `max_bytes`).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn read_bounded_regular_file(
    path: &Path,
    max_bytes: usize,
) -> Result<Vec<u8>, QueryError> {
    let meta = fs::symlink_metadata(path).map_err(|err| {
        QueryError::VerifyError(format!("stat output `{}`: {err}", path.display()))
    })?;
    if !meta.file_type().is_file() {
        return Err(QueryError::VerifyError(format!(
            "output `{}` is not a regular file (symlink={})",
            path.display(),
            meta.file_type().is_symlink()
        )));
    }
    if meta.len() > max_bytes as u64 {
        return Err(QueryError::VerifyError(format!(
            "output `{}` size {} exceeds limit {max_bytes}",
            path.display(),
            meta.len()
        )));
    }
    let file = File::open(path).map_err(|err| {
        QueryError::VerifyError(format!("open output `{}`: {err}", path.display()))
    })?;
    let cap = usize::try_from(meta.len()).unwrap_or(0).min(1024 * 1024);
    let mut buf = Vec::with_capacity(cap);
    let _n = file
        .take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|err| {
            QueryError::VerifyError(format!("read output `{}`: {err}", path.display()))
        })?;
    if buf.len() > max_bytes {
        return Err(QueryError::VerifyError(format!(
            "output `{}` grew past limit {max_bytes} bytes while reading",
            path.display()
        )));
    }
    Ok(buf)
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _rm = fs::remove_dir_all(&self.0);
    }
}

/// Locate the Linux `bwrap` binary (`/usr/bin/bwrap`, then `PATH`).
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn find_bwrap() -> Option<PathBuf> {
    let default = Path::new(DEFAULT_BWRAP_PATH);
    if default.is_file() {
        return Some(default.to_path_buf());
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join("bwrap");
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// Output captured from a bounded `bwrap` child invocation.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BwrapExecOutput {
    /// Process exit code (`-1` when killed by signal or timeout).
    pub exit_code: i32,
    /// `true` if the process was terminated after exceeding `timeout_ms`.
    pub timed_out: bool,
    /// Captured stdout bytes (capped at 4 MiB).
    pub stdout: Vec<u8>,
    /// Captured stderr bytes (capped at 4 MiB).
    pub stderr: Vec<u8>,
    /// `true` if stdout exceeded the 4 MiB capture cap and was truncated.
    #[serde(default)]
    pub stdout_truncated: bool,
    /// `true` if stderr exceeded the 4 MiB capture cap and was truncated.
    #[serde(default)]
    pub stderr_truncated: bool,
}

/// Inspectable `bwrap` argument plan constructed by [`TierBRunner`].
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierBBwrapPlan {
    /// Resolved `bwrap` binary path.
    pub bwrap_bin: PathBuf,
    /// Complete argument vector passed to `bwrap`.
    pub args: Vec<String>,
}

/// Configuration for the opt-in Tier-B hermetic `bwrap` runner.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierBRunnerConfig {
    /// Optional explicit `bwrap` binary path (defaults to [`find_bwrap`]).
    pub bwrap_path: Option<PathBuf>,
    /// When `true` (`--secure`), all Tier-B subprocess execution is denied.
    pub secure: bool,
    /// Must be explicitly `true` (`--allow-untrusted-build`) to spawn any build command.
    pub allow_untrusted_build: bool,
    /// Wall-clock timeout in milliseconds per command.
    pub timeout_ms: u64,
    /// Optional host Rust toolchain sysroot directory bound read-only at `/sandbox/rust`.
    pub rustc_sysroot: Option<PathBuf>,
    /// Additional explicit `(host_path, guest_path)` read-only bind mounts.
    pub extra_ro_binds: Vec<(PathBuf, String)>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Default for TierBRunnerConfig {
    fn default() -> Self {
        Self {
            bwrap_path: None,
            secure: false,
            allow_untrusted_build: false,
            timeout_ms: DEFAULT_BWRAP_TIMEOUT_MS,
            rustc_sysroot: None,
            extra_ro_binds: Vec::new(),
        }
    }
}

/// Opt-in hermetic Linux `bwrap` runner for Tier-B `compile_commands.json` and Rust DWARF
/// field projection.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug)]
pub struct TierBRunner {
    config: TierBRunnerConfig,
}

#[cfg(not(target_arch = "wasm32"))]
impl TierBRunner {
    /// Construct a new [`TierBRunner`] with `config`.
    #[must_use]
    pub const fn new(config: TierBRunnerConfig) -> Self {
        Self { config }
    }

    /// Borrow the active configuration.
    #[must_use]
    pub const fn config(&self) -> &TierBRunnerConfig {
        &self.config
    }

    /// Build a fail-closed `bwrap` invocation plan for executing `argv` with `source_root`
    /// mounted read-only at `/sandbox/src` and `work_dir` mounted read-write at `/sandbox/work`.
    pub fn build_plan(
        &self,
        source_root: &Path,
        work_dir: &Path,
        argv: &[String],
    ) -> Result<TierBBwrapPlan, QueryError> {
        if self.config.secure {
            return Err(QueryError::VerifyError(
                "Tier-B bwrap runner is denied under --secure".to_string(),
            ));
        }
        if !self.config.allow_untrusted_build {
            return Err(QueryError::VerifyError(
                "Tier-B build execution requires explicit --allow-untrusted-build".to_string(),
            ));
        }
        if argv.is_empty() {
            return Err(QueryError::VerifyError(
                "Tier-B command argv must not be empty".to_string(),
            ));
        }
        for a in argv {
            if a.contains('\0') {
                return Err(QueryError::VerifyError(
                    "Tier-B command argument contains NUL byte".to_string(),
                ));
            }
        }
        let bwrap_bin = resolve_bwrap_path(self.config.bwrap_path.as_deref())?;
        validate_real_dir(source_root, "source_root")?;
        validate_real_dir(work_dir, "work_dir")?;

        let mut ro_binds = vec![(source_root.to_path_buf(), "/sandbox/src".to_string())];
        for (hp, gp) in &self.config.extra_ro_binds {
            validate_extra_ro_bind(hp, gp)?;
            ro_binds.push((hp.clone(), gp.clone()));
        }
        let mut env_vars = BTreeMap::new();
        let path_val = if let Some(ref sysroot) = self.config.rustc_sysroot {
            validate_real_dir(sysroot, "rustc_sysroot")?;
            ro_binds.push((sysroot.clone(), "/sandbox/rust".to_string()));
            "/sandbox/rust/bin:/usr/bin:/bin".to_string()
        } else {
            "/usr/bin:/bin".to_string()
        };
        let _p = env_vars.insert("PATH".to_string(), path_val);
        let _h = env_vars.insert("HOME".to_string(), "/tmp".to_string());
        let args = assemble_bwrap_args(&ro_binds, work_dir, "/sandbox/work", &env_vars, argv)?;
        Ok(TierBBwrapPlan { bwrap_bin, args })
    }

    /// Execute `argv` inside the hermetic `bwrap` sandbox and return bounded stdout/stderr.
    pub fn run_command(
        &self,
        source_root: &Path,
        work_dir: &Path,
        argv: &[String],
    ) -> Result<BwrapExecOutput, QueryError> {
        let plan = self.build_plan(source_root, work_dir, argv)?;
        exec_bwrap_plan(&plan.bwrap_bin, &plan.args, &[], self.config.timeout_ms)
    }

    /// Execute a single `compile_commands.json` entry inside `bwrap`.
    pub fn run_compile_entry(
        &self,
        source_root: &Path,
        work_dir: &Path,
        entry: &CompileCommandEntry,
    ) -> Result<BwrapExecOutput, QueryError> {
        let argv = entry.resolved_argv()?;
        self.run_command(source_root, work_dir, &argv)
    }

    /// Run an explicit field-projection command inside `bwrap` and parse its `STRUCT`/`FIELD`
    /// stdout records into verified [`SourceStructLayout`]s.
    pub fn run_rust_dwarf_field_projection(
        &self,
        source_root: &Path,
        work_dir: &Path,
        argv: &[String],
    ) -> Result<Vec<SourceStructLayout>, QueryError> {
        let out = self.run_command(source_root, work_dir, argv)?;
        if out.timed_out {
            return Err(QueryError::VerifyError(format!(
                "Tier-B Rust DWARF projection timed out after {} ms",
                self.config.timeout_ms
            )));
        }
        if out.stdout_truncated {
            return Err(QueryError::VerifyError(
                "Tier-B Rust DWARF projection stdout exceeded 4 MiB capture cap".to_string(),
            ));
        }
        if out.exit_code != 0 {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(QueryError::VerifyError(format!(
                "Tier-B Rust DWARF projection failed (exit {}): {}",
                out.exit_code,
                stderr.trim()
            )));
        }
        let stdout = String::from_utf8(out.stdout).map_err(|err| {
            QueryError::CodecError(format!("field projection stdout is not UTF-8: {err}"))
        })?;
        parse_rust_dwarf_field_projection(&stdout)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn resolve_bwrap_path(explicit: Option<&Path>) -> Result<PathBuf, QueryError> {
    #[cfg(not(target_os = "linux"))]
    {
        let _unused = explicit;
        Err(QueryError::VerifyError(
            "bwrap sandbox requires Linux; refusing to run unsandboxed".to_string(),
        ))
    }
    #[cfg(target_os = "linux")]
    {
        let bin = match explicit {
            Some(p) => p.to_path_buf(),
            None => find_bwrap().ok_or_else(|| {
                QueryError::VerifyError(
                    "bwrap binary not found in /usr/bin/bwrap or PATH; refusing to run unsandboxed"
                        .to_string(),
                )
            })?,
        };
        if !bin.is_file() {
            return Err(QueryError::VerifyError(format!(
                "bwrap binary `{}` does not exist; refusing to run unsandboxed",
                bin.display()
            )));
        }
        Ok(bin)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn validate_real_dir(path: &Path, label: &str) -> Result<(), QueryError> {
    let meta = fs::symlink_metadata(path).map_err(|err| {
        QueryError::VerifyError(format!("{label} `{}` invalid: {err}", path.display()))
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return Err(QueryError::VerifyError(format!(
            "{label} `{}` must be a real non-symlink directory",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn validate_extra_ro_bind(host: &Path, guest: &str) -> Result<(), QueryError> {
    validate_guest_mount(guest)?;
    for reserved in [
        "/",
        "/usr",
        "/lib",
        "/lib64",
        "/bin",
        "/proc",
        "/dev",
        "/tmp",
        "/sandbox/src",
        "/sandbox/work",
        "/sandbox/rust",
        "/sandbox/ref_bin",
        "/sandbox/qemu",
        "/sandbox/cc",
        "/sandbox/candidate",
    ] {
        if guest == reserved {
            return Err(QueryError::VerifyError(format!(
                "extra_ro_binds may not override reserved sandbox mount `{reserved}`"
            )));
        }
    }
    let meta = fs::symlink_metadata(host).map_err(|err| {
        QueryError::VerifyError(format!("extra_ro_bind `{}` invalid: {err}", host.display()))
    })?;
    if meta.file_type().is_symlink() {
        return Err(QueryError::VerifyError(format!(
            "extra_ro_bind `{}` must not be a symlink",
            host.display()
        )));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn validate_guest_mount(guest: &str) -> Result<(), QueryError> {
    if !guest.starts_with('/') || guest.len() == 1 || guest.contains('\0') || guest.ends_with('/') {
        return Err(QueryError::VerifyError(format!(
            "invalid sandbox mount destination `{guest}`"
        )));
    }
    if guest[1..]
        .split('/')
        .any(|s| s.is_empty() || s == "." || s == "..")
    {
        return Err(QueryError::VerifyError(format!(
            "non-canonical sandbox mount destination `{guest}`"
        )));
    }
    if guest == "/usr/local" || guest.starts_with("/usr/local/") {
        return Err(QueryError::VerifyError(
            "binding into masked /usr/local is disallowed".to_string(),
        ));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn assemble_bwrap_args(
    ro_binds: &[(PathBuf, String)],
    work_dir: &Path,
    chdir: &str,
    env_vars: &BTreeMap<String, String>,
    argv: &[String],
) -> Result<Vec<String>, QueryError> {
    let mut args = vec![
        "--unshare-all".to_string(),
        "--die-with-parent".to_string(),
        "--new-session".to_string(),
        "--ro-bind".to_string(),
        "/usr".to_string(),
        "/usr".to_string(),
        "--ro-bind-try".to_string(),
        "/lib".to_string(),
        "/lib".to_string(),
        "--ro-bind-try".to_string(),
        "/lib64".to_string(),
        "/lib64".to_string(),
        "--ro-bind-try".to_string(),
        "/bin".to_string(),
        "/bin".to_string(),
        "--tmpfs".to_string(),
        "/usr/local".to_string(),
        "--remount-ro".to_string(),
        "/usr/local".to_string(),
        "--tmpfs".to_string(),
        "/tmp".to_string(),
        "--proc".to_string(),
        "/proc".to_string(),
        "--dev".to_string(),
        "/dev".to_string(),
    ];
    for (host, guest) in ro_binds {
        validate_guest_mount(guest)?;
        let hs = host.to_str().ok_or_else(|| {
            QueryError::VerifyError(format!("non-UTF-8 host bind path `{}`", host.display()))
        })?;
        args.push("--ro-bind".to_string());
        args.push(hs.to_string());
        args.push(guest.clone());
    }
    let ws = work_dir.to_str().ok_or_else(|| {
        QueryError::VerifyError(format!("non-UTF-8 work_dir `{}`", work_dir.display()))
    })?;
    args.push("--bind".to_string());
    args.push(ws.to_string());
    args.push("/sandbox/work".to_string());
    args.push("--chdir".to_string());
    args.push(chdir.to_string());
    args.push("--clearenv".to_string());
    for (k, v) in env_vars {
        if k.is_empty() || k.contains('=') || k.contains('\0') || v.contains('\0') {
            return Err(QueryError::VerifyError(format!(
                "invalid sandbox environment variable `{k}`"
            )));
        }
        args.push("--setenv".to_string());
        args.push(k.clone());
        args.push(v.clone());
    }
    args.push("--".to_string());
    args.extend(argv.iter().cloned());
    Ok(args)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn exec_bwrap_plan(
    bwrap_bin: &Path,
    args: &[String],
    stdin_bytes: &[u8],
    timeout_ms: u64,
) -> Result<BwrapExecOutput, QueryError> {
    let child = Command::new(bwrap_bin)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| {
            QueryError::VerifyError(format!("failed to spawn {}: {err}", bwrap_bin.display()))
        })?;
    let mut guard = ChildGuard(Some(child));
    let Some(ref mut proc_ref) = guard.0 else {
        return Err(QueryError::VerifyError("missing child handle".to_string()));
    };
    let stdin_h = proc_ref.stdin.take();
    let stdout_h = proc_ref.stdout.take();
    let stderr_h = proc_ref.stderr.take();
    let payload = stdin_bytes.to_vec();
    let wt = thread::spawn(move || {
        if let Some(mut s) = stdin_h {
            let _w = s.write_all(&payload);
            let _f = s.flush();
        }
    });
    let ot = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut o) = stdout_h {
            let _r = o
                .by_ref()
                .take(MAX_CAPTURE_BYTES.saturating_add(1))
                .read_to_end(&mut buf);
        }
        let trunc = (buf.len() as u64) > MAX_CAPTURE_BYTES;
        if trunc {
            buf.truncate(MAX_CAPTURE_BYTES as usize);
        }
        (buf, trunc)
    });
    let et = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut e) = stderr_h {
            let _r = e
                .by_ref()
                .take(MAX_CAPTURE_BYTES.saturating_add(1))
                .read_to_end(&mut buf);
        }
        let trunc = (buf.len() as u64) > MAX_CAPTURE_BYTES;
        if trunc {
            buf.truncate(MAX_CAPTURE_BYTES as usize);
        }
        (buf, trunc)
    });
    let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(10));
    let mut timed_out = false;
    let mut exit_code = -1i32;
    while let Some(c) = guard.0.as_mut() {
        match c.try_wait() {
            Ok(Some(status)) => {
                exit_code = status.code().unwrap_or(-1);
                let _taken = guard.0.take();
                break;
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    break;
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(err) => {
                drop(guard);
                let _j = (wt.join(), ot.join(), et.join());
                return Err(QueryError::VerifyError(format!("wait failed: {err}")));
            }
        }
    }
    drop(guard);
    let _jw = wt.join();
    let (stdout, stdout_truncated) = ot.join().unwrap_or_default();
    let (stderr, stderr_truncated) = et.join().unwrap_or_default();
    Ok(BwrapExecOutput {
        exit_code,
        timed_out,
        stdout,
        stderr,
        stdout_truncated,
        stderr_truncated,
    })
}

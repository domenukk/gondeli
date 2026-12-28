//! Optional OS-enforced confinement (`--secure-os`) backed by Linux `bubblewrap` (`bwrap`),
//! with a pure-Rust `gndli-sandbox-launch` (Landlock + seccomp-BPF) fallback when `bwrap` is
//! unavailable.
//!
//! When `bwrap` is available, `gndli` re-executes itself inside a fresh
//! user/PID/IPC/net/UTS/cgroup namespace with a minimal read-only rootfs, `/usr/local` masked
//! as an empty read-only tmpfs, ephemeral `/tmp`, private `/proc` and `/dev`, `--die-with-parent`,
//! and `--new-session`. When `bwrap` is absent, `gndli` invokes a sibling (or absolute-`PATH`)
//! `gndli-sandbox-launch` binary enforcing `PR_SET_NO_NEW_PRIVS`, Landlock, and seccomp-BPF
//! (`--no-net --no-rwx`), rewriting `--secure-os` to `--secure` only after confinement succeeds.
//! Both backends expose explicit inputs read-only and stage `--out` in a `0o700` directory
//! committed only on exit `0`.
//!
//! Fail-closed invariant: if neither backend is available, the host OS is unsupported, or kernel
//! enforcement fails, `--secure-os` returns an explicit error and NEVER falls back to unsandboxed
//! execution.

#![forbid(unsafe_code)]

mod launcher;
#[cfg(test)]
mod tests;

pub use launcher::{
    LauncherPlan, OsSandboxBackend, SANDBOX_LAUNCHER_BIN, build_launcher_plan,
    find_sandbox_launcher, install_post_exec_seccomp, run_in_launcher_captured,
    run_in_launcher_inherit, select_os_sandbox_backend,
};

use std::ffi::OsStr;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static STAGE_SEQ: AtomicU64 = AtomicU64::new(0);

use gndli_agent::SandboxMode;
use gndli_agent::sandbox::parse_strict_bool;

use crate::args::{CliCommand, DecompileFormat, ProjectAction, WorldCommand, split_flag};
use crate::error::CliError;
use crate::fs_safe::{
    copy_regular_atomic_no_symlink, create_dir_private, ensure_dir_no_symlink,
    reject_symlink_ancestors, reject_symlink_if_exists, strip_trailing_seps,
};

/// Environment sentinel set inside the `bwrap` child to prevent recursive re-exec.
///
/// Checked together with `std::process::id() <= 2` on Linux (since `bwrap --unshare-all`
/// places the child inside a fresh PID namespace as PID 2 beneath bwrap's PID 1 reaper)
/// so setting this environment variable on a normal host PID cannot bypass confinement.
pub const OS_SANDBOX_ENV: &str = "GNDLI_SECURE_OS_ACTIVE";

/// Default path probed first for Linux `bubblewrap`.
pub const DEFAULT_BWRAP_PATH: &str = "/usr/bin/bwrap";

/// Mount point where the `gndli` binary itself is bind-mounted read-only inside `bwrap`.
const SANDBOX_SELF_BIN: &str = "/sandbox/gndli";

/// Return `true` when the current process is already running inside the `--secure-os` sandbox.
#[must_use]
pub fn is_inside_os_sandbox() -> bool {
    let sentinel = std::env::var_os(OS_SANDBOX_ENV).as_deref() == Some(OsStr::new("1"));
    if !sentinel {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        std::process::id() <= 2 && Path::new(SANDBOX_SELF_BIN).is_file()
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Locate the `bwrap` executable on disk (`/usr/bin/bwrap`, then absolute `PATH` entries;
/// never a symbolic link or non-executable file).
#[must_use]
pub fn find_bwrap() -> Option<PathBuf> {
    let default = Path::new(DEFAULT_BWRAP_PATH);
    if is_executable_non_symlink(default) {
        return Some(default.to_path_buf());
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        if !dir.is_absolute() {
            continue;
        }
        let cand = dir.join("bwrap");
        if is_executable_non_symlink(&cand) {
            return Some(cand);
        }
    }
    None
}

#[cfg(unix)]
const EXEC_MODE_MASK: u32 = 0o111;

fn is_executable_non_symlink(path: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    if !meta.file_type().is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & EXEC_MODE_MASK != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Single read-only or read-write bind-mount planned for a `bwrap` invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SandboxBind {
    /// Absolute host path (already verified non-symlink).
    pub host: PathBuf,
    /// Destination path inside the sandbox rootfs.
    pub guest: String,
    /// `true` for `--ro-bind`, `false` for `--bind`.
    pub read_only: bool,
}

/// Staged `--out` directory committed into `final_dir` after the sandboxed child exits `0`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedOutDir {
    /// Ephemeral `0o700` host staging directory mounted RW at `/sandbox/out`.
    pub staging_dir: PathBuf,
    /// Final host destination directory populated on exit `0`.
    pub final_dir: PathBuf,
}

/// Staged single `--out` file committed into `final_dest` after the sandboxed child exits `0`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedOutFile {
    /// Ephemeral `0o700` host staging directory.
    pub staging_dir: PathBuf,
    /// Path inside `staging_dir` written by the sandboxed child.
    pub staged_file: PathBuf,
    /// Final host destination path populated on exit `0`.
    pub final_dest: PathBuf,
}

/// Planned `bwrap` launch specification (purely inspectable for tests).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BwrapPlan {
    /// Complete argument vector passed to `bwrap` (excluding `argv[0]`).
    pub bwrap_args: Vec<String>,
    /// Bind mounts included in `bwrap_args`.
    pub binds: Vec<SandboxBind>,
    /// Optional staging directory holding a single `--out` file to commit on exit `0`.
    pub staged_out_file: Option<(PathBuf, PathBuf, PathBuf)>,
    /// Optional staging directory holding an `--out` directory (e.g. `export-c`/`export-rs`).
    pub staged_out_dir: Option<StagedOutDir>,
}

struct StagedOutputs {
    file: Option<StagedOutFile>,
    dir: Option<StagedOutDir>,
}

impl StagedOutputs {
    fn from_bwrap(plan: BwrapPlan) -> Self {
        Self {
            file: plan.staged_out_file.map(|(s, f, d)| StagedOutFile {
                staging_dir: s,
                staged_file: f,
                final_dest: d,
            }),
            dir: plan.staged_out_dir,
        }
    }
}

/// Execute `argv` inside `bwrap` (or fallback `gndli-sandbox-launch`), inheriting stdio,
/// and return the child exit code, or fail closed if neither backend is available/supported.
pub fn exec_in_os_sandbox_inherit(argv: &[String], cmd: &CliCommand) -> Result<i32, CliError> {
    #[cfg(not(target_os = "linux"))]
    {
        let _unused = (argv, cmd);
        Err(CliError::runtime(
            "OS sandbox (--secure-os) requires Linux (bwrap or gndli-sandbox-launch); unsupported on this OS",
        ))
    }
    #[cfg(target_os = "linux")]
    {
        let exe = std::env::current_exe().map_err(|err| {
            CliError::runtime(format!(
                "OS sandbox (--secure-os) failed to locate current executable: {err}"
            ))
        })?;
        match select_os_sandbox_backend(find_bwrap(), find_sandbox_launcher(&exe))? {
            OsSandboxBackend::Bwrap(bwrap) => run_in_bwrap_inherit(&bwrap, &exe, argv, cmd),
            OsSandboxBackend::Launcher(launcher) => {
                run_in_launcher_inherit(&launcher, &exe, argv, cmd)
            }
        }
    }
}

fn require_backend_bin(bin: &Path, label: &str, reject_symlink: bool) -> Result<(), CliError> {
    let ok = if reject_symlink {
        is_executable_non_symlink(bin)
    } else {
        bin.is_file()
    };
    if ok {
        return Ok(());
    }
    let reason = if reject_symlink && fs::symlink_metadata(bin).is_ok() {
        "is not an executable regular non-symlink file"
    } else {
        "does not exist"
    };
    Err(CliError::runtime(format!(
        "OS sandbox (--secure-os) failed: `{label}` binary `{}` {reason}",
        bin.display()
    )))
}

fn strip_loader_env(cmd: &mut Command) {
    for (key, _val) in std::env::vars_os() {
        let is_loader_var = {
            #[cfg(unix)]
            {
                use std::os::unix::ffi::OsStrExt;
                let raw = key.as_bytes();
                raw.starts_with(b"LD_") || raw.starts_with(b"DYLD_")
            }
            #[cfg(not(unix))]
            {
                let s = key.to_string_lossy();
                s.starts_with("LD_") || s.starts_with("DYLD_")
            }
        };
        if is_loader_var {
            let _c = cmd.env_remove(&key);
        }
    }
}

fn spawn_inherit(
    bin: &Path,
    label: &str,
    args: &[String],
    staged: StagedOutputs,
) -> Result<i32, CliError> {
    let mut cmd = Command::new(bin);
    strip_loader_env(&mut cmd);
    let status = cmd
        .args(args)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status();
    finish_staged_plan(label, staged, status.map(|s| s.code().unwrap_or(1)))
}

fn spawn_captured<W: Write, E: Write>(
    bin: &Path,
    label: &str,
    args: &[String],
    staged: StagedOutputs,
    out: &mut W,
    err: &mut E,
) -> Result<i32, CliError> {
    let mut cmd = Command::new(bin);
    strip_loader_env(&mut cmd);
    match cmd.args(args).output() {
        Ok(output) => {
            let write_res = out
                .write_all(&output.stdout)
                .and_then(|()| out.flush())
                .and_then(|()| err.write_all(&output.stderr))
                .and_then(|()| err.flush());
            if let Err(io_err) = write_res {
                cleanup_staging(&staged.file, &staged.dir);
                return Err(CliError::Io(io_err));
            }
            finish_staged_plan(label, staged, Ok(output.status.code().unwrap_or(1)))
        }
        Err(io_err) => finish_staged_plan(label, staged, Err(io_err)),
    }
}

/// Execute `argv` inside an explicit `bwrap` binary, inheriting stdio streams.
pub fn run_in_bwrap_inherit(
    bwrap_bin: &Path,
    self_exe: &Path,
    argv: &[String],
    cmd: &CliCommand,
) -> Result<i32, CliError> {
    require_backend_bin(bwrap_bin, "bwrap", true)?;
    let plan = build_bwrap_plan(self_exe, argv, cmd)?;
    let args = plan.bwrap_args.clone();
    spawn_inherit(bwrap_bin, "bwrap", &args, StagedOutputs::from_bwrap(plan))
}

/// Execute `argv` inside an explicit `bwrap` binary, capturing stdout/stderr into `out`/`err`.
pub fn run_in_bwrap_captured<W: Write, E: Write>(
    bwrap_bin: &Path,
    self_exe: &Path,
    argv: &[String],
    cmd: &CliCommand,
    out: &mut W,
    err: &mut E,
) -> Result<i32, CliError> {
    require_backend_bin(bwrap_bin, "bwrap", true)?;
    let plan = build_bwrap_plan(self_exe, argv, cmd)?;
    let args = plan.bwrap_args.clone();
    spawn_captured(
        bwrap_bin,
        "bwrap",
        &args,
        StagedOutputs::from_bwrap(plan),
        out,
        err,
    )
}

fn finish_staged_plan(
    label: &str,
    staged: StagedOutputs,
    code_res: Result<i32, std::io::Error>,
) -> Result<i32, CliError> {
    let code = match code_res {
        Ok(c) => c,
        Err(io_err) => {
            cleanup_staging(&staged.file, &staged.dir);
            return Err(CliError::runtime(format!(
                "OS sandbox (--secure-os) failed to launch {label}: {io_err}"
            )));
        }
    };
    if code == 0
        && let Some(ref sf) = staged.file
    {
        let (staging_dir, staged_file, final_dest) =
            (&sf.staging_dir, &sf.staged_file, &sf.final_dest);
        match fs::symlink_metadata(staged_file) {
            Ok(meta) if meta.file_type().is_file() => {
                if let Err(err) = reject_symlink_if_exists(final_dest) {
                    let _rm = fs::remove_dir_all(staging_dir);
                    return Err(err);
                }
                if let Some(parent) = final_dest.parent()
                    && !parent.as_os_str().is_empty()
                    && let Err(err) = ensure_dir_no_symlink(parent)
                {
                    let _rm = fs::remove_dir_all(staging_dir);
                    return Err(err);
                }
                if let Err(rename_err) = fs::rename(staged_file, final_dest) {
                    let copy_res = copy_regular_atomic_no_symlink(staged_file, final_dest);
                    let _rm = fs::remove_dir_all(staging_dir);
                    if let Err(copy_err) = copy_res {
                        return Err(CliError::runtime(format!(
                            "OS sandbox (--secure-os) failed to commit --out `{}` (rename: {rename_err}; copy: {copy_err})",
                            final_dest.display()
                        )));
                    }
                } else {
                    let _rm = fs::remove_dir_all(staging_dir);
                }
            }
            Ok(meta) => {
                let _rm = fs::remove_dir_all(staging_dir);
                return Err(CliError::runtime(format!(
                    "sandbox violation: --secure-os staged output `{}` is not a regular file (symlink={})",
                    staged_file.display(),
                    meta.file_type().is_symlink()
                )));
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                let _rm = fs::remove_dir_all(staging_dir);
            }
            Err(err) => {
                let _rm = fs::remove_dir_all(staging_dir);
                return Err(CliError::Io(err));
            }
        }
    } else if code == 0
        && let Some(ref staged_dir) = staged.dir
    {
        let commit_res = commit_staged_dir(&staged_dir.staging_dir, &staged_dir.final_dir);
        let _rm = fs::remove_dir_all(&staged_dir.staging_dir);
        commit_res?;
    } else {
        cleanup_staging(&staged.file, &staged.dir);
    }
    Ok(code)
}

fn commit_staged_dir(staging_dir: &Path, final_dir: &Path) -> Result<(), CliError> {
    reject_symlink_if_exists(final_dir)?;
    ensure_dir_no_symlink(final_dir)?;
    for entry_res in fs::read_dir(staging_dir)? {
        let entry = entry_res?;
        let src = entry.path();
        let meta = fs::symlink_metadata(&src)?;
        if !meta.file_type().is_file() {
            return Err(CliError::runtime(format!(
                "sandbox violation: --secure-os staged directory output `{}` is not a regular file",
                src.display()
            )));
        }
        let dst = final_dir.join(entry.file_name());
        reject_symlink_if_exists(&dst)?;
        if fs::rename(&src, &dst).is_err() {
            copy_regular_atomic_no_symlink(&src, &dst)?;
        }
    }
    Ok(())
}

fn cleanup_staging(staged: &Option<StagedOutFile>, staged_dir: &Option<StagedOutDir>) {
    if let Some(sf) = staged {
        let _rm = fs::remove_dir_all(&sf.staging_dir);
    }
    if let Some(dir) = staged_dir {
        let _rm = fs::remove_dir_all(&dir.staging_dir);
    }
}

struct CollectedIo {
    exe_canon: PathBuf,
    cwd: PathBuf,
    binds: Vec<SandboxBind>,
    child_argv: Vec<String>,
    staged_out_file: Option<StagedOutFile>,
    staged_out_dir: Option<StagedOutDir>,
}

fn collect_sandbox_io(
    self_exe: &Path,
    argv: &[String],
    cmd: &CliCommand,
    remap_to_guest: bool,
) -> Result<CollectedIo, CliError> {
    if matches!(cmd, CliCommand::World(WorldCommand::Serve(_))) {
        return Err(CliError::runtime(
            "sandbox violation: gndli world serve is forbidden in --secure mode",
        ));
    }
    let exe_canon = fs::canonicalize(self_exe).map_err(|err| {
        CliError::runtime(format!(
            "OS sandbox (--secure-os) failed to canonicalize `{}`: {err}",
            self_exe.display()
        ))
    })?;
    let cwd = std::env::current_dir().map_err(|err| {
        CliError::runtime(format!(
            "OS sandbox (--secure-os) failed to determine working directory: {err}"
        ))
    })?;
    let mut binds: Vec<SandboxBind> = Vec::new();
    let mut child_argv = Vec::with_capacity(argv.len() + 1);
    let mut staged_out_file: Option<StagedOutFile> = None;
    let mut staged_out_dir: Option<StagedOutDir> = None;
    let mut next_in_idx = 0usize;
    let mut saw_secure = false;
    let mut saw_secure_os = false;

    let out_is_dir = matches!(
        cmd,
        CliCommand::Decompile(d)
            if matches!(d.format, DecompileFormat::ExportC | DecompileFormat::ExportRs)
    );
    let expected_pos_files = positional_input_count(cmd);
    let pos_allows_dir = matches!(
        cmd,
        CliCommand::Project(
            ProjectAction::Vcs(_) | ProjectAction::Check(_) | ProjectAction::Index(_)
        )
    ) || matches!(
        cmd,
        CliCommand::Spec(s) if s.action == crate::args::SpecAction::Install
    );
    let is_objdump_cmd = matches!(cmd, CliCommand::Objdump(_));
    let mut current_subcmd: Option<String> = None;

    let mut i = 0usize;
    let mut seen_subcmd = false;
    let mut is_project_cmd = false;
    let mut skip_sub_tokens = 0usize;
    let mut pos_files_bound = 0usize;
    let mut saw_path_flag = false;
    let mut saw_project_dir = false;
    let mut literal = false;

    let bind_res: Result<(), CliError> = (|| {
        while i < argv.len() {
            let raw = &argv[i];
            if !literal && raw == "--" {
                literal = true;
                child_argv.push(raw.clone());
                i += 1;
                continue;
            }
            if !literal && raw.starts_with('-') {
                let (flag, inline) = split_flag(raw);
                if !remap_to_guest && flag == "--secure-os" {
                    // Rewrite `--secure-os` -> `--secure` for the launcher child so it does not
                    // rely on a spoofable env sentinel to prevent recursive re-exec; the launcher
                    // installs Landlock + seccomp-BPF fail-closed before calling `execve`.
                    let enabled = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                    if saw_secure_os && !enabled {
                        return Err(CliError::usage(
                            "cannot downgrade --secure-os to --secure-os=false after --secure-os was enabled",
                        ));
                    }
                    if enabled {
                        child_argv.push("--secure".to_string());
                        saw_secure_os = true;
                        saw_secure = true;
                    }
                    i += 1;
                    continue;
                }
                if flag == "--secure" && parse_strict_bool(flag, inline).map_err(CliError::usage)? {
                    saw_secure = true;
                }
                let is_input_file_flag = matches!(
                    flag,
                    "--file"
                        | "--image"
                        | "--kernel"
                        | "--initrd"
                        | "--dtb"
                        | "--lua-script"
                        | "--lua-path"
                        | "--from-snapshot"
                        | "--load-snapshot"
                        | "--symbex-snapshot"
                        | "--wasm"
                        | "--probe"
                        | "--binary"
                        | "--index"
                        | "--r8-mapping"
                        | "--supply-chain"
                        | "--type-archive"
                        | "--apply"
                        | "--payload-file"
                        | "--tier-a"
                        | "--layouts"
                        | "--jni"
                        | "--compile-commands"
                        | "--fid-db"
                        | "--f4-orig"
                        | "--f4-cand"
                ) || (matches!(cmd, CliCommand::Spec(_))
                    && flag == "--base")
                    || (matches!(cmd, CliCommand::Rehost(_)) && flag == "--profile")
                    || (matches!(
                        cmd,
                        CliCommand::Project(ProjectAction::CheckDocs { update: false, .. })
                    ) && flag == "--path");
                let is_input_dir_or_file_flag = matches!(
                    flag,
                    "--sleigh-dir"
                        | "--cache"
                        | "--cache-dir"
                        | "--lift-cache-dir"
                        | "--root"
                        | "--static-dir"
                        | "--isa-dir"
                        | "--isa-cache-dir"
                        | "--project"
                        | "--fleet"
                ) || (flag == "-C" && !is_objdump_cmd);
                let is_patch_dry_run = matches!(cmd, CliCommand::Patch(p) if p.dry_run);
                let is_out_flag = matches!(flag, "--out" | "-o") && !is_patch_dry_run;

                if flag == "--path" {
                    saw_path_flag = true;
                }
                if flag == "--project" || (flag == "-C" && !is_objdump_cmd) {
                    saw_project_dir = true;
                }
                if is_input_file_flag || is_input_dir_or_file_flag || is_out_flag {
                    let (val, consumed_next) = if let Some(v) = inline {
                        (v.to_string(), false)
                    } else if let Some(v) = argv.get(i + 1) {
                        (v.clone(), true)
                    } else {
                        child_argv.push(raw.clone());
                        i += 1;
                        continue;
                    };
                    let rewritten = if is_out_flag {
                        bind_output_path(
                            &cwd,
                            Path::new(&val),
                            out_is_dir,
                            remap_to_guest,
                            &mut binds,
                            &mut staged_out_file,
                            &mut staged_out_dir,
                        )?
                    } else if flag == "--file" && val == "-" {
                        val
                    } else {
                        bind_input_path(
                            &cwd,
                            Path::new(&val),
                            is_input_dir_or_file_flag,
                            remap_to_guest,
                            &mut next_in_idx,
                            &mut binds,
                        )?
                    };
                    if inline.is_some() {
                        child_argv.push(format!("{flag}={rewritten}"));
                    } else {
                        child_argv.push(flag.to_string());
                        child_argv.push(rewritten);
                    }
                    i += if consumed_next { 2 } else { 1 };
                    continue;
                }
                if flag_takes_value_for(current_subcmd.as_deref(), flag) && inline.is_none() {
                    child_argv.push(raw.clone());
                    if let Some(v) = argv.get(i + 1) {
                        child_argv.push(v.clone());
                        i += 2;
                    } else {
                        i += 1;
                    }
                    continue;
                }
                child_argv.push(raw.clone());
                i += 1;
                continue;
            }

            if !seen_subcmd {
                seen_subcmd = true;
                current_subcmd = Some(raw.clone());
                is_project_cmd = raw == "project";
                skip_sub_tokens = usize::from(matches!(
                    raw.as_str(),
                    "serve" | "project" | "debug" | "spec" | "world"
                ));
                child_argv.push(raw.clone());
                i += 1;
                continue;
            }
            if skip_sub_tokens > 0 {
                skip_sub_tokens -= 1;
                if is_project_cmd && matches!(raw.as_str(), "vcs" | "index") {
                    skip_sub_tokens += 1;
                    is_project_cmd = false;
                }
                child_argv.push(raw.clone());
                i += 1;
                continue;
            }
            if pos_files_bound < expected_pos_files {
                let rewritten = bind_input_path(
                    &cwd,
                    Path::new(raw),
                    pos_allows_dir,
                    remap_to_guest,
                    &mut next_in_idx,
                    &mut binds,
                )?;
                if pos_allows_dir {
                    saw_project_dir = true;
                }
                child_argv.push(rewritten);
                pos_files_bound += 1;
            } else {
                child_argv.push(raw.clone());
            }
            i += 1;
        }
        if pos_allows_dir
            && !saw_project_dir
            && let CliCommand::Project(action) = cmd
        {
            let default_dir = match action {
                ProjectAction::Vcs(v) => Some(v.project.as_path()),
                ProjectAction::Check(c) => Some(c.project.as_path()),
                ProjectAction::Workspace(w) => Some(w.project.as_path()),
                ProjectAction::Index(ix) => match &ix.cmd {
                    crate::args_vcs::IndexSubcmd::Build { project, .. } => Some(project.as_path()),
                    crate::args_vcs::IndexSubcmd::Query { .. } => None,
                },
                _ => None,
            };
            if let Some(dir_path) = default_dir
                && resolve_abs(&cwd, dir_path).exists()
            {
                let rewritten = bind_input_path(
                    &cwd,
                    dir_path,
                    true,
                    remap_to_guest,
                    &mut next_in_idx,
                    &mut binds,
                )?;
                child_argv.push(rewritten);
            }
        }
        if !saw_path_flag
            && let CliCommand::Project(ProjectAction::CheckDocs {
                path,
                update: false,
                ..
            }) = cmd
        {
            let rewritten = bind_input_path(
                &cwd,
                path,
                false,
                remap_to_guest,
                &mut next_in_idx,
                &mut binds,
            )?;
            child_argv.push("--path".to_string());
            child_argv.push(rewritten);
        }
        Ok(())
    })();
    if let Err(err) = bind_res {
        cleanup_staging(&staged_out_file, &staged_out_dir);
        return Err(err);
    }
    if !remap_to_guest && !saw_secure {
        child_argv.insert(0, "--secure".to_string());
    }
    Ok(CollectedIo {
        exe_canon,
        cwd,
        binds,
        child_argv,
        staged_out_file,
        staged_out_dir,
    })
}

struct SleighEnvBind {
    env_key: &'static str,
    host: PathBuf,
    guest: &'static str,
}

fn resolve_one_sleigh_env(cwd: &Path, env_key: &'static str) -> Result<Option<PathBuf>, CliError> {
    let Some(sleigh_os) = std::env::var_os(env_key).filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    let sleigh_path = strip_trailing_seps(&resolve_abs(cwd, Path::new(&sleigh_os)));
    reject_symlink_ancestors(&sleigh_path)?;
    let Ok(meta) = fs::symlink_metadata(&sleigh_path) else {
        return Ok(None);
    };
    if meta.file_type().is_symlink() {
        return Err(CliError::runtime(format!(
            "sandbox violation: symlink {env_key} `{}` is forbidden in --secure-os mode",
            sleigh_path.display()
        )));
    }
    Ok(meta.is_dir().then_some(sleigh_path))
}

fn resolve_sleigh_env_dirs(cwd: &Path) -> Result<Vec<SleighEnvBind>, CliError> {
    let mut out = Vec::new();
    for (env_key, guest) in [
        ("GONDELI_SLEIGH_DIR", "/sandbox/sleigh"),
        ("GONDELI_GHIDRA_SLA_DIR", "/sandbox/ghidra_sla"),
    ] {
        if let Some(host) = resolve_one_sleigh_env(cwd, env_key)? {
            out.push(SleighEnvBind {
                env_key,
                host,
                guest,
            });
        }
    }
    Ok(out)
}

/// Build the full `bwrap` command-line plan for `argv` without spawning any subprocess.
pub fn build_bwrap_plan(
    self_exe: &Path,
    argv: &[String],
    cmd: &CliCommand,
) -> Result<BwrapPlan, CliError> {
    let mut io = collect_sandbox_io(self_exe, argv, cmd, true)?;
    let sleigh_envs = match resolve_sleigh_env_dirs(&io.cwd) {
        Ok(dirs) => dirs,
        Err(err) => {
            cleanup_staging(&io.staged_out_file, &io.staged_out_dir);
            return Err(err);
        }
    };
    let mut bwrap_args: Vec<String> = [
        "--unshare-all",
        "--unshare-user",
        "--disable-userns",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/sandbox",
        "--dir",
        "/sandbox/in",
        "--chdir",
        "/sandbox",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    for sys_dir in [
        "/usr/bin",
        "/usr/lib",
        "/usr/lib64",
        "/lib",
        "/lib64",
        "/bin",
        "/etc/ld.so.cache",
    ] {
        bwrap_args.extend(["--ro-bind-try".into(), sys_dir.into(), sys_dir.into()]);
    }
    // Mask `/usr/local` as an empty read-only tmpfs so host toolchains/repos stay invisible.
    bwrap_args.extend(["--tmpfs", "/usr/local", "--remount-ro", "/usr/local"].map(String::from));
    bwrap_args.extend([
        "--ro-bind".into(),
        io.exe_canon.to_string_lossy().into_owned(),
        SANDBOX_SELF_BIN.into(),
        "--setenv".into(),
        OS_SANDBOX_ENV.into(),
        "1".into(),
    ]);
    for key in ["PATH", "TERM", "LANG", "LC_ALL", "TZ"] {
        if let Some(val) = std::env::var_os(key) {
            let sanitized = if key == "PATH" {
                "/usr/bin:/bin".to_string()
            } else {
                val.to_string_lossy().into_owned()
            };
            bwrap_args.extend(["--setenv".into(), key.into(), sanitized]);
        }
    }
    for entry in sleigh_envs {
        let reused_guest = io
            .binds
            .iter()
            .find(|b| {
                b.read_only
                    && b.host == entry.host
                    && matches!(b.guest.as_str(), "/sandbox/sleigh" | "/sandbox/ghidra_sla")
            })
            .map(|b| b.guest.clone());
        let guest = if let Some(existing) = reused_guest {
            existing
        } else {
            let host_s = entry.host.to_string_lossy().into_owned();
            bwrap_args.extend(["--ro-bind".into(), host_s, entry.guest.into()]);
            io.binds.push(SandboxBind {
                host: entry.host,
                guest: entry.guest.to_string(),
                read_only: true,
            });
            entry.guest.to_string()
        };
        bwrap_args.extend(["--setenv".into(), entry.env_key.into(), guest]);
    }
    for b in &io.binds {
        if matches!(b.guest.as_str(), "/sandbox/sleigh" | "/sandbox/ghidra_sla") {
            continue;
        }
        let flag = if b.read_only { "--ro-bind" } else { "--bind" };
        bwrap_args.extend([
            flag.into(),
            b.host.to_string_lossy().into_owned(),
            b.guest.clone(),
        ]);
    }
    bwrap_args.extend(["--".into(), SANDBOX_SELF_BIN.into()]);
    bwrap_args.extend(io.child_argv);

    Ok(BwrapPlan {
        bwrap_args,
        binds: io.binds,
        staged_out_file: io
            .staged_out_file
            .map(|sf| (sf.staging_dir, sf.staged_file, sf.final_dest)),
        staged_out_dir: io.staged_out_dir,
    })
}

fn resolve_abs(cwd: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    }
}

fn sanitize_basename(path: &Path, fallback: &str) -> String {
    let raw = path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty() && *s != "." && *s != "..")
        .unwrap_or(fallback);
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn bind_input_path(
    cwd: &Path,
    path: &Path,
    allow_dir: bool,
    remap_to_guest: bool,
    next_idx: &mut usize,
    binds: &mut Vec<SandboxBind>,
) -> Result<String, CliError> {
    if path.as_os_str().is_empty() {
        return Err(CliError::usage(
            "input path must not be empty in --secure-os mode",
        ));
    }
    let abs = strip_trailing_seps(&resolve_abs(cwd, path));
    reject_symlink_ancestors(&abs)?;
    let lmeta = fs::symlink_metadata(&abs)?;
    if lmeta.file_type().is_symlink() {
        return Err(CliError::runtime(format!(
            "sandbox violation: symlink input `{}` is forbidden in --secure-os mode",
            abs.display()
        )));
    }
    if allow_dir {
        if !lmeta.is_file() && !lmeta.is_dir() {
            return Err(CliError::runtime(format!(
                "sandbox violation: non-regular input `{}` is forbidden in --secure-os mode",
                abs.display()
            )));
        }
    } else {
        SandboxMode::Secure.check_regular_input(&abs)?;
    }
    let guest = if remap_to_guest {
        let idx = *next_idx;
        *next_idx += 1;
        let base = sanitize_basename(&abs, "input");
        format!("/sandbox/in/{idx}_{base}")
    } else {
        abs.to_string_lossy().into_owned()
    };
    binds.push(SandboxBind {
        host: abs,
        guest: guest.clone(),
        read_only: true,
    });
    Ok(guest)
}

fn bind_output_path(
    cwd: &Path,
    path: &Path,
    is_dir: bool,
    remap_to_guest: bool,
    binds: &mut Vec<SandboxBind>,
    staged_out_file: &mut Option<StagedOutFile>,
    staged_out_dir: &mut Option<StagedOutDir>,
) -> Result<String, CliError> {
    if path.as_os_str().is_empty() {
        return Err(CliError::usage(
            "output path must not be empty in --secure-os mode",
        ));
    }
    let abs = strip_trailing_seps(&resolve_abs(cwd, path));
    reject_symlink_if_exists(&abs)?;
    reject_symlink_ancestors(&abs)?;
    if staged_out_file.is_some() || staged_out_dir.is_some() {
        return Err(CliError::usage(
            "multiple --out flags are not supported in --secure-os mode",
        ));
    }
    let parent = abs
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("/tmp"));
    ensure_dir_no_symlink(parent)?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let staging_dir = parent.join(format!(
        ".gndli-os-stage-{}-{seq}-{nanos}",
        std::process::id()
    ));
    create_dir_private(&staging_dir)?;
    let dir_guest = if remap_to_guest {
        "/sandbox/out".to_string()
    } else {
        staging_dir.to_string_lossy().into_owned()
    };
    binds.push(SandboxBind {
        host: staging_dir.clone(),
        guest: dir_guest.clone(),
        read_only: false,
    });
    if is_dir {
        *staged_out_dir = Some(StagedOutDir {
            staging_dir,
            final_dir: abs,
        });
        return Ok(dir_guest);
    }
    let file_name = sanitize_basename(&abs, "output.bin");
    let staged_file = staging_dir.join(&file_name);
    let guest = if remap_to_guest {
        format!("/sandbox/out/{file_name}")
    } else {
        staged_file.to_string_lossy().into_owned()
    };
    *staged_out_file = Some(StagedOutFile {
        staging_dir,
        staged_file,
        final_dest: abs,
    });
    Ok(guest)
}

fn positional_input_count(cmd: &CliCommand) -> usize {
    match cmd {
        CliCommand::Query(q) if matches!(q.mode, crate::args::QueryMode::Fleet { .. }) => 0,
        CliCommand::Disasm(d) if d.hex.is_some() || d.stdin => 0,
        CliCommand::Spec(s) if s.action == crate::args::SpecAction::InstallBins => 0,
        CliCommand::Objdump(o) => o.binaries.len(),
        CliCommand::Info(_)
        | CliCommand::Load(_)
        | CliCommand::Disasm(_)
        | CliCommand::Ir(_)
        | CliCommand::Decompile(_)
        | CliCommand::Emu(_)
        | CliCommand::Query(_)
        | CliCommand::Verify(_)
        | CliCommand::Unpack(_)
        | CliCommand::Patch(_)
        | CliCommand::Fuzz(_)
        | CliCommand::Rehost(_)
        | CliCommand::DebugRca(_)
        | CliCommand::Spec(_)
        | CliCommand::World(
            WorldCommand::Run(_) | WorldCommand::Status(_) | WorldCommand::InspectSnapshot(_),
        ) => 1,
        CliCommand::Diff(_) => 2,
        CliCommand::Project(
            ProjectAction::Info(_)
            | ProjectAction::SourceMount { .. }
            | ProjectAction::SourceAudit { .. }
            | ProjectAction::Annotate(_)
            | ProjectAction::Check(_),
        ) => 1,
        CliCommand::Project(ProjectAction::Index(ix)) => match &ix.cmd {
            crate::args_vcs::IndexSubcmd::Build { .. } => 1,
            crate::args_vcs::IndexSubcmd::Query { .. } => 0,
        },
        CliCommand::Project(ProjectAction::Vcs(v)) => match &v.cmd {
            crate::args_vcs::VcsSubcmd::Status
            | crate::args_vcs::VcsSubcmd::Log { .. }
            | crate::args_vcs::VcsSubcmd::Conflicts
            | crate::args_vcs::VcsSubcmd::Recover
            | crate::args_vcs::VcsSubcmd::Undo => 1,
            _ => 0,
        },
        CliCommand::Project(
            ProjectAction::CheckDocs { .. }
            | ProjectAction::SourceList { .. }
            | ProjectAction::SourceUnmount { .. }
            | ProjectAction::Workspace(_),
        )
        | CliCommand::Help(_)
        | CliCommand::Version
        | CliCommand::Sys(_)
        | CliCommand::Asm(_)
        | CliCommand::Serve(_)
        | CliCommand::Mcp(_)
        | CliCommand::Collab(_)
        | CliCommand::Web(_)
        | CliCommand::World(WorldCommand::Serve(_)) => 0,
    }
}

const VALUE_FLAG_GROUPS: &[&[&str]] = &[
    &["--base", "--file", "--image", "--wasm", "--binary"],
    &["--from-snapshot", "--symbex-snapshot", "--save-snapshot"],
    &["--load-snapshot", "--sleigh-dir", "--cache", "--cache-dir"],
    &["--lift-cache-dir", "--root", "--project", "-C"],
    &["--project-name", "--name", "--email", "--message", "-m"],
    &["--rev", "--onto", "--from", "--into", "--conflict"],
    &["--choose", "--remote", "--bookmark", "--index", "--custom"],
    &["--code-addr", "--code-name", "--symbols", "--xrefs-to"],
    &["--xrefs-from", "--limit", "-n", "--static-dir", "--out"],
    &["-o", "--arch", "--wal", "--func", "--count", "--format"],
    &["--prefix", "--entry", "--max-insns", "--gdb", "--quanta"],
    &["--expr", "--symbex-target", "--target-addr", "--rungs"],
    &["--symbolic-reg", "--mode", "--at", "--hex", "--asm"],
    &["--min-len", "--bps-out", "--addr", "--stop-at"],
    &["--input-at", "--input-max-len", "--input-len-reg"],
    &["--max-iters", "--seed", "--engine", "--run-until"],
    &["--power-schedule", "--corpus-dir", "--crashes-dir"],
    &["--timeout-ms", "--seed-hex", "--token-hex", "--max-bytes"],
    &["--profile", "--tools", "--bind", "--max-clients", "--id"],
    &["--role", "--license", "--exclude-source-role"],
    &["--exclude-role", "--drcov", "--sanitize", "--alloc-mode"],
    &["--r8-mapping", "--supply-chain", "--fleet", "--path"],
    &["--board", "--load-addr", "--uart-base", "--max-rounds"],
    &["--steps-per-round", "--target-output", "--profile-format"],
    &["--probe", "--crash-addr", "--start-address"],
    &["--stop-address", "--text", "--key", "--target"],
    &["--registry", "--tap-socket", "--attack", "--lua-script"],
    &["--lua-fuel", "--token", "--allow-origin", "--max-payload"],
    &["--rate-limit-per-sec", "-M", "--fuzz-config-out"],
    &["--plugin", "--type-archive", "--workbench-ws", "--display"],
    &["--isa-dir", "--isa-cache-dir", "--kernels-dir"],
    &["--patch-mode", "--static-stdlib-mode", "--candidate"],
    &["--cand-span", "--ips-out", "--expected-blake3", "--nop-len"],
    &["--fat-slice", "--apply", "--inject", "--payload-file"],
    &["--perms", "--detour", "--path-remap", "--dest", "--env"],
    &["--taint-reg", "--taint-sink-reg", "--cand-func"],
    &["--lua-path", "--kernel", "--initrd", "--dtb", "--cmdline"],
    &["--smp", "--exec-mode", "--alloc-fn", "--scan-pattern"],
    &["--syntax", "--section", "-j", "--disassembler-options"],
    &["--target", "-b", "--architecture", "--adjust-vma"],
    &["--tier-a", "--layouts", "--jni", "--compile-commands"],
    &["--scope", "--align", "--label"],
    &["--fid-db", "--f4-orig", "--f4-cand", "--transform"],
    &["--cpg-slice", "--dir", "--direction", "--max-hops"],
    &["--max-nodes", "--max-edges", "--f3-input"],
    &["--f4-checkpoint", "--oracle-bin", "--qemu"],
    &["--oracle-case", "--prune-older-than"],
    &["--oracle-timeout-ms"],
];

pub(crate) fn flag_takes_value(flag: &str) -> bool {
    VALUE_FLAG_GROUPS.iter().any(|group| group.contains(&flag))
}

pub(crate) fn flag_takes_value_for(subcmd: Option<&str>, flag: &str) -> bool {
    if subcmd == Some("objdump") {
        // `-C` is boolean `--demangle` on `objdump`, whereas it takes a directory on `project vcs`.
        if flag == "-C" {
            return false;
        }
        // GNU short-flag clusters (e.g. `-dM intel`, `-dj .text`, `-db binary`, `-dm x86_64`)
        // consume the following argv token iff a value-taking short flag appears as the LAST char.
        if flag.starts_with('-') && !flag.starts_with("--") && flag.len() > 2 && !flag.contains('=')
        {
            let mut chars = flag[1..].chars().peekable();
            while let Some(ch) = chars.next() {
                if matches!(ch, 'j' | 'M' | 'b' | 'm') {
                    return chars.peek().is_none();
                }
            }
            return false;
        }
    }
    flag_takes_value(flag)
}

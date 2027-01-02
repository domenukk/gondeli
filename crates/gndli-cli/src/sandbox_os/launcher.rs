// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure-Rust `gndli-sandbox-launch` (Landlock + seccomp-BPF) fallback backend for `--secure-os`.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::args::CliCommand;
use crate::error::CliError;

use super::{
    SandboxBind, StagedOutDir, StagedOutFile, StagedOutputs, cleanup_staging, collect_sandbox_io,
    is_executable_non_symlink, require_backend_bin, resolve_sleigh_env_dirs, spawn_captured,
    spawn_inherit,
};

/// Install a post-`execve` seccomp-BPF filter blocking `execve`/`execveat`, `PROT_WRITE|PROT_EXEC`
/// (`no_rwx`), high-risk kernel syscalls, and (when `no_net` is `true`) socket/network syscalls,
/// without replacing or adding a Landlock filesystem ruleset.
///
/// Fails closed on supported Linux architectures (`x86_64`, `aarch64`, `riscv64`, `arm`, `x86`)
/// if `PR_SET_NO_NEW_PRIVS` or `seccomp` installation fails, and fails closed on other Linux
/// architectures so `--secure` never silently runs without post-exec seccomp enforcement on
/// Linux. On non-Linux targets this is a no-op (note `--secure-os` already fails closed on
/// non-Linux).
pub fn install_post_exec_seccomp(no_net: bool) -> Result<(), CliError> {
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
        let cfg = gndli_sandbox_launch::SeccompConfig {
            no_net,
            no_rwx: true,
            no_exec: true,
            no_new_exec: true,
            deny_errno: gndli_sandbox_launch::seccomp::ERRNO_EPERM,
        };
        let _applied = gndli_sandbox_launch::apply_seccomp_only(&cfg, true).map_err(|err| {
            CliError::runtime(format!(
                "sandbox violation: failed to install post-exec seccomp filter (no_exec): {err}"
            ))
        })?;
        Ok(())
    }
    #[cfg(all(
        target_os = "linux",
        not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "arm",
            target_arch = "x86"
        ))
    ))]
    {
        let _unused = no_net;
        Err(CliError::runtime(
            "sandbox violation: post-exec seccomp filter is unsupported on this Linux architecture",
        ))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _unused = no_net;
        Ok(())
    }
}

/// Executable name of the pure-Rust OS sandbox launcher (`gndli-sandbox-launch`).
#[cfg(windows)]
pub const SANDBOX_LAUNCHER_BIN: &str = "gndli-sandbox-launch.exe";

/// Executable name of the pure-Rust OS sandbox launcher (`gndli-sandbox-launch`).
#[cfg(not(windows))]
pub const SANDBOX_LAUNCHER_BIN: &str = "gndli-sandbox-launch";

/// Selected OS-enforced sandbox backend for `--secure-os`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OsSandboxBackend {
    /// Linux `bubblewrap` namespace sandbox (preferred when installed).
    Bwrap(PathBuf),
    /// Pure-Rust `gndli-sandbox-launch` Landlock + seccomp-BPF launcher (fallback).
    Launcher(PathBuf),
}

/// Locate the `gndli-sandbox-launch` binary (sibling of `self_exe` first, then absolute `PATH`
/// entries; never relative CWD and never a symbolic link).
#[must_use]
pub fn find_sandbox_launcher(self_exe: &Path) -> Option<PathBuf> {
    let exe_resolved = fs::canonicalize(self_exe).unwrap_or_else(|_err| self_exe.to_path_buf());
    if let Some(dir) = exe_resolved.parent()
        && dir.is_absolute()
    {
        let sibling = dir.join(SANDBOX_LAUNCHER_BIN);
        if is_executable_non_symlink(&sibling) {
            return Some(sibling);
        }
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        if !dir.is_absolute() {
            continue;
        }
        let cand = dir.join(SANDBOX_LAUNCHER_BIN);
        if is_executable_non_symlink(&cand) {
            return Some(cand);
        }
    }
    None
}

/// Select the `--secure-os` backend, preferring `bwrap` and falling back to
/// `gndli-sandbox-launch`, or failing closed if neither is available.
pub fn select_os_sandbox_backend(
    bwrap: Option<PathBuf>,
    launcher: Option<PathBuf>,
) -> Result<OsSandboxBackend, CliError> {
    if let Some(path) = bwrap {
        return Ok(OsSandboxBackend::Bwrap(path));
    }
    if let Some(path) = launcher {
        return Ok(OsSandboxBackend::Launcher(path));
    }
    Err(CliError::runtime(
        "OS sandbox (--secure-os) failed: neither `bwrap` nor `gndli-sandbox-launch` was found; refusing to run without OS-enforced isolation",
    ))
}

/// Planned `gndli-sandbox-launch` specification (purely inspectable for tests).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LauncherPlan {
    /// Complete argument vector passed to `gndli-sandbox-launch` (excluding `argv[0]`).
    pub launcher_args: Vec<String>,
    /// Explicit input/output path rules included in `launcher_args`.
    pub binds: Vec<SandboxBind>,
    /// Optional staged single `--out` file committed on exit `0`.
    pub staged_out_file: Option<StagedOutFile>,
    /// Optional staged `--out` directory committed on exit `0`.
    pub staged_out_dir: Option<StagedOutDir>,
}

/// Execute `argv` inside an explicit `gndli-sandbox-launch` binary, inheriting stdio streams.
pub fn run_in_launcher_inherit(
    launcher_bin: &Path,
    self_exe: &Path,
    argv: &[String],
    cmd: &CliCommand,
) -> Result<i32, CliError> {
    require_backend_bin(launcher_bin, SANDBOX_LAUNCHER_BIN, true)?;
    let plan = build_launcher_plan(self_exe, argv, cmd)?;
    let staged = StagedOutputs {
        file: plan.staged_out_file,
        dir: plan.staged_out_dir,
    };
    spawn_inherit(
        launcher_bin,
        SANDBOX_LAUNCHER_BIN,
        &plan.launcher_args,
        staged,
    )
}

/// Execute `argv` inside an explicit `gndli-sandbox-launch` binary, capturing stdout/stderr.
pub fn run_in_launcher_captured<W: Write, E: Write>(
    launcher_bin: &Path,
    self_exe: &Path,
    argv: &[String],
    cmd: &CliCommand,
    out: &mut W,
    err: &mut E,
) -> Result<i32, CliError> {
    require_backend_bin(launcher_bin, SANDBOX_LAUNCHER_BIN, true)?;
    let plan = build_launcher_plan(self_exe, argv, cmd)?;
    let staged = StagedOutputs {
        file: plan.staged_out_file,
        dir: plan.staged_out_dir,
    };
    spawn_captured(
        launcher_bin,
        SANDBOX_LAUNCHER_BIN,
        &plan.launcher_args,
        staged,
        out,
        err,
    )
}

/// Build the full `gndli-sandbox-launch` command-line plan for `argv` without spawning a child.
pub fn build_launcher_plan(
    self_exe: &Path,
    argv: &[String],
    cmd: &CliCommand,
) -> Result<LauncherPlan, CliError> {
    let mut io = collect_sandbox_io(self_exe, argv, cmd, false)?;
    let sleigh_envs = match resolve_sleigh_env_dirs(&io.cwd) {
        Ok(dirs) => dirs,
        Err(err) => {
            cleanup_staging(&io.staged_out_file, &io.staged_out_dir);
            return Err(err);
        }
    };
    let mut launcher_args: Vec<String> = vec!["--no-net".into(), "--no-rwx".into()];
    #[cfg(target_os = "linux")]
    launcher_args.push("--require-landlock".into());
    #[cfg(unix)]
    launcher_args.extend(["--chdir".into(), "/".into()]);

    // Apply OS-level resource bounds for untrusted execution subcommands (`run` / `sys`).
    if let Some((as_mb, cpu_secs, nofile)) = os_rlimits_for_command(cmd) {
        launcher_args.extend([
            "--max-as-mb".into(),
            as_mb.to_string(),
            "--max-cpu-secs".into(),
            cpu_secs.to_string(),
            "--max-nofile".into(),
            nofile.to_string(),
        ]);
    }

    // Canonicalize only the fixed system library paths (handles merged-usr `/lib -> usr/lib`
    // symlinks) while keeping user-supplied paths strictly un-canonicalized and symlink-rejected.
    #[cfg(target_os = "linux")]
    {
        let mut sys_ro = BTreeSet::new();
        for cand in [
            "/usr/lib",
            "/usr/lib64",
            "/lib",
            "/lib64",
            "/etc/ld.so.cache",
        ] {
            if let Ok(canon) = fs::canonicalize(cand) {
                sys_ro.insert(canon);
            }
        }
        for dir in sys_ro {
            launcher_args.extend(["--ro".into(), dir.to_string_lossy().into_owned()]);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _sys_ro_unused = BTreeSet::<PathBuf>::new();
    let exe_str = io.exe_canon.to_string_lossy().into_owned();
    launcher_args.extend(["--ro".into(), exe_str.clone()]);

    for entry in sleigh_envs {
        let host_s = entry.host.to_string_lossy().into_owned();
        launcher_args.extend(["--setenv".into(), format!("{}={host_s}", entry.env_key)]);
        if !io.binds.iter().any(|b| b.read_only && b.host == entry.host) {
            io.binds.push(SandboxBind {
                host: entry.host,
                guest: host_s,
                read_only: true,
            });
        }
    }
    for b in &io.binds {
        let flag = if b.read_only { "--ro" } else { "--rw" };
        launcher_args.extend([flag.into(), b.host.to_string_lossy().into_owned()]);
    }
    launcher_args.extend(["--".into(), exe_str]);
    launcher_args.extend(io.child_argv);

    Ok(LauncherPlan {
        launcher_args,
        binds: io.binds,
        staged_out_file: io.staged_out_file,
        staged_out_dir: io.staged_out_dir,
    })
}

fn os_rlimits_for_command(cmd: &CliCommand) -> Option<(u64, u64, u64)> {
    match cmd {
        CliCommand::Run(r) => {
            let guest_ram_mb = r.max_ram_mb.unwrap_or(256);
            let as_mb = guest_ram_mb.saturating_add(2_048);
            let timeout_ms = r.timeout_ms.unwrap_or(30_000);
            let cpu_secs = (timeout_ms / 1_000).saturating_add(15).clamp(15, 600);
            let nofile = r.max_fds.map_or(256u64, |fds| {
                (fds as u64).saturating_add(128).clamp(128, 1024)
            });
            Some((as_mb, cpu_secs, nofile))
        }
        CliCommand::Sys(s) => {
            let guest_ram_mb = s
                .max_ram_mb
                .unwrap_or(gndli_agent::DEFAULT_SECURE_SYS_MAX_RAM_MB);
            let as_mb = guest_ram_mb.saturating_add(2_048);
            let timeout_ms = s
                .timeout_ms
                .unwrap_or(gndli_agent::DEFAULT_SECURE_SYS_TIMEOUT_MS);
            let cpu_secs = (timeout_ms / 1_000).saturating_add(15).clamp(15, 600);
            Some((as_mb, cpu_secs, 256))
        }
        _ => None,
    }
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Canonical Safe Mode (`--secure` / `--secure-os`) policy enforcement and resource-cap
//! resolution for `gndli run`.

#![forbid(unsafe_code)]

use crate::commands_run::parse::{RunArgs, RunNetMode};
use crate::commands_v2::check_lua_cli_allowed;
use crate::error::CliError;

/// Default instruction step cap applied to `gndli run` under `--secure` (`50_000_000`).
pub const DEFAULT_SAFE_RUN_MAX_STEPS: u64 = 50_000_000;

/// Default wall-clock timeout in milliseconds applied to `gndli run` under `--secure` (`30s`).
pub const DEFAULT_SAFE_RUN_TIMEOUT_MS: u64 = 30_000;

/// Default guest RAM ceiling in MiB applied to `gndli run` under `--secure` (`256 MiB`).
pub const DEFAULT_SAFE_RUN_MAX_RAM_MB: u64 = 256;

/// Hard guest RAM ceiling in MiB enforced in `--secure` mode (`512 MiB`).
pub const HARD_SAFE_RUN_MAX_RAM_MB: u64 = 512;

/// Default in-memory CoW VFS ceiling in MiB applied to `gndli run` under `--secure` (`64 MiB`).
pub const DEFAULT_SAFE_RUN_MAX_VFS_MB: u64 = 64;

/// Hard in-memory CoW VFS ceiling in MiB enforced in `--secure` mode (`256 MiB`).
pub const HARD_SAFE_RUN_MAX_VFS_MB: u64 = 256;

/// Default open guest FD ceiling applied to `gndli run` under `--secure` (`128`).
pub const DEFAULT_SAFE_RUN_MAX_FDS: usize = 128;

/// Default guest process/thread ceiling applied to `gndli run` under `--secure` (`16`).
pub const DEFAULT_SAFE_RUN_MAX_PROCS: usize = 16;

/// Default captured guest stdout/stderr byte ceiling applied to `gndli run` under `--secure`
/// (`16 MiB`).
pub const DEFAULT_SAFE_RUN_MAX_OUTPUT_BYTES: usize = 16 * 1024 * 1024;

/// Hard instruction step ceiling enforced in `--secure` mode (`500_000_000`).
pub const HARD_SAFE_RUN_MAX_STEPS: u64 = 500_000_000;

/// Hard wall-clock timeout ceiling in milliseconds enforced in `--secure` mode (`300s`).
pub const HARD_SAFE_RUN_TIMEOUT_MS: u64 = 300_000;

/// Hard open guest FD ceiling enforced in `--secure` mode (`512`).
pub const HARD_SAFE_RUN_MAX_FDS: usize = 512;

/// Hard guest process/thread ceiling enforced in `--secure` mode (`64`).
pub const HARD_SAFE_RUN_MAX_PROCS: usize = 64;

/// Hard captured guest stdout/stderr byte ceiling enforced in `--secure` mode (`64 MiB`).
pub const HARD_SAFE_RUN_MAX_OUTPUT_BYTES: usize = 64 * 1024 * 1024;

const BYTES_PER_MIB: u64 = 1024 * 1024;

/// Resolved execution limits and confinement settings for one `gndli run` invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedRunLimits {
    pub(crate) max_steps: u64,
    pub(crate) timeout_ms: Option<u64>,
    pub(crate) max_ram_bytes: Option<u64>,
    pub(crate) max_vfs_bytes: usize,
    pub(crate) max_fds: usize,
    pub(crate) max_procs: usize,
    pub(crate) max_output_bytes: usize,
    pub(crate) deterministic: bool,
    pub(crate) clear_env: bool,
}

/// Validate fail-closed `--secure` invariants for `gndli run` before any binary or rootfs I/O.
pub(crate) fn validate_run_safe_policy(args: &RunArgs) -> Result<(), CliError> {
    if args.jit {
        args.sandbox.check_jit()?;
    }
    args.obs.check_sandbox(args.sandbox)?;
    if let Some(label) = args.obs.lua_label() {
        check_lua_cli_allowed(&label, args.obs.lua_dir.is_some(), args.sandbox)?;
    }
    if args.sandbox.is_secure() {
        if args.host_fs || args.sysroot.is_some() || args.rw_sysroot.is_some() {
            return Err(CliError::runtime(
                "sandbox violation: host filesystem sysroot access (--host-fs/--sysroot/--rw-sysroot) is forbidden in --secure mode; use --rootfs <tar> for an isolated in-memory CoW VFS",
            ));
        }
        if !args.net_mode.is_safe_mode_allowed() {
            return Err(CliError::runtime(format!(
                "sandbox violation: host networking (--net {}) is forbidden in --secure mode; use --net none or --net mock",
                args.net_mode.as_str()
            )));
        }
        if let Some(steps) = args.max_steps
            && steps > HARD_SAFE_RUN_MAX_STEPS
        {
            return Err(CliError::runtime(format!(
                "sandbox violation: --max-steps {steps} exceeds --secure ceiling of {HARD_SAFE_RUN_MAX_STEPS}"
            )));
        }
        if let Some(ms) = args.timeout_ms
            && ms > HARD_SAFE_RUN_TIMEOUT_MS
        {
            return Err(CliError::runtime(format!(
                "sandbox violation: --timeout-ms {ms} exceeds --secure ceiling of {HARD_SAFE_RUN_TIMEOUT_MS} ms"
            )));
        }
        if let Some(ram_mb) = args.max_ram_mb
            && ram_mb > HARD_SAFE_RUN_MAX_RAM_MB
        {
            return Err(CliError::runtime(format!(
                "sandbox violation: --max-ram-mb {ram_mb} exceeds --secure ceiling of {HARD_SAFE_RUN_MAX_RAM_MB} MiB"
            )));
        }
        if let Some(vfs_mb) = args.max_vfs_mb
            && vfs_mb > HARD_SAFE_RUN_MAX_VFS_MB
        {
            return Err(CliError::runtime(format!(
                "sandbox violation: --max-vfs-mb {vfs_mb} exceeds --secure ceiling of {HARD_SAFE_RUN_MAX_VFS_MB} MiB"
            )));
        }
        if let Some(fds) = args.max_fds
            && fds > HARD_SAFE_RUN_MAX_FDS
        {
            return Err(CliError::runtime(format!(
                "sandbox violation: --max-fds {fds} exceeds --secure ceiling of {HARD_SAFE_RUN_MAX_FDS}"
            )));
        }
        if let Some(procs) = args.max_procs
            && procs > HARD_SAFE_RUN_MAX_PROCS
        {
            return Err(CliError::runtime(format!(
                "sandbox violation: --max-procs {procs} exceeds --secure ceiling of {HARD_SAFE_RUN_MAX_PROCS}"
            )));
        }
        if let Some(out_b) = args.max_output_bytes
            && out_b > HARD_SAFE_RUN_MAX_OUTPUT_BYTES
        {
            return Err(CliError::runtime(format!(
                "sandbox violation: --max-output-bytes {out_b} exceeds --secure ceiling of {HARD_SAFE_RUN_MAX_OUTPUT_BYTES} bytes"
            )));
        }
    }
    if args.net_mode == RunNetMode::Host && args.sandbox.is_secure() {
        return Err(CliError::runtime(
            "sandbox violation: --net host is forbidden in --secure mode",
        ));
    }
    Ok(())
}

/// Resolve concrete execution budgets for `args`, applying hard defaults under `--secure`.
#[must_use]
pub(crate) fn resolve_run_limits(args: &RunArgs) -> ResolvedRunLimits {
    if args.sandbox.is_secure() {
        let step_budget = match args.max_steps {
            Some(s) => s.min(args.max_insns),
            None => DEFAULT_SAFE_RUN_MAX_STEPS.min(args.max_insns),
        };
        let ram_mb = args
            .max_ram_mb
            .unwrap_or(DEFAULT_SAFE_RUN_MAX_RAM_MB)
            .min(HARD_SAFE_RUN_MAX_RAM_MB);
        let vfs_mb = args
            .max_vfs_mb
            .unwrap_or(DEFAULT_SAFE_RUN_MAX_VFS_MB)
            .min(HARD_SAFE_RUN_MAX_VFS_MB);
        ResolvedRunLimits {
            max_steps: step_budget,
            timeout_ms: Some(args.timeout_ms.unwrap_or(DEFAULT_SAFE_RUN_TIMEOUT_MS)),
            max_ram_bytes: Some(ram_mb.saturating_mul(BYTES_PER_MIB)),
            max_vfs_bytes: (vfs_mb.saturating_mul(BYTES_PER_MIB)) as usize,
            max_fds: args.max_fds.unwrap_or(DEFAULT_SAFE_RUN_MAX_FDS),
            max_procs: args.max_procs.unwrap_or(DEFAULT_SAFE_RUN_MAX_PROCS),
            max_output_bytes: args
                .max_output_bytes
                .unwrap_or(DEFAULT_SAFE_RUN_MAX_OUTPUT_BYTES),
            deterministic: true,
            clear_env: true,
        }
    } else {
        let step_budget = args.max_steps.unwrap_or(args.max_insns);
        let vfs_mb = args.max_vfs_mb.unwrap_or(256);
        ResolvedRunLimits {
            max_steps: step_budget,
            timeout_ms: args.timeout_ms,
            max_ram_bytes: args.max_ram_mb.map(|mb| mb.saturating_mul(BYTES_PER_MIB)),
            max_vfs_bytes: (vfs_mb.saturating_mul(BYTES_PER_MIB)) as usize,
            max_fds: args.max_fds.unwrap_or(256),
            max_procs: args.max_procs.unwrap_or(64),
            max_output_bytes: args.max_output_bytes.unwrap_or(64 * 1024 * 1024),
            deterministic: args.deterministic,
            clear_env: args.clear_env,
        }
    }
}

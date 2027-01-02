// SPDX-License-Identifier: MIT OR Apache-2.0
//! Argument parser and option types for `gndli run` (`gndli-run`).

#![forbid(unsafe_code)]

use std::path::PathBuf;

use gndli_agent::SandboxMode;
use gndli_agent::sandbox::parse_strict_bool;

use crate::args::{
    CliCommand, parse_u64, parse_usize, reject_extra, split_flag, take_positional, take_val,
};
use crate::args_sub::GlobalPolicy;
use crate::error::CliError;
use crate::obs::{EmuObservabilityFlags, SanitizeMode, try_parse_obs_flag};

/// Default instruction budget for `gndli run` (large enough for dynamic glibc `ld.so` startup).
pub const DEFAULT_RUN_MAX_INSNS: u64 = 100_000_000;

/// Usage string for `gndli run` / `gndli-run`.
pub(crate) const RUN_USAGE: &str = concat!(
    "Usage: gndli run <binary> [--os auto|linux|windows|macos] [--rootfs TAR|TAR.GZ]\n",
    "         [--net none|mock|host] [--sysroot DIR | --rw-sysroot DIR] [--host-fs[=BOOL]]\n",
    "         [--env KEY=VAL]... [--clear-env[=BOOL]] [--deterministic[=BOOL]] [--jit[=BOOL]]\n",
    "         [--max-steps N] [--max-insns N] [--timeout-ms MS] [--max-ram-mb MB]\n",
    "         [--max-vfs-mb MB] [--max-fds N] [--max-procs N] [--max-output-bytes N]\n",
    "         [--lua FILE | --lua-script FILE|INLINE] [--lua-fuel N] [--lua-memfs]\n",
    "         [--asan] [--sanitize MODE[,MODE...]] [--taint] [--trace] [--dump-syscalls]\n",
    "         [--strace[=raw|decode|summary]] [--trace-blocks] [--dump-blocks] [--drcov PATH]\n",
    "         [--jit-stats] [--jit-debug] [--ubsan-align] [--ubsan-trap]\n",
    "         [--sleigh-dir DIR] [--cache DIR] [--secure] [--secure-os] [--json]\n",
    "         [-- <guest-args>...]\n",
    "  --os TARGET            User-mode ABI selector: auto (default), linux, windows, macos\n",
    "  --rootfs TAR           Mount an OCI/rootfs .tar/.tar.gz in a bounded in-memory CoW VFS\n",
    "                         (allowed under --secure and --secure-os; zero host writes)\n",
    "  --net MODE             Guest network policy: none (default), mock (in-memory, safe-mode\n",
    "                         allowed), or host (explicit opt-in; denied under --secure/--secure-os)\n",
    "  --sysroot DIR          Confined read-only host sysroot (requires --host-fs; denied in --secure)\n",
    "  --rw-sysroot DIR       Confined read-write host sysroot (requires --host-fs; denied in --secure)\n",
    "  --host-fs              Explicit opt-in for host sysroot access (fails closed under --secure)\n",
    "  --env KEY=VAL          Pass a guest environment variable (repeatable)\n",
    "  --clear-env            Scrub host environment variables (forced ON under --secure)\n",
    "  --deterministic        Deterministic guest clock, RNG, PIDs, and scheduling\n",
    "  --max-steps N          Maximum guest instruction step budget (default 50M under --secure)\n",
    "  --max-insns N          Legacy instruction budget cap (default 100000000)\n",
    "  --timeout-ms MS        Wall-clock execution timeout in ms (default 30000 under --secure)\n",
    "  --max-ram-mb MB        Guest RAM ceiling in MiB (default 256 under --secure)\n",
    "  --max-vfs-mb MB        In-memory CoW VFS ceiling in MiB (default 64 under --secure)\n",
    "  --max-fds N            Maximum open guest file descriptors (default 128 under --secure)\n",
    "  --max-procs N          Maximum guest processes/threads (default 16 under --secure)\n",
    "  --max-output-bytes N   Maximum captured stdout/stderr bytes (default 16 MiB under --secure)\n",
    "  --lua FILE             Attach a sandboxed Lua 5.4 hook script file (safe-mode allowed)\n",
    "  --lua-script SRC       Attach a sandboxed Lua 5.4 hook file or inline script\n",
    "  --lua-memfs            Enable isolated in-memory Lua VFS (safe-mode allowed)\n",
    "  --asan                 Enable AddressSanitizer-lite heap checks (alias for --sanitize asan)\n",
    "  --sanitize LIST        Comma-separated sanitizers: asan,msan,mte,scs,tsan,ubsan\n",
    "  --taint                Enable Tier-0 taint propagation tracking\n",
    "  --trace                Record executed basic-block ranges (alias for --trace-blocks)\n",
    "  --dump-syscalls        Record and emit structured Linux syscall trace entries\n",
    "  --strace[=MODE]        Record syscall/API trace entries to stderr/JSON (raw|decode|summary)\n",
    "  --jit                  Execute via W^X Tier-1/2 JIT (denied under --secure)\n",
);

/// Target OS ABI selector for `gndli run`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RunTargetOs {
    /// Auto-detect ELF -> Linux, PE -> Windows, Mach-O -> macOS.
    #[default]
    Auto,
    /// Force Linux ELF `LinuxUserEnv`.
    Linux,
    /// Force Windows PE `Win32UserEnv`.
    Windows,
    /// Force macOS Mach-O `DarwinUserEnv`.
    MacOs,
}

impl RunTargetOs {
    fn parse(raw: &str) -> Result<Self, CliError> {
        match raw.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "linux" | "elf" => Ok(Self::Linux),
            "windows" | "win32" | "pe" => Ok(Self::Windows),
            "macos" | "darwin" | "macho" => Ok(Self::MacOs),
            other => Err(CliError::usage(format!(
                "invalid --os `{other}` (expected auto, linux, windows, or macos)"
            ))),
        }
    }
}

/// Guest networking policy selector for `gndli run --net`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RunNetMode {
    /// All outbound/inbound host networking disabled (default; safe-mode allowed).
    #[default]
    None,
    /// Pure in-memory deterministic mock network fabric hookable via Lua `on_mock_net`
    /// (zero host sockets; safe-mode allowed).
    Mock,
    /// Host socket passthrough (explicit opt-in; strictly denied under `--secure`/`--secure-os`).
    Host,
}

impl RunNetMode {
    /// Parse a `--net` mode string (`none`, `mock`, or `host`).
    pub fn parse(raw: &str) -> Result<Self, CliError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "mock" => Ok(Self::Mock),
            "host" => Ok(Self::Host),
            other => Err(CliError::usage(format!(
                "invalid --net `{other}` (expected none, mock, or host)"
            ))),
        }
    }

    /// Return the canonical lowercase mode name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Mock => "mock",
            Self::Host => "host",
        }
    }

    /// Return `true` when this network mode is permitted in `--secure` / `--secure-os` safe mode.
    #[must_use]
    pub const fn is_safe_mode_allowed(self) -> bool {
        matches!(self, Self::None | Self::Mock)
    }
}

/// Parsed options for `gndli run`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunArgs {
    /// Path to the guest executable (host path or in-`--rootfs` guest path).
    pub binary: PathBuf,
    /// Target user-mode ABI selector (`--os`, default `Auto`).
    pub target_os: RunTargetOs,
    /// Guest `argv[1..]` arguments supplied after `--`.
    pub argv: Vec<String>,
    /// Guest `KEY=VAL` environment entries supplied via repeatable `--env`.
    pub env: Vec<String>,
    /// Scrub host environment variables (`--clear-env`; forced ON under `--secure`).
    pub clear_env: bool,
    /// Optional OCI/rootfs `.tar` or `.tar.gz` mounted into bounded in-memory CoW VFS (`--rootfs`).
    pub rootfs: Option<PathBuf>,
    /// Guest networking policy (`--net none|mock|host`, default `none`).
    pub net_mode: RunNetMode,
    /// Optional confined read-only host sysroot directory (`--sysroot`).
    pub sysroot: Option<PathBuf>,
    /// Optional confined read-write host sysroot directory (`--rw-sysroot`).
    pub rw_sysroot: Option<PathBuf>,
    /// Explicit opt-in permitting host sysroot access (`--host-fs`; denied under `--secure`).
    pub host_fs: bool,
    /// Execute via Tier-1/2 JIT (`JitEngine`) when no code-injector sanitizer/Lua hook is active.
    pub jit: bool,
    /// Ordered unique list of dynamic sanitizers (`--sanitize` / `--asan`; mirrored from `obs.sanitize_modes`).
    pub sanitize_modes: Vec<SanitizeMode>,
    /// Shared observability and Lua scripting flags (unsupported combinations fail closed).
    pub obs: EmuObservabilityFlags,
    /// Legacy instruction budget (`--max-insns`, default [`DEFAULT_RUN_MAX_INSNS`]).
    pub max_insns: u64,
    /// Explicit step budget (`--max-steps`; defaults to `50_000_000` under `--secure`).
    pub max_steps: Option<u64>,
    /// Optional wall-clock execution timeout in milliseconds (`--timeout-ms`).
    pub timeout_ms: Option<u64>,
    /// Optional guest RAM cap in MiB (`--max-ram-mb`).
    pub max_ram_mb: Option<u64>,
    /// Optional in-memory CoW VFS cap in MiB (`--max-vfs-mb`).
    pub max_vfs_mb: Option<u64>,
    /// Optional maximum open guest file descriptors (`--max-fds`).
    pub max_fds: Option<usize>,
    /// Optional maximum guest processes/threads (`--max-procs`).
    pub max_procs: Option<usize>,
    /// Optional maximum captured guest stdout/stderr bytes (`--max-output-bytes`).
    pub max_output_bytes: Option<usize>,
    /// Enable deterministic clock/RNG/PIDs (`--deterministic`; forced ON under `--secure`).
    pub deterministic: bool,
    /// Record and emit structured Linux syscall trace entries (`--dump-syscalls`).
    pub dump_syscalls: bool,
    /// Optional SLEIGH processor directory override.
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory.
    pub cache: Option<PathBuf>,
    /// Emit structured JSON summary instead of raw guest stdout/stderr streams.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

fn parse_positive_u64(raw: &str, flag: &str) -> Result<u64, CliError> {
    let val = parse_u64(raw, flag)?;
    if val == 0 {
        return Err(CliError::usage(format!("{flag} must be > 0")));
    }
    Ok(val)
}

fn parse_positive_usize(raw: &str, flag: &str) -> Result<usize, CliError> {
    let val = parse_usize(raw, flag)?;
    if val == 0 {
        return Err(CliError::usage(format!("{flag} must be > 0")));
    }
    Ok(val)
}

/// Parse `gndli run <binary> [FLAGS...] [-- <guest-args>...]`.
pub(crate) fn parse_run(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut target_os = RunTargetOs::Auto;
    let mut rootfs: Option<PathBuf> = None;
    let mut net_mode = RunNetMode::None;
    let mut sysroot: Option<PathBuf> = None;
    let mut rw_sysroot: Option<PathBuf> = None;
    let mut host_fs = false;
    let mut env = Vec::new();
    let mut clear_env = false;
    let mut jit = false;
    let mut obs = EmuObservabilityFlags::default();
    let mut max_insns = DEFAULT_RUN_MAX_INSNS;
    let mut max_steps = None;
    let mut timeout_ms = None;
    let mut max_ram_mb = None;
    let mut max_vfs_mb = None;
    let mut max_fds = None;
    let mut max_procs = None;
    let mut max_output_bytes = None;
    let mut deterministic = false;
    let mut dump_syscalls = false;
    let mut sleigh_dir = None;
    let mut cache = None;
    let mut pos = Vec::new();
    let mut after_dash = Vec::new();
    let mut literal = false;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if !literal && arg == "--" {
            literal = true;
            continue;
        }
        if literal {
            after_dash.push(arg.clone());
            continue;
        }
        if arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--os" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    target_os = RunTargetOs::parse(&raw)?;
                }
                "--rootfs" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    if raw.trim().is_empty() {
                        return Err(CliError::usage(
                            "--rootfs requires a non-empty archive path",
                        ));
                    }
                    rootfs = Some(PathBuf::from(raw));
                }
                "--net" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    net_mode = RunNetMode::parse(&raw)?;
                }
                "--sysroot" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    if raw.is_empty() {
                        return Err(CliError::usage("--sysroot requires a non-empty path"));
                    }
                    sysroot = Some(PathBuf::from(raw));
                }
                "--rw-sysroot" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    if raw.is_empty() {
                        return Err(CliError::usage("--rw-sysroot requires a non-empty path"));
                    }
                    rw_sysroot = Some(PathBuf::from(raw));
                }
                "--host-fs" => {
                    host_fs = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--env" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    let Some((key, _val)) = raw.split_once('=') else {
                        return Err(CliError::usage(format!(
                            "invalid --env `{raw}` (expected KEY=VAL)"
                        )));
                    };
                    if key.is_empty() || raw.contains('\0') {
                        return Err(CliError::usage(format!(
                            "invalid --env `{raw}` (key must be non-empty and free of NUL bytes)"
                        )));
                    }
                    env.push(raw);
                }
                "--clear-env" => {
                    clear_env = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--deterministic" => {
                    deterministic = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--dump-syscalls" => {
                    dump_syscalls = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--asan" => {
                    if parse_strict_bool(flag, inline).map_err(CliError::usage)? {
                        if !obs.sanitize_modes.contains(&SanitizeMode::Asan) {
                            obs.sanitize_modes.push(SanitizeMode::Asan);
                        }
                        if obs.sanitize.is_none() {
                            obs.sanitize = Some(SanitizeMode::Asan);
                        }
                    }
                }
                "--trace" => {
                    obs.trace_blocks = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--jit" => jit = parse_strict_bool(flag, inline).map_err(CliError::usage)?,
                "--max-insns" => max_insns = parse_u64(&take_val(flag, inline, &mut iter)?, flag)?,
                "--max-steps" => {
                    max_steps = Some(parse_positive_u64(
                        &take_val(flag, inline, &mut iter)?,
                        flag,
                    )?);
                }
                "--timeout-ms" => {
                    timeout_ms = Some(parse_positive_u64(
                        &take_val(flag, inline, &mut iter)?,
                        flag,
                    )?);
                }
                "--max-ram-mb" => {
                    max_ram_mb = Some(parse_positive_u64(
                        &take_val(flag, inline, &mut iter)?,
                        flag,
                    )?);
                }
                "--max-vfs-mb" => {
                    max_vfs_mb = Some(parse_positive_u64(
                        &take_val(flag, inline, &mut iter)?,
                        flag,
                    )?);
                }
                "--max-fds" => {
                    max_fds = Some(parse_positive_usize(
                        &take_val(flag, inline, &mut iter)?,
                        flag,
                    )?);
                }
                "--max-procs" => {
                    max_procs = Some(parse_positive_usize(
                        &take_val(flag, inline, &mut iter)?,
                        flag,
                    )?);
                }
                "--max-output-bytes" => {
                    max_output_bytes = Some(parse_positive_usize(
                        &take_val(flag, inline, &mut iter)?,
                        flag,
                    )?);
                }
                "--sleigh-dir" => {
                    sleigh_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--cache" => cache = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    if !try_parse_obs_flag(&mut obs, flag, inline, &mut iter)? {
                        return Err(CliError::usage(format!("unknown option `{flag}` for run")));
                    }
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    obs.validate_lua_flags()?;
    if sysroot.is_some() && rw_sysroot.is_some() {
        return Err(CliError::usage(
            "--sysroot and --rw-sysroot are mutually exclusive",
        ));
    }
    if rootfs.is_some() && (sysroot.is_some() || rw_sysroot.is_some()) {
        return Err(CliError::usage(
            "--rootfs cannot be combined with --sysroot or --rw-sysroot",
        ));
    }
    let (binary, argv) = if pos.is_empty() {
        let mut it = after_dash.into_iter();
        let bin = PathBuf::from(take_positional(&mut it, "binary")?);
        (bin, it.collect())
    } else {
        let mut it = pos.into_iter();
        let bin = PathBuf::from(take_positional(&mut it, "binary")?);
        reject_extra(&mut it)?;
        (bin, after_dash)
    };
    let sanitize_modes = obs.sanitize_modes.clone();
    Ok(CliCommand::Run(RunArgs {
        binary,
        target_os,
        argv,
        env,
        clear_env,
        rootfs,
        net_mode,
        sysroot,
        rw_sysroot,
        host_fs,
        jit,
        sanitize_modes,
        obs,
        max_insns,
        max_steps,
        timeout_ms,
        max_ram_mb,
        max_vfs_mb,
        max_fds,
        max_procs,
        max_output_bytes,
        deterministic,
        dump_syscalls,
        sleigh_dir,
        cache,
        json,
        sandbox: policy.sandbox,
    }))
}

//! Argument types and parsers for `fuzz`, `rehost`, `serve`, `project`, and `QueryFormat`.

use std::path::PathBuf;

use gndli_agent::sandbox::parse_strict_bool;
use gndli_agent::{McpProfile, SandboxMode};

use crate::args::{
    CliCommand, CollabArgs, EmuObservabilityFlags, InfoArgs, McpArgs, SysBoard, WebArgs,
    WorldServeArgs, parse_hex_u64, parse_u64, parse_usize, reject_extra, split_flag,
    take_positional, take_val,
};
use crate::args_source::SourceTierCliOpts;
use crate::args_srv::{parse_collab, parse_mcp_with_default, parse_web};
use crate::args_sub::{GlobalPolicy, parse_info};
use crate::args_vcs::{
    ProjectCheckArgs, ProjectIndexArgs, ProjectVcsArgs, parse_project_check, parse_project_index,
    parse_project_vcs,
};
use crate::args_world::parse_world_serve;
use crate::args_ws::{ProjectWorkspaceArgs, parse_project_workspace};
use crate::commands_w2::{AnnotateArgs, DaemonArgs, parse_daemon};
use crate::error::CliError;
use crate::obs::try_parse_obs_flag;

/// Output format selector for `gndli query`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QueryFormat {
    /// Human-readable text output.
    #[default]
    Text,
    /// Structured JSON output.
    Json,
    /// OASIS SARIF 2.1.0 JSON report (for `--cwe-scan`).
    Sarif,
}

impl QueryFormat {
    /// Parse a `--format` value (`text`, `json`, or `sarif`).
    pub fn parse(raw: &str) -> Result<Self, CliError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "text" | "table" => Ok(Self::Text),
            "json" => Ok(Self::Json),
            "sarif" => Ok(Self::Sarif),
            other => Err(CliError::usage(format!(
                "invalid --format `{other}` for query (expected text, json, or sarif)"
            ))),
        }
    }

    /// Return the canonical lowercase name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Json => "json",
            Self::Sarif => "sarif",
        }
    }
}

/// Fuzzing engine backend for `gndli fuzz`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FuzzEngine {
    /// Built-in deterministic in-memory `FuzzDriver` loop (default).
    #[default]
    Builtin,
    /// External `gndli-fuzz` (`LibAFL 0.16`) sub-workspace binary.
    LibAfl,
}

impl FuzzEngine {
    /// Parse `"builtin"` or `"libafl"`.
    pub fn parse(raw: &str) -> Result<Self, CliError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "builtin" | "inproc" => Ok(Self::Builtin),
            "libafl" => Ok(Self::LibAfl),
            other => Err(CliError::usage(format!(
                "invalid --engine `{other}` (expected builtin or libafl)"
            ))),
        }
    }
}

/// Output format for `gndli rehost --out`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RehostProfileFormat {
    /// Pretty-printed JSON profile (default).
    #[default]
    Json,
    /// Canonical TOML profile.
    Toml,
}

impl RehostProfileFormat {
    /// Parse `"json"` or `"toml"`.
    pub fn parse(raw: &str) -> Result<Self, CliError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "json" => Ok(Self::Json),
            "toml" => Ok(Self::Toml),
            other => Err(CliError::usage(format!(
                "invalid --profile-format `{other}` (expected json or toml)"
            ))),
        }
    }
}

/// Options for `gndli rehost`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RehostArgs {
    /// Path to the firmware image binary.
    pub binary: PathBuf,
    /// Target board preset (defaults to `aarch64_virt`).
    pub board: SysBoard,
    /// Optional saved `RehostProfile` JSON/TOML file to replay instead of running discovery.
    pub profile: Option<PathBuf>,
    /// Optional load address override.
    pub load_addr: Option<u64>,
    /// Optional entry-point override.
    pub entry: Option<u64>,
    /// Optional UART base address override.
    pub uart_base: Option<u64>,
    /// Maximum iterative discovery/refinement rounds.
    pub max_rounds: usize,
    /// Maximum guest instructions per trial round.
    pub steps_per_round: u64,
    /// Optional target UART output substring ending rehosting early.
    pub target_output: Option<String>,
    /// Optional explicit output file for the exported `RehostProfile` (allowed under `--secure`).
    pub out: Option<PathBuf>,
    /// Serialization format for `--out` (`json` or `toml`).
    pub profile_format: RehostProfileFormat,
    /// Optional output file for the ready-to-run fuzz seed config JSON.
    pub fuzz_config_out: Option<PathBuf>,
    /// Optional SLEIGH processor directory override.
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory.
    pub cache: Option<PathBuf>,
    /// Shared observability and Lua scripting flags (unsupported combinations fail closed).
    pub obs: EmuObservabilityFlags,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

/// Options for `gndli fuzz`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuzzArgs {
    /// Path to the binary image to fuzz.
    pub binary: PathBuf,
    /// Fuzzing backend (`builtin` or `libafl`).
    pub engine: FuzzEngine,
    /// Optional entry-point virtual address override.
    pub entry: Option<u64>,
    /// Optional PC override applied right before snapshotting the fuzz target.
    pub at: Option<u64>,
    /// Optional PC to warm-run up to before snapshotting the fuzz target.
    pub run_until: Option<u64>,
    /// Optional `GNDLSNP1` snapshot file to restore before starting.
    pub from_snapshot: Option<PathBuf>,
    /// Stop/breakpoint virtual addresses terminating an iteration cleanly.
    pub stop_at: Vec<u64>,
    /// Optional guest RAM address where each mutated input is injected.
    pub input_at: Option<u64>,
    /// Optional guest register name updated with injected input length.
    pub input_len_reg: Option<String>,
    /// Maximum input payload length in bytes.
    pub input_max_len: usize,
    /// Maximum number of fuzzing iterations.
    pub max_iters: u64,
    /// Maximum instructions retired per iteration.
    pub max_insns: u64,
    /// Per-execution timeout in milliseconds (forwarded to `libafl`).
    pub timeout_ms: u64,
    /// `true` when `--timeout-ms` was explicitly supplied (rejected under `--engine builtin`).
    pub timeout_ms_set: bool,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Optional hex-encoded initial seeds (forwarded to `libafl`).
    pub seed_hex: Vec<String>,
    /// Optional hex-encoded dictionary tokens (forwarded to `libafl`).
    pub token_hex: Vec<String>,
    /// Enable Tier-1/2 JIT execution (forbidden in `--secure` mode).
    pub jit: bool,
    /// Enable calibration stage (`libafl`, default `true`).
    pub enable_calibration: bool,
    /// Enable CmpLog/I2S mutation feedback (default `true`).
    pub enable_cmplog: bool,
    /// Enable colorization stage (`libafl`, default `false`).
    pub enable_colorization: bool,
    /// Enable dictionary tokens (`libafl`, default `true`).
    pub enable_tokens: bool,
    /// Enable crossover/splice mutations (default `true`).
    pub enable_splice: bool,
    /// Power schedule (`fast`, `explore`, or `exploit`; default `"fast"`).
    pub power_schedule: String,
    /// `true` when `--power-schedule` was explicitly supplied (rejected under `--engine builtin`).
    pub power_schedule_set: bool,
    /// Optional on-disk corpus directory (`libafl`).
    pub corpus_dir: Option<PathBuf>,
    /// Optional on-disk crashes directory (`libafl`).
    pub crashes_dir: Option<PathBuf>,
    /// Stop after recording the first crash/sanitizer hit.
    pub stop_on_crash: bool,
    /// Optional SLEIGH processor directory override.
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory.
    pub cache: Option<PathBuf>,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

/// Sub-target for `gndli serve`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ServeTarget {
    /// Serve MCP v2 over stdio (defaults to `--profile v2`).
    Mcp(McpArgs),
    /// Serve the loopback RFC 6455 collaboration WebSocket relay.
    Collab(CollabArgs),
    /// Serve the loopback static web workbench HTTP server.
    Web(WebArgs),
    /// Serve the live multi-machine world REST API (alias for `gndli world serve`).
    World(WorldServeArgs),
    /// Run a per-target daemon (`18100..=18899`) with optional atomic session registry and tap socket.
    Daemon(DaemonArgs),
}

/// Sub-action for `gndli project`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProjectAction {
    /// Inspect binary/project metadata (same schema as `gndli info`).
    Info(InfoArgs),
    /// Register (and optionally persist) an external read-only `SourceMount` mapping (no file copies).
    SourceMount {
        /// Path to the binary image.
        binary: PathBuf,
        /// External source tree root directory.
        root: PathBuf,
        /// Optional mount identifier (defaults to directory name).
        id: Option<String>,
        /// Source provenance role (`first_party`, `third_party`, `generated`, `leak`, `unknown`).
        role: String,
        /// Optional license category (`permissive`, `weak_copyleft`, `strong_copyleft`, `proprietary`, `unknown`).
        license: String,
        /// Ordered `FROM=TO` compile-path remap entries.
        path_remap: Vec<String>,
        /// Optional project directory storing `.gndli/source_mounts.json`.
        project: Option<PathBuf>,
        /// Emit structured JSON output.
        json: bool,
        /// Active sandbox policy (`--secure`).
        sandbox: SandboxMode,
    },
    /// List persisted external `SourceMount` mappings for a project directory.
    SourceList {
        /// Project directory containing `.gndli/source_mounts.json`.
        project: PathBuf,
        /// Source roles excluded from the listing.
        exclude_roles: Vec<String>,
        /// Emit structured JSON output.
        json: bool,
        /// Active sandbox policy (`--secure`).
        sandbox: SandboxMode,
    },
    /// Remove a persisted external `SourceMount` mapping from a project directory.
    SourceUnmount {
        /// Project directory containing `.gndli/source_mounts.json`.
        project: PathBuf,
        /// Mount identifier to remove.
        id: String,
        /// Emit structured JSON output.
        json: bool,
        /// Active sandbox policy (`--secure`).
        sandbox: SandboxMode,
    },
    /// Audit mounted external source against lifted binary IR (`ub-elision`, `zeroize`, `ct`).
    SourceAudit {
        /// Path to the binary image.
        binary: PathBuf,
        /// External source tree root directory.
        root: PathBuf,
        /// Optional single function name or address selector.
        func: Option<String>,
        /// Ordered `FROM=TO` compile-path remap entries.
        path_remap: Vec<String>,
        /// Source roles excluded from the audit (e.g. `leak`).
        exclude_roles: Vec<String>,
        /// Optional R8/ProGuard mapping file (`--r8-mapping`).
        r8_mapping: Option<PathBuf>,
        /// Optional supply-chain audit input JSON file (`--supply-chain`).
        supply_chain: Option<PathBuf>,
        /// Optional SLEIGH processor directory override.
        sleigh_dir: Option<PathBuf>,
        /// Optional `.gisa` cache directory.
        cache: Option<PathBuf>,
        /// Scoped tier options (`--scope`, `--tier-a`, `--layouts`, `--jni`, `--align`,
        /// `--allow-tier-b`, `--compile-commands`).
        tiers: SourceTierCliOpts,
        /// Emit structured JSON output.
        json: bool,
        /// Active sandbox policy (`--secure`).
        sandbox: SandboxMode,
    },
    /// Verify (and optionally synchronize) that `docs/CLI.md` covers all `ALL_SUBCOMMANDS`.
    CheckDocs {
        /// Path to the CLI reference markdown file (defaults to `docs/CLI.md`).
        path: PathBuf,
        /// Append missing subcommand sections in place (forbidden in `--secure` mode).
        update: bool,
        /// Emit structured JSON output.
        json: bool,
        /// Active sandbox policy (`--secure`).
        sandbox: SandboxMode,
    },
    /// Attach an annotation, comment, or bookmark at an address (optionally persisting to WAL).
    Annotate(AnnotateArgs),
    /// Embedded `jj-lib` version control operations (`init`, `status`, `commit`, `merge`, `diff-rev`, etc.).
    Vcs(ProjectVcsArgs),
    /// Build or query a `GNDX0004` streaming semantic index (with legacy `REIX0003` read support).
    Index(ProjectIndexArgs),
    /// Run integrity verification across a Gondeli project directory.
    Check(ProjectCheckArgs),
    /// Multi-binary SoC workspace topology commands (`init`, `add-target`, `resolve`).
    Workspace(ProjectWorkspaceArgs),
}

pub(crate) fn parse_fuzz(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut engine = FuzzEngine::Builtin;
    let mut entry = None;
    let mut at = None;
    let mut run_until = None;
    let mut from_snapshot = None;
    let mut stop_at = Vec::new();
    let mut input_at = None;
    let mut input_len_reg = None;
    let mut input_max_len = 64usize;
    let mut max_iters = 1_000u64;
    let mut max_insns = 10_000u64;
    let mut timeout_ms = 1_000u64;
    let mut timeout_ms_set = false;
    let mut seed = gndli_agent::FuzzRunRequest::default().seed;
    let mut seed_hex = Vec::new();
    let mut token_hex = Vec::new();
    let mut jit = false;
    let mut enable_calibration = true;
    let mut enable_cmplog = true;
    let mut enable_colorization = false;
    let mut enable_tokens = true;
    let mut enable_splice = true;
    let mut power_schedule = "fast".to_string();
    let mut power_schedule_set = false;
    let mut corpus_dir = None;
    let mut crashes_dir = None;
    let mut stop_on_crash = false;
    let mut sleigh_dir = None;
    let mut cache = None;
    let mut pos = Vec::new();
    let mut literal = false;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if !literal && arg == "--" {
            literal = true;
            continue;
        }
        if !literal && arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--engine" => {
                    engine = FuzzEngine::parse(&take_val(flag, inline, &mut iter)?)?;
                }
                "--entry" => {
                    entry = Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?)
                }
                "--at" => at = Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?),
                "--run-until" => {
                    run_until = Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?);
                }
                "--from-snapshot" => {
                    from_snapshot = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--stop-at" => {
                    stop_at.push(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?);
                }
                "--input-at" => {
                    input_at = Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?);
                }
                "--input-len-reg" => input_len_reg = Some(take_val(flag, inline, &mut iter)?),
                "--input-max-len" => {
                    input_max_len = parse_usize(&take_val(flag, inline, &mut iter)?, flag)?.max(1);
                }
                "--max-iters" => max_iters = parse_u64(&take_val(flag, inline, &mut iter)?, flag)?,
                "--max-insns" => max_insns = parse_u64(&take_val(flag, inline, &mut iter)?, flag)?,
                "--timeout-ms" => {
                    timeout_ms = parse_u64(&take_val(flag, inline, &mut iter)?, flag)?;
                    timeout_ms_set = true;
                }
                "--seed" => seed = parse_u64(&take_val(flag, inline, &mut iter)?, flag)?,
                "--seed-hex" => seed_hex.push(take_val(flag, inline, &mut iter)?),
                "--token-hex" => token_hex.push(take_val(flag, inline, &mut iter)?),
                "--jit" => jit = parse_strict_bool(flag, inline).map_err(CliError::usage)?,
                "--no-calibration" => {
                    enable_calibration =
                        !parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--no-cmplog" => {
                    enable_cmplog = !parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--colorization" => {
                    enable_colorization =
                        parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--no-tokens" => {
                    enable_tokens = !parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--no-splice" => {
                    enable_splice = !parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--power-schedule" => {
                    let ps = take_val(flag, inline, &mut iter)?.to_ascii_lowercase();
                    if !matches!(ps.as_str(), "fast" | "explore" | "exploit") {
                        return Err(CliError::usage(format!(
                            "invalid --power-schedule `{ps}` (expected fast, explore, or exploit)"
                        )));
                    }
                    power_schedule = ps;
                    power_schedule_set = true;
                }
                "--corpus-dir" => {
                    corpus_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--crashes-dir" => {
                    crashes_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--stop-on-crash" => {
                    stop_on_crash = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--sleigh-dir" => {
                    sleigh_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?))
                }
                "--cache" => cache = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => return Err(CliError::usage(format!("unknown option `{flag}` for fuzz"))),
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    let binary = PathBuf::from(take_positional(&mut it, "binary")?);
    reject_extra(&mut it)?;
    Ok(CliCommand::Fuzz(FuzzArgs {
        binary,
        engine,
        entry,
        at,
        run_until,
        from_snapshot,
        stop_at,
        input_at,
        input_len_reg,
        input_max_len,
        max_iters,
        max_insns,
        timeout_ms,
        timeout_ms_set,
        seed,
        seed_hex,
        token_hex,
        jit,
        enable_calibration,
        enable_cmplog,
        enable_colorization,
        enable_tokens,
        enable_splice,
        power_schedule,
        power_schedule_set,
        corpus_dir,
        crashes_dir,
        stop_on_crash,
        sleigh_dir,
        cache,
        json,
        sandbox: policy.sandbox,
    }))
}

pub(crate) fn parse_rehost(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut board = SysBoard::Aarch64Virt;
    let mut profile = None;
    let mut load_addr = None;
    let mut entry = None;
    let mut uart_base = None;
    let mut max_rounds = 64usize;
    let mut steps_per_round = 4_096u64;
    let mut target_output = None;
    let mut out = None;
    let mut profile_format = RehostProfileFormat::Json;
    let mut fuzz_config_out = None;
    let mut sleigh_dir = None;
    let mut cache = None;
    let mut obs = EmuObservabilityFlags::default();
    let mut pos = Vec::new();
    let mut literal = false;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if !literal && arg == "--" {
            literal = true;
            continue;
        }
        if !literal && arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--board" => board = SysBoard::parse(&take_val(flag, inline, &mut iter)?)?,
                "--profile" => {
                    profile = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--load-addr" => {
                    load_addr = Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?);
                }
                "--entry" => {
                    entry = Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?);
                }
                "--uart-base" => {
                    uart_base = Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?);
                }
                "--max-rounds" => {
                    max_rounds = parse_usize(&take_val(flag, inline, &mut iter)?, flag)?.max(1);
                }
                "--steps-per-round" => {
                    steps_per_round = parse_u64(&take_val(flag, inline, &mut iter)?, flag)?.max(16);
                }
                "--target-output" => target_output = Some(take_val(flag, inline, &mut iter)?),
                "-o" | "--out" => out = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--profile-format" => {
                    profile_format =
                        RehostProfileFormat::parse(&take_val(flag, inline, &mut iter)?)?;
                }
                "--fuzz-config-out" => {
                    fuzz_config_out = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--sleigh-dir" => {
                    sleigh_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--cache" => cache = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    if !try_parse_obs_flag(&mut obs, flag, inline, &mut iter)? {
                        return Err(CliError::usage(format!(
                            "unknown option `{flag}` for rehost"
                        )));
                    }
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    obs.validate_lua_flags()?;
    let mut it = pos.into_iter();
    let binary = PathBuf::from(take_positional(&mut it, "binary")?);
    reject_extra(&mut it)?;
    if profile.is_some() && (out.is_some() || fuzz_config_out.is_some()) {
        return Err(CliError::usage(
            "rehost --profile replay mode cannot be combined with --out or --fuzz-config-out",
        ));
    }
    Ok(CliCommand::Rehost(RehostArgs {
        binary,
        board,
        profile,
        load_addr,
        entry,
        uart_base,
        max_rounds,
        steps_per_round,
        target_output,
        out,
        profile_format,
        fuzz_config_out,
        sleigh_dir,
        cache,
        obs,
        json,
        sandbox: policy.sandbox,
    }))
}

pub(crate) fn parse_serve(
    rest: &[String],
    json: bool,
    policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let Some((first, tail)) = rest.split_first() else {
        return Err(CliError::usage(
            "serve requires a target: `mcp`, `web`, `collab`, `world`, or `daemon`",
        ));
    };
    match first.as_str() {
        "mcp" => match parse_mcp_with_default(tail, McpProfile::V2Compact, policy)? {
            CliCommand::Mcp(m) => Ok(CliCommand::Serve(ServeTarget::Mcp(m))),
            other => Ok(other),
        },
        "collab" => match parse_collab(tail, json, policy)? {
            CliCommand::Collab(c) => Ok(CliCommand::Serve(ServeTarget::Collab(c))),
            other => Ok(other),
        },
        "web" => match parse_web(tail, json, policy)? {
            CliCommand::Web(w) => Ok(CliCommand::Serve(ServeTarget::Web(w))),
            other => Ok(other),
        },
        "world" => Ok(CliCommand::Serve(ServeTarget::World(parse_world_serve(
            tail, json, policy,
        )?))),
        "daemon" => Ok(CliCommand::Serve(ServeTarget::Daemon(parse_daemon(
            tail, json, policy,
        )?))),
        other => Err(CliError::usage(format!(
            "unknown serve target `{other}` (expected mcp, web, collab, world, or daemon)"
        ))),
    }
}

pub(crate) fn parse_project(
    rest: &[String],
    json: bool,
    policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let Some((first, tail)) = rest.split_first() else {
        return Err(CliError::usage(
            "project requires a subcommand: `info`, `source-mount`, `source-audit`, or `workspace`",
        ));
    };
    match first.as_str() {
        "info" => match parse_info(tail, json, policy)? {
            CliCommand::Info(i) => Ok(CliCommand::Project(ProjectAction::Info(i))),
            other => Ok(other),
        },
        "source-mount" => parse_project_source_mount(tail, json, policy),
        "source-list" => parse_project_source_list(tail, json, policy),
        "source-unmount" => parse_project_source_unmount(tail, json, policy),
        "source-audit" => parse_project_source_audit(tail, json, policy),
        "check-docs" => parse_project_check_docs(tail, json, policy),
        "annotate" => parse_project_annotate(tail, json, policy),
        "vcs" => parse_project_vcs(tail, json, policy),
        "index" => parse_project_index(tail, json, policy),
        "check" => parse_project_check(tail, json, policy),
        "workspace" => parse_project_workspace(tail, json, policy),
        other => Err(CliError::usage(format!(
            "unknown project subcommand `{other}` (expected info, source-mount, source-list, source-unmount, source-audit, check-docs, annotate, vcs, index, check, or workspace)"
        ))),
    }
}

fn parse_project_source_mount(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut root = None;
    let mut id = None;
    let mut role = "first_party".to_string();
    let mut license = "permissive".to_string();
    let mut path_remap = Vec::new();
    let mut project = None;
    let mut pos = Vec::new();
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--root" => root = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--id" => id = Some(take_val(flag, inline, &mut iter)?),
                "--role" => role = take_val(flag, inline, &mut iter)?,
                "--license" => license = take_val(flag, inline, &mut iter)?,
                "--path-remap" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    let _checked = gndli_agent::parse_path_remap_entry(&raw)
                        .map_err(|err| CliError::usage(err.to_string()))?;
                    path_remap.push(raw);
                }
                "--project" => project = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for project source-mount"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    let binary = PathBuf::from(take_positional(&mut it, "binary")?);
    reject_extra(&mut it)?;
    let root = root.ok_or_else(|| CliError::usage("project source-mount requires --root DIR"))?;
    Ok(CliCommand::Project(ProjectAction::SourceMount {
        binary,
        root,
        id,
        role,
        license,
        path_remap,
        project,
        json,
        sandbox: policy.sandbox,
    }))
}

fn parse_project_source_list(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut project = None;
    let mut exclude_roles = Vec::new();
    let mut pos = Vec::new();
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--project" => project = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--exclude-source-role" | "--exclude-role" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                        exclude_roles.push(part.to_ascii_lowercase());
                    }
                }
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for project source-list"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    reject_extra(&mut it)?;
    let project =
        project.ok_or_else(|| CliError::usage("project source-list requires --project DIR"))?;
    Ok(CliCommand::Project(ProjectAction::SourceList {
        project,
        exclude_roles,
        json,
        sandbox: policy.sandbox,
    }))
}

fn parse_project_source_unmount(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut project = None;
    let mut id = None;
    let mut pos = Vec::new();
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--project" => project = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--id" => id = Some(take_val(flag, inline, &mut iter)?),
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for project source-unmount"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    reject_extra(&mut it)?;
    let project =
        project.ok_or_else(|| CliError::usage("project source-unmount requires --project DIR"))?;
    let id = id.ok_or_else(|| CliError::usage("project source-unmount requires --id ID"))?;
    Ok(CliCommand::Project(ProjectAction::SourceUnmount {
        project,
        id,
        json,
        sandbox: policy.sandbox,
    }))
}

fn parse_project_source_audit(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut root = None;
    let mut func = None;
    let mut path_remap = Vec::new();
    let mut exclude_roles = Vec::new();
    let mut r8_mapping = None;
    let mut supply_chain = None;
    let mut sleigh_dir = None;
    let mut cache = None;
    let mut tiers = SourceTierCliOpts::default();
    let mut pos = Vec::new();
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                _ if tiers.try_parse_flag(flag, inline, &mut iter)? => {}
                "--root" => root = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--func" => func = Some(take_val(flag, inline, &mut iter)?),
                "--path-remap" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    let _checked = gndli_agent::parse_path_remap_entry(&raw)
                        .map_err(|err| CliError::usage(err.to_string()))?;
                    path_remap.push(raw);
                }
                "--exclude-source-role" | "--exclude-role" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                        exclude_roles.push(part.to_ascii_lowercase());
                    }
                }
                "--r8-mapping" => {
                    r8_mapping = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--supply-chain" => {
                    supply_chain = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--sleigh-dir" => {
                    sleigh_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?))
                }
                "--cache" => cache = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for project source-audit"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    let binary = PathBuf::from(take_positional(&mut it, "binary")?);
    reject_extra(&mut it)?;
    let root = root.ok_or_else(|| CliError::usage("project source-audit requires --root DIR"))?;
    tiers.validate()?;
    Ok(CliCommand::Project(ProjectAction::SourceAudit {
        binary,
        root,
        func,
        path_remap,
        exclude_roles,
        r8_mapping,
        supply_chain,
        sleigh_dir,
        cache,
        tiers,
        json,
        sandbox: policy.sandbox,
    }))
}

fn parse_project_check_docs(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut path = PathBuf::from("docs/CLI.md");
    let mut update = false;
    let mut pos = Vec::new();
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--path" => path = PathBuf::from(take_val(flag, inline, &mut iter)?),
                "--update" => update = parse_strict_bool(flag, inline).map_err(CliError::usage)?,
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for project check-docs"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    reject_extra(&mut it)?;
    Ok(CliCommand::Project(ProjectAction::CheckDocs {
        path,
        update,
        json,
        sandbox: policy.sandbox,
    }))
}

fn parse_project_annotate(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut addr = None;
    let mut key = "comment".to_string();
    let mut text = None;
    let mut wal = None;
    let mut pos = Vec::new();
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--addr" => addr = Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?),
                "--key" => key = take_val(flag, inline, &mut iter)?,
                "--text" => text = Some(take_val(flag, inline, &mut iter)?),
                "--wal" => wal = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for project annotate"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    let binary = PathBuf::from(take_positional(&mut it, "binary")?);
    reject_extra(&mut it)?;
    let addr = addr.ok_or_else(|| CliError::usage("project annotate requires --addr HEX"))?;
    let text = text.ok_or_else(|| CliError::usage("project annotate requires --text STR"))?;
    Ok(CliCommand::Project(ProjectAction::Annotate(AnnotateArgs {
        binary,
        addr,
        key,
        text,
        wal,
        json,
        sandbox: policy.sandbox,
    })))
}

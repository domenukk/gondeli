// SPDX-License-Identifier: MIT OR Apache-2.0
//! Argument types and parser for `gndli world` (`run`, `status`, `inspect-snapshot`, `serve`).

#![forbid(unsafe_code)]

use std::path::PathBuf;

use gndli_agent::sandbox::parse_strict_bool;
use gndli_agent::{DecompilePolicy, SandboxMode};

use crate::args::{
    CliCommand, EmuObservabilityFlags, parse_u64, reject_extra, split_flag, take_positional,
    take_val,
};
use crate::args_sub::GlobalPolicy;
use crate::error::CliError;
use crate::obs::try_parse_obs_flag;

/// Default execution quantum count for `gndli world run`.
pub const DEFAULT_WORLD_QUANTA: u64 = 10;

/// Default loopback bind address for `gndli world serve`.
pub const DEFAULT_WORLD_BIND: &str = "127.0.0.1:8090";

/// Help text displayed for `gndli world --help` and `gndli help world`.
pub const WORLD_USAGE: &str = concat!(
    "Usage: gndli world <run|status|inspect-snapshot|serve> [ARGS...]\n",
    "  run <spec.toml|json> [--quanta N] [--save-snapshot PATH] [--load-snapshot PATH]\n",
    "      [--sleigh-dir DIR | --isa-dir DIR] [--cache-dir DIR | --cache DIR]\n",
    "      [OBSERVABILITY/LUA FLAGS] [--secure] [--json]\n",
    "      (shared observability/Lua flags parse uniformly; unsupported flags fail closed with exit 2)\n",
    "  status <spec.toml|json> [--sleigh-dir DIR | --isa-dir DIR] [--cache-dir DIR | --cache DIR] [--secure] [--json]\n",
    "  inspect-snapshot <path> [--secure] [--json]\n",
    "  serve <spec.toml|json> [--bind 127.0.0.1:8090] [--allow-non-loopback]\n",
    "      [--token SECRET] [--allow-origin ORIGIN]... [--sleigh-dir DIR | --isa-dir DIR]\n",
    "      [--cache-dir DIR | --cache DIR] [--static-dir DIR] [--wasm PATH]\n",
    "      [--no-decompile] [--json]\n",
);

/// Parsed `gndli world` subcommand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorldCommand {
    /// Load a world specification, optionally restore/save a snapshot, and execute quanta.
    Run(Box<WorldRunArgs>),
    /// Load a world specification and emit its initial [`gndli_agent::gndli_system::WorldStatus`].
    Status(WorldStatusArgs),
    /// Validate a serialized `WorldSnapshot` file and print summary metadata.
    InspectSnapshot(WorldInspectSnapshotArgs),
    /// Serve the live world REST API (and optional static web workbench UI).
    Serve(WorldServeArgs),
}

/// Options for `gndli world run`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorldRunArgs {
    /// Path to the TOML or JSON world specification file.
    pub spec: PathBuf,
    /// Number of world scheduling quanta to execute (default `10`).
    pub quanta: u64,
    /// Optional output path for a serialized `WorldSnapshot` captured after execution.
    pub save_snapshot: Option<PathBuf>,
    /// Optional input path for a serialized `WorldSnapshot` restored before execution.
    pub load_snapshot: Option<PathBuf>,
    /// Optional SLEIGH processor / ISA directory override (`--sleigh-dir` or `--isa-dir`).
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory (`--cache-dir` or `--cache`).
    pub cache_dir: Option<PathBuf>,
    /// Shared observability and Lua scripting flags (unsupported combinations fail closed).
    pub obs: EmuObservabilityFlags,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

/// Options for `gndli world status`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorldStatusArgs {
    /// Path to the TOML or JSON world specification file.
    pub spec: PathBuf,
    /// Optional SLEIGH processor / ISA directory override (`--sleigh-dir` or `--isa-dir`).
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory (`--cache-dir` or `--cache`).
    pub cache_dir: Option<PathBuf>,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

/// Options for `gndli world inspect-snapshot`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorldInspectSnapshotArgs {
    /// Path to the serialized `WorldSnapshot` file.
    pub path: PathBuf,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

/// Options for `gndli world serve`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorldServeArgs {
    /// Path to the required TOML or JSON world specification file.
    pub spec: Option<PathBuf>,
    /// TCP bind address (defaults to loopback `127.0.0.1:8090`).
    pub bind: String,
    /// Allow binding to a non-loopback address (default `false`).
    pub allow_non_loopback: bool,
    /// Optional shared bearer token (falls back to `GNDLI_WORLD_TOKEN` when omitted).
    pub token: Option<String>,
    /// Explicit allowlist of HTTP `Origin` headers accepted on `/api/world/*`.
    pub allow_origins: Vec<String>,
    /// Optional SLEIGH processor / ISA directory override (`--sleigh-dir` or `--isa-dir`).
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory (`--cache-dir` or `--cache`).
    pub cache_dir: Option<PathBuf>,
    /// Optional static web workbench directory (defaults to `crates/gndli-web/web` when present).
    pub static_dir: Option<PathBuf>,
    /// Optional `.wasm` binary override served at `/gndli_web.wasm`.
    pub wasm: Option<PathBuf>,
    /// Propagate `--no-decompile` to `/gndli-config.json` and response headers.
    pub no_decompile: bool,
    /// Emit structured JSON startup metadata.
    pub json: bool,
    /// Active sandbox policy (`--secure`; always rejected by `world serve`).
    pub sandbox: SandboxMode,
}

pub(crate) fn parse_world(
    rest: &[String],
    json: bool,
    policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let Some((first, tail)) = rest.split_first() else {
        return Err(CliError::usage(
            "world requires a subcommand: `run`, `status`, `inspect-snapshot`, or `serve`",
        ));
    };
    let sub = match first.as_str() {
        "run" => WorldCommand::Run(Box::new(parse_world_run(tail, json, policy)?)),
        "status" => WorldCommand::Status(parse_world_status(tail, json, policy)?),
        "inspect-snapshot" => {
            WorldCommand::InspectSnapshot(parse_world_inspect_snapshot(tail, json, policy)?)
        }
        "serve" => WorldCommand::Serve(parse_world_serve(tail, json, policy)?),
        other => {
            return Err(CliError::usage(format!(
                "unknown world subcommand `{other}` (expected run, status, inspect-snapshot, or serve)"
            )));
        }
    };
    Ok(CliCommand::World(sub))
}

fn parse_world_run(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<WorldRunArgs, CliError> {
    let mut quanta = DEFAULT_WORLD_QUANTA;
    let mut save_snapshot = None;
    let mut load_snapshot = None;
    let mut sleigh_dir = None;
    let mut cache_dir = None;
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
                "--quanta" => quanta = parse_u64(&take_val(flag, inline, &mut iter)?, flag)?,
                "--save-snapshot" => {
                    save_snapshot = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--load-snapshot" => {
                    load_snapshot = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--sleigh-dir" | "--isa-dir" => {
                    sleigh_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--cache-dir" | "--cache" | "--isa-cache-dir" => {
                    cache_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    if !try_parse_obs_flag(&mut obs, flag, inline, &mut iter)? {
                        return Err(CliError::usage(format!(
                            "unknown option `{flag}` for world run"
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
    let spec = PathBuf::from(take_positional(&mut it, "spec")?);
    reject_extra(&mut it)?;
    Ok(WorldRunArgs {
        spec,
        quanta,
        save_snapshot,
        load_snapshot,
        sleigh_dir,
        cache_dir,
        obs,
        json,
        sandbox: policy.sandbox,
    })
}

fn parse_world_status(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<WorldStatusArgs, CliError> {
    let mut sleigh_dir = None;
    let mut cache_dir = None;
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
                "--sleigh-dir" | "--isa-dir" => {
                    sleigh_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--cache-dir" | "--cache" | "--isa-cache-dir" => {
                    cache_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for world status"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    let spec = PathBuf::from(take_positional(&mut it, "spec")?);
    reject_extra(&mut it)?;
    Ok(WorldStatusArgs {
        spec,
        sleigh_dir,
        cache_dir,
        json,
        sandbox: policy.sandbox,
    })
}

fn parse_world_inspect_snapshot(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<WorldInspectSnapshotArgs, CliError> {
    let mut pos = Vec::new();
    let mut literal = false;
    for arg in rest {
        if !literal && arg == "--" {
            literal = true;
            continue;
        }
        if !literal && arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for world inspect-snapshot"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    let path = PathBuf::from(take_positional(&mut it, "path")?);
    reject_extra(&mut it)?;
    Ok(WorldInspectSnapshotArgs {
        path,
        json,
        sandbox: policy.sandbox,
    })
}

pub(crate) fn parse_world_serve(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<WorldServeArgs, CliError> {
    let mut bind = DEFAULT_WORLD_BIND.to_string();
    let mut allow_non_loopback = false;
    let mut token = None;
    let mut allow_origins = Vec::new();
    let mut sleigh_dir = None;
    let mut cache_dir = None;
    let mut static_dir = None;
    let mut wasm = None;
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
                "--bind" => bind = take_val(flag, inline, &mut iter)?,
                "--allow-non-loopback" => {
                    allow_non_loopback =
                        parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--token" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    if raw.trim().is_empty() {
                        return Err(CliError::usage("--token must not be empty"));
                    }
                    token = Some(raw);
                }
                "--allow-origin" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    if raw.trim().is_empty() {
                        return Err(CliError::usage("--allow-origin must not be empty"));
                    }
                    allow_origins.push(raw);
                }
                "--sleigh-dir" | "--isa-dir" => {
                    sleigh_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--cache-dir" | "--cache" | "--isa-cache-dir" => {
                    cache_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--static-dir" => {
                    static_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--wasm" => {
                    wasm = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for world serve"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    let spec = Some(PathBuf::from(take_positional(&mut it, "spec")?));
    reject_extra(&mut it)?;
    Ok(WorldServeArgs {
        spec,
        bind,
        allow_non_loopback,
        token,
        allow_origins,
        sleigh_dir,
        cache_dir,
        static_dir,
        wasm,
        no_decompile: policy.decompile == DecompilePolicy::Forbidden,
        json,
        sandbox: policy.sandbox,
    })
}

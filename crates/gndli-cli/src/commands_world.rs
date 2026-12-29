// SPDX-License-Identifier: MIT OR Apache-2.0
//! Command handlers for `gndli world` (`run`, `status`, `inspect-snapshot`, `serve`).

#![forbid(unsafe_code)]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use gndli_agent::gndli_system::{WorldRunReport, WorldSnapshot, WorldStatus};
use gndli_agent::session_world::{WorldIsaCache, load_world_from_spec_with_cache};
use gndli_agent::{MAX_LOAD_BYTES, SandboxMode};
use serde::Serialize;

use crate::args::{
    WorldCommand, WorldInspectSnapshotArgs, WorldRunArgs, WorldServeArgs, WorldStatusArgs,
    resolve_sleigh_dir_for,
};
use crate::commands::read_regular_file_bounded_checked;
use crate::error::CliError;
use crate::fs_safe::write_file_atomic_no_symlink;
use crate::obs::ObsSupport;
use crate::web_srv::DEFAULT_STATIC_DIR;
use crate::world_srv::{WORLD_TOKEN_ENV, WorldServer, WorldServerConfig};

/// Maximum serialized `WorldSnapshot` file size accepted on disk (`512 MiB`).
const MAX_WORLD_SNAPSHOT_FILE_BYTES: usize = 512 * 1024 * 1024;

#[derive(Serialize)]
struct WorldRunOutput {
    ok: bool,
    spec: String,
    quanta_requested: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    report: Option<WorldRunReport>,
    status: WorldStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    saved_snapshot: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    saved_bytes: Option<usize>,
}

#[derive(Serialize)]
struct WorldStatusOutput {
    ok: bool,
    spec: String,
    status: WorldStatus,
}

#[derive(Serialize)]
struct WorldInspectOutput {
    ok: bool,
    path: String,
    bytes: usize,
    blake3: String,
    valid: bool,
}

#[derive(Serialize)]
struct WorldServeOutput {
    status: &'static str,
    bind: String,
    world_api: String,
    world_ui: Option<String>,
}

/// Dispatch a parsed [`WorldCommand`].
pub(crate) fn cmd_world<W: Write>(cmd: &WorldCommand, out: &mut W) -> Result<(), CliError> {
    match cmd {
        WorldCommand::Run(args) => cmd_world_run(args, out),
        WorldCommand::Status(args) => cmd_world_status(args, out),
        WorldCommand::InspectSnapshot(args) => cmd_world_inspect_snapshot(args, out),
        WorldCommand::Serve(args) => cmd_world_serve(args, out),
    }
}

fn read_spec_text(path: &Path, sandbox: SandboxMode) -> Result<String, CliError> {
    let bytes = read_regular_file_bounded_checked(path, MAX_LOAD_BYTES, sandbox)?;
    String::from_utf8(bytes).map_err(|err| {
        CliError::usage(format!(
            "world spec `{}` is not valid UTF-8: {err}",
            path.display()
        ))
    })
}

fn cmd_world_run<W: Write>(args: &WorldRunArgs, out: &mut W) -> Result<(), CliError> {
    if args.save_snapshot.is_some() {
        args.sandbox.check_host_write("--save-snapshot")?;
    }
    args.obs.check_sandbox(args.sandbox)?;
    ObsSupport::WORLD_RUN.validate(
        &args.obs,
        "gndli world run",
        false,
        "use `gndli emu` or `gndli sys` for observability and Lua scripting",
    )?;
    let spec_text = read_spec_text(&args.spec, args.sandbox)?;
    let sleigh_dir = resolve_sleigh_dir_for(args.sleigh_dir.as_deref(), args.sandbox);
    let mut cache = WorldIsaCache::with_sandbox(sleigh_dir, args.cache_dir.clone(), args.sandbox);
    let mut world = load_world_from_spec_with_cache(&spec_text, &mut cache)?;

    if let Some(ref load_path) = args.load_snapshot {
        let snap_bytes = read_regular_file_bounded_checked(
            load_path,
            MAX_WORLD_SNAPSHOT_FILE_BYTES,
            args.sandbox,
        )?;
        let snap = WorldSnapshot::from_bytes(&snap_bytes).map_err(|err| {
            CliError::runtime(format!(
                "failed to decode world snapshot `{}`: {err}",
                load_path.display()
            ))
        })?;
        world.restore(&snap).map_err(|err| {
            CliError::runtime(format!(
                "failed to restore world snapshot `{}`: {err}",
                load_path.display()
            ))
        })?;
    }

    let report = if args.quanta > 0 {
        world.start_world();
        Some(
            world
                .run_quanta(args.quanta)
                .map_err(|err| CliError::runtime(format!("world execution failed: {err}")))?,
        )
    } else {
        None
    };

    let mut saved_snapshot = None;
    let mut saved_bytes = None;
    if let Some(ref save_path) = args.save_snapshot {
        let snap = world
            .snapshot()
            .map_err(|err| CliError::runtime(format!("failed to capture world snapshot: {err}")))?;
        let encoded = snap.to_bytes().map_err(|err| {
            CliError::runtime(format!("failed to serialize world snapshot: {err}"))
        })?;
        write_file_atomic_no_symlink(save_path, &encoded)?;
        saved_snapshot = Some(save_path.display().to_string());
        saved_bytes = Some(encoded.len());
    }

    let status = world.status();
    if args.json {
        let payload = WorldRunOutput {
            ok: true,
            spec: args.spec.display().to_string(),
            quanta_requested: args.quanta,
            report,
            status,
            saved_snapshot,
            saved_bytes,
        };
        serde_json::to_writer_pretty(&mut *out, &payload)?;
        writeln!(out)?;
    } else {
        writeln!(out, "spec:       {}", args.spec.display())?;
        if let Some(ref rep) = report {
            writeln!(
                out,
                "run:        quanta={} exit={:?} forwarded={}",
                rep.quanta_executed, rep.exit, rep.switch_forwarded
            )?;
        } else {
            writeln!(out, "run:        quanta=0 (skipped)")?;
        }
        write_status_text(&status, out)?;
        if let (Some(path), Some(bytes)) = (&saved_snapshot, saved_bytes) {
            writeln!(out, "snapshot:   {path} ({bytes} bytes)")?;
        }
    }
    out.flush()?;
    Ok(())
}

fn cmd_world_status<W: Write>(args: &WorldStatusArgs, out: &mut W) -> Result<(), CliError> {
    let spec_text = read_spec_text(&args.spec, args.sandbox)?;
    let sleigh_dir = resolve_sleigh_dir_for(args.sleigh_dir.as_deref(), args.sandbox);
    let mut cache = WorldIsaCache::with_sandbox(sleigh_dir, args.cache_dir.clone(), args.sandbox);
    let world = load_world_from_spec_with_cache(&spec_text, &mut cache)?;
    let status = world.status();
    if args.json {
        let payload = WorldStatusOutput {
            ok: true,
            spec: args.spec.display().to_string(),
            status,
        };
        serde_json::to_writer_pretty(&mut *out, &payload)?;
        writeln!(out)?;
    } else {
        writeln!(out, "spec:       {}", args.spec.display())?;
        write_status_text(&status, out)?;
    }
    out.flush()?;
    Ok(())
}

fn write_status_text<W: Write>(status: &WorldStatus, out: &mut W) -> Result<(), CliError> {
    writeln!(
        out,
        "state:      stopped={} now_ps={} quantum_ps={}",
        status.stopped, status.now_ps, status.quantum_ps
    )?;
    writeln!(
        out,
        "topology:   machines={} user_nodes={} switches={} links={} ipc={}",
        status.machines.len(),
        status.user_nodes.len(),
        status.switches.len(),
        status.net_links.len(),
        status.ipc_channels.len()
    )?;
    let short_digest = &status.digest_hex[..status.digest_hex.len().min(16)];
    writeln!(out, "digest:     {short_digest}")?;
    for machine in &status.machines {
        writeln!(
            out,
            "  machine {} (paused={}, chips={}, clusters={})",
            machine.name,
            machine.paused,
            machine.chips.len(),
            machine.clusters.len()
        )?;
        for chip in &machine.chips {
            writeln!(
                out,
                "    chip {} ({}, arch={}, pc={:#x}, icount={}, state={:?})",
                chip.id.0, chip.name, chip.arch, chip.pc, chip.icount, chip.state
            )?;
        }
    }
    Ok(())
}

fn cmd_world_inspect_snapshot<W: Write>(
    args: &WorldInspectSnapshotArgs,
    out: &mut W,
) -> Result<(), CliError> {
    let bytes =
        read_regular_file_bounded_checked(&args.path, MAX_WORLD_SNAPSHOT_FILE_BYTES, args.sandbox)?;
    let _snap = WorldSnapshot::from_bytes(&bytes).map_err(|err| {
        CliError::runtime(format!(
            "invalid world snapshot `{}`: {err}",
            args.path.display()
        ))
    })?;
    let digest = blake3::hash(&bytes).to_hex().to_string();
    let payload = WorldInspectOutput {
        ok: true,
        path: args.path.display().to_string(),
        bytes: bytes.len(),
        blake3: digest,
        valid: true,
    };
    if args.json {
        serde_json::to_writer_pretty(&mut *out, &payload)?;
        writeln!(out)?;
    } else {
        writeln!(out, "snapshot:   {}", payload.path)?;
        writeln!(out, "bytes:      {}", payload.bytes)?;
        writeln!(out, "blake3:     {}", payload.blake3)?;
        writeln!(out, "valid:      {}", payload.valid)?;
    }
    out.flush()?;
    Ok(())
}

fn resolve_world_token(cli_token: Option<&str>) -> Result<Option<String>, CliError> {
    if let Some(tok) = cli_token {
        return Ok(Some(tok.to_string()));
    }
    match std::env::var(WORLD_TOKEN_ENV) {
        Ok(val) if !val.trim().is_empty() => Ok(Some(val)),
        Ok(_) | Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => Err(CliError::usage(format!(
            "{WORLD_TOKEN_ENV} must be valid UTF-8"
        ))),
    }
}

pub(crate) fn cmd_world_serve<W: Write>(
    args: &WorldServeArgs,
    out: &mut W,
) -> Result<(), CliError> {
    if args.sandbox.is_secure() {
        return Err(CliError::runtime(
            "sandbox violation: gndli world serve is forbidden in --secure mode",
        ));
    }
    let Some(ref spec_path) = args.spec else {
        return Err(CliError::usage("missing required argument <spec>"));
    };
    let spec_text = read_spec_text(spec_path, args.sandbox)?;
    let bearer_token = resolve_world_token(args.token.as_deref())?;
    let sleigh_dir = resolve_sleigh_dir_for(args.sleigh_dir.as_deref(), args.sandbox);
    let static_dir = match &args.static_dir {
        Some(explicit) => Some(explicit.clone()),
        None => {
            let default_dir = PathBuf::from(DEFAULT_STATIC_DIR);
            default_dir.is_dir().then_some(default_dir)
        }
    };
    let cfg = WorldServerConfig {
        allow_non_loopback: args.allow_non_loopback,
        bearer_token,
        allowed_origins: args.allow_origins.clone(),
        sleigh_dir,
        cache_dir: args.cache_dir.clone(),
        static_dir,
        wasm_override: args.wasm.clone(),
        no_decompile: args.no_decompile,
        sandbox: args.sandbox,
        ..WorldServerConfig::default()
    };
    let handle = WorldServer::start(&args.bind, &spec_text, cfg)?;
    let addr = handle.local_addr();
    let api_base = format!("http://{addr}");
    let ui_url = handle.has_static_ui().then(|| format!("http://{addr}/"));
    if args.json {
        serde_json::to_writer(
            &mut *out,
            &WorldServeOutput {
                status: "listening",
                bind: addr.to_string(),
                world_api: api_base,
                world_ui: ui_url,
            },
        )?;
        writeln!(out)?;
    } else {
        writeln!(out, "world_api: {api_base}/api/world/status")?;
        if let Some(ref ui) = ui_url {
            writeln!(out, "world_ui: {ui}")?;
        }
    }
    out.flush()?;
    while handle.is_running() {
        thread::sleep(Duration::from_millis(50));
    }
    Ok(())
}

//! Handlers for `fuzz`, `serve`, `project`, DrCov export, and CLI Lua gating.

use std::fs;
use std::io::Write;
use std::path::Path;

use gndli_agent::{FuzzRunRequest, ProjectSession, SandboxMode};
#[cfg(feature = "lua")]
use gndli_agent::{LoadedLuaScript, LuaRunReport};
use gndli_loader::{LoadOptions, LoadReport};

use crate::args::resolve_sleigh_dir_for;
use crate::args_v2::{FuzzArgs, FuzzEngine, ProjectAction, ServeTarget};
use crate::commands::{cmd_collab, cmd_info, cmd_web, read_regular_file_bounded_checked};
use crate::commands_agent::cmd_mcp;
use crate::commands_ext::cmd_fuzz_libafl;
use crate::commands_source::{
    SourceAuditCmdArgs, SourceMountCmdArgs, cmd_project_source_audit, cmd_project_source_list,
    cmd_project_source_mount, cmd_project_source_unmount,
};
use crate::drcov::{DrCovModule, blocks_from_ranges, write_drcov_v2};
use crate::dto::CheckDocsOutput;
use crate::error::CliError;
use crate::fs_safe::write_file_atomic_no_symlink;
use crate::obs::check_lua_sandbox_policy;

fn write_json<W: Write, T: serde::Serialize>(out: &mut W, value: &T) -> Result<(), CliError> {
    serde_json::to_writer_pretty(&mut *out, value)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

/// Target metadata for writing a DrCov v2 coverage file.
pub(crate) struct DrcovWriteSpec<'a> {
    pub(crate) session: &'a ProjectSession,
    pub(crate) binary: &'a Path,
    pub(crate) report: &'a LoadReport,
    pub(crate) load_bias: u64,
    pub(crate) entry_override: Option<u64>,
}

/// Write a standard DrCov v2 coverage file from explicit executed address ranges.
pub(crate) fn write_session_drcov_ranges(
    spec: &DrcovWriteSpec<'_>,
    ranges: &[(u64, u64)],
    dest: &Path,
) -> Result<usize, CliError> {
    let view = spec.session.view()?;
    let mut min_base = u64::MAX;
    let mut max_end = 0u64;
    for seg in view.segments() {
        min_base = min_base.min(seg.range.start);
        max_end = max_end.max(seg.range.end);
    }
    if min_base == u64::MAX {
        min_base = spec.report.base_addr;
        max_end = spec.report.base_addr.saturating_add(1);
    }
    let base = min_base.saturating_add(spec.load_bias);
    let end = max_end.saturating_add(spec.load_bias);
    let entry = spec.entry_override.unwrap_or_else(|| {
        spec.report
            .entry_points
            .first()
            .map_or(base, |a| a.offset.saturating_add(spec.load_bias))
    });
    let modules = vec![DrCovModule {
        id: 0,
        base,
        end,
        entry,
        path: spec.binary.display().to_string(),
    }];
    let blocks = blocks_from_ranges(ranges, &modules);
    let mut buf = Vec::new();
    write_drcov_v2(&modules, &blocks, &mut buf)?;
    write_file_atomic_no_symlink(dest, &buf)?;
    Ok(blocks.len())
}

/// Write a standard DrCov v2 coverage file from `session`'s recorded trace ranges.
pub(crate) fn write_session_drcov(
    session: &ProjectSession,
    binary: &Path,
    report: &LoadReport,
    dest: &Path,
) -> Result<usize, CliError> {
    let ranges = session.executed_block_ranges()?;
    write_session_drcov_ranges(
        &DrcovWriteSpec {
            session,
            binary,
            report,
            load_bias: 0,
            entry_override: None,
        },
        &ranges,
        dest,
    )
}

pub(crate) fn cmd_fuzz<W: Write, E: Write>(
    args: &FuzzArgs,
    out: &mut W,
    err: &mut E,
) -> Result<(), CliError> {
    if args.jit {
        args.sandbox.check_jit()?;
    }
    if args.engine == FuzzEngine::LibAfl {
        return cmd_fuzz_libafl(args, out, err);
    }
    reject_libafl_only_fuzz_flags(args)?;
    let session = ProjectSession::with_paths(
        resolve_sleigh_dir_for(args.sleigh_dir.as_deref(), args.sandbox),
        args.cache.clone(),
    );
    session.set_sandbox_mode(args.sandbox)?;
    let (_report, _isa_loaded, _note) =
        session.load_binary_file(&args.binary, &LoadOptions::default(), true)?;
    let req = FuzzRunRequest {
        entry: args.entry,
        stop_at: args.stop_at.clone(),
        input_at: args.input_at,
        input_max_len: args.input_max_len,
        max_iters: args.max_iters,
        max_insns_per_iter: args.max_insns,
        seed: args.seed,
        use_jit: args.jit,
        from_snapshot: args.from_snapshot.clone(),
        at: args.at,
        run_until: args.run_until,
        input_len_reg: args.input_len_reg.clone(),
        enable_cmplog: args.enable_cmplog,
        enable_splice: args.enable_splice,
        stop_on_first_crash: args.stop_on_crash,
    };
    let summary = session.fuzz_run(&req)?;
    if args.json {
        write_json(out, &summary)
    } else {
        writeln!(
            out,
            "iters={} edges={} crashes={} timeouts={} sanitizers={} corpus={} insns={}",
            summary.iters,
            summary.unique_edges,
            summary.crashes,
            summary.timeouts,
            summary.sanitizers,
            summary.corpus_len,
            summary.total_insns
        )?;
        for sample in &summary.samples {
            writeln!(
                out,
                "  [{}] iter={} addr={} hex={} ({})",
                sample.outcome, sample.iter, sample.addr, sample.input_hex, sample.detail
            )?;
        }
        out.flush()?;
        Ok(())
    }
}

pub(crate) fn cmd_serve<W: Write>(target: &ServeTarget, out: &mut W) -> Result<(), CliError> {
    match target {
        ServeTarget::Mcp(args) => cmd_mcp(args, out),
        ServeTarget::Collab(args) => cmd_collab(args, out),
        ServeTarget::Web(args) => cmd_web(args, out),
        ServeTarget::World(args) => crate::commands_world::cmd_world_serve(args, out),
        ServeTarget::Daemon(args) => crate::commands_w2::cmd_serve_daemon(args, out),
    }
}

pub(crate) fn cmd_project<W: Write>(action: &ProjectAction, out: &mut W) -> Result<(), CliError> {
    match action {
        ProjectAction::Info(args) => cmd_info(args, out),
        ProjectAction::SourceMount {
            binary,
            root,
            id,
            role,
            license,
            path_remap,
            project,
            json,
            sandbox,
        } => cmd_project_source_mount(
            &SourceMountCmdArgs {
                binary,
                root,
                id: id.as_deref(),
                role,
                license,
                path_remap,
                project: project.as_deref(),
                json: *json,
                sandbox: *sandbox,
            },
            out,
        ),
        ProjectAction::SourceList {
            project,
            exclude_roles,
            json,
            sandbox,
        } => cmd_project_source_list(project, exclude_roles, *json, *sandbox, out),
        ProjectAction::SourceUnmount {
            project,
            id,
            json,
            sandbox,
        } => cmd_project_source_unmount(project, id, *json, *sandbox, out),
        ProjectAction::Annotate(args) => crate::commands_w2::cmd_project_annotate(args, out),
        ProjectAction::Vcs(args) => crate::commands_vcs::cmd_project_vcs(args, out),
        ProjectAction::Index(args) => crate::commands_vcs::cmd_project_index(args, out),
        ProjectAction::Check(args) => crate::commands_vcs::cmd_project_check(args, out),
        ProjectAction::CheckDocs {
            path,
            update,
            json,
            sandbox,
        } => {
            if *update {
                sandbox.check_host_write("--update")?;
                if let Ok(meta) = fs::symlink_metadata(path)
                    && meta.file_type().is_symlink()
                {
                    return Err(CliError::runtime(format!(
                        "sandbox violation: refusing to overwrite symlink `{}`",
                        path.display()
                    )));
                }
            }
            let raw = read_regular_file_bounded_checked(path, 4 * 1024 * 1024, *sandbox)?;
            let text = String::from_utf8(raw)
                .map_err(|_err| CliError::runtime("CLI docs file must be valid UTF-8"))?;
            let missing = crate::docs_gen::missing_subcommand_sections(&text);
            let missing_names: Vec<&str> = missing.iter().map(|(name, _)| *name).collect();
            if *update && !missing_names.is_empty() {
                let (updated, added) = crate::docs_gen::sync_cli_docs(&text);
                write_file_atomic_no_symlink(path, updated.as_bytes())?;
                if *json {
                    return write_json(
                        out,
                        &CheckDocsOutput {
                            path: path.display().to_string(),
                            ok: true,
                            updated: true,
                            added,
                            missing: Vec::new(),
                        },
                    );
                }
                writeln!(
                    out,
                    "updated {} (+{added} subcommand section(s))",
                    path.display()
                )?;
                out.flush()?;
                return Ok(());
            }
            if !missing_names.is_empty() {
                return Err(CliError::runtime(format!(
                    "CLI docs `{}` missing subcommand section(s): {}",
                    path.display(),
                    missing_names.join(", ")
                )));
            }
            if *json {
                write_json(
                    out,
                    &CheckDocsOutput {
                        path: path.display().to_string(),
                        ok: true,
                        updated: false,
                        added: 0,
                        missing: Vec::new(),
                    },
                )
            } else {
                writeln!(
                    out,
                    "ok: {} covers all {} subcommands",
                    path.display(),
                    crate::args::ALL_SUBCOMMANDS.len()
                )?;
                out.flush()?;
                Ok(())
            }
        }
        ProjectAction::SourceAudit {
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
            sandbox,
        } => cmd_project_source_audit(
            &SourceAuditCmdArgs {
                binary,
                root,
                func: func.as_deref(),
                path_remap,
                exclude_roles,
                r8_mapping: r8_mapping.as_deref(),
                supply_chain: supply_chain.as_deref(),
                sleigh_dir: sleigh_dir.as_deref(),
                cache: cache.as_deref(),
                tiers,
                json: *json,
                sandbox: *sandbox,
            },
            out,
        ),
        ProjectAction::Workspace(args) => crate::commands_ws::cmd_project_workspace(args, out),
    }
}

fn reject_libafl_only_fuzz_flags(args: &FuzzArgs) -> Result<(), CliError> {
    let mut unsupported: Vec<&'static str> = Vec::new();
    if args.timeout_ms_set {
        unsupported.push("--timeout-ms");
    }
    if !args.seed_hex.is_empty() {
        unsupported.push("--seed-hex");
    }
    if !args.token_hex.is_empty() {
        unsupported.push("--token-hex");
    }
    if !args.enable_calibration {
        unsupported.push("--no-calibration");
    }
    if args.enable_colorization {
        unsupported.push("--colorization");
    }
    if !args.enable_tokens {
        unsupported.push("--no-tokens");
    }
    if args.power_schedule_set {
        unsupported.push("--power-schedule");
    }
    if args.corpus_dir.is_some() {
        unsupported.push("--corpus-dir");
    }
    if args.crashes_dir.is_some() {
        unsupported.push("--crashes-dir");
    }
    if !unsupported.is_empty() {
        return Err(CliError::usage(format!(
            "option(s) {} require `--engine libafl` and are not supported by `--engine builtin`",
            unsupported.join(", ")
        )));
    }
    Ok(())
}

pub(crate) fn check_lua_cli_allowed(
    label: &str,
    has_lua_dir: bool,
    sandbox: SandboxMode,
) -> Result<(), CliError> {
    check_lua_sandbox_policy(has_lua_dir, sandbox)?;
    #[cfg(not(feature = "lua"))]
    {
        Err(CliError::runtime(format!(
            "Lua script `{label}` requires building `gndli` with `--features lua` (or `--features lua-jit`)"
        )))
    }
    #[cfg(feature = "lua")]
    {
        let _checked = label;
        Ok(())
    }
}

#[cfg(feature = "lua")]
pub(crate) fn load_cli_lua_script(
    obs: &crate::obs::EmuObservabilityFlags,
    has_gdb: bool,
    sandbox: SandboxMode,
) -> Result<Option<LoadedLuaScript>, CliError> {
    if !obs.has_lua() {
        return Ok(None);
    }
    if has_gdb {
        return Err(CliError::runtime(
            "--lua/--lua-script cannot be combined with --gdb",
        ));
    }
    if let Some(ref path) = obs.lua_script {
        return Ok(Some(LoadedLuaScript::from_file_with_io(
            path,
            obs.effective_lua_fuel(),
            obs.lua_io_mode(),
            sandbox,
            false,
        )?));
    }
    if let Some(ref src) = obs.lua_inline {
        return Ok(Some(LoadedLuaScript::from_source_with_io(
            Some("<inline>".to_string()),
            src.clone(),
            obs.effective_lua_fuel(),
            obs.lua_io_mode(),
            sandbox,
            false,
        )?));
    }
    Ok(None)
}

#[cfg(feature = "lua")]
pub(crate) fn write_lua_text_report<W: Write>(
    report: &LuaRunReport,
    out: &mut W,
) -> Result<(), CliError> {
    writeln!(
        out,
        "lua:     mode={} calls={} fuel={} errors={}",
        report.execution_mode,
        report.telemetry.calls,
        report.telemetry.fuel_used,
        report.telemetry.errors
    )?;
    if let Some(ref periph) = report.peripheral {
        writeln!(out, "lua_dev: {periph}")?;
    }
    if !report.userops.is_empty() {
        writeln!(out, "lua_ops: {}", report.userops.join(", "))?;
    }
    if let Some(ref stop) = report.stopped_by_hook {
        writeln!(out, "lua_stp: hook #{} at {}", stop.hook_id, stop.addr)?;
    }
    if let Some(ref ci_err) = report.code_injector_error {
        writeln!(out, "lua_err: {ci_err}")?;
    }
    if !report.output.is_empty() {
        writeln!(out, "lua_out:\n{}", report.output)?;
    }
    Ok(())
}

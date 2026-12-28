//! Handlers for Gondeli v2-Apex `G22` CLI subcommands (`patch`, `asm`, `fuzz`, `serve`, `project`).

use std::fs;
use std::io::Write;
use std::path::Path;

use gndli_agent::{FuzzRunRequest, ProjectSession, SandboxMode, parse_source_role};
#[cfg(feature = "lua")]
use gndli_agent::{LoadedLuaScript, LuaRunReport};
use gndli_loader::{LoadOptions, LoadReport};

use crate::args::resolve_sleigh_dir_for;
use crate::args_v2::{FuzzArgs, FuzzEngine, ProjectAction, ServeTarget};
use crate::commands::{cmd_collab, cmd_info, cmd_web, read_regular_file_bounded_checked};
use crate::commands_agent::cmd_mcp;
use crate::commands_ext::cmd_fuzz_libafl;
use crate::commands_source::{
    SourceMountCmdArgs, cmd_project_source_list, cmd_project_source_mount,
    cmd_project_source_unmount, parse_cli_path_remaps,
};
use crate::drcov::{DrCovModule, blocks_from_ranges, write_drcov_v2};
use crate::dto::{CheckDocsOutput, SourceAuditOutput};
use crate::error::CliError;
use crate::fs_safe::write_file_atomic_no_symlink;

fn write_json<W: Write, T: serde::Serialize>(out: &mut W, value: &T) -> Result<(), CliError> {
    serde_json::to_writer_pretty(&mut *out, value)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

/// Write a standard DrCov v2 coverage file from `session`'s recorded trace ranges.
pub(crate) fn write_session_drcov(
    session: &ProjectSession,
    binary: &Path,
    report: &LoadReport,
    dest: &Path,
) -> Result<usize, CliError> {
    let view = session.view()?;
    let mut min_base = u64::MAX;
    let mut max_end = 0u64;
    for seg in view.segments() {
        min_base = min_base.min(seg.range.start);
        max_end = max_end.max(seg.range.end);
    }
    if min_base == u64::MAX {
        min_base = report.base_addr;
        max_end = report.base_addr.saturating_add(1);
    }
    let entry = report.entry_points.first().map_or(min_base, |a| a.offset);
    let modules = vec![DrCovModule {
        id: 0,
        base: min_base,
        end: max_end,
        entry,
        path: binary.display().to_string(),
    }];
    let ranges = session.executed_block_ranges()?;
    let blocks = blocks_from_ranges(&ranges, &modules);
    let mut buf = Vec::new();
    write_drcov_v2(&modules, &blocks, &mut buf)?;
    write_file_atomic_no_symlink(dest, &buf)?;
    Ok(blocks.len())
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
            json,
            sandbox,
        } => {
            enforce_regular_and_dir(*sandbox, binary, root)?;
            let remaps = parse_cli_path_remaps(path_remap)?;
            let session = ProjectSession::with_paths(
                resolve_sleigh_dir_for(sleigh_dir.as_deref(), *sandbox),
                cache.clone(),
            );
            session.set_sandbox_mode(*sandbox)?;
            let (_rep, _, _) = session.load_binary_file(binary, &LoadOptions::default(), true)?;
            let mut excl = Vec::with_capacity(exclude_roles.len());
            for r in exclude_roles {
                excl.push(parse_source_role(r)?);
            }
            let raw_res = session.audit_sources_with_remap(
                root,
                parse_source_role("first_party")?,
                func.as_deref(),
                &excl,
                remaps,
            )?;
            let mut res: SourceAuditOutput = serde_json::from_value(raw_res)?;
            if r8_mapping.is_some() || supply_chain.is_some() {
                let sc: Option<gndli_agent::SupplyChainInput> = match supply_chain {
                    Some(p) => {
                        let raw = read_regular_file_bounded_checked(p, 16 * 1024 * 1024, *sandbox)?;
                        Some(serde_json::from_slice(&raw)?)
                    }
                    None => None,
                };
                let ext = session.audit_sources_ext_dto(
                    r8_mapping.as_deref(),
                    None,
                    &[],
                    sc.as_ref(),
                    func.as_deref(),
                    &excl,
                )?;
                res.ext = Some(ext);
            }
            if *json {
                write_json(out, &res)
            } else {
                writeln!(
                    out,
                    "audited {} file(s), {} hint(s), {} function(s) -> {} finding(s)",
                    res.files_scanned,
                    res.hints_collected,
                    res.functions_audited,
                    res.finding_count
                )?;
                out.flush()?;
                Ok(())
            }
        }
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

fn enforce_regular_and_dir(
    sandbox: SandboxMode,
    binary: &Path,
    root: &Path,
) -> Result<(), CliError> {
    sandbox.check_regular_input(binary)?;
    sandbox.check_regular_dir(root)?;
    if !root.is_dir() {
        return Err(CliError::runtime(format!(
            "source root `{}` is not a directory",
            root.display()
        )));
    }
    Ok(())
}

pub(crate) fn check_lua_cli_allowed(script: &Path, sandbox: SandboxMode) -> Result<(), CliError> {
    if sandbox.is_secure() {
        return Err(CliError::runtime(
            "sandbox violation: Lua scripting (--lua-script) is forbidden in --secure mode",
        ));
    }
    #[cfg(not(feature = "lua"))]
    {
        Err(CliError::runtime(format!(
            "Lua script `{}` requires building `gndli` with `--features lua` (or `--features lua-jit`)",
            script.display()
        )))
    }
    #[cfg(feature = "lua")]
    {
        let _checked = script;
        Ok(())
    }
}

#[cfg(feature = "lua")]
pub(crate) fn load_cli_lua_script(
    script_path: Option<&Path>,
    fuel: u64,
    has_gdb: bool,
    sandbox: SandboxMode,
) -> Result<Option<LoadedLuaScript>, CliError> {
    let Some(path) = script_path else {
        return Ok(None);
    };
    if has_gdb {
        return Err(CliError::runtime(
            "--lua-script cannot be combined with --gdb",
        ));
    }
    Ok(Some(LoadedLuaScript::from_file(
        path, fuel, sandbox, false,
    )?))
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

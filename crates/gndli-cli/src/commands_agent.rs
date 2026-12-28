//! Subcommand handlers delegated to `gndli-agent`.

use std::io::{self, Write};
use std::path::{Path, PathBuf};

#[cfg(feature = "lua")]
use gndli_agent::LuaRunReport;
use gndli_agent::session_gate::FleetDirResultDto;
use gndli_agent::{
    AgentWorkspace, EmuRunRequest, HARD_MAX_BYTES, McpServer, ProjectSession, PromotionConfig,
    ResponseBudget, SandboxMode, encode_hex, findings_sarif, format_hex_addr,
};
use gndli_core::{Address, FuncId, Perms};
use gndli_loader::LoadOptions;

use crate::args::{
    DecompileArgs, DecompileFormat, EmuArgs, McpArgs, QueryArgs, QueryFormat, QueryMode,
    VerifyArgs, resolve_sleigh_dir_for,
};
use crate::cli_version;
use crate::commands::read_regular_file_bounded_checked;
pub(crate) use crate::commands_disasm::cmd_disasm;
use crate::commands_v2::{check_lua_cli_allowed, write_session_drcov};
#[cfg(feature = "lua")]
use crate::commands_v2::{load_cli_lua_script, write_lua_text_report};
use crate::dto::{
    CweScanOutput, DecompileAllOutput, DecompileFuncOutput, DecompileFuncOwnedDto,
    DecompileMetricsDto, EmuJsonOutput, ExportCFilesOutput, ExportCInlineOutput, ExportF0Dto,
    ExportRsFilesOutput, ExportRsInlineOutput, FuncErrorDto, GndqlOutput, GndqlRelationDto,
    HexRangePairDto, QueryFindingDto, SourceMapEntryDto, SymbexTargetOutput,
};
use crate::error::CliError;
use crate::fs_safe::{ensure_dir_no_symlink, write_file_atomic_no_symlink};
use crate::obs::emit_gdb_bound;

fn new_session(
    sleigh_dir: Option<&Path>,
    cache: Option<&Path>,
    sandbox: SandboxMode,
) -> Result<ProjectSession, CliError> {
    let session = ProjectSession::with_paths(
        resolve_sleigh_dir_for(sleigh_dir, sandbox),
        cache.map(PathBuf::from),
    );
    session.set_sandbox_mode(sandbox)?;
    Ok(session)
}

/// RAII guard flushing an attached `PackedShardCache` when exiting a non-secure CLI command.
pub(crate) struct LiftCacheFlushGuard<'a> {
    session: &'a ProjectSession,
    flush_on_drop: bool,
}

impl<'a> LiftCacheFlushGuard<'a> {
    pub(crate) fn attach(
        session: &'a ProjectSession,
        lift_cache_dir: Option<&Path>,
        sandbox: SandboxMode,
    ) -> Result<Self, CliError> {
        let Some(dir) = lift_cache_dir else {
            return Ok(Self {
                session,
                flush_on_drop: false,
            });
        };
        session.set_lift_cache_dir(Some(dir.to_path_buf()))?;
        Ok(Self {
            session,
            flush_on_drop: !sandbox.is_secure(),
        })
    }
}

impl Drop for LiftCacheFlushGuard<'_> {
    fn drop(&mut self) {
        if self.flush_on_drop
            && let Err(err) = self.session.save_lift_cache()
        {
            tracing::warn!("failed to flush packed lift cache: {err}");
        }
    }
}

fn load_into_session(
    binary: &Path,
    sleigh_dir: Option<&Path>,
    cache: Option<&Path>,
    sandbox: SandboxMode,
) -> Result<(ProjectSession, gndli_loader::LoadReport), CliError> {
    let session = new_session(sleigh_dir, cache, sandbox)?;
    let (report, _isa_loaded, _note) =
        session.load_binary_file(binary, &LoadOptions::default(), true)?;
    Ok((session, report))
}

fn write_json<W: Write, T: serde::Serialize>(out: &mut W, value: &T) -> Result<(), CliError> {
    serde_json::to_writer_pretty(&mut *out, value)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

pub(crate) fn cmd_decompile<W: Write>(args: &DecompileArgs, out: &mut W) -> Result<(), CliError> {
    let action = match args.format {
        DecompileFormat::ExportC => "export-c",
        DecompileFormat::ExportRs => "export-rs",
        DecompileFormat::C | DecompileFormat::Rs | DecompileFormat::Json => "decompile",
    };
    args.decompile_policy.check(action)?;
    let (session, _report) = load_into_session(
        &args.binary,
        args.sleigh_dir.as_deref(),
        args.cache.as_deref(),
        args.sandbox,
    )?;
    let _lift_cache =
        LiftCacheFlushGuard::attach(&session, args.lift_cache_dir.as_deref(), args.sandbox)?;
    session.set_static_stdlib_mode(args.static_stdlib_mode)?;
    for archive in &args.type_archives {
        let _stats = session.import_type_archive_file(archive, None)?;
    }

    if args.format == DecompileFormat::ExportC {
        return cmd_export_c(&session, args, out);
    }
    if args.format == DecompileFormat::ExportRs {
        return cmd_export_rs(&session, args, out);
    }

    let emit_json = args.json || args.format == DecompileFormat::Json;
    let use_rs = args.format == DecompileFormat::Rs;

    if !args.func.eq_ignore_ascii_case("all") {
        let frec = session.resolve_function(&args.func)?;
        let dec = session.decompile_function(frec.id)?;
        if emit_json {
            let code = if use_rs { &dec.rs_code } else { &dec.c_code };
            let metrics = DecompileMetricsDto {
                loc: dec.metrics.loc,
                goto_count: dec.metrics.goto_count,
                cyclomatic_complexity: dec.metrics.cyclomatic_complexity,
                cast_count: dec.metrics.cast_count,
                void_ptr_deref_count: dec.metrics.void_ptr_deref_count,
                spurious_abi_temp_ratio: dec.metrics.spurious_abi_temp_ratio,
                collapsed_empty: dec.metrics.collapsed_empty,
            };
            let source_map = dec
                .source_map
                .spans
                .iter()
                .map(|sp| SourceMapEntryDto(sp.line, format_hex_addr(sp.addr.offset)))
                .collect();
            let dto = DecompileFuncOutput {
                func: &frec.name,
                entry: format_hex_addr(frec.entry.offset),
                format: if use_rs { "rs" } else { "c" },
                trivial_kind: dec.trivial_kind.clone(),
                code,
                metrics,
                source_map,
            };
            return write_json(out, &dto);
        }
        let code = if use_rs { &dec.rs_code } else { &dec.c_code };
        writeln!(out, "{code}")?;
        out.flush()?;
        return Ok(());
    }

    let view = session.view()?;
    let mut targets: Vec<(Address, FuncId, String)> = view
        .functions()
        .filter(|f| {
            view.segment_at(f.entry)
                .is_some_and(|s| s.perms.contains(Perms::EXECUTE))
        })
        .map(|f| (f.entry, f.id, f.name.clone()))
        .collect();
    targets.sort();

    let mut entries = Vec::with_capacity(targets.len());
    let mut errors = Vec::new();
    for (entry, fid, name) in targets {
        match session.decompile_function(fid) {
            Ok(dec) => {
                if emit_json {
                    let code = if use_rs { &dec.rs_code } else { &dec.c_code };
                    let metrics = DecompileMetricsDto {
                        loc: dec.metrics.loc,
                        goto_count: dec.metrics.goto_count,
                        cyclomatic_complexity: dec.metrics.cyclomatic_complexity,
                        cast_count: dec.metrics.cast_count,
                        void_ptr_deref_count: dec.metrics.void_ptr_deref_count,
                        spurious_abi_temp_ratio: dec.metrics.spurious_abi_temp_ratio,
                        collapsed_empty: dec.metrics.collapsed_empty,
                    };
                    let source_map = dec
                        .source_map
                        .spans
                        .iter()
                        .map(|sp| SourceMapEntryDto(sp.line, format_hex_addr(sp.addr.offset)))
                        .collect();
                    entries.push(DecompileFuncOwnedDto {
                        func: name,
                        entry: format_hex_addr(entry.offset),
                        format: if use_rs { "rs" } else { "c" },
                        trivial_kind: dec.trivial_kind.clone(),
                        code: code.clone(),
                        metrics,
                        source_map,
                    });
                } else {
                    let code = if use_rs { &dec.rs_code } else { &dec.c_code };
                    writeln!(out, "// {name} @ {}", format_hex_addr(entry.offset))?;
                    writeln!(out, "{code}\n")?;
                }
            }
            Err(err) => {
                errors.push(FuncErrorDto {
                    func: name,
                    entry: format_hex_addr(entry.offset),
                    error: err.to_string(),
                });
            }
        }
    }

    if emit_json {
        write_json(
            out,
            &DecompileAllOutput {
                binary: args.binary.display().to_string(),
                format: if use_rs { "rs" } else { "c" },
                functions: entries,
                errors,
            },
        )
    } else {
        for err in &errors {
            writeln!(out, "// error: {} ({}): {}", err.func, err.entry, err.error)?;
        }
        out.flush()?;
        Ok(())
    }
}

fn cmd_export_c<W: Write>(
    session: &ProjectSession,
    args: &DecompileArgs,
    out: &mut W,
) -> Result<(), CliError> {
    let tu = session.export_c(args.prefix.clone())?;
    let header_digest = encode_hex(blake3::hash(tu.header.as_bytes()).as_bytes());
    let source_digest = encode_hex(blake3::hash(tu.source.as_bytes()).as_bytes());
    let f0 = ExportF0Dto {
        total: tu.accounting.entries.len(),
        exported: tu.accounting.exported_count(),
        exempt: tu.accounting.exempt_count(),
    };

    if let Some(out_dir) = &args.out {
        ensure_dir_no_symlink(out_dir)?;
        let header_path = out_dir.join("gndli_export.h");
        let source_path = out_dir.join("gndli_export.c");
        write_file_atomic_no_symlink(&header_path, tu.header.as_bytes())?;
        write_file_atomic_no_symlink(&source_path, tu.source.as_bytes())?;
        if args.json {
            return write_json(
                out,
                &ExportCFilesOutput {
                    header_path: header_path.display().to_string(),
                    source_path: source_path.display().to_string(),
                    header_bytes: tu.header.len(),
                    source_bytes: tu.source.len(),
                    header_digest,
                    source_digest,
                    f0,
                },
            );
        }
        writeln!(out, "wrote {}", header_path.display())?;
        writeln!(out, "wrote {}", source_path.display())?;
        writeln!(
            out,
            "f0: exported={} exempt={} total={}",
            f0.exported, f0.exempt, f0.total
        )?;
        out.flush()?;
        return Ok(());
    }

    if args.json {
        write_json(
            out,
            &ExportCInlineOutput {
                header_bytes: tu.header.len(),
                source_bytes: tu.source.len(),
                header_digest,
                source_digest,
                header: &tu.header,
                source: &tu.source,
                f0,
            },
        )
    } else {
        writeln!(out, "/* === gndli_export.h === */\n{}", tu.header)?;
        writeln!(out, "/* === gndli_export.c === */\n{}", tu.source)?;
        out.flush()?;
        Ok(())
    }
}

fn cmd_export_rs<W: Write>(
    session: &ProjectSession,
    args: &DecompileArgs,
    out: &mut W,
) -> Result<(), CliError> {
    let tu = session.export_rs(args.prefix.clone(), None)?;
    let source_digest = encode_hex(blake3::hash(tu.source.as_bytes()).as_bytes());
    let f0 = ExportF0Dto {
        total: tu.accounting.entries.len(),
        exported: tu.accounting.exported_count(),
        exempt: tu.accounting.exempt_count(),
    };

    if let Some(out_dir) = &args.out {
        ensure_dir_no_symlink(out_dir)?;
        let source_path = out_dir.join("gndli_export.rs");
        write_file_atomic_no_symlink(&source_path, tu.source.as_bytes())?;
        if args.json {
            return write_json(
                out,
                &ExportRsFilesOutput {
                    edition: "2024",
                    source_path: source_path.display().to_string(),
                    source_bytes: tu.source.len(),
                    source_digest,
                    f0,
                },
            );
        }
        writeln!(out, "wrote {}", source_path.display())?;
        writeln!(
            out,
            "f0: exported={} exempt={} total={}",
            f0.exported, f0.exempt, f0.total
        )?;
        out.flush()?;
        return Ok(());
    }

    if args.json {
        write_json(
            out,
            &ExportRsInlineOutput {
                edition: "2024",
                source_bytes: tu.source.len(),
                source_digest,
                source: &tu.source,
                f0,
            },
        )
    } else {
        writeln!(out, "{}", tu.source)?;
        out.flush()?;
        Ok(())
    }
}

pub(crate) fn cmd_emu<W: Write, E: Write>(
    args: &EmuArgs,
    out: &mut W,
    err: &mut E,
) -> Result<(), CliError> {
    if args.jit {
        args.sandbox.check_jit()?;
    }
    if let Some(ref script) = args.obs.lua_script {
        check_lua_cli_allowed(script, args.sandbox)?;
    }
    if args.gdb.is_some() && args.sandbox.is_secure() {
        return Err(CliError::runtime(
            "sandbox violation: --gdb TCP listener is forbidden in --secure mode",
        ));
    }
    if args.obs.drcov.is_some() {
        args.sandbox.check_host_write("--drcov")?;
    }
    if let Some(ref atk) = args.obs.attack {
        if !matches!(
            atk.as_str(),
            "none"
                | "rowhammer"
                | "weakmem"
                | "glitch"
                | "ct"
                | "spectre"
                | "speculation"
                | "dma-toctou"
                | "stale-iotlb"
                | "revizor"
        ) {
            return Err(CliError::usage(format!(
                "--attack `{atk}` is not executed by `gndli emu` CLI (supported: none, rowhammer, weakmem, glitch, ct, spectre, dma-toctou, stale-iotlb, revizor)"
            )));
        }
        if matches!(atk.as_str(), "ct" | "revizor") && args.obs.taint_regs.is_empty() {
            return Err(CliError::usage(format!(
                "--attack `{atk}` requires at least one `--taint-reg <REG>` secret register"
            )));
        }
        if atk != "none" && args.gdb.is_some() {
            return Err(CliError::usage(format!(
                "--attack `{atk}` cannot be combined with `--gdb`"
            )));
        }
    }
    #[cfg(feature = "lua")]
    let loaded_lua = load_cli_lua_script(
        args.obs.lua_script.as_deref(),
        args.obs.effective_lua_fuel(),
        args.gdb.is_some(),
        args.sandbox,
    )?;
    let (session, report) = load_into_session(
        &args.binary,
        args.sleigh_dir.as_deref(),
        args.cache.as_deref(),
        args.sandbox,
    )?;
    let trace_enabled = args.obs.trace_blocks
        || args.obs.dump_blocks
        || args.obs.frontiers
        || args.obs.ltrace
        || args.obs.drcov.is_some();
    let guest_argv = if args.argv.is_empty() && args.env.is_empty() {
        Vec::new()
    } else {
        let mut full = Vec::with_capacity(args.argv.len() + 1);
        full.push(args.binary.display().to_string());
        full.extend(args.argv.iter().cloned());
        full
    };
    let req = EmuRunRequest {
        entry: args.entry,
        max_insns: args.max_insns,
        reset: true,
        argv: guest_argv,
        envp: args.env.clone(),
        use_jit: args.jit,
        record_ttd: args.obs.record_ttd,
        trace_enabled,
        sanitize: args.obs.sanitize_csv(),
        alloc_mode: args.obs.alloc_mode.clone(),
        deep_alloc_detect: args.obs.deep_alloc_detect,
        alloc_fns: args.obs.alloc_fns.clone(),
        ubsan_align: args.obs.ubsan_align,
        ubsan_trap: args.obs.ubsan_trap,
        taint: args.obs.taint,
        taint_regs: args.obs.taint_regs.clone(),
        taint_sink_regs: args.obs.taint_sink_regs.clone(),
        strace: args.obs.strace.clone(),
        attack: args.obs.attack.clone(),
        jit_stats: args.obs.jit_stats,
        ..EmuRunRequest::default()
    };
    if let Some(ref bind) = args.gdb {
        let json_mode = args.json;
        let _bound =
            session.emu_serve_gdb(&req, bind, args.obs.record_ttd, |bound, is_loopback| {
                emit_gdb_bound(bound, is_loopback, json_mode, out, err)
            })?;
        return Ok(());
    }
    #[cfg(feature = "lua")]
    let mut lua_report: Option<LuaRunReport> = None;
    #[cfg(feature = "lua")]
    let summary = match loaded_lua.as_ref() {
        Some(script) => {
            let outcome = session.emu_run_with_lua(req, script)?;
            lua_report = Some(outcome.lua);
            outcome.summary
        }
        None => session.emu_run(req)?,
    };
    #[cfg(not(feature = "lua"))]
    let summary = session.emu_run(req)?;
    let drcov_blocks = if let Some(ref dest) = args.obs.drcov {
        Some(write_session_drcov(&session, &args.binary, &report, dest)?)
    } else {
        None
    };
    let executed_blocks = if args.obs.trace_blocks || args.obs.dump_blocks || args.obs.frontiers {
        Some(session.executed_block_ranges()?)
    } else {
        None
    };
    if args.json {
        let (ltrace, frontiers) = if args.obs.ltrace || args.obs.frontiers {
            let (lt, fr) = session.compute_ltrace_and_frontiers_dto()?;
            (
                args.obs.ltrace.then_some(lt),
                args.obs.frontiers.then_some(fr),
            )
        } else {
            (None, None)
        };
        let payload = EmuJsonOutput {
            summary: &summary,
            drcov_path: args.obs.drcov.as_ref().map(|p| p.display().to_string()),
            drcov_blocks: args.obs.drcov.as_ref().and(drcov_blocks),
            executed_blocks: executed_blocks.as_ref().map(|blocks| {
                blocks
                    .iter()
                    .map(|&(s, e)| HexRangePairDto(format_hex_addr(s), format_hex_addr(e)))
                    .collect()
            }),
            ltrace,
            frontiers,
            attack_mode: args.obs.attack.as_deref(),
            #[cfg(feature = "lua")]
            lua: lua_report.as_ref(),
        };
        write_json(out, &payload)
    } else {
        writeln!(out, "exit:    {}", summary.exit)?;
        writeln!(out, "pc:      {}", summary.pc)?;
        writeln!(out, "icount:  {}", summary.icount)?;
        writeln!(out, "jit:     {}", summary.jit_used)?;
        if let Some(code) = summary.exit_code {
            writeln!(out, "code:    {code}")?;
        }
        if let Some(ref san) = summary.sanitize {
            writeln!(out, "sanitize:{san}")?;
        }
        if let Some(hooks) = summary.alloc_hooks_installed {
            writeln!(out, "alloc_hooks: {hooks}")?;
        }
        if summary.taint_sinks > 0 || args.obs.taint {
            writeln!(out, "taint_sinks: {}", summary.taint_sinks)?;
        }
        if summary.sanitizer_findings > 0 || summary.sanitize.is_some() {
            writeln!(out, "sanitizer_findings: {}", summary.sanitizer_findings)?;
        }
        if let Some(ref atk) = args.obs.attack {
            writeln!(out, "attack:  {atk}")?;
        }
        if let Some(ref rep) = summary.attack_report {
            writeln!(out, "attack_report: {rep}")?;
        }
        if let Some(ref stats) = summary.jit_stats {
            writeln!(out, "jit_stats: {stats}")?;
        }
        if let (Some(dest), Some(n)) = (&args.obs.drcov, drcov_blocks) {
            writeln!(out, "drcov:   {} ({n} bbs)", dest.display())?;
        }
        if let Some(ref blocks) = executed_blocks {
            for &(s, e) in blocks {
                writeln!(err, "bb: [{}, {})", format_hex_addr(s), format_hex_addr(e))?;
            }
            err.flush()?;
        }
        for line in &summary.strace {
            writeln!(err, "strace: {line}")?;
        }
        if !summary.strace.is_empty() {
            err.flush()?;
        }
        if !summary.stdout.is_empty() {
            writeln!(out, "stdout:\n{}", summary.stdout)?;
        }
        if !summary.stderr.is_empty() {
            writeln!(out, "stderr:\n{}", summary.stderr)?;
        }
        #[cfg(feature = "lua")]
        if let Some(ref report) = lua_report {
            write_lua_text_report(report, out)?;
        }
        out.flush()?;
        Ok(())
    }
}

pub(crate) use crate::commands_sys::cmd_sys;

const STATIC_Z3_NOTE: &str = "static GNDQL/CWE queries do not invoke SMT; pass --symbex-target <fn[:addr]> to run concolic SMT solving";

pub(crate) fn cmd_query<W: Write, E: Write>(
    args: &QueryArgs,
    out: &mut W,
    err: &mut E,
) -> Result<(), CliError> {
    if args.z3 && args.bitwuzla {
        return Err(CliError::usage("specify at most one of --z3 or --bitwuzla"));
    }
    let backend = if args.bitwuzla {
        args.sandbox.check_bitwuzla()?;
        gndli_agent::SmtBackend::Bitwuzla
    } else if args.z3 {
        args.sandbox.check_z3()?;
        gndli_agent::SmtBackend::Z3
    } else {
        gndli_agent::SmtBackend::PureRust
    };
    if let QueryMode::Fleet {
        index_dir,
        expr,
        cwe_scan,
    } = &args.mode
    {
        let session = new_session(
            args.sleigh_dir.as_deref(),
            args.cache.as_deref(),
            args.sandbox,
        )?;
        let res = session.fleet_query_dir_dto(index_dir, expr.as_deref(), *cwe_scan)?;
        if args.json {
            return write_json(out, &res);
        }
        match &res {
            FleetDirResultDto::CweScan(c) => {
                writeln!(
                    out,
                    "mode={} targets={} results={} index={}",
                    c.mode,
                    c.target_count,
                    c.results.len(),
                    index_dir.display()
                )?;
                if !c.results.is_empty() {
                    serde_json::to_writer_pretty(&mut *out, &c.results)?;
                    writeln!(out)?;
                }
            }
            FleetDirResultDto::Query(q) => {
                writeln!(
                    out,
                    "mode={} targets={} results={} index={}",
                    q.mode,
                    q.target_count,
                    q.results.len(),
                    index_dir.display()
                )?;
                if !q.results.is_empty() {
                    serde_json::to_writer_pretty(&mut *out, &q.results)?;
                    writeln!(out)?;
                }
            }
        }
        out.flush()?;
        return Ok(());
    }
    let (session, _report) = load_into_session(
        &args.binary,
        args.sleigh_dir.as_deref(),
        args.cache.as_deref(),
        args.sandbox,
    )?;

    match &args.mode {
        QueryMode::CweScan => {
            let (findings, promotions) = if args.promote_f3 {
                let (fs, ps) =
                    session.cwe_scan_promoted_with_solver(backend, PromotionConfig::default())?;
                (fs, Some(ps))
            } else {
                (session.cwe_scan()?, None)
            };
            if args.format == QueryFormat::Sarif {
                let sarif =
                    findings_sarif(cli_version(), &args.binary.display().to_string(), &findings);
                return write_json(out, &sarif);
            }
            let z3_found = args.promote_f3 && args.z3 && z3_on_path();
            let promo_map: std::collections::BTreeMap<&str, _> = promotions
                .as_ref()
                .map(|ps| ps.iter().map(|p| (p.finding.id.as_str(), p)).collect())
                .unwrap_or_default();
            let items: Vec<_> = findings
                .iter()
                .map(|f| {
                    let promo = promo_map.get(f.id.as_str());
                    QueryFindingDto {
                        id: f.id.clone(),
                        rule_id: f.rule_id.clone(),
                        cwe: f.cwe.clone(),
                        title: f.title.clone(),
                        severity: f.severity.to_string(),
                        fidelity: f.fidelity.to_string(),
                        func_addr: format_hex_addr(f.func_addr.offset),
                        site_addr: format_hex_addr(f.site_addr.offset),
                        message: f.message.clone(),
                        evidence: f.evidence.clone(),
                        oracle_reason: promo.map(|p| p.oracle_reason.clone()),
                        probes_run: promo.map(|p| p.probes_run),
                        witness: promo.and_then(|p| p.witness.clone()),
                    }
                })
                .collect();
            if args.json {
                let payload = CweScanOutput {
                    binary: args.binary.display().to_string(),
                    promote_f3: args.promote_f3,
                    z3_requested: args.z3,
                    total: items.len(),
                    findings: items,
                    z3_used: if args.promote_f3 {
                        Some(z3_found)
                    } else if args.z3 {
                        Some(false)
                    } else {
                        None
                    },
                    z3_note: (!args.promote_f3 && args.z3).then_some(STATIC_Z3_NOTE),
                };
                write_json(out, &payload)
            } else {
                if args.z3 && !args.promote_f3 {
                    writeln!(err, "note: --z3 ignored: {STATIC_Z3_NOTE}")?;
                    err.flush()?;
                }
                writeln!(out, "findings: {}", findings.len())?;
                for f in &findings {
                    writeln!(
                        out,
                        "  [{}] {} ({}) @ {}: {}",
                        f.fidelity,
                        f.rule_id,
                        f.severity,
                        format_hex_addr(f.site_addr.offset),
                        f.message
                    )?;
                }
                out.flush()?;
                Ok(())
            }
        }
        QueryMode::File(path) => {
            let raw = read_regular_file_bounded_checked(path, 4 * 1024 * 1024, args.sandbox)?;
            let expr = String::from_utf8(raw)
                .map_err(|_err| CliError::runtime("query file must be valid UTF-8"))?;
            run_gndql_expr(&session, args, &expr, out, err)
        }
        QueryMode::Expr(expr) => run_gndql_expr(&session, args, expr, out, err),
        QueryMode::SymbexTarget { func, target_addr } => {
            let z3_found = args.z3 && tool_on_path(if cfg!(windows) { "z3.exe" } else { "z3" });
            let bw_found = args.bitwuzla
                && tool_on_path(if cfg!(windows) {
                    "bitwuzla.exe"
                } else {
                    "bitwuzla"
                });
            let report = session.symbex_reach_with_solver(
                func,
                None,
                target_addr.as_deref(),
                backend,
                Default::default(),
            )?;
            let solver = backend.as_str();
            let missing_z3_note = "z3 binary not found on PATH; solver queries returned Unknown";
            if args.json {
                let payload = SymbexTargetOutput {
                    binary: args.binary.display().to_string(),
                    mode: "symbex",
                    func,
                    target_addr: target_addr.as_deref(),
                    solver,
                    z3_requested: args.z3,
                    z3_used: z3_found,
                    bitwuzla_requested: args.bitwuzla,
                    bitwuzla_used: bw_found,
                    paths_explored: report.paths_explored,
                    budget_exhausted: report.budget_exhausted,
                    exhausted_reason: report.exhausted_reason.as_deref(),
                    solver_stats: &report.solver_stats,
                    witnesses: &report.witnesses,
                    z3_note: (args.z3 && !z3_found).then_some(missing_z3_note),
                };
                write_json(out, &payload)
            } else {
                if args.z3 && !z3_found {
                    writeln!(err, "note: {missing_z3_note}")?;
                    err.flush()?;
                }
                writeln!(
                    out,
                    "func={func} target={} solver={solver} paths={} witnesses={} exhausted={}",
                    target_addr.as_deref().unwrap_or("return"),
                    report.paths_explored,
                    report.witnesses.len(),
                    report.budget_exhausted
                )?;
                for (idx, w) in report.witnesses.iter().enumerate() {
                    let assigns: Vec<String> =
                        w.model.iter().map(|(k, v)| format!("{k}={v:#x}")).collect();
                    writeln!(out, "  witness[{idx}]: {}", assigns.join(", "))?;
                }
                out.flush()?;
                Ok(())
            }
        }
        QueryMode::SymbexSnapshot {
            seed_path,
            target_addr,
            symbolic_regs,
            verify_replay,
        } => crate::commands_ext::cmd_query_symbex_snapshot(
            &session,
            args,
            seed_path,
            target_addr.as_deref(),
            symbolic_regs,
            *verify_replay,
            out,
        ),
        QueryMode::TaintConcolic { target_addr } => {
            let _emu = session.emu_run(EmuRunRequest {
                taint: true,
                max_insns: 10_000,
                reset: true,
                ..EmuRunRequest::default()
            })?;
            let res = session.taint_concolic_dto(
                target_addr.as_deref(),
                None,
                backend,
                &gndli_agent::TaintConcolicConfig::default(),
            )?;
            if args.json {
                write_json(out, &res)
            } else {
                let rendered = serde_json::to_string(&res)?;
                writeln!(
                    out,
                    "taint_concolic target={} solver={} result={rendered}",
                    target_addr.as_deref().unwrap_or("return"),
                    backend.as_str(),
                )?;
                out.flush()?;
                Ok(())
            }
        }
        QueryMode::Fleet { .. } => unreachable!("handled before load_into_session"),
    }
}

fn z3_on_path() -> bool {
    tool_on_path(if cfg!(windows) { "z3.exe" } else { "z3" })
}

fn tool_on_path(bin: &str) -> bool {
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path_var).any(|dir| dir.join(bin).is_file())
}

fn run_gndql_expr<W: Write, E: Write>(
    session: &ProjectSession,
    args: &QueryArgs,
    expr: &str,
    out: &mut W,
    err: &mut E,
) -> Result<(), CliError> {
    let report = session.run_gndql(expr, Default::default())?;
    let results: Vec<GndqlRelationDto<'_>> = report
        .results
        .iter()
        .map(|qr| {
            let rows: Vec<Vec<String>> = qr
                .rows
                .iter()
                .map(|r| r.iter().map(ToString::to_string).collect())
                .collect();
            GndqlRelationDto {
                columns: &qr.columns,
                row_count: rows.len(),
                rows,
            }
        })
        .collect();
    if args.json {
        let payload = GndqlOutput {
            binary: args.binary.display().to_string(),
            z3_requested: args.z3,
            iterations: report.iterations,
            facts_derived: report.facts_derived,
            strata: report.strata,
            results,
            z3_used: args.z3.then_some(false),
            z3_note: args.z3.then_some(STATIC_Z3_NOTE),
        };
        write_json(out, &payload)
    } else {
        if args.z3 {
            writeln!(err, "note: --z3 ignored: {STATIC_Z3_NOTE}")?;
            err.flush()?;
        }
        writeln!(
            out,
            "iterations={} facts_derived={} strata={}",
            report.iterations, report.facts_derived, report.strata
        )?;
        for qr in &report.results {
            writeln!(out, "columns: {}", qr.columns.join(", "))?;
            for row in &qr.rows {
                let cells: Vec<String> = row.iter().map(ToString::to_string).collect();
                writeln!(out, "  {}", cells.join("\t"))?;
            }
        }
        out.flush()?;
        Ok(())
    }
}

pub(crate) fn cmd_verify<W: Write>(args: &VerifyArgs, out: &mut W) -> Result<(), CliError> {
    if args.recomp {
        args.decompile_policy.check("verify_recomp")?;
        if args.sandbox.is_secure() {
            return Err(CliError::runtime(
                "sandbox violation: recompilation verification (--recomp) is forbidden in --secure mode",
            ));
        }
        let profile = gndli_agent::parse_build_profile(&args.profile)?;
        let (session, _report) = load_into_session(
            &args.binary,
            args.sleigh_dir.as_deref(),
            args.cache.as_deref(),
            args.sandbox,
        )?;
        session.set_decompile_policy(args.decompile_policy)?;
        let report = session.verify_recomp_dto(profile, args.unverified_source, None, None)?;
        if args.json {
            return write_json(out, &report);
        }
        writeln!(
            out,
            "recomp profile={} binary={}",
            args.profile,
            args.binary.display()
        )?;
        writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
        out.flush()?;
        return Ok(());
    }
    if args.use_z3 {
        args.sandbox.check_z3()?;
    }
    let (session, _report) = load_into_session(
        &args.binary,
        args.sleigh_dir.as_deref(),
        args.cache.as_deref(),
        args.sandbox,
    )?;
    let report = session.verify_rungs(
        &args.rungs,
        args.func.as_deref(),
        args.candidate.as_deref(),
        None,
        args.use_z3,
    )?;
    if args.json {
        write_json(out, &report)
    } else {
        writeln!(out, "subject:  {}", report.subject)?;
        writeln!(out, "revision: {}", report.revision.seq)?;
        writeln!(out, "digest:   {}", encode_hex(&report.digest))?;
        for outcome in &report.outcomes {
            writeln!(out, "  {}: {:?}", outcome.rung, outcome.status)?;
        }
        out.flush()?;
        Ok(())
    }
}

pub(crate) fn cmd_mcp<W: Write>(args: &McpArgs, out: &mut W) -> Result<(), CliError> {
    let workspace = AgentWorkspace::with_paths(
        resolve_sleigh_dir_for(args.sleigh_dir.as_deref(), args.sandbox),
        args.cache.clone(),
    );
    let active = workspace.active_session();
    active.set_sandbox_mode(args.sandbox)?;
    let _lift_cache =
        LiftCacheFlushGuard::attach(&active, args.lift_cache_dir.as_deref(), args.sandbox)?;
    let budget = ResponseBudget::new(args.max_bytes, HARD_MAX_BYTES);
    let mut server = McpServer::with_workspace(workspace)
        .with_budget(budget)
        .with_profile(args.profile)
        .with_tool_groups(args.tools.clone())
        .with_sandbox(args.sandbox)
        .with_decompile_policy(args.decompile_policy);
    let stdin = io::stdin();
    let res = server.serve_stdio(stdin.lock(), out);
    if !args.sandbox.is_secure() {
        for tid in server.workspace().list_sessions() {
            if let Some(sess) = server.workspace().get_session(&tid)
                && matches!(sess.is_packed_lift_cache_active(), Ok(true))
                && let Err(err) = sess.save_lift_cache()
            {
                tracing::warn!(target = %tid, "failed to flush packed lift cache: {err}");
            }
        }
    }
    res?;
    Ok(())
}

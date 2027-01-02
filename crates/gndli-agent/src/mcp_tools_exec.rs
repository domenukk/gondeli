//! Strongly-typed MCP v2 emulation, TTD, symbiosis, full-system, read-only export, and agent
//! tool handlers.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::Serialize;

use crate::agents::{
    DeobfReport, LoaderAgent, SpecSynthAgent, SpecValidationReport, WavefrontConfig,
};
use crate::codec::{decode_hex, encode_hex, format_hex_addr, parse_arch, parse_endian};
use crate::error::{AgentError, SANDBOX_VIOLATION_PREFIX};
use crate::mcp_tools_args::{
    DeobfProbeArgs, EmuRunArgs, EmuSnapshotArgs, ExportCArgs, ExportRsArgs, LoaderAgentAnalyzeArgs,
    SpecSynthValidateArgs, SymbiosisCommitArgs, SysBootArgs, TtdSeekArgs, WavefrontCompleteArgs,
    WavefrontNextArgs,
};
use crate::mcp_tools_dto::{
    ExportCResponse, ExportF0SummaryDto, ExportRsResponse, LoaderAgentResponse,
    SymbiosisCommitResponse, WavefrontCompleteResponse, WavefrontItemDto, WavefrontNextResponse,
};
use crate::mcp_v2_args::TaintMemRangeInput;
use crate::sandbox::SandboxMode;
use crate::session::ProjectSession;
use crate::session_emu::{
    EmuRunRequest, EmuRunSummary, EmuSnapshotDto, SysBootRequest, SysBootSummary, TtdSeekDto,
};
use crate::session_emu_obs::MAX_GUEST_ARG_ENV_COUNT;

const DEFAULT_EMU_MAX_INSNS: u64 = 10_000;
const DEFAULT_SYS_QUANTA: u64 = 20;
const MIN_WAVEFRONT_BATCH_BYTES: usize = 64;
const MAX_WAVEFRONT_BATCH_FUNCS: usize = 256;

/// Polymorphic strongly-typed response for `emu_run` (with or without Lua outcome).
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum EmuRunToolResponse {
    Summary(Box<EmuRunSummary>),
    #[cfg(feature = "lua")]
    WithLua(Box<crate::lua_bridge::LuaEmuRunOutcome>),
}

/// Flattened `sys_boot` response when kernel sanitizers (`kasan`/`kmsan`/`ktsan`/`kmemleak`) are active.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct SysBootSanitizedResponse {
    #[serde(flatten)]
    pub summary: SysBootSummary,
    pub sanitizers: gndli_system::sys_sanitizers::SysSanitizerReport,
}

/// Polymorphic strongly-typed response for `sys_boot` (plain, sanitized, or with Lua outcome).
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum SysBootToolResponse {
    Summary(Box<SysBootSummary>),
    WithSanitizers(Box<SysBootSanitizedResponse>),
    #[cfg(feature = "lua")]
    WithLua(Box<crate::lua_bridge::LuaSysBootOutcome>),
}

fn validate_raw_string_list(items: &[String], key: &str, max_len: usize) -> Result<(), AgentError> {
    if items.len() > max_len {
        return Err(AgentError::InvalidArgument(format!(
            "`{key}` length {} exceeds maximum {max_len}",
            items.len()
        )));
    }
    Ok(())
}

fn validate_non_empty_string_list(items: &[String], key: &str) -> Result<Vec<String>, AgentError> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            return Err(AgentError::InvalidArgument(format!(
                "`{key}` entries must be non-empty strings"
            )));
        }
        out.push(trimmed.to_string());
    }
    Ok(out)
}

fn validate_lua_fuel(lua_fuel: Option<u64>) -> Result<Option<u64>, AgentError> {
    match lua_fuel {
        Some(0) => Err(AgentError::InvalidArgument(
            "`lua_fuel` must be >= 1".to_string(),
        )),
        other => Ok(other),
    }
}

struct McpLuaInput<'a> {
    script: Option<&'a str>,
    path: Option<&'a str>,
    fuel: Option<u64>,
    memfs: bool,
}

#[cfg(feature = "lua")]
fn load_optional_mcp_lua(
    session: &ProjectSession,
    input: &McpLuaInput<'_>,
    sandbox: SandboxMode,
) -> Result<Option<crate::lua_bridge::LoadedLuaScript>, AgentError> {
    let fuel_opt = validate_lua_fuel(input.fuel)?;
    let inline = input.script.filter(|s| !s.trim().is_empty());
    let path = input.path.filter(|s| !s.trim().is_empty());
    if inline.is_none() && path.is_none() {
        if input.memfs {
            return Err(AgentError::InvalidArgument(
                "`lua_memfs` requires `lua_script` or `lua_path`".to_string(),
            ));
        }
        return Ok(None);
    }
    if inline.is_some() && path.is_some() {
        return Err(AgentError::InvalidArgument(
            "specify at most one of `lua_script` or `lua_path`".to_string(),
        ));
    }
    let eff_sandbox = crate::sandbox::strict_meet_sandbox(sandbox, session.sandbox_mode()?);
    if eff_sandbox.is_secure() && path.is_some() {
        return Err(AgentError::InvalidArgument(format!(
            "{SANDBOX_VIOLATION_PREFIX}Lua script file paths (`lua_path`) are forbidden in --secure mode over MCP; pass inline `lua_script` instead"
        )));
    }
    let io_mode = if input.memfs {
        crate::lua_bridge::LuaIoMode::Memory
    } else {
        crate::lua_bridge::LuaIoMode::Sandboxed
    };
    let trusted = false;
    let fuel = fuel_opt.unwrap_or(crate::lua_bridge::DEFAULT_LUA_FUEL);
    let script = if let Some(src) = inline {
        crate::lua_bridge::LoadedLuaScript::from_source_with_io(
            Some("mcp_inline.lua".to_string()),
            src.to_string(),
            fuel,
            io_mode,
            eff_sandbox,
            trusted,
        )?
    } else if let Some(p) = path {
        crate::lua_bridge::LoadedLuaScript::from_file_with_io(
            std::path::Path::new(p),
            fuel,
            io_mode,
            eff_sandbox,
            trusted,
        )?
    } else {
        return Ok(None);
    };
    Ok(Some(script))
}

#[cfg(not(feature = "lua"))]
fn ensure_no_mcp_lua_without_feature(
    input: &McpLuaInput<'_>,
    sandbox: SandboxMode,
) -> Result<(), AgentError> {
    let _fuel = validate_lua_fuel(input.fuel)?;
    let has_inline = input.script.is_some_and(|s| !s.trim().is_empty());
    let has_path = input.path.is_some_and(|s| !s.trim().is_empty());
    if !has_inline && !has_path {
        if input.memfs {
            return Err(AgentError::InvalidArgument(
                "`lua_memfs` requires `lua_script` or `lua_path`".to_string(),
            ));
        }
        return Ok(());
    }
    if sandbox.is_secure() && has_path {
        return Err(AgentError::InvalidArgument(format!(
            "{SANDBOX_VIOLATION_PREFIX}Lua script file paths (`lua_path`) are forbidden in --secure mode over MCP; pass inline `lua_script` instead"
        )));
    }
    Err(AgentError::Unsupported(
        "Lua hooks require building `gndli-agent` with `--features lua`".to_string(),
    ))
}

pub(crate) fn tool_emu_run(
    session: &ProjectSession,
    args: &EmuRunArgs,
    sandbox: SandboxMode,
) -> Result<EmuRunToolResponse, AgentError> {
    let raw_bytes = match args.hex.as_deref() {
        Some(h) => Some(decode_hex(h)?),
        None => None,
    };
    let arch = match args.arch.as_deref() {
        Some(a) => Some(parse_arch(a)?),
        None => None,
    };
    let mut regs = BTreeMap::new();
    if let Some(ref reg_map) = args.regs {
        for (k, v) in reg_map {
            let parsed = u128::from(v.parse_u64()?);
            let _prev = regs.insert(k.clone(), parsed);
        }
    }
    let stdin = match args.stdin_hex.as_deref() {
        Some(h) => decode_hex(h)?,
        None => Vec::new(),
    };
    let argv = args.argv.clone().unwrap_or_default();
    let envp = args.envp.clone().unwrap_or_default();
    validate_raw_string_list(&argv, "argv", MAX_GUEST_ARG_ENV_COUNT)?;
    validate_raw_string_list(&envp, "envp", MAX_GUEST_ARG_ENV_COUNT)?;

    let taint_regs = match args.taint_regs.as_deref() {
        Some(list) => validate_non_empty_string_list(list, "taint_regs")?,
        None => Vec::new(),
    };
    let taint_sink_regs = match args.taint_sink_regs.as_deref() {
        Some(list) => validate_non_empty_string_list(list, "taint_sink_regs")?,
        None => Vec::new(),
    };
    let taint_mem = match args.taint_mem.as_deref() {
        Some(list) => TaintMemRangeInput::parse_list(list, "taint_mem")?,
        None => Vec::new(),
    };
    let taint_sink_mem = match args.taint_sink_mem.as_deref() {
        Some(list) => TaintMemRangeInput::parse_list(list, "taint_sink_mem")?,
        None => Vec::new(),
    };

    let base = match args.base.as_ref() {
        Some(b) => Some(b.parse_u64()?),
        None => None,
    };
    let entry = match args.entry.as_ref() {
        Some(e) => Some(e.parse_u64()?),
        None => None,
    };

    let req = EmuRunRequest {
        raw_bytes,
        base,
        arch,
        entry,
        regs,
        max_insns: args.max_insns.unwrap_or(DEFAULT_EMU_MAX_INSNS),
        record_ttd: args.record_ttd.unwrap_or(false),
        reset: args.reset.unwrap_or(false),
        linux_user: args.linux_user,
        stdin,
        argv,
        envp,
        use_jit: args.use_jit.unwrap_or(false) || args.jit.unwrap_or(false),
        trace_enabled: args.trace_enabled.unwrap_or(false),
        sanitize: args.sanitize.clone(),
        alloc_mode: args.alloc_mode.clone(),
        deep_alloc_detect: args.deep_alloc_detect.unwrap_or(false),
        alloc_fns: args.alloc_fns.clone().unwrap_or_default(),
        ubsan_align: args.ubsan_align.unwrap_or(false),
        ubsan_trap: args.ubsan_trap.unwrap_or(false),
        taint: args.taint.unwrap_or(false),
        taint_regs,
        taint_mem,
        taint_sink_regs,
        taint_sink_mem,
        strace: args.strace.clone(),
        attack: args.attack.clone(),
        jit_stats: args.jit_stats.unwrap_or(false),
    };
    let lua_input = McpLuaInput {
        script: args.lua_script.as_deref(),
        path: args.lua_path.as_deref(),
        fuel: args.lua_fuel,
        memfs: args.lua_memfs.unwrap_or(false),
    };
    #[cfg(feature = "lua")]
    if let Some(script) = load_optional_mcp_lua(session, &lua_input, sandbox)? {
        let outcome = session.emu_run_with_lua(req, &script)?;
        return Ok(EmuRunToolResponse::WithLua(Box::new(outcome)));
    }
    #[cfg(not(feature = "lua"))]
    ensure_no_mcp_lua_without_feature(&lua_input, sandbox)?;
    let summary = session.emu_run(req)?;
    Ok(EmuRunToolResponse::Summary(Box::new(summary)))
}

pub(crate) fn tool_emu_snapshot(
    session: &ProjectSession,
    args: &EmuSnapshotArgs,
) -> Result<EmuSnapshotDto, AgentError> {
    session.emu_snapshot_dto(&args.action, args.name.as_deref())
}

pub(crate) fn tool_ttd_seek(
    session: &ProjectSession,
    args: &TtdSeekArgs,
) -> Result<TtdSeekDto, AgentError> {
    session.ttd_seek_dto(
        &args.action,
        args.icount,
        args.count,
        args.addr.as_ref().map(|a| a.as_str()),
        args.size,
        args.is_write.unwrap_or(true),
    )
}

pub(crate) fn tool_symbiosis_commit(
    session: &ProjectSession,
    args: &SymbiosisCommitArgs,
) -> Result<SymbiosisCommitResponse, AgentError> {
    let clear = args.clear_trace.unwrap_or(true);
    let (rev, smc_pages, indirect_edges, executed_ranges) = session.symbiosis_commit(clear)?;
    Ok(SymbiosisCommitResponse {
        revision: rev.seq,
        digest: rev.digest_hex(),
        smc_pages,
        indirect_edges,
        executed_ranges,
    })
}

pub(crate) fn tool_sys_boot(
    session: &ProjectSession,
    args: &SysBootArgs,
    sandbox: SandboxMode,
) -> Result<SysBootToolResponse, AgentError> {
    let eff_sandbox = crate::sandbox::strict_meet_sandbox(sandbox, session.sandbox_mode()?);
    if let Some(sd) = args.sleigh_dir.as_deref()
        && !sd.is_empty()
    {
        if eff_sandbox.is_secure() {
            return Err(AgentError::InvalidArgument(format!(
                "{SANDBOX_VIOLATION_PREFIX}overriding `sleigh_dir` via MCP is forbidden in --secure mode"
            )));
        }
        session.set_sleigh_dir(Some(PathBuf::from(sd)))?;
    }
    if let Some(cd) = args.cache_dir.as_deref()
        && !cd.is_empty()
    {
        if eff_sandbox.is_secure() {
            return Err(AgentError::InvalidArgument(format!(
                "{SANDBOX_VIOLATION_PREFIX}overriding `cache_dir` via MCP is forbidden in --secure mode"
            )));
        }
        session.set_cache_dir(Some(PathBuf::from(cd)))?;
    }
    let image = match args.hex.as_deref() {
        Some(h) if !h.is_empty() => decode_hex(h)?,
        _ => Vec::new(),
    };
    let coproc_image = match args.coproc_hex.as_deref() {
        Some(h) if !h.is_empty() => Some(decode_hex(h)?),
        _ => None,
    };
    let kernel = match args.kernel_hex.as_deref() {
        Some(h) if !h.is_empty() => Some(decode_hex(h)?),
        _ => None,
    };
    let initrd = match args.initrd_hex.as_deref() {
        Some(h) if !h.is_empty() => Some(decode_hex(h)?),
        _ => None,
    };
    let dtb = match args.dtb_hex.as_deref() {
        Some(h) if !h.is_empty() => Some(decode_hex(h)?),
        _ => None,
    };
    let mut plugins = args.plugins.clone().unwrap_or_default();
    if let Some(single) = args.plugin.as_deref()
        && !single.is_empty()
    {
        plugins.push(single.to_string());
    }
    let load_addr = match args.load_addr.as_ref() {
        Some(a) => Some(a.parse_u64()?),
        None => None,
    };
    let entry = match args.entry.as_ref() {
        Some(a) => Some(a.parse_u64()?),
        None => None,
    };
    let req = SysBootRequest {
        board: args.board.clone(),
        image,
        coproc_image,
        load_addr,
        entry,
        quanta: args.quanta.unwrap_or(DEFAULT_SYS_QUANTA),
        use_jit: args.use_jit.unwrap_or(false) || args.jit.unwrap_or(false),
        plugins,
        attack: args.attack.clone(),
        kernel,
        initrd,
        cmdline: args.cmdline.clone(),
        dtb,
        num_cpus: args.num_cpus,
        exec_mode: args.exec_mode.clone(),
        chip_id: args.chip_id,
        max_steps: args.max_steps.or_else(|| {
            eff_sandbox
                .is_secure()
                .then_some(crate::session_sys_safe::DEFAULT_SECURE_SYS_MAX_STEPS)
        }),
        timeout_ms: args.timeout_ms.or_else(|| {
            eff_sandbox
                .is_secure()
                .then_some(crate::session_sys_safe::DEFAULT_SECURE_SYS_TIMEOUT_MS)
        }),
        max_ram_mb: args.max_ram_mb,
        record_ttd: args.record_ttd.unwrap_or(false),
        tap: args.tap.clone(),
        slirp: args.slirp.unwrap_or(false),
        share_9p: args.share_9p.clone(),
    };
    let san_cfg = gndli_system::sys_sanitizers::SysSanitizerConfig::from_flags(
        args.kasan.unwrap_or(false),
        args.kmsan.unwrap_or(false),
        args.ktsan.unwrap_or(false),
        args.kmemleak.unwrap_or(false),
    );
    let lua_input = McpLuaInput {
        script: args.lua_script.as_deref(),
        path: args.lua_path.as_deref(),
        fuel: args.lua_fuel,
        memfs: args.lua_memfs.unwrap_or(false),
    };
    #[cfg(feature = "lua")]
    if let Some(script) = load_optional_mcp_lua(session, &lua_input, eff_sandbox)? {
        let outcome = if san_cfg.any_enabled() {
            session.sys_boot_with_lua_and_sanitizers(req, &script, san_cfg)?
        } else {
            session.sys_boot_with_lua(req, &script)?
        };
        return Ok(SysBootToolResponse::WithLua(Box::new(outcome)));
    }
    #[cfg(not(feature = "lua"))]
    ensure_no_mcp_lua_without_feature(&lua_input, eff_sandbox)?;
    if san_cfg.any_enabled() {
        let has_attack = req
            .attack
            .as_deref()
            .is_some_and(|a| !a.trim().is_empty() && !a.trim().eq_ignore_ascii_case("none"));
        if has_attack {
            return Err(AgentError::InvalidArgument(
                "kernel sanitizers (`kasan`/`kmsan`/`ktsan`/`kmemleak`) cannot be combined with `attack` modes in `sys_boot`".to_string(),
            ));
        }
        let outcome = session.sys_boot_with_sanitizers(req, san_cfg)?;
        return Ok(SysBootToolResponse::WithSanitizers(Box::new(
            SysBootSanitizedResponse {
                summary: outcome.summary,
                sanitizers: outcome.sanitizers,
            },
        )));
    }
    let summary = session.sys_boot(req)?;
    Ok(SysBootToolResponse::Summary(Box::new(summary)))
}

pub(crate) fn tool_export_c(
    session: &ProjectSession,
    args: &ExportCArgs,
) -> Result<ExportCResponse, AgentError> {
    let include_header = args.include_header.unwrap_or(true);
    let include_source = args.include_source.unwrap_or(true);
    let tu = session.export_c(args.fn_prefix.clone())?;
    let source_digest = encode_hex(blake3::hash(tu.source.as_bytes()).as_bytes());
    let header_digest = encode_hex(blake3::hash(tu.header.as_bytes()).as_bytes());
    Ok(ExportCResponse {
        read_only: true,
        header_bytes: tu.header.len(),
        source_bytes: tu.source.len(),
        header_digest,
        source_digest,
        header: include_header.then_some(tu.header),
        source: include_source.then_some(tu.source),
        f0: ExportF0SummaryDto {
            total: tu.accounting.entries.len(),
            exported: tu.accounting.exported_count(),
            exempt: tu.accounting.exempt_count(),
        },
        truncated: false,
    })
}

pub(crate) fn tool_export_rs(
    session: &ProjectSession,
    args: &ExportRsArgs,
) -> Result<ExportRsResponse, AgentError> {
    let include_source = args.include_source.unwrap_or(true);
    let tu = session.export_rs(args.fn_prefix.clone(), args.emit_main_wrapper)?;
    let source_digest = encode_hex(blake3::hash(tu.source.as_bytes()).as_bytes());
    Ok(ExportRsResponse {
        read_only: true,
        edition: "2024",
        source_bytes: tu.source.len(),
        source_digest,
        source: include_source.then_some(tu.source),
        f0: ExportF0SummaryDto {
            total: tu.accounting.entries.len(),
            exported: tu.accounting.exported_count(),
            exempt: tu.accounting.exempt_count(),
        },
        truncated: false,
    })
}

pub(crate) fn tool_wavefront_next(
    session: &ProjectSession,
    args: &WavefrontNextArgs,
) -> Result<WavefrontNextResponse, AgentError> {
    let mut cfg = WavefrontConfig::default();
    if let Some(mb) = args.max_batch_bytes {
        cfg.max_batch_bytes = mb.max(MIN_WAVEFRONT_BATCH_BYTES);
    }
    if let Some(mf) = args.max_batch_funcs {
        cfg.max_batch_funcs = mf.clamp(1, MAX_WAVEFRONT_BATCH_FUNCS);
    }
    let reset = args.reset.unwrap_or(false);
    match session.wavefront_next(cfg, reset)? {
        Some(batch) => Ok(WavefrontNextResponse {
            done: false,
            token: Some(batch.token),
            scc_indices: batch.scc_indices,
            estimated_bytes: Some(batch.estimated_bytes),
            trivial_skipped: Some(batch.trivial_skipped),
            remaining_pending: Some(batch.remaining_pending),
            items: batch
                .items
                .into_iter()
                .map(|i| WavefrontItemDto {
                    func_id: i.func_id.0,
                    entry: format_hex_addr(i.entry.offset),
                    name: i.name,
                    estimated_bytes: i.estimated_bytes,
                    scc_index: i.scc_index,
                })
                .collect(),
        }),
        None => Ok(WavefrontNextResponse {
            done: true,
            token: None,
            scc_indices: Vec::new(),
            estimated_bytes: None,
            trivial_skipped: None,
            remaining_pending: None,
            items: Vec::new(),
        }),
    }
}

pub(crate) fn tool_wavefront_complete(
    session: &ProjectSession,
    args: &WavefrontCompleteArgs,
) -> Result<WavefrontCompleteResponse, AgentError> {
    let release = args.release.unwrap_or(false);
    let count = session.wavefront_complete(&args.token, release)?;
    Ok(WavefrontCompleteResponse {
        token: args.token.clone(),
        released: release,
        count,
    })
}

pub(crate) fn tool_loader_agent(
    args: &LoaderAgentAnalyzeArgs,
    sandbox: SandboxMode,
) -> Result<LoaderAgentResponse, AgentError> {
    let bytes = args.input.read_bytes_checked(sandbox)?;
    let arch = match args.arch.as_deref() {
        Some(a) if !a.is_empty() => Some(parse_arch(a)?),
        _ => None,
    };
    let endian = match args.endian.as_deref() {
        Some(e) if !e.is_empty() => Some(parse_endian(e)?),
        _ => None,
    };
    let candidates = LoaderAgent::analyze_load_candidates(&bytes);
    let base_find = LoaderAgent::infer_base_candidates(&bytes, arch, endian);
    Ok(LoaderAgentResponse {
        input_bytes: bytes.len(),
        count: candidates.len(),
        candidates,
        base_find,
    })
}

pub(crate) fn tool_spec_synth(
    args: &SpecSynthValidateArgs,
) -> Result<SpecValidationReport, AgentError> {
    let probe = args.probe.clone().unwrap_or_default();
    Ok(SpecSynthAgent::validate_spec_model(&args.model, &probe))
}

pub(crate) fn tool_deobf_probe(
    session: &ProjectSession,
    args: &DeobfProbeArgs,
) -> Result<DeobfReport, AgentError> {
    session.deobf_probe(args.func.as_str())
}

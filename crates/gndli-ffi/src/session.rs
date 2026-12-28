//! Safe `#![forbid(unsafe_code)]` adapter bridging `gndli-ffi` calls to `gndli-agent`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use gndli_agent::gndli_loader::LoadOptions;
use gndli_agent::{
    AgentError, AgentWorkspace, EmuRunRequest, IrFormatOptions, IrOutputMode, MAX_LINE_BYTES,
    McpServer, MutationOp, OutputSanitization, ProjectSession, ResponseBudget, SandboxMode,
    assemble_insn, decode_hex, format_hex_addr, format_type_brief, parse_arch, parse_endian,
    strict_meet_sandbox,
};
use gndli_core::{
    BytePattern, DEFAULT_MAX_MATCHES, DEFAULT_RAM_SPACE, DecompilePolicy, PatternError,
    ProgramError, ScanOptions,
};

use crate::dto::{
    FfiCweFindingItem, FfiCweScanResponse, FfiDecompileMetrics, FfiDecompileResponse,
    FfiDiffOptions, FfiEmuOptions, FfiFormatIrResponse, FfiFunctionItem, FfiFunctionListResponse,
    FfiGndqlResponse, FfiGndqlResultItem, FfiLoadOptions, FfiLoadReport, FfiMigrateOptions,
    FfiPatternMatchItem, FfiPatternScanResponse, FfiScanOptions, FfiSessionDisasmResponse,
    FfiSourceMapEntry, McpDiffToolArgs, McpMigrateToolArgs, McpToolsCallParams,
    McpToolsCallRequest, McpToolsCallResponse, encode_dto, parse_opt_dto,
};
use crate::error::FfiError;
use crate::sandbox::global_sandbox_mode;

/// Maximum number of functions returned by a single `gndli_list_functions_json` call.
const MAX_LIST_LIMIT: usize = 10_000;

/// Maximum pattern matches permitted per FFI pattern scan call (`1_000_000`).
pub(crate) const MAX_FFI_PATTERN_MATCHES: usize = 1_000_000;

/// Default instruction budget for session-level `gndli_emu_run_json`.
const DEFAULT_SESSION_EMU_INSNS: u64 = 10_000;

/// Response budget (`16 MiB`) used for internal workspace `diff`/`migrate` calls.
const FFI_DIFF_BUDGET_BYTES: usize = 16 * 1024 * 1024;

/// Snapshot record of one function for lock-free callback iteration.
pub(crate) struct FuncSnapshot {
    pub(crate) id: u64,
    pub(crate) entry: u64,
    pub(crate) size: u64,
    pub(crate) name: String,
}

/// Per-handle session state wrapping a shared [`ProjectSession`] and [`McpServer`].
///
/// Both direct FFI calls and `gndli_mcp_dispatch_json` share the same underlying
/// `Arc<ProjectSession>`, so binaries, ISAs, symbols, caches, and emulators are
/// immediately visible across both interfaces.
pub(crate) struct FfiSession {
    session: Arc<ProjectSession>,
    mcp: McpServer,
}

impl FfiSession {
    /// Construct a fresh, empty analysis session inheriting the global sandbox latch.
    pub(crate) fn new() -> Self {
        let session = Arc::new(ProjectSession::new());
        let global_sb = global_sandbox_mode();
        if global_sb.is_secure()
            && let Err(_err) = session.set_sandbox_mode(global_sb)
        {
            // Fresh session lock cannot be poisoned; fail-closed MCP guard still enforces global_sb.
        }
        let mcp = McpServer::with_session(Arc::clone(&session)).with_sandbox(global_sb);
        Self { session, mcp }
    }

    /// Set the SLEIGH processor specification directory for on-demand ISA loading.
    pub(crate) fn set_sleigh_dir(&mut self, dir: &str) -> Result<(), FfiError> {
        if dir.trim().is_empty() {
            return Err(FfiError::invalid_arg("`dir` must not be empty"));
        }
        self.session
            .set_sleigh_dir(Some(PathBuf::from(dir)))
            .map_err(map_agent_error)
    }

    /// Set the `.gisa` cache directory (or explicit `.gisa` file path).
    pub(crate) fn set_cache_dir(&mut self, dir: &str) -> Result<(), FfiError> {
        if dir.trim().is_empty() {
            return Err(FfiError::invalid_arg("`dir` must not be empty"));
        }
        self.session
            .set_cache_dir(Some(PathBuf::from(dir)))
            .map_err(map_agent_error)
    }

    /// Load binary bytes using optional JSON loader options (`base`, `arch`, `endian`,
    /// `load_dwarf`, `auto_isa`, `sleigh_dir`, `cache_dir`) and return a JSON report.
    pub(crate) fn load_bytes(
        &mut self,
        data: &[u8],
        opts_json: Option<&str>,
    ) -> Result<String, FfiError> {
        let parsed: FfiLoadOptions = parse_opt_dto(opts_json, "opts_json")?;
        let mut opts = LoadOptions::default();
        if let Some(base) = parsed.base {
            opts.base_addr = Some(base.into_u64(map_agent_error)?);
        }
        if let Some(arch_str) = parsed.arch {
            opts.arch = Some(parse_arch(&arch_str).map_err(map_agent_error)?);
        }
        if let Some(endian_str) = parsed.endian {
            opts.endian = Some(parse_endian(&endian_str).map_err(map_agent_error)?);
        }
        if let Some(load_dwarf) = parsed.load_dwarf {
            opts.load_dwarf = load_dwarf;
            opts.load_dwarf_lines = load_dwarf;
        }
        let auto_isa = parsed.auto_isa.unwrap_or(true);

        if let Some(sd) = parsed.sleigh_dir
            && !sd.is_empty()
        {
            self.session
                .set_sleigh_dir(Some(PathBuf::from(sd)))
                .map_err(map_agent_error)?;
        }
        if let Some(cd) = parsed.cache_dir
            && !cd.is_empty()
        {
            self.session
                .set_cache_dir(Some(PathBuf::from(cd)))
                .map_err(map_agent_error)?;
        }

        let (report, isa_loaded, isa_note) = self
            .session
            .load_binary_bytes(data, &opts, auto_isa)
            .map_err(map_agent_error)?;
        let entry_points: Vec<String> = report
            .entry_points
            .iter()
            .map(|a| format_hex_addr(a.offset))
            .collect();
        let payload = FfiLoadReport {
            format: report.format.to_string(),
            arch: report.arch.to_string(),
            endian: report.endian.to_string(),
            base_addr: format_hex_addr(report.base_addr),
            entry_points,
            segments: report.segment_count,
            symbols: report.symbol_count,
            functions: report.function_count,
            relocations: report.reloc_count,
            packer: report.packer,
            diagnostics: report.diagnostics.len(),
            revision: report.revision.seq,
            digest: report.revision.digest_hex(),
            isa_loaded,
            isa_note,
        };
        encode_dto(&payload)
    }

    /// Load a precompiled `.gisa` ISA archive directly from raw bytes.
    pub(crate) fn load_isa_gisa(&mut self, data: &[u8]) -> Result<(), FfiError> {
        let _isa = self
            .session
            .load_isa_gisa_bytes(data)
            .map_err(map_agent_error)?;
        Ok(())
    }

    /// Return JSON project metadata for the active session.
    pub(crate) fn project_info_json(&mut self) -> Result<String, FfiError> {
        let info = self.session.project_info().map_err(map_agent_error)?;
        encode_dto(&info)
    }

    /// Return a deterministic paginated JSON list of functions (`limit` capped at `10_000`).
    pub(crate) fn list_functions_json(
        &mut self,
        offset: usize,
        limit: usize,
    ) -> Result<String, FfiError> {
        let view = self.session.view().map_err(map_agent_error)?;
        let mut fns: Vec<_> = view.functions().collect();
        fns.sort_by_key(|f| (f.entry, f.id));
        let total = fns.len();
        let start = offset.min(total);
        let eff_limit = limit.min(MAX_LIST_LIMIT);
        let end = start.saturating_add(eff_limit).min(total);
        let items: Vec<FfiFunctionItem> = fns[start..end]
            .iter()
            .map(|f| {
                let sig = f
                    .signature
                    .map(|tid| format_type_brief(view.types(), tid, 0));
                FfiFunctionItem::from_func(f, format_hex_addr(f.entry.offset), sig)
            })
            .collect();
        let truncated = end < total;
        let next_offset = if truncated { Some(end) } else { None };
        encode_dto(&FfiFunctionListResponse {
            items,
            total,
            offset,
            limit: eff_limit,
            next_offset,
            truncated,
        })
    }

    /// Disassemble up to `count` instructions at `target` (function selector or address).
    pub(crate) fn disasm_json(&mut self, target: &str, count: usize) -> Result<String, FfiError> {
        if target.trim().is_empty() {
            return Err(FfiError::invalid_arg("`target` must not be empty"));
        }
        let view = self.session.view().map_err(map_agent_error)?;
        let default_space = view.default_space().map_or(DEFAULT_RAM_SPACE, |s| s.id);
        let is_func = match self.session.resolve_function(target) {
            Ok(_frec) => true,
            Err(AgentError::NotFound { .. }) => false,
            Err(err) => return Err(map_agent_error(err)),
        };
        if !is_func
            && let Err(_parse_err) = gndli_agent::parse_qualified_address(target, default_space)
        {
            return Err(FfiError::not_found(format!(
                "function or address not found: `{target}`"
            )));
        }
        if count == 0 {
            let _isa = self.session.ensure_isa().map_err(map_agent_error)?;
            return encode_dto(&FfiSessionDisasmResponse {
                count: 0,
                instructions: Vec::new(),
            });
        }
        let lines = if is_func {
            self.session.disasm(Some(target), None, count)
        } else {
            self.session.disasm(None, Some(target), count)
        }
        .map_err(map_agent_error)?;
        encode_dto(&FfiSessionDisasmResponse {
            count: lines.len(),
            instructions: lines,
        })
    }

    /// Decompile `target` (function name or address) into `"c"` or `"rs"`.
    pub(crate) fn decompile_json(
        &mut self,
        target: &str,
        format: &str,
    ) -> Result<String, FfiError> {
        self.session
            .decompile_policy()
            .map_err(map_agent_error)?
            .check("decompile")
            .map_err(|err| FfiError::policy_denied(err.to_string()))?;
        if target.trim().is_empty() {
            return Err(FfiError::invalid_arg("`target` must not be empty"));
        }
        if format != "c" && format != "rs" {
            return Err(FfiError::invalid_arg(format!(
                "unsupported decompile format `{format}` (expected \"c\" or \"rs\")"
            )));
        }
        let frec = self
            .session
            .resolve_function(target)
            .map_err(map_agent_error)?;
        let out = self
            .session
            .decompile_function(frec.id)
            .map_err(map_agent_error)?;
        let code = if format == "rs" {
            out.rs_code.as_str()
        } else {
            out.c_code.as_str()
        };
        let compact_map: Vec<FfiSourceMapEntry> = out
            .source_map
            .spans
            .iter()
            .map(|sp| FfiSourceMapEntry(sp.line, format_hex_addr(sp.addr.offset)))
            .collect();
        let payload = FfiDecompileResponse {
            func: frec.name,
            entry: format_hex_addr(frec.entry.offset),
            format,
            trivial_kind: &out.trivial_kind,
            code,
            metrics: FfiDecompileMetrics {
                loc: out.metrics.loc,
                goto_count: out.metrics.goto_count,
                cyclomatic_complexity: out.metrics.cyclomatic_complexity,
                cast_count: out.metrics.cast_count,
                void_ptr_deref_count: out.metrics.void_ptr_deref_count,
                spurious_abi_temp_ratio: out.metrics.spurious_abi_temp_ratio,
                collapsed_empty: out.metrics.collapsed_empty,
            },
            source_map: compact_map,
        };
        encode_dto(&payload)
    }

    /// Run the built-in `GNDQL` CWE scan pack and return JSON findings.
    pub(crate) fn cwe_scan_json(&mut self) -> Result<String, FfiError> {
        let findings = self.session.cwe_scan().map_err(map_agent_error)?;
        let items: Vec<FfiCweFindingItem> = findings
            .into_iter()
            .map(|f| FfiCweFindingItem {
                id: f.id,
                rule_id: f.rule_id,
                cwe: f.cwe,
                title: f.title,
                severity: f.severity.to_string(),
                fidelity: f.fidelity.to_string(),
                func_addr: format_hex_addr(f.func_addr.offset),
                site_addr: format_hex_addr(f.site_addr.offset),
                message: f.message,
                evidence: f.evidence,
            })
            .collect();
        let total = items.len();
        encode_dto(&FfiCweScanResponse { items, total })
    }

    /// Scan all loaded segments of this session for masked-byte `pattern` and return JSON matches.
    pub(crate) fn pattern_scan_json(
        &mut self,
        pattern: &str,
        opts_json: Option<&str>,
    ) -> Result<String, FfiError> {
        let compiled = BytePattern::parse(pattern).map_err(map_pattern_error)?;
        let opts = parse_scan_options(opts_json)?;
        let view = self.session.view().map_err(map_agent_error)?;
        let found = compiled.find_in_memory(&view, opts);
        let matches: Vec<FfiPatternMatchItem> = found
            .into_iter()
            .map(|m| FfiPatternMatchItem {
                pattern_id: m.pattern_id,
                addr: format_hex_addr(m.addr.offset),
                addr_u64: m.addr.offset,
                space: m.addr.space.0,
                len: m.len,
            })
            .collect();
        encode_dto(&FfiPatternScanResponse {
            count: matches.len(),
            pattern_len: compiled.len(),
            matches,
        })
    }

    /// Execute a `GNDQL` query string and return JSON results.
    pub(crate) fn run_gndql_json(&mut self, query: &str) -> Result<String, FfiError> {
        if query.trim().is_empty() {
            return Err(FfiError::invalid_arg("`query` must not be empty"));
        }
        let report = self
            .session
            .run_gndql(query, Default::default())
            .map_err(map_agent_error)?;
        let results: Vec<FfiGndqlResultItem> = report
            .results
            .into_iter()
            .map(|qr| {
                let rows: Vec<Vec<String>> = qr
                    .rows
                    .into_iter()
                    .map(|r| r.into_iter().map(|a| a.to_string()).collect())
                    .collect();
                FfiGndqlResultItem {
                    columns: qr.columns,
                    row_count: rows.len(),
                    rows,
                }
            })
            .collect();
        encode_dto(&FfiGndqlResponse {
            iterations: report.iterations,
            facts_derived: report.facts_derived,
            strata: report.strata,
            results,
        })
    }

    /// Transactionally set a symbol named `name` at `addr` and return the new revision.
    pub(crate) fn set_symbol(&mut self, addr: u64, name: &str) -> Result<u64, FfiError> {
        if name.trim().is_empty() {
            return Err(FfiError::invalid_arg("`name` must not be empty"));
        }
        let op = MutationOp::SetSymbol {
            addr: format_hex_addr(addr),
            name: name.to_owned(),
            kind: None,
            size: None,
        };
        let outcome = self.session.apply_mutation(&op).map_err(map_agent_error)?;
        Ok(outcome.revision)
    }

    /// Run bounded emulation with optional JSON options (`hex`, `base`, `arch`, `entry`,
    /// `regs`, `max_insns`, `record_ttd`, `reset`, `linux_user`, `stdin_hex`).
    pub(crate) fn emu_run_json(&mut self, opts_json: Option<&str>) -> Result<String, FfiError> {
        let parsed: FfiEmuOptions = parse_opt_dto(opts_json, "opts_json")?;
        let mut req = EmuRunRequest {
            max_insns: DEFAULT_SESSION_EMU_INSNS,
            ..EmuRunRequest::default()
        };
        if let Some(hex_str) = parsed.hex {
            req.raw_bytes = Some(decode_hex(&hex_str).map_err(map_agent_error)?);
        }
        if let Some(base) = parsed.base {
            req.base = Some(base.into_u64(map_agent_error)?);
        }
        if let Some(arch_str) = parsed.arch {
            req.arch = Some(parse_arch(&arch_str).map_err(map_agent_error)?);
        }
        if let Some(entry) = parsed.entry {
            req.entry = Some(entry.into_u64(map_agent_error)?);
        }
        if let Some(raw_regs) = parsed.regs {
            let mut regs = BTreeMap::new();
            for (k, v) in raw_regs {
                let val = u128::from(v.into_u64(map_agent_error)?);
                let _prev = regs.insert(k, val);
            }
            req.regs = regs;
        }
        if let Some(mi) = parsed.max_insns {
            req.max_insns = mi;
        }
        if let Some(rt) = parsed.record_ttd {
            req.record_ttd = rt;
        }
        if let Some(rs) = parsed.reset {
            req.reset = rs;
        }
        if let Some(lu) = parsed.linux_user {
            req.linux_user = Some(lu);
        }
        if let Some(st_hex) = parsed.stdin_hex {
            req.stdin = decode_hex(&st_hex).map_err(map_agent_error)?;
        }
        let summary = self.session.emu_run(req).map_err(map_agent_error)?;
        encode_dto(&summary)
    }

    /// Clone the underlying shared [`ProjectSession`] handle.
    pub(crate) fn shared_session(&self) -> Arc<ProjectSession> {
        Arc::clone(&self.session)
    }

    /// Monotonically update the session's [`DecompilePolicy`] (and propagate to its [`McpServer`]).
    ///
    /// Rejects downgrading [`DecompilePolicy::Forbidden`] back to [`DecompilePolicy::Allowed`].
    pub(crate) fn set_no_decompile(&mut self, forbid: bool) -> Result<(), FfiError> {
        let next = if forbid {
            DecompilePolicy::Forbidden
        } else {
            DecompilePolicy::Allowed
        };
        let current = self.session.decompile_policy().map_err(map_agent_error)?;
        let merged = current
            .merge(next)
            .map_err(|err| FfiError::invalid_arg(err.to_string()))?;
        self.session
            .set_decompile_policy(merged)
            .map_err(map_agent_error)?;
        let prev_mcp = std::mem::replace(&mut self.mcp, McpServer::new());
        self.mcp = prev_mcp.with_decompile_policy(merged);
        Ok(())
    }

    /// Synchronize this session and its shared [`McpServer`] with the process-wide global
    /// sandbox latch whenever `Secure` has been latched.
    pub(crate) fn sync_global_sandbox(&mut self) -> Result<(), FfiError> {
        if !global_sandbox_mode().is_secure() {
            return Ok(());
        }
        let current = self.session.sandbox_mode().map_err(map_agent_error)?;
        if !current.is_secure() {
            self.session
                .set_sandbox_mode(SandboxMode::Secure)
                .map_err(map_agent_error)?;
        }
        if !self.mcp.sandbox().is_secure() {
            let prev_mcp = std::mem::replace(&mut self.mcp, McpServer::new());
            self.mcp = prev_mcp.with_sandbox(SandboxMode::Secure);
        }
        Ok(())
    }

    /// Monotonically update the session's [`SandboxMode`] (and propagate to its [`McpServer`]).
    ///
    /// Rejects downgrading [`SandboxMode::Secure`] (or the global latch) back to
    /// [`SandboxMode::Standard`].
    pub(crate) fn set_sandbox_mode(&mut self, mode: SandboxMode) -> Result<(), FfiError> {
        let current = self.session.sandbox_mode().map_err(map_agent_error)?;
        let active = strict_meet_sandbox(
            strict_meet_sandbox(self.mcp.sandbox(), current),
            global_sandbox_mode(),
        );
        let merged = active.merge(mode).map_err(FfiError::invalid_arg)?;
        self.session
            .set_sandbox_mode(merged)
            .map_err(map_agent_error)?;
        let prev_mcp = std::mem::replace(&mut self.mcp, McpServer::new());
        self.mcp = prev_mcp.with_sandbox(merged);
        Ok(())
    }

    /// Format a resolved function's raw Mid-IR, optimized Mid-IR, or flat P-Code as JSON.
    pub(crate) fn format_ir_json(&mut self, target: &str, mode: &str) -> Result<String, FfiError> {
        if target.trim().is_empty() {
            return Err(FfiError::invalid_arg("`target` must not be empty"));
        }
        let parsed_mode = IrOutputMode::parse(mode).map_err(FfiError::invalid_arg)?;
        let out = self
            .session
            .format_function_ir(target, parsed_mode, &IrFormatOptions::default())
            .map_err(map_agent_error)?;
        encode_dto(&FfiFormatIrResponse {
            func: out.func,
            entry: out.entry,
            mode: out.mode,
            text: out.text,
            structured: out.structured,
        })
    }

    /// Snapshot all functions in deterministic `(entry, id)` order for callback iteration.
    pub(crate) fn snapshot_functions(&self) -> Result<Vec<FuncSnapshot>, FfiError> {
        let view = self.session.view().map_err(map_agent_error)?;
        let mut fns: Vec<_> = view.functions().collect();
        fns.sort_by_key(|f| (f.entry, f.id));
        Ok(fns
            .into_iter()
            .map(|f| FuncSnapshot {
                id: f.id.0,
                entry: f.entry.offset,
                size: f.size.unwrap_or(0),
                name: f.name.clone(),
            })
            .collect())
    }

    /// Dispatch a single JSON-RPC 2.0 MCP v2 request line.
    ///
    /// Returns `""` for JSON-RPC notifications that produce no response.
    pub(crate) fn mcp_dispatch_json(&mut self, req_json: &str) -> Result<String, FfiError> {
        if req_json.len() > MAX_LINE_BYTES {
            return Err(FfiError::too_large(format!(
                "MCP request length {} exceeds maximum {MAX_LINE_BYTES} bytes",
                req_json.len()
            )));
        }
        Ok(self.mcp.handle_request_str(req_json).unwrap_or_default())
    }
}

/// Parse optional JSON scan options (`executable_only`, `max_matches`, `align`).
pub(crate) fn parse_scan_options(opts_json: Option<&str>) -> Result<ScanOptions, FfiError> {
    let parsed: FfiScanOptions = parse_opt_dto(opts_json, "opts_json")?;
    let max_matches = parsed.max_matches.unwrap_or(DEFAULT_MAX_MATCHES);
    if max_matches > MAX_FFI_PATTERN_MATCHES {
        return Err(FfiError::too_large(format!(
            "`max_matches` {max_matches} exceeds maximum {MAX_FFI_PATTERN_MATCHES}"
        )));
    }
    Ok(ScanOptions {
        executable_only: parsed.executable_only.unwrap_or(false),
        max_matches,
        align: parsed.align.unwrap_or(1),
    })
}

/// Map a [`PatternError`] into the closest [`FfiError`] status code.
pub(crate) fn map_pattern_error(err: PatternError) -> FfiError {
    match err {
        PatternError::TooLong { .. } | PatternError::PatternSetTooLarge { .. } => {
            FfiError::too_large(err.to_string())
        }
        PatternError::Empty | PatternError::AllWildcard | PatternError::LengthMismatch { .. } => {
            FfiError::invalid_arg(err.to_string())
        }
        PatternError::OddNibbles { .. } | PatternError::InvalidHex { .. } => {
            FfiError::parse_error(err.to_string())
        }
    }
}

/// Run `diff` (`mode = "bsim"` default, or `"fast"`) across two `Arc<ProjectSession>`s via an
/// isolated raw-sanitization [`McpServer`] without altering either session's sandbox or policy.
pub(crate) fn diff_sessions_json(
    sess_a: Arc<ProjectSession>,
    sess_b: Arc<ProjectSession>,
    opts_json: Option<&str>,
) -> Result<String, FfiError> {
    let parsed: FfiDiffOptions = parse_opt_dto(opts_json, "opts_json")?;
    let mode = parsed.mode.unwrap_or_else(|| "bsim".to_owned());
    let args = McpDiffToolArgs {
        action: "diff",
        mode,
        target_a: "a",
        target_b: "b",
    };
    invoke_workspace_diff_tool(sess_a, sess_b, args)
}

/// Plan or atomically apply `v1 -> v2` knowledge migration from `old_sess` into `new_sess`.
pub(crate) fn migrate_sessions_json(
    old_sess: Arc<ProjectSession>,
    new_sess: Arc<ProjectSession>,
    opts_json: Option<&str>,
) -> Result<String, FfiError> {
    let parsed: FfiMigrateOptions = parse_opt_dto(opts_json, "opts_json")?;
    let args = McpMigrateToolArgs {
        action: "migrate",
        mode: "bsim",
        target_a: "a",
        target_b: "b",
        dry_run: parsed.dry_run.unwrap_or(false),
        options: parsed.options,
    };
    invoke_workspace_diff_tool(old_sess, new_sess, args)
}

fn invoke_workspace_diff_tool<T: serde::Serialize>(
    sess_a: Arc<ProjectSession>,
    sess_b: Arc<ProjectSession>,
    arguments: T,
) -> Result<String, FfiError> {
    let global = global_sandbox_mode();
    let sb_a = strict_meet_sandbox(sess_a.sandbox_mode().map_err(map_agent_error)?, global);
    let sb_b = strict_meet_sandbox(sess_b.sandbox_mode().map_err(map_agent_error)?, global);
    if sb_a != sb_b {
        return Err(FfiError::invalid_arg(
            "cannot diff or migrate between sessions with mismatched sandbox modes",
        ));
    }
    if sb_a.is_secure() {
        sess_a.set_sandbox_mode(sb_a).map_err(map_agent_error)?;
        sess_b.set_sandbox_mode(sb_b).map_err(map_agent_error)?;
    }
    let mut ws = AgentWorkspace::new();
    ws.set_sandbox_mode(sb_a);
    ws.insert_session("a", sess_a).map_err(map_agent_error)?;
    ws.insert_session("b", sess_b).map_err(map_agent_error)?;
    let mut mcp = McpServer::with_workspace(ws)
        .with_sanitization(OutputSanitization::Raw)
        .with_budget(ResponseBudget::new(
            FFI_DIFF_BUDGET_BYTES,
            FFI_DIFF_BUDGET_BYTES,
        ));
    let req = McpToolsCallRequest {
        jsonrpc: "2.0",
        id: 1,
        method: "tools/call",
        params: McpToolsCallParams {
            name: "diff",
            arguments,
        },
    };
    let req_str = encode_dto(&req)?;
    let raw_resp = mcp
        .handle_request_str(&req_str)
        .ok_or_else(|| FfiError::runtime_error("diff tool produced no response"))?;
    let resp: McpToolsCallResponse = serde_json::from_str(&raw_resp)
        .map_err(|err| FfiError::runtime_error(format!("malformed MCP diff response: {err}")))?;
    if let Some(err_obj) = resp.error {
        let msg = err_obj
            .message
            .unwrap_or_else(|| "diff MCP error".to_owned());
        return Err(FfiError::runtime_error(msg));
    }
    let result = resp
        .result
        .ok_or_else(|| FfiError::runtime_error("missing `result` in diff MCP response"))?;
    let text = result
        .content
        .first()
        .and_then(|item| item.text.as_deref())
        .ok_or_else(|| FfiError::runtime_error("missing content text in diff MCP response"))?;
    if result.is_error {
        let lower = text.to_ascii_lowercase();
        if lower.contains("no project loaded")
            || lower.contains("noprojectloaded")
            || lower.contains("not_found")
            || lower.contains("not found")
        {
            return Err(FfiError::not_found(text));
        }
        if lower.contains("policy_denied") || lower.contains("policy denied") {
            return Err(FfiError::policy_denied(text));
        }
        if lower.contains("exceeds maximum") || lower.contains("too_large") {
            return Err(FfiError::too_large(text));
        }
        if lower.contains("invalid json")
            || lower.contains("parse error")
            || lower.contains("unknown field")
        {
            return Err(FfiError::parse_error(text));
        }
        if lower.contains("invalid") || lower.contains("unknown") || lower.contains("missing") {
            return Err(FfiError::invalid_arg(text));
        }
        return Err(FfiError::runtime_error(text));
    }
    Ok(text.to_owned())
}

/// Assemble one or more `;`- or newline-separated instructions for `arch` at `addr`.
pub(crate) fn assemble_bytes(arch: &str, addr: u64, insn: &str) -> Result<Vec<u8>, FfiError> {
    let parsed_arch = parse_arch(arch).map_err(map_agent_error)?;
    assemble_insn(parsed_arch, addr, insn).map_err(map_agent_error)
}

/// Map an [`AgentError`] into the closest [`FfiError`] status code.
pub(crate) fn map_agent_error(err: AgentError) -> FfiError {
    match &err {
        AgentError::NoProjectLoaded | AgentError::NoIsaLoaded(_) | AgentError::NotFound { .. } => {
            FfiError::not_found(err.to_string())
        }
        AgentError::InvalidArgument(_)
        | AgentError::InvalidHex(_)
        | AgentError::InvalidBase64(_)
        | AgentError::InvalidAddress(_)
        | AgentError::InvalidTypeSpec(_)
        | AgentError::SyntheticVoidPtrDeref { .. }
        | AgentError::BatchRollback { .. }
        | AgentError::UnsupportedBoard(_)
        | AgentError::InvalidClaim(_) => FfiError::invalid_arg(err.to_string()),
        AgentError::LineTooLarge { .. } => FfiError::too_large(err.to_string()),
        AgentError::LockPoisoned(_) => FfiError::panic_error(err.to_string()),
        AgentError::Json(_) | AgentError::Loader(_) | AgentError::Sleigh(_) => {
            FfiError::parse_error(err.to_string())
        }
        AgentError::Query(_) => {
            let msg = err.to_string();
            let lower = msg.to_ascii_lowercase();
            if lower.contains("parse") || lower.contains("syntax") || lower.contains("lex") {
                FfiError::parse_error(msg)
            } else {
                FfiError::runtime_error(msg)
            }
        }
        AgentError::Core(ProgramError::NotFound { .. }) => FfiError::not_found(err.to_string()),
        AgentError::Core(ProgramError::PolicyDenied(_)) => FfiError::policy_denied(err.to_string()),
        AgentError::Core(ProgramError::InvalidPolicy(_)) => FfiError::invalid_arg(err.to_string()),
        AgentError::Core(_)
        | AgentError::Io(_)
        | AgentError::Lift(_)
        | AgentError::Ir(_)
        | AgentError::Decomp(_)
        | AgentError::Emu(_)
        | AgentError::Sys(_)
        | AgentError::NoEmulator
        | AgentError::NoTtdSession
        | AgentError::Unsupported(_) => FfiError::runtime_error(err.to_string()),
    }
}

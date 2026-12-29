//! Read, query, verification, decompilation-export, emulation, and wavefront session operations.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::Arc;

use gndli_core::{
    Address, Annotation, BlockId, Confidence, FuncId, Function, Perms, ProgramView, Provenance,
    ProvenanceKind, RevisionId,
};
use gndli_decomp::{
    AstFunc, DecompileOutput, ExportConfig, ExportRsOptions, ExportedRsTu, ExportedTu,
    F0Accounting, F0Entry, F0Status, StaticStdlibMode, classify_exemption, export_rs_tu, export_tu,
    sanitize_c_ident,
};
use gndli_ir::MidFunc;
use gndli_lift::Lifter;
use gndli_query::{
    ApiHashConfig, ApiHashHit, ConcolicConfig, ConcolicEngine, ConcolicReport, DatalogEngine,
    EvalReport, Finding, PinnedSpan, PromotionConfig, PromotionResult, QueryBudget, Rung,
    RungOutcome, RungStatus, SymTarget, VerifyReport, promote_cwe_findings, run_cwe_suite,
    scan_func_api_hashes_with, verify_f0, verify_f1, verify_f2, verify_f5,
};
use gndli_system::gdb::MonitorHandler;
use gndli_system::sys_sanitizers::SysSanitizerConfig;
use serde::{Deserialize, Serialize};
// HYGIENE: compat wrapper removed in w13-mcp-typed
use serde_json::Value;

use crate::agents::{DeobfAgent, DeobfReport, WavefrontBatch, WavefrontConfig, WavefrontScheduler};
use crate::codec::{encode_hex, format_hex_addr, parse_qualified_address};
use crate::error::{AgentError, SANDBOX_VIOLATION_PREFIX};
use crate::overlay::SourceOverlay;
use crate::session::{DecompileAllOptions, ProjectSession, SessionInner};
use crate::session_emu::{
    EmuRunRequest, EmuRunSummary, EmuSnapshotDto, GpuFrame, SysBootRequest, SysBootSummary,
    SysGpuSpec, TtdSeekDto, commit_symbiosis, emu_snapshot_op, read_machine_virtio_gpu, run_emu,
    run_sys_boot, run_sys_boot_with_display, ttd_seek_op,
};
use crate::session_fuzz::{FuzzRunRequest, FuzzRunSummary, run_fuzz};
use crate::session_mut::resolve_func_in_view;
use crate::session_sys::{
    SysInteractiveConfig, SysInteractiveHooks, SysSanitizedBootOutcome, run_sys_boot_interactive,
    run_sys_boot_with_sanitizers, run_world_machines_dto,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::session_sys::{prepare_emu_gdb, prepare_sys_gdb};
use crate::session_verify_dyn::{DynRungOptions, run_f3, run_f4};
use crate::session_world::WorldRunDto;

/// Extracted printable ASCII string entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StringEntry {
    /// Guest address (hex).
    pub addr: String,
    /// Byte length (excluding NUL terminator).
    pub len: usize,
    /// Enclosing segment name.
    pub segment: String,
    /// Extracted UTF-8 string text.
    pub value: String,
}

/// Single disassembled instruction record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisasmLine {
    /// Instruction address (hex).
    pub addr: String,
    /// Encoded instruction byte length.
    pub len: u8,
    /// Raw bytes encoded as lowercase hex.
    pub bytes: String,
    /// Instruction mnemonic.
    pub mnemonic: String,
    /// Formatted operand string.
    pub operands: String,
}

impl ProjectSession {
    /// Resolve a function by exact name, `func#<id>`, or hex/decimal entry address.
    pub fn resolve_function(&self, selector: &str) -> Result<Function, AgentError> {
        let inner = self.lock()?;
        let view = inner.view()?;
        resolve_func_in_view(&view, selector, inner.default_space())
    }

    /// Scan readable initialized segments for printable ASCII strings (`len >= min_len`).
    pub fn list_strings(
        &self,
        min_len: usize,
        filter: Option<&str>,
    ) -> Result<Vec<StringEntry>, AgentError> {
        let view = self.view()?;
        let min_l = min_len.clamp(2, 1024);
        let needle = filter.map(str::to_ascii_lowercase);
        let mut out = Vec::new();
        for seg in view.segments() {
            if !seg.perms.contains(Perms::READ) || seg.bytes.is_empty() {
                continue;
            }
            let data = seg.bytes.as_ref();
            let mut i = 0usize;
            while i < data.len() {
                if is_printable_ascii(data[i]) {
                    let start = i;
                    while i < data.len() && is_printable_ascii(data[i]) {
                        i += 1;
                    }
                    let len = i - start;
                    if len >= min_l {
                        let s = String::from_utf8_lossy(&data[start..i]).into_owned();
                        let keep = needle
                            .as_ref()
                            .is_none_or(|n| s.to_ascii_lowercase().contains(n));
                        if keep {
                            out.push(StringEntry {
                                addr: format_hex_addr(seg.range.start.saturating_add(start as u64)),
                                len,
                                segment: seg.name.clone(),
                                value: s,
                            });
                        }
                    }
                } else {
                    i += 1;
                }
            }
        }
        Ok(out)
    }

    /// Disassemble a function (`func_or_addr` matching a function) or `count` sequential instructions.
    pub fn disasm(
        &self,
        func: Option<&str>,
        addr: Option<&str>,
        count: usize,
    ) -> Result<Vec<DisasmLine>, AgentError> {
        let max_count = count.clamp(1, 2_000);
        let mut inner = self.lock()?;
        inner.analysis_policy.check_disasm("disasm")?;
        let view = inner.view()?;
        let default_space = inner.default_space();
        let isa = inner.ensure_isa()?;

        if let Some(sel) = func {
            let frec = resolve_func_in_view(&view, sel, default_space)?;
            let lifted = inner.lift_at(frec.entry)?;
            let mut lines = Vec::new();
            for bb in lifted.blocks.values() {
                for inst in &bb.insts {
                    if lines.len() >= max_count {
                        break;
                    }
                    let raw = view
                        .read_bytes(inst.decoded.addr, usize::from(inst.decoded.len))
                        .unwrap_or_default();
                    lines.push(DisasmLine {
                        addr: format_hex_addr(inst.decoded.addr.offset),
                        len: inst.decoded.len,
                        bytes: encode_hex(&raw),
                        mnemonic: inst.decoded.mnemonic.clone(),
                        operands: inst.decoded.operands_text.clone(),
                    });
                }
            }
            return Ok(lines);
        }

        let start_str = addr.ok_or_else(|| {
            AgentError::InvalidArgument("either `func` or `addr` must be supplied".to_string())
        })?;
        let mut cur = parse_qualified_address(start_str, default_space)?;
        let lifter = Lifter::from_compiled_isa_arc(Arc::clone(&isa), Arc::clone(&inner.lift_cache));
        let (norm_addr, mut ctx) = lifter.resolve_entry_context(&view, cur);
        cur = norm_addr;

        let mut lines = Vec::new();
        for _ in 0..max_count {
            let max_len = usize::from(isa.info().max_inst_len.max(1));
            let window = view.memory().read_available(cur, max_len);
            if window.is_empty() {
                break;
            }
            let decoded = match isa.decode(cur, &window, ctx) {
                Ok(d) => d,
                Err(_err) => break,
            };
            let len = usize::from(decoded.len);
            let raw = &window[..len.min(window.len())];
            lines.push(DisasmLine {
                addr: format_hex_addr(decoded.addr.offset),
                len: decoded.len,
                bytes: encode_hex(raw),
                mnemonic: decoded.mnemonic,
                operands: decoded.operands_text,
            });
            ctx = decoded.next_context;
            let Some(next) = cur.checked_add(u64::from(decoded.len)) else {
                break;
            };
            cur = next;
        }
        Ok(lines)
    }

    /// Lift and build `MidFunc` for `func_id`.
    pub fn build_mid_for_func(&self, func_id: FuncId) -> Result<Arc<MidFunc>, AgentError> {
        self.lock()?.mid_for_func(func_id)
    }

    /// Decompile `func_id` (cached by `(RevisionId, FuncId)` with single-flight coalescing),
    /// emitting both ISO C11 and Rust pseudocode for backwards compatibility.
    pub fn decompile_function(&self, func_id: FuncId) -> Result<Arc<DecompileOutput>, AgentError> {
        self.decompile_function_with_format(func_id, true)
    }

    /// Decompile `func_id` honoring `emit_rust` so C-only callers skip redundant Rust emission.
    pub fn decompile_function_with_format(
        &self,
        func_id: FuncId,
        emit_rust: bool,
    ) -> Result<Arc<DecompileOutput>, AgentError> {
        let _guard = self.in_flight.acquire();
        let _span =
            tracing::debug_span!("decompile_function", func_id = func_id.0, emit_rust).entered();
        let (rev, cached) = {
            let inner = self.lock()?;
            inner.analysis_policy.check_decompile("decompile")?;
            let rev = inner.view()?.revision();
            let hit = inner.decomp_cache.get(&(rev, func_id)).and_then(|out| {
                if !emit_rust || inner.decomp_cache_has_rust.contains(&(rev, func_id)) {
                    Some(Arc::clone(out))
                } else {
                    None
                }
            });
            (rev, hit)
        };
        if let Some(hit) = cached {
            return Ok(hit);
        }
        let out = self.sf_decomp.get_or_try_run((rev, func_id), || {
            self.lock()?.decompile_func_with_rust(func_id, emit_rust)
        })?;
        // Re-check decompile policy after single-flight join to close the TOCTOU window where
        // another thread transitioned `DecompilePolicy::Forbidden` while a leader was active.
        {
            let mut inner = self.lock()?;
            if let Err(err) = inner.analysis_policy.check_decompile("decompile") {
                inner.decomp_cache.clear();
                inner.decomp_cache_has_rust.clear();
                return Err(err.into());
            }
        }
        Ok(out)
    }

    /// Decompile executable functions in bottom-up Tarjan SCC wavefront order so recovered
    /// callee prototypes propagate into callers, filtering exempt CRT/thunk functions unless
    /// `opts.include_crt` is `true` and emitting Rust only when `opts.emit_rust` is `true`.
    pub fn decompile_program_wavefront(
        &self,
        opts: DecompileAllOptions,
    ) -> Result<BTreeMap<Address, Arc<DecompileOutput>>, AgentError> {
        let _guard = self.in_flight.acquire();
        self.lock()?.decompile_program_inner(opts)
    }

    /// Configure the [`StaticStdlibMode`] applied to subsequent decompilations and C exports.
    pub fn set_static_stdlib_mode(&self, mode: StaticStdlibMode) -> Result<(), AgentError> {
        let mut inner = self.lock()?;
        inner.set_static_stdlib_mode(mode);
        Ok(())
    }

    /// Build the enriched bidirectional [`SourceOverlay`] for `func_id`.
    pub fn source_overlay(&self, func_id: FuncId) -> Result<SourceOverlay, AgentError> {
        let mut inner = self.lock()?;
        inner.analysis_policy.check_decompile("source_overlay")?;
        let view = inner.view()?;
        let rev = view.revision();
        let frec = view
            .function(func_id)
            .ok_or_else(|| AgentError::NotFound {
                kind: "function",
                id: func_id.to_string(),
            })?
            .clone();
        let out = inner.decompile_func_with_rust(func_id, false)?;
        let findings = inner
            .findings_cache
            .as_ref()
            .filter(|(r, _)| *r == rev)
            .map_or_else(Vec::new, |(_, fs)| fs.clone());
        Ok(SourceOverlay::build(
            frec.entry,
            frec.name,
            &out.c_code,
            &out.source_map,
            &view,
            &inner.ttd_hits,
            &findings,
        ))
    }

    /// Run a `GNDQL` query string over the revision-cached CPG `FactStore`.
    pub fn run_gndql(&self, query: &str, budget: QueryBudget) -> Result<EvalReport, AgentError> {
        let mut inner = self.lock()?;
        let store = inner.ensure_facts()?;
        let engine = DatalogEngine::new(budget);
        let (_updated, report) = engine.run(&store, query)?;
        Ok(report)
    }

    /// Run the built-in `GNDQL` CWE security query suite, returning strictly `F1` findings.
    pub fn cwe_scan(&self) -> Result<Vec<Finding>, AgentError> {
        let mut inner = self.lock()?;
        let rev = inner.view()?.revision();
        if let Some((cached_rev, ref fs)) = inner.findings_cache
            && cached_rev == rev
        {
            return Ok(fs.clone());
        }
        let store = inner.ensure_facts()?;
        let findings = run_cwe_suite(&store, &QueryBudget::default())?;
        inner.findings_cache = Some((rev, findings.clone()));
        Ok(findings)
    }

    /// Run the built-in `GNDQL` CWE suite and attempt bounded `F1 -> F2 -> F3` witness
    /// promotion via [`promote_cwe_findings`] (`PltStubHandler` + `SinkOracle` + optional `z3`).
    pub fn cwe_scan_promoted(
        &self,
        use_z3: bool,
        cfg: PromotionConfig,
    ) -> Result<(Vec<Finding>, Vec<PromotionResult>), AgentError> {
        let backend = if use_z3 {
            crate::sandbox::SmtBackend::Z3
        } else {
            crate::sandbox::SmtBackend::PureRust
        };
        self.cwe_scan_promoted_with_solver(backend, cfg)
    }

    /// Run `F1 -> F2 -> F3` witness promotion using an explicit [`crate::SmtBackend`].
    pub fn cwe_scan_promoted_with_solver(
        &self,
        backend: crate::sandbox::SmtBackend,
        cfg: PromotionConfig,
    ) -> Result<(Vec<Finding>, Vec<PromotionResult>), AgentError> {
        let solver = backend.build_solver(self.sandbox_mode()?)?;
        let f1 = self.cwe_scan()?;
        if f1.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut inner = self.lock()?;
        let view = inner.view()?;
        let isa = inner.ensure_isa()?;
        let mut func_ids: Vec<(Address, FuncId)> = view
            .functions()
            .filter(|f| {
                classify_exemption(f, &view).is_none()
                    && view
                        .segment_at(f.entry)
                        .is_some_and(|s| s.perms.contains(Perms::EXECUTE))
            })
            .map(|f| (f.entry, f.id))
            .collect();
        func_ids.sort();
        let mut mids: Vec<Arc<MidFunc>> = Vec::with_capacity(func_ids.len());
        for (_entry, fid) in func_ids {
            if let Ok(mf) = inner.mid_for_func(fid)
                && !mf.blocks.is_empty()
            {
                mids.push(mf);
            }
        }
        let refs: Vec<&MidFunc> = mids.iter().map(Arc::as_ref).collect();
        let promotions = promote_cwe_findings(&view, &isa, &refs, &f1, solver.as_ref(), &cfg);
        let findings = promotions.iter().map(|p| p.finding.clone()).collect();
        Ok((findings, promotions))
    }

    /// Run bounded concolic symbolic execution seeking inputs reaching `target_block` or `addr`.
    pub fn symbex_reach(
        &self,
        func_selector: &str,
        target_block: Option<u64>,
        target_addr: Option<&str>,
        use_z3: bool,
        config: ConcolicConfig,
    ) -> Result<ConcolicReport, AgentError> {
        let backend = if use_z3 {
            crate::sandbox::SmtBackend::Z3
        } else {
            crate::sandbox::SmtBackend::PureRust
        };
        self.symbex_reach_with_solver(func_selector, target_block, target_addr, backend, config)
    }

    /// Run bounded concolic symbolic execution using an explicit [`crate::SmtBackend`].
    pub fn symbex_reach_with_solver(
        &self,
        func_selector: &str,
        target_block: Option<u64>,
        target_addr: Option<&str>,
        backend: crate::sandbox::SmtBackend,
        config: ConcolicConfig,
    ) -> Result<ConcolicReport, AgentError> {
        let mut inner = self.lock()?;
        let solver = backend.build_solver(inner.sandbox_mode)?;
        let view = inner.view()?;
        let default_space = inner.default_space();
        let frec = resolve_func_in_view(&view, func_selector, default_space)?;
        let mid = inner.mid_for_func(frec.id)?;

        let target = if let Some(bid) = target_block {
            SymTarget::Block(BlockId(bid))
        } else if let Some(a_str) = target_addr {
            SymTarget::Site(parse_qualified_address(a_str, default_space)?)
        } else {
            SymTarget::Return
        };

        let engine = ConcolicEngine::new(config);
        Ok(engine.explore_with_view(&mid, Some(&view), target, solver.as_ref())?)
    }

    /// Run `F0` accounting and optional `F1`..`F5` verification checks with default dynamic
    /// rung options (see [`Self::verify_rungs_with`]).
    pub fn verify_rungs(
        &self,
        rungs: &[String],
        func_selector: Option<&str>,
        cand_selector: Option<&str>,
        cand_spans: Option<&[PinnedSpan]>,
        use_z3: bool,
    ) -> Result<VerifyReport, AgentError> {
        self.verify_rungs_with(
            rungs,
            func_selector,
            cand_selector,
            cand_spans,
            use_z3,
            &DynRungOptions::default(),
        )
    }

    /// Run `F0` accounting and optional `F1`/`F2`/`F3`/`F4`/`F5` verification checks.
    ///
    /// `F3` differentially executes `func` vs `cand_func` in an isolated emulator over
    /// `dyn_opts.f3_inputs` (or deterministic defaults); `F4` compares pre-recorded TTD parity
    /// runs or performs a live deterministic TTD replay of `func` (or the program entry).
    pub fn verify_rungs_with(
        &self,
        rungs: &[String],
        func_selector: Option<&str>,
        cand_selector: Option<&str>,
        cand_spans: Option<&[PinnedSpan]>,
        use_z3: bool,
        dyn_opts: &DynRungOptions,
    ) -> Result<VerifyReport, AgentError> {
        dyn_opts.validate()?;
        let mut inner = self.lock()?;
        if use_z3 {
            inner.sandbox_mode.check_z3()?;
        }
        let view = inner.view()?;
        let default_space = inner.default_space();
        let requested: Vec<String> = if rungs.is_empty() {
            vec!["f0".to_string()]
        } else {
            rungs
                .iter()
                .map(|r| r.trim().to_ascii_lowercase())
                .collect()
        };

        let mut outcomes = Vec::new();
        for r in &requested {
            match r.as_str() {
                "f0" => {
                    let mut accounting = F0Accounting::default();
                    let isa_ready = inner.isa.is_some()
                        || inner.resolved_sleigh_dir().is_some()
                        || inner.cache_dir.is_some();
                    let mut fns: Vec<Function> = view.functions().cloned().collect();
                    fns.sort_by_key(|f| f.id);
                    for f in &fns {
                        if let Some((kind, evidence)) = classify_exemption(f, &view) {
                            let _prev = accounting.entries.insert(
                                f.id,
                                F0Entry {
                                    func_id: f.id,
                                    name: f.name.clone(),
                                    entry: f.entry,
                                    status: F0Status::Exempt { kind, evidence },
                                },
                            );
                        } else if isa_ready
                            && let Ok(mf) = inner.mid_for_func(f.id)
                            && !mf.blocks.is_empty()
                        {
                            let sym =
                                sanitize_c_ident(&f.name, &format!("sub_{:x}", f.entry.offset));
                            let _prev = accounting.entries.insert(
                                f.id,
                                F0Entry {
                                    func_id: f.id,
                                    name: f.name.clone(),
                                    entry: f.entry,
                                    status: F0Status::Exported { symbol: sym },
                                },
                            );
                        }
                    }
                    outcomes.push(verify_f0(&view, &accounting));
                }
                "f1" => match (func_selector, cand_selector) {
                    (Some(orig_s), Some(cand_s)) => {
                        let of = resolve_func_in_view(&view, orig_s, default_space)?;
                        let cf = resolve_func_in_view(&view, cand_s, default_space)?;
                        let om = inner.mid_for_func(of.id)?;
                        let cm = inner.mid_for_func(cf.id)?;
                        outcomes.push(verify_f1(&om, &cm));
                    }
                    _ => outcomes.push(RungOutcome {
                        rung: Rung::F1,
                        status: RungStatus::Inconclusive {
                            reason: "F1 requires both `func` and `cand_func`".to_string(),
                        },
                        score_bps: None,
                    }),
                },
                "f2" => match (func_selector, cand_selector) {
                    (Some(orig_s), Some(cand_s)) => {
                        let of = resolve_func_in_view(&view, orig_s, default_space)?;
                        let cf = resolve_func_in_view(&view, cand_s, default_space)?;
                        let om = inner.mid_for_func(of.id)?;
                        let cm = inner.mid_for_func(cf.id)?;
                        let backend = if use_z3 {
                            crate::sandbox::SmtBackend::Z3
                        } else {
                            crate::sandbox::SmtBackend::PureRust
                        };
                        let solver = backend.build_solver(inner.sandbox_mode)?;
                        outcomes.push(verify_f2(
                            &om,
                            &cm,
                            solver.as_ref(),
                            &ConcolicConfig::default(),
                        ));
                    }
                    _ => outcomes.push(RungOutcome {
                        rung: Rung::F2,
                        status: RungStatus::Inconclusive {
                            reason: "F2 requires both `func` and `cand_func`".to_string(),
                        },
                        score_bps: None,
                    }),
                },
                "f3" => match (func_selector, cand_selector) {
                    (Some(orig_s), Some(cand_s)) => {
                        let of = resolve_func_in_view(&view, orig_s, default_space)?;
                        let cf = resolve_func_in_view(&view, cand_s, default_space)?;
                        outcomes.push(run_f3(&mut inner, &of, &cf, dyn_opts));
                    }
                    _ => outcomes.push(RungOutcome {
                        rung: Rung::F3,
                        status: RungStatus::Inconclusive {
                            reason: "F3 requires both `func` and `cand_func`".to_string(),
                        },
                        score_bps: None,
                    }),
                },
                "f4" => {
                    let f = func_selector
                        .map(|s| resolve_func_in_view(&view, s, default_space))
                        .transpose()?;
                    outcomes.push(run_f4(&mut inner, f.as_ref(), dyn_opts));
                }
                "f5" => {
                    let Some(cands) = cand_spans else {
                        outcomes.push(RungOutcome {
                            rung: Rung::F5,
                            status: RungStatus::Inconclusive {
                                reason: "F5 requires explicit `cand_spans` for relink check"
                                    .to_string(),
                            },
                            score_bps: None,
                        });
                        continue;
                    };
                    let orig_spans: Vec<PinnedSpan> = view
                        .functions()
                        .filter(|f| classify_exemption(f, &view).is_none())
                        .map(|f| PinnedSpan {
                            name: f.name.clone(),
                            addr: f.entry,
                            size: f.size.unwrap_or(0),
                        })
                        .collect();
                    let (outcome, _plan) = verify_f5(&orig_spans, cands);
                    outcomes.push(outcome);
                }
                other => {
                    return Err(AgentError::InvalidArgument(format!(
                        "unsupported verification rung `{other}` (expected f0|f1|f2|f3|f4|f5)"
                    )));
                }
            }
        }

        let subject = func_selector.unwrap_or("project");
        Ok(VerifyReport::new(view.revision(), subject, outcomes))
    }

    /// Deterministically export all non-exempt executable functions to an in-memory ISO C11
    /// header + source translation unit plus [`F0Accounting`]. Never writes files to disk.
    pub fn export_c(&self, fn_prefix: Option<String>) -> Result<ExportedTu, AgentError> {
        let mut inner = self.lock()?;
        inner.analysis_policy.check_decompile("export_c")?;
        let (view, ast_funcs) = collect_export_ast_funcs(&mut inner)?;
        let mut cfg = ExportConfig {
            static_stdlib_mode: inner.decompiler.config().static_stdlib_mode,
            ..ExportConfig::default()
        };
        if fn_prefix.is_some() {
            cfg.fn_prefix = fn_prefix.filter(|p| !p.is_empty());
        }
        Ok(export_tu(&view, &ast_funcs, &cfg)?)
    }

    /// Deterministically export all non-exempt executable functions to an in-memory Rust
    /// Edition 2024 translation unit plus [`F0Accounting`]. Never writes files to disk.
    pub fn export_rs(
        &self,
        fn_prefix: Option<String>,
        emit_main_wrapper: Option<bool>,
    ) -> Result<ExportedRsTu, AgentError> {
        let mut inner = self.lock()?;
        inner.analysis_policy.check_decompile("export_rs")?;
        let (view, ast_funcs) = collect_export_ast_funcs(&mut inner)?;
        let mut opts = ExportRsOptions::default();
        if fn_prefix.is_some() {
            opts.fn_prefix = fn_prefix.filter(|p| !p.is_empty());
        }
        if let Some(emit_main) = emit_main_wrapper {
            opts.emit_main_wrapper = emit_main;
        }
        Ok(export_rs_tu(&view, &ast_funcs, &opts)?)
    }

    /// Run a bounded deterministic coverage-guided fuzzing campaign on the active binary.
    pub fn fuzz_run(&self, req: &FuzzRunRequest) -> Result<FuzzRunSummary, AgentError> {
        let mut inner = self.lock()?;
        run_fuzz(&mut inner, req)
    }

    /// Run `emu_run` on the active program or raw code bytes.
    pub fn emu_run(&self, req: EmuRunRequest) -> Result<EmuRunSummary, AgentError> {
        let mut inner = self.lock()?;
        run_emu(&mut inner, req)
    }

    /// Serve a single user-mode GDB RSP client over TCP in `GdbCompat` mode.
    pub fn emu_serve_gdb<F>(
        &self,
        req: &EmuRunRequest,
        bind_addr: &str,
        enable_ttd: bool,
        on_bound: F,
    ) -> Result<SocketAddr, AgentError>
    where
        F: FnOnce(SocketAddr, bool) -> Result<(), AgentError>,
    {
        self.emu_serve_gdb_with_monitor(req, bind_addr, enable_ttd, None, on_bound)
    }

    /// Serve a single user-mode GDB RSP client over TCP with an optional custom `qRcmd`
    /// (`monitor <cmd>`) handler. Drops the `SessionInner` lock before serving so the handler
    /// may safely query this [`ProjectSession`] (for example `monitor decomp`).
    pub fn emu_serve_gdb_with_monitor<F>(
        &self,
        req: &EmuRunRequest,
        bind_addr: &str,
        enable_ttd: bool,
        monitor: Option<MonitorHandler>,
        on_bound: F,
    ) -> Result<SocketAddr, AgentError>
    where
        F: FnOnce(SocketAddr, bool) -> Result<(), AgentError>,
    {
        let inner = self.lock()?;
        if inner.sandbox_mode.is_secure() {
            return Err(AgentError::InvalidArgument(format!(
                "{SANDBOX_VIOLATION_PREFIX}GDB TCP server (emu_serve_gdb) is forbidden in --secure mode"
            )));
        }
        if req.use_jit {
            inner.sandbox_mode.check_jit()?;
        }
        if crate::session_emu_attack::EmuAttackMode::parse_optional(
            req.attack.as_deref(),
            !req.taint_regs.is_empty(),
        )?
        .is_some()
        {
            return Err(AgentError::InvalidArgument(
                "--attack cannot be combined with `emu_serve_gdb`".to_string(),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut inner = inner;
            let prepared = prepare_emu_gdb(&mut inner, req, bind_addr, enable_ttd)?;
            drop(inner);
            prepared.serve(monitor, on_bound)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _unused = (bind_addr, enable_ttd, monitor, on_bound, inner);
            Err(AgentError::Unsupported(
                "GDB TCP server is unsupported on wasm32".to_string(),
            ))
        }
    }

    /// Execute `emu_snapshot` (`create`, `restore`, `list`) returning a strongly-typed DTO.
    pub fn emu_snapshot_dto(
        &self,
        action: &str,
        name: Option<&str>,
    ) -> Result<EmuSnapshotDto, AgentError> {
        let mut inner = self.lock()?;
        emu_snapshot_op(&mut inner, action, name)
    }

    /// Execute `emu_snapshot` (`create`, `restore`, `list`).
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn emu_snapshot(&self, action: &str, name: Option<&str>) -> Result<Value, AgentError> {
        Ok(serde_json::to_value(self.emu_snapshot_dto(action, name)?)?)
    }

    /// Execute `ttd_seek` (`seek`, `reverse_step`, `reverse_watchpoint`) returning a typed DTO.
    pub fn ttd_seek_dto(
        &self,
        action: &str,
        icount: Option<u64>,
        count: Option<u64>,
        addr: Option<&str>,
        size: Option<u64>,
        is_write: bool,
    ) -> Result<TtdSeekDto, AgentError> {
        let mut inner = self.lock()?;
        let default_space = inner.default_space();
        let parsed_addr = match addr {
            Some(s) => Some(parse_qualified_address(s, default_space)?),
            None => None,
        };
        ttd_seek_op(
            &mut inner,
            action,
            icount,
            count,
            parsed_addr,
            size,
            is_write,
        )
    }

    /// Execute `ttd_seek` (`seek`, `reverse_step`, `reverse_watchpoint`).
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn ttd_seek(
        &self,
        action: &str,
        icount: Option<u64>,
        count: Option<u64>,
        addr: Option<&str>,
        size: Option<u64>,
        is_write: bool,
    ) -> Result<Value, AgentError> {
        Ok(serde_json::to_value(self.ttd_seek_dto(
            action, icount, count, addr, size, is_write,
        )?)?)
    }

    /// Atomically commit dynamic trace discoveries into `ProgramDb`.
    pub fn symbiosis_commit(
        &self,
        clear_trace: bool,
    ) -> Result<(RevisionId, usize, usize, usize), AgentError> {
        let mut inner = self.lock()?;
        self.in_flight.ensure_idle("commit symbiosis")?;
        let res = commit_symbiosis(&mut inner, clear_trace)?;
        inner.prune_stale_caches(res.0);
        Ok(res)
    }

    /// Run multiple named full-system board presets inside a shared [`gndli_system::WorldRuntime`],
    /// returning a strongly-typed [`WorldRunDto`].
    pub fn world_run_dto(
        &self,
        nodes: &[crate::session_sys::WorldNodeRequest],
        quanta: u64,
    ) -> Result<WorldRunDto, AgentError> {
        let mut inner = self.lock()?;
        run_world_machines_dto(&mut inner, nodes, quanta)
    }

    /// Run multiple named full-system board presets inside a shared [`gndli_system::WorldRuntime`].
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn world_run(
        &self,
        nodes: &[crate::session_sys::WorldNodeRequest],
        quanta: u64,
    ) -> Result<Value, AgentError> {
        Ok(serde_json::to_value(self.world_run_dto(nodes, quanta)?)?)
    }

    /// Boot one of the clean-room full-system board presets.
    pub fn sys_boot(&self, req: SysBootRequest) -> Result<SysBootSummary, AgentError> {
        let mut inner = self.lock()?;
        run_sys_boot(&mut inner, req)
    }

    /// Boot a full-system board preset with an optional [`SysGpuSpec`] attached and invoke
    /// `on_frame` on every `VirtioGpu` flush.
    pub fn sys_boot_with_display(
        &self,
        req: SysBootRequest,
        gpu: Option<SysGpuSpec>,
        on_frame: impl FnMut(&GpuFrame),
    ) -> Result<SysBootSummary, AgentError> {
        let mut inner = self.lock()?;
        run_sys_boot_with_display(&mut inner, req, gpu, on_frame)
    }

    /// Boot a full-system board preset interactively with optional `VirtioGpu`, `VirtioInput`,
    /// `SimpleFb`, incremental UART TX/RX streaming, and host slice hooks.
    pub fn sys_boot_interactive<H: SysInteractiveHooks>(
        &self,
        req: SysBootRequest,
        cfg: SysInteractiveConfig,
        hooks: &mut H,
    ) -> Result<SysBootSummary, AgentError> {
        let mut inner = self.lock()?;
        run_sys_boot_interactive(&mut inner, req, cfg, hooks)
    }

    /// Return the latest flushed [`GpuFrame`] from the active machine's `VirtioGpu`, if present.
    pub fn sys_virtio_gpu_framebuffer(&self) -> Result<Option<GpuFrame>, AgentError> {
        let inner = self.lock()?;
        Ok(inner.machine.as_ref().and_then(read_machine_virtio_gpu))
    }

    /// Boot a full-system board preset with kernel sanitizers enabled and execute `req.quanta`
    /// quanta, returning both the boot summary and structured [`gndli_system::sys_sanitizers::SysSanitizerReport`].
    pub fn sys_boot_with_sanitizers(
        &self,
        req: SysBootRequest,
        san_cfg: SysSanitizerConfig,
    ) -> Result<SysSanitizedBootOutcome, AgentError> {
        let mut inner = self.lock()?;
        run_sys_boot_with_sanitizers(&mut inner, req, san_cfg)
    }

    /// Boot a full-system board preset and serve one GDB RSP client over TCP (`GdbCompat` + TTD).
    pub fn sys_serve_gdb<F>(
        &self,
        req: &SysBootRequest,
        bind_addr: &str,
        on_bound: F,
    ) -> Result<SocketAddr, AgentError>
    where
        F: FnOnce(SocketAddr, bool) -> Result<(), AgentError>,
    {
        self.sys_serve_gdb_with_monitor(req, bind_addr, None, on_bound)
    }

    /// Boot a full-system board preset and serve one GDB RSP client over TCP with an optional
    /// custom `qRcmd` (`monitor <cmd>`) handler. Drops the `SessionInner` lock before serving so
    /// the handler may safely query this [`ProjectSession`].
    pub fn sys_serve_gdb_with_monitor<F>(
        &self,
        req: &SysBootRequest,
        bind_addr: &str,
        monitor: Option<MonitorHandler>,
        on_bound: F,
    ) -> Result<SocketAddr, AgentError>
    where
        F: FnOnce(SocketAddr, bool) -> Result<(), AgentError>,
    {
        self.sys_serve_gdb_with_options(req, bind_addr, monitor, None, on_bound)
    }

    /// Boot a full-system board preset and serve one GDB RSP client over TCP with an optional
    /// `qRcmd` monitor handler and optional kernel sanitizer configuration.
    pub fn sys_serve_gdb_with_options<F>(
        &self,
        req: &SysBootRequest,
        bind_addr: &str,
        monitor: Option<MonitorHandler>,
        san_cfg: Option<SysSanitizerConfig>,
        on_bound: F,
    ) -> Result<SocketAddr, AgentError>
    where
        F: FnOnce(SocketAddr, bool) -> Result<(), AgentError>,
    {
        let inner = self.lock()?;
        if inner.sandbox_mode.is_secure() {
            return Err(AgentError::InvalidArgument(format!(
                "{SANDBOX_VIOLATION_PREFIX}GDB TCP server (sys_serve_gdb) is forbidden in --secure mode"
            )));
        }
        if req.use_jit {
            inner.sandbox_mode.check_jit()?;
        }
        if crate::session_emu_attack::SysAttackMode::parse_optional(req.attack.as_deref())?
            .is_some()
        {
            return Err(AgentError::InvalidArgument(
                "--attack cannot be combined with `sys_serve_gdb`".to_string(),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut inner = inner;
            let prepared = prepare_sys_gdb(&mut inner, req, bind_addr, san_cfg)?;
            drop(inner);
            prepared.serve(monitor, on_bound)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _unused = (bind_addr, monitor, san_cfg, on_bound, inner);
            Err(AgentError::Unsupported(
                "GDB TCP server is unsupported on wasm32".to_string(),
            ))
        }
    }

    /// Run [`DeobfAgent::probe_and_deobfuscate`] on `func_selector`.
    pub fn deobf_probe(&self, func_selector: &str) -> Result<DeobfReport, AgentError> {
        self.deobf_probe_and_apply(func_selector, false)
    }

    /// Run [`DeobfAgent::probe_and_deobfuscate_with_mid`] on `func_selector`, optionally caching
    /// the unflattened [`MidFunc`] into `mid_cache` (used by `mid_for_func`, `format_function_ir`,
    /// GNDQL/CWE fact extraction) and clearing stale `decomp_cache`, `facts_cache`, and
    /// `findings_cache` entries when `apply_to_cache` is `true` and a dispatcher was unflattened.
    pub fn deobf_probe_and_apply(
        &self,
        func_selector: &str,
        apply_to_cache: bool,
    ) -> Result<DeobfReport, AgentError> {
        let mut inner = self.lock()?;
        let view = inner.view()?;
        let rev = view.revision();
        let default_space = inner.default_space();
        let frec = resolve_func_in_view(&view, func_selector, default_space)?;
        let lifted = inner.lift_at(frec.entry)?;
        let isa = inner.ensure_isa()?;
        let (report, mid) = DeobfAgent::probe_and_deobfuscate_with_mid(&view, &lifted, &isa)?;
        if apply_to_cache && report.dispatchers_unflattened > 0 {
            let _prev = inner.mid_cache.insert((rev, frec.id), Arc::new(mid));
            let _rm1 = inner.decomp_cache.remove(&(rev, frec.id));
            let _rm2 = inner.decomp_cache_has_rust.remove(&(rev, frec.id));
            inner.facts_cache = None;
            inner.findings_cache = None;
        }
        Ok(report)
    }

    /// Scan `func_selector`'s `MidFunc` constants for API hashes using optional custom `wordlist`
    /// and `seed`, and optionally annotate resolved hits directly into `ProgramDb`.
    pub fn scan_func_api_hashes(
        &self,
        func_selector: &str,
        wordlist: Option<&[String]>,
        seed: Option<u32>,
        annotate: bool,
    ) -> Result<Vec<ApiHashHit>, AgentError> {
        let mut inner = self.lock()?;
        if annotate {
            self.in_flight.ensure_idle("annotate API hash hits")?;
        }
        let view = inner.view()?;
        let base_rev = view.revision();
        let default_space = inner.default_space();
        let frec = resolve_func_in_view(&view, func_selector, default_space)?;
        let mid = inner.mid_for_func(frec.id)?;
        let borrowed: Vec<&str> = wordlist
            .map(|list| list.iter().map(String::as_str).collect())
            .unwrap_or_default();
        let cfg = ApiHashConfig {
            wordlist: wordlist.map(|_| borrowed.as_slice()),
            seed,
            ..ApiHashConfig::default()
        };
        let hits = scan_func_api_hashes_with(&mid, &cfg);
        if annotate && !hits.is_empty() {
            let prov = Provenance::new(
                ProvenanceKind::Agent,
                Confidence::new_clamped(8_500),
                base_rev.seq.saturating_add(1),
                "api_hash_scan",
            )?;
            let new_rev = {
                let db = inner.db.as_mut().ok_or(AgentError::NoProjectLoaded)?;
                let mut tx = db.begin();
                for hit in &hits {
                    let algo_tag = format!("{:?}", hit.algo).to_ascii_lowercase();
                    let key = format!("api_hash.{algo_tag}.{:#x}", hit.hash);
                    let text = hit.candidates.join(", ");
                    tx.put_annotation(Annotation {
                        addr: frec.entry,
                        key,
                        text,
                        provenance: prov.clone(),
                    })?;
                }
                tx.commit()?
            };
            inner.rekey_decomp_caches(base_rev, new_rev);
            if let Some((ref mut wf_rev, _)) = inner.wavefront
                && *wf_rev == base_rev
            {
                *wf_rev = new_rev;
            }
        }
        Ok(hits)
    }

    /// Claim the next bottom-up Tarjan SCC wavefront batch (stored under a leased [`crate::agents::ClaimGuard`]).
    pub fn wavefront_next(
        &self,
        config: WavefrontConfig,
        reset: bool,
    ) -> Result<Option<WavefrontBatch>, AgentError> {
        let mut inner = self.lock()?;
        if inner.fixups.is_paused() {
            return Ok(None);
        }
        let view = inner.view()?;
        let rev = view.revision();
        let needs_build = reset || inner.wavefront.as_ref().is_none_or(|(r, _)| *r != rev);
        if needs_build {
            let prev_sched = if reset {
                None
            } else {
                inner.wavefront.as_ref().map(|(_, s)| s.clone())
            };
            inner.active_claims.clear();
            let isa = inner.ensure_isa()?;
            let lifter =
                Lifter::from_compiled_isa_arc(Arc::clone(&isa), Arc::clone(&inner.lift_cache));
            let sched = WavefrontScheduler::from_program_preserving_completed(
                &view,
                &isa,
                &lifter,
                config,
                prev_sched.as_ref(),
            );
            for (addr, fid) in inner.fixups.blocked_addr_entries() {
                sched.mark_blocked_by_spec(addr, fid)?;
            }
            inner.wavefront = Some((rev, sched));
        }
        let Some((_, ref sched)) = inner.wavefront else {
            return Ok(None);
        };
        let Some(guard) = sched.claim_next()? else {
            return Ok(None);
        };
        let batch = guard.batch().clone();
        let _prev = inner.active_claims.insert(batch.token.clone(), guard);
        Ok(Some(batch))
    }

    /// Complete (or release when `release == true`) a previously claimed wavefront batch token.
    pub fn wavefront_complete(&self, token: &str, release: bool) -> Result<usize, AgentError> {
        let mut inner = self.lock()?;
        let guard = inner
            .active_claims
            .remove(token)
            .ok_or_else(|| AgentError::InvalidClaim(token.to_string()))?;
        if release {
            guard.release()
        } else {
            guard.complete()
        }
    }
}

fn collect_export_ast_funcs(
    inner: &mut SessionInner,
) -> Result<(ProgramView, Vec<AstFunc>), AgentError> {
    let view = inner.view()?;
    let outputs = inner.decompile_program_inner(DecompileAllOptions {
        emit_rust: false,
        include_crt: false,
    })?;
    let ast_funcs = outputs.into_values().map(|out| out.ast.clone()).collect();
    Ok((view, ast_funcs))
}

const fn is_printable_ascii(b: u8) -> bool {
    matches!(b, 0x20..=0x7e | b'\t')
}

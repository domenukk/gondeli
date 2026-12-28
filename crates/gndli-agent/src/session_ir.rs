//! Policy helpers, Mid-IR / P-Code formatting, `BSim` migration, and snapshot-seeded symbex.
//!
//! Kept in a dedicated module to keep `session.rs` and `session_ops.rs` well below the
//! 1,200-LOC repository cap.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use gndli_core::{Address, AnalysisPolicy, BlockId, DecompilePolicy, FuncId, ProgramView};
use gndli_ir::{
    FormattedPcodeOp, IrFormatOptions, format_decoded_inst, format_mid_func, format_mid_func_view,
    format_pcode_ops_view, lower_function_with_info,
};
use gndli_lift::Lifter;
use gndli_loader::{
    BlockSpanMapping, BsimDiffReport, MigrationApplyReport, MigrationOptions, MigrationPlan,
    MigrationStatus, apply_migration_with_block_mappings, plan_migration,
};
use gndli_query::{
    LiveConcolicReport, LiveSeedState, LiveSymbexConfig, SymTarget, SymbolicMemRange,
    concolic_from_emu, concolic_from_snapshot,
};
use serde::{Deserialize, Serialize};
// HYGIENE: compat wrapper removed in w13-mcp-typed
use serde_json::Value;

use crate::codec::{encode_hex, format_hex_addr, parse_qualified_address};
use crate::error::AgentError;
use crate::session::{AgentWorkspace, ProjectSession};
use crate::session_mut::resolve_func_in_view;

fn append_pcode_only_line(text: &mut String, op: &gndli_ir::FormattedPcodeOp) {
    text.push_str("  ");
    if let Some(ref out) = op.output {
        text.push_str(out);
        text.push_str(" = ");
    }
    text.push_str(&op.opcode);
    if !op.inputs.is_empty() {
        text.push(' ');
        text.push_str(&op.inputs.join(", "));
    }
    text.push('\n');
}

/// Output representation selected for `gndli ir` and MCP `disasm` (`action="ir"|"pcode"`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IrOutputMode {
    /// Unoptimized lowered `MidFunc` directly from [`lower_function_with_info`].
    Raw,
    /// Optimized SSA `MidFunc` (default).
    #[default]
    Opt,
    /// Flat per-instruction SLEIGH P-Code operations.
    Pcode,
}

impl IrOutputMode {
    /// Parse `"raw"`, `"opt"`, or `"pcode"` (case-insensitive).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "raw" => Ok(Self::Raw),
            "opt" | "mid" => Ok(Self::Opt),
            "pcode" | "p-code" => Ok(Self::Pcode),
            other => Err(format!(
                "invalid IR mode `{other}` (expected raw, opt, or pcode)"
            )),
        }
    }

    /// Return the canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Opt => "opt",
            Self::Pcode => "pcode",
        }
    }
}

/// Typed P-Code instruction entry serialized inside `FunctionIrOutput::structured`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PcodeInsnDto {
    /// Hex instruction address.
    pub addr: String,
    /// Instruction byte length.
    pub len: u8,
    /// Lowercase hex raw bytes (omitted when disassembly is disallowed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes: Option<String>,
    /// Instruction mnemonic (omitted when disassembly is disallowed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mnemonic: Option<String>,
    /// Formatted operands (omitted when disassembly is disallowed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operands: Option<String>,
    /// Flat formatted SLEIGH P-Code operations.
    pub pcode: Vec<FormattedPcodeOp>,
}

/// Typed P-Code instruction listing serialized inside `FunctionIrOutput::structured`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PcodeListingDto {
    /// Number of decoded instructions.
    pub instruction_count: usize,
    /// Ordered per-instruction P-Code records.
    pub instructions: Vec<PcodeInsnDto>,
}

/// Typed executed library/PLT/import hit emitted by [`ProjectSession::compute_ltrace_and_frontiers_dto`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LtraceEntryDto {
    /// Hex entry address.
    pub addr: String,
    /// Thunk or imported symbol name.
    pub name: String,
    /// Entry classification (`"thunk"` or symbol kind string).
    pub kind: String,
}

/// Formatted Mid-IR or P-Code result for a single function or linear instruction range.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FunctionIrOutput {
    /// Function name (or synthetic `addr_<hex>` for linear range disassembly).
    pub func: String,
    /// Entry address (hex).
    pub entry: String,
    /// Output mode (`"raw"`, `"opt"`, or `"pcode"`).
    pub mode: String,
    /// Deterministic formatted text representation.
    pub text: String,
    /// Structured JSON representation (`FormattedMidFunc` or per-instruction P-Code array).
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub structured: Value,
}

impl ProjectSession {
    /// Monotonically tighten the active [`AnalysisPolicy`] (rejects downgrades).
    ///
    /// Clears any previously cached decompilation outputs when transitioning to
    /// [`DecompilePolicy::Forbidden`].
    pub fn set_analysis_policy(&self, policy: AnalysisPolicy) -> Result<(), AgentError> {
        let mut inner = self.lock()?;
        inner.analysis_policy = inner.analysis_policy.merge(policy)?;
        if inner.analysis_policy.decompile.is_forbidden() {
            inner.decomp_cache.clear();
            inner.decomp_cache_has_rust.clear();
        }
        Ok(())
    }

    /// Return the active [`AnalysisPolicy`] for this session.
    pub fn analysis_policy(&self) -> Result<AnalysisPolicy, AgentError> {
        Ok(self.lock()?.analysis_policy)
    }

    /// Monotonically tighten the active [`DecompilePolicy`] (rejects downgrades).
    ///
    /// Clears any previously cached decompilation outputs when transitioning to
    /// [`DecompilePolicy::Forbidden`].
    pub fn set_decompile_policy(&self, policy: DecompilePolicy) -> Result<(), AgentError> {
        let mut inner = self.lock()?;
        inner.analysis_policy.decompile = inner.analysis_policy.decompile.merge(policy)?;
        if inner.analysis_policy.decompile.is_forbidden() {
            inner.decomp_cache.clear();
            inner.decomp_cache_has_rust.clear();
        }
        Ok(())
    }

    /// Acquire an RAII guard preventing active-program switching, removal, or binary reload
    /// while a mid-flight operation runs on this session.
    #[must_use]
    pub fn acquire_active_guard(&self) -> crate::session_reg::ActiveProgramGuard {
        self.in_flight.acquire()
    }

    /// Return the current number of active [`crate::session_reg::ActiveProgramGuard`]s held.
    #[must_use]
    pub fn active_op_count(&self) -> usize {
        self.in_flight.active()
    }

    /// Return the total number of concurrent decompile calls coalesced by the single-flight cache.
    #[must_use]
    pub fn single_flight_coalesced_count(&self) -> u64 {
        self.sf_decomp.coalesced_count()
    }

    /// Return `true` when `entry` currently has a cached `LiftedFunction` at the active revision.
    pub fn is_lifted_cached(&self, entry: Address) -> Result<bool, AgentError> {
        let inner = self.lock()?;
        let rev = inner.view()?.revision();
        Ok(inner.lifted_cache.contains_key(&(rev, entry)))
    }

    /// Return the active [`DecompilePolicy`].
    pub fn decompile_policy(&self) -> Result<DecompilePolicy, AgentError> {
        Ok(self.lock()?.analysis_policy.decompile)
    }

    /// Format a resolved function's raw Mid-IR, optimized Mid-IR, or flat SLEIGH P-Code.
    ///
    /// Allowed under `--no-decompile` (subject to [`AnalysisPolicy::allow_ir_output`]).
    pub fn format_function_ir(
        &self,
        func_selector: &str,
        mode: IrOutputMode,
        opts: &IrFormatOptions,
    ) -> Result<FunctionIrOutput, AgentError> {
        let mut inner = self.lock()?;
        inner.analysis_policy.check_ir_output("ir")?;
        let view = inner.view()?;
        let default_space = inner.default_space();
        let frec = resolve_func_in_view(&view, func_selector, default_space)?;
        let isa = inner.ensure_isa()?;
        let info = isa.info();

        match mode {
            IrOutputMode::Pcode => {
                let allow_disasm = inner.analysis_policy.allow_disasm;
                let lifted = inner.lift_at(frec.entry)?;
                let mut text = String::new();
                let mut insns = Vec::new();
                for bb in lifted.blocks.values() {
                    for inst in &bb.insts {
                        let ops_view = format_pcode_ops_view(&inst.decoded.ops, Some(info));
                        if allow_disasm {
                            text.push_str(&format_decoded_inst(&inst.decoded, Some(info), opts));
                            let raw = view
                                .read_bytes(inst.decoded.addr, usize::from(inst.decoded.len))
                                .unwrap_or_default();
                            insns.push(PcodeInsnDto {
                                addr: format_hex_addr(inst.decoded.addr.offset),
                                len: inst.decoded.len,
                                bytes: Some(encode_hex(&raw)),
                                mnemonic: Some(inst.decoded.mnemonic.clone()),
                                operands: Some(inst.decoded.operands_text.clone()),
                                pcode: ops_view,
                            });
                        } else {
                            text.push_str(&format!(
                                "; {} ({} bytes)\n",
                                format_hex_addr(inst.decoded.addr.offset),
                                inst.decoded.len
                            ));
                            for op_view in &ops_view {
                                append_pcode_only_line(&mut text, op_view);
                            }
                            insns.push(PcodeInsnDto {
                                addr: format_hex_addr(inst.decoded.addr.offset),
                                len: inst.decoded.len,
                                bytes: None,
                                mnemonic: None,
                                operands: None,
                                pcode: ops_view,
                            });
                        }
                    }
                }
                let listing = PcodeListingDto {
                    instruction_count: insns.len(),
                    instructions: insns,
                };
                Ok(FunctionIrOutput {
                    func: frec.name,
                    entry: format_hex_addr(frec.entry.offset),
                    mode: mode.as_str().to_string(),
                    text,
                    structured: serde_json::to_value(listing)?,
                })
            }
            IrOutputMode::Raw => {
                let lifted = inner.lift_at(frec.entry)?;
                let raw_mid = lower_function_with_info(&lifted, info, isa.compiler_spec(), &view)?;
                let text = format_mid_func(&raw_mid, Some(info), Some(&view), opts);
                let structured = serde_json::to_value(format_mid_func_view(
                    &raw_mid,
                    Some(info),
                    Some(&view),
                    opts,
                ))?;
                Ok(FunctionIrOutput {
                    func: frec.name,
                    entry: format_hex_addr(frec.entry.offset),
                    mode: mode.as_str().to_string(),
                    text,
                    structured,
                })
            }
            IrOutputMode::Opt => {
                let mid = inner.mid_for_func(frec.id)?;
                let text = format_mid_func(&mid, Some(info), Some(&view), opts);
                let structured = serde_json::to_value(format_mid_func_view(
                    &mid,
                    Some(info),
                    Some(&view),
                    opts,
                ))?;
                Ok(FunctionIrOutput {
                    func: frec.name,
                    entry: format_hex_addr(frec.entry.offset),
                    mode: mode.as_str().to_string(),
                    text,
                    structured,
                })
            }
        }
    }

    /// Format flat SLEIGH P-Code for `count` sequential instructions starting at `addr`.
    pub fn format_addr_pcode(
        &self,
        addr: &str,
        count: usize,
        opts: &IrFormatOptions,
    ) -> Result<FunctionIrOutput, AgentError> {
        let max_count = count.clamp(1, 2_000);
        let mut inner = self.lock()?;
        inner.analysis_policy.check_ir_output("pcode")?;
        let view = inner.view()?;
        let default_space = inner.default_space();
        let isa = inner.ensure_isa()?;
        let start = parse_qualified_address(addr, default_space)?;
        let lifter = Lifter::from_compiled_isa_arc(Arc::clone(&isa), Arc::clone(&inner.lift_cache));
        let (mut cur, mut ctx) = lifter.resolve_entry_context(&view, start);
        let info = isa.info();
        let entry_offset = cur.offset;

        let allow_disasm = inner.analysis_policy.allow_disasm;
        let mut text = String::new();
        let mut insns = Vec::new();
        for _ in 0..max_count {
            let max_len = usize::from(info.max_inst_len.max(1));
            let window = view.memory().read_available(cur, max_len);
            if window.is_empty() {
                break;
            }
            let decoded = match isa.decode(cur, &window, ctx) {
                Ok(d) => d,
                Err(_err) => break,
            };
            let ops_view = format_pcode_ops_view(&decoded.ops, Some(info));
            if allow_disasm {
                text.push_str(&format_decoded_inst(&decoded, Some(info), opts));
                let len = usize::from(decoded.len);
                let raw = &window[..len.min(window.len())];
                insns.push(PcodeInsnDto {
                    addr: format_hex_addr(decoded.addr.offset),
                    len: decoded.len,
                    bytes: Some(encode_hex(raw)),
                    mnemonic: Some(decoded.mnemonic),
                    operands: Some(decoded.operands_text),
                    pcode: ops_view,
                });
            } else {
                text.push_str(&format!(
                    "; {} ({} bytes)\n",
                    format_hex_addr(decoded.addr.offset),
                    decoded.len
                ));
                for op_view in &ops_view {
                    append_pcode_only_line(&mut text, op_view);
                }
                insns.push(PcodeInsnDto {
                    addr: format_hex_addr(decoded.addr.offset),
                    len: decoded.len,
                    bytes: None,
                    mnemonic: None,
                    operands: None,
                    pcode: ops_view,
                });
            }
            ctx = decoded.next_context;
            let Some(next) = cur.checked_add(u64::from(decoded.len)) else {
                break;
            };
            cur = next;
        }
        let listing = PcodeListingDto {
            instruction_count: insns.len(),
            instructions: insns,
        };
        Ok(FunctionIrOutput {
            func: format!("addr_{entry_offset:x}"),
            entry: format_hex_addr(entry_offset),
            mode: IrOutputMode::Pcode.as_str().to_string(),
            text,
            structured: serde_json::to_value(listing)?,
        })
    }

    /// Plan (and optionally apply atomically) a `v1 -> v2` knowledge migration from `old_view`
    /// into this session's `ProgramDb`.
    pub fn migrate_from(
        &self,
        old_view: &ProgramView,
        report: &BsimDiffReport,
        opts: &MigrationOptions,
        dry_run: bool,
    ) -> Result<(MigrationPlan, Option<MigrationApplyReport>), AgentError> {
        self.migrate_from_with_block_mappings(old_view, report, &BTreeMap::new(), opts, dry_run)
    }

    /// Variant of [`Self::migrate_from`] relocating interior annotations of modified functions
    /// through `block_mappings` (keyed by new-program [`FuncId`]) via
    /// [`apply_migration_with_block_mappings`].
    pub fn migrate_from_with_block_mappings(
        &self,
        old_view: &ProgramView,
        report: &BsimDiffReport,
        block_mappings: &BTreeMap<FuncId, Vec<BlockSpanMapping>>,
        opts: &MigrationOptions,
        dry_run: bool,
    ) -> Result<(MigrationPlan, Option<MigrationApplyReport>), AgentError> {
        let mut inner = self.lock()?;
        if !dry_run {
            self.in_flight.ensure_idle("migrate program database")?;
        }
        let new_view = inner.view()?;
        let base_rev = new_view.revision();
        let plan = plan_migration(old_view, &new_view, report, opts);
        if dry_run {
            return Ok((plan, None));
        }
        let apply_rep = {
            let db = inner.db.as_mut().ok_or(AgentError::NoProjectLoaded)?;
            apply_migration_with_block_mappings(old_view, db, &plan, block_mappings, opts)?
        };
        let committed_view = inner.view()?;
        let new_rev = committed_view.revision();
        if new_rev != base_rev {
            let reopened: BTreeSet<FuncId> = plan.reopened_functions().into_iter().collect();
            inner.rekey_caches_except(base_rev, new_rev, &reopened);
            if let Some((wf_rev, ref sched)) = inner.wavefront
                && wf_rev == base_rev
            {
                let closed_addrs: BTreeSet<Address> = plan
                    .entries
                    .iter()
                    .filter(|e| e.status == MigrationStatus::IdenticalClosed)
                    .map(|e| e.addr_b)
                    .collect();
                let reopened_addrs: BTreeSet<Address> = plan
                    .entries
                    .iter()
                    .filter(|e| e.status.needs_reopen())
                    .map(|e| e.addr_b)
                    .collect();
                let _synced = sched.sync_names_from_view(&committed_view);
                let _closed = sched.mark_completed_addrs(&closed_addrs);
                let _reopened = sched.reopen_addrs(&reopened_addrs);
                if let Some((ref mut r, _)) = inner.wavefront {
                    *r = new_rev;
                }
            }
        }
        Ok((plan, Some(apply_rep)))
    }

    /// Run snapshot-seeded concolic symbolic execution via [`concolic_from_snapshot`].
    pub fn symbex_from_snapshot(
        &self,
        seed: &LiveSeedState,
        target_block: Option<u64>,
        target_addr: Option<&str>,
        use_z3: bool,
        config: &LiveSymbexConfig,
    ) -> Result<LiveConcolicReport, AgentError> {
        let backend = if use_z3 {
            crate::sandbox::SmtBackend::Z3
        } else {
            crate::sandbox::SmtBackend::PureRust
        };
        self.symbex_from_snapshot_with_solver(seed, target_block, target_addr, backend, config)
    }

    /// Run snapshot-seeded concolic symbolic execution with an explicit [`crate::SmtBackend`].
    pub fn symbex_from_snapshot_with_solver(
        &self,
        seed: &LiveSeedState,
        target_block: Option<u64>,
        target_addr: Option<&str>,
        backend: crate::sandbox::SmtBackend,
        config: &LiveSymbexConfig,
    ) -> Result<LiveConcolicReport, AgentError> {
        let mut inner = self.lock()?;
        let solver = backend.build_solver(inner.sandbox_mode)?;
        let default_space = inner.default_space();
        let isa = if let Some(ref existing) = inner.isa
            && existing.info().arch == seed.arch
        {
            Arc::clone(existing)
        } else {
            let endian = seed
                .arch
                .default_endianness()
                .unwrap_or(gndli_core::Endianness::Little);
            crate::session::load_isa_into_cache(&mut inner, seed.arch, endian)?
        };
        let target = resolve_sym_target(target_block, target_addr, default_space)?;
        Ok(concolic_from_snapshot(
            seed,
            &isa,
            target,
            solver.as_ref(),
            config,
        )?)
    }

    /// Run live-emulator-seeded concolic symbolic execution via [`concolic_from_emu`] without
    /// mutating the active emulator's state.
    pub fn symbex_from_emu(
        &self,
        symbolic_regs: &[&str],
        symbolic_mem_ranges: &[SymbolicMemRange],
        target_block: Option<u64>,
        target_addr: Option<&str>,
        use_z3: bool,
        config: &LiveSymbexConfig,
    ) -> Result<LiveConcolicReport, AgentError> {
        let backend = if use_z3 {
            crate::sandbox::SmtBackend::Z3
        } else {
            crate::sandbox::SmtBackend::PureRust
        };
        self.symbex_from_emu_with_solver(
            symbolic_regs,
            symbolic_mem_ranges,
            target_block,
            target_addr,
            backend,
            config,
        )
    }

    /// Run live-emulator-seeded concolic symbolic execution with an explicit [`crate::SmtBackend`].
    pub fn symbex_from_emu_with_solver(
        &self,
        symbolic_regs: &[&str],
        symbolic_mem_ranges: &[SymbolicMemRange],
        target_block: Option<u64>,
        target_addr: Option<&str>,
        backend: crate::sandbox::SmtBackend,
        config: &LiveSymbexConfig,
    ) -> Result<LiveConcolicReport, AgentError> {
        let mut inner = self.lock()?;
        let solver = backend.build_solver(inner.sandbox_mode)?;
        let default_space = inner.default_space();
        let isa = inner.ensure_isa()?;
        let emu = inner.emu.as_ref().ok_or(AgentError::NoEmulator)?;
        let target = resolve_sym_target(target_block, target_addr, default_space)?;
        Ok(concolic_from_emu(
            emu,
            &isa,
            symbolic_regs,
            symbolic_mem_ranges,
            target,
            solver.as_ref(),
            config,
        )?)
    }

    /// Compute executed library/PLT/import hits (`ltrace`) and unvisited outgoing CFG branch
    /// targets (`frontiers`) as strongly-typed DTOs.
    pub fn compute_ltrace_and_frontiers_dto(
        &self,
    ) -> Result<(Vec<LtraceEntryDto>, Vec<String>), AgentError> {
        let inner = self.lock()?;
        let view = inner.view()?;
        let rev = view.revision();
        let ranges = inner.trace.executed_block_ranges();
        let in_executed = |addr: u64| ranges.iter().any(|r| addr >= r.start && addr < r.end);

        let mut ltrace: Vec<LtraceEntryDto> = Vec::new();
        let mut seen_ltrace = gndli_core::new_fast_set();
        for f in view.functions() {
            if f.is_thunk && in_executed(f.entry.offset) && seen_ltrace.insert(f.entry.offset) {
                ltrace.push(LtraceEntryDto {
                    addr: format_hex_addr(f.entry.offset),
                    name: f.name.clone(),
                    kind: "thunk".to_string(),
                });
            }
        }
        for sym in view.symbols() {
            let is_lib = sym.kind == gndli_core::SymbolKind::Import || sym.name.ends_with("@plt");
            if is_lib && in_executed(sym.addr.offset) && seen_ltrace.insert(sym.addr.offset) {
                ltrace.push(LtraceEntryDto {
                    addr: format_hex_addr(sym.addr.offset),
                    name: sym.name.clone(),
                    kind: sym.kind.to_string(),
                });
            }
        }

        let mut frontiers = BTreeSet::new();
        for (&(r, _entry), lifted) in &inner.lifted_cache {
            if r != rev {
                continue;
            }
            for bb in lifted.blocks.values() {
                if !in_executed(bb.range.start) {
                    continue;
                }
                for edge in &bb.edges {
                    if let Some(tgt) = edge.target
                        && !in_executed(tgt.offset)
                    {
                        let _ins = frontiers.insert(tgt.offset);
                    }
                }
            }
        }
        for edge in view.indirect_edges() {
            if in_executed(edge.from.offset) && !in_executed(edge.to.offset) {
                let _ins = frontiers.insert(edge.to.offset);
            }
        }
        let frontier_hex: Vec<String> = frontiers.into_iter().map(format_hex_addr).collect();
        Ok((ltrace, frontier_hex))
    }

    /// Compute executed library/PLT/import hits (`ltrace`) and unvisited outgoing CFG branch
    /// targets (`frontiers`) from the active session's recorded trace and lifted functions.
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn compute_ltrace_and_frontiers(&self) -> Result<(Vec<Value>, Vec<String>), AgentError> {
        let (entries, frontiers) = self.compute_ltrace_and_frontiers_dto()?;
        let mut vals = Vec::with_capacity(entries.len());
        for entry in entries {
            vals.push(serde_json::to_value(entry)?);
        }
        Ok((vals, frontiers))
    }

    /// Capture a portable [`LiveSeedState`] from the active emulator (or return `NoEmulator`).
    pub fn capture_live_seed(
        &self,
        mem_ranges: &[(Address, u64)],
        symbolic_regs: Vec<String>,
        symbolic_mem_ranges: Vec<SymbolicMemRange>,
    ) -> Result<LiveSeedState, AgentError> {
        let inner = self.lock()?;
        let emu = inner.emu.as_ref().ok_or(AgentError::NoEmulator)?;
        Ok(LiveSeedState::from_emu(
            emu,
            mem_ranges,
            symbolic_regs,
            symbolic_mem_ranges,
        )?)
    }
}

fn resolve_sym_target(
    target_block: Option<u64>,
    target_addr: Option<&str>,
    default_space: gndli_core::AddressSpaceId,
) -> Result<SymTarget, AgentError> {
    if let Some(bid) = target_block {
        Ok(SymTarget::Block(BlockId(bid)))
    } else if let Some(a_str) = target_addr {
        Ok(SymTarget::Site(parse_qualified_address(
            a_str,
            default_space,
        )?))
    } else {
        Ok(SymTarget::Return)
    }
}

impl AgentWorkspace {
    /// Apply `policy` to all existing and future sessions in this workspace.
    pub fn set_analysis_policy(&mut self, policy: AnalysisPolicy) {
        self.set_analysis_policy_inner(policy);
    }
}

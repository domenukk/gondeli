//! Tier-0 P-Code oracle interpreter ([`Emulator`]) with instruction-atomic fault rollback.

use std::collections::BTreeSet;
use std::sync::Arc;

use gndli_core::{AddrRange, Address, ArchId, FastMap, ShadowTagMode, Varnode, new_fast_map};
use gndli_lift::{BasicBlock, apply_callotherfixups, tmode_mask_and_value};
use gndli_sleigh::{
    CompiledIsa, ContextFieldDef, ContextState, DecodedInst, Decoder, IsaInfo, PcodeOp,
    SystemOverlaySpec,
};
use serde::{Deserialize, Serialize};

mod api;
mod decode;
mod ops;
mod ops_fast;
mod rep;
use decode::{
    CachedDecode, has_mid_inst_next_cbranch, is_exclusive_load_mnemonic, unreachable_guard,
};
pub(crate) use decode::{collect_zero_regs, is_zero_reg_for_isa};
use ops::{OpFlow, X86ShiftOfFixup};

use crate::alloc_wire::{EmuExtras, EmuExtrasSnapshot};
use crate::error::{EmuExit, MemAccessFault, MemFaultKind, SanitizerKind};
use crate::mem::{MemSnapshot, SoftMmu};
use crate::overlay_handlers::{
    DefaultUserOpHandler, FidelityTracker, NondetSource, SyscallHandler, UserOpHandler,
};
use crate::sanitizer::{AsanLite, CodeInjector, SanitizerConfig, ShadowCallStack};
use crate::shadow::{ShadowSnapshot, ShadowState};
use crate::state::{CpuState, UndoLog};
use crate::symbiosis::TraceCollector;
use crate::value::{Value, validate_width};

/// Default per-instruction P-Code op limit guarding against runaway intra-instruction loops.
pub const DEFAULT_MAX_PCODE_OPS_PER_INSN: u32 = 65_536;

/// Default inline decoded-instruction cache capacity.
pub const DEFAULT_DECODE_CACHE_CAPACITY: usize = 262_144;

/// Maximum instruction fetch window in bytes (covers 15-byte x86 + delay slots).
const MAX_FETCH_BYTES: usize = 32;

/// Runtime configuration for [`Emulator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EmulatorConfig {
    /// Maximum intra-instruction P-Code ops executed before trapping (guards loops that do
    /// not return to `inst_start`).
    pub max_pcode_ops_per_insn: u32,
    /// When `true`, return [`EmuExit::SelfModifyingCode`] immediately after a non-idempotent
    /// write hits `IN_CODE_CACHE` (otherwise record it in `SoftMmu::smc_events` and continue).
    pub stop_on_smc: bool,
    /// Enforce [`crate::PagePerm::EXEC`] on instruction fetches.
    pub check_exec_perm: bool,
    /// Inline sanitizer settings.
    pub sanitizers: SanitizerConfig,
    /// Cache decoded instructions in memory (verified against live raw bytes on every hit).
    pub enable_decode_cache: bool,
    /// Maximum number of entries in the decode cache.
    pub decode_cache_capacity: usize,
    /// When `true`, mark executed instruction bytes with `PagePerm::IN_CODE_CACHE`.
    pub mark_executed_code: bool,
}

impl Default for EmulatorConfig {
    fn default() -> Self {
        Self {
            max_pcode_ops_per_insn: DEFAULT_MAX_PCODE_OPS_PER_INSN,
            stop_on_smc: false,
            check_exec_perm: true,
            sanitizers: SanitizerConfig::default(),
            enable_decode_cache: true,
            decode_cache_capacity: DEFAULT_DECODE_CACHE_CAPACITY,
            mark_executed_code: false,
        }
    }
}

/// Complete, CoW-backed execution snapshot of an [`Emulator`].
#[derive(Clone, Debug)]
pub struct EmuSnapshot {
    /// Architectural vCPU state.
    pub cpu: CpuState,
    /// Copy-on-write SoftMMU snapshot.
    pub mem: MemSnapshot,
    /// Shadow call stack state.
    pub shadow_stack: ShadowCallStack,
    /// Accumulated fidelity counts.
    pub fidelity: FidelityTracker,
    shadow: Option<ShadowSnapshot>,
    asan: Option<AsanLite>,
    extras: Option<EmuExtrasSnapshot>,
}

/// Internal outcome of executing one guest instruction (or a slice of `REP` iterations).
enum StepOutcome {
    /// Completed `steps` guest instructions/iterations without stopping.
    Continue(u64),
    /// Stopped after executing `steps` with `exit`.
    Stop(u64, EmuExit),
}

/// Control-flow transfer recorded during P-Code execution of one instruction.
#[derive(Clone, Copy, Debug)]
struct BranchTransfer {
    target: Address,
    is_indirect: bool,
    is_call: bool,
    is_return: bool,
}

#[derive(Clone, Copy)]
struct TModeCommit {
    mask: ContextState,
    val: ContextState,
}

/// Tier-0 P-Code oracle interpreter (single semantic reference for all Gondeli JIT tiers).
pub struct Emulator {
    decoder: Arc<dyn Decoder>,
    info: IsaInfo,
    spec_digest: [u8; 32],
    cpu: CpuState,
    mmu: SoftMmu,
    config: EmulatorConfig,
    breakpoints: BTreeSet<Address>,
    breakpoints_epoch: u64,
    overlay: SystemOverlaySpec,
    has_overlay_fixups: bool,
    current_insn_atomic: bool,
    user_op_handler: Box<dyn UserOpHandler>,
    syscall_handler: Option<Box<dyn SyscallHandler>>,
    nondet: Option<Box<dyn NondetSource>>,
    shadow_stack: ShadowCallStack,
    shadow: ShadowState,
    asan: Option<AsanLite>,
    extras: Option<Box<EmuExtras>>,
    injector: Option<Box<dyn CodeInjector>>,
    fidelity: FidelityTracker,
    undo: UndoLog,
    undo_active: bool,
    decode_cache: FastMap<(Address, ContextState), CachedDecode>,
    zero_regs: Vec<Varnode>,
    tmode_field: Option<ContextFieldDef>,
    tmode_commits: [TModeCommit; 2],
    of_vn: Option<Varnode>,
    ignore_bp_once: bool,
}

impl std::fmt::Debug for Emulator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Emulator")
            .field("language_id", &self.info.language_id)
            .field("arch", &self.info.arch)
            .field("pc", &self.cpu.pc)
            .field("icount", &self.cpu.icount)
            .field("breakpoints", &self.breakpoints.len())
            .finish_non_exhaustive()
    }
}

impl Emulator {
    /// Construct an [`Emulator`] from a compiled SLEIGH ISA, automatically attaching its
    /// [`SystemOverlaySpec`] and initializing `.pspec` tracked registers.
    #[must_use]
    pub fn from_compiled_isa(isa: Arc<CompiledIsa>) -> Self {
        let overlay = isa.overlay().clone();
        let tracked: Vec<(Varnode, u64)> =
            isa.tracked_regs().iter().map(|(&k, &v)| (k, v)).collect();
        let mut emu = Self::new(isa, EmulatorConfig::default());
        emu.has_overlay_fixups = overlay.entries.values().any(|e| e.fixup_pcode.is_some());
        emu.overlay = overlay;
        for (vn, val) in tracked {
            if let Ok(len) = validate_width(vn.size as usize) {
                unreachable_guard(&mut emu, vn, val, len);
            }
        }
        emu
    }

    /// Construct an [`Emulator`] from any [`Decoder`] and [`EmulatorConfig`].
    #[must_use]
    pub fn new(decoder: Arc<dyn Decoder>, config: EmulatorConfig) -> Self {
        let info = decoder.isa_info().clone();
        let spec_digest = decoder.spec_digest();
        let mut mmu = SoftMmu::new();
        mmu.set_check_uninit(config.sanitizers.msan_uninit);
        let cpu = CpuState::new(&info);
        let zero_regs = collect_zero_regs(&info);
        let tmode_field = info.context_field("TMode").cloned();
        let tmode_commits = if matches!(info.arch, ArchId::Arm | ArchId::Thumb) {
            let (m0, v0) = tmode_mask_and_value(&info, false);
            let (m1, v1) = tmode_mask_and_value(&info, true);
            [
                TModeCommit { mask: m0, val: v0 },
                TModeCommit { mask: m1, val: v1 },
            ]
        } else {
            [
                TModeCommit {
                    mask: ContextState::ZERO,
                    val: ContextState::ZERO,
                },
                TModeCommit {
                    mask: ContextState::ZERO,
                    val: ContextState::ZERO,
                },
            ]
        };
        let of_vn = if matches!(info.arch, ArchId::X86 | ArchId::X86_64) {
            info.registers.varnode_by_name("OF")
        } else {
            None
        };
        let overlay = SystemOverlaySpec::default_overlay_for(info.arch);
        let has_overlay_fixups = overlay.entries.values().any(|e| e.fixup_pcode.is_some());
        let shadow_stack = ShadowCallStack::new(config.sanitizers.shadow_stack_max_depth);
        let asan = if config.sanitizers.asan_heap {
            Some(AsanLite::new(
                info.default_space,
                0x6000_0000,
                0x0400_0000,
                config.sanitizers.asan_redzone,
                config.sanitizers.asan_quarantine_limit,
            ))
        } else {
            None
        };
        Self {
            decoder,
            info,
            spec_digest,
            cpu,
            mmu,
            config,
            breakpoints: BTreeSet::new(),
            breakpoints_epoch: 0,
            overlay,
            has_overlay_fixups,
            current_insn_atomic: false,
            user_op_handler: Box::new(DefaultUserOpHandler),
            syscall_handler: None,
            nondet: None,
            shadow_stack,
            shadow: ShadowState::new(ShadowTagMode::Off),
            asan,
            extras: None,
            injector: None,
            fidelity: FidelityTracker::new(),
            undo: UndoLog::default(),
            undo_active: true,
            decode_cache: new_fast_map(),
            zero_regs,
            tmode_field,
            tmode_commits,
            of_vn,
            ignore_bp_once: false,
        }
    }

    /// Execute a single guest instruction (or single `REP` iteration).
    ///
    /// Returns [`EmuExit::StepLimit`] upon normal completion without a trap/exit.
    pub fn step_insn(&mut self) -> EmuExit {
        self.run(1)
    }

    /// Execute up to `max_insns` guest instructions (and `REP` iterations).
    pub fn run(&mut self, max_insns: u64) -> EmuExit {
        self.run_inner(max_insns, None)
    }

    /// Execute up to `max_insns` while recording executed ranges, indirect edges, and SMC
    /// byte patches into `collector`.
    pub fn run_with_trace(&mut self, max_insns: u64, collector: &mut TraceCollector) -> EmuExit {
        self.run_inner(max_insns, Some(collector))
    }

    /// Execute a pre-lifted [`BasicBlock`] once (up to its instructions), stopping on exit or
    /// after leaving the block's final instruction.
    pub fn run_block(&mut self, block: &BasicBlock, max_insns: u64) -> EmuExit {
        if self.cpu.halted {
            return EmuExit::Halted;
        }
        let mut remaining = max_insns;
        for lifted in &block.insts {
            if remaining == 0 {
                return EmuExit::StepLimit;
            }
            if self.cpu.pc != lifted.decoded.addr {
                break;
            }
            if !self.ignore_bp_once && self.breakpoints.contains(&self.cpu.pc) {
                self.ignore_bp_once = true;
                return EmuExit::Breakpoint(self.cpu.pc);
            }
            self.ignore_bp_once = false;
            match self.exec_decoded(&lifted.decoded, remaining, None) {
                StepOutcome::Continue(used) => remaining = remaining.saturating_sub(used),
                StepOutcome::Stop(_used, exit) => return exit,
            }
        }
        EmuExit::StepLimit
    }

    fn run_inner(&mut self, max_insns: u64, mut trace: Option<&mut TraceCollector>) -> EmuExit {
        if self.cpu.halted {
            return EmuExit::Halted;
        }
        let mut remaining = max_insns;
        while remaining > 0 {
            let pc = self.cpu.pc;
            if let Some(ex) = self.extras.as_deref_mut()
                && let Some(exit_or_hit) =
                    ex.try_dispatch_alloc(pc, &mut self.cpu, &mut self.mmu, &self.info)
            {
                match exit_or_hit {
                    Ok(()) => {
                        if self.config.sanitizers.shadow_call_stack
                            && let Err(exit) = self.shadow_stack.pop_and_check(pc, self.cpu.pc)
                        {
                            return exit;
                        }
                        self.ignore_bp_once = false;
                        remaining = remaining.saturating_sub(1);
                        continue;
                    }
                    Err(exit) => return exit,
                }
            }
            if !self.ignore_bp_once && self.breakpoints.contains(&pc) {
                self.ignore_bp_once = true;
                if let Some(bus) = self.extras.as_deref().and_then(|e| e.vmi.as_ref()) {
                    bus.publish(&crate::vmi::VmiEvent::Breakpoint(pc));
                }
                return EmuExit::Breakpoint(pc);
            }
            self.ignore_bp_once = false;
            let entry = match self.decode_cached_meta(pc, self.cpu.context) {
                Ok(d) => d,
                Err(exit) => return exit,
            };
            let decoded = entry.inst;
            if self.config.mark_executed_code || trace.is_some() {
                let span = u64::from(decoded.len) + u64::from(decoded.delay_slot_bytes);
                if let Err(fault) = self.mmu.mark_code_range(pc, span) {
                    return self.upgrade_mem_fault(fault);
                }
            }
            match self.exec_decoded_inner(
                &decoded,
                remaining,
                trace.as_deref_mut(),
                entry.can_fault,
            ) {
                StepOutcome::Continue(used) => {
                    remaining = remaining.saturating_sub(used);
                }
                StepOutcome::Stop(_used, exit) => return exit,
            }
        }
        EmuExit::StepLimit
    }

    fn exec_decoded(
        &mut self,
        decoded: &DecodedInst,
        budget: u64,
        trace: Option<&mut TraceCollector>,
    ) -> StepOutcome {
        self.exec_decoded_inner(decoded, budget, trace, true)
    }

    fn exec_decoded_inner(
        &mut self,
        decoded: &DecodedInst,
        mut budget: u64,
        mut trace: Option<&mut TraceCollector>,
        inst_can_fault: bool,
    ) -> StepOutcome {
        let mut spliced_storage: Option<DecodedInst> = None;
        let overlay_spliced = if self.has_overlay_fixups
            && decoded.ops.iter().any(|op| op.op == PcodeOp::CallOther)
        {
            let mut candidate = decoded.clone();
            let replaced =
                apply_callotherfixups(&mut candidate, &self.info, Some(&self.overlay), &[]);
            if replaced > 0 {
                for op in &decoded.ops {
                    if op.op == PcodeOp::CallOther
                        && let Some(uid) = op.user_op
                        && let Some(name) = self.info.user_op_name(uid)
                        && let Some(entry) = self.overlay.get(name)
                        && entry.fixup_pcode.is_some()
                    {
                        self.fidelity.record(name, entry.fidelity);
                    }
                }
                spliced_storage = Some(candidate);
                true
            } else {
                false
            }
        } else {
            false
        };
        let decoded = spliced_storage.as_ref().unwrap_or(decoded);

        let addr = decoded.addr;
        let inst_next = decoded.fallthrough_addr();
        let entry_ctx = self.cpu.context;
        let smc_before = self.mmu.smc_event_count();
        let shadow_before = self.shadow_stack.depth();
        let allow_inst_start_loop = has_mid_inst_next_cbranch(decoded, &self.info);
        let is_exclusive_load = is_exclusive_load_mnemonic(self.info.arch, &decoded.mnemonic);
        let is_atomic_insn = is_exclusive_load
            || is_atomic_insn_mnemonic(self.info.arch, &decoded.mnemonic, decoded, &self.info);
        let is_arm_thumb = matches!(self.info.arch, ArchId::Arm | ArchId::Thumb);
        let mut steps_used = 0u64;

        let inj_active = self
            .injector
            .as_deref()
            .is_some_and(CodeInjector::is_active);
        if inj_active && let Some(inj) = self.injector.as_deref_mut() {
            inj.on_insn_start(addr, decoded, &self.cpu);
        }
        if let Some(tr) = trace.as_deref_mut() {
            tr.record_insn(addr, decoded.len);
        }

        // x86 SLEIGH lowers `HLT` as `{ goto inst_start; }` with no CALLOTHER.
        if matches!(self.info.arch, ArchId::X86 | ArchId::X86_64)
            && decoded.mnemonic.eq_ignore_ascii_case("HLT")
        {
            self.cpu.halted = true;
            self.cpu.icount = self.cpu.icount.saturating_add(1);
            return StepOutcome::Stop(1, EmuExit::Halted);
        }

        match self.try_fast_x86_rep(decoded, addr, inst_next, budget, trace.is_some()) {
            rep::RepFastResult::NotApplicable => {}
            rep::RepFastResult::Partial(done) => {
                steps_used += done;
                budget -= done;
            }
            rep::RepFastResult::Done(outcome) => return outcome,
        }

        self.current_insn_atomic = is_atomic_insn;
        self.cpu.reg_file.clear_unique();
        let shadow_on = self.shadow.mode().is_enabled();
        if shadow_on {
            self.shadow.begin_undo();
        }
        let use_undo = inst_can_fault
            || overlay_spliced
            || inj_active
            || shadow_on
            || trace.is_some()
            || self.config.sanitizers.shadow_call_stack
            || self.config.stop_on_smc
            || allow_inst_start_loop
            || is_exclusive_load
            || decoded.ops.len() > (self.config.max_pcode_ops_per_insn as usize);
        self.undo_active = use_undo;
        if use_undo {
            self.undo.begin(&self.cpu, &self.mmu, shadow_before);
        }
        // Sync architectural PC register before running P-Code (ARM/Thumb read PC+8/PC+4).
        if is_arm_thumb && let Some(pc_vn) = self.cpu.pc_varnode() {
            let is_thumb = match self.tmode_field.as_ref() {
                Some(f) => match entry_ctx.get(f) {
                    Ok(v) => v != 0,
                    Err(_err) => false, // HYGIENE: context field validated at init
                },
                None => false,
            };
            let pc_bias = if is_thumb { 4u64 } else { 8u64 };
            if let Ok(len) = validate_width(pc_vn.size as usize) {
                let val = Value::from_u64(addr.offset.wrapping_add(pc_bias), len);
                let res = if use_undo {
                    self.cpu.write_varnode_logged(pc_vn, &val, &mut self.undo)
                } else {
                    self.cpu.write_varnode(pc_vn, &val)
                };
                if let Err(err) = res {
                    return self.rollback_with(steps_used, EmuExit::HostTrap(err.to_string()));
                }
            }
        }

        let op_count = decoded.ops.len();
        let mut op_idx = 0usize;
        let mut ops_executed = 0u32;
        let mut branch: Option<BranchTransfer> = None;
        let mut pending_tmode: Option<bool> = None;
        // `decode_cache` hits re-fetch and byte-compare the instruction through the live mapping,
        // so `IC`/`ISB`/TLB-epoch `flush_icache` signals never require dropping the whole cache.
        let mut flush_icache = false;
        let mut deferred_exit: Option<EmuExit> = None;
        let mut shift_fixup = if let Some(of_vn) = self.of_vn
            && (decoded.mnemonic.eq_ignore_ascii_case("SHR")
                || decoded.mnemonic.eq_ignore_ascii_case("SHRD"))
        {
            let prev_of = self.cpu.read_varnode(of_vn).is_ok_and(|v| !v.is_zero());
            Some(X86ShiftOfFixup {
                is_shrd: decoded.mnemonic.eq_ignore_ascii_case("SHRD"),
                prev_of,
                width: 0,
                op1_sign: None,
                count: 0,
                res_sign: None,
            })
        } else {
            None
        };

        while op_idx < op_count {
            ops_executed += 1;
            if ops_executed > self.config.max_pcode_ops_per_insn {
                return self.rollback_with(
                    steps_used,
                    EmuExit::HostTrap(format!(
                        "exceeded max_pcode_ops_per_insn ({}) at {addr}",
                        self.config.max_pcode_ops_per_insn
                    )),
                );
            }
            let inst = &decoded.ops[op_idx];
            match self.exec_pcode_op(
                inst,
                decoded,
                op_idx,
                inst_next,
                allow_inst_start_loop,
                is_exclusive_load,
                &mut pending_tmode,
                &mut flush_icache,
                &mut shift_fixup,
            ) {
                Ok(OpFlow::Next) => {
                    op_idx += 1;
                }
                Ok(OpFlow::JumpOp(target_idx)) => {
                    if target_idx == op_count {
                        break;
                    }
                    if target_idx == 0 {
                        // Completed one iteration of a `REP`-style `inst_start` loop: commit
                        // state so a fault on iteration i+1 rolls back to iteration i+1!
                        self.undo.commit();
                        self.cpu.reg_file.clear_unique();
                        if self.shadow.mode().is_enabled() {
                            self.shadow.commit_undo();
                            self.shadow.clear_unique();
                        }
                        self.cpu.icount = self.cpu.icount.saturating_add(1);
                        steps_used += 1;
                        budget -= 1;
                        if budget == 0 {
                            self.cpu.pc = addr;
                            self.cpu.sync_pc_to_reg();
                            return self.finish_smc(
                                steps_used,
                                smc_before,
                                EmuExit::StepLimit,
                                trace,
                            );
                        }
                        self.undo
                            .begin(&self.cpu, &self.mmu, self.shadow_stack.depth());
                        if self.shadow.mode().is_enabled() {
                            self.shadow.begin_undo();
                        }
                        ops_executed = 0;
                    }
                    op_idx = target_idx;
                }
                Ok(OpFlow::Branch(xfer)) => {
                    branch = Some(xfer);
                    break;
                }
                Ok(OpFlow::Exit(exit)) => {
                    deferred_exit = Some(exit);
                    break;
                }
                Err(fault_exit) => {
                    return self.rollback_with(steps_used, fault_exit);
                }
            }
        }

        self.current_insn_atomic = false;

        // Propagate any synchronous trap armed by an instrumentation callback (e.g. UBSan).
        if let Some(inj) = self.injector.as_deref_mut()
            && let Some(trap) = inj.take_pending_trap()
        {
            return self.rollback_with(steps_used, trap);
        }

        // Compensate for upstream x86 SLEIGH `shrflags`/`shrdflags` `OF` bug (`ia.sinc:2218,2223`).
        if deferred_exit.is_none()
            && let Some(fix) = shift_fixup
            && let Some(of_vn) = self.of_vn
            && let Some(op1_s) = fix.op1_sign
        {
            let new_of = match fix.count {
                0 => Some(fix.prev_of),
                1 if fix.is_shrd => fix.res_sign.map(|r_s| op1_s ^ r_s),
                1 => Some(op1_s),
                _ => None,
            };
            if let Some(bit) = new_of
                && let Ok(len) = validate_width(of_vn.size as usize)
            {
                let v = Value::from_bool(bit, len);
                let res = if use_undo {
                    self.cpu.write_varnode_logged(of_vn, &v, &mut self.undo)
                } else {
                    self.cpu.write_varnode(of_vn, &v)
                };
                if let Err(err) = res {
                    return self.rollback_with(steps_used, EmuExit::HostTrap(err.to_string()));
                }
            }
        }

        // Shadow call stack verification on taken Call/CallInd/Return.
        if self.config.sanitizers.shadow_call_stack
            && let Some(xfer) = branch
        {
            if xfer.is_call {
                if let Err(trap) = self.shadow_stack.push(addr, inst_next) {
                    return self.rollback_with(steps_used, trap);
                }
            } else if xfer.is_return {
                let mut check_target = xfer.target;
                if is_arm_thumb {
                    check_target.offset &= !1;
                }
                if let Err(trap) = self.shadow_stack.pop_and_check(addr, check_target) {
                    return self.rollback_with(steps_used, trap);
                }
            }
        }

        // Compute next PC and next decoder context.
        let (mut next_pc, next_ctx) = if let Some(xfer) = branch {
            let mut tgt = xfer.target;
            let mut ctx =
                entry_ctx.apply_noflow_clear(self.info.noflow_mask, self.info.default_context);
            for &(commit_addr, mask, val) in &decoded.context_commits {
                if commit_addr == tgt
                    || (is_arm_thumb
                        && commit_addr.space == tgt.space
                        && commit_addr.offset == (tgt.offset & !1))
                {
                    ctx = ctx.apply_commit(mask, val);
                }
            }
            if is_arm_thumb {
                if let Some(thumb) = pending_tmode {
                    let tc = self.tmode_commits[usize::from(thumb)];
                    ctx = ctx.apply_commit(tc.mask, tc.val);
                    tgt.offset &= !1;
                } else if (xfer.is_indirect || xfer.is_return) && (tgt.offset & 1) != 0 {
                    let tc = self.tmode_commits[1];
                    ctx = ctx.apply_commit(tc.mask, tc.val);
                    tgt.offset &= !1;
                }
            }
            if inj_active && let Some(inj) = self.injector.as_deref_mut() {
                inj.on_edge(addr, tgt, xfer.is_indirect);
            }
            if xfer.is_indirect
                && !xfer.is_return
                && let Some(tr) = trace.as_deref_mut()
            {
                tr.record_indirect_edge(addr, tgt);
            }
            (tgt, ctx)
        } else {
            let mut ctx = decoded.next_context;
            if is_arm_thumb && let Some(thumb) = pending_tmode {
                let tc = self.tmode_commits[usize::from(thumb)];
                ctx = ctx.apply_commit(tc.mask, tc.val);
            }
            (inst_next, ctx)
        };

        // Mask address to default space width (e.g. 32-bit wrap on ARM/x86/RV32).
        if self.info.addr_bits < 64 && next_pc.space == self.info.default_space {
            let mask = (1u64 << self.info.addr_bits) - 1;
            next_pc.offset &= mask;
        }
        // Keep `pc` at the trap instruction for Breakpoint / Halted, advance for SyscallExit / normal.
        if let Some(exit) = deferred_exit {
            let advance = matches!(exit, EmuExit::SyscallExit(_));
            if use_undo {
                self.undo.commit();
            }
            self.undo_active = true;
            self.cpu.reg_file.clear_unique();
            if self.shadow.mode().is_enabled() {
                self.shadow.commit_undo();
                self.shadow.clear_unique();
            }
            self.cpu.icount = self.cpu.icount.saturating_add(1);
            steps_used += 1;
            if advance {
                self.cpu.pc = next_pc;
                self.cpu.context = next_ctx;
                self.cpu.sync_pc_to_reg();
            } else {
                self.cpu.pc = addr;
                self.cpu.sync_pc_to_reg();
            }
            return StepOutcome::Stop(steps_used, exit);
        }

        self.cpu.pc = next_pc;
        self.cpu.context = next_ctx;
        self.cpu.sync_pc_to_reg();
        self.cpu.reg_file.clear_unique();
        if shadow_on {
            self.shadow.commit_undo();
            self.shadow.clear_unique();
        }
        if use_undo {
            self.undo.commit();
        }
        self.undo_active = true;
        self.cpu.icount = self.cpu.icount.saturating_add(1);
        steps_used += 1;

        if self.mmu.smc_event_count() > smc_before {
            if let Some(tr) = trace {
                let new_events: Vec<AddrRange> = self.mmu.smc_events()[smc_before..].to_vec();
                tr.capture_smc_from_mmu(&self.mmu, &new_events);
            }
            if self.config.stop_on_smc
                && let Some(&range) = self.mmu.smc_events().get(smc_before)
            {
                return StepOutcome::Stop(steps_used, EmuExit::SelfModifyingCode { range });
            }
        }
        StepOutcome::Continue(steps_used)
    }

    fn finish_smc(
        &mut self,
        steps_used: u64,
        smc_before: usize,
        default_exit: EmuExit,
        trace: Option<&mut TraceCollector>,
    ) -> StepOutcome {
        if self.mmu.smc_event_count() > smc_before {
            if let Some(tr) = trace {
                let new_events: Vec<AddrRange> = self.mmu.smc_events()[smc_before..].to_vec();
                tr.capture_smc_from_mmu(&self.mmu, &new_events);
            }
            if self.config.stop_on_smc
                && let Some(&range) = self.mmu.smc_events().get(smc_before)
            {
                return StepOutcome::Stop(steps_used, EmuExit::SelfModifyingCode { range });
            }
        }
        StepOutcome::Stop(steps_used, default_exit)
    }

    fn rollback_with(&mut self, steps_used: u64, exit: EmuExit) -> StepOutcome {
        self.current_insn_atomic = false;
        let was_active = self.undo_active;
        self.undo_active = true;
        if was_active {
            let prev_shadow = self.undo.rollback(&mut self.cpu, &mut self.mmu);
            self.shadow_stack.truncate(prev_shadow);
        }
        if self.shadow.mode().is_enabled() {
            self.shadow.rollback_undo();
        }
        StepOutcome::Stop(steps_used, exit)
    }

    fn upgrade_mem_fault(&self, fault: MemAccessFault) -> EmuExit {
        match fault {
            MemAccessFault::Watchpoint { addr, is_write } => EmuExit::Watchpoint { addr, is_write },
            MemAccessFault::Fault {
                addr,
                kind: MemFaultKind::Uninitialized,
            } if self.config.sanitizers.msan_uninit => EmuExit::SanitizerTrap {
                kind: SanitizerKind::MsanUninit,
                addr,
                detail: format!("read of uninitialized memory at {addr}"),
            },
            MemAccessFault::Fault {
                addr,
                kind: MemFaultKind::TagMismatch,
            } => EmuExit::SanitizerTrap {
                kind: SanitizerKind::TagMismatch,
                addr,
                detail: format!("MTE tag mismatch at {addr}"),
            },
            MemAccessFault::Fault { addr, kind } => {
                if let Some(asan) = &self.asan
                    && let Some((san_kind, detail)) = asan.classify_fault(addr)
                {
                    return EmuExit::SanitizerTrap {
                        kind: san_kind,
                        addr,
                        detail,
                    };
                }
                if let Some(ex) = self.extras.as_deref()
                    && let Some(exit) = ex.classify_and_record_fault(self.cpu.pc, addr, kind)
                {
                    return exit;
                }
                EmuExit::MemFault { addr, kind }
            }
        }
    }
}

#[inline]
fn starts_with_ascii_ci(s: &str, prefix: &str) -> bool {
    s.as_bytes()
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix.as_bytes()))
}

fn is_atomic_insn_mnemonic(
    arch: ArchId,
    mnemonic: &str,
    decoded: &DecodedInst,
    info: &IsaInfo,
) -> bool {
    match arch {
        ArchId::X86 | ArchId::X86_64 => {
            starts_with_ascii_ci(mnemonic, "lock")
                || mnemonic.eq_ignore_ascii_case("xchg")
                || mnemonic.eq_ignore_ascii_case("cmpxchg")
                || mnemonic.eq_ignore_ascii_case("cmpxchg8b")
                || mnemonic.eq_ignore_ascii_case("cmpxchg16b")
                || mnemonic.eq_ignore_ascii_case("xadd")
                || decoded.ops.iter().any(|op| {
                    op.op == PcodeOp::CallOther
                        && op
                            .user_op
                            .and_then(|u| info.user_op_name(u))
                            .is_some_and(|n| n.eq_ignore_ascii_case("lock"))
                })
        }
        ArchId::Aarch64 => {
            starts_with_ascii_ci(mnemonic, "stxr")
                || starts_with_ascii_ci(mnemonic, "stlxr")
                || mnemonic.eq_ignore_ascii_case("stxp")
                || mnemonic.eq_ignore_ascii_case("stlxp")
                || starts_with_ascii_ci(mnemonic, "ldar")
                || starts_with_ascii_ci(mnemonic, "stlr")
                || starts_with_ascii_ci(mnemonic, "cas")
                || starts_with_ascii_ci(mnemonic, "swp")
                || starts_with_ascii_ci(mnemonic, "ldadd")
                || starts_with_ascii_ci(mnemonic, "ldclr")
                || starts_with_ascii_ci(mnemonic, "ldeor")
                || starts_with_ascii_ci(mnemonic, "ldset")
                || starts_with_ascii_ci(mnemonic, "ldsmax")
                || starts_with_ascii_ci(mnemonic, "ldsmin")
                || starts_with_ascii_ci(mnemonic, "ldumax")
                || starts_with_ascii_ci(mnemonic, "ldumin")
                || starts_with_ascii_ci(mnemonic, "stadd")
                || starts_with_ascii_ci(mnemonic, "stclr")
                || starts_with_ascii_ci(mnemonic, "steor")
                || starts_with_ascii_ci(mnemonic, "stset")
        }
        ArchId::Arm | ArchId::Thumb => {
            starts_with_ascii_ci(mnemonic, "strex")
                || starts_with_ascii_ci(mnemonic, "stlex")
                || starts_with_ascii_ci(mnemonic, "lda")
                || starts_with_ascii_ci(mnemonic, "stl")
                || starts_with_ascii_ci(mnemonic, "swp")
        }
        ArchId::Riscv32 | ArchId::Riscv64 => {
            starts_with_ascii_ci(mnemonic, "sc.") || starts_with_ascii_ci(mnemonic, "amo")
        }
        ArchId::Mips32 | ArchId::Mips64 => {
            mnemonic.eq_ignore_ascii_case("ll")
                || mnemonic.eq_ignore_ascii_case("lld")
                || mnemonic.eq_ignore_ascii_case("sc")
                || mnemonic.eq_ignore_ascii_case("scd")
        }
        ArchId::Custom(_) => false,
    }
}

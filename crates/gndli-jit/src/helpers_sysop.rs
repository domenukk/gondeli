// SPDX-License-Identifier: MIT OR Apache-2.0
//! In-place `CALLOTHER` instruction trampoline, RISC-V `csreg` space lowering & helpers,
//! `#[repr(C)]` RVV state mirror (`JitRvvState`), and synchronous JIT frame invocation helper.

use gndli_core::Varnode;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use gndli_core::{AddressSpaceId, ArchId};
use gndli_sleigh::{DecodedInst, IsaInfo, PcodeInst, PcodeOp};

use crate::pcode_opt::{LowerPolicy, OptInstKind, OptOp, UniqueComponent};

#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use core::ffi::c_void;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
use core::mem::offset_of;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use std::time::Instant;

#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use gndli_core::{AddrRange, Address};
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use gndli_emu::{
    EmuExit, Emulator, FpFlags, MemAccessFault, MemFaultKind, RVV_NUM_REGS, RVV_VLENB, RvvState,
};
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use gndli_sleigh::ContextState;

#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use crate::abi::{
    JitContext, JitEntryFn, JitExitReason, JitMmioHook, STORE_STATUS_ABORT, STORE_STATUS_OK,
    STORE_STATUS_SMC, ShadowJitFrame,
};
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use crate::helpers::{
    JIT_HELPERS, JitHostState, NativeShadowTlb, NativeTlb, SharedDirectState, helper_mem_load_pair,
    helper_mem_store_pair, helper_mem_store_quad, helper_mem_store_span, helper_sdiv128,
    helper_shadow_load, helper_shadow_store, helper_udiv128, helper_zero_cache_line,
    pa_helpers_ptr, record_mem_fault, record_panic,
};
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use crate::l1::{invoke_jit_entry, pack_reg_shadow, unpack_reg_shadow};
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use crate::tier2_float::MxcsrGuard;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use crate::tiering::ExecTier;

const ALWAYS_EXITING_CALLOTHERS: &[&str] = &[
    "CallSecureMonitor",
    "CallHyperVisor",
    "CallSupervisor",
    "ExceptionReturn",
    "mret",
    "sret",
    "uret",
    "syscall",
    "SYSCALL",
    "sysret",
    "SYSRET",
    "swapgs",
    "SWAPGS",
    "swi",
    "software_interrupt",
    "ecall",
    "ebreak",
    "bkpt",
    "brk",
    "int3",
    "swibreak",
    "debugtrap",
    "SoftwareBreakpoint",
    "HaltBreakPoint",
    "WaitForInterrupt",
    "WaitForEvent",
    "wfi",
    "coproc_moveto_Wait_for_interrupt",
    "hlt",
    "software_hlt",
    "halt",
    "ud2",
    "trap",
    "unimp",
    "InvalidInstructionException",
    "invalidInstructionException",
    "illegalinstruction",
    "SG",
    "smm_restore_state",
    "invlpg",
    "invpcid",
    "sfence.vma",
    "sfence_vma",
    "sfence.vm",
    "fence.i",
    "fence_i",
    "coproc_moveto_Invalidate_Entire_Instruction",
    "coproc_moveto_Invalidate_Instruction_Cache_by_MVA",
    "__gndli_a64_fp_ctl_wr",
    "ExclusiveAccess",
    "hasExclusiveAccess",
    "ExclusiveMonitorPass",
    "ExclusiveMonitorsStatus",
    "setISAMode",
];

/// Returns `true` for `CALLOTHER` userops that unconditionally trap, halt, transfer control,
/// switch privilege/world, flush TLBs, or manage exclusive monitors and should therefore end the
/// compiled block rather than use the in-place continuation trampoline.
#[must_use]
pub(crate) fn is_always_exiting_callother(name: &str) -> bool {
    name.starts_with("TLBI_")
        || name.starts_with("IC_")
        || name.starts_with("coproc_moveto_Invalidate_unified_TLB")
        || ALWAYS_EXITING_CALLOTHERS.contains(&name)
}

/// Returns `true` if `dec` is a straight-line instruction containing at least one `CALLOTHER`
/// that is eligible for in-place execution via [`OptOp::CallOtherInline`].
#[must_use]
pub(crate) fn can_lower_callother_inline(
    dec: &DecodedInst,
    isa: &IsaInfo,
    addr_mask: u64,
    single_vcpu: bool,
) -> bool {
    if !single_vcpu && crate::direct_ram::wide16::is_atomic_insn_mnemonic(isa.arch, &dec.mnemonic) {
        return false;
    }
    if crate::direct_ram::wide16::is_exclusive_load_mnemonic(isa.arch, &dec.mnemonic) {
        return false;
    }
    let mut has_callother = false;
    let inst_next = dec.fallthrough_addr().offset & addr_mask;
    for op in &dec.ops {
        match op.op {
            PcodeOp::CallOther => {
                has_callother = true;
                let uid = op.user_op.or_else(|| {
                    op.inputs
                        .first()
                        .map(|v| gndli_sleigh::UserOpId(v.offset as u32))
                });
                if let Some(name) = uid.and_then(|u| isa.user_op_name(u)) {
                    if is_always_exiting_callother(name) {
                        return false;
                    }
                    if !single_vcpu && matches!(name, "LOCK" | "UNLOCK") {
                        return false;
                    }
                }
            }
            PcodeOp::Call | PcodeOp::BranchInd | PcodeOp::CallInd | PcodeOp::Return => {
                return false;
            }
            PcodeOp::Branch | PcodeOp::CBranch => {
                let Some(&target) = op.inputs.first() else {
                    return false;
                };
                if target.space != isa.const_space
                    && !(target.space == dec.addr.space && (target.offset & addr_mask) == inst_next)
                {
                    return false;
                }
            }
            _ => {}
        }
    }
    has_callother
}

/// Attempts special whole-instruction lowerings (`csreg` CSR access, direct fast sysreg/timer/
/// privilege capability guards, Tier-2 RVV 1.0, Tier-2 AVX2 gather) before scalar lowering.
pub(crate) fn try_lower_special_inst(
    ops_pair: (&[PcodeInst], &[PcodeInst]),
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    addr_mask: u64,
    policy: LowerPolicy,
    zero_regs: &[Varnode],
    bounds: (&mut usize, &mut usize),
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let (raw_ops, orig_ops) = ops_pair;
    let (min_regs, uniq_end) = bounds;
    let use_fast_sysregs = policy.allow_fast_sysregs;
    match isa.arch {
        gndli_core::ArchId::Riscv32 | gndli_core::ArchId::Riscv64 => {
            if policy.allow_csr_inline
                && let Some(res) = crate::direct_ram::sysreg_fast::try_lower_csreg_inst(
                    raw_ops,
                    isa,
                    comps,
                    addr_mask,
                    zero_regs,
                    use_fast_sysregs,
                    min_regs,
                    uniq_end,
                )
            {
                return Some(res);
            }
            if let Some(res) = crate::direct_ram::rvv_callother::try_lower_rvv_callother(
                raw_ops, isa, comps, policy, min_regs,
            ) {
                return Some(res);
            }
        }
        gndli_core::ArchId::X86 | gndli_core::ArchId::X86_64 => {
            if let Some(res) = crate::direct_ram::x86_gather_lower::try_lower_x86_gather_inst(
                orig_ops,
                isa,
                comps,
                policy,
                (min_regs, uniq_end),
            ) {
                return Some(res);
            }
        }
        _ => {}
    }
    if use_fast_sysregs
        && let Some(emitted) = crate::direct_ram::sysreg_fast::try_lower_fast_sysreg_inst(
            raw_ops,
            isa,
            comps,
            addr_mask,
            policy,
            zero_regs,
            (min_regs, uniq_end),
        )
    {
        return Some(Ok(emitted));
    }
    None
}

/// Converts a bailed straight-line `CALLOTHER` instruction into an in-place
/// [`OptOp::CallOtherInline`] trampoline when permitted by `policy`.
#[must_use]
pub(crate) fn maybe_wrap_callother_inline(
    dec: &DecodedInst,
    isa: &IsaInfo,
    entry_ctx: gndli_sleigh::ContextState,
    addr_mask: u64,
    policy: LowerPolicy,
    is_paired_excl: bool,
) -> Option<OptInstKind> {
    if !policy.allow_callother_inline
        || is_paired_excl
        || dec.delay_slot_bytes != 0
        || !dec.context_commits.is_empty()
        || dec.next_context != entry_ctx
        || !can_lower_callother_inline(dec, isa, addr_mask, policy.single_vcpu)
    {
        return None;
    }
    Some(OptInstKind::Ops {
        ops: vec![OptOp::CallOtherInline {
            inst_pc: dec.addr.offset,
            fallthrough_pc: dec.fallthrough_addr().offset,
            next_ctx_w0: dec.next_context.words[0],
        }],
        undo_slots: Vec::new(),
        has_store: false,
        may_fault: true,
    })
}

#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
#[inline]
fn rv_csreg_space(isa: &IsaInfo) -> Option<AddressSpaceId> {
    isa.spaces
        .iter()
        .find(|s| s.name.eq_ignore_ascii_case("csreg") || s.name.eq_ignore_ascii_case("csr"))
        .map(|s| s.id)
}

/// Synchronize mutable mirrored slots in [`crate::abi::FastSysregState`] from `emu` prior to
/// entering a native JIT frame (or after `CallOtherInline::step_insn`) for Tier-0/JIT coherence.
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
fn sync_fast_sysregs_from_emu(emu: &Emulator, fs: &mut crate::abi::FastSysregState) {
    use crate::direct_ram::sysreg_fast::{
        CAP_ARM_TPIDR, CAP_RV_CSR_FAST, CAP_RV_SEPC, CAP_RV_TIME, CAP_X86_SEGBASE, fast_sysreg_slot,
    };
    fs.dirty_mask = 0;
    let mask = fs.enable_mask as u32;
    match emu.isa_info().arch {
        ArchId::X86_64 if (mask & CAP_X86_SEGBASE) != 0 => {
            let sb = &emu.cpu().seg_bases;
            fs.regs[usize::from(fast_sysreg_slot::SLOT_0)] = sb.fs_base;
            fs.regs[usize::from(fast_sysreg_slot::SLOT_1)] = sb.gs_base;
        }
        ArchId::Arm | ArchId::Thumb if (mask & CAP_ARM_TPIDR) != 0 => {
            let sb = &emu.cpu().seg_bases;
            fs.regs[usize::from(fast_sysreg_slot::SLOT_0)] = sb.tpidrurw;
            fs.regs[usize::from(fast_sysreg_slot::SLOT_1)] = sb.tpidruro;
        }
        ArchId::Riscv64 if (mask & (CAP_RV_CSR_FAST | CAP_RV_SEPC | CAP_RV_TIME)) != 0 => {
            if let Some(sp) = rv_csreg_space(emu.isa_info()) {
                let mmu = emu.mmu();
                let read_csr = |csr: u64| {
                    let mut buf = [0u8; 8];
                    if mmu
                        .read_phys_raw(Address::new(sp, csr * 8), &mut buf)
                        .is_ok()
                    {
                        u64::from_le_bytes(buf)
                    } else {
                        0
                    }
                };
                if (mask & CAP_RV_CSR_FAST) != 0 {
                    fs.regs[usize::from(fast_sysreg_slot::SLOT_0)] = read_csr(0x140);
                    fs.regs[usize::from(fast_sysreg_slot::SLOT_1)] = read_csr(0x340);
                    fs.regs[usize::from(fast_sysreg_slot::SLOT_2)] = read_csr(0x105);
                }
                if (mask & CAP_RV_SEPC) != 0 {
                    fs.regs[usize::from(fast_sysreg_slot::SLOT_3)] = read_csr(0x141);
                }
                if (mask & CAP_RV_TIME) != 0 {
                    fs.regs[usize::from(fast_sysreg_slot::SLOT_4)] = read_csr(0xc01);
                }
            }
        }
        _ => {}
    }
}

/// Flush any inline-written [`crate::abi::FastSysregState::regs`] slots back into `emu` on native
/// JIT frame exit (or before `CallOtherInline::step_insn`).
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
fn flush_fast_sysregs_to_emu(emu: &mut Emulator, fs: &mut crate::abi::FastSysregState) {
    use crate::direct_ram::sysreg_fast::fast_sysreg_slot;
    let dirty = fs.dirty_mask;
    if dirty == 0 {
        return;
    }
    fs.dirty_mask = 0;
    match emu.isa_info().arch {
        ArchId::X86_64 => {
            let sb = &mut emu.cpu_mut().seg_bases;
            if (dirty & (1u64 << fast_sysreg_slot::SLOT_0)) != 0 {
                sb.fs_base = fs.regs[usize::from(fast_sysreg_slot::SLOT_0)];
            }
            if (dirty & (1u64 << fast_sysreg_slot::SLOT_1)) != 0 {
                sb.gs_base = fs.regs[usize::from(fast_sysreg_slot::SLOT_1)];
            }
        }
        ArchId::Arm | ArchId::Thumb => {
            let sb = &mut emu.cpu_mut().seg_bases;
            if (dirty & (1u64 << fast_sysreg_slot::SLOT_0)) != 0 {
                sb.tpidrurw = fs.regs[usize::from(fast_sysreg_slot::SLOT_0)];
            }
            if (dirty & (1u64 << fast_sysreg_slot::SLOT_1)) != 0 {
                sb.tpidruro = fs.regs[usize::from(fast_sysreg_slot::SLOT_1)];
            }
        }
        ArchId::Riscv64 => {
            if let Some(sp) = rv_csreg_space(emu.isa_info()) {
                let slots: [(u8, u64); 4] = [
                    (fast_sysreg_slot::SLOT_0, 0x140),
                    (fast_sysreg_slot::SLOT_1, 0x340),
                    (fast_sysreg_slot::SLOT_2, 0x105),
                    (fast_sysreg_slot::SLOT_3, 0x141),
                ];
                let mmu = emu.mmu_mut();
                for (slot, csr) in slots {
                    if (dirty & (1u64 << slot)) != 0 {
                        let val = fs.regs[usize::from(slot)];
                        let _w = mmu.write_phys_raw(Address::new(sp, csr * 8), &val.to_le_bytes());
                    }
                }
            }
        }
        _ => {}
    }
}

/// Stable `#[repr(C)]` mirror of `gndli_emu::RvvState` passed to Tier-2 RVV 1.0 JIT blocks via
/// `ShadowJitFrame::rvv_ptr`, keeping vector register layout deterministic and disjoint from
/// `Emulator` during native execution.
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct JitRvvState {
    pub(crate) v: [[u8; RVV_VLENB]; RVV_NUM_REGS],
    pub(crate) vl: u64,
    pub(crate) vtype: u64,
    pub(crate) vstart: u64,
    pub(crate) vxsat: u8,
    pub(crate) vxrm: u8,
    /// `1` when RVV FP ops (`vfadd`/`vfsub`/`vfmul`) may execute natively on host SIMD without
    /// polluting strict scalar `FpFlags` via `MxcsrGuard`.
    pub(crate) fp_ok: u8,
}

#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
impl JitRvvState {
    #[inline]
    pub(crate) const fn from_emu(src: &RvvState, fp_ok: bool) -> Self {
        Self {
            v: src.v,
            vl: src.vl,
            vtype: src.vtype,
            vstart: src.vstart,
            vxsat: src.vxsat,
            vxrm: src.vxrm,
            fp_ok: fp_ok as u8,
        }
    }

    #[inline]
    pub(crate) fn copy_to_emu(&self, dst: &mut RvvState) {
        dst.v = self.v;
        dst.vl = self.vl;
        dst.vtype = self.vtype;
        dst.vstart = self.vstart;
        dst.vxsat = self.vxsat;
        dst.vxrm = self.vxrm;
    }
}

/// Byte offsets of fields inside [`JitRvvState`].
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub(crate) mod rvv_off {
    use super::{JitRvvState, offset_of};

    pub(crate) const V: usize = offset_of!(JitRvvState, v);
    pub(crate) const VL: usize = offset_of!(JitRvvState, vl);
    pub(crate) const VTYPE: usize = offset_of!(JitRvvState, vtype);
    pub(crate) const VSTART: usize = offset_of!(JitRvvState, vstart);
    pub(crate) const FP_OK: usize = offset_of!(JitRvvState, fp_ok);
}

#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
#[inline]
fn is_valid_scalar_size(size: u32) -> bool {
    matches!(size, 1 | 2 | 4 | 8)
}

/// In-place `CALLOTHER` instruction trampoline invoked by compiled Tier-1 and Tier-2 blocks.
///
/// Executes the single instruction at `inst_pc` via `Emulator::step_insn()` (hitting `Emulator`'s
/// verified decode cache and invoking `user_op_handler`, breakpoints, watchpoints, and sanitizers),
/// returning `0` when execution can continue directly inside the compiled block or non-zero when
/// control must exit immediately to `JitEngine`.
///
/// # Safety
/// `ctx` must point to a live `ShadowJitFrame` at offset `0` whose `ctx.emu_ptr` points to a live
/// `JitHostState`. All cached/pinned guest registers must have been flushed to `ctx.regs_ptr`
/// before calling, and callers must reload `ctx.regs_ptr` (and `ctx.unique_ptr` if cached) upon
/// receiving `0`.
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) unsafe extern "C" fn helper_call_other_inline(
    ctx: *mut JitContext,
    inst_pc: u64,
    fallthrough_pc: u64,
    retired_before: u64,
) -> u32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return JitExitReason::BailoutToInterp as u32;
        }
        // SAFETY: validated non-null; `ctx` sits at offset 0 of the caller's live `ShadowJitFrame`.
        let frame = unsafe { &mut *ctx.cast::<ShadowJitFrame>() };
        let ctx_ref = &mut frame.ctx;
        if ctx_ref.emu_ptr.is_null() {
            ctx_ref.next_pc = inst_pc;
            ctx_ref.exit_reason = JitExitReason::BailoutToInterp as u32;
            return JitExitReason::BailoutToInterp as u32;
        }
        // SAFETY: `emu_ptr` was initialized from `&mut JitHostState` in `invoke_jit_frame`.
        let host = unsafe { &mut *ctx_ref.emu_ptr.cast::<JitHostState<'_, '_, '_>>() };
        if host.emu_raw.is_null() {
            ctx_ref.next_pc = inst_pc;
            ctx_ref.exit_reason = JitExitReason::BailoutToInterp as u32;
            return JitExitReason::BailoutToInterp as u32;
        }

        let expected_ctx_w0 = ctx_ref.next_ctx_w0;
        let default_space = host.default_space;
        let rvv_ptr = frame.rvv_ptr.cast::<JitRvvState>();
        let fs_ptr = frame.fast_sysregs_ptr;
        let min_regs = host.min_regs;
        let min_unique = host.min_unique;

        let total_retired_before = ctx_ref.insns_executed.wrapping_add(retired_before);
        let icount_delta = total_retired_before.saturating_sub(host.icount_flushed);
        let prev_icount_flushed = host.icount_flushed;
        let entry_ctx = host.entry_ctx;
        let emu_raw = host.emu_raw;
        let flush_mxcsr = host.track_fp && host.strict_fp;

        // Release any cooperative `SharedRamRegion` direct lease across `step_insn()`.
        let had_shared = host.shared_direct.is_active();
        let (step_exit, cont_ok, end_pc, end_ctx_w0, has_smc, step_delta, tlb_epoch_changed) = host
            .with_shared_released(|_h| {
                // SAFETY: no other `&mut` to `Emulator` or its fields is live while inside this
                // helper; JIT flushed all cached guest registers before calling and reloads
                // `ctx.regs_ptr`/`ctx.unique_ptr` from the refreshed pointers below.
                let emu = unsafe { &mut *emu_raw };
                if flush_mxcsr {
                    let prior = MxcsrGuard::harvest_and_clear_sticky();
                    if !prior.is_empty() {
                        emu.cpu_mut().fp.flags |= prior;
                    }
                }
                if icount_delta > 0 {
                    emu.add_icount(icount_delta);
                }
                if !rvv_ptr.is_null() {
                    // SAFETY: `rvv_ptr` points to the stack-pinned `JitRvvState` in `invoke_jit_frame`.
                    unsafe { (*rvv_ptr).copy_to_emu(&mut emu.cpu_mut().rvv) };
                }
                if !fs_ptr.is_null() {
                    // SAFETY: `fs_ptr` points to `JitEngine::fast_sysregs`, exclusively borrowed.
                    unsafe { flush_fast_sysregs_to_emu(emu, &mut *fs_ptr) };
                }
                emu.set_pc(Address::new(default_space, inst_pc));
                let mut inst_ctx = entry_ctx;
                inst_ctx.words[0] = expected_ctx_w0;
                emu.set_context(inst_ctx);

                let ic_before = emu.icount();
                let mmu_epoch_before = emu.mmu().data_tlb_epoch();
                let tlb_epoch_before = emu.mmu().tlb_epoch();
                let has_shared = emu.mmu().has_shared_ram();
                let shared_epochs_before = has_shared.then(|| emu.mmu().shared_ram_epochs());
                let mmu_mode_before = emu.mmu_mode();
                let paging_before = emu.mmu().paging_enabled();
                let fp_before = emu.cpu().fp;
                let shadow_mode_before = emu.shadow_mode();
                let shadow_pages_before = emu.shadow().plane.allocated_pages();
                let bp_epoch_before = emu.breakpoints_epoch();

                let exit = emu.step_insn();
                if flush_mxcsr {
                    let _discard = MxcsrGuard::harvest_and_clear_sticky();
                }

                let s_delta = emu.icount().saturating_sub(ic_before);
                let end_pc_addr = emu.pc();
                let end_ctx = emu.context();
                let smc_now = emu.mmu().has_smc_events();
                let tlb_changed = emu.mmu().tlb_epoch() != tlb_epoch_before;
                let shared_epochs_after = (has_shared || emu.mmu().has_shared_ram())
                    .then(|| emu.mmu().shared_ram_epochs());
                let fp_after = emu.cpu().fp;

                let fp_cfg_same = fp_after.rounding_mode == fp_before.rounding_mode
                    && fp_after.ftz == fp_before.ftz
                    && fp_after.daz == fp_before.daz
                    && fp_after.default_nan == fp_before.default_nan
                    && fp_after.strict_softfloat == fp_before.strict_softfloat;

                let can_continue = matches!(exit, EmuExit::StepLimit)
                    && s_delta == 1
                    && end_pc_addr == Address::new(default_space, fallthrough_pc)
                    && end_ctx.words[0] == expected_ctx_w0
                    && end_ctx.words[1..] == entry_ctx.words[1..]
                    && !emu.cpu().halted
                    && !emu.cpu().exclusive.valid
                    && emu.mmu_mode() == mmu_mode_before
                    && emu.mmu().paging_enabled() == paging_before
                    && emu.mmu().data_tlb_epoch() == mmu_epoch_before
                    && !tlb_changed
                    && shared_epochs_after == shared_epochs_before
                    && !smc_now
                    && fp_cfg_same
                    && emu.shadow_mode() == shadow_mode_before
                    && emu.shadow().plane.allocated_pages() == shadow_pages_before
                    && emu.reg_shadow_nonzero_mask() == 0
                    && emu.breakpoints_epoch() == bp_epoch_before;

                if !rvv_ptr.is_null() {
                    // SAFETY: `rvv_ptr` points to the stack-pinned `JitRvvState` in `invoke_jit_frame`.
                    unsafe { *rvv_ptr = JitRvvState::from_emu(&emu.cpu().rvv, !flush_mxcsr) };
                }
                if !fs_ptr.is_null() {
                    // SAFETY: `fs_ptr` points to `JitEngine::fast_sysregs`, exclusively borrowed.
                    unsafe { sync_fast_sysregs_from_emu(emu, &mut *fs_ptr) };
                }

                // Refresh raw pointers with fresh provenance for subsequent JIT execution.
                let (regs, unique, _) = emu.split_for_jit_mut(min_regs, min_unique);
                ctx_ref.regs_ptr = regs.as_mut_ptr();
                ctx_ref.regs_len = regs.len();
                ctx_ref.unique_ptr = unique.as_mut_ptr();
                ctx_ref.unique_len = unique.len();

                (
                    exit,
                    can_continue,
                    end_pc_addr.offset,
                    end_ctx.words[0],
                    smc_now,
                    s_delta,
                    tlb_changed,
                )
            });
        if tlb_epoch_changed {
            host.clear_occupied_pair(host.tlb_read, host.tlb_rw);
            host.clear_occupied_pair(host.tlb_write, host.tlb_rw);
        }
        let cont_ok = cont_ok
            && (!had_shared
                || (host.shared_direct.is_active() && !host.shared_direct.epoch_changed()));

        host.icount_flushed = prev_icount_flushed
            .saturating_add(icount_delta)
            .saturating_add(step_delta);

        if cont_ok {
            return 0;
        }

        let total_done = host.icount_flushed;
        let newly_accounted = total_done.saturating_sub(ctx_ref.insns_executed);
        ctx_ref.insns_executed = total_done;
        ctx_ref.icount_budget = ctx_ref.icount_budget.saturating_sub(newly_accounted);
        ctx_ref.next_pc = end_pc;
        ctx_ref.next_ctx_w0 = end_ctx_w0;
        host.inline_pc_ctx_synced = true;

        if !matches!(step_exit, EmuExit::StepLimit) {
            host.inline_exit = Some(step_exit);
            ctx_ref.exit_reason = JitExitReason::Halt as u32;
            JitExitReason::Halt as u32
        } else if has_smc {
            ctx_ref.exit_reason = JitExitReason::Smc as u32;
            JitExitReason::Smc as u32
        } else {
            ctx_ref.exit_reason = JitExitReason::NextBlock as u32;
            1
        }
    }));
    match res {
        Ok(code) => code,
        Err(_panic) => {
            record_panic(ctx);
            JitExitReason::Panic as u32
        }
    }
}

/// In-place CSR address-space read helper addressed by direct byte offset (honoring watchpoints,
/// mapped `csreg` RAM, and unmapped RISC-V CSR semantics).
///
/// # Safety
/// Same contract as [`crate::helpers::helper_mem_load`].
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) unsafe extern "C" fn helper_csr_read(
    ctx: *mut JitContext,
    space_id: u32,
    byte_offset: u64,
    size: u32,
) -> u64 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return 0u64;
        }
        // SAFETY: validated non-null; `ctx` is exclusively owned by the active JIT invocation.
        let ctx_ref = unsafe { &mut *ctx };
        let Ok(sid) = u16::try_from(space_id) else {
            ctx_ref.exit_reason = JitExitReason::Fault as u32;
            return 0u64;
        };
        if ctx_ref.emu_ptr.is_null() || !is_valid_scalar_size(size) {
            ctx_ref.exit_reason = JitExitReason::Fault as u32;
            return 0u64;
        }
        // SAFETY: `emu_ptr` was initialized from `&mut JitHostState` in `invoke_jit_frame`.
        let host = unsafe { &mut *ctx_ref.emu_ptr.cast::<JitHostState<'_, '_, '_>>() };
        let space = AddressSpaceId(sid);
        let target = Address::new(space, byte_offset);
        let mut buf = [0u8; 8];
        let sz = size as usize;
        match host.mmu_mut().read_bytes(target, &mut buf[..sz]) {
            Ok(()) => u64::from_le_bytes(buf),
            Err(MemAccessFault::Fault {
                kind: MemFaultKind::Unmapped,
                ..
            }) => {
                let ws = u64::from(host.wordsize_of(space).max(1));
                let csr = byte_offset / ws;
                if matches!(csr, 0x001..=0x003 | 0xc00..=0xc02) {
                    ctx_ref.exit_reason = JitExitReason::BailoutToInterp as u32;
                    0u64
                } else {
                    0u64
                }
            }
            Err(err) => {
                record_mem_fault(ctx_ref, host, err);
                0u64
            }
        }
    }));
    match res {
        Ok(val) => val,
        Err(_panic) => {
            record_panic(ctx);
            0u64
        }
    }
}

/// In-place CSR address-space write helper addressed by direct byte offset (honoring watchpoints
/// such as RISC-V `satp`/`sstatus` with rollback on watchpoint fire).
///
/// # Safety
/// Same contract as [`crate::helpers::helper_mem_load`].
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) unsafe extern "C" fn helper_csr_write(
    ctx: *mut JitContext,
    space_id: u32,
    byte_offset: u64,
    value: u64,
    size: u32,
) -> u32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return STORE_STATUS_ABORT;
        }
        // SAFETY: validated non-null; `ctx` is exclusively owned by the active JIT invocation.
        let ctx_ref = unsafe { &mut *ctx };
        let Ok(sid) = u16::try_from(space_id) else {
            ctx_ref.exit_reason = JitExitReason::Fault as u32;
            return STORE_STATUS_ABORT;
        };
        if ctx_ref.emu_ptr.is_null() || !is_valid_scalar_size(size) {
            ctx_ref.exit_reason = JitExitReason::Fault as u32;
            return STORE_STATUS_ABORT;
        }
        // SAFETY: `emu_ptr` was initialized from `&mut JitHostState` in `invoke_jit_frame`.
        let host = unsafe { &mut *ctx_ref.emu_ptr.cast::<JitHostState<'_, '_, '_>>() };
        let space = AddressSpaceId(sid);
        let target = Address::new(space, byte_offset);
        let bytes = value.to_le_bytes();
        let sz = size as usize;
        match host.mmu_mut().write_bytes(target, &bytes[..sz]) {
            Ok(()) => {
                if host.mmu().has_smc_events() {
                    STORE_STATUS_SMC
                } else {
                    STORE_STATUS_OK
                }
            }
            Err(MemAccessFault::Fault {
                kind: MemFaultKind::Unmapped,
                ..
            }) => {
                let ws = u64::from(host.wordsize_of(space).max(1));
                let csr = byte_offset / ws;
                if matches!(csr, 0x001..=0x003) {
                    ctx_ref.exit_reason = JitExitReason::BailoutToInterp as u32;
                } else {
                    record_mem_fault(
                        ctx_ref,
                        host,
                        MemAccessFault::Fault {
                            addr: target,
                            kind: MemFaultKind::Unmapped,
                        },
                    );
                }
                STORE_STATUS_ABORT
            }
            Err(err) => {
                record_mem_fault(ctx_ref, host, err);
                STORE_STATUS_ABORT
            }
        }
    }));
    match res {
        Ok(status) => status,
        Err(_panic) => {
            record_panic(ctx);
            STORE_STATUS_ABORT
        }
    }
}

/// Parameters for one synchronous native JIT invocation via [`invoke_jit_frame`].
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) struct JitInvokeParams<'a, 'm, 'r> {
    pub(crate) entry_fn: JitEntryFn,
    pub(crate) tier: ExecTier,
    pub(crate) pc_offset: u64,
    pub(crate) ctx_state: ContextState,
    pub(crate) default_space: gndli_core::AddressSpaceId,
    pub(crate) space_wordsizes: &'a [(gndli_core::AddressSpaceId, u32)],
    pub(crate) min_regs: usize,
    pub(crate) min_unique: usize,
    pub(crate) slice_budget: u64,
    pub(crate) eff_shadow_mask: u64,
    pub(crate) shadow_inline: bool,
    pub(crate) sync_rvv: bool,
    pub(crate) track_fp: bool,
    pub(crate) strict_fp: bool,
    pub(crate) record_time: bool,
    pub(crate) ibtc_ptr: *const c_void,
    pub(crate) t1_ibtc_ptr: *const c_void,
    pub(crate) ibtc_ctx_w0: u32,
    pub(crate) ext: crate::abi::JitFrameExt,
    pub(crate) tlb: &'a mut NativeTlb,
    pub(crate) shadow_tlb: &'a mut NativeShadowTlb,
    pub(crate) reg_shadow_bits: &'a mut Vec<u8>,
    pub(crate) shared_direct: &'a mut SharedDirectState<'r>,
    pub(crate) mmio: Option<&'a mut (dyn JitMmioHook + 'm)>,
}

/// Outcome returned from [`invoke_jit_frame`].
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) struct JitInvokeOutcome {
    pub(crate) raw_reason: u32,
    pub(crate) retired: u64,
    pub(crate) icount_flushed: u64,
    pub(crate) next_pc: u64,
    pub(crate) next_ctx_w0: u32,
    pub(crate) ras_top: u32,
    pub(crate) pending_exit: Option<EmuExit>,
    pub(crate) inline_exit: Option<EmuExit>,
    pub(crate) inline_pc_ctx_synced: bool,
    pub(crate) smc_events: Vec<AddrRange>,
    pub(crate) fp_raised: FpFlags,
    pub(crate) start_time: Option<Instant>,
}

/// Sets up disjoint `JitHostState` + `ShadowJitFrame` (plus optional `JitRvvState` mirror) and
/// invokes the compiled native JIT entry point.
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) fn invoke_jit_frame(
    emu: &mut Emulator,
    p: JitInvokeParams<'_, '_, '_>,
) -> JitInvokeOutcome {
    let tlb_parts = p.tlb.raw_parts_mut();
    let (tlb_r, tlb_w, tlb_rw, tlb_len, tlb_mask) = (
        tlb_parts.read,
        tlb_parts.write,
        tlb_parts.rw,
        tlb_parts.len,
        tlb_parts.mask,
    );
    debug_assert_eq!(tlb_mask, (crate::abi::DEFAULT_TLB_ENTRIES - 1) as u64);

    let timer_offset = if !p.ext.fast_sysregs_ptr.is_null() {
        // SAFETY: `fast_sysregs_ptr` points to `JitEngine::fast_sysregs` for this synchronous call.
        unsafe {
            let fs = &mut *p.ext.fast_sysregs_ptr;
            sync_fast_sysregs_from_emu(emu, fs);
            fs.base_counter_ticks
        }
    } else {
        0
    };
    let base_counter_ticks = emu.icount().wrapping_add(timer_offset);
    let counter_end_ticks = base_counter_ticks.wrapping_add(p.slice_budget);
    let mut rvv_mirror = p
        .sync_rvv
        .then(|| JitRvvState::from_emu(&emu.cpu().rvv, !(p.track_fp && p.strict_fp)));
    let rvv_ptr = rvv_mirror
        .as_mut()
        .map_or(core::ptr::null_mut(), |m| (&raw mut *m).cast::<c_void>());

    let (
        regs_ptr,
        regs_len,
        unique_ptr,
        unique_len,
        emu_raw,
        mmu_ptr,
        shadow_opt,
        stlb_ptr,
        spins_opt,
        shadow_excl,
        reg_sh_ptr,
    ) = if p.shadow_inline {
        let (regs, unique, mmu, shadow) =
            emu.split_for_jit_with_shadow_mut(p.min_regs, p.min_unique);
        pack_reg_shadow(shadow, p.min_regs, p.reg_shadow_bits);
        let excl = p.shadow_tlb.sync(shadow);
        let (sp, pins) = p.shadow_tlb.raw_parts_mut();
        (
            regs.as_mut_ptr(),
            regs.len(),
            unique.as_mut_ptr(),
            unique.len(),
            core::ptr::null_mut(),
            &raw mut *mmu,
            Some(shadow),
            sp,
            Some(pins),
            excl,
            p.reg_shadow_bits.as_mut_ptr(),
        )
    } else {
        // Ensure `regs` and `unique` meet minimum capacity, then drop borrows so `emu_raw` holds
        // sole provenance over `Emulator` for in-place `CallOtherInline` / `SoftMmu` helpers.
        let (rp, rl, up, ul) = {
            let (regs, unique, _mmu) = emu.split_for_jit_mut(p.min_regs, p.min_unique);
            (
                regs.as_mut_ptr(),
                regs.len(),
                unique.as_mut_ptr(),
                unique.len(),
            )
        };
        (
            rp,
            rl,
            up,
            ul,
            &raw mut *emu,
            core::ptr::null_mut(),
            None,
            core::ptr::null_mut(),
            None,
            false,
            core::ptr::null_mut(),
        )
    };

    let mut host_state = JitHostState {
        emu_raw,
        mmu_ptr,
        shadow: shadow_opt,
        shadow_tlb: stlb_ptr,
        shadow_pins: spins_opt,
        shadow_exclusive: shadow_excl,
        default_space: p.default_space,
        space_wordsizes: p.space_wordsizes,
        tlb_read: tlb_r,
        tlb_write: tlb_w,
        tlb_rw,
        tlb_occ: tlb_parts.occ,
        tlb_len,
        huge_tlb_read: tlb_parts.huge_read,
        huge_tlb_write: tlb_parts.huge_write,
        huge_tlb_rw: tlb_parts.huge_rw,
        huge_tlb_occ: tlb_parts.huge_occ,
        huge_tlb_len: tlb_parts.huge_len,
        huge_tlb_shift: tlb_parts.huge_shift,
        allow_tlb: true,
        shared_direct: p.shared_direct,
        mmio: p.mmio,
        pending_exit: None,
        inline_exit: None,
        inline_pc_ctx_synced: false,
        icount_flushed: 0,
        entry_ctx: p.ctx_state,
        min_regs: p.min_regs,
        min_unique: p.min_unique,
        track_fp: p.track_fp,
        strict_fp: p.strict_fp,
    };

    let ext = p.ext;
    let mut frame = ShadowJitFrame {
        ctx: JitContext {
            regs_ptr,
            regs_len,
            unique_ptr,
            unique_len,
            emu_ptr: (&raw mut host_state).cast::<c_void>(),
            next_pc: p.pc_offset,
            next_ctx_w0: p.ctx_state.words[0],
            exit_reason: 0,
            insns_executed: 0,
            icount_budget: p.slice_budget,
            helper_table: &raw const JIT_HELPERS,
            tlb_read: tlb_r.cast_const(),
            tlb_write: tlb_w.cast_const(),
            tlb_mask,
            shadow_nonzero_mask: p.eff_shadow_mask,
            tlb_rw: tlb_rw.cast_const(),
        },
        reg_shadow_bits: reg_sh_ptr,
        shadow_tlb: stlb_ptr.cast_const(),
        shadow_load: helper_shadow_load,
        shadow_store: helper_shadow_store,
        store_pair: helper_mem_store_pair,
        zero_cache_line: helper_zero_cache_line,
        load_pair: helper_mem_load_pair,
        store_quad: helper_mem_store_quad,
        store_span: helper_mem_store_span,
        udiv128: helper_udiv128,
        sdiv128: helper_sdiv128,
        callother_inline: helper_call_other_inline,
        csr_read: helper_csr_read,
        csr_write: helper_csr_write,
        rvv_ptr,
        pa_helpers: pa_helpers_ptr(),
        helper_ret: 0,
        pair_hi: 0,
        ibtc_ptr: p.ibtc_ptr,
        t1_ibtc_ptr: p.t1_ibtc_ptr,
        ibtc_ctx_w0: p.ibtc_ctx_w0,
        ras_top: ext.ras_top,
        ras_ptr: ext.ras_ptr,
        ras_sites_ptr: ext.ras_sites_ptr,
        ras_mask: ext.ras_mask,
        pinned_abi_id: ext.pinned_abi_id,
        pinned_reg_width: ext.pinned_reg_width,
        huge_tlb_shift: tlb_parts.huge_shift,
        pad_abi: 0,
        pinned_reg_offsets: ext.pinned_reg_offsets,
        pad_pinned: 0,
        pinned_exit_tramp: ext.pinned_exit_tramp,
        huge_tlb_read: tlb_parts.huge_read.cast_const(),
        huge_tlb_write: tlb_parts.huge_write.cast_const(),
        huge_tlb_rw: tlb_parts.huge_rw.cast_const(),
        huge_tlb_mask: tlb_parts.huge_mask,
        fast_sysregs_ptr: ext.fast_sysregs_ptr,
        base_counter_ticks,
        counter_end_ticks,
    };

    let start_time = p.record_time.then(Instant::now);
    let mxcsr = MxcsrGuard::enter(p.track_fp, p.strict_fp);
    // SAFETY: `p.entry_fn` is a live `ExecutableSlabSlot` verified via `CPT64`; `frame` is
    // `#[repr(C)]` with `ctx` at offset 0 and we pass `(&raw mut frame).cast()` to preserve
    // provenance across trailing shadow/helper/RVV fields; guest buffer, `Emulator`/`SoftMmu`,
    // `JitRvvState`, `IBTC`, and `TLB` borrows are strictly disjoint.
    let raw_reason = unsafe { invoke_jit_entry(p.entry_fn, p.tier, (&raw mut frame).cast()) };
    let fp_raised = mxcsr.finish();

    let (retired, next_pc, next_ctx_w0, ras_top) = (
        frame.ctx.insns_executed,
        frame.ctx.next_pc,
        frame.ctx.next_ctx_w0,
        frame.ras_top,
    );
    let pending_exit = host_state.pending_exit.take();
    let inline_exit = host_state.inline_exit.take();
    let inline_pc_ctx_synced = host_state.inline_pc_ctx_synced;
    let icount_flushed = host_state.icount_flushed;
    let smc_events = host_state.mmu_mut().drain_smc_events();
    if let Some(sh) = host_state.shadow.take() {
        unpack_reg_shadow(sh, p.min_regs, p.reg_shadow_bits);
    }
    drop(host_state);
    if !ext.fast_sysregs_ptr.is_null() {
        // SAFETY: `fast_sysregs_ptr` points to `JitEngine::fast_sysregs`, exclusively borrowed.
        unsafe { flush_fast_sysregs_to_emu(emu, &mut *ext.fast_sysregs_ptr) };
    }
    if let Some(mirror) = rvv_mirror {
        mirror.copy_to_emu(&mut emu.cpu_mut().rvv);
    }

    JitInvokeOutcome {
        raw_reason,
        retired,
        icount_flushed,
        next_pc,
        next_ctx_w0,
        ras_top,
        pending_exit,
        inline_exit,
        inline_pc_ctx_synced,
        smc_events,
        fp_raised,
        start_time,
    }
}

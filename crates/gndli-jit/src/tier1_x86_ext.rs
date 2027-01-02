// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tier-1 `x86_64` emission helpers for wide memory ops (`LoadRamPair`, `StoreRamPair`,
//! `StoreRamQuad`, `StoreRamSpan`, `ZeroCacheLine`), 128-bit division (`UDiv128`/`SDiv128`),
//! inline IBTC indirect-branch dispatch, and ARM/Thumb interworking (`ArmBranchInd`).

#![cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]

use core::mem::offset_of;

use gndli_core::AddressSpaceId;
use gndli_sleigh::PcodeOp;

use crate::abi::{
    GUEST_PAGE_OFFSET_MASK, GUEST_PAGE_SIZE, JitExitReason, ShadowJitFrame, ctx_off, helper_off,
    shadow_frame_off,
};
use crate::pcode_opt::{OptDest, OptOperand, width_mask};
use crate::tier1_cache::{RegValCache, sign_extend_u64};
use crate::tier1_x86::{
    PIN_STACK_OFFS, SAVED_R10_OFF, SAVED_R11_OFF, SMC_PENDING_OFF, emit_check_store_status,
    emit_commit_counts, emit_epilogue_pops, emit_probe_read_tlb_rsi, emit_probe_write_tlb_rsi,
    emit_store_next_pc,
};
use crate::tier2_ibtc::{
    IBTC_ENTRY_PTR_OFF, IBTC_HASH_SHIFT, IBTC_MASK, IBTC_SET_SHIFT, IBTC_WAY1_PC_OFF,
    IBTC_WAY1_PTR_OFF,
};
use crate::x86_asm::{Cc, Label, Reg, X64Asm};

const FRAME_LOAD_PAIR_OFF: i32 = offset_of!(ShadowJitFrame, load_pair) as i32;
const FRAME_STORE_QUAD_OFF: i32 = offset_of!(ShadowJitFrame, store_quad) as i32;
const FRAME_UDIV128_OFF: i32 = offset_of!(ShadowJitFrame, udiv128) as i32;
const FRAME_SDIV128_OFF: i32 = offset_of!(ShadowJitFrame, sdiv128) as i32;
const FRAME_CALLOTHER_INLINE_OFF: i32 = offset_of!(ShadowJitFrame, callother_inline) as i32;
const FRAME_CSR_READ_OFF: i32 = offset_of!(ShadowJitFrame, csr_read) as i32;
const FRAME_CSR_WRITE_OFF: i32 = offset_of!(ShadowJitFrame, csr_write) as i32;
const FRAME_PAIR_HI_OFF: i32 = offset_of!(ShadowJitFrame, pair_hi) as i32;

/// Arguments for [`emit_callother_inline`].
pub(crate) struct CallOtherEmitArgs {
    pub(crate) inst_pc: u64,
    pub(crate) fallthrough_pc: u64,
    pub(crate) next_ctx_w0: u32,
    pub(crate) retired_before: u32,
    pub(crate) epilogue_no_flush_lbl: Label,
}

/// Emits an in-place `CALLOTHER` instruction trampoline via `ShadowJitFrame::callother_inline`.
pub(crate) fn emit_callother_inline(
    asm: &mut X64Asm,
    cache: &mut RegValCache,
    args: CallOtherEmitArgs,
) {
    let pinned_abi = cache.pinned_abi();
    cache.before_possible_call(asm);
    cache.invalidate_all();
    if pinned_abi.is_active() {
        crate::pinned_abi::emit_x86_pinned_flush_all(asm, pinned_abi, PIN_STACK_OFFS);
        crate::pinned_abi::emit_x86_sync_insns_for_callother(asm);
    }
    asm.store_m32_imm(Reg::R12, ctx_off::NEXT_CTX_W0 as i32, args.next_ctx_w0);
    asm.mov_rr(Reg::Rdi, Reg::R12);
    asm.mov_ri64(Reg::Rsi, args.inst_pc);
    asm.mov_ri64(Reg::Rdx, args.fallthrough_pc);
    asm.mov_ri32(Reg::Rcx, args.retired_before);
    asm.call_mem(Reg::R12, FRAME_CALLOTHER_INLINE_OFF);
    let cont_lbl = asm.new_label();
    asm.test_r32(Reg::Rax, Reg::Rax);
    asm.jcc(Cc::E, cont_lbl);
    asm.load_u(Reg::Rax, Reg::R12, ctx_off::EXIT_REASON as i32, 4);
    asm.jmp(args.epilogue_no_flush_lbl);
    asm.bind(cont_lbl);
    asm.load_u(Reg::R13, Reg::R12, ctx_off::REGS_PTR as i32, 8);
    asm.load_u(Reg::R14, Reg::R12, ctx_off::UNIQUE_PTR as i32, 8);
    if pinned_abi.is_active() {
        crate::pinned_abi::emit_x86_pinned_reload_all(asm, pinned_abi, PIN_STACK_OFFS);
    }
}

/// Arguments for [`emit_fast_sysreg`].
pub(crate) struct FastSysregEmitArgs {
    pub(crate) kind: crate::pcode_types::FastSysregKind,
    pub(crate) cap_mask: u32,
    pub(crate) dst: Option<OptDest>,
    pub(crate) val: Option<OptOperand>,
    pub(crate) retired_before: u32,
    pub(crate) allow_wb: bool,
    pub(crate) bail_lbl: Label,
}

/// Emits inline mirrored system-register / counter lowering for [`crate::pcode_opt::OptOp::FastSysreg`].
pub(crate) fn emit_fast_sysreg(
    asm: &mut X64Asm,
    cache: &mut RegValCache,
    args: FastSysregEmitArgs,
) {
    use crate::abi::fast_sysreg_off;
    use crate::pcode_types::FastSysregKind;

    asm.load_u(
        Reg::Rcx,
        Reg::R12,
        shadow_frame_off::FAST_SYSREGS_PTR as i32,
        8,
    );
    asm.test_rr(Reg::Rcx, Reg::Rcx);
    asm.jcc(Cc::E, args.bail_lbl);
    asm.load_u(Reg::Rdx, Reg::Rcx, fast_sysreg_off::ENABLE_MASK as i32, 4);
    asm.mov_ri32(Reg::R8, args.cap_mask);
    asm.and_rr(Reg::Rdx, Reg::R8);
    asm.cmp_rr(Reg::Rdx, Reg::R8);
    asm.jcc(Cc::Ne, args.bail_lbl);

    match args.kind {
        FastSysregKind::CheckCap => {}
        FastSysregKind::ReadSlot { slot } => {
            let off = (fast_sysreg_off::REGS + usize::from(slot) * 8) as i32;
            asm.load_u(Reg::Rax, Reg::Rcx, off, 8);
            if let Some(d) = args.dst {
                asm.zext_in_place(Reg::Rax, d.size());
                cache.store(asm, d, Reg::Rax, args.allow_wb);
            }
        }
        FastSysregKind::WriteSlot { slot } => {
            if let Some(v_op) = args.val {
                cache.load(asm, Reg::Rax, v_op);
                // `cache.load` may flush pinned GPRs using `Rcx` as scratch: reload the pointer.
                asm.load_u(
                    Reg::Rcx,
                    Reg::R12,
                    crate::abi::shadow_frame_off::FAST_SYSREGS_PTR as i32,
                    8,
                );
                let off = (fast_sysreg_off::REGS + usize::from(slot) * 8) as i32;
                asm.store_u(Reg::Rcx, off, Reg::Rax, 8);
                asm.load_u(Reg::Rdx, Reg::Rcx, fast_sysreg_off::DIRTY_MASK as i32, 4);
                asm.or_ri(Reg::Rdx, 1i32 << slot);
                asm.store_u(Reg::Rcx, fast_sysreg_off::DIRTY_MASK as i32, Reg::Rdx, 4);
            }
        }
        FastSysregKind::ReadCntfrq => {
            asm.load_u(Reg::Rax, Reg::Rcx, fast_sysreg_off::CNTFRQ as i32, 8);
            if let Some(d) = args.dst {
                asm.zext_in_place(Reg::Rax, d.size());
                cache.store(asm, d, Reg::Rax, args.allow_wb);
            }
        }
        FastSysregKind::ReadCounter { sub_cntvoff } => {
            asm.load_u(
                Reg::Rax,
                Reg::R12,
                shadow_frame_off::COUNTER_END_TICKS as i32,
                8,
            );
            asm.load_u(Reg::Rdx, Reg::R12, ctx_off::ICOUNT_BUDGET as i32, 8);
            asm.sub_rr(Reg::Rax, Reg::Rdx);
            if args.retired_before > 0 {
                asm.add_ri(Reg::Rax, args.retired_before as i32);
            }
            if sub_cntvoff {
                asm.load_u(Reg::Rdx, Reg::Rcx, fast_sysreg_off::CNTVOFF as i32, 8);
                asm.sub_rr(Reg::Rax, Reg::Rdx);
            }
            if let Some(d) = args.dst {
                asm.zext_in_place(Reg::Rax, d.size());
                cache.store(asm, d, Reg::Rax, args.allow_wb);
            }
        }
    }
}

/// Arguments for [`emit_csr_access`].
pub(crate) struct CsrEmitArgs {
    pub(crate) space: AddressSpaceId,
    pub(crate) byte_offset: u32,
    pub(crate) dst: Option<OptDest>,
    pub(crate) val: Option<OptOperand>,
    pub(crate) size: u8,
    pub(crate) allow_wb: bool,
    pub(crate) fault_lbl: Label,
    pub(crate) inst_pc: u64,
}

/// Emits an in-place `csreg` space read or write via `ShadowJitFrame::csr_read` / `csr_write`.
pub(crate) fn emit_csr_access(asm: &mut X64Asm, cache: &mut RegValCache, args: CsrEmitArgs) {
    if let Some(d) = args.dst {
        cache.before_possible_call(asm);
        asm.mov_rr(Reg::Rdi, Reg::R12);
        asm.mov_ri32(Reg::Rsi, u32::from(args.space.0));
        asm.mov_ri32(Reg::Rdx, args.byte_offset);
        asm.mov_ri32(Reg::Rcx, u32::from(args.size));
        emit_store_next_pc(asm, args.inst_pc);
        asm.call_mem(Reg::R12, FRAME_CSR_READ_OFF);
        asm.cmp_m32_imm(Reg::R12, ctx_off::EXIT_REASON as i32, 0);
        asm.jcc(Cc::Ne, args.fault_lbl);
        asm.zext_in_place(Reg::Rax, d.size());
        cache.store(asm, d, Reg::Rax, args.allow_wb);
    } else if let Some(v_op) = args.val {
        cache.load(asm, Reg::Rcx, v_op);
        cache.before_possible_call(asm);
        asm.mov_rr(Reg::Rdi, Reg::R12);
        asm.mov_ri32(Reg::Rsi, u32::from(args.space.0));
        asm.mov_ri32(Reg::Rdx, args.byte_offset);
        asm.mov_ri32(Reg::R8, u32::from(args.size));
        emit_store_next_pc(asm, args.inst_pc);
        asm.call_mem(Reg::R12, FRAME_CSR_WRITE_OFF);
        emit_check_store_status(asm, args.fault_lbl);
    }
}

/// Common context passed to Tier-1 `x86_64` RAM load/store emitters.
#[derive(Clone, Copy)]
pub(crate) struct MemEmitCtx {
    pub(crate) fast_tlb: bool,
    pub(crate) huge_shift: u8,
    pub(crate) fault_lbl: Label,
    pub(crate) inst_pc: u64,
}

/// Emits a scalar default-RAM load with inline read-TLB fast path that keeps `R10`/`R11` live.
pub(crate) fn emit_load_ram(
    asm: &mut X64Asm,
    cache: &mut RegValCache,
    dst: OptDest,
    addr: OptOperand,
    allow_wb: bool,
    mctx: MemEmitCtx,
) {
    let size = dst.size();
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();

    // rsi = guest_addr (preserved in arg2 register for slow-path call).
    cache.load(asm, Reg::Rsi, addr);
    if size > 1 {
        asm.mov_rr(Reg::Rcx, Reg::Rsi);
        asm.and_ri(Reg::Rcx, GUEST_PAGE_OFFSET_MASK as i32);
        asm.cmp_ri(Reg::Rcx, (GUEST_PAGE_SIZE - u64::from(size)) as i32);
        asm.jcc(Cc::A, slow_lbl);
    }
    emit_probe_read_tlb_rsi(asm, slow_lbl, mctx.fast_tlb, mctx.huge_shift);
    asm.load_u(Reg::Rax, Reg::Rdx, 0, size);
    asm.jmp(done_lbl);

    // Slow path: preserve live caller-saved cache slots across `helpers.mem_load`.
    asm.bind(slow_lbl);
    cache.save_caller_regs_cold(asm, SAVED_R10_OFF, SAVED_R11_OFF);
    asm.mov_rr(Reg::Rdi, Reg::R12);
    asm.mov_ri32(Reg::Rdx, u32::from(size));
    emit_store_next_pc(asm, mctx.inst_pc);
    asm.load_u(Reg::Rax, Reg::R12, ctx_off::HELPER_TABLE as i32, 8);
    asm.call_mem(Reg::Rax, helper_off::MEM_LOAD as i32);
    asm.cmp_m32_imm(Reg::R12, ctx_off::EXIT_REASON as i32, 0);
    asm.jcc(Cc::Ne, mctx.fault_lbl);
    asm.zext_in_place(Reg::Rax, size);
    cache.restore_caller_regs_cold(asm, SAVED_R10_OFF, SAVED_R11_OFF);

    asm.bind(done_lbl);
    cache.store(asm, dst, Reg::Rax, allow_wb);
}

/// Emits a scalar default-RAM store with inline write-TLB fast path that keeps `R10`/`R11` live.
pub(crate) fn emit_store_ram(
    asm: &mut X64Asm,
    cache: &mut RegValCache,
    addr: OptOperand,
    val: OptOperand,
    mctx: MemEmitCtx,
) {
    let size = val.size();
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();

    // rsi = guest_addr, r9 = value (kept across TLB check; moved to rdx on slow call).
    cache.load(asm, Reg::Rsi, addr);
    cache.load(asm, Reg::R9, val);
    if size > 1 {
        asm.mov_rr(Reg::Rcx, Reg::Rsi);
        asm.and_ri(Reg::Rcx, GUEST_PAGE_OFFSET_MASK as i32);
        asm.cmp_ri(Reg::Rcx, (GUEST_PAGE_SIZE - u64::from(size)) as i32);
        asm.jcc(Cc::A, slow_lbl);
    }
    emit_probe_write_tlb_rsi(asm, slow_lbl, mctx.fast_tlb, mctx.huge_shift);
    asm.store_u(Reg::Rdx, 0, Reg::R9, size);
    asm.jmp(done_lbl);

    // Slow path: preserve live caller-saved cache slots across `helpers.mem_store`.
    asm.bind(slow_lbl);
    cache.save_caller_regs_cold(asm, SAVED_R10_OFF, SAVED_R11_OFF);
    asm.mov_rr(Reg::Rdi, Reg::R12);
    asm.mov_rr(Reg::Rdx, Reg::R9);
    asm.mov_ri32(Reg::Rcx, u32::from(size));
    emit_store_next_pc(asm, mctx.inst_pc);
    asm.load_u(Reg::Rax, Reg::R12, ctx_off::HELPER_TABLE as i32, 8);
    asm.call_mem(Reg::Rax, helper_off::MEM_STORE as i32);
    emit_check_store_status(asm, mctx.fault_lbl);
    cache.restore_caller_regs_cold(asm, SAVED_R10_OFF, SAVED_R11_OFF);

    asm.bind(done_lbl);
}

/// Emits an atomic 16-byte ascending RAM load (`dst_lo = [addr]`, `dst_hi = [addr + 8]`).
pub(crate) fn emit_load_ram_pair(
    asm: &mut X64Asm,
    cache: &mut RegValCache,
    dests: (OptDest, OptDest),
    addr: OptOperand,
    allow_wb: bool,
    mctx: MemEmitCtx,
) {
    let (dst_lo, dst_hi) = dests;
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();
    cache.load(asm, Reg::Rsi, addr);
    asm.mov_rr(Reg::Rcx, Reg::Rsi);
    asm.and_ri(Reg::Rcx, GUEST_PAGE_OFFSET_MASK as i32);
    asm.cmp_ri(Reg::Rcx, (GUEST_PAGE_SIZE - 16) as i32);
    asm.jcc(Cc::A, slow_lbl);
    emit_probe_read_tlb_rsi(asm, slow_lbl, mctx.fast_tlb, mctx.huge_shift);
    asm.load_u(Reg::Rax, Reg::Rdx, 0, 8);
    asm.load_u(Reg::R9, Reg::Rdx, 8, 8);
    asm.jmp(done_lbl);

    asm.bind(slow_lbl);
    cache.save_caller_regs_cold(asm, SAVED_R10_OFF, SAVED_R11_OFF);
    asm.mov_rr(Reg::Rdi, Reg::R12);
    emit_store_next_pc(asm, mctx.inst_pc);
    asm.call_mem(Reg::R12, FRAME_LOAD_PAIR_OFF);
    asm.cmp_m32_imm(Reg::R12, ctx_off::EXIT_REASON as i32, 0);
    asm.jcc(Cc::Ne, mctx.fault_lbl);
    asm.load_u(Reg::R9, Reg::R12, FRAME_PAIR_HI_OFF, 8);
    cache.restore_caller_regs_cold(asm, SAVED_R10_OFF, SAVED_R11_OFF);

    asm.bind(done_lbl);
    asm.zext_in_place(Reg::Rax, dst_lo.size());
    asm.zext_in_place(Reg::R9, dst_hi.size());
    cache.store(asm, dst_lo, Reg::Rax, allow_wb);
    cache.store(asm, dst_hi, Reg::R9, allow_wb);
}

/// Emits an atomic 16-byte ascending RAM store (`[addr] = lo`, `[addr + 8] = hi`).
pub(crate) fn emit_store_ram_pair(
    asm: &mut X64Asm,
    cache: &mut RegValCache,
    addr: OptOperand,
    vals: (OptOperand, OptOperand),
    mctx: MemEmitCtx,
) {
    let (lo, hi) = vals;
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();
    cache.load(asm, Reg::Rsi, addr);
    cache.load(asm, Reg::R9, lo);
    cache.load(asm, Reg::Rax, hi);
    asm.mov_rr(Reg::Rcx, Reg::Rsi);
    asm.and_ri(Reg::Rcx, GUEST_PAGE_OFFSET_MASK as i32);
    asm.cmp_ri(Reg::Rcx, (GUEST_PAGE_SIZE - 16) as i32);
    asm.jcc(Cc::A, slow_lbl);
    emit_probe_write_tlb_rsi(asm, slow_lbl, mctx.fast_tlb, mctx.huge_shift);
    asm.store_u(Reg::Rdx, 0, Reg::R9, 8);
    asm.store_u(Reg::Rdx, 8, Reg::Rax, 8);
    asm.jmp(done_lbl);

    asm.bind(slow_lbl);
    cache.save_caller_regs_cold(asm, SAVED_R10_OFF, SAVED_R11_OFF);
    asm.mov_rr(Reg::Rdi, Reg::R12);
    asm.mov_rr(Reg::Rdx, Reg::R9);
    asm.mov_rr(Reg::Rcx, Reg::Rax);
    emit_store_next_pc(asm, mctx.inst_pc);
    asm.call_mem(Reg::R12, shadow_frame_off::STORE_PAIR as i32);
    emit_check_store_status(asm, mctx.fault_lbl);
    cache.restore_caller_regs_cold(asm, SAVED_R10_OFF, SAVED_R11_OFF);
    asm.bind(done_lbl);
}

/// Emits an atomic 32-byte ascending RAM store (`[addr + 8*i] = words[i]`, e.g. `stp qN, qM`).
pub(crate) fn emit_store_ram_quad(
    asm: &mut X64Asm,
    cache: &mut RegValCache,
    addr: OptOperand,
    words: [OptOperand; 4],
    mctx: MemEmitCtx,
) {
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();
    cache.load(asm, Reg::Rsi, addr);
    cache.flush_dirty_uniques(asm);
    asm.mov_rr(Reg::Rcx, Reg::Rsi);
    asm.and_ri(Reg::Rcx, GUEST_PAGE_OFFSET_MASK as i32);
    asm.cmp_ri(Reg::Rcx, (GUEST_PAGE_SIZE - 32) as i32);
    asm.jcc(Cc::A, slow_lbl);
    emit_probe_write_tlb_rsi(asm, slow_lbl, mctx.fast_tlb, mctx.huge_shift);
    for (i, &word) in words.iter().enumerate() {
        cache.load_no_insert(asm, Reg::Rax, word);
        asm.store_u(Reg::Rdx, (i as i32) * 8, Reg::Rax, 8);
    }
    asm.jmp(done_lbl);

    asm.bind(slow_lbl);
    cache.load_no_insert(asm, Reg::Rdx, words[0]);
    cache.load_no_insert(asm, Reg::Rcx, words[1]);
    cache.load_no_insert(asm, Reg::R8, words[2]);
    cache.load_no_insert(asm, Reg::R9, words[3]);
    cache.save_caller_regs_cold(asm, SAVED_R10_OFF, SAVED_R11_OFF);
    asm.mov_rr(Reg::Rdi, Reg::R12);
    emit_store_next_pc(asm, mctx.inst_pc);
    asm.call_mem(Reg::R12, FRAME_STORE_QUAD_OFF);
    emit_check_store_status(asm, mctx.fault_lbl);
    cache.restore_caller_regs_cold(asm, SAVED_R10_OFF, SAVED_R11_OFF);
    asm.bind(done_lbl);
}

/// Emits an atomic contiguous `1..=128`-byte store from `unique[src_unique..src_unique+byte_len]`.
///
/// In-page hits write directly via the write TLB; TLB misses and cross-page spans call
/// `ShadowJitFrame::store_span`.
pub(crate) fn emit_store_ram_span(
    asm: &mut X64Asm,
    cache: &mut RegValCache,
    addr: OptOperand,
    src_unique: u32,
    byte_len: u8,
    mctx: MemEmitCtx,
) {
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();
    cache.load(asm, Reg::Rsi, addr);
    cache.flush_dirty_uniques(asm);
    if byte_len == 0 || byte_len > 128 {
        asm.jmp(slow_lbl);
    } else {
        asm.mov_rr(Reg::Rcx, Reg::Rsi);
        asm.and_ri(Reg::Rcx, GUEST_PAGE_OFFSET_MASK as i32);
        asm.cmp_ri(Reg::Rcx, (GUEST_PAGE_SIZE - u64::from(byte_len)) as i32);
        asm.jcc(Cc::A, slow_lbl);
        emit_probe_write_tlb_rsi(asm, slow_lbl, mctx.fast_tlb, mctx.huge_shift);
        let mut cursor = 0u32;
        let total = u32::from(byte_len);
        while cursor < total {
            let rem = total - cursor;
            let sz: u8 = if rem >= 8 {
                8
            } else if rem >= 4 {
                4
            } else if rem >= 2 {
                2
            } else {
                1
            };
            asm.load_u(Reg::Rax, Reg::R14, (src_unique + cursor) as i32, sz);
            asm.store_u(Reg::Rdx, cursor as i32, Reg::Rax, sz);
            cursor += u32::from(sz);
        }
        asm.jmp(done_lbl);
    }

    asm.bind(slow_lbl);
    cache.save_caller_regs_cold(asm, SAVED_R10_OFF, SAVED_R11_OFF);
    asm.mov_rr(Reg::Rdi, Reg::R12);
    asm.mov_ri32(Reg::Rdx, src_unique);
    asm.mov_ri32(Reg::Rcx, u32::from(byte_len));
    emit_store_next_pc(asm, mctx.inst_pc);
    asm.call_mem(Reg::R12, shadow_frame_off::STORE_SPAN as i32);
    emit_check_store_status(asm, mctx.fault_lbl);
    cache.restore_caller_regs_cold(asm, SAVED_R10_OFF, SAVED_R11_OFF);
    asm.bind(done_lbl);
}

/// Emits an atomic 64-byte-aligned zero fill (`DC_ZVA`).
pub(crate) fn emit_zero_cache_line(
    asm: &mut X64Asm,
    cache: &mut RegValCache,
    addr: OptOperand,
    mctx: MemEmitCtx,
) {
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();
    cache.load(asm, Reg::Rsi, addr);
    asm.and_ri(Reg::Rsi, !63);
    emit_probe_write_tlb_rsi(asm, slow_lbl, mctx.fast_tlb, mctx.huge_shift);
    asm.xor_r32(Reg::Rax, Reg::Rax);
    for i in 0..8 {
        asm.store_u(Reg::Rdx, i * 8, Reg::Rax, 8);
    }
    asm.jmp(done_lbl);

    asm.bind(slow_lbl);
    cache.save_caller_regs_cold(asm, SAVED_R10_OFF, SAVED_R11_OFF);
    asm.mov_rr(Reg::Rdi, Reg::R12);
    emit_store_next_pc(asm, mctx.inst_pc);
    asm.call_mem(Reg::R12, shadow_frame_off::ZERO_CACHE_LINE as i32);
    emit_check_store_status(asm, mctx.fault_lbl);
    cache.restore_caller_regs_cold(asm, SAVED_R10_OFF, SAVED_R11_OFF);
    asm.bind(done_lbl);
}

/// Emits guarded 128-by-64 division (`UDiv128` / `SDiv128`) via `ShadowJitFrame::{u,s}div128`.
pub(crate) fn emit_div128(
    asm: &mut X64Asm,
    cache: &mut RegValCache,
    signed: bool,
    dests: (OptDest, OptDest),
    args: (OptOperand, OptOperand, OptOperand),
    allow_wb: bool,
    fault_and_pc: (Label, u64),
) {
    let (dst_q, dst_r) = dests;
    let (lo, hi, div) = args;
    let (fault_lbl, inst_pc) = fault_and_pc;
    cache.load(asm, Reg::Rsi, lo);
    cache.load(asm, Reg::Rdx, hi);
    cache.load(asm, Reg::Rcx, div);
    cache.before_possible_call(asm);
    asm.mov_rr(Reg::Rdi, Reg::R12);
    emit_store_next_pc(asm, inst_pc);
    let helper_off = if signed {
        FRAME_SDIV128_OFF
    } else {
        FRAME_UDIV128_OFF
    };
    asm.call_mem(Reg::R12, helper_off);
    asm.cmp_m32_imm(Reg::R12, ctx_off::EXIT_REASON as i32, 0);
    asm.jcc(Cc::Ne, fault_lbl);
    asm.load_u(Reg::R9, Reg::R12, FRAME_PAIR_HI_OFF, 8);
    asm.zext_in_place(Reg::Rax, dst_q.size());
    asm.zext_in_place(Reg::R9, dst_r.size());
    cache.store(asm, dst_q, Reg::Rax, allow_wb);
    cache.store(asm, dst_r, Reg::R9, allow_wb);
}

/// Emits Tier-1 indirect exit (with optional inline RAS + IBTC tail-jump when `ibtc_ctx_w0` is
/// `Some`), preserving all 5 `PinnedGprAbi` guest GPRs live across chained tail-jumps.
fn emit_ibtc_or_exit(
    asm: &mut X64Asm,
    out_ctx_w0: u32,
    ibtc_ctx_w0: Option<u32>,
    ctx: &DynExitCtx,
) {
    if ctx.check_smc {
        let smc_stub = asm.new_label();
        let no_smc = asm.new_label();
        asm.cmp_m32_imm(Reg::Rsp, SMC_PENDING_OFF, 0);
        asm.jcc(Cc::E, no_smc);
        asm.bind(smc_stub);
        asm.store_u(Reg::R12, ctx_off::NEXT_PC as i32, Reg::Rax, 8);
        asm.store_m32_imm(Reg::R12, ctx_off::NEXT_CTX_W0 as i32, out_ctx_w0);
        asm.jmp(ctx.smc_exit_lbl);
        asm.bind(no_smc);
    }
    if let Some(crate::tier2_ras::RasSiteHint::CallInd {
        fallthrough_pc,
        site_id,
    }) = ctx.ras_hint
    {
        let ras_ctx_check = Some(ctx.entry_ctx_w0);
        crate::tier2_ras::emit_tier1_x86_ras_push(asm, fallthrough_pc, site_id, ras_ctx_check);
    }
    if let Some(want_ctx_w0) = ibtc_ctx_w0 {
        let miss_lbl = asm.new_label();
        let way1_lbl = asm.new_label();
        let have_entry_lbl = asm.new_label();
        let budget_zero_lbl = asm.new_label();
        asm.cmp_m64_imm(Reg::R12, ctx_off::ICOUNT_BUDGET as i32, 0);
        asm.jcc(Cc::E, budget_zero_lbl);
        asm.cmp_m32_imm(
            Reg::R12,
            shadow_frame_off::IBTC_CTX_W0 as i32,
            want_ctx_w0 as i32,
        );
        asm.jcc(Cc::Ne, miss_lbl);
        if matches!(ctx.ras_hint, Some(crate::tier2_ras::RasSiteHint::Return)) {
            let ibtc_lbl = asm.new_label();
            crate::tier2_ras::emit_tier1_x86_ras_probe(
                asm,
                ctx.pinned_abi,
                PIN_STACK_OFFS,
                ibtc_lbl,
            );
            asm.bind(ibtc_lbl);
        }
        asm.load_u(Reg::Rdx, Reg::R12, shadow_frame_off::T1_IBTC_PTR as i32, 8);
        asm.test_rr(Reg::Rdx, Reg::Rdx);
        asm.jcc(Cc::E, miss_lbl);
        asm.mov_rr(Reg::Rcx, Reg::Rax);
        asm.shr_imm(Reg::Rcx, IBTC_HASH_SHIFT);
        asm.xor_rr(Reg::Rcx, Reg::Rax);
        asm.and_ri(Reg::Rcx, IBTC_MASK as i32);
        asm.shl_imm(Reg::Rcx, IBTC_SET_SHIFT);
        asm.add_rr(Reg::Rdx, Reg::Rcx);
        asm.cmp_m64_r(Reg::Rdx, 0, Reg::Rax);
        asm.jcc(Cc::Ne, way1_lbl);
        asm.load_u(Reg::R10, Reg::Rdx, IBTC_ENTRY_PTR_OFF, 8);
        asm.jmp(have_entry_lbl);
        asm.bind(way1_lbl);
        asm.cmp_m64_r(Reg::Rdx, IBTC_WAY1_PC_OFF, Reg::Rax);
        asm.jcc(Cc::Ne, miss_lbl);
        asm.load_u(Reg::R10, Reg::Rdx, IBTC_WAY1_PTR_OFF, 8);
        asm.bind(have_entry_lbl);
        asm.test_rr(Reg::R10, Reg::R10);
        asm.jcc(Cc::E, miss_lbl);
        // Restore `CallConv::Tail` frame with `(rdi=ctx, rsi..r9=g0..g4)` and tail-jump via `r10`.
        crate::pinned_abi::emit_x86_pinned_tail_args(asm, ctx.pinned_abi, PIN_STACK_OFFS);
        emit_epilogue_pops(asm);
        asm.jmp_r(Reg::R10);

        asm.bind(budget_zero_lbl);
        asm.store_u(Reg::R12, ctx_off::NEXT_PC as i32, Reg::Rax, 8);
        asm.store_m32_imm(Reg::R12, ctx_off::NEXT_CTX_W0 as i32, out_ctx_w0);
        asm.mov_ri32(Reg::Rax, JitExitReason::BudgetExhausted as u32);
        asm.store_u(Reg::R12, ctx_off::EXIT_REASON as i32, Reg::Rax, 4);
        asm.jmp(ctx.epilogue_lbl);

        asm.bind(miss_lbl);
    }
    asm.store_u(Reg::R12, ctx_off::NEXT_PC as i32, Reg::Rax, 8);
    asm.store_m32_imm(Reg::R12, ctx_off::NEXT_CTX_W0 as i32, out_ctx_w0);
    asm.xor_r32(Reg::Rax, Reg::Rax);
    asm.store_u(Reg::R12, ctx_off::EXIT_REASON as i32, Reg::Rax, 4);
    asm.jmp(ctx.epilogue_lbl);
}

/// Context parameters for [`emit_branch_ind`] and [`emit_arm_branch_ind`].
pub(crate) struct DynExitCtx {
    pub(crate) addr_mask: u64,
    pub(crate) entry_ctx_w0: u32,
    pub(crate) next_ctx_w0: u32,
    pub(crate) retired_after: u32,
    pub(crate) smc_exit_lbl: Label,
    pub(crate) epilogue_lbl: Label,
    pub(crate) check_smc: bool,
    pub(crate) pinned_abi: crate::pinned_abi::PinnedGprAbi,
    pub(crate) ras_hint: Option<crate::tier2_ras::RasSiteHint>,
}

/// Emits Tier-1 `BranchInd` with inline RAS + IBTC tail-jump when `ctx.next_ctx_w0` matches the
/// runtime `ShadowJitFrame::ibtc_ctx_w0` (checked inside `emit_ibtc_or_exit`).
pub(crate) fn emit_branch_ind(
    asm: &mut X64Asm,
    cache: &mut RegValCache,
    target: OptOperand,
    ctx: DynExitCtx,
) {
    cache.load(asm, Reg::Rax, target);
    if ctx.addr_mask != u64::MAX {
        asm.mov_ri64(Reg::Rcx, ctx.addr_mask);
        asm.and_rr(Reg::Rax, Reg::Rcx);
    }
    emit_commit_counts(asm, ctx.retired_after, ctx.pinned_abi.is_active());
    emit_ibtc_or_exit(asm, ctx.next_ctx_w0, Some(ctx.next_ctx_w0), &ctx);
}

/// Emits Tier-1 `ArmBranchInd`, updating `TMode` from `tmode != 0`, clearing bit 0 of `target`
/// and any transient ARM/Thumb `IT` state (via `ctx.next_ctx_w0`), and tail-jumping via RAS/IBTC
/// when staying in `ctx.next_ctx_w0`.
pub(crate) fn emit_arm_branch_ind(
    asm: &mut X64Asm,
    cache: &mut RegValCache,
    target: OptOperand,
    tmode: OptOperand,
    tmode_bit: u32,
    ctx: DynExitCtx,
) {
    let flip_lbl = asm.new_label();
    cache.load(asm, Reg::Rax, target);
    asm.mov_ri64(Reg::Rcx, ctx.addr_mask & !1u64);
    asm.and_rr(Reg::Rax, Reg::Rcx);
    cache.load(asm, Reg::R9, tmode);
    emit_commit_counts(asm, ctx.retired_after, ctx.pinned_abi.is_active());
    asm.test_rr(Reg::R9, Reg::R9);
    let base_thumb = (ctx.next_ctx_w0 & tmode_bit) != 0;
    asm.jcc(if base_thumb { Cc::E } else { Cc::Ne }, flip_lbl);
    emit_ibtc_or_exit(asm, ctx.next_ctx_w0, Some(ctx.next_ctx_w0), &ctx);

    asm.bind(flip_lbl);
    emit_ibtc_or_exit(asm, ctx.next_ctx_w0 ^ tmode_bit, None, &ctx);
}

/// Fast-path Tier-1 emitter for binary ALU ops whose RHS is a constant (`lhs` is already loaded
/// and zero-extended in `RAX`). Returns `true` when emitted with the result in `RAX`.
fn try_emit_alu_const_rhs(
    asm: &mut X64Asm,
    op: PcodeOp,
    dst_size: u8,
    lsize: u8,
    raw_k: u64,
    rsize: u8,
) -> bool {
    let k = raw_k & width_mask(rsize);
    let lbits = u64::from(lsize) * 8;
    match op {
        PcodeOp::IntLeft => {
            if k >= lbits {
                asm.xor_r32(Reg::Rax, Reg::Rax);
            } else {
                if k > 0 {
                    asm.shl_imm(Reg::Rax, k as u8);
                }
                asm.zext_in_place(Reg::Rax, dst_size);
            }
            true
        }
        PcodeOp::IntRight => {
            if k >= lbits {
                asm.xor_r32(Reg::Rax, Reg::Rax);
            } else {
                if k > 0 {
                    asm.shr_imm(Reg::Rax, k as u8);
                }
                if dst_size < lsize {
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
            }
            true
        }
        PcodeOp::IntSRight => {
            if k == 0 {
                asm.zext_in_place(Reg::Rax, dst_size);
            } else {
                asm.sext_in_place(Reg::Rax, lsize);
                asm.sar_imm(Reg::Rax, if k >= lbits { 63 } else { k as u8 });
                asm.zext_in_place(Reg::Rax, dst_size);
            }
            true
        }
        PcodeOp::IntAdd | PcodeOp::IntSub | PcodeOp::IntAnd | PcodeOp::IntOr | PcodeOp::IntXor => {
            if k == 0 {
                if op == PcodeOp::IntAnd {
                    asm.xor_r32(Reg::Rax, Reg::Rax);
                } else if dst_size < lsize {
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                return true;
            }
            let Ok(imm) = i32::try_from(k as i64) else {
                return false;
            };
            match op {
                PcodeOp::IntAdd => asm.add_ri(Reg::Rax, imm),
                PcodeOp::IntSub => asm.sub_ri(Reg::Rax, imm),
                PcodeOp::IntAnd => asm.and_ri(Reg::Rax, imm),
                PcodeOp::IntOr => asm.or_ri(Reg::Rax, imm),
                _ => asm.xor_ri(Reg::Rax, imm),
            }
            asm.zext_in_place(Reg::Rax, dst_size);
            true
        }
        PcodeOp::IntEqual | PcodeOp::IntNotEqual | PcodeOp::IntLess | PcodeOp::IntLessEqual => {
            let Ok(imm) = i32::try_from(k as i64) else {
                return false;
            };
            if imm == 0 && matches!(op, PcodeOp::IntEqual | PcodeOp::IntNotEqual) {
                asm.test_rr(Reg::Rax, Reg::Rax);
            } else {
                asm.cmp_ri(Reg::Rax, imm);
            }
            let cc = match op {
                PcodeOp::IntEqual => Cc::E,
                PcodeOp::IntNotEqual => Cc::Ne,
                PcodeOp::IntLess => Cc::B,
                _ => Cc::Be,
            };
            asm.setcc_zext(cc, Reg::Rax);
            true
        }
        PcodeOp::IntSLess | PcodeOp::IntSLessEqual => {
            let k_sext = sign_extend_u64(raw_k, rsize);
            if op == PcodeOp::IntSLess && k_sext == 0 {
                asm.shr_imm(Reg::Rax, (lbits - 1) as u8);
                return true;
            }
            let Ok(imm) = i32::try_from(k_sext) else {
                return false;
            };
            asm.sext_in_place(Reg::Rax, lsize);
            asm.cmp_ri(Reg::Rax, imm);
            asm.setcc_zext(
                if op == PcodeOp::IntSLess {
                    Cc::L
                } else {
                    Cc::Le
                },
                Reg::Rax,
            );
            true
        }
        PcodeOp::IntCarry | PcodeOp::IntSCarry | PcodeOp::IntSBorrow if lsize == 8 => {
            let Ok(imm) = i32::try_from(k as i64) else {
                return false;
            };
            match op {
                PcodeOp::IntCarry => {
                    asm.add_ri(Reg::Rax, imm);
                    asm.setcc_zext(Cc::B, Reg::Rax);
                }
                PcodeOp::IntSCarry => {
                    asm.add_ri(Reg::Rax, imm);
                    asm.setcc_zext(Cc::O, Reg::Rax);
                }
                _ => {
                    asm.cmp_ri(Reg::Rax, imm);
                    asm.setcc_zext(Cc::O, Reg::Rax);
                }
            }
            true
        }
        _ => false,
    }
}

/// Emits guarded integer division or remainder (`IntDiv`, `IntSDiv`, `IntRem`, `IntSRem`).
pub(crate) fn emit_div_rem(
    asm: &mut X64Asm,
    cache: &mut RegValCache,
    op: PcodeOp,
    dst: OptDest,
    operands: (OptOperand, OptOperand),
    allow_wb: bool,
    bail_lbl: Label,
) {
    let (lhs, rhs) = operands;
    cache.load(asm, Reg::Rax, lhs);
    cache.load(asm, Reg::Rcx, rhs);
    // Guard divisor == 0 -> bailout to Tier-0.
    asm.test_rr(Reg::Rcx, Reg::Rcx);
    asm.jcc(Cc::E, bail_lbl);

    let signed = matches!(op, PcodeOp::IntSDiv | PcodeOp::IntSRem);
    if signed {
        let sign = 1u64 << (u32::from(lhs.size()) * 8 - 1);
        let all_ones = width_mask(rhs.size());
        let ok_lbl = asm.new_label();
        asm.mov_ri64(Reg::R8, sign);
        asm.cmp_rr(Reg::Rax, Reg::R8);
        asm.jcc(Cc::Ne, ok_lbl);
        asm.mov_ri64(Reg::R8, all_ones);
        asm.cmp_rr(Reg::Rcx, Reg::R8);
        asm.jcc(Cc::E, bail_lbl);
        asm.bind(ok_lbl);

        asm.sext_in_place(Reg::Rax, lhs.size());
        asm.sext_in_place(Reg::Rcx, rhs.size());
        asm.cqo();
        asm.idiv_r(Reg::Rcx);
    } else {
        asm.xor_r32(Reg::Rdx, Reg::Rdx);
        asm.div_r(Reg::Rcx);
    }

    let result_reg = if matches!(op, PcodeOp::IntRem | PcodeOp::IntSRem) {
        Reg::Rdx
    } else {
        Reg::Rax
    };
    asm.zext_in_place(result_reg, dst.size());
    cache.store(asm, dst, result_reg, allow_wb);
}

#[inline]
fn rhs_is_read_only(op: PcodeOp, lsize: u8) -> bool {
    matches!(
        op,
        PcodeOp::IntAdd
            | PcodeOp::IntSub
            | PcodeOp::IntAnd
            | PcodeOp::IntOr
            | PcodeOp::IntXor
            | PcodeOp::IntMult
            | PcodeOp::IntEqual
            | PcodeOp::IntNotEqual
            | PcodeOp::IntLess
            | PcodeOp::IntLessEqual
            | PcodeOp::IntCarry
            | PcodeOp::Piece
    ) || (matches!(op, PcodeOp::IntSCarry | PcodeOp::IntSBorrow) && matches!(lsize, 4 | 8))
}

/// Evaluates a scalar P-Code ALU op, leaving its zero-extended result in `RAX`.
pub(crate) fn emit_alu(
    asm: &mut X64Asm,
    cache: &mut RegValCache,
    op: PcodeOp,
    dst_size: u8,
    lhs: OptOperand,
    rhs: Option<OptOperand>,
) {
    let lsize = lhs.size();
    let lbits = i32::from(lsize) * 8;
    match op {
        PcodeOp::Copy | PcodeOp::IntZExt => {
            cache.load(asm, Reg::Rax, lhs);
            asm.zext_in_place(Reg::Rax, dst_size);
        }
        PcodeOp::IntSExt => {
            cache.load(asm, Reg::Rax, lhs);
            asm.sext_in_place(Reg::Rax, lsize);
            asm.zext_in_place(Reg::Rax, dst_size);
        }
        PcodeOp::Int2Comp => {
            cache.load(asm, Reg::Rax, lhs);
            asm.neg_r(Reg::Rax);
            asm.zext_in_place(Reg::Rax, dst_size);
        }
        PcodeOp::IntNegate => {
            cache.load(asm, Reg::Rax, lhs);
            asm.not_r(Reg::Rax);
            asm.zext_in_place(Reg::Rax, dst_size);
        }
        PcodeOp::BoolNegate => {
            cache.load(asm, Reg::Rax, lhs);
            asm.test_rr(Reg::Rax, Reg::Rax);
            asm.setcc_zext(Cc::E, Reg::Rax);
        }
        PcodeOp::PopCount => {
            cache.load(asm, Reg::Rax, lhs);
            asm.popcnt_rr(Reg::Rax, Reg::Rax);
            asm.zext_in_place(Reg::Rax, dst_size);
        }
        PcodeOp::LzCount => {
            let is_zero = asm.new_label();
            let done = asm.new_label();
            cache.load(asm, Reg::Rcx, lhs);
            asm.test_rr(Reg::Rcx, Reg::Rcx);
            asm.jcc(Cc::E, is_zero);
            asm.bsr_rr(Reg::Rcx, Reg::Rcx);
            asm.mov_ri32(Reg::Rax, (lbits - 1) as u32);
            asm.sub_rr(Reg::Rax, Reg::Rcx);
            asm.jmp(done);
            asm.bind(is_zero);
            asm.mov_ri32(Reg::Rax, lbits as u32);
            asm.bind(done);
            asm.zext_in_place(Reg::Rax, dst_size);
        }
        _ => {
            let Some(rhs_op) = rhs else {
                asm.xor_r32(Reg::Rax, Reg::Rax);
                return;
            };
            let rsize = rhs_op.size();
            cache.load(asm, Reg::Rax, lhs);
            if let OptOperand::Const { value, size } = rhs_op
                && try_emit_alu_const_rhs(asm, op, dst_size, lsize, value, size)
            {
                return;
            }
            let r_rhs = if rhs_is_read_only(op, lsize)
                && let Some(cached) = cache.lookup_exact_reg(rhs_op)
            {
                cached
            } else {
                cache.load(asm, Reg::Rcx, rhs_op);
                Reg::Rcx
            };
            match op {
                PcodeOp::IntAdd => {
                    asm.add_rr(Reg::Rax, r_rhs);
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                PcodeOp::IntSub => {
                    asm.sub_rr(Reg::Rax, r_rhs);
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                PcodeOp::IntAnd => {
                    asm.and_rr(Reg::Rax, r_rhs);
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                PcodeOp::IntOr => {
                    asm.or_rr(Reg::Rax, r_rhs);
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                PcodeOp::IntXor => {
                    asm.xor_rr(Reg::Rax, r_rhs);
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                PcodeOp::IntMult => {
                    asm.imul_rr(Reg::Rax, r_rhs);
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                PcodeOp::IntEqual => {
                    asm.cmp_rr(Reg::Rax, r_rhs);
                    asm.setcc_zext(Cc::E, Reg::Rax);
                }
                PcodeOp::IntNotEqual => {
                    asm.cmp_rr(Reg::Rax, r_rhs);
                    asm.setcc_zext(Cc::Ne, Reg::Rax);
                }
                PcodeOp::IntLess => {
                    asm.cmp_rr(Reg::Rax, r_rhs);
                    asm.setcc_zext(Cc::B, Reg::Rax);
                }
                PcodeOp::IntLessEqual => {
                    asm.cmp_rr(Reg::Rax, r_rhs);
                    asm.setcc_zext(Cc::Be, Reg::Rax);
                }
                PcodeOp::IntSLess => {
                    asm.sext_in_place(Reg::Rax, lsize);
                    asm.sext_in_place(Reg::Rcx, rsize);
                    asm.cmp_rr(Reg::Rax, Reg::Rcx);
                    asm.setcc_zext(Cc::L, Reg::Rax);
                }
                PcodeOp::IntSLessEqual => {
                    asm.sext_in_place(Reg::Rax, lsize);
                    asm.sext_in_place(Reg::Rcx, rsize);
                    asm.cmp_rr(Reg::Rax, Reg::Rcx);
                    asm.setcc_zext(Cc::Le, Reg::Rax);
                }
                PcodeOp::IntCarry if lsize == 8 => {
                    asm.add_rr(Reg::Rax, r_rhs);
                    asm.setcc_zext(Cc::B, Reg::Rax);
                }
                PcodeOp::IntCarry if lsize == 4 => {
                    asm.add_r32_r32(Reg::Rax, r_rhs);
                    asm.setcc_zext(Cc::B, Reg::Rax);
                }
                PcodeOp::IntCarry => {
                    // ((a + b) & lmask) < a
                    asm.mov_rr(Reg::Rdx, Reg::Rax);
                    asm.add_rr(Reg::Rdx, r_rhs);
                    asm.zext_in_place(Reg::Rdx, lsize);
                    asm.cmp_rr(Reg::Rdx, Reg::Rax);
                    asm.setcc_zext(Cc::B, Reg::Rax);
                }
                PcodeOp::IntSCarry if lsize == 8 => {
                    asm.add_rr(Reg::Rax, r_rhs);
                    asm.setcc_zext(Cc::O, Reg::Rax);
                }
                PcodeOp::IntSCarry if lsize == 4 => {
                    asm.add_r32_r32(Reg::Rax, r_rhs);
                    asm.setcc_zext(Cc::O, Reg::Rax);
                }
                PcodeOp::IntSCarry => {
                    // ((a ^ sum) & (b ^ sum) & sign_bit) != 0
                    asm.mov_rr(Reg::Rdx, Reg::Rax);
                    asm.add_rr(Reg::Rdx, Reg::Rcx);
                    asm.xor_rr(Reg::Rax, Reg::Rdx);
                    asm.xor_rr(Reg::Rcx, Reg::Rdx);
                    asm.and_rr(Reg::Rax, Reg::Rcx);
                    asm.mov_ri64(Reg::R8, 1u64 << (lbits - 1));
                    asm.test_rr(Reg::Rax, Reg::R8);
                    asm.setcc_zext(Cc::Ne, Reg::Rax);
                }
                PcodeOp::IntSBorrow if lsize == 8 => {
                    asm.cmp_rr(Reg::Rax, r_rhs);
                    asm.setcc_zext(Cc::O, Reg::Rax);
                }
                PcodeOp::IntSBorrow if lsize == 4 => {
                    asm.cmp_r32_r32(Reg::Rax, r_rhs);
                    asm.setcc_zext(Cc::O, Reg::Rax);
                }
                PcodeOp::IntSBorrow => {
                    // ((a ^ b) & (a ^ diff) & sign_bit) != 0
                    asm.mov_rr(Reg::Rdx, Reg::Rax);
                    asm.sub_rr(Reg::Rdx, Reg::Rcx);
                    asm.xor_rr(Reg::Rcx, Reg::Rax);
                    asm.xor_rr(Reg::Rax, Reg::Rdx);
                    asm.and_rr(Reg::Rax, Reg::Rcx);
                    asm.mov_ri64(Reg::R8, 1u64 << (lbits - 1));
                    asm.test_rr(Reg::Rax, Reg::R8);
                    asm.setcc_zext(Cc::Ne, Reg::Rax);
                }
                PcodeOp::IntLeft => {
                    let zero_lbl = asm.new_label();
                    let done_lbl = asm.new_label();
                    asm.cmp_ri(Reg::Rcx, lbits);
                    asm.jcc(Cc::Ae, zero_lbl);
                    asm.shl_cl(Reg::Rax);
                    asm.jmp(done_lbl);
                    asm.bind(zero_lbl);
                    asm.xor_r32(Reg::Rax, Reg::Rax);
                    asm.bind(done_lbl);
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                PcodeOp::IntRight => {
                    let zero_lbl = asm.new_label();
                    let done_lbl = asm.new_label();
                    asm.cmp_ri(Reg::Rcx, lbits);
                    asm.jcc(Cc::Ae, zero_lbl);
                    asm.shr_cl(Reg::Rax);
                    asm.jmp(done_lbl);
                    asm.bind(zero_lbl);
                    asm.xor_r32(Reg::Rax, Reg::Rax);
                    asm.bind(done_lbl);
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                PcodeOp::IntSRight => {
                    let clamp_lbl = asm.new_label();
                    let done_lbl = asm.new_label();
                    asm.sext_in_place(Reg::Rax, lsize);
                    asm.cmp_ri(Reg::Rcx, lbits);
                    asm.jcc(Cc::Ae, clamp_lbl);
                    asm.sar_cl(Reg::Rax);
                    asm.jmp(done_lbl);
                    asm.bind(clamp_lbl);
                    asm.sar_imm(Reg::Rax, 63);
                    asm.bind(done_lbl);
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                PcodeOp::BoolAnd => {
                    asm.test_rr(Reg::Rax, Reg::Rax);
                    asm.setcc_zext(Cc::Ne, Reg::Rax);
                    asm.test_rr(Reg::Rcx, Reg::Rcx);
                    asm.setcc_zext(Cc::Ne, Reg::Rcx);
                    asm.and_r32_r32(Reg::Rax, Reg::Rcx);
                }
                PcodeOp::BoolOr => {
                    asm.test_rr(Reg::Rax, Reg::Rax);
                    asm.setcc_zext(Cc::Ne, Reg::Rax);
                    asm.test_rr(Reg::Rcx, Reg::Rcx);
                    asm.setcc_zext(Cc::Ne, Reg::Rcx);
                    asm.or_r32_r32(Reg::Rax, Reg::Rcx);
                }
                PcodeOp::BoolXor => {
                    asm.test_rr(Reg::Rax, Reg::Rax);
                    asm.setcc_zext(Cc::Ne, Reg::Rax);
                    asm.test_rr(Reg::Rcx, Reg::Rcx);
                    asm.setcc_zext(Cc::Ne, Reg::Rcx);
                    asm.xor_r32(Reg::Rax, Reg::Rcx);
                }
                PcodeOp::Piece => {
                    let shift = u32::from(rsize) * 8;
                    if shift >= 64 {
                        asm.mov_rr(Reg::Rax, r_rhs);
                    } else {
                        asm.shl_imm(Reg::Rax, shift as u8);
                        asm.or_rr(Reg::Rax, r_rhs);
                    }
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                _ => {
                    asm.xor_r32(Reg::Rax, Reg::Rax);
                }
            }
        }
    }
}

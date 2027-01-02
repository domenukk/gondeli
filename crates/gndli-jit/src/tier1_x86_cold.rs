// SPDX-License-Identifier: MIT OR Apache-2.0
//! Relocations, inline TLB probes, fused compare lowering, and cold accounting helpers for
//! `tier1_x86` (split out to keep `tier1_x86.rs` and `tier1_cache.rs` comfortably `< 1,200` LOC).

#![cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]

use cit::emit_patchable_x86_jmp_rel32;
use gndli_sleigh::PcodeOp;

use crate::abi::{
    DEFAULT_TLB_ENTRIES, GUEST_PAGE_TAG_MASK, NativeTlbEntry, STORE_STATUS_SMC, ctx_off,
    shadow_frame_off, tlb_off,
};
use crate::error::JitError;
use crate::pcode_opt::{OptOp, OptOperand, UndoSlot, width_mask};
use crate::tier1_cache::RegValCache;
use crate::tier1_x86::{PendingChainExit, ResolvedChainExit, SMC_PENDING_OFF};
use crate::x86_asm::{Cc, Label, Reg, X64Asm};

const FAST_TLB_BYTE_MASK: i32 = ((DEFAULT_TLB_ENTRIES - 1) << 4) as i32;
const _: () = assert!(
    DEFAULT_TLB_ENTRIES.is_power_of_two()
        && ((DEFAULT_TLB_ENTRIES - 1) << 4) <= i32::MAX as usize
        && core::mem::size_of::<NativeTlbEntry>() == 16
);

/// Finalizes all pending patchable exit jumps from borrowed code/exit slices into a staging slice.
///
/// Entries in `prelink_rx` equal to `Some(usize::MAX)` target `rx_ptr` itself (self-loop); other
/// `Some(addr)` values pre-link directly to `addr`, falling back cleanly to `fallback_off` if out
/// of `rel32` reach.
pub(crate) fn finalize_tier1_relocs_slice(
    dst: &mut [u8],
    rx_ptr: *const u8,
    code: &[u8],
    pending_exits: &[PendingChainExit],
    prelink_rx: &[Option<usize>],
) -> Result<Vec<ResolvedChainExit>, JitError> {
    dst.copy_from_slice(code);
    let rx_base = rx_ptr.addr();
    let mut resolved = Vec::with_capacity(pending_exits.len());
    for (idx, exit) in pending_exits.iter().enumerate() {
        let slice = dst
            .get_mut(exit.placeholder_off..exit.placeholder_off + 8)
            .ok_or_else(|| {
                JitError::Reloc("tier1 chain placeholder exceeds slot length".to_string())
            })?;
        let site_rx = rx_base.wrapping_add(exit.placeholder_off);
        let fallback_rx = rx_base.wrapping_add(exit.fallback_off);
        let target_opt = prelink_rx
            .get(idx)
            .copied()
            .flatten()
            .map(|addr| if addr == usize::MAX { rx_base } else { addr });
        let (site, prelinked) = match target_opt {
            Some(dst_rx) => match emit_patchable_x86_jmp_rel32(slice, site_rx, dst_rx) {
                Ok(s) => (s, true),
                Err(_range) => (
                    emit_patchable_x86_jmp_rel32(slice, site_rx, fallback_rx)
                        .map_err(|err| JitError::Chain(err.to_string()))?,
                    false,
                ),
            },
            None => (
                emit_patchable_x86_jmp_rel32(slice, site_rx, fallback_rx)
                    .map_err(|err| JitError::Chain(err.to_string()))?,
                false,
            ),
        };
        resolved.push(ResolvedChainExit {
            target_pc: exit.target_pc,
            target_ctx_w0_xor: exit.target_ctx_w0_xor,
            patch_offset: exit.placeholder_off + site.patch_offset,
            kind: site.kind,
            fallback_offset: exit.fallback_off,
            prelinked,
        });
    }
    Ok(resolved)
}

pub(crate) fn emit_commit_counts(asm: &mut X64Asm, retired: u32, pinned_active: bool) {
    if retired == 0 {
        return;
    }
    if !pinned_active {
        asm.add_m64_imm(Reg::R12, ctx_off::INSNS_EXECUTED as i32, retired as i32);
    }
    asm.sub_m64_imm(Reg::R12, ctx_off::ICOUNT_BUDGET as i32, retired as i32);
}

pub(crate) fn emit_restore_undo(asm: &mut X64Asm, cache: &RegValCache, undo_slots: &[UndoSlot]) {
    for (u_idx, slot) in undo_slots.iter().enumerate().rev() {
        asm.load_u(Reg::Rax, Reg::Rsp, (u_idx as i32) * 8, 8);
        cache.store_undo_reg(asm, slot.reg_offset, slot.size, Reg::Rax);
    }
}

pub(crate) fn emit_check_store_status(asm: &mut X64Asm, fault_lbl: Label) {
    let ok_lbl = asm.new_label();
    asm.test_r32(Reg::Rax, Reg::Rax);
    asm.jcc(Cc::E, ok_lbl);
    asm.zext_in_place(Reg::Rax, 4);
    asm.cmp_ri(Reg::Rax, STORE_STATUS_SMC as i32);
    asm.jcc(Cc::Ne, fault_lbl);
    asm.store_m32_imm(Reg::Rsp, SMC_PENDING_OFF, 1);
    asm.bind(ok_lbl);
}

/// Records `inst_pc` into `ctx.next_pc` before invoking a cold memory helper (clobbers `RAX`).
#[inline]
pub(crate) fn emit_store_next_pc(asm: &mut X64Asm, inst_pc: u64) {
    asm.mov_ri64(Reg::Rax, inst_pc);
    asm.store_u(Reg::R12, ctx_off::NEXT_PC as i32, Reg::Rax, 8);
}

pub(crate) fn emit_probe_read_tlb_rsi(
    asm: &mut X64Asm,
    slow_lbl: Label,
    fast_tlb: bool,
    huge_shift: u8,
) {
    emit_probe_tlb_rsi(
        asm,
        ctx_off::TLB_READ as i32,
        shadow_frame_off::HUGE_TLB_READ as i32,
        slow_lbl,
        fast_tlb,
        huge_shift,
    );
}

pub(crate) fn emit_probe_write_tlb_rsi(
    asm: &mut X64Asm,
    slow_lbl: Label,
    fast_tlb: bool,
    huge_shift: u8,
) {
    emit_probe_tlb_rsi(
        asm,
        ctx_off::TLB_WRITE as i32,
        shadow_frame_off::HUGE_TLB_WRITE as i32,
        slow_lbl,
        fast_tlb,
        huge_shift,
    );
}

fn emit_probe_tlb_rsi(
    asm: &mut X64Asm,
    tlb_ptr_off: i32,
    huge_ptr_off: i32,
    slow_lbl: Label,
    fast_tlb: bool,
    huge_shift: u8,
) {
    let miss_target = if fast_tlb && huge_shift >= 20 {
        asm.new_label()
    } else {
        slow_lbl
    };
    asm.load_u(Reg::Rdx, Reg::R12, tlb_ptr_off, 8);
    if fast_tlb {
        asm.mov_rr(Reg::Rcx, Reg::Rsi);
        asm.shr_imm(Reg::Rcx, 8);
        asm.and_ri(Reg::Rcx, FAST_TLB_BYTE_MASK);
    } else {
        asm.test_rr(Reg::Rdx, Reg::Rdx);
        asm.jcc(Cc::E, slow_lbl);
        asm.mov_rr(Reg::Rcx, Reg::Rsi);
        asm.shr_imm(Reg::Rcx, 12);
        asm.load_u(Reg::R8, Reg::R12, ctx_off::TLB_MASK as i32, 8);
        asm.and_rr(Reg::Rcx, Reg::R8);
        asm.shl_imm(Reg::Rcx, 4);
    }
    asm.add_rr(Reg::Rdx, Reg::Rcx);
    asm.mov_rr(Reg::R8, Reg::Rsi);
    asm.and_ri(Reg::R8, GUEST_PAGE_TAG_MASK as i32);
    asm.cmp_m64_r(Reg::Rdx, tlb_off::TAG as i32, Reg::R8);
    asm.jcc(Cc::Ne, miss_target);
    asm.load_u(Reg::Rdx, Reg::Rdx, tlb_off::ADDEND as i32, 8);
    asm.add_rr(Reg::Rdx, Reg::Rsi);
    if fast_tlb && huge_shift >= 20 {
        let hit_lbl = asm.new_label();
        asm.jmp(hit_lbl);
        asm.bind(miss_target);
        crate::pinned_abi::emit_x86_probe_huge_tlb_rsi(asm, huge_ptr_off, huge_shift, slow_lbl);
        asm.bind(hit_lbl);
    }
}

#[inline]
pub(crate) const fn sign_extend_u64(val: u64, size: u8) -> i64 {
    let bits = (size as u32) * 8;
    if bits >= 64 {
        val as i64
    } else {
        let shift = 64 - bits;
        ((val << shift) as i64) >> shift
    }
}

/// Returns `true` if `Unique[off..off+sz)` is never read by any op in `rest`.
pub(crate) fn unique_dead_after(rest: &[OptOp], off: u32, sz: u8) -> bool {
    if rest.is_empty() {
        return true;
    }
    let end = off.saturating_add(u32::from(sz));
    let reads = |op: OptOperand| -> bool {
        matches!(op, OptOperand::Unique { offset, size }
            if offset < end && off < offset.saturating_add(u32::from(size)))
    };
    for &op in rest {
        let hit = match op {
            OptOp::Alu { lhs, rhs, .. } => reads(lhs) || rhs.is_some_and(reads),
            OptOp::SubPiece { src, .. } => reads(src),
            OptOp::UMulHi { lhs, rhs, .. } | OptOp::DivRem { lhs, rhs, .. } => {
                reads(lhs) || reads(rhs)
            }
            OptOp::LoadRam { addr, .. }
            | OptOp::LoadRamPair { addr, .. }
            | OptOp::LoadSpace { addr, .. }
            | OptOp::ZeroCacheLine { addr }
            | OptOp::BranchInd { target: addr } => reads(addr),
            OptOp::StoreRam { addr, val } | OptOp::StoreSpace { addr, val, .. } => {
                reads(addr) || reads(val)
            }
            OptOp::StoreRamPair { addr, lo, hi } => reads(addr) || reads(lo) || reads(hi),
            OptOp::StoreRamQuad { addr, words } => reads(addr) || words.iter().copied().any(reads),
            OptOp::StoreRamSpan {
                addr,
                src_unique,
                byte_len,
            } => {
                reads(addr)
                    || (src_unique < end && off < src_unique.saturating_add(u32::from(byte_len)))
            }
            OptOp::UDiv128 { lo, hi, div, .. } | OptOp::SDiv128 { lo, hi, div, .. } => {
                reads(lo) || reads(hi) || reads(div)
            }
            OptOp::CBranch { cond, .. } | OptOp::BailIfNonZero { cond } => reads(cond),
            OptOp::ArmBranchInd { target, tmode, .. } => reads(target) || reads(tmode),
            OptOp::CsrAccess { val, .. } | OptOp::FastSysreg { val, .. } => val.is_some_and(reads),
            OptOp::Branch { .. }
            | OptOp::CallOtherInline { .. }
            | OptOp::Float { .. }
            | OptOp::FloatExt { .. }
            | OptOp::VecFloat { .. }
            | OptOp::RvvOp { .. }
            | OptOp::AvxGather { .. }
            | OptOp::VecInt { .. }
            | OptOp::VecMem { .. } => false,
        };
        if hit {
            return false;
        }
    }
    true
}

/// Emits a fused flag-setting compare/`BoolNegate` for an immediately following `CBranch`,
/// returning the `Cc` to branch on when supported.
pub(crate) fn try_emit_fused_cmp_cc(
    asm: &mut X64Asm,
    cache: &mut RegValCache,
    op: PcodeOp,
    lhs: OptOperand,
    rhs: Option<OptOperand>,
) -> Option<Cc> {
    if op == PcodeOp::BoolNegate {
        let r = if let Some(cached) = cache.lookup_exact_reg(lhs) {
            cached
        } else {
            cache.load(asm, Reg::Rax, lhs);
            Reg::Rax
        };
        asm.test_rr(r, r);
        return Some(Cc::E);
    }
    let rhs_op = rhs?;
    match op {
        PcodeOp::IntEqual | PcodeOp::IntNotEqual | PcodeOp::IntLess | PcodeOp::IntLessEqual => {
            let cc = match op {
                PcodeOp::IntEqual => Cc::E,
                PcodeOp::IntNotEqual => Cc::Ne,
                PcodeOp::IntLess => Cc::B,
                _ => Cc::Be,
            };
            if let OptOperand::Const { value, size } = rhs_op {
                let k = value & width_mask(size);
                if let Ok(imm) = i32::try_from(k as i64) {
                    let r = if let Some(cached) = cache.lookup_exact_reg(lhs) {
                        cached
                    } else {
                        cache.load(asm, Reg::Rax, lhs);
                        Reg::Rax
                    };
                    if imm == 0 && matches!(op, PcodeOp::IntEqual | PcodeOp::IntNotEqual) {
                        asm.test_rr(r, r);
                    } else {
                        asm.cmp_ri(r, imm);
                    }
                    return Some(cc);
                }
            }
            let (rl, rr) = load_cmp_pair(asm, cache, lhs, rhs_op);
            asm.cmp_rr(rl, rr);
            Some(cc)
        }
        PcodeOp::IntSLess | PcodeOp::IntSLessEqual => {
            let cc = if op == PcodeOp::IntSLess {
                Cc::L
            } else {
                Cc::Le
            };
            let lsize = lhs.size();
            let rsize = rhs_op.size();
            if let OptOperand::Const { value, size } = rhs_op {
                let k_sext = sign_extend_u64(value, size);
                if op == PcodeOp::IntSLess && k_sext == 0 && matches!(lsize, 4 | 8) {
                    let r = if let Some(cached) = cache.lookup_exact_reg(lhs) {
                        cached
                    } else {
                        cache.load(asm, Reg::Rax, lhs);
                        Reg::Rax
                    };
                    if lsize == 8 {
                        asm.test_rr(r, r);
                    } else {
                        asm.test_r32(r, r);
                    }
                    return Some(Cc::L);
                }
                if let Ok(imm) = i32::try_from(k_sext) {
                    if lsize == 8 {
                        let r = if let Some(cached) = cache.lookup_exact_reg(lhs) {
                            cached
                        } else {
                            cache.load(asm, Reg::Rax, lhs);
                            Reg::Rax
                        };
                        asm.cmp_ri(r, imm);
                    } else {
                        cache.load(asm, Reg::Rax, lhs);
                        asm.sext_in_place(Reg::Rax, lsize);
                        asm.cmp_ri(Reg::Rax, imm);
                    }
                    return Some(cc);
                }
            }
            if lsize == 8 && rsize == 8 {
                let (rl, rr) = load_cmp_pair(asm, cache, lhs, rhs_op);
                asm.cmp_rr(rl, rr);
            } else {
                cache.load(asm, Reg::Rax, lhs);
                asm.sext_in_place(Reg::Rax, lsize);
                cache.load(asm, Reg::Rcx, rhs_op);
                asm.sext_in_place(Reg::Rcx, rsize);
                asm.cmp_rr(Reg::Rax, Reg::Rcx);
            }
            Some(cc)
        }
        _ => None,
    }
}

fn load_cmp_pair(
    asm: &mut X64Asm,
    cache: &mut RegValCache,
    lhs: OptOperand,
    rhs: OptOperand,
) -> (Reg, Reg) {
    if let Some(rl) = cache.lookup_exact_reg(lhs) {
        let rr = if let Some(r) = cache.lookup_exact_reg(rhs) {
            r
        } else {
            // Avoid mutating cache slots so `rl` cannot be evicted before `cmp`.
            cache.load_no_insert(asm, Reg::Rcx, rhs);
            Reg::Rcx
        };
        (rl, rr)
    } else {
        cache.load(asm, Reg::Rax, lhs);
        let rr = if let Some(r) = cache.lookup_exact_reg(rhs) {
            r
        } else {
            cache.load(asm, Reg::Rcx, rhs);
            Reg::Rcx
        };
        (Reg::Rax, rr)
    }
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Direct-mapped 256-entry (`4 KiB`) linear-memory software TLB for Wasm-in-Wasm JIT modules.

#![cfg(feature = "cit-runtime")]

use cit::wasm::{BlockType, Instruction, mem_arg_unaligned};

use crate::pcode_opt::{OptDest, OptOperand, width_mask};

use super::emit::{
    EmitState, LOC_ADDR, LOC_CTX_BASE, LOC_SMC, LOC_STATUS, LOC_TLB_BASE, LOC_TLB_SLOT, LOC_TMP_A,
    LOC_TMP_B, LOC_UNIQ_BASE, LOC_VAL, MemSlowCtx,
};
use super::wasm_ctx_off;

/// Number of slots in the direct-mapped Wasm inline software TLB (`256`, power of two).
pub const WASM_TLB_ENTRIES: usize = 256;

/// Bitmask mapping a guest virtual page number (`addr >> 12`) to a slot index (`255`).
pub const WASM_TLB_MASK: u64 = 255;

/// Byte size of a single [`WasmTlbEntry`] (`16` bytes).
pub const WASM_TLB_ENTRY_SIZE: usize = 16;

/// Total byte size of the full `[WasmTlbEntry; 256]` table (`4096` bytes).
pub const WASM_TLB_BYTES: usize = 4096;

/// Permission bit allowing inline TLB-accelerated guest reads.
pub const WASM_TLB_PERM_READ: u32 = 1 << 0;

/// Permission bit allowing inline TLB-accelerated guest writes.
pub const WASM_TLB_PERM_WRITE: u32 = 1 << 1;

const MAX_VALID_VPN: u64 = u64::MAX >> 12;
const PAGE_SIZE: u32 = 4096;
const PAGE_OFFSET_MASK: i32 = 0xfff;
const TAG_VPN_OFF: u64 = 0;
const HOST_DELTA_OFF: u64 = 8;
const PERM_FLAGS_OFF: u64 = 12;

/// One direct-mapped `4 KiB` guest page slot stored in shared Wasm linear memory.
///
/// The host packs `[WasmTlbEntry; 256]` at `wasm_ctx_off::TLB_BASE` (or passes `0` to disable the
/// inline TLB). Valid entries encode `tag_vpn = (vpn << 1) | 1` so an all-zero slot is always a
/// miss even for guest VPN `0`.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WasmTlbEntry {
    /// Encoded valid tag `(vpn << 1) | 1`, or `0` when invalid.
    pub tag_vpn: u64,
    /// Wrapping offset `host_page_base.wrapping_sub((vpn << 12) as u32)` added to `addr as u32`.
    pub host_delta: u32,
    /// Permission bitmask combining [`WASM_TLB_PERM_READ`] and [`WASM_TLB_PERM_WRITE`].
    pub perm_flags: u32,
}

impl WasmTlbEntry {
    /// All-zero sentinel representing an empty/invalid TLB slot.
    pub const INVALID: Self = Self {
        tag_vpn: 0,
        host_delta: 0,
        perm_flags: 0,
    };

    /// Encodes a guest virtual page number into a valid `tag_vpn`, returning `0` if `vpn` exceeds
    /// the 52-bit range `u64::MAX >> 12`.
    #[inline]
    #[must_use]
    pub const fn make_tag(vpn: u64) -> u64 {
        if vpn > MAX_VALID_VPN {
            0
        } else {
            (vpn << 1) | 1
        }
    }

    /// Returns the direct-mapped slot index (`0..256`) for `vpn`.
    #[inline]
    #[must_use]
    pub const fn slot_index(vpn: u64) -> usize {
        (vpn & WASM_TLB_MASK) as usize
    }

    /// Builds a `perm_flags` bitmask from `readable` and `writable` booleans.
    #[inline]
    #[must_use]
    pub const fn perm_flags_from_rw(readable: bool, writable: bool) -> u32 {
        let r = if readable { WASM_TLB_PERM_READ } else { 0 };
        let w = if writable { WASM_TLB_PERM_WRITE } else { 0 };
        r | w
    }

    /// Constructs a TLB entry mapping guest page `vpn` to linear-memory address `host_page_base`.
    ///
    /// Returns [`Self::INVALID`] when `vpn > u64::MAX >> 12`, when `host_page_base + 4096`
    /// overflows `u32`, or when neither [`WASM_TLB_PERM_READ`] nor [`WASM_TLB_PERM_WRITE`] is set.
    #[inline]
    #[must_use]
    pub const fn from_page(vpn: u64, host_page_base: u32, perm_flags: u32) -> Self {
        let perms = perm_flags & (WASM_TLB_PERM_READ | WASM_TLB_PERM_WRITE);
        if vpn > MAX_VALID_VPN || host_page_base.checked_add(PAGE_SIZE).is_none() || perms == 0 {
            return Self::INVALID;
        }
        Self {
            tag_vpn: Self::make_tag(vpn),
            host_delta: host_page_base.wrapping_sub((vpn << 12) as u32),
            perm_flags: perms,
        }
    }
}

/// Loads `LOC_TLB_BASE = i32.load(ctx_base + TLB_BASE)` once at function entry.
pub(super) fn emit_load_tlb_base(state: &mut EmitState<'_>) {
    state.insn(&Instruction::LocalGet(LOC_CTX_BASE));
    state.insn(&Instruction::I32Load(mem_arg_unaligned(
        wasm_ctx_off::TLB_BASE,
    )));
    state.insn(&Instruction::LocalSet(LOC_TLB_BASE));
}

fn emit_load_addr(state: &mut EmitState<'_>, addr: OptOperand, addr_mask: u64) {
    state.emit_load_operand(addr);
    let already_masked = (width_mask(addr.size()) & !addr_mask) == 0;
    if state.enable_tlb && addr_mask != u64::MAX && !already_masked {
        state.insns(&[Instruction::I64Const(addr_mask as i64), Instruction::I64And]);
    }
    state.insn(&Instruction::LocalSet(LOC_ADDR));
}

fn emit_load_ram_slow(state: &mut EmitState<'_>, ctx: MemSlowCtx<'_>) {
    let f_load = state.helpers.mem_load;
    let sz = i32::from(ctx.size);
    state.insns(&[
        Instruction::LocalGet(LOC_CTX_BASE),
        Instruction::I64Const(ctx.inst_pc as i64),
        Instruction::I64Store(mem_arg_unaligned(wasm_ctx_off::NEXT_PC)),
        Instruction::LocalGet(LOC_CTX_BASE),
        Instruction::LocalGet(LOC_ADDR),
        Instruction::I32Const(sz),
        Instruction::Call(f_load),
        Instruction::LocalSet(LOC_TMP_A),
        Instruction::LocalGet(LOC_CTX_BASE),
        Instruction::I32Load(mem_arg_unaligned(wasm_ctx_off::EXIT_REASON)),
        Instruction::LocalTee(LOC_STATUS),
    ]);
    state.push_if(BlockType::Empty);
    state.emit_restore_undo(ctx.undo_slots);
    state.emit_return_exit_status(ctx.inst_pc, ctx.entry_ctx_w0, ctx.retired_before);
    state.pop_end();
}

fn emit_store_ram_slow(state: &mut EmitState<'_>, ctx: MemSlowCtx<'_>) {
    let f_store = state.helpers.mem_store;
    state.insns(&[
        Instruction::LocalGet(LOC_CTX_BASE),
        Instruction::I64Const(ctx.inst_pc as i64),
        Instruction::I64Store(mem_arg_unaligned(wasm_ctx_off::NEXT_PC)),
        Instruction::LocalGet(LOC_CTX_BASE),
        Instruction::LocalGet(LOC_ADDR),
        Instruction::LocalGet(LOC_VAL),
        Instruction::I32Const(i32::from(ctx.size)),
        Instruction::Call(f_store),
        Instruction::LocalTee(LOC_STATUS),
        Instruction::I32Const(1),
        Instruction::I32Eq,
    ]);
    state.push_if(BlockType::Empty);
    state.insns(&[Instruction::I32Const(1), Instruction::LocalSet(LOC_SMC)]);
    state.pop_end();

    state.insns(&[
        Instruction::LocalGet(LOC_STATUS),
        Instruction::I32Const(2),
        Instruction::I32GeU,
    ]);
    state.push_if(BlockType::Empty);
    state.emit_restore_undo(ctx.undo_slots);
    state.insns(&[
        Instruction::LocalGet(LOC_CTX_BASE),
        Instruction::I32Load(mem_arg_unaligned(wasm_ctx_off::EXIT_REASON)),
        Instruction::LocalSet(LOC_STATUS),
    ]);
    state.emit_return_exit_status(ctx.inst_pc, ctx.entry_ctx_w0, ctx.retired_before);
    state.pop_end();
}

/// Emits a complete `OptOp::LoadRam` (`ctx.size` load bytes, stored into `dst`).
pub(super) fn emit_load_ram_op(
    state: &mut EmitState<'_>,
    dst: OptDest,
    addr: OptOperand,
    addr_mask: u64,
    ctx: MemSlowCtx<'_>,
) {
    let size = ctx.size;
    emit_load_addr(state, addr, addr_mask);
    if state.enable_tlb && matches!(size, 1 | 2 | 4 | 8) {
        emit_load_ram_tlb(state, size, |s| emit_load_ram_slow(s, ctx));
    } else {
        emit_load_ram_slow(state, ctx);
    }
    state.insn(&Instruction::LocalGet(LOC_TMP_A));
    if !matches!(size, 1 | 2 | 4 | 8) {
        state.emit_mask(size);
    }
    state.emit_store_dest(dst);
}

/// Emits a complete `OptOp::LoadRamPair`.
pub(super) fn emit_load_ram_pair_op(
    state: &mut EmitState<'_>,
    dst_lo: OptDest,
    dst_hi: OptDest,
    addr: OptOperand,
    addr_mask: u64,
    ctx: MemSlowCtx<'_>,
) {
    emit_load_addr(state, addr, addr_mask);
    if state.enable_tlb {
        emit_load_ram_pair_tlb(state, |s| {
            s.emit_restore_undo(ctx.undo_slots);
            s.emit_bailout_return(ctx.inst_pc, ctx.entry_ctx_w0, ctx.retired_before);
        });
    } else {
        state.emit_restore_undo(ctx.undo_slots);
        state.emit_bailout_return(ctx.inst_pc, ctx.entry_ctx_w0, ctx.retired_before);
    }
    state.insn(&Instruction::LocalGet(LOC_TMP_A));
    state.emit_store_dest(dst_lo);
    state.insn(&Instruction::LocalGet(LOC_TMP_B));
    state.emit_store_dest(dst_hi);
}

/// Emits a complete `OptOp::StoreRam`.
pub(super) fn emit_store_ram_op(
    state: &mut EmitState<'_>,
    addr: OptOperand,
    val: OptOperand,
    addr_mask: u64,
    ctx: MemSlowCtx<'_>,
) {
    let size = ctx.size;
    emit_load_addr(state, addr, addr_mask);
    state.emit_load_operand(val);
    state.insn(&Instruction::LocalSet(LOC_VAL));
    if state.enable_tlb && matches!(size, 1 | 2 | 4 | 8) {
        emit_store_ram_tlb(state, size, |s| emit_store_ram_slow(s, ctx));
    } else {
        emit_store_ram_slow(state, ctx);
    }
}

/// Emits a complete `OptOp::StoreRamPair`.
pub(super) fn emit_store_ram_pair_op(
    state: &mut EmitState<'_>,
    addr: OptOperand,
    lo: OptOperand,
    hi: OptOperand,
    addr_mask: u64,
    ctx: MemSlowCtx<'_>,
) {
    emit_load_addr(state, addr, addr_mask);
    state.emit_load_operand(lo);
    state.insn(&Instruction::LocalSet(LOC_VAL));
    state.emit_load_operand(hi);
    state.insn(&Instruction::LocalSet(LOC_TMP_B));
    if state.enable_tlb {
        emit_store_ram_pair_tlb(state, |s| {
            s.emit_restore_undo(ctx.undo_slots);
            s.emit_bailout_return(ctx.inst_pc, ctx.entry_ctx_w0, ctx.retired_before);
        });
    } else {
        state.emit_restore_undo(ctx.undo_slots);
        state.emit_bailout_return(ctx.inst_pc, ctx.entry_ctx_w0, ctx.retired_before);
    }
}

/// Emits a complete `OptOp::StoreRamSpan` (up to `128` bytes; cross-page/miss/fault bails cleanly).
pub(super) fn emit_store_ram_span_op(
    state: &mut EmitState<'_>,
    addr: OptOperand,
    src_unique: u32,
    byte_len: u8,
    addr_mask: u64,
    ctx: MemSlowCtx<'_>,
) {
    emit_load_addr(state, addr, addr_mask);
    if state.enable_tlb && (1..=128).contains(&byte_len) {
        emit_store_ram_span_tlb(state, src_unique, byte_len, |s| {
            s.emit_restore_undo(ctx.undo_slots);
            s.emit_bailout_return(ctx.inst_pc, ctx.entry_ctx_w0, ctx.retired_before);
        });
    } else {
        state.emit_restore_undo(ctx.undo_slots);
        state.emit_bailout_return(ctx.inst_pc, ctx.entry_ctx_w0, ctx.retired_before);
    }
}

/// Emits an inline TLB-accelerated `size`-byte (`1 | 2 | 4 | 8`) load from `LOC_ADDR`, storing
/// the loaded value into `LOC_TMP_A` on hit or invoking `emit_slow` on miss.
pub(super) fn emit_load_ram_tlb<F>(state: &mut EmitState<'_>, size: u8, emit_slow: F)
where
    F: FnOnce(&mut EmitState<'_>),
{
    emit_tlb_guard_and_hit(
        state,
        size,
        WASM_TLB_PERM_READ,
        |s| {
            emit_effective_addr(s);
            let arg = mem_arg_unaligned(0);
            match size {
                1 => s.insn(&Instruction::I64Load8U(arg)),
                2 => s.insn(&Instruction::I64Load16U(arg)),
                4 => s.insn(&Instruction::I64Load32U(arg)),
                _ => s.insn(&Instruction::I64Load(arg)),
            }
            s.insn(&Instruction::LocalSet(LOC_TMP_A));
        },
        emit_slow,
    );
}

/// Emits an inline TLB-accelerated `size`-byte (`1 | 2 | 4 | 8`) store of `LOC_VAL` to
/// `LOC_ADDR`, invoking `emit_slow` on miss (including read-only or code-cache pages).
pub(super) fn emit_store_ram_tlb<F>(state: &mut EmitState<'_>, size: u8, emit_slow: F)
where
    F: FnOnce(&mut EmitState<'_>),
{
    emit_tlb_guard_and_hit(
        state,
        size,
        WASM_TLB_PERM_WRITE,
        |s| {
            emit_effective_addr(s);
            s.insn(&Instruction::LocalGet(LOC_VAL));
            let arg = mem_arg_unaligned(0);
            match size {
                1 => s.insn(&Instruction::I64Store8(arg)),
                2 => s.insn(&Instruction::I64Store16(arg)),
                4 => s.insn(&Instruction::I64Store32(arg)),
                _ => s.insn(&Instruction::I64Store(arg)),
            }
        },
        emit_slow,
    );
}

/// Emits an inline TLB-accelerated 16-byte load from `LOC_ADDR` into `(LOC_TMP_A, LOC_TMP_B)`,
/// invoking `emit_miss` on any TLB miss or cross-page access.
pub(super) fn emit_load_ram_pair_tlb<F>(state: &mut EmitState<'_>, emit_miss: F)
where
    F: FnOnce(&mut EmitState<'_>),
{
    emit_tlb_guard_and_hit(
        state,
        16,
        WASM_TLB_PERM_READ,
        |s| {
            emit_effective_addr(s);
            s.insn(&Instruction::LocalTee(LOC_TLB_SLOT));
            s.insn(&Instruction::I64Load(mem_arg_unaligned(0)));
            s.insn(&Instruction::LocalSet(LOC_TMP_A));
            s.insn(&Instruction::LocalGet(LOC_TLB_SLOT));
            s.insn(&Instruction::I64Load(mem_arg_unaligned(8)));
            s.insn(&Instruction::LocalSet(LOC_TMP_B));
        },
        emit_miss,
    );
}

/// Emits an inline TLB-accelerated 16-byte store of `(LOC_VAL, LOC_TMP_B)` to `LOC_ADDR`,
/// invoking `emit_miss` on any TLB miss, cross-page, read-only, or code-cache access.
pub(super) fn emit_store_ram_pair_tlb<F>(state: &mut EmitState<'_>, emit_miss: F)
where
    F: FnOnce(&mut EmitState<'_>),
{
    emit_tlb_guard_and_hit(
        state,
        16,
        WASM_TLB_PERM_WRITE,
        |s| {
            emit_effective_addr(s);
            s.insn(&Instruction::LocalTee(LOC_TLB_SLOT));
            s.insn(&Instruction::LocalGet(LOC_VAL));
            s.insn(&Instruction::I64Store(mem_arg_unaligned(0)));
            s.insn(&Instruction::LocalGet(LOC_TLB_SLOT));
            s.insn(&Instruction::LocalGet(LOC_TMP_B));
            s.insn(&Instruction::I64Store(mem_arg_unaligned(8)));
        },
        emit_miss,
    );
}

/// Emits an inline TLB-accelerated contiguous `byte_len`-byte store from `LOC_UNIQ_BASE +
/// src_unique` to `LOC_ADDR`, invoking `emit_miss` on any TLB miss, cross-page, read-only, or
/// code-cache access (used for ARM `push`/`stmdb`/`vpush` spans).
pub(super) fn emit_store_ram_span_tlb<F>(
    state: &mut EmitState<'_>,
    src_unique: u32,
    byte_len: u8,
    emit_miss: F,
) where
    F: FnOnce(&mut EmitState<'_>),
{
    emit_tlb_guard_and_hit(
        state,
        byte_len,
        WASM_TLB_PERM_WRITE,
        |s| {
            emit_effective_addr(s);
            s.insn(&Instruction::LocalSet(LOC_TLB_SLOT));
            let mut off = 0u64;
            let total = u64::from(byte_len);
            let src_base = u64::from(src_unique);
            while off + 8 <= total {
                s.insn(&Instruction::LocalGet(LOC_TLB_SLOT));
                s.insn(&Instruction::LocalGet(LOC_UNIQ_BASE));
                s.insn(&Instruction::I64Load(mem_arg_unaligned(src_base + off)));
                s.insn(&Instruction::I64Store(mem_arg_unaligned(off)));
                off += 8;
            }
            if off + 4 <= total {
                s.insn(&Instruction::LocalGet(LOC_TLB_SLOT));
                s.insn(&Instruction::LocalGet(LOC_UNIQ_BASE));
                s.insn(&Instruction::I32Load(mem_arg_unaligned(src_base + off)));
                s.insn(&Instruction::I32Store(mem_arg_unaligned(off)));
                off += 4;
            }
            if off + 2 <= total {
                s.insn(&Instruction::LocalGet(LOC_TLB_SLOT));
                s.insn(&Instruction::LocalGet(LOC_UNIQ_BASE));
                s.insn(&Instruction::I32Load16U(mem_arg_unaligned(src_base + off)));
                s.insn(&Instruction::I32Store16(mem_arg_unaligned(off)));
                off += 2;
            }
            if off < total {
                s.insn(&Instruction::LocalGet(LOC_TLB_SLOT));
                s.insn(&Instruction::LocalGet(LOC_UNIQ_BASE));
                s.insn(&Instruction::I32Load8U(mem_arg_unaligned(src_base + off)));
                s.insn(&Instruction::I32Store8(mem_arg_unaligned(off)));
            }
        },
        emit_miss,
    );
}

fn emit_effective_addr(state: &mut EmitState<'_>) {
    state.insn(&Instruction::LocalGet(LOC_TLB_SLOT));
    state.insn(&Instruction::I32Load(mem_arg_unaligned(HOST_DELTA_OFF)));
    state.insn(&Instruction::LocalGet(LOC_STATUS));
    state.insn(&Instruction::I32Add);
}

fn emit_tlb_guard_and_hit<H, M>(
    state: &mut EmitState<'_>,
    size: u8,
    required_perm: u32,
    emit_hit: H,
    emit_slow: M,
) where
    H: FnOnce(&mut EmitState<'_>),
    M: FnOnce(&mut EmitState<'_>),
{
    state.push_block(BlockType::Empty); // $done (depth 1 from inside $miss)
    state.push_block(BlockType::Empty); // $miss (depth 0 from inside $miss)

    // Bypass when TLB_BASE == 0 (skipped for internal WasmJitExec where TLB is always live).
    if !state.assume_tlb_non_null {
        state.insn(&Instruction::LocalGet(LOC_TLB_BASE));
        state.insn(&Instruction::I32Eqz);
        state.insn(&Instruction::BrIf(0));
    }

    // Wrap low 32 bits of `LOC_ADDR` once into `LOC_STATUS` for cross-page check, slot index,
    // 32-bit tag check, and effective host address addition.
    state.insn(&Instruction::LocalGet(LOC_ADDR));
    state.insn(&Instruction::I32WrapI64);
    state.insn(&Instruction::LocalSet(LOC_STATUS));

    // Reject cross-page accesses without overflow: miss when (addr & 0xfff) >_u (4096 - size).
    if size > 1 {
        let max_off = (PAGE_SIZE - u32::from(size)) as i32;
        state.insn(&Instruction::LocalGet(LOC_STATUS));
        state.insn(&Instruction::I32Const(PAGE_OFFSET_MASK));
        state.insn(&Instruction::I32And);
        state.insn(&Instruction::I32Const(max_off));
        state.insn(&Instruction::I32GtU);
        state.insn(&Instruction::BrIf(0));
    }

    // slot = tlb_base + (((addr >> 8) & 0xff0) as i32) == tlb_base + (((vpn & 255) as i32) << 4).
    const SLOT_BYTE_MASK: i32 = (WASM_TLB_MASK as i32) << 4;
    state.insn(&Instruction::LocalGet(LOC_STATUS));
    state.insn(&Instruction::I32Const(8));
    state.insn(&Instruction::I32ShrU);
    state.insn(&Instruction::I32Const(SLOT_BYTE_MASK));
    state.insn(&Instruction::I32And);
    state.insn(&Instruction::LocalGet(LOC_TLB_BASE));
    state.insn(&Instruction::I32Add);
    state.insn(&Instruction::LocalTee(LOC_TLB_SLOT));

    // tag_vpn == (vpn << 1) | 1. On 32-bit guests inside `WasmJitExec`, all valid VPNs are
    // 20-bit (`<= 0xf_ffff`), so `tag_vpn` fits in `i32` as `(addr32 >>_u 11) | 1`.
    if state.is_32bit_guest && state.assume_tlb_non_null {
        state.insn(&Instruction::I32Load(mem_arg_unaligned(TAG_VPN_OFF)));
        state.insn(&Instruction::LocalGet(LOC_STATUS));
        state.insn(&Instruction::I32Const(11));
        state.insn(&Instruction::I32ShrU);
        state.insn(&Instruction::I32Const(1));
        state.insn(&Instruction::I32Or);
        state.insn(&Instruction::I32Ne);
        state.insn(&Instruction::BrIf(0));
    } else {
        state.insn(&Instruction::I64Load(mem_arg_unaligned(TAG_VPN_OFF)));
        state.insn(&Instruction::LocalGet(LOC_ADDR));
        state.insn(&Instruction::I64Const(12));
        state.insn(&Instruction::I64ShrU);
        state.insn(&Instruction::I64Const(1));
        state.insn(&Instruction::I64Shl);
        state.insn(&Instruction::I64Const(1));
        state.insn(&Instruction::I64Or);
        state.insn(&Instruction::I64Ne);
        state.insn(&Instruction::BrIf(0));
    }

    // (perm_flags & required_perm) != 0.
    state.insn(&Instruction::LocalGet(LOC_TLB_SLOT));
    state.insn(&Instruction::I32Load(mem_arg_unaligned(PERM_FLAGS_OFF)));
    state.insn(&Instruction::I32Const(required_perm as i32));
    state.insn(&Instruction::I32And);
    state.insn(&Instruction::I32Eqz);
    state.insn(&Instruction::BrIf(0));

    // Fast-path hit.
    emit_hit(state);
    state.insn(&Instruction::Br(1));

    state.pop_end(); // end $miss
    emit_slow(state);
    state.pop_end(); // end $done
}

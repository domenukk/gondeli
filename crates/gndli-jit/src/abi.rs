//! C-ABI structures, exit codes, helper dispatch table, native TLB entries, and statistics
//! shared between the Rust runtime and JIT-compiled blocks.

use core::ffi::c_void;
use core::mem::offset_of;

use gndli_sleigh::ContextState;

/// Sentinel `tag` indicating an empty/invalid [`NativeTlbEntry`].
///
/// Because valid page tags have their low 12 bits cleared (`addr & !0xFFF`), `u64::MAX` can never
/// collide with any guest virtual page (including the highest page `0xFFFF_FFFF_FFFF_F000`).
pub const TLB_INVALID_TAG: u64 = u64::MAX;

/// Guest SoftMMU page size in bytes (`4 KiB`).
pub const GUEST_PAGE_SIZE: u64 = 4_096;

/// Mask of the guest page offset bits (`0xFFF`).
pub const GUEST_PAGE_OFFSET_MASK: u64 = GUEST_PAGE_SIZE - 1;

/// Mask selecting the guest page-aligned base address (`!0xFFF`).
pub const GUEST_PAGE_TAG_MASK: u64 = !GUEST_PAGE_OFFSET_MASK;

/// Default number of entries in each split (read / write / read+write) native inline TLB bank
/// (power of two). With up to 2 active `MmuMode` banks (`2 * 3 * 512 * 16 B = 48 KiB`), the
/// entire partitioned TLB stays strictly within `48 KiB` (L1d-friendly) while covering 2 MiB per
/// mode for pointer-chasing workloads.
pub const DEFAULT_TLB_ENTRIES: usize = 512;

/// Intercept-mask bit disabling inline JIT lowering/elision of side-effect-free `CALLOTHER`
/// barriers, hints, and `DC_ZVA`.
///
/// Callers that install a custom `UserOpHandler` directly via `Emulator::set_user_op_handler`
/// (beyond `DefaultUserOpHandler` and `gndli_system`'s `SysUserOpHandler`) MUST set
/// `INTERCEPT_CALLOTHER` via `JitEngine::set_intercept_mask` so custom userop callbacks are never
/// bypassed, and call `JitEngine::bump_callother_epoch` when replacing a handler so cached block
/// keys stay isolated. Clearing `INTERCEPT_CALLOTHER` restores inline lowering for newly compiled
/// blocks without flushing the code cache.
pub const INTERCEPT_CALLOTHER: u16 = 1 << 0;

/// Number of entries in the direct-mapped `BitExact` shadow-page inline TLB (power of two).
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) const SHADOW_TLB_ENTRIES: usize = 256;

/// General byte-exact inline `BitExact` block-key discriminant (distinct from `ShadowTagMode` `0..=3`).
pub const SHADOW_MODE_BITEXACT_INLINE: u8 = 0x81;
/// 4-byte-uniform inline `BitExact` block-key discriminant (each 4-byte chunk is all-clean or all-tainted).
pub const SHADOW_MODE_BITEXACT_UNIFORM4: u8 = 0x82;
/// 8-byte-uniform inline `BitExact` block-key discriminant (each 8-byte chunk is all-clean or all-tainted).
pub const SHADOW_MODE_BITEXACT_UNIFORM8: u8 = 0x83;
/// Entry-constant-specialized inline `BitExact` block-key discriminant (guards entry `reg_shadow_bits`
/// for fixed-point invariant pinned buckets and eliminates their shadow SSA `Variable`s).
pub const SHADOW_MODE_BITEXACT_SPECIALIZED: u8 = 0x84;

/// Return code from [`JitHelpers::mem_store`] / [`JitHelpers::space_store`] indicating success
/// with no self-modifying-code event.
pub const STORE_STATUS_OK: u32 = 0;

/// Return code from [`JitHelpers::mem_store`] / [`JitHelpers::space_store`] indicating the store
/// succeeded and modified cached code (`IN_CODE_CACHE`).
///
/// The JIT must finish the current guest instruction (do **not** roll back) and exit at the
/// instruction boundary with [`JitExitReason::Smc`].
pub const STORE_STATUS_SMC: u32 = 1;

/// Return code from [`JitHelpers::mem_store`] / [`JitHelpers::space_store`] indicating a fault,
/// watchpoint, or caught panic.
///
/// The JIT must roll back any architectural register writes performed by the current guest
/// instruction and exit immediately with `ctx.exit_reason`.
pub const STORE_STATUS_ABORT: u32 = 2;

/// Reason a JIT-compiled basic block returned control to the Rust dispatcher.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum JitExitReason {
    /// Normal block completion; continue executing at `JitContext::next_pc`.
    NextBlock = 0,
    /// Instruction budget (`icount_budget`) reached zero or was smaller than the next block.
    BudgetExhausted = 1,
    /// Instruction requires Tier-0 oracle fallback (rare op, division fault, or unsupported width).
    BailoutToInterp = 2,
    /// Guest memory fault, unmapped access, permission violation, or watchpoint.
    Fault = 3,
    /// Guest requested halt.
    Halt = 4,
    /// Guest executed a supervisor/syscall transition.
    Syscall = 5,
    /// Breakpoint or watchpoint hook fired.
    Breakpoint = 6,
    /// Guest store modified bytes inside a compiled code page; cache must be invalidated.
    Smc = 7,
    /// A Rust runtime helper panicked and was caught at the FFI boundary (fail closed).
    Panic = 8,
}

impl JitExitReason {
    /// Converts a raw `u32` returned by JIT code into a [`JitExitReason`].
    ///
    /// Unknown discriminants map conservatively to [`Self::Fault`].
    #[inline]
    #[must_use]
    pub const fn from_u32(raw: u32) -> Self {
        match raw {
            0 => Self::NextBlock,
            1 => Self::BudgetExhausted,
            2 => Self::BailoutToInterp,
            3 => Self::Fault,
            4 => Self::Halt,
            5 => Self::Syscall,
            6 => Self::Breakpoint,
            7 => Self::Smc,
            8 => Self::Panic,
            _ => Self::Fault,
        }
    }
}

/// One direct-mapped native inline TLB slot mapping a `4 KiB` guest page to host memory.
///
/// On a hit (`entry.tag == (guest_addr & GUEST_PAGE_TAG_MASK)` and access does not cross the page
/// boundary), `host_addr = (guest_addr as usize).wrapping_add(entry.addend)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct NativeTlbEntry {
    /// Page-aligned guest virtual address, or [`TLB_INVALID_TAG`] when empty.
    pub tag: u64,
    /// Wrapping addend transforming `guest_addr` into the corresponding host byte pointer.
    pub addend: usize,
}

impl NativeTlbEntry {
    /// Invalid/empty TLB slot.
    pub const INVALID: Self = Self {
        tag: TLB_INVALID_TAG,
        addend: 0,
    };
}

impl Default for NativeTlbEntry {
    fn default() -> Self {
        Self::INVALID
    }
}

/// C-callable memory load helper (`size` in `1..=8`).
///
/// Sets `ctx.exit_reason` to a non-zero [`JitExitReason`] on fault/watchpoint/panic.
pub type MemLoadFn = unsafe extern "C" fn(ctx: *mut JitContext, addr: u64, size: u32) -> u64;

/// C-callable memory store helper (`size` in `1..=8`).
///
/// Returns [`STORE_STATUS_OK`], [`STORE_STATUS_SMC`], or [`STORE_STATUS_ABORT`].
pub type MemStoreFn =
    unsafe extern "C" fn(ctx: *mut JitContext, addr: u64, value: u64, size: u32) -> u32;

/// C-callable explicit-address-space load helper (honors `SpaceDef::wordsize`).
pub type SpaceLoadFn =
    unsafe extern "C" fn(ctx: *mut JitContext, space_id: u32, addr: u64, size: u32) -> u64;

/// C-callable explicit-address-space store helper (honors `SpaceDef::wordsize`).
pub type SpaceStoreFn = unsafe extern "C" fn(
    ctx: *mut JitContext,
    space_id: u32,
    addr: u64,
    value: u64,
    size: u32,
) -> u32;

/// C-callable `CALLOTHER` userop dispatch helper.
pub type CallOtherFn =
    unsafe extern "C" fn(ctx: *mut JitContext, user_op: u32, inst_pc: u64) -> u32;

/// C-callable interpreter bailout helper.
pub type BailoutFn = unsafe extern "C" fn(ctx: *mut JitContext, inst_pc: u64) -> u32;

/// C-callable software floating-point helper (reserved for IEEE-754 fallback).
pub type FloatOpFn = unsafe extern "C" fn(ctx: *mut JitContext, opcode: u32, inst_pc: u64) -> u32;

/// C-callable patchable breakpoint/hook probe invoked when an inline hook site is armed.
///
/// Returns `0` to continue executing the block, or a non-zero [`JitExitReason`] (typically
/// [`JitExitReason::Breakpoint`]) to exit immediately.
pub type BreakpointHookFn = unsafe extern "C" fn(ctx: *mut JitContext) -> u32;

/// Function-pointer table passed to JIT code via [`JitContext::helper_table`].
///
/// Every entry provided by `gndli-jit` is wrapped in `std::panic::catch_unwind` so a Rust panic
/// can never unwind across JIT stack frames.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct JitHelpers {
    /// Slow-path load from the ISA default RAM space (populates inline read TLB when safe).
    pub mem_load: MemLoadFn,
    /// Slow-path store to the ISA default RAM space (handles SMC, watchpoints, CoW, TLB fill).
    pub mem_store: MemStoreFn,
    /// Load from a non-default or `wordsize > 1` address space.
    pub space_load: SpaceLoadFn,
    /// Store to a non-default or `wordsize > 1` address space.
    pub space_store: SpaceStoreFn,
    /// `CALLOTHER` userop fallback helper.
    pub call_other: CallOtherFn,
    /// Explicit bailout helper recording `inst_pc` and [`JitExitReason::BailoutToInterp`].
    pub bailout: BailoutFn,
    /// Floating-point operation fallback helper.
    pub float_op: FloatOpFn,
    /// Breakpoint probe called from armed patchable hook sites.
    pub breakpoint_hook: BreakpointHookFn,
}

/// Execution state bridge passed to every JIT-compiled entry function (`extern "C" fn(*mut JitContext) -> u32`).
///
/// # Aliasing Invariant
/// `regs_ptr`, `unique_ptr`, and the SoftMMU referenced through `emu_ptr` MUST be obtained as
/// strictly disjoint mutable borrows so Rust helper calls never create aliasing UB against live
/// JIT reads/writes to guest registers or temporaries.
#[derive(Debug)]
#[repr(C)]
pub struct JitContext {
    /// Pointer to the contiguous guest `Register` address-space byte buffer.
    pub regs_ptr: *mut u8,
    /// Length in bytes of the buffer addressed by `regs_ptr`.
    pub regs_len: usize,
    /// Pointer to the contiguous packed `Unique` temporary byte buffer.
    pub unique_ptr: *mut u8,
    /// Length in bytes of the buffer addressed by `unique_ptr`.
    pub unique_len: usize,
    /// Opaque pointer to the host helper state (disjoint from `regs_ptr` and `unique_ptr`).
    pub emu_ptr: *mut c_void,
    /// Guest PC to resume at when the block returns (or chains).
    pub next_pc: u64,
    /// Low 32-bit word of the guest decoder [`ContextState`] upon exit.
    pub next_ctx_w0: u32,
    /// Encoded [`JitExitReason`] discriminant (cleared to `0` before entering JIT code).
    pub exit_reason: u32,
    /// Cumulative number of guest instructions retired during this JIT entry invocation.
    pub insns_executed: u64,
    /// Remaining guest instruction budget for this JIT entry invocation.
    pub icount_budget: u64,
    /// Pointer to the immutable [`JitHelpers`] dispatch table.
    pub helper_table: *const JitHelpers,
    /// Pointer to the direct-mapped read [`NativeTlbEntry`] array (or null when disabled).
    pub tlb_read: *const NativeTlbEntry,
    /// Pointer to the direct-mapped write [`NativeTlbEntry`] array (or null when disabled).
    pub tlb_write: *const NativeTlbEntry,
    /// Bitmask `len - 1` indexing `tlb_read` and `tlb_write` (`0` when disabled).
    pub tlb_mask: u64,
    /// Bitmask of 8-byte guest register buckets with non-zero shadow tags (`0` = all clean).
    ///
    /// When `shadow_mode != Off`, Tier-2 superblocks check this field once on entry and bail out
    /// cleanly to Tier-0 whenever any bit is set, achieving near-`1.0x` overhead when untainted.
    pub shadow_nonzero_mask: u64,
    /// Pointer to the direct-mapped read+write [`NativeTlbEntry`] array (or null when disabled).
    ///
    /// Populated strictly for `4 KiB` guest pages verified simultaneously readable and writable
    /// with identical host backing, CoW already broken, and zero watchpoints/SMC/uninit checks.
    pub tlb_rw: *const NativeTlbEntry,
}

/// Uniform C-ABI function pointer signature for all native Tier-1 and Tier-2 JIT entry points.
pub type JitEntryFn = unsafe extern "C" fn(ctx: *mut JitContext) -> u32;

/// Slow-path `BitExact` memory-shadow load helper returning an LSB-first `size`-bit mask.
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) type ShadowLoadFn =
    unsafe extern "C" fn(ctx: *mut JitContext, addr: u64, size: u32) -> u64;

/// Slow-path `BitExact` memory-shadow store helper writing an LSB-first `size`-bit mask.
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) type ShadowStoreFn =
    unsafe extern "C" fn(ctx: *mut JitContext, addr: u64, mask: u64, size: u32) -> u32;

/// Slow-path atomic 16-byte little-endian RAM load helper (returns `lo`, writes `hi` to `pair_hi`).
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) type MemLoadPairFn = unsafe extern "C" fn(ctx: *mut JitContext, addr: u64) -> u64;

/// Slow-path atomic 16-byte little-endian RAM store helper (`[addr] = lo`, `[addr + 8] = hi`).
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) type MemStorePairFn =
    unsafe extern "C" fn(ctx: *mut JitContext, addr: u64, lo: u64, hi: u64) -> u32;

/// Slow-path atomic 32-byte little-endian RAM store helper (`stp qN, qM`).
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) type MemStoreQuadFn = unsafe extern "C" fn(
    ctx: *mut JitContext,
    addr: u64,
    w0: u64,
    w1: u64,
    w2: u64,
    w3: u64,
) -> u32;

/// Slow-path 64-byte-aligned zero-store helper (`AArch64` `DC_ZVA`).
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) type ZeroCacheLineFn = unsafe extern "C" fn(ctx: *mut JitContext, addr: u64) -> u32;

/// Slow-path atomic contiguous `1..=64`-byte store from `unique[src_unique..src_unique+byte_len]`.
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) type MemStoreSpanFn =
    unsafe extern "C" fn(ctx: *mut JitContext, addr: u64, src_unique: u32, byte_len: u32) -> u32;

/// Slow-path `128 / 64` unsigned integer division helper (returns quotient, stores remainder in
/// `pair_hi`, or sets `EXIT_REASON = BailoutToInterp` on `div == 0 || hi >= div`).
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) type UDiv128Fn =
    unsafe extern "C" fn(ctx: *mut JitContext, lo: u64, hi: u64, div: u64) -> u64;

/// Extended `#[repr(C)]` invocation frame wrapping [`JitContext`] at offset `0` with packed
/// `BitExact` shadow pointers and wide-store slow-path helpers, keeping the public [`JitContext`]
/// layout strictly unchanged.
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
#[derive(Debug)]
#[repr(C)]
pub struct ShadowJitFrame {
    /// Base public execution context at byte offset `0`.
    pub ctx: JitContext,
    pub(crate) reg_shadow_bits: *mut u8,
    pub(crate) shadow_tlb: *const NativeTlbEntry,
    pub(crate) shadow_load: ShadowLoadFn,
    pub(crate) shadow_store: ShadowStoreFn,
    pub(crate) store_pair: MemStorePairFn,
    pub(crate) zero_cache_line: ZeroCacheLineFn,
    pub(crate) load_pair: MemLoadPairFn,
    pub(crate) store_quad: MemStoreQuadFn,
    pub(crate) store_span: MemStoreSpanFn,
    pub(crate) udiv128: UDiv128Fn,
    pub(crate) sdiv128: UDiv128Fn,
    pub(crate) pa_helpers: *const core::ffi::c_void,
    pub(crate) helper_ret: u64,
    pub(crate) pair_hi: u64,
    pub(crate) ibtc_ptr: *const core::ffi::c_void,
    pub(crate) t1_ibtc_ptr: *const core::ffi::c_void,
    pub(crate) ibtc_ctx_w0: u32,
}

#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
impl ShadowJitFrame {
    /// Wraps `ctx` in a minimal frame with null shadow/IBTC pointers and bailout-only trailing
    /// helpers that never dereference `ctx.emu_ptr`.
    #[must_use]
    pub fn new(ctx: JitContext) -> Self {
        /// # Safety
        /// `ctx` must be null or a valid, writable [`JitContext`] pointer.
        unsafe fn mark_bailout(ctx: *mut JitContext) {
            if !ctx.is_null() {
                // SAFETY: caller guarantees `ctx` is non-null, valid, and exclusively writable.
                unsafe {
                    (*ctx).exit_reason = JitExitReason::BailoutToInterp as u32;
                }
            }
        }
        unsafe extern "C" fn bail_shadow_load(ctx: *mut JitContext, _: u64, _: u32) -> u64 {
            // SAFETY: JIT passes a valid `ShadowJitFrame`/`JitContext` pointer.
            unsafe { mark_bailout(ctx) };
            0
        }
        unsafe extern "C" fn bail_shadow_store(
            ctx: *mut JitContext,
            _: u64,
            _: u64,
            _: u32,
        ) -> u32 {
            // SAFETY: JIT passes a valid `ShadowJitFrame`/`JitContext` pointer.
            unsafe { mark_bailout(ctx) };
            STORE_STATUS_ABORT
        }
        unsafe extern "C" fn bail_store_pair(ctx: *mut JitContext, _: u64, _: u64, _: u64) -> u32 {
            // SAFETY: JIT passes a valid `ShadowJitFrame`/`JitContext` pointer.
            unsafe { mark_bailout(ctx) };
            STORE_STATUS_ABORT
        }
        unsafe extern "C" fn bail_zero_line(ctx: *mut JitContext, _: u64) -> u32 {
            // SAFETY: JIT passes a valid `ShadowJitFrame`/`JitContext` pointer.
            unsafe { mark_bailout(ctx) };
            STORE_STATUS_ABORT
        }
        unsafe extern "C" fn bail_load_pair(ctx: *mut JitContext, _: u64) -> u64 {
            // SAFETY: JIT passes a valid `ShadowJitFrame`/`JitContext` pointer.
            unsafe { mark_bailout(ctx) };
            0
        }
        unsafe extern "C" fn bail_store_quad(
            ctx: *mut JitContext,
            _: u64,
            _: u64,
            _: u64,
            _: u64,
            _: u64,
        ) -> u32 {
            // SAFETY: JIT passes a valid `ShadowJitFrame`/`JitContext` pointer.
            unsafe { mark_bailout(ctx) };
            STORE_STATUS_ABORT
        }
        unsafe extern "C" fn bail_store_span(ctx: *mut JitContext, _: u64, _: u32, _: u32) -> u32 {
            // SAFETY: JIT passes a valid `ShadowJitFrame`/`JitContext` pointer.
            unsafe { mark_bailout(ctx) };
            STORE_STATUS_ABORT
        }
        unsafe extern "C" fn bail_udiv128(ctx: *mut JitContext, _: u64, _: u64, _: u64) -> u64 {
            // SAFETY: JIT passes a valid `ShadowJitFrame`/`JitContext` pointer.
            unsafe { mark_bailout(ctx) };
            0
        }
        Self {
            ctx,
            reg_shadow_bits: core::ptr::null_mut(),
            shadow_tlb: core::ptr::null(),
            shadow_load: bail_shadow_load,
            shadow_store: bail_shadow_store,
            store_pair: bail_store_pair,
            zero_cache_line: bail_zero_line,
            load_pair: bail_load_pair,
            store_quad: bail_store_quad,
            store_span: bail_store_span,
            udiv128: bail_udiv128,
            sdiv128: bail_udiv128,
            pa_helpers: core::ptr::null(),
            helper_ret: 0,
            pair_hi: 0,
            ibtc_ptr: core::ptr::null(),
            t1_ibtc_ptr: core::ptr::null(),
            ibtc_ctx_w0: 0,
        }
    }

    /// Returns a `*mut JitContext` pointing to `self.ctx` at offset `0` while preserving pointer
    /// provenance across the full [`ShadowJitFrame`].
    #[inline]
    pub fn as_ctx_ptr(&mut self) -> *mut JitContext {
        (&raw mut *self).cast::<JitContext>()
    }
}

#[cfg(all(
    feature = "cit-runtime",
    not(target_family = "wasm"),
    any(target_arch = "x86_64", feature = "cranelift")
))]
pub(crate) mod shadow_frame_off {
    use super::{ShadowJitFrame, offset_of};

    #[cfg(feature = "cranelift")]
    pub(crate) const REG_SHADOW_BITS: usize = offset_of!(ShadowJitFrame, reg_shadow_bits);
    #[cfg(feature = "cranelift")]
    pub(crate) const SHADOW_TLB: usize = offset_of!(ShadowJitFrame, shadow_tlb);
    #[cfg(feature = "cranelift")]
    pub(crate) const SHADOW_LOAD: usize = offset_of!(ShadowJitFrame, shadow_load);
    #[cfg(feature = "cranelift")]
    pub(crate) const SHADOW_STORE: usize = offset_of!(ShadowJitFrame, shadow_store);
    pub(crate) const STORE_PAIR: usize = offset_of!(ShadowJitFrame, store_pair);
    pub(crate) const ZERO_CACHE_LINE: usize = offset_of!(ShadowJitFrame, zero_cache_line);
    #[cfg(feature = "cranelift")]
    pub(crate) const LOAD_PAIR: usize = offset_of!(ShadowJitFrame, load_pair);
    #[cfg(feature = "cranelift")]
    pub(crate) const STORE_QUAD: usize = offset_of!(ShadowJitFrame, store_quad);
    pub(crate) const STORE_SPAN: usize = offset_of!(ShadowJitFrame, store_span);
    #[cfg(feature = "cranelift")]
    pub(crate) const UDIV128: usize = offset_of!(ShadowJitFrame, udiv128);
    #[cfg(feature = "cranelift")]
    pub(crate) const SDIV128: usize = offset_of!(ShadowJitFrame, sdiv128);
    #[cfg(all(feature = "cranelift", target_arch = "x86_64", unix))]
    pub(crate) const PA_HELPERS: usize = offset_of!(ShadowJitFrame, pa_helpers);
    #[cfg(all(target_arch = "x86_64", unix))]
    pub(crate) const HELPER_RET: usize = offset_of!(ShadowJitFrame, helper_ret);
    #[cfg(any(feature = "cranelift", all(target_arch = "x86_64", unix)))]
    pub(crate) const PAIR_HI: usize = offset_of!(ShadowJitFrame, pair_hi);
    #[cfg(feature = "cranelift")]
    pub(crate) const IBTC_PTR: usize = offset_of!(ShadowJitFrame, ibtc_ptr);
    #[cfg(target_arch = "x86_64")]
    pub(crate) const T1_IBTC_PTR: usize = offset_of!(ShadowJitFrame, t1_ibtc_ptr);
    #[cfg(any(feature = "cranelift", target_arch = "x86_64"))]
    pub(crate) const IBTC_CTX_W0: usize = offset_of!(ShadowJitFrame, ibtc_ctx_w0);
}

/// Byte offsets of fields inside [`JitContext`], verified via `core::mem::offset_of!`.
pub mod ctx_off {
    use super::{JitContext, offset_of};

    /// Offset of `regs_ptr`.
    pub const REGS_PTR: usize = offset_of!(JitContext, regs_ptr);
    /// Offset of `regs_len`.
    pub const REGS_LEN: usize = offset_of!(JitContext, regs_len);
    /// Offset of `unique_ptr`.
    pub const UNIQUE_PTR: usize = offset_of!(JitContext, unique_ptr);
    /// Offset of `unique_len`.
    pub const UNIQUE_LEN: usize = offset_of!(JitContext, unique_len);
    /// Offset of `emu_ptr`.
    pub const EMU_PTR: usize = offset_of!(JitContext, emu_ptr);
    /// Offset of `next_pc`.
    pub const NEXT_PC: usize = offset_of!(JitContext, next_pc);
    /// Offset of `next_ctx_w0`.
    pub const NEXT_CTX_W0: usize = offset_of!(JitContext, next_ctx_w0);
    /// Offset of `exit_reason`.
    pub const EXIT_REASON: usize = offset_of!(JitContext, exit_reason);
    /// Offset of `insns_executed`.
    pub const INSNS_EXECUTED: usize = offset_of!(JitContext, insns_executed);
    /// Offset of `icount_budget`.
    pub const ICOUNT_BUDGET: usize = offset_of!(JitContext, icount_budget);
    /// Offset of `helper_table`.
    pub const HELPER_TABLE: usize = offset_of!(JitContext, helper_table);
    /// Offset of `tlb_read`.
    pub const TLB_READ: usize = offset_of!(JitContext, tlb_read);
    /// Offset of `tlb_write`.
    pub const TLB_WRITE: usize = offset_of!(JitContext, tlb_write);
    /// Offset of `tlb_mask`.
    pub const TLB_MASK: usize = offset_of!(JitContext, tlb_mask);
    /// Offset of `shadow_nonzero_mask`.
    pub const SHADOW_NONZERO_MASK: usize = offset_of!(JitContext, shadow_nonzero_mask);
    /// Offset of `tlb_rw`.
    pub const TLB_RW: usize = offset_of!(JitContext, tlb_rw);
}

/// Byte offsets of fields inside [`JitHelpers`], verified via `core::mem::offset_of!`.
pub mod helper_off {
    use super::{JitHelpers, offset_of};

    /// Offset of `mem_load`.
    pub const MEM_LOAD: usize = offset_of!(JitHelpers, mem_load);
    /// Offset of `mem_store`.
    pub const MEM_STORE: usize = offset_of!(JitHelpers, mem_store);
    /// Offset of `space_load`.
    pub const SPACE_LOAD: usize = offset_of!(JitHelpers, space_load);
    /// Offset of `space_store`.
    pub const SPACE_STORE: usize = offset_of!(JitHelpers, space_store);
    /// Offset of `call_other`.
    pub const CALL_OTHER: usize = offset_of!(JitHelpers, call_other);
    /// Offset of `bailout`.
    pub const BAILOUT: usize = offset_of!(JitHelpers, bailout);
    /// Offset of `float_op`.
    pub const FLOAT_OP: usize = offset_of!(JitHelpers, float_op);
    /// Offset of `breakpoint_hook`.
    pub const BREAKPOINT_HOOK: usize = offset_of!(JitHelpers, breakpoint_hook);
}

/// Byte offsets and stride of [`NativeTlbEntry`].
pub mod tlb_off {
    use super::{NativeTlbEntry, offset_of};

    /// Offset of `tag`.
    pub const TAG: usize = offset_of!(NativeTlbEntry, tag);
    /// Offset of `addend`.
    pub const ADDEND: usize = offset_of!(NativeTlbEntry, addend);
    /// Total byte stride of one [`NativeTlbEntry`].
    pub const SIZE: usize = core::mem::size_of::<NativeTlbEntry>();
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(tlb_off::TAG == 0);
    assert!(tlb_off::ADDEND == 8);
    assert!(tlb_off::SIZE == 16);
};

/// Compact (`<= 32 B`) execution-domain-qualified cache key uniquely identifying a compiled block.
///
/// Packs `pc`, decoder context, ISA digest prefix, `CALLOTHER` epoch, intercept mask, MMU mode,
/// and shadow-tag mode so switching privilege/intercept/shadow modes never flushes the code cache
/// or reuses a block compiled under a different execution domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(C)]
pub struct CompactBlockKey {
    /// Entry guest program counter offset (in the ISA default code space).
    pub pc: u64,
    /// Compacted decoder [`ContextState`] (exact low 64 bits when upper words are zero).
    pub ctx_lo: u64,
    /// Low 32 bits of the compiled ISA `spec_digest` (little-endian).
    pub spec_hash_lo: u32,
    /// Monotonic epoch bumped whenever registered `CALLOTHER` handlers change.
    pub callother_epoch: u32,
    /// Active intercept bitmask (zero-flush host/guest mode switching).
    pub intercept_mask: u16,
    /// Active MMU translation/privilege mode discriminant (`gndli_core::MmuMode::raw`).
    pub mmu_mode: u8,
    /// Active shadow-tag operating mode discriminant (`gndli_core::ShadowTagMode::as_u8`).
    pub shadow_mode: u8,
}

const _: () = assert!(core::mem::size_of::<CompactBlockKey>() <= 32);

/// Backwards-compatible alias for [`CompactBlockKey`].
pub type BlockKey = CompactBlockKey;

impl CompactBlockKey {
    /// Packs a 128-bit SLEIGH [`ContextState`] into 64 bits.
    ///
    /// Preserves `words[0..2]` verbatim whenever `words[2] == 0 && words[3] == 0`, while folding
    /// rotated upper words so context changes in high lanes remain distinct.
    #[inline]
    #[must_use]
    pub const fn pack_ctx_lo(ctx: ContextState) -> u64 {
        let lo = (ctx.words[0] ^ ctx.words[2].rotate_left(17)) as u64;
        let hi = (ctx.words[1] ^ ctx.words[3].rotate_left(29)) as u64;
        lo | (hi << 32)
    }

    /// Builds a default-mode [`CompactBlockKey`] from a 32-byte ISA specification digest.
    #[inline]
    #[must_use]
    pub const fn new(pc: u64, ctx: ContextState, spec_digest: &[u8; 32]) -> Self {
        Self::with_mode(pc, ctx, spec_digest, 0, 0, 0, 0)
    }

    /// Builds a fully qualified [`CompactBlockKey`] carrying all mode/epoch discriminants.
    #[inline]
    #[must_use]
    pub const fn with_mode(
        pc: u64,
        ctx: ContextState,
        spec_digest: &[u8; 32],
        callother_epoch: u32,
        intercept_mask: u16,
        mmu_mode: u8,
        shadow_mode: u8,
    ) -> Self {
        let spec_hash_lo = u32::from_le_bytes([
            spec_digest[0],
            spec_digest[1],
            spec_digest[2],
            spec_digest[3],
        ]);
        Self {
            pc,
            ctx_lo: Self::pack_ctx_lo(ctx),
            spec_hash_lo,
            callother_epoch,
            intercept_mask,
            mmu_mode,
            shadow_mode,
        }
    }

    /// Returns a copy of `self` targeting `pc` while preserving every execution-domain field.
    #[inline]
    #[must_use]
    pub const fn with_pc(self, pc: u64) -> Self {
        Self { pc, ..self }
    }

    /// Returns a copy of `self` targeting `pc` with `ctx.words[0]` toggled by `w0_xor`.
    #[inline]
    #[must_use]
    pub const fn with_pc_and_ctx_w0_xor(self, pc: u64, w0_xor: u32) -> Self {
        Self {
            pc,
            ctx_lo: self.ctx_lo ^ (w0_xor as u64),
            ..self
        }
    }

    /// Returns `true` iff `self` and `other` share identical execution-domain qualifiers
    /// (everything except `pc`), making direct branch chaining between them sound.
    #[inline]
    #[must_use]
    pub const fn same_execution_domain(self, other: Self) -> bool {
        self.ctx_lo == other.ctx_lo
            && self.spec_hash_lo == other.spec_hash_lo
            && self.callother_epoch == other.callother_epoch
            && self.intercept_mask == other.intercept_mask
            && self.mmu_mode == other.mmu_mode
            && self.shadow_mode == other.shadow_mode
    }
}

/// Cumulative runtime execution, compilation, and cache-management counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct JitStats {
    /// Guest instructions retired by the Tier-0 interpreter.
    pub tier0_insns: u64,
    /// Block entries dispatched to Tier-1 baseline native code.
    pub tier1_entries: u64,
    /// Guest instructions retired while executing Tier-1 native code (including chained runs).
    pub tier1_insns: u64,
    /// Block entries dispatched to Tier-2 Cranelift optimizing native code.
    pub tier2_entries: u64,
    /// Guest instructions retired while executing Tier-2 native code.
    pub tier2_insns: u64,
    /// Block entries dispatched to the dynamic WebAssembly JIT tier.
    pub wasm_entries: u64,
    /// Total Tier-1 block compilations.
    pub tier1_compiles: u64,
    /// Total Tier-2 block compilations.
    pub tier2_compiles: u64,
    /// Total WebAssembly block compilations.
    pub wasm_compiles: u64,
    /// Compiled code-cache lookup hits.
    pub cache_hits: u64,
    /// Compiled code-cache lookup misses.
    pub cache_misses: u64,
    /// Per-vCPU `cit::DynamicL1Cache` front-cache lookup hits.
    pub l1_hits: u64,
    /// Per-vCPU `cit::DynamicL1Cache` front-cache lookup misses.
    pub l1_misses: u64,
    /// Direct branch-chaining edges installed.
    pub chain_links: u64,
    /// Blocks invalidated due to self-modifying code or explicit `invalidate_range`.
    pub smc_invalidations: u64,
    /// Full code-cache flushes performed.
    pub flushes: u64,
    /// Number of currently active compiled slots in the code cache.
    pub active_slots: usize,
    /// Number of `Tier-1 -> Tier-2` tier promotions completed.
    pub promotions: u64,
    /// Number of instruction-boundary bailouts from JIT back to Tier-0.
    pub bailouts: u64,
    /// Symbols registered via `cit::perf_map::register_perf_map_symbol`.
    pub perf_map_symbols: u64,
    /// Errors encountered while registering perf-map symbols (counted, never swallowed).
    pub perf_map_errors: u64,
    /// Host SIMD capability tier name reported by `cit::simd_tier`.
    pub host_simd_tier: &'static str,
}

/// Optional synchronous callback servicing single-scalar, non-straddling MMIO accesses directly
/// from JIT memory helpers without exiting back to the outer chip loop.
///
/// Implementations must return `None` / `false` whenever the access should fall back to the full
/// watchpoint exit path (for example, user watchpoints, straddling accesses, VirtIO notify,
/// guarded-level checks, or peripherals requiring immediate IRQ/privilege re-evaluation).
/// `try_read` executes while cooperative `SharedRamRegion` direct guards may be held and must not
/// synchronously acquire blocking `SharedRamRegion` locks on the same thread; `try_write` runs
/// with direct guards released so DMA-triggering register writes may safely access shared RAM.
pub trait JitMmioHook {
    /// Attempt to read `size` (`1 | 2 | 4 | 8`) little-endian bytes from physical MMIO `addr`.
    fn try_read(&mut self, addr: u64, size: u32) -> Option<u64>;

    /// Attempt to write `size` (`1 | 2 | 4 | 8`) little-endian bytes from `value` to physical MMIO `addr`.
    fn try_write(&mut self, addr: u64, value: u64, size: u32) -> bool;

    /// Returns `true` when this hook observes every guest RAM load and store (suppressing inline
    /// native TLB population and cooperative direct-RAM fast paths so JIT helpers invoke
    /// [`Self::on_ram_read`] and [`Self::on_ram_write`] on every RAM access while keeping ALU,
    /// register, and control-flow execution compiled in JIT).
    #[inline]
    fn observes_ram(&self) -> bool {
        false
    }

    /// Invoked after a default-space guest RAM load of `size` bytes succeeds at `(pc, addr)`.
    #[inline]
    fn on_ram_read(&mut self, _pc: u64, _addr: u64, _size: u32, _is_atomic: bool) {}

    /// Invoked after a default-space guest RAM store of `size` bytes succeeds at `(pc, addr)`.
    #[inline]
    fn on_ram_write(&mut self, _pc: u64, _addr: u64, _size: u32, _is_atomic: bool) {}
}

impl JitStats {
    /// Total compiled JIT block entries dispatched across Tier-1, Tier-2, and WebAssembly tiers.
    #[inline]
    #[must_use]
    pub const fn jit_blocks_executed(&self) -> u64 {
        self.tier1_entries
            .saturating_add(self.tier2_entries)
            .saturating_add(self.wasm_entries)
    }
}

impl Default for JitStats {
    fn default() -> Self {
        Self {
            tier0_insns: 0,
            tier1_entries: 0,
            tier1_insns: 0,
            tier2_entries: 0,
            tier2_insns: 0,
            wasm_entries: 0,
            tier1_compiles: 0,
            tier2_compiles: 0,
            wasm_compiles: 0,
            cache_hits: 0,
            cache_misses: 0,
            l1_hits: 0,
            l1_misses: 0,
            chain_links: 0,
            smc_invalidations: 0,
            flushes: 0,
            active_slots: 0,
            promotions: 0,
            bailouts: 0,
            perf_map_symbols: 0,
            perf_map_errors: 0,
            host_simd_tier: "scalar",
        }
    }
}

//! Void-return `CallConv::PreserveAll` cold runtime-helper trampolines for `x86_64` Unix.
//!
//! Cranelift's `CallConv::PreserveAll` mandates zero return values in its IR verifier and marks
//! `NO_CLOBBERS` across the callsite (so `regalloc2` keeps all 14 GPRs across cold inline-TLB
//! misses). Each `naked` trampoline saves all 9 caller-saved SysV GPRs (`rax, rcx, rdx, rsi, rdi,
//! r8..r11`) and `xmm0..xmm15`, forwards to the standard `extern "C"` Rust helper, stores its
//! `rax` return value into `ShadowJitFrame::helper_ret` (via `rdi = ctx`), restores every saved
//! register including `rax`, and returns. Tier-1 continues calling [`crate::helpers::JIT_HELPERS`]
//! directly with zero XMM save/restore overhead.

#![cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    unix,
    not(target_family = "wasm")
))]

#[cfg(feature = "cranelift")]
use core::mem::offset_of;

use crate::abi::{JitContext, JitExitReason, ctx_off, shadow_frame_off};
use crate::helpers::{
    helper_mem_load, helper_mem_load_pair, helper_mem_store, helper_mem_store_pair,
    helper_mem_store_quad, helper_mem_store_span, helper_sdiv128, helper_shadow_load,
    helper_shadow_store, helper_space_load, helper_space_store, helper_zero_cache_line,
};
use crate::helpers_sysop::{helper_csr_read, helper_csr_write};

/// Table of void-return `PreserveAll` helper trampolines referenced by `ShadowJitFrame::pa_helpers`.
#[repr(C)]
pub(crate) struct PaJitHelpers {
    pub(crate) mem_load: unsafe extern "C" fn(*mut JitContext, u64, u32),
    pub(crate) mem_store: unsafe extern "C" fn(*mut JitContext, u64, u64, u32),
    pub(crate) space_load: unsafe extern "C" fn(*mut JitContext, u32, u64, u32),
    pub(crate) space_store: unsafe extern "C" fn(*mut JitContext, u32, u64, u64, u32),
    pub(crate) shadow_load: unsafe extern "C" fn(*mut JitContext, u64, u32),
    pub(crate) shadow_store: unsafe extern "C" fn(*mut JitContext, u64, u64, u32),
    pub(crate) store_pair: unsafe extern "C" fn(*mut JitContext, u64, u64, u64),
    pub(crate) zero_cache_line: unsafe extern "C" fn(*mut JitContext, u64),
    pub(crate) load_pair: unsafe extern "C" fn(*mut JitContext, u64),
    pub(crate) store_quad: unsafe extern "C" fn(*mut JitContext, u64, u64, u64, u64, u64),
    pub(crate) store_span: unsafe extern "C" fn(*mut JitContext, u64, u32, u32),
    pub(crate) udiv128: unsafe extern "C" fn(*mut JitContext, u64, u64, u64),
    pub(crate) sdiv128: unsafe extern "C" fn(*mut JitContext, u64, u64, u64),
    pub(crate) csr_read: unsafe extern "C" fn(*mut JitContext, u32, u64, u32),
    pub(crate) csr_write: unsafe extern "C" fn(*mut JitContext, u32, u64, u64, u32),
}

/// Static immutable [`PaJitHelpers`] table installed into every `ShadowJitFrame` on `x86_64` Unix.
pub(crate) static PA_JIT_HELPERS: PaJitHelpers = PaJitHelpers {
    mem_load: pa_mem_load,
    mem_store: pa_mem_store,
    space_load: pa_space_load,
    space_store: pa_space_store,
    shadow_load: pa_shadow_load,
    shadow_store: pa_shadow_store,
    store_pair: pa_mem_store_pair,
    zero_cache_line: pa_zero_cache_line,
    load_pair: pa_mem_load_pair,
    store_quad: pa_mem_store_quad,
    store_span: pa_mem_store_span,
    udiv128: pa_udiv128,
    sdiv128: pa_sdiv128,
    csr_read: pa_csr_read,
    csr_write: pa_csr_write,
};

/// Context passed to [`emit_pa_call`] carrying pointer type and VM alias-region flags.
#[cfg(feature = "cranelift")]
#[derive(Clone, Copy)]
pub(crate) struct PaCallCtx {
    pub(crate) ptr_ty: cranelift_codegen::ir::Type,
    pub(crate) vm: cranelift_codegen::ir::MemFlagsData,
    pub(crate) vm_ro: cranelift_codegen::ir::MemFlagsData,
    pub(crate) ctx_ptr: cranelift_codegen::ir::Value,
}

/// Maps a [`crate::abi::helper_off`] or [`shadow_frame_off`] slot to its [`PaJitHelpers`] byte
/// offset and emits a void-return `PreserveAll` call followed by loading `helper_ret`.
#[cfg(feature = "cranelift")]
pub(crate) fn emit_pa_call<const OFF: usize>(
    b: &mut cranelift_frontend::FunctionBuilder<'_>,
    call_ctx: PaCallCtx,
    sig: cranelift_codegen::ir::SigRef,
    args: &[cranelift_codegen::ir::Value],
    ret_ty: cranelift_codegen::ir::Type,
) -> cranelift_codegen::ir::Value {
    let PaCallCtx {
        ptr_ty,
        vm: vm_flags,
        vm_ro: vm_ro_flags,
        ctx_ptr,
    } = call_ctx;
    use cranelift_codegen::ir::InstBuilder;
    const {
        assert!(shadow_frame_off::SHADOW_LOAD > crate::abi::helper_off::SPACE_STORE);
        assert!(shadow_frame_off::SHADOW_STORE > shadow_frame_off::SHADOW_LOAD);
        assert!(shadow_frame_off::STORE_PAIR > shadow_frame_off::SHADOW_STORE);
        assert!(shadow_frame_off::ZERO_CACHE_LINE > shadow_frame_off::STORE_PAIR);
        assert!(shadow_frame_off::LOAD_PAIR > shadow_frame_off::ZERO_CACHE_LINE);
        assert!(shadow_frame_off::STORE_QUAD > shadow_frame_off::LOAD_PAIR);
        assert!(shadow_frame_off::STORE_SPAN > shadow_frame_off::STORE_QUAD);
        assert!(shadow_frame_off::UDIV128 > shadow_frame_off::STORE_SPAN);
        assert!(shadow_frame_off::SDIV128 > shadow_frame_off::UDIV128);
        assert!(shadow_frame_off::CSR_READ > shadow_frame_off::SDIV128);
        assert!(shadow_frame_off::CSR_WRITE > shadow_frame_off::CSR_READ);
    }
    let pa_off = const {
        match OFF {
            crate::abi::helper_off::MEM_LOAD => offset_of!(PaJitHelpers, mem_load),
            crate::abi::helper_off::MEM_STORE => offset_of!(PaJitHelpers, mem_store),
            crate::abi::helper_off::SPACE_LOAD => offset_of!(PaJitHelpers, space_load),
            crate::abi::helper_off::SPACE_STORE => offset_of!(PaJitHelpers, space_store),
            shadow_frame_off::SHADOW_LOAD => offset_of!(PaJitHelpers, shadow_load),
            shadow_frame_off::SHADOW_STORE => offset_of!(PaJitHelpers, shadow_store),
            shadow_frame_off::STORE_PAIR => offset_of!(PaJitHelpers, store_pair),
            shadow_frame_off::ZERO_CACHE_LINE => offset_of!(PaJitHelpers, zero_cache_line),
            shadow_frame_off::LOAD_PAIR => offset_of!(PaJitHelpers, load_pair),
            shadow_frame_off::STORE_QUAD => offset_of!(PaJitHelpers, store_quad),
            shadow_frame_off::STORE_SPAN => offset_of!(PaJitHelpers, store_span),
            shadow_frame_off::UDIV128 => offset_of!(PaJitHelpers, udiv128),
            shadow_frame_off::SDIV128 => offset_of!(PaJitHelpers, sdiv128),
            shadow_frame_off::CSR_READ => offset_of!(PaJitHelpers, csr_read),
            shadow_frame_off::CSR_WRITE => offset_of!(PaJitHelpers, csr_write),
            _ => panic!("unsupported helper offset for PreserveAll trampoline"),
        }
    };
    let helpers = b.ins().load(
        ptr_ty,
        vm_ro_flags,
        ctx_ptr,
        shadow_frame_off::PA_HELPERS as i32,
    );
    let fn_ptr = b.ins().load(ptr_ty, vm_ro_flags, helpers, pa_off as i32);
    let _call = b.ins().call_indirect(sig, fn_ptr, args);
    b.ins().load(
        ret_ty,
        vm_flags,
        ctx_ptr,
        shadow_frame_off::HELPER_RET as i32,
    )
}

macro_rules! preserve_all_trampoline {
    ($name:ident, $target:path, ($($arg:ident: $ty:ty),*)) => {
        /// Cold void-return `PreserveAll` wrapper forwarding to `$target` and writing its scalar
        /// return value into `ShadowJitFrame::helper_ret`.
        ///
        /// # Safety
        /// `ctx` (`rdi`) must be a non-null pointer to a live `ShadowJitFrame`, and `rsp % 16 == 8`
        /// at entry per SysV `x86_64` ABI.
        #[unsafe(naked)]
        pub(crate) unsafe extern "C" fn $name($($arg: $ty),*) {
            // Entry: rsp % 16 == 8. 9 pushes (72 B) align rsp % 16 == 0; sub 256 (16*16 XMM) keeps
            // rsp % 16 == 0 before `call`. After restoring rdi (original ctx), store rax to
            // `[rdi + HELPER_RET]`, then restore remaining GPRs including rax.
            core::arch::naked_asm!(
                "push rax",
                "push rcx",
                "push rdx",
                "push rsi",
                "push rdi",
                "push r8",
                "push r9",
                "push r10",
                "push r11",
                "sub rsp, 256",
                "movdqu [rsp + 0], xmm0",
                "movdqu [rsp + 16], xmm1",
                "movdqu [rsp + 32], xmm2",
                "movdqu [rsp + 48], xmm3",
                "movdqu [rsp + 64], xmm4",
                "movdqu [rsp + 80], xmm5",
                "movdqu [rsp + 96], xmm6",
                "movdqu [rsp + 112], xmm7",
                "movdqu [rsp + 128], xmm8",
                "movdqu [rsp + 144], xmm9",
                "movdqu [rsp + 160], xmm10",
                "movdqu [rsp + 176], xmm11",
                "movdqu [rsp + 192], xmm12",
                "movdqu [rsp + 208], xmm13",
                "movdqu [rsp + 224], xmm14",
                "movdqu [rsp + 240], xmm15",
                "call {target}",
                "movdqu xmm0, [rsp + 0]",
                "movdqu xmm1, [rsp + 16]",
                "movdqu xmm2, [rsp + 32]",
                "movdqu xmm3, [rsp + 48]",
                "movdqu xmm4, [rsp + 64]",
                "movdqu xmm5, [rsp + 80]",
                "movdqu xmm6, [rsp + 96]",
                "movdqu xmm7, [rsp + 112]",
                "movdqu xmm8, [rsp + 128]",
                "movdqu xmm9, [rsp + 144]",
                "movdqu xmm10, [rsp + 160]",
                "movdqu xmm11, [rsp + 176]",
                "movdqu xmm12, [rsp + 192]",
                "movdqu xmm13, [rsp + 208]",
                "movdqu xmm14, [rsp + 224]",
                "movdqu xmm15, [rsp + 240]",
                "add rsp, 256",
                "pop r11",
                "pop r10",
                "pop r9",
                "pop r8",
                "pop rdi",
                "mov [rdi + {ret_off}], rax",
                "pop rsi",
                "pop rdx",
                "pop rcx",
                "pop rax",
                "ret",
                target = sym $target,
                ret_off = const shadow_frame_off::HELPER_RET,
            );
        }
    };
}

/// Fast integer-only `PreserveAll` `128 / 64` unsigned division trampoline (`div rcx`).
///
/// Saves only `rax` and `rdx` (zero XMM save/restore, zero Rust call). When `div == 0 || hi >= div`
/// (which would fault with `#DE`), records `JitExitReason::BailoutToInterp` and stores `0` into
/// `ShadowJitFrame::helper_ret` without executing `div`.
///
/// # Safety
/// `ctx` (`rdi`) must be a valid pointer to a live `ShadowJitFrame` (or null, returning a no-op).
#[unsafe(naked)]
pub(crate) unsafe extern "C" fn pa_udiv128(_ctx: *mut JitContext, _lo: u64, _hi: u64, _div: u64) {
    // SysV x86_64: rdi = ctx, rsi = lo, rdx = hi, rcx = div.
    // SAFETY: naked asm preserves all GPRs and XMMs; checks `rdi != 0`, `rcx != 0`, and `rdx < rcx`
    // before executing `div rcx` so `#DE` cannot occur.
    core::arch::naked_asm!(
        "test rdi, rdi",
        "jz 2f",
        "test rcx, rcx",
        "jz 3f",
        "cmp rdx, rcx",
        "jae 3f",
        "push rax",
        "push rdx",
        "mov rax, rsi",
        "div rcx",
        "mov [rdi + {ret_off}], rax",
        "mov [rdi + {hi_off}], rdx",
        "pop rdx",
        "pop rax",
        "ret",
        "3:",
        "mov qword ptr [rdi + {ret_off}], 0",
        "mov dword ptr [rdi + {exit_off}], {bail}",
        "2:",
        "ret",
        ret_off = const shadow_frame_off::HELPER_RET,
        hi_off = const shadow_frame_off::PAIR_HI,
        exit_off = const ctx_off::EXIT_REASON,
        bail = const JitExitReason::BailoutToInterp as u32,
    );
}

/// Fast integer-only `PreserveAll` `128 / 64` signed division trampoline (`idiv rcx`) for the
/// common sign-extended 64-bit (`cqo`) dividend case, falling back to `pa_sdiv128_slow` for
/// genuine wide 128-bit dividends.
///
/// # Safety
/// `ctx` (`rdi`) must be a valid pointer to a live `ShadowJitFrame` (or null, returning a no-op).
#[unsafe(naked)]
pub(crate) unsafe extern "C" fn pa_sdiv128(_ctx: *mut JitContext, _lo: u64, _hi: u64, _div: u64) {
    // SAFETY: preserves all GPRs and XMMs; checks `rdi != 0`, `rcx != 0`, sign-extension match,
    // and `!(lo == i64::MIN && div == -1)` before executing `idiv rcx` so `#DE` cannot occur.
    core::arch::naked_asm!(
        "test rdi, rdi",
        "jz 2f",
        "test rcx, rcx",
        "jz 3f",
        "push rax",
        "push rdx",
        "push r10",
        "mov r10, rsi",
        "sar r10, 63",
        "cmp r10, rdx",
        "jne 4f",
        "cmp rcx, -1",
        "jne 5f",
        "mov rax, 0x7fffffffffffffff",
        "not rax",
        "cmp rsi, rax",
        "je 6f",
        "5:",
        "mov rax, rsi",
        "idiv rcx",
        "mov [rdi + {ret_off}], rax",
        "mov [rdi + {hi_off}], rdx",
        "pop r10",
        "pop rdx",
        "pop rax",
        "ret",
        "6:",
        "pop r10",
        "pop rdx",
        "pop rax",
        "3:",
        "mov qword ptr [rdi + {ret_off}], 0",
        "mov dword ptr [rdi + {exit_off}], {bail}",
        "2:",
        "ret",
        "4:",
        "pop r10",
        "pop rdx",
        "pop rax",
        "jmp {slow}",
        ret_off = const shadow_frame_off::HELPER_RET,
        hi_off = const shadow_frame_off::PAIR_HI,
        exit_off = const ctx_off::EXIT_REASON,
        bail = const JitExitReason::BailoutToInterp as u32,
        slow = sym pa_sdiv128_slow,
    );
}

preserve_all_trampoline!(pa_mem_load, helper_mem_load, (ctx: *mut JitContext, addr: u64, size: u32));
preserve_all_trampoline!(pa_sdiv128_slow, helper_sdiv128, (ctx: *mut JitContext, lo: u64, hi: u64, div: u64));
preserve_all_trampoline!(pa_mem_store, helper_mem_store, (ctx: *mut JitContext, addr: u64, value: u64, size: u32));
preserve_all_trampoline!(pa_space_load, helper_space_load, (ctx: *mut JitContext, space: u32, addr: u64, size: u32));
preserve_all_trampoline!(pa_space_store, helper_space_store, (ctx: *mut JitContext, space: u32, addr: u64, value: u64, size: u32));
preserve_all_trampoline!(pa_shadow_load, helper_shadow_load, (ctx: *mut JitContext, addr: u64, size: u32));
preserve_all_trampoline!(pa_shadow_store, helper_shadow_store, (ctx: *mut JitContext, addr: u64, mask: u64, size: u32));
preserve_all_trampoline!(pa_mem_store_pair, helper_mem_store_pair, (ctx: *mut JitContext, addr: u64, lo: u64, hi: u64));
preserve_all_trampoline!(pa_zero_cache_line, helper_zero_cache_line, (ctx: *mut JitContext, addr: u64));
preserve_all_trampoline!(pa_mem_load_pair, helper_mem_load_pair, (ctx: *mut JitContext, addr: u64));
preserve_all_trampoline!(pa_mem_store_quad, helper_mem_store_quad, (ctx: *mut JitContext, addr: u64, w0: u64, w1: u64, w2: u64, w3: u64));
preserve_all_trampoline!(pa_mem_store_span, helper_mem_store_span, (ctx: *mut JitContext, addr: u64, src_unique: u32, byte_len: u32));
preserve_all_trampoline!(pa_csr_read, helper_csr_read, (ctx: *mut JitContext, space: u32, byte_offset: u64, size: u32));
preserve_all_trampoline!(pa_csr_write, helper_csr_write, (ctx: *mut JitContext, space: u32, byte_offset: u64, value: u64, size: u32));

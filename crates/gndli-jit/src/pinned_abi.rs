// SPDX-License-Identifier: MIT OR Apache-2.0
//! Canonical per-guest-ISA fixed register-pinning ABI (`PinnedGprAbi`) carried live in host
//! `CallConv::Tail` integer argument registers across chained native JIT edges:
//!
//! `(ctx_ptr, g0, g1, g2, g3, g4) -> u32`
//!
//! Fits strictly in host integer argument registers on BOTH `x86_64` `CallConv::Tail`
//! (`rdi, rsi, rdx, rcx, r8, r9`, return in `eax`) AND `aarch64` `CallConv::Tail`
//! (`x2, x3, x4, x5, x6, x7`, return in `w2`) with zero stack arguments across Linux, macOS,
//! and Windows.

use gndli_core::{ArchId, Endianness};
use gndli_sleigh::IsaInfo;

#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use crate::error::JitError;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use cit::{ExecutableSlabSlot, FunctionKind, JitPageArena, SlabPoolClass};

/// Number of hottest guest GPRs carried live in host `CallConv::Tail` register arguments
/// alongside `ctx_ptr`.
pub const PINNED_GPR_COUNT: usize = 5;

/// Canonical per-guest-ISA pinned-GPR ABI discriminant stored in `ShadowJitFrame::pinned_abi_id`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PinnedAbiId {
    /// Legacy 1-argument `(ctx_ptr) -> u32` ABI (shadow modes, standalone unit tests, other ISAs).
    #[default]
    None = 0,
    /// x86-64 guest carrying `(RSP, RAX, RDI, RSI, RDX)` live in host `CallConv::Tail` arg regs.
    X86_64 = 1,
    /// AArch64 guest carrying `(sp, x0, x1, x2, x30)` live in host `CallConv::Tail` arg regs.
    Aarch64 = 2,
    /// RISC-V 64 guest carrying `(sp, a0, a1, a2, ra)` live in host `CallConv::Tail` arg regs.
    Riscv64 = 3,
    /// ARM32 / Thumb guest carrying `(sp, r0, r1, r2, lr)` live in host `CallConv::Tail` arg regs.
    Arm32 = 4,
    /// x86-32 guest carrying `(ESP, EAX, ECX, EDX, EBX)` live in host `CallConv::Tail` arg regs.
    X86_32 = 5,
}

impl PinnedAbiId {
    /// Converts a raw `u8` discriminant into a [`PinnedAbiId`], defaulting unknown values to `None`.
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::X86_64,
            2 => Self::Aarch64,
            3 => Self::Riscv64,
            4 => Self::Arm32,
            5 => Self::X86_32,
            _ => Self::None,
        }
    }
}

/// Resolved per-guest-ISA pinned-GPR layout describing the `PINNED_GPR_COUNT` hottest guest GPRs
/// carried across all chained `CallConv::Tail` edges (`T2<->T2`, `T1<->T1`, `T1<->T2`, IBTC, RAS).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PinnedGprAbi {
    /// Canonical ABI discriminant (`PinnedAbiId::None` when disabled).
    pub id: PinnedAbiId,
    /// Byte width of each pinned guest GPR (`8` for 64-bit ISAs, `4` for 32-bit ISAs, `0` when off).
    pub reg_width: u8,
    /// Log2 byte width (`3` for 64-bit, `2` for 32-bit, `0` when off), matching Tier-2 `pin_shift`.
    pub pin_shift: u8,
    /// Exact guest `Register`-space byte offsets for `[g0, g1, g2, g3, g4]`.
    pub offsets: [u32; PINNED_GPR_COUNT],
    /// Minimum `regs_ptr` byte length required to load/flush all 5 pinned guest GPRs safely.
    pub min_regs_bytes: usize,
}

impl Default for PinnedGprAbi {
    fn default() -> Self {
        Self::NONE
    }
}

impl PinnedGprAbi {
    /// Disabled pinned-GPR ABI (legacy 1-argument `(ctx_ptr) -> u32` calling convention).
    pub const NONE: Self = Self {
        id: PinnedAbiId::None,
        reg_width: 0,
        pin_shift: 0,
        offsets: [0; PINNED_GPR_COUNT],
        min_regs_bytes: 0,
    };

    /// Resolves the canonical [`PinnedGprAbi`] for `isa` from its SLEIGH `RegisterMap`.
    ///
    /// Returns [`Self::NONE`] on big-endian or unsupported ISAs, or whenever any canonical
    /// register is missing, misaligned, wrong width, or overlaps another pinned register.
    #[must_use]
    pub fn for_isa(isa: &IsaInfo) -> Self {
        if isa.endian != Endianness::Little {
            return Self::NONE;
        }
        let (id, width, shift, names): (PinnedAbiId, u8, u8, [&[&str]; PINNED_GPR_COUNT]) =
            match isa.arch {
                ArchId::X86_64 if isa.addr_bits == 64 => (
                    PinnedAbiId::X86_64,
                    8,
                    3,
                    [
                        &["RSP", "rsp"],
                        &["RAX", "rax"],
                        &["RDI", "rdi"],
                        &["RSI", "rsi"],
                        &["RDX", "rdx"],
                    ],
                ),
                ArchId::Aarch64 if isa.addr_bits == 64 => (
                    PinnedAbiId::Aarch64,
                    8,
                    3,
                    [
                        &["sp", "SP"],
                        &["x0", "X0"],
                        &["x1", "X1"],
                        &["x2", "X2"],
                        &["x30", "X30", "lr", "LR"],
                    ],
                ),
                ArchId::Riscv64 if isa.addr_bits == 64 => (
                    PinnedAbiId::Riscv64,
                    8,
                    3,
                    [
                        &["sp", "x2"],
                        &["a0", "x10"],
                        &["a1", "x11"],
                        &["a2", "x12"],
                        &["ra", "x1"],
                    ],
                ),
                ArchId::Arm | ArchId::Thumb if isa.addr_bits == 32 => (
                    PinnedAbiId::Arm32,
                    4,
                    2,
                    [
                        &["sp", "r13", "SP"],
                        &["r0", "R0"],
                        &["r1", "R1"],
                        &["r2", "R2"],
                        &["lr", "r14", "LR"],
                    ],
                ),
                ArchId::X86 if isa.addr_bits == 32 => (
                    PinnedAbiId::X86_32,
                    4,
                    2,
                    [
                        &["ESP", "esp"],
                        &["EAX", "eax"],
                        &["ECX", "ecx"],
                        &["EDX", "edx"],
                        &["EBX", "ebx"],
                    ],
                ),
                _ => return Self::NONE,
            };

        let mut offsets = [0u32; PINNED_GPR_COUNT];
        let mut min_regs_bytes = 0usize;
        let width_u32 = u32::from(width);
        let width_u64 = u64::from(width);
        for (slot_idx, candidates) in names.iter().enumerate() {
            let Some(def) = candidates
                .iter()
                .find_map(|name| isa.registers.by_name(name))
            else {
                return Self::NONE;
            };
            if def.size != width_u32 || !def.offset.is_multiple_of(width_u64) {
                return Self::NONE;
            }
            let Ok(off_u32) = u32::try_from(def.offset) else {
                return Self::NONE;
            };
            if off_u32 > (i32::MAX as u32) - width_u32 {
                return Self::NONE;
            }
            if offsets[..slot_idx].contains(&off_u32) {
                return Self::NONE;
            }
            offsets[slot_idx] = off_u32;
            min_regs_bytes = min_regs_bytes.max((off_u32 as usize) + (width as usize));
        }

        Self {
            id,
            reg_width: width,
            pin_shift: shift,
            offsets,
            min_regs_bytes,
        }
    }

    /// Returns `true` when cross-block 5-GPR register pinning is enabled.
    #[inline]
    #[must_use]
    pub const fn is_active(&self) -> bool {
        !matches!(self.id, PinnedAbiId::None)
    }

    /// Returns the aligned bucket index (`offset >> pin_shift`) for pinned slot `idx`.
    #[inline]
    #[must_use]
    pub const fn bucket(&self, idx: usize) -> u32 {
        self.offsets[idx] >> self.pin_shift
    }

    /// Returns the slot index `0..PINNED_GPR_COUNT` matching aligned bucket `q`, if any.
    #[inline]
    #[must_use]
    pub fn find_bucket(&self, q: u32) -> Option<usize> {
        if !self.is_active() {
            return None;
        }
        let target_off = q << self.pin_shift;
        self.offsets.iter().position(|&off| off == target_off)
    }

    /// Returns `Some((slot_idx, lane_offset))` when `[offset, offset + size)` lies wholly within
    /// pinned slot `slot_idx`.
    #[inline]
    #[must_use]
    pub fn find_containing_slot(&self, offset: u32, size: u8) -> Option<(usize, u8)> {
        if !self.is_active() || size == 0 {
            return None;
        }
        let end = offset.checked_add(u32::from(size))?;
        let width = u32::from(self.reg_width);
        for (idx, &slot_off) in self.offsets.iter().enumerate() {
            if offset >= slot_off && end <= slot_off + width {
                return Some((idx, (offset - slot_off) as u8));
            }
        }
        None
    }

    /// Returns `true` when `[offset, offset + size)` overlaps any pinned slot but crosses outside
    /// that slot's byte boundaries (straddling access requiring spill/reload).
    #[inline]
    #[must_use]
    pub fn straddles_any_slot(&self, offset: u32, size: u8) -> bool {
        if !self.is_active() || size == 0 {
            return false;
        }
        let end = offset.saturating_add(u32::from(size));
        let width = u32::from(self.reg_width);
        for &slot_off in &self.offsets {
            let slot_end = slot_off + width;
            if offset < slot_end && slot_off < end && !(offset >= slot_off && end <= slot_end) {
                return true;
            }
        }
        false
    }
}

/// Builds the shared `x86_64` unchained exit-stub flush trampoline for `abi`.
///
/// Called via tail-jump (`jmp [rdi + shadow_frame_off::PINNED_EXIT_TRAMP]`) from an unchained
/// direct-chain exit stub with `(rdi = ctx, rsi = g0, rdx = g1, rcx = g2, r8 = g3, r9 = g4)`.
/// Stores all 5 pinned GPRs back to `ctx.regs_ptr`, writes `JitExitReason::NextBlock` (`0`) to
/// `ctx.exit_reason`, and returns `0` in `eax`.
#[cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]
pub(crate) fn build_pinned_exit_trampoline(
    arena: &JitPageArena,
    abi: PinnedGprAbi,
) -> Result<ExecutableSlabSlot, JitError> {
    use crate::abi::ctx_off;
    use crate::x86_asm::{Reg, X64Asm};

    let mut asm = X64Asm::with_capacity(64);
    if abi.is_active() {
        let regs = [Reg::Rsi, Reg::Rdx, Reg::Rcx, Reg::R8, Reg::R9];
        asm.load_u(Reg::Rax, Reg::Rdi, ctx_off::REGS_PTR as i32, 8);
        for (idx, &src) in regs.iter().enumerate() {
            asm.store_u(Reg::Rax, abi.offsets[idx] as i32, src, abi.reg_width);
        }
    }
    asm.xor_r32(Reg::Rax, Reg::Rax);
    asm.store_u(Reg::Rdi, ctx_off::EXIT_REASON as i32, Reg::Rax, 4);
    asm.ret();
    let bytes = asm
        .finish()
        .map_err(|reason| JitError::Arena(reason.to_string()))?;
    arena
        .alloc_exec_typed_in_class(&bytes, FunctionKind::RuntimeHelper, SlabPoolClass::Cold)
        .map_err(|err| JitError::Arena(err.to_string()))
}

/// Builds the shared `aarch64` unchained exit-stub flush trampoline for `abi`.
///
/// Called via tail-jump (`ldr x16, [x2, #PINNED_EXIT_TRAMP]; br x16`) from an unchained
/// direct-chain exit stub under Cranelift `CallConv::Tail`
/// `(x2 = ctx, x3 = g0, x4 = g1, x5 = g2, x6 = g3, x7 = g4)`.
/// Stores all 5 pinned GPRs back to `ctx.regs_ptr`, writes `JitExitReason::NextBlock` (`0`) to
/// `ctx.exit_reason`, and returns `0` in `w2`.
#[cfg(all(
    feature = "cit-runtime",
    target_arch = "aarch64",
    not(target_family = "wasm")
))]
pub(crate) fn build_pinned_exit_trampoline(
    arena: &JitPageArena,
    abi: PinnedGprAbi,
) -> Result<ExecutableSlabSlot, JitError> {
    let bytes = encode_a64_pinned_exit_trampoline(abi)?;
    arena
        .alloc_exec_typed_in_class(&bytes, FunctionKind::RuntimeHelper, SlabPoolClass::Cold)
        .map_err(|err| JitError::Arena(err.to_string()))
}

/// Encodes the AArch64 `CallConv::Tail` unchained exit-stub flush trampoline bytes (callable on
/// all non-Wasm hosts so cross-host unit tests can assemble and emulate it via `gndli-emu`).
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub fn encode_a64_pinned_exit_trampoline(abi: PinnedGprAbi) -> Result<Vec<u8>, JitError> {
    use crate::a64_asm::{A64Asm, MemWidth, Reg64};
    use crate::abi::ctx_off;
    use crate::tier1_a64::emit_store_off;

    let mut asm = A64Asm::with_capacity(64);
    if abi.is_active() {
        let width = if abi.reg_width == 4 {
            MemWidth::B4
        } else {
            MemWidth::B8
        };
        let regs = [Reg64::X3, Reg64::X4, Reg64::X5, Reg64::X6, Reg64::X7];
        asm.ldr_u(Reg64::X9, Reg64::X2, ctx_off::REGS_PTR as u32, MemWidth::B8);
        for (idx, &src) in regs.iter().enumerate() {
            emit_store_off(&mut asm, src, Reg64::X9, abi.offsets[idx], width);
        }
    }
    asm.str_u(
        Reg64::Xzr,
        Reg64::X2,
        ctx_off::EXIT_REASON as u32,
        MemWidth::B4,
    );
    asm.movz(Reg64::X2, 0, 0);
    asm.ret();
    asm.finish()
        .map_err(|reason| JitError::Arena(reason.to_string()))
}

/// Fallback stub on host architectures without native `CallConv::Tail` chaining.
#[cfg(all(
    feature = "cit-runtime",
    not(target_family = "wasm"),
    not(any(target_arch = "x86_64", target_arch = "aarch64"))
))]
pub(crate) fn build_pinned_exit_trampoline(
    _arena: &JitPageArena,
    _abi: PinnedGprAbi,
) -> Result<ExecutableSlabSlot, JitError> {
    Err(JitError::Arena(
        "pinned exit trampoline unsupported on this host".to_string(),
    ))
}

/// Loads the `PINNED_GPR_COUNT` canonical guest GPRs from `frame.ctx.regs_ptr` according to
/// `frame.pinned_reg_offsets` and `frame.pinned_reg_width`.
///
/// # Safety
/// Caller guarantees `frame.ctx.regs_ptr` is valid and readable for `frame.ctx.regs_len` bytes,
/// and `frame.pinned_reg_width` is `4` or `8`.
#[cfg(all(
    feature = "cit-runtime",
    not(target_family = "wasm"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
// SAFETY: contract documented in the `# Safety` section above; callers uphold it.
#[inline]
unsafe fn load_pinned_gprs(frame: &crate::abi::ShadowJitFrame) -> [u64; PINNED_GPR_COUNT] {
    let regs_ptr = frame.ctx.regs_ptr;
    let regs_len = frame.ctx.regs_len;
    let width = usize::from(frame.pinned_reg_width);
    let mut vals = [0u64; PINNED_GPR_COUNT];
    if regs_ptr.is_null() || (width != 4 && width != 8) {
        return vals;
    }
    for (idx, &off) in frame.pinned_reg_offsets.iter().enumerate() {
        let off_usize = off as usize;
        // `JitEngine` always sizes `regs` to `>= PinnedGprAbi::min_regs_bytes` before entry, so an
        // out-of-range slot means the `min_regs` invariant was broken upstream.
        debug_assert!(
            off_usize.saturating_add(width) <= regs_len,
            "pinned GPR slot {idx} at {off_usize} exceeds regs_len {regs_len}"
        );
        if off_usize.saturating_add(width) <= regs_len {
            // SAFETY: bounds checked `off_usize + width <= regs_len` on live `regs_ptr`.
            vals[idx] = unsafe {
                if width == 8 {
                    u64::from_le(core::ptr::read_unaligned(
                        regs_ptr.add(off_usize).cast::<u64>(),
                    ))
                } else {
                    u64::from(u32::from_le(core::ptr::read_unaligned(
                        regs_ptr.add(off_usize).cast::<u32>(),
                    )))
                }
            };
        }
    }
    vals
}

/// Invokes a native JIT entry point, bridging both legacy 1-arg `(ctx) -> u32` blocks (shadow
/// modes, standalone tests) and unified `CallConv::Tail` 5-GPR pinned blocks
/// `(ctx, g0, g1, g2, g3, g4) -> u32` on `aarch64` (Linux and `aarch64-apple-darwin`).
///
/// # Safety
/// `entry_fn` must be a live executable entry verified via `CPT64` whose compiled ABI matches
/// `frame.pinned_abi_id` (and `CallConv::Tail` for `Tier1`/`Tier2` on `aarch64` Unix). `ctx` must
/// point to offset `0` of a live [`crate::abi::ShadowJitFrame`] with full-frame provenance.
#[cfg(all(
    feature = "cit-runtime",
    target_arch = "aarch64",
    not(target_os = "windows"),
    not(target_family = "wasm")
))]
// SAFETY: contract documented in the `# Safety` section above; callers uphold it.
#[inline]
pub(crate) unsafe fn invoke_jit_entry(
    entry_fn: crate::abi::JitEntryFn,
    tier: crate::tiering::ExecTier,
    ctx: *mut crate::abi::JitContext,
) -> u32 {
    // SAFETY: `ctx` sits at offset `0` of a live `ShadowJitFrame`.
    let frame = unsafe { &mut *ctx.cast::<crate::abi::ShadowJitFrame>() };
    if frame.pinned_abi_id != (PinnedAbiId::None as u8) {
        let initial_budget = frame.ctx.icount_budget;
        // SAFETY: `frame.ctx.regs_ptr` is valid for `frame.ctx.regs_len` bytes.
        let g = unsafe { load_pinned_gprs(frame) };
        let mut x2_val: usize = ctx.addr();
        // SAFETY: Cranelift 0.138 `CallConv::Tail` (and unified Tier-1 A64 Tail) passes
        // `(ctx, g0..g4)` in `x2..x7`, returns `exit_reason` in `w2`, and preserves AAPCS64
        // callee-saved registers.
        unsafe {
            core::arch::asm!(
                "blr {entry}",
                entry = in(reg) (entry_fn as usize),
                inout("x2") x2_val,
                in("x3") g[0],
                in("x4") g[1],
                in("x5") g[2],
                in("x6") g[3],
                in("x7") g[4],
                clobber_abi("C"),
            );
        }
        frame.ctx.insns_executed = initial_budget.saturating_sub(frame.ctx.icount_budget);
        return x2_val as u32;
    }
    if matches!(
        tier,
        crate::tiering::ExecTier::Tier1 | crate::tiering::ExecTier::Tier2
    ) {
        let mut x2_val: usize = ctx.addr();
        // SAFETY: Cranelift 0.138 `CallConv::Tail` (and unified Tier-1 A64 Tail) passes arg 0 in
        // `x2`, returns result 0 in `w2`, and preserves AAPCS64 callee-saved registers.
        unsafe {
            core::arch::asm!(
                "blr {entry}",
                entry = in(reg) (entry_fn as usize),
                inout("x2") x2_val,
                clobber_abi("C"),
            );
        }
        return x2_val as u32;
    }
    // SAFETY: Non-Tail entries obey the standard C ABI.
    unsafe { entry_fn(ctx) }
}

/// Invokes a native JIT entry point on `x86_64` (Linux, macOS, and Windows), bridging both
/// legacy 1-arg `(ctx) -> u32` blocks and unified `CallConv::Tail` 5-GPR pinned blocks
/// `(ctx, g0, g1, g2, g3, g4) -> u32` (`rdi, rsi, rdx, rcx, r8, r9 -> eax`).
///
/// # Safety
/// Same contract as the `aarch64` variant above.
#[cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]
// SAFETY: contract documented in the `# Safety` section above; callers uphold it.
#[inline]
pub(crate) unsafe fn invoke_jit_entry(
    entry_fn: crate::abi::JitEntryFn,
    _tier: crate::tiering::ExecTier,
    ctx: *mut crate::abi::JitContext,
) -> u32 {
    // SAFETY: `ctx` sits at offset `0` of a live `ShadowJitFrame`.
    let frame = unsafe { &mut *ctx.cast::<crate::abi::ShadowJitFrame>() };
    if frame.pinned_abi_id != (PinnedAbiId::None as u8) {
        let initial_budget = frame.ctx.icount_budget;
        // SAFETY: `frame.ctx.regs_ptr` is valid for `frame.ctx.regs_len` bytes.
        let g = unsafe { load_pinned_gprs(frame) };
        #[cfg(not(target_os = "windows"))]
        let ret = {
            type PinnedTailFn =
                unsafe extern "C" fn(*mut crate::abi::JitContext, u64, u64, u64, u64, u64) -> u32;
            // SAFETY: On `x86_64` Unix, `extern "C"` matches Cranelift `CallConv::Tail`
            // (`rdi, rsi, rdx, rcx, r8, r9 -> eax`, SysV callee-saved regs).
            let f: PinnedTailFn =
                unsafe { core::mem::transmute::<crate::abi::JitEntryFn, PinnedTailFn>(entry_fn) };
            // SAFETY: `f` is a live `CallConv::Tail` pinned entry (caller contract) and `ctx`
            // points to a live `ShadowJitFrame`; `g` holds the 5 canonical guest GPR values.
            unsafe { f(ctx, g[0], g[1], g[2], g[3], g[4]) }
        };
        #[cfg(target_os = "windows")]
        let ret = {
            type PinnedTailFn = unsafe extern "sysv64" fn(
                *mut crate::abi::JitContext,
                u64,
                u64,
                u64,
                u64,
                u64,
            ) -> u32;
            // SAFETY: Cranelift `CallConv::Tail` on `x86_64` uses SysV arg regs
            // (`rdi, rsi, rdx, rcx, r8, r9 -> eax`) on all OSes including Windows.
            let f: PinnedTailFn =
                unsafe { core::mem::transmute::<crate::abi::JitEntryFn, PinnedTailFn>(entry_fn) };
            // SAFETY: `f` is a live `CallConv::Tail` pinned entry (caller contract) and `ctx`
            // points to a live `ShadowJitFrame`; `g` holds the 5 canonical guest GPR values.
            unsafe { f(ctx, g[0], g[1], g[2], g[3], g[4]) }
        };
        frame.ctx.insns_executed = initial_budget.saturating_sub(frame.ctx.icount_budget);
        return ret;
    }
    // SAFETY: Caller upholds the legacy 1-arg `JitEntryFn` C-ABI contract.
    unsafe { entry_fn(ctx) }
}

/// Fallback JIT entry invocation on non-`x86_64`/non-`aarch64` native hosts.
///
/// # Safety
/// Caller upholds the `JitEntryFn` C-ABI contract.
#[cfg(all(
    feature = "cit-runtime",
    not(target_family = "wasm"),
    not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", not(target_os = "windows"))
    ))
))]
// SAFETY: contract documented in the `# Safety` section above; callers uphold it.
#[inline]
pub(crate) unsafe fn invoke_jit_entry(
    entry_fn: crate::abi::JitEntryFn,
    _tier: crate::tiering::ExecTier,
    ctx: *mut crate::abi::JitContext,
) -> u32 {
    // SAFETY: Caller upholds the `JitEntryFn` C-ABI contract.
    unsafe { entry_fn(ctx) }
}

// --- Tier-1 x86_64 pinned-GPR & hugepage-TLB emission helpers ---

/// Flushes all 5 `PinnedGprAbi` guest GPRs (`Rbx`, `R15`, `[rsp + pin_offs[0..3]]`) to
/// `[R13 + abi.offsets[0..5]]` using `Rcx` as scratch (preserves `Rax`, `R12..R15`, `Rbx`).
#[cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]
pub(crate) fn emit_x86_pinned_flush_all(
    asm: &mut crate::x86_asm::X64Asm,
    abi: PinnedGprAbi,
    pin_offs: [i32; 3],
) {
    use crate::x86_asm::Reg;

    if !abi.is_active() {
        return;
    }
    let w = abi.reg_width;
    asm.store_u(Reg::R13, abi.offsets[0] as i32, Reg::Rbx, w);
    asm.store_u(Reg::R13, abi.offsets[1] as i32, Reg::R15, w);
    for (i, &stk_off) in pin_offs.iter().enumerate() {
        asm.load_u(Reg::Rcx, Reg::Rsp, stk_off, w);
        asm.store_u(Reg::R13, abi.offsets[i + 2] as i32, Reg::Rcx, w);
    }
}

/// Reloads all 5 `PinnedGprAbi` guest GPRs from `[R13 + abi.offsets[0..5]]` into
/// `Rbx`, `R15`, and `[rsp + pin_offs[0..3]]` (uses `Rcx` as scratch).
#[cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]
pub(crate) fn emit_x86_pinned_reload_all(
    asm: &mut crate::x86_asm::X64Asm,
    abi: PinnedGprAbi,
    pin_offs: [i32; 3],
) {
    use crate::x86_asm::Reg;

    if !abi.is_active() {
        return;
    }
    let w = abi.reg_width;
    asm.load_u(Reg::Rbx, Reg::R13, abi.offsets[0] as i32, w);
    asm.load_u(Reg::R15, Reg::R13, abi.offsets[1] as i32, w);
    for (i, &stk_off) in pin_offs.iter().enumerate() {
        asm.load_u(Reg::Rcx, Reg::R13, abi.offsets[i + 2] as i32, w);
        asm.store_u(Reg::Rsp, stk_off, Reg::Rcx, 8);
    }
}

/// Populates `x86_64` `CallConv::Tail` argument registers `(Rdi, Rsi, Rdx, Rcx, R8, R9)` from
/// Tier-1's frame before `emit_epilogue_pops` + tail-jump (preserves `R10`/`R11`).
#[cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]
pub(crate) fn emit_x86_pinned_tail_args(
    asm: &mut crate::x86_asm::X64Asm,
    abi: PinnedGprAbi,
    pin_offs: [i32; 3],
) {
    use crate::x86_asm::Reg;

    asm.mov_rr(Reg::Rdi, Reg::R12);
    if !abi.is_active() {
        return;
    }
    let w = abi.reg_width;
    asm.mov_rr(Reg::Rsi, Reg::Rbx);
    asm.mov_rr(Reg::Rdx, Reg::R15);
    asm.load_u(Reg::Rcx, Reg::Rsp, pin_offs[0], w);
    asm.load_u(Reg::R8, Reg::Rsp, pin_offs[1], w);
    asm.load_u(Reg::R9, Reg::Rsp, pin_offs[2], w);
}

/// Synchronizes `ctx.insns_executed = (counter_end_ticks - base_counter_ticks) - icount_budget`
/// before calling `helper_call_other_inline` when running under `PinnedGprAbi` budget-only commits.
#[cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]
pub(crate) fn emit_x86_sync_insns_for_callother(asm: &mut crate::x86_asm::X64Asm) {
    use crate::abi::{ctx_off, shadow_frame_off};
    use crate::x86_asm::Reg;

    asm.load_u(
        Reg::Rax,
        Reg::R12,
        shadow_frame_off::COUNTER_END_TICKS as i32,
        8,
    );
    asm.load_u(
        Reg::Rdx,
        Reg::R12,
        shadow_frame_off::BASE_COUNTER_TICKS as i32,
        8,
    );
    asm.sub_rr(Reg::Rax, Reg::Rdx);
    asm.load_u(Reg::Rdx, Reg::R12, ctx_off::ICOUNT_BUDGET as i32, 8);
    asm.sub_rr(Reg::Rax, Reg::Rdx);
    asm.store_u(Reg::R12, ctx_off::INSNS_EXECUTED as i32, Reg::Rax, 8);
}

/// Cold hugepage-TLB fallback probe on `x86_64` when the 4 KiB TLB tag mismatches.
///
/// Expects `Rsi = guest_addr`, clobbers `Rdx, Rcx, R8`. On hit, leaves `Rdx = host_addr`; on
/// miss, branches to `slow_lbl`.
#[cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]
pub(crate) fn emit_x86_probe_huge_tlb_rsi(
    asm: &mut crate::x86_asm::X64Asm,
    huge_ptr_off: i32,
    huge_shift: u8,
    slow_lbl: crate::x86_asm::Label,
) {
    use crate::abi::{shadow_frame_off, tlb_off};
    use crate::x86_asm::{Cc, Reg};

    asm.load_u(Reg::Rdx, Reg::R12, huge_ptr_off, 8);
    asm.test_rr(Reg::Rdx, Reg::Rdx);
    asm.jcc(Cc::E, slow_lbl);
    asm.mov_rr(Reg::Rcx, Reg::Rsi);
    asm.shr_imm(Reg::Rcx, huge_shift);
    asm.load_u(Reg::R8, Reg::R12, shadow_frame_off::HUGE_TLB_MASK as i32, 8);
    asm.and_rr(Reg::Rcx, Reg::R8);
    asm.shl_imm(Reg::Rcx, 4);
    asm.add_rr(Reg::Rdx, Reg::Rcx);
    asm.mov_rr(Reg::R8, Reg::Rsi);
    let huge_tag_mask = !((1u64 << u32::from(huge_shift)) - 1);
    asm.and_ri(Reg::R8, huge_tag_mask as i32);
    asm.cmp_m64_r(Reg::Rdx, tlb_off::TAG as i32, Reg::R8);
    asm.jcc(Cc::Ne, slow_lbl);
    asm.load_u(Reg::Rdx, Reg::Rdx, tlb_off::ADDEND as i32, 8);
    asm.add_rr(Reg::Rdx, Reg::Rsi);
}

// --- Tier-1 AArch64 pinned-GPR & hugepage-TLB emission helpers (cross-host testable) ---

/// Callee-saved AArch64 host registers holding `PinnedGprAbi` slots `g0..g4` live across blocks.
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) const A64_PIN_REGS: [crate::a64_asm::Reg64; PINNED_GPR_COUNT] = [
    crate::a64_asm::Reg64::X23,
    crate::a64_asm::Reg64::X24,
    crate::a64_asm::Reg64::X25,
    crate::a64_asm::Reg64::X26,
    crate::a64_asm::Reg64::X27,
];

/// Optional 6th callee-saved AArch64 register caching the hottest non-ABI guest GPR in a block.
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) const A64_EXTRA_PIN_REG: crate::a64_asm::Reg64 = crate::a64_asm::Reg64::X28;

/// AArch64 Tier-1 pin context describing both cross-block `PinnedGprAbi` (`X23..=X27`) and
/// optional intra-block extra hot GPR caching (`X28`).
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct A64PinCtx {
    pub(crate) abi: PinnedGprAbi,
    pub(crate) extra_reg: Option<(u32, u8)>,
}

#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
impl A64PinCtx {
    pub(crate) const NONE: Self = Self {
        abi: PinnedGprAbi::NONE,
        extra_reg: None,
    };

    #[inline]
    pub(crate) fn find_containing(
        &self,
        offset: u32,
        size: u8,
    ) -> Option<(crate::a64_asm::Reg64, u8, u8)> {
        if let Some((slot_idx, lane_off)) = self.abi.find_containing_slot(offset, size) {
            return Some((A64_PIN_REGS[slot_idx], lane_off, self.abi.reg_width));
        }
        if let Some((extra_off, extra_w)) = self.extra_reg
            && size > 0
            && let Some(end) = offset.checked_add(u32::from(size))
            && offset >= extra_off
            && end <= extra_off + u32::from(extra_w)
        {
            return Some((A64_EXTRA_PIN_REG, (offset - extra_off) as u8, extra_w));
        }
        None
    }

    #[inline]
    pub(crate) fn straddles_any(&self, offset: u32, size: u8) -> bool {
        if self.abi.straddles_any_slot(offset, size) {
            return true;
        }
        if let Some((extra_off, extra_w)) = self.extra_reg
            && size > 0
        {
            let end = offset.saturating_add(u32::from(size));
            let slot_end = extra_off + u32::from(extra_w);
            if offset < slot_end && extra_off < end && !(offset >= extra_off && end <= slot_end) {
                return true;
            }
        }
        false
    }
}

/// Selects the hottest aligned `reg_width`-byte non-ABI guest GPR in `opt` (accessed `>= 3`
/// times without straddling) for intra-block caching in `X28`.
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) fn select_a64_extra_pin_reg(
    opt: &crate::pcode_opt::OptBlock,
    abi: PinnedGprAbi,
) -> Option<(u32, u8)> {
    use crate::pcode_opt::{OptDest, OptInstKind, OptOp, OptOperand};

    if !abi.is_active() {
        return None;
    }
    let width = abi.reg_width;
    let width_u32 = u32::from(width);
    let mut counts: [(u32, u32); 16] = [(u32::MAX, 0); 16];
    let mut n_entries = 0usize;
    let mut straddled: [u32; 8] = [u32::MAX; 8];
    let mut n_straddled = 0usize;

    let mut record = |off: u32, sz: u8| {
        if sz == 0 || abi.find_containing_slot(off, sz).is_some() {
            return;
        }
        let aligned = off & !(width_u32 - 1);
        let end = off.saturating_add(u32::from(sz));
        if end > aligned + width_u32 {
            if n_straddled < straddled.len() {
                straddled[n_straddled] = aligned;
                n_straddled += 1;
            }
            return;
        }
        if (aligned as usize) + (width as usize) > opt.min_regs_bytes {
            return;
        }
        for entry in &mut counts[..n_entries] {
            if entry.0 == aligned {
                entry.1 = entry.1.saturating_add(1);
                return;
            }
        }
        if n_entries < counts.len() {
            counts[n_entries] = (aligned, 1);
            n_entries += 1;
        }
    };
    for inst in &opt.insts {
        let OptInstKind::Ops { ops, .. } = &inst.kind else {
            continue;
        };
        for &op in ops {
            let mut ops_arr: [Option<OptOperand>; 3] = [None; 3];
            let mut dsts_arr: [Option<OptDest>; 2] = [None; 2];
            match op {
                OptOp::Alu { dst, lhs, rhs, .. } => {
                    ops_arr[0] = Some(lhs);
                    ops_arr[1] = rhs;
                    dsts_arr[0] = Some(dst);
                }
                OptOp::SubPiece { dst, src, .. } => {
                    ops_arr[0] = Some(src);
                    dsts_arr[0] = Some(dst);
                }
                OptOp::LoadRam { dst, addr } | OptOp::LoadSpace { dst, addr, .. } => {
                    ops_arr[0] = Some(addr);
                    dsts_arr[0] = Some(dst);
                }
                OptOp::StoreRam { addr, val } | OptOp::StoreSpace { addr, val, .. } => {
                    ops_arr[0] = Some(addr);
                    ops_arr[1] = Some(val);
                }
                OptOp::LoadRamPair {
                    addr,
                    dst_lo,
                    dst_hi,
                } => {
                    ops_arr[0] = Some(addr);
                    dsts_arr[0] = Some(dst_lo);
                    dsts_arr[1] = Some(dst_hi);
                }
                OptOp::StoreRamPair { addr, lo, hi } => {
                    ops_arr[0] = Some(addr);
                    ops_arr[1] = Some(lo);
                    ops_arr[2] = Some(hi);
                }
                OptOp::CBranch { cond, .. } | OptOp::BailIfNonZero { cond } => {
                    ops_arr[0] = Some(cond);
                }
                OptOp::BranchInd { target } => {
                    ops_arr[0] = Some(target);
                }
                _ => {}
            }
            for item in ops_arr.into_iter().flatten() {
                if let OptOperand::Reg { offset, size } = item {
                    record(offset, size);
                }
            }
            for item in dsts_arr.into_iter().flatten() {
                if let OptDest::Reg { offset, size } = item {
                    record(offset, size);
                }
            }
        }
    }

    let mut best: Option<(u32, u32)> = None;
    for &(off, cnt) in &counts[..n_entries] {
        if cnt < 3 || straddled[..n_straddled].contains(&off) {
            continue;
        }
        if best.is_none_or(|(_, bc)| cnt > bc) {
            best = Some((off, cnt));
        }
    }
    best.map(|(off, _)| (off, width))
}

/// Flushes all active AArch64 Tier-1 pinned GPRs (`X23..=X27`, plus `X28` if active) to `REG_REGS`.
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) fn emit_a64_pinned_flush_all(asm: &mut crate::a64_asm::A64Asm, pin: A64PinCtx) {
    use crate::a64_asm::MemWidth;
    use crate::tier1_a64::{REG_REGS, emit_store_off};

    if pin.abi.is_active() {
        let w = if pin.abi.reg_width == 4 {
            MemWidth::B4
        } else {
            MemWidth::B8
        };
        for (idx, &reg) in A64_PIN_REGS.iter().enumerate() {
            emit_store_off(asm, reg, REG_REGS, pin.abi.offsets[idx], w);
        }
    }
    emit_a64_flush_extra_only(asm, pin);
}

/// Flushes only the intra-block extra hot GPR (`X28`) before a chained tail-jump.
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) fn emit_a64_flush_extra_only(asm: &mut crate::a64_asm::A64Asm, pin: A64PinCtx) {
    use crate::a64_asm::MemWidth;
    use crate::tier1_a64::{REG_REGS, emit_store_off};

    if let Some((off, width)) = pin.extra_reg {
        let w = if width == 4 {
            MemWidth::B4
        } else {
            MemWidth::B8
        };
        emit_store_off(asm, A64_EXTRA_PIN_REG, REG_REGS, off, w);
    }
}

/// Reloads all active AArch64 Tier-1 pinned GPRs (`X23..=X27`, plus `X28`) from `REG_REGS`.
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) fn emit_a64_pinned_reload_all(asm: &mut crate::a64_asm::A64Asm, pin: A64PinCtx) {
    use crate::a64_asm::MemWidth;
    use crate::tier1_a64::{REG_REGS, emit_load_off};

    if pin.abi.is_active() {
        let w = if pin.abi.reg_width == 4 {
            MemWidth::B4
        } else {
            MemWidth::B8
        };
        for (idx, &reg) in A64_PIN_REGS.iter().enumerate() {
            emit_load_off(asm, reg, REG_REGS, pin.abi.offsets[idx], w);
        }
    }
    if let Some((off, width)) = pin.extra_reg {
        let w = if width == 4 {
            MemWidth::B4
        } else {
            MemWidth::B8
        };
        emit_load_off(asm, A64_EXTRA_PIN_REG, REG_REGS, off, w);
    }
}

/// Synchronizes `ctx.insns_executed = (counter_end_ticks - base_counter_ticks) - icount_budget`
/// before calling `helper_call_other_inline` on AArch64 Tier-1 `PinnedGprAbi`.
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) fn emit_a64_sync_insns_for_callother(asm: &mut crate::a64_asm::A64Asm) {
    use crate::a64_asm::MemWidth;
    use crate::abi::{ctx_off, shadow_frame_off};
    use crate::tier1_a64::{REG_CTX, SCR_A, SCR_B};

    asm.ldr_u(
        SCR_A,
        REG_CTX,
        shadow_frame_off::COUNTER_END_TICKS as u32,
        MemWidth::B8,
    );
    asm.ldr_u(
        SCR_B,
        REG_CTX,
        shadow_frame_off::BASE_COUNTER_TICKS as u32,
        MemWidth::B8,
    );
    asm.sub(SCR_A, SCR_A, SCR_B);
    asm.ldr_u(SCR_B, REG_CTX, ctx_off::ICOUNT_BUDGET as u32, MemWidth::B8);
    asm.sub(SCR_A, SCR_A, SCR_B);
    asm.str_u(SCR_A, REG_CTX, ctx_off::INSNS_EXECUTED as u32, MemWidth::B8);
}

/// Cold hugepage-TLB fallback probe on AArch64 when the 4 KiB TLB tag mismatches.
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) fn emit_a64_probe_huge_tlb(
    asm: &mut crate::a64_asm::A64Asm,
    addr_reg: crate::a64_asm::Reg64,
    huge_ptr_off: u32,
    huge_shift: u8,
    slow_lbl: crate::a64_asm::Label,
) {
    use crate::a64_asm::{Cond, MemWidth};
    use crate::abi::{shadow_frame_off, tlb_off};
    use crate::tier1_a64::{REG_CTX, SCR_C, SCR_D, SCR_E};

    asm.ldr_u(SCR_C, REG_CTX, huge_ptr_off, MemWidth::B8);
    asm.cbz(SCR_C, slow_lbl);
    asm.lsr_imm(SCR_D, addr_reg, huge_shift);
    asm.ldr_u(
        SCR_E,
        REG_CTX,
        shadow_frame_off::HUGE_TLB_MASK as u32,
        MemWidth::B8,
    );
    asm.and(SCR_D, SCR_D, SCR_E);
    asm.lsl_imm(SCR_D, SCR_D, 4);
    asm.add(SCR_C, SCR_C, SCR_D);
    let huge_tag_mask = !((1u64 << u32::from(huge_shift)) - 1);
    if !asm.try_and_imm(SCR_D, addr_reg, huge_tag_mask) {
        asm.mov_imm64(SCR_E, huge_tag_mask);
        asm.and(SCR_D, addr_reg, SCR_E);
    }
    asm.ldr_u(SCR_E, SCR_C, tlb_off::TAG as u32, MemWidth::B8);
    asm.cmp(SCR_E, SCR_D);
    asm.b_cond(Cond::Ne, slow_lbl);
    asm.ldr_u(SCR_C, SCR_C, tlb_off::ADDEND as u32, MemWidth::B8);
    asm.add(SCR_C, SCR_C, addr_reg);
}

/// Emits the standalone AArch64 breakpoint hook trampoline for `hook_addr`.
///
/// Preserves AAPCS64 callee-saved state (`x19..=x28`, including all pinned GPRs) and `x0`, invokes
/// `hook_addr(ctx)` via `BLR x16`, stores the returned `u32` [`crate::abi::JitExitReason`] into
/// `ctx.exit_reason`, and returns to the patched hook site.
// PUBLIC-SDK: Cross-host AArch64 breakpoint trampoline encoder re-exported via `tier1_a64`.
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub fn encode_a64_bp_trampoline(hook_addr: u64) -> Result<Vec<u8>, JitError> {
    use crate::a64_asm::{A64Asm, MemWidth, Reg64};
    use crate::abi::ctx_off;

    const TRAMP_FRAME_BYTES: i32 = 32;
    const TRAMP_SAVED_CTX_OFF: u32 = 16;
    const TRAMP_CAPACITY_BYTES: usize = 48;

    let mut asm = A64Asm::with_capacity(TRAMP_CAPACITY_BYTES);
    asm.stp_pre(Reg64::X29, Reg64::X30, Reg64::Sp, -TRAMP_FRAME_BYTES);
    asm.mov(Reg64::X29, Reg64::Sp);
    asm.str_u(Reg64::X0, Reg64::Sp, TRAMP_SAVED_CTX_OFF, MemWidth::B8);
    asm.mov_imm64(Reg64::X16, hook_addr);
    asm.blr(Reg64::X16);
    asm.ldr_u(Reg64::X16, Reg64::Sp, TRAMP_SAVED_CTX_OFF, MemWidth::B8);
    asm.str_u(
        Reg64::X0,
        Reg64::X16,
        ctx_off::EXIT_REASON as u32,
        MemWidth::B4,
    );
    asm.ldp_post(Reg64::X29, Reg64::X30, Reg64::Sp, TRAMP_FRAME_BYTES);
    asm.ret();
    asm.finish()
        .map_err(|reason| JitError::Arena(reason.to_string()))
}

/// Finalizes all pending patchable AArch64 `B imm26` exit jumps from borrowed code/exit slices.
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) fn finalize_tier1_a64_relocs_slice(
    dst: &mut [u8],
    rx_ptr: *const u8,
    code: &[u8],
    pending_exits: &[crate::tier1_a64::ChainExitPatch],
    prelink_rx: &[Option<usize>],
) -> Result<Vec<crate::tier1_a64::ResolvedChainExit>, JitError> {
    use crate::tier1_a64::ResolvedChainExit;
    use cit::{PATCHABLE_AARCH64_B_BYTES, emit_patchable_aarch64_b};

    if dst.len() < code.len() {
        return Err(JitError::Reloc(
            "tier1 aarch64 staging buffer shorter than artifact code".to_string(),
        ));
    }
    dst[..code.len()].copy_from_slice(code);
    let rx_base = rx_ptr.addr();
    let mut resolved = Vec::with_capacity(pending_exits.len());
    for (idx, exit) in pending_exits.iter().enumerate() {
        let end = exit
            .placeholder_off
            .checked_add(PATCHABLE_AARCH64_B_BYTES)
            .ok_or_else(|| {
                JitError::Reloc("tier1 aarch64 chain placeholder offset overflow".to_string())
            })?;
        let slice = dst.get_mut(exit.placeholder_off..end).ok_or_else(|| {
            JitError::Reloc("tier1 aarch64 chain placeholder exceeds slot length".to_string())
        })?;
        let site_rx = rx_base.wrapping_add(exit.placeholder_off);
        let fallback_rx = rx_base.wrapping_add(exit.fallback_off);
        let target_opt = prelink_rx
            .get(idx)
            .copied()
            .flatten()
            .map(|a| if a == usize::MAX { rx_base } else { a });
        let (site, prelinked) = match target_opt {
            Some(dst_rx) => match emit_patchable_aarch64_b(slice, site_rx, dst_rx) {
                Ok(s) => (s, true),
                Err(_range) => (
                    emit_patchable_aarch64_b(slice, site_rx, fallback_rx)
                        .map_err(|err| JitError::Chain(err.to_string()))?,
                    false,
                ),
            },
            None => (
                emit_patchable_aarch64_b(slice, site_rx, fallback_rx)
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

//! Scoped [`UserOpHandler`] overlay registration and targeted per-VA TLB invalidation for [`Chip`].

#![forbid(unsafe_code)]

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use gndli_core::AlignedVpn;
use gndli_emu::UserOpHandler;
use gndli_jit::{INTERCEPT_A64_FP_CHECK, INTERCEPT_CALLOTHER};

use crate::chip::Chip;
use crate::chip_ops::{ChipUserOpOverlay, SharedSysUserOp};
use crate::error::SysError;

const MAX_TARGETED_TLB_RANGE_BYTES: u64 = 256 * 1024;

/// Controls whether a custom [`UserOpHandler`] overlay installed on a [`Chip`] also disables
/// `gndli-jit` inline lowering of standard side-effect-free built-in `CALLOTHER` ops.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum UserOpOverlayScope {
    /// Intercept every `CALLOTHER` (sets [`INTERCEPT_CALLOTHER`] on any attached [`gndli_jit::JitEngine`]).
    ///
    /// Required when the overlay overrides built-in barriers, hints, cache zeroing (`DC_ZVA`),
    /// atomic/exclusive helpers, or SIMD/FP `CALLOTHER` ops that the JIT can lower natively.
    #[default]
    AllUserOps,
    /// Only intercept `CALLOTHER` ops that the JIT does not lower natively (for example,
    /// implementation-defined system registers, custom traps, or un-inlined coprocessor ops).
    ///
    /// Preserves native JIT lowering of barriers, `DC_ZVA`, atomics, and inline `CALLOTHER`
    /// trampolines while still routing every un-inlined `CALLOTHER` through the overlay.
    NonBuiltinUserOps,
}

impl Chip {
    /// Install a custom [`UserOpHandler`] overlay with an explicit [`UserOpOverlayScope`].
    ///
    /// See [`Self::install_user_op_overlay`] for fallback and `PrivGuard` routing guarantees.
    pub fn install_user_op_overlay_scoped<F>(&mut self, scope: UserOpOverlayScope, make: F)
    where
        F: FnOnce(Box<dyn UserOpHandler>) -> Box<dyn UserOpHandler>,
    {
        let shared = Arc::new(Mutex::new(self.build_sys_user_op_handler()));
        let fallback: Box<dyn UserOpHandler> = Box::new(SharedSysUserOp {
            inner: Arc::clone(&shared),
        });
        let overlay = make(fallback);
        let intercepts_builtins = matches!(scope, UserOpOverlayScope::AllUserOps);
        self.user_op_overlay_sys = Some(Arc::clone(&shared));
        self.user_op_overlay_intercepts_builtins = intercepts_builtins;
        self.emu.set_user_op_handler(Box::new(ChipUserOpOverlay {
            priv_level: Arc::clone(&self.priv_level_atomic),
            priv_flags: Arc::clone(&self.priv_flags_atomic),
            pending: Arc::clone(&self.sysop_pending),
            sys: shared,
            overlay,
        }));
        if let Some(jit) = self.jit.as_mut() {
            let mask = if intercepts_builtins || self.sanitizer_hooks_active {
                jit.intercept_mask() | INTERCEPT_CALLOTHER
            } else {
                jit.intercept_mask() & !INTERCEPT_CALLOTHER
            };
            jit.set_intercept_mask(mask);
            let _epoch = jit.bump_callother_epoch();
        }
    }

    /// Invalidate cached architectural, `SoftMmu`, and JIT TLB/code entries covering `[start_va, start_va + len)`.
    ///
    /// Avoids full-cache code-page revalidation when a monitor or hypervisor updates a bounded
    /// set of page-table entries, falling back to [`Self::flush_all_tlbs`] when `len` or an
    /// evicted superpage exceeds `256 KiB`.
    pub fn flush_tlb_range(&mut self, start_va: u64, len: u64) -> Result<(), SysError> {
        if len == 0 {
            return Ok(());
        }
        let page = AlignedVpn::PAGE_SIZE;
        let aligned_start = start_va & !(page - 1);
        let lead = start_va & (page - 1);
        let aligned_len = len.saturating_add(lead).div_ceil(page).saturating_mul(page);
        if aligned_len == 0 || aligned_len > MAX_TARGETED_TLB_RANGE_BYTES {
            return self.flush_all_tlbs();
        }

        let mut inv_start = aligned_start;
        let mut inv_span = aligned_len;
        let mut offset = 0u64;
        while offset < aligned_len {
            let cur = aligned_start.wrapping_add(offset);
            let mut step = page;
            if let Some((ev_base, ev_size)) = self.invalidate_vpn_span(AlignedVpn::from_va(cur)) {
                if ev_size > MAX_TARGETED_TLB_RANGE_BYTES {
                    return self.flush_all_tlbs();
                }
                if ev_base < inv_start {
                    inv_span = inv_span.saturating_add(inv_start.wrapping_sub(ev_base));
                    inv_start = ev_base;
                }
                let ev_rel_end = ev_base.wrapping_sub(inv_start).saturating_add(ev_size);
                inv_span = inv_span.max(ev_rel_end);
                let cur_in_ev = cur.wrapping_sub(ev_base);
                let rem_in_ev = ev_size.saturating_sub(cur_in_ev);
                step = step.max(rem_in_ev);
            }
            offset = offset.saturating_add(step);
        }

        if let Some(jit) = self.jit.as_mut() {
            if inv_span > MAX_TARGETED_TLB_RANGE_BYTES {
                return self.flush_all_tlbs();
            }
            let _inv = jit.invalidate_range(inv_start, inv_span)?;
        }
        Ok(())
    }

    /// Synchronize [`INTERCEPT_A64_FP_CHECK`] on the attached [`gndli_jit::JitEngine`] with
    /// whether the active exception level currently traps AArch64 FP/SIMD instructions.
    pub(crate) fn sync_a64_fp_jit_intercept(&mut self) {
        let trap_here = self.auto_sync_paging
            && (self.a64_fp_trap_mask.load(Ordering::Acquire) & (1u8 << (self.priv_level() & 3)))
                != 0;
        if let Some(jit) = self.jit.as_mut() {
            let cur = jit.intercept_mask();
            let next = if trap_here {
                cur | INTERCEPT_A64_FP_CHECK
            } else {
                cur & !INTERCEPT_A64_FP_CHECK
            };
            if next != cur {
                jit.set_intercept_mask(next);
            }
        }
    }
}

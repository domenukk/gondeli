// SPDX-License-Identifier: MIT OR Apache-2.0
//! Direct in-JIT fast system-register & deterministic timer capability setup for [`Chip`],
//! keeping `chip_mmio.rs` strictly under `1,200` LOC and `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

#[cfg(any(feature = "jit", feature = "wasm-jit"))]
use std::sync::atomic::Ordering;

#[cfg(any(feature = "jit", feature = "wasm-jit"))]
use gndli_core::ArchId;
use gndli_emu::EmuExit;

use crate::chip::Chip;
#[cfg(any(feature = "jit", feature = "wasm-jit"))]
use crate::chip_mmio::ChipFastMmio;
use crate::error::SysError;
#[cfg(any(feature = "jit", feature = "wasm-jit"))]
use crate::periph::VirtioMmio;
#[cfg(any(feature = "jit", feature = "wasm-jit"))]
use crate::sys_userops_arm::{
    ARM_CP15_CNTFRQ, ARM_CP15_TPIDRPRW, ARM_DEFAULT_CNTFRQ, load_extra_sysreg,
};

#[cfg(any(feature = "jit", feature = "wasm-jit"))]
use gndli_jit::fast_sysreg_abi::{
    CAP_A64_NO_IRQ_TRAP, CAP_ARM_PL1, CAP_ARM_TPIDR, CAP_PRIV_ALLOW_CNT, CAP_PRIV_DISABLED,
    CAP_PRIV_EL1_PLUS, CAP_PRIV_EL2_PLUS, CAP_PRIV_EL3_PLUS, CAP_PRIV_NO_TRVM, CAP_PRIV_NO_TVM,
    CAP_PRIV_NO_UNDEF_EL3, CAP_RV_CSR_FAST, CAP_RV_SEPC, CAP_RV_TIME, CAP_X86_SEGBASE, CAP_X86_TSC,
    fast_sysreg_slot,
};

#[cfg(any(feature = "jit", feature = "wasm-jit"))]
const ARM_MPIDR_VAL: u64 = 0x8000_0000;
#[cfg(any(feature = "jit", feature = "wasm-jit"))]
const X86_CR4_TSD_BIT: u64 = 1 << 2;

impl Chip {
    /// Compute the exact inline [`gndli_jit::FastSysregState`] snapshot for the upcoming JIT
    /// slice, enforcing `PrivGuard`, EL/PL traps, `HCR_EL2.TVM`/`TRVM`, `CR4.TSD`, `irq_unmask_trap`,
    /// CSR watchpoints, and custom user-op overlays fail-closed.
    #[cfg(any(feature = "jit", feature = "wasm-jit"))]
    pub(crate) fn prepare_fast_sysregs(&self) -> Option<gndli_jit::FastSysregState> {
        // `AllUserOps` overlays may intercept built-in synthetic checks and every `CALLOTHER`, so
        // disable inline fast sysregs completely. `NonBuiltinUserOps` overlays preserve built-in
        // synthetic privilege/DAIF checks while still keeping arch-specific fast sysreg slots
        // (`rdtsc`, CP15, RISC-V CSRs) disabled unless no overlay is installed at all.
        if self.overlay_requires_callother_intercept() {
            return None;
        }
        let allow_arch_sysreg_slots = !self.has_user_op_overlay();
        let priv_lvl = self.priv_level();
        let guard = self.priv_guard();
        let mut mask = if !guard.enabled {
            CAP_PRIV_EL1_PLUS
                | CAP_PRIV_EL2_PLUS
                | CAP_PRIV_EL3_PLUS
                | CAP_PRIV_ALLOW_CNT
                | CAP_PRIV_NO_TVM
                | CAP_PRIV_NO_TRVM
                | CAP_PRIV_NO_UNDEF_EL3
                | CAP_PRIV_DISABLED
        } else {
            let mut m = 0u32;
            if priv_lvl >= 1 {
                m |= CAP_PRIV_EL1_PLUS;
            }
            if priv_lvl >= 2 {
                m |= CAP_PRIV_EL2_PLUS;
            }
            if priv_lvl >= 3 {
                m |= CAP_PRIV_EL3_PLUS;
            }
            if priv_lvl >= 1 || guard.allow_el0_cnt {
                m |= CAP_PRIV_ALLOW_CNT;
            }
            if priv_lvl != 1 || !guard.trap_tvm {
                m |= CAP_PRIV_NO_TVM;
            }
            if priv_lvl != 1 || !guard.trap_trvm {
                m |= CAP_PRIV_NO_TRVM;
            }
            if priv_lvl != 3 {
                m |= CAP_PRIV_NO_UNDEF_EL3;
            }
            m
        };

        let mut state = gndli_jit::FastSysregState::default();
        match self.emu.isa_info().arch {
            ArchId::Aarch64 => {
                if !self.irq_unmask_trap.load(Ordering::Acquire) {
                    mask |= CAP_A64_NO_IRQ_TRAP;
                }
                // `CNTPCT_EL0` / `CNTVCT_EL0` / `CNTFRQ_EL0` stay plain register reads (and
                // `UnkSystemRegRead` counters stay on the shared helper) so every tier observes
                // the identical per-tick counter value.
            }
            ArchId::Riscv64 => {
                if allow_arch_sysreg_slots
                    && self.auto_sync_paging
                    && self
                        .riscv_csr_space_and_width()
                        .is_some_and(|(_, w)| w == 8)
                    && self.riscv_mmode.csr_handler.is_none()
                    && self.user_watchpoints.is_empty()
                {
                    mask |= CAP_RV_TIME | CAP_RV_SEPC;
                    if !self.riscv_mmode.mmode_traps {
                        mask |= CAP_RV_CSR_FAST;
                    }
                }
            }
            ArchId::X86 | ArchId::X86_64 => {
                if allow_arch_sysreg_slots {
                    let tsd_blocked =
                        priv_lvl == 0 && (self.read_reg_u64_opt("CR4") & X86_CR4_TSD_BIT) != 0;
                    if !tsd_blocked && !self.emu.has_nondet_source() {
                        mask |= CAP_X86_TSC;
                    }
                    if self.emu.isa_info().arch == ArchId::X86_64 {
                        mask |= CAP_X86_SEGBASE;
                    }
                }
            }
            ArchId::Arm | ArchId::Thumb if allow_arch_sysreg_slots => {
                mask |= CAP_ARM_TPIDR;
                if priv_lvl >= 1 {
                    mask |= CAP_ARM_PL1;
                }
                state.regs[usize::from(fast_sysreg_slot::SLOT_2)] =
                    load_extra_sysreg(&self.extra_sysregs, ARM_CP15_TPIDRPRW, 0);
                state.regs[usize::from(fast_sysreg_slot::SLOT_3)] = ARM_MPIDR_VAL;
                state.cntfrq =
                    load_extra_sysreg(&self.extra_sysregs, ARM_CP15_CNTFRQ, ARM_DEFAULT_CNTFRQ);
            }
            _ => {}
        }
        state.enable_mask = u64::from(mask);
        Some(state)
    }

    /// Execute one JIT slice on `self`, enabling the direct single-scalar MMIO hook (for both
    /// unpaged and paged in-page MMIO accesses) when user watchpoints, user code injectors, stub
    /// overrides, and guarded extensions are inactive (excluding VirtIO and IRQ controllers that
    /// require immediate post-MMIO DMA/IRQ servicing), enabling inline [`gndli_jit::FastSysregState`]
    /// mirroring for hot sysregs/timers/privilege checks, and attaching the active
    /// [`crate::kmemleak::SysSanitizerSuite`] RAM observer when per-access sanitizer hooks
    /// (`KASAN`/`KMSAN`/`KTSAN`) are enabled.
    pub(crate) fn run_jit_slice(&mut self, max_insns: u64) -> Result<EmuExit, SysError> {
        let san_active = self.sync_sanitizer_jit()?;
        #[cfg(any(feature = "jit", feature = "wasm-jit"))]
        let priv_lvl = self.priv_level();
        #[cfg(any(feature = "jit", feature = "wasm-jit"))]
        let prepared_fs = self.prepare_fast_sysregs();
        #[cfg(not(any(feature = "jit", feature = "wasm-jit")))]
        let _unused_san = san_active;
        let Some(jit) = self.jit.as_mut() else {
            return Ok(self.emu.run(max_insns));
        };
        #[cfg(any(feature = "jit", feature = "wasm-jit"))]
        let exit = {
            jit.set_fast_sysregs(prepared_fs);
            #[cfg(target_family = "wasm")]
            if san_active {
                jit.set_fast_sysregs(None);
                return Ok(self.emu.run(max_insns));
            }
            let mut allow_fast_mmio = !self.has_user_code_injector
                && self.user_watchpoints.is_empty()
                && self
                    .guarded_ext
                    .as_ref()
                    .is_none_or(|g| g.ro_ranges().is_empty())
                && self.bus.stub_overrides().is_empty();
            let mut excluded_ranges = [(0u64, 0u64); 16];
            let mut excluded_len = 0usize;
            if allow_fast_mmio {
                self.bus.for_each_device(|base, dev| {
                    let any = dev.as_any();
                    let exclude = any.is::<VirtioMmio>()
                        || any.is::<crate::periph::GicV3>()
                        || any.is::<crate::periph::GicV3Redist>()
                        || any.is::<crate::periph::RiscvPlic>()
                        || any.is::<crate::periph::RiscvClint>();
                    if exclude {
                        if excluded_len < excluded_ranges.len() {
                            excluded_ranges[excluded_len] = (base, base.saturating_add(dev.size()));
                            excluded_len += 1;
                        } else {
                            allow_fast_mmio = false;
                        }
                    }
                });
            }
            let sanitizer = if san_active {
                self.sanitizer_suite.as_ref()
            } else {
                None
            };
            let res = if allow_fast_mmio || sanitizer.is_some() {
                let mut hook = ChipFastMmio {
                    allow_fast_mmio,
                    chip_id: self.id,
                    bus: &mut self.bus,
                    security: self.security,
                    priv_lvl,
                    is_cortex_m: self.cortex_m_rt.is_some(),
                    excluded_ranges,
                    excluded_len,
                    sanitizer,
                };
                jit.run_with_mmio(&mut self.emu, max_insns, &mut hook)
                    .map_err(SysError::from)
            } else {
                jit.run(&mut self.emu, max_insns).map_err(SysError::from)
            };
            jit.set_fast_sysregs(None);
            res
        };
        #[cfg(any(feature = "jit", feature = "wasm-jit"))]
        {
            exit
        }
        #[cfg(not(any(feature = "jit", feature = "wasm-jit")))]
        {
            jit.run(&mut self.emu, max_insns).map_err(SysError::from)
        }
    }
}

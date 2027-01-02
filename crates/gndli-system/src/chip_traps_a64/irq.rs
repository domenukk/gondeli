//! AArch64 Generic Timer ticking, GICv3/vGIC maintenance sync, and async interrupt delivery
//! (`IRQ`, `FIQ`, `SError`, and `HCR_EL2.IMO`/`FMO`/`AMO` virtual IRQ routing).

#![forbid(unsafe_code)]

use gndli_core::{Address, ArchId};

use crate::a64_abort_iss::HCR_EL2_TGE;
use crate::boards::aarch64_virt_map;
use crate::chip::Chip;
use crate::mmu::ExceptionLevel;
use crate::periph::gicv3::VGIC_MAINT_IRQ;
use crate::periph::{GICV3_SPURIOUS_IRQ, IrqGroup};
use crate::sys_userops::{
    HCR_EL2_IMO, KEY_ICC_EOIR0_EL1, KEY_ICC_IAR0_EL1, drain_vgic_maintenance,
    vgic_has_pending_sync, vgic_highest_pending_virq,
};

/// Last mirrored `cntv_tval_el0` value (to detect guest `msr cntv_tval_el0`).
const KEY_LAST_CNTV_TVAL: u32 = 0xffff_a645;
/// Last mirrored `cntp_tval_el0` value (to detect guest `msr cntp_tval_el0`).
const KEY_LAST_CNTP_TVAL: u32 = 0xffff_a646;
/// Last mirrored `cnthp_tval_el2` value (to detect hypervisor `msr cnthp_tval_el2`).
const KEY_LAST_CNTHP_TVAL: u32 = 0xffff_a647;
const PPI_HYP_PHYS_TIMER: u32 = 26;
const PPI_PHYS_TIMER: u32 = 30;
const HCR_EL2_FMO: u64 = 1 << 3;
const HCR_EL2_AMO: u64 = 1 << 5;
const DAIF_F: u64 = 1 << 6;
const DAIF_I: u64 = 1 << 7;
const DAIF_A: u64 = 1 << 8;
const EC_SERROR: u64 = 0x2f;
const A64_TIMER_CTL_ENABLE: u64 = 1 << 0;
const A64_TIMER_CTL_IMASK: u64 = 1 << 1;
const A64_TIMER_CTL_ISTATUS: u64 = 1 << 2;

/// Architectural interrupt assertion state of the AArch64 Generic Timer comparators
/// (`ENABLE == 1 && IMASK == 0 && ISTATUS == 1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct A64GenericTimerPending {
    /// EL1 virtual timer (`CNTV_CTL_EL0`) interrupt line is asserted.
    pub virtual_el1: bool,
    /// EL1 physical timer (`CNTP_CTL_EL0`) interrupt line is asserted.
    pub physical_el1: bool,
    /// EL2 physical timer (`CNTHP_CTL_EL2`) interrupt line is asserted.
    pub physical_el2: bool,
}

impl A64GenericTimerPending {
    /// Return `true` when any EL1/EL2 AArch64 Generic Timer interrupt line is asserted.
    #[must_use]
    pub const fn any(self) -> bool {
        self.virtual_el1 || self.physical_el1 || self.physical_el2
    }
}

const fn a64_timer_line_asserted(ctl: u64) -> bool {
    (ctl & (A64_TIMER_CTL_ENABLE | A64_TIMER_CTL_IMASK | A64_TIMER_CTL_ISTATUS))
        == (A64_TIMER_CTL_ENABLE | A64_TIMER_CTL_ISTATUS)
}

#[derive(Clone, Copy)]
enum A64AsyncKind {
    Irq,
    Fiq,
    Serror,
}

impl A64AsyncKind {
    const fn vector_offset(
        self,
        from_el: ExceptionLevel,
        target_el: ExceptionLevel,
        spsel: u64,
    ) -> u64 {
        let base = if from_el.as_u8() < target_el.as_u8() {
            0x400
        } else if spsel == 1 {
            0x200
        } else {
            0x000
        };
        let slot = match self {
            Self::Irq => 0x080,
            Self::Fiq => 0x100,
            Self::Serror => 0x180,
        };
        base + slot
    }
}
/// `ICC_IAR1_EL1` (`s3_0_c12_c12_0`) key shared with `sys_userops::try_handle_common_sysop`.
const KEY_ICC_IAR1: u32 = 0x0003_0cc0;
/// `ICC_EOIR1_EL1` (`s3_0_c12_c12_1`) key shared with `sys_userops`.
const KEY_ICC_EOIR1: u32 = 0x0003_0cc1;
/// `ICC_DIR_EL1` (`s3_0_c12_c11_1`) key shared with `sys_userops` (`EOImode=1` deactivation).
const KEY_ICC_DIR1: u32 = 0x0003_0cb1;
/// `ICC_CTLR_EL1` (`s3_0_c12_c12_4`) key shared with `sys_userops` (bit 1 = `EOImode`).
const KEY_ICC_CTLR1: u32 = 0x0003_0cc4;
/// `ICC_SGI1R_EL1` (`s3_0_c12_c11_5`) key shared with `sys_userops` (SGI generation).
const KEY_ICC_SGI1R: u32 = 0x0003_0cb5;

struct A64IccSnapshot {
    eoi0: Option<u32>,
    eoi: Option<u32>,
    dir: Option<u32>,
    sgi: Option<u64>,
    eoimode: bool,
    iar_busy: bool,
    pmr: u8,
    grp1_en: bool,
}

impl Chip {
    fn sync_a64_timer_pair(
        &mut self,
        now_ticks: u64,
        ctl_reg: &str,
        cval_reg: &str,
        tval_reg: &str,
        last_tval_key: u32,
        ppi_irq: u32,
    ) {
        let cur_tval = self.read_reg_u64_opt(tval_reg) as u32;
        let last_tval = self.load_extra_sysreg(last_tval_key).map(|v| v as u32);
        let mut cval = self.read_reg_u64_opt(cval_reg);
        if last_tval.is_some_and(|prev| prev != cur_tval) || (last_tval.is_none() && cur_tval != 0)
        {
            cval = now_ticks.wrapping_add(i64::from(cur_tval as i32) as u64);
            self.set_a64_reg_opt(cval_reg, cval);
        }
        let next_tval = cval.wrapping_sub(now_ticks) as u32;
        self.set_a64_reg_opt(tval_reg, u64::from(next_tval));
        self.save_extra_sysreg(last_tval_key, u64::from(next_tval));

        let mut ctl = self.read_reg_u64_opt(ctl_reg);
        let enabled = (ctl & A64_TIMER_CTL_ENABLE) != 0;
        let masked = (ctl & A64_TIMER_CTL_IMASK) != 0;
        let fired = enabled && now_ticks >= cval;
        if fired {
            ctl |= A64_TIMER_CTL_ISTATUS;
        } else {
            ctl &= !A64_TIMER_CTL_ISTATUS;
        }
        self.set_a64_reg_opt(ctl_reg, ctl);

        if fired && !masked {
            self.waiting_for_irq = false;
        }
        if let Some(gic) = self.gic() {
            if fired && !masked {
                let _r = gic.set_pending(ppi_irq);
            } else {
                let _r = gic.clear_pending(ppi_irq);
            }
        }
    }

    /// Inspect whether any AArch64 Generic Timer comparator (`CNTV`, `CNTP`, `CNTHP`) is
    /// currently asserting its interrupt line (`ENABLE == 1 && IMASK == 0 && ISTATUS == 1`).
    #[must_use]
    pub fn a64_generic_timer_pending(&self) -> A64GenericTimerPending {
        if self.emu.isa_info().arch != ArchId::Aarch64 {
            return A64GenericTimerPending::default();
        }
        let physical_el2 = self
            .emu
            .isa_info()
            .registers
            .by_name("cnthp_ctl_el2")
            .is_some()
            && a64_timer_line_asserted(self.read_reg_u64_opt("cnthp_ctl_el2"));
        A64GenericTimerPending {
            virtual_el1: a64_timer_line_asserted(self.read_reg_u64_opt("cntv_ctl_el0")),
            physical_el1: a64_timer_line_asserted(self.read_reg_u64_opt("cntp_ctl_el0")),
            physical_el2,
        }
    }

    /// Advance the AArch64 Generic Timer comparators (`CNTV`, `CNTP`, `CNTHP`) to `now_ticks`,
    /// mirroring `TVAL`/`ISTATUS` and clearing `WFI` wait state when an unmasked timer fires.
    ///
    /// Returns [`A64GenericTimerPending`] so boards with custom interrupt controllers (outside
    /// `GicV3`) can route timer interrupts onto external `FIQ`/`IRQ` lines via
    /// [`Self::inject_a64_external_fiq`] or [`Self::inject_a64_external_irq`].
    pub fn sync_a64_generic_timers(&mut self, now_ticks: u64) -> A64GenericTimerPending {
        if !self.auto_sync_paging || self.emu.isa_info().arch != ArchId::Aarch64 {
            return A64GenericTimerPending::default();
        }
        let cntvoff = self.read_a64_cntvoff();
        let phys_ticks = if let Some(ref shared) = self.a64_shared_counter {
            let cur = shared
                .fetch_max(now_ticks, std::sync::atomic::Ordering::AcqRel)
                .max(now_ticks);
            if cntvoff != 0 {
                cur.max(self.read_reg_u64_opt("cntpct_el0"))
            } else {
                cur
            }
        } else if cntvoff != 0 {
            self.a64_timer_ticks()
                .max(self.read_reg_u64_opt("cntpct_el0"))
        } else {
            now_ticks
        };
        let virt_ticks = phys_ticks.wrapping_sub(cntvoff);
        if cntvoff != 0
            || self.a64_timer_icount_shift > 0
            || self.a64_timer_offset_ticks > 0
            || self.a64_shared_counter.is_some()
        {
            self.set_a64_reg_opt("cntpct_el0", phys_ticks);
            self.set_a64_reg_opt("cntvct_el0", virt_ticks);
        }
        self.sync_a64_timer_pair(
            virt_ticks,
            "cntv_ctl_el0",
            "cntv_cval_el0",
            "cntv_tval_el0",
            KEY_LAST_CNTV_TVAL,
            aarch64_virt_map::TIMER_IRQ,
        );
        self.sync_a64_timer_pair(
            phys_ticks,
            "cntp_ctl_el0",
            "cntp_cval_el0",
            "cntp_tval_el0",
            KEY_LAST_CNTP_TVAL,
            PPI_PHYS_TIMER,
        );
        if self
            .emu
            .isa_info()
            .registers
            .by_name("cnthp_ctl_el2")
            .is_some()
            && (self.el3.is_some()
                || self.read_reg_u64_opt("cnthp_ctl_el2") != 0
                || self.load_extra_sysreg(KEY_LAST_CNTHP_TVAL).is_some())
        {
            self.sync_a64_timer_pair(
                phys_ticks,
                "cnthp_ctl_el2",
                "cnthp_cval_el2",
                "cnthp_tval_el2",
                KEY_LAST_CNTHP_TVAL,
                PPI_HYP_PHYS_TIMER,
            );
        }
        let pending = self.a64_generic_timer_pending();
        if self.a64_timer_fiq_id.is_some() {
            self.a64_timer_fiq_asserted = pending.physical_el1 || pending.virtual_el1;
            if self.a64_timer_fiq_asserted {
                self.waiting_for_irq = false;
            }
            self.sync_a64_isr_el1();
        }
        pending
    }

    fn sync_a64_vgic_maintenance(&mut self) {
        let Some(sync) = drain_vgic_maintenance(&self.extra_sysregs) else {
            return;
        };
        if let Some(gic) = self.gic() {
            for pintid in sync.deact_pintids.into_iter().flatten() {
                let _r = gic.deactivate(pintid);
            }
            if let Some(assert_maint) = sync.set_maint {
                if assert_maint {
                    let _r = gic.set_pending(VGIC_MAINT_IRQ);
                    self.waiting_for_irq = false;
                } else {
                    let _r = gic.clear_pending(VGIC_MAINT_IRQ);
                }
            }
        }
    }

    /// Update AArch64 Generic Timer registers (virtual PPI 27 with `CNTVOFF_EL2`, physical PPI 30,
    /// and EL2 physical PPI 26), drain `ICC_EOIR*`/`ICC_DIR_EL1` and vGIC maintenance state, and
    /// deliver a pending physical or virtual interrupt when unmasked.
    pub(crate) fn tick_a64_timer_and_gic(&mut self, now_ticks: u64) {
        if !self.auto_sync_paging || self.emu.isa_info().arch != ArchId::Aarch64 {
            return;
        }
        let _pending = self.sync_a64_generic_timers(now_ticks);
        self.drain_a64_gic_eoi();
        self.try_deliver_a64_irq();
    }

    fn drain_a64_gic_eoi(&mut self) {
        self.sync_a64_vgic_maintenance();
        let icc = self.take_a64_icc_snapshot();
        self.flush_a64_icc_eoi(&icc);
    }

    fn take_a64_icc_snapshot(&self) -> A64IccSnapshot {
        match self.extra_sysregs.lock() {
            Ok(mut g) => {
                let eoi0 = g.remove(&KEY_ICC_EOIR0_EL1).map(|v| v as u32);
                let eoi = g.remove(&KEY_ICC_EOIR1).map(|v| v as u32);
                let dir = g.remove(&KEY_ICC_DIR1).map(|v| v as u32);
                let sgi = g.remove(&KEY_ICC_SGI1R);
                let eoimode = (g.get(&KEY_ICC_CTLR1).copied().unwrap_or(0) & (1 << 1)) != 0;
                let iar_busy = g
                    .get(&KEY_ICC_IAR1)
                    .copied()
                    .unwrap_or(u64::from(GICV3_SPURIOUS_IRQ))
                    != u64::from(GICV3_SPURIOUS_IRQ);
                let pmr = g.get(&0x0003_0460).copied().unwrap_or(0xff) as u8;
                let grp1_en = (g.get(&0x0003_0cc7).copied().unwrap_or(1) & 1) != 0;
                A64IccSnapshot {
                    eoi0,
                    eoi,
                    dir,
                    sgi,
                    eoimode,
                    iar_busy,
                    pmr,
                    grp1_en,
                }
            }
            Err(_p) => A64IccSnapshot {
                eoi0: None,
                eoi: None,
                dir: None,
                sgi: None,
                eoimode: false,
                iar_busy: false,
                pmr: 0xff,
                grp1_en: true,
            },
        }
    }

    fn apply_a64_sgi(&self, sgi: Option<u64>) {
        if let Some(val) = sgi
            && let Some(gic) = self.gic()
        {
            let intid = ((val >> 24) & 0x0f) as u32;
            let irm = (val >> 40) & 1;
            let target_list = val & 0xffff;
            // Self-targeted SGI (single-vCPU core 0: IRM=0 with TargetList bit 0).
            if irm == 0 && (target_list & 1) != 0 {
                let _r = gic.send_sgi(intid);
            }
        }
    }

    fn flush_a64_icc_eoi(&self, icc: &A64IccSnapshot) {
        self.apply_a64_sgi(icc.sgi);
        if (icc.eoi0.is_some() || icc.eoi.is_some() || icc.dir.is_some())
            && let Some(gic) = self.gic()
        {
            if let Some(irq) = icc.eoi0 {
                let _r = gic.eoir(irq);
            }
            if let Some(irq) = icc.eoi {
                if icc.eoimode {
                    let _r = gic.priority_drop(irq);
                } else {
                    let _r = gic.eoir(irq);
                }
            }
            if let Some(irq) = icc.dir {
                let _r = gic.deactivate(irq);
            }
        }
    }

    fn extra_sysregs_has_a64_gic_write(&self) -> bool {
        self.extra_sysregs.lock().is_ok_and(|g| {
            g.contains_key(&KEY_ICC_EOIR0_EL1)
                || g.contains_key(&KEY_ICC_EOIR1)
                || g.contains_key(&KEY_ICC_DIR1)
                || g.contains_key(&KEY_ICC_SGI1R)
                || vgic_has_pending_sync(&g)
        })
    }

    /// Configure the right-shift applied to guest `icount` when synthesizing AArch64 Generic
    /// Timer ticks (`ticks = (icount >> shift) + offset`). Default is `0` (`1:1` with `icount`);
    /// setting `shift` (e.g. `7` for a `~3–4 GHz` core with a `24 MHz` timer) models realistic
    /// `clock_hz / CNTFRQ_EL0` ratios and avoids premature OS driver timeouts.
    pub fn set_a64_timer_icount_shift(&mut self, shift: u32) {
        self.a64_timer_icount_shift = shift.min(16);
    }

    /// Return the configured right-shift applied to guest `icount` for AArch64 Generic Timer ticks.
    #[must_use]
    pub const fn a64_timer_icount_shift(&self) -> u32 {
        self.a64_timer_icount_shift
    }

    /// When `enable` is `true`, executing AArch64/ARM `WFE` (`WaitForEvent`) yields the remainder
    /// of the current [`Chip::run_instructions`] slice with `SysExit::QuantumLimit` (without
    /// setting `waiting_for_irq`), allowing SMP schedulers to run lock-holding peer vCPUs.
    pub fn set_wfe_yields_slice(&mut self, enable: bool) {
        self.wfe_yields = enable;
    }

    /// Attach a cluster-wide shared monotonic ARMv8 Generic Timer system counter (ARMv8-A D11.1)
    /// so all SMP cores observe one strictly monotonic `CNTPCT_EL0` / `CNTVCT_EL0` timebase.
    pub fn set_a64_shared_system_counter(
        &mut self,
        counter: Option<std::sync::Arc<std::sync::atomic::AtomicU64>>,
    ) {
        self.a64_shared_counter = counter;
    }

    /// Return the current AArch64 Generic Timer physical counter value derived from `icount`,
    /// the configured [`Self::set_a64_timer_icount_shift`], any WFI fast-forward offset, and
    /// any attached cluster-wide shared system counter.
    #[must_use]
    pub fn a64_timer_ticks(&self) -> u64 {
        let local = (self.emu.icount() >> self.a64_timer_icount_shift)
            .saturating_add(self.a64_timer_offset_ticks);
        if let Some(ref shared) = self.a64_shared_counter {
            shared
                .fetch_max(local, std::sync::atomic::Ordering::AcqRel)
                .max(local)
        } else {
            local
        }
    }

    /// Advance the AArch64 Generic Timer offset by `delta_ticks` (for example during `WFI`
    /// fast-forwarding) without inflating executed instruction count (`icount`), and sync the
    /// architectural `CNTPCT_EL0` / `CNTVCT_EL0` registers.
    pub fn advance_a64_timer_offset(&mut self, delta_ticks: u64) {
        if delta_ticks == 0 {
            return;
        }
        self.a64_timer_offset_ticks = self.a64_timer_offset_ticks.saturating_add(delta_ticks);
        let phys = self.a64_timer_ticks();
        let virt = phys.wrapping_sub(self.read_a64_cntvoff());
        self.set_a64_reg_opt("cntpct_el0", phys);
        self.set_a64_reg_opt("cntvct_el0", virt);
    }

    /// Configure AArch64 EL1 Generic Timer comparators (`CNTP`/`CNTV`) to drive the core's
    /// external `FIQ` signal line (for SoCs that route timer interrupts to `FIQ` rather than a
    /// `GicV3` PPI).
    pub fn set_a64_timer_routes_to_fiq(&mut self, fiq_id: Option<u32>) {
        self.a64_timer_fiq_id = fiq_id;
        if fiq_id.is_none() {
            self.a64_timer_fiq_asserted = false;
            self.sync_a64_isr_el1();
        }
    }

    fn effective_a64_fiq_pending(&self) -> Option<u32> {
        self.a64_ext_fiq_pending.or_else(|| {
            self.a64_timer_fiq_asserted
                .then_some(self.a64_timer_fiq_id)
                .flatten()
        })
    }

    /// Assert (`Some(irq_id)`) or deassert (`None`) the level-sensitive external AArch64 `IRQ`
    /// signal line, updating `ISR_EL1.I` and waking `WFI` when asserted.
    pub fn set_a64_external_irq_line(&mut self, irq: Option<u32>) {
        self.a64_ext_irq_pending = irq;
        if irq.is_some() {
            self.waiting_for_irq = false;
        }
        self.sync_a64_isr_el1();
    }

    /// Assert (`Some(fiq_id)`) or deassert (`None`) the level-sensitive external AArch64 `FIQ`
    /// signal line, updating `ISR_EL1.F` and waking `WFI` when asserted.
    pub fn set_a64_external_fiq_line(&mut self, fiq: Option<u32>) {
        self.a64_ext_fiq_pending = fiq;
        if fiq.is_some() {
            self.waiting_for_irq = false;
        }
        self.sync_a64_isr_el1();
    }

    pub(crate) fn sync_a64_isr_el1(&mut self) {
        if self.emu.isa_info().arch != ArchId::Aarch64 {
            return;
        }
        let mut isr = 0u64;
        if self.effective_a64_fiq_pending().is_some() {
            isr |= DAIF_F;
        }
        if self.a64_ext_irq_pending.is_some() {
            isr |= DAIF_I;
        }
        self.set_a64_reg_opt("isr_el1", isr);
    }

    fn refresh_a64_timer_fiq_line(&mut self) {
        if self.a64_timer_fiq_id.is_some() {
            let now = self.a64_timer_ticks();
            let _pending = self.sync_a64_generic_timers(now);
        }
    }

    /// Return `true` when an AArch64 `GicV3` IRQ (or virtual IRQ under `HCR_EL2.IMO`) or an
    /// external board-driven `IRQ`/`FIQ` line is deliverable except that `DAIF.{I,F}` masks it.
    pub(crate) fn has_masked_pending_a64_irq(&mut self) -> bool {
        if !self.auto_sync_paging || self.halted || self.emu.isa_info().arch != ArchId::Aarch64 {
            return false;
        }
        self.refresh_a64_timer_fiq_line();
        let from_el = self
            .el3
            .as_ref()
            .map_or(ExceptionLevel::El1, |e| e.current_el);
        if matches!(from_el, ExceptionLevel::El0 | ExceptionLevel::El3) {
            return false;
        }
        let daif = self.read_cached_reg(self.irq_regs.daif);
        let cur_vbar = if from_el == ExceptionLevel::El2 {
            self.read_cached_reg(self.irq_regs.vbar_el2)
        } else {
            self.read_cached_reg(self.irq_regs.vbar_el1)
        };
        if cur_vbar != 0
            && (((daif & DAIF_F) != 0 && self.effective_a64_fiq_pending().is_some())
                || ((daif & DAIF_I) != 0 && self.a64_ext_irq_pending.is_some()))
        {
            self.waiting_for_irq = false;
            return true;
        }
        if (daif & DAIF_I) == 0 {
            return false;
        }
        self.sync_a64_vgic_maintenance();
        let hcr = self.read_cached_reg(self.irq_regs.hcr_el2);
        let hcr_imo = (hcr & HCR_EL2_IMO) != 0;
        let hcr_tge = (hcr & HCR_EL2_TGE) != 0;
        if from_el == ExceptionLevel::El1 && (hcr_imo || hcr_tge) && self.el3.is_some() {
            let has_virq = hcr_imo
                && !hcr_tge
                && self.read_cached_reg(self.irq_regs.vbar_el1) != 0
                && vgic_highest_pending_virq(&self.extra_sysregs).is_some();
            if has_virq {
                self.waiting_for_irq = false;
            }
            return has_virq;
        }
        let vbar = if from_el == ExceptionLevel::El2 {
            self.read_cached_reg(self.irq_regs.vbar_el2)
        } else {
            self.read_cached_reg(self.irq_regs.vbar_el1)
        };
        if vbar == 0 {
            return false;
        }
        if self.gic().is_some_and(|g| !g.has_enabled_pending_hint())
            && !self.extra_sysregs_has_a64_gic_write()
        {
            return false;
        }
        let icc = self.take_a64_icc_snapshot();
        if let Some(irq) = icc.eoi0
            && let Some(gic) = self.gic()
        {
            let _r = gic.eoir(irq);
        }
        self.apply_a64_sgi(icc.sgi);
        if icc.iar_busy {
            self.flush_a64_icc_eoi(&A64IccSnapshot {
                eoi0: None,
                sgi: None,
                ..icc
            });
            return false;
        }
        let has = self.gic().is_some_and(|gic| {
            matches!(
                gic.sync_and_highest_pending_mode(
                    icc.pmr,
                    icc.grp1_en,
                    icc.eoi,
                    icc.dir,
                    icc.eoimode,
                ),
                Ok(Some(_))
            )
        });
        if has {
            self.waiting_for_irq = false;
        }
        has
    }

    fn enter_a64_async(
        &mut self,
        from_el: ExceptionLevel,
        target_el: ExceptionLevel,
        kind: A64AsyncKind,
        esr_override: Option<u64>,
        irq_stat: Option<u32>,
    ) -> bool {
        let vbar = if target_el == ExceptionLevel::El2 {
            self.read_cached_reg(self.irq_regs.vbar_el2)
        } else {
            self.read_cached_reg(self.irq_regs.vbar_el1)
        };
        if vbar == 0 {
            return false;
        }
        let spsel = self.read_cached_reg(self.irq_regs.spsel) & 1;
        let target = vbar.wrapping_add(kind.vector_offset(from_el, target_el, spsel));
        let elr = self.emu.pc().offset;
        if target == elr {
            return false;
        }
        let spsr = self.pack_a64_spsr(from_el);
        self.swap_a64_sp_on_el_change(from_el, target_el, 1);
        let to_el2 = target_el == ExceptionLevel::El2;
        if to_el2 {
            self.set_a64_reg_opt("elr_el2", elr);
            self.set_a64_reg_opt("spsr_el2", spsr);
            if let Some(esr) = esr_override {
                self.set_a64_reg_opt("esr_el2", esr);
            }
            if let Some(el3) = self.el3.as_mut() {
                el3.current_el = ExceptionLevel::El2;
                el3.elr_el2 = elr;
                el3.spsr_el2 = spsr;
                if let Some(esr) = esr_override {
                    el3.esr_el2 = esr;
                }
            }
            self.set_a64_reg_opt("currentel", 0x8);
        } else {
            self.set_a64_reg_opt("elr_el1", elr);
            self.set_a64_reg_opt("spsr_el1", spsr);
            if let Some(esr) = esr_override {
                self.set_a64_reg_opt("esr_el1", esr);
            }
            if let Some(el3) = self.el3.as_mut() {
                el3.current_el = ExceptionLevel::El1;
                el3.elr_el1 = elr;
                el3.spsr_el1 = spsr;
            }
            self.set_a64_reg_opt("currentel", 0x4);
        }
        self.set_a64_reg_opt("spsel", 1);
        self.set_a64_reg_opt("daif", 0x3c0);
        if !to_el2 && (self.read_reg_u64_opt("sctlr_el1") & (1 << 23)) == 0 {
            self.set_a64_reg_opt("pan", 1);
        }
        self.priv_level_override = None;
        self.waiting_for_irq = false;
        self.sync_mmu_mode();
        if to_el2 && from_el != ExceptionLevel::El2 {
            let _changed = self.sync_guest_paging_regs();
        }
        let space = self.default_space();
        self.emu.set_pc(Address::new(space, target));
        if let Some(irq) = irq_stat {
            self.last_delivered_irq = Some(irq);
            self.irq_count = self.irq_count.saturating_add(1);
        }
        true
    }

    fn drain_a64_eoi0(&self) {
        let eoi0 = match self.extra_sysregs.lock() {
            Ok(mut g) => g.remove(&KEY_ICC_EOIR0_EL1).map(|v| v as u32),
            Err(_p) => None,
        };
        if let Some(irq) = eoi0
            && let Some(gic) = self.gic()
        {
            let _r = gic.eoir(irq);
        }
    }

    fn inject_a64_external_async(
        &mut self,
        kind: A64AsyncKind,
        hcr_route_mask: u64,
        daif_mask: u64,
        irq_stat: Option<u32>,
    ) -> bool {
        if !self.auto_sync_paging || self.halted || self.emu.isa_info().arch != ArchId::Aarch64 {
            return false;
        }
        let from_el = self
            .el3
            .as_ref()
            .map_or(ExceptionLevel::El1, |e| e.current_el);
        if from_el == ExceptionLevel::El3 {
            return false;
        }
        // Per ARMv8 WFI wakeup rules, any pending external IRQ/FIQ wakes a WFI-sleeping core
        // even when PSTATE.DAIF masks taking the exception vector.
        self.waiting_for_irq = false;
        let hcr = self.read_cached_reg(self.irq_regs.hcr_el2);
        let route_el2 = (hcr & (hcr_route_mask | HCR_EL2_TGE)) != 0 && self.el3.is_some();
        let target_el =
            if matches!(from_el, ExceptionLevel::El0 | ExceptionLevel::El1) && !route_el2 {
                ExceptionLevel::El1
            } else {
                ExceptionLevel::El2
            };
        if from_el == target_el && (self.read_cached_reg(self.irq_regs.daif) & daif_mask) != 0 {
            return false;
        }
        self.enter_a64_async(from_el, target_el, kind, None, irq_stat)
    }

    /// Inject an external board-driven AArch64 `IRQ` without requiring a mounted `GicV3`.
    ///
    /// Honors `CurrentEL`, `HCR_EL2.{IMO,TGE}` routing, `DAIF.I` masking, and `VBAR_EL1`/`VBAR_EL2`.
    /// Clears `WFI` wait state even if `DAIF.I == 1` (architectural `WFI` wakeup semantics) and
    /// returns `true` when the exception vector was entered.
    pub fn inject_a64_external_irq(&mut self, irq_stat: Option<u32>) -> bool {
        self.inject_a64_external_async(A64AsyncKind::Irq, HCR_EL2_IMO, DAIF_I, irq_stat)
    }

    /// Inject an external board-driven AArch64 `FIQ` without requiring a mounted `GicV3`.
    ///
    /// Honors `CurrentEL`, `HCR_EL2.{FMO,TGE}` routing, `DAIF.F` masking, and `VBAR_EL1`/`VBAR_EL2`.
    /// Clears `WFI` wait state even if `DAIF.F == 1` (architectural `WFI` wakeup semantics) and
    /// returns `true` when the exception vector was entered.
    pub fn inject_a64_external_fiq(&mut self, irq_stat: Option<u32>) -> bool {
        self.inject_a64_external_async(A64AsyncKind::Fiq, HCR_EL2_FMO, DAIF_F, irq_stat)
    }

    /// Deliver a pending Group 0 FIQ to AArch64 `EL1` or `EL2` (when `HCR_EL2.FMO`/`TGE` is set).
    pub(crate) fn try_deliver_a64_fiq(&mut self) -> bool {
        if !self.auto_sync_paging || self.halted || self.emu.isa_info().arch != ArchId::Aarch64 {
            return false;
        }
        self.drain_a64_eoi0();
        if self.gic().is_none_or(|g| !g.has_enabled_pending_hint()) {
            return false;
        }
        let from_el = self
            .el3
            .as_ref()
            .map_or(ExceptionLevel::El1, |e| e.current_el);
        if from_el == ExceptionLevel::El3 {
            return false;
        }
        let hcr = self.read_cached_reg(self.irq_regs.hcr_el2);
        let route_el2 = (hcr & (HCR_EL2_FMO | HCR_EL2_TGE)) != 0 && self.el3.is_some();
        let target_el =
            if matches!(from_el, ExceptionLevel::El0 | ExceptionLevel::El1) && !route_el2 {
                ExceptionLevel::El1
            } else {
                ExceptionLevel::El2
            };
        if from_el == target_el && (self.read_cached_reg(self.irq_regs.daif) & DAIF_F) != 0 {
            return false;
        }
        let iar0_busy = self
            .load_extra_sysreg(KEY_ICC_IAR0_EL1)
            .unwrap_or(u64::from(GICV3_SPURIOUS_IRQ))
            != u64::from(GICV3_SPURIOUS_IRQ);
        if iar0_busy {
            return false;
        }
        let Some(irq) = self
            .gic()
            .and_then(|g| match g.iar(Some(IrqGroup::Group0)) {
                Ok(id) if id != GICV3_SPURIOUS_IRQ => Some(id),
                _ => None,
            })
        else {
            return false;
        };
        if !self.enter_a64_async(from_el, target_el, A64AsyncKind::Fiq, None, Some(irq)) {
            if let Some(gic) = self.gic() {
                let _e = gic.eoir(irq);
            }
            return false;
        }
        self.save_extra_sysreg(KEY_ICC_IAR0_EL1, u64::from(irq));
        true
    }

    /// Deliver an AArch64 SError (`EC = 0x2f`) to `EL1` or `EL2` (when `HCR_EL2.AMO`/`TGE` is set).
    pub(crate) fn try_deliver_a64_serror(&mut self, iss: u32) -> bool {
        if !self.auto_sync_paging || self.halted || self.emu.isa_info().arch != ArchId::Aarch64 {
            return false;
        }
        let from_el = self
            .el3
            .as_ref()
            .map_or(ExceptionLevel::El1, |e| e.current_el);
        if from_el == ExceptionLevel::El3 {
            return false;
        }
        let hcr = self.read_cached_reg(self.irq_regs.hcr_el2);
        let route_el2 = (hcr & (HCR_EL2_AMO | HCR_EL2_TGE)) != 0 && self.el3.is_some();
        let target_el =
            if matches!(from_el, ExceptionLevel::El0 | ExceptionLevel::El1) && !route_el2 {
                ExceptionLevel::El1
            } else {
                ExceptionLevel::El2
            };
        if from_el == target_el && (self.read_cached_reg(self.irq_regs.daif) & DAIF_A) != 0 {
            return false;
        }
        let esr = (EC_SERROR << 26) | (1u64 << 25) | u64::from(iss & 0x01ff_ffff);
        self.enter_a64_async(from_el, target_el, A64AsyncKind::Serror, Some(esr), None)
    }

    /// Deliver a pending `GicV3` IRQ (or Group 0 FIQ / virtual IRQ) to AArch64 `EL1`/`EL2`,
    /// honoring `HCR_EL2.IMO`/`FMO`/`TGE` routing and `DAIF` masking.
    pub(crate) fn try_deliver_a64_irq(&mut self) {
        if !self.auto_sync_paging || self.halted || self.emu.isa_info().arch != ArchId::Aarch64 {
            return;
        }
        self.sync_a64_vgic_maintenance();
        let icc = self.take_a64_icc_snapshot();
        if let Some(irq) = icc.eoi0
            && let Some(gic) = self.gic()
        {
            let _r = gic.eoir(irq);
        }
        self.apply_a64_sgi(icc.sgi);
        let from_el = self
            .el3
            .as_ref()
            .map_or(ExceptionLevel::El1, |e| e.current_el);
        if from_el == ExceptionLevel::El3 {
            self.flush_a64_icc_eoi(&A64IccSnapshot {
                eoi0: None,
                sgi: None,
                ..icc
            });
            return;
        }
        if icc.eoi.is_some() || icc.dir.is_some() {
            self.flush_a64_icc_eoi(&A64IccSnapshot {
                eoi0: None,
                sgi: None,
                ..icc
            });
        }
        if self.try_deliver_a64_fiq() {
            return;
        }
        self.refresh_a64_timer_fiq_line();
        if let Some(fiq_id) = self.effective_a64_fiq_pending()
            && self.inject_a64_external_fiq(Some(fiq_id))
        {
            return;
        }
        if let Some(irq_id) = self.a64_ext_irq_pending
            && self.inject_a64_external_irq(Some(irq_id))
        {
            return;
        }
        let hcr = self.read_cached_reg(self.irq_regs.hcr_el2);
        let hcr_imo = (hcr & HCR_EL2_IMO) != 0;
        let hcr_tge = (hcr & HCR_EL2_TGE) != 0;
        let route_el2 = (hcr_imo || hcr_tge) && self.el3.is_some();
        let phys_target_el =
            if matches!(from_el, ExceptionLevel::El0 | ExceptionLevel::El1) && !route_el2 {
                ExceptionLevel::El1
            } else {
                ExceptionLevel::El2
            };
        let phys_vbar = if phys_target_el == ExceptionLevel::El2 {
            self.read_cached_reg(self.irq_regs.vbar_el2)
        } else {
            self.read_cached_reg(self.irq_regs.vbar_el1)
        };
        let daif = self.read_cached_reg(self.irq_regs.daif);
        let phys_masked = from_el == phys_target_el && (daif & DAIF_I) != 0;
        let phys_irq = if phys_vbar != 0 && !phys_masked && !icc.iar_busy {
            self.gic().and_then(|gic| {
                match gic.sync_and_iar_mode(icc.pmr, icc.grp1_en, None, None, icc.eoimode) {
                    Ok(id) if id != GICV3_SPURIOUS_IRQ => Some(id),
                    _ => None,
                }
            })
        } else {
            None
        };
        if let Some(irq) = phys_irq {
            if self.enter_a64_async(from_el, phys_target_el, A64AsyncKind::Irq, None, Some(irq)) {
                self.save_extra_sysreg(KEY_ICC_IAR1, u64::from(irq));
            } else if let Some(gic) = self.gic() {
                let _e = gic.eoir(irq);
            }
            return;
        }
        if matches!(from_el, ExceptionLevel::El0 | ExceptionLevel::El1)
            && hcr_imo
            && !hcr_tge
            && self.el3.is_some()
            && !(from_el == ExceptionLevel::El1 && (daif & DAIF_I) != 0)
            && let Some(virq) = vgic_highest_pending_virq(&self.extra_sysregs)
        {
            let _ok = self.enter_a64_async(
                from_el,
                ExceptionLevel::El1,
                A64AsyncKind::Irq,
                None,
                Some(virq),
            );
        }
    }
}

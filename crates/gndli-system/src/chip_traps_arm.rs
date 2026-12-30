//! Clean-room ARMv7-A / Thumb-2 exception, `SVC`, `HVC`/`SMC` PSCI, Generic Timer, and GICv3
//! interrupt delivery helpers for full-system Linux boot (`auto_sync_paging == true`).

#![forbid(unsafe_code)]

use gndli_core::{Address, ArchId};
use gndli_emu::{MemAccessFault, MemFaultKind};

use crate::arm_sys_dec::{
    ARM_SYS_KIND_CPS, ARM_SYS_KIND_EXC_RET, ARM_SYS_KIND_LDM_USER, ARM_SYS_KIND_MRS,
    ARM_SYS_KIND_MRS_BANKED, ARM_SYS_KIND_MSR, ARM_SYS_KIND_MSR_BANKED, ARM_SYS_KIND_RFE,
    ARM_SYS_KIND_SRS,
};
use crate::boards::arm_virt_map;
use crate::chip::Chip;
use crate::error::SysExit;
use crate::periph::GICV3_SPURIOUS_IRQ;
use crate::sys_userops_arm::{
    ARM_CP15_CNTP_CTL, ARM_CP15_CNTV_CTL, ARM_CP15_DFAR, ARM_CP15_DFSR, ARM_CP15_IFAR,
    ARM_CP15_IFSR, ARM_CP15_SCTLR, ARM_CP15_VBAR, ARM_KEY_CNTP_CVAL, ARM_KEY_CNTV_CVAL,
    ARM_KEY_ICC_DIR, ARM_KEY_ICC_EOIR1, ARM_KEY_ICC_IAR1, ARM_KEY_ICC_IGRPEN1, ARM_KEY_ICC_PMR,
    load_extra_sysreg, load_u64_pair, store_extra_sysreg,
};

const ARM_MODE_USR: u64 = 0x10;
const ARM_MODE_FIQ: u64 = 0x11;
const ARM_MODE_IRQ: u64 = 0x12;
const ARM_MODE_SVC: u64 = 0x13;
const ARM_MODE_ABT: u64 = 0x17;
const ARM_MODE_SYS: u64 = 0x1f;
const ARM_MODE_MASK: u64 = 0x1f;
const CPSR_BIT_T: u64 = 1 << 5;
const CPSR_BIT_F: u64 = 1 << 6;
const CPSR_BIT_I: u64 = 1 << 7;
const CPSR_BIT_A: u64 = 1 << 8;
/// Mask of `CPSR` bits visible to ARMv7 `MRS Rd, CPSR` (`J`, `T`, `IT` read as 0 per B9.3.9).
const ARM_MRS_CPSR_MASK: u64 = 0xf8ff_03df;
const ARM_KEY_ACTIVE_MODE: u32 = 0xffff_a380;
const SCTLR_BIT_V: u64 = 1 << 13;
const SCTLR_BIT_TE: u64 = 1 << 30;
const ARM_HIVE_VBAR: u64 = 0xffff_0000;

const ARM_GPR_NAMES: [&str; 16] = [
    "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "sp", "lr",
    "pc",
];

/// Banked `SP`, `LR`, `SPSR` keys stored in `extra_sysregs` indexed by ARMv7 mode.
const fn banked_sp_key(mode: u64) -> u32 {
    0xffff_a300 | (mode as u32 & 0x1f)
}

const fn banked_lr_key(mode: u64) -> u32 {
    0xffff_a320 | (mode as u32 & 0x1f)
}

const fn banked_spsr_key(mode: u64) -> u32 {
    0xffff_a340 | (mode as u32 & 0x1f)
}

impl Chip {
    fn set_arm_reg_opt(&mut self, name: &str, val: u64) {
        if self.emu.isa_info().registers.by_name(name).is_some() {
            let _w = self.emu.set_reg(name, u128::from(val & 0xffff_ffff));
        }
    }

    fn arm_vector_base(&self) -> u64 {
        let sctlr = load_extra_sysreg(&self.extra_sysregs, ARM_CP15_SCTLR, 0);
        if (sctlr & SCTLR_BIT_V) != 0 {
            ARM_HIVE_VBAR
        } else {
            load_extra_sysreg(&self.extra_sysregs, ARM_CP15_VBAR, 0) & !0x1f
        }
    }

    fn is_arm_arch(&self) -> bool {
        matches!(self.emu.isa_info().arch, ArchId::Arm | ArchId::Thumb)
    }

    fn read_arm_gpr(&self, idx: usize) -> u64 {
        ARM_GPR_NAMES
            .get(idx)
            .map_or(0, |name| self.read_reg_u64_opt(name) & 0xffff_ffff)
    }

    fn write_arm_gpr(&mut self, idx: usize, val: u64) {
        if let Some(name) = ARM_GPR_NAMES.get(idx) {
            self.set_arm_reg_opt(name, val);
        }
    }

    fn arm_active_mode(&self) -> u64 {
        if self.priv_level() == 0 {
            return ARM_MODE_USR;
        }
        let tracked = load_extra_sysreg(&self.extra_sysregs, ARM_KEY_ACTIVE_MODE, 0);
        if tracked != 0 && (tracked & ARM_MODE_MASK) != ARM_MODE_USR {
            return tracked & ARM_MODE_MASK;
        }
        let m = self.read_reg_u64_opt("cpsr") & ARM_MODE_MASK;
        if m != 0 && m != ARM_MODE_USR {
            m
        } else {
            ARM_MODE_SVC
        }
    }

    fn set_arm_active_mode(&mut self, mode: u64) {
        store_extra_sysreg(
            &self.extra_sysregs,
            ARM_KEY_ACTIVE_MODE,
            mode & ARM_MODE_MASK,
        );
    }

    fn is_arm_in_thumb(&self) -> bool {
        if let Some(cf) = self.emu.isa_info().context_field("TMode") {
            return matches!(self.emu.context().get(cf), Ok(v) if v != 0);
        }
        (self.read_reg_u64_opt("TB") & 1) != 0
    }

    fn pack_arm_cpsr(&self, include_t: bool) -> u64 {
        let mode = self.arm_active_mode();
        let mut cpsr = (self.read_reg_u64_opt("cpsr") & 0x07ff_ffe0) | mode;
        let ng = self.read_reg_u64_opt("NG") & 1;
        let zr = self.read_reg_u64_opt("ZR") & 1;
        let cy = self.read_reg_u64_opt("CY") & 1;
        let ov = self.read_reg_u64_opt("OV") & 1;
        let q = self.read_reg_u64_opt("Q") & 1;
        cpsr |= (ng << 31) | (zr << 30) | (cy << 29) | (ov << 28) | (q << 27);
        if include_t {
            if self.is_arm_in_thumb() {
                cpsr |= CPSR_BIT_T;
            } else {
                cpsr &= !CPSR_BIT_T;
            }
            cpsr
        } else {
            cpsr & ARM_MRS_CPSR_MASK
        }
    }

    fn unpack_arm_nzcvq(&mut self, cpsr: u64) {
        self.set_arm_reg_opt("NG", (cpsr >> 31) & 1);
        self.set_arm_reg_opt("ZR", (cpsr >> 30) & 1);
        self.set_arm_reg_opt("CY", (cpsr >> 29) & 1);
        self.set_arm_reg_opt("OV", (cpsr >> 28) & 1);
        self.set_arm_reg_opt("Q", (cpsr >> 27) & 1);
    }

    fn switch_arm_mode_bank(&mut self, from_mode: u64, to_mode: u64) {
        let fm = from_mode & ARM_MODE_MASK;
        let tm = to_mode & ARM_MODE_MASK;
        let f_sp = if fm == ARM_MODE_SYS { ARM_MODE_USR } else { fm };
        let t_sp = if tm == ARM_MODE_SYS { ARM_MODE_USR } else { tm };
        if fm != tm {
            if !matches!(fm, ARM_MODE_USR | ARM_MODE_SYS) {
                let spsr = self.read_reg_u64_opt("spsr");
                store_extra_sysreg(&self.extra_sysregs, banked_spsr_key(fm), spsr);
                if fm == ARM_MODE_SVC {
                    self.set_arm_reg_opt("spsr_svc", spsr);
                }
            }
            if !matches!(tm, ARM_MODE_USR | ARM_MODE_SYS) {
                let next_spsr = load_extra_sysreg(&self.extra_sysregs, banked_spsr_key(tm), 0);
                self.set_arm_reg_opt("spsr", next_spsr);
            }
        }
        if f_sp != t_sp {
            let sp = self.read_reg_u64_opt("sp");
            let lr = self.read_reg_u64_opt("lr");
            store_extra_sysreg(&self.extra_sysregs, banked_sp_key(f_sp), sp);
            store_extra_sysreg(&self.extra_sysregs, banked_lr_key(f_sp), lr);
            if f_sp == ARM_MODE_SVC {
                self.set_arm_reg_opt("r13_svc", sp);
                self.set_arm_reg_opt("r14_svc", lr);
            }
            if f_sp == ARM_MODE_FIQ || t_sp == ARM_MODE_FIQ {
                let from_fiq = f_sp == ARM_MODE_FIQ;
                for r in 8..=12usize {
                    let cur = self.read_arm_gpr(r);
                    let save_k = if from_fiq {
                        0xffff_a368 | (r as u32)
                    } else {
                        0xffff_a360 | ((r - 8) as u32)
                    };
                    let load_k = if from_fiq {
                        0xffff_a360 | ((r - 8) as u32)
                    } else {
                        0xffff_a368 | (r as u32)
                    };
                    store_extra_sysreg(&self.extra_sysregs, save_k, cur);
                    let next = load_extra_sysreg(&self.extra_sysregs, load_k, 0);
                    self.write_arm_gpr(r, next);
                }
            }
            let next_sp = load_extra_sysreg(&self.extra_sysregs, banked_sp_key(t_sp), 0);
            let next_lr = load_extra_sysreg(&self.extra_sysregs, banked_lr_key(t_sp), 0);
            self.set_arm_reg_opt("sp", next_sp);
            self.set_arm_reg_opt("lr", next_lr);
        }
        self.set_arm_active_mode(tm);
    }

    pub(crate) fn is_arm_in_it_block(&self) -> bool {
        let info = self.emu.isa_info();
        let ctx = self.emu.context();
        if let Some(cf) = info.context_field("itmode")
            && matches!(ctx.get(cf), Ok(v) if v != 0)
        {
            return true;
        }
        if let Some(cf) = info.context_field("cond_mask")
            && matches!(ctx.get(cf), Ok(v) if v != 0)
        {
            return true;
        }
        false
    }

    fn set_arm_thumb_mode(&mut self, thumb: bool) {
        self.set_arm_reg_opt("TB", u64::from(thumb));
        let mut ctx = self.emu.context();
        if let Some(cf) = self.emu.isa_info().context_field("TMode").cloned()
            && let Ok(next_ctx) = ctx.with_field(&cf, u64::from(thumb))
        {
            ctx = next_ctx;
        }
        if let Some(cf) = self.emu.isa_info().context_field("condit").cloned()
            && let Ok(next_ctx) = ctx.with_field(&cf, 0)
        {
            ctx = next_ctx;
        }
        if let Some(cf) = self.emu.isa_info().context_field("itmode").cloned()
            && let Ok(next_ctx) = ctx.with_field(&cf, 0)
        {
            ctx = next_ctx;
        }
        self.emu.set_context(ctx);
    }

    fn enter_arm_exception(&mut self, vec_offset: u64, target_mode: u64, saved_lr: u64) -> bool {
        let base = self.arm_vector_base();
        let sctlr = load_extra_sysreg(&self.extra_sysregs, ARM_CP15_SCTLR, 0);
        if base == 0 && (sctlr & 1) != 0 {
            return false;
        }
        let target = base.wrapping_add(vec_offset);
        let pc = self.emu.pc().offset;
        if target == pc {
            return false;
        }
        let old_cpsr = self.pack_arm_cpsr(true);
        let old_mode = old_cpsr & ARM_MODE_MASK;
        self.switch_arm_mode_bank(old_mode, target_mode);
        store_extra_sysreg(&self.extra_sysregs, banked_spsr_key(target_mode), old_cpsr);
        self.set_arm_reg_opt("spsr", old_cpsr);
        if target_mode == ARM_MODE_SVC {
            self.set_arm_reg_opt("spsr_svc", old_cpsr);
        }
        self.set_arm_reg_opt("lr", saved_lr);
        let thumb_exc = (sctlr & SCTLR_BIT_TE) != 0;
        let mut new_cpsr = (old_cpsr & !(ARM_MODE_MASK | CPSR_BIT_T)) | target_mode | CPSR_BIT_I;
        if matches!(target_mode, ARM_MODE_ABT | ARM_MODE_IRQ) {
            new_cpsr |= CPSR_BIT_A;
        }
        if thumb_exc {
            new_cpsr |= CPSR_BIT_T;
        }
        self.set_arm_reg_opt("cpsr", new_cpsr);
        self.set_arm_thumb_mode(thumb_exc);
        self.priv_level_override = Some(if target_mode == ARM_MODE_USR { 0 } else { 1 });
        self.waiting_for_irq = false;
        self.sync_mmu_mode();
        let space = self.default_space();
        self.emu.set_pc(Address::new(space, target));
        true
    }

    /// Handle minimal ARMv7 SMCCC/PSCI 1.1 `HVC`/`SMC` firmware calls when `auto_sync_paging`
    /// is active (reads `r0`/`r1`, writes return code to `r0`).
    pub(crate) fn handle_arm_psci(&mut self, next_addr: u64) -> Option<SysExit> {
        let fid = self.read_reg_u64_opt("r0") as u32;
        let arg1 = self.read_reg_u64_opt("r1");
        let (ret, halt): (i32, bool) = match fid {
            0x8000_0000 => (0x0001_0002, false), // SMCCC_VERSION 1.2
            0x8000_0001 => {
                let ok = arg1 == 0x8000_0000 || arg1 == 0x8000_0001;
                (if ok { 0 } else { -1 }, false)
            }
            0x8400_0000 => (0x0001_0001, false), // PSCI_VERSION 1.1
            0x8400_0008 | 0x8400_0009 => (0, true), // SYSTEM_OFF / SYSTEM_RESET
            0x8400_000a => {
                let sup = matches!(
                    arg1 as u32,
                    0x8400_0000 | 0x8400_0008 | 0x8400_0009 | 0x8400_0003 | 0x8400_0004
                );
                (if sup { 0 } else { -1 }, false)
            }
            0x8400_0003 => (-2, false), // CPU_ON (single core)
            0x8400_0004 => (if arg1 == 0 { 0 } else { 1 }, false), // AFFINITY_INFO
            _ => (-1, false),
        };
        self.set_arm_reg_opt("r0", u64::from(ret as u32));
        let space = self.default_space();
        self.emu.set_pc(Address::new(space, next_addr));
        if halt {
            self.halted = true;
            self.emu.cpu_mut().halted = true;
            Some(SysExit::Halted)
        } else {
            None
        }
    }

    /// Deliver an ARMv7 `SVC` exception to `VBAR + 0x08` (`LR_svc = next_addr`).
    pub(crate) fn try_deliver_arm_svc(&mut self, next_addr: u64) -> bool {
        if !self.auto_sync_paging || !self.is_arm_arch() {
            return false;
        }
        self.enter_arm_exception(0x08, ARM_MODE_SVC, next_addr)
    }

    /// Deliver an ARMv7 Data Abort (`VBAR + 0x10`) or Prefetch Abort (`VBAR + 0x0c`).
    pub(crate) fn try_deliver_arm_abort(
        &mut self,
        fault_addr: Address,
        kind: MemFaultKind,
    ) -> bool {
        if self.cortex_m_rt.is_some() {
            return self.cortex_m_handle_mem_fault(fault_addr, kind);
        }
        if !self.auto_sync_paging || !self.is_arm_arch() || fault_addr.space != self.default_space()
        {
            return false;
        }
        let pc = self.emu.pc().offset;
        let space = self.default_space();
        let mem_op =
            self.inspect_faulting_mem_insn(Address::new(space, pc), space, fault_addr.offset);
        let is_prefetch = matches!(kind, MemFaultKind::NoExec)
            || (!matches!(kind, MemFaultKind::NoRead | MemFaultKind::NoWrite)
                && mem_op.is_none()
                && fault_addr.offset == pc);
        let fs = if matches!(kind, MemFaultKind::Unmapped) {
            0x07u64 // Translation fault, page
        } else {
            0x0fu64 // Permission fault, page
        };
        if is_prefetch {
            store_extra_sysreg(&self.extra_sysregs, ARM_CP15_IFSR, fs);
            store_extra_sysreg(&self.extra_sysregs, ARM_CP15_IFAR, fault_addr.offset);
            self.enter_arm_exception(0x0c, ARM_MODE_ABT, pc.wrapping_add(4))
        } else {
            let is_write =
                matches!(kind, MemFaultKind::NoWrite) || mem_op.is_some_and(|(w, _, _)| w);
            let dfsr = if is_write { fs | (1 << 11) } else { fs };
            store_extra_sysreg(&self.extra_sysregs, ARM_CP15_DFSR, dfsr);
            store_extra_sysreg(&self.extra_sysregs, ARM_CP15_DFAR, fault_addr.offset);
            self.enter_arm_exception(0x10, ARM_MODE_ABT, pc.wrapping_add(8))
        }
    }

    /// Update ARMv7 Generic Timer comparators (PPI 27 virtual, PPI 30 physical) and GICv3 IRQs.
    pub(crate) fn tick_arm_timer_and_gic(&mut self, now_ticks: u64) {
        if !self.auto_sync_paging || !self.is_arm_arch() {
            return;
        }
        self.sync_arm_timer_channel(
            now_ticks,
            ARM_CP15_CNTV_CTL,
            ARM_KEY_CNTV_CVAL,
            arm_virt_map::TIMER_IRQ,
        );
        self.sync_arm_timer_channel(now_ticks, ARM_CP15_CNTP_CTL, ARM_KEY_CNTP_CVAL, 30);
        self.drain_arm_gic_eoi();
        self.try_deliver_arm_irq();
    }

    fn sync_arm_timer_channel(
        &mut self,
        now_ticks: u64,
        ctl_key: u32,
        cval_lo_key: u32,
        ppi_irq: u32,
    ) {
        let mut ctl = load_extra_sysreg(&self.extra_sysregs, ctl_key, 0);
        let enabled = (ctl & 1) != 0;
        let masked = (ctl & 2) != 0;
        let cval = load_u64_pair(&self.extra_sysregs, cval_lo_key);
        let fired = enabled && now_ticks >= cval;
        if fired {
            ctl |= 1 << 2;
        } else {
            ctl &= !(1 << 2);
        }
        store_extra_sysreg(&self.extra_sysregs, ctl_key, ctl);
        if let Some(gic) = self.gic() {
            if fired && !masked {
                let _r = gic.set_pending(ppi_irq);
                self.waiting_for_irq = false;
            } else {
                let _r = gic.clear_pending(ppi_irq);
            }
        }
    }

    fn drain_arm_gic_eoi(&self) {
        let (eoi, dir) = match self.extra_sysregs.lock() {
            Ok(mut g) => (g.remove(&ARM_KEY_ICC_EOIR1), g.remove(&ARM_KEY_ICC_DIR)),
            Err(_p) => (None, None),
        };
        if (eoi.is_some() || dir.is_some())
            && let Some(gic) = self.gic()
        {
            if let Some(irq) = eoi {
                let _r = gic.eoir(irq as u32);
            }
            if let Some(irq) = dir {
                let _r = gic.deactivate(irq as u32);
            }
        }
    }

    fn take_arm_icc_snapshot(&self) -> ArmIccSnapshot {
        match self.extra_sysregs.lock() {
            Ok(mut g) => {
                let eoi = g.remove(&ARM_KEY_ICC_EOIR1).map(|v| v as u32);
                let dir = g.remove(&ARM_KEY_ICC_DIR).map(|v| v as u32);
                let iar_busy = g
                    .get(&ARM_KEY_ICC_IAR1)
                    .copied()
                    .unwrap_or(u64::from(GICV3_SPURIOUS_IRQ))
                    != u64::from(GICV3_SPURIOUS_IRQ);
                let pmr = g.get(&ARM_KEY_ICC_PMR).copied().unwrap_or(0xff) as u8;
                let grp1_en = (g.get(&ARM_KEY_ICC_IGRPEN1).copied().unwrap_or(1) & 1) != 0;
                ArmIccSnapshot {
                    eoi,
                    dir,
                    iar_busy,
                    pmr,
                    grp1_en,
                }
            }
            Err(_p) => ArmIccSnapshot {
                eoi: None,
                dir: None,
                iar_busy: false,
                pmr: 0xff,
                grp1_en: true,
            },
        }
    }

    fn extra_sysregs_has_arm_eoi(&self) -> bool {
        self.extra_sysregs
            .lock()
            .is_ok_and(|g| g.contains_key(&ARM_KEY_ICC_EOIR1) || g.contains_key(&ARM_KEY_ICC_DIR))
    }

    fn flush_arm_icc_eoi(&self, eoi: Option<u32>, dir: Option<u32>) {
        if (eoi.is_some() || dir.is_some())
            && let Some(gic) = self.gic()
        {
            if let Some(irq) = eoi {
                let _r = gic.eoir(irq);
            }
            if let Some(irq) = dir {
                let _r = gic.deactivate(irq);
            }
        }
    }

    /// Deliver a pending `GicV3` IRQ to ARMv7 (`VBAR + 0x18`) when `CPSR.I == 0`.
    pub(crate) fn try_deliver_arm_irq(&mut self) {
        if self.cortex_m_rt.is_some() {
            self.cortex_m_poll_and_deliver_irq();
            return;
        }
        if !self.auto_sync_paging || self.halted || !self.is_arm_arch() {
            return;
        }
        let irq_masked = (self.read_cached_cpsr() & CPSR_BIT_I) != 0 || self.is_arm_in_it_block();
        let icc = self.take_arm_icc_snapshot();
        if irq_masked || icc.iar_busy {
            self.flush_arm_icc_eoi(icc.eoi, icc.dir);
            return;
        }
        let irq = match self.gic() {
            Some(gic) => match gic.sync_and_iar(icc.pmr, icc.grp1_en, icc.eoi, icc.dir) {
                Ok(id) if id != GICV3_SPURIOUS_IRQ => id,
                _ => return,
            },
            None => return,
        };
        let ret_pc = self.emu.pc().offset.wrapping_add(4);
        store_extra_sysreg(&self.extra_sysregs, ARM_KEY_ICC_IAR1, u64::from(irq));
        if self.enter_arm_exception(0x18, ARM_MODE_IRQ, ret_pc) {
            self.last_delivered_irq = Some(irq);
            self.irq_count = self.irq_count.saturating_add(1);
        } else {
            store_extra_sysreg(
                &self.extra_sysregs,
                ARM_KEY_ICC_IAR1,
                u64::from(GICV3_SPURIOUS_IRQ),
            );
            if let Some(gic) = self.gic() {
                let _e = gic.eoir(irq);
            }
        }
    }

    /// Return `true` when an ARMv7 `GicV3` IRQ is pending while `CPSR.I == 1` or inside a
    /// Thumb-2 `IT` block (wakes `WFI` and arms unmask exit or single-step until deliverable).
    pub(crate) fn has_masked_pending_arm_irq(&mut self) -> bool {
        if self.cortex_m_rt.is_some() {
            return self.cortex_m_has_masked_pending_irq();
        }
        if !self.auto_sync_paging || self.halted || !self.is_arm_arch() {
            return false;
        }
        let masked = (self.read_cached_cpsr() & CPSR_BIT_I) != 0 || self.is_arm_in_it_block();
        if !masked {
            return false;
        }
        if self
            .gic()
            .is_some_and(|gic| !gic.has_enabled_pending_hint())
            && !self.extra_sysregs_has_arm_eoi()
        {
            return false;
        }
        let icc = self.take_arm_icc_snapshot();
        if icc.iar_busy {
            self.flush_arm_icc_eoi(icc.eoi, icc.dir);
            return false;
        }
        let has = self.gic().is_some_and(|gic| {
            matches!(
                gic.sync_and_highest_pending(icc.pmr, icc.grp1_en, icc.eoi, icc.dir),
                Ok(Some(_))
            )
        });
        if has {
            self.waiting_for_irq = false;
        }
        has
    }

    /// Execute an intercepted ARMv7-A / Thumb-2 system instruction (`MRS`/`MSR`, `SUBS PC, LR`,
    /// `MOVS PC, LR`, `RFE`, `SRS`, `CPS #mode`, or `LDM/STM ^`).
    pub(crate) fn handle_arm_sys_insn(
        &mut self,
        kind: u64,
        word: u32,
        is_thumb: bool,
        next_addr: u64,
    ) -> Option<SysExit> {
        if self.cortex_m_rt.is_some() {
            return self.cortex_m_handle_sys_insn(kind, word, next_addr);
        }
        let space = self.default_space();
        let priv_lvl = self.priv_level();
        let mut branched = false;
        match kind {
            ARM_SYS_KIND_MRS => {
                let (read_spsr, rd) = if is_thumb {
                    (((word >> 20) & 1) != 0, ((word >> 8) & 0xf) as usize)
                } else {
                    (((word >> 22) & 1) != 0, ((word >> 12) & 0xf) as usize)
                };
                if read_spsr && priv_lvl == 0 {
                    return Some(SysExit::TrustViolation {
                        chip: self.id,
                        addr: self.emu.pc().offset,
                        initiator: crate::trust::InitiatorId::Cpu(self.id),
                        security: self.security,
                        reason: "ARM `MRS SPSR` denied in USR mode".to_string(),
                    });
                }
                let val = if read_spsr {
                    self.read_reg_u64_opt("spsr")
                } else {
                    self.pack_arm_cpsr(false)
                };
                self.write_arm_gpr(rd, val);
            }
            ARM_SYS_KIND_MSR => {
                let (write_spsr, field_mask, src_val) = if is_thumb {
                    let spsr = ((word >> 20) & 1) != 0;
                    let rn = ((word >> 16) & 0xf) as usize;
                    let mask = ((word >> 8) & 0xf) as u8;
                    (spsr, mask, self.read_arm_gpr(rn))
                } else {
                    let is_imm = ((word >> 25) & 1) != 0;
                    let spsr = ((word >> 22) & 1) != 0;
                    let mask = ((word >> 16) & 0xf) as u8;
                    let val = if is_imm {
                        let imm8 = word & 0xff;
                        let rot = ((word >> 8) & 0xf) * 2;
                        u64::from(imm8.rotate_right(rot))
                    } else {
                        self.read_arm_gpr((word & 0xf) as usize)
                    };
                    (spsr, mask, val)
                };
                let mut bit_mask = 0u64;
                if (field_mask & 1) != 0 {
                    bit_mask |= 0x0000_00ff;
                }
                if (field_mask & 2) != 0 {
                    bit_mask |= 0x0000_ff00;
                }
                if (field_mask & 4) != 0 {
                    bit_mask |= 0x00ff_0000;
                }
                if (field_mask & 8) != 0 {
                    bit_mask |= 0xff00_0000;
                }
                if write_spsr {
                    if priv_lvl == 0 {
                        return Some(SysExit::TrustViolation {
                            chip: self.id,
                            addr: self.emu.pc().offset,
                            initiator: crate::trust::InitiatorId::Cpu(self.id),
                            security: self.security,
                            reason: "ARM `MSR SPSR` denied in USR mode".to_string(),
                        });
                    }
                    let cur = self.read_reg_u64_opt("spsr");
                    let next = (cur & !bit_mask) | (src_val & bit_mask);
                    self.set_arm_reg_opt("spsr", next);
                    let mode = self.arm_active_mode();
                    store_extra_sysreg(&self.extra_sysregs, banked_spsr_key(mode), next);
                    if mode == ARM_MODE_SVC {
                        self.set_arm_reg_opt("spsr_svc", next);
                    }
                } else {
                    // Per ARMv7-A B9.3.10, `MSR CPSR` cannot modify J/T/IT bits; in USR mode,
                    // only APSR flags (NZCVQ and GE) are writable (c/x bytes are ignored).
                    let allowed = if priv_lvl == 0 {
                        bit_mask & 0xf80f_0000
                    } else {
                        bit_mask & ARM_MRS_CPSR_MASK
                    };
                    let cur = self.pack_arm_cpsr(true);
                    let old_mode = cur & ARM_MODE_MASK;
                    let next = (cur & !allowed) | (src_val & allowed);
                    let new_mode = next & ARM_MODE_MASK;
                    if priv_lvl >= 1 && new_mode != old_mode && is_valid_arm_mode(new_mode) {
                        self.switch_arm_mode_bank(old_mode, new_mode);
                        self.priv_level_override =
                            Some(if new_mode == ARM_MODE_USR { 0 } else { 1 });
                        self.sync_mmu_mode();
                    }
                    self.set_arm_reg_opt("cpsr", next);
                    if (allowed & 0xf800_0000) != 0 {
                        self.unpack_arm_nzcvq(next);
                    }
                }
            }
            ARM_SYS_KIND_MRS_BANKED | ARM_SYS_KIND_MSR_BANKED => {
                if priv_lvl == 0 {
                    return Some(SysExit::TrustViolation {
                        chip: self.id,
                        addr: self.emu.pc().offset,
                        initiator: crate::trust::InitiatorId::Cpu(self.id),
                        security: self.security,
                        reason: "ARM banked `MRS`/`MSR` denied in USR mode".to_string(),
                    });
                }
            }
            ARM_SYS_KIND_EXC_RET => {
                if priv_lvl == 0 {
                    return Some(SysExit::TrustViolation {
                        chip: self.id,
                        addr: self.emu.pc().offset,
                        initiator: crate::trust::InitiatorId::Cpu(self.id),
                        security: self.security,
                        reason: "ARM exception return denied in USR mode".to_string(),
                    });
                }
                let lr = self.read_reg_u64_opt("lr") & 0xffff_ffff;
                let target = if is_thumb {
                    lr.wrapping_sub(u64::from(word & 0xff))
                } else if (word & 0x0fff_ffff) == 0x01b0_f00e {
                    lr
                } else {
                    let imm8 = word & 0xff;
                    let rot = ((word >> 8) & 0xf) * 2;
                    lr.wrapping_sub(u64::from(imm8.rotate_right(rot)))
                };
                let spsr = self.read_reg_u64_opt("spsr");
                self.finish_arm_exception_return(target, spsr);
                branched = true;
            }
            ARM_SYS_KIND_RFE => {
                if priv_lvl == 0 {
                    return Some(SysExit::TrustViolation {
                        chip: self.id,
                        addr: self.emu.pc().offset,
                        initiator: crate::trust::InitiatorId::Cpu(self.id),
                        security: self.security,
                        reason: "ARM `RFE` denied in USR mode".to_string(),
                    });
                }
                let (p, u, w, rn) = if is_thumb {
                    let is_ia = ((word >> 23) & 1) != 0;
                    (
                        !is_ia,
                        is_ia,
                        ((word >> 21) & 1) != 0,
                        ((word >> 16) & 0xf) as usize,
                    )
                } else {
                    (
                        ((word >> 24) & 1) != 0,
                        ((word >> 23) & 1) != 0,
                        ((word >> 21) & 1) != 0,
                        ((word >> 16) & 0xf) as usize,
                    )
                };
                let base = self.read_arm_gpr(rn);
                let addr = match (p, u) {
                    (false, false) => base.wrapping_sub(4), // DA
                    (false, true) => base,                  // IA
                    (true, false) => base.wrapping_sub(8),  // DB
                    (true, true) => base.wrapping_add(4),   // IB
                };
                let mut buf = [0u8; 8];
                if let Err(fault) = self
                    .emu
                    .mmu_mut()
                    .read_bytes(Address::new(space, addr), &mut buf)
                {
                    return self.handle_arm_mem_fault(fault, "RFE");
                }
                let new_pc = u64::from(u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]));
                let new_cpsr = u64::from(u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]));
                if w {
                    let wb = if u {
                        base.wrapping_add(8)
                    } else {
                        base.wrapping_sub(8)
                    };
                    self.write_arm_gpr(rn, wb);
                }
                self.finish_arm_exception_return(new_pc, new_cpsr);
                branched = true;
            }
            ARM_SYS_KIND_SRS => {
                if priv_lvl == 0 {
                    return Some(SysExit::TrustViolation {
                        chip: self.id,
                        addr: self.emu.pc().offset,
                        initiator: crate::trust::InitiatorId::Cpu(self.id),
                        security: self.security,
                        reason: "ARM `SRS` denied in USR mode".to_string(),
                    });
                }
                let (p, u, w, target_mode) = if is_thumb {
                    let is_ia = ((word >> 23) & 1) != 0;
                    (
                        !is_ia,
                        is_ia,
                        ((word >> 21) & 1) != 0,
                        u64::from(word & 0x1f),
                    )
                } else {
                    (
                        ((word >> 24) & 1) != 0,
                        ((word >> 23) & 1) != 0,
                        ((word >> 21) & 1) != 0,
                        u64::from(word & 0x1f),
                    )
                };
                let cur_mode = self.arm_active_mode();
                let t_sp_mode = if target_mode == ARM_MODE_SYS {
                    ARM_MODE_USR
                } else {
                    target_mode
                };
                let c_sp_mode = if cur_mode == ARM_MODE_SYS {
                    ARM_MODE_USR
                } else {
                    cur_mode
                };
                let base = if t_sp_mode == c_sp_mode {
                    self.read_reg_u64_opt("sp")
                } else {
                    load_extra_sysreg(&self.extra_sysregs, banked_sp_key(t_sp_mode), 0)
                };
                let addr = match (p, u) {
                    (false, false) => base.wrapping_sub(4),
                    (false, true) => base,
                    (true, false) => base.wrapping_sub(8),
                    (true, true) => base.wrapping_add(4),
                };
                let lr = self.read_reg_u64_opt("lr") as u32;
                let spsr = self.read_reg_u64_opt("spsr") as u32;
                let mut buf = [0u8; 8];
                buf[0..4].copy_from_slice(&lr.to_le_bytes());
                buf[4..8].copy_from_slice(&spsr.to_le_bytes());
                if let Err(fault) = self
                    .emu
                    .mmu_mut()
                    .write_bytes(Address::new(space, addr), &buf)
                {
                    return self.handle_arm_mem_fault(fault, "SRS");
                }
                if w {
                    let wb = if u {
                        base.wrapping_add(8)
                    } else {
                        base.wrapping_sub(8)
                    };
                    if t_sp_mode == c_sp_mode {
                        self.set_arm_reg_opt("sp", wb);
                    } else {
                        store_extra_sysreg(&self.extra_sysregs, banked_sp_key(t_sp_mode), wb);
                    }
                }
            }
            ARM_SYS_KIND_CPS => {
                // Per ARMv7-A B9.3.2, CPS is a NOP in User mode (PL0).
                if priv_lvl >= 1 {
                    let (imod, a, i, f, mode) = if is_thumb {
                        (
                            (word >> 9) & 0x3,
                            ((word >> 7) & 1) != 0,
                            ((word >> 6) & 1) != 0,
                            ((word >> 5) & 1) != 0,
                            u64::from(word & 0x1f),
                        )
                    } else {
                        (
                            (word >> 18) & 0x3,
                            ((word >> 8) & 1) != 0,
                            ((word >> 7) & 1) != 0,
                            ((word >> 6) & 1) != 0,
                            u64::from(word & 0x1f),
                        )
                    };
                    let mut cpsr = self.pack_arm_cpsr(true);
                    let old_mode = cpsr & ARM_MODE_MASK;
                    if imod == 2 {
                        if a {
                            cpsr &= !CPSR_BIT_A;
                        }
                        if i {
                            cpsr &= !CPSR_BIT_I;
                        }
                        if f {
                            cpsr &= !CPSR_BIT_F;
                        }
                    } else if imod == 3 {
                        if a {
                            cpsr |= CPSR_BIT_A;
                        }
                        if i {
                            cpsr |= CPSR_BIT_I;
                        }
                        if f {
                            cpsr |= CPSR_BIT_F;
                        }
                    }
                    if is_valid_arm_mode(mode) && mode != old_mode {
                        self.switch_arm_mode_bank(old_mode, mode);
                        cpsr = (cpsr & !ARM_MODE_MASK) | mode;
                        self.priv_level_override = Some(if mode == ARM_MODE_USR { 0 } else { 1 });
                        self.sync_mmu_mode();
                    }
                    self.set_arm_reg_opt("cpsr", cpsr);
                }
            }
            ARM_SYS_KIND_LDM_USER => {
                if priv_lvl == 0 {
                    return Some(SysExit::TrustViolation {
                        chip: self.id,
                        addr: self.emu.pc().offset,
                        initiator: crate::trust::InitiatorId::Cpu(self.id),
                        security: self.security,
                        reason: "ARM `LDM/STM ^` denied in USR mode".to_string(),
                    });
                }
                let p = ((word >> 24) & 1) != 0;
                let u = ((word >> 23) & 1) != 0;
                let w = ((word >> 21) & 1) != 0;
                let is_load = ((word >> 20) & 1) != 0;
                let rn = ((word >> 16) & 0xf) as usize;
                let regs = word & 0xffff;
                let count = u64::from(regs.count_ones());
                let base = self.read_arm_gpr(rn);
                let start = match (p, u) {
                    (false, false) => base.wrapping_sub(count * 4).wrapping_add(4),
                    (false, true) => base,
                    (true, false) => base.wrapping_sub(count * 4),
                    (true, true) => base.wrapping_add(4),
                };
                let exc_ret = is_load && (regs & (1 << 15)) != 0;
                let cur_mode = self.arm_active_mode();
                let mut cur_addr = start;
                let mut new_pc = 0u64;
                for r in 0..16usize {
                    if (regs & (1 << r)) == 0 {
                        continue;
                    }
                    let mut raw = [0u8; 4];
                    if is_load {
                        if let Err(fault) = self
                            .emu
                            .mmu_mut()
                            .read_bytes(Address::new(space, cur_addr), &mut raw)
                        {
                            return self.handle_arm_mem_fault(fault, "LDM^");
                        }
                        let val = u64::from(u32::from_le_bytes(raw));
                        if r == 15 {
                            new_pc = val;
                        } else if !exc_ret && cur_mode == ARM_MODE_FIQ && (8..=12).contains(&r) {
                            store_extra_sysreg(
                                &self.extra_sysregs,
                                0xffff_a360 | ((r - 8) as u32),
                                val,
                            );
                        } else if !exc_ret && matches!(r, 13 | 14) && cur_mode != ARM_MODE_USR {
                            let k = if r == 13 {
                                banked_sp_key(ARM_MODE_USR)
                            } else {
                                banked_lr_key(ARM_MODE_USR)
                            };
                            store_extra_sysreg(&self.extra_sysregs, k, val);
                        } else {
                            self.write_arm_gpr(r, val);
                        }
                    } else {
                        let val = if cur_mode == ARM_MODE_FIQ && (8..=12).contains(&r) {
                            load_extra_sysreg(
                                &self.extra_sysregs,
                                0xffff_a360 | ((r - 8) as u32),
                                0,
                            )
                        } else if matches!(r, 13 | 14) && cur_mode != ARM_MODE_USR {
                            let k = if r == 13 {
                                banked_sp_key(ARM_MODE_USR)
                            } else {
                                banked_lr_key(ARM_MODE_USR)
                            };
                            load_extra_sysreg(&self.extra_sysregs, k, 0)
                        } else {
                            self.read_arm_gpr(r)
                        };
                        raw = (val as u32).to_le_bytes();
                        if let Err(fault) = self
                            .emu
                            .mmu_mut()
                            .write_bytes(Address::new(space, cur_addr), &raw)
                        {
                            return self.handle_arm_mem_fault(fault, "STM^");
                        }
                    }
                    cur_addr = cur_addr.wrapping_add(4);
                }
                if w && exc_ret {
                    let wb = if u {
                        base.wrapping_add(count * 4)
                    } else {
                        base.wrapping_sub(count * 4)
                    };
                    self.write_arm_gpr(rn, wb);
                }
                if exc_ret {
                    let spsr = self.read_reg_u64_opt("spsr");
                    self.finish_arm_exception_return(new_pc, spsr);
                    branched = true;
                }
            }
            _ => {}
        }
        if !branched {
            self.emu.set_pc(Address::new(space, next_addr));
        }
        self.try_deliver_arm_irq();
        None
    }

    fn handle_arm_mem_fault(&mut self, fault: MemAccessFault, op: &str) -> Option<SysExit> {
        match fault {
            MemAccessFault::Fault { addr, kind } => {
                if self.try_deliver_arm_abort(addr, kind) {
                    None
                } else {
                    Some(SysExit::BusFault {
                        chip: self.id,
                        addr: addr.offset,
                        reason: format!("{op} memory fault: {kind}"),
                    })
                }
            }
            MemAccessFault::Watchpoint { addr, is_write } => Some(SysExit::EmuExit {
                chip: self.id,
                exit: gndli_emu::EmuExit::Watchpoint { addr, is_write },
            }),
        }
    }

    /// Switch ARMv7 processor mode (banking `SP`/`LR`/`SPSR`/`R8..=R12_fiq`, updating `CPSR`,
    /// `ARM_KEY_ACTIVE_MODE`, `priv_level_override`, and `MmuMode`) for `set*Mode` fallback ops.
    pub(crate) fn handle_arm_set_mode(&mut self, mode: u64, next_addr: u64) {
        let space = self.default_space();
        if self.priv_level() < 1 || !is_valid_arm_mode(mode) {
            self.emu.set_pc(Address::new(space, next_addr));
            return;
        }
        let old_mode = self.arm_active_mode();
        if mode != old_mode {
            self.switch_arm_mode_bank(old_mode, mode);
            self.priv_level_override = Some(if mode == ARM_MODE_USR { 0 } else { 1 });
            self.sync_mmu_mode();
        }
        let cpsr = (self.pack_arm_cpsr(true) & !ARM_MODE_MASK) | (mode & ARM_MODE_MASK);
        self.set_arm_reg_opt("cpsr", cpsr);
        self.emu.set_pc(Address::new(space, next_addr));
    }

    fn finish_arm_exception_return(&mut self, target: u64, new_cpsr: u64) {
        let old_mode = self.arm_active_mode();
        let new_mode = new_cpsr & ARM_MODE_MASK;
        let effective_mode = if is_valid_arm_mode(new_mode) {
            if new_mode != old_mode {
                self.switch_arm_mode_bank(old_mode, new_mode);
            }
            new_mode
        } else {
            // Reject illegal CPSR.M bits: keep the prior valid processor mode and privilege.
            old_mode
        };
        let sanitized_cpsr = (new_cpsr & !ARM_MODE_MASK) | (effective_mode & ARM_MODE_MASK);
        let thumb = (sanitized_cpsr & CPSR_BIT_T) != 0;
        self.set_arm_reg_opt("cpsr", sanitized_cpsr);
        self.unpack_arm_nzcvq(sanitized_cpsr);
        self.set_arm_thumb_mode(thumb);
        self.priv_level_override = Some(if effective_mode == ARM_MODE_USR { 0 } else { 1 });
        self.sync_mmu_mode();
        let aligned = if thumb { target & !1 } else { target & !3 };
        let space = self.default_space();
        self.emu.set_pc(Address::new(space, aligned));
    }
}

struct ArmIccSnapshot {
    eoi: Option<u32>,
    dir: Option<u32>,
    iar_busy: bool,
    pmr: u8,
    grp1_en: bool,
}

const fn is_valid_arm_mode(mode: u64) -> bool {
    matches!(mode, 0x10 | 0x11 | 0x12 | 0x13 | 0x16 | 0x17 | 0x1b | 0x1f)
}

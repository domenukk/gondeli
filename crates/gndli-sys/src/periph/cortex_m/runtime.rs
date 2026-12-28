//! [`Chip`] extension methods for ARMv8-M / Cortex-M33 lifecycle, exception stacking/unstacking,
//! `EXC_RETURN`, interrupt arbitration, `WFE`/`WFI` wakeup, and fault escalation.

#![forbid(unsafe_code)]

use std::sync::Arc;

use gndli_core::Address;
use gndli_emu::MemFaultKind;

use crate::chip::Chip;
use crate::error::{SysError, SysExit};
use crate::sys_userops_arm::{load_extra_sysreg, store_extra_sysreg};

use super::decoder::{CM_OP_STKOF, CM_OP_SVC, CM_OP_SYNC_PRIV, CM_OP_UDF};
use super::scs::{
    CM_DWT_BASE, CM_PRIO_HARDFAULT, CM_PRIO_THREAD, CM_SCR_SEVONPEND, CM_SCS_BASE,
    CM_SHCSR_BUSFAULTENA, CM_SHCSR_MEMFAULTENA, CM_SHCSR_USGFAULTENA, PendingException,
    SharedCortexMDwt, SharedCortexMScs,
};
use super::sysops::is_msp_active;
use super::{
    CM_CFSR_BFARVALID, CM_CFSR_DACCVIOL, CM_CFSR_IACCVIOL, CM_CFSR_IBUSERR, CM_CFSR_INVSTATE,
    CM_CFSR_PRECISERR, CM_CFSR_STKOF, CM_CFSR_UNDEFINSTR, CM_CONTROL_NPRIV, CM_CONTROL_SPSEL,
    CM_EXC_BUSFAULT, CM_EXC_HARDFAULT, CM_EXC_MEMMANAGE, CM_EXC_NMI, CM_EXC_RET_HANDLER_MSP,
    CM_EXC_RET_HANDLER_MSP_FP, CM_EXC_RET_THREAD_MSP, CM_EXC_RET_THREAD_MSP_FP,
    CM_EXC_RET_THREAD_PSP, CM_EXC_RET_THREAD_PSP_FP, CM_EXC_RETURN_BASE, CM_EXC_RETURN_LAST,
    CM_EXC_SVCALL, CM_EXC_USAGEFAULT, CM_HFSR_FORCED, CM_KEY_ACTIVE_BASE, CM_KEY_ACTIVE_DEPTH,
    CM_KEY_BASEPRI, CM_KEY_CONTROL, CM_KEY_EVENT_REG, CM_KEY_FAULTMASK, CM_KEY_FP_ENABLED,
    CM_KEY_FP_INEXACT, CM_KEY_IPSR, CM_KEY_MSP, CM_KEY_MSPLIM, CM_KEY_PRIMASK, CM_KEY_PSP,
    CM_KEY_PSPLIM, CM_KEY_SEEN_SEV_EPOCH, CM_KEY_SEEN_SEVONPEND, CM_KEY_WAIT_MODE,
    CM_MAX_ACTIVE_DEPTH, CM_RESET_LR, CM_WAIT_NONE, CM_WAIT_WFE, CM_WAIT_WFI, CortexMConfig,
    CortexMRuntime, cm_shadow_regs,
};

const BASIC_FRAME_BYTES: u32 = 32;
const EXTENDED_FP_EXTRA_BYTES: u32 = 72;
const XPSR_ALIGN_BIT: u32 = 1 << 9;
const XPSR_THUMB_BIT: u32 = 1 << 24;
const EXC_RET_FTYPE_BIT: u32 = 1 << 4;
const EXC_RET_MODE_BIT: u32 = 1 << 3;
const EXC_RET_SPSEL_BIT: u32 = 1 << 2;
const IPSR_MASK: u32 = 0x1ff;
const SP_ALIGN_MASK: u32 = !3;
const FP_CALLER_SAVED_REGS: [&str; 16] = [
    "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s12", "s13", "s14",
    "s15",
];

impl Chip {
    /// Enable ARMv8-M / Cortex-M33 execution mode on this chip using `config`.
    ///
    /// Configures `TMode = 1`, mounts `CortexMScs` at `0xe000_e000` (if `config.map_scs`) and
    /// `CortexMDwt` at `0xe000_1000` (if `config.map_dwt`), initializes M-profile state inside
    /// `extra_sysregs` (snapshot-transparent), and enables `has_irq_unmask_hook`.
    pub fn enable_cortex_m(&mut self, config: CortexMConfig) -> Result<(), SysError> {
        let scs = config.scs.unwrap_or_else(|| {
            SharedCortexMScs::new(
                format!("{}-scs", self.name()),
                config.vtor,
                config.prio_bits,
            )
        });
        scs.set_vtor(config.vtor);
        let _tz = scs.with_lock_mut(|s| s.set_trustzone_enabled(config.trustzone_enabled));
        let dwt = if config.map_dwt || config.dwt.is_some() {
            Some(
                config
                    .dwt
                    .unwrap_or_else(|| SharedCortexMDwt::new(format!("{}-dwt", self.name()))),
            )
        } else {
            None
        };
        if config.map_scs {
            self.map_peripheral(CM_SCS_BASE, Box::new(scs.clone()))?;
        }
        if config.map_dwt
            && let Some(ref dwt_dev) = dwt
        {
            self.map_peripheral(CM_DWT_BASE, Box::new(dwt_dev.clone()))?;
        }
        let shadow = cm_shadow_regs(self.emu.isa_info());
        let seen_sev = config.event_hub.as_ref().map_or(0, |hub| hub.epoch());
        let seen_sevonpend = scs.with_lock(|s| s.sevonpend_epoch()).unwrap_or(0);
        let rt = Arc::new(CortexMRuntime {
            core_id: self.id.0,
            scs,
            dwt,
            event_hub: config.event_hub,
            exclusive_hub: config.exclusive_hub,
            shadow,
            fp_enabled: config.fp_enabled,
            trap_faults_to_host: config.trap_faults_to_host,
        });
        self.cortex_m_rt = Some(rt);
        self.has_irq_unmask_hook = true;
        self.priv_level_override = Some(1);
        store_extra_sysreg(&self.extra_sysregs, CM_KEY_SEEN_SEV_EPOCH, seen_sev);
        store_extra_sysreg(&self.extra_sysregs, CM_KEY_SEEN_SEVONPEND, seen_sevonpend);
        store_extra_sysreg(
            &self.extra_sysregs,
            CM_KEY_FP_ENABLED,
            u64::from(config.fp_enabled),
        );
        self.cm_clear_arch_regs();
        self.cm_force_thumb_mode();
        self.sync_mmu_mode();
        self.reinstall_user_op_handler_pub();
        Ok(())
    }

    /// Return `true` when this chip has Cortex-M33 mode enabled.
    #[must_use]
    pub const fn is_cortex_m(&self) -> bool {
        self.cortex_m_rt.is_some()
    }

    /// Return the attached [`SharedCortexMScs`] handle, if Cortex-M mode is enabled.
    #[must_use]
    pub fn cortex_m_scs(&self) -> Option<SharedCortexMScs> {
        self.cortex_m_rt.as_ref().map(|rt| rt.scs.clone())
    }

    /// Return the attached [`SharedCortexMDwt`] handle, if present.
    #[must_use]
    pub fn cortex_m_dwt(&self) -> Option<SharedCortexMDwt> {
        self.cortex_m_rt.as_ref().and_then(|rt| rt.dwt.clone())
    }

    /// Return `true` if the core is currently sleeping in `WFE` (distinct from `WFI`).
    #[must_use]
    pub fn cortex_m_is_wfe(&self) -> bool {
        self.waiting_for_irq
            && load_extra_sysreg(&self.extra_sysregs, CM_KEY_WAIT_MODE, CM_WAIT_NONE) == CM_WAIT_WFE
    }

    /// Perform an architectural Cortex-M reset loading `SP = *(u32*)vtor` and
    /// `PC = *(u32*)(vtor + 4)`.
    pub fn cortex_m_reset_from_vtor(&mut self, vtor: u32) -> Result<(), SysError> {
        let mut vec = [0u8; 8];
        let space = self.default_space();
        self.emu
            .mmu_mut()
            .read_bytes(Address::new(space, u64::from(vtor)), &mut vec)
            .map_err(|fault| {
                SysError::InvalidConfig(format!(
                    "failed to read reset vector at {vtor:#x}: {fault}"
                ))
            })?;
        let sp = u32::from_le_bytes([vec[0], vec[1], vec[2], vec[3]]);
        let entry = u32::from_le_bytes([vec[4], vec[5], vec[6], vec[7]]);
        self.cortex_m_boot_core(vtor, sp, entry)
    }

    /// Boot/restart this Cortex-M core directly with `(vtor, sp, entry)` (e.g. RP2350 Core 1
    /// launch handshake `0, 0, 1, vtor, sp, entry`).
    pub fn cortex_m_boot_core(&mut self, vtor: u32, sp: u32, entry: u32) -> Result<(), SysError> {
        let Some(rt) = self.cortex_m_rt.clone() else {
            return Err(SysError::InvalidConfig(
                "cortex_m_boot_core called before enable_cortex_m".to_string(),
            ));
        };
        let aligned_sp = sp & SP_ALIGN_MASK;
        rt.scs.set_vtor(vtor);
        let _act = rt.scs.with_lock_mut(|s| s.set_active_summary(0, 0));
        self.cm_clear_arch_regs();
        store_extra_sysreg(&self.extra_sysregs, CM_KEY_MSP, u64::from(aligned_sp));
        if let Some(ref hub) = rt.event_hub {
            store_extra_sysreg(&self.extra_sysregs, CM_KEY_SEEN_SEV_EPOCH, hub.epoch());
        }
        if let Some(ref hub) = rt.exclusive_hub {
            hub.clear_core(rt.core_id);
        }
        self.emu.cpu_mut().exclusive.clear();
        self.cm_write_reg("sp", u64::from(aligned_sp));
        self.cm_write_reg("lr", u64::from(CM_RESET_LR));
        self.cm_write_reg("cpsr", 0);
        self.cm_write_reg("NG", 0);
        self.cm_write_reg("ZR", 0);
        self.cm_write_reg("CY", 0);
        self.cm_write_reg("OV", 0);
        self.cm_write_reg("Q", 0);
        self.cm_force_thumb_mode();
        self.priv_level_override = Some(1);
        self.waiting_for_irq = false;
        self.in_irq = false;
        self.halted = false;
        self.emu.cpu_mut().halted = false;
        self.sync_mmu_mode();
        let space = self.default_space();
        self.emu.set_pc(Address::new(space, u64::from(entry & !1)));
        Ok(())
    }

    /// Set the local Event Register (waking `WFE` on the next step/quantum).
    pub fn cortex_m_send_event(&mut self) {
        store_extra_sysreg(&self.extra_sysregs, CM_KEY_EVENT_REG, 1);
        if self.cortex_m_is_wfe() {
            store_extra_sysreg(&self.extra_sysregs, CM_KEY_EVENT_REG, 0);
            store_extra_sysreg(&self.extra_sysregs, CM_KEY_WAIT_MODE, CM_WAIT_NONE);
            self.waiting_for_irq = false;
        }
    }

    /// Mark external NVIC IRQ `irq` pending on this core's SCS.
    pub fn cortex_m_raise_irq(&mut self, irq: u32) {
        if let Some(ref rt) = self.cortex_m_rt {
            rt.scs.set_pending_irq(irq);
        }
    }

    /// Read the active or banked `MSP` value.
    #[must_use]
    pub fn cortex_m_msp(&self) -> u32 {
        if is_msp_active(&self.extra_sysregs) {
            self.read_reg_u64_opt("sp") as u32
        } else {
            load_extra_sysreg(&self.extra_sysregs, CM_KEY_MSP, 0) as u32
        }
    }

    /// Read the active or banked `PSP` value.
    #[must_use]
    pub fn cortex_m_psp(&self) -> u32 {
        if !is_msp_active(&self.extra_sysregs) {
            self.read_reg_u64_opt("sp") as u32
        } else {
            load_extra_sysreg(&self.extra_sysregs, CM_KEY_PSP, 0) as u32
        }
    }

    /// Read `MSPLIM`.
    #[must_use]
    pub fn cortex_m_msplim(&self) -> u32 {
        load_extra_sysreg(&self.extra_sysregs, CM_KEY_MSPLIM, 0) as u32
    }

    /// Read `PRIMASK` bit 0 (`0` = enabled, `1` = masked).
    #[must_use]
    pub fn cortex_m_primask(&self) -> u32 {
        (load_extra_sysreg(&self.extra_sysregs, CM_KEY_PRIMASK, 0) & 1) as u32
    }

    /// Read `IPSR` (current active exception number, `0` = Thread mode).
    #[must_use]
    pub fn cortex_m_ipsr(&self) -> u32 {
        (load_extra_sysreg(&self.extra_sysregs, CM_KEY_IPSR, 0) as u32) & IPSR_MASK
    }

    /// Synchronize `DWT.CYCCNT` and advance `SysTick` by `delta_cycles`.
    pub fn cortex_m_tick(&mut self, delta_cycles: u64) {
        let Some(rt) = self.cortex_m_rt.clone() else {
            return;
        };
        if let Some(ref dwt) = rt.dwt {
            dwt.sync_cycles(self.cycles, self.emu.pc().offset as u32);
        }
        rt.scs.tick_systick(delta_cycles);
        self.cortex_m_poll_and_deliver_irq();
    }

    fn cm_clear_arch_regs(&mut self) {
        for key in [
            CM_KEY_MSP,
            CM_KEY_PSP,
            CM_KEY_MSPLIM,
            CM_KEY_PSPLIM,
            CM_KEY_PRIMASK,
            CM_KEY_BASEPRI,
            CM_KEY_FAULTMASK,
            CM_KEY_CONTROL,
            CM_KEY_IPSR,
            CM_KEY_EVENT_REG,
            CM_KEY_WAIT_MODE,
            CM_KEY_FP_INEXACT,
            CM_KEY_ACTIVE_DEPTH,
        ] {
            store_extra_sysreg(&self.extra_sysregs, key, 0);
        }
        if let Some(rt) = self.cortex_m_rt.clone() {
            let reg_space = self.emu.isa_info().register_space;
            self.emu
                .cpu_mut()
                .reg_file
                .write_raw(reg_space, rt.shadow.fpca_offset, &[0]);
            self.emu
                .cpu_mut()
                .reg_file
                .write_raw(reg_space, rt.shadow.splim_offset, &[0; 4]);
        }
    }

    fn cm_write_reg(&mut self, name: &str, val: u64) {
        if self.emu.isa_info().registers.by_name(name).is_some() {
            let _w = self.emu.set_reg(name, u128::from(val));
        }
    }

    fn cm_force_thumb_mode(&mut self) {
        self.cm_write_reg("TB", 1);
        let mut ctx = self.emu.context();
        if let Some(cf) = self.emu.isa_info().context_field("TMode").cloned()
            && let Ok(next) = ctx.with_field(&cf, 1)
        {
            ctx = next;
        }
        if let Some(cf) = self.emu.isa_info().context_field("condit").cloned()
            && let Ok(next) = ctx.with_field(&cf, 0)
        {
            ctx = next;
        }
        if let Some(cf) = self.emu.isa_info().context_field("itmode").cloned()
            && let Ok(next) = ctx.with_field(&cf, 0)
        {
            ctx = next;
        }
        self.emu.set_context(ctx);
    }

    fn cm_read_shadow_fpca(&self, rt: &CortexMRuntime) -> bool {
        let mut b = [0u8; 1];
        self.emu.cpu().reg_file.read_raw(
            self.emu.isa_info().register_space,
            rt.shadow.fpca_offset,
            &mut b,
        );
        (b[0] & 1) != 0
    }

    fn cm_write_shadow_fpca(&mut self, rt: &CortexMRuntime, active: bool) {
        let reg_space = self.emu.isa_info().register_space;
        self.emu.cpu_mut().reg_file.write_raw(
            reg_space,
            rt.shadow.fpca_offset,
            &[u8::from(active)],
        );
    }

    fn cm_write_shadow_splim(&mut self, rt: &CortexMRuntime, limit: u32) {
        let reg_space = self.emu.isa_info().register_space;
        self.emu.cpu_mut().reg_file.write_raw(
            reg_space,
            rt.shadow.splim_offset,
            &limit.to_le_bytes(),
        );
    }

    fn cm_active_depth(&self) -> usize {
        (load_extra_sysreg(&self.extra_sysregs, CM_KEY_ACTIVE_DEPTH, 0) as usize)
            .min(CM_MAX_ACTIVE_DEPTH)
    }

    fn cm_push_active(&mut self, exc_num: u32) {
        let depth = self.cm_active_depth();
        if depth < CM_MAX_ACTIVE_DEPTH {
            store_extra_sysreg(
                &self.extra_sysregs,
                CM_KEY_ACTIVE_BASE + (depth as u32),
                u64::from(exc_num),
            );
            store_extra_sysreg(&self.extra_sysregs, CM_KEY_ACTIVE_DEPTH, (depth + 1) as u64);
        }
        store_extra_sysreg(
            &self.extra_sysregs,
            CM_KEY_IPSR,
            u64::from(exc_num & IPSR_MASK),
        );
        if let Some(ref rt) = self.cortex_m_rt {
            let new_depth = (depth + 1).min(CM_MAX_ACTIVE_DEPTH) as u32;
            let _act = rt
                .scs
                .with_lock_mut(|s| s.set_active_summary(exc_num, new_depth));
        }
    }

    fn cm_pop_active(&mut self) -> Option<u32> {
        let depth = self.cm_active_depth();
        if depth == 0 {
            store_extra_sysreg(&self.extra_sysregs, CM_KEY_IPSR, 0);
            return None;
        }
        let popped = load_extra_sysreg(
            &self.extra_sysregs,
            CM_KEY_ACTIVE_BASE + ((depth - 1) as u32),
            0,
        ) as u32;
        let next_depth = depth - 1;
        store_extra_sysreg(&self.extra_sysregs, CM_KEY_ACTIVE_DEPTH, next_depth as u64);
        let next_ipsr = if next_depth == 0 {
            0
        } else {
            load_extra_sysreg(
                &self.extra_sysregs,
                CM_KEY_ACTIVE_BASE + ((next_depth - 1) as u32),
                0,
            ) as u32
        };
        store_extra_sysreg(
            &self.extra_sysregs,
            CM_KEY_IPSR,
            u64::from(next_ipsr & IPSR_MASK),
        );
        if let Some(ref rt) = self.cortex_m_rt {
            let _act = rt
                .scs
                .with_lock_mut(|s| s.set_active_summary(next_ipsr, next_depth as u32));
        }
        Some(popped)
    }

    fn cm_execution_priority(&self, rt: &CortexMRuntime, ignore_primask: bool) -> i32 {
        let mut prio = CM_PRIO_THREAD;
        let depth = self.cm_active_depth();
        for i in 0..depth {
            let exc =
                load_extra_sysreg(&self.extra_sysregs, CM_KEY_ACTIVE_BASE + (i as u32), 0) as u32;
            let p = rt
                .scs
                .with_lock(|s| s.exception_priority(exc))
                .unwrap_or(CM_PRIO_THREAD);
            if p < prio {
                prio = p;
            }
        }
        let ipsr = self.cortex_m_ipsr();
        let faultmask = (load_extra_sysreg(&self.extra_sysregs, CM_KEY_FAULTMASK, 0) & 1) != 0;
        let primask = (load_extra_sysreg(&self.extra_sysregs, CM_KEY_PRIMASK, 0) & 1) != 0;
        let basepri = (load_extra_sysreg(&self.extra_sysregs, CM_KEY_BASEPRI, 0) & 0xff) as i32;
        if faultmask && ipsr != CM_EXC_NMI && prio > CM_PRIO_HARDFAULT {
            prio = CM_PRIO_HARDFAULT;
        }
        if !ignore_primask && primask && prio > 0 {
            prio = 0;
        }
        if basepri != 0 && basepri < prio {
            prio = basepri;
        }
        prio
    }

    fn cm_pack_xpsr(&self, aligned_pad: bool) -> u32 {
        let mut xpsr = XPSR_THUMB_BIT | (self.cortex_m_ipsr() & IPSR_MASK);
        xpsr |= ((self.read_reg_u64_opt("NG") & 1) as u32) << 31;
        xpsr |= ((self.read_reg_u64_opt("ZR") & 1) as u32) << 30;
        xpsr |= ((self.read_reg_u64_opt("CY") & 1) as u32) << 29;
        xpsr |= ((self.read_reg_u64_opt("OV") & 1) as u32) << 28;
        xpsr |= ((self.read_reg_u64_opt("Q") & 1) as u32) << 27;
        if aligned_pad {
            xpsr |= XPSR_ALIGN_BIT;
        }
        xpsr
    }

    fn cm_unpack_apsr(&mut self, xpsr: u32) {
        self.cm_write_reg("NG", u64::from((xpsr >> 31) & 1));
        self.cm_write_reg("ZR", u64::from((xpsr >> 30) & 1));
        self.cm_write_reg("CY", u64::from((xpsr >> 29) & 1));
        self.cm_write_reg("OV", u64::from((xpsr >> 28) & 1));
        self.cm_write_reg("Q", u64::from((xpsr >> 27) & 1));
    }

    fn cm_drain_bus_irqs_into_scs(&mut self, rt: &CortexMRuntime) {
        if self.pending_irqs.is_empty() {
            return;
        }
        let drained: Vec<u32> = std::mem::take(&mut self.pending_irqs).into_iter().collect();
        for irq in drained {
            rt.scs.set_pending_irq(irq);
        }
    }

    /// Synchronize `DWT.CYCCNT`, `SEV` hub, `SEVONPEND`, `EXC_RETURN` boundaries, `WFI`/`WFE`
    /// wakeup, and deliver the highest-priority preempting exception when unmasked.
    pub(crate) fn cortex_m_poll_and_deliver_irq(&mut self) {
        let Some(rt) = self.cortex_m_rt.clone() else {
            return;
        };
        if let Some(ref dwt) = rt.dwt {
            dwt.sync_cycles(self.cycles, self.emu.pc().offset as u32);
        }
        if self.halted {
            return;
        }
        self.cm_drain_bus_irqs_into_scs(&rt);

        // If a previous quantum ended right after `bx lr` / `pop {pc}` loaded an `EXC_RETURN`
        // address, finish exception return before evaluating any new preemption.
        let pc = self.emu.pc().offset;
        if (CM_EXC_RETURN_BASE..=CM_EXC_RETURN_LAST).contains(&pc) && self.cortex_m_ipsr() != 0 {
            let _ret = self.cortex_m_try_exc_return(pc);
        }

        // Sync cross-core `SEV` broadcast into local Event Register.
        if let Some(ref hub) = rt.event_hub {
            let ep = hub.epoch();
            let seen = load_extra_sysreg(&self.extra_sysregs, CM_KEY_SEEN_SEV_EPOCH, 0);
            if ep != seen {
                store_extra_sysreg(&self.extra_sysregs, CM_KEY_SEEN_SEV_EPOCH, ep);
                store_extra_sysreg(&self.extra_sysregs, CM_KEY_EVENT_REG, 1);
            }
        }

        // Sync `SCR.SEVONPEND` 0 -> 1 pending transition into local Event Register.
        let (sevonpend_enabled, sevonpend_epoch, pending) = rt
            .scs
            .with_lock(|s| {
                (
                    (s.scr() & CM_SCR_SEVONPEND) != 0,
                    s.sevonpend_epoch(),
                    s.highest_pending_exception(),
                )
            })
            .unwrap_or((false, 0, None));
        let seen_pend = load_extra_sysreg(&self.extra_sysregs, CM_KEY_SEEN_SEVONPEND, 0);
        if sevonpend_epoch != seen_pend {
            store_extra_sysreg(&self.extra_sysregs, CM_KEY_SEEN_SEVONPEND, sevonpend_epoch);
            if sevonpend_enabled {
                store_extra_sysreg(&self.extra_sysregs, CM_KEY_EVENT_REG, 1);
            }
        }

        // Handle `WFI` / `WFE` wakeup.
        if self.waiting_for_irq {
            let wait_mode = load_extra_sysreg(&self.extra_sysregs, CM_KEY_WAIT_MODE, CM_WAIT_WFI);
            match wait_mode {
                CM_WAIT_WFE => {
                    let ev = (load_extra_sysreg(&self.extra_sysregs, CM_KEY_EVENT_REG, 0) & 1) != 0;
                    let exec_prio = self.cm_execution_priority(&rt, false);
                    let irq_wakes = pending.is_some_and(|p| p.priority < exec_prio);
                    if ev || irq_wakes {
                        store_extra_sysreg(&self.extra_sysregs, CM_KEY_EVENT_REG, 0);
                        store_extra_sysreg(&self.extra_sysregs, CM_KEY_WAIT_MODE, CM_WAIT_NONE);
                        self.waiting_for_irq = false;
                    }
                }
                _ => {
                    // ARMv8-M `WFI` wakes on any enabled pending exception ignoring `PRIMASK`.
                    let wfi_prio = self.cm_execution_priority(&rt, true);
                    if pending.is_some_and(|p| p.priority < wfi_prio) {
                        store_extra_sysreg(&self.extra_sysregs, CM_KEY_WAIT_MODE, CM_WAIT_NONE);
                        self.waiting_for_irq = false;
                    }
                }
            }
        }

        let Some(cand) = pending else {
            return;
        };
        if self.is_arm_in_it_block() {
            return;
        }
        let exec_prio = self.cm_execution_priority(&rt, false);
        if cand.priority < exec_prio {
            let ret_pc = self.emu.pc().offset as u32;
            let _entered = self.cortex_m_enter_exception(cand.exc_num, ret_pc);
        }
    }

    /// Return `true` when an enabled exception is pending in SCS but currently masked by
    /// `PRIMASK`/`BASEPRI`/`FAULTMASK` or an active `IT` block.
    pub(crate) fn cortex_m_has_masked_pending_irq(&mut self) -> bool {
        let Some(rt) = self.cortex_m_rt.clone() else {
            return false;
        };
        if self.halted {
            return false;
        }
        self.cm_drain_bus_irqs_into_scs(&rt);
        let pending = rt
            .scs
            .with_lock(|s| s.highest_pending_exception())
            .flatten();
        let Some(PendingException { priority, .. }) = pending else {
            return false;
        };
        let exec_prio = self.cm_execution_priority(&rt, false);
        let masked = priority >= exec_prio || self.is_arm_in_it_block();
        if masked {
            let wait_mode = load_extra_sysreg(&self.extra_sysregs, CM_KEY_WAIT_MODE, CM_WAIT_NONE);
            if self.waiting_for_irq && wait_mode == CM_WAIT_WFI {
                let wfi_prio = self.cm_execution_priority(&rt, true);
                if priority < wfi_prio {
                    store_extra_sysreg(&self.extra_sysregs, CM_KEY_WAIT_MODE, CM_WAIT_NONE);
                    self.waiting_for_irq = false;
                }
            }
        }
        masked
    }

    /// Enter ARMv8-M exception `exc_num`, stacking the basic (or extended FP) frame onto the
    /// active stack pointer and branching to `*(u32*)(VTOR + exc_num * 4)`.
    pub fn cortex_m_enter_exception(
        &mut self,
        exc_num: u32,
        return_pc: u32,
    ) -> Result<bool, SysExit> {
        let Some(rt) = self.cortex_m_rt.clone() else {
            return Ok(false);
        };
        let vtor = rt.scs.vtor();
        let vec_addr = vtor.wrapping_add(exc_num.wrapping_mul(4));
        let space = self.default_space();
        let mut vec_buf = [0u8; 4];
        if let Err(fault) = self
            .emu
            .mmu_mut()
            .read_bytes(Address::new(space, u64::from(vec_addr)), &mut vec_buf)
        {
            return Err(SysExit::BusFault {
                chip: self.id,
                addr: u64::from(vec_addr),
                reason: format!("Cortex-M vector read fault for exc {exc_num}: {fault}"),
            });
        }
        let handler_raw = u32::from_le_bytes(vec_buf);
        let handler = handler_raw & !1;
        if handler == 0 {
            return Ok(false);
        }

        let from_handler = self.cortex_m_ipsr() != 0;
        let from_psp = !from_handler && !is_msp_active(&self.extra_sysregs);
        let cur_sp = self.read_reg_u64_opt("sp") as u32;
        let fp_active = rt.fp_enabled
            && self.cm_read_shadow_fpca(&rt)
            && rt
                .scs
                .with_lock(|s| s.fp_auto_stack_enabled())
                .unwrap_or(false);
        let frame_size = if fp_active {
            BASIC_FRAME_BYTES + EXTENDED_FP_EXTRA_BYTES
        } else {
            BASIC_FRAME_BYTES
        };
        let unaligned_sp = cur_sp.wrapping_sub(frame_size);
        let aligned_pad = (unaligned_sp & 4) != 0;
        let frame_sp = unaligned_sp & !7;

        let active_limit = if from_psp {
            load_extra_sysreg(&self.extra_sysregs, CM_KEY_PSPLIM, 0) as u32
        } else {
            load_extra_sysreg(&self.extra_sysregs, CM_KEY_MSPLIM, 0) as u32
        };
        if frame_sp < active_limit && exc_num != CM_EXC_HARDFAULT {
            let _fault = rt.scs.with_lock_mut(|s| {
                s.record_fault(CM_CFSR_STKOF, CM_HFSR_FORCED, None);
            });
            if rt.trap_faults_to_host {
                return Err(SysExit::HostTrap {
                    chip: Some(self.id),
                    reason: format!(
                        "Cortex-M STKOF during exception {exc_num} stacking (sp={frame_sp:#x} < limit={active_limit:#x})"
                    ),
                });
            }
        }

        let mut basic = [0u8; BASIC_FRAME_BYTES as usize];
        let xpsr = self.cm_pack_xpsr(aligned_pad);
        let words = [
            self.read_reg_u64_opt("r0") as u32,
            self.read_reg_u64_opt("r1") as u32,
            self.read_reg_u64_opt("r2") as u32,
            self.read_reg_u64_opt("r3") as u32,
            self.read_reg_u64_opt("r12") as u32,
            self.read_reg_u64_opt("lr") as u32,
            return_pc & !1,
            xpsr,
        ];
        for (i, w) in words.iter().enumerate() {
            basic[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        if let Err(fault) = self
            .emu
            .mmu_mut()
            .write_bytes(Address::new(space, u64::from(frame_sp)), &basic)
        {
            return Err(SysExit::BusFault {
                chip: self.id,
                addr: u64::from(frame_sp),
                reason: format!("Cortex-M exception stack write fault: {fault}"),
            });
        }
        if fp_active {
            let mut fp_buf = [0u8; EXTENDED_FP_EXTRA_BYTES as usize];
            for (i, name) in FP_CALLER_SAVED_REGS.iter().enumerate() {
                let val = self.read_reg_u64_opt(name) as u32;
                fp_buf[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
            }
            let fpscr = self.read_reg_u64_opt("fpscr") as u32;
            fp_buf[64..68].copy_from_slice(&fpscr.to_le_bytes());
            let fp_base = frame_sp.wrapping_add(BASIC_FRAME_BYTES);
            if let Err(fault) = self
                .emu
                .mmu_mut()
                .write_bytes(Address::new(space, u64::from(fp_base)), &fp_buf)
            {
                return Err(SysExit::BusFault {
                    chip: self.id,
                    addr: u64::from(fp_base),
                    reason: format!("Cortex-M FP exception stack write fault: {fault}"),
                });
            }
        }

        if from_psp {
            store_extra_sysreg(&self.extra_sysregs, CM_KEY_PSP, u64::from(frame_sp));
            let msp = load_extra_sysreg(&self.extra_sysregs, CM_KEY_MSP, 0) as u32;
            let msplim = load_extra_sysreg(&self.extra_sysregs, CM_KEY_MSPLIM, 0) as u32;
            self.cm_write_reg("sp", u64::from(msp));
            self.cm_write_shadow_splim(&rt, msplim);
        } else {
            store_extra_sysreg(&self.extra_sysregs, CM_KEY_MSP, u64::from(frame_sp));
            self.cm_write_reg("sp", u64::from(frame_sp));
        }

        let exc_ret = match (from_handler, from_psp, fp_active) {
            (true, _, false) => CM_EXC_RET_HANDLER_MSP,
            (true, _, true) => CM_EXC_RET_HANDLER_MSP_FP,
            (false, false, false) => CM_EXC_RET_THREAD_MSP,
            (false, false, true) => CM_EXC_RET_THREAD_MSP_FP,
            (false, true, false) => CM_EXC_RET_THREAD_PSP,
            (false, true, true) => CM_EXC_RET_THREAD_PSP_FP,
        };
        let _ack = rt.scs.with_lock_mut(|s| s.acknowledge_exception(exc_num));
        self.cm_push_active(exc_num);
        self.cm_write_reg("lr", u64::from(exc_ret));
        self.cm_write_shadow_fpca(&rt, false);
        self.cm_force_thumb_mode();
        self.emu.cpu_mut().exclusive.clear();
        if let Some(ref hub) = rt.exclusive_hub {
            hub.clear_core(rt.core_id);
        }
        store_extra_sysreg(&self.extra_sysregs, CM_KEY_EVENT_REG, 1);
        store_extra_sysreg(&self.extra_sysregs, CM_KEY_WAIT_MODE, CM_WAIT_NONE);
        self.waiting_for_irq = false;
        self.priv_level_override = Some(1);
        self.in_irq = true;
        self.last_delivered_irq = exc_num.checked_sub(super::CM_EXC_EXTERNAL_BASE);
        self.irq_count = self.irq_count.saturating_add(1);
        self.sync_mmu_mode();
        self.emu.set_pc(Address::new(space, u64::from(handler)));
        Ok(true)
    }

    /// Execute ARMv8-M `EXC_RETURN` unstacking when fetching from `0xFF00_0000..=0xFFFF_FFFF`
    /// in Handler mode.
    pub(crate) fn cortex_m_try_exc_return(&mut self, fault_pc: u64) -> Option<bool> {
        let rt = self.cortex_m_rt.clone()?;
        if !(CM_EXC_RETURN_BASE..=CM_EXC_RETURN_LAST).contains(&fault_pc) {
            return None;
        }
        if self.cortex_m_ipsr() == 0 {
            return None;
        }
        let bit0 = (self.read_reg_u64_opt("TB") & 1) as u32;
        let exc_ret = (fault_pc as u32 & !1) | bit0;
        let extended_fp = (exc_ret & EXC_RET_FTYPE_BIT) == 0;
        let to_thread = (exc_ret & EXC_RET_MODE_BIT) != 0;
        let use_psp = to_thread && (exc_ret & EXC_RET_SPSEL_BIT) != 0;

        let leaving = self.cm_pop_active().unwrap_or(0);
        if leaving != 0 {
            let _deact = rt.scs.with_lock_mut(|s| s.deactivate_exception(leaving));
            if leaving != CM_EXC_NMI {
                store_extra_sysreg(&self.extra_sysregs, CM_KEY_FAULTMASK, 0);
                let cpsr = self.read_reg_u64_opt("cpsr") & !(1 << 6);
                self.cm_write_reg("cpsr", cpsr);
            }
        }

        // Save current MSP before reading from PSP if returning to Thread/PSP.
        if use_psp {
            let cur_msp = self.read_reg_u64_opt("sp") as u32;
            store_extra_sysreg(&self.extra_sysregs, CM_KEY_MSP, u64::from(cur_msp));
        }
        let frame_sp = if use_psp {
            load_extra_sysreg(&self.extra_sysregs, CM_KEY_PSP, 0) as u32
        } else {
            self.read_reg_u64_opt("sp") as u32
        };

        let space = self.default_space();
        let mut basic = [0u8; BASIC_FRAME_BYTES as usize];
        if self
            .emu
            .mmu_mut()
            .read_bytes(Address::new(space, u64::from(frame_sp)), &mut basic)
            .is_err()
        {
            return Some(false);
        }
        let read_w = |idx: usize| -> u32 {
            u32::from_le_bytes([
                basic[idx * 4],
                basic[idx * 4 + 1],
                basic[idx * 4 + 2],
                basic[idx * 4 + 3],
            ])
        };
        let r0 = read_w(0);
        let r1 = read_w(1);
        let r2 = read_w(2);
        let r3 = read_w(3);
        let r12 = read_w(4);
        let lr = read_w(5);
        let ret_pc = read_w(6);
        let xpsr = read_w(7);

        if extended_fp {
            let mut fp_buf = [0u8; EXTENDED_FP_EXTRA_BYTES as usize];
            let fp_base = frame_sp.wrapping_add(BASIC_FRAME_BYTES);
            if self
                .emu
                .mmu_mut()
                .read_bytes(Address::new(space, u64::from(fp_base)), &mut fp_buf)
                .is_err()
            {
                return Some(false);
            }
            for (i, name) in FP_CALLER_SAVED_REGS.iter().enumerate() {
                let val = u32::from_le_bytes([
                    fp_buf[i * 4],
                    fp_buf[i * 4 + 1],
                    fp_buf[i * 4 + 2],
                    fp_buf[i * 4 + 3],
                ]);
                self.cm_write_reg(name, u64::from(val));
            }
            let fpscr = u32::from_le_bytes([fp_buf[64], fp_buf[65], fp_buf[66], fp_buf[67]]);
            self.cm_write_reg("fpscr", u64::from(fpscr));
        }

        let frame_size = if extended_fp {
            BASIC_FRAME_BYTES + EXTENDED_FP_EXTRA_BYTES
        } else {
            BASIC_FRAME_BYTES
        };
        let pad = if (xpsr & XPSR_ALIGN_BIT) != 0 { 4 } else { 0 };
        let restored_sp = frame_sp.wrapping_add(frame_size).wrapping_add(pad);

        if use_psp {
            store_extra_sysreg(&self.extra_sysregs, CM_KEY_PSP, u64::from(restored_sp));
            let psplim = load_extra_sysreg(&self.extra_sysregs, CM_KEY_PSPLIM, 0) as u32;
            self.cm_write_reg("sp", u64::from(restored_sp));
            self.cm_write_shadow_splim(&rt, psplim);
        } else {
            store_extra_sysreg(&self.extra_sysregs, CM_KEY_MSP, u64::from(restored_sp));
            let msplim = load_extra_sysreg(&self.extra_sysregs, CM_KEY_MSPLIM, 0) as u32;
            self.cm_write_reg("sp", u64::from(restored_sp));
            self.cm_write_shadow_splim(&rt, msplim);
        }

        self.cm_write_reg("r0", u64::from(r0));
        self.cm_write_reg("r1", u64::from(r1));
        self.cm_write_reg("r2", u64::from(r2));
        self.cm_write_reg("r3", u64::from(r3));
        self.cm_write_reg("r12", u64::from(r12));
        self.cm_write_reg("lr", u64::from(lr));
        self.cm_unpack_apsr(xpsr);
        self.cm_write_shadow_fpca(&rt, extended_fp);

        let mut ctrl = load_extra_sysreg(&self.extra_sysregs, CM_KEY_CONTROL, 0) as u32;
        if to_thread {
            if use_psp {
                ctrl |= CM_CONTROL_SPSEL;
            } else {
                ctrl &= !CM_CONTROL_SPSEL;
            }
            store_extra_sysreg(&self.extra_sysregs, CM_KEY_CONTROL, u64::from(ctrl));
            self.priv_level_override = Some(u8::from((ctrl & CM_CONTROL_NPRIV) == 0));
            self.in_irq = false;
        } else {
            self.priv_level_override = Some(1);
            self.in_irq = self.cortex_m_ipsr() != 0;
        }

        self.emu.cpu_mut().exclusive.clear();
        if let Some(ref hub) = rt.exclusive_hub {
            hub.clear_core(rt.core_id);
        }
        // Per ARMv8-M B3.2.15, exception return always sets the Event Register.
        store_extra_sysreg(&self.extra_sysregs, CM_KEY_EVENT_REG, 1);
        self.cm_force_thumb_mode();
        self.sync_mmu_mode();
        self.emu.set_pc(Address::new(space, u64::from(ret_pc & !1)));

        // Immediately check for tail-chained pending exceptions.
        self.cortex_m_poll_and_deliver_irq();
        Some(true)
    }

    /// Handle a Cortex-M memory fault: first check `EXC_RETURN` (fetch from `0xFF00_0000..`),
    /// otherwise either return `false` (surfacing `SysExit::BusFault` when `trap_faults_to_host`)
    /// or raise `BusFault`/`MemManage` escalated to `HardFault`.
    pub(crate) fn cortex_m_handle_mem_fault(
        &mut self,
        fault_addr: Address,
        kind: MemFaultKind,
    ) -> bool {
        let Some(rt) = self.cortex_m_rt.clone() else {
            return false;
        };
        if fault_addr.space != self.default_space() {
            return false;
        }
        let pc = self.emu.pc().offset;
        if fault_addr.offset == pc
            && let Some(ok) = self.cortex_m_try_exc_return(pc)
        {
            return ok;
        }
        let is_fetch = fault_addr.offset == pc || matches!(kind, MemFaultKind::NoExec);
        let (target_exc, cfsr, bfar) = match kind {
            MemFaultKind::Unmapped => {
                if is_fetch {
                    (CM_EXC_BUSFAULT, CM_CFSR_IBUSERR, None)
                } else {
                    (
                        CM_EXC_BUSFAULT,
                        CM_CFSR_PRECISERR | CM_CFSR_BFARVALID,
                        Some(fault_addr.offset as u32),
                    )
                }
            }
            _ => {
                if is_fetch {
                    (CM_EXC_MEMMANAGE, CM_CFSR_IACCVIOL, None)
                } else {
                    (CM_EXC_MEMMANAGE, CM_CFSR_DACCVIOL, None)
                }
            }
        };
        if rt.trap_faults_to_host {
            let _fault = rt.scs.with_lock_mut(|s| s.record_fault(cfsr, 0, bfar));
            return false;
        }
        self.cm_raise_fault(&rt, target_exc, cfsr, bfar, pc as u32)
    }

    fn cm_raise_fault(
        &mut self,
        rt: &CortexMRuntime,
        exc_num: u32,
        cfsr: u32,
        bfar: Option<u32>,
        ret_pc: u32,
    ) -> bool {
        let (enabled, exc_prio) = rt
            .scs
            .with_lock(|s| {
                let en = match exc_num {
                    CM_EXC_MEMMANAGE => (s.shcsr() & CM_SHCSR_MEMFAULTENA) != 0,
                    CM_EXC_BUSFAULT => (s.shcsr() & CM_SHCSR_BUSFAULTENA) != 0,
                    CM_EXC_USAGEFAULT => (s.shcsr() & CM_SHCSR_USGFAULTENA) != 0,
                    _ => false,
                };
                (en, s.exception_priority(exc_num))
            })
            .unwrap_or((false, CM_PRIO_THREAD));
        let cur_prio = self.cm_execution_priority(rt, false);
        let chosen = if enabled && exc_prio < cur_prio {
            let _fault = rt.scs.with_lock_mut(|s| s.record_fault(cfsr, 0, bfar));
            exc_num
        } else {
            let _fault = rt
                .scs
                .with_lock_mut(|s| s.record_fault(cfsr, CM_HFSR_FORCED, bfar));
            CM_EXC_HARDFAULT
        };
        if chosen == CM_EXC_HARDFAULT && self.cortex_m_ipsr() == CM_EXC_HARDFAULT {
            // Lockup: halt cleanly rather than looping infinitely.
            self.halted = true;
            self.emu.cpu_mut().halted = true;
            return false;
        }
        matches!(self.cortex_m_enter_exception(chosen, ret_pc), Ok(true))
    }

    /// Handle synchronous Cortex-M traps routed through `PendingSysOp::ArmSysInsn`.
    pub(crate) fn cortex_m_handle_sys_insn(
        &mut self,
        kind: u64,
        word: u32,
        next_addr: u64,
    ) -> Option<SysExit> {
        let rt = self.cortex_m_rt.clone()?;
        let space = self.default_space();
        let pc = self.emu.pc().offset as u32;
        match kind {
            CM_OP_SYNC_PRIV => {
                self.priv_level_override = Some(u8::from(word != 0));
                self.sync_mmu_mode();
                self.emu.set_pc(Address::new(space, next_addr));
                None
            }
            CM_OP_SVC => match self.cortex_m_enter_exception(CM_EXC_SVCALL, next_addr as u32) {
                Ok(true) => None,
                Ok(false) => Some(SysExit::HostTrap {
                    chip: Some(self.id),
                    reason: format!("unhandled Cortex-M SVC #{word:#x}"),
                }),
                Err(exit) => Some(exit),
            },
            CM_OP_UDF => {
                if rt.trap_faults_to_host {
                    let _fault = rt
                        .scs
                        .with_lock_mut(|s| s.record_fault(CM_CFSR_UNDEFINSTR, 0, None));
                    return Some(SysExit::HostTrap {
                        chip: Some(self.id),
                        reason: format!("Cortex-M UDF #{word:#x} at {pc:#x}"),
                    });
                }
                if self.cm_raise_fault(&rt, CM_EXC_USAGEFAULT, CM_CFSR_UNDEFINSTR, None, pc) {
                    None
                } else {
                    Some(SysExit::HostTrap {
                        chip: Some(self.id),
                        reason: format!("Cortex-M UDF lockup at {pc:#x}"),
                    })
                }
            }
            CM_OP_STKOF => {
                let sp = if word != 0 {
                    word
                } else {
                    self.read_reg_u64_opt("sp") as u32
                };
                if rt.trap_faults_to_host {
                    let _fault = rt
                        .scs
                        .with_lock_mut(|s| s.record_fault(CM_CFSR_STKOF, 0, None));
                    return Some(SysExit::HostTrap {
                        chip: Some(self.id),
                        reason: format!("Cortex-M STKOF at {pc:#x} (sp={sp:#x})"),
                    });
                }
                if self.cm_raise_fault(&rt, CM_EXC_USAGEFAULT, CM_CFSR_STKOF, None, pc) {
                    None
                } else {
                    Some(SysExit::HostTrap {
                        chip: Some(self.id),
                        reason: format!("Cortex-M STKOF lockup at {pc:#x}"),
                    })
                }
            }
            _ => {
                let _fault = rt
                    .scs
                    .with_lock_mut(|s| s.record_fault(CM_CFSR_INVSTATE, 0, None));
                self.emu.set_pc(Address::new(space, next_addr));
                None
            }
        }
    }

    pub(crate) fn cortex_m_on_reset(&mut self) {
        if let Some(rt) = self.cortex_m_rt.clone() {
            let _act = rt.scs.with_lock_mut(|s| s.set_active_summary(0, 0));
            if let Some(ref hub) = rt.exclusive_hub {
                hub.clear_core(rt.core_id);
            }
            self.cm_clear_arch_regs();
            if let Some(ref hub) = rt.event_hub {
                store_extra_sysreg(&self.extra_sysregs, CM_KEY_SEEN_SEV_EPOCH, hub.epoch());
            }
            store_extra_sysreg(
                &self.extra_sysregs,
                CM_KEY_FP_ENABLED,
                u64::from(rt.fp_enabled),
            );
            self.cm_force_thumb_mode();
        }
    }
}

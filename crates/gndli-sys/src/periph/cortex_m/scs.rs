//! ARMv8-M System Control Space ([`CortexMScs`]) and Data Watchpoint & Trace ([`CortexMDwt`]).
//!
//! `CortexMScs` maps cleanly at [`CM_SCS_BASE`] (`0xe000_e000`, `4 KiB`) so `ICTR`, `ACTLR`,
//! `SysTick`, embedded [`Nvic`] (`0x100..0x4f0`), `SCB` (`0xd00..0xd90`), `DEMCR` (`0xdfc`),
//! `STIR` (`0xf00`), and FP extension (`0xf34..0xf4c`) never overlap in [`crate::BusRouter`].

#![forbid(unsafe_code)]

use core::any::Any;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral, checked_end};
use crate::periph::nvic::{NVIC_MAX_IRQS, Nvic};
use crate::trust::{BusTxn, SecurityState};

use super::{CM_EXC_EXTERNAL_BASE, CM_EXC_HARDFAULT, CM_EXC_NMI, CM_EXC_PENDSV, CM_EXC_SYSTICK};

/// Canonical base address of the ARMv8-M System Control Space (SCS).
pub const CM_SCS_BASE: u64 = 0xe000_e000;
/// Size of the ARMv8-M System Control Space aperture (`4 KiB`).
pub const CM_SCS_SIZE: u64 = 0x1000;
/// Canonical base address of the ARMv8-M Data Watchpoint and Trace (DWT) unit.
pub const CM_DWT_BASE: u64 = 0xe000_1000;
/// Size of the ARMv8-M DWT aperture (`4 KiB`).
pub const CM_DWT_SIZE: u64 = 0x1000;

/// Cortex-M33 r1p0 `CPUID` reset value (`0x411F_D210`).
pub const CM33_CPUID_RESET: u32 = 0x411f_d210;
/// FPv5-SP-D16 `MVFR0` reset value.
pub const CM33_MVFR0: u32 = 0x1011_0021;
/// FPv5-SP-D16 `MVFR1` reset value.
pub const CM33_MVFR1: u32 = 0x1100_0011;
/// FPv5-SP-D16 `MVFR2` reset value.
pub const CM33_MVFR2: u32 = 0x0000_0040;
/// `CCR` reset value (`STKALIGN` bit 9 is `RES1` on ARMv8-M).
pub const CM33_CCR_RESET: u32 = 1 << 9;
/// `FPCCR` reset value (`ASPEN` bit 31 | `LSPEN` bit 30).
pub const CM33_FPCCR_RESET: u32 = (1 << 31) | (1 << 30);
/// `ICTR.INTLINESNUM` for 240..256 NVIC IRQs (`(7 + 1) * 32 = 256`).
const CM_ICTR_LINES: u32 = 7;

const OFF_ICTR: u64 = 0x004;
const OFF_ACTLR: u64 = 0x008;
const OFF_SYST_CSR: u64 = 0x010;
const OFF_SYST_RVR: u64 = 0x014;
const OFF_SYST_CVR: u64 = 0x018;
const OFF_SYST_CALIB: u64 = 0x01c;
const OFF_NVIC_START: u64 = 0x100;
const OFF_NVIC_END: u64 = 0x4f0;
const OFF_CPUID: u64 = 0xd00;
const OFF_ICSR: u64 = 0xd04;
const OFF_VTOR: u64 = 0xd08;
const OFF_AIRCR: u64 = 0xd0c;
const OFF_SCR: u64 = 0xd10;
const OFF_CCR: u64 = 0xd14;
const OFF_SHPR_START: u64 = 0xd18;
const OFF_SHPR_END: u64 = 0xd24;
const OFF_SHCSR: u64 = 0xd24;
const OFF_CFSR: u64 = 0xd28;
const OFF_HFSR: u64 = 0xd2c;
const OFF_DFSR: u64 = 0xd30;
const OFF_MMFAR: u64 = 0xd34;
const OFF_BFAR: u64 = 0xd38;
const OFF_AFSR: u64 = 0xd3c;
const OFF_CPACR: u64 = 0xd88;
const OFF_NSACR: u64 = 0xd8c;
const OFF_DEMCR: u64 = 0xdfc;
const OFF_STIR: u64 = 0xf00;
const OFF_FPCCR: u64 = 0xf34;
const OFF_FPCAR: u64 = 0xf38;
const OFF_FPDSCR: u64 = 0xf3c;
const OFF_MVFR0: u64 = 0xf40;
const OFF_MVFR1: u64 = 0xf44;
const OFF_MVFR2: u64 = 0xf48;

const AIRCR_VECTKEY_WRITE: u32 = 0x05fa;
const AIRCR_VECTKEYSTAT_READ: u32 = 0xfa05_0000;
const AIRCR_SYSRESETREQ: u32 = 1 << 2;
const AIRCR_PRIGROUP_MASK: u32 = 0x0000_0700;

const VTOR_ALIGN_MASK: u32 = !0x7f;
const SYST_MASK_24: u32 = 0x00ff_ffff;
const SYST_CSR_ENABLE: u32 = 1 << 0;
const SYST_CSR_TICKINT: u32 = 1 << 1;
const SYST_CSR_CLKSOURCE: u32 = 1 << 2;
const SYST_CSR_COUNTFLAG: u32 = 1 << 16;
const SYST_CALIB_RESET: u32 = 1 << 30;

const ICSR_PENDSTCLR: u32 = 1 << 25;
const ICSR_PENDSTSET: u32 = 1 << 26;
const ICSR_PENDSVCLR: u32 = 1 << 27;
const ICSR_PENDSVSET: u32 = 1 << 28;
const ICSR_PENDNMICLR: u32 = 1 << 30;
const ICSR_PENDNMISET: u32 = 1 << 31;
const ICSR_RETTOBASE: u32 = 1 << 11;
const ICSR_ISRPENDING: u32 = 1 << 22;

/// `SCR` bit 4: `SEVONPEND` (pending interrupt transition sets Event Register).
pub const CM_SCR_SEVONPEND: u32 = 1 << 4;
/// `SHCSR` bit 16: `MEMFAULTENA`.
pub const CM_SHCSR_MEMFAULTENA: u32 = 1 << 16;
/// `SHCSR` bit 17: `BUSFAULTENA`.
pub const CM_SHCSR_BUSFAULTENA: u32 = 1 << 17;
/// `SHCSR` bit 18: `USGFAULTENA`.
pub const CM_SHCSR_USGFAULTENA: u32 = 1 << 18;
/// `FPCCR` bit 31: `ASPEN` (automatic state preservation enable).
pub const CM_FPCCR_ASPEN: u32 = 1 << 31;

/// Priority constant for `NMI` (exception 2).
pub const CM_PRIO_NMI: i32 = -2;
/// Priority constant for `HardFault` (exception 3).
pub const CM_PRIO_HARDFAULT: i32 = -1;
/// Base execution priority in Thread mode with no active exceptions.
pub const CM_PRIO_THREAD: i32 = 256;

const SHPR_COUNT: usize = 12;
const STIR_IRQ_MASK: u32 = 0x1ff;

/// Selected pending exception candidate with its numeric priority (lower is higher urgency).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PendingException {
    /// ARMv8-M exception number (`2` = NMI, `14` = PendSV, `15` = SysTick, `16 + irq` = NVIC).
    pub exc_num: u32,
    /// Signed architectural priority (`-2` NMI, `-1` HardFault, `0..=255` configurable).
    pub priority: i32,
}

/// ARMv8-M System Control Space (`0xe000_e000`, `4 KiB`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CortexMScs {
    name: String,
    prio_mask: u8,
    trustzone_enabled: bool,
    nvic: Nvic,
    actlr: u32,
    syst_csr: u32,
    syst_rvr: u32,
    syst_cvr: u32,
    vtor: u32,
    aircr: u32,
    scr: u32,
    ccr: u32,
    shpr: [u8; SHPR_COUNT],
    shcsr: u32,
    cfsr: u32,
    hfsr: u32,
    dfsr: u32,
    mmfar: u32,
    bfar: u32,
    afsr: u32,
    cpacr: u32,
    nsacr: u32,
    demcr: u32,
    fpccr: u32,
    fpcar: u32,
    fpdscr: u32,
    pending_nmi: bool,
    pending_pendsv: bool,
    pending_systick: bool,
    active_nmi: bool,
    active_pendsv: bool,
    active_systick: bool,
    vect_active: u32,
    active_count: u32,
    sysresetreq: bool,
    sevonpend_epoch: u64,
}

impl Default for CortexMScs {
    fn default() -> Self {
        Self::new("cm33-scs", 0, 4)
    }
}

impl CortexMScs {
    /// Create a reset [`CortexMScs`] with initial `vtor` and `prio_bits` (`1..=8`).
    #[must_use]
    pub fn new(name: impl Into<String>, vtor: u32, prio_bits: u8) -> Self {
        let bits = prio_bits.clamp(1, 8);
        let prio_mask = u8::MAX << (8 - bits);
        Self {
            name: name.into(),
            prio_mask,
            trustzone_enabled: false,
            nvic: Nvic::new("nvic"),
            actlr: 0,
            syst_csr: 0,
            syst_rvr: 0,
            syst_cvr: 0,
            vtor: vtor & VTOR_ALIGN_MASK,
            aircr: 0,
            scr: 0,
            ccr: CM33_CCR_RESET,
            shpr: [0; SHPR_COUNT],
            shcsr: 0,
            cfsr: 0,
            hfsr: 0,
            dfsr: 0,
            mmfar: 0,
            bfar: 0,
            afsr: 0,
            cpacr: 0,
            nsacr: 0,
            demcr: 0,
            fpccr: CM33_FPCCR_RESET,
            fpcar: 0,
            fpdscr: 0,
            pending_nmi: false,
            pending_pendsv: false,
            pending_systick: false,
            active_nmi: false,
            active_pendsv: false,
            active_systick: false,
            vect_active: 0,
            active_count: 0,
            sysresetreq: false,
            sevonpend_epoch: 0,
        }
    }

    /// Borrow the embedded [`Nvic`].
    #[must_use]
    pub const fn nvic(&self) -> &Nvic {
        &self.nvic
    }

    /// Mutably borrow the embedded [`Nvic`].
    pub fn nvic_mut(&mut self) -> &mut Nvic {
        &mut self.nvic
    }

    /// Return the current `SCB.VTOR` (128-byte aligned).
    #[must_use]
    pub const fn vtor(&self) -> u32 {
        self.vtor
    }

    /// Enable or disable TrustZone `NVIC.ITNS` security filtering (default `false`).
    pub fn set_trustzone_enabled(&mut self, enabled: bool) {
        self.trustzone_enabled = enabled;
    }

    /// Return `true` if `SYST_CSR.CLKSOURCE` selects the processor clock (bit 2).
    #[must_use]
    pub const fn systick_uses_cpu_clock(&self) -> bool {
        (self.syst_csr & SYST_CSR_CLKSOURCE) != 0
    }

    /// Set `SCB.VTOR` (128-byte aligned).
    pub fn set_vtor(&mut self, vtor: u32) {
        self.vtor = vtor & VTOR_ALIGN_MASK;
    }

    /// Return `ACTLR` (`0xe000_e008`, e.g. bit 29 `EXTEXCLALL`).
    #[must_use]
    pub const fn actlr(&self) -> u32 {
        self.actlr
    }

    /// Return `SCB.CPACR` (`0xe000_ed88`).
    #[must_use]
    pub const fn cpacr(&self) -> u32 {
        self.cpacr
    }

    /// Return `SCB.SCR` (`0xe000_ed10`).
    #[must_use]
    pub const fn scr(&self) -> u32 {
        self.scr
    }

    /// Return `SCB.SHCSR` (`0xe000_ed24`).
    #[must_use]
    pub const fn shcsr(&self) -> u32 {
        self.shcsr
    }

    /// Return `SCB.CFSR` (`0xe000_ed28`).
    #[must_use]
    pub const fn cfsr(&self) -> u32 {
        self.cfsr
    }

    /// Return `SCB.HFSR` (`0xe000_ed2c`).
    #[must_use]
    pub const fn hfsr(&self) -> u32 {
        self.hfsr
    }

    /// Return `SCB.BFAR` (`0xe000_ed38`).
    #[must_use]
    pub const fn bfar(&self) -> u32 {
        self.bfar
    }

    /// Return `DEMCR` (`0xe000_edfc`).
    #[must_use]
    pub const fn demcr(&self) -> u32 {
        self.demcr
    }

    /// Return `FPCCR` (`0xe000_ef34`).
    #[must_use]
    pub const fn fpccr(&self) -> u32 {
        self.fpccr
    }

    /// Return `true` if `CPACR` grants CP10/CP11 access and `FPCCR.ASPEN` is set.
    #[must_use]
    pub const fn fp_auto_stack_enabled(&self) -> bool {
        ((self.cpacr >> 20) & 0xf) != 0 && (self.fpccr & CM_FPCCR_ASPEN) != 0
    }

    /// Return `true` if the guest requested a reset via `AIRCR.SYSRESETREQ`.
    #[must_use]
    pub const fn sysresetreq(&self) -> bool {
        self.sysresetreq
    }

    /// Clear the latched `AIRCR.SYSRESETREQ` flag and return its prior value.
    pub fn take_sysresetreq(&mut self) -> bool {
        let prev = self.sysresetreq;
        self.sysresetreq = false;
        prev
    }

    /// Return the monotonic `SEVONPEND` transition counter (bumped on 0 -> 1 pending edges).
    #[must_use]
    pub const fn sevonpend_epoch(&self) -> u64 {
        self.sevonpend_epoch
    }

    /// Latch a fault status into `CFSR` (and optionally `BFAR`/`MMFAR`).
    pub fn record_fault(&mut self, cfsr_bits: u32, hfsr_bits: u32, bfar: Option<u32>) {
        self.cfsr |= cfsr_bits;
        self.hfsr |= hfsr_bits;
        if let Some(addr) = bfar {
            self.bfar = addr;
        }
    }

    /// Set the active exception tracking state reflected in `ICSR.VECTACTIVE` and `RETTOBASE`.
    pub fn set_active_summary(&mut self, vect_active: u32, active_count: u32) {
        self.vect_active = vect_active & STIR_IRQ_MASK;
        self.active_count = active_count;
    }

    /// Mark an external NVIC IRQ (`0..240`) pending, bumping `sevonpend_epoch` on a `0 -> 1` edge.
    pub fn set_pending_irq(&mut self, irq: u32) {
        if (irq as usize) >= NVIC_MAX_IRQS {
            return;
        }
        let was_pending = self.nvic.is_pending(irq);
        self.nvic.set_pending(irq);
        if !was_pending {
            self.sevonpend_epoch = self.sevonpend_epoch.wrapping_add(1);
        }
    }

    /// Clear a pending external NVIC IRQ (`0..240`).
    pub fn clear_pending_irq(&mut self, irq: u32) {
        self.nvic.clear_pending(irq);
    }

    /// Enable an external NVIC IRQ (`0..240`).
    pub fn enable_irq(&mut self, irq: u32) {
        self.nvic.enable_irq(irq);
    }

    /// Mark `NMI` (exception 2) pending.
    pub fn set_pending_nmi(&mut self) {
        if !self.pending_nmi {
            self.pending_nmi = true;
            self.sevonpend_epoch = self.sevonpend_epoch.wrapping_add(1);
        }
    }

    /// Mark `PendSV` (exception 14) pending.
    pub fn set_pending_pendsv(&mut self) {
        if !self.pending_pendsv {
            self.pending_pendsv = true;
            self.sevonpend_epoch = self.sevonpend_epoch.wrapping_add(1);
        }
    }

    /// Advance the 24-bit `SysTick` down-counter by `cycles`, pending `SysTick` on underflow.
    pub fn tick_systick(&mut self, cycles: u64) {
        if (self.syst_csr & SYST_CSR_ENABLE) == 0 || cycles == 0 {
            return;
        }
        let reload = u64::from(self.syst_rvr & SYST_MASK_24);
        if reload == 0 {
            return;
        }
        let cur = u64::from(self.syst_cvr & SYST_MASK_24);
        let period = reload + 1;
        if cur == 0 {
            let rem = cycles % period;
            self.syst_cvr =
                ((reload.wrapping_sub(rem.saturating_sub(1))) & u64::from(SYST_MASK_24)) as u32;
            if cycles >= period {
                self.fire_systick();
            }
        } else if cycles >= cur {
            let after = cycles - cur;
            let rem = after % period;
            self.syst_cvr = ((reload.wrapping_sub(rem)) & u64::from(SYST_MASK_24)) as u32;
            self.fire_systick();
        } else {
            self.syst_cvr = (cur - cycles) as u32;
        }
    }

    fn fire_systick(&mut self) {
        self.syst_csr |= SYST_CSR_COUNTFLAG;
        if (self.syst_csr & SYST_CSR_TICKINT) != 0 && !self.pending_systick {
            self.pending_systick = true;
            self.sevonpend_epoch = self.sevonpend_epoch.wrapping_add(1);
        }
    }

    /// Return the architectural signed priority of exception `exc_num`.
    #[must_use]
    pub fn exception_priority(&self, exc_num: u32) -> i32 {
        match exc_num {
            CM_EXC_NMI => CM_PRIO_NMI,
            CM_EXC_HARDFAULT => CM_PRIO_HARDFAULT,
            4..=15 => i32::from(self.shpr[(exc_num - 4) as usize] & self.prio_mask),
            n if n >= CM_EXC_EXTERNAL_BASE => {
                let irq = n - CM_EXC_EXTERNAL_BASE;
                i32::from(self.nvic.priority(irq) & self.prio_mask)
            }
            _ => CM_PRIO_THREAD,
        }
    }

    /// Return `true` if `exc_num` is currently pending and enabled (ignoring active/mask bits).
    #[must_use]
    pub fn highest_pending_exception(&self) -> Option<PendingException> {
        let mut best: Option<PendingException> = None;
        let mut consider = |exc_num: u32, priority: i32| {
            let replace = match best {
                None => true,
                Some(cur) => (priority, exc_num) < (cur.priority, cur.exc_num),
            };
            if replace {
                best = Some(PendingException { exc_num, priority });
            }
        };
        if self.pending_nmi && !self.active_nmi {
            consider(CM_EXC_NMI, CM_PRIO_NMI);
        }
        if self.pending_pendsv && !self.active_pendsv {
            consider(CM_EXC_PENDSV, self.exception_priority(CM_EXC_PENDSV));
        }
        if self.pending_systick && !self.active_systick {
            consider(CM_EXC_SYSTICK, self.exception_priority(CM_EXC_SYSTICK));
        }
        // Inspect NVIC without its internal PRIMASK/BASEPRI (Core evaluates masks directly).
        for irq in 0..(NVIC_MAX_IRQS as u32) {
            if self.nvic.is_enabled(irq) && self.nvic.is_pending(irq) && !self.nvic.is_active(irq) {
                let prio = i32::from(self.nvic.priority(irq) & self.prio_mask);
                consider(CM_EXC_EXTERNAL_BASE + irq, prio);
            }
        }
        best
    }

    /// Acknowledge `exc_num` upon exception entry (clearing pending and setting active).
    pub fn acknowledge_exception(&mut self, exc_num: u32) {
        match exc_num {
            CM_EXC_NMI => {
                self.pending_nmi = false;
                self.active_nmi = true;
            }
            CM_EXC_PENDSV => {
                self.pending_pendsv = false;
                self.active_pendsv = true;
            }
            CM_EXC_SYSTICK => {
                self.pending_systick = false;
                self.active_systick = true;
            }
            n if n >= CM_EXC_EXTERNAL_BASE => {
                self.nvic.acknowledge(n - CM_EXC_EXTERNAL_BASE);
            }
            _ => {}
        }
    }

    /// Deactivate `exc_num` upon `EXC_RETURN`.
    pub fn deactivate_exception(&mut self, exc_num: u32) {
        match exc_num {
            CM_EXC_NMI => self.active_nmi = false,
            CM_EXC_PENDSV => self.active_pendsv = false,
            CM_EXC_SYSTICK => self.active_systick = false,
            n if n >= CM_EXC_EXTERNAL_BASE => {
                self.nvic.deactivate(n - CM_EXC_EXTERNAL_BASE);
            }
            _ => {}
        }
    }

    /// Reset all SCS registers and embedded NVIC state, preserving `name`, `prio_mask`,
    /// `trustzone_enabled`, and `vtor`.
    pub fn reset_state(&mut self) -> Result<(), BusError> {
        let name = self.name.clone();
        let prio_mask = self.prio_mask;
        let tz = self.trustzone_enabled;
        let vtor = self.vtor;
        *self = Self::new(name, vtor, 8);
        self.prio_mask = prio_mask;
        self.trustzone_enabled = tz;
        Ok(())
    }

    fn read_icsr(&self) -> u32 {
        let mut val = self.vect_active & STIR_IRQ_MASK;
        if self.active_count <= 1 {
            val |= ICSR_RETTOBASE;
        }
        if let Some(pend) = self.highest_pending_exception() {
            val |= (pend.exc_num & STIR_IRQ_MASK) << 12;
        }
        if (0..(NVIC_MAX_IRQS as u32)).any(|i| self.nvic.is_pending(i)) {
            val |= ICSR_ISRPENDING;
        }
        if self.pending_systick {
            val |= ICSR_PENDSTSET;
        }
        if self.pending_pendsv {
            val |= ICSR_PENDSVSET;
        }
        if self.pending_nmi {
            val |= ICSR_PENDNMISET;
        }
        val
    }

    fn write_icsr(&mut self, val: u32) {
        if (val & ICSR_PENDSTCLR) != 0 {
            self.pending_systick = false;
        }
        if (val & ICSR_PENDSTSET) != 0 {
            if !self.pending_systick {
                self.sevonpend_epoch = self.sevonpend_epoch.wrapping_add(1);
            }
            self.pending_systick = true;
        }
        if (val & ICSR_PENDSVCLR) != 0 {
            self.pending_pendsv = false;
        }
        if (val & ICSR_PENDSVSET) != 0 {
            if !self.pending_pendsv {
                self.sevonpend_epoch = self.sevonpend_epoch.wrapping_add(1);
            }
            self.pending_pendsv = true;
        }
        if (val & ICSR_PENDNMICLR) != 0 {
            self.pending_nmi = false;
        }
        if (val & ICSR_PENDNMISET) != 0 {
            self.set_pending_nmi();
        }
    }

    /// Perform an MMIO read at `offset` within the `4 KiB` SCS window.
    pub fn read_mmio(&mut self, offset: u64, txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let end = checked_end(offset, buf.len() as u64)?;
        if end > CM_SCS_SIZE {
            return Err(BusError::Unmapped { addr: txn.addr });
        }
        if offset >= OFF_NVIC_START && end <= OFF_NVIC_END {
            let eff_txn = self.effective_nvic_txn(txn);
            return self.nvic.read(offset - OFF_NVIC_START, &eff_txn, buf);
        }
        if offset >= OFF_SHPR_START && end <= OFF_SHPR_END {
            let start = (offset - OFF_SHPR_START) as usize;
            for (i, slot) in buf.iter_mut().enumerate() {
                *slot = self.shpr[start + i] & self.prio_mask;
            }
            return Ok(());
        }
        let aligned = offset & !3;
        let word = match aligned {
            OFF_ICTR => CM_ICTR_LINES,
            OFF_ACTLR => self.actlr,
            OFF_SYST_CSR => {
                let cur = self.syst_csr;
                self.syst_csr &= !SYST_CSR_COUNTFLAG;
                cur
            }
            OFF_SYST_RVR => self.syst_rvr & SYST_MASK_24,
            OFF_SYST_CVR => self.syst_cvr & SYST_MASK_24,
            OFF_SYST_CALIB => SYST_CALIB_RESET,
            OFF_CPUID => CM33_CPUID_RESET,
            OFF_ICSR => self.read_icsr(),
            OFF_VTOR => self.vtor,
            OFF_AIRCR => AIRCR_VECTKEYSTAT_READ | (self.aircr & AIRCR_PRIGROUP_MASK),
            OFF_SCR => self.scr,
            OFF_CCR => self.ccr | CM33_CCR_RESET,
            OFF_SHCSR => self.shcsr,
            OFF_CFSR => self.cfsr,
            OFF_HFSR => self.hfsr,
            OFF_DFSR => self.dfsr,
            OFF_MMFAR => self.mmfar,
            OFF_BFAR => self.bfar,
            OFF_AFSR => self.afsr,
            OFF_CPACR => self.cpacr,
            OFF_NSACR => self.nsacr,
            OFF_DEMCR => self.demcr,
            OFF_FPCCR => self.fpccr,
            OFF_FPCAR => self.fpcar,
            OFF_FPDSCR => self.fpdscr,
            OFF_MVFR0 => CM33_MVFR0,
            OFF_MVFR1 => CM33_MVFR1,
            OFF_MVFR2 => CM33_MVFR2,
            _ => 0,
        };
        let raw = word.to_le_bytes();
        let shift = (offset & 3) as usize;
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = raw.get(shift + i).copied().unwrap_or(0);
        }
        Ok(())
    }

    /// Perform an MMIO write at `offset` within the `4 KiB` SCS window.
    pub fn write_mmio(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let end = checked_end(offset, data.len() as u64)?;
        if end > CM_SCS_SIZE {
            return Err(BusError::Unmapped { addr: txn.addr });
        }
        if offset >= OFF_NVIC_START && end <= OFF_NVIC_END {
            let eff_txn = self.effective_nvic_txn(txn);
            let was_enabled_pending = self.count_pending_irqs();
            self.nvic.write(offset - OFF_NVIC_START, &eff_txn, data)?;
            if offset >= OFF_NVIC_START + 0x300 {
                let base = (offset - OFF_NVIC_START - 0x300) as usize;
                for i in 0..data.len() {
                    let irq = (base + i) as u32;
                    let masked = self.nvic.priority(irq) & self.prio_mask;
                    self.nvic.set_priority(irq, masked);
                }
            }
            if self.count_pending_irqs() > was_enabled_pending {
                self.sevonpend_epoch = self.sevonpend_epoch.wrapping_add(1);
            }
            return Ok(());
        }
        if offset >= OFF_SHPR_START && end <= OFF_SHPR_END {
            let start = (offset - OFF_SHPR_START) as usize;
            for (i, &b) in data.iter().enumerate() {
                self.shpr[start + i] = b & self.prio_mask;
            }
            return Ok(());
        }
        let aligned = offset & !3;
        let shift = (offset & 3) as u32 * 8;
        let mut raw = [0u8; 4];
        for (i, &b) in data.iter().take(4).enumerate() {
            raw[i] = b;
        }
        let val = u32::from_le_bytes(raw) << shift;
        match aligned {
            OFF_ACTLR => self.actlr = val,
            OFF_SYST_CSR => {
                let rw_mask = SYST_CSR_ENABLE | SYST_CSR_TICKINT | SYST_CSR_CLKSOURCE;
                self.syst_csr = (self.syst_csr & SYST_CSR_COUNTFLAG) | (val & rw_mask);
            }
            OFF_SYST_RVR => self.syst_rvr = val & SYST_MASK_24,
            OFF_SYST_CVR => {
                self.syst_cvr = 0;
                self.syst_csr &= !SYST_CSR_COUNTFLAG;
            }
            OFF_ICSR => self.write_icsr(val),
            OFF_VTOR => self.vtor = val & VTOR_ALIGN_MASK,
            OFF_AIRCR => {
                if (val >> 16) == AIRCR_VECTKEY_WRITE {
                    self.aircr = val & AIRCR_PRIGROUP_MASK;
                    if (val & AIRCR_SYSRESETREQ) != 0 {
                        self.sysresetreq = true;
                    }
                }
            }
            OFF_SCR => self.scr = val,
            OFF_CCR => self.ccr = val | CM33_CCR_RESET,
            OFF_SHCSR => self.shcsr = val,
            OFF_CFSR => self.cfsr &= !val,
            OFF_HFSR => self.hfsr &= !val,
            OFF_DFSR => self.dfsr &= !val,
            OFF_MMFAR => self.mmfar = val,
            OFF_BFAR => self.bfar = val,
            OFF_AFSR => self.afsr &= !val,
            OFF_CPACR => self.cpacr = val,
            OFF_NSACR => self.nsacr = val,
            OFF_DEMCR => self.demcr = val,
            OFF_STIR => self.set_pending_irq(val & STIR_IRQ_MASK),
            OFF_FPCCR => self.fpccr = val,
            OFF_FPCAR => self.fpcar = val,
            OFF_FPDSCR => self.fpdscr = val,
            _ => {}
        }
        Ok(())
    }

    fn effective_nvic_txn(&self, txn: &BusTxn) -> BusTxn {
        if self.trustzone_enabled {
            *txn
        } else {
            let mut copy = *txn;
            copy.security = SecurityState::Secure;
            copy
        }
    }

    fn count_pending_irqs(&self) -> u32 {
        (0..(NVIC_MAX_IRQS as u32))
            .filter(|&i| self.nvic.is_pending(i))
            .count() as u32
    }
}

/// Shareable handle wrapping [`CortexMScs`] (`Arc<Mutex<...>>`) implementing [`Peripheral`].
#[derive(Clone, Debug, Default)]
pub struct SharedCortexMScs {
    inner: Arc<Mutex<CortexMScs>>,
    name: String,
}

impl SharedCortexMScs {
    /// Construct a new [`SharedCortexMScs`] with initial `vtor` and `prio_bits`.
    #[must_use]
    pub fn new(name: impl Into<String>, vtor: u32, prio_bits: u8) -> Self {
        let name_str = name.into();
        Self {
            inner: Arc::new(Mutex::new(CortexMScs::new(
                name_str.clone(),
                vtor,
                prio_bits,
            ))),
            name: name_str,
        }
    }

    /// Borrow the underlying `Arc<Mutex<CortexMScs>>`.
    #[must_use]
    pub const fn inner(&self) -> &Arc<Mutex<CortexMScs>> {
        &self.inner
    }

    /// Execute `f` with a shared lock on the inner [`CortexMScs`].
    pub fn with_lock<R>(&self, f: impl FnOnce(&CortexMScs) -> R) -> Option<R> {
        match self.inner.lock() {
            Ok(guard) => Some(f(&guard)),
            Err(_poisoned) => None,
        }
    }

    /// Execute `f` with a mutable lock on the inner [`CortexMScs`].
    pub fn with_lock_mut<R>(&self, f: impl FnOnce(&mut CortexMScs) -> R) -> Option<R> {
        match self.inner.lock() {
            Ok(mut guard) => Some(f(&mut guard)),
            Err(_poisoned) => None,
        }
    }

    /// Mark an external NVIC IRQ pending on this core's SCS.
    pub fn set_pending_irq(&self, irq: u32) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.set_pending_irq(irq);
        }
    }

    /// Clear a pending external NVIC IRQ on this core's SCS.
    pub fn clear_pending_irq(&self, irq: u32) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.clear_pending_irq(irq);
        }
    }

    /// Advance this core's `SysTick` down-counter by `cycles`.
    pub fn tick_systick(&self, cycles: u64) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.tick_systick(cycles);
        }
    }

    /// Return `SCB.VTOR`.
    #[must_use]
    pub fn vtor(&self) -> u32 {
        self.with_lock(CortexMScs::vtor).unwrap_or(0)
    }

    /// Set `SCB.VTOR`.
    pub fn set_vtor(&self, vtor: u32) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.set_vtor(vtor);
        }
    }

    /// Return the currently active exception number (`ICSR.VECTACTIVE`, `0` = Thread mode).
    #[must_use]
    pub fn active_exception(&self) -> u32 {
        self.with_lock(|s| s.vect_active).unwrap_or(0)
    }

    /// Return and clear the latched `AIRCR.SYSRESETREQ` flag.
    pub fn take_sysreset_req(&self) -> bool {
        self.with_lock_mut(CortexMScs::take_sysresetreq)
            .unwrap_or(false)
    }
}

impl Peripheral for SharedCortexMScs {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }

    fn size(&self) -> u64 {
        CM_SCS_SIZE
    }

    fn read(&mut self, offset: u64, txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let mut guard = self.inner.lock().map_err(|_| BusError::DeviceFault {
            component: self.name.clone(),
            msg: "CortexMScs mutex poisoned".to_string(),
        })?;
        guard.read_mmio(offset, txn, buf)
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let mut guard = self.inner.lock().map_err(|_| BusError::DeviceFault {
            component: self.name.clone(),
            msg: "CortexMScs mutex poisoned".to_string(),
        })?;
        guard.write_mmio(offset, txn, data)
    }

    fn reset(&mut self) -> Result<(), BusError> {
        let mut guard = self.inner.lock().map_err(|_| BusError::DeviceFault {
            component: self.name.clone(),
            msg: "CortexMScs mutex poisoned".to_string(),
        })?;
        guard.reset_state()
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        let guard = self.inner.lock().map_err(|_| BusError::DeviceFault {
            component: self.name.clone(),
            msg: "CortexMScs mutex poisoned".to_string(),
        })?;
        postcard::to_allocvec(&*guard).map_err(|err| BusError::DeviceFault {
            component: self.name.clone(),
            msg: err.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (decoded, trailing): (CortexMScs, &[u8]) =
            postcard::take_from_bytes(data).map_err(|err| BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: err.to_string(),
            })?;
        if !trailing.is_empty() {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: "trailing bytes in CortexMScs snapshot".to_string(),
            });
        }
        let mut guard = self.inner.lock().map_err(|_| BusError::DeviceFault {
            component: self.name.clone(),
            msg: "CortexMScs mutex poisoned".to_string(),
        })?;
        *guard = decoded;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

const DWT_OFF_CTRL: u64 = 0x000;
const DWT_OFF_CYCCNT: u64 = 0x004;
const DWT_OFF_PCSR: u64 = 0x01c;
const DWT_CTRL_CYCCNTENA: u32 = 1 << 0;
/// Default `DWT.CTRL` indicating 4 comparators (`NUMCOMP=4`) and cycle counter present.
const DWT_CTRL_RESET: u32 = 4 << 28;

/// ARMv8-M Data Watchpoint and Trace (`0xe000_1000`, `4 KiB`) exposing `CTRL` and `CYCCNT`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CortexMDwt {
    name: String,
    ctrl: u32,
    cyccnt: u32,
    last_chip_cycles: u64,
    last_pc: u32,
    auto_sync_cycles: bool,
}

impl CortexMDwt {
    /// Create a reset [`CortexMDwt`].
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ctrl: DWT_CTRL_RESET,
            cyccnt: 0,
            last_chip_cycles: 0,
            last_pc: 0,
            auto_sync_cycles: true,
        }
    }

    /// Synchronize `CYCCNT` with the owning chip's monotonic `cycles` and `pc`.
    pub fn sync_cycles(&mut self, chip_cycles: u64, pc: u32) {
        let delta = chip_cycles.saturating_sub(self.last_chip_cycles);
        self.last_chip_cycles = chip_cycles;
        self.last_pc = pc;
        if self.auto_sync_cycles && (self.ctrl & DWT_CTRL_CYCCNTENA) != 0 {
            self.cyccnt = self.cyccnt.wrapping_add(delta as u32);
        }
    }

    /// Advance `CYCCNT` directly by `delta` cycles when `CTRL.CYCCNTENA` is enabled.
    pub fn advance_cycles(&mut self, delta: u32) {
        if (self.ctrl & DWT_CTRL_CYCCNTENA) != 0 {
            self.cyccnt = self.cyccnt.wrapping_add(delta);
        }
    }

    /// Return current `DWT.CYCCNT`.
    #[must_use]
    pub const fn cyccnt(&self) -> u32 {
        self.cyccnt
    }

    /// Return `true` if `DWT.CTRL.CYCCNTENA` (bit 0) is enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        (self.ctrl & DWT_CTRL_CYCCNTENA) != 0
    }
}

/// Shareable [`CortexMDwt`] wrapper implementing [`Peripheral`].
#[derive(Clone, Debug)]
pub struct SharedCortexMDwt {
    inner: Arc<Mutex<CortexMDwt>>,
    name: String,
    live_cycles: Arc<AtomicU64>,
}

impl Default for SharedCortexMDwt {
    fn default() -> Self {
        Self::new("cm33-dwt")
    }
}

impl SharedCortexMDwt {
    /// Create a new [`SharedCortexMDwt`].
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        let name_str = name.into();
        Self {
            inner: Arc::new(Mutex::new(CortexMDwt::new(name_str.clone()))),
            name: name_str,
            live_cycles: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Publish the owning chip's current monotonic `cycles` and `pc` into `CYCCNT`.
    pub fn sync_cycles(&self, chip_cycles: u64, pc: u32) {
        self.live_cycles.store(chip_cycles, Ordering::Release);
        if let Ok(mut guard) = self.inner.lock() {
            guard.sync_cycles(chip_cycles, pc);
        }
    }

    /// Advance `CYCCNT` directly by `delta` cycles when `CTRL.CYCCNTENA` is set (e.g. while the
    /// core is sleeping in `WFE` and its retired-instruction counter is stationary).
    pub fn advance_cycles(&self, delta: u32) {
        if let Ok(mut guard) = self.inner.lock()
            && (guard.ctrl & DWT_CTRL_CYCCNTENA) != 0
        {
            guard.cyccnt = guard.cyccnt.wrapping_add(delta);
        }
    }

    /// Enable or disable automatic addition of retired-instruction deltas in `sync_cycles`
    /// (default `true`; set `false` when driving `CYCCNT` strictly from an external `clk_sys`
    /// clock via [`Self::advance_cycles`] or [`Self::set_cyccnt`]).
    pub fn set_auto_sync_cycles(&self, enable: bool) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.auto_sync_cycles = enable;
        }
    }

    /// Overwrite `DWT.CYCCNT` directly.
    pub fn set_cyccnt(&self, val: u32) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.cyccnt = val;
        }
    }

    /// Return current `DWT.CYCCNT`.
    #[must_use]
    pub fn cyccnt(&self) -> u32 {
        match self.inner.lock() {
            Ok(guard) => guard.cyccnt(),
            Err(_poisoned) => 0,
        }
    }
}

impl Peripheral for SharedCortexMDwt {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }

    fn size(&self) -> u64 {
        CM_DWT_SIZE
    }

    fn read(&mut self, offset: u64, txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let end = checked_end(offset, buf.len() as u64)?;
        if end > CM_DWT_SIZE {
            return Err(BusError::Unmapped { addr: txn.addr });
        }
        let guard = self.inner.lock().map_err(|_| BusError::DeviceFault {
            component: self.name.clone(),
            msg: "CortexMDwt mutex poisoned".to_string(),
        })?;
        let val = match offset & !3 {
            DWT_OFF_CTRL => guard.ctrl,
            DWT_OFF_CYCCNT => guard.cyccnt,
            DWT_OFF_PCSR => guard.last_pc,
            _ => 0,
        };
        let raw = val.to_le_bytes();
        let shift = (offset & 3) as usize;
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = raw.get(shift + i).copied().unwrap_or(0);
        }
        Ok(())
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let end = checked_end(offset, data.len() as u64)?;
        if end > CM_DWT_SIZE {
            return Err(BusError::Unmapped { addr: txn.addr });
        }
        let mut raw = [0u8; 4];
        for (i, &b) in data.iter().take(4).enumerate() {
            raw[i] = b;
        }
        let val = u32::from_le_bytes(raw);
        let mut guard = self.inner.lock().map_err(|_| BusError::DeviceFault {
            component: self.name.clone(),
            msg: "CortexMDwt mutex poisoned".to_string(),
        })?;
        match offset & !3 {
            DWT_OFF_CTRL => guard.ctrl = DWT_CTRL_RESET | (val & 0x0fff_ffff),
            DWT_OFF_CYCCNT => guard.cyccnt = val,
            _ => {}
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<(), BusError> {
        let mut guard = self.inner.lock().map_err(|_| BusError::DeviceFault {
            component: self.name.clone(),
            msg: "CortexMDwt mutex poisoned".to_string(),
        })?;
        guard.ctrl = DWT_CTRL_RESET;
        guard.cyccnt = 0;
        guard.last_chip_cycles = self.live_cycles.load(Ordering::Acquire);
        guard.last_pc = 0;
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        let guard = self.inner.lock().map_err(|_| BusError::DeviceFault {
            component: self.name.clone(),
            msg: "CortexMDwt mutex poisoned".to_string(),
        })?;
        postcard::to_allocvec(&*guard).map_err(|err| BusError::DeviceFault {
            component: self.name.clone(),
            msg: err.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (decoded, trailing): (CortexMDwt, &[u8]) =
            postcard::take_from_bytes(data).map_err(|err| BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: err.to_string(),
            })?;
        if !trailing.is_empty() {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: "trailing bytes in CortexMDwt snapshot".to_string(),
            });
        }
        let mut guard = self.inner.lock().map_err(|_| BusError::DeviceFault {
            component: self.name.clone(),
            msg: "CortexMDwt mutex poisoned".to_string(),
        })?;
        *guard = decoded;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

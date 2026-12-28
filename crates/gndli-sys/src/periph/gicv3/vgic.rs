//! 4-LR GICv3 virtual CPU interface (`ICH_*_EL2` / `ICV_*_EL1`) state machine.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use super::GICV3_SPURIOUS_IRQ;

struct PendingVirq {
    idx: usize,
    prio: u8,
}

/// Number of virtual CPU interface List Registers (`ICH_LR0..3_EL2`).
pub const VGIC_NUM_LRS: usize = 4;

/// GICv3 virtual CPU interface maintenance interrupt PPI (`16 + 9 = 25`).
pub const VGIC_MAINT_IRQ: u32 = 25;

/// `ICH_VTR_EL2` value: `PRIbits=4` (5b), `PREbits=4` (5b), `A3V=1`, `ListRegs=3` (4 LRs).
pub const VGIC_ICH_VTR_EL2: u64 = 0x9020_0003;

const VGIC_IDLE_PRIO: u8 = 0xff;
const VGIC_PRIO_GROUP_SHIFT: u32 = 3;
const VGIC_SPURIOUS_MIN: u32 = 1020;
const VGIC_HCR_EN: u64 = 1 << 0;
const VGIC_HCR_UIE: u64 = 1 << 1;
const VGIC_HCR_LRENPIE: u64 = 1 << 2;
const VGIC_HCR_NPIE: u64 = 1 << 3;
const VGIC_HCR_VGRP0_EIE: u64 = 1 << 4;
const VGIC_HCR_VGRP0_DIE: u64 = 1 << 5;
const VGIC_HCR_VGRP1_EIE: u64 = 1 << 6;
const VGIC_HCR_VGRP1_DIE: u64 = 1 << 7;
const VGIC_HCR_EOICOUNT_SHIFT: u32 = 27;
const VGIC_HCR_EOICOUNT_MASK: u64 = 0x1f;
const VGIC_VMCR_VENG0: u64 = 1 << 0;
const VGIC_VMCR_VENG1: u64 = 1 << 1;
const VGIC_VMCR_VEOIM: u64 = 1 << 9;
const VGIC_VMCR_VBPR1_SHIFT: u32 = 18;
const VGIC_VMCR_VBPR1_MASK: u64 = 0x7;
const VGIC_VMCR_VPMR_SHIFT: u32 = 24;
const VGIC_VMCR_VPMR_MASK: u64 = 0xff;
const VGIC_MISR_EOI: u64 = 1 << 0;
const VGIC_MISR_U: u64 = 1 << 1;
const VGIC_MISR_LRENP: u64 = 1 << 2;
const VGIC_MISR_NP: u64 = 1 << 3;
const VGIC_MISR_VGRP0_E: u64 = 1 << 4;
const VGIC_MISR_VGRP0_D: u64 = 1 << 5;
const VGIC_MISR_VGRP1_E: u64 = 1 << 6;
const VGIC_MISR_VGRP1_D: u64 = 1 << 7;
const VGIC_LR_PINTID_SHIFT: u32 = 32;
const VGIC_LR_PINTID_MASK: u64 = 0x3ff;
const VGIC_LR_EOI: u64 = 1 << 41;
const VGIC_LR_PRIO_SHIFT: u32 = 48;
const VGIC_LR_GROUP1: u64 = 1 << 60;
const VGIC_LR_HW: u64 = 1 << 61;
const VGIC_LR_STATE_SHIFT: u32 = 62;
const VGIC_LR_STATE_MASK: u64 = 0x3;
const VGIC_LR_INACTIVE: u64 = 0b00;
const VGIC_LR_PENDING: u64 = 0b01;
const VGIC_LR_ACTIVE: u64 = 0b10;
const VGIC_LR_ACTIVE_BIT: u64 = 1 << 63;

/// 4-LR GICv3 virtual CPU interface (`ICH_*_EL2` / `ICV_*_EL1`) state machine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VgicV3 {
    /// `ICH_HCR_EL2` hypervisor control register.
    pub hcr: u64,
    /// `ICH_VMCR_EL2` virtual machine control register (mirrors `ICV_PMR`/`IGRPEN`/`CTLR`/`BPR`).
    pub vmcr: u64,
    /// `ICH_AP1R0_EL2` active priorities register (5 priority bits, `prio >> 3`).
    pub ap1r0: u64,
    /// `ICH_LR0..3_EL2` list registers.
    pub lrs: [u64; VGIC_NUM_LRS],
}

impl VgicV3 {
    /// Return `true` when the virtual CPU interface is enabled (`ICH_HCR_EL2.En == 1`).
    #[must_use]
    pub const fn enabled(&self) -> bool {
        (self.hcr & VGIC_HCR_EN) != 0
    }
    /// Read virtual Group 1 enable (`ICH_VMCR_EL2.VENG1`, mirrored by `ICV_IGRPEN1_EL1`).
    #[must_use]
    pub const fn veng1(&self) -> bool {
        (self.vmcr & VGIC_VMCR_VENG1) != 0
    }
    /// Update `ICH_VMCR_EL2.VENG1`.
    pub const fn set_veng1(&mut self, en: bool) {
        self.vmcr = if en {
            self.vmcr | VGIC_VMCR_VENG1
        } else {
            self.vmcr & !VGIC_VMCR_VENG1
        };
    }
    /// Read virtual EOI mode (`ICH_VMCR_EL2.VEOIM`, mirrored by `ICV_CTLR_EL1.EOImode`).
    #[must_use]
    pub const fn veoim(&self) -> bool {
        (self.vmcr & VGIC_VMCR_VEOIM) != 0
    }
    /// Update `ICH_VMCR_EL2.VEOIM`.
    pub const fn set_veoim(&mut self, split: bool) {
        self.vmcr = if split {
            self.vmcr | VGIC_VMCR_VEOIM
        } else {
            self.vmcr & !VGIC_VMCR_VEOIM
        };
    }
    /// Read virtual priority mask (`ICH_VMCR_EL2.VPMR`, mirrored by `ICV_PMR_EL1`).
    #[must_use]
    pub const fn vpmr(&self) -> u8 {
        ((self.vmcr >> VGIC_VMCR_VPMR_SHIFT) & VGIC_VMCR_VPMR_MASK) as u8
    }
    /// Update `ICH_VMCR_EL2.VPMR`.
    pub const fn set_vpmr(&mut self, pmr: u8) {
        self.vmcr = (self.vmcr & !(VGIC_VMCR_VPMR_MASK << VGIC_VMCR_VPMR_SHIFT))
            | ((pmr as u64) << VGIC_VMCR_VPMR_SHIFT);
    }
    /// Read virtual binary point register 1 (`ICH_VMCR_EL2.VBPR1`).
    #[must_use]
    pub const fn vbpr1(&self) -> u8 {
        ((self.vmcr >> VGIC_VMCR_VBPR1_SHIFT) & VGIC_VMCR_VBPR1_MASK) as u8
    }
    /// Update `ICH_VMCR_EL2.VBPR1`.
    pub const fn set_vbpr1(&mut self, bpr: u8) {
        self.vmcr = (self.vmcr & !(VGIC_VMCR_VBPR1_MASK << VGIC_VMCR_VBPR1_SHIFT))
            | (((bpr as u64) & VGIC_VMCR_VBPR1_MASK) << VGIC_VMCR_VBPR1_SHIFT);
    }
    /// Current virtual running priority (`0xff` when idle, mirrored by `ICV_RPR_EL1`).
    #[must_use]
    pub const fn running_priority(&self) -> u8 {
        let ap = self.ap1r0 as u32;
        if ap == 0 {
            VGIC_IDLE_PRIO
        } else {
            (ap.trailing_zeros() as u8) << VGIC_PRIO_GROUP_SHIFT
        }
    }
    /// Compute `ICH_EISR_EL2`: bit `n` is 1 iff `LRn` is Inactive with `HW == 0` and `EOI == 1`.
    #[must_use]
    pub fn eisr(&self) -> u64 {
        let mut out = 0u64;
        for (i, &lr) in self.lrs.iter().enumerate() {
            let st = (lr >> VGIC_LR_STATE_SHIFT) & VGIC_LR_STATE_MASK;
            if st == VGIC_LR_INACTIVE && (lr & VGIC_LR_HW) == 0 && (lr & VGIC_LR_EOI) != 0 {
                out |= 1u64 << i;
            }
        }
        out
    }
    /// Compute `ICH_ELRSR_EL2`: bit `n` is 1 iff `LRn` is Inactive and not pending EOI status.
    #[must_use]
    pub fn elrsr(&self) -> u64 {
        let mut out = 0u64;
        for (i, &lr) in self.lrs.iter().enumerate() {
            let st = (lr >> VGIC_LR_STATE_SHIFT) & VGIC_LR_STATE_MASK;
            if st == VGIC_LR_INACTIVE && ((lr & VGIC_LR_HW) != 0 || (lr & VGIC_LR_EOI) == 0) {
                out |= 1u64 << i;
            }
        }
        out
    }
    /// Compute `ICH_MISR_EL2` maintenance interrupt status register.
    #[must_use]
    pub fn misr(&self) -> u64 {
        let mut valid = 0usize;
        let mut pending = 0usize;
        for &lr in &self.lrs {
            let st = (lr >> VGIC_LR_STATE_SHIFT) & VGIC_LR_STATE_MASK;
            if st != VGIC_LR_INACTIVE {
                valid += 1;
            }
            if (st & VGIC_LR_PENDING) != 0 {
                pending += 1;
            }
        }
        let eoicount = (self.hcr >> VGIC_HCR_EOICOUNT_SHIFT) & VGIC_HCR_EOICOUNT_MASK;
        let veng0 = (self.vmcr & VGIC_VMCR_VENG0) != 0;
        let mut m = 0u64;
        if self.eisr() != 0 {
            m |= VGIC_MISR_EOI;
        }
        if (self.hcr & VGIC_HCR_UIE) != 0 && valid <= 1 {
            m |= VGIC_MISR_U;
        }
        if (self.hcr & VGIC_HCR_LRENPIE) != 0 && eoicount != 0 {
            m |= VGIC_MISR_LRENP;
        }
        if (self.hcr & VGIC_HCR_NPIE) != 0 && pending == 0 {
            m |= VGIC_MISR_NP;
        }
        if (self.hcr & VGIC_HCR_VGRP0_EIE) != 0 && veng0 {
            m |= VGIC_MISR_VGRP0_E;
        }
        if (self.hcr & VGIC_HCR_VGRP0_DIE) != 0 && !veng0 {
            m |= VGIC_MISR_VGRP0_D;
        }
        if (self.hcr & VGIC_HCR_VGRP1_EIE) != 0 && self.veng1() {
            m |= VGIC_MISR_VGRP1_E;
        }
        if (self.hcr & VGIC_HCR_VGRP1_DIE) != 0 && !self.veng1() {
            m |= VGIC_MISR_VGRP1_D;
        }
        m
    }
    /// Return `true` when maintenance PPI [`VGIC_MAINT_IRQ`] (25) should be asserted.
    #[must_use]
    pub fn maintenance_irq_pending(&self) -> bool {
        self.enabled() && self.misr() != 0
    }
    fn highest_pending_slot(&self, check_limit: bool) -> Option<usize> {
        if !self.enabled() || !self.veng1() {
            return None;
        }
        let limit = if check_limit {
            self.vpmr().min(self.running_priority())
        } else {
            VGIC_IDLE_PRIO
        };
        let mut best: Option<PendingVirq> = None;
        for (i, &lr) in self.lrs.iter().enumerate() {
            let st = (lr >> VGIC_LR_STATE_SHIFT) & VGIC_LR_STATE_MASK;
            let vintid = lr as u32;
            let prio = (lr >> VGIC_LR_PRIO_SHIFT) as u8;
            if st != VGIC_LR_PENDING
                || (lr & VGIC_LR_GROUP1) == 0
                || prio >= limit
                || (VGIC_SPURIOUS_MIN..=GICV3_SPURIOUS_IRQ).contains(&vintid)
            {
                continue;
            }
            if best.as_ref().is_none_or(|b| prio < b.prio) {
                best = Some(PendingVirq { idx: i, prio });
            }
        }
        best.map(|b| b.idx)
    }
    /// Peek the highest-priority deliverable Group 1 `vINTID` without transitioning its LR.
    #[must_use]
    pub fn highest_pending_virq(&self) -> Option<u32> {
        self.highest_pending_slot(true).map(|i| self.lrs[i] as u32)
    }
    /// Read `ICV_HPPIR1_EL1` (highest pending Group 1 `vINTID`, or `1023`).
    #[must_use]
    pub fn hppir1(&self) -> u32 {
        self.highest_pending_slot(false)
            .map_or(GICV3_SPURIOUS_IRQ, |i| self.lrs[i] as u32)
    }
    /// Acknowledge the highest-priority pending Group 1 vIRQ (`ICV_IAR1_EL1`).
    pub fn ack_virq(&mut self) -> u32 {
        let Some(idx) = self.highest_pending_slot(true) else {
            return GICV3_SPURIOUS_IRQ;
        };
        let lr = self.lrs[idx];
        let prio = (lr >> VGIC_LR_PRIO_SHIFT) as u8;
        self.lrs[idx] = (lr & !(VGIC_LR_STATE_MASK << VGIC_LR_STATE_SHIFT))
            | (VGIC_LR_ACTIVE << VGIC_LR_STATE_SHIFT);
        self.ap1r0 |= 1u64 << (prio >> VGIC_PRIO_GROUP_SHIFT);
        lr as u32
    }
    /// Handle `ICV_EOIR1_EL1`: drops running priority and, when `VEOIM == 0`, deactivates `vintid`.
    /// Returns `Some(pINTID)` if a `HW=1` list register requires physical deactivation.
    pub fn eoi_virq(&mut self, vintid: u32) -> Option<u32> {
        let ap = self.ap1r0 as u32;
        if ap != 0 {
            self.ap1r0 = u64::from(ap & ap.wrapping_sub(1));
        }
        if self.veoim() {
            None
        } else {
            self.deactivate_virq(vintid)
        }
    }
    /// Handle `ICV_DIR_EL1`: deactivates `vintid` when `VEOIM == 1`.
    pub fn dir_virq(&mut self, vintid: u32) -> Option<u32> {
        if self.veoim() {
            self.deactivate_virq(vintid)
        } else {
            None
        }
    }
    fn deactivate_virq(&mut self, vintid: u32) -> Option<u32> {
        for lr in &mut self.lrs {
            if (*lr & VGIC_LR_ACTIVE_BIT) != 0
                && (*lr as u32) == vintid
                && (*lr & VGIC_LR_GROUP1) != 0
            {
                let hw_pintid = ((*lr & VGIC_LR_HW) != 0)
                    .then_some(((*lr >> VGIC_LR_PINTID_SHIFT) & VGIC_LR_PINTID_MASK) as u32);
                *lr &= !VGIC_LR_ACTIVE_BIT;
                return hw_pintid;
            }
        }
        let next = (((self.hcr >> VGIC_HCR_EOICOUNT_SHIFT) & VGIC_HCR_EOICOUNT_MASK) + 1)
            & VGIC_HCR_EOICOUNT_MASK;
        self.hcr = (self.hcr & !(VGIC_HCR_EOICOUNT_MASK << VGIC_HCR_EOICOUNT_SHIFT))
            | (next << VGIC_HCR_EOICOUNT_SHIFT);
        None
    }
}

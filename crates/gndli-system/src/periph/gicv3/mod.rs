//! Clean-room AArch64 GICv3 Distributor (`GICD`), Redistributor (`GICR`), and CPU interface.
//!
//! Supports SGI (`0..16`), PPI (`16..32`), and SPI (`32..256`), Group 0 / Group 1S / Group 1NS,
//! `PMR` masking, lower-numeric priority arbitration and preemption, spurious INTID `1023`,
//! `IAR`/`EOIR` active-state tracking, and full deterministic snapshot/restore.

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU8, AtomicU16, Ordering};
use std::sync::{Arc, Mutex};

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral};
use crate::trust::{BusTxn, SecurityState};

/// Total number of supported interrupt IDs (`0..256`: SGI + PPI + SPI).
pub const GICV3_MAX_IRQS: usize = 256;

/// Lowest architectural Locality-specific Peripheral Interrupt (`LPI`) INTID.
pub const GICV3_LPI_MIN_INTID: u32 = 8192;

/// `GICR_CTLR` bit 0: enable LPI delivery on this redistributor.
pub const GICR_CTLR_ENABLE_LPIS: u32 = 1 << 0;

/// Spurious interrupt ID returned by `IAR` when no deliverable IRQ is pending.
pub const GICV3_SPURIOUS_IRQ: u32 = 1023;

/// Default `GICD` distributor aperture size (`64 KiB`).
pub const GICD_SIZE: u64 = 0x1_0000;

/// Default `GICR` redistributor aperture size (`128 KiB`).
pub const GICR_SIZE: u64 = 0x2_0000;

pub mod its;
mod vgic;

pub use its::{
    GITS_BASER_BASE, GITS_BASER_COUNT, GITS_BASER_TYPE_COLLECTION, GITS_BASER_TYPE_DEVICE,
    GITS_BASER_TYPE_SHIFT, GITS_BASER_VALID, GITS_CBASER, GITS_CREADR, GITS_CTLR,
    GITS_CTLR_ENABLED, GITS_CTLR_QUIESCENT, GITS_CWRITER, GITS_IIDR, GITS_PIDR2, GITS_SIZE,
    GITS_TRANSLATER, GITS_TYPER, GicV3Its, ITS_CMD_CLEAR, ITS_CMD_DISCARD, ITS_CMD_INT,
    ITS_CMD_INV, ITS_CMD_INVALL, ITS_CMD_MAPC, ITS_CMD_MAPD, ITS_CMD_MAPI, ITS_CMD_MAPTI,
    ITS_CMD_SIZE, ITS_CMD_SYNC, ItsCommand, ItsDeviceEntry, ItsIttEntry,
};
pub use vgic::{VGIC_ICH_VTR_EL2, VGIC_MAINT_IRQ, VGIC_NUM_LRS, VgicV3};

const BITMAP_WORDS: usize = GICV3_MAX_IRQS / 32;
const MAX_LPI_ENTRIES: usize = 65_536;
const LPI_BASE_MASK: u64 = 0x000f_ffff_ffff_f000;
const HINT_ANY_PENDING: u8 = 1 << 0;
const HINT_ENABLED_PENDING: u8 = 1 << 1;

const fn pack_pmr_grp1(pmr: u8, grp1_ns_en: bool) -> u16 {
    ((pmr as u16) << 1) | (grp1_ns_en as u16)
}

fn compute_hint(st: &GicV3State) -> u8 {
    let mut any_pending = 0u32;
    let mut any_enabled = 0u32;
    for w in 0..BITMAP_WORDS {
        let p = st.pending[w];
        any_pending |= p;
        any_enabled |= st.enabled[w] & p & !st.active[w];
    }
    let lpi_any = !st.lpi_pending.is_empty();
    let lpi_en = (st.gicr_ctlr & GICR_CTLR_ENABLE_LPIS) != 0
        && st
            .lpi_pending
            .iter()
            .any(|id| (st.lpi_config.get(id).copied().unwrap_or(0) & 1) != 0);
    (u8::from(any_pending != 0 || lpi_any) * HINT_ANY_PENDING)
        | (u8::from(any_enabled != 0 || lpi_en) * HINT_ENABLED_PENDING)
}

/// GICv3 interrupt security/delivery group.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum IrqGroup {
    /// Group 0 (Secure FIQ).
    Group0,
    /// Secure Group 1 (Secure IRQ).
    Group1S,
    /// Non-Secure Group 1 (Non-Secure IRQ).
    #[default]
    Group1Ns,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct GicV3State {
    gicd_ctlr: u32,
    enabled: [u32; BITMAP_WORDS],
    pending: [u32; BITMAP_WORDS],
    active: [u32; BITMAP_WORDS],
    group: [u32; BITMAP_WORDS],
    grpmod: [u32; BITMAP_WORDS],
    icfgr: [u32; GICV3_MAX_IRQS / 16],
    priority: Vec<u8>,
    pmr: u8,
    igrpen0: bool,
    igrpen1_s: bool,
    igrpen1_ns: bool,
    /// Stack of `(irq, priority)` representing currently active preempting IRQs.
    active_stack: Vec<(u32, u8)>,
    #[serde(default)]
    gicr_ctlr: u32,
    #[serde(default)]
    gicr_propbaser: u64,
    #[serde(default)]
    gicr_pendbaser: u64,
    #[serde(default)]
    lpi_config: BTreeMap<u32, u8>,
    #[serde(default)]
    lpi_pending: BTreeSet<u32>,
}

impl Default for GicV3State {
    fn default() -> Self {
        Self {
            gicd_ctlr: 0x07, // EnableGrp0 | EnableGrp1NS | EnableGrp1S
            enabled: [0; BITMAP_WORDS],
            pending: [0; BITMAP_WORDS],
            active: [0; BITMAP_WORDS],
            group: [u32::MAX; BITMAP_WORDS], // default Group 1NS
            grpmod: [0; BITMAP_WORDS],
            icfgr: [0; GICV3_MAX_IRQS / 16],
            priority: vec![0xa0; GICV3_MAX_IRQS],
            pmr: 0xff,
            igrpen0: true,
            igrpen1_s: true,
            igrpen1_ns: true,
            active_stack: Vec::new(),
            gicr_ctlr: 0,
            gicr_propbaser: 0,
            gicr_pendbaser: 0,
            lpi_config: BTreeMap::new(),
            lpi_pending: BTreeSet::new(),
        }
    }
}

impl GicV3State {
    fn running_priority(&self) -> u8 {
        self.active_stack.last().map_or(0xff, |&(_, p)| p)
    }

    fn irq_group(&self, irq: u32) -> IrqGroup {
        let idx = irq as usize;
        let g = (self.group[idx / 32] >> (idx % 32)) & 1;
        let m = (self.grpmod[idx / 32] >> (idx % 32)) & 1;
        match (g, m) {
            (0, 0) => IrqGroup::Group0,
            (0, 1) => IrqGroup::Group1S,
            _ => IrqGroup::Group1Ns,
        }
    }

    fn set_irq_group(&mut self, irq: u32, grp: IrqGroup) {
        let idx = irq as usize;
        if idx >= GICV3_MAX_IRQS {
            return;
        }
        let bit = 1u32 << (idx % 32);
        match grp {
            IrqGroup::Group0 => {
                self.group[idx / 32] &= !bit;
                self.grpmod[idx / 32] &= !bit;
            }
            IrqGroup::Group1S => {
                self.group[idx / 32] &= !bit;
                self.grpmod[idx / 32] |= bit;
            }
            IrqGroup::Group1Ns => {
                self.group[idx / 32] |= bit;
                self.grpmod[idx / 32] &= !bit;
            }
        }
    }

    fn group_enabled(&self, grp: IrqGroup) -> bool {
        match grp {
            IrqGroup::Group0 => (self.gicd_ctlr & (1 << 0)) != 0 && self.igrpen0,
            IrqGroup::Group1Ns => (self.gicd_ctlr & (1 << 1)) != 0 && self.igrpen1_ns,
            IrqGroup::Group1S => (self.gicd_ctlr & (1 << 2)) != 0 && self.igrpen1_s,
        }
    }

    fn highest_pending(&self, filter: Option<IrqGroup>) -> Option<(u32, u8)> {
        let mut best: Option<(u32, u8)> = None;
        let limit = self.pmr.min(self.running_priority());
        for w in 0..BITMAP_WORDS {
            let mut mask = self.enabled[w] & self.pending[w] & !self.active[w];
            while mask != 0 {
                let bit = mask.trailing_zeros();
                mask &= mask - 1;
                let irq = (w as u32) * 32 + bit;
                let grp = self.irq_group(irq);
                if let Some(req) = filter
                    && grp != req
                {
                    continue;
                }
                if !self.group_enabled(grp) {
                    continue;
                }
                let prio = self.priority[irq as usize];
                if prio >= limit {
                    continue;
                }
                match best {
                    None => best = Some((irq, prio)),
                    Some((b_irq, b_prio)) if (prio, irq) < (b_prio, b_irq) => {
                        best = Some((irq, prio));
                    }
                    _ => {}
                }
            }
        }
        if (self.gicr_ctlr & GICR_CTLR_ENABLE_LPIS) != 0
            && filter.is_none_or(|g| g == IrqGroup::Group1Ns)
            && self.group_enabled(IrqGroup::Group1Ns)
        {
            for &irq in &self.lpi_pending {
                let cfg = self.lpi_config.get(&irq).copied().unwrap_or(0);
                if (cfg & 1) == 0 {
                    continue;
                }
                let prio = cfg & 0xfc;
                if prio < limit && best.is_none_or(|(b_irq, b_prio)| (prio, irq) < (b_prio, b_irq))
                {
                    best = Some((irq, prio));
                }
            }
        }
        best
    }

    fn iar(&mut self, filter: Option<IrqGroup>) -> u32 {
        let Some((irq, prio)) = self.highest_pending(filter) else {
            return GICV3_SPURIOUS_IRQ;
        };
        if irq >= GICV3_LPI_MIN_INTID {
            let _removed = self.lpi_pending.remove(&irq);
        } else {
            let idx = irq as usize;
            let bit = 1u32 << (idx % 32);
            self.pending[idx / 32] &= !bit;
            self.active[idx / 32] |= bit;
        }
        if self.active_stack.len() < GICV3_MAX_IRQS + 64 {
            self.active_stack.push((irq, prio));
        }
        irq
    }

    fn priority_drop(&mut self, irq: u32) {
        if (irq as usize) >= GICV3_MAX_IRQS && irq < GICV3_LPI_MIN_INTID {
            return;
        }
        if let Some(pos) = self.active_stack.iter().rposition(|&(i, _)| i == irq) {
            let _removed = self.active_stack.remove(pos);
        }
    }

    fn deactivate(&mut self, irq: u32) {
        let idx = irq as usize;
        if idx >= GICV3_MAX_IRQS {
            return;
        }
        let bit = 1u32 << (idx % 32);
        self.active[idx / 32] &= !bit;
    }

    fn eoir(&mut self, irq: u32) {
        self.deactivate(irq);
        self.priority_drop(irq);
    }

    fn access_mask(&self, word_idx: u64, is_sec: bool) -> u32 {
        let idx = match usize::try_from(word_idx) {
            Ok(i) if i < BITMAP_WORDS => i,
            _ => return 0,
        };
        if is_sec {
            u32::MAX
        } else {
            // Per GICv3, Group 1NS corresponds to `IGROUPR` bit = 1 (matching `irq_group`).
            self.group[idx]
        }
    }

    fn read_reg(&self, offset: u64, is_sec: bool) -> u32 {
        match offset {
            0x0000 => {
                if is_sec {
                    self.gicd_ctlr
                } else {
                    // Expose only EnableGrp1NS (bit 1) and ARE_NS (bit 5) to Non-Secure callers.
                    self.gicd_ctlr & ((1 << 1) | (1 << 5))
                }
            }
            0x0004 => (15 << 19) | (((GICV3_MAX_IRQS as u32) / 32) - 1), // GICD_TYPER (IDbits=16)
            0x0008 => 0x0000_043b,                                       // GICD_IIDR
            0xffe8 => 0x0000_003b,                                       // GICD_PIDR2 (GICv3)
            o if (0x0080..0x0100).contains(&o) => {
                if is_sec {
                    read_word(&self.group, (o - 0x0080) / 4)
                } else {
                    0 // RAZ from Non-Secure
                }
            }
            o if (0x0100..0x0200).contains(&o) => {
                let w = (if o < 0x0180 { o - 0x0100 } else { o - 0x0180 }) / 4;
                read_word(&self.enabled, w) & self.access_mask(w, is_sec)
            }
            o if (0x0200..0x0300).contains(&o) => {
                let w = (if o < 0x0280 { o - 0x0200 } else { o - 0x0280 }) / 4;
                read_word(&self.pending, w) & self.access_mask(w, is_sec)
            }
            o if (0x0300..0x0400).contains(&o) => {
                let w = (if o < 0x0380 { o - 0x0300 } else { o - 0x0380 }) / 4;
                read_word(&self.active, w) & self.access_mask(w, is_sec)
            }
            o if (0x0400..0x0800).contains(&o) => {
                let base = (o - 0x0400) as usize;
                let mut raw = [0u8; 4];
                for (i, slot) in raw.iter_mut().enumerate() {
                    let irq = base + i;
                    if irq < GICV3_MAX_IRQS
                        && (is_sec || self.irq_group(irq as u32) == IrqGroup::Group1Ns)
                    {
                        *slot = self.priority[irq];
                    }
                }
                u32::from_le_bytes(raw)
            }
            o if (0x0c00..0x0d00).contains(&o) => {
                let idx = ((o - 0x0c00) / 4) as usize;
                let mut val = self.icfgr.get(idx).copied().unwrap_or(0);
                if !is_sec {
                    let mut mask = 0u32;
                    for slot in 0..16 {
                        let irq = (idx * 16 + slot) as u32;
                        if (irq as usize) < GICV3_MAX_IRQS
                            && self.irq_group(irq) == IrqGroup::Group1Ns
                        {
                            mask |= 0b11 << (slot * 2);
                        }
                    }
                    val &= mask;
                }
                val
            }
            o if (0x0d00..0x0d80).contains(&o) && is_sec => {
                read_word(&self.grpmod, (o - 0x0d00) / 4)
            }
            _ => 0,
        }
    }

    fn write_reg(&mut self, offset: u64, val: u32, len: usize, is_sec: bool) {
        match offset {
            0x0000 => {
                if is_sec {
                    self.gicd_ctlr = val;
                } else {
                    let ns_mask = (1 << 1) | (1 << 5);
                    self.gicd_ctlr = (self.gicd_ctlr & !ns_mask) | (val & ns_mask);
                }
            }
            o if (0x0080..0x0100).contains(&o) => {
                if is_sec {
                    set_word(&mut self.group, (o - 0x0080) / 4, val);
                }
            }
            o if (0x0100..0x0180).contains(&o) => {
                let w = (o - 0x0100) / 4;
                let mask = self.access_mask(w, is_sec);
                or_word(&mut self.enabled, w, val & mask);
            }
            o if (0x0180..0x0200).contains(&o) => {
                let w = (o - 0x0180) / 4;
                let mask = self.access_mask(w, is_sec);
                clear_word(&mut self.enabled, w, val & mask);
            }
            o if (0x0200..0x0280).contains(&o) => {
                let w = (o - 0x0200) / 4;
                let mask = self.access_mask(w, is_sec);
                or_word(&mut self.pending, w, val & mask);
            }
            o if (0x0280..0x0300).contains(&o) => {
                let w = (o - 0x0280) / 4;
                let mask = self.access_mask(w, is_sec);
                clear_word(&mut self.pending, w, val & mask);
            }
            o if (0x0300..0x0380).contains(&o) => {
                let w = (o - 0x0300) / 4;
                let bits = val & self.access_mask(w, is_sec);
                if let Some(slot) = self.active.get_mut(w as usize) {
                    let newly_set = bits & !*slot;
                    *slot |= bits;
                    let mut m = newly_set;
                    while m != 0 {
                        let bit = m.trailing_zeros();
                        m &= m - 1;
                        let irq = (w as u32) * 32 + bit;
                        if (irq as usize) < GICV3_MAX_IRQS {
                            self.active_stack.push((irq, self.priority[irq as usize]));
                        }
                    }
                }
            }
            o if (0x0380..0x0400).contains(&o) => {
                let w = (o - 0x0380) / 4;
                let bits = val & self.access_mask(w, is_sec);
                clear_word(&mut self.active, w, bits);
                let mut m = bits;
                while m != 0 {
                    let bit = m.trailing_zeros();
                    m &= m - 1;
                    let irq = (w as u32) * 32 + bit;
                    self.active_stack
                        .retain(|&(active_irq, _)| active_irq != irq);
                }
            }
            o if (0x0400..0x0800).contains(&o) => {
                let base = (o - 0x0400) as usize;
                let raw = val.to_le_bytes();
                let count = len.clamp(1, 4);
                for (i, &b) in raw.iter().take(count).enumerate() {
                    let irq = base + i;
                    if irq < GICV3_MAX_IRQS
                        && (is_sec || self.irq_group(irq as u32) == IrqGroup::Group1Ns)
                    {
                        self.priority[irq] = b;
                    }
                }
            }
            o if (0x0c00..0x0d00).contains(&o) => {
                let idx = ((o - 0x0c00) / 4) as usize;
                if is_sec {
                    if let Some(slot) = self.icfgr.get_mut(idx) {
                        *slot = val;
                    }
                } else {
                    let mut mask = 0u32;
                    for slot_i in 0..16 {
                        let irq = (idx * 16 + slot_i) as u32;
                        if (irq as usize) < GICV3_MAX_IRQS
                            && self.irq_group(irq) == IrqGroup::Group1Ns
                        {
                            mask |= 0b11 << (slot_i * 2);
                        }
                    }
                    if let Some(slot) = self.icfgr.get_mut(idx) {
                        *slot = (*slot & !mask) | (val & mask);
                    }
                }
            }
            o if (0x0d00..0x0d80).contains(&o) => {
                if is_sec {
                    set_word(&mut self.grpmod, (o - 0x0d00) / 4, val);
                }
            }
            0x0f00 => {
                // Legacy GICD_SGIR compatibility: low 4 bits = SGIINTID.
                let sgi = val & 0x0f;
                if is_sec || self.irq_group(sgi) == IrqGroup::Group1Ns {
                    self.pending[0] |= 1u32 << sgi;
                }
            }
            _ => {}
        }
    }
}

/// AArch64 GICv3 Distributor (`GICD`) and CPU interface handle.
#[derive(Clone, Debug)]
pub struct GicV3 {
    name: String,
    state: Arc<Mutex<GicV3State>>,
    hint: Arc<AtomicU8>,
    last_pmr_grp1: Arc<AtomicU16>,
}

impl Default for GicV3 {
    fn default() -> Self {
        Self::new("gicv3")
    }
}

impl GicV3 {
    /// Create a new GICv3 distributor instance.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            state: Arc::new(Mutex::new(GicV3State::default())),
            hint: Arc::new(AtomicU8::new(0)),
            last_pmr_grp1: Arc::new(AtomicU16::new(pack_pmr_grp1(0xff, true))),
        }
    }

    /// Create a paired [`GicV3Redist`] (`GICR`) sharing SGI/PPI state with this distributor.
    #[must_use]
    pub fn redistributor(&self) -> GicV3Redist {
        GicV3Redist {
            name: format!("{}-gicr", self.name),
            state: Arc::clone(&self.state),
            hint: Arc::clone(&self.hint),
        }
    }

    /// Lock-free hint returning `true` when any IRQ has its pending bit set.
    #[inline]
    #[must_use]
    pub fn has_any_pending_hint(&self) -> bool {
        (self.hint.load(Ordering::Acquire) & HINT_ANY_PENDING) != 0
    }

    /// Lock-free hint returning `true` when any enabled, inactive IRQ is currently pending.
    #[inline]
    #[must_use]
    pub fn has_enabled_pending_hint(&self) -> bool {
        (self.hint.load(Ordering::Acquire) & HINT_ENABLED_PENDING) != 0
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, GicV3State>, BusError> {
        self.state.lock().map_err(|err| BusError::DeviceFault {
            component: self.name.clone(),
            msg: format!("mutex poisoned: {err}"),
        })
    }

    /// Enable interrupt `irq`.
    pub fn enable_irq(&self, irq: u32) -> Result<(), BusError> {
        if (irq as usize) < GICV3_MAX_IRQS {
            let mut st = self.lock()?;
            st.enabled[(irq / 32) as usize] |= 1u32 << (irq % 32);
            self.hint.store(compute_hint(&st), Ordering::Release);
        }
        Ok(())
    }

    /// Disable interrupt `irq`.
    pub fn disable_irq(&self, irq: u32) -> Result<(), BusError> {
        if (irq as usize) < GICV3_MAX_IRQS {
            let mut st = self.lock()?;
            st.enabled[(irq / 32) as usize] &= !(1u32 << (irq % 32));
            self.hint.store(compute_hint(&st), Ordering::Release);
        }
        Ok(())
    }

    /// Mark interrupt `irq` pending.
    pub fn set_pending(&self, irq: u32) -> Result<(), BusError> {
        if (irq as usize) < GICV3_MAX_IRQS {
            let mut st = self.lock()?;
            let word = (irq / 32) as usize;
            let bit = 1u32 << (irq % 32);
            if (st.pending[word] & bit) == 0 {
                st.pending[word] |= bit;
                self.hint.store(compute_hint(&st), Ordering::Release);
            }
        }
        Ok(())
    }

    /// Clear pending state for interrupt `irq`.
    pub fn clear_pending(&self, irq: u32) -> Result<(), BusError> {
        if (irq as usize) < GICV3_MAX_IRQS && self.has_any_pending_hint() {
            let mut st = self.lock()?;
            let word = (irq / 32) as usize;
            let bit = 1u32 << (irq % 32);
            if (st.pending[word] & bit) != 0 {
                st.pending[word] &= !bit;
                self.hint.store(compute_hint(&st), Ordering::Release);
            }
        }
        Ok(())
    }

    /// Trigger a Software-Generated Interrupt (`0..16`).
    pub fn send_sgi(&self, sgi: u32) -> Result<(), BusError> {
        self.set_pending(sgi & 0x0f)
    }

    /// Set the priority byte for `irq` (lower value = higher priority).
    pub fn set_priority(&self, irq: u32, prio: u8) -> Result<(), BusError> {
        if (irq as usize) < GICV3_MAX_IRQS {
            let mut st = self.lock()?;
            st.priority[irq as usize] = prio;
        }
        Ok(())
    }

    /// Set the interrupt group for `irq`.
    pub fn set_group(&self, irq: u32, group: IrqGroup) -> Result<(), BusError> {
        let mut st = self.lock()?;
        st.set_irq_group(irq, group);
        Ok(())
    }

    /// Set the CPU interface Priority Mask Register (`ICC_PMR_EL1`).
    pub fn set_pmr(&self, pmr: u8) -> Result<(), BusError> {
        let mut st = self.lock()?;
        st.pmr = pmr;
        self.last_pmr_grp1
            .store(pack_pmr_grp1(st.pmr, st.igrpen1_ns), Ordering::Release);
        Ok(())
    }

    /// Read `ICC_PMR_EL1`.
    pub fn pmr(&self) -> Result<u8, BusError> {
        Ok(self.lock()?.pmr)
    }

    /// Enable or disable a CPU interface interrupt group (`ICC_IGRPEN*`).
    pub fn set_igrpen(&self, group: IrqGroup, enabled: bool) -> Result<(), BusError> {
        let mut st = self.lock()?;
        match group {
            IrqGroup::Group0 => st.igrpen0 = enabled,
            IrqGroup::Group1S => st.igrpen1_s = enabled,
            IrqGroup::Group1Ns => {
                st.igrpen1_ns = enabled;
                self.last_pmr_grp1
                    .store(pack_pmr_grp1(st.pmr, st.igrpen1_ns), Ordering::Release);
            }
        }
        Ok(())
    }

    /// Return the current highest-priority deliverable `(irq, priority)` across all groups.
    pub fn highest_pending(&self) -> Result<Option<(u32, u8)>, BusError> {
        if !self.has_enabled_pending_hint() {
            return Ok(None);
        }
        Ok(self.lock()?.highest_pending(None))
    }

    /// Acknowledge the highest-priority pending interrupt (optional `group` filter).
    ///
    /// Returns [`GICV3_SPURIOUS_IRQ`] (`1023`) if none is deliverable.
    pub fn iar(&self, group: Option<IrqGroup>) -> Result<u32, BusError> {
        if !self.has_enabled_pending_hint() {
            return Ok(GICV3_SPURIOUS_IRQ);
        }
        let mut st = self.lock()?;
        let id = st.iar(group);
        if id != GICV3_SPURIOUS_IRQ {
            self.hint.store(compute_hint(&st), Ordering::Release);
        }
        Ok(id)
    }

    /// Synchronize `PMR` and `Group1Ns` enable, optionally drain `eoi`/`dir`, and return the
    /// highest-priority deliverable IRQ under a single mutex acquisition (lock-free when idle).
    pub(crate) fn sync_and_highest_pending(
        &self,
        pmr: u8,
        grp1_ns_en: bool,
        eoi: Option<u32>,
        dir: Option<u32>,
    ) -> Result<Option<(u32, u8)>, BusError> {
        self.sync_and_highest_pending_mode(pmr, grp1_ns_en, eoi, dir, false)
    }

    /// Synchronize `PMR` and `Group1Ns` enable, draining `eoi` (priority drop only when
    /// `eoimode` is `true`, otherwise drop + deactivate) and `dir` (deactivate only), and return
    /// the highest-priority deliverable IRQ under a single mutex acquisition.
    pub(crate) fn sync_and_highest_pending_mode(
        &self,
        pmr: u8,
        grp1_ns_en: bool,
        eoi: Option<u32>,
        dir: Option<u32>,
        eoimode: bool,
    ) -> Result<Option<(u32, u8)>, BusError> {
        let packed = pack_pmr_grp1(pmr, grp1_ns_en);
        if eoi.is_none()
            && dir.is_none()
            && !self.has_enabled_pending_hint()
            && self.last_pmr_grp1.load(Ordering::Acquire) == packed
        {
            return Ok(None);
        }
        let mut st = self.lock()?;
        let mut changed = false;
        if let Some(irq) = eoi {
            if eoimode {
                st.priority_drop(irq);
            } else {
                st.eoir(irq);
            }
            changed = true;
        }
        if let Some(irq) = dir {
            st.deactivate(irq);
            changed = true;
        }
        if changed {
            self.hint.store(compute_hint(&st), Ordering::Release);
        }
        st.pmr = pmr;
        st.igrpen1_ns = grp1_ns_en;
        self.last_pmr_grp1.store(packed, Ordering::Release);
        Ok(st.highest_pending(None))
    }

    /// Synchronize `PMR` and `Group1Ns` enable, optionally drain `eoi`/`dir`, and acknowledge
    /// the highest-priority deliverable IRQ under a single mutex acquisition (lock-free when idle).
    pub(crate) fn sync_and_iar(
        &self,
        pmr: u8,
        grp1_ns_en: bool,
        eoi: Option<u32>,
        dir: Option<u32>,
    ) -> Result<u32, BusError> {
        self.sync_and_iar_mode(pmr, grp1_ns_en, eoi, dir, false)
    }

    /// Synchronize `PMR` and `Group1Ns` enable, draining `eoi` (respecting `eoimode`) and `dir`
    /// (deactivate only), and acknowledge the highest-priority deliverable IRQ.
    pub(crate) fn sync_and_iar_mode(
        &self,
        pmr: u8,
        grp1_ns_en: bool,
        eoi: Option<u32>,
        dir: Option<u32>,
        eoimode: bool,
    ) -> Result<u32, BusError> {
        let packed = pack_pmr_grp1(pmr, grp1_ns_en);
        if eoi.is_none()
            && dir.is_none()
            && !self.has_enabled_pending_hint()
            && self.last_pmr_grp1.load(Ordering::Acquire) == packed
        {
            return Ok(GICV3_SPURIOUS_IRQ);
        }
        let mut st = self.lock()?;
        let mut changed = false;
        if let Some(irq) = eoi {
            if eoimode {
                st.priority_drop(irq);
            } else {
                st.eoir(irq);
            }
            changed = true;
        }
        if let Some(irq) = dir {
            st.deactivate(irq);
            changed = true;
        }
        st.pmr = pmr;
        st.igrpen1_ns = grp1_ns_en;
        self.last_pmr_grp1.store(packed, Ordering::Release);
        let id = st.iar(None);
        if changed || id != GICV3_SPURIOUS_IRQ {
            self.hint.store(compute_hint(&st), Ordering::Release);
        }
        Ok(id)
    }

    /// Drop running priority for `irq` without clearing its active bit (`ICC_EOIR*` with
    /// `ICC_CTLR_EL1.EOImode == 1`).
    pub fn priority_drop(&self, irq: u32) -> Result<(), BusError> {
        let mut st = self.lock()?;
        st.priority_drop(irq);
        self.hint.store(compute_hint(&st), Ordering::Release);
        Ok(())
    }

    /// Deactivate `irq` (`ICC_DIR*`), clearing its active bit without dropping running priority.
    pub fn deactivate(&self, irq: u32) -> Result<(), BusError> {
        let mut st = self.lock()?;
        st.deactivate(irq);
        self.hint.store(compute_hint(&st), Ordering::Release);
        Ok(())
    }

    /// Signal end-of-interrupt (`ICC_EOIR*`), clearing the active bit and dropping running priority.
    pub fn eoir(&self, irq: u32) -> Result<(), BusError> {
        let mut st = self.lock()?;
        st.eoir(irq);
        self.hint.store(compute_hint(&st), Ordering::Release);
        Ok(())
    }

    /// Return `true` if `irq` (SGI/PPI/SPI or LPI `>= 8192`) is currently pending.
    pub fn is_pending(&self, irq: u32) -> Result<bool, BusError> {
        if irq >= GICV3_LPI_MIN_INTID {
            return Ok(self.lock()?.lpi_pending.contains(&irq));
        }
        if (irq as usize) >= GICV3_MAX_IRQS {
            return Ok(false);
        }
        let st = self.lock()?;
        Ok((st.pending[(irq / 32) as usize] & (1u32 << (irq % 32))) != 0)
    }

    /// Return `true` if `irq` is currently active.
    pub fn is_active(&self, irq: u32) -> Result<bool, BusError> {
        if (irq as usize) >= GICV3_MAX_IRQS {
            return Ok(false);
        }
        let st = self.lock()?;
        Ok((st.active[(irq / 32) as usize] & (1u32 << (irq % 32))) != 0)
    }

    /// Return the current running priority (`0xff` when idle).
    pub fn running_priority(&self) -> Result<u8, BusError> {
        Ok(self.lock()?.running_priority())
    }
}

impl Peripheral for GicV3 {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }

    fn size(&self) -> u64 {
        GICD_SIZE
    }

    fn read(&mut self, offset: u64, txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let is_sec = matches!(txn.security, SecurityState::Secure | SecurityState::Root);
        let val = self.lock()?.read_reg(offset, is_sec);
        write_le_u32(val, buf);
        Ok(())
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let is_sec = matches!(txn.security, SecurityState::Secure | SecurityState::Root);
        let val = read_le_u32(data);
        let mut st = self.lock()?;
        st.write_reg(offset, val, data.len(), is_sec);
        self.hint.store(compute_hint(&st), Ordering::Release);
        Ok(())
    }

    fn pending_irq(&self) -> Option<u32> {
        if !self.has_enabled_pending_hint() {
            return None;
        }
        match self.state.lock() {
            Ok(st) => st.highest_pending(None).map(|(irq, _)| irq),
            Err(_poisoned) => None,
        }
    }

    fn reset(&mut self) -> Result<(), BusError> {
        let mut st = self.lock()?;
        *st = GicV3State::default();
        self.hint.store(0, Ordering::Release);
        self.last_pmr_grp1
            .store(pack_pmr_grp1(0xff, true), Ordering::Release);
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        let st = self.lock()?;
        postcard::to_allocvec(&*st).map_err(|e| BusError::DeviceFault {
            component: self.name.clone(),
            msg: e.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let decoded: GicV3State =
            postcard::from_bytes(data).map_err(|e| BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: e.to_string(),
            })?;
        if decoded.priority.len() != GICV3_MAX_IRQS
            || decoded.active_stack.len() > GICV3_MAX_IRQS + 64
            || decoded.lpi_config.len() > MAX_LPI_ENTRIES
            || decoded.lpi_pending.len() > MAX_LPI_ENTRIES
        {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: format!(
                    "invalid GicV3 snapshot table lengths (priority={}, active_stack={})",
                    decoded.priority.len(),
                    decoded.active_stack.len()
                ),
            });
        }
        let hint = compute_hint(&decoded);
        let packed = pack_pmr_grp1(decoded.pmr, decoded.igrpen1_ns);
        let mut st = self.lock()?;
        *st = decoded;
        self.hint.store(hint, Ordering::Release);
        self.last_pmr_grp1.store(packed, Ordering::Release);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Paired GICv3 Redistributor (`GICR`) exposing `RD_base` (`0x00000`) and `SGI_base` (`0x10000`).
#[derive(Clone, Debug)]
pub struct GicV3Redist {
    name: String,
    state: Arc<Mutex<GicV3State>>,
    hint: Arc<AtomicU8>,
}

impl Peripheral for GicV3Redist {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }

    fn size(&self) -> u64 {
        GICR_SIZE
    }

    fn read(&mut self, offset: u64, txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let is_sec = matches!(txn.security, SecurityState::Secure | SecurityState::Root);
        let st = self.state.lock().map_err(|err| BusError::DeviceFault {
            component: self.name.clone(),
            msg: format!("mutex poisoned: {err}"),
        })?;
        if offset < 0x1_0000 {
            let val64 = match offset & !0x7 {
                0x0000 if offset == 0x0000 => u64::from(st.gicr_ctlr),
                0x0000 => u64::from(0x0000_043bu32), // GICR_IIDR at 0x0004
                0x0008 => (1u64 << 4) | 1u64,        // GICR_TYPER: Last=1 | PLPIS=1
                0x0070 => st.gicr_propbaser,
                0x0078 => st.gicr_pendbaser,
                0xffe8 => 0x0000_003b,
                _ => 0,
            };
            let shift = if matches!(offset, 0x0004 | 0xffe8) {
                0
            } else {
                (offset & 0x7) * 8
            };
            let raw = (val64 >> shift).to_le_bytes();
            for (i, slot) in buf.iter_mut().enumerate() {
                *slot = raw.get(i).copied().unwrap_or(0);
            }
            return Ok(());
        }
        let sgi_off = offset - 0x1_0000;
        let val = if sgi_off == 0x0080
            || sgi_off == 0x0100
            || sgi_off == 0x0180
            || sgi_off == 0x0200
            || sgi_off == 0x0280
            || sgi_off == 0x0300
            || sgi_off == 0x0380
            || sgi_off == 0x0d00
            || (0x0400..0x0420).contains(&sgi_off)
        {
            st.read_reg(sgi_off, is_sec)
        } else {
            0
        };
        write_le_u32(val, buf);
        Ok(())
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let mut st = self.state.lock().map_err(|err| BusError::DeviceFault {
            component: self.name.clone(),
            msg: format!("mutex poisoned: {err}"),
        })?;
        if offset < 0x1_0000 {
            match offset {
                0x0000 => st.gicr_ctlr = read_le_u32(data) & GICR_CTLR_ENABLE_LPIS,
                0x0070 | 0x0074 => merge_le_u64(&mut st.gicr_propbaser, offset - 0x0070, data),
                0x0078 | 0x007c => merge_le_u64(&mut st.gicr_pendbaser, offset - 0x0078, data),
                0x00a0 => {
                    let id = read_le_u32(data);
                    if id >= GICV3_LPI_MIN_INTID && st.lpi_pending.len() < MAX_LPI_ENTRIES {
                        let _ins = st.lpi_pending.insert(id);
                    }
                }
                0x00b0 => {
                    let _rem = st.lpi_pending.remove(&read_le_u32(data));
                }
                _ => {}
            }
            self.hint.store(compute_hint(&st), Ordering::Release);
            return Ok(());
        }
        let is_sec = matches!(txn.security, SecurityState::Secure | SecurityState::Root);
        let sgi_off = offset - 0x1_0000;
        if sgi_off == 0x0080
            || sgi_off == 0x0100
            || sgi_off == 0x0180
            || sgi_off == 0x0200
            || sgi_off == 0x0280
            || sgi_off == 0x0300
            || sgi_off == 0x0380
            || sgi_off == 0x0d00
            || (0x0400..0x0420).contains(&sgi_off)
        {
            st.write_reg(sgi_off, read_le_u32(data), data.len(), is_sec);
            self.hint.store(compute_hint(&st), Ordering::Release);
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<(), BusError> {
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        // Primary state is snapshotted by `GicV3` distributor.
        Ok(Vec::new())
    }

    fn restore(&mut self, _data: &[u8]) -> Result<(), BusError> {
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn read_word(arr: &[u32; BITMAP_WORDS], idx: u64) -> u32 {
    arr.get(idx as usize).copied().unwrap_or(0)
}

fn set_word(arr: &mut [u32; BITMAP_WORDS], idx: u64, val: u32) {
    if let Some(slot) = arr.get_mut(idx as usize) {
        *slot = val;
    }
}

fn or_word(arr: &mut [u32; BITMAP_WORDS], idx: u64, val: u32) {
    if let Some(slot) = arr.get_mut(idx as usize) {
        *slot |= val;
    }
}

fn clear_word(arr: &mut [u32; BITMAP_WORDS], idx: u64, val: u32) {
    if let Some(slot) = arr.get_mut(idx as usize) {
        *slot &= !val;
    }
}

fn read_le_u32(data: &[u8]) -> u32 {
    let mut raw = [0u8; 4];
    for (i, &b) in data.iter().take(4).enumerate() {
        raw[i] = b;
    }
    u32::from_le_bytes(raw)
}

fn write_le_u32(val: u32, buf: &mut [u8]) {
    let raw = val.to_le_bytes();
    for (i, slot) in buf.iter_mut().enumerate() {
        *slot = raw.get(i).copied().unwrap_or(0);
    }
}

fn merge_le_u64(target: &mut u64, byte_off: u64, data: &[u8]) {
    let mut raw = target.to_le_bytes();
    for (i, &b) in data.iter().enumerate() {
        let idx = (byte_off as usize).saturating_add(i);
        if idx < 8 {
            raw[idx] = b;
        }
    }
    *target = u64::from_le_bytes(raw);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_persists_pmr_when_idle_and_restore_updates_hints() {
        let mut gic = GicV3::new("g0");
        assert!(!gic.has_any_pending_hint());
        assert_eq!(
            gic.sync_and_highest_pending(0x80, false, None, None)
                .expect("s"),
            None
        );
        assert_eq!(gic.pmr().expect("pmr"), 0x80);
        let snap_idle = gic.snapshot().expect("si");
        gic.enable_irq(27).expect("en");
        gic.set_pending(27).expect("p");
        assert!(gic.has_enabled_pending_hint());
        let snap_pend = gic.snapshot().expect("sp");
        gic.reset().expect("rst");
        assert!(!gic.has_any_pending_hint());
        assert_eq!(gic.pmr().expect("pmr_rst"), 0xff);
        gic.restore(&snap_pend).expect("rp");
        assert!(gic.has_enabled_pending_hint());
        gic.restore(&snap_idle).expect("ri");
        assert!(!gic.has_any_pending_hint());
        assert_eq!(gic.pmr().expect("pmr_idle"), 0x80);
    }
}

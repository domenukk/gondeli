//! Clean-room ARMv8-M Nested Vectored Interrupt Controller (NVIC) with `ITNS` security targeting.
//!
//! Exposes `ISER`, `ICER`, `ISPR`, `ICPR`, `IABR`, `ITNS`, and `IPR`. Per ARMv8-M, `ITNS` is
//! RAZ/WI from Non-Secure state, and Non-Secure accesses to `ISER`/`ICER`/`ISPR`/`ICPR`/`IPR`
//! only observe/modify interrupts whose `ITNS` bit is `1` (Non-Secure targeted).

#![forbid(unsafe_code)]

use core::any::Any;

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral};
use crate::trust::{BusTxn, SecurityState};

/// Maximum external NVIC interrupt count (`0..240`).
pub const NVIC_MAX_IRQS: usize = 240;

/// Default MMIO aperture size of [`Nvic`] (`4 KiB`, mapped at `0xe000_e100`).
pub const NVIC_SIZE: u64 = 0x1000;

const WORDS: usize = 8; // covers 256 bits (240 used)

/// ARMv8-M NVIC peripheral.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Nvic {
    name: String,
    iser: [u32; WORDS],
    ispr: [u32; WORDS],
    iabr: [u32; WORDS],
    itns: [u32; WORDS],
    ipr: Vec<u8>,
    /// `PRIMASK` bit (`true` masks configurable-priority exceptions).
    pub primask: bool,
    /// `BASEPRI` priority threshold (`0` = disabled; otherwise masks `prio >= basepri`).
    pub basepri: u8,
}

impl Default for Nvic {
    fn default() -> Self {
        Self::new("nvic")
    }
}

impl Nvic {
    /// Create a reset ARMv8-M NVIC (all IRQs initially Secure, `ITNS = 0`).
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            iser: [0; WORDS],
            ispr: [0; WORDS],
            iabr: [0; WORDS],
            itns: [0; WORDS],
            ipr: vec![0; NVIC_MAX_IRQS],
            primask: false,
            basepri: 0,
        }
    }

    /// Return `true` if `irq` is targeted to Non-Secure state (`ITNS[irq] == 1`).
    #[must_use]
    pub fn is_non_secure(&self, irq: u32) -> bool {
        let idx = irq as usize;
        if idx >= NVIC_MAX_IRQS {
            return false;
        }
        (self.itns[idx / 32] & (1u32 << (idx % 32))) != 0
    }

    /// Configure `ITNS[irq]` (`true` = Non-Secure, `false` = Secure).
    pub fn set_non_secure(&mut self, irq: u32, non_secure: bool) {
        let idx = irq as usize;
        if idx >= NVIC_MAX_IRQS {
            return;
        }
        let bit = 1u32 << (idx % 32);
        if non_secure {
            self.itns[idx / 32] |= bit;
        } else {
            self.itns[idx / 32] &= !bit;
        }
    }

    /// Enable `irq`.
    pub fn enable_irq(&mut self, irq: u32) {
        if (irq as usize) < NVIC_MAX_IRQS {
            self.iser[(irq / 32) as usize] |= 1u32 << (irq % 32);
        }
    }

    /// Disable `irq`.
    pub fn disable_irq(&mut self, irq: u32) {
        if (irq as usize) < NVIC_MAX_IRQS {
            self.iser[(irq / 32) as usize] &= !(1u32 << (irq % 32));
        }
    }

    /// Mark `irq` pending.
    pub fn set_pending(&mut self, irq: u32) {
        if (irq as usize) < NVIC_MAX_IRQS {
            self.ispr[(irq / 32) as usize] |= 1u32 << (irq % 32);
        }
    }

    /// Clear pending state for `irq`.
    pub fn clear_pending(&mut self, irq: u32) {
        if (irq as usize) < NVIC_MAX_IRQS {
            self.ispr[(irq / 32) as usize] &= !(1u32 << (irq % 32));
        }
    }

    /// Set the priority byte for `irq` (lower value = higher urgency).
    pub fn set_priority(&mut self, irq: u32, prio: u8) {
        if (irq as usize) < NVIC_MAX_IRQS {
            self.ipr[irq as usize] = prio;
        }
    }

    /// Return the configured priority byte for `irq` (`0` if out of range).
    #[must_use]
    pub fn priority(&self, irq: u32) -> u8 {
        self.ipr.get(irq as usize).copied().unwrap_or(0)
    }

    /// Return `true` if `irq` is enabled.
    #[must_use]
    pub fn is_enabled(&self, irq: u32) -> bool {
        (irq as usize) < NVIC_MAX_IRQS
            && (self.iser[(irq / 32) as usize] & (1u32 << (irq % 32))) != 0
    }

    /// Return `true` if `irq` is pending.
    #[must_use]
    pub fn is_pending(&self, irq: u32) -> bool {
        (irq as usize) < NVIC_MAX_IRQS
            && (self.ispr[(irq / 32) as usize] & (1u32 << (irq % 32))) != 0
    }

    /// Return `true` if `irq` is active.
    #[must_use]
    pub fn is_active(&self, irq: u32) -> bool {
        (irq as usize) < NVIC_MAX_IRQS
            && (self.iabr[(irq / 32) as usize] & (1u32 << (irq % 32))) != 0
    }

    /// Return the highest-priority pending, enabled, inactive interrupt (optionally restricted
    /// to interrupts matching `target_security`).
    #[must_use]
    pub fn highest_pending(&self, target_security: Option<SecurityState>) -> Option<(u32, u8)> {
        if self.primask {
            return None;
        }
        let mut best: Option<(u32, u8)> = None;
        for w in 0..WORDS {
            let mut mask = self.iser[w] & self.ispr[w] & !self.iabr[w];
            while mask != 0 {
                let bit = mask.trailing_zeros();
                mask &= mask - 1;
                let irq = (w as u32) * 32 + bit;
                if (irq as usize) >= NVIC_MAX_IRQS {
                    continue;
                }
                if let Some(sec) = target_security {
                    let is_ns = self.is_non_secure(irq);
                    match sec {
                        SecurityState::NonSecure if !is_ns => continue,
                        SecurityState::Secure if is_ns => continue,
                        _ => {}
                    }
                }
                let prio = self.ipr[irq as usize];
                if self.basepri != 0 && prio >= self.basepri {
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
        best
    }

    /// Acknowledge `irq`, clearing pending and setting active.
    pub fn acknowledge(&mut self, irq: u32) {
        if (irq as usize) < NVIC_MAX_IRQS {
            let w = (irq / 32) as usize;
            let bit = 1u32 << (irq % 32);
            self.ispr[w] &= !bit;
            self.iabr[w] |= bit;
        }
    }

    /// Deactivate `irq` on exception return.
    pub fn deactivate(&mut self, irq: u32) {
        if (irq as usize) < NVIC_MAX_IRQS {
            let w = (irq / 32) as usize;
            self.iabr[w] &= !(1u32 << (irq % 32));
        }
    }

    fn access_mask(&self, word_idx: usize, is_secure: bool) -> u32 {
        let valid_mask = if word_idx == 7 { 0x0000_ffff } else { u32::MAX };
        if is_secure {
            valid_mask
        } else {
            self.itns[word_idx] & valid_mask
        }
    }
}

impl Peripheral for Nvic {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }

    fn size(&self) -> u64 {
        NVIC_SIZE
    }

    fn read(&mut self, offset: u64, txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let is_sec = matches!(txn.security, SecurityState::Secure | SecurityState::Root);
        let val: u32 = match offset {
            o if (0x000..0x020).contains(&o) => {
                let w = (o / 4) as usize;
                self.iser[w] & self.access_mask(w, is_sec)
            }
            o if (0x080..0x0a0).contains(&o) => {
                let w = ((o - 0x080) / 4) as usize;
                self.iser[w] & self.access_mask(w, is_sec)
            }
            o if (0x100..0x120).contains(&o) => {
                let w = ((o - 0x100) / 4) as usize;
                self.ispr[w] & self.access_mask(w, is_sec)
            }
            o if (0x180..0x1a0).contains(&o) => {
                let w = ((o - 0x180) / 4) as usize;
                self.ispr[w] & self.access_mask(w, is_sec)
            }
            o if (0x200..0x220).contains(&o) => {
                let w = ((o - 0x200) / 4) as usize;
                self.iabr[w] & self.access_mask(w, is_sec)
            }
            o if (0x280..0x2a0).contains(&o) => {
                if is_sec {
                    self.itns[((o - 0x280) / 4) as usize]
                } else {
                    0 // RAZ from Non-Secure
                }
            }
            o if (0x300..0x3f0).contains(&o) => {
                let base = (o - 0x300) as usize;
                let mut raw = [0u8; 4];
                for (i, slot) in raw.iter_mut().enumerate() {
                    let irq = base + i;
                    if irq < NVIC_MAX_IRQS && (is_sec || self.is_non_secure(irq as u32)) {
                        *slot = self.ipr[irq];
                    }
                }
                u32::from_le_bytes(raw)
            }
            _ => 0,
        };
        let raw = val.to_le_bytes();
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = raw.get(i).copied().unwrap_or(0);
        }
        Ok(())
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let is_sec = matches!(txn.security, SecurityState::Secure | SecurityState::Root);
        let mut raw = [0u8; 4];
        for (i, &b) in data.iter().take(4).enumerate() {
            raw[i] = b;
        }
        let val = u32::from_le_bytes(raw);
        match offset {
            o if (0x000..0x020).contains(&o) => {
                let w = (o / 4) as usize;
                self.iser[w] |= val & self.access_mask(w, is_sec);
            }
            o if (0x080..0x0a0).contains(&o) => {
                let w = ((o - 0x080) / 4) as usize;
                self.iser[w] &= !(val & self.access_mask(w, is_sec));
            }
            o if (0x100..0x120).contains(&o) => {
                let w = ((o - 0x100) / 4) as usize;
                self.ispr[w] |= val & self.access_mask(w, is_sec);
            }
            o if (0x180..0x1a0).contains(&o) => {
                let w = ((o - 0x180) / 4) as usize;
                self.ispr[w] &= !(val & self.access_mask(w, is_sec));
            }
            o if (0x280..0x2a0).contains(&o) => {
                if is_sec {
                    let w = ((o - 0x280) / 4) as usize;
                    let valid = if w == 7 { 0x0000_ffff } else { u32::MAX };
                    self.itns[w] = val & valid;
                }
            }
            o if (0x300..0x3f0).contains(&o) => {
                let base = (o - 0x300) as usize;
                let count = data.len().clamp(1, 4);
                for (i, &b) in raw.iter().take(count).enumerate() {
                    let irq = base + i;
                    if irq < NVIC_MAX_IRQS && (is_sec || self.is_non_secure(irq as u32)) {
                        self.ipr[irq] = b;
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn pending_irq(&self) -> Option<u32> {
        self.highest_pending(None).map(|(irq, _)| irq)
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.iser = [0; WORDS];
        self.ispr = [0; WORDS];
        self.iabr = [0; WORDS];
        self.itns = [0; WORDS];
        self.ipr.fill(0);
        self.primask = false;
        self.basepri = 0;
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard::to_allocvec(self).map_err(|e| BusError::DeviceFault {
            component: self.name.clone(),
            msg: e.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let decoded: Self = postcard::from_bytes(data).map_err(|e| BusError::SnapshotCorrupt {
            component: self.name.clone(),
            msg: e.to_string(),
        })?;
        if decoded.ipr.len() != NVIC_MAX_IRQS {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: format!(
                    "invalid Nvic snapshot ipr length {} (expected {NVIC_MAX_IRQS})",
                    decoded.ipr.len()
                ),
            });
        }
        *self = decoded;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

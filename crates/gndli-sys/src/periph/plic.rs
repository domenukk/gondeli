//! Clean-room RISC-V Platform-Level Interrupt Controller (`SiFive PLIC 1.0`).
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, deterministic, and snapshot-safe.
//! Supports up to 96 interrupt sources (1..=95) and 2 contexts (context 0 = M-mode hart 0,
//! context 1 = S-mode hart 0).

#![forbid(unsafe_code)]

use core::any::Any;

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral};
use crate::trust::BusTxn;

/// Standard `riscv64_virt` PLIC MMIO base address.
pub const PLIC_BASE: u64 = 0x0c00_0000;

/// Standard `riscv64_virt` PLIC MMIO aperture size (`4 MiB`).
pub const PLIC_SIZE: u64 = 0x0040_0000;

/// Number of interrupt sources (including reserved source 0).
pub const PLIC_NUM_SOURCES: usize = 96;

/// Number of PLIC target contexts (0 = hart 0 M-mode, 1 = hart 0 S-mode).
pub const PLIC_NUM_CONTEXTS: usize = 2;

const PLIC_WORDS: usize = PLIC_NUM_SOURCES / 32;

/// Clean-room minimal RISC-V PLIC 1.0 peripheral.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiscvPlic {
    name: String,
    priority: Vec<u32>,
    pending: [u32; PLIC_WORDS],
    claimed: [u32; PLIC_WORDS],
    enable: [[u32; PLIC_WORDS]; PLIC_NUM_CONTEXTS],
    threshold: [u32; PLIC_NUM_CONTEXTS],
}

impl Default for RiscvPlic {
    fn default() -> Self {
        Self::new("plic")
    }
}

impl RiscvPlic {
    /// Construct a reset PLIC (all priorities 0, all interrupts disabled and unpending).
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            priority: vec![0u32; PLIC_NUM_SOURCES],
            pending: [0u32; PLIC_WORDS],
            claimed: [0u32; PLIC_WORDS],
            enable: [[0u32; PLIC_WORDS]; PLIC_NUM_CONTEXTS],
            threshold: [0u32; PLIC_NUM_CONTEXTS],
        }
    }

    /// Update the level-sensitive pending state of interrupt source `irq` (`1..96`).
    pub fn set_irq_level(&mut self, irq: u32, asserted: bool) {
        let idx = irq as usize;
        if idx == 0 || idx >= PLIC_NUM_SOURCES {
            return;
        }
        let word = idx / 32;
        let bit = 1u32 << (idx % 32);
        if asserted {
            self.pending[word] |= bit;
        } else {
            self.pending[word] &= !bit;
        }
    }

    /// Return the highest-priority pending, unclaimed, enabled IRQ above threshold for `ctx`.
    #[must_use]
    pub fn best_irq(&self, ctx: usize) -> Option<u32> {
        if ctx >= PLIC_NUM_CONTEXTS {
            return None;
        }
        let thr = self.threshold[ctx];
        let mut best_id = 0u32;
        let mut best_prio = thr;
        for id in 1..PLIC_NUM_SOURCES {
            let word = id / 32;
            let bit = 1u32 << (id % 32);
            if (self.pending[word] & bit) == 0 || (self.claimed[word] & bit) != 0 {
                continue;
            }
            if (self.enable[ctx][word] & bit) == 0 {
                continue;
            }
            let prio = self.priority[id];
            if prio > best_prio {
                best_prio = prio;
                best_id = id as u32;
            }
        }
        if best_id != 0 { Some(best_id) } else { None }
    }

    /// Return `true` if context `ctx` has an interrupt deliverable right now.
    #[must_use]
    pub fn is_context_pending(&self, ctx: usize) -> bool {
        self.best_irq(ctx).is_some()
    }

    fn claim(&mut self, ctx: usize) -> u32 {
        let Some(id) = self.best_irq(ctx) else {
            return 0;
        };
        let idx = id as usize;
        let word = idx / 32;
        let bit = 1u32 << (idx % 32);
        self.claimed[word] |= bit;
        self.pending[word] &= !bit;
        id
    }

    fn complete(&mut self, ctx: usize, id: u32) {
        let idx = id as usize;
        if ctx >= PLIC_NUM_CONTEXTS || idx == 0 || idx >= PLIC_NUM_SOURCES {
            return;
        }
        let word = idx / 32;
        let bit = 1u32 << (idx % 32);
        if (self.enable[ctx][word] & bit) != 0 {
            self.claimed[word] &= !bit;
        }
    }
}

impl Peripheral for RiscvPlic {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }

    fn size(&self) -> u64 {
        PLIC_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let val: u32 = if offset < 0x1000 {
            let id = (offset / 4) as usize;
            self.priority.get(id).copied().unwrap_or(0)
        } else if (0x1000..0x1080).contains(&offset) {
            let word = ((offset - 0x1000) / 4) as usize;
            self.pending.get(word).copied().unwrap_or(0)
        } else if (0x2000..0x1f_2000).contains(&offset) {
            let rel = offset - 0x2000;
            let ctx = (rel / 0x80) as usize;
            let word = ((rel % 0x80) / 4) as usize;
            self.enable
                .get(ctx)
                .and_then(|e| e.get(word))
                .copied()
                .unwrap_or(0)
        } else if offset >= 0x20_0000 {
            let rel = offset - 0x20_0000;
            let ctx = (rel / 0x1000) as usize;
            let reg = rel % 0x1000;
            match reg {
                0 => self.threshold.get(ctx).copied().unwrap_or(0),
                4 => self.claim(ctx),
                _ => 0,
            }
        } else {
            0
        };
        let raw = val.to_le_bytes();
        let n = buf.len().min(4);
        buf[..n].copy_from_slice(&raw[..n]);
        if n < buf.len() {
            buf[n..].fill(0);
        }
        Ok(())
    }

    fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let mut raw = [0u8; 4];
        let n = data.len().min(4);
        raw[..n].copy_from_slice(&data[..n]);
        let val = u32::from_le_bytes(raw);
        if (4..0x1000).contains(&offset) {
            let id = (offset / 4) as usize;
            if let Some(slot) = self.priority.get_mut(id) {
                *slot = val & 0x7;
            }
        } else if (0x2000..0x1f_2000).contains(&offset) {
            let rel = offset - 0x2000;
            let ctx = (rel / 0x80) as usize;
            let word = ((rel % 0x80) / 4) as usize;
            if let Some(slot) = self.enable.get_mut(ctx).and_then(|e| e.get_mut(word)) {
                *slot = if word == 0 { val & !1 } else { val };
            }
        } else if offset >= 0x20_0000 {
            let rel = offset - 0x20_0000;
            let ctx = (rel / 0x1000) as usize;
            let reg = rel % 0x1000;
            match reg {
                0 => {
                    if let Some(slot) = self.threshold.get_mut(ctx) {
                        *slot = val & 0x7;
                    }
                }
                4 => self.complete(ctx, val),
                _ => {}
            }
        }
        Ok(())
    }

    fn pending_irq(&self) -> Option<u32> {
        self.best_irq(1).or_else(|| self.best_irq(0))
    }

    fn reset(&mut self) -> Result<(), BusError> {
        let name = self.name.clone();
        *self = Self::new(name);
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard::to_allocvec(self).map_err(|e| BusError::SnapshotCorrupt {
            component: self.name.clone(),
            msg: e.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|e| BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: e.to_string(),
            })?;
        if !trailing.is_empty()
            || decoded.priority.len() != PLIC_NUM_SOURCES
            || decoded.priority[0] != 0
            || (decoded.pending[0] & 1) != 0
            || (decoded.claimed[0] & 1) != 0
        {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: "invalid PLIC snapshot".to_string(),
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

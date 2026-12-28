//! Clean-room ARM Generic Timer (MMIO frame) and RISC-V CLINT (`msip`/`mtime`/`mtimecmp`).

#![forbid(unsafe_code)]

use core::any::Any;

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral};
use crate::time::{SimTime, VirtualTimeDomain};
use crate::trust::BusTxn;

/// Default MMIO aperture size of [`ArmGenericTimer`] (`4 KiB`).
pub const TIMER_SIZE: u64 = 0x1000;

/// Default MMIO aperture size of [`RiscvClint`] (`64 KiB`).
pub const CLINT_SIZE: u64 = 0x1_0000;

const CTL_ENABLE: u32 = 1 << 0;
const CTL_IMASK: u32 = 1 << 1;
const CTL_ISTATUS: u32 = 1 << 2;

/// ARM Generic Timer virtual-timer MMIO frame (`CNTVCT`/`CNTV_CVAL`/`CNTV_TVAL`/`CNTV_CTL`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArmGenericTimer {
    name: String,
    freq_hz: u64,
    irq_id: u32,
    cntvct: u64,
    cntv_cval: u64,
    cntv_ctl: u32,
}

impl Default for ArmGenericTimer {
    fn default() -> Self {
        Self::new("arm-generic-timer", 62_500_000, 27)
    }
}

impl ArmGenericTimer {
    /// Create a new timer running at `freq_hz` raising `irq_id` (default PPI 27).
    #[must_use]
    pub fn new(name: impl Into<String>, freq_hz: u64, irq_id: u32) -> Self {
        Self {
            name: name.into(),
            freq_hz: freq_hz.max(1),
            irq_id,
            cntvct: 0,
            cntv_cval: u64::MAX,
            cntv_ctl: 0,
        }
    }

    /// Return the current virtual counter value `CNTVCT`.
    #[must_use]
    pub const fn cntvct(&self) -> u64 {
        self.cntvct
    }

    /// Return the comparator value `CNTV_CVAL`.
    #[must_use]
    pub const fn cntv_cval(&self) -> u64 {
        self.cntv_cval
    }

    /// Return the signed 32-bit countdown value `CNTV_TVAL = (CVAL - CNTVCT) as i32`.
    #[must_use]
    pub const fn cntv_tval(&self) -> i32 {
        self.cntv_cval.wrapping_sub(self.cntvct) as i32
    }

    /// Program `CNTV_CVAL` relative to `CNTVCT` via signed 32-bit `tval`.
    pub fn set_tval(&mut self, tval: i32) {
        self.cntv_cval = self.cntvct.wrapping_add(i64::from(tval) as u64);
    }

    /// Return `CNTV_CTL` with live `ISTATUS` bit reflected.
    #[must_use]
    pub const fn cntv_ctl(&self) -> u32 {
        let mut ctl = self.cntv_ctl & (CTL_ENABLE | CTL_IMASK);
        if (ctl & CTL_ENABLE) != 0 && self.cntvct >= self.cntv_cval {
            ctl |= CTL_ISTATUS;
        }
        ctl
    }

    /// Return `true` when the timer IRQ is currently asserted (`ENABLE && !IMASK && ISTATUS`).
    #[must_use]
    pub const fn is_irq_asserted(&self) -> bool {
        let ctl = self.cntv_ctl();
        (ctl & CTL_ENABLE) != 0 && (ctl & CTL_IMASK) == 0 && (ctl & CTL_ISTATUS) != 0
    }
}

impl Peripheral for ArmGenericTimer {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }

    fn size(&self) -> u64 {
        TIMER_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let val: u64 = match offset {
            0x00 => self.cntvct,
            0x04 => self.cntvct >> 32,
            0x08 => self.cntv_cval,
            0x0c => self.cntv_cval >> 32,
            0x10 => u64::from(self.cntv_tval() as u32),
            0x14 => u64::from(self.cntv_ctl()),
            _ => 0,
        };
        write_le_u64(val, buf);
        Ok(())
    }

    fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let val = read_le_u64(data);
        match (offset, data.len()) {
            (0x08, 8..) => self.cntv_cval = val,
            (0x08, _) => {
                self.cntv_cval = (self.cntv_cval & 0xffff_ffff_0000_0000) | (val & 0xffff_ffff)
            }
            (0x0c, _) => {
                self.cntv_cval =
                    (self.cntv_cval & 0x0000_0000_ffff_ffff) | ((val & 0xffff_ffff) << 32)
            }
            (0x10, _) => self.set_tval(val as i32),
            (0x14, _) => self.cntv_ctl = (val as u32) & (CTL_ENABLE | CTL_IMASK),
            _ => {}
        }
        Ok(())
    }

    fn tick(&mut self, now: SimTime) -> Result<(), BusError> {
        self.cntvct = VirtualTimeDomain::ps_to_cycles(now.as_ps(), self.freq_hz);
        Ok(())
    }

    fn pending_irq(&self) -> Option<u32> {
        if self.is_irq_asserted() {
            Some(self.irq_id)
        } else {
            None
        }
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.cntvct = 0;
        self.cntv_cval = u64::MAX;
        self.cntv_ctl = 0;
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
        if decoded.freq_hz == 0 {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: "timer freq_hz must be >= 1".to_string(),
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

/// RISC-V Core-Local Interruptor (`msip`, `mtimecmp`, `mtime`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiscvClint {
    name: String,
    freq_hz: u64,
    msip: Vec<u32>,
    mtimecmp: Vec<u64>,
    mtime: u64,
}

impl Default for RiscvClint {
    fn default() -> Self {
        Self::new("riscv-clint", 10_000_000, 1)
    }
}

impl RiscvClint {
    /// Create a CLINT supporting `num_harts` (clamped to `1..=64`) at `freq_hz`.
    #[must_use]
    pub fn new(name: impl Into<String>, freq_hz: u64, num_harts: usize) -> Self {
        let harts = num_harts.clamp(1, 64);
        Self {
            name: name.into(),
            freq_hz: freq_hz.max(1),
            msip: vec![0; harts],
            mtimecmp: vec![u64::MAX; harts],
            mtime: 0,
        }
    }

    /// Return current `mtime`.
    #[must_use]
    pub const fn mtime(&self) -> u64 {
        self.mtime
    }

    /// Return `mtimecmp[hart]`.
    #[must_use]
    pub fn mtimecmp(&self, hart: usize) -> u64 {
        self.mtimecmp.get(hart).copied().unwrap_or(u64::MAX)
    }

    /// Return `true` if `hart`'s machine software interrupt (`MSIP`) is asserted.
    #[must_use]
    pub fn msip_pending(&self, hart: usize) -> bool {
        self.msip.get(hart).is_some_and(|&v| (v & 1) != 0)
    }

    /// Return `true` if `hart`'s machine timer interrupt (`MTIP`) is asserted.
    #[must_use]
    pub fn mtip_pending(&self, hart: usize) -> bool {
        self.mtimecmp
            .get(hart)
            .is_some_and(|&cmp| self.mtime >= cmp)
    }
}

impl Peripheral for RiscvClint {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }

    fn size(&self) -> u64 {
        CLINT_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let val: u64 = if offset < 0x4000 {
            let hart = (offset / 4) as usize;
            u64::from(self.msip.get(hart).copied().unwrap_or(0))
        } else if (0x4000..0xbff8).contains(&offset) {
            let rel = offset - 0x4000;
            let hart = (rel / 8) as usize;
            let cmp = self.mtimecmp.get(hart).copied().unwrap_or(u64::MAX);
            if rel % 8 == 4 { cmp >> 32 } else { cmp }
        } else if offset == 0xbff8 {
            self.mtime
        } else if offset == 0xbffc {
            self.mtime >> 32
        } else {
            0
        };
        write_le_u64(val, buf);
        Ok(())
    }

    fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let val = read_le_u64(data);
        if offset < 0x4000 {
            let hart = (offset / 4) as usize;
            if let Some(slot) = self.msip.get_mut(hart) {
                *slot = (val as u32) & 1;
            }
        } else if (0x4000..0xbff8).contains(&offset) {
            let rel = offset - 0x4000;
            let hart = (rel / 8) as usize;
            if let Some(slot) = self.mtimecmp.get_mut(hart) {
                if rel.is_multiple_of(8) && data.len() >= 8 {
                    *slot = val;
                } else if rel.is_multiple_of(8) {
                    *slot = (*slot & 0xffff_ffff_0000_0000) | (val & 0xffff_ffff);
                } else if rel % 8 == 4 {
                    *slot = (*slot & 0x0000_0000_ffff_ffff) | ((val & 0xffff_ffff) << 32);
                }
            }
        } else if offset == 0xbff8 && data.len() >= 8 {
            self.mtime = val;
        }
        Ok(())
    }

    fn tick(&mut self, now: SimTime) -> Result<(), BusError> {
        self.mtime = VirtualTimeDomain::ps_to_cycles(now.as_ps(), self.freq_hz);
        Ok(())
    }

    fn pending_irq(&self) -> Option<u32> {
        self.pending_irqs().into_iter().next()
    }

    fn pending_irqs(&self) -> Vec<u32> {
        let mut irqs = Vec::new();
        if self.msip_pending(0) {
            irqs.push(3); // RISC-V machine software interrupt
        }
        if self.mtip_pending(0) {
            irqs.push(7); // RISC-V machine timer interrupt
        }
        irqs
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.msip.fill(0);
        self.mtimecmp.fill(u64::MAX);
        self.mtime = 0;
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
        if decoded.freq_hz == 0 {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: "CLINT freq_hz must be >= 1".to_string(),
            });
        }
        if decoded.msip.is_empty()
            || decoded.msip.len() > 64
            || decoded.msip.len() != decoded.mtimecmp.len()
        {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: format!(
                    "invalid CLINT hart table lengths (msip={}, mtimecmp={})",
                    decoded.msip.len(),
                    decoded.mtimecmp.len()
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

fn read_le_u64(data: &[u8]) -> u64 {
    let mut raw = [0u8; 8];
    for (i, &b) in data.iter().take(8).enumerate() {
        raw[i] = b;
    }
    u64::from_le_bytes(raw)
}

fn write_le_u64(val: u64, buf: &mut [u8]) {
    let raw = val.to_le_bytes();
    for (i, slot) in buf.iter_mut().enumerate() {
        *slot = raw.get(i).copied().unwrap_or(0);
    }
}

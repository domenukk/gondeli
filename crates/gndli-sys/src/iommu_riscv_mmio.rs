// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Peripheral` MMIO interface and snapshot validation for [`crate::iommu_riscv::RiscvIommu`].

#![forbid(unsafe_code)]

use core::any::Any;

use gndli_sleigh::ExecutionFidelity;

use crate::bus::{BusError, Peripheral};
use crate::iommu_riscv::{
    DDTP_RESERVED_MASK, MAX_RISCV_IOMMU_CAP, PAGE_1G, PAGE_2M, PAGE_4K, PAGE_512G,
    RISCV_IOMMU_CAPS, RISCV_IOMMU_MMIO_SIZE, RiscvDdtMode, RiscvIommu,
};
use crate::iommu_riscv_walk::{GSCID_MASK, PSCID_MASK};
use crate::trust::BusTxn;

impl Peripheral for RiscvIommu {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }

    fn size(&self) -> u64 {
        RISCV_IOMMU_MMIO_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let val: u64 = match offset {
            0x0000 => RISCV_IOMMU_CAPS,
            0x0004 => RISCV_IOMMU_CAPS >> 32,
            0x0008 => u64::from(self.fctl),
            0x0010 => self.ddtp,
            0x0014 => self.ddtp >> 32,
            0x0040 => u64::from(self.ipsr),
            0x0048 => self.icvec,
            0x004c => self.icvec >> 32,
            _ => 0,
        };
        let raw = val.to_le_bytes();
        let n = buf.len().min(8);
        buf[..n].copy_from_slice(&raw[..n]);
        if n < buf.len() {
            buf[n..].fill(0);
        }
        Ok(())
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let is_maint = offset == 0x0040;
        self.mmio_gate
            .check_write(txn, txn.addr, is_maint, &self.name)?;
        let mut raw = [0u8; 8];
        let n = data.len().min(8);
        raw[..n].copy_from_slice(&data[..n]);
        let val = u64::from_le_bytes(raw);
        let is_lo32 = data.len() == 4;
        match offset {
            0x0008 => self.fctl = val as u32,
            0x0010 => {
                let next = if is_lo32 {
                    (self.ddtp & 0xffff_ffff_0000_0000) | (val & 0xffff_ffff)
                } else {
                    val
                };
                self.set_ddtp(next);
            }
            0x0014 => {
                let next = (self.ddtp & 0xffff_ffff) | ((val & 0xffff_ffff) << 32);
                self.set_ddtp(next);
            }
            0x0040 => self.ipsr &= !(val as u32), // RW1C
            0x0048 => {
                self.icvec = if is_lo32 {
                    (self.icvec & 0xffff_ffff_0000_0000) | (val & 0xffff_ffff)
                } else {
                    val
                };
            }
            0x004c => {
                self.icvec = (self.icvec & 0xffff_ffff) | ((val & 0xffff_ffff) << 32);
            }
            _ => {}
        }
        Ok(())
    }

    fn pending_irq(&self) -> Option<u32> {
        if (self.ipsr & (1 << 1)) != 0 {
            Some(((self.icvec >> 4) & 0xf) as u32)
        } else {
            None
        }
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.ddtp = 0;
        self.fctl = 0;
        self.ipsr = 0;
        self.icvec = 0;
        self.iotlb.clear();
        self.ddtc.clear();
        self.faults.clear();
        self.access_seq = 0;
        self.fault_seq = 0;
        self.fault_count = 0;
        self.iotlb_hits = 0;
        self.iotlb_misses = 0;
        self.ddtc_hits = 0;
        self.ddtc_misses = 0;
        self.invalidation_count = 0;
        self.mmio_gate = crate::iommu_walk::IommuMmioGate::default();
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard::to_allocvec(self).map_err(|err| BusError::SnapshotCorrupt {
            component: self.name.clone(),
            msg: err.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|err| BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: err.to_string(),
            })?;
        if !trailing.is_empty() {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: "trailing bytes in RiscvIommu snapshot".to_string(),
            });
        }
        let bad_cap = |c: usize| c == 0 || c > MAX_RISCV_IOMMU_CAP;
        if bad_cap(decoded.iotlb_cap) || bad_cap(decoded.ddtc_cap) || bad_cap(decoded.fault_cap) {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: "invalid RiscvIommu snapshot capacity".to_string(),
            });
        }
        if decoded.iotlb.len() > decoded.iotlb_cap
            || decoded.ddtc.len() > decoded.ddtc_cap
            || decoded.faults.len() > decoded.fault_cap
        {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: "RiscvIommu snapshot exceeds declared capacity".to_string(),
            });
        }
        if RiscvDdtMode::from_ddtp(decoded.ddtp).is_none()
            || (decoded.ddtp & DDTP_RESERVED_MASK) != 0
        {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: "invalid RiscvIommu ddtp in snapshot".to_string(),
            });
        }
        for (&dev_id, entry) in &decoded.ddtc {
            if dev_id > 0xff_ffff {
                return Err(BusError::SnapshotCorrupt {
                    component: self.name.clone(),
                    msg: format!("invalid RiscvIommu DDTC device_id {dev_id:#x}"),
                });
            }
            if !entry.dc.is_valid() {
                return Err(BusError::SnapshotCorrupt {
                    component: self.name.clone(),
                    msg: format!("invalid (V=0) RiscvIommu DDTC entry for {dev_id:#x}"),
                });
            }
            if let Err(msg) = entry.dc.validate() {
                return Err(BusError::SnapshotCorrupt {
                    component: self.name.clone(),
                    msg: format!("misconfigured RiscvIommu DDTC entry for {dev_id:#x}: {msg}"),
                });
            }
        }
        for (key, entry) in &decoded.iotlb {
            if key.device_id > 0xff_ffff {
                return Err(BusError::SnapshotCorrupt {
                    component: self.name.clone(),
                    msg: format!("invalid RiscvIommu IOTLB device_id {:#x}", key.device_id),
                });
            }
            if !matches!(entry.page_size, PAGE_4K | PAGE_2M | PAGE_1G | PAGE_512G) {
                return Err(BusError::SnapshotCorrupt {
                    component: self.name.clone(),
                    msg: format!("invalid RiscvIommu IOTLB page_size {:#x}", entry.page_size),
                });
            }
            let align_mask = entry.page_size - 1;
            if (entry.iova_base & align_mask) != 0 || (entry.pa_base & align_mask) != 0 {
                return Err(BusError::SnapshotCorrupt {
                    component: self.name.clone(),
                    msg: format!(
                        "misaligned RiscvIommu IOTLB entry (iova={:#x}, pa={:#x}, size={:#x})",
                        entry.iova_base, entry.pa_base, entry.page_size
                    ),
                });
            }
            if key.vpn != (entry.iova_base >> 12) {
                return Err(BusError::SnapshotCorrupt {
                    component: self.name.clone(),
                    msg: format!(
                        "inconsistent RiscvIommu IOTLB key vpn {:#x} vs iova_base {:#x}",
                        key.vpn, entry.iova_base
                    ),
                });
            }
            if !entry.has_sstage && !entry.has_gstage {
                return Err(BusError::SnapshotCorrupt {
                    component: self.name.clone(),
                    msg: "RiscvIommu IOTLB entry has neither S-stage nor G-stage set".to_string(),
                });
            }
            if (!entry.has_gstage && entry.gscid != 0)
                || (u64::from(entry.gscid) & !GSCID_MASK) != 0
                || (u64::from(entry.pscid) & !PSCID_MASK) != 0
            {
                return Err(BusError::SnapshotCorrupt {
                    component: self.name.clone(),
                    msg: "RiscvIommu IOTLB entry has invalid gscid/pscid".to_string(),
                });
            }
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

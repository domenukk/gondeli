//! Additional clean-room IOMMU models: [`DartIommu`] and [`VtdIommu`].
//!
//! Each model reuses the existing deterministic MMU translator (`X86Paging`) or a
//! compact stream-scoped page map, enforces fail-closed behavior for unconfigured streams,
//! implements [`Peripheral`] + `postcard` snapshot/restore, and stays strictly `wasm32`-clean.

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral};
use crate::iommu_walk::IommuMmioGate;
use crate::mmu::{AddressTranslator, PhysMem, TranslateRequest, TranslationFaultKind, X86Paging};
use crate::trust::{AccessKind, BusTxn, SecurityState};

/// Default MMIO aperture size for [`DartIommu`] and [`VtdIommu`] (`4 KiB`).
pub const EXT_IOMMU_MMIO_SIZE: u64 = 0x1000;

/// Clean-room DART-style stream-isolated IOMMU (per-SID TCR + direct/page-table translation).
///
/// `TCR` bits: `bit 7 = translate`, `bit 8 = bypass`, `bit 9 = 3-level walk` (default 2-level).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DartIommu {
    name: String,
    page_shift: u8,
    /// Per-stream translation control (`bit 7 = translate`, `bit 8 = bypass`, `bit 9 = 3-level`).
    tcr: BTreeMap<u8, u32>,
    /// Per-stream translation table base address registers.
    ttbr: BTreeMap<u8, u64>,
    /// Per-`(sid, slot)` 4-slot TTBR entries (`bit 63 = valid`, 4 KiB-aligned base in `[47:12]`).
    #[serde(default)]
    ttbr_slots: BTreeMap<(u8, u8), u64>,
    /// Direct software-programmed mapping `(sid, iova_page) -> (pa_page, writable)`.
    mappings: BTreeMap<(u8, u64), (u64, bool)>,
    #[serde(default)]
    mmio_gate: IommuMmioGate,
    #[serde(default)]
    error_status: u32,
    #[serde(default)]
    error_addr: u64,
    tlb_invalidations: u64,
    fault_count: u64,
}

const DART_TTBR_VALID: u64 = 1 << 63;
const DART_ERR_DISABLED: u32 = 1 << 0;
const DART_ERR_UNMAPPED: u32 = 1 << 1;
const DART_ERR_PERM: u32 = 1 << 2;
const DART_ERR_EXT: u32 = 1 << 3;

impl DartIommu {
    /// Construct a fail-closed DART IOMMU with 16 KiB (`page_shift = 14`) or 4 KiB (`12`) pages.
    #[must_use]
    pub fn new(name: impl Into<String>, page_shift: u8) -> Self {
        Self {
            name: name.into(),
            page_shift: if page_shift == 14 { 14 } else { 12 },
            tcr: BTreeMap::new(),
            ttbr: BTreeMap::new(),
            ttbr_slots: BTreeMap::new(),
            mappings: BTreeMap::new(),
            mmio_gate: IommuMmioGate::default(),
            error_status: 0,
            error_addr: 0,
            tlb_invalidations: 0,
            fault_count: 0,
        }
    }

    /// Configure the MMIO write-privilege gate.
    pub fn set_mmio_gate(&mut self, gate: IommuMmioGate) {
        self.mmio_gate = gate;
    }

    /// Return the active MMIO write-privilege gate.
    #[must_use]
    pub const fn mmio_gate(&self) -> IommuMmioGate {
        self.mmio_gate
    }

    /// Return the latched `DART_ERROR_STATUS` bitmap (`0x0040`, RW1C).
    #[must_use]
    pub const fn error_status(&self) -> u32 {
        self.error_status
    }

    /// Return the faulting IOVA captured in `DART_ERROR_ADDR` (`0x0050`/`0x0054`).
    #[must_use]
    pub const fn error_addr(&self) -> u64 {
        self.error_addr
    }

    /// Program raw 64-bit TTBR `slot` (`0..=3`) for stream `sid` (`bit 63 = valid`).
    pub fn set_ttbr_slot(&mut self, sid: u8, slot: u8, val: u64) {
        if val == 0 {
            let _prev = self.ttbr_slots.remove(&(sid, slot));
        } else {
            let _prev = self.ttbr_slots.insert((sid, slot), val);
        }
    }

    /// Enable bypass (`bypass = true`) or translation (`bypass = false`) for stream `sid`.
    pub fn configure_stream(&mut self, sid: u8, translate: bool, bypass: bool, ttbr: u64) {
        let mut val = 0u32;
        if translate {
            val |= 1 << 7;
        }
        if bypass {
            val |= 1 << 8;
        }
        let _p1 = self.tcr.insert(sid, val);
        let _p2 = self.ttbr.insert(sid, ttbr);
    }

    /// Map one IOVA page to a physical page for stream `sid`.
    pub fn map_page(&mut self, sid: u8, iova: u64, paddr: u64, writable: bool) {
        let mask = !((1u64 << self.page_shift) - 1);
        let _prev = self
            .mappings
            .insert((sid, iova & mask), (paddr & mask, writable));
    }

    /// Translate `(sid, iova, is_write)` to a physical address (fail-closed if unconfigured).
    pub fn translate(&mut self, sid: u8, iova: u64, is_write: bool) -> Result<u64, String> {
        let ctrl = self.tcr.get(&sid).copied().unwrap_or(0);
        if (ctrl & (1 << 8)) != 0 {
            return Ok(iova);
        }
        if (ctrl & (1 << 7)) == 0 {
            return Err(self.record_fault(
                DART_ERR_DISABLED,
                iova,
                format!("DART stream {sid} disabled"),
            ));
        }
        let mask = !((1u64 << self.page_shift) - 1);
        let off = iova & !mask;
        match self.mappings.get(&(sid, iova & mask)) {
            Some(&(pa_base, writable)) if !is_write || writable => Ok(pa_base | off),
            Some(_) => Err(self.record_fault(
                DART_ERR_PERM,
                iova,
                format!("DART write fault on stream {sid} at {iova:#x}"),
            )),
            None => Err(self.record_fault(
                DART_ERR_UNMAPPED,
                iova,
                format!("DART unmapped IOVA {iova:#x} on stream {sid}"),
            )),
        }
    }

    /// Translate `(sid, iova, is_write)`, consulting direct mappings first and falling back to a
    /// 2- or 3-level guest-RAM page-table walk rooted at the stream's `TTBR` / `TTBR` slot.
    pub fn translate_with_mem(
        &mut self,
        sid: u8,
        iova: u64,
        is_write: bool,
        mem: &mut dyn PhysMem,
    ) -> Result<u64, String> {
        let ctrl = self.tcr.get(&sid).copied().unwrap_or(0);
        if (ctrl & (1 << 8)) != 0 {
            return Ok(iova);
        }
        if (ctrl & (1 << 7)) == 0 {
            return Err(self.record_fault(
                DART_ERR_DISABLED,
                iova,
                format!("DART stream {sid} disabled"),
            ));
        }
        let page_shift = u32::from(self.page_shift);
        let mask = !((1u64 << page_shift) - 1);
        if let Some(&(pa_base, writable)) = self.mappings.get(&(sid, iova & mask)) {
            if !is_write || writable {
                return Ok(pa_base | (iova & !mask));
            }
            return Err(self.record_fault(
                DART_ERR_PERM,
                iova,
                format!("DART write fault on stream {sid} at {iova:#x}"),
            ));
        }
        let levels: u32 = if (ctrl & (1 << 9)) != 0 { 3 } else { 2 };
        let stride = page_shift - 3;
        let slot_shift = page_shift + levels * stride;
        let max_bits = slot_shift.saturating_add(2);
        if max_bits < 64 && (iova >> max_bits) != 0 {
            return Err(self.record_fault(
                DART_ERR_UNMAPPED,
                iova,
                format!(
                    "DART IOVA {iova:#x} exceeds {max_bits}-bit addressable width on stream {sid}"
                ),
            ));
        }
        let slot = if slot_shift < 64 {
            ((iova >> slot_shift) & 0x3) as u8
        } else {
            0
        };
        let root_pa = self.resolve_ttbr_root(sid, slot).ok_or_else(|| {
            self.record_fault(
                DART_ERR_UNMAPPED,
                iova,
                format!("DART unmapped IOVA {iova:#x} on stream {sid}"),
            )
        })?;
        let mut table_pa = root_pa;
        let table_mask = 0x0000_ffff_ffff_ffffu64 & mask;
        for lvl in 0..levels {
            let shift = page_shift + (levels - 1 - lvl) * stride;
            let idx = (iova >> shift) & ((1u64 << stride) - 1);
            let entry_pa = table_pa.checked_add(idx * 8).ok_or_else(|| {
                self.record_fault(DART_ERR_EXT, iova, "DART page-table address overflow")
            })?;
            let desc = match mem.read_u64_le(entry_pa) {
                Ok(v) => v,
                Err(err) => return Err(self.record_fault(DART_ERR_EXT, iova, err)),
            };
            let kind = desc & 0b11;
            if (kind & 1) == 0 {
                return Err(self.record_fault(
                    DART_ERR_UNMAPPED,
                    iova,
                    format!("DART invalid PTE at level {lvl} for stream {sid} iova {iova:#x}"),
                ));
            }
            let is_last = lvl + 1 == levels;
            if kind == 0b01 || is_last {
                if is_write && (desc & (1 << 7)) != 0 {
                    return Err(self.record_fault(
                        DART_ERR_PERM,
                        iova,
                        format!("DART write fault on stream {sid} at {iova:#x}"),
                    ));
                }
                let leaf_mask = 0x0000_ffff_ffff_ffffu64 & !((1u64 << shift) - 1);
                return Ok((desc & leaf_mask) | (iova & ((1u64 << shift) - 1)));
            }
            table_pa = desc & table_mask;
        }
        Err(self.record_fault(
            DART_ERR_UNMAPPED,
            iova,
            format!("DART unmapped IOVA {iova:#x} on stream {sid}"),
        ))
    }

    fn resolve_ttbr_root(&self, sid: u8, slot: u8) -> Option<u64> {
        if let Some(&raw) = self.ttbr_slots.get(&(sid, slot)) {
            if (raw & DART_TTBR_VALID) != 0 {
                let base = raw & 0x0000_ffff_ffff_f000;
                if base != 0 {
                    return Some(base);
                }
            }
            return None;
        }
        if slot == 0
            && let Some(&raw) = self.ttbr.get(&sid)
            && raw != 0
            && ((raw & DART_TTBR_VALID) != 0 || (raw & !0x0000_ffff_ffff_f000) == 0)
        {
            let base = raw & 0x0000_ffff_ffff_f000;
            if base != 0 {
                return Some(base);
            }
        }
        None
    }

    fn record_fault(&mut self, status_bit: u32, iova: u64, msg: impl Into<String>) -> String {
        self.fault_count = self.fault_count.saturating_add(1);
        self.error_status |= status_bit;
        self.error_addr = iova;
        msg.into()
    }

    /// Return total TLB invalidation writes observed.
    #[must_use]
    pub const fn tlb_invalidations(&self) -> u64 {
        self.tlb_invalidations
    }

    /// Return total translation faults recorded.
    #[must_use]
    pub const fn fault_count(&self) -> u64 {
        self.fault_count
    }

    /// Perform an atomic, DART-translated DMA read from `mem` into `buf` (two-pass check).
    pub fn dma_read(
        &mut self,
        sid: u8,
        iova: u64,
        mem: &mut dyn PhysMem,
        buf: &mut [u8],
    ) -> Result<(), String> {
        let chunks = self.resolve_dma_chunks(sid, iova, buf.len(), false, mem)?;
        let mut off = 0usize;
        for chunk in chunks {
            mem.read_phys(chunk.paddr, &mut buf[off..off + chunk.len])?;
            off += chunk.len;
        }
        Ok(())
    }

    /// Perform an atomic, DART-translated DMA write from `data` into `mem` (no partial writes on
    /// multi-page translation faults).
    pub fn dma_write(
        &mut self,
        sid: u8,
        iova: u64,
        mem: &mut dyn PhysMem,
        data: &[u8],
    ) -> Result<(), String> {
        let chunks = self.resolve_dma_chunks(sid, iova, data.len(), true, mem)?;
        let mut off = 0usize;
        for chunk in chunks {
            mem.write_phys(chunk.paddr, &data[off..off + chunk.len])?;
            off += chunk.len;
        }
        Ok(())
    }

    fn resolve_dma_chunks(
        &mut self,
        sid: u8,
        iova: u64,
        total_len: usize,
        is_write: bool,
        mem: &mut dyn PhysMem,
    ) -> Result<Vec<DartDmaChunk>, String> {
        let page_size = 1u64 << self.page_shift;
        let mut out = Vec::new();
        let mut done = 0usize;
        while done < total_len {
            let cur = iova
                .checked_add(done as u64)
                .ok_or_else(|| format!("DART IOVA overflow at {iova:#x}+{done}"))?;
            let pa = self.translate_with_mem(sid, cur, is_write, mem)?;
            let rem = total_len - done;
            let page_rem = (page_size - (cur & (page_size - 1))) as usize;
            let take = rem.min(page_rem);
            out.push(DartDmaChunk {
                paddr: pa,
                len: take,
            });
            done += take;
        }
        Ok(out)
    }
}

struct DartDmaChunk {
    paddr: u64,
    len: usize,
}

impl Peripheral for DartIommu {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }

    fn size(&self) -> u64 {
        EXT_IOMMU_MMIO_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let val: u32 = match offset {
            0x0000 => 0x0001_0000 | u32::from(self.page_shift),
            0x0020 => self.tlb_invalidations as u32,
            0x0040 => self.error_status,
            0x0050 => self.error_addr as u32,
            0x0054 => (self.error_addr >> 32) as u32,
            0x0100..=0x01fc => {
                let sid = ((offset - 0x0100) / 4) as u8;
                self.tcr.get(&sid).copied().unwrap_or(0)
            }
            0x0200..=0x05fc => {
                let rel = offset - 0x0200;
                let sid = (rel / 16) as u8;
                let slot = ((rel % 16) / 4) as u8;
                let raw = self.ttbr_slots.get(&(sid, slot)).copied().unwrap_or(0);
                if (raw & DART_TTBR_VALID) != 0 {
                    (1u32 << 31) | (((raw >> 12) & 0x7fff_ffff) as u32)
                } else {
                    0
                }
            }
            _ => 0,
        };
        write_u32(val, buf);
        Ok(())
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let is_maint = matches!(offset, 0x0020 | 0x0040);
        self.mmio_gate
            .check_write(txn, txn.addr, is_maint, &self.name)?;
        let val = read_u32(data);
        match offset {
            0x0020 => self.tlb_invalidations = self.tlb_invalidations.saturating_add(1),
            0x0040 => self.error_status &= !val,
            0x0100..=0x01fc => {
                let sid = ((offset - 0x0100) / 4) as u8;
                let _prev = self.tcr.insert(sid, val);
            }
            0x0200..=0x05fc => {
                let rel = offset - 0x0200;
                let sid = (rel / 16) as u8;
                let slot = ((rel % 16) / 4) as u8;
                if (val & (1 << 31)) != 0 {
                    let encoded = DART_TTBR_VALID | (u64::from(val & 0x7fff_ffff) << 12);
                    let _prev = self.ttbr_slots.insert((sid, slot), encoded);
                } else {
                    let _prev = self.ttbr_slots.remove(&(sid, slot));
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.tcr.clear();
        self.ttbr.clear();
        self.ttbr_slots.clear();
        self.mappings.clear();
        self.mmio_gate = IommuMmioGate::default();
        self.error_status = 0;
        self.error_addr = 0;
        self.tlb_invalidations = 0;
        self.fault_count = 0;
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard_save(&self.name, self)
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let decoded: Self = postcard_load(&self.name, data)?;
        if decoded.page_shift != 12 && decoded.page_shift != 14 {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: format!("invalid DART page_shift {}", decoded.page_shift),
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

/// Clean-room Intel VT-d DMA remapping unit (`VER`, `CAP`, `GCMD`/`GSTS`, `RTADDR`,
/// per-BDF [`X86Paging`] contexts).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VtdIommu {
    name: String,
    gsts: u32,
    rtaddr: u64,
    domains: BTreeMap<u16, X86Paging>,
    #[serde(default)]
    mmio_gate: IommuMmioGate,
    fault_count: u64,
}

const VTD_GCMD_TE: u32 = 1 << 31;
const VTD_GCMD_SRTP: u32 = 1 << 30;
const VTD_GCMD_WBF: u32 = 1 << 27;

impl VtdIommu {
    /// Construct a reset VT-d remapping unit with translation disabled.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            gsts: 0,
            rtaddr: 0,
            domains: BTreeMap::new(),
            mmio_gate: IommuMmioGate::default(),
            fault_count: 0,
        }
    }

    /// Configure the MMIO write-privilege gate.
    pub fn set_mmio_gate(&mut self, gate: IommuMmioGate) {
        self.mmio_gate = gate;
    }

    /// Return the active MMIO write-privilege gate.
    #[must_use]
    pub const fn mmio_gate(&self) -> IommuMmioGate {
        self.mmio_gate
    }

    /// Return `true` when `GSTS.TES` (Translation Enable Status) is set.
    #[must_use]
    pub const fn translation_enabled(&self) -> bool {
        (self.gsts & VTD_GCMD_TE) != 0
    }

    /// Bind PCI requester ID `bdf` to an [`X86Paging`] second-level table.
    pub fn set_domain(&mut self, bdf: u16, paging: X86Paging) {
        let _prev = self.domains.insert(bdf, paging);
    }

    /// Translate `(bdf, iova, kind)` against `mem` (identity when `TES == 0`).
    pub fn translate(
        &mut self,
        bdf: u16,
        iova: u64,
        kind: AccessKind,
        mem: &mut dyn PhysMem,
    ) -> Result<u64, String> {
        if !self.translation_enabled() {
            return Ok(iova);
        }
        let Some(pg) = self.domains.get_mut(&bdf) else {
            self.fault_count = self.fault_count.saturating_add(1);
            return Err(format!("VT-d unmapped BDF {bdf:#06x}"));
        };
        let req = TranslateRequest {
            vaddr: iova,
            kind,
            priv_level: 0,
            security: SecurityState::NonSecure,
        };
        pg.translate(req, mem).map(|r| r.paddr).map_err(|f| {
            self.fault_count = self.fault_count.saturating_add(1);
            let _k: TranslationFaultKind = f.kind;
            format!("VT-d fault on BDF {bdf:#06x}: {}", f.detail)
        })
    }

    /// Return total translation faults recorded.
    #[must_use]
    pub const fn fault_count(&self) -> u64 {
        self.fault_count
    }
}

impl Peripheral for VtdIommu {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }

    fn size(&self) -> u64 {
        EXT_IOMMU_MMIO_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let val: u64 = match offset {
            0x0000 => 0x0000_0010,           // VER_REG 1.0
            0x0008 => 0x0000_0000_0027_0002, // CAP_REG (48-bit AGAW, 16-bit DID)
            0x0010 => 0x0000_0000_0000_0001, // ECAP_REG (coherency)
            0x001c => u64::from(self.gsts),  // GSTS_REG
            0x0020 => self.rtaddr,           // RTADDR_REG
            _ => 0,
        };
        write_u64(val, buf);
        Ok(())
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        self.mmio_gate
            .check_write(txn, txn.addr, false, &self.name)?;
        match offset {
            0x0018 => {
                let cmd = read_u32(data);
                if (cmd & VTD_GCMD_TE) != 0 {
                    self.gsts |= VTD_GCMD_TE;
                } else {
                    self.gsts &= !VTD_GCMD_TE;
                }
                if (cmd & VTD_GCMD_SRTP) != 0 {
                    self.gsts |= VTD_GCMD_SRTP;
                }
                if (cmd & VTD_GCMD_WBF) != 0 {
                    self.gsts &= !VTD_GCMD_WBF;
                }
            }
            0x0020 => self.rtaddr = read_u64(data),
            _ => {}
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.gsts = 0;
        self.rtaddr = 0;
        self.domains.clear();
        self.fault_count = 0;
        self.mmio_gate = IommuMmioGate::default();
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard_save(&self.name, self)
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        *self = postcard_load(&self.name, data)?;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn postcard_save<T: Serialize>(name: &str, val: &T) -> Result<Vec<u8>, BusError> {
    postcard::to_allocvec(val).map_err(|e| BusError::SnapshotCorrupt {
        component: name.to_string(),
        msg: e.to_string(),
    })
}

fn postcard_load<T: for<'de> Deserialize<'de>>(name: &str, data: &[u8]) -> Result<T, BusError> {
    let (decoded, trailing): (T, &[u8]) =
        postcard::take_from_bytes(data).map_err(|e| BusError::SnapshotCorrupt {
            component: name.to_string(),
            msg: e.to_string(),
        })?;
    if !trailing.is_empty() {
        return Err(BusError::SnapshotCorrupt {
            component: name.to_string(),
            msg: "trailing bytes in IOMMU snapshot".to_string(),
        });
    }
    Ok(decoded)
}

fn read_u32(data: &[u8]) -> u32 {
    let mut raw = [0u8; 4];
    let n = data.len().min(4);
    raw[..n].copy_from_slice(&data[..n]);
    u32::from_le_bytes(raw)
}

fn write_u32(val: u32, buf: &mut [u8]) {
    let raw = val.to_le_bytes();
    let n = buf.len().min(4);
    buf[..n].copy_from_slice(&raw[..n]);
    if n < buf.len() {
        buf[n..].fill(0);
    }
}

fn read_u64(data: &[u8]) -> u64 {
    let mut raw = [0u8; 8];
    let n = data.len().min(8);
    raw[..n].copy_from_slice(&data[..n]);
    u64::from_le_bytes(raw)
}

fn write_u64(val: u64, buf: &mut [u8]) {
    let raw = val.to_le_bytes();
    let n = buf.len().min(8);
    buf[..n].copy_from_slice(&raw[..n]);
    if n < buf.len() {
        buf[n..].fill(0);
    }
}

pub(crate) struct DmaSpan {
    pub(crate) paddr: u64,
    pub(crate) len: usize,
}

pub(crate) enum DmaBuf<'a> {
    Read(&'a mut [u8]),
    Write(&'a [u8]),
}

impl DmaBuf<'_> {
    pub(crate) const fn is_write(&self) -> bool {
        matches!(self, Self::Write(_))
    }

    pub(crate) const fn len(&self) -> usize {
        match self {
            Self::Read(b) => b.len(),
            Self::Write(b) => b.len(),
        }
    }
}

pub(crate) fn set_masked_base<K: Ord>(map: &mut BTreeMap<K, u64>, key: K, raw: u64, mask: u64) {
    let masked = raw & mask;
    if masked == 0 {
        let _prev = map.remove(&key);
    } else {
        let _prev = map.insert(key, masked);
    }
}

pub(crate) fn read_table_mmio(
    id_reg: u64,
    faults: u64,
    offset: u64,
    buf: &mut [u8],
    get: impl FnOnce(u32) -> u64,
) {
    let val = match offset {
        0x0000 => id_reg,
        0x0004 => faults & 0xffff_ffff,
        0x0100..=0x02ff => {
            let rel = offset - 0x0100;
            let cur = get((rel / 8) as u32);
            if (rel & 7) == 4 { cur >> 32 } else { cur }
        }
        _ => 0,
    };
    write_u64(val, buf);
}

pub(crate) fn parse_table_mmio(
    offset: u64,
    data: &[u8],
    get: impl FnOnce(u32) -> u64,
) -> Option<(u32, u64)> {
    let rel = offset.checked_sub(0x0100)?;
    if offset >= 0x0300 {
        return None;
    }
    let id = (rel / 8) as u32;
    let cur = get(id);
    let next = if (rel & 7) == 4 {
        (cur & 0xffff_ffff) | (u64::from(read_u32(data)) << 32)
    } else if data.len() >= 8 {
        read_u64(data)
    } else {
        (cur & 0xffff_ffff_0000_0000) | u64::from(read_u32(data))
    };
    Some((id, next))
}

pub(crate) fn resolve_paged(
    iova: u64,
    total_len: usize,
    page_size: u64,
    label: &str,
    mut translate: impl FnMut(u64) -> Result<u64, String>,
) -> Result<Vec<DmaSpan>, String> {
    let mut spans = Vec::new();
    let mut done = 0usize;
    while done < total_len {
        let cur = iova
            .checked_add(done as u64)
            .ok_or_else(|| format!("{label} IOVA overflow at {iova:#x}+{done}"))?;
        let paddr = translate(cur)?;
        let take = (total_len - done).min((page_size - (cur & (page_size - 1))) as usize);
        spans.push(DmaSpan { paddr, len: take });
        done += take;
    }
    Ok(spans)
}

pub(crate) fn exec_dma(
    spans: &[DmaSpan],
    mem: &mut dyn PhysMem,
    buf: DmaBuf<'_>,
) -> Result<(), String> {
    let mut off = 0usize;
    match buf {
        DmaBuf::Read(out) => {
            for s in spans {
                mem.read_phys(s.paddr, &mut out[off..off + s.len])?;
                off += s.len;
            }
        }
        DmaBuf::Write(src) => {
            for s in spans {
                mem.write_phys(s.paddr, &src[off..off + s.len])?;
                off += s.len;
            }
        }
    }
    Ok(())
}

pub(crate) fn fail_inc(counter: &mut u64, msg: String) -> String {
    *counter = counter.saturating_add(1);
    msg
}

pub(crate) fn snap_err(name: &str, msg: String) -> BusError {
    BusError::DeviceFault {
        component: name.to_string(),
        msg,
    }
}

pub(crate) fn corrupt_err(name: &str, msg: String) -> BusError {
    BusError::SnapshotCorrupt {
        component: name.to_string(),
        msg,
    }
}

pub(crate) fn lock_or_recover<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

pub(crate) fn decode_exact<T: for<'de> Deserialize<'de>>(
    data: &[u8],
    label: &str,
) -> Result<T, String> {
    postcard_load(label, data).map_err(|err| err.to_string())
}

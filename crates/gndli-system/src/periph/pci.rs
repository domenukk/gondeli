//! Clean-room PCIe ECAM configuration space, BAR sizing, INTx/MSI, and IOMMU/firewall-gated DMA.
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, and deterministic (`BTreeMap` slots).

#![forbid(unsafe_code)]

use core::any::Any;
use core::fmt;
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral, checked_end};
use crate::firewall_ip::FirewalledPhysMem;
use crate::iommu_extra::SharedIommu;
use crate::mmu::PhysMem;
use crate::periph::gicv3::GicV3Its;
use crate::time::ChipId;
use crate::trust::{BusTxn, InitiatorId, SecurityState, SharedFabricFirewall};

/// Size of a single PCIe function's extended configuration space (`4 KiB`).
pub const PCI_CONFIG_SPACE_SIZE: usize = 4096;
/// ECAM window size covered by one PCI bus (`32` devices × `8` functions × `4 KiB` = `1 MiB`).
pub const PCI_BUS_ECAM_SIZE: u64 = 32 * 8 * (PCI_CONFIG_SPACE_SIZE as u64);
/// Default PCIe ECAM aperture size (`16` buses = `16 MiB`).
pub const PCI_ECAM_DEFAULT_SIZE: u64 = 16 * PCI_BUS_ECAM_SIZE;
/// Maximum number of PCI buses addressable in one ECAM segment (`256`).
pub const PCI_MAX_BUSES: u16 = 256;
/// Maximum number of 32-bit BAR slots in a Type 0 PCI configuration header.
pub const PCI_MAX_BARS: usize = 6;
/// PCI Command register bit 0: I/O space decode enable.
pub const PCI_CMD_IO_SPACE: u16 = 1 << 0;
/// PCI Command register bit 1: memory space decode enable.
pub const PCI_CMD_MEM_SPACE: u16 = 1 << 1;
/// PCI Command register bit 2: bus master DMA enable.
pub const PCI_CMD_BUS_MASTER: u16 = 1 << 2;
/// PCI Command register bit 10: legacy INTx disable.
pub const PCI_CMD_INTX_DISABLE: u16 = 1 << 10;
/// PCI Capability ID for Message Signaled Interrupts (`MSI`).
pub const PCI_CAP_ID_MSI: u8 = 0x05;
/// PCI Status bit 4: Capabilities List present.
pub const PCI_STATUS_CAP_LIST: u16 = 1 << 4;
/// PCI MSI Message Control bit 0: MSI enable.
pub const PCI_MSI_CTRL_ENABLE: u16 = 1 << 0;
/// PCI MSI Message Control bit 7: 64-bit address capable.
pub const PCI_MSI_CTRL_64BIT: u16 = 1 << 7;

const MAX_PENDING_PCI_EVENTS: usize = 4096;
const BAR_OFFSET_START: usize = 0x10;
const BAR_OFFSET_END: usize = BAR_OFFSET_START + PCI_MAX_BARS * 4;

/// Callback invoked when a PCI function changes a legacy INTx line state.
pub type PciIntxCallback = Arc<dyn Fn(PciIrqEvent) + Send + Sync>;
/// Callback invoked when a PCI function triggers a Message Signaled Interrupt.
pub type PciMsiCallback = Arc<dyn Fn(PciMsiEvent) + Send + Sync>;

/// PCI Bus/Device/Function address (`device` in `0..32`, `function` in `0..8`).
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct PciBdf {
    /// PCI bus number (`0..=255`).
    pub bus: u8,
    /// PCI device/slot number (`0..=31`).
    pub device: u8,
    /// PCI function number (`0..=7`).
    pub function: u8,
}

impl PciBdf {
    /// Construct a [`PciBdf`], masking `device` to `5` bits and `function` to `3` bits.
    #[must_use]
    pub const fn new(bus: u8, device: u8, function: u8) -> Self {
        Self {
            bus,
            device: device & 0x1f,
            function: function & 0x07,
        }
    }

    /// Encode this BDF into its 16-bit Requester ID (`bus << 8 | device << 3 | function`).
    #[must_use]
    pub const fn to_u16(&self) -> u16 {
        ((self.bus as u16) << 8)
            | (((self.device & 0x1f) as u16) << 3)
            | ((self.function & 0x07) as u16)
    }

    /// Decode a 16-bit Requester ID into a [`PciBdf`].
    #[must_use]
    pub const fn from_u16(raw: u16) -> Self {
        Self {
            bus: (raw >> 8) as u8,
            device: ((raw >> 3) & 0x1f) as u8,
            function: (raw & 0x07) as u8,
        }
    }

    /// Return the byte offset of this function's `4 KiB` ECAM configuration space.
    #[must_use]
    pub const fn ecam_offset(&self) -> u64 {
        (self.to_u16() as u64) << 12
    }

    const fn normalized(self) -> Self {
        Self::new(self.bus, self.device, self.function)
    }
}

impl fmt::Display for PciBdf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:02x}:{:02x}.{:x}",
            self.bus, self.device, self.function
        )
    }
}

/// Address-space encoding of a PCI Base Address Register.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PciBarKind {
    /// 32-bit memory-mapped BAR (consumes 1 BAR slot).
    Memory32,
    /// 64-bit memory-mapped BAR (consumes 2 adjacent BAR slots).
    Memory64,
    /// I/O port-space BAR (consumes 1 BAR slot).
    Io,
}

impl PciBarKind {
    const fn flag_mask_u32(self) -> u32 {
        if matches!(self, Self::Io) { 0x3 } else { 0xf }
    }

    const fn is_32bit(self) -> bool {
        !matches!(self, Self::Memory64)
    }
}

/// Configured PCI Base Address Register.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PciBar {
    /// BAR slot index (`0..=5`, or `0..=4` for [`PciBarKind::Memory64`]).
    pub index: u8,
    /// BAR address-space encoding.
    pub kind: PciBarKind,
    /// Currently assigned aligned base address.
    pub base: u64,
    /// Power-of-two aperture length in bytes.
    pub size: u64,
    /// Whether the memory BAR is marked prefetchable (ignored for I/O BARs).
    pub prefetchable: bool,
}

impl PciBar {
    /// Return the low flag bits read back from the lower BAR dword.
    #[must_use]
    pub const fn flags_u32(&self) -> u32 {
        let pref = if self.prefetchable { 0x8 } else { 0x0 };
        match self.kind {
            PciBarKind::Io => 0x1,
            PciBarKind::Memory32 => pref,
            PciBarKind::Memory64 => 0x4 | pref,
        }
    }

    const fn is_valid_at(&self, slot: usize) -> bool {
        let min = if matches!(self.kind, PciBarKind::Io) {
            4
        } else {
            16
        };
        (self.index as usize) == slot
            && slot < PCI_MAX_BARS
            && (self.kind.is_32bit() || slot + 1 < PCI_MAX_BARS)
            && self.size >= min
            && self.size.is_power_of_two()
            && (!self.kind.is_32bit() || self.size <= u32::MAX as u64)
    }
}

/// Named association between a PCI function and one of its configured BARs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PciBarMapping {
    /// Owning PCI Bus/Device/Function address.
    pub bdf: PciBdf,
    /// Configured BAR descriptor.
    pub bar: PciBar,
}

/// Live DMA translation and firewall attachment for a [`PciDevice`].
#[derive(Clone, Debug, Default)]
pub struct PciDmaConfig {
    /// Optional IOMMU translating DMA IOVAs into physical addresses.
    pub iommu: Option<SharedIommu>,
    /// Optional shared fabric firewall enforced on physical DMA accesses.
    pub firewall: Option<SharedFabricFirewall>,
    /// Stream identifier supplied to the IOMMU and firewall.
    pub stream_id: u32,
    /// Security state attached to DMA transactions from this device.
    pub security: SecurityState,
    /// When `true`, DMA fails closed if `iommu` is `None`.
    pub iommu_required: bool,
}

/// Legacy PCI INTx line transition event.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct PciIrqEvent {
    /// Originating PCI function.
    pub bdf: PciBdf,
    /// Interrupt pin (`1..=4` corresponding to `INTA#..INTD#`).
    pub pin: u8,
    /// `true` when asserted, `false` when deasserted.
    pub asserted: bool,
}

/// PCI Message Signaled Interrupt write event.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct PciMsiEvent {
    /// Originating PCI function.
    pub bdf: PciBdf,
    /// Target MSI write address.
    pub address: u64,
    /// MSI payload data dword.
    pub data: u32,
}

enum PciDmaBuf<'a> {
    Read(&'a mut [u8]),
    Write(&'a [u8]),
}

macro_rules! cfg_rw {
    (u16, $g:ident, $s:ident, $o:expr, $n:literal) => {
        #[doc = concat!("Read the 16-bit PCI ", $n, " register.")]
        #[must_use]
        pub fn $g(&self) -> u16 {
            u16::from_le_bytes([self.config[$o], self.config[$o + 1]])
        }
        #[doc = concat!("Write the 16-bit PCI ", $n, " register.")]
        pub fn $s(&mut self, value: u16) {
            self.config[$o..$o + 2].copy_from_slice(&value.to_le_bytes());
        }
    };
    (u8, $g:ident, $s:ident, $o:expr, $n:literal) => {
        #[doc = concat!("Read the 8-bit PCI ", $n, " register.")]
        #[must_use]
        pub fn $g(&self) -> u8 {
            self.config[$o]
        }
        #[doc = concat!("Write the 8-bit PCI ", $n, " register.")]
        pub fn $s(&mut self, value: u8) {
            self.config[$o] = value;
        }
    };
}

/// Single PCIe function with a `4 KiB` ECAM configuration space, up to 6 BARs, and gated DMA.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PciDevice {
    config: Vec<u8>,
    bars: [Option<PciBar>; PCI_MAX_BARS],
    bar_probing: [bool; PCI_MAX_BARS],
    #[serde(skip)]
    dma: Option<PciDmaConfig>,
}

impl PciDevice {
    /// Create a Type 0 PCI function with the given `vendor_id` and `device_id`.
    #[must_use]
    pub fn new(vendor_id: u16, device_id: u16) -> Self {
        let mut config = vec![0u8; PCI_CONFIG_SPACE_SIZE];
        config[0x00..0x02].copy_from_slice(&vendor_id.to_le_bytes());
        config[0x02..0x04].copy_from_slice(&device_id.to_le_bytes());
        Self {
            config,
            bars: [None; PCI_MAX_BARS],
            bar_probing: [false; PCI_MAX_BARS],
            dma: None,
        }
    }

    /// Return the 16-bit PCI Vendor ID (`offset 0x00`).
    #[must_use]
    pub fn vendor_id(&self) -> u16 {
        u16::from_le_bytes([self.config[0x00], self.config[0x01]])
    }

    /// Return the 16-bit PCI Device ID (`offset 0x02`).
    #[must_use]
    pub fn device_id(&self) -> u16 {
        u16::from_le_bytes([self.config[0x02], self.config[0x03]])
    }

    cfg_rw!(u16, command, set_command, 0x04, "Command");
    cfg_rw!(u16, status, set_status, 0x06, "Status");
    cfg_rw!(u8, header_type, set_header_type, 0x0e, "Header Type");
    cfg_rw!(u8, irq_line, set_irq_line, 0x3c, "Interrupt Line");
    cfg_rw!(u8, irq_pin, set_irq_pin, 0x3d, "Interrupt Pin");

    /// Return `true` when PCI Command Bus Master Enable (bit 2) is set.
    #[must_use]
    pub fn bus_master_enabled(&self) -> bool {
        (self.command() & PCI_CMD_BUS_MASTER) != 0
    }

    /// Return the 24-bit Class Code (`base << 16 | subclass << 8 | prog_if`, offsets `0x09..=0x0b`).
    #[must_use]
    pub fn class_code(&self) -> u32 {
        u32::from(self.config[0x09])
            | (u32::from(self.config[0x0a]) << 8)
            | (u32::from(self.config[0x0b]) << 16)
    }

    /// Set the 24-bit Class Code (`offsets 0x09..=0x0b`).
    pub fn set_class_code(&mut self, class_code: u32) {
        self.config[0x09..0x0c].copy_from_slice(&class_code.to_le_bytes()[..3]);
    }

    /// Configure a BAR slot (validating index, power-of-two size, and 64-bit slot pairing).
    pub fn set_bar(&mut self, mut bar: PciBar) -> Result<(), BusError> {
        let idx = usize::from(bar.index);
        if !bar.is_valid_at(idx) {
            return Err(BusError::InvalidSize { size: bar.size });
        }
        if idx > 0 && matches!(self.bars[idx - 1], Some(p) if p.kind == PciBarKind::Memory64) {
            return Err(BusError::Overlap {
                start: u64::from(bar.index),
                size: 1,
                existing: format!("bar{}-hi", idx - 1),
            });
        }
        bar.base &= !(bar.size - 1);
        if bar.kind.is_32bit() {
            bar.base &= 0xffff_ffff;
        }
        self.bars[idx] = Some(bar);
        self.bar_probing[idx] = false;
        if bar.kind == PciBarKind::Memory64 {
            self.bars[idx + 1] = None;
            self.bar_probing[idx + 1] = false;
            self.sync_bar_word(idx + 1);
        }
        self.sync_bar_word(idx);
        Ok(())
    }

    /// Return the configured BAR at `index`, if present.
    #[must_use]
    pub fn bar(&self, index: usize) -> Option<PciBar> {
        self.bars.get(index).copied().flatten()
    }

    /// Return all 6 BAR slots.
    #[must_use]
    pub const fn bars(&self) -> &[Option<PciBar>; PCI_MAX_BARS] {
        &self.bars
    }

    /// Attach or replace the live [`PciDmaConfig`] for this function.
    pub fn set_dma_config(&mut self, dma: Option<PciDmaConfig>) {
        self.dma = dma;
    }

    /// Borrow the live [`PciDmaConfig`], if attached.
    #[must_use]
    pub const fn dma_config(&self) -> Option<&PciDmaConfig> {
        self.dma.as_ref()
    }

    /// Borrow the raw `4 KiB` configuration space backing slice.
    #[must_use]
    pub fn config_bytes(&self) -> &[u8] {
        &self.config
    }

    /// Read bytes from this function's `4 KiB` configuration space.
    pub fn read_config(&self, offset: usize, buf: &mut [u8]) -> Result<(), BusError> {
        if offset
            .checked_add(buf.len())
            .is_none_or(|e| e > PCI_CONFIG_SPACE_SIZE)
        {
            return Err(BusError::InvalidSize {
                size: buf.len() as u64,
            });
        }
        for (i, slot) in buf.iter_mut().enumerate() {
            let pos = offset + i;
            *slot = if (BAR_OFFSET_START..BAR_OFFSET_END).contains(&pos) {
                let rel = pos - BAR_OFFSET_START;
                self.bar_dword(rel / 4, self.bar_probing[rel / 4])
                    .to_le_bytes()[rel & 3]
            } else {
                self.config[pos]
            };
        }
        Ok(())
    }

    /// Write bytes into this function's `4 KiB` configuration space, honoring read-only header
    /// fields and PCI BAR sizing probe semantics (`0xffff_ffff`).
    pub fn write_config(&mut self, offset: usize, data: &[u8]) -> Result<(), BusError> {
        if offset
            .checked_add(data.len())
            .is_none_or(|e| e > PCI_CONFIG_SPACE_SIZE)
        {
            return Err(BusError::InvalidSize {
                size: data.len() as u64,
            });
        }
        let mut touched = [false; PCI_MAX_BARS];
        let mut dwords: [u32; PCI_MAX_BARS] = core::array::from_fn(|s| self.bar_dword(s, false));
        for (i, &byte) in data.iter().enumerate() {
            let pos = offset + i;
            if (BAR_OFFSET_START..BAR_OFFSET_END).contains(&pos) {
                let rel = pos - BAR_OFFSET_START;
                let mut raw = dwords[rel / 4].to_le_bytes();
                raw[rel & 3] = byte;
                dwords[rel / 4] = u32::from_le_bytes(raw);
                touched[rel / 4] = true;
            } else if matches!(pos, 0x04..=0x05 | 0x0c..=0x0d | 0x0f | 0x3c | 0x40..PCI_CONFIG_SPACE_SIZE)
            {
                self.config[pos] = byte;
            } else if pos == 0x07 {
                self.config[pos] &= !byte;
            }
        }
        for (slot, was_touched) in touched.into_iter().enumerate() {
            if was_touched {
                self.write_bar_dword(slot, dwords[slot]);
            }
        }
        Ok(())
    }

    /// Perform a DMA read gated by Bus Master Enable, [`SharedIommu`], and [`FirewalledPhysMem`].
    pub fn dma_read(
        &self,
        iova: u64,
        mem: &mut dyn PhysMem,
        buf: &mut [u8],
    ) -> Result<(), BusError> {
        self.dma_xfer(iova, mem, PciDmaBuf::Read(buf))
    }

    /// Perform a DMA write gated by Bus Master Enable, [`SharedIommu`], and [`FirewalledPhysMem`].
    pub fn dma_write(&self, iova: u64, mem: &mut dyn PhysMem, data: &[u8]) -> Result<(), BusError> {
        self.dma_xfer(iova, mem, PciDmaBuf::Write(data))
    }

    /// Program a standard 64-bit PCI MSI capability block at `cap_offset` (`>= 0x40`, dword-aligned)
    /// and link the PCI Capabilities Pointer (`0x34`) / Status (`CAP_LIST`) to it.
    pub fn configure_msi_capability(
        &mut self,
        cap_offset: usize,
        address: u64,
        data: u16,
        enabled: bool,
    ) -> Result<(), BusError> {
        if cap_offset < 0x40 || (cap_offset & 0x3) != 0 || cap_offset + 16 > PCI_CONFIG_SPACE_SIZE {
            return Err(BusError::InvalidSize {
                size: cap_offset as u64,
            });
        }
        self.config[0x34] = cap_offset as u8;
        self.set_status(self.status() | PCI_STATUS_CAP_LIST);
        self.config[cap_offset] = PCI_CAP_ID_MSI;
        self.config[cap_offset + 1] = 0; // next pointer
        let ctrl = PCI_MSI_CTRL_64BIT | if enabled { PCI_MSI_CTRL_ENABLE } else { 0 };
        self.config[cap_offset + 2..cap_offset + 4].copy_from_slice(&ctrl.to_le_bytes());
        self.config[cap_offset + 4..cap_offset + 8]
            .copy_from_slice(&(address as u32).to_le_bytes());
        self.config[cap_offset + 8..cap_offset + 12]
            .copy_from_slice(&((address >> 32) as u32).to_le_bytes());
        self.config[cap_offset + 12..cap_offset + 14].copy_from_slice(&data.to_le_bytes());
        Ok(())
    }

    /// Read `(enabled, address, data)` from a 64-bit PCI MSI capability block at `cap_offset`.
    #[must_use]
    pub fn read_msi_capability(&self, cap_offset: usize) -> Option<(bool, u64, u32)> {
        if cap_offset < 0x40
            || cap_offset + 14 > PCI_CONFIG_SPACE_SIZE
            || self.config[cap_offset] != PCI_CAP_ID_MSI
        {
            return None;
        }
        let ctrl = u16::from_le_bytes([self.config[cap_offset + 2], self.config[cap_offset + 3]]);
        let lo = u32::from_le_bytes([
            self.config[cap_offset + 4],
            self.config[cap_offset + 5],
            self.config[cap_offset + 6],
            self.config[cap_offset + 7],
        ]);
        let (addr, data_off) = if (ctrl & PCI_MSI_CTRL_64BIT) != 0 {
            let hi = u32::from_le_bytes([
                self.config[cap_offset + 8],
                self.config[cap_offset + 9],
                self.config[cap_offset + 10],
                self.config[cap_offset + 11],
            ]);
            (u64::from(lo) | (u64::from(hi) << 32), cap_offset + 12)
        } else {
            (u64::from(lo), cap_offset + 8)
        };
        let data = u16::from_le_bytes([self.config[data_off], self.config[data_off + 1]]);
        Some(((ctrl & PCI_MSI_CTRL_ENABLE) != 0, addr, u32::from(data)))
    }

    /// Reset mutable runtime state (command, status, BAR probe flags, and assigned BAR bases).
    pub fn reset(&mut self) {
        self.set_command(0);
        self.set_status(0);
        self.set_irq_line(0);
        self.bar_probing = [false; PCI_MAX_BARS];
        for slot in 0..PCI_MAX_BARS {
            if let Some(bar) = &mut self.bars[slot] {
                bar.base = 0;
            }
            self.sync_bar_word(slot);
        }
    }

    fn dma_xfer(
        &self,
        iova: u64,
        mem: &mut dyn PhysMem,
        buf: PciDmaBuf<'_>,
    ) -> Result<(), BusError> {
        if !self.bus_master_enabled() {
            return Err(trust_err(
                iova,
                "Bus Master Enable (Command bit 2) is clear",
            ));
        }
        let default_cfg = PciDmaConfig::default();
        let cfg = self.dma.as_ref().unwrap_or(&default_cfg);
        if cfg.iommu_required && cfg.iommu.is_none() {
            return Err(trust_err(iova, "IOMMU is required but none is attached"));
        }
        let len = match &buf {
            PciDmaBuf::Read(b) => b.len(),
            PciDmaBuf::Write(b) => b.len(),
        } as u64;
        if iova.checked_add(len).is_none() {
            return Err(BusError::Overflow {
                addr: iova,
                size: len,
            });
        }
        if len == 0 {
            return Ok(());
        }
        let sid = cfg.stream_id;
        let sec = cfg.security;
        let init = InitiatorId::Dma {
            chip: ChipId(0),
            stream_id: sid,
        };
        let mut guarded = FirewalledPhysMem::new(mem, init, sec, 0).with_stream_id(sid);
        if let Some(fw) = cfg.firewall.as_ref() {
            guarded = guarded.with_firewall(fw);
        }
        let res = match (cfg.iommu.as_ref(), buf) {
            (Some(io), PciDmaBuf::Read(d)) => io
                .dma_read(sid, iova, sec, &mut guarded, d)
                .map_err(|e| e.to_string()),
            (Some(io), PciDmaBuf::Write(s)) => {
                guarded.enable_staging();
                match io.dma_write(sid, iova, sec, &mut guarded, s) {
                    Ok(()) => guarded.commit(),
                    Err(e) => Err(e.to_string()),
                }
            }
            (None, PciDmaBuf::Read(d)) => guarded.read_phys(iova, d),
            (None, PciDmaBuf::Write(s)) => guarded.write_phys(iova, s),
        };
        res.map_err(|err| trust_err(iova, err))
    }

    fn bar_dword(&self, slot: usize, probe: bool) -> u32 {
        if let Some(bar) = self.bars[slot] {
            let raw = if probe { !(bar.size - 1) } else { bar.base } as u32;
            (raw & !bar.kind.flag_mask_u32()) | bar.flags_u32()
        } else if slot > 0
            && let Some(prev) = self.bars[slot - 1]
            && prev.kind == PciBarKind::Memory64
        {
            (if probe { !(prev.size - 1) } else { prev.base } >> 32) as u32
        } else {
            0
        }
    }

    fn write_bar_dword(&mut self, slot: usize, val: u32) {
        if let Some(mut bar) = self.bars[slot] {
            self.bar_probing[slot] = val == 0xffff_ffff;
            if val != 0xffff_ffff {
                let low =
                    u64::from(val & !bar.kind.flag_mask_u32()) & !(bar.size - 1) & 0xffff_ffff;
                bar.base = if bar.kind == PciBarKind::Memory64 {
                    (bar.base & 0xffff_ffff_0000_0000) | low
                } else {
                    low
                };
                self.bars[slot] = Some(bar);
            }
            self.sync_bar_word(slot);
        } else if slot > 0
            && let Some(mut prev) = self.bars[slot - 1]
            && prev.kind == PciBarKind::Memory64
        {
            self.bar_probing[slot] = val == 0xffff_ffff;
            if val != 0xffff_ffff {
                prev.base = (prev.base & 0x0000_0000_ffff_ffff)
                    | ((u64::from(val) << 32) & !(prev.size - 1));
                self.bars[slot - 1] = Some(prev);
            }
            self.sync_bar_word(slot);
        }
    }

    fn sync_bar_word(&mut self, slot: usize) {
        let off = BAR_OFFSET_START + slot * 4;
        let word = self.bar_dword(slot, self.bar_probing[slot]).to_le_bytes();
        self.config[off..off + 4].copy_from_slice(&word);
    }

    fn validate_snapshot(&self, component: &str) -> Result<(), BusError> {
        if self.config.len() != PCI_CONFIG_SPACE_SIZE {
            return Err(snap_err(component, "invalid PCI config space length"));
        }
        for (slot, maybe_bar) in self.bars.iter().enumerate() {
            if maybe_bar.is_some_and(|b| !b.is_valid_at(slot)) {
                return Err(snap_err(
                    component,
                    format!("invalid PCI BAR at slot {slot}"),
                ));
            }
        }
        Ok(())
    }
}

/// Deterministic PCIe ECAM host-bridge bus peripheral.
#[derive(Clone, Serialize, Deserialize)]
pub struct PciBus {
    name: String,
    num_buses: u16,
    devices: BTreeMap<PciBdf, PciDevice>,
    pending_irqs: VecDeque<PciIrqEvent>,
    pending_msis: VecDeque<PciMsiEvent>,
    #[serde(skip)]
    intx_callback: Option<PciIntxCallback>,
    #[serde(skip)]
    msi_callback: Option<PciMsiCallback>,
    #[serde(skip)]
    its_doorbells: BTreeMap<u64, GicV3Its>,
}

impl fmt::Debug for PciBus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PciBus")
            .field("name", &self.name)
            .field("num_buses", &self.num_buses)
            .field("devices", &self.devices.len())
            .finish()
    }
}

impl PciBus {
    /// Create a PCIe ECAM bus covering `num_buses` buses (clamped to `1..=256`).
    #[must_use]
    pub fn new(name: impl Into<String>, num_buses: u16) -> Self {
        Self {
            name: name.into(),
            num_buses: num_buses.clamp(1, PCI_MAX_BUSES),
            devices: BTreeMap::new(),
            pending_irqs: VecDeque::new(),
            pending_msis: VecDeque::new(),
            intx_callback: None,
            msi_callback: None,
            its_doorbells: BTreeMap::new(),
        }
    }

    /// Return the configured number of ECAM buses (`1..=256`).
    #[must_use]
    pub const fn num_buses(&self) -> u16 {
        self.num_buses
    }

    /// Register `dev` at `bdf`, rejecting out-of-range buses and duplicate slots.
    pub fn add_device(&mut self, bdf: PciBdf, dev: PciDevice) -> Result<(), BusError> {
        let norm = bdf.normalized();
        if u16::from(norm.bus) >= self.num_buses {
            return Err(BusError::Unmapped {
                addr: norm.ecam_offset(),
            });
        }
        if self.devices.contains_key(&norm) {
            return Err(BusError::Overlap {
                start: norm.ecam_offset(),
                size: PCI_CONFIG_SPACE_SIZE as u64,
                existing: format!("{norm}"),
            });
        }
        let _prev = self.devices.insert(norm, dev);
        Ok(())
    }

    /// Remove and return the device registered at `bdf`, if any.
    pub fn remove_device(&mut self, bdf: PciBdf) -> Option<PciDevice> {
        self.devices.remove(&bdf.normalized())
    }

    /// Borrow the device registered at `bdf`, if any.
    #[must_use]
    pub fn device(&self, bdf: PciBdf) -> Option<&PciDevice> {
        self.devices.get(&bdf.normalized())
    }

    /// Mutably borrow the device registered at `bdf`, if any.
    pub fn device_mut(&mut self, bdf: PciBdf) -> Option<&mut PciDevice> {
        self.devices.get_mut(&bdf.normalized())
    }

    /// Install or clear the live callback invoked on legacy INTx transitions.
    pub fn set_intx_callback(&mut self, callback: Option<PciIntxCallback>) {
        self.intx_callback = callback;
    }

    /// Install or clear the live callback invoked on MSI events.
    pub fn set_msi_callback(&mut self, callback: Option<PciMsiCallback>) {
        self.msi_callback = callback;
    }

    /// Attach a [`GicV3Its`] doorbell at `translater_addr` (`its_base + GITS_TRANSLATER`).
    ///
    /// Any [`Self::trigger_msi`] targeting `translater_addr` automatically translates the device's
    /// Requester/Stream ID and MSI payload (`EventID`) into an LPI on the ITS.
    pub fn attach_its_doorbell(&mut self, translater_addr: u64, its: GicV3Its) {
        let _prev = self.its_doorbells.insert(translater_addr, its);
    }

    /// Detach a previously attached [`GicV3Its`] doorbell at `translater_addr`.
    pub fn detach_its_doorbell(&mut self, translater_addr: u64) -> Option<GicV3Its> {
        self.its_doorbells.remove(&translater_addr)
    }

    /// Record and notify a legacy INTx transition (`pin` must be `1..=4` for `INTA#..INTD#`).
    pub fn raise_intx(&mut self, bdf: PciBdf, pin: u8, asserted: bool) {
        if !(1..=4).contains(&pin) {
            return;
        }
        let norm = bdf.normalized();
        if asserted
            && self
                .devices
                .get(&norm)
                .is_some_and(|d| (d.command() & PCI_CMD_INTX_DISABLE) != 0)
        {
            return;
        }
        let event = PciIrqEvent {
            bdf: norm,
            pin,
            asserted,
        };
        push_bounded(&mut self.pending_irqs, event);
        if let Some(cb) = &self.intx_callback {
            cb(event);
        }
    }

    /// Record and notify an MSI write from `bdf` (forwarding to an attached [`GicV3Its`] doorbell
    /// when `address` matches a registered `GITS_TRANSLATER` physical address).
    pub fn trigger_msi(&mut self, bdf: PciBdf, address: u64, data: u32) {
        let norm = bdf.normalized();
        let event = PciMsiEvent {
            bdf: norm,
            address,
            data,
        };
        push_bounded(&mut self.pending_msis, event);
        if let Some(cb) = &self.msi_callback {
            cb(event);
        }
        if let Some(its) = self.its_doorbells.get(&address) {
            let device_id = self
                .devices
                .get(&norm)
                .and_then(|dev| dev.dma_config().map(|cfg| cfg.stream_id))
                .unwrap_or_else(|| u32::from(norm.to_u16()));
            let _delivered = its.translate_msi_direct(device_id, data);
        }
    }

    /// Trigger an MSI from `bdf` using its programmed PCI MSI capability at `cap_offset`.
    ///
    /// Returns `Ok(true)` if MSI is enabled and delivered, `Ok(false)` if disabled or absent.
    pub fn trigger_device_msi(&mut self, bdf: PciBdf, cap_offset: usize) -> Result<bool, BusError> {
        let norm = bdf.normalized();
        let dev = self.require_device(norm)?;
        let Some((enabled, address, data)) = dev.read_msi_capability(cap_offset) else {
            return Ok(false);
        };
        if !enabled {
            return Ok(false);
        }
        self.trigger_msi(norm, address, data);
        Ok(true)
    }

    /// Drain all queued legacy INTx events in FIFO order.
    pub fn drain_irqs(&mut self) -> Vec<PciIrqEvent> {
        self.pending_irqs.drain(..).collect()
    }

    /// Drain all queued MSI events in FIFO order.
    pub fn drain_msis(&mut self) -> Vec<PciMsiEvent> {
        self.pending_msis.drain(..).collect()
    }

    /// Collect all configured BARs across all devices in deterministic BDF and slot order.
    #[must_use]
    pub fn bar_mappings(&self) -> Vec<PciBarMapping> {
        let mut out = Vec::new();
        for (&bdf, dev) in &self.devices {
            for &bar in dev.bars.iter().flatten() {
                out.push(PciBarMapping { bdf, bar });
            }
        }
        out
    }

    /// Issue a DMA read on behalf of the PCI function at `bdf`.
    pub fn dma_read(
        &self,
        bdf: PciBdf,
        iova: u64,
        mem: &mut dyn PhysMem,
        buf: &mut [u8],
    ) -> Result<(), BusError> {
        self.require_device(bdf)?.dma_read(iova, mem, buf)
    }

    /// Issue a DMA write on behalf of the PCI function at `bdf`.
    pub fn dma_write(
        &self,
        bdf: PciBdf,
        iova: u64,
        mem: &mut dyn PhysMem,
        data: &[u8],
    ) -> Result<(), BusError> {
        self.require_device(bdf)?.dma_write(iova, mem, data)
    }

    fn require_device(&self, bdf: PciBdf) -> Result<&PciDevice, BusError> {
        let norm = bdf.normalized();
        self.devices.get(&norm).ok_or(BusError::Unmapped {
            addr: norm.ecam_offset(),
        })
    }
}

impl Peripheral for PciBus {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }

    fn size(&self) -> u64 {
        u64::from(self.num_buses) * PCI_BUS_ECAM_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        buf.fill(0xff);
        for_each_ecam(offset, buf.len(), self.size(), |bdf, reg, s, e| {
            self.devices
                .get(&bdf)
                .map_or(Ok(()), |d| d.read_config(reg, &mut buf[s..e]))
        })
    }

    fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        for_each_ecam(offset, data.len(), self.size(), |bdf, reg, s, e| {
            self.devices
                .get_mut(&bdf)
                .map_or(Ok(()), |d| d.write_config(reg, &data[s..e]))
        })
    }

    fn reset(&mut self) -> Result<(), BusError> {
        for dev in self.devices.values_mut() {
            dev.reset();
        }
        self.pending_irqs.clear();
        self.pending_msis.clear();
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard::to_allocvec(self).map_err(|err| snap_err(&self.name, err.to_string()))
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (mut decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|err| snap_err(&self.name, err.to_string()))?;
        if !trailing.is_empty() {
            return Err(snap_err(&self.name, "trailing bytes in PciBus snapshot"));
        }
        if decoded.num_buses != self.num_buses {
            return Err(snap_err(
                &self.name,
                format!(
                    "expected {} PCI buses, got {}",
                    self.num_buses, decoded.num_buses
                ),
            ));
        }
        if decoded.pending_irqs.len() > MAX_PENDING_PCI_EVENTS
            || decoded.pending_msis.len() > MAX_PENDING_PCI_EVENTS
        {
            return Err(snap_err(
                &self.name,
                "PCI pending event queue exceeds limit",
            ));
        }
        for (&bdf, dev) in &decoded.devices {
            if u16::from(bdf.bus) >= self.num_buses || bdf.device >= 32 || bdf.function >= 8 {
                return Err(snap_err(
                    &self.name,
                    format!("invalid PCI BDF {bdf} in snapshot"),
                ));
            }
            dev.validate_snapshot(&self.name)?;
        }
        for (&bdf, dev) in &mut decoded.devices {
            if let Some(existing) = self.devices.get(&bdf) {
                dev.dma = existing.dma.clone();
            }
        }
        decoded.name = self.name.clone();
        decoded.intx_callback = self.intx_callback.clone();
        decoded.msi_callback = self.msi_callback.clone();
        decoded.its_doorbells = self.its_doorbells.clone();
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

fn push_bounded<T>(queue: &mut VecDeque<T>, item: T) {
    if queue.len() >= MAX_PENDING_PCI_EVENTS {
        let _evicted = queue.pop_front();
    }
    queue.push_back(item);
}

fn for_each_ecam(
    offset: u64,
    len: usize,
    size: u64,
    mut f: impl FnMut(PciBdf, usize, usize, usize) -> Result<(), BusError>,
) -> Result<(), BusError> {
    if checked_end(offset, len as u64)? > size {
        return Err(BusError::Unmapped { addr: offset });
    }
    let mut cur = 0usize;
    while cur < len {
        let pos = offset + cur as u64;
        let reg = (pos & 0xfff) as usize;
        let end = cur + (PCI_CONFIG_SPACE_SIZE - reg).min(len - cur);
        f(PciBdf::from_u16((pos >> 12) as u16), reg, cur, end)?;
        cur = end;
    }
    Ok(())
}

fn trust_err(addr: u64, err: impl fmt::Display) -> BusError {
    BusError::TrustViolation {
        addr,
        reason: format!("PCI DMA failed: {err}"),
    }
}

fn snap_err(component: &str, msg: impl Into<String>) -> BusError {
    BusError::SnapshotCorrupt {
        component: component.to_string(),
        msg: msg.into(),
    }
}

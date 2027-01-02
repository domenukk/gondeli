// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room ARM GICv3 Interrupt Translation Service (`GicV3Its`) and LPI command processor.
//!
//! Models architectural `GITS_*` control/table registers, the `GITS_TRANSLATER` MSI doorbell at
//! `+0x1_0040`, the 32-byte ITS command queue (`MAPD`, `MAPC`, `MAPTI`, `MAPI`, `INT`, `INV`,
//! `INVALL`, `CLEAR`, `DISCARD`, `SYNC`), Device Table -> Interrupt Translation Table (ITT) ->
//! Collection Table -> target Redistributor routing, and direct LPI delivery into [`GicV3`].

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard};

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral};
use crate::mmu::PhysMem;
use crate::periph::gicv3::{
    GICR_CTLR_ENABLE_LPIS, GICV3_LPI_MIN_INTID, GicV3, LPI_BASE_MASK, MAX_LPI_ENTRIES, compute_hint,
};
use crate::trust::{BusTxn, InitiatorId};

/// Standard GICv3 ITS MMIO aperture size (`128 KiB`: Control frame + Translation frame).
pub const GITS_SIZE: u64 = 0x2_0000;

/// `GITS_CTLR` offset: ITS Control Register (`RW`).
pub const GITS_CTLR: u64 = 0x0000;
/// `GITS_IIDR` offset: ITS Implementer Identification Register (`RO`).
pub const GITS_IIDR: u64 = 0x0004;
/// `GITS_TYPER` offset: ITS Type Register (`64-bit RO`).
pub const GITS_TYPER: u64 = 0x0008;
/// `GITS_CBASER` offset: Command Queue Base Address Register (`64-bit RW`).
pub const GITS_CBASER: u64 = 0x0080;
/// `GITS_CWRITER` offset: Command Queue Write Offset Register (`64-bit RW`).
pub const GITS_CWRITER: u64 = 0x0088;
/// `GITS_CREADR` offset: Command Queue Read Offset Register (`64-bit RO`).
pub const GITS_CREADR: u64 = 0x0090;
/// `GITS_BASER0` base offset: 8 × 64-bit Translation Table Descriptor registers (`0x0100..0x0140`).
pub const GITS_BASER_BASE: u64 = 0x0100;
/// Number of `GITS_BASERn` registers (`0..8`).
pub const GITS_BASER_COUNT: usize = 8;
/// `GITS_PIDR2` offset: Peripheral ID2 Register (`RO`, GICv3 = `0x3b`).
pub const GITS_PIDR2: u64 = 0xffe8;
/// `GITS_TRANSLATER` offset in the Translation frame (`+0x1_0040`, 32-bit WO MSI doorbell).
pub const GITS_TRANSLATER: u64 = 0x1_0040;

/// `GITS_CTLR` bit 0: ITS Enabled.
pub const GITS_CTLR_ENABLED: u32 = 1 << 0;
/// `GITS_CTLR` bit 31: ITS Quiescent (`RO`, `1` when command queue is drained).
pub const GITS_CTLR_QUIESCENT: u32 = 1 << 31;

/// `GITS_CBASER` / `GITS_BASERn` bit 63: table valid.
pub const GITS_BASER_VALID: u64 = 1 << 63;
/// `GITS_BASERn` table type shift (`bits 58:56`).
pub const GITS_BASER_TYPE_SHIFT: u32 = 56;
/// `GITS_BASERn` table type: Device Table (`1`).
pub const GITS_BASER_TYPE_DEVICE: u64 = 1;
/// `GITS_BASERn` table type: Collection Table (`4`).
pub const GITS_BASER_TYPE_COLLECTION: u64 = 4;

/// Size in bytes of one ITS command queue entry (`32` bytes).
pub const ITS_CMD_SIZE: usize = 32;

/// ITS command opcode: `INT` (inject LPI for `(DeviceID, EventID)`).
pub const ITS_CMD_INT: u8 = 0x03;
/// ITS command opcode: `CLEAR` (clear pending LPI for `(DeviceID, EventID)`).
pub const ITS_CMD_CLEAR: u8 = 0x04;
/// ITS command opcode: `SYNC` (synchronize target redistributor).
pub const ITS_CMD_SYNC: u8 = 0x05;
/// ITS command opcode: `MAPD` (map/unmap device entry & ITT).
pub const ITS_CMD_MAPD: u8 = 0x08;
/// ITS command opcode: `MAPC` (map/unmap collection to target redistributor).
pub const ITS_CMD_MAPC: u8 = 0x09;
/// ITS command opcode: `MAPTI` (map `(DeviceID, EventID) -> (pINTID, ICID)`).
pub const ITS_CMD_MAPTI: u8 = 0x0a;
/// ITS command opcode: `MAPI` (map `(DeviceID, EventID) -> (pINTID = EventID, ICID)`).
pub const ITS_CMD_MAPI: u8 = 0x0b;
/// ITS command opcode: `INV` (reload LPI configuration for `(DeviceID, EventID)`).
pub const ITS_CMD_INV: u8 = 0x0c;
/// ITS command opcode: `INVALL` (reload all LPI configurations for collection `ICID`).
pub const ITS_CMD_INVALL: u8 = 0x0d;
/// ITS command opcode: `DISCARD` (remove ITT mapping and clear pending LPI).
pub const ITS_CMD_DISCARD: u8 = 0x0f;

const GITS_IIDR_VAL: u32 = 0x0000_043b;
const GITS_PIDR2_VAL: u32 = 0x0000_003b;
// Physical=1, ITT_entry_size=7 (8B), ID_bits=15 (16b EventID), Devbits=15 (16b DeviceID), PTA=0.
const GITS_TYPER_VAL: u64 = 1 | (7 << 4) | (15 << 8) | (15 << 13);
const CBASER_ADDR_MASK: u64 = 0x000f_ffff_ffff_f000;
const CWRITER_OFFSET_MASK: u64 = 0x000f_ffe0;
const BASER_RO_MASK: u64 = (0x7u64 << 56) | (0x1fu64 << 48);
const MAX_CMDS_PER_RUN: usize = 4096;
const MAX_ITS_DEVICES: usize = 4096;
const MAX_ITS_COLLECTIONS: usize = 4096;
const MAX_ITT_PER_DEVICE: usize = 4096;

/// One ITT translation entry mapping an `EventID` to a physical LPI and collection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItsIttEntry {
    /// Physical LPI interrupt ID (`>= 8192`).
    pub pintid: u32,
    /// Target Interrupt Collection ID (`ICID`).
    pub icid: u16,
}

/// Device Table entry configured by `MAPD`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItsDeviceEntry {
    /// Guest/physical ITT base address (`256`-byte aligned).
    pub itt_addr: u64,
    /// Number of EventID bits (`size + 1`, supporting `EventID < 2^id_bits`).
    pub id_bits: u8,
    /// Active Interrupt Translation Table mappings (`EventID -> (pINTID, ICID)`).
    pub itt: BTreeMap<u32, ItsIttEntry>,
}

/// Decoded 32-byte GICv3 ITS command queue entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ItsCommand {
    /// `MAPD`: map or unmap a DeviceID and its ITT.
    Mapd {
        /// Originating PCI/DMA DeviceID.
        device_id: u32,
        /// `Size` field (`EventID` width is `size + 1` bits).
        size: u8,
        /// 256-byte-aligned ITT base address.
        itt_addr: u64,
        /// `true` to map/update, `false` to unmap and drop its ITT.
        valid: bool,
    },
    /// `MAPC`: map or unmap a collection `icid` to redistributor target `rd_base`.
    Mapc {
        /// Interrupt Collection ID.
        icid: u16,
        /// Target Redistributor identifier or 64 KiB-aligned base (`dw2[51:16]`).
        rd_base: u64,
        /// `true` to map/update, `false` to unmap.
        valid: bool,
    },
    /// `MAPTI`: map `(device_id, event_id)` to `(pintid, icid)`.
    Mapti {
        /// Originating DeviceID.
        device_id: u32,
        /// Device-local EventID.
        event_id: u32,
        /// Target physical LPI INTID (`>= 8192`).
        pintid: u32,
        /// Target Collection ID.
        icid: u16,
    },
    /// `MAPI`: identity-map `(device_id, event_id)` to `(pintid = event_id, icid)`.
    Mapi {
        /// Originating DeviceID.
        device_id: u32,
        /// Device-local EventID (also used as `pINTID`, must be `>= 8192`).
        event_id: u32,
        /// Target Collection ID.
        icid: u16,
    },
    /// `INT`: trigger LPI mapped to `(device_id, event_id)`.
    Int {
        /// Originating DeviceID.
        device_id: u32,
        /// Device-local EventID.
        event_id: u32,
    },
    /// `INV`: reload LPI configuration from `GICR_PROPBASER` for `(device_id, event_id)`.
    Inv {
        /// Originating DeviceID.
        device_id: u32,
        /// Device-local EventID.
        event_id: u32,
    },
    /// `INVALL`: reload all LPI configurations from `GICR_PROPBASER` for collection `icid`.
    Invall {
        /// Target Collection ID.
        icid: u16,
    },
    /// `CLEAR`: clear pending LPI state for `(device_id, event_id)`.
    Clear {
        /// Originating DeviceID.
        device_id: u32,
        /// Device-local EventID.
        event_id: u32,
    },
    /// `DISCARD`: clear pending LPI and remove `(device_id, event_id)` ITT mapping.
    Discard {
        /// Originating DeviceID.
        device_id: u32,
        /// Device-local EventID.
        event_id: u32,
    },
    /// `SYNC`: synchronization barrier for target redistributor `rd_base`.
    Sync {
        /// Target Redistributor identifier or base (`dw2[51:16]`).
        rd_base: u64,
    },
}

impl ItsCommand {
    /// Encode this command into its architectural 32-byte little-endian wire layout.
    #[must_use]
    pub const fn to_bytes(self) -> [u8; ITS_CMD_SIZE] {
        let (dw0, dw1, dw2, dw3): (u64, u64, u64, u64) = match self {
            Self::Mapd {
                device_id,
                size,
                itt_addr,
                valid,
            } => (
                (ITS_CMD_MAPD as u64) | ((device_id as u64) << 32),
                (size & 0x1f) as u64,
                (itt_addr & 0x000f_ffff_ffff_ff00) | if valid { 1u64 << 63 } else { 0 },
                0,
            ),
            Self::Mapc {
                icid,
                rd_base,
                valid,
            } => (
                ITS_CMD_MAPC as u64,
                0,
                (icid as u64)
                    | ((rd_base & 0x000f_ffff_ffff) << 16)
                    | if valid { 1u64 << 63 } else { 0 },
                0,
            ),
            Self::Mapti {
                device_id,
                event_id,
                pintid,
                icid,
            } => (
                (ITS_CMD_MAPTI as u64) | ((device_id as u64) << 32),
                (event_id as u64) | ((pintid as u64) << 32),
                icid as u64,
                0,
            ),
            Self::Mapi {
                device_id,
                event_id,
                icid,
            } => (
                (ITS_CMD_MAPI as u64) | ((device_id as u64) << 32),
                event_id as u64,
                icid as u64,
                0,
            ),
            Self::Int {
                device_id,
                event_id,
            } => (
                (ITS_CMD_INT as u64) | ((device_id as u64) << 32),
                event_id as u64,
                0,
                0,
            ),
            Self::Inv {
                device_id,
                event_id,
            } => (
                (ITS_CMD_INV as u64) | ((device_id as u64) << 32),
                event_id as u64,
                0,
                0,
            ),
            Self::Invall { icid } => (ITS_CMD_INVALL as u64, 0, icid as u64, 0),
            Self::Clear {
                device_id,
                event_id,
            } => (
                (ITS_CMD_CLEAR as u64) | ((device_id as u64) << 32),
                event_id as u64,
                0,
                0,
            ),
            Self::Discard {
                device_id,
                event_id,
            } => (
                (ITS_CMD_DISCARD as u64) | ((device_id as u64) << 32),
                event_id as u64,
                0,
                0,
            ),
            Self::Sync { rd_base } => (
                ITS_CMD_SYNC as u64,
                0,
                (rd_base & 0x000f_ffff_ffff) << 16,
                0,
            ),
        };
        let b0 = dw0.to_le_bytes();
        let b1 = dw1.to_le_bytes();
        let b2 = dw2.to_le_bytes();
        let b3 = dw3.to_le_bytes();
        [
            b0[0], b0[1], b0[2], b0[3], b0[4], b0[5], b0[6], b0[7], b1[0], b1[1], b1[2], b1[3],
            b1[4], b1[5], b1[6], b1[7], b2[0], b2[1], b2[2], b2[3], b2[4], b2[5], b2[6], b2[7],
            b3[0], b3[1], b3[2], b3[3], b3[4], b3[5], b3[6], b3[7],
        ]
    }

    /// Decode a 32-byte little-endian ITS command queue entry.
    #[must_use]
    pub const fn from_bytes(raw: &[u8; ITS_CMD_SIZE]) -> Option<Self> {
        let dw0 = u64::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]);
        let dw1 = u64::from_le_bytes([
            raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
        ]);
        let dw2 = u64::from_le_bytes([
            raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
        ]);
        let op = (dw0 & 0xff) as u8;
        let device_id = (dw0 >> 32) as u32;
        let event_id = dw1 as u32;
        let pintid = (dw1 >> 32) as u32;
        let icid = (dw2 & 0xffff) as u16;
        let rd_base = (dw2 >> 16) & 0x000f_ffff_ffff;
        let valid = (dw2 >> 63) != 0;
        match op {
            ITS_CMD_MAPD => Some(Self::Mapd {
                device_id,
                size: (dw1 & 0x1f) as u8,
                itt_addr: dw2 & 0x000f_ffff_ffff_ff00,
                valid,
            }),
            ITS_CMD_MAPC => Some(Self::Mapc {
                icid,
                rd_base,
                valid,
            }),
            ITS_CMD_MAPTI => Some(Self::Mapti {
                device_id,
                event_id,
                pintid,
                icid,
            }),
            ITS_CMD_MAPI => Some(Self::Mapi {
                device_id,
                event_id,
                icid,
            }),
            ITS_CMD_INT => Some(Self::Int {
                device_id,
                event_id,
            }),
            ITS_CMD_INV => Some(Self::Inv {
                device_id,
                event_id,
            }),
            ITS_CMD_INVALL => Some(Self::Invall { icid }),
            ITS_CMD_CLEAR => Some(Self::Clear {
                device_id,
                event_id,
            }),
            ITS_CMD_DISCARD => Some(Self::Discard {
                device_id,
                event_id,
            }),
            ITS_CMD_SYNC => Some(Self::Sync { rd_base }),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ItsState {
    ctlr: u32,
    cbaser: u64,
    cwriter: u64,
    creadr: u64,
    baser: [u64; GITS_BASER_COUNT],
    devices: BTreeMap<u32, ItsDeviceEntry>,
    collections: BTreeMap<u16, u64>,
    sync_count: u64,
    commands_processed: u64,
    delivered_lpis: u64,
    dropped_msis: u64,
    #[serde(skip)]
    redistributors: BTreeMap<u64, GicV3>,
}

impl Default for ItsState {
    fn default() -> Self {
        let mut baser = [0u64; GITS_BASER_COUNT];
        // BASER0: Device Table (type=1, entry_size=7 => 8 bytes).
        baser[0] = (GITS_BASER_TYPE_DEVICE << GITS_BASER_TYPE_SHIFT) | (7u64 << 48);
        // BASER1: Collection Table (type=4, entry_size=7 => 8 bytes).
        baser[1] = (GITS_BASER_TYPE_COLLECTION << GITS_BASER_TYPE_SHIFT) | (7u64 << 48);
        Self {
            ctlr: 0,
            cbaser: 0,
            cwriter: 0,
            creadr: 0,
            baser,
            devices: BTreeMap::new(),
            collections: BTreeMap::new(),
            sync_count: 0,
            commands_processed: 0,
            delivered_lpis: 0,
            dropped_msis: 0,
            redistributors: BTreeMap::new(),
        }
    }
}

impl ItsState {
    fn resolve_target(&self, rd_base: u64) -> Option<GicV3> {
        if let Some(gic) = self.redistributors.get(&rd_base) {
            return Some(gic.clone());
        }
        if let Some(shifted) = rd_base.checked_shl(16)
            && let Some(gic) = self.redistributors.get(&shifted)
        {
            return Some(gic.clone());
        }
        if let Some(gic) = self.redistributors.get(&(rd_base >> 16)) {
            return Some(gic.clone());
        }
        None
    }

    fn lookup_mapping(&self, device_id: u32, event_id: u32) -> Option<(u32, u64)> {
        let dev = self.devices.get(&device_id)?;
        let limit = 1u64.checked_shl(u32::from(dev.id_bits)).unwrap_or(u64::MAX);
        if u64::from(event_id) >= limit {
            return None;
        }
        let itt = dev.itt.get(&event_id)?;
        let rd_base = *self.collections.get(&itt.icid)?;
        Some((itt.pintid, rd_base))
    }

    fn deliver_lpi(
        &mut self,
        device_id: u32,
        event_id: u32,
        mem: Option<&mut dyn PhysMem>,
    ) -> Result<Option<u32>, BusError> {
        if (self.ctlr & GITS_CTLR_ENABLED) == 0 {
            self.dropped_msis = self.dropped_msis.saturating_add(1);
            return Ok(None);
        }
        let Some((pintid, rd_base)) = self.lookup_mapping(device_id, event_id) else {
            self.dropped_msis = self.dropped_msis.saturating_add(1);
            return Ok(None);
        };
        if pintid < GICV3_LPI_MIN_INTID {
            self.dropped_msis = self.dropped_msis.saturating_add(1);
            return Ok(None);
        }
        let Some(gic) = self.resolve_target(rd_base) else {
            self.dropped_msis = self.dropped_msis.saturating_add(1);
            return Ok(None);
        };
        if let Some(phys) = mem {
            if gic.lpi_config(pintid)? == 0 && (gic.gicr_propbaser()? & CBASER_ADDR_MASK) != 0 {
                gic.sync_lpi_config_from_mem(pintid, phys)?;
            }
            update_pendbaser_bit(&gic, pintid, true, phys);
        }
        gic.set_lpi_pending(pintid)?;
        self.delivered_lpis = self.delivered_lpis.saturating_add(1);
        Ok(Some(pintid))
    }

    fn execute_command(&mut self, cmd: ItsCommand, mem: &mut dyn PhysMem) -> Result<(), BusError> {
        match cmd {
            ItsCommand::Mapd {
                device_id,
                size,
                itt_addr,
                valid,
            } => {
                if valid {
                    if self.devices.len() < MAX_ITS_DEVICES || self.devices.contains_key(&device_id)
                    {
                        let existing_itt = self
                            .devices
                            .get(&device_id)
                            .filter(|d| d.itt_addr == itt_addr)
                            .map(|d| d.itt.clone())
                            .unwrap_or_default();
                        let _prev = self.devices.insert(
                            device_id,
                            ItsDeviceEntry {
                                itt_addr,
                                id_bits: size.min(31) + 1,
                                itt: existing_itt,
                            },
                        );
                    }
                } else {
                    let _removed = self.devices.remove(&device_id);
                }
            }
            ItsCommand::Mapc {
                icid,
                rd_base,
                valid,
            } => {
                if valid {
                    if self.collections.len() < MAX_ITS_COLLECTIONS
                        || self.collections.contains_key(&icid)
                    {
                        let _prev = self.collections.insert(icid, rd_base);
                    }
                } else {
                    let _removed = self.collections.remove(&icid);
                }
            }
            ItsCommand::Mapti {
                device_id,
                event_id,
                pintid,
                icid,
            } => {
                if pintid >= GICV3_LPI_MIN_INTID
                    && let Some(dev) = self.devices.get_mut(&device_id)
                {
                    let limit = 1u64.checked_shl(u32::from(dev.id_bits)).unwrap_or(u64::MAX);
                    if u64::from(event_id) < limit
                        && (dev.itt.len() < MAX_ITT_PER_DEVICE || dev.itt.contains_key(&event_id))
                    {
                        let _prev = dev.itt.insert(event_id, ItsIttEntry { pintid, icid });
                    }
                }
            }
            ItsCommand::Mapi {
                device_id,
                event_id,
                icid,
            } => {
                if event_id >= GICV3_LPI_MIN_INTID
                    && let Some(dev) = self.devices.get_mut(&device_id)
                {
                    let limit = 1u64.checked_shl(u32::from(dev.id_bits)).unwrap_or(u64::MAX);
                    if u64::from(event_id) < limit
                        && (dev.itt.len() < MAX_ITT_PER_DEVICE || dev.itt.contains_key(&event_id))
                    {
                        let _prev = dev.itt.insert(
                            event_id,
                            ItsIttEntry {
                                pintid: event_id,
                                icid,
                            },
                        );
                    }
                }
            }
            ItsCommand::Int {
                device_id,
                event_id,
            } => {
                let _delivered = self.deliver_lpi(device_id, event_id, Some(mem))?;
            }
            ItsCommand::Inv {
                device_id,
                event_id,
            } => {
                if let Some((pintid, rd_base)) = self.lookup_mapping(device_id, event_id)
                    && let Some(gic) = self.resolve_target(rd_base)
                {
                    gic.sync_lpi_config_from_mem(pintid, mem)?;
                }
            }
            ItsCommand::Invall { icid } => {
                if let Some(&rd_base) = self.collections.get(&icid)
                    && let Some(gic) = self.resolve_target(rd_base)
                {
                    let mut mapped_lpis = Vec::new();
                    for dev in self.devices.values() {
                        for entry in dev.itt.values() {
                            if entry.icid == icid {
                                mapped_lpis.push(entry.pintid);
                            }
                        }
                    }
                    for pintid in mapped_lpis {
                        gic.sync_lpi_config_from_mem(pintid, mem)?;
                    }
                    gic.sync_all_lpis_from_mem(mem)?;
                }
            }
            ItsCommand::Clear {
                device_id,
                event_id,
            } => {
                if let Some((pintid, rd_base)) = self.lookup_mapping(device_id, event_id)
                    && let Some(gic) = self.resolve_target(rd_base)
                {
                    gic.clear_lpi_pending(pintid)?;
                    update_pendbaser_bit(&gic, pintid, false, mem);
                }
            }
            ItsCommand::Discard {
                device_id,
                event_id,
            } => {
                if let Some((pintid, rd_base)) = self.lookup_mapping(device_id, event_id)
                    && let Some(gic) = self.resolve_target(rd_base)
                {
                    gic.clear_lpi_pending(pintid)?;
                    update_pendbaser_bit(&gic, pintid, false, mem);
                }
                if let Some(dev) = self.devices.get_mut(&device_id) {
                    let _removed = dev.itt.remove(&event_id);
                }
            }
            ItsCommand::Sync { rd_base: _ } => {
                self.sync_count = self.sync_count.saturating_add(1);
            }
        }
        Ok(())
    }

    fn read_u64_reg(&self, offset: u64) -> u64 {
        match offset {
            GITS_CTLR => {
                let quiescent = if self.creadr == self.cwriter {
                    GITS_CTLR_QUIESCENT
                } else {
                    0
                };
                u64::from((self.ctlr & GITS_CTLR_ENABLED) | quiescent)
            }
            GITS_IIDR => u64::from(GITS_IIDR_VAL),
            GITS_TYPER => GITS_TYPER_VAL,
            GITS_CBASER => self.cbaser,
            GITS_CWRITER => self.cwriter,
            GITS_CREADR => self.creadr,
            GITS_PIDR2 => u64::from(GITS_PIDR2_VAL),
            o if (GITS_BASER_BASE..GITS_BASER_BASE + (GITS_BASER_COUNT as u64) * 8)
                .contains(&o) =>
            {
                let idx = ((o - GITS_BASER_BASE) / 8) as usize;
                self.baser.get(idx).copied().unwrap_or(0)
            }
            _ => 0,
        }
    }

    fn write_reg_slice(&mut self, offset: u64, data: &[u8]) {
        match offset {
            GITS_CTLR => {
                let val = read_le_u32(data);
                self.ctlr = val & GITS_CTLR_ENABLED;
            }
            GITS_CBASER | 0x0084 => {
                merge_u64_write(&mut self.cbaser, offset - GITS_CBASER, data);
                // Writing GITS_CBASER resets CREADR to 0 (GICv3 §12.19.5).
                self.creadr = 0;
            }
            GITS_CWRITER | 0x008c => {
                merge_u64_write(&mut self.cwriter, offset - GITS_CWRITER, data);
                self.cwriter &= CWRITER_OFFSET_MASK;
            }
            o if (GITS_BASER_BASE..GITS_BASER_BASE + (GITS_BASER_COUNT as u64) * 8)
                .contains(&o) =>
            {
                let rel = o - GITS_BASER_BASE;
                let idx = (rel / 8) as usize;
                if let Some(slot) = self.baser.get_mut(idx) {
                    let ro = *slot & BASER_RO_MASK;
                    let mut tmp = *slot;
                    merge_u64_write(&mut tmp, rel % 8, data);
                    *slot = (tmp & !BASER_RO_MASK) | ro;
                }
            }
            _ => {}
        }
    }
}

/// Shareable clean-room ARM GICv3 Interrupt Translation Service (`ITS`) peripheral.
///
/// Uses an internal `Arc<Mutex<...>>` (matching [`GicV3`]) so the same handle can be mounted on
/// a [`crate::bus::BusRouter`] and attached to a [`crate::periph::PciBus`] MSI doorbell.
#[derive(Clone, Debug)]
pub struct GicV3Its {
    name: String,
    state: Arc<Mutex<ItsState>>,
}

impl Default for GicV3Its {
    fn default() -> Self {
        Self::new("gicv3-its")
    }
}

impl GicV3Its {
    /// Construct a new [`GicV3Its`] peripheral named `name`.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            state: Arc::new(Mutex::new(ItsState::default())),
        }
    }

    fn lock(&self) -> Result<MutexGuard<'_, ItsState>, BusError> {
        self.state.lock().map_err(|err| BusError::DeviceFault {
            component: self.name.clone(),
            msg: format!("mutex poisoned: {err}"),
        })
    }

    /// Attach a target [`GicV3`] / Redistributor reachable at `rd_base` (either processor ID or
    /// 64 KiB-aligned `GICR` base address).
    pub fn attach_redistributor(&self, rd_base: u64, gic: GicV3) -> Result<(), BusError> {
        let mut st = self.lock()?;
        let _prev = st.redistributors.insert(rd_base, gic);
        Ok(())
    }

    /// Remove a previously attached target redistributor.
    pub fn detach_redistributor(&self, rd_base: u64) -> Result<Option<GicV3>, BusError> {
        Ok(self.lock()?.redistributors.remove(&rd_base))
    }

    /// Return `true` when `GITS_CTLR.Enabled` is set.
    pub fn is_enabled(&self) -> Result<bool, BusError> {
        Ok((self.lock()?.ctlr & GITS_CTLR_ENABLED) != 0)
    }

    /// Return current `GITS_CREADR` byte offset.
    pub fn creadr(&self) -> Result<u64, BusError> {
        Ok(self.lock()?.creadr)
    }

    /// Return current `GITS_CWRITER` byte offset.
    pub fn cwriter(&self) -> Result<u64, BusError> {
        Ok(self.lock()?.cwriter)
    }

    /// Return the total number of ITS commands processed.
    pub fn commands_processed(&self) -> Result<u64, BusError> {
        Ok(self.lock()?.commands_processed)
    }

    /// Return the total number of `SYNC` commands processed.
    pub fn sync_count(&self) -> Result<u64, BusError> {
        Ok(self.lock()?.sync_count)
    }

    /// Return the total number of LPIs delivered to target redistributors.
    pub fn delivered_lpis(&self) -> Result<u64, BusError> {
        Ok(self.lock()?.delivered_lpis)
    }

    /// Return the total number of MSIs dropped (disabled ITS, unmapped DeviceID/EventID/ICID).
    pub fn dropped_msis(&self) -> Result<u64, BusError> {
        Ok(self.lock()?.dropped_msis)
    }

    /// Inspect a mapped `(device_id, event_id) -> (pintid, rd_base)` route, if present.
    pub fn lookup_route(
        &self,
        device_id: u32,
        event_id: u32,
    ) -> Result<Option<(u32, u64)>, BusError> {
        Ok(self.lock()?.lookup_mapping(device_id, event_id))
    }

    /// Drain pending 32-byte ITS commands from guest physical memory `mem` (`CREADR != CWRITER`).
    pub fn process_commands(&self, mem: &mut dyn PhysMem) -> Result<usize, BusError> {
        let mut st = self.lock()?;
        if (st.ctlr & GITS_CTLR_ENABLED) == 0 || (st.cbaser & GITS_BASER_VALID) == 0 {
            return Ok(0);
        }
        let pages = (st.cbaser & 0xff) + 1;
        let queue_bytes = pages * 4096;
        if st.cwriter >= queue_bytes {
            return Ok(0);
        }
        let base_pa = st.cbaser & CBASER_ADDR_MASK;
        let mut count = 0usize;
        while st.creadr != st.cwriter && count < MAX_CMDS_PER_RUN {
            let cmd_off = st.creadr % queue_bytes;
            let addr = base_pa.checked_add(cmd_off).ok_or(BusError::Overflow {
                addr: base_pa,
                size: cmd_off,
            })?;
            let mut raw = [0u8; ITS_CMD_SIZE];
            mem.read_phys(addr, &mut raw)
                .map_err(|msg| BusError::DeviceFault {
                    component: self.name.clone(),
                    msg,
                })?;
            if let Some(cmd) = ItsCommand::from_bytes(&raw) {
                st.execute_command(cmd, mem)?;
            }
            st.creadr = (cmd_off + ITS_CMD_SIZE as u64) % queue_bytes;
            st.commands_processed = st.commands_processed.saturating_add(1);
            count += 1;
        }
        Ok(count)
    }

    /// Translate and deliver an MSI `(device_id, event_id)` without backing memory access.
    pub fn translate_msi_direct(
        &self,
        device_id: u32,
        event_id: u32,
    ) -> Result<Option<u32>, BusError> {
        self.lock()?.deliver_lpi(device_id, event_id, None)
    }

    /// Translate and deliver an MSI `(device_id, event_id)`, optionally syncing LPI config and
    /// pending table bits in `mem`.
    pub fn translate_msi(
        &self,
        device_id: u32,
        event_id: u32,
        mem: &mut dyn PhysMem,
    ) -> Result<Option<u32>, BusError> {
        self.lock()?.deliver_lpi(device_id, event_id, Some(mem))
    }
}

impl Peripheral for GicV3Its {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }

    fn size(&self) -> u64 {
        GITS_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        if offset == GITS_TRANSLATER {
            buf.fill(0);
            return Ok(());
        }
        let st = self.lock()?;
        let aligned = offset & !0x7;
        let val = if offset == GITS_CTLR || offset == GITS_IIDR || offset == GITS_PIDR2 {
            st.read_u64_reg(offset)
        } else {
            let full = st.read_u64_reg(aligned);
            full >> ((offset - aligned) * 8)
        };
        let raw = val.to_le_bytes();
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = raw.get(i).copied().unwrap_or(0);
        }
        Ok(())
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        if offset == GITS_TRANSLATER {
            let event_id = read_le_u32(data);
            let device_id = match txn.initiator {
                InitiatorId::Dma { stream_id, .. } => stream_id,
                InitiatorId::Custom(id) => id,
                InitiatorId::Cpu(_) | InitiatorId::Debug => 0,
            };
            let _delivered = self.translate_msi_direct(device_id, event_id)?;
            return Ok(());
        }
        let mut st = self.lock()?;
        st.write_reg_slice(offset, data);
        Ok(())
    }

    fn reset(&mut self) -> Result<(), BusError> {
        let mut st = self.lock()?;
        let redists = core::mem::take(&mut st.redistributors);
        *st = ItsState {
            redistributors: redists,
            ..ItsState::default()
        };
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        let st = self.lock()?;
        postcard::to_allocvec(&*st).map_err(|err| BusError::DeviceFault {
            component: self.name.clone(),
            msg: err.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (mut decoded, trailing): (ItsState, &[u8]) =
            postcard::take_from_bytes(data).map_err(|err| BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: err.to_string(),
            })?;
        if !trailing.is_empty()
            || decoded.devices.len() > MAX_ITS_DEVICES
            || decoded.collections.len() > MAX_ITS_COLLECTIONS
            || decoded
                .devices
                .values()
                .any(|d| d.itt.len() > MAX_ITT_PER_DEVICE)
        {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: "invalid GicV3Its snapshot".to_string(),
            });
        }
        let mut st = self.lock()?;
        decoded.cwriter &= CWRITER_OFFSET_MASK;
        decoded.creadr &= CWRITER_OFFSET_MASK;
        decoded.redistributors = core::mem::take(&mut st.redistributors);
        *st = decoded;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn update_pendbaser_bit(gic: &GicV3, pintid: u32, set: bool, mem: &mut dyn PhysMem) {
    let Ok(pendbaser) = gic.gicr_pendbaser() else {
        return;
    };
    let base = pendbaser & 0x000f_ffff_ffff_0000;
    if base == 0 {
        return;
    }
    let byte_off = u64::from(pintid / 8);
    let bit = 1u8 << (pintid % 8);
    let Some(addr) = base.checked_add(byte_off) else {
        return;
    };
    let mut byte = [0u8; 1];
    if mem.read_phys(addr, &mut byte).is_ok() {
        if set {
            byte[0] |= bit;
        } else {
            byte[0] &= !bit;
        }
        let _ignored = mem.write_phys(addr, &byte);
    }
}

fn read_le_u32(data: &[u8]) -> u32 {
    let mut raw = [0u8; 4];
    for (i, &b) in data.iter().take(4).enumerate() {
        raw[i] = b;
    }
    u32::from_le_bytes(raw)
}

fn merge_u64_write(target: &mut u64, byte_off: u64, data: &[u8]) {
    let mut raw = target.to_le_bytes();
    for (i, &b) in data.iter().enumerate() {
        let idx = (byte_off as usize).saturating_add(i);
        if idx < 8 {
            raw[idx] = b;
        }
    }
    *target = u64::from_le_bytes(raw);
}

impl GicV3 {
    /// Enable or disable LPI delivery (`GICR_CTLR.EnableLPIs`).
    pub fn enable_lpis(&self, enabled: bool) -> Result<(), BusError> {
        let mut st = self.lock()?;
        if enabled {
            st.gicr_ctlr |= GICR_CTLR_ENABLE_LPIS;
        } else {
            st.gicr_ctlr &= !GICR_CTLR_ENABLE_LPIS;
        }
        self.hint.store(compute_hint(&st), Ordering::Release);
        Ok(())
    }

    /// Return `true` when `GICR_CTLR.EnableLPIs` is set.
    pub fn lpis_enabled(&self) -> Result<bool, BusError> {
        Ok((self.lock()?.gicr_ctlr & GICR_CTLR_ENABLE_LPIS) != 0)
    }

    /// Read `GICR_PROPBASER`.
    pub fn gicr_propbaser(&self) -> Result<u64, BusError> {
        Ok(self.lock()?.gicr_propbaser)
    }

    /// Write `GICR_PROPBASER`.
    pub fn set_gicr_propbaser(&self, val: u64) -> Result<(), BusError> {
        self.lock()?.gicr_propbaser = val;
        Ok(())
    }

    /// Read `GICR_PENDBASER`.
    pub fn gicr_pendbaser(&self) -> Result<u64, BusError> {
        Ok(self.lock()?.gicr_pendbaser)
    }

    /// Write `GICR_PENDBASER`.
    pub fn set_gicr_pendbaser(&self, val: u64) -> Result<(), BusError> {
        self.lock()?.gicr_pendbaser = val;
        Ok(())
    }

    /// Set cached LPI configuration byte (`bit 0 = Enable`, `bits 7:2 = Priority`) for `intid >= 8192`.
    pub fn set_lpi_config(&self, intid: u32, cfg: u8) -> Result<(), BusError> {
        if intid >= GICV3_LPI_MIN_INTID {
            let mut st = self.lock()?;
            if st.lpi_config.len() < MAX_LPI_ENTRIES || st.lpi_config.contains_key(&intid) {
                let _prev = st.lpi_config.insert(intid, cfg);
                self.hint.store(compute_hint(&st), Ordering::Release);
            }
        }
        Ok(())
    }

    /// Read cached LPI configuration byte for `intid` (`0` if unconfigured).
    pub fn lpi_config(&self, intid: u32) -> Result<u8, BusError> {
        Ok(self.lock()?.lpi_config.get(&intid).copied().unwrap_or(0))
    }

    /// Mark LPI `intid` (`>= 8192`) pending.
    pub fn set_lpi_pending(&self, intid: u32) -> Result<(), BusError> {
        if intid >= GICV3_LPI_MIN_INTID {
            let mut st = self.lock()?;
            if (st.lpi_pending.len() < MAX_LPI_ENTRIES || st.lpi_pending.contains(&intid))
                && st.lpi_pending.insert(intid)
            {
                self.hint.store(compute_hint(&st), Ordering::Release);
            }
        }
        Ok(())
    }

    /// Clear pending state for LPI `intid` (`>= 8192`).
    pub fn clear_lpi_pending(&self, intid: u32) -> Result<(), BusError> {
        if intid >= GICV3_LPI_MIN_INTID {
            let mut st = self.lock()?;
            if st.lpi_pending.remove(&intid) {
                self.hint.store(compute_hint(&st), Ordering::Release);
            }
        }
        Ok(())
    }

    /// Reload LPI `intid` configuration byte from guest `GICR_PROPBASER` memory.
    pub fn sync_lpi_config_from_mem(
        &self,
        intid: u32,
        mem: &mut dyn PhysMem,
    ) -> Result<(), BusError> {
        if intid < GICV3_LPI_MIN_INTID {
            return Ok(());
        }
        let base = self.lock()?.gicr_propbaser & LPI_BASE_MASK;
        if base == 0 {
            return Ok(());
        }
        let mut cfg = [0u8; 1];
        let addr = base.saturating_add(u64::from(intid - GICV3_LPI_MIN_INTID));
        mem.read_phys(addr, &mut cfg)
            .map_err(|msg| BusError::DeviceFault {
                component: self.name.clone(),
                msg,
            })?;
        self.set_lpi_config(intid, cfg[0])
    }

    /// Reload all cached and pending LPI configuration bytes from guest `GICR_PROPBASER` memory.
    pub fn sync_all_lpis_from_mem(&self, mem: &mut dyn PhysMem) -> Result<(), BusError> {
        let (base, ids): (u64, Vec<u32>) = {
            let st = self.lock()?;
            let mut set: BTreeSet<u32> = st.lpi_config.keys().copied().collect();
            set.extend(st.lpi_pending.iter().copied());
            (st.gicr_propbaser & LPI_BASE_MASK, set.into_iter().collect())
        };
        if base == 0 {
            return Ok(());
        }
        for intid in ids {
            self.sync_lpi_config_from_mem(intid, mem)?;
        }
        Ok(())
    }
}

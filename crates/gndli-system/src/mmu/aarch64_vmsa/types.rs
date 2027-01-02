// SPDX-License-Identifier: MIT OR Apache-2.0
//! VMSAv8-64 granule geometry, fault syndrome helpers, and `TCR_EL1`/`VTCR_EL2` encoders split
//! from `aarch64_vmsa/mod.rs` to keep every module well below `1,200` LOC.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::mmu::{TranslationFault, TranslationFaultKind};
use crate::trust::SecurityState;

const FSC_LEVEL_MASK: u8 = 0x3;
/// Fault-class prefix for AArch64 Translation faults (`0x04..=0x07`).
pub(crate) const FSC_TRANSLATION_BASE: u8 = 0x04;
/// Fault-class prefix for AArch64 Access Flag faults (`0x08..=0x0b`).
pub(crate) const FSC_ACCESS_FLAG_BASE: u8 = 0x08;
const FSC_PERMISSION_BASE: u8 = 0x0c;
const FSC_SYNC_EXT_ABORT: u8 = 0x10;
const FSC_SYNC_EXT_ABORT_PTW_BASE: u8 = 0x14;
/// Mask extracting the 4-bit fault-class prefix of a 6-bit AArch64 `DFSC`/`IFSC`.
pub(crate) const FSC_CLASS_MASK: u8 = 0x3c;
/// Fault-class prefix for AArch64 Permission faults (`0x0c..=0x0f`).
pub(crate) const FSC_CLASS_PERMISSION: u8 = FSC_PERMISSION_BASE;

/// Encode a [`TranslationFaultKind`] and lookup level into an AArch64 6-bit `DFSC`/`IFSC`.
#[must_use]
pub(crate) const fn a64_fault_fsc(kind: TranslationFaultKind, level: u8) -> u8 {
    let lvl = level & FSC_LEVEL_MASK;
    match kind {
        TranslationFaultKind::AddressSize => lvl,
        TranslationFaultKind::NonCanonical => FSC_TRANSLATION_BASE,
        TranslationFaultKind::TranslationLevel(l) => FSC_TRANSLATION_BASE | (l & FSC_LEVEL_MASK),
        TranslationFaultKind::AccessFlag => FSC_ACCESS_FLAG_BASE | lvl,
        TranslationFaultKind::PermissionDenied
        | TranslationFaultKind::SecurityViolation
        | TranslationFaultKind::PmpFault
        | TranslationFaultKind::Disabled => FSC_PERMISSION_BASE | lvl,
        TranslationFaultKind::ExternalAbort => FSC_SYNC_EXT_ABORT,
        TranslationFaultKind::ReservedBit
        | TranslationFaultKind::MisalignedSuperpage
        | TranslationFaultKind::Stage2Fault => FSC_TRANSLATION_BASE | lvl,
    }
}

/// Detailed VMSAv8-64 translation fault preserving Stage-2 `FSC`, `S1PTW`, and faulting IPA
/// without altering the public [`TranslationFault`] wire format.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct A64TranslateFault {
    pub(crate) fault: TranslationFault,
    pub(crate) fsc: u8,
    pub(crate) s1ptw: bool,
    pub(crate) fipa: Option<u64>,
}

impl A64TranslateFault {
    pub(crate) fn s1(fault: TranslationFault) -> Self {
        let fsc = a64_fault_fsc(fault.kind, fault.level);
        Self {
            fault,
            fsc,
            s1ptw: false,
            fipa: None,
        }
    }

    pub(crate) fn s2_walk(fault: TranslationFault, fipa: u64) -> Self {
        let fsc = match fault.kind {
            TranslationFaultKind::ExternalAbort => {
                FSC_SYNC_EXT_ABORT_PTW_BASE | (fault.level & FSC_LEVEL_MASK)
            }
            other => a64_fault_fsc(other, fault.level),
        };
        Self {
            fault,
            fsc,
            s1ptw: false,
            fipa: Some(fipa),
        }
    }

    pub(crate) fn s2_perm(vaddr: u64, fipa: u64, level: u8, s1ptw: bool, detail: String) -> Self {
        Self {
            fault: TranslationFault::s2(vaddr, TranslationFaultKind::Stage2Fault, level, detail),
            fsc: FSC_PERMISSION_BASE | (level & FSC_LEVEL_MASK),
            s1ptw,
            fipa: Some(fipa),
        }
    }
}

/// Detailed VMSAv8-64 `AT_*` translation outcome preserving Stage-1 memory attributes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct A64AtResult {
    pub(crate) paddr: u64,
    pub(crate) security: SecurityState,
    pub(crate) attr_indx: u8,
    pub(crate) sh: u8,
}

/// Supported VMSAv8-64 translation granule sizes.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum Granule {
    /// 4 KiB granule (`page_shift = 12`, `stride = 9`).
    #[default]
    Kb4,
    /// 16 KiB granule (`page_shift = 14`, `stride = 11`).
    Kb16,
    /// 64 KiB granule (`page_shift = 16`, `stride = 13`).
    Kb64,
}

impl Granule {
    /// Log2 of the leaf page size in bytes.
    #[must_use]
    pub const fn page_shift(self) -> u32 {
        match self {
            Self::Kb4 => 12,
            Self::Kb16 => 14,
            Self::Kb64 => 16,
        }
    }

    /// Number of VA index bits resolved per translation table level.
    #[must_use]
    pub const fn stride(self) -> u32 {
        self.page_shift() - 3
    }

    /// Leaf page size in bytes.
    #[must_use]
    pub const fn page_size(self) -> u64 {
        1u64 << self.page_shift()
    }

    /// Bit shift for a descriptor at translation level `level` (`0..=3`).
    #[must_use]
    pub const fn level_shift(self, level: u8) -> u32 {
        self.page_shift() + ((3 - level) as u32) * self.stride()
    }

    /// Block/page size mapped by a leaf at `level`.
    #[must_use]
    pub const fn level_size(self, level: u8) -> u64 {
        1u64 << self.level_shift(level)
    }

    /// Return `true` if block descriptors (`desc[1:0] == 0b01`) are architecturally legal at `level`.
    #[must_use]
    pub const fn allows_block(self, level: u8) -> bool {
        match self {
            Self::Kb4 => level == 1 || level == 2,
            Self::Kb16 | Self::Kb64 => level == 2,
        }
    }

    /// Compute Stage-1 initial lookup level for `txsz` (`va_bits = 64 - txsz`).
    #[must_use]
    pub const fn start_level(self, txsz: u8) -> Option<u8> {
        if txsz < 16 || txsz > 39 {
            return None;
        }
        let va_bits = 64 - txsz as u32;
        let ps = self.page_shift();
        let st = self.stride();
        let mut level = 3u8;
        loop {
            let resolved = ps + ((4 - level) as u32) * st;
            if va_bits <= resolved {
                return Some(level);
            }
            if level == 0 {
                return None;
            }
            level -= 1;
        }
    }

    /// Decode `TCR_EL1.TG0` (`[15:14]`).
    #[must_use]
    pub const fn from_tg0(tg0: u64) -> Option<Self> {
        match tg0 & 0b11 {
            0b00 => Some(Self::Kb4),
            0b01 => Some(Self::Kb64),
            0b10 => Some(Self::Kb16),
            _ => None,
        }
    }

    /// Decode `TCR_EL1.TG1` (`[31:30]`).
    #[must_use]
    pub const fn from_tg1(tg1: u64) -> Option<Self> {
        match tg1 & 0b11 {
            0b01 => Some(Self::Kb16),
            0b10 => Some(Self::Kb4),
            0b11 => Some(Self::Kb64),
            _ => None,
        }
    }
}

/// Encode `TCR_EL1` `T0SZ`, `TG0`, `T1SZ`, and `TG1` fields.
#[must_use]
pub const fn encode_tcr_el1(t0sz: u8, tg0: Granule, t1sz: u8, tg1: Granule) -> u64 {
    let tg0_bits: u64 = match tg0 {
        Granule::Kb4 => 0b00,
        Granule::Kb64 => 0b01,
        Granule::Kb16 => 0b10,
    };
    let tg1_bits: u64 = match tg1 {
        Granule::Kb16 => 0b01,
        Granule::Kb4 => 0b10,
        Granule::Kb64 => 0b11,
    };
    (t0sz as u64 & 0x3f) | (tg0_bits << 14) | ((t1sz as u64 & 0x3f) << 16) | (tg1_bits << 30)
}

/// Encode `VTCR_EL2` `T0SZ`, `TG0`, and `SL0` fields.
#[must_use]
pub const fn encode_vtcr_el2(t0sz: u8, tg0: Granule, sl0: u8) -> u64 {
    let tg0_bits: u64 = match tg0 {
        Granule::Kb4 => 0b00,
        Granule::Kb64 => 0b01,
        Granule::Kb16 => 0b10,
    };
    (t0sz as u64 & 0x3f) | ((sl0 as u64 & 0b11) << 6) | (tg0_bits << 14)
}

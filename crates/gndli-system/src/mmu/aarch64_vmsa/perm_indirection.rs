//! Clean-room Stage-1 indirect permission tables for [`super::Aarch64Vmsa`]
//! (ARMv8.9 `FEAT_PIE` `PIR_EL1`/`PIRE0_EL1` and custom `{UXN, PXN, AP[2:1]}` tables).

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// Effective EL1 and EL0 access permissions for one entry of a 16-slot Stage-1 permission
/// indirection table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stage1PermEntry {
    /// Privileged (EL1) read access permitted.
    pub read_el1: bool,
    /// Privileged (EL1) write access permitted.
    pub write_el1: bool,
    /// Privileged (EL1) instruction fetch permitted.
    pub exec_el1: bool,
    /// Unprivileged (EL0) read access permitted.
    pub read_el0: bool,
    /// Unprivileged (EL0) write access permitted.
    pub write_el0: bool,
    /// Unprivileged (EL0) instruction fetch permitted.
    pub exec_el0: bool,
}

impl Stage1PermEntry {
    /// Full privileged read/write/execute, no unprivileged access.
    pub const EL1_RWX: Self = Self {
        read_el1: true,
        write_el1: true,
        exec_el1: true,
        read_el0: false,
        write_el0: false,
        exec_el0: false,
    };
}

/// Bit-extraction layout mapping a 64-bit Stage-1 leaf descriptor into a 4-bit permission-table
/// index (`0..=15`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum A64PermIndexLayout {
    /// Standard ARMv8.9 `FEAT_PIE` (`PIIndex = {PTE[54] (UXN), PTE[53] (PXN), PTE[51] (DBM), PTE[6] (AP[1])}`).
    #[default]
    Armv89Pie,
    /// Custom `[bit3, bit2, bit1, bit0]` descriptor bit positions (`0..=63`) forming the 4-bit
    /// permission-table index (MSB to LSB).
    BitPositions([u8; 4]),
}

impl A64PermIndexLayout {
    /// Extract the 4-bit permission-table index (`0..=15`) from Stage-1 leaf descriptor `desc`.
    #[inline]
    #[must_use]
    pub const fn extract_index(self, desc: u64) -> usize {
        let [s3, s2, s1, s0] = match self {
            Self::Armv89Pie => [54, 53, 51, 6],
            Self::BitPositions(bits) => bits,
        };
        let b3 = ((desc >> (s3 & 63)) & 1) as usize;
        let b2 = ((desc >> (s2 & 63)) & 1) as usize;
        let b1 = ((desc >> (s1 & 63)) & 1) as usize;
        let b0 = ((desc >> (s0 & 63)) & 1) as usize;
        (b3 << 3) | (b2 << 2) | (b1 << 1) | b0
    }
}

/// 16-entry Stage-1 permission indirection table attached to [`super::Aarch64Vmsa`].
///
/// When installed on `Aarch64Vmsa`, Stage-1 leaf permissions are resolved from `entries[idx]`
/// instead of legacy `AP[2:1]`/`PXN`/`UXN` bits, and hierarchical table restrictions
/// (`APTable`/`PXNTable`/`UXNTable`) are ignored per ARMv8.9 `FEAT_PIE` semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct A64Stage1PermIndirection {
    /// Leaf-descriptor bit layout selecting one of the 16 entries.
    pub layout: A64PermIndexLayout,
    /// Effective EL1/EL0 permissions for indices `0..=15`.
    pub entries: [Stage1PermEntry; 16],
}

impl A64Stage1PermIndirection {
    /// Decode standard ARMv8.9 `FEAT_PIE` `PIR_EL1` (EL1) and `PIRE0_EL1` (EL0) 64-bit registers
    /// (16 packed 4-bit permission fields each) into an [`A64Stage1PermIndirection`].
    #[must_use]
    pub const fn from_armv89_pir(pir_el1: u64, pire0_el1: u64) -> Self {
        let mut entries = [Stage1PermEntry {
            read_el1: false,
            write_el1: false,
            exec_el1: false,
            read_el0: false,
            write_el0: false,
            exec_el0: false,
        }; 16];
        let mut idx = 0usize;
        while idx < 16 {
            let p1 = decode_armv89_pie_nibble(((pir_el1 >> (idx * 4)) & 0xf) as u8);
            let p0 = decode_armv89_pie_nibble(((pire0_el1 >> (idx * 4)) & 0xf) as u8);
            entries[idx] = Stage1PermEntry {
                read_el1: p1.read,
                write_el1: p1.write,
                exec_el1: p1.exec,
                read_el0: p0.read,
                write_el0: p0.write,
                exec_el0: p0.exec,
            };
            idx += 1;
        }
        Self {
            layout: A64PermIndexLayout::Armv89Pie,
            entries,
        }
    }

    /// Resolve the effective [`Stage1PermEntry`] for Stage-1 leaf descriptor `desc`.
    #[inline]
    #[must_use]
    pub const fn resolve(&self, desc: u64) -> Stage1PermEntry {
        self.entries[self.layout.extract_index(desc)]
    }
}

#[derive(Clone, Copy)]
struct PieRwx {
    read: bool,
    write: bool,
    exec: bool,
}

const fn decode_armv89_pie_nibble(nibble: u8) -> PieRwx {
    match nibble & 0xf {
        0b0001 | 0b1000 | 0b1001 => PieRwx {
            read: true,
            write: false,
            exec: false,
        },
        0b0010 => PieRwx {
            read: false,
            write: false,
            exec: true,
        },
        0b0011 | 0b1010 | 0b1011 => PieRwx {
            read: true,
            write: false,
            exec: true,
        },
        0b0101 | 0b1100 | 0b1101 => PieRwx {
            read: true,
            write: true,
            exec: false,
        },
        0b0110 | 0b0111 | 0b1110 | 0b1111 => PieRwx {
            read: true,
            write: true,
            exec: true,
        },
        _ => PieRwx {
            read: false,
            write: false,
            exec: false,
        },
    }
}

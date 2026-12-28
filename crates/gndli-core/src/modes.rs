//! Shared strongly typed execution, MMU, shadow-tag, and source-mount descriptors.
//!
//! Centralizes small cross-layer types required by `G18` (per-mode `SoftMmu` / `CompactBlockKey`),
//! `G23` (inline atomic shadow tags), and `G30` (reversible `SourceMount`) in Layer 0.

use core::fmt;

use serde::{Deserialize, Serialize};

use crate::error::ProgramError;

/// Single-source-of-truth count of distinct MMU translation/privilege modes.
pub const NB_MMU_MODES: usize = 16;

/// Validated MMU translation/privilege mode identifier in `0..16` ([`NB_MMU_MODES`]).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[repr(transparent)]
#[serde(try_from = "u8")]
pub struct MmuMode(pub u8);

impl MmuMode {
    /// Non-secure user / unprivileged mode (`EL0`, ring 3, U-mode).
    pub const USER: Self = Self(0);
    /// Non-secure kernel / supervisor mode (`EL1`, ring 0, S-mode).
    pub const KERNEL: Self = Self(1);
    /// Hypervisor mode (`EL2`, HS-mode).
    pub const HYP: Self = Self(2);
    /// Secure user mode (`S-EL0`).
    pub const SECURE_USER: Self = Self(4);
    /// Secure kernel / monitor mode (`S-EL1`, `EL3` legacy secure).
    pub const SECURE_KERNEL: Self = Self(5);
    /// Root / realm-monitor world mode (`EL3` RME).
    pub const ROOT: Self = Self(6);

    /// Construct a validated [`MmuMode`], rejecting values `>= NB_MMU_MODES`.
    pub const fn new(raw: u8) -> Result<Self, ProgramError> {
        if (raw as usize) >= NB_MMU_MODES {
            return Err(ProgramError::InvalidMmuMode(raw));
        }
        Ok(Self(raw))
    }

    /// Return `true` if the raw inner mode fits within `0..NB_MMU_MODES`.
    #[must_use]
    pub const fn is_valid(self) -> bool {
        (self.0 as usize) < NB_MMU_MODES
    }

    /// Validate an existing [`MmuMode`] whose public inner field may have been constructed directly.
    pub const fn validate(self) -> Result<Self, ProgramError> {
        Self::new(self.0)
    }

    /// Return the underlying raw `u8` mode identifier.
    #[must_use]
    pub const fn raw(self) -> u8 {
        self.0
    }

    /// Return the mode as a `usize` array index.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl TryFrom<u8> for MmuMode {
    type Error = ProgramError;

    fn try_from(raw: u8) -> Result<Self, Self::Error> {
        Self::new(raw)
    }
}

impl fmt::Display for MmuMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "mmu{}", self.0)
    }
}

/// 4 KiB-aligned guest virtual page address (`va & !0xFFF == va`).
///
/// Prevents mixing page-aligned virtual addresses with shifted page-frame numbers
/// (`va >> 12`) across TLB shootdowns and invalidation APIs.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[repr(transparent)]
#[serde(try_from = "u64")]
pub struct AlignedVpn(pub u64);

impl AlignedVpn {
    /// Page-offset bit width for the canonical 4 KiB granule.
    pub const PAGE_SHIFT: u32 = 12;
    /// Canonical 4 KiB page size in bytes.
    pub const PAGE_SIZE: u64 = 1 << Self::PAGE_SHIFT;
    /// Bitmask clearing the low 12 page-offset bits.
    pub const PAGE_MASK: u64 = !(Self::PAGE_SIZE - 1);

    /// Construct an [`AlignedVpn`], rejecting addresses with any low 12 bits set.
    pub const fn new(va: u64) -> Result<Self, ProgramError> {
        if (va & Self::PAGE_MASK) != va {
            return Err(ProgramError::UnalignedVpn(va));
        }
        Ok(Self(va))
    }

    /// Construct an [`AlignedVpn`] by masking off the low 12 bits of `va`.
    #[must_use]
    pub const fn from_va(va: u64) -> Self {
        Self(va & Self::PAGE_MASK)
    }

    /// Construct an [`AlignedVpn`] from a shifted 4 KiB page number (`pfn << 12`).
    ///
    /// Silently truncates any non-zero bits in the upper 12 bits (`pfn >> 52`).
    /// Use [`Self::checked_from_pfn`] when overflow must be rejected.
    #[must_use]
    pub const fn from_pfn(pfn: u64) -> Self {
        Self(pfn << Self::PAGE_SHIFT)
    }

    /// Construct an [`AlignedVpn`] from a shifted 4 KiB page number, returning
    /// `None` if `pfn << 12` would overflow `u64` (i.e., `pfn > (u64::MAX >> 12)`).
    #[must_use]
    pub const fn checked_from_pfn(pfn: u64) -> Option<Self> {
        if pfn > (u64::MAX >> Self::PAGE_SHIFT) {
            None
        } else {
            Some(Self(pfn << Self::PAGE_SHIFT))
        }
    }

    /// Return `true` if the inner value has all low 12 bits cleared.
    #[must_use]
    pub const fn is_aligned(self) -> bool {
        (self.0 & Self::PAGE_MASK) == self.0
    }

    /// Return the 4 KiB-aligned guest virtual address (`va & !0xFFF`).
    #[must_use]
    pub const fn as_va(self) -> u64 {
        self.0
    }

    /// Return the shifted 4 KiB page number (`va >> 12`).
    #[must_use]
    pub const fn pfn(self) -> u64 {
        self.0 >> Self::PAGE_SHIFT
    }
}

impl TryFrom<u64> for AlignedVpn {
    type Error = ProgramError;

    fn try_from(va: u64) -> Result<Self, Self::Error> {
        Self::new(va)
    }
}

impl fmt::Display for AlignedVpn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:#x}", self.0)
    }
}

/// Power-of-two alignment encoded explicitly as its base-2 logarithm (`0..64`).
///
/// Prevents bytes-vs-`log2` confusion in memory attributes and section descriptors.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[repr(transparent)]
#[serde(try_from = "u8")]
pub struct AlignLog2(pub u8);

impl AlignLog2 {
    /// Maximum representable alignment exponent for `u64` byte counts (`1 << 63`).
    pub const MAX: u8 = 63;

    /// Construct a validated [`AlignLog2`], rejecting exponents `> 63`.
    pub const fn new(log2: u8) -> Result<Self, ProgramError> {
        if log2 > Self::MAX {
            return Err(ProgramError::InvalidAlignLog2(log2));
        }
        Ok(Self(log2))
    }

    /// Convert a power-of-two byte alignment into [`AlignLog2`], returning `None`
    /// for `0` or non-power-of-two values.
    #[must_use]
    pub const fn from_bytes(bytes: u64) -> Option<Self> {
        if bytes.is_power_of_two() {
            Some(Self(bytes.trailing_zeros() as u8))
        } else {
            None
        }
    }

    /// Return the alignment in bytes (`1u64 << self.0`), or `0` if `self.0 >= 64`.
    #[must_use]
    pub const fn to_bytes(self) -> u64 {
        if self.0 < 64 { 1u64 << self.0 } else { 0 }
    }
}

impl TryFrom<u8> for AlignLog2 {
    type Error = ProgramError;

    fn try_from(log2: u8) -> Result<Self, Self::Error> {
        Self::new(log2)
    }
}

/// Operating mode of the unified inline shadow-tag plane (`G23`).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[repr(u8)]
pub enum ShadowTagMode {
    /// Shadow propagation disabled (zero runtime overhead fast path).
    #[default]
    Off = 0,
    /// Bit-exact 1:1 shadow tracking (MSan / bit-level taint).
    BitExact = 1,
    /// Compact 32-bit label DAG identifiers (`ShadowLabelDag`).
    LabelU32 = 2,
    /// Symbolic expression identifiers for concolic escalation.
    ConcolicSymId = 3,
}

impl ShadowTagMode {
    /// Return `true` when any shadow-tag tracking mode is active.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Return the compact discriminant suitable for packing into block keys.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Decode a compact discriminant produced by [`Self::as_u8`].
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Off),
            1 => Some(Self::BitExact),
            2 => Some(Self::LabelU32),
            3 => Some(Self::ConcolicSymId),
            _ => None,
        }
    }
}

/// Provenance role assigned to an externally mounted source tree (`G30`).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum SourceRole {
    /// First-party source authored for the target binary.
    FirstParty,
    /// Vendored or external third-party dependency source.
    ThirdParty,
    /// Machine-generated source (e.g., protobuf, IDL, macro expansion output).
    Generated,
    /// Unauthorized or leaked source (excluded when `--exclude-source-role leak` is set).
    Leak,
    /// Unclassified source origin.
    #[default]
    Unknown,
}

/// License-family classification for an externally mounted source unit (`G30`).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum SourceCopyleftKind {
    /// Permissive open-source license (e.g., MIT, Apache-2.0, BSD, ISC, Zlib).
    Permissive,
    /// Weak/file-level copyleft license (e.g., MPL-2.0, LGPL).
    WeakCopyleft,
    /// Strong copyleft license (e.g., GPL, AGPL).
    StrongCopyleft,
    /// Closed-source / proprietary terms.
    Proprietary,
    /// Unclassified or missing license metadata.
    #[default]
    Unknown,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mmu_mode_validation_and_constants() {
        assert_eq!(NB_MMU_MODES, 16);
        assert_eq!(MmuMode::USER.raw(), 0);
        assert_eq!(MmuMode::KERNEL.raw(), 1);
        assert_eq!(MmuMode::HYP.raw(), 2);
        assert_eq!(MmuMode::SECURE_USER.raw(), 4);
        assert_eq!(MmuMode::SECURE_KERNEL.raw(), 5);
        assert_eq!(MmuMode::ROOT.raw(), 6);

        assert_eq!(MmuMode::new(15).expect("valid").index(), 15);
        assert!(matches!(
            MmuMode::new(16),
            Err(ProgramError::InvalidMmuMode(16))
        ));
        assert!(!MmuMode(99).is_valid());
    }

    #[test]
    fn aligned_vpn_and_align_log2() {
        let vpn = AlignedVpn::from_va(0xffff_0000_1234_5abc);
        assert_eq!(vpn.as_va(), 0xffff_0000_1234_5000);
        assert_eq!(vpn.pfn(), 0x000f_fff0_0001_2345);
        assert!(vpn.is_aligned());
        assert_eq!(AlignedVpn::from_pfn(vpn.pfn()), vpn);
        assert_eq!(AlignedVpn::checked_from_pfn(vpn.pfn()), Some(vpn));
        assert_eq!(
            AlignedVpn::checked_from_pfn(u64::MAX >> 12),
            Some(AlignedVpn(0xffff_ffff_ffff_f000))
        );
        assert_eq!(AlignedVpn::checked_from_pfn((u64::MAX >> 12) + 1), None);
        assert_eq!(AlignedVpn::checked_from_pfn(u64::MAX), None);
        assert_eq!(
            AlignedVpn::new(0x4000).expect("aligned"),
            AlignedVpn(0x4000)
        );
        assert!(matches!(
            AlignedVpn::new(0x4001),
            Err(ProgramError::UnalignedVpn(0x4001))
        ));

        assert_eq!(AlignLog2::new(0).expect("1").to_bytes(), 1);
        assert_eq!(AlignLog2::new(12).expect("4k").to_bytes(), 4096);
        assert_eq!(AlignLog2::from_bytes(64), Some(AlignLog2(6)));
        assert_eq!(AlignLog2::from_bytes(0), None);
        assert_eq!(AlignLog2::from_bytes(3), None);
        assert!(matches!(
            AlignLog2::new(64),
            Err(ProgramError::InvalidAlignLog2(64))
        ));
        assert_eq!(AlignLog2(64).to_bytes(), 0);
    }

    #[test]
    fn shadow_tag_mode_roundtrip() {
        for mode in [
            ShadowTagMode::Off,
            ShadowTagMode::BitExact,
            ShadowTagMode::LabelU32,
            ShadowTagMode::ConcolicSymId,
        ] {
            assert_eq!(ShadowTagMode::from_u8(mode.as_u8()), Some(mode));
            assert_eq!(mode.is_enabled(), mode != ShadowTagMode::Off);
        }
        assert_eq!(ShadowTagMode::from_u8(4), None);
    }

    #[test]
    fn deserialize_validates_invariants() {
        let mode_bytes = postcard::to_allocvec(&MmuMode::KERNEL).expect("encode mode");
        assert_eq!(mode_bytes, [1]);
        assert_eq!(
            postcard::from_bytes::<MmuMode>(&mode_bytes).expect("decode valid mode"),
            MmuMode::KERNEL
        );
        assert!(postcard::from_bytes::<MmuMode>(&[16]).is_err());
        assert!(postcard::from_bytes::<MmuMode>(&[255]).is_err());

        let vpn_bytes = postcard::to_allocvec(&AlignedVpn(0x2000)).expect("encode vpn");
        assert_eq!(
            postcard::from_bytes::<AlignedVpn>(&vpn_bytes).expect("decode valid vpn"),
            AlignedVpn(0x2000)
        );
        let bad_vpn_bytes = postcard::to_allocvec(&0x2001u64).expect("encode bad vpn");
        assert!(postcard::from_bytes::<AlignedVpn>(&bad_vpn_bytes).is_err());

        let align_bytes = postcard::to_allocvec(&AlignLog2(12)).expect("encode align");
        assert_eq!(align_bytes, [12]);
        assert_eq!(
            postcard::from_bytes::<AlignLog2>(&align_bytes).expect("decode valid align"),
            AlignLog2(12)
        );
        assert!(postcard::from_bytes::<AlignLog2>(&[64]).is_err());
        assert!(postcard::from_bytes::<AlignLog2>(&[255]).is_err());

        #[cfg(feature = "std")]
        {
            assert_eq!(
                serde_json::to_string(&MmuMode::HYP).expect("json mode"),
                "2"
            );
            assert_eq!(
                serde_json::from_str::<MmuMode>("15").expect("valid mode"),
                MmuMode(15)
            );
            assert!(serde_json::from_str::<MmuMode>("16").is_err());
            assert_eq!(
                serde_json::from_str::<AlignedVpn>("4096").expect("valid vpn"),
                AlignedVpn(4096)
            );
            assert!(serde_json::from_str::<AlignedVpn>("4097").is_err());
            assert_eq!(
                serde_json::from_str::<AlignLog2>("63").expect("valid align"),
                AlignLog2(63)
            );
            assert!(serde_json::from_str::<AlignLog2>("64").is_err());
        }
    }
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unified target ISA extension / security-feature profile ([`IsaFeatureProfile`]).
//!
//! Strictly `#![no_std]` + `alloc`, deterministic, `#![forbid(unsafe_code)]`, and serializable.

use alloc::vec::Vec;
use core::fmt;

use bitflags::bitflags;
use serde::{Deserialize, Serialize};

use crate::id::ArchId;

bitflags! {
    /// Bitflag summary of architectural extensions and hardware security mitigations detected on a
    /// loaded binary or configured for an emulation/analysis target.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    pub struct IsaFeatureProfile: u32 {
        /// AArch64 Pointer Authentication (FEAT_PAuth).
        const PAC = 1 << 0;
        /// AArch64 Memory Tagging Extension (FEAT_MTE).
        const MTE = 1 << 1;
        /// AArch64 Branch Target Identification (FEAT_BTI).
        const BTI = 1 << 2;
        /// x86 Control-flow Enforcement Technology (IBT / SHSTK).
        const CET = 1 << 3;
        /// Guarded Execution Feature (fast unprivileged/kernel domain switch).
        const GXF = 1 << 4;
        /// Capability Hardware Enhanced RISC Instructions (CHERI).
        const CHERI = 1 << 5;
        /// AArch64 Realm Management Extension (FEAT_RME).
        const RME = 1 << 6;
        /// AArch64 Scalable Vector Extension (FEAT_SVE).
        const SVE = 1 << 7;
        /// RISC-V Vector Extension (RVV).
        const RVV = 1 << 8;
        /// AArch64 Scalable Matrix Extension (FEAT_SME).
        const SME = 1 << 9;
        /// AArch64 Large System Extensions atomics (FEAT_LSE).
        const LSE = 1 << 10;
        /// x86 Advanced Vector Extensions 2 (AVX2).
        const AVX2 = 1 << 11;
        /// x86 Advanced Vector Extensions 512 (AVX-512).
        const AVX512 = 1 << 12;
        /// Hardware AES acceleration instructions.
        const AES = 1 << 13;
        /// Hardware SHA acceleration instructions.
        const SHA = 1 << 14;
        /// ARM Thumb-2 (T32) mixed 16/32-bit instruction encoding.
        const THUMB2 = 1 << 15;
        /// RISC-V Compressed (16-bit) instruction extension (`C`).
        const RVC = 1 << 16;
        /// Hardware single-precision IEEE-754 floating-point support.
        const FLOAT32 = 1 << 17;
        /// Hardware double-precision IEEE-754 floating-point support.
        const FLOAT64 = 1 << 18;
        /// Hardware atomic memory operations (e.g., `LOCK`, `LDXR`/`STXR`, RV `A`).
        const ATOMICS = 1 << 19;
    }
}

/// Ordered table pairing canonical display names with each single-bit [`IsaFeatureProfile`] flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NamedIsaFeature {
    /// Canonical human-readable feature name (e.g., `"PAC"`, `"Thumb2"`).
    pub name: &'static str,
    /// Single-bit [`IsaFeatureProfile`] flag.
    pub flag: IsaFeatureProfile,
}

impl IsaFeatureProfile {
    /// Canonical ordered list of all 20 named [`IsaFeatureProfile`] flags.
    pub const ALL_NAMED: &'static [NamedIsaFeature] = &[
        NamedIsaFeature {
            name: "PAC",
            flag: Self::PAC,
        },
        NamedIsaFeature {
            name: "MTE",
            flag: Self::MTE,
        },
        NamedIsaFeature {
            name: "BTI",
            flag: Self::BTI,
        },
        NamedIsaFeature {
            name: "CET",
            flag: Self::CET,
        },
        NamedIsaFeature {
            name: "GXF",
            flag: Self::GXF,
        },
        NamedIsaFeature {
            name: "CHERI",
            flag: Self::CHERI,
        },
        NamedIsaFeature {
            name: "RME",
            flag: Self::RME,
        },
        NamedIsaFeature {
            name: "SVE",
            flag: Self::SVE,
        },
        NamedIsaFeature {
            name: "RVV",
            flag: Self::RVV,
        },
        NamedIsaFeature {
            name: "SME",
            flag: Self::SME,
        },
        NamedIsaFeature {
            name: "LSE",
            flag: Self::LSE,
        },
        NamedIsaFeature {
            name: "AVX2",
            flag: Self::AVX2,
        },
        NamedIsaFeature {
            name: "AVX512",
            flag: Self::AVX512,
        },
        NamedIsaFeature {
            name: "AES",
            flag: Self::AES,
        },
        NamedIsaFeature {
            name: "SHA",
            flag: Self::SHA,
        },
        NamedIsaFeature {
            name: "Thumb2",
            flag: Self::THUMB2,
        },
        NamedIsaFeature {
            name: "RVC",
            flag: Self::RVC,
        },
        NamedIsaFeature {
            name: "Float32",
            flag: Self::FLOAT32,
        },
        NamedIsaFeature {
            name: "Float64",
            flag: Self::FLOAT64,
        },
        NamedIsaFeature {
            name: "Atomics",
            flag: Self::ATOMICS,
        },
    ];

    /// Return the conservative baseline [`IsaFeatureProfile`] guaranteed by `arch`.
    #[must_use]
    pub const fn from_arch_default(arch: ArchId) -> Self {
        match arch {
            ArchId::X86_64 | ArchId::Aarch64 => {
                Self::FLOAT32.union(Self::FLOAT64).union(Self::ATOMICS)
            }
            ArchId::X86 => Self::ATOMICS,
            ArchId::Thumb => Self::THUMB2,
            ArchId::Arm
            | ArchId::Riscv32
            | ArchId::Riscv64
            | ArchId::Mips32
            | ArchId::Mips64
            | ArchId::Custom(_) => Self::empty(),
        }
    }

    /// Look up a single [`IsaFeatureProfile`] flag by ASCII case-insensitive name.
    #[must_use]
    pub fn parse_name(name: &str) -> Option<Self> {
        let trimmed = name.trim();
        for entry in Self::ALL_NAMED {
            if entry.name.eq_ignore_ascii_case(trimmed) {
                return Some(entry.flag);
            }
        }
        if trimmed.eq_ignore_ascii_case("avx-512") || trimmed.eq_ignore_ascii_case("avx_512") {
            return Some(Self::AVX512);
        }
        if trimmed.eq_ignore_ascii_case("thumb-2") || trimmed.eq_ignore_ascii_case("thumb_2") {
            return Some(Self::THUMB2);
        }
        None
    }

    /// Return the canonical names of all set flags in deterministic ascending bit order.
    #[must_use]
    pub fn names(self) -> Vec<&'static str> {
        let mut out = Vec::new();
        for entry in Self::ALL_NAMED {
            if self.contains(entry.flag) {
                out.push(entry.name);
            }
        }
        out
    }
}

impl fmt::Display for IsaFeatureProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        for entry in Self::ALL_NAMED {
            if self.contains(entry.flag) {
                if !first {
                    f.write_str(" | ")?;
                }
                f.write_str(entry.name)?;
                first = false;
            }
        }
        if first {
            f.write_str("none")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;
    use alloc::vec;

    use super::*;

    #[test]
    fn all_named_covers_every_bit_uniquely() {
        assert_eq!(IsaFeatureProfile::ALL_NAMED.len(), 20);
        let mut seen = IsaFeatureProfile::empty();
        for entry in IsaFeatureProfile::ALL_NAMED {
            assert_eq!(entry.flag.bits().count_ones(), 1);
            assert!(!seen.intersects(entry.flag), "duplicate bit {}", entry.name);
            seen = seen.union(entry.flag);
            assert_eq!(IsaFeatureProfile::parse_name(entry.name), Some(entry.flag));
        }
        assert_eq!(seen, IsaFeatureProfile::all());
    }

    #[test]
    fn arch_defaults_union_intersects_and_display() {
        let x64 = IsaFeatureProfile::from_arch_default(ArchId::X86_64);
        assert!(x64.contains(IsaFeatureProfile::FLOAT32 | IsaFeatureProfile::FLOAT64));
        assert!(x64.contains(IsaFeatureProfile::ATOMICS));
        assert!(!x64.intersects(IsaFeatureProfile::AVX2));

        let enriched = x64
            .union(IsaFeatureProfile::CET)
            .union(IsaFeatureProfile::AVX2);
        assert!(enriched.intersects(IsaFeatureProfile::CET));
        assert_eq!(
            enriched.names(),
            vec!["CET", "AVX2", "Float32", "Float64", "Atomics"]
        );
        assert_eq!(
            enriched.to_string(),
            "CET | AVX2 | Float32 | Float64 | Atomics"
        );
        assert_eq!(IsaFeatureProfile::empty().to_string(), "none");
        assert_eq!(
            IsaFeatureProfile::from_arch_default(ArchId::Thumb),
            IsaFeatureProfile::THUMB2
        );
        assert_eq!(
            IsaFeatureProfile::from_arch_default(ArchId::Riscv64),
            IsaFeatureProfile::empty()
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn serde_roundtrip_json_and_postcard() {
        let prof = IsaFeatureProfile::PAC
            | IsaFeatureProfile::MTE
            | IsaFeatureProfile::BTI
            | IsaFeatureProfile::RME
            | IsaFeatureProfile::SME;
        let json = serde_json::to_string(&prof).expect("json enc");
        let back: IsaFeatureProfile = serde_json::from_str(&json).expect("json dec");
        assert_eq!(back, prof);
        let raw = postcard::to_allocvec(&prof).expect("postcard enc");
        let back_pc: IsaFeatureProfile = postcard::from_bytes(&raw).expect("postcard dec");
        assert_eq!(back_pc, prof);
    }
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room AArch64 `ESR_EL2` Stage-2 abort syndrome (`ISV`/`SAS`/`SSE`/`SRT`/`SF`/`AR`)
//! and `HPFAR_EL2` encoding helpers (ARMv8-A DDI 0487).

#![forbid(unsafe_code)]

use crate::mmu::aarch64_vmsa::{
    FSC_ACCESS_FLAG_BASE, FSC_CLASS_MASK, FSC_CLASS_PERMISSION, FSC_TRANSLATION_BASE,
};

/// `ESR_ELx.EC` for Instruction Abort from a lower Exception level.
pub(crate) const EC_IABT_LOWER: u8 = 0x20;
/// `ESR_ELx.EC` for Instruction Abort taken without a change in Exception level.
pub(crate) const EC_IABT_CURR: u8 = 0x21;
/// `ESR_ELx.EC` for Data Abort from a lower Exception level.
pub(crate) const EC_DABT_LOWER: u8 = 0x24;
/// `ESR_ELx.EC` for Data Abort taken without a change in Exception level.
pub(crate) const EC_DABT_CURR: u8 = 0x25;

/// `ESR_ELx.ISS` bit 6: Write not Read (`WnR`).
pub(crate) const ESR_ISS_WNR: u32 = 1 << 6;
/// `ESR_EL2.ISS` bit 7: Stage-2 fault on a Stage-1 translation table walk (`S1PTW`).
pub(crate) const ESR_ISS_S1PTW: u32 = 1 << 7;
/// `ESR_EL2.ISS` bit 14: Acquire/Release semantics (`AR`).
const ESR_ISS_AR_SHIFT: u32 = 14;
/// `ESR_EL2.ISS` bit 15: Sixty-Four bit general-purpose register transfer (`SF`).
const ESR_ISS_SF_SHIFT: u32 = 15;
/// `ESR_EL2.ISS` bits `[20:16]`: Syndrome Register Transfer (`SRT`).
const ESR_ISS_SRT_SHIFT: u32 = 16;
/// `ESR_EL2.ISS` bit 21: Syndrome Sign Extend (`SSE`).
const ESR_ISS_SSE_SHIFT: u32 = 21;
/// `ESR_EL2.ISS` bits `[23:22]`: Syndrome Access Size (`SAS`).
const ESR_ISS_SAS_SHIFT: u32 = 22;
/// `ESR_EL2.ISS` bit 24: Instruction Syndrome Valid (`ISV`).
const ESR_ISS_ISV: u32 = 1 << 24;

/// Maximum valid 6-bit AArch64 `DFSC`/`IFSC` value.
const ESR_FSC_MAX: u32 = 0x3f;
/// `IFSC`/`DFSC` code for Synchronous External Abort not on a translation table walk.
pub(crate) const ESR_FSC_SYNC_EXT_ABORT: u32 = 0x10;
/// Fallback `IFSC`/`DFSC` code for a level-3 Translation fault.
pub(crate) const ESR_FSC_TRANSLATION_L3: u32 = 0x07;
/// Fallback `IFSC`/`DFSC` code for a level-3 Permission fault.
pub(crate) const ESR_FSC_PERMISSION_L3: u32 = 0x0f;

/// `HCR_EL2.TGE` (bit 27): Trap General Exceptions from `EL0` to `EL2`.
pub(crate) const HCR_EL2_TGE: u64 = 1 << 27;

/// `extra_sysregs` key for `HPFAR_EL2` (`Op0=3, Op1=4, CRn=6, CRm=0, Op2=4`, `MRS = 0xd53c_6080`).
pub(crate) const KEY_HPFAR_EL2: u32 = 0x0003_4604;

/// 4 KiB page-offset shift for extracting `IPA[51:12]`.
const HPFAR_IPA_PAGE_SHIFT: u32 = 12;
/// `HPFAR_EL2.FIPA` field starts at bit 4.
const HPFAR_FIPA_SHIFT: u32 = 4;
/// `HPFAR_EL2.FIPA` mask covering bits `[43:4]` (`IPA[51:12]`, up to 52-bit IPA; `[39:4]` for 48-bit).
const HPFAR_FIPA_MASK: u64 = 0x0000_0fff_ffff_fff0;

/// Bit mask and value for A64 integer load/store register (unsigned immediate), `V = 0`.
const A64_LDST_UIMM_MASK: u32 = 0x3f00_0000;
const A64_LDST_UIMM_VAL: u32 = 0x3900_0000;

/// Bit mask and value for A64 integer load/store register (unscaled immediate, `LDUR*`/`STUR*`).
/// Requires `V = 0`, bit 21 = 0, and bits `[11:10] = 0b00` (excludes pre/post-index writeback
/// `0b11`/`0b01` and unprivileged `LDTR`/`STTR` `0b10`).
const A64_LDST_UNSCALED_MASK: u32 = 0x3f20_0c00;
const A64_LDST_UNSCALED_VAL: u32 = 0x3800_0000;

/// Bit mask and value for A64 integer load/store register (register offset).
/// Requires `V = 0`, bit 21 = 1, `option[1]` (bit 14) = 1 (`UXTW`/`LSL`/`SXTW`/`SXTX`), and
/// bits `[11:10] = 0b10` (excludes LSE atomics `0b00` and PAC `LDRAA`/`LDRAB` `0b01`/`0b11`).
const A64_LDST_REGOFF_MASK: u32 = 0x3f20_4c00;
const A64_LDST_REGOFF_VAL: u32 = 0x3820_4800;

/// Bit mask and value for A64 non-exclusive load-acquire / store-release (`LDAR*`/`STLR*`).
/// Requires `o2 = 1` (excludes `LDXR`/`STXR`/`LDAXR`/`STLXR`), `o1 = 0` (excludes `CAS`/pairs),
/// `o0 = 1` (excludes `LDLAR`/`STLLR`), `Rs = 0b11111`, and `Rt2 = 0b11111`.
const A64_LDAR_STLR_MASK: u32 = 0x3fbf_fc00;
const A64_LDAR_STLR_VAL: u32 = 0x089f_fc00;
const A64_LDAR_LOAD_BIT: u32 = 1 << 22;

const A64_SIZE_SHIFT: u32 = 30;
const A64_OPC_SHIFT: u32 = 22;
const A64_TWO_BIT_MASK: u32 = 0x3;
const A64_RT_MASK: u32 = 0x1f;
const A64_SIZE_DWORD: u8 = 3;

/// Decoded `ESR_EL2` instruction-syndrome fields for a faulting single-register A64 load/store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct A64DabtSyndrome {
    /// Syndrome Access Size (`0` = byte, `1` = halfword, `2` = word, `3` = doubleword).
    pub(crate) sas: u8,
    /// `true` for sign-extending loads (`LDRSB`, `LDRSH`, `LDRSW`, and unscaled/reg-offset forms).
    pub(crate) sse: bool,
    /// Source/destination general-purpose register index (`0..=31`, where `31` is `WZR`/`XZR`).
    pub(crate) srt: u8,
    /// `true` when the transferred register is 64-bit (`X`), `false` when 32-bit (`W`).
    pub(crate) sf: bool,
    /// `true` when the instruction has acquire/release semantics (`LDAR*`/`STLR*`).
    pub(crate) ar: bool,
    /// `true` for stores, `false` for loads.
    pub(crate) is_write: bool,
}

impl A64DabtSyndrome {
    /// Pack `ISV`, `SAS`, `SSE`, `SRT`, `SF`, and `AR` into `ESR_EL2.ISS` bits `[24:14]`.
    #[must_use]
    pub(crate) const fn to_iss_bits(self) -> u32 {
        ESR_ISS_ISV
            | (((self.sas as u32) & A64_TWO_BIT_MASK) << ESR_ISS_SAS_SHIFT)
            | ((self.sse as u32) << ESR_ISS_SSE_SHIFT)
            | (((self.srt as u32) & A64_RT_MASK) << ESR_ISS_SRT_SHIFT)
            | ((self.sf as u32) << ESR_ISS_SF_SHIFT)
            | ((self.ar as u32) << ESR_ISS_AR_SHIFT)
    }
}

/// Return `true` when a Stage-2 `DFSC` permits `ESR_EL2.ISV = 1` per ARMv8-A DDI 0487
/// (strictly Translation `0x04..=0x07`, Access Flag `0x08..=0x0b`, and Permission `0x0c..=0x0f`).
#[must_use]
pub(crate) const fn a64_fsc_allows_isv(fsc: u32) -> bool {
    fsc <= ESR_FSC_MAX
        && matches!(
            (fsc as u8) & FSC_CLASS_MASK,
            FSC_TRANSLATION_BASE | FSC_ACCESS_FLAG_BASE | FSC_CLASS_PERMISSION
        )
}

/// Encode a faulting intermediate physical address into `HPFAR_EL2` (`FIPA` in bits `[43:4]`).
#[must_use]
pub(crate) const fn encode_hpfar_el2(fipa: u64) -> u64 {
    ((fipa >> HPFAR_IPA_PAGE_SHIFT) << HPFAR_FIPA_SHIFT) & HPFAR_FIPA_MASK
}

/// Decode a 32-bit little-endian A64 instruction word into an [`A64DabtSyndrome`] when
/// `ESR_EL2.ISV` is architecturally valid.
///
/// Covers simple single-register integer loads/stores without writeback: unsigned-offset
/// `LDR*`/`STR*`, unscaled `LDUR*`/`STUR*`, register-offset `LDR*`/`STR*`, and `LDAR*`/`STLR*`.
/// Returns `None` (`ISV = 0`) for pre/post-index writeback, `LDP`/`STP`, SIMD/FP,
/// `LDXR`/`STXR`/`LDAXR`/`STLXR`, LSE atomics, `PRFM`/`PRFUM`, literals, and unallocated words.
#[must_use]
pub(crate) const fn decode_a64_dabt_isv(word: u32) -> Option<A64DabtSyndrome> {
    let size = ((word >> A64_SIZE_SHIFT) & A64_TWO_BIT_MASK) as u8;
    let srt = (word & A64_RT_MASK) as u8;

    if (word & A64_LDAR_STLR_MASK) == A64_LDAR_STLR_VAL {
        let is_load = (word & A64_LDAR_LOAD_BIT) != 0;
        return Some(A64DabtSyndrome {
            sas: size,
            sse: false,
            srt,
            sf: size == A64_SIZE_DWORD,
            ar: true,
            is_write: !is_load,
        });
    }

    let is_simple_int_ldst = (word & A64_LDST_UIMM_MASK) == A64_LDST_UIMM_VAL
        || (word & A64_LDST_UNSCALED_MASK) == A64_LDST_UNSCALED_VAL
        || (word & A64_LDST_REGOFF_MASK) == A64_LDST_REGOFF_VAL;
    if !is_simple_int_ldst {
        return None;
    }

    let opc = ((word >> A64_OPC_SHIFT) & A64_TWO_BIT_MASK) as u8;
    match (size, opc) {
        // STRB / STRH / STR (W) / STR (X)
        (0..=3, 0) => Some(A64DabtSyndrome {
            sas: size,
            sse: false,
            srt,
            sf: size == A64_SIZE_DWORD,
            ar: false,
            is_write: true,
        }),
        // LDRB / LDRH / LDR (W) / LDR (X)
        (0..=3, 1) => Some(A64DabtSyndrome {
            sas: size,
            sse: false,
            srt,
            sf: size == A64_SIZE_DWORD,
            ar: false,
            is_write: false,
        }),
        // LDRSB (X) / LDRSH (X) / LDRSW (X); (3, 2) is PRFM/PRFUM -> excluded.
        (0..=2, 2) => Some(A64DabtSyndrome {
            sas: size,
            sse: true,
            srt,
            sf: true,
            ar: false,
            is_write: false,
        }),
        // LDRSB (W) / LDRSH (W); (2, 3) and (3, 3) are unallocated -> excluded.
        (0..=1, 3) => Some(A64DabtSyndrome {
            sas: size,
            sse: true,
            srt,
            sf: false,
            ar: false,
            is_write: false,
        }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fsc_allows_isv_only_for_translation_af_and_permission() {
        for fsc in 0u32..=0x40 {
            let expected = matches!(fsc, 0x04..=0x0f);
            assert_eq!(
                a64_fsc_allows_isv(fsc),
                expected,
                "unexpected ISV eligibility for DFSC {fsc:#04x}"
            );
        }
    }

    #[test]
    fn hpfar_el2_masks_to_52_bit_ipa() {
        assert_eq!(encode_hpfar_el2(0x5234), 0x50);
        assert_eq!(
            encode_hpfar_el2(0x0000_abcd_ef01_2fff),
            0x0000_00ab_cdef_0120
        );
        assert_eq!(
            encode_hpfar_el2(0x000f_1234_5678_9abc),
            0x0000_0f12_3456_7890
        );
        assert_eq!(encode_hpfar_el2(u64::MAX), 0x0000_0fff_ffff_fff0);
    }

    #[test]
    fn decode_isv_rejects_unallocated_and_excluded_classes() {
        for word in [
            0xf980_0020, // prfm pldl1keep, [x1]
            0xf89f_8020, // prfum pldl1keep, [x1, #-8]
            0xf8a2_6820, // prfm pldl1keep, [x1, x2]
            0xb9c0_0023, // unallocated (size=2, opc=3)
            0xf9c0_0023, // unallocated (size=3, opc=3)
            0xf840_8c23, // ldr x3, [x1, #8]! (pre-index)
            0xf840_8423, // ldr x3, [x1], #8 (post-index)
            0xf81f_0c23, // str x3, [x1, #-16]! (pre-index)
            0xf840_0823, // ldtr x3, [x1] (unprivileged)
            0xf862_2823, // unallocated reg-offset option=001
            0xf820_0420, // ldraa x0, [x1]
            0xa900_0c22, // stp x2, x3, [x1]
            0xa940_0c22, // ldp x2, x3, [x1]
            0xfd40_0020, // ldr d0, [x1]
            0xbd00_0020, // str s0, [x1]
            0x5800_0003, // ldr x3, literal
            0xc85f_7c23, // ldxr x3, [x1]
            0xc85f_fc23, // ldaxr x3, [x1]
            0xc804_7c23, // stxr w4, x3, [x1]
            0xc804_fc23, // stlxr w4, x3, [x1]
            0xc8df_7c23, // ldlar x3, [x1] (o0=0)
            0xf822_0023, // ldadd x2, x3, [x1]
            0xf822_8023, // swp x2, x3, [x1]
            0xc8a2_7c23, // cas x2, x3, [x1]
            0xd503_201f, // nop
        ] {
            assert_eq!(
                decode_a64_dabt_isv(word),
                None,
                "expected ISV=0 for {word:#010x}"
            );
        }
    }
}

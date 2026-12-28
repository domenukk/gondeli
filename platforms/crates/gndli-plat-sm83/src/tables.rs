// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sharp SM83 exact T-cycle tables for base (245 documented) and `0xCB` (256) opcodes.

use gndli_plat_sdk::CycleTable;

const BASE_T: [u8; 256] = [
    // 0  1   2  3  4   5   6   7   8   9   A   B  C   D   E   F
    4, 12, 8, 8, 4, 4, 8, 4, 20, 8, 8, 8, 4, 4, 8, 4, // 0x0_
    4, 12, 8, 8, 4, 4, 8, 4, 12, 8, 8, 8, 4, 4, 8, 4, // 0x1_
    8, 12, 8, 8, 4, 4, 8, 4, 8, 8, 8, 8, 4, 4, 8, 4, // 0x2_
    8, 12, 8, 8, 12, 12, 12, 4, 8, 8, 8, 8, 4, 4, 8, 4, // 0x3_
    4, 4, 4, 4, 4, 4, 8, 4, 4, 4, 4, 4, 4, 4, 8, 4, // 0x4_
    4, 4, 4, 4, 4, 4, 8, 4, 4, 4, 4, 4, 4, 4, 8, 4, // 0x5_
    4, 4, 4, 4, 4, 4, 8, 4, 4, 4, 4, 4, 4, 4, 8, 4, // 0x6_
    8, 8, 8, 8, 8, 8, 4, 8, 4, 4, 4, 4, 4, 4, 8, 4, // 0x7_
    4, 4, 4, 4, 4, 4, 8, 4, 4, 4, 4, 4, 4, 4, 8, 4, // 0x8_
    4, 4, 4, 4, 4, 4, 8, 4, 4, 4, 4, 4, 4, 4, 8, 4, // 0x9_
    4, 4, 4, 4, 4, 4, 8, 4, 4, 4, 4, 4, 4, 4, 8, 4, // 0xA_
    4, 4, 4, 4, 4, 4, 8, 4, 4, 4, 4, 4, 4, 4, 8, 4, // 0xB_
    8, 12, 12, 16, 12, 16, 8, 16, 8, 16, 12, 4, 12, 24, 8, 16, // 0xC_
    8, 12, 12, 0, 12, 16, 8, 16, 8, 16, 12, 0, 12, 0, 8, 16, // 0xD_
    12, 12, 8, 0, 0, 16, 8, 16, 16, 4, 16, 0, 0, 0, 8, 16, // 0xE_
    12, 12, 8, 4, 0, 16, 8, 16, 12, 8, 16, 4, 0, 0, 8, 16, // 0xF_
];

const fn build_base_extra() -> [u8; 256] {
    let mut extra = [0u8; 256];
    // Conditional JR: +4 when taken (8 -> 12).
    extra[0x20] = 4;
    extra[0x28] = 4;
    extra[0x30] = 4;
    extra[0x38] = 4;
    // Conditional RET: +12 when taken (8 -> 20).
    extra[0xC0] = 12;
    extra[0xC8] = 12;
    extra[0xD0] = 12;
    extra[0xD8] = 12;
    // Conditional JP: +4 when taken (12 -> 16).
    extra[0xC2] = 4;
    extra[0xCA] = 4;
    extra[0xD2] = 4;
    extra[0xDA] = 4;
    // Conditional CALL: +12 when taken (12 -> 24).
    extra[0xC4] = 12;
    extra[0xCC] = 12;
    extra[0xD4] = 12;
    extra[0xDC] = 12;
    extra
}

const fn build_cb_table() -> CycleTable {
    let mut base = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let is_hl = (i & 7) == 6;
        base[i] = if !is_hl {
            8
        } else if (i & 0xC0) == 0x40 {
            12 // BIT b, (HL) does not write back
        } else {
            16
        };
        i += 1;
    }
    CycleTable::new(base, [0u8; 256])
}

/// Exact T-cycle table for the 245 documented base SM83 opcodes (`0` = illegal).
pub const BASE_CYCLE_TABLE: CycleTable = CycleTable::new(BASE_T, build_base_extra());

/// Exact T-cycle table for all 256 `0xCB`-prefixed SM83 opcodes (including `0xCB` fetch).
pub const CB_CYCLE_TABLE: CycleTable = build_cb_table();

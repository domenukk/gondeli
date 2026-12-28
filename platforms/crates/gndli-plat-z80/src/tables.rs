// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zilog Z80A exact T-cycle tables and precomputed flag lookup tables.

use gndli_plat_sdk::CycleTable;

use crate::cpu::flag;

/// Base T-cycles for all 256 unprefixed Z80 opcodes (not-taken path for conditional branches;
/// prefix opcodes `0xCB`, `0xDD`, `0xED`, `0xFD` list their 4-cycle M1 prefix fetch).
const BASE_T: [u8; 256] = [
    // 0  1   2   3   4   5   6   7   8   9   A   B   C   D   E   F
    4, 10, 7, 6, 4, 4, 7, 4, 4, 11, 7, 6, 4, 4, 7, 4, // 0x0_
    8, 10, 7, 6, 4, 4, 7, 4, 12, 11, 7, 6, 4, 4, 7, 4, // 0x1_
    7, 10, 16, 6, 4, 4, 7, 4, 7, 11, 16, 6, 4, 4, 7, 4, // 0x2_
    7, 10, 13, 6, 11, 11, 10, 4, 7, 11, 13, 6, 4, 4, 7, 4, // 0x3_
    4, 4, 4, 4, 4, 4, 7, 4, 4, 4, 4, 4, 4, 4, 7, 4, // 0x4_
    4, 4, 4, 4, 4, 4, 7, 4, 4, 4, 4, 4, 4, 4, 7, 4, // 0x5_
    4, 4, 4, 4, 4, 4, 7, 4, 4, 4, 4, 4, 4, 4, 7, 4, // 0x6_
    7, 7, 7, 7, 7, 7, 4, 7, 4, 4, 4, 4, 4, 4, 7, 4, // 0x7_
    4, 4, 4, 4, 4, 4, 7, 4, 4, 4, 4, 4, 4, 4, 7, 4, // 0x8_
    4, 4, 4, 4, 4, 4, 7, 4, 4, 4, 4, 4, 4, 4, 7, 4, // 0x9_
    4, 4, 4, 4, 4, 4, 7, 4, 4, 4, 4, 4, 4, 4, 7, 4, // 0xA_
    4, 4, 4, 4, 4, 4, 7, 4, 4, 4, 4, 4, 4, 4, 7, 4, // 0xB_
    5, 10, 10, 10, 10, 11, 7, 11, 5, 10, 10, 4, 10, 17, 7, 11, // 0xC_
    5, 10, 10, 11, 10, 11, 7, 11, 5, 4, 10, 11, 10, 4, 7, 11, // 0xD_
    5, 10, 10, 19, 10, 11, 7, 11, 5, 4, 10, 4, 10, 4, 7, 11, // 0xE_
    5, 10, 10, 4, 10, 11, 7, 11, 5, 6, 10, 4, 10, 4, 7, 11, // 0xF_
];

const fn build_base_extra() -> [u8; 256] {
    let mut extra = [0u8; 256];
    // DJNZ: +5 when B != 0 (8 -> 13).
    extra[0x10] = 5;
    // Conditional JR: +5 when taken (7 -> 12).
    extra[0x20] = 5;
    extra[0x28] = 5;
    extra[0x30] = 5;
    extra[0x38] = 5;
    // Conditional RET: +6 when taken (5 -> 11).
    extra[0xC0] = 6;
    extra[0xC8] = 6;
    extra[0xD0] = 6;
    extra[0xD8] = 6;
    extra[0xE0] = 6;
    extra[0xE8] = 6;
    extra[0xF0] = 6;
    extra[0xF8] = 6;
    // Conditional CALL: +7 when taken (10 -> 17).
    extra[0xC4] = 7;
    extra[0xCC] = 7;
    extra[0xD4] = 7;
    extra[0xDC] = 7;
    extra[0xE4] = 7;
    extra[0xEC] = 7;
    extra[0xF4] = 7;
    extra[0xFC] = 7;
    extra
}

const fn build_szxy_table() -> [u8; 256] {
    let mut tbl = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let v = i as u8;
        let mut f = v & (flag::S | flag::Y | flag::X);
        if v == 0 {
            f |= flag::Z;
        }
        tbl[i] = f;
        i += 1;
    }
    tbl
}

const fn build_szpxy_table() -> [u8; 256] {
    let mut tbl = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let v = i as u8;
        let mut f = v & (flag::S | flag::Y | flag::X);
        if v == 0 {
            f |= flag::Z;
        }
        if (v.count_ones() & 1) == 0 {
            f |= flag::PV;
        }
        tbl[i] = f;
        i += 1;
    }
    tbl
}

/// Exact Zilog Z80A T-cycle table for all 256 unprefixed opcodes.
pub const BASE_CYCLE_TABLE: CycleTable = CycleTable::new(BASE_T, build_base_extra());

/// Precomputed `S | Z | Y | X` flag bits for every `u8` result.
pub(crate) const SZXY: [u8; 256] = build_szxy_table();

/// Precomputed `S | Z | Y | X | P` (even parity) flag bits for every `u8` result.
pub(crate) const SZPXY: [u8; 256] = build_szpxy_table();

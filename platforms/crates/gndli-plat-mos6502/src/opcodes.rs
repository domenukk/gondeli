// SPDX-License-Identifier: MIT OR Apache-2.0
//! MOS 6502 opcode cycle table and addressing-mode dispatch metadata.

use gndli_plat_sdk::CycleTable;

/// Addressing mode of a documented MOS 6502 instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AddrMode {
    Imp,
    Acc,
    Imm,
    Zp,
    ZpX,
    ZpY,
    Rel,
    Abs,
    AbsX,
    AbsY,
    Ind,
    IndX,
    IndY,
}

/// Decoded static metadata for one documented opcode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OpInfo {
    pub mode: AddrMode,
    pub base_cycles: u8,
    pub page_cross: bool,
}

impl OpInfo {
    const fn new(mode: AddrMode, base_cycles: u8, page_cross: bool) -> Self {
        Self {
            mode,
            base_cycles,
            page_cross,
        }
    }
}

const fn op(mode: AddrMode, c: u8, p: bool) -> Option<OpInfo> {
    Some(OpInfo::new(mode, c, p))
}

const fn build_op_table() -> [Option<OpInfo>; 256] {
    use AddrMode::*;
    let mut t = [None; 256];
    let s = op;

    // Row 0x0_
    t[0x00] = s(Imp, 7, false); // BRK
    t[0x01] = s(IndX, 6, false); // ORA
    t[0x05] = s(Zp, 3, false); // ORA
    t[0x06] = s(Zp, 5, false); // ASL
    t[0x08] = s(Imp, 3, false); // PHP
    t[0x09] = s(Imm, 2, false); // ORA
    t[0x0A] = s(Acc, 2, false); // ASL
    t[0x0D] = s(Abs, 4, false); // ORA
    t[0x0E] = s(Abs, 6, false); // ASL
    // Row 0x1_
    t[0x10] = s(Rel, 2, true); // BPL
    t[0x11] = s(IndY, 5, true); // ORA
    t[0x15] = s(ZpX, 4, false); // ORA
    t[0x16] = s(ZpX, 6, false); // ASL
    t[0x18] = s(Imp, 2, false); // CLC
    t[0x19] = s(AbsY, 4, true); // ORA
    t[0x1D] = s(AbsX, 4, true); // ORA
    t[0x1E] = s(AbsX, 7, false); // ASL
    // Row 0x2_
    t[0x20] = s(Abs, 6, false); // JSR
    t[0x21] = s(IndX, 6, false); // AND
    t[0x24] = s(Zp, 3, false); // BIT
    t[0x25] = s(Zp, 3, false); // AND
    t[0x26] = s(Zp, 5, false); // ROL
    t[0x28] = s(Imp, 4, false); // PLP
    t[0x29] = s(Imm, 2, false); // AND
    t[0x2A] = s(Acc, 2, false); // ROL
    t[0x2C] = s(Abs, 4, false); // BIT
    t[0x2D] = s(Abs, 4, false); // AND
    t[0x2E] = s(Abs, 6, false); // ROL
    // Row 0x3_
    t[0x30] = s(Rel, 2, true); // BMI
    t[0x31] = s(IndY, 5, true); // AND
    t[0x35] = s(ZpX, 4, false); // AND
    t[0x36] = s(ZpX, 6, false); // ROL
    t[0x38] = s(Imp, 2, false); // SEC
    t[0x39] = s(AbsY, 4, true); // AND
    t[0x3D] = s(AbsX, 4, true); // AND
    t[0x3E] = s(AbsX, 7, false); // ROL
    // Row 0x4_
    t[0x40] = s(Imp, 6, false); // RTI
    t[0x41] = s(IndX, 6, false); // EOR
    t[0x45] = s(Zp, 3, false); // EOR
    t[0x46] = s(Zp, 5, false); // LSR
    t[0x48] = s(Imp, 3, false); // PHA
    t[0x49] = s(Imm, 2, false); // EOR
    t[0x4A] = s(Acc, 2, false); // LSR
    t[0x4C] = s(Abs, 3, false); // JMP
    t[0x4D] = s(Abs, 4, false); // EOR
    t[0x4E] = s(Abs, 6, false); // LSR
    // Row 0x5_
    t[0x50] = s(Rel, 2, true); // BVC
    t[0x51] = s(IndY, 5, true); // EOR
    t[0x55] = s(ZpX, 4, false); // EOR
    t[0x56] = s(ZpX, 6, false); // LSR
    t[0x58] = s(Imp, 2, false); // CLI
    t[0x59] = s(AbsY, 4, true); // EOR
    t[0x5D] = s(AbsX, 4, true); // EOR
    t[0x5E] = s(AbsX, 7, false); // LSR
    // Row 0x6_
    t[0x60] = s(Imp, 6, false); // RTS
    t[0x61] = s(IndX, 6, false); // ADC
    t[0x65] = s(Zp, 3, false); // ADC
    t[0x66] = s(Zp, 5, false); // ROR
    t[0x68] = s(Imp, 4, false); // PLA
    t[0x69] = s(Imm, 2, false); // ADC
    t[0x6A] = s(Acc, 2, false); // ROR
    t[0x6C] = s(Ind, 5, false); // JMP (ind)
    t[0x6D] = s(Abs, 4, false); // ADC
    t[0x6E] = s(Abs, 6, false); // ROR
    // Row 0x7_
    t[0x70] = s(Rel, 2, true); // BVS
    t[0x71] = s(IndY, 5, true); // ADC
    t[0x75] = s(ZpX, 4, false); // ADC
    t[0x76] = s(ZpX, 6, false); // ROR
    t[0x78] = s(Imp, 2, false); // SEI
    t[0x79] = s(AbsY, 4, true); // ADC
    t[0x7D] = s(AbsX, 4, true); // ADC
    t[0x7E] = s(AbsX, 7, false); // ROR
    // Row 0x8_
    t[0x81] = s(IndX, 6, false); // STA
    t[0x84] = s(Zp, 3, false); // STY
    t[0x85] = s(Zp, 3, false); // STA
    t[0x86] = s(Zp, 3, false); // STX
    t[0x88] = s(Imp, 2, false); // DEY
    t[0x8A] = s(Imp, 2, false); // TXA
    t[0x8C] = s(Abs, 4, false); // STY
    t[0x8D] = s(Abs, 4, false); // STA
    t[0x8E] = s(Abs, 4, false); // STX
    // Row 0x9_
    t[0x90] = s(Rel, 2, true); // BCC
    t[0x91] = s(IndY, 6, false); // STA
    t[0x94] = s(ZpX, 4, false); // STY
    t[0x95] = s(ZpX, 4, false); // STA
    t[0x96] = s(ZpY, 4, false); // STX
    t[0x98] = s(Imp, 2, false); // TYA
    t[0x99] = s(AbsY, 5, false); // STA
    t[0x9A] = s(Imp, 2, false); // TXS
    t[0x9D] = s(AbsX, 5, false); // STA
    // Row 0xA_
    t[0xA0] = s(Imm, 2, false); // LDY
    t[0xA1] = s(IndX, 6, false); // LDA
    t[0xA2] = s(Imm, 2, false); // LDX
    t[0xA4] = s(Zp, 3, false); // LDY
    t[0xA5] = s(Zp, 3, false); // LDA
    t[0xA6] = s(Zp, 3, false); // LDX
    t[0xA8] = s(Imp, 2, false); // TAY
    t[0xA9] = s(Imm, 2, false); // LDA
    t[0xAA] = s(Imp, 2, false); // TAX
    t[0xAC] = s(Abs, 4, false); // LDY
    t[0xAD] = s(Abs, 4, false); // LDA
    t[0xAE] = s(Abs, 4, false); // LDX
    // Row 0xB_
    t[0xB0] = s(Rel, 2, true); // BCS
    t[0xB1] = s(IndY, 5, true); // LDA
    t[0xB4] = s(ZpX, 4, false); // LDY
    t[0xB5] = s(ZpX, 4, false); // LDA
    t[0xB6] = s(ZpY, 4, false); // LDX
    t[0xB8] = s(Imp, 2, false); // CLV
    t[0xB9] = s(AbsY, 4, true); // LDA
    t[0xBA] = s(Imp, 2, false); // TSX
    t[0xBC] = s(AbsX, 4, true); // LDY
    t[0xBD] = s(AbsX, 4, true); // LDA
    t[0xBE] = s(AbsY, 4, true); // LDX
    // Row 0xC_
    t[0xC0] = s(Imm, 2, false); // CPY
    t[0xC1] = s(IndX, 6, false); // CMP
    t[0xC4] = s(Zp, 3, false); // CPY
    t[0xC5] = s(Zp, 3, false); // CMP
    t[0xC6] = s(Zp, 5, false); // DEC
    t[0xC8] = s(Imp, 2, false); // INY
    t[0xC9] = s(Imm, 2, false); // CMP
    t[0xCA] = s(Imp, 2, false); // DEX
    t[0xCC] = s(Abs, 4, false); // CPY
    t[0xCD] = s(Abs, 4, false); // CMP
    t[0xCE] = s(Abs, 6, false); // DEC
    // Row 0xD_
    t[0xD0] = s(Rel, 2, true); // BNE
    t[0xD1] = s(IndY, 5, true); // CMP
    t[0xD5] = s(ZpX, 4, false); // CMP
    t[0xD6] = s(ZpX, 6, false); // DEC
    t[0xD8] = s(Imp, 2, false); // CLD
    t[0xD9] = s(AbsY, 4, true); // CMP
    t[0xDD] = s(AbsX, 4, true); // CMP
    t[0xDE] = s(AbsX, 7, false); // DEC
    // Row 0xE_
    t[0xE0] = s(Imm, 2, false); // CPX
    t[0xE1] = s(IndX, 6, false); // SBC
    t[0xE4] = s(Zp, 3, false); // CPX
    t[0xE5] = s(Zp, 3, false); // SBC
    t[0xE6] = s(Zp, 5, false); // INC
    t[0xE8] = s(Imp, 2, false); // INX
    t[0xE9] = s(Imm, 2, false); // SBC
    t[0xEA] = s(Imp, 2, false); // NOP
    t[0xEC] = s(Abs, 4, false); // CPX
    t[0xED] = s(Abs, 4, false); // SBC
    t[0xEE] = s(Abs, 6, false); // INC
    // Row 0xF_
    t[0xF0] = s(Rel, 2, true); // BEQ
    t[0xF1] = s(IndY, 5, true); // SBC
    t[0xF5] = s(ZpX, 4, false); // SBC
    t[0xF6] = s(ZpX, 6, false); // INC
    t[0xF8] = s(Imp, 2, false); // SED
    t[0xF9] = s(AbsY, 4, true); // SBC
    t[0xFD] = s(AbsX, 4, true); // SBC
    t[0xFE] = s(AbsX, 7, false); // INC

    t
}

pub(crate) const OP_TABLE: [Option<OpInfo>; 256] = build_op_table();

const fn build_cycle_table() -> CycleTable {
    let mut base = [0u8; 256];
    let mut extra = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        if let Some(info) = OP_TABLE[i] {
            base[i] = info.base_cycles;
            extra[i] = if info.page_cross { 1 } else { 0 };
        }
        i += 1;
    }
    CycleTable::new(base, extra)
}

/// Exact MOS 6502 base cycles and page-cross penalty table (151 documented opcodes).
pub const CYCLE_TABLE: CycleTable = build_cycle_table();

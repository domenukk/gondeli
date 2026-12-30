// SPDX-License-Identifier: MIT OR Apache-2.0
//! Minimal, strongly-typed, zero-`unsafe` ARMv8-A A64 (AArch64) machine-code assembler for
//! Tier-1 baseline code generation.
//!
//! Emits little-endian 32-bit baseline A64 instructions with checked forward/backward branch
//! label fixups (`B`, `B.cond`, `CBZ`, `CBNZ`). Compiles on all non-Wasm host architectures so
//! AArch64 code generation can be cross-compiled, decoded, and emulated on `x86_64` hosts.

#![forbid(unsafe_code)]

/// Byte length of every ARMv8-A A64 instruction (`4` bytes).
pub const A64_INSN_BYTES: usize = 4;
/// Minimum signed unscaled byte offset (`simm9`) for `LDUR`/`STUR`.
pub const MIN_SIMM9: i32 = -256;
/// Maximum signed unscaled byte offset (`simm9`) for `LDUR`/`STUR`.
pub const MAX_SIMM9: i32 = 255;
/// Canonical AArch64 `NOP` (`0xD503_201F`).
// PUBLIC-SDK: Canonical ARMv8-A NOP encoding shared with callers inspecting emitted A64 buffers.
pub const OP_NOP: u32 = 0xD503_201F;

const LANE_BITS: u32 = 16;
const LANE_COUNT: usize = 4;
const MAX_HW_64: u8 = 3;
const MAX_HW_32: u8 = 1;
const LANE_ZERO: u16 = 0x0000;
const LANE_ONES: u16 = 0xFFFF;
const REG_CODE_31: u32 = 31;
const INSN_ALIGN_MASK: usize = A64_INSN_BYTES - 1;
const INSN_ALIGN_SHIFT: u32 = 2;
const MAX_UIMM12: u32 = 0xFFF;
const MIN_PAIR_IMM7: i32 = -64;
const MAX_PAIR_IMM7: i32 = 63;
const PAIR_SCALE_64: i32 = 8;
const BITS_64: u8 = 64;
const IMMS_BYTE: u8 = 7;
const IMMS_HALF: u8 = 15;
const IMMS_WORD: u8 = 31;
const IMMS_DOUBLE: u8 = 63;

const SHIFT_RN: u32 = 5;
const SHIFT_IMM16: u32 = 5;
const SHIFT_IMM19: u32 = 5;
const SHIFT_RT2: u32 = 10;
const SHIFT_RA: u32 = 10;
const SHIFT_IMMS: u32 = 10;
const SHIFT_IMM12: u32 = 10;
const SHIFT_COND_CSEL: u32 = 12;
const SHIFT_SIMM9: u32 = 12;
const SHIFT_IMM7: u32 = 15;
const SHIFT_RM: u32 = 16;
const SHIFT_IMMR: u32 = 16;
const SHIFT_HW: u32 = 21;
const ADD_IMM_LSL12_BIT: u32 = 1 << 22;

const MASK_REG: u32 = 0x1F;
const MASK_COND: u32 = 0x0F;
const MASK_IMM2: u32 = 0x03;
const MASK_IMM6: u32 = 0x3F;
const MASK_IMM7: u32 = 0x7F;
const MASK_SIMM9: u32 = 0x1FF;
const MASK_IMM12: u32 = 0xFFF;
const MASK_IMM16: u32 = 0xFFFF;
const MASK_IMM19: u32 = 0x0007_FFFF;
const MASK_IMM26: u32 = 0x03FF_FFFF;

const IMM26_MIN_WORDS: i64 = -(1 << 25);
const IMM26_MAX_WORDS: i64 = (1 << 25) - 1;
const IMM19_MIN_WORDS: i64 = -(1 << 18);
const IMM19_MAX_WORDS: i64 = (1 << 18) - 1;

// Opcode templates (ARMv8-A A64 Architecture Reference Manual).
const OP_B: u32 = 0x1400_0000;
const OP_B_COND: u32 = 0x5400_0000;
const OP_CBZ_32: u32 = 0x3400_0000;
const OP_CBNZ_32: u32 = 0x3500_0000;
const OP_CBZ_64: u32 = 0xB400_0000;
const OP_CBNZ_64: u32 = 0xB500_0000;
const OP_BR: u32 = 0xD61F_0000;
const OP_BLR: u32 = 0xD63F_0000;
const OP_RET: u32 = 0xD65F_0000;

const OP_MOVN_32: u32 = 0x1280_0000;
const OP_MOVZ_32: u32 = 0x5280_0000;
const OP_MOVK_32: u32 = 0x7280_0000;
const OP_MOVN_64: u32 = 0x9280_0000;
const OP_MOVZ_64: u32 = 0xD280_0000;
const OP_MOVK_64: u32 = 0xF280_0000;

const OP_ADD_IMM_64: u32 = 0x9100_0000;
const OP_ADDS_IMM_64: u32 = 0xB100_0000;
const OP_SUB_IMM_64: u32 = 0xD100_0000;
const OP_SUBS_IMM_64: u32 = 0xF100_0000;
const OP_ADD_REG_64: u32 = 0x8B00_0000;
const OP_ADDS_REG_64: u32 = 0xAB00_0000;
const OP_SUB_REG_64: u32 = 0xCB00_0000;
const OP_SUBS_REG_64: u32 = 0xEB00_0000;
const OP_ADDS_REG_32: u32 = 0x2B00_0000;
const OP_SUBS_REG_32: u32 = 0x6B00_0000;

const OP_AND_REG_64: u32 = 0x8A00_0000;
const OP_ORR_REG_64: u32 = 0xAA00_0000;
const OP_ORN_REG_64: u32 = 0xAA20_0000;
const OP_EOR_REG_64: u32 = 0xCA00_0000;
const OP_ANDS_REG_64: u32 = 0xEA00_0000;
const OP_AND_IMM_64: u32 = 0x9200_0000;
const OP_ORR_IMM_64: u32 = 0xB200_0000;
const OP_EOR_IMM_64: u32 = 0xD200_0000;
const OP_ANDS_IMM_64: u32 = 0xF200_0000;
const SHIFT_LOG_N: u32 = 22;

const OP_LSLV_64: u32 = 0x9AC0_2000;
const OP_LSRV_64: u32 = 0x9AC0_2400;
const OP_ASRV_64: u32 = 0x9AC0_2800;
const OP_SBFM_64: u32 = 0x9340_0000;
const OP_UBFM_64: u32 = 0xD340_0000;
const OP_CLZ_64: u32 = 0xDAC0_1000;

const OP_MADD_64: u32 = 0x9B00_0000;
const OP_MSUB_64: u32 = 0x9B00_8000;
const OP_SMULH: u32 = 0x9B40_7C00;
const OP_UMULH: u32 = 0x9BC0_7C00;
const OP_UDIV_64: u32 = 0x9AC0_0800;
const OP_SDIV_64: u32 = 0x9AC0_0C00;

const OP_CSEL_64: u32 = 0x9A80_0000;
const OP_CSINC_64: u32 = 0x9A80_0400;

// Load/store unsigned scaled immediate.
const OP_STRB_UOFF: u32 = 0x3900_0000;
const OP_LDRB_UOFF: u32 = 0x3940_0000;
const OP_LDRSB_UOFF: u32 = 0x3980_0000;
const OP_STRH_UOFF: u32 = 0x7900_0000;
const OP_LDRH_UOFF: u32 = 0x7940_0000;
const OP_LDRSH_UOFF: u32 = 0x7980_0000;
const OP_STRW_UOFF: u32 = 0xB900_0000;
const OP_LDRW_UOFF: u32 = 0xB940_0000;
const OP_LDRSW_UOFF: u32 = 0xB980_0000;
const OP_STRX_UOFF: u32 = 0xF900_0000;
const OP_LDRX_UOFF: u32 = 0xF940_0000;

// Load/store unscaled signed 9-bit immediate.
const OP_STURB: u32 = 0x3800_0000;
const OP_LDURB: u32 = 0x3840_0000;
const OP_LDURSB: u32 = 0x3880_0000;
const OP_STURH: u32 = 0x7800_0000;
const OP_LDURH: u32 = 0x7840_0000;
const OP_LDURSH: u32 = 0x7880_0000;
const OP_STURW: u32 = 0xB800_0000;
const OP_LDURW: u32 = 0xB840_0000;
const OP_LDURSW: u32 = 0xB880_0000;
const OP_STURX: u32 = 0xF800_0000;
const OP_LDURX: u32 = 0xF840_0000;

// Load/store register offset (`[Xn|SP, Xm]`, `option = 0b011` UXTX, `S = 0`).
const OP_STRB_REG: u32 = 0x3820_6800;
const OP_LDRB_REG: u32 = 0x3860_6800;
const OP_LDRSB_REG: u32 = 0x38A0_6800;
const OP_STRH_REG: u32 = 0x7820_6800;
const OP_LDRH_REG: u32 = 0x7860_6800;
const OP_LDRSH_REG: u32 = 0x78A0_6800;
const OP_STRW_REG: u32 = 0xB820_6800;
const OP_LDRW_REG: u32 = 0xB860_6800;
const OP_LDRSW_REG: u32 = 0xB8A0_6800;
const OP_STRX_REG: u32 = 0xF820_6800;
const OP_LDRX_REG: u32 = 0xF860_6800;

// Load/store pair (64-bit).
const OP_STP_SIGNED: u32 = 0xA900_0000;
const OP_LDP_SIGNED: u32 = 0xA940_0000;
const OP_STP_PRE: u32 = 0xA980_0000;
const OP_LDP_POST: u32 = 0xA8C0_0000;

/// 64-bit AArch64 general-purpose register, distinguishing `Sp` from `Xzr` in the type system
/// so encoding mistakes on register 31 are rejected at emission time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Reg64 {
    /// `x0`
    X0 = 0,
    /// `x1`
    X1 = 1,
    /// `x2`
    X2 = 2,
    /// `x3`
    X3 = 3,
    /// `x4`
    X4 = 4,
    /// `x5`
    X5 = 5,
    /// `x6`
    X6 = 6,
    /// `x7`
    X7 = 7,
    /// `x8`
    X8 = 8,
    /// `x9`
    X9 = 9,
    /// `x10`
    X10 = 10,
    /// `x11`
    X11 = 11,
    /// `x12`
    X12 = 12,
    /// `x13`
    X13 = 13,
    /// `x14`
    X14 = 14,
    /// `x15`
    X15 = 15,
    /// `x16` (`IP0`)
    X16 = 16,
    /// `x17` (`IP1`)
    X17 = 17,
    /// `x18` (platform register)
    X18 = 18,
    /// `x19` (callee-saved)
    X19 = 19,
    /// `x20` (callee-saved)
    X20 = 20,
    /// `x21` (callee-saved)
    X21 = 21,
    /// `x22` (callee-saved)
    X22 = 22,
    /// `x23` (callee-saved)
    X23 = 23,
    /// `x24` (callee-saved)
    X24 = 24,
    /// `x25` (callee-saved)
    X25 = 25,
    /// `x26` (callee-saved)
    X26 = 26,
    /// `x27` (callee-saved)
    X27 = 27,
    /// `x28` (callee-saved)
    X28 = 28,
    /// `x29` (`FP`)
    X29 = 29,
    /// `x30` (`LR`)
    X30 = 30,
    /// Stack pointer `sp` (encoding `31` in `Xn|SP` / `Xd|SP` positions).
    Sp = 31,
    /// Zero register `xzr` (encoding `31` in `Xn` / `Xd` / `Xm` positions).
    Xzr = 32,
}

impl Reg64 {
    /// Returns the raw 5-bit architectural register number (`0..=31`).
    #[inline]
    #[must_use]
    pub const fn code(self) -> u32 {
        let raw = self as u8 as u32;
        if raw > REG_CODE_31 { REG_CODE_31 } else { raw }
    }

    #[inline]
    const fn gp_code(self) -> u32 {
        assert!(!matches!(self, Self::Sp), "SP not valid in GP/XZR operand");
        self.code() & MASK_REG
    }

    #[inline]
    const fn sp_code(self) -> u32 {
        assert!(!matches!(self, Self::Xzr), "XZR not valid in SP operand");
        self.code() & MASK_REG
    }

    /// Returns the matching 32-bit `W` view of this 64-bit register.
    #[inline]
    #[must_use]
    pub const fn as_w(self) -> Reg32 {
        Reg32(self)
    }
}

/// 32-bit AArch64 general-purpose register (`w0..=w30`, `wsp`, `wzr`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Reg32(Reg64);

impl Reg32 {
    /// Returns the raw 5-bit architectural register number (`0..=31`).
    #[inline]
    #[must_use]
    pub const fn code(self) -> u32 {
        self.0.code()
    }

    #[inline]
    const fn gp_code(self) -> u32 {
        self.0.gp_code()
    }
}

/// Standard AArch64 4-bit condition codes (`0x0..=0xE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Cond {
    /// Equal (`Z == 1`).
    Eq = 0x0,
    /// Not equal (`Z == 0`).
    Ne = 0x1,
    /// Carry set / unsigned higher or same (`C == 1`).
    Cs = 0x2,
    /// Carry clear / unsigned lower (`C == 0`).
    Cc = 0x3,
    /// Minus / negative (`N == 1`).
    Mi = 0x4,
    /// Plus / positive or zero (`N == 0`).
    Pl = 0x5,
    /// Signed overflow (`V == 1`).
    Vs = 0x6,
    /// No signed overflow (`V == 0`).
    Vc = 0x7,
    /// Unsigned higher (`C == 1 && Z == 0`).
    Hi = 0x8,
    /// Unsigned lower or same (`!(C == 1 && Z == 0)`).
    Ls = 0x9,
    /// Signed greater than or equal (`N == V`).
    Ge = 0xA,
    /// Signed less than (`N != V`).
    Lt = 0xB,
    /// Signed greater than (`Z == 0 && N == V`).
    Gt = 0xC,
    /// Signed less than or equal (`!(Z == 0 && N == V)`).
    Le = 0xD,
    /// Always (unconditional).
    Al = 0xE,
}

impl Cond {
    /// Returns the logical inverse of this condition code (`Eq <-> Ne`, etc.).
    #[inline]
    #[must_use]
    pub const fn invert(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Cs => Self::Cc,
            Self::Cc => Self::Cs,
            Self::Mi => Self::Pl,
            Self::Pl => Self::Mi,
            Self::Vs => Self::Vc,
            Self::Vc => Self::Vs,
            Self::Hi => Self::Ls,
            Self::Ls => Self::Hi,
            Self::Ge => Self::Lt,
            Self::Lt => Self::Ge,
            Self::Gt => Self::Le,
            Self::Le => Self::Gt,
            Self::Al => Self::Al,
        }
    }

    #[inline]
    const fn code(self) -> u32 {
        (self as u32) & MASK_COND
    }
}

/// Scalar memory access width supported by AArch64 `LDR`/`STR` instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemWidth {
    /// 1-byte (`8`-bit) access.
    B1,
    /// 2-byte (`16`-bit) access.
    B2,
    /// 4-byte (`32`-bit) access.
    B4,
    /// 8-byte (`64`-bit) access.
    B8,
}

impl MemWidth {
    /// Converts a byte count (`1`, `2`, `4`, or `8`) into a [`MemWidth`].
    #[inline]
    #[must_use]
    pub const fn from_bytes(bytes: u8) -> Option<Self> {
        match bytes {
            1 => Some(Self::B1),
            2 => Some(Self::B2),
            4 => Some(Self::B4),
            8 => Some(Self::B8),
            _ => None,
        }
    }

    /// Returns the access size in bytes.
    #[inline]
    #[must_use]
    pub const fn bytes(self) -> u32 {
        1u32 << self.scale_shift()
    }

    /// Returns the log2 scaling shift for unsigned-offset `LDR`/`STR` immediates.
    #[inline]
    #[must_use]
    pub const fn scale_shift(self) -> u32 {
        match self {
            Self::B1 => 0,
            Self::B2 => 1,
            Self::B4 => 2,
            Self::B8 => 3,
        }
    }
}

/// Opaque forward/backward branch label managed by [`A64Asm`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Label(usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FixupKind {
    Branch26,
    Branch19,
}

#[derive(Clone, Copy, Debug)]
struct Fixup {
    insn_off: usize,
    label: Label,
    kind: FixupKind,
}

/// Compact ARMv8-A A64 little-endian instruction emitter with checked label resolution.
#[derive(Debug, Default)]
pub struct A64Asm {
    buf: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
}

impl A64Asm {
    /// Creates an empty assembler with at least `cap_bytes` of reserved output capacity.
    #[must_use]
    pub fn with_capacity(cap_bytes: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap_bytes),
            labels: Vec::new(),
            fixups: Vec::new(),
        }
    }

    /// Clears the buffer, labels, and fixups while keeping allocated capacities for reuse.
    #[inline]
    pub(crate) fn reset(&mut self) {
        self.buf.clear();
        self.labels.clear();
        self.fixups.clear();
    }

    /// Resolves every recorded branch fixup in place and returns a slice of the assembled bytes.
    ///
    /// # Errors
    /// Returns a static diagnostic string if any label is unbound, misaligned, or out of range.
    pub(crate) fn finish_in_place(&mut self) -> Result<&[u8], &'static str> {
        for &fixup in &self.fixups {
            let Some(target) = self.labels[fixup.label.0] else {
                return Err("unbound aarch64 label");
            };
            if ((target | fixup.insn_off) & INSN_ALIGN_MASK) != 0 {
                return Err("misaligned aarch64 branch fixup");
            }
            let delta_bytes = (target as i128) - (fixup.insn_off as i128);
            let Ok(delta_words) = i64::try_from(delta_bytes >> INSN_ALIGN_SHIFT) else {
                return Err("aarch64 branch offset overflow");
            };
            let end = fixup.insn_off + A64_INSN_BYTES;
            let raw = u32::from_le_bytes([
                self.buf[fixup.insn_off],
                self.buf[fixup.insn_off + 1],
                self.buf[fixup.insn_off + 2],
                self.buf[fixup.insn_off + 3],
            ]);
            let patched = match fixup.kind {
                FixupKind::Branch26 => {
                    if !(IMM26_MIN_WORDS..=IMM26_MAX_WORDS).contains(&delta_words) {
                        return Err("aarch64 B imm26 branch out of range");
                    }
                    raw | ((delta_words as u32) & MASK_IMM26)
                }
                FixupKind::Branch19 => {
                    if !(IMM19_MIN_WORDS..=IMM19_MAX_WORDS).contains(&delta_words) {
                        return Err("aarch64 B.cond/CBZ/CBNZ imm19 branch out of range");
                    }
                    raw | (((delta_words as u32) & MASK_IMM19) << SHIFT_IMM19)
                }
            };
            self.buf[fixup.insn_off..end].copy_from_slice(&patched.to_le_bytes());
        }
        self.fixups.clear();
        Ok(&self.buf)
    }

    /// Returns the current byte offset into the instruction buffer (always a multiple of 4).
    #[inline]
    #[must_use]
    pub fn offset(&self) -> usize {
        self.buf.len()
    }

    /// Returns the assembled machine-code byte slice after [`Self::finish_in_place`].
    #[cfg(target_arch = "aarch64")]
    #[inline]
    #[must_use]
    pub(crate) fn code(&self) -> &[u8] {
        &self.buf
    }

    /// Allocates a new unbound branch target [`Label`].
    pub fn new_label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    /// Binds `label` to the current instruction offset.
    pub fn bind(&mut self, label: Label) {
        assert!(self.labels[label.0].is_none(), "aarch64 label bound twice");
        self.labels[label.0] = Some(self.buf.len());
    }

    /// Resolves every recorded branch fixup and returns the assembled little-endian bytes.
    ///
    /// # Errors
    /// Returns a static diagnostic string if any label is unbound, misaligned, or out of range.
    pub fn finish(mut self) -> Result<Vec<u8>, &'static str> {
        let _slice = self.finish_in_place()?;
        Ok(self.buf)
    }

    #[inline]
    fn emit(&mut self, insn: u32) {
        self.buf.extend_from_slice(&insn.to_le_bytes());
    }

    fn emit_branch(&mut self, base: u32, label: Label, kind: FixupKind) {
        let insn_off = self.buf.len();
        self.emit(base);
        self.fixups.push(Fixup {
            insn_off,
            label,
            kind,
        });
    }

    #[inline]
    fn emit_rrr(&mut self, base: u32, rd: u32, rn: u32, rm: u32) {
        self.emit(base | (rm << SHIFT_RM) | (rn << SHIFT_RN) | rd);
    }

    #[inline]
    fn emit_mov_wide(&mut self, base: u32, rd: u32, imm16: u16, hw: u8, max_hw: u8) {
        assert!(hw <= max_hw, "movz/movk/movn hw out of range");
        let h = (u32::from(hw) & MASK_IMM2) << SHIFT_HW;
        let i = (u32::from(imm16) & MASK_IMM16) << SHIFT_IMM16;
        self.emit(base | h | i | rd);
    }

    #[inline]
    fn emit_addsub_imm(&mut self, base: u32, rd: u32, rn: Reg64, imm12: u16, shift12: bool) {
        let imm = u32::from(imm12);
        assert!(imm <= MASK_IMM12, "add/sub imm12 out of range");
        let sh = if shift12 { ADD_IMM_LSL12_BIT } else { 0 };
        self.emit(base | sh | (imm << SHIFT_IMM12) | (rn.sp_code() << SHIFT_RN) | rd);
    }

    #[inline]
    fn emit_bfm(&mut self, base: u32, rd: Reg64, rn: Reg64, immr: u8, imms: u8) {
        assert!(immr < BITS_64 && imms < BITS_64, "bfm imm out of range");
        let r = (u32::from(immr) & MASK_IMM6) << SHIFT_IMMR;
        let s = (u32::from(imms) & MASK_IMM6) << SHIFT_IMMS;
        self.emit(base | r | s | (rn.gp_code() << SHIFT_RN) | rd.gp_code());
    }

    // --- Control flow ---

    /// Emits `NOP` (`0xD503_201F`) and returns its byte offset.
    pub fn nop(&mut self) -> usize {
        let off = self.buf.len();
        self.emit(OP_NOP);
        off
    }
    /// Emits `B label` (`imm26`, `±128 MiB`).
    pub fn b(&mut self, label: Label) {
        self.emit_branch(OP_B, label, FixupKind::Branch26);
    }
    /// Emits `B.<cond> label` (`imm19`, `±1 MiB`).
    pub fn b_cond(&mut self, cond: Cond, label: Label) {
        self.emit_branch(OP_B_COND | cond.code(), label, FixupKind::Branch19);
    }
    /// Emits `CBZ Xt, label` (`imm19`, `±1 MiB`).
    pub fn cbz(&mut self, rt: Reg64, label: Label) {
        self.emit_branch(OP_CBZ_64 | rt.gp_code(), label, FixupKind::Branch19);
    }
    /// Emits `CBNZ Xt, label` (`imm19`, `±1 MiB`).
    pub fn cbnz(&mut self, rt: Reg64, label: Label) {
        self.emit_branch(OP_CBNZ_64 | rt.gp_code(), label, FixupKind::Branch19);
    }
    /// Emits `CBZ Wt, label` (`imm19`, `±1 MiB`).
    pub fn cbz_w(&mut self, rt: Reg32, label: Label) {
        self.emit_branch(OP_CBZ_32 | rt.gp_code(), label, FixupKind::Branch19);
    }
    /// Emits `CBNZ Wt, label` (`imm19`, `±1 MiB`).
    pub fn cbnz_w(&mut self, rt: Reg32, label: Label) {
        self.emit_branch(OP_CBNZ_32 | rt.gp_code(), label, FixupKind::Branch19);
    }
    /// Emits `BR Xn`.
    pub fn br(&mut self, rn: Reg64) {
        self.emit(OP_BR | (rn.gp_code() << SHIFT_RN));
    }
    /// Emits `BLR Xn`.
    pub fn blr(&mut self, rn: Reg64) {
        self.emit(OP_BLR | (rn.gp_code() << SHIFT_RN));
    }
    /// Emits `RET Xn`.
    pub fn ret_reg(&mut self, rn: Reg64) {
        self.emit(OP_RET | (rn.gp_code() << SHIFT_RN));
    }
    /// Emits `RET` (`RET X30`).
    pub fn ret(&mut self) {
        self.ret_reg(Reg64::X30);
    }

    // --- Moves & immediates ---

    /// Emits `MOVZ Xd, #imm16, LSL #(hw * 16)`.
    pub fn movz(&mut self, rd: Reg64, imm16: u16, hw: u8) {
        self.emit_mov_wide(OP_MOVZ_64, rd.gp_code(), imm16, hw, MAX_HW_64);
    }
    /// Emits `MOVK Xd, #imm16, LSL #(hw * 16)`.
    pub fn movk(&mut self, rd: Reg64, imm16: u16, hw: u8) {
        self.emit_mov_wide(OP_MOVK_64, rd.gp_code(), imm16, hw, MAX_HW_64);
    }
    /// Emits `MOVN Xd, #imm16, LSL #(hw * 16)`.
    pub fn movn(&mut self, rd: Reg64, imm16: u16, hw: u8) {
        self.emit_mov_wide(OP_MOVN_64, rd.gp_code(), imm16, hw, MAX_HW_64);
    }
    /// Emits `MOVZ Wd, #imm16, LSL #(hw * 16)` (zero-extends to 64 bits).
    pub fn movz_w(&mut self, rd: Reg32, imm16: u16, hw: u8) {
        self.emit_mov_wide(OP_MOVZ_32, rd.gp_code(), imm16, hw, MAX_HW_32);
    }
    /// Emits `MOVK Wd, #imm16, LSL #(hw * 16)`.
    pub fn movk_w(&mut self, rd: Reg32, imm16: u16, hw: u8) {
        self.emit_mov_wide(OP_MOVK_32, rd.gp_code(), imm16, hw, MAX_HW_32);
    }
    /// Emits `MOVN Wd, #imm16, LSL #(hw * 16)`.
    pub fn movn_w(&mut self, rd: Reg32, imm16: u16, hw: u8) {
        self.emit_mov_wide(OP_MOVN_32, rd.gp_code(), imm16, hw, MAX_HW_32);
    }

    /// Materializes an arbitrary 64-bit constant into `rd` using minimal `MOVZ`/`MOVN`/`MOVK`.
    pub fn mov_imm64(&mut self, rd: Reg64, imm: u64) {
        if imm == 0 {
            self.movz(rd, LANE_ZERO, 0);
            return;
        }
        if imm == u64::MAX {
            self.movn(rd, LANE_ZERO, 0);
            return;
        }
        let lanes: [u16; LANE_COUNT] = [
            imm as u16,
            (imm >> LANE_BITS) as u16,
            (imm >> (LANE_BITS * 2)) as u16,
            (imm >> (LANE_BITS * 3)) as u16,
        ];
        let zeros = lanes.iter().filter(|&&v| v == LANE_ZERO).count();
        let ones = lanes.iter().filter(|&&v| v == LANE_ONES).count();
        let use_movn = ones > zeros;
        let skip_val = if use_movn { LANE_ONES } else { LANE_ZERO };
        let mut first = true;
        for (idx, &lane) in lanes.iter().enumerate() {
            if lane == skip_val {
                continue;
            }
            let hw = idx as u8;
            if first {
                if use_movn {
                    self.movn(rd, !lane, hw);
                } else {
                    self.movz(rd, lane, hw);
                }
                first = false;
            } else {
                self.movk(rd, lane, hw);
            }
        }
    }

    /// Materializes an arbitrary 32-bit constant into `rd` (zero-extended to 64 bits).
    pub fn mov_imm32(&mut self, rd: Reg32, imm: u32) {
        let lo = imm as u16;
        let hi = (imm >> LANE_BITS) as u16;
        if hi == LANE_ZERO {
            self.movz_w(rd, lo, 0);
        } else if lo == LANE_ZERO {
            self.movz_w(rd, hi, 1);
        } else if hi == LANE_ONES {
            self.movn_w(rd, !lo, 0);
        } else if lo == LANE_ONES {
            self.movn_w(rd, !hi, 1);
        } else {
            self.movz_w(rd, lo, 0);
            self.movk_w(rd, hi, 1);
        }
    }

    /// Moves `src` into `dst`, using `ADD #0` when `SP` is involved and `ORR XZR` otherwise.
    pub fn mov(&mut self, dst: Reg64, src: Reg64) {
        if dst == src {
            return;
        }
        if matches!(dst, Reg64::Sp) || matches!(src, Reg64::Sp) {
            self.add_imm(dst, src, 0, false);
        } else {
            self.orr(dst, Reg64::Xzr, src);
        }
    }

    // --- Add / Subtract / Logical ---

    /// Emits `ADD Xd|SP, Xn|SP, #imm12{, LSL #12}`.
    pub fn add_imm(&mut self, rd: Reg64, rn: Reg64, imm12: u16, shift12: bool) {
        self.emit_addsub_imm(OP_ADD_IMM_64, rd.sp_code(), rn, imm12, shift12);
    }
    /// Emits `ADDS Xd, Xn|SP, #imm12{, LSL #12}`.
    pub fn adds_imm(&mut self, rd: Reg64, rn: Reg64, imm12: u16, shift12: bool) {
        self.emit_addsub_imm(OP_ADDS_IMM_64, rd.gp_code(), rn, imm12, shift12);
    }
    /// Emits `SUB Xd|SP, Xn|SP, #imm12{, LSL #12}`.
    pub fn sub_imm(&mut self, rd: Reg64, rn: Reg64, imm12: u16, shift12: bool) {
        self.emit_addsub_imm(OP_SUB_IMM_64, rd.sp_code(), rn, imm12, shift12);
    }
    /// Emits `SUBS Xd, Xn|SP, #imm12{, LSL #12}`.
    pub fn subs_imm(&mut self, rd: Reg64, rn: Reg64, imm12: u16, shift12: bool) {
        self.emit_addsub_imm(OP_SUBS_IMM_64, rd.gp_code(), rn, imm12, shift12);
    }
    /// Emits `ADD Xd, Xn, Xm`.
    pub fn add(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit_rrr(OP_ADD_REG_64, rd.gp_code(), rn.gp_code(), rm.gp_code());
    }
    /// Emits `ADDS Xd, Xn, Xm`.
    pub fn adds(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit_rrr(OP_ADDS_REG_64, rd.gp_code(), rn.gp_code(), rm.gp_code());
    }
    /// Emits `ADDS Wd, Wn, Wm`.
    pub fn adds_w(&mut self, rd: Reg32, rn: Reg32, rm: Reg32) {
        self.emit_rrr(OP_ADDS_REG_32, rd.gp_code(), rn.gp_code(), rm.gp_code());
    }
    /// Emits `SUB Xd, Xn, Xm`.
    pub fn sub(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit_rrr(OP_SUB_REG_64, rd.gp_code(), rn.gp_code(), rm.gp_code());
    }
    /// Emits `SUBS Xd, Xn, Xm`.
    pub fn subs(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit_rrr(OP_SUBS_REG_64, rd.gp_code(), rn.gp_code(), rm.gp_code());
    }
    /// Emits `SUBS Wd, Wn, Wm`.
    pub fn subs_w(&mut self, rd: Reg32, rn: Reg32, rm: Reg32) {
        self.emit_rrr(OP_SUBS_REG_32, rd.gp_code(), rn.gp_code(), rm.gp_code());
    }
    /// Emits `NEG Xd, Xm` (`SUB Xd, XZR, Xm`).
    pub fn neg(&mut self, rd: Reg64, rm: Reg64) {
        self.sub(rd, Reg64::Xzr, rm);
    }
    /// Emits `CMP Xn, Xm` (`SUBS XZR, Xn, Xm`).
    pub fn cmp(&mut self, rn: Reg64, rm: Reg64) {
        self.subs(Reg64::Xzr, rn, rm);
    }
    /// Emits `CMP Wn, Wm` (`SUBS WZR, Wn, Wm`).
    pub fn cmp_w(&mut self, rn: Reg32, rm: Reg32) {
        self.subs_w(Reg64::Xzr.as_w(), rn, rm);
    }
    /// Emits `CMP Xn|SP, #imm12` (`SUBS XZR, Xn|SP, #imm12`).
    pub fn cmp_imm(&mut self, rn: Reg64, imm12: u16) {
        self.subs_imm(Reg64::Xzr, rn, imm12, false);
    }
    /// Emits `AND Xd, Xn, Xm`.
    pub fn and(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit_rrr(OP_AND_REG_64, rd.gp_code(), rn.gp_code(), rm.gp_code());
    }
    /// Emits `ORR Xd, Xn, Xm`.
    pub fn orr(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit_rrr(OP_ORR_REG_64, rd.gp_code(), rn.gp_code(), rm.gp_code());
    }
    /// Emits `EOR Xd, Xn, Xm`.
    pub fn eor(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit_rrr(OP_EOR_REG_64, rd.gp_code(), rn.gp_code(), rm.gp_code());
    }
    /// Emits `MVN Xd, Xm` (`ORN Xd, XZR, Xm`).
    pub fn mvn(&mut self, rd: Reg64, rm: Reg64) {
        self.emit_rrr(OP_ORN_REG_64, rd.gp_code(), REG_CODE_31, rm.gp_code());
    }
    /// Emits `TST Xn, Xm` (`ANDS XZR, Xn, Xm`).
    pub fn tst(&mut self, rn: Reg64, rm: Reg64) {
        self.emit_rrr(OP_ANDS_REG_64, REG_CODE_31, rn.gp_code(), rm.gp_code());
    }
    #[inline]
    fn emit_logical_imm(&mut self, base: u32, rd_code: u32, rn: Reg64, enc: (u8, u8, u8)) {
        let (n, immr, imms) = enc;
        self.emit(
            base | (u32::from(n) << SHIFT_LOG_N)
                | (u32::from(immr) << SHIFT_IMMR)
                | (u32::from(imms) << SHIFT_IMMS)
                | (rn.gp_code() << SHIFT_RN)
                | rd_code,
        );
    }
    /// Emits `AND Xd|SP, Xn, #imm` when `imm` is a valid 64-bit AArch64 bitmask immediate.
    pub fn try_and_imm(&mut self, rd: Reg64, rn: Reg64, imm: u64) -> bool {
        let Some(enc) = encode_logical_imm64(imm) else {
            return false;
        };
        self.emit_logical_imm(OP_AND_IMM_64, rd.sp_code(), rn, enc);
        true
    }
    /// Emits `ORR Xd|SP, Xn, #imm` when `imm` is a valid 64-bit AArch64 bitmask immediate.
    pub fn try_orr_imm(&mut self, rd: Reg64, rn: Reg64, imm: u64) -> bool {
        let Some(enc) = encode_logical_imm64(imm) else {
            return false;
        };
        self.emit_logical_imm(OP_ORR_IMM_64, rd.sp_code(), rn, enc);
        true
    }
    /// Emits `EOR Xd|SP, Xn, #imm` when `imm` is a valid 64-bit AArch64 bitmask immediate.
    pub fn try_eor_imm(&mut self, rd: Reg64, rn: Reg64, imm: u64) -> bool {
        let Some(enc) = encode_logical_imm64(imm) else {
            return false;
        };
        self.emit_logical_imm(OP_EOR_IMM_64, rd.sp_code(), rn, enc);
        true
    }
    /// Emits `TST Xn, #imm` (`ANDS XZR, Xn, #imm`) when `imm` is a valid 64-bit bitmask immediate.
    pub fn try_tst_imm(&mut self, rn: Reg64, imm: u64) -> bool {
        let Some(enc) = encode_logical_imm64(imm) else {
            return false;
        };
        self.emit_logical_imm(OP_ANDS_IMM_64, REG_CODE_31, rn, enc);
        true
    }

    // --- Shifts, bitfield, multiply, divide & conditional select ---

    /// Emits `LSLV Xd, Xn, Xm`.
    pub fn lslv(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit_rrr(OP_LSLV_64, rd.gp_code(), rn.gp_code(), rm.gp_code());
    }
    /// Emits `LSRV Xd, Xn, Xm`.
    pub fn lsrv(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit_rrr(OP_LSRV_64, rd.gp_code(), rn.gp_code(), rm.gp_code());
    }
    /// Emits `ASRV Xd, Xn, Xm`.
    pub fn asrv(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit_rrr(OP_ASRV_64, rd.gp_code(), rn.gp_code(), rm.gp_code());
    }
    /// Emits `UBFM Xd, Xn, #immr, #imms`.
    pub fn ubfm(&mut self, rd: Reg64, rn: Reg64, immr: u8, imms: u8) {
        self.emit_bfm(OP_UBFM_64, rd, rn, immr, imms);
    }
    /// Emits `SBFM Xd, Xn, #immr, #imms`.
    pub fn sbfm(&mut self, rd: Reg64, rn: Reg64, immr: u8, imms: u8) {
        self.emit_bfm(OP_SBFM_64, rd, rn, immr, imms);
    }
    /// Emits `LSL Xd, Xn, #shift` (`0..=63`).
    pub fn lsl_imm(&mut self, rd: Reg64, rn: Reg64, shift: u8) {
        assert!(shift < BITS_64, "lsl_imm shift out of range");
        if shift == 0 {
            self.mov(rd, rn);
        } else {
            self.ubfm(rd, rn, BITS_64 - shift, IMMS_DOUBLE - shift);
        }
    }
    /// Emits `LSR Xd, Xn, #shift` (`0..=63`).
    pub fn lsr_imm(&mut self, rd: Reg64, rn: Reg64, shift: u8) {
        assert!(shift < BITS_64, "lsr_imm shift out of range");
        if shift == 0 {
            self.mov(rd, rn);
        } else {
            self.ubfm(rd, rn, shift, IMMS_DOUBLE);
        }
    }
    /// Emits `ASR Xd, Xn, #shift` (`0..=63`).
    pub fn asr_imm(&mut self, rd: Reg64, rn: Reg64, shift: u8) {
        assert!(shift < BITS_64, "asr_imm shift out of range");
        if shift == 0 {
            self.mov(rd, rn);
        } else {
            self.sbfm(rd, rn, shift, IMMS_DOUBLE);
        }
    }
    /// Zero-extends the low `width` bytes of `rn` into 64-bit `rd`.
    pub fn zext(&mut self, rd: Reg64, rn: Reg64, width: MemWidth) {
        match width {
            MemWidth::B1 => self.ubfm(rd, rn, 0, IMMS_BYTE),
            MemWidth::B2 => self.ubfm(rd, rn, 0, IMMS_HALF),
            MemWidth::B4 => self.ubfm(rd, rn, 0, IMMS_WORD),
            MemWidth::B8 => self.mov(rd, rn),
        }
    }
    /// Sign-extends the low `width` bytes of `rn` into 64-bit `rd`.
    pub fn sext(&mut self, rd: Reg64, rn: Reg64, width: MemWidth) {
        match width {
            MemWidth::B1 => self.sbfm(rd, rn, 0, IMMS_BYTE),
            MemWidth::B2 => self.sbfm(rd, rn, 0, IMMS_HALF),
            MemWidth::B4 => self.sbfm(rd, rn, 0, IMMS_WORD),
            MemWidth::B8 => self.mov(rd, rn),
        }
    }
    /// Emits `CLZ Xd, Xn`.
    pub fn clz(&mut self, rd: Reg64, rn: Reg64) {
        self.emit(OP_CLZ_64 | (rn.gp_code() << SHIFT_RN) | rd.gp_code());
    }
    /// Emits `MUL Xd, Xn, Xm` (`MADD Xd, Xn, Xm, XZR`).
    pub fn mul(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        let base = OP_MADD_64 | (REG_CODE_31 << SHIFT_RA);
        self.emit_rrr(base, rd.gp_code(), rn.gp_code(), rm.gp_code());
    }
    /// Emits `MSUB Xd, Xn, Xm, Xa` (`Xd = Xa - Xn * Xm`).
    pub fn msub(&mut self, rd: Reg64, rn: Reg64, rm: Reg64, ra: Reg64) {
        let base = OP_MSUB_64 | (ra.gp_code() << SHIFT_RA);
        self.emit_rrr(base, rd.gp_code(), rn.gp_code(), rm.gp_code());
    }
    /// Emits `UMULH Xd, Xn, Xm`.
    pub fn umulh(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit_rrr(OP_UMULH, rd.gp_code(), rn.gp_code(), rm.gp_code());
    }
    /// Emits `SMULH Xd, Xn, Xm`.
    pub fn smulh(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit_rrr(OP_SMULH, rd.gp_code(), rn.gp_code(), rm.gp_code());
    }
    /// Emits `UDIV Xd, Xn, Xm`.
    pub fn udiv(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit_rrr(OP_UDIV_64, rd.gp_code(), rn.gp_code(), rm.gp_code());
    }
    /// Emits `SDIV Xd, Xn, Xm`.
    pub fn sdiv(&mut self, rd: Reg64, rn: Reg64, rm: Reg64) {
        self.emit_rrr(OP_SDIV_64, rd.gp_code(), rn.gp_code(), rm.gp_code());
    }
    /// Emits `CSEL Xd, Xn, Xm, <cond>`.
    pub fn csel(&mut self, rd: Reg64, rn: Reg64, rm: Reg64, cond: Cond) {
        let base = OP_CSEL_64 | (cond.code() << SHIFT_COND_CSEL);
        self.emit_rrr(base, rd.gp_code(), rn.gp_code(), rm.gp_code());
    }
    /// Emits `CSINC Xd, Xn, Xm, <cond>`.
    pub fn csinc(&mut self, rd: Reg64, rn: Reg64, rm: Reg64, cond: Cond) {
        let base = OP_CSINC_64 | (cond.code() << SHIFT_COND_CSEL);
        self.emit_rrr(base, rd.gp_code(), rn.gp_code(), rm.gp_code());
    }
    /// Emits `CSET Xd, <cond>` (`CSINC Xd, XZR, XZR, invert(cond)`).
    pub fn cset(&mut self, rd: Reg64, cond: Cond) {
        if matches!(cond, Cond::Al) {
            self.movz(rd, 1, 0);
        } else {
            self.csinc(rd, Reg64::Xzr, Reg64::Xzr, cond.invert());
        }
    }

    // --- Load / Store ---

    fn select_ls_op(width: MemWidth, ops: [u32; 4]) -> u32 {
        ops[width.scale_shift() as usize]
    }
    /// Emits a zero-extending `LDR` with scaled unsigned byte offset `byte_off`.
    pub fn ldr_u(&mut self, rt: Reg64, rn: Reg64, byte_off: u32, width: MemWidth) {
        let op = Self::select_ls_op(
            width,
            [OP_LDRB_UOFF, OP_LDRH_UOFF, OP_LDRW_UOFF, OP_LDRX_UOFF],
        );
        self.emit_uoff_ls(op, rt, rn, byte_off, width);
    }
    /// Emits a sign-extending `LDRS*` (or 64-bit `LDR`) with scaled unsigned offset.
    pub fn ldr_s(&mut self, rt: Reg64, rn: Reg64, byte_off: u32, width: MemWidth) {
        let op = Self::select_ls_op(
            width,
            [OP_LDRSB_UOFF, OP_LDRSH_UOFF, OP_LDRSW_UOFF, OP_LDRX_UOFF],
        );
        self.emit_uoff_ls(op, rt, rn, byte_off, width);
    }
    /// Emits `STR` with scaled unsigned byte offset `byte_off`.
    pub fn str_u(&mut self, rt: Reg64, rn: Reg64, byte_off: u32, width: MemWidth) {
        let op = Self::select_ls_op(
            width,
            [OP_STRB_UOFF, OP_STRH_UOFF, OP_STRW_UOFF, OP_STRX_UOFF],
        );
        self.emit_uoff_ls(op, rt, rn, byte_off, width);
    }
    fn emit_uoff_ls(&mut self, base: u32, rt: Reg64, rn: Reg64, byte_off: u32, width: MemWidth) {
        assert!(byte_off.is_multiple_of(width.bytes()), "unaligned ldr/str");
        let scaled = byte_off >> width.scale_shift();
        assert!(scaled <= MAX_UIMM12, "scaled ldr/str imm12 out of range");
        self.emit(base | (scaled << SHIFT_IMM12) | (rn.sp_code() << SHIFT_RN) | rt.gp_code());
    }
    /// Emits an unscaled zero-extending `LDUR` (`simm9` in `-256..=255`).
    pub fn ldur_u(&mut self, rt: Reg64, rn: Reg64, simm9: i32, width: MemWidth) {
        let op = Self::select_ls_op(width, [OP_LDURB, OP_LDURH, OP_LDURW, OP_LDURX]);
        self.emit_simm9_ls(op, rt, rn, simm9);
    }
    /// Emits an unscaled sign-extending `LDURS*` (`simm9` in `-256..=255`).
    pub fn ldur_s(&mut self, rt: Reg64, rn: Reg64, simm9: i32, width: MemWidth) {
        let op = Self::select_ls_op(width, [OP_LDURSB, OP_LDURSH, OP_LDURSW, OP_LDURX]);
        self.emit_simm9_ls(op, rt, rn, simm9);
    }
    /// Emits an unscaled `STUR` (`simm9` in `-256..=255`).
    pub fn stur_u(&mut self, rt: Reg64, rn: Reg64, simm9: i32, width: MemWidth) {
        let op = Self::select_ls_op(width, [OP_STURB, OP_STURH, OP_STURW, OP_STURX]);
        self.emit_simm9_ls(op, rt, rn, simm9);
    }
    fn emit_simm9_ls(&mut self, base: u32, rt: Reg64, rn: Reg64, simm9: i32) {
        assert!((MIN_SIMM9..=MAX_SIMM9).contains(&simm9), "simm9 range");
        let enc = (simm9 as u32) & MASK_SIMM9;
        self.emit(base | (enc << SHIFT_SIMM9) | (rn.sp_code() << SHIFT_RN) | rt.gp_code());
    }
    /// Emits a zero-extending register-offset `LDR Rt, [Xn|SP, Xm]`.
    pub fn ldr_u_reg(&mut self, rt: Reg64, rn: Reg64, rm: Reg64, width: MemWidth) {
        let op = Self::select_ls_op(width, [OP_LDRB_REG, OP_LDRH_REG, OP_LDRW_REG, OP_LDRX_REG]);
        self.emit_rrr(op, rt.gp_code(), rn.sp_code(), rm.gp_code());
    }
    /// Emits a sign-extending register-offset `LDRS* Rt, [Xn|SP, Xm]`.
    pub fn ldr_s_reg(&mut self, rt: Reg64, rn: Reg64, rm: Reg64, width: MemWidth) {
        let op = Self::select_ls_op(
            width,
            [OP_LDRSB_REG, OP_LDRSH_REG, OP_LDRSW_REG, OP_LDRX_REG],
        );
        self.emit_rrr(op, rt.gp_code(), rn.sp_code(), rm.gp_code());
    }
    /// Emits a register-offset `STR Rt, [Xn|SP, Xm]`.
    pub fn str_u_reg(&mut self, rt: Reg64, rn: Reg64, rm: Reg64, width: MemWidth) {
        let op = Self::select_ls_op(width, [OP_STRB_REG, OP_STRH_REG, OP_STRW_REG, OP_STRX_REG]);
        self.emit_rrr(op, rt.gp_code(), rn.sp_code(), rm.gp_code());
    }

    // --- Load / Store Pair ---

    /// Emits `STP Xt1, Xt2, [Xn|SP, #byte_off]` (signed offset, multiple of 8 in `-512..=504`).
    pub fn stp(&mut self, rt1: Reg64, rt2: Reg64, rn: Reg64, byte_off: i32) {
        self.emit_pair(OP_STP_SIGNED, rt1, rt2, rn, byte_off);
    }
    /// Emits `LDP Xt1, Xt2, [Xn|SP, #byte_off]` (signed offset, multiple of 8 in `-512..=504`).
    pub fn ldp(&mut self, rt1: Reg64, rt2: Reg64, rn: Reg64, byte_off: i32) {
        self.emit_pair(OP_LDP_SIGNED, rt1, rt2, rn, byte_off);
    }
    /// Emits `STP Xt1, Xt2, [Xn|SP, #byte_off]!` (pre-indexed, multiple of 8 in `-512..=504`).
    pub fn stp_pre(&mut self, rt1: Reg64, rt2: Reg64, rn: Reg64, byte_off: i32) {
        self.emit_pair(OP_STP_PRE, rt1, rt2, rn, byte_off);
    }
    /// Emits `LDP Xt1, Xt2, [Xn|SP], #byte_off` (post-indexed, multiple of 8 in `-512..=504`).
    pub fn ldp_post(&mut self, rt1: Reg64, rt2: Reg64, rn: Reg64, byte_off: i32) {
        self.emit_pair(OP_LDP_POST, rt1, rt2, rn, byte_off);
    }
    fn emit_pair(&mut self, base: u32, rt1: Reg64, rt2: Reg64, rn: Reg64, byte_off: i32) {
        assert!(byte_off % PAIR_SCALE_64 == 0, "ldp/stp alignment");
        let imm7 = byte_off / PAIR_SCALE_64;
        assert!((MIN_PAIR_IMM7..=MAX_PAIR_IMM7).contains(&imm7), "imm7");
        let i = ((imm7 as u32) & MASK_IMM7) << SHIFT_IMM7;
        self.emit(
            base | i | (rt2.gp_code() << SHIFT_RT2) | (rn.sp_code() << SHIFT_RN) | rt1.gp_code(),
        );
    }
}

/// Returns `true` when `byte_off` fits the unsigned scaled `LDR`/`STR` immediate for `width`.
#[inline]
#[must_use]
pub const fn fits_uoff(byte_off: u32, width: MemWidth) -> bool {
    byte_off.is_multiple_of(width.bytes()) && (byte_off >> width.scale_shift()) <= MAX_UIMM12
}

/// Returns `true` when `val` fits a 12-bit unsigned `ADD`/`SUB`/`CMP` immediate.
#[inline]
#[must_use]
pub const fn fits_imm12(val: u64) -> bool {
    val <= MASK_IMM12 as u64
}

/// Encodes `val` as a 64-bit ARMv8-A bitmask immediate `(N, immr, imms)` if representable.
#[must_use]
pub const fn encode_logical_imm64(val: u64) -> Option<(u8, u8, u8)> {
    if val == 0 || val == u64::MAX {
        return None;
    }
    let mut size: u32 = 64;
    while size > 2 {
        let half = size / 2;
        if val == val.rotate_right(half) {
            size = half;
        } else {
            break;
        }
    }
    let mask = if size == 64 {
        u64::MAX
    } else {
        (1u64 << size) - 1
    };
    let elem = val & mask;
    let ones = elem.count_ones();
    if ones == 0 || ones >= size {
        return None;
    }
    let immr = if (elem & 1) == 0 {
        let tz = elem.trailing_zeros();
        let expected = (1u64 << ones) - 1;
        if (elem >> tz) != expected {
            return None;
        }
        (size - tz) as u8
    } else {
        let inv = (!elem) & mask;
        let tz0 = inv.trailing_zeros();
        let zeros = size - ones;
        let expected = (1u64 << zeros) - 1;
        if (inv >> tz0) != expected {
            return None;
        }
        (ones - tz0) as u8
    };
    let (n, imms) = if size == 64 {
        (1u8, (ones - 1) as u8)
    } else {
        let prefix = ((!(size * 2 - 1)) & 0x3F) as u8;
        (0u8, prefix | ((ones - 1) as u8))
    };
    Some((n, immr, imms))
}

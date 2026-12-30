// SPDX-License-Identifier: MIT OR Apache-2.0
//! Always-on architectural AArch64 FP and NEON FP pre-decoder (`HotIsaDecoder::Aarch64Fp`).
//!
//! Fixes upstream Ghidra 12.2 `AARCH64.sla` floating-point bugs:
//! - Scalar & NEON `FRINT{N,P,M,Z,A,X,I}` and ARMv8.5 `FRINT{32,64}{Z,X}`: Ghidra lowers all
//!   variants to integer `FloatTrunc` written straight into the FP register (producing raw
//!   integer bit patterns / NaNs instead of integral floats).
//! - Scalar `FMADD`/`FMSUB`/`FNMADD`/`FNMSUB` and NEON `FMLA`/`FMLS` (vector & indexed):
//!   Ghidra lowers FMA to unfused double-rounded `FloatMult` + `FloatAdd`/`FloatSub` (and has
//!   wrong operand/width typos in `fmls v.2d`, `fmls v.2s`, and `fmla`/`fmls v.{4,8}h`).
//! - Scalar GPR, scalar-SIMD, vector-SIMD, and fixed-point `FCVT{N,P,M,Z,A}{S,U}` plus
//!   `FJCVTZS`: Ghidra lowers all 10 rounding/signedness variants to identical signed
//!   `FloatTrunc` (ignoring rounding mode, unsigned clamping, ARMv8 NaN->0 saturation, and
//!   `#64` scale overflow).
//! - Fixed-point `SCVTF`/`UCVTF` (`#fbits`, where `#63`/`#64` negate or divide by zero in
//!   `AARCH64.sla`) and NEON `SCVTF`/`UCVTF` (`NEON_scvtf`/`NEON_ucvtf` unmodeled).
//! - Scalar & NEON `FMIN`/`FMAX`/`FMINNM`/`FMAXNM`: Ghidra mishandles NaNs / `-0.0` vs `+0.0`
//!   or emits unmodeled `NEON_fmin*`/`NEON_fmax*` without upper-lane zeroing.
//! - FP16 `FMOV` between GPR and `hN` (Ghidra emits `FloatFloat2Float` instead of raw bits)
//!   and NEON `FMOV` vector immediate (unmodeled `NEON_fmov` / broken FP16 `FloatInt2Float`).
//! - `MRS`/`MSR` `FPCR`/`FPSR`: synchronized with `CpuState::fp` via `aarch64_fp_exec`.

#![forbid(unsafe_code)]

use gndli_core::{Address, ArchId, Endianness, Varnode};

use crate::hot_isa::{const_vn, op_bin, op_copy, op_un, uniq_vn};
use crate::isa::IsaInfo;
use crate::model::{DecodedInst, PcodeInst, PcodeOp, UserOpId};

use super::aarch64::{Aarch64HotTable, reg_zr_name};

/// Registered SLEIGH `CALLOTHER` user-op name for architectural AArch64 FP operations.
pub(crate) const FP_USER_OP_NAME: &str = "aarch64_fp_exec";

const A64_ADDR_BITS: u32 = 64;
const SZ1: u32 = 1;
const SZ2: u32 = 2;
const SZ4: u32 = 4;
const SZ8: u32 = 8;
const SZ16: u32 = 16;
const SZ32: u32 = 32;

const Q_NAMES: [&str; 32] = [
    "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10", "q11", "q12", "q13", "q14",
    "q15", "q16", "q17", "q18", "q19", "q20", "q21", "q22", "q23", "q24", "q25", "q26", "q27",
    "q28", "q29", "q30", "q31",
];

const Z_NAMES: [&str; 32] = [
    "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z10", "z11", "z12", "z13", "z14",
    "z15", "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23", "z24", "z25", "z26", "z27",
    "z28", "z29", "z30", "z31",
];

/// Pre-resolved AArch64 SIMD/FP register varnodes (`q0..q31`, optional SVE `z0..z31`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Aarch64SimdRegs {
    pub(super) q: [Varnode; 32],
    pub(super) has_z32: bool,
}

/// Ensures [`FP_USER_OP_NAME`] is registered on little-endian 64-bit AArch64 ISAs.
pub(crate) fn register_user_op(
    arch: ArchId,
    endian: Endianness,
    addr_bits: u32,
    user_ops: &mut Vec<String>,
) {
    if arch == ArchId::Aarch64
        && endian == Endianness::Little
        && addr_bits == A64_ADDR_BITS
        && !user_ops.iter().any(|name| name == FP_USER_OP_NAME)
    {
        user_ops.push(FP_USER_OP_NAME.to_string());
    }
}

/// Looks up the [`UserOpId`] of [`FP_USER_OP_NAME`] inside `user_ops`.
pub(crate) fn find_user_op(user_ops: &[String]) -> Option<UserOpId> {
    let idx = user_ops.iter().position(|name| name == FP_USER_OP_NAME)?;
    match u32::try_from(idx) {
        Ok(id) => Some(UserOpId(id)),
        Err(_overflow) => None,
    }
}

/// Resolves `q0..q31` (16-byte NEON registers) and checks whether 32-byte SVE `z0..z31` alias them.
pub(super) fn resolve_simd_regs(info: &IsaInfo) -> Option<Aarch64SimdRegs> {
    let dummy = Varnode {
        space: info.register_space,
        offset: 0,
        size: 1,
    };
    let mut q = [dummy; 32];
    let mut has_z32 = true;
    for i in 0..32 {
        let vq = info.registers.varnode_by_name(Q_NAMES[i])?;
        if vq.size != SZ16 {
            return None;
        }
        q[i] = vq;
        match info.registers.varnode_by_name(Z_NAMES[i]) {
            Some(vz) if vz.space == vq.space && vz.offset == vq.offset && vz.size == SZ32 => {}
            _ => has_z32 = false,
        }
    }
    Some(Aarch64SimdRegs { q, has_z32 })
}

#[inline]
fn ftype_prefix(ftype: u32) -> Option<char> {
    match ftype {
        0 => Some('s'),
        1 => Some('d'),
        3 => Some('h'),
        _ => None,
    }
}

#[inline]
fn vec_arr(is_128: bool, elem_bytes: u32) -> &'static str {
    match (is_128, elem_bytes) {
        (false, 2) => "4H",
        (true, 2) => "8H",
        (false, 4) => "2S",
        (true, 4) => "4S",
        _ => "2D",
    }
}

#[inline]
fn expand_advsimd_fp_imm(imm8: u8, elem_bytes: u32) -> u64 {
    let a = u64::from((imm8 >> 7) & 1);
    let b = u64::from((imm8 >> 6) & 1);
    let not_b = b ^ 1;
    let cdefgh = u64::from(imm8 & 0x3f);
    match elem_bytes {
        8 => {
            let rep_b = if b != 0 { 0xffu64 } else { 0u64 };
            (a << 63) | (not_b << 62) | (rep_b << 54) | (cdefgh << 48)
        }
        4 => {
            let rep_b = if b != 0 { 0x1fu64 } else { 0u64 };
            (a << 31) | (not_b << 30) | (rep_b << 25) | (cdefgh << 19)
        }
        _ => {
            let rep_b = if b != 0 { 0x03u64 } else { 0u64 };
            (a << 15) | (not_b << 14) | (rep_b << 12) | (cdefgh << 6)
        }
    }
}

struct IndexedFmaInfo {
    elem_bytes: u32,
    rm: usize,
    idx: u32,
}

struct NeonFixedInfo {
    elem_bytes: u32,
    fbits: u32,
}

struct SysRegText {
    mnem: &'static str,
    operands: String,
}

impl Aarch64HotTable {
    /// Decodes ONLY architectural AArch64 FP/NEON instructions (active even when `hot_isa` is off).
    #[inline]
    pub(crate) fn decode_fp_only(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: crate::context::ContextState,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        if ctx != self.expected_ctx || bytes.len() < 4 {
            return None;
        }
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        self.decode_fp(addr, word, exec_only)
    }

    /// Architectural AArch64 FP/NEON decoder fixing Ghidra 12.2 `AARCH64.sla` FP bugs.
    pub(super) fn decode_fp(
        &self,
        addr: Address,
        word: u32,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        // Fast single-cycle reject for non-FP/non-FPCR/FPSR encodings.
        if (word & 0xffdf_ffc0) == 0xd51b_4400 {
            return self.dec_fp_sysreg(addr, word, exec_only);
        }
        if (word & 0x0e00_0000) != 0x0e00_0000 {
            return None;
        }
        let simd = self.simd?;
        let top8 = word >> 24;
        match top8 {
            0x1f => self.dec_scalar_fma(addr, word, simd, exec_only),
            0x1e | 0x9e => self.dec_scalar_1e(addr, word, simd, exec_only),
            0x0e | 0x2e | 0x4e | 0x5e | 0x6e | 0x7e => {
                self.dec_neon_0e(addr, word, simd, exec_only)
            }
            0x0f | 0x2f | 0x4f | 0x5f | 0x6f | 0x7f => {
                self.dec_neon_0f(addr, word, simd, exec_only)
            }
            _ => None,
        }
    }

    fn emit_zero_sve_upper(&self, ops: &mut Vec<PcodeInst>, simd: Aarch64SimdRegs, rd: usize) {
        if !simd.has_z32 {
            return;
        }
        let base = simd.q[rd];
        let z0 = Varnode {
            space: base.space,
            offset: base.offset + 16,
            size: SZ8,
        };
        let z1 = Varnode {
            space: base.space,
            offset: base.offset + 24,
            size: SZ8,
        };
        ops.push(op_copy(z0, const_vn(self.const_sp, 0, SZ8)));
        ops.push(op_copy(z1, const_vn(self.const_sp, 0, SZ8)));
    }

    fn fp_call_inst(
        &self,
        output: Option<Varnode>,
        word: u32,
        srcs: &[Varnode],
    ) -> Option<PcodeInst> {
        let uid = self.fp_op?;
        let mut inputs = Vec::with_capacity(2 + srcs.len());
        inputs.push(const_vn(self.const_sp, u64::from(uid.0), SZ4));
        inputs.push(const_vn(self.const_sp, u64::from(word), SZ4));
        inputs.extend_from_slice(srcs);
        Some(PcodeInst {
            op: PcodeOp::CallOther,
            output,
            inputs,
            target_space: None,
            user_op: Some(uid),
        })
    }

    fn fp_call_simd_ops(
        &self,
        simd: Aarch64SimdRegs,
        rd: usize,
        word: u32,
        srcs: &[Varnode],
    ) -> Option<Vec<PcodeInst>> {
        let call = self.fp_call_inst(Some(simd.q[rd]), word, srcs)?;
        let mut ops = Vec::with_capacity(3);
        ops.push(call);
        self.emit_zero_sve_upper(&mut ops, simd, rd);
        Some(ops)
    }

    fn dec_fp_sysreg(&self, addr: Address, word: u32, xo: bool) -> Option<DecodedInst> {
        let is_mrs = ((word >> 21) & 1) != 0;
        let op2 = (word >> 5) & 7;
        let sys_name = match op2 {
            0 => "fpcr",
            1 => "fpsr",
            _ => return None,
        };
        let rt = (word & 0x1f) as usize;
        let call = if is_mrs {
            let dst = (rt < 31).then_some(self.x[rt]);
            self.fp_call_inst(dst, word, &[])?
        } else {
            self.fp_call_inst(None, word, &[self.x_or_zero(rt)])?
        };
        let disp = if is_mrs {
            SysRegText {
                mnem: "mrs",
                operands: if xo {
                    String::new()
                } else {
                    format!("{}, {sys_name}", reg_zr_name(rt, true))
                },
            }
        } else {
            SysRegText {
                mnem: "msr",
                operands: if xo {
                    String::new()
                } else {
                    format!("{sys_name}, {}", reg_zr_name(rt, true))
                },
            }
        };
        Some(self.finish(addr, xo, disp.mnem, disp.operands, vec![call]))
    }

    fn dec_scalar_fma(
        &self,
        addr: Address,
        word: u32,
        simd: Aarch64SimdRegs,
        xo: bool,
    ) -> Option<DecodedInst> {
        let ftype = (word >> 22) & 3;
        let pfx = ftype_prefix(ftype)?;
        let o1 = (word >> 21) & 1;
        let o0 = (word >> 15) & 1;
        let rm = ((word >> 16) & 0x1f) as usize;
        let ra = ((word >> 10) & 0x1f) as usize;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;
        let mnem = match (o1, o0) {
            (0, 0) => "fmadd",
            (0, 1) => "fmsub",
            (1, 0) => "fnmadd",
            _ => "fnmsub",
        };
        let ops = self.fp_call_simd_ops(simd, rd, word, &[simd.q[rn], simd.q[rm], simd.q[ra]])?;
        let txt = if xo {
            String::new()
        } else {
            format!("{pfx}{rd}, {pfx}{rn}, {pfx}{rm}, {pfx}{ra}")
        };
        Some(self.finish(addr, xo, mnem, txt, ops))
    }

    fn dec_scalar_1e(
        &self,
        addr: Address,
        word: u32,
        simd: Aarch64SimdRegs,
        xo: bool,
    ) -> Option<DecodedInst> {
        let sf = (word >> 31) & 1;
        let ftype = (word >> 22) & 3;
        let pfx = ftype_prefix(ftype)?;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;

        // 1) Scalar FRINT* (`0x1e{2,6,e}0_4000`, bit 31 == 0, bit 21 == 1, bits[14:10] == 10000).
        if sf == 0 && (word & 0x0020_7c00) == 0x0020_4000 {
            let opc = (word >> 15) & 0x3f;
            let mnem = match opc {
                0x08 => "frintn",
                0x09 => "frintp",
                0x0a => "frintm",
                0x0b => "frintz",
                0x0c => "frinta",
                0x0e => "frintx",
                0x0f => "frinti",
                0x10 if ftype != 3 => "frint32z",
                0x11 if ftype != 3 => "frint32x",
                0x12 if ftype != 3 => "frint64z",
                0x13 if ftype != 3 => "frint64x",
                _ => return None,
            };
            let ops = self.fp_call_simd_ops(simd, rd, word, &[simd.q[rn]])?;
            let txt = if xo {
                String::new()
            } else {
                format!("{pfx}{rd}, {pfx}{rn}")
            };
            return Some(self.finish(addr, xo, mnem, txt, ops));
        }

        // 2) Scalar FMAX / FMIN / FMAXNM / FMINNM (`0x1e{2,6,e}0_4800`, bit 31 == 0).
        if sf == 0 && (word & 0x0020_cc00) == 0x0020_4800 {
            let rm = ((word >> 16) & 0x1f) as usize;
            let op = (word >> 12) & 3;
            let mnem = match op {
                0 => "fmax",
                1 => "fmin",
                2 => "fmaxnm",
                _ => "fminnm",
            };
            let ops = self.fp_call_simd_ops(simd, rd, word, &[simd.q[rn], simd.q[rm]])?;
            let txt = if xo {
                String::new()
            } else {
                format!("{pfx}{rd}, {pfx}{rn}, {pfx}{rm}")
            };
            return Some(self.finish(addr, xo, mnem, txt, ops));
        }

        // 3) Scalar FP <-> integer conversions (non-fixed-point: bit 21 == 1, bits[15:10] == 0).
        if (word & 0x0020_fc00) == 0x0020_0000 {
            let rmode = (word >> 19) & 3;
            let opcode = (word >> 16) & 7;
            // FCVT{NS,NU,PS,PU,MS,MU,ZS,ZU,AS,AU} Rd, Vn
            let cvt_mnem = match (rmode, opcode) {
                (0, 0) => Some("fcvtns"),
                (0, 1) => Some("fcvtnu"),
                (1, 0) => Some("fcvtps"),
                (1, 1) => Some("fcvtpu"),
                (2, 0) => Some("fcvtms"),
                (2, 1) => Some("fcvtmu"),
                (3, 0) => Some("fcvtzs"),
                (3, 1) => Some("fcvtzu"),
                (0, 4) => Some("fcvtas"),
                (0, 5) => Some("fcvtau"),
                _ => None,
            };
            if let Some(mnem) = cvt_mnem {
                let dst = (rd < 31).then_some(self.x[rd]);
                let call = self.fp_call_inst(dst, word, &[simd.q[rn]])?;
                let txt = if xo {
                    String::new()
                } else {
                    format!("{}, {pfx}{rn}", reg_zr_name(rd, sf != 0))
                };
                return Some(self.finish(addr, xo, mnem, txt, vec![call]));
            }
            // FJCVTZS Wd, Dn (`0x1e7e_0000`)
            if sf == 0 && ftype == 1 && rmode == 3 && opcode == 6 {
                let [cy, ov, ng, zr] = self.nzcv?;
                let packed = uniq_vn(self.uniq_sp, self.uniq_base, 0, SZ8);
                let z_hi = uniq_vn(self.uniq_sp, self.uniq_base, 1, SZ8);
                let call = self.fp_call_inst(Some(packed), word, &[simd.q[rn]])?;
                let mut ops = Vec::with_capacity(8);
                ops.push(call);
                if rd < 31 {
                    let lo = uniq_vn(self.uniq_sp, self.uniq_base, 2, SZ4);
                    ops.push(PcodeInst {
                        op: PcodeOp::SubPiece,
                        output: Some(lo),
                        inputs: vec![packed, const_vn(self.const_sp, 0, SZ4)],
                        target_space: None,
                        user_op: None,
                    });
                    ops.push(op_un(PcodeOp::IntZExt, self.x[rd], lo));
                }
                ops.push(op_bin(
                    PcodeOp::IntRight,
                    z_hi,
                    packed,
                    const_vn(self.const_sp, 32, SZ4),
                ));
                ops.push(PcodeInst {
                    op: PcodeOp::SubPiece,
                    output: Some(zr),
                    inputs: vec![z_hi, const_vn(self.const_sp, 0, SZ4)],
                    target_space: None,
                    user_op: None,
                });
                ops.push(op_copy(ng, const_vn(self.const_sp, 0, SZ1)));
                ops.push(op_copy(cy, const_vn(self.const_sp, 0, SZ1)));
                ops.push(op_copy(ov, const_vn(self.const_sp, 0, SZ1)));
                let txt = if xo {
                    String::new()
                } else {
                    format!("{}, d{rn}", reg_zr_name(rd, false))
                };
                return Some(self.finish(addr, xo, "fjcvtzs", txt, ops));
            }
            // FP16 FMOV between GPR and hN (raw 16-bit bitwise transfer; Ghidra emits Float2Float).
            if ftype == 3 && rmode == 0 && (opcode == 6 || opcode == 7) {
                let mut ops = Vec::with_capacity(4);
                let tmp = uniq_vn(self.uniq_sp, self.uniq_base, 0, SZ2);
                if opcode == 6 {
                    // fmov w/x, h
                    if rd < 31 {
                        ops.push(PcodeInst {
                            op: PcodeOp::SubPiece,
                            output: Some(tmp),
                            inputs: vec![simd.q[rn], const_vn(self.const_sp, 0, SZ4)],
                            target_space: None,
                            user_op: None,
                        });
                        ops.push(op_un(PcodeOp::IntZExt, self.x[rd], tmp));
                    }
                    let txt = if xo {
                        String::new()
                    } else {
                        format!("{}, h{rn}", reg_zr_name(rd, sf != 0))
                    };
                    return Some(self.finish(addr, xo, "fmov", txt, ops));
                }
                // fmov h, w/x
                ops.push(PcodeInst {
                    op: PcodeOp::SubPiece,
                    output: Some(tmp),
                    inputs: vec![self.x_or_zero(rn), const_vn(self.const_sp, 0, SZ4)],
                    target_space: None,
                    user_op: None,
                });
                ops.push(op_un(PcodeOp::IntZExt, simd.q[rd], tmp));
                self.emit_zero_sve_upper(&mut ops, simd, rd);
                let txt = if xo {
                    String::new()
                } else {
                    format!("h{rd}, {}", reg_zr_name(rn, sf != 0))
                };
                return Some(self.finish(addr, xo, "fmov", txt, ops));
            }
            return None;
        }

        // 4) Scalar fixed-point FCVTZS/FCVTZU and SCVTF/UCVTF (bit 21 == 0).
        if (word & 0x0020_0000) == 0 {
            let rmode = (word >> 19) & 3;
            let opcode = (word >> 16) & 7;
            let scale = (word >> 10) & 0x3f;
            if sf == 0 && (scale & 0x20) == 0 {
                return None;
            }
            let fbits = 64 - scale;
            if rmode == 3 && (opcode == 0 || opcode == 1) {
                let mnem = if opcode == 0 { "fcvtzs" } else { "fcvtzu" };
                let dst = (rd < 31).then_some(self.x[rd]);
                let call = self.fp_call_inst(dst, word, &[simd.q[rn]])?;
                let txt = if xo {
                    String::new()
                } else {
                    format!("{}, {pfx}{rn}, #{fbits:#x}", reg_zr_name(rd, sf != 0))
                };
                return Some(self.finish(addr, xo, mnem, txt, vec![call]));
            }
            if rmode == 0 && (opcode == 2 || opcode == 3) {
                let mnem = if opcode == 2 { "scvtf" } else { "ucvtf" };
                let ops = self.fp_call_simd_ops(simd, rd, word, &[self.x_or_zero(rn)])?;
                let txt = if xo {
                    String::new()
                } else {
                    format!("{pfx}{rd}, {}, #{fbits:#x}", reg_zr_name(rn, sf != 0))
                };
                return Some(self.finish(addr, xo, mnem, txt, ops));
            }
        }

        None
    }

    fn dec_neon_0e(
        &self,
        addr: Address,
        word: u32,
        simd: Aarch64SimdRegs,
        xo: bool,
    ) -> Option<DecodedInst> {
        let q_bit = ((word >> 30) & 1) != 0;
        let u_bit = ((word >> 29) & 1) != 0;
        let is_scalar = ((word >> 28) & 1) != 0;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;

        // A) NEON 2-register miscellaneous (FRINT*, FCVT{N,P,M,Z,A}{S,U}, SCVTF/UCVTF).
        let is_misc_sd = (word & 0x003e_0c00) == 0x0020_0800;
        let is_misc_h = (word & 0x007e_0c00) == 0x0078_0800;
        if is_misc_sd || is_misc_h {
            if is_scalar && !q_bit {
                return None;
            }
            let op_hi = (word >> 23) & 1;
            let opc = (word >> 12) & 0x1f;
            let elem_bytes = if is_misc_h {
                2u32
            } else if ((word >> 22) & 1) != 0 {
                if !is_scalar && !q_bit {
                    return None;
                }
                8u32
            } else {
                4u32
            };
            let mnem = match (u_bit, op_hi, opc) {
                // Vector-only FRINT*
                (false, 0, 0x18) if !is_scalar => "frintn",
                (false, 1, 0x18) if !is_scalar => "frintp",
                (false, 0, 0x19) if !is_scalar => "frintm",
                (false, 1, 0x19) if !is_scalar => "frintz",
                (true, 0, 0x18) if !is_scalar => "frinta",
                (true, 0, 0x19) if !is_scalar => "frintx",
                (true, 1, 0x19) if !is_scalar => "frinti",
                (false, 0, 0x1e) if !is_scalar && !is_misc_h => "frint32z",
                (true, 0, 0x1e) if !is_scalar && !is_misc_h => "frint32x",
                (false, 0, 0x1f) if !is_scalar && !is_misc_h => "frint64z",
                (true, 0, 0x1f) if !is_scalar && !is_misc_h => "frint64x",
                // Vector & scalar-SIMD FCVT* and SCVTF/UCVTF
                (false, 0, 0x1a) => "fcvtns",
                (true, 0, 0x1a) => "fcvtnu",
                (false, 1, 0x1a) => "fcvtps",
                (true, 1, 0x1a) => "fcvtpu",
                (false, 0, 0x1b) => "fcvtms",
                (true, 0, 0x1b) => "fcvtmu",
                (false, 1, 0x1b) => "fcvtzs",
                (true, 1, 0x1b) => "fcvtzu",
                (false, 0, 0x1c) => "fcvtas",
                (true, 0, 0x1c) => "fcvtau",
                (false, 0, 0x1d) => "scvtf",
                (true, 0, 0x1d) => "ucvtf",
                _ => return None,
            };
            let ops = self.fp_call_simd_ops(simd, rd, word, &[simd.q[rn]])?;
            let txt = if xo {
                String::new()
            } else if is_scalar {
                let p = match elem_bytes {
                    2 => 'h',
                    4 => 's',
                    _ => 'd',
                };
                format!("{p}{rd}, {p}{rn}")
            } else {
                let arr = vec_arr(q_bit, elem_bytes);
                format!("v{rd}.{arr}, v{rn}.{arr}")
            };
            return Some(self.finish(addr, xo, mnem, txt, ops));
        }

        // Vector-only three-same instructions (`is_scalar == false`).
        if is_scalar {
            return None;
        }
        let rm = ((word >> 16) & 0x1f) as usize;
        let op_bit = (word >> 23) & 1;

        // B) NEON vector FMLA / FMLS (.2s, .4s, .2d) and FP16 (.4h, .8h).
        if !u_bit && (word & 0x0020_fc00) == 0x0020_cc00 {
            let is_d = ((word >> 22) & 1) != 0;
            if is_d && !q_bit {
                return None;
            }
            let mnem = if op_bit == 0 { "fmla" } else { "fmls" };
            let ops =
                self.fp_call_simd_ops(simd, rd, word, &[simd.q[rd], simd.q[rn], simd.q[rm]])?;
            let txt = if xo {
                String::new()
            } else {
                let arr = vec_arr(q_bit, if is_d { 8 } else { 4 });
                format!("v{rd}.{arr}, v{rn}.{arr}, v{rm}.{arr}")
            };
            return Some(self.finish(addr, xo, mnem, txt, ops));
        }
        if !u_bit && (word & 0x0060_fc00) == 0x0040_0c00 {
            let mnem = if op_bit == 0 { "fmla" } else { "fmls" };
            let ops =
                self.fp_call_simd_ops(simd, rd, word, &[simd.q[rd], simd.q[rn], simd.q[rm]])?;
            let txt = if xo {
                String::new()
            } else {
                let arr = vec_arr(q_bit, 2);
                format!("v{rd}.{arr}, v{rn}.{arr}, v{rm}.{arr}")
            };
            return Some(self.finish(addr, xo, mnem, txt, ops));
        }

        // C) NEON vector FMAX / FMIN / FMAXNM / FMINNM (.2s, .4s, .2d, .4h, .8h).
        if !u_bit && (word & 0x0020_0c00) == 0x0020_0400 {
            let is_d = ((word >> 22) & 1) != 0;
            if is_d && !q_bit {
                return None;
            }
            let opc5 = (word >> 11) & 0x1f;
            let mnem = match (opc5, op_bit) {
                (0x1e, 0) => "fmax",
                (0x1e, 1) => "fmin",
                (0x18, 0) => "fmaxnm",
                (0x18, 1) => "fminnm",
                _ => return None,
            };
            let ops = self.fp_call_simd_ops(simd, rd, word, &[simd.q[rn], simd.q[rm]])?;
            let txt = if xo {
                String::new()
            } else {
                let arr = vec_arr(q_bit, if is_d { 8 } else { 4 });
                format!("v{rd}.{arr}, v{rn}.{arr}, v{rm}.{arr}")
            };
            return Some(self.finish(addr, xo, mnem, txt, ops));
        }
        if !u_bit && (word & 0x0060_0c00) == 0x0040_0400 {
            let opc5 = (word >> 11) & 0x1f;
            let mnem = match (opc5, op_bit) {
                (0x06, 0) => "fmax",
                (0x06, 1) => "fmin",
                (0x00, 0) => "fmaxnm",
                (0x00, 1) => "fminnm",
                _ => return None,
            };
            let ops = self.fp_call_simd_ops(simd, rd, word, &[simd.q[rn], simd.q[rm]])?;
            let txt = if xo {
                String::new()
            } else {
                let arr = vec_arr(q_bit, 2);
                format!("v{rd}.{arr}, v{rn}.{arr}, v{rm}.{arr}")
            };
            return Some(self.finish(addr, xo, mnem, txt, ops));
        }

        None
    }

    fn dec_neon_0f(
        &self,
        addr: Address,
        word: u32,
        simd: Aarch64SimdRegs,
        xo: bool,
    ) -> Option<DecodedInst> {
        let q_bit = ((word >> 30) & 1) != 0;
        let u_bit = ((word >> 29) & 1) != 0;
        let is_scalar = ((word >> 28) & 1) != 0;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;

        // A) NEON indexed FMLA / FMLS (vector & scalar by-element: h/s/d).
        if !u_bit && (word & 0x0000_b400) == 0x0000_1000 {
            if is_scalar && !q_bit {
                return None;
            }
            let sz = (word >> 22) & 3;
            let l_bit = (word >> 21) & 1;
            let m_bit = (word >> 20) & 1;
            let rm4 = (word >> 16) & 0xf;
            let op_bit = (word >> 14) & 1;
            let h_bit = (word >> 11) & 1;
            let info = match sz {
                0 => IndexedFmaInfo {
                    elem_bytes: 2,
                    rm: rm4 as usize,
                    idx: (h_bit << 2) | (l_bit << 1) | m_bit,
                },
                2 => IndexedFmaInfo {
                    elem_bytes: 4,
                    rm: ((m_bit << 4) | rm4) as usize,
                    idx: (h_bit << 1) | l_bit,
                },
                3 if l_bit == 0 && (is_scalar || q_bit) => IndexedFmaInfo {
                    elem_bytes: 8,
                    rm: ((m_bit << 4) | rm4) as usize,
                    idx: h_bit,
                },
                _ => return None,
            };
            let mnem = if op_bit == 0 { "fmla" } else { "fmls" };
            let ops =
                self.fp_call_simd_ops(simd, rd, word, &[simd.q[rd], simd.q[rn], simd.q[info.rm]])?;
            let txt = if xo {
                String::new()
            } else {
                let elem_ch = match info.elem_bytes {
                    2 => 'H',
                    4 => 'S',
                    _ => 'D',
                };
                if is_scalar {
                    let p = elem_ch.to_ascii_lowercase();
                    format!("{p}{rd}, {p}{rn}, v{}.{elem_ch}[{:#x}]", info.rm, info.idx)
                } else {
                    let arr = vec_arr(q_bit, info.elem_bytes);
                    format!(
                        "v{rd}.{arr}, v{rn}.{arr}, v{}.{elem_ch}[{:#x}]",
                        info.rm, info.idx
                    )
                }
            };
            return Some(self.finish(addr, xo, mnem, txt, ops));
        }

        // B) NEON vector & scalar-SIMD fixed-point SCVTF/UCVTF and FCVTZS/FCVTZU (`immh != 0`).
        let opc6 = (word >> 10) & 0x3f;
        let immh = (word >> 19) & 0xf;
        if immh != 0
            && (word & 0x0080_0000) == 0
            && (opc6 == 0x39 || opc6 == 0x3f)
            && (!is_scalar || q_bit)
        {
            let immb = (word >> 16) & 7;
            let immhb = (immh << 3) | immb;
            let fixed = if (immh & 8) != 0 {
                if !is_scalar && !q_bit {
                    return None;
                }
                NeonFixedInfo {
                    elem_bytes: 8,
                    fbits: 128 - immhb,
                }
            } else if (immh & 4) != 0 {
                NeonFixedInfo {
                    elem_bytes: 4,
                    fbits: 64 - immhb,
                }
            } else if (immh & 2) != 0 {
                NeonFixedInfo {
                    elem_bytes: 2,
                    fbits: 32 - immhb,
                }
            } else {
                return None;
            };
            let mnem = match (opc6, u_bit) {
                (0x39, false) => "scvtf",
                (0x39, true) => "ucvtf",
                (0x3f, false) => "fcvtzs",
                _ => "fcvtzu",
            };
            let ops = self.fp_call_simd_ops(simd, rd, word, &[simd.q[rn]])?;
            let txt = if xo {
                String::new()
            } else if is_scalar {
                let p = match fixed.elem_bytes {
                    2 => 'h',
                    4 => 's',
                    _ => 'd',
                };
                format!("{p}{rd}, {p}{rn}, #{:#x}", fixed.fbits)
            } else {
                let arr = vec_arr(q_bit, fixed.elem_bytes);
                format!("v{rd}.{arr}, v{rn}.{arr}, #{:#x}", fixed.fbits)
            };
            return Some(self.finish(addr, xo, mnem, txt, ops));
        }

        // C) NEON vector FMOV immediate (.2s, .4s, .2d, .4h, .8h) — pure P-Code.
        if !is_scalar && (word & 0x0ff8_f400) == 0x0f00_f400 {
            let o2 = ((word >> 11) & 1) != 0;
            let elem_bytes = match (u_bit, o2, q_bit) {
                (true, false, true) => 8u32,
                (false, false, _) => 4u32,
                (false, true, _) => 2u32,
                _ => return None,
            };
            let abc = ((word >> 16) & 7) as u8;
            let defgh = ((word >> 5) & 0x1f) as u8;
            let imm8 = (abc << 5) | defgh;
            let elem = expand_advsimd_fp_imm(imm8, elem_bytes);
            let lane64 = match elem_bytes {
                8 => elem,
                4 => elem | (elem << 32),
                _ => elem | (elem << 16) | (elem << 32) | (elem << 48),
            };
            let base = simd.q[rd];
            let lo_vn = Varnode {
                space: base.space,
                offset: base.offset,
                size: SZ8,
            };
            let hi_vn = Varnode {
                space: base.space,
                offset: base.offset + 8,
                size: SZ8,
            };
            let mut ops = Vec::with_capacity(4);
            ops.push(op_copy(lo_vn, const_vn(self.const_sp, lane64, SZ8)));
            let hi_val = if q_bit { lane64 } else { 0 };
            ops.push(op_copy(hi_vn, const_vn(self.const_sp, hi_val, SZ8)));
            self.emit_zero_sve_upper(&mut ops, simd, rd);
            let txt = if xo {
                String::new()
            } else {
                let arr = vec_arr(q_bit, elem_bytes);
                format!("v{rd}.{arr}, #{elem:#x}")
            };
            return Some(self.finish(addr, xo, "fmov", txt, ops));
        }

        None
    }
}

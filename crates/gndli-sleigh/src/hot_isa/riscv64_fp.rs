// SPDX-License-Identifier: MIT OR Apache-2.0
//! Architectural RISC-V RV64FD (`F` + `D` + `Zfa` `fcvtmod.w.d`) pre-decoder and RV32F
//! `fmv.x.w` post-decode patcher.
//!
//! Fixes upstream Ghidra 12.2 `riscv.lp64d.sla` / `riscv.ilp32d.sla` floating-point bugs:
//! - `fmv.x.d` / `fmv.x.w`: Ghidra reads `*[register] (&frs1D / &frs1S)` where `frs1*` exports a
//!   `unique` temporary (`0x500`/`0x200`), so it loaded uninitialized register offset `0x500`/
//!   `0x200` (always `0`) instead of `f[rs1]`, and `fmv.x.w` zero-extended instead of sign-
//!   extending bit 31 on RV64.
//! - `fclass.s` / `fclass.d`: Ghidra emits an empty `#TODO` body (never writes `rd`).
//! - `fmadd`/`fmsub`/`fnmsub`/`fnmadd` (`.s`/`.d`): Ghidra double-rounds `(a * b) ± c` instead of
//!   single-rounding fused multiply-add required by glibc `libm` (`FP_FAST_FMA`).
//! - `fcvt.{w,wu,l,lu}.{s,d}` and `Zfa` `fcvtmod.w.d`: Ghidra ignores rounding mode `FRM`,
//!   clamps unsigned `wu`/`lu` at signed `i32::MAX`/`i64::MAX`, and returns `0` on `NaN`.
//! - `fmin`/`fmax` (`.s`/`.d`): Ghidra mishandles `-0.0` vs `+0.0` and `(NaN, NaN)` canonicalization.
//! - `fcvt.d.{w,wu,s}`: Ghidra only matches `funct3 == 0` instead of all valid `rm` encodings.
//! - Single-precision `F` outputs on FLEN=64: Ghidra zero-extends (`zext`) instead of NaN-boxing
//!   the upper 32 bits to `0xffff_ffff`.
//! - Static rounding modes (`rm != 7`) on `fadd`/`fsub`/`fmul`/`fdiv`/`fsqrt`/`fcvt.*`: Ghidra
//!   ignores the instruction's static `FRM` field.
//! - FP CSRs (`fflags`/`frm`/`fcsr`, `0x001..=0x003`): Ghidra lowers `csrrw` by writing `rd`
//!   before reading `rs1` (clobbering `rs1` when `rd == rs1`, e.g. `fscsr`/`fsrm`/`fsflags a0, a0`)
//!   and emits CSR writes even when `rs1 == x0` / `uimm == 0` on `csrrc`/`csrrsi`/`csrrci`.

#![forbid(unsafe_code)]

use gndli_core::{Address, ArchId, Endianness, Varnode};

use crate::hot_isa::{op_bin, op_copy, op_load, op_un};
use crate::isa::IsaInfo;
use crate::model::{DecodedInst, PcodeInst, PcodeOp, UserOpId};

use super::riscv64::{REG_NAMES, Riscv64HotTable, fmt_shex};
use super::riscv64_rva23::FREG_NAMES;

/// Registered SLEIGH `CALLOTHER` user-op name for architectural RISC-V FP operations.
pub(crate) const FP_USER_OP_NAME: &str = "riscv_fp_exec";

const RV64_ADDR_BITS: u32 = 64;
const INSN_LEN_32: u8 = 4;
const SZ1: u32 = 1;
const SZ4: u32 = 4;
const SZ8: u32 = 8;

const OPC_LOAD_FP: u32 = 0x07;
const OPC_MADD: u32 = 0x43;
const OPC_MSUB: u32 = 0x47;
const OPC_NMSUB: u32 = 0x4b;
const OPC_NMADD: u32 = 0x4f;
const OPC_OP_FP: u32 = 0x53;
const OPC_SYSTEM: u32 = 0x73;

const OPC_MASK: u32 = 0x7f;
const REG_MASK: u32 = 0x1f;
const F3_MASK: u32 = 0x07;
const FMT_MASK: u32 = 0x03;
const CSR_MASK: u32 = 0xfff;

const CSR_FFLAGS: u32 = 0x001;
const CSR_FRM: u32 = 0x002;
const CSR_FCSR: u32 = 0x003;
const CSR_F3_RW: u32 = 1;
const CSR_F3_RS: u32 = 2;
const CSR_F3_RC: u32 = 3;
const CSR_F3_RWI: u32 = 5;
const CSR_F3_RSI: u32 = 6;
const CSR_F3_RCI: u32 = 7;

const RD_SH: u32 = 7;
const F3_SH: u32 = 12;
const RS1_SH: u32 = 15;
const RS2_SH: u32 = 20;
const F7_SH: u32 = 25;
const RS3_SH: u32 = 27;

const FMT_S: u32 = 0;
const FMT_D: u32 = 1;
const RM_DYN: u32 = 7;

const F3_FLW: u32 = 2;
const F3_FSGNJ: u32 = 0;
const F3_FSGNJN: u32 = 1;
const F3_FSGNJX: u32 = 2;
const F3_FMIN: u32 = 0;
const F3_FMAX: u32 = 1;
const F3_FLE: u32 = 0;
const F3_FLT: u32 = 1;
const F3_FEQ: u32 = 2;
const F3_FCLASS: u32 = 1;
const F3_RTZ: u32 = 1;

const F7_FADD_S: u32 = 0x00;
const F7_FADD_D: u32 = 0x01;
const F7_FSUB_S: u32 = 0x04;
const F7_FSUB_D: u32 = 0x05;
const F7_FMUL_S: u32 = 0x08;
const F7_FMUL_D: u32 = 0x09;
const F7_FDIV_S: u32 = 0x0c;
const F7_FDIV_D: u32 = 0x0d;
const F7_FSGNJ_S: u32 = 0x10;
const F7_FMM_S: u32 = 0x14;
const F7_FMM_D: u32 = 0x15;
const F7_FCVT_S_D: u32 = 0x20;
const F7_FCVT_D_S: u32 = 0x21;
const F7_FSQRT_S: u32 = 0x2c;
const F7_FSQRT_D: u32 = 0x2d;
const F7_FCMP_S: u32 = 0x50;
const F7_FCVT_INT_S: u32 = 0x60;
const F7_FCVT_INT_D: u32 = 0x61;
const F7_FCVT_S_INT: u32 = 0x68;
const F7_FCVT_D_INT: u32 = 0x69;
const F7_FMV_X_W: u32 = 0x70;
const F7_FMV_X_D: u32 = 0x71;
const F7_FMV_W_X: u32 = 0x78;
const F7_FMV_D_X: u32 = 0x79;

const RS2_W: usize = 0;
const RS2_WU: usize = 1;
const RS2_L: usize = 2;
const RS2_LU: usize = 3;
const RS2_FCVTMOD: usize = 8;

const NANBOX_HI: u64 = 0xffff_ffff_0000_0000;
const LOW32_MASK: u64 = 0x0000_0000_ffff_ffff;
const QNAN_S: u64 = 0x7fc0_0000;
const SIGN32_BIT: u64 = 0x8000_0000;
const MAG32_MASK: u64 = 0x7fff_ffff;
const F32_SIGN_SH: u64 = 31;
const F32_EXP_SH: u64 = 23;
const F32_EXP_MASK: u64 = 0xff;
const F32_FRAC_MASK: u64 = 0x007f_ffff;
const F32_QBIT_MASK: u64 = 1u64 << 22;
const F64_SIGN_SH: u64 = 63;
const F64_EXP_SH: u64 = 52;
const F64_EXP_MASK: u64 = 0x7ff;
const F64_FRAC_MASK: u64 = 0x000f_ffff_ffff_ffff;
const F64_QBIT_MASK: u64 = 1u64 << 51;

#[derive(Clone, Copy)]
struct FpFields {
    raw: u32,
    opc: u32,
    rd: usize,
    f3: u32,
    rs1: usize,
    rs2: usize,
    rs3: usize,
    fmt: u32,
    f7: u32,
}

impl FpFields {
    const fn parse(raw: u32) -> Self {
        Self {
            raw,
            opc: raw & OPC_MASK,
            rd: ((raw >> RD_SH) & REG_MASK) as usize,
            f3: (raw >> F3_SH) & F3_MASK,
            rs1: ((raw >> RS1_SH) & REG_MASK) as usize,
            rs2: ((raw >> RS2_SH) & REG_MASK) as usize,
            rs3: ((raw >> RS3_SH) & REG_MASK) as usize,
            fmt: (raw >> F7_SH) & FMT_MASK,
            f7: raw >> F7_SH,
        }
    }
}

#[derive(Clone, Copy)]
struct ClassSpec {
    sign_sh: u64,
    exp_sh: u64,
    exp_mask: u64,
    frac_mask: u64,
    qbit_mask: u64,
    check_nanbox: bool,
}

const CLASS_S: ClassSpec = ClassSpec {
    sign_sh: F32_SIGN_SH,
    exp_sh: F32_EXP_SH,
    exp_mask: F32_EXP_MASK,
    frac_mask: F32_FRAC_MASK,
    qbit_mask: F32_QBIT_MASK,
    check_nanbox: true,
};

const CLASS_D: ClassSpec = ClassSpec {
    sign_sh: F64_SIGN_SH,
    exp_sh: F64_EXP_SH,
    exp_mask: F64_EXP_MASK,
    frac_mask: F64_FRAC_MASK,
    qbit_mask: F64_QBIT_MASK,
    check_nanbox: false,
};

#[inline]
const fn valid_rm(f3: u32) -> bool {
    f3 <= 4 || f3 == RM_DYN
}

#[inline]
pub(super) const fn rm_name(f3: u32) -> &'static str {
    match f3 {
        0 => "rne",
        1 => "rtz",
        2 => "rdn",
        3 => "rup",
        4 => "rmm",
        _ => "dyn",
    }
}

/// Ensures [`FP_USER_OP_NAME`] is registered on little-endian 64-bit RISC-V ISAs.
pub(crate) fn register_user_op(
    arch: ArchId,
    endian: Endianness,
    addr_bits: u32,
    user_ops: &mut Vec<String>,
) {
    if arch == ArchId::Riscv64
        && endian == Endianness::Little
        && addr_bits == RV64_ADDR_BITS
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

/// Patches upstream Ghidra `riscv.rv32f.sinc` `fmv.x.w` on RV32 specs (`riscv.ilp32d.sla`)
/// where `*[register] (&frs1S)` reads register offset `0x200` (zero) instead of `f[rs1]`.
pub(crate) fn patch_rv32_fmv_x_w(ops: &mut Vec<PcodeInst>, info: &IsaInfo, slice: &[u8], len: u8) {
    if info.arch != ArchId::Riscv32 || len != INSN_LEN_32 || slice.len() < 4 {
        return;
    }
    let f = FpFields::parse(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]));
    if f.opc != OPC_OP_FP || f.f7 != F7_FMV_X_W || f.rs2 != 0 || f.f3 != 0 {
        return;
    }
    let Some(fsrc) = info.registers.varnode_by_name(FREG_NAMES[f.rs1]) else {
        return;
    };
    ops.clear();
    if f.rd == 0 {
        return;
    }
    let Some(xdst) = info.registers.varnode_by_name(REG_NAMES[f.rd]) else {
        return;
    };
    if fsrc.size == xdst.size {
        ops.push(op_copy(xdst, fsrc));
    } else if fsrc.size > xdst.size {
        ops.push(PcodeInst {
            op: PcodeOp::SubPiece,
            output: Some(xdst),
            inputs: vec![
                fsrc,
                Varnode {
                    space: info.const_space,
                    offset: 0,
                    size: SZ4,
                },
            ],
            target_space: None,
            user_op: None,
        });
    }
}

impl Riscv64HotTable {
    /// Decodes architectural RV64FD instructions that upstream Ghidra 12.2 `riscv.lp64d.sla`
    /// mis-lowers (e.g. `fmv.x.d`, `fmv.x.w`, `fclass.*`, FMA, `fcvt.*`, `fmin`/`fmax`, NaN-boxed
    /// single-precision ops, and static rounding modes).
    pub(super) fn decode_fp_32(
        &self,
        addr: Address,
        word: u32,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let fr = self.f.as_ref()?;
        let f = FpFields::parse(word);
        match f.opc {
            OPC_LOAD_FP if f.f3 == F3_FLW => Some(self.dec_flw(addr, f, fr, exec_only)),
            OPC_MADD | OPC_MSUB | OPC_NMSUB | OPC_NMADD => self.dec_fma(addr, f, fr, exec_only),
            OPC_OP_FP => self.dec_op_fp(addr, f, fr, exec_only),
            OPC_SYSTEM => self.dec_fp_csr(addr, f, exec_only),
            _ => None,
        }
    }

    pub(super) fn fp_call_inst(
        &self,
        output: Option<Varnode>,
        word: u32,
        srcs: &[Varnode],
    ) -> Option<PcodeInst> {
        let uid = self.fp_op?;
        let mut inputs = Vec::with_capacity(2 + srcs.len());
        inputs.push(self.c(u64::from(uid.0), SZ4));
        inputs.push(self.c(u64::from(word), SZ4));
        inputs.extend_from_slice(srcs);
        Some(PcodeInst {
            op: PcodeOp::CallOther,
            output,
            inputs,
            target_space: None,
            user_op: Some(uid),
        })
    }

    fn dec_flw(&self, addr: Address, f: FpFields, fr: &[Varnode; 32], xo: bool) -> DecodedInst {
        let imm = i64::from((f.raw as i32) >> RS2_SH);
        let ea = self.u(0, SZ8);
        let raw = self.u(1, SZ4);
        let ext = self.u(2, SZ8);
        let ops = vec![
            op_bin(
                PcodeOp::IntAdd,
                ea,
                self.reg(f.rs1),
                self.c(imm as u64, SZ8),
            ),
            op_load(self.const_sp, self.ram_sp, raw, ea),
            op_un(PcodeOp::IntZExt, ext, raw),
            op_bin(PcodeOp::IntOr, fr[f.rd], ext, self.c(NANBOX_HI, SZ8)),
        ];
        let text = if xo {
            String::new()
        } else {
            format!(
                "{},{}({})",
                FREG_NAMES[f.rd],
                fmt_shex(imm),
                REG_NAMES[f.rs1]
            )
        };
        self.finish(addr, INSN_LEN_32, xo, "flw", text, ops)
    }

    fn dec_fma(
        &self,
        addr: Address,
        f: FpFields,
        fr: &[Varnode; 32],
        xo: bool,
    ) -> Option<DecodedInst> {
        if !valid_rm(f.f3) || (f.fmt != FMT_S && f.fmt != FMT_D) {
            return None;
        }
        let mnem = match (f.opc, f.fmt) {
            (OPC_MADD, FMT_S) => "fmadd.s",
            (OPC_MADD, FMT_D) => "fmadd.d",
            (OPC_MSUB, FMT_S) => "fmsub.s",
            (OPC_MSUB, FMT_D) => "fmsub.d",
            (OPC_NMSUB, FMT_S) => "fnmsub.s",
            (OPC_NMSUB, FMT_D) => "fnmsub.d",
            (OPC_NMADD, FMT_S) => "fnmadd.s",
            _ => "fnmadd.d",
        };
        let call = self.fp_call_inst(Some(fr[f.rd]), f.raw, &[fr[f.rs1], fr[f.rs2], fr[f.rs3]])?;
        let text = if xo {
            String::new()
        } else {
            format!(
                "{},{},{},{},{}",
                FREG_NAMES[f.rd],
                FREG_NAMES[f.rs1],
                FREG_NAMES[f.rs2],
                FREG_NAMES[f.rs3],
                rm_name(f.f3)
            )
        };
        Some(self.finish(addr, INSN_LEN_32, xo, mnem, text, vec![call]))
    }

    fn dec_fp_csr(&self, addr: Address, f: FpFields, xo: bool) -> Option<DecodedInst> {
        let csr = (f.raw >> RS2_SH) & CSR_MASK;
        let csr_name = match csr {
            CSR_FFLAGS => "fflags",
            CSR_FRM => "frm",
            CSR_FCSR => "fcsr",
            _ => return None,
        };
        let (is_imm, mnem) = match f.f3 {
            CSR_F3_RW => (false, "csrrw"),
            CSR_F3_RS => (false, if f.rs1 == 0 { "csrr" } else { "csrrs" }),
            CSR_F3_RC => (false, "csrrc"),
            CSR_F3_RWI => (true, "csrrwi"),
            CSR_F3_RSI => (true, "csrrsi"),
            CSR_F3_RCI => (true, "csrrci"),
            _ => return None,
        };
        let src = if is_imm {
            self.c(f.rs1 as u64, SZ8)
        } else {
            self.reg(f.rs1)
        };
        let out = (f.rd != 0).then_some(self.x[f.rd]);
        let call = self.fp_call_inst(out, f.raw, &[src])?;
        let text = if xo {
            String::new()
        } else if mnem == "csrr" {
            format!("{},{csr_name}", REG_NAMES[f.rd])
        } else if is_imm {
            format!("{},{csr_name},{:#x}", REG_NAMES[f.rd], f.rs1)
        } else {
            format!("{},{csr_name},{}", REG_NAMES[f.rd], REG_NAMES[f.rs1])
        };
        Some(self.finish(addr, INSN_LEN_32, xo, mnem, text, vec![call]))
    }

    fn dec_op_fp(
        &self,
        addr: Address,
        f: FpFields,
        fr: &[Varnode; 32],
        xo: bool,
    ) -> Option<DecodedInst> {
        match (f.f7, f.rs2, f.f3) {
            // fmv.x.d / fmv.x.w / fmv.d.x / fmv.w.x (pure P-Code).
            (F7_FMV_X_D, 0, 0) => {
                let ops = if f.rd == 0 {
                    Vec::new()
                } else {
                    vec![op_copy(self.x[f.rd], fr[f.rs1])]
                };
                let text = fmt_pair(xo, REG_NAMES[f.rd], FREG_NAMES[f.rs1]);
                Some(self.finish(addr, INSN_LEN_32, xo, "fmv.x.d", text, ops))
            }
            (F7_FMV_X_W, 0, 0) => {
                let ops = if f.rd == 0 {
                    Vec::new()
                } else {
                    let lo = self.u(0, SZ4);
                    vec![
                        self.subpiece(lo, fr[f.rs1], 0),
                        op_un(PcodeOp::IntSExt, self.x[f.rd], lo),
                    ]
                };
                let text = fmt_pair(xo, REG_NAMES[f.rd], FREG_NAMES[f.rs1]);
                Some(self.finish(addr, INSN_LEN_32, xo, "fmv.x.w", text, ops))
            }
            (F7_FMV_D_X, 0, 0) => {
                let ops = vec![op_copy(fr[f.rd], self.reg(f.rs1))];
                let text = fmt_pair(xo, FREG_NAMES[f.rd], REG_NAMES[f.rs1]);
                Some(self.finish(addr, INSN_LEN_32, xo, "fmv.d.x", text, ops))
            }
            (F7_FMV_W_X, 0, 0) => {
                let lo = self.u(0, SZ4);
                let ext = self.u(1, SZ8);
                let ops = vec![
                    self.subpiece(lo, self.reg(f.rs1), 0),
                    op_un(PcodeOp::IntZExt, ext, lo),
                    op_bin(PcodeOp::IntOr, fr[f.rd], ext, self.c(NANBOX_HI, SZ8)),
                ];
                let text = fmt_pair(xo, FREG_NAMES[f.rd], REG_NAMES[f.rs1]);
                Some(self.finish(addr, INSN_LEN_32, xo, "fmv.w.x", text, ops))
            }

            // fclass.s / fclass.d (pure branchless P-Code).
            (F7_FMV_X_W, 0, F3_FCLASS) => {
                let ops = if f.rd == 0 {
                    Vec::new()
                } else {
                    self.emit_fclass(self.x[f.rd], fr[f.rs1], CLASS_S)
                };
                let text = fmt_pair(xo, REG_NAMES[f.rd], FREG_NAMES[f.rs1]);
                Some(self.finish(addr, INSN_LEN_32, xo, "fclass.s", text, ops))
            }
            (F7_FMV_X_D, 0, F3_FCLASS) => {
                let ops = if f.rd == 0 {
                    Vec::new()
                } else {
                    self.emit_fclass(self.x[f.rd], fr[f.rs1], CLASS_D)
                };
                let text = fmt_pair(xo, REG_NAMES[f.rd], FREG_NAMES[f.rs1]);
                Some(self.finish(addr, INSN_LEN_32, xo, "fclass.d", text, ops))
            }

            // fsgnj.s / fsgnjn.s / fsgnjx.s (pure P-Code with NaN-unboxing and NaN-boxing).
            (F7_FSGNJ_S, _, F3_FSGNJ | F3_FSGNJN | F3_FSGNJX) => {
                Some(self.dec_fsgnj_s(addr, f, fr, xo))
            }

            // fcvt.d.w / fcvt.d.wu (accept all valid `rm`, pure P-Code).
            (F7_FCVT_D_INT, RS2_W, rm) if valid_rm(rm) => {
                let lo = self.u(0, SZ4);
                let ops = vec![
                    self.subpiece(lo, self.reg(f.rs1), 0),
                    op_un(PcodeOp::FloatInt2Float, fr[f.rd], lo),
                ];
                let text = fmt_pair(xo, FREG_NAMES[f.rd], REG_NAMES[f.rs1]);
                Some(self.finish(addr, INSN_LEN_32, xo, "fcvt.d.w", text, ops))
            }
            (F7_FCVT_D_INT, RS2_WU, rm) if valid_rm(rm) => {
                let lo = self.u(0, SZ4);
                let ext = self.u(1, SZ8);
                let ops = vec![
                    self.subpiece(lo, self.reg(f.rs1), 0),
                    op_un(PcodeOp::IntZExt, ext, lo),
                    op_un(PcodeOp::FloatInt2Float, fr[f.rd], ext),
                ];
                let text = fmt_pair(xo, FREG_NAMES[f.rd], REG_NAMES[f.rs1]);
                Some(self.finish(addr, INSN_LEN_32, xo, "fcvt.d.wu", text, ops))
            }

            // fmin / fmax (.s / .d) via architectural userop.
            (F7_FMM_S | F7_FMM_D, _, F3_FMIN | F3_FMAX) => {
                let mnem = match (f.f7, f.f3) {
                    (F7_FMM_S, F3_FMIN) => "fmin.s",
                    (F7_FMM_S, F3_FMAX) => "fmax.s",
                    (F7_FMM_D, F3_FMIN) => "fmin.d",
                    _ => "fmax.d",
                };
                let call = self.fp_call_inst(Some(fr[f.rd]), f.raw, &[fr[f.rs1], fr[f.rs2]])?;
                let text = fmt_triple(xo, FREG_NAMES[f.rd], FREG_NAMES[f.rs1], FREG_NAMES[f.rs2]);
                Some(self.finish(addr, INSN_LEN_32, xo, mnem, text, vec![call]))
            }

            // feq.s / flt.s / fle.s via architectural userop (exact f32 NaN-unboxing + flags).
            (F7_FCMP_S, _, F3_FLE | F3_FLT | F3_FEQ) => {
                let mnem = match f.f3 {
                    F3_FLE => "fle.s",
                    F3_FLT => "flt.s",
                    _ => "feq.s",
                };
                let dst = (f.rd != 0).then_some(self.x[f.rd]);
                let call = self.fp_call_inst(dst, f.raw, &[fr[f.rs1], fr[f.rs2]])?;
                let text = fmt_triple(xo, REG_NAMES[f.rd], FREG_NAMES[f.rs1], FREG_NAMES[f.rs2]);
                Some(self.finish(addr, INSN_LEN_32, xo, mnem, text, vec![call]))
            }

            // fcvt.{w,wu,l,lu}.{s,d} and Zfa `fcvtmod.w.d`.
            (F7_FCVT_INT_S | F7_FCVT_INT_D, RS2_W..=RS2_LU, rm) if valid_rm(rm) => {
                let mnem = match (f.f7, f.rs2) {
                    (F7_FCVT_INT_S, RS2_W) => "fcvt.w.s",
                    (F7_FCVT_INT_S, RS2_WU) => "fcvt.wu.s",
                    (F7_FCVT_INT_S, RS2_L) => "fcvt.l.s",
                    (F7_FCVT_INT_S, RS2_LU) => "fcvt.lu.s",
                    (F7_FCVT_INT_D, RS2_W) => "fcvt.w.d",
                    (F7_FCVT_INT_D, RS2_WU) => "fcvt.wu.d",
                    (F7_FCVT_INT_D, RS2_L) => "fcvt.l.d",
                    _ => "fcvt.lu.d",
                };
                let dst = (f.rd != 0).then_some(self.x[f.rd]);
                let call = self.fp_call_inst(dst, f.raw, &[fr[f.rs1]])?;
                let text = fmt_triple(xo, REG_NAMES[f.rd], FREG_NAMES[f.rs1], rm_name(rm));
                Some(self.finish(addr, INSN_LEN_32, xo, mnem, text, vec![call]))
            }
            (F7_FCVT_INT_D, RS2_FCVTMOD, F3_RTZ) => {
                let dst = (f.rd != 0).then_some(self.x[f.rd]);
                let call = self.fp_call_inst(dst, f.raw, &[fr[f.rs1]])?;
                let text = fmt_triple(xo, REG_NAMES[f.rd], FREG_NAMES[f.rs1], "rtz");
                Some(self.finish(addr, INSN_LEN_32, xo, "fcvtmod.w.d", text, vec![call]))
            }

            // fcvt.s.d / fcvt.d.s (all valid `rm`, exact NaN-boxing/unboxing).
            (F7_FCVT_S_D, 1, rm) if valid_rm(rm) => {
                let call = self.fp_call_inst(Some(fr[f.rd]), f.raw, &[fr[f.rs1]])?;
                let text = fmt_triple(xo, FREG_NAMES[f.rd], FREG_NAMES[f.rs1], rm_name(rm));
                Some(self.finish(addr, INSN_LEN_32, xo, "fcvt.s.d", text, vec![call]))
            }
            (F7_FCVT_D_S, 0, rm) if valid_rm(rm) => {
                let call = self.fp_call_inst(Some(fr[f.rd]), f.raw, &[fr[f.rs1]])?;
                let text = fmt_pair(xo, FREG_NAMES[f.rd], FREG_NAMES[f.rs1]);
                Some(self.finish(addr, INSN_LEN_32, xo, "fcvt.d.s", text, vec![call]))
            }

            // fcvt.s.{w,wu,l,lu} (all valid `rm`, NaN-boxed) and static-rm `fcvt.d.{l,lu}`.
            (F7_FCVT_S_INT, RS2_W..=RS2_LU, rm) if valid_rm(rm) => {
                let mnem = match f.rs2 {
                    RS2_W => "fcvt.s.w",
                    RS2_WU => "fcvt.s.wu",
                    RS2_L => "fcvt.s.l",
                    _ => "fcvt.s.lu",
                };
                let call = self.fp_call_inst(Some(fr[f.rd]), f.raw, &[self.reg(f.rs1)])?;
                let text = fmt_triple(xo, FREG_NAMES[f.rd], REG_NAMES[f.rs1], rm_name(rm));
                Some(self.finish(addr, INSN_LEN_32, xo, mnem, text, vec![call]))
            }
            (F7_FCVT_D_INT, RS2_L | RS2_LU, rm) if valid_rm(rm) && rm != RM_DYN => {
                let mnem = if f.rs2 == RS2_L {
                    "fcvt.d.l"
                } else {
                    "fcvt.d.lu"
                };
                let call = self.fp_call_inst(Some(fr[f.rd]), f.raw, &[self.reg(f.rs1)])?;
                let text = fmt_triple(xo, FREG_NAMES[f.rd], REG_NAMES[f.rs1], rm_name(rm));
                Some(self.finish(addr, INSN_LEN_32, xo, mnem, text, vec![call]))
            }

            // Single-precision arithmetic/sqrt (all valid `rm`, NaN-boxed) and static-rm double ops.
            (F7_FADD_S | F7_FSUB_S | F7_FMUL_S | F7_FDIV_S, _, rm) if valid_rm(rm) => {
                let mnem = match f.f7 {
                    F7_FADD_S => "fadd.s",
                    F7_FSUB_S => "fsub.s",
                    F7_FMUL_S => "fmul.s",
                    _ => "fdiv.s",
                };
                let call = self.fp_call_inst(Some(fr[f.rd]), f.raw, &[fr[f.rs1], fr[f.rs2]])?;
                let text = fmt_quad(
                    xo,
                    FREG_NAMES[f.rd],
                    FREG_NAMES[f.rs1],
                    FREG_NAMES[f.rs2],
                    rm_name(rm),
                );
                Some(self.finish(addr, INSN_LEN_32, xo, mnem, text, vec![call]))
            }
            (F7_FSQRT_S, 0, rm) if valid_rm(rm) => {
                let call = self.fp_call_inst(Some(fr[f.rd]), f.raw, &[fr[f.rs1]])?;
                let text = fmt_triple(xo, FREG_NAMES[f.rd], FREG_NAMES[f.rs1], rm_name(rm));
                Some(self.finish(addr, INSN_LEN_32, xo, "fsqrt.s", text, vec![call]))
            }
            (F7_FADD_D | F7_FSUB_D | F7_FMUL_D | F7_FDIV_D, _, rm)
                if valid_rm(rm) && rm != RM_DYN =>
            {
                let mnem = match f.f7 {
                    F7_FADD_D => "fadd.d",
                    F7_FSUB_D => "fsub.d",
                    F7_FMUL_D => "fmul.d",
                    _ => "fdiv.d",
                };
                let call = self.fp_call_inst(Some(fr[f.rd]), f.raw, &[fr[f.rs1], fr[f.rs2]])?;
                let text = fmt_quad(
                    xo,
                    FREG_NAMES[f.rd],
                    FREG_NAMES[f.rs1],
                    FREG_NAMES[f.rs2],
                    rm_name(rm),
                );
                Some(self.finish(addr, INSN_LEN_32, xo, mnem, text, vec![call]))
            }
            (F7_FSQRT_D, 0, rm) if valid_rm(rm) && rm != RM_DYN => {
                let call = self.fp_call_inst(Some(fr[f.rd]), f.raw, &[fr[f.rs1]])?;
                let text = fmt_triple(xo, FREG_NAMES[f.rd], FREG_NAMES[f.rs1], rm_name(rm));
                Some(self.finish(addr, INSN_LEN_32, xo, "fsqrt.d", text, vec![call]))
            }
            _ => None,
        }
    }

    fn dec_fsgnj_s(&self, addr: Address, f: FpFields, fr: &[Varnode; 32], xo: bool) -> DecodedInst {
        let mut ops = Vec::with_capacity(24);
        let mut slot = 0u64;
        let a = self.emit_unbox_f32(&mut ops, fr[f.rs1], &mut slot);
        let b = if f.rs1 == f.rs2 {
            a
        } else {
            self.emit_unbox_f32(&mut ops, fr[f.rs2], &mut slot)
        };
        let mag = alloc_u(self, &mut slot, SZ8);
        ops.push(op_bin(PcodeOp::IntAnd, mag, a, self.c(MAG32_MASK, SZ8)));
        let sgn = alloc_u(self, &mut slot, SZ8);
        match f.f3 {
            F3_FSGNJ => ops.push(op_bin(PcodeOp::IntAnd, sgn, b, self.c(SIGN32_BIT, SZ8))),
            F3_FSGNJN => {
                let nb = alloc_u(self, &mut slot, SZ8);
                ops.push(op_un(PcodeOp::IntNegate, nb, b));
                ops.push(op_bin(PcodeOp::IntAnd, sgn, nb, self.c(SIGN32_BIT, SZ8)));
            }
            _ => {
                let xb = alloc_u(self, &mut slot, SZ8);
                ops.push(op_bin(PcodeOp::IntXor, xb, a, b));
                ops.push(op_bin(PcodeOp::IntAnd, sgn, xb, self.c(SIGN32_BIT, SZ8)));
            }
        }
        let combined = alloc_u(self, &mut slot, SZ8);
        ops.push(op_bin(PcodeOp::IntOr, combined, mag, sgn));
        ops.push(op_bin(
            PcodeOp::IntOr,
            fr[f.rd],
            combined,
            self.c(NANBOX_HI, SZ8),
        ));
        let (mnem, text) = if f.rs1 == f.rs2 {
            let m = match f.f3 {
                F3_FSGNJ => "fmv.s",
                F3_FSGNJN => "fneg.s",
                _ => "fabs.s",
            };
            (m, fmt_pair(xo, FREG_NAMES[f.rd], FREG_NAMES[f.rs1]))
        } else {
            let m = match f.f3 {
                F3_FSGNJ => "fsgnj.s",
                F3_FSGNJN => "fsgnjn.s",
                _ => "fsgnjx.s",
            };
            (
                m,
                fmt_triple(xo, FREG_NAMES[f.rd], FREG_NAMES[f.rs1], FREG_NAMES[f.rs2]),
            )
        };
        self.finish(addr, INSN_LEN_32, xo, mnem, text, ops)
    }

    fn emit_unbox_f32(&self, ops: &mut Vec<PcodeInst>, src: Varnode, slot: &mut u64) -> Varnode {
        let hi = alloc_u(self, slot, SZ8);
        let ok = alloc_u(self, slot, SZ1);
        let lo = alloc_u(self, slot, SZ8);
        let out = alloc_u(self, slot, SZ8);
        ops.push(op_bin(PcodeOp::IntRight, hi, src, self.c(32, SZ8)));
        ops.push(op_bin(PcodeOp::IntEqual, ok, hi, self.c(LOW32_MASK, SZ8)));
        ops.push(op_bin(PcodeOp::IntAnd, lo, src, self.c(LOW32_MASK, SZ8)));
        self.push_sel_seq(ops, ok, lo, self.c(QNAN_S, SZ8), out, slot);
        out
    }

    fn emit_fclass(&self, dst: Varnode, src: Varnode, spec: ClassSpec) -> Vec<PcodeInst> {
        let mut ops = Vec::with_capacity(42);
        let mut slot = 0u64;
        let val = if spec.check_nanbox {
            let lo = alloc_u(self, &mut slot, SZ8);
            ops.push(op_bin(PcodeOp::IntAnd, lo, src, self.c(LOW32_MASK, SZ8)));
            lo
        } else {
            src
        };
        let sign_raw = alloc_u(self, &mut slot, SZ8);
        let is_neg = alloc_u(self, &mut slot, SZ1);
        let exp_sh = alloc_u(self, &mut slot, SZ8);
        let exp = alloc_u(self, &mut slot, SZ8);
        let frac = alloc_u(self, &mut slot, SZ8);
        let exp_zero = alloc_u(self, &mut slot, SZ1);
        let exp_max = alloc_u(self, &mut slot, SZ1);
        let frac_zero = alloc_u(self, &mut slot, SZ1);
        let frac_nz = alloc_u(self, &mut slot, SZ1);
        let raw_nan = alloc_u(self, &mut slot, SZ1);
        let is_sub = alloc_u(self, &mut slot, SZ1);
        let exp_nz = alloc_u(self, &mut slot, SZ1);
        let sub_u = alloc_u(self, &mut slot, SZ8);
        let enz_u = alloc_u(self, &mut slot, SZ8);
        let enz2 = alloc_u(self, &mut slot, SZ8);
        let emax_u = alloc_u(self, &mut slot, SZ8);
        let mag0 = alloc_u(self, &mut slot, SZ8);
        let mag = alloc_u(self, &mut slot, SZ8);
        let pos_idx = alloc_u(self, &mut slot, SZ8);
        let neg_idx = alloc_u(self, &mut slot, SZ8);
        let fin_idx = alloc_u(self, &mut slot, SZ8);
        let qmask = alloc_u(self, &mut slot, SZ8);
        let raw_qbit = alloc_u(self, &mut slot, SZ1);

        ops.push(op_bin(
            PcodeOp::IntRight,
            sign_raw,
            val,
            self.c(spec.sign_sh, SZ8),
        ));
        ops.push(op_bin(
            PcodeOp::IntNotEqual,
            is_neg,
            sign_raw,
            self.c(0, SZ8),
        ));
        ops.push(op_bin(
            PcodeOp::IntRight,
            exp_sh,
            val,
            self.c(spec.exp_sh, SZ8),
        ));
        ops.push(op_bin(
            PcodeOp::IntAnd,
            exp,
            exp_sh,
            self.c(spec.exp_mask, SZ8),
        ));
        ops.push(op_bin(
            PcodeOp::IntAnd,
            frac,
            val,
            self.c(spec.frac_mask, SZ8),
        ));
        ops.push(op_bin(PcodeOp::IntEqual, exp_zero, exp, self.c(0, SZ8)));
        ops.push(op_bin(
            PcodeOp::IntEqual,
            exp_max,
            exp,
            self.c(spec.exp_mask, SZ8),
        ));
        ops.push(op_bin(PcodeOp::IntEqual, frac_zero, frac, self.c(0, SZ8)));
        ops.push(op_un(PcodeOp::BoolNegate, frac_nz, frac_zero));
        ops.push(op_bin(PcodeOp::BoolAnd, raw_nan, exp_max, frac_nz));
        ops.push(op_bin(PcodeOp::BoolAnd, is_sub, exp_zero, frac_nz));
        ops.push(op_un(PcodeOp::BoolNegate, exp_nz, exp_zero));
        ops.push(op_un(PcodeOp::IntZExt, sub_u, is_sub));
        ops.push(op_un(PcodeOp::IntZExt, enz_u, exp_nz));
        ops.push(op_bin(PcodeOp::IntLeft, enz2, enz_u, self.c(1, SZ8)));
        ops.push(op_un(PcodeOp::IntZExt, emax_u, exp_max));
        ops.push(op_bin(PcodeOp::IntAdd, mag0, sub_u, enz2));
        ops.push(op_bin(PcodeOp::IntAdd, mag, mag0, emax_u));
        ops.push(op_bin(PcodeOp::IntAdd, pos_idx, mag, self.c(4, SZ8)));
        ops.push(op_bin(PcodeOp::IntSub, neg_idx, self.c(3, SZ8), mag));
        self.push_sel_seq(&mut ops, is_neg, neg_idx, pos_idx, fin_idx, &mut slot);
        ops.push(op_bin(
            PcodeOp::IntAnd,
            qmask,
            val,
            self.c(spec.qbit_mask, SZ8),
        ));
        ops.push(op_bin(
            PcodeOp::IntNotEqual,
            raw_qbit,
            qmask,
            self.c(0, SZ8),
        ));

        let (is_nan, eff_qbit) = if spec.check_nanbox {
            let hi = alloc_u(self, &mut slot, SZ8);
            let bad_box = alloc_u(self, &mut slot, SZ1);
            let nan_comb = alloc_u(self, &mut slot, SZ1);
            let qbit_comb = alloc_u(self, &mut slot, SZ1);
            ops.push(op_bin(PcodeOp::IntRight, hi, src, self.c(32, SZ8)));
            ops.push(op_bin(
                PcodeOp::IntNotEqual,
                bad_box,
                hi,
                self.c(LOW32_MASK, SZ8),
            ));
            ops.push(op_bin(PcodeOp::BoolOr, nan_comb, raw_nan, bad_box));
            ops.push(op_bin(PcodeOp::BoolOr, qbit_comb, raw_qbit, bad_box));
            (nan_comb, qbit_comb)
        } else {
            (raw_nan, raw_qbit)
        };

        let qbit_u = alloc_u(self, &mut slot, SZ8);
        let nan_idx = alloc_u(self, &mut slot, SZ8);
        let final_idx = alloc_u(self, &mut slot, SZ8);
        ops.push(op_un(PcodeOp::IntZExt, qbit_u, eff_qbit));
        ops.push(op_bin(PcodeOp::IntAdd, nan_idx, qbit_u, self.c(8, SZ8)));
        self.push_sel_seq(&mut ops, is_nan, nan_idx, fin_idx, final_idx, &mut slot);
        ops.push(op_bin(PcodeOp::IntLeft, dst, self.c(1, SZ8), final_idx));
        ops
    }

    fn push_sel_seq(
        &self,
        ops: &mut Vec<PcodeInst>,
        cond: Varnode,
        t: Varnode,
        f: Varnode,
        dst: Varnode,
        slot: &mut u64,
    ) {
        let sz = dst.size;
        let z = alloc_u(self, slot, sz);
        let m = alloc_u(self, slot, sz);
        let x = alloc_u(self, slot, sz);
        let a = alloc_u(self, slot, sz);
        ops.push(op_un(PcodeOp::IntZExt, z, cond));
        ops.push(op_un(PcodeOp::Int2Comp, m, z));
        ops.push(op_bin(PcodeOp::IntXor, x, t, f));
        ops.push(op_bin(PcodeOp::IntAnd, a, x, m));
        ops.push(op_bin(PcodeOp::IntXor, dst, f, a));
    }
}

#[inline]
fn alloc_u(tbl: &Riscv64HotTable, slot: &mut u64, size: u32) -> Varnode {
    let vn = tbl.u(*slot, size);
    *slot += 1;
    vn
}

fn fmt_pair(xo: bool, a: &str, b: &str) -> String {
    if xo {
        String::new()
    } else {
        format!("{a},{b}")
    }
}

fn fmt_triple(xo: bool, a: &str, b: &str, c: &str) -> String {
    if xo {
        String::new()
    } else {
        format!("{a},{b},{c}")
    }
}

fn fmt_quad(xo: bool, a: &str, b: &str, c: &str, d: &str) -> String {
    if xo {
        String::new()
    } else {
        format!("{a},{b},{c},{d}")
    }
}

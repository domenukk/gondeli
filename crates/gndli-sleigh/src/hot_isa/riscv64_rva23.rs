// SPDX-License-Identifier: MIT OR Apache-2.0
//! Scalar RISC-V RVA23U64 pure P-Code decoders (`Zba`, `Zbb`, `Zbs`, `Zicond`, `Zfa`,
//! `Zicboz`, `Zicbom`, `Zicbop`, `Zihintpause`, `Zihintntl`, and `Zimop`).
//!
//! Invoked both from `hot_isa` and (when `enable_hot_isa == false`) for RVA23 encodings that
//! Ghidra 12.2 `riscv.lp64d.sla` omits or lowers as empty no-ops (e.g. `Zba` `sh3add`).

#![forbid(unsafe_code)]

use gndli_core::{Address, Varnode};

use crate::hot_isa::{op_bin, op_copy, op_store, op_un};
use crate::model::{DecodedInst, PcodeInst, PcodeOp};

use super::riscv64::{REG_NAMES, Riscv64HotTable, fmt_shex};

macro_rules! def_consts {
    ($ty:ty; $($name:ident = $val:expr),* $(,)?) => { $(const $name: $ty = $val;)* };
}

macro_rules! emit_ops {
    ($tbl:expr, $ops:expr; $($tok:tt)*) => { emit_ops!(@s $tbl, $ops; $($tok)*); };
    (@s $tbl:expr, $ops:expr;) => {};
    (@s $tbl:expr, $ops:expr; $d:expr => sub0($a:expr); $($r:tt)*) => {
        $ops.push($tbl.subpiece($d, $a, 0)); emit_ops!(@s $tbl, $ops; $($r)*);
    };
    (@s $tbl:expr, $ops:expr; $d:expr => $op:ident($a:expr, $b:expr); $($r:tt)*) => {
        $ops.push(op_bin(PcodeOp::$op, $d, $a, $b)); emit_ops!(@s $tbl, $ops; $($r)*);
    };
    (@s $tbl:expr, $ops:expr; $d:expr => $op:ident($a:expr); $($r:tt)*) => {
        $ops.push(op_un(PcodeOp::$op, $d, $a)); emit_ops!(@s $tbl, $ops; $($r)*);
    };
}

/// ABI names for the 32 RISC-V floating-point registers (`f0..f31`).
pub(super) const FREG_NAMES: [&str; 32] = [
    "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fa0", "fa1", "fa2",
    "fa3", "fa4", "fa5", "fa6", "fa7", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7", "fs8", "fs9",
    "fs10", "fs11", "ft8", "ft9", "ft10", "ft11",
];

const INSN_LEN_32: u8 = 4;

def_consts! { u32;
    SZ1 = 1, SZ2 = 2, SZ4 = 4, SZ8 = 8,
    OPC_MISC_MEM = 0x0f, OPC_OP_IMM = 0x13, OPC_OP_IMM_32 = 0x1b,
    OPC_OP = 0x33, OPC_OP_32 = 0x3b, OPC_OP_FP = 0x53, OPC_SYSTEM = 0x73,
    OPC_MASK = 0x7f, REG_MASK = 0x1f, F3_MASK = 0x07, IMM12_MASK = 0xfff, SHAMT6_MASK = 0x3f,
    RD_SH = 7, F3_SH = 12, RS1_SH = 15, RS2_SH = 20, F7_SH = 25, F6_SH = 26,
    F7_ADDUW = 0x04, F7_MINMAX = 0x05, F7_ZICOND = 0x07, F7_SHADD = 0x10,
    F7_BSET = 0x14, F7_LOGICN = 0x20, F7_BCLR = 0x24, F7_ROT = 0x30, F7_BINV = 0x34,
    F6_SLLIUW = 0x02, F6_BSETI = 0x0a, F6_BCLRI = 0x12, F6_RORI = 0x18, F6_BINVI = 0x1a,
    IMM_ZEXTH = 0x080, IMM_ORCB = 0x287, IMM_CLZ = 0x600, IMM_CTZ = 0x601,
    IMM_CPOP = 0x602, IMM_SEXTB = 0x604, IMM_SEXTH = 0x605, IMM_REV8 = 0x6b8,
    F3_CBO = 2, IMM_CBO_INVAL = 0, IMM_CBO_CLEAN = 1, IMM_CBO_FLUSH = 2, IMM_CBO_ZERO = 4,
    F3_PREFETCH = 6, PREF_I = 0, PREF_R = 1, PREF_W = 3, PREF_OFF_MASK = !0x1f,
    WORD_PAUSE = 0x0100_000f, WORD_NTL_P1 = 0x0020_0033, WORD_NTL_PALL = 0x0030_0033,
    WORD_NTL_S1 = 0x0040_0033, WORD_NTL_ALL = 0x0050_0033,
    F3_ZIMOP = 4, ZIMOP_R_MASK = 0xb3c, ZIMOP_R_VAL = 0x81c,
    ZIMOP_RR_MASK = 0x59, ZIMOP_RR_VAL = 0x41,
    F7_FMM_S = 0x14, F7_FMM_D = 0x15, F7_FRND_S = 0x20, F7_FRND_D = 0x21,
    F7_FCMPQ_S = 0x50, F7_FCMPQ_D = 0x51, F7_FLI_S = 0x78, F7_FLI_D = 0x79,
    F3_FMINM = 2, F3_FMAXM = 3, F3_FLEQ = 4, F3_FLTQ = 5,
    RM_RNE = 0, RM_RTZ = 1, RM_RDN = 2, RM_RUP = 3, RM_RMM = 4, RM_DYN = 7,
}

def_consts! { usize; RS2_FLI = 1, RS2_FROUND = 4, RS2_FROUNDNX = 5 }

def_consts! { u64;
    WBITS = 32, DBITS = 64, WMASK = 0x1f, DMASK = 0x3f,
    LINE_MASK = !63u64, LINE_DWORDS = 8, NANBOX_HI = 0xffff_ffff_0000_0000,
    QNAN_S = 0x7fc0_0000, QNAN_D = 0x7ff8_0000_0000_0000,
    SIGN_S = 0x8000_0000, SIGN_D = 0x8000_0000_0000_0000,
    HALF_S = 0x3f00_0000, HALF_D = 0x3fe0_0000_0000_0000,
    ONE_S = 0x3f80_0000, ONE_D = 0x3ff0_0000_0000_0000,
    ORCB_LO7 = 0x7f7f_7f7f_7f7f_7f7f, ORCB_HI1 = 0x8080_8080_8080_8080,
    ORCB_SH = 7, ORCB_MUL = 0xff,
    REV_BMASK = 0x00ff_00ff_00ff_00ff, REV_HMASK = 0x0000_ffff_0000_ffff,
    REV_BSH = 8, REV_HSH = 16, REV_WSH = 32,
}

/// RISC-V `Zfa` `fli.s` 32-entry IEEE-754 single-precision constant table.
const FLI_F32_BITS: [u32; 32] = [
    0xbf80_0000,
    0x0080_0000,
    0x3780_0000,
    0x3800_0000,
    0x3b80_0000,
    0x3c00_0000,
    0x3d80_0000,
    0x3e00_0000,
    0x3e80_0000,
    0x3ea0_0000,
    0x3ec0_0000,
    0x3ee0_0000,
    0x3f00_0000,
    0x3f20_0000,
    0x3f40_0000,
    0x3f60_0000,
    0x3f80_0000,
    0x3fa0_0000,
    0x3fc0_0000,
    0x3fe0_0000,
    0x4000_0000,
    0x4020_0000,
    0x4040_0000,
    0x4080_0000,
    0x4100_0000,
    0x4180_0000,
    0x4300_0000,
    0x4380_0000,
    0x4700_0000,
    0x4780_0000,
    0x7f80_0000,
    0x7fc0_0000,
];

/// RISC-V `Zfa` `fli.d` 32-entry IEEE-754 double-precision constant table.
const FLI_F64_BITS: [u64; 32] = [
    0xbff0_0000_0000_0000,
    0x0010_0000_0000_0000,
    0x3ef0_0000_0000_0000,
    0x3f00_0000_0000_0000,
    0x3f70_0000_0000_0000,
    0x3f80_0000_0000_0000,
    0x3fb0_0000_0000_0000,
    0x3fc0_0000_0000_0000,
    0x3fd0_0000_0000_0000,
    0x3fd4_0000_0000_0000,
    0x3fd8_0000_0000_0000,
    0x3fdc_0000_0000_0000,
    0x3fe0_0000_0000_0000,
    0x3fe4_0000_0000_0000,
    0x3fe8_0000_0000_0000,
    0x3fec_0000_0000_0000,
    0x3ff0_0000_0000_0000,
    0x3ff4_0000_0000_0000,
    0x3ff8_0000_0000_0000,
    0x3ffc_0000_0000_0000,
    0x4000_0000_0000_0000,
    0x4004_0000_0000_0000,
    0x4008_0000_0000_0000,
    0x4010_0000_0000_0000,
    0x4020_0000_0000_0000,
    0x4030_0000_0000_0000,
    0x4060_0000_0000_0000,
    0x4070_0000_0000_0000,
    0x40e0_0000_0000_0000,
    0x40f0_0000_0000_0000,
    0x7ff0_0000_0000_0000,
    0x7ff8_0000_0000_0000,
];

const FLI_NAMES: [&str; 32] = [
    "-1.0", "min", "2^-16", "2^-15", "2^-8", "2^-7", "0.0625", "0.125", "0.25", "0.3125", "0.375",
    "0.4375", "0.5", "0.625", "0.75", "0.875", "1.0", "1.25", "1.5", "1.75", "2.0", "2.5", "3.0",
    "4.0", "8.0", "16.0", "128.0", "256.0", "32768.0", "65536.0", "inf", "nan",
];

#[derive(Clone, Copy)]
struct RvFields {
    raw: u32,
    opc: u32,
    rd: usize,
    f3: u32,
    rs1: usize,
    rs2: usize,
    f7: u32,
    f6: u32,
    imm12: u32,
    sh6: u64,
}

impl RvFields {
    const fn parse(raw: u32) -> Self {
        let imm12 = (raw >> RS2_SH) & IMM12_MASK;
        let rd = ((raw >> RD_SH) & REG_MASK) as usize;
        let rs1 = ((raw >> RS1_SH) & REG_MASK) as usize;
        let rs2 = ((raw >> RS2_SH) & REG_MASK) as usize;
        Self {
            raw,
            opc: raw & OPC_MASK,
            rd,
            f3: (raw >> F3_SH) & F3_MASK,
            rs1,
            rs2,
            f7: raw >> F7_SH,
            f6: raw >> F6_SH,
            imm12,
            sh6: (imm12 & SHAMT6_MASK) as u64,
        }
    }
}

#[derive(Clone, Copy)]
struct FloatFmt {
    size: u32,
    qnan: u64,
    sign: u64,
    half: u64,
    one: u64,
}

impl FloatFmt {
    const fn new(size: u32, qnan: u64, sign: u64, half: u64, one: u64) -> Self {
        Self {
            size,
            qnan,
            sign,
            half,
            one,
        }
    }
}

const FMT_S: FloatFmt = FloatFmt::new(SZ4, QNAN_S, SIGN_S, HALF_S, ONE_S);
const FMT_D: FloatFmt = FloatFmt::new(SZ8, QNAN_D, SIGN_D, HALF_D, ONE_D);

struct OpRes {
    mnem: &'static str,
    ops: Vec<PcodeInst>,
}

impl OpRes {
    fn new(mnem: &'static str, ops: Vec<PcodeInst>) -> Self {
        Self { mnem, ops }
    }
}

#[derive(Clone, Copy)]
struct FloatSpec {
    mnem: &'static str,
    fmt: FloatFmt,
    flag: bool,
}

impl FloatSpec {
    const fn new(mnem: &'static str, fmt: FloatFmt, flag: bool) -> Self {
        Self { mnem, fmt, flag }
    }
}

fn pick<T>(cond: bool, t: T, f: T) -> T {
    if cond { t } else { f }
}

fn fmt2(xo: bool, a: &str, b: &str) -> String {
    if xo {
        String::new()
    } else {
        format!("{a},{b}")
    }
}

fn fmt3(xo: bool, a: &str, b: &str, c: &str) -> String {
    if xo {
        String::new()
    } else {
        format!("{a},{b},{c}")
    }
}

impl Riscv64HotTable {
    /// Decodes one 32-bit scalar RVA23 instruction into pure P-Code.
    pub(super) fn decode_rva23_32(
        &self,
        addr: Address,
        word: u32,
        xo: bool,
    ) -> Option<DecodedInst> {
        let f = RvFields::parse(word);
        match f.opc {
            OPC_OP => self.dec_op(addr, f, xo),
            OPC_OP_32 => self.dec_op32(addr, f, xo),
            OPC_OP_IMM => self.dec_imm(addr, f, xo),
            OPC_OP_IMM_32 => self.dec_imm32(addr, f, xo),
            OPC_MISC_MEM => self.dec_misc(addr, f, xo),
            OPC_SYSTEM => self.dec_zimop(addr, f, xo),
            OPC_OP_FP => self.dec_zfa(addr, f, xo),
            _ => None,
        }
    }

    fn fin_x(
        &self,
        addr: Address,
        rd: usize,
        xo: bool,
        m: &'static str,
        s: String,
        ops: Vec<PcodeInst>,
    ) -> DecodedInst {
        self.finish(
            addr,
            INSN_LEN_32,
            xo,
            m,
            s,
            if rd == 0 { Vec::new() } else { ops },
        )
    }

    fn fin_r(&self, a: Address, f: RvFields, xo: bool, d: OpRes) -> DecodedInst {
        self.fin_x(
            a,
            f.rd,
            xo,
            d.mnem,
            fmt3(xo, REG_NAMES[f.rd], REG_NAMES[f.rs1], REG_NAMES[f.rs2]),
            d.ops,
        )
    }

    fn fin_u(
        &self,
        a: Address,
        f: RvFields,
        xo: bool,
        m: &'static str,
        o: Vec<PcodeInst>,
    ) -> DecodedInst {
        self.fin_x(
            a,
            f.rd,
            xo,
            m,
            fmt2(xo, REG_NAMES[f.rd], REG_NAMES[f.rs1]),
            o,
        )
    }

    fn fin_sh(
        &self,
        a: Address,
        f: RvFields,
        xo: bool,
        m: &'static str,
        sh: u64,
        o: Vec<PcodeInst>,
    ) -> DecodedInst {
        let s = if xo {
            String::new()
        } else {
            format!("{},{},{sh:#x}", REG_NAMES[f.rd], REG_NAMES[f.rs1])
        };
        self.fin_x(a, f.rd, xo, m, s, o)
    }

    fn mk_logicn(&self, dst: Varnode, a: Varnode, b: Varnode, op: PcodeOp) -> Vec<PcodeInst> {
        vec![
            op_un(PcodeOp::IntNegate, self.u(0, SZ8), b),
            op_bin(op, dst, a, self.u(0, SZ8)),
        ]
    }

    fn mk_ext(&self, dst: Varnode, a: Varnode, sz: u32, op: PcodeOp) -> Vec<PcodeInst> {
        vec![
            self.subpiece(self.u(0, sz), a, 0),
            op_un(op, dst, self.u(0, sz)),
        ]
    }

    fn mk_wcnt(&self, dst: Varnode, a: Varnode, op: PcodeOp) -> Vec<PcodeInst> {
        let lo = self.u(0, SZ4);
        let cnt = self.u(1, SZ4);
        vec![
            self.subpiece(lo, a, 0),
            op_un(op, cnt, lo),
            op_un(PcodeOp::IntZExt, dst, cnt),
        ]
    }

    fn dec_op(&self, addr: Address, f: RvFields, xo: bool) -> Option<DecodedInst> {
        let hint = match f.raw {
            WORD_NTL_P1 => Some("ntl.p1"),
            WORD_NTL_PALL => Some("ntl.pall"),
            WORD_NTL_S1 => Some("ntl.s1"),
            WORD_NTL_ALL => Some("ntl.all"),
            _ => None,
        };
        if let Some(m) = hint {
            return Some(self.finish(addr, INSN_LEN_32, xo, m, String::new(), Vec::new()));
        }
        let a = self.reg(f.rs1);
        let b = self.reg(f.rs2);
        let dst = self.x[f.rd];
        let d = match (f.f3, f.f7) {
            (2, F7_SHADD) => OpRes::new("sh1add", self.emit_shadd(dst, a, b, 1, false)),
            (4, F7_SHADD) => OpRes::new("sh2add", self.emit_shadd(dst, a, b, 2, false)),
            (6, F7_SHADD) => OpRes::new("sh3add", self.emit_shadd(dst, a, b, 3, false)),
            (7, F7_LOGICN) => OpRes::new("andn", self.mk_logicn(dst, a, b, PcodeOp::IntAnd)),
            (6, F7_LOGICN) => OpRes::new("orn", self.mk_logicn(dst, a, b, PcodeOp::IntOr)),
            (4, F7_LOGICN) => {
                let mut ops = Vec::with_capacity(2);
                emit_ops! { self, ops; self.u(0, SZ8) => IntXor(a, b); dst => IntNegate(self.u(0, SZ8)); }
                OpRes::new("xnor", ops)
            }
            (4, F7_MINMAX) => {
                OpRes::new("min", self.emit_minmax(dst, a, b, PcodeOp::IntSLess, false))
            }
            (5, F7_MINMAX) => {
                OpRes::new("minu", self.emit_minmax(dst, a, b, PcodeOp::IntLess, false))
            }
            (6, F7_MINMAX) => {
                OpRes::new("max", self.emit_minmax(dst, a, b, PcodeOp::IntSLess, true))
            }
            (7, F7_MINMAX) => {
                OpRes::new("maxu", self.emit_minmax(dst, a, b, PcodeOp::IntLess, true))
            }
            (1, F7_ROT) => OpRes::new("rol", self.emit_rot_reg(dst, a, b, false, SZ8)),
            (5, F7_ROT) => OpRes::new("ror", self.emit_rot_reg(dst, a, b, true, SZ8)),
            (1, F7_BSET) => OpRes::new("bset", self.emit_bit_reg(dst, a, b, PcodeOp::IntOr, false)),
            (1, F7_BCLR) => OpRes::new("bclr", self.emit_bit_reg(dst, a, b, PcodeOp::IntAnd, true)),
            (1, F7_BINV) => {
                OpRes::new("binv", self.emit_bit_reg(dst, a, b, PcodeOp::IntXor, false))
            }
            (5, F7_BCLR) => {
                let mut ops = Vec::with_capacity(3);
                emit_ops! { self, ops;
                    self.u(0, SZ8) => IntAnd(b, self.c(DMASK, SZ8));
                    self.u(1, SZ8) => IntRight(a, self.u(0, SZ8));
                    dst => IntAnd(self.u(1, SZ8), self.c(1, SZ8));
                }
                OpRes::new("bext", ops)
            }
            (5, F7_ZICOND) => OpRes::new(
                "czero.eqz",
                self.emit_czero(dst, a, b, PcodeOp::IntNotEqual),
            ),
            (7, F7_ZICOND) => {
                OpRes::new("czero.nez", self.emit_czero(dst, a, b, PcodeOp::IntEqual))
            }
            _ => return None,
        };
        Some(self.fin_r(addr, f, xo, d))
    }

    fn dec_op32(&self, addr: Address, f: RvFields, xo: bool) -> Option<DecodedInst> {
        let a = self.reg(f.rs1);
        let b = self.reg(f.rs2);
        let dst = self.x[f.rd];
        if f.f3 == 4 && f.imm12 == IMM_ZEXTH {
            return Some(self.fin_u(
                addr,
                f,
                xo,
                "zext.h",
                self.mk_ext(dst, a, SZ2, PcodeOp::IntZExt),
            ));
        }
        let d = match (f.f3, f.f7) {
            (0, F7_ADDUW) => OpRes::new("add.uw", self.emit_shadd(dst, a, b, 0, true)),
            (2, F7_SHADD) => OpRes::new("sh1add.uw", self.emit_shadd(dst, a, b, 1, true)),
            (4, F7_SHADD) => OpRes::new("sh2add.uw", self.emit_shadd(dst, a, b, 2, true)),
            (6, F7_SHADD) => OpRes::new("sh3add.uw", self.emit_shadd(dst, a, b, 3, true)),
            (1, F7_ROT) => OpRes::new("rolw", self.emit_rot_reg(dst, a, b, false, SZ4)),
            (5, F7_ROT) => OpRes::new("rorw", self.emit_rot_reg(dst, a, b, true, SZ4)),
            _ => return None,
        };
        Some(self.fin_r(addr, f, xo, d))
    }

    fn dec_imm(&self, addr: Address, f: RvFields, xo: bool) -> Option<DecodedInst> {
        if f.rd == 0 && f.f3 == F3_PREFETCH {
            let m = match f.rs2 as u32 {
                PREF_I => "prefetch.i",
                PREF_R => "prefetch.r",
                PREF_W => "prefetch.w",
                _ => return None,
            };
            let off = i64::from(((f.raw & PREF_OFF_MASK) as i32) >> RS2_SH);
            let s = if xo {
                String::new()
            } else {
                format!("{}({})", fmt_shex(off), REG_NAMES[f.rs1])
            };
            return Some(self.finish(addr, INSN_LEN_32, xo, m, s, Vec::new()));
        }
        let a = self.reg(f.rs1);
        let dst = self.x[f.rd];
        let u = match (f.f3, f.imm12) {
            (1, IMM_CLZ) => Some(OpRes::new("clz", vec![op_un(PcodeOp::LzCount, dst, a)])),
            (1, IMM_CTZ) => Some(OpRes::new("ctz", self.emit_ctz(dst, a, false))),
            (1, IMM_CPOP) => Some(OpRes::new("cpop", vec![op_un(PcodeOp::PopCount, dst, a)])),
            (1, IMM_SEXTB) => Some(OpRes::new(
                "sext.b",
                self.mk_ext(dst, a, SZ1, PcodeOp::IntSExt),
            )),
            (1, IMM_SEXTH) => Some(OpRes::new(
                "sext.h",
                self.mk_ext(dst, a, SZ2, PcodeOp::IntSExt),
            )),
            (5, IMM_ORCB) => Some(OpRes::new("orc.b", self.emit_orcb(dst, a))),
            (5, IMM_REV8) => Some(OpRes::new("rev8", self.emit_rev8(dst, a))),
            _ => None,
        };
        if let Some(d) = u {
            return Some(self.fin_u(addr, f, xo, d.mnem, d.ops));
        }
        let sh = f.sh6;
        let bit = 1u64 << sh;
        let d = match (f.f3, f.f6) {
            (5, F6_RORI) => OpRes::new("rori", self.emit_ror_imm(dst, a, sh, SZ8)),
            (1, F6_BSETI) => OpRes::new(
                "bseti",
                vec![op_bin(PcodeOp::IntOr, dst, a, self.c(bit, SZ8))],
            ),
            (1, F6_BCLRI) => OpRes::new(
                "bclri",
                vec![op_bin(PcodeOp::IntAnd, dst, a, self.c(!bit, SZ8))],
            ),
            (1, F6_BINVI) => OpRes::new(
                "binvi",
                vec![op_bin(PcodeOp::IntXor, dst, a, self.c(bit, SZ8))],
            ),
            (5, F6_BCLRI) => {
                let mut ops = Vec::with_capacity(2);
                emit_ops! { self, ops;
                    self.u(0, SZ8) => IntRight(a, self.c(sh, SZ8));
                    dst => IntAnd(self.u(0, SZ8), self.c(1, SZ8));
                }
                OpRes::new("bexti", ops)
            }
            _ => return None,
        };
        Some(self.fin_sh(addr, f, xo, d.mnem, sh, d.ops))
    }

    fn dec_imm32(&self, addr: Address, f: RvFields, xo: bool) -> Option<DecodedInst> {
        let a = self.reg(f.rs1);
        let dst = self.x[f.rd];
        if f.f3 == 1 && f.f6 == F6_SLLIUW {
            let mut ops = Vec::with_capacity(3);
            emit_ops! { self, ops;
                self.u(0, SZ4) => sub0(a);
                self.u(1, SZ8) => IntZExt(self.u(0, SZ4));
                dst => IntLeft(self.u(1, SZ8), self.c(f.sh6, SZ8));
            }
            return Some(self.fin_sh(addr, f, xo, "slli.uw", f.sh6, ops));
        }
        if f.f3 == 5 && f.f7 == F7_ROT {
            let sh = f.rs2 as u64;
            return Some(self.fin_sh(addr, f, xo, "roriw", sh, self.emit_ror_imm(dst, a, sh, SZ4)));
        }
        let d = match (f.f3, f.imm12) {
            (1, IMM_CLZ) => OpRes::new("clzw", self.mk_wcnt(dst, a, PcodeOp::LzCount)),
            (1, IMM_CTZ) => OpRes::new("ctzw", self.emit_ctz(dst, a, true)),
            (1, IMM_CPOP) => OpRes::new("cpopw", self.mk_wcnt(dst, a, PcodeOp::PopCount)),
            _ => return None,
        };
        Some(self.fin_u(addr, f, xo, d.mnem, d.ops))
    }

    fn dec_misc(&self, addr: Address, f: RvFields, xo: bool) -> Option<DecodedInst> {
        if f.raw == WORD_PAUSE {
            return Some(self.finish(addr, INSN_LEN_32, xo, "pause", String::new(), Vec::new()));
        }
        if f.rd != 0 || f.f3 != F3_CBO {
            return None;
        }
        let m = match f.imm12 {
            IMM_CBO_INVAL => "cbo.inval",
            IMM_CBO_CLEAN => "cbo.clean",
            IMM_CBO_FLUSH => "cbo.flush",
            IMM_CBO_ZERO => "cbo.zero",
            _ => return None,
        };
        let mut ops = Vec::new();
        if f.imm12 == IMM_CBO_ZERO {
            let base = self.u(0, SZ8);
            let zero = self.c(0, SZ8);
            ops.push(op_bin(
                PcodeOp::IntAnd,
                base,
                self.reg(f.rs1),
                self.c(LINE_MASK, SZ8),
            ));
            for i in 0..LINE_DWORDS {
                let p = self.u(1 + i, SZ8);
                ops.push(op_bin(
                    PcodeOp::IntAdd,
                    p,
                    base,
                    self.c(i * u64::from(SZ8), SZ8),
                ));
                ops.push(op_store(self.const_sp, self.ram_sp, p, zero));
            }
        }
        let s = if xo {
            String::new()
        } else {
            format!("({})", REG_NAMES[f.rs1])
        };
        Some(self.finish(addr, INSN_LEN_32, xo, m, s, ops))
    }

    fn dec_zimop(&self, addr: Address, f: RvFields, xo: bool) -> Option<DecodedInst> {
        if f.f3 != F3_ZIMOP {
            return None;
        }
        let ops = if f.rd == 0 {
            Vec::new()
        } else {
            vec![op_copy(self.x[f.rd], self.c(0, SZ8))]
        };
        if (f.imm12 & ZIMOP_R_MASK) == ZIMOP_R_VAL {
            return Some(self.fin_u(addr, f, xo, "mop.r", ops));
        }
        if (f.f7 & ZIMOP_RR_MASK) == ZIMOP_RR_VAL {
            return Some(self.fin_r(addr, f, xo, OpRes::new("mop.rr", ops)));
        }
        None
    }

    fn dec_zfa(&self, addr: Address, f: RvFields, xo: bool) -> Option<DecodedInst> {
        let fr = self.f.as_ref()?;
        if f.rs2 == RS2_FLI && f.f3 == 0 && (f.f7 == F7_FLI_S || f.f7 == F7_FLI_D) {
            let s = f.f7 == F7_FLI_S;
            let bits = pick(
                s,
                NANBOX_HI | u64::from(FLI_F32_BITS[f.rs1]),
                FLI_F64_BITS[f.rs1],
            );
            let ops = vec![op_copy(fr[f.rd], self.c(bits, SZ8))];
            let t = fmt2(xo, FREG_NAMES[f.rd], FLI_NAMES[f.rs1]);
            return Some(self.finish(addr, INSN_LEN_32, xo, pick(s, "fli.s", "fli.d"), t, ops));
        }
        if matches!(f.f7, F7_FRND_S | F7_FRND_D)
            && matches!(f.rs2, RS2_FROUND | RS2_FROUNDNX)
            && matches!(f.f3, RM_RNE..=RM_RMM | RM_DYN)
        {
            let s = f.f7 == F7_FRND_S;
            let nx = f.rs2 == RS2_FROUNDNX;
            let m = pick(
                s,
                pick(nx, "froundnx.s", "fround.s"),
                pick(nx, "froundnx.d", "fround.d"),
            );
            let ops = self.emit_fround(fr[f.rd], fr[f.rs1], pick(s, FMT_S, FMT_D), f.f3);
            let t = fmt2(xo, FREG_NAMES[f.rd], FREG_NAMES[f.rs1]);
            return Some(self.finish(addr, INSN_LEN_32, xo, m, t, ops));
        }
        let sp = match (f.f7, f.f3) {
            (F7_FMM_S, F3_FMINM) => Some(FloatSpec::new("fminm.s", FMT_S, false)),
            (F7_FMM_S, F3_FMAXM) => Some(FloatSpec::new("fmaxm.s", FMT_S, true)),
            (F7_FMM_D, F3_FMINM) => Some(FloatSpec::new("fminm.d", FMT_D, false)),
            (F7_FMM_D, F3_FMAXM) => Some(FloatSpec::new("fmaxm.d", FMT_D, true)),
            _ => None,
        };
        if let Some(sp) = sp {
            let ops = self.emit_fminmaxm(fr[f.rd], fr[f.rs1], fr[f.rs2], sp);
            let t = fmt3(xo, FREG_NAMES[f.rd], FREG_NAMES[f.rs1], FREG_NAMES[f.rs2]);
            return Some(self.finish(addr, INSN_LEN_32, xo, sp.mnem, t, ops));
        }
        let cmp = match (f.f7, f.f3) {
            (F7_FCMPQ_S, F3_FLEQ) => FloatSpec::new("fleq.s", FMT_S, false),
            (F7_FCMPQ_S, F3_FLTQ) => FloatSpec::new("fltq.s", FMT_S, true),
            (F7_FCMPQ_D, F3_FLEQ) => FloatSpec::new("fleq.d", FMT_D, false),
            (F7_FCMPQ_D, F3_FLTQ) => FloatSpec::new("fltq.d", FMT_D, true),
            _ => return None,
        };
        let mut ops = Vec::with_capacity(4);
        if f.rd != 0 {
            let a = self.narrow(&mut ops, fr[f.rs1], cmp.fmt.size == SZ4, 0);
            let b = self.narrow(&mut ops, fr[f.rs2], cmp.fmt.size == SZ4, 1);
            let op = pick(cmp.flag, PcodeOp::FloatLess, PcodeOp::FloatLessEqual);
            ops.push(op_bin(op, self.u(2, SZ1), a, b));
            ops.push(op_un(PcodeOp::IntZExt, self.x[f.rd], self.u(2, SZ1)));
        }
        let t = fmt3(xo, REG_NAMES[f.rd], FREG_NAMES[f.rs1], FREG_NAMES[f.rs2]);
        Some(self.finish(addr, INSN_LEN_32, xo, cmp.mnem, t, ops))
    }

    fn narrow(&self, ops: &mut Vec<PcodeInst>, a: Varnode, word: bool, slot: u64) -> Varnode {
        if !word {
            return a;
        }
        let lo = self.u(slot, SZ4);
        ops.push(self.subpiece(lo, a, 0));
        lo
    }

    fn store_fp(
        &self,
        ops: &mut Vec<PcodeInst>,
        dst: Varnode,
        val: Varnode,
        fmt: FloatFmt,
        s: u64,
    ) {
        if fmt.size == SZ8 {
            ops.push(op_copy(dst, val));
        } else {
            emit_ops! { self, ops; self.u(s, SZ8) => IntZExt(val); dst => IntOr(self.u(s, SZ8), self.c(NANBOX_HI, SZ8)); }
        }
    }

    fn push_sign_nan(
        &self,
        ops: &mut Vec<PcodeInst>,
        orig: Varnode,
        mag: Varnode,
        dst: Varnode,
        fmt: FloatFmt,
        s: u64,
    ) {
        let sz = fmt.size;
        emit_ops! { self, ops;
            self.u(s, sz) => IntAnd(mag, self.c(!fmt.sign, sz)); self.u(s + 1, sz) => IntAnd(orig, self.c(fmt.sign, sz));
            self.u(s + 2, sz) => IntOr(self.u(s, sz), self.u(s + 1, sz)); self.u(s + 3, SZ1) => FloatNaN(orig);
        }
        self.push_sel(
            ops,
            self.u(s + 3, SZ1),
            self.c(fmt.qnan, sz),
            self.u(s + 2, sz),
            dst,
            s + 4,
        );
    }

    fn emit_fminmaxm(
        &self,
        dst: Varnode,
        s1: Varnode,
        s2: Varnode,
        sp: FloatSpec,
    ) -> Vec<PcodeInst> {
        let sz = sp.fmt.size;
        let mut ops = Vec::with_capacity(28);
        let a = self.narrow(&mut ops, s1, sz == SZ4, 0);
        let b = self.narrow(&mut ops, s2, sz == SZ4, 1);
        emit_ops! { self, ops;
            self.u(2, SZ1) => FloatNaN(a); self.u(3, SZ1) => FloatNaN(b);
            self.u(4, SZ1) => BoolOr(self.u(2, SZ1), self.u(3, SZ1)); self.u(5, SZ1) => FloatEqual(a, b);
        }
        let cmp_l = pick(sp.flag, b, a);
        let cmp_r = pick(sp.flag, a, b);
        ops.push(op_bin(PcodeOp::FloatLess, self.u(6, SZ1), cmp_l, cmp_r));
        let tie_op = pick(sp.flag, PcodeOp::IntAnd, PcodeOp::IntOr);
        ops.push(op_bin(tie_op, self.u(7, sz), a, b));
        self.push_sel(&mut ops, self.u(6, SZ1), a, b, self.u(8, sz), 11);
        self.push_sel(
            &mut ops,
            self.u(5, SZ1),
            self.u(7, sz),
            self.u(8, sz),
            self.u(9, sz),
            15,
        );
        let qn = self.c(sp.fmt.qnan, sz);
        self.push_sel(
            &mut ops,
            self.u(4, SZ1),
            qn,
            self.u(9, sz),
            self.u(10, sz),
            19,
        );
        self.store_fp(&mut ops, dst, self.u(10, sz), sp.fmt, 23);
        ops
    }

    fn emit_fround(&self, dst: Varnode, src: Varnode, fmt: FloatFmt, rm: u32) -> Vec<PcodeInst> {
        let sz = fmt.size;
        let mut ops = Vec::with_capacity(20);
        let a = self.narrow(&mut ops, src, sz == SZ4, 0);
        let res = self.u(1, sz);
        match rm {
            RM_RNE | RM_DYN => ops.push(op_un(PcodeOp::FloatRound, res, a)),
            RM_RDN => ops.push(op_un(PcodeOp::FloatFloor, res, a)),
            RM_RUP => ops.push(op_un(PcodeOp::FloatCeil, res, a)),
            RM_RTZ => {
                emit_ops! { self, ops; self.u(2, sz) => FloatAbs(a); self.u(3, sz) => FloatFloor(self.u(2, sz)); }
                self.push_sign_nan(&mut ops, a, self.u(3, sz), res, fmt, 4);
            }
            _ => {
                emit_ops! { self, ops;
                    self.u(2, sz) => FloatAbs(a);
                    self.u(3, sz) => FloatFloor(self.u(2, sz));
                    self.u(4, sz) => FloatSub(self.u(2, sz), self.u(3, sz));
                    self.u(5, sz) => FloatAdd(self.u(3, sz), self.c(fmt.one, sz));
                    self.u(6, SZ1) => FloatLessEqual(self.c(fmt.half, sz), self.u(4, sz));
                }
                self.push_sel(
                    &mut ops,
                    self.u(6, SZ1),
                    self.u(5, sz),
                    self.u(3, sz),
                    self.u(7, sz),
                    8,
                );
                self.push_sign_nan(&mut ops, a, self.u(7, sz), res, fmt, 12);
            }
        }
        self.store_fp(&mut ops, dst, res, fmt, 20);
        ops
    }

    fn emit_shadd(
        &self,
        dst: Varnode,
        a: Varnode,
        b: Varnode,
        sh: u64,
        uw: bool,
    ) -> Vec<PcodeInst> {
        let mut ops = Vec::with_capacity(4);
        let mut lhs = a;
        if uw {
            let lo = self.narrow(&mut ops, a, true, 0);
            lhs = self.u(1, SZ8);
            ops.push(op_un(PcodeOp::IntZExt, lhs, lo));
        }
        if sh != 0 {
            let sc = self.u(2, SZ8);
            ops.push(op_bin(PcodeOp::IntLeft, sc, lhs, self.c(sh, SZ8)));
            lhs = sc;
        }
        ops.push(op_bin(PcodeOp::IntAdd, dst, lhs, b));
        ops
    }

    fn emit_ctz(&self, dst: Varnode, a: Varnode, word: bool) -> Vec<PcodeInst> {
        let sz = pick(word, SZ4, SZ8);
        let mut ops = Vec::with_capacity(6);
        let val = self.narrow(&mut ops, a, word, 0);
        let out = pick(word, self.u(4, SZ4), dst);
        emit_ops! { self, ops;
            self.u(1, sz) => IntNegate(val); self.u(2, sz) => IntSub(val, self.c(1, sz));
            self.u(3, sz) => IntAnd(self.u(1, sz), self.u(2, sz)); out => PopCount(self.u(3, sz));
        }
        if word {
            ops.push(op_un(PcodeOp::IntZExt, dst, out));
        }
        ops
    }

    fn emit_minmax(
        &self,
        dst: Varnode,
        a: Varnode,
        b: Varnode,
        cmp: PcodeOp,
        max: bool,
    ) -> Vec<PcodeInst> {
        let mut ops = Vec::with_capacity(6);
        ops.push(op_bin(
            cmp,
            self.u(0, SZ1),
            pick(max, b, a),
            pick(max, a, b),
        ));
        self.push_sel(&mut ops, self.u(0, SZ1), a, b, dst, 1);
        ops
    }

    fn emit_rot_reg(
        &self,
        dst: Varnode,
        a: Varnode,
        b: Varnode,
        right: bool,
        sz: u32,
    ) -> Vec<PcodeInst> {
        let word = sz == SZ4;
        let mut ops = Vec::with_capacity(9);
        let val = self.narrow(&mut ops, a, word, 0);
        let mask = pick(word, WMASK, DMASK);
        let bits = pick(word, WBITS, DBITS);
        let comb = pick(word, self.u(6, SZ4), dst);
        let op_a = pick(right, PcodeOp::IntRight, PcodeOp::IntLeft);
        let op_b = pick(right, PcodeOp::IntLeft, PcodeOp::IntRight);
        emit_ops! { self, ops;
            self.u(1, SZ8) => IntAnd(b, self.c(mask, SZ8)); self.u(2, SZ8) => IntSub(self.c(bits, SZ8), self.u(1, SZ8));
            self.u(3, SZ8) => IntAnd(self.u(2, SZ8), self.c(mask, SZ8));
        }
        ops.push(op_bin(op_a, self.u(4, sz), val, self.u(1, SZ8)));
        ops.push(op_bin(op_b, self.u(5, sz), val, self.u(3, SZ8)));
        ops.push(op_bin(PcodeOp::IntOr, comb, self.u(4, sz), self.u(5, sz)));
        if word {
            ops.push(op_un(PcodeOp::IntSExt, dst, comb));
        }
        ops
    }

    fn emit_ror_imm(&self, dst: Varnode, a: Varnode, sh: u64, sz: u32) -> Vec<PcodeInst> {
        let word = sz == SZ4;
        let mut ops = Vec::with_capacity(5);
        let val = self.narrow(&mut ops, a, word, 0);
        if sh == 0 {
            ops.push(pick(
                word,
                op_un(PcodeOp::IntSExt, dst, val),
                op_copy(dst, val),
            ));
            return ops;
        }
        let comb = pick(word, self.u(3, SZ4), dst);
        emit_ops! { self, ops;
            self.u(1, sz) => IntRight(val, self.c(sh, SZ8)); self.u(2, sz) => IntLeft(val, self.c(pick(word, WBITS, DBITS) - sh, SZ8));
            comb => IntOr(self.u(1, sz), self.u(2, sz));
        }
        if word {
            ops.push(op_un(PcodeOp::IntSExt, dst, comb));
        }
        ops
    }

    fn emit_bit_reg(
        &self,
        dst: Varnode,
        a: Varnode,
        b: Varnode,
        comb: PcodeOp,
        inv: bool,
    ) -> Vec<PcodeInst> {
        let mut ops = Vec::with_capacity(4);
        emit_ops! { self, ops;
            self.u(0, SZ8) => IntAnd(b, self.c(DMASK, SZ8)); self.u(1, SZ8) => IntLeft(self.c(1, SZ8), self.u(0, SZ8));
        }
        let mut rhs = self.u(1, SZ8);
        if inv {
            rhs = self.u(2, SZ8);
            ops.push(op_un(PcodeOp::IntNegate, rhs, self.u(1, SZ8)));
        }
        ops.push(op_bin(comb, dst, a, rhs));
        ops
    }

    fn emit_czero(&self, dst: Varnode, a: Varnode, b: Varnode, cmp: PcodeOp) -> Vec<PcodeInst> {
        let mut ops = Vec::with_capacity(4);
        ops.push(op_bin(cmp, self.u(0, SZ1), b, self.c(0, SZ8)));
        emit_ops! { self, ops;
            self.u(1, SZ8) => IntZExt(self.u(0, SZ1)); self.u(2, SZ8) => Int2Comp(self.u(1, SZ8));
            dst => IntAnd(a, self.u(2, SZ8));
        }
        ops
    }

    fn emit_orcb(&self, dst: Varnode, a: Varnode) -> Vec<PcodeInst> {
        let mut ops = Vec::with_capacity(6);
        let lo7 = self.c(ORCB_LO7, SZ8);
        emit_ops! { self, ops;
            self.u(0, SZ8) => IntAnd(a, lo7); self.u(1, SZ8) => IntAdd(self.u(0, SZ8), lo7);
            self.u(2, SZ8) => IntOr(self.u(1, SZ8), a); self.u(3, SZ8) => IntAnd(self.u(2, SZ8), self.c(ORCB_HI1, SZ8));
            self.u(4, SZ8) => IntRight(self.u(3, SZ8), self.c(ORCB_SH, SZ8)); dst => IntMult(self.u(4, SZ8), self.c(ORCB_MUL, SZ8));
        }
        ops
    }

    fn emit_rev8(&self, dst: Varnode, a: Varnode) -> Vec<PcodeInst> {
        let mut ops = Vec::with_capacity(13);
        let mut cur = a;
        let stages = [REV_BMASK, REV_HMASK];
        let shifts = [REV_BSH, REV_HSH];
        for idx in 0..stages.len() {
            let mask = stages[idx];
            let sh = shifts[idx];
            let s = (idx as u64) * 5;
            let m = self.c(mask, SZ8);
            emit_ops! { self, ops;
                self.u(s, SZ8) => IntAnd(cur, m); self.u(s + 1, SZ8) => IntLeft(self.u(s, SZ8), self.c(sh, SZ8));
                self.u(s + 2, SZ8) => IntRight(cur, self.c(sh, SZ8)); self.u(s + 3, SZ8) => IntAnd(self.u(s + 2, SZ8), m);
                self.u(s + 4, SZ8) => IntOr(self.u(s + 1, SZ8), self.u(s + 3, SZ8));
            }
            cur = self.u(s + 4, SZ8);
        }
        emit_ops! { self, ops;
            self.u(10, SZ8) => IntLeft(cur, self.c(REV_WSH, SZ8)); self.u(11, SZ8) => IntRight(cur, self.c(REV_WSH, SZ8));
            dst => IntOr(self.u(10, SZ8), self.u(11, SZ8));
        }
        ops
    }

    fn push_sel(
        &self,
        ops: &mut Vec<PcodeInst>,
        cond: Varnode,
        t: Varnode,
        f: Varnode,
        dst: Varnode,
        s: u64,
    ) {
        let sz = dst.size;
        emit_ops! { self, ops;
            self.u(s, sz) => IntZExt(cond); self.u(s + 1, sz) => Int2Comp(self.u(s, sz));
            self.u(s + 2, sz) => IntXor(t, f); self.u(s + 3, sz) => IntAnd(self.u(s + 2, sz), self.u(s + 1, sz));
            dst => IntXor(f, self.u(s + 3, sz));
        }
    }
}

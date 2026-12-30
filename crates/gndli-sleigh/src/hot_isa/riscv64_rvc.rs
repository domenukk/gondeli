//! Compressed 16-bit RISC-V (`RVC`) fast pre-decoders split from `riscv64.rs`.

use gndli_core::{Address, Varnode};

use crate::hot_isa::{const_vn, op_bin, op_cbranch, op_copy, op_ctrl, op_un, ram_vn};
use crate::isa::IsaInfo;
use crate::model::{DecodedInst, PcodeInst, PcodeOp};

use super::riscv64::{REG_NAMES, Riscv64HotTable, fmt_shex};

impl Riscv64HotTable {
    /// Decodes compressed 16-bit RVA23 instructions (`Zcb`, `Zcmop`, and `Zihintntl` `c.ntl.*`).
    pub(super) fn decode_rva23_16(
        &self,
        addr: Address,
        h: u16,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        const ZCMOP_MASK: u16 = 0xf8ff;
        const ZCMOP_VAL: u16 = 0x6081;
        const ZCB_Q0_F3: u16 = 4;
        const ZCB_Q1_F3: u16 = 4;
        const ZCB_SUB_LBU: u16 = 0;
        const ZCB_SUB_LH: u16 = 1;
        const ZCB_SUB_SB: u16 = 2;
        const ZCB_SUB_SH: u16 = 3;
        const ZCB_F2_MUL: u16 = 2;
        const ZCB_F2_UNARY: u16 = 3;
        const CNTL_P1: u16 = 0x900a;
        const CNTL_PALL: u16 = 0x900e;
        const CNTL_S1: u16 = 0x9012;
        const CNTL_ALL: u16 = 0x9016;
        const BYTE_SZ: u32 = 1;
        const HALF_SZ: u32 = 2;
        const WORD_SZ: u32 = 4;
        const INSN_LEN: u8 = 2;

        if (h & ZCMOP_MASK) == ZCMOP_VAL {
            return Some(self.finish(
                addr,
                INSN_LEN,
                exec_only,
                "c.mop",
                String::new(),
                Vec::new(),
            ));
        }
        let ntl_mnem = match h {
            CNTL_P1 => Some("c.ntl.p1"),
            CNTL_PALL => Some("c.ntl.pall"),
            CNTL_S1 => Some("c.ntl.s1"),
            CNTL_ALL => Some("c.ntl.all"),
            _ => None,
        };
        if let Some(mnem) = ntl_mnem {
            return Some(self.finish(addr, INSN_LEN, exec_only, mnem, String::new(), Vec::new()));
        }
        let q = h & 3;
        let f3 = (h >> 13) & 7;
        let rp = (((h >> 2) & 7) + 8) as usize;
        let rs1p = (((h >> 7) & 7) + 8) as usize;
        let txt = |f: &dyn Fn() -> String| if exec_only { String::new() } else { f() };

        if q == 0 && f3 == ZCB_Q0_F3 {
            let sub = (h >> 10) & 7;
            let bit5 = (h >> 5) & 1;
            let bit6 = (h >> 6) & 1;
            return match sub {
                ZCB_SUB_LBU => {
                    let imm = (bit5 << 1) | bit6;
                    let ops = self.emit_load(rp, rs1p, i64::from(imm), BYTE_SZ, false);
                    Some(self.finish(
                        addr,
                        INSN_LEN,
                        exec_only,
                        "c.lbu",
                        txt(&|| format!("{},{imm:#x}({})", REG_NAMES[rp], REG_NAMES[rs1p])),
                        ops,
                    ))
                }
                ZCB_SUB_LH => {
                    let imm = bit5 << 1;
                    let signed = bit6 != 0;
                    let mnem = if signed { "c.lh" } else { "c.lhu" };
                    let ops = self.emit_load(rp, rs1p, i64::from(imm), HALF_SZ, signed);
                    Some(self.finish(
                        addr,
                        INSN_LEN,
                        exec_only,
                        mnem,
                        txt(&|| format!("{},{imm:#x}({})", REG_NAMES[rp], REG_NAMES[rs1p])),
                        ops,
                    ))
                }
                ZCB_SUB_SB => {
                    let imm = (bit5 << 1) | bit6;
                    let ops = self.emit_store(rp, rs1p, i64::from(imm), BYTE_SZ);
                    Some(self.finish(
                        addr,
                        INSN_LEN,
                        exec_only,
                        "c.sb",
                        txt(&|| format!("{},{imm:#x}({})", REG_NAMES[rp], REG_NAMES[rs1p])),
                        ops,
                    ))
                }
                ZCB_SUB_SH if bit6 == 0 => {
                    let imm = bit5 << 1;
                    let ops = self.emit_store(rp, rs1p, i64::from(imm), HALF_SZ);
                    Some(self.finish(
                        addr,
                        INSN_LEN,
                        exec_only,
                        "c.sh",
                        txt(&|| format!("{},{imm:#x}({})", REG_NAMES[rp], REG_NAMES[rs1p])),
                        ops,
                    ))
                }
                _ => None,
            };
        }
        if q == 1 && f3 == ZCB_Q1_F3 && ((h >> 10) & 7) == 7 {
            let f2 = (h >> 5) & 3;
            if f2 == ZCB_F2_MUL {
                let ops = vec![op_bin(
                    PcodeOp::IntMult,
                    self.x[rs1p],
                    self.x[rs1p],
                    self.x[rp],
                )];
                return Some(self.finish(
                    addr,
                    INSN_LEN,
                    exec_only,
                    "c.mul",
                    txt(&|| format!("{},{}", REG_NAMES[rs1p], REG_NAMES[rp])),
                    ops,
                ));
            }
            if f2 == ZCB_F2_UNARY {
                struct ZcbUnary {
                    mnem: &'static str,
                    ops: Vec<PcodeInst>,
                }
                let dst = self.x[rs1p];
                let unary = match (h >> 2) & 7 {
                    0 => {
                        let lo = self.u(0, BYTE_SZ);
                        ZcbUnary {
                            mnem: "c.zext.b",
                            ops: vec![self.subpiece(lo, dst, 0), op_un(PcodeOp::IntZExt, dst, lo)],
                        }
                    }
                    1 => {
                        let lo = self.u(0, BYTE_SZ);
                        ZcbUnary {
                            mnem: "c.sext.b",
                            ops: vec![self.subpiece(lo, dst, 0), op_un(PcodeOp::IntSExt, dst, lo)],
                        }
                    }
                    2 => {
                        let lo = self.u(0, HALF_SZ);
                        ZcbUnary {
                            mnem: "c.zext.h",
                            ops: vec![self.subpiece(lo, dst, 0), op_un(PcodeOp::IntZExt, dst, lo)],
                        }
                    }
                    3 => {
                        let lo = self.u(0, HALF_SZ);
                        ZcbUnary {
                            mnem: "c.sext.h",
                            ops: vec![self.subpiece(lo, dst, 0), op_un(PcodeOp::IntSExt, dst, lo)],
                        }
                    }
                    4 => {
                        let lo = self.u(0, WORD_SZ);
                        ZcbUnary {
                            mnem: "c.zext.w",
                            ops: vec![self.subpiece(lo, dst, 0), op_un(PcodeOp::IntZExt, dst, lo)],
                        }
                    }
                    5 => ZcbUnary {
                        mnem: "c.not",
                        ops: vec![op_un(PcodeOp::IntNegate, dst, dst)],
                    },
                    _ => return None,
                };
                return Some(self.finish(
                    addr,
                    INSN_LEN,
                    exec_only,
                    unary.mnem,
                    txt(&|| REG_NAMES[rs1p].to_string()),
                    unary.ops,
                ));
            }
        }
        None
    }

    pub(super) fn decode_rvc(&self, addr: Address, h: u16, exec_only: bool) -> Option<DecodedInst> {
        if h == 0x0001 {
            return Some(self.finish(addr, 2, exec_only, "c.nop", String::new(), Vec::new()));
        }
        if h == 0x8082 {
            let ea = self.u(0, 8);
            let ops = vec![
                op_bin(PcodeOp::IntAnd, ea, self.x[1], self.c(!1u64, 8)),
                op_ctrl(PcodeOp::Return, ea),
            ];
            return Some(self.finish(addr, 2, exec_only, "ret", String::new(), ops));
        }
        let q = h & 3;
        let f3 = (h >> 13) & 7;
        let rd_rs1 = ((h >> 7) & 0x1f) as usize;
        let rs2 = ((h >> 2) & 0x1f) as usize;
        let rp = (((h >> 2) & 7) + 8) as usize;
        let rs1p = (((h >> 7) & 7) + 8) as usize;
        let txt = |f: &dyn Fn() -> String| if exec_only { String::new() } else { f() };

        match (q, f3) {
            // c.addi4spn rd', sp, nzuimm
            (0, 0) => {
                let imm = (((h >> 7) & 0xf) << 6)
                    | (((h >> 11) & 3) << 4)
                    | (((h >> 5) & 1) << 3)
                    | (((h >> 6) & 1) << 2);
                if imm == 0 {
                    return None;
                }
                let ops = vec![op_bin(
                    PcodeOp::IntAdd,
                    self.x[rp],
                    self.x[2],
                    self.c(u64::from(imm), 8),
                )];
                Some(self.finish(
                    addr,
                    2,
                    exec_only,
                    "c.addi4spn",
                    txt(&|| format!("{},sp,{imm:#x}", REG_NAMES[rp])),
                    ops,
                ))
            }
            // c.lw / c.ld
            (0, 2) => {
                let imm = (((h >> 5) & 1) << 6) | (((h >> 10) & 7) << 3) | (((h >> 6) & 1) << 2);
                let ops = self.emit_load(rp, rs1p, i64::from(imm), 4, true);
                Some(self.finish(
                    addr,
                    2,
                    exec_only,
                    "c.lw",
                    txt(&|| format!("{},{imm:#x}({})", REG_NAMES[rp], REG_NAMES[rs1p])),
                    ops,
                ))
            }
            (0, 3) => {
                let imm = (((h >> 5) & 3) << 6) | (((h >> 10) & 7) << 3);
                let ops = self.emit_load(rp, rs1p, i64::from(imm), 8, false);
                Some(self.finish(
                    addr,
                    2,
                    exec_only,
                    "c.ld",
                    txt(&|| format!("{},{imm:#x}({})", REG_NAMES[rp], REG_NAMES[rs1p])),
                    ops,
                ))
            }
            // c.sw / c.sd
            (0, 6) => {
                let imm = (((h >> 5) & 1) << 6) | (((h >> 10) & 7) << 3) | (((h >> 6) & 1) << 2);
                let ops = self.emit_store(rp, rs1p, i64::from(imm), 4);
                Some(self.finish(
                    addr,
                    2,
                    exec_only,
                    "c.sw",
                    txt(&|| format!("{},{imm:#x}({})", REG_NAMES[rp], REG_NAMES[rs1p])),
                    ops,
                ))
            }
            (0, 7) => {
                let imm = (((h >> 5) & 3) << 6) | (((h >> 10) & 7) << 3);
                let ops = self.emit_store(rp, rs1p, i64::from(imm), 8);
                Some(self.finish(
                    addr,
                    2,
                    exec_only,
                    "c.sd",
                    txt(&|| format!("{},{imm:#x}({})", REG_NAMES[rp], REG_NAMES[rs1p])),
                    ops,
                ))
            }
            // c.addi
            (1, 0) if rd_rs1 != 0 => {
                let imm = c_simm6(h);
                let ops = vec![op_bin(
                    PcodeOp::IntAdd,
                    self.x[rd_rs1],
                    self.x[rd_rs1],
                    self.c(imm as u64, 8),
                )];
                Some(self.finish(
                    addr,
                    2,
                    exec_only,
                    "c.addi",
                    txt(&|| format!("{},{}", REG_NAMES[rd_rs1], fmt_shex(imm))),
                    ops,
                ))
            }
            // c.addiw
            (1, 1) if rd_rs1 != 0 => {
                let imm = c_simm6(h);
                let t0 = self.u(0, 8);
                let t1 = self.u(1, 4);
                let ops = vec![
                    op_bin(PcodeOp::IntAdd, t0, self.x[rd_rs1], self.c(imm as u64, 8)),
                    self.subpiece(t1, t0, 0),
                    op_un(PcodeOp::IntSExt, self.x[rd_rs1], t1),
                ];
                Some(self.finish(
                    addr,
                    2,
                    exec_only,
                    "c.addiw",
                    txt(&|| format!("{},{}", REG_NAMES[rd_rs1], fmt_shex(imm))),
                    ops,
                ))
            }
            // c.li
            (1, 2) if rd_rs1 != 0 => {
                let imm = c_simm6(h);
                let ops = vec![op_copy(self.x[rd_rs1], self.c(imm as u64, 8))];
                Some(self.finish(
                    addr,
                    2,
                    exec_only,
                    "c.li",
                    txt(&|| format!("{},{}", REG_NAMES[rd_rs1], fmt_shex(imm))),
                    ops,
                ))
            }
            // c.addi16sp / c.lui
            (1, 3) => {
                let u6 = u64::from((((h >> 12) & 1) << 5) | ((h >> 2) & 0x1f));
                if u6 == 0 || rd_rs1 == 0 {
                    return None;
                }
                if rd_rs1 == 2 {
                    let s9 = if ((h >> 12) & 1) != 0 { -512i64 } else { 0 };
                    let imm = s9
                        | i64::from(((h >> 3) & 3) << 7)
                        | i64::from(((h >> 5) & 1) << 6)
                        | i64::from(((h >> 2) & 1) << 5)
                        | i64::from(((h >> 6) & 1) << 4);
                    let ops = vec![op_bin(
                        PcodeOp::IntAdd,
                        self.x[2],
                        self.x[2],
                        self.c(imm as u64, 8),
                    )];
                    Some(self.finish(
                        addr,
                        2,
                        exec_only,
                        "c.addi16sp",
                        txt(&|| format!("sp,{}", fmt_shex(imm))),
                        ops,
                    ))
                } else {
                    let val = c_simm6(h) << 12;
                    let ops = vec![op_copy(self.x[rd_rs1], self.c(val as u64, 8))];
                    Some(self.finish(
                        addr,
                        2,
                        exec_only,
                        "c.lui",
                        txt(&|| format!("{},{u6:#x}", REG_NAMES[rd_rs1])),
                        ops,
                    ))
                }
            }
            // c.srli / c.srai / c.andi / c.sub / c.xor / c.or / c.and / c.subw / c.addw
            (1, 4) => {
                let sub = (h >> 10) & 3;
                match sub {
                    0 | 1 => {
                        let sh = u64::from((((h >> 12) & 1) << 5) | ((h >> 2) & 0x1f));
                        if sh == 0 {
                            return None;
                        }
                        let (mnem, op) = if sub == 0 {
                            ("c.srli", PcodeOp::IntRight)
                        } else {
                            ("c.srai", PcodeOp::IntSRight)
                        };
                        let ops = vec![op_bin(op, self.x[rs1p], self.x[rs1p], self.c(sh, 8))];
                        Some(self.finish(
                            addr,
                            2,
                            exec_only,
                            mnem,
                            txt(&|| format!("{},{sh:#x}", REG_NAMES[rs1p])),
                            ops,
                        ))
                    }
                    2 => {
                        let imm = c_simm6(h);
                        let ops = vec![op_bin(
                            PcodeOp::IntAnd,
                            self.x[rs1p],
                            self.x[rs1p],
                            self.c(imm as u64, 8),
                        )];
                        Some(self.finish(
                            addr,
                            2,
                            exec_only,
                            "c.andi",
                            txt(&|| format!("{},{}", REG_NAMES[rs1p], fmt_shex(imm))),
                            ops,
                        ))
                    }
                    3 => {
                        let b12 = (h >> 12) & 1;
                        let f2 = (h >> 5) & 3;
                        match (b12, f2) {
                            (0, 0..=3) => {
                                let (mnem, op) = match f2 {
                                    0 => ("c.sub", PcodeOp::IntSub),
                                    1 => ("c.xor", PcodeOp::IntXor),
                                    2 => ("c.or", PcodeOp::IntOr),
                                    _ => ("c.and", PcodeOp::IntAnd),
                                };
                                let ops = vec![op_bin(op, self.x[rs1p], self.x[rs1p], self.x[rp])];
                                Some(self.finish(
                                    addr,
                                    2,
                                    exec_only,
                                    mnem,
                                    txt(&|| format!("{},{}", REG_NAMES[rs1p], REG_NAMES[rp])),
                                    ops,
                                ))
                            }
                            (1, 0) | (1, 1) => {
                                let (mnem, op) = if f2 == 0 {
                                    ("c.subw", PcodeOp::IntSub)
                                } else {
                                    ("c.addw", PcodeOp::IntAdd)
                                };
                                let a = self.u(0, 4);
                                let b = self.u(1, 4);
                                let r = self.u(2, 4);
                                let ops = vec![
                                    self.subpiece(a, self.x[rs1p], 0),
                                    self.subpiece(b, self.x[rp], 0),
                                    op_bin(op, r, a, b),
                                    op_un(PcodeOp::IntSExt, self.x[rs1p], r),
                                ];
                                Some(self.finish(
                                    addr,
                                    2,
                                    exec_only,
                                    mnem,
                                    txt(&|| format!("{},{}", REG_NAMES[rs1p], REG_NAMES[rp])),
                                    ops,
                                ))
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                }
            }
            // c.j
            (1, 5) => {
                let s11 = if ((h >> 12) & 1) != 0 { -2048i64 } else { 0 };
                let off = s11
                    | i64::from(((h >> 8) & 1) << 10)
                    | i64::from(((h >> 9) & 3) << 8)
                    | i64::from(((h >> 6) & 1) << 7)
                    | i64::from(((h >> 7) & 1) << 6)
                    | i64::from(((h >> 2) & 1) << 5)
                    | i64::from(((h >> 11) & 1) << 4)
                    | i64::from(((h >> 3) & 7) << 1);
                let target = addr.offset.wrapping_add(off as u64);
                let ops = vec![op_ctrl(PcodeOp::Branch, ram_vn(self.ram_sp, target, 8))];
                Some(self.finish(
                    addr,
                    2,
                    exec_only,
                    "c.j",
                    txt(&|| fmt_shex(target as i64)),
                    ops,
                ))
            }
            // c.beqz / c.bnez
            (1, 6) | (1, 7) => {
                let s8 = if ((h >> 12) & 1) != 0 { -256i64 } else { 0 };
                let off = s8
                    | i64::from(((h >> 5) & 3) << 6)
                    | i64::from(((h >> 2) & 1) << 5)
                    | i64::from(((h >> 10) & 3) << 3)
                    | i64::from(((h >> 3) & 3) << 1);
                let target = addr.offset.wrapping_add(off as u64);
                let cond = self.u(0, 1);
                let (mnem, op) = if f3 == 6 {
                    ("c.beqz", PcodeOp::IntEqual)
                } else {
                    ("c.bnez", PcodeOp::IntNotEqual)
                };
                let ops = vec![
                    op_bin(op, cond, self.x[rs1p], self.c(0, 8)),
                    op_cbranch(ram_vn(self.ram_sp, target, 8), cond),
                ];
                Some(self.finish(
                    addr,
                    2,
                    exec_only,
                    mnem,
                    txt(&|| format!("{},{}", REG_NAMES[rs1p], fmt_shex(target as i64))),
                    ops,
                ))
            }
            // c.slli
            (2, 0) if rd_rs1 != 0 => {
                let sh = u64::from((((h >> 12) & 1) << 5) | ((h >> 2) & 0x1f));
                if sh == 0 {
                    return None;
                }
                let ops = vec![op_bin(
                    PcodeOp::IntLeft,
                    self.x[rd_rs1],
                    self.x[rd_rs1],
                    self.c(sh, 8),
                )];
                Some(self.finish(
                    addr,
                    2,
                    exec_only,
                    "c.slli",
                    txt(&|| format!("{},{sh:#x}", REG_NAMES[rd_rs1])),
                    ops,
                ))
            }
            // c.lwsp / c.ldsp
            (2, 2) if rd_rs1 != 0 => {
                let imm = (((h >> 2) & 3) << 6) | (((h >> 12) & 1) << 5) | (((h >> 4) & 7) << 2);
                let ops = self.emit_load(rd_rs1, 2, i64::from(imm), 4, true);
                Some(self.finish(
                    addr,
                    2,
                    exec_only,
                    "c.lwsp",
                    txt(&|| format!("{},{imm:#x}(sp)", REG_NAMES[rd_rs1])),
                    ops,
                ))
            }
            (2, 3) if rd_rs1 != 0 => {
                let imm = (((h >> 2) & 7) << 6) | (((h >> 12) & 1) << 5) | (((h >> 5) & 3) << 3);
                let ops = self.emit_load(rd_rs1, 2, i64::from(imm), 8, false);
                Some(self.finish(
                    addr,
                    2,
                    exec_only,
                    "c.ldsp",
                    txt(&|| format!("{},{imm:#x}(sp)", REG_NAMES[rd_rs1])),
                    ops,
                ))
            }
            // c.jr / c.mv / c.jalr / c.add
            (2, 4) => {
                let b12 = (h >> 12) & 1;
                if rd_rs1 == 0 {
                    return None;
                }
                match (b12, rs2) {
                    (0, 0) => {
                        let ea = self.u(0, 8);
                        let ops = vec![
                            op_bin(PcodeOp::IntAnd, ea, self.x[rd_rs1], self.c(!1u64, 8)),
                            op_ctrl(PcodeOp::BranchInd, ea),
                        ];
                        Some(self.finish(
                            addr,
                            2,
                            exec_only,
                            "c.jr",
                            txt(&|| REG_NAMES[rd_rs1].to_string()),
                            ops,
                        ))
                    }
                    (0, _) => {
                        let ops = vec![op_copy(self.x[rd_rs1], self.x[rs2])];
                        Some(self.finish(
                            addr,
                            2,
                            exec_only,
                            "c.mv",
                            txt(&|| format!("{},{}", REG_NAMES[rd_rs1], REG_NAMES[rs2])),
                            ops,
                        ))
                    }
                    (1, 0) => {
                        let ea = self.u(0, 8);
                        let ops = vec![
                            op_bin(PcodeOp::IntAnd, ea, self.x[rd_rs1], self.c(!1u64, 8)),
                            op_copy(self.x[1], self.c(addr.offset.wrapping_add(2), 8)),
                            op_ctrl(PcodeOp::CallInd, ea),
                        ];
                        Some(self.finish(
                            addr,
                            2,
                            exec_only,
                            "c.jalr",
                            txt(&|| REG_NAMES[rd_rs1].to_string()),
                            ops,
                        ))
                    }
                    (1, _) => {
                        let ops = vec![op_bin(
                            PcodeOp::IntAdd,
                            self.x[rd_rs1],
                            self.x[rd_rs1],
                            self.x[rs2],
                        )];
                        Some(self.finish(
                            addr,
                            2,
                            exec_only,
                            "c.add",
                            txt(&|| format!("{},{}", REG_NAMES[rd_rs1], REG_NAMES[rs2])),
                            ops,
                        ))
                    }
                    _ => None,
                }
            }
            // c.swsp / c.sdsp
            (2, 6) => {
                let imm = (((h >> 7) & 3) << 6) | (((h >> 9) & 0xf) << 2);
                let ops = self.emit_store(rs2, 2, i64::from(imm), 4);
                Some(self.finish(
                    addr,
                    2,
                    exec_only,
                    "c.swsp",
                    txt(&|| format!("{},{imm:#x}(sp)", REG_NAMES[rs2])),
                    ops,
                ))
            }
            (2, 7) => {
                let imm = (((h >> 7) & 7) << 6) | (((h >> 10) & 7) << 3);
                let ops = self.emit_store(rs2, 2, i64::from(imm), 8);
                Some(self.finish(
                    addr,
                    2,
                    exec_only,
                    "c.sdsp",
                    txt(&|| format!("{},{imm:#x}(sp)", REG_NAMES[rs2])),
                    ops,
                ))
            }
            _ => None,
        }
    }
}

/// Patches upstream Ghidra `riscv.rvc.sinc` bugs on 16-bit `ret` (`0x8082`), `c.jr`, and
/// `c.jalr`: masks the indirect target with `& !1` per the RISC-V spec, and saves `c.jalr`'s
/// target register into a temporary before writing `ra = inst_next` so `c.jalr ra` (`0x9082`)
/// jumps to the previous `ra` instead of `pc + 2`.
pub(crate) fn patch_rvc_indirect_branch(
    ops: &mut Vec<PcodeInst>,
    info: &IsaInfo,
    slice: &[u8],
    len: u8,
) {
    if len == 4 {
        super::riscv64_fp::patch_rv32_fmv_x_w(ops, info, slice, len);
        return;
    }
    if len != 2 || slice.len() < 2 {
        return;
    }
    let h = u16::from_le_bytes([slice[0], slice[1]]);
    let rd_rs1 = (h >> 7) & 0x1f;
    if rd_rs1 == 0 {
        return;
    }
    let xlen = (info.addr_bits / 8).clamp(4, 8);
    let mask = if xlen == 8 { !1u64 } else { u64::from(!1u32) };
    let ea = Varnode {
        space: info.unique_space,
        offset: info.unique_base,
        size: xlen,
    };
    if (h & 0xf07f) == 0x8002
        && ops.len() == 1
        && matches!(ops[0].op, PcodeOp::Return | PcodeOp::BranchInd)
        && let Some(&target) = ops[0].inputs.first()
        && target.size == xlen
    {
        let ctrl_op = ops[0].op;
        ops.clear();
        ops.push(op_bin(
            PcodeOp::IntAnd,
            ea,
            target,
            const_vn(info.const_space, mask, xlen),
        ));
        ops.push(op_ctrl(ctrl_op, ea));
    } else if (h & 0xf07f) == 0x9002
        && ops.len() == 2
        && ops[0].op == PcodeOp::Copy
        && ops[1].op == PcodeOp::CallInd
        && let Some(&target) = ops[1].inputs.first()
        && target.size == xlen
    {
        let save_ra = ops[0].clone();
        ops.clear();
        ops.push(op_bin(
            PcodeOp::IntAnd,
            ea,
            target,
            const_vn(info.const_space, mask, xlen),
        ));
        ops.push(save_ra);
        ops.push(op_ctrl(PcodeOp::CallInd, ea));
    }
}

#[inline]
const fn c_simm6(h: u16) -> i64 {
    let s = if ((h >> 12) & 1) != 0 { -32i64 } else { 0 };
    s | (((h >> 2) & 0x1f) as i64)
}

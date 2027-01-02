//! Compressed 16-bit RISC-V 32 (`RV32C`) fast pre-decoders split from `riscv32.rs`.

use gndli_core::Address;

use crate::hot_isa::{op_bin, op_cbranch, op_copy, op_ctrl, ram_vn};
use crate::model::{DecodedInst, PcodeOp};

use super::riscv32::{INSN_LEN_16, Riscv32HotTable, XLEN_BYTES};
use super::riscv64::{REG_NAMES, fmt_shex};

const RV32_ALIGN_MASK: u64 = 0xffff_fffe;

impl Riscv32HotTable {
    pub(super) fn decode_rvc(&self, addr: Address, h: u16, exec_only: bool) -> Option<DecodedInst> {
        if h == 0x0001 {
            return Some(self.finish(
                addr,
                INSN_LEN_16,
                exec_only,
                "c.nop",
                String::new(),
                Vec::new(),
            ));
        }
        if h == 0x8082 {
            let ea = self.u(0, XLEN_BYTES);
            let ops = vec![
                op_bin(
                    PcodeOp::IntAnd,
                    ea,
                    self.x[1],
                    self.c(RV32_ALIGN_MASK, XLEN_BYTES),
                ),
                op_ctrl(PcodeOp::Return, ea),
            ];
            return Some(self.finish(addr, INSN_LEN_16, exec_only, "ret", String::new(), ops));
        }
        let q = h & 3;
        let f3 = (h >> 13) & 7;
        let rd_rs1 = ((h >> 7) & 0x1f) as usize;
        let rs2 = ((h >> 2) & 0x1f) as usize;
        let rp = (((h >> 2) & 7) + 8) as usize;
        let rs1p = (((h >> 7) & 7) + 8) as usize;
        let txt = |f: &dyn Fn() -> String| if exec_only { String::new() } else { f() };

        match (q, f3) {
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
                    self.c32(u32::from(imm)),
                )];
                Some(self.finish(
                    addr,
                    INSN_LEN_16,
                    exec_only,
                    "c.addi4spn",
                    txt(&|| format!("{},sp,{imm:#x}", REG_NAMES[rp])),
                    ops,
                ))
            }
            (0, 2) => {
                let imm = (((h >> 5) & 1) << 6) | (((h >> 10) & 7) << 3) | (((h >> 6) & 1) << 2);
                let ops = self.emit_load(rp, rs1p, i32::from(imm), XLEN_BYTES, false);
                Some(self.finish(
                    addr,
                    INSN_LEN_16,
                    exec_only,
                    "c.lw",
                    txt(&|| format!("{},{imm:#x}({})", REG_NAMES[rp], REG_NAMES[rs1p])),
                    ops,
                ))
            }
            (0, 6) => {
                let imm = (((h >> 5) & 1) << 6) | (((h >> 10) & 7) << 3) | (((h >> 6) & 1) << 2);
                let ops = self.emit_store(rp, rs1p, i32::from(imm), XLEN_BYTES);
                Some(self.finish(
                    addr,
                    INSN_LEN_16,
                    exec_only,
                    "c.sw",
                    txt(&|| format!("{},{imm:#x}({})", REG_NAMES[rp], REG_NAMES[rs1p])),
                    ops,
                ))
            }
            (1, 0) if rd_rs1 != 0 => {
                let imm = c_simm6(h);
                let ops = vec![op_bin(
                    PcodeOp::IntAdd,
                    self.x[rd_rs1],
                    self.x[rd_rs1],
                    self.c32(imm as u32),
                )];
                Some(self.finish(
                    addr,
                    INSN_LEN_16,
                    exec_only,
                    "c.addi",
                    txt(&|| format!("{},{}", REG_NAMES[rd_rs1], fmt_shex(i64::from(imm)))),
                    ops,
                ))
            }
            (1, 1) => {
                let target = Self::wrap_pc(addr, cj_offset(h));
                let next = Self::wrap_pc(addr, 2) as u32;
                let ops = vec![
                    op_copy(self.x[1], self.c32(next)),
                    op_ctrl(PcodeOp::Call, ram_vn(self.ram_sp, target, XLEN_BYTES)),
                ];
                Some(self.finish(
                    addr,
                    INSN_LEN_16,
                    exec_only,
                    "c.jal",
                    txt(&|| fmt_shex(target as i64)),
                    ops,
                ))
            }
            (1, 2) if rd_rs1 != 0 => {
                let imm = c_simm6(h);
                let ops = vec![op_copy(self.x[rd_rs1], self.c32(imm as u32))];
                Some(self.finish(
                    addr,
                    INSN_LEN_16,
                    exec_only,
                    "c.li",
                    txt(&|| format!("{},{}", REG_NAMES[rd_rs1], fmt_shex(i64::from(imm)))),
                    ops,
                ))
            }
            (1, 3) => {
                let u6 = (((h >> 12) & 1) << 5) | ((h >> 2) & 0x1f);
                if u6 == 0 || rd_rs1 == 0 {
                    return None;
                }
                if rd_rs1 == 2 {
                    let s9 = if ((h >> 12) & 1) != 0 { -512i32 } else { 0 };
                    let imm = s9
                        | i32::from(((h >> 3) & 3) << 7)
                        | i32::from(((h >> 5) & 1) << 6)
                        | i32::from(((h >> 2) & 1) << 5)
                        | i32::from(((h >> 6) & 1) << 4);
                    let ops = vec![op_bin(
                        PcodeOp::IntAdd,
                        self.x[2],
                        self.x[2],
                        self.c32(imm as u32),
                    )];
                    Some(self.finish(
                        addr,
                        INSN_LEN_16,
                        exec_only,
                        "c.addi16sp",
                        txt(&|| format!("sp,{}", fmt_shex(i64::from(imm)))),
                        ops,
                    ))
                } else {
                    let val = (c_simm6(h) << 12) as u32;
                    let ops = vec![op_copy(self.x[rd_rs1], self.c32(val))];
                    Some(self.finish(
                        addr,
                        INSN_LEN_16,
                        exec_only,
                        "c.lui",
                        txt(&|| format!("{},{u6:#x}", REG_NAMES[rd_rs1])),
                        ops,
                    ))
                }
            }
            (1, 4) => self.decode_rvc_alu(addr, h, rs1p, rp, exec_only),
            (1, 5) => {
                let target = Self::wrap_pc(addr, cj_offset(h));
                let ops = vec![op_ctrl(
                    PcodeOp::Branch,
                    ram_vn(self.ram_sp, target, XLEN_BYTES),
                )];
                Some(self.finish(
                    addr,
                    INSN_LEN_16,
                    exec_only,
                    "c.j",
                    txt(&|| fmt_shex(target as i64)),
                    ops,
                ))
            }
            (1, 6) | (1, 7) => {
                let s8 = if ((h >> 12) & 1) != 0 { -256i32 } else { 0 };
                let off = s8
                    | i32::from(((h >> 5) & 3) << 6)
                    | i32::from(((h >> 2) & 1) << 5)
                    | i32::from(((h >> 10) & 3) << 3)
                    | i32::from(((h >> 3) & 3) << 1);
                let target = Self::wrap_pc(addr, off);
                let cond = self.u(0, 1);
                let (mnem, op) = if f3 == 6 {
                    ("c.beqz", PcodeOp::IntEqual)
                } else {
                    ("c.bnez", PcodeOp::IntNotEqual)
                };
                let ops = vec![
                    op_bin(op, cond, self.x[rs1p], self.c32(0)),
                    op_cbranch(ram_vn(self.ram_sp, target, XLEN_BYTES), cond),
                ];
                Some(self.finish(
                    addr,
                    INSN_LEN_16,
                    exec_only,
                    mnem,
                    txt(&|| format!("{},{}", REG_NAMES[rs1p], fmt_shex(target as i64))),
                    ops,
                ))
            }
            (2, 0) if rd_rs1 != 0 && ((h >> 12) & 1) == 0 => {
                let sh = u32::from((h >> 2) & 0x1f);
                if sh == 0 {
                    return None;
                }
                let ops = vec![op_bin(
                    PcodeOp::IntLeft,
                    self.x[rd_rs1],
                    self.x[rd_rs1],
                    self.c32(sh),
                )];
                Some(self.finish(
                    addr,
                    INSN_LEN_16,
                    exec_only,
                    "c.slli",
                    txt(&|| format!("{},{sh:#x}", REG_NAMES[rd_rs1])),
                    ops,
                ))
            }
            (2, 2) if rd_rs1 != 0 => {
                let imm = (((h >> 2) & 3) << 6) | (((h >> 12) & 1) << 5) | (((h >> 4) & 7) << 2);
                let ops = self.emit_load(rd_rs1, 2, i32::from(imm), XLEN_BYTES, false);
                Some(self.finish(
                    addr,
                    INSN_LEN_16,
                    exec_only,
                    "c.lwsp",
                    txt(&|| format!("{},{imm:#x}(sp)", REG_NAMES[rd_rs1])),
                    ops,
                ))
            }
            (2, 4) if rd_rs1 != 0 => self.decode_rvc_cr(addr, h, rd_rs1, rs2, exec_only),
            (2, 6) => {
                let imm = (((h >> 7) & 3) << 6) | (((h >> 9) & 0xf) << 2);
                let ops = self.emit_store(rs2, 2, i32::from(imm), XLEN_BYTES);
                Some(self.finish(
                    addr,
                    INSN_LEN_16,
                    exec_only,
                    "c.swsp",
                    txt(&|| format!("{},{imm:#x}(sp)", REG_NAMES[rs2])),
                    ops,
                ))
            }
            _ => None,
        }
    }

    fn decode_rvc_alu(
        &self,
        addr: Address,
        h: u16,
        rs1p: usize,
        rp: usize,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let sub = (h >> 10) & 3;
        let b12 = (h >> 12) & 1;
        let txt = |f: &dyn Fn() -> String| if exec_only { String::new() } else { f() };
        match sub {
            0 | 1 if b12 == 0 => {
                let sh = u32::from((h >> 2) & 0x1f);
                if sh == 0 {
                    return None;
                }
                let (mnem, op) = if sub == 0 {
                    ("c.srli", PcodeOp::IntRight)
                } else {
                    ("c.srai", PcodeOp::IntSRight)
                };
                let ops = vec![op_bin(op, self.x[rs1p], self.x[rs1p], self.c32(sh))];
                Some(self.finish(
                    addr,
                    INSN_LEN_16,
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
                    self.c32(imm as u32),
                )];
                Some(self.finish(
                    addr,
                    INSN_LEN_16,
                    exec_only,
                    "c.andi",
                    txt(&|| format!("{},{}", REG_NAMES[rs1p], fmt_shex(i64::from(imm)))),
                    ops,
                ))
            }
            3 if b12 == 0 => {
                let (mnem, op) = match (h >> 5) & 3 {
                    0 => ("c.sub", PcodeOp::IntSub),
                    1 => ("c.xor", PcodeOp::IntXor),
                    2 => ("c.or", PcodeOp::IntOr),
                    _ => ("c.and", PcodeOp::IntAnd),
                };
                let ops = vec![op_bin(op, self.x[rs1p], self.x[rs1p], self.x[rp])];
                Some(self.finish(
                    addr,
                    INSN_LEN_16,
                    exec_only,
                    mnem,
                    txt(&|| format!("{},{}", REG_NAMES[rs1p], REG_NAMES[rp])),
                    ops,
                ))
            }
            _ => None,
        }
    }

    fn decode_rvc_cr(
        &self,
        addr: Address,
        h: u16,
        rd_rs1: usize,
        rs2: usize,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let b12 = (h >> 12) & 1;
        let txt = |f: &dyn Fn() -> String| if exec_only { String::new() } else { f() };
        match (b12, rs2) {
            (0, 0) => {
                let ea = self.u(0, XLEN_BYTES);
                let ops = vec![
                    op_bin(
                        PcodeOp::IntAnd,
                        ea,
                        self.x[rd_rs1],
                        self.c(RV32_ALIGN_MASK, XLEN_BYTES),
                    ),
                    op_ctrl(PcodeOp::BranchInd, ea),
                ];
                Some(self.finish(
                    addr,
                    INSN_LEN_16,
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
                    INSN_LEN_16,
                    exec_only,
                    "c.mv",
                    txt(&|| format!("{},{}", REG_NAMES[rd_rs1], REG_NAMES[rs2])),
                    ops,
                ))
            }
            (1, 0) => {
                let ea = self.u(0, XLEN_BYTES);
                let next = Self::wrap_pc(addr, 2) as u32;
                let ops = vec![
                    op_bin(
                        PcodeOp::IntAnd,
                        ea,
                        self.x[rd_rs1],
                        self.c(RV32_ALIGN_MASK, XLEN_BYTES),
                    ),
                    op_copy(self.x[1], self.c32(next)),
                    op_ctrl(PcodeOp::CallInd, ea),
                ];
                Some(self.finish(
                    addr,
                    INSN_LEN_16,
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
                    INSN_LEN_16,
                    exec_only,
                    "c.add",
                    txt(&|| format!("{},{}", REG_NAMES[rd_rs1], REG_NAMES[rs2])),
                    ops,
                ))
            }
            _ => None,
        }
    }
}

#[inline]
const fn c_simm6(h: u16) -> i32 {
    let s = if ((h >> 12) & 1) != 0 { -32i32 } else { 0 };
    s | (((h >> 2) & 0x1f) as i32)
}

#[inline]
const fn cj_offset(h: u16) -> i32 {
    let s11 = if ((h >> 12) & 1) != 0 { -2048i32 } else { 0 };
    s11 | ((((h >> 8) & 1) << 10) as i32)
        | ((((h >> 9) & 3) << 8) as i32)
        | ((((h >> 6) & 1) << 7) as i32)
        | ((((h >> 7) & 1) << 6) as i32)
        | ((((h >> 2) & 1) << 5) as i32)
        | ((((h >> 11) & 1) << 4) as i32)
        | ((((h >> 3) & 7) << 1) as i32)
}

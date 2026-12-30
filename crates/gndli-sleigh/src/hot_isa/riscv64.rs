//! Fast pre-decoder for high-frequency `riscv64` (RV64IM + RVC 16-bit, little-endian)
//! instructions.
//!
//! Only executes when `ctx` matches the ISA's verified `MXL=2` default context, and every emitted
//! instruction matches Ghidra 12.2 `.sla` v4 on length, `next_context`, display text, and flat
//! P-Code semantics.

use gndli_core::{Address, AddressSpaceId, Varnode};

use crate::context::ContextState;
use crate::hot_isa::{
    const_vn, op_bin, op_cbranch, op_copy, op_ctrl, op_load, op_store, op_un, ram_vn, uniq_vn,
};
use crate::isa::IsaInfo;
use crate::model::{DecodedInst, PcodeInst, PcodeOp, UserOpId};

use super::riscv64_fp::find_user_op as find_fp_user_op;
use super::riscv64_rva23::FREG_NAMES;
use super::riscv64_rvv::find_user_op;

pub(super) const REG_NAMES: [&str; 32] = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4",
    "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4",
    "t5", "t6",
];

/// Pre-resolved `riscv64` register varnodes for [`crate::hot_isa`].
#[derive(Clone, Debug)]
pub(crate) struct Riscv64HotTable {
    expected_ctx: ContextState,
    pub(super) ram_sp: AddressSpaceId,
    pub(super) const_sp: AddressSpaceId,
    uniq_sp: AddressSpaceId,
    uniq_base: u64,
    pub(super) x: [Varnode; 32],
    pub(super) f: Option<[Varnode; 32]>,
    pub(super) fp_op: Option<UserOpId>,
    pub(super) rvv_op: Option<UserOpId>,
}

impl Riscv64HotTable {
    pub(crate) fn build(info: &IsaInfo) -> Option<Self> {
        let ctx = info.default_context;
        if info.get_context_field(ctx, "MXL").unwrap_or(0) != 2 {
            return None;
        }
        if ctx.apply_noflow_clear(info.noflow_mask, ctx) != ctx {
            return None;
        }
        let dummy = Varnode {
            space: info.register_space,
            offset: 0,
            size: 1,
        };
        let mut x = [dummy; 32];
        for (i, name) in REG_NAMES.iter().enumerate() {
            let vn = info.registers.varnode_by_name(name)?;
            if vn.size != 8 {
                return None;
            }
            x[i] = vn;
        }
        let mut f_arr = [dummy; 32];
        let mut has_fp = true;
        for (i, name) in FREG_NAMES.iter().enumerate() {
            match info.registers.varnode_by_name(name) {
                Some(vn) if vn.size == 8 => f_arr[i] = vn,
                _ => {
                    has_fp = false;
                    break;
                }
            }
        }
        let uniq_base = if info.unique_base == 0 {
            0x1000
        } else {
            info.unique_base.wrapping_add(15) & !15
        };
        Some(Self {
            expected_ctx: ctx,
            ram_sp: info.default_space,
            const_sp: info.const_space,
            uniq_sp: info.unique_space,
            uniq_base,
            x,
            f: has_fp.then_some(f_arr),
            fp_op: find_fp_user_op(&info.user_ops),
            rvv_op: find_user_op(&info.user_ops),
        })
    }

    #[inline]
    pub(crate) fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        if ctx != self.expected_ctx || bytes.len() < 2 {
            return None;
        }
        let half = u16::from_le_bytes([bytes[0], bytes[1]]);
        if (half & 3) != 3 {
            self.decode_rvc(addr, half, exec_only)
                .or_else(|| self.decode_rva23_16(addr, half, exec_only))
        } else if bytes.len() >= 4 {
            let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            self.decode_rv64(addr, word, exec_only)
                .or_else(|| self.decode_rva23_32(addr, word, exec_only))
                .or_else(|| self.decode_fp_32(addr, word, exec_only))
                .or_else(|| self.decode_rvv_32(addr, word, exec_only))
        } else {
            None
        }
    }

    /// Decodes only RVA23 / RVV 1.0 instructions (used when `enable_hot_isa == false` so
    /// extensions omitted or mis-lowered by Ghidra 12.2 `riscv.lp64d.sla` still decode cleanly).
    #[inline]
    pub(crate) fn decode_rva23_only(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        if ctx != self.expected_ctx || bytes.len() < 2 {
            return None;
        }
        let half = u16::from_le_bytes([bytes[0], bytes[1]]);
        if (half & 3) != 3 {
            self.decode_rva23_16(addr, half, exec_only)
        } else if bytes.len() >= 4 {
            let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            self.decode_rva23_32(addr, word, exec_only)
                .or_else(|| self.decode_fp_32(addr, word, exec_only))
                .or_else(|| self.decode_rvv_32(addr, word, exec_only))
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn reg(&self, idx: usize) -> Varnode {
        if idx == 0 {
            const_vn(self.const_sp, 0, 8)
        } else {
            self.x[idx]
        }
    }

    #[inline]
    pub(super) fn u(&self, slot: u64, size: u32) -> Varnode {
        uniq_vn(self.uniq_sp, self.uniq_base, slot, size)
    }

    #[inline]
    pub(super) fn c(&self, val: u64, size: u32) -> Varnode {
        const_vn(self.const_sp, val, size)
    }

    #[inline]
    pub(super) fn finish(
        &self,
        addr: Address,
        len: u8,
        exec_only: bool,
        mnem: &'static str,
        operands: String,
        ops: Vec<PcodeInst>,
    ) -> DecodedInst {
        DecodedInst {
            addr,
            len,
            mnemonic: if exec_only {
                String::new()
            } else {
                mnem.to_string()
            },
            operands_text: operands,
            ops,
            delay_slot_bytes: 0,
            next_context: self.expected_ctx,
            context_commits: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn subpiece(&self, dst: Varnode, src: Varnode, byte_off: u64) -> PcodeInst {
        PcodeInst {
            op: PcodeOp::SubPiece,
            output: Some(dst),
            inputs: vec![src, self.c(byte_off, 4)],
            target_space: None,
            user_op: None,
        }
    }

    pub(super) fn emit_load(
        &self,
        rd: usize,
        base: usize,
        off: i64,
        size: u32,
        signed: bool,
    ) -> Vec<PcodeInst> {
        let ea = self.u(0, 8);
        let mut ops = Vec::with_capacity(3);
        ops.push(op_bin(
            PcodeOp::IntAdd,
            ea,
            self.reg(base),
            self.c(off as u64, 8),
        ));
        if size == 8 {
            ops.push(op_load(self.const_sp, self.ram_sp, self.x[rd], ea));
        } else {
            let tmp = self.u(1, size);
            ops.push(op_load(self.const_sp, self.ram_sp, tmp, ea));
            ops.push(op_un(
                if signed {
                    PcodeOp::IntSExt
                } else {
                    PcodeOp::IntZExt
                },
                self.x[rd],
                tmp,
            ));
        }
        ops
    }

    pub(super) fn emit_store(
        &self,
        rs2: usize,
        base: usize,
        off: i64,
        size: u32,
    ) -> Vec<PcodeInst> {
        let ea = self.u(0, 8);
        let mut ops = Vec::with_capacity(3);
        ops.push(op_bin(
            PcodeOp::IntAdd,
            ea,
            self.reg(base),
            self.c(off as u64, 8),
        ));
        if size == 8 {
            ops.push(op_store(self.const_sp, self.ram_sp, ea, self.reg(rs2)));
        } else {
            let tmp = self.u(1, size);
            ops.push(self.subpiece(tmp, self.reg(rs2), 0));
            ops.push(op_store(self.const_sp, self.ram_sp, ea, tmp));
        }
        ops
    }

    fn decode_rv64(&self, addr: Address, w: u32, exec_only: bool) -> Option<DecodedInst> {
        let opc = w & 0x7f;
        let rd = ((w >> 7) & 0x1f) as usize;
        let f3 = (w >> 12) & 7;
        let rs1 = ((w >> 15) & 0x1f) as usize;
        let rs2 = ((w >> 20) & 0x1f) as usize;
        let f7 = w >> 25;
        let imm_i = i64::from((w as i32) >> 20);
        let txt = |f: &dyn Fn() -> String| if exec_only { String::new() } else { f() };

        match opc {
            // LUI / AUIPC
            0x37 | 0x17 if rd != 0 => {
                let u20 = u64::from(w >> 12);
                let simm_u = i64::from((w & 0xffff_f000) as i32) as u64;
                let (mnem, val) = if opc == 0x37 {
                    ("lui", simm_u)
                } else {
                    ("auipc", simm_u.wrapping_add(addr.offset))
                };
                let ops = vec![op_copy(self.x[rd], self.c(val, 8))];
                Some(self.finish(
                    addr,
                    4,
                    exec_only,
                    mnem,
                    txt(&|| format!("{},{u20:#x}", REG_NAMES[rd])),
                    ops,
                ))
            }
            // JAL / J
            0x6f => {
                let s20 = if (w >> 31) != 0 { -0x10_0000i64 } else { 0 };
                let off = s20
                    | i64::from(((w >> 12) & 0xff) << 12)
                    | i64::from(((w >> 20) & 1) << 11)
                    | i64::from(((w >> 21) & 0x3ff) << 1);
                let target = addr.offset.wrapping_add(off as u64);
                if rd == 0 {
                    let ops = vec![op_ctrl(PcodeOp::Branch, ram_vn(self.ram_sp, target, 8))];
                    Some(self.finish(
                        addr,
                        4,
                        exec_only,
                        "j",
                        txt(&|| fmt_shex(target as i64)),
                        ops,
                    ))
                } else {
                    let ctrl = if rd == 1 || rd == 5 {
                        PcodeOp::Call
                    } else {
                        PcodeOp::Branch
                    };
                    let ops = vec![
                        op_copy(self.x[rd], self.c(addr.offset.wrapping_add(4), 8)),
                        op_ctrl(ctrl, ram_vn(self.ram_sp, target, 8)),
                    ];
                    Some(self.finish(
                        addr,
                        4,
                        exec_only,
                        "jal",
                        txt(&|| format!("{},{}", REG_NAMES[rd], fmt_shex(target as i64))),
                        ops,
                    ))
                }
            }
            // JALR / JR / RET
            0x67 if f3 == 0 => {
                let ea = self.u(0, 8);
                let sum = self.u(1, 8);
                let mut ops = Vec::with_capacity(4);
                ops.push(op_bin(
                    PcodeOp::IntAdd,
                    sum,
                    self.reg(rs1),
                    self.c(imm_i as u64, 8),
                ));
                ops.push(op_bin(PcodeOp::IntAnd, ea, sum, self.c(!1u64, 8)));
                if rd == 0 && rs1 == 1 && imm_i == 0 {
                    ops.push(op_ctrl(PcodeOp::Return, ea));
                    Some(self.finish(addr, 4, exec_only, "ret", String::new(), ops))
                } else if rd == 0 && imm_i == 0 {
                    ops.push(op_ctrl(PcodeOp::BranchInd, ea));
                    Some(self.finish(
                        addr,
                        4,
                        exec_only,
                        "jr",
                        txt(&|| REG_NAMES[rs1].to_string()),
                        ops,
                    ))
                } else if rd == 0 {
                    ops.push(op_ctrl(PcodeOp::BranchInd, ea));
                    Some(self.finish(
                        addr,
                        4,
                        exec_only,
                        "jr",
                        txt(&|| format!("{}({})", fmt_shex(imm_i), REG_NAMES[rs1])),
                        ops,
                    ))
                } else {
                    ops.push(op_copy(self.x[rd], self.c(addr.offset.wrapping_add(4), 8)));
                    let ctrl = if rd == 1 || rd == 5 {
                        PcodeOp::CallInd
                    } else {
                        PcodeOp::BranchInd
                    };
                    ops.push(op_ctrl(ctrl, ea));
                    Some(self.finish(
                        addr,
                        4,
                        exec_only,
                        "jalr",
                        txt(&|| {
                            format!("{},{},{}", REG_NAMES[rd], REG_NAMES[rs1], fmt_shex(imm_i))
                        }),
                        ops,
                    ))
                }
            }
            // Branches
            0x63 => {
                let s12 = if (w >> 31) != 0 { -4096i64 } else { 0 };
                let off = s12
                    | i64::from(((w >> 7) & 1) << 11)
                    | i64::from(((w >> 25) & 0x3f) << 5)
                    | i64::from(((w >> 8) & 0xf) << 1);
                let target = addr.offset.wrapping_add(off as u64);
                let (mnem, op, a, b) = match f3 {
                    0 => ("beq", PcodeOp::IntEqual, self.reg(rs1), self.reg(rs2)),
                    1 => ("bne", PcodeOp::IntNotEqual, self.reg(rs1), self.reg(rs2)),
                    4 => ("blt", PcodeOp::IntSLess, self.reg(rs1), self.reg(rs2)),
                    5 => ("bge", PcodeOp::IntSLessEqual, self.reg(rs2), self.reg(rs1)),
                    6 => ("bltu", PcodeOp::IntLess, self.reg(rs1), self.reg(rs2)),
                    7 => ("bgeu", PcodeOp::IntLessEqual, self.reg(rs2), self.reg(rs1)),
                    _ => return None,
                };
                let cond = self.u(0, 1);
                let ops = vec![
                    op_bin(op, cond, a, b),
                    op_cbranch(ram_vn(self.ram_sp, target, 8), cond),
                ];
                Some(self.finish(
                    addr,
                    4,
                    exec_only,
                    mnem,
                    txt(&|| {
                        format!(
                            "{},{},{}",
                            REG_NAMES[rs1],
                            REG_NAMES[rs2],
                            fmt_shex(target as i64)
                        )
                    }),
                    ops,
                ))
            }
            // Loads
            0x03 if rd != 0 => {
                let (mnem, sz, signed) = match f3 {
                    0 => ("lb", 1, true),
                    1 => ("lh", 2, true),
                    2 => ("lw", 4, true),
                    3 => ("ld", 8, false),
                    4 => ("lbu", 1, false),
                    5 => ("lhu", 2, false),
                    6 => ("lwu", 4, false),
                    _ => return None,
                };
                let ops = self.emit_load(rd, rs1, imm_i, sz, signed);
                Some(self.finish(
                    addr,
                    4,
                    exec_only,
                    mnem,
                    txt(&|| format!("{},{}({})", REG_NAMES[rd], fmt_shex(imm_i), REG_NAMES[rs1])),
                    ops,
                ))
            }
            // Stores
            0x23 => {
                let (mnem, sz) = match f3 {
                    0 => ("sb", 1),
                    1 => ("sh", 2),
                    2 => ("sw", 4),
                    3 => ("sd", 8),
                    _ => return None,
                };
                let s11 = if (w >> 31) != 0 { -2048i64 } else { 0 };
                let off = s11 | i64::from(((w >> 25) & 0x3f) << 5) | i64::from((w >> 7) & 0x1f);
                let ops = self.emit_store(rs2, rs1, off, sz);
                Some(self.finish(
                    addr,
                    4,
                    exec_only,
                    mnem,
                    txt(&|| format!("{},{}({})", REG_NAMES[rs2], fmt_shex(off), REG_NAMES[rs1])),
                    ops,
                ))
            }
            // OP-IMM (64-bit)
            0x13 => {
                if w == 0x0000_0013 {
                    return Some(self.finish(addr, 4, exec_only, "nop", String::new(), Vec::new()));
                }
                if rd == 0 {
                    return None;
                }
                match f3 {
                    0 => {
                        let (mnem, op_txt, ops) = if imm_i == 0 {
                            (
                                "mv",
                                txt(&|| format!("{},{}", REG_NAMES[rd], REG_NAMES[rs1])),
                                vec![op_copy(self.x[rd], self.reg(rs1))],
                            )
                        } else if rs1 == 0 {
                            (
                                "li",
                                txt(&|| format!("{},{}", REG_NAMES[rd], fmt_shex(imm_i))),
                                vec![op_copy(self.x[rd], self.c(imm_i as u64, 8))],
                            )
                        } else {
                            (
                                "addi",
                                txt(&|| {
                                    format!(
                                        "{},{},{}",
                                        REG_NAMES[rd],
                                        REG_NAMES[rs1],
                                        fmt_shex(imm_i)
                                    )
                                }),
                                vec![op_bin(
                                    PcodeOp::IntAdd,
                                    self.x[rd],
                                    self.reg(rs1),
                                    self.c(imm_i as u64, 8),
                                )],
                            )
                        };
                        Some(self.finish(addr, 4, exec_only, mnem, op_txt, ops))
                    }
                    2 | 3 => {
                        let (mnem, cmp) = if f3 == 2 {
                            ("slti", PcodeOp::IntSLess)
                        } else {
                            ("sltiu", PcodeOp::IntLess)
                        };
                        let t = self.u(0, 1);
                        let ops = vec![
                            op_bin(cmp, t, self.reg(rs1), self.c(imm_i as u64, 8)),
                            op_un(PcodeOp::IntZExt, self.x[rd], t),
                        ];
                        Some(self.finish(
                            addr,
                            4,
                            exec_only,
                            mnem,
                            txt(&|| {
                                format!("{},{},{}", REG_NAMES[rd], REG_NAMES[rs1], fmt_shex(imm_i))
                            }),
                            ops,
                        ))
                    }
                    4 | 6 | 7 => {
                        if f3 == 4 && imm_i == -1 {
                            let ops = vec![op_un(PcodeOp::IntNegate, self.x[rd], self.reg(rs1))];
                            return Some(self.finish(
                                addr,
                                4,
                                exec_only,
                                "not",
                                txt(&|| format!("{},{}", REG_NAMES[rd], REG_NAMES[rs1])),
                                ops,
                            ));
                        }
                        let (mnem, op) = match f3 {
                            4 => ("xori", PcodeOp::IntXor),
                            6 => ("ori", PcodeOp::IntOr),
                            _ => ("andi", PcodeOp::IntAnd),
                        };
                        let ops = vec![op_bin(
                            op,
                            self.x[rd],
                            self.reg(rs1),
                            self.c(imm_i as u64, 8),
                        )];
                        Some(self.finish(
                            addr,
                            4,
                            exec_only,
                            mnem,
                            txt(&|| {
                                format!("{},{},{}", REG_NAMES[rd], REG_NAMES[rs1], fmt_shex(imm_i))
                            }),
                            ops,
                        ))
                    }
                    1 | 5 => {
                        let sh = u64::from((w >> 20) & 0x3f);
                        let f6 = w >> 26;
                        let (mnem, op) = match (f3, f6) {
                            (1, 0) => ("slli", PcodeOp::IntLeft),
                            (5, 0) => ("srli", PcodeOp::IntRight),
                            (5, 0x10) => ("srai", PcodeOp::IntSRight),
                            _ => return None,
                        };
                        let ops = vec![op_bin(op, self.x[rd], self.reg(rs1), self.c(sh, 8))];
                        Some(self.finish(
                            addr,
                            4,
                            exec_only,
                            mnem,
                            txt(&|| format!("{},{},{sh:#x}", REG_NAMES[rd], REG_NAMES[rs1])),
                            ops,
                        ))
                    }
                    _ => None,
                }
            }
            // OP-IMM-32 (64-bit)
            0x1b if rd != 0 => match (f3, f7) {
                (0, _) => {
                    let t0 = self.u(0, 8);
                    let t1 = self.u(1, 4);
                    let (mnem, op_txt) = if imm_i == 0 {
                        (
                            "sext.w",
                            txt(&|| format!("{},{}", REG_NAMES[rd], REG_NAMES[rs1])),
                        )
                    } else {
                        (
                            "addiw",
                            txt(&|| {
                                format!("{},{},{}", REG_NAMES[rd], REG_NAMES[rs1], fmt_shex(imm_i))
                            }),
                        )
                    };
                    let ops = vec![
                        op_bin(PcodeOp::IntAdd, t0, self.reg(rs1), self.c(imm_i as u64, 8)),
                        self.subpiece(t1, t0, 0),
                        op_un(PcodeOp::IntSExt, self.x[rd], t1),
                    ];
                    Some(self.finish(addr, 4, exec_only, mnem, op_txt, ops))
                }
                (1, 0) | (5, 0) | (5, 0x20) => {
                    let sh = rs2 as u64;
                    let (mnem, op) = match (f3, f7) {
                        (1, 0) => ("slliw", PcodeOp::IntLeft),
                        (5, 0) => ("srliw", PcodeOp::IntRight),
                        _ => ("sraiw", PcodeOp::IntSRight),
                    };
                    let a = self.u(0, 4);
                    let r = self.u(1, 4);
                    let ops = vec![
                        self.subpiece(a, self.reg(rs1), 0),
                        op_bin(op, r, a, self.c(sh, 8)),
                        op_un(PcodeOp::IntSExt, self.x[rd], r),
                    ];
                    Some(self.finish(
                        addr,
                        4,
                        exec_only,
                        mnem,
                        txt(&|| format!("{},{},{sh:#x}", REG_NAMES[rd], REG_NAMES[rs1])),
                        ops,
                    ))
                }
                _ => None,
            },
            // OP (64-bit, incl. RV64M `mul`)
            0x33 if rd != 0 => self.decode_op64(addr, w, exec_only),
            // OP-32 (64-bit, incl. RV64M `mulw`)
            0x3b if rd != 0 => self.decode_op32(addr, w, exec_only),
            _ => None,
        }
    }

    fn decode_op64(&self, addr: Address, w: u32, exec_only: bool) -> Option<DecodedInst> {
        let rd = ((w >> 7) & 0x1f) as usize;
        let f3 = (w >> 12) & 7;
        let rs1 = ((w >> 15) & 0x1f) as usize;
        let rs2 = ((w >> 20) & 0x1f) as usize;
        let f7 = w >> 25;
        let a = self.reg(rs1);
        let b = self.reg(rs2);
        let txt = |m: &'static str, ops: Vec<PcodeInst>, neg_alias: bool| {
            let s = if exec_only {
                String::new()
            } else if neg_alias {
                format!("{},{}", REG_NAMES[rd], REG_NAMES[rs2])
            } else {
                format!("{},{},{}", REG_NAMES[rd], REG_NAMES[rs1], REG_NAMES[rs2])
            };
            self.finish(addr, 4, exec_only, m, s, ops)
        };
        match (f3, f7) {
            (0, 0) => Some(txt(
                "add",
                vec![op_bin(PcodeOp::IntAdd, self.x[rd], a, b)],
                false,
            )),
            (0, 0x20) if rs1 == 0 => Some(txt(
                "neg",
                vec![op_un(PcodeOp::Int2Comp, self.x[rd], b)],
                true,
            )),
            (0, 0x20) => Some(txt(
                "sub",
                vec![op_bin(PcodeOp::IntSub, self.x[rd], a, b)],
                false,
            )),
            (0, 1) => Some(txt(
                "mul",
                vec![op_bin(PcodeOp::IntMult, self.x[rd], a, b)],
                false,
            )),
            (4, 0) => Some(txt(
                "xor",
                vec![op_bin(PcodeOp::IntXor, self.x[rd], a, b)],
                false,
            )),
            (6, 0) => Some(txt(
                "or",
                vec![op_bin(PcodeOp::IntOr, self.x[rd], a, b)],
                false,
            )),
            (7, 0) => Some(txt(
                "and",
                vec![op_bin(PcodeOp::IntAnd, self.x[rd], a, b)],
                false,
            )),
            (2, 0) | (3, 0) => {
                let (m, op) = if f3 == 2 {
                    ("slt", PcodeOp::IntSLess)
                } else {
                    ("sltu", PcodeOp::IntLess)
                };
                let t = self.u(0, 1);
                Some(txt(
                    m,
                    vec![op_bin(op, t, a, b), op_un(PcodeOp::IntZExt, self.x[rd], t)],
                    false,
                ))
            }
            (1, 0) | (5, 0) | (5, 0x20) => {
                let (m, op) = match (f3, f7) {
                    (1, 0) => ("sll", PcodeOp::IntLeft),
                    (5, 0) => ("srl", PcodeOp::IntRight),
                    _ => ("sra", PcodeOp::IntSRight),
                };
                let sh = self.u(0, 8);
                Some(txt(
                    m,
                    vec![
                        op_bin(PcodeOp::IntAnd, sh, b, self.c(0x3f, 8)),
                        op_bin(op, self.x[rd], a, sh),
                    ],
                    false,
                ))
            }
            _ => None,
        }
    }

    fn decode_op32(&self, addr: Address, w: u32, exec_only: bool) -> Option<DecodedInst> {
        let rd = ((w >> 7) & 0x1f) as usize;
        let f3 = (w >> 12) & 7;
        let rs1 = ((w >> 15) & 0x1f) as usize;
        let rs2 = ((w >> 20) & 0x1f) as usize;
        let f7 = w >> 25;
        let a = self.u(0, 4);
        let b = self.u(1, 4);
        let r = self.u(2, 4);
        let mut ops = vec![
            self.subpiece(a, self.reg(rs1), 0),
            self.subpiece(b, self.reg(rs2), 0),
        ];
        let (mnem, neg_alias) = match (f3, f7) {
            (0, 0) => {
                ops.push(op_bin(PcodeOp::IntAdd, r, a, b));
                ("addw", false)
            }
            (0, 0x20) if rs1 == 0 => {
                ops.push(op_un(PcodeOp::Int2Comp, r, b));
                ("negw", true)
            }
            (0, 0x20) => {
                ops.push(op_bin(PcodeOp::IntSub, r, a, b));
                ("subw", false)
            }
            (0, 1) => {
                ops.push(op_bin(PcodeOp::IntMult, r, a, b));
                ("mulw", false)
            }
            (1, 0) | (5, 0) | (5, 0x20) => {
                let (m, op) = match (f3, f7) {
                    (1, 0) => ("sllw", PcodeOp::IntLeft),
                    (5, 0) => ("srlw", PcodeOp::IntRight),
                    _ => ("sraw", PcodeOp::IntSRight),
                };
                let sh = self.u(3, 8);
                ops.push(op_bin(PcodeOp::IntAnd, sh, self.reg(rs2), self.c(0x1f, 8)));
                ops.push(op_bin(op, r, a, sh));
                (m, false)
            }
            _ => return None,
        };
        ops.push(op_un(PcodeOp::IntSExt, self.x[rd], r));
        let s = if exec_only {
            String::new()
        } else if neg_alias {
            format!("{},{}", REG_NAMES[rd], REG_NAMES[rs2])
        } else {
            format!("{},{},{}", REG_NAMES[rd], REG_NAMES[rs1], REG_NAMES[rs2])
        };
        Some(self.finish(addr, 4, exec_only, mnem, s, ops))
    }
}

#[inline]
pub(super) fn fmt_shex(v: i64) -> String {
    if v < 0 {
        format!("-{:#x}", v.unsigned_abs())
    } else {
        format!("{v:#x}")
    }
}

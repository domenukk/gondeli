//! Fast pre-decoder for `riscv32` (`RV32IMC + Zicsr`, little-endian) instructions.
//!
//! Only executes when `ctx` matches the ISA's verified `MXL=1` default context, and every emitted
//! instruction matches `riscv.ilp32d.sla` on length, `next_context`, display text, and flat
//! P-Code semantics.

use gndli_core::{Address, AddressSpaceId, Varnode};

use crate::context::ContextState;
use crate::hot_isa::{
    const_vn, op_bin, op_cbranch, op_copy, op_ctrl, op_load, op_store, op_un, ram_vn, uniq_vn,
};
use crate::isa::IsaInfo;
use crate::model::{DecodedInst, PcodeInst, PcodeOp, UserOpId};

use super::riscv64::{REG_NAMES, fmt_shex};

pub(super) const XLEN_BYTES: u32 = 4;
pub(super) const CSR_STRIDE: u64 = 4;
pub(super) const INSN_LEN_16: u8 = 2;
pub(super) const INSN_LEN_32: u8 = 4;
const RV32_MXL: u64 = 1;
const RV32_ALIGN_MASK: u64 = 0xffff_fffe;
const RV32_SHIFT_MASK: u64 = 0x1f;
const RV32_ALL_ONES: u64 = 0xffff_ffff;
const CSR_RO_MIN: u32 = 0xc00;
const CSR_SEPC: u64 = 0x141;
const CSR_MEPC: u64 = 0x341;

#[derive(Clone, Copy, Debug, Default)]
struct Riscv32SysUserOps {
    ebreak: Option<UserOpId>,
    ecall: Option<UserOpId>,
    fence: Option<UserOpId>,
    fence_i: Option<UserOpId>,
    wfi: Option<UserOpId>,
}

/// Pre-resolved `riscv32` register varnodes and metadata for [`crate::hot_isa`].
#[derive(Clone, Debug)]
pub(crate) struct Riscv32HotTable {
    expected_ctx: ContextState,
    pub(super) ram_sp: AddressSpaceId,
    pub(super) const_sp: AddressSpaceId,
    uniq_sp: AddressSpaceId,
    uniq_base: u64,
    csreg_sp: Option<AddressSpaceId>,
    pub(super) x: [Varnode; 32],
    sys_uops: Riscv32SysUserOps,
}

impl Riscv32HotTable {
    pub(crate) fn build(info: &IsaInfo) -> Option<Self> {
        let ctx = info.default_context;
        if info.get_context_field(ctx, "MXL").unwrap_or(0) != RV32_MXL {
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
            if vn.size != XLEN_BYTES {
                return None;
            }
            x[i] = vn;
        }
        let uniq_base = if info.unique_base == 0 {
            0x1000
        } else {
            info.unique_base.wrapping_add(15) & !15
        };
        let csreg_sp = info
            .spaces
            .iter()
            .find(|s| s.name == "csreg" && s.wordsize == XLEN_BYTES)
            .map(|s| s.id);
        let find_uop = |want: &str| -> Option<UserOpId> {
            let pos = info.user_ops.iter().position(|n| n == want)?;
            match u32::try_from(pos) {
                Ok(id) => Some(UserOpId(id)),
                Err(_overflow) => None,
            }
        };
        Some(Self {
            expected_ctx: ctx,
            ram_sp: info.default_space,
            const_sp: info.const_space,
            uniq_sp: info.unique_space,
            uniq_base,
            csreg_sp,
            x,
            sys_uops: Riscv32SysUserOps {
                ebreak: find_uop("ebreak"),
                ecall: find_uop("ecall"),
                fence: find_uop("fence"),
                fence_i: find_uop("fence.i"),
                wfi: find_uop("wfi"),
            },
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
            if half == 0x9002
                && let Some(uid) = self.sys_uops.ebreak
            {
                return Some(self.finish(
                    addr,
                    INSN_LEN_16,
                    exec_only,
                    "c.ebreak",
                    String::new(),
                    vec![self.callother(uid, &[])],
                ));
            }
            self.decode_rvc(addr, half, exec_only)
        } else if bytes.len() >= 4 {
            let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            self.decode_rv32(addr, word, exec_only)
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn reg(&self, idx: usize) -> Varnode {
        if idx == 0 {
            const_vn(self.const_sp, 0, XLEN_BYTES)
        } else {
            self.x[idx]
        }
    }

    #[inline]
    pub(super) fn u(&self, slot: u64, size: u32) -> Varnode {
        uniq_vn(self.uniq_sp, self.uniq_base, slot, size)
    }

    #[inline]
    pub(super) fn c32(&self, val: u32) -> Varnode {
        const_vn(self.const_sp, u64::from(val), XLEN_BYTES)
    }

    #[inline]
    pub(super) const fn c(&self, val: u64, size: u32) -> Varnode {
        const_vn(self.const_sp, val, size)
    }

    #[inline]
    pub(super) const fn wrap_pc(addr: Address, off: i32) -> u64 {
        (addr.offset as u32).wrapping_add(off as u32) as u64
    }

    #[inline]
    pub(super) fn finish(
        &self,
        addr: Address,
        len: u8,
        exec_only: bool,
        mnem: &'static str,
        operands_text: String,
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
            operands_text,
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

    #[inline]
    fn callother(&self, uid: UserOpId, args: &[Varnode]) -> PcodeInst {
        let mut inputs = Vec::with_capacity(args.len() + 1);
        inputs.push(self.c(u64::from(uid.0), 4));
        inputs.extend_from_slice(args);
        PcodeInst {
            op: PcodeOp::CallOther,
            output: None,
            inputs,
            target_space: None,
            user_op: Some(uid),
        }
    }

    pub(super) fn emit_load(
        &self,
        rd: usize,
        base: usize,
        off: i32,
        size: u32,
        signed: bool,
    ) -> Vec<PcodeInst> {
        let ea = self.u(0, XLEN_BYTES);
        let mut ops = Vec::with_capacity(3);
        ops.push(op_bin(
            PcodeOp::IntAdd,
            ea,
            self.reg(base),
            self.c32(off as u32),
        ));
        if size == XLEN_BYTES {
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
        off: i32,
        size: u32,
    ) -> Vec<PcodeInst> {
        let ea = self.u(0, XLEN_BYTES);
        let mut ops = Vec::with_capacity(3);
        ops.push(op_bin(
            PcodeOp::IntAdd,
            ea,
            self.reg(base),
            self.c32(off as u32),
        ));
        if size == XLEN_BYTES {
            ops.push(op_store(self.const_sp, self.ram_sp, ea, self.reg(rs2)));
        } else {
            let tmp = self.u(1, size);
            ops.push(self.subpiece(tmp, self.reg(rs2), 0));
            ops.push(op_store(self.const_sp, self.ram_sp, ea, tmp));
        }
        ops
    }

    fn decode_rv32(&self, addr: Address, w: u32, exec_only: bool) -> Option<DecodedInst> {
        let opc = w & 0x7f;
        let rd = ((w >> 7) & 0x1f) as usize;
        let f3 = (w >> 12) & 7;
        let rs1 = ((w >> 15) & 0x1f) as usize;
        let rs2 = ((w >> 20) & 0x1f) as usize;
        let imm_i = (w as i32) >> 20;
        let txt = |f: &dyn Fn() -> String| if exec_only { String::new() } else { f() };

        match opc {
            0x37 | 0x17 if rd != 0 => {
                let u20 = w >> 12;
                let imm_u = w & 0xffff_f000;
                let (mnem, val) = if opc == 0x37 {
                    ("lui", imm_u)
                } else {
                    ("auipc", imm_u.wrapping_add(addr.offset as u32))
                };
                let ops = vec![op_copy(self.x[rd], self.c32(val))];
                Some(self.finish(
                    addr,
                    INSN_LEN_32,
                    exec_only,
                    mnem,
                    txt(&|| format!("{},{u20:#x}", REG_NAMES[rd])),
                    ops,
                ))
            }
            0x6f => self.decode_jal(addr, w, rd, exec_only),
            0x67 if f3 == 0 => self.decode_jalr(addr, rd, rs1, imm_i, exec_only),
            0x63 => self.decode_branch(addr, w, f3, rs1, rs2, exec_only),
            0x03 if rd != 0 => {
                let (mnem, sz, signed) = match f3 {
                    0 => ("lb", 1, true),
                    1 => ("lh", 2, true),
                    2 => ("lw", 4, false),
                    4 => ("lbu", 1, false),
                    5 => ("lhu", 2, false),
                    _ => return None,
                };
                let ops = self.emit_load(rd, rs1, imm_i, sz, signed);
                let s = txt(&|| {
                    format!(
                        "{},{}({})",
                        REG_NAMES[rd],
                        fmt_shex(i64::from(imm_i)),
                        REG_NAMES[rs1]
                    )
                });
                Some(self.finish(addr, INSN_LEN_32, exec_only, mnem, s, ops))
            }
            0x23 => {
                let (mnem, sz) = match f3 {
                    0 => ("sb", 1),
                    1 => ("sh", 2),
                    2 => ("sw", 4),
                    _ => return None,
                };
                let s11 = if (w >> 31) != 0 { -2048i32 } else { 0 };
                let off = s11 | ((((w >> 25) & 0x3f) << 5) as i32) | (((w >> 7) & 0x1f) as i32);
                let ops = self.emit_store(rs2, rs1, off, sz);
                let s = txt(&|| {
                    format!(
                        "{},{}({})",
                        REG_NAMES[rs2],
                        fmt_shex(i64::from(off)),
                        REG_NAMES[rs1]
                    )
                });
                Some(self.finish(addr, INSN_LEN_32, exec_only, mnem, s, ops))
            }
            0x13 => self.decode_op_imm(addr, w, exec_only),
            0x33 if rd != 0 => self.decode_op(addr, w, exec_only),
            0x0f => self.decode_misc_mem(addr, w, exec_only),
            0x73 => self.decode_system(addr, w, exec_only),
            _ => None,
        }
    }

    fn decode_jal(&self, addr: Address, w: u32, rd: usize, exec_only: bool) -> Option<DecodedInst> {
        let s20 = if (w >> 31) != 0 { -0x10_0000i32 } else { 0 };
        let off = s20
            | ((((w >> 12) & 0xff) << 12) as i32)
            | ((((w >> 20) & 1) << 11) as i32)
            | ((((w >> 21) & 0x3ff) << 1) as i32);
        let target = Self::wrap_pc(addr, off);
        let tgt_vn = ram_vn(self.ram_sp, target, XLEN_BYTES);
        if rd == 0 {
            let s = if exec_only {
                String::new()
            } else {
                fmt_shex(target as i64)
            };
            Some(self.finish(
                addr,
                INSN_LEN_32,
                exec_only,
                "j",
                s,
                vec![op_ctrl(PcodeOp::Branch, tgt_vn)],
            ))
        } else {
            let ctrl = if rd == 1 || rd == 5 {
                PcodeOp::Call
            } else {
                PcodeOp::Branch
            };
            let next = Self::wrap_pc(addr, 4) as u32;
            let ops = vec![op_copy(self.x[rd], self.c32(next)), op_ctrl(ctrl, tgt_vn)];
            let s = if exec_only {
                String::new()
            } else {
                format!("{},{}", REG_NAMES[rd], fmt_shex(target as i64))
            };
            Some(self.finish(addr, INSN_LEN_32, exec_only, "jal", s, ops))
        }
    }

    fn decode_jalr(
        &self,
        addr: Address,
        rd: usize,
        rs1: usize,
        imm_i: i32,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let ea = self.u(0, XLEN_BYTES);
        let sum = self.u(1, XLEN_BYTES);
        let mut ops = Vec::with_capacity(4);
        ops.push(op_bin(
            PcodeOp::IntAdd,
            sum,
            self.reg(rs1),
            self.c32(imm_i as u32),
        ));
        ops.push(op_bin(
            PcodeOp::IntAnd,
            ea,
            sum,
            self.c(RV32_ALIGN_MASK, XLEN_BYTES),
        ));
        if rd == 0 && rs1 == 1 && imm_i == 0 {
            ops.push(op_ctrl(PcodeOp::Return, ea));
            Some(self.finish(addr, INSN_LEN_32, exec_only, "ret", String::new(), ops))
        } else if rd == 0 {
            ops.push(op_ctrl(PcodeOp::BranchInd, ea));
            let s = if exec_only {
                String::new()
            } else if imm_i == 0 {
                REG_NAMES[rs1].to_string()
            } else {
                format!("{}({})", fmt_shex(i64::from(imm_i)), REG_NAMES[rs1])
            };
            Some(self.finish(addr, INSN_LEN_32, exec_only, "jr", s, ops))
        } else {
            let next = Self::wrap_pc(addr, 4) as u32;
            ops.push(op_copy(self.x[rd], self.c32(next)));
            let ctrl = if rd == 1 || rd == 5 {
                PcodeOp::CallInd
            } else {
                PcodeOp::BranchInd
            };
            ops.push(op_ctrl(ctrl, ea));
            let s = if exec_only {
                String::new()
            } else {
                format!(
                    "{},{},{}",
                    REG_NAMES[rd],
                    REG_NAMES[rs1],
                    fmt_shex(i64::from(imm_i))
                )
            };
            Some(self.finish(addr, INSN_LEN_32, exec_only, "jalr", s, ops))
        }
    }

    fn decode_branch(
        &self,
        addr: Address,
        w: u32,
        f3: u32,
        rs1: usize,
        rs2: usize,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let s12 = if (w >> 31) != 0 { -4096i32 } else { 0 };
        let off = s12
            | ((((w >> 7) & 1) << 11) as i32)
            | ((((w >> 25) & 0x3f) << 5) as i32)
            | ((((w >> 8) & 0xf) << 1) as i32);
        let target = Self::wrap_pc(addr, off);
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
            op_cbranch(ram_vn(self.ram_sp, target, XLEN_BYTES), cond),
        ];
        let s = if exec_only {
            String::new()
        } else {
            format!(
                "{},{},{}",
                REG_NAMES[rs1],
                REG_NAMES[rs2],
                fmt_shex(target as i64)
            )
        };
        Some(self.finish(addr, INSN_LEN_32, exec_only, mnem, s, ops))
    }

    fn decode_op_imm(&self, addr: Address, w: u32, exec_only: bool) -> Option<DecodedInst> {
        let rd = ((w >> 7) & 0x1f) as usize;
        let f3 = (w >> 12) & 7;
        let rs1 = ((w >> 15) & 0x1f) as usize;
        let imm_i = (w as i32) >> 20;
        if w == 0x0000_0013 {
            return Some(self.finish(
                addr,
                INSN_LEN_32,
                exec_only,
                "nop",
                String::new(),
                Vec::new(),
            ));
        }
        if rd == 0 {
            return None;
        }
        let imm_vn = self.c32(imm_i as u32);
        let fmt_ri = || {
            format!(
                "{},{},{}",
                REG_NAMES[rd],
                REG_NAMES[rs1],
                fmt_shex(i64::from(imm_i))
            )
        };
        let fmt_rr = || format!("{},{}", REG_NAMES[rd], REG_NAMES[rs1]);
        let txt = |f: &dyn Fn() -> String| if exec_only { String::new() } else { f() };
        match f3 {
            0 if imm_i == 0 => {
                let ops = vec![op_copy(self.x[rd], self.reg(rs1))];
                Some(self.finish(addr, INSN_LEN_32, exec_only, "mv", txt(&fmt_rr), ops))
            }
            0 if rs1 == 0 => {
                let s = txt(&|| format!("{},{}", REG_NAMES[rd], fmt_shex(i64::from(imm_i))));
                let ops = vec![op_copy(self.x[rd], imm_vn)];
                Some(self.finish(addr, INSN_LEN_32, exec_only, "li", s, ops))
            }
            0 => {
                let ops = vec![op_bin(PcodeOp::IntAdd, self.x[rd], self.reg(rs1), imm_vn)];
                Some(self.finish(addr, INSN_LEN_32, exec_only, "addi", txt(&fmt_ri), ops))
            }
            2 | 3 => {
                let (mnem, cmp) = if f3 == 2 {
                    ("slti", PcodeOp::IntSLess)
                } else {
                    ("sltiu", PcodeOp::IntLess)
                };
                let t = self.u(0, 1);
                let ops = vec![
                    op_bin(cmp, t, self.reg(rs1), imm_vn),
                    op_un(PcodeOp::IntZExt, self.x[rd], t),
                ];
                Some(self.finish(addr, INSN_LEN_32, exec_only, mnem, txt(&fmt_ri), ops))
            }
            4 if imm_i == -1 => {
                let ops = vec![op_un(PcodeOp::IntNegate, self.x[rd], self.reg(rs1))];
                Some(self.finish(addr, INSN_LEN_32, exec_only, "not", txt(&fmt_rr), ops))
            }
            4 | 6 | 7 => {
                let (mnem, op) = match f3 {
                    4 => ("xori", PcodeOp::IntXor),
                    6 => ("ori", PcodeOp::IntOr),
                    _ => ("andi", PcodeOp::IntAnd),
                };
                let ops = vec![op_bin(op, self.x[rd], self.reg(rs1), imm_vn)];
                Some(self.finish(addr, INSN_LEN_32, exec_only, mnem, txt(&fmt_ri), ops))
            }
            1 | 5 => {
                let f7 = w >> 25;
                let sh = (w >> 20) & (RV32_SHIFT_MASK as u32);
                let (mnem, op) = match (f3, f7) {
                    (1, 0) => ("slli", PcodeOp::IntLeft),
                    (5, 0) => ("srli", PcodeOp::IntRight),
                    (5, 0x20) => ("srai", PcodeOp::IntSRight),
                    _ => return None,
                };
                let s = txt(&|| format!("{},{},{sh:#x}", REG_NAMES[rd], REG_NAMES[rs1]));
                let ops = vec![op_bin(op, self.x[rd], self.reg(rs1), self.c32(sh))];
                Some(self.finish(addr, INSN_LEN_32, exec_only, mnem, s, ops))
            }
            _ => None,
        }
    }

    fn decode_op(&self, addr: Address, w: u32, exec_only: bool) -> Option<DecodedInst> {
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
            self.finish(addr, INSN_LEN_32, exec_only, m, s, ops)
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
            (1..=3, 1) => {
                let (m, op_a, op_b) = match f3 {
                    1 => ("mulh", PcodeOp::IntSExt, PcodeOp::IntSExt),
                    2 => ("mulhsu", PcodeOp::IntSExt, PcodeOp::IntZExt),
                    _ => ("mulhu", PcodeOp::IntZExt, PcodeOp::IntZExt),
                };
                let a8 = self.u(0, 8);
                let b8 = self.u(1, 8);
                let p8 = self.u(2, 8);
                Some(txt(
                    m,
                    vec![
                        op_un(op_a, a8, a),
                        op_un(op_b, b8, b),
                        op_bin(PcodeOp::IntMult, p8, a8, b8),
                        self.subpiece(self.x[rd], p8, 4),
                    ],
                    false,
                ))
            }
            (4..=7, 1) => {
                let (m, op, adj) = match f3 {
                    4 => ("div", PcodeOp::IntSDiv, self.c(RV32_ALL_ONES, XLEN_BYTES)),
                    5 => ("divu", PcodeOp::IntDiv, self.c(RV32_ALL_ONES, XLEN_BYTES)),
                    6 => ("rem", PcodeOp::IntSRem, a),
                    _ => ("remu", PcodeOp::IntRem, a),
                };
                let nz = self.u(0, 1);
                let next = Self::wrap_pc(addr, 4);
                Some(txt(
                    m,
                    vec![
                        op_bin(PcodeOp::IntNotEqual, nz, b, self.c32(0)),
                        op_cbranch(self.c(3, 4), nz),
                        op_copy(self.x[rd], adj),
                        op_ctrl(PcodeOp::Branch, ram_vn(self.ram_sp, next, XLEN_BYTES)),
                        op_bin(op, self.x[rd], a, b),
                    ],
                    false,
                ))
            }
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
                let sh = self.u(0, XLEN_BYTES);
                Some(txt(
                    m,
                    vec![
                        op_bin(PcodeOp::IntAnd, sh, b, self.c(RV32_SHIFT_MASK, XLEN_BYTES)),
                        op_bin(op, self.x[rd], a, sh),
                    ],
                    false,
                ))
            }
            _ => None,
        }
    }

    fn decode_misc_mem(&self, addr: Address, w: u32, exec_only: bool) -> Option<DecodedInst> {
        if (w & 0xf00f_ffff) == 0x0000_000f {
            let ops = vec![self.callother(self.sys_uops.fence?, &[])];
            let txt = if exec_only {
                String::new()
            } else {
                format!("{:#x},{:#x}", (w >> 24) & 0xf, (w >> 20) & 0xf)
            };
            return Some(self.finish(addr, INSN_LEN_32, exec_only, "fence", txt, ops));
        }
        if w == 0x0000_100f {
            let ops = vec![self.callother(self.sys_uops.fence_i?, &[])];
            return Some(self.finish(addr, INSN_LEN_32, exec_only, "fence.i", String::new(), ops));
        }
        None
    }

    fn decode_system(&self, addr: Address, w: u32, exec_only: bool) -> Option<DecodedInst> {
        let rd = ((w >> 7) & 0x1f) as usize;
        let f3 = (w >> 12) & 7;
        let rs1 = ((w >> 15) & 0x1f) as usize;
        if f3 == 0 {
            let simple = match w {
                0x0000_0073 => Some(("ecall", self.sys_uops.ecall?)),
                0x0010_0073 => Some(("ebreak", self.sys_uops.ebreak?)),
                0x1050_0073 => Some(("wfi", self.sys_uops.wfi?)),
                _ => None,
            };
            if let Some((mnem, uid)) = simple {
                return Some(self.finish(
                    addr,
                    INSN_LEN_32,
                    exec_only,
                    mnem,
                    String::new(),
                    vec![self.callother(uid, &[])],
                ));
            }
            if w == 0x1020_0073 || w == 0x3020_0073 {
                let (mnem, id) = if w == 0x1020_0073 {
                    ("sret", CSR_SEPC)
                } else {
                    ("mret", CSR_MEPC)
                };
                let epc = Varnode {
                    space: self.csreg_sp?,
                    offset: id * CSR_STRIDE,
                    size: XLEN_BYTES,
                };
                return Some(self.finish(
                    addr,
                    INSN_LEN_32,
                    exec_only,
                    mnem,
                    String::new(),
                    vec![op_ctrl(PcodeOp::Return, epc)],
                ));
            }
            return None;
        }
        let csr = w >> 20;
        // Never shadow `unimp`, `f3 == 4`, FP/RVV CSRs, or writes to read-only CSRs (`>= 0xC00`).
        let writes_csr = (f3 & 3) == 1 || rs1 != 0;
        if w == 0xc000_1073
            || f3 == 4
            || (csr >= CSR_RO_MIN && writes_csr)
            || matches!(csr, 0x001..=0x003 | 0x008..=0x00f | 0xc20..=0xc22)
        {
            return None;
        }
        let csr_vn = Varnode {
            space: self.csreg_sp?,
            offset: u64::from(csr) * CSR_STRIDE,
            size: XLEN_BYTES,
        };
        let is_imm = f3 >= 5;
        let src = if is_imm {
            self.c32(rs1 as u32)
        } else {
            self.reg(rs1)
        };
        let (old, tmp) = (self.u(0, XLEN_BYTES), self.u(1, XLEN_BYTES));
        let mut ops = Vec::with_capacity(4);
        let (mnem, txt) = if !is_imm && f3 == 2 && rs1 == 0 {
            ops.push(op_copy(if rd != 0 { self.x[rd] } else { old }, csr_vn));
            let t = if exec_only {
                String::new()
            } else {
                format!("{},{csr:#x}", REG_NAMES[rd])
            };
            ("csrr", t)
        } else {
            let cur = if rd != 0 {
                ops.push(op_copy(old, csr_vn));
                old
            } else {
                csr_vn
            };
            match f3 & 3 {
                1 if rd != 0 => {
                    ops.push(op_copy(tmp, src));
                    ops.push(op_copy(csr_vn, tmp));
                }
                1 => ops.push(op_copy(csr_vn, src)),
                2 => ops.push(op_bin(PcodeOp::IntOr, csr_vn, cur, src)),
                _ => {
                    ops.push(op_un(PcodeOp::IntNegate, tmp, src));
                    ops.push(op_bin(PcodeOp::IntAnd, csr_vn, cur, tmp));
                }
            }
            if rd != 0 {
                ops.push(op_copy(self.x[rd], old));
            }
            const CSR_MNEMS: [&str; 12] = [
                "csrw", "csrwi", "csrrw", "csrrwi", "csrs", "csrsi", "csrrs", "csrrsi", "csrc",
                "csrci", "csrrc", "csrrci",
            ];
            let idx =
                (((f3 & 3) - 1) as usize) * 4 + usize::from(rd != 0) * 2 + usize::from(is_imm);
            let t = if exec_only {
                String::new()
            } else {
                let rhs = if is_imm {
                    format!("{rs1:#x}")
                } else {
                    REG_NAMES[rs1].to_string()
                };
                if rd == 0 {
                    format!("{csr:#x},{rhs}")
                } else {
                    format!("{},{csr:#x},{rhs}", REG_NAMES[rd])
                }
            };
            (CSR_MNEMS[idx], t)
        };
        Some(self.finish(addr, INSN_LEN_32, exec_only, mnem, txt, ops))
    }
}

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

/// Optional system `CALLOTHER` userop IDs for `riscv64`.
#[derive(Clone, Copy, Debug, Default)]
struct RiscvSysUserOps {
    ebreak: Option<UserOpId>,
    ecall: Option<UserOpId>,
    fence: Option<UserOpId>,
    fence_i: Option<UserOpId>,
    wfi: Option<UserOpId>,
    sfence_vma: Option<UserOpId>,
}

/// Pre-resolved `riscv64` register varnodes for [`crate::hot_isa`].
#[derive(Clone, Debug)]
pub(crate) struct Riscv64HotTable {
    expected_ctx: ContextState,
    pub(super) ram_sp: AddressSpaceId,
    pub(super) const_sp: AddressSpaceId,
    uniq_sp: AddressSpaceId,
    uniq_base: u64,
    csreg_sp: Option<AddressSpaceId>,
    pub(super) x: [Varnode; 32],
    pub(super) f: Option<[Varnode; 32]>,
    reserve: Option<[Varnode; 3]>,
    sys_uops: RiscvSysUserOps,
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
        let csreg_sp = info
            .spaces
            .iter()
            .find(|s| s.name == "csreg" && s.wordsize == 8)
            .map(|s| s.id);
        let reserve = match (
            info.registers.varnode_by_name("RESERVE_ADDRESS"),
            info.registers.varnode_by_name("RESERVE"),
            info.registers.varnode_by_name("RESERVE_LENGTH"),
        ) {
            (Some(a), Some(f), Some(l)) if a.size == 8 && f.size == 1 && l.size == 1 => {
                Some([a, f, l])
            }
            _ => None,
        };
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
            f: has_fp.then_some(f_arr),
            reserve,
            sys_uops: RiscvSysUserOps {
                ebreak: find_uop("ebreak"),
                ecall: find_uop("ecall"),
                fence: find_uop("fence"),
                fence_i: find_uop("fence.i"),
                wfi: find_uop("wfi"),
                sfence_vma: find_uop("sfence.vma"),
            },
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
            if half == 0x9002
                && let Some(uid) = self.sys_uops.ebreak
            {
                return Some(self.finish(
                    addr,
                    2,
                    exec_only,
                    "c.ebreak",
                    String::new(),
                    vec![self.callother(uid, &[])],
                ));
            }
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
        self.finish_owned(
            addr,
            len,
            if exec_only {
                String::new()
            } else {
                mnem.to_string()
            },
            operands,
            ops,
        )
    }

    #[inline]
    fn finish_owned(
        &self,
        addr: Address,
        len: u8,
        mnemonic: String,
        operands_text: String,
        ops: Vec<PcodeInst>,
    ) -> DecodedInst {
        DecodedInst {
            addr,
            len,
            mnemonic,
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
                let s =
                    txt(&|| format!("{},{}({})", REG_NAMES[rd], fmt_shex(imm_i), REG_NAMES[rs1]));
                Some(self.finish(addr, 4, exec_only, mnem, s, ops))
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
                let s =
                    txt(&|| format!("{},{}({})", REG_NAMES[rs2], fmt_shex(off), REG_NAMES[rs1]));
                Some(self.finish(addr, 4, exec_only, mnem, s, ops))
            }
            // OP-IMM (64-bit)
            0x13 => {
                if w == 0x0000_0013 {
                    return Some(self.finish(addr, 4, exec_only, "nop", String::new(), Vec::new()));
                }
                if rd == 0 {
                    return None;
                }
                let fmt_ri = || format!("{},{},{}", REG_NAMES[rd], REG_NAMES[rs1], fmt_shex(imm_i));
                let fmt_rr = || format!("{},{}", REG_NAMES[rd], REG_NAMES[rs1]);
                let imm_vn = self.c(imm_i as u64, 8);
                match f3 {
                    0 if imm_i == 0 => {
                        let ops = vec![op_copy(self.x[rd], self.reg(rs1))];
                        Some(self.finish(addr, 4, exec_only, "mv", txt(&fmt_rr), ops))
                    }
                    0 if rs1 == 0 => {
                        let s = txt(&|| format!("{},{}", REG_NAMES[rd], fmt_shex(imm_i)));
                        let ops = vec![op_copy(self.x[rd], imm_vn)];
                        Some(self.finish(addr, 4, exec_only, "li", s, ops))
                    }
                    0 => {
                        let ops = vec![op_bin(PcodeOp::IntAdd, self.x[rd], self.reg(rs1), imm_vn)];
                        Some(self.finish(addr, 4, exec_only, "addi", txt(&fmt_ri), ops))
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
                        Some(self.finish(addr, 4, exec_only, mnem, txt(&fmt_ri), ops))
                    }
                    4 if imm_i == -1 => {
                        let ops = vec![op_un(PcodeOp::IntNegate, self.x[rd], self.reg(rs1))];
                        Some(self.finish(addr, 4, exec_only, "not", txt(&fmt_rr), ops))
                    }
                    4 | 6 | 7 => {
                        let (mnem, op) = match f3 {
                            4 => ("xori", PcodeOp::IntXor),
                            6 => ("ori", PcodeOp::IntOr),
                            _ => ("andi", PcodeOp::IntAnd),
                        };
                        let ops = vec![op_bin(op, self.x[rd], self.reg(rs1), imm_vn)];
                        Some(self.finish(addr, 4, exec_only, mnem, txt(&fmt_ri), ops))
                    }
                    1 | 5 => {
                        let sh = u64::from((w >> 20) & 0x3f);
                        let (mnem, op) = match (f3, w >> 26) {
                            (1, 0) => ("slli", PcodeOp::IntLeft),
                            (5, 0) => ("srli", PcodeOp::IntRight),
                            (5, 0x10) => ("srai", PcodeOp::IntSRight),
                            _ => return None,
                        };
                        let s = txt(&|| format!("{},{},{sh:#x}", REG_NAMES[rd], REG_NAMES[rs1]));
                        let ops = vec![op_bin(op, self.x[rd], self.reg(rs1), self.c(sh, 8))];
                        Some(self.finish(addr, 4, exec_only, mnem, s, ops))
                    }
                    _ => None,
                }
            }
            // OP-IMM-32 (64-bit)
            0x1b if rd != 0 => match (f3, f7) {
                (0, _) => {
                    let (t0, t1) = (self.u(0, 8), self.u(1, 4));
                    let (mnem, s) = if imm_i == 0 {
                        (
                            "sext.w",
                            txt(&|| format!("{},{}", REG_NAMES[rd], REG_NAMES[rs1])),
                        )
                    } else {
                        let t = txt(&|| {
                            format!("{},{},{}", REG_NAMES[rd], REG_NAMES[rs1], fmt_shex(imm_i))
                        });
                        ("addiw", t)
                    };
                    let ops = vec![
                        op_bin(PcodeOp::IntAdd, t0, self.reg(rs1), self.c(imm_i as u64, 8)),
                        self.subpiece(t1, t0, 0),
                        op_un(PcodeOp::IntSExt, self.x[rd], t1),
                    ];
                    Some(self.finish(addr, 4, exec_only, mnem, s, ops))
                }
                (1, 0) | (5, 0) | (5, 0x20) => {
                    let sh = rs2 as u64;
                    let (mnem, op) = match (f3, f7) {
                        (1, 0) => ("slliw", PcodeOp::IntLeft),
                        (5, 0) => ("srliw", PcodeOp::IntRight),
                        _ => ("sraiw", PcodeOp::IntSRight),
                    };
                    let (a, r) = (self.u(0, 4), self.u(1, 4));
                    let ops = vec![
                        self.subpiece(a, self.reg(rs1), 0),
                        op_bin(op, r, a, self.c(sh, 8)),
                        op_un(PcodeOp::IntSExt, self.x[rd], r),
                    ];
                    let s = txt(&|| format!("{},{},{sh:#x}", REG_NAMES[rd], REG_NAMES[rs1]));
                    Some(self.finish(addr, 4, exec_only, mnem, s, ops))
                }
                _ => None,
            },
            // MISC-MEM (`fence` / `fence.i`, excluding `Zihintpause` `0x0100_000f`)
            0x0f => self.decode_misc_mem(addr, w, exec_only),
            // ATOMIC (`lr.{w,d}`, `sc.{w,d}`, `amo*.{w,d}`)
            0x2f => self.decode_amo(addr, w, exec_only),
            // SYSTEM (`csr*`, `ecall`, `ebreak`, `wfi`, `sret`, `mret`, `sfence.vma`)
            0x73 => self.decode_system(addr, w, exec_only),
            // OP (64-bit, incl. RV64M `mul*`/`div*`/`rem*`)
            0x33 if rd != 0 => self.decode_op64(addr, w, exec_only),
            // OP-32 (64-bit, incl. RV64M `mulw`/`div*w`/`rem*w`)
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
            (1..=3, 1) => {
                let (m, op_a, op_b) = match f3 {
                    1 => ("mulh", PcodeOp::IntSExt, PcodeOp::IntSExt),
                    2 => ("mulhsu", PcodeOp::IntSExt, PcodeOp::IntZExt),
                    _ => ("mulhu", PcodeOp::IntZExt, PcodeOp::IntZExt),
                };
                let a16 = self.u(0, 16);
                let b16 = self.u(1, 16);
                let p16 = self.u(2, 16);
                Some(txt(
                    m,
                    vec![
                        op_un(op_a, a16, a),
                        op_un(op_b, b16, b),
                        op_bin(PcodeOp::IntMult, p16, a16, b16),
                        self.subpiece(self.x[rd], p16, 8),
                    ],
                    false,
                ))
            }
            (4..=7, 1) => {
                let (m, op, adj) = match f3 {
                    4 => ("div", PcodeOp::IntSDiv, self.c(u64::MAX, 8)),
                    5 => ("divu", PcodeOp::IntDiv, self.c(u64::MAX, 8)),
                    6 => ("rem", PcodeOp::IntSRem, a),
                    _ => ("remu", PcodeOp::IntRem, a),
                };
                let nz = self.u(0, 1);
                Some(txt(
                    m,
                    vec![
                        op_bin(PcodeOp::IntNotEqual, nz, b, self.c(0, 8)),
                        op_cbranch(self.c(3, 4), nz),
                        op_copy(self.x[rd], adj),
                        op_ctrl(
                            PcodeOp::Branch,
                            ram_vn(self.ram_sp, addr.offset.wrapping_add(4), 8),
                        ),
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
            (4..=7, 1) => {
                let (m, op, is_rem) = match f3 {
                    4 => ("divw", PcodeOp::IntSDiv, false),
                    5 => ("divuw", PcodeOp::IntDiv, false),
                    6 => ("remw", PcodeOp::IntSRem, true),
                    _ => ("remuw", PcodeOp::IntRem, true),
                };
                let adj = if is_rem {
                    let sa = self.u(3, 8);
                    ops.push(op_un(PcodeOp::IntSExt, sa, a));
                    sa
                } else {
                    self.c(u64::MAX, 8)
                };
                let nz = self.u(4, 1);
                ops.push(op_bin(PcodeOp::IntNotEqual, nz, b, self.c(0, 4)));
                ops.push(op_cbranch(self.c(3, 4), nz));
                ops.push(op_copy(self.x[rd], adj));
                ops.push(op_ctrl(
                    PcodeOp::Branch,
                    ram_vn(self.ram_sp, addr.offset.wrapping_add(4), 8),
                ));
                ops.push(op_bin(op, r, a, b));
                (m, false)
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

    fn decode_misc_mem(&self, addr: Address, w: u32, exec_only: bool) -> Option<DecodedInst> {
        if w == 0x0100_000f {
            return None; // Zihintpause `pause` handled by `riscv64_rva23.rs`
        }
        if (w & 0xf00f_ffff) == 0x0000_000f {
            let ops = vec![self.callother(self.sys_uops.fence?, &[])];
            let txt = if exec_only {
                String::new()
            } else {
                format!("{:#x},{:#x}", (w >> 24) & 0xf, (w >> 20) & 0xf)
            };
            return Some(self.finish(addr, 4, exec_only, "fence", txt, ops));
        }
        if w == 0x0000_100f {
            let ops = vec![self.callother(self.sys_uops.fence_i?, &[])];
            return Some(self.finish(addr, 4, exec_only, "fence.i", String::new(), ops));
        }
        None
    }

    fn decode_system(&self, addr: Address, w: u32, exec_only: bool) -> Option<DecodedInst> {
        let f3 = (w >> 12) & 7;
        let rd = ((w >> 7) & 0x1f) as usize;
        let rs1 = ((w >> 15) & 0x1f) as usize;
        if f3 == 0 {
            let simple = match w {
                0x0000_0073 => Some(("ecall", self.sys_uops.ecall?)),
                0x0010_0073 => Some(("ebreak", self.sys_uops.ebreak?)),
                0x1050_0073 => Some(("wfi", self.sys_uops.wfi?)),
                _ => None,
            };
            if let Some((mnem, uid)) = simple {
                let ops = vec![self.callother(uid, &[])];
                return Some(self.finish(addr, 4, exec_only, mnem, String::new(), ops));
            }
            if w == 0x1020_0073 || w == 0x3020_0073 {
                let (mnem, id) = if w == 0x1020_0073 {
                    ("sret", 0x141u64)
                } else {
                    ("mret", 0x341u64)
                };
                let epc = Varnode {
                    space: self.csreg_sp?,
                    offset: id * 8,
                    size: 8,
                };
                let ops = vec![op_ctrl(PcodeOp::Return, epc)];
                return Some(self.finish(addr, 4, exec_only, mnem, String::new(), ops));
            }
            if (w & 0xfe00_7fff) == 0x1200_0073 {
                let rs2 = ((w >> 20) & 0x1f) as usize;
                let ops = vec![
                    self.callother(self.sys_uops.sfence_vma?, &[self.reg(rs1), self.reg(rs2)]),
                ];
                let txt = if exec_only {
                    String::new()
                } else {
                    format!("{},{}", REG_NAMES[rs1], REG_NAMES[rs2])
                };
                return Some(self.finish(addr, 4, exec_only, "sfence.vma", txt, ops));
            }
            return None;
        }
        let csr = w >> 20;
        // Never shadow `unimp` (`0xc000_1073`), `f3 == 4`, FP CSRs, or RVV CSRs.
        if w == 0xc000_1073
            || f3 == 4
            || matches!(csr, 0x001..=0x003 | 0x008..=0x00f | 0xc20..=0xc22)
        {
            return None;
        }
        let csr_vn = Varnode {
            space: self.csreg_sp?,
            offset: u64::from(csr) * 8,
            size: 8,
        };
        let is_imm = f3 >= 5;
        let src = if is_imm {
            self.c(rs1 as u64, 8)
        } else {
            self.reg(rs1)
        };
        let (old, tmp) = (self.u(0, 8), self.u(1, 8));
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
        Some(self.finish(addr, 4, exec_only, mnem, txt, ops))
    }

    fn decode_amo(&self, addr: Address, w: u32, exec_only: bool) -> Option<DecodedInst> {
        let f3 = (w >> 12) & 7;
        if f3 != 2 && f3 != 3 {
            return None;
        }
        let is_64 = f3 == 3;
        let sz = if is_64 { 8u32 } else { 4u32 };
        let rd = ((w >> 7) & 0x1f) as usize;
        let rs1 = ((w >> 15) & 0x1f) as usize;
        let rs2 = ((w >> 20) & 0x1f) as usize;
        let f5 = w >> 27;
        let base_mnem = match f5 {
            0x00 => "amoadd",
            0x01 => "amoswap",
            0x02 if rs2 == 0 => "lr",
            0x03 => "sc",
            0x04 => "amoxor",
            0x08 => "amoor",
            0x0c => "amoand",
            0x10 => "amomin",
            0x14 => "amomax",
            0x18 => "amominu",
            0x1c => "amomaxu",
            _ => return None,
        };
        let next_pc = ram_vn(self.ram_sp, addr.offset.wrapping_add(4), 8);
        let mut ops = Vec::with_capacity(14);

        if f5 == 0x02 {
            let [res_addr, res_flag, res_len] = self.reserve?;
            let ea = self.reg(rs1);
            ops.push(op_copy(res_addr, ea));
            ops.push(op_copy(res_flag, self.c(1, 1)));
            ops.push(op_copy(res_len, self.c(u64::from(sz), 1)));
            let raw = if is_64 && rd != 0 {
                self.x[rd]
            } else {
                self.u(0, sz)
            };
            ops.push(op_load(self.const_sp, self.ram_sp, raw, ea));
            if !is_64 && rd != 0 {
                ops.push(op_un(PcodeOp::IntSExt, self.x[rd], raw));
            }
            let mnem = fmt_amo_mnem(exec_only, base_mnem, is_64, (w >> 25) & 3);
            let txt = if exec_only {
                String::new()
            } else {
                format!("{},({})", REG_NAMES[rd], REG_NAMES[rs1])
            };
            return Some(self.finish_owned(addr, 4, mnem, txt, ops));
        }

        let (tmprs1, tmprs2) = (self.u(0, 8), self.u(1, sz));
        ops.push(op_copy(tmprs1, self.reg(rs1)));
        ops.push(if is_64 {
            op_copy(tmprs2, self.reg(rs2))
        } else {
            self.subpiece(tmprs2, self.reg(rs2), 0)
        });

        if f5 == 0x03 {
            let [res_addr, res_flag, res_len] = self.reserve?;
            if rd != 0 {
                ops.push(op_copy(self.x[rd], self.c(1, 8)));
            }
            let (c1, c2, c12, c3, fail) = (
                self.u(2, 1),
                self.u(3, 1),
                self.u(4, 1),
                self.u(5, 1),
                self.u(6, 1),
            );
            ops.push(op_bin(PcodeOp::IntEqual, c1, res_flag, self.c(0, 1)));
            ops.push(op_bin(PcodeOp::IntNotEqual, c2, res_addr, tmprs1));
            ops.push(op_bin(PcodeOp::BoolOr, c12, c1, c2));
            ops.push(op_bin(
                PcodeOp::IntNotEqual,
                c3,
                res_len,
                self.c(u64::from(sz), 1),
            ));
            ops.push(op_bin(PcodeOp::BoolOr, fail, c12, c3));
            ops.push(op_cbranch(next_pc, fail));
            ops.push(op_store(self.const_sp, self.ram_sp, tmprs1, tmprs2));
            if rd != 0 {
                ops.push(op_copy(self.x[rd], self.c(0, 8)));
            }
            ops.push(op_copy(res_addr, self.c(0, 8)));
            ops.push(op_copy(res_flag, self.c(0, 1)));
            ops.push(op_copy(res_len, self.c(0, 1)));
        } else {
            let old = self.u(2, sz);
            ops.push(op_load(self.const_sp, self.ram_sp, old, tmprs1));
            if rd != 0 {
                ops.push(if is_64 {
                    op_copy(self.x[rd], old)
                } else {
                    op_un(PcodeOp::IntSExt, self.x[rd], old)
                });
            }
            match f5 {
                0x01 => ops.push(op_store(self.const_sp, self.ram_sp, tmprs1, tmprs2)),
                0x00 | 0x04 | 0x08 | 0x0c => {
                    let pop = match f5 {
                        0x00 => PcodeOp::IntAdd,
                        0x04 => PcodeOp::IntXor,
                        0x08 => PcodeOp::IntOr,
                        _ => PcodeOp::IntAnd,
                    };
                    ops.push(op_bin(pop, old, old, tmprs2));
                    ops.push(op_store(self.const_sp, self.ram_sp, tmprs1, old));
                }
                _ => {
                    let cond = self.u(3, 1);
                    let (cmp, lhs, rhs) = match f5 {
                        0x10 => (PcodeOp::IntSLessEqual, old, tmprs2),
                        0x14 => (PcodeOp::IntSLessEqual, tmprs2, old),
                        0x18 => (PcodeOp::IntLessEqual, old, tmprs2),
                        _ => (PcodeOp::IntLessEqual, tmprs2, old),
                    };
                    ops.push(op_bin(cmp, cond, lhs, rhs));
                    ops.push(op_cbranch(next_pc, cond));
                    ops.push(op_store(self.const_sp, self.ram_sp, tmprs1, tmprs2));
                }
            }
        }
        let mnem = fmt_amo_mnem(exec_only, base_mnem, is_64, (w >> 25) & 3);
        let txt = if exec_only {
            String::new()
        } else {
            format!("{},{},({})", REG_NAMES[rd], REG_NAMES[rs2], REG_NAMES[rs1])
        };
        Some(self.finish_owned(addr, 4, mnem, txt, ops))
    }
}

fn fmt_amo_mnem(exec_only: bool, base: &str, is_64: bool, aqrl: u32) -> String {
    if exec_only {
        return String::new();
    }
    let w = if is_64 { ".d" } else { ".w" };
    let ord = match aqrl {
        1 => ".rl",
        2 => ".aq",
        3 => ".aqrl",
        _ => "",
    };
    format!("{base}{w}{ord}")
}

#[inline]
pub(super) fn fmt_shex(v: i64) -> String {
    if v < 0 {
        format!("-{:#x}", v.unsigned_abs())
    } else {
        format!("{v:#x}")
    }
}

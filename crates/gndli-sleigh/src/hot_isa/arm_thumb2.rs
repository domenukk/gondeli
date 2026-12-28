//! Additional high-frequency Thumb-16 and Thumb-32 fast pre-decoders (`P2-13` / Wave 10).
//!
//! Strictly matches Ghidra 12.2 `ARM8_le.sla` outside IT blocks on length, `next_context`,
//! `context_commits`, display text, and flat P-Code semantics (including `mult_addr`,
//! `shift_carry`, and per-opcode `tmpNG`/`tmpZR`/`tmpCY`/`tmpOV` writes).

use gndli_core::{Address, Varnode};

use crate::context::ContextState;
use crate::hot_isa::{op_bin, op_copy, op_ctrl, op_load, op_store, op_un, ram_vn};
use crate::model::{DecodedInst, PcodeInst, PcodeOp, UserOpId};

use super::arm::{ArmHotTable, REG_NAMES};

const SP_IDX: usize = 13;
const LR_IDX: usize = 14;
const PC_IDX: usize = 15;
const WORD_BYTES: u64 = 4;
const PC_ALIGN_MASK: u32 = !3;
const SIGN_BIT_32: u64 = 0x8000_0000;

/// Expanded Thumb-2 12-bit modified immediate (`i:imm3:imm8`).
struct ThumbModImm {
    val: u32,
    /// `Some(bit)` when the rotated encoding sets `shift_carry = val >> 31`; `None` copies `CY`.
    carry_out: Option<u64>,
}

#[inline]
const fn expand_thumb_mod_imm(h1: u16, h2: u16) -> ThumbModImm {
    let i_bit = ((h1 >> 10) & 1) as u32;
    let imm3 = ((h2 >> 12) & 7) as u32;
    let imm8 = (h2 & 0xff) as u32;
    let ctrl = (i_bit << 3) | imm3;
    match ctrl {
        0 => ThumbModImm {
            val: imm8,
            carry_out: None,
        },
        1 => ThumbModImm {
            val: (imm8 << 16) | imm8,
            carry_out: None,
        },
        2 => ThumbModImm {
            val: (imm8 << 24) | (imm8 << 8),
            carry_out: None,
        },
        3 => ThumbModImm {
            val: (imm8 << 24) | (imm8 << 16) | (imm8 << 8) | imm8,
            carry_out: None,
        },
        _ => {
            let rot = (ctrl << 1) | (imm8 >> 7);
            let unrot = 0x80 | (imm8 & 0x7f);
            let val = unrot.rotate_right(rot);
            ThumbModImm {
                val,
                carry_out: Some((val >> 31) as u64),
            }
        }
    }
}

fn fmt_reg_list(mask: u16) -> String {
    let mut s = String::with_capacity(24);
    s.push('{');
    let mut first = true;
    for (i, name) in REG_NAMES.iter().enumerate() {
        if (mask & (1u16 << i)) != 0 {
            if !first {
                s.push(',');
            }
            first = false;
            s.push_str(name);
        }
    }
    s.push('}');
    s
}

#[inline]
fn mnem_owned(exec_only: bool, m: &'static str) -> String {
    if exec_only {
        String::new()
    } else {
        m.to_string()
    }
}

impl ArmHotTable {
    #[inline]
    fn emit_mod_imm_carry(&self, ops: &mut Vec<PcodeInst>, imm: &ThumbModImm) {
        match imm.carry_out {
            Some(bit) => ops.push(op_copy(self.shift_carry, self.c(bit, 1))),
            None => ops.push(op_copy(self.shift_carry, self.cy)),
        }
    }

    #[inline]
    fn emit_barrier(
        &self,
        addr: Address,
        ctx: ContextState,
        exec_only: bool,
        mnem: &'static str,
        uop: UserOpId,
        opt: u64,
    ) -> DecodedInst {
        let ops = vec![PcodeInst {
            op: PcodeOp::CallOther,
            output: None,
            inputs: vec![self.c(u64::from(uop.0), 4), self.c(opt, 1)],
            target_space: None,
            user_op: Some(uop),
        }];
        let txt = if exec_only {
            String::new()
        } else {
            format!("#{opt:#x}")
        };
        Self::finish(
            addr,
            4,
            ctx,
            exec_only,
            mnem_owned(exec_only, mnem),
            txt,
            ops,
        )
    }

    fn emit_pop_list(&self, mult_addr: Varnode, mask: u16) -> Vec<PcodeInst> {
        let count = mask.count_ones() as usize;
        let has_pc = (mask & (1u16 << PC_IDX)) != 0;
        let mut ops = Vec::with_capacity(2 + count * 2 + if has_pc { 7 } else { 0 });
        ops.push(op_copy(mult_addr, self.r[SP_IDX]));
        for i in 0..16usize {
            if (mask & (1u16 << i)) != 0 {
                ops.push(op_load(self.const_sp, self.ram_sp, self.r[i], mult_addr));
                ops.push(op_bin(
                    PcodeOp::IntAdd,
                    mult_addr,
                    mult_addr,
                    self.c(WORD_BYTES, 4),
                ));
            }
        }
        ops.push(op_copy(self.r[SP_IDX], mult_addr));
        if has_pc {
            self.emit_bx_write_pc(&mut ops, self.r[PC_IDX]);
            ops.push(op_ctrl(PcodeOp::Return, self.r[PC_IDX]));
        }
        ops
    }

    /// Extended Thumb-16 encodings: `ldr` literal, `blx Rm`, `push`, `pop`, `stmia`.
    pub(super) fn decode_thumb16_ext(
        &self,
        addr: Address,
        h: u16,
        ctx: ContextState,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let pc32 = addr.offset as u32;
        let op11 = h >> 11;

        // `ldr Rt, [pc, #imm8*4]` (`op11 == 0x09`)
        if op11 == 0x09 {
            let rt = usize::from((h >> 8) & 7);
            let imm = u32::from(h & 0xff) << 2;
            let lit = (pc32.wrapping_add(4) & PC_ALIGN_MASK).wrapping_add(imm);
            let ops = vec![op_copy(self.r[rt], ram_vn(self.ram_sp, u64::from(lit), 4))];
            let txt = if exec_only {
                String::new()
            } else {
                format!("{},[{lit:#x}]", REG_NAMES[rt])
            };
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                mnem_owned(exec_only, "ldr"),
                txt,
                ops,
            ));
        }

        // `blx Rm` (`0x4780..=0x47ff`, `bits[2:0] == 0`, `rm != 15`)
        if (h & 0xff87) == 0x4780 {
            let rm = usize::from((h >> 3) & 0xf);
            if rm == PC_IDX {
                return None;
            }
            let mut ops = Vec::with_capacity(8);
            self.emit_bx_write_pc(&mut ops, self.r[rm]);
            ops.push(op_copy(
                self.r[LR_IDX],
                self.c(u64::from(pc32.wrapping_add(2) | 1), 4),
            ));
            ops.push(op_ctrl(PcodeOp::CallInd, self.r[PC_IDX]));
            let txt = if exec_only {
                String::new()
            } else {
                REG_NAMES[rm].to_string()
            };
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                mnem_owned(exec_only, "blx"),
                txt,
                ops,
            ));
        }

        // `push {reglist[, lr]}` (`0xb400..=0xb5ff`)
        if (h & 0xfe00) == 0xb400 {
            let mult_addr = self.mult_addr?;
            let mask = (h & 0xff) | (((h >> 8) & 1) << LR_IDX);
            if mask == 0 {
                return None;
            }
            let mut ops = Vec::with_capacity(2 + (mask.count_ones() as usize) * 2);
            ops.push(op_copy(mult_addr, self.r[SP_IDX]));
            for i in (0..=LR_IDX).rev() {
                if (mask & (1u16 << i)) != 0 {
                    ops.push(op_bin(
                        PcodeOp::IntSub,
                        mult_addr,
                        mult_addr,
                        self.c(WORD_BYTES, 4),
                    ));
                    ops.push(op_store(self.const_sp, self.ram_sp, mult_addr, self.r[i]));
                }
            }
            ops.push(op_copy(self.r[SP_IDX], mult_addr));
            let txt = if exec_only {
                String::new()
            } else {
                fmt_reg_list(mask)
            };
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                mnem_owned(exec_only, "push"),
                txt,
                ops,
            ));
        }

        // `pop {reglist[, pc]}` (`0xbc00..=0xbdff`)
        if (h & 0xfe00) == 0xbc00 {
            let mult_addr = self.mult_addr?;
            let mask = (h & 0xff) | (((h >> 8) & 1) << PC_IDX);
            if mask == 0 {
                return None;
            }
            let ops = self.emit_pop_list(mult_addr, mask);
            let txt = if exec_only {
                String::new()
            } else {
                fmt_reg_list(mask)
            };
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                mnem_owned(exec_only, "pop"),
                txt,
                ops,
            ));
        }

        // `stmia Rn(!), {reglist}` (`op11 == 0x18`, `reglist != 0`)
        if op11 == 0x18 {
            let mult_addr = self.mult_addr?;
            let rn = usize::from((h >> 8) & 7);
            let mask = h & 0xff;
            if mask == 0 {
                return None;
            }
            let writeback = (mask & (1u16 << rn)) == 0;
            let mut ops = Vec::with_capacity(2 + (mask.count_ones() as usize) * 2);
            ops.push(op_copy(mult_addr, self.r[rn]));
            for i in 0..8usize {
                if (mask & (1u16 << i)) != 0 {
                    ops.push(op_store(self.const_sp, self.ram_sp, mult_addr, self.r[i]));
                    ops.push(op_bin(
                        PcodeOp::IntAdd,
                        mult_addr,
                        mult_addr,
                        self.c(WORD_BYTES, 4),
                    ));
                }
            }
            if writeback {
                ops.push(op_copy(self.r[rn], mult_addr));
            }
            let txt = if exec_only {
                String::new()
            } else {
                let bang = if writeback { "!" } else { "" };
                format!("{}{bang},{}", REG_NAMES[rn], fmt_reg_list(mask))
            };
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                mnem_owned(exec_only, "stmia"),
                txt,
                ops,
            ));
        }

        None
    }

    /// Extended Thumb-32 encodings: `push`/`pop.w`, `ldrd`/`strd`, barriers, `pldw`,
    /// `ldr.w`/`str.w` reg/imm8, `addw`/`subw`, modified-imm DP, and shifted-reg DP.
    pub(super) fn decode_thumb32_ext(
        &self,
        addr: Address,
        h1: u16,
        h2: u16,
        ctx: ContextState,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        // `push {reglist}` (`0xe92d`, `stmdb sp!, {...}`, no SP/PC, >= 2 regs)
        if h1 == 0xe92d {
            let mult_addr = self.mult_addr?;
            if (h2 & ((1 << SP_IDX) | (1 << PC_IDX))) != 0 || h2.count_ones() < 2 {
                return None;
            }
            // Match `ARM8_le.sla`: `mult_addr` ends at `new_sp - 4`.
            let mut ops = Vec::with_capacity(2 + (h2.count_ones() as usize) * 2);
            ops.push(op_bin(
                PcodeOp::IntSub,
                mult_addr,
                self.r[SP_IDX],
                self.c(WORD_BYTES, 4),
            ));
            for i in (0..=LR_IDX).rev() {
                if (h2 & (1u16 << i)) != 0 {
                    ops.push(op_store(self.const_sp, self.ram_sp, mult_addr, self.r[i]));
                    ops.push(op_bin(
                        PcodeOp::IntSub,
                        mult_addr,
                        mult_addr,
                        self.c(WORD_BYTES, 4),
                    ));
                }
            }
            ops.push(op_bin(
                PcodeOp::IntAdd,
                self.r[SP_IDX],
                mult_addr,
                self.c(WORD_BYTES, 4),
            ));
            let txt = if exec_only {
                String::new()
            } else {
                fmt_reg_list(h2)
            };
            return Some(Self::finish(
                addr,
                4,
                ctx,
                exec_only,
                mnem_owned(exec_only, "push"),
                txt,
                ops,
            ));
        }

        // `pop.w {reglist}` (`0xe8bd`, `ldmia sp!, {...}`, no SP, not both LR & PC, >= 2 regs)
        if h1 == 0xe8bd {
            let mult_addr = self.mult_addr?;
            let both_lr_pc =
                (h2 & ((1 << LR_IDX) | (1 << PC_IDX))) == ((1 << LR_IDX) | (1 << PC_IDX));
            if (h2 & (1 << SP_IDX)) != 0 || both_lr_pc || h2.count_ones() < 2 {
                return None;
            }
            let ops = self.emit_pop_list(mult_addr, h2);
            let txt = if exec_only {
                String::new()
            } else {
                fmt_reg_list(h2)
            };
            return Some(Self::finish(
                addr,
                4,
                ctx,
                exec_only,
                mnem_owned(exec_only, "pop.w"),
                txt,
                ops,
            ));
        }

        // `dsb` / `dmb` / `isb` (`0xf3bf 0x8f4x/5x/6x`; `0x8f44` is `pssbb` on ARMv8+)
        if h1 == 0xf3bf && (h2 & 0xff00) == 0x8f00 {
            return match (h2 >> 4) & 0xf {
                4 if h2 != 0x8f44 => Some(self.emit_barrier(
                    addr,
                    ctx,
                    exec_only,
                    "dsb",
                    self.uop_dsb?,
                    u64::from(h2 & 0xf),
                )),
                5 => Some(self.emit_barrier(
                    addr,
                    ctx,
                    exec_only,
                    "dmb",
                    self.uop_dmb?,
                    u64::from(h2 & 0x1f),
                )),
                6 => Some(self.emit_barrier(
                    addr,
                    ctx,
                    exec_only,
                    "isb",
                    self.uop_isb?,
                    u64::from(h2 & 0xf),
                )),
                _ => None,
            };
        }

        // `pldw Rn, #imm12` (`0xf8bx 0xfxxx`, `rn != 15`)
        if (h1 >> 4) == 0xf8b && (h2 >> 12) == 0xf {
            let rn = usize::from(h1 & 0xf);
            if rn == PC_IDX {
                return None;
            }
            let uop = self.uop_pldw?;
            let imm12 = u64::from(h2 & 0xfff);
            let ea = self.u(0, 4);
            let ops = vec![
                op_bin(PcodeOp::IntAdd, ea, self.r[rn], self.c(imm12, 4)),
                PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![self.c(u64::from(uop.0), 4), ea],
                    target_space: None,
                    user_op: Some(uop),
                },
            ];
            let txt = if exec_only {
                String::new()
            } else {
                format!("{},#{imm12:#x}", REG_NAMES[rn])
            };
            return Some(Self::finish(
                addr,
                4,
                ctx,
                exec_only,
                mnem_owned(exec_only, "pldw"),
                txt,
                ops,
            ));
        }

        // `ldrd` / `strd` immediate (`P=1`, `0xe94x/5x/6x/7x/cx/dx/ex/fx`)
        if (h1 & 0xff40) == 0xe940 {
            return self.decode_thumb32_ldrd_strd(addr, h1, h2, ctx, exec_only);
        }

        // `ldr.w`/`str.w` (and b/h) reg-offset, imm8, and single-reg `push.w`/`pop.w`
        if matches!(h1 >> 4, 0xf80..=0xf85) {
            return self.decode_thumb32_ldst_ext(addr, h1, h2, ctx, exec_only);
        }

        // `addw` / `subw` (`(h1 & 0xfb50) == 0xf200`, `h2` bit 15 == 0)
        if (h1 & 0xfbf0) == 0xf200 || (h1 & 0xfbf0) == 0xf2a0 {
            if (h2 & 0x8000) != 0 {
                return None;
            }
            let is_sub = (h1 & 0x00a0) == 0x00a0;
            let rn = usize::from(h1 & 0xf);
            let rd = usize::from((h2 >> 8) & 0xf);
            if rn == PC_IDX || rd == PC_IDX {
                return None;
            }
            let imm12 = (u64::from((h1 >> 10) & 1) << 11)
                | (u64::from((h2 >> 12) & 7) << 8)
                | u64::from(h2 & 0xff);
            let cv = self.c(imm12, 4);
            let mut ops = Vec::with_capacity(5);
            if is_sub {
                self.emit_subflags(&mut ops, self.r[rn], cv);
                ops.push(op_bin(PcodeOp::IntSub, self.r[rd], self.r[rn], cv));
            } else {
                self.emit_addflags(&mut ops, self.r[rn], cv);
                ops.push(op_bin(PcodeOp::IntAdd, self.r[rd], self.r[rn], cv));
            }
            self.emit_resflags(&mut ops, self.r[rd]);
            let txt = if exec_only {
                String::new()
            } else {
                format!("{},{},#{imm12:#x}", REG_NAMES[rd], REG_NAMES[rn])
            };
            let mnem = if is_sub { "subw" } else { "addw" };
            return Some(Self::finish(
                addr,
                4,
                ctx,
                exec_only,
                mnem_owned(exec_only, mnem),
                txt,
                ops,
            ));
        }

        // Data-processing (modified immediate): `(h1 & 0xfa00) == 0xf000 && (h2 & 0x8000) == 0`
        if (h1 & 0xfa00) == 0xf000 && (h2 & 0x8000) == 0 {
            return self.decode_thumb32_dp_imm(addr, h1, h2, ctx, exec_only);
        }

        // Data-processing (shifted register): `(h1 & 0xfe00) == 0xea00 && (h2 & 0x8000) == 0`
        if (h1 & 0xfe00) == 0xea00 && (h2 & 0x8000) == 0 {
            return self.decode_thumb32_dp_reg(addr, h1, h2, ctx, exec_only);
        }

        None
    }

    fn decode_thumb32_ldrd_strd(
        &self,
        addr: Address,
        h1: u16,
        h2: u16,
        ctx: ContextState,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let is_up = (h1 & 0x0080) != 0;
        let wb = (h1 & 0x0020) != 0;
        let is_load = (h1 & 0x0010) != 0;
        let rn = usize::from(h1 & 0xf);
        let rt = usize::from((h2 >> 12) & 0xf);
        let rt2 = usize::from((h2 >> 8) & 0xf);
        if rn == PC_IDX || rt >= PC_IDX || rt2 >= PC_IDX || rt == SP_IDX || rt2 == SP_IDX {
            return None;
        }
        if is_load && rt == rt2 {
            return None;
        }
        if wb && (rn == rt || rn == rt2) {
            return None;
        }
        let imm = u64::from(h2 & 0xff) << 2;
        if !is_up && imm == 0 {
            return None; // avoid `#-0x0` vs `#0x0` formatting ambiguity
        }
        let ea = self.u(0, 4);
        let ea2 = self.u(1, 4);
        let mut ops = Vec::with_capacity(5);
        let addr_op = if is_up {
            PcodeOp::IntAdd
        } else {
            PcodeOp::IntSub
        };
        ops.push(op_bin(addr_op, ea, self.r[rn], self.c(imm, 4)));
        if wb {
            ops.push(op_copy(self.r[rn], ea));
        }
        if is_load {
            ops.push(op_load(self.const_sp, self.ram_sp, self.r[rt], ea));
            ops.push(op_bin(PcodeOp::IntAdd, ea2, ea, self.c(WORD_BYTES, 4)));
            ops.push(op_load(self.const_sp, self.ram_sp, self.r[rt2], ea2));
        } else {
            ops.push(op_store(self.const_sp, self.ram_sp, ea, self.r[rt]));
            ops.push(op_bin(PcodeOp::IntAdd, ea2, ea, self.c(WORD_BYTES, 4)));
            ops.push(op_store(self.const_sp, self.ram_sp, ea2, self.r[rt2]));
        }
        let txt = if exec_only {
            String::new()
        } else {
            let sign = if is_up { "" } else { "-" };
            let bang = if wb { "!" } else { "" };
            format!(
                "{},{},[{},#{sign}{imm:#x}]{bang}",
                REG_NAMES[rt], REG_NAMES[rt2], REG_NAMES[rn]
            )
        };
        let mnem = if is_load { "ldrd" } else { "strd" };
        Some(Self::finish(
            addr,
            4,
            ctx,
            exec_only,
            mnem_owned(exec_only, mnem),
            txt,
            ops,
        ))
    }

    fn decode_thumb32_ldst_ext(
        &self,
        addr: Address,
        h1: u16,
        h2: u16,
        ctx: ContextState,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let h1_hi = h1 >> 4;
        let rn = usize::from(h1 & 0xf);
        let rt = usize::from((h2 >> 12) & 0xf);
        if rn == PC_IDX || rt == PC_IDX {
            return None;
        }
        // Single-register `push.w Rt` (`f84d xd04`) and `pop.w Rt` (`f85d xb04`).
        if h1 == 0xf84d && (h2 & 0x0fff) == 0x0d04 && rt != SP_IDX {
            let ops = vec![
                op_bin(
                    PcodeOp::IntSub,
                    self.r[SP_IDX],
                    self.r[SP_IDX],
                    self.c(WORD_BYTES, 4),
                ),
                op_store(self.const_sp, self.ram_sp, self.r[SP_IDX], self.r[rt]),
            ];
            let txt = if exec_only {
                String::new()
            } else {
                REG_NAMES[rt].to_string()
            };
            return Some(Self::finish(
                addr,
                4,
                ctx,
                exec_only,
                mnem_owned(exec_only, "push.w"),
                txt,
                ops,
            ));
        }
        if h1 == 0xf85d && (h2 & 0x0fff) == 0x0b04 && rt != SP_IDX {
            let ops = vec![
                op_load(self.const_sp, self.ram_sp, self.r[rt], self.r[SP_IDX]),
                op_bin(
                    PcodeOp::IntAdd,
                    self.r[SP_IDX],
                    self.r[SP_IDX],
                    self.c(WORD_BYTES, 4),
                ),
            ];
            let txt = if exec_only {
                String::new()
            } else {
                REG_NAMES[rt].to_string()
            };
            return Some(Self::finish(
                addr,
                4,
                ctx,
                exec_only,
                mnem_owned(exec_only, "pop.w"),
                txt,
                ops,
            ));
        }

        let (mnem, is_load, sz) = match h1_hi {
            0xf80 => ("strb.w", false, 1u32),
            0xf81 => ("ldrb.w", true, 1),
            0xf82 => ("strh.w", false, 2),
            0xf83 => ("ldrh.w", true, 2),
            0xf84 => ("str.w", false, 4),
            _ => ("ldr.w", true, 4),
        };
        if sz < 4 && rt == SP_IDX {
            return None;
        }

        // Register offset `[Rn, Rm{, lsl #imm2}]`
        if (h2 & 0x0fc0) == 0 {
            let rm = usize::from(h2 & 0xf);
            if rm == SP_IDX || rm == PC_IDX {
                return None;
            }
            let imm2 = u64::from((h2 >> 4) & 3);
            let ea = self.u(0, 4);
            let mut ops = Vec::with_capacity(5);
            if imm2 == 0 {
                ops.push(op_bin(PcodeOp::IntAdd, ea, self.r[rn], self.r[rm]));
            } else {
                let sh = self.u(2, 4);
                ops.push(op_bin(PcodeOp::IntLeft, sh, self.r[rm], self.c(imm2, 4)));
                ops.push(op_bin(PcodeOp::IntAdd, ea, self.r[rn], sh));
            }
            self.emit_mem_op(&mut ops, is_load, sz, self.r[rt], ea);
            let txt = if exec_only {
                String::new()
            } else if imm2 == 0 {
                format!("{},[{},{}]", REG_NAMES[rt], REG_NAMES[rn], REG_NAMES[rm])
            } else {
                format!(
                    "{},[{},{},lsl #{imm2:#x}]",
                    REG_NAMES[rt], REG_NAMES[rn], REG_NAMES[rm]
                )
            };
            return Some(Self::finish(
                addr,
                4,
                ctx,
                exec_only,
                mnem_owned(exec_only, mnem),
                txt,
                ops,
            ));
        }

        // Immediate 8-bit (`P, U, W`): skip `P=1,U=1,W=0` (unprivileged `ldrt`/`strt`) and `P=0,W=0`.
        if (h2 & 0x0800) == 0 {
            return None;
        }
        let p = (h2 & 0x0400) != 0;
        let u = (h2 & 0x0200) != 0;
        let w = (h2 & 0x0100) != 0;
        if (!p && !w) || (p && u && !w) || (w && rn == rt) {
            return None;
        }
        let imm8 = u64::from(h2 & 0xff);
        if !u && imm8 == 0 {
            return None;
        }
        let ea = self.u(0, 4);
        let addr_op = if u { PcodeOp::IntAdd } else { PcodeOp::IntSub };
        let mut ops = Vec::with_capacity(5);
        if p {
            ops.push(op_bin(addr_op, ea, self.r[rn], self.c(imm8, 4)));
            if w {
                ops.push(op_copy(self.r[rn], ea));
            }
        } else {
            ops.push(op_copy(ea, self.r[rn]));
            ops.push(op_bin(addr_op, self.r[rn], self.r[rn], self.c(imm8, 4)));
        }
        self.emit_mem_op(&mut ops, is_load, sz, self.r[rt], ea);
        let txt = if exec_only {
            String::new()
        } else {
            let sign = if u { "" } else { "-" };
            if p {
                let bang = if w { "!" } else { "" };
                format!(
                    "{},[{},#{sign}{imm8:#x}]{bang}",
                    REG_NAMES[rt], REG_NAMES[rn]
                )
            } else {
                format!("{},[{}],#{sign}{imm8:#x}", REG_NAMES[rt], REG_NAMES[rn])
            }
        };
        // Ghidra 12.2 `ARM8_le.sla` formats `0xf82x` imm8 forms as `strh` (without `.w`).
        let imm_mnem = if h1_hi == 0xf82 { "strh" } else { mnem };
        Some(Self::finish(
            addr,
            4,
            ctx,
            exec_only,
            mnem_owned(exec_only, imm_mnem),
            txt,
            ops,
        ))
    }

    fn decode_thumb32_dp_imm(
        &self,
        addr: Address,
        h1: u16,
        h2: u16,
        ctx: ContextState,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let op = (h1 >> 5) & 0xf;
        let s = (h1 & 0x0010) != 0;
        let rn = usize::from(h1 & 0xf);
        let rd = usize::from((h2 >> 8) & 0xf);
        let imm = expand_thumb_mod_imm(h1, h2);
        let cv = self.c(u64::from(imm.val), 4);
        let mut ops = Vec::with_capacity(11);

        let (mnem, two_op_reg) = match op {
            0 if rd == PC_IDX && s && rn != PC_IDX && rn != SP_IDX => {
                self.emit_mod_imm_carry(&mut ops, &imm);
                let tmp = self.u(0, 4);
                ops.push(op_bin(PcodeOp::IntAnd, tmp, self.r[rn], cv));
                ops.push(op_bin(PcodeOp::IntEqual, self.zr, tmp, self.c(0, 4)));
                ops.push(op_bin(PcodeOp::IntSLess, self.ng, tmp, self.c(0, 4)));
                ops.push(op_copy(self.cy, self.shift_carry));
                ("tst", Some(rn))
            }
            0 if rd != PC_IDX && rd != SP_IDX && rn != PC_IDX && rn != SP_IDX => {
                self.emit_mod_imm_carry(&mut ops, &imm);
                ops.push(op_bin(PcodeOp::IntAnd, self.r[rd], self.r[rn], cv));
                self.emit_resflags(&mut ops, self.r[rd]);
                if s {
                    self.emit_commit_zn(&mut ops);
                }
                (if s { "ands" } else { "and" }, None)
            }
            1 if rd != PC_IDX && rd != SP_IDX && rn != PC_IDX && rn != SP_IDX => {
                self.emit_mod_imm_carry(&mut ops, &imm);
                ops.push(op_bin(
                    PcodeOp::IntAnd,
                    self.r[rd],
                    self.r[rn],
                    self.c(u64::from(!imm.val), 4),
                ));
                self.emit_resflags(&mut ops, self.r[rd]);
                if s {
                    self.emit_commit_zn(&mut ops);
                }
                (if s { "bics" } else { "bic" }, None)
            }
            2 if rn == PC_IDX && rd != PC_IDX && rd != SP_IDX => {
                self.emit_mod_imm_carry(&mut ops, &imm);
                ops.push(op_copy(self.r[rd], cv));
                self.emit_resflags(&mut ops, self.r[rd]);
                if s {
                    self.emit_commit_zn(&mut ops);
                }
                (if s { "movs.w" } else { "mov.w" }, Some(rd))
            }
            2 if rn != PC_IDX && rn != SP_IDX && rd != PC_IDX && rd != SP_IDX => {
                self.emit_mod_imm_carry(&mut ops, &imm);
                ops.push(op_bin(PcodeOp::IntOr, self.r[rd], self.r[rn], cv));
                ops.push(op_copy(self.tmp_cy, self.shift_carry));
                ops.push(op_copy(self.tmp_ov, self.ov));
                self.emit_resflags(&mut ops, self.r[rd]);
                if s {
                    self.emit_commit_czno(&mut ops);
                }
                (if s { "orrs" } else { "orr" }, None)
            }
            3 if rn == PC_IDX && rd != PC_IDX && rd != SP_IDX => {
                self.emit_mod_imm_carry(&mut ops, &imm);
                ops.push(op_copy(self.r[rd], self.c(u64::from(!imm.val), 4)));
                self.emit_resflags(&mut ops, self.r[rd]);
                if s {
                    self.emit_commit_zn(&mut ops);
                }
                (if s { "mvns" } else { "mvn" }, Some(rd))
            }
            3 if rn != PC_IDX && rn != SP_IDX && rd != PC_IDX && rd != SP_IDX => {
                self.emit_mod_imm_carry(&mut ops, &imm);
                ops.push(op_bin(
                    PcodeOp::IntOr,
                    self.r[rd],
                    self.r[rn],
                    self.c(u64::from(!imm.val), 4),
                ));
                ops.push(op_copy(self.tmp_cy, self.shift_carry));
                ops.push(op_copy(self.tmp_ov, self.ov));
                self.emit_resflags(&mut ops, self.r[rd]);
                if s {
                    self.emit_commit_czno(&mut ops);
                }
                (if s { "orns" } else { "orn" }, None)
            }
            4 if rd == PC_IDX && s && rn != PC_IDX && rn != SP_IDX => {
                self.emit_mod_imm_carry(&mut ops, &imm);
                let tmp = self.u(0, 4);
                ops.push(op_bin(PcodeOp::IntXor, tmp, self.r[rn], cv));
                ops.push(op_bin(PcodeOp::IntEqual, self.zr, tmp, self.c(0, 4)));
                ops.push(op_bin(PcodeOp::IntSLess, self.ng, tmp, self.c(0, 4)));
                ops.push(op_copy(self.cy, self.shift_carry));
                ("teq", Some(rn))
            }
            4 if rd != PC_IDX && rd != SP_IDX && rn != PC_IDX && rn != SP_IDX => {
                self.emit_mod_imm_carry(&mut ops, &imm);
                ops.push(op_bin(PcodeOp::IntXor, self.r[rd], self.r[rn], cv));
                ops.push(op_copy(self.tmp_cy, self.shift_carry));
                ops.push(op_copy(self.tmp_ov, self.ov));
                self.emit_resflags(&mut ops, self.r[rd]);
                if s {
                    self.emit_commit_czno(&mut ops);
                }
                (if s { "eors" } else { "eor" }, None)
            }
            8 if rd == PC_IDX && s && rn != PC_IDX && rn != SP_IDX => {
                self.emit_mod_imm_carry(&mut ops, &imm);
                let tmp = self.u(0, 4);
                self.emit_addflags(&mut ops, self.r[rn], cv);
                ops.push(op_bin(PcodeOp::IntAdd, tmp, self.r[rn], cv));
                self.emit_resflags(&mut ops, tmp);
                self.emit_commit_czno(&mut ops);
                ("cmn", Some(rn))
            }
            8 if rd != PC_IDX && rn != PC_IDX => {
                self.emit_mod_imm_carry(&mut ops, &imm);
                self.emit_addflags(&mut ops, self.r[rn], cv);
                ops.push(op_bin(PcodeOp::IntAdd, self.r[rd], self.r[rn], cv));
                self.emit_resflags(&mut ops, self.r[rd]);
                if s {
                    self.emit_commit_czno(&mut ops);
                }
                (if s { "adds.w" } else { "add.w" }, None)
            }
            13 if rd == PC_IDX && s && rn != PC_IDX => {
                self.emit_mod_imm_carry(&mut ops, &imm);
                let tmp = self.u(0, 4);
                self.emit_subflags(&mut ops, self.r[rn], cv);
                ops.push(op_bin(PcodeOp::IntSub, tmp, self.r[rn], cv));
                self.emit_resflags(&mut ops, tmp);
                self.emit_commit_czno(&mut ops);
                ("cmp.w", Some(rn))
            }
            13 if rd != PC_IDX && rn != PC_IDX => {
                self.emit_mod_imm_carry(&mut ops, &imm);
                self.emit_subflags(&mut ops, self.r[rn], cv);
                ops.push(op_bin(PcodeOp::IntSub, self.r[rd], self.r[rn], cv));
                self.emit_resflags(&mut ops, self.r[rd]);
                if s {
                    self.emit_commit_czno(&mut ops);
                }
                (if s { "subs.w" } else { "sub.w" }, None)
            }
            14 if rd != PC_IDX && rd != SP_IDX && rn != PC_IDX && rn != SP_IDX => {
                self.emit_mod_imm_carry(&mut ops, &imm);
                self.emit_subflags(&mut ops, cv, self.r[rn]);
                ops.push(op_bin(PcodeOp::IntSub, self.r[rd], cv, self.r[rn]));
                self.emit_resflags(&mut ops, self.r[rd]);
                if s {
                    self.emit_commit_czno(&mut ops);
                }
                (if s { "rsbs.w" } else { "rsb.w" }, None)
            }
            _ => return None,
        };

        let txt = if exec_only {
            String::new()
        } else if let Some(r0) = two_op_reg {
            format!("{},#{:#x}", REG_NAMES[r0], imm.val)
        } else {
            format!("{},{},#{:#x}", REG_NAMES[rd], REG_NAMES[rn], imm.val)
        };
        Some(Self::finish(
            addr,
            4,
            ctx,
            exec_only,
            mnem_owned(exec_only, mnem),
            txt,
            ops,
        ))
    }

    fn decode_thumb32_dp_reg(
        &self,
        addr: Address,
        h1: u16,
        h2: u16,
        ctx: ContextState,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let op = (h1 >> 5) & 0xf;
        let s = (h1 & 0x0010) != 0;
        let rn = usize::from(h1 & 0xf);
        let rd = usize::from((h2 >> 8) & 0xf);
        let rm = usize::from(h2 & 0xf);
        let stype = (h2 >> 4) & 3;
        let imm5 = u32::from((((h2 >> 12) & 7) << 2) | ((h2 >> 6) & 3));
        if rm == SP_IDX || rm == PC_IDX {
            return None;
        }

        // `mov{s}.w Rd, Rm` and `lsl{s}.w Rd, Rm, #imm5` (`op == 2, rn == 15, stype == 0`)
        if op == 2 && rn == PC_IDX {
            if rd == SP_IDX || rd == PC_IDX || stype != 0 {
                return None;
            }
            if imm5 == 0 {
                let mut ops = Vec::with_capacity(5);
                ops.push(op_copy(self.r[rd], self.r[rm]));
                self.emit_resflags(&mut ops, self.r[rd]);
                if s {
                    self.emit_commit_zn(&mut ops);
                }
                let txt = if exec_only {
                    String::new()
                } else {
                    format!("{},{}", REG_NAMES[rd], REG_NAMES[rm])
                };
                return Some(Self::finish(
                    addr,
                    4,
                    ctx,
                    exec_only,
                    mnem_owned(exec_only, if s { "movs.w" } else { "mov.w" }),
                    txt,
                    ops,
                ));
            }
            let sh_t = self.u(0, 4);
            let bit = self.u(1, 4);
            let mut ops = Vec::with_capacity(9);
            ops.push(op_bin(
                PcodeOp::IntLeft,
                sh_t,
                self.r[rm],
                self.c(u64::from(imm5 - 1), 4),
            ));
            ops.push(op_bin(PcodeOp::IntAnd, bit, sh_t, self.c(SIGN_BIT_32, 4)));
            ops.push(op_bin(PcodeOp::IntNotEqual, self.tmp_cy, bit, self.c(0, 4)));
            ops.push(op_bin(
                PcodeOp::IntLeft,
                self.r[rd],
                self.r[rm],
                self.c(u64::from(imm5), 4),
            ));
            self.emit_resflags(&mut ops, self.r[rd]);
            if s {
                ops.push(op_copy(self.cy, self.tmp_cy));
                self.emit_commit_zn(&mut ops);
            }
            let txt = if exec_only {
                String::new()
            } else {
                format!("{},{},#{imm5:#x}", REG_NAMES[rd], REG_NAMES[rm])
            };
            return Some(Self::finish(
                addr,
                4,
                ctx,
                exec_only,
                mnem_owned(exec_only, if s { "lsls.w" } else { "lsl.w" }),
                txt,
                ops,
            ));
        }

        // Only LSL (0..=31), LSR (1..=31), ASR (1..=31); leave ROR/RRX/shift-by-32 to SLEIGH.
        if stype == 3 || (stype != 0 && imm5 == 0) {
            return None;
        }
        let mut ops = Vec::with_capacity(14);
        let rhs = if imm5 == 0 {
            ops.push(op_copy(self.shift_carry, self.cy));
            self.r[rm]
        } else {
            let ct = self.u(0, 4);
            let cb = self.u(1, 4);
            let out = self.u(2, 4);
            let (c_shift, pop) = match stype {
                0 => (32 - imm5, PcodeOp::IntLeft),
                1 => (imm5 - 1, PcodeOp::IntRight),
                _ => (imm5 - 1, PcodeOp::IntSRight),
            };
            ops.push(op_bin(
                PcodeOp::IntRight,
                ct,
                self.r[rm],
                self.c(u64::from(c_shift), 4),
            ));
            ops.push(op_bin(PcodeOp::IntAnd, cb, ct, self.c(1, 4)));
            ops.push(PcodeInst {
                op: PcodeOp::SubPiece,
                output: Some(self.shift_carry),
                inputs: vec![cb, self.c(0, 4)],
                target_space: None,
                user_op: None,
            });
            ops.push(op_bin(pop, out, self.r[rm], self.c(u64::from(imm5), 4)));
            out
        };

        let (mnem, two_op_reg) = match op {
            0 if rd != PC_IDX && rd != SP_IDX && rn != PC_IDX && rn != SP_IDX => {
                ops.push(op_bin(PcodeOp::IntAnd, self.r[rd], self.r[rn], rhs));
                self.emit_resflags(&mut ops, self.r[rd]);
                if s {
                    self.emit_commit_zn(&mut ops);
                }
                (if s { "ands.w" } else { "and.w" }, None)
            }
            1 if rd != PC_IDX && rd != SP_IDX && rn != PC_IDX && rn != SP_IDX => {
                let inv = self.u(3, 4);
                ops.push(op_un(PcodeOp::IntNegate, inv, rhs));
                ops.push(op_bin(PcodeOp::IntAnd, self.r[rd], self.r[rn], inv));
                ops.push(op_copy(self.tmp_cy, self.shift_carry));
                ops.push(op_copy(self.tmp_ov, self.ov));
                self.emit_resflags(&mut ops, self.r[rd]);
                if s {
                    self.emit_commit_czno(&mut ops);
                }
                (if s { "bics.w" } else { "bic.w" }, None)
            }
            2 if rd != PC_IDX && rd != SP_IDX && rn != PC_IDX && rn != SP_IDX => {
                ops.push(op_bin(PcodeOp::IntOr, self.r[rd], self.r[rn], rhs));
                ops.push(op_copy(self.tmp_cy, self.shift_carry));
                ops.push(op_copy(self.tmp_ov, self.ov));
                self.emit_resflags(&mut ops, self.r[rd]);
                if s {
                    self.emit_commit_czno(&mut ops);
                }
                (if s { "orrs.w" } else { "orr.w" }, None)
            }
            3 if rn == PC_IDX && rd != PC_IDX && rd != SP_IDX => {
                ops.push(op_un(PcodeOp::IntNegate, self.r[rd], rhs));
                self.emit_resflags(&mut ops, self.r[rd]);
                if s {
                    self.emit_commit_zn(&mut ops);
                }
                (if s { "mvns.w" } else { "mvn.w" }, Some(rd))
            }
            4 if rd != PC_IDX && rd != SP_IDX && rn != PC_IDX && rn != SP_IDX => {
                ops.push(op_bin(PcodeOp::IntXor, self.r[rd], self.r[rn], rhs));
                ops.push(op_copy(self.tmp_cy, self.shift_carry));
                ops.push(op_copy(self.tmp_ov, self.ov));
                self.emit_resflags(&mut ops, self.r[rd]);
                if s {
                    self.emit_commit_czno(&mut ops);
                }
                (if s { "eors.w" } else { "eor.w" }, None)
            }
            8 if rd != PC_IDX && rn != PC_IDX => {
                self.emit_addflags(&mut ops, self.r[rn], rhs);
                ops.push(op_bin(PcodeOp::IntAdd, self.r[rd], self.r[rn], rhs));
                self.emit_resflags(&mut ops, self.r[rd]);
                if s {
                    self.emit_commit_czno(&mut ops);
                }
                (if s { "adds.w" } else { "add.w" }, None)
            }
            13 if rd == PC_IDX && s && rn != PC_IDX => {
                let tmp = self.u(3, 4);
                self.emit_subflags(&mut ops, self.r[rn], rhs);
                ops.push(op_bin(PcodeOp::IntSub, tmp, self.r[rn], rhs));
                self.emit_resflags(&mut ops, tmp);
                self.emit_commit_czno(&mut ops);
                ("cmp.w", Some(rn))
            }
            13 if rd != PC_IDX && rn != PC_IDX => {
                self.emit_subflags(&mut ops, self.r[rn], rhs);
                ops.push(op_bin(PcodeOp::IntSub, self.r[rd], self.r[rn], rhs));
                self.emit_resflags(&mut ops, self.r[rd]);
                if s {
                    self.emit_commit_czno(&mut ops);
                }
                (if s { "subs.w" } else { "sub.w" }, None)
            }
            _ => return None,
        };

        let txt = if exec_only {
            String::new()
        } else {
            let sh_name = match stype {
                0 => "lsl",
                1 => "lsr",
                _ => "asr",
            };
            match (two_op_reg, imm5) {
                (Some(r0), 0) => format!("{},{}", REG_NAMES[r0], REG_NAMES[rm]),
                (Some(r0), _) => {
                    format!("{},{}, {sh_name} #{imm5:#x}", REG_NAMES[r0], REG_NAMES[rm])
                }
                (None, 0) => format!("{},{},{}", REG_NAMES[rd], REG_NAMES[rn], REG_NAMES[rm]),
                (None, _) => format!(
                    "{},{},{}, {sh_name} #{imm5:#x}",
                    REG_NAMES[rd], REG_NAMES[rn], REG_NAMES[rm]
                ),
            }
        };
        Some(Self::finish(
            addr,
            4,
            ctx,
            exec_only,
            mnem_owned(exec_only, mnem),
            txt,
            ops,
        ))
    }
}

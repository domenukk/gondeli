//! Fast pre-decoder for core 32-bit ARM and Thumb/Thumb-2 (little-endian, ARMv6T2/v7/v8)
//! instructions outside IT blocks (`itmode=0, cond_mask=0, LRset=0, REToverride=0, CALLoverride=0`).
//!
//! Every emitted instruction matches Ghidra 12.2 `ARM8_le.sla` on length, `next_context`,
//! `context_commits`, display text, and flat P-Code semantics (including `tmpNG`/`tmpZR`/
//! `tmpCY`/`tmpOV`, `shift_carry`, `TB`, and `setISAMode`).

use gndli_core::{Address, AddressSpaceId, Varnode};

use crate::context::ContextState;
use crate::hot_isa::{
    const_vn, op_bin, op_cbranch, op_copy, op_ctrl, op_load, op_store, op_un, ram_vn, uniq_vn,
};
use crate::isa::IsaInfo;
use crate::model::{DecodedInst, PcodeInst, PcodeOp, UserOpId};

pub(super) const REG_NAMES: [&str; 16] = [
    "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "sp", "lr",
    "pc",
];

pub(super) const COND_NAMES: [&str; 14] = [
    "eq", "ne", "cs", "cc", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le",
];

/// Pre-resolved ARM32/Thumb register varnodes for [`crate::hot_isa`].
#[derive(Clone, Debug)]
pub(crate) struct ArmHotTable {
    arm_ctx: ContextState,
    thumb_ctx: ContextState,
    pub(super) ram_sp: AddressSpaceId,
    pub(super) const_sp: AddressSpaceId,
    uniq_sp: AddressSpaceId,
    uniq_base: u64,
    pub(super) r: [Varnode; 16],
    pub(super) ng: Varnode,
    pub(super) zr: Varnode,
    pub(super) cy: Varnode,
    pub(super) ov: Varnode,
    pub(super) tmp_ng: Varnode,
    pub(super) tmp_zr: Varnode,
    pub(super) tmp_cy: Varnode,
    pub(super) tmp_ov: Varnode,
    pub(super) shift_carry: Varnode,
    pub(super) mult_addr: Option<Varnode>,
    tb: Varnode,
    uop_set_isa_mode: UserOpId,
    pub(super) uop_dmb: Option<UserOpId>,
    pub(super) uop_dsb: Option<UserOpId>,
    pub(super) uop_isb: Option<UserOpId>,
    pub(super) uop_pldw: Option<UserOpId>,
}

impl ArmHotTable {
    pub(crate) fn build(info: &IsaInfo) -> Option<Self> {
        // Require ARMv6T2/v7/v8 `itmode` + `cond_mask` so `CheckInIT_*` semantics match.
        let tmode = info.context_field("TMode")?;
        let _itmode = info.context_field("itmode")?;
        let _cond_mask = info.context_field("cond_mask")?;

        let mut arm_ctx = info.default_context;
        if arm_ctx.set(tmode, 0).is_err() {
            return None;
        }
        let mut thumb_ctx = info.default_context;
        if thumb_ctx.set(tmode, 1).is_err() {
            return None;
        }
        // Only activate when neither context carries active IT/override/noflow flags.
        for field_name in ["LRset", "REToverride", "CALLoverride", "TEEMode", "condit"] {
            if info.get_context_field(arm_ctx, field_name).unwrap_or(0) != 0 {
                return None;
            }
        }
        if arm_ctx.apply_noflow_clear(info.noflow_mask, info.default_context) != arm_ctx
            || thumb_ctx.apply_noflow_clear(info.noflow_mask, info.default_context) != thumb_ctx
        {
            return None;
        }

        let dummy = Varnode {
            space: info.register_space,
            offset: 0,
            size: 1,
        };
        let mut r = [dummy; 16];
        for i in 0..16 {
            let vn = info.registers.varnode_by_name(REG_NAMES[i])?;
            if vn.size != 4 {
                return None;
            }
            r[i] = vn;
        }
        let reg1 = |name: &str| -> Option<Varnode> {
            let vn = info.registers.varnode_by_name(name)?;
            (vn.size == 1).then_some(vn)
        };
        let find_uop = |name: &str| -> Option<UserOpId> {
            let idx = info.user_ops.iter().position(|n| n == name)?;
            match u32::try_from(idx) {
                Ok(id) => Some(UserOpId(id)),
                Err(_overflow) => None,
            }
        };
        let uop_set_isa_mode = find_uop("setISAMode")?;
        let mult_addr = info
            .registers
            .varnode_by_name("mult_addr")
            .filter(|vn| vn.size == 4);
        // `ARM.sinc` declares barrier userops unconditionally, while Thumb-2 `dmb`/`dsb`/`isb`
        // constructors require `VERSION_7` (absent on `ARM6_le.sla`). Gate on the spec-derived
        // ARMv7+ `d16`/`q0` registers (present on `v7`, `Cortex`, `v8`, `v8T`, `v8-m`, absent on
        // `v6`) so `from_sla_path` with custom language IDs stays sound; older/custom specs fall
        // back to SLEIGH.
        let has_v7_barriers = info.registers.varnode_by_name("d16").is_some()
            && info.registers.varnode_by_name("q0").is_some();
        let uniq_base = if info.unique_base == 0 {
            0x1000
        } else {
            (info.unique_base.wrapping_add(15)) & !15
        };

        Some(Self {
            arm_ctx,
            thumb_ctx,
            ram_sp: info.default_space,
            const_sp: info.const_space,
            uniq_sp: info.unique_space,
            uniq_base,
            r,
            ng: reg1("NG")?,
            zr: reg1("ZR")?,
            cy: reg1("CY")?,
            ov: reg1("OV")?,
            tmp_ng: reg1("tmpNG")?,
            tmp_zr: reg1("tmpZR")?,
            tmp_cy: reg1("tmpCY")?,
            tmp_ov: reg1("tmpOV")?,
            shift_carry: reg1("shift_carry")?,
            mult_addr,
            tb: reg1("TB")?,
            uop_set_isa_mode,
            uop_dmb: has_v7_barriers
                .then(|| find_uop("DataMemoryBarrier"))
                .flatten(),
            uop_dsb: has_v7_barriers
                .then(|| find_uop("DataSynchronizationBarrier"))
                .flatten(),
            uop_isb: has_v7_barriers
                .then(|| find_uop("InstructionSynchronizationBarrier"))
                .flatten(),
            uop_pldw: find_uop("HintPreloadDataForWrite"),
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
        if ctx == self.thumb_ctx {
            if bytes.len() < 2 {
                return None;
            }
            let h1 = u16::from_le_bytes([bytes[0], bytes[1]]);
            if matches!(h1 >> 11, 0x1d..=0x1f) {
                if bytes.len() < 4 {
                    return None;
                }
                let h2 = u16::from_le_bytes([bytes[2], bytes[3]]);
                return self
                    .decode_thumb32(addr, h1, h2, ctx, exec_only)
                    .or_else(|| self.decode_thumb32_ext(addr, h1, h2, ctx, exec_only));
            }
            return self
                .decode_thumb16(addr, h1, ctx, exec_only)
                .or_else(|| self.decode_thumb16_ext(addr, h1, ctx, exec_only));
        }
        if ctx == self.arm_ctx && bytes.len() >= 4 {
            let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            return self.decode_arm32(addr, word, ctx, exec_only);
        }
        None
    }

    #[inline]
    pub(super) const fn c(&self, v: u64, sz: u32) -> Varnode {
        const_vn(self.const_sp, v, sz)
    }

    #[inline]
    pub(super) const fn u(&self, slot: u64, sz: u32) -> Varnode {
        uniq_vn(self.uniq_sp, self.uniq_base, slot, sz)
    }

    #[inline]
    pub(super) fn finish(
        addr: Address,
        len: u8,
        ctx: ContextState,
        exec_only: bool,
        mnem: String,
        operands: String,
        ops: Vec<PcodeInst>,
    ) -> DecodedInst {
        DecodedInst {
            addr,
            len,
            mnemonic: if exec_only { String::new() } else { mnem },
            operands_text: if exec_only { String::new() } else { operands },
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn emit_resflags(&self, ops: &mut Vec<PcodeInst>, res: Varnode) {
        ops.push(op_bin(PcodeOp::IntSLess, self.tmp_ng, res, self.c(0, 4)));
        ops.push(op_bin(PcodeOp::IntEqual, self.tmp_zr, res, self.c(0, 4)));
    }

    #[inline]
    pub(super) fn emit_addflags(&self, ops: &mut Vec<PcodeInst>, a: Varnode, b: Varnode) {
        ops.push(op_bin(PcodeOp::IntCarry, self.tmp_cy, a, b));
        ops.push(op_bin(PcodeOp::IntSCarry, self.tmp_ov, a, b));
    }

    #[inline]
    pub(super) fn emit_subflags(&self, ops: &mut Vec<PcodeInst>, a: Varnode, b: Varnode) {
        ops.push(op_bin(PcodeOp::IntLessEqual, self.tmp_cy, b, a));
        ops.push(op_bin(PcodeOp::IntSBorrow, self.tmp_ov, a, b));
    }

    #[inline]
    pub(super) fn emit_commit_czno(&self, ops: &mut Vec<PcodeInst>) {
        ops.push(op_copy(self.cy, self.tmp_cy));
        ops.push(op_copy(self.zr, self.tmp_zr));
        ops.push(op_copy(self.ng, self.tmp_ng));
        ops.push(op_copy(self.ov, self.tmp_ov));
    }

    #[inline]
    pub(super) fn emit_commit_zn(&self, ops: &mut Vec<PcodeInst>) {
        ops.push(op_copy(self.zr, self.tmp_zr));
        ops.push(op_copy(self.ng, self.tmp_ng));
    }

    #[inline]
    pub(super) fn emit_set_thumb_mode(&self, ops: &mut Vec<PcodeInst>, val: Varnode) {
        ops.push(op_copy(self.tb, val));
        ops.push(PcodeInst {
            op: PcodeOp::CallOther,
            output: None,
            inputs: vec![self.c(u64::from(self.uop_set_isa_mode.0), 4), self.tb],
            target_space: None,
            user_op: Some(self.uop_set_isa_mode),
        });
    }

    pub(super) fn emit_bx_write_pc(&self, ops: &mut Vec<PcodeInst>, src: Varnode) {
        let bit0 = self.u(0, 4);
        let is_t = self.u(1, 1);
        let masked = self.u(2, 4);
        ops.push(op_bin(PcodeOp::IntAnd, bit0, src, self.c(1, 4)));
        ops.push(op_bin(PcodeOp::IntNotEqual, is_t, bit0, self.c(0, 4)));
        self.emit_set_thumb_mode(ops, is_t);
        ops.push(op_bin(PcodeOp::IntAnd, masked, src, self.c(0xffff_fffe, 4)));
        ops.push(op_copy(self.r[15], masked));
    }

    pub(super) fn emit_cond(&self, ops: &mut Vec<PcodeInst>, cc: usize, dst: Varnode) {
        let t = self.u(6, 1);
        match cc {
            0 => ops.push(op_copy(dst, self.zr)),
            1 => ops.push(op_un(PcodeOp::BoolNegate, dst, self.zr)),
            2 => ops.push(op_copy(dst, self.cy)),
            3 => ops.push(op_un(PcodeOp::BoolNegate, dst, self.cy)),
            4 => ops.push(op_copy(dst, self.ng)),
            5 => ops.push(op_un(PcodeOp::BoolNegate, dst, self.ng)),
            6 => ops.push(op_copy(dst, self.ov)),
            7 => ops.push(op_un(PcodeOp::BoolNegate, dst, self.ov)),
            8 => {
                ops.push(op_un(PcodeOp::BoolNegate, t, self.zr));
                ops.push(op_bin(PcodeOp::BoolAnd, dst, self.cy, t));
            }
            9 => {
                ops.push(op_un(PcodeOp::BoolNegate, t, self.cy));
                ops.push(op_bin(PcodeOp::BoolOr, dst, t, self.zr));
            }
            10 => ops.push(op_bin(PcodeOp::IntEqual, dst, self.ng, self.ov)),
            11 => ops.push(op_bin(PcodeOp::IntNotEqual, dst, self.ng, self.ov)),
            12 => {
                let nz = self.u(7, 1);
                ops.push(op_bin(PcodeOp::IntEqual, t, self.ng, self.ov));
                ops.push(op_un(PcodeOp::BoolNegate, nz, self.zr));
                ops.push(op_bin(PcodeOp::BoolAnd, dst, nz, t));
            }
            _ => {
                ops.push(op_bin(PcodeOp::IntNotEqual, t, self.ng, self.ov));
                ops.push(op_bin(PcodeOp::BoolOr, dst, self.zr, t));
            }
        }
    }

    fn emit_arm_cond_guard(&self, ops: &mut Vec<PcodeInst>, cond: usize, next_pc: u32) {
        if cond < 14 {
            let c = self.u(5, 1);
            let nc = self.u(4, 1);
            self.emit_cond(ops, cond, c);
            ops.push(op_un(PcodeOp::BoolNegate, nc, c));
            ops.push(op_cbranch(ram_vn(self.ram_sp, u64::from(next_pc), 4), nc));
        }
    }

    fn decode_arm32(
        &self,
        addr: Address,
        word: u32,
        ctx: ContextState,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let cond = ((word >> 28) & 0xf) as usize;
        if cond == 15 {
            return None; // unconditional extension space
        }
        let pc32 = addr.offset as u32;
        let next_pc = pc32.wrapping_add(4);
        let cond_sfx = if cond == 14 { "" } else { COND_NAMES[cond] };

        // `nop{cond}`
        if (word & 0x0fff_ffff) == 0x0320_f000 {
            return Some(Self::finish(
                addr,
                4,
                ctx,
                exec_only,
                format!("nop{cond_sfx}"),
                String::new(),
                Vec::new(),
            ));
        }

        // `b{cond}` / `bl{cond}`
        if ((word >> 25) & 7) == 5 {
            let is_bl = ((word >> 24) & 1) != 0;
            let raw24 = word & 0x00ff_ffff;
            if is_bl && raw24 == 0x00ff_ffff {
                return None;
            }
            let off = ((raw24 << 8) as i32 >> 6) as u32;
            let target = pc32.wrapping_add(8).wrapping_add(off);
            let target_vn = ram_vn(self.ram_sp, u64::from(target), 4);
            let mut ops = Vec::with_capacity(6);
            if is_bl {
                self.emit_arm_cond_guard(&mut ops, cond, next_pc);
                ops.push(op_copy(self.r[14], self.c(u64::from(next_pc), 4)));
                ops.push(op_ctrl(PcodeOp::Call, target_vn));
            } else if cond == 14 {
                ops.push(op_ctrl(PcodeOp::Branch, target_vn));
            } else {
                let c = self.u(5, 1);
                self.emit_cond(&mut ops, cond, c);
                ops.push(op_cbranch(target_vn, c));
            }
            return Some(Self::finish(
                addr,
                4,
                ctx,
                exec_only,
                format!("{}{cond_sfx}", if is_bl { "bl" } else { "b" }),
                if exec_only {
                    String::new()
                } else {
                    format!("{target:#x}")
                },
                ops,
            ));
        }

        // `bx{cond} rm` (`rm != 15`)
        if (word & 0x0fff_fff0) == 0x012f_ff10 {
            let rm = (word & 0xf) as usize;
            if rm == 15 {
                return None;
            }
            let mut ops = Vec::with_capacity(10);
            self.emit_arm_cond_guard(&mut ops, cond, next_pc);
            self.emit_bx_write_pc(&mut ops, self.r[rm]);
            let ctrl = if rm == 14 {
                PcodeOp::Return
            } else {
                PcodeOp::BranchInd
            };
            ops.push(op_ctrl(ctrl, self.r[15]));
            return Some(Self::finish(
                addr,
                4,
                ctx,
                exec_only,
                format!("bx{cond_sfx}"),
                if exec_only {
                    String::new()
                } else {
                    REG_NAMES[rm].to_string()
                },
                ops,
            ));
        }

        // `movw{cond}` / `movt{cond}` (`rd != 15`)
        let op20_27 = (word >> 20) & 0xff;
        if op20_27 == 0x30 || op20_27 == 0x34 {
            let is_top = op20_27 == 0x34;
            let rd = ((word >> 12) & 0xf) as usize;
            if rd == 15 {
                return None;
            }
            let val = u64::from(((word >> 4) & 0xf000) | (word & 0x0fff));
            let mut ops = Vec::with_capacity(6);
            self.emit_arm_cond_guard(&mut ops, cond, next_pc);
            if is_top {
                let lo = self.u(0, 4);
                ops.push(op_bin(PcodeOp::IntAnd, lo, self.r[rd], self.c(0xffff, 4)));
                ops.push(op_bin(PcodeOp::IntOr, self.r[rd], lo, self.c(val << 16, 4)));
            } else {
                ops.push(op_copy(self.r[rd], self.c(val, 4)));
            }
            return Some(Self::finish(
                addr,
                4,
                ctx,
                exec_only,
                format!("{}{cond_sfx}", if is_top { "movt" } else { "movw" }),
                if exec_only {
                    String::new()
                } else {
                    format!("{},#{val:#x}", REG_NAMES[rd])
                },
                ops,
            ));
        }

        // `ldr`/`str`/`ldrb`/`strb` immediate offset (`I=0, P=1, W=0, rn != 15, rd != 15`)
        if ((word >> 26) & 3) == 1 && (word & 0x0320_0000) == 0x0100_0000 {
            let is_byte = ((word >> 22) & 1) != 0;
            let is_load = ((word >> 20) & 1) != 0;
            let is_up = ((word >> 23) & 1) != 0;
            let rn = ((word >> 16) & 0xf) as usize;
            let rd = ((word >> 12) & 0xf) as usize;
            if rn == 15 || rd == 15 {
                return None;
            }
            let imm12 = i64::from(word & 0xfff);
            let off = if is_up { imm12 } else { -imm12 };
            let mut ops = Vec::with_capacity(8);
            self.emit_arm_cond_guard(&mut ops, cond, next_pc);
            let ea = self.u(0, 4);
            ops.push(op_bin(
                PcodeOp::IntAdd,
                ea,
                self.r[rn],
                self.c(u64::from(off as u32), 4),
            ));
            let sz = if is_byte { 1 } else { 4 };
            self.emit_mem_op(&mut ops, is_load, sz, self.r[rd], ea);
            let base = match (is_load, is_byte) {
                (true, false) => "ldr",
                (true, true) => "ldrb",
                (false, false) => "str",
                (false, true) => "strb",
            };
            let txt = if exec_only {
                String::new()
            } else if off < 0 {
                format!(
                    "{},[{},#-{:#x}]",
                    REG_NAMES[rd],
                    REG_NAMES[rn],
                    off.unsigned_abs()
                )
            } else {
                format!("{},[{},#{off:#x}]", REG_NAMES[rd], REG_NAMES[rn])
            };
            return Some(Self::finish(
                addr,
                4,
                ctx,
                exec_only,
                format!("{base}{cond_sfx}"),
                txt,
                ops,
            ));
        }

        // Data-processing: `and`/`eor`/`sub`/`add`/`cmp`/`orr`/`mov` (imm or unshifted reg)
        if ((word >> 26) & 3) == 0 {
            let is_imm = ((word >> 25) & 1) != 0;
            if !is_imm && (word & 0xff0) != 0 {
                return None;
            }
            let opc = (word >> 21) & 0xf;
            let set_flags = ((word >> 20) & 1) != 0;
            let rn = ((word >> 16) & 0xf) as usize;
            let rd = ((word >> 12) & 0xf) as usize;
            if rd == 15 {
                return None;
            }
            if !matches!(opc, 0 | 1 | 2 | 4 | 10 | 12 | 13) {
                return None;
            }
            if opc == 10 && (!set_flags || rd != 0) {
                return None; // cmp requires S=1, Rd=0
            }
            if opc == 13 && rn != 0 {
                return None; // mov requires Rn=0
            }
            if opc == 13 && !is_imm && rd == 14 && (word & 0xf) == 15 {
                return None; // `mov{s} lr, pc` emits `LRset=1` globalset
            }
            // Ghidra 12.2 ARMv6+ `cpy Rd, Rm` alias (`!is_imm && !set_flags && opc == 13`, no `shift_carry`/`tmp*`).
            if opc == 13 && !is_imm && !set_flags {
                let rm = (word & 0xf) as usize;
                if rd == 14 && rm == 15 {
                    return None; // `mov lr, pc` emits `LRset=1` globalset
                }
                let src = if rm == 15 {
                    self.c(u64::from(pc32.wrapping_add(8)), 4)
                } else {
                    self.r[rm]
                };
                let mut ops = Vec::with_capacity(5);
                self.emit_arm_cond_guard(&mut ops, cond, next_pc);
                ops.push(op_copy(self.r[rd], src));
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
                    format!("cpy{cond_sfx}"),
                    txt,
                    ops,
                ));
            }
            let mut ops = Vec::with_capacity(14);
            self.emit_arm_cond_guard(&mut ops, cond, next_pc);
            let lhs = if rn == 15 {
                self.c(u64::from(pc32.wrapping_add(8)), 4)
            } else {
                self.r[rn]
            };
            let (rhs, rhs_txt) = if is_imm {
                let rot = ((word >> 8) & 0xf) * 2;
                let imm8 = word & 0xff;
                let val = imm8.rotate_right(rot);
                if rot == 0 {
                    ops.push(op_copy(self.shift_carry, self.cy));
                } else {
                    ops.push(op_copy(self.shift_carry, self.c(u64::from(val >> 31), 1)));
                }
                let s = if exec_only {
                    String::new()
                } else {
                    format!("#{val:#x}")
                };
                (self.c(u64::from(val), 4), s)
            } else {
                let rm = (word & 0xf) as usize;
                ops.push(op_copy(self.shift_carry, self.cy));
                let vn = if rm == 15 {
                    self.c(u64::from(pc32.wrapping_add(8)), 4)
                } else {
                    self.r[rm]
                };
                (
                    vn,
                    if exec_only {
                        String::new()
                    } else {
                        REG_NAMES[rm].to_string()
                    },
                )
            };
            let (base_mnem, is_cmp, is_mov) = match opc {
                0 | 1 | 12 | 13 => {
                    let res = self.r[rd];
                    match opc {
                        0 => ops.push(op_bin(PcodeOp::IntAnd, res, lhs, rhs)),
                        1 => ops.push(op_bin(PcodeOp::IntXor, res, lhs, rhs)),
                        12 => ops.push(op_bin(PcodeOp::IntOr, res, lhs, rhs)),
                        _ => ops.push(op_copy(res, rhs)),
                    }
                    self.emit_resflags(&mut ops, res);
                    ops.push(op_copy(self.tmp_cy, self.shift_carry));
                    ops.push(op_copy(self.tmp_ov, self.ov));
                    if set_flags {
                        self.emit_commit_czno(&mut ops);
                    }
                    let m = match opc {
                        0 => "and",
                        1 => "eor",
                        12 => "orr",
                        _ => "mov",
                    };
                    (m, false, opc == 13)
                }
                2 | 4 => {
                    let res = self.r[rd];
                    if opc == 2 {
                        self.emit_subflags(&mut ops, lhs, rhs);
                        ops.push(op_bin(PcodeOp::IntSub, res, lhs, rhs));
                    } else {
                        self.emit_addflags(&mut ops, lhs, rhs);
                        ops.push(op_bin(PcodeOp::IntAdd, res, lhs, rhs));
                    }
                    self.emit_resflags(&mut ops, res);
                    if set_flags {
                        self.emit_commit_czno(&mut ops);
                    }
                    (if opc == 2 { "sub" } else { "add" }, false, false)
                }
                _ => {
                    // cmp
                    let tmp = self.u(0, 4);
                    self.emit_subflags(&mut ops, lhs, rhs);
                    ops.push(op_bin(PcodeOp::IntSub, tmp, lhs, rhs));
                    self.emit_resflags(&mut ops, tmp);
                    self.emit_commit_czno(&mut ops);
                    ("cmp", true, false)
                }
            };
            let s_sfx = if set_flags && !is_cmp { "s" } else { "" };
            let txt = if exec_only {
                String::new()
            } else if is_cmp {
                format!("{},{rhs_txt}", REG_NAMES[rn])
            } else if is_mov {
                format!("{},{rhs_txt}", REG_NAMES[rd])
            } else {
                format!("{},{},{rhs_txt}", REG_NAMES[rd], REG_NAMES[rn])
            };
            return Some(Self::finish(
                addr,
                4,
                ctx,
                exec_only,
                format!("{base_mnem}{cond_sfx}{s_sfx}"),
                txt,
                ops,
            ));
        }

        None
    }

    pub(super) fn emit_mem_op(
        &self,
        ops: &mut Vec<PcodeInst>,
        is_load: bool,
        sz: u32,
        reg: Varnode,
        ea: Varnode,
    ) {
        if is_load {
            if sz == 4 {
                ops.push(op_load(self.const_sp, self.ram_sp, reg, ea));
            } else {
                let tmp = self.u(1, sz);
                ops.push(op_load(self.const_sp, self.ram_sp, tmp, ea));
                ops.push(op_un(PcodeOp::IntZExt, reg, tmp));
            }
        } else if sz == 4 {
            ops.push(op_store(self.const_sp, self.ram_sp, ea, reg));
        } else {
            let tmp = self.u(1, sz);
            ops.push(PcodeInst {
                op: PcodeOp::SubPiece,
                output: Some(tmp),
                inputs: vec![reg, self.c(0, 4)],
                target_space: None,
                user_op: None,
            });
            ops.push(op_store(self.const_sp, self.ram_sp, ea, tmp));
        }
    }
}

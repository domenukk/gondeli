//! Fast pre-decoder for high-frequency `aarch64` (A64, little-endian) instructions.
//!
//! Only executes when `ctx` equals the ISA's verified default context.

use gndli_core::{Address, AddressSpaceId, Varnode};

use crate::context::ContextState;
use crate::hot_isa::{
    const_vn, op_bin, op_copy, op_ctrl, op_load, op_store, op_un, ram_vn, uniq_vn,
};
use crate::isa::IsaInfo;
use crate::model::{DecodedInst, PcodeInst, PcodeOp, UserOpId};

use super::aarch64_fp::{Aarch64SimdRegs, find_user_op as find_fp_user_op, resolve_simd_regs};
use super::aarch64_sys::{
    Aarch64LseRegs, Aarch64SysUserOps, SysRegEntry, resolve_lse_regs, resolve_sysregs,
};

const X_NAMES: [&str; 31] = [
    "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14",
    "x15", "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27",
    "x28", "x29", "x30",
];

const W_NAMES: [&str; 31] = [
    "w0", "w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "w9", "w10", "w11", "w12", "w13", "w14",
    "w15", "w16", "w17", "w18", "w19", "w20", "w21", "w22", "w23", "w24", "w25", "w26", "w27",
    "w28", "w29", "w30",
];

/// Pre-resolved `aarch64` register varnodes for [`crate::hot_isa`].
#[derive(Clone, Debug)]
pub(crate) struct Aarch64HotTable {
    pub(super) expected_ctx: ContextState,
    pub(super) ram_sp: AddressSpaceId,
    pub(super) const_sp: AddressSpaceId,
    pub(super) uniq_sp: AddressSpaceId,
    pub(super) uniq_base: u64,
    pub(super) x: [Varnode; 31],
    pub(super) w: [Varnode; 31],
    pub(super) sp: Varnode,
    pub(super) wsp: Varnode,
    pub(super) pc: Varnode,
    pub(super) show_pac: bool,
    pub(super) tmp_flags: Option<[Varnode; 4]>, // [tmpCY, tmpOV, tmpNG, tmpZR]
    pub(super) nzcv: Option<[Varnode; 4]>,      // [CY, OV, NG, ZR]
    pub(super) uop_dmb: Option<UserOpId>,
    pub(super) uop_dsb: Option<UserOpId>,
    pub(super) uop_prefetch: Option<UserOpId>,
    pub(super) uop_brk: Option<UserOpId>,
    pub(super) sys_uops: Aarch64SysUserOps,
    pub(super) lse_regs: Option<Aarch64LseRegs>,
    pub(super) sysregs: Vec<SysRegEntry>,
    pub(super) simd: Option<Aarch64SimdRegs>,
    pub(super) fp_op: Option<UserOpId>,
}

impl Aarch64HotTable {
    pub(crate) fn build(info: &IsaInfo) -> Option<Self> {
        let ctx = info.default_context;
        if ctx.apply_noflow_clear(info.noflow_mask, info.default_context) != ctx {
            return None;
        }
        let dummy = Varnode {
            space: info.register_space,
            offset: 0,
            size: 1,
        };
        let mut x = [dummy; 31];
        let mut w = [dummy; 31];
        for i in 0..31 {
            let vx = info.registers.varnode_by_name(X_NAMES[i])?;
            let vw = info.registers.varnode_by_name(W_NAMES[i])?;
            if vx.size != 8 || vw.size != 4 {
                return None;
            }
            x[i] = vx;
            w[i] = vw;
        }
        let sp = info.registers.varnode_by_name("sp")?;
        let wsp = info.registers.varnode_by_name("wsp").unwrap_or(Varnode {
            space: sp.space,
            offset: sp.offset,
            size: 4,
        });
        let pc = info.registers.varnode_by_name("pc")?;
        if sp.size != 8 || wsp.size != 4 || pc.size != 8 {
            return None;
        }
        let show_pac = info.get_context_field(ctx, "ShowPAC").unwrap_or(0) != 0;
        let tmp_flags = match (
            info.registers.varnode_by_name("tmpCY"),
            info.registers.varnode_by_name("tmpOV"),
            info.registers.varnode_by_name("tmpNG"),
            info.registers.varnode_by_name("tmpZR"),
        ) {
            (Some(cy), Some(ov), Some(ng), Some(zr))
                if cy.size == 1 && ov.size == 1 && ng.size == 1 && zr.size == 1 =>
            {
                Some([cy, ov, ng, zr])
            }
            _ => None,
        };
        let nzcv = match (
            info.registers.varnode_by_name("CY"),
            info.registers.varnode_by_name("OV"),
            info.registers.varnode_by_name("NG"),
            info.registers.varnode_by_name("ZR"),
        ) {
            (Some(cy), Some(ov), Some(ng), Some(zr))
                if cy.size == 1 && ov.size == 1 && ng.size == 1 && zr.size == 1 =>
            {
                Some([cy, ov, ng, zr])
            }
            _ => None,
        };
        let uniq_base = if info.unique_base == 0 {
            0x1000
        } else {
            (info.unique_base.wrapping_add(15)) & !15
        };
        let find_uop = |want: &str| -> Option<UserOpId> {
            info.user_ops
                .iter()
                .position(|n| n == want)
                .and_then(|i| u32::try_from(i).ok()) // HYGIENE: bounded table index
                .map(UserOpId)
        };
        Some(Self {
            expected_ctx: ctx,
            ram_sp: info.default_space,
            const_sp: info.const_space,
            uniq_sp: info.unique_space,
            uniq_base,
            x,
            w,
            sp,
            wsp,
            pc,
            show_pac,
            tmp_flags,
            nzcv,
            uop_dmb: find_uop("DataMemoryBarrier"),
            uop_dsb: find_uop("DataSynchronizationBarrier"),
            uop_prefetch: find_uop("Hint_Prefetch"),
            uop_brk: find_uop("SoftwareBreakpoint"),
            sys_uops: Aarch64SysUserOps {
                excl_pass: find_uop("ExclusiveMonitorPass"),
                excl_status: find_uop("ExclusiveMonitorsStatus"),
                lo_acquire: find_uop("LOAcquire"),
                lo_release: find_uop("LORelease"),
                isb: find_uop("InstructionSynchronizationBarrier"),
                svc: find_uop("CallSupervisor"),
                smc: find_uop("CallSecureMonitor"),
                hvc: find_uop("CallHyperVisor"),
                eret: find_uop("ExceptionReturn"),
                wfi: find_uop("WaitForInterrupt"),
                wfe: find_uop("WaitForEvent"),
                yield_op: find_uop("Yield"),
                sev: find_uop("SendEvent"),
                sevl: find_uop("SendEventLocally"),
                udf: find_uop("UndefinedInstructionException"),
                unk_sysreg_read: find_uop("UnkSytemRegRead"),
                unk_sysreg_write: find_uop("UnkSytemRegWrite"),
            },
            lse_regs: resolve_lse_regs(info),
            sysregs: resolve_sysregs(info),
            simd: resolve_simd_regs(info),
            fp_op: find_fp_user_op(&info.user_ops),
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
        if ctx != self.expected_ctx || bytes.len() < 4 {
            return None;
        }
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);

        if word == 0xd503_201f {
            return Some(self.finish_static(addr, exec_only, "nop", "", Vec::new()));
        }
        if word == 0xd65f_03c0 {
            let ops = vec![
                op_copy(self.pc, self.x[30]),
                op_ctrl(PcodeOp::Return, self.pc),
            ];
            return Some(self.finish_static(addr, exec_only, "ret", "", ops));
        }

        // `b imm26` / `bl imm26`
        let top6 = word & 0xfc00_0000;
        if top6 == 0x1400_0000 || top6 == 0x9400_0000 {
            let raw26 = word & 0x03ff_ffff;
            let simm = ((i32::from_ne_bytes((raw26 << 6).to_ne_bytes()) >> 6) as i64) << 2;
            let target = addr.offset.wrapping_add(simm as u64);
            let is_bl = top6 == 0x9400_0000;
            let ops = if is_bl {
                vec![
                    op_bin(
                        PcodeOp::IntAdd,
                        self.x[30],
                        const_vn(self.const_sp, addr.offset, 8),
                        const_vn(self.const_sp, 4, 8),
                    ),
                    op_ctrl(PcodeOp::Call, ram_vn(self.ram_sp, target, 8)),
                ]
            } else {
                vec![op_ctrl(PcodeOp::Branch, ram_vn(self.ram_sp, target, 8))]
            };
            return Some(self.finish(
                addr,
                exec_only,
                if is_bl { "bl" } else { "b" },
                if exec_only {
                    String::new()
                } else {
                    fmt_signed_hex(target as i64)
                },
                ops,
            ));
        }

        // `movz` / `movn` / `movk` (64-bit, plus 32-bit `movz`/`movn`)
        let top9 = word & 0xff80_0000;
        if matches!(
            top9,
            0xd280_0000 | 0x9280_0000 | 0xf280_0000 | 0x5280_0000 | 0x1280_0000
        ) {
            return self.decode_move_wide(addr, word, exec_only);
        }

        // `add` / `sub` immediate 64-bit (non-flag-setting)
        if top9 == 0x9100_0000 || top9 == 0xd100_0000 {
            return self.decode_add_sub_imm64(addr, word, top9 == 0xd100_0000, exec_only);
        }

        // `orr` reg 64-bit unshifted (`shift == 0, imm6 == 0, N == 0`), incl. `mov xd, xm`
        if (word & 0xffe0_fc00) == 0xaa00_0000 {
            return Some(self.decode_orr_reg64(addr, word, exec_only));
        }
        // `mov wd, wm` (`orr wd, wzr, wm`, unshifted)
        if (word & 0xffe0_ffe0) == 0x2a00_03e0 {
            return Some(self.decode_mov_reg32(addr, word, exec_only));
        }

        // `ldr` / `str` unsigned offset (64-bit and 32-bit)
        let top10 = word & 0xffc0_0000;
        if matches!(top10, 0xf940_0000 | 0xf900_0000 | 0xb940_0000 | 0xb900_0000) {
            return Some(self.decode_ldr_str_uoff(addr, word, exec_only));
        }

        // `stp` / `ldp` 64-bit (signed offset, pre-index, post-index)
        if matches!(
            top10,
            0xa900_0000 | 0xa980_0000 | 0xa880_0000 | 0xa940_0000 | 0xa9c0_0000 | 0xa8c0_0000
        ) {
            return Some(self.decode_ldp_stp64(addr, word, exec_only));
        }

        if let Some(d) = self.decode_fp(addr, word, exec_only) {
            return Some(d);
        }

        self.decode_ext(addr, word, exec_only)
    }

    fn decode_move_wide(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let is_64 = (word >> 31) != 0;
        let opc = (word >> 29) & 3;
        let hw = (word >> 21) & 3;
        if !is_64 && hw >= 2 {
            return None;
        }
        let imm16 = u64::from((word >> 5) & 0xffff);
        let rd = (word & 0x1f) as usize;
        let shift = hw * 16;
        let shifted = imm16 << shift;
        let (mnem, ops_txt, ops) = match opc {
            2 => {
                // MOVZ
                let val = if is_64 {
                    shifted
                } else {
                    shifted & 0xffff_ffff
                };
                let ops = if rd < 31 {
                    vec![op_copy(self.x[rd], const_vn(self.const_sp, val, 8))]
                } else {
                    Vec::new()
                };
                let txt = if exec_only {
                    String::new()
                } else if is_64 {
                    format!("{}, #{}", reg_zr_name(rd, true), fmt_signed_hex(val as i64))
                } else {
                    format!("{}, #{val:#x}", reg_zr_name(rd, false))
                };
                ("mov", txt, ops)
            }
            0 => {
                // MOVN
                let val = if is_64 {
                    !shifted
                } else {
                    (!shifted) & 0xffff_ffff
                };
                let ops = if rd < 31 {
                    vec![op_copy(self.x[rd], const_vn(self.const_sp, val, 8))]
                } else {
                    Vec::new()
                };
                let txt = if exec_only {
                    String::new()
                } else if is_64 {
                    format!("{}, #{}", reg_zr_name(rd, true), fmt_signed_hex(val as i64))
                } else {
                    format!("{}, #{val:#x}", reg_zr_name(rd, false))
                };
                ("mov", txt, ops)
            }
            3 if is_64 => {
                // MOVK 64-bit
                let mask = !(0xffffu64 << shift);
                let ops = if rd < 31 {
                    vec![
                        op_bin(
                            PcodeOp::IntAnd,
                            self.x[rd],
                            self.x[rd],
                            const_vn(self.const_sp, mask, 8),
                        ),
                        op_bin(
                            PcodeOp::IntOr,
                            self.x[rd],
                            self.x[rd],
                            const_vn(self.const_sp, shifted, 8),
                        ),
                    ]
                } else {
                    Vec::new()
                };
                let txt = if exec_only {
                    String::new()
                } else if shift == 0 {
                    format!("{}, #{imm16:#x}", reg_zr_name(rd, true))
                } else {
                    format!("{}, #{imm16:#x}, LSL #{shift}", reg_zr_name(rd, true))
                };
                ("movk", txt, ops)
            }
            _ => return None,
        };
        Some(self.finish(addr, exec_only, mnem, ops_txt, ops))
    }

    fn decode_add_sub_imm64(
        &self,
        addr: Address,
        word: u32,
        is_sub: bool,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let sh = (word >> 22) & 3;
        if sh > 1 {
            return None;
        }
        let imm12 = u64::from((word >> 10) & 0xfff);
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;
        let dst = self.x_or_sp(rd);
        let src = self.x_or_sp(rn);
        let imm = if sh == 1 { imm12 << 12 } else { imm12 };

        if !is_sub && sh == 0 && imm12 == 0 && (rd == 31 || rn == 31) {
            let ops = vec![op_copy(dst, src)];
            let txt = if exec_only {
                String::new()
            } else {
                format!("{}, {}", reg_sp_name(rd), reg_sp_name(rn))
            };
            return Some(self.finish(addr, exec_only, "mov", txt, ops));
        }

        let ops = if is_sub {
            vec![op_bin(
                PcodeOp::IntSub,
                dst,
                src,
                const_vn(self.const_sp, imm, 8),
            )]
        } else {
            let mut v = Vec::with_capacity(6);
            let imm_vn = const_vn(self.const_sp, imm, 8);
            if let Some([cy, ov, ng, zr]) = self.tmp_flags {
                let res = uniq_vn(self.uniq_sp, self.uniq_base, 0, 8);
                v.push(op_bin(PcodeOp::IntCarry, cy, src, imm_vn));
                v.push(op_bin(PcodeOp::IntSCarry, ov, src, imm_vn));
                v.push(op_bin(PcodeOp::IntAdd, res, src, imm_vn));
                v.push(op_bin(
                    PcodeOp::IntSLess,
                    ng,
                    res,
                    const_vn(self.const_sp, 0, 8),
                ));
                v.push(op_bin(
                    PcodeOp::IntEqual,
                    zr,
                    res,
                    const_vn(self.const_sp, 0, 8),
                ));
                v.push(op_copy(dst, res));
            } else {
                v.push(op_bin(PcodeOp::IntAdd, dst, src, imm_vn));
            }
            v
        };
        let txt = if exec_only {
            String::new()
        } else if sh == 1 {
            format!(
                "{}, {}, #{imm12:#x}, LSL #12",
                reg_sp_name(rd),
                reg_sp_name(rn)
            )
        } else {
            format!("{}, {}, #{imm12:#x}", reg_sp_name(rd), reg_sp_name(rn))
        };
        Some(self.finish(
            addr,
            exec_only,
            if is_sub { "sub" } else { "add" },
            txt,
            ops,
        ))
    }

    fn decode_orr_reg64(&self, addr: Address, word: u32, exec_only: bool) -> DecodedInst {
        let rm = ((word >> 16) & 0x1f) as usize;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;
        let is_mov = rn == 31;
        let ops = if rd == 31 {
            Vec::new()
        } else if is_mov {
            vec![op_copy(self.x[rd], self.x_or_zero(rm))]
        } else {
            vec![op_bin(
                PcodeOp::IntOr,
                self.x[rd],
                self.x[rn],
                self.x_or_zero(rm),
            )]
        };
        let txt = if exec_only {
            String::new()
        } else if is_mov {
            format!("{}, {}", reg_zr_name(rd, true), reg_zr_name(rm, true))
        } else {
            format!(
                "{}, {}, {}",
                reg_zr_name(rd, true),
                reg_zr_name(rn, true),
                reg_zr_name(rm, true)
            )
        };
        self.finish(
            addr,
            exec_only,
            if is_mov { "mov" } else { "orr" },
            txt,
            ops,
        )
    }

    fn decode_mov_reg32(&self, addr: Address, word: u32, exec_only: bool) -> DecodedInst {
        let rm = ((word >> 16) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;
        let ops = if rd == 31 {
            Vec::new()
        } else if rm == 31 {
            vec![op_copy(self.x[rd], const_vn(self.const_sp, 0, 8))]
        } else {
            vec![op_un(PcodeOp::IntZExt, self.x[rd], self.w[rm])]
        };
        let txt = if exec_only {
            String::new()
        } else {
            format!("{}, {}", reg_zr_name(rd, false), reg_zr_name(rm, false))
        };
        self.finish(addr, exec_only, "mov", txt, ops)
    }

    fn decode_ldr_str_uoff(&self, addr: Address, word: u32, exec_only: bool) -> DecodedInst {
        let is_64 = (word >> 30) == 3;
        let is_load = ((word >> 22) & 1) != 0;
        let scale: u64 = if is_64 { 8 } else { 4 };
        let imm12 = u64::from((word >> 10) & 0xfff);
        let offset = imm12 * scale;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rt = (word & 0x1f) as usize;
        let base = self.x_or_sp(rn);
        let t_addr = uniq_vn(self.uniq_sp, self.uniq_base, 0, 8);
        let mut ops = Vec::with_capacity(3);
        let ptr = if offset == 0 {
            base
        } else {
            ops.push(op_bin(
                PcodeOp::IntAdd,
                t_addr,
                base,
                const_vn(self.const_sp, offset, 8),
            ));
            t_addr
        };
        if is_load {
            if is_64 {
                let dst = if rt < 31 {
                    self.x[rt]
                } else {
                    uniq_vn(self.uniq_sp, self.uniq_base, 1, 8)
                };
                ops.push(op_load(self.const_sp, self.ram_sp, dst, ptr));
            } else {
                let t_val = uniq_vn(self.uniq_sp, self.uniq_base, 1, 4);
                ops.push(op_load(self.const_sp, self.ram_sp, t_val, ptr));
                if rt < 31 {
                    ops.push(op_un(PcodeOp::IntZExt, self.x[rt], t_val));
                }
            }
        } else if is_64 {
            ops.push(op_store(
                self.const_sp,
                self.ram_sp,
                ptr,
                self.x_or_zero(rt),
            ));
        } else {
            let val = if rt < 31 {
                self.w[rt]
            } else {
                const_vn(self.const_sp, 0, 4)
            };
            ops.push(op_store(self.const_sp, self.ram_sp, ptr, val));
        }
        let txt = if exec_only {
            String::new()
        } else if offset == 0 {
            format!("{}, [{}]", reg_zr_name(rt, is_64), reg_sp_name(rn))
        } else {
            format!(
                "{}, [{}, #{offset:#x}]",
                reg_zr_name(rt, is_64),
                reg_sp_name(rn)
            )
        };
        self.finish(
            addr,
            exec_only,
            if is_load { "ldr" } else { "str" },
            txt,
            ops,
        )
    }

    fn decode_ldp_stp64(&self, addr: Address, word: u32, exec_only: bool) -> DecodedInst {
        let is_load = ((word >> 22) & 1) != 0;
        let mode = (word >> 23) & 3; // 1 = post-index, 2 = signed offset, 3 = pre-index
        let raw7 = (word >> 15) & 0x7f;
        let simm = ((i32::from_ne_bytes((raw7 << 25).to_ne_bytes()) >> 25) as i64) * 8;
        let rt2 = ((word >> 10) & 0x1f) as usize;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rt = (word & 0x1f) as usize;
        let base_reg = self.x_or_sp(rn);
        let t0 = uniq_vn(self.uniq_sp, self.uniq_base, 0, 8);
        let t1 = uniq_vn(self.uniq_sp, self.uniq_base, 1, 8);
        let t_addr = uniq_vn(self.uniq_sp, self.uniq_base, 2, 8);
        let t_addr2 = uniq_vn(self.uniq_sp, self.uniq_base, 3, 8);
        let mut ops = Vec::with_capacity(7);

        if !is_load {
            ops.push(op_copy(t0, self.x_or_zero(rt)));
            ops.push(op_copy(t1, self.x_or_zero(rt2)));
        }

        let eff_addr = match mode {
            3 => {
                // Pre-index: rn += simm; access [rn]
                ops.push(op_bin(
                    PcodeOp::IntAdd,
                    base_reg,
                    base_reg,
                    const_vn(self.const_sp, simm as u64, 8),
                ));
                base_reg
            }
            1 => {
                // Post-index: t_addr = rn; rn += simm; access [t_addr]
                ops.push(op_copy(t_addr, base_reg));
                ops.push(op_bin(
                    PcodeOp::IntAdd,
                    base_reg,
                    base_reg,
                    const_vn(self.const_sp, simm as u64, 8),
                ));
                t_addr
            }
            _ => {
                // Signed offset: access [rn + simm]
                if simm == 0 {
                    base_reg
                } else {
                    ops.push(op_bin(
                        PcodeOp::IntAdd,
                        t_addr,
                        base_reg,
                        const_vn(self.const_sp, simm as u64, 8),
                    ));
                    t_addr
                }
            }
        };

        ops.push(op_bin(
            PcodeOp::IntAdd,
            t_addr2,
            eff_addr,
            const_vn(self.const_sp, 8, 8),
        ));
        if is_load {
            ops.push(op_load(self.const_sp, self.ram_sp, t0, eff_addr));
            ops.push(op_load(self.const_sp, self.ram_sp, t1, t_addr2));
            if rt < 31 {
                ops.push(op_copy(self.x[rt], t0));
            }
            if rt2 < 31 {
                ops.push(op_copy(self.x[rt2], t1));
            }
        } else {
            ops.push(op_store(self.const_sp, self.ram_sp, eff_addr, t0));
            ops.push(op_store(self.const_sp, self.ram_sp, t_addr2, t1));
        }

        let txt = if exec_only {
            String::new()
        } else {
            let r1 = reg_zr_name(rt, true);
            let r2 = reg_zr_name(rt2, true);
            let bn = reg_sp_name(rn);
            match mode {
                3 => format!("{r1}, {r2}, [{bn}, #{}]!", fmt_signed_hex(simm)),
                1 => format!("{r1}, {r2}, [{bn}], #{}", fmt_signed_hex(simm)),
                _ if simm == 0 => format!("{r1}, {r2}, [{bn}]"),
                _ => format!("{r1}, {r2}, [{bn}, #{}]", fmt_signed_hex(simm)),
            }
        };
        self.finish(
            addr,
            exec_only,
            if is_load { "ldp" } else { "stp" },
            txt,
            ops,
        )
    }

    #[inline]
    pub(super) fn x_or_sp(&self, idx: usize) -> Varnode {
        if idx < 31 { self.x[idx] } else { self.sp }
    }

    #[inline]
    pub(super) fn x_or_zero(&self, idx: usize) -> Varnode {
        if idx < 31 {
            self.x[idx]
        } else {
            const_vn(self.const_sp, 0, 8)
        }
    }

    #[inline]
    pub(super) fn finish_static(
        &self,
        addr: Address,
        exec_only: bool,
        mnem: &'static str,
        ops_txt: &'static str,
        ops: Vec<PcodeInst>,
    ) -> DecodedInst {
        self.finish(
            addr,
            exec_only,
            mnem,
            if exec_only {
                String::new()
            } else {
                ops_txt.to_string()
            },
            ops,
        )
    }

    #[inline]
    pub(super) fn finish(
        &self,
        addr: Address,
        exec_only: bool,
        mnem: &'static str,
        operands_text: String,
        ops: Vec<PcodeInst>,
    ) -> DecodedInst {
        DecodedInst {
            addr,
            len: 4,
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
}

#[inline]
pub(super) const fn reg_zr_name(idx: usize, is_64: bool) -> &'static str {
    if is_64 {
        if idx < 31 { X_NAMES[idx] } else { "xzr" }
    } else if idx < 31 {
        W_NAMES[idx]
    } else {
        "wzr"
    }
}

#[inline]
pub(super) const fn reg_sp_name(idx: usize) -> &'static str {
    if idx < 31 { X_NAMES[idx] } else { "sp" }
}

pub(super) fn fmt_signed_hex(v: i64) -> String {
    if v < 0 {
        format!("-{:#x}", v.unsigned_abs())
    } else {
        format!("{:#x}", v as u64)
    }
}

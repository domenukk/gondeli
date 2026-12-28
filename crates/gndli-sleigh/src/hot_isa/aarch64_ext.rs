//! Extended high-frequency `aarch64` (A64) fast pre-decoders (`P2-13`).

use gndli_core::{Address, Varnode};

use crate::hot_isa::{
    const_vn, op_bin, op_cbranch, op_copy, op_ctrl, op_load, op_store, op_un, ram_vn, uniq_vn,
};
use crate::model::{DecodedInst, PcodeInst, PcodeOp};

use super::aarch64::{Aarch64HotTable, fmt_signed_hex, reg_sp_name, reg_zr_name};

const SHIFT_NAMES: [&str; 4] = ["LSL", "LSR", "ASR", "ROR"];

impl Aarch64HotTable {
    pub(super) fn decode_ext(
        &self,
        addr: Address,
        word: u32,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        // `bti` hints (`0xd503_241f`, `245f`, `249f`, `24df`) — architecturally NOPs.
        if (word & 0xffff_ff3f) == 0xd503_241f {
            let txt = match (word >> 6) & 3 {
                1 => "c",
                2 => "j",
                3 => "jc",
                _ => "",
            };
            return Some(self.finish_static(addr, exec_only, "bti", txt, Vec::new()));
        }

        // `br xn` / `blr xn` / `ret xn`
        if (word & 0xff9f_fc1f) == 0xd61f_0000 {
            let opc = (word >> 21) & 3;
            let rn = ((word >> 5) & 0x1f) as usize;
            let src = self.x_or_zero(rn);
            let rname = if exec_only {
                String::new()
            } else {
                reg_zr_name(rn, true).to_string()
            };
            return match opc {
                0 => Some(self.finish(
                    addr,
                    exec_only,
                    "br",
                    rname,
                    vec![op_copy(self.pc, src), op_ctrl(PcodeOp::BranchInd, self.pc)],
                )),
                1 => Some(self.finish(
                    addr,
                    exec_only,
                    "blr",
                    rname,
                    vec![
                        op_copy(self.pc, src),
                        op_copy(
                            self.x[30],
                            const_vn(self.const_sp, addr.offset.wrapping_add(4), 8),
                        ),
                        op_ctrl(PcodeOp::CallInd, self.pc),
                    ],
                )),
                2 => {
                    let txt = if exec_only || rn == 30 {
                        String::new()
                    } else {
                        rname
                    };
                    Some(self.finish(
                        addr,
                        exec_only,
                        "ret",
                        txt,
                        vec![op_copy(self.pc, src), op_ctrl(PcodeOp::Return, self.pc)],
                    ))
                }
                _ => None,
            };
        }

        // `adr` / `adrp`
        if (word & 0x1f00_0000) == 0x1000_0000 {
            return Some(self.decode_adr_adrp(addr, word, exec_only));
        }

        // `cbz` / `cbnz` (32/64)
        if (word & 0x7e00_0000) == 0x3400_0000 {
            return Some(self.decode_cbz(addr, word, exec_only));
        }

        // `tbz` / `tbnz` (32/64)
        if (word & 0x7e00_0000) == 0x3600_0000 {
            return Some(self.decode_tbz(addr, word, exec_only));
        }

        // `b.cond` (bits [31:24] == 0x54, bit 4 == 0)
        if (word & 0xff00_0010) == 0x5400_0000 {
            return self.decode_bcond(addr, word, exec_only);
        }

        // `movk` 32-bit
        if (word & 0xffc0_0000) == 0x7280_0000 {
            let hw = (word >> 21) & 1;
            let imm16 = u64::from((word >> 5) & 0xffff);
            let rd = (word & 0x1f) as usize;
            let shift = hw * 16;
            let mask = !(0xffffu64 << shift);
            let shifted = imm16 << shift;
            let ops = if rd < 31 {
                let t = uniq_vn(self.uniq_sp, self.uniq_base, 0, 4);
                vec![
                    op_bin(
                        PcodeOp::IntAnd,
                        t,
                        self.w[rd],
                        const_vn(self.const_sp, mask, 4),
                    ),
                    op_bin(
                        PcodeOp::IntOr,
                        self.w[rd],
                        t,
                        const_vn(self.const_sp, shifted, 4),
                    ),
                    op_un(PcodeOp::IntZExt, self.x[rd], self.w[rd]),
                ]
            } else {
                Vec::new()
            };
            let txt = if exec_only {
                String::new()
            } else if shift == 0 {
                format!("{}, #{imm16:#x}", reg_zr_name(rd, false))
            } else {
                format!("{}, #{imm16:#x}, LSL #{shift}", reg_zr_name(rd, false))
            };
            return Some(self.finish(addr, exec_only, "movk", txt, ops));
        }

        // `ldrb` / `strb` / `ldrh` / `strh` / `ldrsw` unsigned offset
        let top10 = word & 0xffc0_0000;
        if matches!(
            top10,
            0x3940_0000 | 0x3900_0000 | 0x7940_0000 | 0x7900_0000 | 0xb980_0000
        ) {
            return Some(self.decode_ld_st_narrow_uoff(addr, word, exec_only));
        }

        // `add` / `adds` / `sub` / `subs` immediate (32-bit, plus 64-bit `adds`/`subs`)
        if (word & 0x1f80_0000) == 0x1100_0000 {
            return self.decode_add_sub_imm_ext(addr, word, exec_only);
        }

        // `add` / `adds` / `sub` / `subs` shifted register (32/64)
        if (word & 0x1f20_0000) == 0x0b00_0000 {
            return self.decode_add_sub_reg(addr, word, exec_only);
        }

        // `and` / `orr` / `eor` / `ands` shifted register (32/64, N == 0)
        if (word & 0x1f20_0000) == 0x0a00_0000
            && let Some(d) = self.decode_logic_reg(addr, word, exec_only)
        {
            return Some(d);
        }

        // `mul` (`madd rd, rn, rm, zr`) 32/64
        if (word & 0x7fe0_fc00) == 0x1b00_7c00 {
            return Some(self.decode_mul(addr, word, exec_only));
        }

        // `lsl` / `lsr` / `asr` immediate aliases via `ubfm` / `sbfm`
        if (word & 0x3f80_0000) == 0x1300_0000
            && let Some(d) = self.decode_bitfield_shift(addr, word, exec_only)
        {
            return Some(d);
        }

        // `ldr`/`str` (8/16/32/64) pre-index & post-index (require bit 21 == 0 to exclude `ldraa`/`ldrab`).
        if matches!(
            word & 0xffe0_0400,
            0x3800_0400
                | 0x3840_0400
                | 0x7800_0400
                | 0x7840_0400
                | 0xb800_0400
                | 0xb840_0400
                | 0xf800_0400
                | 0xf840_0400
        ) {
            return self.decode_ldr_str_idx(addr, word, exec_only);
        }

        self.decode_kern(addr, word, exec_only)
    }

    fn decode_adr_adrp(&self, addr: Address, word: u32, exec_only: bool) -> DecodedInst {
        let is_page = (word >> 31) != 0;
        let immlo = (word >> 29) & 3;
        let immhi = (word >> 5) & 0x7_ffff;
        let raw21 = (immhi << 2) | immlo;
        let simm = (i32::from_ne_bytes((raw21 << 11).to_ne_bytes()) >> 11) as i64;
        let target = if is_page {
            (addr.offset & !0xfff).wrapping_add((simm << 12) as u64)
        } else {
            addr.offset.wrapping_add(simm as u64)
        };
        let rd = (word & 0x1f) as usize;
        let ops = if rd < 31 {
            vec![op_copy(self.x[rd], const_vn(self.const_sp, target, 8))]
        } else {
            Vec::new()
        };
        let txt = if exec_only {
            String::new()
        } else {
            format!(
                "{}, {}",
                reg_zr_name(rd, true),
                fmt_signed_hex(target as i64)
            )
        };
        self.finish(
            addr,
            exec_only,
            if is_page { "adrp" } else { "adr" },
            txt,
            ops,
        )
    }

    fn decode_cbz(&self, addr: Address, word: u32, exec_only: bool) -> DecodedInst {
        let is_64 = (word >> 31) != 0;
        let is_nz = ((word >> 24) & 1) != 0;
        let raw19 = (word >> 5) & 0x7_ffff;
        let simm = ((i32::from_ne_bytes((raw19 << 13).to_ne_bytes()) >> 13) as i64) << 2;
        let target = addr.offset.wrapping_add(simm as u64);
        let rt = (word & 0x1f) as usize;
        let sz = if is_64 { 8 } else { 4 };
        let src = self.reg_or_zero(rt, is_64);
        let cond = uniq_vn(self.uniq_sp, self.uniq_base, 0, 1);
        let cmp_op = if is_nz {
            PcodeOp::IntNotEqual
        } else {
            PcodeOp::IntEqual
        };
        let ops = vec![
            op_bin(cmp_op, cond, src, const_vn(self.const_sp, 0, sz)),
            op_cbranch(ram_vn(self.ram_sp, target, 8), cond),
        ];
        let txt = if exec_only {
            String::new()
        } else {
            format!(
                "{}, {}",
                reg_zr_name(rt, is_64),
                fmt_signed_hex(target as i64)
            )
        };
        self.finish(
            addr,
            exec_only,
            if is_nz { "cbnz" } else { "cbz" },
            txt,
            ops,
        )
    }

    fn decode_tbz(&self, addr: Address, word: u32, exec_only: bool) -> DecodedInst {
        let b5 = (word >> 31) & 1;
        let is_nz = ((word >> 24) & 1) != 0;
        let b40 = (word >> 19) & 0x1f;
        let bit = (b5 << 5) | b40;
        let raw14 = (word >> 5) & 0x3fff;
        let simm = ((i32::from_ne_bytes((raw14 << 18).to_ne_bytes()) >> 18) as i64) << 2;
        let target = addr.offset.wrapping_add(simm as u64);
        let rt = (word & 0x1f) as usize;
        let is_64 = b5 != 0;
        let sz = if is_64 { 8 } else { 4 };
        let src = self.reg_or_zero(rt, is_64);
        let t = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
        let cond = uniq_vn(self.uniq_sp, self.uniq_base, 1, 1);
        let ops = vec![
            op_bin(
                PcodeOp::IntAnd,
                t,
                src,
                const_vn(self.const_sp, 1u64 << bit, sz),
            ),
            op_bin(
                if is_nz {
                    PcodeOp::IntNotEqual
                } else {
                    PcodeOp::IntEqual
                },
                cond,
                t,
                const_vn(self.const_sp, 0, sz),
            ),
            op_cbranch(ram_vn(self.ram_sp, target, 8), cond),
        ];
        let txt = if exec_only {
            String::new()
        } else {
            format!(
                "{}, #{bit:#x}, {}",
                reg_zr_name(rt, is_64),
                fmt_signed_hex(target as i64)
            )
        };
        self.finish(
            addr,
            exec_only,
            if is_nz { "tbnz" } else { "tbz" },
            txt,
            ops,
        )
    }

    fn decode_bcond(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let [cy, ov, ng, zr] = self.nzcv?;
        let cond_code = (word & 0xf) as usize;
        if cond_code >= 14 {
            return None;
        }
        let raw19 = (word >> 5) & 0x7_ffff;
        let simm = ((i32::from_ne_bytes((raw19 << 13).to_ne_bytes()) >> 13) as i64) << 2;
        let target = addr.offset.wrapping_add(simm as u64);
        let c = uniq_vn(self.uniq_sp, self.uniq_base, 0, 1);
        let t = uniq_vn(self.uniq_sp, self.uniq_base, 1, 1);
        let mut ops = Vec::with_capacity(4);
        match cond_code {
            0 => ops.push(op_copy(c, zr)),                    // eq
            1 => ops.push(op_un(PcodeOp::BoolNegate, c, zr)), // ne
            2 => ops.push(op_copy(c, cy)),                    // cs
            3 => ops.push(op_un(PcodeOp::BoolNegate, c, cy)), // cc
            4 => ops.push(op_copy(c, ng)),                    // mi
            5 => ops.push(op_un(PcodeOp::BoolNegate, c, ng)), // pl
            6 => ops.push(op_copy(c, ov)),                    // vs
            7 => ops.push(op_un(PcodeOp::BoolNegate, c, ov)), // vc
            8 => {
                ops.push(op_un(PcodeOp::BoolNegate, t, zr));
                ops.push(op_bin(PcodeOp::BoolAnd, c, cy, t)); // hi: C && !Z
            }
            9 => {
                ops.push(op_un(PcodeOp::BoolNegate, t, cy));
                ops.push(op_bin(PcodeOp::BoolOr, c, t, zr)); // ls: !C || Z
            }
            10 => ops.push(op_bin(PcodeOp::IntEqual, c, ng, ov)), // ge
            11 => ops.push(op_bin(PcodeOp::IntNotEqual, c, ng, ov)), // lt
            12 => {
                ops.push(op_bin(PcodeOp::IntEqual, t, ng, ov));
                let nz = uniq_vn(self.uniq_sp, self.uniq_base, 2, 1);
                ops.push(op_un(PcodeOp::BoolNegate, nz, zr));
                ops.push(op_bin(PcodeOp::BoolAnd, c, nz, t)); // gt: !Z && N==V
            }
            13 => {
                ops.push(op_bin(PcodeOp::IntNotEqual, t, ng, ov));
                ops.push(op_bin(PcodeOp::BoolOr, c, zr, t)); // le: Z || N!=V
            }
            _ => return None,
        }
        ops.push(op_cbranch(ram_vn(self.ram_sp, target, 8), c));
        let mnem = match cond_code {
            0 => "b.eq",
            1 => "b.ne",
            2 => "b.cs",
            3 => "b.cc",
            4 => "b.mi",
            5 => "b.pl",
            6 => "b.vs",
            7 => "b.vc",
            8 => "b.hi",
            9 => "b.ls",
            10 => "b.ge",
            11 => "b.lt",
            12 => "b.gt",
            13 => "b.le",
            _ => return None,
        };
        let txt = if exec_only {
            String::new()
        } else {
            fmt_signed_hex(target as i64)
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    fn decode_ld_st_narrow_uoff(&self, addr: Address, word: u32, exec_only: bool) -> DecodedInst {
        let size_code = (word >> 30) & 3;
        let opc = (word >> 22) & 3;
        let bytes: u32 = 1 << size_code;
        let is_load = opc != 0;
        let is_sext64 = opc == 2;
        let imm12 = u64::from((word >> 10) & 0xfff);
        let offset = imm12 * u64::from(bytes);
        let rn = ((word >> 5) & 0x1f) as usize;
        let rt = (word & 0x1f) as usize;
        let base = self.x_or_sp(rn);
        let t_addr = uniq_vn(self.uniq_sp, self.uniq_base, 0, 8);
        let mut ops = Vec::with_capacity(4);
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
            let tv = uniq_vn(self.uniq_sp, self.uniq_base, 1, bytes);
            ops.push(op_load(self.const_sp, self.ram_sp, tv, ptr));
            if rt < 31 {
                if is_sext64 {
                    ops.push(op_un(PcodeOp::IntSExt, self.x[rt], tv));
                } else {
                    ops.push(op_un(PcodeOp::IntZExt, self.x[rt], tv));
                }
            }
        } else {
            let val = if rt < 31 {
                let tv = uniq_vn(self.uniq_sp, self.uniq_base, 1, bytes);
                ops.push(op_bin(
                    PcodeOp::SubPiece,
                    tv,
                    self.w[rt],
                    const_vn(self.const_sp, 0, 4),
                ));
                tv
            } else {
                const_vn(self.const_sp, 0, bytes)
            };
            ops.push(op_store(self.const_sp, self.ram_sp, ptr, val));
        }
        let mnem = match (size_code, opc) {
            (0, 0) => "strb",
            (0, 1) => "ldrb",
            (1, 0) => "strh",
            (1, 1) => "ldrh",
            _ => "ldrsw",
        };
        let rt_name = reg_zr_name(rt, is_sext64);
        let txt = if exec_only {
            String::new()
        } else if offset == 0 {
            format!("{rt_name}, [{}]", reg_sp_name(rn))
        } else {
            format!("{rt_name}, [{}, #{offset:#x}]", reg_sp_name(rn))
        };
        self.finish(addr, exec_only, mnem, txt, ops)
    }

    fn decode_ldr_str_idx(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let mode = (word >> 10) & 3; // 1 = post-index, 3 = pre-index
        if mode != 1 && mode != 3 {
            return None;
        }
        let size = (word >> 30) & 3;
        let bytes = 1u32 << size;
        let is_64 = size == 3;
        let is_load = ((word >> 22) & 1) != 0;
        let raw9 = (word >> 12) & 0x1ff;
        let simm = (i32::from_ne_bytes((raw9 << 23).to_ne_bytes()) >> 23) as i64;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rt = (word & 0x1f) as usize;
        if rn == rt && rt < 31 {
            return None;
        }
        let base = self.x_or_sp(rn);
        let t_addr = uniq_vn(self.uniq_sp, self.uniq_base, 0, 8);
        let mut ops = Vec::with_capacity(5);
        let ptr = if mode == 3 {
            ops.push(op_bin(
                PcodeOp::IntAdd,
                base,
                base,
                const_vn(self.const_sp, simm as u64, 8),
            ));
            base
        } else {
            ops.push(op_copy(t_addr, base));
            ops.push(op_bin(
                PcodeOp::IntAdd,
                base,
                base,
                const_vn(self.const_sp, simm as u64, 8),
            ));
            t_addr
        };
        if is_load {
            let tv = uniq_vn(self.uniq_sp, self.uniq_base, 1, bytes);
            if is_64 {
                let dst = if rt < 31 { self.x[rt] } else { tv };
                ops.push(op_load(self.const_sp, self.ram_sp, dst, ptr));
            } else {
                ops.push(op_load(self.const_sp, self.ram_sp, tv, ptr));
                if rt < 31 {
                    ops.push(op_un(PcodeOp::IntZExt, self.x[rt], tv));
                }
            }
        } else if bytes >= 4 {
            ops.push(op_store(
                self.const_sp,
                self.ram_sp,
                ptr,
                self.reg_or_zero(rt, is_64),
            ));
        } else {
            let tv = uniq_vn(self.uniq_sp, self.uniq_base, 1, bytes);
            ops.push(PcodeInst {
                op: PcodeOp::SubPiece,
                output: Some(tv),
                inputs: vec![self.reg_or_zero(rt, false), const_vn(self.const_sp, 0, 4)],
                target_space: None,
                user_op: None,
            });
            ops.push(op_store(self.const_sp, self.ram_sp, ptr, tv));
        }
        let mnem = match (is_load, size) {
            (true, 0) => "ldrb",
            (true, 1) => "ldrh",
            (true, _) => "ldr",
            (false, 0) => "strb",
            (false, 1) => "strh",
            (false, _) => "str",
        };
        let txt = if exec_only {
            String::new()
        } else if mode == 3 {
            format!(
                "{}, [{}, #{}]!",
                reg_zr_name(rt, is_64),
                reg_sp_name(rn),
                fmt_signed_hex(simm)
            )
        } else {
            format!(
                "{}, [{}], #{}",
                reg_zr_name(rt, is_64),
                reg_sp_name(rn),
                fmt_signed_hex(simm)
            )
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    fn decode_add_sub_imm_ext(
        &self,
        addr: Address,
        word: u32,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let is_64 = (word >> 31) != 0;
        let is_sub = ((word >> 30) & 1) != 0;
        let set_flags = ((word >> 29) & 1) != 0;
        let sh = (word >> 22) & 1;
        let imm12 = u64::from((word >> 10) & 0xfff);
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;
        if is_64 && !set_flags {
            return None; // handled in `aarch64.rs`
        }
        if rn == 31 && !is_64 {
            return None;
        }
        let imm = if sh == 1 { imm12 << 12 } else { imm12 };
        let sz = if is_64 { 8 } else { 4 };
        let src = if is_64 { self.x_or_sp(rn) } else { self.w[rn] };
        let imm_vn = const_vn(self.const_sp, imm, sz);
        let mut ops = Vec::with_capacity(10);
        let res = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
        self.emit_add_sub_core(&mut ops, res, src, imm_vn, is_sub, set_flags)?;
        if set_flags {
            if rd < 31 {
                self.write_gpr(&mut ops, rd, res, is_64);
            }
        } else if rd < 31 {
            self.write_gpr(&mut ops, rd, res, is_64);
        } else if is_64 {
            ops.push(op_copy(self.sp, res));
        } else {
            return None;
        }
        let (mnem, txt) = if exec_only {
            ("", String::new())
        } else if set_flags && rd == 31 {
            let m = if is_sub { "cmp" } else { "cmn" };
            let r = if is_64 {
                reg_sp_name(rn)
            } else {
                reg_zr_name(rn, false)
            };
            let t = if sh == 1 {
                format!("{r}, #{imm12:#x}, LSL #12")
            } else {
                format!("{r}, #{imm12:#x}")
            };
            (m, t)
        } else {
            let m = match (is_sub, set_flags) {
                (false, false) => "add",
                (false, true) => "adds",
                (true, false) => "sub",
                (true, true) => "subs",
            };
            let d = reg_zr_name(rd, is_64);
            let r = if is_64 {
                reg_sp_name(rn)
            } else {
                reg_zr_name(rn, false)
            };
            let t = if sh == 1 {
                format!("{d}, {r}, #{imm12:#x}, LSL #12")
            } else {
                format!("{d}, {r}, #{imm12:#x}")
            };
            (m, t)
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    fn decode_add_sub_reg(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let is_64 = (word >> 31) != 0;
        let is_sub = ((word >> 30) & 1) != 0;
        let set_flags = ((word >> 29) & 1) != 0;
        let shift_ty = ((word >> 22) & 3) as usize;
        let imm6 = (word >> 10) & 0x3f;
        if shift_ty == 3 || (!is_64 && imm6 >= 32) {
            return None;
        }
        let rm = ((word >> 16) & 0x1f) as usize;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;
        let sz = if is_64 { 8 } else { 4 };
        let lhs = self.reg_or_zero(rn, is_64);
        let raw_rhs = self.reg_or_zero(rm, is_64);
        let mut ops = Vec::with_capacity(11);
        let rhs = if imm6 == 0 {
            raw_rhs
        } else {
            let ts = uniq_vn(self.uniq_sp, self.uniq_base, 1, sz);
            let sop = match shift_ty {
                0 => PcodeOp::IntLeft,
                1 => PcodeOp::IntRight,
                2 => PcodeOp::IntSRight,
                _ => return None,
            };
            ops.push(op_bin(
                sop,
                ts,
                raw_rhs,
                const_vn(self.const_sp, u64::from(imm6), 4),
            ));
            ts
        };
        let res = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
        self.emit_add_sub_core(&mut ops, res, lhs, rhs, is_sub, set_flags)?;
        if rd < 31 {
            self.write_gpr(&mut ops, rd, res, is_64);
        }
        let (mnem, txt) = if exec_only {
            ("", String::new())
        } else if set_flags && rd == 31 && rn < 31 {
            let m = if is_sub { "cmp" } else { "cmn" };
            let t = if imm6 == 0 {
                format!("{}, {}", reg_zr_name(rn, is_64), reg_zr_name(rm, is_64))
            } else {
                format!(
                    "{}, {}, {} #{imm6:#x}",
                    reg_zr_name(rn, is_64),
                    reg_zr_name(rm, is_64),
                    SHIFT_NAMES[shift_ty]
                )
            };
            (m, t)
        } else if rn == 31 && is_sub {
            let m = if set_flags { "negs" } else { "neg" };
            let t = if imm6 == 0 {
                format!("{}, {}", reg_zr_name(rd, is_64), reg_zr_name(rm, is_64))
            } else {
                format!(
                    "{}, {}, {} #{imm6:#x}",
                    reg_zr_name(rd, is_64),
                    reg_zr_name(rm, is_64),
                    SHIFT_NAMES[shift_ty]
                )
            };
            (m, t)
        } else {
            let m = match (is_sub, set_flags) {
                (false, false) => "add",
                (false, true) => "adds",
                (true, false) => "sub",
                (true, true) => "subs",
            };
            let t = if imm6 == 0 {
                format!(
                    "{}, {}, {}",
                    reg_zr_name(rd, is_64),
                    reg_zr_name(rn, is_64),
                    reg_zr_name(rm, is_64)
                )
            } else {
                format!(
                    "{}, {}, {}, {} #{imm6:#x}",
                    reg_zr_name(rd, is_64),
                    reg_zr_name(rn, is_64),
                    reg_zr_name(rm, is_64),
                    SHIFT_NAMES[shift_ty]
                )
            };
            (m, t)
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    fn decode_logic_reg(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let is_64 = (word >> 31) != 0;
        let opc = (word >> 29) & 3;
        let shift_ty = ((word >> 22) & 3) as usize;
        let imm6 = (word >> 10) & 0x3f;
        if imm6 != 0 || shift_ty != 0 {
            return None;
        }
        let rm = ((word >> 16) & 0x1f) as usize;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;
        let sz = if is_64 { 8 } else { 4 };
        let lhs = self.reg_or_zero(rn, is_64);
        let rhs = self.reg_or_zero(rm, is_64);
        let pop = match opc {
            0 | 3 => PcodeOp::IntAnd,
            1 => PcodeOp::IntOr,
            2 => PcodeOp::IntXor,
            _ => return None,
        };
        let mut ops = Vec::with_capacity(6);
        let res = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
        ops.push(op_bin(pop, res, lhs, rhs));
        if opc == 3 {
            let [cy, ov, ng, zr] = self.nzcv?;
            ops.push(op_copy(cy, const_vn(self.const_sp, 0, 1)));
            ops.push(op_copy(ov, const_vn(self.const_sp, 0, 1)));
            ops.push(op_bin(
                PcodeOp::IntSLess,
                ng,
                res,
                const_vn(self.const_sp, 0, sz),
            ));
            ops.push(op_bin(
                PcodeOp::IntEqual,
                zr,
                res,
                const_vn(self.const_sp, 0, sz),
            ));
            if let Some([_, _, tng, tzr]) = self.tmp_flags {
                ops.push(op_copy(tng, ng));
                ops.push(op_copy(tzr, zr));
            }
        }
        if rd < 31 {
            self.write_gpr(&mut ops, rd, res, is_64);
        }
        let (mnem, txt) = if exec_only {
            ("", String::new())
        } else if opc == 3 && rd == 31 {
            (
                "tst",
                format!("{}, {}", reg_zr_name(rn, is_64), reg_zr_name(rm, is_64)),
            )
        } else {
            let m = match opc {
                0 => "and",
                1 => "orr",
                2 => "eor",
                _ => "ands",
            };
            (
                m,
                format!(
                    "{}, {}, {}",
                    reg_zr_name(rd, is_64),
                    reg_zr_name(rn, is_64),
                    reg_zr_name(rm, is_64)
                ),
            )
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    fn decode_mul(&self, addr: Address, word: u32, exec_only: bool) -> DecodedInst {
        let is_64 = (word >> 31) != 0;
        let rm = ((word >> 16) & 0x1f) as usize;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;
        let sz = if is_64 { 8 } else { 4 };
        let mut ops = Vec::with_capacity(2);
        if rd < 31 {
            let res = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
            ops.push(op_bin(
                PcodeOp::IntMult,
                res,
                self.reg_or_zero(rn, is_64),
                self.reg_or_zero(rm, is_64),
            ));
            self.write_gpr(&mut ops, rd, res, is_64);
        }
        let txt = if exec_only {
            String::new()
        } else {
            format!(
                "{}, {}, {}",
                reg_zr_name(rd, is_64),
                reg_zr_name(rn, is_64),
                reg_zr_name(rm, is_64)
            )
        };
        self.finish(addr, exec_only, "mul", txt, ops)
    }

    fn decode_bitfield_shift(
        &self,
        addr: Address,
        word: u32,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let is_64 = (word >> 31) != 0;
        let n_bit = ((word >> 22) & 1) != 0;
        if is_64 != n_bit {
            return None;
        }
        let opc = (word >> 29) & 3; // 0 = sbfm, 2 = ubfm
        let immr = (word >> 16) & 0x3f;
        let imms = (word >> 10) & 0x3f;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;
        let width = if is_64 { 64 } else { 32 };
        if immr >= width || imms >= width {
            return None;
        }
        let (mnem, pop, sh) = if opc == 2 && imms + 1 == immr && imms != width - 1 {
            ("lsl", PcodeOp::IntLeft, width - immr)
        } else if opc == 2 && imms == width - 1 {
            ("lsr", PcodeOp::IntRight, immr)
        } else if opc == 0 && imms == width - 1 {
            ("asr", PcodeOp::IntSRight, immr)
        } else {
            return None;
        };
        let sz = if is_64 { 8 } else { 4 };
        let mut ops = Vec::with_capacity(2);
        if rd < 31 {
            let res = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
            ops.push(op_bin(
                pop,
                res,
                self.reg_or_zero(rn, is_64),
                const_vn(self.const_sp, u64::from(sh), 4),
            ));
            self.write_gpr(&mut ops, rd, res, is_64);
        }
        let txt = if exec_only {
            String::new()
        } else {
            format!(
                "{}, {}, #{sh:#x}",
                reg_zr_name(rd, is_64),
                reg_zr_name(rn, is_64)
            )
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    fn emit_add_sub_core(
        &self,
        ops: &mut Vec<PcodeInst>,
        res: Varnode,
        lhs: Varnode,
        rhs: Varnode,
        is_sub: bool,
        set_flags: bool,
    ) -> Option<()> {
        let sz = res.size;
        if set_flags {
            let [cy, ov, ng, zr] = self.nzcv?;
            let tmp = self.tmp_flags;
            if is_sub {
                let borrow = uniq_vn(self.uniq_sp, self.uniq_base, 2, 1);
                ops.push(op_bin(PcodeOp::IntLess, borrow, lhs, rhs));
                ops.push(op_un(PcodeOp::BoolNegate, cy, borrow));
                ops.push(op_bin(PcodeOp::IntSBorrow, ov, lhs, rhs));
                ops.push(op_bin(PcodeOp::IntSub, res, lhs, rhs));
            } else {
                ops.push(op_bin(PcodeOp::IntCarry, cy, lhs, rhs));
                ops.push(op_bin(PcodeOp::IntSCarry, ov, lhs, rhs));
                ops.push(op_bin(PcodeOp::IntAdd, res, lhs, rhs));
            }
            ops.push(op_bin(
                PcodeOp::IntSLess,
                ng,
                res,
                const_vn(self.const_sp, 0, sz),
            ));
            ops.push(op_bin(
                PcodeOp::IntEqual,
                zr,
                res,
                const_vn(self.const_sp, 0, sz),
            ));
            if let Some([tcy, tov, tng, tzr]) = tmp {
                ops.push(op_copy(tcy, cy));
                ops.push(op_copy(tov, ov));
                ops.push(op_copy(tng, ng));
                ops.push(op_copy(tzr, zr));
            }
        } else if is_sub {
            ops.push(op_bin(PcodeOp::IntSub, res, lhs, rhs));
        } else if let Some([cy, ov, ng, zr]) = self.tmp_flags {
            ops.push(op_bin(PcodeOp::IntCarry, cy, lhs, rhs));
            ops.push(op_bin(PcodeOp::IntSCarry, ov, lhs, rhs));
            ops.push(op_bin(PcodeOp::IntAdd, res, lhs, rhs));
            ops.push(op_bin(
                PcodeOp::IntSLess,
                ng,
                res,
                const_vn(self.const_sp, 0, sz),
            ));
            ops.push(op_bin(
                PcodeOp::IntEqual,
                zr,
                res,
                const_vn(self.const_sp, 0, sz),
            ));
        } else {
            ops.push(op_bin(PcodeOp::IntAdd, res, lhs, rhs));
        }
        Some(())
    }

    #[inline]
    pub(super) fn reg_or_zero(&self, idx: usize, is_64: bool) -> Varnode {
        if is_64 {
            self.x_or_zero(idx)
        } else if idx < 31 {
            self.w[idx]
        } else {
            const_vn(self.const_sp, 0, 4)
        }
    }

    #[inline]
    pub(super) fn write_gpr(&self, ops: &mut Vec<PcodeInst>, rd: usize, res: Varnode, is_64: bool) {
        if is_64 {
            ops.push(op_copy(self.x[rd], res));
        } else {
            ops.push(op_un(PcodeOp::IntZExt, self.x[rd], res));
        }
    }
}

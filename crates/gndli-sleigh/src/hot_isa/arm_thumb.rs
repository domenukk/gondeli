//! Thumb-16 and core Thumb-32 fast pre-decoders split from `arm.rs`.

use gndli_core::Address;

use crate::context::ContextState;
use crate::hot_isa::{op_bin, op_cbranch, op_copy, op_ctrl, ram_vn};
use crate::model::{DecodedInst, PcodeOp};

use super::arm::{ArmHotTable, COND_NAMES, REG_NAMES};

impl ArmHotTable {
    pub(super) fn decode_thumb16(
        &self,
        addr: Address,
        h: u16,
        ctx: ContextState,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let pc32 = addr.offset as u32;
        if h == 0xbf00 {
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                "nop".to_string(),
                String::new(),
                Vec::new(),
            ));
        }
        let op11 = h >> 11;
        let op9 = h >> 9;
        let op8 = h >> 8;
        let op6 = h >> 6;
        let rd3 = usize::from(h & 7);
        let rn3 = usize::from((h >> 3) & 7);
        let rm3 = usize::from((h >> 6) & 7);
        let rd8 = usize::from((h >> 8) & 7);

        // `movs Rd, Rn` (`op6 == 0`)
        if op6 == 0 {
            let mut ops = Vec::with_capacity(5);
            ops.push(op_copy(self.r[rd3], self.r[rn3]));
            self.emit_resflags(&mut ops, self.r[rd3]);
            self.emit_commit_zn(&mut ops);
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                "movs".to_string(),
                if exec_only {
                    String::new()
                } else {
                    format!("{},{}", REG_NAMES[rd3], REG_NAMES[rn3])
                },
                ops,
            ));
        }

        // `lsls`/`lsrs`/`asrs` immediate (`op11 in 0..=2`, `imm5 != 0` for `lsls`)
        if op11 <= 2 {
            let imm5 = u32::from((h >> 6) & 0x1f);
            let cnt = if imm5 == 0 { 32u32 } else { imm5 };
            let src = self.r[rn3];
            let bit = self.u(0, 4);
            let sh_t = self.u(1, 4);
            let mut ops = Vec::with_capacity(10);
            let (mnem, pop) = match op11 {
                0 => {
                    ops.push(op_bin(
                        PcodeOp::IntLeft,
                        sh_t,
                        src,
                        self.c(u64::from(cnt - 1), 4),
                    ));
                    ops.push(op_bin(PcodeOp::IntAnd, bit, sh_t, self.c(0x8000_0000, 4)));
                    ("lsls", PcodeOp::IntLeft)
                }
                1 => {
                    ops.push(op_bin(
                        PcodeOp::IntRight,
                        sh_t,
                        src,
                        self.c(u64::from(cnt - 1), 4),
                    ));
                    ops.push(op_bin(PcodeOp::IntAnd, bit, sh_t, self.c(1, 4)));
                    ("lsrs", PcodeOp::IntRight)
                }
                _ => {
                    ops.push(op_bin(
                        PcodeOp::IntSRight,
                        sh_t,
                        src,
                        self.c(u64::from(cnt - 1), 4),
                    ));
                    ops.push(op_bin(PcodeOp::IntAnd, bit, sh_t, self.c(1, 4)));
                    ("asrs", PcodeOp::IntSRight)
                }
            };
            ops.push(op_bin(PcodeOp::IntNotEqual, self.tmp_cy, bit, self.c(0, 4)));
            ops.push(op_bin(pop, self.r[rd3], src, self.c(u64::from(cnt), 4)));
            self.emit_resflags(&mut ops, self.r[rd3]);
            ops.push(op_copy(self.cy, self.tmp_cy));
            self.emit_commit_zn(&mut ops);
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                mnem.to_string(),
                if exec_only {
                    String::new()
                } else {
                    format!("{},{},#{cnt:#x}", REG_NAMES[rd3], REG_NAMES[rn3])
                },
                ops,
            ));
        }

        // `mov Hrd, Hrm` (`op8 == 0x46`, skip `rd == 15` and `rd == 14 && (rm & 7) == 7` which sets `LRset=1`)
        if op8 == 0x46 {
            let rd = usize::from(((h >> 4) & 8) | (h & 7));
            let rm = usize::from((h >> 3) & 0xf);
            if rd == 15 || (rd == 14 && (rm & 7) == 7) {
                return None;
            }
            let src = if rm == 15 {
                self.c(u64::from(pc32.wrapping_add(4)), 4)
            } else {
                self.r[rm]
            };
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                "mov".to_string(),
                if exec_only {
                    String::new()
                } else {
                    format!("{},{}", REG_NAMES[rd], REG_NAMES[rm])
                },
                vec![op_copy(self.r[rd], src)],
            ));
        }

        // `add Hrd, Hrm` (`op8 == 0x44`, `rd != 15`)
        if op8 == 0x44 {
            let rd = usize::from(((h >> 4) & 8) | (h & 7));
            let rm = usize::from((h >> 3) & 0xf);
            if rd == 15 {
                return None;
            }
            let src = if rm == 15 {
                self.c(u64::from(pc32.wrapping_add(4)), 4)
            } else {
                self.r[rm]
            };
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                "add".to_string(),
                if exec_only {
                    String::new()
                } else {
                    format!("{},{}", REG_NAMES[rd], REG_NAMES[rm])
                },
                vec![op_bin(PcodeOp::IntAdd, self.r[rd], self.r[rd], src)],
            ));
        }

        // `cmp Hrn, Hrm` (`op8 == 0x45`, `rn != 15 && rm != 15`)
        if op8 == 0x45 {
            let rn = usize::from(((h >> 4) & 8) | (h & 7));
            let rm = usize::from((h >> 3) & 0xf);
            if rn == 15 || rm == 15 {
                return None;
            }
            let tmp = self.u(0, 4);
            let mut ops = Vec::with_capacity(9);
            self.emit_subflags(&mut ops, self.r[rn], self.r[rm]);
            ops.push(op_bin(PcodeOp::IntSub, tmp, self.r[rn], self.r[rm]));
            self.emit_resflags(&mut ops, tmp);
            self.emit_commit_czno(&mut ops);
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                "cmp".to_string(),
                if exec_only {
                    String::new()
                } else {
                    format!("{},{}", REG_NAMES[rn], REG_NAMES[rm])
                },
                ops,
            ));
        }

        // `bx Hrm` (`0x4700..=0x477f`, `bits[2:0] == 0`, `rm != 15`)
        if (h & 0xff87) == 0x4700 {
            let rm = usize::from((h >> 3) & 0xf);
            if rm == 15 {
                return None;
            }
            let mut ops = Vec::with_capacity(7);
            self.emit_bx_write_pc(&mut ops, self.r[rm]);
            let ctrl = if rm == 14 {
                PcodeOp::Return
            } else {
                PcodeOp::BranchInd
            };
            ops.push(op_ctrl(ctrl, self.r[15]));
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                "bx".to_string(),
                if exec_only {
                    String::new()
                } else {
                    REG_NAMES[rm].to_string()
                },
                ops,
            ));
        }

        // `adds`/`subs` 3-reg and 3-bit imm (`op9 in 0x0c..=0x0f`)
        if (0x0c..=0x0f).contains(&op9) {
            let is_sub = (op9 & 1) != 0;
            let is_imm = (op9 & 2) != 0;
            let imm3 = u64::from((h >> 6) & 7);
            let rhs = if is_imm { self.c(imm3, 4) } else { self.r[rm3] };
            let mut ops = Vec::with_capacity(9);
            if is_sub {
                self.emit_subflags(&mut ops, self.r[rn3], rhs);
                ops.push(op_bin(PcodeOp::IntSub, self.r[rd3], self.r[rn3], rhs));
            } else {
                self.emit_addflags(&mut ops, self.r[rn3], rhs);
                ops.push(op_bin(PcodeOp::IntAdd, self.r[rd3], self.r[rn3], rhs));
            }
            self.emit_resflags(&mut ops, self.r[rd3]);
            self.emit_commit_czno(&mut ops);
            let mnem = if is_sub { "subs" } else { "adds" };
            let txt = if exec_only {
                String::new()
            } else if is_imm {
                format!("{},{},#{imm3:#x}", REG_NAMES[rd3], REG_NAMES[rn3])
            } else {
                format!("{},{},{}", REG_NAMES[rd3], REG_NAMES[rn3], REG_NAMES[rm3])
            };
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                mnem.to_string(),
                txt,
                ops,
            ));
        }

        // `movs`/`cmp`/`adds`/`subs` 8-bit imm (`op11 in 4..=7`)
        if (4..=7).contains(&op11) {
            let imm8 = u64::from(h & 0xff);
            let cv = self.c(imm8, 4);
            let mut ops = Vec::with_capacity(9);
            let mnem = match op11 {
                4 => {
                    ops.push(op_copy(self.r[rd8], cv));
                    self.emit_resflags(&mut ops, self.r[rd8]);
                    self.emit_commit_zn(&mut ops);
                    "movs"
                }
                5 => {
                    let tmp = self.u(0, 4);
                    self.emit_subflags(&mut ops, self.r[rd8], cv);
                    ops.push(op_bin(PcodeOp::IntSub, tmp, self.r[rd8], cv));
                    self.emit_resflags(&mut ops, tmp);
                    self.emit_commit_czno(&mut ops);
                    "cmp"
                }
                6 => {
                    self.emit_addflags(&mut ops, self.r[rd8], cv);
                    ops.push(op_bin(PcodeOp::IntAdd, self.r[rd8], self.r[rd8], cv));
                    self.emit_resflags(&mut ops, self.r[rd8]);
                    self.emit_commit_czno(&mut ops);
                    "adds"
                }
                _ => {
                    self.emit_subflags(&mut ops, self.r[rd8], cv);
                    ops.push(op_bin(PcodeOp::IntSub, self.r[rd8], self.r[rd8], cv));
                    self.emit_resflags(&mut ops, self.r[rd8]);
                    self.emit_commit_czno(&mut ops);
                    "subs"
                }
            };
            let txt = if exec_only {
                String::new()
            } else {
                format!("{},#{imm8:#x}", REG_NAMES[rd8])
            };
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                mnem.to_string(),
                txt,
                ops,
            ));
        }

        // `ands`/`eors`/`cmp`/`orrs` low-reg (`op6 in 0x100, 0x101, 0x10a, 0x10c`)
        if matches!(op6, 0x100 | 0x101 | 0x10a | 0x10c) {
            let mut ops = Vec::with_capacity(9);
            let mnem = match op6 {
                0x100 | 0x101 | 0x10c => {
                    let (m, pop) = match op6 {
                        0x100 => ("ands", PcodeOp::IntAnd),
                        0x101 => ("eors", PcodeOp::IntXor),
                        _ => ("orrs", PcodeOp::IntOr),
                    };
                    ops.push(op_bin(pop, self.r[rd3], self.r[rd3], self.r[rn3]));
                    self.emit_resflags(&mut ops, self.r[rd3]);
                    self.emit_commit_zn(&mut ops);
                    m
                }
                _ => {
                    let tmp = self.u(0, 4);
                    self.emit_subflags(&mut ops, self.r[rd3], self.r[rn3]);
                    ops.push(op_bin(PcodeOp::IntSub, tmp, self.r[rd3], self.r[rn3]));
                    self.emit_resflags(&mut ops, tmp);
                    self.emit_commit_czno(&mut ops);
                    "cmp"
                }
            };
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                mnem.to_string(),
                if exec_only {
                    String::new()
                } else {
                    format!("{},{}", REG_NAMES[rd3], REG_NAMES[rn3])
                },
                ops,
            ));
        }

        // `ldr`/`str` (word/halfword/byte) `[Rn, Rm]` (`op9 in 0x28..=0x2e`)
        if matches!(op9, 0x28..=0x2a | 0x2c..=0x2e) {
            let (mnem, is_load, sz) = match op9 {
                0x28 => ("str", false, 4u32),
                0x29 => ("strh", false, 2),
                0x2a => ("strb", false, 1),
                0x2c => ("ldr", true, 4),
                0x2d => ("ldrh", true, 2),
                _ => ("ldrb", true, 1),
            };
            let ea = self.u(0, 4);
            let mut ops = Vec::with_capacity(4);
            ops.push(op_bin(PcodeOp::IntAdd, ea, self.r[rn3], self.r[rm3]));
            self.emit_mem_op(&mut ops, is_load, sz, self.r[rd3], ea);
            let txt = if exec_only {
                String::new()
            } else {
                format!("{},[{},{}]", REG_NAMES[rd3], REG_NAMES[rn3], REG_NAMES[rm3])
            };
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                mnem.to_string(),
                txt,
                ops,
            ));
        }

        // `ldr`/`str` (word/byte/halfword) `[Rn, #imm5*scale]` (`op11 in 0x0c..=0x11`)
        if (0x0c..=0x11).contains(&op11) {
            let (mnem, is_load, sz, shift) = match op11 {
                0x0c => ("str", false, 4u32, 2u32),
                0x0d => ("ldr", true, 4, 2),
                0x0e => ("strb", false, 1, 0),
                0x0f => ("ldrb", true, 1, 0),
                0x10 => ("strh", false, 2, 1),
                _ => ("ldrh", true, 2, 1),
            };
            let imm = u64::from((h >> 6) & 0x1f) << shift;
            let ea = self.u(0, 4);
            let mut ops = Vec::with_capacity(4);
            ops.push(op_bin(PcodeOp::IntAdd, ea, self.r[rn3], self.c(imm, 4)));
            self.emit_mem_op(&mut ops, is_load, sz, self.r[rd3], ea);
            let txt = if exec_only {
                String::new()
            } else {
                format!("{},[{},#{imm:#x}]", REG_NAMES[rd3], REG_NAMES[rn3])
            };
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                mnem.to_string(),
                txt,
                ops,
            ));
        }

        // `ldr`/`str` `[sp, #imm8*4]` (`op11 in 0x12..=0x13`)
        if op11 == 0x12 || op11 == 0x13 {
            let is_load = op11 == 0x13;
            let imm = u64::from(h & 0xff) << 2;
            let ea = self.u(0, 4);
            let mut ops = Vec::with_capacity(3);
            ops.push(op_bin(PcodeOp::IntAdd, ea, self.r[13], self.c(imm, 4)));
            self.emit_mem_op(&mut ops, is_load, 4, self.r[rd8], ea);
            let txt = if exec_only {
                String::new()
            } else {
                format!("{},[sp,#{imm:#x}]", REG_NAMES[rd8])
            };
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                if is_load { "ldr" } else { "str" }.to_string(),
                txt,
                ops,
            ));
        }

        // `add Rd, sp, #imm8*4` (`op11 == 0x15`)
        if op11 == 0x15 {
            let imm = u64::from(h & 0xff) << 2;
            let txt = if exec_only {
                String::new()
            } else {
                format!("{},sp,#{imm:#x}", REG_NAMES[rd8])
            };
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                "add".to_string(),
                txt,
                vec![op_bin(
                    PcodeOp::IntAdd,
                    self.r[rd8],
                    self.r[13],
                    self.c(imm, 4),
                )],
            ));
        }

        // `add sp, #imm7*4` / `sub sp, #imm7*4` (`h >> 7 in 0x160..=0x161`)
        let op7 = h >> 7;
        if op7 == 0x160 || op7 == 0x161 {
            let is_sub = op7 == 0x161;
            let imm = u64::from(h & 0x7f) << 2;
            let pop = if is_sub {
                PcodeOp::IntSub
            } else {
                PcodeOp::IntAdd
            };
            let txt = if exec_only {
                String::new()
            } else {
                format!("sp,#{imm:#x}")
            };
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                if is_sub { "sub" } else { "add" }.to_string(),
                txt,
                vec![op_bin(pop, self.r[13], self.r[13], self.c(imm, 4))],
            ));
        }

        // `cbz` / `cbnz` (`(h & 0xf500) == 0xb100`)
        if (h & 0xf500) == 0xb100 {
            let is_nz = ((h >> 11) & 1) != 0;
            let off = (u32::from((h >> 9) & 1) << 6) | (u32::from((h >> 3) & 0x1f) << 1);
            let target = pc32.wrapping_add(4).wrapping_add(off);
            let cond = self.u(0, 1);
            let pop = if is_nz {
                PcodeOp::IntNotEqual
            } else {
                PcodeOp::IntEqual
            };
            let ops = vec![
                op_bin(pop, cond, self.r[rd3], self.c(0, 4)),
                op_cbranch(ram_vn(self.ram_sp, u64::from(target), 4), cond),
            ];
            let txt = if exec_only {
                String::new()
            } else {
                format!("{},{target:#x}", REG_NAMES[rd3])
            };
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                if is_nz { "cbnz" } else { "cbz" }.to_string(),
                txt,
                ops,
            ));
        }

        // `b<cc> Addr8` (`h >> 12 == 0xd`, `cond < 14`)
        if (h >> 12) == 0xd {
            let cc = usize::from((h >> 8) & 0xf);
            if cc < 14 {
                let off = i32::from((h & 0xff) as i8) << 1;
                let target = pc32.wrapping_add(4).wrapping_add(off as u32);
                let cond = self.u(0, 1);
                let mut ops = Vec::with_capacity(4);
                self.emit_cond(&mut ops, cc, cond);
                ops.push(op_cbranch(ram_vn(self.ram_sp, u64::from(target), 4), cond));
                return Some(Self::finish(
                    addr,
                    2,
                    ctx,
                    exec_only,
                    format!("b{}", COND_NAMES[cc]),
                    if exec_only {
                        String::new()
                    } else {
                        format!("{target:#x}")
                    },
                    ops,
                ));
            }
        }

        // `b Addr11` (`op11 == 0x1c`)
        if op11 == 0x1c {
            let raw = u32::from(h & 0x7ff);
            let off = ((raw << 21) as i32 >> 20) as u32;
            let target = pc32.wrapping_add(4).wrapping_add(off);
            let ops = vec![op_ctrl(
                PcodeOp::Branch,
                ram_vn(self.ram_sp, u64::from(target), 4),
            )];
            return Some(Self::finish(
                addr,
                2,
                ctx,
                exec_only,
                "b".to_string(),
                if exec_only {
                    String::new()
                } else {
                    format!("{target:#x}")
                },
                ops,
            ));
        }

        None
    }

    pub(super) fn decode_thumb32(
        &self,
        addr: Address,
        h1: u16,
        h2: u16,
        ctx: ContextState,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let pc32 = addr.offset as u32;

        // `ldr.w`/`str.w`/`ldrh.w`/`strh.w`/`ldrb.w`/`strb.w` `[Rn, #imm12]` (`rn != 15 && rt != 15`)
        let h1_hi = h1 >> 4;
        if matches!(h1_hi, 0xf88..=0xf8d) {
            let rn = usize::from(h1 & 0xf);
            let rt = usize::from((h2 >> 12) & 0xf);
            if rn == 15 || rt == 15 {
                return None;
            }
            let imm12 = u64::from(h2 & 0xfff);
            let (mnem, is_load, sz) = match h1_hi {
                0xf88 => ("strb.w", false, 1u32),
                0xf89 => ("ldrb.w", true, 1),
                0xf8a => ("strh.w", false, 2),
                0xf8b => ("ldrh.w", true, 2),
                0xf8c => ("str.w", false, 4),
                _ => ("ldr.w", true, 4),
            };
            let ea = self.u(0, 4);
            let mut ops = Vec::with_capacity(4);
            ops.push(op_bin(PcodeOp::IntAdd, ea, self.r[rn], self.c(imm12, 4)));
            self.emit_mem_op(&mut ops, is_load, sz, self.r[rt], ea);
            let txt = if exec_only {
                String::new()
            } else {
                format!("{},[{},#{imm12:#x}]", REG_NAMES[rt], REG_NAMES[rn])
            };
            return Some(Self::finish(
                addr,
                4,
                ctx,
                exec_only,
                mnem.to_string(),
                txt,
                ops,
            ));
        }

        // `movw Rd, #imm16` / `movt Rd, #imm16`
        if (h1 & 0xfb70) == 0xf240 && (h2 & 0x8000) == 0 {
            let is_top = ((h1 >> 7) & 1) != 0;
            let rd = usize::from((h2 >> 8) & 0xf);
            if rd == 13 || rd == 15 {
                return None;
            }
            let i_bit = u64::from((h1 >> 10) & 1);
            let imm4 = u64::from(h1 & 0xf);
            let imm3 = u64::from((h2 >> 12) & 7);
            let imm8 = u64::from(h2 & 0xff);
            let val = (imm4 << 12) | (i_bit << 11) | (imm3 << 8) | imm8;
            let mut ops = Vec::with_capacity(4);
            if is_top {
                let lo = self.u(0, 4);
                ops.push(op_bin(PcodeOp::IntAnd, lo, self.r[rd], self.c(0xffff, 4)));
                ops.push(op_bin(PcodeOp::IntOr, self.r[rd], lo, self.c(val << 16, 4)));
            } else {
                ops.push(op_copy(self.r[rd], self.c(val, 4)));
                self.emit_resflags(&mut ops, self.r[rd]);
            }
            return Some(Self::finish(
                addr,
                4,
                ctx,
                exec_only,
                if is_top { "movt" } else { "movw" }.to_string(),
                if exec_only {
                    String::new()
                } else {
                    format!("{},#{val:#x}", REG_NAMES[rd])
                },
                ops,
            ));
        }

        // `b<cc>.w ThAddr20` (`(h1 & 0xf800) == 0xf000 && (h2 & 0xd000) == 0x8000`, `cc < 14`)
        if (h1 & 0xf800) == 0xf000 && (h2 & 0xd000) == 0x8000 {
            let cc = usize::from((h1 >> 6) & 0xf);
            if cc < 14 {
                let s = u32::from((h1 >> 10) & 1);
                let j1 = u32::from((h2 >> 13) & 1);
                let j2 = u32::from((h2 >> 11) & 1);
                let imm6 = u32::from(h1 & 0x3f);
                let imm11 = u32::from(h2 & 0x7ff);
                let mut off = (j2 << 19) | (j1 << 18) | (imm6 << 12) | (imm11 << 1);
                if s != 0 {
                    off |= 0xfff0_0000;
                }
                let target = pc32.wrapping_add(4).wrapping_add(off);
                let cond = self.u(0, 1);
                let mut ops = Vec::with_capacity(4);
                self.emit_cond(&mut ops, cc, cond);
                ops.push(op_cbranch(ram_vn(self.ram_sp, u64::from(target), 4), cond));
                return Some(Self::finish(
                    addr,
                    4,
                    ctx,
                    exec_only,
                    format!("b{}.w", COND_NAMES[cc]),
                    if exec_only {
                        String::new()
                    } else {
                        format!("{target:#x}")
                    },
                    ops,
                ));
            }
        }

        // `bl ThAddr24` / `b.w ThAddr24`
        if (h1 & 0xf800) == 0xf000 && matches!(h2 & 0xd000, 0x9000 | 0xd000) {
            let is_bl = (h2 & 0x4000) != 0;
            let s = u32::from((h1 >> 10) & 1);
            let j1 = u32::from((h2 >> 13) & 1);
            let j2 = u32::from((h2 >> 11) & 1);
            let imm10 = u32::from(h1 & 0x3ff);
            let imm11 = u32::from(h2 & 0x7ff);
            let i1 = (j1 ^ s ^ 1) & 1;
            let i2 = (j2 ^ s ^ 1) & 1;
            let mut off = (i1 << 23) | (i2 << 22) | (imm10 << 12) | (imm11 << 1);
            if s != 0 {
                off |= 0xff00_0000;
            }
            let target = pc32.wrapping_add(4).wrapping_add(off);
            let (mnem, ops) = if is_bl {
                let mut ops = Vec::with_capacity(4);
                ops.push(op_copy(
                    self.r[14],
                    self.c(u64::from(pc32.wrapping_add(4) | 1), 4),
                ));
                self.emit_set_thumb_mode(&mut ops, self.c(1, 1));
                ops.push(op_ctrl(
                    PcodeOp::Call,
                    ram_vn(self.ram_sp, u64::from(target), 4),
                ));
                ("bl", ops)
            } else {
                (
                    "b.w",
                    vec![op_ctrl(
                        PcodeOp::Branch,
                        ram_vn(self.ram_sp, u64::from(target), 4),
                    )],
                )
            };
            return Some(Self::finish(
                addr,
                4,
                ctx,
                exec_only,
                mnem.to_string(),
                if exec_only {
                    String::new()
                } else {
                    format!("{target:#x}")
                },
                ops,
            ));
        }

        None
    }
}

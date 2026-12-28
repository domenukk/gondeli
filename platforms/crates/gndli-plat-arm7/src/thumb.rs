// SPDX-License-Identifier: MIT OR Apache-2.0
//! Thumb16 (ARMv4T) instruction decoder and executor covering all 19 formats.

use crate::bus::BusArm7;
use crate::cpu::{
    Arm7, LdmStmArgs, adc_flags, add_flags, mul_internal_cycles, sbc_flags, shift_imm, shift_reg,
    sub_flags,
};

/// Executes a single already-fetched 16-bit Thumb instruction.
pub(crate) fn exec_thumb(cpu: &mut Arm7, bus: &mut impl BusArm7, op: u16, instr_pc: u32) -> u32 {
    let top3 = op >> 13;
    match top3 {
        0 => {
            if (op & 0x1800) == 0x1800 {
                // Format 2: Add / subtract.
                exec_add_sub(cpu, op)
            } else {
                // Format 1: Move shifted register.
                exec_move_shifted(cpu, op)
            }
        }
        1 => {
            // Format 3: Move / compare / add / subtract immediate.
            exec_imm_alu(cpu, op)
        }
        2 => {
            let sub = (op >> 10) & 0x7;
            match sub {
                // Format 4: ALU operations.
                0 => exec_alu(cpu, op),
                // Format 5: Hi register operations / BX.
                1 => exec_hi_reg(cpu, op, instr_pc),
                // Format 6: PC-relative load.
                2 | 3 => {
                    let rd = ((op >> 8) & 0x7) as usize;
                    let word8 = u32::from(op & 0xFF) << 2;
                    let addr = (instr_pc.wrapping_add(4) & !3).wrapping_add(word8);
                    cpu.r[rd] = bus.read32(addr);
                    3
                }
                _ => {
                    if (op & (1 << 9)) == 0 {
                        // Format 7: Load/store with register offset.
                        exec_ldr_str_reg(cpu, bus, op)
                    } else {
                        // Format 8: Load/store sign-extended byte/halfword.
                        exec_ldr_str_signed(cpu, bus, op)
                    }
                }
            }
        }
        // Format 9: Load/store with immediate offset.
        3 => exec_ldr_str_imm(cpu, bus, op),
        4 => {
            if (op & (1 << 12)) == 0 {
                // Format 10: Load/store halfword.
                exec_ldr_str_half(cpu, bus, op)
            } else {
                // Format 11: SP-relative load/store.
                exec_ldr_str_sp(cpu, bus, op)
            }
        }
        5 => {
            if (op & (1 << 12)) == 0 {
                // Format 12: Load address (PC or SP).
                let use_sp = (op & (1 << 11)) != 0;
                let rd = ((op >> 8) & 0x7) as usize;
                let off = u32::from(op & 0xFF) << 2;
                let base = if use_sp {
                    cpu.r[13]
                } else {
                    instr_pc.wrapping_add(4) & !3
                };
                cpu.r[rd] = base.wrapping_add(off);
                1
            } else {
                exec_sp_push_pop(cpu, bus, op, instr_pc)
            }
        }
        6 => {
            if (op & (1 << 12)) == 0 {
                // Format 15: Multiple load/store (LDMIA / STMIA).
                let is_load = (op & (1 << 11)) != 0;
                let rb = ((op >> 8) & 0x7) as usize;
                let rlist = op & 0xFF;
                let args = LdmStmArgs {
                    base_reg: rb,
                    reg_list: rlist,
                    pre_index: false,
                    add_offset: true,
                    psr_or_user: false,
                    writeback: true,
                    is_load,
                    instr_pc,
                };
                cpu.exec_ldm_stm(bus, args)
            } else {
                let cond = u32::from((op >> 8) & 0xF);
                if cond == 0xF {
                    // Format 17: Software interrupt.
                    let comment = (op & 0xFF) as u8;
                    if !bus.swi(comment, cpu) {
                        cpu.enter_swi(instr_pc.wrapping_add(2));
                    }
                    3
                } else if cond == 0xE {
                    cpu.enter_undef(instr_pc.wrapping_add(2));
                    4
                } else {
                    // Format 16: Conditional branch.
                    if cpu.cond_passed(cond) {
                        let soff = i32::from((op & 0xFF) as i8) << 1;
                        cpu.r[15] = instr_pc.wrapping_add(4).wrapping_add(soff as u32) & !1;
                        3
                    } else {
                        1
                    }
                }
            }
        }
        _ => {
            if (op & (1 << 12)) == 0 {
                if (op & (1 << 11)) == 0 {
                    // Format 18: Unconditional branch.
                    let off11 = u32::from(op & 0x7FF);
                    let signed = ((off11 << 21) as i32) >> 20;
                    cpu.r[15] = instr_pc.wrapping_add(4).wrapping_add(signed as u32) & !1;
                    3
                } else {
                    cpu.enter_undef(instr_pc.wrapping_add(2));
                    4
                }
            } else {
                // Format 19: Long branch with link (BL prefix + suffix).
                let off11 = u32::from(op & 0x7FF);
                if (op & (1 << 11)) == 0 {
                    let signed = ((off11 << 21) as i32) >> 9;
                    cpu.r[14] = instr_pc.wrapping_add(4).wrapping_add(signed as u32);
                    1
                } else {
                    let next = instr_pc.wrapping_add(2);
                    let target = cpu.r[14].wrapping_add(off11 << 1);
                    cpu.r[14] = next | 1;
                    cpu.r[15] = target & !1;
                    3
                }
            }
        }
    }
}

fn exec_move_shifted(cpu: &mut Arm7, op: u16) -> u32 {
    let stype = u32::from((op >> 11) & 0x3);
    let amt = u32::from((op >> 6) & 0x1F);
    let rs = ((op >> 3) & 0x7) as usize;
    let rd = (op & 0x7) as usize;
    let res = shift_imm(cpu.r[rs], stype, amt, cpu.carry_flag());
    cpu.r[rd] = res.value;
    cpu.set_nzc(res.value, res.carry);
    1
}

fn exec_add_sub(cpu: &mut Arm7, op: u16) -> u32 {
    let is_imm = (op & (1 << 10)) != 0;
    let is_sub = (op & (1 << 9)) != 0;
    let rn_or_imm = u32::from((op >> 6) & 0x7);
    let rs = ((op >> 3) & 0x7) as usize;
    let rd = (op & 0x7) as usize;
    let lhs = cpu.r[rs];
    let rhs = if is_imm {
        rn_or_imm
    } else {
        cpu.r[rn_or_imm as usize]
    };
    let alu = if is_sub {
        sub_flags(lhs, rhs)
    } else {
        add_flags(lhs, rhs)
    };
    cpu.r[rd] = alu.value;
    cpu.set_nzcv(alu);
    1
}

fn exec_imm_alu(cpu: &mut Arm7, op: u16) -> u32 {
    let kind = (op >> 11) & 0x3;
    let rd = ((op >> 8) & 0x7) as usize;
    let imm = u32::from(op & 0xFF);
    match kind {
        0 => {
            cpu.r[rd] = imm;
            cpu.set_nz(imm);
        }
        1 => {
            cpu.set_nzcv(sub_flags(cpu.r[rd], imm));
        }
        2 => {
            let alu = add_flags(cpu.r[rd], imm);
            cpu.r[rd] = alu.value;
            cpu.set_nzcv(alu);
        }
        _ => {
            let alu = sub_flags(cpu.r[rd], imm);
            cpu.r[rd] = alu.value;
            cpu.set_nzcv(alu);
        }
    }
    1
}

fn exec_alu(cpu: &mut Arm7, op: u16) -> u32 {
    let kind = (op >> 6) & 0xF;
    let rs = ((op >> 3) & 0x7) as usize;
    let rd = (op & 0x7) as usize;
    let a = cpu.r[rd];
    let b = cpu.r[rs];
    let carry_in = cpu.carry_flag();
    match kind {
        0x0 => {
            let v = a & b;
            cpu.r[rd] = v;
            cpu.set_nz(v);
            1
        }
        0x1 => {
            let v = a ^ b;
            cpu.r[rd] = v;
            cpu.set_nz(v);
            1
        }
        0x2 => {
            let s = shift_reg(a, 0, b, carry_in);
            cpu.r[rd] = s.value;
            cpu.set_nzc(s.value, s.carry);
            2
        }
        0x3 => {
            let s = shift_reg(a, 1, b, carry_in);
            cpu.r[rd] = s.value;
            cpu.set_nzc(s.value, s.carry);
            2
        }
        0x4 => {
            let s = shift_reg(a, 2, b, carry_in);
            cpu.r[rd] = s.value;
            cpu.set_nzc(s.value, s.carry);
            2
        }
        0x5 => {
            let alu = adc_flags(a, b, carry_in);
            cpu.r[rd] = alu.value;
            cpu.set_nzcv(alu);
            1
        }
        0x6 => {
            let alu = sbc_flags(a, b, carry_in);
            cpu.r[rd] = alu.value;
            cpu.set_nzcv(alu);
            1
        }
        0x7 => {
            let s = shift_reg(a, 3, b, carry_in);
            cpu.r[rd] = s.value;
            cpu.set_nzc(s.value, s.carry);
            2
        }
        0x8 => {
            cpu.set_nz(a & b);
            1
        }
        0x9 => {
            let alu = sub_flags(0, b);
            cpu.r[rd] = alu.value;
            cpu.set_nzcv(alu);
            1
        }
        0xA => {
            cpu.set_nzcv(sub_flags(a, b));
            1
        }
        0xB => {
            cpu.set_nzcv(add_flags(a, b));
            1
        }
        0xC => {
            let v = a | b;
            cpu.r[rd] = v;
            cpu.set_nz(v);
            1
        }
        0xD => {
            let v = a.wrapping_mul(b);
            cpu.r[rd] = v;
            cpu.set_nz(v);
            1 + mul_internal_cycles(a, true)
        }
        0xE => {
            let v = a & !b;
            cpu.r[rd] = v;
            cpu.set_nz(v);
            1
        }
        _ => {
            let v = !b;
            cpu.r[rd] = v;
            cpu.set_nz(v);
            1
        }
    }
}

fn exec_hi_reg(cpu: &mut Arm7, op: u16, instr_pc: u32) -> u32 {
    let kind = (op >> 8) & 0x3;
    let h1 = usize::from((op >> 7) & 1) << 3;
    let h2 = usize::from((op >> 6) & 1) << 3;
    let rs = h2 | usize::from((op >> 3) & 0x7);
    let rd = h1 | usize::from(op & 0x7);
    let a = cpu.read_thumb_reg(rd, instr_pc);
    let b = cpu.read_thumb_reg(rs, instr_pc);
    match kind {
        0 => {
            cpu.set_reg(rd, a.wrapping_add(b));
            if rd == 15 { 3 } else { 1 }
        }
        1 => {
            cpu.set_nzcv(sub_flags(a, b));
            1
        }
        2 => {
            cpu.set_reg(rd, b);
            if rd == 15 { 3 } else { 1 }
        }
        _ => {
            let target = if rs == 15 {
                instr_pc.wrapping_add(4) & !3
            } else {
                b
            };
            cpu.branch_exchange(target);
            3
        }
    }
}

fn exec_ldr_str_reg(cpu: &mut Arm7, bus: &mut impl BusArm7, op: u16) -> u32 {
    let is_load = (op & (1 << 11)) != 0;
    let byte = (op & (1 << 10)) != 0;
    let ro = ((op >> 6) & 0x7) as usize;
    let rb = ((op >> 3) & 0x7) as usize;
    let rd = (op & 0x7) as usize;
    let addr = cpu.r[rb].wrapping_add(cpu.r[ro]);
    if is_load {
        cpu.r[rd] = if byte {
            u32::from(bus.read8(addr))
        } else {
            Arm7::ldr32(bus, addr)
        };
        3
    } else {
        if byte {
            bus.write8(addr, cpu.r[rd] as u8);
        } else {
            bus.write32(addr & !3, cpu.r[rd]);
        }
        2
    }
}

fn exec_ldr_str_signed(cpu: &mut Arm7, bus: &mut impl BusArm7, op: u16) -> u32 {
    let h = (op & (1 << 11)) != 0;
    let s = (op & (1 << 10)) != 0;
    let ro = ((op >> 6) & 0x7) as usize;
    let rb = ((op >> 3) & 0x7) as usize;
    let rd = (op & 0x7) as usize;
    let addr = cpu.r[rb].wrapping_add(cpu.r[ro]);
    if !s && !h {
        bus.write16(addr & !1, cpu.r[rd] as u16);
        2
    } else if !s && h {
        cpu.r[rd] = Arm7::ldr16_unsigned(bus, addr);
        3
    } else if s && !h {
        cpu.r[rd] = bus.read8(addr) as i8 as i32 as u32;
        3
    } else {
        cpu.r[rd] = Arm7::ldr16_signed(bus, addr);
        3
    }
}

fn exec_ldr_str_imm(cpu: &mut Arm7, bus: &mut impl BusArm7, op: u16) -> u32 {
    let byte = (op & (1 << 12)) != 0;
    let is_load = (op & (1 << 11)) != 0;
    let off5 = u32::from((op >> 6) & 0x1F);
    let rb = ((op >> 3) & 0x7) as usize;
    let rd = (op & 0x7) as usize;
    let off = if byte { off5 } else { off5 << 2 };
    let addr = cpu.r[rb].wrapping_add(off);
    if is_load {
        cpu.r[rd] = if byte {
            u32::from(bus.read8(addr))
        } else {
            Arm7::ldr32(bus, addr)
        };
        3
    } else {
        if byte {
            bus.write8(addr, cpu.r[rd] as u8);
        } else {
            bus.write32(addr & !3, cpu.r[rd]);
        }
        2
    }
}

fn exec_ldr_str_half(cpu: &mut Arm7, bus: &mut impl BusArm7, op: u16) -> u32 {
    let is_load = (op & (1 << 11)) != 0;
    let off = u32::from((op >> 6) & 0x1F) << 1;
    let rb = ((op >> 3) & 0x7) as usize;
    let rd = (op & 0x7) as usize;
    let addr = cpu.r[rb].wrapping_add(off);
    if is_load {
        cpu.r[rd] = Arm7::ldr16_unsigned(bus, addr);
        3
    } else {
        bus.write16(addr & !1, cpu.r[rd] as u16);
        2
    }
}

fn exec_ldr_str_sp(cpu: &mut Arm7, bus: &mut impl BusArm7, op: u16) -> u32 {
    let is_load = (op & (1 << 11)) != 0;
    let rd = ((op >> 8) & 0x7) as usize;
    let off = u32::from(op & 0xFF) << 2;
    let addr = cpu.r[13].wrapping_add(off);
    if is_load {
        cpu.r[rd] = Arm7::ldr32(bus, addr);
        3
    } else {
        bus.write32(addr & !3, cpu.r[rd]);
        2
    }
}

fn exec_sp_push_pop(cpu: &mut Arm7, bus: &mut impl BusArm7, op: u16, instr_pc: u32) -> u32 {
    if (op & 0xFF00) == 0xB000 {
        // Format 13: Add offset to stack pointer.
        let neg = (op & (1 << 7)) != 0;
        let off = u32::from(op & 0x7F) << 2;
        cpu.r[13] = if neg {
            cpu.r[13].wrapping_sub(off)
        } else {
            cpu.r[13].wrapping_add(off)
        };
        1
    } else if (op & 0x0600) == 0x0400 {
        // Format 14: Push / pop registers.
        let is_load = (op & (1 << 11)) != 0;
        let pc_lr = (op & (1 << 8)) != 0;
        let mut rlist = op & 0xFF;
        if pc_lr {
            rlist |= if is_load { 1 << 15 } else { 1 << 14 };
        }
        let args = LdmStmArgs {
            base_reg: 13,
            reg_list: rlist,
            pre_index: !is_load,
            add_offset: is_load,
            psr_or_user: false,
            writeback: true,
            is_load,
            instr_pc,
        };
        cpu.exec_ldm_stm(bus, args)
    } else {
        cpu.enter_undef(instr_pc.wrapping_add(2));
        4
    }
}

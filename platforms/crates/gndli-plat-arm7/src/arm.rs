// SPDX-License-Identifier: MIT OR Apache-2.0
//! ARM32 (ARMv4T) instruction decoder and executor for [`Arm7`].

use crate::bus::BusArm7;
use crate::cpu::{
    Arm7, LdmStmArgs, ShiftResult, adc_flags, add_flags, cpsr, mul_internal_cycles, sbc_flags,
    shift_imm, shift_reg, sub_flags,
};

/// Executes a single already-fetched, condition-passing ARM32 instruction.
pub(crate) fn exec_arm(cpu: &mut Arm7, bus: &mut impl BusArm7, op: u32, instr_pc: u32) -> u32 {
    let group = (op >> 25) & 0x7;
    match group {
        0 | 1 => exec_group_01(cpu, bus, op, instr_pc),
        2 | 3 => {
            if (op & 0x0E00_0010) == 0x0600_0010 {
                cpu.enter_undef(instr_pc.wrapping_add(4));
                4
            } else {
                exec_single_data_transfer(cpu, bus, op, instr_pc)
            }
        }
        4 => exec_block_transfer(cpu, bus, op, instr_pc),
        5 => exec_branch(cpu, op, instr_pc),
        6 => {
            cpu.enter_undef(instr_pc.wrapping_add(4));
            4
        }
        _ => {
            if (op & (1 << 24)) != 0 {
                // On GBA, ARM SWI encodes the BIOS function number in bits [23:16].
                let comment = ((op >> 16) & 0xFF) as u8;
                if !bus.swi(comment, cpu) {
                    cpu.enter_swi(instr_pc.wrapping_add(4));
                }
                3
            } else {
                cpu.enter_undef(instr_pc.wrapping_add(4));
                4
            }
        }
    }
}

fn exec_group_01(cpu: &mut Arm7, bus: &mut impl BusArm7, op: u32, instr_pc: u32) -> u32 {
    let is_imm = (op & (1 << 25)) != 0;
    if !is_imm {
        if (op & 0x0FFF_FFF0) == 0x012F_FF10 {
            let rm = (op & 0xF) as usize;
            let target = cpu.read_arm_reg(rm, instr_pc);
            cpu.branch_exchange(target);
            return 3;
        }
        if (op & 0x0FC0_00F0) == 0x0000_0090 {
            return exec_mul(cpu, op, instr_pc);
        }
        if (op & 0x0F80_00F0) == 0x0080_0090 {
            return exec_mull(cpu, op, instr_pc);
        }
        if (op & 0x0FB0_0FF0) == 0x0100_0090 {
            return exec_swp(cpu, bus, op, instr_pc);
        }
        if (op & 0x0E00_0090) == 0x0000_0090 && ((op >> 5) & 3) != 0 {
            return exec_halfword_transfer(cpu, bus, op, instr_pc);
        }
        if (op & 0x0FBF_0FFF) == 0x010F_0000 {
            return exec_mrs(cpu, op);
        }
        if (op & 0x0FB0_FFF0) == 0x0120_F000 {
            let rm = (op & 0xF) as usize;
            let val = cpu.read_arm_reg(rm, instr_pc);
            return exec_msr(cpu, op, val);
        }
    } else if (op & 0x0FB0_F000) == 0x0320_F000 {
        let imm = op & 0xFF;
        let rot = ((op >> 8) & 0xF) * 2;
        return exec_msr(cpu, op, imm.rotate_right(rot));
    }

    exec_data_processing(cpu, op, instr_pc)
}

fn exec_data_processing(cpu: &mut Arm7, op: u32, instr_pc: u32) -> u32 {
    let is_imm = (op & (1 << 25)) != 0;
    let opcode = (op >> 21) & 0xF;
    let set_flags = (op & (1 << 20)) != 0;
    let rn = ((op >> 16) & 0xF) as usize;
    let rd = ((op >> 12) & 0xF) as usize;
    let carry_in = cpu.carry_flag();
    let reg_shift = !is_imm && (op & (1 << 4)) != 0;

    let shifted = if is_imm {
        let imm = op & 0xFF;
        let rot = ((op >> 8) & 0xF) * 2;
        if rot == 0 {
            ShiftResult {
                value: imm,
                carry: carry_in,
            }
        } else {
            let v = imm.rotate_right(rot);
            ShiftResult {
                value: v,
                carry: (v >> 31) != 0,
            }
        }
    } else {
        let rm = (op & 0xF) as usize;
        let stype = (op >> 5) & 3;
        let rm_val = cpu.read_arm_reg_shift(rm, instr_pc, reg_shift);
        if reg_shift {
            let rs = ((op >> 8) & 0xF) as usize;
            let amt = cpu.r[rs];
            shift_reg(rm_val, stype, amt, carry_in)
        } else {
            let amt = (op >> 7) & 0x1F;
            shift_imm(rm_val, stype, amt, carry_in)
        }
    };

    let lhs = cpu.read_arm_reg_shift(rn, instr_pc, reg_shift);
    let rhs = shifted.value;
    let mut write_rd = true;
    let mut result = 0u32;

    match opcode {
        0x0 => {
            result = lhs & rhs;
            if set_flags && rd != 15 {
                cpu.set_nzc(result, shifted.carry);
            }
        }
        0x1 => {
            result = lhs ^ rhs;
            if set_flags && rd != 15 {
                cpu.set_nzc(result, shifted.carry);
            }
        }
        0x2 => {
            let alu = sub_flags(lhs, rhs);
            result = alu.value;
            if set_flags && rd != 15 {
                cpu.set_nzcv(alu);
            }
        }
        0x3 => {
            let alu = sub_flags(rhs, lhs);
            result = alu.value;
            if set_flags && rd != 15 {
                cpu.set_nzcv(alu);
            }
        }
        0x4 => {
            let alu = add_flags(lhs, rhs);
            result = alu.value;
            if set_flags && rd != 15 {
                cpu.set_nzcv(alu);
            }
        }
        0x5 => {
            let alu = adc_flags(lhs, rhs, carry_in);
            result = alu.value;
            if set_flags && rd != 15 {
                cpu.set_nzcv(alu);
            }
        }
        0x6 => {
            let alu = sbc_flags(lhs, rhs, carry_in);
            result = alu.value;
            if set_flags && rd != 15 {
                cpu.set_nzcv(alu);
            }
        }
        0x7 => {
            let alu = sbc_flags(rhs, lhs, carry_in);
            result = alu.value;
            if set_flags && rd != 15 {
                cpu.set_nzcv(alu);
            }
        }
        0x8 => {
            write_rd = false;
            if set_flags {
                cpu.set_nzc(lhs & rhs, shifted.carry);
            }
        }
        0x9 => {
            write_rd = false;
            if set_flags {
                cpu.set_nzc(lhs ^ rhs, shifted.carry);
            }
        }
        0xA => {
            write_rd = false;
            if set_flags {
                cpu.set_nzcv(sub_flags(lhs, rhs));
            }
        }
        0xB => {
            write_rd = false;
            if set_flags {
                cpu.set_nzcv(add_flags(lhs, rhs));
            }
        }
        0xC => {
            result = lhs | rhs;
            if set_flags && rd != 15 {
                cpu.set_nzc(result, shifted.carry);
            }
        }
        0xD => {
            result = rhs;
            if set_flags && rd != 15 {
                cpu.set_nzc(result, shifted.carry);
            }
        }
        0xE => {
            result = lhs & !rhs;
            if set_flags && rd != 15 {
                cpu.set_nzc(result, shifted.carry);
            }
        }
        _ => {
            result = !rhs;
            if set_flags && rd != 15 {
                cpu.set_nzc(result, shifted.carry);
            }
        }
    }

    let mut cycles = 1 + u32::from(reg_shift);
    if write_rd {
        if rd == 15 {
            if set_flags {
                cpu.restore_cpsr_from_spsr();
            }
            cpu.set_pc(result);
            cycles += 2;
        } else {
            cpu.r[rd] = result;
        }
    }
    cycles
}

fn exec_mul(cpu: &mut Arm7, op: u32, instr_pc: u32) -> u32 {
    let accumulate = (op & (1 << 21)) != 0;
    let set_flags = (op & (1 << 20)) != 0;
    let rd = ((op >> 16) & 0xF) as usize;
    let rn = ((op >> 12) & 0xF) as usize;
    let rs = ((op >> 8) & 0xF) as usize;
    let rm = (op & 0xF) as usize;

    let rm_val = cpu.read_arm_reg(rm, instr_pc);
    let rs_val = cpu.read_arm_reg(rs, instr_pc);
    let mut res = rm_val.wrapping_mul(rs_val);
    if accumulate {
        res = res.wrapping_add(cpu.read_arm_reg(rn, instr_pc));
    }
    if rd != 15 {
        cpu.r[rd] = res;
    }
    if set_flags {
        cpu.set_nz(res);
    }
    1 + u32::from(accumulate) + mul_internal_cycles(rs_val, true)
}

fn exec_mull(cpu: &mut Arm7, op: u32, instr_pc: u32) -> u32 {
    let signed = (op & (1 << 22)) != 0;
    let accumulate = (op & (1 << 21)) != 0;
    let set_flags = (op & (1 << 20)) != 0;
    let rd_hi = ((op >> 16) & 0xF) as usize;
    let rd_lo = ((op >> 12) & 0xF) as usize;
    let rs = ((op >> 8) & 0xF) as usize;
    let rm = (op & 0xF) as usize;

    let rm_val = cpu.read_arm_reg(rm, instr_pc);
    let rs_val = cpu.read_arm_reg(rs, instr_pc);
    let mut acc = if signed {
        (i64::from(rm_val as i32) * i64::from(rs_val as i32)) as u64
    } else {
        u64::from(rm_val) * u64::from(rs_val)
    };
    if accumulate {
        let cur = (u64::from(cpu.read_arm_reg(rd_hi, instr_pc)) << 32)
            | u64::from(cpu.read_arm_reg(rd_lo, instr_pc));
        acc = acc.wrapping_add(cur);
    }
    let lo = acc as u32;
    let hi = (acc >> 32) as u32;
    if rd_lo != 15 {
        cpu.r[rd_lo] = lo;
    }
    if rd_hi != 15 {
        cpu.r[rd_hi] = hi;
    }
    if set_flags {
        cpu.cpsr &= !(cpsr::N | cpsr::Z);
        if (hi & 0x8000_0000) != 0 {
            cpu.cpsr |= cpsr::N;
        }
        if acc == 0 {
            cpu.cpsr |= cpsr::Z;
        }
    }
    2 + u32::from(accumulate) + mul_internal_cycles(rs_val, signed)
}

fn exec_mrs(cpu: &mut Arm7, op: u32) -> u32 {
    let use_spsr = (op & (1 << 22)) != 0;
    let rd = ((op >> 12) & 0xF) as usize;
    let val = if use_spsr { cpu.spsr() } else { cpu.cpsr };
    if rd != 15 {
        cpu.r[rd] = val;
    }
    1
}

fn exec_msr(cpu: &mut Arm7, op: u32, val: u32) -> u32 {
    let use_spsr = (op & (1 << 22)) != 0;
    let field_mask = (op >> 16) & 0xF;
    let privileged = cpu.mode() != cpsr::MODE_USR;

    let mut mask = 0u32;
    if (field_mask & 0x1) != 0 && privileged {
        mask |= 0x0000_00FF;
    }
    if (field_mask & 0x2) != 0 && privileged {
        mask |= 0x0000_FF00;
    }
    if (field_mask & 0x4) != 0 && privileged {
        mask |= 0x00FF_0000;
    }
    if (field_mask & 0x8) != 0 {
        mask |= 0xFF00_0000;
    }

    if use_spsr {
        let updated = (cpu.spsr() & !mask) | (val & mask);
        cpu.set_spsr(updated);
    } else {
        // Software MSR must not alter the Thumb state bit on ARMv4T.
        mask &= !cpsr::T;
        let updated = (cpu.cpsr & !mask) | (val & mask);
        cpu.set_cpsr(updated);
    }
    1
}

fn exec_swp(cpu: &mut Arm7, bus: &mut impl BusArm7, op: u32, instr_pc: u32) -> u32 {
    let byte = (op & (1 << 22)) != 0;
    let rn = ((op >> 16) & 0xF) as usize;
    let rd = ((op >> 12) & 0xF) as usize;
    let rm = (op & 0xF) as usize;

    let addr = cpu.read_arm_reg(rn, instr_pc);
    let write_val = cpu.read_arm_reg(rm, instr_pc);
    let old = if byte {
        let prev = u32::from(bus.read8(addr));
        bus.write8(addr, write_val as u8);
        prev
    } else {
        let prev = Arm7::ldr32(bus, addr);
        bus.write32(addr & !3, write_val);
        prev
    };
    if rd != 15 {
        cpu.r[rd] = old;
    }
    4
}

fn exec_single_data_transfer(
    cpu: &mut Arm7,
    bus: &mut impl BusArm7,
    op: u32,
    instr_pc: u32,
) -> u32 {
    let is_reg = (op & (1 << 25)) != 0;
    let pre = (op & (1 << 24)) != 0;
    let add = (op & (1 << 23)) != 0;
    let byte = (op & (1 << 22)) != 0;
    let writeback = (op & (1 << 21)) != 0 || !pre;
    let is_load = (op & (1 << 20)) != 0;
    let rn = ((op >> 16) & 0xF) as usize;
    let rd = ((op >> 12) & 0xF) as usize;

    let offset = if is_reg {
        let rm = (op & 0xF) as usize;
        let stype = (op >> 5) & 3;
        let amt = (op >> 7) & 0x1F;
        shift_imm(cpu.read_arm_reg(rm, instr_pc), stype, amt, cpu.carry_flag()).value
    } else {
        op & 0xFFF
    };

    let base = cpu.read_arm_reg(rn, instr_pc);
    let updated = if add {
        base.wrapping_add(offset)
    } else {
        base.wrapping_sub(offset)
    };
    let addr = if pre { updated } else { base };

    if is_load {
        let loaded = if byte {
            u32::from(bus.read8(addr))
        } else {
            Arm7::ldr32(bus, addr)
        };
        if writeback && rn != 15 {
            cpu.r[rn] = updated;
        }
        cpu.set_reg(rd, loaded);
        if rd == 15 { 5 } else { 3 }
    } else {
        let val = if rd == 15 {
            instr_pc.wrapping_add(12)
        } else {
            cpu.r[rd]
        };
        if byte {
            bus.write8(addr, val as u8);
        } else {
            bus.write32(addr & !3, val);
        }
        if writeback && rn != 15 {
            cpu.r[rn] = updated;
        }
        2
    }
}

fn exec_halfword_transfer(cpu: &mut Arm7, bus: &mut impl BusArm7, op: u32, instr_pc: u32) -> u32 {
    let pre = (op & (1 << 24)) != 0;
    let add = (op & (1 << 23)) != 0;
    let is_imm = (op & (1 << 22)) != 0;
    let writeback = (op & (1 << 21)) != 0 || !pre;
    let is_load = (op & (1 << 20)) != 0;
    let rn = ((op >> 16) & 0xF) as usize;
    let rd = ((op >> 12) & 0xF) as usize;
    let sh = (op >> 5) & 3;

    let offset = if is_imm {
        ((op >> 4) & 0xF0) | (op & 0x0F)
    } else {
        let rm = (op & 0xF) as usize;
        cpu.read_arm_reg(rm, instr_pc)
    };

    let base = cpu.read_arm_reg(rn, instr_pc);
    let updated = if add {
        base.wrapping_add(offset)
    } else {
        base.wrapping_sub(offset)
    };
    let addr = if pre { updated } else { base };

    if is_load {
        let loaded = match sh {
            1 => Arm7::ldr16_unsigned(bus, addr),
            2 => bus.read8(addr) as i8 as i32 as u32,
            _ => Arm7::ldr16_signed(bus, addr),
        };
        if writeback && rn != 15 {
            cpu.r[rn] = updated;
        }
        cpu.set_reg(rd, loaded);
        if rd == 15 { 5 } else { 3 }
    } else if sh == 1 {
        let val = if rd == 15 {
            instr_pc.wrapping_add(12)
        } else {
            cpu.r[rd]
        };
        bus.write16(addr & !1, val as u16);
        if writeback && rn != 15 {
            cpu.r[rn] = updated;
        }
        2
    } else {
        cpu.enter_undef(instr_pc.wrapping_add(4));
        4
    }
}

fn exec_block_transfer(cpu: &mut Arm7, bus: &mut impl BusArm7, op: u32, instr_pc: u32) -> u32 {
    let args = LdmStmArgs {
        base_reg: ((op >> 16) & 0xF) as usize,
        reg_list: (op & 0xFFFF) as u16,
        pre_index: (op & (1 << 24)) != 0,
        add_offset: (op & (1 << 23)) != 0,
        psr_or_user: (op & (1 << 22)) != 0,
        writeback: (op & (1 << 21)) != 0,
        is_load: (op & (1 << 20)) != 0,
        instr_pc,
    };
    cpu.exec_ldm_stm(bus, args)
}

fn exec_branch(cpu: &mut Arm7, op: u32, instr_pc: u32) -> u32 {
    let link = (op & (1 << 24)) != 0;
    let imm24 = op & 0x00FF_FFFF;
    let signed = ((imm24 << 8) as i32) >> 6;
    if link {
        cpu.r[14] = instr_pc.wrapping_add(4);
    }
    cpu.r[15] = instr_pc.wrapping_add(8).wrapping_add(signed as u32) & !3;
    3
}

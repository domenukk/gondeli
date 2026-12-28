// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unit tests for the ARM7TDMI CPU core and full GBA integration tests.

use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_loaders::gba_header_checksum;
use gndli_plat_sdk::{ButtonMask, PlatformId, PlatformMachine};

use crate::{Arm7, FlatBus, GBA_SNAPSHOT_MAGIC, GbaMachine, cpsr};

const AL: u32 = 0xE << 28;

const fn arm_dp_imm(
    cond: u32,
    op: u32,
    s: bool,
    rn: u32,
    rd: u32,
    imm8: u32,
    rot_half: u32,
) -> u32 {
    cond | (1 << 25)
        | ((op & 0xF) << 21)
        | (if s { 1 << 20 } else { 0 })
        | ((rn & 0xF) << 16)
        | ((rd & 0xF) << 12)
        | ((rot_half & 0xF) << 8)
        | (imm8 & 0xFF)
}

struct ArmDpReg {
    op: u32,
    s: bool,
    rn: u32,
    rd: u32,
    rm: u32,
    stype: u32,
    amt: u32,
}

const fn arm_dp_reg(a: ArmDpReg) -> u32 {
    AL | ((a.op & 0xF) << 21)
        | (if a.s { 1 << 20 } else { 0 })
        | ((a.rn & 0xF) << 16)
        | ((a.rd & 0xF) << 12)
        | ((a.amt & 0x1F) << 7)
        | ((a.stype & 3) << 5)
        | (a.rm & 0xF)
}

struct ArmDpShiftReg {
    op: u32,
    s: bool,
    rn: u32,
    rd: u32,
    rm: u32,
    stype: u32,
    rs: u32,
}

const fn encode_dp_shift_reg(a: ArmDpShiftReg) -> u32 {
    AL | ((a.op & 0xF) << 21)
        | (if a.s { 1 << 20 } else { 0 })
        | ((a.rn & 0xF) << 16)
        | ((a.rd & 0xF) << 12)
        | ((a.rs & 0xF) << 8)
        | ((a.stype & 3) << 5)
        | (1 << 4)
        | (a.rm & 0xF)
}

const fn arm_mov_imm(rd: u32, imm8: u32) -> u32 {
    arm_dp_imm(AL, 0xD, false, 0, rd, imm8, 0)
}

const fn arm_orr_imm(rd: u32, rn: u32, imm8: u32, rot_half: u32) -> u32 {
    arm_dp_imm(AL, 0xC, false, rn, rd, imm8, rot_half)
}

const fn arm_add_imm(rd: u32, rn: u32, imm8: u32) -> u32 {
    arm_dp_imm(AL, 0x4, false, rn, rd, imm8, 0)
}

const fn arm_bx(rm: u32) -> u32 {
    AL | 0x012F_FF10 | (rm & 0xF)
}

const fn arm_b(cond: u32, link: bool, byte_offset: i32) -> u32 {
    let imm24 = ((byte_offset - 8) >> 2) as u32 & 0x00FF_FFFF;
    cond | (0b101 << 25) | (if link { 1 << 24 } else { 0 }) | imm24
}

struct LdrStrImm {
    load: bool,
    byte: bool,
    pre: bool,
    add: bool,
    wb: bool,
    rn: u32,
    rd: u32,
    imm12: u32,
}

const fn arm_ldr_str_imm(a: LdrStrImm) -> u32 {
    AL | (0b010 << 25)
        | (if a.pre { 1 << 24 } else { 0 })
        | (if a.add { 1 << 23 } else { 0 })
        | (if a.byte { 1 << 22 } else { 0 })
        | (if a.wb { 1 << 21 } else { 0 })
        | (if a.load { 1 << 20 } else { 0 })
        | ((a.rn & 0xF) << 16)
        | ((a.rd & 0xF) << 12)
        | (a.imm12 & 0xFFF)
}

const fn arm_ldr_imm(rd: u32, rn: u32, off: u32) -> u32 {
    arm_ldr_str_imm(LdrStrImm {
        load: true,
        byte: false,
        pre: true,
        add: true,
        wb: false,
        rn,
        rd,
        imm12: off,
    })
}

const fn arm_str_imm(rd: u32, rn: u32, off: u32) -> u32 {
    arm_ldr_str_imm(LdrStrImm {
        load: false,
        byte: false,
        pre: true,
        add: true,
        wb: false,
        rn,
        rd,
        imm12: off,
    })
}

struct HalfImm {
    load: bool,
    sh: u32,
    add: bool,
    rn: u32,
    rd: u32,
    imm8: u32,
}

const fn arm_half_imm(a: HalfImm) -> u32 {
    assert!(a.imm8 <= 0xFF);
    AL | (1 << 24)
        | (if a.add { 1 << 23 } else { 0 })
        | (1 << 22)
        | (if a.load { 1 << 20 } else { 0 })
        | ((a.rn & 0xF) << 16)
        | ((a.rd & 0xF) << 12)
        | ((a.imm8 & 0xF0) << 4)
        | (1 << 7)
        | ((a.sh & 3) << 5)
        | (1 << 4)
        | (a.imm8 & 0x0F)
}

const fn arm_ldrh(rd: u32, rn: u32, off: u32) -> u32 {
    arm_half_imm(HalfImm {
        load: true,
        sh: 1,
        add: true,
        rn,
        rd,
        imm8: off,
    })
}

const fn arm_strh(rd: u32, rn: u32, off: u32) -> u32 {
    arm_half_imm(HalfImm {
        load: false,
        sh: 1,
        add: true,
        rn,
        rd,
        imm8: off,
    })
}

struct LdmStm {
    load: bool,
    pre: bool,
    add: bool,
    s_bit: bool,
    wb: bool,
    rn: u32,
    list: u16,
}

const fn arm_ldm_stm(a: LdmStm) -> u32 {
    AL | (0b100 << 25)
        | (if a.pre { 1 << 24 } else { 0 })
        | (if a.add { 1 << 23 } else { 0 })
        | (if a.s_bit { 1 << 22 } else { 0 })
        | (if a.wb { 1 << 21 } else { 0 })
        | (if a.load { 1 << 20 } else { 0 })
        | ((a.rn & 0xF) << 16)
        | (a.list as u32)
}

const fn arm_swi(num: u8) -> u32 {
    AL | 0x0F00_0000 | ((num as u32) << 16)
}

/// Tiny ARM32/Thumb16 emitter targeting a valid GBA ROM starting at `0x0800_0000`.
struct RomBuilder {
    bytes: Vec<u8>,
}

impl RomBuilder {
    fn new(size: usize) -> Self {
        let mut bytes = vec![0u8; size.max(0x200)];
        // Entry at 0x0800_0000: branch directly to 0x0800_00C0 (right after header).
        let entry = arm_b(AL, false, 0xC0);
        bytes[0..4].copy_from_slice(&entry.to_le_bytes());
        bytes[0xA0..0xAC].copy_from_slice(b"GONDELI TEST");
        bytes[0xAC..0xB0].copy_from_slice(b"AGTE");
        bytes[0xB0..0xB2].copy_from_slice(b"01");
        bytes[0xB2] = 0x96;
        bytes[0xBD] = gba_header_checksum(&bytes[0xA0..=0xBC]);
        Self { bytes }
    }

    fn put_u32(&mut self, offset: usize, val: u32) {
        self.bytes[offset..offset + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn put_u16(&mut self, offset: usize, val: u16) {
        self.bytes[offset..offset + 2].copy_from_slice(&val.to_le_bytes());
    }

    fn emit_arm(&mut self, cursor: &mut usize, word: u32) {
        self.put_u32(*cursor, word);
        *cursor += 4;
    }

    fn emit_load_const32(&mut self, cursor: &mut usize, rd: u32, val: u32) {
        self.emit_arm(cursor, arm_mov_imm(rd, val & 0xFF));
        let b1 = (val >> 8) & 0xFF;
        let b2 = (val >> 16) & 0xFF;
        let b3 = (val >> 24) & 0xFF;
        if b1 != 0 {
            self.emit_arm(cursor, arm_orr_imm(rd, rd, b1, 12));
        }
        if b2 != 0 {
            self.emit_arm(cursor, arm_orr_imm(rd, rd, b2, 8));
        }
        if b3 != 0 {
            self.emit_arm(cursor, arm_orr_imm(rd, rd, b3, 4));
        }
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }

    fn emit_store16(&mut self, cursor: &mut usize, addr: u32, val: u16) {
        self.emit_load_const32(cursor, 9, addr);
        self.emit_load_const32(cursor, 0, u32::from(val));
        self.emit_arm(cursor, arm_strh(0, 9, 0));
    }
}

fn new_cpu_at(pc: u32) -> Arm7 {
    let mut cpu = Arm7::new();
    cpu.set_cpsr(cpsr::MODE_SYS);
    cpu.set_pc(pc);
    cpu
}

fn read_pixel(fb: &[u8], x: usize, y: usize) -> [u8; 4] {
    let off = (y * 240 + x) * 4;
    [fb[off], fb[off + 1], fb[off + 2], fb[off + 3]]
}

#[test]
fn arm32_alu_shifts_and_flags() {
    let mut bus = FlatBus::new();
    let mut cpu = new_cpu_at(0x100);
    cpu.r[1] = 0x8000_0001;
    cpu.r[2] = 0x0000_0002;
    cpu.r[3] = 32;

    let code: [u32; 9] = [
        // SUBS r4, r2, #5 -> -3, N=1, C=0, V=0
        arm_dp_imm(AL, 0x2, true, 2, 4, 5, 0),
        // SBCS r5, r2, #1 -> 2 - 1 - 1 = 0, Z=1, C=1, V=0
        arm_dp_imm(AL, 0x6, true, 2, 5, 1, 0),
        // ADCS r6, r5, #10 -> 0 + 10 + 1 = 11
        arm_dp_imm(AL, 0x5, true, 5, 6, 10, 0),
        // RSB r7, r2, #10 -> 8
        arm_dp_imm(AL, 0x3, false, 2, 7, 10, 0),
        // MOVS r8, r1, RRX (with C=0 from ADCS) -> 0x4000_0000, C=1
        arm_dp_reg(ArmDpReg {
            op: 0xD,
            s: true,
            rn: 0,
            rd: 8,
            rm: 1,
            stype: 3,
            amt: 0,
        }),
        // MOVS r9, r1, ASR #32 (amt=0) -> 0xFFFF_FFFF, C=1
        arm_dp_reg(ArmDpReg {
            op: 0xD,
            s: true,
            rn: 0,
            rd: 9,
            rm: 1,
            stype: 2,
            amt: 0,
        }),
        // MOVS r10, r1, LSL r3 (amt=32) -> 0, C=1 (bit 0 of r1)
        encode_dp_shift_reg(ArmDpShiftReg {
            op: 0xD,
            s: true,
            rn: 0,
            rd: 10,
            rm: 1,
            stype: 0,
            rs: 3,
        }),
        // BIC r11, r1, #1 -> 0x8000_0000
        arm_dp_imm(AL, 0xE, false, 1, 11, 1, 0),
        // ADD r12, pc, #0 -> reads instr_pc (0x120) + 8 = 0x128
        arm_add_imm(12, 15, 0),
    ];
    for (i, &w) in code.iter().enumerate() {
        bus.load_u32(0x100 + (i as u32) * 4, w);
    }
    for _ in 0..code.len() {
        let used = cpu.step(&mut bus);
        assert!(used >= 1);
    }
    assert_eq!(cpu.r[4], (-3i32) as u32);
    assert_eq!(cpu.r[5], 0);
    assert_eq!(cpu.r[6], 11);
    assert_eq!(cpu.r[7], 8);
    assert_eq!(cpu.r[8], 0x4000_0000);
    assert_eq!(cpu.r[9], 0xFFFF_FFFF);
    assert_eq!(cpu.r[10], 0);
    assert_ne!(cpu.cpsr & cpsr::C, 0);
    assert_eq!(cpu.r[11], 0x8000_0000);
    assert_eq!(cpu.r[12], 0x128);
}

#[test]
fn arm32_conditions_and_multiplies() {
    let mut bus = FlatBus::new();
    let mut cpu = new_cpu_at(0x100);
    cpu.r[1] = 0x1000_0000;
    cpu.r[2] = 0x0000_0010;
    cpu.r[3] = 5;
    cpu.r[4] = (-7i32) as u32;
    cpu.r[5] = 100;

    let code: [u32; 6] = [
        // MUL r6, r2, r3 -> 0x50
        AL | (6 << 16) | (3 << 8) | 0x90 | 2,
        // MLA r7, r2, r3, r5 -> 0x50 + 100 = 180
        AL | (1 << 21) | (7 << 16) | (5 << 12) | (3 << 8) | 0x90 | 2,
        // UMULL r8(lo), r9(hi), r1, r2 -> 0x1_0000_0000
        AL | (1 << 23) | (9 << 16) | (8 << 12) | (2 << 8) | 0x90 | 1,
        // SMULLS r10(lo), r11(hi), r4, r3 -> -35 (N=1)
        AL | (0b11 << 22) | (1 << 20) | (11 << 16) | (10 << 12) | (3 << 8) | 0x90 | 4,
        // MOVMI r12, #0x42 (taken)
        arm_dp_imm(0x4 << 28, 0xD, false, 0, 12, 0x42, 0),
        // MOVPL r12, #0x99 (skipped)
        arm_dp_imm(0x5 << 28, 0xD, false, 0, 12, 0x99, 0),
    ];
    for (i, &w) in code.iter().enumerate() {
        bus.load_u32(0x100 + (i as u32) * 4, w);
    }
    for _ in 0..code.len() {
        assert!(cpu.step(&mut bus) >= 1);
    }
    assert_eq!(cpu.r[6], 80);
    assert_eq!(cpu.r[7], 180);
    assert_eq!(cpu.r[8], 0);
    assert_eq!(cpu.r[9], 1);
    let signed_prod = ((u64::from(cpu.r[11]) << 32) | u64::from(cpu.r[10])) as i64;
    assert_eq!(signed_prod, -35);
    assert_ne!(cpu.cpsr & cpsr::N, 0);
    assert_eq!(cpu.r[12], 0x42);
    assert!(!cpu.cond_passed(0xF));
}

#[test]
fn arm32_loads_stores_ldm_stm_swp_and_psr() {
    let mut bus = FlatBus::new();
    let mut cpu = new_cpu_at(0x200);
    cpu.r[0] = 0x1000;
    cpu.r[1] = 0x1234_5678;
    cpu.r[2] = 0x0000_80FE;
    cpu.r[13] = 0x2000;

    let code: [u32; 11] = [
        // STR r1, [r0], #4 (post-indexed)
        arm_ldr_str_imm(LdrStrImm {
            load: false,
            byte: false,
            pre: false,
            add: true,
            wb: false,
            rn: 0,
            rd: 1,
            imm12: 4,
        }),
        // Misaligned LDR r3, [r0, #-3] (addr 0x1001 -> ROR 8 of 0x1234_5678 = 0x7812_3456)
        arm_ldr_str_imm(LdrStrImm {
            load: true,
            byte: false,
            pre: true,
            add: false,
            wb: false,
            rn: 0,
            rd: 3,
            imm12: 3,
        }),
        // STRH r2, [r0]
        arm_strh(2, 0, 0),
        // LDRSB r4, [r0] -> -2 (0xFFFF_FFFE)
        arm_half_imm(HalfImm {
            load: true,
            sh: 2,
            add: true,
            rn: 0,
            rd: 4,
            imm8: 0,
        }),
        // LDRSH r5, [r0] -> 0xFFFF_80FE
        arm_half_imm(HalfImm {
            load: true,
            sh: 3,
            add: true,
            rn: 0,
            rd: 5,
            imm8: 0,
        }),
        // LDRSH r6, [r0, #1] (odd -> LDRSB 0x80 = 0xFFFF_FF80)
        arm_half_imm(HalfImm {
            load: true,
            sh: 3,
            add: true,
            rn: 0,
            rd: 6,
            imm8: 1,
        }),
        // SWP r7, r2, [r0] (word at 0x1004 was 0x0000_80FE)
        AL | 0x0100_0090 | (7 << 12) | 2,
        // STMDB sp!, {r1, r2}
        arm_ldm_stm(LdmStm {
            load: false,
            pre: true,
            add: false,
            s_bit: false,
            wb: true,
            rn: 13,
            list: (1 << 1) | (1 << 2),
        }),
        // LDMIA sp!, {r8, r9}
        arm_ldm_stm(LdmStm {
            load: true,
            pre: false,
            add: true,
            s_bit: false,
            wb: true,
            rn: 13,
            list: (1 << 8) | (1 << 9),
        }),
        // MSR CPSR_f, #0xA000_0000 (rot=8 -> rot_half=4)
        AL | 0x0328_F000 | (4 << 8) | 0xA0,
        // MRS r10, CPSR
        AL | 0x010F_0000 | (10 << 12),
    ];
    for (i, &w) in code.iter().enumerate() {
        bus.load_u32(0x200 + (i as u32) * 4, w);
    }
    for _ in 0..code.len() {
        let used = cpu.step(&mut bus);
        assert!(used >= 1);
    }
    assert_eq!(cpu.r[0], 0x1004);
    assert_eq!(cpu.r[3], 0x7812_3456);
    assert_eq!(cpu.r[4], 0xFFFF_FFFE);
    assert_eq!(cpu.r[5], 0xFFFF_80FE);
    assert_eq!(cpu.r[6], 0xFFFF_FF80);
    assert_eq!(cpu.r[7], 0x0000_80FE);
    assert_eq!(cpu.r[8], 0x1234_5678);
    assert_eq!(cpu.r[9], 0x0000_80FE);
    assert_eq!(cpu.r[13], 0x2000);
    assert_eq!(cpu.r[10] & cpsr::FLAG_MASK, cpsr::N | cpsr::C);
}

#[test]
fn arm32_banking_irq_and_state_roundtrip() {
    let mut bus = FlatBus::new();
    let mut cpu = new_cpu_at(0x300);
    cpu.set_banked_sp(cpsr::MODE_SYS, 0x4000);
    cpu.set_banked_sp(cpsr::MODE_IRQ, 0x5000);
    cpu.set_banked_sp(cpsr::MODE_FIQ, 0x6000);
    cpu.r[8] = 0xAAAA_BBBB;

    // Switch to FIQ and confirm R8 is banked.
    cpu.set_cpsr(cpsr::MODE_FIQ);
    assert_eq!(cpu.r[8], 0);
    assert_eq!(cpu.r[13], 0x6000);
    cpu.r[8] = 0x1111_2222;
    cpu.set_cpsr(cpsr::MODE_SYS | cpsr::T);
    cpu.set_pc(0x302);
    assert_eq!(cpu.r[8], 0xAAAA_BBBB);
    assert_eq!(cpu.r[13], 0x4000);

    // Trigger IRQ from Thumb mode at 0x302; SUBS pc, lr, #4 must return to Thumb 0x302.
    assert!(cpu.trigger_irq());
    assert_eq!(cpu.mode(), cpsr::MODE_IRQ);
    assert!(!cpu.is_thumb());
    assert_eq!(cpu.pc(), 0x18);
    assert_eq!(cpu.r[13], 0x5000);
    assert_eq!(cpu.r[14], 0x306);

    bus.load_u32(0x18, arm_dp_imm(AL, 0x2, true, 14, 15, 4, 0));
    let used = cpu.step(&mut bus);
    assert!(used >= 3);
    assert_eq!(cpu.mode(), cpsr::MODE_SYS);
    assert!(cpu.is_thumb());
    assert_eq!(cpu.pc(), 0x302);

    // SWI on FlatBus vectors to 0x08 in SVC mode.
    bus.load_u16(0x302, 0xDF09);
    let swi_used = cpu.step(&mut bus);
    assert_eq!(swi_used, 3);
    assert_eq!(cpu.mode(), cpsr::MODE_SVC);
    assert_eq!(cpu.pc(), 0x08);
    assert_eq!(cpu.r[14], 0x304);

    let encoded = cpu.encode_state();
    let mut restored = Arm7::new();
    assert_eq!(restored.decode_state(&encoded), Ok(()));
    assert_eq!(restored, cpu);
    assert!(restored.decode_state(&encoded[..10]).is_err());
}

#[test]
fn thumb16_interwork_and_core_formats() {
    let mut bus = FlatBus::new();
    let mut cpu = new_cpu_at(0x100);
    cpu.r[13] = 0x1800;

    // ARM entry: MOV r0, #0x10D; BX r0 -> enters Thumb at 0x10C.
    bus.load_u32(0x100, arm_mov_imm(0, 0x0D));
    bus.load_u32(0x104, arm_orr_imm(0, 0, 0x01, 12));
    bus.load_u32(0x108, arm_bx(0));

    // Thumb code at 0x10C:
    let thumb: [u16; 16] = [
        0x2105, // 0x10C: MOV r1, #5 (fmt 3)
        0x008A, // 0x10E: LSL r2, r1, #2 -> 20 (fmt 1)
        0x1853, // 0x110: ADD r3, r2, r1 -> 25 (fmt 2)
        0x434B, // 0x112: MUL r3, r1 -> 125 (fmt 4)
        0xB40E, // 0x114: PUSH {r1, r2, r3} (fmt 14)
        0xBC70, // 0x116: POP {r4, r5, r6} (fmt 14)
        0x2C05, // 0x118: CMP r4, #5 (fmt 3)
        0xD001, // 0x11A: BEQ +2 -> skip next to 0x120 (fmt 16)
        0x24FF, // 0x11C: MOV r4, #0xFF (skipped)
        0x46C0, // 0x11E: NOP (skipped)
        0xF000, // 0x120: BL prefix (fmt 19) -> target 0x130
        0xF806, // 0x122: BL suffix (+12 from 0x124 = 0x130)
        0x4778, // 0x124: BX PC -> ARM at (0x124+4)&!3 = 0x128 (fmt 5)
        0x46C0, // 0x126: pad
        0x0000, // 0x128: overwritten with ARM MOV r7, #0x55
        0x0000, // 0x12A:
    ];
    for (i, &h) in thumb.iter().enumerate() {
        bus.load_u16(0x10C + (i as u32) * 2, h);
    }
    bus.load_u32(0x128, arm_mov_imm(7, 0x55));
    // Subroutine at 0x130: ADD r6, #1; BX lr.
    bus.load_u16(0x130, 0x3601);
    bus.load_u16(0x132, 0x4770);

    for _ in 0..17 {
        let used = cpu.step(&mut bus);
        assert!(used >= 1);
    }
    assert_eq!(cpu.r[4], 5);
    assert_eq!(cpu.r[5], 20);
    assert_eq!(cpu.r[6], 126);
    assert_eq!(cpu.r[7], 0x55);
    assert!(!cpu.is_thumb());
    assert_eq!(cpu.r[13], 0x1800);
}

#[test]
fn thumb16_memory_and_sp_formats() {
    let mut bus = FlatBus::new();
    let mut cpu = new_cpu_at(0x200);
    cpu.set_cpsr(cpsr::MODE_SYS | cpsr::T);
    cpu.r[13] = 0x1200;
    bus.load_u32(0x240, 0x0000_1000);
    bus.load_u16(0x1002, 0x80FE);

    let thumb: [u16; 11] = [
        // 0x200: LDR r0, [PC, #0x3C] -> (0x204 & !3) + 0x3C = 0x240 (fmt 6)
        0x480F, // 0x202: MOV r1, #2
        0x2102, // 0x204: LDRH r2, [r0, r1] (fmt 8: S=0,H=1) -> 0x80FE
        0x5A42, // 0x206: LDSB r3, [r0, r1] (fmt 8: S=1,H=0) -> -2
        0x5643, // 0x208: LDSH r4, [r0, r1] (fmt 8: S=1,H=1) -> 0xFFFF_80FE
        0x5E44, // 0x20A: SUB sp, #8 (fmt 13)
        0xB082, // 0x20C: STR r2, [sp, #4] (fmt 11)
        0x9201, // 0x20E: LDR r5, [sp, #4] (fmt 11)
        0x9D01, // 0x210: ADD r6, sp, #4 (fmt 12)
        0xAE01, // 0x212: STRH r2, [r0, #4] (fmt 10)
        0x8082, // 0x214: LDRH r7, [r0, #4] (fmt 10)
        0x8887,
    ];
    for (i, &h) in thumb.iter().enumerate() {
        bus.load_u16(0x200 + (i as u32) * 2, h);
    }
    for _ in 0..thumb.len() {
        let used = cpu.step(&mut bus);
        assert!(used >= 1);
    }
    assert_eq!(cpu.r[0], 0x1000);
    assert_eq!(cpu.r[2], 0x80FE);
    assert_eq!(cpu.r[3], 0xFFFF_FFFE);
    assert_eq!(cpu.r[4], 0xFFFF_80FE);
    assert_eq!(cpu.r[5], 0x80FE);
    assert_eq!(cpu.r[6], 0x11FC);
    assert_eq!(cpu.r[7], 0x80FE);
}

#[test]
fn gba_spec_and_rom_validation() {
    let mut gba = GbaMachine::new();
    let spec = gba.spec();
    assert_eq!(spec.id, PlatformId::Gba);
    assert_eq!(spec.width, 240);
    assert_eq!(spec.height, 160);
    assert_eq!(spec.audio_hz, 32_768);
    assert_eq!(spec.cycles_per_frame(), 280_896);
    assert_eq!(gba.cpu().pc(), 0x0800_0000);
    assert_eq!(gba.cpu().mode(), cpsr::MODE_SYS);
    assert_eq!(gba.cpu().banked_sp(cpsr::MODE_SYS), 0x0300_7F00);
    assert_eq!(gba.cpu().banked_sp(cpsr::MODE_IRQ), 0x0300_7FA0);
    assert_eq!(gba.cpu().banked_sp(cpsr::MODE_SVC), 0x0300_7FE0);

    assert!(gba.load_rom(&[]).is_err());
    assert!(gba.load_rom(&[0u8; 0x80]).is_err());
    let mut bad = RomBuilder::new(0x200).finish();
    bad[0xB2] = 0x00;
    assert!(gba.load_rom(&bad).is_err());
    let mut bad_chk = RomBuilder::new(0x200).finish();
    bad_chk[0xBD] ^= 0xFF;
    assert!(gba.load_rom(&bad_chk).is_err());
    let good = RomBuilder::new(0x200).finish();
    assert_eq!(gba.load_rom(&good), Ok(()));
}

#[test]
fn gba_mode3_dma3_swi_keyinput_and_vblank_irq() {
    let mut rb = RomBuilder::new(0x1000);
    let mut c = 0xC0usize;

    // 1. SWI 0x06 Div(-100, 7) -> r0=-14, r1=-2, r3=14
    rb.emit_load_const32(&mut c, 0, (-100i32) as u32);
    rb.emit_arm(&mut c, arm_mov_imm(1, 7));
    rb.emit_arm(&mut c, arm_swi(0x06));
    rb.emit_load_const32(&mut c, 4, 0x0300_0100);
    rb.emit_arm(&mut c, arm_str_imm(0, 4, 0));
    rb.emit_arm(&mut c, arm_str_imm(1, 4, 4));
    rb.emit_arm(&mut c, arm_str_imm(3, 4, 8));

    // 2. SWI 0x08 Sqrt(10000) -> 100
    rb.emit_load_const32(&mut c, 0, 10_000);
    rb.emit_arm(&mut c, arm_swi(0x08));
    rb.emit_arm(&mut c, arm_str_imm(0, 4, 12));

    // 3. SWI 0x0C CpuFastSet: fill 8 words at 0x0300_0200 with 0xDEAD_BEEF from ROM 0x400.
    rb.put_u32(0x400, 0xDEAD_BEEF);
    rb.emit_load_const32(&mut c, 0, 0x0800_0400);
    rb.emit_load_const32(&mut c, 1, 0x0300_0200);
    rb.emit_load_const32(&mut c, 2, (1 << 24) | 3); // fixed source, rounds 3 -> 8 words
    rb.emit_arm(&mut c, arm_swi(0x0C));

    // 4. DMA3 immediate 32-bit copy 4 words from 0x0300_0200 -> 0x0300_0300.
    rb.emit_load_const32(&mut c, 5, 0x0400_0000);
    rb.emit_load_const32(&mut c, 0, 0x0300_0200);
    rb.emit_arm(&mut c, arm_str_imm(0, 5, 0xD4));
    rb.emit_load_const32(&mut c, 0, 0x0300_0300);
    rb.emit_arm(&mut c, arm_str_imm(0, 5, 0xD8));
    rb.emit_arm(&mut c, arm_mov_imm(0, 4));
    rb.emit_arm(&mut c, arm_strh(0, 5, 0xDC));
    rb.emit_load_const32(&mut c, 0, 0x8400); // enable + 32-bit + immediate
    rb.emit_arm(&mut c, arm_strh(0, 5, 0xDE));

    // 5. Mode 3 + BG2 enable (DISPCNT = 0x0403), plot (10, 5) red (0x001F), (11, 5) green (0x03E0).
    rb.emit_load_const32(&mut c, 0, 0x0403);
    rb.emit_arm(&mut c, arm_strh(0, 5, 0x00));
    rb.emit_load_const32(&mut c, 6, 0x0600_0000 + (5 * 240 + 10) * 2);
    rb.emit_arm(&mut c, arm_mov_imm(0, 0x1F));
    rb.emit_arm(&mut c, arm_strh(0, 6, 0));
    rb.emit_load_const32(&mut c, 0, 0x03E0);
    rb.emit_arm(&mut c, arm_strh(0, 6, 2));

    // 6. Install HLE IRQ handler at 0x0300_7FFC -> 0x0800_0500, enable VBlank IRQ + Timer 0 IRQ.
    rb.emit_load_const32(&mut c, 0, 0x0800_0500);
    rb.emit_load_const32(&mut c, 7, 0x0300_7FFC);
    rb.emit_arm(&mut c, arm_str_imm(0, 7, 0));
    rb.emit_arm(&mut c, arm_mov_imm(0, 0x08));
    rb.emit_arm(&mut c, arm_strh(0, 5, 0x04)); // DISPSTAT VBlank IRQ enable
    // Timer 0: reload 0xF000, prescaler 1, IRQ + enable (0x00C0).
    rb.emit_store16(&mut c, 0x0400_0100, 0xF000);
    rb.emit_store16(&mut c, 0x0400_0102, 0x00C0);
    // IE = VBlank (1) | Timer0 (8), IME = 1.
    rb.emit_store16(&mut c, 0x0400_0200, 0x0009);
    rb.emit_store16(&mut c, 0x0400_0208, 0x0001);

    // 7. Loop: SWI 0x05 VBlankIntrWait, read KEYINPUT into 0x0300_0110, repeat.
    let loop_pc = c;
    rb.emit_arm(&mut c, arm_swi(0x05));
    rb.emit_load_const32(&mut c, 0, 0x0400_0130);
    rb.emit_arm(&mut c, arm_ldrh(1, 0, 0));
    rb.emit_arm(&mut c, arm_strh(1, 4, 0x10));
    let back = (loop_pc as i32) - (c as i32);
    rb.emit_arm(&mut c, arm_b(AL, false, back));

    // ISR at 0x0800_0500 (r0 = 0x0400_0000 on entry from HLE trampoline).
    let mut isr = 0x500usize;
    rb.emit_load_const32(&mut isr, 3, 0x0400_0202);
    rb.emit_arm(&mut isr, arm_ldrh(1, 3, 0)); // r1 = IF
    rb.emit_arm(&mut isr, arm_strh(1, 3, 0)); // ack IF
    // Mirror into BIOS INTR_CHECK at [r0, #-8] (0x03FF_FFF8 -> IWRAM 0x7FF8).
    rb.emit_arm(
        &mut isr,
        arm_half_imm(HalfImm {
            load: true,
            sh: 1,
            add: false,
            rn: 0,
            rd: 2,
            imm8: 8,
        }),
    );
    rb.emit_arm(
        &mut isr,
        arm_dp_reg(ArmDpReg {
            op: 0xC,
            s: false,
            rn: 2,
            rd: 2,
            rm: 1,
            stype: 0,
            amt: 0,
        }),
    );
    rb.emit_arm(
        &mut isr,
        arm_half_imm(HalfImm {
            load: false,
            sh: 1,
            add: false,
            rn: 0,
            rd: 2,
            imm8: 8,
        }),
    );
    // Increment VBlank count at 0x0300_0120 if bit 0 set.
    rb.emit_load_const32(&mut isr, 12, 0x0300_0120);
    rb.emit_arm(&mut isr, arm_dp_imm(AL, 0x8, true, 1, 0, 1, 0)); // TST r1, #1
    rb.emit_arm(&mut isr, arm_ldr_imm(2, 12, 0));
    rb.emit_arm(&mut isr, arm_dp_imm(0x1 << 28, 0x4, false, 2, 2, 1, 0)); // ADDNE
    rb.emit_arm(&mut isr, arm_str_imm(2, 12, 0));
    // Increment Timer0 count at 0x0300_0124 if bit 3 set.
    rb.emit_arm(&mut isr, arm_dp_imm(AL, 0x8, true, 1, 0, 8, 0)); // TST r1, #8
    rb.emit_arm(&mut isr, arm_ldr_imm(2, 12, 4));
    rb.emit_arm(&mut isr, arm_dp_imm(0x1 << 28, 0x4, false, 2, 2, 1, 0)); // ADDNE
    rb.emit_arm(&mut isr, arm_str_imm(2, 12, 4));
    rb.emit_arm(&mut isr, arm_bx(14));

    let rom = rb.finish();
    let mut gba = GbaMachine::new();
    assert_eq!(gba.load_rom(&rom), Ok(()));
    gba.set_buttons(ButtonMask::from_bits(
        ButtonMask::A | ButtonMask::START | ButtonMask::L,
    ));

    assert_eq!(gba.step_frame(), Ok(280_896));

    // Check Div / Sqrt results.
    let iwram_u32 = |m: &GbaMachine, off: u32| {
        u32::from_le_bytes([
            m.peek_iwram(off),
            m.peek_iwram(off + 1),
            m.peek_iwram(off + 2),
            m.peek_iwram(off + 3),
        ])
    };
    assert_eq!(iwram_u32(&gba, 0x100) as i32, -14);
    assert_eq!(iwram_u32(&gba, 0x104) as i32, -2);
    assert_eq!(iwram_u32(&gba, 0x108), 14);
    assert_eq!(iwram_u32(&gba, 0x10C), 100);

    // Check CpuFastSet filled 8 words and DMA3 copied 4 words.
    assert_eq!(iwram_u32(&gba, 0x200 + 7 * 4), 0xDEAD_BEEF);
    assert_eq!(iwram_u32(&gba, 0x300 + 3 * 4), 0xDEAD_BEEF);

    // Check KEYINPUT (A=bit0, START=bit3, L=bit9 cleared -> active-low).
    let key = u16::from_le_bytes([gba.peek_iwram(0x110), gba.peek_iwram(0x111)]);
    assert_eq!(key, 0x03FF & !((1 << 0) | (1 << 3) | (1 << 9)));

    // Check VBlank and Timer0 ISRs fired via HLE trampoline.
    assert_eq!(iwram_u32(&gba, 0x120), 1);
    assert!(iwram_u32(&gba, 0x124) >= 1);

    // Check Mode 3 rendered pixels.
    let fb = gba.framebuffer_rgba();
    assert_eq!(read_pixel(fb, 10, 5), [0xFF, 0x00, 0x00, 0xFF]);
    assert_eq!(read_pixel(fb, 11, 5), [0x00, 0xFF, 0x00, 0xFF]);
    assert_eq!(read_pixel(fb, 0, 0), [0x00, 0x00, 0x00, 0xFF]);
}

#[test]
fn gba_mode0_tiles_obj_and_modes_4_5() {
    let mut rb = RomBuilder::new(0x1000);
    let mut c = 0xC0usize;
    rb.emit_load_const32(&mut c, 5, 0x0400_0000);

    // PRAM: BG color 1 = blue (0x7C00), OBJ color 1 = white (0x7FFF).
    rb.emit_store16(&mut c, 0x0500_0002, 0x7C00);
    rb.emit_store16(&mut c, 0x0500_0202, 0x7FFF);

    // BG tile 1 (4bpp, charblock 0 -> 0x0600_0020): fill row 0 pixels 0..8 with color 1.
    rb.emit_load_const32(&mut c, 7, 0x0600_0020);
    rb.emit_load_const32(&mut c, 0, 0x1111_1111);
    rb.emit_arm(&mut c, arm_str_imm(0, 7, 0));

    // Screenblock 8 (0x0600_4000): tile (0, 0) = tile 1.
    rb.emit_load_const32(&mut c, 7, 0x0600_4000);
    rb.emit_arm(&mut c, arm_mov_imm(0, 1));
    rb.emit_arm(&mut c, arm_strh(0, 7, 0));

    // OBJ tile 0 (0x0601_0000): pixel (0, 0) = color 1.
    rb.emit_load_const32(&mut c, 7, 0x0601_0000);
    rb.emit_arm(&mut c, arm_mov_imm(0, 0x01));
    rb.emit_arm(&mut c, arm_strh(0, 7, 0));

    // OAM entry 0 at (x=2, y=0), 8x8 4bpp, H-flip (so pixel 0 lands at x=2+7=9).
    rb.emit_load_const32(&mut c, 7, 0x0700_0000);
    rb.emit_arm(&mut c, arm_mov_imm(0, 0)); // attr0: y=0, 4bpp, square
    rb.emit_arm(&mut c, arm_strh(0, 7, 0));
    rb.emit_load_const32(&mut c, 0, 2 | (1 << 12)); // attr1: x=2, hflip
    rb.emit_arm(&mut c, arm_strh(0, 7, 2));
    rb.emit_arm(&mut c, arm_mov_imm(0, 0)); // attr2: tile 0, prio 0
    rb.emit_arm(&mut c, arm_strh(0, 7, 4));
    // Hide OAM entries 1..128 (attr0 = 0x0200).
    rb.emit_load_const32(&mut c, 0, 0x0200);
    rb.emit_arm(&mut c, arm_mov_imm(1, 127));
    let hide_loop = c;
    rb.emit_arm(&mut c, arm_add_imm(7, 7, 8));
    rb.emit_arm(&mut c, arm_strh(0, 7, 0));
    rb.emit_arm(&mut c, arm_dp_imm(AL, 0x2, true, 1, 1, 1, 0));
    let back = (hide_loop as i32) - (c as i32);
    rb.emit_arm(&mut c, arm_b(0x1 << 28, false, back));

    // BG0CNT: charblock 0, screenblock 8 (8 << 8), 4bpp, prio 1.
    rb.emit_load_const32(&mut c, 0, (8 << 8) | 1);
    rb.emit_arm(&mut c, arm_strh(0, 5, 0x08));
    // DISPCNT: Mode 0, OBJ 1D (bit 6), BG0 (bit 8), OBJ (bit 12).
    rb.emit_load_const32(&mut c, 0, (1 << 12) | (1 << 8) | (1 << 6));
    rb.emit_arm(&mut c, arm_strh(0, 5, 0x00));
    // Halt cleanly via SWI 0x02.
    rb.emit_arm(&mut c, arm_swi(0x02));
    rb.emit_arm(&mut c, arm_b(AL, false, 0));

    let mut gba = GbaMachine::new();
    assert_eq!(gba.load_rom(&rb.finish()), Ok(()));
    assert_eq!(gba.step_frame(), Ok(280_896));
    let fb = gba.framebuffer_rgba();
    assert_eq!(read_pixel(fb, 3, 0), [0x00, 0x00, 0xFF, 0xFF]);
    assert_eq!(read_pixel(fb, 9, 0), [0xFF, 0xFF, 0xFF, 0xFF]);
    assert_eq!(read_pixel(fb, 2, 0), [0x00, 0x00, 0xFF, 0xFF]);
}

#[test]
fn gba_audio_psg_and_fifo_and_snapshot_determinism() {
    let mut rb = RomBuilder::new(0x1000);
    let mut c = 0xC0usize;
    rb.emit_load_const32(&mut c, 5, 0x0400_0000);

    // Enable APU master (SOUNDCNT_X = 0x80).
    rb.emit_arm(&mut c, arm_mov_imm(0, 0x80));
    rb.emit_arm(&mut c, arm_strh(0, 5, 0x84));
    // SOUNDCNT_H: PSG 100% (2), FIFO A 100% (1<<2), FIFO A R+L (0x0300), Timer 0 (bit 10 = 0), reset FIFO A (1<<11).
    rb.emit_load_const32(&mut c, 0, 0x0B06);
    rb.emit_arm(&mut c, arm_strh(0, 5, 0x82));
    // SOUNDCNT_L: CH1 L+R (0x1100), vol 7 L/R (0x0077).
    rb.emit_load_const32(&mut c, 0, 0x1177);
    rb.emit_arm(&mut c, arm_strh(0, 5, 0x80));
    // CH1: 50% duty, vol 15, no env, trigger freq 0x600.
    rb.emit_load_const32(&mut c, 0, 0xF080);
    rb.emit_arm(&mut c, arm_strh(0, 5, 0x62));
    rb.emit_load_const32(&mut c, 0, 0x8600);
    rb.emit_arm(&mut c, arm_strh(0, 5, 0x64));

    // Push 4 positive PCM samples into FIFO_A and clock with Timer 0 (reload 0xFF00, prescaler 1).
    rb.emit_load_const32(&mut c, 0, 0x6050_4030);
    rb.emit_arm(&mut c, arm_str_imm(0, 5, 0xA0));
    rb.emit_store16(&mut c, 0x0400_0100, 0xFF00);
    rb.emit_store16(&mut c, 0x0400_0102, 0x0080);

    // Also render changing pixels per loop so snapshot covers live CPU + VRAM.
    rb.emit_load_const32(&mut c, 0, 0x0403);
    rb.emit_arm(&mut c, arm_strh(0, 5, 0x00));
    rb.emit_load_const32(&mut c, 6, 0x0600_0000);
    rb.emit_arm(&mut c, arm_mov_imm(1, 0x00));
    let loop_pc = c;
    rb.emit_arm(&mut c, arm_add_imm(1, 1, 1));
    rb.emit_arm(&mut c, arm_strh(1, 6, 0));
    rb.emit_arm(&mut c, arm_swi(0x02));
    let back = (loop_pc as i32) - (c as i32);
    rb.emit_arm(&mut c, arm_b(AL, false, back));

    let rom = rb.finish();
    let mut gba = GbaMachine::new();
    assert_eq!(gba.load_rom(&rom), Ok(()));
    assert_eq!(gba.step_frame(), Ok(280_896));
    let audio_1 = gba.drain_audio_i16();
    // 280_896 / 512 = 548.625 -> 548 samples on frame 1.
    assert_eq!(audio_1.len(), 548);
    assert!(audio_1.iter().any(|&s| s != 0));

    // Snapshot / restore determinism check.
    let snap = gba.snapshot();
    assert_eq!(&snap[..4], &GBA_SNAPSHOT_MAGIC);
    let fb_at_snap = gba.framebuffer_rgba().to_vec();

    assert_eq!(gba.step_frame(), Ok(280_896));
    let fb_after_a = gba.framebuffer_rgba().to_vec();
    let audio_a = gba.drain_audio_i16();

    assert_eq!(gba.restore(&snap), Ok(()));
    assert_eq!(gba.framebuffer_rgba(), fb_at_snap.as_slice());
    assert_eq!(gba.step_frame(), Ok(280_896));
    assert_eq!(gba.framebuffer_rgba(), fb_after_a.as_slice());
    assert_eq!(gba.drain_audio_i16(), audio_a);

    // Reject truncated snapshot and wrong-ROM snapshot.
    assert!(gba.restore(&snap[..snap.len() - 4]).is_err());
    let mut other = RomBuilder::new(0x200);
    other.bytes[0xA0] = b'X';
    other.bytes[0xBD] = gba_header_checksum(&other.bytes[0xA0..=0xBC]);
    assert_eq!(gba.load_rom(&other.finish()), Ok(()));
    assert!(gba.restore(&snap).is_err());
}

#[test]
fn gba_fifo_only_audio_and_mode4_page_flip() {
    let mut rb = RomBuilder::new(0x1000);
    let mut c = 0xC0usize;
    rb.emit_load_const32(&mut c, 5, 0x0400_0000);

    // Enable APU master + FIFO A only (no PSG channels enabled).
    rb.emit_arm(&mut c, arm_mov_imm(0, 0x80));
    rb.emit_arm(&mut c, arm_strh(0, 5, 0x84));
    rb.emit_load_const32(&mut c, 0, 0x0B04);
    rb.emit_arm(&mut c, arm_strh(0, 5, 0x82));
    rb.emit_load_const32(&mut c, 0, 0x7070_7070);
    rb.emit_arm(&mut c, arm_str_imm(0, 5, 0xA0));
    rb.emit_store16(&mut c, 0x0400_0100, 0xFFF0);
    rb.emit_store16(&mut c, 0x0400_0102, 0x0080);

    // Mode 4 page 1 (DISPCNT = 0x0414), palette index 2 = green (0x03E0), pixel (4, 2) on page 1.
    rb.emit_load_const32(&mut c, 6, 0x0500_0000);
    rb.emit_load_const32(&mut c, 0, 0x03E0);
    rb.emit_arm(&mut c, arm_strh(0, 6, 4));
    rb.emit_load_const32(&mut c, 7, 0x0600_A000 + 2 * 240 + 4);
    rb.emit_load_const32(&mut c, 0, 0x0202);
    rb.emit_arm(&mut c, arm_strh(0, 7, 0));
    rb.emit_load_const32(&mut c, 0, 0x0414);
    rb.emit_arm(&mut c, arm_strh(0, 5, 0x00));
    rb.emit_arm(&mut c, arm_swi(0x02));
    rb.emit_arm(&mut c, arm_b(AL, false, 0));

    let mut gba = GbaMachine::new();
    assert_eq!(gba.load_rom(&rb.finish()), Ok(()));
    assert_eq!(gba.step_frame(), Ok(280_896));
    let audio = gba.drain_audio_i16();
    assert!(audio.iter().any(|&s| s > 0));
    assert_eq!(
        read_pixel(gba.framebuffer_rgba(), 4, 2),
        [0x00, 0xFF, 0x00, 0xFF]
    );
}

#[test]
fn thumb16_alu_ldmia_stmia_and_uncond_branch() {
    let mut bus = FlatBus::new();
    let mut cpu = new_cpu_at(0x100);
    cpu.set_cpsr(cpsr::MODE_SYS | cpsr::T);
    cpu.r[0] = 0x1000;
    cpu.r[1] = 0x0000_000F;
    cpu.r[2] = 0x0000_0003;
    cpu.r[3] = 2;

    let thumb: [u16; 12] = [
        0x4391, // 0x100: BIC r1, r2 -> 0x0C
        0x424B, // 0x102: NEG r3, r1 -> -12
        0x40D9, // 0x104: LSR r1, r3? wait: r3 is -12 (0xF4); use r2 instead below
        0xC00E, // 0x106: STMIA r0!, {r1, r2, r3}
        0x1EC0, // 0x108: SUB r0, r0, #3 (actually #12 via two ops below)
        0x3809, // 0x10A: SUB r0, #9 -> total -12
        0xC870, // 0x10C: LDMIA r0!, {r4, r5, r6}
        0x6004, // 0x10E: STR r4, [r0, #0] (fmt 9)
        0x6807, // 0x110: LDR r7, [r0, #0] (fmt 9)
        0xE001, // 0x112: B +2 -> 0x118 (fmt 18)
        0x2700, // 0x114: MOV r7, #0 (skipped)
        0x46C0, // 0x116: NOP (skipped)
    ];
    for (i, &h) in thumb.iter().enumerate() {
        bus.load_u16(0x100 + (i as u32) * 2, h);
    }
    // Replace 0x104 with LSR r1, r2 (rs=2, rd=1 -> 0x40D1) -> 0x0C >> 3 = 1.
    bus.load_u16(0x104, 0x40D1);
    for _ in 0..10 {
        assert!(cpu.step(&mut bus) >= 1);
    }
    assert_eq!(cpu.r[4], 1);
    assert_eq!(cpu.r[5], 3);
    assert_eq!(cpu.r[6], (-12i32) as u32);
    assert_eq!(cpu.r[7], 1);
    assert_eq!(cpu.pc(), 0x118);
}

#[test]
fn gba_thumb_rom_divarm_cpuset_mode5_cascade_and_step_cycle() {
    let mut rb = RomBuilder::new(0x1000);
    let mut c = 0xC0usize;
    rb.put_u32(0x400, 0x001F_7C00); // two BGR555 pixels: blue, red

    // Branch into Thumb subroutine at 0x0800_0200 (BL-like with manual LR = 0x0800_00E0).
    let thumb_entry = 0x0800_0201u32;
    rb.emit_load_const32(&mut c, 0, thumb_entry);
    rb.emit_arm(&mut c, arm_mov_imm(14, 0));
    rb.emit_arm(&mut c, arm_add_imm(14, 15, 0)); // lr = current_pc + 8 (right after BX)
    rb.emit_arm(&mut c, arm_bx(0));

    // Back in ARM: Mode 5 page 0 (DISPCNT = 0x0405), write pixel (1, 1) red via CpuSet (16-bit).
    rb.emit_load_const32(&mut c, 0, 0x0800_0400);
    rb.emit_load_const32(&mut c, 1, 0x0600_0000 + 160 * 2);
    rb.emit_arm(&mut c, arm_mov_imm(2, 2)); // 2 halfwords
    rb.emit_arm(&mut c, arm_swi(0x0B));

    rb.emit_load_const32(&mut c, 5, 0x0400_0000);
    rb.emit_load_const32(&mut c, 0, 0x0405);
    rb.emit_arm(&mut c, arm_strh(0, 5, 0x00));

    // SWI 0x07 DivArm(den=5, num=42) -> r0=8, r1=2, store at 0x0300_0400.
    rb.emit_arm(&mut c, arm_mov_imm(0, 5));
    rb.emit_arm(&mut c, arm_mov_imm(1, 42));
    rb.emit_arm(&mut c, arm_swi(0x07));
    rb.emit_load_const32(&mut c, 4, 0x0300_0400);
    rb.emit_arm(&mut c, arm_str_imm(0, 4, 0));
    rb.emit_arm(&mut c, arm_str_imm(1, 4, 4));

    // Timer 0 (reload 0xFF00, prescaler 1) cascading into Timer 1 (count-up).
    rb.emit_store16(&mut c, 0x0400_0100, 0xFF00);
    rb.emit_store16(&mut c, 0x0400_0104, 0x0000);
    rb.emit_store16(&mut c, 0x0400_0106, 0x0084); // Timer 1 enable + cascade
    rb.emit_store16(&mut c, 0x0400_0102, 0x0080); // Timer 0 enable

    // Spin waiting briefly, then save Timer 1 counter into 0x0300_0408.
    rb.emit_load_const32(&mut c, 2, 0x200);
    let spin = c;
    rb.emit_arm(&mut c, arm_dp_imm(AL, 0x2, true, 2, 2, 1, 0));
    let spin_back = (spin as i32) - (c as i32);
    rb.emit_arm(&mut c, arm_b(0x1 << 28, false, spin_back));
    rb.emit_load_const32(&mut c, 9, 0x0400_0104);
    rb.emit_arm(&mut c, arm_ldrh(0, 9, 0));
    rb.emit_arm(&mut c, arm_strh(0, 4, 8));
    rb.emit_arm(&mut c, arm_swi(0x02));
    rb.emit_arm(&mut c, arm_b(AL, false, 0));

    // Thumb routine at 0x200: write 0x77 to IWRAM[0x040C], return via BX lr.
    rb.put_u16(0x200, 0x4802); // LDR r0, [PC, #8] -> (0x204)+8 = 0x20C
    rb.put_u16(0x202, 0x2177); // MOV r1, #0x77
    rb.put_u16(0x204, 0x7001); // STRB r1, [r0, #0]
    rb.put_u16(0x206, 0x4770); // BX lr
    rb.put_u32(0x20C, 0x0300_040C);

    let mut gba = GbaMachine::new();
    assert_eq!(gba.load_rom(&rb.finish()), Ok(()));
    assert_eq!(gba.step_cycle(), Ok(1));
    assert_eq!(gba.step_frame(), Ok(280_896));

    assert_eq!(gba.peek_iwram(0x0400), 8);
    assert_eq!(gba.peek_iwram(0x0404), 2);
    assert_eq!(gba.peek_iwram(0x040C), 0x77);
    let tm1 = u16::from_le_bytes([gba.peek_iwram(0x0408), gba.peek_iwram(0x0409)]);
    assert!(tm1 >= 4);
    assert_eq!(
        read_pixel(gba.framebuffer_rgba(), 0, 1),
        [0x00, 0x00, 0xFF, 0xFF]
    );
    assert_eq!(
        read_pixel(gba.framebuffer_rgba(), 1, 1),
        [0xFF, 0x00, 0x00, 0xFF]
    );
}

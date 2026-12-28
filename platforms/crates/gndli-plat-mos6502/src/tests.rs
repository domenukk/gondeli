// SPDX-License-Identifier: MIT OR Apache-2.0
use alloc::vec;
use gndli_plat_sdk::{ButtonMask, PlatformError, PlatformMachine};

use crate::{CYCLE_TABLE, FlatBus, Mos6502, NesNromMachine, flag};

fn setup_cpu(code: &[u8], start: u16) -> (Mos6502, FlatBus) {
    let mut bus = FlatBus::new();
    bus.load(start, code);
    bus.set_u16(0xFFFC, start);
    let mut cpu = Mos6502::new();
    let _c = cpu.reset(&mut bus);
    (cpu, bus)
}

#[test]
fn opcode_table_has_exact_151_documented_non_flat_opcodes() {
    assert_eq!(CYCLE_TABLE.implemented_count(), 151);
    assert!(CYCLE_TABLE.is_non_flat());
    assert_eq!(CYCLE_TABLE.base(0x00), 7); // BRK
    assert_eq!(CYCLE_TABLE.base(0xEA), 2); // NOP
    assert_eq!(CYCLE_TABLE.base(0x02), 0); // undocumented JAM
}

#[test]
fn undocumented_opcode_returns_error() {
    let (mut cpu, mut bus) = setup_cpu(&[0x02], 0x0200);
    assert_eq!(
        cpu.step(&mut bus),
        Err(PlatformError::InvalidOpcode {
            pc: 0x0200,
            opcode: 0x02
        })
    );
}

#[test]
fn adc_sbc_binary_and_bcd_flags() {
    // Binary: 0x50 + 0x50 = 0xA0 (V=1, N=1, C=0), then 0xD0 + 0x90 = 0x60 (V=1, N=0, C=1)
    let (mut cpu, mut bus) = setup_cpu(
        &[
            0xA9, 0x50, // LDA #$50
            0x69, 0x50, // ADC #$50
            0x18, // CLC
            0xA9, 0xD0, // LDA #$D0
            0x69, 0x90, // ADC #$90
            // BCD mode
            0xF8, // SED
            0x18, // CLC
            0xA9, 0x99, // LDA #$99
            0x69, 0x01, // ADC #$01 -> 0x00, C=1
            0xA9, 0x58, // LDA #$58
            0x69, 0x46, // ADC #$46 (with C=1) -> 0x05, C=1
            0x38, // SEC
            0xA9, 0x50, // LDA #$50
            0xE9, 0x01, // SBC #$01 -> 0x49, C=1
            0x38, // SEC
            0xA9, 0x00, // LDA #$00
            0xE9, 0x01, // SBC #$01 -> 0x99, C=0
            0xD8, // CLD
        ],
        0x0400,
    );
    cpu.step(&mut bus).expect("lda");
    cpu.step(&mut bus).expect("adc1");
    assert_eq!(cpu.a, 0xA0);
    assert!(cpu.get_flag(flag::V));
    assert!(cpu.get_flag(flag::N));
    assert!(!cpu.get_flag(flag::C));

    for _ in 0..3 {
        cpu.step(&mut bus).expect("step");
    }
    assert_eq!(cpu.a, 0x60);
    assert!(cpu.get_flag(flag::V));
    assert!(cpu.get_flag(flag::C));

    for _ in 0..4 {
        cpu.step(&mut bus).expect("bcd 99+1");
    }
    assert_eq!(cpu.a, 0x00);
    assert!(cpu.get_flag(flag::C));

    for _ in 0..2 {
        cpu.step(&mut bus).expect("bcd 58+46+1");
    }
    assert_eq!(cpu.a, 0x05);
    assert!(cpu.get_flag(flag::C));

    for _ in 0..3 {
        cpu.step(&mut bus).expect("bcd 50-1");
    }
    assert_eq!(cpu.a, 0x49);
    assert!(cpu.get_flag(flag::C));

    for _ in 0..3 {
        cpu.step(&mut bus).expect("bcd 00-1");
    }
    assert_eq!(cpu.a, 0x99);
    assert!(!cpu.get_flag(flag::C));

    cpu.step(&mut bus).expect("cld");
    assert!(!cpu.get_flag(flag::D));
}

#[test]
fn ricoh_2a03_ignores_decimal_flag() {
    let mut bus = FlatBus::new();
    bus.load(0x0400, &[0xF8, 0x18, 0xA9, 0x09, 0x69, 0x01]);
    bus.set_u16(0xFFFC, 0x0400);
    let mut cpu = Mos6502::new_2a03();
    let _c = cpu.reset(&mut bus);
    for _ in 0..4 {
        cpu.step(&mut bus).expect("step");
    }
    assert!(cpu.get_flag(flag::D));
    assert_eq!(cpu.a, 0x0A); // binary, not 0x10
}

#[test]
fn indirect_jmp_page_wrap_quirk() {
    let mut bus = FlatBus::new();
    bus.load(0x0200, &[0x6C, 0xFF, 0x30]); // JMP ($30FF)
    bus.load(0x30FF, &[0x34]);
    bus.load(0x3000, &[0x12]);
    bus.load(0x3100, &[0x99]); // must NOT be read
    bus.set_u16(0xFFFC, 0x0200);
    let mut cpu = Mos6502::new();
    let _c = cpu.reset(&mut bus);
    assert_eq!(cpu.step(&mut bus).expect("jmp ind"), 5);
    assert_eq!(cpu.pc, 0x1234);
}

#[test]
fn page_cross_penalties_read_vs_write_and_branch() {
    let mut bus = FlatBus::new();
    bus.set_u16(0xFFFC, 0x0400);
    bus.load(
        0x0400,
        &[
            0xA2, 0x05, // LDX #$05
            0xBD, 0xFE, 0x20, // LDA $20FE,X (5)
            0xBD, 0x00, 0x20, // LDA $2000,X (4)
            0x9D, 0xFE, 0x20, // STA $20FE,X (5)
            0xFE, 0xFE, 0x20, // INC $20FE,X (7)
            0x90, 0x02, // BCC +2 (taken, same page: 3)
        ],
    );
    bus.load(0x2103, &[0x41]);
    bus.load(0x2005, &[0x22]);
    let mut cpu = Mos6502::new();
    let _c = cpu.reset(&mut bus);
    assert_eq!(cpu.step(&mut bus).expect("ldx"), 2);
    assert_eq!(cpu.step(&mut bus).expect("lda cross"), 5);
    assert_eq!(cpu.a, 0x41);
    assert_eq!(cpu.step(&mut bus).expect("lda nocross"), 4);
    assert_eq!(cpu.step(&mut bus).expect("sta cross"), 5);
    assert_eq!(cpu.step(&mut bus).expect("inc cross"), 7);
    assert_eq!(bus.peek(0x2103), 0x23);
    assert_eq!(cpu.step(&mut bus).expect("bcc same page"), 3);

    // At 0x04FD, BCC +4 has post-operand PC=0x04FF -> target 0x0503 (crosses page: 4 cycles).
    cpu.pc = 0x04FD;
    bus.load(0x04FD, &[0x90, 0x04]);
    assert_eq!(cpu.step(&mut bus).expect("bcc cross fwd"), 4);
    assert_eq!(cpu.pc, 0x0503);

    // At 0x04FE, BCC +4 has post-operand PC=0x0500 -> target 0x0504 (same page: 3 cycles).
    cpu.pc = 0x04FE;
    bus.load(0x04FE, &[0x90, 0x04]);
    assert_eq!(cpu.step(&mut bus).expect("bcc same at boundary"), 3);
    assert_eq!(cpu.pc, 0x0504);

    // At 0x0500, BCC -4 has post-operand PC=0x0502 -> target 0x04FE (crosses backward: 4 cycles).
    cpu.pc = 0x0500;
    bus.load(0x0500, &[0x90, 0xFC]);
    assert_eq!(cpu.step(&mut bus).expect("bcc cross bwd"), 4);
    assert_eq!(cpu.pc, 0x04FE);

    // Not-taken branch is always 2 cycles.
    cpu.set_flag(flag::C, true);
    cpu.pc = 0x04FD;
    assert_eq!(cpu.step(&mut bus).expect("bcc not taken"), 2);
}

#[test]
fn interrupts_brk_php_plp_and_jsr_rts() {
    let mut bus = FlatBus::new();
    bus.load(
        0x0300,
        &[
            0x20, 0x10, 0x03, // JSR $0310
            0x58, // CLI
            0xEA, // NOP
            0x00, 0x00, // BRK + padding byte
            0xEA, // NOP at $0307
        ],
    );
    bus.load(
        0x0310,
        &[
            0x08, // PHP (pushes B|U)
            0x68, // PLA into A
            0x60, // RTS
        ],
    );
    bus.load(0x0500, &[0xE8, 0x40]); // INX; RTI (IRQ/BRK)
    bus.load(0x0600, &[0xC8, 0x40]); // INY; RTI (NMI)
    bus.set_u16(0xFFFC, 0x0300);
    bus.set_u16(0xFFFE, 0x0500);
    bus.set_u16(0xFFFA, 0x0600);

    let mut cpu = Mos6502::new();
    let _c = cpu.reset(&mut bus);
    assert_eq!(cpu.step(&mut bus).expect("jsr"), 6);
    assert_eq!(cpu.step(&mut bus).expect("php"), 3);
    assert_eq!(cpu.step(&mut bus).expect("pla"), 4);
    assert_eq!(cpu.a & (flag::B | flag::U), flag::B | flag::U);
    assert_eq!(cpu.step(&mut bus).expect("rts"), 6);
    assert_eq!(cpu.pc, 0x0303);

    // IRQ masked while I=1
    cpu.set_irq_line(true);
    cpu.step(&mut bus).expect("cli");
    assert!(!cpu.get_flag(flag::I));
    // Next step services IRQ
    assert_eq!(cpu.step(&mut bus).expect("irq"), 7);
    assert_eq!(cpu.pc, 0x0500);
    cpu.set_irq_line(false);
    cpu.step(&mut bus).expect("inx");
    cpu.step(&mut bus).expect("rti");
    assert_eq!(cpu.x, 1);

    // NMI even if I=1
    cpu.set_flag(flag::I, true);
    cpu.trigger_nmi();
    assert_eq!(cpu.step(&mut bus).expect("nmi"), 7);
    assert_eq!(cpu.pc, 0x0600);
    cpu.step(&mut bus).expect("iny");
    cpu.step(&mut bus).expect("rti");
    assert_eq!(cpu.y, 1);

    // BRK pushes PC+2 (0x0307)
    cpu.step(&mut bus).expect("nop");
    assert_eq!(cpu.step(&mut bus).expect("brk"), 7);
    cpu.step(&mut bus).expect("inx");
    cpu.step(&mut bus).expect("rti");
    assert_eq!(cpu.pc, 0x0307);
    assert_eq!(cpu.x, 2);
}

#[test]
fn nes_nrom_harness_runs_sum_loop_and_snapshots() {
    // Computes 1 + 2 + ... + 10 = 55 into WRAM[0x00], reads controller A bit into WRAM[0x01].
    let mut prg = vec![0xEAu8; 16_384];
    let prog: &[u8] = &[
        0xA9, 0x00, // 0x8000: LDA #$00
        0x85, 0x00, // 0x8002: STA $00
        0xA2, 0x0A, // 0x8004: LDX #$0A
        0x8A, // 0x8006: TXA
        0x18, // 0x8007: CLC
        0x65, 0x00, // 0x8008: ADC $00
        0x85, 0x00, // 0x800A: STA $00
        0xCA, // 0x800C: DEX
        0xD0, 0xF7, // 0x800D: BNE $8006
        0xA9, 0x01, // 0x800F: strobe = 1
        0x8D, 0x16, 0x40, 0xA9, 0x00, // 0x8014: strobe = 0
        0x8D, 0x16, 0x40, 0xAD, 0x16, 0x40, // 0x8019: read A button
        0x85, 0x01, // 0x801C: STA $01
        0x4C, 0x1E, 0x80, // 0x801E: JMP $801E
    ];
    prg[..prog.len()].copy_from_slice(prog);
    prg[0x3FFC] = 0x00;
    prg[0x3FFD] = 0x80;

    let mut ines = vec![0u8; 16 + prg.len()];
    ines[0..4].copy_from_slice(b"NES\x1A");
    ines[4] = 1;
    ines[16..].copy_from_slice(&prg);

    let mut m = NesNromMachine::new();
    m.load_rom(&ines).expect("load nrom");
    m.set_buttons(ButtonMask::EMPTY.with(ButtonMask::A, true));
    let cycles = m.step_frame().expect("frame");
    assert!(cycles > 29_000);
    assert_eq!(m.peek_wram(0x00), 55);
    assert_eq!(m.peek_wram(0x01), 1);

    let snap = m.snapshot();
    m.reset();
    assert_eq!(m.peek_wram(0x00), 0);
    m.restore(&snap).expect("restore");
    assert_eq!(m.peek_wram(0x00), 55);

    // Reject unsupported mapper honestly (mappers 0..=4 are supported).
    ines[6] = 0x30;
    ines[7] = 0x60; // mapper 99
    assert_eq!(m.load_rom(&ines), Err(PlatformError::UnsupportedMapper(99)));
}

#[test]
fn exhaustive_valid_bcd_adc_and_sbc() {
    let mut bus = FlatBus::new();
    let mut cpu = Mos6502::new();
    for a_dec in 0..100u8 {
        for b_dec in 0..100u8 {
            let a_bcd = ((a_dec / 10) << 4) | (a_dec % 10);
            let b_bcd = ((b_dec / 10) << 4) | (b_dec % 10);
            for carry_in in [false, true] {
                bus.load(0x0200, &[0x69, b_bcd, 0xE9, b_bcd]);
                cpu.pc = 0x0200;
                cpu.a = a_bcd;
                cpu.p = flag::U | flag::D | if carry_in { flag::C } else { 0 };
                cpu.step(&mut bus).expect("adc");
                let sum = a_dec + b_dec + u8::from(carry_in);
                let exp_add = (((sum % 100) / 10) << 4) | (sum % 10);
                assert_eq!(cpu.a, exp_add);
                assert_eq!(cpu.get_flag(flag::C), sum >= 100);

                cpu.pc = 0x0202;
                cpu.a = a_bcd;
                cpu.p = flag::U | flag::D | if carry_in { flag::C } else { 0 };
                cpu.step(&mut bus).expect("sbc");
                let sub = i16::from(a_dec) - i16::from(b_dec) - i16::from(!carry_in);
                let (mag, c_out) = if sub >= 0 {
                    (sub as u8, true)
                } else {
                    ((sub + 100) as u8, false)
                };
                let exp_sub = ((mag / 10) << 4) | (mag % 10);
                assert_eq!(cpu.a, exp_sub);
                assert_eq!(cpu.get_flag(flag::C), c_out);
            }
        }
    }
}

#[test]
fn indexed_indirect_wrap_shifts_bit_and_txs() {
    let mut bus = FlatBus::new();
    // (zp,X) wraps within zero page: 0xFE + 0x02 = 0x00, hi at 0x01.
    bus.load(0x0000, &[0x34, 0x12]);
    bus.load(0x1234, &[0xC1]);
    // (zp),Y wraps pointer read at 0xFF -> 0x00 and crosses page when Y=0x10.
    bus.load(0x00FF, &[0xF8]);
    bus.load(0x2008, &[0x77]);
    bus.load(
        0x0300,
        &[
            0xA2, 0x02, // LDX #$02
            0xA1, 0xFE, // LDA ($FE,X) -> [$1234] = 0xC1
            0x24, 0x00, // BIT $00 (0x34) -> V=0, N=0, Z=(0xC1 & 0x34 == 0 -> Z=1)
            0x0A, // ASL A -> 0x82, C=1, N=1, Z=0
            0x6A, // ROR A -> 0xC1, C=0
            0x4A, // LSR A -> 0x60, C=1
            0x2A, // ROL A -> 0xC1, C=0
            0xA0, 0x10, // LDY #$10
            0xA2, 0x20, // LDX #$20
            0x86, 0x00, // STA/STX $00 = 0x20 -> ptr at $FF is 0x20F8
            0xB1, 0xFF, // LDA ($FF),Y -> [$2108]? wait: 0x20F8 + 0x10 = 0x2108 (5+1=6)
            0xA2, 0x00, // LDX #$00 (sets Z=1)
            0xA9, 0x01, // LDA #$01 (clears Z=0)
            0x9A, // TXS (must NOT set Z!)
        ],
    );
    bus.load(0x2108, &[0x77]);
    bus.set_u16(0xFFFC, 0x0300);
    let mut cpu = Mos6502::new();
    let _c = cpu.reset(&mut bus);
    cpu.step(&mut bus).expect("ldx");
    assert_eq!(cpu.step(&mut bus).expect("lda (zp,x)"), 6);
    assert_eq!(cpu.a, 0xC1);
    cpu.step(&mut bus).expect("bit");
    assert!(cpu.get_flag(flag::Z) && !cpu.get_flag(flag::V) && !cpu.get_flag(flag::N));
    cpu.step(&mut bus).expect("asl");
    assert_eq!(cpu.a, 0x82);
    assert!(cpu.get_flag(flag::C));
    cpu.step(&mut bus).expect("ror");
    assert_eq!(cpu.a, 0xC1);
    cpu.step(&mut bus).expect("lsr");
    assert_eq!(cpu.a, 0x60);
    cpu.step(&mut bus).expect("rol");
    assert_eq!(cpu.a, 0xC1);
    cpu.step(&mut bus).expect("ldy");
    cpu.step(&mut bus).expect("ldx");
    cpu.step(&mut bus).expect("stx");
    assert_eq!(cpu.step(&mut bus).expect("lda (zp),y cross"), 6);
    assert_eq!(cpu.a, 0x77);
    cpu.step(&mut bus).expect("ldx 0");
    cpu.step(&mut bus).expect("lda 1");
    cpu.step(&mut bus).expect("txs");
    assert_eq!(cpu.sp, 0);
    assert!(!cpu.get_flag(flag::Z));
}

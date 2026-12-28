// SPDX-License-Identifier: MIT OR Apache-2.0
use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_sdk::{ButtonMask, GdfbFrame, PlatformError, PlatformMachine};

use crate::{CYCLE_TABLE, Chip8Machine, MAX_ROM_SIZE};

fn encode_ops(ops: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ops.len() * 2);
    for &op in ops {
        out.extend_from_slice(&op.to_be_bytes());
    }
    out
}

#[test]
fn cycle_table_is_non_flat() {
    assert!(CYCLE_TABLE.is_non_flat());
    assert_eq!(CYCLE_TABLE.implemented_count(), 256);
    assert!(CYCLE_TABLE.base(0xD0) > CYCLE_TABLE.base(0x60));
}

#[test]
fn chip8_self_test_rom_arithmetic_bcd_stack_and_collision() {
    // Self-test ROM exercising ALU, carry/borrow, shifts, CALL/RET, BCD, FX55/FX65,
    // font sprite draw, collision detection, and snapshot/GDFB output.
    let rom = encode_ops(&[
        0x00E0, // 0x200: CLS
        0x60FA, // 0x202: V0 = 250
        0x610A, // 0x204: V1 = 10
        0x8014, // 0x206: V0 += V1 -> 4, VF = 1
        0x3F01, // 0x208: SE VF, 1
        0x12FE, // 0x20A: fail trap
        0x627B, // 0x20C: V2 = 123
        0xA300, // 0x20E: I = 0x300
        0xF233, // 0x210: BCD(V2) -> [0x300..0x303] = [1, 2, 3]
        0x2220, // 0x212: CALL 0x220
        0x6302, // 0x214: V3 = 2 (x)
        0x6403, // 0x216: V4 = 3 (y)
        0xF029, // 0x218: I = font('4')
        0xD345, // 0x21A: DRW V3, V4, 5 -> VF = 0
        0xD345, // 0x21C: DRW V3, V4, 5 again -> VF = 1 (collision)
        0x121E, // 0x21E: loop forever
        // Subroutine at 0x220: store/load V0..V2 via FX55/FX65
        0xA310, // 0x220: I = 0x310
        0xF255, // 0x222: [I] = V0..V2 (I advances to 0x313 on CHIP-8)
        0x6505, // 0x224: V5 = 5
        0x6609, // 0x226: V6 = 9
        0x8565, // 0x228: V5 = 5 - 9 = 252, VF = 0 (borrow)
        0x8657, // 0x22A: V6 = 252 - 9 = 243, VF = 1 (no borrow)
        0x00EE, // 0x22C: RET
    ]);

    let mut m = Chip8Machine::new_chip8();
    m.load_rom(&rom).expect("load");
    for _ in 0..20 {
        let cycles = m.step_cycle().expect("step before collision");
        assert!(cycles > 0);
    }
    assert_eq!(m.regs()[0], 4);
    assert_eq!(&m.ram()[0x300..0x303], &[1, 2, 3]);
    assert_eq!(&m.ram()[0x310..0x313], &[4, 10, 123]);
    assert_eq!(m.regs()[5], 252);
    assert_eq!(m.regs()[6], 243);
    // Just after the first DRW: VF=0 and glyph '4' top row 0x90 is visible at (2,3) and (5,3).
    assert_eq!(m.regs()[0xF], 0);
    assert!(m.pixel(2, 3));
    assert!(!m.pixel(3, 3));
    assert!(m.pixel(5, 3));

    let snap = m.snapshot();
    let gdfb = GdfbFrame::encode_slice(64, 32, m.framebuffer_rgba()).expect("gdfb");
    let decoded = GdfbFrame::decode(&gdfb).expect("decode");
    assert_eq!(decoded.width, 64);
    assert_eq!(decoded.height, 32);

    // Second DRW XORs the glyph away and sets VF = 1.
    assert!(m.step_cycle().expect("second drw") > 0);
    assert_eq!(m.regs()[0xF], 1);
    assert!(!m.pixel(2, 3));

    // Restoring snapshot brings the glyph and VF=0 back identically.
    m.restore(&snap).expect("restore");
    assert_eq!(m.regs()[0xF], 0);
    assert!(m.pixel(2, 3));
    assert!(m.restore(&snap[..100]).is_err());
    let mut bad = snap;
    bad[5] = 1; // wrong mode
    assert!(m.restore(&bad).is_err());
}

#[test]
fn chip8_timers_keypad_and_audio() {
    let rom = encode_ops(&[
        0x6003, // V0 = 3
        0xF015, // DT = 3
        0xF018, // ST = 3
        0xF10A, // wait for key into V1
        0xE19E, // skip if key V1 pressed
        0x62FF, // skipped
        0x63AA, // V3 = 0xAA
        0x120E, // spin
    ]);
    let mut m = Chip8Machine::new_chip8();
    m.load_rom(&rom).expect("load");
    let _c = m.step_frame().expect("frame 1");
    assert_eq!(m.delay_timer(), 2);
    assert_eq!(m.sound_timer(), 2);
    let audio = m.drain_audio_i16();
    assert_eq!(audio.len(), 800);
    assert!(audio.iter().any(|&s| s != 0));
    assert_eq!(m.regs()[3], 0);

    m.set_buttons(ButtonMask::from_hex_keypad_u16(1 << 0xB));
    let _c2 = m.step_frame().expect("frame 2");
    assert_eq!(m.regs()[1], 0xB);
    assert_eq!(m.regs()[2], 0);
    assert_eq!(m.regs()[3], 0xAA);
}

#[test]
fn superchip_hires_scroll_16x16_rpl_and_exit() {
    let mut rom = encode_ops(&[
        0x00FF, // 0x200: HIGH (128x64)
        0x600A, // 0x202: V0 = 10
        0x6105, // 0x204: V1 = 5
        0xA212, // 0x206: I = 0x212 (16x16 sprite)
        0xD010, // 0x208: DRW V0, V1, 0 (16x16)
        0x00C2, // 0x20A: scroll down 2
        0x00FB, // 0x20C: scroll right 4
        0xF175, // 0x20E: store V0..V1 into RPL
        0x00FD, // 0x210: EXIT
    ]);
    // 16x16 sprite with a single top-left pixel set (0x8000) and bottom-right set (0x0001).
    let mut sprite = vec![0u8; 32];
    sprite[0] = 0x80;
    sprite[31] = 0x01;
    rom.extend_from_slice(&sprite);

    let mut m = Chip8Machine::new_superchip();
    m.load_rom(&rom).expect("load");
    let _c = m.step_frame().expect("run");
    assert!(m.is_hi_res());
    assert!(m.is_halted());
    assert!(m.pixel(14, 7)); // (10 + 4, 5 + 2)
    assert!(m.pixel(29, 22)); // (25 + 4, 20 + 2)
    assert!(!m.pixel(10, 5));
    assert_eq!(&m.rpl_flags()[0..2], &[10, 5]);
    assert_eq!(m.framebuffer_rgba().len(), 128 * 64 * 4);
}

#[test]
fn chip8_rejects_oversize_and_invalid_opcodes() {
    let mut m = Chip8Machine::new_chip8();
    assert!(matches!(m.load_rom(&[]), Err(PlatformError::InvalidRom(_))));
    assert!(matches!(
        m.load_rom(&vec![0u8; MAX_ROM_SIZE + 1]),
        Err(PlatformError::InvalidRom(_))
    ));
    m.load_rom(&encode_ops(&[0x00FF])).expect("load");
    assert!(matches!(
        m.step_cycle(),
        Err(PlatformError::InvalidOpcode { .. })
    ));
    // RET on empty stack -> StackError.
    m.load_rom(&encode_ops(&[0x00EE])).expect("load ret");
    assert!(matches!(m.step_cycle(), Err(PlatformError::StackError(_))));
    // Recursive CALL -> stack overflow after 16 calls.
    m.load_rom(&encode_ops(&[0x2200])).expect("load call");
    for _ in 0..16 {
        assert!(m.step_cycle().is_ok());
    }
    assert!(matches!(m.step_cycle(), Err(PlatformError::StackError(_))));
}

// SPDX-License-Identifier: MIT OR Apache-2.0
use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_sdk::{ButtonMask, PlatformId, PlatformMachine};

use crate::Msx2Machine;

fn make_msx_rom(size: usize, code: &[u8]) -> Vec<u8> {
    let mut rom = vec![0u8; size];
    rom[0..2].copy_from_slice(b"AB");
    rom[2..4].copy_from_slice(&0x4010u16.to_le_bytes());
    rom[0x10..0x10 + code.len()].copy_from_slice(code);
    rom
}

fn emit_out(code: &mut Vec<u8>, port: u8, val: u8) {
    code.extend_from_slice(&[0x3E, val, 0xD3, port]); // LD A, val; OUT (port), A
}

fn emit_vdp_reg(code: &mut Vec<u8>, reg: u8, val: u8) {
    emit_out(code, 0x99, val);
    emit_out(code, 0x99, 0x80 | reg);
}

#[test]
fn msx2_v9938_screen5_palette_and_hmmv_render() {
    let mut code = Vec::new();
    // SCREEN 5 (G4): R#0 = 0x06 (M4|M3), R#1 = 0x40 (BL=1), R#2 = 0x1F (page 0), R#9 = 0x80 (212 lines).
    emit_vdp_reg(&mut code, 0, 0x06);
    emit_vdp_reg(&mut code, 1, 0x40);
    emit_vdp_reg(&mut code, 2, 0x1F);
    emit_vdp_reg(&mut code, 9, 0x80);
    // Program palette entry 5 via R#16 + port 0x9A to RGB333 (7, 0, 7) -> magenta (255, 0, 255).
    emit_vdp_reg(&mut code, 16, 5);
    emit_out(&mut code, 0x9A, 0x77); // R=7, B=7
    emit_out(&mut code, 0x9A, 0x00); // G=0
    // Set indirect register pointer R#17 = 36 (DX, auto-increment) and issue HMMV 16x4 at (0,0) with 0x55.
    emit_vdp_reg(&mut code, 17, 36);
    for val in [0u8, 0, 0, 0, 16, 0, 4, 0, 0x55, 0x00, 0xC0] {
        emit_out(&mut code, 0x9B, val);
    }
    // HALT loop.
    code.extend_from_slice(&[0x76, 0x18, 0xFD]);

    let rom = make_msx_rom(0x4000, &code);
    let mut m = Msx2Machine::new();
    assert_eq!(m.spec().id, PlatformId::Msx2);
    assert_eq!(m.audio_channels(), 1);
    m.load_rom(&rom).expect("load msx2");
    assert_eq!(m.step_frame().expect("step 1"), 59_736);
    assert_eq!(m.step_frame().expect("step 2"), 59_736);

    let fb = m.framebuffer_rgba();
    assert_eq!(fb.len(), 512 * 212 * 4);
    // Pixel (0, 0) (doubled to 512) must be (255, 0, 255, 255).
    assert_eq!(&fb[0..4], &[255, 0, 255, 255]);
    // Pixel (15, 3) -> x=30..31 in 512px width.
    let p_in = (3 * 512 + 30) * 4;
    assert_eq!(&fb[p_in..p_in + 4], &[255, 0, 255, 255]);
    // Pixel (20, 0) -> x=40 outside rect -> black backdrop.
    let p_out = 40 * 4;
    assert_eq!(&fb[p_out..p_out + 4], &[0, 0, 0, 255]);
}

#[test]
fn msx2_v9938_screen8_and_hmmc_stream() {
    let mut code = Vec::new();
    // SCREEN 8 (G7): R#0 = 0x0E (M5|M4|M3), R#1 = 0x40, R#2 = 0x1F, R#9 = 0x80.
    emit_vdp_reg(&mut code, 0, 0x0E);
    emit_vdp_reg(&mut code, 1, 0x40);
    emit_vdp_reg(&mut code, 2, 0x1F);
    emit_vdp_reg(&mut code, 9, 0x80);
    // HMMC 2x1 at (2, 1): first byte 0xE0 (pure green GGGRRRBB), second byte 0x1C (pure red).
    emit_vdp_reg(&mut code, 17, 36);
    for val in [2u8, 0, 1, 0, 2, 0, 1, 0, 0xE0, 0x00, 0xF0] {
        emit_out(&mut code, 0x9B, val);
    }
    emit_vdp_reg(&mut code, 44, 0x1C);
    code.extend_from_slice(&[0x76, 0x18, 0xFD]);

    let rom = make_msx_rom(0x4000, &code);
    let mut m = Msx2Machine::new();
    m.load_rom(&rom).expect("load");
    m.step_frame().expect("step");

    let fb = m.framebuffer_rgba();
    let p0 = (512 + 4) * 4; // y=1, x=2 doubled -> 4
    let p1 = (512 + 6) * 4; // y=1, x=3 doubled -> 6
    assert_eq!(&fb[p0..p0 + 4], &[0, 255, 0, 255]);
    assert_eq!(&fb[p1..p1 + 4], &[255, 0, 0, 255]);
}

#[test]
fn msx2_mapper_rtc_subslot_ascii8_audio_input_and_snapshot() {
    let mut code = Vec::new();
    // 1. Verify MSX2 BIOS ID byte at 0x002D -> store at 0xC000 (RAM seg 1 initially).
    //    Switch RAM page 2 (0x8000) to segment 5 via port 0xFE, write 0xAB to 0x8000.
    //    Note: since ROM is 64 KiB (ASCII8), page 2 starts in slot 1 (ppi_a = 0xD4).
    //    Switch page 2 to slot 3 (RAM) via 0xA8 = 0xF4 first, write seg 5, restore 0xD4.
    emit_out(&mut code, 0xFE, 5);
    emit_out(&mut code, 0xA8, 0xF4);
    code.extend_from_slice(&[0x3E, 0xAB, 0x32, 0x00, 0x80]); // LD (0x8000), 0xAB -> seg 5
    emit_out(&mut code, 0xA8, 0xD4);
    // 2. Test ASCII8 banking: map bank 6 to 0x8000 (write 6 to 0x7000), read 0x8000 -> 0xC010 (seg 0).
    code.extend_from_slice(&[
        0x3E, 0x06, 0x32, 0x00, 0x70, 0x3A, 0x00, 0x80, 0x32, 0x10, 0xC0,
    ]);
    // 3. Test RP5C01 RTC block 2 reg 1 write 0x09, read back -> 0xC011.
    emit_out(&mut code, 0xB4, 13);
    emit_out(&mut code, 0xB5, 0x02);
    emit_out(&mut code, 0xB4, 1);
    emit_out(&mut code, 0xB5, 0x09);
    code.extend_from_slice(&[0xDB, 0xB5, 0x32, 0x11, 0xC0]);
    // 4. Test expanded secondary slot register at 0xFFFF (page 3 is slot 3, expanded):
    //    write 0x00 (all subslots 0), read back !0x00 = 0xFF -> 0xC012.
    code.extend_from_slice(&[
        0x3E, 0x00, 0x32, 0xFF, 0xFF, 0x3A, 0xFF, 0xFF, 0x32, 0x12, 0xC0,
    ]);
    // 5. Read MSX2 BIOS ID byte at 0x002D -> 0xC013.
    code.extend_from_slice(&[0x3A, 0x2D, 0x00, 0x32, 0x13, 0xC0]);
    // 6. Enable AY-3-8910 tone A: reg 0 = 0x20, reg 7 = 0x3E, reg 8 = 0x0F.
    emit_out(&mut code, 0xA0, 0);
    emit_out(&mut code, 0xA1, 0x20);
    emit_out(&mut code, 0xA0, 7);
    emit_out(&mut code, 0xA1, 0x3E);
    emit_out(&mut code, 0xA0, 8);
    emit_out(&mut code, 0xA1, 0x0F);
    // 7. Install H.KEYI at 0xFD9A -> JP 0x4100; enable line IRQ R#19 = 10, R#0 = 0x10; EI.
    code.extend_from_slice(&[
        0x3E, 0xC3, 0x32, 0x9A, 0xFD, 0x21, 0x00, 0x41, 0x22, 0x9B, 0xFD,
    ]);
    emit_vdp_reg(&mut code, 19, 10);
    emit_vdp_reg(&mut code, 0, 0x10);
    code.push(0xFB); // EI
    // 8. Poll PSG reg 14 (joystick 1) -> 0xC014 in a loop, incrementing 0xC015.
    let loop_addr = 0x4010u16 + code.len() as u16;
    emit_out(&mut code, 0xA0, 14);
    code.extend_from_slice(&[0xDB, 0xA2, 0x32, 0x14, 0xC0, 0x21, 0x15, 0xC0, 0x34, 0xC3]);
    code.extend_from_slice(&loop_addr.to_le_bytes());

    let mut rom = make_msx_rom(65_536, &code);
    rom[6 * 8_192] = 0x7E; // Marker byte in ASCII8 bank 6.
    // H.KEYI at 0x4100 (offset 0x100): read S#1 via R#15=1, restore R#15=0, inc (0xC016), RET.
    let mut isr = Vec::new();
    emit_vdp_reg(&mut isr, 15, 1);
    isr.extend_from_slice(&[0xDB, 0x99]); // IN A,(0x99) -> clears S#1 FH
    emit_vdp_reg(&mut isr, 15, 0);
    isr.extend_from_slice(&[0x21, 0x16, 0xC0, 0x34, 0xC9]); // INC (0xC016); RET
    rom[0x100..0x100 + isr.len()].copy_from_slice(&isr);

    let mut m = Msx2Machine::new();
    m.load_rom(&rom).expect("load 64k");
    m.step_frame().expect("frame 1");

    // RAM page 3 defaults to segment 0 (offset 0..0x4000).
    assert_eq!(m.peek_ram(5 * 16_384), 0xAB); // segment 5 written
    assert_eq!(m.peek_ram(0x0010), 0x7E); // ASCII8 bank 6
    assert_eq!(m.peek_ram(0x0011), 0x09); // RTC nibble
    assert_eq!(m.peek_ram(0x0012), 0xFF); // inverted subslot
    assert_eq!(m.peek_ram(0x0013), 0x01); // MSX2 ID
    assert_eq!(m.peek_ram(0x0014), 0xFF); // no joystick pressed
    assert!(m.peek_ram(0x0016) >= 1, "line IRQ should fire");

    let audio = m.drain_audio_i16();
    assert!(audio.len() > 700);
    assert!(audio.iter().any(|&s| s != 0));

    m.set_buttons(
        ButtonMask::EMPTY
            .with(ButtonMask::UP, true)
            .with(ButtonMask::A, true),
    );
    m.step_frame().expect("frame 2");
    assert_eq!(m.peek_ram(0x0014) & 0x11, 0x00);

    // Atomic snapshot round-trip and corrupt rejection.
    let _discard_pre = m.drain_audio_i16();
    let snap = m.snapshot();
    let cnt_snap = m.peek_ram(0x0015);
    m.step_frame().expect("frame 3");
    let fb_after = m.framebuffer_rgba().to_vec();
    let aud_after = m.drain_audio_i16();
    let cnt_after = m.peek_ram(0x0015);
    assert_ne!(cnt_snap, cnt_after);

    assert!(m.restore(&[]).is_err());
    assert!(m.restore(&snap[..snap.len() - 1]).is_err());
    let mut bad = snap.clone();
    bad[1] ^= 0xFF;
    assert!(m.restore(&bad).is_err());
    let mut extra = snap.clone();
    extra.push(0x42);
    assert!(m.restore(&extra).is_err());
    assert_eq!(m.peek_ram(0x0015), cnt_after);

    m.restore(&snap).expect("restore");
    let _discard = m.drain_audio_i16();
    m.step_frame().expect("replay");
    assert_eq!(m.peek_ram(0x0015), cnt_after);
    assert_eq!(m.framebuffer_rgba(), fb_after.as_slice());
    assert_eq!(m.drain_audio_i16(), aud_after);
}

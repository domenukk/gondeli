// SPDX-License-Identifier: MIT OR Apache-2.0
use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_sdk::{ButtonMask, PlatformId, PlatformMachine};

use crate::Atari5200Machine;
use crate::atari_shared::tia_ntsc_rgb;

fn make_32k_rom(code: &[u8]) -> Vec<u8> {
    let mut rom = vec![0xEAu8; 32_768];
    rom[..code.len()].copy_from_slice(code);
    // Cartridge entry vector at $BFFE..=$BFFF -> offset 0x7FFE..=0x7FFF.
    rom[0x7FFE..0x8000].copy_from_slice(&0x4000u16.to_le_bytes());
    rom
}

fn wrap_car(cart_type: u32, payload: &[u8]) -> Vec<u8> {
    let checksum = payload
        .iter()
        .fold(0u32, |acc, &b| acc.wrapping_add(u32::from(b)));
    let mut out = Vec::with_capacity(16 + payload.len());
    out.extend_from_slice(b"CART");
    out.extend_from_slice(&cart_type.to_be_bytes());
    out.extend_from_slice(&checksum.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(payload);
    out
}

#[test]
fn atari5200_renders_antic_display_list_and_gtia_colors() {
    // Program at $4000:
    // Set COLBK ($C01A) = $00, COLPF0 ($C016) = $46, COLPF1 ($C017) = $88.
    // Set pixel byte at RAM $2000 = $55 (pattern 01_01_01_01 -> COLPF0).
    // Build display list at $4100: 3x blank 8 ($70), mode $E LMS $2000 ($4E 00 20), JVB $4100.
    let mut code = Vec::new();
    // LDA #$46; STA $C016 (COLPF0)
    code.extend_from_slice(&[0xA9, 0x46, 0x8D, 0x16, 0xC0]);
    // LDA #$12; STA $C01A (COLBK)
    code.extend_from_slice(&[0xA9, 0x12, 0x8D, 0x1A, 0xC0]);
    // LDA #$55; STA $2000
    code.extend_from_slice(&[0xA9, 0x55, 0x8D, 0x00, 0x20]);
    // LDA #$00; STA $D402 (DLISTL); LDA #$41; STA $D403 (DLISTH)
    code.extend_from_slice(&[0xA9, 0x00, 0x8D, 0x02, 0xD4, 0xA9, 0x41, 0x8D, 0x03, 0xD4]);
    // LDA #$22; STA $D400 (DMACTL: DL DMA + normal 320 playfield)
    code.extend_from_slice(&[0xA9, 0x22, 0x8D, 0x00, 0xD4]);
    // Loop: JMP $401E
    let loop_addr = 0x4000u16 + code.len() as u16;
    code.push(0x4C);
    code.extend_from_slice(&loop_addr.to_le_bytes());

    let mut rom = make_32k_rom(&code);
    // Display list at $4100 (ROM offset 0x0100).
    rom[0x0100..0x0109].copy_from_slice(&[0x70, 0x70, 0x70, 0x4E, 0x00, 0x20, 0x41, 0x00, 0x41]);

    let mut m = Atari5200Machine::new();
    assert_eq!(m.spec().id, PlatformId::Atari5200);
    assert_eq!(m.audio_channels(), 1);
    m.load_rom(&rom).expect("load 32k rom");
    assert!(m.step_frame().expect("step") >= 29_000);

    let fb = m.framebuffer_rgba();
    assert_eq!(fb.len(), 320 * 192 * 4);
    let expected_pf0 = tia_ntsc_rgb(0x46);
    assert_eq!(
        &fb[0..4],
        &[expected_pf0[0], expected_pf0[1], expected_pf0[2], 0xFF]
    );
    // Row 1 is past JVB so it shows COLBK ($12).
    let expected_bk = tia_ntsc_rgb(0x12);
    let row1 = 320 * 4;
    assert_eq!(
        &fb[row1..row1 + 4],
        &[expected_bk[0], expected_bk[1], expected_bk[2], 0xFF]
    );
}

#[test]
fn atari5200_pokey_audio_input_random_and_vbi_nmi() {
    let mut code = Vec::new();
    // Install VBI handler at $4080 into $0202..=$0203.
    code.extend_from_slice(&[0xA9, 0x80, 0x8D, 0x02, 0x02, 0xA9, 0x40, 0x8D, 0x03, 0x02]);
    // Enable VBI NMI: LDA #$40; STA $D40E.
    code.extend_from_slice(&[0xA9, 0x40, 0x8D, 0x0E, 0xD4]);
    // Configure POKEY ch1: AUDF1 = $20, AUDC1 = $AF (pure tone, full vol), STIMER.
    code.extend_from_slice(&[
        0xA9, 0x20, 0x8D, 0x00, 0xE8, 0xA9, 0xAF, 0x8D, 0x01, 0xE8, 0x8D, 0x09, 0xE8,
    ]);
    // Enable POKEY timer1 IRQ and CLI (handler at $4090).
    code.extend_from_slice(&[
        0xA9, 0x90, 0x8D, 0x00, 0x02, 0xA9, 0x40, 0x8D, 0x01, 0x02, 0xA9, 0x01, 0x8D, 0x0E, 0xE8,
        0x58,
    ]);
    // Poll POT0 ($E800) -> $0010, TRIG0 ($C010) -> $0011, SKSTAT ($E80F) -> $0012, RANDOM -> $0013.
    let poll = 0x4000u16 + code.len() as u16;
    code.extend_from_slice(&[
        0xAD, 0x00, 0xE8, 0x85, 0x10, 0xAD, 0x10, 0xC0, 0x85, 0x11, 0xAD, 0x0F, 0xE8, 0x85, 0x12,
        0xAD, 0x0A, 0xE8, 0x85, 0x13, 0x4C,
    ]);
    code.extend_from_slice(&poll.to_le_bytes());

    let mut rom = make_32k_rom(&code);
    // VBI handler at $4080: INC $0020; JMP $F858 (default pop+RTI).
    rom[0x0080..0x0085].copy_from_slice(&[0xE6, 0x20, 0x4C, 0x58, 0xF8]);
    // IRQ handler at $4090: PHA; INC $0021; LDA #$00; STA $E80E; LDA #$01; STA $E80E; PLA; RTI.
    rom[0x0090..0x009F].copy_from_slice(&[
        0x48, 0xE6, 0x21, 0xA9, 0x00, 0x8D, 0x0E, 0xE8, 0xA9, 0x01, 0x8D, 0x0E, 0xE8, 0x68, 0x40,
    ]);

    let car = wrap_car(4, &rom);
    let mut m = Atari5200Machine::new();
    m.load_rom(&car).expect("load .car");
    m.set_buttons(ButtonMask::EMPTY);
    m.step_frame().expect("frame 1");
    assert_eq!(m.peek_ram(0x10), 0x72); // centered POT0
    assert_eq!(m.peek_ram(0x11), 0x01); // TRIG0 released
    assert_eq!(m.peek_ram(0x12) & 0x08, 0x08); // top fire released
    assert!(m.peek_ram(0x20) >= 1, "VBI should fire");
    assert!(m.peek_ram(0x21) >= 1, "POKEY timer IRQ should fire");

    let audio = m.drain_audio_i16();
    assert!(audio.len() > 700);
    assert!(audio.iter().any(|&s| s > 0) && audio.iter().any(|&s| s < 0));

    let r1 = m.peek_ram(0x13);
    m.set_buttons(
        ButtonMask::EMPTY
            .with(ButtonMask::RIGHT, true)
            .with(ButtonMask::A, true)
            .with(ButtonMask::B, true),
    );
    m.step_frame().expect("frame 2");
    assert_eq!(m.peek_ram(0x10), 0xE4); // RIGHT
    assert_eq!(m.peek_ram(0x11), 0x00); // TRIG0 pressed
    assert_eq!(m.peek_ram(0x12) & 0x08, 0x00); // B pressed
    // RANDOM should be non-trivial across frames (step a few more if unlucky equal).
    let mut saw_diff = m.peek_ram(0x13) != r1;
    for _ in 0..4 {
        m.step_frame().expect("frame");
        if m.peek_ram(0x13) != r1 {
            saw_diff = true;
            break;
        }
    }
    assert!(saw_diff, "POKEY RANDOM LFSR should advance");
}

#[test]
fn atari5200_mirroring_and_atomic_snapshot() {
    // 4 KiB ROM mirrored into $4000..=$BFFF; entry at $BFFE -> offset 0x0FFE -> $B000.
    let mut rom4k = vec![0xEAu8; 4_096];
    // INC $0040; JMP $B000
    rom4k[0..5].copy_from_slice(&[0xE6, 0x40, 0x4C, 0x00, 0xB0]);
    rom4k[0x0FFE..0x1000].copy_from_slice(&0xB000u16.to_le_bytes());

    let mut m = Atari5200Machine::new();
    m.load_rom(&rom4k).expect("load 4k");
    m.step_frame().expect("frame 1");
    let snap = m.snapshot();
    let ram_at_snap = m.peek_ram(0x40);
    let _discard = m.drain_audio_i16();
    m.step_frame().expect("frame 2");
    let fb_expected = m.framebuffer_rgba().to_vec();
    let aud_expected = m.drain_audio_i16();
    let ram_expected = m.peek_ram(0x40);
    assert_ne!(ram_at_snap, ram_expected);

    // Corrupt, truncated, wrong magic, trailing byte must fail without mutating state.
    assert!(m.restore(&[]).is_err());
    assert!(m.restore(&snap[..snap.len() - 1]).is_err());
    let mut bad_magic = snap.clone();
    bad_magic[0] ^= 0xFF;
    assert!(m.restore(&bad_magic).is_err());
    let mut trailing = snap.clone();
    trailing.push(0x99);
    assert!(m.restore(&trailing).is_err());
    assert_eq!(m.peek_ram(0x40), ram_expected);

    // Valid restore replays identically.
    m.restore(&snap).expect("restore");
    assert_eq!(m.peek_ram(0x40), ram_at_snap);
    let _discard2 = m.drain_audio_i16();
    m.step_frame().expect("replay");
    assert_eq!(m.peek_ram(0x40), ram_expected);
    assert_eq!(m.framebuffer_rgba(), fb_expected.as_slice());
    assert_eq!(m.drain_audio_i16(), aud_expected);

    // Two-chip 16K .car (type 6) maps first 8K at $4000/$6000 and second 8K at $8000/$A000.
    let mut rom16k = vec![0xEAu8; 16_384];
    rom16k[0x0100] = 0x5A; // first chip + $100 -> readable at $6100
    // LDA $6100; STA $0050; JMP $8000
    rom16k[0x2000..0x2008].copy_from_slice(&[0xAD, 0x00, 0x61, 0x85, 0x50, 0x4C, 0x00, 0x80]);
    rom16k[0x3FFE..0x4000].copy_from_slice(&0x8000u16.to_le_bytes());
    m.load_rom(&wrap_car(6, &rom16k)).expect("load 2-chip 16k");
    m.step_frame().expect("frame");
    assert_eq!(m.peek_ram(0x50), 0x5A);

    // Invalid ROM sizes rejected.
    assert!(m.load_rom(&[]).is_err());
    assert!(m.load_rom(&[0u8; 1234]).is_err());
}

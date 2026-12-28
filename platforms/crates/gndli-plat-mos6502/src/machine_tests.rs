// SPDX-License-Identifier: MIT OR Apache-2.0
use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_sdk::{ButtonMask, GdauFrame, GdfbFrame, PlatformId, PlatformMachine};

use crate::{Atari2600Machine, Atari7800Machine, FdsMachine, NesMachine};

fn make_ines(mapper: u16, prg: &[u8], chr: &[u8], vertical: bool) -> Vec<u8> {
    let mut rom = vec![0u8; 16 + prg.len() + chr.len()];
    rom[0..4].copy_from_slice(b"NES\x1A");
    rom[4] = (prg.len() / 16_384) as u8;
    rom[5] = (chr.len() / 8_192) as u8;
    rom[6] = (((mapper & 0x0F) as u8) << 4) | u8::from(vertical);
    rom[7] = (mapper & 0xF0) as u8;
    rom[16..16 + prg.len()].copy_from_slice(prg);
    rom[16 + prg.len()..].copy_from_slice(chr);
    rom
}

fn pixel_at(fb: &[u8], width: usize, x: usize, y: usize) -> [u8; 4] {
    let i = (y * width + x) * 4;
    [fb[i], fb[i + 1], fb[i + 2], fb[i + 3]]
}

#[test]
fn nes_full_ppu_sprite_dma_nmi_apu_input_and_snapshot() {
    let mut prg = vec![0xEAu8; 16_384];
    let mut chr = vec![0u8; 8_192];
    // Tile 1: solid color 1 (plane 0 = 0xFF, plane 1 = 0x00).
    for row in 0..8usize {
        chr[16 + row] = 0xFF;
    }
    // Tile 2: solid color 2 (plane 0 = 0x00, plane 1 = 0xFF).
    for row in 0..8usize {
        chr[32 + 8 + row] = 0xFF;
    }

    let reset_code: &[u8] = &[
        0x78, // SEI
        0xD8, // CLD
        0xA2, 0xFF, 0x9A, // LDX #$FF; TXS
        // Load palette $3F00 = $01 (blue), $3F01 = $30 (white), $3F12 = $16 (red).
        0xAD, 0x02, 0x20, // BIT/LDA $2002
        0xA9, 0x3F, 0x8D, 0x06, 0x20, // PPUADDR hi $3F
        0xA9, 0x00, 0x8D, 0x06, 0x20, // PPUADDR lo $00
        0xA9, 0x01, 0x8D, 0x07, 0x20, // backdrop = $01
        0xA9, 0x30, 0x8D, 0x07, 0x20, // bg c1 = $30
        0xA9, 0x3F, 0x8D, 0x06, 0x20, // PPUADDR hi $3F
        0xA9, 0x12, 0x8D, 0x06, 0x20, // PPUADDR lo $12
        0xA9, 0x16, 0x8D, 0x07, 0x20, // spr pal0 c2 = $16
        // Write tile 1 at nametable $2000 (0,0) and $2001 (1,0).
        0xA9, 0x20, 0x8D, 0x06, 0x20, 0xA9, 0x00, 0x8D, 0x06, 0x20, 0xA9, 0x01, 0x8D, 0x07, 0x20,
        0xA9, 0x01, 0x8D, 0x07, 0x20,
        // Prepare OAM sprite 0 in page $0200: y=15 (drawn at y=16), tile=2, attr=0, x=24.
        0xA9, 0x0F, 0x8D, 0x00, 0x02, 0xA9, 0x02, 0x8D, 0x01, 0x02, 0xA9, 0x00, 0x8D, 0x02, 0x02,
        0xA9, 0x18, 0x8D, 0x03, 0x02,
        // Hide sprites 1..63 by setting Y=$FF at $0204..$02FC.
        0xA9, 0xFF, 0xA2, 0x04, 0x9D, 0x00, 0x02, 0xE8, 0xE8, 0xE8, 0xE8, 0xD0, 0xF7,
        // OAM DMA from page $02.
        0xA9, 0x00, 0x8D, 0x03, 0x20, 0xA9, 0x02, 0x8D, 0x14, 0x40,
        // Reset scroll to (0, 0) and enable PPU + NMI.
        0xA9, 0x00, 0x8D, 0x05, 0x20, 0x8D, 0x05, 0x20, 0xA9, 0x80, 0x8D, 0x00,
        0x20, // PPUCTRL = NMI
        0xA9, 0x1E, 0x8D, 0x01, 0x20, // PPUMASK = BG + SPR + left8
        // Enable APU pulse 1 (duty 50%, const vol 15, period $040, length $08).
        0xA9, 0x01, 0x8D, 0x15, 0x40, 0xA9, 0xBF, 0x8D, 0x00, 0x40, 0xA9, 0x40, 0x8D, 0x02, 0x40,
        0xA9, 0x08, 0x8D, 0x03, 0x40,
        // Loop: strobe joypad and store A bit to $10, B bit to $11.
        0xA9, 0x01, 0x8D, 0x16, 0x40, 0xA9, 0x00, 0x8D, 0x16, 0x40, 0xAD, 0x16, 0x40, 0x85, 0x10,
        0xAD, 0x16, 0x40, 0x85, 0x11, 0x4C, 0x00, 0x80, // patched below to loop start
    ];
    prg[..reset_code.len()].copy_from_slice(reset_code);
    let loop_addr = 0x8000u16 + (reset_code.len() - 23) as u16;
    prg[reset_code.len() - 2..reset_code.len()].copy_from_slice(&loop_addr.to_le_bytes());

    // NMI at $8200: INC $12; restore scroll 0,0; RTI.
    let nmi_code: &[u8] = &[
        0x48, // PHA
        0xE6, 0x12, // INC $12
        0xA9, 0x00, 0x8D, 0x05, 0x20, 0x8D, 0x05, 0x20, 0x68, // PLA
        0x40, // RTI
    ];
    prg[0x0200..0x0200 + nmi_code.len()].copy_from_slice(nmi_code);
    prg[0x3FFA..0x3FFC].copy_from_slice(&0x8200u16.to_le_bytes());
    prg[0x3FFC..0x3FFE].copy_from_slice(&0x8000u16.to_le_bytes());

    let rom = make_ines(0, &prg, &chr, true);
    let mut nes = NesMachine::new();
    nes.load_rom(&rom).expect("load nes");
    nes.set_buttons(ButtonMask::EMPTY.with(ButtonMask::A, true));
    nes.step_frame().expect("frame 1");
    nes.step_frame().expect("frame 2");

    let fb = nes.framebuffer_rgba();
    let gdfb = GdfbFrame::encode_slice(256, 240, fb).expect("gdfb encode");
    assert_eq!(GdfbFrame::decode(&gdfb).expect("gdfb decode").width, 256);

    let bg_tile_px = pixel_at(fb, 256, 2, 2);
    let spr_px = pixel_at(fb, 256, 26, 18);
    let backdrop_px = pixel_at(fb, 256, 100, 100);
    assert_eq!(bg_tile_px[3], 0xFF);
    assert_ne!(bg_tile_px, backdrop_px, "BG tile must differ from backdrop");
    assert_ne!(spr_px, backdrop_px, "sprite 0 must differ from backdrop");
    assert_ne!(spr_px, bg_tile_px, "sprite 0 must use sprite palette");
    assert!(nes.peek_wram(0x12) >= 1, "VBlank NMI must fire");
    assert_eq!(nes.peek_wram(0x10), 1, "A button pressed");
    assert_eq!(nes.peek_wram(0x11), 0, "B button released");

    let audio = nes.drain_audio_i16();
    assert!(audio.len() > 1_000, "expected ~1600 samples for 2 frames");
    assert!(audio.iter().any(|&s| s != 0), "APU pulse 1 must be audible");
    let gdau = GdauFrame::encode_slice(48_000, 1, &audio).expect("gdau encode");
    assert_eq!(GdauFrame::decode(&gdau).expect("gdau decode").pcm, audio);

    // Snapshot / restore determinism.
    let snap = nes.snapshot();
    let fb_before = nes.framebuffer_rgba().to_vec();
    nes.step_frame().expect("frame 3a");
    let fb_after_a = nes.framebuffer_rgba().to_vec();
    let aud_after_a = nes.drain_audio_i16();

    nes.reset();
    nes.restore(&snap).expect("restore");
    assert_eq!(nes.framebuffer_rgba(), fb_before.as_slice());
    nes.step_frame().expect("frame 3b");
    assert_eq!(nes.framebuffer_rgba(), fb_after_a.as_slice());
    assert_eq!(nes.drain_audio_i16(), aud_after_a);
}

#[test]
fn nes_mappers_uxrom_cnrom_mmc1_and_mmc3() {
    // Mapper 2 (UxROM): 2x16 KiB PRG, switch bank 0 -> 1? Fixed last bank is 1, write 1 to $8000 maps bank 1.
    let mut prg = vec![0xEAu8; 32_768];
    prg[0x0000] = 0x11; // bank 0 signature
    prg[0x4000] = 0x22; // bank 1 signature (fixed at $C000)
    let code: &[u8] = &[
        0xAD, 0x00, 0x80, 0x85, 0x00, // [$00] = 0x11
        0xA9, 0x01, 0x8D, 0x00, 0x80, // select bank 1
        0xAD, 0x00, 0x80, 0x85, 0x01, // [$01] = 0x22
        0x4C, 0x0F, 0xC1,
    ];
    prg[0x4100..0x4100 + code.len()].copy_from_slice(code);
    prg[0x7FFC..0x7FFE].copy_from_slice(&0xC100u16.to_le_bytes());
    let mut nes = NesMachine::new();
    nes.load_rom(&make_ines(2, &prg, &[], false))
        .expect("uxrom");
    nes.step_frame().expect("run uxrom");
    assert_eq!(nes.peek_wram(0x00), 0x11);
    assert_eq!(nes.peek_wram(0x01), 0x22);

    // Mapper 3 (CNROM): 2x8 KiB CHR, select bank 1 and verify PPUDATA read.
    let mut prg3 = vec![0xEAu8; 16_384];
    let mut chr3 = vec![0u8; 16_384];
    chr3[0] = 0xAA;
    chr3[8_192] = 0x55;
    let code3: &[u8] = &[
        0xA9, 0x01, 0x8D, 0x00, 0x80, // CHR bank 1
        0xA9, 0x00, 0x8D, 0x06, 0x20, 0x8D, 0x06, 0x20, // PPUADDR = $0000
        0xAD, 0x07, 0x20, // dummy buffered read
        0xAD, 0x07, 0x20, // real read = 0x55
        0x85, 0x02, 0x4C, 0x00, 0x80,
    ];
    prg3[..code3.len()].copy_from_slice(code3);
    let jmp3 = 0x8000u16 + (code3.len() - 3) as u16;
    prg3[code3.len() - 2..code3.len()].copy_from_slice(&jmp3.to_le_bytes());
    prg3[0x3FFC..0x3FFE].copy_from_slice(&0x8000u16.to_le_bytes());
    nes.load_rom(&make_ines(3, &prg3, &chr3, false))
        .expect("cnrom");
    nes.step_frame().expect("run cnrom");
    assert_eq!(nes.peek_wram(0x02), 0x55);

    // Mapper 1 (MMC1): 4x16 KiB PRG, switch $8000 bank to 2 via 5 serial writes.
    let mut prg1 = vec![0xEAu8; 65_536];
    prg1[0x8000] = 0x77; // bank 2 byte 0
    let code1: &[u8] = &[
        0xA9, 0x80, 0x8D, 0x00, 0x80, // reset shift reg (ctrl |= $0C)
        // Serial write value 0b00010 (2) to $E000 (LSB first).
        0xA9, 0x00, 0x8D, 0x00, 0xE0, 0xA9, 0x01, 0x8D, 0x00, 0xE0, 0xA9, 0x00, 0x8D, 0x00, 0xE0,
        0xA9, 0x00, 0x8D, 0x00, 0xE0, 0xA9, 0x00, 0x8D, 0x00, 0xE0, 0xAD, 0x00, 0x80, 0x85,
        0x03, // [$03] = 0x77
        0x4C, 0x00, 0xC1,
    ];
    prg1[0xC100..0xC100 + code1.len()].copy_from_slice(code1);
    let jmp1 = 0xC100u16 + (code1.len() - 3) as u16;
    prg1[0xC100 + code1.len() - 2..0xC100 + code1.len()].copy_from_slice(&jmp1.to_le_bytes());
    prg1[0xFFFC..0xFFFE].copy_from_slice(&0xC100u16.to_le_bytes());
    nes.load_rom(&make_ines(1, &prg1, &[], false))
        .expect("mmc1");
    nes.step_frame().expect("run mmc1");
    assert_eq!(nes.peek_wram(0x03), 0x77);

    // Mapper 4 (MMC3): 4x8 KiB PRG, switch R6 -> bank 1 and trigger scanline IRQ.
    let mut prg4 = vec![0xEAu8; 32_768];
    prg4[0x2000] = 0x99; // 8 KiB bank 1
    let code4: &[u8] = &[
        0xA9, 0x40, 0x8D, 0x17, 0x40, // inhibit APU frame IRQ
        0x58, // CLI
        0xA9, 0x06, 0x8D, 0x00, 0x80, // select R6
        0xA9, 0x01, 0x8D, 0x01, 0x80, // R6 = bank 1
        0xAD, 0x00, 0x80, 0x85, 0x04, // [$04] = 0x99
        0xA9, 0x04, 0x8D, 0x00, 0xC0, // IRQ latch = 4
        0x8D, 0x01, 0xC0, // IRQ reload
        0x8D, 0x01, 0xE0, // IRQ enable
        0xA9, 0x08, 0x8D, 0x01, 0x20, // enable BG rendering so A12 clocks
        0x4C, 0x00, 0xE0,
    ];
    prg4[0x6000..0x6000 + code4.len()].copy_from_slice(code4);
    let jmp4 = 0xE000u16 + (code4.len() - 3) as u16;
    prg4[0x6000 + code4.len() - 2..0x6000 + code4.len()].copy_from_slice(&jmp4.to_le_bytes());
    let irq4: &[u8] = &[0xE6, 0x05, 0x8D, 0x00, 0xE0, 0x40]; // INC $05; ack IRQ; RTI
    prg4[0x6100..0x6100 + irq4.len()].copy_from_slice(irq4);
    prg4[0x7FFC..0x7FFE].copy_from_slice(&0xE000u16.to_le_bytes());
    prg4[0x7FFE..0x8000].copy_from_slice(&0xE100u16.to_le_bytes());
    nes.load_rom(&make_ines(4, &prg4, &[], false))
        .expect("mmc3");
    nes.step_frame().expect("run mmc3");
    assert_eq!(nes.peek_wram(0x04), 0x99);
    assert!(nes.peek_wram(0x05) >= 1, "MMC3 scanline IRQ must fire");
}

#[test]
fn atari2600_full_tia_riot_audio_input_f8_and_snapshot() {
    let mut rom = vec![0xEAu8; 4_096];
    let code: &[u8] = &[
        0x78, 0xD8, 0xA2, 0xFF, 0x9A, // SEI; CLD; LDX #$FF; TXS
        0xA9, 0x00, 0x85, 0x01, // VBLANK = 0
        0xA9, 0x84, 0x85, 0x09, // COLUBK = blue
        0xA9, 0x46, 0x85, 0x08, // COLUPF = red
        0xA9, 0x0F, 0x85, 0x0E, // PF1 = $0F
        0xA9, 0x0E, 0x85, 0x06, // COLUP0 = white
        0xA9, 0xFF, 0x85, 0x1B, // GRP0 = $FF
        0x85, 0x10, // RESP0
        // Audio ch0: pure tone mode 4, freq 4, vol 12.
        0xA9, 0x04, 0x85, 0x15, 0xA9, 0x04, 0x85, 0x17, 0xA9, 0x0C, 0x85, 0x19,
        // Start RIOT timer TIM64T = 20.
        0xA9, 0x14, 0x8D, 0x96, 0x02,
        // Read SWCHA ($0280) -> $80, INPT4 ($0C) -> $81, INTIM ($0284) -> $82.
        0xAD, 0x80, 0x02, 0x85, 0x80, 0xA5, 0x0C, 0x85, 0x81, 0x85, 0x02, // WSYNC
        0xAD, 0x84, 0x02, 0x85, 0x82, 0x4C, 0x00, 0xF0, // patched below to loop start
    ];
    rom[..code.len()].copy_from_slice(code);
    let loop_addr = 0xF000u16 + (code.len() - 19) as u16;
    rom[code.len() - 2..code.len()].copy_from_slice(&loop_addr.to_le_bytes());
    rom[0x0FFC..0x0FFE].copy_from_slice(&0xF000u16.to_le_bytes());

    let mut vcs = Atari2600Machine::new();
    vcs.load_rom(&rom).expect("load 2600");
    assert_eq!(vcs.spec().id, PlatformId::Atari2600);
    vcs.set_buttons(
        ButtonMask::EMPTY
            .with(ButtonMask::UP, true)
            .with(ButtonMask::A, true),
    );
    vcs.step_frame().expect("frame 1");
    vcs.step_frame().expect("frame 2");

    let fb = vcs.framebuffer_rgba();
    assert_eq!(fb.len(), 160 * 192 * 4);
    let bg = pixel_at(fb, 160, 0, 100);
    let pf = pixel_at(fb, 160, 36, 100);
    assert_eq!(bg[3], 0xFF);
    assert_ne!(bg, [0, 0, 0, 0xFF], "COLUBK should be non-black");
    assert_ne!(pf, bg, "playfield pixel should differ from COLUBK");
    assert_eq!(vcs.peek_ram(0x00) & (1 << 4), 0, "UP active-low in SWCHA");
    assert_eq!(vcs.peek_ram(0x01) & 0x80, 0, "Fire active-low in INPT4");
    assert_ne!(vcs.peek_ram(0x02), 0x14, "RIOT INTIM should advance");

    let fb_snap = fb.to_vec();
    let audio = vcs.drain_audio_i16();
    assert!(audio.len() > 800);
    assert!(audio.iter().any(|&s| s != 0), "TIA audio must be audible");

    let snap = vcs.snapshot();
    vcs.step_frame().expect("3a");
    let fb_a = vcs.framebuffer_rgba().to_vec();
    let aud_a = vcs.drain_audio_i16();
    vcs.reset();
    vcs.restore(&snap).expect("restore 2600");
    assert_eq!(vcs.framebuffer_rgba(), fb_snap.as_slice());
    vcs.step_frame().expect("3b");
    assert_eq!(vcs.framebuffer_rgba(), fb_a.as_slice());
    assert_eq!(vcs.drain_audio_i16(), aud_a);

    // F8 8 KiB bankswitch.
    let mut f8 = vec![0xEAu8; 8_192];
    f8[0x1500] = 0x5A; // bank 1 signature at $F500
    let f8_code: &[u8] = &[
        0xAD, 0xF9, 0xFF, // switch to bank 1
    ];
    f8[..f8_code.len()].copy_from_slice(f8_code);
    f8[0x1003..0x1009].copy_from_slice(&[0xAD, 0x00, 0xF5, 0x85, 0x83, 0x4C]);
    f8[0x1009..0x100B].copy_from_slice(&0xF008u16.to_le_bytes());
    f8[0x0FFC..0x0FFE].copy_from_slice(&0xF000u16.to_le_bytes());
    vcs.load_rom(&f8).expect("load f8");
    vcs.step_frame().expect("run f8");
    assert_eq!(vcs.peek_ram(0x03), 0x5A);
}

#[test]
fn fds_full_boot_files_ppu_apu_irq_input_and_snapshot() {
    let mut disk = Vec::new();
    // 16-byte fwNES header (1 side).
    disk.extend_from_slice(b"FDS\x1A");
    disk.push(1);
    disk.extend_from_slice(&[0u8; 11]);
    // Block 1: 56-byte disk info.
    let mut b1 = [0u8; 56];
    b1[0] = 0x01;
    b1[1..15].copy_from_slice(b"*NINTENDO-HVC*");
    b1[25] = 0x02; // boot_id = 2
    disk.extend_from_slice(&b1);
    // Block 2: file count = 3.
    disk.push(0x02);
    disk.push(3);

    // File 0: PRG code at $6000.
    let prg_code: &[u8] = &[
        0xA9, 0x40, 0x8D, 0x17, 0x40, // inhibit APU frame IRQ
        0x58, // CLI
        0xA9, 0x3F, 0x8D, 0x06, 0x20, 0xA9, 0x00, 0x8D, 0x06, 0x20, 0xA9, 0x0F, 0x8D, 0x07,
        0x20, // bg = black
        0xA9, 0x2A, 0x8D, 0x07, 0x20, // c1 = green
        0xA9, 0x20, 0x8D, 0x06, 0x20, 0xA9, 0x00, 0x8D, 0x06, 0x20, 0xA9, 0x01, 0x8D, 0x07,
        0x20, // tile 1 at (0,0)
        0xA9, 0x00, 0x8D, 0x05, 0x20, 0x8D, 0x05, 0x20, 0xA9, 0x0A, 0x8D, 0x01,
        0x20, // PPUMASK BG + left8
        // APU pulse 1.
        0xA9, 0x01, 0x8D, 0x15, 0x40, 0xA9, 0xBF, 0x8D, 0x00, 0x40, 0xA9, 0x30, 0x8D, 0x02, 0x40,
        0xA9, 0x08, 0x8D, 0x03, 0x40, // FDS timer IRQ latch = 100, enable one-shot.
        0xA9, 0x64, 0x8D, 0x20, 0x40, 0xA9, 0x00, 0x8D, 0x21, 0x40, 0xA9, 0x02, 0x8D, 0x22, 0x40,
        // Read joypad A -> $20.
        0xA9, 0x01, 0x8D, 0x16, 0x40, 0xA9, 0x00, 0x8D, 0x16, 0x40, 0xAD, 0x16, 0x40, 0x85, 0x20,
        0x4C, 0x56, 0x60,
    ];
    let push_file = |out: &mut Vec<u8>, num: u8, id: u8, addr: u16, kind: u8, data: &[u8]| {
        out.push(0x03);
        out.push(num);
        out.push(id);
        out.extend_from_slice(b"TESTFILE");
        out.extend_from_slice(&addr.to_le_bytes());
        out.extend_from_slice(&(data.len() as u16).to_le_bytes());
        out.push(kind);
        out.push(0x04);
        out.extend_from_slice(data);
    };
    let mut fds_prg = prg_code.to_vec();
    let fds_loop = 0x6000u16 + (fds_prg.len() - 3) as u16;
    let fds_len = fds_prg.len();
    fds_prg[fds_len - 2..fds_len].copy_from_slice(&fds_loop.to_le_bytes());
    push_file(&mut disk, 0, 0, 0x6000, 0, &fds_prg);
    // File 1: IRQ handler at $6100 + vectors at $DFF6..=$DFFF.
    let irq_code: &[u8] = &[0xE6, 0x21, 0xAD, 0x30, 0x40, 0x40];
    push_file(&mut disk, 1, 1, 0x6100, 0, irq_code);
    let mut vecs = [0u8; 10];
    vecs[0..2].copy_from_slice(&0x6105u16.to_le_bytes()); // NMI -> RTI
    vecs[6..8].copy_from_slice(&0x6000u16.to_le_bytes()); // RESET -> $6000
    vecs[8..10].copy_from_slice(&0x6100u16.to_le_bytes()); // IRQ -> $6100
    disk[16 + 57] = 4; // 4 files total
    push_file(&mut disk, 2, 1, 0xDFF6, 0, &vecs);
    // File 3: CHR tile 1 solid plane 0.
    let tile = [0xFFu8; 8];
    push_file(&mut disk, 3, 2, 0x0010, 1, &tile);

    let mut fds = FdsMachine::new();
    fds.load_rom(&disk).expect("load fds");
    fds.set_buttons(ButtonMask::EMPTY.with(ButtonMask::A, true));
    fds.step_frame().expect("fds frame 1");
    fds.step_frame().expect("fds frame 2");
    assert_eq!(fds.peek_wram(0x20), 1);
    assert_eq!(fds.peek_wram(0x21), 1, "FDS timer IRQ must fire once");
    let fb = fds.framebuffer_rgba();
    assert_ne!(pixel_at(fb, 256, 2, 2), pixel_at(fb, 256, 100, 100));
    let audio = fds.drain_audio_i16();
    assert!(audio.iter().any(|&s| s != 0));

    let snap = fds.snapshot();
    fds.step_frame().expect("fds 3a");
    let fb_a = fds.framebuffer_rgba().to_vec();
    fds.reset();
    fds.restore(&snap).expect("fds restore");
    fds.step_frame().expect("fds 3b");
    assert_eq!(fds.framebuffer_rgba(), fb_a.as_slice());
}

#[test]
fn atari7800_full_a78_maria_dli_audio_input_and_snapshot() {
    let mut a78 = vec![0u8; 128 + 16_384];
    a78[0] = 3;
    a78[1..10].copy_from_slice(b"ATARI7800");
    a78[100..128].copy_from_slice(b"ACTUAL CART DATA STARTS HERE");
    let rom = &mut a78[128..];
    rom.fill(0xEA);
    // Sprite graphic at $D000..$D00F: 1 byte wide, 0xFF (color 3 in 160A).
    for page in 0..8usize {
        rom[0x1000 + page * 0x100] = 0xFF;
    }
    // DL at $C200: 4-byte header (lo=$00, pal=0 w=1 -> $1F, hi=$D0, xpos=20), then terminator $00 $00.
    rom[0x0200..0x0206].copy_from_slice(&[0x00, 0x1F, 0xD0, 20, 0x00, 0x00]);
    // DLL at $C300: 30 zones of 8 lines (offset=7), first zone has DLI bit 7 set ($87).
    for z in 0..32usize {
        rom[0x0300 + z * 3] = if z == 0 { 0x87 } else { 0x07 };
        rom[0x0300 + z * 3 + 1] = 0xC2;
        rom[0x0300 + z * 3 + 2] = 0x00;
    }
    // Code at $C000.
    let code: &[u8] = &[
        0x78, 0xD8, 0xA2, 0xFF, 0x9A, 0xA9, 0x84, 0x85, 0x20, // BACKGRND = blue
        0xA9, 0x0E, 0x85, 0x23, // P0C3 = white
        0xA9, 0xC3, 0x85, 0x2C, // DPPH = $C3
        0xA9, 0x00, 0x85, 0x30, // DPPL = $00
        0xA9, 0x40, 0x85, 0x3C, // CTRL = DMA on, 160A mode
        // TIA audio ch0.
        0xA9, 0x04, 0x85, 0x15, 0xA9, 0x04, 0x85, 0x17, 0xA9, 0x0C, 0x85, 0x19,
        // Read SWCHA ($0280) -> $1800, INPT4 ($0C) -> $1801.
        0xAD, 0x80, 0x02, 0x8D, 0x00, 0x18, 0xA5, 0x0C, 0x8D, 0x01, 0x18, 0x4C, 0x00, 0xC0,
    ];
    rom[..code.len()].copy_from_slice(code);
    let a78_loop = 0xC000u16 + (code.len() - 3) as u16;
    rom[code.len() - 2..code.len()].copy_from_slice(&a78_loop.to_le_bytes());
    // NMI at $C100: INC $1802; RTI.
    rom[0x0100..0x0104].copy_from_slice(&[0xEE, 0x02, 0x18, 0x40]);
    rom[0x3FFA..0x3FFC].copy_from_slice(&0xC100u16.to_le_bytes());
    rom[0x3FFC..0x3FFE].copy_from_slice(&0xC000u16.to_le_bytes());

    let mut m = Atari7800Machine::new();
    m.load_rom(&a78).expect("load a78");
    m.set_buttons(
        ButtonMask::EMPTY
            .with(ButtonMask::RIGHT, true)
            .with(ButtonMask::A, true),
    );
    m.step_frame().expect("7800 f1");
    m.step_frame().expect("7800 f2");

    let fb = m.framebuffer_rgba();
    assert_eq!(fb.len(), 320 * 240 * 4);
    assert_ne!(pixel_at(fb, 320, 42, 2), pixel_at(fb, 320, 0, 2));
    assert_eq!(m.peek_ram(0) & (1 << 7), 0, "RIGHT active-low");
    assert_eq!(m.peek_ram(1) & 0x80, 0, "Fire A active-low");
    assert!(m.peek_ram(2) >= 1, "MARIA DLI NMI must fire");
    assert!(m.drain_audio_i16().iter().any(|&s| s != 0));

    let snap = m.snapshot();
    m.step_frame().expect("7800 3a");
    let fb_a = m.framebuffer_rgba().to_vec();
    m.reset();
    m.restore(&snap).expect("7800 restore");
    m.step_frame().expect("7800 3b");
    assert_eq!(m.framebuffer_rgba(), fb_a.as_slice());
}

#[test]
fn mos6502_snapshots_are_atomic_and_reject_out_of_range_fields() {
    use gndli_plat_sdk::PlatformError;

    // Atari 2600: corrupt TIA clock (offset 86..88) and audio accumulators (tail 16 bytes).
    let mut vcs = Atari2600Machine::new();
    vcs.step_frame().expect("vcs f1");
    let vcs_good = vcs.snapshot();
    assert_eq!(vcs_good.len(), 123_146);

    let mut bad_beam = vcs_good.clone();
    bad_beam[86..88].copy_from_slice(&500u16.to_le_bytes());
    assert!(matches!(
        vcs.restore(&bad_beam),
        Err(PlatformError::InvalidSnapshot(_))
    ));
    assert_eq!(
        vcs.snapshot(),
        vcs_good,
        "Atari 2600 restore must be atomic"
    );
    // Must not panic when stepped after failed restore.
    let _c = vcs.step_cycle().expect("step after rejected restore");
    vcs.restore(&vcs_good).expect("re-restore good");

    let mut bad_tick_acc = vcs_good.clone();
    bad_tick_acc[123_130..123_138].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(matches!(
        vcs.restore(&bad_tick_acc),
        Err(PlatformError::InvalidSnapshot(_))
    ));
    assert_eq!(vcs.snapshot(), vcs_good);

    let mut bad_sample_acc = vcs_good.clone();
    bad_sample_acc[123_138..123_146].copy_from_slice(&1_193_182u64.to_le_bytes());
    assert!(matches!(
        vcs.restore(&bad_sample_acc),
        Err(PlatformError::InvalidSnapshot(_))
    ));
    assert_eq!(vcs.snapshot(), vcs_good);

    // NES: corrupt CHR hash mismatch, PPU dot, APU sweep_shift, frame_cycle, sample_acc.
    let mut prg = vec![0xEAu8; 16_384];
    prg[0..3].copy_from_slice(&[0x4C, 0x00, 0x80]);
    prg[0x3FFC..0x3FFE].copy_from_slice(&0x8000u16.to_le_bytes());
    let mut chr = vec![0u8; 8_192];
    chr[0] = 0x12;
    let mut nes = NesMachine::new();
    nes.load_rom(&make_ines(0, &prg, &chr, false))
        .expect("load nes chr");
    nes.step_frame().expect("nes f1");
    let nes_good = nes.snapshot();

    let mut bad_ppu = nes_good.clone();
    bad_ppu[10_321..10_323].copy_from_slice(&999u16.to_le_bytes());
    assert!(matches!(
        nes.restore(&bad_ppu),
        Err(PlatformError::InvalidSnapshot(_))
    ));
    assert_eq!(nes.snapshot(), nes_good, "NES restore must be atomic");
    let _c = nes.step_cycle().expect("nes step after rejected restore");
    nes.restore(&nes_good).expect("nes re-restore");

    let mut bad_shift = nes_good.clone();
    bad_shift[260_475] = 20; // sweep_shift >= 8
    assert!(matches!(
        nes.restore(&bad_shift),
        Err(PlatformError::InvalidSnapshot(_))
    ));
    assert_eq!(nes.snapshot(), nes_good);

    let nlen = nes_good.len();
    let mut bad_fc = nes_good.clone();
    bad_fc[nlen - 12..nlen - 8].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        nes.restore(&bad_fc),
        Err(PlatformError::InvalidSnapshot(_))
    ));
    assert_eq!(nes.snapshot(), nes_good);

    let mut bad_sa = nes_good.clone();
    bad_sa[nlen - 8..nlen].copy_from_slice(&1_789_773u64.to_le_bytes());
    assert!(matches!(
        nes.restore(&bad_sa),
        Err(PlatformError::InvalidSnapshot(_))
    ));
    assert_eq!(nes.snapshot(), nes_good);

    // Different CHR-ROM with identical PRG-ROM must fail snapshot hash check.
    chr[0] = 0x34;
    nes.load_rom(&make_ines(0, &prg, &chr, false))
        .expect("load nes chr2");
    assert!(matches!(
        nes.restore(&nes_good),
        Err(PlatformError::InvalidSnapshot(_))
    ));

    // FDS & Atari 7800: trailing byte leaves state untouched.
    let mut fds = FdsMachine::new();
    fds.step_frame().expect("fds f1");
    let fds_good = fds.snapshot();
    let mut fds_bad = fds_good.clone();
    fds_bad.push(1);
    assert!(matches!(
        fds.restore(&fds_bad),
        Err(PlatformError::InvalidSnapshot(_))
    ));
    assert_eq!(fds.snapshot(), fds_good);

    let mut a78 = Atari7800Machine::new();
    a78.step_frame().expect("a78 f1");
    let a78_good = a78.snapshot();
    let mut a78_bad = a78_good.clone();
    a78_bad.push(1);
    assert!(matches!(
        a78.restore(&a78_bad),
        Err(PlatformError::InvalidSnapshot(_))
    ));
    assert_eq!(a78.snapshot(), a78_good);
}

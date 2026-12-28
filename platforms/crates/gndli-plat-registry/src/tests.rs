// SPDX-License-Identifier: MIT OR Apache-2.0
use alloc::vec;
use gndli_plat_loaders::{gb_header_checksum, gba_header_checksum};
use gndli_plat_sdk::{
    ButtonMask, GdauFrame, GdfbFrame, MAX_GDAU_CHANNELS, PlatformError, PlatformId,
    PlatformMaturity,
};

use crate::{
    RegistryError, all_specs, create_and_load, create_machine, detect_rom, implemented_platforms,
};

#[test]
fn registry_lists_38_specs_and_honest_factory() {
    let specs = all_specs();
    assert_eq!(specs.len(), 38);
    assert_eq!(implemented_platforms().len(), 16);

    let mut full_count = 0usize;
    let mut core_count = 0usize;
    let mut unimpl_count = 0usize;
    for spec in specs {
        match create_machine(spec.id) {
            Ok(mut machine) => {
                assert_ne!(spec.maturity, PlatformMaturity::CatalogOnly);
                if spec.maturity == PlatformMaturity::Full {
                    full_count += 1;
                } else {
                    core_count += 1;
                }
                assert_eq!(machine.spec().id, spec.id);
                let fb_len = (spec.width * spec.height * 4) as usize;
                assert_eq!(machine.framebuffer_rgba().len(), fb_len);
                // Every Full platform must step, encode GDFB, accept buttons, and round-trip snapshot.
                machine.set_buttons(ButtonMask::EMPTY.with(ButtonMask::A, true));
                let _cycles = machine
                    .step_frame()
                    .unwrap_or_else(|e| panic!("{:?} default step_frame: {e:?}", spec.id));
                let enc =
                    GdfbFrame::encode_slice(spec.width, spec.height, machine.framebuffer_rgba())
                        .expect("encode gdfb");
                assert_eq!(
                    GdfbFrame::decode(&enc).expect("decode gdfb").width,
                    spec.width
                );
                let channels = machine.audio_channels();
                assert!((1..=MAX_GDAU_CHANNELS).contains(&channels));
                let pcm = machine.drain_audio_i16();
                assert_eq!(pcm.len() % usize::from(channels), 0);
                if !pcm.is_empty() {
                    let aud_enc = GdauFrame::encode_slice(spec.audio_hz, channels, &pcm)
                        .expect("encode gdau");
                    assert_eq!(
                        GdauFrame::decode(&aud_enc).expect("decode gdau").channels,
                        channels
                    );
                }
                let snap = machine.snapshot();
                machine.reset();
                machine.restore(&snap).expect("snapshot restore");
            }
            Err(PlatformError::NotImplemented(id)) => {
                assert_eq!(id, spec.id);
                assert_eq!(spec.maturity, PlatformMaturity::CatalogOnly);
                unimpl_count += 1;
            }
            Err(other) => panic!("unexpected error for {:?}: {other:?}", spec.id),
        }
    }
    assert_eq!(full_count, 16);
    assert_eq!(core_count, 0);
    assert_eq!(unimpl_count, 22);
    assert_eq!(full_count + core_count + unimpl_count, 38);
}

#[test]
fn detect_and_load_round_trips() {
    // CHIP-8
    let chip8_rom = [0x00, 0xE0, 0x60, 0x2A, 0x12, 0x04];
    let (meta, mut machine) = create_and_load(&chip8_rom).expect("chip8");
    assert_eq!(meta.platform, PlatformId::Chip8);
    assert!(machine.step_frame().expect("step") > 0);

    // NES (iNES NROM)
    let mut nes_rom = vec![0xEAu8; 16 + 16_384];
    nes_rom[0..4].copy_from_slice(b"NES\x1A");
    nes_rom[4] = 1;
    nes_rom[5..16].fill(0);
    nes_rom[16 + 0x3FFC..16 + 0x3FFE].copy_from_slice(&0x8000u16.to_le_bytes());
    let (nes_meta, mut nes) = create_and_load(&nes_rom).expect("nes");
    assert_eq!(nes_meta.platform, PlatformId::Nes);
    assert!(nes.step_frame().expect("nes step") > 29_000);

    // FDS
    let mut fds_rom = vec![0u8; 16 + 58];
    fds_rom[0..4].copy_from_slice(b"FDS\x1A");
    fds_rom[4] = 1;
    fds_rom[16] = 0x01;
    fds_rom[17..31].copy_from_slice(b"*NINTENDO-HVC*");
    fds_rom[16 + 56] = 0x02;
    let (fds_meta, mut fds) = create_and_load(&fds_rom).expect("fds");
    assert_eq!(fds_meta.platform, PlatformId::Fds);
    assert!(fds.step_frame().expect("fds step") > 29_000);

    // Atari 5200 (.car 4 KiB)
    let mut a52_payload = vec![0xEAu8; 4_096];
    a52_payload[0..3].copy_from_slice(&[0x4C, 0x00, 0x40]);
    a52_payload[0x0FFE..0x1000].copy_from_slice(&0x4000u16.to_le_bytes());
    let a52_sum = a52_payload
        .iter()
        .fold(0u32, |acc, &b| acc.wrapping_add(u32::from(b)));
    let mut a52_car = vec![0u8; 16 + a52_payload.len()];
    a52_car[0..4].copy_from_slice(b"CART");
    a52_car[4..8].copy_from_slice(&20u32.to_be_bytes());
    a52_car[8..12].copy_from_slice(&a52_sum.to_be_bytes());
    a52_car[16..].copy_from_slice(&a52_payload);
    let (a52_meta, mut a52_m) = create_and_load(&a52_car).expect("a52");
    assert_eq!(a52_meta.platform, PlatformId::Atari5200);
    assert!(a52_m.step_frame().expect("a52 step") > 29_000);

    // Atari 7800 (.a78)
    let mut a78 = vec![0u8; 128 + 16_384];
    a78[0] = 3;
    a78[1..10].copy_from_slice(b"ATARI7800");
    a78[100..128].copy_from_slice(b"ACTUAL CART DATA STARTS HERE");
    a78[128..].fill(0xEA);
    a78[128 + 0x3FFC..128 + 0x3FFE].copy_from_slice(&0xC000u16.to_le_bytes());
    let (a78_meta, mut a78_m) = create_and_load(&a78).expect("a78");
    assert_eq!(a78_meta.platform, PlatformId::Atari7800);
    assert!(a78_m.step_frame().expect("a78 step") > 29_000);

    // Game Boy (DMG)
    let mut gb_rom = vec![0u8; 0x8000];
    gb_rom[0x0100] = 0x76; // HALT
    gb_rom[0x0104] = 0xCE;
    gb_rom[0x0134..0x0138].copy_from_slice(b"TEST");
    gb_rom[0x014D] = gb_header_checksum(&gb_rom[0x0134..=0x014C]);
    let (gb_meta, mut gb) = create_and_load(&gb_rom).expect("gb");
    assert_eq!(gb_meta.platform, PlatformId::GameBoy);
    assert_eq!(gb.step_frame().expect("step"), 70_224);

    // Game Boy Color (CGB)
    let mut gbc_rom = vec![0u8; 0x8000];
    gbc_rom[0x0100] = 0x76; // HALT
    gbc_rom[0x0104] = 0xCE;
    gbc_rom[0x0134..0x0138].copy_from_slice(b"CGBT");
    gbc_rom[0x0143] = 0xC0;
    gbc_rom[0x014D] = gb_header_checksum(&gbc_rom[0x0134..=0x014C]);
    let (gbc_meta, mut gbc) = create_and_load(&gbc_rom).expect("gbc");
    assert_eq!(gbc_meta.platform, PlatformId::GameBoyColor);
    assert_eq!(gbc.step_frame().expect("gbc step"), 70_224);

    // SMS & Game Gear (TMR SEGA)
    let mut sms_rom = vec![0u8; 0x8000];
    sms_rom[0] = 0x76; // Z80 HALT
    sms_rom[0x7FF0..0x7FF8].copy_from_slice(b"TMR SEGA");
    sms_rom[0x7FFF] = 0x4C; // SMS Export, 32 KiB
    let (sms_meta, mut sms) = create_and_load(&sms_rom).expect("sms");
    assert_eq!(sms_meta.platform, PlatformId::Sms);
    assert!(sms.step_frame().expect("sms step") > 0);

    let mut gg_rom = sms_rom.clone();
    gg_rom[0x7FFF] = 0x6C; // GG Export, 32 KiB
    let (gg_meta, mut gg) = create_and_load(&gg_rom).expect("gg");
    assert_eq!(gg_meta.platform, PlatformId::GameGear);
    assert!(gg.step_frame().expect("gg step") > 0);

    // ColecoVision
    let mut coleco_rom = vec![0u8; 0x2000];
    coleco_rom[0..2].copy_from_slice(&[0x55, 0xAA]);
    coleco_rom[10..12].copy_from_slice(&0x8020u16.to_le_bytes());
    coleco_rom[0x20] = 0x76; // HALT
    coleco_rom[0x21] = 0xC9; // RET
    let (cv_meta, mut cv) = create_and_load(&coleco_rom).expect("coleco");
    assert_eq!(cv_meta.platform, PlatformId::ColecoVision);
    assert!(cv.step_frame().expect("cv step") > 0);

    // MSX1
    let mut msx_rom = vec![0u8; 0x4000];
    msx_rom[0..2].copy_from_slice(b"AB");
    msx_rom[2..4].copy_from_slice(&0x4010u16.to_le_bytes());
    msx_rom[0x10] = 0x76; // HALT
    let (msx_meta, mut msx) = create_and_load(&msx_rom).expect("msx1");
    assert_eq!(msx_meta.platform, PlatformId::Msx1);
    assert!(msx.step_frame().expect("msx step") > 0);

    // MSX2 (explicit instantiation using MSX AB ROM)
    let mut msx2 = create_machine(PlatformId::Msx2).expect("msx2");
    msx2.load_rom(&msx_rom).expect("msx2 load");
    assert!(msx2.step_frame().expect("msx2 step") > 0);

    // GBA
    let mut gba_rom = vec![0u8; 0x200];
    gba_rom[0..4].copy_from_slice(&0xEA00_002Eu32.to_le_bytes()); // B 0x080000C0
    gba_rom[4] = 0x24; // non-empty logo region
    gba_rom[0xA0..0xA4].copy_from_slice(b"TEST");
    gba_rom[0xB2] = 0x96;
    gba_rom[0xBD] = gba_header_checksum(&gba_rom[0xA0..=0xBC]);
    gba_rom[0xC0..0xC4].copy_from_slice(&0xEAFF_FFFEu32.to_le_bytes()); // B .
    let (gba_meta, mut gba) = create_and_load(&gba_rom).expect("gba");
    assert_eq!(gba_meta.platform, PlatformId::Gba);
    assert!(gba.step_frame().expect("gba step") >= 280_896);

    // CatalogOnly ROM (e.g. N64) detects cleanly but create_and_load honestly returns NotImplemented.
    let mut n64 = vec![0u8; 0x40];
    n64[0..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
    assert_eq!(detect_rom(&n64).expect("detect").platform, PlatformId::N64);
    assert!(matches!(
        create_and_load(&n64),
        Err(RegistryError::Platform(PlatformError::NotImplemented(
            PlatformId::N64
        )))
    ));
}

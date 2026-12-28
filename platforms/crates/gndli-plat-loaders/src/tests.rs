// SPDX-License-Identifier: MIT OR Apache-2.0
use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_sdk::PlatformId;

use crate::{
    DetectionConfidence, LoaderError, N64Endian, RomDetail, SnesMapping, crc16_modbus, detect_rom,
    gb_header_checksum, gba_header_checksum, normalize_n64_to_z64, parse_atari7800, parse_coleco,
    parse_fds, parse_gb, parse_gba, parse_genesis, parse_ines, parse_lynx, parse_msx, parse_n64,
    parse_nds, parse_sms_gg, parse_snes,
};

#[test]
fn ines_and_nes2_parsing() {
    let mut ines = vec![0u8; 16 + 16384];
    ines[0..4].copy_from_slice(b"NES\x1A");
    ines[4] = 1;
    ines[5] = 0;
    ines[6] = 0x13; // mapper lo 1, battery + vertical mirroring
    ines[7] = 0x20; // mapper hi 2 -> 0x21
    let meta = detect_rom(&ines).expect("ines");
    assert_eq!(meta.platform, PlatformId::Nes);
    assert_eq!(meta.format_name, "iNES");
    match meta.detail {
        RomDetail::Ines(info) => {
            assert!(!info.is_nes2);
            assert_eq!(info.mapper, 0x21);
            assert_eq!(info.prg_rom_bytes, 16384);
            assert!(info.has_battery && info.vertical_mirroring);
        }
        other => panic!("unexpected detail: {other:?}"),
    }

    let mut nes2 = vec![0u8; 16];
    nes2[0..4].copy_from_slice(b"NES\x1A");
    nes2[4] = 0x02;
    nes2[5] = 0x01;
    nes2[6] = 0x44; // mapper 0x4, trainer
    nes2[7] = 0x08; // NES 2.0 marker
    nes2[8] = 0x31; // submapper 3, mapper[11:8] = 1 -> 0x104
    let meta2 = parse_ines(&nes2).expect("nes2");
    assert_eq!(meta2.format_name, "NES 2.0");
    match meta2.detail {
        RomDetail::Ines(info) => {
            assert!(info.is_nes2);
            assert_eq!(info.mapper, 0x104);
            assert_eq!(info.submapper, 3);
            assert!(info.has_trainer);
        }
        other => panic!("unexpected detail: {other:?}"),
    }
    assert!(matches!(
        parse_ines(&nes2[..10]),
        Err(LoaderError::Truncated { .. })
    ));
}

#[test]
fn gb_and_gbc_checksum_and_mbc() {
    let mut rom = vec![0u8; 0x8000];
    rom[0x0104] = 0xCE;
    rom[0x0134..0x0139].copy_from_slice(b"HELLO");
    rom[0x0143] = 0x00;
    rom[0x0147] = 0x01; // MBC1
    rom[0x0148] = 0x00; // 32 KiB
    rom[0x0149] = 0x02; // 8 KiB RAM
    rom[0x014D] = gb_header_checksum(&rom[0x0134..=0x014C]);
    let meta = detect_rom(&rom).expect("gb");
    assert_eq!(meta.platform, PlatformId::GameBoy);
    assert_eq!(meta.title.as_deref(), Some("HELLO"));
    assert_eq!(meta.checksum_valid, Some(true));
    match meta.detail {
        RomDetail::Gb(info) => {
            assert_eq!(info.mbc_name, "MBC1");
            assert_eq!(info.declared_rom_bytes, Some(32 * 1024));
            assert_eq!(info.declared_ram_bytes, Some(8 * 1024));
            assert!(info.logo_non_empty);
        }
        other => panic!("unexpected: {other:?}"),
    }

    rom[0x0143] = 0xC0;
    rom[0x0147] = 0x1B; // MBC5+RAM+BATTERY
    rom[0x014D] = gb_header_checksum(&rom[0x0134..=0x014C]);
    assert_eq!(
        detect_rom(&rom).expect("gbc").platform,
        PlatformId::GameBoyColor
    );

    rom[0x014D] ^= 0xFF;
    assert!(parse_gb(&rom).is_err());
    assert!(matches!(
        parse_gb(&rom[..0x100]),
        Err(LoaderError::Truncated { .. })
    ));
}

#[test]
fn gba_and_nds_headers() {
    let mut gba = vec![0u8; 0x200];
    gba[0..4].copy_from_slice(&0xEA00_002Eu32.to_le_bytes());
    gba[0x04] = 0x24;
    gba[0xA0..0xA5].copy_from_slice(b"DEMO1");
    gba[0xAC..0xB0].copy_from_slice(b"ADME");
    gba[0xB0..0xB2].copy_from_slice(b"01");
    gba[0xB2] = 0x96;
    gba[0xBC] = 2;
    gba[0xBD] = gba_header_checksum(&gba[0xA0..=0xBC]);
    let meta = detect_rom(&gba).expect("gba");
    assert_eq!(meta.platform, PlatformId::Gba);
    assert_eq!(meta.title.as_deref(), Some("DEMO1"));
    match meta.detail {
        RomDetail::Gba(info) => {
            assert!(info.arm_branch_entry);
            assert!(info.logo_non_empty);
            assert_eq!(info.game_code, "ADME");
            assert_eq!(info.version, 2);
        }
        other => panic!("unexpected: {other:?}"),
    }
    assert!(parse_gba(&gba[..0x80]).is_err());

    let mut nds = vec![0u8; 0x200];
    nds[0x00..0x07].copy_from_slice(b"NDSDEMO");
    nds[0x0C..0x10].copy_from_slice(b"ANDE");
    nds[0x10..0x12].copy_from_slice(b"01");
    nds[0x12] = 0x00;
    nds[0x20..0x24].copy_from_slice(&0x4000u32.to_le_bytes());
    nds[0xC0] = 0x5A;
    let logo_crc = crc16_modbus(&nds[0x0C0..0x15C]);
    nds[0x15C..0x15E].copy_from_slice(&logo_crc.to_le_bytes());
    let hdr_crc = crc16_modbus(&nds[0x000..0x15E]);
    nds[0x15E..0x160].copy_from_slice(&hdr_crc.to_le_bytes());
    let nds_meta = detect_rom(&nds).expect("nds");
    assert_eq!(nds_meta.platform, PlatformId::Nds);
    match nds_meta.detail {
        RomDetail::Nds(info) => {
            assert!(info.logo_crc_valid);
            assert_eq!(info.arm9_rom_offset, 0x4000);
        }
        other => panic!("unexpected: {other:?}"),
    }
    assert!(parse_nds(&nds[..0x100]).is_err());
}

#[test]
fn snes_lorom_and_hirom_with_copier_header() {
    let mut lorom = vec![0u8; 0x8000 + 512];
    let h = 512 + 0x7FC0;
    lorom[h..h + 21].copy_from_slice(b"CLEAN ROOM LOROM TEST");
    lorom[h + 0x15] = 0x20;
    lorom[h + 0x17] = 0x09;
    lorom[h + 0x18] = 0x03;
    lorom[h + 0x1A] = 0x33;
    lorom[h + 0x1C..h + 0x1E].copy_from_slice(&0xEDCBu16.to_le_bytes());
    lorom[h + 0x1E..h + 0x20].copy_from_slice(&0x1234u16.to_le_bytes());
    lorom[h + 0x3C..h + 0x3E].copy_from_slice(&0x8000u16.to_le_bytes());
    let meta = detect_rom(&lorom).expect("lorom");
    assert_eq!(meta.platform, PlatformId::Snes);
    assert_eq!(meta.confidence, DetectionConfidence::Heuristic);
    match meta.detail {
        RomDetail::Snes(info) => {
            assert_eq!(info.mapping, SnesMapping::LoRom);
            assert!(info.has_copier_header);
        }
        other => panic!("unexpected: {other:?}"),
    }

    let mut hirom = vec![0u8; 0x10000];
    let hh = 0xFFC0;
    hirom[hh..hh + 21].copy_from_slice(b"CLEAN ROOM HIROM TEST");
    hirom[hh + 0x15] = 0x21;
    hirom[hh + 0x1C..hh + 0x1E].copy_from_slice(&0xAAAAu16.to_le_bytes());
    hirom[hh + 0x1E..hh + 0x20].copy_from_slice(&0x5555u16.to_le_bytes());
    hirom[hh + 0x3C..hh + 0x3E].copy_from_slice(&0xC000u16.to_le_bytes());
    match parse_snes(&hirom).expect("hirom").detail {
        RomDetail::Snes(info) => assert_eq!(info.mapping, SnesMapping::HiRom),
        other => panic!("unexpected: {other:?}"),
    }

    let zeros = vec![0u8; 0x8000];
    assert!(parse_snes(&zeros).is_err());
    assert!(parse_snes(&zeros[..0x100]).is_err());
}

#[test]
fn n64_endian_detection_and_swap() {
    let mut z64 = vec![0u8; 0x40];
    z64[0..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
    z64[0x20..0x24].copy_from_slice(b"TEST");
    z64[0x3B..0x3F].copy_from_slice(b"NTSE");

    let mut v64 = z64.clone();
    for pair in v64.as_chunks_mut::<2>().0 {
        pair.swap(0, 1);
    }
    let mut n64 = z64.clone();
    for word in n64.as_chunks_mut::<4>().0 {
        word.reverse();
    }

    for (buf, expected_endian) in [
        (&z64, N64Endian::Z64Big),
        (&v64, N64Endian::V64ByteSwapped),
        (&n64, N64Endian::N64Little),
    ] {
        let meta = detect_rom(buf).expect("n64");
        assert_eq!(meta.platform, PlatformId::N64);
        assert_eq!(meta.title.as_deref(), Some("TEST"));
        match meta.detail {
            RomDetail::N64(info) => assert_eq!(info.endian, expected_endian),
            other => panic!("unexpected: {other:?}"),
        }
        assert_eq!(normalize_n64_to_z64(buf).expect("swap"), z64);
    }

    let mut unaligned = n64;
    unaligned.push(0);
    assert!(normalize_n64_to_z64(&unaligned).is_err());
    assert!(parse_n64(&z64[..16]).is_err());
}

#[test]
fn sega_atari_coleco_msx_fds_and_chip8() {
    let mut genesis = vec![0u8; 0x200];
    genesis[0x100..0x10C].copy_from_slice(b"SEGA GENESIS");
    genesis[0x150..0x155].copy_from_slice(b"BLAST");
    assert_eq!(
        detect_rom(&genesis).expect("gen").platform,
        PlatformId::Genesis
    );
    assert!(parse_genesis(&genesis[..0x100]).is_err());

    let mut sms = vec![0u8; 0x8000];
    sms[0x7FF0..0x7FF8].copy_from_slice(b"TMR SEGA");
    sms[0x7FFF] = 0x4C; // SMS Export
    assert_eq!(detect_rom(&sms).expect("sms").platform, PlatformId::Sms);
    sms[0x7FFF] = 0x6C; // GG Export
    assert_eq!(detect_rom(&sms).expect("gg").platform, PlatformId::GameGear);
    assert!(parse_sms_gg(&sms[..0x100]).is_err());

    let mut a78 = vec![0u8; 128];
    a78[0] = 3;
    a78[1..10].copy_from_slice(b"ATARI7800");
    a78[17..22].copy_from_slice(b"DEMO7");
    a78[100..128].copy_from_slice(b"ACTUAL CART DATA STARTS HERE");
    let a78_meta = detect_rom(&a78).expect("a78");
    assert_eq!(a78_meta.platform, PlatformId::Atari7800);
    match a78_meta.detail {
        RomDetail::Atari7800(info) => assert!(info.footer_valid),
        other => panic!("unexpected: {other:?}"),
    }
    assert!(parse_atari7800(&a78[..64]).is_err());

    let mut lynx = vec![0u8; 64];
    lynx[0..4].copy_from_slice(b"LYNX");
    lynx[4..6].copy_from_slice(&256u16.to_le_bytes());
    lynx[8..10].copy_from_slice(&1u16.to_le_bytes());
    lynx[10..14].copy_from_slice(b"CART");
    assert_eq!(
        detect_rom(&lynx).expect("lynx").platform,
        PlatformId::AtariLynx
    );
    assert!(parse_lynx(&lynx[..32]).is_err());

    let mut coleco = vec![0u8; 0x40];
    coleco[0] = 0xAA;
    coleco[1] = 0x55;
    coleco[10..12].copy_from_slice(&0x8000u16.to_le_bytes());
    coleco[0x24..0x33].copy_from_slice(b"DEMO/GONDELI/26");
    assert_eq!(
        detect_rom(&coleco).expect("coleco").platform,
        PlatformId::ColecoVision
    );
    assert!(parse_coleco(&coleco[..8]).is_err());

    let mut msx = vec![0u8; 0x20];
    msx[0..2].copy_from_slice(b"AB");
    msx[2..4].copy_from_slice(&0x4010u16.to_le_bytes());
    assert_eq!(detect_rom(&msx).expect("msx").platform, PlatformId::Msx1);
    assert!(parse_msx(&msx[..8]).is_err());

    let mut fds = vec![0u8; 16];
    fds[0..4].copy_from_slice(b"FDS\x1A");
    fds[4] = 2;
    assert_eq!(detect_rom(&fds).expect("fds").platform, PlatformId::Fds);
    assert!(parse_fds(&fds[..8]).is_err());

    let c8 = vec![0x00, 0xE0, 0x60, 0x05, 0x12, 0x00];
    let c8_meta = detect_rom(&c8).expect("chip8");
    assert_eq!(c8_meta.platform, PlatformId::Chip8);
    assert_eq!(c8_meta.confidence, DetectionConfidence::Fallback);

    let sc8 = vec![0x00, 0xFF, 0x00, 0xE0, 0x00, 0xFD];
    assert_eq!(
        detect_rom(&sc8).expect("schip").platform,
        PlatformId::SuperChip
    );
}

#[test]
fn negative_and_unknown_inputs() {
    assert_eq!(detect_rom(&[]), Err(LoaderError::EmptyRom));
    assert_eq!(detect_rom(&[0x42]), Err(LoaderError::UnknownFormat));
    let unknown: Vec<u8> = vec![0x5A; 0x4000];
    assert_eq!(detect_rom(&unknown), Err(LoaderError::UnknownFormat));
}

// SPDX-License-Identifier: MIT OR Apache-2.0
use alloc::vec;
use gndli_plat_loaders::gba_header_checksum;
use gndli_plat_sdk::{PlatformError, PlatformMachine};

use crate::GbaMachine;
use crate::apu::Apu;
use crate::io::Io;
use crate::state::{StateReader, StateWriter};

fn make_gba_rom() -> alloc::vec::Vec<u8> {
    let mut rom = vec![0u8; 0x200];
    rom[0..4].copy_from_slice(&0xEA00_002Eu32.to_le_bytes()); // B 0x0800_00C0
    rom[4] = 0x24;
    rom[0xA0..0xA4].copy_from_slice(b"SNAP");
    rom[0xB2] = 0x96;
    rom[0xBD] = gba_header_checksum(&rom[0xA0..=0xBC]);
    rom[0xC0..0xC4].copy_from_slice(&0xEAFF_FFFEu32.to_le_bytes()); // B .
    rom
}

#[test]
fn io_snapshot_rejects_oversized_dma_internal_count() {
    let io = Io::new();
    let mut w = StateWriter::with_capacity(256);
    io.write_state(&mut w);
    let base = w.into_vec();
    // Each DMA channel is 25 bytes (sad:4, dad:4, cnt_l:2, cnt_h:2, isad:4, idad:4, icnt:4, pend:1).
    let mut bad_ch0 = base.clone();
    bad_ch0[20..24].copy_from_slice(&0x4001u32.to_le_bytes());
    let mut target = Io::new();
    assert!(matches!(
        target.read_state(&mut StateReader::new(&bad_ch0)),
        Err(PlatformError::InvalidSnapshot(_))
    ));

    let mut bad_ch3 = base.clone();
    let ch3_icnt = 3 * 25 + 20;
    bad_ch3[ch3_icnt..ch3_icnt + 4].copy_from_slice(&0x1_0001u32.to_le_bytes());
    assert!(matches!(
        target.read_state(&mut StateReader::new(&bad_ch3)),
        Err(PlatformError::InvalidSnapshot(_))
    ));

    // Exact hardware maximums remain accepted.
    let mut ok_ch3 = base;
    ok_ch3[20..24].copy_from_slice(&0x4000u32.to_le_bytes());
    ok_ch3[ch3_icnt..ch3_icnt + 4].copy_from_slice(&0x1_0000u32.to_le_bytes());
    assert!(target.read_state(&mut StateReader::new(&ok_ch3)).is_ok());
}

#[test]
fn apu_snapshot_rejects_invalid_timers_and_accumulators() {
    let apu = Apu::new();
    let mut w = StateWriter::with_capacity(512);
    apu.write_state(&mut w);
    let base = w.into_vec();
    let mut target = Apu::new();

    // Pulse 1 is 26 bytes; timer is the final u32 (offset 22..26).
    let mut bad_p1 = base.clone();
    bad_p1[22..26].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        target.read_state(&mut StateReader::new(&bad_p1)),
        Err(PlatformError::InvalidSnapshot(_))
    ));

    // Pulse 2 starts at offset 26; timer at 48..52.
    let mut bad_p2 = base.clone();
    bad_p2[48..52].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        target.read_state(&mut StateReader::new(&bad_p2)),
        Err(PlatformError::InvalidSnapshot(_))
    ));

    // Wave starts at 52; fields before timer are 12 bytes -> timer at 64..68.
    let mut bad_wave = base.clone();
    bad_wave[64..68].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        target.read_state(&mut StateReader::new(&bad_wave)),
        Err(PlatformError::InvalidSnapshot(_))
    ));

    // Tail layout (0 buffered samples): sample_accum(4), frame_seq_div(1), frame_seq_step(1), count(4).
    let end = base.len();
    let mut bad_noise = base.clone();
    let noise_timer_off = end - 10 - 143 - 4;
    bad_noise[noise_timer_off..noise_timer_off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        target.read_state(&mut StateReader::new(&bad_noise)),
        Err(PlatformError::InvalidSnapshot(_))
    ));

    let mut bad_accum = base.clone();
    bad_accum[end - 10..end - 6].copy_from_slice(&512u32.to_le_bytes());
    assert!(matches!(
        target.read_state(&mut StateReader::new(&bad_accum)),
        Err(PlatformError::InvalidSnapshot(_))
    ));

    let mut bad_div = base;
    bad_div[end - 6] = 64;
    assert!(matches!(
        target.read_state(&mut StateReader::new(&bad_div)),
        Err(PlatformError::InvalidSnapshot(_))
    ));
}

#[test]
fn gba_restore_is_atomic_on_corrupted_snapshot() {
    let mut gba = GbaMachine::new();
    gba.load_rom(&make_gba_rom()).expect("load gba");
    gba.step_frame().expect("frame 1");
    let _drained = gba.drain_audio_i16();
    let good = gba.snapshot();

    let mut trailing = good.clone();
    trailing.push(0xFF);
    assert!(matches!(
        gba.restore(&trailing),
        Err(PlatformError::InvalidSnapshot(_))
    ));
    assert_eq!(gba.snapshot(), good);
}

#[test]
fn apu_snapshot_round_trips_after_non_triggering_pitch_raise() {
    let mut apu = Apu::new();
    apu.write_io16(0x084, 0x0080); // SOUNDCNT_X master enable
    // Trigger CH1/CH2/CH3 at lowest frequency (freq=0) and CH4 at longest period (shift=15, div=7).
    apu.write_io16(0x062, 0xF000);
    apu.write_io16(0x064, 0x8000);
    apu.write_io16(0x068, 0xF000);
    apu.write_io16(0x06C, 0x8000);
    apu.write_io16(0x070, 0x0080);
    apu.write_io16(0x072, 0x2000);
    apu.write_io16(0x074, 0x8000);
    apu.write_io16(0x078, 0xF000);
    apu.write_io16(0x07C, 0x80F7);
    // Advance so timers accumulate past the minimum period (e.g., 512 > 16).
    apu.step(512 * 4);
    // Raise pitch to max (shrinking period_cycles) WITHOUT setting trigger bit 15.
    apu.write_io16(0x064, 0x07FF);
    apu.write_io16(0x06C, 0x07FF);
    apu.write_io16(0x074, 0x07FF);
    apu.write_io16(0x07C, 0x0000);

    let mut w = StateWriter::with_capacity(1024);
    apu.write_state(&mut w);
    let raw = w.into_vec();

    let mut restored = Apu::new();
    let mut r = StateReader::new(&raw);
    restored
        .read_state(&mut r)
        .expect("valid APU snapshot after pitch raise must restore");
    r.finish().expect("no trailing bytes");
    restored.step(512);
}

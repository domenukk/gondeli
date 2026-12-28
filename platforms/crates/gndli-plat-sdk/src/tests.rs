// SPDX-License-Identifier: MIT OR Apache-2.0
use alloc::collections::BTreeSet;
use alloc::vec;
use alloc::vec::Vec;

use crate::{
    ALL_SPECS, ButtonMask, CycleTable, GDAU_MAGIC, GDFB_MAGIC, GDIN_MAGIC, GdauFrame, GdfbFrame,
    GdinFrame, MAX_GDAU_CHANNELS, MAX_GDAU_RATE, MAX_GDAU_SAMPLES, MAX_GDFB_DIM, PlatformId,
    PlatformMaturity,
};

#[test]
fn catalog_has_exact_38_unique_entries() {
    assert_eq!(PlatformId::COUNT, 38);
    assert_eq!(PlatformId::ALL.len(), 38);
    assert_eq!(ALL_SPECS.len(), 38);
    let mut ids = BTreeSet::new();
    let mut slugs = BTreeSet::new();
    for (idx, &id) in PlatformId::ALL.iter().enumerate() {
        assert_eq!(id as usize, idx);
        assert!(ids.insert(id));
        assert!(slugs.insert(id.slug()));
        assert_eq!(PlatformId::from_slug(id.slug()), Some(id));
        assert_eq!(ALL_SPECS[idx].id, id);
        let spec = id.spec();
        assert_eq!(spec.id, id);
        assert!(spec.clock_hz > 0);
        assert!(spec.width > 0 && spec.height > 0);
        assert!(spec.fps_num > 0 && spec.fps_den > 0);
        assert!(spec.audio_hz > 0);
        assert!((1..=MAX_GDAU_CHANNELS).contains(&spec.audio_channels));
        assert!(spec.cycles_per_frame() > 0);
    }
    assert_eq!(PlatformId::from_slug("NES"), Some(PlatformId::Nes));
    assert_eq!(PlatformId::from_slug("unknown-console"), None);
}

#[test]
fn catalog_maturity_counts_are_honest() {
    let full = ALL_SPECS
        .iter()
        .filter(|s| s.maturity == PlatformMaturity::Full)
        .count();
    let core_only = ALL_SPECS
        .iter()
        .filter(|s| s.maturity == PlatformMaturity::CoreOnly)
        .count();
    let catalog_only = ALL_SPECS
        .iter()
        .filter(|s| s.maturity == PlatformMaturity::CatalogOnly)
        .count();
    assert_eq!(full, 16);
    assert_eq!(core_only, 0);
    assert_eq!(catalog_only, 22);
    assert_eq!(
        PlatformId::Atari5200.spec().maturity,
        PlatformMaturity::Full
    );
    assert_eq!(PlatformId::Msx2.spec().maturity, PlatformMaturity::Full);
    assert_eq!(PlatformId::GameBoy.spec().cycles_per_frame(), 70_224);
}

#[test]
fn button_mask_operations() {
    let mask = ButtonMask::EMPTY
        .with(ButtonMask::A, true)
        .with(ButtonMask::START, true);
    assert!(mask.contains(ButtonMask::A));
    assert!(mask.contains(ButtonMask::START));
    assert!(!mask.contains(ButtonMask::B));
    assert_eq!(mask.with(ButtonMask::A, false).bits(), ButtonMask::START);
    let pad = ButtonMask::from_hex_keypad_u16(1 << 0xA);
    assert!(pad.hex_key(0xA));
    assert!(!pad.hex_key(0x5));
}

#[test]
fn cycle_table_detects_flat_vs_varied() {
    let flat = CycleTable::new([3; 256], [0; 256]);
    assert!(!flat.is_non_flat());
    assert_eq!(flat.implemented_count(), 256);

    let mut base = [0u8; 256];
    let mut extra = [0u8; 256];
    base[0x00] = 2;
    base[0x01] = 4;
    extra[0x01] = 1;
    let table = CycleTable::new(base, extra);
    assert!(table.is_non_flat());
    assert_eq!(table.implemented_count(), 2);
    assert_eq!(table.cycles(0x01, false), 4);
    assert_eq!(table.cycles(0x01, true), 5);
}

#[test]
fn gdfb_round_trip_and_bounds() {
    let rgba = vec![0xAA; 2 * 3 * 4];
    let frame = GdfbFrame::new(2, 3, rgba.clone()).expect("valid frame");
    let enc = frame.encode().expect("encode");
    assert_eq!(&enc[0..4], &GDFB_MAGIC);
    let dec = GdfbFrame::decode(&enc).expect("decode");
    assert_eq!(dec, frame);
    assert_eq!(dec.rgba, rgba);

    assert!(GdfbFrame::decode(&[]).is_err());
    assert!(GdfbFrame::decode(b"XXXX\x01\0\0\0\x01\0\0\0\0\0\0\0").is_err());
    assert!(GdfbFrame::new(0, 1, Vec::new()).is_err());
    assert!(GdfbFrame::new(MAX_GDFB_DIM + 1, 1, Vec::new()).is_err());
    assert!(GdfbFrame::new(4096, 4096, Vec::new()).is_err());
    assert!(GdfbFrame::decode(&enc[..enc.len() - 1]).is_err());
}

#[test]
fn gdau_round_trip_and_bounds() {
    let pcm = vec![-32768, 0, 1234, 32767];
    let frame = GdauFrame::new(48_000, 2, pcm).expect("valid audio");
    let enc = frame.encode().expect("encode");
    assert_eq!(&enc[0..4], &GDAU_MAGIC);
    let dec = GdauFrame::decode(&enc).expect("decode");
    assert_eq!(dec, frame);

    assert!(GdauFrame::decode(&[]).is_err());
    let mut bad_res = enc.clone();
    bad_res[10] = 1;
    assert!(GdauFrame::decode(&bad_res).is_err());
    assert!(GdauFrame::decode(&enc[..enc.len() - 1]).is_err());
    assert!(GdauFrame::new(0, 1, Vec::new()).is_err());
    assert!(GdauFrame::new(MAX_GDAU_RATE + 1, 1, Vec::new()).is_err());
    assert!(GdauFrame::new(48_000, 0, Vec::new()).is_err());
    assert!(GdauFrame::new(48_000, MAX_GDAU_CHANNELS + 1, Vec::new()).is_err());
    assert!(GdauFrame::new(48_000, 2, vec![1, 2, 3]).is_err());
    assert!(GdauFrame::encode_slice(48_000, 1, &vec![0i16; MAX_GDAU_SAMPLES + 1]).is_err());

    let mask = ButtonMask::EMPTY
        .with(ButtonMask::SELECT, true)
        .with(ButtonMask::START, true);
    assert_eq!(ButtonMask::SELECT, 1 << 6);
    assert_eq!(ButtonMask::START, 1 << 7);
    let gdin = GdinFrame::new(mask).encode();
    assert_eq!(&gdin[0..4], &GDIN_MAGIC);
    assert_eq!(GdinFrame::decode(&gdin).expect("gdin").buttons, mask);
    let mut bad_gdin = gdin;
    bad_gdin[11] = 1;
    assert!(GdinFrame::decode(&bad_gdin).is_err());
    assert!(GdinFrame::decode(&gdin[..8]).is_err());
}

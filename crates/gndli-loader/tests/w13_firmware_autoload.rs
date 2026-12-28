// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-13 regression tests for `A2.1` firmware container auto-loading through `load_bytes` /
//! `load_into`, `B2` consolidated IHEX/SREC/UF2 parser parity, and `B10` direct re-exports.

#![forbid(unsafe_code)]

use std::fmt::Write as _;

use gndli_core::{Address, ArchId, DEFAULT_RAM_SPACE, Endianness};
use gndli_loader::{
    BinaryFormat, FirmwareContainerKind, FwsgSegmentSpec, LoadOptions, LoaderError,
    UF2_FLAG_FAMILY_ID_PRESENT, UF2_FLAG_FILE_CONTAINER, UF2_FLAG_NOT_MAIN_FLASH, decode_uf2,
    detect_firmware_container, encode_fwsg_v1, inspect_firmware_container, load_bytes,
    parse_ihex_with_data, parse_intel_hex, parse_motorola_srec, parse_srec_with_data,
};

fn make_ihex_line(rec_type: u8, addr: u16, data: &[u8]) -> String {
    let mut raw = Vec::with_capacity(data.len() + 4);
    raw.push(data.len() as u8);
    raw.push((addr >> 8) as u8);
    raw.push(addr as u8);
    raw.push(rec_type);
    raw.extend_from_slice(data);
    let sum = raw.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    raw.push(sum.wrapping_neg());
    let mut out = String::from(":");
    for b in raw {
        let _w = write!(&mut out, "{b:02X}");
    }
    out
}

fn make_srec_line(kind: char, addr: &[u8], data: &[u8]) -> String {
    let count = (addr.len() + data.len() + 1) as u8;
    let mut raw = Vec::with_capacity(addr.len() + data.len() + 1);
    raw.push(count);
    raw.extend_from_slice(addr);
    raw.extend_from_slice(data);
    let sum = raw.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    raw.push(!sum);
    let mut out = format!("S{kind}");
    for b in raw {
        let _w = write!(&mut out, "{b:02X}");
    }
    out
}

fn make_uf2_block(
    flags: u32,
    target_addr: u32,
    block_no: u32,
    num_blocks: u32,
    family_or_size: u32,
    payload: &[u8],
) -> Vec<u8> {
    let mut blk = vec![0u8; 512];
    blk[0..4].copy_from_slice(&0x0a32_4655u32.to_le_bytes());
    blk[4..8].copy_from_slice(&0x9e5d_5157u32.to_le_bytes());
    blk[8..12].copy_from_slice(&flags.to_le_bytes());
    blk[12..16].copy_from_slice(&target_addr.to_le_bytes());
    blk[16..20].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    blk[20..24].copy_from_slice(&block_no.to_le_bytes());
    blk[24..28].copy_from_slice(&num_blocks.to_le_bytes());
    blk[28..32].copy_from_slice(&family_or_size.to_le_bytes());
    blk[32..32 + payload.len()].copy_from_slice(payload);
    blk[508..512].copy_from_slice(&0x0ab1_6f30u32.to_le_bytes());
    blk
}

#[test]
fn load_bytes_autoloads_ihex_srec_uf2_and_fwsg() {
    // 1. Intel HEX via `load_bytes` (with start address record 05).
    let ihex = [
        make_ihex_line(0x04, 0, &[0x08, 0x00]),
        make_ihex_line(0x00, 0x0000, &[0x01, 0x02, 0x03, 0x04]),
        make_ihex_line(0x00, 0x0004, &[0x05, 0x06, 0x07, 0x08]),
        make_ihex_line(0x05, 0, &[0x08, 0x00, 0x00, 0x01]),
        make_ihex_line(0x01, 0, &[]),
    ]
    .join("\n");
    assert_eq!(
        detect_firmware_container(ihex.as_bytes()),
        Some(FirmwareContainerKind::IntelHex)
    );
    assert!(
        inspect_firmware_container(ihex.as_bytes())
            .expect("inspect ihex")
            .is_some()
    );
    let (hdb, hrep) = load_bytes(
        ihex.as_bytes(),
        &LoadOptions::new().with_arch(ArchId::Thumb),
    )
    .expect("ihex");
    assert_eq!(hrep.arch, ArchId::Thumb);
    assert_eq!(hrep.segment_count, 1);
    assert_eq!(hrep.base_addr, 0x0800_0000);
    assert_eq!(
        hrep.entry_points,
        vec![Address::new(DEFAULT_RAM_SPACE, 0x0800_0000)]
    );
    assert_eq!(
        hdb.view()
            .read_bytes(Address::new(DEFAULT_RAM_SPACE, 0x0800_0000), 8)
            .expect("ihex bytes"),
        &[1, 2, 3, 4, 5, 6, 7, 8]
    );

    // Explicit `format_override: Some(BinaryFormat::Raw)` bypasses container unwrapping.
    let raw_opts = LoadOptions {
        arch: Some(ArchId::Thumb),
        base_addr: Some(0x2000_0000),
        format_override: Some(BinaryFormat::Raw),
        ..LoadOptions::default()
    };
    let (rdb, rrep) = load_bytes(ihex.as_bytes(), &raw_opts).expect("forced raw");
    assert_eq!(rrep.base_addr, 0x2000_0000);
    assert_eq!(
        rdb.view()
            .read_bytes(Address::new(DEFAULT_RAM_SPACE, 0x2000_0000), 1)
            .expect("raw byte"),
        b":"
    );

    // 2. Motorola S-Record via `load_bytes`.
    let srec = [
        make_srec_line('0', &[0x00, 0x00], b"BOOT\0"),
        make_srec_line('3', &[0x08, 0x00, 0x01, 0x00], &[0xaa, 0xbb, 0xcc, 0xdd]),
        make_srec_line('5', &[0x00, 0x01], &[]),
        make_srec_line('7', &[0x08, 0x00, 0x01, 0x00], &[]),
    ]
    .join("\n");
    let (sdb, srep) = load_bytes(
        srec.as_bytes(),
        &LoadOptions::new().with_arch(ArchId::Aarch64),
    )
    .expect("srec");
    assert_eq!(srep.arch, ArchId::Aarch64);
    assert_eq!(srep.segment_count, 1);
    assert_eq!(srep.base_addr, 0x0800_0100);
    assert_eq!(
        srep.entry_points,
        vec![Address::new(DEFAULT_RAM_SPACE, 0x0800_0100)]
    );
    assert_eq!(
        sdb.view()
            .read_bytes(Address::new(DEFAULT_RAM_SPACE, 0x0800_0100), 4)
            .expect("srec bytes"),
        &[0xaa, 0xbb, 0xcc, 0xdd]
    );

    // 3. UF2 via `load_bytes` with default `LoadOptions::new()` (arch inferred from family ID!).
    let mut uf2 = Vec::new();
    uf2.extend_from_slice(&make_uf2_block(
        UF2_FLAG_FAMILY_ID_PRESENT,
        0x1000_0004,
        1,
        3,
        0xe48b_ff56, // RP2040 -> Thumb LE
        b"EFGH",
    ));
    uf2.extend_from_slice(&make_uf2_block(
        UF2_FLAG_NOT_MAIN_FLASH,
        0xdead_0000,
        2,
        3,
        0,
        b"SKIP",
    ));
    uf2.extend_from_slice(&make_uf2_block(
        UF2_FLAG_FAMILY_ID_PRESENT,
        0x1000_0000,
        0,
        3,
        0xe48b_ff56,
        b"ABCD",
    ));
    let (udb, urep) = load_bytes(&uf2, &LoadOptions::new()).expect("uf2 autoload");
    assert_eq!(urep.arch, ArchId::Thumb);
    assert_eq!(urep.endian, Endianness::Little);
    assert_eq!(urep.base_addr, 0x1000_0000);
    assert_eq!(urep.segment_count, 1);
    assert_eq!(
        udb.view()
            .read_bytes(Address::new(DEFAULT_RAM_SPACE, 0x1000_0000), 8)
            .expect("uf2 bytes"),
        b"ABCDEFGH"
    );

    // 4. FWSG v1 via `load_bytes`.
    let fwsg = encode_fwsg_v1(&[FwsgSegmentSpec {
        name: "ROM",
        load_addr: 0x4000_0000,
        mem_size: 8,
        flags: gndli_loader::FWSG_PERM_READ | gndli_loader::FWSG_PERM_EXEC,
        data: &[0x1f, 0x20, 0x03, 0xd5, 0xc0, 0x03, 0x5f, 0xd6],
    }])
    .expect("encode fwsg");
    let (fdb, frep) =
        load_bytes(&fwsg, &LoadOptions::new().with_arch(ArchId::Aarch64)).expect("fwsg autoload");
    assert_eq!(frep.segment_count, 1);
    assert_eq!(frep.base_addr, 0x4000_0000);
    assert_eq!(
        fdb.view()
            .read_bytes(Address::new(DEFAULT_RAM_SPACE, 0x4000_0000), 4)
            .expect("fwsg bytes"),
        &[0x1f, 0x20, 0x03, 0xd5]
    );

    // 5. Unrecognized raw blobs without `arch` still fail with `UnsupportedFormat`.
    assert!(matches!(
        load_bytes(&[0u8; 64], &LoadOptions::new()),
        Err(LoaderError::UnsupportedFormat { .. })
    ));
}

#[test]
fn consolidated_ihex_srec_uf2_parsers_preserve_edge_case_parity() {
    // IHEX parity between `parse_ihex_with_data` and `parse_intel_hex`.
    let ihex = format!(
        "{}\n{}\n{}\n",
        make_ihex_line(0x00, 0x0010, &[0xde, 0xad]),
        make_ihex_line(0x05, 0, &[0x00, 0x00, 0x00, 0x10]),
        make_ihex_line(0x01, 0, &[])
    );
    let a = parse_ihex_with_data(&ihex).expect("ihex wrapper");
    let b = parse_intel_hex(ihex.as_bytes()).expect("ihex canonical");
    assert_eq!(a.regions, b.regions);
    assert_eq!(a.data, b.data);
    assert_eq!(a.start_addr, b.start_addr);
    // Strict checks apply through `parse_ihex_with_data` too (e.g., bad EOF count).
    assert!(parse_ihex_with_data(&format!("{}\n", make_ihex_line(0x01, 0, &[0x00]))).is_err());

    // SREC parity between `parse_srec_with_data` and `parse_motorola_srec`.
    let srec = format!(
        "{}\n{}\n{}\n",
        make_srec_line('1', &[0x10, 0x00], &[0xca, 0xfe]),
        make_srec_line('5', &[0x00, 0x01], &[]),
        make_srec_line('9', &[0x10, 0x00], &[])
    );
    let sa = parse_srec_with_data(&srec).expect("srec wrapper");
    let sb = parse_motorola_srec(srec.as_bytes()).expect("srec canonical");
    assert_eq!(sa.regions, sb.regions);
    assert_eq!(sa.data, sb.data);
    assert_eq!(sa.start_addr, sb.start_addr);
    // Strict S5 mismatch rejected through `parse_srec_with_data` too.
    let bad_s5 = format!(
        "{}\n{}\n",
        make_srec_line('1', &[0x10, 0x00], &[0x01]),
        make_srec_line('5', &[0x00, 0x09], &[])
    );
    assert!(parse_srec_with_data(&bad_s5).is_err());

    // UF2 `decode_uf2` delegates to `parse_uf2`: gap zero-fill, skipped blocks, and span cap.
    let mut gapped = Vec::new();
    gapped.extend_from_slice(&make_uf2_block(0, 0x2000, 0, 3, 0, b"AA"));
    gapped.extend_from_slice(&make_uf2_block(
        UF2_FLAG_FILE_CONTAINER,
        0,
        1,
        3,
        0,
        b"IGNORED",
    ));
    gapped.extend_from_slice(&make_uf2_block(0, 0x2006, 2, 3, 0, b"BB"));
    let (base, flat) = decode_uf2(&gapped).expect("gapped uf2");
    assert_eq!(base, 0x2000);
    assert_eq!(flat, vec![b'A', b'A', 0, 0, 0, 0, b'B', b'B']);

    // Huge sparse UF2 rejected by `MAX_TRANSFORM_BYTES` without OOM.
    let mut huge_gap = Vec::new();
    huge_gap.extend_from_slice(&make_uf2_block(0, 0x1000_0000, 0, 2, 0, b"LO"));
    huge_gap.extend_from_slice(&make_uf2_block(0, 0x9000_0000, 1, 2, 0, b"HI"));
    assert!(decode_uf2(&huge_gap).is_err());

    // Invalid `block_no >= num_blocks` rejected by `decode_uf2`.
    let bad_idx = make_uf2_block(0, 0x2000, 5, 2, 0, b"NO");
    assert!(decode_uf2(&bad_idx).is_err());
}

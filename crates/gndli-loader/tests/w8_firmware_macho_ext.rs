// SPDX-License-Identifier: MIT OR Apache-2.0
//! Integration and adversarial tests for Mach-O `MH_FILESET` / `LC_DYLD_CHAINED_FIXUPS`
//! and a deterministic no-panic sweep across all firmware container parsers.

#![forbid(unsafe_code)]

use gndli_core::{Address, ArchId, DEFAULT_RAM_SPACE};
use gndli_loader::{
    ANDROID_BOOT_MAGIC, DYLD_CHAINED_IMPORT, DYLD_CHAINED_IMPORT_ADDEND,
    DYLD_CHAINED_IMPORT_ADDEND64, DYLD_CHAINED_PTR_START_MULTI, DYLD_CHAINED_PTR_START_NONE,
    FTAB_HEADER_LEN, FTAB_MAGIC, FTAB_MAGIC_OFFSET, FWSG_ENTRY_SIZE, FWSG_MAGIC, FWSG_PERM_READ,
    FWSG_TRAILER_SIZE, FirmwareContainerKind, FwsgSegmentSpec, LC_DYLD_CHAINED_FIXUPS,
    LC_FILESET_ENTRY, LoadOptions, LoaderError, MH_FILESET, decompress_complzss,
    detect_firmware_container, detect_raw_hints, encode_fwsg_v1, inspect_firmware_container,
    load_bytes, load_firmware_container, looks_like_ftab, parse_android_boot, parse_ftab,
    parse_fwsg, parse_im4p, parse_intel_hex, parse_macho_chained_fixups, parse_macho_fileset,
    parse_mbn, parse_motorola_srec, parse_uf2, parse_vendor_boot,
};

fn pad_to(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
}

fn build_macho64_header(filetype: u32, cputype: u32, cmds: &[Vec<u8>]) -> Vec<u8> {
    let sizeofcmds: usize = cmds.iter().map(Vec::len).sum();
    let mut out = vec![0u8; 32];
    out[0..4].copy_from_slice(&0xfeed_facfu32.to_le_bytes()); // MH_MAGIC_64 LE
    out[4..8].copy_from_slice(&cputype.to_le_bytes());
    out[12..16].copy_from_slice(&filetype.to_le_bytes());
    out[16..20].copy_from_slice(&(cmds.len() as u32).to_le_bytes());
    out[20..24].copy_from_slice(&(sizeofcmds as u32).to_le_bytes());
    for c in cmds {
        out.extend_from_slice(c);
    }
    out
}

fn make_lc_segment_64(
    name: &str,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    initprot: u32,
) -> Vec<u8> {
    let mut cmd = vec![0u8; 72];
    cmd[0..4].copy_from_slice(&0x19u32.to_le_bytes()); // LC_SEGMENT_64
    cmd[4..8].copy_from_slice(&72u32.to_le_bytes());
    cmd[8..8 + name.len()].copy_from_slice(name.as_bytes());
    cmd[24..32].copy_from_slice(&vmaddr.to_le_bytes());
    cmd[32..40].copy_from_slice(&vmsize.to_le_bytes());
    cmd[40..48].copy_from_slice(&fileoff.to_le_bytes());
    cmd[48..56].copy_from_slice(&filesize.to_le_bytes());
    cmd[56..60].copy_from_slice(&initprot.to_le_bytes());
    cmd[60..64].copy_from_slice(&initprot.to_le_bytes());
    cmd
}

fn make_lc_fileset_entry(vmaddr: u64, fileoff: u64, entry_id: &str) -> Vec<u8> {
    let mut cmd = vec![0u8; 32];
    cmd.extend_from_slice(entry_id.as_bytes());
    cmd.push(0);
    pad_to(&mut cmd, 8);
    let size = cmd.len() as u32;
    cmd[0..4].copy_from_slice(&LC_FILESET_ENTRY.to_le_bytes());
    cmd[4..8].copy_from_slice(&size.to_le_bytes());
    cmd[8..16].copy_from_slice(&vmaddr.to_le_bytes());
    cmd[16..24].copy_from_slice(&fileoff.to_le_bytes());
    cmd[24..28].copy_from_slice(&32u32.to_le_bytes()); // entry_id.offset
    cmd
}

fn make_lc_chained_fixups(dataoff: u32, datasize: u32) -> Vec<u8> {
    let mut cmd = vec![0u8; 16];
    cmd[0..4].copy_from_slice(&LC_DYLD_CHAINED_FIXUPS.to_le_bytes());
    cmd[4..8].copy_from_slice(&16u32.to_le_bytes());
    cmd[8..12].copy_from_slice(&dataoff.to_le_bytes());
    cmd[12..16].copy_from_slice(&datasize.to_le_bytes());
    cmd
}

#[test]
fn macho_fileset_and_chained_fixups_and_adversarial() {
    // Sub-image at file offset 0x200 (`sub_hdr` is 32 + 3 * 72 = 0xf8 bytes -> 0x200..0x2f8).
    // Place sub-image `__TEXT` payload at 0x300 and `LC_DYLD_CHAINED_FIXUPS` blob at 0x380.
    let sub_cmds = vec![
        make_lc_segment_64("__PAGEZERO", 0, 0x1000, 0, 0, 0),
        make_lc_segment_64("__TEXT", 0x2000_0000, 0x10, 0x300, 0x4, 5),
        make_lc_segment_64("__SHARED", 0x1000_0000, 0x10, 0x180, 0x4, 5),
    ];
    let sub_hdr = build_macho64_header(2, 0x0100_000c, &sub_cmds); // MH_EXECUTE, ARM64

    // Build LC_DYLD_CHAINED_FIXUPS blob at file offset 0x380.
    let mut fixups = vec![0u8; 28];
    let starts_off = fixups.len() as u32;
    fixups.extend_from_slice(&2u32.to_le_bytes()); // seg_count = 2
    fixups.extend_from_slice(&0u32.to_le_bytes()); // seg 0 has no fixups
    fixups.extend_from_slice(&12u32.to_le_bytes()); // seg 1 at starts_off + 12
    // dyld_chained_starts_in_segment (22 + 3 * 2 = 28 bytes).
    fixups.extend_from_slice(&28u32.to_le_bytes()); // size
    fixups.extend_from_slice(&4096u16.to_le_bytes()); // page_size
    fixups.extend_from_slice(&6u16.to_le_bytes()); // pointer_format
    fixups.extend_from_slice(&0x4000u64.to_le_bytes()); // segment_offset
    fixups.extend_from_slice(&0u32.to_le_bytes()); // max_valid_pointer
    fixups.extend_from_slice(&3u16.to_le_bytes()); // page_count
    fixups.extend_from_slice(&0x0010u16.to_le_bytes()); // page 0 active
    fixups.extend_from_slice(&DYLD_CHAINED_PTR_START_NONE.to_le_bytes()); // page 1 none
    fixups.extend_from_slice(&(DYLD_CHAINED_PTR_START_MULTI | 0x0001).to_le_bytes()); // page 2 multi
    pad_to(&mut fixups, 4);
    let imports_off = fixups.len() as u32;
    // Two DYLD_CHAINED_IMPORT entries: (-1, weak=true, name_off=0), (1, weak=false, name_off=5).
    let imp0 = (0xffu32) | (1 << 8);
    let imp1 = 1u32 | (5 << 9);
    fixups.extend_from_slice(&imp0.to_le_bytes());
    fixups.extend_from_slice(&imp1.to_le_bytes());
    let symbols_off = fixups.len() as u32;
    fixups.extend_from_slice(b"_foo\0_bar\0");
    fixups[4..8].copy_from_slice(&starts_off.to_le_bytes());
    fixups[8..12].copy_from_slice(&imports_off.to_le_bytes());
    fixups[12..16].copy_from_slice(&symbols_off.to_le_bytes());
    fixups[16..20].copy_from_slice(&2u32.to_le_bytes()); // imports_count
    fixups[20..24].copy_from_slice(&DYLD_CHAINED_IMPORT.to_le_bytes());
    fixups[24..28].copy_from_slice(&0u32.to_le_bytes()); // uncompressed

    let outer_cmds = vec![
        make_lc_segment_64("__TEXT", 0x1000_0000, 0x100, 0x180, 0x4, 5),
        make_lc_fileset_entry(0x2000_0000, 0x200, "com.example.core"),
        // Self-referential entry pointing to outer MH_FILESET must not recurse.
        make_lc_fileset_entry(0x1000_0000, 0x0, "com.example.self"),
        make_lc_chained_fixups(0x380, fixups.len() as u32),
    ];
    let outer_hdr = build_macho64_header(MH_FILESET, 0x0100_000c, &outer_cmds);
    let mut macho = vec![0u8; 0x500];
    macho[..outer_hdr.len()].copy_from_slice(&outer_hdr);
    macho[0x180..0x184].copy_from_slice(&0xd65f_03c0u32.to_le_bytes());
    macho[0x200..0x200 + sub_hdr.len()].copy_from_slice(&sub_hdr);
    macho[0x300..0x304].copy_from_slice(&0xd503_201fu32.to_le_bytes());
    macho[0x380..0x380 + fixups.len()].copy_from_slice(&fixups);

    assert_eq!(
        detect_firmware_container(&macho),
        Some(FirmwareContainerKind::MachoFileset)
    );
    let summary = inspect_firmware_container(&macho)
        .expect("inspect")
        .expect("some");
    assert_eq!(summary.arch_hint, Some(ArchId::Aarch64));
    assert_eq!(summary.region_count, 2);

    let fs = parse_macho_fileset(&macho).expect("ok").expect("fileset");
    assert_eq!(fs.entries.len(), 2);
    assert_eq!(fs.entries[0].entry_id, "com.example.core");
    assert!(fs.entries[0].has_macho_header);
    assert_eq!(fs.entries[0].segment_count, 3);
    assert!(!fs.entries[1].has_macho_header);

    let cf = parse_macho_chained_fixups(&macho)
        .expect("ok")
        .expect("fixups");
    assert_eq!(cf.total_segments, 2);
    assert_eq!(cf.segments.len(), 1);
    assert_eq!(cf.segments[0].page_count, 3);
    assert_eq!(cf.segments[0].active_page_count, 2);
    assert_eq!(cf.segments[0].multi_start_page_count, 1);
    assert_eq!(cf.imports.len(), 2);
    assert_eq!(cf.imports[0].lib_ordinal, -1);
    assert!(cf.imports[0].weak_import);
    assert_eq!(cf.imports[0].name.as_deref(), Some("_foo"));
    assert_eq!(cf.imports[1].name.as_deref(), Some("_bar"));

    // End-to-end `load_bytes` seeds fileset symbols + non-overlapping sub-segment + fixups note.
    let (db, rep) = load_bytes(&macho, &LoadOptions::new()).expect("load fileset");
    assert_eq!(rep.segment_count, 2);
    assert_eq!(
        db.view()
            .read_u32(Address::new(DEFAULT_RAM_SPACE, 0x2000_0000))
            .expect("sub text"),
        0xd503_201f
    );
    assert!(
        db.view()
            .symbols()
            .any(|s| s.name == "fileset::com.example.core")
    );
    assert!(
        rep.diagnostics
            .iter()
            .any(|d| d.message.contains("parsed MH_FILESET"))
    );
    assert!(
        rep.diagnostics
            .iter()
            .any(|d| d.message.contains("parsed LC_DYLD_CHAINED_FIXUPS"))
    );

    // Also cover DYLD_CHAINED_IMPORT_ADDEND (2) and ADDEND64 (3) + compressed symbols_format (1).
    let mut fx2 = vec![0u8; 28 + 8 + 4];
    fx2[8..12].copy_from_slice(&28u32.to_le_bytes());
    fx2[12..16].copy_from_slice(&36u32.to_le_bytes());
    fx2[16..20].copy_from_slice(&1u32.to_le_bytes());
    fx2[20..24].copy_from_slice(&DYLD_CHAINED_IMPORT_ADDEND.to_le_bytes());
    fx2[28..32].copy_from_slice(&2u32.to_le_bytes());
    fx2[32..36].copy_from_slice(&(-16i32).to_le_bytes());
    fx2[36..40].copy_from_slice(b"_a\0\0");
    let m2_cmds = vec![make_lc_chained_fixups(64, fx2.len() as u32)];
    let mut m2 = vec![0u8; 128];
    let m2h = build_macho64_header(2, 0x0100_000c, &m2_cmds);
    m2[..m2h.len()].copy_from_slice(&m2h);
    m2[64..64 + fx2.len()].copy_from_slice(&fx2);
    let p2 = parse_macho_chained_fixups(&m2).expect("ok").expect("fx2");
    assert_eq!(p2.imports[0].addend, -16);
    assert_eq!(p2.imports[0].name.as_deref(), Some("_a"));

    let mut fx3 = vec![0u8; 28 + 16];
    fx3[8..12].copy_from_slice(&28u32.to_le_bytes());
    fx3[12..16].copy_from_slice(&44u32.to_le_bytes());
    fx3[16..20].copy_from_slice(&1u32.to_le_bytes());
    fx3[20..24].copy_from_slice(&DYLD_CHAINED_IMPORT_ADDEND64.to_le_bytes());
    fx3[24..28].copy_from_slice(&1u32.to_le_bytes()); // zlib-compressed pool -> name = None
    fx3[28..36].copy_from_slice(&0x0001_0000_0000_0003u64.to_le_bytes());
    fx3[36..44].copy_from_slice(&42u64.to_le_bytes());
    let m3_cmds = vec![make_lc_chained_fixups(64, fx3.len() as u32)];
    let mut m3 = vec![0u8; 128];
    let m3h = build_macho64_header(2, 0x0100_000c, &m3_cmds);
    m3[..m3h.len()].copy_from_slice(&m3h);
    m3[64..64 + fx3.len()].copy_from_slice(&fx3);
    let p3 = parse_macho_chained_fixups(&m3).expect("ok").expect("fx3");
    assert_eq!(p3.imports[0].lib_ordinal, 3);
    assert_eq!(p3.imports[0].addend, 42);
    assert_eq!(p3.imports[0].name, None);

    // Adversarial Mach-O inputs: bad name_off, fileoff past EOF, bad chained fixups page_size.
    let mut bad_fs_cmd = make_lc_fileset_entry(0x1000, 0, "x");
    bad_fs_cmd[24..28].copy_from_slice(&8u32.to_le_bytes()); // name_off < 32
    let bad_fs = build_macho64_header(MH_FILESET, 0x0100_000c, &[bad_fs_cmd]);
    assert!(parse_macho_fileset(&bad_fs).is_err());

    let bad_off_cmd = make_lc_fileset_entry(0x1000, 0xdead_beef, "x");
    let bad_off = build_macho64_header(MH_FILESET, 0x0100_000c, &[bad_off_cmd]);
    assert!(parse_macho_fileset(&bad_off).is_err());

    let mut bad_cf = macho.clone();
    bad_cf[0x380 + 28 + 12 + 4..0x380 + 28 + 12 + 6].copy_from_slice(&3u16.to_le_bytes());
    assert!(parse_macho_chained_fixups(&bad_cf).is_err());
    let (_db2, rep2) = load_bytes(&bad_cf, &LoadOptions::new()).expect("graceful degrade");
    assert!(rep2.diagnostics.iter().any(|d| {
        d.message
            .contains("malformed LC_DYLD_CHAINED_FIXUPS skipped")
    }));

    let mut bad_cf_fmt = m2.clone();
    bad_cf_fmt[64 + 20..64 + 24].copy_from_slice(&99u32.to_le_bytes());
    assert!(parse_macho_chained_fixups(&bad_cf_fmt).is_err());
    let mut bad_cf_unterm = m2.clone();
    bad_cf_unterm[64 + 38] = b'z';
    bad_cf_unterm[64 + 39] = b'z';
    assert!(parse_macho_chained_fixups(&bad_cf_unterm).is_err());
}

#[test]
fn crafted_deterministic_sweep_never_panics() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u8 = || -> u8 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 56) as u8
    };
    let prefixes: &[&[u8]] = &[
        b"",
        b":00000001FF",
        b"S0030000FC",
        b"UF2\n",
        b"\x30\x0a\x16\x04IM4P",
        b"complzss",
        b"ANDROID!",
        b"VNDRBOOT",
        b"\xcf\xfa\xed\xfe",
        b"\x7fELF\x01\x01\x01\x00",
    ];
    for case in 0..256usize {
        let len = (case * 17) % 1024;
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            *b = next_u8();
        }
        let pref = prefixes[case % prefixes.len()];
        let copy = pref.len().min(buf.len());
        buf[..copy].copy_from_slice(&pref[..copy]);
        if case % 5 == 0 && buf.len() >= 4 {
            let blen = buf.len();
            buf[blen - 4..blen].copy_from_slice(FWSG_MAGIC);
        }
        let _kind = detect_firmware_container(&buf);
        let _hints = detect_raw_hints(&buf);
        let _res_i = inspect_firmware_container(&buf);
        let _res_h = parse_intel_hex(&buf);
        let _res_s = parse_motorola_srec(&buf);
        let _res_u = parse_uf2(&buf);
        let _res_m = parse_im4p(&buf);
        let _res_c = decompress_complzss(&buf);
        let _res_a = parse_android_boot(&buf);
        let _res_v = parse_vendor_boot(&buf);
        let _res_ft = parse_ftab(&buf);
        let _res_f = parse_fwsg(&buf);
        let _res_b = parse_mbn(&buf);
        let _res_fs = parse_macho_fileset(&buf);
        let _res_cf = parse_macho_chained_fixups(&buf);
        let _res_l = load_firmware_container(&buf, &LoadOptions::new().with_arch(ArchId::Aarch64));
    }
}

#[test]
fn ftab_container_roundtrip_and_adversarial() {
    let mut ftab = vec![0u8; 0x100];
    ftab[0x00..0x04].copy_from_slice(&7u32.to_le_bytes()); // generation
    ftab[0x04..0x08].copy_from_slice(&1u32.to_le_bytes()); // valid
    ftab[0x08..0x0c].copy_from_slice(&0xc0u32.to_le_bytes()); // aux_offset
    ftab[0x0c..0x10].copy_from_slice(&4u32.to_le_bytes()); // aux_len
    ftab[FTAB_MAGIC_OFFSET..FTAB_MAGIC_OFFSET + 8].copy_from_slice(FTAB_MAGIC);
    ftab[0x28..0x2c].copy_from_slice(&2u32.to_le_bytes()); // entry_count = 2
    // Entry 0: "rkos" at 0x60, len 8.
    let e0 = FTAB_HEADER_LEN;
    ftab[e0..e0 + 4].copy_from_slice(b"rkos");
    ftab[e0 + 4..e0 + 8].copy_from_slice(&0x60u32.to_le_bytes());
    ftab[e0 + 8..e0 + 12].copy_from_slice(&8u32.to_le_bytes());
    // Entry 1: "rrko" at 0x80, len 4.
    let e1 = FTAB_HEADER_LEN + 16;
    ftab[e1..e1 + 4].copy_from_slice(b"rrko");
    ftab[e1 + 4..e1 + 8].copy_from_slice(&0x80u32.to_le_bytes());
    ftab[e1 + 8..e1 + 12].copy_from_slice(&4u32.to_le_bytes());
    ftab[0x60..0x68].copy_from_slice(b"RKOSDATA");
    ftab[0x80..0x84].copy_from_slice(b"RRKO");
    ftab[0xc0..0xc4].copy_from_slice(b"TKT!");

    assert_eq!(
        detect_firmware_container(&ftab),
        Some(FirmwareContainerKind::Ftab)
    );
    let parsed = parse_ftab(&ftab).expect("valid ftab");
    assert_eq!(parsed.generation, 7);
    assert_eq!(parsed.valid, 1);
    assert_eq!(parsed.entries.len(), 2);
    assert_eq!(
        parsed.entry_bytes(&ftab, b"rkos"),
        Some(b"RKOSDATA".as_slice())
    );
    assert_eq!(parsed.entry_bytes(&ftab, b"rrko"), Some(b"RRKO".as_slice()));
    assert_eq!(parsed.entry_bytes(&ftab, b"none"), None);

    let (db, rep) = load_firmware_container(
        &ftab,
        &LoadOptions::new()
            .with_arch(ArchId::Aarch64)
            .with_base_addr(0x1_0000),
    )
    .expect("load ftab");
    assert_eq!(rep.segment_count, 2);
    assert_eq!(
        db.view()
            .read_bytes(Address::new(DEFAULT_RAM_SPACE, 0x1_0060), 8)
            .expect("read rkos"),
        b"RKOSDATA"
    );

    // Adversarial: truncated header, bad magic, entry_count past EOF, entry overlapping TOC,
    // entry overflowing u32, aux past EOF, overlapping entries in `to_load_regions`.
    assert!(parse_ftab(&ftab[..FTAB_HEADER_LEN - 1]).is_err());
    let mut bad_magic = ftab.clone();
    bad_magic[FTAB_MAGIC_OFFSET] = b'X';
    assert!(parse_ftab(&bad_magic).is_err());
    let mut bad_cnt = ftab.clone();
    bad_cnt[0x28..0x2c].copy_from_slice(&100u32.to_le_bytes());
    assert!(parse_ftab(&bad_cnt).is_err());
    let mut ov_toc = ftab.clone();
    ov_toc[e0 + 4..e0 + 8].copy_from_slice(&0x10u32.to_le_bytes());
    assert!(parse_ftab(&ov_toc).is_err());
    let mut ovf = ftab.clone();
    ovf[e0 + 4..e0 + 8].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(parse_ftab(&ovf).is_err());
    let mut bad_aux = ftab.clone();
    bad_aux[0x0c..0x10].copy_from_slice(&0x100u32.to_le_bytes());
    assert!(parse_ftab(&bad_aux).is_err());
    let mut overlap = ftab.clone();
    overlap[e1 + 4..e1 + 8].copy_from_slice(&0x64u32.to_le_bytes());
    let parsed_ov = parse_ftab(&overlap).expect("parses TOC");
    assert!(parsed_ov.to_load_regions(0).is_err());
}

fn der_tlv_simple(tag: u8, body: &[u8]) -> Vec<u8> {
    let mut out = vec![tag];
    let len = body.len();
    if len < 0x80 {
        out.push(len as u8);
    } else if len <= 0xff {
        out.extend_from_slice(&[0x81, len as u8]);
    } else if len <= 0xffff {
        out.extend_from_slice(&[0x82, (len >> 8) as u8, len as u8]);
    } else {
        out.extend_from_slice(&[0x83, (len >> 16) as u8, (len >> 8) as u8, len as u8]);
    }
    out.extend_from_slice(body);
    out
}

struct SubBlob {
    off: usize,
    bytes: Vec<u8>,
}

#[test]
fn audit_regressions_recursion_aliasing_budget_and_minors() {
    // MAJOR-1: nested IM4P placing `rkosftab` at exact offset 0x20 must NOT recurse.
    let mut inner = b"LEAF_DATA".to_vec();
    for _ in 0..64 {
        let payload_tlv = der_tlv_simple(0x04, &inner);
        let desc_len = 24usize;
        let body_len = 6 + 6 + 2 + desc_len + payload_tlv.len();
        let outer_hdr_len = if body_len < 0x80 {
            2
        } else if body_len <= 0xff {
            3
        } else {
            4
        };
        let desc_start = outer_hdr_len + 6 + 6 + 2;
        let pad = FTAB_MAGIC_OFFSET - desc_start;
        let mut desc = vec![b'A'; desc_len];
        desc[pad..pad + 8].copy_from_slice(FTAB_MAGIC);
        let mut seq_body = Vec::new();
        seq_body.extend_from_slice(&der_tlv_simple(0x16, b"IM4P"));
        seq_body.extend_from_slice(&der_tlv_simple(0x16, b"krnl"));
        seq_body.extend_from_slice(&der_tlv_simple(0x16, &desc));
        seq_body.extend_from_slice(&payload_tlv);
        inner = der_tlv_simple(0x30, &seq_body);
        assert!(looks_like_ftab(&inner));
        assert_eq!(
            detect_firmware_container(&inner),
            Some(FirmwareContainerKind::Im4p)
        );
    }
    let (idb, irep) =
        load_firmware_container(&inner, &LoadOptions::new().with_arch(ArchId::Aarch64))
            .expect("nested IM4P with rkosftab decoy must not recurse");
    // Unwraps exactly 1 layer -> inner IM4P loaded as raw starting with 0x30.
    assert_eq!(irep.segment_count, 1);
    assert_eq!(
        idb.view()
            .read_u8(Address::new(DEFAULT_RAM_SPACE, 0))
            .expect("raw inner byte"),
        0x30
    );

    // Real IM4P wrapping a genuine FTAB still extracts FTAB directly (non-recursively).
    let mut real_ftab = vec![0u8; 0x80];
    real_ftab[FTAB_MAGIC_OFFSET..FTAB_MAGIC_OFFSET + 8].copy_from_slice(FTAB_MAGIC);
    real_ftab[0x28..0x2c].copy_from_slice(&1u32.to_le_bytes());
    real_ftab[FTAB_HEADER_LEN..FTAB_HEADER_LEN + 4].copy_from_slice(b"rkos");
    real_ftab[FTAB_HEADER_LEN + 4..FTAB_HEADER_LEN + 8].copy_from_slice(&0x50u32.to_le_bytes());
    real_ftab[FTAB_HEADER_LEN + 8..FTAB_HEADER_LEN + 12].copy_from_slice(&4u32.to_le_bytes());
    real_ftab[0x50..0x54].copy_from_slice(b"OKAY");
    let mut wrap_body = Vec::new();
    wrap_body.extend_from_slice(&der_tlv_simple(0x16, b"IM4P"));
    wrap_body.extend_from_slice(&der_tlv_simple(0x16, b"ftab"));
    wrap_body.extend_from_slice(&der_tlv_simple(0x16, b"desc"));
    wrap_body.extend_from_slice(&der_tlv_simple(0x04, &real_ftab));
    let wrapped_ftab = der_tlv_simple(0x30, &wrap_body);
    let (fdb, frep) = load_firmware_container(
        &wrapped_ftab,
        &LoadOptions::new().with_arch(ArchId::Aarch64),
    )
    .expect("IM4P->FTAB");
    assert_eq!(frep.segment_count, 1);
    assert_eq!(
        fdb.view()
            .read_bytes(Address::new(DEFAULT_RAM_SPACE, 0x50), 4)
            .expect("ftab payload"),
        b"OKAY"
    );

    // MAJOR-2a: MH_FILESET aliased fileoff copy amplification is capped at input size.
    let sub_count = 8usize;
    let total_len = 0x2000usize;
    let mut outer_cmds = vec![make_lc_segment_64("__TEXT", 0x1000_0000, 0x10, 0, 0x4, 5)];
    let mut sub_blobs = Vec::new();
    for i in 0..sub_count {
        let off = 0x400 + i * 0x100;
        let vm = 0x2000_0000u64 + (i as u64) * 0x10_0000;
        let sc = vec![make_lc_segment_64(
            "__TEXT",
            vm,
            total_len as u64,
            0,
            total_len as u64,
            5,
        )];
        sub_blobs.push(SubBlob {
            off,
            bytes: build_macho64_header(2, 0x0100_000c, &sc),
        });
        outer_cmds.push(make_lc_fileset_entry(vm, off as u64, &format!("e{i}")));
    }
    let oh = build_macho64_header(MH_FILESET, 0x0100_000c, &outer_cmds);
    let mut amp = vec![0u8; total_len];
    amp[..oh.len()].copy_from_slice(&oh);
    for sb in sub_blobs {
        amp[sb.off..sb.off + sb.bytes.len()].copy_from_slice(&sb.bytes);
    }
    let (_adb, arep) = load_bytes(&amp, &LoadOptions::new()).expect("bounded amplification");
    assert_eq!(arep.segment_count, 2);
    assert!(
        arep.diagnostics
            .iter()
            .any(|d| d.message.contains("hit copy/segment/command budget"))
    );

    // MAJOR-2b: duplicate `fileoff` entries are cached/deduplicated.
    let dup_sub_cmds = vec![make_lc_segment_64("__TEXT", 0x3000_0000, 0x10, 0, 0x4, 5)];
    let dup_sub = build_macho64_header(2, 0x0100_000c, &dup_sub_cmds);
    let mut dup_cmds = vec![make_lc_segment_64("__TEXT", 0x1000_0000, 0x10, 0, 0x4, 5)];
    let sub_off = 0x1_0000usize;
    for i in 0..512usize {
        dup_cmds.push(make_lc_fileset_entry(
            0x4000_0000 + (i as u64) * 0x1000,
            sub_off as u64,
            &format!("d{i}"),
        ));
    }
    let dh = build_macho64_header(MH_FILESET, 0x0100_000c, &dup_cmds);
    let mut dup_buf = vec![0u8; sub_off + 0x200];
    dup_buf[..dh.len()].copy_from_slice(&dh);
    dup_buf[sub_off..sub_off + dup_sub.len()].copy_from_slice(&dup_sub);
    let dfs = parse_macho_fileset(&dup_buf)
        .expect("parse dup")
        .expect("some");
    assert_eq!(dfs.entries.len(), 512);
    assert!(dfs.entries.iter().all(|e| e.segment_count == 1));
    let (_ddb, drep) = load_bytes(&dup_buf, &LoadOptions::new()).expect("load dup");
    assert_eq!(drep.segment_count, 2);

    // MAJOR-2c: staggered sub-images sharing a load-command tail exceeding scan budget fail closed.
    let base_sub_off = 0x2000usize;
    let num_entries = 60usize; // 60 * 5001 = 300,060 > MAX_TOTAL_SUB_LOAD_CMDS (262,144)
    let tail_start = base_sub_off + num_entries * 40;
    let mut stag_cmds = vec![make_lc_segment_64("__TEXT", 0x1000_0000, 0x10, 0, 0x4, 5)];
    for i in 0..num_entries {
        let off = base_sub_off + i * 40;
        stag_cmds.push(make_lc_fileset_entry(
            0x5000_0000 + (i as u64) * 0x1000,
            off as u64,
            &format!("s{i}"),
        ));
    }
    let sh2 = build_macho64_header(MH_FILESET, 0x0100_000c, &stag_cmds);
    let mut stag2 = vec![0u8; tail_start + 5000 * 8];
    stag2[..sh2.len()].copy_from_slice(&sh2);
    for k in 0..5000usize {
        let p = tail_start + k * 8;
        stag2[p..p + 4].copy_from_slice(&0x1du32.to_le_bytes());
        stag2[p + 4..p + 8].copy_from_slice(&8u32.to_le_bytes());
    }
    for i in 0..num_entries {
        let off = base_sub_off + i * 40;
        let skip = (tail_start - (off + 32)) as u32;
        stag2[off..off + 4].copy_from_slice(&0xfeed_facfu32.to_le_bytes());
        stag2[off + 4..off + 8].copy_from_slice(&0x0100_000cu32.to_le_bytes());
        stag2[off + 12..off + 16].copy_from_slice(&2u32.to_le_bytes());
        stag2[off + 16..off + 20].copy_from_slice(&5001u32.to_le_bytes());
        stag2[off + 20..off + 24].copy_from_slice(&(skip + 5000 * 8).to_le_bytes());
        stag2[off + 32..off + 36].copy_from_slice(&0x1du32.to_le_bytes());
        stag2[off + 36..off + 40].copy_from_slice(&skip.to_le_bytes());
    }
    assert!(parse_macho_fileset(&stag2).is_err());

    // MAJOR-3: FWSG file-offset aliasing rejected.
    let mut fwsg_alias = encode_fwsg_v1(&[
        FwsgSegmentSpec {
            name: "s0",
            load_addr: 0x1000,
            mem_size: 8,
            flags: FWSG_PERM_READ,
            data: b"ABCDEFGH",
        },
        FwsgSegmentSpec {
            name: "s1",
            load_addr: 0x2000,
            mem_size: 8,
            flags: FWSG_PERM_READ,
            data: b"IJKLMNOP",
        },
    ])
    .expect("enc");
    let ent1_off = fwsg_alias.len() - FWSG_TRAILER_SIZE - FWSG_ENTRY_SIZE;
    fwsg_alias[ent1_off + 16..ent1_off + 24].copy_from_slice(&0u64.to_le_bytes());
    assert!(matches!(
        parse_fwsg(&fwsg_alias),
        Err(LoaderError::MalformedSegment { .. })
    ));

    // MINOR-1: PE/ELF/Wasm with `rkosftab` at offset 0x20 is not classified as FTAB.
    let mut pe = vec![0u8; 0x80];
    pe[0..2].copy_from_slice(b"MZ");
    pe[FTAB_MAGIC_OFFSET..FTAB_MAGIC_OFFSET + 8].copy_from_slice(FTAB_MAGIC);
    pe[0x3c..0x40].copy_from_slice(&0x40u32.to_le_bytes());
    pe[0x40..0x44].copy_from_slice(b"PE\0\0");
    assert_eq!(detect_firmware_container(&pe), None);
    let mut wasm = vec![0u8; 0x40];
    wasm[0..4].copy_from_slice(b"\0asm");
    wasm[FTAB_MAGIC_OFFSET..FTAB_MAGIC_OFFSET + 8].copy_from_slice(FTAB_MAGIC);
    assert_eq!(detect_firmware_container(&wasm), None);

    // MINOR-2: Android boot v3 truncated before declared `header_size` rejected when empty.
    let mut ab = vec![0u8; 1600];
    ab[0..8].copy_from_slice(ANDROID_BOOT_MAGIC);
    ab[20..24].copy_from_slice(&2048u32.to_le_bytes());
    ab[40..44].copy_from_slice(&3u32.to_le_bytes());
    assert!(parse_android_boot(&ab).is_err());

    // MINOR-3: IM4P rejects high-tag-number trailing DER element (0x1f).
    let mut hi_body = Vec::new();
    hi_body.extend_from_slice(&der_tlv_simple(0x16, b"IM4P"));
    hi_body.extend_from_slice(&der_tlv_simple(0x16, b"krnl"));
    hi_body.extend_from_slice(&der_tlv_simple(0x16, b"d"));
    hi_body.extend_from_slice(&der_tlv_simple(0x04, b"x"));
    hi_body.extend_from_slice(&der_tlv_simple(0x1f, b"hi"));
    assert!(parse_im4p(&der_tlv_simple(0x30, &hi_body)).is_err());
}

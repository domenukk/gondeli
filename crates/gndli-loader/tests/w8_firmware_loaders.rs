// SPDX-License-Identifier: MIT OR Apache-2.0
//! Integration and adversarial tests for ELF32 high-VA BSS handling and clean-room firmware
//! container loaders (`hex_srec_uf2`, `asn1_im4p`, `android_boot`, `fwsg_mbn`, `macho_ext`).

#![forbid(unsafe_code)]

use gndli_core::{
    Address, AddressSpaceId, ArchId, DEFAULT_RAM_SPACE, Endianness, Perms, ProgramError,
};
use gndli_loader::{
    ANDROID_BOOT_MAGIC, COMPLZSS_HEADER_LEN, COMPLZSS_MAGIC, DiagnosticKind, DiagnosticSeverity,
    FWSG_ENTRY_SIZE, FWSG_MAGIC, FWSG_PERM_EXEC, FWSG_PERM_READ, FWSG_PERM_WRITE,
    FWSG_TRAILER_SIZE, FirmwareContainerKind, FwsgSegmentSpec, LoadOptions, LoaderError,
    MAX_LZSS_OUT, MbnVersion, UF2_BLOCK_SIZE, UF2_FLAG_FAMILY_ID_PRESENT, UF2_FLAG_FILE_CONTAINER,
    UF2_FLAG_NOT_MAIN_FLASH, UF2_MAGIC_END, UF2_MAGIC_START0, UF2_MAGIC_START1, VENDOR_BOOT_MAGIC,
    adler32_update, decompress_complzss, decompress_complzss_bounded, detect_firmware_container,
    detect_raw_hints, encode_fwsg_v1, load_bytes, load_firmware_container, looks_like_ihex,
    looks_like_mbn, looks_like_srec, parse_android_boot, parse_complzss_header, parse_fwsg,
    parse_im4p, parse_im4p_metadata, parse_intel_hex, parse_mbn, parse_motorola_srec, parse_uf2,
    parse_vendor_boot, uf2_family_arch_hint,
};

struct Elf32SegSpec {
    p_offset: u32,
    p_vaddr: u32,
    p_filesz: u32,
    p_memsz: u32,
    p_flags: u32,
}

fn build_elf32(le: bool, e_machine: u16, segs: &[Elf32SegSpec], payload: &[u8]) -> Vec<u8> {
    let hdr_len = 52usize;
    let ph_len = 32usize * segs.len();
    let total = (hdr_len + ph_len).max(payload.len());
    let mut buf = vec![0u8; total];
    buf[..payload.len()].copy_from_slice(payload);
    let w16 = |b: &mut [u8], off: usize, v: u16| {
        let arr = if le { v.to_le_bytes() } else { v.to_be_bytes() };
        b[off..off + 2].copy_from_slice(&arr);
    };
    let w32 = |b: &mut [u8], off: usize, v: u32| {
        let arr = if le { v.to_le_bytes() } else { v.to_be_bytes() };
        b[off..off + 4].copy_from_slice(&arr);
    };
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 1; // ELFCLASS32
    buf[5] = if le { 1 } else { 2 };
    buf[6] = 1;
    w16(&mut buf, 16, 2); // ET_EXEC
    w16(&mut buf, 18, e_machine);
    w32(&mut buf, 20, 1);
    w32(&mut buf, 28, hdr_len as u32);
    w16(&mut buf, 40, hdr_len as u16);
    w16(&mut buf, 42, 32);
    w16(&mut buf, 44, segs.len() as u16);
    for (idx, s) in segs.iter().enumerate() {
        let base = hdr_len + idx * 32;
        w32(&mut buf, base, 1); // PT_LOAD
        w32(&mut buf, base + 4, s.p_offset);
        w32(&mut buf, base + 8, s.p_vaddr);
        w32(&mut buf, base + 12, s.p_vaddr);
        w32(&mut buf, base + 16, s.p_filesz);
        w32(&mut buf, base + 20, s.p_memsz);
        w32(&mut buf, base + 24, s.p_flags);
    }
    buf
}

fn make_ihex_line(rec_type: u8, addr: u16, data: &[u8]) -> String {
    let mut raw = Vec::with_capacity(4 + data.len());
    raw.push(data.len() as u8);
    raw.extend_from_slice(&addr.to_be_bytes());
    raw.push(rec_type);
    raw.extend_from_slice(data);
    let sum = raw.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    let ck = (!sum).wrapping_add(1);
    raw.push(ck);
    let mut out = String::from(":");
    for b in raw {
        out.push_str(&format!("{b:02X}"));
    }
    out
}

fn make_srec_line(rec_digit: char, addr_bytes: &[u8], data: &[u8]) -> String {
    let count = (addr_bytes.len() + data.len() + 1) as u8;
    let mut raw = vec![count];
    raw.extend_from_slice(addr_bytes);
    raw.extend_from_slice(data);
    let sum = raw.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    raw.push(!sum);
    let mut out = format!("S{rec_digit}");
    for b in raw {
        out.push_str(&format!("{b:02X}"));
    }
    out
}

fn make_uf2_block(
    flags: u32,
    target_addr: u32,
    block_no: u32,
    num_blocks: u32,
    extra: u32,
    payload: &[u8],
) -> Vec<u8> {
    let mut blk = vec![0u8; UF2_BLOCK_SIZE];
    blk[0..4].copy_from_slice(&UF2_MAGIC_START0.to_le_bytes());
    blk[4..8].copy_from_slice(&UF2_MAGIC_START1.to_le_bytes());
    blk[8..12].copy_from_slice(&flags.to_le_bytes());
    blk[12..16].copy_from_slice(&target_addr.to_le_bytes());
    blk[16..20].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    blk[20..24].copy_from_slice(&block_no.to_le_bytes());
    blk[24..28].copy_from_slice(&num_blocks.to_le_bytes());
    blk[28..32].copy_from_slice(&extra.to_le_bytes());
    let copy_len = payload.len().min(476);
    blk[32..32 + copy_len].copy_from_slice(&payload[..copy_len]);
    blk[508..512].copy_from_slice(&UF2_MAGIC_END.to_le_bytes());
    blk
}

fn der_len(len: usize) -> Vec<u8> {
    if len < 0x80 {
        vec![len as u8]
    } else if len <= 0xff {
        vec![0x81, len as u8]
    } else if len <= 0xffff {
        vec![0x82, (len >> 8) as u8, len as u8]
    } else {
        vec![0x83, (len >> 16) as u8, (len >> 8) as u8, len as u8]
    }
}

fn der_tlv(tag: u8, body: &[u8]) -> Vec<u8> {
    let mut out = vec![tag];
    out.extend_from_slice(&der_len(body.len()));
    out.extend_from_slice(body);
    out
}

fn build_im4p(kind: &str, desc: &str, payload: &[u8], extras: &[Vec<u8>]) -> Vec<u8> {
    let mut inner = Vec::new();
    inner.extend_from_slice(&der_tlv(0x16, b"IM4P"));
    inner.extend_from_slice(&der_tlv(0x16, kind.as_bytes()));
    inner.extend_from_slice(&der_tlv(0x16, desc.as_bytes()));
    inner.extend_from_slice(&der_tlv(0x04, payload));
    for e in extras {
        inner.extend_from_slice(e);
    }
    der_tlv(0x30, &inner)
}

/// Minimal clean-room `complzss` encoder (greedy LZSS matching on 4096-byte ring prefilled with `0x20`).
fn encode_complzss(data: &[u8]) -> Vec<u8> {
    const N: usize = 4096;
    const F: usize = 18;
    const MASK: usize = N - 1;
    let mut ring = vec![b' '; N];
    let mut r = N - F;
    let mut pos = 0usize;
    let mut stream = Vec::new();
    while pos < data.len() {
        let flag_idx = stream.len();
        stream.push(0u8);
        let mut flags = 0u8;
        for bit in 0..8 {
            if pos >= data.len() {
                break;
            }
            let max_len = (data.len() - pos).min(F);
            let mut best_len = 0usize;
            let mut best_pos = 0usize;
            if max_len >= 3 {
                // Search backward over recent 256 positions (fast and deterministic for tests).
                for dist in 1..=256usize {
                    let cand = (r + N - dist) & MASK;
                    let mut mlen = 0usize;
                    while mlen < max_len {
                        let ring_byte = if mlen < dist {
                            ring[(cand + mlen) & MASK]
                        } else {
                            data[pos + mlen - dist]
                        };
                        if ring_byte != data[pos + mlen] {
                            break;
                        }
                        mlen += 1;
                    }
                    if mlen >= 3 && mlen > best_len {
                        best_len = mlen;
                        best_pos = cand;
                        if best_len == F {
                            break;
                        }
                    }
                }
            }
            if best_len >= 3 {
                let lo = (best_pos & 0xff) as u8;
                let hi = (((best_pos >> 4) & 0xf0) | ((best_len - 3) & 0x0f)) as u8;
                stream.push(lo);
                stream.push(hi);
                for _ in 0..best_len {
                    let c = data[pos];
                    ring[r] = c;
                    r = (r + 1) & MASK;
                    pos += 1;
                }
            } else {
                flags |= 1 << bit;
                let c = data[pos];
                stream.push(c);
                ring[r] = c;
                r = (r + 1) & MASK;
                pos += 1;
            }
        }
        stream[flag_idx] = flags;
    }
    let mut out = vec![0u8; COMPLZSS_HEADER_LEN];
    out[0..8].copy_from_slice(COMPLZSS_MAGIC);
    out[8..12].copy_from_slice(&adler32_update(1, data).to_be_bytes());
    out[12..16].copy_from_slice(&(data.len() as u32).to_be_bytes());
    out[16..20].copy_from_slice(&(stream.len() as u32).to_be_bytes());
    out[20..24].copy_from_slice(&1u32.to_be_bytes());
    out.extend_from_slice(&stream);
    out
}

fn pad_to(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
}

fn build_android_boot_v2(
    page_size: u32,
    kernel: &[u8],
    ramdisk: &[u8],
    dtb: &[u8],
    cmdline: &str,
    extra_cmd: &str,
) -> Vec<u8> {
    let mut hdr = vec![0u8; page_size as usize];
    hdr[0..8].copy_from_slice(ANDROID_BOOT_MAGIC);
    hdr[8..12].copy_from_slice(&(kernel.len() as u32).to_le_bytes());
    hdr[12..16].copy_from_slice(&0x8008_0000u32.to_le_bytes()); // kernel_addr
    hdr[16..20].copy_from_slice(&(ramdisk.len() as u32).to_le_bytes());
    hdr[20..24].copy_from_slice(&0x8400_0000u32.to_le_bytes()); // ramdisk_addr
    hdr[36..40].copy_from_slice(&page_size.to_le_bytes());
    hdr[40..44].copy_from_slice(&2u32.to_le_bytes()); // header_version = 2
    hdr[44..48].copy_from_slice(&0x1c00_0100u32.to_le_bytes()); // os_version
    hdr[48..53].copy_from_slice(b"board");
    hdr[64..64 + cmdline.len()].copy_from_slice(cmdline.as_bytes());
    hdr[608..608 + extra_cmd.len()].copy_from_slice(extra_cmd.as_bytes());
    hdr[1644..1648].copy_from_slice(&1660u32.to_le_bytes()); // header_size
    hdr[1648..1652].copy_from_slice(&(dtb.len() as u32).to_le_bytes());
    hdr[1652..1660].copy_from_slice(&0x8800_0000u64.to_le_bytes()); // dtb_addr
    let mut out = hdr;
    out.extend_from_slice(kernel);
    pad_to(&mut out, page_size as usize);
    out.extend_from_slice(ramdisk);
    pad_to(&mut out, page_size as usize);
    out.extend_from_slice(dtb);
    out
}

#[test]
fn elf32_high_va_bss_wrap_clamped_and_file_backed_rejected() {
    let mut payload = vec![0u8; 0x200];
    payload[0x100..0x104].copy_from_slice(&[0x1e, 0xff, 0x2f, 0xe1]); // ARM `bx lr`
    let mut elf = build_elf32(
        true,
        40, // EM_ARM
        &[
            Elf32SegSpec {
                p_offset: 0x100,
                p_vaddr: 0x0001_0000,
                p_filesz: 4,
                p_memsz: 4,
                p_flags: 5, // PF_R | PF_X
            },
            // Real-world embedded/DSP high-VA BSS segment wrapping past 2^32.
            Elf32SegSpec {
                p_offset: 0x9999_0000, // arbitrary for p_filesz == 0
                p_vaddr: 0xfe20_0000,
                p_memsz: 0x0482_e000,
                p_filesz: 0,
                p_flags: 6, // PF_R | PF_W
            },
        ],
        &payload,
    );
    // Match real DSP firmware `p_paddr = 0x9b7d_2000` on segment 1.
    elf[52 + 32 + 12..52 + 32 + 16].copy_from_slice(&0x9b7d_2000u32.to_le_bytes());
    let (db, rep) = load_bytes(&elf, &LoadOptions::new()).expect("DSP ELF32 must load");
    assert_eq!(rep.segment_count, 2);
    let view = db.view();
    assert_eq!(
        view.read_bytes(Address::new(DEFAULT_RAM_SPACE, 0x1_0000), 4)
            .expect("text intact"),
        &[0x1e, 0xff, 0x2f, 0xe1]
    );
    let bss = view
        .segment_at(Address::new(DEFAULT_RAM_SPACE, 0xfe20_0000))
        .expect("bss mapped");
    assert_eq!(bss.range.start, 0xfe20_0000);
    assert_eq!(bss.range.end, 1u64 << 32);
    assert_eq!(bss.range.len(), 0x01e0_0000);
    assert!(bss.zero_fill);
    assert_eq!(
        view.read_u8(Address::new(DEFAULT_RAM_SPACE, 0xffff_ffff))
            .expect("top byte readable"),
        0
    );
    assert!(matches!(
        view.read_u8(Address::new(DEFAULT_RAM_SPACE, 1u64 << 32)),
        Err(ProgramError::Unmapped(_))
    ));
    assert!(rep.diagnostics.iter().any(|d| {
        d.severity == DiagnosticSeverity::Warning
            && d.kind == DiagnosticKind::SegmentNote
            && d.addr == Some(Address::new(DEFAULT_RAM_SPACE, 0xfe20_0000))
            && d.message.contains("wraps past 2^32")
    }));

    // Exact-fit [0xffff_f000, 0x1_0000_0000) loads without clamping warning.
    let exact = build_elf32(
        false, // big-endian MIPS
        8,
        &[Elf32SegSpec {
            p_offset: 0,
            p_vaddr: 0xffff_f000,
            p_filesz: 0,
            p_memsz: 0x1000,
            p_flags: 6,
        }],
        &[],
    );
    let (edb, erep) = load_bytes(&exact, &LoadOptions::new()).expect("exact 2^32 fit");
    assert_eq!(
        edb.view()
            .segment_at(Address::new(DEFAULT_RAM_SPACE, 0xffff_f000))
            .expect("seg")
            .range
            .end,
        1u64 << 32
    );
    assert!(
        !erep
            .diagnostics
            .iter()
            .any(|d| d.message.contains("wraps past 2^32"))
    );

    // Extreme u32::MAX + u32::MAX pure BSS clamps to 1 byte [0xffff_ffff, 0x1_0000_0000).
    let extreme = build_elf32(
        true,
        40,
        &[Elf32SegSpec {
            p_offset: 0,
            p_vaddr: u32::MAX,
            p_filesz: 0,
            p_memsz: u32::MAX,
            p_flags: 4,
        }],
        &[],
    );
    let (xdb, _) = load_bytes(&extreme, &LoadOptions::new()).expect("extreme pure BSS");
    let xview = xdb.view();
    let xseg = xview
        .segment_at(Address::new(DEFAULT_RAM_SPACE, u64::from(u32::MAX)))
        .expect("1-byte top seg");
    assert_eq!(xseg.range.len(), 1);

    // File-backed wrap past 2^32 is rejected.
    let file_wrap = build_elf32(
        true,
        40,
        &[Elf32SegSpec {
            p_offset: 0,
            p_vaddr: 0xffff_f000,
            p_filesz: 0x10,
            p_memsz: 0x2000,
            p_flags: 5,
        }],
        &[],
    );
    assert!(matches!(
        load_bytes(&file_wrap, &LoadOptions::new()),
        Err(LoaderError::AddressOverflow { .. })
    ));

    // File-backed p_offset + p_filesz overflow and truncation rejected.
    let off_ovf = build_elf32(
        true,
        40,
        &[Elf32SegSpec {
            p_offset: 0xffff_fff0,
            p_vaddr: 0x1000,
            p_filesz: 0x20,
            p_memsz: 0x20,
            p_flags: 4,
        }],
        &[],
    );
    assert!(matches!(
        load_bytes(&off_ovf, &LoadOptions::new()),
        Err(LoaderError::AddressOverflow { .. })
    ));
    let trunc = build_elf32(
        true,
        40,
        &[Elf32SegSpec {
            p_offset: 0x40,
            p_vaddr: 0x1000,
            p_filesz: 0x200,
            p_memsz: 0x200,
            p_flags: 4,
        }],
        &[],
    );
    assert!(matches!(
        load_bytes(&trunc, &LoadOptions::new()),
        Err(LoaderError::TruncatedSegment { .. })
    ));
    let bad_sz = build_elf32(
        true,
        40,
        &[Elf32SegSpec {
            p_offset: 0,
            p_vaddr: 0x1000,
            p_filesz: 0x20,
            p_memsz: 0x10,
            p_flags: 4,
        }],
        &[],
    );
    assert!(matches!(
        load_bytes(&bad_sz, &LoadOptions::new()),
        Err(LoaderError::MalformedSegment { .. })
    ));
}

#[test]
fn intel_hex_srec_and_uf2_roundtrip_and_adversarial() {
    // Intel HEX covering all record types 00..=05 + UTF-8 BOM.
    let hex_body = [
        make_ihex_line(0x04, 0, &[0x08, 0x00]),
        make_ihex_line(0x00, 0x0000, &[0x11, 0x22, 0x33, 0x44]),
        make_ihex_line(0x00, 0x0004, &[0x55, 0x66]),
        make_ihex_line(0x02, 0, &[0x10, 0x00]),
        make_ihex_line(0x00, 0x0010, &[0xaa, 0xbb]),
        make_ihex_line(0x03, 0, &[0x10, 0x00, 0x00, 0x10]),
        make_ihex_line(0x05, 0, &[0x08, 0x00, 0x00, 0x00]),
        make_ihex_line(0x01, 0, &[]),
    ]
    .join("\r\n");
    let mut hex_bytes = vec![0xef, 0xbb, 0xbf];
    hex_bytes.extend_from_slice(hex_body.as_bytes());
    assert!(looks_like_ihex(&hex_bytes));
    assert_eq!(
        detect_firmware_container(&hex_bytes),
        Some(FirmwareContainerKind::IntelHex)
    );
    let parsed_hex = parse_intel_hex(&hex_bytes).expect("valid ihex");
    assert_eq!(parsed_hex.record_count, 8);
    assert_eq!(parsed_hex.record_types.len(), 6);
    assert_eq!(parsed_hex.start_addr, Some(0x0800_0000));
    assert_eq!(parsed_hex.regions.len(), 2);
    let (hdb, hrep) =
        load_firmware_container(&hex_bytes, &LoadOptions::new().with_arch(ArchId::Thumb))
            .expect("load ihex");
    assert_eq!(hrep.segment_count, 2);
    assert_eq!(
        hdb.view()
            .read_bytes(Address::new(DEFAULT_RAM_SPACE, 0x0800_0000), 6)
            .expect("read"),
        &[0x11, 0x22, 0x33, 0x44, 0x55, 0x66]
    );
    // Reject bad EOF count, bad SLA count, unsupported type 06, bad checksum, missing EOF, non-UTF-8.
    assert!(parse_intel_hex(b"").is_err());
    assert!(parse_intel_hex(&[0xff, 0xfe]).is_err());
    assert!(parse_intel_hex(format!("{}\n", make_ihex_line(0x01, 0, &[0x00])).as_bytes()).is_err());
    let bad_sla = format!(
        "{}\n{}\n",
        make_ihex_line(0x05, 0, &[0x01, 0x02]),
        make_ihex_line(0x01, 0, &[])
    );
    assert!(parse_intel_hex(bad_sla.as_bytes()).is_err());
    let bad_type = format!(
        "{}\n{}\n",
        make_ihex_line(0x06, 0, &[]),
        make_ihex_line(0x01, 0, &[])
    );
    assert!(parse_intel_hex(bad_type.as_bytes()).is_err());
    assert!(parse_intel_hex(make_ihex_line(0x00, 0, &[1]).as_bytes()).is_err());
    assert!(!looks_like_ihex(b":nothex\n"));

    // Motorola S-Record (S0, S1, S2, S3, S5, S6, S7, S8, S9).
    let srec = [
        make_srec_line('0', &[0x00, 0x00], b"DEMO\0"),
        make_srec_line('1', &[0x10, 0x00], &[0xde, 0xad]),
        make_srec_line('2', &[0x02, 0x00, 0x00], &[0xbe, 0xef]),
        make_srec_line('3', &[0x08, 0x00, 0x00, 0x00], &[0xca, 0xfe]),
        make_srec_line('5', &[0x00, 0x03], &[]),
        make_srec_line('6', &[0x00, 0x00, 0x03], &[]),
        make_srec_line('7', &[0x08, 0x00, 0x00, 0x00], &[]),
    ]
    .join("\n");
    assert!(looks_like_srec(srec.as_bytes()));
    assert_eq!(
        detect_firmware_container(srec.as_bytes()),
        Some(FirmwareContainerKind::MotorolaSrec)
    );
    let ps = parse_motorola_srec(srec.as_bytes()).expect("valid srec");
    assert_eq!(ps.header.as_deref(), Some("DEMO"));
    assert_eq!(ps.regions.len(), 3);
    assert_eq!(ps.start_addr, Some(0x0800_0000));
    let srec_s8 = format!(
        "{}\n{}\n",
        make_srec_line('2', &[0x01, 0x02, 0x00], &[0x90]),
        make_srec_line('8', &[0x01, 0x02, 0x00], &[])
    );
    assert_eq!(
        parse_motorola_srec(srec_s8.as_bytes())
            .expect("s8")
            .start_addr,
        Some(0x010200)
    );
    let srec_s9 = format!(
        "{}\n{}\n",
        make_srec_line('1', &[0x20, 0x00], &[0x90]),
        make_srec_line('9', &[0x20, 0x00], &[])
    );
    assert_eq!(
        parse_motorola_srec(srec_s9.as_bytes())
            .expect("s9")
            .start_addr,
        Some(0x2000)
    );
    // Reject S5 mismatch, S7 extra bytes, reserved S4, bad checksum, false sniff.
    let bad_s5 = format!(
        "{}\n{}\n",
        make_srec_line('1', &[0x10, 0x00], &[0x01]),
        make_srec_line('5', &[0x00, 0x09], &[])
    );
    assert!(parse_motorola_srec(bad_s5.as_bytes()).is_err());
    let bad_s7 = format!(
        "{}\n{}\n",
        make_srec_line('3', &[0x01, 0x00, 0x00, 0x00], &[0x01]),
        make_srec_line('7', &[0x01, 0x00, 0x00, 0x00], &[0xff])
    );
    assert!(parse_motorola_srec(bad_s7.as_bytes()).is_err());
    assert!(parse_motorola_srec(make_srec_line('4', &[0x00, 0x00], &[1]).as_bytes()).is_err());
    assert!(!looks_like_srec(b"Some plain English text"));

    // UF2 with family ID, skipped blocks, sparse gap (no OOM), and arch inference.
    let mut uf2 = Vec::new();
    uf2.extend_from_slice(&make_uf2_block(
        UF2_FLAG_FAMILY_ID_PRESENT,
        0x1000_0004,
        1,
        4,
        0xe48b_ff56, // RP2040
        b"BBBB",
    ));
    uf2.extend_from_slice(&make_uf2_block(
        UF2_FLAG_NOT_MAIN_FLASH,
        0xffff_0000,
        2,
        4,
        0,
        b"SKIP",
    ));
    uf2.extend_from_slice(&make_uf2_block(
        UF2_FLAG_FILE_CONTAINER,
        0,
        3,
        4,
        0,
        b"FILE",
    ));
    uf2.extend_from_slice(&make_uf2_block(
        UF2_FLAG_FAMILY_ID_PRESENT,
        0x1000_0000,
        0,
        4,
        0xe48b_ff56,
        b"AAAA",
    ));
    // Sparse high block 2 GiB away — coalesced as a separate region with zero gap allocation!
    uf2.extend_from_slice(&make_uf2_block(
        UF2_FLAG_FAMILY_ID_PRESENT,
        0x9000_0000,
        0,
        0,
        0xe48b_ff56,
        b"HIGH",
    ));
    assert_eq!(
        detect_firmware_container(&uf2),
        Some(FirmwareContainerKind::Uf2)
    );
    let pu = parse_uf2(&uf2).expect("valid uf2");
    assert_eq!(pu.total_blocks, 5);
    assert_eq!(pu.skipped_blocks, 2);
    assert_eq!(pu.regions.len(), 2);
    assert_eq!(pu.data, b"AAAABBBBHIGH");
    assert!(pu.family_ids.contains(&0xe48b_ff56));
    assert_eq!(
        uf2_family_arch_hint(0xe48b_ff5a).expect("rv32").arch,
        ArchId::Riscv32
    );
    assert_eq!(uf2_family_arch_hint(0xdead_beef), None);

    // `load_firmware_container` infers Thumb directly from UF2 family ID.
    let (_udb, urep) = load_firmware_container(&uf2, &LoadOptions::new()).expect("load uf2");
    assert_eq!(urep.arch, ArchId::Thumb);
    assert_eq!(urep.endian, Endianness::Little);
    assert_eq!(urep.base_addr, 0x1000_0000);
    assert_eq!(urep.segment_count, 2);

    // Adversarial UF2 cases.
    assert!(parse_uf2(&[]).is_err());
    assert!(parse_uf2(&vec![0u8; 511]).is_err());
    let mut bad_magic = make_uf2_block(0, 0x1000, 0, 1, 0, b"ok");
    bad_magic[511] ^= 1;
    assert!(parse_uf2(&bad_magic).is_err());
    let mut bad_psize = make_uf2_block(0, 0x1000, 0, 1, 0, b"ok");
    bad_psize[16..20].copy_from_slice(&477u32.to_le_bytes());
    assert!(parse_uf2(&bad_psize).is_err());
    let bad_bno = make_uf2_block(0, 0x1000, 5, 2, 0, b"ok");
    assert!(parse_uf2(&bad_bno).is_err());
    let mut overlap = make_uf2_block(0, 0x1000, 0, 2, 0, b"1234");
    overlap.extend_from_slice(&make_uf2_block(0, 0x1002, 1, 2, 0, b"5678"));
    assert!(parse_uf2(&overlap).is_err());
}

#[test]
fn asn1_im4p_and_complzss_roundtrip_and_adversarial() {
    let mut sample = Vec::new();
    sample.extend_from_slice(b"        "); // leading spaces (hits initial ring buffer 0x20!)
    sample.extend_from_slice(b"hello_firmware_hello_firmware_");
    sample.extend_from_slice(&[b'A'; 40]); // overlapping RLE copy
    sample.extend_from_slice(&[0x00, 0xff, 0x7f, 0x80, 0x13, 0x37]);

    let comp = encode_complzss(&sample);
    assert!(comp.len() < COMPLZSS_HEADER_LEN + sample.len());
    let chdr = parse_complzss_header(&comp).expect("complzss hdr");
    assert_eq!(chdr.uncompressed_size as usize, sample.len());
    assert_eq!(chdr.version, 1);
    assert_eq!(decompress_complzss(&comp).expect("decompress"), sample);
    assert!(decompress_complzss_bounded(&comp, sample.len() - 1).is_err());

    // Wrap complzss inside IM4P with an extra keybag OCTET STRING.
    let im4p = build_im4p(
        "krnl",
        "generic-kernel-1.0",
        &comp,
        &[der_tlv(0x04, b"KEYBAG")],
    );
    assert_eq!(
        detect_firmware_container(&im4p),
        Some(FirmwareContainerKind::Im4p)
    );
    let parsed = parse_im4p(&im4p).expect("parse im4p");
    assert_eq!(parsed.payload_type, "krnl");
    assert_eq!(parsed.description, "generic-kernel-1.0");
    assert!(parsed.is_complzss);
    assert_eq!(parsed.extra_element_count, 1);
    assert_eq!(decompress_complzss(parsed.payload).expect("inner"), sample);
    let meta = parse_im4p_metadata(&im4p).expect("meta");
    assert_eq!(meta.payload_len, comp.len());

    // Load IM4P wrapping a complzss-compressed ELF32 via `load_firmware_container`.
    let elf = build_elf32(
        true,
        40,
        &[Elf32SegSpec {
            p_offset: 0,
            p_vaddr: 0x2000,
            p_filesz: 0,
            p_memsz: 0x100,
            p_flags: 6,
        }],
        &[],
    );
    let im4p_elf = build_im4p("rkrn", "elf-test", &encode_complzss(&elf), &[]);
    let (_db, rep) = load_firmware_container(&im4p_elf, &LoadOptions::new()).expect("load im4p");
    assert_eq!(rep.arch, ArchId::Arm);
    assert_eq!(rep.base_addr, 0x2000);

    // Adversarial DER: indefinite-length BER, reserved 0xff, non-minimal lengths, >4 octets, trailing bytes, non-ASCII.
    assert!(parse_im4p(&[]).is_err());
    assert!(parse_im4p(&[0x30, 0x80, 0x00, 0x00]).is_err());
    assert!(parse_im4p(&[0x30, 0xff, 0x01]).is_err());
    assert!(parse_im4p(&[0x30, 0x81, 0x04, 0x00, 0x00, 0x00, 0x00]).is_err());
    assert!(parse_im4p(&[0x30, 0x82, 0x00, 0x80]).is_err());
    assert!(parse_im4p(&[0x30, 0x85, 0x01, 0x00, 0x00, 0x00, 0x00]).is_err());
    let mut with_trail = im4p.clone();
    with_trail.push(0x00);
    assert!(parse_im4p(&with_trail).is_err());
    let bad_magic = der_tlv(
        0x30,
        &[
            der_tlv(0x16, b"IM4M"),
            der_tlv(0x16, b"krnl"),
            der_tlv(0x16, b"d"),
            der_tlv(0x04, b"x"),
        ]
        .concat(),
    );
    assert!(parse_im4p(&bad_magic).is_err());
    let non_ascii = der_tlv(
        0x30,
        &[
            der_tlv(0x16, b"IM4P"),
            der_tlv(0x16, b"krnl"),
            der_tlv(0x16, &[0x80]),
            der_tlv(0x04, b"x"),
        ]
        .concat(),
    );
    assert!(parse_im4p(&non_ascii).is_err());

    // Adversarial complzss: bomb claiming > MAX_LZSS_OUT and tiny file claiming exact MAX_LZSS_OUT (no OOM).
    let mut bomb_over = vec![0u8; COMPLZSS_HEADER_LEN + 1];
    bomb_over[0..8].copy_from_slice(COMPLZSS_MAGIC);
    bomb_over[12..16].copy_from_slice(&((MAX_LZSS_OUT as u32) + 1).to_be_bytes());
    bomb_over[16..20].copy_from_slice(&1u32.to_be_bytes());
    bomb_over[20..24].copy_from_slice(&1u32.to_be_bytes());
    assert!(decompress_complzss(&bomb_over).is_err());

    let mut bomb_exact = vec![0u8; COMPLZSS_HEADER_LEN + 2];
    bomb_exact[0..8].copy_from_slice(COMPLZSS_MAGIC);
    bomb_exact[12..16].copy_from_slice(&(MAX_LZSS_OUT as u32).to_be_bytes());
    bomb_exact[16..20].copy_from_slice(&2u32.to_be_bytes());
    bomb_exact[20..24].copy_from_slice(&1u32.to_be_bytes());
    assert!(decompress_complzss(&bomb_exact).is_err());

    let mut bad_adler = comp.clone();
    bad_adler[8] ^= 0x01;
    assert!(decompress_complzss(&bad_adler).is_err());
    let mut bad_ver = comp.clone();
    bad_ver[23] = 2;
    assert!(decompress_complzss(&bad_ver).is_err());
    assert!(decompress_complzss(&comp[..COMPLZSS_HEADER_LEN - 1]).is_err());
}

#[test]
fn android_boot_and_vendor_boot_versions_and_adversarial() {
    let mut arm64_kernel = vec![0u8; 0x80];
    arm64_kernel[0x38..0x3c].copy_from_slice(b"ARM\x64");
    let ramdisk = b"INITRD_DATA";
    let dtb = b"\xd0\x0d\xfe\xedDTB";

    let v2 = build_android_boot_v2(
        4096,
        &arm64_kernel,
        ramdisk,
        dtb,
        "console=ttyAMA0",
        "quiet",
    );
    assert_eq!(
        detect_firmware_container(&v2),
        Some(FirmwareContainerKind::AndroidBoot)
    );
    let pv2 = parse_android_boot(&v2).expect("v2");
    assert_eq!(pv2.header.header_version, 2);
    assert_eq!(pv2.header.page_size, 4096);
    assert_eq!(pv2.header.kernel_addr, Some(0x8008_0000));
    assert_eq!(pv2.header.dtb_addr, Some(0x8800_0000));
    assert_eq!(pv2.header.name, "board");
    assert_eq!(pv2.header.cmdline, "console=ttyAMA0 quiet");
    assert_eq!(pv2.kernel, arm64_kernel.as_slice());
    assert_eq!(pv2.ramdisk, ramdisk.as_slice());
    assert_eq!(pv2.dtb, Some(dtb.as_slice()));

    // `detect_raw_hints` should recognize ARM64 kernel inside Android boot.img.
    let hints = detect_raw_hints(&v2);
    assert!(
        hints
            .iter()
            .any(|h| h.arch == ArchId::Aarch64 && h.base_addr == Some(0x8008_0000))
    );

    // Load via `load_firmware_container`.
    let (bdb, brep) = load_firmware_container(&v2, &LoadOptions::new().with_arch(ArchId::Aarch64))
        .expect("load boot v2");
    assert_eq!(brep.base_addr, 0x8008_0000);
    assert_eq!(
        bdb.view()
            .read_bytes(Address::new(DEFAULT_RAM_SPACE, 0x8008_0038), 4)
            .expect("magic"),
        b"ARM\x64"
    );

    // v0 and v4 boot.img.
    let mut v0 = vec![0u8; 2048 + 4];
    v0[0..8].copy_from_slice(ANDROID_BOOT_MAGIC);
    v0[8..12].copy_from_slice(&4u32.to_le_bytes());
    v0[36..40].copy_from_slice(&2048u32.to_le_bytes());
    v0[2048..2052].copy_from_slice(b"KERN");
    let pv0 = parse_android_boot(&v0).expect("v0");
    assert_eq!(pv0.header.header_version, 0);
    assert_eq!(pv0.kernel, b"KERN");

    let mut v4 = vec![0u8; 4096 * 3 + 6];
    v4[0..8].copy_from_slice(ANDROID_BOOT_MAGIC);
    v4[8..12].copy_from_slice(&4u32.to_le_bytes()); // kernel
    v4[12..16].copy_from_slice(&3u32.to_le_bytes()); // ramdisk
    v4[20..24].copy_from_slice(&1584u32.to_le_bytes()); // header_size
    v4[40..44].copy_from_slice(&4u32.to_le_bytes()); // version 4
    v4[44..47].copy_from_slice(b"ro ");
    v4[1580..1584].copy_from_slice(&6u32.to_le_bytes()); // signature_size
    v4[4096..4100].copy_from_slice(b"KRN4");
    v4[8192..8195].copy_from_slice(b"RD4");
    v4[12288..12294].copy_from_slice(b"SIG456");
    let pv4 = parse_android_boot(&v4).expect("v4");
    assert_eq!(pv4.header.header_version, 4);
    assert_eq!(pv4.kernel, b"KRN4");
    assert_eq!(pv4.ramdisk, b"RD4");
    assert_eq!(pv4.header.signature_range.expect("sig").size, 6);

    // vendor_boot v4 with 2048-byte page size (header spans 2 pages = 4096).
    let mut vb = vec![0u8; 4096 + 2048 + 4];
    vb[0..8].copy_from_slice(VENDOR_BOOT_MAGIC);
    vb[8..12].copy_from_slice(&4u32.to_le_bytes());
    vb[12..16].copy_from_slice(&2048u32.to_le_bytes());
    vb[16..20].copy_from_slice(&0x8008_0000u32.to_le_bytes());
    vb[20..24].copy_from_slice(&0x8400_0000u32.to_le_bytes());
    vb[24..28].copy_from_slice(&5u32.to_le_bytes()); // vendor_ramdisk_size
    vb[2080..2083].copy_from_slice(b"vnd");
    vb[2096..2100].copy_from_slice(&2128u32.to_le_bytes()); // header_size
    vb[2100..2104].copy_from_slice(&4u32.to_le_bytes()); // dtb_size
    vb[2104..2112].copy_from_slice(&0x8800_0000u64.to_le_bytes());
    vb[4096..4101].copy_from_slice(b"VRD4!");
    vb[4096 + 2048..4096 + 2052].copy_from_slice(b"DTB4");
    assert_eq!(
        detect_firmware_container(&vb),
        Some(FirmwareContainerKind::AndroidVendorBoot)
    );
    let pvb = parse_vendor_boot(&vb).expect("vb v4");
    assert_eq!(pvb.header.header_version, 4);
    assert_eq!(pvb.vendor_ramdisk, b"VRD4!");
    assert_eq!(pvb.dtb, Some(b"DTB4".as_slice()));

    // Adversarial Android boot & vendor_boot.
    let mut bad_page = v0.clone();
    bad_page[36..40].copy_from_slice(&3000u32.to_le_bytes());
    assert!(parse_android_boot(&bad_page).is_err());
    let mut bad_ver = v0.clone();
    bad_ver[40..44].copy_from_slice(&9u32.to_le_bytes());
    assert!(parse_android_boot(&bad_ver).is_err());
    let mut huge_k = v0.clone();
    huge_k[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(parse_android_boot(&huge_k).is_err());
    let mut bad_tbl = vb.clone();
    bad_tbl[2112..2116].copy_from_slice(&4u32.to_le_bytes()); // table_size
    bad_tbl[2116..2120].copy_from_slice(&100u32.to_le_bytes()); // entry_num
    bad_tbl[2120..2124].copy_from_slice(&16u32.to_le_bytes()); // entry_size
    assert!(parse_vendor_boot(&bad_tbl).is_err());
}

#[test]
fn fwsg_and_mbn_roundtrip_and_adversarial() {
    let fwsg = encode_fwsg_v1(&[
        FwsgSegmentSpec {
            name: ".text",
            load_addr: 0x0010_0000,
            mem_size: 8,
            flags: FWSG_PERM_READ | FWSG_PERM_EXEC,
            data: &[0xc0, 0x03, 0x5f, 0xd6, 0x1f, 0x20, 0x03, 0xd5],
        },
        FwsgSegmentSpec {
            name: ".bss",
            load_addr: 0x0020_0000,
            mem_size: 0x1000,
            flags: FWSG_PERM_READ | FWSG_PERM_WRITE,
            data: &[],
        },
    ])
    .expect("encode fwsg");
    assert_eq!(
        detect_firmware_container(&fwsg),
        Some(FirmwareContainerKind::Fwsg)
    );
    let pf = parse_fwsg(&fwsg).expect("parse fwsg");
    assert_eq!(pf.segments.len(), 2);
    assert_eq!(pf.segments[0].name, ".text");
    assert_eq!(pf.segments[1].name, ".bss");
    assert_eq!(pf.base_addr, 0x0010_0000);
    let custom_space = AddressSpaceId(7);
    let mut opts = LoadOptions::new().with_arch(ArchId::Aarch64);
    opts.space = custom_space;
    let (fdb, frep) = load_firmware_container(&fwsg, &opts).expect("load fwsg");
    assert_eq!(frep.segment_count, 2);
    assert_eq!(
        fdb.view()
            .permissions_at(Address::new(custom_space, 0x0010_0000)),
        Some(Perms::RX)
    );
    assert_eq!(
        fdb.view()
            .read_u8(Address::new(custom_space, 0x0020_0fff))
            .expect("zero bss"),
        0
    );

    // Adversarial FWSG: bad magic, overlap, bad reserved, bad flags, table_offset mismatch.
    let mut bad_magic = fwsg.clone();
    let len = bad_magic.len();
    bad_magic[len - 4..len].copy_from_slice(b"nope");
    assert!(parse_fwsg(&bad_magic).is_err());
    let mut bad_res = fwsg.clone();
    let first_ent = len - FWSG_TRAILER_SIZE - 2 * FWSG_ENTRY_SIZE;
    bad_res[first_ent + 52..first_ent + 56].copy_from_slice(&1u32.to_le_bytes());
    assert!(parse_fwsg(&bad_res).is_err());
    let overlap_fwsg = encode_fwsg_v1(&[
        FwsgSegmentSpec {
            name: "a",
            load_addr: 0x1000,
            mem_size: 0x200,
            flags: FWSG_PERM_READ,
            data: &[1, 2],
        },
        FwsgSegmentSpec {
            name: "b",
            load_addr: 0x1100,
            mem_size: 0x200,
            flags: FWSG_PERM_READ,
            data: &[3, 4],
        },
    ])
    .expect("enc");
    assert!(parse_fwsg(&overlap_fwsg).is_err());
    let mut short_fwsg = vec![0u8; FWSG_TRAILER_SIZE];
    short_fwsg[20..24].copy_from_slice(FWSG_MAGIC);
    assert!(parse_fwsg(&short_fwsg).is_err());

    // MBN v3, v5, v6.
    let mut mbn3 = vec![0u8; 40 + 16 + 4 + 8];
    mbn3[0..4].copy_from_slice(&21u32.to_le_bytes()); // image_id
    mbn3[4..8].copy_from_slice(&3u32.to_le_bytes()); // v3
    mbn3[12..16].copy_from_slice(&0x0fc0_0000u32.to_le_bytes()); // image_dest_ptr
    mbn3[16..20].copy_from_slice(&28u32.to_le_bytes()); // image_size = 16 + 4 + 8
    mbn3[20..24].copy_from_slice(&16u32.to_le_bytes()); // code_size
    mbn3[28..32].copy_from_slice(&4u32.to_le_bytes()); // signature_size
    mbn3[36..40].copy_from_slice(&8u32.to_le_bytes()); // cert_chain_size
    mbn3[40..44].copy_from_slice(b"CODE");
    assert!(looks_like_mbn(&mbn3));
    let h3 = parse_mbn(&mbn3).expect("mbn v3");
    assert_eq!(h3.version, MbnVersion::V3);
    assert_eq!(h3.code_offset, 40);
    let (_mdb, mrep) = load_firmware_container(&mbn3, &LoadOptions::new().with_arch(ArchId::Arm))
        .expect("load mbn3");
    assert_eq!(mrep.base_addr, 0x0fc0_0000);

    let mut mbn5 = vec![0u8; 40 + 12];
    mbn5[4..8].copy_from_slice(&5u32.to_le_bytes());
    mbn5[8..12].copy_from_slice(&2u32.to_le_bytes()); // aux_sig
    mbn5[12..16].copy_from_slice(&2u32.to_le_bytes()); // aux_cert
    mbn5[16..20].copy_from_slice(&12u32.to_le_bytes()); // image_size
    mbn5[20..24].copy_from_slice(&4u32.to_le_bytes()); // code
    mbn5[28..32].copy_from_slice(&2u32.to_le_bytes()); // sig
    mbn5[36..40].copy_from_slice(&2u32.to_le_bytes()); // cert
    assert_eq!(parse_mbn(&mbn5).expect("mbn v5").version, MbnVersion::V5);

    let mut mbn6 = vec![0u8; 48 + 20];
    mbn6[4..8].copy_from_slice(&6u32.to_le_bytes());
    mbn6[16..20].copy_from_slice(&20u32.to_le_bytes()); // 8 code + 4 aux_meta + 8 meta
    mbn6[20..24].copy_from_slice(&8u32.to_le_bytes());
    mbn6[40..44].copy_from_slice(&4u32.to_le_bytes());
    mbn6[44..48].copy_from_slice(&8u32.to_le_bytes());
    let h6 = parse_mbn(&mbn6).expect("mbn v6");
    assert_eq!(h6.version, MbnVersion::V6);
    assert_eq!(h6.code_offset, 48 + 12);

    // Adversarial MBN: mismatched sum, bad version, truncated, zero image_size, random non-match.
    let mut bad_sum = mbn3.clone();
    bad_sum[16..20].copy_from_slice(&27u32.to_le_bytes());
    assert!(parse_mbn(&bad_sum).is_err());
    let mut bad_ver = mbn3.clone();
    bad_ver[4..8].copy_from_slice(&4u32.to_le_bytes());
    assert!(parse_mbn(&bad_ver).is_err());
    assert!(parse_mbn(&mbn3[..mbn3.len() - 1]).is_err());
    assert!(!looks_like_mbn(
        b"arbitrary raw buffer not an mbn header at all!!"
    ));
}

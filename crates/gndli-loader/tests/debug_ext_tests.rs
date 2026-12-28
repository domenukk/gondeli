//! Deterministic tests for DWARF v5 `.debug_macro` and Linux `BTF` parsers.

use gndli_core::Endianness;
use gndli_loader::{BTF_MAGIC, BtfKind, DebugMacroEntry, parse_btf, parse_debug_macro};

fn xorshift64(s: &mut u64) -> u64 {
    let mut x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

#[test]
fn debug_macro_v5_parse_and_reject_malformed() {
    let debug_str = b"EXT_CONST 42\0";
    let mut unit = Vec::new();
    // version = 5 (LE)
    unit.extend_from_slice(&5u16.to_le_bytes());
    // flags = 0x02 (debug_line_offset present, 32-bit DWARF)
    unit.push(0x02);
    unit.extend_from_slice(&0x100u32.to_le_bytes());
    // DW_MACRO_start_file (line=0, file=1)
    unit.extend_from_slice(&[0x03, 0, 1]);
    // DW_MACRO_define (line=10, "FOO 1")
    unit.extend_from_slice(&[0x01, 10]);
    unit.extend_from_slice(b"FOO 1\0");
    // DW_MACRO_define_strp (line=12, off=0)
    unit.extend_from_slice(&[0x05, 12]);
    unit.extend_from_slice(&0u32.to_le_bytes());
    // DW_MACRO_undef (line=20, "FOO")
    unit.extend_from_slice(&[0x02, 20]);
    unit.extend_from_slice(b"FOO\0");
    // DW_MACRO_import (off=0x80)
    unit.push(0x07);
    unit.extend_from_slice(&0x80u32.to_le_bytes());
    // DW_MACRO_define_strx (line=30, idx=2)
    unit.extend_from_slice(&[0x0b, 30, 2]);
    // DW_MACRO_end_file
    unit.push(0x04);
    // Terminator
    unit.push(0x00);

    let units = parse_debug_macro(&unit, Some(debug_str), Endianness::Little).expect("parse");
    assert_eq!(units.len(), 1);
    assert_eq!(units[0].header.version, 5);
    assert_eq!(units[0].header.debug_line_offset, Some(0x100));
    assert!(!units[0].header.is_dwarf64);
    assert_eq!(units[0].entries.len(), 7);
    assert_eq!(
        units[0].entries[1],
        DebugMacroEntry::Define {
            line: 10,
            text: Some("FOO 1".to_string()),
            str_offset: None,
        }
    );
    assert_eq!(
        units[0].entries[2],
        DebugMacroEntry::Define {
            line: 12,
            text: Some("EXT_CONST 42".to_string()),
            str_offset: Some(0),
        }
    );
    // Without `.debug_str`, `define_strp` leaves `text = None` and preserves offset.
    let no_str = parse_debug_macro(&unit, None, Endianness::Little).expect("no str");
    assert_eq!(
        no_str[0].entries[2],
        DebugMacroEntry::Define {
            line: 12,
            text: None,
            str_offset: Some(0),
        }
    );

    // Reject version != 5, unknown flags, unterminated unit, unknown opcode.
    let mut bad_ver = unit.clone();
    bad_ver[0] = 4;
    assert!(parse_debug_macro(&bad_ver, None, Endianness::Little).is_err());

    let mut bad_flags = unit.clone();
    bad_flags[2] = 0x80;
    assert!(parse_debug_macro(&bad_flags, None, Endianness::Little).is_err());

    assert!(parse_debug_macro(&unit[..unit.len() - 1], None, Endianness::Little).is_err());

    let bad_op = vec![5, 0, 0, 0x7f, 0x00];
    assert!(parse_debug_macro(&bad_op, None, Endianness::Little).is_err());
    assert!(parse_debug_macro(&[5, 0, 0, 0x00], None, Endianness::Little).is_ok());

    // DWARF v5 supplementary opcodes (0x08 define_sup, 0x0a import_sup).
    let mut sup = vec![5, 0, 0, 0x08, 7];
    sup.extend_from_slice(&0x20u32.to_le_bytes());
    sup.push(0x0a);
    sup.extend_from_slice(&0x40u32.to_le_bytes());
    sup.push(0x00);
    let sup_units = parse_debug_macro(&sup, None, Endianness::Little).expect("sup");
    assert_eq!(
        sup_units[0].entries,
        vec![
            DebugMacroEntry::DefineSup {
                line: 7,
                sup_offset: 0x20,
            },
            DebugMacroEntry::ImportSup { sup_offset: 0x40 },
        ]
    );
}

#[test]
fn btf_parse_le_and_be_and_fuzz() {
    for endian in [Endianness::Little, Endianness::Big] {
        let mut strings = Vec::new();
        strings.push(0); // offset 0 = ""
        let off_u32 = strings.len() as u32;
        strings.extend_from_slice(b"u32\0");
        let off_hdr = strings.len() as u32;
        strings.extend_from_slice(b"hdr\0");
        let off_magic = strings.len() as u32;
        strings.extend_from_slice(b"magic\0");
        let off_flags = strings.len() as u32;
        strings.extend_from_slice(b"flags\0");

        let mut types = Vec::new();
        let p32 = |v: &mut Vec<u8>, x: u32| v.extend_from_slice(&endian.write_u32(x));
        // Type 1: INT "u32" (size=4) + 4B encoding
        p32(&mut types, off_u32);
        p32(&mut types, 1u32 << 24);
        p32(&mut types, 4);
        p32(&mut types, 32); // 32 bits
        // Type 2: STRUCT "hdr" (kflag=1, vlen=2, size=8)
        p32(&mut types, off_hdr);
        p32(&mut types, (1u32 << 31) | (4u32 << 24) | 2);
        p32(&mut types, 8);
        // Member 0: magic: u32 @ bit 0 (bitfield 0)
        p32(&mut types, off_magic);
        p32(&mut types, 1);
        p32(&mut types, 0);
        // Member 1: flags: u32 @ bit 32, bitfield_size=4
        p32(&mut types, off_flags);
        p32(&mut types, 1);
        p32(&mut types, (4u32 << 24) | 32);

        let mut btf = Vec::new();
        btf.extend_from_slice(&endian.write_u16(BTF_MAGIC));
        btf.push(1); // version
        btf.push(0); // flags
        p32(&mut btf, 24); // hdr_len
        p32(&mut btf, 0); // type_off
        p32(&mut btf, types.len() as u32);
        p32(&mut btf, types.len() as u32); // str_off
        p32(&mut btf, strings.len() as u32);
        btf.extend_from_slice(&types);
        btf.extend_from_slice(&strings);

        let img = parse_btf(&btf).expect("parse btf");
        assert_eq!(img.header.endian, endian);
        assert_eq!(img.types.len(), 2);
        assert_eq!(img.types[0].kind, BtfKind::Int);
        assert_eq!(img.types[0].name, "u32");
        assert_eq!(img.types[1].kind, BtfKind::Struct);
        assert_eq!(img.types[1].name, "hdr");
        assert!(img.types[1].kflag);
        assert_eq!(img.types[1].members.len(), 2);
        assert_eq!(img.types[1].members[0].name, "magic");
        assert_eq!(img.types[1].members[1].bit_offset, 32);
        assert_eq!(img.types[1].members[1].bitfield_size, 4);

        // Non-zero reserved info bit and non-NUL strings[0] rejected.
        let mut bad_info = btf.clone();
        let bad_val = (1u32 << 24) | (1u32 << 16);
        bad_info[24 + 4..24 + 8].copy_from_slice(&endian.write_u32(bad_val));
        assert!(parse_btf(&bad_info).is_err());

        let mut bad_str0 = btf.clone();
        let str_idx = 24 + types.len();
        bad_str0[str_idx] = b'x';
        assert!(parse_btf(&bad_str0).is_err());
    }

    // Invalid magic, truncated, unknown kind, and fuzz inputs never panic.
    assert!(parse_btf(&[]).is_err());
    assert!(parse_btf(&[0u8; 24]).is_err());
    let mut seed = 0xfeed_face_cafe_1234u64;
    for _ in 0..200 {
        let len = (xorshift64(&mut seed) as usize) % 128;
        let mut buf = vec![0u8; len.max(4)];
        buf[0..2].copy_from_slice(&BTF_MAGIC.to_le_bytes());
        buf[2] = 1;
        buf[3] = 0;
        for b in &mut buf[4..] {
            *b = (xorshift64(&mut seed) & 0xff) as u8;
        }
        let _r = parse_btf(&buf);
    }
}

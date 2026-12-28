// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-14 tests for the canonical `gndli-core` codecs (`parse_arch`, `parse_endian`,
//! `encode_hex`, `decode_hex`) and the canonical [`ElfAuxvInfo`] program-header parser.

#![forbid(unsafe_code)]

use gndli_core::elf_auxv::{
    AT_BASE, AT_ENTRY, AT_FLAGS, AT_PHDR, AT_PHENT, AT_PHNUM, PT_INTERP, PT_LOAD, PT_PHDR,
};
use gndli_core::{
    ArchId, AuxvPair, CodecError, ElfAuxvInfo, Endianness, decode_hex, decode_hex_bounded,
    encode_hex, parse_arch, parse_endian,
};

#[test]
fn parse_arch_accepts_union_of_frontend_spellings() {
    let cases: &[(&str, ArchId)] = &[
        ("x86", ArchId::X86),
        ("i386", ArchId::X86),
        ("I686", ArchId::X86),
        ("ia32", ArchId::X86),
        ("x86_64", ArchId::X86_64),
        ("x86-64", ArchId::X86_64),
        (" AMD64 ", ArchId::X86_64),
        ("x64", ArchId::X86_64),
        ("arm", ArchId::Arm),
        ("arm32", ArchId::Arm),
        ("armv7", ArchId::Arm),
        ("aarch32", ArchId::Arm),
        ("a32", ArchId::Arm),
        ("thumb", ArchId::Thumb),
        ("thumb2", ArchId::Thumb),
        ("t32", ArchId::Thumb),
        ("aarch64", ArchId::Aarch64),
        ("arm64", ArchId::Aarch64),
        ("a64", ArchId::Aarch64),
        ("riscv32", ArchId::Riscv32),
        ("rv32", ArchId::Riscv32),
        ("riscv64", ArchId::Riscv64),
        ("rv64", ArchId::Riscv64),
        ("mips", ArchId::Mips32),
        ("mips32", ArchId::Mips32),
        ("mips64", ArchId::Mips64),
        ("custom(42)", ArchId::Custom(42)),
        ("Custom( 7 )", ArchId::Custom(7)),
    ];
    for &(raw, want) in cases {
        assert_eq!(parse_arch(raw), Ok(want), "{raw}");
    }
    // Display round-trips through the parser.
    for &(_, arch) in cases {
        assert_eq!(parse_arch(&arch.to_string()), Ok(arch));
    }
    assert_eq!(
        parse_arch("sparc"),
        Err(CodecError::UnknownArch("sparc".to_string()))
    );
    assert_eq!(
        parse_arch("custom(x)"),
        Err(CodecError::InvalidCustomArch("x".to_string()))
    );
}

#[test]
fn parse_endian_accepts_common_spellings() {
    for raw in ["le", "LITTLE", "little-endian", "little_endian"] {
        assert_eq!(parse_endian(raw), Ok(Endianness::Little), "{raw}");
    }
    for raw in ["be", "Big", "big-endian", " big_endian "] {
        assert_eq!(parse_endian(raw), Ok(Endianness::Big), "{raw}");
    }
    assert_eq!(
        parse_endian("middle"),
        Err(CodecError::UnknownEndian("middle".to_string()))
    );
}

#[test]
fn hex_round_trip_whitespace_prefix_and_limits() {
    let bytes: Vec<u8> = (0..=255).collect();
    let hex = encode_hex(&bytes);
    assert_eq!(hex.len(), 512);
    assert!(hex.starts_with("000102") && hex.ends_with("fdfeff"));
    assert_eq!(decode_hex(&hex), Ok(bytes));
    assert_eq!(
        decode_hex("0xDE ad\tBE\nef"),
        Ok(vec![0xde, 0xad, 0xbe, 0xef])
    );
    assert_eq!(decode_hex("  "), Ok(Vec::new()));
    assert_eq!(decode_hex("abc"), Err(CodecError::OddHexLength(3)));
    assert_eq!(decode_hex("zz"), Err(CodecError::InvalidHexByte(b'z')));
    assert_eq!(decode_hex_bounded("0011", 2), Ok(vec![0x00, 0x11]));
    assert_eq!(
        decode_hex_bounded("001122", 2),
        Err(CodecError::HexTooLarge { max: 2 })
    );
}

const EHDR32: usize = 52;
const PHDR32: usize = 32;

/// Big-endian MIPS ELF32 `ET_DYN` image with `PT_PHDR`, `PT_INTERP`, and `PT_LOAD`.
fn elf32_be_dynamic() -> Vec<u8> {
    let interp = b"/lib/ld.so.1\0";
    let nph = 3usize;
    let hdr = EHDR32 + nph * PHDR32;
    let mut buf = vec![0u8; hdr];
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 1;
    buf[5] = 2;
    buf[6] = 1;
    buf[16..18].copy_from_slice(&3u16.to_be_bytes());
    buf[18..20].copy_from_slice(&8u16.to_be_bytes());
    buf[24..28].copy_from_slice(&0x400u32.to_be_bytes());
    buf[28..32].copy_from_slice(&(EHDR32 as u32).to_be_bytes());
    buf[42..44].copy_from_slice(&(PHDR32 as u16).to_be_bytes());
    buf[44..46].copy_from_slice(&(nph as u16).to_be_bytes());
    let total = (hdr + interp.len()) as u32;
    let phdrs: [[u32; 8]; 3] = [
        [
            PT_PHDR,
            EHDR32 as u32,
            EHDR32 as u32,
            0,
            (nph * PHDR32) as u32,
            (nph * PHDR32) as u32,
            4,
            4,
        ],
        [
            PT_INTERP,
            hdr as u32,
            hdr as u32,
            0,
            interp.len() as u32,
            interp.len() as u32,
            4,
            1,
        ],
        [PT_LOAD, 0, 0, 0, total, total + 0x1000, 5, 0x1000],
    ];
    for (i, ph) in phdrs.iter().enumerate() {
        for (j, word) in ph.iter().enumerate() {
            let at = EHDR32 + i * PHDR32 + j * 4;
            buf[at..at + 4].copy_from_slice(&word.to_be_bytes());
        }
    }
    buf.extend_from_slice(interp);
    buf
}

#[test]
fn elf_auxv_info_parses_elf32_be_interp_and_builds_dynamic_auxv() {
    let image = elf32_be_dynamic();
    let info = ElfAuxvInfo::parse(&image).expect("parse");
    assert!(info.is_pie && info.has_interp && !info.is_64 && info.big_endian);
    assert_eq!(info.machine, 8);
    assert_eq!(info.phdr_vaddr, EHDR32 as u64);
    assert_eq!(info.phent, PHDR32 as u64);
    assert_eq!(info.phnum, 3);
    assert_eq!(info.entry, 0x400);
    assert_eq!(info.min_load_vaddr, 0);
    assert_eq!(info.interp_path(&image), Some(&b"/lib/ld.so.1"[..]));
    let phdrs = ElfAuxvInfo::program_headers(&image).expect("phdrs");
    assert_eq!(phdrs[2].p_type, PT_LOAD);
    assert_eq!(phdrs[2].p_flags, 5);
    assert_eq!(phdrs[2].p_memsz, phdrs[2].p_filesz + 0x1000);
    assert_eq!(info.max_load_end, phdrs[2].p_memsz);

    let bias = 0x10_0000;
    let dynamic = info.to_dynamic_auxv_pairs(bias, 0x7700_0000);
    assert_eq!(
        dynamic,
        vec![
            AuxvPair::new(AT_PHDR, bias + EHDR32 as u64),
            AuxvPair::new(AT_PHENT, PHDR32 as u64),
            AuxvPair::new(AT_PHNUM, 3),
            AuxvPair::new(AT_BASE, 0x7700_0000),
            AuxvPair::new(AT_FLAGS, 0),
            AuxvPair::new(AT_ENTRY, bias + 0x400),
        ]
    );
    assert_eq!(info.flags, 0);
    // Legacy pairs keep the historical gndli-emu semantics.
    let legacy = info.to_auxv_pairs(bias);
    assert_eq!(legacy.last(), Some(&(AT_BASE, bias)));

    // Every truncation fails closed instead of panicking.
    for cut in 0..image.len() {
        let parsed = ElfAuxvInfo::parse(&image[..cut]);
        if cut < EHDR32 {
            assert!(parsed.is_none());
        }
        if let Some(p) = parsed
            && p.has_interp
        {
            assert!(p.interp_path(&image[..cut]).is_none() || cut >= image.len() - 1);
        }
    }
    let mut bad = image.clone();
    bad[5] = 9;
    assert!(ElfAuxvInfo::parse(&bad).is_none());
}

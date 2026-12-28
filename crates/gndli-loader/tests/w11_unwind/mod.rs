// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-11 `N-10` tests: `.ARM.exidx`, PE `.pdata` (x64 & ARM64), and `ET_REL` relocations.

use gndli_core::{Address, DEFAULT_RAM_SPACE, Endianness};
use gndli_loader::{
    DiagnosticKind, EXIDX_CANTUNWIND, LoadOptions, load_bytes, parse_arm_exidx,
    parse_pe_pdata_arm64, parse_pe_pdata_x64,
};

use crate::w11_builders::{
    ElfPhdrSpec, ElfSecSpec, PeBuildSpec, PeSecSpec, build_elf32, build_elf64, build_pe,
    push_rel32, push_rela64, push_str, push_sym32, push_sym64, put_u32,
};

// ---------------------------------------------------------------------------
// 6. N-10: .ARM.exidx, PE .pdata (x64 & ARM64), ET_REL static relocations
// ---------------------------------------------------------------------------

fn prel31(from: u32, to: u32) -> u32 {
    let diff = i64::from(to) - i64::from(from);
    (diff as i32 as u32) & 0x7fff_ffff
}

#[test]
fn arm_exidx_parse_and_load_discovery() {
    // Raw parser: negative prel31, inline, CANTUNWIND, reserved bit 31, underflow, trailing bytes.
    let mut raw = Vec::new();
    let push_pair = |v: &mut Vec<u8>, w0: u32, w1: u32, be: bool| {
        if be {
            v.extend_from_slice(&w0.to_be_bytes());
            v.extend_from_slice(&w1.to_be_bytes());
        } else {
            v.extend_from_slice(&w0.to_le_bytes());
            v.extend_from_slice(&w1.to_le_bytes());
        }
    };
    push_pair(&mut raw, prel31(0x2000, 0x1000), 0x80b0_b0b0, false);
    push_pair(&mut raw, prel31(0x2008, 0x1020), 0x80b0_b0b0, false);
    push_pair(&mut raw, 0x8000_0004, EXIDX_CANTUNWIND, false); // reserved bit 31 -> skip
    push_pair(&mut raw, 0x4000_0000, EXIDX_CANTUNWIND, false); // -0x4000_0000 underflow -> skip
    push_pair(&mut raw, prel31(0x2020, 0x1050), EXIDX_CANTUNWIND, false);
    push_pair(&mut raw, prel31(0x2028, 0x1080), EXIDX_CANTUNWIND, false); // sentinel at .text end
    raw.extend_from_slice(&[0xde, 0xad, 0xbe]); // trailing truncated bytes

    let parsed = parse_arm_exidx(&raw, 0x2000, Endianness::Little);
    assert_eq!(parsed.len(), 4);
    assert_eq!(
        (parsed[0].func_va, parsed[0].is_inline, parsed[0].size_hint),
        (0x1000, true, Some(0x20))
    );
    assert_eq!(
        (
            parsed[2].func_va,
            parsed[2].cant_unwind,
            parsed[2].size_hint
        ),
        (0x1050, true, Some(0x30))
    );

    // Big-endian check + positive prel31.
    let mut be = Vec::new();
    push_pair(&mut be, prel31(0x1000, 0x1800), EXIDX_CANTUNWIND, true);
    assert_eq!(
        parse_arm_exidx(&be, 0x1000, Endianness::Big)[0].func_va,
        0x1800
    );

    // Full ELF32 ARM load: PT_LOAD covers [0x1000, 0x3000) RX, .text is [0x1000, 0x1080).
    let mut strtab = vec![0u8];
    let k = push_str(&mut strtab, "known");
    let mut symtab = vec![0u8; 16];
    push_sym32(&mut symtab, k, 1, 2, 1, 0x1000, 0x10);
    let elf = build_elf32(
        2,
        40,
        0x1000, // EM_ARM
        &[ElfPhdrSpec {
            p_type: 1,
            p_flags: 5,
            p_offset: 0x80,
            p_vaddr: 0x1000,
            p_filesz: 0x100,
            p_memsz: 0x2000,
        }],
        &[
            ElfSecSpec {
                name: ".text",
                sh_type: 1,
                sh_flags: 6,
                sh_addr: 0x1000,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 0x80,
                sh_entsize: 0,
                data: vec![0; 0x80],
            },
            ElfSecSpec {
                name: ".ARM.exidx",
                sh_type: 0x7000_0001,
                sh_flags: 2,
                sh_addr: 0x2000,
                sh_link: 1,
                sh_info: 0,
                sh_addralign: 4,
                sh_entsize: 8,
                data: raw,
            },
            ElfSecSpec {
                name: ".strtab",
                sh_type: 3,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 1,
                sh_entsize: 0,
                data: strtab,
            },
            ElfSecSpec {
                name: ".symtab",
                sh_type: 2,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 3,
                sh_info: 1,
                sh_addralign: 4,
                sh_entsize: 16,
                data: symtab,
            },
        ],
    );
    let (db, _rep) = load_bytes(&elf, &LoadOptions::new()).expect("load arm exidx");
    let v = db.view();
    assert_eq!(
        v.function_at(Address::new(DEFAULT_RAM_SPACE, 0x1000))
            .unwrap()
            .name,
        "known"
    );
    let f20 = v
        .function_at(Address::new(DEFAULT_RAM_SPACE, 0x1020))
        .expect("sub_1020");
    assert_eq!((f20.name.as_str(), f20.size), ("sub_1020", Some(0x30)));
    let f50 = v
        .function_at(Address::new(DEFAULT_RAM_SPACE, 0x1050))
        .expect("sub_1050");
    assert_eq!((f50.name.as_str(), f50.size), ("sub_1050", Some(0x30)));
    assert!(
        v.function_at(Address::new(DEFAULT_RAM_SPACE, 0x1080))
            .is_none(),
        "sentinel skipped"
    );
}

#[test]
fn pe_pdata_x64_and_arm64_discovery() {
    // x64: entry at 0x1000 (not clobbered), 0x1020..0x1050, chained 0x1060..0x1070 (skipped),
    // inverted 0x1090..0x1080 (skipped), oversized 0x10a0..0x9000 (clamped to .text end 0x1100).
    let mut xdata = vec![0u8; 0x20];
    xdata[0] = 1 | (0x04 << 3); // version 1, UNW_FLAG_CHAININFO
    let mut pdata = Vec::new();
    for (b, e, u) in [
        (0x1000u32, 0x1010u32, 0u32),
        (0x1020, 0x1050, 0),
        (0x1060, 0x1070, 0x2000),
        (0x1090, 0x1080, 0),
        (0x10a0, 0x9000, 0),
        (0, 0, 0),
    ] {
        pdata.extend_from_slice(&b.to_le_bytes());
        pdata.extend_from_slice(&e.to_le_bytes());
        pdata.extend_from_slice(&u.to_le_bytes());
    }
    pdata.extend_from_slice(&[0xff, 0xff]); // truncated tail
    assert_eq!(parse_pe_pdata_x64(&pdata).len(), 4);

    let base = 0x1_4000_0000u64;
    let pe_x64 = build_pe(&PeBuildSpec {
        is_64: true,
        machine: 0x8664,
        image_base: base,
        entry_rva: 0x1000,
        import_dir: (0, 0),
        exc_dir: (0x3000, pdata.len() as u32),
        sec_dir: (0, 0),
        sections: vec![
            PeSecSpec {
                name: ".text",
                rva: 0x1000,
                vsize: 0x100,
                chars: 0x6000_0020,
                data: vec![0xc3; 0x100],
            },
            PeSecSpec {
                name: ".xdata",
                rva: 0x2000,
                vsize: 0x20,
                chars: 0x4000_0040,
                data: xdata,
            },
            PeSecSpec {
                name: ".pdata",
                rva: 0x3000,
                vsize: pdata.len() as u32,
                chars: 0x4000_0040,
                data: pdata,
            },
        ],
    });
    let (db, _) = load_bytes(&pe_x64, &LoadOptions::new()).expect("load pe x64");
    let v = db.view();
    assert_eq!(
        v.function_at(Address::new(DEFAULT_RAM_SPACE, base + 0x1000))
            .unwrap()
            .name,
        "_start"
    );
    assert_eq!(
        v.function_at(Address::new(DEFAULT_RAM_SPACE, base + 0x1020))
            .unwrap()
            .size,
        Some(0x30)
    );
    assert!(
        v.function_at(Address::new(DEFAULT_RAM_SPACE, base + 0x1060))
            .is_none(),
        "chained skipped"
    );
    assert_eq!(
        v.function_at(Address::new(DEFAULT_RAM_SPACE, base + 0x10a0))
            .unwrap()
            .size,
        Some(0x60)
    );

    // ARM64: flag=1 packed (6 words = 24 B), flag=0 .xdata (10 words = 40 B), flag=2 fragment,
    // flag=3 reserved, unaligned begin_rva.
    let mut axdata = vec![0u8; 8];
    put_u32(&mut axdata, 0, 10); // 10 * 4 = 40 bytes
    let mut apdata = Vec::new();
    for (b, u) in [
        (0x1020u32, (6u32 << 2) | 1),
        (0x1060, 0x2000),
        (0x10a0, (4u32 << 2) | 2),
        (0x10c0, 3),
        (0x10d2, (2u32 << 2) | 1),
    ] {
        apdata.extend_from_slice(&b.to_le_bytes());
        apdata.extend_from_slice(&u.to_le_bytes());
    }
    let parsed_a = parse_pe_pdata_arm64(&apdata);
    assert_eq!(parsed_a.len(), 3);
    assert!(parsed_a[2].is_fragment);

    let pe_a64 = build_pe(&PeBuildSpec {
        is_64: true,
        machine: 0xaa64,
        image_base: base,
        entry_rva: 0x1000,
        import_dir: (0, 0),
        exc_dir: (0x3000, apdata.len() as u32),
        sec_dir: (0, 0),
        sections: vec![
            PeSecSpec {
                name: ".text",
                rva: 0x1000,
                vsize: 0x100,
                chars: 0x6000_0020,
                data: vec![0; 0x100],
            },
            PeSecSpec {
                name: ".xdata",
                rva: 0x2000,
                vsize: 8,
                chars: 0x4000_0040,
                data: axdata,
            },
            PeSecSpec {
                name: ".pdata",
                rva: 0x3000,
                vsize: apdata.len() as u32,
                chars: 0x4000_0040,
                data: apdata,
            },
        ],
    });
    let (adb, _) = load_bytes(&pe_a64, &LoadOptions::new()).expect("load pe a64");
    let av = adb.view();
    assert_eq!(
        av.function_at(Address::new(DEFAULT_RAM_SPACE, base + 0x1020))
            .unwrap()
            .size,
        Some(24)
    );
    assert_eq!(
        av.function_at(Address::new(DEFAULT_RAM_SPACE, base + 0x1060))
            .unwrap()
            .size,
        Some(40)
    );
    assert!(
        av.function_at(Address::new(DEFAULT_RAM_SPACE, base + 0x10a0))
            .is_none()
    );
}

fn build_et_rel64(machine: u16, relas: &[(u64, u32, u32, i64)], text_len: usize) -> Vec<u8> {
    let mut strtab = vec![0u8];
    let s_fn = push_str(&mut strtab, "target_fn");
    let s_ext = push_str(&mut strtab, "ext_fn");
    let mut symtab = vec![0u8; 24];
    push_sym64(&mut symtab, 0, 0, 3, 2, 0, 0); // idx 1: unnamed STT_SECTION -> .rodata (0x2000)
    push_sym64(&mut symtab, s_fn, 1, 2, 1, 0x40, 8); // idx 2: target_fn -> 0x1040
    push_sym64(&mut symtab, s_ext, 1, 2, 0, 0, 0); // idx 3: undefined external
    let mut rela = Vec::new();
    for &(o, s, t, a) in relas {
        push_rela64(&mut rela, o, s, t, a);
    }
    build_elf64(
        1,
        machine,
        0,
        &[],
        &[
            ElfSecSpec {
                name: ".text",
                sh_type: 1,
                sh_flags: 6,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 16,
                sh_entsize: 0,
                data: vec![0xee; text_len],
            },
            ElfSecSpec {
                name: ".rodata",
                sh_type: 1,
                sh_flags: 2,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 16,
                sh_entsize: 0,
                data: vec![0; 0x40],
            },
            ElfSecSpec {
                name: ".strtab",
                sh_type: 3,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 1,
                sh_entsize: 0,
                data: strtab,
            },
            ElfSecSpec {
                name: ".symtab",
                sh_type: 2,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 3,
                sh_info: 2,
                sh_addralign: 8,
                sh_entsize: 24,
                data: symtab,
            },
            ElfSecSpec {
                name: ".rela.text",
                sh_type: 4,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 4,
                sh_info: 1,
                sh_addralign: 8,
                sh_entsize: 24,
                data: rela,
            },
        ],
    )
}

#[test]
fn et_rel_static_relocations_all_arches_and_overflow() {
    let a = |off: u64| Address::new(DEFAULT_RAM_SPACE, off);

    // x86_64: 64, PC32, PLT32, 32, 32S, plus undefined external (left untouched in strict mode).
    let x = build_et_rel64(
        62,
        &[
            (0x00, 1, 1, 0x10), // R_X86_64_64: .rodata(0x2000) + 0x10 = 0x2010
            (0x08, 2, 2, -4),   // R_X86_64_PC32: 0x1040 - 4 - 0x1008 = 0x34
            (0x0c, 2, 4, -4),   // R_X86_64_PLT32: 0x1040 - 4 - 0x100c = 0x30
            (0x10, 1, 10, 8),   // R_X86_64_32: 0x2008
            (0x14, 1, 11, -8),  // R_X86_64_32S: 0x1ff8
            (0x18, 3, 4, -4),   // undefined ext_fn -> untouched (0xeeee_eeee)
        ],
        0x80,
    );
    let (db, _) = load_bytes(&x, &LoadOptions::new().with_strict_relocs(true)).expect("x64 rel");
    let v = db.view();
    assert_eq!(v.read_u64(a(0x1000)).unwrap(), 0x2010);
    assert_eq!(v.read_u32(a(0x1008)).unwrap(), 0x34);
    assert_eq!(v.read_u32(a(0x100c)).unwrap(), 0x30);
    assert_eq!(v.read_u32(a(0x1010)).unwrap(), 0x2008);
    assert_eq!(v.read_u32(a(0x1014)).unwrap(), 0x1ff8);
    assert_eq!(v.read_u32(a(0x1018)).unwrap(), 0xeeee_eeee);

    // Overflow & OOB slot rejected in strict mode, warned in non-strict mode.
    let x_ovf = build_et_rel64(62, &[(0x00, 1, 10, 0x1_0000_0000)], 0x80);
    assert!(load_bytes(&x_ovf, &LoadOptions::new().with_strict_relocs(true)).is_err());
    let (_, rep) = load_bytes(&x_ovf, &LoadOptions::new()).expect("warn");
    assert!(
        rep.diagnostics
            .iter()
            .any(|d| d.kind == DiagnosticKind::UnsupportedRelocation)
    );
    let x_oob = build_et_rel64(62, &[(0x7c, 1, 1, 0)], 0x80); // 8-byte write at 0x7c exceeds 0x80
    assert!(load_bytes(&x_oob, &LoadOptions::new().with_strict_relocs(true)).is_err());

    // AArch64: ABS64 (257), PREL32 (261).
    let a64 = build_et_rel64(183, &[(0x00, 1, 257, 4), (0x08, 1, 261, 0)], 0x80);
    let (adb, _) = load_bytes(&a64, &LoadOptions::new().with_strict_relocs(true)).expect("a64");
    assert_eq!(adb.view().read_u64(a(0x1000)).unwrap(), 0x2004);
    assert_eq!(
        adb.view().read_u32(a(0x1008)).unwrap(),
        (0x2000 - 0x1008) as u32
    );

    // RISC-V 64: R_RISCV_64 (2), R_RISCV_32 (1).
    let rv = build_et_rel64(243, &[(0x00, 2, 2, 0), (0x08, 1, 1, 0x10)], 0x80);
    let (rdb, _) = load_bytes(&rv, &LoadOptions::new().with_strict_relocs(true)).expect("rv");
    assert_eq!(rdb.view().read_u64(a(0x1000)).unwrap(), 0x1040);
    assert_eq!(rdb.view().read_u32(a(0x1008)).unwrap(), 0x2010);

    // ARM32 SHT_REL (implicit addend): R_ARM_ABS32 (2) with Thumb STT_FUNC, R_ARM_REL32 (3).
    let mut text = vec![0u8; 0x40];
    put_u32(&mut text, 0, 0); // implicit addend 0
    put_u32(&mut text, 4, (-4i32) as u32); // implicit addend -4
    put_u32(&mut text, 8, 0); // implicit addend 0 (odd data symbol)
    let mut strtab = vec![0u8];
    let st = push_str(&mut strtab, "thumb_fn");
    let sd = push_str(&mut strtab, "odd_byte");
    let mut symtab = vec![0u8; 16];
    push_sym32(&mut symtab, st, 1, 2, 1, 0x21, 8); // Thumb bit set -> 0x1020 | 1
    push_sym32(&mut symtab, sd, 1, 1, 1, 0x31, 1); // STT_OBJECT at odd address 0x1031
    let mut rel = Vec::new();
    push_rel32(&mut rel, 0, 1, 2); // R_ARM_ABS32 -> 0x1021
    push_rel32(&mut rel, 4, 1, 3); // R_ARM_REL32 -> ((0x1020 - 4) | 1) - 0x1004 = 0x19
    push_rel32(&mut rel, 8, 2, 2); // R_ARM_ABS32 -> 0x1031 (data, keep odd target_addr!)
    let arm = build_elf32(
        1,
        40,
        0,
        &[],
        &[
            ElfSecSpec {
                name: ".text",
                sh_type: 1,
                sh_flags: 6,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 4,
                sh_entsize: 0,
                data: text,
            },
            ElfSecSpec {
                name: ".strtab",
                sh_type: 3,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 1,
                sh_entsize: 0,
                data: strtab,
            },
            ElfSecSpec {
                name: ".symtab",
                sh_type: 2,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 2,
                sh_info: 1,
                sh_addralign: 4,
                sh_entsize: 16,
                data: symtab,
            },
            ElfSecSpec {
                name: ".rel.text",
                sh_type: 9,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 3,
                sh_info: 1,
                sh_addralign: 4,
                sh_entsize: 8,
                data: rel,
            },
        ],
    );
    let (armdb, _) = load_bytes(&arm, &LoadOptions::new().with_strict_relocs(true)).expect("arm");
    assert_eq!(armdb.view().read_u32(a(0x1000)).unwrap(), 0x1021);
    assert_eq!(armdb.view().read_u32(a(0x1004)).unwrap(), 0x19);
    let armv = armdb.view();
    let r0 = armv.relocations().find(|r| r.addr == a(0x1000)).unwrap();
    assert_eq!(r0.target_addr, Some(a(0x1020)));
    assert_eq!(armv.read_u32(a(0x1008)).unwrap(), 0x1031);
    let r2 = armv.relocations().find(|r| r.addr == a(0x1008)).unwrap();
    assert_eq!(r2.target_addr, Some(a(0x1031)));
}

#[test]
fn et_rel_32s_prel32_overflow_non_alloc_and_et_dyn_relative() {
    // R_X86_64_32S overflow (0x2000 + 0x7fff_f000 > i32::MAX) & R_AARCH64_PREL32 overflow.
    let x_32s = build_et_rel64(62, &[(0x00, 1, 11, 0x7fff_f000)], 0x80);
    assert!(load_bytes(&x_32s, &LoadOptions::new().with_strict_relocs(true)).is_err());
    // High-canonical kernel-model R_X86_64_32S (0xffff_ffff_8000_2000 -> 0x8000_2000).
    let x_kern = build_et_rel64(62, &[(0x00, 1, 11, 0)], 0x80);
    let (kdb, _) = load_bytes(
        &x_kern,
        &LoadOptions::new()
            .with_base_addr(0xffff_ffff_8000_1000)
            .with_strict_relocs(true),
    )
    .expect("kernel 32S");
    assert_eq!(
        kdb.view()
            .read_u32(Address::new(DEFAULT_RAM_SPACE, 0xffff_ffff_8000_1000))
            .unwrap(),
        0x8000_2000
    );
    let a_ovf = build_et_rel64(183, &[(0x00, 1, 261, 0x1_0000_0000)], 0x80);
    assert!(load_bytes(&a_ovf, &LoadOptions::new().with_strict_relocs(true)).is_err());

    // Non-SHF_ALLOC section relocation is ignored for memory patching even under strict_relocs.
    let mut symtab = vec![0u8; 24];
    push_sym64(&mut symtab, 0, 0, 3, 1, 0, 0);
    let mut rela = Vec::new();
    push_rela64(&mut rela, 0, 1, 1, 0);
    let non_alloc = build_elf64(
        1,
        62,
        0,
        &[],
        &[
            ElfSecSpec {
                name: ".text",
                sh_type: 1,
                sh_flags: 6,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 16,
                sh_entsize: 0,
                data: vec![0xc3; 0x20],
            },
            ElfSecSpec {
                name: ".comment",
                sh_type: 1,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 1,
                sh_entsize: 0,
                data: vec![0; 0x10],
            },
            ElfSecSpec {
                name: ".strtab",
                sh_type: 3,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 1,
                sh_entsize: 0,
                data: vec![0],
            },
            ElfSecSpec {
                name: ".symtab",
                sh_type: 2,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 3,
                sh_info: 2,
                sh_addralign: 8,
                sh_entsize: 24,
                data: symtab,
            },
            ElfSecSpec {
                name: ".rela.comment",
                sh_type: 4,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 4,
                sh_info: 2,
                sh_addralign: 8,
                sh_entsize: 24,
                data: rela,
            },
        ],
    );
    let (_db, _rep) =
        load_bytes(&non_alloc, &LoadOptions::new().with_strict_relocs(true)).expect("non-alloc");

    // Existing R_X86_64_RELATIVE (8) on ET_DYN remains intact when rebased.
    let mut dyn_rela = Vec::new();
    push_rela64(&mut dyn_rela, 0x1000, 0, 8, 0x1020);
    let dyn_elf = build_elf64(
        3,
        62,
        0,
        &[ElfPhdrSpec {
            p_type: 1,
            p_flags: 6,
            p_offset: 0x80,
            p_vaddr: 0x1000,
            p_filesz: 0x40,
            p_memsz: 0x40,
        }],
        &[
            ElfSecSpec {
                name: ".data",
                sh_type: 1,
                sh_flags: 3,
                sh_addr: 0x1000,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 0x80,
                sh_entsize: 0,
                data: vec![0; 0x40],
            },
            ElfSecSpec {
                name: ".rela.dyn",
                sh_type: 4,
                sh_flags: 2,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 8,
                sh_entsize: 24,
                data: dyn_rela,
            },
        ],
    );
    let (ddb, _) = load_bytes(
        &dyn_elf,
        &LoadOptions::new()
            .with_base_addr(0x50_1000)
            .with_strict_relocs(true),
    )
    .expect("et_dyn");
    assert_eq!(
        ddb.view()
            .read_u64(Address::new(DEFAULT_RAM_SPACE, 0x50_1000))
            .unwrap(),
        0x50_1020
    );
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-11 audit regression tests (`#1320`) for `N-03` and `N-10` (`M1`–`M4`, `m1`–`m6`).

use gndli_core::{Address, DEFAULT_RAM_SPACE, Endianness, SymbolKind};
use gndli_loader::{
    ARM_TMODE_MASK, ARM_TMODE_THUMB, DiagnosticKind, EXIDX_CANTUNWIND, LoadOptions, LoaderError,
    demangle_symbol, extract_elf_build_id, extract_elf_gnu_debuglink, extract_elf_symbol_versions,
    load_bytes, parse_arm_exidx, parse_macho_function_starts,
};

use crate::w11_builders::{
    ElfPhdrSpec, ElfSecSpec, PeBuildSpec, PeSecSpec, build_elf32, build_elf64, build_macho64,
    build_pe, encode_uleb128, push_rela64, push_str, push_sym64, put_u16, put_u32,
};

fn sec(name: &'static str, sh_type: u32, sh_flags: u64, sh_addr: u64, data: Vec<u8>) -> ElfSecSpec {
    ElfSecSpec {
        name,
        sh_type,
        sh_flags,
        sh_addr,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 8,
        sh_entsize: 0,
        data,
    }
}

fn sec_linked(
    name: &'static str,
    sh_type: u32,
    link: u32,
    info: u32,
    entsize: u64,
    data: Vec<u8>,
) -> ElfSecSpec {
    ElfSecSpec {
        name,
        sh_type,
        sh_flags: 0,
        sh_addr: 0,
        sh_link: link,
        sh_info: info,
        sh_addralign: 8,
        sh_entsize: entsize,
        data,
    }
}

fn prel31(from: u32, to: u32) -> u32 {
    ((i64::from(to) - i64::from(from)) as i32 as u32) & 0x7fff_ffff
}

#[test]
fn m1_pe_import_thunk_and_string_budget_caps() {
    // M1a: 64 descriptors all sharing one 4,096-entry duplicate-ordinal ILT (262,144 > 200,000).
    let n_desc = 64usize;
    let n_thunks = 4_096usize;
    let desc_bytes = (n_desc + 1) * 20;
    let ilt_off = desc_bytes.div_ceil(16) * 16;
    let name_off = ilt_off + (n_thunks + 1) * 4;
    let mut idata = vec![0u8; name_off + 16];
    let rva = 0x2000u32;
    for i in 0..n_desc {
        let b = i * 20;
        put_u32(&mut idata, b, rva + ilt_off as u32);
        put_u32(&mut idata, b + 12, rva + name_off as u32);
        put_u32(&mut idata, b + 16, 0); // same IAT=0 -> all dedup to 1 entry
    }
    for t in 0..n_thunks {
        put_u32(&mut idata, ilt_off + t * 4, 0x8000_0001);
    }
    idata[name_off..name_off + 6].copy_from_slice(b"a.dll\0");
    let pe_dup = build_pe(&PeBuildSpec {
        is_64: false,
        machine: 0x014c,
        image_base: 0x40_0000,
        entry_rva: 0x1000,
        import_dir: (rva, desc_bytes as u32),
        exc_dir: (0, 0),
        sec_dir: (0, 0),
        sections: vec![
            PeSecSpec {
                name: ".text",
                rva: 0x1000,
                vsize: 0x10,
                chars: 0x6000_0020,
                data: vec![0xc3; 0x10],
            },
            PeSecSpec {
                name: ".idata",
                rva,
                vsize: idata.len() as u32,
                chars: 0xc000_0040,
                data: idata,
            },
        ],
    });
    let (db, rep) = load_bytes(&pe_dup, &LoadOptions::new()).expect("load dup pe");
    let imp_cnt = db
        .view()
        .symbols()
        .filter(|s| s.kind == SymbolKind::Import)
        .count();
    assert_eq!(imp_cnt, 1);
    assert!(
        rep.diagnostics
            .iter()
            .any(|d| d.message.contains("PE import limit"))
    );

    // M1b: 3,000 distinct IAT slots sharing one 4,000-B DLL name + 4,000-B hint/name (~24 MB > 16 MiB).
    let slots = 3_000usize;
    let ilt = 0x40usize;
    let dll_off = ilt + (slots + 1) * 4;
    let hn_off = dll_off + 4_001;
    let mut big_id = vec![0u8; hn_off + 2 + 4_001];
    put_u32(&mut big_id, 0, rva + ilt as u32);
    put_u32(&mut big_id, 12, rva + dll_off as u32);
    put_u32(&mut big_id, 16, rva + ilt as u32);
    for t in 0..slots {
        put_u32(&mut big_id, ilt + t * 4, rva + hn_off as u32);
    }
    big_id[dll_off..dll_off + 4_000].fill(b'D');
    big_id[hn_off + 2..hn_off + 2 + 4_000].fill(b'F');
    let pe_big = build_pe(&PeBuildSpec {
        is_64: false,
        machine: 0x014c,
        image_base: 0x40_0000,
        entry_rva: 0x1000,
        import_dir: (rva, 40),
        exc_dir: (0, 0),
        sec_dir: (0, 0),
        sections: vec![
            PeSecSpec {
                name: ".text",
                rva: 0x1000,
                vsize: 0x10,
                chars: 0x6000_0020,
                data: vec![0xc3; 0x10],
            },
            PeSecSpec {
                name: ".idata",
                rva,
                vsize: big_id.len() as u32,
                chars: 0xc000_0040,
                data: big_id,
            },
        ],
    });
    let (bdb, brep) = load_bytes(&pe_big, &LoadOptions::new()).expect("load big pe");
    let total_bytes: usize = bdb
        .view()
        .symbols()
        .filter(|s| s.kind == SymbolKind::Import)
        .map(|s| s.name.len())
        .sum();
    assert!(total_bytes <= 16 * 1024 * 1024, "got {total_bytes}");
    assert!(
        brep.diagnostics
            .iter()
            .any(|d| d.message.contains("string budget"))
    );
}

#[test]
fn m1c_elf_symbol_versions_name_and_total_byte_caps() {
    let mut dynstr = vec![0u8];
    let too_long = "X".repeat(5_000);
    let ok_long = "Y".repeat(4_000);
    let s_too = push_str(&mut dynstr, &too_long);
    let s_ok = push_str(&mut dynstr, &ok_long);
    let s_lib = push_str(&mut dynstr, "libc.so.6");
    let s_ver = push_str(&mut dynstr, "V1");

    let count = 5_000usize; // 5,000 * ~4,011 B > 16 MiB
    let mut dynsym = vec![0u8; 24];
    let mut versym = vec![0u8, 0];
    push_sym64(&mut dynsym, s_too, 1, 2, 0, 0, 0);
    versym.extend_from_slice(&2u16.to_le_bytes());
    for _ in 0..count {
        push_sym64(&mut dynsym, s_ok, 1, 2, 0, 0, 0);
        versym.extend_from_slice(&2u16.to_le_bytes());
    }
    let mut verneed = vec![0u8; 32];
    put_u16(&mut verneed, 0, 1);
    put_u16(&mut verneed, 2, 1);
    put_u32(&mut verneed, 4, s_lib);
    put_u32(&mut verneed, 8, 16);
    put_u16(&mut verneed, 22, 2);
    put_u32(&mut verneed, 24, s_ver);

    let elf = build_elf64(
        3,
        62,
        0,
        &[],
        &[
            sec(".dynstr", 3, 2, 0, dynstr),
            sec_linked(".dynsym", 11, 1, 1, 24, dynsym),
            sec_linked(".gnu.version", 0x6fff_ffff, 2, 0, 2, versym),
            sec_linked(".gnu.version_r", 0x6fff_fffe, 1, 1, 0, verneed),
        ],
    );
    let vers = extract_elf_symbol_versions(&elf).expect("vers");
    assert!(vers.iter().all(|v| v.symbol.len() <= 4_096));
    assert!(vers.len() < count);
    let total: usize = vers
        .iter()
        .map(|v| v.symbol.len() + v.version.len() + v.file.as_ref().map_or(0, String::len))
        .sum();
    assert!(total <= 16 * 1024 * 1024, "got {total}");
}

#[test]
fn m2_m3_arm_exidx_thumb_masking_adjacent_sections_and_many_paints() {
    // M3: 0x1000 (ARM) -> 0x1021 (Thumb) -> 0x1040 (ARM) -> 0x1041 (same normalized VA).
    let mut raw = Vec::new();
    for (i, target) in [0x1000u32, 0x1021, 0x1040, 0x1041].into_iter().enumerate() {
        let from = 0x3000u32 + (i as u32) * 8;
        raw.extend_from_slice(&prel31(from, target).to_le_bytes());
        raw.extend_from_slice(&0x80b0_b0b0u32.to_le_bytes());
    }
    let parsed = parse_arm_exidx(&raw, 0x3000, Endianness::Little);
    assert_eq!(parsed[0].size_hint, Some(0x20));
    assert_eq!(parsed[1].size_hint, Some(0x20));
    assert_eq!(parsed[2].size_hint, None);
    assert_eq!(parsed[3].size_hint, None);

    // Full load with adjacent .text [0x1000, 0x1040) and .text.startup [0x1040, 0x1080):
    // sub_1020 must NOT be dropped (M3), and entry at 0x1020 must not cross 0x1040 (M2).
    let mut ex2 = Vec::new();
    for (i, target) in [0x1000u32, 0x1021, 0x1060].into_iter().enumerate() {
        let from = 0x3000u32 + (i as u32) * 8;
        ex2.extend_from_slice(&prel31(from, target).to_le_bytes());
        ex2.extend_from_slice(&EXIDX_CANTUNWIND.to_le_bytes());
    }
    let mut text_sec = sec(".text", 1, 6, 0x1000, vec![0; 0x40]);
    text_sec.sh_addralign = 0x80;
    let mut startup_sec = sec(".text.startup", 1, 6, 0x1040, vec![0; 0x40]);
    startup_sec.sh_addralign = 4;
    let mut ex_sec = sec_linked(".ARM.exidx", 0x7000_0001, 1, 0, 8, ex2);
    ex_sec.sh_addr = 0x3000;
    let elf = build_elf32(
        2,
        40,
        0,
        &[ElfPhdrSpec {
            p_type: 1,
            p_flags: 5,
            p_offset: 0x80,
            p_vaddr: 0x1000,
            p_filesz: 0x80,
            p_memsz: 0x3000,
        }],
        &[text_sec, startup_sec, ex_sec],
    );
    let (db, _) = load_bytes(&elf, &LoadOptions::new()).expect("load arm");
    let v = db.view();
    let a = |o| Address::new(DEFAULT_RAM_SPACE, o);
    assert_eq!(v.function_at(a(0x1000)).unwrap().size, Some(0x20));
    let f20 = v
        .function_at(a(0x1020))
        .expect("sub_1020 must not be dropped");
    assert_eq!(f20.size, Some(0x20), "clamped to .text end 0x1040");
    assert!(
        v.context_paints_at(a(0x1020))
            .iter()
            .any(|p| p.mask == ARM_TMODE_MASK && p.value == ARM_TMODE_THUMB)
    );
    assert!(v.function_at(a(0x1060)).is_some());

    // M2: 2,000 odd-Thumb entries run quickly with O(log N) painted_ranges.
    let n = 2_000u32;
    let mut many = Vec::with_capacity((n as usize) * 8);
    let ex_va = 0x10_000u32;
    for i in 0..n {
        let target = 0x1000 + i * 2 + 1;
        many.extend_from_slice(&prel31(ex_va + i * 8, target).to_le_bytes());
        many.extend_from_slice(&0x80b0_b0b0u32.to_le_bytes());
    }
    let mut t_big = sec(".text", 1, 6, 0x1000, vec![0; (n as usize) * 2 + 16]);
    t_big.sh_addralign = 0x80;
    let mut ex_big = sec_linked(".ARM.exidx", 0x7000_0001, 1, 0, 8, many);
    ex_big.sh_addr = u64::from(ex_va);
    let elf_big = build_elf32(
        2,
        40,
        0,
        &[ElfPhdrSpec {
            p_type: 1,
            p_flags: 5,
            p_offset: 0x80,
            p_vaddr: 0x1000,
            p_filesz: 0x1000,
            p_memsz: 0x20_000,
        }],
        &[t_big, ex_big],
    );
    let (mdb, _) = load_bytes(&elf_big, &LoadOptions::new()).expect("load many");
    assert_eq!(mdb.view().functions().count(), n as usize);
}

#[test]
fn m4_and_minor4_et_rel_cross_section_zero_sized_and_nonzero_sh_addr() {
    // M4: .text (0x10 @ 0x1000), .data (0x10 @ 0x2000, 0x55); .rela.text r_offset = 0x1000.
    let mut symtab = vec![0u8; 24];
    push_sym64(&mut symtab, 0, 0, 3, 1, 0, 0); // idx 1: .text
    let mut rela = Vec::new();
    push_rela64(&mut rela, 0x1000, 1, 1, 0x42); // R_X86_64_64 targeting .data via overflowed r_offset!
    let elf = build_elf64(
        1,
        62,
        0,
        &[],
        &[
            sec(".text", 1, 6, 0, vec![0x90; 0x10]),
            sec(".data", 1, 3, 0, vec![0x55; 0x10]),
            sec(".strtab", 3, 0, 0, vec![0]),
            sec_linked(".symtab", 2, 3, 2, 24, symtab),
            sec_linked(".rela.text", 4, 4, 1, 24, rela),
        ],
    );
    assert!(load_bytes(&elf, &LoadOptions::new().with_strict_relocs(true)).is_err());
    let (db, rep) = load_bytes(&elf, &LoadOptions::new()).expect("non-strict");
    assert!(
        rep.diagnostics
            .iter()
            .any(|d| d.kind == DiagnosticKind::UnsupportedRelocation)
    );
    assert_eq!(
        db.view()
            .read_u64(Address::new(DEFAULT_RAM_SPACE, 0x2000))
            .unwrap(),
        0x5555_5555_5555_5555
    );

    // m4a: symbol in zero-sized SHF_ALLOC section stays untouched (not patched to 0).
    let mut strtab = vec![0u8];
    let s_empty = push_str(&mut strtab, "empty_sym");
    let mut st2 = vec![0u8; 24];
    push_sym64(&mut st2, s_empty, 1, 1, 2, 0, 0);
    let mut r2 = Vec::new();
    push_rela64(&mut r2, 0, 1, 1, 0);
    let elf_zero = build_elf64(
        1,
        62,
        0,
        &[],
        &[
            sec(".text", 1, 6, 0, vec![0xee; 0x10]),
            sec(".empty", 1, 2, 0, Vec::new()),
            sec(".strtab", 3, 0, 0, strtab),
            sec_linked(".symtab", 2, 3, 1, 24, st2),
            sec_linked(".rela.text", 4, 4, 1, 24, r2),
        ],
    );
    let (zdb, _) =
        load_bytes(&elf_zero, &LoadOptions::new().with_strict_relocs(true)).expect("zero sec");
    assert_eq!(
        zdb.view()
            .read_u64(Address::new(DEFAULT_RAM_SPACE, 0x1000))
            .unwrap(),
        0xeeee_eeee_eeee_eeee
    );

    // m4b: ET_REL with non-zero sh_addr adds sec.address() to non-section st_value.
    let mut str3 = vec![0u8];
    let s_val = push_str(&mut str3, "val");
    let mut st3 = vec![0u8; 24];
    push_sym64(&mut st3, s_val, 1, 1, 2, 0x10, 4);
    let mut r3 = Vec::new();
    push_rela64(&mut r3, 0, 1, 1, 0);
    let elf_nz = build_elf64(
        1,
        62,
        0,
        &[],
        &[
            sec(".text", 1, 6, 0x4000, vec![0; 0x20]),
            sec(".data", 1, 3, 0x5000, vec![0; 0x20]),
            sec(".strtab", 3, 0, 0, str3),
            sec_linked(".symtab", 2, 3, 1, 24, st3),
            sec_linked(".rela.text", 4, 4, 1, 24, r3),
        ],
    );
    let (ndb, _) =
        load_bytes(&elf_nz, &LoadOptions::new().with_strict_relocs(true)).expect("nz sh_addr");
    assert_eq!(
        ndb.view()
            .read_u64(Address::new(DEFAULT_RAM_SPACE, 0x4000))
            .unwrap(),
        0x5010
    );
}

#[test]
fn minor1_2_3_5_6_demangle_bomb_pe64_wrap_non_elf_size_order_dup_fs() {
    // m1: exponential Itanium S_-DAG substitution bomb aborts via BoundedWriter -> None.
    // _Z1f 1AIiE S_IS0_S0_E S_IS1_S1_E ... doubles output size at each step (2^20 > 65,536).
    let mut bomb = String::from("_Z1f1AIiES_IS0_S0_E");
    for i in 1..22 {
        let prev = i;
        let ch = char::from_digit(prev, 36).unwrap().to_ascii_uppercase();
        bomb.push_str(&format!("S_IS{ch}_S{ch}_E"));
    }
    assert!(bomb.len() < 4096);
    assert!(demangle_symbol(&bomb).is_none());

    // m2: PE32+ IAT slot wrapping past u64::MAX falls back to 0 (when rebased/loaded cleanly).
    let mut idata = vec![0u8; 0x100];
    put_u32(&mut idata, 0, 0x2040);
    put_u32(&mut idata, 12, 0x2060);
    put_u32(&mut idata, 16, 0x2000);
    idata[0x40..0x48].copy_from_slice(&((1u64 << 63) | 7).to_le_bytes());
    idata[0x60..0x66].copy_from_slice(b"k.dll\0");
    let pe_hi = build_pe(&PeBuildSpec {
        is_64: true,
        machine: 0x8664,
        image_base: u64::MAX - 0x2003,
        entry_rva: 0,
        import_dir: (0x2000, 40),
        exc_dir: (0, 0),
        sec_dir: (0, 0),
        sections: vec![PeSecSpec {
            name: ".idata",
            rva: 0x2000,
            vsize: 0x100,
            chars: 0xc000_0040,
            data: idata,
        }],
    });
    // Loading with base_addr = 0x100000 rebases segments safely, while raw_va + 8 overflows u64.
    let (hdb, _) =
        load_bytes(&pe_hi, &LoadOptions::new().with_base_addr(0x10_0000)).expect("rebased hi pe");
    let hv = hdb.view();
    let imp = hv.symbols().find(|s| s.name == "k.dll!#7").expect("imp");
    assert_eq!(imp.addr.offset, 0);

    // m3: extract_elf_build_id / extract_elf_gnu_debuglink reject non-ELF images.
    let m = build_macho64(0x0100_0007, 3, false, None, false);
    assert!(matches!(
        extract_elf_build_id(&m),
        Err(LoaderError::UnsupportedFormat { .. })
    ));
    assert!(matches!(
        extract_elf_gnu_debuglink(&m),
        Err(LoaderError::UnsupportedFormat { .. })
    ));
    assert!(matches!(
        extract_elf_build_id(&pe_hi),
        Err(LoaderError::UnsupportedFormat { .. })
    ));

    // m5: fallback size when winning STB_GLOBAL has size 0 is independent of .symtab order.
    let make_order = |first_a: bool| {
        let mut st = vec![0u8];
        let mut syms = vec![0u8; 24];
        let pairs = if first_a {
            [("a_loc", 0x18u64), ("b_loc", 0x30)]
        } else {
            [("b_loc", 0x30), ("a_loc", 0x18)]
        };
        for (n, sz) in pairs {
            let o = push_str(&mut st, n);
            push_sym64(&mut syms, o, 0, 2, 1, 0x4000, sz);
        }
        let g = push_str(&mut st, "glob");
        push_sym64(&mut syms, g, 1, 2, 1, 0x4000, 0);
        let mut t = sec(".text", 1, 6, 0x4000, vec![0xc3; 0x40]);
        t.sh_addralign = 0x80;
        build_elf64(
            2,
            62,
            0x4000,
            &[ElfPhdrSpec {
                p_type: 1,
                p_flags: 5,
                p_offset: 0x80,
                p_vaddr: 0x4000,
                p_filesz: 0x40,
                p_memsz: 0x40,
            }],
            &[
                t,
                sec(".strtab", 3, 0, 0, st),
                sec_linked(".symtab", 2, 2, 3, 24, syms),
            ],
        )
    };
    let (d1, _) = load_bytes(&make_order(true), &LoadOptions::new()).unwrap();
    let (d2, _) = load_bytes(&make_order(false), &LoadOptions::new()).unwrap();
    let sz1 = d1.view().function_by_name("glob").unwrap().size;
    let sz2 = d2.view().function_by_name("glob").unwrap().size;
    assert_eq!(sz1, Some(0x18));
    assert_eq!(sz2, Some(0x18));

    // m6: duplicate LC_FUNCTION_STARTS is rejected.
    let mut fs = Vec::new();
    encode_uleb128(0x800, &mut fs);
    fs.push(0);
    let mut dup = build_macho64(0x0100_0007, 3, false, Some(&fs), false);
    let ncmds = u32::from_le_bytes(dup[16..20].try_into().unwrap());
    let sz = u32::from_le_bytes(dup[20..24].try_into().unwrap());
    let pos = 32 + sz as usize;
    put_u32(&mut dup, pos, 0x26);
    put_u32(&mut dup, pos + 4, 16);
    put_u32(&mut dup, pos + 8, 0x1000);
    put_u32(&mut dup, pos + 12, fs.len() as u32);
    put_u32(&mut dup, 16, ncmds + 1);
    put_u32(&mut dup, 20, sz + 16);
    assert!(parse_macho_function_starts(&dup).is_err());
    let (_ddb, drep) = load_bytes(&dup, &LoadOptions::new()).expect("warn on dup");
    assert!(
        drep.diagnostics
            .iter()
            .any(|d| d.message.contains("duplicate LC_FUNCTION_STARTS"))
    );
}

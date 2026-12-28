// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-11 `N-03` tests: symbol precedence, mapping symbols, demangler, PE IAT, Mach-O/ELF meta.

use gndli_core::{
    Address, ArchId, DEFAULT_RAM_SPACE, Endianness, ProgramDb, Provenance, ProvenanceKind,
    SymbolKind,
};
use gndli_loader::{
    ELF_BUILD_ID_KEY, ELF_DEBUGLINK_KEY, ELF_SYMVER_KEY_PREFIX, GnuDebugLink, LoadOptions,
    SYMBOL_MANGLED_KEY, SymbolLang, demangle_program_symbols, demangle_symbol,
    extract_elf_build_id, extract_elf_gnu_debuglink, extract_elf_symbol_versions, load_bytes,
    parse_macho_function_starts,
};

use crate::w11_builders::{
    ElfPhdrSpec, ElfSecSpec, PeBuildSpec, PeSecSpec, align_vec, build_elf32, build_elf64,
    build_macho64, build_pe, encode_uleb128, push_str, push_sym32, push_sym64, put_u16, put_u32,
    put_u64,
};

// ---------------------------------------------------------------------------
// 1. N-03: Binding precedence & AArch64/ARM mapping symbols
// ---------------------------------------------------------------------------

#[test]
fn symbol_binding_precedence_global_weak_local_and_tiebreak() {
    let mut strtab = vec![0u8];
    let mut symtab = vec![0u8; 24]; // STN_UNDEF
    let mut add = |name: &str, bind: u8, val: u64, sz: u64| {
        let off = push_str(&mut strtab, name);
        push_sym64(&mut symtab, off, bind, 2, 1, val, sz); // STT_FUNC, shndx=1 (.text)
    };
    // Locals (must appear before globals in ELF .symtab).
    add("aaa_local", 0, 0x401000, 0x20);
    add("aaa_local2", 0, 0x401020, 0x10);
    add("real_local", 0, 0x401080, 0x10);
    add("sized_local", 0, 0x4010a0, 0x28);
    let first_global = 5u32;
    // Weak & Global.
    add("bbb_weak", 2, 0x401000, 0x14);
    add("zzz_global", 1, 0x401000, 0x18);
    add("zzz_weak", 2, 0x401020, 0x12);
    add("zeta", 1, 0x401040, 0x10);
    add("alpha", 1, 0x401040, 0x10);
    add("sub_401060", 1, 0x401060, 0x10);
    add("real_fn", 1, 0x401060, 0x10);
    add("sub_401080", 1, 0x401080, 0x10); // global synthetic still beats local
    add("unsized_global", 1, 0x4010a0, 0); // inherits size 0x28 from local alias

    let text = vec![0xc3u8; 0x200];
    let elf = build_elf64(
        2,  // ET_EXEC
        62, // EM_X86_64
        0x401000,
        &[ElfPhdrSpec {
            p_type: 1,
            p_flags: 5,
            p_offset: 0x80,
            p_vaddr: 0x401000,
            p_filesz: 0x200,
            p_memsz: 0x200,
        }],
        &[
            ElfSecSpec {
                name: ".text",
                sh_type: 1,
                sh_flags: 6,
                sh_addr: 0x401000,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 0x80,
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
                sh_info: first_global,
                sh_addralign: 8,
                sh_entsize: 24,
                data: symtab,
            },
        ],
    );
    let (db, _rep) = load_bytes(&elf, &LoadOptions::new()).expect("load elf");
    let v = db.view();
    let f = |va: u64| {
        v.function_at(Address::new(DEFAULT_RAM_SPACE, va))
            .expect("func")
    };
    assert_eq!(
        (f(0x401000).name.as_str(), f(0x401000).size),
        ("zzz_global", Some(0x18))
    );
    assert_eq!(f(0x401020).name, "zzz_weak");
    assert_eq!(f(0x401040).name, "alpha");
    assert_eq!(f(0x401060).name, "real_fn");
    assert_eq!(f(0x401080).name, "sub_401080");
    assert_eq!(
        (f(0x4010a0).name.as_str(), f(0x4010a0).size),
        ("unsized_global", Some(0x28))
    );
    assert!(v.symbols().any(|s| s.name == "aaa_local"));
    assert!(v.symbols().any(|s| s.name == "bbb_weak"));
}

#[test]
fn aarch64_and_arm_mapping_symbols_not_promoted() {
    let mut strtab = vec![0u8];
    let mut symtab = vec![0u8; 24];
    for (name, val) in [
        ("$x", 0x4000),
        ("$d", 0x4010),
        ("$x.1", 0x4020),
        ("$d.2", 0x4030),
    ] {
        let off = push_str(&mut strtab, name);
        // Even if a producer marks a mapping symbol STT_FUNC (2), it must stay SymbolKind::Mapping.
        push_sym64(&mut symtab, off, 0, 2, 1, val, 0);
    }
    let real_off = push_str(&mut strtab, "real_a64");
    push_sym64(&mut symtab, real_off, 1, 2, 1, 0x4000, 0x10);
    let non_a64_off = push_str(&mut strtab, "$a");
    push_sym64(&mut symtab, non_a64_off, 1, 2, 1, 0x4040, 0x4);

    let elf = build_elf64(
        2,
        183, // EM_AARCH64
        0x4000,
        &[ElfPhdrSpec {
            p_type: 1,
            p_flags: 5,
            p_offset: 0x80,
            p_vaddr: 0x4000,
            p_filesz: 0x80,
            p_memsz: 0x80,
        }],
        &[
            ElfSecSpec {
                name: ".text",
                sh_type: 1,
                sh_flags: 6,
                sh_addr: 0x4000,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 0x80,
                sh_entsize: 0,
                data: vec![0u8; 0x80],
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
                sh_info: 5,
                sh_addralign: 8,
                sh_entsize: 24,
                data: symtab,
            },
        ],
    );
    let (db, _rep) = load_bytes(&elf, &LoadOptions::new()).expect("load a64");
    let v = db.view();
    for name in ["$x", "$d", "$x.1", "$d.2"] {
        let sym = v.symbols().find(|s| s.name == name).expect(name);
        assert_eq!(sym.kind, SymbolKind::Mapping, "{name}");
        assert!(v.function_by_name(name).is_none(), "{name} promoted!");
    }
    assert_eq!(
        v.function_at(Address::new(DEFAULT_RAM_SPACE, 0x4000))
            .expect("real")
            .name,
        "real_a64"
    );
    assert!(
        v.function_at(Address::new(DEFAULT_RAM_SPACE, 0x4020))
            .is_none()
    );
    assert_eq!(v.context_paints().count(), 0, "no TMode paints on AArch64");
    assert_eq!(
        v.annotation(
            Address::new(DEFAULT_RAM_SPACE, 0x4000),
            "loader.arm_mapping"
        )
        .map(|a| a.text.as_str()),
        Some("$x:0x4010")
    );
    assert_eq!(
        v.annotation(
            Address::new(DEFAULT_RAM_SPACE, 0x4010),
            "loader.arm_mapping"
        )
        .map(|a| a.text.as_str()),
        Some("$d:0x4020")
    );
    // `$a` is an ARM32 mapping symbol, not AArch64.
    assert_eq!(
        v.symbols().find(|s| s.name == "$a").expect("$a").kind,
        SymbolKind::Function
    );
}

// ---------------------------------------------------------------------------
// 2. N-03: Demangler (`___Z`, block_invoke, Rust, raw-name preservation)
// ---------------------------------------------------------------------------

#[test]
fn demangler_macho_prefixes_and_raw_preservation() {
    for raw in ["_Z3fooi", "__Z3fooi", "___Z3fooi", "_Z3fooi@@GLIBCXX_3.4"] {
        let d = demangle_symbol(raw).unwrap_or_else(|| panic!("failed {raw}"));
        assert_eq!(d.lang, SymbolLang::Cpp);
        assert_eq!(d.demangled, "foo(int)");
        assert_eq!(d.raw, raw);
    }
    for raw in [
        "___Z3foov_block_invoke",
        "___Z3foov_block_invoke_2",
        "____Z3foov_block_invoke",
    ] {
        let d = demangle_symbol(raw).unwrap_or_else(|| panic!("failed {raw}"));
        assert_eq!(d.lang, SymbolLang::Cpp);
        assert!(d.demangled.contains("foo()"), "got {}", d.demangled);
    }
    for raw in [
        "_ZN4core3fmt5write17h1234567890abcdefE",
        "__ZN4core3fmt5write17h1234567890abcdefE",
        "___ZN4core3fmt5write17h1234567890abcdefE",
    ] {
        let d = demangle_symbol(raw).unwrap_or_else(|| panic!("failed {raw}"));
        assert_eq!(d.lang, SymbolLang::Rust);
        assert_eq!(d.demangled, "core::fmt::write");
    }
    for raw in [
        "_RNvCs1234_3foo3bar",
        "__RNvCs1234_3foo3bar",
        "___RNvCs1234_3foo3bar",
    ] {
        let d = demangle_symbol(raw).unwrap_or_else(|| panic!("failed {raw}"));
        assert_eq!(d.lang, SymbolLang::Rust);
        assert_eq!(d.demangled, "foo::bar");
    }
    // No unbounded underscore stripping; reject empty and > 4096 bytes.
    assert!(demangle_symbol("_____Z3fooi").is_none());
    assert!(demangle_symbol("").is_none());
    assert!(demangle_symbol(&format!("_Z{}", "a".repeat(5000))).is_none());

    // `demangle_program_symbols` preserves every colliding symbol's raw mangled name.
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");
    let z = Address::new(DEFAULT_RAM_SPACE, 0);
    let fa = Address::new(DEFAULT_RAM_SPACE, 0x1000);
    let (imp1, imp2, s_alias, s_main) = {
        let mut tx = db.begin();
        let i1 = tx
            .add_symbol("_Z3fooi", z, 0, SymbolKind::Import, None, prov.clone())
            .unwrap();
        let i2 = tx
            .add_symbol("_Z3barl", z, 0, SymbolKind::Import, None, prov.clone())
            .unwrap();
        let sa = tx
            .add_symbol("_Z5aliasv", fa, 8, SymbolKind::Function, None, prov.clone())
            .unwrap();
        let sm = tx
            .add_symbol(
                "___Z4maini",
                fa,
                8,
                SymbolKind::Function,
                None,
                prov.clone(),
            )
            .unwrap();
        tx.add_function(fa, "___Z4maini", Some(8), None, prov)
            .unwrap();
        tx.commit().unwrap();
        (i1, i2, sa, sm)
    };
    assert_eq!(demangle_program_symbols(&mut db).expect("demangle"), 4);
    assert_eq!(demangle_program_symbols(&mut db).expect("idempotent"), 0);
    let v = db.view();
    assert_eq!(
        v.annotation(z, &format!("{SYMBOL_MANGLED_KEY}.{}", imp1.0))
            .unwrap()
            .text,
        "_Z3fooi"
    );
    assert_eq!(
        v.annotation(z, &format!("{SYMBOL_MANGLED_KEY}.{}", imp2.0))
            .unwrap()
            .text,
        "_Z3barl"
    );
    assert_eq!(
        v.annotation(fa, &format!("{SYMBOL_MANGLED_KEY}.{}", s_alias.0))
            .unwrap()
            .text,
        "_Z5aliasv"
    );
    assert_eq!(
        v.annotation(fa, &format!("{SYMBOL_MANGLED_KEY}.{}", s_main.0))
            .unwrap()
            .text,
        "___Z4maini"
    );
    assert_eq!(
        v.annotation(fa, SYMBOL_MANGLED_KEY).unwrap().text,
        "___Z4maini"
    );
    assert_eq!(v.function_at(fa).unwrap().name, "main(int)");
}

// ---------------------------------------------------------------------------
// 3. N-03: PE32 / PE32+ imports IAT VA (by-name, ordinal, cross-section, malformed)
// ---------------------------------------------------------------------------

fn check_pe_imports(is_64: bool, image_base: u64, machine: u16) {
    let ps = if is_64 { 8usize } else { 4usize };
    // .rdata at RVA 0x2000 holds IAT (0x2000), .idata at RVA 0x3000 holds descriptors/ILT/names.
    let mut idata = vec![0u8; 0x200];
    // Descriptor 0: KERNEL32.dll, ILT=0x3080, IAT=0x2000 (cross-section!)
    put_u32(&mut idata, 0, 0x3080);
    put_u32(&mut idata, 12, 0x3100);
    put_u32(&mut idata, 16, 0x2000);
    // Descriptor 1: USER32.dll, ILT=0x30c0, IAT=0 (absent -> VA 0)
    put_u32(&mut idata, 20, 0x30c0);
    put_u32(&mut idata, 32, 0x3120);
    put_u32(&mut idata, 36, 0);
    // Descriptor 2: BAD.dll, ILT=0x30c0, IAT=0xffff_fff0 (OOB -> VA 0)
    put_u32(&mut idata, 40, 0x30c0);
    put_u32(&mut idata, 52, 0x3140);
    put_u32(&mut idata, 56, 0xffff_fff0);
    // Descriptor 3: null terminator (offset 60..80)

    let write_thunk = |b: &mut [u8], off: usize, val: u64| {
        if is_64 {
            put_u64(b, off, val)
        } else {
            put_u32(b, off, val as u32)
        }
    };
    let ord_flag = if is_64 { 1u64 << 63 } else { 1u64 << 31 };
    write_thunk(&mut idata, 0x80, 0x3160); // CreateFileW
    write_thunk(&mut idata, 0x80 + ps, ord_flag | 42); // #42
    write_thunk(&mut idata, 0x80 + 2 * ps, 0x3180); // CloseHandle
    write_thunk(&mut idata, 0xc0, 0x31a0); // MessageBoxA

    idata[0x100..0x10d].copy_from_slice(b"KERNEL32.dll\0");
    idata[0x120..0x12b].copy_from_slice(b"USER32.dll\0");
    idata[0x140..0x148].copy_from_slice(b"BAD.dll\0");
    idata[0x162..0x16e].copy_from_slice(b"CreateFileW\0");
    idata[0x182..0x18e].copy_from_slice(b"CloseHandle\0");
    idata[0x1a2..0x1ae].copy_from_slice(b"MessageBoxA\0");

    let pe = build_pe(&PeBuildSpec {
        is_64,
        machine,
        image_base,
        entry_rva: 0x1000,
        import_dir: (0x3000, 80),
        exc_dir: (0, 0),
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
                name: ".rdata",
                rva: 0x2000,
                vsize: 0x100,
                chars: 0x4000_0040,
                data: vec![0; 0x100],
            },
            PeSecSpec {
                name: ".idata",
                rva: 0x3000,
                vsize: 0x200,
                chars: 0xc000_0040,
                data: idata,
            },
        ],
    });
    let (db, _rep) = load_bytes(&pe, &LoadOptions::new()).expect("load pe");
    let v = db.view();
    let imp = |n: &str| {
        v.symbols()
            .find(|s| s.kind == SymbolKind::Import && s.name == n)
            .expect(n)
    };
    assert_eq!(
        imp("KERNEL32.dll!CreateFileW").addr.offset,
        image_base + 0x2000
    );
    assert_eq!(
        imp("KERNEL32.dll!#42").addr.offset,
        image_base + 0x2000 + ps as u64
    );
    assert_eq!(
        imp("KERNEL32.dll!CloseHandle").addr.offset,
        image_base + 0x2000 + 2 * ps as u64
    );
    assert_eq!(imp("KERNEL32.dll!CreateFileW").size, ps as u64);
    assert_eq!(imp("USER32.dll!MessageBoxA").addr.offset, 0);
    assert_eq!(imp("BAD.dll!MessageBoxA").addr.offset, 0);

    // Rebased load shifts IAT VAs cleanly.
    let new_base = 0x5000_0000u64;
    let (rdb, _) = load_bytes(&pe, &LoadOptions::new().with_base_addr(new_base)).expect("rebase");
    let ri = rdb
        .view()
        .symbols()
        .find(|s| s.name == "KERNEL32.dll!#42")
        .unwrap()
        .addr
        .offset;
    assert_eq!(ri, new_base + 0x2000 + ps as u64);
}

#[test]
fn pe_imports_iat_va_pe32_pe64_and_malformed() {
    check_pe_imports(false, 0x0040_0000, 0x014c);
    check_pe_imports(true, 0x1_4000_0000, 0x8664);

    // Malformed import directory RVA & truncated size must not panic.
    let bad = build_pe(&PeBuildSpec {
        is_64: true,
        machine: 0x8664,
        image_base: 0x1_4000_0000,
        entry_rva: 0x1000,
        import_dir: (0xdead_0000, 40),
        exc_dir: (0, 0),
        sec_dir: (0, 0),
        sections: vec![PeSecSpec {
            name: ".text",
            rva: 0x1000,
            vsize: 0x20,
            chars: 0x6000_0020,
            data: vec![0xc3; 0x20],
        }],
    });
    let (_db, rep) = load_bytes(&bad, &LoadOptions::new()).expect("load bad pe");
    assert!(
        rep.diagnostics
            .iter()
            .any(|d| d.message.contains("import directory"))
    );
}

// ---------------------------------------------------------------------------
// 4. N-03: Mach-O LC_FUNCTION_STARTS & ELF Build-ID / .gnu_debuglink / VERSYM
// ---------------------------------------------------------------------------

#[test]
fn macho_lc_function_starts_and_malformed() {
    let mut stream = Vec::new();
    encode_uleb128(0x800, &mut stream); // 0x1_0000_0800 (will collide with entry hint)
    encode_uleb128(0x100, &mut stream); // 0x1_0000_0900 (new)
    encode_uleb128(0x40, &mut stream); // 0x1_0000_0940 (new)
    encode_uleb128(0x2000, &mut stream); // 0x1_0000_2940 (outside __TEXT, skipped on seed)
    stream.push(0); // terminator
    stream.push(0x20); // trailing byte after terminator must be ignored

    let m = build_macho64(0x0100_0007, 3, false, Some(&stream), false);
    assert_eq!(
        parse_macho_function_starts(&m).expect("parse"),
        vec![0x1_0000_0800, 0x1_0000_0900, 0x1_0000_0940, 0x1_0000_2940]
    );
    let opts = LoadOptions::new().with_entry_point(0x1_0000_0800);
    let (db, _rep) = load_bytes(&m, &opts).expect("load macho");
    let v = db.view();
    assert_eq!(
        v.function_at(Address::new(DEFAULT_RAM_SPACE, 0x1_0000_0800))
            .unwrap()
            .name,
        "entry_100000800"
    );
    assert_eq!(
        v.function_at(Address::new(DEFAULT_RAM_SPACE, 0x1_0000_0900))
            .unwrap()
            .name,
        "sub_100000900"
    );
    assert_eq!(
        v.function_at(Address::new(DEFAULT_RAM_SPACE, 0x1_0000_0940))
            .unwrap()
            .name,
        "sub_100000940"
    );
    assert!(
        v.function_at(Address::new(DEFAULT_RAM_SPACE, 0x1_0000_2940))
            .is_none()
    );

    // Truncated ULEB128, overflowing 10th byte, and VA checked_add overflow.
    for bad_stream in [
        vec![0x80],
        vec![0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x02],
        vec![0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01],
    ] {
        let bm = build_macho64(0x0100_0007, 3, false, Some(&bad_stream), false);
        assert!(parse_macho_function_starts(&bm).is_err());
        let (_db, rep) = load_bytes(&bm, &LoadOptions::new()).expect("load warns, not fails");
        assert!(
            rep.diagnostics
                .iter()
                .any(|d| d.message.contains("LC_FUNCTION_STARTS"))
        );
    }
    // OOB datasize.
    let mut oob = m.clone();
    put_u32(&mut oob, 32 + 72 + 72 + 12, 0xffff_0000);
    assert!(parse_macho_function_starts(&oob).is_err());
}

#[test]
fn elf_build_id_debuglink_and_versym() {
    let bid: Vec<u8> = (0x10u8..0x24).collect(); // 20 bytes
    let mut note = Vec::new();
    note.extend_from_slice(&4u32.to_le_bytes()); // namesz ("GNU\0")
    note.extend_from_slice(&(bid.len() as u32).to_le_bytes());
    note.extend_from_slice(&3u32.to_le_bytes()); // NT_GNU_BUILD_ID
    note.extend_from_slice(b"GNU\0");
    note.extend_from_slice(&bid);

    let mut dlink = b"app.debug\0".to_vec();
    align_vec(&mut dlink, 4);
    dlink.extend_from_slice(&0xdead_beefu32.to_le_bytes());

    let mut dynstr = vec![0u8];
    let s_printf = push_str(&mut dynstr, "printf");
    let s_api = push_str(&mut dynstr, "my_api");
    let s_old = push_str(&mut dynstr, "my_old");
    let s_libc = push_str(&mut dynstr, "libc.so.6");
    let s_glibc = push_str(&mut dynstr, "GLIBC_2.2.5");
    let s_lib1 = push_str(&mut dynstr, "LIB_1.0");

    let mut dynsym = vec![0u8; 24];
    push_sym64(&mut dynsym, s_printf, 1, 2, 0, 0, 0); // undef idx 1
    push_sym64(&mut dynsym, s_api, 1, 2, 1, 0x401000, 8); // def idx 2
    push_sym64(&mut dynsym, s_old, 1, 2, 1, 0x401010, 8); // hidden def idx 3

    let mut versym = Vec::new();
    for v in [0u16, 2, 3, 3 | 0x8000] {
        versym.extend_from_slice(&v.to_le_bytes());
    }
    // VERNEED (16) + VERNAUX (16)
    let mut verneed = vec![0u8; 32];
    put_u16(&mut verneed, 0, 1);
    put_u16(&mut verneed, 2, 1);
    put_u32(&mut verneed, 4, s_libc);
    put_u32(&mut verneed, 8, 16);
    put_u16(&mut verneed, 22, 2); // vna_other = 2
    put_u32(&mut verneed, 24, s_glibc);
    // VERDEF (20) + VERDAUX (8)
    let mut verdef = vec![0u8; 28];
    put_u16(&mut verdef, 0, 1);
    put_u16(&mut verdef, 4, 3); // vd_ndx = 3
    put_u16(&mut verdef, 6, 1);
    put_u32(&mut verdef, 12, 20);
    put_u32(&mut verdef, 20, s_lib1);

    let elf = build_elf64(
        3, // ET_DYN
        62,
        0x401000,
        &[ElfPhdrSpec {
            p_type: 1,
            p_flags: 5,
            p_offset: 0x80,
            p_vaddr: 0x401000,
            p_filesz: 0x40,
            p_memsz: 0x40,
        }],
        &[
            ElfSecSpec {
                name: ".text",
                sh_type: 1,
                sh_flags: 6,
                sh_addr: 0x401000,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 0x80,
                sh_entsize: 0,
                data: vec![0xc3; 0x40],
            },
            ElfSecSpec {
                name: ".note.gnu.build-id",
                sh_type: 7,
                sh_flags: 2,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 4,
                sh_entsize: 0,
                data: note,
            },
            ElfSecSpec {
                name: ".gnu_debuglink",
                sh_type: 1,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 4,
                sh_entsize: 0,
                data: dlink,
            },
            ElfSecSpec {
                name: ".dynstr",
                sh_type: 3,
                sh_flags: 2,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 1,
                sh_entsize: 0,
                data: dynstr,
            },
            ElfSecSpec {
                name: ".dynsym",
                sh_type: 11,
                sh_flags: 2,
                sh_addr: 0,
                sh_link: 4,
                sh_info: 1,
                sh_addralign: 8,
                sh_entsize: 24,
                data: dynsym,
            },
            ElfSecSpec {
                name: ".gnu.version",
                sh_type: 0x6fff_ffff,
                sh_flags: 2,
                sh_addr: 0,
                sh_link: 5,
                sh_info: 0,
                sh_addralign: 2,
                sh_entsize: 2,
                data: versym,
            },
            ElfSecSpec {
                name: ".gnu.version_r",
                sh_type: 0x6fff_fffe,
                sh_flags: 2,
                sh_addr: 0,
                sh_link: 4,
                sh_info: 1,
                sh_addralign: 4,
                sh_entsize: 0,
                data: verneed,
            },
            ElfSecSpec {
                name: ".gnu.version_d",
                sh_type: 0x6fff_fffd,
                sh_flags: 2,
                sh_addr: 0,
                sh_link: 4,
                sh_info: 1,
                sh_addralign: 4,
                sh_entsize: 0,
                data: verdef,
            },
        ],
    );
    let (db, rep) = load_bytes(&elf, &LoadOptions::new()).expect("load elf meta");
    assert_eq!(rep.build_id.as_deref(), Some(bid.as_slice()));
    assert_eq!(
        rep.gnu_debuglink,
        Some(GnuDebugLink {
            filename: "app.debug".into(),
            crc32: 0xdead_beef
        })
    );
    let disp: Vec<String> = rep
        .symbol_versions
        .iter()
        .map(|s| s.display_name())
        .collect();
    assert_eq!(
        disp,
        vec!["printf@GLIBC_2.2.5", "my_api@@LIB_1.0", "my_old@LIB_1.0"]
    );
    assert_eq!(rep.symbol_versions[0].file.as_deref(), Some("libc.so.6"));
    assert_eq!(
        extract_elf_build_id(&elf).unwrap().as_deref(),
        Some(bid.as_slice())
    );
    assert_eq!(extract_elf_gnu_debuglink(&elf).unwrap(), rep.gnu_debuglink);
    assert_eq!(
        extract_elf_symbol_versions(&elf).unwrap(),
        rep.symbol_versions
    );

    let v = db.view();
    let base = Address::new(DEFAULT_RAM_SPACE, 0x401000);
    assert_eq!(
        v.annotation(base, ELF_BUILD_ID_KEY).unwrap().text,
        "101112131415161718191a1b1c1d1e1f20212223"
    );
    assert_eq!(
        v.annotation(base, ELF_DEBUGLINK_KEY).unwrap().text,
        "app.debug:deadbeef"
    );
    assert!(
        v.annotations()
            .any(|a| a.key.starts_with(ELF_SYMVER_KEY_PREFIX) && a.text == "printf@GLIBC_2.2.5")
    );
    // Raw symbol name stays unversioned.
    assert!(v.symbols().any(|s| s.name == "printf"));
    assert!(v.function_by_name("my_api").is_some());

    // Malformed: truncated note and truncated .gnu_debuglink.
    let bad = build_elf64(
        2,
        62,
        0,
        &[],
        &[
            ElfSecSpec {
                name: ".note.gnu.build-id",
                sh_type: 7,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 4,
                sh_entsize: 0,
                data: vec![1, 2, 3],
            },
            ElfSecSpec {
                name: ".gnu_debuglink",
                sh_type: 1,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 4,
                sh_entsize: 0,
                data: b"x\0".to_vec(),
            },
        ],
    );
    assert!(extract_elf_build_id(&bad).is_err());
    assert!(extract_elf_gnu_debuglink(&bad).is_err());
    let (_bdb, brep) = load_bytes(&bad, &LoadOptions::new()).expect("warns on bad meta");
    assert!(brep.build_id.is_none() && brep.gnu_debuglink.is_none());
}

#[test]
fn elf_metadata_oversized_build_id_and_bounded_verneed_loop() {
    // Oversized build-id (> 256 bytes) rejected by extractor and skipped with warning on load.
    let big = vec![0xab; 300];
    let mut note = Vec::new();
    note.extend_from_slice(&4u32.to_le_bytes());
    note.extend_from_slice(&(big.len() as u32).to_le_bytes());
    note.extend_from_slice(&3u32.to_le_bytes());
    note.extend_from_slice(b"GNU\0");
    note.extend_from_slice(&big);

    // Malicious VERNEED with vn_cnt = 65535 and vna_next = 0 must terminate rapidly.
    let mut dynstr = vec![0u8];
    let s_fn = push_str(&mut dynstr, "_Z3fooi");
    let s_lib = push_str(&mut dynstr, "libc.so.6");
    let s_ver = push_str(&mut dynstr, "V1");
    let mut dynsym = vec![0u8; 24];
    push_sym64(&mut dynsym, s_fn, 1, 2, 0, 0, 0);
    let versym = [0u8, 0, 2, 0].to_vec();
    let mut verneed = vec![0u8; 32];
    put_u16(&mut verneed, 0, 1);
    put_u16(&mut verneed, 2, u16::MAX);
    put_u32(&mut verneed, 4, s_lib);
    put_u32(&mut verneed, 8, 16);
    put_u16(&mut verneed, 22, 2);
    put_u32(&mut verneed, 24, s_ver);
    // vna_next stays 0.

    let elf = build_elf64(
        3,
        62,
        0,
        &[],
        &[
            ElfSecSpec {
                name: ".note.gnu.build-id",
                sh_type: 7,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 4,
                sh_entsize: 0,
                data: note,
            },
            ElfSecSpec {
                name: ".dynstr",
                sh_type: 3,
                sh_flags: 2,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 1,
                sh_entsize: 0,
                data: dynstr,
            },
            ElfSecSpec {
                name: ".dynsym",
                sh_type: 11,
                sh_flags: 2,
                sh_addr: 0,
                sh_link: 2,
                sh_info: 1,
                sh_addralign: 8,
                sh_entsize: 24,
                data: dynsym,
            },
            ElfSecSpec {
                name: ".gnu.version",
                sh_type: 0x6fff_ffff,
                sh_flags: 2,
                sh_addr: 0,
                sh_link: 3,
                sh_info: 0,
                sh_addralign: 2,
                sh_entsize: 2,
                data: versym,
            },
            ElfSecSpec {
                name: ".gnu.version_r",
                sh_type: 0x6fff_fffe,
                sh_flags: 2,
                sh_addr: 0,
                sh_link: 2,
                sh_info: 1,
                sh_addralign: 4,
                sh_entsize: 0,
                data: verneed,
            },
        ],
    );
    assert!(extract_elf_build_id(&elf).is_err());
    let (db, rep) = load_bytes(&elf, &LoadOptions::new()).expect("load bounded");
    assert!(rep.build_id.is_none());
    assert_eq!(rep.symbol_versions.len(), 1);
    // Confirm `load_bytes` does NOT auto-demangle raw symbol names.
    assert!(db.view().symbols().any(|s| s.name == "_Z3fooi"));
}

#[test]
fn arm32_mapping_symbols_exclude_dollar_x() {
    let mut strtab = vec![0u8];
    let mut symtab = vec![0u8; 16];
    for (name, val) in [
        ("$a", 0x1000u32),
        ("$t.1", 0x1010),
        ("$d.0", 0x1020),
        ("$x", 0x1030),
    ] {
        let off = push_str(&mut strtab, name);
        push_sym32(&mut symtab, off, 0, 2, 1, val, 0);
    }
    let elf = build_elf32(
        2,
        40,
        0x1000,
        &[ElfPhdrSpec {
            p_type: 1,
            p_flags: 5,
            p_offset: 0x80,
            p_vaddr: 0x1000,
            p_filesz: 0x40,
            p_memsz: 0x40,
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
                sh_link: 2,
                sh_info: 5,
                sh_addralign: 4,
                sh_entsize: 16,
                data: symtab,
            },
        ],
    );
    let (db, _) = load_bytes(&elf, &LoadOptions::new()).expect("load arm32");
    let v = db.view();
    for name in ["$a", "$t.1", "$d.0"] {
        assert_eq!(
            v.symbols().find(|s| s.name == name).unwrap().kind,
            SymbolKind::Mapping
        );
    }
    assert_eq!(
        v.symbols().find(|s| s.name == "$x").unwrap().kind,
        SymbolKind::Function
    );
}

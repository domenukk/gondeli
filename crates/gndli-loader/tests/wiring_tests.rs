//! Integration tests verifying Gate P+ wiring of `seeders_ext`, `seeders_msvc`, `debug_ext`,
//! `patch_ext`, and `pdb_load` (under `feature = "pdb"`).

use gndli_core::{
    AddrRange, ArchId, DEFAULT_RAM_SPACE, Endianness, Perms, ProgramDb, Provenance, ProvenanceKind,
    Segment,
};
use gndli_loader::{
    BinaryFormat, LoadOptions, append_container_section, extract_debug_metadata, load_bytes,
    seed_language_metadata,
};

fn build_minimal_elf64_with_btf(btf_payload: Option<&[u8]>) -> Vec<u8> {
    build_minimal_elf64_with_section(btf_payload.map(|p| (".BTF", p)))
}

fn build_minimal_elf64_with_section(section: Option<(&str, &[u8])>) -> Vec<u8> {
    // 64-byte ELF header + 1 PT_LOAD (56 bytes) + optional `.shstrtab` & `.BTF` sections.
    let mut buf = vec![0u8; 0x100];
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2; // ELFCLASS64
    buf[5] = 1; // ELFDATA2LSB
    buf[6] = 1; // EV_CURRENT
    buf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    buf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    buf[20..24].copy_from_slice(&1u32.to_le_bytes());
    buf[24..32].copy_from_slice(&0x40_0000u64.to_le_bytes()); // e_entry
    buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    buf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    buf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    buf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

    // PT_LOAD at offset 64
    let ph = 64usize;
    buf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    buf[ph + 4..ph + 8].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    buf[ph + 8..ph + 16].copy_from_slice(&0u64.to_le_bytes()); // p_offset
    buf[ph + 16..ph + 24].copy_from_slice(&0x40_0000u64.to_le_bytes()); // p_vaddr
    buf[ph + 24..ph + 32].copy_from_slice(&0x40_0000u64.to_le_bytes()); // p_paddr
    buf[ph + 32..ph + 40].copy_from_slice(&0x100u64.to_le_bytes()); // p_filesz
    buf[ph + 40..ph + 48].copy_from_slice(&0x100u64.to_le_bytes()); // p_memsz
    buf[ph + 48..ph + 56].copy_from_slice(&0x1000u64.to_le_bytes()); // p_align
    buf[0x80] = 0xc3;

    if let Some((sec_name, btf)) = section {
        let mut shstrtab = b"\0.shstrtab\0".to_vec();
        shstrtab.extend_from_slice(sec_name.as_bytes());
        shstrtab.push(0);
        let str_off = buf.len() as u64;
        buf.extend_from_slice(&shstrtab);
        while !buf.len().is_multiple_of(8) {
            buf.push(0);
        }
        let btf_off = buf.len() as u64;
        buf.extend_from_slice(btf);
        while !buf.len().is_multiple_of(8) {
            buf.push(0);
        }
        let shoff = buf.len() as u64;
        buf[40..48].copy_from_slice(&shoff.to_le_bytes());
        buf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        buf[60..62].copy_from_slice(&3u16.to_le_bytes()); // e_shnum
        buf[62..64].copy_from_slice(&1u16.to_le_bytes()); // e_shstrndx

        let push_sh = |buf: &mut Vec<u8>, name: u32, ty: u32, off: u64, sz: u64| {
            let mut sh = [0u8; 64];
            sh[0..4].copy_from_slice(&name.to_le_bytes());
            sh[4..8].copy_from_slice(&ty.to_le_bytes());
            sh[24..32].copy_from_slice(&off.to_le_bytes());
            sh[32..40].copy_from_slice(&sz.to_le_bytes());
            sh[48..56].copy_from_slice(&1u64.to_le_bytes());
            buf.extend_from_slice(&sh);
        };
        push_sh(&mut buf, 0, 0, 0, 0); // null
        push_sh(&mut buf, 1, 3, str_off, shstrtab.len() as u64); // SHT_STRTAB
        push_sh(&mut buf, 11, 1, btf_off, btf.len() as u64); // SHT_PROGBITS (.BTF)
    }
    buf
}

fn minimal_valid_btf() -> Vec<u8> {
    // 24-byte BTF header + 1-byte NUL string table (0 types).
    let mut b = vec![0u8; 25];
    b[0..2].copy_from_slice(&gndli_loader::BTF_MAGIC.to_le_bytes());
    b[2] = 1; // version
    b[4..8].copy_from_slice(&24u32.to_le_bytes()); // hdr_len
    b[8..12].copy_from_slice(&0u32.to_le_bytes()); // type_off
    b[12..16].copy_from_slice(&0u32.to_le_bytes()); // type_len
    b[16..20].copy_from_slice(&0u32.to_le_bytes()); // str_off
    b[20..24].copy_from_slice(&1u32.to_le_bytes()); // str_len
    b[24] = 0; // strings[0] == NUL
    b
}

#[test]
fn language_seeder_and_debug_metadata_and_container_append_wiring() {
    // 1. Plain ELF without .BTF/.debug_macro produces no extended-debug diagnostic.
    let plain = build_minimal_elf64_with_btf(None);
    let (_db, rep_plain) = load_bytes(&plain, &LoadOptions::default()).expect("load plain");
    assert!(
        !rep_plain
            .diagnostics
            .iter()
            .any(|d| d.message.contains(".BTF") || d.message.contains(".debug_macro"))
    );

    // 2. ELF with valid `.BTF` emits parsed diagnostic and `extract_debug_metadata` matches.
    let btf = minimal_valid_btf();
    let with_btf = build_minimal_elf64_with_btf(Some(&btf));
    let meta = extract_debug_metadata(&with_btf).expect("extract_debug_metadata");
    assert!(meta.macro_units.is_empty());
    assert!(meta.btf.is_some());
    let opts = LoadOptions::default().with_seed_language_metadata(true);
    let (_db2, rep_btf) = load_bytes(&with_btf, &opts).expect("load btf");
    assert!(
        rep_btf
            .diagnostics
            .iter()
            .any(|d| d.message.contains(".BTF")),
        "diags={:?}",
        rep_btf.diagnostics
    );
    assert!(
        rep_btf
            .diagnostics
            .iter()
            .any(|d| d.message.contains("language seeders:")),
        "diags={:?}",
        rep_btf.diagnostics
    );

    // 3. `seed_language_metadata` succeeds on an empty ProgramDb.
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut tx = db.begin();
    tx.add_segment(
        Segment::new(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 16).expect("r"),
            Perms::RX,
            ".text",
            Some(0),
            false,
            vec![0xc3; 16],
            Provenance::certain(ProvenanceKind::Loader, "test"),
        )
        .expect("s"),
    )
    .expect("a");
    let _rev = tx.commit().expect("c");
    let sr = seed_language_metadata(&mut db, &plain, DEFAULT_RAM_SPACE, 0, 2, Some(0x1000))
        .expect("seed");
    assert_eq!(sr.total_seeded(), 0);

    // 4. `append_container_section` extends ELF64 and rejects raw blobs.
    let payload = [0x90u8; 32];
    let (patched, app) =
        append_container_section(&plain, ".gndli", &payload, Perms::RX).expect("append elf");
    assert_eq!(app.format, BinaryFormat::Elf);
    assert_eq!(app.payload_len, 32);
    assert_eq!(
        &patched[app.file_offset as usize..app.file_offset as usize + 32],
        &payload
    );
    assert!(append_container_section(&[0x90; 16], ".gndli", &payload, Perms::RX).is_err());
}

#[cfg(all(feature = "pdb", not(target_arch = "wasm32")))]
#[test]
fn load_file_with_pdb_path_rejects_empty_and_symlink() {
    use std::fs;
    let dir = std::env::temp_dir().join(format!("gndli-pdb-wire-{}", std::process::id()));
    let _rm = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    let bin = dir.join("prog.elf");
    let empty_pdb = dir.join("empty.pdb");
    fs::write(&bin, build_minimal_elf64_with_btf(None)).expect("w bin");
    fs::write(&empty_pdb, b"").expect("w pdb");

    let opts = LoadOptions::default().with_pdb_path(&empty_pdb);
    assert!(gndli_loader::load_file(&bin, &opts).is_err());

    #[cfg(unix)]
    {
        let link = dir.join("link.pdb");
        std::os::unix::fs::symlink(&empty_pdb, &link).expect("symlink");
        let opts_sym = LoadOptions::default().with_pdb_path(&link);
        assert!(gndli_loader::load_file(&bin, &opts_sym).is_err());
    }
    let _rm2 = fs::remove_dir_all(&dir);
}

#[test]
fn load_bytes_seed_language_metadata_updates_report_counts() {
    // Minimal Go 1.20+ (0xfffffff1) 64-bit LE `.gopclntab` with 2 distinct functions.
    let mut tab = vec![0u8; 0x120];
    tab[0..4].copy_from_slice(&0xffff_fff1u32.to_le_bytes());
    tab[6] = 1; // minLC
    tab[7] = 8; // ptrSize
    let put_u64 = |buf: &mut [u8], off: usize, val: u64| {
        buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
    };
    let put_u32 = |buf: &mut [u8], off: usize, val: u32| {
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    };
    put_u64(&mut tab, 8, 2); // nfunc = 2
    put_u64(&mut tab, 24, 0x40_0000); // textStart
    put_u64(&mut tab, 32, 0x60); // funcnameOffset
    put_u64(&mut tab, 64, 0xa0); // pclnOffset
    // funcnametab at 0x60
    let names = b"main.alpha\0main.beta\0";
    tab[0x60..0x60 + names.len()].copy_from_slice(names);
    // functab at 0xa0: 2 entries (entryoff, funcoff) + sentinel entryoff
    put_u32(&mut tab, 0xa0, 0x10);
    put_u32(&mut tab, 0xa4, 0x20); // _func[0] at 0xc0
    put_u32(&mut tab, 0xa8, 0x30);
    put_u32(&mut tab, 0xac, 0x30); // _func[1] at 0xd0
    put_u32(&mut tab, 0xb0, 0x40); // sentinel
    // _func records (entryoff, nameoff)
    put_u32(&mut tab, 0xc0, 0x10);
    put_u32(&mut tab, 0xc4, 0); // "main.alpha"
    put_u32(&mut tab, 0xd0, 0x30);
    put_u32(&mut tab, 0xd4, 11); // "main.beta"

    let with_go = build_minimal_elf64_with_section(Some((".gopclntab", &tab)));

    let (_db_no, rep_no) = load_bytes(&with_go, &LoadOptions::default()).expect("load no seed");
    let (db_yes, rep_yes) = load_bytes(
        &with_go,
        &LoadOptions::default().with_seed_language_metadata(true),
    )
    .expect("load seeded");

    assert_eq!(rep_yes.function_count, rep_no.function_count + 2);
    assert_eq!(rep_yes.symbol_count, rep_no.symbol_count + 2);
    assert_eq!(rep_yes.function_count, db_yes.view().functions().count());
    assert_eq!(rep_yes.symbol_count, db_yes.view().symbols().count());
    assert_ne!(rep_yes.revision, rep_no.revision);
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Integration tests for C-header (`.h`) and Ghidra type-archive (`.gdt`) ingestion,
//! deterministic/idempotent `TypeId` assignment, adversarial `.gdt` parsing, and expanded
//! ELF `e_machine` -> `ArchId::Custom` mapping.

use std::env;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use flate2::Compression;
use flate2::write::DeflateEncoder;
use gndli_core::{
    Address, ArchId, DEFAULT_RAM_SPACE, Endianness, Function, ProgramDb, Provenance,
    ProvenanceKind, SymbolKind, TypeDef,
};
use gndli_loader::{
    DataModel, DiagnosticKind, LoadOptions, LoaderError, TypeArchiveFormat, TypeArchiveOptions,
    apply_optional_pdb_and_type_archives, apply_optional_type_archives, crc32,
    custom_arch_id_from_language, detect_type_archive_format, import_c_header_str,
    import_gdt_bytes, import_type_archive_bytes, import_type_archive_file, load_bytes, load_file,
};

fn make_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("gndli_ta_{tag}_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir temp");
    dir
}

#[test]
fn c_header_structs_unions_enums_bitfields_typedefs_and_protos() {
    let hdr = r#"
        #pragma once
        #define BUF_LEN 32
        #define FLAG_SHIFT (3)
        /* Multi-line
           header comment */
        extern "C" {
            struct Node;
            typedef struct Node {
                struct Node *next;
                uint8_t tag;
                uint32_t value;
                unsigned int kind : 3;
                unsigned int active : 1;
                char label[BUF_LEN];
            } Node, *NodePtr;

            struct __attribute__((packed)) PackedHdr {
                uint8_t magic;
                uint32_t len;
                uint16_t flags;
            };

            union Payload {
                uint64_t raw;
                uint8_t bytes[8];
            };

            enum Status {
                STATUS_OK = 0,
                STATUS_ERR = -1,
                STATUS_WAIT = (1 << 3) | 2,
                STATUS_NEXT
            };

            typedef int (*cmp_fn)(const void *a, const void *b);
            typedef unsigned long ulong_alias;

            extern int printf(const char *fmt, ...);
            void __attribute__((noreturn)) abort(void);
            int __stdcall win_callback(HANDLE h, DWORD code, cmp_fn cb);
            static inline int helper_inline(int x) { return x + 1; }
        }
    "#;

    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");
    let mut tx = db.begin();
    let f_printf = tx
        .add_function(
            Address::new(DEFAULT_RAM_SPACE, 0x1000),
            "printf@plt",
            Some(16),
            None,
            prov.clone(),
        )
        .expect("add printf");
    let f_abort = tx
        .add_function(
            Address::new(DEFAULT_RAM_SPACE, 0x1020),
            "abort@@GLIBC_2.2.5",
            Some(16),
            None,
            prov.clone(),
        )
        .expect("add abort");
    // Pre-existing signature on `win_callback` must NOT be overwritten.
    let existing_void = tx.intern_type(TypeDef::Void).expect("void");
    let existing_sig = tx
        .intern_type(TypeDef::FuncProto {
            ret: existing_void,
            params: Vec::new(),
            variadic: false,
            calling_conv: Some("custom".to_string()),
        })
        .expect("sig");
    let f_win = tx
        .add_function(
            Address::new(DEFAULT_RAM_SPACE, 0x1040),
            "win_callback",
            Some(16),
            Some(existing_sig),
            prov.clone(),
        )
        .expect("add win");
    let s_imp = tx
        .add_symbol(
            "imp.win_callback",
            Address::new(DEFAULT_RAM_SPACE, 0x2000),
            8,
            SymbolKind::Import,
            None,
            prov,
        )
        .expect("add sym");
    let _rev = tx.commit().expect("commit setup");

    assert_eq!(
        detect_type_archive_format(hdr.as_bytes()),
        Some(TypeArchiveFormat::CHeader)
    );
    let opts = TypeArchiveOptions::new().with_data_model(DataModel::lp64());
    let idx = import_c_header_str(&mut db, hdr, &opts).expect("import header");
    assert_eq!(idx.stats.format, TypeArchiveFormat::CHeader);
    assert_eq!(idx.stats.structs_defined, 2);
    assert_eq!(idx.stats.unions_defined, 1);
    assert_eq!(idx.stats.enums_defined, 1);
    assert_eq!(idx.stats.prototypes_parsed, 4);
    assert_eq!(idx.stats.functions_typed, 2);
    assert_eq!(idx.stats.symbols_typed, 1);

    let view = db.view();
    let types = view.types();

    let packed_id = idx.named_types["PackedHdr"];
    assert_eq!(types.size_of(packed_id).expect("size"), Some(7));
    if let Some(TypeDef::Struct {
        is_packed, fields, ..
    }) = types.get(packed_id)
    {
        assert!(*is_packed);
        assert_eq!(fields[0].offset, 0);
        assert_eq!(fields[1].offset, 1);
        assert_eq!(fields[2].offset, 5);
    } else {
        panic!("expected PackedHdr struct");
    }

    let node_id = idx.named_types["Node"];
    if let Some(TypeDef::Struct { fields, .. }) = types.get(node_id) {
        assert_eq!(fields[0].name, "next");
        assert_eq!(fields[0].offset, 0);
        assert_eq!(fields[1].name, "tag");
        assert_eq!(fields[1].offset, 8);
        assert_eq!(fields[2].name, "value");
        assert_eq!(fields[2].offset, 12);
        assert_eq!(fields[3].name, "kind");
        assert_eq!(fields[3].offset, 16);
        assert_eq!(fields[5].name, "label");
        assert_eq!(types.size_of(fields[5].ty).expect("label sz"), Some(32));
    } else {
        panic!("expected Node struct");
    }

    let status_id = idx.named_types["Status"];
    if let Some(TypeDef::Enum {
        signed, variants, ..
    }) = types.get(status_id)
    {
        assert!(*signed);
        assert_eq!(
            variants,
            &vec![
                ("STATUS_OK".to_string(), 0),
                ("STATUS_ERR".to_string(), -1),
                ("STATUS_WAIT".to_string(), 10),
                ("STATUS_NEXT".to_string(), 11),
            ]
        );
    } else {
        panic!("expected Status enum");
    }

    // `printf` is variadic; `abort` is noreturn; `win_callback` retains its existing signature.
    let pf_sig = view
        .function(f_printf)
        .expect("fn")
        .signature
        .expect("printf sig");
    assert!(matches!(
        types.get(pf_sig),
        Some(TypeDef::FuncProto { variadic: true, params, .. }) if params.len() == 1
    ));
    let ab = view.function(f_abort).expect("abort");
    assert!(ab.signature.is_some());
    assert!(ab.is_noreturn);
    assert_eq!(
        view.function(f_win).expect("win").signature,
        Some(existing_sig)
    );
    let imp_ty = view.symbol(s_imp).expect("sym").ty.expect("sym ty");
    assert!(matches!(
        types.get(imp_ty),
        Some(TypeDef::FuncProto {
            calling_conv: Some(cc),
            params,
            ..
        }) if cc == "__stdcall" && params.len() == 3
    ));

    // Idempotent re-import must keep revision and TypeIds completely unchanged.
    let rev_before = db.revision();
    let idx2 = import_c_header_str(&mut db, hdr, &opts).expect("re-import header");
    assert_eq!(idx2.stats.types_interned, 0);
    assert_eq!(idx2.stats.functions_typed, 0);
    assert_eq!(db.revision(), rev_before);
    assert_eq!(idx.named_types, idx2.named_types);
    assert_eq!(idx.prototypes, idx2.prototypes);

    // Determinism across two independent ProgramDbs.
    let mut db_a = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut db_b = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let ia = import_c_header_str(&mut db_a, hdr, &opts).expect("a");
    let ib = import_c_header_str(&mut db_b, hdr, &opts).expect("b");
    assert_eq!(ia.named_types, ib.named_types);
    assert_eq!(db_a.revision(), db_b.revision());
}

#[test]
fn c_header_data_models_and_error_cases() {
    let hdr = "typedef unsigned long my_ulong; typedef wchar_t my_wchar; typedef void *my_ptr;";
    for (model, exp_long, exp_wchar, exp_ptr) in [
        (DataModel::lp64(), 8u64, 4u64, 8u64),
        (DataModel::llp64(), 4, 2, 8),
        (DataModel::ilp32(), 4, 4, 4),
    ] {
        let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
        let idx = import_c_header_str(
            &mut db,
            hdr,
            &TypeArchiveOptions::new().with_data_model(model),
        )
        .expect("import");
        let t = db.view();
        assert_eq!(
            t.types().size_of(idx.named_types["my_ulong"]).expect("l"),
            Some(exp_long)
        );
        assert_eq!(
            t.types().size_of(idx.named_types["my_wchar"]).expect("w"),
            Some(exp_wchar)
        );
        assert_eq!(
            t.types().size_of(idx.named_types["my_ptr"]).expect("p"),
            Some(exp_ptr)
        );
    }

    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let opts = TypeArchiveOptions::new();
    assert!(matches!(
        import_c_header_str(&mut db, "   \n  ", &opts),
        Err(LoaderError::EmptyInput)
    ));
    assert!(matches!(
        import_c_header_str(&mut db, "/* unclosed", &opts),
        Err(LoaderError::TypeArchive(_))
    ));
    assert!(matches!(
        import_c_header_str(&mut db, "struct S { int x;", &opts),
        Err(LoaderError::TypeArchive(_))
    ));
    assert!(matches!(
        import_c_header_str(&mut db, "enum E { A,", &opts),
        Err(LoaderError::TypeArchive(_))
    ));
    assert!(matches!(
        import_c_header_str(&mut db, "}", &opts),
        Err(LoaderError::TypeArchive(_))
    ));
    assert!(matches!(
        import_type_archive_bytes(&mut db, b"\x00\x01\x02\x03", &opts),
        Err(LoaderError::TypeArchive(_))
    ));
}

#[test]
fn load_file_auto_imports_type_archives_and_rejects_symlinks() {
    let dir = make_temp_dir("load_file");
    let bin = dir.join("fw.bin");
    let hdr = dir.join("api.h");
    std::fs::write(&bin, [0x90u8; 16]).expect("write bin");
    std::fs::write(&hdr, "struct Regs { uint32_t ctrl; uint32_t stat; };").expect("write hdr");

    let opts = LoadOptions::new()
        .with_arch(ArchId::X86_64)
        .with_endian(Endianness::Little)
        .with_base_addr(0x1000)
        .with_type_archive_path(&hdr);
    let (db, report) = load_file(&bin, &opts).expect("load_file with header");
    assert!(
        report
            .diagnostics
            .iter()
            .any(|d| d.kind == DiagnosticKind::TypeArchive)
    );
    let has_regs = db
        .view()
        .types()
        .iter()
        .any(|(_, def)| matches!(def, TypeDef::Struct { name, size: 8, .. } if name == "Regs"));
    assert!(has_regs);

    #[cfg(unix)]
    {
        let link = dir.join("link.h");
        std::os::unix::fs::symlink(&hdr, &link).expect("symlink");
        let mut db2 = ProgramDb::new(ArchId::X86_64, Endianness::Little);
        assert!(matches!(
            import_type_archive_file(&mut db2, &link, &TypeArchiveOptions::new()),
            Err(LoaderError::TypeArchive(_))
        ));
    }
    let _rm = std::fs::remove_dir_all(&dir);
}

fn build_wrapped_gdt(ver: u32, payload: &[u8], corrupt_crc: bool) -> Vec<u8> {
    let mut blk = Vec::new();
    blk.extend_from_slice(&0x2e30_2126_34e9_2c20u64.to_be_bytes());
    blk.extend_from_slice(&ver.to_be_bytes());
    let name = b"Test";
    blk.extend_from_slice(&(name.len() as u16).to_be_bytes());
    blk.extend_from_slice(name);
    blk.extend_from_slice(&(name.len() as u16).to_be_bytes());
    blk.extend_from_slice(name);
    blk.extend_from_slice(&0u32.to_be_bytes());
    blk.extend_from_slice(&(payload.len() as u64).to_be_bytes());

    let mut out = Vec::new();
    out.extend_from_slice(&[0xac, 0xed, 0x00, 0x05, 0x77, blk.len() as u8]);
    out.extend_from_slice(&blk);

    let mut enc = DeflateEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(payload).expect("deflate");
    let compressed = enc.finish().expect("finish");

    let fname = b"FOLDER_ITEM";
    out.extend_from_slice(b"PK\x03\x04");
    out.extend_from_slice(&20u16.to_le_bytes());
    out.extend_from_slice(&0x0008u16.to_le_bytes()); // data descriptor flag
    out.extend_from_slice(&8u16.to_le_bytes()); // deflate
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(fname.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(fname);
    out.extend_from_slice(&compressed);
    out.extend_from_slice(b"PK\x07\x08");
    let sum = crc32(payload) ^ u32::from(corrupt_crc);
    out.extend_from_slice(&sum.to_le_bytes());
    out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out
}

#[test]
fn gdt_adversarial_validation_and_fuzz() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let opts = TypeArchiveOptions::new();

    assert!(matches!(
        import_gdt_bytes(&mut db, &[], &opts),
        Err(LoaderError::EmptyInput)
    ));
    assert!(matches!(
        import_gdt_bytes(&mut db, b"not a gdt", &opts),
        Err(LoaderError::TypeArchive(_))
    ));
    // Unsupported ItemSerializer version 2.
    let bad_ver = build_wrapped_gdt(2, &[0u8; 4096], false);
    assert!(detect_type_archive_format(&bad_ver) == Some(TypeArchiveFormat::GhidraGdt));
    assert!(matches!(
        import_gdt_bytes(&mut db, &bad_ver, &opts),
        Err(LoaderError::TypeArchive(_))
    ));
    // CRC-32 mismatch.
    let bad_crc = build_wrapped_gdt(1, &[0u8; 4096], true);
    let err = import_gdt_bytes(&mut db, &bad_crc, &opts).expect_err("must reject bad crc");
    assert!(err.to_string().contains("CRC-32"));

    // Declared uncompressed size above cap (zip bomb rejection before inflate).
    let mut small_opts = TypeArchiveOptions::new();
    small_opts.max_uncompressed_bytes = 512;
    let bomb = build_wrapped_gdt(1, &[0u8; 4096], false);
    let err = import_gdt_bytes(&mut db, &bomb, &small_opts).expect_err("must reject oversized");
    assert!(err.to_string().contains("exceeds limit"));

    // Bad DB4 header magic.
    let bad_db4 = build_wrapped_gdt(1, &[0u8; 4096], false);
    let err = import_gdt_bytes(&mut db, &bad_db4, &opts).expect_err("must reject bad db4 magic");
    assert!(err.to_string().contains("DB4 header magic"));

    // Unsupported DB4 version 2.
    let mut db4_v2 = vec![0u8; 4096 * 3];
    db4_v2[0..8].copy_from_slice(&0x2f30_312c_3429_2c2au64.to_be_bytes());
    db4_v2[16..20].copy_from_slice(&2u32.to_be_bytes());
    db4_v2[20..24].copy_from_slice(&4096u32.to_be_bytes());
    let wrapped_v2 = build_wrapped_gdt(1, &db4_v2, false);
    let err = import_gdt_bytes(&mut db, &wrapped_v2, &opts).expect_err("must reject db4 v2");
    assert!(err.to_string().contains("version 2"));

    // Deterministic mutation fuzz (100 samples, 0 panics).
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..100 {
        let mut mutated = wrapped_v2.clone();
        for _ in 0..4 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let pos = (seed as usize) % mutated.len();
            mutated[pos] ^= (seed & 0xff) as u8;
        }
        let _res = import_gdt_bytes(&mut db, &mutated, &opts);
    }
}

fn collect_gdt_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(e) => e,
            Err(_err) => continue,
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().and_then(|e| e.to_str()) == Some("gdt") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

#[test]
fn gdt_import_all_ghidra_12_2_archives_and_verify_contents() {
    let Some(sla_dir) = env::var_os("GONDELI_GHIDRA_SLA_DIR") else {
        return;
    };
    let features = PathBuf::from(sla_dir).join("../Features");
    if !features.is_dir() {
        return;
    }
    let files = collect_gdt_files(&features);
    assert!(!files.is_empty(), "expected .gdt files under {features:?}");

    let opts = TypeArchiveOptions::new();
    let mut loaded = 0usize;
    for path in &files {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown");
        let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
        let idx = import_type_archive_file(&mut db, path, &opts)
            .unwrap_or_else(|err| panic!("failed to import {name}: {err}"));
        let s = &idx.stats;
        assert_eq!(s.format, TypeArchiveFormat::GhidraGdt);
        if name == "rust-common.gdt" {
            assert!(idx.named_types.contains_key("String"));
            assert!(idx.named_types.contains_key("Str"));
            assert!(idx.named_types.contains_key("usize"));
            let rev1 = db.revision();
            let idx2 = import_type_archive_file(&mut db, path, &opts).expect("re-import rust");
            assert_eq!(idx2.stats.types_interned, 0);
            assert_eq!(db.revision(), rev1);
            assert_eq!(idx.named_types, idx2.named_types);
        } else if name == "generic_clib_64.gdt" {
            assert!(idx.prototypes.contains_key("printf"));
            assert!(idx.prototypes["printf"].variadic);
            assert!(idx.prototypes.contains_key("memcpy"));
            assert!(idx.prototypes.contains_key("malloc"));
            assert_eq!(idx.stats.data_model.pointer_bytes, 8);
            assert_eq!(idx.stats.data_model.long_bytes, 8);
            let rev1 = db.revision();
            let idx2 = import_type_archive_file(&mut db, path, &opts).expect("re-import clib64");
            assert_eq!(idx2.stats.types_interned, 0);
            assert_eq!(db.revision(), rev1);
        } else if name == "windows_vs12_32.gdt" {
            assert!(
                idx.prototypes
                    .values()
                    .any(|p| p.calling_conv.as_deref() == Some("__stdcall")),
                "expected __stdcall prototypes in windows_vs12_32.gdt"
            );
            assert!(idx.stats.prototypes_parsed > 1_000);
        } else if name == "windows_vs12_64.gdt" {
            assert_eq!(idx.stats.data_model.pointer_bytes, 8);
            assert_eq!(idx.stats.data_model.long_bytes, 4);
            assert!(idx.stats.prototypes_parsed > 1_000);
        } else if name == "mac_osx.gdt" {
            assert!(idx.stats.prototypes_parsed > 1_000);
        }
        drop(db);
        loaded += 1;
    }
    assert_eq!(loaded, files.len());
}

fn minimal_elf(is_64: bool, is_le: bool, e_machine: u16) -> Vec<u8> {
    let ehdr_len = if is_64 { 64 } else { 52 };
    let mut elf = vec![0u8; ehdr_len];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = if is_64 { 2 } else { 1 };
    elf[5] = if is_le { 1 } else { 2 };
    elf[6] = 1; // EV_CURRENT
    let w16 = |buf: &mut [u8], off: usize, v: u16| {
        let b = if is_le {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        };
        buf[off..off + 2].copy_from_slice(&b);
    };
    let w32 = |buf: &mut [u8], off: usize, v: u32| {
        let b = if is_le {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        };
        buf[off..off + 4].copy_from_slice(&b);
    };
    w16(&mut elf, 16, 2); // ET_EXEC
    w16(&mut elf, 18, e_machine);
    w32(&mut elf, 20, 1);
    if is_64 {
        w16(&mut elf, 52, 64);
    } else {
        w16(&mut elf, 40, 52);
    }
    elf
}

#[test]
fn expanded_elf_architecture_mappings_match_sleigh_language_hashes() {
    let cases = [
        (true, false, 21u16, "PowerPC:BE:64:default"),
        (false, false, 20u16, "PowerPC:BE:32:default"),
        (true, false, 43u16, "sparc:BE:64:default"),
        (true, true, 258u16, "Loongarch:LE:64:lp64d"),
        (false, true, 164u16, "Hexagon:LE:32:default"),
        (false, false, 4u16, "68000:BE:32:default"),
        (true, true, 247u16, "eBPF:LE:64:default"),
        (false, true, 105u16, "TI_MSP430:LE:16:default"),
        (false, true, 83u16, "avr8:LE:16:default"),
        (false, true, 94u16, "Xtensa:LE:32:default"),
    ];
    for (is_64, is_le, mach, expected_lang) in cases {
        let elf = minimal_elf(is_64, is_le, mach);
        let (_db, rep) = load_bytes(&elf, &LoadOptions::new())
            .unwrap_or_else(|err| panic!("failed e_machine={mach} ({expected_lang}): {err}"));
        assert_eq!(
            rep.arch,
            custom_arch_id_from_language(expected_lang),
            "{expected_lang}"
        );
    }
}

#[test]
fn review_630_anon_aggregates_custom_ptr_bitfield_and_fail_closed() {
    // MAJOR-1: Distinct headers with anonymous structs/unions must never alias one another,
    // while re-importing the same header remains idempotent (structural deduplication).
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let opts = TypeArchiveOptions::new().with_data_model(DataModel::lp64());
    let hdr_a = "typedef struct { uint32_t x; } Foo; typedef union { uint8_t a; } U1;";
    let hdr_b = "typedef struct { uint64_t a; uint64_t b; } Bar; typedef union { uint64_t z; } U2;";
    let ia = import_c_header_str(&mut db, hdr_a, &opts).expect("hdr_a");
    let ib = import_c_header_str(&mut db, hdr_b, &opts).expect("hdr_b");
    let foo = ia.named_types["Foo"];
    let bar = ib.named_types["Bar"];
    let u1 = ia.named_types["U1"];
    let u2 = ib.named_types["U2"];
    assert_ne!(foo, bar);
    assert_ne!(u1, u2);
    let view = db.view();
    assert_eq!(view.types().size_of(foo).expect("foo sz"), Some(4));
    assert_eq!(view.types().size_of(bar).expect("bar sz"), Some(16));
    assert_eq!(view.types().size_of(u1).expect("u1 sz"), Some(1));
    assert_eq!(view.types().size_of(u2).expect("u2 sz"), Some(8));
    let rev_before = db.revision();
    let ia2 = import_c_header_str(&mut db, hdr_a, &opts).expect("re-import hdr_a");
    assert_eq!(ia2.stats.types_interned, 0);
    assert_eq!(ia2.stats.structs_defined, 0);
    assert_eq!(ia2.stats.unions_defined, 0);
    assert_eq!(db.revision(), rev_before);

    // MINOR-5: Non-packed bitfield overflow aligns to storage unit alignment (`falign`), not byte.
    let bf_hdr = "struct BfAlign { uint32_t a : 3; uint32_t b : 30; };";
    let ibf = import_c_header_str(&mut db, bf_hdr, &opts).expect("bf");
    let bf_id = ibf.named_types["BfAlign"];
    if let Some(TypeDef::Struct { fields, size, .. }) = db.view().types().get(bf_id) {
        assert_eq!(fields[0].offset, 0);
        assert_eq!(fields[1].offset, 4);
        assert_eq!(*size, 8);
    } else {
        panic!("expected BfAlign struct");
    }

    // MINOR-2: Fail closed on invalid/overflowing literals, div/mod by zero, bad array lengths.
    for bad in [
        "enum E { X = 0x1000000000000000000000000000000000 };",
        "enum E { X = 09 };",
        "enum E { X = 1 / 0 };",
        "enum E { X = 1 % 0 };",
        "struct S { char a[-1]; };",
        "struct S { char a[1 << 70]; };",
    ] {
        let mut tdb = ProgramDb::new(ArchId::X86_64, Endianness::Little);
        let err = import_c_header_str(&mut tdb, bad, &opts)
            .expect_err(&format!("expected error for `{bad}`"));
        assert!(matches!(err, LoaderError::TypeArchive(_)), "{bad}: {err}");
    }

    // MINOR-3: Reject negative DB4 master root and negative interior key count.
    let mut neg_root = vec![0u8; 4096 * 3];
    neg_root[0..8].copy_from_slice(&0x2f30_312c_3429_2c2au64.to_be_bytes());
    neg_root[16..20].copy_from_slice(&1u32.to_be_bytes());
    neg_root[20..24].copy_from_slice(&4096u32.to_be_bytes());
    neg_root[4096 + 5] = 9; // NODE_DB_PARAMS
    neg_root[4096 + 5 + 6..4096 + 5 + 10].copy_from_slice(&(-1i32).to_be_bytes());
    let wrapped_nr = build_wrapped_gdt(1, &neg_root, false);
    assert!(
        import_gdt_bytes(&mut db, &wrapped_nr, &opts)
            .expect_err("must reject negative master_root")
            .to_string()
            .contains("master table root")
    );

    let mut neg_kc = neg_root.clone();
    neg_kc[4096 + 5 + 6..4096 + 5 + 10].copy_from_slice(&1i32.to_be_bytes());
    neg_kc[4096 * 2 + 1..4096 * 2 + 5].copy_from_slice(&1u32.to_be_bytes());
    neg_kc[4096 * 2 + 5] = 0; // NODE_LONGKEY_INTERIOR
    neg_kc[4096 * 2 + 6..4096 * 2 + 10].copy_from_slice(&(-1i32).to_be_bytes());
    let wrapped_nkc = build_wrapped_gdt(1, &neg_kc, false);
    assert!(
        import_gdt_bytes(&mut db, &wrapped_nkc, &opts)
            .expect_err("must reject negative interior kc")
            .to_string()
            .contains("negative DB4 interior key count")
    );

    // MINOR-4: `max_types` checks structural reuse first and never inflates enum/typedef counts.
    let mut cap_db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let _seed = import_c_header_str(&mut cap_db, "typedef int my_i;", &opts).expect("seed");
    let capped_opts = TypeArchiveOptions::new()
        .with_data_model(DataModel::lp64())
        .with_max_types(0);
    let capped = import_c_header_str(
        &mut cap_db,
        "enum SkippedEnum { A = 1 }; typedef unsigned short skipped_u16;",
        &capped_opts,
    )
    .expect("capped import must still reuse already-interned void");
    assert_eq!(capped.stats.types_interned, 0);
    assert_eq!(capped.stats.enums_defined, 0);
    assert_eq!(capped.stats.typedefs_defined, 0);
    assert!(!capped.named_types.contains_key("SkippedEnum"));
    assert!(!capped.named_types.contains_key("skipped_u16"));
    assert!(capped.stats.skipped_items > 0);

    // MAJOR-3 (loader): 32-bit custom-ISA ELF (`PowerPC:BE:32`) uses 4-byte ptr/long via load_file
    // for both C headers and `.gdt` archives (does not override `.gdt` metadata with LP64).
    let dir = make_temp_dir("ppc32");
    let elf_path = dir.join("ppc32.elf");
    let hdr_path = dir.join("types.h");
    std::fs::write(&elf_path, minimal_elf(false, false, 20)).expect("write elf");
    std::fs::write(
        &hdr_path,
        "typedef void *ppc_ptr_t; typedef unsigned long ppc_ulong_t;",
    )
    .expect("write hdr");
    let (ppc_db, _rep) = load_file(
        &elf_path,
        &LoadOptions::new().with_type_archive_path(&hdr_path),
    )
    .expect("load ppc32");
    let pview = ppc_db.view();
    for (tid, def) in pview.types().iter() {
        if let TypeDef::Typedef { name, .. } = def
            && matches!(name.as_str(), "ppc_ptr_t" | "ppc_ulong_t")
        {
            assert_eq!(pview.types().size_of(tid).expect("sz"), Some(4), "{name}");
        }
    }
    let _rm = std::fs::remove_dir_all(&dir);
}

#[test]
fn symbol_normalization_and_calling_conv_propagation() {
    let hdr = r#"
        int __cdecl foo(int x);
        int __stdcall bar(int a, int b);
        int __fastcall baz(int x);
        int _exit(int code);
        void exit(int code);
        int _stricmp(const char *a, const char *b);
        int stricmp(const char *a);
        int qux(void);
        int Ordinal_42(void);
    "#;

    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");
    let mut tx = db.begin();
    let f_single_at = tx
        .add_function(
            Address::new(DEFAULT_RAM_SPACE, 0x1000),
            "foo@GLIBC_2.2.5",
            Some(8),
            None,
            prov.clone(),
        )
        .expect("f_single_at");
    let f_double_at = tx
        .add_function(
            Address::new(DEFAULT_RAM_SPACE, 0x1010),
            "bar@@GLIBC_2.34",
            Some(8),
            None,
            prov.clone(),
        )
        .expect("f_double_at");
    let f_macho = tx
        .add_function(
            Address::new(DEFAULT_RAM_SPACE, 0x1020),
            "_foo",
            Some(8),
            None,
            prov.clone(),
        )
        .expect("f_macho");
    let f_imp1 = tx
        .add_function(
            Address::new(DEFAULT_RAM_SPACE, 0x1030),
            "__imp_bar",
            Some(8),
            None,
            prov.clone(),
        )
        .expect("f_imp1");
    let f_imp2 = tx
        .add_function(
            Address::new(DEFAULT_RAM_SPACE, 0x1040),
            "__imp__baz",
            Some(8),
            None,
            prov.clone(),
        )
        .expect("f_imp2");
    let f_dll = tx
        .add_function(
            Address::new(DEFAULT_RAM_SPACE, 0x1050),
            "KERNEL32.dll!bar",
            Some(8),
            None,
            prov.clone(),
        )
        .expect("f_dll");
    let f_multi_bang = tx
        .add_function(
            Address::new(DEFAULT_RAM_SPACE, 0x1060),
            "outer!INNER.dll!qux",
            Some(8),
            None,
            prov.clone(),
        )
        .expect("f_multi_bang");
    let f_exact_under = tx
        .add_function(
            Address::new(DEFAULT_RAM_SPACE, 0x1070),
            "_exit",
            Some(8),
            None,
            prov.clone(),
        )
        .expect("f_exact_under");
    let f_imp_under = tx
        .add_function(
            Address::new(DEFAULT_RAM_SPACE, 0x1080),
            "__imp__stricmp",
            Some(8),
            None,
            prov.clone(),
        )
        .expect("f_imp_under");
    let f_ord_hash = tx
        .add_function(
            Address::new(DEFAULT_RAM_SPACE, 0x1090),
            "KERNEL32.dll!#123",
            Some(8),
            None,
            prov.clone(),
        )
        .expect("f_ord_hash");
    let f_ord_named = tx
        .add_function(
            Address::new(DEFAULT_RAM_SPACE, 0x10a0),
            "KERNEL32.dll!Ordinal_42",
            Some(8),
            None,
            prov.clone(),
        )
        .expect("f_ord_named");
    let f_keep_cc = tx.alloc_func_id();
    tx.put_function(
        Function::new(
            f_keep_cc,
            Address::new(DEFAULT_RAM_SPACE, 0x10b0),
            "foo@plt",
            prov.clone(),
        )
        .with_calling_conv(Some("custom_cc".to_string())),
    )
    .expect("f_keep_cc");

    let s_single_at = tx
        .add_symbol(
            "foo@GLIBC_2.2.5",
            Address::new(DEFAULT_RAM_SPACE, 0),
            0,
            SymbolKind::Import,
            None,
            prov.clone(),
        )
        .expect("s_single_at");
    let s_dll = tx
        .add_symbol(
            "KERNEL32.dll!bar",
            Address::new(DEFAULT_RAM_SPACE, 0),
            0,
            SymbolKind::Import,
            None,
            prov.clone(),
        )
        .expect("s_dll");
    let s_imp2 = tx
        .add_symbol(
            "__imp__baz",
            Address::new(DEFAULT_RAM_SPACE, 0),
            0,
            SymbolKind::Import,
            None,
            prov.clone(),
        )
        .expect("s_imp2");
    let s_macho = tx
        .add_symbol(
            "_foo",
            Address::new(DEFAULT_RAM_SPACE, 0),
            0,
            SymbolKind::Import,
            None,
            prov.clone(),
        )
        .expect("s_macho");
    let s_ord_named = tx
        .add_symbol(
            "KERNEL32.dll!Ordinal_42",
            Address::new(DEFAULT_RAM_SPACE, 0),
            0,
            SymbolKind::Import,
            None,
            prov,
        )
        .expect("s_ord_named");
    let _rev = tx.commit().expect("commit setup");

    let opts = TypeArchiveOptions::new().with_data_model(DataModel::lp64());
    let idx = import_c_header_str(&mut db, hdr, &opts).expect("import header");
    assert_eq!(idx.stats.functions_typed, 10);
    assert_eq!(idx.stats.symbols_typed, 4);

    let view = db.view();
    let foo_tid = idx.prototypes["foo"].type_id;
    let bar_tid = idx.prototypes["bar"].type_id;
    let baz_tid = idx.prototypes["baz"].type_id;
    let qux_tid = idx.prototypes["qux"].type_id;
    let uexit_tid = idx.prototypes["_exit"].type_id;
    let ustricmp_tid = idx.prototypes["_stricmp"].type_id;

    let fn_single = view.function(f_single_at).expect("fn");
    assert_eq!(fn_single.signature, Some(foo_tid));
    assert_eq!(fn_single.calling_conv.as_deref(), Some("__cdecl"));

    let fn_double = view.function(f_double_at).expect("fn");
    assert_eq!(fn_double.signature, Some(bar_tid));
    assert_eq!(fn_double.calling_conv.as_deref(), Some("__stdcall"));

    let fn_macho = view.function(f_macho).expect("fn");
    assert_eq!(fn_macho.signature, Some(foo_tid));
    assert_eq!(fn_macho.calling_conv.as_deref(), Some("__cdecl"));

    let fn_imp1 = view.function(f_imp1).expect("fn");
    assert_eq!(fn_imp1.signature, Some(bar_tid));
    assert_eq!(fn_imp1.calling_conv.as_deref(), Some("__stdcall"));

    let fn_imp2 = view.function(f_imp2).expect("fn");
    assert_eq!(fn_imp2.signature, Some(baz_tid));
    assert_eq!(fn_imp2.calling_conv.as_deref(), Some("__fastcall"));

    let fn_dll = view.function(f_dll).expect("fn");
    assert_eq!(fn_dll.signature, Some(bar_tid));
    assert_eq!(fn_dll.calling_conv.as_deref(), Some("__stdcall"));

    let fn_mb = view.function(f_multi_bang).expect("fn");
    assert_eq!(fn_mb.signature, Some(qux_tid));
    assert_eq!(fn_mb.calling_conv, None);

    // Verbatim underscore-prefixed prototypes take precedence over stripped names.
    assert_eq!(
        view.function(f_exact_under).expect("fn").signature,
        Some(uexit_tid)
    );
    assert_eq!(
        view.function(f_imp_under).expect("fn").signature,
        Some(ustricmp_tid)
    );

    // Ordinals remain module-qualified and never falsely match across DLLs.
    assert_eq!(view.function(f_ord_hash).expect("fn").signature, None);
    assert_eq!(view.function(f_ord_named).expect("fn").signature, None);

    // Pre-existing explicit calling convention on Function is preserved.
    let fn_keep = view.function(f_keep_cc).expect("fn");
    assert_eq!(fn_keep.signature, Some(foo_tid));
    assert_eq!(fn_keep.calling_conv.as_deref(), Some("custom_cc"));

    assert_eq!(view.symbol(s_single_at).expect("sym").ty, Some(foo_tid));
    assert_eq!(view.symbol(s_dll).expect("sym").ty, Some(bar_tid));
    assert_eq!(view.symbol(s_imp2).expect("sym").ty, Some(baz_tid));
    assert_eq!(view.symbol(s_macho).expect("sym").ty, Some(foo_tid));
    assert_eq!(view.symbol(s_ord_named).expect("sym").ty, None);

    let rev_before = db.revision();
    let idx2 = import_c_header_str(&mut db, hdr, &opts).expect("re-import");
    assert_eq!(idx2.stats.functions_typed, 0);
    assert_eq!(idx2.stats.symbols_typed, 0);
    assert_eq!(db.revision(), rev_before);
}

#[test]
fn apply_optional_pdb_and_type_archives_wrapper_works_on_load_bytes() {
    let dir = make_temp_dir("apply_opt");
    let hdr = dir.join("api.h");
    std::fs::write(&hdr, "struct DevCfg { uint32_t rate; };").expect("write hdr");

    let empty_opts = LoadOptions::new()
        .with_arch(ArchId::X86_64)
        .with_endian(Endianness::Little)
        .with_base_addr(0x1000);
    let (mut db, mut report) = load_bytes(&[0x90u8; 8], &empty_opts).expect("load_bytes");
    let rev0 = db.revision();
    apply_optional_pdb_and_type_archives(&mut db, &mut report, &empty_opts).expect("noop");
    assert_eq!(db.revision(), rev0);
    assert!(
        !report
            .diagnostics
            .iter()
            .any(|d| d.kind == DiagnosticKind::TypeArchive)
    );

    let opts = empty_opts.with_type_archive_path(&hdr);
    apply_optional_pdb_and_type_archives(&mut db, &mut report, &opts).expect("apply wrapper");
    assert_eq!(report.revision, db.revision());
    assert!(
        report
            .diagnostics
            .iter()
            .any(|d| d.kind == DiagnosticKind::TypeArchive)
    );
    assert!(
        db.view().types().iter().any(
            |(_, def)| matches!(def, TypeDef::Struct { name, size: 4, .. } if name == "DevCfg")
        )
    );

    // Direct helper call is also idempotent and rejects symlinks.
    let rev1 = db.revision();
    apply_optional_type_archives(&mut db, &mut report, &opts).expect("re-apply");
    assert_eq!(db.revision(), rev1);

    #[cfg(unix)]
    {
        let link = dir.join("link.h");
        std::os::unix::fs::symlink(&hdr, &link).expect("symlink");
        let link_opts = LoadOptions::new().with_type_archive_path(&link);
        assert!(matches!(
            apply_optional_type_archives(&mut db, &mut report, &link_opts),
            Err(LoaderError::TypeArchive(_))
        ));
    }
    let _rm = std::fs::remove_dir_all(&dir);
}

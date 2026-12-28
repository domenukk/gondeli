//! Integration tests against the 4-architecture `eval/corpus_out/` ELF binaries.

use std::path::{Path, PathBuf};

use gndli_core::{
    Address, ArchId, DEFAULT_RAM_SPACE, Endianness, MemoryWal, Perms, ProgramDb, ProgramError,
    SymbolKind, TypeDef, WalSink,
};
use gndli_loader::{
    ARM_TMODE_ARM, ARM_TMODE_MASK, ARM_TMODE_THUMB, BinaryFormat, DiagnosticKind, LoadOptions,
    PackerInfo, compute_byte_signatures, diff_programs, load_bytes, load_file, load_into,
};

fn corpus_root() -> Option<PathBuf> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../eval/corpus_out");
    if path.join("manifest.json").is_file() {
        Some(path)
    } else {
        None
    }
}

#[test]
fn load_four_arch_corpus_elfs() {
    let Some(root) = corpus_root() else {
        return;
    };

    let targets = [
        ("gcc", ArchId::X86_64),
        ("aarch64-linux-gnu-gcc", ArchId::Aarch64),
        ("arm-linux-gnueabihf-gcc", ArchId::Arm),
        ("riscv64-linux-gnu-gcc", ArchId::Riscv64),
    ];

    for (compiler, expected_arch) in targets {
        for opt in ["O0", "O3"] {
            for stripped in [false, true] {
                let suffix = if stripped { ".stripped.elf" } else { ".elf" };
                let bin_path = root
                    .join(compiler)
                    .join(opt)
                    .join(format!("01_control_flow{suffix}"));
                let (db, report) =
                    load_file(&bin_path, &LoadOptions::new()).expect("corpus ELF must load");

                assert_eq!(report.format, BinaryFormat::Elf, "{bin_path:?}");
                assert_eq!(report.arch, expected_arch, "{bin_path:?}");
                assert_eq!(report.endian, Endianness::Little, "{bin_path:?}");
                assert_eq!(report.packer, PackerInfo::None, "{bin_path:?}");
                assert_eq!(report.revision.seq, 1, "single atomic tx for {bin_path:?}");
                assert!(report.segment_count >= 2, "{bin_path:?}");
                assert!(!report.entry_points.is_empty(), "{bin_path:?}");

                let view = db.view();
                let entry = report.entry_points[0];
                let entry_perms = view
                    .permissions_at(entry)
                    .expect("entry point must be mapped");
                assert!(
                    entry_perms.contains(Perms::EXECUTE),
                    "entry {entry} must be executable in {bin_path:?} (perms={entry_perms})"
                );

                // Unmapped high address must fail with `Unmapped`.
                let unmapped = Address::new(DEFAULT_RAM_SPACE, 0x0000_7fff_dead_0000);
                assert!(
                    matches!(view.read_u8(unmapped), Err(ProgramError::Unmapped(_))),
                    "expected Unmapped at {unmapped}"
                );

                // `.bss` section must read as all zeros.
                let bss_syms: Vec<_> = view
                    .symbols_by_name(".bss")
                    .into_iter()
                    .filter(|s| s.kind == SymbolKind::Section && s.size > 0)
                    .collect();
                if let Some(bss) = bss_syms.first() {
                    let probe_len = bss.size.min(64) as usize;
                    let zeros = view
                        .read_bytes(bss.addr, probe_len)
                        .expect(".bss must read as zeros");
                    assert!(
                        zeros.iter().all(|&b| b == 0),
                        ".bss not zero in {bin_path:?}"
                    );
                }

                if stripped {
                    assert!(
                        report
                            .diagnostics
                            .iter()
                            .any(|d| d.kind == DiagnosticKind::StrippedSymbols),
                        "stripped ELF should emit StrippedSymbols diagnostic: {bin_path:?}"
                    );
                } else {
                    assert!(report.symbol_count > 10, "{bin_path:?}");
                    assert!(report.function_count > 0, "{bin_path:?}");
                    assert!(
                        view.function_by_name("main").is_some(),
                        "unstripped ELF should contain `main`: {bin_path:?}"
                    );
                    assert!(
                        !view.types().is_empty(),
                        "DWARF types should be imported for unstripped {bin_path:?}"
                    );
                    let has_lines = view.annotations().any(|a| a.key == "dwarf.line");
                    assert!(
                        has_lines,
                        "DWARF line annotations should exist for {bin_path:?}"
                    );
                }

                // RISC-V uses RELA for `.init_array` with zero on-disk bytes; verify constructor
                // resolution picks it up.
                if expected_arch == ArchId::Riscv64 {
                    assert!(
                        report.entry_points.len() >= 2,
                        "riscv64 should resolve .init_array constructor: {bin_path:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn arm_thumb_mapping_symbols_and_entry_normalization() {
    let Some(root) = corpus_root() else {
        return;
    };
    let path = root.join("arm-linux-gnueabihf-gcc/O0/01_control_flow.elf");
    let (db, report) = load_file(&path, &LoadOptions::new()).expect("ARM ELF must load");
    let view = db.view();

    // Primary entry point has raw LSB=1 (0x439) in this Thumb-2 binary -> normalized even!
    let entry = report.entry_points[0];
    assert_eq!(entry.offset & 1, 0, "Thumb entry LSB must be cleared");
    let paints_at_entry = view.context_paints_at(entry);
    assert!(
        paints_at_entry
            .iter()
            .any(|p| p.mask == ARM_TMODE_MASK && p.value == ARM_TMODE_THUMB),
        "Thumb entry {entry} must have TMode=1 ContextPaint"
    );

    // Every normalized function entry must be even.
    for func in view.functions() {
        assert_eq!(
            func.entry.offset & 1,
            0,
            "function `{}` at {} still has odd Thumb bit",
            func.name,
            func.entry
        );
    }

    // Both `$t` (Thumb) and `$a` (ARM) paints plus `$d` annotations should be emitted.
    let has_thumb = view
        .context_paints()
        .any(|p| p.mask == ARM_TMODE_MASK && p.value == ARM_TMODE_THUMB);
    let has_arm = view
        .context_paints()
        .any(|p| p.mask == ARM_TMODE_MASK && p.value == ARM_TMODE_ARM);
    let has_data = view
        .annotations()
        .any(|a| a.key == "loader.arm_mapping" && a.text.starts_with("$d:"));
    assert!(has_thumb, "expected $t ContextPaint");
    assert!(has_arm, "expected $a ContextPaint");
    assert!(has_data, "expected $d loader.arm_mapping annotation");

    // Stripped ARM binary must still clear entry LSB and attach Thumb context paint.
    let stripped_path = root.join("arm-linux-gnueabihf-gcc/O0/01_control_flow.stripped.elf");
    let (sdb, sreport) =
        load_file(&stripped_path, &LoadOptions::new()).expect("stripped ARM ELF must load");
    let sentry = sreport.entry_points[0];
    assert_eq!(sentry.offset & 1, 0);
    assert!(
        sdb.view()
            .context_paints_at(sentry)
            .iter()
            .any(|p| p.mask == ARM_TMODE_MASK && p.value == ARM_TMODE_THUMB),
        "stripped ARM Thumb entry must still receive TMode=1 paint"
    );
}

#[test]
fn dwarf_recursive_struct_and_toggle_and_corrupt_section() {
    let Some(root) = corpus_root() else {
        return;
    };
    let path = root.join("gcc/O0/05_linked_list.elf");
    let bytes = std::fs::read(&path).expect("read linked list ELF");

    let (db, _report) = load_bytes(&bytes, &LoadOptions::new()).expect("load linked list ELF");
    let view = db.view();
    let types = view.types();
    types.validate_all().expect("type store must remain valid");

    let node = types.iter().find_map(|(id, def)| match def {
        TypeDef::Struct { name, fields, .. } if name == "Node" => Some((id, fields)),
        _ => None,
    });
    let (node_id, fields) = node.expect("expected DWARF `struct Node`");
    let has_self_ptr = fields.iter().any(|f| {
        f.name == "next"
            && matches!(
                types.get(f.ty),
                Some(TypeDef::Pointer { pointee, .. }) if *pointee == node_id
            )
    });
    assert!(
        has_self_ptr,
        "`Node.next` should point directly to `Node` ({node_id})"
    );

    // Disabling DWARF yields an empty TypeStore and no `dwarf.line` annotations.
    let (db_nodwarf, _) =
        load_bytes(&bytes, &LoadOptions::new().with_load_dwarf(false)).expect("load without DWARF");
    assert!(db_nodwarf.view().types().is_empty());
    assert!(
        !db_nodwarf
            .view()
            .annotations()
            .any(|a| a.key == "dwarf.line")
    );

    // Corrupting `.debug_info` must not panic or abort loading; it emits a `Dwarf` diagnostic.
    let mut corrupted = bytes.clone();
    let obj = object::File::parse(corrupted.as_slice()).expect("parse ELF");
    let debug_range = <object::File<'_> as object::Object>::section_by_name(&obj, ".debug_info")
        .and_then(|s| <object::Section<'_, '_> as object::ObjectSection>::file_range(&s))
        .expect(".debug_info range");
    let start = debug_range.0 as usize;
    let end = (debug_range.0 + debug_range.1) as usize;
    for byte in &mut corrupted[start..end] {
        *byte = 0xff;
    }
    let (_cdb, creport) =
        load_bytes(&corrupted, &LoadOptions::new()).expect("corrupt DWARF must degrade gracefully");
    assert!(
        creport
            .diagnostics
            .iter()
            .any(|d| d.kind == DiagnosticKind::Dwarf),
        "expected Dwarf diagnostic warning on corrupted .debug_info"
    );
}

#[test]
fn pie_rebase_bss_toggle_and_wal_replay() {
    let Some(root) = corpus_root() else {
        return;
    };
    let path = root.join("gcc/O0/01_control_flow.elf");
    let bytes = std::fs::read(&path).expect("read x86_64 ELF");

    let (orig_db, orig_rep) = load_bytes(&bytes, &LoadOptions::new()).expect("load orig");
    let rebase_base = 0x0000_5555_5555_4000u64;
    let (rebased_db, rebased_rep) =
        load_bytes(&bytes, &LoadOptions::new().with_base_addr(rebase_base)).expect("load rebased");

    assert_eq!(rebased_rep.base_addr, rebase_base);
    let delta = rebase_base - orig_rep.base_addr;
    assert_eq!(
        rebased_rep.entry_points[0].offset,
        orig_rep.entry_points[0].offset + delta
    );
    let orig_main = orig_db.view().function_by_name("main").expect("main").entry;
    let rebased_main = rebased_db
        .view()
        .function_by_name("main")
        .expect("rebased main")
        .entry;
    assert_eq!(rebased_main.offset, orig_main.offset + delta);
    if orig_rep.entry_points.len() >= 2 {
        assert_eq!(
            rebased_rep.entry_points[1].offset,
            orig_rep.entry_points[1].offset + delta,
            ".init_array relative reloc must be shifted by rebase delta"
        );
    }

    // Disabling zero-fill makes `.bss` tail unreadable (`Unmapped`).
    let (nz_db, _) = load_bytes(&bytes, &LoadOptions::new().with_zero_fill_bss(false))
        .expect("load without bss zero-fill");
    let bss = nz_db
        .view()
        .symbols_by_name(".bss")
        .into_iter()
        .find(|s| s.kind == SymbolKind::Section && s.size > 0)
        .expect(".bss symbol")
        .addr;
    assert!(matches!(
        nz_db.view().read_u8(bss),
        Err(ProgramError::Unmapped(_))
    ));

    // WAL replay into a fresh `ProgramDb` produces the exact same revision digest.
    let wal = MemoryWal::new();
    let mut wal_db =
        ProgramDb::with_wal(ArchId::X86_64, Endianness::Little, wal).expect("open wal db");
    let wal_rep = load_into(&mut wal_db, &bytes, &LoadOptions::new()).expect("load into wal db");
    assert_eq!(wal_rep.revision.seq, 1);
    assert_eq!(wal_rep.revision.digest, orig_rep.revision.digest);

    let mut replay_wal = MemoryWal::new();
    for rec in wal_db
        .wal()
        .expect("wal present")
        .replay()
        .expect("replay records")
    {
        replay_wal.append(&rec).expect("append record");
    }
    let replayed =
        ProgramDb::with_wal(ArchId::X86_64, Endianness::Little, replay_wal).expect("replay wal");
    assert_eq!(replayed.revision(), wal_rep.revision);
}

#[test]
fn diff_corpus_o0_vs_o2_is_deterministic() {
    let Some(root) = corpus_root() else {
        return;
    };
    let (db_o0, _) = load_file(
        root.join("gcc/O0/01_control_flow.elf"),
        &LoadOptions::new().with_load_dwarf(false),
    )
    .expect("load O0");
    let (db_o2, _) = load_file(
        root.join("gcc/O2/01_control_flow.elf"),
        &LoadOptions::new().with_load_dwarf(false),
    )
    .expect("load O2");

    let v0 = db_o0.view();
    let v2 = db_o2.view();
    let s0 = compute_byte_signatures(&v0);
    let s2 = compute_byte_signatures(&v2);

    let d1 = diff_programs(&v0, &v2, &s0, &s2);
    let d2 = diff_programs(&v0, &v2, &s0, &s2);
    assert_eq!(d1, d2, "diff_programs must be deterministic");
    assert!(d1.similarity_bps > 0);
    assert!(
        d1.matched
            .iter()
            .any(|m| m.name_a == "main" && m.name_b == "main"),
        "expected `main` to match between -O0 and -O2"
    );

    let self_diff = diff_programs(&v0, &v0, &s0, &s0);
    // Size-0 ELF CRT stubs match by `ExactName` (9_500 bps) while sized functions match by
    // `ExactBytes` (10_000 bps), so weighted self-similarity is >= 9_500 with 0 unmatched.
    assert!(
        self_diff.similarity_bps >= 9_500,
        "expected self-similarity >= 9500, got {}",
        self_diff.similarity_bps
    );
    assert!(self_diff.unmatched_a.is_empty());
    assert!(self_diff.unmatched_b.is_empty());
}

#[test]
fn dwarf_attaches_function_signatures() {
    let Some(root) = corpus_root() else {
        return;
    };

    // 1. Struct-pointer & by-value struct parameters.
    let (db_struct, _) = load_file(
        root.join("gcc/O0/04_nested_structs.elf"),
        &LoadOptions::new(),
    )
    .expect("load nested structs");
    let v_struct = db_struct.view();
    let score = v_struct
        .function_by_name("score_record")
        .expect("score_record present");
    let score_sig = score
        .signature
        .expect("score_record must have DWARF signature");
    let Some(TypeDef::FuncProto {
        ret,
        params,
        variadic,
        ..
    }) = v_struct.get_type(score_sig)
    else {
        panic!("expected FuncProto for score_record");
    };
    assert!(!variadic);
    assert_eq!(params.len(), 1);
    assert_eq!(params[0].name.as_deref(), Some("rec"));
    assert!(
        matches!(
            v_struct.get_type(params[0].ty),
            Some(TypeDef::Pointer { .. })
        ),
        "rec must be a pointer type"
    );
    let ret_resolved = v_struct
        .types()
        .resolve_typedefs(*ret)
        .expect("resolve score_record return typedef");
    assert!(matches!(
        v_struct.get_type(ret_resolved),
        Some(TypeDef::Int { bits: 64, .. })
    ));

    // 2. Self-referential linked-list struct-pointer signatures.
    let (db_list, _) = load_file(root.join("gcc/O0/05_linked_list.elf"), &LoadOptions::new())
        .expect("load linked list");
    let v_list = db_list.view();
    let rev = v_list
        .function_by_name("reverse_list")
        .expect("reverse_list present");
    assert!(
        rev.signature
            .and_then(|s| v_list.get_type(s))
            .is_some_and(|td| matches!(td, TypeDef::FuncProto { params, .. } if params.len() == 1)),
        "reverse_list must expose 1-param FuncProto"
    );

    // 3. Bitfield struct pointer signature.
    let (db_bf, _) = load_file(root.join("gcc/O0/07_bitfields.elf"), &LoadOptions::new())
        .expect("load bitfields");
    let v_bf = db_bf.view();
    let digest = v_bf
        .function_by_name("digest_hdr")
        .expect("digest_hdr present");
    assert!(
        digest
            .signature
            .and_then(|s| v_bf.get_type(s))
            .is_some_and(|td| matches!(td, TypeDef::FuncProto { params, .. } if params.len() == 1)),
        "digest_hdr must expose 1-param FuncProto"
    );

    // 4. Variadic signature (`DW_TAG_unspecified_parameters` -> `variadic = true`).
    let (db_var, _) = load_file(root.join("gcc/O0/09_variadics.elf"), &LoadOptions::new())
        .expect("load variadics");
    let v_var = db_var.view();
    let fold = v_var
        .function_by_name("tagged_fold")
        .expect("tagged_fold present");
    let fold_sig = fold
        .signature
        .expect("tagged_fold must have DWARF signature");
    let Some(TypeDef::FuncProto {
        params: vparams,
        variadic: is_var,
        ..
    }) = v_var.get_type(fold_sig)
    else {
        panic!("expected FuncProto for tagged_fold");
    };
    assert!(*is_var, "tagged_fold must be marked variadic");
    assert_eq!(vparams.len(), 1);
}

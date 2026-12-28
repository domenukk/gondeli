//! Unified ELF / PE / Mach-O loader backed by `object` (and optional `gimli` DWARF import).

use std::collections::BTreeMap;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, ArchId, Endianness, Perms, ProgramDb, Provenance,
    ProvenanceKind, Segment,
};
use object::elf::{PF_R, PF_W, PF_X, SHF_ALLOC, SHF_EXECINSTR, SHF_WRITE};
use object::macho::{VM_PROT_EXECUTE, VM_PROT_READ, VM_PROT_WRITE};
use object::pe::{IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE};
use object::{
    Architecture, Endianness as ObjEndian, File, Object, ObjectSection, ObjectSegment,
    SectionFlags, SegmentFlags,
};

use crate::debug_ext::extract_debug_metadata;
use crate::detect::detect_packer;
use crate::dwarf::{DwarfImportCtx, import_dwarf};
use crate::eh_frame::{EhFrameCtx, discover_eh_frame_functions, extract_elf_auxv};
use crate::elf_extra::{
    CtorExtractCtx, apply_delta, emit_arm_mapping_paints, extract_constructors,
    validate_elf_program_headers, validate_macho_header,
};
use crate::error::LoaderError;
use crate::fw_containers::{FilesetSeedCtx, parse_macho_chained_fixups, seed_macho_fileset_into};
use crate::object_meta::{
    ElfMetadata, extract_elf_metadata_from_file, record_elf_metadata_annotations,
};
use crate::object_relocs::{RelocTables, import_relocations};
use crate::object_syms::{import_symbols, register_entry_points};
use crate::raw::{map_segment_err, prepare_db_space};
use crate::recipe::{
    BinaryFormat, DiagnosticKind, LoadDiagnostic, LoadOptions, LoadReport, PackerInfo,
};
use crate::seeders::seed_language_metadata;
use crate::unwind_hints::{
    UnwindSeedCtx, discover_arm_exidx_functions, discover_macho_function_starts,
    discover_pe_pdata_functions,
};
use crate::upx::unpack_upx;

/// Exclusive upper bound of a 32-bit ELF virtual address space (`2^32`).
const ELF32_ADDR_LIMIT: u64 = 1u64 << 32;

/// Maximum non-fatal `SegmentNote` diagnostics emitted per binary.
const MAX_SEGMENT_DIAGNOSTICS: usize = 256;

pub(crate) struct LoadContext {
    pub format: BinaryFormat,
    pub arch: ArchId,
    pub endian: Endianness,
    pub ptr_bytes: u8,
    pub space: AddressSpaceId,
    pub default_base: u64,
    pub rebase_delta: i128,
    /// Per-section virtual address offsets assigned during `ET_REL` zero-base fallback.
    pub section_offsets: BTreeMap<usize, i128>,
}

struct PlannedSegment {
    name: String,
    range: AddrRange,
    perms: Perms,
    file_offset: Option<u64>,
    zero_fill: bool,
    bytes: Vec<u8>,
}

/// Parse an ELF, PE, or Mach-O container and atomically commit it into `db`.
pub(crate) fn load_object_into(
    db: &mut ProgramDb,
    bytes: &[u8],
    sniffed: BinaryFormat,
    options: &LoadOptions,
) -> Result<LoadReport, LoaderError> {
    if bytes.is_empty() {
        return Err(LoaderError::EmptyInput);
    }
    if sniffed == BinaryFormat::Elf {
        validate_elf_program_headers(bytes)?;
    } else if sniffed == BinaryFormat::MachO {
        validate_macho_header(bytes)?;
    }

    let file = File::parse(bytes).map_err(|err| LoaderError::Parse {
        format: sniffed,
        reason: err.to_string(),
    })?;

    let format = map_format(file.format(), sniffed);
    let endian = options
        .endian
        .unwrap_or_else(|| map_endian(file.endianness()));
    let arch = resolve_arch(file.architecture(), endian, options.arch)?;
    let ptr_bytes = arch
        .default_pointer_bytes()
        .unwrap_or(if file.is_64() { 8 } else { 4 });

    let mut diagnostics = Vec::new();
    let packer = detect_object_packer(bytes, &file);
    if options.unpack_upx && matches!(packer, PackerInfo::Upx { .. }) {
        match unpack_upx(bytes) {
            Ok(unpacked) => {
                let mut inner_opts = options.clone();
                inner_opts.unpack_upx = false;
                let inner_fmt = crate::detect::detect_format(&unpacked.bytes);
                let target_fmt = if matches!(
                    inner_fmt,
                    BinaryFormat::Elf | BinaryFormat::Pe | BinaryFormat::MachO
                ) {
                    inner_fmt
                } else {
                    format
                };
                match load_object_into(db, &unpacked.bytes, target_fmt, &inner_opts) {
                    Ok(mut report) => {
                        report.diagnostics.push(LoadDiagnostic::note(
                            DiagnosticKind::PackerDetected,
                            None,
                            format!(
                                "unpacked UPX v{} payload (method {}, {} block(s), {} bytes)",
                                unpacked.version,
                                unpacked.method,
                                unpacked.block_count,
                                unpacked.bytes.len()
                            ),
                        ));
                        return Ok(report);
                    }
                    Err(err) => {
                        diagnostics.push(LoadDiagnostic::warning(
                            DiagnosticKind::PackerDetected,
                            None,
                            format!(
                                "UPX payload unpacked cleanly but failed container parse (loading packed image): {err}"
                            ),
                        ));
                    }
                }
            }
            Err(err) => {
                diagnostics.push(LoadDiagnostic::warning(
                    DiagnosticKind::PackerDetected,
                    None,
                    format!(
                        "UPX detected but automatic unpack failed (loading packed image): {err}"
                    ),
                ));
            }
        }
    }
    if !matches!(packer, PackerInfo::None) {
        diagnostics.push(LoadDiagnostic::warning(
            DiagnosticKind::PackerDetected,
            None,
            format!("packer or high-entropy payload detected: {packer:?}"),
        ));
    }

    let collected = collect_raw_segments(&file, format, bytes, options.space, &mut diagnostics)?;
    let raw_segments = collected.segments;
    let section_offsets = collected.section_offsets;
    if collected.used_section_fallback {
        diagnostics.push(LoadDiagnostic::note(
            DiagnosticKind::SegmentNote,
            None,
            "no PT_LOAD program segments present; mapped allocatable sections instead",
        ));
    }

    let default_base = compute_default_base(&file, format, &raw_segments);
    let rebase_delta = match options.base_addr {
        Some(requested) => i128::from(requested) - i128::from(default_base),
        None => 0,
    };

    let ctx = LoadContext {
        format,
        arch,
        endian,
        ptr_bytes,
        space: options.space,
        default_base,
        rebase_delta,
        section_offsets,
    };

    let planned = plan_segments(&raw_segments, bytes, &ctx, options.zero_fill_bss)?;
    let effective_base = planned
        .iter()
        .map(|s| s.range.start)
        .min()
        .or(options.base_addr)
        .unwrap_or(0);

    let prov = Provenance::certain(ProvenanceKind::Loader, format.to_string().to_lowercase());
    let mut tx = db.begin();
    prepare_db_space(&mut tx, ctx.space, ctx.arch, ctx.endian, ctx.ptr_bytes)?;

    let mut segment_count = planned.len();
    for seg in planned {
        let built = Segment::new(
            seg.range,
            seg.perms,
            seg.name,
            seg.file_offset,
            seg.zero_fill,
            seg.bytes,
            prov.clone(),
        )?;
        tx.add_segment(built).map_err(map_segment_err)?;
    }

    let sym_counts = import_symbols(&file, bytes, &ctx, &prov, &mut tx, &mut diagnostics)?;
    let mut symbol_count = sym_counts.symbols;
    let mut function_count = sym_counts.functions;

    if format == BinaryFormat::MachO {
        match seed_macho_fileset_into(
            &mut tx,
            bytes,
            FilesetSeedCtx {
                space: ctx.space,
                rebase_delta: ctx.rebase_delta,
                zero_fill_bss: options.zero_fill_bss,
            },
            &mut diagnostics,
        ) {
            Ok(fs_stats) => {
                segment_count += fs_stats.segments_added;
                symbol_count += fs_stats.symbols_added;
            }
            Err(err) => {
                diagnostics.push(LoadDiagnostic::warning(
                    DiagnosticKind::SegmentNote,
                    None,
                    format!("malformed Mach-O MH_FILESET metadata skipped: {err}"),
                ));
            }
        }
        match parse_macho_chained_fixups(bytes) {
            Ok(Some(cf)) => {
                diagnostics.push(LoadDiagnostic::note(
                    DiagnosticKind::SegmentNote,
                    None,
                    format!(
                        "parsed LC_DYLD_CHAINED_FIXUPS (v{}, {}/{} segment(s) with starts, {} import(s))",
                        cf.header.fixups_version,
                        cf.segments.len(),
                        cf.total_segments,
                        cf.imports.len()
                    ),
                ));
            }
            Ok(None) => {}
            Err(err) => {
                diagnostics.push(LoadDiagnostic::warning(
                    DiagnosticKind::SegmentNote,
                    None,
                    format!("malformed LC_DYLD_CHAINED_FIXUPS skipped: {err}"),
                ));
            }
        }
    }

    if format == BinaryFormat::Elf {
        emit_arm_mapping_paints(
            &file,
            ctx.arch,
            ctx.space,
            ctx.rebase_delta,
            &ctx.section_offsets,
            &mut tx,
            &mut diagnostics,
        )?;
    }

    let reloc_tables = RelocTables {
        static_map: &sym_counts.static_map,
        dyn_map: &sym_counts.dyn_map,
        strict: options.strict_relocs,
    };
    let reloc_count =
        import_relocations(&file, &ctx, &reloc_tables, &prov, &mut tx, &mut diagnostics)?;

    let mut entry_points = Vec::new();
    let (primary_added_sym, primary_added_func) = register_entry_points(
        &file,
        &ctx,
        &options.entry_points,
        &prov,
        &mut tx,
        &mut entry_points,
    )?;
    symbol_count += primary_added_sym;
    function_count += primary_added_func;

    if format == BinaryFormat::Elf {
        let ctor_ctx = CtorExtractCtx {
            arch: ctx.arch,
            endian: ctx.endian,
            ptr_bytes: ctx.ptr_bytes,
            space: ctx.space,
            rebase_delta: ctx.rebase_delta,
            section_offsets: &ctx.section_offsets,
        };
        let (ctors, c_syms, c_funcs) =
            extract_constructors(&file, &ctor_ctx, &mut tx, &mut diagnostics)?;
        for ctor in ctors {
            if !entry_points.contains(&ctor) {
                entry_points.push(ctor);
            }
        }
        symbol_count += c_syms;
        function_count += c_funcs;
    }

    if options.load_dwarf {
        let dwarf_ctx = DwarfImportCtx {
            arch: ctx.arch,
            space: ctx.space,
            rebase_delta: ctx.rebase_delta,
            load_lines: options.load_dwarf_lines,
        };
        let dwarf_stats = import_dwarf(&file, &mut tx, &dwarf_ctx, &mut diagnostics);
        symbol_count += dwarf_stats.symbols_added;
        function_count += dwarf_stats.functions_added;
        if file.section_by_name(".debug_macro").is_some() || file.section_by_name(".BTF").is_some()
        {
            match extract_debug_metadata(bytes) {
                Ok(meta) => {
                    if !meta.macro_units.is_empty() {
                        let entries: usize = meta.macro_units.iter().map(|u| u.entries.len()).sum();
                        diagnostics.push(LoadDiagnostic::note(
                            DiagnosticKind::Dwarf,
                            None,
                            format!(
                                "parsed {} .debug_macro unit(s) ({entries} entry/entries)",
                                meta.macro_units.len()
                            ),
                        ));
                    }
                    if let Some(btf) = meta.btf {
                        diagnostics.push(LoadDiagnostic::note(
                            DiagnosticKind::Dwarf,
                            None,
                            format!("parsed .BTF section ({} type(s))", btf.types.len()),
                        ));
                    }
                }
                Err(err) => {
                    diagnostics.push(LoadDiagnostic::warning(
                        DiagnosticKind::Dwarf,
                        None,
                        format!("extended debug metadata skipped: {err}"),
                    ));
                }
            }
        }
    }

    if matches!(format, BinaryFormat::Elf | BinaryFormat::MachO) {
        let eh_ctx = EhFrameCtx {
            arch: ctx.arch,
            space: ctx.space,
            rebase_delta: ctx.rebase_delta,
        };
        let eh_stats = discover_eh_frame_functions(&file, &mut tx, &eh_ctx, &mut diagnostics)?;
        symbol_count += eh_stats.symbols_added;
        function_count += eh_stats.functions_added;
    }

    let unwind_ctx = UnwindSeedCtx {
        arch: ctx.arch,
        endian: ctx.endian,
        space: ctx.space,
        rebase_delta: ctx.rebase_delta,
    };
    let unwind_stats = match format {
        BinaryFormat::Elf => {
            discover_arm_exidx_functions(&file, &mut tx, &unwind_ctx, &mut diagnostics)?
        }
        BinaryFormat::Pe => {
            discover_pe_pdata_functions(&file, bytes, &mut tx, &unwind_ctx, &mut diagnostics)?
        }
        BinaryFormat::MachO => {
            discover_macho_function_starts(&file, bytes, &mut tx, &unwind_ctx, &mut diagnostics)?
        }
        BinaryFormat::Raw | BinaryFormat::Unknown => Default::default(),
    };
    symbol_count += unwind_stats.symbols_added;
    function_count += unwind_stats.functions_added;

    let elf_meta = if format == BinaryFormat::Elf {
        let meta = extract_elf_metadata_from_file(&file, ctx.endian, &mut diagnostics);
        record_elf_metadata_annotations(
            &meta,
            ctx.space,
            effective_base,
            &sym_counts.dyn_map,
            &mut tx,
        )?;
        meta
    } else {
        ElfMetadata::default()
    };

    let auxv = if format == BinaryFormat::Elf {
        extract_elf_auxv(bytes, ctx.rebase_delta, effective_base)
    } else {
        None
    };

    let mut revision = tx.commit()?;
    if options.seed_language_metadata {
        let (before_funcs, before_syms) = {
            let view = db.view();
            (view.functions().count(), view.symbols().count())
        };
        let seed_rep = seed_language_metadata(
            db,
            bytes,
            ctx.space,
            ctx.rebase_delta,
            2,
            Some(effective_base),
        )?;
        let total = seed_rep.total_seeded();
        if total > 0 {
            let view = db.view();
            revision = view.revision();
            function_count += view.functions().count().saturating_sub(before_funcs);
            symbol_count += view.symbols().count().saturating_sub(before_syms);
        }
        diagnostics.push(LoadDiagnostic::note(
            DiagnosticKind::General,
            None,
            format!(
                "language seeders: go={} rust_panic={} cpp_rtti={} msvc_rtti={} py={} jni={}",
                seed_rep.go_funcs,
                seed_rep.rust_panic_locs,
                seed_rep.cpp_rtti_found,
                seed_rep.msvc_rtti_seeded,
                seed_rep.py_methods,
                seed_rep.jni_methods
            ),
        ));
    }
    Ok(LoadReport {
        format: ctx.format,
        arch: ctx.arch,
        endian: ctx.endian,
        entry_points,
        base_addr: effective_base,
        segment_count,
        symbol_count,
        function_count,
        reloc_count,
        packer,
        diagnostics,
        revision,
        auxv,
        isa_features: crate::isa_profile::detect_from_object(bytes, ctx.format, ctx.arch),
        build_id: elf_meta.build_id,
        gnu_debuglink: elf_meta.gnu_debuglink,
        symbol_versions: elf_meta.symbol_versions,
    })
}

fn map_format(obj_fmt: object::BinaryFormat, fallback: BinaryFormat) -> BinaryFormat {
    match obj_fmt {
        object::BinaryFormat::Elf => BinaryFormat::Elf,
        object::BinaryFormat::Pe => BinaryFormat::Pe,
        object::BinaryFormat::MachO => BinaryFormat::MachO,
        _ => fallback,
    }
}

fn map_endian(endian: ObjEndian) -> Endianness {
    match endian {
        ObjEndian::Little => Endianness::Little,
        ObjEndian::Big => Endianness::Big,
    }
}

fn resolve_arch(
    arch: Architecture,
    endian: Endianness,
    override_arch: Option<ArchId>,
) -> Result<ArchId, LoaderError> {
    if let Some(explicit) = override_arch {
        return Ok(explicit);
    }
    let e = match endian {
        Endianness::Little => "LE",
        Endianness::Big => "BE",
    };
    let custom = |lang: &str| Ok(crate::detect::custom_arch_id_from_language(lang));
    match arch {
        Architecture::I386 => Ok(ArchId::X86),
        Architecture::X86_64 | Architecture::X86_64_X32 => Ok(ArchId::X86_64),
        Architecture::Arm => Ok(ArchId::Arm),
        Architecture::Aarch64 | Architecture::Aarch64_Ilp32 => Ok(ArchId::Aarch64),
        Architecture::Riscv32 => Ok(ArchId::Riscv32),
        Architecture::Riscv64 => Ok(ArchId::Riscv64),
        Architecture::Mips | Architecture::Mips64_N32 => Ok(ArchId::Mips32),
        Architecture::Mips64 => Ok(ArchId::Mips64),
        Architecture::PowerPc => custom(&format!("PowerPC:{e}:32:default")),
        Architecture::PowerPc64 => custom(&format!("PowerPC:{e}:64:default")),
        Architecture::Sparc | Architecture::Sparc32Plus => custom("sparc:BE:32:default"),
        Architecture::Sparc64 => custom("sparc:BE:64:default"),
        Architecture::LoongArch64 => custom("Loongarch:LE:64:lp64d"),
        Architecture::Bpf => custom(&format!("eBPF:{e}:64:default")),
        Architecture::Hexagon => custom("Hexagon:LE:32:default"),
        Architecture::Msp430 => custom("TI_MSP430:LE:16:default"),
        Architecture::Avr => custom("avr8:LE:16:default"),
        Architecture::Xtensa => custom(&format!("Xtensa:{e}:32:default")),
        Architecture::M68k => custom("68000:BE:32:default"),
        other => Err(LoaderError::UnsupportedArch {
            reason: format!("architecture `{other:?}` is not mapped (pass `LoadOptions::arch`)"),
        }),
    }
}

fn detect_object_packer(bytes: &[u8], file: &File<'_>) -> PackerInfo {
    let mut sections: Vec<(&str, &[u8])> = Vec::new();
    for sec in file.sections() {
        let Ok(name) = sec.name() else {
            continue;
        };
        let data = match sec.data() {
            Ok(d) => d,
            Err(_err) => &[],
        };
        sections.push((name, data));
    }
    detect_packer(bytes, &sections)
}

struct RawSegment {
    name: String,
    vaddr: u64,
    memsz: u64,
    file_offset: u64,
    filesz: u64,
    perms: Perms,
}

struct CollectedSegments {
    segments: Vec<RawSegment>,
    used_section_fallback: bool,
    section_offsets: BTreeMap<usize, i128>,
}

fn collect_raw_segments(
    file: &File<'_>,
    format: BinaryFormat,
    bytes: &[u8],
    space: AddressSpaceId,
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> Result<CollectedSegments, LoaderError> {
    let mut out = Vec::new();
    let mut seg_diags = 0usize;
    let input_len = bytes.len() as u64;

    for (idx, seg) in file.segments().enumerate() {
        let memsz = seg.size();
        let (file_offset, filesz) = seg.file_range();
        let name = seg
            .name()
            .unwrap_or(None)
            .map_or_else(|| format!("seg_{idx}"), str::to_string);

        if memsz == 0 && filesz == 0 {
            if seg_diags < MAX_SEGMENT_DIAGNOSTICS {
                diagnostics.push(LoadDiagnostic::note(
                    DiagnosticKind::SegmentNote,
                    None,
                    format!("skipped empty segment `{name}`"),
                ));
                seg_diags += 1;
            }
            continue;
        }
        // Mach-O `__PAGEZERO` has `vmaddr = 0`, `filesz = 0`, `initprot = 0`, `maxprot = 0`.
        if format == BinaryFormat::MachO
            && name == "__PAGEZERO"
            && filesz == 0
            && segment_perms(seg.flags()).is_empty()
        {
            diagnostics.push(LoadDiagnostic::note(
                DiagnosticKind::SegmentNote,
                None,
                "skipped unmapped Mach-O `__PAGEZERO` guard segment",
            ));
            continue;
        }
        // For PE, raw file size can be rounded up to FileAlignment (> VirtualSize); clamp to memsz
        // only for PE while keeping strict `filesz <= memsz` for ELF and Mach-O.
        let effective_filesz = if format == BinaryFormat::Pe {
            filesz.min(memsz)
        } else {
            if filesz > memsz {
                return Err(LoaderError::MalformedSegment {
                    name,
                    reason: format!("file size ({filesz:#x}) exceeds memory size ({memsz:#x})"),
                });
            }
            filesz
        };
        let file_end = file_offset.checked_add(effective_filesz).ok_or_else(|| {
            LoaderError::AddressOverflow {
                context: format!("computing file end for segment `{name}`"),
            }
        })?;
        if effective_filesz > 0 && file_end > input_len {
            return Err(LoaderError::TruncatedSegment {
                name,
                offset: file_offset,
                end: file_end,
                input_len,
            });
        }
        if memsz == 0 {
            continue;
        }
        let vaddr = seg.address();
        let effective_memsz = if format == BinaryFormat::Elf && !file.is_64() {
            let end = vaddr
                .checked_add(memsz)
                .ok_or_else(|| LoaderError::AddressOverflow {
                    context: format!("computing ELF32 p_vaddr + p_memsz for segment `{name}`"),
                })?;
            if end > ELF32_ADDR_LIMIT {
                if effective_filesz > 0 || vaddr >= ELF32_ADDR_LIMIT {
                    return Err(LoaderError::AddressOverflow {
                        context: format!("computing ELF32 p_vaddr + p_memsz for segment `{name}`"),
                    });
                }
                let clamped = ELF32_ADDR_LIMIT - vaddr;
                if seg_diags < MAX_SEGMENT_DIAGNOSTICS {
                    diagnostics.push(LoadDiagnostic::warning(
                        DiagnosticKind::SegmentNote,
                        Some(Address::new(space, vaddr)),
                        format!(
                            "ELF32 virtual BSS segment `{name}` wraps past 2^32 ({vaddr:#x} + {memsz:#x} = {end:#x}); clamped end to {ELF32_ADDR_LIMIT:#x} (size {clamped:#x})"
                        ),
                    ));
                    seg_diags += 1;
                }
                clamped
            } else {
                memsz
            }
        } else {
            memsz
        };
        let perms = segment_perms(seg.flags());
        out.push(RawSegment {
            name,
            vaddr,
            memsz: effective_memsz,
            file_offset,
            filesz: effective_filesz,
            perms,
        });
    }

    if !out.is_empty() || format != BinaryFormat::Elf {
        return Ok(CollectedSegments {
            segments: out,
            used_section_fallback: false,
            section_offsets: BTreeMap::new(),
        });
    }

    // ELF fallback (e.g., relocatable `.o` files with zero `PT_LOAD` segments): map `SHF_ALLOC`
    // sections sequentially if their virtual addresses are all zero.
    let mut alloc_secs: Vec<(usize, RawSegment)> = Vec::new();
    for sec in file.sections() {
        let is_alloc = match sec.flags() {
            SectionFlags::Elf { sh_flags } => (sh_flags & u64::from(SHF_ALLOC)) != 0,
            _ => false,
        };
        if !is_alloc || sec.size() == 0 {
            continue;
        }
        let name = if let Ok(n) = sec.name()
            && !n.is_empty()
        {
            n.to_string()
        } else {
            format!("sec_{}", sec.index().0)
        };
        let (file_offset, filesz) = sec.file_range().unwrap_or((0, 0));
        let perms = section_perms(sec.flags());
        alloc_secs.push((
            sec.index().0,
            RawSegment {
                name,
                vaddr: sec.address(),
                memsz: sec.size(),
                file_offset,
                filesz: filesz.min(sec.size()),
                perms,
            },
        ));
    }

    let mut section_offsets = BTreeMap::new();
    let all_zero = !alloc_secs.is_empty() && alloc_secs.iter().all(|(_, s)| s.vaddr == 0);
    if all_zero {
        let mut cursor = 0x1000u64;
        for (sec_idx, seg) in &mut alloc_secs {
            seg.vaddr = cursor;
            section_offsets.insert(*sec_idx, i128::from(cursor));
            let end =
                cursor
                    .checked_add(seg.memsz)
                    .ok_or_else(|| LoaderError::AddressOverflow {
                        context: format!("placing relocatable section `{}`", seg.name),
                    })?;
            cursor = end
                .checked_add(0xfff)
                .map(|aligned| aligned & !0xfff)
                .ok_or_else(|| LoaderError::AddressOverflow {
                    context: format!("aligning end of relocatable section `{}`", seg.name),
                })?;
        }
    }
    let segs = alloc_secs.into_iter().map(|(_, s)| s).collect();
    Ok(CollectedSegments {
        segments: segs,
        used_section_fallback: true,
        section_offsets,
    })
}

fn segment_perms(flags: SegmentFlags) -> Perms {
    let mut perms = Perms::empty();
    match flags {
        SegmentFlags::Elf { p_flags } => {
            if (p_flags & PF_R) != 0 {
                perms |= Perms::READ;
            }
            if (p_flags & PF_W) != 0 {
                perms |= Perms::WRITE;
            }
            if (p_flags & PF_X) != 0 {
                perms |= Perms::EXECUTE;
            }
        }
        SegmentFlags::MachO { initprot, .. } => {
            if (initprot & VM_PROT_READ) != 0 {
                perms |= Perms::READ;
            }
            if (initprot & VM_PROT_WRITE) != 0 {
                perms |= Perms::WRITE;
            }
            if (initprot & VM_PROT_EXECUTE) != 0 {
                perms |= Perms::EXECUTE;
            }
        }
        SegmentFlags::Coff { characteristics } => {
            if (characteristics & IMAGE_SCN_MEM_READ) != 0 {
                perms |= Perms::READ;
            }
            if (characteristics & IMAGE_SCN_MEM_WRITE) != 0 {
                perms |= Perms::WRITE;
            }
            if (characteristics & IMAGE_SCN_MEM_EXECUTE) != 0 {
                perms |= Perms::EXECUTE;
            }
        }
        _ => {}
    }
    perms
}

fn section_perms(flags: SectionFlags) -> Perms {
    let mut perms = Perms::empty();
    if let SectionFlags::Elf { sh_flags } = flags {
        if (sh_flags & u64::from(SHF_ALLOC)) != 0 {
            perms |= Perms::READ;
        }
        if (sh_flags & u64::from(SHF_WRITE)) != 0 {
            perms |= Perms::WRITE;
        }
        if (sh_flags & u64::from(SHF_EXECINSTR)) != 0 {
            perms |= Perms::EXECUTE;
        }
    }
    perms
}

fn compute_default_base(file: &File<'_>, format: BinaryFormat, segs: &[RawSegment]) -> u64 {
    if format == BinaryFormat::Pe {
        let base = file.relative_address_base();
        if base != 0 {
            return base;
        }
    }
    segs.iter().map(|s| s.vaddr).min().unwrap_or(0)
}

fn plan_segments(
    raw: &[RawSegment],
    bytes: &[u8],
    ctx: &LoadContext,
    zero_fill_bss: bool,
) -> Result<Vec<PlannedSegment>, LoaderError> {
    let mut planned = Vec::with_capacity(raw.len());
    let input_len = bytes.len() as u64;
    for seg in raw {
        let vaddr = apply_delta(seg.vaddr, ctx.rebase_delta).ok_or_else(|| {
            LoaderError::AddressOverflow {
                context: format!("rebasing segment `{}` from {:#x}", seg.name, seg.vaddr),
            }
        })?;
        let range = AddrRange::from_len(ctx.space, vaddr, seg.memsz).map_err(|_err| {
            LoaderError::AddressOverflow {
                context: format!("computing range for segment `{}`", seg.name),
            }
        })?;
        let file_end = seg.file_offset.checked_add(seg.filesz).ok_or_else(|| {
            LoaderError::AddressOverflow {
                context: format!("computing file end for segment `{}`", seg.name),
            }
        })?;
        if seg.filesz > 0 && file_end > input_len {
            return Err(LoaderError::TruncatedSegment {
                name: seg.name.clone(),
                offset: seg.file_offset,
                end: file_end,
                input_len,
            });
        }
        let data = if seg.filesz == 0 {
            Vec::new()
        } else {
            let start =
                usize::try_from(seg.file_offset).map_err(|_err| LoaderError::AddressOverflow {
                    context: format!("converting file_offset for segment `{}`", seg.name),
                })?;
            let end = usize::try_from(file_end).map_err(|_err| LoaderError::AddressOverflow {
                context: format!("converting file_end for segment `{}`", seg.name),
            })?;
            bytes[start..end].to_vec()
        };
        let has_bss_tail = seg.memsz > seg.filesz;
        let file_offset = (seg.filesz > 0).then_some(seg.file_offset);
        planned.push(PlannedSegment {
            name: seg.name.clone(),
            range,
            perms: seg.perms,
            file_offset,
            zero_fill: has_bss_tail && zero_fill_bss,
            bytes: data,
        });
    }
    Ok(planned)
}

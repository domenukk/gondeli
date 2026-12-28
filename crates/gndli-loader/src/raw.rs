//! Raw binary, recipe-based, and host-file loading entry points.

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, ArchId, ContextPaint, DEFAULT_RAM_SPACE, Endianness, Perms,
    ProgramDb, ProgramTx, Provenance, ProvenanceKind, Segment, SpaceInfo, SymbolKind,
};

use crate::detect::{detect_format, detect_packer};
use crate::error::LoaderError;
use crate::fw_containers::{
    FirmwareContainerKind, MAX_LZSS_OUT, MbnVersion, decompress_complzss_bounded,
    detect_firmware_container, parse_android_boot, parse_ftab, parse_fwsg, parse_im4p,
    parse_intel_hex, parse_mbn, parse_motorola_srec, parse_uf2, parse_vendor_boot,
    uf2_family_arch_hint,
};
use crate::object_load::load_object_into;
use crate::recipe::{
    ARM_TMODE_ARM, ARM_TMODE_MASK, ARM_TMODE_THUMB, BinaryFormat, DiagnosticKind, LoadDiagnostic,
    LoadOptions, LoadRecipe, LoadRegion, LoadReport, PackerInfo,
};

/// Ensure `space` exists in `tx` (updating the default RAM space's endianness/width when it is
/// still completely unused and mismatched), and update program `arch`/`endian`.
pub(crate) fn prepare_db_space(
    tx: &mut ProgramTx<'_>,
    space: AddressSpaceId,
    arch: ArchId,
    endian: Endianness,
    ptr_bytes: u8,
) -> Result<(), LoaderError> {
    tx.set_arch(arch);
    tx.set_endian(endian);
    let big_endian = endian == Endianness::Big;
    match tx.snapshot().spaces.get(&space).cloned() {
        Some(existing) => {
            let snap = tx.snapshot();
            let space_unused = snap.memory.segments_in_space(space).next().is_none()
                && !snap.symbols.values().any(|s| s.addr.space == space)
                && !snap.functions.values().any(|f| f.entry.space == space)
                && !snap.annotations.keys().any(|(a, _)| a.space == space)
                && !snap.relocations.iter().any(|((a, _), r)| {
                    a.space == space || r.target_addr.is_some_and(|t| t.space == space)
                })
                && !snap.context_paints.keys().any(|(s, _, _)| *s == space)
                && !snap
                    .indirect_edges
                    .keys()
                    .any(|(from, to)| from.space == space || to.space == space)
                && !snap.call_fixups.keys().any(|a| a.space == space);
            if space == DEFAULT_RAM_SPACE
                && (existing.big_endian != big_endian || existing.addr_bytes != ptr_bytes)
                && space_unused
            {
                let _removed = tx.remove_space(space)?;
                let updated = SpaceInfo::ram(space, "ram", ptr_bytes, endian, true)?;
                tx.add_space(updated)?;
            }
        }
        None => {
            let name = if space == DEFAULT_RAM_SPACE {
                "ram".to_string()
            } else {
                format!("ram_{}", space.0)
            };
            let is_default = tx.snapshot().spaces.values().all(|s| !s.is_default);
            let info = SpaceInfo::ram(space, name, ptr_bytes, endian, is_default)?;
            tx.add_space(info)?;
        }
    }
    Ok(())
}

/// Load a flat raw binary slice into a brand-new [`ProgramDb`] in a single atomic transaction.
pub fn load_raw(
    bytes: &[u8],
    base: u64,
    arch: ArchId,
    endian: Endianness,
    perms: Perms,
    entry_points: &[u64],
) -> Result<(ProgramDb, LoadReport), LoaderError> {
    let mut db = ProgramDb::new(arch, endian);
    let options = LoadOptions {
        base_addr: Some(base),
        arch: Some(arch),
        endian: Some(endian),
        entry_points: entry_points.to_vec(),
        raw_perms: perms,
        format_override: Some(BinaryFormat::Raw),
        ..LoadOptions::default()
    };
    let report = load_raw_into(&mut db, bytes, &options)?;
    Ok((db, report))
}

/// Load a flat raw binary slice into an existing [`ProgramDb`] in a single atomic transaction.
pub fn load_raw_into(
    db: &mut ProgramDb,
    bytes: &[u8],
    options: &LoadOptions,
) -> Result<LoadReport, LoaderError> {
    if bytes.is_empty() {
        return Err(LoaderError::EmptyInput);
    }
    let arch = options.arch.ok_or_else(|| LoaderError::UnsupportedArch {
        reason: "raw binary load requires an explicit `arch` in `LoadOptions`".to_string(),
    })?;
    let endian = options
        .endian
        .or_else(|| arch.default_endianness())
        .ok_or_else(|| LoaderError::UnsupportedArch {
            reason: format!("cannot infer default endianness for {arch}; set `endian` explicitly"),
        })?;
    let base = options.base_addr.unwrap_or(0);
    let len = bytes.len() as u64;
    let region = LoadRegion {
        name: ".raw".to_string(),
        file_offset: 0,
        file_len: len,
        vaddr: base,
        mem_len: len,
        perms: options.raw_perms,
        zero_fill: options.zero_fill_bss,
        space: options.space,
    };
    load_regions_into(db, bytes, arch, endian, &[region], &[], options)
}

/// Detect and unpack a recognized firmware container (Intel HEX, S-Record, UF2, `FWSG`, Android
/// `boot.img` / `vendor_boot`, `IM4P`, `complzss`, `MBN`, or Mach-O `MH_FILESET`) into a new
/// [`ProgramDb`], falling back to [`crate::load_into`] when `bytes` is not a recognized wrapper.
pub fn load_firmware_container(
    bytes: &[u8],
    options: &LoadOptions,
) -> Result<(ProgramDb, LoadReport), LoaderError> {
    if bytes.is_empty() {
        return Err(LoaderError::EmptyInput);
    }
    let initial_arch = options.arch.unwrap_or(ArchId::X86_64);
    let initial_endian = options
        .endian
        .or_else(|| initial_arch.default_endianness())
        .unwrap_or(Endianness::Little);
    let mut db = ProgramDb::new(initial_arch, initial_endian);
    let report = load_firmware_container_into(&mut db, bytes, options)?;
    Ok((db, report))
}

/// Detect and unpack a recognized firmware container into an existing [`ProgramDb`].
pub fn load_firmware_container_into(
    db: &mut ProgramDb,
    bytes: &[u8],
    options: &LoadOptions,
) -> Result<LoadReport, LoaderError> {
    if bytes.is_empty() {
        return Err(LoaderError::EmptyInput);
    }
    let Some(kind) = detect_firmware_container(bytes) else {
        return crate::load_into(db, bytes, options);
    };
    load_firmware_container_kind_into(db, bytes, kind, options)
}

pub(crate) fn load_firmware_container_kind_into(
    db: &mut ProgramDb,
    bytes: &[u8],
    kind: FirmwareContainerKind,
    options: &LoadOptions,
) -> Result<LoadReport, LoaderError> {
    match kind {
        FirmwareContainerKind::MachoFileset => {
            load_object_into(db, bytes, BinaryFormat::MachO, options)
        }
        FirmwareContainerKind::IntelHex => {
            let mut img = parse_intel_hex(bytes)?;
            for r in &mut img.regions {
                r.space = options.space;
            }
            let mut opts = options.clone();
            if let Some(ep) = img.start_addr
                && !opts.entry_points.contains(&ep)
            {
                opts.entry_points.insert(0, ep);
            }
            let target = resolve_raw_arch_endian(&opts, None, None, "Intel HEX")?;
            let mut rep = load_regions_into(
                db,
                &img.data,
                target.arch,
                target.endian,
                &img.regions,
                &[],
                &opts,
            )?;
            rep.diagnostics.push(LoadDiagnostic::note(
                DiagnosticKind::General,
                None,
                format!(
                    "loaded Intel HEX container ({} record(s), {} region(s))",
                    img.record_count,
                    img.regions.len()
                ),
            ));
            Ok(rep)
        }
        FirmwareContainerKind::MotorolaSrec => {
            let mut img = parse_motorola_srec(bytes)?;
            for r in &mut img.regions {
                r.space = options.space;
            }
            let mut opts = options.clone();
            if let Some(ep) = img.start_addr
                && !opts.entry_points.contains(&ep)
            {
                opts.entry_points.insert(0, ep);
            }
            let target = resolve_raw_arch_endian(&opts, None, None, "Motorola S-Record")?;
            let mut rep = load_regions_into(
                db,
                &img.data,
                target.arch,
                target.endian,
                &img.regions,
                &[],
                &opts,
            )?;
            rep.diagnostics.push(LoadDiagnostic::note(
                DiagnosticKind::General,
                None,
                format!(
                    "loaded Motorola S-Record container ({} record(s), {} region(s))",
                    img.record_count,
                    img.regions.len()
                ),
            ));
            Ok(rep)
        }
        FirmwareContainerKind::Uf2 => {
            let mut img = parse_uf2(bytes)?;
            for r in &mut img.regions {
                r.space = options.space;
            }
            let fam = img
                .family_ids
                .iter()
                .copied()
                .find_map(uf2_family_arch_hint);
            let target = resolve_raw_arch_endian(
                options,
                fam.map(|f| f.arch),
                fam.map(|f| f.endian),
                "UF2",
            )?;
            let mut rep = load_regions_into(
                db,
                &img.data,
                target.arch,
                target.endian,
                &img.regions,
                &[],
                options,
            )?;
            rep.diagnostics.push(LoadDiagnostic::note(
                DiagnosticKind::General,
                None,
                format!(
                    "loaded UF2 container ({} block(s), {} skipped, {} region(s))",
                    img.total_blocks,
                    img.skipped_blocks,
                    img.regions.len()
                ),
            ));
            Ok(rep)
        }
        FirmwareContainerKind::Ftab => load_ftab_into(db, bytes, options),
        FirmwareContainerKind::Fwsg => {
            let mut img = parse_fwsg(bytes)?;
            for r in &mut img.regions {
                r.space = options.space;
            }
            let target = resolve_raw_arch_endian(options, None, None, "FWSG")?;
            let mut rep = load_regions_into(
                db,
                bytes,
                target.arch,
                target.endian,
                &img.regions,
                &[],
                options,
            )?;
            rep.diagnostics.push(LoadDiagnostic::note(
                DiagnosticKind::General,
                None,
                format!(
                    "loaded FWSG v{} container ({} segment(s))",
                    img.version,
                    img.segments.len()
                ),
            ));
            Ok(rep)
        }
        FirmwareContainerKind::AndroidBoot => {
            let img = parse_android_boot(bytes)?;
            if img.kernel.is_empty() {
                return Err(LoaderError::InvalidConfig {
                    reason: "Android boot image contains no kernel payload".to_string(),
                });
            }
            let inner_fmt = detect_format(img.kernel);
            let mut rep = if matches!(
                inner_fmt,
                BinaryFormat::Elf | BinaryFormat::Pe | BinaryFormat::MachO
            ) {
                load_object_into(db, img.kernel, inner_fmt, options)?
            } else {
                let mut opts = options.clone();
                if opts.base_addr.is_none() {
                    opts.base_addr = img.header.kernel_addr.map(u64::from);
                }
                load_raw_into(db, img.kernel, &opts)?
            };
            rep.diagnostics.push(LoadDiagnostic::note(
                DiagnosticKind::General,
                None,
                format!(
                    "extracted kernel ({} B) from Android boot.img v{} (page={})",
                    img.kernel.len(),
                    img.header.header_version,
                    img.header.page_size
                ),
            ));
            Ok(rep)
        }
        FirmwareContainerKind::AndroidVendorBoot => {
            let img = parse_vendor_boot(bytes)?;
            if img.vendor_ramdisk.is_empty() {
                return Err(LoaderError::InvalidConfig {
                    reason: "Android vendor_boot image contains no vendor ramdisk payload"
                        .to_string(),
                });
            }
            let mut opts = options.clone();
            if opts.base_addr.is_none() {
                opts.base_addr = Some(u64::from(img.header.ramdisk_addr));
            }
            let mut rep = load_raw_into(db, img.vendor_ramdisk, &opts)?;
            rep.diagnostics.push(LoadDiagnostic::note(
                DiagnosticKind::General,
                None,
                format!(
                    "extracted vendor ramdisk ({} B) from vendor_boot v{}",
                    img.vendor_ramdisk.len(),
                    img.header.header_version
                ),
            ));
            Ok(rep)
        }
        FirmwareContainerKind::Im4p => {
            let img = parse_im4p(bytes)?;
            let owned;
            let payload = if img.is_complzss {
                owned = decompress_complzss_bounded(img.payload, MAX_LZSS_OUT)?;
                owned.as_slice()
            } else {
                img.payload
            };
            let mut rep = load_unwrapped_payload(db, payload, options)?;
            rep.diagnostics.push(LoadDiagnostic::note(
                DiagnosticKind::General,
                None,
                format!(
                    "unwrapped IM4P container (type=`{}`, desc=`{}`, {} B)",
                    img.payload_type,
                    img.description,
                    payload.len()
                ),
            ));
            Ok(rep)
        }
        FirmwareContainerKind::Complzss => {
            let decoded = decompress_complzss_bounded(bytes, MAX_LZSS_OUT)?;
            let mut rep = load_unwrapped_payload(db, &decoded, options)?;
            rep.diagnostics.push(LoadDiagnostic::note(
                DiagnosticKind::General,
                None,
                format!("decompressed complzss payload ({} B)", decoded.len()),
            ));
            Ok(rep)
        }
        FirmwareContainerKind::Mbn => {
            let hdr = parse_mbn(bytes)?;
            let start =
                usize::try_from(hdr.code_offset).map_err(|_err| LoaderError::AddressOverflow {
                    context: "converting MBN code_offset to usize".to_string(),
                })?;
            let end = start.checked_add(hdr.code_size as usize).ok_or_else(|| {
                LoaderError::AddressOverflow {
                    context: "computing MBN code end".to_string(),
                }
            })?;
            let code = bytes.get(start..end).ok_or_else(|| {
                LoaderError::Transform("MBN code slice out of bounds".to_string())
            })?;
            if code.is_empty() {
                return Err(LoaderError::InvalidConfig {
                    reason: "MBN image contains zero code bytes".to_string(),
                });
            }
            let mut opts = options.clone();
            if opts.base_addr.is_none() && hdr.version == MbnVersion::V3 {
                opts.base_addr = Some(u64::from(hdr.image_dest_ptr));
            }
            let mut rep = load_unwrapped_payload(db, code, &opts)?;
            rep.diagnostics.push(LoadDiagnostic::note(
                DiagnosticKind::General,
                None,
                format!(
                    "extracted code ({} B) from MBN {:?} image",
                    code.len(),
                    hdr.version
                ),
            ));
            Ok(rep)
        }
    }
}

fn load_ftab_into(
    db: &mut ProgramDb,
    bytes: &[u8],
    options: &LoadOptions,
) -> Result<LoadReport, LoaderError> {
    let img = parse_ftab(bytes)?;
    let base = options.base_addr.unwrap_or(0);
    let mut regions = img.to_load_regions(base)?;
    if regions.is_empty() {
        return Err(LoaderError::InvalidConfig {
            reason: "FTAB container contains no non-empty entries".to_string(),
        });
    }
    for r in &mut regions {
        r.space = options.space;
    }
    let target = resolve_raw_arch_endian(options, None, None, "FTAB")?;
    let mut rep = load_regions_into(
        db,
        bytes,
        target.arch,
        target.endian,
        &regions,
        &[],
        options,
    )?;
    rep.diagnostics.push(LoadDiagnostic::note(
        DiagnosticKind::General,
        None,
        format!(
            "loaded FTAB container ({} entry/entries, {} non-empty region(s))",
            img.entries.len(),
            regions.len()
        ),
    ));
    Ok(rep)
}

fn load_unwrapped_payload(
    db: &mut ProgramDb,
    payload: &[u8],
    options: &LoadOptions,
) -> Result<LoadReport, LoaderError> {
    if payload.is_empty() {
        return Err(LoaderError::EmptyInput);
    }
    let fmt = detect_format(payload);
    if matches!(
        fmt,
        BinaryFormat::Elf | BinaryFormat::Pe | BinaryFormat::MachO
    ) {
        load_object_into(db, payload, fmt, options)
    } else if detect_firmware_container(payload) == Some(FirmwareContainerKind::Ftab) {
        load_ftab_into(db, payload, options)
    } else {
        load_raw_into(db, payload, options)
    }
}

#[derive(Clone, Copy)]
struct ResolvedTarget {
    arch: ArchId,
    endian: Endianness,
}

fn resolve_raw_arch_endian(
    options: &LoadOptions,
    default_arch: Option<ArchId>,
    default_endian: Option<Endianness>,
    label: &str,
) -> Result<ResolvedTarget, LoaderError> {
    let arch = options
        .arch
        .or(default_arch)
        .ok_or_else(|| LoaderError::UnsupportedArch {
            reason: format!("{label} load requires an explicit `arch` in `LoadOptions`"),
        })?;
    let endian = options
        .endian
        .or(default_endian)
        .or_else(|| arch.default_endianness())
        .ok_or_else(|| LoaderError::UnsupportedArch {
            reason: format!("cannot infer default endianness for {arch}; set `endian` explicitly"),
        })?;
    Ok(ResolvedTarget { arch, endian })
}

/// Load a binary described by a declarative [`LoadRecipe`] into a brand-new [`ProgramDb`].
pub fn load_from_recipe(
    bytes: &[u8],
    recipe: &LoadRecipe,
) -> Result<(ProgramDb, LoadReport), LoaderError> {
    let mut options = recipe.options.clone();
    if recipe.format.is_some() {
        options.format_override = recipe.format;
    }
    let format = options
        .format_override
        .unwrap_or_else(|| detect_format(bytes));
    if format == BinaryFormat::Raw && !recipe.regions.is_empty() {
        let arch = options.arch.ok_or_else(|| LoaderError::UnsupportedArch {
            reason: "raw recipe requires an explicit `arch`".to_string(),
        })?;
        let endian = options
            .endian
            .or_else(|| arch.default_endianness())
            .ok_or_else(|| LoaderError::UnsupportedArch {
                reason: format!("cannot infer default endianness for {arch}; set `endian`"),
            })?;
        let mut db = ProgramDb::new(arch, endian);
        let report = load_regions_into(
            &mut db,
            bytes,
            arch,
            endian,
            &recipe.regions,
            &recipe.symbols,
            &options,
        )?;
        return Ok((db, report));
    }

    let initial_arch = options.arch.unwrap_or(ArchId::X86_64);
    let initial_endian = options
        .endian
        .or_else(|| initial_arch.default_endianness())
        .unwrap_or(Endianness::Little);
    let mut db = ProgramDb::new(initial_arch, initial_endian);
    let mut report = match format {
        BinaryFormat::Unknown => return Err(LoaderError::EmptyInput),
        BinaryFormat::Raw => {
            if options.format_override.is_none()
                && let Some(kind) = detect_firmware_container(bytes)
            {
                load_firmware_container_kind_into(&mut db, bytes, kind, &options)?
            } else {
                load_raw_into(&mut db, bytes, &options)?
            }
        }
        BinaryFormat::Elf | BinaryFormat::Pe | BinaryFormat::MachO => {
            load_object_into(&mut db, bytes, format, &options)?
        }
    };

    if !recipe.symbols.is_empty() {
        let mut tx = db.begin();
        let prov = Provenance::certain(ProvenanceKind::Loader, "recipe");
        for (name, vaddr, is_func) in &recipe.symbols {
            let (norm, is_thumb) = normalize_code_addr(report.arch, *vaddr);
            let addr = Address::new(options.space, norm);
            let kind = if *is_func {
                SymbolKind::Function
            } else {
                SymbolKind::Data
            };
            let _sym_id = tx.add_symbol(name.clone(), addr, 0, kind, None, prov.clone())?;
            report.symbol_count += 1;
            if *is_func {
                let _func_id = tx.add_function(addr, name.clone(), None, None, prov.clone())?;
                report.function_count += 1;
                if let Some(paint) = point_thumb_paint(report.arch, addr, is_thumb, prov.clone()) {
                    tx.put_context_paint(paint)?;
                }
            }
        }
        report.revision = tx.commit()?;
    }

    Ok((db, report))
}

fn load_regions_into(
    db: &mut ProgramDb,
    bytes: &[u8],
    arch: ArchId,
    endian: Endianness,
    regions: &[LoadRegion],
    extra_symbols: &[(String, u64, bool)],
    options: &LoadOptions,
) -> Result<LoadReport, LoaderError> {
    if regions.is_empty() {
        return Err(LoaderError::InvalidConfig {
            reason: "load recipe must contain at least one region".to_string(),
        });
    }
    let ptr_bytes = arch.default_pointer_bytes().unwrap_or(8);
    let packer = detect_packer(bytes, &[]);
    let mut diagnostics = Vec::new();
    if !matches!(packer, PackerInfo::None) {
        diagnostics.push(LoadDiagnostic::warning(
            DiagnosticKind::PackerDetected,
            None,
            format!("packer or high-entropy payload detected: {packer:?}"),
        ));
    }

    let prov = Provenance::certain(ProvenanceKind::Loader, "raw");
    let mut tx = db.begin();
    prepare_db_space(&mut tx, options.space, arch, endian, ptr_bytes)?;

    let mut base_addr = u64::MAX;
    let mut segment_count = 0usize;
    let input_len = bytes.len() as u64;

    for region in regions {
        prepare_db_space(&mut tx, region.space, arch, endian, ptr_bytes)?;
        if region.mem_len == 0 {
            return Err(LoaderError::MalformedSegment {
                name: region.name.clone(),
                reason: "region `mem_len` must be > 0".to_string(),
            });
        }
        if region.file_len > region.mem_len {
            return Err(LoaderError::MalformedSegment {
                name: region.name.clone(),
                reason: format!(
                    "region `file_len` ({:#x}) exceeds `mem_len` ({:#x})",
                    region.file_len, region.mem_len
                ),
            });
        }
        let file_end = region
            .file_offset
            .checked_add(region.file_len)
            .ok_or_else(|| LoaderError::AddressOverflow {
                context: format!("computing file end for region `{}`", region.name),
            })?;
        if file_end > input_len {
            return Err(LoaderError::TruncatedSegment {
                name: region.name.clone(),
                offset: region.file_offset,
                end: file_end,
                input_len,
            });
        }
        let range =
            AddrRange::from_len(region.space, region.vaddr, region.mem_len).map_err(|_err| {
                LoaderError::AddressOverflow {
                    context: format!("computing virtual range for region `{}`", region.name),
                }
            })?;
        let start_usize =
            usize::try_from(region.file_offset).map_err(|_err| LoaderError::AddressOverflow {
                context: format!("converting file_offset for region `{}`", region.name),
            })?;
        let end_usize = usize::try_from(file_end).map_err(|_err| LoaderError::AddressOverflow {
            context: format!("converting file_end for region `{}`", region.name),
        })?;
        let data = bytes[start_usize..end_usize].to_vec();
        let file_off = (region.file_len > 0).then_some(region.file_offset);
        let seg = Segment::new(
            range,
            region.perms,
            region.name.clone(),
            file_off,
            region.zero_fill,
            data,
            prov.clone(),
        )?;
        tx.add_segment(seg).map_err(map_segment_err)?;
        if region.space == options.space {
            base_addr = base_addr.min(region.vaddr);
        }
        segment_count += 1;

        if arch == ArchId::Thumb && region.perms.contains(Perms::EXECUTE) {
            tx.put_context_paint(ContextPaint {
                range,
                mask: ARM_TMODE_MASK,
                value: ARM_TMODE_THUMB,
                provenance: prov.clone(),
            })?;
        }
    }

    if base_addr == u64::MAX {
        base_addr = regions.first().map_or(0, |r| r.vaddr);
    }

    let mut entry_points = Vec::new();
    let mut function_count = 0usize;
    let mut symbol_count = 0usize;

    for (idx, &raw_entry) in options.entry_points.iter().enumerate() {
        let (norm, is_thumb) = normalize_code_addr(arch, raw_entry);
        let addr = Address::new(options.space, norm);
        if !entry_points.contains(&addr) {
            entry_points.push(addr);
            let name = if idx == 0 {
                "_start".to_string()
            } else {
                format!("entry_{norm:x}")
            };
            let _sym_id = tx.add_symbol(
                name.clone(),
                addr,
                0,
                SymbolKind::Function,
                None,
                prov.clone(),
            )?;
            let _func_id = tx.add_function(addr, name, None, None, prov.clone())?;
            symbol_count += 1;
            function_count += 1;
            if let Some(paint) = point_thumb_paint(arch, addr, is_thumb, prov.clone()) {
                tx.put_context_paint(paint)?;
            }
        }
    }

    for (name, vaddr, is_func) in extra_symbols {
        let (norm, is_thumb) = normalize_code_addr(arch, *vaddr);
        let addr = Address::new(options.space, norm);
        let kind = if *is_func {
            SymbolKind::Function
        } else {
            SymbolKind::Data
        };
        let _sym_id = tx.add_symbol(name.clone(), addr, 0, kind, None, prov.clone())?;
        symbol_count += 1;
        if *is_func {
            let _func_id = tx.add_function(addr, name.clone(), None, None, prov.clone())?;
            function_count += 1;
            if let Some(paint) = point_thumb_paint(arch, addr, is_thumb, prov.clone()) {
                tx.put_context_paint(paint)?;
            }
        }
    }

    let revision = tx.commit()?;
    Ok(LoadReport {
        format: BinaryFormat::Raw,
        arch,
        endian,
        entry_points,
        base_addr,
        segment_count,
        symbol_count,
        function_count,
        reloc_count: 0,
        packer,
        diagnostics,
        revision,
        auxv: None,
        isa_features: gndli_core::IsaFeatureProfile::from_arch_default(arch),
        build_id: None,
        gnu_debuglink: None,
        symbol_versions: Vec::new(),
    })
}

pub(crate) const fn normalize_code_addr(arch: ArchId, raw: u64) -> (u64, bool) {
    match arch {
        ArchId::Arm | ArchId::Thumb => {
            if (raw & 1) != 0 {
                (raw & !1, true)
            } else {
                (raw, matches!(arch, ArchId::Thumb))
            }
        }
        _ => (raw, false),
    }
}

pub(crate) fn point_thumb_paint(
    arch: ArchId,
    addr: Address,
    is_thumb: bool,
    provenance: Provenance,
) -> Option<ContextPaint> {
    if !matches!(arch, ArchId::Arm | ArchId::Thumb) {
        return None;
    }
    let width = if is_thumb { 2u64 } else { 4u64 };
    let end = addr.offset.checked_add(width)?;
    let Ok(range) = AddrRange::new(addr.space, addr.offset, end) else {
        return None;
    };
    Some(ContextPaint {
        range,
        mask: ARM_TMODE_MASK,
        value: if is_thumb {
            ARM_TMODE_THUMB
        } else {
            ARM_TMODE_ARM
        },
        provenance,
    })
}

pub(crate) fn map_segment_err(err: gndli_core::ProgramError) -> LoaderError {
    match err {
        gndli_core::ProgramError::OverlappingSegment {
            name,
            range,
            existing_name,
            existing_range,
        } => LoaderError::OverlappingSegment {
            name,
            range,
            existing: existing_name,
            existing_range,
        },
        gndli_core::ProgramError::AddressOverflow { space, offset, len } => {
            LoaderError::AddressOverflow {
                context: format!("mapping segment in {space} at {offset:#x} + {len:#x}"),
            }
        }
        other => LoaderError::Program(other),
    }
}

/// Load the optional sidecar PDB file specified by `options.pdb_path` into `db`, updating
/// `report` counts, revision, and diagnostics.
///
/// Rejects symlinks, non-regular files, and files exceeding [`crate::patch::MAX_PATCH_FILE_BYTES`].
/// Returns `Ok(())` without modifying `db` when `options.pdb_path` is `None`.
#[cfg(all(feature = "pdb", not(target_arch = "wasm32")))]
pub fn apply_optional_pdb(
    db: &mut ProgramDb,
    report: &mut LoadReport,
    options: &LoadOptions,
) -> Result<(), LoaderError> {
    use std::io::Read;

    let Some(ref pdb_path) = options.pdb_path else {
        return Ok(());
    };
    let lmeta = std::fs::symlink_metadata(pdb_path)?;
    if lmeta.file_type().is_symlink() || !lmeta.is_file() {
        return Err(LoaderError::Pdb(format!(
            "PDB path `{}` must be a regular non-symlink file",
            pdb_path.display()
        )));
    }
    let file = std::fs::File::open(pdb_path)?;
    let meta = file.metadata()?;
    let cap = crate::patch::MAX_PATCH_FILE_BYTES;
    if !meta.is_file() || meta.len() > cap {
        return Err(LoaderError::Pdb(format!(
            "PDB file `{}` ({} B) is not a bounded regular file (cap {cap} B)",
            pdb_path.display(),
            meta.len()
        )));
    }
    let mut pdb_bytes = Vec::new();
    let _n = file
        .take(cap.saturating_add(1))
        .read_to_end(&mut pdb_bytes)?;
    if (pdb_bytes.len() as u64) > cap {
        return Err(LoaderError::Pdb(format!(
            "PDB file `{}` grew past cap of {cap} B",
            pdb_path.display()
        )));
    }
    let stats = crate::pdb_load::load_pdb_bytes(db, &pdb_bytes, report.base_addr)?;
    report.symbol_count += stats.symbols_added;
    report.function_count += stats.functions_added;
    report.revision = db.view().revision();
    report.diagnostics.push(LoadDiagnostic::note(
        DiagnosticKind::Dwarf,
        None,
        format!(
            "loaded PDB `{}` ({} sym, {} fn, {} type)",
            pdb_path.display(),
            stats.symbols_added,
            stats.functions_added,
            stats.types_added
        ),
    ));
    Ok(())
}

/// Import any C header (`.h`) or Ghidra type archive (`.gdt`) files listed in
/// `options.type_archive_paths` into `db`, updating `report` revision and diagnostics.
///
/// Rejects symlinks, non-regular files, and files exceeding
/// [`crate::type_archive::MAX_ARCHIVE_FILE_BYTES`]. Returns `Ok(())` without modifying `db` when
/// `options.type_archive_paths` is empty.
#[cfg(not(target_arch = "wasm32"))]
pub fn apply_optional_type_archives(
    db: &mut ProgramDb,
    report: &mut LoadReport,
    options: &LoadOptions,
) -> Result<(), LoaderError> {
    if options.type_archive_paths.is_empty() {
        return Ok(());
    }
    let fallback_ptr = db.default_space().filter(|s| s.addr_bytes > 0).map_or_else(
        || u32::from(report.arch.default_pointer_bytes().unwrap_or(8)),
        |s| u32::from(s.addr_bytes),
    );
    let header_model =
        crate::type_archive::DataModel::for_target_with_ptr(report.format, fallback_ptr);
    for archive_path in &options.type_archive_paths {
        let bytes = crate::type_archive::read_bounded_archive_file(archive_path)?;
        let ta_opts = match crate::type_archive::detect_type_archive_format(&bytes) {
            Some(crate::type_archive::TypeArchiveFormat::GhidraGdt) => {
                // Leave `data_model: None` so the archive's `DataTypeManager` metadata governs
                // pointer/long/wchar widths (falling back to the DB's default space width).
                crate::type_archive::TypeArchiveOptions::new()
            }
            _ => crate::type_archive::TypeArchiveOptions::new().with_data_model(header_model),
        };
        let index = crate::type_archive::import_type_archive_bytes(db, &bytes, &ta_opts)?;
        report.revision = db.view().revision();
        report.diagnostics.push(LoadDiagnostic::note(
            DiagnosticKind::TypeArchive,
            None,
            format!(
                "loaded type archive `{}` (interned={}, reused={}, structs={}, enums={}, typedefs={}, protos={}, fns_typed={})",
                archive_path.display(),
                index.stats.types_interned,
                index.stats.types_reused,
                index.stats.structs_defined,
                index.stats.enums_defined,
                index.stats.typedefs_defined,
                index.stats.prototypes_parsed,
                index.stats.functions_typed
            ),
        ));
    }
    Ok(())
}

/// Return the configured optional sidecar PDB path when compiled with `feature = "pdb"`.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn optional_pdb_path(options: &LoadOptions) -> Option<&Path> {
    #[cfg(feature = "pdb")]
    {
        options.pdb_path.as_deref()
    }
    #[cfg(not(feature = "pdb"))]
    {
        let _unused = options;
        None
    }
}

/// Set the optional sidecar PDB path when compiled with `feature = "pdb"`, returning `false`
/// when `gndli-loader` was built without PDB support.
#[cfg(not(target_arch = "wasm32"))]
pub fn set_optional_pdb_path(options: &mut LoadOptions, path: std::path::PathBuf) -> bool {
    #[cfg(feature = "pdb")]
    {
        options.pdb_path = Some(path);
        true
    }
    #[cfg(not(feature = "pdb"))]
    {
        let _unused = (options, path);
        false
    }
}

/// Apply any optional sidecar PDB (when the `pdb` feature is enabled) and type archive files
/// configured in `options` to `db`, updating `report` in place.
#[cfg(not(target_arch = "wasm32"))]
pub fn apply_optional_pdb_and_type_archives(
    db: &mut ProgramDb,
    report: &mut LoadReport,
    options: &LoadOptions,
) -> Result<(), LoaderError> {
    #[cfg(feature = "pdb")]
    apply_optional_pdb(db, report, options)?;
    apply_optional_type_archives(db, report, options)?;
    Ok(())
}

/// Read a binary file from the host filesystem and load it using `options`.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_file(
    path: impl AsRef<Path>,
    options: &LoadOptions,
) -> Result<(ProgramDb, LoadReport), LoaderError> {
    let bytes = std::fs::read(path)?;
    let (mut db, mut report) = crate::load_bytes(&bytes, options)?;
    apply_optional_pdb_and_type_archives(&mut db, &mut report, options)?;
    Ok((db, report))
}

/// Read a binary file from the host filesystem and load it using `recipe`.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_file_with_recipe(
    path: impl AsRef<Path>,
    recipe: &LoadRecipe,
) -> Result<(ProgramDb, LoadReport), LoaderError> {
    let bytes = std::fs::read(path)?;
    let (mut db, mut report) = load_from_recipe(&bytes, recipe)?;
    apply_optional_pdb_and_type_archives(&mut db, &mut report, &recipe.options)?;
    Ok((db, report))
}

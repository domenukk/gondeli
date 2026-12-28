// SPDX-License-Identifier: MIT OR Apache-2.0
//! Container-aware `append_container_section` and `PatchMode::GrowSegment` execution helpers.
//!
//! Extracted from `patch.rs` to keep module sizes well below the 1,200-LOC cap while keeping all
//! public signatures in `patch.rs` unchanged.

use gndli_core::{Perms, align_up_saturating, read_u16_le, read_u32_le};

use crate::detect::detect_format;
use crate::error::LoaderError;
#[cfg(not(target_arch = "wasm32"))]
use crate::patch::verify_resolved_spans;
use crate::patch::{
    ContainerAppendResult, MAX_PATCH_FILE_BYTES, PatchMode, PatchOp, apply_patches_bytes,
};
use crate::patch_ext::{
    MAX_PE_FILE_ALIGN, append_elf_load_segment, append_pe_section, inject_macho_gndli_section,
    is_thin_macho_magic, parse_macho_fat_full, thin_macho_min_hdr_len,
};
use crate::patch_fmt::{
    PN_XNUM, macho_parse_err, parse_elf_phdr_table, read_u32_end, resign_macho_adhoc_for_patches,
    resign_macho_adhoc_thin, strip_pe_authenticode, update_pe_checksum_in_memory,
};
use crate::patch_va::{
    is_java_class_magic, is_macho_fat, repack_replacing_slice, touched_fat_slice_indices,
};
use crate::recipe::{BinaryFormat, DiagnosticKind, LoadDiagnostic};

/// Default section name appended by [`PatchMode::GrowSegment`] on ELF and PE containers.
const GROW_SECTION_NAME_ELF_PE: &str = ".gndli";

/// Default section name appended by [`PatchMode::GrowSegment`] on Mach-O containers.
const GROW_SECTION_NAME_MACHO: &str = "__gndli";

const DEFAULT_PAGE_ALIGN: u64 = 0x1000;
const ARM_MACHO_PAGE_ALIGN: u64 = 0x4000;
const MACHO_CPU_TYPE_MASK: u32 = 0x00ff_ffff;
const MACHO_CPU_TYPE_ARM: u32 = 12;
const MACHO32_INJECT_CMD_LEN: usize = 56 + 68;
const MACHO64_INJECT_CMD_LEN: usize = 72 + 80;
const PE_DOS_HDR_MIN: usize = 0x40;
const PE_LFANEW_OFF: usize = 0x3c;
const PE_COFF_HDR_LEN: usize = 24;
const PE_OPT_MIN_LEN: usize = 68;
const PE_OPT_MAGIC_32: u16 = 0x010b;
const PE_OPT_MAGIC_64: u16 = 0x020b;
const PE_MIN_FILE_ALIGN: u64 = 0x200;
const PE_SECTION_HDR_LEN: usize = 40;
const WASM_V1_MAGIC: &[u8; 8] = b"\0asm\x01\0\0\0";
const ZIP_LOCAL_MAGIC: &[u8; 4] = b"PK\x03\x04";

pub(crate) struct AppliedPatchBytes {
    pub bytes: Vec<u8>,
    pub warnings: Vec<LoadDiagnostic>,
    #[cfg(not(target_arch = "wasm32"))]
    pub relocated_tail_ops: Vec<PatchOp>,
    #[cfg(not(target_arch = "wasm32"))]
    pub pre_fixup_in_place_spans: usize,
}

/// Return a human-readable reason when `head` (first `>= 8` bytes when available) begins with a
/// structured non-ELF/PE/Mach-O container signature that [`PatchMode::GrowSegment`] must reject
/// instead of silently raw-resizing.
pub(crate) fn unsupported_grow_container_reason(head: &[u8]) -> Option<&'static str> {
    if is_java_class_magic(head) {
        Some("Java .class (0xcafebabe)")
    } else if head.starts_with(WASM_V1_MAGIC) {
        Some("WebAssembly module")
    } else if head.starts_with(ZIP_LOCAL_MAGIC) {
        Some("ZIP archive")
    } else {
        None
    }
}

/// Validate a structured container's header and projected output size *before* allocating a
/// potentially large `GrowSegment` tail buffer (up to [`MAX_PATCH_FILE_BYTES`]).
fn validate_grow_target_before_alloc(
    base: &[u8],
    fmt: BinaryFormat,
    tail_len: u64,
) -> Result<(), LoaderError> {
    match fmt {
        BinaryFormat::Elf => {
            let tbl = parse_elf_phdr_table(base)?;
            let new_phnum = tbl
                .phnum
                .checked_add(2)
                .ok_or_else(|| LoaderError::Patch("ELF phnum overflow".to_string()))?;
            if new_phnum >= usize::from(PN_XNUM) {
                return Err(LoaderError::Patch(format!(
                    "relocated e_phnum {new_phnum} exceeds 16-bit ELF header limit ({PN_XNUM:#x})"
                )));
            }
            let min_ent = if tbl.is_64 { 56usize } else { 32usize };
            let phent = if tbl.phnum == 0 && tbl.phentsize == 0 {
                min_ent
            } else {
                tbl.phentsize
            };
            let pht_bytes = (new_phnum as u64)
                .checked_mul(phent as u64)
                .ok_or_else(|| LoaderError::Patch("ELF PHT size overflow".to_string()))?;
            let pht_off = align_up_saturating(base.len() as u64, DEFAULT_PAGE_ALIGN);
            let pht_end = pht_off
                .checked_add(pht_bytes)
                .ok_or_else(|| LoaderError::Patch("ELF PHT end overflow".to_string()))?;
            let payload_off = align_up_saturating(pht_end, DEFAULT_PAGE_ALIGN);
            let final_len = payload_off
                .checked_add(tail_len)
                .ok_or_else(|| LoaderError::Patch("ELF payload length overflow".to_string()))?;
            if final_len > MAX_PATCH_FILE_BYTES {
                return Err(LoaderError::Patch(format!(
                    "ELF size {final_len:#x} exceeds limit {MAX_PATCH_FILE_BYTES:#x}"
                )));
            }
            Ok(())
        }
        BinaryFormat::Pe => {
            let pe_err = |reason: &str| LoaderError::Parse {
                format: BinaryFormat::Pe,
                reason: reason.to_string(),
            };
            if base.len() < PE_DOS_HDR_MIN || !base.starts_with(b"MZ") {
                return Err(pe_err("missing MZ DOS header"));
            }
            let lfanew = usize::try_from(
                read_u32_le(base, PE_LFANEW_OFF).ok_or_else(|| pe_err("truncated e_lfanew"))?,
            )
            .map_err(|_err| pe_err("e_lfanew exceeds usize"))?;
            let pe_hdr = base
                .get(lfanew..)
                .ok_or_else(|| pe_err("e_lfanew exceeds file length"))?;
            if pe_hdr.len() < PE_COFF_HDR_LEN || &pe_hdr[..4] != b"PE\0\0" {
                return Err(pe_err("missing PE\\0\\0 signature"));
            }
            let num_sections = read_u16_le(pe_hdr, 6).ok_or_else(|| pe_err("NumberOfSections"))?;
            if num_sections == u16::MAX {
                return Err(LoaderError::Patch(
                    "PE NumberOfSections overflow".to_string(),
                ));
            }
            let opt_size = usize::from(read_u16_le(pe_hdr, 20).ok_or_else(|| pe_err("opt_size"))?);
            let opt = pe_hdr
                .get(PE_COFF_HDR_LEN..PE_COFF_HDR_LEN + opt_size)
                .ok_or_else(|| pe_err("truncated OptionalHeader"))?;
            if opt.len() < PE_OPT_MIN_LEN
                || !matches!(read_u16_le(opt, 0), Some(PE_OPT_MAGIC_32 | PE_OPT_MAGIC_64))
            {
                return Err(pe_err("unsupported or truncated PE OptionalHeader magic"));
            }
            let sec_align = u64::from(read_u32_le(opt, 32).unwrap_or(0));
            let file_align = u64::from(read_u32_le(opt, 36).unwrap_or(0));
            if sec_align == 0
                || !sec_align.is_power_of_two()
                || !(PE_MIN_FILE_ALIGN..=MAX_PE_FILE_ALIGN).contains(&file_align)
                || !file_align.is_power_of_two()
                || file_align > sec_align
            {
                return Err(pe_err("invalid PE SectionAlignment / FileAlignment"));
            }
            let new_table_end = lfanew
                .checked_add(PE_COFF_HDR_LEN)
                .and_then(|v| v.checked_add(opt_size))
                .and_then(|v| v.checked_add((usize::from(num_sections) + 1) * PE_SECTION_HDR_LEN))
                .ok_or_else(|| pe_err("PE section table overflow"))?;
            if new_table_end > base.len() {
                return Err(LoaderError::Patch(
                    "insufficient PE header padding for new IMAGE_SECTION_HEADER".to_string(),
                ));
            }
            let raw_off = align_up_saturating(base.len() as u64, file_align);
            let raw_sz = align_up_saturating(tail_len, file_align);
            let final_len = raw_off
                .checked_add(raw_sz)
                .ok_or_else(|| LoaderError::Patch("PE output size overflow".to_string()))?;
            if final_len > MAX_PATCH_FILE_BYTES || final_len > u64::from(u32::MAX) {
                return Err(LoaderError::Patch(format!(
                    "PE output size {final_len:#x} exceeds limit"
                )));
            }
            Ok(())
        }
        BinaryFormat::MachO => {
            let Some((endian, is_64)) = is_thin_macho_magic(base) else {
                return Err(macho_parse_err("expected thin Mach-O 32/64 header"));
            };
            let hdr_len = thin_macho_min_hdr_len(is_64);
            if base.len() < hdr_len {
                return Err(macho_parse_err("truncated Mach-O header"));
            }
            let cputype = read_u32_end(base, 4, endian).unwrap_or(0);
            let page_align = if (cputype & MACHO_CPU_TYPE_MASK) == MACHO_CPU_TYPE_ARM {
                ARM_MACHO_PAGE_ALIGN
            } else {
                DEFAULT_PAGE_ALIGN
            };
            let sizeofcmds = usize::try_from(read_u32_end(base, 20, endian).unwrap_or(0))
                .map_err(|_err| macho_parse_err("Mach-O sizeofcmds exceeds usize"))?;
            let cmds_end = hdr_len
                .checked_add(sizeofcmds)
                .filter(|&e| e <= base.len())
                .ok_or_else(|| macho_parse_err("Mach-O load commands extend past EOF"))?;
            let new_cmd_len = if is_64 {
                MACHO64_INJECT_CMD_LEN
            } else {
                MACHO32_INJECT_CMD_LEN
            };
            let new_cmds_end = cmds_end
                .checked_add(new_cmd_len)
                .ok_or_else(|| macho_parse_err("Mach-O sizeofcmds overflow"))?;
            if new_cmds_end > base.len() {
                return Err(LoaderError::Patch(
                    "insufficient Mach-O header padding for injected segment".to_string(),
                ));
            }
            if base[cmds_end..new_cmds_end].iter().any(|&b| b != 0) {
                return Err(LoaderError::Patch(
                    "Mach-O load-command padding region is non-zero; refusing to overwrite"
                        .to_string(),
                ));
            }
            let file_off = align_up_saturating(base.len() as u64, page_align);
            let vmsize = align_up_saturating(tail_len, page_align);
            let final_len = file_off
                .checked_add(vmsize)
                .ok_or_else(|| LoaderError::Patch("Mach-O output size overflow".to_string()))?;
            if final_len > MAX_PATCH_FILE_BYTES {
                return Err(LoaderError::Patch(format!(
                    "Mach-O output {final_len:#x} exceeds limit {MAX_PATCH_FILE_BYTES:#x}"
                )));
            }
            Ok(())
        }
        BinaryFormat::Raw | BinaryFormat::Unknown => Err(LoaderError::Patch(format!(
            "cannot append container section to format {fmt}"
        ))),
    }
}

pub(crate) fn append_container_section_inner(
    bytes: &[u8],
    section_name: &str,
    payload: &[u8],
    perms: Perms,
) -> Result<(Vec<u8>, ContainerAppendResult), LoaderError> {
    let format = detect_format(bytes);
    match format {
        BinaryFormat::Elf => {
            let mut flags = 0u32;
            if perms.contains(Perms::READ) {
                flags |= object::elf::PF_R;
            }
            if perms.contains(Perms::WRITE) {
                flags |= object::elf::PF_W;
            }
            if perms.contains(Perms::EXECUTE) {
                flags |= object::elf::PF_X;
            }
            let (out, reloc) = append_elf_load_segment(bytes, payload, flags, DEFAULT_PAGE_ALIGN)?;
            Ok((
                out,
                ContainerAppendResult {
                    format,
                    file_offset: reloc
                        .payload_file_offset
                        .unwrap_or(reloc.segment_file_offset),
                    vaddr: reloc.payload_vaddr.unwrap_or(reloc.segment_vaddr),
                    payload_len: payload.len() as u64,
                    warnings: Vec::new(),
                },
            ))
        }
        BinaryFormat::Pe => {
            let mut chars = if perms.contains(Perms::EXECUTE) {
                object::pe::IMAGE_SCN_CNT_CODE
            } else {
                object::pe::IMAGE_SCN_CNT_INITIALIZED_DATA
            };
            if perms.contains(Perms::READ) {
                chars |= object::pe::IMAGE_SCN_MEM_READ;
            }
            if perms.contains(Perms::WRITE) {
                chars |= object::pe::IMAGE_SCN_MEM_WRITE;
            }
            if perms.contains(Perms::EXECUTE) {
                chars |= object::pe::IMAGE_SCN_MEM_EXECUTE;
            }
            let (out, app) = append_pe_section(bytes, section_name, payload, chars)?;
            Ok((
                out,
                ContainerAppendResult {
                    format,
                    file_offset: u64::from(app.raw_offset),
                    vaddr: u64::from(app.virtual_address),
                    payload_len: u64::from(app.virtual_size),
                    warnings: app.warnings,
                },
            ))
        }
        BinaryFormat::MachO => {
            let mut prot = 0u32;
            if perms.contains(Perms::READ) {
                prot |= object::macho::VM_PROT_READ;
            }
            if perms.contains(Perms::WRITE) {
                prot |= object::macho::VM_PROT_WRITE;
            }
            if perms.contains(Perms::EXECUTE) {
                prot |= object::macho::VM_PROT_EXECUTE;
            }
            // Pass `align = 0` so `inject_macho_segment` selects the architecture default
            // (16 KiB for ARM/ARM64, 4 KiB otherwise), then re-sign ad-hoc SHA-256 consistently
            // with Fat Mach-O slice injection and surface all warnings.
            let (mut out, inj) = inject_macho_gndli_section(bytes, section_name, payload, prot, 0)?;
            let warnings = resign_macho_adhoc_thin(&mut out)?;
            Ok((
                out,
                ContainerAppendResult {
                    format,
                    file_offset: inj.file_offset,
                    vaddr: inj.vmaddr,
                    payload_len: inj.size,
                    warnings,
                },
            ))
        }
        BinaryFormat::Raw | BinaryFormat::Unknown => Err(LoaderError::Patch(format!(
            "cannot append named container section `{section_name}` to format {format}"
        ))),
    }
}

pub(crate) fn apply_patches_bytes_with_mode_inner(
    orig: &[u8],
    patches: &[PatchOp],
    mode: PatchMode,
) -> Result<AppliedPatchBytes, LoaderError> {
    let orig_len = orig.len() as u64;
    let mut warnings = Vec::new();
    #[cfg(not(target_arch = "wasm32"))]
    let mut relocated_tail_ops = Vec::new();
    #[cfg(not(target_arch = "wasm32"))]
    let mut pre_fixup_in_place_spans = 0usize;
    let mut grew_structured = false;

    let mut out = match mode {
        PatchMode::InPlace => {
            // Validate Fat Mach-O slice boundaries against `orig` before writing so overwriting
            // bytes `0..4` (magic) cannot bypass `touched_fat_slice_indices`.
            if is_macho_fat(orig) {
                let parsed = parse_macho_fat_full(orig)?;
                let _touched = touched_fat_slice_indices(&parsed.slices, patches)?;
            }
            apply_patches_bytes(orig, patches)?
        }
        PatchMode::GrowSegment => {
            let mut max_end = orig_len;
            for op in patches {
                let end = op
                    .offset
                    .checked_add(op.bytes.len() as u64)
                    .ok_or_else(|| LoaderError::Patch("patch offset + len overflow".to_string()))?;
                if end > MAX_PATCH_FILE_BYTES {
                    return Err(LoaderError::Patch(format!(
                        "patch end {end:#x} exceeds limit {MAX_PATCH_FILE_BYTES:#x}"
                    )));
                }
                // Zero-length ops overwrite nothing and never trigger growth (uniform across raw
                // and structured containers).
                if !op.bytes.is_empty() {
                    max_end = max_end.max(end);
                }
            }
            if max_end <= orig_len {
                let non_empty: Vec<PatchOp> = patches
                    .iter()
                    .filter(|op| !op.bytes.is_empty())
                    .cloned()
                    .collect();
                if is_macho_fat(orig) {
                    let parsed = parse_macho_fat_full(orig)?;
                    let _touched = touched_fat_slice_indices(&parsed.slices, &non_empty)?;
                }
                let base = apply_patches_bytes(orig, &non_empty)?;
                #[cfg(not(target_arch = "wasm32"))]
                {
                    pre_fixup_in_place_spans =
                        verify_resolved_spans(&mut std::io::Cursor::new(&base), &non_empty)?;
                }
                base
            } else {
                let orig_fmt = detect_format(orig);
                match orig_fmt {
                    BinaryFormat::Raw | BinaryFormat::Unknown => {
                        if let Some(kind) = unsupported_grow_container_reason(orig) {
                            return Err(LoaderError::Patch(format!(
                                "cannot GrowSegment a {kind}; structured container growth is unsupported"
                            )));
                        }
                        let target_len = usize::try_from(max_end).map_err(|_err| {
                            LoaderError::Patch("target patch size exceeds usize".to_string())
                        })?;
                        let mut buf = orig.to_vec();
                        buf.resize(target_len, 0);
                        for op in patches {
                            if op.bytes.is_empty() {
                                continue;
                            }
                            let s = op.offset as usize;
                            buf[s..s + op.bytes.len()].copy_from_slice(&op.bytes);
                        }
                        buf
                    }
                    BinaryFormat::Elf | BinaryFormat::Pe | BinaryFormat::MachO => {
                        let mut in_place_ops = Vec::new();
                        let mut tail_ops = Vec::new();
                        for op in patches {
                            if op.bytes.is_empty() {
                                continue;
                            }
                            let end = op.offset + op.bytes.len() as u64;
                            if end <= orig_len {
                                in_place_ops.push(op.clone());
                            } else if op.offset < orig_len {
                                return Err(LoaderError::Patch(format!(
                                    "GrowSegment patch [{:#x}, {end:#x}) straddles EOF ({orig_len:#x}) of {orig_fmt} container; split into an in-place patch and a past-EOF append",
                                    op.offset
                                )));
                            } else {
                                tail_ops.push(op);
                            }
                        }
                        if orig_fmt == BinaryFormat::MachO && is_macho_fat(orig) {
                            // Validate Fat header, single-slice requirement, and in-place bounds
                            // before any tail allocation.
                            let parsed = parse_macho_fat_full(orig)?;
                            if parsed.slices.len() != 1 {
                                return Err(LoaderError::Patch(format!(
                                    "ambiguous Fat/universal Mach-O with {} slices for GrowSegment; call patch_macho_fat_slice with an explicit fat_slice index",
                                    parsed.slices.len()
                                )));
                            }
                            let s0 = parsed.slices[0];
                            let mut slice_ops =
                                Vec::with_capacity(in_place_ops.len() + tail_ops.len());
                            for op in in_place_ops {
                                let end = op.offset + op.bytes.len() as u64;
                                if op.offset < s0.offset || end > s0.offset + s0.size {
                                    return Err(LoaderError::Patch(format!(
                                        "patch [{:#x}, {end:#x}) lies outside Fat Mach-O slice 0 [{:#x}, {:#x})",
                                        op.offset,
                                        s0.offset,
                                        s0.offset + s0.size
                                    )));
                                }
                                slice_ops.push(PatchOp {
                                    offset: op.offset - s0.offset,
                                    bytes: op.bytes,
                                });
                            }
                            for op in tail_ops {
                                let rel = op.offset - orig_len;
                                slice_ops.push(PatchOp {
                                    offset: s0.size.checked_add(rel).ok_or_else(|| {
                                        LoaderError::Patch(
                                            "Fat Mach-O slice tail offset overflow".to_string(),
                                        )
                                    })?,
                                    bytes: op.bytes.clone(),
                                });
                            }
                            let s_start = usize::try_from(s0.offset).map_err(|_err| {
                                LoaderError::Patch("MachOFat slice offset overflow".to_string())
                            })?;
                            let s_end = usize::try_from(s0.offset + s0.size).map_err(|_err| {
                                LoaderError::Patch("MachOFat slice end overflow".to_string())
                            })?;
                            let mut inner = apply_patches_bytes_with_mode_inner(
                                &orig[s_start..s_end],
                                &slice_ops,
                                PatchMode::GrowSegment,
                            )?;
                            for w in &mut inner.warnings {
                                w.message = format!("fat slice 0: {}", w.message);
                            }
                            let repacked = repack_replacing_slice(orig, &parsed, 0, &inner.bytes)?;
                            #[cfg(not(target_arch = "wasm32"))]
                            {
                                let new_parsed = parse_macho_fat_full(&repacked)?;
                                let new_s0_off = new_parsed.slices[0].offset;
                                for op in inner.relocated_tail_ops {
                                    let off =
                                        new_s0_off.checked_add(op.offset).ok_or_else(|| {
                                            LoaderError::Patch(
                                                "repacked MachOFat tail offset overflow"
                                                    .to_string(),
                                            )
                                        })?;
                                    relocated_tail_ops.push(PatchOp {
                                        offset: off,
                                        bytes: op.bytes,
                                    });
                                }
                                pre_fixup_in_place_spans = inner.pre_fixup_in_place_spans;
                            }
                            return Ok(AppliedPatchBytes {
                                bytes: repacked,
                                warnings: inner.warnings,
                                #[cfg(not(target_arch = "wasm32"))]
                                relocated_tail_ops,
                                #[cfg(not(target_arch = "wasm32"))]
                                pre_fixup_in_place_spans,
                            });
                        }

                        let base = apply_patches_bytes(orig, &in_place_ops)?;
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            pre_fixup_in_place_spans = verify_resolved_spans(
                                &mut std::io::Cursor::new(&base),
                                &in_place_ops,
                            )?;
                        }
                        let tail_len_u64 = max_end - orig_len;
                        // Validate container header and projected size before allocating `tail`.
                        validate_grow_target_before_alloc(
                            &base,
                            detect_format(&base),
                            tail_len_u64,
                        )?;
                        let tail_len = usize::try_from(tail_len_u64).map_err(|_err| {
                            LoaderError::Patch("appended payload size exceeds usize".to_string())
                        })?;
                        let mut tail = vec![0u8; tail_len];
                        for op in tail_ops {
                            let rel = (op.offset - orig_len) as usize;
                            tail[rel..rel + op.bytes.len()].copy_from_slice(&op.bytes);
                        }
                        let sec_name = if orig_fmt == BinaryFormat::MachO {
                            GROW_SECTION_NAME_MACHO
                        } else {
                            GROW_SECTION_NAME_ELF_PE
                        };
                        let (appended_bytes, meta) =
                            append_container_section_inner(&base, sec_name, &tail, Perms::RX)?;
                        warnings.extend(meta.warnings);
                        warnings.push(LoadDiagnostic::note(
                            DiagnosticKind::General,
                            None,
                            format!(
                                "GrowSegment appended {orig_fmt} section `{sec_name}` ({} bytes) at file_offset={:#x} vaddr={:#x}",
                                meta.payload_len, meta.file_offset, meta.vaddr
                            ),
                        ));
                        #[cfg(not(target_arch = "wasm32"))]
                        relocated_tail_ops.push(PatchOp {
                            offset: meta.file_offset,
                            bytes: tail,
                        });
                        grew_structured = true;
                        appended_bytes
                    }
                }
            }
        }
    };

    // `append_container_section_inner` already runs PE Authenticode strip + checksum and Mach-O
    // ad-hoc re-sign, so only run post-patch container fixups when we did not grow a container.
    if !grew_structured {
        match detect_format(&out) {
            BinaryFormat::Pe => {
                if let Some(w) = strip_pe_authenticode(&mut out)? {
                    warnings.push(w);
                }
                update_pe_checksum_in_memory(&mut out)?;
            }
            BinaryFormat::MachO => {
                let mut mw = resign_macho_adhoc_for_patches(&mut out, patches)?;
                warnings.append(&mut mw);
            }
            BinaryFormat::Elf | BinaryFormat::Raw | BinaryFormat::Unknown => {}
        }
    }
    Ok(AppliedPatchBytes {
        bytes: out,
        warnings,
        #[cfg(not(target_arch = "wasm32"))]
        relocated_tail_ops,
        #[cfg(not(target_arch = "wasm32"))]
        pre_fixup_in_place_spans,
    })
}

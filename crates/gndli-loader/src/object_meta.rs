// SPDX-License-Identifier: MIT OR Apache-2.0
//! PE32/PE32+ IAT import resolution and ELF metadata extraction (`.note.gnu.build-id`,
//! `.gnu_debuglink`, and `SHT_GNU_VERSYM`/`VERNEED`/`VERDEF`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use gndli_core::{
    Address, AddressSpaceId, Annotation, Endianness, ProgramTx, Provenance, ProvenanceKind,
    SymbolId, read_u32_le, read_u64_le,
};
use object::LittleEndian as LE;
use object::elf::{
    ELF_NOTE_GNU, NT_GNU_BUILD_ID, VER_FLG_BASE, VER_NDX_GLOBAL, VERSYM_HIDDEN, VERSYM_VERSION,
};
use object::pe::{IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_ORDINAL_FLAG32, IMAGE_ORDINAL_FLAG64};
use object::read::elf::{ElfFile, FileHeader as ElfFileHeader};
use object::read::pe::{ImageNtHeaders, ImageOptionalHeader as _, PeFile, SectionTable};
use object::{File, Object, ObjectSection, ObjectSymbol};

use crate::elf_extra::apply_delta;
use crate::error::LoaderError;
use crate::patch_fmt::read_u32_end;
use crate::recipe::{BinaryFormat, DiagnosticKind, ElfSymbolVersion, GnuDebugLink, LoadDiagnostic};

/// Annotation key storing the lowercase-hex ELF GNU Build-ID at the image base address.
pub const ELF_BUILD_ID_KEY: &str = "loader.build_id";

/// Annotation key storing the ELF `.gnu_debuglink` (`"<filename>:<crc32_hex>"`) at the image base.
pub const ELF_DEBUGLINK_KEY: &str = "loader.gnu_debuglink";

/// Annotation key prefix (`"symbol.version.<sym_id>"`) storing resolved ELF symbol versions.
pub const ELF_SYMVER_KEY_PREFIX: &str = "symbol.version.";

const MAX_META_DIAGNOSTICS: usize = 32;

const PE_IMPORT_DESC_SIZE: usize = 20;
const PE_HINT_SIZE: usize = 2;
const PE32_PTR_SIZE: usize = 4;
const PE64_PTR_SIZE: usize = 8;
const PE_ORDINAL_MASK: u64 = 0xffff;
const PE_HINT_NAME_RVA_MASK: u64 = 0x7fff_ffff;
const MAX_PE_IMPORT_DESCRIPTORS: usize = 4_096;
const MAX_PE_IMPORT_THUNKS_PER_DLL: usize = 65_536;
const MAX_PE_IMPORTS_TOTAL: usize = 200_000;
const MAX_PE_IMPORT_NAME_LEN: usize = 4_096;
const MAX_PE_IMPORT_STRING_BYTES: usize = 16 * 1024 * 1024;
const MAX_PE_IMPORT_SCAN_BYTES: usize = 32 * 1024 * 1024;

const MAX_BUILD_ID_BYTES: usize = 256;
const MAX_DEBUGLINK_NAME_LEN: usize = 4_096;
const MAX_ELF_VERSION_DEFS: usize = 4_096;
const MAX_ELF_VERSION_SYMS: usize = 200_000;
const MAX_ELF_VERSION_STR_LEN: usize = 1_024;
const MAX_ELF_SYM_NAME_LEN: usize = 4_096;
const MAX_ELF_VERSION_TOTAL_BYTES: usize = 16 * 1024 * 1024;
const MAX_ELF_VERSION_SCAN_BYTES: usize = 32 * 1024 * 1024;
const ELF_NOTE_HDR_LEN: usize = 12;
const ELF_NOTE_ALIGN: usize = 4;

fn push_warn(diagnostics: &mut Vec<LoadDiagnostic>, count: &mut usize, msg: impl Into<String>) {
    if *count < MAX_META_DIAGNOSTICS {
        diagnostics.push(LoadDiagnostic::warning(DiagnosticKind::General, None, msg));
        *count += 1;
    }
}

fn read_bounded_cstr_budget(
    data: &[u8],
    max_len: usize,
    scanned: &mut usize,
    max_scan: usize,
) -> Option<String> {
    let rem = max_scan.saturating_sub(*scanned);
    if rem == 0 {
        return None;
    }
    let limit = data.len().min(max_len.saturating_add(1)).min(rem);
    if let Some(nul) = data[..limit].iter().position(|&b| b == 0) {
        *scanned = scanned.saturating_add(nul + 1);
        Some(String::from_utf8_lossy(&data[..nul]).into_owned())
    } else {
        *scanned = scanned.saturating_add(limit);
        None
    }
}

#[derive(Clone, Copy)]
struct PeDataSpan {
    rva: u64,
    end_rva: u64,
    file_off: usize,
}

#[derive(Clone, Copy)]
struct PeVirtSpan {
    start: u64,
    end: u64,
}

/// `O(log S)` RVA lookup index over a PE [`SectionTable`] (avoids `O(N * S)` scans on crafted PEs
/// with thousands of sections and hundreds of thousands of imports or `.pdata` entries).
pub(crate) struct PeSectionIndex<'a> {
    bytes: &'a [u8],
    data_spans: Vec<PeDataSpan>,
    virt_spans: Vec<PeVirtSpan>,
}

impl<'a> PeSectionIndex<'a> {
    pub(crate) fn build(sections: &SectionTable<'_>, bytes: &'a [u8]) -> Self {
        let mut data_spans = Vec::with_capacity(sections.len());
        let mut virt_spans = Vec::with_capacity(sections.len());
        for sec in sections.iter() {
            let rva = u64::from(sec.virtual_address.get(LE));
            let (fo, fs) = sec.pe_file_range();
            if fs > 0
                && let Ok(fo_u) = usize::try_from(fo)
                && let Ok(fs_u) = usize::try_from(fs)
                && fo_u.checked_add(fs_u).is_some_and(|e| e <= bytes.len())
                && let Some(end_rva) = rva.checked_add(u64::from(fs))
            {
                data_spans.push(PeDataSpan {
                    rva,
                    end_rva,
                    file_off: fo_u,
                });
            }
            let vsize = u64::from(sec.virtual_size.get(LE));
            let rsize = u64::from(sec.size_of_raw_data.get(LE));
            let span = vsize.max(rsize);
            if span > 0
                && let Some(end) = rva.checked_add(span)
            {
                virt_spans.push(PeVirtSpan { start: rva, end });
            }
        }
        // Sort by ascending start, descending end, and drop dominated intervals so both `start`
        // and `end` are strictly increasing; the last span with `start <= rva` then maximizes
        // `end` in `O(log S)`.
        data_spans
            .sort_unstable_by(|a, b| a.rva.cmp(&b.rva).then_with(|| b.end_rva.cmp(&a.end_rva)));
        let mut max_d = 0u64;
        data_spans.retain(|s| {
            if s.end_rva > max_d {
                max_d = s.end_rva;
                true
            } else {
                false
            }
        });
        virt_spans.sort_unstable_by(|a, b| a.start.cmp(&b.start).then_with(|| b.end.cmp(&a.end)));
        let mut max_v = 0u64;
        virt_spans.retain(|s| {
            if s.end > max_v {
                max_v = s.end;
                true
            } else {
                false
            }
        });
        Self {
            bytes,
            data_spans,
            virt_spans,
        }
    }

    pub(crate) fn data_at(&self, rva: u32) -> Option<&'a [u8]> {
        let key = u64::from(rva);
        let idx = self.data_spans.partition_point(|s| s.rva <= key);
        let span = self.data_spans.get(idx.checked_sub(1)?)?;
        if key >= span.end_rva {
            return None;
        }
        let Ok(rel) = usize::try_from(key - span.rva) else {
            return None;
        };
        let Ok(rem) = usize::try_from(span.end_rva - key) else {
            return None;
        };
        let start = span.file_off.checked_add(rel)?;
        let end = start.checked_add(rem)?;
        self.bytes.get(start..end)
    }

    fn contains_virtual_range(&self, start: u64, end: u64) -> bool {
        let idx = self.virt_spans.partition_point(|s| s.start <= start);
        let Some(prev) = idx.checked_sub(1).and_then(|i| self.virt_spans.get(i)) else {
            return false;
        };
        end <= prev.end
    }
}

fn encode_lower_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for &byte in bytes {
        let _written = write!(out, "{byte:02x}");
    }
    out
}

// ---------------------------------------------------------------------------
// 1. PE32 / PE32+ import-table resolution with exact IAT slot VAs
// ---------------------------------------------------------------------------

/// Resolved PE import entry with its rebased IAT slot virtual address (`0` if absent/malformed).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ResolvedPeImport {
    pub iat_va: u64,
    pub slot_size: u64,
    pub full_name: String,
}

/// Collect PE32/PE32+ imports (both by-name and ordinal) along with their IAT slot VAs.
pub(crate) fn collect_pe_imports(
    file: &File<'_>,
    bytes: &[u8],
    rebase_delta: i128,
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> Vec<ResolvedPeImport> {
    match file {
        File::Pe32(pe) => collect_pe_imports_inner(pe, bytes, false, rebase_delta, diagnostics),
        File::Pe64(pe) => collect_pe_imports_inner(pe, bytes, true, rebase_delta, diagnostics),
        _ => Vec::new(),
    }
}

fn collect_pe_imports_inner<'data, Pe: ImageNtHeaders>(
    pe: &PeFile<'data, Pe, &'data [u8]>,
    bytes: &[u8],
    is_64: bool,
    rebase_delta: i128,
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> Vec<ResolvedPeImport> {
    let Some(dir) = pe.data_directory(IMAGE_DIRECTORY_ENTRY_IMPORT) else {
        return Vec::new();
    };
    let dir_rva = dir.virtual_address.get(LE);
    let dir_size = dir.size.get(LE);
    if dir_rva == 0 || dir_size == 0 {
        return Vec::new();
    }

    let mut warn_count = 0usize;
    let sections = pe.section_table();
    let Some(desc_raw) = sections.pe_data_at(bytes, dir_rva) else {
        push_warn(
            diagnostics,
            &mut warn_count,
            format!("PE import directory RVA {dir_rva:#x} is not mapped to file data"),
        );
        return Vec::new();
    };
    let dir_len = usize::try_from(dir_size).unwrap_or(usize::MAX);
    let desc_bytes = &desc_raw[..desc_raw.len().min(dir_len)];
    if desc_bytes.len() < PE_IMPORT_DESC_SIZE {
        push_warn(
            diagnostics,
            &mut warn_count,
            format!(
                "PE import directory truncated ({} bytes < {PE_IMPORT_DESC_SIZE})",
                desc_bytes.len()
            ),
        );
        return Vec::new();
    }

    let ptr_size = if is_64 { PE64_PTR_SIZE } else { PE32_PTR_SIZE };
    let ordinal_flag = if is_64 {
        IMAGE_ORDINAL_FLAG64
    } else {
        u64::from(IMAGE_ORDINAL_FLAG32)
    };
    let image_base = pe.relative_address_base();
    let size_of_image = u64::from(pe.nt_headers().optional_header().size_of_image());

    let sec_index = PeSectionIndex::build(&sections, bytes);
    let mut out = Vec::new();
    let mut seen: BTreeSet<ResolvedPeImport> = BTreeSet::new();
    let mut visited_thunks = 0usize;
    let mut total_string_bytes = 0usize;
    let mut scanned_name_bytes = 0usize;
    let max_descs = (desc_bytes.len() / PE_IMPORT_DESC_SIZE).min(MAX_PE_IMPORT_DESCRIPTORS);

    for desc_idx in 0..max_descs {
        if scanned_name_bytes >= MAX_PE_IMPORT_SCAN_BYTES {
            push_warn(
                diagnostics,
                &mut warn_count,
                format!(
                    "reached PE import string-scan budget ({MAX_PE_IMPORT_SCAN_BYTES} bytes); remaining skipped"
                ),
            );
            return out;
        }
        let base = desc_idx * PE_IMPORT_DESC_SIZE;
        let orig_first_thunk = read_u32_le(desc_bytes, base).unwrap_or(0);
        let time_date = read_u32_le(desc_bytes, base + 4).unwrap_or(0);
        let forwarder = read_u32_le(desc_bytes, base + 8).unwrap_or(0);
        let name_rva = read_u32_le(desc_bytes, base + 12).unwrap_or(0);
        let first_thunk = read_u32_le(desc_bytes, base + 16).unwrap_or(0);
        if orig_first_thunk == 0
            && time_date == 0
            && forwarder == 0
            && name_rva == 0
            && first_thunk == 0
        {
            break;
        }
        if name_rva == 0 && orig_first_thunk == 0 && first_thunk == 0 {
            break;
        }

        let lib = match sec_index.data_at(name_rva).and_then(|s| {
            read_bounded_cstr_budget(
                s,
                MAX_PE_IMPORT_NAME_LEN,
                &mut scanned_name_bytes,
                MAX_PE_IMPORT_SCAN_BYTES,
            )
        }) {
            Some(name) => name,
            None => {
                push_warn(
                    diagnostics,
                    &mut warn_count,
                    format!(
                        "PE import descriptor {desc_idx} has unreadable DLL name RVA {name_rva:#x}"
                    ),
                );
                continue;
            }
        };

        let lookup_rva = if orig_first_thunk != 0 {
            orig_first_thunk
        } else {
            first_thunk
        };
        if lookup_rva == 0 {
            continue;
        }
        let Some(thunk_data) = sec_index.data_at(lookup_rva) else {
            push_warn(
                diagnostics,
                &mut warn_count,
                format!("PE import `{lib}` lookup thunk RVA {lookup_rva:#x} is unmapped"),
            );
            continue;
        };

        for thunk_idx in 0..MAX_PE_IMPORT_THUNKS_PER_DLL {
            if visited_thunks >= MAX_PE_IMPORTS_TOTAL {
                push_warn(
                    diagnostics,
                    &mut warn_count,
                    format!("reached PE import limit ({MAX_PE_IMPORTS_TOTAL}); remaining skipped"),
                );
                return out;
            }
            if scanned_name_bytes >= MAX_PE_IMPORT_SCAN_BYTES {
                push_warn(
                    diagnostics,
                    &mut warn_count,
                    format!(
                        "reached PE import string-scan budget ({MAX_PE_IMPORT_SCAN_BYTES} bytes); remaining skipped"
                    ),
                );
                return out;
            }
            visited_thunks += 1;
            let Some(off) = thunk_idx.checked_mul(ptr_size) else {
                break;
            };
            let thunk_val = if is_64 {
                read_u64_le(thunk_data, off)
            } else {
                read_u32_le(thunk_data, off).map(u64::from)
            };
            let Some(thunk_val) = thunk_val else {
                push_warn(
                    diagnostics,
                    &mut warn_count,
                    format!("PE import `{lib}` thunk table truncated at index {thunk_idx}"),
                );
                break;
            };
            if thunk_val == 0 {
                break;
            }

            let sym_name = if (thunk_val & ordinal_flag) != 0 {
                let ord = (thunk_val & PE_ORDINAL_MASK) as u16;
                format!("#{ord}")
            } else {
                if (thunk_val & !PE_HINT_NAME_RVA_MASK) != 0 {
                    push_warn(
                        diagnostics,
                        &mut warn_count,
                        format!("PE import `{lib}` thunk {thunk_idx} has invalid hint/name RVA"),
                    );
                    continue;
                }
                let hint_rva = thunk_val as u32;
                let Some(name) = sec_index
                    .data_at(hint_rva)
                    .and_then(|s| s.get(PE_HINT_SIZE..))
                    .and_then(|s| {
                        read_bounded_cstr_budget(
                            s,
                            MAX_PE_IMPORT_NAME_LEN,
                            &mut scanned_name_bytes,
                            MAX_PE_IMPORT_SCAN_BYTES,
                        )
                    })
                else {
                    push_warn(
                        diagnostics,
                        &mut warn_count,
                        format!(
                            "PE import `{lib}` thunk {thunk_idx} has unreadable hint/name RVA {hint_rva:#x}"
                        ),
                    );
                    continue;
                };
                if name.is_empty() {
                    continue;
                }
                name
            };

            let iat_va = resolve_pe_iat_slot_va(
                &sec_index,
                PeIatQuery {
                    image_base,
                    size_of_image,
                    first_thunk,
                    thunk_idx,
                    ptr_size: ptr_size as u64,
                    is_64,
                    rebase_delta,
                },
            )
            .unwrap_or(0);
            let full_name = if lib.is_empty() {
                sym_name
            } else {
                format!("{lib}!{sym_name}")
            };
            let entry = ResolvedPeImport {
                iat_va,
                slot_size: if iat_va != 0 { ptr_size as u64 } else { 0 },
                full_name,
            };
            if !seen.contains(&entry) {
                let next_bytes = total_string_bytes.saturating_add(entry.full_name.len());
                if next_bytes > MAX_PE_IMPORT_STRING_BYTES {
                    push_warn(
                        diagnostics,
                        &mut warn_count,
                        format!(
                            "reached PE import string budget ({MAX_PE_IMPORT_STRING_BYTES} bytes); remaining skipped"
                        ),
                    );
                    return out;
                }
                total_string_bytes = next_bytes;
                seen.insert(entry.clone());
                out.push(entry);
            }
        }
    }

    out
}

struct PeIatQuery {
    image_base: u64,
    size_of_image: u64,
    first_thunk: u32,
    thunk_idx: usize,
    ptr_size: u64,
    is_64: bool,
    rebase_delta: i128,
}

fn resolve_pe_iat_slot_va(sections: &PeSectionIndex<'_>, q: PeIatQuery) -> Option<u64> {
    if q.first_thunk == 0 {
        return None;
    }
    let delta = (q.thunk_idx as u64).checked_mul(q.ptr_size)?;
    let slot_rva = u64::from(q.first_thunk).checked_add(delta)?;
    let slot_rva_end = slot_rva.checked_add(q.ptr_size)?;
    if slot_rva_end > u64::from(u32::MAX) {
        return None;
    }
    if q.size_of_image > 0 && slot_rva_end > q.size_of_image {
        return None;
    }
    if !sections.contains_virtual_range(slot_rva, slot_rva_end) {
        return None;
    }
    let raw_va = q.image_base.checked_add(slot_rva)?;
    let raw_va_end = raw_va.checked_add(q.ptr_size)?;
    if !q.is_64 && raw_va_end > (1u64 << 32) {
        return None;
    }
    let rebased = apply_delta(raw_va, q.rebase_delta)?;
    let _rebased_end = rebased.checked_add(q.ptr_size)?;
    Some(rebased)
}

// ---------------------------------------------------------------------------
// 2. ELF Build-ID, `.gnu_debuglink`, and `VERSYM` / `VERNEED` / `VERDEF`
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub(crate) struct ElfMetadata {
    pub build_id: Option<Vec<u8>>,
    pub gnu_debuglink: Option<GnuDebugLink>,
    pub symbol_versions: Vec<ElfSymbolVersion>,
}

fn align_up_usize(val: usize, align: usize) -> Option<usize> {
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

fn parse_build_id_note_section(data: &[u8], endian: Endianness) -> Result<Option<Vec<u8>>, String> {
    let mut pos = 0usize;
    while pos < data.len() {
        if pos
            .checked_add(ELF_NOTE_HDR_LEN)
            .is_none_or(|e| e > data.len())
        {
            return Err("truncated ELF note header".to_string());
        }
        let namesz = usize::try_from(read_u32_end(data, pos, endian).unwrap_or(0))
            .map_err(|_err| "ELF note namesz overflow".to_string())?;
        let descsz = usize::try_from(read_u32_end(data, pos + 4, endian).unwrap_or(0))
            .map_err(|_err| "ELF note descsz overflow".to_string())?;
        let n_type = read_u32_end(data, pos + 8, endian).unwrap_or(0);
        let name_start = pos + ELF_NOTE_HDR_LEN;
        let name_end = name_start
            .checked_add(namesz)
            .ok_or_else(|| "ELF note name overflow".to_string())?;
        let desc_start = align_up_usize(name_end, ELF_NOTE_ALIGN)
            .ok_or_else(|| "ELF note name alignment overflow".to_string())?;
        let desc_end = desc_start
            .checked_add(descsz)
            .ok_or_else(|| "ELF note desc overflow".to_string())?;
        let next_pos = align_up_usize(desc_end, ELF_NOTE_ALIGN)
            .ok_or_else(|| "ELF note desc alignment overflow".to_string())?;
        if desc_end > data.len() {
            return Err("ELF note payload extends past section".to_string());
        }
        let raw_name = &data[name_start..name_end];
        let trimmed = raw_name.strip_suffix(&[0]).unwrap_or(raw_name);
        if trimmed == ELF_NOTE_GNU && n_type == NT_GNU_BUILD_ID {
            if descsz == 0 {
                return Ok(None);
            }
            if descsz > MAX_BUILD_ID_BYTES {
                return Err(format!(
                    "ELF build-id length {descsz} exceeds limit {MAX_BUILD_ID_BYTES}"
                ));
            }
            return Ok(Some(data[desc_start..desc_end].to_vec()));
        }
        pos = next_pos.min(data.len());
        if next_pos > data.len() {
            break;
        }
    }
    Ok(None)
}

fn extract_build_id_from_file(
    file: &File<'_>,
    endian: Endianness,
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> Option<Vec<u8>> {
    if let Some(sec) = file.section_by_name(".note.gnu.build-id") {
        match sec.data() {
            Ok(data) => match parse_build_id_note_section(data, endian) {
                Ok(Some(id)) => return Some(id),
                Ok(None) => {}
                Err(reason) => {
                    diagnostics.push(LoadDiagnostic::warning(
                        DiagnosticKind::General,
                        None,
                        format!("malformed .note.gnu.build-id skipped: {reason}"),
                    ));
                    return None;
                }
            },
            Err(err) => {
                diagnostics.push(LoadDiagnostic::warning(
                    DiagnosticKind::General,
                    None,
                    format!("failed to read .note.gnu.build-id: {err}"),
                ));
                return None;
            }
        }
    }
    match file.build_id() {
        Ok(Some(desc)) if !desc.is_empty() && desc.len() <= MAX_BUILD_ID_BYTES => {
            Some(desc.to_vec())
        }
        Ok(Some(desc)) if desc.len() > MAX_BUILD_ID_BYTES => {
            diagnostics.push(LoadDiagnostic::warning(
                DiagnosticKind::General,
                None,
                format!(
                    "ELF build-id length {} exceeds limit {MAX_BUILD_ID_BYTES}; skipped",
                    desc.len()
                ),
            ));
            None
        }
        Ok(_) => None,
        Err(err) => {
            diagnostics.push(LoadDiagnostic::warning(
                DiagnosticKind::General,
                None,
                format!("malformed ELF build-id note skipped: {err}"),
            ));
            None
        }
    }
}

fn extract_debuglink_from_file(
    file: &File<'_>,
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> Option<GnuDebugLink> {
    match file.gnu_debuglink() {
        Ok(Some((raw_name, crc32))) => {
            if raw_name.is_empty() || raw_name.len() > MAX_DEBUGLINK_NAME_LEN {
                diagnostics.push(LoadDiagnostic::warning(
                    DiagnosticKind::General,
                    None,
                    format!(
                        "ELF .gnu_debuglink filename length {} out of range 1..={MAX_DEBUGLINK_NAME_LEN}; skipped",
                        raw_name.len()
                    ),
                ));
                return None;
            }
            Some(GnuDebugLink {
                filename: String::from_utf8_lossy(raw_name).into_owned(),
                crc32,
            })
        }
        Ok(None) => None,
        Err(err) => {
            diagnostics.push(LoadDiagnostic::warning(
                DiagnosticKind::General,
                None,
                format!("malformed ELF .gnu_debuglink skipped: {err}"),
            ));
            None
        }
    }
}

struct VersionMeta {
    name: String,
    file: Option<String>,
}

fn extract_symbol_versions_elf<'data, Elf: ElfFileHeader>(
    elf: &ElfFile<'data, Elf, &'data [u8]>,
    file: &File<'data>,
) -> Result<Vec<ElfSymbolVersion>, String> {
    let endian = elf.endian();
    let data = elf.data();
    let sections = elf.elf_section_table();
    let Some((versyms, _link)) = sections
        .gnu_versym(endian, data)
        .map_err(|err| format!("invalid SHT_GNU_VERSYM: {err}"))?
    else {
        return Ok(Vec::new());
    };

    let mut ver_map: BTreeMap<u16, VersionMeta> = BTreeMap::new();
    let mut visited = 0usize;

    if let Some((mut verdefs, str_idx)) = sections
        .gnu_verdef(endian, data)
        .map_err(|err| format!("invalid SHT_GNU_VERDEF: {err}"))?
    {
        let strings = sections
            .strings(endian, data, str_idx)
            .map_err(|err| format!("invalid SHT_GNU_VERDEF string table: {err}"))?;
        while visited < MAX_ELF_VERSION_DEFS {
            let Some((verdef, mut verdauxs)) = verdefs
                .next()
                .map_err(|err| format!("malformed VERDEF entry: {err}"))?
            else {
                break;
            };
            visited += 1;
            if (verdef.vd_flags.get(endian) & VER_FLG_BASE) != 0 {
                continue;
            }
            let ndx = verdef.vd_ndx.get(endian) & VERSYM_VERSION;
            if ndx <= VER_NDX_GLOBAL {
                continue;
            }
            if let Some(aux) = verdauxs
                .next()
                .map_err(|err| format!("malformed VERDAUX entry: {err}"))?
            {
                let raw = aux
                    .name(endian, strings)
                    .map_err(|err| format!("invalid VERDAUX name: {err}"))?;
                if !raw.is_empty() && raw.len() <= MAX_ELF_VERSION_STR_LEN {
                    ver_map.insert(
                        ndx,
                        VersionMeta {
                            name: String::from_utf8_lossy(raw).into_owned(),
                            file: None,
                        },
                    );
                }
            }
        }
    }

    if let Some((mut verneeds, str_idx)) = sections
        .gnu_verneed(endian, data)
        .map_err(|err| format!("invalid SHT_GNU_VERNEED: {err}"))?
    {
        let strings = sections
            .strings(endian, data, str_idx)
            .map_err(|err| format!("invalid SHT_GNU_VERNEED string table: {err}"))?;
        'outer: while visited < MAX_ELF_VERSION_DEFS {
            let Some((verneed, mut vernauxs)) = verneeds
                .next()
                .map_err(|err| format!("malformed VERNEED entry: {err}"))?
            else {
                break;
            };
            visited += 1;
            let raw_file = verneed
                .file(endian, strings)
                .map_err(|err| format!("invalid VERNEED file: {err}"))?;
            let lib_name = (!raw_file.is_empty() && raw_file.len() <= MAX_ELF_VERSION_STR_LEN)
                .then(|| String::from_utf8_lossy(raw_file).into_owned());
            while let Some(aux) = vernauxs
                .next()
                .map_err(|err| format!("malformed VERNAUX entry: {err}"))?
            {
                if visited >= MAX_ELF_VERSION_DEFS {
                    break 'outer;
                }
                visited += 1;
                let ndx = aux.vna_other.get(endian) & VERSYM_VERSION;
                if ndx > VER_NDX_GLOBAL {
                    let raw_name = aux
                        .name(endian, strings)
                        .map_err(|err| format!("invalid VERNAUX name: {err}"))?;
                    if !raw_name.is_empty() && raw_name.len() <= MAX_ELF_VERSION_STR_LEN {
                        ver_map.insert(
                            ndx,
                            VersionMeta {
                                name: String::from_utf8_lossy(raw_name).into_owned(),
                                file: lib_name.clone(),
                            },
                        );
                    }
                }
                if aux.vna_next.get(endian) == 0 {
                    break;
                }
            }
        }
    }

    if ver_map.is_empty() {
        return Ok(Vec::new());
    }

    let mut out = Vec::new();
    let mut total_bytes = 0usize;
    let mut scanned_bytes = 0usize;
    for sym in file.dynamic_symbols().take(MAX_ELF_VERSION_SYMS) {
        if scanned_bytes >= MAX_ELF_VERSION_SCAN_BYTES {
            break;
        }
        let idx = sym.index().0;
        let Some(vs) = versyms.get(idx) else {
            continue;
        };
        let raw_v = vs.0.get(endian);
        let ndx = raw_v & VERSYM_VERSION;
        if ndx <= VER_NDX_GLOBAL {
            continue;
        }
        let Some(meta) = ver_map.get(&ndx) else {
            continue;
        };
        let Ok(sym_name) = sym.name() else {
            continue;
        };
        scanned_bytes = scanned_bytes.saturating_add(sym_name.len().saturating_add(1));
        if sym_name.is_empty() || sym_name.len() > MAX_ELF_SYM_NAME_LEN {
            continue;
        }
        let entry_bytes = sym_name
            .len()
            .saturating_add(meta.name.len())
            .saturating_add(meta.file.as_ref().map_or(0, String::len));
        let next_total = total_bytes.saturating_add(entry_bytes);
        if next_total > MAX_ELF_VERSION_TOTAL_BYTES {
            break;
        }
        total_bytes = next_total;
        let hidden = (raw_v & VERSYM_HIDDEN) != 0;
        out.push(ElfSymbolVersion {
            sym_index: idx,
            symbol: sym_name.to_string(),
            version: meta.name.clone(),
            file: meta.file.clone(),
            hidden,
            is_default: !hidden && !sym.is_undefined(),
        });
    }
    Ok(out)
}

pub(crate) fn extract_elf_metadata_from_file(
    file: &File<'_>,
    endian: Endianness,
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> ElfMetadata {
    let build_id = extract_build_id_from_file(file, endian, diagnostics);
    let gnu_debuglink = extract_debuglink_from_file(file, diagnostics);
    let ver_res = match file {
        File::Elf32(elf) => extract_symbol_versions_elf(elf, file),
        File::Elf64(elf) => extract_symbol_versions_elf(elf, file),
        _ => Ok(Vec::new()),
    };
    let symbol_versions = match ver_res {
        Ok(list) => list,
        Err(reason) => {
            diagnostics.push(LoadDiagnostic::warning(
                DiagnosticKind::General,
                None,
                format!("ELF symbol version metadata skipped: {reason}"),
            ));
            Vec::new()
        }
    };
    ElfMetadata {
        build_id,
        gnu_debuglink,
        symbol_versions,
    }
}

pub(crate) fn record_elf_metadata_annotations(
    meta: &ElfMetadata,
    space: AddressSpaceId,
    base_addr: u64,
    dyn_map: &BTreeMap<usize, SymbolId>,
    tx: &mut ProgramTx<'_>,
) -> Result<(), LoaderError> {
    let prov = Provenance::certain(ProvenanceKind::Loader, "elf.metadata");
    let anchor = Address::new(space, base_addr);
    if let Some(ref id) = meta.build_id {
        tx.put_annotation(Annotation {
            addr: anchor,
            key: ELF_BUILD_ID_KEY.to_string(),
            text: encode_lower_hex(id),
            provenance: prov.clone(),
        })?;
    }
    if let Some(ref link) = meta.gnu_debuglink {
        tx.put_annotation(Annotation {
            addr: anchor,
            key: ELF_DEBUGLINK_KEY.to_string(),
            text: format!("{}:{:08x}", link.filename, link.crc32),
            provenance: prov.clone(),
        })?;
    }
    for sv in &meta.symbol_versions {
        let Some(&sym_id) = dyn_map.get(&sv.sym_index) else {
            continue;
        };
        let Some(sym_addr) = tx.snapshot().symbols.get(&sym_id).map(|s| s.addr) else {
            continue;
        };
        tx.put_annotation(Annotation {
            addr: sym_addr,
            key: format!("{ELF_SYMVER_KEY_PREFIX}{}", sym_id.0),
            text: sv.display_name(),
            provenance: prov.clone(),
        })?;
    }
    Ok(())
}

fn require_elf_file(file: &File<'_>) -> Result<(), LoaderError> {
    if matches!(file, File::Elf32(_) | File::Elf64(_)) {
        Ok(())
    } else {
        Err(LoaderError::UnsupportedFormat {
            format: BinaryFormat::Elf,
            reason: "expected an ELF32 or ELF64 image".to_string(),
        })
    }
}

/// Extract the GNU Build-ID (`.note.gnu.build-id` or `PT_NOTE` `NT_GNU_BUILD_ID`) from an ELF
/// image, returning `Ok(None)` when absent.
pub fn extract_elf_build_id(bytes: &[u8]) -> Result<Option<Vec<u8>>, LoaderError> {
    let file = File::parse(bytes).map_err(|err| LoaderError::Parse {
        format: BinaryFormat::Elf,
        reason: err.to_string(),
    })?;
    require_elf_file(&file)?;
    let endian = if file.is_little_endian() {
        Endianness::Little
    } else {
        Endianness::Big
    };
    let mut diags = Vec::new();
    let id = extract_build_id_from_file(&file, endian, &mut diags);
    if id.is_none()
        && let Some(first) = diags.into_iter().next()
    {
        return Err(LoaderError::Parse {
            format: BinaryFormat::Elf,
            reason: first.message,
        });
    }
    Ok(id)
}

/// Extract the `.gnu_debuglink` filename and CRC32 from an ELF image, returning `Ok(None)` when
/// absent.
///
/// The returned `filename` is untrusted container metadata; callers must validate it as a plain
/// basename before resolving it on a filesystem.
pub fn extract_elf_gnu_debuglink(bytes: &[u8]) -> Result<Option<GnuDebugLink>, LoaderError> {
    let file = File::parse(bytes).map_err(|err| LoaderError::Parse {
        format: BinaryFormat::Elf,
        reason: err.to_string(),
    })?;
    require_elf_file(&file)?;
    let mut diags = Vec::new();
    let link = extract_debuglink_from_file(&file, &mut diags);
    if link.is_none()
        && let Some(first) = diags.into_iter().next()
    {
        return Err(LoaderError::Parse {
            format: BinaryFormat::Elf,
            reason: first.message,
        });
    }
    Ok(link)
}

/// Extract resolved ELF dynamic symbol versions (`SHT_GNU_VERSYM` + `VERNEED`/`VERDEF`).
pub fn extract_elf_symbol_versions(bytes: &[u8]) -> Result<Vec<ElfSymbolVersion>, LoaderError> {
    let file = File::parse(bytes).map_err(|err| LoaderError::Parse {
        format: BinaryFormat::Elf,
        reason: err.to_string(),
    })?;
    let res = match &file {
        File::Elf32(elf) => extract_symbol_versions_elf(elf, &file),
        File::Elf64(elf) => extract_symbol_versions_elf(elf, &file),
        _ => {
            return Err(LoaderError::UnsupportedFormat {
                format: BinaryFormat::Elf,
                reason: "expected an ELF32 or ELF64 image".to_string(),
            });
        }
    };
    res.map_err(|reason| LoaderError::Parse {
        format: BinaryFormat::Elf,
        reason,
    })
}

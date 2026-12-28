// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room Mach-O extensions for `MH_FILESET` (`LC_FILESET_ENTRY`) enumeration/seeding and
//! `LC_DYLD_CHAINED_FIXUPS` pointer rebase/bind header parsing.
//!
//! Strictly bounds-checked with zero `unsafe`, bounded iteration/allocation caps, and zero panics
//! on crafted inputs.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    AddrRange, Address, AddressSpaceId, Annotation, Endianness, Perms, ProgramTx, Provenance,
    ProvenanceKind, Segment, SymbolKind,
};
use serde::{Deserialize, Serialize};

use crate::elf_extra::apply_delta;
use crate::error::LoaderError;
use crate::fw_containers::{MAX_FW_CONTAINER_BYTES, fw_err, read_cstr_lossy};
use crate::recipe::{DiagnosticKind, LoadDiagnostic};

/// Mach-O `filetype` value for a fileset collection (`MH_FILESET`).
pub const MH_FILESET: u32 = 0x0000_000c;

/// Mach-O load command ID for `LC_DYLD_CHAINED_FIXUPS` (`LC_REQ_DYLD | 0x34`).
pub const LC_DYLD_CHAINED_FIXUPS: u32 = 0x8000_0034;

/// Mach-O load command ID for `LC_FILESET_ENTRY` (`LC_REQ_DYLD | 0x35`).
pub const LC_FILESET_ENTRY: u32 = 0x8000_0035;

/// `dyld_chained_starts_in_segment` sentinel indicating a page contains no fixups.
pub const DYLD_CHAINED_PTR_START_NONE: u16 = 0xffff;

/// `dyld_chained_starts_in_segment` flag indicating multiple starts for one page.
pub const DYLD_CHAINED_PTR_START_MULTI: u16 = 0x8000;

/// Chained import format: 4-byte `dyld_chained_import`.
pub const DYLD_CHAINED_IMPORT: u32 = 1;

/// Chained import format: 8-byte `dyld_chained_import_addend`.
pub const DYLD_CHAINED_IMPORT_ADDEND: u32 = 2;

/// Chained import format: 16-byte `dyld_chained_import_addend64`.
pub const DYLD_CHAINED_IMPORT_ADDEND64: u32 = 3;

const LC_SEGMENT: u32 = 0x0000_0001;
const LC_SEGMENT_64: u32 = 0x0000_0019;
const VM_PROT_READ: u32 = 1;
const VM_PROT_WRITE: u32 = 2;
const VM_PROT_EXECUTE: u32 = 4;

const MAX_MACHO_LOAD_CMDS: usize = 65_536;
const MAX_FILESET_ENTRIES: usize = 16_384;
const MAX_FILESET_SUB_SEGMENTS: usize = 64;
const MAX_TOTAL_SUB_LOAD_CMDS: usize = 262_144;
const MAX_TOTAL_SEEDED_SUB_SEGMENTS: usize = 4_096;
const MAX_CHAINED_SEGMENTS: usize = 1024;
const MAX_CHAINED_IMPORTS: usize = 131_072;
const MAX_CHAINED_SYMBOL_LEN: usize = 4096;
const MAX_CHAINED_SYMBOL_BYTES: usize = 16 * 1024 * 1024;
const MAX_FILESET_DIAGNOSTICS: usize = 64;

/// Single `LC_FILESET_ENTRY` record inside an `MH_FILESET` Mach-O container.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FilesetEntry {
    /// Identifier string (e.g., bundle/component identifier).
    pub entry_id: String,
    /// Declared virtual address of the sub-image's Mach-O header.
    pub vmaddr: u64,
    /// File offset of the sub-image's Mach-O header inside the container.
    pub fileoff: u64,
    /// Reserved field from the load command.
    pub reserved: u32,
    /// `true` if `fileoff` points to a validated thin Mach-O header inside the container.
    pub has_macho_header: bool,
    /// Number of `LC_SEGMENT`/`LC_SEGMENT_64` commands found in the sub-image header.
    pub segment_count: usize,
}

/// Parsed `MH_FILESET` Mach-O container metadata and entry list.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FilesetImage {
    /// Mach-O `filetype` (`MH_FILESET = 0xc`).
    pub filetype: u32,
    /// Raw Mach-O `cputype`.
    pub cputype: u32,
    /// Raw Mach-O `cpusubtype`.
    pub cpusubtype: u32,
    /// Header byte order.
    pub endian: Endianness,
    /// `true` for 64-bit Mach-O (`MH_MAGIC_64` / `MH_CIGAM_64`).
    pub is_64: bool,
    /// Enumerated `LC_FILESET_ENTRY` entries in load-command order.
    pub entries: Vec<FilesetEntry>,
}

/// Context passed when seeding `MH_FILESET` entries into a [`ProgramTx`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FilesetSeedCtx {
    /// Target address space.
    pub space: AddressSpaceId,
    /// Rebase offset delta (`requested_base - default_base`).
    pub rebase_delta: i128,
    /// Whether `.bss` tails are marked `zero_fill = true`.
    pub zero_fill_bss: bool,
}

/// Counters returned after seeding `MH_FILESET` entries into a [`ProgramTx`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FilesetSeedStats {
    /// Number of `LC_FILESET_ENTRY` records processed.
    pub entries_seeded: usize,
    /// Number of non-overlapping sub-image segments newly mapped.
    pub segments_added: usize,
    /// Number of entry symbols inserted.
    pub symbols_added: usize,
}

/// Parsed 28-byte `dyld_chained_fixups_header`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChainedFixupsHeader {
    /// Fixups format version (currently `0`).
    pub fixups_version: u32,
    /// Offset from the fixups blob start to `dyld_chained_starts_in_image`.
    pub starts_offset: u32,
    /// Offset from the fixups blob start to the imports table.
    pub imports_offset: u32,
    /// Offset from the fixups blob start to the symbol string pool.
    pub symbols_offset: u32,
    /// Number of entries in the imports table.
    pub imports_count: u32,
    /// Import entry format (`1`, `2`, or `3`).
    pub imports_format: u32,
    /// Symbol pool encoding (`0` = uncompressed, `1` = zlib-compressed).
    pub symbols_format: u32,
}

/// Validated per-segment summary parsed from `dyld_chained_starts_in_segment`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChainedSegmentStarts {
    /// Index of the segment in `dyld_chained_starts_in_image`.
    pub segment_index: u32,
    /// Declared byte size of the `dyld_chained_starts_in_segment` structure.
    pub size: u32,
    /// Fixup page size in bytes (power of two, typically `4096` or `16384`).
    pub page_size: u16,
    /// Pointer encoding format (`DYLD_CHAINED_PTR_*`).
    pub pointer_format: u16,
    /// Byte offset of the segment relative to the Mach-O image start.
    pub segment_offset: u64,
    /// Maximum valid pointer value (32-bit formats).
    pub max_valid_pointer: u32,
    /// Total number of pages in `page_start`.
    pub page_count: u16,
    /// Number of pages whose entry is not [`DYLD_CHAINED_PTR_START_NONE`].
    pub active_page_count: u16,
    /// Number of pages flagged with [`DYLD_CHAINED_PTR_START_MULTI`].
    pub multi_start_page_count: u16,
}

/// Single parsed entry from the `LC_DYLD_CHAINED_FIXUPS` imports table.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChainedImport {
    /// Signed library ordinal (negative values denote special dynamic-linker ordinals).
    pub lib_ordinal: i16,
    /// Whether the import is weak.
    pub weak_import: bool,
    /// Offset of the NUL-terminated symbol name inside the symbol pool.
    pub name_offset: u32,
    /// Signed/raw addend (`0` for `DYLD_CHAINED_IMPORT`).
    pub addend: i64,
    /// Resolved symbol name when `symbols_format == 0` (`None` when compressed or truncated).
    pub name: Option<String>,
}

/// Parsed `LC_DYLD_CHAINED_FIXUPS` header, segment starts, and imports metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChainedFixupsInfo {
    /// File offset of the fixups payload from `linkedit_data_command.dataoff`.
    pub dataoff: u32,
    /// Byte length of the fixups payload from `linkedit_data_command.datasize`.
    pub datasize: u32,
    /// Parsed 28-byte header.
    pub header: ChainedFixupsHeader,
    /// Total segments declared in `dyld_chained_starts_in_image` (`0` if `starts_offset == 0`).
    pub total_segments: u32,
    /// Segments that have a non-zero `seg_info_offset` descriptor.
    pub segments: Vec<ChainedSegmentStarts>,
    /// Parsed imports table entries.
    pub imports: Vec<ChainedImport>,
}

#[derive(Clone, Copy)]
struct MachoHeaderInfo {
    cputype: u32,
    cpusubtype: u32,
    filetype: u32,
    ncmds: usize,
    sizeofcmds: usize,
    hdr_len: usize,
    is_64: bool,
    endian: Endianness,
}

#[derive(Clone, Copy)]
struct SubHeaderScan {
    has_macho_header: bool,
    segment_count: usize,
}

struct FilesetSeedState {
    cmd_budget: usize,
    copied_bytes: usize,
    max_copied_bytes: usize,
    seeded_segments: usize,
    budget_exhausted: bool,
    visited_fileoffs: BTreeSet<u64>,
    mapped_spans: BTreeMap<u64, u64>,
}

impl FilesetSeedState {
    fn overlaps(&self, start: u64, end: u64) -> bool {
        if let Some((&_ps, &pe)) = self.mapped_spans.range(..=start).next_back()
            && start < pe
        {
            return true;
        }
        if let Some((&ns, &_ne)) = self.mapped_spans.range(start..).next()
            && end > ns
        {
            return true;
        }
        false
    }
}

/// Fast check whether `bytes` begins with a thin Mach-O header whose `filetype == MH_FILESET`.
#[must_use]
pub fn looks_like_macho_fileset(bytes: &[u8]) -> bool {
    let Ok(Some(hdr)) = parse_thin_macho_header(bytes, 0) else {
        return false;
    };
    hdr.filetype == MH_FILESET
}

/// Parse an `MH_FILESET` Mach-O container and enumerate all `LC_FILESET_ENTRY` commands.
///
/// Returns `Ok(None)` when `bytes` is a fat/universal Mach-O or a valid thin Mach-O whose
/// `filetype` is not [`MH_FILESET`].
pub fn parse_macho_fileset(bytes: &[u8]) -> Result<Option<FilesetImage>, LoaderError> {
    let Some(hdr) = parse_thin_macho_header(bytes, 0)? else {
        return Ok(None);
    };
    if hdr.filetype != MH_FILESET {
        return Ok(None);
    }
    let cmds_end =
        hdr.hdr_len
            .checked_add(hdr.sizeofcmds)
            .ok_or_else(|| LoaderError::AddressOverflow {
                context: "computing Mach-O load-command table end".to_string(),
            })?;
    let mut pos = hdr.hdr_len;
    let mut entries = Vec::new();
    let mut sub_cache: BTreeMap<u64, SubHeaderScan> = BTreeMap::new();
    let mut cmd_budget = MAX_TOTAL_SUB_LOAD_CMDS;

    for idx in 0..hdr.ncmds {
        if pos + 8 > cmds_end {
            return Err(fw_err(format!(
                "Mach-O load command {idx} truncated inside MH_FILESET"
            )));
        }
        let cmd = read_u32_e(bytes, pos, hdr.endian)?;
        let cmdsize = read_u32_e(bytes, pos + 4, hdr.endian)? as usize;
        if cmdsize < 8 || !cmdsize.is_multiple_of(4) {
            return Err(fw_err(format!(
                "Mach-O load command {idx} has invalid cmdsize {cmdsize}"
            )));
        }
        let next = pos
            .checked_add(cmdsize)
            .ok_or_else(|| LoaderError::AddressOverflow {
                context: format!("advancing past Mach-O load command {idx}"),
            })?;
        if next > cmds_end {
            return Err(fw_err(format!(
                "Mach-O load command {idx} extends past sizeofcmds"
            )));
        }
        if cmd == LC_FILESET_ENTRY {
            if entries.len() >= MAX_FILESET_ENTRIES {
                return Err(fw_err(format!(
                    "MH_FILESET entry count exceeds limit {MAX_FILESET_ENTRIES}"
                )));
            }
            if cmdsize < 32 {
                return Err(fw_err(format!(
                    "LC_FILESET_ENTRY {idx} cmdsize {cmdsize} smaller than 32"
                )));
            }
            let vmaddr = read_u64_e(bytes, pos + 8, hdr.endian)?;
            let fileoff = read_u64_e(bytes, pos + 16, hdr.endian)?;
            let name_off = read_u32_e(bytes, pos + 24, hdr.endian)? as usize;
            let reserved = read_u32_e(bytes, pos + 28, hdr.endian)?;
            if name_off < 32 || name_off >= cmdsize {
                return Err(fw_err(format!(
                    "LC_FILESET_ENTRY {idx} entry_id offset {name_off} outside 32..{cmdsize}"
                )));
            }
            let entry_id = read_cstr_lossy(&bytes[pos + name_off..next]);
            if fileoff > bytes.len() as u64 {
                return Err(fw_err(format!(
                    "LC_FILESET_ENTRY `{entry_id}` fileoff {fileoff:#x} exceeds input length {:#x}",
                    bytes.len()
                )));
            }
            let scan = if let Some(&cached) = sub_cache.get(&fileoff) {
                cached
            } else {
                let computed = match usize::try_from(fileoff) {
                    Ok(off) => match parse_thin_macho_header(bytes, off) {
                        Ok(Some(sub_hdr)) if sub_hdr.filetype != MH_FILESET => SubHeaderScan {
                            has_macho_header: true,
                            segment_count: count_sub_segments(
                                bytes,
                                off,
                                sub_hdr,
                                &mut cmd_budget,
                            )?,
                        },
                        Ok(Some(_nested)) => SubHeaderScan {
                            has_macho_header: false,
                            segment_count: 0,
                        },
                        Ok(None) => SubHeaderScan {
                            has_macho_header: false,
                            segment_count: 0,
                        },
                        Err(_err) => SubHeaderScan {
                            has_macho_header: false,
                            segment_count: 0,
                        },
                    },
                    Err(_err) => SubHeaderScan {
                        has_macho_header: false,
                        segment_count: 0,
                    },
                };
                let _prev = sub_cache.insert(fileoff, computed);
                computed
            };
            entries.push(FilesetEntry {
                entry_id,
                vmaddr,
                fileoff,
                reserved,
                has_macho_header: scan.has_macho_header,
                segment_count: scan.segment_count,
            });
        }
        pos = next;
    }

    Ok(Some(FilesetImage {
        filetype: hdr.filetype,
        cputype: hdr.cputype,
        cpusubtype: hdr.cpusubtype,
        endian: hdr.endian,
        is_64: hdr.is_64,
        entries,
    }))
}

/// Seed `MH_FILESET` entry symbols and non-overlapping sub-image segments into `tx`.
pub fn seed_macho_fileset_into(
    tx: &mut ProgramTx<'_>,
    bytes: &[u8],
    ctx: FilesetSeedCtx,
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> Result<FilesetSeedStats, LoaderError> {
    let Some(fileset) = parse_macho_fileset(bytes)? else {
        return Ok(FilesetSeedStats::default());
    };
    let prov = Provenance::certain(ProvenanceKind::Loader, "macho.fileset");
    let mut stats = FilesetSeedStats::default();
    let mut diag_count = 0usize;
    let mut mapped_spans = BTreeMap::new();
    for seg in tx.snapshot().memory.segments_in_space(ctx.space) {
        let _prev = mapped_spans.insert(seg.range.start, seg.range.end);
    }
    let mut state = FilesetSeedState {
        cmd_budget: MAX_TOTAL_SUB_LOAD_CMDS,
        copied_bytes: 0,
        max_copied_bytes: bytes.len().min(MAX_FW_CONTAINER_BYTES),
        seeded_segments: 0,
        budget_exhausted: false,
        visited_fileoffs: BTreeSet::new(),
        mapped_spans,
    };

    for (idx, entry) in fileset.entries.iter().enumerate() {
        let Some(rebased_vm) = apply_delta(entry.vmaddr, ctx.rebase_delta) else {
            if diag_count < MAX_FILESET_DIAGNOSTICS {
                diagnostics.push(LoadDiagnostic::warning(
                    DiagnosticKind::SegmentNote,
                    None,
                    format!(
                        "MH_FILESET entry `{}` vmaddr {:#x} overflowed rebase",
                        entry.entry_id, entry.vmaddr
                    ),
                ));
                diag_count += 1;
            }
            continue;
        };
        let label = if entry.entry_id.is_empty() {
            format!("fileset_entry_{idx}")
        } else {
            format!("fileset::{}", entry.entry_id)
        };
        let addr = Address::new(ctx.space, rebased_vm);
        let _sym_id = tx.add_symbol(label, addr, 0, SymbolKind::Data, None, prov.clone())?;
        stats.symbols_added += 1;
        tx.put_annotation(Annotation {
            addr,
            key: "loader.macho_fileset".to_string(),
            text: format!("entry={} fileoff={:#x}", entry.entry_id, entry.fileoff),
            provenance: prov.clone(),
        })?;
        stats.entries_seeded += 1;

        if entry.has_macho_header
            && !state.budget_exhausted
            && state.visited_fileoffs.insert(entry.fileoff)
            && let Ok(sub_off) = usize::try_from(entry.fileoff)
            && let Ok(Some(sub_hdr)) = parse_thin_macho_header(bytes, sub_off)
            && sub_hdr.filetype != MH_FILESET
        {
            let added = seed_sub_image_segments(
                tx,
                bytes,
                SubImageRef {
                    offset: sub_off,
                    header: sub_hdr,
                    entry_id: &entry.entry_id,
                },
                ctx,
                &prov,
                &mut state,
            )?;
            stats.segments_added += added;
            if state.budget_exhausted {
                diagnostics.push(LoadDiagnostic::warning(
                    DiagnosticKind::SegmentNote,
                    None,
                    format!(
                        "MH_FILESET sub-image seeding hit copy/segment/command budget (copied={} B, segments={}); remaining sub-segments skipped",
                        state.copied_bytes, state.seeded_segments
                    ),
                ));
            }
        }
    }

    diagnostics.push(LoadDiagnostic::note(
        DiagnosticKind::SegmentNote,
        None,
        format!(
            "parsed MH_FILESET ({} entry/entries, {} sub-segment(s) mapped, {} symbol(s) seeded)",
            stats.entries_seeded, stats.segments_added, stats.symbols_added
        ),
    ));
    Ok(stats)
}

/// Parse the `LC_DYLD_CHAINED_FIXUPS` load command header, segment starts, and imports metadata.
///
/// Returns `Ok(None)` when `bytes` is a universal/fat Mach-O or a thin Mach-O without an
/// `LC_DYLD_CHAINED_FIXUPS` load command.
pub fn parse_macho_chained_fixups(bytes: &[u8]) -> Result<Option<ChainedFixupsInfo>, LoaderError> {
    let Some(hdr) = parse_thin_macho_header(bytes, 0)? else {
        return Ok(None);
    };
    let cmds_end =
        hdr.hdr_len
            .checked_add(hdr.sizeofcmds)
            .ok_or_else(|| LoaderError::AddressOverflow {
                context: "computing Mach-O load-command table end".to_string(),
            })?;
    let mut pos = hdr.hdr_len;
    let mut found = None;

    for idx in 0..hdr.ncmds {
        if pos + 8 > cmds_end {
            return Err(fw_err(format!("Mach-O load command {idx} truncated")));
        }
        let cmd = read_u32_e(bytes, pos, hdr.endian)?;
        let cmdsize = read_u32_e(bytes, pos + 4, hdr.endian)? as usize;
        if cmdsize < 8 || !cmdsize.is_multiple_of(4) {
            return Err(fw_err(format!(
                "Mach-O load command {idx} has invalid cmdsize {cmdsize}"
            )));
        }
        let next = pos
            .checked_add(cmdsize)
            .ok_or_else(|| LoaderError::AddressOverflow {
                context: format!("advancing past Mach-O load command {idx}"),
            })?;
        if next > cmds_end {
            return Err(fw_err(format!(
                "Mach-O load command {idx} extends past sizeofcmds"
            )));
        }
        if cmd == LC_DYLD_CHAINED_FIXUPS {
            if cmdsize < 16 {
                return Err(fw_err(format!(
                    "LC_DYLD_CHAINED_FIXUPS cmdsize {cmdsize} smaller than 16"
                )));
            }
            let dataoff = read_u32_e(bytes, pos + 8, hdr.endian)?;
            let datasize = read_u32_e(bytes, pos + 12, hdr.endian)?;
            found = Some(ChainedFixupsLoc { dataoff, datasize });
            break;
        }
        pos = next;
    }

    let Some(loc) = found else {
        return Ok(None);
    };
    let dataoff = loc.dataoff;
    let datasize = loc.datasize;
    let start_u64 = u64::from(dataoff);
    let end_u64 =
        start_u64
            .checked_add(u64::from(datasize))
            .ok_or_else(|| LoaderError::AddressOverflow {
                context: "computing LC_DYLD_CHAINED_FIXUPS blob end".to_string(),
            })?;
    if end_u64 > bytes.len() as u64 {
        return Err(fw_err(format!(
            "LC_DYLD_CHAINED_FIXUPS [{start_u64:#x}, {end_u64:#x}) exceeds input length {:#x}",
            bytes.len()
        )));
    }
    let start = usize::try_from(start_u64).map_err(|_err| LoaderError::AddressOverflow {
        context: "converting LC_DYLD_CHAINED_FIXUPS dataoff to usize".to_string(),
    })?;
    let end = usize::try_from(end_u64).map_err(|_err| LoaderError::AddressOverflow {
        context: "converting LC_DYLD_CHAINED_FIXUPS end to usize".to_string(),
    })?;
    let blob = &bytes[start..end];
    if blob.len() < 28 {
        return Err(fw_err(format!(
            "dyld_chained_fixups_header truncated (need 28 bytes, got {})",
            blob.len()
        )));
    }

    let header = ChainedFixupsHeader {
        fixups_version: read_u32_e(blob, 0, hdr.endian)?,
        starts_offset: read_u32_e(blob, 4, hdr.endian)?,
        imports_offset: read_u32_e(blob, 8, hdr.endian)?,
        symbols_offset: read_u32_e(blob, 12, hdr.endian)?,
        imports_count: read_u32_e(blob, 16, hdr.endian)?,
        imports_format: read_u32_e(blob, 20, hdr.endian)?,
        symbols_format: read_u32_e(blob, 24, hdr.endian)?,
    };
    if header.fixups_version != 0 {
        return Err(fw_err(format!(
            "unsupported dyld_chained_fixups_header version {}",
            header.fixups_version
        )));
    }
    if header.symbols_format > 1 {
        return Err(fw_err(format!(
            "unsupported chained fixups symbols_format {}",
            header.symbols_format
        )));
    }

    let parsed_starts = parse_chained_starts(blob, header.starts_offset, hdr.endian)?;
    let imports = parse_chained_imports(blob, header, hdr.endian)?;

    Ok(Some(ChainedFixupsInfo {
        dataoff,
        datasize,
        header,
        total_segments: parsed_starts.total_segments,
        segments: parsed_starts.segments,
        imports,
    }))
}

struct ChainedFixupsLoc {
    dataoff: u32,
    datasize: u32,
}

struct ParsedChainedStarts {
    total_segments: u32,
    segments: Vec<ChainedSegmentStarts>,
}

struct SubImageRef<'a> {
    offset: usize,
    header: MachoHeaderInfo,
    entry_id: &'a str,
}

fn parse_chained_starts(
    blob: &[u8],
    starts_offset: u32,
    endian: Endianness,
) -> Result<ParsedChainedStarts, LoaderError> {
    if starts_offset == 0 {
        return Ok(ParsedChainedStarts {
            total_segments: 0,
            segments: Vec::new(),
        });
    }
    let base = starts_offset as usize;
    if base.checked_add(4).is_none_or(|e| e > blob.len()) {
        return Err(fw_err(
            "dyld_chained_starts_in_image starts_offset out of bounds",
        ));
    }
    let seg_count = read_u32_e(blob, base, endian)?;
    if seg_count as usize > MAX_CHAINED_SEGMENTS {
        return Err(fw_err(format!(
            "dyld_chained_starts_in_image seg_count {seg_count} exceeds limit {MAX_CHAINED_SEGMENTS}"
        )));
    }
    let table_end = (seg_count as usize)
        .checked_mul(4)
        .and_then(|n| base.checked_add(4 + n))
        .ok_or_else(|| LoaderError::AddressOverflow {
            context: "computing chained starts table end".to_string(),
        })?;
    if table_end > blob.len() {
        return Err(fw_err(
            "dyld_chained_starts_in_image seg_info_offset array truncated",
        ));
    }
    let mut segments = Vec::new();
    for seg_idx in 0..seg_count {
        let rel = read_u32_e(blob, base + 4 + (seg_idx as usize) * 4, endian)?;
        if rel == 0 {
            continue;
        }
        let seg_off =
            base.checked_add(rel as usize)
                .ok_or_else(|| LoaderError::AddressOverflow {
                    context: "computing dyld_chained_starts_in_segment offset".to_string(),
                })?;
        if seg_off.checked_add(22).is_none_or(|e| e > blob.len()) {
            return Err(fw_err(format!(
                "dyld_chained_starts_in_segment[{seg_idx}] truncated"
            )));
        }
        let size = read_u32_e(blob, seg_off, endian)?;
        let page_size = read_u16_e(blob, seg_off + 4, endian)?;
        let pointer_format = read_u16_e(blob, seg_off + 6, endian)?;
        let segment_offset = read_u64_e(blob, seg_off + 8, endian)?;
        let max_valid_pointer = read_u32_e(blob, seg_off + 16, endian)?;
        let page_count = read_u16_e(blob, seg_off + 20, endian)?;
        if size < 22 {
            return Err(fw_err(format!(
                "dyld_chained_starts_in_segment[{seg_idx}] size {size} smaller than 22"
            )));
        }
        if page_size == 0 || !page_size.is_power_of_two() {
            return Err(fw_err(format!(
                "dyld_chained_starts_in_segment[{seg_idx}] invalid page_size {page_size}"
            )));
        }
        let pages_bytes = usize::from(page_count) * 2;
        let needed = 22usize + pages_bytes;
        if needed > size as usize {
            return Err(fw_err(format!(
                "dyld_chained_starts_in_segment[{seg_idx}] page_count {page_count} exceeds struct size {size}"
            )));
        }
        let seg_end =
            seg_off
                .checked_add(size as usize)
                .ok_or_else(|| LoaderError::AddressOverflow {
                    context: "computing dyld_chained_starts_in_segment end".to_string(),
                })?;
        if seg_end > blob.len() {
            return Err(fw_err(format!(
                "dyld_chained_starts_in_segment[{seg_idx}] extends past fixups blob"
            )));
        }
        let mut active_page_count = 0u16;
        let mut multi_start_page_count = 0u16;
        for p in 0..usize::from(page_count) {
            let entry = read_u16_e(blob, seg_off + 22 + p * 2, endian)?;
            if entry != DYLD_CHAINED_PTR_START_NONE {
                active_page_count = active_page_count.saturating_add(1);
                if (entry & DYLD_CHAINED_PTR_START_MULTI) != 0 {
                    multi_start_page_count = multi_start_page_count.saturating_add(1);
                }
            }
        }
        segments.push(ChainedSegmentStarts {
            segment_index: seg_idx,
            size,
            page_size,
            pointer_format,
            segment_offset,
            max_valid_pointer,
            page_count,
            active_page_count,
            multi_start_page_count,
        });
    }
    Ok(ParsedChainedStarts {
        total_segments: seg_count,
        segments,
    })
}

fn parse_chained_imports(
    blob: &[u8],
    header: ChainedFixupsHeader,
    endian: Endianness,
) -> Result<Vec<ChainedImport>, LoaderError> {
    if header.imports_count == 0 {
        return Ok(Vec::new());
    }
    let count = header.imports_count as usize;
    if count > MAX_CHAINED_IMPORTS {
        return Err(fw_err(format!(
            "chained fixups imports_count {count} exceeds limit {MAX_CHAINED_IMPORTS}"
        )));
    }
    let entry_size = match header.imports_format {
        DYLD_CHAINED_IMPORT => 4usize,
        DYLD_CHAINED_IMPORT_ADDEND => 8usize,
        DYLD_CHAINED_IMPORT_ADDEND64 => 16usize,
        other => {
            return Err(fw_err(format!(
                "unsupported chained fixups imports_format {other}"
            )));
        }
    };
    let imp_base = header.imports_offset as usize;
    let imp_end = count
        .checked_mul(entry_size)
        .and_then(|n| imp_base.checked_add(n))
        .ok_or_else(|| LoaderError::AddressOverflow {
            context: "computing chained imports table end".to_string(),
        })?;
    if imp_end > blob.len() {
        return Err(fw_err("chained fixups imports table extends past blob"));
    }
    let sym_base = header.symbols_offset as usize;
    if sym_base > blob.len() {
        return Err(fw_err("chained fixups symbols_offset extends past blob"));
    }

    let mut imports = Vec::with_capacity(count.min(4096));
    let mut total_sym_bytes = 0usize;
    for idx in 0..count {
        let off = imp_base + idx * entry_size;
        let (lib_ordinal, weak_import, name_offset, addend) = match header.imports_format {
            DYLD_CHAINED_IMPORT => {
                let raw = read_u32_e(blob, off, endian)?;
                let ord = i16::from((raw & 0xff) as i8);
                let weak = ((raw >> 8) & 1) != 0;
                let noff = raw >> 9;
                (ord, weak, noff, 0i64)
            }
            DYLD_CHAINED_IMPORT_ADDEND => {
                let raw = read_u32_e(blob, off, endian)?;
                let ord = i16::from((raw & 0xff) as i8);
                let weak = ((raw >> 8) & 1) != 0;
                let noff = raw >> 9;
                let add = i64::from(read_u32_e(blob, off + 4, endian)? as i32);
                (ord, weak, noff, add)
            }
            DYLD_CHAINED_IMPORT_ADDEND64 => {
                let raw = read_u64_e(blob, off, endian)?;
                let ord = (raw & 0xffff) as i16;
                let weak = ((raw >> 16) & 1) != 0;
                let noff = (raw >> 32) as u32;
                let add = read_u64_e(blob, off + 8, endian)? as i64;
                (ord, weak, noff, add)
            }
            _ => unreachable!(),
        };
        let name = if header.symbols_format == 0 {
            let s_off = sym_base.checked_add(name_offset as usize).ok_or_else(|| {
                LoaderError::AddressOverflow {
                    context: "computing chained import symbol offset".to_string(),
                }
            })?;
            if s_off >= blob.len() {
                return Err(fw_err(format!(
                    "chained import {idx} name_offset {name_offset:#x} out of bounds"
                )));
            }
            let slice = &blob[s_off..blob.len().min(s_off + MAX_CHAINED_SYMBOL_LEN)];
            let nul = slice
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| fw_err(format!("chained import {idx} symbol name exceeds bound")))?;
            total_sym_bytes = total_sym_bytes.saturating_add(nul);
            if total_sym_bytes > MAX_CHAINED_SYMBOL_BYTES {
                return Err(fw_err(format!(
                    "chained fixups symbol pool exceeds limit {MAX_CHAINED_SYMBOL_BYTES}"
                )));
            }
            Some(String::from_utf8_lossy(&slice[..nul]).into_owned())
        } else {
            None
        };
        imports.push(ChainedImport {
            lib_ordinal,
            weak_import,
            name_offset,
            addend,
            name,
        });
    }
    Ok(imports)
}

fn parse_thin_macho_header(
    bytes: &[u8],
    offset: usize,
) -> Result<Option<MachoHeaderInfo>, LoaderError> {
    let Some(magic_slice) = bytes.get(offset..offset.saturating_add(4)) else {
        return Ok(None);
    };
    let magic = u32::from_be_bytes([
        magic_slice[0],
        magic_slice[1],
        magic_slice[2],
        magic_slice[3],
    ]);
    let (hdr_len, is_64, endian) = match magic {
        0xfeed_face => (28usize, false, Endianness::Big),
        0xcefa_edfe => (28usize, false, Endianness::Little),
        0xfeed_facf => (32usize, true, Endianness::Big),
        0xcffa_edfe => (32usize, true, Endianness::Little),
        0xcafe_babe | 0xbeba_feca | 0xcafe_babf | 0xbfba_feca => return Ok(None),
        _ => return Ok(None),
    };
    let hdr_end = offset
        .checked_add(hdr_len)
        .ok_or_else(|| LoaderError::AddressOverflow {
            context: "computing Mach-O header end".to_string(),
        })?;
    if hdr_end > bytes.len() {
        return Err(fw_err("Mach-O header truncated"));
    }
    let cputype = read_u32_e(bytes, offset + 4, endian)?;
    let cpusubtype = read_u32_e(bytes, offset + 8, endian)?;
    let filetype = read_u32_e(bytes, offset + 12, endian)?;
    let ncmds = read_u32_e(bytes, offset + 16, endian)? as usize;
    let sizeofcmds = read_u32_e(bytes, offset + 20, endian)? as usize;
    if ncmds > MAX_MACHO_LOAD_CMDS {
        return Err(fw_err(format!(
            "Mach-O ncmds {ncmds} exceeds limit {MAX_MACHO_LOAD_CMDS}"
        )));
    }
    if (ncmds as u64).saturating_mul(8) > sizeofcmds as u64 {
        return Err(fw_err("Mach-O ncmds exceeds sizeofcmds"));
    }
    let cmds_end = hdr_end
        .checked_add(sizeofcmds)
        .ok_or_else(|| LoaderError::AddressOverflow {
            context: "computing Mach-O load-command table end".to_string(),
        })?;
    if cmds_end > bytes.len() {
        return Err(fw_err("Mach-O load-command table extends past EOF"));
    }
    Ok(Some(MachoHeaderInfo {
        cputype,
        cpusubtype,
        filetype,
        ncmds,
        sizeofcmds,
        hdr_len,
        is_64,
        endian,
    }))
}

fn count_sub_segments(
    bytes: &[u8],
    sub_off: usize,
    hdr: MachoHeaderInfo,
    cmd_budget: &mut usize,
) -> Result<usize, LoaderError> {
    let cmds_end = sub_off + hdr.hdr_len + hdr.sizeofcmds;
    let mut pos = sub_off + hdr.hdr_len;
    let mut count = 0usize;
    for _ in 0..hdr.ncmds {
        if *cmd_budget == 0 {
            return Err(fw_err(format!(
                "MH_FILESET total sub-image load commands exceed budget {MAX_TOTAL_SUB_LOAD_CMDS}"
            )));
        }
        *cmd_budget -= 1;
        if pos + 8 > cmds_end {
            break;
        }
        let Ok(cmd) = read_u32_e(bytes, pos, hdr.endian) else {
            break;
        };
        let Ok(cmdsize_u32) = read_u32_e(bytes, pos + 4, hdr.endian) else {
            break;
        };
        let cmdsize = cmdsize_u32 as usize;
        if cmdsize < 8 || !cmdsize.is_multiple_of(4) {
            break;
        }
        let Some(next) = pos.checked_add(cmdsize) else {
            break;
        };
        if next > cmds_end {
            break;
        }
        if (hdr.is_64 && cmd == LC_SEGMENT_64 && cmdsize >= 72)
            || (!hdr.is_64 && cmd == LC_SEGMENT && cmdsize >= 56)
        {
            count += 1;
            if count >= MAX_FILESET_SUB_SEGMENTS {
                break;
            }
        }
        pos = next;
    }
    Ok(count)
}

fn seed_sub_image_segments(
    tx: &mut ProgramTx<'_>,
    bytes: &[u8],
    sub: SubImageRef<'_>,
    ctx: FilesetSeedCtx,
    prov: &Provenance,
    state: &mut FilesetSeedState,
) -> Result<usize, LoaderError> {
    let sub_off = sub.offset;
    let hdr = sub.header;
    let entry_id = sub.entry_id;
    let cmds_end = sub_off + hdr.hdr_len + hdr.sizeofcmds;
    let mut pos = sub_off + hdr.hdr_len;
    let mut added = 0usize;
    let mut seen = 0usize;

    for _ in 0..hdr.ncmds {
        if pos + 8 > cmds_end || seen >= MAX_FILESET_SUB_SEGMENTS || state.budget_exhausted {
            break;
        }
        if state.cmd_budget == 0 {
            state.budget_exhausted = true;
            break;
        }
        state.cmd_budget -= 1;
        let cmd = read_u32_e(bytes, pos, hdr.endian)?;
        let cmdsize = read_u32_e(bytes, pos + 4, hdr.endian)? as usize;
        if cmdsize < 8 || !cmdsize.is_multiple_of(4) {
            break;
        }
        let Some(next) = pos.checked_add(cmdsize) else {
            break;
        };
        if next > cmds_end {
            break;
        }
        let parsed = if hdr.is_64 && cmd == LC_SEGMENT_64 && cmdsize >= 72 {
            Some(SubSegmentRaw {
                name: read_cstr_lossy(&bytes[pos + 8..pos + 24]),
                vmaddr: read_u64_e(bytes, pos + 24, hdr.endian)?,
                vmsize: read_u64_e(bytes, pos + 32, hdr.endian)?,
                fileoff: read_u64_e(bytes, pos + 40, hdr.endian)?,
                filesize: read_u64_e(bytes, pos + 48, hdr.endian)?,
                initprot: read_u32_e(bytes, pos + 60, hdr.endian)?,
            })
        } else if !hdr.is_64 && cmd == LC_SEGMENT && cmdsize >= 56 {
            Some(SubSegmentRaw {
                name: read_cstr_lossy(&bytes[pos + 8..pos + 24]),
                vmaddr: u64::from(read_u32_e(bytes, pos + 24, hdr.endian)?),
                vmsize: u64::from(read_u32_e(bytes, pos + 28, hdr.endian)?),
                fileoff: u64::from(read_u32_e(bytes, pos + 32, hdr.endian)?),
                filesize: u64::from(read_u32_e(bytes, pos + 36, hdr.endian)?),
                initprot: read_u32_e(bytes, pos + 44, hdr.endian)?,
            })
        } else {
            None
        };
        pos = next;
        let Some(seg) = parsed else {
            continue;
        };
        seen += 1;
        if seg.vmsize == 0 || (seg.name == "__PAGEZERO" && seg.filesize == 0 && seg.initprot == 0) {
            continue;
        }
        if seg.filesize > seg.vmsize {
            continue;
        }
        let Some(file_end) = seg.fileoff.checked_add(seg.filesize) else {
            continue;
        };
        if file_end > bytes.len() as u64 {
            continue;
        }
        let Some(rebased) = apply_delta(seg.vmaddr, ctx.rebase_delta) else {
            continue;
        };
        let Ok(range) = AddrRange::from_len(ctx.space, rebased, seg.vmsize) else {
            continue;
        };
        if state.overlaps(range.start, range.end) {
            continue;
        }
        if state.seeded_segments >= MAX_TOTAL_SEEDED_SUB_SEGMENTS {
            state.budget_exhausted = true;
            break;
        }
        let data = if seg.filesize == 0 {
            Vec::new()
        } else {
            let (Ok(fs), Ok(fe)) = (usize::try_from(seg.fileoff), usize::try_from(file_end)) else {
                continue;
            };
            let copy_len = fe - fs;
            let Some(next_copied) = state.copied_bytes.checked_add(copy_len) else {
                state.budget_exhausted = true;
                break;
            };
            if next_copied > state.max_copied_bytes {
                state.budget_exhausted = true;
                break;
            }
            state.copied_bytes = next_copied;
            bytes[fs..fe].to_vec()
        };
        let mut perms = Perms::empty();
        if (seg.initprot & VM_PROT_READ) != 0 {
            perms |= Perms::READ;
        }
        if (seg.initprot & VM_PROT_WRITE) != 0 {
            perms |= Perms::WRITE;
        }
        if (seg.initprot & VM_PROT_EXECUTE) != 0 {
            perms |= Perms::EXECUTE;
        }
        let full_name = if entry_id.is_empty() {
            seg.name
        } else {
            format!("{entry_id}:{}", seg.name)
        };
        let built = Segment::new(
            range,
            perms,
            full_name,
            (seg.filesize > 0).then_some(seg.fileoff),
            seg.vmsize > seg.filesize && ctx.zero_fill_bss,
            data,
            prov.clone(),
        )?;
        tx.add_segment(built)?;
        let _prev = state.mapped_spans.insert(range.start, range.end);
        state.seeded_segments += 1;
        added += 1;
    }
    Ok(added)
}

struct SubSegmentRaw {
    name: String,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    initprot: u32,
}

fn read_u16_e(bytes: &[u8], off: usize, endian: Endianness) -> Result<u16, LoaderError> {
    let end = off
        .checked_add(2)
        .ok_or_else(|| LoaderError::AddressOverflow {
            context: "reading Mach-O u16".to_string(),
        })?;
    let s = bytes
        .get(off..end)
        .ok_or_else(|| fw_err("Mach-O truncated while reading u16"))?;
    Ok(endian.read_u16([s[0], s[1]]))
}

fn read_u32_e(bytes: &[u8], off: usize, endian: Endianness) -> Result<u32, LoaderError> {
    let end = off
        .checked_add(4)
        .ok_or_else(|| LoaderError::AddressOverflow {
            context: "reading Mach-O u32".to_string(),
        })?;
    let s = bytes
        .get(off..end)
        .ok_or_else(|| fw_err("Mach-O truncated while reading u32"))?;
    Ok(endian.read_u32([s[0], s[1], s[2], s[3]]))
}

fn read_u64_e(bytes: &[u8], off: usize, endian: Endianness) -> Result<u64, LoaderError> {
    let end = off
        .checked_add(8)
        .ok_or_else(|| LoaderError::AddressOverflow {
            context: "reading Mach-O u64".to_string(),
        })?;
    let s = bytes
        .get(off..end)
        .ok_or_else(|| fw_err("Mach-O truncated while reading u64"))?;
    Ok(endian.read_u64([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

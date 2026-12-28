//! Extended container-patching helpers (all `#![forbid(unsafe_code)]`, `wasm32`-clean):
//!
//! - ELF32/ELF64 `PHT` / `PT_PHDR` relocation (`relocate_elf_phdr_table`, `append_elf_load_segment`)
//! - Universal `MachOFat` 32/64 aligned parsing & repacking (`parse_macho_fat`, `repack_macho_fat`)
//! - Mach-O 32/64 segment/section injection (`inject_macho_segment`, `inject_macho_gndli_section`)
//! - PE32/PE32+ section append (`append_pe_section`)

use std::collections::BTreeSet;

use gndli_core::{
    Endianness, align_up_saturating, read_u16_le, read_u32_be, read_u32_le, write_u16_le,
    write_u32_le,
};
use object::elf::{PF_R, PT_LOAD, PT_NULL, PT_PHDR};
use serde::{Deserialize, Serialize};

use crate::error::LoaderError;
use crate::patch::MAX_PATCH_FILE_BYTES;
use crate::patch_fmt::{
    PN_XNUM, macho_parse_err, parse_elf_phdr_table, read_phdr_bounds, read_u32_end, read_u64_end,
    strip_pe_authenticode, update_pe_checksum_in_memory, write_u16_end, write_u32_end,
    write_u64_end,
};
use crate::patch_va::{
    FAT_MAGIC_32, FAT_MAGIC_64, MAX_FAT_ALIGN_LOG2, MAX_FAT_SLICES, MAX_FAT32_BE_SLICES,
    ParsedFatHeader, parse_macho_fat_header_slices,
};
use crate::recipe::{BinaryFormat, LoadDiagnostic};

/// Conventional Mach-O segment name used by [`inject_macho_gndli_section`].
pub const MACH_GNDLI_SEGMENT: &str = "__GNDLI";

const MAX_EXTRA_PHDR_SLOTS: usize = 64;
/// Maximum PE `OptionalHeader.FileAlignment` per PE/COFF specification (64 KiB).
pub(crate) const MAX_PE_FILE_ALIGN: u64 = 0x1_0000;
const LC_SEGMENT: u32 = 0x0000_0001;
const LC_SEGMENT_64: u32 = 0x0000_0019;
const S_ATTR_PURE_INSTRUCTIONS: u32 = 0x8000_0000;
const S_ATTR_SOME_INSTRUCTIONS: u32 = 0x0000_0400;
const VM_PROT_EXECUTE: u32 = 0x04;

// ---------------------------------------------------------------------------
// 1. ELF32 / ELF64 PHT & PT_PHDR relocation
// ---------------------------------------------------------------------------

/// Metadata returned by [`relocate_elf_phdr_table`] and [`append_elf_load_segment`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElfPhdrRelocation {
    /// New file offset of the relocated program header table (`e_phoff`).
    pub new_phoff: u64,
    /// Virtual address mapping the relocated program header table.
    pub new_phdr_vaddr: u64,
    /// Previous `e_phnum` count.
    pub old_phnum: usize,
    /// Updated `e_phnum` count (`old_phnum + 1 + extra_slots`).
    pub new_phnum: usize,
    /// Virtual address of the `PT_LOAD` (`PF_R`) segment mapping the relocated PHT.
    pub segment_vaddr: u64,
    /// File offset of the `PT_LOAD` (`PF_R`) segment mapping the relocated PHT.
    pub segment_file_offset: u64,
    /// Byte length of the relocated PHT segment.
    pub segment_len: u64,
    /// File offsets of the `extra_slots` zero-initialized (`PT_NULL`) entries appended at the end.
    pub extra_slot_file_offsets: Vec<u64>,
    /// `true` when an existing `PT_PHDR` entry was updated to point at the relocated table.
    pub updated_pt_phdr: bool,
    /// Virtual address of an appended payload segment (set by [`append_elf_load_segment`]).
    pub payload_vaddr: Option<u64>,
    /// File offset of an appended payload segment (set by [`append_elf_load_segment`]).
    pub payload_file_offset: Option<u64>,
}

fn validate_page_align(align: u64, default: u64) -> Result<u64, LoaderError> {
    let page_align = if align == 0 { default } else { align };
    if page_align < 0x1000 || !page_align.is_power_of_two() || page_align > 0x0100_0000 {
        return Err(LoaderError::Patch(format!(
            "alignment {page_align:#x} must be a power of two in 0x1000..=0x1000000"
        )));
    }
    Ok(page_align)
}

#[derive(Clone, Copy)]
struct PhdrWrite {
    p_type: u32,
    flags: u32,
    offset: u64,
    vaddr: u64,
    filesz: u64,
    memsz: u64,
    align: u64,
}

fn write_phdr_entry(
    out: &mut [u8],
    base: usize,
    is_64: bool,
    e: Endianness,
    p: PhdrWrite,
) -> Result<(), LoaderError> {
    let oob = || {
        LoaderError::Patch(format!(
            "ELF program header write out of bounds at {base:#x}"
        ))
    };
    if is_64 {
        write_u32_end(out, base, p.p_type, e).ok_or_else(oob)?;
        write_u32_end(out, base + 4, p.flags, e).ok_or_else(oob)?;
        write_u64_end(out, base + 8, p.offset, e).ok_or_else(oob)?;
        write_u64_end(out, base + 16, p.vaddr, e).ok_or_else(oob)?;
        write_u64_end(out, base + 24, p.vaddr, e).ok_or_else(oob)?;
        write_u64_end(out, base + 32, p.filesz, e).ok_or_else(oob)?;
        write_u64_end(out, base + 40, p.memsz, e).ok_or_else(oob)?;
        write_u64_end(out, base + 48, p.align, e).ok_or_else(oob)?;
    } else {
        write_u32_end(out, base, p.p_type, e).ok_or_else(oob)?;
        write_u32_end(out, base + 4, p.offset as u32, e).ok_or_else(oob)?;
        write_u32_end(out, base + 8, p.vaddr as u32, e).ok_or_else(oob)?;
        write_u32_end(out, base + 12, p.vaddr as u32, e).ok_or_else(oob)?;
        write_u32_end(out, base + 16, p.filesz as u32, e).ok_or_else(oob)?;
        write_u32_end(out, base + 20, p.memsz as u32, e).ok_or_else(oob)?;
        write_u32_end(out, base + 24, p.flags, e).ok_or_else(oob)?;
        write_u32_end(out, base + 28, p.align as u32, e).ok_or_else(oob)?;
    }
    Ok(())
}

/// Relocate an ELF32/ELF64 program header table (`PHT`) to a page-aligned region appended at the
/// end of the file, adding `1` read-only `PT_LOAD` segment covering the relocated `PHT` itself
/// plus `extra_slots` (`1..=64`) zero-initialized `PT_NULL` slots, and updating `e_phoff`,
/// `e_phnum`, and any existing `PT_PHDR` entry.
pub fn relocate_elf_phdr_table(
    elf_bytes: &[u8],
    extra_slots: usize,
    align: u64,
) -> Result<(Vec<u8>, ElfPhdrRelocation), LoaderError> {
    if extra_slots == 0 || extra_slots > MAX_EXTRA_PHDR_SLOTS {
        return Err(LoaderError::Patch(format!(
            "extra_slots must be in 1..={MAX_EXTRA_PHDR_SLOTS}, got {extra_slots}"
        )));
    }
    let page_align = validate_page_align(align, 0x1000)?;
    let tbl = parse_elf_phdr_table(elf_bytes)?;
    let min_ent = if tbl.is_64 { 56usize } else { 32usize };
    let phentsize = if tbl.phnum == 0 && tbl.phentsize == 0 {
        min_ent
    } else if tbl.phentsize < min_ent {
        return Err(LoaderError::Patch(format!(
            "ELF e_phentsize {} is smaller than required {min_ent}",
            tbl.phentsize
        )));
    } else {
        tbl.phentsize
    };
    let new_phnum = tbl
        .phnum
        .checked_add(1)
        .and_then(|n| n.checked_add(extra_slots))
        .ok_or_else(|| LoaderError::Patch("ELF phnum overflow".to_string()))?;
    if new_phnum >= usize::from(PN_XNUM) {
        return Err(LoaderError::Patch(format!(
            "relocated e_phnum {new_phnum} exceeds 16-bit ELF header limit ({PN_XNUM:#x})"
        )));
    }

    let mut max_vaddr_end = 0u64;
    let mut pt_phdr_indices = Vec::new();
    for idx in 0..tbl.phnum {
        let (p_type, _off, p_vaddr, _filesz, p_memsz) = read_phdr_bounds(elf_bytes, &tbl, idx)?;
        if p_type == PT_LOAD {
            let end = p_vaddr.checked_add(p_memsz).ok_or_else(|| {
                LoaderError::Patch("existing PT_LOAD vaddr + memsz overflow".to_string())
            })?;
            max_vaddr_end = max_vaddr_end.max(end);
        } else if p_type == PT_PHDR {
            pt_phdr_indices.push(idx);
        }
    }

    let old_bytes_len = tbl
        .phnum
        .checked_mul(phentsize)
        .ok_or_else(|| LoaderError::Patch("old PHT byte size overflow".to_string()))?;
    let new_bytes_len = new_phnum
        .checked_mul(phentsize)
        .ok_or_else(|| LoaderError::Patch("new PHT byte size overflow".to_string()))?;
    let seg_len = new_bytes_len as u64;
    let seg_file_off = align_up_saturating(elf_bytes.len() as u64, page_align);
    let new_file_len = seg_file_off
        .checked_add(seg_len)
        .ok_or_else(|| LoaderError::Patch("relocated ELF file length overflow".to_string()))?;
    if new_file_len > MAX_PATCH_FILE_BYTES {
        return Err(LoaderError::Patch(format!(
            "relocated ELF size {new_file_len:#x} exceeds limit {MAX_PATCH_FILE_BYTES:#x}"
        )));
    }
    let seg_vaddr = align_up_saturating(max_vaddr_end.max(page_align), page_align);
    if seg_vaddr.checked_add(seg_len).is_none() {
        return Err(LoaderError::Patch(
            "relocated PHT vaddr overflow".to_string(),
        ));
    }
    if !tbl.is_64
        && (new_file_len > u64::from(u32::MAX)
            || seg_vaddr.saturating_add(seg_len) > u64::from(u32::MAX))
    {
        return Err(LoaderError::Patch(
            "relocated PHT exceeds 32-bit ELF address space".to_string(),
        ));
    }

    let mut out = elf_bytes.to_vec();
    out.resize(new_file_len as usize, 0);
    let dst_phoff = seg_file_off as usize;
    if old_bytes_len > 0 {
        out[dst_phoff..dst_phoff + old_bytes_len]
            .copy_from_slice(&elf_bytes[tbl.phoff..tbl.phoff + old_bytes_len]);
    }

    // Write the read-only PT_LOAD covering the relocated PHT at index `old_phnum`.
    let load_base = dst_phoff + tbl.phnum * phentsize;
    write_phdr_entry(
        &mut out,
        load_base,
        tbl.is_64,
        tbl.endian,
        PhdrWrite {
            p_type: PT_LOAD,
            flags: PF_R,
            offset: seg_file_off,
            vaddr: seg_vaddr,
            filesz: seg_len,
            memsz: seg_len,
            align: page_align,
        },
    )?;

    // Extra slots are already zeroed (`PT_NULL`); record their file offsets.
    let mut extra_slot_file_offsets = Vec::with_capacity(extra_slots);
    for s in 0..extra_slots {
        let slot_off = seg_file_off + ((tbl.phnum + 1 + s) * phentsize) as u64;
        write_u32_end(&mut out, slot_off as usize, PT_NULL, tbl.endian).ok_or_else(|| {
            LoaderError::Patch("ELF PT_NULL slot write out of bounds".to_string())
        })?;
        extra_slot_file_offsets.push(slot_off);
    }

    // Update any existing PT_PHDR entry to point to the relocated table.
    let updated_pt_phdr = !pt_phdr_indices.is_empty();
    for idx in pt_phdr_indices {
        let base = dst_phoff + idx * phentsize;
        write_phdr_entry(
            &mut out,
            base,
            tbl.is_64,
            tbl.endian,
            PhdrWrite {
                p_type: PT_PHDR,
                flags: PF_R,
                offset: seg_file_off,
                vaddr: seg_vaddr,
                filesz: seg_len,
                memsz: seg_len,
                align: if tbl.is_64 { 8 } else { 4 },
            },
        )?;
    }

    // Update ELF header `e_phoff`, `e_phentsize`, and `e_phnum`.
    let hdr_err = || LoaderError::Patch("ELF header write out of bounds".to_string());
    if tbl.is_64 {
        write_u64_end(&mut out, 32, seg_file_off, tbl.endian).ok_or_else(hdr_err)?;
        write_u16_end(&mut out, 54, phentsize as u16, tbl.endian).ok_or_else(hdr_err)?;
        write_u16_end(&mut out, 56, new_phnum as u16, tbl.endian).ok_or_else(hdr_err)?;
    } else {
        write_u32_end(&mut out, 28, seg_file_off as u32, tbl.endian).ok_or_else(hdr_err)?;
        write_u16_end(&mut out, 42, phentsize as u16, tbl.endian).ok_or_else(hdr_err)?;
        write_u16_end(&mut out, 44, new_phnum as u16, tbl.endian).ok_or_else(hdr_err)?;
    }

    Ok((
        out,
        ElfPhdrRelocation {
            new_phoff: seg_file_off,
            new_phdr_vaddr: seg_vaddr,
            old_phnum: tbl.phnum,
            new_phnum,
            segment_vaddr: seg_vaddr,
            segment_file_offset: seg_file_off,
            segment_len: seg_len,
            extra_slot_file_offsets,
            updated_pt_phdr,
            payload_vaddr: None,
            payload_file_offset: None,
        },
    ))
}

/// Relocate the ELF program header table and append a separate page-aligned `PT_LOAD` segment
/// carrying `payload` with `flags` (e.g., `PF_R | PF_X`), preserving `W^X` isolation from the
/// read-only relocated PHT segment.
pub fn append_elf_load_segment(
    elf_bytes: &[u8],
    payload: &[u8],
    flags: u32,
    align: u64,
) -> Result<(Vec<u8>, ElfPhdrRelocation), LoaderError> {
    if payload.is_empty() {
        return Err(LoaderError::Patch(
            "appended ELF PT_LOAD payload must be non-empty".to_string(),
        ));
    }
    let page_align = validate_page_align(align, 0x1000)?;
    let (mut out, mut reloc) = relocate_elf_phdr_table(elf_bytes, 1, page_align)?;
    let tbl = parse_elf_phdr_table(&out)?;
    let payload_off = align_up_saturating(out.len() as u64, page_align);
    let payload_len = payload.len() as u64;
    let final_len = payload_off
        .checked_add(payload_len)
        .ok_or_else(|| LoaderError::Patch("ELF payload length overflow".to_string()))?;
    if final_len > MAX_PATCH_FILE_BYTES {
        return Err(LoaderError::Patch(format!(
            "ELF size {final_len:#x} exceeds limit {MAX_PATCH_FILE_BYTES:#x}"
        )));
    }
    let payload_vaddr = align_up_saturating(
        reloc.segment_vaddr.saturating_add(reloc.segment_len),
        page_align,
    );
    if payload_vaddr.checked_add(payload_len).is_none()
        || (!tbl.is_64
            && (final_len > u64::from(u32::MAX)
                || payload_vaddr.saturating_add(payload_len) > u64::from(u32::MAX)))
    {
        return Err(LoaderError::Patch(
            "appended ELF payload exceeds address space".to_string(),
        ));
    }
    out.resize(payload_off as usize, 0);
    out.extend_from_slice(payload);
    let slot_off = reloc.extra_slot_file_offsets[0] as usize;
    write_phdr_entry(
        &mut out,
        slot_off,
        tbl.is_64,
        tbl.endian,
        PhdrWrite {
            p_type: PT_LOAD,
            flags,
            offset: payload_off,
            vaddr: payload_vaddr,
            filesz: payload_len,
            memsz: payload_len,
            align: page_align,
        },
    )?;
    reloc.payload_vaddr = Some(payload_vaddr);
    reloc.payload_file_offset = Some(payload_off);
    Ok((out, reloc))
}

// ---------------------------------------------------------------------------
// 2. Universal MachOFat 32 / 64 aligned parsing & repacking
// ---------------------------------------------------------------------------

/// Descriptor for a single architecture slice inside a universal Mach-O (`MachOFat`) container.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MachoFatSlice {
    /// Mach-O `cpu_type_t` (e.g., `0x0100_000c` for ARM64, `0x0100_0007` for x86_64).
    pub cputype: u32,
    /// Mach-O `cpu_subtype_t`.
    pub cpusubtype: u32,
    /// Power-of-two slice alignment exponent (`0..=20`, e.g., `12` = 4 KiB, `14` = 16 KiB).
    pub align_log2: u32,
    /// Reserved 32-bit field (used only by `FAT_MAGIC_64`).
    pub reserved: u32,
    /// Starting byte offset inside the fat container (ignored on input to [`repack_macho_fat`]).
    pub offset: u64,
    /// Slice byte length (ignored on input to [`repack_macho_fat`]).
    pub size: u64,
}

pub(crate) const fn thin_macho_min_hdr_len(is_64: bool) -> usize {
    if is_64 { 32 } else { 28 }
}

pub(crate) fn is_thin_macho_magic(bytes: &[u8]) -> Option<(Endianness, bool)> {
    match read_u32_be(bytes, 0)? {
        0xfeed_face => Some((Endianness::Big, false)),
        0xcefa_edfe => Some((Endianness::Little, false)),
        0xfeed_facf => Some((Endianness::Big, true)),
        0xcffa_edfe => Some((Endianness::Little, true)),
        _ => None,
    }
}

impl MachoFatSlice {
    /// Construct a [`MachoFatSlice`] descriptor by reading `cputype`/`cpusubtype` from a thin
    /// Mach-O 32/64 header.
    pub fn from_thin(thin_bytes: &[u8], align_log2: u32) -> Result<Self, LoaderError> {
        let Some((endian, _is_64)) = is_thin_macho_magic(thin_bytes) else {
            return Err(macho_parse_err(
                "slice does not start with thin Mach-O magic",
            ));
        };
        if thin_bytes.len() < 12 {
            return Err(macho_parse_err("thin Mach-O slice truncated before header"));
        }
        if align_log2 > MAX_FAT_ALIGN_LOG2 {
            return Err(LoaderError::Patch(format!(
                "MachOFat align_log2 {align_log2} exceeds {MAX_FAT_ALIGN_LOG2}"
            )));
        }
        let cputype = read_u32_end(thin_bytes, 4, endian).unwrap_or(0);
        let cpusubtype = read_u32_end(thin_bytes, 8, endian).unwrap_or(0);
        Ok(Self {
            cputype,
            cpusubtype,
            align_log2,
            reserved: 0,
            offset: 0,
            size: thin_bytes.len() as u64,
        })
    }
}

/// Parse a universal Mach-O header and verify every slice starts with a complete thin Mach-O
/// 32/64 header, retaining the original header endianness (`FAT_MAGIC*` vs `FAT_CIGAM*`).
pub(crate) fn parse_macho_fat_full(bytes: &[u8]) -> Result<ParsedFatHeader, LoaderError> {
    let parsed = parse_macho_fat_header_slices(bytes, bytes.len() as u64)?;
    for (i, slice) in parsed.slices.iter().enumerate() {
        let start = usize::try_from(slice.offset)
            .map_err(|_err| macho_parse_err("MachOFat slice offset exceeds usize"))?;
        let end = usize::try_from(slice.offset.saturating_add(slice.size))
            .map_err(|_err| macho_parse_err("MachOFat slice end exceeds usize"))?;
        let slice_bytes = &bytes[start..end];
        let Some((_endian, is_64)) = is_thin_macho_magic(slice_bytes) else {
            return Err(macho_parse_err(format!(
                "MachOFat slice {i} does not begin with thin Mach-O magic"
            )));
        };
        let min_hdr = thin_macho_min_hdr_len(is_64);
        if slice_bytes.len() < min_hdr {
            return Err(macho_parse_err(format!(
                "MachOFat slice {i} truncated ({} bytes < {min_hdr}-byte Mach-O header)",
                slice_bytes.len()
            )));
        }
    }
    Ok(parsed)
}

/// Parse a universal Mach-O (`FAT_MAGIC`, `FAT_CIGAM`, `FAT_MAGIC_64`, or `FAT_CIGAM_64`) header,
/// returning `(is_64, slices)` after checking alignment, bounds, thin Mach-O magic (distinguishing
/// `0xcafebabe` Java `.class` files), and non-overlapping slice ranges.
pub fn parse_macho_fat(bytes: &[u8]) -> Result<(bool, Vec<MachoFatSlice>), LoaderError> {
    let parsed = parse_macho_fat_full(bytes)?;
    Ok((parsed.is_64, parsed.slices))
}

/// Pack `slices` into an aligned canonical big-endian universal Mach-O (`FAT_MAGIC` or
/// `FAT_MAGIC_64`) image.
///
/// Rejects empty slice lists, duplicate `(cputype, cpusubtype)` pairs, non-Mach-O or truncated
/// slices, `align_log2 > 20`, `FAT_MAGIC` counts `>= 45` (Java `.class` collision), and outputs
/// exceeding [`MAX_PATCH_FILE_BYTES`] (or `u32::MAX` for 32-bit).
pub fn repack_macho_fat(
    slices: &[(MachoFatSlice, &[u8])],
    use_fat64: bool,
) -> Result<Vec<u8>, LoaderError> {
    repack_macho_fat_with_endian(slices, use_fat64, Endianness::Big)
}

pub(crate) fn repack_macho_fat_with_endian(
    slices: &[(MachoFatSlice, &[u8])],
    use_fat64: bool,
    endian: Endianness,
) -> Result<Vec<u8>, LoaderError> {
    let max_slices = if !use_fat64 && endian == Endianness::Big {
        MAX_FAT32_BE_SLICES
    } else {
        MAX_FAT_SLICES
    };
    if slices.is_empty() || slices.len() > max_slices {
        return Err(LoaderError::Patch(format!(
            "repack_macho_fat requires 1..={max_slices} slices, got {}",
            slices.len()
        )));
    }
    let entry_len = if use_fat64 { 32usize } else { 20usize };
    let hdr_len = (8 + slices.len() * entry_len) as u64;
    let mut seen_cpus = BTreeSet::new();
    let mut placements = Vec::with_capacity(slices.len());
    let mut cursor = hdr_len;

    for (idx, (desc, data)) in slices.iter().enumerate() {
        if !seen_cpus.insert((desc.cputype, desc.cpusubtype)) {
            return Err(LoaderError::Patch(format!(
                "duplicate MachOFat (cputype={:#x}, cpusubtype={:#x})",
                desc.cputype, desc.cpusubtype
            )));
        }
        if desc.align_log2 > MAX_FAT_ALIGN_LOG2 {
            return Err(LoaderError::Patch(format!(
                "MachOFat slice {idx} align_log2 {} exceeds {MAX_FAT_ALIGN_LOG2}",
                desc.align_log2
            )));
        }
        let Some((_se, s_is_64)) = is_thin_macho_magic(data) else {
            return Err(LoaderError::Patch(format!(
                "MachOFat slice {idx} must be a valid thin Mach-O image"
            )));
        };
        if data.len() < thin_macho_min_hdr_len(s_is_64) {
            return Err(LoaderError::Patch(format!(
                "MachOFat slice {idx} truncated before thin Mach-O header"
            )));
        }
        let align = 1u64 << desc.align_log2;
        let off = align_up_saturating(cursor, align);
        let size = data.len() as u64;
        let end = off
            .checked_add(size)
            .ok_or_else(|| LoaderError::Patch("MachOFat size overflow".to_string()))?;
        if end > MAX_PATCH_FILE_BYTES {
            return Err(LoaderError::Patch(format!(
                "MachOFat output {end:#x} exceeds limit {MAX_PATCH_FILE_BYTES:#x}"
            )));
        }
        if !use_fat64 && (off > u64::from(u32::MAX) || size > u64::from(u32::MAX)) {
            return Err(LoaderError::Patch(
                "MachOFat32 slice offset/size exceeds u32::MAX; use use_fat64 = true".to_string(),
            ));
        }
        placements.push((off, size));
        cursor = end;
    }

    let mut out = vec![0u8; cursor as usize];
    let magic = if use_fat64 {
        FAT_MAGIC_64
    } else {
        FAT_MAGIC_32
    };
    let _m = write_u32_end(&mut out, 0, magic, endian);
    let _c = write_u32_end(&mut out, 4, slices.len() as u32, endian);
    for (idx, ((desc, data), (off, size))) in slices.iter().zip(placements).enumerate() {
        let base = 8 + idx * entry_len;
        let _ct = write_u32_end(&mut out, base, desc.cputype, endian);
        let _cs = write_u32_end(&mut out, base + 4, desc.cpusubtype, endian);
        if use_fat64 {
            let _o = write_u64_end(&mut out, base + 8, off, endian);
            let _s = write_u64_end(&mut out, base + 16, size, endian);
            let _a = write_u32_end(&mut out, base + 24, desc.align_log2, endian);
            let _r = write_u32_end(&mut out, base + 28, desc.reserved, endian);
        } else {
            let _o = write_u32_end(&mut out, base + 8, off as u32, endian);
            let _s = write_u32_end(&mut out, base + 12, size as u32, endian);
            let _a = write_u32_end(&mut out, base + 16, desc.align_log2, endian);
        }
        out[off as usize..off as usize + data.len()].copy_from_slice(data);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 3. Mach-O 32 / 64 segment + section injection (`__GNDLI`)
// ---------------------------------------------------------------------------

/// Metadata returned by [`inject_macho_segment`] and [`inject_macho_gndli_section`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MachoSectionInjection {
    /// Injected segment name (up to 16 bytes, e.g., `"__GNDLI"`).
    pub segment_name: String,
    /// Injected section name (up to 16 bytes, e.g., `"__gndli"`).
    pub section_name: String,
    /// Assigned virtual address of the new segment/section.
    pub vmaddr: u64,
    /// Assigned file offset of the new segment/section.
    pub file_offset: u64,
    /// Unpadded payload length in bytes.
    pub size: u64,
    /// Page-aligned segment virtual/file size in bytes.
    pub vmsize: u64,
}

fn validate_macho_name(name: &str, label: &str) -> Result<[u8; 16], LoaderError> {
    if name.is_empty() || name.len() > 16 || !name.bytes().all(|b| b.is_ascii_graphic()) {
        return Err(LoaderError::Patch(format!(
            "Mach-O {label} name `{name}` must be 1..=16 printable ASCII bytes"
        )));
    }
    let mut fixed = [0u8; 16];
    fixed[..name.len()].copy_from_slice(name.as_bytes());
    Ok(fixed)
}

/// Inject a new single-section Mach-O segment (`__GNDLI`) into a thin Mach-O 32/64 binary.
pub fn inject_macho_gndli_section(
    macho_bytes: &[u8],
    section_name: &str,
    payload: &[u8],
    vmprot: u32,
    align: u64,
) -> Result<(Vec<u8>, MachoSectionInjection), LoaderError> {
    inject_macho_segment(
        macho_bytes,
        MACH_GNDLI_SEGMENT,
        section_name,
        payload,
        vmprot,
        align,
    )
}

/// Append a new `LC_SEGMENT` / `LC_SEGMENT_64` load command containing one section to a thin
/// Mach-O 32/64 binary, verifying that sufficient zero/header padding precedes the first existing
/// file-backed section, non-zero segment, `LC_SYMTAB`, or `LC_CODE_SIGNATURE` so no existing code
/// or metadata is overwritten.
///
/// Note: growing the load-command table invalidates any existing `LC_CODE_SIGNATURE`; callers
/// should strip or re-sign signed images after injection.
pub fn inject_macho_segment(
    macho_bytes: &[u8],
    segment_name: &str,
    section_name: &str,
    payload: &[u8],
    vmprot: u32,
    align: u64,
) -> Result<(Vec<u8>, MachoSectionInjection), LoaderError> {
    if payload.is_empty() {
        return Err(LoaderError::Patch(
            "injected Mach-O section payload must be non-empty".to_string(),
        ));
    }
    let seg_fixed = validate_macho_name(segment_name, "segment")?;
    let sect_fixed = validate_macho_name(section_name, "section")?;
    let Some((endian, is_64)) = is_thin_macho_magic(macho_bytes) else {
        return Err(macho_parse_err(
            "expected thin Mach-O 32/64 header (repack fat binaries per-slice)",
        ));
    };
    let hdr_len = if is_64 { 32usize } else { 28usize };
    if macho_bytes.len() < hdr_len {
        return Err(macho_parse_err("truncated Mach-O header"));
    }
    let cputype = read_u32_end(macho_bytes, 4, endian).unwrap_or(0);
    let default_align = if (cputype & 0x00ff_ffff) == 12 {
        0x4000
    } else {
        0x1000
    };
    let page_align = validate_page_align(align, default_align)?;

    let ncmds = read_u32_end(macho_bytes, 16, endian).unwrap_or(0);
    let sizeofcmds = read_u32_end(macho_bytes, 20, endian).unwrap_or(0) as usize;
    let cmds_end = hdr_len
        .checked_add(sizeofcmds)
        .filter(|&e| e <= macho_bytes.len())
        .ok_or_else(|| macho_parse_err("Mach-O load commands extend past EOF"))?;

    let new_cmd_size = if is_64 { 72 + 80 } else { 56 + 68 };
    let new_cmds_end = cmds_end
        .checked_add(new_cmd_size)
        .ok_or_else(|| macho_parse_err("Mach-O sizeofcmds overflow"))?;

    let mut min_sect_off = macho_bytes.len() as u64;
    let mut max_vm_end = 0u64;
    let mut pos = hdr_len;
    for _ in 0..ncmds {
        if pos.checked_add(8).is_none_or(|e| e > cmds_end) {
            return Err(macho_parse_err("truncated Mach-O load command"));
        }
        let cmd = read_u32_end(macho_bytes, pos, endian).unwrap_or(0);
        let cmdsize = read_u32_end(macho_bytes, pos + 4, endian).unwrap_or(0) as usize;
        let next = pos
            .checked_add(cmdsize)
            .filter(|&e| cmdsize >= 8 && e <= cmds_end)
            .ok_or_else(|| macho_parse_err("invalid Mach-O load command size"))?;
        if (is_64 && cmd == LC_SEGMENT_64) || (!is_64 && cmd == LC_SEGMENT) {
            let min_cmd = if is_64 { 72 } else { 56 };
            if cmdsize < min_cmd {
                return Err(macho_parse_err(format!(
                    "truncated Mach-O segment command ({cmdsize} < {min_cmd})"
                )));
            }
            if macho_bytes[pos + 8..pos + 24] == seg_fixed[..] {
                return Err(LoaderError::Patch(format!(
                    "Mach-O already contains segment `{segment_name}`"
                )));
            }
            let (vmaddr, vmsize, seg_fileoff, seg_filesize, nsects, seg_hdr_len, sect_len) =
                if is_64 {
                    (
                        read_u64_end(macho_bytes, pos + 24, endian).unwrap_or(0),
                        read_u64_end(macho_bytes, pos + 32, endian).unwrap_or(0),
                        read_u64_end(macho_bytes, pos + 40, endian).unwrap_or(0),
                        read_u64_end(macho_bytes, pos + 48, endian).unwrap_or(0),
                        read_u32_end(macho_bytes, pos + 64, endian).unwrap_or(0) as usize,
                        72usize,
                        80usize,
                    )
                } else {
                    (
                        u64::from(read_u32_end(macho_bytes, pos + 24, endian).unwrap_or(0)),
                        u64::from(read_u32_end(macho_bytes, pos + 28, endian).unwrap_or(0)),
                        u64::from(read_u32_end(macho_bytes, pos + 32, endian).unwrap_or(0)),
                        u64::from(read_u32_end(macho_bytes, pos + 36, endian).unwrap_or(0)),
                        read_u32_end(macho_bytes, pos + 48, endian).unwrap_or(0) as usize,
                        56usize,
                        68usize,
                    )
                };
            if seg_fileoff > 0 && seg_filesize > 0 {
                min_sect_off = min_sect_off.min(seg_fileoff);
            }
            max_vm_end = max_vm_end.max(vmaddr.saturating_add(vmsize));
            let sects_end = pos
                .checked_add(seg_hdr_len)
                .and_then(|s| s.checked_add(nsects.saturating_mul(sect_len)))
                .filter(|&e| e <= next)
                .ok_or_else(|| macho_parse_err("Mach-O sections overflow segment command"))?;
            let _checked = sects_end;
            for si in 0..nsects {
                let sb = pos + seg_hdr_len + si * sect_len;
                let s_off = u64::from(
                    read_u32_end(macho_bytes, sb + if is_64 { 48 } else { 40 }, endian)
                        .unwrap_or(0),
                );
                let s_size = if is_64 {
                    read_u64_end(macho_bytes, sb + 40, endian).unwrap_or(0)
                } else {
                    u64::from(read_u32_end(macho_bytes, sb + 36, endian).unwrap_or(0))
                };
                if s_off > 0 && s_size > 0 {
                    min_sect_off = min_sect_off.min(s_off);
                }
            }
        } else if cmd == 0x1d && cmdsize >= 16 {
            // `LC_CODE_SIGNATURE` (note: growing load commands invalidates any existing signature;
            // callers must strip or re-sign after injection).
            let dataoff = u64::from(read_u32_end(macho_bytes, pos + 8, endian).unwrap_or(0));
            let datasize = u64::from(read_u32_end(macho_bytes, pos + 12, endian).unwrap_or(0));
            if dataoff > 0 && datasize > 0 {
                min_sect_off = min_sect_off.min(dataoff);
            }
        } else if cmd == 0x02 && cmdsize >= 24 {
            // `LC_SYMTAB`: clamp against `symoff` and `stroff`.
            let symoff = u64::from(read_u32_end(macho_bytes, pos + 8, endian).unwrap_or(0));
            let nsyms = read_u32_end(macho_bytes, pos + 12, endian).unwrap_or(0);
            let stroff = u64::from(read_u32_end(macho_bytes, pos + 16, endian).unwrap_or(0));
            let strsize = read_u32_end(macho_bytes, pos + 20, endian).unwrap_or(0);
            if symoff > 0 && nsyms > 0 {
                min_sect_off = min_sect_off.min(symoff);
            }
            if stroff > 0 && strsize > 0 {
                min_sect_off = min_sect_off.min(stroff);
            }
        }
        pos = next;
    }

    if (new_cmds_end as u64) > min_sect_off {
        return Err(LoaderError::Patch(format!(
            "insufficient Mach-O header padding: need {new_cmd_size} bytes, only {} available before first section",
            min_sect_off.saturating_sub(cmds_end as u64)
        )));
    }
    if macho_bytes[cmds_end..new_cmds_end].iter().any(|&b| b != 0) {
        return Err(LoaderError::Patch(
            "Mach-O load-command padding region is non-zero; refusing to overwrite".to_string(),
        ));
    }

    let file_offset = align_up_saturating(macho_bytes.len() as u64, page_align);
    let size = payload.len() as u64;
    let vmsize = align_up_saturating(size, page_align);
    let final_len = file_offset
        .checked_add(vmsize)
        .ok_or_else(|| LoaderError::Patch("Mach-O output size overflow".to_string()))?;
    if final_len > MAX_PATCH_FILE_BYTES {
        return Err(LoaderError::Patch(format!(
            "Mach-O output {final_len:#x} exceeds limit {MAX_PATCH_FILE_BYTES:#x}"
        )));
    }
    let vmaddr = align_up_saturating(max_vm_end.max(page_align), page_align);
    if vmaddr.checked_add(vmsize).is_none()
        || (!is_64
            && (final_len > u64::from(u32::MAX)
                || vmaddr.saturating_add(vmsize) > u64::from(u32::MAX)))
    {
        return Err(LoaderError::Patch(
            "injected Mach-O segment exceeds address space".to_string(),
        ));
    }

    let mut out = macho_bytes.to_vec();
    out.resize(final_len as usize, 0);
    out[file_offset as usize..file_offset as usize + payload.len()].copy_from_slice(payload);

    let sect_flags = if (vmprot & VM_PROT_EXECUTE) != 0 {
        S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS
    } else {
        0
    };
    let align_log2 = page_align.trailing_zeros();

    let b = cmds_end;
    if is_64 {
        let _c = write_u32_end(&mut out, b, LC_SEGMENT_64, endian);
        let _cs = write_u32_end(&mut out, b + 4, new_cmd_size as u32, endian);
        out[b + 8..b + 24].copy_from_slice(&seg_fixed);
        let _va = write_u64_end(&mut out, b + 24, vmaddr, endian);
        let _vs = write_u64_end(&mut out, b + 32, vmsize, endian);
        let _fo = write_u64_end(&mut out, b + 40, file_offset, endian);
        let _fs = write_u64_end(&mut out, b + 48, vmsize, endian);
        let _mp = write_u32_end(&mut out, b + 56, vmprot, endian);
        let _ip = write_u32_end(&mut out, b + 60, vmprot, endian);
        let _ns = write_u32_end(&mut out, b + 64, 1, endian);
        let _fl = write_u32_end(&mut out, b + 68, 0, endian);
        // section_64 at b + 72
        let sb = b + 72;
        out[sb..sb + 16].copy_from_slice(&sect_fixed);
        out[sb + 16..sb + 32].copy_from_slice(&seg_fixed);
        let _sa = write_u64_end(&mut out, sb + 32, vmaddr, endian);
        let _ss = write_u64_end(&mut out, sb + 40, size, endian);
        let _so = write_u32_end(&mut out, sb + 48, file_offset as u32, endian);
        let _sal = write_u32_end(&mut out, sb + 52, align_log2, endian);
        let _sfl = write_u32_end(&mut out, sb + 64, sect_flags, endian);
    } else {
        let _c = write_u32_end(&mut out, b, LC_SEGMENT, endian);
        let _cs = write_u32_end(&mut out, b + 4, new_cmd_size as u32, endian);
        out[b + 8..b + 24].copy_from_slice(&seg_fixed);
        let _va = write_u32_end(&mut out, b + 24, vmaddr as u32, endian);
        let _vs = write_u32_end(&mut out, b + 28, vmsize as u32, endian);
        let _fo = write_u32_end(&mut out, b + 32, file_offset as u32, endian);
        let _fs = write_u32_end(&mut out, b + 36, vmsize as u32, endian);
        let _mp = write_u32_end(&mut out, b + 40, vmprot, endian);
        let _ip = write_u32_end(&mut out, b + 44, vmprot, endian);
        let _ns = write_u32_end(&mut out, b + 48, 1, endian);
        let _fl = write_u32_end(&mut out, b + 52, 0, endian);
        // section (32-bit) at b + 56
        let sb = b + 56;
        out[sb..sb + 16].copy_from_slice(&sect_fixed);
        out[sb + 16..sb + 32].copy_from_slice(&seg_fixed);
        let _sa = write_u32_end(&mut out, sb + 32, vmaddr as u32, endian);
        let _ss = write_u32_end(&mut out, sb + 36, size as u32, endian);
        let _so = write_u32_end(&mut out, sb + 40, file_offset as u32, endian);
        let _sal = write_u32_end(&mut out, sb + 44, align_log2, endian);
        let _sfl = write_u32_end(&mut out, sb + 56, sect_flags, endian);
    }

    let _un = write_u32_end(
        &mut out,
        16,
        ncmds
            .checked_add(1)
            .ok_or_else(|| LoaderError::Patch("Mach-O ncmds overflow".to_string()))?,
        endian,
    );
    let _us = write_u32_end(&mut out, 20, (sizeofcmds + new_cmd_size) as u32, endian);

    Ok((
        out,
        MachoSectionInjection {
            segment_name: segment_name.to_string(),
            section_name: section_name.to_string(),
            vmaddr,
            file_offset,
            size,
            vmsize,
        },
    ))
}

// ---------------------------------------------------------------------------
// 4. PE32 / PE32+ section append
// ---------------------------------------------------------------------------

/// Metadata returned by [`append_pe_section`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeSectionAppend {
    /// Appended section name (1..=8 ASCII bytes).
    pub name: String,
    /// Assigned `VirtualAddress` (RVA, aligned to `SectionAlignment`).
    pub virtual_address: u32,
    /// Assigned `VirtualSize` (exact unpadded payload length).
    pub virtual_size: u32,
    /// Assigned `PointerToRawData` (aligned to `FileAlignment`).
    pub raw_offset: u32,
    /// Assigned `SizeOfRawData` (aligned to `FileAlignment`).
    pub raw_size: u32,
    /// Zero-based index of the newly appended `IMAGE_SECTION_HEADER`.
    pub section_index: usize,
    /// Updated `OptionalHeader.SizeOfImage`.
    pub new_size_of_image: u32,
    /// Non-fatal diagnostics (e.g., cleared Authenticode `SECURITY` directory).
    pub warnings: Vec<LoadDiagnostic>,
}

/// Append a new `IMAGE_SECTION_HEADER` and aligned raw payload to a PE32/PE32+ image, updating
/// `NumberOfSections`, `SizeOfImage`, clearing any Authenticode `SECURITY` directory entry (with a
/// warning), and recomputing `OptionalHeader.CheckSum`.
///
/// Fails loudly if insufficient zero padding exists between the existing section table and
/// `SizeOfHeaders` (or the first raw section).
pub fn append_pe_section(
    pe_bytes: &[u8],
    name: &str,
    payload: &[u8],
    characteristics: u32,
) -> Result<(Vec<u8>, PeSectionAppend), LoaderError> {
    if name.is_empty() || name.len() > 8 || !name.bytes().all(|b| b.is_ascii_graphic()) {
        return Err(LoaderError::Patch(format!(
            "PE section name `{name}` must be 1..=8 printable ASCII bytes"
        )));
    }
    if payload.is_empty() {
        return Err(LoaderError::Patch(
            "PE section payload must be non-empty".to_string(),
        ));
    }
    let pe_err = |reason: &str| LoaderError::Parse {
        format: BinaryFormat::Pe,
        reason: reason.to_string(),
    };
    if pe_bytes.len() < 0x40 || !pe_bytes.starts_with(b"MZ") {
        return Err(pe_err("missing MZ DOS header"));
    }
    let lfanew = read_u32_le(pe_bytes, 0x3c).ok_or_else(|| pe_err("truncated e_lfanew"))? as usize;
    let pe_hdr = pe_bytes
        .get(lfanew..)
        .ok_or_else(|| pe_err("e_lfanew exceeds file length"))?;
    if pe_hdr.len() < 24 || &pe_hdr[..4] != b"PE\0\0" {
        return Err(pe_err("missing PE\\0\\0 signature"));
    }
    let num_sections = read_u16_le(pe_hdr, 6).ok_or_else(|| pe_err("NumberOfSections"))?;
    let opt_size = usize::from(read_u16_le(pe_hdr, 20).ok_or_else(|| pe_err("opt_size"))?);
    let opt = pe_hdr
        .get(24..24 + opt_size)
        .ok_or_else(|| pe_err("truncated OptionalHeader"))?;
    if opt.len() < 68 || !matches!(read_u16_le(opt, 0), Some(0x010b | 0x020b)) {
        return Err(pe_err("unsupported or truncated PE OptionalHeader magic"));
    }
    let sec_align = u64::from(read_u32_le(opt, 32).unwrap_or(0));
    let file_align = u64::from(read_u32_le(opt, 36).unwrap_or(0));
    let size_of_image = u64::from(read_u32_le(opt, 56).unwrap_or(0));
    let size_of_headers = u64::from(read_u32_le(opt, 60).unwrap_or(0));
    if sec_align == 0
        || !sec_align.is_power_of_two()
        || !(0x200..=MAX_PE_FILE_ALIGN).contains(&file_align)
        || !file_align.is_power_of_two()
        || file_align > sec_align
    {
        return Err(pe_err("invalid PE SectionAlignment / FileAlignment"));
    }

    let sec_table_off = lfanew
        .checked_add(24)
        .and_then(|v| v.checked_add(opt_size))
        .ok_or_else(|| pe_err("section table offset overflow"))?;
    let n_sec = usize::from(num_sections);
    let new_n_sec = num_sections
        .checked_add(1)
        .ok_or_else(|| LoaderError::Patch("PE NumberOfSections overflow".to_string()))?;
    let new_slot_off = sec_table_off
        .checked_add(n_sec.saturating_mul(40))
        .ok_or_else(|| pe_err("section table size overflow"))?;
    let new_table_end = new_slot_off
        .checked_add(40)
        .ok_or_else(|| pe_err("new section header overflow"))?;
    if new_slot_off > pe_bytes.len() {
        return Err(pe_err("existing PE section table exceeds EOF"));
    }

    let mut min_raw = size_of_headers.min(pe_bytes.len() as u64);
    let mut max_va_end = size_of_headers.max(size_of_image);
    for i in 0..n_sec {
        let sb = sec_table_off + i * 40;
        let vsize = u64::from(read_u32_le(pe_bytes, sb + 8).unwrap_or(0));
        let va = u64::from(read_u32_le(pe_bytes, sb + 12).unwrap_or(0));
        let rsize = u64::from(read_u32_le(pe_bytes, sb + 16).unwrap_or(0));
        let rptr = u64::from(read_u32_le(pe_bytes, sb + 20).unwrap_or(0));
        if rptr > 0 && rsize > 0 {
            min_raw = min_raw.min(rptr);
        }
        max_va_end = max_va_end.max(va.saturating_add(vsize.max(rsize)));
    }

    if (new_table_end as u64) > min_raw || new_table_end > pe_bytes.len() {
        return Err(LoaderError::Patch(
            "insufficient PE header padding for new IMAGE_SECTION_HEADER".to_string(),
        ));
    }
    if pe_bytes[new_slot_off..new_table_end]
        .iter()
        .any(|&b| b != 0)
    {
        return Err(LoaderError::Patch(
            "PE section-header padding slot is non-zero; refusing to overwrite".to_string(),
        ));
    }

    let payload_len = payload.len() as u64;
    let raw_offset = align_up_saturating(pe_bytes.len() as u64, file_align);
    let raw_size = align_up_saturating(payload_len, file_align);
    let final_len = raw_offset
        .checked_add(raw_size)
        .ok_or_else(|| LoaderError::Patch("PE output size overflow".to_string()))?;
    if final_len > MAX_PATCH_FILE_BYTES || final_len > u64::from(u32::MAX) {
        return Err(LoaderError::Patch(format!(
            "PE output size {final_len:#x} exceeds limit"
        )));
    }
    let virtual_address = align_up_saturating(max_va_end, sec_align);
    let new_size_of_image = align_up_saturating(
        virtual_address.saturating_add(payload_len.max(raw_size)),
        sec_align,
    );
    if virtual_address > u64::from(u32::MAX) || new_size_of_image > u64::from(u32::MAX) {
        return Err(LoaderError::Patch(
            "PE SizeOfImage exceeds 32-bit RVA space".to_string(),
        ));
    }

    let mut out = pe_bytes.to_vec();
    out.resize(final_len as usize, 0);
    out[raw_offset as usize..raw_offset as usize + payload.len()].copy_from_slice(payload);

    let mut name_buf = [0u8; 8];
    name_buf[..name.len()].copy_from_slice(name.as_bytes());
    out[new_slot_off..new_slot_off + 8].copy_from_slice(&name_buf);
    let _vs = write_u32_le(&mut out, new_slot_off + 8, payload_len as u32);
    let _va = write_u32_le(&mut out, new_slot_off + 12, virtual_address as u32);
    let _rs = write_u32_le(&mut out, new_slot_off + 16, raw_size as u32);
    let _rp = write_u32_le(&mut out, new_slot_off + 20, raw_offset as u32);
    let _ch = write_u32_le(&mut out, new_slot_off + 36, characteristics);

    let _ns = write_u16_le(&mut out, lfanew + 6, new_n_sec);
    let _si = write_u32_le(&mut out, lfanew + 24 + 56, new_size_of_image as u32);

    let mut warnings = Vec::new();
    if let Some(w) = strip_pe_authenticode(&mut out)? {
        warnings.push(w);
    }
    update_pe_checksum_in_memory(&mut out)?;

    Ok((
        out,
        PeSectionAppend {
            name: name.to_string(),
            virtual_address: virtual_address as u32,
            virtual_size: payload_len as u32,
            raw_offset: raw_offset as u32,
            raw_size: raw_size as u32,
            section_index: n_sec,
            new_size_of_image: new_size_of_image as u32,
            warnings,
        },
    ))
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strict format-aware VA-to-file-offset resolution and universal (Fat) Mach-O slice patching.
//!
//! Supports ELF32/64, PE32/32+, and Mach-O 32/64 (thin and `FAT_MAGIC`/`FAT_CIGAM`/
//! `FAT_MAGIC_64`/`FAT_CIGAM_64`). Never silently falls back to treating an unmapped VA `< len`
//! as a file offset.

use std::collections::BTreeSet;

use gndli_core::{Endianness, Perms, read_u16_le, read_u32_be, read_u32_le, read_u64_le};
use object::elf::PT_LOAD;
use object::macho::{LC_SEGMENT, LC_SEGMENT_64};

use crate::detect::detect_format;
use crate::error::LoaderError;
use crate::patch::{
    ContainerAppendResult, MachoAdhocStatus, PatchMode, PatchOp, append_container_section,
    apply_patches_bytes_with_mode,
};
use crate::patch_ext::{
    MachoFatSlice, is_thin_macho_magic, parse_macho_fat, parse_macho_fat_full,
    repack_macho_fat_with_endian,
};
use crate::patch_fmt::{
    macho_parse_err, parse_elf_phdr_table, read_phdr_bounds, read_u32_end, read_u64_end,
    resign_macho_adhoc_thin, verify_macho_adhoc_thin,
};
use crate::recipe::{BinaryFormat, LoadDiagnostic};

pub(crate) const FAT_MAGIC_32: u32 = 0xcafe_babe;
pub(crate) const FAT_CIGAM_32: u32 = 0xbeba_feca;
pub(crate) const FAT_MAGIC_64: u32 = 0xcafe_babf;
pub(crate) const FAT_CIGAM_64: u32 = 0xbfba_feca;
pub(crate) const MAX_FAT_SLICES: usize = 64;
/// Minimum JVM `.class` major version (JDK 1.1 = 45), used to disambiguate `0xcafebabe`.
pub(crate) const JAVA_CLASS_MIN_MAJOR: u16 = 45;
/// Maximum slice count accepted/emitted for big-endian 32-bit `FAT_MAGIC` so `bytes[6..8]` never
/// collides with a Java `.class` major version (`>= 45`).
pub(crate) const MAX_FAT32_BE_SLICES: usize = (JAVA_CLASS_MIN_MAJOR as usize) - 1;
pub(crate) const MAX_FAT_ALIGN_LOG2: u32 = 20;
pub(crate) const FAT_HDR_LEN: usize = 8;
pub(crate) const FAT_ARCH32_LEN: usize = 20;
pub(crate) const FAT_ARCH64_LEN: usize = 32;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const MAX_FAT_HDR_BYTES: usize = FAT_HDR_LEN + MAX_FAT_SLICES * FAT_ARCH64_LEN;

const MIN_THIN_MACHO_LEN: u64 = 28;
const MACHO32_HDR_LEN: usize = 28;
const MACHO64_HDR_LEN: usize = 32;
const MACHO_LC_HDR_LEN: usize = 8;
const MACHO_SEG32_MIN_LEN: usize = 56;
const MACHO_SEG64_MIN_LEN: usize = 72;
const MACHO_SEGNAME_LEN: usize = 16;

const PE_DOS_HDR_MIN: usize = 0x40;
const PE_LFANEW_OFF: usize = 0x3c;
const PE_COFF_HDR_LEN: usize = 24;
const PE_OPT_MIN_LEN: usize = 68;
const PE_OPT_MAGIC_32: u16 = 0x010b;
const PE_OPT_MAGIC_64: u16 = 0x020b;
const PE_SECTION_HDR_LEN: usize = 40;
const PE_SECTION_NAME_LEN: usize = 8;
const ADDR32_LIMIT: u64 = 1u64 << 32;

/// Parsed universal Mach-O header metadata (before inspecting each slice's leading magic).
pub(crate) struct ParsedFatHeader {
    pub is_64: bool,
    pub endian: Endianness,
    pub slices: Vec<MachoFatSlice>,
}

struct FatLayout {
    is_64: bool,
    endian: Endianness,
    entry_len: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct CpuKey {
    cputype: u32,
    cpusubtype: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ByteSpan {
    start: u64,
    end: u64,
}

fn fat_layout(magic_be: u32) -> Option<FatLayout> {
    match magic_be {
        FAT_MAGIC_32 => Some(FatLayout {
            is_64: false,
            endian: Endianness::Big,
            entry_len: FAT_ARCH32_LEN,
        }),
        FAT_CIGAM_32 => Some(FatLayout {
            is_64: false,
            endian: Endianness::Little,
            entry_len: FAT_ARCH32_LEN,
        }),
        FAT_MAGIC_64 => Some(FatLayout {
            is_64: true,
            endian: Endianness::Big,
            entry_len: FAT_ARCH64_LEN,
        }),
        FAT_CIGAM_64 => Some(FatLayout {
            is_64: true,
            endian: Endianness::Little,
            entry_len: FAT_ARCH64_LEN,
        }),
        _ => None,
    }
}

/// Return `true` when `bytes` starts with `0xcafebabe` and a Java `.class` major version
/// (`bytes[6..8] >= 45`, covering JDK 1.1+ including preview `minor = 0xffff`).
#[must_use]
pub(crate) fn is_java_class_magic(bytes: &[u8]) -> bool {
    if bytes.len() < FAT_HDR_LEN || read_u32_be(bytes, 0) != Some(FAT_MAGIC_32) {
        return false;
    }
    u16::from_be_bytes([bytes[6], bytes[7]]) >= JAVA_CLASS_MIN_MAJOR
}

/// Return `true` if `bytes` begins with any universal Mach-O magic (`FAT_MAGIC`, `FAT_CIGAM`,
/// `FAT_MAGIC_64`, or `FAT_CIGAM_64`), excluding Java `.class` files (`0xcafebabe` with major
/// version `bytes[6..8] >= 45`).
#[must_use]
pub fn is_macho_fat(bytes: &[u8]) -> bool {
    !is_java_class_magic(bytes) && read_u32_be(bytes, 0).and_then(fat_layout).is_some()
}

/// Parse and validate a universal Mach-O header (`FAT_MAGIC`/`FAT_CIGAM`/`FAT_MAGIC_64`/
/// `FAT_CIGAM_64`) against `total_len` without requiring the full file in RAM.
///
/// Callers must additionally confirm each slice begins with a thin Mach-O magic (distinguishing
/// `0xcafebabe` Java `.class` files).
pub(crate) fn parse_macho_fat_header_slices(
    hdr: &[u8],
    total_len: u64,
) -> Result<ParsedFatHeader, LoaderError> {
    if hdr.len() < FAT_HDR_LEN {
        return Err(macho_parse_err("MachOFat truncated before 8-byte header"));
    }
    let magic = read_u32_be(hdr, 0).unwrap_or(0);
    let Some(layout) = fat_layout(magic) else {
        return Err(macho_parse_err(format!(
            "invalid MachOFat magic {magic:#010x}"
        )));
    };
    if is_java_class_magic(hdr) {
        return Err(macho_parse_err(
            "input is a Java .class file (0xcafebabe with major version >= 45), not a Fat Mach-O",
        ));
    }
    let max_slices = if magic == FAT_MAGIC_32 {
        MAX_FAT32_BE_SLICES
    } else {
        MAX_FAT_SLICES
    };
    let count = usize::try_from(read_u32_end(hdr, 4, layout.endian).unwrap_or(0))
        .map_err(|_err| macho_parse_err("MachOFat nfat_arch exceeds usize"))?;
    if count == 0 || count > max_slices {
        return Err(macho_parse_err(format!(
            "MachOFat nfat_arch {count} out of range 1..={max_slices}"
        )));
    }
    let hdr_end = count
        .checked_mul(layout.entry_len)
        .and_then(|n| FAT_HDR_LEN.checked_add(n))
        .ok_or_else(|| macho_parse_err("MachOFat header size overflow"))?;
    if hdr_end > hdr.len() || (hdr_end as u64) > total_len {
        return Err(macho_parse_err("MachOFat header extends past EOF"));
    }

    let mut slices = Vec::with_capacity(count);
    let mut ranges = Vec::with_capacity(count);
    let mut seen_cpus = BTreeSet::new();
    for i in 0..count {
        let base = FAT_HDR_LEN + i * layout.entry_len;
        let cputype = read_u32_end(hdr, base, layout.endian).unwrap_or(0);
        let cpusubtype = read_u32_end(hdr, base + 4, layout.endian).unwrap_or(0);
        if !seen_cpus.insert(CpuKey {
            cputype,
            cpusubtype,
        }) {
            return Err(macho_parse_err(format!(
                "MachOFat duplicate (cputype={cputype:#x}, cpusubtype={cpusubtype:#x})"
            )));
        }
        let (offset, size, align_log2, reserved) = if layout.is_64 {
            (
                read_u64_end(hdr, base + 8, layout.endian).unwrap_or(0),
                read_u64_end(hdr, base + 16, layout.endian).unwrap_or(0),
                read_u32_end(hdr, base + 24, layout.endian).unwrap_or(0),
                read_u32_end(hdr, base + 28, layout.endian).unwrap_or(0),
            )
        } else {
            (
                u64::from(read_u32_end(hdr, base + 8, layout.endian).unwrap_or(0)),
                u64::from(read_u32_end(hdr, base + 12, layout.endian).unwrap_or(0)),
                read_u32_end(hdr, base + 16, layout.endian).unwrap_or(0),
                0,
            )
        };
        if align_log2 > MAX_FAT_ALIGN_LOG2 {
            return Err(macho_parse_err(format!(
                "MachOFat slice {i} align_log2 {align_log2} exceeds {MAX_FAT_ALIGN_LOG2}"
            )));
        }
        let align = 1u64 << align_log2;
        if offset < hdr_end as u64 || !offset.is_multiple_of(align) || size < MIN_THIN_MACHO_LEN {
            return Err(macho_parse_err(format!(
                "MachOFat slice {i} has invalid offset/size/alignment"
            )));
        }
        let end = offset
            .checked_add(size)
            .ok_or_else(|| macho_parse_err("MachOFat slice range overflow"))?;
        if end > total_len {
            return Err(macho_parse_err(format!(
                "MachOFat slice {i} extends past EOF"
            )));
        }
        ranges.push(ByteSpan { start: offset, end });
        slices.push(MachoFatSlice {
            cputype,
            cpusubtype,
            align_log2,
            reserved,
            offset,
            size,
        });
    }
    ranges.sort_unstable();
    for pair in ranges.windows(2) {
        if pair[1].start < pair[0].end {
            return Err(macho_parse_err("MachOFat contains overlapping slices"));
        }
    }
    Ok(ParsedFatHeader {
        is_64: layout.is_64,
        endian: layout.endian,
        slices,
    })
}

/// Select a slice index from a parsed universal Mach-O header, failing loudly when `fat_slice` is
/// out of range or omitted for a multi-slice container.
pub(crate) fn select_macho_fat_slice(
    slices: &[MachoFatSlice],
    fat_slice: Option<usize>,
) -> Result<usize, LoaderError> {
    match fat_slice {
        Some(idx) if idx < slices.len() => Ok(idx),
        Some(idx) => Err(LoaderError::Patch(format!(
            "Fat/universal Mach-O slice index {idx} out of range (container has {} slice(s))",
            slices.len()
        ))),
        None if slices.len() == 1 => Ok(0),
        None => Err(LoaderError::Patch(format!(
            "ambiguous Fat/universal Mach-O with {} slices; specify an explicit fat_slice index",
            slices.len()
        ))),
    }
}

/// Return sorted unique slice indices touched by container-relative `patches`.
///
/// When `patches` contains no non-empty operations, returns every slice index. Rejects any
/// non-empty patch that falls in the fat header/padding or straddles a slice boundary.
pub(crate) fn touched_fat_slice_indices(
    slices: &[MachoFatSlice],
    patches: &[PatchOp],
) -> Result<Vec<usize>, LoaderError> {
    let mut touched = BTreeSet::new();
    let mut any_nonempty = false;
    for op in patches {
        if op.bytes.is_empty() {
            continue;
        }
        any_nonempty = true;
        let end = op
            .offset
            .checked_add(op.bytes.len() as u64)
            .ok_or_else(|| LoaderError::Patch("patch offset + len overflow".to_string()))?;
        let containing = slices.iter().position(|s| {
            let s_end = s.offset.saturating_add(s.size);
            op.offset >= s.offset && end <= s_end
        });
        let Some(idx) = containing else {
            return Err(LoaderError::Patch(format!(
                "patch [{:#x}, {end:#x}) does not lie wholly within a single Fat/universal Mach-O slice",
                op.offset
            )));
        };
        touched.insert(idx);
    }
    if !any_nonempty {
        return Ok((0..slices.len()).collect());
    }
    Ok(touched.into_iter().collect())
}

pub(crate) fn repack_replacing_slice(
    orig: &[u8],
    parsed: &ParsedFatHeader,
    replace_idx: usize,
    replacement: &[u8],
) -> Result<Vec<u8>, LoaderError> {
    let mut inputs: Vec<(MachoFatSlice, &[u8])> = Vec::with_capacity(parsed.slices.len());
    for (i, &desc) in parsed.slices.iter().enumerate() {
        if i == replace_idx {
            inputs.push((desc, replacement));
        } else {
            let s = usize::try_from(desc.offset)
                .map_err(|_err| LoaderError::Patch("MachOFat slice offset overflow".to_string()))?;
            let e = usize::try_from(desc.offset.saturating_add(desc.size))
                .map_err(|_err| LoaderError::Patch("MachOFat slice end overflow".to_string()))?;
            inputs.push((desc, &orig[s..e]));
        }
    }
    repack_macho_fat_with_endian(&inputs, parsed.is_64, parsed.endian)
}

/// Apply **slice-relative** `patches` to a single selected slice of a universal (Fat) Mach-O
/// container (`FAT_MAGIC`/`FAT_CIGAM`/`FAT_MAGIC_64`/`FAT_CIGAM_64`), re-sign that slice when
/// ad-hoc SHA-256 signed, and repack the universal container preserving its header endianness.
///
/// Fails loudly if `orig` is not a valid Fat Mach-O, if `fat_slice` is out of range, or if
/// `fat_slice` is `None` for a multi-slice container.
pub fn patch_macho_fat_slice(
    orig: &[u8],
    fat_slice: Option<usize>,
    patches: &[PatchOp],
    mode: PatchMode,
) -> Result<(Vec<u8>, Vec<LoadDiagnostic>), LoaderError> {
    let parsed = parse_macho_fat_full(orig)?;
    let idx = select_macho_fat_slice(&parsed.slices, fat_slice)?;
    let desc = parsed.slices[idx];
    let start = usize::try_from(desc.offset)
        .map_err(|_err| LoaderError::Patch("MachOFat slice offset overflow".to_string()))?;
    let end = usize::try_from(desc.offset.saturating_add(desc.size))
        .map_err(|_err| LoaderError::Patch("MachOFat slice end overflow".to_string()))?;
    let (patched_slice, mut warnings) =
        apply_patches_bytes_with_mode(&orig[start..end], patches, mode)?;
    for w in &mut warnings {
        w.message = format!("fat slice {idx}: {}", w.message);
    }
    let repacked = repack_replacing_slice(orig, &parsed, idx, &patched_slice)?;
    Ok((repacked, warnings))
}

/// Append a new segment/section carrying `payload` to an ELF, PE, thin Mach-O, or selected slice
/// of a universal (Fat) Mach-O image (repacking while preserving the original fat header
/// endianness).
///
/// Both thin and fat Mach-O paths run ad-hoc SHA-256 re-signing and return any non-fatal
/// diagnostics (including PE Authenticode stripping and uncovered trailing-byte warnings) in
/// [`ContainerAppendResult::warnings`]. Rejects `fat_slice = Some(_)` for non-fat images, and
/// fails loudly when `fat_slice` is `None` for a multi-slice Fat Mach-O or out of range. For Fat
/// Mach-O, the returned [`ContainerAppendResult::file_offset`] is relative to the start of the
/// repacked fat container.
pub fn append_container_section_in_slice(
    bytes: &[u8],
    section_name: &str,
    payload: &[u8],
    perms: Perms,
    fat_slice: Option<usize>,
) -> Result<(Vec<u8>, ContainerAppendResult), LoaderError> {
    if !is_macho_fat(bytes) {
        if fat_slice.is_some() {
            return Err(LoaderError::Patch(
                "fat_slice is only valid for Fat/universal Mach-O images".to_string(),
            ));
        }
        return append_container_section(bytes, section_name, payload, perms);
    }
    let parsed = parse_macho_fat_full(bytes)?;
    let idx = select_macho_fat_slice(&parsed.slices, fat_slice)?;
    let desc = parsed.slices[idx];
    let start = usize::try_from(desc.offset)
        .map_err(|_err| LoaderError::Patch("MachOFat slice offset overflow".to_string()))?;
    let end = usize::try_from(desc.offset.saturating_add(desc.size))
        .map_err(|_err| LoaderError::Patch("MachOFat slice end overflow".to_string()))?;
    let (grown_slice, mut meta) =
        append_container_section(&bytes[start..end], section_name, payload, perms)?;
    for w in &mut meta.warnings {
        w.message = format!("fat slice {idx}: {}", w.message);
    }
    let repacked = repack_replacing_slice(bytes, &parsed, idx, &grown_slice)?;
    let new_parsed = parse_macho_fat_full(&repacked)?;
    meta.file_offset = new_parsed.slices[idx]
        .offset
        .checked_add(meta.file_offset)
        .ok_or_else(|| {
            LoaderError::Patch("repacked MachOFat payload offset overflow".to_string())
        })?;
    Ok((repacked, meta))
}

/// Re-sign an ad-hoc SHA-256 thin Mach-O or a selected slice of a universal (Fat) Mach-O image,
/// repacking universal containers while preserving header endianness (`FAT_MAGIC*` vs
/// `FAT_CIGAM*`).
///
/// Fails loudly if `fat_slice` is supplied for a thin Mach-O, is out of range, or is `None` for a
/// multi-slice Fat Mach-O.
pub fn resign_macho_adhoc_slice(
    bytes: &[u8],
    fat_slice: Option<usize>,
) -> Result<(Vec<u8>, Vec<LoadDiagnostic>), LoaderError> {
    if !is_macho_fat(bytes) {
        if fat_slice.is_some() {
            return Err(LoaderError::Patch(
                "fat_slice is only valid for Fat/universal Mach-O images".to_string(),
            ));
        }
        let mut out = bytes.to_vec();
        let warnings = resign_macho_adhoc_thin(&mut out)?;
        return Ok((out, warnings));
    }
    let parsed = parse_macho_fat_full(bytes)?;
    let idx = select_macho_fat_slice(&parsed.slices, fat_slice)?;
    let desc = parsed.slices[idx];
    let start = usize::try_from(desc.offset)
        .map_err(|_err| LoaderError::Patch("MachOFat slice offset overflow".to_string()))?;
    let end = usize::try_from(desc.offset.saturating_add(desc.size))
        .map_err(|_err| LoaderError::Patch("MachOFat slice end overflow".to_string()))?;
    let mut slice_buf = bytes[start..end].to_vec();
    let mut warnings = resign_macho_adhoc_thin(&mut slice_buf)?;
    for w in &mut warnings {
        w.message = format!("fat slice {idx}: {}", w.message);
    }
    let repacked = repack_replacing_slice(bytes, &parsed, idx, &slice_buf)?;
    Ok((repacked, warnings))
}

/// Verify an ad-hoc SHA-256 `CodeDirectory` inside a thin Mach-O or a selected slice of a
/// universal (Fat) Mach-O image.
///
/// Fails loudly if `fat_slice` is supplied for a thin Mach-O, is out of range, or is `None` for a
/// multi-slice Fat Mach-O.
pub fn verify_macho_adhoc_slice(
    bytes: &[u8],
    fat_slice: Option<usize>,
) -> Result<MachoAdhocStatus, LoaderError> {
    if !is_macho_fat(bytes) {
        if fat_slice.is_some() {
            return Err(LoaderError::Patch(
                "fat_slice is only valid for Fat/universal Mach-O images".to_string(),
            ));
        }
        return verify_macho_adhoc_thin(bytes);
    }
    let (_is_64, slices) = parse_macho_fat(bytes)?;
    let idx = select_macho_fat_slice(&slices, fat_slice)?;
    let desc = slices[idx];
    let start = usize::try_from(desc.offset)
        .map_err(|_err| LoaderError::Patch("MachOFat slice offset overflow".to_string()))?;
    let end = usize::try_from(desc.offset.saturating_add(desc.size))
        .map_err(|_err| LoaderError::Patch("MachOFat slice end overflow".to_string()))?;
    verify_macho_adhoc_thin(&bytes[start..end])
}

// ---------------------------------------------------------------------------
// Strict format-aware VA -> file offset resolution
// ---------------------------------------------------------------------------

struct MappedRegion<'a> {
    name: &'a str,
    vaddr: u64,
    memsz: u64,
    file_offset: u64,
    filesz: u64,
    allow_filesz_gt_memsz: bool,
    is_64: bool,
}

#[derive(Default)]
struct VaMatchAcc {
    matched_name: Option<String>,
    outcome: Option<Result<u64, LoaderError>>,
}

impl VaMatchAcc {
    fn record(
        &mut self,
        va: u64,
        name: &str,
        res: Result<u64, LoaderError>,
    ) -> Result<(), LoaderError> {
        // Structural errors must never be masked by a later matching segment.
        if let Err(ref err) = res
            && !matches!(err, LoaderError::Patch(_))
        {
            return res.map(|_| ());
        }
        if let Some(ref prev) = self.matched_name {
            return Err(LoaderError::Patch(format!(
                "ambiguous virtual address {va:#x}: overlaps both `{prev}` and `{name}`"
            )));
        }
        self.matched_name = Some(name.to_string());
        self.outcome = Some(res);
        Ok(())
    }

    fn finish(self, unmapped_msg: impl FnOnce() -> String) -> Result<u64, LoaderError> {
        self.outcome
            .unwrap_or_else(|| Err(LoaderError::Patch(unmapped_msg())))
    }
}

fn match_region(
    region: &MappedRegion<'_>,
    va: u64,
    patch_len: u64,
    container_len: u64,
) -> Option<Result<u64, LoaderError>> {
    if !region.allow_filesz_gt_memsz && region.filesz > region.memsz {
        return Some(Err(LoaderError::MalformedSegment {
            name: region.name.to_string(),
            reason: format!(
                "file size ({:#x}) exceeds memory size ({:#x})",
                region.filesz, region.memsz
            ),
        }));
    }
    if region.memsz == 0 {
        return None;
    }
    let Some(raw_mem_end) = region.vaddr.checked_add(region.memsz) else {
        return Some(Err(LoaderError::AddressOverflow {
            context: format!("computing virtual end of `{}`", region.name),
        }));
    };
    let eff_filesz = region.filesz.min(region.memsz);
    let mem_end = if !region.is_64 && raw_mem_end > ADDR32_LIMIT {
        if eff_filesz > 0 || region.vaddr >= ADDR32_LIMIT {
            return Some(Err(LoaderError::AddressOverflow {
                context: format!("32-bit segment `{}` wraps past 2^32", region.name),
            }));
        }
        ADDR32_LIMIT
    } else {
        raw_mem_end
    };
    if va < region.vaddr || va >= mem_end {
        return None;
    }
    let file_backed_va_end = region.vaddr + eff_filesz;
    let rel = va - region.vaddr;
    if rel >= eff_filesz {
        return Some(Err(LoaderError::Patch(format!(
            "virtual address {va:#x} lies in uninitialized BSS tail of `{}` (file-backed [{:#x}, {file_backed_va_end:#x}), virtual end {mem_end:#x})",
            region.name, region.vaddr
        ))));
    }
    let Some(rel_end) = rel.checked_add(patch_len) else {
        return Some(Err(LoaderError::AddressOverflow {
            context: format!("computing patch end offset in `{}`", region.name),
        }));
    };
    if rel_end > eff_filesz {
        let va_end = va.saturating_add(patch_len);
        return Some(Err(LoaderError::Patch(format!(
            "patch range [{va:#x}, {va_end:#x}) (len {patch_len}) exceeds file-backed end {file_backed_va_end:#x} of `{}`",
            region.name
        ))));
    }
    let Some(seg_file_end) = region.file_offset.checked_add(eff_filesz) else {
        return Some(Err(LoaderError::AddressOverflow {
            context: format!("computing file end of `{}`", region.name),
        }));
    };
    if seg_file_end > container_len {
        return Some(Err(LoaderError::TruncatedSegment {
            name: region.name.to_string(),
            offset: region.file_offset,
            end: seg_file_end,
            input_len: container_len,
        }));
    }
    let Some(file_off) = region.file_offset.checked_add(rel) else {
        return Some(Err(LoaderError::AddressOverflow {
            context: format!("computing file offset for VA {va:#x} in `{}`", region.name),
        }));
    };
    Some(Ok(file_off))
}

/// Translate a virtual address range `[va, va + patch_len)` to its backing file offset inside an
/// ELF32/64, PE32/32+, or Mach-O 32/64 (thin or universal/fat) binary.
///
/// This function **never** silently falls back to treating an unmapped `va < bytes.len()` as a
/// file offset. It returns an explicit `Err` when:
/// - `bytes` is empty or an unstructured raw binary,
/// - `fat_slice` is passed for a non-fat binary, is out of range, or is omitted on a multi-slice
///   Fat Mach-O,
/// - `va` is unmapped (including Mach-O `__PAGEZERO`),
/// - `va` lies in an uninitialized BSS tail (`filesz..memsz`), or
/// - `va + patch_len` overflows or extends past the file-backed segment/section (or EOF).
///
/// For universal (Fat) Mach-O images, the returned offset is relative to the start of the full fat
/// container (`slice.offset + inner_offset`), ready for [`PatchOp::offset`].
pub fn resolve_va_to_file_offset(
    bytes: &[u8],
    va: u64,
    patch_len: usize,
    fat_slice: Option<usize>,
) -> Result<u64, LoaderError> {
    if bytes.is_empty() {
        return Err(LoaderError::EmptyInput);
    }
    let len_u64 = patch_len as u64;
    if va.checked_add(len_u64).is_none() {
        return Err(LoaderError::AddressOverflow {
            context: format!("computing patch VA end for {va:#x} + {len_u64:#x}"),
        });
    }
    match detect_format(bytes) {
        BinaryFormat::Elf => {
            if fat_slice.is_some() {
                return Err(LoaderError::Patch(
                    "fat_slice is only valid for Fat/universal Mach-O images".to_string(),
                ));
            }
            resolve_elf_va(bytes, va, len_u64)
        }
        BinaryFormat::Pe => {
            if fat_slice.is_some() {
                return Err(LoaderError::Patch(
                    "fat_slice is only valid for Fat/universal Mach-O images".to_string(),
                ));
            }
            resolve_pe_va(bytes, va, len_u64)
        }
        BinaryFormat::MachO => {
            if is_macho_fat(bytes) {
                let (_is_64, slices) = parse_macho_fat(bytes)?;
                let idx = select_macho_fat_slice(&slices, fat_slice)?;
                let desc = slices[idx];
                let start = usize::try_from(desc.offset).map_err(|_err| {
                    LoaderError::Patch("MachOFat slice offset overflow".to_string())
                })?;
                let end =
                    usize::try_from(desc.offset.saturating_add(desc.size)).map_err(|_err| {
                        LoaderError::Patch("MachOFat slice end overflow".to_string())
                    })?;
                let inner_off = resolve_thin_macho_va(&bytes[start..end], va, len_u64)?;
                desc.offset
                    .checked_add(inner_off)
                    .ok_or_else(|| LoaderError::AddressOverflow {
                        context: format!("adding Fat Mach-O slice {idx} offset"),
                    })
            } else {
                if fat_slice.is_some() {
                    return Err(LoaderError::Patch(
                        "fat_slice specified for a thin (non-fat) Mach-O image".to_string(),
                    ));
                }
                resolve_thin_macho_va(bytes, va, len_u64)
            }
        }
        BinaryFormat::Raw => Err(LoaderError::Patch(format!(
            "cannot resolve virtual address {va:#x} in unstructured raw binary; specify an explicit file offset"
        ))),
        BinaryFormat::Unknown => Err(LoaderError::EmptyInput),
    }
}

fn resolve_elf_va(bytes: &[u8], va: u64, patch_len: u64) -> Result<u64, LoaderError> {
    let tbl = parse_elf_phdr_table(bytes)?;
    let total_len = bytes.len() as u64;
    let mut acc = VaMatchAcc::default();
    for idx in 0..tbl.phnum {
        let (p_type, p_offset, p_vaddr, p_filesz, p_memsz) = read_phdr_bounds(bytes, &tbl, idx)?;
        if p_type != PT_LOAD {
            continue;
        }
        let name = format!("PT_LOAD[{idx}]");
        let region = MappedRegion {
            name: &name,
            vaddr: p_vaddr,
            memsz: p_memsz,
            file_offset: p_offset,
            filesz: p_filesz,
            allow_filesz_gt_memsz: false,
            is_64: tbl.is_64,
        };
        if let Some(res) = match_region(&region, va, patch_len, total_len) {
            acc.record(va, &name, res)?;
        }
    }
    acc.finish(|| format!("virtual address {va:#x} is not mapped in any ELF PT_LOAD segment"))
}

fn resolve_pe_va(bytes: &[u8], va: u64, patch_len: u64) -> Result<u64, LoaderError> {
    let pe_err = |reason: &str| LoaderError::Parse {
        format: BinaryFormat::Pe,
        reason: reason.to_string(),
    };
    if bytes.len() < PE_DOS_HDR_MIN || !bytes.starts_with(b"MZ") {
        return Err(pe_err("missing MZ DOS header"));
    }
    let lfanew = usize::try_from(
        read_u32_le(bytes, PE_LFANEW_OFF).ok_or_else(|| pe_err("truncated e_lfanew"))?,
    )
    .map_err(|_err| pe_err("e_lfanew exceeds usize"))?;
    let pe_hdr = bytes
        .get(lfanew..)
        .ok_or_else(|| pe_err("e_lfanew exceeds file length"))?;
    if pe_hdr.len() < PE_COFF_HDR_LEN || &pe_hdr[..4] != b"PE\0\0" {
        return Err(pe_err("missing PE\\0\\0 signature"));
    }
    let num_sections = usize::from(read_u16_le(pe_hdr, 6).ok_or_else(|| pe_err("num_sections"))?);
    let opt_size = usize::from(read_u16_le(pe_hdr, 20).ok_or_else(|| pe_err("opt_size"))?);
    let opt = pe_hdr
        .get(PE_COFF_HDR_LEN..PE_COFF_HDR_LEN + opt_size)
        .ok_or_else(|| pe_err("truncated OptionalHeader"))?;
    if opt.len() < PE_OPT_MIN_LEN {
        return Err(pe_err("PE OptionalHeader smaller than 68 bytes"));
    }
    let (is_64, image_base) = match read_u16_le(opt, 0) {
        Some(PE_OPT_MAGIC_32) => (
            false,
            u64::from(read_u32_le(opt, 28).ok_or_else(|| pe_err("truncated PE32 ImageBase"))?),
        ),
        Some(PE_OPT_MAGIC_64) => (
            true,
            read_u64_le(opt, 24).ok_or_else(|| pe_err("truncated PE32+ ImageBase"))?,
        ),
        _ => return Err(pe_err("unsupported PE OptionalHeader magic")),
    };
    let size_of_headers =
        u64::from(read_u32_le(opt, 60).ok_or_else(|| pe_err("truncated SizeOfHeaders"))?);

    let sec_table_off = lfanew
        .checked_add(PE_COFF_HDR_LEN)
        .and_then(|v| v.checked_add(opt_size))
        .ok_or_else(|| pe_err("PE section table offset overflow"))?;
    let sec_table_end = num_sections
        .checked_mul(PE_SECTION_HDR_LEN)
        .and_then(|n| sec_table_off.checked_add(n))
        .ok_or_else(|| pe_err("PE section table size overflow"))?;
    if sec_table_end > bytes.len() {
        return Err(pe_err("PE section table extends past EOF"));
    }

    let total_len = bytes.len() as u64;
    let mut acc = VaMatchAcc::default();
    let mut min_sec_rva = u64::MAX;
    for i in 0..num_sections {
        let sb = sec_table_off + i * PE_SECTION_HDR_LEN;
        let raw_name = &bytes[sb..sb + PE_SECTION_NAME_LEN];
        let nul = raw_name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(raw_name.len());
        let name = String::from_utf8_lossy(&raw_name[..nul]);
        let vsize = u64::from(read_u32_le(bytes, sb + 8).unwrap_or(0));
        let rva = u64::from(read_u32_le(bytes, sb + 12).unwrap_or(0));
        let rsize = u64::from(read_u32_le(bytes, sb + 16).unwrap_or(0));
        let rptr = u64::from(read_u32_le(bytes, sb + 20).unwrap_or(0));
        let eff_memsz = if vsize == 0 { rsize } else { vsize };
        if eff_memsz > 0 {
            min_sec_rva = min_sec_rva.min(rva);
        }
        let Some(sec_va) = image_base.checked_add(rva) else {
            return Err(LoaderError::AddressOverflow {
                context: format!("computing PE section `{name}` virtual address"),
            });
        };
        let region = MappedRegion {
            name: &name,
            vaddr: sec_va,
            memsz: eff_memsz,
            file_offset: rptr,
            filesz: rsize,
            allow_filesz_gt_memsz: true,
            is_64,
        };
        if let Some(res) = match_region(&region, va, patch_len, total_len) {
            acc.record(va, &name, res)?;
        }
    }

    let hdr_span = size_of_headers.min(min_sec_rva);
    if hdr_span > 0 {
        let hdr_region = MappedRegion {
            name: "PE headers",
            vaddr: image_base,
            memsz: hdr_span,
            file_offset: 0,
            filesz: hdr_span,
            allow_filesz_gt_memsz: false,
            is_64,
        };
        if let Some(res) = match_region(&hdr_region, va, patch_len, total_len) {
            acc.record(va, "PE headers", res)?;
        }
    }

    acc.finish(|| {
        format!(
            "virtual address {va:#x} is not mapped in any PE section (image_base={image_base:#x})"
        )
    })
}

fn resolve_thin_macho_va(bytes: &[u8], va: u64, patch_len: u64) -> Result<u64, LoaderError> {
    let Some((endian, is_64)) = is_thin_macho_magic(bytes) else {
        return Err(macho_parse_err("expected thin Mach-O 32/64 header"));
    };
    let hdr_len = if is_64 {
        MACHO64_HDR_LEN
    } else {
        MACHO32_HDR_LEN
    };
    if bytes.len() < hdr_len {
        return Err(macho_parse_err("truncated Mach-O header"));
    }
    let ncmds = read_u32_end(bytes, 16, endian).unwrap_or(0);
    let sizeofcmds = usize::try_from(read_u32_end(bytes, 20, endian).unwrap_or(0))
        .map_err(|_err| macho_parse_err("Mach-O sizeofcmds exceeds usize"))?;
    let cmds_end = hdr_len
        .checked_add(sizeofcmds)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| macho_parse_err("Mach-O load commands extend past EOF"))?;

    let total_len = bytes.len() as u64;
    let mut acc = VaMatchAcc::default();
    let mut pos = hdr_len;
    for _ in 0..ncmds {
        if pos
            .checked_add(MACHO_LC_HDR_LEN)
            .is_none_or(|e| e > cmds_end)
        {
            return Err(macho_parse_err("truncated Mach-O load command"));
        }
        let cmd = read_u32_end(bytes, pos, endian).unwrap_or(0);
        let cmdsize = usize::try_from(read_u32_end(bytes, pos + 4, endian).unwrap_or(0))
            .map_err(|_err| macho_parse_err("Mach-O cmdsize exceeds usize"))?;
        let next = pos
            .checked_add(cmdsize)
            .filter(|&e| cmdsize >= MACHO_LC_HDR_LEN && e <= cmds_end)
            .ok_or_else(|| macho_parse_err("invalid Mach-O load command size"))?;

        if (is_64 && cmd == LC_SEGMENT_64) || (!is_64 && cmd == LC_SEGMENT) {
            let min_cmd = if is_64 {
                MACHO_SEG64_MIN_LEN
            } else {
                MACHO_SEG32_MIN_LEN
            };
            if cmdsize < min_cmd {
                return Err(macho_parse_err(format!(
                    "truncated Mach-O segment command ({cmdsize} < {min_cmd})"
                )));
            }
            let raw_name = &bytes[pos + 8..pos + 8 + MACHO_SEGNAME_LEN];
            let nul = raw_name
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(raw_name.len());
            let name = String::from_utf8_lossy(&raw_name[..nul]);
            let (vmaddr, vmsize, fileoff, filesize, maxprot, initprot) = if is_64 {
                (
                    read_u64_end(bytes, pos + 24, endian).unwrap_or(0),
                    read_u64_end(bytes, pos + 32, endian).unwrap_or(0),
                    read_u64_end(bytes, pos + 40, endian).unwrap_or(0),
                    read_u64_end(bytes, pos + 48, endian).unwrap_or(0),
                    read_u32_end(bytes, pos + 56, endian).unwrap_or(0),
                    read_u32_end(bytes, pos + 60, endian).unwrap_or(0),
                )
            } else {
                (
                    u64::from(read_u32_end(bytes, pos + 24, endian).unwrap_or(0)),
                    u64::from(read_u32_end(bytes, pos + 28, endian).unwrap_or(0)),
                    u64::from(read_u32_end(bytes, pos + 32, endian).unwrap_or(0)),
                    u64::from(read_u32_end(bytes, pos + 36, endian).unwrap_or(0)),
                    read_u32_end(bytes, pos + 40, endian).unwrap_or(0),
                    read_u32_end(bytes, pos + 44, endian).unwrap_or(0),
                )
            };
            // `__PAGEZERO` with zero protections is an unmapped guard segment (even if crafted
            // with non-zero `filesize`).
            if name == "__PAGEZERO" && initprot == 0 && maxprot == 0 {
                pos = next;
                continue;
            }
            let region = MappedRegion {
                name: &name,
                vaddr: vmaddr,
                memsz: vmsize,
                file_offset: fileoff,
                filesz: filesize,
                allow_filesz_gt_memsz: false,
                is_64,
            };
            if let Some(res) = match_region(&region, va, patch_len, total_len) {
                acc.record(va, &name, res)?;
            }
        }
        pos = next;
    }
    if pos != cmds_end {
        return Err(macho_parse_err(
            "Mach-O load command sizes do not sum to sizeofcmds",
        ));
    }

    acc.finish(|| format!("virtual address {va:#x} is not mapped in any Mach-O segment"))
}

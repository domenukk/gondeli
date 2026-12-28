// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded unwind and function-start hint discovery: Mach-O `LC_FUNCTION_STARTS`, ARM EHABI
//! `.ARM.exidx`, and PE `.pdata` (x64 and ARM64 `RUNTIME_FUNCTION`).

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    Address, AddressSpaceId, ArchId, Confidence, Endianness, Perms, ProgramTx, Provenance,
    ProvenanceKind, SymbolKind, read_u32_le,
};
use object::LittleEndian as LE;
use object::elf::{SHF_ALLOC, SHF_EXECINSTR, SHT_ARM_EXIDX};
use object::macho::{LC_FUNCTION_STARTS, LC_SEGMENT, LC_SEGMENT_64};
use object::pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION;
use object::read::elf::SectionHeader as _;
use object::read::pe::{ImageNtHeaders, PeFile};
use object::{File, Object, ObjectKind, ObjectSection, SectionFlags};
use serde::{Deserialize, Serialize};

use crate::elf_extra::apply_delta;
use crate::error::LoaderError;
use crate::object_meta::PeSectionIndex;
use crate::patch_ext::{is_thin_macho_magic, thin_macho_min_hdr_len};
use crate::patch_fmt::{read_u32_end, read_u64_end};
use crate::raw::{normalize_code_addr, point_thumb_paint};
use crate::recipe::{BinaryFormat, DiagnosticKind, LoadDiagnostic};

/// Maximum function-start entries decoded from a Mach-O `LC_FUNCTION_STARTS` stream.
pub const MAX_FUNCTION_STARTS: usize = 500_000;

/// Maximum entries decoded from an ELF `.ARM.exidx` section.
pub const MAX_ARM_EXIDX_ENTRIES: usize = 500_000;

/// Maximum `RUNTIME_FUNCTION` entries decoded from a PE `.pdata` directory/section.
pub const MAX_PE_PDATA_ENTRIES: usize = 500_000;

/// ARM EHABI sentinel word indicating a region cannot be unwound (`0x1`).
pub const EXIDX_CANTUNWIND: u32 = 1;

/// Confidence assigned to functions discovered from unwind and `LC_FUNCTION_STARTS` tables (`90%`).
const UNWIND_CONFIDENCE_BPS: u16 = 9_000;
const MAX_META_DIAGNOSTICS: usize = 32;
const MAX_ULEB128_BYTES: usize = 10;
const ULEB128_DATA_MASK: u8 = 0x7f;
const ULEB128_CONT_BIT: u8 = 0x80;
const ULEB128_SHIFT_STEP: u32 = 7;
const ULEB128_LAST_SHIFT: u32 = 63;

const MACHO_LC_HDR_LEN: usize = 8;
const MACHO_LINKEDIT_CMD_LEN: usize = 16;
const MACHO_SEG32_MIN_LEN: usize = 56;
const MACHO_SEG64_MIN_LEN: usize = 72;
const MACHO_SEGNAME_LEN: usize = 16;

const EXIDX_ENTRY_SIZE: usize = 8;
const EXIDX_TOP_BIT: u32 = 0x8000_0000;
const ARM_MIN_INSN_BYTES: u64 = 2;

const PE_PDATA_X64_ENTRY_SIZE: usize = 12;
const PE_PDATA_ARM64_ENTRY_SIZE: usize = 8;
const UNW_FLAG_SHIFT: u8 = 3;
const UNW_FLAG_CHAININFO: u8 = 0x04;
const ARM64_PDATA_FLAG_MASK: u32 = 0x3;
const ARM64_PDATA_FLAG_XDATA: u32 = 0;
const ARM64_PDATA_FLAG_PACKED: u32 = 1;
const ARM64_PDATA_FLAG_FRAGMENT: u32 = 2;
const ARM64_PDATA_PACKED_LEN_SHIFT: u32 = 2;
const ARM64_PDATA_PACKED_LEN_MASK: u32 = 0x7ff;
const ARM64_XDATA_LEN_MASK: u32 = 0x3_ffff;
const ARM64_INSN_BYTES: u64 = 4;
const ARM64_ALIGN_MASK: u32 = 0x3;

fn push_warn(diagnostics: &mut Vec<LoadDiagnostic>, count: &mut usize, msg: impl Into<String>) {
    if *count < MAX_META_DIAGNOSTICS {
        diagnostics.push(LoadDiagnostic::warning(DiagnosticKind::General, None, msg));
        *count += 1;
    }
}

// ---------------------------------------------------------------------------
// 1. Shared function-discovery coverage index
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct AddrSpan {
    start: u64,
    end: u64,
}

/// Parameters for unwind / function-start seeding into [`ProgramTx`].
pub(crate) struct UnwindSeedCtx {
    pub arch: ArchId,
    pub endian: Endianness,
    pub space: AddressSpaceId,
    pub rebase_delta: i128,
}

/// Counts returned by unwind and `LC_FUNCTION_STARTS` seeders.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct UnwindSeedStats {
    pub functions_added: usize,
    pub symbols_added: usize,
}

struct FuncHint {
    addr: Address,
    size: Option<u64>,
    odd_thumb: bool,
}

struct DiscoveryIndex {
    space: AddressSpaceId,
    /// Sorted, non-dominated, **unmerged** executable segment spans (`O(log M)` lookup).
    exec_segments: Vec<AddrSpan>,
    /// Sorted, non-dominated, **unmerged** executable section spans so `.text`'s end is never
    /// widened into an adjacent `.text.startup`.
    exec_sections: Vec<AddrSpan>,
    excluded: BTreeMap<u64, u64>,
    existing_entries: BTreeSet<Address>,
    existing_symbols: BTreeSet<Address>,
    /// Disjoint-merged `(start -> end)` map of sized functions.
    existing_ranges: BTreeMap<u64, u64>,
    /// Disjoint-merged `(start -> end)` map of existing `ContextPaint` ranges (`O(log N)` check).
    painted_ranges: BTreeMap<u64, u64>,
}

fn merged_contains(ranges: &BTreeMap<u64, u64>, addr: u64) -> bool {
    ranges
        .range(..=addr)
        .next_back()
        .is_some_and(|(&_s, &e)| addr < e)
}

fn normalize_unmerged_spans(spans: &mut Vec<AddrSpan>) {
    spans.retain(|s| s.start < s.end);
    spans.sort_unstable_by(|a, b| a.start.cmp(&b.start).then_with(|| b.end.cmp(&a.end)));
    let mut max_end = 0u64;
    let mut first = true;
    spans.retain(|s| {
        if first || s.end > max_end {
            max_end = s.end;
            first = false;
            true
        } else {
            false
        }
    });
}

fn find_span_end(spans: &[AddrSpan], addr: u64) -> Option<u64> {
    let idx = spans.partition_point(|s| s.start <= addr);
    let span = spans.get(idx.checked_sub(1)?)?;
    (addr < span.end).then_some(span.end)
}

fn insert_merged_range(ranges: &mut BTreeMap<u64, u64>, start: u64, end: u64) {
    if start >= end {
        return;
    }
    let mut new_start = start;
    let mut new_end = end;
    if let Some((&prev_s, &prev_e)) = ranges.range(..=start).next_back()
        && prev_e >= start
    {
        new_start = prev_s;
        new_end = new_end.max(prev_e);
    }
    let mut to_remove = Vec::new();
    for (&s, &e) in ranges.range(new_start..=new_end) {
        new_end = new_end.max(e);
        to_remove.push(s);
    }
    for s in to_remove {
        ranges.remove(&s);
    }
    ranges.insert(new_start, new_end);
}

impl DiscoveryIndex {
    fn build(file: &File<'_>, tx: &ProgramTx<'_>, space: AddressSpaceId, delta: i128) -> Self {
        let mut exec_sections = Vec::new();
        let mut excluded = BTreeMap::new();
        for sec in file.sections() {
            if sec.size() == 0 {
                continue;
            }
            let Some(start) = apply_delta(sec.address(), delta) else {
                continue;
            };
            let end = start.saturating_add(sec.size());
            if let Ok(name) = sec.name()
                && is_excluded_stub_section(name)
            {
                insert_merged_range(&mut excluded, start, end);
                continue;
            }
            let is_elf_exec = matches!(
                sec.flags(),
                SectionFlags::Elf { sh_flags }
                    if (sh_flags & u64::from(SHF_ALLOC | SHF_EXECINSTR))
                        == u64::from(SHF_ALLOC | SHF_EXECINSTR)
            );
            if is_elf_exec {
                exec_sections.push(AddrSpan { start, end });
            }
        }
        normalize_unmerged_spans(&mut exec_sections);

        let mut exec_segments = Vec::new();
        let mut existing_entries = BTreeSet::new();
        let mut existing_symbols = BTreeSet::new();
        let mut existing_ranges = BTreeMap::new();
        let mut painted_ranges = BTreeMap::new();
        let snap = tx.snapshot();
        for seg in snap.memory.segments_in_space(space) {
            if seg.perms.contains(Perms::EXECUTE) {
                exec_segments.push(AddrSpan {
                    start: seg.range.start,
                    end: seg.range.end,
                });
            }
        }
        normalize_unmerged_spans(&mut exec_segments);
        for paint in snap.context_paints.values() {
            if paint.range.space == space {
                insert_merged_range(&mut painted_ranges, paint.range.start, paint.range.end);
            }
        }
        for func in snap.functions.values() {
            if func.entry.space != space {
                continue;
            }
            existing_entries.insert(func.entry);
            if let Some(sz) = func.size
                && sz > 0
            {
                insert_merged_range(
                    &mut existing_ranges,
                    func.entry.offset,
                    func.entry.offset.saturating_add(sz),
                );
            }
        }
        for sym in snap.symbols.values() {
            if sym.addr.space != space {
                continue;
            }
            if !matches!(sym.kind, SymbolKind::Section | SymbolKind::Mapping) {
                existing_symbols.insert(sym.addr);
            }
        }
        Self {
            space,
            exec_segments,
            exec_sections,
            excluded,
            existing_entries,
            existing_symbols,
            existing_ranges,
            painted_ranges,
        }
    }

    fn containing_exec_end(&self, addr: u64, require_exec_section: bool) -> Option<u64> {
        if merged_contains(&self.excluded, addr) {
            return None;
        }
        let seg_end = find_span_end(&self.exec_segments, addr)?;
        if require_exec_section && !self.exec_sections.is_empty() {
            let sec_end = find_span_end(&self.exec_sections, addr)?;
            return Some(seg_end.min(sec_end));
        }
        Some(seg_end)
    }

    fn is_occupied(&self, addr: Address) -> bool {
        self.existing_entries.contains(&addr)
            || self.existing_symbols.contains(&addr)
            || merged_contains(&self.existing_ranges, addr.offset)
    }

    fn clamp_size_before_existing(&self, start: u64, size: u64, bound_end: u64) -> Option<u64> {
        if size == 0 || start >= bound_end {
            return None;
        }
        let mut end = start.saturating_add(size).min(bound_end);
        if let Some(next_start) = start.checked_add(1)
            && next_start < end
            && let Some(entry) = self
                .existing_entries
                .range(Address::new(self.space, next_start)..Address::new(self.space, end))
                .next()
        {
            end = entry.offset;
        }
        (end > start).then_some(end - start)
    }

    fn insert_hint(
        &mut self,
        tx: &mut ProgramTx<'_>,
        ctx: &UnwindSeedCtx,
        hint: FuncHint,
        prov: &Provenance,
        stats: &mut UnwindSeedStats,
    ) -> Result<(), LoaderError> {
        self.existing_entries.insert(hint.addr);
        self.existing_symbols.insert(hint.addr);
        if let Some(sz) = hint.size
            && sz > 0
        {
            insert_merged_range(
                &mut self.existing_ranges,
                hint.addr.offset,
                hint.addr.offset.saturating_add(sz),
            );
        }
        let name = format!("sub_{:x}", hint.addr.offset);
        let _sym_id = tx.add_symbol(
            name.clone(),
            hint.addr,
            hint.size.unwrap_or(0),
            SymbolKind::Function,
            None,
            prov.clone(),
        )?;
        let _func_id = tx.add_function(hint.addr, name, hint.size, None, prov.clone())?;
        stats.symbols_added += 1;
        stats.functions_added += 1;
        if hint.odd_thumb
            && !merged_contains(&self.painted_ranges, hint.addr.offset)
            && let Some(paint) = point_thumb_paint(ctx.arch, hint.addr, true, prov.clone())
        {
            insert_merged_range(&mut self.painted_ranges, paint.range.start, paint.range.end);
            tx.put_context_paint(paint)?;
        }
        Ok(())
    }
}

fn is_excluded_stub_section(name: &str) -> bool {
    name == ".plt"
        || name.starts_with(".plt.")
        || name == ".init"
        || name == ".fini"
        || name == "__stubs"
        || name == "__stub_helper"
        || name == "__auth_stubs"
}

// ---------------------------------------------------------------------------
// 2. Mach-O `LC_FUNCTION_STARTS`
// ---------------------------------------------------------------------------

struct MachoHeaderInfo {
    endian: Endianness,
    is_64: bool,
    hdr_len: usize,
}

fn thin_macho_header(bytes: &[u8]) -> Option<MachoHeaderInfo> {
    let (endian, is_64) = is_thin_macho_magic(bytes)?;
    Some(MachoHeaderInfo {
        endian,
        is_64,
        hdr_len: thin_macho_min_hdr_len(is_64),
    })
}

struct FunctionStartsDecoded {
    addrs: Vec<u64>,
    capped: bool,
}

fn decode_uleb128(data: &[u8], pos: &mut usize) -> Result<u64, LoaderError> {
    let mut val = 0u64;
    let mut shift = 0u32;
    for _ in 0..MAX_ULEB128_BYTES {
        let &byte = data.get(*pos).ok_or_else(|| LoaderError::Parse {
            format: BinaryFormat::MachO,
            reason: "truncated ULEB128 in LC_FUNCTION_STARTS".to_string(),
        })?;
        *pos += 1;
        let low = u64::from(byte & ULEB128_DATA_MASK);
        let cont = (byte & ULEB128_CONT_BIT) != 0;
        if shift == ULEB128_LAST_SHIFT && (low > 1 || cont) {
            return Err(LoaderError::AddressOverflow {
                context: "decoding ULEB128 delta in LC_FUNCTION_STARTS".to_string(),
            });
        }
        val |= low << shift;
        if !cont {
            return Ok(val);
        }
        shift += ULEB128_SHIFT_STEP;
    }
    Err(LoaderError::AddressOverflow {
        context: "ULEB128 exceeds 10 bytes in LC_FUNCTION_STARTS".to_string(),
    })
}

fn parse_macho_function_starts_inner(bytes: &[u8]) -> Result<FunctionStartsDecoded, LoaderError> {
    let Some(hdr) = thin_macho_header(bytes) else {
        return Ok(FunctionStartsDecoded {
            addrs: Vec::new(),
            capped: false,
        });
    };
    let merr = |reason: String| LoaderError::Parse {
        format: BinaryFormat::MachO,
        reason,
    };
    if bytes.len() < hdr.hdr_len {
        return Err(merr("truncated Mach-O header".to_string()));
    }
    let ncmds = read_u32_end(bytes, 16, hdr.endian).unwrap_or(0);
    let sizeofcmds = usize::try_from(read_u32_end(bytes, 20, hdr.endian).unwrap_or(0))
        .map_err(|_err| merr("Mach-O sizeofcmds exceeds usize".to_string()))?;
    let cmds_end = hdr
        .hdr_len
        .checked_add(sizeofcmds)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| merr("Mach-O load commands extend past EOF".to_string()))?;

    let mut text_base_zero: Option<u64> = None;
    let mut text_base_any: Option<u64> = None;
    let mut fs_range: Option<AddrSpan> = None;
    let mut pos = hdr.hdr_len;

    for _ in 0..ncmds {
        if pos
            .checked_add(MACHO_LC_HDR_LEN)
            .is_none_or(|e| e > cmds_end)
        {
            return Err(merr("truncated Mach-O load command".to_string()));
        }
        let cmd = read_u32_end(bytes, pos, hdr.endian).unwrap_or(0);
        let cmdsize = usize::try_from(read_u32_end(bytes, pos + 4, hdr.endian).unwrap_or(0))
            .map_err(|_err| merr("Mach-O cmdsize exceeds usize".to_string()))?;
        let next = pos
            .checked_add(cmdsize)
            .filter(|&e| cmdsize >= MACHO_LC_HDR_LEN && e <= cmds_end)
            .ok_or_else(|| merr("invalid Mach-O load command size".to_string()))?;

        if (hdr.is_64 && cmd == LC_SEGMENT_64 && cmdsize >= MACHO_SEG64_MIN_LEN)
            || (!hdr.is_64 && cmd == LC_SEGMENT && cmdsize >= MACHO_SEG32_MIN_LEN)
        {
            let name_raw = &bytes[pos + 8..pos + 8 + MACHO_SEGNAME_LEN];
            let nul = name_raw
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_raw.len());
            if &name_raw[..nul] == b"__TEXT" {
                let (vmaddr, fileoff) = if hdr.is_64 {
                    (
                        read_u64_end(bytes, pos + 24, hdr.endian).unwrap_or(0),
                        read_u64_end(bytes, pos + 40, hdr.endian).unwrap_or(0),
                    )
                } else {
                    (
                        u64::from(read_u32_end(bytes, pos + 24, hdr.endian).unwrap_or(0)),
                        u64::from(read_u32_end(bytes, pos + 32, hdr.endian).unwrap_or(0)),
                    )
                };
                if fileoff == 0 && text_base_zero.is_none() {
                    text_base_zero = Some(vmaddr);
                }
                if text_base_any.is_none() {
                    text_base_any = Some(vmaddr);
                }
            }
        } else if cmd == LC_FUNCTION_STARTS {
            if fs_range.is_some() {
                return Err(merr(
                    "duplicate LC_FUNCTION_STARTS load command".to_string(),
                ));
            }
            if cmdsize < MACHO_LINKEDIT_CMD_LEN {
                return Err(merr("truncated LC_FUNCTION_STARTS command".to_string()));
            }
            let dataoff = u64::from(read_u32_end(bytes, pos + 8, hdr.endian).unwrap_or(0));
            let datasize = u64::from(read_u32_end(bytes, pos + 12, hdr.endian).unwrap_or(0));
            let end =
                dataoff
                    .checked_add(datasize)
                    .ok_or_else(|| LoaderError::AddressOverflow {
                        context: "computing LC_FUNCTION_STARTS end offset".to_string(),
                    })?;
            if end > bytes.len() as u64 {
                return Err(merr(format!(
                    "LC_FUNCTION_STARTS [{dataoff:#x}, {end:#x}) exceeds file length {:#x}",
                    bytes.len()
                )));
            }
            fs_range = Some(AddrSpan {
                start: dataoff,
                end,
            });
        }
        pos = next;
    }

    let Some(range) = fs_range else {
        return Ok(FunctionStartsDecoded {
            addrs: Vec::new(),
            capped: false,
        });
    };
    let start_u = usize::try_from(range.start)
        .map_err(|_err| merr("LC_FUNCTION_STARTS offset exceeds usize".to_string()))?;
    let end_u = usize::try_from(range.end)
        .map_err(|_err| merr("LC_FUNCTION_STARTS end exceeds usize".to_string()))?;
    let stream = &bytes[start_u..end_u];

    let mut cursor_va = text_base_zero.or(text_base_any).unwrap_or(0);
    let mut s_pos = 0usize;
    let mut addrs = Vec::new();
    let mut capped = false;
    while s_pos < stream.len() {
        let delta = decode_uleb128(stream, &mut s_pos)?;
        if delta == 0 {
            break;
        }
        if addrs.len() >= MAX_FUNCTION_STARTS {
            capped = true;
            break;
        }
        cursor_va = cursor_va
            .checked_add(delta)
            .ok_or_else(|| LoaderError::AddressOverflow {
                context: "accumulating LC_FUNCTION_STARTS virtual address".to_string(),
            })?;
        addrs.push(cursor_va);
    }
    Ok(FunctionStartsDecoded { addrs, capped })
}

/// Parse a thin Mach-O `LC_FUNCTION_STARTS` ULEB128 delta stream into absolute virtual addresses
/// (relative to `__TEXT.vmaddr`), stopping at the `0` terminator and capping at
/// [`MAX_FUNCTION_STARTS`].
///
/// Returns an empty `Vec` when no `LC_FUNCTION_STARTS` command is present or `bytes` is not a thin
/// Mach-O image.
pub fn parse_macho_function_starts(bytes: &[u8]) -> Result<Vec<u64>, LoaderError> {
    parse_macho_function_starts_inner(bytes).map(|d| d.addrs)
}

pub(crate) fn discover_macho_function_starts(
    file: &File<'_>,
    bytes: &[u8],
    tx: &mut ProgramTx<'_>,
    ctx: &UnwindSeedCtx,
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> Result<UnwindSeedStats, LoaderError> {
    let mut stats = UnwindSeedStats::default();
    let decoded = match parse_macho_function_starts_inner(bytes) {
        Ok(d) => d,
        Err(err) => {
            diagnostics.push(LoadDiagnostic::warning(
                DiagnosticKind::General,
                None,
                format!("malformed Mach-O LC_FUNCTION_STARTS skipped: {err}"),
            ));
            return Ok(stats);
        }
    };
    if decoded.capped {
        diagnostics.push(LoadDiagnostic::warning(
            DiagnosticKind::General,
            None,
            format!(
                "reached LC_FUNCTION_STARTS limit ({MAX_FUNCTION_STARTS}); remaining entries skipped"
            ),
        ));
    }
    if decoded.addrs.is_empty() {
        return Ok(stats);
    }

    let mut index = DiscoveryIndex::build(file, tx, ctx.space, ctx.rebase_delta);
    if index.exec_segments.is_empty() {
        return Ok(stats);
    }
    let prov = Provenance::new(
        ProvenanceKind::Loader,
        Confidence::new_clamped(UNWIND_CONFIDENCE_BPS),
        0,
        "macho.function_starts",
    )?;
    for raw_va in decoded.addrs {
        let is_arm = matches!(ctx.arch, ArchId::Arm | ArchId::Thumb);
        let odd_thumb = is_arm && (raw_va & 1) != 0;
        let raw_base = if is_arm { raw_va & !1 } else { raw_va };
        let Some(rebased) = apply_delta(raw_base, ctx.rebase_delta) else {
            continue;
        };
        let (norm, _) = normalize_code_addr(ctx.arch, rebased);
        if norm == 0 || index.containing_exec_end(norm, false).is_none() {
            continue;
        }
        let addr = Address::new(ctx.space, norm);
        if index.is_occupied(addr) {
            continue;
        }
        index.insert_hint(
            tx,
            ctx,
            FuncHint {
                addr,
                size: None,
                odd_thumb,
            },
            &prov,
            &mut stats,
        )?;
    }
    Ok(stats)
}

// ---------------------------------------------------------------------------
// 3. ARM EHABI `.ARM.exidx`
// ---------------------------------------------------------------------------

/// Single decoded entry from an ELF `.ARM.exidx` unwind-index table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ArmExidxEntry {
    /// Resolved function-start virtual address (before caller rebasing).
    pub func_va: u64,
    /// `true` when the second word equals [`EXIDX_CANTUNWIND`] (`0x1`).
    pub cant_unwind: bool,
    /// `true` when the second word uses the compact inline encoding (bit 31 set).
    pub is_inline: bool,
    /// Optional byte-size hint derived from the distance to the next ascending entry.
    pub size_hint: Option<u64>,
}

/// Parse raw `.ARM.exidx` section bytes starting at virtual address `section_va`.
///
/// Decodes 8-byte `(prel31_fn_offset, entry)` pairs with sign-extended 31-bit relative offsets,
/// rejecting entries whose reserved bit 31 is set or whose target overflows 32-bit ARM address
/// space, and capping at [`MAX_ARM_EXIDX_ENTRIES`].
#[must_use]
pub fn parse_arm_exidx(data: &[u8], section_va: u64, endian: Endianness) -> Vec<ArmExidxEntry> {
    let mut unused_diags = Vec::new();
    parse_arm_exidx_with_diags(data, section_va, endian, &mut unused_diags)
}

fn parse_arm_exidx_with_diags(
    data: &[u8],
    section_va: u64,
    endian: Endianness,
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> Vec<ArmExidxEntry> {
    let mut warn_count = 0usize;
    if !data.len().is_multiple_of(EXIDX_ENTRY_SIZE) {
        push_warn(
            diagnostics,
            &mut warn_count,
            format!(
                ".ARM.exidx length {} is not a multiple of {EXIDX_ENTRY_SIZE}; ignoring trailing bytes",
                data.len()
            ),
        );
    }
    let total = data.len() / EXIDX_ENTRY_SIZE;
    if total > MAX_ARM_EXIDX_ENTRIES {
        push_warn(
            diagnostics,
            &mut warn_count,
            format!(".ARM.exidx capped at {MAX_ARM_EXIDX_ENTRIES} of {total} entries"),
        );
    }
    let count = total.min(MAX_ARM_EXIDX_ENTRIES);
    let mut entries = Vec::with_capacity(count.min(4_096));

    for idx in 0..count {
        let off = idx * EXIDX_ENTRY_SIZE;
        let Some(word0) = read_u32_end(data, off, endian) else {
            break;
        };
        let Some(word1) = read_u32_end(data, off + 4, endian) else {
            break;
        };
        if (word0 & EXIDX_TOP_BIT) != 0 {
            push_warn(
                diagnostics,
                &mut warn_count,
                format!(".ARM.exidx[{idx}] has reserved bit 31 set in prel31 offset"),
            );
            continue;
        }
        let Some(entry_va) = section_va.checked_add(off as u64) else {
            push_warn(
                diagnostics,
                &mut warn_count,
                format!(".ARM.exidx[{idx}] entry address overflow"),
            );
            break;
        };
        // Sign-extend 31-bit two's-complement offset (bit 30 -> bit 31).
        let rel = ((word0 << 1) as i32) >> 1;
        let target_i128 = i128::from(entry_va) + i128::from(rel);
        if target_i128 <= 0 || target_i128 > i128::from(u32::MAX) {
            push_warn(
                diagnostics,
                &mut warn_count,
                format!(".ARM.exidx[{idx}] prel31 target out of 32-bit range"),
            );
            continue;
        }
        entries.push(ArmExidxEntry {
            func_va: target_i128 as u64,
            cant_unwind: word1 == EXIDX_CANTUNWIND,
            is_inline: (word1 & EXIDX_TOP_BIT) != 0,
            size_hint: None,
        });
    }

    for idx in 0..entries.len() {
        let cur_va = entries[idx].func_va & !1;
        if let Some(next) = entries.get(idx + 1).copied() {
            let next_va = next.func_va & !1;
            if next_va > cur_va {
                entries[idx].size_hint = Some(next_va - cur_va);
            }
        }
    }
    entries
}

struct RawSectionSlice<'a> {
    va: u64,
    data: &'a [u8],
}

fn find_arm_exidx_section<'a>(
    file: &File<'a>,
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> Option<RawSectionSlice<'a>> {
    if let Some(sec) = file.section_by_name(".ARM.exidx") {
        match sec.data() {
            Ok(data) => {
                return Some(RawSectionSlice {
                    va: sec.address(),
                    data,
                });
            }
            Err(err) => {
                diagnostics.push(LoadDiagnostic::warning(
                    DiagnosticKind::General,
                    None,
                    format!("failed to read .ARM.exidx section bytes: {err}"),
                ));
                return None;
            }
        }
    }
    if let File::Elf32(elf) = file {
        let endian = elf.endian();
        for sh in elf.elf_section_table().iter() {
            if sh.sh_type(endian) == SHT_ARM_EXIDX {
                match sh.data(endian, elf.data()) {
                    Ok(data) => {
                        return Some(RawSectionSlice {
                            va: u64::from(sh.sh_addr(endian)),
                            data,
                        });
                    }
                    Err(err) => {
                        diagnostics.push(LoadDiagnostic::warning(
                            DiagnosticKind::General,
                            None,
                            format!("failed to read SHT_ARM_EXIDX section bytes: {err}"),
                        ));
                        return None;
                    }
                }
            }
        }
    }
    None
}

pub(crate) fn discover_arm_exidx_functions(
    file: &File<'_>,
    tx: &mut ProgramTx<'_>,
    ctx: &UnwindSeedCtx,
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> Result<UnwindSeedStats, LoaderError> {
    let mut stats = UnwindSeedStats::default();
    if !matches!(ctx.arch, ArchId::Arm | ArchId::Thumb) || file.kind() == ObjectKind::Relocatable {
        return Ok(stats);
    }
    let Some(sec) = find_arm_exidx_section(file, diagnostics) else {
        return Ok(stats);
    };
    if sec.data.is_empty() {
        return Ok(stats);
    }
    let entries = parse_arm_exidx_with_diags(sec.data, sec.va, ctx.endian, diagnostics);
    if entries.is_empty() {
        return Ok(stats);
    }

    let mut index = DiscoveryIndex::build(file, tx, ctx.space, ctx.rebase_delta);
    if index.exec_segments.is_empty() {
        return Ok(stats);
    }
    let prov = Provenance::new(
        ProvenanceKind::Loader,
        Confidence::new_clamped(UNWIND_CONFIDENCE_BPS),
        0,
        "elf.arm_exidx",
    )?;
    for entry in entries {
        let odd_thumb = (entry.func_va & 1) != 0;
        let Some(rebased) = apply_delta(entry.func_va & !1, ctx.rebase_delta) else {
            continue;
        };
        let (norm, _) = normalize_code_addr(ctx.arch, rebased);
        if norm == 0 {
            continue;
        }
        let Some(bound_end) = index.containing_exec_end(norm, true) else {
            continue;
        };
        if entry.cant_unwind && bound_end.saturating_sub(norm) < ARM_MIN_INSN_BYTES {
            continue;
        }
        let addr = Address::new(ctx.space, norm);
        if index.is_occupied(addr) {
            continue;
        }
        let size = entry
            .size_hint
            .and_then(|sz| index.clamp_size_before_existing(norm, sz, bound_end));
        index.insert_hint(
            tx,
            ctx,
            FuncHint {
                addr,
                size,
                odd_thumb,
            },
            &prov,
            &mut stats,
        )?;
    }
    Ok(stats)
}

// ---------------------------------------------------------------------------
// 4. PE `.pdata` (x64 & ARM64 `RUNTIME_FUNCTION`)
// ---------------------------------------------------------------------------

/// Single decoded PE `.pdata` `RUNTIME_FUNCTION` entry (x64 or ARM64).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PePdataEntry {
    /// Function start RVA (relative to `OptionalHeader.ImageBase`).
    pub begin_rva: u32,
    /// Optional function byte length (always set for x64 and packed ARM64; set for `.xdata` ARM64
    /// when the `.xdata` header is readable).
    pub size: Option<u64>,
    /// Raw `UnwindInfoAddress` (x64) or `UnwindData` (ARM64) field.
    pub unwind_data: u32,
    /// `true` for ARM64 packed fragment entries (`Flag == 2`) or x64 `UNW_FLAG_CHAININFO`.
    pub is_fragment: bool,
}

/// Parse raw x64 PE `.pdata` bytes (12-byte `RUNTIME_FUNCTION` records), capped at
/// [`MAX_PE_PDATA_ENTRIES`].
#[must_use]
pub fn parse_pe_pdata_x64(data: &[u8]) -> Vec<PePdataEntry> {
    let mut unused = Vec::new();
    parse_pe_pdata_x64_inner(data, None, &mut unused)
}

/// Parse raw ARM64 PE `.pdata` bytes (8-byte `RUNTIME_FUNCTION` records), capped at
/// [`MAX_PE_PDATA_ENTRIES`].
#[must_use]
pub fn parse_pe_pdata_arm64(data: &[u8]) -> Vec<PePdataEntry> {
    let mut unused = Vec::new();
    parse_pe_pdata_arm64_inner(data, None, &mut unused)
}

fn parse_pe_pdata_x64_inner(
    data: &[u8],
    sections: Option<&PeSectionIndex<'_>>,
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> Vec<PePdataEntry> {
    let mut warn_count = 0usize;
    if !data.len().is_multiple_of(PE_PDATA_X64_ENTRY_SIZE) {
        push_warn(
            diagnostics,
            &mut warn_count,
            format!(
                "PE x64 .pdata length {} is not a multiple of {PE_PDATA_X64_ENTRY_SIZE}; ignoring trailing bytes",
                data.len()
            ),
        );
    }
    let total = data.len() / PE_PDATA_X64_ENTRY_SIZE;
    if total > MAX_PE_PDATA_ENTRIES {
        push_warn(
            diagnostics,
            &mut warn_count,
            format!("PE .pdata capped at {MAX_PE_PDATA_ENTRIES} of {total} entries"),
        );
    }
    let count = total.min(MAX_PE_PDATA_ENTRIES);
    let mut out = Vec::with_capacity(count.min(4_096));
    for idx in 0..count {
        let off = idx * PE_PDATA_X64_ENTRY_SIZE;
        let begin_rva = read_u32_le(data, off).unwrap_or(0);
        let end_rva = read_u32_le(data, off + 4).unwrap_or(0);
        let unwind_rva = read_u32_le(data, off + 8).unwrap_or(0);
        if begin_rva == 0 && end_rva == 0 && unwind_rva == 0 {
            continue;
        }
        if begin_rva == 0 || end_rva <= begin_rva {
            push_warn(
                diagnostics,
                &mut warn_count,
                format!("PE x64 .pdata[{idx}] has invalid range [{begin_rva:#x}, {end_rva:#x})"),
            );
            continue;
        }
        let is_chained = unwind_rva != 0
            && sections
                .and_then(|s| s.data_at(unwind_rva))
                .and_then(|u| u.first().copied())
                .is_some_and(|b0| ((b0 >> UNW_FLAG_SHIFT) & UNW_FLAG_CHAININFO) != 0);
        out.push(PePdataEntry {
            begin_rva,
            size: Some(u64::from(end_rva - begin_rva)),
            unwind_data: unwind_rva,
            is_fragment: is_chained,
        });
    }
    out
}

fn parse_pe_pdata_arm64_inner(
    data: &[u8],
    sections: Option<&PeSectionIndex<'_>>,
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> Vec<PePdataEntry> {
    let mut warn_count = 0usize;
    if !data.len().is_multiple_of(PE_PDATA_ARM64_ENTRY_SIZE) {
        push_warn(
            diagnostics,
            &mut warn_count,
            format!(
                "PE ARM64 .pdata length {} is not a multiple of {PE_PDATA_ARM64_ENTRY_SIZE}; ignoring trailing bytes",
                data.len()
            ),
        );
    }
    let total = data.len() / PE_PDATA_ARM64_ENTRY_SIZE;
    if total > MAX_PE_PDATA_ENTRIES {
        push_warn(
            diagnostics,
            &mut warn_count,
            format!("PE .pdata capped at {MAX_PE_PDATA_ENTRIES} of {total} entries"),
        );
    }
    let count = total.min(MAX_PE_PDATA_ENTRIES);
    let mut out = Vec::with_capacity(count.min(4_096));
    for idx in 0..count {
        let off = idx * PE_PDATA_ARM64_ENTRY_SIZE;
        let begin_rva = read_u32_le(data, off).unwrap_or(0);
        let unwind_data = read_u32_le(data, off + 4).unwrap_or(0);
        if begin_rva == 0 && unwind_data == 0 {
            continue;
        }
        if begin_rva == 0 || (begin_rva & ARM64_ALIGN_MASK) != 0 {
            push_warn(
                diagnostics,
                &mut warn_count,
                format!("PE ARM64 .pdata[{idx}] has invalid/unaligned begin RVA {begin_rva:#x}"),
            );
            continue;
        }
        let flag = unwind_data & ARM64_PDATA_FLAG_MASK;
        let (size, is_fragment) = match flag {
            ARM64_PDATA_FLAG_XDATA => {
                let sz = if unwind_data != 0 {
                    sections
                        .and_then(|s| s.data_at(unwind_data))
                        .and_then(|xd| read_u32_le(xd, 0))
                        .map(|hdr| u64::from(hdr & ARM64_XDATA_LEN_MASK) * ARM64_INSN_BYTES)
                        .filter(|&n| n > 0)
                } else {
                    None
                };
                (sz, false)
            }
            ARM64_PDATA_FLAG_PACKED | ARM64_PDATA_FLAG_FRAGMENT => {
                let words =
                    (unwind_data >> ARM64_PDATA_PACKED_LEN_SHIFT) & ARM64_PDATA_PACKED_LEN_MASK;
                let sz = (words > 0).then_some(u64::from(words) * ARM64_INSN_BYTES);
                (sz, flag == ARM64_PDATA_FLAG_FRAGMENT)
            }
            _ => {
                push_warn(
                    diagnostics,
                    &mut warn_count,
                    format!("PE ARM64 .pdata[{idx}] uses reserved flag 3"),
                );
                continue;
            }
        };
        out.push(PePdataEntry {
            begin_rva,
            size,
            unwind_data,
            is_fragment,
        });
    }
    out
}

fn locate_pe_pdata<'a, Pe: ImageNtHeaders>(
    pe: &PeFile<'a, Pe, &'a [u8]>,
    file: &File<'a>,
    bytes: &'a [u8],
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> Option<&'a [u8]> {
    if let Some(dir) = pe.data_directory(IMAGE_DIRECTORY_ENTRY_EXCEPTION) {
        let rva = dir.virtual_address.get(LE);
        let size = dir.size.get(LE);
        if rva != 0 && size != 0 {
            let Some(raw) = pe.section_table().pe_data_at(bytes, rva) else {
                diagnostics.push(LoadDiagnostic::warning(
                    DiagnosticKind::General,
                    None,
                    format!("PE exception directory RVA {rva:#x} is not mapped to file data"),
                ));
                return None;
            };
            let take = raw.len().min(usize::try_from(size).unwrap_or(usize::MAX));
            return Some(&raw[..take]);
        }
    }
    let sec = file.section_by_name(".pdata")?;
    match sec.data() {
        Ok(data) => Some(data),
        Err(err) => {
            diagnostics.push(LoadDiagnostic::warning(
                DiagnosticKind::General,
                None,
                format!("failed to read PE .pdata section: {err}"),
            ));
            None
        }
    }
}

pub(crate) fn discover_pe_pdata_functions(
    file: &File<'_>,
    bytes: &[u8],
    tx: &mut ProgramTx<'_>,
    ctx: &UnwindSeedCtx,
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> Result<UnwindSeedStats, LoaderError> {
    let mut stats = UnwindSeedStats::default();
    if !matches!(ctx.arch, ArchId::X86_64 | ArchId::Aarch64) {
        return Ok(stats);
    }
    let (image_base, sections, pdata) = match file {
        File::Pe64(pe) => {
            let Some(data) = locate_pe_pdata(pe, file, bytes, diagnostics) else {
                return Ok(stats);
            };
            (pe.relative_address_base(), pe.section_table(), data)
        }
        File::Pe32(pe) => {
            let Some(data) = locate_pe_pdata(pe, file, bytes, diagnostics) else {
                return Ok(stats);
            };
            (pe.relative_address_base(), pe.section_table(), data)
        }
        _ => return Ok(stats),
    };
    if pdata.is_empty() {
        return Ok(stats);
    }

    let sec_index = PeSectionIndex::build(&sections, bytes);
    let entries = match ctx.arch {
        ArchId::X86_64 => parse_pe_pdata_x64_inner(pdata, Some(&sec_index), diagnostics),
        ArchId::Aarch64 => parse_pe_pdata_arm64_inner(pdata, Some(&sec_index), diagnostics),
        _ => return Ok(stats),
    };
    if entries.is_empty() {
        return Ok(stats);
    }

    let mut index = DiscoveryIndex::build(file, tx, ctx.space, ctx.rebase_delta);
    if index.exec_segments.is_empty() {
        return Ok(stats);
    }
    let prov = Provenance::new(
        ProvenanceKind::Loader,
        Confidence::new_clamped(UNWIND_CONFIDENCE_BPS),
        0,
        "pe.pdata",
    )?;
    for entry in entries {
        if entry.is_fragment {
            continue;
        }
        let Some(raw_va) = image_base.checked_add(u64::from(entry.begin_rva)) else {
            continue;
        };
        let Some(norm) = apply_delta(raw_va, ctx.rebase_delta) else {
            continue;
        };
        if norm == 0 {
            continue;
        }
        let Some(bound_end) = index.containing_exec_end(norm, false) else {
            continue;
        };
        let addr = Address::new(ctx.space, norm);
        if index.is_occupied(addr) {
            continue;
        }
        let size = entry
            .size
            .and_then(|sz| index.clamp_size_before_existing(norm, sz, bound_end));
        index.insert_hint(
            tx,
            ctx,
            FuncHint {
                addr,
                size,
                odd_thumb: false,
            },
            &prov,
            &mut stats,
        )?;
    }
    Ok(stats)
}

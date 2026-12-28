//! `.eh_frame` FDE function discovery and ELF auxiliary-vector extraction.

use std::collections::BTreeSet;

use gimli::{BaseAddresses, CieOrFde, EhFrame, EndianSlice, RunTimeEndian, UnwindSection};
use gndli_core::{
    Address, AddressSpaceId, ArchId, Confidence, Endianness, Perms, ProgramTx, Provenance,
    ProvenanceKind, SymbolKind,
};
use object::elf::{ELFCLASS32, ELFCLASS64, ELFDATA2LSB, ELFDATA2MSB, PT_LOAD, PT_PHDR};
use object::{File, Object, ObjectSection};

use crate::elf_extra::{apply_delta, has_exact_paint};
use crate::error::LoaderError;
use crate::raw::{normalize_code_addr, point_thumb_paint};
use crate::recipe::{DiagnosticKind, ElfAuxvInfo, LoadDiagnostic};

/// Maximum number of `.eh_frame` FDE entries scanned per binary.
pub const MAX_EH_FDES: usize = 500_000;

/// Confidence assigned to functions discovered from `.eh_frame` FDEs (`90.00%`).
pub const EH_FRAME_CONFIDENCE_BPS: u16 = 9_000;

/// Maximum non-fatal diagnostics emitted while scanning `.eh_frame`.
const MAX_EH_DIAGNOSTICS: usize = 32;

/// Parameters controlling `.eh_frame` function discovery.
pub(crate) struct EhFrameCtx {
    pub arch: ArchId,
    pub space: AddressSpaceId,
    pub rebase_delta: i128,
}

/// Counts returned by [`discover_eh_frame_functions`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct EhFrameStats {
    pub functions_added: usize,
    pub symbols_added: usize,
}

/// Discover missing functions from `.eh_frame` (ELF) or `__eh_frame` (Mach-O) FDEs.
///
/// Only inserts functions that:
/// - fall inside a mapped executable segment,
/// - do not fall inside `.plt*` / `__stubs` / `__stub_helper` / `.init` / `.fini`,
/// - are not already covered by an existing function entry or sized function range, and
/// - have a non-zero FDE length.
pub(crate) fn discover_eh_frame_functions(
    file: &File<'_>,
    tx: &mut ProgramTx<'_>,
    ctx: &EhFrameCtx,
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> Result<EhFrameStats, LoaderError> {
    let mut stats = EhFrameStats::default();
    let Some(eh_sec) = file
        .section_by_name(".eh_frame")
        .or_else(|| file.section_by_name("__eh_frame"))
    else {
        return Ok(stats);
    };
    let Ok(eh_data) = eh_sec.data() else {
        diagnostics.push(LoadDiagnostic::warning(
            DiagnosticKind::General,
            None,
            "failed to read .eh_frame section bytes",
        ));
        return Ok(stats);
    };
    if eh_data.is_empty() {
        return Ok(stats);
    }

    let endian = if file.is_little_endian() {
        RunTimeEndian::Little
    } else {
        RunTimeEndian::Big
    };

    let mut bases = BaseAddresses::default().set_eh_frame(eh_sec.address());
    if let Some(text) = file
        .section_by_name(".text")
        .or_else(|| file.section_by_name("__text"))
    {
        bases = bases.set_text(text.address());
    }
    if let Some(got) = file
        .section_by_name(".got.plt")
        .or_else(|| file.section_by_name(".got"))
        .or_else(|| file.section_by_name("__got"))
    {
        bases = bases.set_got(got.address());
    }
    if let Some(hdr) = file.section_by_name(".eh_frame_hdr") {
        bases = bases.set_eh_frame_hdr(hdr.address());
    }

    // Collect excluded stub/section ranges (rebased).
    let mut excluded_ranges: Vec<(u64, u64)> = Vec::new();
    for sec in file.sections() {
        let Ok(name) = sec.name() else {
            continue;
        };
        if is_excluded_section(name)
            && sec.size() > 0
            && let Some(start) = apply_delta(sec.address(), ctx.rebase_delta)
        {
            let end = start.saturating_add(sec.size());
            excluded_ranges.push((start, end));
        }
    }

    // Snapshot existing executable segment ranges and function coverage.
    let mut exec_ranges: Vec<(u64, u64)> = Vec::new();
    let mut existing_entries: BTreeSet<Address> = BTreeSet::new();
    let mut existing_ranges: Vec<(u64, u64)> = Vec::new();
    {
        let snap = tx.snapshot();
        for seg in snap.memory.segments_in_space(ctx.space) {
            if seg.perms.contains(Perms::EXECUTE) {
                exec_ranges.push((seg.range.start, seg.range.end));
            }
        }
        for func in snap.functions.values() {
            if func.entry.space != ctx.space {
                continue;
            }
            existing_entries.insert(func.entry);
            if let Some(sz) = func.size
                && sz > 0
            {
                existing_ranges.push((func.entry.offset, func.entry.offset.saturating_add(sz)));
            }
        }
    }
    if exec_ranges.is_empty() {
        return Ok(stats);
    }

    let eh_frame = EhFrame::new(eh_data, endian);
    let mut entries = eh_frame.entries(&bases);
    let prov = Provenance::new(
        ProvenanceKind::Loader,
        Confidence::new_clamped(EH_FRAME_CONFIDENCE_BPS),
        0,
        "eh_frame",
    )?;
    let mut fde_count = 0usize;
    let mut diag_count = 0usize;

    loop {
        if fde_count >= MAX_EH_FDES {
            push_eh_warn(
                diagnostics,
                &mut diag_count,
                format!("reached .eh_frame FDE limit ({MAX_EH_FDES}); remaining entries skipped"),
            );
            break;
        }
        let item = match entries.next() {
            Ok(Some(entry)) => entry,
            Ok(None) => break,
            Err(err) => {
                push_eh_warn(
                    diagnostics,
                    &mut diag_count,
                    format!("stopped iterating .eh_frame entries: {err}"),
                );
                break;
            }
        };
        let CieOrFde::Fde(partial) = item else {
            continue;
        };
        fde_count += 1;
        let fde = match partial.parse(|_, b, offset| {
            let reader: EhFrame<EndianSlice<'_, RunTimeEndian>> = EhFrame::new(eh_data, endian);
            reader.cie_from_offset(b, offset)
        }) {
            Ok(parsed) => parsed,
            Err(err) => {
                push_eh_warn(
                    diagnostics,
                    &mut diag_count,
                    format!("failed to parse .eh_frame FDE: {err}"),
                );
                continue;
            }
        };

        let raw_start = fde.initial_address();
        let fde_len = fde.len();
        if raw_start == 0 || fde_len == 0 {
            continue;
        }
        let Some(rebased) = apply_delta(raw_start, ctx.rebase_delta) else {
            continue;
        };
        let odd_thumb = matches!(ctx.arch, ArchId::Arm | ArchId::Thumb) && (rebased & 1) != 0;
        let (norm, _) = normalize_code_addr(ctx.arch, rebased);
        if norm == 0 {
            continue;
        }
        if !in_any_range(norm, &exec_ranges) || in_any_range(norm, &excluded_ranges) {
            continue;
        }
        let addr = Address::new(ctx.space, norm);
        if existing_entries.contains(&addr) || in_any_range(norm, &existing_ranges) {
            continue;
        }
        existing_entries.insert(addr);
        existing_ranges.push((norm, norm.saturating_add(fde_len)));

        let name = format!("sub_{norm:x}");
        let _sym_id = tx.add_symbol(
            name.clone(),
            addr,
            fde_len,
            SymbolKind::Function,
            None,
            prov.clone(),
        )?;
        let _func_id = tx.add_function(addr, name, Some(fde_len), None, prov.clone())?;
        stats.symbols_added += 1;
        stats.functions_added += 1;

        if odd_thumb
            && !has_exact_paint(tx, addr)
            && let Some(paint) = point_thumb_paint(ctx.arch, addr, true, prov.clone())
        {
            tx.put_context_paint(paint)?;
        }
    }

    Ok(stats)
}

fn is_excluded_section(name: &str) -> bool {
    name == ".plt"
        || name.starts_with(".plt.")
        || name == ".init"
        || name == ".fini"
        || name == "__stubs"
        || name == "__stub_helper"
        || name == "__auth_stubs"
}

fn in_any_range(addr: u64, ranges: &[(u64, u64)]) -> bool {
    ranges
        .iter()
        .any(|&(start, end)| addr >= start && addr < end)
}

fn push_eh_warn(diagnostics: &mut Vec<LoadDiagnostic>, count: &mut usize, message: String) {
    if *count < MAX_EH_DIAGNOSTICS {
        diagnostics.push(LoadDiagnostic::warning(
            DiagnosticKind::General,
            None,
            message,
        ));
        *count += 1;
    }
}

/// Extract [`ElfAuxvInfo`] directly from validated ELF32/ELF64 headers and program headers.
#[must_use]
pub(crate) fn extract_elf_auxv(
    bytes: &[u8],
    rebase_delta: i128,
    effective_base: u64,
) -> Option<ElfAuxvInfo> {
    if bytes.len() < 52 || !bytes.starts_with(b"\x7fELF") {
        return None;
    }
    let class = bytes[4];
    let endian = match bytes[5] {
        ELFDATA2LSB => Endianness::Little,
        ELFDATA2MSB => Endianness::Big,
        _ => return None,
    };

    let (is_64, raw_entry, e_phoff, e_phentsize, e_phnum) = match class {
        ELFCLASS32 => (
            false,
            u64::from(read_u32(bytes, 24, endian)?),
            u64::from(read_u32(bytes, 28, endian)?),
            u64::from(read_u16(bytes, 42, endian)?),
            u64::from(read_u16(bytes, 44, endian)?),
        ),
        ELFCLASS64 => {
            if bytes.len() < 64 {
                return None;
            }
            (
                true,
                read_u64(bytes, 24, endian)?,
                read_u64(bytes, 32, endian)?,
                u64::from(read_u16(bytes, 54, endian)?),
                u64::from(read_u16(bytes, 56, endian)?),
            )
        }
        _ => return None,
    };

    let entry = apply_delta(raw_entry, rebase_delta).unwrap_or(0);
    let mut raw_phdr_vaddr: Option<u64> = None;
    let mut load_phdr_vaddr: Option<u64> = None;

    if e_phnum > 0 && e_phentsize >= if is_64 { 56 } else { 32 } {
        let phoff = usize::try_from(e_phoff).unwrap_or(usize::MAX);
        let phent = usize::try_from(e_phentsize).unwrap_or(0);
        let count = usize::try_from(e_phnum.min(65_535)).unwrap_or(0);
        for idx in 0..count {
            let Some(base) = idx.checked_mul(phent).and_then(|o| phoff.checked_add(o)) else {
                break;
            };
            let Some(p_type) = read_u32(bytes, base, endian) else {
                break;
            };
            let (p_offset, p_vaddr, p_filesz) = if is_64 {
                (
                    read_u64(bytes, base + 8, endian)?,
                    read_u64(bytes, base + 16, endian)?,
                    read_u64(bytes, base + 32, endian)?,
                )
            } else {
                (
                    u64::from(read_u32(bytes, base + 4, endian)?),
                    u64::from(read_u32(bytes, base + 8, endian)?),
                    u64::from(read_u32(bytes, base + 16, endian)?),
                )
            };
            if p_type == PT_PHDR {
                raw_phdr_vaddr = Some(p_vaddr);
                break;
            }
            if p_type == PT_LOAD
                && load_phdr_vaddr.is_none()
                && e_phoff >= p_offset
                && e_phoff < p_offset.saturating_add(p_filesz)
            {
                load_phdr_vaddr = Some(p_vaddr.saturating_add(e_phoff - p_offset));
            }
        }
    }

    let phdr_vaddr = raw_phdr_vaddr
        .or(load_phdr_vaddr)
        .and_then(|raw| apply_delta(raw, rebase_delta))
        .unwrap_or_else(|| effective_base.saturating_add(e_phoff));

    Some(ElfAuxvInfo {
        phdr_vaddr,
        phent: e_phentsize,
        phnum: e_phnum,
        entry,
        base: effective_base,
    })
}

fn read_u16(bytes: &[u8], off: usize, endian: Endianness) -> Option<u16> {
    let s = bytes.get(off..off.checked_add(2)?)?;
    Some(endian.read_u16([s[0], s[1]]))
}

fn read_u32(bytes: &[u8], off: usize, endian: Endianness) -> Option<u32> {
    let s = bytes.get(off..off.checked_add(4)?)?;
    Some(endian.read_u32([s[0], s[1], s[2], s[3]]))
}

fn read_u64(bytes: &[u8], off: usize, endian: Endianness) -> Option<u64> {
    let s = bytes.get(off..off.checked_add(8)?)?;
    Some(endian.read_u64([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

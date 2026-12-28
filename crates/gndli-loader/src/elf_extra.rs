//! ELF-specific validation, ARM/Thumb mapping symbols (`$a`/`$t`/`$d`), and constructors.

use std::collections::BTreeMap;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, Annotation, ArchId, ContextPaint, Endianness, ProgramTx,
    Provenance, ProvenanceKind, SymbolKind,
};
use object::elf::{ELFCLASS32, ELFCLASS64, ELFDATA2LSB, ELFDATA2MSB, PT_LOAD};

const EI_CLASS: usize = 4;
const EI_DATA: usize = 5;
use object::{File, Object, ObjectSection, ObjectSymbol, SectionIndex, SymbolSection};

use crate::error::LoaderError;
use crate::raw::{normalize_code_addr, point_thumb_paint};
use crate::recipe::{
    ARM_TMODE_ARM, ARM_TMODE_MASK, ARM_TMODE_THUMB, BinaryFormat, DiagnosticKind, LoadDiagnostic,
};

/// Maximum program header entries inspected by raw ELF pre-validation.
const MAX_ELF_PHNUM: usize = 65_535;

/// Maximum `ConstructorNote` diagnostics emitted per binary.
const MAX_CTOR_DIAGNOSTICS: usize = 128;

/// Maximum `MappingNote` diagnostics emitted per binary.
const MAX_MAPPING_DIAGNOSTICS: usize = 128;

/// Validated raw `PT_LOAD` program header metadata extracted directly from the ELF file header.
pub(crate) fn validate_elf_program_headers(bytes: &[u8]) -> Result<(), LoaderError> {
    if bytes.len() < 16 || !bytes.starts_with(b"\x7fELF") {
        return Err(LoaderError::Parse {
            format: BinaryFormat::Elf,
            reason: "ELF header truncated before e_ident".to_string(),
        });
    }
    let class = bytes[EI_CLASS];
    let data = bytes[EI_DATA];
    let le = match data {
        ELFDATA2LSB => true,
        ELFDATA2MSB => false,
        other => {
            return Err(LoaderError::Parse {
                format: BinaryFormat::Elf,
                reason: format!("invalid ELF data encoding {other}"),
            });
        }
    };
    let endian = if le {
        Endianness::Little
    } else {
        Endianness::Big
    };

    let (is_64, e_phoff, e_phentsize, e_phnum) = match class {
        ELFCLASS32 => {
            if bytes.len() < 52 {
                return Err(LoaderError::Parse {
                    format: BinaryFormat::Elf,
                    reason: "ELF32 header truncated (need 52 bytes)".to_string(),
                });
            }
            let phoff = u64::from(read_u32(bytes, 28, endian)?);
            let phentsize = usize::from(read_u16(bytes, 42, endian)?);
            let phnum = usize::from(read_u16(bytes, 44, endian)?);
            (false, phoff, phentsize, phnum)
        }
        ELFCLASS64 => {
            if bytes.len() < 64 {
                return Err(LoaderError::Parse {
                    format: BinaryFormat::Elf,
                    reason: "ELF64 header truncated (need 64 bytes)".to_string(),
                });
            }
            let phoff = read_u64(bytes, 32, endian)?;
            let phentsize = usize::from(read_u16(bytes, 54, endian)?);
            let phnum = usize::from(read_u16(bytes, 56, endian)?);
            (true, phoff, phentsize, phnum)
        }
        other => {
            return Err(LoaderError::Parse {
                format: BinaryFormat::Elf,
                reason: format!("invalid ELF class {other}"),
            });
        }
    };

    if e_phnum == 0 || e_phnum == MAX_ELF_PHNUM {
        return Ok(());
    }
    let min_entsize = if is_64 { 56usize } else { 32usize };
    if e_phentsize < min_entsize {
        return Err(LoaderError::Parse {
            format: BinaryFormat::Elf,
            reason: format!("ELF e_phentsize {e_phentsize} smaller than {min_entsize}"),
        });
    }
    let table_len = (e_phnum as u64)
        .checked_mul(e_phentsize as u64)
        .ok_or_else(|| LoaderError::AddressOverflow {
            context: "computing ELF program header table size".to_string(),
        })?;
    let table_end = e_phoff
        .checked_add(table_len)
        .ok_or_else(|| LoaderError::AddressOverflow {
            context: "computing ELF program header table end".to_string(),
        })?;
    let input_len = bytes.len() as u64;
    if table_end > input_len {
        return Err(LoaderError::Parse {
            format: BinaryFormat::Elf,
            reason: format!(
                "ELF program header table [{e_phoff:#x}, {table_end:#x}) exceeds input length {input_len:#x}"
            ),
        });
    }

    let phoff_usize = usize::try_from(e_phoff).map_err(|_err| LoaderError::AddressOverflow {
        context: "converting ELF e_phoff to host usize".to_string(),
    })?;
    for idx in 0..e_phnum {
        let base = idx
            .checked_mul(e_phentsize)
            .and_then(|off| phoff_usize.checked_add(off))
            .ok_or_else(|| LoaderError::AddressOverflow {
                context: format!("computing ELF program header offset for index {idx}"),
            })?;
        let p_type = read_u32(bytes, base, endian)?;
        if p_type != PT_LOAD {
            continue;
        }
        let name = format!("PT_LOAD[{idx}]");
        let (p_offset, p_filesz, p_memsz) = if is_64 {
            let off = read_u64(bytes, base + 8, endian)?;
            let vaddr = read_u64(bytes, base + 16, endian)?;
            let filesz = read_u64(bytes, base + 32, endian)?;
            let memsz = read_u64(bytes, base + 40, endian)?;
            if vaddr.checked_add(memsz).is_none() {
                return Err(LoaderError::AddressOverflow {
                    context: format!("computing p_vaddr + p_memsz for {name}"),
                });
            }
            (off, filesz, memsz)
        } else {
            let off32 = read_u32(bytes, base + 4, endian)?;
            let vaddr32 = read_u32(bytes, base + 8, endian)?;
            let filesz32 = read_u32(bytes, base + 16, endian)?;
            let memsz32 = read_u32(bytes, base + 20, endian)?;
            if off32.checked_add(filesz32).is_none() {
                return Err(LoaderError::AddressOverflow {
                    context: format!("computing ELF32 p_offset + p_filesz for {name}"),
                });
            }
            // Reject file-backed ELF32 segments whose virtual span wraps past 2^32.
            // Pure virtual BSS segments (`p_filesz == 0`) are permitted past 2^32 and clamped
            // cleanly to `1u64 << 32` with a warning during segment collection (common on 32-bit
            // embedded/DSP firmware ELFs with high-VA BSS regions).
            let end64 = u64::from(vaddr32) + u64::from(memsz32);
            if filesz32 > 0 && end64 > (1u64 << 32) {
                return Err(LoaderError::AddressOverflow {
                    context: format!("computing ELF32 p_vaddr + p_memsz for {name}"),
                });
            }
            (u64::from(off32), u64::from(filesz32), u64::from(memsz32))
        };
        if p_filesz > p_memsz {
            return Err(LoaderError::MalformedSegment {
                name,
                reason: format!("p_filesz ({p_filesz:#x}) exceeds p_memsz ({p_memsz:#x})"),
            });
        }
        let file_end =
            p_offset
                .checked_add(p_filesz)
                .ok_or_else(|| LoaderError::AddressOverflow {
                    context: format!("computing p_offset + p_filesz for {name}"),
                })?;
        if p_filesz > 0 && file_end > input_len {
            return Err(LoaderError::TruncatedSegment {
                name,
                offset: p_offset,
                end: file_end,
                input_len,
            });
        }
    }
    Ok(())
}

fn read_u16(bytes: &[u8], offset: usize, endian: Endianness) -> Result<u16, LoaderError> {
    let end = offset
        .checked_add(2)
        .ok_or_else(|| LoaderError::AddressOverflow {
            context: format!("reading u16 at offset {offset:#x}"),
        })?;
    let slice = bytes.get(offset..end).ok_or_else(|| LoaderError::Parse {
        format: BinaryFormat::Elf,
        reason: format!("truncated u16 at offset {offset:#x}"),
    })?;
    Ok(endian.read_u16([slice[0], slice[1]]))
}

fn read_u32(bytes: &[u8], offset: usize, endian: Endianness) -> Result<u32, LoaderError> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| LoaderError::AddressOverflow {
            context: format!("reading u32 at offset {offset:#x}"),
        })?;
    let slice = bytes.get(offset..end).ok_or_else(|| LoaderError::Parse {
        format: BinaryFormat::Elf,
        reason: format!("truncated u32 at offset {offset:#x}"),
    })?;
    Ok(endian.read_u32([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64(bytes: &[u8], offset: usize, endian: Endianness) -> Result<u64, LoaderError> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| LoaderError::AddressOverflow {
            context: format!("reading u64 at offset {offset:#x}"),
        })?;
    let slice = bytes.get(offset..end).ok_or_else(|| LoaderError::Parse {
        format: BinaryFormat::Elf,
        reason: format!("truncated u64 at offset {offset:#x}"),
    })?;
    Ok(endian.read_u64([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

/// Classification of an ARM/AArch64 ELF mapping symbol (`$a`, `$t`, `$x`, `$d`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ArmMappingKind {
    /// ARM (A32) instruction region (`$a` or `$a.*`).
    Arm,
    /// Thumb / Thumb-2 (T32) instruction region (`$t` or `$t.*`).
    Thumb,
    /// AArch64 (A64) instruction region (`$x` or `$x.*`).
    A64,
    /// Data island / literal pool (`$d` or `$d.*`).
    Data,
}

/// Classify an ELF symbol name as an ARM/AArch64 mapping symbol for `arch`.
///
/// Recognizes `$a`/`$t`/`$d` (and `.*` suffixes) for ARM/Thumb, and `$x`/`$d` (and `.*` suffixes)
/// for AArch64.
pub(crate) fn classify_mapping_symbol_for_arch(arch: ArchId, name: &str) -> Option<ArmMappingKind> {
    let kind = if name == "$a" || name.starts_with("$a.") {
        ArmMappingKind::Arm
    } else if name == "$t" || name.starts_with("$t.") {
        ArmMappingKind::Thumb
    } else if name == "$x" || name.starts_with("$x.") {
        ArmMappingKind::A64
    } else if name == "$d" || name.starts_with("$d.") {
        ArmMappingKind::Data
    } else {
        return None;
    };
    match arch {
        ArchId::Arm | ArchId::Thumb => {
            matches!(
                kind,
                ArmMappingKind::Arm | ArmMappingKind::Thumb | ArmMappingKind::Data
            )
        }
        ArchId::Aarch64 => matches!(kind, ArmMappingKind::A64 | ArmMappingKind::Data),
        _ => false,
    }
    .then_some(kind)
}

/// Collect per-section ARM/Thumb/AArch64 mapping symbols and emit `ContextPaint` ranges (for
/// ARM/Thumb `$t`/`$a`) and `loader.arm_mapping` annotations (for `$d` and AArch64 `$x`) into
/// `tx`.
pub(crate) fn emit_arm_mapping_paints(
    file: &File<'_>,
    arch: ArchId,
    space: AddressSpaceId,
    rebase_delta: i128,
    section_offsets: &BTreeMap<usize, i128>,
    tx: &mut ProgramTx<'_>,
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> Result<(), LoaderError> {
    if !matches!(arch, ArchId::Arm | ArchId::Thumb | ArchId::Aarch64) {
        return Ok(());
    }

    let mut per_section: BTreeMap<usize, Vec<(u64, ArmMappingKind)>> = BTreeMap::new();
    let mut map_diags = 0usize;
    for sym in file.symbols() {
        let Ok(name) = sym.name() else {
            continue;
        };
        let Some(kind) = classify_mapping_symbol_for_arch(arch, name) else {
            continue;
        };
        let SymbolSection::Section(sec_idx) = sym.section() else {
            continue;
        };
        let sec_delta = section_offsets.get(&sec_idx.0).copied().unwrap_or(0);
        let Some(total_delta) = rebase_delta.checked_add(sec_delta) else {
            continue;
        };
        let Some(rebased) = apply_delta(sym.address(), total_delta) else {
            if map_diags < MAX_MAPPING_DIAGNOSTICS {
                diagnostics.push(LoadDiagnostic::warning(
                    DiagnosticKind::MappingNote,
                    None,
                    format!("ARM mapping symbol `{name}` overflowed during rebase"),
                ));
                map_diags += 1;
            }
            continue;
        };
        let (norm, _is_thumb) = normalize_code_addr(arch, rebased);
        per_section.entry(sec_idx.0).or_default().push((norm, kind));
    }

    let prov = Provenance::certain(ProvenanceKind::Loader, "elf.arm_mapping");
    for (sec_raw, mut markers) in per_section {
        let Ok(section) = file.section_by_index(SectionIndex(sec_raw)) else {
            continue;
        };
        if section.size() == 0 {
            continue;
        }
        let sec_delta = section_offsets.get(&sec_raw).copied().unwrap_or(0);
        let Some(total_delta) = rebase_delta.checked_add(sec_delta) else {
            continue;
        };
        let Some(sec_start) = apply_delta(section.address(), total_delta) else {
            continue;
        };
        let Some(sec_end) = sec_start.checked_add(section.size()) else {
            continue;
        };

        markers.sort();
        // Keep the last marker for duplicate addresses (deterministic via sorted `ArmMappingKind`).
        let mut deduped: Vec<(u64, ArmMappingKind)> = Vec::with_capacity(markers.len());
        for (addr, kind) in markers {
            if addr < sec_start || addr >= sec_end {
                continue;
            }
            if let Some(last) = deduped.last_mut()
                && last.0 == addr
            {
                last.1 = kind;
            } else {
                deduped.push((addr, kind));
            }
        }

        for idx in 0..deduped.len() {
            let (start, kind) = deduped[idx];
            let end = deduped
                .get(idx + 1)
                .map_or(sec_end, |&(next_addr, _)| next_addr)
                .min(sec_end);
            if start >= end {
                continue;
            }
            let range = AddrRange::new(space, start, end)?;
            match kind {
                ArmMappingKind::Thumb => {
                    tx.put_context_paint(ContextPaint {
                        range,
                        mask: ARM_TMODE_MASK,
                        value: ARM_TMODE_THUMB,
                        provenance: prov.clone(),
                    })?;
                }
                ArmMappingKind::Arm => {
                    tx.put_context_paint(ContextPaint {
                        range,
                        mask: ARM_TMODE_MASK,
                        value: ARM_TMODE_ARM,
                        provenance: prov.clone(),
                    })?;
                }
                ArmMappingKind::A64 => {
                    tx.put_annotation(Annotation {
                        addr: Address::new(space, start),
                        key: "loader.arm_mapping".to_string(),
                        text: format!("$x:{end:#x}"),
                        provenance: prov.clone(),
                    })?;
                }
                ArmMappingKind::Data => {
                    tx.put_annotation(Annotation {
                        addr: Address::new(space, start),
                        key: "loader.arm_mapping".to_string(),
                        text: format!("$d:{end:#x}"),
                        provenance: prov.clone(),
                    })?;
                }
            }
        }
    }
    Ok(())
}

/// Parameters for [`extract_constructors`].
pub(crate) struct CtorExtractCtx<'a> {
    pub arch: ArchId,
    pub endian: Endianness,
    pub ptr_bytes: u8,
    pub space: AddressSpaceId,
    pub rebase_delta: i128,
    pub section_offsets: &'a BTreeMap<usize, i128>,
}

fn push_ctor_note(
    diagnostics: &mut Vec<LoadDiagnostic>,
    count: &mut usize,
    addr: Option<Address>,
    message: String,
) {
    if *count < MAX_CTOR_DIAGNOSTICS {
        diagnostics.push(LoadDiagnostic::note(
            DiagnosticKind::ConstructorNote,
            addr,
            message,
        ));
        *count += 1;
    }
}

/// Extract constructor function pointers from `.preinit_array`, `.init_array` (ELF), reading from
/// the already-mapped and relative-relocated memory image so `RELA` targets and PIE rebasing are
/// reflected accurately.
pub(crate) fn extract_constructors(
    file: &File<'_>,
    ctx: &CtorExtractCtx<'_>,
    tx: &mut ProgramTx<'_>,
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> Result<(Vec<Address>, usize, usize), LoaderError> {
    let arch = ctx.arch;
    let endian = ctx.endian;
    let ptr_bytes = ctx.ptr_bytes;
    let space = ctx.space;
    let rebase_delta = ctx.rebase_delta;
    let mut constructors = Vec::new();
    let mut syms_added = 0usize;
    let mut funcs_added = 0usize;
    let mut ctor_diags = 0usize;
    let prov = Provenance::certain(ProvenanceKind::Loader, "elf.init_array");
    let step = usize::from(ptr_bytes);
    if step != 4 && step != 8 {
        return Ok((constructors, syms_added, funcs_added));
    }

    let mut ctor_sections: Vec<(u8, u64, u64, String)> = Vec::new();
    for section in file.sections() {
        let Ok(name) = section.name() else {
            continue;
        };
        let priority = if name == ".preinit_array" || name.starts_with(".preinit_array.") {
            0u8
        } else if name == ".init_array" || name.starts_with(".init_array.") {
            1u8
        } else {
            continue;
        };
        if section.size() == 0 {
            continue;
        }
        let sec_delta = ctx
            .section_offsets
            .get(&section.index().0)
            .copied()
            .unwrap_or(0);
        let Some(total_delta) = rebase_delta.checked_add(sec_delta) else {
            continue;
        };
        let Some(start) = apply_delta(section.address(), total_delta) else {
            continue;
        };
        // Bound constructor section size to a reasonable cap (4 MiB).
        let size = section.size().min(4 * 1024 * 1024);
        ctor_sections.push((priority, start, size, name.to_string()));
    }
    ctor_sections.sort();

    let step_u64 = step as u64;
    for (_prio, start, size, sec_name) in ctor_sections {
        let count = (size / step_u64) as usize;
        for idx in 0..count {
            let Some(byte_off) = (idx as u64).checked_mul(step_u64) else {
                break;
            };
            let Some(slot_off) = start.checked_add(byte_off) else {
                push_ctor_note(
                    diagnostics,
                    &mut ctor_diags,
                    None,
                    format!("constructor section `{sec_name}` overflows address space"),
                );
                break;
            };
            let slot_addr = Address::new(space, slot_off);
            let Some(seg) = tx.snapshot().memory.segment_at(slot_addr) else {
                push_ctor_note(
                    diagnostics,
                    &mut ctor_diags,
                    Some(slot_addr),
                    format!("constructor section `{sec_name}` hits unmapped memory"),
                );
                break;
            };
            let rel_in_seg = slot_off.saturating_sub(seg.range.start);
            if rel_in_seg >= seg.initialized_len.saturating_add(64 * 1024) {
                break;
            }
            let raw_ptr = match step {
                4 => tx
                    .snapshot()
                    .memory
                    .read_u32(slot_addr, endian)
                    .map(u64::from),
                8 => tx.snapshot().memory.read_u64(slot_addr, endian),
                _ => continue,
            };
            let Ok(raw_ptr) = raw_ptr else {
                push_ctor_note(
                    diagnostics,
                    &mut ctor_diags,
                    Some(slot_addr),
                    format!("constructor slot in `{sec_name}` is unreadable"),
                );
                break;
            };
            let sentinel = if step == 4 {
                u64::from(u32::MAX)
            } else {
                u64::MAX
            };
            if raw_ptr == 0 || raw_ptr == sentinel {
                continue;
            }
            let (norm, is_thumb) = normalize_code_addr(arch, raw_ptr);
            let target = Address::new(space, norm);
            if tx.snapshot().memory.segment_at(target).is_none() {
                push_ctor_note(
                    diagnostics,
                    &mut ctor_diags,
                    Some(target),
                    format!("constructor pointer {raw_ptr:#x} from `{sec_name}` is unmapped"),
                );
                continue;
            }
            if !constructors.contains(&target) {
                constructors.push(target);
            }
            tx.put_annotation(Annotation {
                addr: target,
                key: "loader.constructor".to_string(),
                text: format!("{sec_name}[{idx}]"),
                provenance: prov.clone(),
            })?;
            let has_func = tx.snapshot().functions.values().any(|f| f.entry == target);
            if !has_func {
                let label = format!("init_{norm:x}");
                let _sym_id = tx.add_symbol(
                    label.clone(),
                    target,
                    0,
                    SymbolKind::Function,
                    None,
                    prov.clone(),
                )?;
                let _func_id = tx.add_function(target, label, None, None, prov.clone())?;
                syms_added += 1;
                funcs_added += 1;
            }
            if is_thumb
                && !has_exact_paint(tx, target)
                && let Some(paint) = point_thumb_paint(arch, target, true, prov.clone())
            {
                tx.put_context_paint(paint)?;
            }
        }
    }

    Ok((constructors, syms_added, funcs_added))
}

pub(crate) fn has_exact_paint(tx: &ProgramTx<'_>, addr: Address) -> bool {
    tx.snapshot()
        .context_paints
        .values()
        .any(|p| p.range.contains(addr))
}

/// Validate Mach-O header length, `ncmds`, and `sizeofcmds` bounds so truncated load-command
/// tables fail eagerly instead of being accepted as empty Mach-O files.
pub(crate) fn validate_macho_header(bytes: &[u8]) -> Result<(), LoaderError> {
    let Some(magic_slice) = bytes.get(0..4) else {
        return Err(LoaderError::Parse {
            format: BinaryFormat::MachO,
            reason: "Mach-O header truncated before magic".to_string(),
        });
    };
    let magic = u32::from_be_bytes([
        magic_slice[0],
        magic_slice[1],
        magic_slice[2],
        magic_slice[3],
    ]);
    let (hdr_len, endian) = match magic {
        0xfeed_face => (28usize, Endianness::Big),
        0xcefa_edfe => (28usize, Endianness::Little),
        0xfeed_facf => (32usize, Endianness::Big),
        0xcffa_edfe => (32usize, Endianness::Little),
        _ => return Ok(()),
    };
    if bytes.len() < hdr_len {
        return Err(LoaderError::Parse {
            format: BinaryFormat::MachO,
            reason: format!("Mach-O header truncated (need {hdr_len} bytes)"),
        });
    }
    let ncmds = u64::from(endian.read_u32([bytes[16], bytes[17], bytes[18], bytes[19]]));
    let sizeofcmds = u64::from(endian.read_u32([bytes[20], bytes[21], bytes[22], bytes[23]]));
    let cmds_end =
        (hdr_len as u64)
            .checked_add(sizeofcmds)
            .ok_or_else(|| LoaderError::AddressOverflow {
                context: "computing Mach-O load-command table end".to_string(),
            })?;
    if cmds_end > bytes.len() as u64 {
        return Err(LoaderError::Parse {
            format: BinaryFormat::MachO,
            reason: format!(
                "Mach-O load commands [{hdr_len:#x}, {cmds_end:#x}) exceed input length {:#x}",
                bytes.len()
            ),
        });
    }
    if ncmds.saturating_mul(8) > sizeofcmds {
        return Err(LoaderError::Parse {
            format: BinaryFormat::MachO,
            reason: format!("Mach-O ncmds ({ncmds}) exceeds sizeofcmds ({sizeofcmds})"),
        });
    }
    Ok(())
}

pub(crate) fn apply_delta(raw: u64, delta: i128) -> Option<u64> {
    let shifted = i128::from(raw).checked_add(delta)?;
    if shifted >= 0 && shifted <= i128::from(u64::MAX) {
        Some(shifted as u64)
    } else {
        None
    }
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Relocation import and `R_*_RELATIVE` / `ET_REL` static relocation patching for `object_load`.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Address, ArchId, Endianness, ProgramTx, Provenance, Relocation, SymbolId};
use object::elf::{
    R_386_RELATIVE, R_AARCH64_ABS64, R_AARCH64_PREL32, R_AARCH64_RELATIVE, R_ARM_ABS32,
    R_ARM_REL32, R_ARM_RELATIVE, R_RISCV_32, R_RISCV_64, R_RISCV_RELATIVE, R_X86_64_32,
    R_X86_64_32S, R_X86_64_64, R_X86_64_PC32, R_X86_64_PLT32, R_X86_64_RELATIVE, SHF_ALLOC,
};
use object::{
    Architecture, File, Object, ObjectKind, ObjectSection, ObjectSymbol, Relocation as ObjReloc,
    RelocationFlags, RelocationKind, RelocationTarget, SectionFlags, SymbolIndex,
    SymbolKind as ObjSymKind, SymbolSection,
};

use crate::elf_extra::apply_delta;
use crate::error::LoaderError;
use crate::object_load::LoadContext;
use crate::recipe::{BinaryFormat, DiagnosticKind, LoadDiagnostic};

/// Maximum `UnsupportedRelocation` warnings emitted in non-strict mode.
const MAX_RELOC_DIAGNOSTICS: usize = 128;

/// Maximum slack past `initialized_len` tolerated for `R_*_RELATIVE` slots.
const RELATIVE_RELOC_BSS_SLACK: u64 = 64 * 1024;

/// Record relocations and apply relative base relocations to mapped memory.
pub(crate) struct RelocTables<'a> {
    pub static_map: &'a BTreeMap<usize, SymbolId>,
    pub dyn_map: &'a BTreeMap<usize, SymbolId>,
    pub strict: bool,
}

pub(crate) fn import_relocations(
    file: &File<'_>,
    ctx: &LoadContext,
    tables: &RelocTables<'_>,
    prov: &Provenance,
    tx: &mut ProgramTx<'_>,
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> Result<usize, LoaderError> {
    let mut recorded: BTreeSet<(Address, String)> = BTreeSet::new();
    let mut applied_slots: BTreeSet<Address> = BTreeSet::new();
    let obj_arch = file.architecture();
    let is_elf_relocatable =
        ctx.format == BinaryFormat::Elf && file.kind() == ObjectKind::Relocatable;

    let mut reloc_diags = 0usize;
    let mut tracker = RelocTracker {
        recorded: &mut recorded,
        applied_slots: &mut applied_slots,
        diagnostics,
        diag_count: &mut reloc_diags,
    };

    if let Some(dyn_relocs) = file.dynamic_relocations() {
        for (raw_offset, reloc) in dyn_relocs {
            process_one_reloc(
                RelocItem {
                    file,
                    obj_arch,
                    raw_offset,
                    extra_delta: 0,
                    reloc: &reloc,
                    is_dynamic: true,
                    apply_static: false,
                    section_size: None,
                },
                ctx,
                tables,
                prov,
                tx,
                &mut tracker,
            )?;
        }
    }

    for section in file.sections() {
        let sec_delta = ctx
            .section_offsets
            .get(&section.index().0)
            .copied()
            .unwrap_or(0);
        let extra_delta = if is_elf_relocatable {
            sec_delta.saturating_add(i128::from(section.address()))
        } else {
            sec_delta
        };
        let is_alloc = matches!(
            section.flags(),
            SectionFlags::Elf { sh_flags } if (sh_flags & u64::from(SHF_ALLOC)) != 0
        );
        let apply_static = is_elf_relocatable && is_alloc;
        for (raw_offset, reloc) in section.relocations() {
            process_one_reloc(
                RelocItem {
                    file,
                    obj_arch,
                    raw_offset,
                    extra_delta,
                    reloc: &reloc,
                    is_dynamic: false,
                    apply_static,
                    section_size: Some(section.size()),
                },
                ctx,
                tables,
                prov,
                tx,
                &mut tracker,
            )?;
        }
    }

    Ok(recorded.len())
}

struct RelocItem<'a> {
    file: &'a File<'a>,
    obj_arch: Architecture,
    raw_offset: u64,
    extra_delta: i128,
    reloc: &'a ObjReloc,
    is_dynamic: bool,
    apply_static: bool,
    section_size: Option<u64>,
}

struct RelocTracker<'a> {
    recorded: &'a mut BTreeSet<(Address, String)>,
    applied_slots: &'a mut BTreeSet<Address>,
    diagnostics: &'a mut Vec<LoadDiagnostic>,
    diag_count: &'a mut usize,
}

fn process_one_reloc(
    item: RelocItem<'_>,
    ctx: &LoadContext,
    tables: &RelocTables<'_>,
    prov: &Provenance,
    tx: &mut ProgramTx<'_>,
    tracker: &mut RelocTracker<'_>,
) -> Result<(), LoaderError> {
    let RelocItem {
        file,
        obj_arch,
        raw_offset,
        extra_delta,
        reloc,
        is_dynamic,
        apply_static,
        section_size,
    } = item;
    let kind_str = format_reloc_kind(reloc, obj_arch);
    let Some(rebased_off) = ctx
        .rebase_delta
        .checked_add(extra_delta)
        .and_then(|delta| apply_delta(raw_offset, delta))
    else {
        return handle_reloc_issue(
            tables.strict,
            Address::new(ctx.space, raw_offset),
            kind_str,
            "relocation offset overflowed during rebase".to_string(),
            tracker.diagnostics,
            tracker.diag_count,
        );
    };
    let addr = Address::new(ctx.space, rebased_off);
    let size_bytes = reloc.size().div_ceil(8);
    let target_symbol = match reloc.target() {
        RelocationTarget::Symbol(SymbolIndex(idx)) => {
            if is_dynamic {
                tables.dyn_map.get(&idx).copied()
            } else {
                tables.static_map.get(&idx).copied()
            }
        }
        _ => None,
    };

    let is_elf_rel = is_elf_relative_reloc(obj_arch, reloc.flags());
    let mut target_addr: Option<Address> = None;

    if is_elf_rel {
        let rel_width = u64::from(ctx.ptr_bytes);
        if apply_static
            && section_size
                .is_none_or(|sz| raw_offset.checked_add(rel_width).is_none_or(|e| e > sz))
        {
            handle_reloc_issue(
                tables.strict,
                addr,
                kind_str.clone(),
                format!(
                    "ET_REL relocation [{raw_offset:#x}, +{rel_width}) exceeds target section size {:#x}",
                    section_size.unwrap_or(0)
                ),
                tracker.diagnostics,
                tracker.diag_count,
            )?;
        } else if tracker.applied_slots.insert(addr) {
            match compute_and_apply_relative(
                tx,
                addr,
                ctx.endian,
                ctx.ptr_bytes,
                ctx.rebase_delta,
                reloc,
            ) {
                Ok(resolved) => target_addr = Some(resolved),
                Err(reason) => {
                    handle_reloc_issue(
                        tables.strict,
                        addr,
                        kind_str.clone(),
                        reason,
                        tracker.diagnostics,
                        tracker.diag_count,
                    )?;
                }
            }
        }
    } else if apply_static
        && let Some(static_kind) = classify_elf_static_reloc(obj_arch, reloc.flags())
    {
        let width = static_kind.width_bytes();
        if section_size.is_none_or(|sz| raw_offset.checked_add(width).is_none_or(|e| e > sz)) {
            handle_reloc_issue(
                tables.strict,
                addr,
                kind_str.clone(),
                format!(
                    "ET_REL relocation [{raw_offset:#x}, +{width}) exceeds target section size {:#x}",
                    section_size.unwrap_or(0)
                ),
                tracker.diagnostics,
                tracker.diag_count,
            )?;
        } else if tracker.applied_slots.insert(addr) {
            match compute_and_apply_static(tx, file, ctx, addr, static_kind, reloc) {
                Ok(resolved) => target_addr = resolved,
                Err(reason) => {
                    handle_reloc_issue(
                        tables.strict,
                        addr,
                        kind_str.clone(),
                        reason,
                        tracker.diagnostics,
                        tracker.diag_count,
                    )?;
                }
            }
        }
    } else if matches!(reloc.kind(), RelocationKind::Unknown) && !is_known_reloc_flag(reloc.flags())
    {
        handle_reloc_issue(
            tables.strict,
            addr,
            kind_str.clone(),
            "unrecognized relocation kind".to_string(),
            tracker.diagnostics,
            tracker.diag_count,
        )?;
    }

    if tracker.recorded.insert((addr, kind_str.clone())) {
        tx.put_relocation(Relocation {
            addr,
            size: if size_bytes == 0 {
                ctx.ptr_bytes
            } else {
                size_bytes
            },
            kind: kind_str,
            target_symbol,
            target_addr,
            addend: reloc.addend(),
            provenance: prov.clone(),
        })?;
    }
    Ok(())
}

fn compute_and_apply_relative(
    tx: &mut ProgramTx<'_>,
    addr: Address,
    endian: Endianness,
    ptr_bytes: u8,
    rebase_delta: i128,
    reloc: &ObjReloc,
) -> Result<Address, String> {
    let Some(seg) = tx.snapshot().memory.segment_at(addr) else {
        return Err(format!("relative relocation address {addr} is unmapped"));
    };
    let rel_off = addr.offset.saturating_sub(seg.range.start);
    let end_off = rel_off.saturating_add(u64::from(ptr_bytes));
    if end_off > seg.initialized_len.saturating_add(RELATIVE_RELOC_BSS_SLACK) {
        return Err(format!(
            "relative relocation at {addr} lies too far past initialized segment bytes"
        ));
    }

    let base_val: i128 = if reloc.has_implicit_addend() {
        let in_place = match ptr_bytes {
            4 => tx
                .snapshot()
                .memory
                .read_u32(addr, endian)
                .map(u64::from)
                .map_err(|err| format!("cannot read implicit 32-bit addend: {err}"))?,
            8 => tx
                .snapshot()
                .memory
                .read_u64(addr, endian)
                .map_err(|err| format!("cannot read implicit 64-bit addend: {err}"))?,
            other => {
                return Err(format!(
                    "unsupported pointer width {other} for relative reloc"
                ));
            }
        };
        i128::from(in_place)
    } else {
        i128::from(reloc.addend())
    };
    let shifted = base_val
        .checked_add(rebase_delta)
        .ok_or_else(|| "relative relocation target overflow".to_string())?;
    let target_u64 = u64::try_from(shifted)
        .map_err(|_err| "relative relocation target negative/overflow".to_string())?;

    // Only patch into memory if the target slot is actually mapped.
    match ptr_bytes {
        4 => {
            let val32 = u32::try_from(target_u64).map_err(|_err| {
                format!("relative relocation target {target_u64:#x} exceeds u32")
            })?;
            tx.patch_bytes(addr, &endian.write_u32(val32))
                .map_err(|err| format!("failed patching relative reloc: {err}"))?;
        }
        8 => {
            tx.patch_bytes(addr, &endian.write_u64(target_u64))
                .map_err(|err| format!("failed patching relative reloc: {err}"))?;
        }
        other => {
            return Err(format!(
                "unsupported pointer width {other} for relative reloc"
            ));
        }
    }
    Ok(Address::new(addr.space, target_u64))
}

#[derive(Clone, Copy)]
enum StaticRelocKind {
    Abs64,
    Abs32,
    Abs32Signed,
    /// x86-64 `S + A - P` (where `A` typically encodes the `-4`/`-8` RIP-next bias).
    X86PcRel32,
    /// Direct slot-relative `S + A - P` (e.g., `R_AARCH64_PREL32`).
    Prel32,
    /// ARM `(S + A) | T`.
    ArmAbs32,
    /// ARM `((S + A) | T) - P`.
    ArmRel32,
}

impl StaticRelocKind {
    const fn width_bytes(self) -> u64 {
        match self {
            Self::Abs64 => 8,
            Self::Abs32
            | Self::Abs32Signed
            | Self::X86PcRel32
            | Self::Prel32
            | Self::ArmAbs32
            | Self::ArmRel32 => 4,
        }
    }
}

fn classify_elf_static_reloc(
    arch: Architecture,
    flags: RelocationFlags,
) -> Option<StaticRelocKind> {
    let RelocationFlags::Elf { r_type } = flags else {
        return None;
    };
    match arch {
        Architecture::X86_64 => match r_type {
            R_X86_64_64 => Some(StaticRelocKind::Abs64),
            R_X86_64_PC32 | R_X86_64_PLT32 => Some(StaticRelocKind::X86PcRel32),
            R_X86_64_32 => Some(StaticRelocKind::Abs32),
            R_X86_64_32S => Some(StaticRelocKind::Abs32Signed),
            _ => None,
        },
        Architecture::Aarch64 | Architecture::Aarch64_Ilp32 => match r_type {
            R_AARCH64_ABS64 => Some(StaticRelocKind::Abs64),
            R_AARCH64_PREL32 => Some(StaticRelocKind::Prel32),
            _ => None,
        },
        Architecture::Arm => match r_type {
            R_ARM_ABS32 => Some(StaticRelocKind::ArmAbs32),
            R_ARM_REL32 => Some(StaticRelocKind::ArmRel32),
            _ => None,
        },
        Architecture::Riscv32 | Architecture::Riscv64 => match r_type {
            R_RISCV_64 => Some(StaticRelocKind::Abs64),
            R_RISCV_32 => Some(StaticRelocKind::Abs32),
            _ => None,
        },
        _ => None,
    }
}

struct ResolvedRelocSymbol {
    addr: u64,
    thumb_bit: u64,
    is_section: bool,
}

fn resolve_et_rel_target(
    file: &File<'_>,
    ctx: &LoadContext,
    target: RelocationTarget,
) -> Result<Option<ResolvedRelocSymbol>, String> {
    match target {
        RelocationTarget::Symbol(sym_idx) => {
            let sym = file
                .symbol_by_index(sym_idx)
                .map_err(|err| format!("invalid relocation symbol index {}: {err}", sym_idx.0))?;
            if sym.is_undefined() {
                return Ok(None);
            }
            let is_section = sym.kind() == ObjSymKind::Section;
            let is_arm_thumb = matches!(ctx.arch, ArchId::Arm | ArchId::Thumb)
                && sym.kind() == ObjSymKind::Text
                && (sym.address() & 1) != 0;
            match sym.section() {
                SymbolSection::Absolute => {
                    let raw = sym.address();
                    Ok(Some(ResolvedRelocSymbol {
                        addr: if is_arm_thumb { raw & !1 } else { raw },
                        thumb_bit: u64::from(is_arm_thumb),
                        is_section,
                    }))
                }
                SymbolSection::Section(sec_idx) => {
                    let sec = file.section_by_index(sec_idx).map_err(|err| {
                        format!("invalid relocation target section {}: {err}", sec_idx.0)
                    })?;
                    let is_alloc = matches!(
                        sec.flags(),
                        SectionFlags::Elf { sh_flags } if (sh_flags & u64::from(SHF_ALLOC)) != 0
                    );
                    if !is_alloc || sec.size() == 0 {
                        return Ok(None);
                    }
                    let sec_delta = ctx.section_offsets.get(&sec_idx.0).copied().unwrap_or(0);
                    let total_delta = ctx
                        .rebase_delta
                        .checked_add(sec_delta)
                        .ok_or_else(|| "relocation target section delta overflow".to_string())?;
                    let raw = if is_section {
                        sec.address()
                    } else {
                        sec.address()
                            .checked_add(sym.address())
                            .ok_or_else(|| "relocation symbol offset overflow".to_string())?
                    };
                    let rebased = apply_delta(raw, total_delta)
                        .ok_or_else(|| "relocation target address overflow".to_string())?;
                    Ok(Some(ResolvedRelocSymbol {
                        addr: if is_arm_thumb { rebased & !1 } else { rebased },
                        thumb_bit: u64::from(is_arm_thumb),
                        is_section,
                    }))
                }
                _ => Ok(None),
            }
        }
        RelocationTarget::Section(sec_idx) => {
            let sec = file
                .section_by_index(sec_idx)
                .map_err(|err| format!("invalid relocation section {}: {err}", sec_idx.0))?;
            let is_alloc = matches!(
                sec.flags(),
                SectionFlags::Elf { sh_flags } if (sh_flags & u64::from(SHF_ALLOC)) != 0
            );
            if !is_alloc || sec.size() == 0 {
                return Ok(None);
            }
            let sec_delta = ctx.section_offsets.get(&sec_idx.0).copied().unwrap_or(0);
            let total_delta = ctx
                .rebase_delta
                .checked_add(sec_delta)
                .ok_or_else(|| "relocation section delta overflow".to_string())?;
            let rebased = apply_delta(sec.address(), total_delta)
                .ok_or_else(|| "relocation section address overflow".to_string())?;
            Ok(Some(ResolvedRelocSymbol {
                addr: rebased,
                thumb_bit: 0,
                is_section: true,
            }))
        }
        RelocationTarget::Absolute => Ok(Some(ResolvedRelocSymbol {
            addr: 0,
            thumb_bit: 0,
            is_section: false,
        })),
        _ => Ok(None),
    }
}

fn compute_and_apply_static(
    tx: &mut ProgramTx<'_>,
    file: &File<'_>,
    ctx: &LoadContext,
    addr: Address,
    kind: StaticRelocKind,
    reloc: &ObjReloc,
) -> Result<Option<Address>, String> {
    let width = kind.width_bytes();
    let Some(seg) = tx.snapshot().memory.segment_at(addr) else {
        return Err(format!("ET_REL relocation address {addr} is unmapped"));
    };
    let rel_off = addr
        .offset
        .checked_sub(seg.range.start)
        .ok_or_else(|| format!("ET_REL relocation address {addr} underflows segment"))?;
    let end_off = rel_off
        .checked_add(width)
        .ok_or_else(|| format!("ET_REL relocation slot at {addr} overflows"))?;
    if end_off > seg.range.len() || end_off > seg.initialized_len {
        return Err(format!(
            "ET_REL relocation slot [{addr}, +{width}) exceeds initialized segment bytes ({:#x})",
            seg.initialized_len
        ));
    }

    let Some(sym) = resolve_et_rel_target(file, ctx, reloc.target())? else {
        return Ok(None);
    };

    let addend: i128 = if reloc.has_implicit_addend() {
        match width {
            4 => {
                let raw = tx
                    .snapshot()
                    .memory
                    .read_u32(addr, ctx.endian)
                    .map_err(|err| format!("cannot read implicit 32-bit addend: {err}"))?;
                i128::from(raw as i32)
            }
            8 => {
                let raw = tx
                    .snapshot()
                    .memory
                    .read_u64(addr, ctx.endian)
                    .map_err(|err| format!("cannot read implicit 64-bit addend: {err}"))?;
                i128::from(raw as i64)
            }
            _ => return Err(format!("unsupported static relocation width {width}")),
        }
    } else {
        i128::from(reloc.addend())
    };

    let s_plus_a = i128::from(sym.addr)
        .checked_add(addend)
        .ok_or_else(|| "ET_REL relocation S + A overflow".to_string())?;
    let place = i128::from(addr.offset);

    let target_addr = match kind {
        StaticRelocKind::Abs64 => {
            let val = u64::try_from(s_plus_a)
                .map_err(|_err| format!("ET_REL 64-bit target {s_plus_a} out of u64 range"))?;
            tx.patch_bytes(addr, &ctx.endian.write_u64(val))
                .map_err(|err| format!("failed patching ET_REL reloc: {err}"))?;
            Some(Address::new(addr.space, val))
        }
        StaticRelocKind::Abs32 => {
            let val = u32::try_from(s_plus_a)
                .map_err(|_err| format!("ET_REL 32-bit target {s_plus_a} out of u32 range"))?;
            tx.patch_bytes(addr, &ctx.endian.write_u32(val))
                .map_err(|err| format!("failed patching ET_REL reloc: {err}"))?;
            Some(Address::new(addr.space, u64::from(val)))
        }
        StaticRelocKind::Abs32Signed => {
            // Accept both [-2^31, 2^31 - 1] and high-canonical 64-bit addresses
            // [0xffff_ffff_8000_0000, u64::MAX] whose 64-bit sign-extension matches `i32`.
            let val = match i32::try_from(s_plus_a) {
                Ok(v) => v,
                Err(_err) => {
                    let u = u64::try_from(s_plus_a).map_err(|_e| {
                        format!("ET_REL signed 32-bit target {s_plus_a} out of i32 range")
                    })?;
                    i32::try_from(u as i64).map_err(|_e| {
                        format!("ET_REL signed 32-bit target {s_plus_a} out of i32 range")
                    })?
                }
            };
            tx.patch_bytes(addr, &ctx.endian.write_u32(val as u32))
                .map_err(|err| format!("failed patching ET_REL reloc: {err}"))?;
            u64::try_from(s_plus_a).map_or(None, |u| Some(Address::new(addr.space, u)))
        }
        StaticRelocKind::X86PcRel32 => {
            let disp = s_plus_a
                .checked_sub(place)
                .ok_or_else(|| "ET_REL PC32 S + A - P overflow".to_string())?;
            let val = i32::try_from(disp)
                .map_err(|_err| format!("ET_REL PC32 displacement {disp} out of i32 range"))?;
            tx.patch_bytes(addr, &ctx.endian.write_u32(val as u32))
                .map_err(|err| format!("failed patching ET_REL reloc: {err}"))?;
            if !sym.is_section || addend == 0 {
                Some(Address::new(addr.space, sym.addr))
            } else {
                None
            }
        }
        StaticRelocKind::Prel32 => {
            let disp = s_plus_a
                .checked_sub(place)
                .ok_or_else(|| "ET_REL PREL32 S + A - P overflow".to_string())?;
            let val = i32::try_from(disp)
                .map_err(|_err| format!("ET_REL PREL32 displacement {disp} out of i32 range"))?;
            tx.patch_bytes(addr, &ctx.endian.write_u32(val as u32))
                .map_err(|err| format!("failed patching ET_REL reloc: {err}"))?;
            u64::try_from(s_plus_a).map_or(None, |u| Some(Address::new(addr.space, u)))
        }
        StaticRelocKind::ArmAbs32 => {
            let base = u32::try_from(s_plus_a)
                .map_err(|_err| format!("ET_REL R_ARM_ABS32 target {s_plus_a} out of u32 range"))?;
            let val = base | (sym.thumb_bit as u32);
            tx.patch_bytes(addr, &ctx.endian.write_u32(val))
                .map_err(|err| format!("failed patching ET_REL reloc: {err}"))?;
            let norm = if sym.thumb_bit != 0 { base & !1 } else { base };
            Some(Address::new(addr.space, u64::from(norm)))
        }
        StaticRelocKind::ArmRel32 => {
            let with_t = s_plus_a | i128::from(sym.thumb_bit);
            let disp = with_t
                .checked_sub(place)
                .ok_or_else(|| "ET_REL R_ARM_REL32 overflow".to_string())?;
            let val = i32::try_from(disp).map_err(|_err| {
                format!("ET_REL R_ARM_REL32 displacement {disp} out of i32 range")
            })?;
            tx.patch_bytes(addr, &ctx.endian.write_u32(val as u32))
                .map_err(|err| format!("failed patching ET_REL reloc: {err}"))?;
            u64::try_from(s_plus_a).map_or(None, |u| {
                let norm = if sym.thumb_bit != 0 { u & !1 } else { u };
                Some(Address::new(addr.space, norm))
            })
        }
    };
    Ok(target_addr)
}

fn is_elf_relative_reloc(arch: Architecture, flags: RelocationFlags) -> bool {
    let RelocationFlags::Elf { r_type } = flags else {
        return false;
    };
    match arch {
        Architecture::X86_64 => r_type == R_X86_64_RELATIVE,
        Architecture::I386 => r_type == R_386_RELATIVE,
        Architecture::Aarch64 | Architecture::Aarch64_Ilp32 => r_type == R_AARCH64_RELATIVE,
        Architecture::Arm => r_type == R_ARM_RELATIVE,
        Architecture::Riscv32 | Architecture::Riscv64 => r_type == R_RISCV_RELATIVE,
        _ => false,
    }
}

fn is_known_reloc_flag(flags: RelocationFlags) -> bool {
    matches!(
        flags,
        RelocationFlags::Elf { .. } | RelocationFlags::Coff { .. } | RelocationFlags::MachO { .. }
    )
}

fn format_reloc_kind(reloc: &ObjReloc, arch: Architecture) -> String {
    match reloc.flags() {
        RelocationFlags::Elf { r_type } => format!("ELF:{arch:?}:{r_type}"),
        RelocationFlags::Coff { typ } => format!("COFF:{typ}"),
        RelocationFlags::MachO { r_type, .. } => format!("MACHO:{r_type}"),
        _ => format!("{:?}", reloc.kind()),
    }
}

fn handle_reloc_issue(
    strict: bool,
    addr: Address,
    kind: String,
    reason: String,
    diagnostics: &mut Vec<LoadDiagnostic>,
    diag_count: &mut usize,
) -> Result<(), LoaderError> {
    if strict {
        Err(LoaderError::UnsupportedRelocation { addr, kind, reason })
    } else {
        if *diag_count < MAX_RELOC_DIAGNOSTICS {
            diagnostics.push(LoadDiagnostic::warning(
                DiagnosticKind::UnsupportedRelocation,
                Some(addr),
                format!("relocation `{kind}`: {reason}"),
            ));
            *diag_count += 1;
        }
        Ok(())
    }
}

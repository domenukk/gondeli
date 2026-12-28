// SPDX-License-Identifier: MIT OR Apache-2.0
//! Formatting and disassembly helpers for drop-in GNU `objdump` (`gndli objdump`).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;

use gndli_agent::gndli_lift::{apply_context_paints, tmode_mask_and_value};
use gndli_agent::gndli_sleigh::{DisasmOptions, DisasmSyntax, Disassembler};
use gndli_agent::{DecompilePolicy, ProjectSession, encode_hex, format_hex_addr};
use gndli_core::{
    Address, AddressSpaceId, ArchId, Perms, ProgramView, Relocation, Segment, SymbolKind,
};
use gndli_loader::seeders::demangle_symbol;
use gndli_loader::{
    BinaryFormat, ElfPrivateHeaders, MachoPrivateHeaders, PePrivateHeaders, PrivateHeaders,
    detect_format,
};

use crate::commands_objdump::{ObjdumpArgs, ObjdumpSyntax};
use crate::error::CliError;

/// Number of bytes per row in GNU `objdump -s` (`--full-contents`) hex dumps.
const FULL_CONTENTS_ROW_BYTES: usize = 16;

/// Grouping width (4 bytes per hex column) in GNU `objdump -s`.
const FULL_CONTENTS_GROUP_BYTES: usize = 4;

/// Minimum contiguous zero-byte run collapsed to `...` unless `-z` (`--disassemble-zeroes`) is set.
const ZERO_ELIDE_MIN_BYTES: usize = 8;

/// Maximum raw instruction bytes shown on a single narrow line before wrapping (unless `-w`).
const NARROW_BYTES_WRAP_LEN: usize = 7;

/// Maximum DWARF source-file lines read per file for `-S` annotation.
const MAX_SOURCE_FILE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum functions decompiled on `-S` fallback (strictly under `DecompilePolicy::Allowed`).
const MAX_OBJDUMP_DECOMP_FUNCS: usize = 64;

/// Maximum source lines cached per file for `-S`.
const MAX_CACHED_SOURCE_FILES: usize = 64;

pub(crate) fn sanitize_line_comment(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if matches!(c, '\r' | '\n' | '\0' | '\u{0085}' | '\u{2028}' | '\u{2029}') {
                ' '
            } else {
                c
            }
        })
        .collect()
}

pub(crate) fn display_symbol_name(raw: &str, demangle: bool) -> String {
    if demangle && let Some(dem) = demangle_symbol(raw) {
        return dem.demangled;
    }
    raw.to_string()
}

pub(crate) fn format_addend(addend: i64) -> String {
    if addend == 0 {
        String::new()
    } else if addend > 0 {
        format!("+{addend:#x}")
    } else {
        format!("-{:#x}", addend.unsigned_abs())
    }
}

pub(crate) fn section_matches(name: &str, filters: &[String]) -> bool {
    filters.is_empty() || filters.iter().any(|f| f == name)
}

pub(crate) fn build_label_map(view: &ProgramView, demangle: bool) -> BTreeMap<u64, String> {
    let mut labels = BTreeMap::new();
    for sym in view.symbols() {
        if matches!(
            sym.kind,
            SymbolKind::Function | SymbolKind::Export | SymbolKind::Label
        ) {
            let _ins = labels
                .entry(sym.addr.offset)
                .or_insert_with(|| display_symbol_name(&sym.name, demangle));
        }
    }
    for func in view.functions() {
        let _prev = labels.insert(func.entry.offset, display_symbol_name(&func.name, demangle));
    }
    labels
}

fn format_symbol_offset(labels: &BTreeMap<u64, String>, target: u64) -> Option<String> {
    let (&base, name) = labels.range(..=target).next_back()?;
    let delta = target.saturating_sub(base);
    if delta == 0 {
        Some(format!("<{name}>"))
    } else {
        Some(format!("<{name}+{delta:#x}>"))
    }
}

/// Format `-p` / `--private-headers` output for ELF, PE, or Mach-O containers.
pub(crate) fn dump_private_headers<W: Write>(
    hdrs: &PrivateHeaders,
    out: &mut W,
) -> Result<(), CliError> {
    match hdrs {
        PrivateHeaders::Elf(elf) => dump_elf_private_headers(elf, out),
        PrivateHeaders::Pe(pe) => dump_pe_private_headers(pe, out),
        PrivateHeaders::MachO(macho) => dump_macho_private_headers(macho, out),
    }
}

fn dump_elf_private_headers<W: Write>(
    elf: &ElfPrivateHeaders,
    out: &mut W,
) -> Result<(), CliError> {
    if !elf.program_headers.is_empty() {
        writeln!(out, "Program Header:")?;
        for ph in &elf.program_headers {
            writeln!(
                out,
                "  {:<12} off    {:#018x} vaddr {:#018x} paddr {:#018x} align {}",
                ph.kind, ph.offset, ph.vaddr, ph.paddr, ph.align
            )?;
            writeln!(
                out,
                "               filesz {:#018x} memsz {:#018x} flags {}",
                ph.filesz, ph.memsz, ph.flags_str
            )?;
            if let Some(ref interp) = ph.interpreter {
                writeln!(
                    out,
                    "               [Requesting program interpreter: {interp}]"
                )?;
            }
        }
        writeln!(out)?;
    }
    if !elf.dynamic.is_empty() {
        writeln!(out, "Dynamic Section:")?;
        for dyn_ent in &elf.dynamic {
            if let Some(ref s) = dyn_ent.string_value {
                writeln!(out, "  {:<20} {s}", dyn_ent.tag_name)?;
            } else {
                writeln!(out, "  {:<20} {:#018x}", dyn_ent.tag_name, dyn_ent.value)?;
            }
        }
        writeln!(out)?;
    }
    Ok(())
}

fn dump_pe_private_headers<W: Write>(pe: &PePrivateHeaders, out: &mut W) -> Result<(), CliError> {
    let opt = &pe.optional_header;
    writeln!(
        out,
        "Characteristics / Optional Header ({}):",
        if pe.is_64 { "PE32+" } else { "PE32" }
    )?;
    writeln!(out, "  Magic                {:#06x}", opt.magic)?;
    writeln!(
        out,
        "  LinkerVersion        {}.{}",
        opt.major_linker_version, opt.minor_linker_version
    )?;
    writeln!(
        out,
        "  AddressOfEntryPoint  {:#010x}",
        opt.address_of_entry_point
    )?;
    writeln!(out, "  ImageBase            {:#018x}", opt.image_base)?;
    writeln!(
        out,
        "  SectionAlignment     {:#010x}",
        opt.section_alignment
    )?;
    writeln!(out, "  FileAlignment        {:#010x}", opt.file_alignment)?;
    writeln!(out, "  SizeOfImage          {:#010x}", opt.size_of_image)?;
    writeln!(
        out,
        "  Subsystem            {} ({:#06x})",
        opt.subsystem_name, opt.subsystem
    )?;
    writeln!(
        out,
        "  DllCharacteristics   {:#06x}",
        opt.dll_characteristics
    )?;
    if !pe.data_directories.is_empty() {
        writeln!(out, "Data Directories:")?;
        for dd in &pe.data_directories {
            if dd.virtual_address != 0 || dd.size != 0 {
                writeln!(
                    out,
                    "  Entry {:>2} {:<18} RVA {:#010x} Size {:#010x}",
                    dd.index, dd.name, dd.virtual_address, dd.size
                )?;
            }
        }
    }
    writeln!(out)?;
    Ok(())
}

fn dump_macho_private_headers<W: Write>(
    macho: &MachoPrivateHeaders,
    out: &mut W,
) -> Result<(), CliError> {
    writeln!(
        out,
        "Mach-O Load Commands ({}, {}, filetype={}, flags={:#x}):",
        if macho.is_64 { "64-bit" } else { "32-bit" },
        if macho.is_little_endian { "LE" } else { "BE" },
        macho.file_type,
        macho.flags
    )?;
    for lc in &macho.load_commands {
        if let Some(ref detail) = lc.detail {
            writeln!(
                out,
                "  {:>3} {:<24} size={:<5} {detail}",
                lc.index, lc.name, lc.cmdsize
            )?;
        } else {
            writeln!(out, "  {:>3} {:<24} size={}", lc.index, lc.name, lc.cmdsize)?;
        }
    }
    writeln!(out)?;
    Ok(())
}

/// Format `-s` / `--full-contents` canonical GNU hex + ASCII dump.
pub(crate) fn dump_full_contents<W: Write>(
    view: &ProgramView,
    args: &ObjdumpArgs,
    out: &mut W,
) -> Result<(), CliError> {
    let mut segs: Vec<&Segment> = view
        .segments()
        .filter(|s| !s.bytes.is_empty() && section_matches(&s.name, &args.sections))
        .collect();
    segs.sort_by_key(|s| (s.range.start, s.range.end));

    for seg in segs {
        let base_vma = seg.range.start.wrapping_add(args.adjust_vma);
        let init_end = seg
            .range
            .start
            .saturating_add(seg.bytes.len() as u64)
            .min(seg.range.end);
        let mut lo = seg.range.start;
        let mut hi = init_end;
        if let Some(s) = args.start_address {
            let unadj = s.saturating_sub(args.adjust_vma);
            lo = lo.max(unadj);
        }
        if let Some(e) = args.stop_address {
            let unadj = e.saturating_sub(args.adjust_vma);
            hi = hi.min(unadj);
        }
        if lo >= hi {
            continue;
        }
        let start_off = usize::try_from(lo.saturating_sub(seg.range.start)).unwrap_or(0);
        let end_off = usize::try_from(hi.saturating_sub(seg.range.start))
            .unwrap_or(seg.bytes.len())
            .min(seg.bytes.len());
        if start_off >= end_off {
            continue;
        }
        writeln!(out, "Contents of section {}:", seg.name)?;
        let slice = &seg.bytes[start_off..end_off];
        let mut idx = 0usize;
        while idx < slice.len() {
            let row_end = (idx + FULL_CONTENTS_ROW_BYTES).min(slice.len());
            let row = &slice[idx..row_end];
            let vma = base_vma.wrapping_add((start_off + idx) as u64);
            write!(out, " {vma:08x} ")?;
            for group in 0..(FULL_CONTENTS_ROW_BYTES / FULL_CONTENTS_GROUP_BYTES) {
                let g_start = group * FULL_CONTENTS_GROUP_BYTES;
                for byte_idx in 0..FULL_CONTENTS_GROUP_BYTES {
                    let pos = g_start + byte_idx;
                    if let Some(&b) = row.get(pos) {
                        write!(out, "{b:02x}")?;
                    } else {
                        write!(out, "  ")?;
                    }
                }
                write!(out, " ")?;
            }
            write!(out, " ")?;
            for &b in row {
                let ch = if b.is_ascii_graphic() || b == b' ' {
                    b as char
                } else {
                    '.'
                };
                write!(out, "{ch}")?;
            }
            writeln!(out)?;
            idx = row_end;
        }
    }
    Ok(())
}

struct DisasmRange {
    name: String,
    space: AddressSpaceId,
    start: u64,
    end: u64,
    seg_start: u64,
    bytes: std::sync::Arc<[u8]>,
}

fn find_symbol_range(
    view: &ProgramView,
    sym_filter: &str,
    demangle: bool,
) -> Option<(u64, Option<u64>)> {
    for f in view.functions() {
        let disp = display_symbol_name(&f.name, demangle);
        if f.name == sym_filter || disp == sym_filter {
            return Some((f.entry.offset, f.size));
        }
    }
    for s in view.symbols() {
        let disp = display_symbol_name(&s.name, demangle);
        if s.name == sym_filter || disp == sym_filter {
            let sz = if s.size > 0 { Some(s.size) } else { None };
            return Some((s.addr.offset, sz));
        }
    }
    None
}

fn collect_disasm_ranges(
    view: &ProgramView,
    entry_points: &[Address],
    labels: &BTreeMap<u64, String>,
    args: &ObjdumpArgs,
) -> Result<Vec<DisasmRange>, CliError> {
    let mut start_filter = args
        .start_address
        .map(|s| s.saturating_sub(args.adjust_vma));
    let mut stop_filter = args.stop_address.map(|e| e.saturating_sub(args.adjust_vma));

    if let Some(ref sym_name) = args.disassemble_sym {
        let Some((sym_addr, sym_size)) = find_symbol_range(view, sym_name, args.demangle) else {
            return Err(CliError::runtime(format!(
                "objdump: symbol `{sym_name}` not found"
            )));
        };
        let sym_end = if let Some(sz) = sym_size {
            sym_addr.saturating_add(sz)
        } else {
            labels
                .range(sym_addr.saturating_add(1)..)
                .next()
                .map_or(u64::MAX, |(&next_addr, _)| next_addr)
        };
        start_filter = Some(start_filter.map_or(sym_addr, |s| s.max(sym_addr)));
        stop_filter = Some(stop_filter.map_or(sym_end, |e| e.min(sym_end)));
    }

    let mut segs: Vec<&Segment> = view
        .segments()
        .filter(|s| {
            !s.range.is_empty()
                && !s.bytes.is_empty()
                && section_matches(&s.name, &args.sections)
                && (args.disassemble_all || s.perms.contains(Perms::EXECUTE))
        })
        .collect();
    segs.sort_by_key(|s| (s.range.start, s.range.end));

    let mut ranges = Vec::new();
    for seg in segs {
        let mut lo = seg.range.start;
        let init_end = seg
            .range
            .end
            .min(seg.range.start.saturating_add(seg.bytes.len() as u64));
        let mut hi = init_end;
        if let Some(s) = start_filter {
            lo = lo.max(s);
        } else if !args.disassemble_all
            && !seg.name.starts_with('.')
            && matches!(
                detect_format(&seg.bytes),
                BinaryFormat::Elf | BinaryFormat::Pe | BinaryFormat::MachO
            )
        {
            let first_entry = entry_points
                .iter()
                .map(|a| a.offset)
                .filter(|&off| off > lo && off < hi)
                .min();
            let first_label = labels
                .range(lo.saturating_add(1)..hi)
                .next()
                .map(|(&k, _)| k);
            if let Some(anchor) = [first_entry, first_label].into_iter().flatten().min() {
                lo = anchor;
            }
        }
        if let Some(e) = stop_filter {
            hi = hi.min(e);
        }
        if matches!(view.arch(), ArchId::Arm | ArchId::Thumb) {
            lo &= !1;
        }
        if lo < hi {
            ranges.push(DisasmRange {
                name: seg.name.clone(),
                space: seg.range.space,
                start: lo,
                end: hi,
                seg_start: seg.range.start,
                bytes: seg.bytes.clone(),
            });
        }
    }
    Ok(ranges)
}

struct SourceInterleaver {
    dwarf_lines: BTreeMap<u64, String>,
    decomp_lines: BTreeMap<u64, Vec<String>>,
    file_cache: BTreeMap<String, Vec<String>>,
    last_dwarf: Option<String>,
    emitted_decomp: BTreeSet<(u64, usize)>,
}

impl SourceInterleaver {
    fn build(
        session: &ProjectSession,
        view: &ProgramView,
        ranges: &[DisasmRange],
        args: &ObjdumpArgs,
    ) -> Self {
        let mut dwarf_lines = BTreeMap::new();
        for ann in view.annotations() {
            if ann.key == "dwarf.line" {
                let _prev = dwarf_lines
                    .entry(ann.addr.offset)
                    .or_insert_with(|| ann.text.clone());
            }
        }

        let mut decomp_lines: BTreeMap<u64, Vec<String>> = BTreeMap::new();
        // Strictly gate any decompiled-source fallback on `DecompilePolicy::Allowed`.
        if args.source
            && dwarf_lines.is_empty()
            && args.decompile_policy == DecompilePolicy::Allowed
        {
            let mut funcs: Vec<_> = view
                .functions()
                .filter(|f| {
                    ranges
                        .iter()
                        .any(|r| f.entry.offset >= r.start && f.entry.offset < r.end)
                })
                .collect();
            funcs.sort_by_key(|f| f.entry);
            funcs.truncate(MAX_OBJDUMP_DECOMP_FUNCS);
            for func in funcs {
                if let Ok(dec) = session.decompile_function(func.id) {
                    let src_lines: Vec<&str> = dec.c_code.lines().collect();
                    for sp in &dec.source_map.spans {
                        let line_idx = usize::try_from(sp.line.saturating_sub(1)).unwrap_or(0);
                        if let Some(&text) = src_lines.get(line_idx) {
                            let trimmed = text.trim_end();
                            if !trimmed.is_empty() {
                                decomp_lines
                                    .entry(sp.addr.offset)
                                    .or_default()
                                    .push(trimmed.to_string());
                            }
                        }
                    }
                }
            }
        }

        Self {
            dwarf_lines,
            decomp_lines,
            file_cache: BTreeMap::new(),
            last_dwarf: None,
            emitted_decomp: BTreeSet::new(),
        }
    }

    fn emit_for_addr<W: Write>(
        &mut self,
        addr: u64,
        sandbox: gndli_agent::SandboxMode,
        out: &mut W,
    ) -> Result<(), CliError> {
        if let Some(tag) = self.dwarf_lines.get(&addr).cloned() {
            if self.last_dwarf.as_deref() != Some(tag.as_str()) {
                writeln!(out, "; {tag}")?;
                if !sandbox.is_secure()
                    && let Some((file_part, line_part)) = tag.rsplit_once(':')
                    && let Ok(line_no) = line_part.parse::<usize>()
                    && line_no > 0
                    && let Some(src_line) = self.load_source_line(file_part, line_no)
                {
                    writeln!(out, "{src_line}")?;
                }
                self.last_dwarf = Some(tag);
            }
            return Ok(());
        }
        if let Some(lines) = self.decomp_lines.get(&addr) {
            for (idx, line) in lines.iter().enumerate() {
                if self.emitted_decomp.insert((addr, idx)) {
                    writeln!(out, "; {line}")?;
                }
            }
        }
        Ok(())
    }

    fn load_source_line(&mut self, file: &str, line_no: usize) -> Option<String> {
        if !self.file_cache.contains_key(file) {
            if self.file_cache.len() >= MAX_CACHED_SOURCE_FILES {
                return None;
            }
            let path = Path::new(file);
            let meta = match std::fs::symlink_metadata(path) {
                Ok(m) => m,
                Err(_err) => return None,
            };
            if meta.file_type().is_symlink()
                || !meta.is_file()
                || meta.len() > MAX_SOURCE_FILE_BYTES as u64
            {
                return None;
            }
            let mut handle = match crate::fs_safe::open_regular_nofollow(path) {
                Ok(f) => f,
                Err(_err) => return None,
            };
            let mut text = String::new();
            let cap = (MAX_SOURCE_FILE_BYTES as u64).saturating_add(1);
            if std::io::Read::read_to_string(&mut std::io::Read::take(&mut handle, cap), &mut text)
                .is_err()
                || text.len() > MAX_SOURCE_FILE_BYTES
            {
                return None;
            }
            let cached: Vec<String> = text.lines().map(ToString::to_string).collect();
            let _prev = self.file_cache.insert(file.to_string(), cached);
        }
        self.file_cache
            .get(file)
            .and_then(|lines| lines.get(line_no.saturating_sub(1)))
            .cloned()
    }
}

fn format_spaced_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(3));
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let hex = encode_hex(&[b]);
        out.push_str(&hex);
    }
    out
}

fn format_reloc_line(
    rel: &Relocation,
    view: &ProgramView,
    demangle: bool,
    adjust_vma: u64,
) -> String {
    let target = if let Some(sid) = rel.target_symbol
        && let Some(sym) = view.symbol(sid)
    {
        display_symbol_name(&sym.name, demangle)
    } else if let Some(taddr) = rel.target_addr {
        format_hex_addr(taddr.offset.wrapping_add(adjust_vma))
    } else {
        "*ABS*".to_string()
    };
    format!(
        "\t\t\t{:x}: {}\t{}{}",
        rel.addr.offset.wrapping_add(adjust_vma),
        rel.kind,
        target,
        format_addend(rel.addend)
    )
}

fn count_leading_zeroes(slice: &[u8]) -> usize {
    slice.iter().take_while(|&&b| b == 0).count()
}

/// Disassemble matching sections via `gndli_sleigh::Disassembler`, formatting GNU `objdump` output.
pub(crate) fn dump_disassembly<W: Write>(
    session: &ProjectSession,
    view: &ProgramView,
    entry_points: &[Address],
    args: &ObjdumpArgs,
    out: &mut W,
) -> Result<(), CliError> {
    let isa = session.ensure_isa()?;
    let mut base_ctx = isa.default_context();
    if view.arch() == ArchId::Thumb && isa.info().context_field("TMode").is_some() {
        let (tm_mask, tm_val) = tmode_mask_and_value(isa.info(), true);
        base_ctx = base_ctx.apply_commit(tm_mask, tm_val);
    }
    let mut dis = Disassembler::new(isa);
    let labels = build_label_map(view, args.demangle);
    let ranges = collect_disasm_ranges(view, entry_points, &labels, args)?;

    let mut relocs_by_addr: BTreeMap<u64, Vec<&Relocation>> = BTreeMap::new();
    if args.relocs {
        for rel in view.relocations() {
            relocs_by_addr.entry(rel.addr.offset).or_default().push(rel);
        }
    }

    let mut interleaver = if args.source {
        Some(SourceInterleaver::build(session, view, &ranges, args))
    } else {
        None
    };

    let syntax = match args.syntax {
        ObjdumpSyntax::Sleigh => DisasmSyntax::Sleigh,
        ObjdumpSyntax::Intel => DisasmSyntax::Intel,
        ObjdumpSyntax::Att => DisasmSyntax::Att,
    };
    let dis_opts = DisasmOptions {
        count: Some(1),
        detail: true,
        include_pcode: false,
        syntax,
        skip_data: false,
        mode: gndli_agent::gndli_sleigh::DisasmMode::DEFAULT,
        lowercase: false,
    };

    let mut remaining = args.count;
    let mut truncated = false;

    for range in &ranges {
        if remaining == 0 {
            truncated = true;
            break;
        }
        writeln!(out, "\nDisassembly of section {}:", range.name)?;
        let mut cur = range.start;
        while cur < range.end {
            if remaining == 0 {
                truncated = true;
                break;
            }
            let rel_off = usize::try_from(cur.saturating_sub(range.seg_start)).unwrap_or(0);
            let max_end_off = usize::try_from(range.end.saturating_sub(range.seg_start))
                .unwrap_or(range.bytes.len())
                .min(range.bytes.len());
            if rel_off >= max_end_off {
                break;
            }
            let slice = &range.bytes[rel_off..max_end_off];

            if let Some(label) = labels.get(&cur) {
                let disp_addr = cur.wrapping_add(args.adjust_vma);
                writeln!(out, "\n{disp_addr:016x} <{label}>:")?;
            }

            if !args.disassemble_zeroes {
                let zlen = count_leading_zeroes(slice);
                if zlen >= ZERO_ELIDE_MIN_BYTES {
                    let next_label = labels
                        .range(cur.saturating_add(1)..cur.saturating_add(zlen as u64))
                        .next()
                        .map(|(&k, _)| k);
                    let skip = next_label
                        .map_or(zlen as u64, |lbl| lbl.saturating_sub(cur))
                        .min(range.end.saturating_sub(cur));
                    if skip >= ZERO_ELIDE_MIN_BYTES as u64 {
                        writeln!(out, "\t...")?;
                        cur = cur.saturating_add(skip);
                        continue;
                    }
                }
            }

            let disp_addr = cur.wrapping_add(args.adjust_vma);
            let (cur_ctx, _paint_mask, _paint_val) =
                apply_context_paints(view, Address::new(range.space, cur), base_ctx);
            dis.set_context(cur_ctx);
            match dis.disasm_one(disp_addr, slice, &dis_opts) {
                Ok(insn) => {
                    if let Some(ref mut src) = interleaver {
                        src.emit_for_addr(cur, args.sandbox, out)?;
                    }
                    let step = u64::from(insn.size.max(1));
                    let branch_ann =
                        insn.detail
                            .as_ref()
                            .and_then(|d| d.branch_target)
                            .and_then(|tgt| {
                                let raw_tgt = tgt.wrapping_sub(args.adjust_vma);
                                format_symbol_offset(&labels, raw_tgt)
                            });
                    write_insn_line(
                        out,
                        disp_addr,
                        &insn,
                        &labels,
                        cur,
                        branch_ann.as_deref(),
                        args,
                    )?;
                    if args.relocs {
                        let insn_end = cur.saturating_add(step);
                        for (_, rel_list) in relocs_by_addr.range(cur..insn_end) {
                            for rel in rel_list {
                                writeln!(
                                    out,
                                    "{}",
                                    format_reloc_line(rel, view, args.demangle, args.adjust_vma)
                                )?;
                            }
                        }
                    }
                    remaining -= 1;
                    let Some(next_cur) = cur.checked_add(step) else {
                        break;
                    };
                    cur = next_cur;
                }
                Err(_decode_err) => {
                    let next_anchor = labels
                        .range(cur.saturating_add(1)..range.end)
                        .next()
                        .map(|(&k, _)| k);
                    let Some(anchor) = next_anchor else {
                        break;
                    };
                    cur = anchor;
                }
            }
        }
        writeln!(out)?;
    }
    if truncated {
        writeln!(
            out,
            "  ... (truncated at --max-insns={}; pass a larger --max-insns to continue)",
            args.count
        )?;
    }
    Ok(())
}

fn write_insn_line<W: Write>(
    out: &mut W,
    disp_addr: u64,
    insn: &gndli_agent::gndli_sleigh::DisasmInsn,
    labels: &BTreeMap<u64, String>,
    raw_addr: u64,
    branch_ann: Option<&str>,
    args: &ObjdumpArgs,
) -> Result<(), CliError> {
    let op_part = match (insn.op_str.is_empty(), branch_ann) {
        (true, None) => insn.mnemonic.clone(),
        (true, Some(ann)) => format!("{} {ann}", insn.mnemonic),
        (false, None) => format!("{} {}", insn.mnemonic, insn.op_str),
        (false, Some(ann)) => format!("{} {} {ann}", insn.mnemonic, insn.op_str),
    };

    if args.prefix_addresses {
        let prefix = format_symbol_offset(labels, raw_addr).map_or_else(
            || format!("{disp_addr:016x}"),
            |sym| format!("{disp_addr:016x} {sym}"),
        );
        if args.no_show_raw_insn {
            writeln!(out, "{prefix} {op_part}")?;
        } else {
            let bytes_str = format_spaced_bytes(&insn.bytes);
            writeln!(out, "{prefix}\t{bytes_str}\t{op_part}")?;
        }
        return Ok(());
    }

    if args.no_show_raw_insn {
        writeln!(out, "  {disp_addr:8x}:\t{op_part}")?;
    } else if args.wide || insn.bytes.len() <= NARROW_BYTES_WRAP_LEN {
        let bytes_str = format_spaced_bytes(&insn.bytes);
        writeln!(out, "  {disp_addr:8x}:\t{bytes_str:<21}\t{op_part}")?;
    } else {
        let first = format_spaced_bytes(&insn.bytes[..NARROW_BYTES_WRAP_LEN]);
        writeln!(out, "  {disp_addr:8x}:\t{first:<21}\t{op_part}")?;
        let mut off = NARROW_BYTES_WRAP_LEN;
        while off < insn.bytes.len() {
            let end = (off + NARROW_BYTES_WRAP_LEN).min(insn.bytes.len());
            let cont = format_spaced_bytes(&insn.bytes[off..end]);
            let cont_addr = disp_addr.wrapping_add(off as u64);
            writeln!(out, "  {cont_addr:8x}:\t{cont}")?;
            off = end;
        }
    }
    Ok(())
}

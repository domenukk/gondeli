//! Graceful, cycle-safe `gimli`-based DWARF importer (subprograms, types, and line tables).

use std::collections::{BTreeMap, BTreeSet};

use gimli::{
    AttributeValue, DebuggingInformationEntry, Dwarf, EndianSlice, Reader, RunTimeEndian,
    SectionId, Unit, UnitOffset,
};
use gndli_core::{
    Address, AddressSpaceId, ArchId, FieldDef, Function, MAX_ENUM_BITS, MAX_FLOAT_BITS,
    MAX_INT_BITS, ParamDef, ProgramTx, Provenance, ProvenanceKind, SymbolKind, TypeDef, TypeId,
};
use object::{File, Object, ObjectSection};

use crate::elf_extra::apply_delta;
use crate::raw::normalize_code_addr;
use crate::recipe::{DiagnosticKind, LoadDiagnostic};

/// Maximum recursion depth while resolving DWARF type DIE references.
const MAX_DWARF_TYPE_DEPTH: usize = 64;

/// Maximum DIE nodes walked across a single binary (bounds memory/time on crafted inputs).
const MAX_DWARF_DIES: usize = 1_000_000;

/// Maximum line-table row annotations imported per binary.
const MAX_DWARF_LINES: usize = 500_000;

/// Maximum diagnostic entries emitted by DWARF import to keep reports bounded on corrupt sections.
const MAX_DWARF_DIAGNOSTICS: usize = 128;

/// Counters returned by [`import_dwarf`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DwarfImportStats {
    pub functions_added: usize,
    pub symbols_added: usize,
}

/// Parameters controlling DWARF import into an open [`ProgramTx`].
pub(crate) struct DwarfImportCtx {
    pub arch: ArchId,
    pub space: AddressSpaceId,
    pub rebase_delta: i128,
    pub load_lines: bool,
}

type Slice<'a> = EndianSlice<'a, RunTimeEndian>;

/// Import DWARF subprograms, types, and optional `file:line` annotations into `tx`.
///
/// Any truncated, unsupported, or malformed DWARF section is converted into a non-fatal
/// [`LoadDiagnostic`] warning; this function never panics and never fails a container load due
/// to corrupt debug info.
pub(crate) fn import_dwarf(
    file: &File<'_>,
    tx: &mut ProgramTx<'_>,
    ctx: &DwarfImportCtx,
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> DwarfImportStats {
    let mut stats = DwarfImportStats::default();
    let has_info = file.section_by_name(".debug_info").is_some()
        || file.section_by_name("__debug_info").is_some();
    if !has_info {
        return stats;
    }

    let endian = if file.is_little_endian() {
        RunTimeEndian::Little
    } else {
        RunTimeEndian::Big
    };

    let Ok(dwarf) = Dwarf::load(
        |id: SectionId| -> Result<Slice<'_>, core::convert::Infallible> {
            let data = read_debug_section(file, id);
            Ok(EndianSlice::new(data, endian))
        },
    );

    let prov = Provenance::certain(ProvenanceKind::Loader, "dwarf");
    let mut diag_count = 0usize;
    let mut total_dies = 0usize;
    let mut total_lines = 0usize;

    let mut units = dwarf.units();
    loop {
        let header = match units.next() {
            Ok(Some(hdr)) => hdr,
            Ok(None) => break,
            Err(err) => {
                push_dwarf_warn(
                    diagnostics,
                    &mut diag_count,
                    format!("stopped iterating DWARF compilation units: {err}"),
                );
                break;
            }
        };

        let unit = match dwarf.unit(header) {
            Ok(u) => u,
            Err(err) => {
                push_dwarf_warn(
                    diagnostics,
                    &mut diag_count,
                    format!("failed to parse DWARF unit header: {err}"),
                );
                continue;
            }
        };

        let mut resolver = UnitTypeResolver {
            dwarf: &dwarf,
            unit: &unit,
            cache: BTreeMap::new(),
            visiting: BTreeSet::new(),
            diag_count: &mut diag_count,
            diagnostics,
        };

        import_unit_dies(&mut resolver, tx, ctx, &prov, &mut total_dies, &mut stats);

        if ctx.load_lines && total_lines < MAX_DWARF_LINES {
            import_unit_lines(&mut resolver, tx, ctx, &prov, &mut total_lines);
        }

        if total_dies >= MAX_DWARF_DIES {
            push_dwarf_warn(
                diagnostics,
                &mut diag_count,
                format!("reached DWARF DIE scan limit ({MAX_DWARF_DIES}); remaining units skipped"),
            );
            break;
        }
    }

    stats
}

fn read_debug_section<'a>(file: &File<'a>, id: SectionId) -> &'a [u8] {
    if let Some(sec) = file.section_by_name(id.name())
        && let Ok(bytes) = sec.data()
    {
        return bytes;
    }
    if let Some(dwo_name) = id.dwo_name()
        && let Some(sec) = file.section_by_name(dwo_name)
        && let Ok(bytes) = sec.data()
    {
        return bytes;
    }
    let alt = id.name().replacen('.', "__", 1);
    if let Some(sec) = file.section_by_name(&alt)
        && let Ok(bytes) = sec.data()
    {
        return bytes;
    }
    &[]
}

fn push_dwarf_warn(diagnostics: &mut Vec<LoadDiagnostic>, count: &mut usize, message: String) {
    if *count < MAX_DWARF_DIAGNOSTICS {
        diagnostics.push(LoadDiagnostic::warning(
            DiagnosticKind::Dwarf,
            None,
            message,
        ));
        *count += 1;
    }
}

const fn u64_to_u32(val: u64) -> Option<u32> {
    if val <= u32::MAX as u64 {
        Some(val as u32)
    } else {
        None
    }
}

fn import_unit_dies(
    resolver: &mut UnitTypeResolver<'_, '_>,
    tx: &mut ProgramTx<'_>,
    ctx: &DwarfImportCtx,
    prov: &Provenance,
    total_dies: &mut usize,
    stats: &mut DwarfImportStats,
) {
    let mut entries = resolver.unit.entries();
    loop {
        if *total_dies >= MAX_DWARF_DIES {
            break;
        }
        let next = match entries.next_dfs() {
            Ok(Some((_delta, entry))) => entry,
            Ok(None) => break,
            Err(err) => {
                push_dwarf_warn(
                    resolver.diagnostics,
                    resolver.diag_count,
                    format!("truncated or malformed DWARF DIE stream: {err}"),
                );
                break;
            }
        };
        *total_dies += 1;

        let tag = next.tag();
        let offset = next.offset();
        match tag {
            gimli::DW_TAG_subprogram => {
                import_subprogram(resolver, next, tx, ctx, prov, stats);
            }
            gimli::DW_TAG_base_type
            | gimli::DW_TAG_pointer_type
            | gimli::DW_TAG_structure_type
            | gimli::DW_TAG_union_type
            | gimli::DW_TAG_enumeration_type
            | gimli::DW_TAG_typedef
            | gimli::DW_TAG_array_type => {
                let _resolved = resolver.resolve_offset(offset, tx, 0);
            }
            _ => {}
        }
    }
}

fn import_subprogram<'a>(
    resolver: &mut UnitTypeResolver<'a, '_>,
    entry: &DebuggingInformationEntry<'_, '_, Slice<'a>>,
    tx: &mut ProgramTx<'_>,
    ctx: &DwarfImportCtx,
    prov: &Provenance,
    stats: &mut DwarfImportStats,
) {
    let is_decl = matches!(
        entry.attr_value(gimli::DW_AT_declaration),
        Ok(Some(AttributeValue::Flag(true)))
    );
    if is_decl {
        return;
    }

    let name = read_entry_name(resolver.dwarf, resolver.unit, entry).unwrap_or_default();
    if name.is_empty() {
        return;
    }

    let range_opt = extract_subprogram_range(resolver.dwarf, resolver.unit, entry);
    let Some((raw_start, size)) = range_opt else {
        return;
    };
    if raw_start == 0 {
        return;
    }
    let Some(rebased) = apply_delta(raw_start, ctx.rebase_delta) else {
        return;
    };
    let (norm, _is_thumb) = normalize_code_addr(ctx.arch, rebased);
    let addr = Address::new(ctx.space, norm);

    let is_noreturn = matches!(
        entry.attr_value(gimli::DW_AT_noreturn),
        Ok(Some(AttributeValue::Flag(true)))
    );
    let size_opt = (size > 0).then_some(size);
    let sig_opt = resolver.resolve_subprogram_signature(entry.offset(), entry, tx);
    let cfa_delta = subprogram_frame_base_delta(entry, ctx.arch);
    if let Some(delta) = cfa_delta {
        resolver.import_subprogram_locals(entry.offset(), addr, delta, tx, prov);
    }

    let existing = tx
        .snapshot()
        .functions
        .values()
        .find(|f| f.entry == addr)
        .cloned();

    match existing {
        Some(mut func) => {
            if func.name.is_empty() || func.name.starts_with("sub_") {
                func.name = name;
            }
            if func.size.is_none() {
                func.size = size_opt;
            }
            if is_noreturn {
                func.is_noreturn = true;
            }
            if func.signature.is_none() && sig_opt.is_some() {
                func.signature = sig_opt;
            }
            if let Err(err) = tx.put_function(func) {
                push_dwarf_warn(
                    resolver.diagnostics,
                    resolver.diag_count,
                    format!("failed updating DWARF subprogram at {addr}: {err}"),
                );
            }
        }
        None => {
            let id = tx.alloc_func_id();
            let func = Function::new(id, addr, name.clone(), prov.clone())
                .with_size(size_opt)
                .with_noreturn(is_noreturn)
                .with_signature(sig_opt);
            if let Err(err) = tx.put_function(func) {
                push_dwarf_warn(
                    resolver.diagnostics,
                    resolver.diag_count,
                    format!("failed inserting DWARF subprogram `{name}` at {addr}: {err}"),
                );
            } else {
                stats.functions_added += 1;
            }
            let sym_exists = tx
                .snapshot()
                .symbols
                .values()
                .any(|s| s.addr == addr && s.name == name);
            if !sym_exists {
                match tx.add_symbol(name, addr, size, SymbolKind::Function, None, prov.clone()) {
                    Ok(_sym_id) => stats.symbols_added += 1,
                    Err(err) => push_dwarf_warn(
                        resolver.diagnostics,
                        resolver.diag_count,
                        format!("failed inserting DWARF symbol at {addr}: {err}"),
                    ),
                }
            }
        }
    }
}

fn extract_subprogram_range<'a>(
    dwarf: &Dwarf<Slice<'a>>,
    unit: &Unit<Slice<'a>>,
    entry: &DebuggingInformationEntry<'_, '_, Slice<'a>>,
) -> Option<(u64, u64)> {
    if let Ok(Some(low_val)) = entry.attr_value(gimli::DW_AT_low_pc)
        && let Ok(Some(low)) = dwarf.attr_address(unit, low_val)
    {
        let size = match entry.attr_value(gimli::DW_AT_high_pc) {
            Ok(Some(AttributeValue::Addr(high))) => high.saturating_sub(low),
            Ok(Some(other)) => other.udata_value().unwrap_or(0),
            Ok(None) => 0,
            Err(_err) => 0,
        };
        return Some((low, size));
    }

    if let Ok(mut ranges) = dwarf.die_ranges(unit, entry)
        && let Ok(Some(first)) = ranges.next()
    {
        let size = first.end.saturating_sub(first.begin);
        return Some((first.begin, size));
    }
    None
}

fn read_entry_name<'a>(
    dwarf: &Dwarf<Slice<'a>>,
    unit: &Unit<Slice<'a>>,
    entry: &DebuggingInformationEntry<'_, '_, Slice<'a>>,
) -> Option<String> {
    let Ok(Some(val)) = entry.attr_value(gimli::DW_AT_name) else {
        return None;
    };
    match dwarf.attr_string(unit, val) {
        Ok(s) => Some(String::from_utf8_lossy(s.slice()).into_owned()),
        Err(_err) => None,
    }
}

struct UnitTypeResolver<'a, 'd> {
    dwarf: &'a Dwarf<Slice<'a>>,
    unit: &'a Unit<Slice<'a>>,
    cache: BTreeMap<usize, TypeId>,
    visiting: BTreeSet<usize>,
    diag_count: &'d mut usize,
    diagnostics: &'d mut Vec<LoadDiagnostic>,
}

impl<'a> UnitTypeResolver<'a, '_> {
    fn resolve_unit_ref_attr(
        &self,
        entry: &DebuggingInformationEntry<'_, '_, Slice<'a>>,
        attr_name: gimli::DwAt,
    ) -> Option<UnitOffset<usize>> {
        let Ok(Some(attr)) = entry.attr_value(attr_name) else {
            return None;
        };
        match attr {
            AttributeValue::UnitRef(off) => Some(off),
            AttributeValue::DebugInfoRef(off) => off.to_unit_offset(&self.unit.header),
            _ => None,
        }
    }

    fn resolve_subprogram_signature(
        &mut self,
        offset: UnitOffset<usize>,
        entry: &DebuggingInformationEntry<'_, '_, Slice<'a>>,
        tx: &mut ProgramTx<'_>,
    ) -> Option<TypeId> {
        let origin_off = self
            .resolve_unit_ref_attr(entry, gimli::DW_AT_abstract_origin)
            .or_else(|| self.resolve_unit_ref_attr(entry, gimli::DW_AT_specification));

        let ret = self
            .resolve_attr_type(entry, tx, 0)
            .or_else(|| {
                let off = origin_off?;
                let orig = match self.unit.entry(off) {
                    Ok(e) => e,
                    Err(_err) => return None,
                };
                self.resolve_attr_type(&orig, tx, 0)
            })
            .or_else(|| self.intern(tx, TypeDef::Void))?;

        let (params, variadic) = self.collect_subprogram_params(offset, tx)?;
        let (params, variadic) = if params.is_empty()
            && !variadic
            && let Some(off) = origin_off
        {
            self.collect_subprogram_params(off, tx)
                .unwrap_or((params, variadic))
        } else {
            (params, variadic)
        };

        self.intern(
            tx,
            TypeDef::FuncProto {
                ret,
                params,
                variadic,
                calling_conv: None,
            },
        )
    }

    fn collect_subprogram_params(
        &mut self,
        offset: UnitOffset<usize>,
        tx: &mut ProgramTx<'_>,
    ) -> Option<(Vec<ParamDef>, bool)> {
        let mut params = Vec::new();
        let mut variadic = false;
        let Ok(mut tree) = self.unit.entries_tree(Some(offset)) else {
            return Some((params, variadic));
        };
        let Ok(root) = tree.root() else {
            return Some((params, variadic));
        };
        let mut children = root.children();
        let mut child_count = 0usize;
        while child_count < 1_024 {
            let child_node = match children.next() {
                Ok(Some(node)) => node,
                Ok(None) => break,
                Err(_err) => break,
            };
            child_count += 1;
            let child = child_node.entry();
            match child.tag() {
                gimli::DW_TAG_formal_parameter => {
                    let is_artificial = matches!(
                        child.attr_value(gimli::DW_AT_artificial),
                        Ok(Some(AttributeValue::Flag(true)))
                    );
                    if is_artificial {
                        continue;
                    }
                    let origin_off =
                        self.resolve_unit_ref_attr(child, gimli::DW_AT_abstract_origin);
                    let name = read_entry_name(self.dwarf, self.unit, child)
                        .filter(|s| !s.is_empty())
                        .or_else(|| {
                            let off = origin_off?;
                            let orig = match self.unit.entry(off) {
                                Ok(e) => e,
                                Err(_err) => return None,
                            };
                            read_entry_name(self.dwarf, self.unit, &orig).filter(|s| !s.is_empty())
                        });
                    let ty = self.resolve_attr_type(child, tx, 0).or_else(|| {
                        let off = origin_off?;
                        let orig = match self.unit.entry(off) {
                            Ok(e) => e,
                            Err(_err) => return None,
                        };
                        self.resolve_attr_type(&orig, tx, 0)
                    })?;
                    params.push(ParamDef { name, ty });
                }
                gimli::DW_TAG_unspecified_parameters => {
                    variadic = true;
                }
                _ => {}
            }
        }
        Some((params, variadic))
    }

    fn resolve_attr_type(
        &mut self,
        entry: &DebuggingInformationEntry<'_, '_, Slice<'a>>,
        tx: &mut ProgramTx<'_>,
        depth: usize,
    ) -> Option<TypeId> {
        let attr = match entry.attr_value(gimli::DW_AT_type) {
            Ok(Some(v)) => v,
            Ok(None) => return None,
            Err(err) => {
                push_dwarf_warn(
                    self.diagnostics,
                    self.diag_count,
                    format!("failed reading DW_AT_type: {err}"),
                );
                return None;
            }
        };
        let target = match attr {
            AttributeValue::UnitRef(off) => Some(off),
            AttributeValue::DebugInfoRef(off) => off.to_unit_offset(&self.unit.header),
            _ => None,
        }?;
        self.resolve_offset(target, tx, depth)
    }

    fn resolve_offset(
        &mut self,
        offset: UnitOffset<usize>,
        tx: &mut ProgramTx<'_>,
        depth: usize,
    ) -> Option<TypeId> {
        if let Some(&cached) = self.cache.get(&offset.0) {
            return Some(cached);
        }
        if depth >= MAX_DWARF_TYPE_DEPTH {
            push_dwarf_warn(
                self.diagnostics,
                self.diag_count,
                format!("DWARF type nesting exceeded depth limit ({MAX_DWARF_TYPE_DEPTH})"),
            );
            return None;
        }
        if !self.visiting.insert(offset.0) {
            // Re-entered a non-aggregate DIE (e.g., cyclic typedef or pointer).
            return None;
        }

        let result = self.resolve_offset_inner(offset, tx, depth);
        self.visiting.remove(&offset.0);
        if let Some(id) = result {
            self.cache.insert(offset.0, id);
        }
        result
    }

    fn intern(&mut self, tx: &mut ProgramTx<'_>, def: TypeDef) -> Option<TypeId> {
        match tx.intern_type(def) {
            Ok(id) => Some(id),
            Err(err) => {
                push_dwarf_warn(
                    self.diagnostics,
                    self.diag_count,
                    format!("skipping invalid DWARF type: {err}"),
                );
                None
            }
        }
    }

    fn resolve_offset_inner(
        &mut self,
        offset: UnitOffset<usize>,
        tx: &mut ProgramTx<'_>,
        depth: usize,
    ) -> Option<TypeId> {
        let entry = match self.unit.entry(offset) {
            Ok(e) => e,
            Err(err) => {
                push_dwarf_warn(
                    self.diagnostics,
                    self.diag_count,
                    format!("malformed DWARF DIE at offset {:#x}: {err}", offset.0),
                );
                return None;
            }
        };

        match entry.tag() {
            gimli::DW_TAG_base_type => self.resolve_base_type(&entry, tx),
            gimli::DW_TAG_pointer_type
            | gimli::DW_TAG_reference_type
            | gimli::DW_TAG_rvalue_reference_type => self.resolve_pointer_type(&entry, tx, depth),
            gimli::DW_TAG_const_type
            | gimli::DW_TAG_volatile_type
            | gimli::DW_TAG_restrict_type
            | gimli::DW_TAG_atomic_type => match self.resolve_attr_type(&entry, tx, depth + 1) {
                Some(inner) => Some(inner),
                None => self.intern(tx, TypeDef::Void),
            },
            gimli::DW_TAG_typedef => {
                let target = self
                    .resolve_attr_type(&entry, tx, depth + 1)
                    .or_else(|| self.intern(tx, TypeDef::Void))?;
                let name = read_entry_name(self.dwarf, self.unit, &entry).unwrap_or_default();
                if name.is_empty() {
                    Some(target)
                } else {
                    self.intern(tx, TypeDef::Typedef { name, target })
                }
            }
            gimli::DW_TAG_structure_type => self.resolve_aggregate(offset, &entry, tx, depth, true),
            gimli::DW_TAG_union_type => self.resolve_aggregate(offset, &entry, tx, depth, false),
            gimli::DW_TAG_array_type => self.resolve_array(offset, &entry, tx, depth),
            gimli::DW_TAG_enumeration_type => self.resolve_enum(offset, &entry, tx),
            gimli::DW_TAG_unspecified_type => self.intern(tx, TypeDef::Void),
            _ => None,
        }
    }

    fn resolve_base_type(
        &mut self,
        entry: &DebuggingInformationEntry<'_, '_, Slice<'a>>,
        tx: &mut ProgramTx<'_>,
    ) -> Option<TypeId> {
        let byte_size = read_udata(entry, gimli::DW_AT_byte_size).unwrap_or(0);
        let bits_u64 = byte_size.saturating_mul(8);
        let encoding = match entry.attr_value(gimli::DW_AT_encoding) {
            Ok(Some(AttributeValue::Encoding(enc))) => enc,
            Ok(Some(other)) => gimli::DwAte(other.udata_value().unwrap_or(0) as u8),
            Ok(None) => gimli::DW_ATE_unsigned,
            Err(_err) => gimli::DW_ATE_unsigned,
        };

        let def = match encoding {
            gimli::DW_ATE_boolean => TypeDef::Bool,
            gimli::DW_ATE_float => {
                let bits = u32::try_from(bits_u64).unwrap_or(0);
                if bits == 0 || bits > MAX_FLOAT_BITS || !bits.is_multiple_of(8) {
                    push_dwarf_warn(
                        self.diagnostics,
                        self.diag_count,
                        format!("unsupported DWARF float width {bits_u64} bits"),
                    );
                    return None;
                }
                TypeDef::Float { bits }
            }
            gimli::DW_ATE_signed | gimli::DW_ATE_signed_char => {
                let bits = u32::try_from(bits_u64.clamp(1, u64::from(MAX_INT_BITS))).unwrap_or(32);
                TypeDef::Int { bits, signed: true }
            }
            _ => {
                let bits = u32::try_from(bits_u64.clamp(1, u64::from(MAX_INT_BITS))).unwrap_or(32);
                TypeDef::Int {
                    bits,
                    signed: false,
                }
            }
        };
        self.intern(tx, def)
    }

    fn resolve_pointer_type(
        &mut self,
        entry: &DebuggingInformationEntry<'_, '_, Slice<'a>>,
        tx: &mut ProgramTx<'_>,
        depth: usize,
    ) -> Option<TypeId> {
        let default_ptr = u32::from(self.unit.header.address_size()).max(1);
        let size = read_udata(entry, gimli::DW_AT_byte_size)
            .and_then(u64_to_u32)
            .filter(|&v| v > 0 && v <= 64)
            .unwrap_or(default_ptr);
        let pointee = match self.resolve_attr_type(entry, tx, depth + 1) {
            Some(p) => p,
            None => self.intern(tx, TypeDef::Void)?,
        };
        self.intern(tx, TypeDef::Pointer { pointee, size })
    }

    fn resolve_aggregate(
        &mut self,
        offset: UnitOffset<usize>,
        entry: &DebuggingInformationEntry<'_, '_, Slice<'a>>,
        tx: &mut ProgramTx<'_>,
        depth: usize,
        is_struct: bool,
    ) -> Option<TypeId> {
        let name = read_entry_name(self.dwarf, self.unit, entry).unwrap_or_default();
        let is_decl = matches!(
            entry.attr_value(gimli::DW_AT_declaration),
            Ok(Some(AttributeValue::Flag(true)))
        );

        // Pre-declare BEFORE recursing into members so self-referential structs (`Node *next`)
        // resolve directly to `id` via `self.cache`.
        let id = if is_struct {
            tx.declare_struct(name)
        } else {
            tx.declare_union(name)
        };
        self.cache.insert(offset.0, id);

        if is_decl {
            return Some(id);
        }

        let mut fields = Vec::new();
        let mut max_end = 0u64;
        let mut max_align = 1u32;

        match self.unit.entries_tree(Some(offset)) {
            Ok(mut tree) => {
                if let Ok(root) = tree.root() {
                    let mut children = root.children();
                    let mut child_count = 0usize;
                    loop {
                        if child_count >= 4_096 {
                            push_dwarf_warn(
                                self.diagnostics,
                                self.diag_count,
                                "aggregate exceeded 4,096 members; truncating".to_string(),
                            );
                            break;
                        }
                        let child_node = match children.next() {
                            Ok(Some(node)) => node,
                            Ok(None) => break,
                            Err(err) => {
                                push_dwarf_warn(
                                    self.diagnostics,
                                    self.diag_count,
                                    format!("malformed DWARF member node: {err}"),
                                );
                                break;
                            }
                        };
                        child_count += 1;
                        let child = child_node.entry();
                        if child.tag() != gimli::DW_TAG_member {
                            continue;
                        }
                        let member_name =
                            read_entry_name(self.dwarf, self.unit, child).unwrap_or_default();
                        let member_offset = read_member_offset(child).unwrap_or(0);
                        let Some(member_ty) = self.resolve_attr_type(child, tx, depth + 1) else {
                            continue;
                        };
                        if let Ok(Some(sz)) = tx.snapshot().types.size_of(member_ty) {
                            max_end = max_end.max(member_offset.saturating_add(sz));
                        }
                        if let Ok(Some(al)) = tx.snapshot().types.align_of(member_ty) {
                            max_align = max_align.max(al);
                        }
                        fields.push(FieldDef {
                            name: member_name,
                            offset: member_offset,
                            ty: member_ty,
                        });
                    }
                }
            }
            Err(err) => {
                push_dwarf_warn(
                    self.diagnostics,
                    self.diag_count,
                    format!("failed opening DWARF aggregate tree: {err}"),
                );
            }
        }

        let size = read_udata(entry, gimli::DW_AT_byte_size).unwrap_or(max_end);
        let align = read_udata(entry, gimli::DW_AT_alignment)
            .and_then(u64_to_u32)
            .filter(|&v| v > 0 && v.is_power_of_two())
            .unwrap_or_else(|| max_align.max(1).next_power_of_two());

        let define_res = if is_struct {
            tx.define_struct(id, fields, size, align, false)
        } else {
            tx.define_union(id, fields, size, align)
        };
        if let Err(err) = define_res {
            push_dwarf_warn(
                self.diagnostics,
                self.diag_count,
                format!("leaving DWARF aggregate {id} opaque after error: {err}"),
            );
        }
        Some(id)
    }

    fn resolve_array(
        &mut self,
        offset: UnitOffset<usize>,
        entry: &DebuggingInformationEntry<'_, '_, Slice<'a>>,
        tx: &mut ProgramTx<'_>,
        depth: usize,
    ) -> Option<TypeId> {
        let elem = self.resolve_attr_type(entry, tx, depth + 1)?;
        let mut len = 0u64;
        if let Ok(mut tree) = self.unit.entries_tree(Some(offset))
            && let Ok(root) = tree.root()
        {
            let mut children = root.children();
            while let Ok(Some(node)) = children.next() {
                let child = node.entry();
                if child.tag() == gimli::DW_TAG_subrange_type {
                    if let Some(count) = read_udata(child, gimli::DW_AT_count) {
                        len = count;
                    } else if let Some(upper) = read_udata(child, gimli::DW_AT_upper_bound) {
                        len = upper.saturating_add(1);
                    }
                    break;
                }
            }
        }
        self.intern(tx, TypeDef::Array { elem, len })
    }

    fn resolve_enum(
        &mut self,
        offset: UnitOffset<usize>,
        entry: &DebuggingInformationEntry<'_, '_, Slice<'a>>,
        tx: &mut ProgramTx<'_>,
    ) -> Option<TypeId> {
        let name = read_entry_name(self.dwarf, self.unit, entry).unwrap_or_default();
        let byte_size = read_udata(entry, gimli::DW_AT_byte_size).unwrap_or(4);
        let repr_bits = u32::try_from(
            byte_size
                .saturating_mul(8)
                .clamp(1, u64::from(MAX_ENUM_BITS)),
        )
        .unwrap_or(32);
        let mut variants = Vec::new();
        let mut signed = false;
        if let Ok(mut tree) = self.unit.entries_tree(Some(offset))
            && let Ok(root) = tree.root()
        {
            let mut children = root.children();
            while let Ok(Some(node)) = children.next() {
                let child = node.entry();
                if child.tag() != gimli::DW_TAG_enumerator {
                    continue;
                }
                let vname = read_entry_name(self.dwarf, self.unit, child).unwrap_or_default();
                let val = match child.attr_value(gimli::DW_AT_const_value) {
                    Ok(Some(v)) => {
                        if let Some(s) = v.sdata_value() {
                            if s < 0 {
                                signed = true;
                            }
                            i128::from(s)
                        } else if let Some(u) = v.udata_value() {
                            i128::from(u)
                        } else {
                            0
                        }
                    }
                    Ok(None) => 0,
                    Err(_err) => 0,
                };
                variants.push((vname, val));
            }
        }
        self.intern(
            tx,
            TypeDef::Enum {
                name,
                repr_bits,
                signed,
                variants,
            },
        )
    }

    /// Import `DW_TAG_variable` locals with constant `DW_OP_fbreg` locations (directly under
    /// `offset` or nested `DW_TAG_lexical_block`s) as `dwarf.local.<idx>` annotations on
    /// `func_addr`, encoding `<entry_sp_offset>:<type_id>:<name>`.
    fn import_subprogram_locals(
        &mut self,
        offset: UnitOffset<usize>,
        func_addr: Address,
        cfa_delta: i64,
        tx: &mut ProgramTx<'_>,
        prov: &Provenance,
    ) {
        let mut locals: Vec<(i64, u64, String)> = Vec::new();
        self.collect_fbreg_locals(offset, cfa_delta, tx, 0, &mut locals);
        if locals.is_empty() {
            return;
        }
        locals.sort();
        locals.dedup();
        for (idx, (sp_off, tid, name)) in locals.into_iter().take(256).enumerate() {
            let ann = gndli_core::Annotation {
                addr: func_addr,
                key: format!("dwarf.local.{idx}"),
                text: format!("{sp_off}:{tid}:{name}"),
                provenance: prov.clone(),
            };
            if let Err(err) = tx.put_annotation(ann) {
                push_dwarf_warn(
                    self.diagnostics,
                    self.diag_count,
                    format!("failed storing DWARF local annotation at {func_addr}: {err}"),
                );
                break;
            }
        }
    }

    fn collect_fbreg_locals(
        &mut self,
        offset: UnitOffset<usize>,
        cfa_delta: i64,
        tx: &mut ProgramTx<'_>,
        depth: usize,
        out: &mut Vec<(i64, u64, String)>,
    ) {
        if depth > 4 || out.len() >= 256 {
            return;
        }
        let Ok(mut tree) = self.unit.entries_tree(Some(offset)) else {
            return;
        };
        let Ok(root) = tree.root() else {
            return;
        };
        let mut lex_blocks = Vec::new();
        let mut children = root.children();
        let mut scanned = 0usize;
        while scanned < 1_024 && out.len() < 256 {
            let child_node = match children.next() {
                Ok(Some(n)) => n,
                Ok(None) | Err(_) => break, // HYGIENE: malformed sibling terminates local scan gracefully
            };
            scanned += 1;
            let child = child_node.entry();
            match child.tag() {
                gimli::DW_TAG_lexical_block | gimli::DW_TAG_inlined_subroutine => {
                    lex_blocks.push(child.offset());
                }
                gimli::DW_TAG_variable => {
                    let is_art = matches!(
                        child.attr_value(gimli::DW_AT_artificial),
                        Ok(Some(AttributeValue::Flag(true)))
                    );
                    if is_art {
                        continue;
                    }
                    let Some(fbreg) = read_fbreg_offset(child) else {
                        continue;
                    };
                    let origin_off =
                        self.resolve_unit_ref_attr(child, gimli::DW_AT_abstract_origin);
                    let Some(name) = read_entry_name(self.dwarf, self.unit, child)
                        .filter(|s| !s.is_empty())
                        .or_else(|| {
                            let off = origin_off?;
                            let orig = match self.unit.entry(off) {
                                Ok(e) => e,
                                Err(_err) => return None,
                            };
                            read_entry_name(self.dwarf, self.unit, &orig).filter(|s| !s.is_empty())
                        })
                    else {
                        continue;
                    };
                    if name.bytes().any(|b| b == b':' || b.is_ascii_whitespace()) {
                        continue;
                    }
                    let Some(ty) = self.resolve_attr_type(child, tx, 0).or_else(|| {
                        let off = origin_off?;
                        let orig = match self.unit.entry(off) {
                            Ok(e) => e,
                            Err(_err) => return None,
                        };
                        self.resolve_attr_type(&orig, tx, 0)
                    }) else {
                        continue;
                    };
                    if let Some(sp_off) = fbreg.checked_add(cfa_delta) {
                        out.push((sp_off, ty.0, name));
                    }
                }
                _ => {}
            }
        }
        for blk_off in lex_blocks {
            self.collect_fbreg_locals(blk_off, cfa_delta, tx, depth + 1, out);
        }
    }
}

fn subprogram_frame_base_delta<'a>(
    entry: &DebuggingInformationEntry<'_, '_, Slice<'a>>,
    arch: ArchId,
) -> Option<i64> {
    let Ok(Some(AttributeValue::Exprloc(mut expr))) = entry.attr_value(gimli::DW_AT_frame_base)
    else {
        return None;
    };
    let Ok(op) = expr.0.read_u8() else {
        return None;
    };
    if gimli::DwOp(op) == gimli::DW_OP_call_frame_cfa && expr.0.is_empty() {
        return Some(match arch {
            ArchId::X86_64 => 8,
            ArchId::X86 => 4,
            _ => 0,
        });
    }
    None
}

fn read_fbreg_offset<'a>(entry: &DebuggingInformationEntry<'_, '_, Slice<'a>>) -> Option<i64> {
    let Ok(Some(AttributeValue::Exprloc(mut expr))) = entry.attr_value(gimli::DW_AT_location)
    else {
        return None;
    };
    let Ok(op) = expr.0.read_u8() else {
        return None;
    };
    if gimli::DwOp(op) != gimli::DW_OP_fbreg {
        return None;
    }
    let Ok(off) = expr.0.read_sleb128() else {
        return None;
    };
    expr.0.is_empty().then_some(off)
}

fn read_udata<'a>(
    entry: &DebuggingInformationEntry<'_, '_, Slice<'a>>,
    attr: gimli::DwAt,
) -> Option<u64> {
    let Ok(Some(v)) = entry.attr_value(attr) else {
        return None;
    };
    v.udata_value()
}

fn read_member_offset<'a>(entry: &DebuggingInformationEntry<'_, '_, Slice<'a>>) -> Option<u64> {
    let Ok(Some(val)) = entry.attr_value(gimli::DW_AT_data_member_location) else {
        return None;
    };
    if let Some(u) = val.udata_value() {
        return Some(u);
    }
    if let AttributeValue::Exprloc(mut expr) = val {
        let Ok(op) = expr.0.read_u8() else {
            return None;
        };
        if gimli::DwOp(op) == gimli::DW_OP_plus_uconst
            && let Ok(off) = expr.0.read_uleb128()
        {
            return Some(off);
        }
    }
    None
}

fn import_unit_lines(
    resolver: &mut UnitTypeResolver<'_, '_>,
    tx: &mut ProgramTx<'_>,
    ctx: &DwarfImportCtx,
    prov: &Provenance,
    total_lines: &mut usize,
) {
    let dwarf = resolver.dwarf;
    let unit = resolver.unit;
    let diagnostics = &mut *resolver.diagnostics;
    let diag_count = &mut *resolver.diag_count;
    let Some(program) = unit.line_program.clone() else {
        return;
    };
    let mut rows = program.rows();
    loop {
        if *total_lines >= MAX_DWARF_LINES {
            push_dwarf_warn(
                diagnostics,
                diag_count,
                format!("reached DWARF line-table limit ({MAX_DWARF_LINES}); truncating"),
            );
            break;
        }
        let (header, row) = match rows.next_row() {
            Ok(Some(pair)) => pair,
            Ok(None) => break,
            Err(err) => {
                push_dwarf_warn(
                    diagnostics,
                    diag_count,
                    format!("malformed DWARF line program row: {err}"),
                );
                break;
            }
        };
        if row.end_sequence() {
            continue;
        }
        let Some(line) = row.line() else {
            continue;
        };
        let Some(rebased) = apply_delta(row.address(), ctx.rebase_delta) else {
            continue;
        };
        let (norm, _is_thumb) = normalize_code_addr(ctx.arch, rebased);
        let addr = Address::new(ctx.space, norm);
        let file_name = match row.file(header) {
            Some(file_entry) => match dwarf.attr_string(unit, file_entry.path_name()) {
                Ok(s) => String::from_utf8_lossy(s.slice()).into_owned(),
                Err(_err) => "<unknown>".to_string(),
            },
            None => "<unknown>".to_string(),
        };
        let text = format!("{file_name}:{line}");
        let ann = gndli_core::Annotation {
            addr,
            key: "dwarf.line".to_string(),
            text,
            provenance: prov.clone(),
        };
        if tx.put_annotation(ann).is_ok() {
            *total_lines += 1;
        }
    }
}

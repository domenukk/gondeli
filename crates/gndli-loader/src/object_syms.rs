//! Symbol, import/export, section, and entry-point import for `object_load`.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Address, Annotation, ArchId, ProgramTx, Provenance, SymbolId, SymbolKind};
use object::elf::{STB_GLOBAL, STB_LOCAL, STB_WEAK};
use object::{
    File, Object, ObjectSection, ObjectSegment, ObjectSymbol, SectionKind, Symbol, SymbolFlags,
    SymbolKind as ObjSymKind, SymbolScope, SymbolSection,
};

use crate::elf_extra::{apply_delta, classify_mapping_symbol_for_arch, has_exact_paint};
use crate::error::LoaderError;
use crate::object_load::LoadContext;
use crate::object_meta::collect_pe_imports;
use crate::raw::{normalize_code_addr, point_thumb_paint};
use crate::recipe::{BinaryFormat, DiagnosticKind, LoadDiagnostic};

/// Bit shift extracting ELF `STB_*` binding from `st_info`.
const ELF_ST_BIND_SHIFT: u8 = 4;

/// Binding precedence for choosing the canonical function name at a shared VA (smaller wins).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum BindingRank {
    Global = 0,
    Weak = 1,
    Local = 2,
}

/// Deterministic sort key for canonical function selection at a shared VA (smaller wins).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct FuncNameKey {
    binding: BindingRank,
    is_synthetic: bool,
    name: String,
}

struct SizedAlias {
    key: FuncNameKey,
    size: u64,
}

struct FuncCandidate {
    key: FuncNameKey,
    /// Highest-precedence alias with `size > 0` (order-independent; ties break by larger size).
    best_sized: Option<SizedAlias>,
    is_thumb: bool,
}

fn symbol_binding_rank(sym: &Symbol<'_, '_>) -> BindingRank {
    if let SymbolFlags::Elf { st_info, .. } = sym.flags() {
        return match st_info >> ELF_ST_BIND_SHIFT {
            STB_GLOBAL => BindingRank::Global,
            STB_WEAK => BindingRank::Weak,
            STB_LOCAL => BindingRank::Local,
            _ => BindingRank::Local,
        };
    }
    if sym.is_local() {
        BindingRank::Local
    } else if sym.is_weak() {
        BindingRank::Weak
    } else if sym.is_global() {
        BindingRank::Global
    } else {
        BindingRank::Local
    }
}

fn has_hex_suffix(name: &str, prefix: &str) -> bool {
    name.strip_prefix(prefix)
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn has_digit_suffix(name: &str, prefix: &str) -> bool {
    name.strip_prefix(prefix)
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

fn is_synthetic_func_name(name: &str) -> bool {
    name.starts_with(".L")
        || name.starts_with('$')
        || has_hex_suffix(name, "sub_")
        || has_hex_suffix(name, "FUN_")
        || has_hex_suffix(name, "loc_")
        || has_digit_suffix(name, "ltmp")
}

/// Counts and symbol-index maps returned by [`import_symbols`].
pub(crate) struct ImportedSymbols {
    pub symbols: usize,
    pub functions: usize,
    pub static_map: BTreeMap<usize, SymbolId>,
    pub dyn_map: BTreeMap<usize, SymbolId>,
}

/// Import static symbols, dynamic symbols, imports, exports, and section boundary symbols.
pub(crate) fn import_symbols(
    file: &File<'_>,
    bytes: &[u8],
    ctx: &LoadContext,
    prov: &Provenance,
    tx: &mut ProgramTx<'_>,
    diagnostics: &mut Vec<LoadDiagnostic>,
) -> Result<ImportedSymbols, LoaderError> {
    let mut out = ImportedSymbols {
        symbols: 0,
        functions: 0,
        static_map: BTreeMap::new(),
        dyn_map: BTreeMap::new(),
    };
    let mut func_candidates: BTreeMap<Address, FuncCandidate> = BTreeMap::new();
    let mut seen_imports: BTreeSet<String> = BTreeSet::new();
    let mut seen_exports: BTreeSet<(Address, String)> = BTreeSet::new();

    let mut has_static_sym = false;
    for sym in file.symbols() {
        has_static_sym = true;
        if let Some(id) = ingest_symbol(&sym, false, ctx, prov, tx, &mut func_candidates, &mut out)?
        {
            out.static_map.insert(sym.index().0, id);
        }
    }

    if !has_static_sym && ctx.format == BinaryFormat::Elf {
        diagnostics.push(LoadDiagnostic::note(
            DiagnosticKind::StrippedSymbols,
            None,
            "binary has no static symbol table (.symtab); relying on dynamic symbols/entry points",
        ));
    }

    for sym in file.dynamic_symbols() {
        if let Some(id) = ingest_symbol(&sym, true, ctx, prov, tx, &mut func_candidates, &mut out)?
        {
            out.dyn_map.insert(sym.index().0, id);
            if sym.is_undefined()
                && let Ok(name) = sym.name()
                && !name.is_empty()
            {
                seen_imports.insert(name.to_string());
            }
        }
    }

    // Emit canonical functions in ascending VA order after resolving binding precedence across
    // both static and dynamic symbol tables (`STB_GLOBAL` > `STB_WEAK` > `STB_LOCAL`).
    for (addr, cand) in func_candidates {
        let _func_id = tx.add_function(
            addr,
            cand.key.name,
            cand.best_sized.map(|s| s.size),
            None,
            prov.clone(),
        )?;
        out.functions += 1;
        if cand.is_thumb
            && let Some(paint) = point_thumb_paint(ctx.arch, addr, true, prov.clone())
        {
            tx.put_context_paint(paint)?;
        }
    }

    if ctx.format == BinaryFormat::Pe {
        for imp in collect_pe_imports(file, bytes, ctx.rebase_delta, diagnostics) {
            let _id = tx.add_symbol(
                imp.full_name,
                Address::new(ctx.space, imp.iat_va),
                imp.slot_size,
                SymbolKind::Import,
                None,
                prov.clone(),
            )?;
            out.symbols += 1;
        }
    } else {
        match file.imports() {
            Ok(imports) => {
                for imp in imports {
                    let name = String::from_utf8_lossy(imp.name()).into_owned();
                    if name.is_empty() || !seen_imports.insert(name.clone()) {
                        continue;
                    }
                    let lib = String::from_utf8_lossy(imp.library());
                    let full_name = if lib.is_empty() {
                        name
                    } else {
                        format!("{lib}!{name}")
                    };
                    let _id = tx.add_symbol(
                        full_name,
                        Address::new(ctx.space, 0),
                        0,
                        SymbolKind::Import,
                        None,
                        prov.clone(),
                    )?;
                    out.symbols += 1;
                }
            }
            Err(err) => {
                diagnostics.push(LoadDiagnostic::warning(
                    DiagnosticKind::General,
                    None,
                    format!("failed enumerating imports: {err}"),
                ));
            }
        }
    }

    match file.exports() {
        Ok(exports) => {
            for exp in exports {
                let name = String::from_utf8_lossy(exp.name()).into_owned();
                if name.is_empty() {
                    continue;
                }
                let Some(rebased) = apply_delta(exp.address(), ctx.rebase_delta) else {
                    continue;
                };
                let (norm, is_thumb) = normalize_code_addr(ctx.arch, rebased);
                let addr = Address::new(ctx.space, norm);
                if !seen_exports.insert((addr, name.clone())) {
                    continue;
                }
                let _id = tx.add_symbol(
                    name.clone(),
                    addr,
                    0,
                    SymbolKind::Export,
                    None,
                    prov.clone(),
                )?;
                out.symbols += 1;
                if is_thumb
                    && !has_exact_paint(tx, addr)
                    && let Some(paint) = point_thumb_paint(ctx.arch, addr, true, prov.clone())
                {
                    tx.put_context_paint(paint)?;
                }
            }
        }
        Err(err) => {
            diagnostics.push(LoadDiagnostic::warning(
                DiagnosticKind::General,
                None,
                format!("failed enumerating exports: {err}"),
            ));
        }
    }

    // Record mapped named sections as `SymbolKind::Section` anchors.
    for sec in file.sections() {
        if sec.size() == 0 {
            continue;
        }
        let is_alloc = matches!(
            sec.kind(),
            SectionKind::Text
                | SectionKind::Data
                | SectionKind::ReadOnlyData
                | SectionKind::ReadOnlyString
                | SectionKind::UninitializedData
                | SectionKind::Common
                | SectionKind::ReadOnlyDataWithRel
                | SectionKind::Tls
                | SectionKind::UninitializedTls
        );
        if !is_alloc {
            continue;
        }
        let Ok(name) = sec.name() else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        let sec_delta = ctx
            .section_offsets
            .get(&sec.index().0)
            .copied()
            .unwrap_or(0);
        let Some(total_delta) = ctx.rebase_delta.checked_add(sec_delta) else {
            continue;
        };
        let Some(rebased) = apply_delta(sec.address(), total_delta) else {
            continue;
        };
        let addr = Address::new(ctx.space, rebased);
        let _id = tx.add_symbol(
            name.to_string(),
            addr,
            sec.size(),
            SymbolKind::Section,
            None,
            prov.clone(),
        )?;
        out.symbols += 1;
    }

    Ok(out)
}

fn ingest_symbol(
    sym: &Symbol<'_, '_>,
    is_dynamic: bool,
    ctx: &LoadContext,
    prov: &Provenance,
    tx: &mut ProgramTx<'_>,
    func_candidates: &mut BTreeMap<Address, FuncCandidate>,
    out: &mut ImportedSymbols,
) -> Result<Option<SymbolId>, LoaderError> {
    let Ok(name) = sym.name() else {
        return Ok(None);
    };
    if name.is_empty() {
        return Ok(None);
    }

    let is_arm_mapping = ctx.format == BinaryFormat::Elf
        && classify_mapping_symbol_for_arch(ctx.arch, name).is_some();

    let kind = if is_arm_mapping {
        SymbolKind::Mapping
    } else if sym.is_undefined() {
        SymbolKind::Import
    } else {
        match sym.kind() {
            ObjSymKind::Text => SymbolKind::Function,
            ObjSymKind::Data | ObjSymKind::Tls => SymbolKind::Data,
            ObjSymKind::Section => SymbolKind::Section,
            ObjSymKind::Label => SymbolKind::Label,
            ObjSymKind::File => return Ok(None),
            ObjSymKind::Unknown => {
                if is_dynamic && matches!(sym.scope(), SymbolScope::Dynamic) {
                    SymbolKind::Export
                } else {
                    SymbolKind::Unknown
                }
            }
            _ => SymbolKind::Unknown,
        }
    };

    let raw_addr = sym.address();
    let (norm_offset, is_thumb_func) =
        if sym.is_undefined() || matches!(sym.section(), SymbolSection::Absolute) {
            (raw_addr, false)
        } else {
            let sec_delta = match sym.section() {
                SymbolSection::Section(sec_idx) => {
                    ctx.section_offsets.get(&sec_idx.0).copied().unwrap_or(0)
                }
                _ => 0,
            };
            let Some(total_delta) = ctx.rebase_delta.checked_add(sec_delta) else {
                return Ok(None);
            };
            let Some(rebased) = apply_delta(raw_addr, total_delta) else {
                return Ok(None);
            };
            if kind == SymbolKind::Function {
                let odd = matches!(ctx.arch, ArchId::Arm | ArchId::Thumb) && (rebased & 1) != 0;
                let (norm, _) = normalize_code_addr(ctx.arch, rebased);
                (norm, odd)
            } else {
                (rebased, false)
            }
        };

    let addr = Address::new(ctx.space, norm_offset);
    let sym_id = tx.add_symbol(name.to_string(), addr, sym.size(), kind, None, prov.clone())?;
    out.symbols += 1;

    if kind == SymbolKind::Function && sym.is_definition() && norm_offset != 0 {
        let key = FuncNameKey {
            binding: symbol_binding_rank(sym),
            is_synthetic: is_synthetic_func_name(name),
            name: name.to_string(),
        };
        let sym_size = sym.size();
        match func_candidates.get_mut(&addr) {
            Some(existing) => {
                existing.is_thumb |= is_thumb_func;
                if sym_size > 0 {
                    let replace = match &existing.best_sized {
                        None => true,
                        Some(prev) => key < prev.key || (key == prev.key && sym_size > prev.size),
                    };
                    if replace {
                        existing.best_sized = Some(SizedAlias {
                            key: key.clone(),
                            size: sym_size,
                        });
                    }
                }
                if key < existing.key {
                    existing.key = key;
                }
            }
            None => {
                let best_sized = (sym_size > 0).then(|| SizedAlias {
                    key: key.clone(),
                    size: sym_size,
                });
                func_candidates.insert(
                    addr,
                    FuncCandidate {
                        key,
                        best_sized,
                        is_thumb: is_thumb_func,
                    },
                );
            }
        }
    }

    Ok(Some(sym_id))
}

/// Register the primary container entry point plus any caller-supplied entry-point hints.
pub(crate) fn register_entry_points(
    file: &File<'_>,
    ctx: &LoadContext,
    extra_hints: &[u64],
    prov: &Provenance,
    tx: &mut ProgramTx<'_>,
    entry_points: &mut Vec<Address>,
) -> Result<(usize, usize), LoaderError> {
    let mut counts = EntryCounts {
        syms_added: 0,
        funcs_added: 0,
    };

    let raw_entry = resolve_primary_entry(file, ctx);
    if raw_entry != 0
        && let Some(rebased) = apply_delta(raw_entry, ctx.rebase_delta)
    {
        add_one_entry(rebased, ctx, "_start", prov, tx, entry_points, &mut counts)?;
    }

    for &hint in extra_hints {
        let label = format!("entry_{hint:x}");
        add_one_entry(hint, ctx, &label, prov, tx, entry_points, &mut counts)?;
    }

    Ok((counts.syms_added, counts.funcs_added))
}

struct EntryCounts {
    syms_added: usize,
    funcs_added: usize,
}

fn resolve_primary_entry(file: &File<'_>, ctx: &LoadContext) -> u64 {
    let raw = file.entry();
    if raw == 0 || ctx.format != BinaryFormat::MachO {
        return raw;
    }
    // `object::MachOFile::entry()` returns `LC_MAIN::entryoff` relative to the `__TEXT` segment
    // (file offset 0) rather than adding `__TEXT.vmaddr`.
    let text_vmaddr = file
        .segments()
        .find(|seg| seg.name().unwrap_or(None) == Some("__TEXT"))
        .map_or(ctx.default_base, |seg| seg.address());
    text_vmaddr.checked_add(raw).unwrap_or(0)
}

fn add_one_entry(
    raw: u64,
    ctx: &LoadContext,
    default_name: &str,
    prov: &Provenance,
    tx: &mut ProgramTx<'_>,
    entry_points: &mut Vec<Address>,
    counts: &mut EntryCounts,
) -> Result<(), LoaderError> {
    let arch = ctx.arch;
    let space = ctx.space;
    let odd_thumb = matches!(arch, ArchId::Arm | ArchId::Thumb) && (raw & 1) != 0;
    let (norm, _) = normalize_code_addr(arch, raw);
    let addr = Address::new(space, norm);
    if !entry_points.contains(&addr) {
        entry_points.push(addr);
    }
    tx.put_annotation(Annotation {
        addr,
        key: "loader.entry".to_string(),
        text: default_name.to_string(),
        provenance: prov.clone(),
    })?;
    let has_func = tx.snapshot().functions.values().any(|f| f.entry == addr);
    if !has_func {
        let _sid = tx.add_symbol(
            default_name.to_string(),
            addr,
            0,
            SymbolKind::Function,
            None,
            prov.clone(),
        )?;
        let _fid = tx.add_function(addr, default_name.to_string(), None, None, prov.clone())?;
        counts.syms_added += 1;
        counts.funcs_added += 1;
    }
    if odd_thumb
        && !has_exact_paint(tx, addr)
        && let Some(paint) = point_thumb_paint(arch, addr, true, prov.clone())
    {
        tx.put_context_paint(paint)?;
    }
    Ok(())
}

//! Clean-room MSVC RTTI (32-bit absolute VA & 64-bit RVA) seeder and `LIB:*` library-boundary
//! demarcation via [`crate::FidIndex`].
//!
//! Strictly bounds-checked, deterministic (`BTreeMap`/`BTreeSet` on public/output boundaries,
//! `FastMap`/`FastSet` on internal membership lookups), `#![forbid(unsafe_code)]`, and
//! `wasm32-unknown-unknown`-clean.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    Address, Annotation, Confidence, Endianness, FuncId, Perms, ProgramDb, ProgramView, Provenance,
    ProvenanceKind, SymbolKind, new_fast_set, read_u32_le,
};
use serde::{Deserialize, Serialize};

use crate::error::LoaderError;
use crate::fid::{FidIndex, FidMatchKind, FunctionSig, MaskRule};
use crate::seeders::{read_ptr_end, scan_vtables};

/// Annotation key written by [`seed_msvc_rtti_into`].
pub const MSVC_RTTI_KEY: &str = "msvc.rtti";

/// Annotation key written by [`seed_library_demarcations`].
pub const LIB_BOUNDARY_KEY: &str = "lib.boundary";

const MAX_MSVC_NAME_LEN: usize = 1_024;
const MAX_MSVC_BASE_CLASSES: u32 = 256;
const MAX_MSVC_COLLECTED_BASES: usize = 32;
const MAX_FUNC_SIG_BYTES: u64 = 1024 * 1024;
const MAX_LIB_REGION_GAP: u64 = 64;

// ---------------------------------------------------------------------------
// 1. MSVC RTTI (`RTTICompleteObjectLocator` / `TypeDescriptor` / `ClassHierarchy`)
// ---------------------------------------------------------------------------

/// Kind encoded in the prefix of a decorated MSVC RTTI type descriptor name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MsvcTypeKind {
    /// `.?AV...` (`class`).
    Class,
    /// `.?AU...` (`struct`).
    Struct,
    /// `.?AT...` (`union`).
    Union,
    /// `.?AW...` (`enum`).
    Enum,
}

/// Resolved MSVC RTTI descriptor anchored at an `RTTICompleteObjectLocator` (COL).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MsvcRttiInfo {
    /// Address of the `RTTICompleteObjectLocator`.
    pub col_addr: Address,
    /// Optional address of the owning vftable's first virtual-method slot.
    pub vtable_addr: Option<Address>,
    /// Address of the referenced `RTTITypeDescriptor`.
    pub type_desc_addr: Address,
    /// Raw decorated MSVC type name (e.g., `".?AVWidget@ui@@"`).
    pub raw_name: String,
    /// Clean-room demangled type name (e.g., `"ui::Widget"`).
    pub demangled_name: String,
    /// Decoded aggregate/enum kind.
    pub kind: MsvcTypeKind,
    /// `offset` field from the COL (offset of this vtable within the complete object).
    pub vtable_offset: u32,
    /// `cdOffset` field from the COL (constructor displacement offset).
    pub cd_offset: u32,
    /// `RTTIClassHierarchyDescriptor::attributes` bitmask (`0..=7`).
    pub hierarchy_attributes: u32,
    /// Demangled base class names from `RTTIBaseClassArray` (excluding self).
    pub base_classes: Vec<String>,
    /// `true` when decoded from 64-bit RVA-based layout (`signature == 1`).
    pub is_64bit: bool,
    /// Confidence in basis points (`0..=10_000`).
    pub confidence: Confidence,
}

/// Clean-room demangler for decorated MSVC RTTI `TypeDescriptor::name` strings
/// (e.g., `".?AVInner@Outer@@"` -> `("Outer::Inner", MsvcTypeKind::Class)`).
#[must_use]
pub fn demangle_msvc_rtti_name(raw: &str) -> Option<(String, MsvcTypeKind)> {
    if raw.len() < 6 || raw.len() > MAX_MSVC_NAME_LEN {
        return None;
    }
    if !raw.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
        return None;
    }
    let (rest, kind) = if let Some(r) = raw.strip_prefix(".?AV") {
        (r, MsvcTypeKind::Class)
    } else if let Some(r) = raw.strip_prefix(".?AU") {
        (r, MsvcTypeKind::Struct)
    } else if let Some(r) = raw.strip_prefix(".?AT") {
        (r, MsvcTypeKind::Union)
    } else {
        let r = raw.strip_prefix(".?AW")?;
        // Skip single-character underlying integer type tag (e.g., `4` for `int`).
        let mut chars = r.chars();
        let _tag = chars.next()?;
        (chars.as_str(), MsvcTypeKind::Enum)
    };
    let body = rest.strip_suffix("@@")?;
    if body.is_empty() {
        return None;
    }
    let mut parts: Vec<&str> = body.split('@').filter(|p| !p.is_empty()).collect();
    if parts.is_empty() {
        return None;
    }
    parts.reverse();
    Some((parts.join("::"), kind))
}

fn is_readable_data(view: &ProgramView, addr: Address) -> bool {
    view.permissions_at(addr)
        .is_some_and(|p| p.contains(Perms::READ) && !p.contains(Perms::EXECUTE))
}

fn read_u32_view_le(view: &ProgramView, addr: Address) -> Option<u32> {
    let Ok(buf) = view.read_bytes(addr, 4) else {
        return None;
    };
    read_u32_le(&buf, 0)
}

fn read_cstr_data(view: &ProgramView, addr: Address, max_len: usize) -> Option<String> {
    if !is_readable_data(view, addr) {
        return None;
    }
    let seg = view.segment_at(addr)?;
    let avail = seg.range.end.saturating_sub(addr.offset);
    let cap = usize::try_from(avail.min((max_len + 1) as u64)).unwrap_or(0);
    if cap == 0 {
        return None;
    }
    let Ok(buf) = view.read_bytes(addr, cap) else {
        return None;
    };
    let nul = buf.iter().position(|&b| b == 0)?;
    if nul == 0 || nul > max_len {
        return None;
    }
    let Ok(text) = core::str::from_utf8(&buf[..nul]) else {
        return None;
    };
    Some(text.to_string())
}

fn read_type_descriptor(
    view: &ProgramView,
    td_addr: Address,
    ptr_bytes: u64,
) -> Option<(String, String, MsvcTypeKind)> {
    if !is_readable_data(view, td_addr) {
        return None;
    }
    // Verify `spare` field (second pointer) is zero/null (MSVC initializes spare to NULL at load).
    let spare_addr = td_addr.checked_add(ptr_bytes)?;
    let Ok(spare_buf) = view.read_bytes(spare_addr, ptr_bytes as usize) else {
        return None;
    };
    let spare = read_ptr_end(&spare_buf, 0, ptr_bytes as u8, Endianness::Little)?;
    if spare != 0 {
        return None;
    }
    let name_addr = td_addr.checked_add(ptr_bytes * 2)?;
    let raw_name = read_cstr_data(view, name_addr, MAX_MSVC_NAME_LEN)?;
    let (demangled, kind) = demangle_msvc_rtti_name(&raw_name)?;
    Some((raw_name, demangled, kind))
}

/// Attempt to resolve an MSVC `RTTICompleteObjectLocator` at `col_addr` (auto-detecting 32-bit
/// absolute VA `signature == 0` vs 64-bit RVA `signature == 1`).
///
/// For 64-bit RVA-based COLs, `image_base` is inferred from `col_addr - pSelf` and validated
/// against `image_base_hint` when supplied.
#[must_use]
pub fn resolve_msvc_rtti(
    view: &ProgramView,
    col_addr: Address,
    vtable_addr: Option<Address>,
    image_base_hint: Option<u64>,
) -> Option<MsvcRttiInfo> {
    if view.endian() != Endianness::Little || !is_readable_data(view, col_addr) {
        return None;
    }
    let ptr_bytes = u64::from(view.arch().default_pointer_bytes().unwrap_or(8));
    if ptr_bytes != 4 && ptr_bytes != 8 {
        return None;
    }
    let sig = read_u32_view_le(view, col_addr)?;
    let is_64bit = match (ptr_bytes, sig) {
        (8, 1) => true,
        (4, 0) => false,
        _ => return None,
    };

    let vtable_offset = read_u32_view_le(view, col_addr.checked_add(4)?)?;
    let cd_offset = read_u32_view_le(view, col_addr.checked_add(8)?)?;
    let raw_td = read_u32_view_le(view, col_addr.checked_add(12)?)?;
    let raw_chd = read_u32_view_le(view, col_addr.checked_add(16)?)?;
    if raw_td == 0 || raw_chd == 0 {
        return None;
    }

    let image_base = if is_64bit {
        let p_self = read_u32_view_le(view, col_addr.checked_add(20)?)?;
        if p_self == 0 {
            return None;
        }
        let inferred = col_addr.offset.checked_sub(u64::from(p_self))?;
        if let Some(hint) = image_base_hint
            && inferred != hint
        {
            return None;
        }
        inferred
    } else {
        0
    };

    let resolve_ref = |raw: u32| -> Option<Address> {
        if raw == 0 {
            return None;
        }
        let off = image_base.checked_add(u64::from(raw))?;
        Some(Address::new(col_addr.space, off))
    };

    let type_desc_addr = resolve_ref(raw_td)?;
    let chd_addr = resolve_ref(raw_chd)?;
    let (raw_name, demangled_name, kind) = read_type_descriptor(view, type_desc_addr, ptr_bytes)?;

    // Validate `RTTIClassHierarchyDescriptor` (16 bytes: signature, attributes, numBases, pArray).
    if !is_readable_data(view, chd_addr) {
        return None;
    }
    let chd_sig = read_u32_view_le(view, chd_addr)?;
    let hierarchy_attributes = read_u32_view_le(view, chd_addr.checked_add(4)?)?;
    let num_bases = read_u32_view_le(view, chd_addr.checked_add(8)?)?;
    let raw_base_array = read_u32_view_le(view, chd_addr.checked_add(12)?)?;
    if chd_sig != 0
        || hierarchy_attributes > 0x7
        || num_bases == 0
        || num_bases > MAX_MSVC_BASE_CLASSES
    {
        return None;
    }
    let base_array_addr = resolve_ref(raw_base_array)?;
    if !is_readable_data(view, base_array_addr) {
        return None;
    }

    let mut base_classes = Vec::new();
    let mut seen_bases = new_fast_set();
    let _ins_self = seen_bases.insert(demangled_name.clone());
    let limit = (num_bases as usize).min(MAX_MSVC_COLLECTED_BASES);
    for i in 0..limit {
        let entry_addr = base_array_addr.checked_add((i as u64) * 4)?;
        let raw_bcd = read_u32_view_le(view, entry_addr)?;
        let bcd_addr = resolve_ref(raw_bcd)?;
        if !is_readable_data(view, bcd_addr) {
            return None;
        }
        let raw_b_td = read_u32_view_le(view, bcd_addr)?;
        let b_td_addr = resolve_ref(raw_b_td)?;
        if let Some((_b_raw, b_dem, _b_kind)) = read_type_descriptor(view, b_td_addr, ptr_bytes)
            && seen_bases.insert(b_dem.clone())
        {
            base_classes.push(b_dem);
        }
    }

    let mut bps = 9_000u16;
    if vtable_addr.is_some() {
        bps = bps.saturating_add(300);
    }
    if is_64bit {
        bps = bps.saturating_add(200);
    }
    Some(MsvcRttiInfo {
        col_addr,
        vtable_addr,
        type_desc_addr,
        raw_name,
        demangled_name,
        kind,
        vtable_offset,
        cd_offset,
        hierarchy_attributes,
        base_classes,
        is_64bit,
        confidence: Confidence::new_clamped(bps.min(9_600)),
    })
}

/// Scan vtables detected by [`scan_vtables`] and resolve any attached MSVC RTTI COL descriptors.
#[must_use]
pub fn scan_msvc_rtti(
    view: &ProgramView,
    min_vtable_len: usize,
    image_base_hint: Option<u64>,
) -> Vec<MsvcRttiInfo> {
    if view.endian() != Endianness::Little {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut seen = new_fast_set();
    for vt in scan_vtables(view, min_vtable_len) {
        let Some(col_addr) = vt.rtti_ptr else {
            continue;
        };
        if let Some(info) = resolve_msvc_rtti(view, col_addr, Some(vt.addr), image_base_hint)
            && seen.insert((info.col_addr, info.vtable_addr))
        {
            out.push(info);
        }
    }
    out.sort_by_key(|r| (r.col_addr, r.vtable_addr));
    out
}

/// Seed resolved MSVC RTTI annotations ([`MSVC_RTTI_KEY`]) and `vtable::<name>` data symbols into
/// `db`. Strictly idempotent and never overwrites `User`-authored annotations or equal/higher
/// confidence existing annotations/symbols.
pub fn seed_msvc_rtti_into(
    db: &mut ProgramDb,
    min_vtable_len: usize,
    image_base_hint: Option<u64>,
) -> Result<usize, LoaderError> {
    let found = {
        let view = db.view();
        scan_msvc_rtti(&view, min_vtable_len, image_base_hint)
    };
    if found.is_empty() {
        return Ok(0);
    }
    let mut tx = db.begin();
    let mut updated = 0usize;
    for info in found {
        let text = if info.base_classes.is_empty() {
            info.demangled_name.clone()
        } else {
            format!("{} : {}", info.demangled_name, info.base_classes.join(", "))
        };
        let prov = Provenance::new(ProvenanceKind::Loader, info.confidence, 0, "msvc-rtti")?;
        if put_annotation_checked(&mut tx, info.col_addr, MSVC_RTTI_KEY, &text, &prov)? {
            updated += 1;
        }
        if let Some(vt_addr) = info.vtable_addr {
            if put_annotation_checked(&mut tx, vt_addr, MSVC_RTTI_KEY, &text, &prov)? {
                updated += 1;
            }
            let sym_name = format!("vtable::{}", info.demangled_name);
            let skip_sym = tx.snapshot().symbols.values().any(|s| {
                s.addr == vt_addr
                    && (s.name == sym_name
                        || (!is_placeholder(&s.name) && s.provenance.confidence >= info.confidence)
                        || s.provenance.kind == ProvenanceKind::User)
            });
            if !skip_sym {
                let _sid =
                    tx.add_symbol(sym_name, vt_addr, 0, SymbolKind::Data, None, prov.clone())?;
                updated += 1;
            }
        }
    }
    let _rev = tx.commit()?;
    Ok(updated)
}

// ---------------------------------------------------------------------------
// 2. `LIB:*` library boundary demarcation via FID
// ---------------------------------------------------------------------------

/// Single function matched to a known library entry in a [`FidIndex`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LibraryMatch {
    /// Matched function identifier.
    pub func_id: FuncId,
    /// Function entry address.
    pub addr: Address,
    /// Current function name in `view`.
    pub func_name: String,
    /// Canonical symbol name from the matched [`crate::FidEntry`].
    pub matched_name: String,
    /// Library identifier (or `"unknown"` when the FID entry omitted `library`).
    pub library: String,
    /// Demarcation tag prefixed with `"LIB:"` (e.g., `"LIB:musl-1.2.5"`).
    pub label: String,
    /// Match classification (`Exact` or `Structural`).
    pub kind: FidMatchKind,
    /// Match confidence in basis points (`0..=10_000`).
    pub confidence: Confidence,
}

/// Contiguous address range of adjacent functions belonging to the same `LIB:*` library.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LibraryRegion {
    /// Library identifier.
    pub library: String,
    /// `"LIB:<library>"` tag.
    pub label: String,
    /// Inclusive entry address of the first function in the region.
    pub start: Address,
    /// Exclusive end address of the last function in the region (`entry + size.max(1)`).
    pub end: Address,
    /// Ordered list of function identifiers inside the region.
    pub func_ids: Vec<FuncId>,
}

/// Result returned by [`demarcate_library_functions`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryDemarcation {
    /// Unambiguous library function matches sorted by ascending `(addr, func_id)`.
    pub matches: Vec<LibraryMatch>,
    /// Contiguous merged `LIB:*` regions sorted by ascending `start`.
    pub regions: Vec<LibraryRegion>,
}

/// Match functions in `view` against `index` (applying caller-supplied `masks` merged with
/// relocation masks from `view`), keeping only unambiguous top hits with confidence
/// `>= min_confidence_bps`, and merge contiguous same-library runs into `LIB:*` regions.
#[must_use]
pub fn demarcate_library_functions(
    view: &ProgramView,
    index: &FidIndex,
    masks: &BTreeMap<FuncId, Vec<MaskRule>>,
    min_confidence_bps: u16,
) -> LibraryDemarcation {
    if index.is_empty() {
        return LibraryDemarcation::default();
    }
    let mut funcs: Vec<_> = view.functions().collect();
    funcs.sort_by_key(|f| (f.entry, f.id));
    let relocs: Vec<_> = view.relocations().collect();

    let mut matches = Vec::new();
    let mut regions: Vec<LibraryRegion> = Vec::new();

    for func in funcs {
        let Some(size) = func.size.filter(|&s| s > 0 && s <= MAX_FUNC_SIG_BYTES) else {
            continue;
        };
        let Ok(len) = usize::try_from(size) else {
            continue;
        };
        let Ok(bytes) = view.read_bytes(func.entry, len) else {
            continue;
        };
        let mut rules: Vec<MaskRule> = masks.get(&func.id).cloned().unwrap_or_default();
        let end_off = func.entry.offset.saturating_add(size);
        let r_start = relocs.partition_point(|r| r.addr < func.entry);
        for reloc in &relocs[r_start..] {
            if reloc.addr.space != func.entry.space || reloc.addr.offset >= end_off {
                break;
            }
            let rlen = usize::from(reloc.size);
            if rlen > 0 {
                let rel_off = (reloc.addr.offset - func.entry.offset) as usize;
                let capped = rlen.min(len.saturating_sub(rel_off));
                if capped > 0 {
                    rules.push(MaskRule::zero_bytes(&reloc.kind, rel_off, capped));
                }
            }
        }
        let sig = FunctionSig::from_bytes(&bytes, &rules);
        let hits = index.lookup(&sig);
        let Some(top) = hits.first() else {
            continue;
        };
        if top.confidence.bps() < min_confidence_bps {
            continue;
        }
        // Reject ambiguous top-confidence ties pointing to distinct `(library, name)` targets.
        let top_bps = top.confidence.bps();
        let ambiguous = hits.iter().skip(1).any(|h| {
            h.confidence.bps() == top_bps
                && (h.entry.name != top.entry.name || h.entry.library != top.entry.library)
        });
        if ambiguous {
            continue;
        }
        let library = top
            .entry
            .library
            .clone()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "unknown".to_string());
        let label = format!("LIB:{library}");
        let f_end = Address::new(func.entry.space, func.entry.offset.saturating_add(size));

        // Merge into the previous region if contiguous in the same space & library with no
        // intervening non-matching function (checked via `gap <= MAX_LIB_REGION_GAP` + no other
        // matched library in between; intervening unmatched functions are tracked via `last_addr`).
        matches.push(LibraryMatch {
            func_id: func.id,
            addr: func.entry,
            func_name: func.name.clone(),
            matched_name: top.entry.name.clone(),
            library: library.clone(),
            label: label.clone(),
            kind: top.kind,
            confidence: top.confidence,
        });

        let can_extend = regions.last().is_some_and(|prev| {
            prev.library == library
                && prev.end.space == func.entry.space
                && func.entry.offset >= prev.end.offset
                && (func.entry.offset - prev.end.offset) <= MAX_LIB_REGION_GAP
        });
        if can_extend && let Some(prev) = regions.last_mut() {
            prev.end = f_end;
            prev.func_ids.push(func.id);
        } else {
            regions.push(LibraryRegion {
                library,
                label,
                start: func.entry,
                end: f_end,
                func_ids: vec![func.id],
            });
        }
    }

    // Split any region if an unmatched function lies strictly inside `[start, end)`.
    let matched_ids: BTreeSet<FuncId> = matches.iter().map(|m| m.func_id).collect();
    let unmatched_addrs: Vec<Address> = view
        .functions()
        .filter(|f| !matched_ids.contains(&f.id))
        .map(|f| f.entry)
        .collect();
    if !unmatched_addrs.is_empty() && !regions.is_empty() {
        let mut sorted_unmatched = unmatched_addrs;
        sorted_unmatched.sort_unstable();
        let by_id: BTreeMap<FuncId, &LibraryMatch> =
            matches.iter().map(|m| (m.func_id, m)).collect();
        let mut refined = Vec::new();
        for reg in regions {
            let mut cur: Option<LibraryRegion> = None;
            for fid in reg.func_ids {
                let Some(m) = by_id.get(&fid) else {
                    continue;
                };
                let sz = view.function(fid).and_then(|f| f.size).unwrap_or(1).max(1);
                let f_end = Address::new(m.addr.space, m.addr.offset.saturating_add(sz));
                let blocked = cur.as_ref().is_some_and(|c| {
                    let pos = sorted_unmatched.partition_point(|&a| a < c.end);
                    sorted_unmatched.get(pos).is_some_and(|&a| a < m.addr)
                });
                if let Some(c) = cur.as_mut()
                    && !blocked
                {
                    c.end = f_end;
                    c.func_ids.push(fid);
                } else {
                    if let Some(prev) = cur.take() {
                        refined.push(prev);
                    }
                    cur = Some(LibraryRegion {
                        library: reg.library.clone(),
                        label: reg.label.clone(),
                        start: m.addr,
                        end: f_end,
                        func_ids: vec![fid],
                    });
                }
            }
            if let Some(prev) = cur {
                refined.push(prev);
            }
        }
        regions = refined;
    }

    LibraryDemarcation { matches, regions }
}

/// Write `LIB:*` boundary annotations ([`LIB_BOUNDARY_KEY`]) — and optionally rename non-`User`
/// placeholder functions — from `demarcation` into `db` inside a single atomic transaction.
///
/// Strictly idempotent and never overwrites `User`-authored annotations or equal/higher-confidence
/// existing annotations/symbols.
pub fn seed_library_demarcations(
    db: &mut ProgramDb,
    demarcation: &LibraryDemarcation,
    rename_placeholders: bool,
) -> Result<usize, LoaderError> {
    if demarcation.matches.is_empty() {
        return Ok(0);
    }
    let mut tx = db.begin();
    let mut updated = 0usize;
    for m in &demarcation.matches {
        let prov = Provenance::new(ProvenanceKind::SignatureMatch, m.confidence, 0, &m.label)?;
        let tag_text = format!("{}:{}", m.label, m.matched_name);
        if put_annotation_checked(&mut tx, m.addr, LIB_BOUNDARY_KEY, &tag_text, &prov)? {
            updated += 1;
        }
        if rename_placeholders && !is_placeholder(&m.matched_name) {
            let fn_protects_sym = tx.snapshot().functions.values().any(|f| {
                f.entry == m.addr
                    && (f.provenance.kind == ProvenanceKind::User
                        || (!is_placeholder(&f.name) && f.provenance.confidence >= m.confidence))
            });
            let existing_fn = tx.snapshot().functions.get(&m.func_id).cloned();
            if let Some(mut func) = existing_fn
                && func.name != m.matched_name
                && is_placeholder(&func.name)
                && func.provenance.kind != ProvenanceKind::User
                && func.provenance.confidence <= m.confidence
            {
                func.name = m.matched_name.clone();
                func.provenance = prov.clone();
                tx.put_function(func)?;
                updated += 1;
            }
            let skip_sym = fn_protects_sym
                || tx.snapshot().symbols.values().any(|s| {
                    s.addr == m.addr
                        && (s.name == m.matched_name
                            || (!is_placeholder(&s.name)
                                && s.provenance.confidence >= m.confidence)
                            || s.provenance.kind == ProvenanceKind::User)
                });
            if !skip_sym {
                let sz = tx
                    .snapshot()
                    .functions
                    .get(&m.func_id)
                    .and_then(|f| f.size)
                    .unwrap_or(0);
                let _sid = tx.add_symbol(
                    m.matched_name.clone(),
                    m.addr,
                    sz,
                    SymbolKind::Function,
                    None,
                    prov,
                )?;
                updated += 1;
            }
        }
    }
    let _rev = tx.commit()?;
    Ok(updated)
}

fn is_placeholder(name: &str) -> bool {
    name.is_empty()
        || name.starts_with("sub_")
        || name.starts_with("fun_")
        || name.starts_with("FUN_")
        || name.starts_with("entry_")
}

fn put_annotation_checked(
    tx: &mut gndli_core::ProgramTx<'_>,
    addr: Address,
    key: &str,
    text: &str,
    prov: &Provenance,
) -> Result<bool, LoaderError> {
    if let Some(existing) = tx.snapshot().annotations.get(&(addr, key.to_string()))
        && (existing.text == text
            || existing.provenance.confidence >= prov.confidence
            || existing.provenance.kind == ProvenanceKind::User)
    {
        return Ok(false);
    }
    tx.put_annotation(Annotation {
        addr,
        key: key.to_string(),
        text: text.to_string(),
        provenance: prov.clone(),
    })?;
    Ok(true)
}

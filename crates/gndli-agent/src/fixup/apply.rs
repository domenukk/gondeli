//! Loader and ISA specification fixup application logic behind [`crate::fixup::StewardBarrier`].

use std::collections::BTreeSet;
use std::sync::Arc;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, Annotation, CallFixupRef, Confidence, ContextPaint,
    FixupId, FixupResolution, FuncId, LoaderFixupKind, LoaderFixupRequest, ProgramDb, ProgramView,
    Provenance, ProvenanceKind, RevisionId, Segment, SpecFixupKind, SpecFixupRequest, SymbolKind,
};
use gndli_loader::{FileBytesAnchor, LoadRegion, MAX_TRANSFORM_BYTES, load_bytes, rebase_anchor};
use gndli_sleigh::{CompileConfig, CompiledIsa, SpecModel};

use super::FixupItem;
use super::patch::{
    InvalidationOutcome, PatchConstructorArgs, add_instruction_to_model,
    apply_validated_isa_and_invalidate, patch_constructor_in_model, patch_sleigh_overlay_in_model,
    strip_leading_sleigh_comments, validate_and_compile_model,
};
use crate::agents::{LoaderAgent, SpecSynthProbe};
use crate::codec::decode_hex;
use crate::error::AgentError;
use crate::session::SessionInner;
use crate::spec_synth::contains_sleigh_include;

/// Maximum byte window hashed into a [`FileBytesAnchor`] during `LoaderFixupKind::Rebase`.
const REBASE_ANCHOR_WINDOW_BYTES: u64 = 16;

fn agent_prov(rev: RevisionId, conf: Confidence, note: &str) -> Result<Provenance, AgentError> {
    Ok(Provenance::new(
        ProvenanceKind::Agent,
        conf,
        rev.seq.saturating_add(1),
        note,
    )?)
}

pub(super) fn apply_fixup_inner(
    inner: &mut SessionInner,
    id: FixupId,
    item: &FixupItem,
    spec_model: Option<&SpecModel>,
    probe: Option<&SpecSynthProbe>,
) -> Result<FixupResolution, AgentError> {
    let base_view = inner.view()?;
    let base_rev = base_view.revision();
    inner.fixups.last_checkpoint_rev = Some(base_rev);

    match item {
        FixupItem::Loader(req) => apply_loader_fixup(inner, id, req, base_rev),
        FixupItem::Spec(req) => apply_spec_fixup(inner, id, req, spec_model, probe, base_rev),
    }
}

/// Resolve `old_addr` in `old_view` onto `new_regions` via a BLAKE3-verified [`FileBytesAnchor`].
fn resolve_rebased_addr(
    old_view: &ProgramView,
    raw: &[u8],
    new_regions: &[LoadRegion],
    old_addr: Address,
) -> Option<Address> {
    let seg = old_view.segment_at(old_addr)?;
    let seg_fo = seg.file_offset?;
    let rel = old_addr.offset.checked_sub(seg.range.start)?;
    let fo = seg_fo.checked_add(rel)?;
    let raw_len = raw.len() as u64;
    if fo >= raw_len {
        return None;
    }
    let seg_rem = seg.range.end.saturating_sub(old_addr.offset);
    let file_rem = raw_len.saturating_sub(fo);
    let anchor_len = seg_rem.min(file_rem).clamp(1, REBASE_ANCHOR_WINDOW_BYTES);
    let anchor = match FileBytesAnchor::from_file(raw, fo, anchor_len) {
        Ok(a) => a,
        Err(_err) => return None,
    };
    rebase_anchor(&anchor, raw, new_regions)
}

/// Migrate anchored symbols, function names, and annotations from `old_view` into `new_db`
/// using BLAKE3-verified [`FileBytesAnchor`]s after a `LoaderFixupKind::Rebase`.
fn preserve_anchored_facts_on_rebase(
    old_view: &ProgramView,
    raw: &[u8],
    new_db: &mut ProgramDb,
    space: AddressSpaceId,
) -> Result<(usize, usize), AgentError> {
    let new_view = new_db.view();
    let new_regions: Vec<LoadRegion> = new_view
        .segments()
        .filter_map(|seg| {
            let fo = seg.file_offset?;
            let file_len = seg.bytes.len() as u64;
            if file_len == 0 {
                return None;
            }
            Some(LoadRegion {
                name: seg.name.clone(),
                file_offset: fo,
                file_len,
                vaddr: seg.range.start,
                mem_len: seg.range.len(),
                perms: seg.perms,
                zero_fill: seg.zero_fill,
                space: seg.range.space,
            })
        })
        .collect();
    if new_regions.is_empty() {
        return Ok((0, 0));
    }

    let mut symbols_preserved = 0usize;
    let mut funcs_preserved = 0usize;
    let mut annotations_preserved = 0usize;
    let mut tx = new_db.begin();

    for sym in old_view.symbols() {
        if sym.addr.space != space || sym.provenance.kind == ProvenanceKind::Loader {
            continue;
        }
        let Some(new_addr) = resolve_rebased_addr(old_view, raw, &new_regions, sym.addr) else {
            continue;
        };
        let already_same = tx
            .snapshot()
            .symbols
            .values()
            .any(|s| s.addr == new_addr && s.name == sym.name);
        if !already_same {
            let _sid = tx.add_symbol(
                sym.name.clone(),
                new_addr,
                sym.size,
                sym.kind,
                None,
                sym.provenance.clone(),
            )?;
            symbols_preserved += 1;
        }
        if sym.kind == SymbolKind::Function
            && let Some(mut frec) = tx
                .snapshot()
                .functions
                .values()
                .find(|f| f.entry == new_addr)
                .cloned()
            && frec.name != sym.name
        {
            frec.name = sym.name.clone();
            frec.provenance = sym.provenance.clone();
            tx.put_function(frec)?;
        }
    }

    for func in old_view.functions() {
        if func.entry.space != space || func.provenance.kind == ProvenanceKind::Loader {
            continue;
        }
        let Some(new_addr) = resolve_rebased_addr(old_view, raw, &new_regions, func.entry) else {
            continue;
        };
        if let Some(mut frec) = tx
            .snapshot()
            .functions
            .values()
            .find(|f| f.entry == new_addr)
            .cloned()
        {
            if frec.name != func.name {
                frec.name = func.name.clone();
                frec.provenance = func.provenance.clone();
                tx.put_function(frec)?;
                funcs_preserved += 1;
            }
        } else {
            let _fid = tx.add_function(
                new_addr,
                func.name.clone(),
                func.size,
                None,
                func.provenance.clone(),
            )?;
            funcs_preserved += 1;
        }
    }

    for ann in old_view.annotations() {
        if ann.addr.space != space {
            continue;
        }
        let Some(new_addr) = resolve_rebased_addr(old_view, raw, &new_regions, ann.addr) else {
            continue;
        };
        let mut cloned = ann.clone();
        cloned.addr = new_addr;
        tx.put_annotation(cloned)?;
        annotations_preserved += 1;
    }

    if symbols_preserved > 0 || funcs_preserved > 0 || annotations_preserved > 0 {
        let _rev = tx.commit()?;
    } else {
        tx.rollback();
    }
    Ok((symbols_preserved + funcs_preserved, annotations_preserved))
}

fn apply_loader_fixup(
    inner: &mut SessionInner,
    id: FixupId,
    req: &LoaderFixupRequest,
    base_rev: RevisionId,
) -> Result<FixupResolution, AgentError> {
    req.validate()?;
    match &req.kind {
        LoaderFixupKind::Rebase { space, new_base } => {
            let old_view = inner.view()?;
            let affected: Vec<FuncId> = old_view
                .functions()
                .filter(|f| f.entry.space == *space)
                .map(|f| f.id)
                .collect();
            let raw = inner.raw_image_bytes.clone().ok_or_else(|| {
                AgentError::InvalidArgument(
                    "Rebase requires retained raw image bytes (load via load_binary_bytes/file)"
                        .to_string(),
                )
            })?;
            let old_base = inner
                .load_report
                .as_ref()
                .map(|r| r.base_addr)
                .unwrap_or_else(|| {
                    old_view
                        .segments()
                        .filter(|s| s.range.space == *space)
                        .map(|s| s.range.start)
                        .min()
                        .unwrap_or(0)
                });
            let mut opts = inner.load_options.clone().unwrap_or_default();
            opts.base_addr = Some(*new_base);
            if opts.arch.is_none() {
                opts.arch = Some(old_view.arch());
            }
            if opts.endian.is_none() {
                opts.endian = Some(old_view.endian());
            }
            if !opts.entry_points.is_empty() {
                let mut rebased_eps = Vec::with_capacity(opts.entry_points.len());
                for &ep in &opts.entry_points {
                    let delta = ep.checked_sub(old_base).ok_or_else(|| {
                        AgentError::InvalidArgument(format!(
                            "Rebase entry_point 0x{ep:x} is below old_base 0x{old_base:x}"
                        ))
                    })?;
                    let shifted = new_base.checked_add(delta).ok_or_else(|| {
                        AgentError::InvalidArgument(format!(
                            "Rebase entry_point 0x{ep:x} overflows u64 at new_base 0x{new_base:x}"
                        ))
                    })?;
                    rebased_eps.push(shifted);
                }
                opts.entry_points = rebased_eps;
            }
            let cands = LoaderAgent::analyze_load_candidates(&raw);
            let (mut new_db, new_report) = load_bytes(&raw, &opts)?;
            let (syms_kept, anns_kept) =
                preserve_anchored_facts_on_rebase(&old_view, &raw, &mut new_db, *space)?;
            let new_rev = new_db.revision();
            // Swap atomically (if `load_bytes` had failed, `inner.db` remained untouched).
            let saved_isa = inner.isa.clone();
            inner.clear_project_caches();
            inner.db = Some(new_db);
            inner.load_report = Some(new_report);
            inner.load_options = Some(opts);
            inner.isa = saved_isa;

            let unblocked = unblock_all(inner);
            let mut res = FixupResolution::applied(
                id,
                format!(
                    "rebased {} 0x{old_base:x} -> 0x{new_base:x} ({} loader candidate(s), preserved {syms_kept} symbol(s) and {anns_kept} annotation(s))",
                    space,
                    cands.len()
                ),
                base_rev,
                new_rev,
                "steward_barrier",
            );
            res.invalidated_funcs = affected;
            res.unblocked_funcs = unblocked;
            Ok(res)
        }
        LoaderFixupKind::AddSegment {
            name,
            range,
            perms,
            file_offset,
            bytes,
            zero_fill,
        } => {
            let seg_bytes: Vec<u8> = if !bytes.is_empty() {
                bytes.clone()
            } else if let Some(off) = *file_offset {
                let raw = inner.raw_image_bytes.as_ref().ok_or_else(|| {
                    AgentError::InvalidArgument(
                        "AddSegment with file_offset requires retained raw image bytes".to_string(),
                    )
                })?;
                let start = usize::try_from(off).map_err(|_e| {
                    AgentError::InvalidArgument("AddSegment file_offset overflow".to_string())
                })?;
                let len = usize::try_from(range.len()).map_err(|_e| {
                    AgentError::InvalidArgument("AddSegment range length overflow".to_string())
                })?;
                if start > raw.len() {
                    return Err(AgentError::InvalidArgument(format!(
                        "AddSegment file_offset 0x{off:x} past end of image ({}B)",
                        raw.len()
                    )));
                }
                let end = start.saturating_add(len).min(raw.len());
                raw[start..end].to_vec()
            } else {
                Vec::new()
            };
            let prov = agent_prov(base_rev, req.confidence, &format!("fixup:{id}:add_segment"))?;
            let seg = Segment::new(
                *range,
                *perms,
                name.clone(),
                *file_offset,
                *zero_fill,
                Arc::<[u8]>::from(seg_bytes),
                prov,
            )?;
            let new_rev = {
                let db = inner.db.as_mut().ok_or(AgentError::NoProjectLoaded)?;
                let mut tx = db.begin();
                tx.add_segment(seg)?;
                tx.commit()?
            };
            let (dirty, addrs) = invalidate_range_caches(inner, base_rev, new_rev, *range)?;
            let unblocked = unblock_addrs(inner, &addrs, Some(*range));
            let mut res = FixupResolution::applied(
                id,
                format!(
                    "added segment `{name}` [0x{:x}..0x{:x})",
                    range.start, range.end
                ),
                base_rev,
                new_rev,
                "steward_barrier",
            );
            res.invalidated_funcs = dirty.into_iter().collect();
            res.unblocked_funcs = unblocked;
            Ok(res)
        }
        LoaderFixupKind::ApplyTransform {
            transform,
            key,
            params,
        } => {
            let raw = inner.raw_image_bytes.clone().ok_or_else(|| {
                AgentError::InvalidArgument(
                    "ApplyTransform requires retained raw image bytes".to_string(),
                )
            })?;
            let stage = crate::payload_pipeline::parse_agent_transform(
                transform,
                key,
                params,
                MAX_TRANSFORM_BYTES,
            )?;
            let transformed =
                crate::payload_pipeline::run_single_stage_in_session(inner, &raw, &stage)?;
            let cands = LoaderAgent::analyze_load_candidates(&transformed);
            let mut opts = inner.load_options.clone().unwrap_or_default();
            if matches!(
                gndli_loader::detect_format(&transformed),
                gndli_loader::BinaryFormat::Elf
                    | gndli_loader::BinaryFormat::Pe
                    | gndli_loader::BinaryFormat::MachO
            ) {
                opts.format_override = None;
            }
            let (new_db, new_report) = load_bytes(&transformed, &opts)?;
            let new_rev = new_db.revision();
            let affected: Vec<FuncId> = inner.view()?.functions().map(|f| f.id).collect();
            let saved_isa = inner.isa.clone();
            let new_arch = new_report.arch;
            let new_endian = new_report.endian;
            inner.clear_project_caches();
            inner.db = Some(new_db);
            inner.load_report = Some(new_report);
            inner.load_options = Some(opts);
            inner.raw_image_bytes = Some(transformed);
            inner.isa = saved_isa
                .filter(|isa| isa.info().arch == new_arch && isa.info().endian == new_endian);
            let unblocked = unblock_all(inner);
            let mut res = FixupResolution::applied(
                id,
                format!(
                    "applied transform `{transform}` and reloaded ({} candidate(s))",
                    cands.len()
                ),
                base_rev,
                new_rev,
                "steward_barrier",
            );
            res.invalidated_funcs = affected;
            res.unblocked_funcs = unblocked;
            Ok(res)
        }
        LoaderFixupKind::OverrideArch { arch, endian } => {
            let affected: Vec<FuncId> = inner.view()?.functions().map(|f| f.id).collect();
            let target_endian = endian
                .or_else(|| arch.default_endianness())
                .unwrap_or_else(|| {
                    inner
                        .db
                        .as_ref()
                        .map_or(gndli_core::Endianness::Little, ProgramDb::endian)
                });
            let new_rev = if let Some(raw) = inner.raw_image_bytes.clone() {
                let mut opts = inner.load_options.clone().unwrap_or_default();
                opts.arch = Some(*arch);
                opts.endian = Some(target_endian);
                let (new_db, new_report) = load_bytes(&raw, &opts)?;
                let rev = new_db.revision();
                inner.clear_project_caches();
                inner.db = Some(new_db);
                inner.load_report = Some(new_report);
                inner.load_options = Some(opts);
                inner.isa = None;
                rev
            } else {
                let db = inner.db.as_mut().ok_or(AgentError::NoProjectLoaded)?;
                let mut tx = db.begin();
                tx.set_arch(*arch);
                tx.set_endian(target_endian);
                let rev = tx.commit()?;
                inner.clear_project_caches();
                inner.isa = None;
                rev
            };
            let unblocked = unblock_all(inner);
            let mut res = FixupResolution::applied(
                id,
                format!("overrode arch -> {arch} ({target_endian})"),
                base_rev,
                new_rev,
                "steward_barrier",
            );
            res.invalidated_funcs = affected;
            res.unblocked_funcs = unblocked;
            Ok(res)
        }
        LoaderFixupKind::UnpackRegion {
            source,
            dest,
            transform,
            max_bytes,
            key,
            params,
        } => {
            let view = inner.view()?;
            let src_len = usize::try_from(source.len()).map_err(|_e| {
                AgentError::InvalidArgument("UnpackRegion source length overflow".to_string())
            })?;
            let packed = view
                .read_bytes(source.start_addr(), src_len)
                .map_err(|err| {
                    AgentError::InvalidArgument(format!(
                        "UnpackRegion source [0x{:x}..0x{:x}) is not fully mapped: {err}",
                        source.start, source.end
                    ))
                })?;
            let cap = usize::try_from(*max_bytes)
                .unwrap_or(MAX_TRANSFORM_BYTES)
                .min(MAX_TRANSFORM_BYTES);
            if let Some(raw_param_max) = params.get("max_bytes") {
                let parsed_param_max = raw_param_max.parse::<usize>().map_err(|err| {
                    AgentError::InvalidArgument(format!(
                        "invalid UnpackRegion params.max_bytes `{raw_param_max}`: {err}"
                    ))
                })?;
                if parsed_param_max > cap {
                    return Err(AgentError::InvalidArgument(format!(
                        "UnpackRegion params.max_bytes ({parsed_param_max}) exceeds UnpackRegion.max_bytes ({cap})"
                    )));
                }
            }
            let stage =
                crate::payload_pipeline::parse_agent_transform(transform, key, params, cap)?;
            let unpacked =
                crate::payload_pipeline::run_single_stage_in_session(inner, &packed, &stage)?;
            if unpacked.is_empty() {
                return Err(AgentError::InvalidArgument(
                    "UnpackRegion produced 0 bytes".to_string(),
                ));
            }
            if unpacked.len() > cap {
                return Err(AgentError::InvalidArgument(format!(
                    "UnpackRegion output ({}B) exceeds max_bytes ({cap}B)",
                    unpacked.len()
                )));
            }
            let target = dest.unwrap_or_else(|| source.start_addr());
            let target_range =
                AddrRange::from_len(target.space, target.offset, unpacked.len() as u64)?;
            let prov = agent_prov(
                base_rev,
                req.confidence,
                &format!("fixup:{id}:unpack_region"),
            )?;
            let fits_existing = view.segment_at(target).is_some_and(|seg| {
                target.offset >= seg.range.start && target_range.end <= seg.range.end
            });
            let new_rev = {
                let db = inner.db.as_mut().ok_or(AgentError::NoProjectLoaded)?;
                let mut tx = db.begin();
                if fits_existing {
                    tx.patch_bytes(target, &unpacked)?;
                } else {
                    let seg = Segment::new(
                        target_range,
                        gndli_core::Perms::RWX,
                        format!(".unpacked_{:x}", target.offset),
                        None,
                        false,
                        Arc::<[u8]>::from(unpacked.as_slice()),
                        prov,
                    )?;
                    tx.add_segment(seg)?;
                }
                tx.commit()?
            };
            let (dirty, addrs) = invalidate_range_caches(inner, base_rev, new_rev, target_range)?;
            let unblocked = unblock_addrs(inner, &addrs, Some(target_range));
            let mut res = FixupResolution::applied(
                id,
                format!(
                    "unpacked {}B -> {}B via `{transform}` at 0x{:x}",
                    packed.len(),
                    unpacked.len(),
                    target.offset
                ),
                base_rev,
                new_rev,
                "steward_barrier",
            );
            res.invalidated_funcs = dirty.into_iter().collect();
            res.unblocked_funcs = unblocked;
            Ok(res)
        }
        LoaderFixupKind::AddEntryPoint { addr, name } => {
            let view = inner.view()?;
            if view.segment_at(*addr).is_none() {
                return Err(AgentError::InvalidArgument(format!(
                    "AddEntryPoint 0x{:x} is not inside any mapped segment",
                    addr.offset
                )));
            }
            let fn_name = name
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| format!("sub_{:x}", addr.offset));
            let prov = agent_prov(base_rev, req.confidence, &format!("fixup:{id}:add_entry"))?;
            let (new_rev, fid) = {
                let db = inner.db.as_mut().ok_or(AgentError::NoProjectLoaded)?;
                let mut tx = db.begin();
                let fid = if let Some(existing) =
                    tx.snapshot().functions.values().find(|f| f.entry == *addr)
                {
                    existing.id
                } else {
                    tx.add_function(*addr, fn_name.clone(), None, None, prov.clone())?
                };
                if !tx
                    .snapshot()
                    .symbols
                    .values()
                    .any(|s| s.addr == *addr && s.kind == SymbolKind::Function)
                {
                    let _sid =
                        tx.add_symbol(fn_name.clone(), *addr, 0, SymbolKind::Function, None, prov)?;
                }
                (tx.commit()?, fid)
            };
            let mut dirty = BTreeSet::new();
            let _ins = dirty.insert(fid);
            inner.rekey_caches_except(base_rev, new_rev, &dirty);
            let mut addrs = BTreeSet::new();
            let _ins_a = addrs.insert(*addr);
            let unblocked = unblock_addrs(inner, &addrs, None);
            let mut res = FixupResolution::applied(
                id,
                format!("added entry point `{fn_name}` at 0x{:x}", addr.offset),
                base_rev,
                new_rev,
                "steward_barrier",
            );
            res.invalidated_funcs = vec![fid];
            res.unblocked_funcs = unblocked;
            Ok(res)
        }
    }
}

/// Build a [`CompileConfig`] preserving `language_id`, `arch`, `overlay`, `processor_spec`,
/// `compiler_spec`, and `enable_hot_isa` from the active session ISA.
///
/// Pass `preserve_existing_endian = false` when compiling a standalone `.slaspec` snippet whose
/// own `define endian=...` header must take precedence over the prior ISA's byte order.
pub(crate) fn preserved_compile_config(
    inner: &SessionInner,
    lang_override: Option<&str>,
    model_endian: Option<gndli_core::Endianness>,
    preserve_existing_endian: bool,
) -> CompileConfig {
    let mut cfg = CompileConfig::default();
    if let Some(ref existing) = inner.isa {
        let info = existing.info();
        cfg.language_id = lang_override
            .filter(|s| !s.trim().is_empty())
            .map_or_else(|| info.language_id.clone(), str::to_owned);
        cfg.arch = Some(info.arch);
        cfg.endian_override = if let Some(endian) = model_endian {
            Some(endian)
        } else if preserve_existing_endian {
            Some(info.endian)
        } else {
            None
        };
        cfg.overlay = Some(existing.overlay().clone());
        cfg.processor_spec = existing.processor_spec().cloned();
        cfg.compiler_spec = existing.compiler_spec().cloned();
        cfg.enable_hot_isa = existing.hot_isa_enabled();
    } else {
        if let Some(lid) = lang_override.filter(|s| !s.trim().is_empty()) {
            cfg.language_id = lid.to_owned();
        }
        if let Some(ref db) = inner.db {
            cfg.arch = Some(db.arch());
            cfg.endian_override = if let Some(endian) = model_endian {
                Some(endian)
            } else if preserve_existing_endian {
                Some(db.endian())
            } else {
                None
            };
        } else if let Some(endian) = model_endian {
            cfg.endian_override = Some(endian);
        }
    }
    cfg
}

fn unblock_outcome(inner: &mut SessionInner, outcome: &InvalidationOutcome) -> Vec<FuncId> {
    if outcome.full_invalidation {
        return unblock_all(inner);
    }
    let mut out: BTreeSet<FuncId> = unblock_addrs(inner, &outcome.affected_addrs, None)
        .into_iter()
        .collect();
    if !outcome.affected_addrs.is_empty()
        && let Some((_, ref sched)) = inner.wavefront
        && let Ok(reopened) = sched.reopen_addrs(&outcome.affected_addrs)
    {
        out.extend(reopened);
    }
    out.into_iter().collect()
}

fn apply_spec_fixup(
    inner: &mut SessionInner,
    id: FixupId,
    req: &SpecFixupRequest,
    spec_model: Option<&SpecModel>,
    probe: Option<&SpecSynthProbe>,
    base_rev: RevisionId,
) -> Result<FixupResolution, AgentError> {
    req.validate()?;
    let mut validated_isa: Option<Arc<CompiledIsa>> = None;
    let mut resulting_model: Option<SpecModel> = None;
    let mut clear_active_model = false;
    if let Some(model) = spec_model {
        let lang_hint = req.language_id.as_deref().or(Some(model.name.as_str()));
        validated_isa = Some(validate_and_compile_model(
            inner,
            model,
            lang_hint,
            probe,
            req.sample_addr,
            &req.sample_bytes,
        )?);
        resulting_model = Some(model.clone());
    }

    let prov = agent_prov(base_rev, req.confidence, &format!("fixup:{id}:spec"))?;
    match &req.kind {
        SpecFixupKind::OverrideContext { range, mask, value } => {
            let new_rev = {
                let db = inner.db.as_mut().ok_or(AgentError::NoProjectLoaded)?;
                let mut tx = db.begin();
                tx.put_context_paint(ContextPaint {
                    range: *range,
                    mask: *mask,
                    value: *value,
                    provenance: prov,
                })?;
                tx.commit()?
            };
            let (dirty, addrs) = invalidate_range_caches(inner, base_rev, new_rev, *range)?;
            let unblocked = unblock_addrs(inner, &addrs, Some(*range));
            let mut res = FixupResolution::applied(
                id,
                format!(
                    "painted context override [0x{:x}..0x{:x})",
                    range.start, range.end
                ),
                base_rev,
                new_rev,
                "steward_barrier",
            );
            res.invalidated_funcs = dirty.into_iter().collect();
            res.unblocked_funcs = unblocked;
            Ok(res)
        }
        SpecFixupKind::AddCallFixup {
            target,
            fixup_name,
            pcode_snippet,
        } => {
            let target_isa = validated_isa.as_ref().or(inner.isa.as_ref());
            let has_compiled_fixup = target_isa.is_some_and(|isa| {
                isa.call_fixups()
                    .iter()
                    .any(|cf| cf.name == *fixup_name && cf.compiled_ops.is_some())
            });
            if !has_compiled_fixup {
                return Ok(FixupResolution::pending(
                    id,
                    format!(
                        "unsupported: AddCallFixup `{fixup_name}` cannot compile raw pcode_snippet into compiled_ops and no precompiled CallFixup `{fixup_name}` exists in the active ISA"
                    ),
                ));
            }
            let old_view = inner.view()?;
            let mut tgt_set = BTreeSet::new();
            let _ins = tgt_set.insert(*target);
            let callers = inner.collect_callers_of(base_rev, &old_view, &tgt_set);
            let new_rev = {
                let db = inner.db.as_mut().ok_or(AgentError::NoProjectLoaded)?;
                let mut tx = db.begin();
                tx.put_call_fixup(CallFixupRef {
                    target: *target,
                    fixup_name: fixup_name.clone(),
                    provenance: prov.clone(),
                })?;
                tx.put_annotation(Annotation {
                    addr: *target,
                    key: format!("spec.call_fixup.{fixup_name}"),
                    text: pcode_snippet.clone(),
                    provenance: prov,
                })?;
                tx.commit()?
            };
            let mut invalidated = callers;
            if validated_isa.is_some() {
                let outcome =
                    apply_validated_isa_and_invalidate(inner, validated_isa, base_rev, new_rev)?;
                if let Some(m) = resulting_model {
                    inner.active_spec_model = Some(m);
                }
                invalidated.extend(outcome.invalidated);
            } else {
                inner.rekey_caches_except(base_rev, new_rev, &invalidated);
            }
            let unblocked = unblock_addrs(inner, &tgt_set, None);
            let mut res = FixupResolution::applied(
                id,
                format!(
                    "registered call fixup `{fixup_name}` at 0x{:x}",
                    target.offset
                ),
                base_rev,
                new_rev,
                "steward_barrier",
            );
            res.invalidated_funcs = invalidated.into_iter().collect();
            res.unblocked_funcs = unblocked;
            Ok(res)
        }
        SpecFixupKind::PatchSleighOverlay {
            language_id,
            slaspec_snippet,
        } => {
            if contains_sleigh_include(slaspec_snippet) {
                return Err(AgentError::InvalidArgument(
                    "PatchSleighOverlay may not contain `@include` directives".to_string(),
                ));
            }
            let stripped = strip_leading_sleigh_comments(slaspec_snippet);
            if validated_isa.is_none() && stripped.starts_with("define endian") {
                let cfg = preserved_compile_config(inner, Some(language_id), None, false);
                let isa = Arc::new(CompiledIsa::from_slaspec_str(
                    language_id,
                    slaspec_snippet,
                    cfg,
                )?);
                validated_isa = Some(isa);
                clear_active_model = true;
            }
            if validated_isa.is_none()
                && let Some(ref active) = inner.active_spec_model
            {
                let candidate = patch_sleigh_overlay_in_model(active, slaspec_snippet)?;
                let lang_hint = Some(language_id.as_str()).filter(|s| !s.trim().is_empty());
                validated_isa = Some(validate_and_compile_model(
                    inner,
                    &candidate,
                    lang_hint.or(Some(candidate.name.as_str())),
                    probe,
                    req.sample_addr,
                    &req.sample_bytes,
                )?);
                resulting_model = Some(candidate);
            }
            if validated_isa.is_none() {
                return Ok(FixupResolution::pending(
                    id,
                    format!(
                        "unsupported: PatchSleighOverlay for `{language_id}` is a partial snippet (missing standalone `define endian` header) and no validated SpecModel was supplied"
                    ),
                ));
            }
            let anchor = req
                .sample_addr
                .unwrap_or_else(|| Address::new(inner.default_space(), 0));
            let new_rev = {
                let db = inner.db.as_mut().ok_or(AgentError::NoProjectLoaded)?;
                let mut tx = db.begin();
                tx.put_annotation(Annotation {
                    addr: anchor,
                    key: format!("spec.overlay.{language_id}"),
                    text: slaspec_snippet.clone(),
                    provenance: prov,
                })?;
                tx.commit()?
            };
            let outcome =
                apply_validated_isa_and_invalidate(inner, validated_isa, base_rev, new_rev)?;
            if let Some(m) = resulting_model {
                inner.active_spec_model = Some(m);
            } else if clear_active_model {
                inner.active_spec_model = None;
            }
            let unblocked = unblock_outcome(inner, &outcome);
            let mut res = FixupResolution::applied(
                id,
                format!("compiled and applied SLEIGH overlay for `{language_id}`"),
                base_rev,
                new_rev,
                "steward_barrier",
            );
            res.invalidated_funcs = outcome.invalidated;
            res.unblocked_funcs = unblocked;
            Ok(res)
        }
        SpecFixupKind::AddInstruction {
            mnemonic,
            encoding_hex,
            semantics,
        } => {
            let decoded = decode_hex(encoding_hex)?;
            if decoded.is_empty() {
                return Err(AgentError::InvalidArgument(
                    "AddInstruction encoding_hex decoded to 0 bytes".to_string(),
                ));
            }
            if validated_isa.is_none()
                && let Some(ref active) = inner.active_spec_model
            {
                let candidate =
                    add_instruction_to_model(active, mnemonic, encoding_hex, semantics)?;
                let lang_hint = req.language_id.as_deref().or(Some(candidate.name.as_str()));
                let sample = if req.sample_bytes.is_empty() {
                    decoded.as_slice()
                } else {
                    req.sample_bytes.as_slice()
                };
                validated_isa = Some(validate_and_compile_model(
                    inner,
                    &candidate,
                    lang_hint,
                    probe,
                    req.sample_addr,
                    sample,
                )?);
                resulting_model = Some(candidate);
            }
            if validated_isa.is_none() {
                return Ok(FixupResolution::pending(
                    id,
                    format!(
                        "unsupported: AddInstruction `{mnemonic}` requires a validated SpecModel to compile into the active ISA"
                    ),
                ));
            }
            let anchor = req
                .sample_addr
                .unwrap_or_else(|| Address::new(inner.default_space(), 0));
            let new_rev = {
                let db = inner.db.as_mut().ok_or(AgentError::NoProjectLoaded)?;
                let mut tx = db.begin();
                tx.put_annotation(Annotation {
                    addr: anchor,
                    key: format!("spec.instruction.{mnemonic}"),
                    text: format!("{encoding_hex} => {semantics}"),
                    provenance: prov,
                })?;
                tx.commit()?
            };
            let outcome =
                apply_validated_isa_and_invalidate(inner, validated_isa, base_rev, new_rev)?;
            if let Some(m) = resulting_model {
                inner.active_spec_model = Some(m);
            }
            let unblocked = unblock_outcome(inner, &outcome);
            let mut res = FixupResolution::applied(
                id,
                format!(
                    "applied instruction fixup `{mnemonic}` ({}B)",
                    decoded.len()
                ),
                base_rev,
                new_rev,
                "steward_barrier",
            );
            res.invalidated_funcs = outcome.invalidated;
            res.unblocked_funcs = unblocked;
            Ok(res)
        }
        SpecFixupKind::PatchConstructor {
            table,
            match_pattern,
            display,
            action,
            mnemonic,
        } => {
            if validated_isa.is_none()
                && let Some(ref active) = inner.active_spec_model
            {
                let candidate = patch_constructor_in_model(
                    active,
                    &PatchConstructorArgs {
                        table: table.as_deref(),
                        match_pattern,
                        display: display.as_deref(),
                        action,
                        mnemonic: mnemonic.as_deref(),
                    },
                )?;
                let lang_hint = req.language_id.as_deref().or(Some(candidate.name.as_str()));
                validated_isa = Some(validate_and_compile_model(
                    inner,
                    &candidate,
                    lang_hint,
                    probe,
                    req.sample_addr,
                    &req.sample_bytes,
                )?);
                resulting_model = Some(candidate);
            }
            if validated_isa.is_none() {
                return Ok(FixupResolution::pending(
                    id,
                    format!(
                        "unsupported: PatchConstructor `{match_pattern}` requires an active or supplied SpecModel"
                    ),
                ));
            }
            let anchor = req
                .sample_addr
                .unwrap_or_else(|| Address::new(inner.default_space(), 0));
            let new_rev = {
                let db = inner.db.as_mut().ok_or(AgentError::NoProjectLoaded)?;
                let mut tx = db.begin();
                tx.put_annotation(Annotation {
                    addr: anchor,
                    key: format!("spec.patch_ctor.{}", id.raw()),
                    text: format!("{match_pattern} => {action}"),
                    provenance: prov,
                })?;
                tx.commit()?
            };
            let outcome =
                apply_validated_isa_and_invalidate(inner, validated_isa, base_rev, new_rev)?;
            if let Some(m) = resulting_model {
                inner.active_spec_model = Some(m);
            }
            let unblocked = unblock_outcome(inner, &outcome);
            let mut res = FixupResolution::applied(
                id,
                format!("patched constructor `{match_pattern}`"),
                base_rev,
                new_rev,
                "steward_barrier",
            );
            res.invalidated_funcs = outcome.invalidated;
            res.unblocked_funcs = unblocked;
            Ok(res)
        }
        SpecFixupKind::RegisterAlias {
            alias,
            canonical,
            size_bytes,
        } => {
            if validated_isa.is_none() {
                return Ok(FixupResolution::pending(
                    id,
                    format!(
                        "unsupported: RegisterAlias `{alias}` -> `{canonical}` ({size_bytes}B) cannot modify RegisterMap without a validated SpecModel"
                    ),
                ));
            }
            let anchor = req
                .sample_addr
                .unwrap_or_else(|| Address::new(inner.default_space(), 0));
            let new_rev = {
                let db = inner.db.as_mut().ok_or(AgentError::NoProjectLoaded)?;
                let mut tx = db.begin();
                tx.put_annotation(Annotation {
                    addr: anchor,
                    key: format!("spec.reg_alias.{alias}"),
                    text: format!("{canonical}:{size_bytes}"),
                    provenance: prov,
                })?;
                tx.commit()?
            };
            let outcome =
                apply_validated_isa_and_invalidate(inner, validated_isa, base_rev, new_rev)?;
            if let Some(m) = resulting_model {
                inner.active_spec_model = Some(m);
            }
            let unblocked = unblock_outcome(inner, &outcome);
            let mut res = FixupResolution::applied(
                id,
                format!("registered alias `{alias}` -> `{canonical}` ({size_bytes}B)"),
                base_rev,
                new_rev,
                "steward_barrier",
            );
            res.invalidated_funcs = outcome.invalidated;
            res.unblocked_funcs = unblocked;
            Ok(res)
        }
    }
}

pub(crate) fn invalidate_range_caches(
    inner: &mut SessionInner,
    base_rev: RevisionId,
    new_rev: RevisionId,
    range: AddrRange,
) -> Result<(BTreeSet<FuncId>, BTreeSet<Address>), AgentError> {
    let view = inner.view()?;
    let mut dirty = BTreeSet::new();
    let mut addrs = BTreeSet::new();
    let mut evict_entries = BTreeSet::new();

    for f in view.functions() {
        if f.entry.space == range.space {
            let f_end = f.entry.offset.saturating_add(f.size.unwrap_or(1).max(1));
            if f.entry.offset < range.end && f_end > range.start {
                let _i1 = dirty.insert(f.id);
                let _i2 = addrs.insert(f.entry);
                let _i3 = evict_entries.insert(f.entry);
            }
        }
    }

    // Also inspect cached `LiftedFunction` block/instruction spans so interior edits
    // invalidate functions with `size == None` or non-contiguous blocks.
    for (&(rev, entry), lifted) in &inner.lifted_cache {
        if rev != base_rev && rev != new_rev {
            continue;
        }
        let overlaps =
            (entry.space == range.space && entry.offset >= range.start && entry.offset < range.end)
                || lifted.blocks.values().any(|bb| {
                    (bb.range.space == range.space
                        && bb.range.start < range.end
                        && bb.range.end > range.start)
                        || bb.insts.iter().any(|inst| {
                            let a = inst.decoded.addr;
                            let end = a.offset.saturating_add(u64::from(inst.decoded.len).max(1));
                            a.space == range.space && a.offset < range.end && end > range.start
                        })
                });
        if overlaps {
            let _i1 = evict_entries.insert(entry);
            let _i2 = addrs.insert(entry);
        }
    }
    for &entry in &evict_entries {
        if let Some(f) = view.function_at(entry) {
            let _i = dirty.insert(f.id);
        }
    }

    inner.rekey_caches_except(base_rev, new_rev, &dirty);
    inner
        .lifted_cache
        .retain(|&(r, entry), _| r != new_rev || !evict_entries.contains(&entry));
    inner.clear_exec_runtime();
    Ok((dirty, addrs))
}

fn unblock_all(inner: &mut SessionInner) -> Vec<FuncId> {
    let mut out: BTreeSet<FuncId> = inner.fixups.unblock_matching(None).into_iter().collect();
    if let Some((_, ref sched)) = inner.wavefront
        && let Ok(more) = sched.unblock_by_spec(None)
    {
        out.extend(more);
    }
    out.into_iter().collect()
}

fn unblock_addrs(
    inner: &mut SessionInner,
    addrs: &BTreeSet<Address>,
    range: Option<AddrRange>,
) -> Vec<FuncId> {
    let mut all_addrs = addrs.clone();
    if let Some(r) = range {
        for a in inner.fixups.blocked_addrs() {
            if a.space == r.space && a.offset >= r.start && a.offset < r.end {
                let _ins = all_addrs.insert(a);
            }
        }
    }
    let mut out: BTreeSet<FuncId> = inner
        .fixups
        .unblock_matching(Some(&all_addrs))
        .into_iter()
        .collect();
    if let Some((_, ref sched)) = inner.wavefront
        && let Ok(more) = sched.unblock_by_spec(Some(&all_addrs))
    {
        out.extend(more);
    }
    out.into_iter().collect()
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! `FidIndex` library demarcation for `diff`/`load`, FID-aware diff dispatch via
//! [`diff_programs_with_mode_and_options`], and lifted basic-block span mappings
//! ([`block_span_mappings_from_diff`]) that preserve interior annotations on modified functions
//! during `v1 -> v2` knowledge migration.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use gndli_core::{Address, FuncId, ProgramDb, ProgramView};
use gndli_lift::{BlockKey, CfgEdgeKind, LiftedFunction, Lifter, lift_function};
use gndli_loader::{
    BasicBlockFeatures, BlockSpanMapping, BsimDiffOptions, BsimDiffReport, DiffMode, DiffOutcome,
    FidIndex, LibraryDemarcation, LoadOptions, MigrationApplyReport, MigrationOptions,
    MigrationPlan, MigrationStatus, block_span_mappings_from_diff, diff_basic_blocks,
    diff_programs_with_mode_and_options, enrich_basic_block_features, load_bytes, plan_migration,
    seed_library_demarcations,
};
use serde::{Deserialize, Serialize};

use crate::error::AgentError;
use crate::sandbox::SandboxMode;
use crate::session::{MAX_LOAD_BYTES, ProjectSession, read_regular_file_bounded_checked};

/// Minimum FID match confidence (basis points) accepted for `LIB:*` demarcation.
pub const DEFAULT_FID_MIN_CONFIDENCE_BPS: u16 = 8_000;

/// Maximum `ModifiedWithPrior` functions lifted per migration to derive block span mappings.
pub const MAX_MIGRATION_BLOCK_MAP_FUNCS: usize = 512;

/// First non-whitespace byte identifying a serialized JSON `FidIndex` (`[FidEntry, ...]`).
const FID_JSON_ARRAY_OPEN: u8 = b'[';

/// Per-program `LIB:*` demarcation summary produced from a [`FidIndex`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FidDemarcationDto {
    /// Unambiguous library function matches.
    pub library_matches: usize,
    /// Contiguous merged `LIB:*` regions.
    pub library_regions: usize,
    /// Sorted distinct library identifiers covered by the regions.
    pub libraries: Vec<String>,
    /// Annotations/renames committed into the program database (`0` when not seeded).
    pub seeded: usize,
}

/// FID summary attached to `gndli load --fid-db` output.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FidLoadSummaryDto {
    /// Signature entries in the loaded [`FidIndex`].
    pub index_entries: usize,
    /// Minimum match confidence applied (basis points).
    pub min_confidence_bps: u16,
    /// Demarcation applied to the loaded program.
    pub demarcation: FidDemarcationDto,
}

/// FID summary attached to `diff` responses when `--fid-db` / `fid_db` is supplied.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FidDiffSummaryDto {
    /// Signature entries in the loaded [`FidIndex`].
    pub index_entries: usize,
    /// Minimum match confidence applied (basis points).
    pub min_confidence_bps: u16,
    /// Demarcation of program `A`.
    pub side_a: FidDemarcationDto,
    /// Demarcation of program `B`.
    pub side_b: FidDemarcationDto,
}

/// Summary of lifted basic-block span mappings used during migration.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MigrationBlockMapDto {
    /// `ModifiedWithPrior` functions considered for block mapping.
    pub candidates: usize,
    /// Functions with at least one exact/masked block span mapping.
    pub mapped_functions: usize,
    /// Total block spans passed to the migration engine.
    pub spans: usize,
    /// Functions skipped because lifting failed.
    pub lift_failures: usize,
    /// `true` when candidates exceeded [`MAX_MIGRATION_BLOCK_MAP_FUNCS`].
    pub truncated: bool,
    /// ISA/lift error that disabled or degraded block mapping, if any.
    pub isa_error: Option<String>,
}

/// Block span mappings keyed by new-program [`FuncId`] plus their summary.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MigrationBlockMappings {
    /// Span mappings keyed by `MigrationEntry::func_b`.
    pub mappings: BTreeMap<FuncId, Vec<BlockSpanMapping>>,
    /// Aggregate summary.
    pub summary: MigrationBlockMapDto,
}

/// Outcome of [`ProjectSession::migrate_from_lifted`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiftedMigrationOutcome {
    /// Migration plan.
    pub plan: MigrationPlan,
    /// Applied report (`None` for dry runs).
    pub applied: Option<MigrationApplyReport>,
    /// Block-mapping summary (`None` for dry runs).
    pub block_mapping: Option<MigrationBlockMapDto>,
}

/// Parse a FID database from `bytes`: either a JSON-serialized [`FidIndex`] (`[FidEntry, ...]`)
/// or a reference binary whose named functions are indexed under library `label`.
pub fn fid_index_from_bytes(bytes: &[u8], label: Option<&str>) -> Result<FidIndex, AgentError> {
    let first = bytes.iter().copied().find(|b| !b.is_ascii_whitespace());
    let index = if first == Some(FID_JSON_ARRAY_OPEN) {
        serde_json::from_slice::<FidIndex>(bytes).map_err(|err| {
            AgentError::InvalidArgument(format!("invalid JSON FID database: {err}"))
        })?
    } else {
        let (db, _report) = load_bytes(bytes, &LoadOptions::default())?;
        FidIndex::from_program_view(&db.view(), label)
    };
    if index.is_empty() {
        return Err(AgentError::InvalidArgument(
            "FID database contains no function signatures".to_string(),
        ));
    }
    Ok(index)
}

/// Read and parse a FID database at `path` under `sandbox` (regular non-symlink file checks,
/// [`MAX_LOAD_BYTES`] bound); the file stem labels reference-binary entries.
pub fn load_fid_index_checked(path: &Path, sandbox: SandboxMode) -> Result<FidIndex, AgentError> {
    let bytes = read_regular_file_bounded_checked(path, MAX_LOAD_BYTES, sandbox)?;
    let label = path.file_stem().and_then(|s| s.to_str());
    fid_index_from_bytes(&bytes, label)
}

fn demarcation_dto(dem: &LibraryDemarcation, seeded: usize) -> FidDemarcationDto {
    let libraries: BTreeSet<String> = dem.regions.iter().map(|r| r.library.clone()).collect();
    FidDemarcationDto {
        library_matches: dem.matches.len(),
        library_regions: dem.regions.len(),
        libraries: libraries.into_iter().collect(),
        seeded,
    }
}

/// Compute (without mutating) the `LIB:*` demarcation of `view` against `fid`.
#[must_use]
pub fn fid_demarcate_view(view: &ProgramView, fid: &FidIndex) -> FidDemarcationDto {
    demarcation_dto(
        &fid.demarcate_program(view, DEFAULT_FID_MIN_CONFIDENCE_BPS),
        0,
    )
}

/// Demarcate `db` against `fid` and atomically seed `LIB:*` annotations (renaming non-`User`
/// placeholder functions) via [`seed_library_demarcations`].
pub fn fid_seed_db(db: &mut ProgramDb, fid: &FidIndex) -> Result<FidDemarcationDto, AgentError> {
    let dem = fid.demarcate_program(&db.view(), DEFAULT_FID_MIN_CONFIDENCE_BPS);
    let seeded = seed_library_demarcations(db, &dem, true)?;
    Ok(demarcation_dto(&dem, seeded))
}

/// Build [`BsimDiffOptions`] wired with an optional [`FidIndex`] (stage 4 `FidMatch`).
#[must_use]
pub fn bsim_options_with_fid(fid: Option<&FidIndex>) -> BsimDiffOptions<'_> {
    match fid {
        Some(index) => BsimDiffOptions::default().with_fid(index),
        None => BsimDiffOptions::default(),
    }
}

/// Diff `a` against `b` in `mode` via [`diff_programs_with_mode_and_options`] with optional FID.
#[must_use]
pub fn diff_views_with_fid(
    a: &ProgramView,
    b: &ProgramView,
    mode: DiffMode,
    fid: Option<&FidIndex>,
) -> DiffOutcome {
    diff_programs_with_mode_and_options(a, b, mode, &bsim_options_with_fid(fid))
}

fn resolve_bb_target_id(
    key_to_id: &BTreeMap<BlockKey, u64>,
    target: Address,
    ctx: gndli_sleigh::ContextState,
) -> Option<u64> {
    if let Some(&id) = key_to_id.get(&(target, ctx)) {
        return Some(id);
    }
    key_to_id
        .iter()
        .find(|&(&(addr, _), _)| addr == target)
        .map(|(_, &id)| id)
}

/// Convert a lifted CFG into [`BasicBlockFeatures`] enriched via [`enrich_basic_block_features`].
pub(crate) fn lifted_to_bb_features(
    lf: &LiftedFunction,
    view: &ProgramView,
) -> Vec<BasicBlockFeatures> {
    let mut key_to_id: BTreeMap<BlockKey, u64> = BTreeMap::new();
    for (idx, &key) in lf.blocks.keys().enumerate() {
        let _prev = key_to_id.insert(key, idx as u64);
    }
    let mut preds_map: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for (&key, bb) in &lf.blocks {
        let src_id = key_to_id.get(&key).copied().unwrap_or(0);
        for e in &bb.edges {
            if e.kind != CfgEdgeKind::Call
                && let Some(t) = e.target
                && let Some(dst_id) =
                    resolve_bb_target_id(&key_to_id, t, e.target_context.unwrap_or(key.1))
            {
                preds_map.entry(dst_id).or_default().push(src_id);
            }
        }
    }
    let mut out = Vec::with_capacity(lf.blocks.len());
    for (&key, bb) in &lf.blocks {
        let start = key.0;
        let id = key_to_id.get(&key).copied().unwrap_or(0);
        let mut raw_bytes = Vec::new();
        let mut mnemonics = Vec::new();
        for inst in &bb.insts {
            mnemonics.push(inst.decoded.mnemonic.to_ascii_lowercase());
            if let Ok(bs) = view.read_bytes(inst.decoded.addr, usize::from(inst.decoded.len)) {
                raw_bytes.extend_from_slice(&bs);
            }
        }
        let byte_len = u32::try_from(raw_bytes.len()).unwrap_or(u32::MAX);
        let bytes_hash = (!raw_bytes.is_empty()).then(|| *blake3::hash(&raw_bytes).as_bytes());
        let mut succs = Vec::new();
        let mut callees = BTreeSet::new();
        for e in &bb.edges {
            if e.kind == CfgEdgeKind::Call {
                if let Some(t) = e.target
                    && let Some(label) = view
                        .function_at(t)
                        .map(|tf| tf.name.clone())
                        .or_else(|| view.symbols_at(t).first().map(|s| s.name.clone()))
                {
                    let _ins = callees.insert(label);
                }
            } else if let Some(t) = e.target
                && let Some(dst_id) =
                    resolve_bb_target_id(&key_to_id, t, e.target_context.unwrap_or(key.1))
            {
                succs.push(dst_id);
            }
        }
        let is_exit = succs.is_empty();
        let mut preds = preds_map.remove(&id).unwrap_or_default();
        preds.sort_unstable();
        preds.dedup();
        out.push(BasicBlockFeatures {
            id,
            addr: start,
            byte_len,
            bytes_hash,
            mnemonics,
            spp: None,
            preds,
            succs,
            string_refs: BTreeSet::new(),
            constants: BTreeSet::new(),
            callees,
            is_entry: key == (lf.entry, lf.entry_context),
            is_exit,
            ..BasicBlockFeatures::default()
        });
    }
    enrich_basic_block_features(&mut out);
    out
}

/// Lift the function at `entry` in `view` with `sess`'s ISA and return enriched block features.
pub(crate) fn lifted_block_features(
    sess: &ProjectSession,
    view: &ProgramView,
    entry: Address,
) -> Result<Vec<BasicBlockFeatures>, AgentError> {
    let mut inner = sess.lock()?;
    let isa = inner.ensure_isa()?;
    let lifter = Lifter::from_compiled_isa_arc(isa, std::sync::Arc::clone(&inner.lift_cache));
    let lf = lift_function(&lifter, view, entry, None)?;
    drop(inner);
    Ok(lifted_to_bb_features(&lf, view))
}

fn ensure_session_isa(sess: &ProjectSession) -> Result<(), AgentError> {
    let mut inner = sess.lock()?;
    let _isa = inner.ensure_isa()?;
    Ok(())
}

/// Lift every `ModifiedWithPrior` pair in `plan` (old side via `old_sess`, new side via
/// `new_sess`), diff their basic blocks, and collect exact/masked [`BlockSpanMapping`]s.
///
/// Lifting is skipped entirely (recording [`MigrationBlockMapDto::isa_error`]) when either
/// session cannot provide an ISA.
pub fn migration_block_mappings(
    old_sess: &ProjectSession,
    old_view: &ProgramView,
    new_sess: &ProjectSession,
    new_view: &ProgramView,
    plan: &MigrationPlan,
) -> MigrationBlockMappings {
    let mut out = MigrationBlockMappings::default();
    let pairs: Vec<BlockMapCandidate> = plan
        .entries
        .iter()
        .filter(|e| e.status == MigrationStatus::ModifiedWithPrior)
        .filter_map(|e| {
            e.addr_a.map(|addr_a| BlockMapCandidate {
                func_b: e.func_b,
                addr_a,
                addr_b: e.addr_b,
            })
        })
        .collect();
    out.summary.candidates = pairs.len();
    if pairs.is_empty() {
        return out;
    }
    for sess in [old_sess, new_sess] {
        if let Err(err) = ensure_session_isa(sess) {
            out.summary.isa_error = Some(err.to_string());
            return out;
        }
    }
    out.summary.truncated = pairs.len() > MAX_MIGRATION_BLOCK_MAP_FUNCS;
    for cand in pairs.into_iter().take(MAX_MIGRATION_BLOCK_MAP_FUNCS) {
        match candidate_spans(old_sess, old_view, new_sess, new_view, &cand) {
            Ok(spans) if !spans.is_empty() => {
                out.summary.mapped_functions += 1;
                out.summary.spans += spans.len();
                let _prev = out.mappings.insert(cand.func_b, spans);
            }
            Ok(_) => {}
            Err(err) => {
                out.summary.lift_failures += 1;
                if out.summary.isa_error.is_none() {
                    out.summary.isa_error = Some(err.to_string());
                }
            }
        }
    }
    out
}

/// Matched `ModifiedWithPrior` function pair considered for block span mapping.
struct BlockMapCandidate {
    func_b: FuncId,
    addr_a: Address,
    addr_b: Address,
}

fn candidate_spans(
    old_sess: &ProjectSession,
    old_view: &ProgramView,
    new_sess: &ProjectSession,
    new_view: &ProgramView,
    cand: &BlockMapCandidate,
) -> Result<Vec<BlockSpanMapping>, AgentError> {
    let bbs_a = lifted_block_features(old_sess, old_view, cand.addr_a)?;
    let bbs_b = lifted_block_features(new_sess, new_view, cand.addr_b)?;
    Ok(block_span_mappings_from_diff(
        &diff_basic_blocks(&bbs_a, &bbs_b),
        &bbs_a,
    ))
}

impl ProjectSession {
    /// Plan and (unless `dry_run`) apply a `v1 -> v2` migration from `old_view` (owned by
    /// `old_sess`) into this session, relocating interior annotations of modified functions via
    /// lifted basic-block span mappings when both sessions provide an ISA.
    pub fn migrate_from_lifted(
        &self,
        old_sess: &Self,
        old_view: &ProgramView,
        report: &BsimDiffReport,
        opts: &MigrationOptions,
        dry_run: bool,
    ) -> Result<LiftedMigrationOutcome, AgentError> {
        if dry_run {
            let (plan, applied) = self.migrate_from(old_view, report, opts, true)?;
            return Ok(LiftedMigrationOutcome {
                plan,
                applied,
                block_mapping: None,
            });
        }
        let new_view = self.view()?;
        let pre_plan = plan_migration(old_view, &new_view, report, opts);
        let maps = migration_block_mappings(old_sess, old_view, self, &new_view, &pre_plan);
        let (plan, applied) =
            self.migrate_from_with_block_mappings(old_view, report, &maps.mappings, opts, false)?;
        Ok(LiftedMigrationOutcome {
            plan,
            applied,
            block_mapping: Some(maps.summary),
        })
    }
}

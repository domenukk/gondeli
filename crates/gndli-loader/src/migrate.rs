//! Epistemic `v1 -> v2` knowledge migration built on top of [`crate::BsimDiffReport`].
//!
//! Classifies every function in the target (`new`) binary into one of four epistemic states
//! ([`MigrationStatus`]), propagates callee contract changes to callers, and atomically copies
//! verified function names, symbols, comments/annotations, signatures, and types (including
//! self-referential structs/unions) inside a single [`gndli_core::ProgramTx`] without ever
//! overwriting higher-confidence symbols.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    Address, Annotation, Confidence, FastMap, FastSet, FieldDef, FuncId, Function, ParamDef,
    ProgramDb, ProgramTx, ProgramView, Provenance, ProvenanceKind, RevisionId, Symbol, SymbolKind,
    TypeDef, TypeId, TypeStore, new_fast_map, new_fast_set,
};
use serde::{Deserialize, Serialize};

use crate::bsim::{BsimDiffReport, CascadeStage, StructDrift, StructDriftEntry};
use crate::bsim_auto::{MAX_AUTO_FUNC_BYTES, extract_program_features};
use crate::bsim_drift::{
    canonical_type_digests, referenced_struct_names, types_structurally_equal,
};
use crate::bsim_lifted::is_placeholder_name;
pub use crate::bsim_lifted::{BlockSpanMapping, block_span_mappings_from_diff};
use crate::error::LoaderError;
pub use crate::text_diff::provenance_kind_rank;

/// Prefix prepended once to [`Provenance::source_note`] when migrating a fact.
const MIGRATED_PREFIX: &str = "migrated:";

/// Annotation key storing the migrated [`MigrationStatus`] label at each function entry.
pub const MIGRATION_STATUS_KEY: &str = "migration.status";

/// Annotation key storing provenance of the matched source function (`addr|name|stage|bps`).
pub const MIGRATION_SOURCE_KEY: &str = "migration.source";

/// Four-state epistemic classification assigned to each function in the new binary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MigrationStatus {
    /// Byte-identical (exact or relocation-masked) match with no contract change; prior facts
    /// carry over and remain closed.
    IdenticalClosed,
    /// Matched function whose body or contract changed (or matched at a non-exact stage); prior
    /// facts carry over as priors for review/re-verification.
    ModifiedWithPrior,
    /// Function present only in the new binary (or below the confidence threshold).
    NetNew,
    /// Function's own bytes are unchanged, but at least one callee experienced a contract change
    /// (signature, calling convention, `noreturn`, or drifted struct layout); must be reopened.
    CallerReopenOnContractChange,
}

impl MigrationStatus {
    /// Return the canonical lowercase string label.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IdenticalClosed => "identical_closed",
            Self::ModifiedWithPrior => "modified_with_prior",
            Self::NetNew => "net_new",
            Self::CallerReopenOnContractChange => "caller_reopen_on_contract_change",
        }
    }

    /// Return `true` when this function requires (re-)analysis in the new revision.
    #[inline]
    #[must_use]
    pub const fn needs_reopen(self) -> bool {
        !matches!(self, Self::IdenticalClosed)
    }
}

/// Configuration controlling [`plan_migration`] and [`apply_migration`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MigrationOptions {
    /// Minimum match confidence in basis points required to migrate facts (default `6_000`).
    pub min_match_confidence_bps: u16,
    /// Copy non-placeholder function names (and matching function symbols) when safe.
    pub copy_names: bool,
    /// Copy comment annotations (`"comment"` and `"comment.*"`).
    pub copy_comments: bool,
    /// Copy non-comment annotations (excluding `"migration.*"`).
    pub copy_annotations: bool,
    /// Copy function signatures (`TypeId`), `calling_conv`, and `is_noreturn`.
    pub copy_signatures: bool,
    /// Copy missing named types (`Struct`, `Union`, `Enum`, `Typedef`) into the new `TypeStore`.
    pub copy_types: bool,
    /// Write [`MIGRATION_STATUS_KEY`] / [`MIGRATION_SOURCE_KEY`] annotations into `new_db`.
    pub record_status_annotations: bool,
    /// When `true`, overwrite existing facts even if `new_db` holds equal or higher authority.
    pub force: bool,
}

impl Default for MigrationOptions {
    fn default() -> Self {
        Self {
            min_match_confidence_bps: 6_000,
            copy_names: true,
            copy_comments: true,
            copy_annotations: true,
            copy_signatures: true,
            copy_types: true,
            record_status_annotations: true,
            force: false,
        }
    }
}

/// Planned migration classification for a single function in the new binary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MigrationEntry {
    /// Function identifier in the new program.
    pub func_b: FuncId,
    /// Entry address in the new program.
    pub addr_b: Address,
    /// Current function name in the new program.
    pub name_b: String,
    /// Matched function identifier in the old program, if any.
    pub func_a: Option<FuncId>,
    /// Matched entry address in the old program, if any.
    pub addr_a: Option<Address>,
    /// Matched function name in the old program, if any.
    pub name_a: Option<String>,
    /// Assigned epistemic status.
    pub status: MigrationStatus,
    /// Cascade stage that matched this pair, if any.
    pub match_stage: Option<CascadeStage>,
    /// Raw match confidence in basis points, if matched.
    pub match_confidence: Option<Confidence>,
    /// Scaled provenance confidence (`old_conf * match_conf / 10_000`), if matched.
    pub effective_confidence: Option<Confidence>,
    /// `true` when this function's own signature/calling-conv/struct contract changed.
    pub contract_changed: bool,
    /// Callees in the new program whose `contract_changed == true` triggered reopen/review.
    pub changed_callees: Vec<FuncId>,
    /// Deterministic explanation strings describing the classification.
    pub reasons: Vec<String>,
}

/// Complete migration plan produced by [`plan_migration`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MigrationPlan {
    /// One entry per function in the new program, sorted by ascending `(addr_b, func_b)`.
    pub entries: Vec<MigrationEntry>,
    /// Functions in the old program with no accepted match in the new program.
    pub unmatched_a: Vec<FuncId>,
    /// Non-invariant struct layout drifts forwarded from the [`BsimDiffReport`].
    pub struct_drifts: Vec<StructDriftEntry>,
    /// Counts of entries grouped by [`MigrationStatus`].
    pub status_counts: BTreeMap<MigrationStatus, usize>,
    /// Overall diff similarity in basis points (`0..=10_000`).
    pub similarity_bps: u16,
}

impl MigrationPlan {
    /// Return all new-program [`FuncId`]s with [`MigrationStatus::needs_reopen`] == `true`.
    #[must_use]
    pub fn reopened_functions(&self) -> Vec<FuncId> {
        self.entries
            .iter()
            .filter(|e| e.status.needs_reopen())
            .map(|e| e.func_b)
            .collect()
    }

    /// Look up the planned entry for `func_b`.
    #[must_use]
    pub fn entry_for(&self, func_b: FuncId) -> Option<&MigrationEntry> {
        self.entries.iter().find(|e| e.func_b == func_b)
    }
}

/// Summary counters returned after atomically applying a [`MigrationPlan`] via [`apply_migration`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MigrationApplyReport {
    /// Number of functions in `new_db` renamed from `old`.
    pub functions_renamed: usize,
    /// Number of function symbols inserted or updated in `new_db`.
    pub symbols_updated: usize,
    /// Number of function signatures (or calling-conv/noreturn contracts) copied.
    pub signatures_copied: usize,
    /// Number of comments/annotations copied from `old`.
    pub annotations_copied: usize,
    /// Number of distinct new types inserted into `new_db`'s [`TypeStore`].
    pub types_copied: usize,
    /// Number of candidate updates skipped because `new_db` already held equal/higher confidence.
    pub skipped_lower_confidence: usize,
    /// Number of `migration.*` status/source annotations written.
    pub status_annotations_written: usize,
    /// Final committed [`RevisionId`] of `new_db` (unchanged if no mutations occurred).
    pub revision: RevisionId,
}

/// Build a deterministic [`MigrationPlan`] classifying every function in `new` relative to `old`
/// using `report` (automatically extracting Layer-0 call edges from `new`).
#[must_use]
pub fn plan_migration(
    old: &ProgramView,
    new: &ProgramView,
    report: &BsimDiffReport,
    opts: &MigrationOptions,
) -> MigrationPlan {
    plan_migration_with_callgraph(old, new, report, None, opts)
}

/// Variant of [`plan_migration`] that also accepts optional caller-supplied outgoing call edges
/// (`caller -> callees`) in `new` (merged with Layer-0 extracted edges).
#[must_use]
pub fn plan_migration_with_callgraph(
    old: &ProgramView,
    new: &ProgramView,
    report: &BsimDiffReport,
    extra_callees_b: Option<&BTreeMap<FuncId, Vec<FuncId>>>,
    opts: &MigrationOptions,
) -> MigrationPlan {
    let breaking_structs: FastSet<&str> = report
        .struct_drifts
        .iter()
        .filter(|d| {
            matches!(
                d.drift,
                StructDrift::LayoutShifted { .. } | StructDrift::Changed { .. }
            )
        })
        .map(|d| d.name.as_str())
        .collect();

    let mut match_by_b: FastMap<FuncId, (FuncId, CascadeStage, Confidence)> = new_fast_map();
    let mut unmatched_a: BTreeSet<FuncId> = report.cascade.unmatched_a.iter().copied().collect();
    let mut rejected_b: FastSet<FuncId> = new_fast_set();
    for m in &report.cascade.matched {
        if m.confidence.bps() >= opts.min_match_confidence_bps {
            let _prev = match_by_b.insert(m.func_b, (m.func_a, m.stage, m.confidence));
        } else {
            let _ins = unmatched_a.insert(m.func_a);
            let _ins = rejected_b.insert(m.func_b);
        }
    }

    let mut entries: Vec<MigrationEntry> = Vec::new();
    let mut contract_changed_set: FastSet<FuncId> = new_fast_set();

    for fb in new.functions() {
        if let Some(&(fa_id, stage, match_conf)) = match_by_b.get(&fb.id)
            && let Some(fa) = old.function(fa_id)
        {
            let eff_conf = scale_confidence(fa.provenance.confidence, match_conf);
            let is_exact_bytes =
                matches!(stage, CascadeStage::ExactHash | CascadeStage::MaskedHash);
            let mut reasons = Vec::new();
            let (contract_changed, contract_reasons) =
                detect_contract_change(old, fa, new, fb, &breaking_structs);
            reasons.extend(contract_reasons);

            let status = if is_exact_bytes && !contract_changed {
                MigrationStatus::IdenticalClosed
            } else {
                if !is_exact_bytes {
                    reasons.push(format!("matched via non-exact stage {stage:?}"));
                }
                MigrationStatus::ModifiedWithPrior
            };
            if contract_changed {
                let _ins = contract_changed_set.insert(fb.id);
            }
            entries.push(MigrationEntry {
                func_b: fb.id,
                addr_b: fb.entry,
                name_b: fb.name.clone(),
                func_a: Some(fa.id),
                addr_a: Some(fa.entry),
                name_a: Some(fa.name.clone()),
                status,
                match_stage: Some(stage),
                match_confidence: Some(match_conf),
                effective_confidence: Some(eff_conf),
                contract_changed,
                changed_callees: Vec::new(),
                reasons,
            });
        } else {
            let mut reasons = Vec::new();
            if rejected_b.contains(&fb.id) {
                reasons.push("match below min_match_confidence_bps".to_string());
            } else {
                reasons.push("no matching function in old program".to_string());
            }
            entries.push(MigrationEntry {
                func_b: fb.id,
                addr_b: fb.entry,
                name_b: fb.name.clone(),
                func_a: None,
                addr_a: None,
                name_a: None,
                status: MigrationStatus::NetNew,
                match_stage: None,
                match_confidence: None,
                effective_confidence: None,
                contract_changed: false,
                changed_callees: Vec::new(),
                reasons,
            });
        }
    }

    // Build outgoing call graph for `new` only when at least one callee's contract changed.
    let mut callees_map: BTreeMap<FuncId, BTreeSet<FuncId>> = BTreeMap::new();
    if !contract_changed_set.is_empty() {
        for (fid, feat) in extract_program_features(new) {
            if !feat.callees.is_empty() {
                callees_map.entry(fid).or_default().extend(feat.callees);
            }
        }
        if let Some(extra) = extra_callees_b {
            for (&fid, list) in extra {
                callees_map
                    .entry(fid)
                    .or_default()
                    .extend(list.iter().copied());
            }
        }
    }

    for entry in &mut entries {
        if let Some(callees) = callees_map.get(&entry.func_b) {
            let changed: Vec<FuncId> = callees
                .iter()
                .copied()
                .filter(|&cid| cid != entry.func_b && contract_changed_set.contains(&cid))
                .collect();
            if !changed.is_empty() {
                if entry.status == MigrationStatus::IdenticalClosed {
                    entry.status = MigrationStatus::CallerReopenOnContractChange;
                }
                for &cid in &changed {
                    let label = new
                        .function(cid)
                        .map(|f| f.name.clone())
                        .unwrap_or_else(|| cid.to_string());
                    entry
                        .reasons
                        .push(format!("callee `{label}` ({cid}) contract changed"));
                }
                entry.changed_callees = changed;
            }
        }
    }

    entries.sort_by(|a, b| {
        a.addr_b
            .cmp(&b.addr_b)
            .then_with(|| a.func_b.cmp(&b.func_b))
    });

    let mut status_counts: BTreeMap<MigrationStatus, usize> = BTreeMap::new();
    for e in &entries {
        *status_counts.entry(e.status).or_insert(0) += 1;
    }

    MigrationPlan {
        entries,
        unmatched_a: unmatched_a.into_iter().collect(),
        struct_drifts: report.struct_drifts.clone(),
        status_counts,
        similarity_bps: report.cascade.similarity_bps,
    }
}

fn detect_contract_change(
    old: &ProgramView,
    fa: &Function,
    new: &ProgramView,
    fb: &Function,
    breaking_structs: &FastSet<&str>,
) -> (bool, Vec<String>) {
    let mut changed = false;
    let mut reasons = Vec::new();

    if let (Some(sa), Some(sb)) = (fa.signature, fb.signature)
        && !types_structurally_equal(old.types(), sa, new.types(), sb)
    {
        changed = true;
        reasons.push("function signature type changed".to_string());
    }
    if let (Some(ca), Some(cb)) = (&fa.calling_conv, &fb.calling_conv)
        && ca != cb
    {
        changed = true;
        reasons.push(format!("calling convention changed from `{ca}` to `{cb}`"));
    }
    if (!fa.is_noreturn && fb.is_noreturn)
        || (fa.is_noreturn && !fb.is_noreturn && fb.signature.is_some())
    {
        changed = true;
        reasons.push("noreturn attribute changed".to_string());
    }
    if !breaking_structs.is_empty() {
        let mut drifted_refs: BTreeSet<String> = BTreeSet::new();
        if let Some(sa) = fa.signature {
            for sname in referenced_struct_names(old.types(), sa) {
                if breaking_structs.contains(sname.as_str()) {
                    let _ins = drifted_refs.insert(sname);
                }
            }
        }
        if let Some(sb) = fb.signature {
            for sname in referenced_struct_names(new.types(), sb) {
                if breaking_structs.contains(sname.as_str()) {
                    let _ins = drifted_refs.insert(sname);
                }
            }
        }
        if !drifted_refs.is_empty() {
            changed = true;
            let joined: Vec<&str> = drifted_refs.iter().map(String::as_str).collect();
            reasons.push(format!(
                "referenced struct layout drifted: {}",
                joined.join(", ")
            ));
        }
    }
    (changed, reasons)
}

/// Atomically apply `plan` by copying verified function names, symbols, comments/annotations,
/// signatures, and types from `old` into `new_db` within a single [`ProgramTx`].
///
/// Higher-confidence existing facts are never overwritten. If an error occurs, the transaction
/// rolls back automatically and `new_db` remains at its original revision.
pub fn apply_migration(
    old: &ProgramView,
    new_db: &mut ProgramDb,
    plan: &MigrationPlan,
    opts: &MigrationOptions,
) -> Result<MigrationApplyReport, LoaderError> {
    apply_migration_impl(old, new_db, plan, None, opts)
}

/// Variant of [`apply_migration`] accepting optional per-function [`BlockSpanMapping`]s (keyed by
/// target [`FuncId`]) to relocate interior annotations inside `ModifiedWithPrior` functions.
pub fn apply_migration_with_block_mappings(
    old: &ProgramView,
    new_db: &mut ProgramDb,
    plan: &MigrationPlan,
    block_mappings: &BTreeMap<FuncId, Vec<BlockSpanMapping>>,
    opts: &MigrationOptions,
) -> Result<MigrationApplyReport, LoaderError> {
    apply_migration_impl(old, new_db, plan, Some(block_mappings), opts)
}

fn apply_migration_impl(
    old: &ProgramView,
    new_db: &mut ProgramDb,
    plan: &MigrationPlan,
    block_mappings: Option<&BTreeMap<FuncId, Vec<BlockSpanMapping>>>,
    opts: &MigrationOptions,
) -> Result<MigrationApplyReport, LoaderError> {
    let base_rev = new_db.revision();
    let new_view = new_db.view();
    let old_ann_index = index_annotations_by_addr(old);
    let old_sym_index = index_func_symbols(old.symbols(), true);
    let mut tx = new_db.begin();
    let mut new_sym_index: FastMap<Address, Symbol> =
        index_func_symbols(tx.snapshot().symbols.values(), false)
            .into_iter()
            .map(|(addr, sym)| (addr, sym.clone()))
            .collect();
    let initial_types_len = tx.snapshot().types.len();
    let mut report = MigrationApplyReport {
        functions_renamed: 0,
        symbols_updated: 0,
        signatures_copied: 0,
        annotations_copied: 0,
        types_copied: 0,
        skipped_lower_confidence: 0,
        status_annotations_written: 0,
        revision: base_rev,
    };

    let mut type_copier = TypeCopier::new(old.types(), &tx.snapshot().types);
    if opts.copy_types {
        let mut existing_names: FastSet<String> = new_fast_set();
        for (_id, def) in tx.snapshot().types.iter() {
            if let Some(name) = named_type_key(def) {
                let _ins = existing_names.insert(name);
            }
        }
        for (old_id, def) in old.types().iter() {
            if let Some(name) = named_type_key(def)
                && !existing_names.contains(&name)
            {
                let _new_id = type_copier.copy_type(&mut tx, old_id)?;
                let _ins = existing_names.insert(name);
            }
        }
    }

    for entry in &plan.entries {
        if let Some(func_a_id) = entry.func_a
            && let Some(fa) = old.function(func_a_id)
            && let Some(mut fb) = tx.snapshot().functions.get(&entry.func_b).cloned()
        {
            let match_conf = entry.match_confidence.unwrap_or(Confidence::MIN);
            let eff_conf = entry
                .effective_confidence
                .unwrap_or_else(|| scale_confidence(fa.provenance.confidence, match_conf));
            let migrated_prov = migrated_provenance(&fa.provenance, eff_conf, base_rev.seq)?;
            let mut func_dirty = false;
            let orig_fb_prov = fb.provenance.clone();
            let beats_orig = opts.force
                || (!entry.contract_changed && beats_authority(&orig_fb_prov, &migrated_prov));
            if opts.copy_names && !is_placeholder_name(&fa.name) && fb.name != fa.name {
                if can_overwrite_name(&fb.name, &fb.provenance, &migrated_prov, opts.force) {
                    fb.name = fa.name.clone();
                    fb.provenance = migrated_prov.clone();
                    func_dirty = true;
                    report.functions_renamed += 1;
                } else {
                    report.skipped_lower_confidence += 1;
                }
            }

            if opts.copy_signatures {
                let mut contract_copied = false;
                if let Some(old_sig) = fa.signature {
                    let already_equiv = fb.signature.is_some_and(|cur_sig| {
                        types_structurally_equal(
                            old.types(),
                            old_sig,
                            &tx.snapshot().types,
                            cur_sig,
                        )
                    });
                    if !already_equiv {
                        if fb.signature.is_none() || beats_orig {
                            let new_sig = type_copier.copy_type(&mut tx, old_sig)?;
                            if fb.signature != Some(new_sig) {
                                fb.signature = Some(new_sig);
                                func_dirty = true;
                                contract_copied = true;
                            }
                        } else if fb.signature.is_some() {
                            report.skipped_lower_confidence += 1;
                        }
                    }
                }
                if let Some(cc) = &fa.calling_conv
                    && fb.calling_conv.as_deref() != Some(cc.as_str())
                {
                    if fb.calling_conv.is_none() || beats_orig {
                        fb.calling_conv = Some(cc.clone());
                        func_dirty = true;
                        contract_copied = true;
                    } else {
                        report.skipped_lower_confidence += 1;
                    }
                }
                if fa.is_noreturn && !fb.is_noreturn {
                    if opts.force || !entry.contract_changed {
                        fb.is_noreturn = true;
                        func_dirty = true;
                        contract_copied = true;
                    } else {
                        report.skipped_lower_confidence += 1;
                    }
                }
                if contract_copied {
                    report.signatures_copied += 1;
                }
            }

            if func_dirty {
                tx.put_function(fb.clone())?;
            }

            if opts.copy_names {
                migrate_function_symbol(
                    &old_sym_index,
                    &mut new_sym_index,
                    &mut tx,
                    SymMigrateCtx {
                        fa,
                        fb: &fb,
                        match_conf,
                        rev_seq: base_rev.seq,
                        force: opts.force,
                    },
                    &mut report,
                )?;
            }

            if opts.copy_comments || opts.copy_annotations {
                let spans = block_mappings
                    .and_then(|map| map.get(&entry.func_b))
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                copy_annotations_for_func(
                    old,
                    &new_view,
                    &old_ann_index,
                    &mut tx,
                    AnnMigrateCtx {
                        fa,
                        fb: &fb,
                        entry,
                        match_conf,
                        rev_seq: base_rev.seq,
                        opts,
                        block_spans: spans,
                    },
                    &mut report,
                )?;
            }
        }

        if opts.record_status_annotations {
            let status_prov = Provenance::new(
                ProvenanceKind::SignatureMatch,
                entry.match_confidence.unwrap_or(Confidence::MAX),
                base_rev.seq,
                "migration",
            )?;
            let status_text = entry.status.as_str().to_string();
            let same_status = tx
                .snapshot()
                .annotations
                .get(&(entry.addr_b, MIGRATION_STATUS_KEY.to_string()))
                .is_some_and(|a| a.text == status_text);
            if !same_status {
                tx.put_annotation(Annotation {
                    addr: entry.addr_b,
                    key: MIGRATION_STATUS_KEY.to_string(),
                    text: status_text,
                    provenance: status_prov.clone(),
                })?;
                report.status_annotations_written += 1;
            }

            if let (Some(addr_a), Some(name_a), Some(stage), Some(conf)) = (
                entry.addr_a,
                entry.name_a.as_deref(),
                entry.match_stage,
                entry.match_confidence,
            ) {
                let src_text = format!("{addr_a}|{name_a}|{stage:?}|{}", conf.bps());
                let same_src = tx
                    .snapshot()
                    .annotations
                    .get(&(entry.addr_b, MIGRATION_SOURCE_KEY.to_string()))
                    .is_some_and(|a| a.text == src_text);
                if !same_src {
                    tx.put_annotation(Annotation {
                        addr: entry.addr_b,
                        key: MIGRATION_SOURCE_KEY.to_string(),
                        text: src_text,
                        provenance: status_prov,
                    })?;
                    report.status_annotations_written += 1;
                }
            }
        }
    }

    report.types_copied = tx.snapshot().types.len().saturating_sub(initial_types_len);
    report.revision = tx.commit()?;
    Ok(report)
}

#[derive(Clone, Copy)]
struct SymMigrateCtx<'a> {
    fa: &'a Function,
    fb: &'a Function,
    match_conf: Confidence,
    rev_seq: u64,
    force: bool,
}

fn index_func_symbols<'a>(
    syms: impl Iterator<Item = &'a Symbol>,
    skip_placeholders: bool,
) -> FastMap<Address, &'a Symbol> {
    let mut map: FastMap<Address, &'a Symbol> = new_fast_map();
    for sym in syms {
        if !matches!(sym.kind, SymbolKind::Function | SymbolKind::Export)
            || (skip_placeholders && is_placeholder_name(&sym.name))
        {
            continue;
        }
        let replace = map.get(&sym.addr).is_none_or(|cur| {
            beats_authority(&cur.provenance, &sym.provenance)
                || (authority_rank(&sym.provenance) == authority_rank(&cur.provenance)
                    && sym.id > cur.id)
        });
        if replace {
            let _prev = map.insert(sym.addr, sym);
        }
    }
    map
}

fn migrate_function_symbol(
    old_syms: &FastMap<Address, &Symbol>,
    new_syms: &mut FastMap<Address, Symbol>,
    tx: &mut ProgramTx<'_>,
    ctx: SymMigrateCtx<'_>,
    report: &mut MigrationApplyReport,
) -> Result<(), LoaderError> {
    let Some(&old_sym) = old_syms.get(&ctx.fa.entry) else {
        return Ok(());
    };
    let eff_conf = scale_confidence(old_sym.provenance.confidence, ctx.match_conf);
    let prov = migrated_provenance(&old_sym.provenance, eff_conf, ctx.rev_seq)?;
    match new_syms.get(&ctx.fb.entry).cloned() {
        Some(mut cur) => {
            if cur.name == old_sym.name {
                return Ok(());
            }
            if can_overwrite_name(&cur.name, &cur.provenance, &prov, ctx.force) {
                cur.name = old_sym.name.clone();
                cur.provenance = prov;
                tx.put_symbol(cur.clone())?;
                let _prev = new_syms.insert(ctx.fb.entry, cur);
                report.symbols_updated += 1;
            } else {
                report.skipped_lower_confidence += 1;
            }
        }
        None => {
            let id = tx.add_symbol(
                old_sym.name.clone(),
                ctx.fb.entry,
                ctx.fb.size.unwrap_or(old_sym.size),
                SymbolKind::Function,
                None,
                prov,
            )?;
            if let Some(inserted) = tx.snapshot().symbols.get(&id).cloned() {
                let _prev = new_syms.insert(ctx.fb.entry, inserted);
            }
            report.symbols_updated += 1;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct AnnMigrateCtx<'a> {
    fa: &'a Function,
    fb: &'a Function,
    entry: &'a MigrationEntry,
    match_conf: Confidence,
    rev_seq: u64,
    opts: &'a MigrationOptions,
    block_spans: &'a [BlockSpanMapping],
}

fn copy_annotations_for_func(
    old: &ProgramView,
    new_view: &ProgramView,
    old_anns: &[&Annotation],
    tx: &mut ProgramTx<'_>,
    ctx: AnnMigrateCtx<'_>,
    report: &mut MigrationApplyReport,
) -> Result<(), LoaderError> {
    let is_byte_aligned = matches!(
        ctx.entry.match_stage,
        Some(CascadeStage::ExactHash | CascadeStage::MaskedHash)
    ) && ctx.fa.size.is_some()
        && ctx.fa.size == ctx.fb.size;
    let block_span_end = ctx
        .block_spans
        .iter()
        .filter(|s| s.addr_a.space == ctx.fa.entry.space && s.addr_a.offset >= ctx.fa.entry.offset)
        .map(|s| (s.addr_a.offset - ctx.fa.entry.offset).saturating_add(s.len))
        .max()
        .unwrap_or(0);
    let scan_span: u64 = if is_byte_aligned {
        ctx.fa.size.unwrap_or(0)
    } else {
        ctx.fa.size.unwrap_or(1).max(1).max(block_span_end)
    };
    let mut prefix_len_cache: Option<u64> = None;

    let start_idx = old_anns.partition_point(|a| a.addr < ctx.fa.entry);
    for ann in &old_anns[start_idx..] {
        if ann.addr.space != ctx.fa.entry.space {
            break;
        }
        let delta = ann.addr.offset - ctx.fa.entry.offset;
        if delta >= scan_span {
            break;
        }
        if ann.key.starts_with("migration.") {
            continue;
        }
        let is_comment = ann.key == "comment" || ann.key.starts_with("comment.");
        if (is_comment && !ctx.opts.copy_comments) || (!is_comment && !ctx.opts.copy_annotations) {
            continue;
        }
        let new_addr = if is_byte_aligned || delta == 0 {
            ctx.fb.entry.checked_add(delta)
        } else if let Some(mapped) = map_via_block_spans(ann.addr, ctx.block_spans) {
            Some(mapped)
        } else {
            let prefix_len = *prefix_len_cache
                .get_or_insert_with(|| common_byte_prefix_len(old, ctx.fa, new_view, ctx.fb));
            (delta < prefix_len)
                .then(|| ctx.fb.entry.checked_add(delta))
                .flatten()
        };
        let Some(new_addr) = new_addr else {
            continue;
        };
        let eff_conf = scale_confidence(ann.provenance.confidence, ctx.match_conf);
        let prov = migrated_provenance(&ann.provenance, eff_conf, ctx.rev_seq)?;
        if let Some(existing) = tx.snapshot().annotations.get(&(new_addr, ann.key.clone())) {
            if existing.text == ann.text {
                continue;
            }
            if !ctx.opts.force && !beats_authority(&existing.provenance, &prov) {
                report.skipped_lower_confidence += 1;
                continue;
            }
        }
        tx.put_annotation(Annotation {
            addr: new_addr,
            key: ann.key.clone(),
            text: ann.text.clone(),
            provenance: prov,
        })?;
        report.annotations_copied += 1;
    }
    Ok(())
}

fn map_via_block_spans(addr: Address, spans: &[BlockSpanMapping]) -> Option<Address> {
    for span in spans {
        if addr.space == span.addr_a.space && addr.offset >= span.addr_a.offset {
            let rel = addr.offset - span.addr_a.offset;
            if rel < span.len {
                return span.addr_b.checked_add(rel);
            }
        }
    }
    None
}

fn common_byte_prefix_len(
    old: &ProgramView,
    fa: &Function,
    new_view: &ProgramView,
    fb: &Function,
) -> u64 {
    let (Some(sa), Some(sb)) = (fa.size, fb.size) else {
        return 0;
    };
    let cap = sa.min(sb).min(MAX_AUTO_FUNC_BYTES);
    let Ok(len) = usize::try_from(cap) else {
        return 0;
    };
    let (Ok(ba), Ok(bb)) = (
        old.read_bytes(fa.entry, len),
        new_view.read_bytes(fb.entry, len),
    ) else {
        return 0;
    };
    ba.iter().zip(&bb).take_while(|(x, y)| x == y).count() as u64
}

fn index_annotations_by_addr(view: &ProgramView) -> Vec<&Annotation> {
    view.annotations().collect()
}

fn scale_confidence(old_conf: Confidence, match_conf: Confidence) -> Confidence {
    let prod = u32::from(old_conf.bps()) * u32::from(match_conf.bps());
    Confidence::new_clamped((prod / 10_000) as u16)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct AuthorityRank {
    kind_rank: u8,
    confidence_bps: u16,
}

const fn authority_rank(prov: &Provenance) -> AuthorityRank {
    AuthorityRank {
        kind_rank: provenance_kind_rank(prov.kind),
        confidence_bps: prov.confidence.bps(),
    }
}

const fn beats_authority(existing: &Provenance, incoming: &Provenance) -> bool {
    let e = authority_rank(existing);
    let i = authority_rank(incoming);
    i.kind_rank > e.kind_rank || (i.kind_rank == e.kind_rank && i.confidence_bps > e.confidence_bps)
}

fn migrated_provenance(
    src: &Provenance,
    eff_conf: Confidence,
    rev_seq: u64,
) -> Result<Provenance, LoaderError> {
    let note = if src.source_note.starts_with(MIGRATED_PREFIX) {
        src.source_note.clone()
    } else {
        format!("{MIGRATED_PREFIX}{}", src.source_note)
    };
    Ok(Provenance::new(src.kind, eff_conf, rev_seq, note)?)
}

fn can_overwrite_name(
    existing_name: &str,
    existing_prov: &Provenance,
    incoming_prov: &Provenance,
    force: bool,
) -> bool {
    if force {
        return true;
    }
    if is_placeholder_name(existing_name) && existing_prov.kind != ProvenanceKind::User {
        return true;
    }
    beats_authority(existing_prov, incoming_prov)
}

fn named_type_key(def: &TypeDef) -> Option<String> {
    match def {
        TypeDef::Struct { name, .. } if !name.is_empty() => Some(format!("s:{name}")),
        TypeDef::Union { name, .. } if !name.is_empty() => Some(format!("u:{name}")),
        TypeDef::Enum { name, .. } if !name.is_empty() => Some(format!("e:{name}")),
        TypeDef::Typedef { name, .. } if !name.is_empty() => Some(format!("t:{name}")),
        _ => None,
    }
}

struct TypeCopier<'a> {
    src: &'a TypeStore,
    remap: FastMap<TypeId, TypeId>,
    cyclic_ids: FastSet<TypeId>,
    src_digests: FastMap<TypeId, [u8; 32]>,
    dst_by_digest: FastMap<[u8; 32], TypeId>,
    dst_named_agg: FastMap<String, TypeId>,
    dst_opaque: FastMap<String, TypeId>,
}

impl<'a> TypeCopier<'a> {
    fn new(src: &'a TypeStore, dst_initial: &TypeStore) -> Self {
        let mut cyclic_ids = new_fast_set();
        for (id, def) in src.iter() {
            if matches!(def, TypeDef::Struct { .. } | TypeDef::Union { .. })
                && reaches_self(src, id)
            {
                let _ins = cyclic_ids.insert(id);
            }
        }
        let src_digests = canonical_type_digests(src);
        let dst_digests = canonical_type_digests(dst_initial);
        let mut dst_by_digest = new_fast_map();
        let mut dst_named_agg = new_fast_map();
        let mut dst_opaque = new_fast_map();
        for (id, def) in dst_initial.iter() {
            if let TypeDef::Opaque { name } = def {
                if !name.is_empty() {
                    let _prev = dst_opaque.entry(name.clone()).or_insert(id);
                }
                continue;
            }
            if let Some(&digest) = dst_digests.get(&id) {
                let _prev = dst_by_digest.entry(digest).or_insert(id);
            }
            if matches!(def, TypeDef::Struct { .. } | TypeDef::Union { .. })
                && let Some(key) = named_type_key(def)
            {
                let _prev = dst_named_agg.entry(key).or_insert(id);
            }
        }
        Self {
            src,
            remap: new_fast_map(),
            cyclic_ids,
            src_digests,
            dst_by_digest,
            dst_named_agg,
            dst_opaque,
        }
    }

    fn copy_type(&mut self, tx: &mut ProgramTx<'_>, old_id: TypeId) -> Result<TypeId, LoaderError> {
        if let Some(&mapped) = self.remap.get(&old_id) {
            return Ok(mapped);
        }
        let Some(def) = self.src.get(old_id) else {
            return Err(LoaderError::InvalidConfig {
                reason: format!("dangling source type {old_id} during migration"),
            });
        };
        if let Some(digest) = self.src_digests.get(&old_id)
            && !matches!(def, TypeDef::Opaque { .. })
            && let Some(&existing) = self.dst_by_digest.get(digest)
        {
            let _prev = self.remap.insert(old_id, existing);
            return Ok(existing);
        }
        if matches!(def, TypeDef::Struct { .. } | TypeDef::Union { .. })
            && let Some(key) = named_type_key(def)
            && let Some(&existing) = self.dst_named_agg.get(&key)
        {
            let _prev = self.remap.insert(old_id, existing);
            return Ok(existing);
        }
        let new_id = match def {
            TypeDef::Void => tx.intern_type(TypeDef::Void)?,
            TypeDef::Bool => tx.intern_type(TypeDef::Bool)?,
            TypeDef::Int { bits, signed } => tx.intern_type(TypeDef::Int {
                bits: *bits,
                signed: *signed,
            })?,
            TypeDef::Float { bits } => tx.intern_type(TypeDef::Float { bits: *bits })?,
            TypeDef::Enum {
                name,
                repr_bits,
                signed,
                variants,
            } => tx.intern_type(TypeDef::Enum {
                name: name.clone(),
                repr_bits: *repr_bits,
                signed: *signed,
                variants: variants.clone(),
            })?,
            TypeDef::Opaque { name } => {
                if !name.is_empty()
                    && let Some(&existing) = self
                        .dst_opaque
                        .get(name)
                        .or_else(|| self.dst_named_agg.get(&format!("s:{name}")))
                        .or_else(|| self.dst_named_agg.get(&format!("u:{name}")))
                {
                    existing
                } else {
                    let id = tx.declare_struct(name.clone());
                    if !name.is_empty() {
                        let _prev = self.dst_opaque.insert(name.clone(), id);
                    }
                    id
                }
            }
            TypeDef::Pointer { pointee, size } => {
                let p = self.copy_type(tx, *pointee)?;
                tx.intern_type(TypeDef::Pointer {
                    pointee: p,
                    size: *size,
                })?
            }
            TypeDef::Array { elem, len } => {
                let e = self.copy_type(tx, *elem)?;
                tx.intern_type(TypeDef::Array { elem: e, len: *len })?
            }
            TypeDef::Typedef { name, target } => {
                let t = self.copy_type(tx, *target)?;
                tx.intern_type(TypeDef::Typedef {
                    name: name.clone(),
                    target: t,
                })?
            }
            TypeDef::FuncProto {
                ret,
                params,
                variadic,
                calling_conv,
            } => {
                let r = self.copy_type(tx, *ret)?;
                let mut new_params = Vec::with_capacity(params.len());
                for p in params {
                    new_params.push(ParamDef {
                        name: p.name.clone(),
                        ty: self.copy_type(tx, p.ty)?,
                    });
                }
                tx.intern_type(TypeDef::FuncProto {
                    ret: r,
                    params: new_params,
                    variadic: *variadic,
                    calling_conv: calling_conv.clone(),
                })?
            }
            TypeDef::Struct {
                name,
                fields,
                size,
                align,
                is_packed,
            } => {
                if self.cyclic_ids.contains(&old_id) {
                    let slot = tx.declare_struct(name.clone());
                    let _prev = self.remap.insert(old_id, slot);
                    let mut new_fields = Vec::with_capacity(fields.len());
                    for f in fields {
                        new_fields.push(FieldDef {
                            name: f.name.clone(),
                            offset: f.offset,
                            ty: self.copy_type(tx, f.ty)?,
                        });
                    }
                    tx.define_struct(slot, new_fields, *size, *align, *is_packed)?;
                    slot
                } else {
                    let mut new_fields = Vec::with_capacity(fields.len());
                    for f in fields {
                        new_fields.push(FieldDef {
                            name: f.name.clone(),
                            offset: f.offset,
                            ty: self.copy_type(tx, f.ty)?,
                        });
                    }
                    tx.intern_type(TypeDef::Struct {
                        name: name.clone(),
                        fields: new_fields,
                        size: *size,
                        align: *align,
                        is_packed: *is_packed,
                    })?
                }
            }
            TypeDef::Union {
                name,
                fields,
                size,
                align,
            } => {
                if self.cyclic_ids.contains(&old_id) {
                    let slot = tx.declare_union(name.clone());
                    let _prev = self.remap.insert(old_id, slot);
                    let mut new_fields = Vec::with_capacity(fields.len());
                    for f in fields {
                        new_fields.push(FieldDef {
                            name: f.name.clone(),
                            offset: f.offset,
                            ty: self.copy_type(tx, f.ty)?,
                        });
                    }
                    tx.define_union(slot, new_fields, *size, *align)?;
                    slot
                } else {
                    let mut new_fields = Vec::with_capacity(fields.len());
                    for f in fields {
                        new_fields.push(FieldDef {
                            name: f.name.clone(),
                            offset: f.offset,
                            ty: self.copy_type(tx, f.ty)?,
                        });
                    }
                    tx.intern_type(TypeDef::Union {
                        name: name.clone(),
                        fields: new_fields,
                        size: *size,
                        align: *align,
                    })?
                }
            }
        };
        let _slot = self.remap.entry(old_id).or_insert(new_id);
        Ok(new_id)
    }
}

fn reaches_self(store: &TypeStore, target: TypeId) -> bool {
    let Some(root_def) = store.get(target) else {
        return false;
    };
    let mut stack = TypeStore::referenced_ids(root_def);
    let mut visited = new_fast_set();
    while let Some(cur) = stack.pop() {
        if cur == target {
            return true;
        }
        if !visited.insert(cur) {
            continue;
        }
        if let Some(def) = store.get(cur) {
            stack.extend(TypeStore::referenced_ids(def));
        }
    }
    false
}

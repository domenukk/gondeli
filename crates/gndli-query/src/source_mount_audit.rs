//! Fail-closed [`LayoutDriftChecker`], [`SourceToBinaryAligner`], and scoped `G30`
//! UB-elision / dead-zeroize / non-constant-time auditor.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    Address, BlockId, FastMap, FastSet, FieldDef, ProgramView, SourceRole, TypeDef, TypeId,
    TypeStore, new_fast_map, new_fast_set,
};
use gndli_ir::{
    CallTarget, DomTree, EffectId, EffectOp, ExprId, MidFunc, PureExpr, SlotId, Terminator,
    ValueId, ValueOrigin,
};
use serde::{Deserialize, Serialize};

use crate::cwe::{Finding, FindingFidelity, Severity, make_finding_id};
use crate::facts::normalize_callee_name;
use crate::source_mount::SourceMountRegistry;
use crate::source_mount_spans::{SourceSpan, SourceSpanIndex, parse_struct_field_selector};

/// Source-side field offset expectation compared against [`TypeStore`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SourceFieldLayout {
    /// Field name.
    pub name: String,
    /// Expected byte offset from the start of the enclosing struct/union.
    pub offset: u64,
    /// Optional expected field byte size.
    pub size: Option<u64>,
}

/// Source-side struct layout expectation compared against [`TypeStore`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceStructLayout {
    /// Struct or typedef name.
    pub name: String,
    /// Expected fields and offsets.
    pub fields: Vec<SourceFieldLayout>,
    /// Optional total struct byte size.
    pub size: Option<u64>,
    /// `true` when source layout was not compiled against the target binary (forces `Inconclusive`).
    pub unverified_source: bool,
}

/// Per-field comparison verdict produced by [`LayoutDriftChecker`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum LayoutDrift {
    /// Source offset matches the binary [`FieldDef`] offset exactly.
    VerifiedExact,
    /// Source and binary field offsets diverge.
    Drifted {
        /// Field name.
        field: String,
        /// Offset reported by source.
        source_off: u64,
        /// Offset recorded in [`TypeStore`].
        binary_off: u64,
    },
    /// Struct or field could not be found in [`TypeStore`].
    Missing,
}

/// Fail-closed alignment status for [`SourceToBinaryAligner`] and [`LayoutDriftChecker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AlignmentStatus {
    /// Verified exact match against compiled binary metadata.
    VerifiedExact,
    /// Concrete offset divergence detected against binary metadata.
    Drifted,
    /// Source was unverified, uncompiled, or missing from binary metadata (fail-closed).
    Inconclusive,
}

/// Named per-field verdict pairing a field name with its [`LayoutDrift`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldDriftReport {
    /// Enclosing struct/typedef name.
    pub struct_name: String,
    /// Field name.
    pub field: String,
    /// Drift classification.
    pub drift: LayoutDrift,
}

/// Aggregate result of checking one [`SourceStructLayout`] against [`TypeStore`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayoutCheckReport {
    /// Fail-closed overall alignment status.
    pub status: AlignmentStatus,
    /// Ordered per-field [`LayoutDrift`] outcomes.
    pub drifts: Vec<LayoutDrift>,
    /// Named per-field reports.
    pub field_reports: Vec<FieldDriftReport>,
}

/// Checks source-side struct/field offsets against [`TypeStore`], failing closed when unverified.
#[derive(Clone, Copy, Debug, Default)]
pub struct LayoutDriftChecker;

impl LayoutDriftChecker {
    /// Compare a single `(struct_name, field_name, source_off)` triple against `types`.
    #[must_use]
    pub fn check_field(
        struct_name: &str,
        field_name: &str,
        source_off: u64,
        types: &TypeStore,
    ) -> LayoutDrift {
        let Some((_, fields, _)) = find_aggregate(struct_name, types) else {
            return LayoutDrift::Missing;
        };
        let Some(bin_field) = fields.iter().find(|f| f.name == field_name) else {
            return LayoutDrift::Missing;
        };
        if bin_field.offset == source_off {
            LayoutDrift::VerifiedExact
        } else {
            LayoutDrift::Drifted {
                field: field_name.to_string(),
                source_off,
                binary_off: bin_field.offset,
            }
        }
    }

    /// Compare every field offset, optional field byte size, and optional total struct size of
    /// `source` against `types`. Size mismatches emit [`LayoutDrift::Drifted`] with `field` set
    /// to `"<field>.<sizeof>"` (for a field) or `"<sizeof>"` (for the enclosing aggregate).
    #[must_use]
    pub fn check_struct(source: &SourceStructLayout, types: &TypeStore) -> LayoutCheckReport {
        let aggregate = find_aggregate(&source.name, types);
        let mut drifts = Vec::with_capacity(source.fields.len().max(1));
        let mut field_reports = Vec::with_capacity(source.fields.len());
        let Some((_, fields, bin_total_size)) = aggregate else {
            for f in &source.fields {
                drifts.push(LayoutDrift::Missing);
                field_reports.push(FieldDriftReport {
                    struct_name: source.name.clone(),
                    field: f.name.clone(),
                    drift: LayoutDrift::Missing,
                });
            }
            if drifts.is_empty() {
                drifts.push(LayoutDrift::Missing);
            }
            return LayoutCheckReport {
                status: AlignmentStatus::Inconclusive,
                drifts,
                field_reports,
            };
        };

        let mut any_drifted = false;
        let mut any_missing = false;
        for f in &source.fields {
            let drift = match fields.iter().find(|bf| bf.name == f.name) {
                Some(bf) if bf.offset != f.offset => {
                    any_drifted = true;
                    LayoutDrift::Drifted {
                        field: f.name.clone(),
                        source_off: f.offset,
                        binary_off: bf.offset,
                    }
                }
                Some(bf) => match f.size {
                    Some(expected_sz) => match types.size_of(bf.ty) {
                        Ok(Some(bin_sz)) if bin_sz != expected_sz => {
                            any_drifted = true;
                            LayoutDrift::Drifted {
                                field: format!("{}.<sizeof>", f.name),
                                source_off: expected_sz,
                                binary_off: bin_sz,
                            }
                        }
                        Ok(Some(_)) => LayoutDrift::VerifiedExact,
                        // HYGIENE: incomplete or invalid field type fails closed as Missing
                        Ok(None) | Err(_) => {
                            any_missing = true;
                            LayoutDrift::Missing
                        }
                    },
                    None => LayoutDrift::VerifiedExact,
                },
                None => {
                    any_missing = true;
                    LayoutDrift::Missing
                }
            };
            field_reports.push(FieldDriftReport {
                struct_name: source.name.clone(),
                field: f.name.clone(),
                drift: drift.clone(),
            });
            drifts.push(drift);
        }

        if let Some(expected_total) = source.size
            && expected_total != bin_total_size
        {
            any_drifted = true;
            let drift = LayoutDrift::Drifted {
                field: "<sizeof>".to_string(),
                source_off: expected_total,
                binary_off: bin_total_size,
            };
            field_reports.push(FieldDriftReport {
                struct_name: source.name.clone(),
                field: "<sizeof>".to_string(),
                drift: drift.clone(),
            });
            drifts.push(drift);
        }

        let status = if source.unverified_source {
            AlignmentStatus::Inconclusive
        } else if any_drifted {
            AlignmentStatus::Drifted
        } else if any_missing || source.fields.is_empty() {
            AlignmentStatus::Inconclusive
        } else {
            AlignmentStatus::VerifiedExact
        };
        LayoutCheckReport {
            status,
            drifts,
            field_reports,
        }
    }

    /// Resolve an `@Struct.field` selector against `types`.
    #[must_use]
    pub fn lookup_struct_field(selector: &str, types: &TypeStore) -> Option<(TypeId, FieldDef)> {
        let (st_name, field_name) = parse_struct_field_selector(selector)?;
        let (tid, fields, _) = find_aggregate(st_name, types)?;
        fields
            .iter()
            .find(|f| f.name == field_name)
            .cloned()
            .map(|fd| (tid, fd))
    }
}

fn find_aggregate<'a>(name: &str, types: &'a TypeStore) -> Option<(TypeId, &'a [FieldDef], u64)> {
    for (tid, def) in types.iter() {
        match def {
            TypeDef::Struct {
                name: n,
                fields,
                size,
                ..
            }
            | TypeDef::Union {
                name: n,
                fields,
                size,
                ..
            } if n == name => return Some((tid, fields.as_slice(), *size)),
            TypeDef::Typedef { name: n, target } if n == name => {
                if let Ok(resolved) = types.resolve_typedefs(*target)
                    && let Some(
                        TypeDef::Struct { fields, size, .. } | TypeDef::Union { fields, size, .. },
                    ) = types.get(resolved)
                {
                    return Some((resolved, fields.as_slice(), *size));
                }
            }
            _ => {}
        }
    }
    None
}

/// Fail-closed alignment result linking a source location to a binary function entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlignmentOutcome {
    /// Fail-closed alignment status (`Inconclusive` whenever unverified or unmatched).
    pub status: AlignmentStatus,
    /// Matched guest address when verified.
    pub matched_pc: Option<Address>,
    /// Human-readable reason explaining the decision.
    pub reason: String,
}

/// Fail-closed aligner matching source locations against a [`SourceSpanIndex`].
#[derive(Clone, Copy, Debug, Default)]
pub struct SourceToBinaryAligner;

impl SourceToBinaryAligner {
    /// Verify whether `(source_file, source_line)` aligns to `entry_addr` in `span_index`.
    #[must_use]
    pub fn align_function(
        entry_addr: Address,
        source_file: &str,
        source_line: u32,
        unverified_source: bool,
        span_index: &SourceSpanIndex,
        excluded_roles: &BTreeSet<SourceRole>,
    ) -> AlignmentOutcome {
        if unverified_source {
            return AlignmentOutcome {
                status: AlignmentStatus::Inconclusive,
                matched_pc: None,
                reason: "source mapping is marked unverified_source".to_string(),
            };
        }
        let pcs = span_index.pcs_for_file_line_filtered(source_file, source_line, excluded_roles);
        if pcs.contains(&entry_addr) {
            let has_verified_span = span_index
                .spans_for_pc_filtered(entry_addr, excluded_roles)
                .iter()
                .any(|c| {
                    c.frames.iter().any(|s| {
                        s.file == source_file && s.line == source_line && !s.unverified_source
                    })
                });
            if has_verified_span {
                return AlignmentOutcome {
                    status: AlignmentStatus::VerifiedExact,
                    matched_pc: Some(entry_addr),
                    reason: format!("verified exact match at {entry_addr}"),
                };
            }
        }
        AlignmentOutcome {
            status: AlignmentStatus::Inconclusive,
            matched_pc: None,
            reason: format!(
                "no verified compiled span links `{source_file}:{source_line}` to {entry_addr}"
            ),
        }
    }
}

/// Scoped source-vs-binary audit check category (`G30`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SourceAuditKind {
    /// Source null/bounds check appears elided from the binary before a dereference or call.
    UbElision,
    /// Source `memset`/`zeroize` appears dead-store-eliminated before return or `free`.
    DeadZeroize,
    /// Secret-tagged parameter influences a branch condition or memory access address.
    NonConstantTime,
    /// Compiler optimization / miscompilation divergence (e.g. elided `volatile` or barrier).
    Miscompile,
    /// Build manifest digest mismatch or unmapped binary symbol outside mounted source.
    SupplyChain,
}

/// Source-side check or zeroize annotation aligned to a binary site for [`audit_source_vs_binary`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceCheckHint {
    /// Corresponding binary instruction address.
    pub pc: Address,
    /// Originating source span (carries `role` and `unverified_source`).
    pub span: SourceSpan,
    /// Source line text (for evidence and optional keyword classification).
    pub source_line: String,
    /// Audit check category.
    pub kind: SourceAuditKind,
}

/// Inputs consumed by [`audit_source_vs_binary`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceAuditInput {
    /// Source-side null/bounds check or zeroize hints.
    pub checks: Vec<SourceCheckHint>,
    /// Secret-tagged `(0-based param_index, span)` annotations for constant-time auditing.
    pub secret_params: Vec<(usize, SourceSpan)>,
    /// Optional direct call target address -> symbol name map (for recognizing `memset`/`free`).
    pub callee_names: BTreeMap<Address, String>,
}

/// Collect direct call target names from a [`ProgramView`] for [`SourceAuditInput::callee_names`].
#[must_use]
pub fn callee_names_from_view(view: &ProgramView) -> BTreeMap<Address, String> {
    let mut map = BTreeMap::new();
    for f in view.functions() {
        if !f.name.is_empty() {
            let _prev = map.insert(f.entry, f.name.clone());
        }
    }
    for sym in view.symbols() {
        if !sym.name.is_empty() {
            map.entry(sym.addr).or_insert_with(|| sym.name.clone());
        }
    }
    map
}

/// Classify a raw source line into a candidate [`SourceAuditKind`], if recognized.
#[must_use]
pub fn classify_source_line(line: &str) -> Option<SourceAuditKind> {
    if line.contains("memset")
        || line.contains("bzero")
        || line.contains("zeroize")
        || line.contains("memzero")
        || line.contains("RtlSecureZeroMemory")
        || line.contains("OPENSSL_cleanse")
    {
        return Some(SourceAuditKind::DeadZeroize);
    }
    if line.contains("NULL")
        || line.contains("nullptr")
        || line.contains("== 0")
        || line.contains("!= 0")
        || (line.contains("if")
            && (line.contains('<') || line.contains('>') || line.contains("==")))
    {
        return Some(SourceAuditKind::UbElision);
    }
    None
}

/// Run the scoped `G30` source-vs-binary auditor (`UbElision`, `DeadZeroize`, `NonConstantTime`).
///
/// Returns an empty vector when `registry.scope()` does not include source (`Binary` default).
/// Any hint or secret annotation whose [`SourceRole`] is excluded by `registry` is skipped.
/// Findings are tagged [`FindingFidelity::F0`] when `unverified_source` is `true`, else `F1`.
#[must_use]
pub fn audit_source_vs_binary(
    mid: &MidFunc,
    input: &SourceAuditInput,
    registry: &SourceMountRegistry,
) -> Vec<Finding> {
    if !registry.scope().includes_source() {
        return Vec::new();
    }
    let dom = DomTree::compute(mid);
    let mut dedup: FastMap<(String, Address, Address), Finding> = new_fast_map();

    for hint in &input.checks {
        if registry.is_role_excluded(hint.span.role) {
            continue;
        }
        let fidelity = fidelity_for_span(&hint.span);
        match hint.kind {
            SourceAuditKind::UbElision => {
                check_ub_elision(mid, &dom, hint, fidelity, &mut dedup);
            }
            SourceAuditKind::DeadZeroize => {
                check_dead_zeroize(mid, &input.callee_names, hint, fidelity, &mut dedup);
            }
            SourceAuditKind::NonConstantTime
            | SourceAuditKind::Miscompile
            | SourceAuditKind::SupplyChain => {}
        }
    }

    check_non_constant_time(mid, input, registry, &mut dedup);

    let mut out: Vec<Finding> = dedup.into_values().collect();
    out.sort_by(|a, b| {
        b.severity
            .cmp(&a.severity)
            .then_with(|| a.rule_id.cmp(&b.rule_id))
            .then_with(|| a.func_addr.cmp(&b.func_addr))
            .then_with(|| a.site_addr.cmp(&b.site_addr))
    });
    out
}

const fn fidelity_for_span(span: &SourceSpan) -> FindingFidelity {
    if span.unverified_source {
        FindingFidelity::F0
    } else {
        FindingFidelity::F1
    }
}

fn find_block_for_pc(mid: &MidFunc, pc: Address) -> Option<BlockId> {
    for (&bb_id, block) in &mid.blocks {
        for &eid in &block.effects {
            if mid.origin_addrs.get(eid.index()).copied().flatten() == Some(pc) {
                return Some(bb_id);
            }
        }
        if block.origin_range.space == pc.space
            && pc.offset >= block.origin_range.start
            && pc.offset < block.origin_range.end
        {
            return Some(bb_id);
        }
    }
    None
}

fn check_ub_elision(
    mid: &MidFunc,
    dom: &DomTree,
    hint: &SourceCheckHint,
    fidelity: FindingFidelity,
    dedup: &mut FastMap<(String, Address, Address), Finding>,
) {
    let Some(site_bb) = find_block_for_pc(mid, hint.pc) else {
        return;
    };
    let Some(block) = mid.blocks.get(&site_bb) else {
        return;
    };
    let has_deref_or_call = block.effects.iter().any(|eid| {
        matches!(
            mid.effects.get(eid.index()),
            Some(
                EffectOp::Load { .. }
                    | EffectOp::Store { .. }
                    | EffectOp::LoadSlot { .. }
                    | EffectOp::StoreSlot { .. }
                    | EffectOp::Call { .. }
            )
        )
    });
    if !has_deref_or_call {
        return;
    }
    let mut cur = site_bb;
    while let Some(&parent) = dom.idom.get(&cur) {
        if parent == cur {
            break;
        }
        if let Some(pblock) = mid.blocks.get(&parent)
            && matches!(
                pblock.term,
                Terminator::Branch { .. } | Terminator::Switch { .. }
            )
        {
            let succs = pblock.term.successors();
            let guards_site = succs.len() >= 2
                && succs.iter().any(|&s| {
                    dom.dominates(s, site_bb)
                        && dom.preds.get(&s).is_some_and(|ps| {
                            let mut non_back = ps.iter().filter(|&&p| !dom.dominates(s, p));
                            non_back.next() == Some(&parent) && non_back.next().is_none()
                        })
                });
            if guards_site {
                return;
            }
        }
        cur = parent;
    }
    insert_audit_finding(
        dedup,
        AuditFindingSpec {
            rule_id: "G30/UbElision",
            cwe: "CWE-733",
            title: "Potential UB-Elided Guard Check",
            severity: Severity::High,
            fidelity,
            func_addr: mid.entry_addr,
            site_addr: hint.pc,
            message: format!(
                "source guard at {}:{} has no dominating conditional branch before deref/call at {}",
                hint.span.file, hint.span.line, hint.pc
            ),
            evidence: vec![
                format!("source:{}:{}", hint.span.file, hint.span.line),
                format!("line:{}", hint.source_line.trim()),
            ],
        },
    );
}

fn check_dead_zeroize(
    mid: &MidFunc,
    callee_names: &BTreeMap<Address, String>,
    hint: &SourceCheckHint,
    fidelity: FindingFidelity,
    dedup: &mut FastMap<(String, Address, Address), Finding>,
) {
    let blocks_to_check: Vec<BlockId> = if let Some(bb) = find_block_for_pc(mid, hint.pc) {
        vec![bb]
    } else {
        let rets: Vec<BlockId> = mid
            .blocks
            .iter()
            .filter(|(_, b)| matches!(b.term, Terminator::Return(_)))
            .map(|(&id, _)| id)
            .collect();
        if rets.is_empty() {
            mid.blocks.keys().copied().collect()
        } else {
            rets
        }
    };

    for bb in blocks_to_check {
        if let Some(block) = mid.blocks.get(&bb)
            && block_has_surviving_zeroize(mid, callee_names, &block.effects)
        {
            return;
        }
    }

    insert_audit_finding(
        dedup,
        AuditFindingSpec {
            rule_id: "G30/DeadZeroize",
            cwe: "CWE-14",
            title: "Potential Dead-Store-Eliminated Buffer Zeroization",
            severity: Severity::Medium,
            fidelity,
            func_addr: mid.entry_addr,
            site_addr: hint.pc,
            message: format!(
                "source zeroize at {}:{} has no surviving zero-store or zeroize call near {}",
                hint.span.file, hint.span.line, hint.pc
            ),
            evidence: vec![
                format!("source:{}:{}", hint.span.file, hint.span.line),
                format!("line:{}", hint.source_line.trim()),
            ],
        },
    );
}

fn block_has_surviving_zeroize(
    mid: &MidFunc,
    callee_names: &BTreeMap<Address, String>,
    effects: &[EffectId],
) -> bool {
    for &eid in effects {
        match mid.effects.get(eid.index()) {
            Some(EffectOp::Store { val, .. } | EffectOp::StoreSlot { val, .. })
                if expr_is_zero(mid, *val, 0) =>
            {
                return true;
            }
            Some(EffectOp::Call { target, args, .. }) => {
                if let CallTarget::Direct(addr) = target
                    && let Some(raw) = callee_names.get(addr)
                {
                    let lower = normalize_callee_name(raw).to_ascii_lowercase();
                    if is_explicit_zeroize_name(&lower)
                        || ((lower == "memset" || lower == "memset_chk")
                            && args.get(1).is_some_and(|&a| expr_is_zero(mid, a, 0)))
                    {
                        return true;
                    }
                }
            }
            _ => {}
        }
    }
    false
}

fn is_explicit_zeroize_name(lower: &str) -> bool {
    matches!(
        lower,
        "bzero"
            | "explicit_bzero"
            | "explicit_memset"
            | "memset_s"
            | "memzero"
            | "memzero_explicit"
            | "zeroize"
            | "secure_zero_memory"
            | "rtlsecurezeromemory"
            | "openssl_cleanse"
            | "sodium_memzero"
    )
}

fn expr_is_zero(mid: &MidFunc, id: ExprId, depth: usize) -> bool {
    if depth > 8 {
        return false;
    }
    match mid.exprs.get(id.index()) {
        Some(PureExpr::Const { value: 0, .. }) => true,
        Some(PureExpr::Cast { src, .. } | PureExpr::Extract { src, .. }) => {
            expr_is_zero(mid, *src, depth + 1)
        }
        _ => false,
    }
}

fn check_non_constant_time(
    mid: &MidFunc,
    input: &SourceAuditInput,
    registry: &SourceMountRegistry,
    dedup: &mut FastMap<(String, Address, Address), Finding>,
) {
    let mut tainted_vals: FastMap<ValueId, &SourceSpan> = new_fast_map();
    let mut tainted_slots: FastMap<SlotId, &SourceSpan> = new_fast_map();
    for (param_idx, span) in &input.secret_params {
        if registry.is_role_excluded(span.role) {
            continue;
        }
        if let Some(&vid) = mid.params.get(*param_idx) {
            tainted_vals.entry(vid).or_insert(span);
        }
        for (idx, info) in mid.values.iter().enumerate() {
            if info.origin == ValueOrigin::Param(*param_idx) {
                tainted_vals.entry(ValueId(idx as u32)).or_insert(span);
            }
        }
    }
    if tainted_vals.is_empty() {
        return;
    }

    for _iter in 0..64 {
        let mut changed = false;
        for block in mid.blocks.values() {
            for phi in &block.phis {
                if !tainted_vals.contains_key(&phi.dst)
                    && let Some(&span) = phi.incoming.iter().find_map(|(_, v)| tainted_vals.get(v))
                {
                    let _prev = tainted_vals.insert(phi.dst, span);
                    changed = true;
                }
            }
            for &eid in &block.effects {
                match mid.effects.get(eid.index()) {
                    Some(EffectOp::Assign { dst, expr }) if !tainted_vals.contains_key(dst) => {
                        if let Some(span) = expr_taint_span(mid, *expr, &tainted_vals) {
                            let _prev = tainted_vals.insert(*dst, span);
                            changed = true;
                        }
                    }
                    Some(EffectOp::StoreSlot { slot, val, .. })
                        if !tainted_slots.contains_key(slot) =>
                    {
                        if let Some(span) = expr_taint_span(mid, *val, &tainted_vals) {
                            let _prev = tainted_slots.insert(*slot, span);
                            changed = true;
                        }
                    }
                    Some(EffectOp::LoadSlot { dst, slot, .. })
                        if !tainted_vals.contains_key(dst) =>
                    {
                        if let Some(&span) = tainted_slots.get(slot) {
                            let _prev = tainted_vals.insert(*dst, span);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }

    for block in mid.blocks.values() {
        for &eid in &block.effects {
            let site = mid
                .origin_addrs
                .get(eid.index())
                .copied()
                .flatten()
                .unwrap_or_else(|| block.origin_range.start_addr());
            if let Some(EffectOp::Load { addr, .. } | EffectOp::Store { addr, .. }) =
                mid.effects.get(eid.index())
                && let Some(span) = expr_taint_span(mid, *addr, &tainted_vals)
            {
                record_ct_finding(dedup, mid.entry_addr, site, span, "memory_address");
            }
        }
        if let Terminator::Branch { cond, .. } | Terminator::Switch { val: cond, .. } = &block.term
            && let Some(span) = expr_taint_span(mid, *cond, &tainted_vals)
        {
            let site = block.origin_range.start_addr();
            record_ct_finding(dedup, mid.entry_addr, site, span, "branch_condition");
        }
    }
}

fn record_ct_finding(
    dedup: &mut FastMap<(String, Address, Address), Finding>,
    func_addr: Address,
    site_addr: Address,
    span: &SourceSpan,
    sink: &str,
) {
    let sink_label = if sink == "memory_address" {
        "memory access address"
    } else {
        "branch condition"
    };
    insert_audit_finding(
        dedup,
        AuditFindingSpec {
            rule_id: "G30/NonConstantTime",
            cwe: "CWE-208",
            title: "Secret-Dependent Memory Access or Branch",
            severity: Severity::High,
            fidelity: fidelity_for_span(span),
            func_addr,
            site_addr,
            message: format!("secret parameter flows into {sink_label} at {site_addr}"),
            evidence: vec![
                format!("secret:{}:{}", span.file, span.line),
                format!("sink:{sink}"),
            ],
        },
    );
}

fn expr_taint_span<'a>(
    mid: &MidFunc,
    root: ExprId,
    tainted: &FastMap<ValueId, &'a SourceSpan>,
) -> Option<&'a SourceSpan> {
    let mut stack = vec![root];
    let mut seen: FastSet<ExprId> = new_fast_set();
    let mut found: Option<(ValueId, &'a SourceSpan)> = None;
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(expr) = mid.exprs.get(id.index()) else {
            continue;
        };
        if let PureExpr::Value(v) = expr
            && let Some(&span) = tainted.get(v)
            && found.is_none_or(|(fv, _)| *v < fv)
        {
            found = Some((*v, span));
        }
        expr.for_each_child(|c| stack.push(c));
    }
    found.map(|(_, s)| s)
}

struct AuditFindingSpec<'a> {
    rule_id: &'a str,
    cwe: &'a str,
    title: &'a str,
    severity: Severity,
    fidelity: FindingFidelity,
    func_addr: Address,
    site_addr: Address,
    message: String,
    evidence: Vec<String>,
}

fn insert_audit_finding(
    dedup: &mut FastMap<(String, Address, Address), Finding>,
    spec: AuditFindingSpec<'_>,
) {
    let key = (spec.rule_id.to_string(), spec.func_addr, spec.site_addr);
    if dedup.contains_key(&key) {
        return;
    }
    let id = make_finding_id(spec.rule_id, spec.func_addr, spec.site_addr);
    let _prev = dedup.insert(
        key,
        Finding {
            id,
            rule_id: spec.rule_id.to_string(),
            cwe: Some(spec.cwe.to_string()),
            title: spec.title.to_string(),
            severity: spec.severity,
            fidelity: spec.fidelity,
            func_addr: spec.func_addr,
            site_addr: spec.site_addr,
            message: spec.message,
            evidence: spec.evidence,
        },
    );
}

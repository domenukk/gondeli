//! Transactional `ProgramDb` mutation types, atomic `batch_mutate`, `void *` validation,
//! and verified patched-binary export.

mod export;
mod stage;

use std::collections::BTreeSet;
use std::sync::Arc;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, Confidence, FuncId, Perms, ProgramView, Provenance,
    ProvenanceKind, SymbolKind,
};
use gndli_decomp::classify_exemption;
use gndli_ir::MidFunc;
use serde::{Deserialize, Serialize};

pub use export::PatchedBinaryExportDto;
pub(crate) use stage::resolve_func_in_view;

use crate::codec::{decode_hex, parse_qualified_address};
use crate::error::AgentError;
use crate::session::ProjectSession;
use crate::types_parse::{ParamSpec, TypeSpec};
use crate::void_check::{
    check_global_void_ptr_deref, check_param_void_ptr_deref, check_slot_void_ptr_deref,
};
use stage::{PendingVoidCheck, VoidCheckKind, stage_op};

/// Maximum formal parameters permitted in `set_prototype` / `set_type(param_index)`.
pub const MAX_FUNC_PARAMS: usize = 64;

/// Maximum stack-slot index permitted in `set_type(slot_index)`.
pub const MAX_FUNC_SLOTS: usize = 4_096;

/// Maximum byte length permitted in a single `PatchBytes` or `NopRange` mutation (`1 MiB`).
pub const MAX_PATCH_MUTATION_BYTES: usize = 1024 * 1024;

/// Single transactional mutation applied via [`ProjectSession::apply_mutation`] or
/// [`ProjectSession::batch_mutate`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum MutationOp {
    /// Create or update a symbol at `addr` (and rename any matching function entry if `kind == Function`).
    SetSymbol {
        /// Target address string (hex or decimal, optional `s<id>:` prefix).
        addr: String,
        /// New non-empty symbol name.
        name: String,
        /// Optional symbol kind (`function`, `data`, `import`, `export`, `label`, `unknown`).
        #[serde(default)]
        kind: Option<String>,
        /// Optional byte size.
        #[serde(default)]
        size: Option<u64>,
    },
    /// Attach or replace a comment/annotation at `addr`.
    SetComment {
        /// Target address string.
        addr: String,
        /// Comment text.
        text: String,
        /// Annotation key (defaults to `"comment"`).
        #[serde(default)]
        key: Option<String>,
    },
    /// Define a type or attach a type to a symbol, function parameter, or stack slot.
    SetType {
        /// Type specification (C-like string or structured JSON object).
        #[serde(rename = "type")]
        ty: TypeSpec,
        /// Optional target function selector (name or hex address).
        #[serde(default)]
        func: Option<String>,
        /// Optional target address (symbol or function entry).
        #[serde(default)]
        addr: Option<String>,
        /// Optional target symbol name.
        #[serde(default)]
        symbol: Option<String>,
        /// Optional 0-based parameter index on `func` (validated against `void *` deref).
        #[serde(default)]
        param_index: Option<usize>,
        /// Optional 0-based `MidFunc` slot index on `func` (validated against `void *` deref).
        #[serde(default)]
        slot_index: Option<usize>,
    },
    /// Set a function's full `FuncProto` signature (validated against `void *` deref).
    SetPrototype {
        /// Function selector (name or hex address).
        #[serde(default)]
        func: Option<String>,
        /// Alternative entry address string.
        #[serde(default)]
        addr: Option<String>,
        /// Return type specification.
        ret: TypeSpec,
        /// Ordered parameter specifications.
        #[serde(default)]
        params: Vec<ParamSpec>,
        /// Whether the function is variadic.
        #[serde(default)]
        variadic: bool,
        /// Optional calling convention override.
        #[serde(default)]
        calling_conv: Option<String>,
    },
    /// Patch mapped segment bytes in place at `addr` (hex-encoded payload).
    PatchBytes {
        /// Target virtual address string.
        addr: String,
        /// Hex-encoded replacement bytes (`1..=1 MiB`).
        bytes_hex: String,
    },
    /// Overwrite `len` bytes at `addr` with an architecture-appropriate NOP sled.
    NopRange {
        /// Target virtual address string.
        addr: String,
        /// Byte length of the NOP sled (`1..=1 MiB`, must satisfy ISA alignment).
        len: usize,
    },
    /// Record an indirect control-flow edge (`from -> to`) consulted by the CFG lifter.
    PutIndirectEdge {
        /// Source branch/call instruction address string.
        from: String,
        /// Target destination address string.
        to: String,
    },
    /// Seed a function entry (and matching `SymbolKind::Function` if absent) at mapped `addr`.
    AddFunction {
        /// Entry address string.
        addr: String,
        /// Optional function name (defaults to `sub_<hex>`).
        #[serde(default)]
        name: Option<String>,
        /// Optional known byte size.
        #[serde(default)]
        size: Option<u64>,
    },
}

/// Summary of one applied [`MutationOp`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpSummary {
    /// Operation tag (`set_symbol`, `set_comment`, `set_type`, `set_prototype`, `patch_bytes`,
    /// `nop_range`, `put_indirect_edge`, `add_function`).
    pub op: String,
    /// Human-readable description of what changed.
    pub detail: String,
    /// Optional allocated/referenced `TypeId`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub type_id: Option<u64>,
}

/// Outcome returned after a committed single mutation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MutationOutcome {
    /// Committed revision sequence number.
    pub revision: u64,
    /// Lowercase hex 256-bit revision digest.
    pub digest: String,
    /// Applied operation summary.
    pub summary: OpSummary,
}

/// Outcome returned after a committed atomic `batch_mutate`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchMutationOutcome {
    /// Committed revision sequence number.
    pub revision: u64,
    /// Lowercase hex 256-bit revision digest.
    pub digest: String,
    /// Number of operations committed.
    pub applied: usize,
    /// Per-operation summaries in execution order.
    pub summaries: Vec<OpSummary>,
}

impl ProjectSession {
    /// Apply a single transactional mutation tagged [`ProvenanceKind::Agent`].
    pub fn apply_mutation(&self, op: &MutationOp) -> Result<MutationOutcome, AgentError> {
        let batch = self.batch_mutate(std::slice::from_ref(op))?;
        let summary = batch.summaries.into_iter().next().unwrap_or(OpSummary {
            op: "noop".to_string(),
            detail: String::new(),
            type_id: None,
        });
        Ok(MutationOutcome {
            revision: batch.revision,
            digest: batch.digest,
            summary,
        })
    }

    /// Apply `ops` atomically inside a single [`gndli_core::ProgramTx`]; rolls back completely
    /// on ANY error or synthetic `void *` dereference rejection.
    pub fn batch_mutate(&self, ops: &[MutationOp]) -> Result<BatchMutationOutcome, AgentError> {
        let mut inner = self.lock()?;
        self.in_flight.ensure_idle("mutate program database")?;
        let base_view = inner.view()?;
        let default_space = inner.default_space();
        let has_type_ops = ops.iter().any(|op| {
            matches!(
                op,
                MutationOp::SetType { .. } | MutationOp::SetPrototype { .. }
            )
        });

        let mut isa_load_err: Option<String> = None;
        let isa_opt = if let Some(ref isa) = inner.isa {
            Some(Arc::clone(isa))
        } else if has_type_ops
            && (inner.resolved_sleigh_dir().is_some() || inner.cache_dir.is_some())
        {
            match inner.ensure_isa() {
                Ok(isa) => Some(isa),
                Err(err) => {
                    isa_load_err = Some(err.to_string());
                    None
                }
            }
        } else {
            None
        };

        let mut target_func_ids = BTreeSet::new();
        let mut has_global_type_op = false;
        for op in ops {
            match op {
                MutationOp::SetType {
                    func,
                    addr,
                    symbol,
                    param_index,
                    slot_index,
                    ..
                } => {
                    for sel in [func.as_deref(), addr.as_deref()].into_iter().flatten() {
                        if let Ok(f) = resolve_func_in_view(&base_view, sel, default_space) {
                            let _ins = target_func_ids.insert(f.id);
                        }
                    }
                    if symbol.is_some()
                        || (addr.is_some()
                            && func.is_none()
                            && param_index.is_none()
                            && slot_index.is_none())
                    {
                        has_global_type_op = true;
                    }
                }
                MutationOp::SetPrototype { func, addr, .. } => {
                    for sel in [func.as_deref(), addr.as_deref()].into_iter().flatten() {
                        if let Ok(f) = resolve_func_in_view(&base_view, sel, default_space) {
                            let _ins = target_func_ids.insert(f.id);
                        }
                    }
                }
                MutationOp::SetSymbol { addr, .. } if has_type_ops => {
                    if let Ok(parsed) = parse_qualified_address(addr, default_space)
                        && let Some(f) = base_view
                            .functions()
                            .find(|f| f.entry == parsed || f.entry.offset == parsed.offset)
                    {
                        let _ins = target_func_ids.insert(f.id);
                    }
                }
                MutationOp::SetSymbol { .. }
                | MutationOp::SetComment { .. }
                | MutationOp::PatchBytes { .. }
                | MutationOp::NopRange { .. }
                | MutationOp::PutIndirectEdge { .. }
                | MutationOp::AddFunction { .. } => {}
            }
        }
        let mut preloaded_mids: gndli_core::FastMap<FuncId, Arc<MidFunc>> =
            gndli_core::new_fast_map();
        for fid in target_func_ids {
            if let Some(cached) = inner.mid_cache.get(&(base_view.revision(), fid)) {
                let _prev = preloaded_mids.insert(fid, Arc::clone(cached));
            } else if isa_opt.is_some()
                && let Some(mf) = lift_nonempty_mid(&mut inner, base_view.revision(), fid)
            {
                let _prev = preloaded_mids.insert(fid, mf);
            }
        }
        if has_global_type_op && isa_opt.is_some() {
            let mut exec_ids: Vec<(Address, FuncId)> = base_view
                .functions()
                .filter(|f| {
                    classify_exemption(f, &base_view).is_none()
                        && base_view
                            .segment_at(f.entry)
                            .is_some_and(|s| s.perms.contains(Perms::EXECUTE))
                })
                .map(|f| (f.entry, f.id))
                .collect();
            exec_ids.sort();
            for (_entry, fid) in exec_ids {
                if !inner.mid_cache.contains_key(&(base_view.revision(), fid)) {
                    let _lifted = inner.mid_for_func(fid);
                }
            }
        }
        let cached_mids: Vec<Arc<MidFunc>> = inner
            .mid_cache
            .iter()
            .filter(|((r, _), _)| *r == base_view.revision())
            .map(|(_, m)| Arc::clone(m))
            .collect();

        let mut attempt = 0u8;
        loop {
            let db = inner.db.as_mut().ok_or(AgentError::NoProjectLoaded)?;
            let ptr_bytes = u32::from(db.arch().default_pointer_bytes().unwrap_or(8));
            let next_rev = db.revision().seq.saturating_add(1);
            let prov = Provenance::new(
                ProvenanceKind::Agent,
                Confidence::MAX,
                next_rev,
                "gndli-agent",
            )?;

            let mut tx = db.begin();
            let mut summaries = Vec::with_capacity(ops.len());
            let mut pending_checks: Vec<PendingVoidCheck> = Vec::new();

            for (idx, op) in ops.iter().enumerate() {
                match stage_op(
                    idx,
                    &mut tx,
                    op,
                    default_space,
                    ptr_bytes,
                    &prov,
                    &mut pending_checks,
                ) {
                    Ok(summary) => summaries.push(summary),
                    Err(err) => {
                        tx.rollback();
                        if ops.len() == 1 {
                            return Err(err);
                        }
                        return Err(AgentError::BatchRollback {
                            index: idx,
                            reason: err.to_string(),
                        });
                    }
                }
            }

            let missing_ids: BTreeSet<FuncId> = pending_checks
                .iter()
                .filter_map(|c| match &c.kind {
                    VoidCheckKind::Param { func_id, .. } | VoidCheckKind::Slot { func_id, .. }
                        if !preloaded_mids.contains_key(func_id) =>
                    {
                        Some(*func_id)
                    }
                    _ => None,
                })
                .collect();
            if !missing_ids.is_empty() && isa_opt.is_some() && attempt == 0 {
                tx.rollback();
                for fid in missing_ids {
                    if let Some(mf) = lift_nonempty_mid(&mut inner, base_view.revision(), fid) {
                        let _prev = preloaded_mids.insert(fid, mf);
                    }
                }
                attempt = 1;
                continue;
            }

            for check in pending_checks {
                let res = match check.kind {
                    VoidCheckKind::Param {
                        func_id,
                        func_name,
                        calling_conv,
                        param_index,
                    } => {
                        if let Some(mid) = preloaded_mids.get(&func_id)
                            && !(isa_opt.is_some() && mid.blocks.is_empty())
                        {
                            check_param_void_ptr_deref(
                                mid,
                                &base_view,
                                isa_opt.as_deref(),
                                calling_conv.as_deref(),
                                param_index,
                                &func_name,
                            )
                        } else if isa_opt.is_some() || isa_load_err.is_some() {
                            let extra = isa_load_err
                                .as_deref()
                                .map(|e| format!(" ({e})"))
                                .unwrap_or_default();
                            Err(AgentError::SyntheticVoidPtrDeref {
                                target: func_name,
                                subject: format!("param_{param_index}"),
                                offset: 0,
                                detail: format!(
                                    "unable to lift MidFunc to prove void* parameter is never dereferenced{extra} (fail-closed)"
                                ),
                            })
                        } else {
                            Ok(())
                        }
                    }
                    VoidCheckKind::Slot {
                        func_id,
                        func_name,
                        slot_index,
                    } => {
                        if let Some(mid) = preloaded_mids.get(&func_id)
                            && !(isa_opt.is_some() && mid.blocks.is_empty())
                        {
                            check_slot_void_ptr_deref(mid, slot_index, &func_name)
                        } else if isa_opt.is_some() || isa_load_err.is_some() {
                            Err(AgentError::SyntheticVoidPtrDeref {
                                target: func_name,
                                subject: format!("slot_{slot_index}"),
                                offset: 0,
                                detail: "unable to lift MidFunc to prove void* slot is never dereferenced (fail-closed)".to_string(),
                            })
                        } else {
                            Ok(())
                        }
                    }
                    VoidCheckKind::Global { addr, sym_name } => {
                        let mut outcome = Ok(());
                        for mid in &cached_mids {
                            if let Err(err) = check_global_void_ptr_deref(mid, addr, &sym_name) {
                                outcome = Err(err);
                                break;
                            }
                        }
                        outcome
                    }
                };
                if let Err(err) = res {
                    tx.rollback();
                    if ops.len() == 1 {
                        return Err(err);
                    }
                    return Err(AgentError::BatchRollback {
                        index: check.op_index,
                        reason: err.to_string(),
                    });
                }
            }

            let base_rev = base_view.revision();
            let scope = compute_invalidation_scope(ops, &base_view, default_space);
            let committed = tx.commit()?;
            let new_view = inner.view()?;
            match scope {
                CacheInvalidation::NoInvalidation => {
                    inner.rekey_decomp_caches(base_rev, committed);
                    if let Some((ref mut wf_rev, _)) = inner.wavefront
                        && *wf_rev == base_rev
                    {
                        *wf_rev = committed;
                    }
                }
                CacheInvalidation::RenameOnly { mut funcs, entries } => {
                    let callers = inner.collect_callers_of(base_rev, &base_view, &entries);
                    funcs.extend(callers);
                    inner.rekey_caches_except(base_rev, committed, &funcs);
                    if let Some((ref mut wf_rev, ref sched)) = inner.wavefront
                        && *wf_rev == base_rev
                    {
                        let _synced = sched.sync_names_from_view(&new_view);
                        *wf_rev = committed;
                    }
                }
                CacheInvalidation::Scoped {
                    mut funcs,
                    entries,
                    evict_lifted,
                } => {
                    let callers = inner.collect_callers_of(base_rev, &base_view, &entries);
                    funcs.extend(callers);
                    inner.rekey_caches_except(base_rev, committed, &funcs);
                    if evict_lifted {
                        inner
                            .lifted_cache
                            .retain(|&(r, entry), _| r != committed || !entries.contains(&entry));
                    }
                    if let Some((ref mut wf_rev, ref sched)) = inner.wavefront
                        && *wf_rev == base_rev
                    {
                        let _synced = sched.sync_names_from_view(&new_view);
                        let _reopened = sched.reopen_addrs(&entries);
                        *wf_rev = committed;
                    }
                }
                CacheInvalidation::Ranges(ranges) => {
                    let mut all_addrs = BTreeSet::new();
                    let mut cur_from = base_rev;
                    for range in ranges {
                        let (_dirty, addrs) = crate::fixup::invalidate_range_caches(
                            &mut inner, cur_from, committed, range,
                        )?;
                        all_addrs.extend(addrs);
                        cur_from = committed;
                    }
                    if let Some((ref mut wf_rev, ref sched)) = inner.wavefront
                        && *wf_rev == base_rev
                    {
                        let _reopened = sched.reopen_addrs(&all_addrs);
                        *wf_rev = committed;
                    }
                }
                CacheInvalidation::Full => {
                    inner.prune_stale_caches(committed);
                    if ops.iter().any(|op| {
                        matches!(
                            op,
                            MutationOp::PatchBytes { .. } | MutationOp::NopRange { .. }
                        )
                    }) {
                        inner.clear_exec_runtime();
                    }
                }
            }
            return Ok(BatchMutationOutcome {
                revision: committed.seq,
                digest: committed.digest_hex(),
                applied: summaries.len(),
                summaries,
            });
        }
    }

    /// Diff active `ProgramDb` segments against retained `raw_image_bytes` into
    /// [`gndli_loader::PatchOp`] spans.
    pub fn diff_program_patch_ops(
        &self,
        mode: gndli_loader::PatchMode,
    ) -> Result<Vec<gndli_loader::PatchOp>, AgentError> {
        export::diff_program_patch_ops_inner(self, mode)
    }

    /// Apply active `ProgramDb` byte mutations to retained `raw_image_bytes` in memory (works on
    /// `wasm32-unknown-unknown`), running ELF/PE/Mach-O container fixups when applicable.
    pub fn export_patched_binary_bytes(
        &self,
        mode: gndli_loader::PatchMode,
    ) -> Result<(Vec<u8>, Vec<gndli_loader::LoadDiagnostic>), AgentError> {
        export::export_patched_binary_bytes_inner(self, mode)
    }

    /// Diff active `ProgramDb` segments against retained `raw_image_bytes` and atomically export
    /// a readback-verified patched binary to `out_path` via `gndli_loader::patch_export_verified`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn export_patched_binary(
        &self,
        out_path: &std::path::Path,
        mode: gndli_loader::PatchMode,
    ) -> Result<PatchedBinaryExportDto, AgentError> {
        export::export_patched_binary_inner(self, out_path, mode)
    }
}

enum CacheInvalidation {
    /// Comments and bookmarks never alter lifted/decompiled semantics.
    NoInvalidation,
    /// Pure symbol/function renames preserve wavefront completion state.
    RenameOnly {
        funcs: BTreeSet<FuncId>,
        entries: BTreeSet<Address>,
    },
    /// Scoped prototype/type/edge updates evict affected functions + callers.
    Scoped {
        funcs: BTreeSet<FuncId>,
        entries: BTreeSet<Address>,
        evict_lifted: bool,
    },
    /// Byte patches/NOPs evict overlapping functions + lifted blocks by address range.
    Ranges(Vec<AddrRange>),
    Full,
}

/// Classify the narrowest sound cache-invalidation scope for `ops`.
fn compute_invalidation_scope(
    ops: &[MutationOp],
    base_view: &ProgramView,
    default_space: AddressSpaceId,
) -> CacheInvalidation {
    if ops.is_empty() {
        return CacheInvalidation::Full;
    }
    let mut funcs = BTreeSet::new();
    let mut entries = BTreeSet::new();
    let mut ranges: Vec<AddrRange> = Vec::new();
    let mut only_renames_and_comments = true;
    let mut evict_lifted = false;

    for op in ops {
        match op {
            MutationOp::SetComment { key, .. } => {
                if key
                    .as_deref()
                    .map(str::trim)
                    .is_some_and(|k| k.starts_with("dwarf."))
                {
                    return CacheInvalidation::Full;
                }
            }
            MutationOp::SetSymbol { addr, .. } => {
                let Ok(parsed) = parse_qualified_address(addr, default_space) else {
                    return CacheInvalidation::Full;
                };
                let Some(frec) = base_view
                    .functions()
                    .find(|f| f.entry == parsed || f.entry.offset == parsed.offset)
                else {
                    return CacheInvalidation::Full;
                };
                let _f = funcs.insert(frec.id);
                let _e = entries.insert(frec.entry);
            }
            MutationOp::SetPrototype { func, addr, .. } => {
                only_renames_and_comments = false;
                let Some(sel) = func.as_deref().or(addr.as_deref()) else {
                    return CacheInvalidation::Full;
                };
                let Ok(frec) = resolve_func_in_view(base_view, sel, default_space) else {
                    return CacheInvalidation::Full;
                };
                let _f = funcs.insert(frec.id);
                let _e = entries.insert(frec.entry);
            }
            MutationOp::SetType {
                func,
                addr,
                symbol,
                param_index,
                slot_index,
                ..
            } => {
                only_renames_and_comments = false;
                if let Some(sym_name) = symbol.as_deref() {
                    if let Some(sym) = base_view.symbols().find(|s| s.name == sym_name)
                        && sym.kind == SymbolKind::Function
                        && let Some(tid) = sym.ty
                    {
                        if let Some(frec) = base_view.function_at(sym.addr) {
                            let _f = funcs.insert(frec.id);
                            let _e = entries.insert(frec.entry);
                        }
                        collect_funcs_referencing_type(base_view, tid, &mut funcs, &mut entries);
                        continue;
                    }
                    return CacheInvalidation::Full;
                }
                if func.is_none() && param_index.is_none() && slot_index.is_none() {
                    return CacheInvalidation::Full;
                }
                let Some(sel) = func.as_deref().or(addr.as_deref()) else {
                    return CacheInvalidation::Full;
                };
                let Ok(frec) = resolve_func_in_view(base_view, sel, default_space) else {
                    return CacheInvalidation::Full;
                };
                let _f = funcs.insert(frec.id);
                let _e = entries.insert(frec.entry);
            }
            MutationOp::PatchBytes { addr, bytes_hex } => {
                only_renames_and_comments = false;
                let Ok(parsed) = parse_qualified_address(addr, default_space) else {
                    return CacheInvalidation::Full;
                };
                let Ok(decoded) = decode_hex(bytes_hex) else {
                    return CacheInvalidation::Full;
                };
                let Ok(range) =
                    AddrRange::from_len(parsed.space, parsed.offset, decoded.len().max(1) as u64)
                else {
                    return CacheInvalidation::Full;
                };
                ranges.push(range);
            }
            MutationOp::NopRange { addr, len } => {
                only_renames_and_comments = false;
                let Ok(parsed) = parse_qualified_address(addr, default_space) else {
                    return CacheInvalidation::Full;
                };
                let Ok(range) =
                    AddrRange::from_len(parsed.space, parsed.offset, (*len).max(1) as u64)
                else {
                    return CacheInvalidation::Full;
                };
                ranges.push(range);
            }
            MutationOp::PutIndirectEdge { from, .. } => {
                only_renames_and_comments = false;
                evict_lifted = true;
                let Ok(from_addr) = parse_qualified_address(from, default_space) else {
                    return CacheInvalidation::Full;
                };
                let enclosing = base_view.functions().find(|f| {
                    f.entry == from_addr
                        || f.size.is_some_and(|sz| {
                            f.entry.space == from_addr.space
                                && from_addr.offset >= f.entry.offset
                                && from_addr.offset < f.entry.offset.saturating_add(sz)
                        })
                });
                let Some(frec) = enclosing else {
                    let Ok(range) = AddrRange::from_len(from_addr.space, from_addr.offset, 1)
                    else {
                        return CacheInvalidation::Full;
                    };
                    ranges.push(range);
                    continue;
                };
                let _f = funcs.insert(frec.id);
                let _e = entries.insert(frec.entry);
            }
            MutationOp::AddFunction { .. } => {
                return CacheInvalidation::Full;
            }
        }
    }

    if !ranges.is_empty() {
        if funcs.is_empty() {
            return CacheInvalidation::Ranges(ranges);
        }
        return CacheInvalidation::Full;
    }
    if funcs.is_empty() {
        CacheInvalidation::NoInvalidation
    } else if only_renames_and_comments {
        CacheInvalidation::RenameOnly { funcs, entries }
    } else {
        CacheInvalidation::Scoped {
            funcs,
            entries,
            evict_lifted,
        }
    }
}

/// Collect functions whose `signature` transitively references `target_tid` (cycle-safe, bounded).
fn collect_funcs_referencing_type(
    view: &ProgramView,
    target_tid: gndli_core::TypeId,
    funcs: &mut BTreeSet<FuncId>,
    entries: &mut BTreeSet<Address>,
) {
    let types = view.types();
    for f in view.functions() {
        let Some(sig) = f.signature else {
            continue;
        };
        if type_references(types, sig, target_tid) {
            let _i1 = funcs.insert(f.id);
            let _i2 = entries.insert(f.entry);
        }
    }
}

fn type_references(
    store: &gndli_core::TypeStore,
    root: gndli_core::TypeId,
    target: gndli_core::TypeId,
) -> bool {
    let mut visited = gndli_core::new_fast_set();
    let mut stack = vec![root];
    let mut steps = 0usize;
    while let Some(tid) = stack.pop() {
        if tid == target {
            return true;
        }
        steps += 1;
        if steps > 4_096 {
            return true;
        }
        if !visited.insert(tid) {
            continue;
        }
        let Some(def) = store.get(tid) else {
            continue;
        };
        match def {
            gndli_core::TypeDef::Pointer { pointee, .. }
            | gndli_core::TypeDef::Array { elem: pointee, .. }
            | gndli_core::TypeDef::Typedef {
                target: pointee, ..
            } => stack.push(*pointee),
            gndli_core::TypeDef::Struct { fields, .. }
            | gndli_core::TypeDef::Union { fields, .. } => {
                for fld in fields {
                    stack.push(fld.ty);
                }
            }
            gndli_core::TypeDef::FuncProto { ret, params, .. } => {
                stack.push(*ret);
                for p in params {
                    stack.push(p.ty);
                }
            }
            gndli_core::TypeDef::Void
            | gndli_core::TypeDef::Bool
            | gndli_core::TypeDef::Int { .. }
            | gndli_core::TypeDef::Float { .. }
            | gndli_core::TypeDef::Enum { .. }
            | gndli_core::TypeDef::Opaque { .. } => {}
        }
    }
    false
}

fn lift_nonempty_mid(
    inner: &mut crate::session::SessionInner,
    rev: gndli_core::RevisionId,
    fid: FuncId,
) -> Option<Arc<MidFunc>> {
    let entry = inner.db.as_ref()?.view().function(fid)?.entry;
    let mf = match inner.mid_for_func(fid) {
        Ok(m) => m,
        Err(_err) => return None,
    };
    let has_insts = inner
        .lifted_cache
        .get(&(rev, entry))
        .is_some_and(|lf| lf.blocks.values().any(|b| !b.insts.is_empty()));
    if has_insts && !mf.blocks.is_empty() {
        Some(mf)
    } else {
        let _rem = inner.mid_cache.remove(&(rev, fid));
        None
    }
}

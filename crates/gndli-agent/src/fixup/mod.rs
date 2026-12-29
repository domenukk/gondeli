//! Steward barrier and loader/spec fixup feedback loop for inner analysis agents.
//!
//! Inner agents that encounter decode failures, wrong base addresses, packed regions, or
//! missing ISA context/instructions call [`ProjectSession::report_decode_problem`],
//! [`ProjectSession::submit_loader_fixup`], or [`ProjectSession::submit_spec_fixup`].
//! [`ProjectSession::apply_fixup_and_reload`] pauses wavefront claims, checkpoints
//! `ProgramDb`, validates the fixup via [`crate::agents::LoaderAgent`] /
//! [`gndli_loader::PayloadTransform`] / [`crate::agents::SpecSynthAgent`], applies it atomically,
//! invalidates only affected functions/caches, unblocks `BlockedBySpec` items, and resumes the
//! wavefront (even if validation fails).

mod apply;
mod patch;

pub(crate) use apply::{invalidate_range_caches, preserved_compile_config};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use patch::record_runtime_decode_problem;
pub(crate) use patch::{record_emu_exit_problem, record_sys_exit_problem, sample_emu_bytes};

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    Address, DecodeProblemKind, DecodeProblemReport, FixupId, FixupResolution, FixupStatus, FuncId,
    LoaderFixupRequest, RevisionId, SpecFixupRequest,
};
use gndli_sleigh::SpecModel;
use serde::{Deserialize, Serialize};
// HYGIENE: compat wrapper removed in w13-mcp-typed
use serde_json::Value;

use crate::agents::SpecSynthProbe;
use crate::codec::format_hex_addr;
use crate::error::AgentError;
use crate::session::{ProjectSession, SessionInner};

/// Polymorphic queued fixup payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "category", rename_all = "snake_case")]
pub enum FixupItem {
    /// Loader/mapping/transform fixup request.
    Loader(LoaderFixupRequest),
    /// ISA specification/context/call-fixup request.
    Spec(SpecFixupRequest),
}

/// Queue entry tracked by [`StewardBarrier`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FixupRecord {
    /// Assigned monotonic identifier.
    pub id: FixupId,
    /// Underlying loader or spec fixup request.
    pub item: FixupItem,
    /// Current lifecycle status.
    pub status: FixupStatus,
    /// Resolution emitted once applied, rejected, or superseded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution: Option<FixupResolution>,
    /// Functions marked `BlockedBySpec` waiting on this fixup.
    #[serde(default)]
    pub blocked_funcs: Vec<FuncId>,
}

/// Typed snapshot returned by [`ProjectSession::list_fixups_dto`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FixupListDto {
    /// Whether wavefront claims are currently paused at the steward barrier.
    pub paused: bool,
    /// Revision sequence number of the last pre-barrier checkpoint, if any.
    pub last_checkpoint_rev: Option<u64>,
    /// Count of matching queued fixups.
    pub fixup_count: usize,
    /// Matching queued fixup records.
    pub fixups: Vec<FixupRecord>,
    /// Total recorded decode problems.
    pub problem_count: usize,
    /// Recorded decode problem reports.
    pub problems: Vec<DecodeProblemReport>,
    /// Function IDs currently marked `BlockedBySpec`.
    pub blocked_funcs: Vec<u64>,
    /// Hex addresses currently marked `BlockedBySpec`.
    pub blocked_addrs: Vec<String>,
}

/// Deterministic coordinator for loader/spec fixups and wavefront pause barriers.
#[derive(Clone, Debug, Default)]
pub struct StewardBarrier {
    next_id: u64,
    paused: bool,
    problems: Vec<DecodeProblemReport>,
    pub(super) records: BTreeMap<FixupId, FixupRecord>,
    blocked_funcs: BTreeMap<FuncId, BTreeSet<FixupId>>,
    blocked_addrs: BTreeMap<Address, BTreeSet<FixupId>>,
    pub(super) last_checkpoint_rev: Option<RevisionId>,
}

impl StewardBarrier {
    /// Create an empty, unpaused [`StewardBarrier`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn alloc_id(&mut self) -> FixupId {
        self.next_id = self.next_id.saturating_add(1);
        FixupId(self.next_id)
    }

    /// Return `true` while wavefront claims are paused at the barrier.
    #[must_use]
    pub const fn is_paused(&self) -> bool {
        self.paused
    }

    /// Set the pause state directly (primarily for unit tests and barrier transitions).
    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    /// Record a decode problem emitted by an inner worker and assign a monotonic [`FixupId`].
    pub fn report_decode_problem(
        &mut self,
        mut report: DecodeProblemReport,
    ) -> DecodeProblemReport {
        let id = self.alloc_id();
        report.id = id;
        let blocks_spec = matches!(
            report.kind,
            DecodeProblemKind::UnknownOpcode
                | DecodeProblemKind::InvalidEncoding
                | DecodeProblemKind::ContextMismatch
                | DecodeProblemKind::BadBaseAddress
                | DecodeProblemKind::WrongEndianOrArch
                | DecodeProblemKind::PackedOrEncrypted
                | DecodeProblemKind::UnmodeledUserOp
        );
        if blocks_spec {
            let _ins_a = self
                .blocked_addrs
                .entry(report.addr)
                .or_default()
                .insert(id);
            if let Some(fid) = report.func_id {
                let _ins_f = self.blocked_funcs.entry(fid).or_default().insert(id);
            }
        }
        self.problems.push(report.clone());
        report
    }

    // PUBLIC-SDK: record a decode problem deduplicated by (addr, kind, target_id) for loop-safe reporting.
    /// Record a decode problem only if no entry with the same `(addr, kind, target_id)` already
    /// exists, returning the existing record on duplicates so execution loops do not spam.
    pub fn report_decode_problem_dedup(
        &mut self,
        report: DecodeProblemReport,
    ) -> DecodeProblemReport {
        if let Some(existing) = self.problems.iter().find(|p| {
            p.addr == report.addr && p.kind == report.kind && p.target_id == report.target_id
        }) {
            return existing.clone();
        }
        self.report_decode_problem(report)
    }

    /// Validate and enqueue a [`LoaderFixupRequest`].
    pub fn submit_loader_fixup(
        &mut self,
        mut req: LoaderFixupRequest,
    ) -> Result<FixupRecord, AgentError> {
        req.validate()?;
        let id = self.alloc_id();
        req.id = id;
        let rec = FixupRecord {
            id,
            item: FixupItem::Loader(req),
            status: FixupStatus::Pending,
            resolution: None,
            blocked_funcs: Vec::new(),
        };
        let _prev = self.records.insert(id, rec.clone());
        Ok(rec)
    }

    /// Validate and enqueue a [`SpecFixupRequest`].
    pub fn submit_spec_fixup(
        &mut self,
        mut req: SpecFixupRequest,
    ) -> Result<FixupRecord, AgentError> {
        req.validate()?;
        let id = self.alloc_id();
        req.id = id;
        let rec = FixupRecord {
            id,
            item: FixupItem::Spec(req),
            status: FixupStatus::Pending,
            resolution: None,
            blocked_funcs: Vec::new(),
        };
        let _prev = self.records.insert(id, rec.clone());
        Ok(rec)
    }

    /// Return queued fixup records, optionally filtered by `status`.
    #[must_use]
    pub fn list_fixups(&self, status: Option<FixupStatus>) -> Vec<FixupRecord> {
        self.records
            .values()
            .filter(|r| status.is_none_or(|s| r.status == s))
            .cloned()
            .collect()
    }

    /// Return all recorded [`DecodeProblemReport`]s.
    #[must_use]
    pub fn list_problems(&self) -> &[DecodeProblemReport] {
        &self.problems
    }

    /// Look up one queued [`FixupRecord`].
    #[must_use]
    pub fn get(&self, id: FixupId) -> Option<&FixupRecord> {
        self.records.get(&id)
    }

    /// Return all [`FuncId`]s currently marked `BlockedBySpec`.
    #[must_use]
    pub fn blocked_funcs(&self) -> Vec<FuncId> {
        self.blocked_funcs.keys().copied().collect()
    }

    /// Return `true` when `addr` is currently marked `BlockedBySpec`.
    #[must_use]
    pub fn is_addr_blocked(&self, addr: Address) -> bool {
        self.blocked_addrs.contains_key(&addr)
    }

    /// Return all [`Address`]es currently marked `BlockedBySpec`.
    #[must_use]
    pub fn blocked_addrs(&self) -> Vec<Address> {
        self.blocked_addrs.keys().copied().collect()
    }

    /// Return `(Address, FixupId)` pairs for every currently `BlockedBySpec` address.
    #[must_use]
    pub fn blocked_addr_entries(&self) -> Vec<(Address, FixupId)> {
        self.blocked_addrs
            .iter()
            .filter_map(|(&addr, ids)| ids.first().copied().map(|id| (addr, id)))
            .collect()
    }

    /// Mark `func_id` / `addr` as `BlockedBySpec` waiting on `fixup_id`.
    pub fn mark_blocked(&mut self, func_id: Option<FuncId>, addr: Address, fixup_id: FixupId) {
        let _a = self.blocked_addrs.entry(addr).or_default().insert(fixup_id);
        if let Some(fid) = func_id {
            let _f = self.blocked_funcs.entry(fid).or_default().insert(fixup_id);
            if let Some(rec) = self.records.get_mut(&fixup_id)
                && !rec.blocked_funcs.contains(&fid)
            {
                rec.blocked_funcs.push(fid);
            }
        }
    }

    /// Clear `BlockedBySpec` entries matching `addrs` (or all entries when `addrs` is `None`),
    /// returning the sorted list of unblocked [`FuncId`]s.
    pub(super) fn unblock_matching(&mut self, addrs: Option<&BTreeSet<Address>>) -> Vec<FuncId> {
        let mut unblocked: BTreeSet<FuncId> = BTreeSet::new();
        match addrs {
            None => {
                unblocked.extend(self.blocked_funcs.keys().copied());
                self.blocked_funcs.clear();
                self.blocked_addrs.clear();
            }
            Some(target_addrs) => {
                let mut cleared_ids: BTreeSet<FixupId> = BTreeSet::new();
                for addr in target_addrs {
                    if let Some(ids) = self.blocked_addrs.remove(addr) {
                        cleared_ids.extend(ids);
                    }
                }
                let mut empty_fids = Vec::new();
                for (&fid, ids) in &mut self.blocked_funcs {
                    ids.retain(|id| !cleared_ids.contains(id));
                    if ids.is_empty() {
                        empty_fids.push(fid);
                    }
                }
                for fid in empty_fids {
                    let _rem = self.blocked_funcs.remove(&fid);
                    let _ins = unblocked.insert(fid);
                }
            }
        }
        unblocked.into_iter().collect()
    }
}

impl ProjectSession {
    /// Record a decode/load problem report from an inner analysis agent.
    pub fn report_decode_problem(
        &self,
        report: DecodeProblemReport,
    ) -> Result<DecodeProblemReport, AgentError> {
        let mut inner = self.lock()?;
        let saved = inner.fixups.report_decode_problem(report);
        if inner.fixups.is_addr_blocked(saved.addr)
            && let Some((_, ref sched)) = inner.wavefront
        {
            sched.mark_blocked_by_spec(saved.addr, saved.id)?;
        }
        Ok(saved)
    }

    /// Validate and queue a [`LoaderFixupRequest`] on this session's [`StewardBarrier`].
    pub fn submit_loader_fixup(&self, req: LoaderFixupRequest) -> Result<FixupRecord, AgentError> {
        let mut inner = self.lock()?;
        inner.fixups.submit_loader_fixup(req)
    }

    /// Validate and queue a [`SpecFixupRequest`] on this session's [`StewardBarrier`].
    pub fn submit_spec_fixup(&self, req: SpecFixupRequest) -> Result<FixupRecord, AgentError> {
        let mut inner = self.lock()?;
        inner.fixups.submit_spec_fixup(req)
    }

    /// Return a strongly-typed snapshot of queued fixups, decode problems, barrier pause state,
    /// and `BlockedBySpec` items.
    pub fn list_fixups_dto(&self, status: Option<FixupStatus>) -> Result<FixupListDto, AgentError> {
        let inner = self.lock()?;
        let fixups = inner.fixups.list_fixups(status);
        let problems = inner.fixups.list_problems().to_vec();
        let blocked_funcs: Vec<u64> = inner
            .fixups
            .blocked_funcs()
            .into_iter()
            .map(|f| f.0)
            .collect();
        let blocked_addrs: Vec<String> = inner
            .fixups
            .blocked_addrs()
            .into_iter()
            .map(|a| format_hex_addr(a.offset))
            .collect();
        Ok(FixupListDto {
            paused: inner.fixups.is_paused(),
            last_checkpoint_rev: inner.fixups.last_checkpoint_rev.map(|r| r.seq),
            fixup_count: fixups.len(),
            fixups,
            problem_count: problems.len(),
            problems,
            blocked_funcs,
            blocked_addrs,
        })
    }

    /// Return a JSON snapshot of queued fixups, decode problems, barrier pause state, and
    /// `BlockedBySpec` items.
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn list_fixups(&self, status: Option<FixupStatus>) -> Result<Value, AgentError> {
        Ok(serde_json::to_value(self.list_fixups_dto(status)?)?)
    }

    /// Return the current barrier pause status.
    pub fn is_fixup_barrier_paused(&self) -> Result<bool, AgentError> {
        Ok(self.lock()?.fixups.is_paused())
    }

    /// Pause wavefront claims, checkpoint `ProgramDb`, validate and apply fixup `id`,
    /// invalidate only affected caches, unblock `BlockedBySpec` items, and resume.
    ///
    /// On validation failure, `ProgramDb` is restored to its pre-barrier checkpoint, the
    /// fixup is recorded as [`FixupStatus::Rejected`], and wavefront claims are resumed.
    pub fn apply_fixup_and_reload(
        &self,
        id: FixupId,
        spec_model: Option<&SpecModel>,
        probe: Option<&SpecSynthProbe>,
    ) -> Result<FixupResolution, AgentError> {
        let mut inner = self.lock()?;
        self.in_flight.ensure_idle("apply fixup and reload")?;
        let item = {
            let rec = inner.fixups.get(id).ok_or_else(|| AgentError::NotFound {
                kind: "fixup",
                id: id.to_string(),
            })?;
            if rec.status != FixupStatus::Pending {
                return Err(AgentError::InvalidArgument(format!(
                    "{id} is not pending (status={:?})",
                    rec.status
                )));
            }
            rec.item.clone()
        };

        // 1. Pause wavefront claims.
        set_barrier_paused(&mut inner, true);
        if let Some(rec) = inner.fixups.records.get_mut(&id) {
            rec.status = FixupStatus::Validating;
        }

        // 2. Execute barrier body; always resume on exit (even on error).
        let outcome = apply::apply_fixup_inner(&mut inner, id, &item, spec_model, probe);

        // 3. Resume wavefront claims.
        set_barrier_paused(&mut inner, false);

        match outcome {
            Ok(res) => {
                if let Some(rec) = inner.fixups.records.get_mut(&id) {
                    rec.status = res.status;
                    rec.resolution = Some(res.clone());
                }
                Ok(res)
            }
            Err(err) => {
                let rej = FixupResolution::rejected(id, err.to_string(), "steward_barrier");
                if let Some(rec) = inner.fixups.records.get_mut(&id) {
                    rec.status = FixupStatus::Rejected;
                    rec.resolution = Some(rej.clone());
                }
                Ok(rej)
            }
        }
    }
}

fn set_barrier_paused(inner: &mut SessionInner, paused: bool) {
    inner.fixups.set_paused(paused);
    if let Some((_, ref sched)) = inner.wavefront {
        let _res = if paused {
            sched.pause()
        } else {
            sched.resume()
        };
    }
}

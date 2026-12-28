//! Bottom-up Tarjan SCC call-graph wavefront scheduler with affinity batching and RAII claims.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gndli_core::{Address, FixupId, FuncId, Function, Perms, ProgramView};
use gndli_decomp::{AbiInfo, TrivialKind, classify_trivial_lifted, tarjan_call_graph_wavefront};
use gndli_lift::{CfgEdgeKind, LiftCache, Lifter, lift_function};
use gndli_loader::{MIGRATION_STATUS_KEY, MigrationStatus};
use gndli_sleigh::CompiledIsa;
use serde::{Deserialize, Serialize};

use crate::error::AgentError;

/// Default maximum estimated byte budget per affinity batch (`140 KB`).
pub const DEFAULT_MAX_BATCH_BYTES: usize = 140_000;

/// Default maximum function count per affinity batch (`32`).
pub const DEFAULT_MAX_BATCH_FUNCS: usize = 32;

/// Default claim lease timeout in seconds (`300s`).
pub const DEFAULT_LEASE_TIMEOUT_SECS: u64 = 300;

/// Configuration for [`WavefrontScheduler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WavefrontConfig {
    /// Maximum summed estimated bytes per claimed batch.
    pub max_batch_bytes: usize,
    /// Maximum number of functions per claimed batch.
    pub max_batch_funcs: usize,
    /// Lease duration in seconds after which unclaimed/uncompleted tokens auto-release.
    pub lease_timeout_secs: u64,
}

impl Default for WavefrontConfig {
    fn default() -> Self {
        Self {
            max_batch_bytes: DEFAULT_MAX_BATCH_BYTES,
            max_batch_funcs: DEFAULT_MAX_BATCH_FUNCS,
            lease_timeout_secs: DEFAULT_LEASE_TIMEOUT_SECS,
        }
    }
}

/// Single function scheduled in the bottom-up call-graph wavefront.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WavefrontItem {
    /// `ProgramDb` function ID.
    pub func_id: FuncId,
    /// Entry address.
    pub entry: Address,
    /// Function name.
    pub name: String,
    /// Estimated context size in bytes (e.g. function byte size × 4, clamped `>= 64`).
    pub estimated_bytes: usize,
    /// Fast-path trivial classification (`None` or `Some(Normal)` when non-trivial).
    pub trivial_kind: Option<TrivialKind>,
    /// Index of the owning SCC in bottom-up order.
    pub scc_index: usize,
}

/// One affinity-batched slice handed out to a worker with a unique lease `token`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WavefrontBatch {
    /// Opaque lease token required to complete or release this batch.
    pub token: String,
    /// Bottom-up SCC indices represented in this batch.
    pub scc_indices: Vec<usize>,
    /// Non-trivial functions assigned in this batch.
    pub items: Vec<WavefrontItem>,
    /// Summed estimated byte size of `items`.
    pub estimated_bytes: usize,
    /// Count of trivial functions fast-path skipped across the whole schedule.
    pub trivial_skipped: usize,
    /// Number of remaining pending items after this claim.
    pub remaining_pending: usize,
}

#[derive(Clone, Debug)]
struct ActiveLease {
    entries: Vec<Address>,
    expires_at: Instant,
}

/// Maximum function body bytes hashed into a [`FuncCodeFingerprint`].
const MAX_FINGERPRINT_BYTES: usize = 4_096;

/// Deterministic code/contract fingerprint used to preserve completed wavefront entries across
/// non-structural revision bumps (e.g., symbol renames or comments).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FuncCodeFingerprint {
    size: Option<u64>,
    calling_conv: Option<String>,
    is_noreturn: bool,
    is_thunk: bool,
    sig_digest: Option<[u8; 32]>,
    code_digest: [u8; 32],
}

fn compute_func_fingerprint(view: &ProgramView, func: &Function) -> FuncCodeFingerprint {
    let sig_digest = func.signature.and_then(|sid| {
        view.types()
            .get(sid)
            .map(|def| *blake3::hash(format!("{def:?}").as_bytes()).as_bytes())
    });
    let sample_len = func
        .size
        .map_or(64usize, |sz| {
            usize::try_from(sz).unwrap_or(MAX_FINGERPRINT_BYTES)
        })
        .min(MAX_FINGERPRINT_BYTES);
    let raw = view.memory().read_available(func.entry, sample_len);
    let code_digest = *blake3::hash(&raw).as_bytes();
    FuncCodeFingerprint {
        size: func.size,
        calling_conv: func.calling_conv.clone(),
        is_noreturn: func.is_noreturn,
        is_thunk: func.is_thunk,
        sig_digest,
        code_digest,
    }
}

/// Collect all function entry addresses annotated as `migration.status == "identical_closed"`.
#[must_use]
pub(crate) fn collect_identical_closed_addrs(view: &ProgramView) -> BTreeSet<Address> {
    let closed_label = MigrationStatus::IdenticalClosed.as_str();
    view.annotations()
        .filter(|ann| ann.key == MIGRATION_STATUS_KEY && ann.text == closed_label)
        .map(|ann| ann.addr)
        .collect()
}

#[derive(Debug)]
struct WavefrontState {
    config: WavefrontConfig,
    /// Non-trivial items keyed by entry address.
    items: BTreeMap<Address, WavefrontItem>,
    /// Trivial items skipped on the fast path.
    trivial: Vec<WavefrontItem>,
    /// Bottom-up SCCs (each containing entry addresses in sorted order).
    sccs: Vec<Vec<Address>>,
    /// Direct intra-graph callee dependencies per function entry.
    deps: BTreeMap<Address, BTreeSet<Address>>,
    /// Entries awaiting dispatch.
    pending: BTreeSet<Address>,
    /// Entries currently leased, keyed by token.
    leases: BTreeMap<String, ActiveLease>,
    /// Entries completed (including trivial and `IdenticalClosed` functions).
    completed: BTreeSet<Address>,
    /// Code/contract fingerprints recorded when constructed from a `ProgramView`.
    fingerprints: BTreeMap<Address, FuncCodeFingerprint>,
    /// Entries paused by a steward barrier waiting on a loader/spec fixup (`BlockedBySpec`).
    blocked_by_spec: BTreeMap<Address, FixupId>,
    /// When `true`, `claim_next` returns `Ok(None)` until resumed by the steward barrier.
    paused: bool,
    /// Monotonic lease counter for deterministic tokens.
    next_token_id: u64,
}

impl WavefrontState {
    fn reap_expired(&mut self, now: Instant) {
        let expired: Vec<String> = self
            .leases
            .iter()
            .filter_map(|(tok, lease)| {
                if now >= lease.expires_at {
                    Some(tok.clone())
                } else {
                    None
                }
            })
            .collect();
        for tok in expired {
            if let Some(lease) = self.leases.remove(&tok) {
                for addr in lease.entries {
                    if !self.completed.contains(&addr) {
                        let _ins = self.pending.insert(addr);
                    }
                }
            }
        }
    }

    fn is_ready(&self, addr: Address, scc_set: &BTreeSet<Address>) -> bool {
        let Some(callees) = self.deps.get(&addr) else {
            return true;
        };
        callees.iter().all(|c| {
            self.completed.contains(c) || scc_set.contains(c) || !self.items.contains_key(c)
        })
    }

    fn release_token(&mut self, token: &str) -> Option<usize> {
        let lease = self.leases.remove(token)?;
        let count = lease.entries.len();
        for addr in lease.entries {
            if !self.completed.contains(&addr) {
                let _ins = self.pending.insert(addr);
            }
        }
        Some(count)
    }

    fn complete_token(&mut self, token: &str) -> Option<usize> {
        let lease = self.leases.remove(token)?;
        let count = lease.entries.len();
        for addr in lease.entries {
            let _rem = self.pending.remove(&addr);
            let _ins = self.completed.insert(addr);
        }
        Some(count)
    }
}

/// RAII lease guard for a claimed [`WavefrontBatch`].
///
/// Dropping a `ClaimGuard` without calling [`Self::complete`] automatically returns its
/// functions to the scheduler's pending queue.
#[derive(Debug)]
pub struct ClaimGuard {
    batch: WavefrontBatch,
    state: Arc<Mutex<WavefrontState>>,
    settled: bool,
}

impl ClaimGuard {
    /// Borrow the claimed [`WavefrontBatch`].
    #[must_use]
    pub const fn batch(&self) -> &WavefrontBatch {
        &self.batch
    }

    /// Return the unique lease token string.
    #[must_use]
    pub fn token(&self) -> &str {
        &self.batch.token
    }

    /// Mark all functions in this batch as completed and consume the guard.
    pub fn complete(mut self) -> Result<usize, AgentError> {
        self.settled = true;
        let mut guard = self
            .state
            .lock()
            .map_err(|err| AgentError::LockPoisoned(err.to_string()))?;
        guard
            .complete_token(&self.batch.token)
            .ok_or_else(|| AgentError::InvalidClaim(self.batch.token.clone()))
    }

    /// Explicitly release this batch back to the pending queue without completing it.
    pub fn release(mut self) -> Result<usize, AgentError> {
        self.settled = true;
        let mut guard = self
            .state
            .lock()
            .map_err(|err| AgentError::LockPoisoned(err.to_string()))?;
        guard
            .release_token(&self.batch.token)
            .ok_or_else(|| AgentError::InvalidClaim(self.batch.token.clone()))
    }
}

impl Drop for ClaimGuard {
    fn drop(&mut self) {
        if !self.settled
            && let Ok(mut guard) = self.state.lock()
        {
            let _released = guard.release_token(&self.batch.token);
        }
    }
}

/// Bottom-up Tarjan SCC call-graph wavefront scheduler with affinity batching and RAII claims.
#[derive(Clone, Debug)]
pub struct WavefrontScheduler {
    state: Arc<Mutex<WavefrontState>>,
}

impl WavefrontScheduler {
    /// Build a scheduler from explicit function descriptors and a directed call graph
    /// (`caller -> callees`).
    #[must_use]
    pub fn from_call_graph(
        raw_items: Vec<WavefrontItem>,
        call_graph: &BTreeMap<Address, BTreeSet<Address>>,
        config: WavefrontConfig,
    ) -> Self {
        Self::from_call_graph_with_closed(
            raw_items,
            call_graph,
            config,
            &BTreeSet::new(),
            BTreeMap::new(),
        )
    }

    fn from_call_graph_with_closed(
        raw_items: Vec<WavefrontItem>,
        call_graph: &BTreeMap<Address, BTreeSet<Address>>,
        config: WavefrontConfig,
        pre_completed: &BTreeSet<Address>,
        fingerprints: BTreeMap<Address, FuncCodeFingerprint>,
    ) -> Self {
        let mut full_graph = call_graph.clone();
        let mut items = BTreeMap::new();
        let mut trivial = Vec::new();
        let mut completed = BTreeSet::new();
        let mut pending = BTreeSet::new();

        for item in raw_items {
            let _entry = full_graph.entry(item.entry).or_default();
            let is_trivial = item
                .trivial_kind
                .as_ref()
                .is_some_and(|k| *k != TrivialKind::Normal);
            if is_trivial {
                let _ins = completed.insert(item.entry);
                trivial.push(item);
            } else if pre_completed.contains(&item.entry) {
                let _ins = completed.insert(item.entry);
                let _prev = items.insert(item.entry, item);
            } else {
                let _ins = pending.insert(item.entry);
                let _prev = items.insert(item.entry, item);
            }
        }
        trivial.sort_by_key(|t| t.entry);

        let raw_sccs = tarjan_call_graph_wavefront(&full_graph);
        let mut sccs = Vec::with_capacity(raw_sccs.len());
        for comp in raw_sccs {
            let filtered: Vec<Address> =
                comp.into_iter().filter(|a| items.contains_key(a)).collect();
            if filtered.is_empty() {
                continue;
            }
            let scc_idx = sccs.len();
            for &addr in &filtered {
                if let Some(it) = items.get_mut(&addr) {
                    it.scc_index = scc_idx;
                }
            }
            sccs.push(filtered);
        }

        let state = WavefrontState {
            config,
            items,
            trivial,
            sccs,
            deps: full_graph,
            pending,
            leases: BTreeMap::new(),
            completed,
            fingerprints,
            blocked_by_spec: BTreeMap::new(),
            paused: false,
            next_token_id: 1,
        };
        Self {
            state: Arc::new(Mutex::new(state)),
        }
    }

    /// Build a scheduler directly from `view`, lifting each executable non-closed function to
    /// collect direct call edges and run [`classify_trivial_lifted`], while pre-marking
    /// `migration.status == "identical_closed"` functions as already completed.
    #[must_use]
    pub fn from_program<C: LiftCache + ?Sized>(
        view: &ProgramView,
        isa: &CompiledIsa,
        lifter: &Lifter<CompiledIsa, C>,
        config: WavefrontConfig,
    ) -> Self {
        Self::from_program_preserving_completed(view, isa, lifter, config, None)
    }

    /// Build a scheduler from `view`, preserving completed entries from `prev` whose code and
    /// contract fingerprints are unchanged (in addition to skipping `IdenticalClosed` functions).
    #[must_use]
    pub(crate) fn from_program_preserving_completed<C: LiftCache + ?Sized>(
        view: &ProgramView,
        isa: &CompiledIsa,
        lifter: &Lifter<CompiledIsa, C>,
        config: WavefrontConfig,
        prev: Option<&Self>,
    ) -> Self {
        let abi = AbiInfo::from_isa(isa, None);
        let closed_addrs = collect_identical_closed_addrs(view);
        let prev_completed = prev.map(Self::completed_fingerprints).unwrap_or_default();
        let mut raw_items = Vec::new();
        let mut call_graph: BTreeMap<Address, BTreeSet<Address>> = BTreeMap::new();
        let mut pre_completed: BTreeSet<Address> = BTreeSet::new();
        let mut fingerprints: BTreeMap<Address, FuncCodeFingerprint> = BTreeMap::new();
        let fn_entries: BTreeSet<Address> = view.functions().map(|f| f.entry).collect();

        for func in view.functions() {
            let fp = compute_func_fingerprint(view, func);
            let is_closed = closed_addrs.contains(&func.entry);
            let unchanged_completed = prev_completed
                .get(&func.entry)
                .is_some_and(|old_fp| old_fp == &fp);
            let _prev_fp = fingerprints.insert(func.entry, fp);

            let is_exec = view
                .segment_at(func.entry)
                .is_some_and(|s| s.perms.contains(Perms::EXECUTE));
            let mut callees = BTreeSet::new();
            let mut trivial_kind = None;
            let mut code_bytes = func.size.unwrap_or(64) as usize;

            if is_closed || unchanged_completed {
                let _ins = pre_completed.insert(func.entry);
            } else if is_exec && let Ok(lifted) = lift_function(lifter, view, func.entry, None) {
                code_bytes = lifted
                    .blocks
                    .values()
                    .map(|b| b.range.len() as usize)
                    .sum::<usize>()
                    .max(code_bytes);
                let tk = classify_trivial_lifted(&lifted, view, isa, &abi);
                trivial_kind = Some(tk);
                for bb in lifted.blocks.values() {
                    for edge in &bb.edges {
                        if edge.kind == CfgEdgeKind::Call
                            && let Some(tgt) = edge.target
                            && fn_entries.contains(&tgt)
                            && tgt != func.entry
                        {
                            let _ins = callees.insert(tgt);
                        }
                    }
                }
            } else if func.is_thunk {
                trivial_kind = Some(TrivialKind::PltStub { target: None });
            }

            let est_bytes = code_bytes.saturating_mul(4).max(64);
            raw_items.push(WavefrontItem {
                func_id: func.id,
                entry: func.entry,
                name: func.name.clone(),
                estimated_bytes: est_bytes,
                trivial_kind,
                scc_index: 0,
            });
            let _prev = call_graph.insert(func.entry, callees);
        }

        Self::from_call_graph_with_closed(
            raw_items,
            &call_graph,
            config,
            &pre_completed,
            fingerprints,
        )
    }

    fn completed_fingerprints(&self) -> BTreeMap<Address, FuncCodeFingerprint> {
        let Ok(st) = self.state.lock() else {
            return BTreeMap::new();
        };
        let mut out = BTreeMap::new();
        for &addr in &st.completed {
            if let Some(fp) = st.fingerprints.get(&addr) {
                let _prev = out.insert(addr, fp.clone());
            }
        }
        out
    }

    /// Update stored function names from `view` in place without resetting progress or leases.
    pub(crate) fn sync_names_from_view(&self, view: &ProgramView) -> Result<(), AgentError> {
        let mut st = self
            .state
            .lock()
            .map_err(|err| AgentError::LockPoisoned(err.to_string()))?;
        for (addr, item) in &mut st.items {
            if let Some(func) = view.function_at(*addr) {
                item.name = func.name.clone();
            }
        }
        for item in &mut st.trivial {
            if let Some(func) = view.function_at(item.entry) {
                item.name = func.name.clone();
            }
        }
        Ok(())
    }

    /// Mark `addrs` as completed (removing them from pending/blocked queues).
    pub(crate) fn mark_completed_addrs(
        &self,
        addrs: &BTreeSet<Address>,
    ) -> Result<usize, AgentError> {
        let mut st = self
            .state
            .lock()
            .map_err(|err| AgentError::LockPoisoned(err.to_string()))?;
        let mut count = 0usize;
        for &addr in addrs {
            if st.items.contains_key(&addr) {
                let _rem_p = st.pending.remove(&addr);
                let _rem_b = st.blocked_by_spec.remove(&addr);
                if st.completed.insert(addr) {
                    count += 1;
                }
            }
        }
        Ok(count)
    }

    /// Claim the next bottom-up affinity batch, returning `Ok(None)` when no ready work remains
    /// (either all done or waiting on in-flight leases).
    pub fn claim_next(&self) -> Result<Option<ClaimGuard>, AgentError> {
        let mut st = self
            .state
            .lock()
            .map_err(|err| AgentError::LockPoisoned(err.to_string()))?;
        if st.paused {
            return Ok(None);
        }
        let now = Instant::now();
        st.reap_expired(now);
        if st.pending.is_empty() {
            return Ok(None);
        }

        let max_bytes = st.config.max_batch_bytes.max(1);
        let max_funcs = st.config.max_batch_funcs.max(1);

        let mut chosen: Vec<WavefrontItem> = Vec::new();
        let mut chosen_sccs: BTreeSet<usize> = BTreeSet::new();
        let mut chosen_bytes = 0usize;

        for (scc_idx, comp) in st.sccs.iter().enumerate() {
            let scc_set: BTreeSet<Address> = comp.iter().copied().collect();
            let pending_in_scc: Vec<Address> = comp
                .iter()
                .copied()
                .filter(|a| st.pending.contains(a) && !st.blocked_by_spec.contains_key(a))
                .collect();
            if pending_in_scc.is_empty() {
                continue;
            }
            // Wait until every external callee of this SCC is completed (bottom-up order).
            if !comp.iter().all(|&a| st.is_ready(a, &scc_set)) {
                continue;
            }
            let scc_bytes: usize = pending_in_scc
                .iter()
                .filter_map(|a| st.items.get(a).map(|i| i.estimated_bytes))
                .sum();
            let would_exceed_funcs =
                !chosen.is_empty() && chosen.len() + pending_in_scc.len() > max_funcs;
            let would_exceed_bytes =
                !chosen.is_empty() && chosen_bytes.saturating_add(scc_bytes) > max_bytes;
            if would_exceed_funcs || would_exceed_bytes {
                continue;
            }
            // Add the ready SCC (if a single SCC exceeds `max_funcs`, slice deterministically).
            for addr in pending_in_scc.into_iter().take(max_funcs - chosen.len()) {
                if let Some(item) = st.items.get(&addr).cloned() {
                    chosen_bytes = chosen_bytes.saturating_add(item.estimated_bytes);
                    chosen.push(item);
                    let _ins = chosen_sccs.insert(scc_idx);
                }
            }
            if chosen.len() >= max_funcs || chosen_bytes >= max_bytes {
                break;
            }
        }

        if chosen.is_empty() {
            return Ok(None);
        }

        let token_id = st.next_token_id;
        st.next_token_id = st.next_token_id.saturating_add(1);
        let token = format!("wf-{token_id:06}");
        let entries: Vec<Address> = chosen.iter().map(|i| i.entry).collect();
        for &addr in &entries {
            let _rem = st.pending.remove(&addr);
        }
        let expires_at = now
            .checked_add(Duration::from_secs(st.config.lease_timeout_secs.max(1)))
            .unwrap_or(now);
        let _prev = st.leases.insert(
            token.clone(),
            ActiveLease {
                entries,
                expires_at,
            },
        );

        let batch = WavefrontBatch {
            token,
            scc_indices: chosen_sccs.into_iter().collect(),
            items: chosen,
            estimated_bytes: chosen_bytes,
            trivial_skipped: st.trivial.len(),
            remaining_pending: st.pending.len(),
        };
        Ok(Some(ClaimGuard {
            batch,
            state: Arc::clone(&self.state),
            settled: false,
        }))
    }

    /// Return the current counts `(pending, active_leases, completed, trivial_skipped)`.
    pub fn stats(&self) -> Result<(usize, usize, usize, usize), AgentError> {
        let mut st = self
            .state
            .lock()
            .map_err(|err| AgentError::LockPoisoned(err.to_string()))?;
        st.reap_expired(Instant::now());
        let active: usize = st.leases.values().map(|l| l.entries.len()).sum();
        Ok((
            st.pending.len(),
            active,
            st.completed.len(),
            st.trivial.len(),
        ))
    }

    /// Return a cloned list of fast-path trivial functions skipped by the scheduler.
    pub fn trivial_items(&self) -> Result<Vec<WavefrontItem>, AgentError> {
        let st = self
            .state
            .lock()
            .map_err(|err| AgentError::LockPoisoned(err.to_string()))?;
        Ok(st.trivial.clone())
    }

    /// Pause future [`Self::claim_next`] calls (used while a steward barrier runs).
    pub fn pause(&self) -> Result<(), AgentError> {
        self.state
            .lock()
            .map_err(|err| AgentError::LockPoisoned(err.to_string()))?
            .paused = true;
        Ok(())
    }

    /// Resume future [`Self::claim_next`] calls after a steward barrier completes.
    pub fn resume(&self) -> Result<(), AgentError> {
        self.state
            .lock()
            .map_err(|err| AgentError::LockPoisoned(err.to_string()))?
            .paused = false;
        Ok(())
    }

    /// Return `true` when claims are currently paused by a steward barrier.
    pub fn is_paused(&self) -> Result<bool, AgentError> {
        Ok(self
            .state
            .lock()
            .map_err(|err| AgentError::LockPoisoned(err.to_string()))?
            .paused)
    }

    /// Mark `addr` as `BlockedBySpec` (deferring future claims until unblocked).
    pub fn mark_blocked_by_spec(&self, addr: Address, fixup_id: FixupId) -> Result<(), AgentError> {
        let mut st = self
            .state
            .lock()
            .map_err(|err| AgentError::LockPoisoned(err.to_string()))?;
        let _prev = st.blocked_by_spec.insert(addr, fixup_id);
        Ok(())
    }

    /// Unblock `BlockedBySpec` entries matching `addrs` (or all when `None`), returning their
    /// [`FuncId`]s for resolution reporting.
    pub fn unblock_by_spec(
        &self,
        addrs: Option<&BTreeSet<Address>>,
    ) -> Result<Vec<FuncId>, AgentError> {
        let mut st = self
            .state
            .lock()
            .map_err(|err| AgentError::LockPoisoned(err.to_string()))?;
        let removed_addrs: Vec<Address> = match addrs {
            None => std::mem::take(&mut st.blocked_by_spec)
                .into_keys()
                .collect(),
            Some(set) => {
                let mut out = Vec::new();
                for &a in set {
                    if st.blocked_by_spec.remove(&a).is_some() {
                        out.push(a);
                    }
                }
                out
            }
        };
        let mut fids = Vec::new();
        for addr in removed_addrs {
            if let Some(item) = st.items.get(&addr) {
                fids.push(item.func_id);
                if !st.completed.contains(&addr) {
                    let _ins = st.pending.insert(addr);
                }
            }
        }
        fids.sort();
        fids.dedup();
        Ok(fids)
    }

    /// Return all currently `BlockedBySpec` `(Address, FixupId)` entries in ascending order.
    pub fn blocked_by_spec(&self) -> Result<Vec<(Address, FixupId)>, AgentError> {
        let st = self
            .state
            .lock()
            .map_err(|err| AgentError::LockPoisoned(err.to_string()))?;
        Ok(st.blocked_by_spec.iter().map(|(&a, &f)| (a, f)).collect())
    }

    /// Reopen completed or blocked functions matching `addrs` (plus all transitive callers
    /// within the scheduler's call graph) so closed-loop compilation repair can re-analyze them.
    pub fn reopen_addrs(&self, addrs: &BTreeSet<Address>) -> Result<Vec<FuncId>, AgentError> {
        let mut st = self
            .state
            .lock()
            .map_err(|err| AgentError::LockPoisoned(err.to_string()))?;
        let mut to_reopen: BTreeSet<Address> = BTreeSet::new();
        let mut queue: Vec<Address> = addrs.iter().copied().collect();
        while let Some(target) = queue.pop() {
            if !st.items.contains_key(&target) || !to_reopen.insert(target) {
                continue;
            }
            for (&caller, callees) in &st.deps {
                if callees.contains(&target) && !to_reopen.contains(&caller) {
                    queue.push(caller);
                }
            }
        }
        let mut fids = Vec::new();
        for addr in to_reopen {
            let _rem_c = st.completed.remove(&addr);
            let _rem_b = st.blocked_by_spec.remove(&addr);
            let is_leased = st.leases.values().any(|l| l.entries.contains(&addr));
            if !is_leased {
                let _ins = st.pending.insert(addr);
            }
            if let Some(item) = st.items.get(&addr) {
                fids.push(item.func_id);
            }
        }
        fids.sort();
        fids.dedup();
        Ok(fids)
    }
}

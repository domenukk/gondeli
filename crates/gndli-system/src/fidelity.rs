//! Honest execution-fidelity accounting and explicit stub-override tracking.
//!
//! Per `CONTRACT_W1` §3.3 and `dynamic_emu_jit_audit.md` §5.3, every peripheral,
//! translator, and overlay access carries an explicit [`ExecutionFidelity`] tag.
//! [`FidelityReport::valid_for_memory_corruption_poc`] returns `false` the moment **any**
//! executed path hits [`ExecutionFidelity::Stubbed`] or [`ExecutionFidelity::Unmodeled`].

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_emu::FidelityTracker;
use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

/// Single deduplicated entry inside a [`FidelityReport`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FidelityHit {
    /// Peripheral, translator, or `CALLOTHER` component name.
    pub component: String,
    /// Fidelity level observed on that access.
    pub fidelity: ExecutionFidelity,
    /// Total number of recorded invocations.
    pub count: u64,
}

/// Explicit user-configured override replacing an unmodeled MMIO range with a deterministic
/// placeholder value. Every hit is recorded at [`ExecutionFidelity::Stubbed`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StubOverride {
    /// Human-readable label recorded in [`FidelityReport`].
    pub component: String,
    /// Inclusive physical start address.
    pub start: u64,
    /// Length in bytes.
    pub size: u64,
    /// Deterministic little-endian value returned on reads (writes are ignored).
    pub read_value: u64,
    /// Rationale explaining why this stub was installed.
    pub reason: String,
}

impl StubOverride {
    /// Return `true` if `[addr, addr + len)` is completely covered by this stub override.
    #[must_use]
    pub fn covers(&self, addr: u64, len: u64) -> bool {
        if self.size == 0 || len == 0 {
            return false;
        }
        let Some(end) = self.start.checked_add(self.size) else {
            return false;
        };
        let Some(req_end) = addr.checked_add(len) else {
            return false;
        };
        addr >= self.start && req_end <= end
    }
}

/// Immutable aggregated fidelity report attached to [`crate::RunReport`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FidelityReport {
    /// Deduplicated hit counts keyed deterministically by `(component, fidelity)`.
    pub counts: BTreeMap<(String, ExecutionFidelity), u64>,
    /// Explicit stub overrides active during the run.
    pub stub_overrides: Vec<StubOverride>,
}

impl FidelityReport {
    /// Return all recorded hits sorted by `(component, fidelity)`.
    #[must_use]
    pub fn hits(&self) -> Vec<FidelityHit> {
        self.counts
            .iter()
            .map(|((component, fidelity), &count)| FidelityHit {
                component: component.clone(),
                fidelity: *fidelity,
                count,
            })
            .collect()
    }

    /// Return the total number of recorded fidelity events across all components.
    #[must_use]
    pub fn total_hits(&self) -> u64 {
        self.counts.values().copied().sum()
    }

    /// Return the recorded hit count for `(component, fidelity)`.
    #[must_use]
    pub fn count_for(&self, component: &str, fidelity: ExecutionFidelity) -> u64 {
        self.counts
            .get(&(component.to_string(), fidelity))
            .copied()
            .unwrap_or(0)
    }

    /// Return the lowest (least faithful) [`ExecutionFidelity`] observed, if any.
    #[must_use]
    pub fn worst_fidelity(&self) -> Option<ExecutionFidelity> {
        self.counts
            .iter()
            .filter(|&(_, &count)| count > 0)
            .map(|((_, f), _)| *f)
            .max()
    }

    /// Return `true` only if **no** executed path hit [`ExecutionFidelity::Stubbed`] or
    /// [`ExecutionFidelity::Unmodeled`].
    #[must_use]
    pub fn valid_for_memory_corruption_poc(&self) -> bool {
        !self.counts.iter().any(|((_, f), &count)| {
            count > 0 && matches!(f, ExecutionFidelity::Stubbed | ExecutionFidelity::Unmodeled)
        })
    }
}

/// Mutable accumulator collecting deterministic fidelity hits across a run.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FidelityRecorder {
    counts: BTreeMap<(String, ExecutionFidelity), u64>,
    stub_overrides: Vec<StubOverride>,
}

impl FidelityRecorder {
    /// Create an empty recorder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one access to `component` at `fidelity`.
    pub fn record(&mut self, component: &str, fidelity: ExecutionFidelity) {
        self.record_n(component, fidelity, 1);
    }

    /// Record `count` accesses to `component` at `fidelity`.
    pub fn record_n(&mut self, component: &str, fidelity: ExecutionFidelity, count: u64) {
        if count == 0 {
            return;
        }
        let key = (component.to_string(), fidelity);
        let entry = self.counts.entry(key).or_insert(0);
        *entry = entry.saturating_add(count);
    }

    /// Record one access using a pre-owned `(component, fidelity)` key with zero heap allocation
    /// once present in the map.
    #[inline]
    pub(crate) fn record_owned_key(&mut self, key: &(String, ExecutionFidelity)) {
        if let Some(entry) = self.counts.get_mut(key) {
            *entry = entry.saturating_add(1);
            return;
        }
        let _prev = self.counts.insert(key.clone(), 1);
    }

    /// Record an active [`StubOverride`] for inclusion in generated reports.
    pub fn add_stub_override(&mut self, stub: StubOverride) {
        self.stub_overrides.push(stub);
    }

    /// Merge another [`FidelityRecorder`] into `self`.
    pub fn merge(&mut self, other: &Self) {
        for ((comp, fid), &count) in &other.counts {
            self.record_n(comp, *fid, count);
        }
        for stub in &other.stub_overrides {
            if !self.stub_overrides.contains(stub) {
                self.stub_overrides.push(stub.clone());
            }
        }
    }

    /// Merge an emulator [`FidelityTracker`] into `self`.
    pub fn merge_emu_tracker(&mut self, tracker: &FidelityTracker) {
        for ((comp, fid), &count) in tracker.counts() {
            self.record_n(comp, *fid, count);
        }
    }

    /// Produce an immutable [`FidelityReport`].
    #[must_use]
    pub fn report(&self) -> FidelityReport {
        FidelityReport {
            counts: self.counts.clone(),
            stub_overrides: self.stub_overrides.clone(),
        }
    }

    /// Borrow the underlying counts map.
    #[must_use]
    pub const fn counts(&self) -> &BTreeMap<(String, ExecutionFidelity), u64> {
        &self.counts
    }

    /// Clear recorded counts (retaining configured stub overrides).
    pub fn clear(&mut self) {
        self.counts.clear();
    }
}

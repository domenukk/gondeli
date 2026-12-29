//! Cross-boundary DMA and `WorldGate` (`SMC`/`HVC`/`SG`) taint propagation hooks (`G23`).
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, deterministic, and snapshot-safe.
//! Tracks byte-level taint bitmasks (`u8`) across SMMU/IOMMU DMA transfers and security-state
//! crossings, recording explicit [`TaintTransferEvent`]s and optional fail-closed denials.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::time::ChipId;
use crate::trust::SecurityState;

/// Default maximum taint transfer/crossing events retained.
pub const DEFAULT_MAX_TAINT_EVENTS: usize = 4_096;

/// Maximum tracked tainted byte addresses per [`SparseTaintPlane`].
pub const MAX_TAINT_PLANE_BYTES: usize = 16 * 1024 * 1024;

/// Sparse deterministic byte-level taint bitmask map (`addr -> mask`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparseTaintPlane {
    bytes: BTreeMap<u64, u8>,
}

impl SparseTaintPlane {
    /// Create an empty taint plane.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set taint bitmask `mask` across `[addr, addr + len)` (capped at [`MAX_TAINT_PLANE_BYTES`]).
    pub fn taint_range(&mut self, addr: u64, len: u64, mask: u8) {
        if mask == 0 {
            self.clear_range(addr, len);
            return;
        }
        let capped = len.min(MAX_TAINT_PLANE_BYTES as u64);
        for i in 0..capped {
            let Some(a) = addr.checked_add(i) else {
                break;
            };
            if self.bytes.len() >= MAX_TAINT_PLANE_BYTES && !self.bytes.contains_key(&a) {
                break;
            }
            let _prev = self.bytes.insert(a, mask);
        }
    }

    /// Clear taint across `[addr, addr + len)` in `O(tracked)`.
    pub fn clear_range(&mut self, addr: u64, len: u64) {
        if len == 0 {
            return;
        }
        let end_incl = addr.saturating_add(len - 1);
        self.bytes.retain(|&a, _| a < addr || a > end_incl);
    }

    /// Return the taint mask at `addr` (`0` if untainted).
    #[must_use]
    pub fn get(&self, addr: u64) -> u8 {
        self.bytes.get(&addr).copied().unwrap_or(0)
    }

    /// Return the number of currently tainted bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Return `true` if no bytes are tainted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

/// Kind of cross-boundary taint transfer observed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TaintBoundaryKind {
    /// DMA read/write routed through an SMMU/IOMMU stream.
    DmaStream {
        /// Originating IOMMU stream identifier.
        stream_id: u32,
        /// `true` for device-to-memory write, `false` for memory-to-device read.
        is_write: bool,
    },
    /// `WorldGate` crossing (`SMC`/`HVC`/`SG`).
    WorldGate {
        /// Chip executing the gate instruction.
        chip: ChipId,
        /// Program counter of the gate instruction.
        pc: u64,
    },
    /// Cross-chip IPC mailbox or virtual Ethernet frame delivery.
    CrossNodeIpc {
        /// Logical channel or port identifier.
        channel: u32,
    },
}

/// Recorded tainted crossing across a DMA, `WorldGate`, or IPC boundary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaintTransferEvent {
    /// Monotonic event sequence number.
    pub seq: u64,
    /// Boundary kind.
    pub kind: TaintBoundaryKind,
    /// Source security domain.
    pub from_security: SecurityState,
    /// Destination security domain.
    pub to_security: SecurityState,
    /// Source address or register index.
    pub src_addr: u64,
    /// Destination address or register index.
    pub dst_addr: u64,
    /// Number of tainted bytes propagated.
    pub tainted_bytes: u64,
    /// Bitwise OR of all propagated taint masks.
    pub combined_mask: u8,
    /// `true` if the policy denied the crossing.
    pub denied: bool,
}

/// Policy controlling whether tainted transfers into higher-privilege security worlds are denied.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldGateTaintPolicy {
    /// When `true`, reject `NonSecure -> Secure|Root|Realm` transfers containing any taint.
    pub deny_ns_to_secure: bool,
    /// Optional mask restricting which taint bits trigger policy denial (`0xff` = all).
    pub watched_mask: u8,
}

impl WorldGateTaintPolicy {
    /// Policy allowing and auditing all crossings.
    #[must_use]
    pub const fn audit_only() -> Self {
        Self {
            deny_ns_to_secure: false,
            watched_mask: 0xff,
        }
    }

    /// Policy denying any tainted `NonSecure -> Secure|Root|Realm` crossing.
    #[must_use]
    pub const fn strict_world_gate() -> Self {
        Self {
            deny_ns_to_secure: true,
            watched_mask: 0xff,
        }
    }

    const fn should_deny(self, from: SecurityState, to: SecurityState, mask: u8) -> bool {
        if !self.deny_ns_to_secure || (mask & self.watched_mask) == 0 {
            return false;
        }
        matches!(from, SecurityState::NonSecure)
            && matches!(
                to,
                SecurityState::Secure | SecurityState::Root | SecurityState::Realm
            )
    }
}

/// Parameters describing a single DMA transfer for [`WorldTaintTracker::propagate_dma`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DmaTransferSpec {
    /// Originating IOMMU stream identifier.
    pub stream_id: u32,
    /// `true` for device-to-memory write, `false` for memory-to-device read.
    pub is_write: bool,
    /// Source security domain.
    pub from_security: SecurityState,
    /// Destination security domain.
    pub to_security: SecurityState,
    /// Source byte offset in `src_plane`.
    pub src_addr: u64,
    /// Destination byte offset in `dst_plane`.
    pub dst_addr: u64,
    /// Transfer length in bytes.
    pub len: u64,
}

/// Deterministic recorder and propagator for DMA and `WorldGate` taint crossings.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldTaintTracker {
    policy: WorldGateTaintPolicy,
    max_events: usize,
    next_seq: u64,
    events: Vec<TaintTransferEvent>,
}

impl Default for WorldTaintTracker {
    fn default() -> Self {
        Self::new(WorldGateTaintPolicy::audit_only())
    }
}

impl WorldTaintTracker {
    /// Construct a new tracker with `policy`.
    #[must_use]
    pub fn new(policy: WorldGateTaintPolicy) -> Self {
        Self {
            policy,
            max_events: DEFAULT_MAX_TAINT_EVENTS,
            next_seq: 0,
            events: Vec::new(),
        }
    }

    /// Propagate taint from `src_plane` to `dst_plane` according to `spec` in `O(tracked)` time.
    /// Returns `Err(event)` when denied by policy (leaving `dst_plane` intact).
    pub fn propagate_dma(
        &mut self,
        spec: DmaTransferSpec,
        src_plane: &SparseTaintPlane,
        dst_plane: &mut SparseTaintPlane,
    ) -> Result<Option<TaintTransferEvent>, TaintTransferEvent> {
        if spec.len == 0 {
            return Ok(None);
        }
        let src_end_incl = spec.src_addr.saturating_add(spec.len - 1);
        let mut combined = 0u8;
        let mut staged: Vec<(u64, u8)> = Vec::new();
        for (&a, &m) in src_plane.bytes.range(spec.src_addr..=src_end_incl) {
            if m != 0 {
                combined |= m;
                staged.push((a - spec.src_addr, m));
            }
        }
        let kind = TaintBoundaryKind::DmaStream {
            stream_id: spec.stream_id,
            is_write: spec.is_write,
        };
        let denied = self
            .policy
            .should_deny(spec.from_security, spec.to_security, combined);
        if denied {
            let ev = self.push_event(TaintTransferEvent {
                seq: 0,
                kind,
                from_security: spec.from_security,
                to_security: spec.to_security,
                src_addr: spec.src_addr,
                dst_addr: spec.dst_addr,
                tainted_bytes: staged.len() as u64,
                combined_mask: combined,
                denied: true,
            });
            return Err(ev);
        }
        dst_plane.clear_range(spec.dst_addr, spec.len);
        for (off, m) in &staged {
            if let Some(da) = spec.dst_addr.checked_add(*off) {
                dst_plane.taint_range(da, 1, *m);
            }
        }
        if staged.is_empty() {
            return Ok(None);
        }
        Ok(Some(self.push_event(TaintTransferEvent {
            seq: 0,
            kind,
            from_security: spec.from_security,
            to_security: spec.to_security,
            src_addr: spec.src_addr,
            dst_addr: spec.dst_addr,
            tainted_bytes: staged.len() as u64,
            combined_mask: combined,
            denied: false,
        })))
    }

    /// Audit (and optionally deny) a `WorldGate` (`SMC`/`HVC`/`SG`) crossing carrying `reg_masks`.
    pub fn record_world_gate(
        &mut self,
        chip: ChipId,
        pc: u64,
        from_security: SecurityState,
        to_security: SecurityState,
        reg_masks: &[(u32, u8)],
    ) -> Result<Option<TaintTransferEvent>, TaintTransferEvent> {
        let mut combined = 0u8;
        let mut count = 0u64;
        for &(_, m) in reg_masks {
            if m != 0 {
                combined |= m;
                count += 1;
            }
        }
        if count == 0 {
            return Ok(None);
        }
        let denied = self
            .policy
            .should_deny(from_security, to_security, combined);
        let ev = self.push_event(TaintTransferEvent {
            seq: 0,
            kind: TaintBoundaryKind::WorldGate { chip, pc },
            from_security,
            to_security,
            src_addr: pc,
            dst_addr: pc,
            tainted_bytes: count,
            combined_mask: combined,
            denied,
        });
        if denied { Err(ev) } else { Ok(Some(ev)) }
    }

    /// Record (and optionally deny) a generic cross-boundary DMA or IPC taint event.
    // HYGIENE: explicit boundary event descriptor arguments match `TaintTransferEvent` fields
    #[expect(clippy::too_many_arguments)]
    pub fn record_boundary_event(
        &mut self,
        kind: TaintBoundaryKind,
        from_security: SecurityState,
        to_security: SecurityState,
        src_addr: u64,
        dst_addr: u64,
        tainted_bytes: u64,
        combined_mask: u8,
    ) -> Result<TaintTransferEvent, TaintTransferEvent> {
        let denied = self
            .policy
            .should_deny(from_security, to_security, combined_mask);
        let ev = self.push_event(TaintTransferEvent {
            seq: 0,
            kind,
            from_security,
            to_security,
            src_addr,
            dst_addr,
            tainted_bytes,
            combined_mask,
            denied,
        });
        if denied { Err(ev) } else { Ok(ev) }
    }

    /// Borrow all recorded taint transfer events.
    #[must_use]
    pub fn events(&self) -> &[TaintTransferEvent] {
        &self.events
    }

    fn push_event(&mut self, mut ev: TaintTransferEvent) -> TaintTransferEvent {
        ev.seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        if self.events.len() < self.max_events {
            self.events.push(ev.clone());
        }
        ev
    }
}

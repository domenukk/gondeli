// SPDX-License-Identifier: MIT OR Apache-2.0
//! Multi-layer stateful fuzzing primitives built on `LibAFL` containers.
//!
//! Reuses `libafl::inputs::MultipartInput` and `libafl::inputs::ListInput` directly
//! for ordered multi-channel message sequences, paired with an incremental
//! prefix-keyed [`SnapshotTree`] backed by `gndli_emu::EmuSnapshot` and
//! deterministic `gndli_core::FastMap` indexing.

#![forbid(unsafe_code)]

use std::collections::VecDeque;

use gndli_core::{FastMap, new_fast_map};
use gndli_emu::{EmuExit, EmuSnapshot, Emulator};
use gndli_system::fuzz::FuzzOutcome;
use libafl::inputs::{BytesInput, HasTargetBytes, Keyed, ListInput, MultipartInput};
use serde::{Deserialize, Serialize};

use crate::config::FuzzError;

/// Default maximum number of cached checkpoints inside [`SnapshotTree`].
pub const DEFAULT_SNAPSHOT_TREE_CAP: usize = 256;

/// Logical delivery channel inside a multi-layer stateful fuzzing trace.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ChannelId {
    /// Virtualized deterministic socket peer/port identifier.
    Socket(u16),
    /// Virtualized IPC or mailbox channel identifier.
    Ipc(u16),
    /// Guest MMIO register address.
    Mmio(u64),
    /// Named custom peer channel (e.g., `"binder"`, `"hv"`).
    Custom(String),
}

/// Ordered multi-channel message sequence reusing `libafl::inputs::MultipartInput`.
pub type StatefulTrace = MultipartInput<BytesInput, ChannelId>;

/// Ordered single-channel message sequence reusing `libafl::inputs::ListInput`.
pub type MessageSequence = ListInput<BytesInput>;

/// Build a [`StatefulTrace`] from an iterator of `(ChannelId, Vec<u8>)` pairs.
#[must_use]
pub fn trace_from_messages<I>(messages: I) -> StatefulTrace
where
    I: IntoIterator<Item = (ChannelId, Vec<u8>)>,
{
    let parts = messages
        .into_iter()
        .map(|(ch, bytes)| (ch, BytesInput::new(bytes)))
        .collect();
    StatefulTrace::new(parts)
}

/// Lift a single-channel [`MessageSequence`] into a [`StatefulTrace`] on `channel`.
#[must_use]
pub fn lift_sequence(channel: ChannelId, seq: &MessageSequence) -> StatefulTrace {
    let parts = seq
        .parts()
        .iter()
        .map(|item| (channel.clone(), item.clone()))
        .collect();
    StatefulTrace::new(parts)
}

/// Collect all distinct channel indices appearing for `channel` inside `trace`.
#[must_use]
pub fn channel_indices(trace: &StatefulTrace, channel: &ChannelId) -> Vec<usize> {
    trace.with_key(channel).map(|(idx, _)| idx).collect()
}

/// Handle identifying a node inside [`SnapshotTree`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SnapshotNodeId(pub u64);

struct SnapshotNode {
    prefix_hash: [u8; 32],
    depth: usize,
    snapshot: EmuSnapshot,
}

/// Incremental prefix-keyed CoW checkpoint tree for stateful message replay.
///
/// The root node (`SnapshotNodeId(0)`) is pinned and never evicted. Non-root nodes
/// are evicted in deterministic FIFO order when `max_nodes` is reached.
pub struct SnapshotTree {
    max_nodes: usize,
    next_id: u64,
    nodes: FastMap<SnapshotNodeId, SnapshotNode>,
    by_hash: FastMap<[u8; 32], SnapshotNodeId>,
    fifo: VecDeque<SnapshotNodeId>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl core::fmt::Debug for SnapshotTree {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SnapshotTree")
            .field("len", &self.nodes.len())
            .field("max_nodes", &self.max_nodes)
            .field("hits", &self.hits)
            .field("misses", &self.misses)
            .field("evictions", &self.evictions)
            .finish()
    }
}

impl SnapshotTree {
    /// Create a new checkpoint tree rooted at `root_snapshot` with capacity `max_nodes >= 1`.
    #[must_use]
    pub fn new(root_snapshot: EmuSnapshot, max_nodes: usize) -> Self {
        let root_hash = *blake3::hash(b"GNDLI-SNAPTREE-ROOT-V1").as_bytes();
        let root_id = SnapshotNodeId(0);
        let mut nodes = new_fast_map();
        let mut by_hash = new_fast_map();
        let _prev_node = nodes.insert(
            root_id,
            SnapshotNode {
                prefix_hash: root_hash,
                depth: 0,
                snapshot: root_snapshot,
            },
        );
        let _prev_hash = by_hash.insert(root_hash, root_id);
        Self {
            max_nodes: max_nodes.max(1),
            next_id: 1,
            nodes,
            by_hash,
            fifo: VecDeque::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    /// Return the pinned root node identifier.
    #[must_use]
    pub const fn root(&self) -> SnapshotNodeId {
        SnapshotNodeId(0)
    }

    /// Return the number of stored snapshots (including the root).
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Return `true` if no snapshots exist (always `false` since root is pinned).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Total non-root prefix lookups that hit a cached checkpoint.
    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Total message steps that missed the cache and required replay.
    #[must_use]
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Total non-root checkpoints evicted due to `max_nodes`.
    #[must_use]
    pub const fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Return the prefix digest of `id`, or `None` if evicted.
    #[must_use]
    pub fn prefix_hash(&self, id: SnapshotNodeId) -> Option<[u8; 32]> {
        self.nodes.get(&id).map(|n| n.prefix_hash)
    }

    /// Return the deepest cached checkpoint matching `prefix_hashes`, plus how many
    /// leading messages it covers (`0` means only the root matched).
    pub fn longest_prefix(&mut self, prefix_hashes: &[[u8; 32]]) -> (SnapshotNodeId, usize) {
        let mut best_id = self.root();
        let mut best_len = 0usize;
        for (idx, h) in prefix_hashes.iter().enumerate() {
            if let Some(&nid) = self.by_hash.get(h) {
                best_id = nid;
                best_len = idx + 1;
            }
        }
        if best_len > 0 {
            self.hits = self.hits.saturating_add(1);
        }
        self.misses = self
            .misses
            .saturating_add(prefix_hashes.len().saturating_sub(best_len) as u64);
        (best_id, best_len)
    }

    /// Insert a checkpoint reached after `prefix_hash` at `depth` (`>= 1`).
    pub fn insert(
        &mut self,
        prefix_hash: [u8; 32],
        depth: usize,
        snapshot: EmuSnapshot,
    ) -> SnapshotNodeId {
        if let Some(&existing) = self.by_hash.get(&prefix_hash) {
            return existing;
        }
        if self.max_nodes <= 1 {
            return self.root();
        }
        while self.nodes.len() >= self.max_nodes {
            let Some(victim) = self.fifo.pop_front() else {
                break;
            };
            if let Some(removed) = self.nodes.remove(&victim) {
                let _ = self.by_hash.remove(&removed.prefix_hash); // HYGIENE: remove matching hash index entry
                self.evictions = self.evictions.saturating_add(1);
            }
        }
        let id = SnapshotNodeId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        let _prev_node = self.nodes.insert(
            id,
            SnapshotNode {
                prefix_hash,
                depth,
                snapshot,
            },
        );
        let _prev_hash = self.by_hash.insert(prefix_hash, id);
        self.fifo.push_back(id);
        id
    }

    /// Restore `id`'s snapshot into `emu`. Returns `false` if `id` was evicted.
    #[must_use]
    pub fn restore_into(&self, id: SnapshotNodeId, emu: &mut Emulator) -> bool {
        let Some(node) = self.nodes.get(&id) else {
            return false;
        };
        emu.restore(&node.snapshot);
        true
    }

    /// Return the depth (number of messages applied) of `id`.
    #[must_use]
    pub fn depth(&self, id: SnapshotNodeId) -> Option<usize> {
        self.nodes.get(&id).map(|n| n.depth)
    }
}

/// Summary of replaying one [`StatefulTrace`] through [`StatefulHarness`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatefulRunStats {
    /// Total messages present in the trace.
    pub total_messages: usize,
    /// Leading messages skipped via a cached [`SnapshotTree`] prefix.
    pub prefix_skipped: usize,
    /// Remaining messages actually executed during this run.
    pub messages_executed: usize,
    /// Zero-based index of the message that triggered a crash/sanitizer trap, if any.
    pub crashed_at_step: Option<usize>,
    /// Final execution outcome.
    pub outcome: FuzzOutcome,
    /// Current number of snapshots cached in the tree after this run.
    pub tree_nodes: usize,
}

/// Incremental multi-channel stateful fuzzing driver over [`Emulator`] and [`SnapshotTree`].
#[derive(Debug)]
pub struct StatefulHarness {
    tree: SnapshotTree,
    step_budget_per_msg: u64,
    checkpoint_every: usize,
}

impl StatefulHarness {
    /// Capture `emu`'s current state as the root checkpoint.
    pub fn new(
        emu: &mut Emulator,
        max_nodes: usize,
        step_budget_per_msg: u64,
        checkpoint_every: usize,
    ) -> Self {
        let root = emu.snapshot();
        Self {
            tree: SnapshotTree::new(root, max_nodes),
            step_budget_per_msg: step_budget_per_msg.max(1),
            checkpoint_every: checkpoint_every.max(1),
        }
    }

    /// Borrow the underlying [`SnapshotTree`].
    #[must_use]
    pub const fn tree(&self) -> &SnapshotTree {
        &self.tree
    }

    /// Replay `trace` from the deepest cached prefix checkpoint, invoking `deliver`
    /// for each uncached `(channel, payload)` message and stepping `emu`.
    pub fn replay<F>(
        &mut self,
        emu: &mut Emulator,
        trace: &StatefulTrace,
        mut deliver: F,
    ) -> Result<StatefulRunStats, FuzzError>
    where
        F: FnMut(&mut Emulator, &ChannelId, &[u8]) -> Result<(), FuzzError>,
    {
        let root_hash = self
            .tree
            .prefix_hash(self.tree.root())
            .ok_or_else(|| FuzzError::Stateful("root snapshot missing".to_string()))?;
        let mut prefix_hashes = Vec::with_capacity(trace.len());
        let mut cur_hash = root_hash;
        for (channel, input) in trace.parts() {
            let bytes = input.target_bytes();
            cur_hash = chain_message_hash(&cur_hash, channel, bytes.as_ref());
            prefix_hashes.push(cur_hash);
        }

        let (start_id, skip) = self.tree.longest_prefix(&prefix_hashes);
        if !self.tree.restore_into(start_id, emu) {
            return Err(FuzzError::Stateful(
                "failed to restore cached snapshot".to_string(),
            ));
        }

        let mut executed = 0usize;
        let mut last_outcome = FuzzOutcome::Ok;
        for (idx, (channel, input)) in trace.parts().iter().enumerate().skip(skip) {
            let bytes = input.target_bytes();
            emu.cpu_mut().halted = false;
            deliver(emu, channel, bytes.as_ref())?;
            let exit = emu.run(self.step_budget_per_msg);
            executed += 1;
            last_outcome = classify_emu_exit(exit);
            if matches!(
                last_outcome,
                FuzzOutcome::Crash { .. } | FuzzOutcome::Sanitizer { .. }
            ) {
                return Ok(StatefulRunStats {
                    total_messages: trace.len(),
                    prefix_skipped: skip,
                    messages_executed: executed,
                    crashed_at_step: Some(idx),
                    outcome: last_outcome,
                    tree_nodes: self.tree.len(),
                });
            }
            if (idx + 1) % self.checkpoint_every == 0 {
                let snap = emu.snapshot();
                let _ = self.tree.insert(prefix_hashes[idx], idx + 1, snap); // HYGIENE: node handle unused during sequential replay
            }
        }

        Ok(StatefulRunStats {
            total_messages: trace.len(),
            prefix_skipped: skip,
            messages_executed: executed,
            crashed_at_step: None,
            outcome: last_outcome,
            tree_nodes: self.tree.len(),
        })
    }
}

fn chain_message_hash(prev: &[u8; 32], channel: &ChannelId, payload: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    let _ = hasher.update(prev); // HYGIENE: blake3::Hasher::update returns &mut Self
    match channel {
        ChannelId::Socket(port) => {
            let _ = hasher.update(&[1]); // HYGIENE: tag discriminant
            let _ = hasher.update(&port.to_le_bytes()); // HYGIENE: port bytes
        }
        ChannelId::Ipc(id) => {
            let _ = hasher.update(&[2]); // HYGIENE: tag discriminant
            let _ = hasher.update(&id.to_le_bytes()); // HYGIENE: id bytes
        }
        ChannelId::Mmio(addr) => {
            let _ = hasher.update(&[3]); // HYGIENE: tag discriminant
            let _ = hasher.update(&addr.to_le_bytes()); // HYGIENE: addr bytes
        }
        ChannelId::Custom(name) => {
            let _ = hasher.update(&[4]); // HYGIENE: tag discriminant
            let _ = hasher.update(&(name.len() as u64).to_le_bytes()); // HYGIENE: name len
            let _ = hasher.update(name.as_bytes()); // HYGIENE: name bytes
        }
    }
    let _ = hasher.update(&(payload.len() as u64).to_le_bytes()); // HYGIENE: payload len
    let _ = hasher.update(payload); // HYGIENE: payload bytes
    *hasher.finalize().as_bytes()
}

/// Map `gndli_emu::EmuExit` onto `gndli_system::fuzz::FuzzOutcome`.
#[must_use]
pub fn classify_emu_exit(exit: EmuExit) -> FuzzOutcome {
    match exit {
        EmuExit::SyscallExit(_) | EmuExit::SelfModifyingCode { .. } => FuzzOutcome::Ok,
        EmuExit::Halted | EmuExit::Breakpoint(_) => FuzzOutcome::Halted,
        EmuExit::StepLimit => FuzzOutcome::Timeout,
        EmuExit::SanitizerTrap { kind, addr, detail } => FuzzOutcome::Sanitizer {
            kind,
            addr: addr.offset,
            detail,
        },
        EmuExit::UnmodeledOp { name, addr, .. } => FuzzOutcome::Unmodeled {
            detail: format!("unmodeled userop `{name}` at {addr}"),
        },
        EmuExit::MemFault { addr, kind } => FuzzOutcome::Crash {
            addr: addr.offset,
            detail: format!("memory fault ({kind})"),
        },
        EmuExit::DivideByZero { addr } => FuzzOutcome::Crash {
            addr: addr.offset,
            detail: "divide by zero".to_string(),
        },
        EmuExit::DecodeError { addr, msg } => FuzzOutcome::Crash {
            addr: addr.offset,
            detail: format!("decode error: {msg}"),
        },
        EmuExit::HostTrap(detail) => FuzzOutcome::Crash { addr: 0, detail },
        EmuExit::Watchpoint { addr, is_write } => FuzzOutcome::Crash {
            addr: addr.offset,
            detail: format!("{} watchpoint", if is_write { "write" } else { "read" }),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multipart_and_list_input_helpers() {
        let seq = MessageSequence::new(vec![
            BytesInput::new(b"hi".to_vec()),
            BytesInput::new(b"go".to_vec()),
        ]);
        let trace = lift_sequence(ChannelId::Socket(8080), &seq);
        assert_eq!(trace.len(), 2);
        assert_eq!(
            channel_indices(&trace, &ChannelId::Socket(8080)),
            vec![0, 1]
        );
        assert!(channel_indices(&trace, &ChannelId::Ipc(1)).is_empty());

        let multi = trace_from_messages([
            (ChannelId::Ipc(1), vec![1, 2]),
            (ChannelId::Mmio(0x1000), vec![3]),
            (ChannelId::Ipc(1), vec![4, 5]),
        ]);
        assert_eq!(channel_indices(&multi, &ChannelId::Ipc(1)), vec![0, 2]);
        assert_eq!(channel_indices(&multi, &ChannelId::Mmio(0x1000)), vec![1]);
    }
}

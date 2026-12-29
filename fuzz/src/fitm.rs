// SPDX-License-Identifier: MIT OR Apache-2.0
//! `FitM` N-peer alternating-generation stateful fuzzing, `LastEntryMutator` /
//! `RandomEntryMutator` sequence mutation, opt-in `Fuzztruction-Net` fault injection,
//! and cold-start full-chain crash replay.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_emu::{EmuSnapshot, Emulator};
use gndli_system::fuzz::FuzzOutcome;
use libafl::inputs::{BytesInput, HasTargetBytes, LastEntryMutator, ListInput, RandomEntryMutator};
use libafl::mutators::{
    HavocScheduledMutator, MutationResult, Mutator, havoc_mutations_no_crossover,
};
use libafl::state::{HasMaxSize, HasRand};
use libafl_bolts::rands::{Rand, StdRand};
use serde::{Deserialize, Serialize};

use crate::config::{DEFAULT_SEED, FuzzError};
use crate::stateful::{
    ChannelId, MessageSequence, StatefulHarness, StatefulTrace, classify_emu_exit,
    trace_from_messages,
};

/// Logical peer transport kind supported by [`FitmEngine`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum PeerKind {
    /// Deterministic loopback/virtualized socket peer.
    Socket(u16),
    /// Deterministic IPC/mailbox peer.
    Ipc(u16),
    /// Coprocessor chip channel.
    Coproc(u16),
    /// Hypervisor / trust-domain trap channel.
    Hypervisor(String),
    /// Direct MMIO register aperture.
    Mmio(u64),
}

impl PeerKind {
    /// Convert this peer kind into a [`ChannelId`] for [`StatefulTrace`].
    #[must_use]
    pub fn to_channel_id(&self) -> ChannelId {
        match self {
            Self::Socket(p) => ChannelId::Socket(*p),
            Self::Ipc(id) => ChannelId::Ipc(*id),
            Self::Coproc(id) => ChannelId::Custom(format!("coproc:{id}")),
            Self::Hypervisor(name) => ChannelId::Custom(format!("hv:{name}")),
            Self::Mmio(addr) => ChannelId::Mmio(*addr),
        }
    }
}

/// Definition of one peer participating in a `FitM` alternating-generation session.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerSpec {
    /// Unique deterministic peer identifier.
    pub id: String,
    /// Underlying channel transport kind.
    pub kind: PeerKind,
    /// Initial seed messages emitted by this peer.
    #[serde(default)]
    pub initial_messages: Vec<Vec<u8>>,
}

/// Opt-in `Fuzztruction-Net`-style deterministic fault-injection configuration.
///
/// Strictly a no-op when `enabled == false` or `rate_bps == 0`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct FaultInjectionConfig {
    /// Enable fault injection over emitted peer messages (default `false`).
    pub enabled: bool,
    /// Per-message fault probability in basis points (`0..=10_000`; default `0`).
    pub rate_bps: u16,
    /// Deterministic PRNG seed for fault selection.
    pub seed: u64,
    /// Hard upper bound on faults injected into a single trace (default `4`).
    pub max_faults_per_trace: usize,
}

impl Default for FaultInjectionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            rate_bps: 0,
            seed: DEFAULT_SEED ^ 0xa5a5_5a5a_f00d_beef,
            max_faults_per_trace: 4,
        }
    }
}

/// Single deterministic fault injected into a [`StatefulTrace`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "fault", rename_all = "snake_case")]
pub enum FaultKind {
    /// Flip one bit inside the message payload.
    BitFlip {
        /// Zero-based byte offset.
        offset: usize,
        /// Zero-based bit index (`0..8`).
        bit: u8,
    },
    /// Truncate the message payload to `new_len` bytes.
    Truncate {
        /// New truncated length.
        new_len: usize,
    },
    /// Drop the message entirely.
    Drop,
    /// Duplicate the message immediately after itself.
    Duplicate,
    /// Swap this message with the immediately following message.
    SwapAdjacent,
}

/// Audit entry recording one fault applied to a trace step.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InjectedFault {
    /// Zero-based step index in the trace.
    pub step: usize,
    /// Target channel display label.
    pub channel: String,
    /// Fault transformation applied.
    pub kind: FaultKind,
}

/// Apply opt-in deterministic `Fuzztruction-Net` faults to `trace`.
///
/// Returns an unmodified clone of `trace` and an empty fault list when `cfg.enabled == false`
/// or `cfg.rate_bps == 0` or `cfg.max_faults_per_trace == 0`.
#[must_use]
pub fn apply_fuzztruction_faults(
    trace: &StatefulTrace,
    cfg: &FaultInjectionConfig,
) -> (StatefulTrace, Vec<InjectedFault>) {
    if !cfg.enabled
        || cfg.rate_bps == 0
        || cfg.max_faults_per_trace == 0
        || trace.parts().is_empty()
    {
        return (trace.clone(), Vec::new());
    }
    let rate = u64::from(cfg.rate_bps.min(10_000));
    let mut rng = StdRand::with_seed(cfg.seed);
    let mut msgs: Vec<(ChannelId, Vec<u8>)> = trace
        .parts()
        .iter()
        .map(|(ch, inp)| {
            let bytes = inp.target_bytes();
            let raw: &[u8] = bytes.as_ref();
            (ch.clone(), raw.to_vec())
        })
        .collect();
    let mut faults = Vec::new();
    let mut out: Vec<(ChannelId, Vec<u8>)> = Vec::with_capacity(msgs.len());

    let mut i = 0usize;
    while i < msgs.len() {
        let (ch, mut payload) = msgs[i].clone();
        let should_fault = faults.len() < cfg.max_faults_per_trace && (rng.next() % 10_000) < rate;
        if !should_fault {
            out.push((ch, payload));
            i += 1;
            continue;
        }
        let ch_label = format!("{ch:?}");
        match rng.next() % 5 {
            0 if !payload.is_empty() => {
                let offset = (rng.next() as usize) % payload.len();
                let bit = (rng.next() & 7) as u8;
                payload[offset] ^= 1u8 << bit;
                faults.push(InjectedFault {
                    step: i,
                    channel: ch_label,
                    kind: FaultKind::BitFlip { offset, bit },
                });
                out.push((ch, payload));
            }
            1 if payload.len() > 1 => {
                let new_len = (rng.next() as usize) % payload.len();
                payload.truncate(new_len);
                faults.push(InjectedFault {
                    step: i,
                    channel: ch_label,
                    kind: FaultKind::Truncate { new_len },
                });
                out.push((ch, payload));
            }
            2 => {
                faults.push(InjectedFault {
                    step: i,
                    channel: ch_label,
                    kind: FaultKind::Drop,
                });
            }
            3 => {
                faults.push(InjectedFault {
                    step: i,
                    channel: ch_label,
                    kind: FaultKind::Duplicate,
                });
                out.push((ch.clone(), payload.clone()));
                out.push((ch, payload));
            }
            4 if i + 1 < msgs.len() => {
                let next_msg = msgs[i + 1].clone();
                msgs[i + 1] = (ch, payload);
                faults.push(InjectedFault {
                    step: i,
                    channel: ch_label,
                    kind: FaultKind::SwapAdjacent,
                });
                out.push(next_msg);
            }
            _ => {
                out.push((ch, payload));
            }
        }
        i += 1;
    }

    (trace_from_messages(out), faults)
}

/// Minimal state implementing `HasRand` + `HasMaxSize` to invoke `LibAFL`'s
/// `LastEntryMutator` and `RandomEntryMutator` deterministically.
struct MiniMutState {
    rand: StdRand,
    max_size: usize,
}

impl HasRand for MiniMutState {
    type Rand = StdRand;

    fn rand(&self) -> &Self::Rand {
        &self.rand
    }

    fn rand_mut(&mut self) -> &mut Self::Rand {
        &mut self.rand
    }
}

impl HasMaxSize for MiniMutState {
    fn max_size(&self) -> usize {
        self.max_size
    }

    fn set_max_size(&mut self, max_size: usize) {
        self.max_size = max_size;
    }
}

/// Mutate only the final entry of `seq` using `LibAFL`'s [`LastEntryMutator`] over `havoc_mutations`.
pub fn mutate_last_entry(
    seq: &mut MessageSequence,
    seed: u64,
    max_size: usize,
) -> Result<bool, FuzzError> {
    if seq.parts().is_empty() {
        return Ok(false);
    }
    let mut state = MiniMutState {
        rand: StdRand::with_seed(seed),
        max_size: max_size.max(1),
    };
    let mut mutator =
        LastEntryMutator::new(HavocScheduledMutator::new(havoc_mutations_no_crossover()));
    let res = mutator.mutate(&mut state, seq)?;
    Ok(matches!(res, MutationResult::Mutated))
}

/// Mutate a random entry of `seq` using `LibAFL`'s [`RandomEntryMutator`] over `havoc_mutations`.
pub fn mutate_random_entry(
    seq: &mut MessageSequence,
    seed: u64,
    max_size: usize,
) -> Result<bool, FuzzError> {
    if seq.parts().is_empty() {
        return Ok(false);
    }
    let mut state = MiniMutState {
        rand: StdRand::with_seed(seed),
        max_size: max_size.max(1),
    };
    let mut mutator =
        RandomEntryMutator::new(HavocScheduledMutator::new(havoc_mutations_no_crossover()));
    let res = mutator.mutate(&mut state, seq)?;
    Ok(matches!(res, MutationResult::Mutated))
}

/// Configuration for [`FitmEngine`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct FitmConfig {
    /// Ordered participating peers (`>= 1`).
    pub peers: Vec<PeerSpec>,
    /// Maximum alternating-generation turns (default `64`).
    pub max_turns: usize,
    /// Maximum bytes per individual message payload (default `1_024`).
    pub max_msg_bytes: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// When `true`, mutate only the active peer's latest message via [`LastEntryMutator`];
    /// otherwise use [`RandomEntryMutator`].
    pub mutate_last_only: bool,
    /// Opt-in `Fuzztruction-Net` fault injection configuration.
    pub faults: FaultInjectionConfig,
}

impl Default for FitmConfig {
    fn default() -> Self {
        Self {
            peers: Vec::new(),
            max_turns: 64,
            max_msg_bytes: 1_024,
            seed: DEFAULT_SEED,
            mutate_last_only: true,
            faults: FaultInjectionConfig::default(),
        }
    }
}

/// Per-turn summary emitted by [`FitmEngine::step_turn`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitmTurnReport {
    /// Zero-based turn index.
    pub turn: usize,
    /// Peer whose message sequence was mutated during this turn.
    pub active_peer: String,
    /// Total interleaved messages replayed.
    pub trace_len: usize,
    /// Leading messages skipped by [`crate::stateful::SnapshotTree`] during replay.
    pub prefix_skipped: usize,
    /// Number of `Fuzztruction-Net` faults injected on this turn.
    pub faults_applied: usize,
    /// Execution outcome.
    pub outcome: FuzzOutcome,
    /// Zero-based message index where a crash occurred, if any.
    pub crashed_at_step: Option<usize>,
}

/// Serializable representation of a multi-peer trace for CLI JSON import/export.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceFrame {
    /// Target channel.
    pub channel: ChannelId,
    /// Raw payload bytes.
    pub bytes: Vec<u8>,
}

/// Deterministic `FitM` N-peer alternating-generation fuzzing engine.
#[derive(Clone, Debug)]
pub struct FitmEngine {
    cfg: FitmConfig,
    peer_order: Vec<String>,
    peer_channels: BTreeMap<String, ChannelId>,
    sequences: BTreeMap<String, MessageSequence>,
    turn: usize,
}

impl FitmEngine {
    /// Create a new [`FitmEngine`] from `cfg`.
    pub fn new(cfg: FitmConfig) -> Result<Self, FuzzError> {
        if cfg.peers.is_empty() {
            return Err(FuzzError::Config(
                "FitmConfig requires at least one peer".to_string(),
            ));
        }
        let mut peer_order = Vec::with_capacity(cfg.peers.len());
        let mut peer_channels = BTreeMap::new();
        let mut sequences = BTreeMap::new();
        for p in &cfg.peers {
            if p.id.trim().is_empty() {
                return Err(FuzzError::Config("peer id must not be empty".to_string()));
            }
            if peer_channels.contains_key(&p.id) {
                return Err(FuzzError::Config(format!("duplicate peer id `{}`", p.id)));
            }
            peer_order.push(p.id.clone());
            let _c = peer_channels.insert(p.id.clone(), p.kind.to_channel_id());
            let init: Vec<BytesInput> = if p.initial_messages.is_empty() {
                vec![BytesInput::new(vec![0u8; 4])]
            } else {
                p.initial_messages
                    .iter()
                    .map(|m| BytesInput::new(m.clone()))
                    .collect()
            };
            let _s = sequences.insert(p.id.clone(), ListInput::new(init));
        }
        Ok(Self {
            cfg,
            peer_order,
            peer_channels,
            sequences,
            turn: 0,
        })
    }

    /// Build the current round-robin interleaved [`StatefulTrace`] across all N peers.
    #[must_use]
    pub fn interleaved_trace(&self) -> StatefulTrace {
        let max_len = self
            .sequences
            .values()
            .map(|s| s.parts().len())
            .max()
            .unwrap_or(0);
        let mut out = Vec::new();
        for slot in 0..max_len {
            for pid in &self.peer_order {
                if let (Some(ch), Some(seq)) =
                    (self.peer_channels.get(pid), self.sequences.get(pid))
                    && let Some(msg) = seq.parts().get(slot)
                {
                    let bytes = msg.target_bytes();
                    let raw: &[u8] = bytes.as_ref();
                    out.push((ch.clone(), raw.to_vec()));
                }
            }
        }
        trace_from_messages(out)
    }

    /// Advance one alternating-generation turn: mutate the next peer's sequence (using
    /// [`LastEntryMutator`] or [`RandomEntryMutator`]), interleave, apply optional faults,
    /// and replay via `harness`.
    pub fn step_turn<F>(
        &mut self,
        harness: &mut StatefulHarness,
        emu: &mut Emulator,
        deliver: F,
    ) -> Result<(FitmTurnReport, StatefulTrace), FuzzError>
    where
        F: FnMut(&mut Emulator, &ChannelId, &[u8]) -> Result<(), FuzzError>,
    {
        let turn = self.turn;
        let active_peer = self.peer_order[turn % self.peer_order.len()].clone();
        let turn_seed = self
            .cfg
            .seed
            .wrapping_add((turn as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        if let Some(seq) = self.sequences.get_mut(&active_peer) {
            let _mutated = if self.cfg.mutate_last_only {
                mutate_last_entry(seq, turn_seed, self.cfg.max_msg_bytes)?
            } else {
                mutate_random_entry(seq, turn_seed, self.cfg.max_msg_bytes)?
            };
        }
        let base_trace = self.interleaved_trace();
        let mut fault_cfg = self.cfg.faults.clone();
        fault_cfg.seed = fault_cfg.seed.wrapping_add(turn as u64);
        let (trace, faults) = apply_fuzztruction_faults(&base_trace, &fault_cfg);
        let stats = harness.replay(emu, &trace, deliver)?;
        self.turn = self.turn.saturating_add(1);
        let report = FitmTurnReport {
            turn,
            active_peer,
            trace_len: stats.total_messages,
            prefix_skipped: stats.prefix_skipped,
            faults_applied: faults.len(),
            outcome: stats.outcome,
            crashed_at_step: stats.crashed_at_step,
        };
        Ok((report, trace))
    }
}

/// Result of [`cold_start_replay_trace`] (no intermediate snapshot-tree shortcuts).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColdReplayReport {
    /// Total messages in the trace.
    pub total_messages: usize,
    /// Messages actually executed from the cold root snapshot.
    pub messages_executed: usize,
    /// `true` iff a crash or sanitizer outcome occurred during cold-start replay.
    pub reproduced: bool,
    /// Zero-based step where the crash occurred, if reproduced.
    pub crashed_at_step: Option<usize>,
    /// Final execution outcome.
    pub outcome: FuzzOutcome,
    /// Canonical lowercase hex BLAKE3 digest over `(channel, payload)` frames.
    pub trace_blake3: String,
}

/// Replay `trace` strictly from the cold `root_snap` with zero intermediate `SnapshotTree`
/// prefix skipping to prove full-chain crash reproducibility from scratch.
pub fn cold_start_replay_trace<F>(
    root_snap: &EmuSnapshot,
    emu: &mut Emulator,
    trace: &StatefulTrace,
    step_budget_per_msg: u64,
    mut deliver: F,
) -> Result<ColdReplayReport, FuzzError>
where
    F: FnMut(&mut Emulator, &ChannelId, &[u8]) -> Result<(), FuzzError>,
{
    emu.restore(root_snap);
    let mut hasher = blake3::Hasher::new();
    let mut executed = 0usize;
    let mut last_outcome = FuzzOutcome::Ok;
    let mut crashed_at = None;
    let budget = step_budget_per_msg.max(1);

    for (idx, (ch, inp)) in trace.parts().iter().enumerate() {
        let bytes = inp.target_bytes();
        let raw: &[u8] = bytes.as_ref();
        let ch_s = format!("{ch:?}");
        let _h1 = hasher.update(&(ch_s.len() as u64).to_le_bytes());
        let _h2 = hasher.update(ch_s.as_bytes());
        let _h3 = hasher.update(&(raw.len() as u64).to_le_bytes());
        let _h4 = hasher.update(raw);

        emu.cpu_mut().halted = false;
        deliver(emu, ch, raw)?;
        let exit = emu.run(budget);
        executed += 1;
        last_outcome = classify_emu_exit(exit);
        if matches!(
            last_outcome,
            FuzzOutcome::Crash { .. } | FuzzOutcome::Sanitizer { .. }
        ) {
            crashed_at = Some(idx);
            break;
        }
    }

    Ok(ColdReplayReport {
        total_messages: trace.len(),
        messages_executed: executed,
        reproduced: crashed_at.is_some(),
        crashed_at_step: crashed_at,
        outcome: last_outcome,
        trace_blake3: hasher.finalize().to_hex().to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fault_injection_is_noop_when_disabled_and_deterministic_when_enabled() {
        let trace = trace_from_messages([
            (ChannelId::Socket(80), b"GET / HTTP/1.1".to_vec()),
            (ChannelId::Ipc(1), b"PING".to_vec()),
            (ChannelId::Custom("hv:0".into()), b"SMC".to_vec()),
        ]);
        let off = FaultInjectionConfig::default();
        let (same, faults) = apply_fuzztruction_faults(&trace, &off);
        assert!(faults.is_empty());
        assert_eq!(same.len(), 3);

        let on = FaultInjectionConfig {
            enabled: true,
            rate_bps: 10_000,
            seed: 42,
            max_faults_per_trace: 2,
        };
        let (t1, f1) = apply_fuzztruction_faults(&trace, &on);
        let (t2, f2) = apply_fuzztruction_faults(&trace, &on);
        assert!(!f1.is_empty() && f1.len() <= 2);
        assert_eq!(f1, f2);
        assert_eq!(t1.len(), t2.len());
    }

    #[test]
    fn last_and_random_entry_mutators_respect_boundaries() {
        let mut seq = MessageSequence::new(vec![
            BytesInput::new(b"FIRST_FIXED".to_vec()),
            BytesInput::new(b"SECOND".to_vec()),
        ]);
        let _m = mutate_last_entry(&mut seq, 7, 64).expect("last");
        let first = seq.parts()[0].target_bytes();
        let first_slice: &[u8] = first.as_ref();
        assert_eq!(first_slice, b"FIRST_FIXED");
        let _m2 = mutate_random_entry(&mut seq, 9, 64).expect("rand");
        assert_eq!(seq.parts().len(), 2);
    }

    #[test]
    fn fitm_engine_interleaves_n_peers_deterministically() {
        let cfg = FitmConfig {
            peers: vec![
                PeerSpec {
                    id: "net".into(),
                    kind: PeerKind::Socket(443),
                    initial_messages: vec![b"hi".to_vec(), b"go".to_vec()],
                },
                PeerSpec {
                    id: "cp".into(),
                    kind: PeerKind::Coproc(1),
                    initial_messages: vec![b"ack".to_vec()],
                },
                PeerSpec {
                    id: "hv".into(),
                    kind: PeerKind::Hypervisor("el2".into()),
                    initial_messages: vec![b"trap".to_vec()],
                },
            ],
            ..FitmConfig::default()
        };
        let eng = FitmEngine::new(cfg).expect("fitm");
        let trace = eng.interleaved_trace();
        assert_eq!(trace.len(), 4);
        assert_eq!(trace.parts()[0].0, ChannelId::Socket(443));
        assert_eq!(trace.parts()[1].0, ChannelId::Custom("coproc:1".into()));
        assert_eq!(trace.parts()[2].0, ChannelId::Custom("hv:el2".into()));
        assert_eq!(trace.parts()[3].0, ChannelId::Socket(443));
    }
}

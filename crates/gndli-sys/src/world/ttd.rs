// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic checkpoint + replay time-travel debugging session over [`WorldRuntime`].

#![forbid(unsafe_code)]

use crate::error::SysError;
use crate::time::SimTime;

use super::snapshot::WorldSnapshot;
use super::{WorldExit, WorldRunReport, WorldRuntime};

#[derive(Clone, Debug)]
struct WorldCheckpoint {
    quantum: u64,
    snapshot: WorldSnapshot,
}

/// Deterministic checkpoint + replay time-travel debugging session over a [`WorldRuntime`].
#[derive(Clone, Debug)]
pub struct WorldTtdSession {
    checkpoint_interval: u64,
    quantum_ps: u128,
    min_time: SimTime,
    max_time: SimTime,
    current_time: SimTime,
    current_quantum: u64,
    max_quantum: u64,
    checkpoints: Vec<WorldCheckpoint>,
}

impl WorldTtdSession {
    /// Start a new world TTD session anchored at `world`'s current state.
    pub fn new(
        world: &mut WorldRuntime,
        checkpoint_interval_quanta: u64,
    ) -> Result<Self, SysError> {
        if !world.ttd_supported() {
            return Err(SysError::InvalidConfig(
                "world does not support deterministic TTD".to_string(),
            ));
        }
        let quantum_ps = world.time().quantum_ps().max(1);
        let start = world.time().now();
        let snap = world.snapshot()?;
        Ok(Self {
            checkpoint_interval: checkpoint_interval_quanta.max(1),
            quantum_ps,
            min_time: start,
            max_time: start,
            current_time: start,
            current_quantum: 0,
            max_quantum: 0,
            checkpoints: vec![WorldCheckpoint {
                quantum: 0,
                snapshot: snap,
            }],
        })
    }

    /// Return earliest recorded [`SimTime`].
    #[must_use]
    pub const fn min_time(&self) -> SimTime {
        self.min_time
    }

    /// Return latest recorded [`SimTime`].
    #[must_use]
    pub const fn max_time(&self) -> SimTime {
        self.max_time
    }

    /// Return current cursor [`SimTime`].
    #[must_use]
    pub const fn current_time(&self) -> SimTime {
        self.current_time
    }

    /// Return current quantum offset from session start.
    #[must_use]
    pub const fn current_quantum(&self) -> u64 {
        self.current_quantum
    }

    /// Return latest recorded quantum offset.
    #[must_use]
    pub const fn max_quantum(&self) -> u64 {
        self.max_quantum
    }

    /// Return number of stored checkpoints.
    #[must_use]
    pub fn checkpoint_count(&self) -> usize {
        self.checkpoints.len()
    }

    /// Record up to `max_quanta` synchronized quanta across the world, checkpointing periodically.
    pub fn record_quanta(
        &mut self,
        world: &mut WorldRuntime,
        max_quanta: u64,
    ) -> Result<WorldRunReport, SysError> {
        let mut remaining = max_quanta;
        if self.current_quantum < self.max_quantum {
            let cur_q = self.current_quantum;
            self.checkpoints.retain(|c| c.quantum <= cur_q);
            self.max_quantum = cur_q;
            self.max_time = self.current_time;
        }
        let mut total_executed = 0u64;
        let mut last_report = None;
        while remaining > 0 {
            let chunk = remaining.min(self.checkpoint_interval);
            let rep = world.run_quanta(chunk)?;
            total_executed = total_executed.saturating_add(rep.quanta_executed);
            remaining = remaining.saturating_sub(rep.quanta_executed);
            self.current_time = rep.sim_time;
            self.current_quantum = self.current_quantum.saturating_add(rep.quanta_executed);
            if self.current_time > self.max_time {
                self.max_time = self.current_time;
            }
            if self.current_quantum > self.max_quantum {
                self.max_quantum = self.current_quantum;
            }
            let should_cp = self
                .checkpoints
                .last()
                .is_none_or(|c| self.current_quantum >= c.quantum + self.checkpoint_interval);
            if should_cp
                && self
                    .checkpoints
                    .last()
                    .is_none_or(|c| self.current_quantum > c.quantum)
            {
                self.checkpoints.push(WorldCheckpoint {
                    quantum: self.current_quantum,
                    snapshot: world.snapshot()?,
                });
            }
            let done = !matches!(rep.exit, WorldExit::QuantumLimit) || rep.quanta_executed == 0;
            last_report = Some(rep);
            if done {
                break;
            }
        }
        let mut rep = match last_report {
            Some(r) => r,
            None => world.run_quanta(0)?,
        };
        rep.quanta_executed = total_executed;
        Ok(rep)
    }

    /// Capture an explicit checkpoint at the current quantum position.
    pub fn bookmark(&mut self, world: &mut WorldRuntime) -> Result<(), SysError> {
        let pos = self
            .checkpoints
            .partition_point(|c| c.quantum < self.current_quantum);
        if self
            .checkpoints
            .get(pos)
            .is_some_and(|c| c.quantum == self.current_quantum)
        {
            return Ok(());
        }
        self.checkpoints.insert(
            pos,
            WorldCheckpoint {
                quantum: self.current_quantum,
                snapshot: world.snapshot()?,
            },
        );
        Ok(())
    }

    /// Seek `world` forward or backward to `target` (must lie on a quantum boundary within
    /// `[min_time, max_time]`).
    pub fn seek_time(
        &mut self,
        world: &mut WorldRuntime,
        target: SimTime,
    ) -> Result<WorldRunReport, SysError> {
        if target < self.min_time || target > self.max_time {
            return Err(SysError::Emu(gndli_emu::EmuError::TtdCursorOutOfRange(
                format!("{target} outside [{}, {}]", self.min_time, self.max_time),
            )));
        }
        let rel_ps = target.as_ps().saturating_sub(self.min_time.as_ps());
        if !rel_ps.is_multiple_of(self.quantum_ps) {
            return Err(SysError::Emu(gndli_emu::EmuError::TtdReplayMismatch(
                format!(
                    "target {target} is not aligned to quantum {}ps",
                    self.quantum_ps
                ),
            )));
        }
        let target_quantum = u64::try_from(rel_ps / self.quantum_ps).map_err(|_err| {
            SysError::Emu(gndli_emu::EmuError::TtdCursorOutOfRange(
                "target quantum exceeds u64".to_string(),
            ))
        })?;
        let cp_idx = self
            .checkpoints
            .partition_point(|c| c.quantum <= target_quantum)
            .saturating_sub(1);
        let cp_quantum = self.checkpoints[cp_idx].quantum;
        world.restore(&self.checkpoints[cp_idx].snapshot)?;
        let delta = target_quantum.saturating_sub(cp_quantum);
        let rep = world.run_quanta(delta)?;
        if world.time().now() != target {
            self.current_time = world.time().now();
            self.current_quantum = cp_quantum.saturating_add(rep.quanta_executed);
            return Err(SysError::Emu(gndli_emu::EmuError::TtdReplayMismatch(
                format!(
                    "world TTD replay stopped at {} before target {}",
                    world.time().now(),
                    target
                ),
            )));
        }
        self.current_time = target;
        self.current_quantum = target_quantum;
        Ok(rep)
    }

    /// Step backward by `count` quanta (clamped to [`Self::min_time`]).
    pub fn reverse_quantum(
        &mut self,
        world: &mut WorldRuntime,
        count: u64,
    ) -> Result<WorldRunReport, SysError> {
        let target_q = self.current_quantum.saturating_sub(count);
        let target_ps = self
            .min_time
            .as_ps()
            .saturating_add(u128::from(target_q).saturating_mul(self.quantum_ps));
        self.seek_time(world, SimTime(target_ps))
    }
}

impl WorldRuntime {
    /// Start a deterministic full-world time-travel debugging session anchored at current state.
    pub fn start_ttd(
        &mut self,
        checkpoint_interval_quanta: u64,
    ) -> Result<WorldTtdSession, SysError> {
        WorldTtdSession::new(self, checkpoint_interval_quanta)
    }

    /// Return `true` iff `StrictQuantum` is active and every [`crate::Machine`] supports TTD.
    #[must_use]
    pub fn ttd_supported(&self) -> bool {
        self.time.mode() == crate::time::DeterminismMode::StrictQuantum
            && self
                .machines
                .values()
                .all(crate::machine::Machine::ttd_supported)
    }
}

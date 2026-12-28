//! Deterministic multi-chip time-travel debugging ([`MachineTtdSession`]).
//!
//! Uses periodic CoW [`MachineSnapshot`] checkpoints (capturing every chip, peripheral,
//! shared SRAM, IPC mailbox, SMMU, and [`crate::EventQueue`]) plus deterministic
//! `StrictQuantum` replay to seek backward or forward to any recorded [`SimTime`].

#![forbid(unsafe_code)]

use crate::error::{SysError, SysExit};
use crate::machine::{Machine, MachineSnapshot, RunReport};
use crate::time::SimTime;

#[derive(Clone, Debug)]
struct MachineCheckpoint {
    quantum: u64,
    snapshot: MachineSnapshot,
}

/// Multi-chip checkpoint + deterministic replay session over a [`Machine`].
#[derive(Clone, Debug)]
pub struct MachineTtdSession {
    checkpoint_interval: u64,
    quantum_ps: u128,
    min_time: SimTime,
    max_time: SimTime,
    current_time: SimTime,
    current_quantum: u64,
    max_quantum: u64,
    checkpoints: Vec<MachineCheckpoint>,
}

impl MachineTtdSession {
    /// Start a new multi-chip TTD session anchored at `machine`'s current state.
    ///
    /// Fails if `!machine.ttd_supported()` (e.g. non-`StrictQuantum` mode or a peripheral
    /// that does not support deterministic snapshot/restore).
    pub fn new(machine: &mut Machine, checkpoint_interval_quanta: u64) -> Result<Self, SysError> {
        if !machine.ttd_supported() {
            return Err(SysError::InvalidConfig(
                "machine does not support deterministic TTD (require StrictQuantum + TTD-safe peripherals)"
                    .to_string(),
            ));
        }
        let quantum_ps = machine.time().quantum_ps().max(1);
        let start = machine.time().now();
        let snap = machine.snapshot()?;
        Ok(Self {
            checkpoint_interval: checkpoint_interval_quanta.max(1),
            quantum_ps,
            min_time: start,
            max_time: start,
            current_time: start,
            current_quantum: 0,
            max_quantum: 0,
            checkpoints: vec![MachineCheckpoint {
                quantum: 0,
                snapshot: snap,
            }],
        })
    }

    /// Return the earliest recorded [`SimTime`].
    #[must_use]
    pub const fn min_time(&self) -> SimTime {
        self.min_time
    }

    /// Return the latest recorded [`SimTime`].
    #[must_use]
    pub const fn max_time(&self) -> SimTime {
        self.max_time
    }

    /// Return the current session [`SimTime`].
    #[must_use]
    pub const fn current_time(&self) -> SimTime {
        self.current_time
    }

    /// Return the current quantum offset from the session start.
    #[must_use]
    pub const fn current_quantum(&self) -> u64 {
        self.current_quantum
    }

    /// Return the latest recorded quantum offset.
    #[must_use]
    pub const fn max_quantum(&self) -> u64 {
        self.max_quantum
    }

    /// Return the number of stored [`MachineSnapshot`] checkpoints.
    #[must_use]
    pub fn checkpoint_count(&self) -> usize {
        self.checkpoints.len()
    }

    /// Record up to `max_quanta` scheduling quanta across all chips, storing periodic
    /// checkpoints every `checkpoint_interval` quanta.
    pub fn record_quanta(
        &mut self,
        machine: &mut Machine,
        max_quanta: u64,
    ) -> Result<RunReport, SysError> {
        let mut remaining = max_quanta;
        let mut total_executed = 0u64;
        let mut last_report = None;
        while remaining > 0 {
            let chunk = remaining.min(self.checkpoint_interval);
            let rep = machine.run_quanta(chunk)?;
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
                self.checkpoints.push(MachineCheckpoint {
                    quantum: self.current_quantum,
                    snapshot: machine.snapshot()?,
                });
            }
            let done = !matches!(rep.exit, SysExit::QuantumLimit) || rep.quanta_executed == 0;
            last_report = Some(rep);
            if done {
                break;
            }
        }
        let mut rep = match last_report {
            Some(r) => r,
            None => machine.run_quanta(0)?,
        };
        rep.quanta_executed = total_executed;
        Ok(rep)
    }

    /// Capture an explicit checkpoint at the machine's current quantum position.
    pub fn bookmark(&mut self, machine: &mut Machine) -> Result<(), SysError> {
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
            MachineCheckpoint {
                quantum: self.current_quantum,
                snapshot: machine.snapshot()?,
            },
        );
        Ok(())
    }

    /// Seek `machine` forward or backward to the recorded state at `target` (must lie in
    /// `[min_time, max_time]` on a quantum boundary relative to `min_time`).
    pub fn seek_time(
        &mut self,
        machine: &mut Machine,
        target: SimTime,
    ) -> Result<RunReport, SysError> {
        if target < self.min_time || target > self.max_time {
            return Err(SysError::Emu(gndli_emu::EmuError::TtdCursorOutOfRange(
                format!("{target} outside [{}, {}]", self.min_time, self.max_time),
            )));
        }
        let rel_ps = target.as_ps().saturating_sub(self.min_time.as_ps());
        let target_quantum = (rel_ps / self.quantum_ps) as u64;
        let cp_idx = self
            .checkpoints
            .partition_point(|c| c.quantum <= target_quantum)
            .saturating_sub(1);
        let cp = &self.checkpoints[cp_idx];
        machine.restore(&cp.snapshot)?;
        let delta = target_quantum.saturating_sub(cp.quantum);
        let rep = if delta > 0 {
            machine.run_quanta(delta)?
        } else {
            machine.run_quanta(0)?
        };
        if machine.time().now() != target {
            return Err(SysError::Emu(gndli_emu::EmuError::TtdReplayMismatch(
                format!(
                    "multi-chip TTD replay stopped at {} before target {} ({})",
                    machine.time().now(),
                    target,
                    rep.exit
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
        machine: &mut Machine,
        count: u64,
    ) -> Result<RunReport, SysError> {
        let target_q = self.current_quantum.saturating_sub(count);
        let target_ps = self
            .min_time
            .as_ps()
            .saturating_add(u128::from(target_q).saturating_mul(self.quantum_ps));
        self.seek_time(machine, SimTime(target_ps))
    }
}

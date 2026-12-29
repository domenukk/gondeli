//! Deterministic virtual time domain and total-order multi-chip event queue.
//!
//! All timestamps are expressed in picoseconds (`SimTime(u128)`). Events are strictly
//! ordered by `(time, chip, device, seq)` inside a [`BTreeSet`], guaranteeing 100%
//! deterministic scheduling in [`DeterminismMode::StrictQuantum`] with zero host-clock
//! or hash-order leakage.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::error::SysError;

/// Number of picoseconds in one second (`10^12`).
pub const PICOSECONDS_PER_SECOND: u128 = 1_000_000_000_000;

/// Number of picoseconds in one millisecond (`10^9`).
pub const PICOSECONDS_PER_MS: u128 = 1_000_000_000;

/// Number of picoseconds in one microsecond (`10^6`).
pub const PICOSECONDS_PER_US: u128 = 1_000_000;

/// Number of picoseconds in one nanosecond (`10^3`).
pub const PICOSECONDS_PER_NS: u128 = 1_000;

/// Default virtual-time scheduling quantum (`10 us` = `10,000,000 ps`).
pub const DEFAULT_QUANTUM_PS: u128 = 10 * PICOSECONDS_PER_US;

/// Monotonic simulated time in picoseconds.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct SimTime(pub u128);

impl SimTime {
    /// Epoch (`0 ps`).
    pub const ZERO: Self = Self(0);

    /// Construct a [`SimTime`] from nanoseconds (saturating on overflow).
    #[must_use]
    pub const fn from_ns(ns: u64) -> Self {
        Self((ns as u128).saturating_mul(PICOSECONDS_PER_NS))
    }

    /// Construct a [`SimTime`] from microseconds (saturating on overflow).
    #[must_use]
    pub const fn from_us(us: u64) -> Self {
        Self((us as u128).saturating_mul(PICOSECONDS_PER_US))
    }

    /// Construct a [`SimTime`] from milliseconds (saturating on overflow).
    #[must_use]
    pub const fn from_ms(ms: u64) -> Self {
        Self((ms as u128).saturating_mul(PICOSECONDS_PER_MS))
    }

    /// Return the raw picosecond value.
    #[must_use]
    pub const fn as_ps(self) -> u128 {
        self.0
    }

    /// Return whole nanoseconds elapsed (truncating sub-nanosecond picoseconds).
    #[must_use]
    pub const fn as_ns(self) -> u128 {
        self.0 / PICOSECONDS_PER_NS
    }

    /// Checked addition of `delta_ps` picoseconds.
    #[must_use]
    pub const fn checked_add(self, delta_ps: u128) -> Option<Self> {
        match self.0.checked_add(delta_ps) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Saturating addition of `delta_ps` picoseconds.
    #[must_use]
    pub const fn saturating_add(self, delta_ps: u128) -> Self {
        Self(self.0.saturating_add(delta_ps))
    }
}

impl fmt::Display for SimTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}ps", self.0)
    }
}

/// Unique chip / core cluster identifier within a [`crate::Machine`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct ChipId(pub u16);

impl fmt::Display for ChipId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "chip#{}", self.0)
    }
}

/// Unique device identifier within a chip for deterministic event tie-breaking.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct DeviceId(pub u16);

impl fmt::Display for DeviceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "dev#{}", self.0)
    }
}

/// Opaque handle returned when scheduling an event, usable for cancellation.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct EventId(pub u64);

/// Payload describing a scheduled simulation event.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EventKind {
    /// Periodic or one-shot timer expiration.
    TimerTick,
    /// Assert an interrupt line on the target chip.
    IrqRaise(u32),
    /// Deassert an interrupt line on the target chip.
    IrqLower(u32),
    /// Cross-chip IPC mailbox doorbell notification.
    MailboxDoorbell {
        /// Logical mailbox channel identifier.
        channel: u16,
    },
    /// Asynchronous DMA transfer completion notification.
    DmaComplete {
        /// Transfer identifier.
        id: u64,
    },
    /// User- or board-defined event tag.
    Custom(u32),
}

/// One event stored in [`EventQueue`], totally ordered by `(time, chip, device, seq)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScheduledEvent {
    /// Scheduled firing timestamp in picoseconds.
    pub time: SimTime,
    /// Target chip identifier (second tie-breaker).
    pub chip: ChipId,
    /// Target device identifier (third tie-breaker).
    pub device: DeviceId,
    /// Strictly monotonic allocation sequence number (final tie-breaker).
    pub seq: u64,
    /// Event kind and payload.
    pub kind: EventKind,
}

impl ScheduledEvent {
    /// Return the canonical total-order sorting key `(time, chip, device, seq)`.
    #[must_use]
    pub const fn sort_key(&self) -> (SimTime, ChipId, DeviceId, u64) {
        (self.time, self.chip, self.device, self.seq)
    }
}

impl Ord for ScheduledEvent {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.sort_key()
            .cmp(&other.sort_key())
            .then_with(|| self.kind.cmp(&other.kind))
    }
}

impl PartialOrd for ScheduledEvent {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Deterministic event priority queue keyed strictly by `(SimTime, ChipId, DeviceId, seq)`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventQueue {
    events: BTreeSet<ScheduledEvent>,
    next_seq: u64,
}

impl EventQueue {
    /// Create an empty event queue.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Schedule a new event and return its unique [`EventId`].
    pub fn schedule(
        &mut self,
        time: SimTime,
        chip: ChipId,
        device: DeviceId,
        kind: EventKind,
    ) -> EventId {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        let ev = ScheduledEvent {
            time,
            chip,
            device,
            seq,
            kind,
        };
        let _inserted = self.events.insert(ev);
        EventId(seq)
    }

    /// Cancel a previously scheduled event by [`EventId`]. Returns `true` if removed.
    pub fn cancel(&mut self, id: EventId) -> bool {
        let target = self.events.iter().find(|e| e.seq == id.0).copied();
        match target {
            Some(ev) => self.events.remove(&ev),
            None => false,
        }
    }

    /// Peek at the earliest event in canonical total order without removing it.
    #[must_use]
    pub fn peek(&self) -> Option<&ScheduledEvent> {
        self.events.first()
    }

    /// Remove and return the earliest event if the queue is non-empty.
    pub fn pop_next(&mut self) -> Option<ScheduledEvent> {
        self.events.pop_first()
    }

    /// Remove and return every event with `event.time <= now` in exact canonical order.
    pub fn pop_due(&mut self, now: SimTime) -> Vec<ScheduledEvent> {
        let mut due = Vec::new();
        while let Some(first) = self.events.first() {
            if first.time > now {
                break;
            }
            if let Some(ev) = self.events.pop_first() {
                due.push(ev);
            }
        }
        due
    }

    /// Return the number of pending events.
    #[must_use]
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Return `true` if no events are scheduled.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Remove all pending events while keeping `next_seq` monotonic.
    pub fn clear(&mut self) {
        self.events.clear();
    }

    /// Iterate over all pending events in canonical total order.
    pub fn iter(&self) -> impl Iterator<Item = &ScheduledEvent> {
        self.events.iter()
    }
}

/// Multi-chip execution scheduling policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DeterminismMode {
    /// Deterministic round-robin across chips at fixed virtual-time quanta (required for TTD).
    #[default]
    StrictQuantum,
    /// Opt-in multi-threaded throughput mode (non-deterministic across chips; TTD disabled).
    BestEffortMttcg,
}

/// Snapshot of [`VirtualTimeDomain`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeDomainSnapshot {
    /// Current simulated time.
    pub now: SimTime,
    /// Configured quantum duration in picoseconds.
    pub quantum_ps: u128,
    /// Number of completed quanta.
    pub quantum_index: u64,
    /// Active determinism mode.
    pub mode: DeterminismMode,
    /// Complete event queue state.
    pub queue: EventQueue,
}

/// Centralized deterministic virtual clock and event queue shared across chips.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtualTimeDomain {
    now: SimTime,
    quantum_ps: u128,
    quantum_index: u64,
    mode: DeterminismMode,
    queue: EventQueue,
}

impl Default for VirtualTimeDomain {
    fn default() -> Self {
        Self::new(DEFAULT_QUANTUM_PS)
    }
}

impl VirtualTimeDomain {
    /// Create a new virtual time domain starting at [`SimTime::ZERO`] with `quantum_ps`
    /// clamped to `>= 1`.
    #[must_use]
    pub fn new(quantum_ps: u128) -> Self {
        Self {
            now: SimTime::ZERO,
            quantum_ps: quantum_ps.max(1),
            quantum_index: 0,
            mode: DeterminismMode::StrictQuantum,
            queue: EventQueue::new(),
        }
    }

    /// Return the current simulated time.
    #[must_use]
    pub const fn now(&self) -> SimTime {
        self.now
    }

    /// Return the configured quantum duration in picoseconds.
    #[must_use]
    pub const fn quantum_ps(&self) -> u128 {
        self.quantum_ps
    }

    /// Update the quantum duration in picoseconds (must be `>= 1`).
    pub fn set_quantum_ps(&mut self, quantum_ps: u128) -> Result<(), SysError> {
        if quantum_ps == 0 {
            return Err(SysError::InvalidConfig(
                "quantum_ps must be non-zero".to_string(),
            ));
        }
        self.quantum_ps = quantum_ps;
        Ok(())
    }

    /// Return the number of completed scheduling quanta.
    #[must_use]
    pub const fn quantum_index(&self) -> u64 {
        self.quantum_index
    }

    /// Return the active [`DeterminismMode`].
    #[must_use]
    pub const fn mode(&self) -> DeterminismMode {
        self.mode
    }

    /// Set the active [`DeterminismMode`].
    pub fn set_mode(&mut self, mode: DeterminismMode) {
        self.mode = mode;
    }

    /// Borrow the underlying [`EventQueue`].
    #[must_use]
    pub const fn queue(&self) -> &EventQueue {
        &self.queue
    }

    /// Schedule an event at absolute timestamp `time`.
    pub fn schedule(
        &mut self,
        time: SimTime,
        chip: ChipId,
        device: DeviceId,
        kind: EventKind,
    ) -> EventId {
        self.queue.schedule(time, chip, device, kind)
    }

    /// Schedule an event `delay_ps` picoseconds after [`Self::now`].
    pub fn schedule_after(
        &mut self,
        delay_ps: u128,
        chip: ChipId,
        device: DeviceId,
        kind: EventKind,
    ) -> EventId {
        let target = self.now.saturating_add(delay_ps);
        self.queue.schedule(target, chip, device, kind)
    }

    /// Cancel a pending event by [`EventId`].
    pub fn cancel(&mut self, id: EventId) -> bool {
        self.queue.cancel(id)
    }

    /// Pop all events with `time <= self.now()` in canonical order.
    pub fn pop_due(&mut self) -> Vec<ScheduledEvent> {
        self.queue.pop_due(self.now)
    }

    /// Advance simulated time forward by `delta_ps` picoseconds.
    pub fn advance(&mut self, delta_ps: u128) -> SimTime {
        self.now = self.now.saturating_add(delta_ps);
        self.now
    }

    /// Advance simulated time by exactly one quantum and increment `quantum_index`.
    pub fn advance_quantum(&mut self) -> SimTime {
        self.now = self.now.saturating_add(self.quantum_ps);
        self.quantum_index = self.quantum_index.saturating_add(1);
        self.now
    }

    /// Convert `cycles` at `clock_hz` into picoseconds (integer division, saturating).
    #[must_use]
    pub const fn cycles_to_ps(cycles: u64, clock_hz: u64) -> u128 {
        if clock_hz == 0 {
            return 0;
        }
        (cycles as u128).saturating_mul(PICOSECONDS_PER_SECOND) / (clock_hz as u128)
    }

    /// Convert `ps` picoseconds at `clock_hz` into whole cycles (rounding down, clamped to `u64::MAX`).
    #[must_use]
    pub const fn ps_to_cycles(ps: u128, clock_hz: u64) -> u64 {
        if clock_hz == 0 {
            return 0;
        }
        // Compute (ps * clock_hz) / 10^12 without overflowing u128 for large `ps`.
        let hz = clock_hz as u128;
        let whole_sec = ps / PICOSECONDS_PER_SECOND;
        let rem_ps = ps % PICOSECONDS_PER_SECOND;
        let c1 = whole_sec.saturating_mul(hz);
        let c2 = rem_ps.saturating_mul(hz) / PICOSECONDS_PER_SECOND;
        let total = c1.saturating_add(c2);
        if total > u64::MAX as u128 {
            u64::MAX
        } else {
            total as u64
        }
    }

    /// Capture a complete snapshot of the virtual clock and event queue.
    #[must_use]
    pub fn snapshot(&self) -> TimeDomainSnapshot {
        TimeDomainSnapshot {
            now: self.now,
            quantum_ps: self.quantum_ps,
            quantum_index: self.quantum_index,
            mode: self.mode,
            queue: self.queue.clone(),
        }
    }

    /// Restore the virtual clock and event queue from `snap`.
    pub fn restore(&mut self, snap: &TimeDomainSnapshot) {
        self.now = snap.now;
        self.quantum_ps = snap.quantum_ps.max(1);
        self.quantum_index = snap.quantum_index;
        self.mode = snap.mode;
        self.queue = snap.queue.clone();
    }

    /// Compute a canonical 256-bit BLAKE3 digest of current time and pending events.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"gndli-system-time-v1\0");
        h.update(&self.now.0.to_le_bytes());
        h.update(&self.quantum_ps.to_le_bytes());
        h.update(&self.quantum_index.to_le_bytes());
        h.update(&[self.mode as u8]);
        h.update(&self.queue.next_seq.to_le_bytes());
        h.update(&(self.queue.len() as u64).to_le_bytes());
        for ev in &self.queue.events {
            h.update(&ev.time.0.to_le_bytes());
            h.update(&ev.chip.0.to_le_bytes());
            h.update(&ev.device.0.to_le_bytes());
            h.update(&ev.seq.to_le_bytes());
            match ev.kind {
                EventKind::TimerTick => {
                    h.update(&[0]);
                }
                EventKind::IrqRaise(i) => {
                    h.update(&[1]);
                    h.update(&i.to_le_bytes());
                }
                EventKind::IrqLower(i) => {
                    h.update(&[2]);
                    h.update(&i.to_le_bytes());
                }
                EventKind::MailboxDoorbell { channel } => {
                    h.update(&[3]);
                    h.update(&channel.to_le_bytes());
                }
                EventKind::DmaComplete { id } => {
                    h.update(&[4]);
                    h.update(&id.to_le_bytes());
                }
                EventKind::Custom(tag) => {
                    h.update(&[5]);
                    h.update(&tag.to_le_bytes());
                }
            };
        }
        *h.finalize().as_bytes()
    }
}

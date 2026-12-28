//! Unmapped MMIO interception telemetry, pluggable stub policies, and synthesized peripherals.
//!
//! Designed for autonomous firmware rehosting (`RehostAgent`) so callers can catch unmapped
//! MMIO reads/writes with full context (`chip`, `pc`, `addr`, `size`, `is_write`, `value`,
//! `count`), attach deterministic synthesized register models (`Zero`, `Constant`, `Toggle`,
//! `Counter`, `StatusReady`, `Fifo`, `FuzzFed`), snapshot/restore cleanly, and retry.
//!
//! Every [`SynthesizedPeripheral`] reports [`ExecutionFidelity::Stubbed`] honestly so
//! [`crate::FidelityReport::valid_for_memory_corruption_poc`] never misclassifies stubbed runs.

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::BTreeMap;

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral};
use crate::time::ChipId;
use crate::trust::BusTxn;

/// Maximum distinct `(addr, is_write)` unmapped MMIO telemetry entries retained per chip.
pub const DEFAULT_MAX_UNMAPPED_EVENTS: usize = 4_096;

/// Maximum length in bytes of a [`SynthesizedPeripheral`] FIFO or fuzz-fed input stream.
pub const MAX_SYNTH_STREAM_LEN: usize = 16 * 1024 * 1024;

/// Structured, deterministic telemetry record for one unmapped MMIO access site.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct UnmappedMmioEvent {
    /// Chip that issued the unmapped access.
    pub chip: ChipId,
    /// Guest program counter of the faulting instruction.
    pub pc: u64,
    /// Faulting guest physical/virtual data address.
    pub addr: u64,
    /// Inferred access width in bytes (`0` if unavailable).
    pub size: u32,
    /// `true` for a write/store, `false` for a read/load.
    pub is_write: bool,
    /// Written value when statically recoverable from the store operand (else `0`).
    pub value: u64,
    /// Cumulative hit count observed for this `(addr, is_write)` key.
    pub count: u64,
}

/// Deterministic behavioral model for a synthesized MMIO register or aperture.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MmioStubKind {
    /// Always reads as `0`; writes are ignored.
    #[default]
    Zero,
    /// Always reads as the fixed little-endian constant; writes are ignored.
    Constant(u64),
    /// Returns the current value, then flips bits via `state ^= mask`.
    Toggle {
        /// Initial value returned on the first read.
        initial: u64,
        /// Bitmask XORed into the state after each read.
        mask: u64,
    },
    /// Returns the current value, then increments by `step` (wrapping).
    Counter {
        /// Initial counter value returned on the first read.
        initial: u64,
        /// Wrapping increment applied after each read.
        step: u64,
    },
    /// Returns `0` for the first `delay_reads` reads, then returns `mask` thereafter.
    StatusReady {
        /// Ready-bit mask returned once `delay_reads` have elapsed.
        mask: u64,
        /// Number of initial reads that return `0` before asserting `mask`.
        delay_reads: u32,
    },
    /// Returns successive values from `items` (wrapping when `repeat` is `true`, else `0`).
    Fifo {
        /// Ordered register values returned on reads.
        items: Vec<u64>,
        /// Whether to cycle back to index `0` after exhausting `items`.
        repeat: bool,
    },
    /// Consumes `buf.len()` little-endian bytes per read from `data` (returning `0` past EOF).
    FuzzFed {
        /// Deterministic fuzz/input byte stream.
        data: Vec<u8>,
    },
}

/// Policy controlling how [`crate::Chip`] reacts to an unmapped data MMIO fault.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MmioStubPolicy {
    /// Fail closed: record [`UnmappedMmioEvent`] and return [`crate::SysExit::BusFault`].
    #[default]
    Trap,
    /// Fail closed: record [`UnmappedMmioEvent`] and return [`crate::SysExit::UnmodeledAccess`].
    TrapAsUnmodeled,
    /// Automatically attach a [`SynthesizedPeripheral`] using `default_kind` and retry.
    AutoAttach {
        /// Behavioral model assigned to newly discovered unmapped MMIO addresses.
        default_kind: MmioStubKind,
        /// Size in bytes of the synthesized aperture (clamped to `>= access_size.max(1)`).
        default_size: u64,
        /// Align the attached base address down to `align` bytes (power of two; `<= 1` = exact).
        align: u64,
    },
}

impl MmioStubPolicy {
    /// Convenience constructor auto-attaching a `Zero` stub aligned to `4` bytes.
    #[must_use]
    pub const fn auto_zero() -> Self {
        Self::AutoAttach {
            default_kind: MmioStubKind::Zero,
            default_size: 4,
            align: 4,
        }
    }

    /// Convenience constructor auto-attaching a `Constant(value)` stub aligned to `4` bytes.
    #[must_use]
    pub const fn auto_constant(value: u64) -> Self {
        Self::AutoAttach {
            default_kind: MmioStubKind::Constant(value),
            default_size: 4,
            align: 4,
        }
    }

    /// Convenience constructor auto-attaching `kind` over `size` bytes at exact alignment.
    #[must_use]
    pub const fn auto_kind(kind: MmioStubKind, size: u64, align: u64) -> Self {
        Self::AutoAttach {
            default_kind: kind,
            default_size: size,
            align,
        }
    }
}

/// Bounded, deterministic recorder of [`UnmappedMmioEvent`] sites for one [`crate::Chip`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MmioTelemetry {
    policy: MmioStubPolicy,
    max_entries: usize,
    entries: BTreeMap<(u64, bool), UnmappedMmioEvent>,
    last: Option<UnmappedMmioEvent>,
    total_count: u64,
    dropped_unique: u64,
}

impl Default for MmioTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

impl MmioTelemetry {
    /// Create a telemetry recorder with [`MmioStubPolicy::Trap`] and default cap.
    #[must_use]
    pub fn new() -> Self {
        Self {
            policy: MmioStubPolicy::Trap,
            max_entries: DEFAULT_MAX_UNMAPPED_EVENTS,
            entries: BTreeMap::new(),
            last: None,
            total_count: 0,
            dropped_unique: 0,
        }
    }

    /// Borrow the active [`MmioStubPolicy`].
    #[must_use]
    pub const fn policy(&self) -> &MmioStubPolicy {
        &self.policy
    }

    /// Replace the active [`MmioStubPolicy`].
    pub fn set_policy(&mut self, policy: MmioStubPolicy) {
        self.policy = policy;
    }

    /// Record an unmapped MMIO access and return the updated [`UnmappedMmioEvent`].
    pub fn record(&mut self, mut event: UnmappedMmioEvent) -> UnmappedMmioEvent {
        self.total_count = self.total_count.saturating_add(1);
        let key = (event.addr, event.is_write);
        if let Some(existing) = self.entries.get_mut(&key) {
            existing.count = existing.count.saturating_add(1);
            existing.pc = event.pc;
            existing.size = event.size;
            existing.value = event.value;
            let updated = *existing;
            self.last = Some(updated);
            return updated;
        }
        event.count = 1;
        if self.entries.len() < self.max_entries {
            let _prev = self.entries.insert(key, event);
        } else {
            self.dropped_unique = self.dropped_unique.saturating_add(1);
        }
        self.last = Some(event);
        event
    }

    /// Return the most recent [`UnmappedMmioEvent`], if any.
    #[must_use]
    pub const fn last(&self) -> Option<&UnmappedMmioEvent> {
        self.last.as_ref()
    }

    /// Return all deduplicated events in ascending `(addr, is_write)` order.
    #[must_use]
    pub fn events(&self) -> Vec<UnmappedMmioEvent> {
        self.entries.values().copied().collect()
    }

    /// Drain and return all deduplicated events in ascending `(addr, is_write)` order,
    /// resetting `last`, `total_count`, and `dropped_unique`.
    pub fn take_events(&mut self) -> Vec<UnmappedMmioEvent> {
        let out = self.events();
        self.clear();
        out
    }

    /// Return total unmapped MMIO hits recorded (including duplicates and dropped sites).
    #[must_use]
    pub const fn total_count(&self) -> u64 {
        self.total_count
    }

    /// Return the number of unique sites omitted after reaching `max_entries`.
    #[must_use]
    pub const fn dropped_unique(&self) -> u64 {
        self.dropped_unique
    }

    /// Clear all recorded events while preserving the configured [`MmioStubPolicy`].
    pub fn clear(&mut self) {
        self.entries.clear();
        self.last = None;
        self.total_count = 0;
        self.dropped_unique = 0;
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct RegisterState {
    kind: MmioStubKind,
    current: u64,
    cursor: usize,
    reads: u64,
    writes: u64,
    last_write: Option<u64>,
}

impl RegisterState {
    fn from_kind(kind: MmioStubKind) -> Self {
        let current = match kind {
            MmioStubKind::Zero
            | MmioStubKind::StatusReady { .. }
            | MmioStubKind::Fifo { .. }
            | MmioStubKind::FuzzFed { .. } => 0,
            MmioStubKind::Constant(v)
            | MmioStubKind::Toggle { initial: v, .. }
            | MmioStubKind::Counter { initial: v, .. } => v,
        };
        Self {
            kind,
            current,
            cursor: 0,
            reads: 0,
            writes: 0,
            last_write: None,
        }
    }

    fn reset(&mut self) {
        let kind = self.kind.clone();
        *self = Self::from_kind(kind);
    }

    fn validate(&self, component: &str) -> Result<(), BusError> {
        match &self.kind {
            MmioStubKind::Fifo { items, .. } => {
                if items.len() > MAX_SYNTH_STREAM_LEN / 8 {
                    return Err(BusError::SnapshotCorrupt {
                        component: component.to_string(),
                        msg: "synthesized FIFO exceeds maximum length".to_string(),
                    });
                }
                if self.cursor > items.len() {
                    return Err(BusError::SnapshotCorrupt {
                        component: component.to_string(),
                        msg: "synthesized FIFO cursor out of bounds".to_string(),
                    });
                }
                Ok(())
            }
            MmioStubKind::FuzzFed { data } => {
                if data.len() > MAX_SYNTH_STREAM_LEN {
                    return Err(BusError::SnapshotCorrupt {
                        component: component.to_string(),
                        msg: "synthesized fuzz stream exceeds maximum length".to_string(),
                    });
                }
                if self.cursor > data.len() {
                    return Err(BusError::SnapshotCorrupt {
                        component: component.to_string(),
                        msg: "synthesized fuzz cursor out of bounds".to_string(),
                    });
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn read_bytes(&mut self, buf: &mut [u8]) {
        self.reads = self.reads.saturating_add(1);
        match &self.kind {
            MmioStubKind::Zero => buf.fill(0),
            MmioStubKind::Constant(v) => write_le_u64(*v, buf),
            MmioStubKind::Toggle { mask, .. } => {
                let out = self.current;
                self.current ^= *mask;
                write_le_u64(out, buf);
            }
            MmioStubKind::Counter { step, .. } => {
                let out = self.current;
                self.current = self.current.wrapping_add(*step);
                write_le_u64(out, buf);
            }
            MmioStubKind::StatusReady { mask, delay_reads } => {
                let out = if self.reads > u64::from(*delay_reads) {
                    *mask
                } else {
                    0
                };
                write_le_u64(out, buf);
            }
            MmioStubKind::Fifo { items, repeat } => {
                let out = if items.is_empty() {
                    0
                } else if self.cursor < items.len() {
                    let v = items[self.cursor];
                    self.cursor += 1;
                    if *repeat && self.cursor >= items.len() {
                        self.cursor = 0;
                    }
                    v
                } else {
                    0
                };
                write_le_u64(out, buf);
            }
            MmioStubKind::FuzzFed { data } => {
                for slot in buf.iter_mut() {
                    if self.cursor < data.len() {
                        *slot = data[self.cursor];
                        self.cursor += 1;
                    } else {
                        *slot = 0;
                    }
                }
            }
        }
    }

    fn write_bytes(&mut self, data: &[u8]) {
        self.writes = self.writes.saturating_add(1);
        self.last_write = Some(read_le_u64(data));
    }
}

/// Snapshot-safe synthesized MMIO peripheral supporting a default model plus per-offset overrides.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SynthesizedPeripheral {
    name: String,
    size: u64,
    default_reg: RegisterState,
    registers: BTreeMap<u64, RegisterState>,
    total_reads: u64,
    total_writes: u64,
}

impl SynthesizedPeripheral {
    /// Construct a synthesized peripheral spanning `size` bytes (clamped to `>= 1`).
    #[must_use]
    pub fn new(name: impl Into<String>, size: u64, default_kind: MmioStubKind) -> Self {
        Self {
            name: name.into(),
            size: size.max(1),
            default_reg: RegisterState::from_kind(default_kind),
            registers: BTreeMap::new(),
            total_reads: 0,
            total_writes: 0,
        }
    }

    /// Configure or replace the synthesized model at relative byte `offset`.
    pub fn set_register(&mut self, offset: u64, kind: MmioStubKind) {
        let _prev = self
            .registers
            .insert(offset, RegisterState::from_kind(kind));
    }

    /// Remove a per-offset register model (falling back to the default model).
    pub fn remove_register(&mut self, offset: u64) -> bool {
        self.registers.remove(&offset).is_some()
    }

    /// Return the default [`MmioStubKind`].
    #[must_use]
    pub const fn default_kind(&self) -> &MmioStubKind {
        &self.default_reg.kind
    }

    /// Return the configured [`MmioStubKind`] at `offset`, if overridden.
    #[must_use]
    pub fn register_kind(&self, offset: u64) -> Option<&MmioStubKind> {
        self.registers.get(&offset).map(|r| &r.kind)
    }

    /// Return total reads served by this peripheral.
    #[must_use]
    pub const fn total_reads(&self) -> u64 {
        self.total_reads
    }

    /// Return total writes observed by this peripheral.
    #[must_use]
    pub const fn total_writes(&self) -> u64 {
        self.total_writes
    }

    /// Return the most recent written value at `offset` (or the default slot if not overridden).
    #[must_use]
    pub fn last_write_at(&self, offset: u64) -> Option<u64> {
        self.registers
            .get(&offset)
            .map_or(self.default_reg.last_write, |r| r.last_write)
    }

    /// Replace the default [`MmioStubKind`], resetting the default register's state.
    pub fn set_default_kind(&mut self, kind: MmioStubKind) {
        self.default_reg = RegisterState::from_kind(kind);
    }
}

impl Peripheral for SynthesizedPeripheral {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Stubbed
    }

    fn size(&self) -> u64 {
        self.size
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        self.total_reads = self.total_reads.saturating_add(1);
        if let Some(reg) = self.registers.get_mut(&offset) {
            reg.read_bytes(buf);
        } else {
            self.default_reg.read_bytes(buf);
        }
        Ok(())
    }

    fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        self.total_writes = self.total_writes.saturating_add(1);
        if let Some(reg) = self.registers.get_mut(&offset) {
            reg.write_bytes(data);
        } else {
            self.default_reg.write_bytes(data);
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.default_reg.reset();
        for reg in self.registers.values_mut() {
            reg.reset();
        }
        self.total_reads = 0;
        self.total_writes = 0;
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard::to_allocvec(self).map_err(|e| BusError::SnapshotCorrupt {
            component: self.name.clone(),
            msg: e.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|e| BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: e.to_string(),
            })?;
        if !trailing.is_empty()
            || decoded.size != self.size
            || decoded.registers.len() > DEFAULT_MAX_UNMAPPED_EVENTS
        {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: "invalid synthesized peripheral snapshot".to_string(),
            });
        }
        decoded.default_reg.validate(&self.name)?;
        for reg in decoded.registers.values() {
            reg.validate(&self.name)?;
        }
        *self = decoded;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn read_le_u64(data: &[u8]) -> u64 {
    let mut raw = [0u8; 8];
    let n = data.len().min(8);
    raw[..n].copy_from_slice(&data[..n]);
    u64::from_le_bytes(raw)
}

fn write_le_u64(value: u64, buf: &mut [u8]) {
    let raw = value.to_le_bytes();
    for (i, slot) in buf.iter_mut().enumerate() {
        *slot = raw.get(i).copied().unwrap_or(0);
    }
}

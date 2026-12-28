//! Generic clean-room SoC infrastructure peripherals: [`ResetController`], [`ClockGate`],
//! [`Nvram`], and multi-domain [`IrqRouter`].
//!
//! All peripherals implement [`Peripheral`] with deterministic `BTreeMap`/`postcard`
//! snapshot/restore, `#![forbid(unsafe_code)]`, and `wasm32`-clean storage. For shared SRAM,
//! bidirectional IPC mailboxes, and IOMMUs, see [`crate::periph::mailbox`], [`crate::iommu`],
//! and [`crate::iommu_ext`].

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::{BTreeMap, BTreeSet};

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral};
use crate::time::ChipId;
use crate::trust::BusTxn;

/// Default MMIO aperture size for [`ResetController`], [`ClockGate`], and [`IrqRouter`] (`4 KiB`).
pub const SOC_CTRL_SIZE: u64 = 0x1000;

/// Maximum supported number of reset lines or clock gates per controller (`64`).
pub const MAX_SOC_DOMAINS: usize = 64;

/// Maximum number of configured routes inside [`IrqRouter`].
pub const MAX_IRQ_ROUTES: usize = 1024;

/// Maximum [`Nvram`] backing size (`16 MiB`).
pub const MAX_NVRAM_BYTES: usize = 16 * 1024 * 1024;

/// [`ResetController`] register offsets.
pub const RST_REG_ASSERT_LO: u64 = 0x00;
/// Upper 32 bits of asserted reset lines.
pub const RST_REG_ASSERT_HI: u64 = 0x04;
/// Write-1-to-assert pulse (records lines in `pending_pulses`, immediately deasserts).
pub const RST_REG_PULSE_LO: u64 = 0x08;
/// Upper 32 bits of pulse register.
pub const RST_REG_PULSE_HI: u64 = 0x0c;
/// Write-1-to-clear latched reset-cause bitmask.
pub const RST_REG_CAUSE: u64 = 0x10;
/// Number of implemented reset domains (read-only).
pub const RST_REG_COUNT: u64 = 0x14;

/// Clean-room SoC reset controller managing up to 64 independent reset domains.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResetController {
    name: String,
    num_domains: u32,
    asserted_mask: u64,
    pending_pulses: u64,
    cause: u32,
    reset_count: u64,
}

impl ResetController {
    /// Create a reset controller with `num_domains` domains (clamped to `1..=64`), all released.
    #[must_use]
    pub fn new(name: impl Into<String>, num_domains: u32) -> Self {
        Self {
            name: name.into(),
            num_domains: num_domains.clamp(1, MAX_SOC_DOMAINS as u32),
            asserted_mask: 0,
            pending_pulses: 0,
            cause: 1, // power-on reset
            reset_count: 0,
        }
    }

    fn domain_mask(&self) -> u64 {
        if self.num_domains >= 64 {
            u64::MAX
        } else {
            (1u64 << self.num_domains) - 1
        }
    }

    /// Return `true` when reset domain `domain` is currently held in reset.
    #[must_use]
    pub fn is_asserted(&self, domain: u32) -> bool {
        domain < self.num_domains && ((self.asserted_mask >> domain) & 1) != 0
    }

    /// Return the full 64-bit mask of domains currently held in reset.
    #[must_use]
    pub const fn asserted_mask(&self) -> u64 {
        self.asserted_mask
    }

    /// Return and clear all pending one-shot reset pulses triggered since the last drain.
    pub fn take_pending_pulses(&mut self) -> Vec<u32> {
        let mask = self.pending_pulses;
        self.pending_pulses = 0;
        let mut out = Vec::new();
        for bit in 0..self.num_domains {
            if ((mask >> bit) & 1) != 0 {
                out.push(bit);
            }
        }
        out
    }

    /// Return the latched reset-cause bitmask.
    #[must_use]
    pub const fn cause(&self) -> u32 {
        self.cause
    }

    /// Set the latched reset-cause bitmask.
    pub fn set_cause(&mut self, cause: u32) {
        self.cause = cause;
    }

    /// Return total reset assert/pulse operations observed.
    #[must_use]
    pub const fn reset_count(&self) -> u64 {
        self.reset_count
    }

    /// Trigger a reset pulse on `domain` from host software.
    pub fn pulse_domain(&mut self, domain: u32) {
        if domain < self.num_domains {
            self.pending_pulses |= 1u64 << domain;
            self.reset_count = self.reset_count.saturating_add(1);
        }
    }
}

impl Peripheral for ResetController {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }

    fn size(&self) -> u64 {
        SOC_CTRL_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let val: u32 = match offset {
            RST_REG_ASSERT_LO => self.asserted_mask as u32,
            RST_REG_ASSERT_HI => (self.asserted_mask >> 32) as u32,
            RST_REG_PULSE_LO => self.pending_pulses as u32,
            RST_REG_PULSE_HI => (self.pending_pulses >> 32) as u32,
            RST_REG_CAUSE => self.cause,
            RST_REG_COUNT => self.num_domains,
            _ => 0,
        };
        write_le_u32(val, buf);
        Ok(())
    }

    fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let val = read_le_u32(data);
        let mask = self.domain_mask();
        match offset {
            RST_REG_ASSERT_LO => {
                let next = ((self.asserted_mask & 0xffff_ffff_0000_0000) | u64::from(val)) & mask;
                let newly = next & !self.asserted_mask;
                self.reset_count = self
                    .reset_count
                    .saturating_add(u64::from(newly.count_ones()));
                self.asserted_mask = next;
            }
            RST_REG_ASSERT_HI => {
                let next =
                    ((self.asserted_mask & 0x0000_0000_ffff_ffff) | (u64::from(val) << 32)) & mask;
                let newly = next & !self.asserted_mask;
                self.reset_count = self
                    .reset_count
                    .saturating_add(u64::from(newly.count_ones()));
                self.asserted_mask = next;
            }
            RST_REG_PULSE_LO => {
                let bits = u64::from(val) & mask;
                self.pending_pulses |= bits;
                self.reset_count = self
                    .reset_count
                    .saturating_add(u64::from(bits.count_ones()));
            }
            RST_REG_PULSE_HI => {
                let bits = (u64::from(val) << 32) & mask;
                self.pending_pulses |= bits;
                self.reset_count = self
                    .reset_count
                    .saturating_add(u64::from(bits.count_ones()));
            }
            RST_REG_CAUSE => self.cause &= !val,
            _ => {}
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.asserted_mask = 0;
        self.pending_pulses = 0;
        self.cause = 1;
        self.reset_count = 0;
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard_save(&self.name, self)
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let mut decoded: Self = postcard_load(&self.name, data)?;
        if decoded.num_domains != self.num_domains {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: format!(
                    "expected {} reset domains, got {}",
                    self.num_domains, decoded.num_domains
                ),
            });
        }
        let mask = decoded.domain_mask();
        decoded.asserted_mask &= mask;
        decoded.pending_pulses &= mask;
        decoded.name = self.name.clone();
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

/// [`ClockGate`] register offsets.
pub const CLK_REG_ENABLE_LO: u64 = 0x00;
/// Upper 32 bits of enabled clock gates.
pub const CLK_REG_ENABLE_HI: u64 = 0x04;
/// Base of per-clock 32-bit divider registers (`0x100 + 4 * id`).
pub const CLK_REG_DIV_BASE: u64 = 0x100;

/// Clean-room SoC clock-gate and divider controller (up to 64 clock domains).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClockGate {
    name: String,
    num_clocks: u32,
    initial_enabled: u64,
    enabled_mask: u64,
    dividers: BTreeMap<u32, u32>,
}

impl ClockGate {
    /// Create a clock gate controller with `num_clocks` clocks (clamped to `1..=64`).
    #[must_use]
    pub fn new(name: impl Into<String>, num_clocks: u32, initial_enabled: u64) -> Self {
        let n = num_clocks.clamp(1, MAX_SOC_DOMAINS as u32);
        let mask = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
        let init = initial_enabled & mask;
        Self {
            name: name.into(),
            num_clocks: n,
            initial_enabled: init,
            enabled_mask: init,
            dividers: BTreeMap::new(),
        }
    }

    fn domain_mask(&self) -> u64 {
        if self.num_clocks >= 64 {
            u64::MAX
        } else {
            (1u64 << self.num_clocks) - 1
        }
    }

    /// Return `true` if clock `id` is currently enabled.
    #[must_use]
    pub fn is_enabled(&self, id: u32) -> bool {
        id < self.num_clocks && ((self.enabled_mask >> id) & 1) != 0
    }

    /// Return the configured integer divider for clock `id` (defaults to `1`).
    #[must_use]
    pub fn divider(&self, id: u32) -> u32 {
        self.dividers.get(&id).copied().unwrap_or(1)
    }

    /// Return the enabled bitmask.
    #[must_use]
    pub const fn enabled_mask(&self) -> u64 {
        self.enabled_mask
    }
}

impl Peripheral for ClockGate {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }

    fn size(&self) -> u64 {
        SOC_CTRL_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let val: u32 = match offset {
            CLK_REG_ENABLE_LO => self.enabled_mask as u32,
            CLK_REG_ENABLE_HI => (self.enabled_mask >> 32) as u32,
            o if o >= CLK_REG_DIV_BASE && (o - CLK_REG_DIV_BASE) < 256 => {
                let id = ((o - CLK_REG_DIV_BASE) / 4) as u32;
                self.divider(id)
            }
            _ => 0,
        };
        write_le_u32(val, buf);
        Ok(())
    }

    fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let val = read_le_u32(data);
        let mask = self.domain_mask();
        match offset {
            CLK_REG_ENABLE_LO => {
                self.enabled_mask =
                    ((self.enabled_mask & 0xffff_ffff_0000_0000) | u64::from(val)) & mask;
            }
            CLK_REG_ENABLE_HI => {
                self.enabled_mask =
                    ((self.enabled_mask & 0x0000_0000_ffff_ffff) | (u64::from(val) << 32)) & mask;
            }
            o if o >= CLK_REG_DIV_BASE && (o - CLK_REG_DIV_BASE) < 256 => {
                let id = ((o - CLK_REG_DIV_BASE) / 4) as u32;
                if id < self.num_clocks {
                    let _prev = self.dividers.insert(id, val.max(1));
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.enabled_mask = self.initial_enabled;
        self.dividers.clear();
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard_save(&self.name, self)
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let mut decoded: Self = postcard_load(&self.name, data)?;
        if decoded.num_clocks != self.num_clocks {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: format!(
                    "expected {} clocks, got {}",
                    self.num_clocks, decoded.num_clocks
                ),
            });
        }
        if decoded
            .dividers
            .iter()
            .any(|(&id, &div)| id >= decoded.num_clocks || div == 0)
        {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: "invalid clock divider entry in snapshot".to_string(),
            });
        }
        let mask = decoded.domain_mask();
        decoded.initial_enabled &= mask;
        decoded.enabled_mask &= mask;
        decoded.name = self.name.clone();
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

/// Clean-room persistent byte-addressed NVRAM with optional write-lock protection.
///
/// Unlike RAM, [`Peripheral::reset`] preserves stored bytes (simulating battery/flash-backed
/// non-volatile storage) and clears only a non-sticky lock unless configured locked.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Nvram {
    name: String,
    data: Vec<u8>,
    write_locked: bool,
}

impl Nvram {
    /// Allocate a zero-initialized [`Nvram`] of `size` bytes (clamped to `1..=16 MiB`).
    #[must_use]
    pub fn new(name: impl Into<String>, size: usize) -> Self {
        Self {
            name: name.into(),
            data: vec![0u8; size.clamp(1, MAX_NVRAM_BYTES)],
            write_locked: false,
        }
    }

    /// Construct an [`Nvram`] pre-populated with `initial` bytes (truncated to `16 MiB`).
    #[must_use]
    pub fn from_bytes(name: impl Into<String>, initial: &[u8]) -> Self {
        let len = initial.len().clamp(1, MAX_NVRAM_BYTES);
        let mut data = vec![0u8; len];
        let copy = initial.len().min(len);
        data[..copy].copy_from_slice(&initial[..copy]);
        Self {
            name: name.into(),
            data,
            write_locked: false,
        }
    }

    /// Lock or unlock guest writes to this NVRAM.
    pub fn set_write_locked(&mut self, locked: bool) {
        self.write_locked = locked;
    }

    /// Return `true` when guest writes are locked.
    #[must_use]
    pub const fn is_write_locked(&self) -> bool {
        self.write_locked
    }

    /// Borrow the full NVRAM contents.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Overwrite bytes starting at `offset` (host bypasses `write_locked`).
    pub fn write_host(&mut self, offset: usize, src: &[u8]) -> Result<(), BusError> {
        let end = offset
            .checked_add(src.len())
            .filter(|&e| e <= self.data.len())
            .ok_or(BusError::Overflow {
                addr: offset as u64,
                size: src.len() as u64,
            })?;
        self.data[offset..end].copy_from_slice(src);
        Ok(())
    }
}

impl Peripheral for Nvram {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }

    fn size(&self) -> u64 {
        self.data.len() as u64
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let start = usize::try_from(offset).map_err(|_| BusError::Unmapped { addr: offset })?;
        let end = start
            .checked_add(buf.len())
            .filter(|&e| e <= self.data.len())
            .ok_or(BusError::Unmapped { addr: offset })?;
        buf.copy_from_slice(&self.data[start..end]);
        Ok(())
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        if self.write_locked {
            return Err(BusError::TrustViolation {
                addr: txn.addr,
                reason: format!("NVRAM `{}` is write-locked", self.name),
            });
        }
        let start = usize::try_from(offset).map_err(|_| BusError::Unmapped { addr: offset })?;
        let end = start
            .checked_add(data.len())
            .filter(|&e| e <= self.data.len())
            .ok_or(BusError::Unmapped { addr: offset })?;
        self.data[start..end].copy_from_slice(data);
        Ok(())
    }

    fn reset(&mut self) -> Result<(), BusError> {
        // Non-volatile storage retains bytes across soft resets.
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard_save(&self.name, self)
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let mut decoded: Self = postcard_load(&self.name, data)?;
        if decoded.data.len() != self.data.len() {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: format!(
                    "expected {} NVRAM bytes, got {}",
                    self.data.len(),
                    decoded.data.len()
                ),
            });
        }
        decoded.name = self.name.clone();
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

/// Source key identifying an interrupt line in [`IrqRouter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct IrqSource {
    /// Interrupt domain identifier (e.g. `0` = SoC fabric, `1` = coprocessor cluster).
    pub domain: u16,
    /// Source IRQ line number within `domain`.
    pub irq: u32,
}

/// Destination entry inside [`IrqRouter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct IrqTarget {
    /// Target chip inside a [`crate::Machine`].
    pub chip: ChipId,
    /// Target IRQ line number delivered to `chip`.
    pub irq: u32,
}

/// One configured route inside [`IrqRouter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IrqRoute {
    /// Source `(domain, irq)`.
    pub source: IrqSource,
    /// Target `(chip, irq)`.
    pub target: IrqTarget,
    /// Whether this route forwards asserted interrupts.
    pub enabled: bool,
}

/// Multi-domain SoC interrupt routing matrix mapping `(domain, irq)` to `(ChipId, irq)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IrqRouter {
    name: String,
    routes: BTreeMap<IrqSource, Vec<IrqTarget>>,
    masked: BTreeSet<IrqSource>,
    pending: BTreeSet<IrqSource>,
    delivered_count: u64,
}

impl IrqRouter {
    /// Create an empty multi-domain IRQ router.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            routes: BTreeMap::new(),
            masked: BTreeSet::new(),
            pending: BTreeSet::new(),
            delivered_count: 0,
        }
    }

    /// Add a route from `source` to `target` (idempotent; capped at [`MAX_IRQ_ROUTES`]).
    pub fn add_route(&mut self, source: IrqSource, target: IrqTarget) -> Result<(), BusError> {
        if self
            .routes
            .get(&source)
            .is_some_and(|targets| targets.contains(&target))
        {
            return Ok(());
        }
        let total: usize = self.routes.values().map(Vec::len).sum();
        if total >= MAX_IRQ_ROUTES {
            return Err(BusError::DeviceFault {
                component: self.name.clone(),
                msg: format!("IRQ router exceeded {MAX_IRQ_ROUTES} routes"),
            });
        }
        let entry = self.routes.entry(source).or_default();
        entry.push(target);
        entry.sort();
        Ok(())
    }

    /// Mask (`masked = true`) or unmask `source`.
    pub fn set_masked(&mut self, source: IrqSource, masked: bool) {
        if masked {
            if self.masked.len() < MAX_IRQ_ROUTES || self.masked.contains(&source) {
                let _ins = self.masked.insert(source);
            }
        } else {
            let _rem = self.masked.remove(&source);
        }
    }

    /// Assert `source`, latching it pending until drained.
    pub fn assert_irq(&mut self, source: IrqSource) {
        if self.pending.len() < MAX_IRQ_ROUTES || self.pending.contains(&source) {
            let _ins = self.pending.insert(source);
        }
    }

    /// Drain all currently pending, unmasked sources and return their target `(chip, irq)` pairs.
    pub fn drain_targets(&mut self) -> Vec<IrqTarget> {
        let mut ready = Vec::new();
        let sources: Vec<IrqSource> = self
            .pending
            .iter()
            .copied()
            .filter(|s| !self.masked.contains(s))
            .collect();
        for src in sources {
            let _rem = self.pending.remove(&src);
            if let Some(targets) = self.routes.get(&src) {
                for &t in targets {
                    ready.push(t);
                    self.delivered_count = self.delivered_count.saturating_add(1);
                }
            }
        }
        ready
    }

    /// Return total routed interrupt deliveries drained so far.
    #[must_use]
    pub const fn delivered_count(&self) -> u64 {
        self.delivered_count
    }

    /// Return the currently configured routes in deterministic order.
    #[must_use]
    pub fn routes(&self) -> Vec<IrqRoute> {
        let mut out = Vec::new();
        for (&source, targets) in &self.routes {
            let enabled = !self.masked.contains(&source);
            for &target in targets {
                out.push(IrqRoute {
                    source,
                    target,
                    enabled,
                });
            }
        }
        out
    }
}

impl Peripheral for IrqRouter {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }

    fn size(&self) -> u64 {
        SOC_CTRL_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let val: u32 = match offset {
            0x00 => self.pending.len() as u32,
            0x04 => self.masked.len() as u32,
            0x08 => self.delivered_count as u32,
            _ => 0,
        };
        write_le_u32(val, buf);
        Ok(())
    }

    fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let val = read_le_u32(data);
        // MMIO trigger at offset 0x10: upper 16 bits = domain, lower 16 bits = irq.
        let src = IrqSource {
            domain: (val >> 16) as u16,
            irq: val & 0xffff,
        };
        match offset {
            0x10 => self.assert_irq(src),
            0x14 => self.set_masked(src, true),
            0x18 => self.set_masked(src, false),
            _ => {}
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.pending.clear();
        self.masked.clear();
        self.delivered_count = 0;
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard_save(&self.name, self)
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let mut decoded: Self = postcard_load(&self.name, data)?;
        let total: usize = decoded.routes.values().map(Vec::len).sum();
        if decoded.routes.len() > MAX_IRQ_ROUTES
            || decoded.routes.values().any(Vec::is_empty)
            || total > MAX_IRQ_ROUTES
            || decoded.masked.len() > MAX_IRQ_ROUTES
            || decoded.pending.len() > MAX_IRQ_ROUTES
        {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: format!("IRQ router state invalid or exceeds {MAX_IRQ_ROUTES} entries"),
            });
        }
        decoded.name = self.name.clone();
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

fn postcard_save<T: Serialize>(name: &str, val: &T) -> Result<Vec<u8>, BusError> {
    postcard::to_allocvec(val).map_err(|e| BusError::SnapshotCorrupt {
        component: name.to_string(),
        msg: e.to_string(),
    })
}

fn postcard_load<T: for<'de> Deserialize<'de>>(name: &str, data: &[u8]) -> Result<T, BusError> {
    let (decoded, trailing): (T, &[u8]) =
        postcard::take_from_bytes(data).map_err(|e| BusError::SnapshotCorrupt {
            component: name.to_string(),
            msg: e.to_string(),
        })?;
    if !trailing.is_empty() {
        return Err(BusError::SnapshotCorrupt {
            component: name.to_string(),
            msg: "trailing bytes in SoC peripheral snapshot".to_string(),
        });
    }
    Ok(decoded)
}

fn read_le_u32(data: &[u8]) -> u32 {
    let mut raw = [0u8; 4];
    let n = data.len().min(4);
    raw[..n].copy_from_slice(&data[..n]);
    u32::from_le_bytes(raw)
}

fn write_le_u32(val: u32, buf: &mut [u8]) {
    let raw = val.to_le_bytes();
    let n = buf.len().min(4);
    buf[..n].copy_from_slice(&raw[..n]);
    if n < buf.len() {
        buf[n..].fill(0);
    }
}

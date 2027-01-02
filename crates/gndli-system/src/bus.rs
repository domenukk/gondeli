//! Non-overlapping physical bus router, [`Peripheral`] trait, and checked MMIO dispatch.

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::BTreeMap;

use gndli_sleigh::ExecutionFidelity;

use crate::fidelity::{FidelityRecorder, StubOverride};
use crate::time::SimTime;
use crate::trust::{BusFirewall, BusTxn, SharedFabricFirewall};

/// Typed errors returned by [`Peripheral`] implementations and [`BusRouter`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum BusError {
    /// No peripheral covers the requested physical address range.
    #[error("unmapped bus address {addr:#x}")]
    Unmapped {
        /// Faulting physical address.
        addr: u64,
    },
    /// Attempted to map a region overlapping an existing peripheral.
    #[error("bus mapping {start:#x}+{size:#x} overlaps existing `{existing}`")]
    Overlap {
        /// Requested start address.
        start: u64,
        /// Requested region length in bytes.
        size: u64,
        /// Name of the conflicting peripheral.
        existing: String,
    },
    /// Address plus size overflowed `u64`.
    #[error("bus address overflow at {addr:#x} + {size:#x}")]
    Overflow {
        /// Base address.
        addr: u64,
        /// Byte length.
        size: u64,
    },
    /// Mapping or access size was zero or invalid.
    #[error("invalid bus access/mapping size {size}")]
    InvalidSize {
        /// Invalid byte length.
        size: u64,
    },
    /// Write attempted to a read-only register or device.
    #[error("write to read-only bus address {addr:#x}")]
    ReadOnly {
        /// Faulting physical address.
        addr: u64,
    },
    /// Read attempted from a write-only register or device.
    #[error("read from write-only bus address {addr:#x}")]
    WriteOnly {
        /// Faulting physical address.
        addr: u64,
    },
    /// Rejected by [`BusFirewall`] or a peripheral's own security check.
    #[error("trust violation at {addr:#x}: {reason}")]
    TrustViolation {
        /// Faulting physical address.
        addr: u64,
        /// Denial explanation.
        reason: String,
    },
    /// Peripheral or register is explicitly unmodeled (and has no stub override).
    #[error("unmodeled access to `{component}` at {addr:#x}")]
    Unmodeled {
        /// Faulting physical address.
        addr: u64,
        /// Component or register name.
        component: String,
    },
    /// Device-internal fault.
    #[error("device fault in `{component}`: {msg}")]
    DeviceFault {
        /// Peripheral name.
        component: String,
        /// Diagnostic message.
        msg: String,
    },
    /// A `GndliPluginV1` callback panicked across the FFI boundary (caught via `catch_unwind`).
    #[error("plugin `{component}` panicked in callback")]
    PluginPanic {
        /// Plugin name.
        component: String,
    },
    /// Peripheral does not implement deterministic snapshot/restore (e.g. null FFI callbacks).
    #[error("snapshot unsupported by `{component}`")]
    SnapshotUnsupported {
        /// Peripheral name.
        component: String,
    },
    /// Peripheral snapshot payload failed validation during `restore`.
    #[error("corrupt snapshot for `{component}`: {msg}")]
    SnapshotCorrupt {
        /// Peripheral name.
        component: String,
        /// Diagnostic detail.
        msg: String,
    },
}

/// Safe Rust trait implemented by all MMIO peripherals, shared memories, and plugins.
pub trait Peripheral: Send + Sync + Any {
    /// Return the human-readable peripheral name (used for logs and fidelity accounting).
    fn name(&self) -> &str;

    /// Return the honest [`ExecutionFidelity`] of this peripheral model.
    fn fidelity(&self) -> ExecutionFidelity;

    /// Return the total MMIO aperture size in bytes (must be `> 0`).
    fn size(&self) -> u64;

    /// Read `buf.len()` bytes starting at `offset` (relative to the peripheral's base address).
    fn read(&mut self, offset: u64, txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError>;

    /// Write `data` starting at `offset` (relative to the peripheral's base address).
    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError>;

    /// Advance device state to virtual timestamp `now`.
    fn tick(&mut self, _now: SimTime) -> Result<(), BusError> {
        Ok(())
    }

    /// Return the highest-priority currently asserted IRQ number, if any.
    fn pending_irq(&self) -> Option<u32> {
        None
    }

    /// Return all currently asserted IRQ numbers in deterministic order.
    fn pending_irqs(&self) -> Vec<u32> {
        self.pending_irq().into_iter().collect()
    }

    /// Reset the peripheral to its power-on state.
    fn reset(&mut self) -> Result<(), BusError>;

    /// Return `true` if this peripheral supports deterministic snapshot/restore and TTD.
    fn ttd_supported(&self) -> bool {
        true
    }

    /// Serialize complete internal state for deterministic CoW/TTD snapshots.
    fn snapshot(&self) -> Result<Vec<u8>, BusError>;

    /// Restore complete internal state from bytes previously returned by [`Self::snapshot`].
    fn restore(&mut self, data: &[u8]) -> Result<(), BusError>;

    /// Upcast to `&dyn Any` for typed board inspection.
    fn as_any(&self) -> &dyn Any;

    /// Upcast to `&mut dyn Any` for typed board configuration.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Metadata descriptor for a mapped peripheral inside [`BusRouter`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BusMappingInfo {
    /// Inclusive physical base address.
    pub base: u64,
    /// Aperture size in bytes.
    pub size: u64,
    /// Peripheral name.
    pub name: String,
    /// Peripheral's declared fidelity.
    pub fidelity: ExecutionFidelity,
}

struct BusMapping {
    base: u64,
    size: u64,
    fidelity_key: (String, ExecutionFidelity),
    device: Box<dyn Peripheral>,
}

/// Sorted, strictly non-overlapping physical MMIO bus router with optional [`BusFirewall`],
/// explicit stub overrides, and [`FidelityRecorder`].
#[derive(Default)]
pub struct BusRouter {
    mappings: Vec<BusMapping>,
    last_hit_idx: usize,
    firewall: Option<BusFirewall>,
    fabric_firewall: Option<SharedFabricFirewall>,
    fidelity: FidelityRecorder,
    stub_overrides: Vec<StubOverride>,
}

impl core::fmt::Debug for BusRouter {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BusRouter")
            .field("mappings", &self.mappings.len())
            .field("has_firewall", &self.firewall.is_some())
            .field("has_fabric_firewall", &self.fabric_firewall.is_some())
            .field("stub_overrides", &self.stub_overrides.len())
            .finish()
    }
}

impl BusRouter {
    /// Create an empty bus router with no firewall.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach or replace the optional [`BusFirewall`].
    pub fn set_firewall(&mut self, firewall: Option<BusFirewall>) {
        self.firewall = firewall;
    }

    /// Borrow the attached [`BusFirewall`], if any.
    #[must_use]
    pub const fn firewall(&self) -> Option<&BusFirewall> {
        self.firewall.as_ref()
    }

    /// Mutably borrow the attached [`BusFirewall`], if any.
    pub fn firewall_mut(&mut self) -> Option<&mut BusFirewall> {
        self.firewall.as_mut()
    }

    /// Attach or replace the optional shared [`SharedFabricFirewall`].
    pub fn set_fabric_firewall(&mut self, fw: Option<SharedFabricFirewall>) {
        self.fabric_firewall = fw;
    }

    /// Borrow the attached [`SharedFabricFirewall`], if any.
    #[must_use]
    pub const fn fabric_firewall(&self) -> Option<&SharedFabricFirewall> {
        self.fabric_firewall.as_ref()
    }

    /// Return `true` if the local or shared firewall configures any PC-range, alignment,
    /// or access-width rule.
    #[must_use]
    pub fn has_pc_or_width_firewall_rules(&self) -> bool {
        self.firewall
            .as_ref()
            .is_some_and(BusFirewall::has_pc_or_width_rules)
            || self
                .fabric_firewall
                .as_ref()
                .is_some_and(SharedFabricFirewall::has_pc_or_width_rules)
    }

    /// Borrow the [`FidelityRecorder`].
    #[must_use]
    pub const fn fidelity(&self) -> &FidelityRecorder {
        &self.fidelity
    }

    /// Mutably borrow the [`FidelityRecorder`].
    pub fn fidelity_mut(&mut self) -> &mut FidelityRecorder {
        &mut self.fidelity
    }

    /// Register an explicit [`StubOverride`] covering an unmodeled range.
    pub fn add_stub_override(&mut self, stub: StubOverride) -> Result<(), BusError> {
        let _end = checked_end(stub.start, stub.size)?;
        self.fidelity.add_stub_override(stub.clone());
        self.stub_overrides.push(stub);
        Ok(())
    }

    /// Map `device` at `[base, base + device.size())`, rejecting zero sizes, address
    /// overflow, and any overlap with existing mappings.
    pub fn map(&mut self, base: u64, device: Box<dyn Peripheral>) -> Result<(), BusError> {
        let size = device.size();
        let end = checked_end(base, size)?;
        let pos = self.mappings.partition_point(|m| m.base < base);
        if pos > 0 {
            let prev = &self.mappings[pos - 1];
            let prev_end = prev.base.saturating_add(prev.size);
            if prev_end > base {
                return Err(BusError::Overlap {
                    start: base,
                    size,
                    existing: prev.device.name().to_string(),
                });
            }
        }
        if let Some(next) = self.mappings.get(pos)
            && next.base < end
        {
            return Err(BusError::Overlap {
                start: base,
                size,
                existing: next.device.name().to_string(),
            });
        }
        let fidelity_key = (device.name().to_string(), device.fidelity());
        self.mappings.insert(
            pos,
            BusMapping {
                base,
                size,
                fidelity_key,
                device,
            },
        );
        self.last_hit_idx = pos;
        Ok(())
    }

    /// Unmap the peripheral whose base address equals `base`.
    pub fn unmap(&mut self, base: u64) -> Option<Box<dyn Peripheral>> {
        let idx = self.find_exact_idx(base)?;
        let removed = self.mappings.remove(idx);
        self.last_hit_idx = 0;
        Some(removed.device)
    }

    /// Return `true` if `addr` falls within any mapped peripheral.
    #[must_use]
    pub fn contains(&self, addr: u64) -> bool {
        self.find_mapping_idx(addr, 1).is_some()
    }

    /// Return `true` if `addr` falls within a mapped peripheral or a configured stub override.
    #[must_use]
    pub fn contains_or_stub(&self, addr: u64) -> bool {
        self.contains(addr) || self.stub_overrides.iter().any(|s| s.covers(addr, 1))
    }

    /// Return `(base, size)` of the mapped peripheral or stub override covering `addr`, if any.
    #[must_use]
    pub(crate) fn covering_range_or_stub(&self, addr: u64) -> Option<(u64, u64)> {
        if let Some(idx) = self.find_mapping_idx(addr, 1)
            && let Some(mapping) = self.mappings.get(idx)
        {
            return Some((mapping.base, mapping.size));
        }
        self.stub_overrides
            .iter()
            .find(|s| s.covers(addr, 1))
            .map(|s| (s.start, s.size))
    }

    /// Return `true` if `[addr, addr + len)` overlaps any mapped peripheral or stub override.
    #[must_use]
    pub fn overlaps_any(&self, addr: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let end = addr.saturating_add(len);
        let pos = self.mappings.partition_point(|m| m.base <= addr);
        if pos > 0 {
            let prev = &self.mappings[pos - 1];
            if prev.base.saturating_add(prev.size) > addr {
                return true;
            }
        }
        if let Some(next) = self.mappings.get(pos)
            && next.base < end
        {
            return true;
        }
        self.stub_overrides
            .iter()
            .any(|s| s.size > 0 && addr < s.start.saturating_add(s.size) && s.start < end)
    }

    /// Return `true` if `[addr, addr + len)` fits completely inside a single mapped peripheral
    /// or a single configured stub override (with no `u64` overflow).
    #[must_use]
    pub fn fully_covered_single(&self, addr: u64, len: u64) -> bool {
        if len == 0 || addr.checked_add(len).is_none() {
            return false;
        }
        self.find_mapping_idx(addr, len).is_some()
            || self.stub_overrides.iter().any(|s| s.covers(addr, len))
    }

    /// Borrow all configured [`StubOverride`] descriptors.
    #[must_use]
    pub fn stub_overrides(&self) -> &[StubOverride] {
        &self.stub_overrides
    }

    /// Visit each mapped peripheral's `(base, size)` without allocating.
    pub(crate) fn for_each_mapping_range(&self, mut f: impl FnMut(u64, u64)) {
        for m in &self.mappings {
            f(m.base, m.size);
        }
    }

    /// Visit each mapped `(base, &dyn Peripheral)` without allocating.
    pub(crate) fn for_each_device(&self, mut f: impl FnMut(u64, &dyn Peripheral)) {
        for m in &self.mappings {
            f(m.base, m.device.as_ref());
        }
    }

    /// Return metadata for all mapped peripherals in ascending base-address order.
    #[must_use]
    pub fn mappings_info(&self) -> Vec<BusMappingInfo> {
        self.mappings
            .iter()
            .map(|m| BusMappingInfo {
                base: m.base,
                size: m.size,
                name: m.device.name().to_string(),
                fidelity: m.device.fidelity(),
            })
            .collect()
    }

    /// Borrow the peripheral mapped at `base` (exact base address).
    #[must_use]
    pub fn device_at(&self, base: u64) -> Option<&dyn Peripheral> {
        let idx = self.find_exact_idx(base)?;
        Some(self.mappings[idx].device.as_ref())
    }

    /// Mutably borrow the peripheral mapped at `base` (exact base address).
    pub fn device_at_mut(&mut self, base: u64) -> Option<&mut dyn Peripheral> {
        let idx = self.find_exact_idx(base)?;
        Some(self.mappings[idx].device.as_mut())
    }

    /// Mutably borrow the peripheral whose aperture covers `addr`, if any.
    pub fn device_covering_mut(&mut self, addr: u64) -> Option<&mut dyn Peripheral> {
        let idx = self.find_mapping_idx(addr, 1)?;
        self.last_hit_idx = idx;
        Some(self.mappings[idx].device.as_mut())
    }

    /// Borrow the peripheral mapped at `base` downcast to concrete type `P`.
    #[must_use]
    pub fn device_as<P: Peripheral + 'static>(&self, base: u64) -> Option<&P> {
        self.device_at(base)?.as_any().downcast_ref::<P>()
    }

    /// Mutably borrow the peripheral mapped at `base` downcast to concrete type `P`.
    pub fn device_as_mut<P: Peripheral + 'static>(&mut self, base: u64) -> Option<&mut P> {
        self.device_at_mut(base)?.as_any_mut().downcast_mut::<P>()
    }

    /// Borrow the base address of the first peripheral whose name matches `name`.
    #[must_use]
    pub fn base_of(&self, name: &str) -> Option<u64> {
        self.mappings
            .iter()
            .find(|m| m.device.name() == name)
            .map(|m| m.base)
    }

    /// Return `true` if every mapped peripheral supports deterministic snapshot/restore.
    #[must_use]
    pub fn ttd_supported(&self) -> bool {
        self.mappings.iter().all(|m| m.device.ttd_supported())
    }

    /// Check range validity, firewall policy, and mapping existence without mutating device state.
    pub fn check_access(&mut self, txn: &BusTxn) -> Result<(), BusError> {
        let len = u64::from(txn.size);
        let _end = checked_end(txn.addr, len)?;
        self.check_firewalls(txn)?;
        if self.find_mapping_idx(txn.addr, len).is_some() || self.find_stub(txn.addr, len).is_some()
        {
            Ok(())
        } else {
            Err(BusError::Unmapped { addr: txn.addr })
        }
    }

    /// Perform a checked, firewall-gated read into `buf`.
    pub fn read(&mut self, txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let len = buf.len() as u64;
        if len != u64::from(txn.size) {
            return Err(BusError::InvalidSize { size: len });
        }
        let _end = checked_end(txn.addr, len)?;
        self.check_firewalls(txn)?;
        if let Some(idx) = self.find_mapping_idx(txn.addr, len) {
            self.last_hit_idx = idx;
            return self.dispatch_mapped_read(idx, txn, len, buf);
        }
        if let Some(stub) = self.find_stub(txn.addr, len).cloned() {
            fill_stub_bytes(stub.read_value, buf);
            self.fidelity
                .record(&stub.component, ExecutionFidelity::Stubbed);
            return Ok(());
        }
        Err(BusError::Unmapped { addr: txn.addr })
    }

    /// Single-lookup fast path for JIT MMIO reads: returns `None` without mutating firewall audit
    /// logs when `[txn.addr, txn.addr + buf.len())` is unmapped or denied by a firewall (so the
    /// slow path records the denial once and delivers the exact architectural trap).
    #[cfg(any(feature = "jit", feature = "wasm-jit"))]
    pub(crate) fn try_read_mapped(
        &mut self,
        txn: &BusTxn,
        buf: &mut [u8],
    ) -> Option<Result<(), BusError>> {
        let len = buf.len() as u64;
        let idx = self.find_mapping_idx(txn.addr, len)?;
        self.last_hit_idx = idx;
        if !self.check_firewalls_allow_only(txn) {
            return None;
        }
        Some(self.dispatch_mapped_read(idx, txn, len, buf))
    }

    /// Perform a checked, firewall-gated write from `data`.
    pub fn write(&mut self, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let len = data.len() as u64;
        if len != u64::from(txn.size) {
            return Err(BusError::InvalidSize { size: len });
        }
        let _end = checked_end(txn.addr, len)?;
        self.check_firewalls(txn)?;
        if let Some(idx) = self.find_mapping_idx(txn.addr, len) {
            self.last_hit_idx = idx;
            return self.dispatch_mapped_write(idx, txn, len, data);
        }
        if let Some(stub) = self.find_stub(txn.addr, len).cloned() {
            self.fidelity
                .record(&stub.component, ExecutionFidelity::Stubbed);
            return Ok(());
        }
        Err(BusError::Unmapped { addr: txn.addr })
    }

    /// Single-lookup fast path for JIT MMIO writes: returns `None` without mutating firewall audit
    /// logs when `[txn.addr, txn.addr + data.len())` is unmapped or denied by a firewall (so the
    /// slow path records the denial once and delivers the exact architectural trap).
    #[cfg(any(feature = "jit", feature = "wasm-jit"))]
    pub(crate) fn try_write_mapped(
        &mut self,
        txn: &BusTxn,
        data: &[u8],
    ) -> Option<Result<(), BusError>> {
        let len = data.len() as u64;
        let idx = self.find_mapping_idx(txn.addr, len)?;
        self.last_hit_idx = idx;
        if !self.check_firewalls_allow_only(txn) {
            return None;
        }
        Some(self.dispatch_mapped_write(idx, txn, len, data))
    }

    fn dispatch_mapped_read(
        &mut self,
        idx: usize,
        txn: &BusTxn,
        len: u64,
        buf: &mut [u8],
    ) -> Result<(), BusError> {
        let mapping = &mut self.mappings[idx];
        let offset = txn.addr - mapping.base;
        let res = mapping.device.read(offset, txn, buf);
        let info = AccessCompletion {
            fidelity_key: &mapping.fidelity_key,
            addr: txn.addr,
            len,
            is_read: true,
        };
        finish_access_checked(&mut self.fidelity, &self.stub_overrides, info, buf, res)
    }

    fn dispatch_mapped_write(
        &mut self,
        idx: usize,
        txn: &BusTxn,
        len: u64,
        data: &[u8],
    ) -> Result<(), BusError> {
        let mapping = &mut self.mappings[idx];
        let offset = txn.addr - mapping.base;
        let res = mapping.device.write(offset, txn, data);
        let info = AccessCompletion {
            fidelity_key: &mapping.fidelity_key,
            addr: txn.addr,
            len,
            is_read: false,
        };
        let mut empty = [];
        finish_access_checked(
            &mut self.fidelity,
            &self.stub_overrides,
            info,
            &mut empty,
            res,
        )
    }

    /// Convenience little-endian 32-bit read (updates `txn.size = 4`).
    pub fn read_u32(&mut self, mut txn: BusTxn) -> Result<u32, BusError> {
        txn.size = 4;
        let mut buf = [0u8; 4];
        self.read(&txn, &mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    /// Convenience little-endian 32-bit write (updates `txn.size = 4`).
    pub fn write_u32(&mut self, mut txn: BusTxn, val: u32) -> Result<(), BusError> {
        txn.size = 4;
        self.write(&txn, &val.to_le_bytes())
    }

    /// Convenience little-endian 64-bit read (updates `txn.size = 8`).
    pub fn read_u64(&mut self, mut txn: BusTxn) -> Result<u64, BusError> {
        txn.size = 8;
        let mut buf = [0u8; 8];
        self.read(&txn, &mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    /// Convenience little-endian 64-bit write (updates `txn.size = 8`).
    pub fn write_u64(&mut self, mut txn: BusTxn, val: u64) -> Result<(), BusError> {
        txn.size = 8;
        self.write(&txn, &val.to_le_bytes())
    }

    /// Advance every mapped peripheral to `now` in deterministic ascending base-address order.
    pub fn tick_all(&mut self, now: SimTime) -> Result<(), BusError> {
        for mapping in &mut self.mappings {
            mapping.device.tick(now)?;
        }
        Ok(())
    }

    /// Collect all pending IRQs across mapped peripherals in deterministic order.
    #[must_use]
    pub fn collect_pending_irqs(&self) -> Vec<u32> {
        let mut irqs = Vec::new();
        for mapping in &self.mappings {
            for irq in mapping.device.pending_irqs() {
                if !irqs.contains(&irq) {
                    irqs.push(irq);
                }
            }
        }
        irqs.sort_unstable();
        irqs
    }

    /// Reset every mapped peripheral in deterministic ascending base-address order.
    pub fn reset_all(&mut self) -> Result<(), BusError> {
        for mapping in &mut self.mappings {
            mapping.device.reset()?;
        }
        Ok(())
    }

    /// Capture snapshots of all mapped peripherals keyed by base address.
    pub fn snapshot_all(&self) -> Result<BTreeMap<u64, Vec<u8>>, BusError> {
        let mut snaps = BTreeMap::new();
        for mapping in &self.mappings {
            if !mapping.device.ttd_supported() {
                return Err(BusError::SnapshotUnsupported {
                    component: mapping.device.name().to_string(),
                });
            }
            let bytes = mapping.device.snapshot()?;
            let _prev = snaps.insert(mapping.base, bytes);
        }
        Ok(snaps)
    }

    /// Restore snapshots of all mapped peripherals from a map produced by [`Self::snapshot_all`].
    pub fn restore_all(&mut self, snaps: &BTreeMap<u64, Vec<u8>>) -> Result<(), BusError> {
        for mapping in &mut self.mappings {
            let base = mapping.base;
            let data = snaps.get(&base).ok_or_else(|| BusError::SnapshotCorrupt {
                component: mapping.device.name().to_string(),
                msg: format!("missing snapshot for mapping at {base:#x}"),
            })?;
            mapping.device.restore(data)?;
        }
        Ok(())
    }

    #[cfg(any(feature = "jit", feature = "wasm-jit"))]
    fn check_firewalls_allow_only(&mut self, txn: &BusTxn) -> bool {
        if let Some(fw) = &self.firewall
            && fw.check_ro(txn).is_err()
        {
            return false;
        }
        if let Some(fw) = &self.fabric_firewall
            && fw.check_ro(txn).is_err()
        {
            return false;
        }
        if let Some(fw) = &mut self.firewall
            && fw.logs_allows()
            && fw.check(txn).is_err()
        {
            return false;
        }
        if let Some(fw) = &self.fabric_firewall
            && fw.logs_allows()
            && fw.check(txn).is_err()
        {
            return false;
        }
        true
    }

    fn check_firewalls(&mut self, txn: &BusTxn) -> Result<(), BusError> {
        if let Some(fw) = &mut self.firewall
            && let Err(reason) = fw.check(txn)
        {
            return Err(BusError::TrustViolation {
                addr: txn.addr,
                reason,
            });
        }
        if let Some(fw) = &self.fabric_firewall
            && let Err(reason) = fw.check(txn)
        {
            return Err(BusError::TrustViolation {
                addr: txn.addr,
                reason,
            });
        }
        Ok(())
    }

    #[inline]
    fn find_exact_idx(&self, base: u64) -> Option<usize> {
        let idx = self.mappings.partition_point(|m| m.base < base);
        self.mappings
            .get(idx)
            .is_some_and(|m| m.base == base)
            .then_some(idx)
    }

    #[inline]
    fn find_mapping_idx(&self, addr: u64, len: u64) -> Option<usize> {
        let end = addr.checked_add(len)?;
        if let Some(m) = self.mappings.get(self.last_hit_idx)
            && addr >= m.base
            && end <= m.base.saturating_add(m.size)
        {
            return Some(self.last_hit_idx);
        }
        let idx = self
            .mappings
            .partition_point(|m| m.base <= addr)
            .checked_sub(1)?;
        let mapping = &self.mappings[idx];
        let map_end = mapping.base.checked_add(mapping.size)?;
        if end <= map_end { Some(idx) } else { None }
    }

    fn find_stub(&self, addr: u64, len: u64) -> Option<&StubOverride> {
        self.stub_overrides.iter().find(|s| s.covers(addr, len))
    }
}

struct AccessCompletion<'a> {
    fidelity_key: &'a (String, ExecutionFidelity),
    addr: u64,
    len: u64,
    is_read: bool,
}

fn finish_access_checked(
    fidelity: &mut FidelityRecorder,
    stub_overrides: &[StubOverride],
    info: AccessCompletion<'_>,
    buf: &mut [u8],
    res: Result<(), BusError>,
) -> Result<(), BusError> {
    match res {
        Ok(()) => {
            fidelity.record_owned_key(info.fidelity_key);
            Ok(())
        }
        Err(BusError::Unmodeled { component, .. }) => {
            if let Some(stub) = stub_overrides
                .iter()
                .find(|s| s.covers(info.addr, info.len))
            {
                if info.is_read {
                    fill_stub_bytes(stub.read_value, buf);
                }
                fidelity.record(&stub.component, ExecutionFidelity::Stubbed);
                Ok(())
            } else {
                fidelity.record(&component, ExecutionFidelity::Unmodeled);
                Err(BusError::Unmodeled {
                    addr: info.addr,
                    component,
                })
            }
        }
        Err(err) => Err(err),
    }
}

/// Validate `len > 0` and `base + len <= u64::MAX`, returning the exclusive end offset.
pub fn checked_end(base: u64, len: u64) -> Result<u64, BusError> {
    if len == 0 {
        return Err(BusError::InvalidSize { size: 0 });
    }
    base.checked_add(len).ok_or(BusError::Overflow {
        addr: base,
        size: len,
    })
}

fn fill_stub_bytes(value: u64, buf: &mut [u8]) {
    let raw = value.to_le_bytes();
    for (i, slot) in buf.iter_mut().enumerate() {
        *slot = raw.get(i).copied().unwrap_or(0);
    }
}

/// Helper peripheral representing an explicitly unmodeled MMIO aperture (traps unless overridden).
#[derive(Clone, Debug)]
pub struct UnmodeledPeripheral {
    name: String,
    size: u64,
}

impl UnmodeledPeripheral {
    /// Create a new unmodeled MMIO range placeholder.
    #[must_use]
    pub fn new(name: impl Into<String>, size: u64) -> Self {
        Self {
            name: name.into(),
            size,
        }
    }
}

impl Peripheral for UnmodeledPeripheral {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Unmodeled
    }

    fn size(&self) -> u64 {
        self.size
    }

    fn read(&mut self, _offset: u64, txn: &BusTxn, _buf: &mut [u8]) -> Result<(), BusError> {
        Err(BusError::Unmodeled {
            addr: txn.addr,
            component: self.name.clone(),
        })
    }

    fn write(&mut self, _offset: u64, txn: &BusTxn, _data: &[u8]) -> Result<(), BusError> {
        Err(BusError::Unmodeled {
            addr: txn.addr,
            component: self.name.clone(),
        })
    }

    fn reset(&mut self) -> Result<(), BusError> {
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        Ok(Vec::new())
    }

    fn restore(&mut self, _data: &[u8]) -> Result<(), BusError> {
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Helper peripheral representing a deterministic stubbed MMIO aperture (always logs `Stubbed`).
#[derive(Clone, Debug)]
pub struct StubPeripheral {
    name: String,
    size: u64,
    read_value: u64,
}

impl StubPeripheral {
    /// Create a new stubbed MMIO placeholder returning `read_value` on reads.
    #[must_use]
    pub fn new(name: impl Into<String>, size: u64, read_value: u64) -> Self {
        Self {
            name: name.into(),
            size,
            read_value,
        }
    }
}

impl Peripheral for StubPeripheral {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Stubbed
    }

    fn size(&self) -> u64 {
        self.size
    }

    fn read(&mut self, _offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        fill_stub_bytes(self.read_value, buf);
        Ok(())
    }

    fn write(&mut self, _offset: u64, _txn: &BusTxn, _data: &[u8]) -> Result<(), BusError> {
        Ok(())
    }

    fn reset(&mut self) -> Result<(), BusError> {
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        Ok(Vec::new())
    }

    fn restore(&mut self, _data: &[u8]) -> Result<(), BusError> {
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

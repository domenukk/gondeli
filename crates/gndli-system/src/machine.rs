//! Deterministic multi-chip [`Machine`] orchestration and CoW snapshots.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use gndli_emu::{SharedRamRegion, SharedRamSnapshot};
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral, checked_end};
pub use crate::chip::{Chip, ChipConfig, ChipSnapshot, UserWatchpoint};
use crate::error::{SysError, SysExit};
use crate::fidelity::{FidelityRecorder, FidelityReport};
use crate::iommu::{SharedSmmu, SmmuV3};
use crate::iommu_extra::SharedIommu;
use crate::kmemleak::{
    DomainSwitchReport, KmemleakReport, SysSanitizerConfig, SysSanitizerReport, SysSanitizerSuite,
};
use crate::machine_cluster::{ChipCluster, MachineRamBinding};
use crate::smp::{DomainSlotKey, DomainSlotTable};
use crate::time::{
    ChipId, DEFAULT_QUANTUM_PS, DeterminismMode, EventKind, SimTime, TimeDomainSnapshot,
    VirtualTimeDomain,
};
use crate::trust::{SecurityState, SharedFabricFirewall};
use crate::world_taint::WorldTaintTracker;

/// Complete, deterministic snapshot of a multi-chip [`Machine`].
#[derive(Clone, Debug)]
pub struct MachineSnapshot {
    time: TimeDomainSnapshot,
    chips: BTreeMap<ChipId, ChipSnapshot>,
    smmus: BTreeMap<String, Vec<u8>>,
    iommus: BTreeMap<String, Vec<u8>>,
    fabric_firewall: Option<Vec<u8>>,
    shared_rams: BTreeMap<String, SharedRamSnapshot>,
    paused: bool,
    paused_chips: BTreeSet<ChipId>,
    fidelity: FidelityRecorder,
}

impl MachineSnapshot {
    /// Borrow the snapshot of `chip_id`, if present.
    #[must_use]
    pub fn chip_snapshot(&self, chip_id: ChipId) -> Option<&ChipSnapshot> {
        self.chips.get(&chip_id)
    }

    /// Mutably borrow the snapshot of `chip_id`, if present.
    pub fn chip_snapshot_mut(&mut self, chip_id: ChipId) -> Option<&mut ChipSnapshot> {
        self.chips.get_mut(&chip_id)
    }

    /// Borrow all serialized SMMU snapshots keyed by name.
    #[must_use]
    pub const fn smmu_snapshots(&self) -> &BTreeMap<String, Vec<u8>> {
        &self.smmus
    }

    /// Mutably borrow all serialized SMMU snapshots keyed by name.
    pub fn smmu_snapshots_mut(&mut self) -> &mut BTreeMap<String, Vec<u8>> {
        &mut self.smmus
    }

    /// Borrow all serialized generic IOMMU snapshots keyed by name.
    #[must_use]
    pub const fn iommu_snapshots(&self) -> &BTreeMap<String, Vec<u8>> {
        &self.iommus
    }

    /// Borrow all captured shared-RAM region snapshots keyed by name.
    #[must_use]
    pub const fn shared_ram_snapshots(&self) -> &BTreeMap<String, SharedRamSnapshot> {
        &self.shared_rams
    }

    /// Return `true` if the machine-wide pause flag was set when captured.
    #[must_use]
    pub const fn is_paused(&self) -> bool {
        self.paused
    }

    /// Borrow the set of individually paused chip identifiers when captured.
    #[must_use]
    pub const fn paused_chips(&self) -> &BTreeSet<ChipId> {
        &self.paused_chips
    }
}

/// Structured execution summary returned by [`Machine::run_quanta`] and [`Machine::run_until_halt`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunReport {
    /// Reason execution stopped.
    pub exit: SysExit,
    /// Simulated virtual time at exit.
    pub sim_time: SimTime,
    /// Number of scheduling quanta completed.
    pub quanta_executed: u64,
    /// Retired instructions per chip at exit.
    pub chip_insns: BTreeMap<ChipId, u64>,
    /// Aggregated honest execution-fidelity report.
    pub fidelity: FidelityReport,
    /// `true` iff every chip/peripheral supports deterministic TTD and mode is `StrictQuantum`.
    pub ttd_supported: bool,
    /// Canonical 256-bit BLAKE3 digest of full machine state at exit.
    pub state_digest: [u8; 32],
    /// `true` iff at least one chip exists and every chip is halted or sleeping in `WFI`/`WFE`,
    /// with at least one chip waiting for an interrupt.
    #[serde(default)]
    pub waiting_for_irq: bool,
    /// `true` iff at least one chip exists and every chip has halted.
    #[serde(default)]
    pub halted: bool,
}

/// Deterministic multi-chip full-system emulation machine.
pub struct Machine {
    pub(crate) time: VirtualTimeDomain,
    pub(crate) chips: BTreeMap<ChipId, Chip>,
    pub(crate) smmus: BTreeMap<String, SharedSmmu>,
    pub(crate) iommus: BTreeMap<String, SharedIommu>,
    pub(crate) fabric_firewall: Option<SharedFabricFirewall>,
    pub(crate) shared_rams: BTreeMap<String, SharedRamRegion>,
    pub(crate) shared_ram_bindings: Vec<MachineRamBinding>,
    pub(crate) clusters: BTreeMap<String, ChipCluster>,
    pub(crate) paused_chips: BTreeSet<ChipId>,
    pub(crate) paused: bool,
    pub(crate) taint_tracker: Option<Arc<Mutex<WorldTaintTracker>>>,
    pub(crate) sanitizer_suite: Option<Arc<Mutex<SysSanitizerSuite>>>,
    pub(crate) domain_slots: BTreeMap<ChipId, DomainSlotTable>,
    pub(crate) fidelity: FidelityRecorder,
    pub(crate) poisoned: bool,
    pub(crate) poison_reason: Option<String>,
    pub(crate) base_domain: Option<SecurityState>,
    pub(crate) shared_sram_regions: BTreeMap<u64, (u64, String)>,
}

impl core::fmt::Debug for Machine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Machine")
            .field("now", &self.time.now())
            .field("chips", &self.chips.len())
            .field("smmus", &self.smmus.len())
            .field("iommus", &self.iommus.len())
            .field("shared_rams", &self.shared_rams.len())
            .field("clusters", &self.clusters.len())
            .field("paused", &self.paused)
            .field("poisoned", &self.poisoned)
            .finish()
    }
}

impl Default for Machine {
    fn default() -> Self {
        Self::new()
    }
}

impl Machine {
    /// Create an empty machine with the default `10 us` quantum in `StrictQuantum` mode.
    #[must_use]
    pub fn new() -> Self {
        Self::with_quantum_ps(DEFAULT_QUANTUM_PS)
    }

    /// Create an empty machine with quantum `quantum_ps` picoseconds.
    #[must_use]
    pub fn with_quantum_ps(quantum_ps: u128) -> Self {
        Self {
            time: VirtualTimeDomain::new(quantum_ps),
            chips: BTreeMap::new(),
            smmus: BTreeMap::new(),
            iommus: BTreeMap::new(),
            fabric_firewall: None,
            shared_rams: BTreeMap::new(),
            shared_ram_bindings: Vec::new(),
            clusters: BTreeMap::new(),
            paused_chips: BTreeSet::new(),
            paused: false,
            taint_tracker: None,
            sanitizer_suite: None,
            domain_slots: BTreeMap::new(),
            fidelity: FidelityRecorder::new(),
            poisoned: false,
            poison_reason: None,
            base_domain: None,
            shared_sram_regions: BTreeMap::new(),
        }
    }

    /// Borrow the [`VirtualTimeDomain`].
    #[must_use]
    pub const fn time(&self) -> &VirtualTimeDomain {
        &self.time
    }

    /// Mutably borrow the [`VirtualTimeDomain`].
    pub fn time_mut(&mut self) -> &mut VirtualTimeDomain {
        &mut self.time
    }

    /// Return `true` if a prior `restore()` failed mid-way and latched the machine poisoned.
    #[must_use]
    pub const fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Return the diagnostic reason for the poison latch, if poisoned.
    #[must_use]
    pub fn poison_reason(&self) -> Option<&str> {
        if self.poisoned {
            Some(
                self.poison_reason
                    .as_deref()
                    .unwrap_or("partial restore failure"),
            )
        } else {
            None
        }
    }

    pub(crate) fn set_poisoned(&mut self, reason: String) {
        self.poisoned = true;
        self.poison_reason = Some(reason);
    }

    pub(crate) fn clear_poison(&mut self) {
        self.poisoned = false;
        self.poison_reason = None;
    }

    pub(crate) fn ensure_not_poisoned(&self) -> Result<(), SysError> {
        if let Some(reason) = self.poison_reason() {
            Err(SysError::Poisoned(reason.to_string()))
        } else {
            Ok(())
        }
    }

    /// Configure an optional `base_domain` guard enforced when registering chips via [`Self::add_chip`].
    pub fn set_base_domain(&mut self, domain: Option<SecurityState>) {
        self.base_domain = domain;
    }

    /// Return the configured optional `base_domain` guard.
    #[must_use]
    pub const fn base_domain(&self) -> Option<SecurityState> {
        self.base_domain
    }

    /// Register a tracked shared SRAM window `[base, base + size)`, rejecting overlaps with other
    /// shared SRAM regions or any already-registered chip's mapped peripherals (`PRPH`/`SRAM` guard).
    pub fn register_sram_region(
        &mut self,
        name: impl Into<String>,
        base: u64,
        size: u64,
    ) -> Result<(), SysError> {
        let end = checked_end(base, size)?;
        for (&eb, (es, ename)) in &self.shared_sram_regions {
            if base < eb.saturating_add(*es) && eb < end {
                return Err(SysError::Bus(BusError::Overlap {
                    start: base,
                    size,
                    existing: format!("SRAM `{ename}`"),
                }));
            }
        }
        for chip in self.chips.values() {
            if chip.bus().overlaps_any(base, size) {
                return Err(SysError::Bus(BusError::Overlap {
                    start: base,
                    size,
                    existing: format!("PRPH on {}", chip.id()),
                }));
            }
        }
        let _prev = self.shared_sram_regions.insert(base, (size, name.into()));
        Ok(())
    }

    /// Add a [`Chip`] to the machine, rejecting duplicate [`ChipId`]s, `PRPH`/`SRAM` overlaps,
    /// and conflicting `base_domain` assignments.
    pub fn add_chip(&mut self, mut chip: Chip) -> Result<(), SysError> {
        let id = chip.id();
        if self.chips.contains_key(&id) {
            return Err(SysError::DuplicateChip(id));
        }
        if chip.has_prph_sram_overlap() {
            return Err(SysError::InvalidConfig(format!(
                "{id} has overlapping PRPH and RAM/SRAM regions"
            )));
        }
        for (&sb, (ss, sname)) in &self.shared_sram_regions {
            if chip.bus().overlaps_any(sb, *ss) {
                return Err(SysError::Bus(BusError::Overlap {
                    start: sb,
                    size: *ss,
                    existing: format!("PRPH on {id} conflicts with SRAM `{sname}`"),
                }));
            }
        }
        if let Some(expected) = self.base_domain {
            let actual = chip.base_domain().unwrap_or_else(|| chip.security());
            if actual != expected {
                return Err(SysError::InvalidConfig(format!(
                    "{id} base_domain {actual} does not match machine base_domain {expected}"
                )));
            }
        } else if let Some(chip_dom) = chip.base_domain()
            && chip_dom != chip.security()
        {
            return Err(SysError::InvalidConfig(format!(
                "{id} security {} mismatches its declared base_domain {chip_dom}",
                chip.security()
            )));
        }
        if let Some(ref fw) = self.fabric_firewall {
            chip.bus_mut().set_fabric_firewall(Some(fw.clone()));
            let ranges = fw.cpu_protected_ranges();
            let _armed = chip.set_firewall_carveouts(&ranges)?;
        }
        if let Some(ref tracker) = self.taint_tracker {
            chip.set_taint_tracker(Some(Arc::clone(tracker)));
        }
        if let Some(ref suite) = self.sanitizer_suite {
            chip.attach_sanitizer_suite(Some(Arc::clone(suite)));
        }
        let _slots = self.domain_slots.entry(id).or_default();
        let _prev = self.chips.insert(id, chip);
        Ok(())
    }

    /// Borrow a chip by [`ChipId`].
    #[must_use]
    pub fn chip(&self, id: ChipId) -> Option<&Chip> {
        self.chips.get(&id)
    }

    /// Return the most recently recorded [`crate::UnmappedMmioEvent`] on `chip_id`, if any.
    #[must_use]
    pub fn last_unmapped_mmio(&self, chip_id: ChipId) -> Option<&crate::UnmappedMmioEvent> {
        self.chips.get(&chip_id)?.last_unmapped_mmio()
    }

    /// Mutably borrow a chip by [`ChipId`].
    pub fn chip_mut(&mut self, id: ChipId) -> Option<&mut Chip> {
        self.chips.get_mut(&id)
    }

    /// Return all registered [`ChipId`]s in ascending deterministic order.
    #[must_use]
    pub fn chip_ids(&self) -> Vec<ChipId> {
        self.chips.keys().copied().collect()
    }

    /// Register a named [`SmmuV3`] IOMMU (wrapped in a [`SharedSmmu`] handle).
    pub fn add_smmu(&mut self, name: impl Into<String>, smmu: SmmuV3) {
        self.add_shared_smmu(name, SharedSmmu::from_smmu(smmu));
    }

    /// Register a named [`SharedSmmu`] handle (allowing the same live instance to also be mapped
    /// onto a chip's [`crate::BusRouter`] as an MMIO peripheral).
    pub fn add_shared_smmu(&mut self, name: impl Into<String>, smmu: SharedSmmu) {
        let _prev = self.smmus.insert(name.into(), smmu);
    }

    /// Start a deterministic multi-chip time-travel debugging session anchored at the current state.
    pub fn start_ttd(
        &mut self,
        checkpoint_interval_quanta: u64,
    ) -> Result<crate::MachineTtdSession, SysError> {
        crate::MachineTtdSession::new(self, checkpoint_interval_quanta)
    }

    /// Run a deterministic snapshot-backed glitch/fault-injection sweep on `chip_id`.
    pub fn glitch_sweep<F>(
        &mut self,
        chip_id: ChipId,
        max_steps: u64,
        tail_insns: u64,
        faults: &[crate::attack::GlitchKind],
        is_success: F,
    ) -> Result<Vec<crate::attack::GlitchHit>, SysError>
    where
        F: FnMut(&Self) -> bool,
    {
        crate::attack::SnapshotGlitchSweep::run(
            self, chip_id, max_steps, tail_insns, faults, is_success,
        )
    }

    /// Borrow a registered [`SharedSmmu`] handle.
    #[must_use]
    pub fn smmu(&self, name: &str) -> Option<&SharedSmmu> {
        self.smmus.get(name)
    }

    /// Mutably borrow a registered [`SharedSmmu`] handle.
    pub fn smmu_mut(&mut self, name: &str) -> Option<&mut SharedSmmu> {
        self.smmus.get_mut(name)
    }

    /// Attach or detach the shared [`SharedFabricFirewall`], propagating to all registered chips
    /// and synchronizing CPU RAM carveout watchpoints.
    pub fn set_fabric_firewall(&mut self, fw: Option<SharedFabricFirewall>) {
        let ranges = fw
            .as_ref()
            .map_or_else(Vec::new, SharedFabricFirewall::cpu_protected_ranges);
        for chip in self.chips.values_mut() {
            chip.bus_mut().set_fabric_firewall(fw.clone());
            let _armed = chip.set_firewall_carveouts(&ranges);
        }
        self.fabric_firewall = fw;
    }

    /// Borrow the machine-wide [`SharedFabricFirewall`], if any.
    #[must_use]
    pub const fn fabric_firewall(&self) -> Option<&SharedFabricFirewall> {
        self.fabric_firewall.as_ref()
    }

    /// Register a named [`SharedIommu`] handle.
    pub fn add_iommu(&mut self, name: impl Into<String>, iommu: SharedIommu) {
        let _prev = self.iommus.insert(name.into(), iommu);
    }

    /// Borrow a registered [`SharedIommu`] handle by name.
    #[must_use]
    pub fn iommu(&self, name: &str) -> Option<&SharedIommu> {
        self.iommus.get(name)
    }

    /// Return all registered [`SharedIommu`] names in ascending deterministic order.
    #[must_use]
    pub fn iommu_names(&self) -> Vec<String> {
        self.iommus.keys().cloned().collect()
    }

    /// Attach or detach an optional [`WorldTaintTracker`], propagating it to registered chips.
    pub fn set_taint_tracker(&mut self, tracker: Option<Arc<Mutex<WorldTaintTracker>>>) {
        for chip in self.chips.values_mut() {
            chip.set_taint_tracker(tracker.clone());
        }
        self.taint_tracker = tracker;
    }

    /// Borrow the attached [`WorldTaintTracker`], if any.
    #[must_use]
    pub const fn taint_tracker(&self) -> Option<&Arc<Mutex<WorldTaintTracker>>> {
        self.taint_tracker.as_ref()
    }

    /// Attach or detach a shared [`SysSanitizerSuite`], propagating it to every registered chip.
    pub fn set_sanitizer_suite(&mut self, suite: Option<Arc<Mutex<SysSanitizerSuite>>>) {
        for chip in self.chips.values_mut() {
            chip.attach_sanitizer_suite(suite.clone());
        }
        self.sanitizer_suite = suite;
    }

    /// Construct, attach, and return a shared [`SysSanitizerSuite`] configured by `config`.
    pub fn enable_sanitizers(
        &mut self,
        config: SysSanitizerConfig,
    ) -> Arc<Mutex<SysSanitizerSuite>> {
        let suite = SysSanitizerSuite::new(config).into_shared();
        self.set_sanitizer_suite(Some(Arc::clone(&suite)));
        suite
    }

    /// Borrow the attached [`SysSanitizerSuite`], if any.
    #[must_use]
    pub const fn sanitizer_suite(&self) -> Option<&Arc<Mutex<SysSanitizerSuite>>> {
        self.sanitizer_suite.as_ref()
    }

    /// Capture a deterministic [`SysSanitizerReport`] from the attached suite, or `Ok(None)` when
    /// no suite is attached.
    pub fn sanitizer_report(&self) -> Result<Option<SysSanitizerReport>, SysError> {
        let Some(ref suite) = self.sanitizer_suite else {
            return Ok(None);
        };
        let guard = suite.lock().map_err(|_poisoned| {
            SysError::InvalidConfig("SysSanitizerSuite mutex poisoned".to_string())
        })?;
        Ok(Some(guard.report()))
    }

    /// Run `kmemleak` from the attached [`SysSanitizerSuite`] on `chip_id`, recording the report
    /// inside the suite. Returns `Ok(None)` when no suite or `kmemleak` scanner is enabled.
    pub fn scan_kmemleak_chip(
        &self,
        chip_id: ChipId,
        reg_roots: &[u64],
    ) -> Result<Option<KmemleakReport>, SysError> {
        let chip = self
            .chips
            .get(&chip_id)
            .ok_or(SysError::UnknownChip(chip_id))?;
        let Some(ref suite) = self.sanitizer_suite else {
            return Ok(None);
        };
        chip.scan_kmemleak_suite(suite, reg_roots)
    }

    /// Run `kmemleak` across every registered chip (in ascending [`ChipId`] order) using the
    /// attached [`SysSanitizerSuite`].
    pub fn scan_kmemleak_all(&self) -> Result<BTreeMap<ChipId, KmemleakReport>, SysError> {
        let Some(ref suite) = self.sanitizer_suite else {
            return Ok(BTreeMap::new());
        };
        let mut reports = BTreeMap::new();
        for (&id, chip) in &self.chips {
            if let Some(report) = chip.scan_kmemleak_suite(suite, &[])? {
                let _prev = reports.insert(id, report);
            }
        }
        Ok(reports)
    }

    /// Switch `chip_id`'s active `SoftMmu` TLB bank via its per-chip [`DomainSlotTable`], avoiding
    /// a full `SoftMmu` flush on resident hits.
    pub fn switch_chip_domain(
        &mut self,
        chip_id: ChipId,
        key: DomainSlotKey,
    ) -> Result<DomainSwitchReport, SysError> {
        let chip = self
            .chips
            .get_mut(&chip_id)
            .ok_or(SysError::UnknownChip(chip_id))?;
        let slots = self.domain_slots.entry(chip_id).or_default();
        chip.switch_domain_slot(slots, key)
    }

    /// Evict all resident entries for `vmid` on `chip_id`, flushing `SoftMmu` TLBs if any matched.
    pub fn invalidate_chip_domain_vmid(
        &mut self,
        chip_id: ChipId,
        vmid: u16,
    ) -> Result<usize, SysError> {
        let chip = self
            .chips
            .get_mut(&chip_id)
            .ok_or(SysError::UnknownChip(chip_id))?;
        let slots = self.domain_slots.entry(chip_id).or_default();
        chip.invalidate_domain_vmid(slots, vmid)
    }

    /// Borrow the [`DomainSlotTable`] owned for `chip_id`, if registered.
    #[must_use]
    pub fn domain_slots(&self, chip_id: ChipId) -> Option<&DomainSlotTable> {
        self.domain_slots.get(&chip_id)
    }

    /// Mutably borrow the [`DomainSlotTable`] owned for `chip_id`, if registered.
    pub fn domain_slots_mut(&mut self, chip_id: ChipId) -> Option<&mut DomainSlotTable> {
        self.domain_slots.get_mut(&chip_id)
    }

    /// Pause the entire machine (without clearing per-chip pause bits).
    pub fn pause_all(&mut self) {
        self.paused = true;
    }

    /// Resume the entire machine (preserving individual per-chip pause bits).
    pub fn resume_all(&mut self) {
        self.paused = false;
    }

    /// Return `true` if the machine-wide pause flag is set.
    #[must_use]
    pub const fn is_paused(&self) -> bool {
        self.paused
    }

    /// Return `true` iff `DeterminismMode::StrictQuantum` is active and every mapped
    /// peripheral supports deterministic snapshot/restore.
    #[must_use]
    pub fn ttd_supported(&self) -> bool {
        self.time.mode() == DeterminismMode::StrictQuantum
            && self.chips.values().all(|c| c.bus.ttd_supported())
    }

    /// Return `true` iff at least one chip exists and every chip is halted.
    #[must_use]
    pub fn is_halted(&self) -> bool {
        !self.chips.is_empty() && self.chips.values().all(Chip::is_halted)
    }

    /// Return `true` iff at least one chip is sleeping in `WFI`/`WFE` and every other chip is
    /// either halted or also sleeping in `WFI`/`WFE`.
    #[must_use]
    pub fn is_waiting_for_irq(&self) -> bool {
        !self.is_halted()
            && !self.chips.is_empty()
            && self
                .chips
                .values()
                .all(|c| c.is_halted() || c.is_waiting_for_irq())
    }

    /// Inject host-to-guest serial RX bytes on `chip_id`, propagating IRQs and waking `WFI`.
    pub fn push_uart_rx(&mut self, chip_id: ChipId, bytes: &[u8]) -> Result<usize, SysError> {
        self.ensure_not_poisoned()?;
        let chip = self
            .chips
            .get_mut(&chip_id)
            .ok_or(SysError::UnknownChip(chip_id))?;
        chip.push_uart_rx(bytes)
    }

    /// Incrementally drain newly transmitted serial TX bytes from `chip_id`.
    pub fn drain_uart_tx(&mut self, chip_id: ChipId) -> Result<Vec<u8>, SysError> {
        self.drain_uart_tx_bounded(chip_id, usize::MAX)
    }

    /// Incrementally drain up to `max_bytes` newly transmitted serial TX bytes from `chip_id`,
    /// leaving any remaining unread bytes buffered.
    pub fn drain_uart_tx_bounded(
        &mut self,
        chip_id: ChipId,
        max_bytes: usize,
    ) -> Result<Vec<u8>, SysError> {
        self.ensure_not_poisoned()?;
        let chip = self
            .chips
            .get_mut(&chip_id)
            .ok_or(SysError::UnknownChip(chip_id))?;
        Ok(chip.drain_uart_tx_bounded(max_bytes))
    }

    /// Return the total number of unread TX bytes buffered on `chip_id` without draining them.
    pub fn pending_uart_tx_len(&self, chip_id: ChipId) -> Result<usize, SysError> {
        self.ensure_not_poisoned()?;
        let chip = self
            .chips
            .get(&chip_id)
            .ok_or(SysError::UnknownChip(chip_id))?;
        Ok(chip.pending_uart_tx_len())
    }

    /// Flush queued host-to-guest events for ready `VirtioInput` devices on `chip_id`,
    /// propagating raised IRQs and waking `WFI` when delivered.
    pub fn flush_virtio_input(&mut self, chip_id: ChipId) -> Result<usize, SysError> {
        self.ensure_not_poisoned()?;
        let chip = self
            .chips
            .get_mut(&chip_id)
            .ok_or(SysError::UnknownChip(chip_id))?;
        chip.flush_virtio_input()
    }

    /// Mutate the [`crate::VirtioInput`] device mapped at `mmio_base` on `chip_id`, then
    /// immediately flush queued events into `eventq`, propagate IRQs, and wake `WFI`.
    pub fn send_virtio_input<F>(
        &mut self,
        chip_id: ChipId,
        mmio_base: u64,
        f: F,
    ) -> Result<usize, SysError>
    where
        F: FnOnce(&mut crate::periph::VirtioInput),
    {
        self.ensure_not_poisoned()?;
        let chip = self
            .chips
            .get_mut(&chip_id)
            .ok_or(SysError::UnknownChip(chip_id))?;
        let mmio = chip
            .bus
            .device_as_mut::<crate::periph::VirtioMmio>(mmio_base)
            .ok_or_else(|| {
                SysError::InvalidConfig(format!("no VirtioMmio mapped at {mmio_base:#x}"))
            })?;
        let input = mmio
            .device_as_mut::<crate::periph::VirtioInput>()
            .ok_or_else(|| {
                SysError::InvalidConfig(format!("device at {mmio_base:#x} is not a VirtioInput"))
            })?;
        f(input);
        chip.flush_virtio_input()
    }

    /// Deliver an IRQ immediately to `chip_id`.
    pub fn deliver_irq(&mut self, chip_id: ChipId, irq: u32) -> Result<(), SysError> {
        self.ensure_not_poisoned()?;
        let chip = self
            .chips
            .get_mut(&chip_id)
            .ok_or(SysError::UnknownChip(chip_id))?;
        chip.raise_irq(irq)
    }

    /// Perform an SMMU-gated DMA read targeting `chip_id`'s guest physical RAM.
    pub fn send_dma_read(
        &mut self,
        smmu_name: &str,
        chip_id: ChipId,
        stream_id: u32,
        iova: u64,
        security: SecurityState,
        buf: &mut [u8],
    ) -> Result<(), SysExit> {
        self.send_dma_read_from(chip_id, smmu_name, chip_id, stream_id, iova, security, buf)
    }

    /// Perform an SMMU-gated DMA write targeting `chip_id`'s guest physical RAM.
    pub fn send_dma_write(
        &mut self,
        smmu_name: &str,
        chip_id: ChipId,
        stream_id: u32,
        iova: u64,
        security: SecurityState,
        data: &[u8],
    ) -> Result<(), SysExit> {
        self.send_dma_write_from(chip_id, smmu_name, chip_id, stream_id, iova, security, data)
    }

    /// Step a single chip by `insns` instructions (without advancing the global quantum clock).
    pub fn step_chip(&mut self, chip_id: ChipId, insns: u64) -> Result<SysExit, SysError> {
        self.ensure_not_poisoned()?;
        let chip = self
            .chips
            .get_mut(&chip_id)
            .ok_or(SysError::UnknownChip(chip_id))?;
        let _smc = chip.sync_shared_ram_smc()?;
        chip.poll_peripheral_irqs()?;
        chip.run_instructions(insns)
    }

    /// Run all chips in deterministic round-robin order for up to `max_quanta` quanta.
    pub fn run_quanta(&mut self, max_quanta: u64) -> Result<RunReport, SysError> {
        self.ensure_not_poisoned()?;
        if self.paused {
            return Ok(self.build_report(SysExit::Paused, 0));
        }
        let mut executed = 0u64;
        let ids: Vec<ChipId> = self.chips.keys().copied().collect();
        while executed < max_quanta {
            if !ids.is_empty() && self.chips.values().all(Chip::is_halted) {
                return Ok(self.build_report(SysExit::Halted, executed));
            }
            let any_runnable = self
                .chips
                .iter()
                .any(|(id, chip)| !self.paused_chips.contains(id) && !chip.is_halted());
            if !ids.is_empty() && !any_runnable {
                return Ok(self.build_report(SysExit::Paused, executed));
            }
            let now = self.time.now();
            let due = self.time.pop_due();
            for ev in due {
                if let EventKind::IrqRaise(irq) = ev.kind
                    && let Some(chip) = self.chips.get_mut(&ev.chip)
                {
                    chip.raise_irq(irq)?;
                }
            }
            for &id in &ids {
                if let Some(chip) = self.chips.get_mut(&id) {
                    chip.bus.tick_all(now)?;
                    chip.tick_io_ports(now);
                    chip.poll_peripheral_irqs()?;
                }
            }
            if !ids.is_empty() && self.chips.values().all(Chip::is_halted) {
                return Ok(self.build_report(SysExit::Halted, executed));
            }
            let q_ps = self.time.quantum_ps();
            for &id in &ids {
                if self.paused_chips.contains(&id) {
                    continue;
                }
                let budget = {
                    let Some(chip) = self.chips.get(&id) else {
                        continue;
                    };
                    if chip.is_halted() {
                        continue;
                    }
                    VirtualTimeDomain::ps_to_cycles(q_ps, chip.clock_hz()).max(1)
                };
                if let Some(chip) = self.chips.get_mut(&id) {
                    // Re-poll after earlier chip ran so same-quantum mailbox doorbells wake immediately.
                    chip.poll_peripheral_irqs()?;
                    let _smc = chip.sync_shared_ram_smc()?;
                    let exit = chip.run_instructions(budget)?;
                    match exit {
                        SysExit::QuantumLimit | SysExit::Halted | SysExit::Paused => {}
                        other => return Ok(self.build_report(other, executed)),
                    }
                }
            }
            let _new_now = self.time.advance_quantum();
            executed += 1;
            if !ids.is_empty() && self.chips.values().all(Chip::is_halted) {
                return Ok(self.build_report(SysExit::Halted, executed));
            }
        }
        Ok(self.build_report(SysExit::QuantumLimit, executed))
    }

    /// Run until all chips halt (or a non-quantum stop occurs), bounded by `max_quanta`.
    pub fn run_until_halt(&mut self, max_quanta: u64) -> Result<RunReport, SysError> {
        self.run_quanta(max_quanta)
    }

    /// Capture a complete `< 1 ms` CoW-backed snapshot of the entire machine.
    pub fn snapshot(&mut self) -> Result<MachineSnapshot, SysError> {
        self.ensure_not_poisoned()?;
        let mut chips = BTreeMap::new();
        for (&id, chip) in &mut self.chips {
            let _prev = chips.insert(id, chip.snapshot()?);
        }
        let mut smmus = BTreeMap::new();
        for (name, smmu) in &self.smmus {
            let bytes = smmu.snapshot_bytes().map_err(SysError::Snapshot)?;
            let _prev = smmus.insert(name.clone(), bytes);
        }
        let mut iommus = BTreeMap::new();
        for (name, iommu) in &self.iommus {
            let bytes = iommu.snapshot_bytes().map_err(SysError::Snapshot)?;
            let _prev = iommus.insert(name.clone(), bytes);
        }
        let fabric_firewall = match &self.fabric_firewall {
            Some(fw) => Some(fw.snapshot_bytes().map_err(SysError::Snapshot)?),
            None => None,
        };
        let mut shared_rams = BTreeMap::new();
        for (name, region) in &self.shared_rams {
            let _prev = shared_rams.insert(name.clone(), region.snapshot());
        }
        Ok(MachineSnapshot {
            time: self.time.snapshot(),
            chips,
            smmus,
            iommus,
            fabric_firewall,
            shared_rams,
            paused: self.paused,
            paused_chips: self.paused_chips.clone(),
            fidelity: self.fidelity.clone(),
        })
    }

    /// Restore the entire machine from `snap`.
    ///
    /// If restoration fails mid-way (e.g. a corrupt peripheral snapshot on chip 2 after chip 1 was
    /// restored), the machine is latched as poisoned (`SysError::Poisoned`) until a clean
    /// [`Self::reset`] or subsequent successful [`Self::restore`].
    pub fn restore(&mut self, snap: &MachineSnapshot) -> Result<(), SysError> {
        let res = (|| -> Result<(), SysError> {
            self.time.restore(&snap.time);
            // Reverse chip rollback order reduces dangling cross-chip observation risk on failure.
            for (&id, chip) in self.chips.iter_mut().rev() {
                let csnap = snap
                    .chips
                    .get(&id)
                    .ok_or_else(|| SysError::Snapshot(format!("missing snapshot for {id}")))?;
                chip.restore(csnap)?;
            }
            for (name, smmu) in &mut self.smmus {
                let bytes = snap.smmus.get(name).ok_or_else(|| {
                    SysError::Snapshot(format!("missing snapshot for SMMU `{name}`"))
                })?;
                smmu.restore_bytes(bytes).map_err(SysError::Snapshot)?;
            }
            for (name, iommu) in &self.iommus {
                let bytes = snap.iommus.get(name).ok_or_else(|| {
                    SysError::Snapshot(format!("missing snapshot for IOMMU `{name}`"))
                })?;
                iommu.restore_bytes(bytes).map_err(SysError::Snapshot)?;
            }
            match (&self.fabric_firewall, &snap.fabric_firewall) {
                (Some(fw), Some(bytes)) => {
                    fw.restore_bytes(bytes).map_err(SysError::Snapshot)?;
                }
                (None, None) => {}
                (Some(_), None) => {
                    return Err(SysError::Snapshot(
                        "missing fabric firewall snapshot".to_string(),
                    ));
                }
                (None, Some(_)) => {
                    return Err(SysError::Snapshot(
                        "unexpected fabric firewall snapshot (none attached)".to_string(),
                    ));
                }
            }
            for (name, region) in &self.shared_rams {
                let rsnap = snap.shared_rams.get(name).ok_or_else(|| {
                    SysError::Snapshot(format!("missing snapshot for shared RAM `{name}`"))
                })?;
                region.restore(rsnap)?;
            }
            for chip in self.chips.values_mut() {
                let _smc = chip.sync_shared_ram_smc()?;
                let _guarded_wps = chip.sync_guarded_ext_watchpoints()?;
            }
            for slots in self.domain_slots.values_mut() {
                slots.flush_all();
            }
            let _carveouts = self.sync_firewall_ram_carveouts()?;
            self.paused = snap.paused;
            self.paused_chips = snap.paused_chips.clone();
            self.fidelity = snap.fidelity.clone();
            Ok(())
        })();
        match res {
            Ok(()) => {
                self.clear_poison();
                Ok(())
            }
            Err(err) => {
                self.set_poisoned(err.to_string());
                Err(err)
            }
        }
    }

    /// Reset the virtual clock, every registered chip, all registered SMMUs/IOMMUs, pause state,
    /// and fidelity state, clearing any poison latch.
    pub fn reset(&mut self) -> Result<(), SysError> {
        let mode = self.time.mode();
        let mut fresh = VirtualTimeDomain::new(self.time.quantum_ps());
        fresh.set_mode(mode);
        self.time = fresh;
        for chip in self.chips.values_mut() {
            chip.reset()?;
        }
        for slots in self.domain_slots.values_mut() {
            slots.flush_all();
        }
        for smmu in self.smmus.values_mut() {
            Peripheral::reset(smmu)?;
        }
        for iommu in self.iommus.values() {
            iommu.reset()?;
        }
        self.paused = false;
        self.paused_chips.clear();
        self.fidelity = FidelityRecorder::new();
        self.clear_poison();
        Ok(())
    }

    pub(crate) const fn fidelity_recorder(&self) -> &FidelityRecorder {
        &self.fidelity
    }

    pub(crate) fn fidelity_recorder_mut(&mut self) -> &mut FidelityRecorder {
        &mut self.fidelity
    }

    pub(crate) fn smmus_iter(&self) -> impl Iterator<Item = (&String, &SharedSmmu)> {
        self.smmus.iter()
    }

    pub(crate) fn iommus_iter(&self) -> impl Iterator<Item = (&String, &SharedIommu)> {
        self.iommus.iter()
    }

    pub(crate) fn iommu_mut(&mut self, name: &str) -> Option<&mut SharedIommu> {
        self.iommus.get_mut(name)
    }

    pub(crate) fn shared_rams_iter(&self) -> impl Iterator<Item = (&String, &SharedRamRegion)> {
        self.shared_rams.iter()
    }

    pub(crate) const fn paused_chips_ref(&self) -> &BTreeSet<ChipId> {
        &self.paused_chips
    }

    pub(crate) fn set_paused_state(&mut self, paused: bool, paused_chips: BTreeSet<ChipId>) {
        self.paused = paused;
        self.paused_chips = paused_chips;
    }

    /// Aggregate honest execution fidelity across the machine, all chips, and all emulators.
    #[must_use]
    pub fn fidelity_report(&self) -> FidelityReport {
        let mut rec = self.fidelity.clone();
        for chip in self.chips.values() {
            rec.merge(chip.bus.fidelity());
            rec.merge_emu_tracker(chip.emu.fidelity());
        }
        rec.report()
    }

    /// Compute a canonical 256-bit BLAKE3 digest of full machine state.
    #[must_use]
    pub fn state_digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"gndli-system-machine-v1\0");
        h.update(&self.time.digest());
        for (&id, chip) in &self.chips {
            h.update(&id.0.to_le_bytes());
            h.update(&chip.state_digest());
        }
        for (name, smmu) in &self.smmus {
            h.update(name.as_bytes());
            h.update(&[0]);
            if let Ok(b) = smmu.snapshot_bytes() {
                h.update(&b);
            }
        }
        h.update(b"iommu\0");
        h.update(&(self.iommus.len() as u64).to_le_bytes());
        for (name, iommu) in &self.iommus {
            h.update(name.as_bytes());
            h.update(&[0]);
            if let Ok(b) = iommu.snapshot_bytes() {
                h.update(&(b.len() as u64).to_le_bytes());
                h.update(&b);
            }
        }
        h.update(b"fw\0");
        match &self.fabric_firewall {
            Some(fw) => {
                h.update(&[1]);
                if let Ok(b) = fw.snapshot_bytes() {
                    h.update(&(b.len() as u64).to_le_bytes());
                    h.update(&b);
                }
            }
            None => {
                h.update(&[0]);
            }
        }
        h.update(b"sram\0");
        h.update(&(self.shared_rams.len() as u64).to_le_bytes());
        for (name, region) in &self.shared_rams {
            h.update(name.as_bytes());
            h.update(&[0]);
            h.update(&region.content_digest());
        }
        h.update(&[u8::from(self.paused)]);
        h.update(&(self.paused_chips.len() as u64).to_le_bytes());
        for &id in &self.paused_chips {
            h.update(&id.0.to_le_bytes());
        }
        *h.finalize().as_bytes()
    }

    /// Construct a fresh host-only OS-thread [`crate::ParallelMttcg`] runner wired to this
    /// machine's `BestEffortMttcg` semantics.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn new_parallel_mttcg() -> crate::mttcg_runner::ParallelMttcg {
        crate::mttcg_runner::ParallelMttcg::new()
    }

    fn build_report(&self, exit: SysExit, quanta_executed: u64) -> RunReport {
        let chip_insns = self
            .chips
            .iter()
            .map(|(&id, c)| (id, c.emu.icount()))
            .collect();
        let halted = self.is_halted();
        let waiting_for_irq = self.is_waiting_for_irq();
        RunReport {
            exit,
            sim_time: self.time.now(),
            quanta_executed,
            chip_insns,
            fidelity: self.fidelity_report(),
            ttd_supported: self.ttd_supported(),
            state_digest: self.state_digest(),
            waiting_for_irq,
            halted,
        }
    }
}

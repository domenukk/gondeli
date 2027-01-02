//! Host-only OS-thread [`ParallelMttcg`] runner built over [`MttcgCoordinator`] and [`Chip`].
//!
//! Strictly `#![forbid(unsafe_code)]`, gated behind `#[cfg(not(target_arch = "wasm32"))]`, and
//! explicitly opt-in best-effort multi-threaded concurrency (matching
//! [`crate::DeterminismMode::BestEffortMttcg`]; use [`crate::Machine`] / [`crate::VcpuCluster`]
//! for deterministic `StrictQuantum` TTD).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use gndli_emu::SharedRamRegion;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, checked_end};
use crate::chip::Chip;
use crate::error::{SysError, SysExit};
use crate::kmemleak::{KmemleakReport, SysSanitizerConfig, SysSanitizerReport, SysSanitizerSuite};
use crate::periph::LapicIpi;
use crate::smp::{
    AtomicExclusiveMonitor, DEFAULT_MONITOR_STRIPES, EXCLUSIVE_GRANULE_BYTES, MttcgCoordinator,
    PSCI_ALREADY_ON, PSCI_DENIED, PSCI_INVALID_PARAMETERS, PSCI_SUCCESS, PSCI_VERSION_1_1,
    SBI_ERR_ALREADY_AVAILABLE, SBI_ERR_DENIED, SBI_ERR_INVALID_ADDRESS, SBI_ERR_INVALID_PARAM,
    SbiRet, VcpuCluster, VcpuState, set_reg_if_present,
};
use crate::time::ChipId;

/// Panic-safe reusable barrier: if any worker unwinds between rounds, [`Self::abort`] wakes all
/// waiting peer threads so `scope.spawn` joins return `Err` instead of deadlocking forever.
struct AbortableBarrier {
    parties: usize,
    state: Mutex<(usize, u64, bool)>,
    cv: Condvar,
}

impl AbortableBarrier {
    fn new(parties: usize) -> Self {
        Self {
            parties,
            state: Mutex::new((0, 0, false)),
            cv: Condvar::new(),
        }
    }

    fn abort(&self) {
        let mut g = match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        g.2 = true;
        self.cv.notify_all();
    }

    fn wait(&self) -> bool {
        let mut g = match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if g.2 {
            return false;
        }
        let epoch = g.1;
        g.0 += 1;
        if g.0 == self.parties {
            g.0 = 0;
            g.1 = epoch.wrapping_add(1);
            self.cv.notify_all();
            return true;
        }
        while !g.2 && g.1 == epoch {
            g = match self.cv.wait(g) {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
        }
        !g.2
    }
}

struct BarrierAbortGuard<'a> {
    barrier: &'a AbortableBarrier,
    armed: bool,
}

impl Drop for BarrierAbortGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.barrier.abort();
        }
    }
}

/// Summary returned by [`ParallelMttcg::run_rounds`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MttcgReport {
    /// Advertised PSCI version enforced across the cluster (`1.1`).
    pub psci_version: u32,
    /// Number of synchronized barrier rounds completed.
    pub rounds_executed: u64,
    /// Sum of retired instructions across all vCPUs during this call.
    pub total_insns: u64,
    /// Per-vCPU retired instructions during this call (sorted by vCPU ID).
    pub per_vcpu_insns: BTreeMap<u32, u64>,
    /// Per-vCPU final [`SysExit`] status (sorted by vCPU ID).
    pub per_vcpu_exit: BTreeMap<u32, SysExit>,
    /// Per-vCPU lifecycle state after execution.
    pub per_vcpu_state: BTreeMap<u32, VcpuState>,
}

#[repr(align(64))]
struct AlignedBlockBudget {
    budget: AtomicU64,
}

impl AlignedBlockBudget {
    const fn new(budget: u64) -> Self {
        Self {
            budget: AtomicU64::new(budget),
        }
    }
}

struct MttcgSharedRam {
    name: String,
    base: u64,
    region: SharedRamRegion,
}

struct WorkerSlot<'a> {
    id: u32,
    chip: &'a mut Chip,
    budget_slot: Option<Arc<AlignedBlockBudget>>,
}

fn adaptive_idle_backoff(idle_iters: u32, has_peers: bool) {
    match idle_iters {
        0..16 => core::hint::spin_loop(),
        16..64 => std::thread::yield_now(),
        _ if has_peers => std::thread::yield_now(),
        _ => std::thread::sleep(std::time::Duration::from_micros(50)),
    }
}

/// Real OS-thread multi-vCPU runner coordinating secondary-core bring-up via
/// [`MttcgCoordinator::preregister_sync_core`] and lock-free [`AtomicExclusiveMonitor`].
pub struct ParallelMttcg {
    coordinator: Arc<MttcgCoordinator>,
    monitor: Arc<AtomicExclusiveMonitor>,
    vcpus: BTreeMap<u32, Chip>,
    states: BTreeMap<u32, VcpuState>,
    block_budgets: BTreeMap<u32, Arc<AlignedBlockBudget>>,
    shared_rams: Vec<MttcgSharedRam>,
    sanitizer_suite: Option<Arc<Mutex<SysSanitizerSuite>>>,
    cluster_hint_count: usize,
}

impl core::fmt::Debug for ParallelMttcg {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ParallelMttcg")
            .field("vcpus", &self.vcpus.len())
            .field("states", &self.states)
            .finish()
    }
}

impl Default for ParallelMttcg {
    fn default() -> Self {
        Self::new()
    }
}

impl ParallelMttcg {
    /// Create an empty `ParallelMttcg` runner with a fresh coordinator and exclusive monitor.
    #[must_use]
    pub fn new() -> Self {
        Self {
            coordinator: Arc::new(MttcgCoordinator::new()),
            monitor: Arc::new(AtomicExclusiveMonitor::new(
                DEFAULT_MONITOR_STRIPES,
                EXCLUSIVE_GRANULE_BYTES,
            )),
            vcpus: BTreeMap::new(),
            states: BTreeMap::new(),
            block_budgets: BTreeMap::new(),
            shared_rams: Vec::new(),
            sanitizer_suite: None,
            cluster_hint_count: 0,
        }
    }

    /// Borrow the underlying [`MttcgCoordinator`].
    #[must_use]
    pub fn coordinator(&self) -> &MttcgCoordinator {
        &self.coordinator
    }

    /// Borrow the shared striped [`AtomicExclusiveMonitor`].
    #[must_use]
    pub fn monitor(&self) -> &AtomicExclusiveMonitor {
        &self.monitor
    }

    /// Record the vCPU count from an existing [`VcpuCluster`] topology (helper for SMP wiring).
    pub fn sync_cluster_topology(&mut self, cluster: &VcpuCluster) {
        self.cluster_hint_count = cluster.vcpu_ids().len();
    }

    /// Return the configured vCPU count from the last synced [`VcpuCluster`].
    #[must_use]
    pub const fn cluster_hint_count(&self) -> usize {
        self.cluster_hint_count
    }

    /// Configure the per-vCPU cache-line-isolated instruction block budget (`0` falls back to
    /// the round's `insns_per_round` argument).
    pub fn set_vcpu_block_budget(&mut self, vcpu_id: u32, budget: u64) {
        if let Some(slot) = self.block_budgets.get(&vcpu_id) {
            slot.budget.store(budget, Ordering::Relaxed);
        } else {
            let _prev = self
                .block_budgets
                .insert(vcpu_id, Arc::new(AlignedBlockBudget::new(budget)));
        }
    }

    /// Return the configured per-vCPU block budget, if a slot exists for `vcpu_id`.
    #[must_use]
    pub fn vcpu_block_budget(&self, vcpu_id: u32) -> Option<u64> {
        self.block_budgets
            .get(&vcpu_id)
            .map(|slot| slot.budget.load(Ordering::Relaxed))
    }

    /// Attach a coherent [`SharedRamRegion`] at `base` across all currently registered vCPUs
    /// and record it for subsequent [`Self::add_vcpu`] calls.
    pub fn attach_shared_ram(
        &mut self,
        name: impl Into<String>,
        base: u64,
        region: SharedRamRegion,
    ) -> Result<(), SysError> {
        let name = name.into();
        if self.shared_rams.iter().any(|entry| entry.name == name) {
            return Err(SysError::InvalidConfig(format!(
                "duplicate MTTCG shared RAM `{name}`"
            )));
        }
        let size = region.size();
        let end = checked_end(base, size)?;
        for entry in &self.shared_rams {
            let entry_end = entry.base.saturating_add(entry.region.size());
            if base < entry_end && entry.base < end {
                return Err(SysError::Bus(BusError::Overlap {
                    start: base,
                    size,
                    existing: format!("shared RAM `{}`", entry.name),
                }));
            }
        }
        let mut attached = Vec::new();
        for (&id, chip) in &mut self.vcpus {
            if let Err(err) = chip.attach_shared_ram(base, region.clone()) {
                for prev_id in attached.into_iter().rev() {
                    if let Some(prev_chip) = self.vcpus.get_mut(&prev_id) {
                        let _detached = prev_chip.detach_shared_ram(base);
                    }
                }
                return Err(err);
            }
            attached.push(id);
        }
        self.shared_rams.push(MttcgSharedRam { name, base, region });
        Ok(())
    }

    /// Borrow an attached [`SharedRamRegion`] by name.
    #[must_use]
    pub fn shared_ram(&self, name: &str) -> Option<&SharedRamRegion> {
        self.shared_rams
            .iter()
            .find(|entry| entry.name == name)
            .map(|entry| &entry.region)
    }

    /// Register a vCPU thread slot. Secondary vCPUs (`Running`) are pre-registered with
    /// [`MttcgCoordinator::preregister_sync_core`] before the worker barrier starts.
    pub fn add_vcpu(
        &mut self,
        vcpu_id: u32,
        mut chip: Chip,
        initial_state: VcpuState,
    ) -> Result<(), SysError> {
        if self.vcpus.contains_key(&vcpu_id) {
            return Err(SysError::InvalidConfig(format!(
                "duplicate MTTCG vCPU id {vcpu_id}"
            )));
        }
        for entry in &self.shared_rams {
            chip.attach_shared_ram(entry.base, entry.region.clone())?;
        }
        if let Some(ref suite) = self.sanitizer_suite {
            chip.attach_sanitizer_suite(Some(Arc::clone(suite)));
        }
        if initial_state == VcpuState::Running {
            self.coordinator.preregister_sync_core(vcpu_id)?;
        }
        let _p1 = self.vcpus.insert(vcpu_id, chip);
        let _p2 = self.states.insert(vcpu_id, initial_state);
        let _p3 = self
            .block_budgets
            .entry(vcpu_id)
            .or_insert_with(|| Arc::new(AlignedBlockBudget::new(0)));
        Ok(())
    }

    /// Bring an `Off` secondary vCPU online (`PSCI_CPU_ON` semantics), enforcing
    /// `preregister_sync_core` before releasing it to run.
    pub fn power_on_vcpu(&mut self, vcpu_id: u32, entry_pc: u64) -> Result<(), SysError> {
        let Some(state) = self.states.get_mut(&vcpu_id) else {
            return Err(SysError::InvalidConfig(format!("unknown vCPU {vcpu_id}")));
        };
        if *state != VcpuState::Off {
            return Err(SysError::InvalidConfig(format!(
                "vCPU {vcpu_id} is not Off ({state:?})"
            )));
        }
        let Some(chip) = self.vcpus.get_mut(&vcpu_id) else {
            return Err(SysError::InvalidConfig(format!("unknown vCPU {vcpu_id}")));
        };
        self.coordinator.preregister_sync_core(vcpu_id)?;
        let space = chip.default_space();
        chip.emu_mut()
            .set_pc(gndli_core::Address::new(space, entry_pc));
        chip.waiting_for_irq = false;
        chip.set_halted(false);
        *state = VcpuState::Running;
        Ok(())
    }

    fn bring_online_from_off_or_halted(
        &mut self,
        vcpu_id: u32,
        entry_pc: u64,
    ) -> Result<(), SysError> {
        let was_halted = self.states.get(&vcpu_id).copied() == Some(VcpuState::Halted);
        if was_halted && let Some(st) = self.states.get_mut(&vcpu_id) {
            *st = VcpuState::Off;
        }
        let res = self.power_on_vcpu(vcpu_id, entry_pc);
        if res.is_err()
            && was_halted
            && let Some(st) = self.states.get_mut(&vcpu_id)
        {
            *st = VcpuState::Halted;
        }
        res
    }

    /// Execute `PSCI_CPU_ON` bring-up for `target_vcpu` at `entry_pc` with `context_id` placed in
    /// `x0`/`r0`.
    pub fn psci_cpu_on(&mut self, target_vcpu: u32, entry_pc: u64, context_id: u64) -> i64 {
        match self.states.get(&target_vcpu).copied() {
            Some(VcpuState::Running | VcpuState::Suspended) => return PSCI_ALREADY_ON,
            Some(VcpuState::Off | VcpuState::Halted) => {}
            None => return PSCI_INVALID_PARAMETERS,
        }
        if self
            .bring_online_from_off_or_halted(target_vcpu, entry_pc)
            .is_err()
        {
            return PSCI_DENIED;
        }
        if let Some(chip) = self.vcpus.get_mut(&target_vcpu) {
            set_reg_if_present(chip, &["x0", "X0", "r0", "R0"], u128::from(context_id));
        }
        PSCI_SUCCESS
    }

    /// Execute RISC-V `SBI_HSM_HART_START` for `hart_id` at `start_addr` with `a0 = hart_id` and
    /// `a1 = opaque`.
    pub fn sbi_hart_start(&mut self, hart_id: u64, start_addr: u64, opaque: u64) -> SbiRet {
        let Ok(target_vcpu) = u32::try_from(hart_id) else {
            return SbiRet::err(SBI_ERR_INVALID_PARAM);
        };
        if (start_addr & 1) != 0 {
            return SbiRet::err(SBI_ERR_INVALID_ADDRESS);
        }
        match self.states.get(&target_vcpu).copied() {
            Some(VcpuState::Running | VcpuState::Suspended) => {
                return SbiRet::err(SBI_ERR_ALREADY_AVAILABLE);
            }
            Some(VcpuState::Off | VcpuState::Halted) => {}
            None => return SbiRet::err(SBI_ERR_INVALID_PARAM),
        }
        if self
            .bring_online_from_off_or_halted(target_vcpu, start_addr)
            .is_err()
        {
            return SbiRet::err(SBI_ERR_DENIED);
        }
        if let Some(chip) = self.vcpus.get_mut(&target_vcpu) {
            set_reg_if_present(chip, &["a0", "A0", "x10"], u128::from(hart_id));
            set_reg_if_present(chip, &["a1", "A1", "x11"], u128::from(opaque));
        }
        SbiRet::ok(0)
    }

    /// Deliver an x86 LAPIC Start-Up IPI (`SIPI`) to `target_vcpu`, returning `true` if the core
    /// transitioned online.
    pub fn deliver_lapic_sipi(&mut self, target_vcpu: u32, ipi: LapicIpi) -> bool {
        let Some(entry_pc) = ipi.sipi_start_addr() else {
            return false;
        };
        if !matches!(
            self.states.get(&target_vcpu).copied(),
            Some(VcpuState::Off | VcpuState::Halted)
        ) {
            return false;
        }
        self.bring_online_from_off_or_halted(target_vcpu, entry_pc)
            .is_ok()
    }

    /// Borrow a registered vCPU [`Chip`].
    #[must_use]
    pub fn vcpu(&self, vcpu_id: u32) -> Option<&Chip> {
        self.vcpus.get(&vcpu_id)
    }

    /// Mutably borrow a registered vCPU [`Chip`].
    pub fn vcpu_mut(&mut self, vcpu_id: u32) -> Option<&mut Chip> {
        self.vcpus.get_mut(&vcpu_id)
    }

    /// Attach or detach a shared [`SysSanitizerSuite`], propagating it to every registered vCPU
    /// (and automatically attaching it to vCPUs added later via [`Self::add_vcpu`]).
    pub fn set_sanitizer_suite(&mut self, suite: Option<Arc<Mutex<SysSanitizerSuite>>>) {
        for chip in self.vcpus.values_mut() {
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

    /// Run `kmemleak` across every registered vCPU using the attached [`SysSanitizerSuite`].
    pub fn scan_kmemleak_all(&self) -> Result<BTreeMap<ChipId, KmemleakReport>, SysError> {
        let Some(ref suite) = self.sanitizer_suite else {
            return Ok(BTreeMap::new());
        };
        let mut reports = BTreeMap::new();
        for chip in self.vcpus.values() {
            if let Some(report) = chip.scan_kmemleak_suite(suite, &[])? {
                let _prev = reports.insert(chip.id(), report);
            }
        }
        Ok(reports)
    }

    /// Return the total number of registered vCPUs.
    #[must_use]
    pub fn vcpu_count(&self) -> usize {
        self.vcpus.len()
    }

    /// Execute all `Running` vCPUs concurrently across `std::thread::scope` OS threads for up to
    /// `rounds` barrier-synchronized rounds of `insns_per_round` instructions each.
    ///
    /// Note: execution order between vCPUs within a round is non-deterministic (OS-scheduled), and
    /// halted vCPUs remain pre-registered in `coordinator` for the lifetime of this runner (as
    /// [`MttcgCoordinator`] tracks monotonic `sync_core` registrations).
    pub fn run_rounds(
        &mut self,
        rounds: u64,
        insns_per_round: u64,
    ) -> Result<MttcgReport, SysError> {
        let default_budget = insns_per_round.max(1);
        let active_ids: Vec<u32> = self
            .states
            .iter()
            .filter_map(|(&id, &st)| (st == VcpuState::Running).then_some(id))
            .collect();
        if active_ids.is_empty() || rounds == 0 {
            return Ok(MttcgReport {
                psci_version: PSCI_VERSION_1_1,
                rounds_executed: 0,
                total_insns: 0,
                per_vcpu_insns: BTreeMap::new(),
                per_vcpu_exit: BTreeMap::new(),
                per_vcpu_state: self.states.clone(),
            });
        }

        let has_peers = active_ids.len() > 1;
        let barrier = Arc::new(AbortableBarrier::new(active_ids.len()));
        let mut results: BTreeMap<u32, Result<(u64, SysExit), SysError>> = BTreeMap::new();
        let budgets = &self.block_budgets;
        let mut work: Vec<WorkerSlot<'_>> = self
            .vcpus
            .iter_mut()
            .filter(|(id, _)| active_ids.contains(id))
            .map(|(&id, chip)| WorkerSlot {
                id,
                chip,
                budget_slot: budgets.get(&id).cloned(),
            })
            .collect();

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(work.len());
            for slot in work.drain(..) {
                let id = slot.id;
                let chip = slot.chip;
                let budget_slot = slot.budget_slot;
                let b = Arc::clone(&barrier);
                let coord = Arc::clone(&self.coordinator);
                handles.push(scope.spawn(move || {
                    let mut guard = BarrierAbortGuard {
                        barrier: &b,
                        armed: true,
                    };
                    let mut err: Option<SysError> = coord.preregister_sync_core(id).err();
                    let start_ic = chip.emu().icount();
                    let mut last_exit = SysExit::QuantumLimit;
                    let mut idle_iters = 0u32;
                    for _ in 0..rounds {
                        if !b.wait() {
                            break;
                        }
                        if err.is_none()
                            && !chip.is_halted()
                            && matches!(last_exit, SysExit::QuantumLimit)
                        {
                            let configured = budget_slot
                                .as_ref()
                                .map_or(0, |s| s.budget.load(Ordering::Relaxed));
                            let round_budget = if configured == 0 {
                                default_budget
                            } else {
                                configured
                            };
                            match chip
                                .sync_shared_ram_smc()
                                .and_then(|_smc| chip.poll_peripheral_irqs())
                                .and_then(|()| chip.run_instructions(round_budget))
                            {
                                Ok(ex) => last_exit = ex,
                                Err(e) => err = Some(e),
                            }
                        }
                        if chip.is_waiting_for_irq() || last_exit == SysExit::Halted {
                            adaptive_idle_backoff(idle_iters, has_peers);
                            idle_iters = idle_iters.saturating_add(1);
                        } else {
                            idle_iters = 0;
                        }
                        if !b.wait() {
                            break;
                        }
                    }
                    guard.armed = false;
                    let delta = chip.emu().icount().saturating_sub(start_ic);
                    match err {
                        Some(e) => (id, Err(e)),
                        None => (id, Ok((delta, last_exit))),
                    }
                }));
            }
            for h in handles {
                match h.join() {
                    Ok((id, res)) => {
                        let _prev = results.insert(id, res);
                    }
                    Err(_panic) => {
                        return Err(SysError::InvalidConfig(
                            "MTTCG worker thread panicked".to_string(),
                        ));
                    }
                }
            }
            Ok(())
        })?;

        let mut per_vcpu_insns = BTreeMap::new();
        let mut per_vcpu_exit = BTreeMap::new();
        let mut total_insns = 0u64;
        for (id, res) in results {
            let (insns, exit) = res?;
            total_insns = total_insns.saturating_add(insns);
            if matches!(exit, SysExit::Halted)
                && let Some(st) = self.states.get_mut(&id)
            {
                *st = VcpuState::Halted;
            }
            let _p1 = per_vcpu_insns.insert(id, insns);
            let _p2 = per_vcpu_exit.insert(id, exit);
        }

        Ok(MttcgReport {
            psci_version: PSCI_VERSION_1_1,
            rounds_executed: rounds,
            total_insns,
            per_vcpu_insns,
            per_vcpu_exit,
            per_vcpu_state: self.states.clone(),
        })
    }
}

/// Disposition returned by [`MttcgHostHooks::on_host_trap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
// PUBLIC-SDK: re-exported by `gndli_system` for external multi-chip parallel runners.
pub enum MttcgTrapDisposition {
    /// Continue executing the remaining budget of the trapping chip in the current round.
    Continue,
    /// Stop the entire parallel batch after the current round barrier completes.
    StopCluster,
}

/// Bitmask of peer slot indices (relative to the `chip_ids` slice passed to
/// [`run_machine_chips_parallel`]) requiring a TLB flush before their next slice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
// PUBLIC-SDK: re-exported by `gndli_system` for external multi-chip parallel runners.
pub struct MttcgTlbShootdownMask(pub u64);

/// Structured outcome returned by [`MttcgHostHooks::on_host_trap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
// PUBLIC-SDK: re-exported by `gndli_system` for external multi-chip parallel runners.
pub struct MttcgTrapOutcome {
    /// Whether execution should continue or stop the cluster batch.
    pub disposition: MttcgTrapDisposition,
    /// Peer slots requiring a TLB flush before their next instruction slice.
    pub tlb_shootdown: MttcgTlbShootdownMask,
}

/// Generic host callbacks invoked concurrently by [`run_machine_chips_parallel`] worker threads.
// PUBLIC-SDK: re-exported by `gndli_system` for external multi-chip parallel runners.
pub trait MttcgHostHooks: Send + Sync {
    /// Poll timers, IPIs, and interrupt controller lines for `chip_id` before running a slice.
    fn poll_irqs(&self, chip_id: ChipId, chip: &mut Chip) -> Result<(), SysError>;

    /// Service a `SysExit::HostTrap` directly on the trapping worker thread.
    fn on_host_trap(
        &self,
        chip_id: ChipId,
        chip: &mut Chip,
        reason: &str,
    ) -> Result<MttcgTrapOutcome, SysError>;

    /// Optional callback invoked after each round's slice completes for `chip_id`.
    fn on_round_end(
        &self,
        _chip_id: ChipId,
        _chip: &mut Chip,
        _executed: u64,
    ) -> Result<(), SysError> {
        Ok(())
    }

    /// Return `true` when an offline secondary core should be woken by the caller between batches.
    fn has_pending_wakeups(&self) -> bool {
        false
    }
}

/// Summary returned by [`run_machine_chips_parallel`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
// PUBLIC-SDK: re-exported by `gndli_system` for external multi-chip parallel runners.
pub struct MachineParallelReport {
    /// Barrier-synchronized rounds executed before stopping or exhausting `rounds`.
    pub rounds_executed: u64,
    /// Retired instructions per participating chip during this batch.
    pub per_chip_insns: BTreeMap<ChipId, u64>,
    /// Final [`SysExit`] status per participating chip.
    pub per_chip_exit: BTreeMap<ChipId, SysExit>,
    /// `true` when every participating chip ended in `WFI`/`WFE` wait state.
    pub all_waiting_for_irq: bool,
    /// `true` when a hook requested [`MttcgTrapDisposition::StopCluster`], a wakeup became
    /// pending, or any chip returned a terminal exit.
    pub stop_requested: bool,
}

const MAX_PARALLEL_MACHINE_CHIPS: usize = 64;

struct MachineWorkerSlot<'a> {
    slot_idx: usize,
    id: ChipId,
    chip: &'a mut Chip,
}

struct MachineWorkerOutcome {
    id: ChipId,
    result: Result<MachineWorkerStats, SysError>,
}

struct MachineWorkerStats {
    insns: u64,
    exit: SysExit,
    rounds: u64,
}

struct SharedParallelCtrl<'a> {
    barrier: &'a AbortableBarrier,
    stop: &'a std::sync::atomic::AtomicBool,
    all_wfi_flag: &'a std::sync::atomic::AtomicBool,
    waiting_mask: &'a AtomicU64,
    flush_epochs: &'a [AtomicU64],
    full_mask: u64,
}

fn flush_peer_tlb_epochs(flush_epochs: &[AtomicU64], self_slot: usize, mask: u64) {
    for (idx, epoch) in flush_epochs.iter().enumerate() {
        if idx != self_slot && (mask & (1u64 << idx)) != 0 {
            let _prev = epoch.fetch_add(1, Ordering::Release);
        }
    }
}

fn run_single_parallel_round(
    slot_idx: usize,
    id: ChipId,
    chip: &mut Chip,
    budget: u64,
    hooks: &dyn MttcgHostHooks,
    ctrl: &SharedParallelCtrl<'_>,
    seen_flush_epoch: &mut u64,
) -> Result<SysExit, SysError> {
    let cur_epoch = ctrl.flush_epochs[slot_idx].load(Ordering::Acquire);
    if cur_epoch != *seen_flush_epoch {
        *seen_flush_epoch = cur_epoch;
        chip.flush_all_tlbs()?;
    }
    let _smc = chip.sync_shared_ram_smc()?;
    chip.poll_peripheral_irqs()?;
    hooks.poll_irqs(id, chip)?;
    if chip.is_halted() {
        return Ok(SysExit::Halted);
    }
    if chip.is_waiting_for_irq() {
        return Ok(SysExit::QuantumLimit);
    }
    let mut rem = budget;
    let mut last_exit = SysExit::QuantumLimit;
    while rem > 0 && !ctrl.stop.load(Ordering::Acquire) {
        let before = chip.emu().icount();
        let exit = chip.run_instructions(rem)?;
        let delta = chip.emu().icount().saturating_sub(before).max(1);
        rem = rem.saturating_sub(delta);
        match exit {
            SysExit::HostTrap { reason, .. } => {
                let outcome = hooks.on_host_trap(id, chip, &reason)?;
                if outcome.tlb_shootdown.0 != 0 {
                    flush_peer_tlb_epochs(ctrl.flush_epochs, slot_idx, outcome.tlb_shootdown.0);
                }
                if outcome.disposition == MttcgTrapDisposition::StopCluster {
                    ctrl.stop.store(true, Ordering::Release);
                    last_exit = SysExit::QuantumLimit;
                    break;
                }
                let latest = ctrl.flush_epochs[slot_idx].load(Ordering::Acquire);
                if latest != *seen_flush_epoch {
                    *seen_flush_epoch = latest;
                    chip.flush_all_tlbs()?;
                }
            }
            SysExit::QuantumLimit => {
                hooks.poll_irqs(id, chip)?;
                last_exit = SysExit::QuantumLimit;
                if chip.is_waiting_for_irq() || rem > 0 {
                    break;
                }
            }
            other => {
                last_exit = other;
                ctrl.stop.store(true, Ordering::Release);
                break;
            }
        }
    }
    Ok(last_exit)
}

/// Execute the selected `chip_ids` inside `machine` concurrently across `std::thread::scope` OS
/// threads for up to `rounds` barrier-synchronized rounds of `insns_per_round` instructions each,
/// without removing chips from `machine`.
///
/// Supports up to `64` participating chips, concurrent `SysExit::HostTrap` dispatch on trapping
/// workers, atomic cross-chip TLB shootdown epochs, early exit on all-`WFI` (so the caller can
/// advance shared timers), and early exit when [`MttcgHostHooks::has_pending_wakeups`] triggers.
// PUBLIC-SDK: re-exported by `gndli_system` for external multi-chip parallel runners.
pub fn run_machine_chips_parallel(
    machine: &mut crate::machine::Machine,
    coordinator: &Arc<MttcgCoordinator>,
    chip_ids: &[ChipId],
    rounds: u64,
    insns_per_round: u64,
    hooks: &dyn MttcgHostHooks,
) -> Result<MachineParallelReport, SysError> {
    use std::sync::atomic::AtomicBool;

    if chip_ids.is_empty() || rounds == 0 {
        return Ok(MachineParallelReport::default());
    }
    if chip_ids.len() > MAX_PARALLEL_MACHINE_CHIPS {
        return Err(SysError::InvalidConfig(format!(
            "run_machine_chips_parallel supports at most {MAX_PARALLEL_MACHINE_CHIPS} chips, got {}",
            chip_ids.len()
        )));
    }
    let mut slot_by_id = BTreeMap::new();
    for (idx, &id) in chip_ids.iter().enumerate() {
        if !machine.chips.contains_key(&id) {
            return Err(SysError::UnknownChip(id));
        }
        if slot_by_id.insert(id, idx).is_some() {
            return Err(SysError::InvalidConfig(format!(
                "duplicate chip {id} in run_machine_chips_parallel"
            )));
        }
    }
    let n = chip_ids.len();
    let full_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    let budget = insns_per_round.max(1);
    let barrier = AbortableBarrier::new(n);
    let stop = AtomicBool::new(false);
    let all_wfi_flag = AtomicBool::new(false);
    let waiting_mask = AtomicU64::new(0);
    let flush_epochs: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
    let ctrl = SharedParallelCtrl {
        barrier: &barrier,
        stop: &stop,
        all_wfi_flag: &all_wfi_flag,
        waiting_mask: &waiting_mask,
        flush_epochs: &flush_epochs,
        full_mask,
    };

    let mut work: Vec<MachineWorkerSlot<'_>> = machine
        .chips
        .iter_mut()
        .filter_map(|(&id, chip)| {
            slot_by_id
                .get(&id)
                .map(|&slot_idx| MachineWorkerSlot { slot_idx, id, chip })
        })
        .collect();
    let mut outcomes = Vec::with_capacity(n);

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n);
        for slot in work.drain(..) {
            let coord = Arc::clone(coordinator);
            let ctrl_ref = &ctrl;
            handles.push(scope.spawn(move || {
                let mut guard = BarrierAbortGuard {
                    barrier: ctrl_ref.barrier,
                    armed: true,
                };
                let mut err = coord.preregister_sync_core(u32::from(slot.id.0)).err();
                let start_ic = slot.chip.emu().icount();
                let mut last_exit = SysExit::QuantumLimit;
                let mut seen_epoch = 0u64;
                let mut rounds_done = 0u64;
                for _ in 0..rounds {
                    if !ctrl_ref.barrier.wait() {
                        break;
                    }
                    if slot.slot_idx == 0 {
                        ctrl_ref.waiting_mask.store(0, Ordering::Relaxed);
                    }
                    if !ctrl_ref.barrier.wait() {
                        break;
                    }
                    if ctrl_ref.stop.load(Ordering::Acquire)
                        || ctrl_ref.all_wfi_flag.load(Ordering::Acquire)
                    {
                        break;
                    }
                    let round_start = slot.chip.emu().icount();
                    if err.is_none() && matches!(last_exit, SysExit::QuantumLimit) {
                        match run_single_parallel_round(
                            slot.slot_idx,
                            slot.id,
                            slot.chip,
                            budget,
                            hooks,
                            ctrl_ref,
                            &mut seen_epoch,
                        ) {
                            Ok(ex) => last_exit = ex,
                            Err(e) => {
                                err = Some(e);
                                ctrl_ref.stop.store(true, Ordering::Release);
                            }
                        }
                    }
                    let round_delta = slot.chip.emu().icount().saturating_sub(round_start);
                    if err.is_none()
                        && let Err(e) = hooks.on_round_end(slot.id, slot.chip, round_delta)
                    {
                        err = Some(e);
                        ctrl_ref.stop.store(true, Ordering::Release);
                    }
                    if slot.chip.is_waiting_for_irq() || slot.chip.is_halted() {
                        let _prev = ctrl_ref
                            .waiting_mask
                            .fetch_or(1u64 << slot.slot_idx, Ordering::AcqRel);
                    }
                    rounds_done = rounds_done.saturating_add(1);
                    if !ctrl_ref.barrier.wait() {
                        break;
                    }
                    if slot.slot_idx == 0 {
                        if ctrl_ref.waiting_mask.load(Ordering::Acquire) == ctrl_ref.full_mask {
                            ctrl_ref.all_wfi_flag.store(true, Ordering::Release);
                        }
                        if hooks.has_pending_wakeups() {
                            ctrl_ref.stop.store(true, Ordering::Release);
                        }
                    }
                }
                guard.armed = false;
                let insns = slot.chip.emu().icount().saturating_sub(start_ic);
                MachineWorkerOutcome {
                    id: slot.id,
                    result: match err {
                        Some(e) => Err(e),
                        None => Ok(MachineWorkerStats {
                            insns,
                            exit: last_exit,
                            rounds: rounds_done,
                        }),
                    },
                }
            }));
        }
        for h in handles {
            match h.join() {
                Ok(out) => outcomes.push(out),
                Err(_panic) => {
                    return Err(SysError::InvalidConfig(
                        "parallel machine worker thread panicked".to_string(),
                    ));
                }
            }
        }
        Ok(())
    })?;

    let mut report = MachineParallelReport {
        rounds_executed: 0,
        per_chip_insns: BTreeMap::new(),
        per_chip_exit: BTreeMap::new(),
        all_waiting_for_irq: all_wfi_flag.load(Ordering::Acquire),
        stop_requested: stop.load(Ordering::Acquire),
    };
    for out in outcomes {
        let stats = out.result?;
        report.rounds_executed = report.rounds_executed.max(stats.rounds);
        let _p1 = report.per_chip_insns.insert(out.id, stats.insns);
        let _p2 = report.per_chip_exit.insert(out.id, stats.exit);
    }
    Ok(report)
}

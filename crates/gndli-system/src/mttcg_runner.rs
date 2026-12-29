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

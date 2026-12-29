//! Multi-vCPU SMP cluster, PSCI/SBI HSM, `DomainSlotTable`, and lock-free `AtomicExclusiveMonitor`
//! (`P1-2` / `G18`).
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, and deterministic under round-robin
//! scheduling. Enforces `MttcgCoordinator::preregister_sync_core` before `PSCI_CPU_ON`,
//! `SBI_HSM_HART_START`, or LAPIC `SIPI` brings a secondary vCPU online.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use gndli_core::{Address, AlignedVpn, MmuMode};
use gndli_emu::{SharedRamRegion, SharedRamSnapshot};
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, checked_end};
use crate::chip::{Chip, ChipSnapshot};
use crate::error::{SysError, SysExit};
use crate::periph::{IpiDeliveryMode, IpiShorthand, LapicIpi};

pub use crate::smp_sync::{
    AtomicExclusiveMonitor, DEFAULT_DOMAIN_SLOTS, DEFAULT_MONITOR_STRIPES, DomainSlotEntry,
    DomainSlotKey, DomainSlotTable, DomainSwitchOutcome, EXCLUSIVE_GRANULE_BYTES, ExclusiveToken,
    MttcgCoordinator,
};

/// PSCI `PSCI_VERSION` function ID (returns `0x0001_0001`, PSCI 1.1).
pub const PSCI_VERSION: u64 = 0x8400_0000;
/// PSCI `CPU_SUSPEND` (SMC32).
pub const PSCI_CPU_SUSPEND_32: u64 = 0x8400_0001;
/// PSCI `CPU_SUSPEND` (SMC64).
pub const PSCI_CPU_SUSPEND_64: u64 = 0xc400_0001;
/// PSCI `CPU_OFF` function ID.
pub const PSCI_CPU_OFF: u64 = 0x8400_0002;
/// PSCI `CPU_ON` (SMC32).
pub const PSCI_CPU_ON_32: u64 = 0x8400_0003;
/// PSCI `CPU_ON` (SMC64).
pub const PSCI_CPU_ON: u64 = 0xc400_0003;
/// PSCI `AFFINITY_INFO` (SMC64).
pub const PSCI_AFFINITY_INFO_64: u64 = 0xc400_0004;
/// PSCI `SYSTEM_OFF` function ID.
pub const PSCI_SYSTEM_OFF: u64 = 0x8400_0008;
/// PSCI `SYSTEM_RESET` function ID.
pub const PSCI_SYSTEM_RESET: u64 = 0x8400_0009;
/// Advertised PSCI version (`1.1`).
pub const PSCI_VERSION_1_1: u32 = 0x0001_0001;

/// PSCI status: operation succeeded.
pub const PSCI_SUCCESS: i64 = 0;
/// PSCI status: function not supported.
pub const PSCI_NOT_SUPPORTED: i64 = -1;
/// PSCI status: invalid parameters.
pub const PSCI_INVALID_PARAMETERS: i64 = -2;
/// PSCI status: operation denied.
pub const PSCI_DENIED: i64 = -3;
/// PSCI status: target CPU is already online.
pub const PSCI_ALREADY_ON: i64 = -4;

/// RISC-V SBI Hart State Management (`HSM`) extension ID (`"HSM"`).
pub const SBI_EXT_HSM: u64 = 0x0048_534d;
/// SBI HSM function ID: `hart_start(hartid, start_addr, opaque)`.
pub const SBI_HSM_HART_START: u64 = 0;
/// SBI HSM function ID: `hart_stop()`.
pub const SBI_HSM_HART_STOP: u64 = 1;
/// SBI HSM function ID: `hart_get_status(hartid)`.
pub const SBI_HSM_HART_GET_STATUS: u64 = 2;
/// SBI HSM function ID: `hart_suspend(suspend_type, resume_addr, opaque)`.
pub const SBI_HSM_HART_SUSPEND: u64 = 3;

/// SBI status: success.
pub const SBI_SUCCESS: i64 = 0;
/// SBI status: generic failure.
pub const SBI_ERR_FAILED: i64 = -1;
/// SBI status: extension/function not supported.
pub const SBI_ERR_NOT_SUPPORTED: i64 = -2;
/// SBI status: invalid parameter (e.g. unknown hart ID).
pub const SBI_ERR_INVALID_PARAM: i64 = -3;
/// SBI status: request denied.
pub const SBI_ERR_DENIED: i64 = -4;
/// SBI status: invalid start/resume address.
pub const SBI_ERR_INVALID_ADDRESS: i64 = -5;
/// SBI status: target hart is already available/started.
pub const SBI_ERR_ALREADY_AVAILABLE: i64 = -6;

/// Standard RISC-V SBI return pair `(error, value)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SbiRet {
    /// SBI error code (`0` = [`SBI_SUCCESS`], negative on failure).
    pub error: i64,
    /// Optional return payload.
    pub value: u64,
}

impl SbiRet {
    /// Construct a successful SBI return carrying `value`.
    #[must_use]
    pub const fn ok(value: u64) -> Self {
        Self {
            error: SBI_SUCCESS,
            value,
        }
    }

    /// Construct a failing SBI return carrying `error`.
    #[must_use]
    pub const fn err(error: i64) -> Self {
        Self { error, value: 0 }
    }
}

/// Lifecycle state of one vCPU inside [`VcpuCluster`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VcpuState {
    /// Powered off / parked in reset (eligible for `PSCI_CPU_ON`, `hart_start`, or `SIPI`).
    Off,
    /// Actively scheduled in deterministic round-robin rounds.
    Running,
    /// Suspended awaiting interrupt wake-up.
    Suspended,
    /// Permanently halted.
    Halted,
}

struct ClusterSharedRam {
    name: String,
    base: u64,
    region: SharedRamRegion,
}

/// Complete deterministic snapshot of a [`VcpuCluster`].
#[derive(Clone, Debug)]
pub struct VcpuClusterSnapshot {
    vcpus: BTreeMap<u32, ChipSnapshot>,
    states: BTreeMap<u32, VcpuState>,
    domain_slots: BTreeMap<u32, DomainSlotTable>,
    shared_rams: BTreeMap<String, SharedRamSnapshot>,
    coordinator: Vec<u8>,
    system_off: bool,
    system_reset: bool,
}

impl VcpuClusterSnapshot {
    /// Borrow captured shared-RAM snapshots keyed by region name.
    #[must_use]
    pub const fn shared_ram_snapshots(&self) -> &BTreeMap<String, SharedRamSnapshot> {
        &self.shared_rams
    }
}

/// Deterministic multi-vCPU SMP cluster with round-robin scheduling, PSCI, RISC-V SBI HSM,
/// LAPIC `INIT`/`SIPI`, per-vCPU [`DomainSlotTable`], and [`MttcgCoordinator`].
pub struct VcpuCluster {
    vcpus: BTreeMap<u32, Chip>,
    states: BTreeMap<u32, VcpuState>,
    mpidr_to_id: BTreeMap<u64, u32>,
    domain_slots: BTreeMap<u32, DomainSlotTable>,
    shared_rams: Vec<ClusterSharedRam>,
    coordinator: Arc<MttcgCoordinator>,
    quantum_insns: u64,
    intercept_psci: bool,
    system_off: bool,
    system_reset: bool,
}

impl core::fmt::Debug for VcpuCluster {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("VcpuCluster")
            .field("vcpus", &self.vcpus.len())
            .field("states", &self.states)
            .field("quantum_insns", &self.quantum_insns)
            .field("system_off", &self.system_off)
            .finish()
    }
}

impl VcpuCluster {
    /// Create an empty SMP cluster executing `quantum_insns` per running vCPU per round.
    #[must_use]
    pub fn new(quantum_insns: u64) -> Self {
        Self {
            vcpus: BTreeMap::new(),
            states: BTreeMap::new(),
            mpidr_to_id: BTreeMap::new(),
            domain_slots: BTreeMap::new(),
            shared_rams: Vec::new(),
            coordinator: Arc::new(MttcgCoordinator::new()),
            quantum_insns: quantum_insns.max(1),
            intercept_psci: true,
            system_off: false,
            system_reset: false,
        }
    }

    /// Attach a coherent [`SharedRamRegion`] at `base` across all currently registered vCPUs
    /// and record it so future [`Self::add_vcpu`] calls inherit the mapping automatically.
    pub fn attach_shared_ram(
        &mut self,
        name: impl Into<String>,
        base: u64,
        region: SharedRamRegion,
    ) -> Result<(), SysError> {
        let name = name.into();
        if self.shared_rams.iter().any(|entry| entry.name == name) {
            return Err(SysError::InvalidConfig(format!(
                "duplicate cluster shared RAM `{name}`"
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
        self.shared_rams
            .push(ClusterSharedRam { name, base, region });
        Ok(())
    }

    /// Borrow a cluster-attached [`SharedRamRegion`] by name.
    #[must_use]
    pub fn shared_ram(&self, name: &str) -> Option<&SharedRamRegion> {
        self.shared_rams
            .iter()
            .find(|entry| entry.name == name)
            .map(|entry| &entry.region)
    }

    /// Enable or disable automatic PSCI handling when a vCPU traps on `SMC`/`HVC` (default `true`).
    pub fn set_intercept_psci(&mut self, enable: bool) {
        self.intercept_psci = enable;
    }

    /// Register a vCPU with identifier `vcpu_id`, affinity/MPIDR `mpidr`, and `initial_state`.
    pub fn add_vcpu(
        &mut self,
        vcpu_id: u32,
        mpidr: u64,
        mut chip: Chip,
        initial_state: VcpuState,
    ) -> Result<(), SysError> {
        if self.vcpus.contains_key(&vcpu_id) {
            return Err(SysError::InvalidConfig(format!(
                "duplicate vCPU id {vcpu_id}"
            )));
        }
        if self.mpidr_to_id.contains_key(&mpidr) {
            return Err(SysError::InvalidConfig(format!(
                "duplicate vCPU MPIDR/affinity {mpidr:#x}"
            )));
        }
        for entry in &self.shared_rams {
            chip.attach_shared_ram(entry.base, entry.region.clone())?;
        }
        match initial_state {
            VcpuState::Running => {
                self.coordinator.preregister_sync_core(vcpu_id)?;
                self.coordinator.mark_online(vcpu_id)?;
                chip.set_halted(false);
            }
            VcpuState::Off | VcpuState::Halted => {
                chip.set_halted(true);
            }
            VcpuState::Suspended => {
                self.coordinator.preregister_sync_core(vcpu_id)?;
                self.coordinator.mark_online(vcpu_id)?;
                chip.set_halted(false);
                chip.waiting_for_irq = true;
            }
        }
        let _p1 = self.vcpus.insert(vcpu_id, chip);
        let _p2 = self.states.insert(vcpu_id, initial_state);
        let _p3 = self.mpidr_to_id.insert(mpidr, vcpu_id);
        let _p4 = self
            .domain_slots
            .insert(vcpu_id, DomainSlotTable::default());
        Ok(())
    }

    /// Borrow vCPU `vcpu_id`.
    #[must_use]
    pub fn vcpu(&self, vcpu_id: u32) -> Option<&Chip> {
        self.vcpus.get(&vcpu_id)
    }

    /// Mutably borrow vCPU `vcpu_id`.
    pub fn vcpu_mut(&mut self, vcpu_id: u32) -> Option<&mut Chip> {
        self.vcpus.get_mut(&vcpu_id)
    }

    /// Return the lifecycle state of `vcpu_id`.
    #[must_use]
    pub fn vcpu_state(&self, vcpu_id: u32) -> Option<VcpuState> {
        self.states.get(&vcpu_id).copied()
    }

    /// Return all registered vCPU IDs in ascending deterministic order.
    #[must_use]
    pub fn vcpu_ids(&self) -> Vec<u32> {
        self.vcpus.keys().copied().collect()
    }

    /// Return the number of vCPUs currently in [`VcpuState::Running`].
    #[must_use]
    pub fn running_count(&self) -> usize {
        self.states
            .values()
            .filter(|&&s| s == VcpuState::Running)
            .count()
    }

    /// Return `true` if `PSCI_SYSTEM_OFF` was invoked.
    #[must_use]
    pub const fn is_system_off(&self) -> bool {
        self.system_off
    }

    /// Return `true` if `PSCI_SYSTEM_RESET` was invoked.
    #[must_use]
    pub const fn is_system_reset(&self) -> bool {
        self.system_reset
    }

    /// Borrow the shared [`MttcgCoordinator`].
    #[must_use]
    pub const fn coordinator(&self) -> &Arc<MttcgCoordinator> {
        &self.coordinator
    }

    /// Borrow the [`DomainSlotTable`] of `vcpu_id`.
    #[must_use]
    pub fn domain_slots(&self, vcpu_id: u32) -> Option<&DomainSlotTable> {
        self.domain_slots.get(&vcpu_id)
    }

    /// Mutably borrow the [`DomainSlotTable`] of `vcpu_id`.
    pub fn domain_slots_mut(&mut self, vcpu_id: u32) -> Option<&mut DomainSlotTable> {
        self.domain_slots.get_mut(&vcpu_id)
    }

    /// Handle a PSCI firmware call from `caller_vcpu`.
    pub fn psci_call(
        &mut self,
        caller_vcpu: u32,
        func_id: u64,
        arg0: u64,
        arg1: u64,
        arg2: u64,
    ) -> i64 {
        match func_id {
            PSCI_VERSION => i64::from(PSCI_VERSION_1_1),
            PSCI_CPU_ON | PSCI_CPU_ON_32 => self.psci_cpu_on(arg0, arg1, arg2),
            PSCI_CPU_OFF => self.psci_cpu_off(caller_vcpu),
            PSCI_CPU_SUSPEND_32 | PSCI_CPU_SUSPEND_64 => {
                if let Some(chip) = self.vcpus.get_mut(&caller_vcpu) {
                    chip.waiting_for_irq = true;
                    let _prev = self.states.insert(caller_vcpu, VcpuState::Suspended);
                    PSCI_SUCCESS
                } else {
                    PSCI_INVALID_PARAMETERS
                }
            }
            PSCI_AFFINITY_INFO_64 => match self
                .mpidr_to_id
                .get(&arg0)
                .and_then(|id| self.states.get(id))
            {
                Some(VcpuState::Running | VcpuState::Suspended) => 0, // ON
                Some(VcpuState::Off | VcpuState::Halted) => 1,        // OFF
                None => PSCI_INVALID_PARAMETERS,
            },
            PSCI_SYSTEM_OFF => {
                self.system_off = true;
                self.halt_all();
                PSCI_SUCCESS
            }
            PSCI_SYSTEM_RESET => {
                self.system_reset = true;
                self.halt_all();
                PSCI_SUCCESS
            }
            _ => PSCI_NOT_SUPPORTED,
        }
    }

    /// Execute `PSCI_CPU_ON (0xC400_0003)` on `target_mpidr` at `entry_point` with `context_id`.
    ///
    /// Always invokes [`MttcgCoordinator::preregister_sync_core`] before marking the target online.
    pub fn psci_cpu_on(&mut self, target_mpidr: u64, entry_point: u64, context_id: u64) -> i64 {
        let Some(&target_id) = self.mpidr_to_id.get(&target_mpidr) else {
            return PSCI_INVALID_PARAMETERS;
        };
        match self.states.get(&target_id).copied() {
            Some(VcpuState::Running | VcpuState::Suspended) => return PSCI_ALREADY_ON,
            Some(VcpuState::Off | VcpuState::Halted) => {}
            None => return PSCI_INVALID_PARAMETERS,
        }
        if self.bring_online(target_id, entry_point).is_err() {
            return PSCI_DENIED;
        }
        if let Some(chip) = self.vcpus.get_mut(&target_id) {
            set_reg_if_present(chip, &["x0", "X0", "r0", "R0"], u128::from(context_id));
        }
        PSCI_SUCCESS
    }

    /// Execute `PSCI_CPU_OFF (0x8400_0002)` for `caller_vcpu`.
    pub fn psci_cpu_off(&mut self, caller_vcpu: u32) -> i64 {
        let Some(chip) = self.vcpus.get_mut(&caller_vcpu) else {
            return PSCI_DENIED;
        };
        chip.set_halted(true);
        let _prev = self.states.insert(caller_vcpu, VcpuState::Off);
        self.coordinator.mark_offline(caller_vcpu);
        PSCI_SUCCESS
    }

    /// Handle a RISC-V SBI HSM call (`extension = 0x0048_534d`) from `caller_hart`.
    pub fn sbi_hsm_call(
        &mut self,
        caller_hart: u32,
        fid: u64,
        arg0: u64,
        arg1: u64,
        arg2: u64,
    ) -> SbiRet {
        match fid {
            SBI_HSM_HART_START => self.sbi_hart_start(arg0, arg1, arg2),
            SBI_HSM_HART_STOP => self.sbi_hart_stop(caller_hart),
            SBI_HSM_HART_GET_STATUS => {
                let Ok(hart_id) = u32::try_from(arg0) else {
                    return SbiRet::err(SBI_ERR_INVALID_PARAM);
                };
                match self.states.get(&hart_id).copied() {
                    Some(VcpuState::Running) => SbiRet::ok(0), // STARTED
                    Some(VcpuState::Off | VcpuState::Halted) => SbiRet::ok(1), // STOPPED
                    Some(VcpuState::Suspended) => SbiRet::ok(4), // SUSPENDED
                    None => SbiRet::err(SBI_ERR_INVALID_PARAM),
                }
            }
            SBI_HSM_HART_SUSPEND => {
                if let Some(chip) = self.vcpus.get_mut(&caller_hart) {
                    chip.waiting_for_irq = true;
                    let _prev = self.states.insert(caller_hart, VcpuState::Suspended);
                    SbiRet::ok(0)
                } else {
                    SbiRet::err(SBI_ERR_FAILED)
                }
            }
            _ => SbiRet::err(SBI_ERR_NOT_SUPPORTED),
        }
    }

    /// Start RISC-V hart `hart_id` at `start_addr` with `a0 = hart_id` and `a1 = opaque`.
    pub fn sbi_hart_start(&mut self, hart_id: u64, start_addr: u64, opaque: u64) -> SbiRet {
        let Ok(target_id) = u32::try_from(hart_id) else {
            return SbiRet::err(SBI_ERR_INVALID_PARAM);
        };
        if (start_addr & 1) != 0 {
            return SbiRet::err(SBI_ERR_INVALID_ADDRESS);
        }
        match self.states.get(&target_id).copied() {
            Some(VcpuState::Running | VcpuState::Suspended) => {
                return SbiRet::err(SBI_ERR_ALREADY_AVAILABLE);
            }
            Some(VcpuState::Off | VcpuState::Halted) => {}
            None => return SbiRet::err(SBI_ERR_INVALID_PARAM),
        }
        if self.bring_online(target_id, start_addr).is_err() {
            return SbiRet::err(SBI_ERR_DENIED);
        }
        if let Some(chip) = self.vcpus.get_mut(&target_id) {
            set_reg_if_present(chip, &["a0", "A0", "x10"], u128::from(hart_id));
            set_reg_if_present(chip, &["a1", "A1", "x11"], u128::from(opaque));
        }
        SbiRet::ok(0)
    }

    /// Stop the calling RISC-V hart.
    pub fn sbi_hart_stop(&mut self, caller_hart: u32) -> SbiRet {
        let Some(chip) = self.vcpus.get_mut(&caller_hart) else {
            return SbiRet::err(SBI_ERR_FAILED);
        };
        chip.set_halted(true);
        let _prev = self.states.insert(caller_hart, VcpuState::Off);
        self.coordinator.mark_offline(caller_hart);
        SbiRet::ok(0)
    }

    /// Deliver a decoded [`LapicIpi`] from `sender_vcpu` to matching target vCPU(s),
    /// returning the count of affected vCPUs.
    pub fn deliver_lapic_ipi(&mut self, sender_vcpu: u32, ipi: LapicIpi) -> usize {
        let targets: Vec<u32> = match ipi.shorthand {
            IpiShorthand::SelfOnly => vec![sender_vcpu],
            IpiShorthand::AllIncludingSelf => self.vcpus.keys().copied().collect(),
            IpiShorthand::AllExcludingSelf => self
                .vcpus
                .keys()
                .copied()
                .filter(|&id| id != sender_vcpu)
                .collect(),
            IpiShorthand::NoShorthand => self
                .mpidr_to_id
                .get(&u64::from(ipi.dest_apic_id))
                .copied()
                .into_iter()
                .collect(),
        };
        let mut affected = 0usize;
        for id in targets {
            match ipi.delivery_mode {
                IpiDeliveryMode::Init => {
                    if let Some(chip) = self.vcpus.get_mut(&id) {
                        chip.set_halted(true);
                        let _prev = self.states.insert(id, VcpuState::Off);
                        self.coordinator.mark_offline(id);
                        affected += 1;
                    }
                }
                IpiDeliveryMode::StartUp => {
                    if let Some(entry) = ipi.sipi_start_addr()
                        && matches!(
                            self.states.get(&id).copied(),
                            Some(VcpuState::Off | VcpuState::Halted)
                        )
                        && self.bring_online(id, entry).is_ok()
                    {
                        affected += 1;
                    }
                }
                IpiDeliveryMode::Fixed | IpiDeliveryMode::LowestPriority | IpiDeliveryMode::Nmi => {
                    if let Some(chip) = self.vcpus.get_mut(&id)
                        && matches!(
                            self.states.get(&id).copied(),
                            Some(VcpuState::Running | VcpuState::Suspended)
                        )
                        && chip.raise_irq(u32::from(ipi.vector)).is_ok()
                    {
                        let _prev = self.states.insert(id, VcpuState::Running);
                        affected += 1;
                    }
                }
                IpiDeliveryMode::Smi | IpiDeliveryMode::Reserved(_) => {}
            }
        }
        affected
    }

    fn bring_online(&mut self, target_id: u32, entry_point: u64) -> Result<(), SysError> {
        self.coordinator.preregister_sync_core(target_id)?;
        self.coordinator.mark_online(target_id)?;
        if let Some(chip) = self.vcpus.get_mut(&target_id) {
            let space = chip.default_space();
            chip.emu_mut().set_pc(Address::new(space, entry_point));
            chip.waiting_for_irq = false;
            chip.set_halted(false);
        }
        let _prev = self.states.insert(target_id, VcpuState::Running);
        Ok(())
    }

    fn halt_all(&mut self) {
        let ids: Vec<u32> = self.vcpus.keys().copied().collect();
        for id in ids {
            if let Some(chip) = self.vcpus.get_mut(&id) {
                chip.set_halted(true);
            }
            let _prev = self.states.insert(id, VcpuState::Halted);
            self.coordinator.mark_offline(id);
        }
    }

    /// Reset a single vCPU `vcpu_id` using `opts` and transition it to `next_state` without
    /// disturbing peer vCPUs.
    pub fn reset_vcpu(
        &mut self,
        vcpu_id: u32,
        opts: &crate::soc::CoreResetOptions,
        next_state: VcpuState,
    ) -> Result<(), SysError> {
        let chip = self
            .vcpus
            .get_mut(&vcpu_id)
            .ok_or_else(|| SysError::InvalidConfig(format!("unknown vCPU id {vcpu_id}")))?;
        chip.reset_core(opts)?;
        match next_state {
            VcpuState::Running => {
                self.coordinator.preregister_sync_core(vcpu_id)?;
                self.coordinator.mark_online(vcpu_id)?;
                chip.set_halted(false);
                chip.waiting_for_irq = false;
            }
            VcpuState::Suspended => {
                self.coordinator.preregister_sync_core(vcpu_id)?;
                self.coordinator.mark_online(vcpu_id)?;
                chip.set_halted(false);
                chip.waiting_for_irq = true;
            }
            VcpuState::Off | VcpuState::Halted => {
                chip.set_halted(true);
                self.coordinator.mark_offline(vcpu_id);
            }
        }
        let _prev = self.states.insert(vcpu_id, next_state);
        Ok(())
    }

    /// Collect a read-only [`crate::soc::CoreIntrospection`] report for `vcpu_id`.
    #[must_use]
    pub fn introspect_vcpu(
        &self,
        vcpu_id: u32,
        reg_names: &[&str],
    ) -> Option<crate::soc::CoreIntrospection> {
        self.vcpus.get(&vcpu_id).map(|c| c.introspect(reg_names))
    }

    /// Broadcast a 4 KiB-aligned VPN invalidation across all vCPUs in the cluster, returning
    /// the new monotonic shootdown epoch.
    pub fn broadcast_invalidate_vpn(&mut self, vpn: AlignedVpn, mode: Option<MmuMode>) -> u64 {
        let epoch = self.coordinator.record_shootdown(vpn, mode);
        for chip in self.vcpus.values_mut() {
            match mode {
                Some(m) => chip.invalidate_vpn_in_mode(m, vpn),
                None => chip.invalidate_vpn(vpn),
            }
        }
        epoch
    }

    /// Execute one deterministic ascending-`vcpu_id` round-robin scheduling pass across all
    /// currently running vCPUs.
    pub fn step_round(&mut self) -> Result<BTreeMap<u32, SysExit>, SysError> {
        let ids: Vec<u32> = self.vcpus.keys().copied().collect();
        let mut exits = BTreeMap::new();
        for id in ids {
            if self.states.get(&id).copied() != Some(VcpuState::Running) {
                continue;
            }
            let budget = self.quantum_insns;
            let exit = {
                let Some(chip) = self.vcpus.get_mut(&id) else {
                    continue;
                };
                let _smc = chip.sync_shared_ram_smc()?;
                chip.poll_peripheral_irqs()?;
                chip.run_instructions(budget)?
            };
            let final_exit = match exit {
                SysExit::Halted => {
                    let _prev = self.states.insert(id, VcpuState::Halted);
                    self.coordinator.mark_offline(id);
                    SysExit::Halted
                }
                SysExit::HostTrap { ref reason, .. }
                    if self.intercept_psci
                        && (reason.starts_with("SMC ") || reason.starts_with("HVC ")) =>
                {
                    if self.try_handle_trapped_psci(id) {
                        SysExit::QuantumLimit
                    } else {
                        exit
                    }
                }
                other => other,
            };
            let _prev = exits.insert(id, final_exit);
        }
        Ok(exits)
    }

    fn try_handle_trapped_psci(&mut self, caller_id: u32) -> bool {
        let args = {
            let Some(chip) = self.vcpus.get(&caller_id) else {
                return false;
            };
            let Some(fid) = get_reg_if_present(chip, &["x0", "X0", "r0", "R0"]) else {
                return false;
            };
            if !matches!(
                fid,
                PSCI_VERSION
                    | PSCI_CPU_SUSPEND_32
                    | PSCI_CPU_SUSPEND_64
                    | PSCI_CPU_OFF
                    | PSCI_CPU_ON_32
                    | PSCI_CPU_ON
                    | PSCI_AFFINITY_INFO_64
                    | PSCI_SYSTEM_OFF
                    | PSCI_SYSTEM_RESET
            ) {
                return false;
            }
            let a0 = get_reg_if_present(chip, &["x1", "X1", "r1", "R1"]).unwrap_or(0);
            let a1 = get_reg_if_present(chip, &["x2", "X2", "r2", "R2"]).unwrap_or(0);
            let a2 = get_reg_if_present(chip, &["x3", "X3", "r3", "R3"]).unwrap_or(0);
            (fid, a0, a1, a2)
        };
        let ret = self.psci_call(caller_id, args.0, args.1, args.2, args.3);
        if let Some(chip) = self.vcpus.get_mut(&caller_id) {
            set_reg_if_present(chip, &["x0", "X0", "r0", "R0"], u128::from(ret as u64));
            if let Some(el3) = chip.el3.as_mut()
                && let Ok(frame) = el3.eret()
            {
                let space = chip.default_space();
                chip.security = frame.security;
                chip.emu.set_pc(Address::new(space, frame.pc));
                chip.sync_mmu_mode();
            }
        }
        true
    }

    /// Execute up to `max_rounds` round-robin rounds, stopping early if no vCPU remains running.
    pub fn run_rounds(&mut self, max_rounds: u64) -> Result<u64, SysError> {
        let mut done = 0u64;
        while done < max_rounds && self.running_count() > 0 && !self.system_off {
            let _exits = self.step_round()?;
            done += 1;
        }
        Ok(done)
    }

    /// Capture a deterministic CoW snapshot of the entire cluster.
    pub fn snapshot(&mut self) -> Result<VcpuClusterSnapshot, SysError> {
        let mut vcpus = BTreeMap::new();
        for (&id, chip) in &mut self.vcpus {
            let _prev = vcpus.insert(id, chip.snapshot()?);
        }
        let mut shared_rams = BTreeMap::new();
        for entry in &self.shared_rams {
            let _prev = shared_rams.insert(entry.name.clone(), entry.region.snapshot());
        }
        Ok(VcpuClusterSnapshot {
            vcpus,
            states: self.states.clone(),
            domain_slots: self.domain_slots.clone(),
            shared_rams,
            coordinator: self.coordinator.snapshot()?,
            system_off: self.system_off,
            system_reset: self.system_reset,
        })
    }

    /// Restore the entire cluster from `snap`.
    pub fn restore(&mut self, snap: &VcpuClusterSnapshot) -> Result<(), SysError> {
        for (&id, chip) in &mut self.vcpus {
            let csnap = snap
                .vcpus
                .get(&id)
                .ok_or_else(|| SysError::Snapshot(format!("missing snapshot for vCPU {id}")))?;
            chip.restore(csnap)?;
        }
        for entry in &self.shared_rams {
            let rsnap = snap.shared_rams.get(&entry.name).ok_or_else(|| {
                SysError::Snapshot(format!(
                    "missing snapshot for cluster shared RAM `{}`",
                    entry.name
                ))
            })?;
            entry.region.restore(rsnap)?;
        }
        for chip in self.vcpus.values_mut() {
            let _smc = chip.sync_shared_ram_smc()?;
        }
        self.coordinator.restore(&snap.coordinator)?;
        self.states = snap.states.clone();
        self.domain_slots = snap.domain_slots.clone();
        self.system_off = snap.system_off;
        self.system_reset = snap.system_reset;
        Ok(())
    }
}

fn get_reg_if_present(chip: &Chip, names: &[&str]) -> Option<u64> {
    let regs = &chip.emu().isa_info().registers;
    for &name in names {
        if regs.by_name(name).is_some()
            && let Ok(val) = chip.emu().get_reg(name)
        {
            return Some(val as u64);
        }
    }
    None
}

pub(crate) fn set_reg_if_present(chip: &mut Chip, names: &[&str], value: u128) {
    let target = {
        let regs = &chip.emu().isa_info().registers;
        names.iter().copied().find(|&n| regs.by_name(n).is_some())
    };
    if let Some(name) = target {
        let _res = chip.emu_mut().set_reg(name, value);
    }
}

//! Multi-chip clusters, coherent shared RAM bindings, execution pause/resume, peer-bus
//! bridging, and fabric-firewall/IOMMU DMA helpers for [`Machine`].

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use gndli_emu::{SharedRamRegion, SharedRamSnapshot};
use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral, checked_end};
use crate::chip::ChipSnapshot;
use crate::error::{SysError, SysExit};
use crate::firewall_ip::FirewalledPhysMem;
use crate::iommu_extra::SharedIommu;
use crate::machine::Machine;
use crate::mmu::{PhysMem, SoftMmuPhys};
use crate::smp::AtomicExclusiveMonitor;
use crate::time::ChipId;
use crate::trust::{BusTxn, FirewallRange, InitiatorId, SecurityState, SharedFabricFirewall};

/// Execution lifecycle state of an individual chip inside a [`Machine`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum CoreRunState {
    /// Chip is eligible to execute during [`Machine::run_quanta`].
    #[default]
    Running,
    /// Chip (or its owning machine) is paused and skipped by scheduling.
    Paused,
    /// Chip has transitioned into the halted state.
    Halted,
    /// Chip is powered off.
    Off,
}

/// Symmetry classification of a [`ChipCluster`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ClusterKind {
    /// Identical ISA cores forming a symmetric multiprocessing cluster.
    #[default]
    HomogeneousSmp,
    /// Mixed ISA or role cores grouped under a shared domain.
    Heterogeneous,
}

/// Named nominal clock domain applied to every chip in a [`ChipCluster`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClockDomain {
    /// Human-readable clock domain name.
    pub name: String,
    /// Nominal clock frequency in Hz.
    pub hz: u64,
}

/// Attachment record mapping a named [`SharedRamRegion`] into a cluster at `base`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SharedRamBinding {
    /// Name of the registered [`SharedRamRegion`].
    pub name: String,
    /// Physical base address in each member chip's default address space.
    pub base: u64,
}

/// Attachment record mapping a named [`SharedRamRegion`] onto one chip at `base`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MachineRamBinding {
    /// Name of the registered [`SharedRamRegion`].
    pub name: String,
    /// Target chip identifier.
    pub chip: ChipId,
    /// Physical base address in `chip`'s default address space.
    pub base: u64,
}

/// Logical group of chips sharing a clock domain, shared-RAM bindings, and exclusive monitor.
#[derive(Clone, Debug)]
pub struct ChipCluster {
    /// Unique cluster name within its owning [`Machine`].
    pub name: String,
    /// Homogeneous SMP or heterogeneous grouping kind.
    pub kind: ClusterKind,
    /// Member chip identifiers.
    pub chips: Vec<ChipId>,
    /// Optional nominal clock domain applied to member chips when registered.
    pub clock_domain: Option<ClockDomain>,
    /// Shared-RAM regions attached to every chip in this cluster.
    pub shared_ram: Vec<SharedRamBinding>,
    /// Shared lock-free exclusive monitor backing LL/SC coordination in this cluster.
    pub exclusive_monitor: Arc<AtomicExclusiveMonitor>,
}

impl ChipCluster {
    /// Construct a new [`ChipCluster`] with a default striped [`AtomicExclusiveMonitor`].
    #[must_use]
    pub fn new(name: impl Into<String>, kind: ClusterKind, chips: Vec<ChipId>) -> Self {
        Self {
            name: name.into(),
            kind,
            chips,
            clock_domain: None,
            shared_ram: Vec::new(),
            exclusive_monitor: Arc::new(AtomicExclusiveMonitor::default()),
        }
    }
}

/// Deterministic snapshot of one [`ChipCluster`], its member chips, pause bits, and shared RAM.
#[derive(Clone, Debug)]
pub struct ClusterSnapshot {
    pub(crate) name: String,
    pub(crate) chips: BTreeMap<ChipId, ChipSnapshot>,
    pub(crate) paused_chips: BTreeSet<ChipId>,
    pub(crate) shared_ram: BTreeMap<String, SharedRamSnapshot>,
}

impl ClusterSnapshot {
    /// Return the captured cluster name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Return captured member chip identifiers in ascending deterministic order.
    #[must_use]
    pub fn chip_ids(&self) -> Vec<ChipId> {
        self.chips.keys().copied().collect()
    }

    /// Borrow the captured [`ChipSnapshot`] for `id`, if present.
    #[must_use]
    pub fn chip_snapshot(&self, id: ChipId) -> Option<&ChipSnapshot> {
        self.chips.get(&id)
    }

    /// Return captured shared-RAM region names in ascending deterministic order.
    #[must_use]
    pub fn shared_ram_names(&self) -> Vec<String> {
        self.shared_ram.keys().cloned().collect()
    }
}

/// [`PhysMem`] adapter backed by a [`SharedRamRegion`] mapped at physical address `base`.
#[derive(Clone, Debug)]
pub struct SharedRamPhys {
    region: SharedRamRegion,
    base: u64,
}

impl SharedRamPhys {
    /// Create an adapter exposing `region` starting at physical address `base`.
    #[must_use]
    pub const fn new(region: SharedRamRegion, base: u64) -> Self {
        Self { region, base }
    }
}

impl PhysMem for SharedRamPhys {
    fn read_phys(&mut self, paddr: u64, buf: &mut [u8]) -> Result<(), String> {
        let off = paddr
            .checked_sub(self.base)
            .ok_or_else(|| "address below base".to_string())?;
        self.region
            .read_bytes_raw(off, buf)
            .map_err(|e| e.to_string())
    }

    fn write_phys(&mut self, paddr: u64, data: &[u8]) -> Result<(), String> {
        let off = paddr
            .checked_sub(self.base)
            .ok_or_else(|| "address below base".to_string())?;
        self.region
            .write_bytes_raw(off, data)
            .map_err(|e| e.to_string())
    }
}

/// Serialized metadata and transfer counters retained by [`PeerBusBridge`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerBusBridgeState {
    /// Peripheral display name.
    pub name: String,
    /// Exposed MMIO aperture size in bytes.
    pub size: u64,
    /// Originating chip identifier.
    pub src_chip: ChipId,
    /// Configured DMA stream identifier.
    pub stream_id: u32,
    /// Target IOVA/physical base address added to incoming offsets.
    pub target_base: u64,
    /// Whether accesses fail closed without an attached [`SharedIommu`].
    pub iommu_required: bool,
    /// Security domain of the target backing region.
    pub target_security: SecurityState,
    /// Total successful read transactions forwarded.
    pub read_count: u64,
    /// Total successful write transactions forwarded.
    pub write_count: u64,
    /// Total bytes read across the bridge.
    pub bytes_read: u64,
    /// Total bytes written across the bridge.
    pub bytes_written: u64,
}

/// In-machine MMIO bridge forwarding accesses in `0..size` to a target [`SharedRamRegion`]
/// through an optional [`SharedIommu`] and [`SharedFabricFirewall`].
///
/// Snapshot/restore preserves live handles to `target`, `iommu`, and `firewall`.
#[derive(Clone, Debug)]
pub struct PeerBusBridge {
    state: PeerBusBridgeState,
    target: SharedRamRegion,
    iommu: Option<SharedIommu>,
    firewall: Option<SharedFabricFirewall>,
}

impl PeerBusBridge {
    /// Construct a bridge targeting `target` at `target_base` with aperture `target.size()`.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        src_chip: ChipId,
        stream_id: u32,
        target_base: u64,
        target: SharedRamRegion,
    ) -> Self {
        let size = target.size().max(1);
        let state = PeerBusBridgeState {
            name: name.into(),
            size,
            src_chip,
            stream_id,
            target_base,
            iommu_required: false,
            target_security: SecurityState::NonSecure,
            read_count: 0,
            write_count: 0,
            bytes_read: 0,
            bytes_written: 0,
        };
        Self {
            state,
            target,
            iommu: None,
            firewall: None,
        }
    }

    /// Override the exposed MMIO aperture size in bytes (clamped to `>= 1`).
    #[must_use]
    pub fn with_size(mut self, size: u64) -> Self {
        self.state.size = size.max(1);
        self
    }

    /// Attach or detach the optional [`SharedIommu`] translating bridge transactions.
    #[must_use]
    pub fn with_iommu(mut self, iommu: Option<SharedIommu>) -> Self {
        self.iommu = iommu;
        self
    }

    /// Configure whether accesses fail closed when no [`SharedIommu`] is attached.
    #[must_use]
    pub const fn with_iommu_required(mut self, required: bool) -> Self {
        self.state.iommu_required = required;
        self
    }

    /// Attach or detach the optional [`SharedFabricFirewall`] enforcing downstream policy.
    #[must_use]
    pub fn with_firewall(mut self, firewall: Option<SharedFabricFirewall>) -> Self {
        self.firewall = firewall;
        self
    }

    /// Set the security state of the target backing region.
    #[must_use]
    pub const fn with_target_security(mut self, security: SecurityState) -> Self {
        self.state.target_security = security;
        self
    }

    /// Borrow the bridge metadata and transfer counters.
    #[must_use]
    pub const fn state(&self) -> &PeerBusBridgeState {
        &self.state
    }

    fn forward(&self, offset: u64, txn: &BusTxn, payload: DmaPayload<'_>) -> Result<u64, BusError> {
        let len = match &payload {
            DmaPayload::Read(b) => b.len() as u64,
            DmaPayload::Write(d) => d.len() as u64,
        };
        if len == 0 {
            return Ok(0);
        }
        let st = &self.state;
        if checked_end(offset, len)? > st.size {
            return Err(BusError::Unmapped { addr: txn.addr });
        }
        let addr = st
            .target_base
            .checked_add(offset)
            .ok_or(BusError::Overflow {
                addr: st.target_base,
                size: offset,
            })?;
        let _end = checked_end(addr, len)?;
        let mut raw = SharedRamPhys::new(self.target.clone(), st.target_base);
        let init = InitiatorId::Dma {
            chip: st.src_chip,
            stream_id: st.stream_id,
        };
        let mut fw_mem = FirewalledPhysMem::new(&mut raw, init, txn.security, txn.priv_level)
            .with_stream_id(st.stream_id)
            .with_target_security(st.target_security);
        if let Some(ref fw) = self.firewall {
            fw_mem = fw_mem.with_firewall(fw);
        }
        let (err_addr, res) =
            if let Some(ref io) = self.iommu {
                match payload {
                    DmaPayload::Read(b) => {
                        io.dma_read(st.stream_id, addr, txn.security, &mut fw_mem, b)
                    }
                    DmaPayload::Write(d) => {
                        fw_mem.enable_staging();
                        match io.dma_write(st.stream_id, addr, txn.security, &mut fw_mem, d) {
                            Ok(()) => fw_mem.commit().map_err(|reason| {
                                crate::iommu_extra::IommuDmaError {
                                    stream_id: st.stream_id,
                                    iova: addr,
                                    reason,
                                }
                            }),
                            Err(e) => Err(e),
                        }
                    }
                }
                .map_or_else(|e| (e.iova, Err(e.reason)), |()| (addr, Ok(())))
            } else if st.iommu_required {
                return Err(BusError::TrustViolation {
                    addr,
                    reason: format!("peer bridge `{}` requires an IOMMU", st.name),
                });
            } else {
                let r = match payload {
                    DmaPayload::Read(b) => fw_mem.read_phys(addr, b),
                    DmaPayload::Write(d) => fw_mem.write_phys(addr, d),
                };
                (addr, r)
            };
        res.map_err(|reason| {
            if is_trust_violation_reason(&reason) {
                BusError::TrustViolation {
                    addr: err_addr,
                    reason,
                }
            } else {
                BusError::DeviceFault {
                    component: st.name.clone(),
                    msg: reason,
                }
            }
        })?;
        Ok(len)
    }
}

impl Peripheral for PeerBusBridge {
    fn name(&self) -> &str {
        &self.state.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }

    fn size(&self) -> u64 {
        self.state.size
    }

    fn read(&mut self, offset: u64, txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let len = self.forward(offset, txn, DmaPayload::Read(buf))?;
        self.state.read_count = self.state.read_count.saturating_add(1);
        self.state.bytes_read = self.state.bytes_read.saturating_add(len);
        Ok(())
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let len = self.forward(offset, txn, DmaPayload::Write(data))?;
        self.state.write_count = self.state.write_count.saturating_add(1);
        self.state.bytes_written = self.state.bytes_written.saturating_add(len);
        Ok(())
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.state.read_count = 0;
        self.state.write_count = 0;
        self.state.bytes_read = 0;
        self.state.bytes_written = 0;
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard::to_allocvec(&self.state).map_err(|err| BusError::SnapshotCorrupt {
            component: self.state.name.clone(),
            msg: err.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let mk = |msg: String| BusError::SnapshotCorrupt {
            component: self.state.name.clone(),
            msg,
        };
        let (decoded, trailing): (PeerBusBridgeState, &[u8]) =
            postcard::take_from_bytes(data).map_err(|e| mk(e.to_string()))?;
        if !trailing.is_empty() {
            return Err(mk("trailing bytes".to_string()));
        }
        if decoded.size == 0 || decoded.size != self.state.size {
            return Err(mk(format!(
                "size mismatch: {} vs {}",
                self.state.size, decoded.size
            )));
        }
        self.state = decoded;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct DmaRequest<'a> {
    src_chip: ChipId,
    iommu_name: &'a str,
    target_chip: ChipId,
    stream_id: u32,
    iova: u64,
    security: SecurityState,
}

enum DmaPayload<'a> {
    Read(&'a mut [u8]),
    Write(&'a [u8]),
}

struct ClusterTargets {
    chips: BTreeSet<ChipId>,
    rams: BTreeSet<String>,
}

fn is_trust_violation_reason(reason: &str) -> bool {
    let lower = reason.to_ascii_lowercase();
    [
        "denied by rule",
        "default-deny",
        "protected region",
        "firewall",
        "rme gpt",
        "taint policy",
        "trust",
    ]
    .iter()
    .any(|k| lower.contains(k))
}

fn map_dma_fault(req: &DmaRequest<'_>, stream_id: u32, iova: u64, reason: String) -> SysExit {
    if is_trust_violation_reason(&reason) {
        SysExit::TrustViolation {
            chip: req.src_chip,
            addr: iova,
            initiator: InitiatorId::Dma {
                chip: req.src_chip,
                stream_id: req.stream_id,
            },
            security: req.security,
            reason,
        }
    } else {
        SysExit::IommuFault {
            stream_id,
            iova,
            reason,
        }
    }
}

impl Machine {
    /// Synchronize firewall RAM carveout watchpoints across every registered chip.
    pub fn sync_firewall_ram_carveouts(&mut self) -> Result<usize, SysError> {
        let ranges: Vec<FirewallRange> = self
            .fabric_firewall
            .as_ref()
            .map_or_else(Vec::new, SharedFabricFirewall::cpu_protected_ranges);
        let mut total = 0usize;
        for chip in self.chips.values_mut() {
            total = total.saturating_add(chip.set_firewall_carveouts(&ranges)?);
        }
        Ok(total)
    }

    /// Perform an IOMMU- and fabric-firewall-gated DMA read from `src_chip` to `target_chip`.
    // HYGIENE: explicit source-chip DMA signature mirrors existing `send_dma_read`
    #[expect(clippy::too_many_arguments)]
    pub fn send_dma_read_from(
        &mut self,
        src_chip: ChipId,
        iommu_name: &str,
        target_chip: ChipId,
        stream_id: u32,
        iova: u64,
        security: SecurityState,
        buf: &mut [u8],
    ) -> Result<(), SysExit> {
        let req = DmaRequest {
            src_chip,
            iommu_name,
            target_chip,
            stream_id,
            iova,
            security,
        };
        self.execute_dma(req, DmaPayload::Read(buf))
    }

    /// Perform an IOMMU- and fabric-firewall-gated DMA write from `src_chip` to `target_chip`,
    /// synchronizing shared-RAM SMC on `target_chip` afterward.
    // HYGIENE: explicit source-chip DMA signature mirrors existing `send_dma_write`
    #[expect(clippy::too_many_arguments)]
    pub fn send_dma_write_from(
        &mut self,
        src_chip: ChipId,
        iommu_name: &str,
        target_chip: ChipId,
        stream_id: u32,
        iova: u64,
        security: SecurityState,
        data: &[u8],
    ) -> Result<(), SysExit> {
        let req = DmaRequest {
            src_chip,
            iommu_name,
            target_chip,
            stream_id,
            iova,
            security,
        };
        self.execute_dma(req, DmaPayload::Write(data))
    }

    fn execute_dma(&mut self, req: DmaRequest<'_>, payload: DmaPayload<'_>) -> Result<(), SysExit> {
        let chip_id = Some(req.target_chip);
        if let Some(reason) = self.poison_reason() {
            let reason = format!("machine is poisoned: {reason}");
            return Err(SysExit::HostTrap {
                chip: chip_id,
                reason,
            });
        }
        let io = self.iommus.get(req.iommu_name).cloned().or_else(|| {
            self.smmus
                .get(req.iommu_name)
                .cloned()
                .map(SharedIommu::from_smmu)
        });
        let chip = self
            .chips
            .get_mut(&req.target_chip)
            .ok_or_else(|| SysExit::HostTrap {
                chip: chip_id,
                reason: format!("unknown chip {}", req.target_chip),
            })?;
        let io = io.ok_or_else(|| SysExit::HostTrap {
            chip: chip_id,
            reason: format!("unknown IOMMU `{}`", req.iommu_name),
        })?;
        let is_write = matches!(payload, DmaPayload::Write(_));
        let (space, target_sec) = (chip.default_space(), chip.security());
        let init = InitiatorId::Dma {
            chip: req.src_chip,
            stream_id: req.stream_id,
        };
        let res =
            {
                let mut phys = SoftMmuPhys {
                    mmu: chip.emu.mmu_mut(),
                    space,
                };
                let mut fw_mem = FirewalledPhysMem::new(&mut phys, init, req.security, 0)
                    .with_stream_id(req.stream_id)
                    .with_target_security(target_sec);
                if let Some(fw) = self.fabric_firewall.as_ref() {
                    fw_mem = fw_mem.with_firewall(fw);
                }
                if let Some(tracker) = self.taint_tracker.clone() {
                    fw_mem = fw_mem.with_taint(tracker);
                }
                match payload {
                    DmaPayload::Read(b) => {
                        io.dma_read(req.stream_id, req.iova, req.security, &mut fw_mem, b)
                    }
                    DmaPayload::Write(d) => {
                        fw_mem.enable_staging();
                        match io.dma_write(req.stream_id, req.iova, req.security, &mut fw_mem, d) {
                            Ok(()) => fw_mem.commit().map_err(|reason| {
                                crate::iommu_extra::IommuDmaError {
                                    stream_id: req.stream_id,
                                    iova: req.iova,
                                    reason,
                                }
                            }),
                            Err(e) => Err(e),
                        }
                    }
                }
            };
        res.map_err(|e| map_dma_fault(&req, e.stream_id, e.iova, e.reason))?;
        if is_write {
            let _smc = chip.sync_shared_ram_smc().map_err(|e| SysExit::HostTrap {
                chip: chip_id,
                reason: e.to_string(),
            })?;
        }
        Ok(())
    }

    /// Register a named coherent [`SharedRamRegion`], rejecting duplicate names.
    pub fn add_shared_ram(
        &mut self,
        name: impl Into<String>,
        region: SharedRamRegion,
    ) -> Result<(), SysError> {
        let name = name.into();
        if self.shared_rams.contains_key(&name) {
            return Err(SysError::InvalidConfig(format!(
                "duplicate shared RAM `{name}`"
            )));
        }
        let _prev = self.shared_rams.insert(name, region);
        Ok(())
    }

    /// Borrow a registered [`SharedRamRegion`] by name.
    #[must_use]
    pub fn shared_ram(&self, name: &str) -> Option<&SharedRamRegion> {
        self.shared_rams.get(name)
    }

    /// Return all registered shared-RAM region names in ascending deterministic order.
    #[must_use]
    pub fn shared_ram_names(&self) -> Vec<String> {
        self.shared_rams.keys().cloned().collect()
    }

    /// Return all recorded per-chip shared-RAM attachment bindings.
    #[must_use]
    pub fn shared_ram_bindings(&self) -> Vec<MachineRamBinding> {
        self.shared_ram_bindings.clone()
    }

    /// Attach registered shared RAM `name` into `chip_id` at `base`, checking peripheral overlaps.
    pub fn attach_shared_ram_to_chip(
        &mut self,
        name: &str,
        chip_id: ChipId,
        base: u64,
    ) -> Result<(), SysError> {
        let region = self
            .shared_rams
            .get(name)
            .cloned()
            .ok_or_else(|| SysError::InvalidConfig(format!("unknown shared RAM `{name}`")))?;
        let chip = self
            .chips
            .get_mut(&chip_id)
            .ok_or(SysError::UnknownChip(chip_id))?;
        chip.attach_shared_ram(base, region)?;
        if let Some(ref fw) = self.fabric_firewall {
            let ranges = fw.cpu_protected_ranges();
            let _armed = chip.set_firewall_carveouts(&ranges)?;
        }
        let binding = MachineRamBinding {
            name: name.to_string(),
            chip: chip_id,
            base,
        };
        if !self.shared_ram_bindings.contains(&binding) {
            self.shared_ram_bindings.push(binding);
            self.shared_ram_bindings.sort();
        }
        Ok(())
    }

    /// Attach registered shared RAM `name` into every chip of `cluster` at `base`, rolling back
    /// partial attachments on error.
    pub fn attach_shared_ram_to_cluster(
        &mut self,
        name: &str,
        cluster: &str,
        base: u64,
    ) -> Result<(), SysError> {
        if !self.shared_rams.contains_key(name) {
            return Err(SysError::InvalidConfig(format!(
                "unknown shared RAM `{name}`"
            )));
        }
        let chip_ids: Vec<ChipId> = self.cluster_targets(cluster)?.chips.into_iter().collect();
        let mut attached = Vec::new();
        for id in chip_ids {
            if let Err(err) = self.attach_shared_ram_to_chip(name, id, base) {
                for prev_id in attached.into_iter().rev() {
                    if let Some(chip) = self.chips.get_mut(&prev_id) {
                        let _detached = chip.detach_shared_ram(base);
                    }
                    self.shared_ram_bindings
                        .retain(|b| !(b.name == name && b.chip == prev_id && b.base == base));
                }
                return Err(err);
            }
            attached.push(id);
        }
        if let Some(cl) = self.clusters.get_mut(cluster) {
            let binding = SharedRamBinding {
                name: name.to_string(),
                base,
            };
            if !cl.shared_ram.contains(&binding) {
                cl.shared_ram.push(binding);
                cl.shared_ram.sort();
            }
        }
        Ok(())
    }

    /// Register a [`ChipCluster`], verifying every member chip exists and applying its clock.
    pub fn add_cluster(&mut self, cluster: ChipCluster) -> Result<(), SysError> {
        if self.clusters.contains_key(&cluster.name) {
            return Err(SysError::InvalidConfig(format!(
                "duplicate cluster `{}`",
                cluster.name
            )));
        }
        for &id in &cluster.chips {
            if !self.chips.contains_key(&id) {
                return Err(SysError::UnknownChip(id));
            }
        }
        if let Some(ref domain) = cluster.clock_domain {
            for &id in &cluster.chips {
                if let Some(chip) = self.chips.get_mut(&id) {
                    chip.set_clock_hz(domain.hz);
                }
            }
        }
        let _prev = self.clusters.insert(cluster.name.clone(), cluster);
        Ok(())
    }

    /// Borrow a registered [`ChipCluster`] by name.
    #[must_use]
    pub fn cluster(&self, name: &str) -> Option<&ChipCluster> {
        self.clusters.get(name)
    }

    /// Borrow all registered [`ChipCluster`]s keyed by name.
    #[must_use]
    pub const fn clusters(&self) -> &BTreeMap<String, ChipCluster> {
        &self.clusters
    }

    /// Pause execution of `id` during subsequent [`Machine::run_quanta`] calls.
    pub fn pause_chip(&mut self, id: ChipId) -> Result<(), SysError> {
        if !self.chips.contains_key(&id) {
            return Err(SysError::UnknownChip(id));
        }
        let _inserted = self.paused_chips.insert(id);
        Ok(())
    }

    /// Resume execution of `id` during subsequent [`Machine::run_quanta`] calls.
    pub fn resume_chip(&mut self, id: ChipId) -> Result<(), SysError> {
        if !self.chips.contains_key(&id) {
            return Err(SysError::UnknownChip(id));
        }
        let _removed = self.paused_chips.remove(&id);
        Ok(())
    }

    /// Return the current [`CoreRunState`] of `id`, or `None` if `id` is not registered.
    #[must_use]
    pub fn chip_run_state(&self, id: ChipId) -> Option<CoreRunState> {
        let chip = self.chips.get(&id)?;
        if chip.is_halted() {
            Some(CoreRunState::Halted)
        } else if self.paused || self.paused_chips.contains(&id) {
            Some(CoreRunState::Paused)
        } else {
            Some(CoreRunState::Running)
        }
    }

    /// Pause every member chip of `name`.
    pub fn pause_cluster(&mut self, name: &str) -> Result<(), SysError> {
        for id in self.cluster_targets(name)?.chips {
            self.pause_chip(id)?;
        }
        Ok(())
    }

    /// Resume every member chip of `name`.
    pub fn resume_cluster(&mut self, name: &str) -> Result<(), SysError> {
        for id in self.cluster_targets(name)?.chips {
            self.resume_chip(id)?;
        }
        Ok(())
    }

    /// Step only `id` by up to `insns` instructions — even when `id` or the machine is paused —
    /// without advancing any peer chip or virtual time.
    pub fn step_chip_isolated(&mut self, id: ChipId, insns: u64) -> Result<SysExit, SysError> {
        self.ensure_not_poisoned()?;
        let chip = self.chips.get_mut(&id).ok_or(SysError::UnknownChip(id))?;
        let _smc_before = chip.sync_shared_ram_smc()?;
        chip.poll_peripheral_irqs()?;
        let exit = chip.run_instructions(insns)?;
        let _smc_after = chip.sync_shared_ram_smc()?;
        Ok(exit)
    }

    /// Capture a [`ChipSnapshot`] of `id`.
    pub fn snapshot_chip(&mut self, id: ChipId) -> Result<ChipSnapshot, SysError> {
        self.ensure_not_poisoned()?;
        self.chips
            .get_mut(&id)
            .ok_or(SysError::UnknownChip(id))?
            .snapshot()
    }

    /// Restore `id` from `snap` without altering peer chips or virtual time.
    pub fn restore_chip(&mut self, id: ChipId, snap: &ChipSnapshot) -> Result<(), SysError> {
        self.ensure_not_poisoned()?;
        let chip = self.chips.get_mut(&id).ok_or(SysError::UnknownChip(id))?;
        chip.restore(snap)?;
        let _smc = chip.sync_shared_ram_smc()?;
        Ok(())
    }

    /// Capture a [`ClusterSnapshot`] of every member chip, pause bit, and bound shared RAM.
    pub fn snapshot_cluster(&mut self, name: &str) -> Result<ClusterSnapshot, SysError> {
        self.ensure_not_poisoned()?;
        let targets = self.cluster_targets(name)?;
        self.capture_cluster_targets(name, &targets)
    }

    /// Atomically restore a cluster from `snap`, rolling back on any failure.
    pub fn restore_cluster(&mut self, snap: &ClusterSnapshot) -> Result<(), SysError> {
        self.ensure_not_poisoned()?;
        let mut targets = self
            .cluster_targets(&snap.name)
            .map_err(|err| SysError::Snapshot(err.to_string()))?;
        targets.rams.extend(snap.shared_ram.keys().cloned());
        for &id in &targets.chips {
            if !self.chips.contains_key(&id) {
                return Err(SysError::UnknownChip(id));
            }
            if !snap.chips.contains_key(&id) {
                return Err(SysError::Snapshot(format!("missing {id}")));
            }
        }
        for name in &targets.rams {
            if !self.shared_rams.contains_key(name) || !snap.shared_ram.contains_key(name) {
                return Err(SysError::Snapshot(format!("shared RAM `{name}` mismatch")));
            }
        }
        let rollback = self.capture_cluster_targets(&snap.name, &targets)?;
        if let Err(err) = self.apply_cluster_snapshot(&targets, snap) {
            if let Err(re) = self.apply_cluster_snapshot(&targets, &rollback) {
                self.set_poisoned(format!(
                    "cluster `{}` restore/rollback failed: {err}; {re}",
                    snap.name
                ));
            }
            return Err(err);
        }
        Ok(())
    }

    fn cluster_targets(&self, name: &str) -> Result<ClusterTargets, SysError> {
        let cl = self
            .clusters
            .get(name)
            .ok_or_else(|| SysError::InvalidConfig(format!("unknown cluster `{name}`")))?;
        Ok(ClusterTargets {
            chips: cl.chips.iter().copied().collect(),
            rams: cl.shared_ram.iter().map(|b| b.name.clone()).collect(),
        })
    }

    fn capture_cluster_targets(
        &mut self,
        name: &str,
        targets: &ClusterTargets,
    ) -> Result<ClusterSnapshot, SysError> {
        let mut chips = BTreeMap::new();
        let mut paused_chips = BTreeSet::new();
        for &id in &targets.chips {
            let chip = self.chips.get_mut(&id).ok_or(SysError::UnknownChip(id))?;
            let _prev = chips.insert(id, chip.snapshot()?);
            if self.paused_chips.contains(&id) {
                let _ins = paused_chips.insert(id);
            }
        }
        let mut shared_ram = BTreeMap::new();
        for ram in &targets.rams {
            let region = self
                .shared_rams
                .get(ram)
                .ok_or_else(|| SysError::Snapshot(format!("unknown shared RAM `{ram}`")))?;
            let _prev = shared_ram.insert(ram.clone(), region.snapshot());
        }
        Ok(ClusterSnapshot {
            name: name.to_string(),
            chips,
            paused_chips,
            shared_ram,
        })
    }

    fn apply_cluster_snapshot(
        &mut self,
        targets: &ClusterTargets,
        snap: &ClusterSnapshot,
    ) -> Result<(), SysError> {
        for &id in targets.chips.iter().rev() {
            let chip = self.chips.get_mut(&id).ok_or(SysError::UnknownChip(id))?;
            let csnap = &snap.chips[&id];
            chip.restore(csnap)?;
        }
        for ram in &targets.rams {
            self.shared_rams[ram].restore(&snap.shared_ram[ram])?;
        }
        for &id in &targets.chips {
            let _rm = self.paused_chips.remove(&id);
            if snap.paused_chips.contains(&id) {
                let _ins = self.paused_chips.insert(id);
            }
            if let Some(chip) = self.chips.get_mut(&id) {
                let _smc = chip.sync_shared_ram_smc()?;
            }
        }
        if !targets.rams.is_empty() {
            for chip in self.chips.values_mut() {
                let _guarded_wps = chip.sync_guarded_ext_watchpoints()?;
            }
            let _carveouts = self.sync_firewall_ram_carveouts()?;
        }
        Ok(())
    }
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Multi-server / multi-chip deterministic world fabric ([`WorldRuntime`]) and
//! full-world time-travel debugging ([`WorldTtdSession`]).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};

use gndli_emu::{EmuExit, SharedRamRegion};
use serde::{Deserialize, Serialize};

use crate::error::{SysError, SysExit};
use crate::machine::{Machine, RunReport};
use crate::periph::VirtioMmio;
use crate::periph::virtio_net::{NetPortId, VirtioNet, VirtualNetSwitch};
use crate::sys_sanitizers::{DEFAULT_USER_IPC_DEPTH, MAX_USER_IPC_BYTES, UserProcessChipNode};
use crate::time::{ChipId, DEFAULT_QUANTUM_PS, SimTime, VirtualTimeDomain};
use crate::trust::SecurityState;
use crate::world_taint::{TaintBoundaryKind, WorldTaintTracker};

/// Non-blocking host-only TCP/Unix peer bridge for distributed world federation.
#[cfg(not(target_arch = "wasm32"))]
pub mod bridge;
/// Deterministic PRNG, link impairment profiles, static router, and cross-machine link types.
pub mod links;
/// Five-granularity snapshots and BLAKE3-authenticated serialization.
pub mod snapshot;
/// Declarative JSON/TOML [`WorldSpec`] loader and serializer.
pub mod spec;
/// Serializable status introspection types for [`WorldRuntime::status`].
pub mod status;
/// Full-world deterministic time-travel debugging session.
pub mod ttd;

#[cfg(not(target_arch = "wasm32"))]
pub use bridge::{MAX_PEER_FRAME_BYTES, PeerFrame, WorldPeerBridge};
pub use links::{
    NetLinkProfile, NullModemEndpoint, NullModemLink, RouterPort, StaticRoute, VirtualRouter,
    WorldDmaLink, WorldGpioLink, WorldIrqLink, WorldPrng, WorldSharedRamAttachment,
    WorldSharedRamLink,
};
pub use snapshot::{MAX_WORLD_SNAP_BYTES, WORLD_SNAP_MAGIC, WORLD_SNAP_VERSION, WorldSnapshot};
pub use spec::{
    ChipRamAttachSpec, ChipSpec, ClusterSpec, DmaLinkSpec, FirewallRuleSpec, GpioLinkSpec,
    IommuSpec, IpcChannelSpec, IrqLinkSpec, MachineSpec, NetLinkSpec, NullModemSpec, RamRangeSpec,
    RouterSpec, SharedRamSpec, SwitchSpec, UserNodeSpec, WorldSharedRamSpec, WorldSpec,
};
pub use status::{
    ChipStatus, ClusterStatus, DmaLinkStatus, GpioLinkStatus, IpcChannelStatus, IrqLinkStatus,
    MachineStatus, NetLinkStatus, NullModemStatus, RouterStatus, SharedRamStatus, SwitchStatus,
    UserNodeStatus, WorldRunReport, WorldStatus,
};
pub use ttd::WorldTtdSession;

use links::{LinkKey, apply_link_profile};

/// Endpoint identifying a network interface attached to a [`VirtualNetSwitch`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum NetEndpoint {
    /// A [`VirtioMmio`] wrapping [`VirtioNet`] inside a named [`Machine`].
    MachineVirtioNet {
        /// Owning machine name.
        machine: String,
        /// Owning chip identifier inside `machine`.
        chip: ChipId,
        /// MMIO base address of the [`VirtioMmio`] device.
        mmio_base: u64,
    },
    /// A [`UserProcessChipNode`] registered directly in [`WorldRuntime`].
    UserNode {
        /// Node name.
        node: String,
    },
}

/// Binding connecting one [`NetEndpoint`] to a specific [`VirtualNetSwitch`] port.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NetLink {
    /// Switch name.
    pub switch: String,
    /// Port identifier on `switch`.
    pub port: NetPortId,
    /// Attached node endpoint.
    pub endpoint: NetEndpoint,
}

/// Bounded deterministic FIFO message channel connecting two named user nodes or host actors.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldIpcChannel {
    /// Channel name.
    pub name: String,
    /// Source node name (empty when host-injected).
    pub src: String,
    /// Destination node name.
    pub dst: String,
    /// Maximum buffered messages.
    pub max_depth: usize,
    /// Queued in-flight payloads.
    pub queue: VecDeque<Vec<u8>>,
    /// Total messages successfully delivered.
    pub delivered: u64,
    /// Total messages dropped due to overflow or size limit.
    pub dropped: u64,
}

impl WorldIpcChannel {
    /// Create an empty FIFO IPC channel from `src` to `dst`.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        src: impl Into<String>,
        dst: impl Into<String>,
        max_depth: usize,
    ) -> Self {
        Self {
            name: name.into(),
            src: src.into(),
            dst: dst.into(),
            max_depth: max_depth.max(1),
            queue: VecDeque::new(),
            delivered: 0,
            dropped: 0,
        }
    }

    /// Enqueue a payload into the channel.
    pub fn push(&mut self, msg: Vec<u8>) -> bool {
        if msg.len() > MAX_USER_IPC_BYTES || self.queue.len() >= self.max_depth {
            self.dropped = self.dropped.saturating_add(1);
            return false;
        }
        self.queue.push_back(msg);
        true
    }

    /// Pop the oldest payload from the channel.
    pub fn pop(&mut self) -> Option<Vec<u8>> {
        self.queue.pop_front()
    }
}

/// Reason [`WorldRuntime::run_quanta`] stopped.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorldExit {
    /// Every registered machine and user node has halted.
    Halted,
    /// Requested quantum budget elapsed normally.
    QuantumLimit,
    /// The world is stopped via [`WorldRuntime::stop_world`].
    Stopped,
    /// A full-system [`Machine`] stopped with a non-quantum, non-halt [`SysExit`].
    MachineStop {
        /// Machine name.
        node: String,
        /// Underlying exit reason.
        exit: SysExit,
    },
    /// A [`UserProcessChipNode`] stopped with a non-step-limit, non-halt [`EmuExit`].
    UserNodeStop {
        /// User node name.
        node: String,
        /// Underlying emulator exit reason.
        exit: EmuExit,
    },
}

pub(crate) struct WorldSharedRamEntry {
    pub(crate) link: WorldSharedRamLink,
    pub(crate) region: SharedRamRegion,
}

struct StagedTxFrame {
    switch: String,
    port: NetPortId,
    src_security: SecurityState,
    frame: Vec<u8>,
}

struct PendingDelivery {
    port: NetPortId,
    endpoint: NetEndpoint,
    src_security: SecurityState,
    frame: Vec<u8>,
}

/// Orchestrator running `N` named [`Machine`]s and [`UserProcessChipNode`]s over one shared
/// [`VirtualTimeDomain`], deterministic Ethernet switches, and cross-machine interconnects.
pub struct WorldRuntime {
    pub(crate) time: VirtualTimeDomain,
    pub(crate) machines: BTreeMap<String, Machine>,
    pub(crate) user_nodes: BTreeMap<String, UserProcessChipNode>,
    pub(crate) switches: BTreeMap<String, VirtualNetSwitch>,
    pub(crate) net_links: Vec<NetLink>,
    pub(crate) link_profiles: BTreeMap<LinkKey, NetLinkProfile>,
    pub(crate) prng: WorldPrng,
    prng_seed: u64,
    pub(crate) routers: BTreeMap<String, VirtualRouter>,
    pub(crate) null_modems: BTreeMap<String, NullModemLink>,
    pub(crate) dma_links: BTreeMap<String, WorldDmaLink>,
    pub(crate) irq_links: BTreeMap<String, WorldIrqLink>,
    pub(crate) gpio_links: BTreeMap<String, WorldGpioLink>,
    pub(crate) world_shared_ram: BTreeMap<String, WorldSharedRamEntry>,
    pub(crate) ipc_channels: BTreeMap<String, WorldIpcChannel>,
    pub(crate) stopped: bool,
    pub(crate) paused_machines: BTreeSet<String>,
    pub(crate) paused_user_nodes: BTreeSet<String>,
    taint_tracker: Option<Arc<Mutex<WorldTaintTracker>>>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) peer_bridges: Vec<WorldPeerBridge>,
    pub(crate) poisoned: bool,
    pub(crate) poison_reason: Option<String>,
}

impl core::fmt::Debug for WorldRuntime {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WorldRuntime")
            .field("now", &self.time.now())
            .field("stopped", &self.stopped)
            .field("machines", &self.machines.len())
            .field("user_nodes", &self.user_nodes.len())
            .field("switches", &self.switches.len())
            .field("links", &self.net_links.len())
            .field("poisoned", &self.poisoned)
            .finish()
    }
}

impl Default for WorldRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl WorldRuntime {
    /// Create an empty world using [`DEFAULT_QUANTUM_PS`] in `StrictQuantum` mode.
    #[must_use]
    pub fn new() -> Self {
        Self::with_quantum_ps(DEFAULT_QUANTUM_PS)
    }

    /// Create an empty world using `quantum_ps` picoseconds per scheduling quantum.
    #[must_use]
    pub fn with_quantum_ps(quantum_ps: u128) -> Self {
        Self {
            time: VirtualTimeDomain::new(quantum_ps),
            machines: BTreeMap::new(),
            user_nodes: BTreeMap::new(),
            switches: BTreeMap::new(),
            net_links: Vec::new(),
            link_profiles: BTreeMap::new(),
            prng: WorldPrng::new(0),
            prng_seed: 0,
            routers: BTreeMap::new(),
            null_modems: BTreeMap::new(),
            dma_links: BTreeMap::new(),
            irq_links: BTreeMap::new(),
            gpio_links: BTreeMap::new(),
            world_shared_ram: BTreeMap::new(),
            ipc_channels: BTreeMap::new(),
            stopped: false,
            paused_machines: BTreeSet::new(),
            paused_user_nodes: BTreeSet::new(),
            taint_tracker: None,
            #[cfg(not(target_arch = "wasm32"))]
            peer_bridges: Vec::new(),
            poisoned: false,
            poison_reason: None,
        }
    }

    /// Borrow the shared [`VirtualTimeDomain`].
    #[must_use]
    pub const fn time(&self) -> &VirtualTimeDomain {
        &self.time
    }

    /// Mutably borrow the shared [`VirtualTimeDomain`].
    pub fn time_mut(&mut self) -> &mut VirtualTimeDomain {
        &mut self.time
    }

    /// Return `true` if a prior [`Self::restore`] failed and latched the world poisoned.
    #[must_use]
    pub const fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Return the poison diagnostic reason, if poisoned.
    #[must_use]
    pub fn poison_reason(&self) -> Option<&str> {
        self.poisoned.then(|| {
            self.poison_reason
                .as_deref()
                .unwrap_or("partial world restore failure")
        })
    }

    pub(crate) fn ensure_not_poisoned(&self) -> Result<(), SysError> {
        match self.poison_reason() {
            Some(reason) => Err(SysError::Poisoned(reason.to_string())),
            None => Ok(()),
        }
    }

    pub(crate) fn machine_mut_or_err(&mut self, name: &str) -> Result<&mut Machine, SysError> {
        self.machines
            .get_mut(name)
            .ok_or_else(|| SysError::InvalidConfig(format!("unknown machine `{name}`")))
    }

    pub(crate) fn user_node_mut_or_err(
        &mut self,
        name: &str,
    ) -> Result<&mut UserProcessChipNode, SysError> {
        self.user_nodes
            .get_mut(name)
            .ok_or_else(|| SysError::InvalidConfig(format!("unknown user node `{name}`")))
    }

    /// Stop the world so [`Self::run_quanta`] immediately returns [`WorldExit::Stopped`].
    pub fn stop_world(&mut self) {
        self.stopped = true;
    }

    /// Resume the world from the stopped state.
    pub fn start_world(&mut self) {
        self.stopped = false;
    }

    /// Return `true` if the world is currently stopped.
    #[must_use]
    pub const fn is_world_stopped(&self) -> bool {
        self.stopped
    }

    /// Reseed the deterministic [`WorldPrng`] used for link impairment evaluation.
    pub fn set_prng_seed(&mut self, seed: u64) {
        self.prng_seed = seed;
        self.prng = WorldPrng::new(seed);
    }

    /// Pause a named machine so it is skipped during world scheduling.
    pub fn pause_machine(&mut self, name: &str) -> Result<(), SysError> {
        self.machine_mut_or_err(name)?.pause_all();
        let _ins = self.paused_machines.insert(name.to_string());
        Ok(())
    }

    /// Resume a previously paused machine.
    pub fn resume_machine(&mut self, name: &str) -> Result<(), SysError> {
        self.machine_mut_or_err(name)?.resume_all();
        let _rem = self.paused_machines.remove(name);
        Ok(())
    }

    /// Pause a named user-mode node so it is skipped during world scheduling.
    pub fn pause_user_node(&mut self, name: &str) -> Result<(), SysError> {
        let _node = self.user_node_mut_or_err(name)?;
        let _ins = self.paused_user_nodes.insert(name.to_string());
        Ok(())
    }

    /// Resume a previously paused user-mode node.
    pub fn resume_user_node(&mut self, name: &str) -> Result<(), SysError> {
        let _node = self.user_node_mut_or_err(name)?;
        let _rem = self.paused_user_nodes.remove(name);
        Ok(())
    }

    /// Pause a single chip inside `machine`.
    pub fn pause_chip(&mut self, machine: &str, chip: ChipId) -> Result<(), SysError> {
        self.machine_mut_or_err(machine)?.pause_chip(chip)
    }

    /// Resume a single chip inside `machine`.
    pub fn resume_chip(&mut self, machine: &str, chip: ChipId) -> Result<(), SysError> {
        self.machine_mut_or_err(machine)?.resume_chip(chip)
    }

    /// Pause every chip belonging to `cluster` inside `machine`.
    pub fn pause_cluster(&mut self, machine: &str, cluster: &str) -> Result<(), SysError> {
        self.machine_mut_or_err(machine)?.pause_cluster(cluster)
    }

    /// Resume every chip belonging to `cluster` inside `machine`.
    pub fn resume_cluster(&mut self, machine: &str, cluster: &str) -> Result<(), SysError> {
        self.machine_mut_or_err(machine)?.resume_cluster(cluster)
    }

    /// Step only `chip` inside `machine` without advancing peers or world time.
    pub fn step_chip_isolated(
        &mut self,
        machine: &str,
        chip: ChipId,
        insns: u64,
    ) -> Result<SysExit, SysError> {
        self.ensure_not_poisoned()?;
        self.machine_mut_or_err(machine)?
            .step_chip_isolated(chip, insns)
    }

    /// Step only `machine` without advancing peer machines or world time.
    pub fn step_machine_isolated(
        &mut self,
        machine: &str,
        quanta: u64,
    ) -> Result<RunReport, SysError> {
        self.ensure_not_poisoned()?;
        let m = self.machine_mut_or_err(machine)?;
        let was_paused = m.is_paused();
        if was_paused {
            m.resume_all();
        }
        let res = m.run_quanta(quanta);
        if was_paused {
            m.pause_all();
        }
        res
    }

    /// Step only `node` without advancing peer nodes or world time.
    pub fn step_user_node_isolated(&mut self, node: &str, insns: u64) -> Result<EmuExit, SysError> {
        self.ensure_not_poisoned()?;
        Ok(self.user_node_mut_or_err(node)?.run_instructions(insns))
    }

    /// Execute up to `quanta` world quanta even if stopped, preserving `stopped` state.
    pub fn step_world(&mut self, quanta: u64) -> Result<WorldRunReport, SysError> {
        self.step_world_inner(quanta, true)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn step_world_no_poll(&mut self, quanta: u64) -> Result<WorldRunReport, SysError> {
        self.step_world_inner(quanta, false)
    }

    fn step_world_inner(
        &mut self,
        quanta: u64,
        poll_peers: bool,
    ) -> Result<WorldRunReport, SysError> {
        self.ensure_not_poisoned()?;
        let was_stopped = self.stopped;
        self.stopped = false;
        let res = self.run_quanta_inner(quanta, poll_peers);
        self.stopped = was_stopped;
        res.map(|mut rep| {
            if was_stopped {
                rep.state_digest = self.state_digest();
            }
            rep
        })
    }

    /// Advance the world until simulated virtual time reaches or exceeds `target_ps`.
    pub fn run_until_time(&mut self, target_ps: u128) -> Result<WorldRunReport, SysError> {
        self.ensure_not_poisoned()?;
        let now = self.time.now().as_ps();
        if target_ps <= now {
            let exit = if self.stopped {
                WorldExit::Stopped
            } else {
                WorldExit::QuantumLimit
            };
            return Ok(self.build_report(exit, 0));
        }
        let q_ps = self.time.quantum_ps().max(1);
        let quanta = u64::try_from((target_ps - now).div_ceil(q_ps)).unwrap_or(u64::MAX);
        self.run_quanta(quanta)
    }

    /// Register a named full-system [`Machine`], rejecting duplicate names.
    pub fn add_machine(
        &mut self,
        name: impl Into<String>,
        mut machine: Machine,
    ) -> Result<(), SysError> {
        let name = name.into();
        if self.machines.contains_key(&name) || self.user_nodes.contains_key(&name) {
            return Err(SysError::InvalidConfig(format!(
                "duplicate world node `{name}`"
            )));
        }
        if let Some(ref tracker) = self.taint_tracker {
            machine.set_taint_tracker(Some(Arc::clone(tracker)));
        }
        let _prev = self.machines.insert(name, machine);
        Ok(())
    }

    /// Borrow a named [`Machine`].
    #[must_use]
    pub fn machine(&self, name: &str) -> Option<&Machine> {
        self.machines.get(name)
    }

    /// Mutably borrow a named [`Machine`].
    pub fn machine_mut(&mut self, name: &str) -> Option<&mut Machine> {
        self.machines.get_mut(name)
    }

    /// Return all registered [`Machine`] names in deterministic sorted order.
    #[must_use]
    pub fn machine_names(&self) -> Vec<String> {
        self.machines.keys().cloned().collect()
    }

    /// Register a named [`UserProcessChipNode`], rejecting duplicate names.
    pub fn add_user_node(
        &mut self,
        name: impl Into<String>,
        node: UserProcessChipNode,
    ) -> Result<(), SysError> {
        let name = name.into();
        if self.machines.contains_key(&name) || self.user_nodes.contains_key(&name) {
            return Err(SysError::InvalidConfig(format!(
                "duplicate world node `{name}`"
            )));
        }
        let _prev = self.user_nodes.insert(name, node);
        Ok(())
    }

    /// Borrow a named [`UserProcessChipNode`].
    #[must_use]
    pub fn user_node(&self, name: &str) -> Option<&UserProcessChipNode> {
        self.user_nodes.get(name)
    }

    /// Mutably borrow a named [`UserProcessChipNode`].
    pub fn user_node_mut(&mut self, name: &str) -> Option<&mut UserProcessChipNode> {
        self.user_nodes.get_mut(name)
    }

    /// Register a named [`VirtualNetSwitch`], rejecting duplicates.
    pub fn add_switch(&mut self, switch: VirtualNetSwitch) -> Result<(), SysError> {
        let name = switch.name().to_string();
        if self.switches.contains_key(&name) {
            return Err(SysError::InvalidConfig(format!(
                "duplicate switch `{name}`"
            )));
        }
        let _prev = self.switches.insert(name, switch);
        Ok(())
    }

    /// Borrow a named [`VirtualNetSwitch`].
    #[must_use]
    pub fn switch(&self, name: &str) -> Option<&VirtualNetSwitch> {
        self.switches.get(name)
    }

    /// Mutably borrow a named [`VirtualNetSwitch`].
    pub fn switch_mut(&mut self, name: &str) -> Option<&mut VirtualNetSwitch> {
        self.switches.get_mut(name)
    }

    /// Attach or detach a shared [`WorldTaintTracker`], propagating it to all machines.
    pub fn attach_taint_tracker(&mut self, tracker: Option<Arc<Mutex<WorldTaintTracker>>>) {
        self.taint_tracker = tracker.clone();
        for m in self.machines.values_mut() {
            m.set_taint_tracker(tracker.clone());
        }
    }

    /// Borrow the optional shared [`WorldTaintTracker`].
    #[must_use]
    pub const fn taint_tracker(&self) -> Option<&Arc<Mutex<WorldTaintTracker>>> {
        self.taint_tracker.as_ref()
    }

    /// Inject host-to-guest serial RX bytes on `(machine, chip)`.
    pub fn push_uart_rx(
        &mut self,
        machine: &str,
        chip: ChipId,
        bytes: &[u8],
    ) -> Result<usize, SysError> {
        self.ensure_not_poisoned()?;
        self.machine_mut_or_err(machine)?.push_uart_rx(chip, bytes)
    }

    /// Drain newly transmitted serial TX bytes from `(machine, chip)`.
    pub fn drain_uart_tx(&mut self, machine: &str, chip: ChipId) -> Result<Vec<u8>, SysError> {
        self.drain_uart_tx_bounded(machine, chip, usize::MAX)
    }

    /// Drain up to `max_bytes` newly transmitted serial TX bytes from `(machine, chip)`, leaving
    /// any remaining unread bytes buffered.
    pub fn drain_uart_tx_bounded(
        &mut self,
        machine: &str,
        chip: ChipId,
        max_bytes: usize,
    ) -> Result<Vec<u8>, SysError> {
        self.ensure_not_poisoned()?;
        self.machine_mut_or_err(machine)?
            .drain_uart_tx_bounded(chip, max_bytes)
    }

    /// Return the total number of unread serial TX bytes buffered on `(machine, chip)` without
    /// draining them.
    pub fn pending_uart_tx_len(&self, machine: &str, chip: ChipId) -> Result<usize, SysError> {
        self.ensure_not_poisoned()?;
        let m = self
            .machines
            .get(machine)
            .ok_or_else(|| SysError::InvalidConfig(format!("unknown machine `{machine}`")))?;
        m.pending_uart_tx_len(chip)
    }

    /// Register a directed FIFO IPC channel between `src` and `dst`.
    pub fn add_ipc_channel(
        &mut self,
        name: impl Into<String>,
        src: impl Into<String>,
        dst: impl Into<String>,
    ) -> Result<(), SysError> {
        let name = name.into();
        if self.ipc_channels.contains_key(&name) {
            return Err(SysError::InvalidConfig(format!(
                "duplicate IPC channel `{name}`"
            )));
        }
        let ch = WorldIpcChannel::new(name.clone(), src, dst, DEFAULT_USER_IPC_DEPTH);
        let _prev = self.ipc_channels.insert(name, ch);
        Ok(())
    }

    /// Borrow a named [`WorldIpcChannel`].
    #[must_use]
    pub fn ipc_channel(&self, name: &str) -> Option<&WorldIpcChannel> {
        self.ipc_channels.get(name)
    }

    /// Mutably borrow a named [`WorldIpcChannel`].
    pub fn ipc_channel_mut(&mut self, name: &str) -> Option<&mut WorldIpcChannel> {
        self.ipc_channels.get_mut(name)
    }

    /// Propagate a DMA taint transfer through `tracker` while enforcing `WorldGateTaintPolicy`.
    pub fn propagate_dma_taint(
        tracker: &mut WorldTaintTracker,
        spec: crate::world_taint::DmaTransferSpec,
        src: &crate::world_taint::SparseTaintPlane,
        dst: &mut crate::world_taint::SparseTaintPlane,
    ) -> Result<
        Option<crate::world_taint::TaintTransferEvent>,
        crate::world_taint::TaintTransferEvent,
    > {
        tracker.propagate_dma(spec, src, dst)
    }

    /// Drain outbound frames from all linked endpoints into their switches at `now`, applying any
    /// configured [`NetLinkProfile`] deterministically via [`WorldPrng`].
    pub fn collect_tx_frames(&mut self, now: SimTime) {
        let mut staged = Vec::new();
        for link in &self.net_links {
            let (src_security, frames) = match &link.endpoint {
                NetEndpoint::MachineVirtioNet {
                    machine,
                    chip,
                    mmio_base,
                } => {
                    let sec = self
                        .machines
                        .get(machine)
                        .and_then(|m| m.chip(*chip))
                        .map_or(SecurityState::NonSecure, crate::Chip::security);
                    let tx = self
                        .machines
                        .get_mut(machine)
                        .and_then(|m| m.chip_mut(*chip))
                        .and_then(|c| c.bus_mut().device_as_mut::<VirtioMmio>(*mmio_base))
                        .and_then(VirtioMmio::device_as_mut::<VirtioNet>)
                        .map_or_else(Vec::new, VirtioNet::drain_tx_frames);
                    (sec, tx)
                }
                NetEndpoint::UserNode { node } => (
                    SecurityState::NonSecure,
                    self.user_nodes
                        .get_mut(node)
                        .map_or_else(Vec::new, UserProcessChipNode::drain_tx_frames),
                ),
            };
            for frame in frames {
                staged.push(StagedTxFrame {
                    switch: link.switch.clone(),
                    port: link.port,
                    src_security,
                    frame,
                });
            }
        }
        let default_profile = NetLinkProfile::default();
        for item in staged {
            let key = LinkKey {
                switch: item.switch.clone(),
                port: item.port,
            };
            let profile = self
                .link_profiles
                .get(&key)
                .copied()
                .unwrap_or(default_profile);
            let Some(sw) = self.switches.get_mut(&item.switch) else {
                continue;
            };
            let delay = sw.link_delay_ps();
            if profile == default_profile {
                let deliver_at = now.saturating_add(delay);
                let _ok = sw.enqueue_at_with_security(
                    item.port,
                    now,
                    deliver_at,
                    item.src_security,
                    item.frame,
                );
            } else {
                for sf in apply_link_profile(&profile, &mut self.prng, now, delay, item.frame) {
                    let _ok = sw.enqueue_at_with_security(
                        item.port,
                        now,
                        sf.deliver_at,
                        item.src_security,
                        sf.data,
                    );
                }
            }
        }
    }

    fn allow_rx_taint(
        &self,
        channel: u32,
        from: SecurityState,
        to: SecurityState,
        dst: u64,
        len: usize,
    ) -> bool {
        let Some(ref tracker) = self.taint_tracker else {
            return true;
        };
        let mut guard = match tracker.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard
            .record_boundary_event(
                TaintBoundaryKind::CrossNodeIpc { channel },
                from,
                to,
                0,
                dst,
                len as u64,
                1,
            )
            .is_ok()
    }

    /// Deliver due switch frames (including router forwarding) and service target [`VirtioNet`]
    /// RX virtqueues through configured IOMMU and fabric-firewall wrappers.
    pub fn deliver_rx_frames(&mut self, now: SimTime) -> Result<(), SysError> {
        for sw in self.switches.values_mut() {
            let _count = sw.deliver_due(now);
        }
        self.pump_routers(now);
        let mut deliveries = Vec::new();
        for link in &self.net_links {
            if let Some(sw) = self.switches.get_mut(&link.switch) {
                for ef in sw.drain_port_egress_with_security(link.port) {
                    deliveries.push(PendingDelivery {
                        port: link.port,
                        endpoint: link.endpoint.clone(),
                        src_security: ef.src_security,
                        frame: ef.data,
                    });
                }
            }
        }
        for item in deliveries {
            match item.endpoint {
                NetEndpoint::MachineVirtioNet {
                    machine,
                    chip,
                    mmio_base,
                } => {
                    let to = self
                        .machines
                        .get(&machine)
                        .and_then(|m| m.chip(chip))
                        .map_or(SecurityState::NonSecure, crate::Chip::security);
                    if !self.allow_rx_taint(
                        item.port.0,
                        item.src_security,
                        to,
                        mmio_base,
                        item.frame.len(),
                    ) {
                        continue;
                    }
                    if let Some(c) = self
                        .machines
                        .get_mut(&machine)
                        .and_then(|m| m.chip_mut(chip))
                    {
                        if let Some(net) = c
                            .bus_mut()
                            .device_as_mut::<VirtioMmio>(mmio_base)
                            .and_then(VirtioMmio::device_as_mut::<VirtioNet>)
                        {
                            let _ok = net.push_rx_frame(item.frame);
                        }
                        let space = c.default_space();
                        let _n =
                            c.process_virtio_dma(mmio_base, space, |v, p| v.process_queue(0, p))?;
                        c.poll_peripheral_irqs()?;
                    }
                }
                NetEndpoint::UserNode { node } => {
                    if !self.allow_rx_taint(
                        item.port.0,
                        item.src_security,
                        SecurityState::NonSecure,
                        0,
                        item.frame.len(),
                    ) {
                        continue;
                    }
                    if let Some(unode) = self.user_nodes.get_mut(&node) {
                        let _ok = unode.push_rx_frame(item.frame);
                    }
                }
            }
        }
        Ok(())
    }

    fn pump_ipc(&mut self) {
        for ch in self.ipc_channels.values_mut() {
            if !ch.src.is_empty()
                && let Some(src) = self.user_nodes.get_mut(&ch.src)
            {
                for msg in src.drain_ipc() {
                    let _ok = ch.push(msg);
                }
            }
            if let Some(dst) = self.user_nodes.get_mut(&ch.dst) {
                while let Some(msg) = ch.pop() {
                    if dst.push_ipc(msg) {
                        ch.delivered = ch.delivered.saturating_add(1);
                    } else {
                        ch.dropped = ch.dropped.saturating_add(1);
                    }
                }
            }
        }
    }

    fn all_halted(&self) -> bool {
        let has_any = !self.machines.is_empty() || !self.user_nodes.is_empty();
        has_any
            && self.machines.values().all(|m| {
                let ids = m.chip_ids();
                ids.is_empty()
                    || ids
                        .iter()
                        .all(|&id| m.chip(id).is_some_and(crate::Chip::is_halted))
            })
            && self.user_nodes.values().all(UserProcessChipNode::is_halted)
    }

    /// Execute up to `max_quanta` synchronized world quanta in deterministic order.
    pub fn run_quanta(&mut self, max_quanta: u64) -> Result<WorldRunReport, SysError> {
        self.run_quanta_inner(max_quanta, true)
    }

    fn run_quanta_inner(
        &mut self,
        max_quanta: u64,
        poll_peers: bool,
    ) -> Result<WorldRunReport, SysError> {
        #[cfg(target_arch = "wasm32")]
        let _poll = poll_peers;
        self.ensure_not_poisoned()?;
        if self.stopped {
            return Ok(self.build_report(WorldExit::Stopped, 0));
        }
        let mut executed = 0u64;
        let machine_names: Vec<String> = self.machines.keys().cloned().collect();
        let user_names: Vec<String> = self.user_nodes.keys().cloned().collect();
        let q_ps = self.time.quantum_ps();
        while executed < max_quanta {
            #[cfg(not(target_arch = "wasm32"))]
            if poll_peers {
                let _peers = self.poll_peer_bridges()?;
                if self.stopped {
                    return Ok(self.build_report(WorldExit::Stopped, executed));
                }
            }
            let now = self.time.now();
            self.deliver_rx_frames(now)?;
            self.pump_null_modems()?;
            self.pump_gpio()?;
            self.pump_ipc();
            if self.all_halted() {
                return Ok(self.build_report(WorldExit::Halted, executed));
            }
            let mut stop = self.step_machines_one_quantum(&machine_names, q_ps)?;
            if stop.is_none() {
                stop = self.step_users_one_quantum(&user_names, q_ps);
            }
            self.collect_tx_frames(now);
            let _new_now = self.time.advance_quantum();
            executed += 1;
            if let Some(exit) = stop {
                return Ok(self.build_report(exit, executed));
            }
            if self.all_halted() {
                return Ok(self.build_report(WorldExit::Halted, executed));
            }
        }
        Ok(self.build_report(WorldExit::QuantumLimit, executed))
    }

    fn step_machines_one_quantum(
        &mut self,
        names: &[String],
        q_ps: u128,
    ) -> Result<Option<WorldExit>, SysError> {
        for name in names {
            if self.paused_machines.contains(name) {
                continue;
            }
            let Some(m) = self.machines.get_mut(name) else {
                continue;
            };
            if m.is_paused() {
                continue;
            }
            if m.time().quantum_ps() != q_ps {
                m.time_mut().set_quantum_ps(q_ps)?;
            }
            match m.run_quanta(1)?.exit {
                SysExit::QuantumLimit | SysExit::Halted | SysExit::Paused => {}
                exit => {
                    return Ok(Some(WorldExit::MachineStop {
                        node: name.clone(),
                        exit,
                    }));
                }
            }
        }
        Ok(None)
    }

    fn step_users_one_quantum(&mut self, names: &[String], q_ps: u128) -> Option<WorldExit> {
        for name in names {
            if self.paused_user_nodes.contains(name) {
                continue;
            }
            let Some(u) = self.user_nodes.get_mut(name) else {
                continue;
            };
            let budget = VirtualTimeDomain::ps_to_cycles(q_ps, u.clock_hz()).max(1);
            match u.run_instructions(budget) {
                EmuExit::StepLimit | EmuExit::Halted | EmuExit::SyscallExit(_) => {}
                exit => {
                    return Some(WorldExit::UserNodeStop {
                        node: name.clone(),
                        exit,
                    });
                }
            }
        }
        None
    }

    /// Reset the shared clock, all machines, switches, link counters, pause flags, and IPC
    /// channels, clearing poison state.
    pub fn reset(&mut self) -> Result<(), SysError> {
        let mut fresh = VirtualTimeDomain::new(self.time.quantum_ps());
        fresh.set_mode(self.time.mode());
        self.time = fresh;
        for m in self.machines.values_mut() {
            m.reset()?;
        }
        for u in self.user_nodes.values_mut() {
            u.reset();
        }
        for sw in self.switches.values_mut() {
            sw.reset();
        }
        for ch in self.ipc_channels.values_mut() {
            ch.queue.clear();
            ch.delivered = 0;
            ch.dropped = 0;
        }
        for r in self.routers.values_mut() {
            r.forwarded = 0;
        }
        for nm in self.null_modems.values_mut() {
            nm.bytes_a_to_b = 0;
            nm.bytes_b_to_a = 0;
        }
        for d in self.dma_links.values_mut() {
            d.transfers = 0;
            d.bytes_transferred = 0;
        }
        for i in self.irq_links.values_mut() {
            i.delivered = 0;
        }
        for g in self.gpio_links.values_mut() {
            g.last_level = None;
        }
        self.prng = WorldPrng::new(self.prng_seed);
        self.stopped = false;
        self.paused_machines.clear();
        self.paused_user_nodes.clear();
        self.poisoned = false;
        self.poison_reason = None;
        Ok(())
    }
}

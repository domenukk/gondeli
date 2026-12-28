// SPDX-License-Identifier: MIT OR Apache-2.0
//! Structured, serializable introspection snapshot types for [`WorldRuntime::status`].

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::machine_cluster::{ClusterKind, CoreRunState};
use crate::periph::virtio_net::{NetPortId, VirtualNetSwitch};
use crate::time::{ChipId, SimTime};

use super::links::{LinkKey, NetLinkProfile, NullModemEndpoint};
use super::{NetEndpoint, WorldExit, WorldRuntime};

/// Structured execution summary returned by [`WorldRuntime::run_quanta`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldRunReport {
    /// Stop reason.
    pub exit: WorldExit,
    /// Simulated virtual time at exit.
    pub sim_time: SimTime,
    /// Number of completed world scheduling quanta.
    pub quanta_executed: u64,
    /// Per-machine retired instructions `(node -> chip -> icount)`.
    pub machine_insns: BTreeMap<String, BTreeMap<ChipId, u64>>,
    /// Per-user-node retired instructions.
    pub user_node_insns: BTreeMap<String, u64>,
    /// Total frames forwarded across all switches at exit.
    pub switch_forwarded: u64,
    /// Canonical 256-bit BLAKE3 digest of full world state.
    pub state_digest: [u8; 32],
}

/// Complete serializable snapshot of a [`WorldRuntime`]'s topology and execution state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldStatus {
    /// Whether the world is stopped.
    pub stopped: bool,
    /// Current simulated virtual time in picoseconds.
    pub now_ps: u128,
    /// Configured scheduling quantum duration in picoseconds.
    pub quantum_ps: u128,
    /// Registered full-system machines in sorted name order.
    pub machines: Vec<MachineStatus>,
    /// Registered user-mode process nodes in sorted name order.
    pub user_nodes: Vec<UserNodeStatus>,
    /// Cross-machine coherent shared-RAM regions.
    pub world_shared_ram: Vec<SharedRamStatus>,
    /// Virtual Ethernet switches.
    pub switches: Vec<SwitchStatus>,
    /// Attached network endpoint links with effective profiles.
    pub net_links: Vec<NetLinkStatus>,
    /// Static L2/L3 virtual routers.
    pub routers: Vec<RouterStatus>,
    /// Bidirectional serial null-modem links.
    pub null_modems: Vec<NullModemStatus>,
    /// Directed cross-machine DMA links.
    pub dma_links: Vec<DmaLinkStatus>,
    /// Directed cross-machine IRQ links.
    pub irq_links: Vec<IrqLinkStatus>,
    /// Directed cross-machine GPIO links.
    pub gpio_links: Vec<GpioLinkStatus>,
    /// Named bounded FIFO IPC channels.
    pub ipc_channels: Vec<IpcChannelStatus>,
    /// Lowercase 64-character hex encoding of [`WorldRuntime::state_digest`].
    pub digest_hex: String,
}

/// Status summary for a single [`crate::Machine`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MachineStatus {
    /// Unique machine name.
    pub name: String,
    /// `true` if paused.
    pub paused: bool,
    /// Registered chip clusters.
    pub clusters: Vec<ClusterStatus>,
    /// Registered chips.
    pub chips: Vec<ChipStatus>,
    /// Machine-local shared-RAM regions.
    pub shared_ram: Vec<SharedRamStatus>,
    /// Registered IOMMU/SMMU names.
    pub iommus: Vec<String>,
}

/// Status summary for a [`crate::ChipCluster`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterStatus {
    /// Cluster name.
    pub name: String,
    /// Cluster kind.
    pub kind: ClusterKind,
    /// Member chip identifiers.
    pub chips: Vec<ChipId>,
    /// Optional clock-domain frequency in Hz.
    pub clock_hz: Option<u64>,
    /// Shared-RAM names bound to this cluster.
    pub shared_ram: Vec<String>,
}

/// Status summary for a single [`crate::Chip`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChipStatus {
    /// Chip identifier.
    pub id: ChipId,
    /// Chip name.
    pub name: String,
    /// Architecture name.
    pub arch: String,
    /// Current program counter offset.
    pub pc: u64,
    /// Total retired instructions.
    pub icount: u64,
    /// Effective core execution state.
    pub state: CoreRunState,
}

/// Status summary for a single [`crate::UserProcessChipNode`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserNodeStatus {
    /// Node name.
    pub name: String,
    /// Node [`ChipId`].
    pub id: ChipId,
    /// Architecture name.
    pub arch: String,
    /// Current program counter offset.
    pub pc: u64,
    /// Total retired instructions.
    pub icount: u64,
    /// `true` if individually paused.
    pub paused: bool,
    /// `true` if halted or exited.
    pub halted: bool,
    /// Exit code on syscall exit, if any.
    pub exit_code: Option<i32>,
}

/// Status summary for a [`gndli_emu::SharedRamRegion`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SharedRamStatus {
    /// Region name.
    pub name: String,
    /// Declared size in bytes.
    pub size: u64,
    /// Materialized 4 KiB sparse page count.
    pub materialized_pages: usize,
}

/// Status summary for a [`VirtualNetSwitch`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwitchStatus {
    /// Switch name.
    pub name: String,
    /// Registered port identifiers.
    pub ports: Vec<NetPortId>,
    /// Frames currently in flight.
    pub inflight: usize,
    /// Total frames forwarded.
    pub forwarded: u64,
    /// Total frames dropped.
    pub dropped: u64,
}

/// Status summary for one connected [`NetEndpoint`] on a switch port.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NetLinkStatus {
    /// Switch name.
    pub switch: String,
    /// Port identifier.
    pub port: NetPortId,
    /// Attached endpoint.
    pub endpoint: NetEndpoint,
    /// Effective link profile.
    pub profile: NetLinkProfile,
}

/// Status summary for a [`super::VirtualRouter`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouterStatus {
    /// Router name.
    pub name: String,
    /// Port count.
    pub ports: usize,
    /// Route count.
    pub routes: usize,
    /// Total frames forwarded.
    pub forwarded: u64,
}

/// Status summary for a [`super::NullModemLink`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NullModemStatus {
    /// Link name.
    pub name: String,
    /// First endpoint.
    pub a: NullModemEndpoint,
    /// Second endpoint.
    pub b: NullModemEndpoint,
    /// Bytes transferred `a -> b`.
    pub bytes_a_to_b: u64,
    /// Bytes transferred `b -> a`.
    pub bytes_b_to_a: u64,
}

/// Status summary for a [`super::WorldDmaLink`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DmaLinkStatus {
    /// Link name.
    pub name: String,
    /// Source machine name.
    pub src_machine: String,
    /// Source chip identifier.
    pub src_chip: ChipId,
    /// Destination machine name.
    pub dst_machine: String,
    /// Destination chip identifier.
    pub dst_chip: ChipId,
    /// Target IOMMU/SMMU name.
    pub dst_iommu: String,
    /// Stream identifier.
    pub stream_id: u32,
    /// Completed DMA count.
    pub transfers: u64,
    /// Total bytes transferred.
    pub bytes_transferred: u64,
}

/// Status summary for a [`super::WorldIrqLink`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IrqLinkStatus {
    /// Link name.
    pub name: String,
    /// Source machine name.
    pub src_machine: String,
    /// Source chip identifier.
    pub src_chip: ChipId,
    /// Source IRQ line.
    pub src_irq: u32,
    /// Destination machine name.
    pub dst_machine: String,
    /// Destination chip identifier.
    pub dst_chip: ChipId,
    /// Destination IRQ line.
    pub dst_irq: u32,
    /// Delivered interrupt count.
    pub delivered: u64,
}

/// Status summary for a [`super::WorldGpioLink`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpioLinkStatus {
    /// Link name.
    pub name: String,
    /// Source machine name.
    pub src_machine: String,
    /// Source chip identifier.
    pub src_chip: ChipId,
    /// Source pin index.
    pub src_pin: u32,
    /// Destination machine name.
    pub dst_machine: String,
    /// Destination chip identifier.
    pub dst_chip: ChipId,
    /// Destination pin index.
    pub dst_pin: u32,
    /// Last propagated level.
    pub last_level: Option<bool>,
}

/// Status summary for a [`super::WorldIpcChannel`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IpcChannelStatus {
    /// Channel name.
    pub name: String,
    /// Source node name.
    pub src: String,
    /// Destination node name.
    pub dst: String,
    /// Current queued depth.
    pub depth: usize,
    /// Maximum queue depth.
    pub max_depth: usize,
    /// Delivered message count.
    pub delivered: u64,
    /// Dropped message count.
    pub dropped: u64,
}

fn digest_hex(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in digest {
        out.push(char::from(HEX[usize::from(b >> 4)]));
        out.push(char::from(HEX[usize::from(b & 0x0f)]));
    }
    out
}

impl WorldRuntime {
    pub(crate) fn build_report(&self, exit: WorldExit, quanta_executed: u64) -> WorldRunReport {
        let mut machine_insns = BTreeMap::new();
        for (name, m) in &self.machines {
            let mut per_chip = BTreeMap::new();
            for id in m.chip_ids() {
                if let Some(c) = m.chip(id) {
                    let _prev = per_chip.insert(id, c.emu().icount());
                }
            }
            let _prev = machine_insns.insert(name.clone(), per_chip);
        }
        let user_node_insns = self
            .user_nodes
            .iter()
            .map(|(k, u)| (k.clone(), u.emu().icount()))
            .collect();
        let switch_forwarded = self
            .switches
            .values()
            .map(VirtualNetSwitch::forwarded_frames)
            .sum();
        WorldRunReport {
            exit,
            sim_time: self.time.now(),
            quanta_executed,
            machine_insns,
            user_node_insns,
            switch_forwarded,
            state_digest: self.state_digest(),
        }
    }

    /// Build a deterministic, serializable [`WorldStatus`] snapshot of this world.
    #[must_use]
    pub fn status(&self) -> WorldStatus {
        let machines = self
            .machines
            .iter()
            .map(|(name, m)| self.machine_status(name, m))
            .collect();
        let user_nodes = self
            .user_nodes
            .iter()
            .map(|(n, u)| UserNodeStatus {
                name: n.clone(),
                id: u.id(),
                arch: u.emu().isa_info().arch.to_string(),
                pc: u.emu().pc().offset,
                icount: u.emu().icount(),
                paused: self.paused_user_nodes.contains(n),
                halted: u.is_halted(),
                exit_code: u.exit_code(),
            })
            .collect();
        let world_shared_ram = self
            .world_shared_ram
            .iter()
            .map(|(n, e)| SharedRamStatus {
                name: n.clone(),
                size: e.region.size(),
                materialized_pages: e.region.materialized_page_count(),
            })
            .collect();
        let switches = self
            .switches
            .values()
            .map(|s| SwitchStatus {
                name: s.name().to_string(),
                ports: s.port_ids(),
                inflight: s.inflight_len(),
                forwarded: s.forwarded_frames(),
                dropped: s.dropped_frames(),
            })
            .collect();
        let net_links = self
            .net_links
            .iter()
            .map(|l| {
                let key = LinkKey {
                    switch: l.switch.clone(),
                    port: l.port,
                };
                NetLinkStatus {
                    switch: l.switch.clone(),
                    port: l.port,
                    endpoint: l.endpoint.clone(),
                    profile: self.link_profiles.get(&key).copied().unwrap_or_default(),
                }
            })
            .collect();
        let routers = self
            .routers
            .values()
            .map(|r| RouterStatus {
                name: r.name.clone(),
                ports: r.ports.len(),
                routes: r.routes.len(),
                forwarded: r.forwarded,
            })
            .collect();
        let null_modems = self
            .null_modems
            .values()
            .map(|n| NullModemStatus {
                name: n.name.clone(),
                a: n.a.clone(),
                b: n.b.clone(),
                bytes_a_to_b: n.bytes_a_to_b,
                bytes_b_to_a: n.bytes_b_to_a,
            })
            .collect();
        let dma_links = self
            .dma_links
            .values()
            .map(|d| DmaLinkStatus {
                name: d.name.clone(),
                src_machine: d.src_machine.clone(),
                src_chip: d.src_chip,
                dst_machine: d.dst_machine.clone(),
                dst_chip: d.dst_chip,
                dst_iommu: d.dst_iommu.clone(),
                stream_id: d.stream_id,
                transfers: d.transfers,
                bytes_transferred: d.bytes_transferred,
            })
            .collect();
        let irq_links = self
            .irq_links
            .values()
            .map(|i| IrqLinkStatus {
                name: i.name.clone(),
                src_machine: i.src_machine.clone(),
                src_chip: i.src_chip,
                src_irq: i.src_irq,
                dst_machine: i.dst_machine.clone(),
                dst_chip: i.dst_chip,
                dst_irq: i.dst_irq,
                delivered: i.delivered,
            })
            .collect();
        let gpio_links = self
            .gpio_links
            .values()
            .map(|g| GpioLinkStatus {
                name: g.name.clone(),
                src_machine: g.src_machine.clone(),
                src_chip: g.src_chip,
                src_pin: g.src_pin,
                dst_machine: g.dst_machine.clone(),
                dst_chip: g.dst_chip,
                dst_pin: g.dst_pin,
                last_level: g.last_level,
            })
            .collect();
        let ipc_channels = self
            .ipc_channels
            .values()
            .map(|c| IpcChannelStatus {
                name: c.name.clone(),
                src: c.src.clone(),
                dst: c.dst.clone(),
                depth: c.queue.len(),
                max_depth: c.max_depth,
                delivered: c.delivered,
                dropped: c.dropped,
            })
            .collect();
        WorldStatus {
            stopped: self.stopped,
            now_ps: self.time.now().as_ps(),
            quantum_ps: self.time.quantum_ps(),
            machines,
            user_nodes,
            world_shared_ram,
            switches,
            net_links,
            routers,
            null_modems,
            dma_links,
            irq_links,
            gpio_links,
            ipc_channels,
            digest_hex: digest_hex(&self.state_digest()),
        }
    }

    fn machine_status(&self, name: &str, m: &crate::Machine) -> MachineStatus {
        let paused = m.is_paused() || self.paused_machines.contains(name);
        let clusters = m
            .clusters()
            .values()
            .map(|cl| ClusterStatus {
                name: cl.name.clone(),
                kind: cl.kind,
                chips: cl.chips.clone(),
                clock_hz: cl.clock_domain.as_ref().map(|d| d.hz),
                shared_ram: cl.shared_ram.iter().map(|b| b.name.clone()).collect(),
            })
            .collect();
        let chips = m
            .chip_ids()
            .into_iter()
            .filter_map(|id| {
                let c = m.chip(id)?;
                let state = if paused && !c.is_halted() {
                    CoreRunState::Paused
                } else {
                    m.chip_run_state(id).unwrap_or(CoreRunState::Running)
                };
                Some(ChipStatus {
                    id,
                    name: c.name().to_string(),
                    arch: c.emu().isa_info().arch.to_string(),
                    pc: c.emu().pc().offset,
                    icount: c.emu().icount(),
                    state,
                })
            })
            .collect();
        let shared_ram = m
            .shared_ram_names()
            .into_iter()
            .filter_map(|rn| {
                let r = m.shared_ram(&rn)?;
                Some(SharedRamStatus {
                    name: rn,
                    size: r.size(),
                    materialized_pages: r.materialized_page_count(),
                })
            })
            .collect();
        let mut iommus: BTreeSet<String> = m.iommu_names().into_iter().collect();
        for (sn, _) in m.smmus_iter() {
            let _ins = iommus.insert(sn.clone());
        }
        MachineStatus {
            name: name.to_string(),
            paused,
            clusters,
            chips,
            shared_ram,
            iommus: iommus.into_iter().collect(),
        }
    }
}

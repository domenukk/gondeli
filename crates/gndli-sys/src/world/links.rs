// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic world PRNG, link impairment profiles, static L2/L3 routing, and cross-machine
//! interconnect descriptors and [`WorldRuntime`] helpers.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use gndli_emu::SharedRamRegion;
use serde::{Deserialize, Serialize};

use crate::bus::BusError;
use crate::error::SysError;
use crate::periph::VirtioMmio;
use crate::periph::gpio::GpioController;
use crate::periph::virtio_net::{ETH_BROADCAST_MAC, NetPortId, VirtioNet};
use crate::time::{ChipId, SimTime};
use crate::trust::SecurityState;

use super::snapshot::MAX_WORLD_SNAP_BYTES;
use super::{NetEndpoint, NetLink, WorldRuntime, WorldSharedRamEntry};

const ETHERTYPE_IPV4: u16 = 0x0800;
const ETH_HDR_LEN: usize = 14;
const MIN_IPV4_FRAME_LEN: usize = ETH_HDR_LEN + 20;
const BPS_SCALE: u16 = 10_000;

/// Deterministic SplitMix64 pseudorandom number generator for reproducible link impairments.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldPrng {
    state: u64,
}

impl WorldPrng {
    /// Create a new [`WorldPrng`] seeded with `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Return the internal SplitMix64 state word.
    #[must_use]
    pub const fn state(self) -> u64 {
        self.state
    }

    /// Advance the generator and return the next 64-bit pseudorandom value.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Return a deterministic value in `0..10_000` basis points.
    pub fn next_bps(&mut self) -> u16 {
        (self.next_u64() % u64::from(BPS_SCALE)) as u16
    }

    /// Return a deterministic value in `0..bound` (or `0` when `bound <= 1`).
    pub fn next_range(&mut self, bound: u128) -> u128 {
        if bound <= 1 {
            return 0;
        }
        let hi = u128::from(self.next_u64());
        let lo = u128::from(self.next_u64());
        ((hi << 64) | lo) % bound
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub(crate) struct LinkKey {
    pub(crate) switch: String,
    pub(crate) port: NetPortId,
}

/// Deterministic network impairment and VLAN profile applied to a switch port link.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NetLinkProfile {
    /// Base propagation latency in picoseconds (`0` falls back to the switch's default delay).
    #[serde(default)]
    pub latency_ps: u128,
    /// Maximum additional deterministic jitter in picoseconds added uniformly to latency.
    #[serde(default)]
    pub jitter_ps: u128,
    /// Packet drop probability in basis points (`0..=10_000`).
    #[serde(default)]
    pub drop_bps: u16,
    /// Single-byte bit-flip corruption probability in basis points (`0..=10_000`).
    #[serde(default)]
    pub corrupt_bps: u16,
    /// Packet duplication probability in basis points (`0..=10_000`).
    #[serde(default)]
    pub duplicate_bps: u16,
    /// When `true`, all frames on this link are dropped (hard link partition).
    #[serde(default)]
    pub partitioned: bool,
    /// Optional VLAN identifier isolating L2 forwarding to matching ports.
    #[serde(default)]
    pub vlan_id: Option<u16>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ScheduledFrame {
    pub(crate) deliver_at: SimTime,
    pub(crate) data: Vec<u8>,
}

/// Apply `profile` deterministically to `frame` at `now`, returning `0`, `1`, or `2` copies.
pub(crate) fn apply_link_profile(
    profile: &NetLinkProfile,
    prng: &mut WorldPrng,
    now: SimTime,
    default_delay_ps: u128,
    mut frame: Vec<u8>,
) -> Vec<ScheduledFrame> {
    if profile.partitioned || triggers_bps(profile.drop_bps, prng) {
        return Vec::new();
    }
    if !frame.is_empty() && triggers_bps(profile.corrupt_bps, prng) {
        let idx = (prng.next_u64() as usize) % frame.len();
        frame[idx] ^= 1u8 << (prng.next_u64() & 7);
    }
    let base = if profile.latency_ps > 0 {
        profile.latency_ps
    } else {
        default_delay_ps
    };
    let deliver_at = sample_time(now, base, profile.jitter_ps, prng);
    if triggers_bps(profile.duplicate_bps, prng) {
        let dup_at = sample_time(now, base, profile.jitter_ps, prng);
        vec![
            ScheduledFrame {
                deliver_at,
                data: frame.clone(),
            },
            ScheduledFrame {
                deliver_at: dup_at,
                data: frame,
            },
        ]
    } else {
        vec![ScheduledFrame {
            deliver_at,
            data: frame,
        }]
    }
}

fn triggers_bps(bps: u16, prng: &mut WorldPrng) -> bool {
    bps >= BPS_SCALE || (bps > 0 && prng.next_bps() < bps)
}

fn sample_time(now: SimTime, base: u128, jitter_ps: u128, prng: &mut WorldPrng) -> SimTime {
    let jitter = if jitter_ps > 0 {
        prng.next_range(jitter_ps.saturating_add(1))
    } else {
        0
    };
    now.saturating_add(base.saturating_add(jitter))
}

/// Single switch-facing interface on a [`VirtualRouter`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouterPort {
    /// Switch name attached to this interface.
    pub switch: String,
    /// Port identifier allocated on `switch`.
    pub port: NetPortId,
    /// Interface MAC address written as the source MAC on egress.
    pub mac: [u8; 6],
    /// Optional VLAN tag assigned to this router port.
    #[serde(default)]
    pub vlan_id: Option<u16>,
}

/// Static L2 (MAC) or L3 (IPv4 CIDR) forwarding entry for a [`VirtualRouter`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StaticRoute {
    /// Destination MAC for L2 matching (ignored when `dst_ip_prefix` is `Some`).
    #[serde(default)]
    pub dst_mac: [u8; 6],
    /// Optional IPv4 prefix for L3 longest-prefix matching (`EtherType 0x0800`).
    #[serde(default)]
    pub dst_ip_prefix: Option<[u8; 4]>,
    /// Prefix length in bits (`0..=32`) when `dst_ip_prefix` is `Some`.
    #[serde(default)]
    pub prefix_len: u8,
    /// Destination switch name to forward matching frames onto.
    pub egress_switch: String,
    /// Next-hop destination MAC written on egress (zeros preserve original).
    #[serde(default)]
    pub next_hop_mac: [u8; 6],
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RoutedFrame {
    egress_switch: String,
    egress_port: NetPortId,
    src_security: SecurityState,
    data: Vec<u8>,
}

/// Deterministic static L2/L3 router bridging multiple [`crate::VirtualNetSwitch`] fabrics.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtualRouter {
    /// Unique router name inside [`WorldRuntime`].
    pub name: String,
    /// Switch-attached router interfaces.
    #[serde(default)]
    pub ports: Vec<RouterPort>,
    /// Static L2 and L3 forwarding entries.
    #[serde(default)]
    pub routes: Vec<StaticRoute>,
    /// Total frames forwarded by this router.
    #[serde(default)]
    pub forwarded: u64,
}

impl VirtualRouter {
    fn route_frame(
        &mut self,
        ingress_switch: &str,
        ingress_port: NetPortId,
        frame: &[u8],
    ) -> Option<RoutedFrame> {
        if frame.len() < ETH_HDR_LEN {
            return None;
        }
        let ingress = self
            .ports
            .iter()
            .find(|p| p.switch == ingress_switch && p.port == ingress_port)?;
        let mut dst_mac = [0u8; 6];
        dst_mac.copy_from_slice(&frame[0..6]);
        let l2 = self.routes.iter().find(|r| {
            r.dst_ip_prefix.is_none()
                && r.dst_mac != [0; 6]
                && r.dst_mac == dst_mac
                && self
                    .egress_port(&r.egress_switch, ingress_switch, ingress_port)
                    .is_some()
        });
        let route = if let Some(r) = l2 {
            r
        } else {
            let etype = u16::from_be_bytes([frame[12], frame[13]]);
            let for_us =
                ingress.mac == [0; 6] || dst_mac == ingress.mac || dst_mac == ETH_BROADCAST_MAC;
            if etype != ETHERTYPE_IPV4 || frame.len() < MIN_IPV4_FRAME_LEN || !for_us {
                return None;
            }
            let dst_ip = u32::from_be_bytes([frame[30], frame[31], frame[32], frame[33]]);
            let mut best: Option<&StaticRoute> = None;
            for r in &self.routes {
                let Some(prefix) = r.dst_ip_prefix else {
                    continue;
                };
                if r.prefix_len > 32
                    || (dst_ip & ipv4_mask(r.prefix_len))
                        != (u32::from_be_bytes(prefix) & ipv4_mask(r.prefix_len))
                    || self
                        .egress_port(&r.egress_switch, ingress_switch, ingress_port)
                        .is_none()
                {
                    continue;
                }
                if best.is_none_or(|cur| r.prefix_len > cur.prefix_len) {
                    best = Some(r);
                }
            }
            best?
        };
        let egress = self.egress_port(&route.egress_switch, ingress_switch, ingress_port)?;
        let mut data = frame.to_vec();
        if route.next_hop_mac != [0; 6] {
            data[0..6].copy_from_slice(&route.next_hop_mac);
        }
        if egress.mac != [0; 6] {
            data[6..12].copy_from_slice(&egress.mac);
        }
        let res = RoutedFrame {
            egress_switch: egress.switch.clone(),
            egress_port: egress.port,
            src_security: SecurityState::NonSecure,
            data,
        };
        self.forwarded = self.forwarded.saturating_add(1);
        Some(res)
    }

    fn egress_port(&self, sw: &str, in_sw: &str, in_port: NetPortId) -> Option<&RouterPort> {
        self.ports
            .iter()
            .find(|p| p.switch == sw && (p.switch != in_sw || p.port != in_port))
    }
}

const fn ipv4_mask(plen: u8) -> u32 {
    if plen == 0 {
        0
    } else if plen >= 32 {
        u32::MAX
    } else {
        !0u32 << (32 - plen)
    }
}

/// One UART endpoint of a [`NullModemLink`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NullModemEndpoint {
    /// Owning machine name.
    pub machine: String,
    /// Owning chip identifier inside `machine`.
    pub chip: ChipId,
}

/// Bidirectional deterministic serial null-modem cable connecting two chip UARTs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NullModemLink {
    /// Unique link name.
    pub name: String,
    /// First serial endpoint.
    pub a: NullModemEndpoint,
    /// Second serial endpoint.
    pub b: NullModemEndpoint,
    /// Total bytes transferred from `a` to `b`.
    #[serde(default)]
    pub bytes_a_to_b: u64,
    /// Total bytes transferred from `b` to `a`.
    #[serde(default)]
    pub bytes_b_to_a: u64,
}

/// Directed cross-machine IOMMU-gated DMA link.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldDmaLink {
    /// Unique link name.
    pub name: String,
    /// Initiator machine name.
    pub src_machine: String,
    /// Initiator chip identifier.
    pub src_chip: ChipId,
    /// Target machine name.
    pub dst_machine: String,
    /// Target chip identifier.
    pub dst_chip: ChipId,
    /// Target IOMMU or SMMU name registered on `dst_machine`.
    pub dst_iommu: String,
    /// Stream identifier attributed to DMA transactions on `dst_iommu`.
    pub stream_id: u32,
    /// Security state attributed to DMA transactions on this link.
    #[serde(default)]
    pub security: SecurityState,
    /// Total completed DMA operations.
    #[serde(default)]
    pub transfers: u64,
    /// Total bytes read or written across this link.
    #[serde(default)]
    pub bytes_transferred: u64,
}

/// Directed cross-machine interrupt forwarding link.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldIrqLink {
    /// Unique link name.
    pub name: String,
    /// Source machine name.
    pub src_machine: String,
    /// Source chip identifier.
    pub src_chip: ChipId,
    /// Source IRQ line number (metadata).
    pub src_irq: u32,
    /// Destination machine name.
    pub dst_machine: String,
    /// Destination chip identifier.
    pub dst_chip: ChipId,
    /// Destination IRQ line number asserted on delivery.
    pub dst_irq: u32,
    /// Total interrupts delivered.
    #[serde(default)]
    pub delivered: u64,
}

/// Directed cross-machine GPIO wire sampling a source pin and driving a destination input pin.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldGpioLink {
    /// Unique link name.
    pub name: String,
    /// Source machine name.
    pub src_machine: String,
    /// Source chip identifier.
    pub src_chip: ChipId,
    /// MMIO base address of the source [`GpioController`].
    pub src_gpio_base: u64,
    /// Source GPIO pin index.
    pub src_pin: u32,
    /// Destination machine name.
    pub dst_machine: String,
    /// Destination chip identifier.
    pub dst_chip: ChipId,
    /// MMIO base address of the destination [`GpioController`].
    pub dst_gpio_base: u64,
    /// Destination GPIO pin index.
    pub dst_pin: u32,
    /// Most recently propagated logical pin level (`None` before first sample).
    #[serde(default)]
    pub last_level: Option<bool>,
}

/// Single chip mapping record for a [`WorldSharedRamLink`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct WorldSharedRamAttachment {
    /// Owning machine name.
    pub machine: String,
    /// Target chip identifier inside `machine`.
    pub chip: ChipId,
    /// Guest physical base address in the chip's default address space.
    pub base: u64,
}

/// Descriptor for a coherent [`SharedRamRegion`] shared across machines in a world.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldSharedRamLink {
    /// Unique shared-RAM region name.
    pub name: String,
    /// Region size in bytes.
    pub size: u64,
    /// Active chip attachments referencing this region.
    #[serde(default)]
    pub attachments: Vec<WorldSharedRamAttachment>,
}

enum DmaDir<'a> {
    Read(&'a mut [u8]),
    Write(&'a [u8]),
}

fn ensure_unique<V>(map: &BTreeMap<String, V>, kind: &str, name: &str) -> Result<(), SysError> {
    if map.contains_key(name) {
        return Err(SysError::InvalidConfig(format!(
            "duplicate {kind} `{name}`"
        )));
    }
    Ok(())
}

fn dma_fault(name: &str, exit: crate::error::SysExit) -> SysError {
    SysError::Bus(BusError::DeviceFault {
        component: format!("dma-link:{name}"),
        msg: exit.to_string(),
    })
}

impl WorldRuntime {
    fn check_machine_chip(&self, machine: &str, chip: ChipId) -> Result<(), SysError> {
        let m = self
            .machines
            .get(machine)
            .ok_or_else(|| SysError::InvalidConfig(format!("unknown machine `{machine}`")))?;
        m.chip(chip).ok_or(SysError::UnknownChip(chip))?;
        Ok(())
    }

    fn require_gpio(&self, machine: &str, chip: ChipId, base: u64) -> Result<(), SysError> {
        let ok = self
            .machines
            .get(machine)
            .and_then(|m| m.chip(chip))
            .and_then(|c| c.bus().device_as::<GpioController>(base))
            .is_some();
        if ok {
            Ok(())
        } else {
            Err(SysError::InvalidConfig(format!(
                "no GpioController at {machine}:{chip}:{base:#x}"
            )))
        }
    }

    fn register_net_link(
        &mut self,
        switch_name: &str,
        port: NetPortId,
        label: String,
        promiscuous: bool,
        endpoint: NetEndpoint,
    ) -> Result<(), SysError> {
        let sw = self
            .switches
            .get_mut(switch_name)
            .ok_or_else(|| SysError::InvalidConfig(format!("unknown switch `{switch_name}`")))?;
        if !sw.add_port(port, label, promiscuous) {
            return Err(SysError::InvalidConfig(format!(
                "port {} already registered on switch `{switch_name}`",
                port.0
            )));
        }
        self.net_links.push(NetLink {
            switch: switch_name.to_string(),
            port,
            endpoint,
        });
        self.net_links.sort();
        Ok(())
    }

    /// Connect a machine's [`VirtioMmio`] (`VirtioNet`) peripheral to `switch_name` port `port`.
    pub fn connect_virtio_net(
        &mut self,
        switch_name: &str,
        port: NetPortId,
        machine: &str,
        chip: ChipId,
        mmio_base: u64,
        promiscuous: bool,
    ) -> Result<(), SysError> {
        let ok = self
            .machines
            .get(machine)
            .and_then(|m| m.chip(chip))
            .and_then(|c| c.bus().device_as::<VirtioMmio>(mmio_base))
            .and_then(VirtioMmio::device_as::<VirtioNet>)
            .is_some();
        if !ok {
            return Err(SysError::InvalidConfig(format!(
                "no VirtioNet at {machine}:{chip}:{mmio_base:#x}"
            )));
        }
        let label = format!("{machine}:{chip}:{mmio_base:#x}");
        let ep = NetEndpoint::MachineVirtioNet {
            machine: machine.to_string(),
            chip,
            mmio_base,
        };
        self.register_net_link(switch_name, port, label, promiscuous, ep)
    }

    /// Connect a [`crate::UserProcessChipNode`] to `switch_name` port `port`.
    pub fn connect_user_node(
        &mut self,
        switch_name: &str,
        port: NetPortId,
        node: &str,
        promiscuous: bool,
    ) -> Result<(), SysError> {
        if !self.user_nodes.contains_key(node) {
            return Err(SysError::InvalidConfig(format!(
                "unknown user node `{node}`"
            )));
        }
        let ep = NetEndpoint::UserNode {
            node: node.to_string(),
        };
        self.register_net_link(switch_name, port, node.to_string(), promiscuous, ep)
    }

    /// Configure [`NetLinkProfile`] for `(switch, port)`, syncing VLAN and partition flags.
    pub fn set_link_profile(
        &mut self,
        switch: &str,
        port: NetPortId,
        profile: NetLinkProfile,
    ) -> Result<(), SysError> {
        let sw = self
            .switches
            .get_mut(switch)
            .ok_or_else(|| SysError::InvalidConfig(format!("unknown switch `{switch}`")))?;
        if !sw.has_port(port) {
            return Err(SysError::InvalidConfig(format!(
                "unknown port {} on switch `{switch}`",
                port.0
            )));
        }
        let _vlan = sw.set_port_vlan(port, profile.vlan_id);
        let _part = sw.set_port_partitioned(port, profile.partitioned);
        let key = LinkKey {
            switch: switch.to_string(),
            port,
        };
        let _prev = self.link_profiles.insert(key, profile);
        Ok(())
    }

    /// Return the configured [`NetLinkProfile`] for `(switch, port)`, if explicitly set.
    #[must_use]
    pub fn link_profile(&self, switch: &str, port: NetPortId) -> Option<NetLinkProfile> {
        self.link_profiles
            .get(&LinkKey {
                switch: switch.to_string(),
                port,
            })
            .copied()
    }

    /// Toggle the hard-partition flag on `(switch, port)`, preserving other profile fields.
    pub fn partition_link(
        &mut self,
        switch: &str,
        port: NetPortId,
        partitioned: bool,
    ) -> Result<(), SysError> {
        let mut profile = self.link_profile(switch, port).unwrap_or_default();
        profile.partitioned = partitioned;
        self.set_link_profile(switch, port, profile)
    }

    /// Register a [`VirtualRouter`] and allocate its switch ports atomically.
    pub fn add_router(&mut self, router: VirtualRouter) -> Result<(), SysError> {
        ensure_unique(&self.routers, "router", &router.name)?;
        let mut added: Vec<LinkKey> = Vec::new();
        for rp in &router.ports {
            let err = match self.switches.get_mut(&rp.switch) {
                None => Some(format!("unknown switch `{}`", rp.switch)),
                Some(sw) => {
                    if !sw.add_port(rp.port, format!("rtr:{}:{}", router.name, rp.port.0), false) {
                        Some(format!("port {} in use on `{}`", rp.port.0, rp.switch))
                    } else {
                        if rp.vlan_id.is_some() {
                            let _ok = sw.set_port_vlan(rp.port, rp.vlan_id);
                        }
                        None
                    }
                }
            };
            if let Some(msg) = err {
                for k in added {
                    if let Some(sw) = self.switches.get_mut(&k.switch) {
                        let _rem = sw.remove_port(k.port);
                    }
                }
                return Err(SysError::InvalidConfig(msg));
            }
            added.push(LinkKey {
                switch: rp.switch.clone(),
                port: rp.port,
            });
        }
        let _prev = self.routers.insert(router.name.clone(), router);
        Ok(())
    }

    /// Register a bidirectional [`NullModemLink`] between two chip UARTs.
    pub fn add_null_modem(&mut self, link: NullModemLink) -> Result<(), SysError> {
        ensure_unique(&self.null_modems, "null-modem", &link.name)?;
        self.check_machine_chip(&link.a.machine, link.a.chip)?;
        self.check_machine_chip(&link.b.machine, link.b.chip)?;
        let _prev = self.null_modems.insert(link.name.clone(), link);
        Ok(())
    }

    /// Register a directed cross-machine [`WorldDmaLink`].
    pub fn add_dma_link(&mut self, link: WorldDmaLink) -> Result<(), SysError> {
        ensure_unique(&self.dma_links, "DMA link", &link.name)?;
        self.check_machine_chip(&link.src_machine, link.src_chip)?;
        self.check_machine_chip(&link.dst_machine, link.dst_chip)?;
        let _prev = self.dma_links.insert(link.name.clone(), link);
        Ok(())
    }

    fn get_dma_link(&self, name: &str) -> Result<WorldDmaLink, SysError> {
        self.dma_links
            .get(name)
            .cloned()
            .ok_or_else(|| SysError::InvalidConfig(format!("unknown DMA link `{name}`")))
    }

    fn exec_dma(&mut self, name: &str, iova: u64, dir: DmaDir<'_>) -> Result<(), SysError> {
        self.ensure_not_poisoned()?;
        let l = self.get_dma_link(name)?;
        let dst = self.machine_mut_or_err(&l.dst_machine)?;
        let (sc, io, dc, sid, sec) = (
            l.src_chip,
            &l.dst_iommu,
            l.dst_chip,
            l.stream_id,
            l.security,
        );
        let (len, res) = match dir {
            DmaDir::Read(b) => (
                b.len(),
                dst.send_dma_read_from(sc, io, dc, sid, iova, sec, b),
            ),
            DmaDir::Write(d) => (
                d.len(),
                dst.send_dma_write_from(sc, io, dc, sid, iova, sec, d),
            ),
        };
        res.map_err(|exit| dma_fault(name, exit))?;
        if let Some(e) = self.dma_links.get_mut(name) {
            e.transfers = e.transfers.saturating_add(1);
            e.bytes_transferred = e.bytes_transferred.saturating_add(len as u64);
        }
        Ok(())
    }

    /// Perform an IOMMU- and firewall-gated DMA read over `name` from `iova` into `buf`.
    pub fn dma_link_read(&mut self, name: &str, iova: u64, buf: &mut [u8]) -> Result<(), SysError> {
        self.exec_dma(name, iova, DmaDir::Read(buf))
    }

    /// Perform an IOMMU- and firewall-gated DMA write over `name` from `data` to `iova`.
    pub fn dma_link_write(&mut self, name: &str, iova: u64, data: &[u8]) -> Result<(), SysError> {
        self.exec_dma(name, iova, DmaDir::Write(data))
    }

    /// Copy `len` bytes from `src_addr` on the link's source chip to `dst_iova` via DMA write.
    pub fn dma_link_transfer(
        &mut self,
        name: &str,
        src_addr: u64,
        dst_iova: u64,
        len: usize,
    ) -> Result<(), SysError> {
        self.ensure_not_poisoned()?;
        if len > MAX_WORLD_SNAP_BYTES {
            return Err(SysError::InvalidConfig(format!(
                "DMA length {len} exceeds limit"
            )));
        }
        let link = self.get_dma_link(name)?;
        let mut buf = vec![0u8; len];
        self.machine_mut_or_err(&link.src_machine)?
            .chip(link.src_chip)
            .ok_or(SysError::UnknownChip(link.src_chip))?
            .read_phys(src_addr, &mut buf)?;
        self.dma_link_write(name, dst_iova, &buf)
    }

    /// Register a directed cross-machine [`WorldIrqLink`].
    pub fn add_irq_link(&mut self, link: WorldIrqLink) -> Result<(), SysError> {
        ensure_unique(&self.irq_links, "IRQ link", &link.name)?;
        self.check_machine_chip(&link.src_machine, link.src_chip)?;
        self.check_machine_chip(&link.dst_machine, link.dst_chip)?;
        let _prev = self.irq_links.insert(link.name.clone(), link);
        Ok(())
    }

    /// Assert the destination interrupt configured on [`WorldIrqLink`] `name`.
    pub fn trigger_irq_link(&mut self, name: &str) -> Result<(), SysError> {
        self.ensure_not_poisoned()?;
        let link = self
            .irq_links
            .get(name)
            .cloned()
            .ok_or_else(|| SysError::InvalidConfig(format!("unknown IRQ link `{name}`")))?;
        self.machine_mut_or_err(&link.dst_machine)?
            .deliver_irq(link.dst_chip, link.dst_irq)?;
        if let Some(entry) = self.irq_links.get_mut(name) {
            entry.delivered = entry.delivered.saturating_add(1);
        }
        Ok(())
    }

    /// Register a directed cross-machine [`WorldGpioLink`] between two [`GpioController`] devices.
    pub fn add_gpio_link(&mut self, link: WorldGpioLink) -> Result<(), SysError> {
        ensure_unique(&self.gpio_links, "GPIO link", &link.name)?;
        self.require_gpio(&link.src_machine, link.src_chip, link.src_gpio_base)?;
        self.require_gpio(&link.dst_machine, link.dst_chip, link.dst_gpio_base)?;
        let _prev = self.gpio_links.insert(link.name.clone(), link);
        Ok(())
    }

    /// Register a cross-machine coherent [`SharedRamRegion`], attaching listed mappings atomically.
    pub fn add_world_shared_ram(
        &mut self,
        link: WorldSharedRamLink,
        region: SharedRamRegion,
    ) -> Result<(), SysError> {
        ensure_unique(&self.world_shared_ram, "world shared RAM", &link.name)?;
        if link.size != region.size() {
            return Err(SysError::InvalidConfig(format!(
                "shared RAM `{}` size {} != {}",
                link.name,
                link.size,
                region.size()
            )));
        }
        let mut attached: Vec<WorldSharedRamAttachment> = Vec::new();
        for att in &link.attachments {
            let res = self
                .chip_mut_at(&att.machine, att.chip)
                .and_then(|c| c.attach_shared_ram(att.base, region.clone()));
            if let Err(err) = res {
                for p in attached {
                    if let Some(c) = self
                        .machines
                        .get_mut(&p.machine)
                        .and_then(|m| m.chip_mut(p.chip))
                    {
                        let _det = c.detach_shared_ram(p.base);
                    }
                }
                return Err(err);
            }
            attached.push(att.clone());
        }
        let affected_machines: BTreeSet<String> =
            attached.iter().map(|a| a.machine.clone()).collect();
        for mname in &affected_machines {
            let sync_res = self
                .machines
                .get_mut(mname)
                .ok_or_else(|| SysError::InvalidConfig(format!("unknown machine `{mname}`")))
                .and_then(crate::Machine::sync_firewall_ram_carveouts);
            if let Err(err) = sync_res {
                for p in attached {
                    if let Some(c) = self
                        .machines
                        .get_mut(&p.machine)
                        .and_then(|m| m.chip_mut(p.chip))
                    {
                        let _det = c.detach_shared_ram(p.base);
                    }
                }
                for rm in &affected_machines {
                    if let Some(m) = self.machines.get_mut(rm) {
                        let _resync = m.sync_firewall_ram_carveouts();
                    }
                }
                return Err(err);
            }
        }
        let _prev = self
            .world_shared_ram
            .insert(link.name.clone(), WorldSharedRamEntry { link, region });
        Ok(())
    }

    fn chip_mut_at(&mut self, machine: &str, chip: ChipId) -> Result<&mut crate::Chip, SysError> {
        self.machine_mut_or_err(machine)?
            .chip_mut(chip)
            .ok_or(SysError::UnknownChip(chip))
    }

    /// Attach an existing world shared-RAM region `name` into `(machine, chip)` at `base`.
    pub fn attach_world_shared_ram(
        &mut self,
        name: &str,
        machine: &str,
        chip: ChipId,
        base: u64,
    ) -> Result<(), SysError> {
        let region = self
            .world_shared_ram
            .get(name)
            .ok_or_else(|| SysError::InvalidConfig(format!("unknown shared RAM `{name}`")))?
            .region
            .clone();
        self.chip_mut_at(machine, chip)?
            .attach_shared_ram(base, region)?;
        if let Err(err) = self
            .machine_mut_or_err(machine)
            .and_then(crate::Machine::sync_firewall_ram_carveouts)
        {
            if let Some(c) = self
                .machines
                .get_mut(machine)
                .and_then(|m| m.chip_mut(chip))
            {
                let _det = c.detach_shared_ram(base);
            }
            if let Some(m) = self.machines.get_mut(machine) {
                let _resync = m.sync_firewall_ram_carveouts();
            }
            return Err(err);
        }
        if let Some(e) = self.world_shared_ram.get_mut(name) {
            e.link.attachments.push(WorldSharedRamAttachment {
                machine: machine.to_string(),
                chip,
                base,
            });
        }
        Ok(())
    }

    /// Borrow a registered cross-machine [`SharedRamRegion`] by name.
    #[must_use]
    pub fn world_shared_ram(&self, name: &str) -> Option<&SharedRamRegion> {
        self.world_shared_ram.get(name).map(|e| &e.region)
    }

    pub(crate) fn pump_routers(&mut self, now: SimTime) {
        if self.routers.is_empty() {
            return;
        }
        let max_hops = self.routers.len().clamp(1, 16);
        for _hop in 0..max_hops {
            let mut routed = Vec::new();
            for router in self.routers.values_mut() {
                let ports = router.ports.clone();
                for rp in &ports {
                    if let Some(sw) = self.switches.get_mut(&rp.switch) {
                        for ef in sw.drain_port_egress_with_security(rp.port) {
                            if let Some(mut rf) = router.route_frame(&rp.switch, rp.port, &ef.data)
                            {
                                rf.src_security = ef.src_security;
                                routed.push(rf);
                            }
                        }
                    }
                }
            }
            if routed.is_empty() {
                break;
            }
            let mut touched = BTreeSet::new();
            for rf in routed {
                if let Some(sw) = self.switches.get_mut(&rf.egress_switch) {
                    let deliver_at = now.saturating_add(sw.link_delay_ps());
                    let _ok = sw.enqueue_at_with_security(
                        rf.egress_port,
                        now,
                        deliver_at,
                        rf.src_security,
                        rf.data,
                    );
                    let _ins = touched.insert(rf.egress_switch);
                }
            }
            for sw_name in touched {
                if let Some(sw) = self.switches.get_mut(&sw_name) {
                    let _count = sw.deliver_due(now);
                }
            }
        }
    }

    fn relay_uart(
        &mut self,
        from: &NullModemEndpoint,
        to: &NullModemEndpoint,
    ) -> Result<u64, SysError> {
        let Some(src) = self.machines.get_mut(&from.machine) else {
            return Ok(0);
        };
        let bytes = src.drain_uart_tx(from.chip)?;
        if bytes.is_empty() {
            return Ok(0);
        }
        match self.machines.get_mut(&to.machine) {
            Some(dst) => Ok(dst.push_uart_rx(to.chip, &bytes)? as u64),
            None => Ok(0),
        }
    }

    pub(crate) fn pump_null_modems(&mut self) -> Result<(), SysError> {
        let names: Vec<String> = self.null_modems.keys().cloned().collect();
        for name in names {
            let Some(nm) = self.null_modems.get(&name).cloned() else {
                continue;
            };
            let ab = self.relay_uart(&nm.a, &nm.b)?;
            let ba = self.relay_uart(&nm.b, &nm.a)?;
            if let Some(entry) = self.null_modems.get_mut(&name) {
                entry.bytes_a_to_b = entry.bytes_a_to_b.saturating_add(ab);
                entry.bytes_b_to_a = entry.bytes_b_to_a.saturating_add(ba);
            }
        }
        Ok(())
    }

    pub(crate) fn pump_gpio(&mut self) -> Result<(), SysError> {
        let names: Vec<String> = self.gpio_links.keys().cloned().collect();
        for name in names {
            let Some(link) = self.gpio_links.get(&name).cloned() else {
                continue;
            };
            let Some(level) = self
                .machines
                .get(&link.src_machine)
                .and_then(|m| m.chip(link.src_chip))
                .and_then(|c| c.bus().device_as::<GpioController>(link.src_gpio_base))
                .map(|g| g.pin_level(link.src_pin))
            else {
                continue;
            };
            if link.last_level == Some(level) {
                continue;
            }
            if let Some(entry) = self.gpio_links.get_mut(&name) {
                entry.last_level = Some(level);
            }
            if let Some(dst) = self
                .machines
                .get_mut(&link.dst_machine)
                .and_then(|m| m.chip_mut(link.dst_chip))
            {
                if let Some(g) = dst
                    .bus_mut()
                    .device_as_mut::<GpioController>(link.dst_gpio_base)
                {
                    let _irq = g.set_input(link.dst_pin, level);
                }
                dst.poll_peripheral_irqs()?;
            }
        }
        Ok(())
    }
}

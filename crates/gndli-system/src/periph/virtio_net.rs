//! Clean-room VirtIO 1.x network device ([`VirtioNet`]) and deterministic L2 [`VirtualNetSwitch`].
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, deterministic (`BTreeMap`/`VecDeque`),
//! bounded queues, and full `postcard` snapshot/restore (with trailing-byte rejection).
//!
//! Frame format on virtqueues 0 (RX) and 1 (TX) follows VirtIO 1.x §5.1.6:
//! a 12-byte `virtio_net_hdr_v1` prefix followed immediately by the raw Ethernet frame.

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::bus::BusError;
use crate::mmu::PhysMem;
use crate::periph::virtio::{VIRTIO_F_VERSION_1, VirtioDevice, VirtqChain};
use crate::time::SimTime;
use crate::trust::SecurityState;

/// VirtIO device ID for network card (`virtio-net`).
pub const VIRTIO_DEV_NET: u32 = 1;

/// Feature bit: device has a given MAC address (`VIRTIO_NET_F_MAC`).
pub const VIRTIO_NET_F_MAC: u64 = 1 << 5;

/// Feature bit: configuration `status` field is available (`VIRTIO_NET_F_STATUS`).
pub const VIRTIO_NET_F_STATUS: u64 = 1 << 16;

/// Config `status` flag: link is up (`VIRTIO_NET_S_LINK_UP`).
pub const VIRTIO_NET_S_LINK_UP: u16 = 1;

/// Size in bytes of VirtIO 1.x `virtio_net_hdr_v1` (with `num_buffers`).
pub const VIRTIO_NET_HDR_LEN: usize = 12;

/// Default Ethernet MTU exposed in `virtio-net` config space.
pub const DEFAULT_NET_MTU: u16 = 1500;

/// Maximum Ethernet frame size accepted (`64 KiB`, covering jumbo/GSO payloads).
pub const MAX_ETH_FRAME_BYTES: usize = 65_536;

/// Default bounded RX/TX frame queue depth per [`VirtioNet`] or switch port.
pub const DEFAULT_NET_QUEUE_DEPTH: usize = 256;

/// Default bounded total in-flight frame cap inside [`VirtualNetSwitch`].
pub const DEFAULT_SWITCH_INFLIGHT_CAP: usize = 4_096;

/// Default bounded frame trace cap inside [`VirtualNetSwitch`].
pub const DEFAULT_SWITCH_TRACE_CAP: usize = 4_096;

/// Minimum Ethernet header length needed to inspect destination and source MAC addresses.
const ETH_HDR_LEN: usize = 14;

/// Ethernet broadcast MAC address (`ff:ff:ff:ff:ff:ff`).
pub const ETH_BROADCAST_MAC: [u8; 6] = [0xff; 6];

/// Unique port identifier inside a [`VirtualNetSwitch`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct NetPortId(pub u32);

/// Clean-room VirtIO 1.x MMIO v2 network device backend (`virtio-net`).
///
/// - Queue 0 (`receiveq1`): device-writable buffers filled with `virtio_net_hdr_v1 || frame`.
/// - Queue 1 (`transmitq1`): device-readable buffers carrying `virtio_net_hdr_v1 || frame`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtioNet {
    mac: [u8; 6],
    link_up: bool,
    mtu: u16,
    max_queue_depth: usize,
    rx_queue: VecDeque<Vec<u8>>,
    tx_queue: VecDeque<Vec<u8>>,
    rx_frames: u64,
    tx_frames: u64,
    rx_dropped: u64,
    tx_dropped: u64,
}

impl Default for VirtioNet {
    fn default() -> Self {
        Self::new([0x02, 0x00, 0x00, 0x00, 0x00, 0x01])
    }
}

impl VirtioNet {
    /// Construct a `VirtioNet` with locally-administered or explicit `mac` and link up.
    #[must_use]
    pub fn new(mac: [u8; 6]) -> Self {
        Self::with_queue_depth(mac, DEFAULT_NET_QUEUE_DEPTH)
    }

    /// Construct a `VirtioNet` with explicit bounded RX/TX queue depth (clamped to `>= 1`).
    #[must_use]
    pub fn with_queue_depth(mac: [u8; 6], max_queue_depth: usize) -> Self {
        Self {
            mac,
            link_up: true,
            mtu: DEFAULT_NET_MTU,
            max_queue_depth: max_queue_depth.max(1),
            rx_queue: VecDeque::new(),
            tx_queue: VecDeque::new(),
            rx_frames: 0,
            tx_frames: 0,
            rx_dropped: 0,
            tx_dropped: 0,
        }
    }

    /// Return the configured 6-byte MAC address.
    #[must_use]
    pub const fn mac(&self) -> [u8; 6] {
        self.mac
    }

    /// Return `true` if the virtual Ethernet link is up.
    #[must_use]
    pub const fn is_link_up(&self) -> bool {
        self.link_up
    }

    /// Set virtual Ethernet link state.
    pub fn set_link_up(&mut self, up: bool) {
        self.link_up = up;
    }

    /// Enqueue an inbound Ethernet frame (without the 12-byte VirtIO header) for the guest.
    ///
    /// Returns `false` (incrementing `rx_dropped`) if the RX queue is full or frame is oversized.
    pub fn push_rx_frame(&mut self, frame: Vec<u8>) -> bool {
        if frame.len() > MAX_ETH_FRAME_BYTES || self.rx_queue.len() >= self.max_queue_depth {
            self.rx_dropped = self.rx_dropped.saturating_add(1);
            return false;
        }
        self.rx_queue.push_back(frame);
        true
    }

    /// Return the number of inbound frames awaiting guest RX virtqueue buffers.
    #[must_use]
    pub fn rx_pending(&self) -> usize {
        self.rx_queue.len()
    }

    /// Return the number of outbound frames queued for the attached switch/host.
    #[must_use]
    pub fn tx_pending(&self) -> usize {
        self.tx_queue.len()
    }

    /// Pop the oldest outbound Ethernet frame (without the 12-byte VirtIO header).
    pub fn pop_tx_frame(&mut self) -> Option<Vec<u8>> {
        self.tx_queue.pop_front()
    }

    /// Drain all outbound Ethernet frames in FIFO order.
    pub fn drain_tx_frames(&mut self) -> Vec<Vec<u8>> {
        self.tx_queue.drain(..).collect()
    }

    /// Return total inbound frames delivered to guest RX descriptors.
    #[must_use]
    pub const fn rx_frames(&self) -> u64 {
        self.rx_frames
    }

    /// Return total outbound frames accepted from guest TX descriptors.
    #[must_use]
    pub const fn tx_frames(&self) -> u64 {
        self.tx_frames
    }

    /// Return total dropped inbound frames.
    #[must_use]
    pub const fn rx_dropped(&self) -> u64 {
        self.rx_dropped
    }

    /// Return total dropped outbound frames.
    #[must_use]
    pub const fn tx_dropped(&self) -> u64 {
        self.tx_dropped
    }
}

impl VirtioDevice for VirtioNet {
    fn device_id(&self) -> u32 {
        VIRTIO_DEV_NET
    }

    fn device_features(&self) -> u64 {
        VIRTIO_F_VERSION_1 | VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS
    }

    fn num_queues(&self) -> usize {
        2
    }

    fn can_process_queue(&self, queue_idx: usize) -> bool {
        match queue_idx {
            0 => !self.rx_queue.is_empty(),
            _ => true,
        }
    }

    fn read_config(&self, offset: u64, buf: &mut [u8]) -> Result<(), BusError> {
        let mut cfg = [0u8; 16];
        cfg[0..6].copy_from_slice(&self.mac);
        let status = if self.link_up {
            VIRTIO_NET_S_LINK_UP
        } else {
            0
        };
        cfg[6..8].copy_from_slice(&status.to_le_bytes());
        cfg[8..10].copy_from_slice(&1u16.to_le_bytes()); // max_virtqueue_pairs
        cfg[10..12].copy_from_slice(&self.mtu.to_le_bytes());
        for (i, slot) in buf.iter_mut().enumerate() {
            let idx = offset.saturating_add(i as u64) as usize;
            *slot = cfg.get(idx).copied().unwrap_or(0);
        }
        Ok(())
    }

    fn process_chain(
        &mut self,
        queue_idx: usize,
        chain: &VirtqChain,
        mem: &mut dyn PhysMem,
    ) -> Result<u32, BusError> {
        match queue_idx {
            0 => {
                let Some(frame) = self.rx_queue.pop_front() else {
                    return Ok(0);
                };
                let total_len = VIRTIO_NET_HDR_LEN.saturating_add(frame.len());
                if chain.writable_len() < total_len {
                    self.rx_dropped = self.rx_dropped.saturating_add(1);
                    return Ok(0);
                }
                let mut payload = vec![0u8; total_len];
                // virtio_net_hdr_v1: bytes 0..10 zero, num_buffers = 1 at 10..12.
                payload[10..12].copy_from_slice(&1u16.to_le_bytes());
                payload[VIRTIO_NET_HDR_LEN..].copy_from_slice(&frame);
                let written = chain.write_bytes(mem, &payload, "virtio-net")?;
                self.rx_frames = self.rx_frames.saturating_add(1);
                Ok(written as u32)
            }
            1 => {
                let raw = chain.read_all(mem, "virtio-net")?;
                if raw.len() < VIRTIO_NET_HDR_LEN {
                    self.tx_dropped = self.tx_dropped.saturating_add(1);
                    return Ok(0);
                }
                let frame = raw[VIRTIO_NET_HDR_LEN..].to_vec();
                if frame.len() > MAX_ETH_FRAME_BYTES || self.tx_queue.len() >= self.max_queue_depth
                {
                    self.tx_dropped = self.tx_dropped.saturating_add(1);
                    return Ok(0);
                }
                self.tx_queue.push_back(frame);
                self.tx_frames = self.tx_frames.saturating_add(1);
                Ok(0)
            }
            _ => Err(BusError::DeviceFault {
                component: "virtio-net".to_string(),
                msg: format!("unexpected queue {queue_idx}"),
            }),
        }
    }

    fn reset(&mut self) {
        self.rx_queue.clear();
        self.tx_queue.clear();
        self.rx_frames = 0;
        self.tx_frames = 0;
        self.rx_dropped = 0;
        self.tx_dropped = 0;
        self.link_up = true;
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard::to_allocvec(self).map_err(|e| BusError::SnapshotCorrupt {
            component: "virtio-net".to_string(),
            msg: e.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|e| BusError::SnapshotCorrupt {
                component: "virtio-net".to_string(),
                msg: e.to_string(),
            })?;
        if !trailing.is_empty()
            || decoded.max_queue_depth == 0
            || decoded.max_queue_depth > 65_536
            || decoded.rx_queue.len() > decoded.max_queue_depth
            || decoded.tx_queue.len() > decoded.max_queue_depth
            || decoded
                .rx_queue
                .iter()
                .any(|f| f.len() > MAX_ETH_FRAME_BYTES)
            || decoded
                .tx_queue
                .iter()
                .any(|f| f.len() > MAX_ETH_FRAME_BYTES)
        {
            return Err(BusError::SnapshotCorrupt {
                component: "virtio-net".to_string(),
                msg: "invalid virtio-net snapshot".to_string(),
            });
        }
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

/// Configuration for one port registered on a [`VirtualNetSwitch`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwitchPort {
    /// Port identifier.
    pub id: NetPortId,
    /// Optional human-readable port label.
    pub label: String,
    /// When `true`, receives copies of all frames forwarded by the switch (excluding self-origin).
    pub promiscuous: bool,
    /// Optional 802.1Q-style VLAN identifier isolating forwarding to ports on the same VLAN.
    #[serde(default)]
    pub vlan_id: Option<u16>,
    /// When `true`, frames entering or targeting this port are dropped.
    #[serde(default)]
    pub partitioned: bool,
    /// Per-port outbound (switch-to-NIC) frame queue awaiting drain.
    pub egress: VecDeque<Vec<u8>>,
}

/// Single Ethernet frame in flight inside a [`VirtualNetSwitch`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InFlightFrame {
    /// Monotonic switch sequence number for total ordering.
    pub seq: u64,
    /// Ingress port identifier.
    pub src_port: NetPortId,
    /// Earliest simulated timestamp at which this frame becomes deliverable.
    pub deliver_at: SimTime,
    /// Raw Ethernet frame bytes.
    pub data: Vec<u8>,
}

/// Compact audit trace record captured for routed frames.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwitchTraceEntry {
    /// Switch-local sequence number.
    pub seq: u64,
    /// Ingress port.
    pub src_port: NetPortId,
    /// Delivery timestamp.
    pub deliver_at: SimTime,
    /// Frame byte length.
    pub len: usize,
    /// Destination MAC (or zeros for frames shorter than 6 bytes).
    pub dst_mac: [u8; 6],
    /// Source MAC (or zeros for frames shorter than 12 bytes).
    pub src_mac: [u8; 6],
}

/// One egress frame drained alongside its originating [`SecurityState`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EgressFrame {
    pub(crate) data: Vec<u8>,
    pub(crate) src_security: SecurityState,
}

/// Deterministic L2 learning Ethernet switch connecting multiple [`VirtioNet`] ports across
/// chips or separate [`crate::Machine`] instances.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtualNetSwitch {
    name: String,
    link_delay_ps: u128,
    max_inflight: usize,
    max_port_egress: usize,
    max_trace: usize,
    next_seq: u64,
    ports: BTreeMap<NetPortId, SwitchPort>,
    mac_table: BTreeMap<[u8; 6], NetPortId>,
    inflight: Vec<InFlightFrame>,
    trace: VecDeque<SwitchTraceEntry>,
    forwarded_frames: u64,
    dropped_frames: u64,
    #[serde(default)]
    inflight_security: BTreeMap<u64, SecurityState>,
    #[serde(default)]
    port_egress_security: BTreeMap<NetPortId, VecDeque<SecurityState>>,
}

impl VirtualNetSwitch {
    /// Create a new switch with zero link delay and default queue bounds.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self::with_delay(name, 0)
    }

    /// Create a new switch with deterministic `link_delay_ps` propagation delay.
    #[must_use]
    pub fn with_delay(name: impl Into<String>, link_delay_ps: u128) -> Self {
        Self {
            name: name.into(),
            link_delay_ps,
            max_inflight: DEFAULT_SWITCH_INFLIGHT_CAP,
            max_port_egress: DEFAULT_NET_QUEUE_DEPTH,
            max_trace: DEFAULT_SWITCH_TRACE_CAP,
            next_seq: 0,
            ports: BTreeMap::new(),
            mac_table: BTreeMap::new(),
            inflight: Vec::new(),
            trace: VecDeque::new(),
            forwarded_frames: 0,
            dropped_frames: 0,
            inflight_security: BTreeMap::new(),
            port_egress_security: BTreeMap::new(),
        }
    }

    /// Return the switch name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Configure deterministic propagation delay in picoseconds for future frames.
    pub fn set_link_delay_ps(&mut self, delay_ps: u128) {
        self.link_delay_ps = delay_ps;
    }

    /// Return configured propagation delay in picoseconds.
    #[must_use]
    pub const fn link_delay_ps(&self) -> u128 {
        self.link_delay_ps
    }

    /// Register a port with identifier `id` and `label`, returning `false` if `id` already exists.
    pub fn add_port(&mut self, id: NetPortId, label: impl Into<String>, promiscuous: bool) -> bool {
        if self.ports.contains_key(&id) {
            return false;
        }
        let _prev = self.ports.insert(
            id,
            SwitchPort {
                id,
                label: label.into(),
                promiscuous,
                vlan_id: None,
                partitioned: false,
                egress: VecDeque::new(),
            },
        );
        true
    }

    /// Remove a port and purge any MAC-table entries pointing to it.
    pub fn remove_port(&mut self, id: NetPortId) -> bool {
        let removed = self.ports.remove(&id).is_some();
        if removed {
            self.mac_table.retain(|_, &mut p| p != id);
            let _rem = self.port_egress_security.remove(&id);
        }
        removed
    }

    /// Return `true` if `id` is registered on this switch.
    #[must_use]
    pub fn has_port(&self, id: NetPortId) -> bool {
        self.ports.contains_key(&id)
    }

    /// Return all registered port IDs in ascending deterministic order.
    #[must_use]
    pub fn port_ids(&self) -> Vec<NetPortId> {
        self.ports.keys().copied().collect()
    }

    /// Assign or clear the VLAN identifier on port `id`, returning `false` if unknown.
    pub fn set_port_vlan(&mut self, id: NetPortId, vlan_id: Option<u16>) -> bool {
        let Some(port) = self.ports.get_mut(&id) else {
            return false;
        };
        port.vlan_id = vlan_id;
        true
    }

    /// Return the configured VLAN identifier for port `id`, if any.
    #[must_use]
    pub fn port_vlan(&self, id: NetPortId) -> Option<u16> {
        self.ports.get(&id).and_then(|p| p.vlan_id)
    }

    /// Set whether port `id` is partitioned (dropping ingress/egress), returning `false` if unknown.
    pub fn set_port_partitioned(&mut self, id: NetPortId, partitioned: bool) -> bool {
        let Some(port) = self.ports.get_mut(&id) else {
            return false;
        };
        port.partitioned = partitioned;
        true
    }

    /// Return `true` if port `id` is registered and currently partitioned.
    #[must_use]
    pub fn is_port_partitioned(&self, id: NetPortId) -> bool {
        self.ports.get(&id).is_some_and(|p| p.partitioned)
    }

    /// Return the learned port for `mac`, if any.
    #[must_use]
    pub fn lookup_mac(&self, mac: &[u8; 6]) -> Option<NetPortId> {
        self.mac_table.get(mac).copied()
    }

    /// Inject a frame arriving from `src_port` at simulated time `now`.
    ///
    /// Returns `false` if `src_port` is unknown or partitioned, `frame` exceeds
    /// [`MAX_ETH_FRAME_BYTES`], or the in-flight queue is full.
    pub fn enqueue(&mut self, src_port: NetPortId, now: SimTime, frame: Vec<u8>) -> bool {
        let deliver_at = now.saturating_add(self.link_delay_ps);
        self.enqueue_at(src_port, now, deliver_at, frame)
    }

    /// Inject a frame arriving from `src_port` at simulated time `now` scheduled for `deliver_at`.
    ///
    /// `deliver_at` is clamped to at least `now`. Returns `false` (incrementing `dropped_frames`)
    /// if `src_port` is unknown or partitioned, `frame` exceeds [`MAX_ETH_FRAME_BYTES`], or the
    /// in-flight queue is full.
    pub fn enqueue_at(
        &mut self,
        src_port: NetPortId,
        now: SimTime,
        deliver_at: SimTime,
        frame: Vec<u8>,
    ) -> bool {
        let Some(port) = self.ports.get(&src_port) else {
            self.dropped_frames = self.dropped_frames.saturating_add(1);
            return false;
        };
        if port.partitioned
            || frame.len() > MAX_ETH_FRAME_BYTES
            || self.inflight.len() >= self.max_inflight
        {
            self.dropped_frames = self.dropped_frames.saturating_add(1);
            return false;
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        let deliver_at = deliver_at.max(now);
        let mut dst_mac = [0u8; 6];
        let mut src_mac = [0u8; 6];
        if frame.len() >= 6 {
            dst_mac.copy_from_slice(&frame[0..6]);
        }
        if frame.len() >= 12 {
            src_mac.copy_from_slice(&frame[6..12]);
        }
        if self.trace.len() >= self.max_trace {
            let _old = self.trace.pop_front();
        }
        self.trace.push_back(SwitchTraceEntry {
            seq,
            src_port,
            deliver_at,
            len: frame.len(),
            dst_mac,
            src_mac,
        });
        let entry = InFlightFrame {
            seq,
            src_port,
            deliver_at,
            data: frame,
        };
        let pos = self
            .inflight
            .partition_point(|f| (f.deliver_at, f.seq) <= (entry.deliver_at, entry.seq));
        self.inflight.insert(pos, entry);
        true
    }

    /// Inject a frame arriving from `src_port` scheduled for `deliver_at`, recording its
    /// originating [`SecurityState`] so downstream world taint checks see the real source domain.
    pub(crate) fn enqueue_at_with_security(
        &mut self,
        src_port: NetPortId,
        now: SimTime,
        deliver_at: SimTime,
        src_security: SecurityState,
        frame: Vec<u8>,
    ) -> bool {
        let seq = self.next_seq;
        if !self.enqueue_at(src_port, now, deliver_at, frame) {
            return false;
        }
        if src_security != SecurityState::NonSecure {
            let _prev = self.inflight_security.insert(seq, src_security);
        }
        true
    }

    /// Deliver all in-flight frames with `deliver_at <= now` into destination port egress queues.
    ///
    /// Returns the number of frames processed from the in-flight buffer.
    pub fn deliver_due(&mut self, now: SimTime) -> usize {
        let split = self.inflight.partition_point(|f| f.deliver_at <= now);
        if split == 0 {
            return 0;
        }
        let due: Vec<InFlightFrame> = self.inflight.drain(..split).collect();
        let count = due.len();
        for frame in due {
            let src_sec = self
                .inflight_security
                .remove(&frame.seq)
                .unwrap_or(SecurityState::NonSecure);
            self.forward_frame(frame.src_port, src_sec, frame.data);
        }
        count
    }

    fn forward_frame(&mut self, src_port: NetPortId, src_security: SecurityState, frame: Vec<u8>) {
        let (src_exists, src_vlan, src_partitioned) = match self.ports.get(&src_port) {
            Some(p) => (true, p.vlan_id, p.partitioned),
            None => (false, None, false),
        };
        if src_partitioned {
            self.dropped_frames = self.dropped_frames.saturating_add(1);
            return;
        }
        // Learn source MAC when frame carries a valid non-multicast Ethernet source address.
        let (dst_mac, is_flood) = if frame.len() >= ETH_HDR_LEN {
            let mut dst = [0u8; 6];
            let mut src = [0u8; 6];
            dst.copy_from_slice(&frame[0..6]);
            src.copy_from_slice(&frame[6..12]);
            if (src[0] & 1) == 0 && src != [0; 6] && src_exists {
                let _prev = self.mac_table.insert(src, src_port);
            }
            let multicast_or_bcast = (dst[0] & 1) != 0 || dst == ETH_BROADCAST_MAC;
            (Some(dst), multicast_or_bcast)
        } else {
            (None, true)
        };
        let unicast_dst = if is_flood {
            None
        } else {
            dst_mac
                .and_then(|d| self.mac_table.get(&d).copied())
                .filter(|dst| self.ports.get(dst).is_some_and(|p| p.vlan_id == src_vlan))
        };
        let flood = is_flood || unicast_dst.is_none();
        let max_egress = self.max_port_egress;
        for (&pid, port) in &mut self.ports {
            if pid == src_port || port.vlan_id != src_vlan {
                continue;
            }
            if port.partitioned {
                if unicast_dst == Some(pid) {
                    self.dropped_frames = self.dropped_frames.saturating_add(1);
                }
                continue;
            }
            let target = flood || port.promiscuous || unicast_dst == Some(pid);
            if !target {
                continue;
            }
            if port.egress.len() >= max_egress {
                self.dropped_frames = self.dropped_frames.saturating_add(1);
                continue;
            }
            let prev_len = port.egress.len();
            port.egress.push_back(frame.clone());
            let sec_q = self.port_egress_security.entry(pid).or_default();
            while sec_q.len() < prev_len {
                sec_q.push_back(SecurityState::NonSecure);
            }
            sec_q.push_back(src_security);
            self.forwarded_frames = self.forwarded_frames.saturating_add(1);
        }
    }

    /// Drain all queued egress frames for `port` in FIFO order.
    pub fn drain_port_egress(&mut self, port: NetPortId) -> Vec<Vec<u8>> {
        let _secs = self.port_egress_security.remove(&port);
        match self.ports.get_mut(&port) {
            Some(p) => p.egress.drain(..).collect(),
            None => Vec::new(),
        }
    }

    /// Drain all queued egress frames for `port` alongside each frame's source [`SecurityState`].
    pub(crate) fn drain_port_egress_with_security(&mut self, port: NetPortId) -> Vec<EgressFrame> {
        let mut secs = self.port_egress_security.remove(&port).unwrap_or_default();
        let Some(p) = self.ports.get_mut(&port) else {
            return Vec::new();
        };
        p.egress
            .drain(..)
            .map(|data| EgressFrame {
                data,
                src_security: secs.pop_front().unwrap_or(SecurityState::NonSecure),
            })
            .collect()
    }

    /// Return the number of frames currently in flight.
    #[must_use]
    pub fn inflight_len(&self) -> usize {
        self.inflight.len()
    }

    /// Return total frame copies delivered into port egress queues.
    #[must_use]
    pub const fn forwarded_frames(&self) -> u64 {
        self.forwarded_frames
    }

    /// Return total dropped frames (queue full, unknown source port, or oversized).
    #[must_use]
    pub const fn dropped_frames(&self) -> u64 {
        self.dropped_frames
    }

    /// Borrow the bounded frame trace.
    #[must_use]
    pub const fn trace(&self) -> &VecDeque<SwitchTraceEntry> {
        &self.trace
    }

    /// Reset all queues, learned MACs, counters, and traces while preserving registered ports.
    pub fn reset(&mut self) {
        self.next_seq = 0;
        self.mac_table.clear();
        self.inflight.clear();
        self.trace.clear();
        self.forwarded_frames = 0;
        self.dropped_frames = 0;
        for port in self.ports.values_mut() {
            port.egress.clear();
        }
        self.inflight_security.clear();
        self.port_egress_security.clear();
    }

    /// Serialize complete switch state deterministically.
    pub fn snapshot_bytes(&self) -> Result<Vec<u8>, String> {
        postcard::to_allocvec(self).map_err(|e| e.to_string())
    }

    /// Restore complete switch state from bytes produced by [`Self::snapshot_bytes`].
    pub fn restore_bytes(&mut self, data: &[u8]) -> Result<(), String> {
        let (decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|e| e.to_string())?;
        if !trailing.is_empty() {
            return Err("trailing bytes in VirtualNetSwitch snapshot".to_string());
        }
        if decoded.max_inflight == 0
            || decoded.max_inflight > 65_536
            || decoded.max_port_egress == 0
            || decoded.max_port_egress > 65_536
            || decoded.max_trace > 65_536
            || decoded.inflight.len() > decoded.max_inflight
            || decoded.trace.len() > decoded.max_trace
            || decoded
                .inflight
                .iter()
                .any(|f| f.data.len() > MAX_ETH_FRAME_BYTES)
        {
            return Err("VirtualNetSwitch snapshot queue bounds invalid".to_string());
        }
        if decoded.ports.values().any(|p| {
            p.egress.len() > decoded.max_port_egress
                || p.egress.iter().any(|f| f.len() > MAX_ETH_FRAME_BYTES)
        }) || decoded.inflight_security.len() > decoded.max_inflight
            || decoded
                .port_egress_security
                .values()
                .any(|q| q.len() > decoded.max_port_egress)
        {
            return Err("VirtualNetSwitch snapshot port egress exceeds bound".to_string());
        }
        let mut decoded = decoded;
        decoded.inflight.sort_by_key(|f| (f.deliver_at, f.seq));
        *self = decoded;
        Ok(())
    }

    /// Compute a canonical 256-bit BLAKE3 digest of full switch state.
    #[must_use]
    pub fn state_digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"gndli-system-netswitch-v1\0");
        if let Ok(bytes) = self.snapshot_bytes() {
            h.update(&bytes);
        }
        *h.finalize().as_bytes()
    }
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room pure-Rust user-mode NAT/SLiRP bridge ([`SlirpNatBridge`]) and safe TAP adapter
//! ([`TapNetBackend`]) operating on raw Ethernet L2 frames (matching [`VirtioNet`]).
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean (optional non-blocking `std::net` host
//! socket relay and pre-opened `File` TAP I/O gated behind `not(target_arch = "wasm32")`).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::periph::virtio_net::{ETH_BROADCAST_MAC, MAX_ETH_FRAME_BYTES, VirtioNet};

/// Default virtual gateway IPv4 address (`10.0.2.2`).
pub const SLIRP_DEFAULT_GATEWAY_IP: [u8; 4] = [10, 0, 2, 2];
/// Default virtual gateway MAC address (`52:55:0a:00:02:02`).
pub const SLIRP_DEFAULT_GATEWAY_MAC: [u8; 6] = [0x52, 0x55, 0x0a, 0x00, 0x02, 0x02];
/// Default guest IPv4 address assigned by DHCP (`10.0.2.15`).
pub const SLIRP_DEFAULT_GUEST_IP: [u8; 4] = [10, 0, 2, 15];
/// Default virtual DNS IPv4 address (`10.0.2.3`).
pub const SLIRP_DEFAULT_DNS_IP: [u8; 4] = [10, 0, 2, 3];
/// Default virtual subnet mask (`255.255.255.0`).
pub const SLIRP_DEFAULT_SUBNET_MASK: [u8; 4] = [255, 255, 255, 0];

/// Ethernet EtherType: IPv4 (`0x0800`).
pub const ETH_TYPE_IPV4: u16 = 0x0800;
/// Ethernet EtherType: ARP (`0x0806`).
pub const ETH_TYPE_ARP: u16 = 0x0806;
/// IPv4 protocol number: ICMP (`1`).
pub const IP_PROTO_ICMP: u8 = 1;
/// IPv4 protocol number: TCP (`6`).
pub const IP_PROTO_TCP: u8 = 6;
/// IPv4 protocol number: UDP (`17`).
pub const IP_PROTO_UDP: u8 = 17;

/// TCP flag: FIN (`0x01`).
pub const TCP_FIN: u8 = 0x01;
/// TCP flag: SYN (`0x02`).
pub const TCP_SYN: u8 = 0x02;
/// TCP flag: RST (`0x04`).
pub const TCP_RST: u8 = 0x04;
/// TCP flag: PSH (`0x08`).
pub const TCP_PSH: u8 = 0x08;
/// TCP flag: ACK (`0x10`).
pub const TCP_ACK: u8 = 0x10;

const ETH_HDR_LEN: usize = 14;
const IPV4_MIN_HDR_LEN: usize = 20;
const UDP_HDR_LEN: usize = 8;
const TCP_MIN_HDR_LEN: usize = 20;
const DHCP_MAGIC: [u8; 4] = [99, 130, 83, 99];
const DHCP_DISCOVER: u8 = 1;
const DHCP_OFFER: u8 = 2;
const DHCP_REQUEST: u8 = 3;
const DHCP_ACK: u8 = 5;
const MAX_NAT_ENTRIES: usize = 256;
const MAX_RX_FRAMES: usize = 1024;
#[cfg(not(target_arch = "wasm32"))]
const MAX_TCP_PAYLOAD: usize = 1460;
const MAX_UDP_PAYLOAD: usize = MAX_ETH_FRAME_BYTES - ETH_HDR_LEN - IPV4_MIN_HDR_LEN - UDP_HDR_LEN;
const MAX_TCP_FRAME_PAYLOAD: usize =
    MAX_ETH_FRAME_BYTES - ETH_HDR_LEN - IPV4_MIN_HDR_LEN - TCP_MIN_HDR_LEN;

/// Uniform host-side L2 Ethernet frame bridge trait compatible with [`VirtioNet`].
pub trait HostNetBackend: Send + Sync {
    /// Submit one raw L2 Ethernet frame transmitted by the guest.
    fn send_guest_frame(&mut self, frame: &[u8]) -> Result<(), String>;
    /// Drain any pending inbound L2 Ethernet frames destined for the guest.
    fn poll_rx_frames(&mut self) -> Result<Vec<Vec<u8>>, String>;
}

/// Transfer pending guest TX frames from `nic` into `backend`, and poll inbound RX frames back
/// into `nic`. Returns `(tx_forwarded, rx_delivered)`.
// PUBLIC-SDK: Host network bridge pump helper for VirtioNet integration.
pub fn pump_virtio_net(
    nic: &mut VirtioNet,
    backend: &mut dyn HostNetBackend,
) -> Result<(usize, usize), String> {
    let mut tx_count = 0usize;
    while let Some(frame) = nic.pop_tx_frame() {
        backend.send_guest_frame(&frame)?;
        tx_count += 1;
    }
    let rx_frames = backend.poll_rx_frames()?;
    let mut rx_count = 0usize;
    for frame in rx_frames {
        if nic.push_rx_frame(frame) {
            rx_count += 1;
        }
    }
    Ok((tx_count, rx_count))
}

/// Compute the RFC 1071 16-bit Internet one's-complement checksum over `data`.
#[must_use]
pub fn ipv4_checksum(data: &[u8]) -> u16 {
    let mut sum = 0u32;
    let (chunks, rem) = data.as_chunks::<2>();
    for &c in chunks {
        sum += u32::from(u16::from_be_bytes(c));
    }
    if let Some(&last) = rem.first() {
        sum += u32::from(u16::from_be_bytes([last, 0]));
    }
    while (sum >> 16) != 0 {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    !(sum as u16)
}

/// Compute the IPv4 pseudo-header transport checksum for UDP (`17`) or TCP (`6`).
#[must_use]
pub fn transport_checksum(src_ip: [u8; 4], dst_ip: [u8; 4], proto: u8, segment: &[u8]) -> u16 {
    let mut pseudo = Vec::with_capacity(12 + segment.len());
    pseudo.extend_from_slice(&src_ip);
    pseudo.extend_from_slice(&dst_ip);
    pseudo.push(0);
    pseudo.push(proto);
    pseudo.extend_from_slice(&(segment.len() as u16).to_be_bytes());
    pseudo.extend_from_slice(segment);
    let csum = ipv4_checksum(&pseudo);
    if proto == IP_PROTO_UDP && csum == 0 {
        0xffff
    } else {
        csum
    }
}

/// Configuration for [`SlirpNatBridge`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlirpConfig {
    /// Virtual gateway IPv4 address (default `10.0.2.2`).
    pub gateway_ip: [u8; 4],
    /// Virtual gateway MAC address (default `52:55:0a:00:02:02`).
    pub gateway_mac: [u8; 6],
    /// Guest IPv4 address assigned by built-in DHCP (default `10.0.2.15`).
    pub guest_ip: [u8; 4],
    /// Virtual DNS IPv4 address advertised by DHCP (default `10.0.2.3`).
    pub dns_ip: [u8; 4],
    /// Virtual subnet mask advertised by DHCP (default `255.255.255.0`).
    pub subnet_mask: [u8; 4],
    /// When `true` on non-wasm targets, UDP/TCP NAT opens real non-blocking host `std::net` sockets.
    /// Defaults to `false` (deterministic offline / `--secure` mode).
    pub allow_host_sockets: bool,
    /// When `true` and `allow_host_sockets == false`, offline UDP/TCP sessions echo payloads back.
    pub offline_echo: bool,
}

impl Default for SlirpConfig {
    fn default() -> Self {
        Self {
            gateway_ip: SLIRP_DEFAULT_GATEWAY_IP,
            gateway_mac: SLIRP_DEFAULT_GATEWAY_MAC,
            guest_ip: SLIRP_DEFAULT_GUEST_IP,
            dns_ip: SLIRP_DEFAULT_DNS_IP,
            subnet_mask: SLIRP_DEFAULT_SUBNET_MASK,
            allow_host_sockets: false,
            offline_echo: false,
        }
    }
}

/// 5-tuple NAT session key (ordered for deterministic `BTreeMap` storage).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct NatKey {
    /// IPv4 protocol (`IP_PROTO_UDP` or `IP_PROTO_TCP`).
    pub proto: u8,
    /// Guest IPv4 address.
    pub guest_ip: [u8; 4],
    /// Guest L4 source port.
    pub guest_port: u16,
    /// Remote destination IPv4 address.
    pub remote_ip: [u8; 4],
    /// Remote destination L4 port.
    pub remote_port: u16,
}

/// TCP NAT connection state tracked per active [`NatKey`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TcpNatState {
    /// Handshake complete; relaying data.
    Established,
    /// Peer or guest initiated graceful FIN close.
    Closing,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct UdpNatMeta {
    tx_packets: u64,
    rx_packets: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct TcpNatMeta {
    state: TcpNatState,
    host_seq: u32,
    guest_next_seq: u32,
}

#[derive(Serialize, Deserialize)]
struct SlirpSnapshot {
    config: SlirpConfig,
    guest_mac: [u8; 6],
    ip_id: u16,
    next_isn: u32,
    rx_queue: VecDeque<Vec<u8>>,
    udp_table: BTreeMap<NatKey, UdpNatMeta>,
    tcp_table: BTreeMap<NatKey, TcpNatMeta>,
}

/// Clean-room pure-Rust user-mode NAT/SLiRP L2 Ethernet bridge.
///
/// Responds to ARP (`10.0.2.2`/`10.0.2.3`), DHCP (`10.0.2.15`), and ICMP echo, and maintains
/// deterministic UDP/TCP NAT translation tables with optional non-blocking host `std::net` relay.
// PUBLIC-SDK: Pure-Rust user-mode NAT/SLiRP Ethernet bridge for full-system guests.
pub struct SlirpNatBridge {
    config: SlirpConfig,
    guest_mac: [u8; 6],
    ip_id: u16,
    next_isn: u32,
    rx_queue: VecDeque<Vec<u8>>,
    udp_table: BTreeMap<NatKey, UdpNatMeta>,
    tcp_table: BTreeMap<NatKey, TcpNatMeta>,
    #[cfg(not(target_arch = "wasm32"))]
    udp_sockets: BTreeMap<NatKey, std::net::UdpSocket>,
    #[cfg(not(target_arch = "wasm32"))]
    tcp_streams: BTreeMap<NatKey, std::net::TcpStream>,
}

impl core::fmt::Debug for SlirpNatBridge {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SlirpNatBridge")
            .field("gateway_ip", &self.config.gateway_ip)
            .field("guest_ip", &self.config.guest_ip)
            .field("udp_sessions", &self.udp_table.len())
            .field("tcp_sessions", &self.tcp_table.len())
            .finish()
    }
}

impl Default for SlirpNatBridge {
    fn default() -> Self {
        Self::new(SlirpConfig::default())
    }
}

impl SlirpNatBridge {
    /// Construct a [`SlirpNatBridge`] with `config`.
    #[must_use]
    pub fn new(config: SlirpConfig) -> Self {
        Self {
            config,
            guest_mac: ETH_BROADCAST_MAC,
            ip_id: 1,
            next_isn: 0x1000_0001,
            rx_queue: VecDeque::new(),
            udp_table: BTreeMap::new(),
            tcp_table: BTreeMap::new(),
            #[cfg(not(target_arch = "wasm32"))]
            udp_sockets: BTreeMap::new(),
            #[cfg(not(target_arch = "wasm32"))]
            tcp_streams: BTreeMap::new(),
        }
    }

    /// Borrow the active [`SlirpConfig`].
    #[must_use]
    pub const fn config(&self) -> &SlirpConfig {
        &self.config
    }

    /// Return the learned guest MAC address.
    #[must_use]
    pub const fn guest_mac(&self) -> [u8; 6] {
        self.guest_mac
    }

    /// Return the number of active UDP NAT entries.
    #[must_use]
    pub fn udp_session_count(&self) -> usize {
        self.udp_table.len()
    }

    /// Return the number of active TCP NAT entries.
    #[must_use]
    pub fn tcp_session_count(&self) -> usize {
        self.tcp_table.len()
    }

    /// Inject a synthetic remote UDP datagram reply for an active NAT session (for offline tests).
    pub fn inject_udp_reply(&mut self, key: NatKey, payload: &[u8]) -> bool {
        if payload.len() > MAX_UDP_PAYLOAD {
            return false;
        }
        let Some(meta) = self.udp_table.get_mut(&key) else {
            return false;
        };
        meta.rx_packets = meta.rx_packets.saturating_add(1);
        let frame = self.build_udp_frame(
            key.remote_ip,
            key.remote_port,
            key.guest_ip,
            key.guest_port,
            payload,
        );
        self.enqueue_rx(frame);
        true
    }

    /// Inject synthetic remote TCP payload bytes for an active established NAT session.
    pub fn inject_tcp_data(&mut self, key: NatKey, payload: &[u8]) -> bool {
        if payload.len() > MAX_TCP_FRAME_PAYLOAD {
            return false;
        }
        let Some(meta) = self.tcp_table.get_mut(&key) else {
            return false;
        };
        let (seq, ack) = (meta.host_seq, meta.guest_next_seq);
        meta.host_seq = meta.host_seq.wrapping_add(payload.len() as u32);
        let frame = self.build_tcp_frame(key, seq, ack, TCP_PSH | TCP_ACK, payload);
        self.enqueue_rx(frame);
        true
    }

    /// Serialize deterministic SLiRP state (config, MAC, NAT metadata, queued RX frames).
    pub fn snapshot_bytes(&self) -> Result<Vec<u8>, String> {
        let snap = SlirpSnapshot {
            config: self.config.clone(),
            guest_mac: self.guest_mac,
            ip_id: self.ip_id,
            next_isn: self.next_isn,
            rx_queue: self.rx_queue.clone(),
            udp_table: self.udp_table.clone(),
            tcp_table: self.tcp_table.clone(),
        };
        postcard::to_allocvec(&snap).map_err(|e| e.to_string())
    }

    /// Restore SLiRP state from bytes previously returned by [`Self::snapshot_bytes`].
    pub fn restore_bytes(&mut self, data: &[u8]) -> Result<(), String> {
        let (snap, trailing): (SlirpSnapshot, &[u8]) =
            postcard::take_from_bytes(data).map_err(|e| e.to_string())?;
        if !trailing.is_empty()
            || snap.rx_queue.len() > MAX_RX_FRAMES
            || snap.udp_table.len() > MAX_NAT_ENTRIES
            || snap.tcp_table.len() > MAX_NAT_ENTRIES
        {
            return Err("invalid SlirpNatBridge snapshot".to_string());
        }
        self.config = snap.config;
        self.guest_mac = snap.guest_mac;
        self.ip_id = snap.ip_id;
        self.next_isn = snap.next_isn;
        self.rx_queue = snap.rx_queue;
        self.udp_table = snap.udp_table;
        self.tcp_table = snap.tcp_table;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.udp_sockets.clear();
            self.tcp_streams.clear();
        }
        Ok(())
    }

    fn enqueue_rx(&mut self, frame: Vec<u8>) {
        if self.rx_queue.len() < MAX_RX_FRAMES && frame.len() <= MAX_ETH_FRAME_BYTES {
            self.rx_queue.push_back(frame);
        }
    }

    fn handle_arp(&mut self, src_mac: [u8; 6], payload: &[u8]) {
        if payload.len() < 28
            || be_u16(payload, 0) != 1
            || be_u16(payload, 2) != ETH_TYPE_IPV4
            || payload[4] != 6
            || payload[5] != 4
            || be_u16(payload, 6) != 1
        {
            return; // only reply to IPv4-over-Ethernet ARP Request
        }
        let sender_ip: [u8; 4] = payload[14..18].try_into().unwrap_or([0; 4]);
        let target_ip: [u8; 4] = payload[24..28].try_into().unwrap_or([0; 4]);
        if target_ip != self.config.gateway_ip && target_ip != self.config.dns_ip {
            return;
        }
        let mut frame = Vec::with_capacity(42);
        frame.extend_from_slice(&src_mac);
        frame.extend_from_slice(&self.config.gateway_mac);
        frame.extend_from_slice(&ETH_TYPE_ARP.to_be_bytes());
        frame.extend_from_slice(&[0, 1, 8, 0, 6, 4, 0, 2]); // Eth/IPv4/6/4/Reply
        frame.extend_from_slice(&self.config.gateway_mac);
        frame.extend_from_slice(&target_ip);
        frame.extend_from_slice(&src_mac);
        frame.extend_from_slice(&sender_ip);
        self.enqueue_rx(frame);
    }

    fn handle_ipv4(&mut self, payload: &[u8]) {
        if payload.len() < IPV4_MIN_HDR_LEN || (payload[0] >> 4) != 4 {
            return;
        }
        let ihl = usize::from(payload[0] & 0x0f) * 4;
        let total_len = usize::from(be_u16(payload, 2));
        if ihl < IPV4_MIN_HDR_LEN || total_len < ihl || total_len > payload.len() {
            return;
        }
        if ipv4_checksum(&payload[..ihl]) != 0 {
            return;
        }
        let proto = payload[9];
        let src_ip: [u8; 4] = payload[12..16].try_into().unwrap_or([0; 4]);
        let dst_ip: [u8; 4] = payload[16..20].try_into().unwrap_or([0; 4]);
        let l4 = &payload[ihl..total_len];
        match proto {
            IP_PROTO_ICMP => self.handle_icmp(src_ip, dst_ip, l4),
            IP_PROTO_UDP => self.handle_udp(src_ip, dst_ip, l4),
            IP_PROTO_TCP => self.handle_tcp(src_ip, dst_ip, l4),
            _ => {}
        }
    }

    fn handle_icmp(&mut self, src_ip: [u8; 4], dst_ip: [u8; 4], icmp: &[u8]) {
        if icmp.len() < 8 || icmp[0] != 8 || icmp[1] != 0 {
            return;
        }
        if ipv4_checksum(icmp) != 0 {
            return;
        }
        let mut reply = icmp.to_vec();
        reply[0] = 0; // Echo Reply
        reply[2] = 0;
        reply[3] = 0;
        let csum = ipv4_checksum(&reply);
        reply[2..4].copy_from_slice(&csum.to_be_bytes());
        let frame = self.build_ipv4_frame(dst_ip, src_ip, IP_PROTO_ICMP, &reply);
        self.enqueue_rx(frame);
    }

    fn handle_udp(&mut self, src_ip: [u8; 4], dst_ip: [u8; 4], udp: &[u8]) {
        if udp.len() < UDP_HDR_LEN {
            return;
        }
        let src_port = be_u16(udp, 0);
        let dst_port = be_u16(udp, 2);
        let udp_len = usize::from(be_u16(udp, 4));
        if udp_len < UDP_HDR_LEN || udp_len > udp.len() {
            return;
        }
        let data = &udp[UDP_HDR_LEN..udp_len];
        if src_port == 68 && dst_port == 67 {
            self.handle_dhcp(data);
            return;
        }
        let key = NatKey {
            proto: IP_PROTO_UDP,
            guest_ip: src_ip,
            guest_port: src_port,
            remote_ip: dst_ip,
            remote_port: dst_port,
        };
        if !self.udp_table.contains_key(&key) && self.udp_table.len() >= MAX_NAT_ENTRIES {
            return;
        }
        let entry = self.udp_table.entry(key).or_insert(UdpNatMeta {
            tx_packets: 0,
            rx_packets: 0,
        });
        entry.tx_packets = entry.tx_packets.saturating_add(1);

        #[cfg(not(target_arch = "wasm32"))]
        if self.config.allow_host_sockets {
            let sock = match self.udp_sockets.entry(key) {
                std::collections::btree_map::Entry::Occupied(o) => Some(o.into_mut()),
                std::collections::btree_map::Entry::Vacant(v) => {
                    match std::net::UdpSocket::bind("0.0.0.0:0") {
                        Ok(s) if s.set_nonblocking(true).is_ok() => Some(v.insert(s)),
                        Ok(_) | Err(_) => None, // HYGIENE: drop UDP packet if host socket unavailable
                    }
                }
            };
            if let Some(s) = sock {
                let dst = std::net::SocketAddrV4::new(std::net::Ipv4Addr::from(dst_ip), dst_port);
                if let Err(_err) = s.send_to(data, dst) {
                    self.udp_sockets.remove(&key);
                }
            }
            return;
        }
        if self.config.offline_echo {
            self.inject_udp_reply(key, data);
        }
    }

    fn handle_dhcp(&mut self, bootp: &[u8]) {
        if bootp.len() < 240 || bootp[0] != 1 || bootp[236..240] != DHCP_MAGIC {
            return;
        }
        let xid = &bootp[4..8];
        let chaddr = &bootp[28..34];
        let mut msg_type = 0u8;
        let mut idx = 240usize;
        while idx < bootp.len() {
            let opt = bootp[idx];
            if opt == 255 {
                break;
            }
            if opt == 0 {
                idx += 1;
                continue;
            }
            if idx + 1 >= bootp.len() {
                break;
            }
            let len = usize::from(bootp[idx + 1]);
            if opt == 53 && len >= 1 && idx + 2 < bootp.len() {
                msg_type = bootp[idx + 2];
                break;
            }
            idx = idx.saturating_add(2 + len);
        }
        let reply_type = match msg_type {
            DHCP_DISCOVER => DHCP_OFFER,
            DHCP_REQUEST => DHCP_ACK,
            _ => return,
        };
        let mut resp = vec![0u8; 240];
        resp[0] = 2; // BOOTREPLY
        resp[1] = 1; // Ethernet
        resp[2] = 6; // MAC len
        resp[4..8].copy_from_slice(xid);
        resp[16..20].copy_from_slice(&self.config.guest_ip);
        resp[20..24].copy_from_slice(&self.config.gateway_ip);
        resp[28..34].copy_from_slice(chaddr);
        resp[236..240].copy_from_slice(&DHCP_MAGIC);
        resp.extend_from_slice(&[53, 1, reply_type]); // DHCP Message Type
        resp.extend_from_slice(&[54, 4]);
        resp.extend_from_slice(&self.config.gateway_ip); // Server ID
        resp.extend_from_slice(&[51, 4]);
        resp.extend_from_slice(&86_400u32.to_be_bytes()); // Lease time
        resp.extend_from_slice(&[1, 4]);
        resp.extend_from_slice(&self.config.subnet_mask); // Subnet mask
        resp.extend_from_slice(&[3, 4]);
        resp.extend_from_slice(&self.config.gateway_ip); // Router
        resp.extend_from_slice(&[6, 4]);
        resp.extend_from_slice(&self.config.dns_ip); // DNS
        resp.push(255); // End
        let frame =
            self.build_udp_frame(self.config.gateway_ip, 67, [255, 255, 255, 255], 68, &resp);
        self.enqueue_rx(frame);
    }

    fn handle_tcp(&mut self, src_ip: [u8; 4], dst_ip: [u8; 4], tcp: &[u8]) {
        if tcp.len() < TCP_MIN_HDR_LEN {
            return;
        }
        let data_off = usize::from(tcp[12] >> 4) * 4;
        if data_off < TCP_MIN_HDR_LEN || data_off > tcp.len() {
            return;
        }
        let key = NatKey {
            proto: IP_PROTO_TCP,
            guest_ip: src_ip,
            guest_port: be_u16(tcp, 0),
            remote_ip: dst_ip,
            remote_port: be_u16(tcp, 2),
        };
        let seq = be_u32(tcp, 4);
        let flags = tcp[13];
        let payload = &tcp[data_off..];

        if (flags & TCP_RST) != 0 {
            self.tcp_table.remove(&key);
            #[cfg(not(target_arch = "wasm32"))]
            {
                self.tcp_streams.remove(&key);
            }
            return;
        }

        if (flags & TCP_SYN) != 0 && (flags & TCP_ACK) == 0 {
            if !self.tcp_table.contains_key(&key) && self.tcp_table.len() >= MAX_NAT_ENTRIES {
                let rst = self.build_tcp_frame(key, 0, seq.wrapping_add(1), TCP_RST | TCP_ACK, &[]);
                self.enqueue_rx(rst);
                return;
            }
            #[cfg(not(target_arch = "wasm32"))]
            if self.config.allow_host_sockets {
                let addr =
                    std::net::SocketAddrV4::new(std::net::Ipv4Addr::from(dst_ip), key.remote_port);
                let Ok(stream) = std::net::TcpStream::connect(addr) else {
                    let rst =
                        self.build_tcp_frame(key, 0, seq.wrapping_add(1), TCP_RST | TCP_ACK, &[]);
                    self.enqueue_rx(rst);
                    return;
                };
                if stream.set_nonblocking(true).is_err() {
                    let rst =
                        self.build_tcp_frame(key, 0, seq.wrapping_add(1), TCP_RST | TCP_ACK, &[]);
                    self.enqueue_rx(rst);
                    return;
                }
                self.tcp_streams.insert(key, stream);
            }
            let isn = self.next_isn;
            self.next_isn = self.next_isn.wrapping_add(0x1_0001);
            let guest_next = seq.wrapping_add(1);
            self.tcp_table.insert(
                key,
                TcpNatMeta {
                    state: TcpNatState::Established,
                    host_seq: isn.wrapping_add(1),
                    guest_next_seq: guest_next,
                },
            );
            let syn_ack = self.build_tcp_frame(key, isn, guest_next, TCP_SYN | TCP_ACK, &[]);
            self.enqueue_rx(syn_ack);
            return;
        }

        let Some(meta) = self.tcp_table.get_mut(&key) else {
            return;
        };
        if !payload.is_empty() {
            meta.guest_next_seq = seq.wrapping_add(payload.len() as u32);
            let (hseq, gack) = (meta.host_seq, meta.guest_next_seq);
            #[cfg(not(target_arch = "wasm32"))]
            let mut drop_stream = false;
            #[cfg(not(target_arch = "wasm32"))]
            if self.config.allow_host_sockets
                && let Some(stream) = self.tcp_streams.get_mut(&key)
            {
                use std::io::Write;
                if let Err(_err) = stream.write_all(payload) {
                    drop_stream = true;
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            if drop_stream {
                self.tcp_streams.remove(&key);
            }
            let ack = self.build_tcp_frame(key, hseq, gack, TCP_ACK, &[]);
            self.enqueue_rx(ack);
            if !self.config.allow_host_sockets && self.config.offline_echo {
                self.inject_tcp_data(key, payload);
            }
        }
        if (flags & TCP_FIN) != 0
            && let Some(meta) = self.tcp_table.get_mut(&key)
        {
            meta.state = TcpNatState::Closing;
            meta.guest_next_seq = meta.guest_next_seq.wrapping_add(1);
            let (hseq, gack) = (meta.host_seq, meta.guest_next_seq);
            meta.host_seq = meta.host_seq.wrapping_add(1);
            let fin_ack = self.build_tcp_frame(key, hseq, gack, TCP_FIN | TCP_ACK, &[]);
            self.enqueue_rx(fin_ack);
            self.tcp_table.remove(&key);
            #[cfg(not(target_arch = "wasm32"))]
            {
                self.tcp_streams.remove(&key);
            }
        }
    }

    fn build_ipv4_frame(
        &mut self,
        src_ip: [u8; 4],
        dst_ip: [u8; 4],
        proto: u8,
        l4: &[u8],
    ) -> Vec<u8> {
        let total_len = (IPV4_MIN_HDR_LEN + l4.len()) as u16;
        let id = self.ip_id;
        self.ip_id = self.ip_id.wrapping_add(1);
        let mut ip = [0u8; IPV4_MIN_HDR_LEN];
        ip[0] = 0x45;
        ip[2..4].copy_from_slice(&total_len.to_be_bytes());
        ip[4..6].copy_from_slice(&id.to_be_bytes());
        ip[8] = 64; // TTL
        ip[9] = proto;
        ip[12..16].copy_from_slice(&src_ip);
        ip[16..20].copy_from_slice(&dst_ip);
        let csum = ipv4_checksum(&ip);
        ip[10..12].copy_from_slice(&csum.to_be_bytes());
        let mut frame = Vec::with_capacity(ETH_HDR_LEN + IPV4_MIN_HDR_LEN + l4.len());
        frame.extend_from_slice(&self.guest_mac);
        frame.extend_from_slice(&self.config.gateway_mac);
        frame.extend_from_slice(&ETH_TYPE_IPV4.to_be_bytes());
        frame.extend_from_slice(&ip);
        frame.extend_from_slice(l4);
        frame
    }

    fn build_udp_frame(
        &mut self,
        src_ip: [u8; 4],
        src_port: u16,
        dst_ip: [u8; 4],
        dst_port: u16,
        payload: &[u8],
    ) -> Vec<u8> {
        let udp_len = (UDP_HDR_LEN + payload.len()) as u16;
        let mut seg = Vec::with_capacity(usize::from(udp_len));
        seg.extend_from_slice(&src_port.to_be_bytes());
        seg.extend_from_slice(&dst_port.to_be_bytes());
        seg.extend_from_slice(&udp_len.to_be_bytes());
        seg.extend_from_slice(&[0, 0]);
        seg.extend_from_slice(payload);
        let csum = transport_checksum(src_ip, dst_ip, IP_PROTO_UDP, &seg);
        seg[6..8].copy_from_slice(&csum.to_be_bytes());
        self.build_ipv4_frame(src_ip, dst_ip, IP_PROTO_UDP, &seg)
    }

    fn build_tcp_frame(
        &mut self,
        key: NatKey,
        seq: u32,
        ack: u32,
        flags: u8,
        payload: &[u8],
    ) -> Vec<u8> {
        let mut seg = Vec::with_capacity(TCP_MIN_HDR_LEN + payload.len());
        seg.extend_from_slice(&key.remote_port.to_be_bytes());
        seg.extend_from_slice(&key.guest_port.to_be_bytes());
        seg.extend_from_slice(&seq.to_be_bytes());
        seg.extend_from_slice(&ack.to_be_bytes());
        seg.push(5 << 4); // data offset = 20 bytes
        seg.push(flags);
        seg.extend_from_slice(&65_535u16.to_be_bytes());
        seg.extend_from_slice(&[0, 0, 0, 0]); // checksum + urgent ptr
        seg.extend_from_slice(payload);
        let csum = transport_checksum(key.remote_ip, key.guest_ip, IP_PROTO_TCP, &seg);
        seg[16..18].copy_from_slice(&csum.to_be_bytes());
        self.build_ipv4_frame(key.remote_ip, key.guest_ip, IP_PROTO_TCP, &seg)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn poll_host_sockets(&mut self) {
        if !self.config.allow_host_sockets {
            return;
        }
        let mut udp_ready = Vec::new();
        let mut buf = [0u8; 4096];
        for (&key, sock) in &self.udp_sockets {
            if let Ok((n, _)) = sock.recv_from(&mut buf) {
                udp_ready.push((key, buf[..n].to_vec()));
            }
        }
        for (key, data) in udp_ready {
            self.inject_udp_reply(key, &data);
        }

        let mut tcp_ready = Vec::new();
        let mut tcp_closed = Vec::new();
        for (&key, stream) in &mut self.tcp_streams {
            use std::io::Read;
            let mut tbuf = [0u8; MAX_TCP_PAYLOAD];
            match stream.read(&mut tbuf) {
                Ok(0) => tcp_closed.push(key),
                Ok(n) => tcp_ready.push((key, tbuf[..n].to_vec())),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
                Err(_err) => tcp_closed.push(key),
            }
        }
        for (key, data) in tcp_ready {
            self.inject_tcp_data(key, &data);
        }
        for key in tcp_closed {
            self.tcp_streams.remove(&key);
            if let Some(meta) = self.tcp_table.remove(&key) {
                let fin = self.build_tcp_frame(
                    key,
                    meta.host_seq,
                    meta.guest_next_seq,
                    TCP_FIN | TCP_ACK,
                    &[],
                );
                self.enqueue_rx(fin);
            }
        }
    }
}

impl HostNetBackend for SlirpNatBridge {
    fn send_guest_frame(&mut self, frame: &[u8]) -> Result<(), String> {
        if frame.len() < ETH_HDR_LEN || frame.len() > MAX_ETH_FRAME_BYTES {
            return Err(format!("invalid Ethernet frame length {}", frame.len()));
        }
        let src_mac: [u8; 6] = frame[6..12].try_into().unwrap_or([0; 6]);
        if (src_mac[0] & 1) == 0 && src_mac != [0; 6] {
            self.guest_mac = src_mac;
        }
        let ethertype = be_u16(frame, 12);
        match ethertype {
            ETH_TYPE_ARP => self.handle_arp(src_mac, &frame[ETH_HDR_LEN..]),
            ETH_TYPE_IPV4 => self.handle_ipv4(&frame[ETH_HDR_LEN..]),
            _ => {}
        }
        Ok(())
    }

    fn poll_rx_frames(&mut self) -> Result<Vec<Vec<u8>>, String> {
        #[cfg(not(target_arch = "wasm32"))]
        self.poll_host_sockets();
        Ok(self.rx_queue.drain(..).collect())
    }
}

/// Safe frame-oriented I/O trait backing [`TapNetBackend`] (zero `unsafe`).
pub trait TapFrameIo: Send + Sync {
    /// Attempt to read one L2 Ethernet frame into `buf`.
    /// Returns `Ok(0)` when no frame is currently available (non-blocking).
    fn read_frame(&mut self, buf: &mut [u8]) -> Result<usize, String>;
    /// Write one raw L2 Ethernet frame to the TAP endpoint.
    fn write_frame(&mut self, frame: &[u8]) -> Result<usize, String>;
}

/// Deterministic `wasm32`-clean in-memory TAP I/O channel for tests and virtual harnesses.
// PUBLIC-SDK: In-memory TAP frame channel for deterministic virtual networking.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InMemoryTapIo {
    /// Frames queued from host to guest.
    pub host_rx: VecDeque<Vec<u8>>,
    /// Frames captured from guest to host.
    pub host_tx: VecDeque<Vec<u8>>,
}

impl TapFrameIo for InMemoryTapIo {
    fn read_frame(&mut self, buf: &mut [u8]) -> Result<usize, String> {
        let Some(frame) = self.host_rx.pop_front() else {
            return Ok(0);
        };
        if frame.len() > buf.len() {
            return Err("TAP frame exceeds receive buffer".to_string());
        }
        buf[..frame.len()].copy_from_slice(&frame);
        Ok(frame.len())
    }

    fn write_frame(&mut self, frame: &[u8]) -> Result<usize, String> {
        self.host_tx.push_back(frame.to_vec());
        Ok(frame.len())
    }
}

/// Safe pre-opened file TAP adapter (`not(target_arch = "wasm32")`, zero `unsafe`).
///
/// Wraps a pre-opened non-blocking TAP file descriptor (e.g. opened & configured by an external
/// launcher) and transfers raw Ethernet frames via `std::io::{Read, Write}`.
// PUBLIC-SDK: Safe pre-opened Linux TAP file adapter without unsafe code.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub struct FileTapIo {
    file: std::fs::File,
}

#[cfg(not(target_arch = "wasm32"))]
impl FileTapIo {
    /// Wrap a pre-opened [`std::fs::File`] representing a configured TAP interface.
    #[must_use]
    pub const fn from_file(file: std::fs::File) -> Self {
        Self { file }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl TapFrameIo for FileTapIo {
    fn read_frame(&mut self, buf: &mut [u8]) -> Result<usize, String> {
        use std::io::Read;
        match self.file.read(buf) {
            Ok(n) => Ok(n),
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => Ok(0),
            Err(e) => Err(e.to_string()),
        }
    }

    fn write_frame(&mut self, frame: &[u8]) -> Result<usize, String> {
        use std::io::Write;
        self.file.write(frame).map_err(|e| e.to_string())
    }
}

/// Safe L2 TAP network backend wrapping any [`TapFrameIo`] (pre-opened TAP file or in-memory).
// PUBLIC-SDK: Safe TAP host network backend adapter for VirtioNet.
#[derive(Debug)]
pub struct TapNetBackend<T: TapFrameIo> {
    io: T,
    tx_frames: u64,
    rx_frames: u64,
    max_batch: usize,
}

impl<T: TapFrameIo> TapNetBackend<T> {
    /// Wrap a [`TapFrameIo`] implementation in a [`TapNetBackend`].
    #[must_use]
    pub const fn new(io: T) -> Self {
        Self {
            io,
            tx_frames: 0,
            rx_frames: 0,
            max_batch: 64,
        }
    }

    /// Borrow the underlying [`TapFrameIo`].
    #[must_use]
    pub const fn io(&self) -> &T {
        &self.io
    }

    /// Mutably borrow the underlying [`TapFrameIo`].
    pub const fn io_mut(&mut self) -> &mut T {
        &mut self.io
    }

    /// Return total frames transmitted from guest to TAP.
    #[must_use]
    pub const fn tx_frames(&self) -> u64 {
        self.tx_frames
    }

    /// Return total frames received from TAP for guest.
    #[must_use]
    pub const fn rx_frames(&self) -> u64 {
        self.rx_frames
    }
}

impl<T: TapFrameIo> HostNetBackend for TapNetBackend<T> {
    fn send_guest_frame(&mut self, frame: &[u8]) -> Result<(), String> {
        if frame.len() < ETH_HDR_LEN || frame.len() > MAX_ETH_FRAME_BYTES {
            return Err(format!("invalid TAP frame length {}", frame.len()));
        }
        let _written = self.io.write_frame(frame)?;
        self.tx_frames = self.tx_frames.saturating_add(1);
        Ok(())
    }

    fn poll_rx_frames(&mut self) -> Result<Vec<Vec<u8>>, String> {
        let mut out = Vec::new();
        let mut scratch = vec![0u8; MAX_ETH_FRAME_BYTES];
        for _ in 0..self.max_batch {
            let n = self.io.read_frame(&mut scratch)?;
            if n == 0 {
                break;
            }
            if n > scratch.len() {
                return Err(format!("TAP read {n} exceeds buffer {}", scratch.len()));
            }
            if n >= ETH_HDR_LEN {
                out.push(scratch[..n].to_vec());
                self.rx_frames = self.rx_frames.saturating_add(1);
            }
        }
        Ok(out)
    }
}

fn be_u16(b: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([b[off], b[off + 1]])
}

fn be_u32(b: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

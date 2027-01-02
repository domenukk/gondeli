// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room VirtIO 1.x socket device (`virtio-vsock`, device ID `19`).
//!
//! Implements the 3-queue transport (RX=0, TX=1, Event=2), 44-byte `virtio_vsock_hdr`,
//! full stream state machine with credit-based flow control, a `wasm32`-clean
//! [`LoopbackVsockBackend`], and an opt-in non-blocking TCP/Unix host forwarder
//! ([`HostSocketVsockBackend`], gated behind `not(target_arch = "wasm32")`).

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::bus::BusError;
use crate::mmu::PhysMem;
use crate::periph::virtio::{VIRTIO_F_VERSION_1, VirtioDevice, VirtqChain};

/// VirtIO device ID for socket transport (`virtio-vsock`).
pub const VIRTIO_DEV_VSOCK: u32 = 19;
/// VirtIO specification alias for `VIRTIO_DEV_VSOCK` (`19`).
// PUBLIC-SDK: VirtIO 1.x specification device ID alias for vsock.
pub const VIRTIO_ID_VSOCK: u32 = VIRTIO_DEV_VSOCK;

/// Virtqueue index 0: host-to-guest receive queue (`rx`).
pub const VSOCK_QUEUE_RX: usize = 0;
/// Virtqueue index 1: guest-to-host transmit queue (`tx`).
pub const VSOCK_QUEUE_TX: usize = 1;
/// Virtqueue index 2: host-to-guest event queue (`event`).
pub const VSOCK_QUEUE_EVENT: usize = 2;

/// Well-known CID reserved for the hypervisor (`0`).
// PUBLIC-SDK: VirtIO vsock hypervisor CID constant.
pub const VSOCK_CID_HYPERVISOR: u64 = 0;
/// Well-known CID for local loopback (`1`).
// PUBLIC-SDK: VirtIO vsock loopback CID constant.
pub const VSOCK_CID_LOCAL: u64 = 1;
/// Well-known CID identifying the host (`2`).
pub const VSOCK_CID_HOST: u64 = 2;
/// Default guest Context ID (`3`).
pub const DEFAULT_VSOCK_GUEST_CID: u64 = 3;

/// Size in bytes of the little-endian `virtio_vsock_hdr` wire header (`44`).
pub const VIRTIO_VSOCK_HDR_LEN: usize = 44;
/// Size in bytes of one `virtio_vsock_event` wire payload (`4`).
pub const VIRTIO_VSOCK_EVENT_LEN: usize = 4;

/// Socket type: connection-oriented stream (`VIRTIO_VSOCK_TYPE_STREAM`).
pub const VIRTIO_VSOCK_TYPE_STREAM: u16 = 1;
/// Packet operation: invalid (`0`).
// PUBLIC-SDK: VirtIO vsock invalid opcode constant.
pub const VIRTIO_VSOCK_OP_INVALID: u16 = 0;
/// Packet operation: connection request (`1`).
pub const VIRTIO_VSOCK_OP_REQUEST: u16 = 1;
/// Packet operation: connection accepted (`2`).
pub const VIRTIO_VSOCK_OP_RESPONSE: u16 = 2;
/// Packet operation: connection reset (`3`).
pub const VIRTIO_VSOCK_OP_RST: u16 = 3;
/// Packet operation: half/full shutdown (`4`).
pub const VIRTIO_VSOCK_OP_SHUTDOWN: u16 = 4;
/// Packet operation: stream payload data (`5`).
pub const VIRTIO_VSOCK_OP_RW: u16 = 5;
/// Packet operation: credit update (`6`).
pub const VIRTIO_VSOCK_OP_CREDIT_UPDATE: u16 = 6;
/// Packet operation: credit request (`7`).
pub const VIRTIO_VSOCK_OP_CREDIT_REQUEST: u16 = 7;

/// Shutdown flag bit 0: sender will not receive further data.
pub const VIRTIO_VSOCK_SHUTDOWN_RCV: u32 = 1 << 0;
/// Shutdown flag bit 1: sender will not send further data.
pub const VIRTIO_VSOCK_SHUTDOWN_SEND: u32 = 1 << 1;
/// Event queue ID: transport reset (`VIRTIO_VSOCK_EVENT_TRANSPORT_RESET`).
pub const VIRTIO_VSOCK_EVENT_TRANSPORT_RESET: u32 = 0;

/// Default per-connection receive window advertised by the host (`64 KiB`).
pub const DEFAULT_VSOCK_BUF_ALLOC: u32 = 65_536;
/// Maximum payload bytes carried in a single vsock packet (`64 KiB`).
pub const MAX_VSOCK_PAYLOAD: usize = 65_536;

const MAX_VSOCK_CONNS: usize = 1024;
const MAX_VSOCK_QUEUED_PKTS: usize = 1024;
const MAX_VSOCK_EVENTS: usize = 64;
const MAX_VSOCK_PENDING_BYTES: usize = 256 * 1024;
const DEFAULT_VSOCK_RX_CHUNK: usize = 4096;

/// Standard 44-byte `virtio_vsock_hdr` (VirtIO 1.x §5.10.6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtioVsockHdr {
    /// Source Context ID.
    pub src_cid: u64,
    /// Destination Context ID.
    pub dst_cid: u64,
    /// Source port number.
    pub src_port: u32,
    /// Destination port number.
    pub dst_port: u32,
    /// Payload byte length following this header.
    pub len: u32,
    /// Socket type (`VIRTIO_VSOCK_TYPE_STREAM`).
    pub kind: u16,
    /// Operation code (`VIRTIO_VSOCK_OP_*`).
    pub op: u16,
    /// Operation-specific flags (e.g. `VIRTIO_VSOCK_SHUTDOWN_*`).
    pub flags: u32,
    /// Sender receive buffer capacity in bytes.
    pub buf_alloc: u32,
    /// Free-running count of bytes forwarded/consumed by sender.
    pub fwd_cnt: u32,
}

impl VirtioVsockHdr {
    /// Encode into 44 little-endian wire bytes.
    #[must_use]
    pub fn to_le_bytes(self) -> [u8; VIRTIO_VSOCK_HDR_LEN] {
        let mut out = [0u8; VIRTIO_VSOCK_HDR_LEN];
        out[0..8].copy_from_slice(&self.src_cid.to_le_bytes());
        out[8..16].copy_from_slice(&self.dst_cid.to_le_bytes());
        out[16..20].copy_from_slice(&self.src_port.to_le_bytes());
        out[20..24].copy_from_slice(&self.dst_port.to_le_bytes());
        out[24..28].copy_from_slice(&self.len.to_le_bytes());
        out[28..30].copy_from_slice(&self.kind.to_le_bytes());
        out[30..32].copy_from_slice(&self.op.to_le_bytes());
        out[32..36].copy_from_slice(&self.flags.to_le_bytes());
        out[36..40].copy_from_slice(&self.buf_alloc.to_le_bytes());
        out[40..44].copy_from_slice(&self.fwd_cnt.to_le_bytes());
        out
    }

    /// Decode from 44 little-endian wire bytes.
    #[must_use]
    pub fn from_le_bytes(raw: &[u8; VIRTIO_VSOCK_HDR_LEN]) -> Self {
        Self {
            src_cid: u64::from_le_bytes(raw[0..8].try_into().unwrap_or([0; 8])),
            dst_cid: u64::from_le_bytes(raw[8..16].try_into().unwrap_or([0; 8])),
            src_port: u32::from_le_bytes(raw[16..20].try_into().unwrap_or([0; 4])),
            dst_port: u32::from_le_bytes(raw[20..24].try_into().unwrap_or([0; 4])),
            len: u32::from_le_bytes(raw[24..28].try_into().unwrap_or([0; 4])),
            kind: u16::from_le_bytes([raw[28], raw[29]]),
            op: u16::from_le_bytes([raw[30], raw[31]]),
            flags: u32::from_le_bytes(raw[32..36].try_into().unwrap_or([0; 4])),
            buf_alloc: u32::from_le_bytes(raw[36..40].try_into().unwrap_or([0; 4])),
            fwd_cnt: u32::from_le_bytes(raw[40..44].try_into().unwrap_or([0; 4])),
        }
    }
}

/// Complete vsock packet (44-byte header + optional payload).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtioVsockPacket {
    /// Wire header.
    pub hdr: VirtioVsockHdr,
    /// Optional stream payload bytes (`payload.len() == hdr.len`).
    pub payload: Vec<u8>,
}

impl VirtioVsockPacket {
    /// Encode header and payload into a contiguous wire buffer.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(VIRTIO_VSOCK_HDR_LEN + self.payload.len());
        out.extend_from_slice(&self.hdr.to_le_bytes());
        out.extend_from_slice(&self.payload);
        out
    }

    /// Decode a wire buffer into a [`VirtioVsockPacket`].
    #[must_use]
    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < VIRTIO_VSOCK_HDR_LEN {
            return None;
        }
        let mut hdr_arr = [0u8; VIRTIO_VSOCK_HDR_LEN];
        hdr_arr.copy_from_slice(&raw[..VIRTIO_VSOCK_HDR_LEN]);
        let hdr = VirtioVsockHdr::from_le_bytes(&hdr_arr);
        let len = hdr.len as usize;
        if len > MAX_VSOCK_PAYLOAD || raw.len() < VIRTIO_VSOCK_HDR_LEN + len {
            return None;
        }
        Some(Self {
            hdr,
            payload: raw[VIRTIO_VSOCK_HDR_LEN..VIRTIO_VSOCK_HDR_LEN + len].to_vec(),
        })
    }
}

/// Unique key identifying one vsock stream between guest and host.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct VsockConnKey {
    /// Guest-side local port.
    pub guest_port: u32,
    /// Host/peer Context ID (usually [`VSOCK_CID_HOST`]).
    pub host_cid: u64,
    /// Host-side service port.
    pub host_port: u32,
}

/// Stream lifecycle state for one active vsock connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VsockConnState {
    /// Host initiated `REQUEST` and is awaiting guest `RESPONSE`.
    Connecting,
    /// Bidirectional stream established.
    Established,
    /// Half-closed via `SHUTDOWN`.
    Closing,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct VsockConn {
    state: VsockConnState,
    peer_buf_alloc: u32,
    peer_fwd_cnt: u32,
    tx_cnt: u32,
    local_buf_alloc: u32,
    local_fwd_cnt: u32,
    guest_shutdown: u32,
    host_shutdown: u32,
    pending_to_guest: VecDeque<u8>,
}

impl VsockConn {
    fn new(state: VsockConnState, peer_buf_alloc: u32, peer_fwd_cnt: u32) -> Self {
        Self {
            state,
            peer_buf_alloc,
            peer_fwd_cnt,
            tx_cnt: 0,
            local_buf_alloc: DEFAULT_VSOCK_BUF_ALLOC,
            local_fwd_cnt: 0,
            guest_shutdown: 0,
            host_shutdown: 0,
            pending_to_guest: VecDeque::new(),
        }
    }

    fn peer_credit_avail(&self) -> usize {
        let inflight = self.tx_cnt.wrapping_sub(self.peer_fwd_cnt);
        self.peer_buf_alloc.saturating_sub(inflight) as usize
    }
}

/// Pluggable host-side service backend attached to [`VirtioVsock`].
pub trait VsockHostBackend: Send + Sync + Any {
    /// Decide whether to accept a new guest-initiated stream `conn`.
    fn on_connect(&mut self, conn: VsockConnKey) -> bool;
    /// Deliver bytes transmitted by the guest on `conn`.
    fn on_guest_data(&mut self, conn: VsockConnKey, data: &[u8]);
    /// Handle guest `SHUTDOWN` with `flags` (`VIRTIO_VSOCK_SHUTDOWN_*`).
    fn on_shutdown(&mut self, conn: VsockConnKey, flags: u32);
    /// Handle connection reset / teardown.
    fn on_reset(&mut self, conn: VsockConnKey);
    /// Poll up to `max_bytes` of host-to-guest payload data ready for `conn`.
    fn poll_host_data(&mut self, conn: VsockConnKey, max_bytes: usize) -> Vec<u8>;
    /// Return `true` when the host peer has closed its write half for `conn`.
    fn poll_host_closed(&mut self, conn: VsockConnKey) -> bool;
    /// Reset backend runtime state.
    fn reset(&mut self);
    /// Upcast to `&dyn Any`.
    fn as_any(&self) -> &dyn Any;
    /// Upcast to `&mut dyn Any`.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Built-in service behavior for one host port on [`LoopbackVsockBackend`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoopbackVsockService {
    /// Echo every byte received from the guest back to the guest.
    Echo,
    /// Accept and discard guest bytes (still recorded in the inbox).
    Sink,
    /// Send a fixed banner/reply upon connect and accept further writes.
    FixedReply(Vec<u8>),
    /// Manual channel driven explicitly by host test code.
    Manual,
}

#[derive(Clone, Debug, Default)]
struct LoopbackChannel {
    from_guest: Vec<u8>,
    to_guest: VecDeque<u8>,
    closed: bool,
    guest_shutdown: u32,
}

/// Deterministic `wasm32`-clean in-process vsock backend for loopback services and tests.
#[derive(Clone, Debug, Default)]
pub struct LoopbackVsockBackend {
    services: BTreeMap<u32, LoopbackVsockService>,
    channels: BTreeMap<VsockConnKey, LoopbackChannel>,
}

impl LoopbackVsockBackend {
    /// Create an empty [`LoopbackVsockBackend`] (no ports listening until registered).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a [`LoopbackVsockBackend`] with an echo service registered on `echo_port`.
    #[must_use]
    pub fn with_echo_port(echo_port: u32) -> Self {
        let mut backend = Self::new();
        backend.register_service(echo_port, LoopbackVsockService::Echo);
        backend
    }

    /// Register a service handler on host `port`.
    pub fn register_service(&mut self, port: u32, service: LoopbackVsockService) {
        let _prev = self.services.insert(port, service);
    }

    /// Push host-to-guest bytes into `conn`'s outbound buffer.
    pub fn push_host_data(&mut self, conn: VsockConnKey, data: &[u8]) {
        let ch = self.channels.entry(conn).or_default();
        for &b in data {
            if ch.to_guest.len() >= MAX_VSOCK_PENDING_BYTES {
                break;
            }
            ch.to_guest.push_back(b);
        }
    }

    /// Drain all bytes received from the guest on `conn`.
    pub fn drain_guest_data(&mut self, conn: VsockConnKey) -> Vec<u8> {
        self.channels
            .get_mut(&conn)
            .map(|c| core::mem::take(&mut c.from_guest))
            .unwrap_or_default()
    }

    /// Mark the host side of `conn` closed (triggering host `SHUTDOWN`/`RST` on next poll).
    pub fn close_host(&mut self, conn: VsockConnKey) {
        if let Some(ch) = self.channels.get_mut(&conn) {
            ch.closed = true;
        }
    }
}

impl VsockHostBackend for LoopbackVsockBackend {
    fn on_connect(&mut self, conn: VsockConnKey) -> bool {
        let Some(svc) = self.services.get(&conn.host_port).cloned() else {
            return false;
        };
        let mut ch = LoopbackChannel::default();
        if let LoopbackVsockService::FixedReply(banner) = svc {
            ch.to_guest.extend(banner);
        }
        let _prev = self.channels.insert(conn, ch);
        true
    }

    fn on_guest_data(&mut self, conn: VsockConnKey, data: &[u8]) {
        let is_echo = matches!(
            self.services.get(&conn.host_port),
            Some(LoopbackVsockService::Echo)
        );
        let ch = self.channels.entry(conn).or_default();
        if ch.from_guest.len().saturating_add(data.len()) <= MAX_VSOCK_PENDING_BYTES {
            ch.from_guest.extend_from_slice(data);
        }
        if is_echo {
            for &b in data {
                if ch.to_guest.len() >= MAX_VSOCK_PENDING_BYTES {
                    break;
                }
                ch.to_guest.push_back(b);
            }
        }
    }

    fn on_shutdown(&mut self, conn: VsockConnKey, flags: u32) {
        if let Some(ch) = self.channels.get_mut(&conn) {
            ch.guest_shutdown |= flags;
        }
    }

    fn on_reset(&mut self, conn: VsockConnKey) {
        let _removed = self.channels.remove(&conn);
    }

    fn poll_host_data(&mut self, conn: VsockConnKey, max_bytes: usize) -> Vec<u8> {
        let Some(ch) = self.channels.get_mut(&conn) else {
            return Vec::new();
        };
        let n = max_bytes.min(ch.to_guest.len());
        ch.to_guest.drain(..n).collect()
    }

    fn poll_host_closed(&mut self, conn: VsockConnKey) -> bool {
        self.channels
            .get(&conn)
            .is_some_and(|c| c.closed && c.to_guest.is_empty())
    }

    fn reset(&mut self) {
        self.channels.clear();
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Opt-in host TCP / Unix-domain-socket forwarder target (`not(target_arch = "wasm32")`).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VsockForwardTarget {
    /// Forward guest connections to a host TCP socket address.
    Tcp(std::net::SocketAddr),
    /// Forward guest connections to a host Unix-domain stream socket path.
    #[cfg(unix)]
    Unix(std::path::PathBuf),
}

#[cfg(not(target_arch = "wasm32"))]
enum HostStream {
    Tcp(std::net::TcpStream),
    #[cfg(unix)]
    Unix(std::os::unix::net::UnixStream),
}

#[cfg(not(target_arch = "wasm32"))]
impl HostStream {
    fn write_all_nb(&mut self, data: &[u8]) -> std::io::Result<()> {
        use std::io::Write;
        match self {
            Self::Tcp(s) => s.write_all(data),
            #[cfg(unix)]
            Self::Unix(s) => s.write_all(data),
        }
    }

    fn read_nb(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        use std::io::Read;
        match self {
            Self::Tcp(s) => s.read(buf),
            #[cfg(unix)]
            Self::Unix(s) => s.read(buf),
        }
    }

    fn shutdown_both(&mut self) {
        use std::net::Shutdown;
        match self {
            Self::Tcp(s) => {
                // HYGIENE: best-effort socket teardown during vsock connection reset/close.
                let _ = s.shutdown(Shutdown::Both);
            }
            #[cfg(unix)]
            Self::Unix(s) => {
                // HYGIENE: best-effort socket teardown during vsock connection reset/close.
                let _ = s.shutdown(Shutdown::Both);
            }
        }
    }
}

/// Opt-in host TCP / Unix-socket forwarding backend for [`VirtioVsock`].
///
/// Only forwards ports explicitly registered via [`Self::register_tcp`] or [`Self::register_unix`];
/// unregistered ports are refused (`RST`). Uses non-blocking host sockets and 100% safe Rust.
// PUBLIC-SDK: Opt-in host TCP/Unix socket forwarding backend for VirtioVsock.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub struct HostSocketVsockBackend {
    routes: BTreeMap<u32, VsockForwardTarget>,
    streams: BTreeMap<VsockConnKey, (HostStream, bool)>,
}

#[cfg(not(target_arch = "wasm32"))]
impl core::fmt::Debug for HostSocketVsockBackend {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HostSocketVsockBackend")
            .field("routes", &self.routes.len())
            .field("active_streams", &self.streams.len())
            .finish()
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl HostSocketVsockBackend {
    /// Construct an empty host-socket forwarder (no ports forwarded by default).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Forward connections targeting host vsock `port` to TCP `addr`.
    pub fn register_tcp(&mut self, port: u32, addr: std::net::SocketAddr) {
        let _prev = self.routes.insert(port, VsockForwardTarget::Tcp(addr));
    }

    /// Forward connections targeting host vsock `port` to Unix stream socket `path`.
    #[cfg(unix)]
    pub fn register_unix(&mut self, port: u32, path: impl Into<std::path::PathBuf>) {
        let _prev = self
            .routes
            .insert(port, VsockForwardTarget::Unix(path.into()));
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl VsockHostBackend for HostSocketVsockBackend {
    fn on_connect(&mut self, conn: VsockConnKey) -> bool {
        let Some(target) = self.routes.get(&conn.host_port) else {
            return false;
        };
        let stream = match target {
            VsockForwardTarget::Tcp(addr) => {
                let Ok(s) = std::net::TcpStream::connect(addr) else {
                    return false;
                };
                if s.set_nonblocking(true).is_err() {
                    return false;
                }
                HostStream::Tcp(s)
            }
            #[cfg(unix)]
            VsockForwardTarget::Unix(path) => {
                let Ok(s) = std::os::unix::net::UnixStream::connect(path) else {
                    return false;
                };
                if s.set_nonblocking(true).is_err() {
                    return false;
                }
                HostStream::Unix(s)
            }
        };
        let _prev = self.streams.insert(conn, (stream, false));
        true
    }

    fn on_guest_data(&mut self, conn: VsockConnKey, data: &[u8]) {
        if let Some((stream, closed)) = self.streams.get_mut(&conn)
            && stream.write_all_nb(data).is_err()
        {
            *closed = true;
        }
    }

    fn on_shutdown(&mut self, conn: VsockConnKey, flags: u32) {
        if flags == (VIRTIO_VSOCK_SHUTDOWN_RCV | VIRTIO_VSOCK_SHUTDOWN_SEND)
            && let Some((mut stream, _)) = self.streams.remove(&conn)
        {
            stream.shutdown_both();
        }
    }

    fn on_reset(&mut self, conn: VsockConnKey) {
        if let Some((mut stream, _)) = self.streams.remove(&conn) {
            stream.shutdown_both();
        }
    }

    fn poll_host_data(&mut self, conn: VsockConnKey, max_bytes: usize) -> Vec<u8> {
        let Some((stream, closed)) = self.streams.get_mut(&conn) else {
            return Vec::new();
        };
        if *closed || max_bytes == 0 {
            return Vec::new();
        }
        let mut buf = vec![0u8; max_bytes.min(MAX_VSOCK_PAYLOAD)];
        match stream.read_nb(&mut buf) {
            Ok(0) => {
                *closed = true;
                Vec::new()
            }
            Ok(n) => {
                buf.truncate(n);
                buf
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => Vec::new(),
            Err(_err) => {
                *closed = true;
                Vec::new()
            }
        }
    }

    fn poll_host_closed(&mut self, conn: VsockConnKey) -> bool {
        self.streams.get(&conn).is_some_and(|&(_, closed)| closed)
    }

    fn reset(&mut self) {
        self.streams.clear();
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[derive(Serialize, Deserialize)]
struct VirtioVsockSnapshot {
    guest_cid: u64,
    connections: BTreeMap<VsockConnKey, VsockConn>,
    rx_queue: VecDeque<VirtioVsockPacket>,
    event_queue: VecDeque<u32>,
    rx_packets: u64,
    tx_packets: u64,
    dropped_packets: u64,
}

/// Clean-room VirtIO 1.x MMIO v2 vsock device (`virtio-vsock`, device ID `19`).
// PUBLIC-SDK: Clean-room VirtIO 1.x MMIO v2 socket device for full-system guests.
pub struct VirtioVsock {
    guest_cid: u64,
    connections: BTreeMap<VsockConnKey, VsockConn>,
    rx_queue: VecDeque<VirtioVsockPacket>,
    event_queue: VecDeque<u32>,
    rx_packets: u64,
    tx_packets: u64,
    dropped_packets: u64,
    backend: Box<dyn VsockHostBackend>,
}

impl core::fmt::Debug for VirtioVsock {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("VirtioVsock")
            .field("guest_cid", &self.guest_cid)
            .field("connections", &self.connections.len())
            .field("rx_pending", &self.rx_queue.len())
            .finish()
    }
}

impl Default for VirtioVsock {
    fn default() -> Self {
        Self::new(DEFAULT_VSOCK_GUEST_CID)
    }
}

impl VirtioVsock {
    /// Create a [`VirtioVsock`] for `guest_cid` backed by an empty [`LoopbackVsockBackend`].
    #[must_use]
    pub fn new(guest_cid: u64) -> Self {
        Self::with_backend(guest_cid, Box::new(LoopbackVsockBackend::new()))
    }

    /// Create a [`VirtioVsock`] for `guest_cid` with an explicit [`VsockHostBackend`].
    #[must_use]
    pub fn with_backend(guest_cid: u64, backend: Box<dyn VsockHostBackend>) -> Self {
        Self {
            guest_cid,
            connections: BTreeMap::new(),
            rx_queue: VecDeque::new(),
            event_queue: VecDeque::new(),
            rx_packets: 0,
            tx_packets: 0,
            dropped_packets: 0,
            backend,
        }
    }

    /// Return the configured guest Context ID.
    #[must_use]
    pub const fn guest_cid(&self) -> u64 {
        self.guest_cid
    }

    /// Update the configured guest Context ID.
    pub const fn set_guest_cid(&mut self, guest_cid: u64) {
        self.guest_cid = guest_cid;
    }

    /// Downcast and borrow the attached [`VsockHostBackend`].
    #[must_use]
    pub fn backend_as<B: VsockHostBackend + 'static>(&self) -> Option<&B> {
        self.backend.as_any().downcast_ref::<B>()
    }

    /// Downcast and mutably borrow the attached [`VsockHostBackend`].
    pub fn backend_as_mut<B: VsockHostBackend + 'static>(&mut self) -> Option<&mut B> {
        self.backend.as_any_mut().downcast_mut::<B>()
    }

    /// Return the number of currently tracked stream connections.
    #[must_use]
    pub fn connection_count(&self) -> usize {
        self.connections.len()
    }

    /// Return the number of host-to-guest packets queued for the RX virtqueue.
    #[must_use]
    pub fn rx_pending(&self) -> usize {
        self.rx_queue.len()
    }

    /// Return total packets delivered to the guest RX ring.
    #[must_use]
    pub const fn rx_packets(&self) -> u64 {
        self.rx_packets
    }

    /// Return total packets consumed from the guest TX ring.
    #[must_use]
    pub const fn tx_packets(&self) -> u64 {
        self.tx_packets
    }

    /// Return total malformed or dropped packets.
    #[must_use]
    pub const fn dropped_packets(&self) -> u64 {
        self.dropped_packets
    }

    /// Initiate a host-to-guest stream connection (`OP_REQUEST` on RX queue).
    pub fn host_connect(&mut self, host_port: u32, guest_port: u32) -> bool {
        let key = VsockConnKey {
            guest_port,
            host_cid: VSOCK_CID_HOST,
            host_port,
        };
        if self.connections.contains_key(&key) || self.connections.len() >= MAX_VSOCK_CONNS {
            return false;
        }
        let conn = VsockConn::new(VsockConnState::Connecting, 0, 0);
        let hdr = self.make_host_hdr(key, VIRTIO_VSOCK_OP_REQUEST, 0, 0, &conn);
        let _prev = self.connections.insert(key, conn);
        self.push_rx_packet(VirtioVsockPacket {
            hdr,
            payload: Vec::new(),
        });
        true
    }

    /// Queue a `VIRTIO_VSOCK_EVENT_TRANSPORT_RESET` event on the Event virtqueue (`2`).
    pub fn push_transport_reset(&mut self) {
        if self.event_queue.len() < MAX_VSOCK_EVENTS {
            self.event_queue
                .push_back(VIRTIO_VSOCK_EVENT_TRANSPORT_RESET);
        }
    }

    /// Poll the attached [`VsockHostBackend`] for inbound host data and close notifications,
    /// enqueuing credit-respecting `RW` / `SHUTDOWN` packets onto the guest RX queue.
    pub fn poll_host(&mut self) -> usize {
        let keys: Vec<VsockConnKey> = self.connections.keys().copied().collect();
        let mut out_pkts = Vec::new();
        let mut to_remove = Vec::new();
        for key in keys {
            let Some(conn) = self.connections.get_mut(&key) else {
                continue;
            };
            if conn.state != VsockConnState::Established && conn.state != VsockConnState::Closing {
                continue;
            }
            let room = MAX_VSOCK_PENDING_BYTES.saturating_sub(conn.pending_to_guest.len());
            if room > 0 {
                let chunk = self
                    .backend
                    .poll_host_data(key, room.min(MAX_VSOCK_PAYLOAD));
                conn.pending_to_guest.extend(chunk);
            }
            while !conn.pending_to_guest.is_empty() {
                let credit = conn.peer_credit_avail();
                if credit == 0 {
                    break;
                }
                let take = credit
                    .min(conn.pending_to_guest.len())
                    .min(DEFAULT_VSOCK_RX_CHUNK);
                let payload: Vec<u8> = conn.pending_to_guest.drain(..take).collect();
                conn.tx_cnt = conn.tx_cnt.wrapping_add(take as u32);
                let hdr = make_host_hdr_for(
                    self.guest_cid,
                    key,
                    VIRTIO_VSOCK_OP_RW,
                    take as u32,
                    0,
                    conn,
                );
                out_pkts.push(VirtioVsockPacket { hdr, payload });
            }
            if conn.pending_to_guest.is_empty()
                && conn.host_shutdown == 0
                && self.backend.poll_host_closed(key)
            {
                conn.host_shutdown = VIRTIO_VSOCK_SHUTDOWN_RCV | VIRTIO_VSOCK_SHUTDOWN_SEND;
                conn.state = VsockConnState::Closing;
                let hdr = make_host_hdr_for(
                    self.guest_cid,
                    key,
                    VIRTIO_VSOCK_OP_SHUTDOWN,
                    0,
                    conn.host_shutdown,
                    conn,
                );
                out_pkts.push(VirtioVsockPacket {
                    hdr,
                    payload: Vec::new(),
                });
                if conn.guest_shutdown != 0 {
                    to_remove.push(key);
                }
            }
        }
        let produced = out_pkts.len();
        for pkt in out_pkts {
            self.push_rx_packet(pkt);
        }
        for key in to_remove {
            let _rem = self.connections.remove(&key);
        }
        produced
    }

    fn handle_tx_packet(&mut self, pkt: VirtioVsockPacket) {
        let h = pkt.hdr;
        if h.kind != VIRTIO_VSOCK_TYPE_STREAM || h.src_cid != self.guest_cid {
            self.dropped_packets = self.dropped_packets.saturating_add(1);
            return;
        }
        let key = VsockConnKey {
            guest_port: h.src_port,
            host_cid: h.dst_cid,
            host_port: h.dst_port,
        };
        match h.op {
            VIRTIO_VSOCK_OP_REQUEST => {
                if self.connections.contains_key(&key)
                    || self.connections.len() >= MAX_VSOCK_CONNS
                    || !self.backend.on_connect(key)
                {
                    self.send_rst(key);
                    return;
                }
                let conn = VsockConn::new(VsockConnState::Established, h.buf_alloc, h.fwd_cnt);
                let resp = self.make_host_hdr(key, VIRTIO_VSOCK_OP_RESPONSE, 0, 0, &conn);
                let _prev = self.connections.insert(key, conn);
                self.push_rx_packet(VirtioVsockPacket {
                    hdr: resp,
                    payload: Vec::new(),
                });
                self.poll_host();
            }
            VIRTIO_VSOCK_OP_RESPONSE => {
                if let Some(conn) = self.connections.get_mut(&key)
                    && conn.state == VsockConnState::Connecting
                {
                    conn.state = VsockConnState::Established;
                    conn.peer_buf_alloc = h.buf_alloc;
                    conn.peer_fwd_cnt = h.fwd_cnt;
                } else {
                    self.send_rst(key);
                }
            }
            VIRTIO_VSOCK_OP_RW => {
                let Some(conn) = self.connections.get_mut(&key) else {
                    self.send_rst(key);
                    return;
                };
                if conn.state != VsockConnState::Established
                    && !(conn.state == VsockConnState::Closing
                        && (conn.guest_shutdown & VIRTIO_VSOCK_SHUTDOWN_SEND) == 0)
                {
                    self.send_rst(key);
                    return;
                }
                conn.peer_buf_alloc = h.buf_alloc;
                conn.peer_fwd_cnt = h.fwd_cnt;
                conn.local_fwd_cnt = conn.local_fwd_cnt.wrapping_add(pkt.payload.len() as u32);
                self.backend.on_guest_data(key, &pkt.payload);
                self.poll_host();
            }
            VIRTIO_VSOCK_OP_CREDIT_REQUEST => {
                if let Some(conn) = self.connections.get(&key) {
                    let upd = self.make_host_hdr(key, VIRTIO_VSOCK_OP_CREDIT_UPDATE, 0, 0, conn);
                    self.push_rx_packet(VirtioVsockPacket {
                        hdr: upd,
                        payload: Vec::new(),
                    });
                } else {
                    self.send_rst(key);
                }
            }
            VIRTIO_VSOCK_OP_CREDIT_UPDATE => {
                if let Some(conn) = self.connections.get_mut(&key) {
                    conn.peer_buf_alloc = h.buf_alloc;
                    conn.peer_fwd_cnt = h.fwd_cnt;
                    self.poll_host();
                }
            }
            VIRTIO_VSOCK_OP_SHUTDOWN => {
                self.backend.on_shutdown(key, h.flags);
                let full_close = if let Some(conn) = self.connections.get_mut(&key) {
                    conn.guest_shutdown |= h.flags;
                    conn.state = VsockConnState::Closing;
                    (conn.guest_shutdown & (VIRTIO_VSOCK_SHUTDOWN_RCV | VIRTIO_VSOCK_SHUTDOWN_SEND))
                        == (VIRTIO_VSOCK_SHUTDOWN_RCV | VIRTIO_VSOCK_SHUTDOWN_SEND)
                        || conn.host_shutdown != 0
                } else {
                    false
                };
                if full_close {
                    let _rem = self.connections.remove(&key);
                    self.send_rst(key);
                }
            }
            VIRTIO_VSOCK_OP_RST => {
                let _rem = self.connections.remove(&key);
                self.backend.on_reset(key);
            }
            _ => {
                self.dropped_packets = self.dropped_packets.saturating_add(1);
            }
        }
    }

    fn send_rst(&mut self, key: VsockConnKey) {
        let hdr = VirtioVsockHdr {
            src_cid: key.host_cid,
            dst_cid: self.guest_cid,
            src_port: key.host_port,
            dst_port: key.guest_port,
            len: 0,
            kind: VIRTIO_VSOCK_TYPE_STREAM,
            op: VIRTIO_VSOCK_OP_RST,
            flags: 0,
            buf_alloc: 0,
            fwd_cnt: 0,
        };
        self.push_rx_packet(VirtioVsockPacket {
            hdr,
            payload: Vec::new(),
        });
    }

    fn make_host_hdr(
        &self,
        key: VsockConnKey,
        op: u16,
        len: u32,
        flags: u32,
        conn: &VsockConn,
    ) -> VirtioVsockHdr {
        make_host_hdr_for(self.guest_cid, key, op, len, flags, conn)
    }

    fn push_rx_packet(&mut self, pkt: VirtioVsockPacket) {
        if self.rx_queue.len() >= MAX_VSOCK_QUEUED_PKTS {
            self.dropped_packets = self.dropped_packets.saturating_add(1);
            return;
        }
        self.rx_queue.push_back(pkt);
    }
}

fn make_host_hdr_for(
    guest_cid: u64,
    key: VsockConnKey,
    op: u16,
    len: u32,
    flags: u32,
    conn: &VsockConn,
) -> VirtioVsockHdr {
    VirtioVsockHdr {
        src_cid: key.host_cid,
        dst_cid: guest_cid,
        src_port: key.host_port,
        dst_port: key.guest_port,
        len,
        kind: VIRTIO_VSOCK_TYPE_STREAM,
        op,
        flags,
        buf_alloc: conn.local_buf_alloc,
        fwd_cnt: conn.local_fwd_cnt,
    }
}

impl VirtioDevice for VirtioVsock {
    fn device_id(&self) -> u32 {
        VIRTIO_DEV_VSOCK
    }

    fn device_features(&self) -> u64 {
        VIRTIO_F_VERSION_1
    }

    fn num_queues(&self) -> usize {
        3
    }

    fn can_process_queue(&self, queue_idx: usize) -> bool {
        match queue_idx {
            VSOCK_QUEUE_RX => !self.rx_queue.is_empty(),
            VSOCK_QUEUE_TX => true,
            VSOCK_QUEUE_EVENT => !self.event_queue.is_empty(),
            _ => false,
        }
    }

    fn pending_host_queue(&self) -> Option<u16> {
        if !self.rx_queue.is_empty() {
            Some(VSOCK_QUEUE_RX as u16)
        } else if !self.event_queue.is_empty() {
            Some(VSOCK_QUEUE_EVENT as u16)
        } else {
            None
        }
    }

    fn read_config(&self, offset: u64, buf: &mut [u8]) -> Result<(), BusError> {
        let raw = self.guest_cid.to_le_bytes();
        for (i, slot) in buf.iter_mut().enumerate() {
            let val = match usize::try_from(offset) {
                Ok(o) => o
                    .checked_add(i)
                    .and_then(|k| raw.get(k))
                    .copied()
                    .unwrap_or(0),
                Err(_err) => 0,
            };
            *slot = val;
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
            VSOCK_QUEUE_RX => {
                let Some(pkt) = self.rx_queue.pop_front() else {
                    return Ok(0);
                };
                let wire = pkt.encode();
                if chain.writable_len() < wire.len() {
                    self.dropped_packets = self.dropped_packets.saturating_add(1);
                    return Ok(0);
                }
                let written = chain.write_bytes(mem, &wire, "virtio-vsock")?;
                self.rx_packets = self.rx_packets.saturating_add(1);
                Ok(written as u32)
            }
            VSOCK_QUEUE_TX => {
                let raw = chain.read_all(mem, "virtio-vsock")?;
                let Some(pkt) = VirtioVsockPacket::decode(&raw) else {
                    self.dropped_packets = self.dropped_packets.saturating_add(1);
                    return Ok(0);
                };
                self.tx_packets = self.tx_packets.saturating_add(1);
                self.handle_tx_packet(pkt);
                Ok(0)
            }
            VSOCK_QUEUE_EVENT => {
                let Some(ev_id) = self.event_queue.pop_front() else {
                    return Ok(0);
                };
                if chain.writable_len() < VIRTIO_VSOCK_EVENT_LEN {
                    return Ok(0);
                }
                let written = chain.write_bytes(mem, &ev_id.to_le_bytes(), "virtio-vsock")?;
                Ok(written as u32)
            }
            _ => Err(BusError::DeviceFault {
                component: "virtio-vsock".to_string(),
                msg: format!("unexpected queue {queue_idx}"),
            }),
        }
    }

    fn reset(&mut self) {
        self.connections.clear();
        self.rx_queue.clear();
        self.event_queue.clear();
        self.rx_packets = 0;
        self.tx_packets = 0;
        self.dropped_packets = 0;
        self.backend.reset();
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        let snap = VirtioVsockSnapshot {
            guest_cid: self.guest_cid,
            connections: self.connections.clone(),
            rx_queue: self.rx_queue.clone(),
            event_queue: self.event_queue.clone(),
            rx_packets: self.rx_packets,
            tx_packets: self.tx_packets,
            dropped_packets: self.dropped_packets,
        };
        postcard::to_allocvec(&snap).map_err(|e| BusError::SnapshotCorrupt {
            component: "virtio-vsock".to_string(),
            msg: e.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (snap, trailing): (VirtioVsockSnapshot, &[u8]) = postcard::take_from_bytes(data)
            .map_err(|e| BusError::SnapshotCorrupt {
                component: "virtio-vsock".to_string(),
                msg: e.to_string(),
            })?;
        if !trailing.is_empty()
            || snap.connections.len() > MAX_VSOCK_CONNS
            || snap.rx_queue.len() > MAX_VSOCK_QUEUED_PKTS
            || snap.event_queue.len() > MAX_VSOCK_EVENTS
            || snap
                .rx_queue
                .iter()
                .any(|p| p.payload.len() > MAX_VSOCK_PAYLOAD)
        {
            return Err(BusError::SnapshotCorrupt {
                component: "virtio-vsock".to_string(),
                msg: "invalid virtio-vsock snapshot".to_string(),
            });
        }
        self.guest_cid = snap.guest_cid;
        self.connections = snap.connections;
        self.rx_queue = snap.rx_queue;
        self.event_queue = snap.event_queue;
        self.rx_packets = snap.rx_packets;
        self.tx_packets = snap.tx_packets;
        self.dropped_packets = snap.dropped_packets;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

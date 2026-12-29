// SPDX-License-Identifier: MIT OR Apache-2.0
//! Non-blocking length-prefixed TCP / Unix peer bridge for distributed [`crate::WorldRuntime`]
//! federation (host targets only; excluded on `wasm32`).

#![forbid(unsafe_code)]

use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
#[cfg(unix)]
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::SysError;
use crate::periph::virtio_net::NetPortId;
use crate::time::ChipId;

use super::WorldRuntime;

/// Maximum serialized [`PeerFrame`] payload size in bytes (`16 MiB`).
pub const MAX_PEER_FRAME_BYTES: usize = 16 * 1024 * 1024;

const FRAME_LEN_BYTES: usize = 4;
const MAX_BRIDGE_BUFFER_BYTES: usize = MAX_PEER_FRAME_BYTES * 2;
const MAX_PEER_STEP_QUANTA: u64 = 1_000_000;
const MAX_PEER_SNAPSHOT_BYTES: usize = MAX_PEER_FRAME_BYTES - 1024;

/// Single framed message exchanged over a [`WorldPeerBridge`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PeerFrame {
    /// Raw Ethernet frame injected onto a named switch port.
    L2Frame {
        /// Target switch name.
        switch: String,
        /// Target port identifier.
        port: NetPortId,
        /// Raw Ethernet frame bytes.
        data: Vec<u8>,
    },
    /// Serial RX bytes injected into a machine chip's UART.
    SerialBytes {
        /// Target machine name.
        machine: String,
        /// Target chip identifier.
        chip: ChipId,
        /// Raw UART byte payload.
        data: Vec<u8>,
    },
    /// IPC payload pushed onto a named FIFO channel.
    IpcMsg {
        /// Target IPC channel name.
        channel: String,
        /// Raw message payload.
        data: Vec<u8>,
    },
    /// Request the peer world to enter the stopped state.
    Stop,
    /// Request the peer world to exit the stopped state.
    Start,
    /// Request the peer world to advance by the given quantum count.
    Step(u64),
    /// Positive acknowledgement of a control message.
    Ack,
    /// Request the peer world to capture a coordinated snapshot.
    SnapshotReq {
        /// Caller-assigned correlation identifier.
        id: u64,
    },
    /// Completion notification for a coordinated [`Self::SnapshotReq`].
    SnapshotDone {
        /// Correlation identifier matching the request.
        id: u64,
        /// `true` if snapshot capture succeeded.
        ok: bool,
    },
    /// Payload and digest emitted immediately prior to [`Self::SnapshotDone`].
    SnapshotData {
        /// Correlation identifier matching the request.
        id: u64,
        /// BLAKE3 digest of the serialized `WorldSnapshot` bytes (`[0; 32]` on failure).
        digest: [u8; 32],
        /// Serialized `WorldSnapshot` wire bytes when within peer frame capacity.
        bytes: Option<Vec<u8>>,
        /// Diagnostic note on failure or when `bytes` exceeded inline frame capacity.
        detail: Option<String>,
    },
    /// Negative acknowledgement returned when a peer command fails without aborting dispatch.
    ErrorAck {
        /// Human-readable error detail.
        detail: String,
    },
}

#[derive(Debug)]
enum PeerTransport {
    Tcp(TcpStream),
    #[cfg(unix)]
    Unix(UnixStream),
}

impl Read for PeerTransport {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(s) => s.read(buf),
            #[cfg(unix)]
            Self::Unix(s) => s.read(buf),
        }
    }
}

impl Write for PeerTransport {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(s) => s.write(buf),
            #[cfg(unix)]
            Self::Unix(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Tcp(s) => s.flush(),
            #[cfg(unix)]
            Self::Unix(s) => s.flush(),
        }
    }
}

/// Non-blocking `postcard`-encoded, 4-byte LE length-prefixed peer transport.
#[derive(Debug)]
pub struct WorldPeerBridge {
    transport: PeerTransport,
    read_buf: Vec<u8>,
    write_buf: Vec<u8>,
    eof: bool,
}

impl WorldPeerBridge {
    /// Connect to a TCP peer at `addr`, rejecting non-loopback unless `allow_non_loopback`.
    pub fn connect_tcp(addr: SocketAddr, allow_non_loopback: bool) -> Result<Self, SysError> {
        if !addr.ip().is_loopback() && !allow_non_loopback {
            return Err(SysError::InvalidConfig(format!(
                "refusing non-loopback peer bridge address {addr}"
            )));
        }
        Self::from_tcp(TcpStream::connect(addr)?)
    }

    /// Wrap an already-connected [`TcpStream`] with `TCP_NODELAY` and non-blocking mode.
    pub fn from_tcp(stream: TcpStream) -> Result<Self, SysError> {
        stream.set_nodelay(true)?;
        stream.set_nonblocking(true)?;
        Ok(Self::from_transport(PeerTransport::Tcp(stream)))
    }

    /// Bind a [`TcpListener`] strictly on IPv4 loopback (`127.0.0.1:port`).
    pub fn bind_tcp_loopback(port: u16) -> Result<TcpListener, SysError> {
        Ok(TcpListener::bind(SocketAddr::from((
            Ipv4Addr::LOCALHOST,
            port,
        )))?)
    }

    /// Connect to a Unix domain socket peer at `path` in non-blocking mode.
    #[cfg(unix)]
    pub fn connect_unix(path: &Path) -> Result<Self, SysError> {
        Self::from_unix(UnixStream::connect(path)?)
    }

    /// Wrap an already-connected [`UnixStream`] in non-blocking mode.
    #[cfg(unix)]
    pub fn from_unix(stream: UnixStream) -> Result<Self, SysError> {
        stream.set_nonblocking(true)?;
        Ok(Self::from_transport(PeerTransport::Unix(stream)))
    }

    const fn from_transport(transport: PeerTransport) -> Self {
        Self {
            transport,
            read_buf: Vec::new(),
            write_buf: Vec::new(),
            eof: false,
        }
    }

    /// Return `true` once the remote peer has closed its write half.
    #[must_use]
    pub const fn is_eof(&self) -> bool {
        self.eof
    }

    /// Return the number of outbound bytes buffered awaiting non-blocking flush.
    #[must_use]
    pub fn pending_write_bytes(&self) -> usize {
        self.write_buf.len()
    }

    /// Encode and queue `frame` with a 4-byte LE length prefix, flushing without blocking.
    pub fn send(&mut self, frame: &PeerFrame) -> Result<(), SysError> {
        let payload = postcard::to_allocvec(frame)
            .map_err(|err| SysError::InvalidConfig(format!("encode peer frame failed: {err}")))?;
        if payload.len() > MAX_PEER_FRAME_BYTES {
            return Err(SysError::InvalidConfig(format!(
                "peer frame size {} exceeds limit {MAX_PEER_FRAME_BYTES}",
                payload.len()
            )));
        }
        let len_u32 = u32::try_from(payload.len())
            .map_err(|_err| SysError::InvalidConfig("peer frame length exceeds u32".to_string()))?;
        let needed = FRAME_LEN_BYTES.saturating_add(payload.len());
        if self.write_buf.len().saturating_add(needed) > MAX_BRIDGE_BUFFER_BYTES {
            return Err(SysError::Io(io::Error::new(
                io::ErrorKind::WouldBlock,
                "peer bridge outbound buffer full",
            )));
        }
        self.write_buf.extend_from_slice(&len_u32.to_le_bytes());
        self.write_buf.extend_from_slice(&payload);
        self.flush_writes()
    }

    /// Attempt to drain any buffered outbound bytes without blocking.
    pub fn flush_writes(&mut self) -> Result<(), SysError> {
        while !self.write_buf.is_empty() {
            match self.transport.write(&self.write_buf) {
                Ok(0) => {
                    return Err(SysError::Io(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "peer bridge closed while writing",
                    )));
                }
                Ok(n) => {
                    let _drained = self.write_buf.drain(..n);
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) => return Err(SysError::Io(err)),
            }
        }
        Ok(())
    }

    /// Drain all currently available bytes without blocking and decode every complete frame.
    pub fn try_recv(&mut self) -> Result<Vec<PeerFrame>, SysError> {
        self.flush_writes()?;
        let mut chunk = [0u8; 4096];
        loop {
            match self.transport.read(&mut chunk) {
                Ok(0) => {
                    self.eof = true;
                    break;
                }
                Ok(n) => {
                    self.read_buf.extend_from_slice(&chunk[..n]);
                    if let Some(len) = peek_frame_len(&self.read_buf)
                        && len > MAX_PEER_FRAME_BYTES
                    {
                        self.read_buf.clear();
                        return Err(SysError::InvalidConfig(format!(
                            "peer frame length {len} exceeds limit {MAX_PEER_FRAME_BYTES}"
                        )));
                    }
                    if self.read_buf.len() >= MAX_BRIDGE_BUFFER_BYTES {
                        break;
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) => return Err(SysError::Io(err)),
            }
        }
        let mut frames = Vec::new();
        while let Some(frame_len) = peek_frame_len(&self.read_buf) {
            if frame_len > MAX_PEER_FRAME_BYTES {
                self.read_buf.clear();
                return Err(SysError::InvalidConfig(format!(
                    "peer frame length {frame_len} exceeds limit {MAX_PEER_FRAME_BYTES}"
                )));
            }
            let total = FRAME_LEN_BYTES.saturating_add(frame_len);
            if self.read_buf.len() < total {
                break;
            }
            let decoded =
                postcard::take_from_bytes::<PeerFrame>(&self.read_buf[FRAME_LEN_BYTES..total]);
            let (frame, has_trailing) = match decoded {
                Ok((f, trailing)) => (f, !trailing.is_empty()),
                Err(err) => {
                    let _drained = self.read_buf.drain(..total);
                    return Err(SysError::InvalidConfig(format!(
                        "corrupt peer frame payload: {err}"
                    )));
                }
            };
            let _drained = self.read_buf.drain(..total);
            if has_trailing {
                return Err(SysError::InvalidConfig(
                    "trailing bytes inside peer frame payload".to_string(),
                ));
            }
            frames.push(frame);
        }
        Ok(frames)
    }
}

fn peek_frame_len(buf: &[u8]) -> Option<usize> {
    if buf.len() < FRAME_LEN_BYTES {
        None
    } else {
        Some(u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize)
    }
}

struct InboundPeerFrame {
    bridge_idx: usize,
    frame: PeerFrame,
}

impl WorldRuntime {
    /// Register a non-blocking [`WorldPeerBridge`] polled once per scheduling quantum.
    pub fn add_peer_bridge(&mut self, bridge: WorldPeerBridge) {
        self.peer_bridges.push(bridge);
    }

    fn send_peer_frame(&mut self, bridge_idx: usize, frame: &PeerFrame) {
        if let Some(b) = self.peer_bridges.get_mut(bridge_idx) {
            let _res = b.send(frame);
        }
    }

    /// Poll all attached [`WorldPeerBridge`] transports and dispatch inbound frames.
    pub fn poll_peer_bridges(&mut self) -> Result<usize, SysError> {
        let mut inbound = Vec::new();
        for (bridge_idx, bridge) in self.peer_bridges.iter_mut().enumerate() {
            for frame in bridge.try_recv()? {
                inbound.push(InboundPeerFrame { bridge_idx, frame });
            }
        }
        let count = inbound.len();
        for item in inbound {
            match item.frame {
                PeerFrame::L2Frame { switch, port, data } => {
                    let now = self.time.now();
                    if let Some(sw) = self.switches.get_mut(&switch) {
                        let _ok = sw.enqueue(port, now, data);
                    }
                }
                PeerFrame::SerialBytes {
                    machine,
                    chip,
                    data,
                } => match self.machines.get_mut(&machine) {
                    Some(m) => {
                        if let Err(err) = m.push_uart_rx(chip, &data) {
                            self.send_peer_frame(
                                item.bridge_idx,
                                &PeerFrame::ErrorAck {
                                    detail: format!("serial RX for {machine}:{chip} failed: {err}"),
                                },
                            );
                        }
                    }
                    None => {
                        self.send_peer_frame(
                            item.bridge_idx,
                            &PeerFrame::ErrorAck {
                                detail: format!("unknown machine `{machine}` for serial RX"),
                            },
                        );
                    }
                },
                PeerFrame::IpcMsg { channel, data } => {
                    if let Some(ch) = self.ipc_channels.get_mut(&channel) {
                        let _ok = ch.push(data);
                    }
                }
                PeerFrame::Stop => self.stopped = true,
                PeerFrame::Start => self.stopped = false,
                PeerFrame::Step(quanta) => {
                    if quanta > MAX_PEER_STEP_QUANTA {
                        self.send_peer_frame(
                            item.bridge_idx,
                            &PeerFrame::ErrorAck {
                                detail: format!(
                                    "step quanta {quanta} exceeds limit {MAX_PEER_STEP_QUANTA}"
                                ),
                            },
                        );
                    } else {
                        match self.step_world_no_poll(quanta) {
                            Ok(_report) => self.send_peer_frame(item.bridge_idx, &PeerFrame::Ack),
                            Err(err) => self.send_peer_frame(
                                item.bridge_idx,
                                &PeerFrame::ErrorAck {
                                    detail: format!("step failed: {err}"),
                                },
                            ),
                        }
                    }
                }
                PeerFrame::SnapshotReq { id } => {
                    let (ok, data_frame) = match self.snapshot().and_then(|s| s.to_bytes()) {
                        Ok(raw) => {
                            let digest = *blake3::hash(&raw).as_bytes();
                            let (bytes, detail) = if raw.len() <= MAX_PEER_SNAPSHOT_BYTES {
                                (Some(raw), None)
                            } else {
                                (
                                    None,
                                    Some(format!(
                                        "snapshot size {} exceeds peer frame payload limit {MAX_PEER_SNAPSHOT_BYTES}; digest only",
                                        raw.len()
                                    )),
                                )
                            };
                            (
                                true,
                                PeerFrame::SnapshotData {
                                    id,
                                    digest,
                                    bytes,
                                    detail,
                                },
                            )
                        }
                        Err(err) => (
                            false,
                            PeerFrame::SnapshotData {
                                id,
                                digest: [0u8; 32],
                                bytes: None,
                                detail: Some(err.to_string()),
                            },
                        ),
                    };
                    self.send_peer_frame(item.bridge_idx, &data_frame);
                    self.send_peer_frame(item.bridge_idx, &PeerFrame::SnapshotDone { id, ok });
                }
                PeerFrame::Ack
                | PeerFrame::SnapshotDone { .. }
                | PeerFrame::SnapshotData { .. }
                | PeerFrame::ErrorAck { .. } => {}
            }
        }
        Ok(count)
    }
}

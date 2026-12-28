//! `ExternalPeer` 4-tier loopback-locked sources/sinks and live bidirectional `--tap-socket`.
//!
//! Tiers:
//! 1. [`PeerTier::InMemory`]: deterministic in-memory queues (safe in `--secure` mode).
//! 2. [`PeerTier::ReplayFile`]: bounded length-prefixed/JSON replay buffer (no host socket).
//! 3. [`PeerTier::LoopbackTcp`]: TCP socket strictly locked to loopback IPs (`127.0.0.0/8` / `::1`).
//! 4. [`PeerTier::TapSocket`]: live bidirectional Unix domain socket (`--tap-socket`, Unix only).
//!
//! Fail-closed: non-loopback addresses are always rejected; Tiers 3 and 4 are rejected when
//! [`SandboxMode::Secure`] is active; frame reads are capped at [`MAX_PEER_FRAME_BYTES`].

use std::collections::VecDeque;
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};

use serde::{Deserialize, Serialize};

use crate::error::{AgentError, SANDBOX_VIOLATION_PREFIX};
use crate::sandbox::SandboxMode;

/// Maximum single frame size exchanged over Tier-3/Tier-4 sockets (`1 MiB`).
pub const MAX_PEER_FRAME_BYTES: usize = 1024 * 1024;

/// Default socket I/O timeout for loopback TCP and tap sockets (`5s`).
pub const DEFAULT_PEER_TIMEOUT: Duration = Duration::from_secs(5);

/// Trust/transport tier of an [`ExternalPeer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeerTier {
    /// Tier 1: deterministic in-memory queues.
    InMemory,
    /// Tier 2: bounded offline replay file / frame list.
    ReplayFile,
    /// Tier 3: loopback-locked TCP stream (`127.0.0.0/8` or `::1`).
    LoopbackTcp,
    /// Tier 4: live bidirectional Unix domain tap socket.
    TapSocket,
}

/// Strictly verify `addr` is a loopback IP (`127.0.0.0/8` or `::1`).
pub fn validate_loopback_addr(addr: &SocketAddr) -> Result<(), AgentError> {
    if !addr.ip().is_loopback() {
        return Err(AgentError::InvalidArgument(format!(
            "external peer address `{addr}` is not loopback; non-loopback peers are forbidden"
        )));
    }
    Ok(())
}

/// Validate a `--tap-socket` filesystem path (rejects empty paths, `..` traversal, and
/// symlinks when `sandbox` is [`SandboxMode::Secure`]).
pub fn validate_tap_socket_path(path: &Path, sandbox: SandboxMode) -> Result<(), AgentError> {
    if sandbox.is_secure() {
        return Err(AgentError::InvalidArgument(format!(
            "{SANDBOX_VIOLATION_PREFIX}--tap-socket `{}` is forbidden in --secure mode",
            path.display()
        )));
    }
    if path.as_os_str().is_empty() {
        return Err(AgentError::InvalidArgument(
            "--tap-socket path must not be empty".to_string(),
        ));
    }
    for comp in path.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(AgentError::InvalidArgument(format!(
                "--tap-socket path `{}` may not contain `..`",
                path.display()
            )));
        }
    }
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(AgentError::InvalidArgument(format!(
            "--tap-socket `{}` may not be a symlink",
            path.display()
        )));
    }
    Ok(())
}

/// Four-tier bidirectional peer endpoint.
pub enum ExternalPeer {
    /// Tier 1: in-memory deterministic queues.
    InMemory {
        /// Human-readable label.
        label: String,
        /// Queued inbound frames returned by [`Self::recv_frame`].
        rx: VecDeque<Vec<u8>>,
        /// Captured outbound frames sent via [`Self::send_frame`].
        tx: VecDeque<Vec<u8>>,
    },
    /// Tier 2: offline replay frames loaded from disk or memory.
    ReplayFile {
        /// Human-readable label.
        label: String,
        /// Source path recorded for auditability.
        path: PathBuf,
        /// Remaining frames to deliver.
        rx: VecDeque<Vec<u8>>,
        /// Outbound frames captured during replay.
        tx: Vec<Vec<u8>>,
    },
    /// Tier 3: loopback-locked TCP stream using `u32` little-endian length-prefixed framing.
    LoopbackTcp {
        /// Human-readable label.
        label: String,
        /// Connected loopback peer address.
        peer_addr: SocketAddr,
        /// Underlying TCP stream.
        stream: TcpStream,
    },
    /// Tier 4: live bidirectional Unix domain socket using `u32` LE length-prefixed framing.
    #[cfg(unix)]
    TapSocket {
        /// Human-readable label.
        label: String,
        /// Socket path.
        path: PathBuf,
        /// Underlying Unix stream.
        stream: UnixStream,
    },
}

impl std::fmt::Debug for ExternalPeer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExternalPeer")
            .field("tier", &self.tier())
            .field("label", &self.label())
            .finish_non_exhaustive()
    }
}

impl ExternalPeer {
    /// Create a Tier-1 in-memory peer preloaded with `rx_frames`.
    #[must_use]
    pub fn in_memory(label: impl Into<String>, rx_frames: Vec<Vec<u8>>) -> Self {
        Self::InMemory {
            label: label.into(),
            rx: rx_frames.into_iter().collect(),
            tx: VecDeque::new(),
        }
    }

    /// Load a Tier-2 replay peer from a JSON array of byte arrays (`Vec<Vec<u8>>`).
    pub fn from_replay_json(
        label: impl Into<String>,
        path: &Path,
        sandbox: SandboxMode,
    ) -> Result<Self, AgentError> {
        let raw =
            crate::session::read_regular_file_bounded_checked(path, 16 * 1024 * 1024, sandbox)?;
        let frames: Vec<Vec<u8>> = serde_json::from_slice(&raw)?;
        Ok(Self::ReplayFile {
            label: label.into(),
            path: path.to_path_buf(),
            rx: frames.into_iter().collect(),
            tx: Vec::new(),
        })
    }

    /// Connect a Tier-3 loopback-locked TCP peer (rejects non-loopback and `--secure` mode).
    pub fn connect_loopback_tcp(
        label: impl Into<String>,
        addr: SocketAddr,
        sandbox: SandboxMode,
    ) -> Result<Self, AgentError> {
        if sandbox.is_secure() {
            return Err(AgentError::InvalidArgument(format!(
                "{SANDBOX_VIOLATION_PREFIX}external loopback TCP peer is forbidden in --secure mode"
            )));
        }
        validate_loopback_addr(&addr)?;
        let stream = TcpStream::connect_timeout(&addr, DEFAULT_PEER_TIMEOUT)?;
        stream.set_read_timeout(Some(DEFAULT_PEER_TIMEOUT))?;
        stream.set_write_timeout(Some(DEFAULT_PEER_TIMEOUT))?;
        Ok(Self::LoopbackTcp {
            label: label.into(),
            peer_addr: addr,
            stream,
        })
    }

    /// Connect a Tier-4 live bidirectional Unix domain `--tap-socket` (Unix only).
    #[cfg(unix)]
    pub fn connect_tap_socket(
        label: impl Into<String>,
        path: &Path,
        sandbox: SandboxMode,
    ) -> Result<Self, AgentError> {
        validate_tap_socket_path(path, sandbox)?;
        let stream = UnixStream::connect(path)?;
        stream.set_read_timeout(Some(DEFAULT_PEER_TIMEOUT))?;
        stream.set_write_timeout(Some(DEFAULT_PEER_TIMEOUT))?;
        Ok(Self::TapSocket {
            label: label.into(),
            path: path.to_path_buf(),
            stream,
        })
    }

    /// Return this peer's [`PeerTier`].
    #[must_use]
    pub const fn tier(&self) -> PeerTier {
        match self {
            Self::InMemory { .. } => PeerTier::InMemory,
            Self::ReplayFile { .. } => PeerTier::ReplayFile,
            Self::LoopbackTcp { .. } => PeerTier::LoopbackTcp,
            #[cfg(unix)]
            Self::TapSocket { .. } => PeerTier::TapSocket,
        }
    }

    /// Return this peer's label.
    #[must_use]
    pub fn label(&self) -> &str {
        match self {
            Self::InMemory { label, .. }
            | Self::ReplayFile { label, .. }
            | Self::LoopbackTcp { label, .. } => label,
            #[cfg(unix)]
            Self::TapSocket { label, .. } => label,
        }
    }

    /// Read one bounded frame (`None` on clean EOF / empty queue).
    pub fn recv_frame(&mut self, max_bytes: usize) -> Result<Option<Vec<u8>>, AgentError> {
        let cap = max_bytes.min(MAX_PEER_FRAME_BYTES);
        match self {
            Self::InMemory { rx, .. } | Self::ReplayFile { rx, .. } => {
                let Some(frame) = rx.pop_front() else {
                    return Ok(None);
                };
                if frame.len() > cap {
                    return Err(AgentError::InvalidArgument(format!(
                        "peer frame {}B exceeds max {}B",
                        frame.len(),
                        cap
                    )));
                }
                Ok(Some(frame))
            }
            Self::LoopbackTcp { stream, .. } => read_len_prefixed(stream, cap),
            #[cfg(unix)]
            Self::TapSocket { stream, .. } => read_len_prefixed(stream, cap),
        }
    }

    /// Write one bounded frame.
    pub fn send_frame(&mut self, data: &[u8]) -> Result<(), AgentError> {
        if data.len() > MAX_PEER_FRAME_BYTES {
            return Err(AgentError::InvalidArgument(format!(
                "peer frame {}B exceeds max {MAX_PEER_FRAME_BYTES}B",
                data.len()
            )));
        }
        match self {
            Self::InMemory { tx, .. } => {
                tx.push_back(data.to_vec());
                Ok(())
            }
            Self::ReplayFile { tx, .. } => {
                tx.push(data.to_vec());
                Ok(())
            }
            Self::LoopbackTcp { stream, .. } => write_len_prefixed(stream, data),
            #[cfg(unix)]
            Self::TapSocket { stream, .. } => write_len_prefixed(stream, data),
        }
    }

    /// Drain captured outbound frames for Tier-1 / Tier-2 peers.
    pub fn take_recorded_tx(&mut self) -> Vec<Vec<u8>> {
        match self {
            Self::InMemory { tx, .. } => tx.drain(..).collect(),
            Self::ReplayFile { tx, .. } => std::mem::take(tx),
            Self::LoopbackTcp { .. } => Vec::new(),
            #[cfg(unix)]
            Self::TapSocket { .. } => Vec::new(),
        }
    }
}

fn read_len_prefixed<R: Read>(reader: &mut R, cap: usize) -> Result<Option<Vec<u8>>, AgentError> {
    let mut hdr = [0u8; 4];
    let mut got = 0usize;
    while got < 4 {
        match reader.read(&mut hdr[got..]) {
            Ok(0) if got == 0 => return Ok(None),
            Ok(0) => {
                return Err(AgentError::InvalidArgument(
                    "truncated frame length header on external peer socket".to_string(),
                ));
            }
            Ok(n) => got += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(AgentError::Io(err)),
        }
    }
    let len = u32::from_le_bytes(hdr) as usize;
    if len > cap {
        return Err(AgentError::InvalidArgument(format!(
            "peer frame {len}B exceeds cap {cap}B"
        )));
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    Ok(Some(buf))
}

fn write_len_prefixed<W: Write>(writer: &mut W, data: &[u8]) -> Result<(), AgentError> {
    let len = u32::try_from(data.len())
        .map_err(|_e| AgentError::InvalidArgument("peer frame exceeds u32".to_string()))?;
    writer.write_all(&len.to_le_bytes())?;
    writer.write_all(data)?;
    writer.flush()?;
    Ok(())
}

/// Live bidirectional Unix domain `--tap-socket` listener (removes socket file on `Drop`).
#[cfg(unix)]
#[derive(Debug)]
pub struct TapSocketServer {
    path: PathBuf,
    listener: UnixListener,
}

#[cfg(unix)]
impl TapSocketServer {
    /// Bind a fresh Unix domain tap socket at `path` (rejects `--secure`, `..`, and symlinks).
    pub fn bind(path: &Path, sandbox: SandboxMode) -> Result<Self, AgentError> {
        validate_tap_socket_path(path, sandbox)?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let listener = UnixListener::bind(path)?;
        Ok(Self {
            path: path.to_path_buf(),
            listener,
        })
    }

    /// Borrow the bound socket path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Toggle non-blocking mode on the underlying Unix listener so callers can poll
    /// [`Self::accept_one`] in a shutdown-aware loop.
    pub fn set_nonblocking(&self, nonblocking: bool) -> Result<(), AgentError> {
        self.listener.set_nonblocking(nonblocking)?;
        Ok(())
    }

    /// Accept a single bidirectional peer connection wrapped as [`ExternalPeer::TapSocket`].
    pub fn accept_one(&self, label: impl Into<String>) -> Result<ExternalPeer, AgentError> {
        let (stream, _addr) = self.listener.accept()?;
        stream.set_read_timeout(Some(DEFAULT_PEER_TIMEOUT))?;
        stream.set_write_timeout(Some(DEFAULT_PEER_TIMEOUT))?;
        Ok(ExternalPeer::TapSocket {
            label: label.into(),
            path: self.path.clone(),
            stream,
        })
    }
}

#[cfg(unix)]
impl Drop for TapSocketServer {
    fn drop(&mut self) {
        let _rm = fs::remove_file(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{IpAddr, Ipv4Addr};

    #[test]
    fn rejects_non_loopback_and_secure_mode_sockets() {
        let public = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1)), 9000);
        assert!(validate_loopback_addr(&public).is_err());
        let any = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 9000);
        assert!(validate_loopback_addr(&any).is_err());
        let local = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 9000);
        assert!(validate_loopback_addr(&local).is_ok());

        assert!(ExternalPeer::connect_loopback_tcp("x", local, SandboxMode::Secure).is_err());
        assert!(validate_tap_socket_path(Path::new("/tmp/a.sock"), SandboxMode::Secure).is_err());
        assert!(
            validate_tap_socket_path(Path::new("../escape.sock"), SandboxMode::Standard).is_err()
        );
    }

    #[cfg(unix)]
    #[test]
    fn tap_socket_bidirectional_roundtrip_and_cleanup() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let sock_path =
            std::env::temp_dir().join(format!("gndli_tap_{}_{nanos}.sock", std::process::id()));
        let server = TapSocketServer::bind(&sock_path, SandboxMode::Standard).unwrap();
        let client_path = sock_path.clone();
        let handle = std::thread::spawn(move || {
            let mut client =
                ExternalPeer::connect_tap_socket("cli", &client_path, SandboxMode::Standard)
                    .unwrap();
            client.send_frame(b"PING").unwrap();
            client.recv_frame(1024).unwrap()
        });
        let mut srv_peer = server.accept_one("srv").unwrap();
        let got = srv_peer.recv_frame(1024).unwrap().unwrap();
        assert_eq!(got, b"PING");
        srv_peer.send_frame(b"PONG").unwrap();
        assert_eq!(handle.join().unwrap().unwrap(), b"PONG");
        drop(server);
        assert!(!sock_path.exists());
    }
}

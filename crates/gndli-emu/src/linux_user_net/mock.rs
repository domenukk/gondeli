// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure-Rust in-memory virtual loopback TCP/UDP/Unix socket engine (`LinuxNetMode::Mock`).
//!
//! Strictly `#![forbid(unsafe_code)]`, 100% deterministic (`BTreeMap`/`VecDeque`), `wasm32`-clean,
//! and opens ZERO host sockets. Works identically on macOS, Linux, Windows, WASM, and under
//! `--secure`/`--secure-os`, while routing every operation through [`crate::SyscallHook::on_mock_net`].

use std::collections::{BTreeMap, VecDeque};

use crate::linux_user_hooks::{MockNetAction, MockSockAddr};

use super::{
    AF_INET, AF_INET6, AF_UNIX, EADDRINUSE, EADDRNOTAVAIL, EAGAIN, EBADF, ECONNREFUSED, ECONNRESET,
    EDESTADDRREQ, EINVAL, EISCONN, EMSGSIZE, ENOPROTOOPT, ENOTCONN, EOPNOTSUPP, EPIPE, MSG_PEEK,
    POLLERR, POLLHUP, POLLIN, POLLOUT, POLLRDHUP, SHUT_RD, SHUT_RDWR, SHUT_WR, SO_ERROR,
    SO_KEEPALIVE, SO_RCVBUF, SO_REUSEADDR, SO_SNDBUF, SO_TYPE, SOCK_DGRAM, SOCK_STREAM, SOL_SOCKET,
};

/// Ephemeral port range lower bound (RFC 6335).
const EPHEMERAL_PORT_MIN: u16 = 49_152;
/// Ephemeral port range upper bound.
const EPHEMERAL_PORT_MAX: u16 = 65_535;
/// Per-stream-channel buffer ceiling (`4 MiB`).
const MAX_CHANNEL_BYTES: usize = 4 * 1024 * 1024;
/// Maximum queued datagrams per UDP/Unix-DGRAM socket.
const MAX_DGRAM_QUEUE: usize = 1_024;
/// Maximum single datagram payload size (`65_535` bytes, matching IPv4/UDP ceiling).
const MAX_DGRAM_PACKET_BYTES: usize = 65_535;
/// Maximum cumulative queued datagram bytes per socket (`1 MiB`).
const MAX_DGRAM_QUEUE_BYTES: usize = 1024 * 1024;
/// Maximum queued pending connections in a listen backlog.
const MAX_BACKLOG: usize = 128;
/// Default reported socket buffer size (`SO_SNDBUF`/`SO_RCVBUF`).
const DEFAULT_SOCK_BUF_BYTES: i32 = 262_144;

/// In-memory bidirectional byte channel connecting two stream sockets.
#[derive(Clone, Debug, Default)]
pub(crate) struct StreamChannel {
    /// Bytes flowing from endpoint A (`side = false`) to endpoint B (`side = true`).
    pub a_to_b: VecDeque<u8>,
    /// Bytes flowing from endpoint B (`side = true`) to endpoint A (`side = false`).
    pub b_to_a: VecDeque<u8>,
    pub a_closed_wr: bool,
    pub b_closed_wr: bool,
    pub a_alive: bool,
    pub b_alive: bool,
}

impl StreamChannel {
    fn new_connected() -> Self {
        Self {
            a_to_b: VecDeque::new(),
            b_to_a: VecDeque::new(),
            a_closed_wr: false,
            b_closed_wr: false,
            a_alive: true,
            b_alive: true,
        }
    }

    fn rx_buf(&self, side_b: bool) -> &VecDeque<u8> {
        if side_b { &self.a_to_b } else { &self.b_to_a }
    }

    fn rx_buf_mut(&mut self, side_b: bool) -> &mut VecDeque<u8> {
        if side_b {
            &mut self.a_to_b
        } else {
            &mut self.b_to_a
        }
    }

    fn tx_buf(&self, side_b: bool) -> &VecDeque<u8> {
        if side_b { &self.b_to_a } else { &self.a_to_b }
    }

    fn tx_buf_mut(&mut self, side_b: bool) -> &mut VecDeque<u8> {
        if side_b {
            &mut self.b_to_a
        } else {
            &mut self.a_to_b
        }
    }

    const fn peer_closed_wr(&self, side_b: bool) -> bool {
        if side_b {
            self.a_closed_wr || !self.a_alive
        } else {
            self.b_closed_wr || !self.b_alive
        }
    }

    const fn peer_dead(&self, side_b: bool) -> bool {
        if side_b { !self.a_alive } else { !self.b_alive }
    }
}

/// One queued datagram inside a mock `SOCK_DGRAM` socket.
#[derive(Clone, Debug)]
pub(crate) struct MockDatagram {
    pub from: MockSockAddr,
    pub data: Vec<u8>,
}

/// One pending accepted connection waiting in a listening mock socket's backlog.
#[derive(Clone, Debug)]
pub(crate) struct PendingAccept {
    pub channel_id: u64,
    pub peer_addr: MockSockAddr,
    pub local_addr: MockSockAddr,
}

/// Lifecycle state of one mock socket.
#[derive(Clone, Debug)]
pub(crate) enum MockSocketState {
    Unbound,
    Bound,
    Listening {
        backlog: usize,
        pending: VecDeque<PendingAccept>,
    },
    Connected {
        channel_id: u64,
        side_b: bool,
        peer: MockSockAddr,
    },
    /// Connected to a synthetic hook-only peer (when `on_mock_net(Connect)` returned `OverrideErrno(0)`).
    HookConnected {
        peer: MockSockAddr,
        rx_inject: VecDeque<u8>,
        shut_rd: bool,
        shut_wr: bool,
    },
}

/// Stored mock socket options (`setsockopt`/`getsockopt`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct MockSockOpts {
    pub reuse_addr: i32,
    pub keep_alive: i32,
    pub tcp_nodelay: i32,
    pub sndbuf: i32,
    pub rcvbuf: i32,
    pub last_error: i32,
}

impl Default for MockSockOpts {
    fn default() -> Self {
        Self {
            reuse_addr: 0,
            keep_alive: 0,
            tcp_nodelay: 0,
            sndbuf: DEFAULT_SOCK_BUF_BYTES,
            rcvbuf: DEFAULT_SOCK_BUF_BYTES,
            last_error: 0,
        }
    }
}

/// One open mock socket descriptor.
#[derive(Clone, Debug)]
pub(crate) struct MockSocket {
    pub domain: u32,
    pub sock_type: u32,
    pub protocol: u32,
    pub local: Option<MockSockAddr>,
    pub default_peer: Option<MockSockAddr>,
    pub state: MockSocketState,
    pub dgrams: VecDeque<MockDatagram>,
    pub dgram_bytes: usize,
    pub shut_rd: bool,
    pub shut_wr: bool,
    pub opts: MockSockOpts,
}

/// Key uniquely identifying a bound listening or datagram endpoint in the mock network.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum BindKey {
    TcpV4 { ip: [u8; 4], port: u16 },
    UdpV4 { ip: [u8; 4], port: u16 },
    TcpV6 { ip: [u8; 16], port: u16 },
    UdpV6 { ip: [u8; 16], port: u16 },
    UnixStream(String),
    UnixDgram(String),
}

/// Pure-Rust in-memory virtual network engine.
#[derive(Clone, Debug, Default)]
pub(crate) struct MockNetEngine {
    pub sockets: BTreeMap<i32, MockSocket>,
    channels: BTreeMap<u64, StreamChannel>,
    listeners: BTreeMap<BindKey, i32>,
    dgram_binds: BTreeMap<BindKey, i32>,
    next_channel_id: u64,
    next_ephemeral_port: u16,
}

impl MockNetEngine {
    pub fn contains_fd(&self, fd: i32) -> bool {
        self.sockets.contains_key(&fd)
    }

    pub fn is_dgram(&self, fd: i32) -> bool {
        self.sockets
            .get(&fd)
            .is_some_and(|s| s.sock_type == SOCK_DGRAM)
    }

    pub fn create_socket(&mut self, fd: i32, domain: u32, sock_type: u32, protocol: u32) {
        let sock = MockSocket {
            domain,
            sock_type,
            protocol,
            local: None,
            default_peer: None,
            state: MockSocketState::Unbound,
            dgrams: VecDeque::new(),
            dgram_bytes: 0,
            shut_rd: false,
            shut_wr: false,
            opts: MockSockOpts::default(),
        };
        let _prev = self.sockets.insert(fd, sock);
    }

    pub fn create_socketpair(
        &mut self,
        fd0: i32,
        fd1: i32,
        domain: u32,
        sock_type: u32,
        protocol: u32,
    ) {
        let cid = self.alloc_channel_id();
        let _ch = self.channels.insert(cid, StreamChannel::new_connected());
        let addr0 = MockSockAddr::Unix {
            path: format!("@socketpair/{cid}/0"),
        };
        let addr1 = MockSockAddr::Unix {
            path: format!("@socketpair/{cid}/1"),
        };
        let make = |local: MockSockAddr, peer: MockSockAddr, side_b: bool| MockSocket {
            domain,
            sock_type,
            protocol,
            local: Some(local),
            default_peer: Some(peer.clone()),
            state: MockSocketState::Connected {
                channel_id: cid,
                side_b,
                peer,
            },
            dgrams: VecDeque::new(),
            dgram_bytes: 0,
            shut_rd: false,
            shut_wr: false,
            opts: MockSockOpts::default(),
        };
        let _p0 = self
            .sockets
            .insert(fd0, make(addr0.clone(), addr1.clone(), false));
        let _p1 = self.sockets.insert(fd1, make(addr1, addr0, true));
    }

    /// Duplicate a mock socket descriptor (`dup`/`dup2`/`dup3`).
    pub fn dup_fd(&mut self, old_fd: i32, new_fd: i32) -> bool {
        let Some(sock) = self.sockets.get(&old_fd).cloned() else {
            return false;
        };
        let _prev = self.sockets.insert(new_fd, sock);
        true
    }

    pub fn bind(&mut self, fd: i32, mut addr: MockSockAddr) -> i64 {
        let Some(sock) = self.sockets.get(&fd) else {
            return EBADF;
        };
        let domain = sock.domain;
        let sock_type = sock.sock_type;
        if !addr_matches_domain(&addr, domain) {
            return EINVAL;
        }
        // Assign an ephemeral port when port == 0 for IPv4/IPv6.
        match &mut addr {
            MockSockAddr::Ipv4 { port, .. } if *port == 0 => {
                let Some(p) = self.alloc_ephemeral_port(domain, sock_type) else {
                    return EADDRNOTAVAIL;
                };
                *port = p;
            }
            MockSockAddr::Ipv6 { port, .. } if *port == 0 => {
                let Some(p) = self.alloc_ephemeral_port(domain, sock_type) else {
                    return EADDRNOTAVAIL;
                };
                *port = p;
            }
            _ => {}
        }
        let Some(key) = bind_key_for(&addr, sock_type) else {
            return EINVAL;
        };
        let table = if sock_type == SOCK_DGRAM {
            &self.dgram_binds
        } else {
            &self.listeners
        };
        if let Some(&existing_fd) = table.get(&key)
            && existing_fd != fd
            && self.sockets.contains_key(&existing_fd)
        {
            return EADDRINUSE;
        }
        if let Some(sock) = self.sockets.get_mut(&fd) {
            sock.local = Some(addr);
            if matches!(sock.state, MockSocketState::Unbound) {
                sock.state = MockSocketState::Bound;
            }
        }
        if sock_type == SOCK_DGRAM {
            let _prev = self.dgram_binds.insert(key, fd);
        }
        0
    }

    pub fn listen(&mut self, fd: i32, backlog: i32) -> i64 {
        let Some(sock) = self.sockets.get(&fd) else {
            return EBADF;
        };
        if sock.sock_type != SOCK_STREAM {
            return EOPNOTSUPP;
        }
        let local = match sock.local.clone() {
            Some(a) => a,
            None => {
                // Auto-bind to an ephemeral port like Linux `listen()` on an unbound TCP socket.
                let default_addr = match sock.domain {
                    AF_INET => MockSockAddr::Ipv4 {
                        ip: [0, 0, 0, 0],
                        port: 0,
                    },
                    AF_INET6 => MockSockAddr::Ipv6 {
                        ip: [0; 16],
                        port: 0,
                    },
                    _ => return EINVAL,
                };
                let r = self.bind(fd, default_addr);
                if r < 0 {
                    return r;
                }
                match self.sockets.get(&fd).and_then(|s| s.local.clone()) {
                    Some(a) => a,
                    None => return EINVAL,
                }
            }
        };
        let Some(key) = bind_key_for(&local, SOCK_STREAM) else {
            return EINVAL;
        };
        if let Some(&other) = self.listeners.get(&key)
            && other != fd
            && self.sockets.contains_key(&other)
        {
            return EADDRINUSE;
        }
        let _prev = self.listeners.insert(key, fd);
        if let Some(sock) = self.sockets.get_mut(&fd) {
            let cap = backlog.clamp(1, MAX_BACKLOG as i32) as usize;
            sock.state = MockSocketState::Listening {
                backlog: cap,
                pending: VecDeque::new(),
            };
        }
        0
    }

    pub fn connect(&mut self, fd: i32, target: MockSockAddr, hook_decision: MockNetAction) -> i64 {
        match hook_decision {
            MockNetAction::OverrideErrno(0) => {
                // Hook explicitly accepted a virtual external connection: put socket in HookConnected.
                if let Some(sock) = self.sockets.get_mut(&fd) {
                    sock.default_peer = Some(target.clone());
                    sock.state = MockSocketState::HookConnected {
                        peer: target,
                        rx_inject: VecDeque::new(),
                        shut_rd: false,
                        shut_wr: false,
                    };
                }
                return 0;
            }
            MockNetAction::OverrideErrno(err) => return err,
            MockNetAction::InjectRecv(bytes) => {
                if let Some(sock) = self.sockets.get_mut(&fd) {
                    sock.default_peer = Some(target.clone());
                    sock.state = MockSocketState::HookConnected {
                        peer: target,
                        rx_inject: VecDeque::from(bytes),
                        shut_rd: false,
                        shut_wr: false,
                    };
                }
                return 0;
            }
            MockNetAction::Abort(_) | MockNetAction::Continue => {}
        }

        let Some(sock) = self.sockets.get(&fd) else {
            return EBADF;
        };
        let domain = sock.domain;
        let sock_type = sock.sock_type;
        if !addr_matches_domain(&target, domain) {
            return EINVAL;
        }
        if sock_type == SOCK_DGRAM {
            if sock.local.is_none() && (domain == AF_INET || domain == AF_INET6) {
                let auto = default_loopback_ephemeral(domain);
                let _r = self.bind(fd, auto);
            }
            if let Some(s) = self.sockets.get_mut(&fd) {
                s.default_peer = Some(target);
            }
            return 0;
        }
        if matches!(
            sock.state,
            MockSocketState::Connected { .. } | MockSocketState::HookConnected { .. }
        ) {
            return EISCONN;
        }
        let Some(listen_fd) = self.find_listener(&target, SOCK_STREAM) else {
            return ECONNREFUSED;
        };
        let client_local = match sock.local.clone() {
            Some(a) => a,
            None => {
                let auto = match domain {
                    AF_INET => MockSockAddr::Ipv4 {
                        ip: [127, 0, 0, 1],
                        port: self
                            .alloc_ephemeral_port(AF_INET, SOCK_STREAM)
                            .unwrap_or(EPHEMERAL_PORT_MIN),
                    },
                    AF_INET6 => MockSockAddr::Ipv6 {
                        ip: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
                        port: self
                            .alloc_ephemeral_port(AF_INET6, SOCK_STREAM)
                            .unwrap_or(EPHEMERAL_PORT_MIN),
                    },
                    AF_UNIX => MockSockAddr::Unix {
                        path: format!("@client/{fd}"),
                    },
                    _ => MockSockAddr::Unspecified,
                };
                if let Some(s) = self.sockets.get_mut(&fd) {
                    s.local = Some(auto.clone());
                }
                auto
            }
        };
        let server_local = self
            .sockets
            .get(&listen_fd)
            .and_then(|s| s.local.clone())
            .unwrap_or_else(|| target.clone());
        let cid = self.alloc_channel_id();
        let _ch = self.channels.insert(cid, StreamChannel::new_connected());
        if let Some(listener) = self.sockets.get_mut(&listen_fd)
            && let MockSocketState::Listening { backlog, pending } = &mut listener.state
        {
            if pending.len() >= *backlog {
                let _rem = self.channels.remove(&cid);
                return ECONNREFUSED;
            }
            pending.push_back(PendingAccept {
                channel_id: cid,
                peer_addr: client_local,
                local_addr: server_local,
            });
        } else {
            let _rem = self.channels.remove(&cid);
            return ECONNREFUSED;
        }
        if let Some(client) = self.sockets.get_mut(&fd) {
            client.default_peer = Some(target.clone());
            client.state = MockSocketState::Connected {
                channel_id: cid,
                side_b: false,
                peer: target,
            };
        }
        0
    }

    /// Pop a pending connection from listening socket `listen_fd` and bind it to `new_fd`.
    pub fn accept(&mut self, listen_fd: i32, new_fd: i32) -> Result<MockSockAddr, i64> {
        let Some(listener) = self.sockets.get_mut(&listen_fd) else {
            return Err(EBADF);
        };
        let domain = listener.domain;
        let sock_type = listener.sock_type;
        let protocol = listener.protocol;
        let MockSocketState::Listening { pending, .. } = &mut listener.state else {
            return Err(EINVAL);
        };
        let Some(item) = pending.pop_front() else {
            return Err(EAGAIN);
        };
        let peer = item.peer_addr.clone();
        let accepted = MockSocket {
            domain,
            sock_type,
            protocol,
            local: Some(item.local_addr),
            default_peer: Some(peer.clone()),
            state: MockSocketState::Connected {
                channel_id: item.channel_id,
                side_b: true,
                peer: peer.clone(),
            },
            dgrams: VecDeque::new(),
            dgram_bytes: 0,
            shut_rd: false,
            shut_wr: false,
            opts: MockSockOpts::default(),
        };
        let _prev = self.sockets.insert(new_fd, accepted);
        Ok(peer)
    }

    /// Send `data` from mock socket `fd` (stream or datagram).
    pub fn send(
        &mut self,
        fd: i32,
        data: &[u8],
        dest: Option<MockSockAddr>,
        hook_decision: MockNetAction,
    ) -> i64 {
        match hook_decision {
            MockNetAction::OverrideErrno(ret) => return ret,
            MockNetAction::InjectRecv(reply) => {
                if let Some(sock) = self.sockets.get_mut(&fd)
                    && let MockSocketState::HookConnected { rx_inject, .. } = &mut sock.state
                {
                    let avail = MAX_CHANNEL_BYTES.saturating_sub(rx_inject.len());
                    let take = reply.len().min(avail);
                    rx_inject.extend(&reply[..take]);
                }
                return data.len() as i64;
            }
            MockNetAction::Abort(_) | MockNetAction::Continue => {}
        }
        let Some(sock) = self.sockets.get(&fd) else {
            return EBADF;
        };
        if sock.shut_wr {
            return EPIPE;
        }
        let sock_type = sock.sock_type;
        let domain = sock.domain;
        if sock_type == SOCK_DGRAM {
            if data.len() > MAX_DGRAM_PACKET_BYTES {
                return EMSGSIZE;
            }
            let target = match dest.or_else(|| sock.default_peer.clone()) {
                Some(t) => t,
                None => return EDESTADDRREQ,
            };
            let sender_addr = match sock.local.clone() {
                Some(a) => a,
                None => {
                    if domain == AF_INET || domain == AF_INET6 {
                        let auto = default_loopback_ephemeral(domain);
                        let _b = self.bind(fd, auto);
                        self.sockets
                            .get(&fd)
                            .and_then(|s| s.local.clone())
                            .unwrap_or(MockSockAddr::Unspecified)
                    } else {
                        MockSockAddr::Unspecified
                    }
                }
            };
            // Check connected socketpair datagram first.
            if let Some(MockSocketState::Connected {
                channel_id, side_b, ..
            }) = self.sockets.get(&fd).map(|s| s.state.clone())
            {
                let target_fd = self.find_peer_fd(fd, channel_id, !side_b);
                if let Some(peer_fd) = target_fd
                    && let Some(peer_sock) = self.sockets.get_mut(&peer_fd)
                {
                    if peer_sock.dgrams.len() >= MAX_DGRAM_QUEUE
                        || peer_sock.dgram_bytes.saturating_add(data.len()) > MAX_DGRAM_QUEUE_BYTES
                    {
                        return EAGAIN;
                    }
                    peer_sock.dgram_bytes = peer_sock.dgram_bytes.saturating_add(data.len());
                    peer_sock.dgrams.push_back(MockDatagram {
                        from: sender_addr,
                        data: data.to_vec(),
                    });
                    return data.len() as i64;
                }
            }
            if let Some(target_fd) = self.find_dgram_peer(&target)
                && let Some(peer_sock) = self.sockets.get_mut(&target_fd)
            {
                if peer_sock.dgrams.len() >= MAX_DGRAM_QUEUE
                    || peer_sock.dgram_bytes.saturating_add(data.len()) > MAX_DGRAM_QUEUE_BYTES
                {
                    return EAGAIN;
                }
                peer_sock.dgram_bytes = peer_sock.dgram_bytes.saturating_add(data.len());
                peer_sock.dgrams.push_back(MockDatagram {
                    from: sender_addr,
                    data: data.to_vec(),
                });
                return data.len() as i64;
            }
            // Unconnected UDP send to unbound loopback target drops silently cleanly.
            return data.len() as i64;
        }

        match sock.state.clone() {
            MockSocketState::HookConnected { shut_wr, .. } => {
                if shut_wr {
                    EPIPE
                } else {
                    data.len() as i64
                }
            }
            MockSocketState::Connected {
                channel_id, side_b, ..
            } => {
                let Some(ch) = self.channels.get_mut(&channel_id) else {
                    return ECONNRESET;
                };
                if ch.peer_dead(side_b) {
                    return EPIPE;
                }
                let tx = ch.tx_buf_mut(side_b);
                let avail = MAX_CHANNEL_BYTES.saturating_sub(tx.len());
                if avail == 0 && !data.is_empty() {
                    return EAGAIN;
                }
                let take = data.len().min(avail);
                tx.extend(&data[..take]);
                take as i64
            }
            _ => ENOTCONN,
        }
    }

    /// Receive up to `max_len` bytes from mock socket `fd`.
    pub fn recv(
        &mut self,
        fd: i32,
        max_len: usize,
        flags: u64,
        hook_decision: MockNetAction,
    ) -> Result<(Vec<u8>, Option<MockSockAddr>), i64> {
        let peer_hint = self.peer_addr(fd);
        match hook_decision {
            MockNetAction::OverrideErrno(err) => return Err(err),
            MockNetAction::InjectRecv(mut bytes) => {
                bytes.truncate(max_len);
                return Ok((bytes, peer_hint));
            }
            MockNetAction::Abort(_) | MockNetAction::Continue => {}
        }
        let peek = flags & MSG_PEEK != 0;
        let Some(sock) = self.sockets.get_mut(&fd) else {
            return Err(EBADF);
        };
        if sock.shut_rd {
            return Ok((Vec::new(), peer_hint));
        }
        if sock.sock_type == SOCK_DGRAM {
            let dgram = if peek {
                sock.dgrams.front().cloned()
            } else {
                let popped = sock.dgrams.pop_front();
                if let Some(ref m) = popped {
                    sock.dgram_bytes = sock.dgram_bytes.saturating_sub(m.data.len());
                }
                popped
            };
            let Some(mut msg) = dgram else {
                return Err(EAGAIN);
            };
            msg.data.truncate(max_len);
            return Ok((msg.data, Some(msg.from)));
        }
        match &mut sock.state {
            MockSocketState::HookConnected {
                peer,
                rx_inject,
                shut_rd,
                ..
            } => {
                if *shut_rd {
                    return Ok((Vec::new(), Some(peer.clone())));
                }
                if rx_inject.is_empty() {
                    return Err(EAGAIN);
                }
                let take = max_len.min(rx_inject.len());
                let out: Vec<u8> = if peek {
                    rx_inject.iter().take(take).copied().collect()
                } else {
                    rx_inject.drain(..take).collect()
                };
                Ok((out, Some(peer.clone())))
            }
            MockSocketState::Connected {
                channel_id,
                side_b,
                peer,
            } => {
                let cid = *channel_id;
                let sb = *side_b;
                let peer_out = peer.clone();
                let Some(ch) = self.channels.get_mut(&cid) else {
                    return Ok((Vec::new(), Some(peer_out)));
                };
                let rx = ch.rx_buf_mut(sb);
                if rx.is_empty() {
                    if ch.peer_closed_wr(sb) {
                        return Ok((Vec::new(), Some(peer_out)));
                    }
                    return Err(EAGAIN);
                }
                let take = max_len.min(rx.len());
                let out: Vec<u8> = if peek {
                    rx.iter().take(take).copied().collect()
                } else {
                    rx.drain(..take).collect()
                };
                Ok((out, Some(peer_out)))
            }
            _ => Err(ENOTCONN),
        }
    }

    pub fn shutdown(&mut self, fd: i32, how: i32) -> i64 {
        let Some(sock) = self.sockets.get_mut(&fd) else {
            return EBADF;
        };
        let shut_rd = how == SHUT_RD || how == SHUT_RDWR;
        let shut_wr = how == SHUT_WR || how == SHUT_RDWR;
        if !shut_rd && !shut_wr {
            return EINVAL;
        }
        if shut_rd {
            sock.shut_rd = true;
        }
        if shut_wr {
            sock.shut_wr = true;
        }
        match &mut sock.state {
            MockSocketState::HookConnected {
                shut_rd: srd,
                shut_wr: swr,
                ..
            } => {
                *srd |= shut_rd;
                *swr |= shut_wr;
            }
            MockSocketState::Connected {
                channel_id, side_b, ..
            } => {
                if shut_wr && let Some(ch) = self.channels.get_mut(channel_id) {
                    if *side_b {
                        ch.b_closed_wr = true;
                    } else {
                        ch.a_closed_wr = true;
                    }
                }
            }
            _ => {}
        }
        0
    }

    pub fn close(&mut self, fd: i32) -> bool {
        let Some(sock) = self.sockets.remove(&fd) else {
            return false;
        };
        self.listeners.retain(|_, &mut v| v != fd);
        self.dgram_binds.retain(|_, &mut v| v != fd);
        if let MockSocketState::Connected {
            channel_id, side_b, ..
        } = sock.state
        {
            let still_held = self.sockets.values().any(|s| {
                matches!(
                    s.state,
                    MockSocketState::Connected {
                        channel_id: cid,
                        side_b: sb,
                        ..
                    } if cid == channel_id && sb == side_b
                )
            });
            if !still_held && let Some(ch) = self.channels.get_mut(&channel_id) {
                if side_b {
                    ch.b_alive = false;
                    ch.b_closed_wr = true;
                } else {
                    ch.a_alive = false;
                    ch.a_closed_wr = true;
                }
                if !ch.a_alive && !ch.b_alive {
                    let _rem = self.channels.remove(&channel_id);
                }
            }
        }
        true
    }

    pub fn local_addr(&self, fd: i32) -> Option<MockSockAddr> {
        let sock = self.sockets.get(&fd)?;
        Some(sock.local.clone().unwrap_or(match sock.domain {
            AF_INET => MockSockAddr::Ipv4 {
                ip: [0, 0, 0, 0],
                port: 0,
            },
            AF_INET6 => MockSockAddr::Ipv6 {
                ip: [0; 16],
                port: 0,
            },
            AF_UNIX => MockSockAddr::Unix {
                path: String::new(),
            },
            _ => MockSockAddr::Unspecified,
        }))
    }

    pub fn peer_addr(&self, fd: i32) -> Option<MockSockAddr> {
        let sock = self.sockets.get(&fd)?;
        match &sock.state {
            MockSocketState::Connected { peer, .. }
            | MockSocketState::HookConnected { peer, .. } => Some(peer.clone()),
            _ => sock.default_peer.clone(),
        }
    }

    pub fn setsockopt(&mut self, fd: i32, level: i32, optname: i32, val: i32) -> i64 {
        let Some(sock) = self.sockets.get_mut(&fd) else {
            return EBADF;
        };
        if level == SOL_SOCKET {
            match optname {
                SO_REUSEADDR => sock.opts.reuse_addr = val,
                SO_KEEPALIVE => sock.opts.keep_alive = val,
                SO_SNDBUF => sock.opts.sndbuf = val.max(4096),
                SO_RCVBUF => sock.opts.rcvbuf = val.max(4096),
                _ => {}
            }
            return 0;
        }
        if level == super::IPPROTO_TCP && optname == super::TCP_NODELAY {
            sock.opts.tcp_nodelay = val;
            return 0;
        }
        0
    }

    pub fn getsockopt(&mut self, fd: i32, level: i32, optname: i32) -> Result<i32, i64> {
        let Some(sock) = self.sockets.get_mut(&fd) else {
            return Err(EBADF);
        };
        if level == SOL_SOCKET {
            return match optname {
                SO_REUSEADDR => Ok(sock.opts.reuse_addr),
                SO_TYPE => Ok(sock.sock_type as i32),
                SO_ERROR => {
                    let err = sock.opts.last_error;
                    sock.opts.last_error = 0;
                    Ok(err)
                }
                SO_KEEPALIVE => Ok(sock.opts.keep_alive),
                SO_SNDBUF => Ok(sock.opts.sndbuf),
                SO_RCVBUF => Ok(sock.opts.rcvbuf),
                _ => Err(ENOPROTOOPT),
            };
        }
        if level == super::IPPROTO_TCP && optname == super::TCP_NODELAY {
            return Ok(sock.opts.tcp_nodelay);
        }
        Err(ENOPROTOOPT)
    }

    /// Query `POLLIN | POLLOUT | POLLHUP | POLLRDHUP | POLLERR` readiness bits for `fd`.
    pub fn readiness(&self, fd: i32) -> Option<u32> {
        let sock = self.sockets.get(&fd)?;
        if sock.sock_type == SOCK_DGRAM {
            let mut bits = POLLOUT;
            if !sock.dgrams.is_empty() {
                bits |= POLLIN;
            }
            return Some(bits);
        }
        let mut bits = 0u32;
        match &sock.state {
            MockSocketState::Listening { pending, .. } => {
                if !pending.is_empty() {
                    bits |= POLLIN;
                }
            }
            MockSocketState::HookConnected {
                rx_inject, shut_wr, ..
            } => {
                if !rx_inject.is_empty() {
                    bits |= POLLIN;
                }
                if !*shut_wr {
                    bits |= POLLOUT;
                }
            }
            MockSocketState::Connected {
                channel_id, side_b, ..
            } => {
                if let Some(ch) = self.channels.get(channel_id) {
                    if !ch.rx_buf(*side_b).is_empty() || ch.peer_closed_wr(*side_b) {
                        bits |= POLLIN;
                    }
                    if ch.peer_closed_wr(*side_b) {
                        bits |= POLLRDHUP;
                    }
                    if ch.peer_dead(*side_b) {
                        bits |= POLLHUP;
                    }
                    if !sock.shut_wr && ch.tx_buf(*side_b).len() < MAX_CHANNEL_BYTES {
                        bits |= POLLOUT;
                    }
                } else {
                    bits |= POLLHUP | POLLERR;
                }
            }
            MockSocketState::Unbound | MockSocketState::Bound => {
                bits |= POLLOUT;
            }
        }
        Some(bits)
    }

    /// Return immediately readable byte count (for `FIONREAD`).
    pub fn readable_bytes(&self, fd: i32) -> Option<usize> {
        let sock = self.sockets.get(&fd)?;
        if sock.sock_type == SOCK_DGRAM {
            return Some(sock.dgrams.front().map_or(0, |d| d.data.len()));
        }
        match &sock.state {
            MockSocketState::Connected {
                channel_id, side_b, ..
            } => Some(
                self.channels
                    .get(channel_id)
                    .map_or(0, |ch| ch.rx_buf(*side_b).len()),
            ),
            MockSocketState::HookConnected { rx_inject, .. } => Some(rx_inject.len()),
            _ => Some(0),
        }
    }

    fn alloc_channel_id(&mut self) -> u64 {
        self.next_channel_id = self.next_channel_id.saturating_add(1).max(1);
        self.next_channel_id
    }

    fn alloc_ephemeral_port(&mut self, domain: u32, sock_type: u32) -> Option<u16> {
        let span = usize::from(EPHEMERAL_PORT_MAX - EPHEMERAL_PORT_MIN + 1);
        for _ in 0..span {
            let port = if self.next_ephemeral_port < EPHEMERAL_PORT_MIN {
                EPHEMERAL_PORT_MIN
            } else {
                self.next_ephemeral_port
            };
            self.next_ephemeral_port = if port == EPHEMERAL_PORT_MAX {
                EPHEMERAL_PORT_MIN
            } else {
                port + 1
            };
            let addr = match domain {
                AF_INET => MockSockAddr::Ipv4 {
                    ip: [127, 0, 0, 1],
                    port,
                },
                AF_INET6 => MockSockAddr::Ipv6 {
                    ip: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
                    port,
                },
                _ => return None,
            };
            if let Some(key) = bind_key_for(&addr, sock_type)
                && !self.listeners.contains_key(&key)
                && !self.dgram_binds.contains_key(&key)
            {
                return Some(port);
            }
        }
        None
    }

    fn find_listener(&self, target: &MockSockAddr, sock_type: u32) -> Option<i32> {
        let key = bind_key_for(target, sock_type)?;
        if let Some(&fd) = self.listeners.get(&key) {
            return Some(fd);
        }
        // Fallback to wildcard bind (`0.0.0.0:port` or `[::]:port`).
        let wild = wildcard_key(&key)?;
        self.listeners.get(&wild).copied()
    }

    fn find_dgram_peer(&self, target: &MockSockAddr) -> Option<i32> {
        let key = bind_key_for(target, SOCK_DGRAM)?;
        if let Some(&fd) = self.dgram_binds.get(&key) {
            return Some(fd);
        }
        let wild = wildcard_key(&key)?;
        self.dgram_binds.get(&wild).copied()
    }

    fn find_peer_fd(&self, self_fd: i32, channel_id: u64, want_side_b: bool) -> Option<i32> {
        self.sockets.iter().find_map(|(&fd, s)| {
            if fd == self_fd {
                return None;
            }
            match s.state {
                MockSocketState::Connected {
                    channel_id: cid,
                    side_b,
                    ..
                } if cid == channel_id && side_b == want_side_b => Some(fd),
                _ => None,
            }
        })
    }
}

fn addr_matches_domain(addr: &MockSockAddr, domain: u32) -> bool {
    matches!(
        (addr, domain),
        (MockSockAddr::Ipv4 { .. }, AF_INET)
            | (MockSockAddr::Ipv6 { .. }, AF_INET6)
            | (MockSockAddr::Unix { .. }, AF_UNIX)
    )
}

fn default_loopback_ephemeral(domain: u32) -> MockSockAddr {
    match domain {
        AF_INET6 => MockSockAddr::Ipv6 {
            ip: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            port: 0,
        },
        _ => MockSockAddr::Ipv4 {
            ip: [127, 0, 0, 1],
            port: 0,
        },
    }
}

fn bind_key_for(addr: &MockSockAddr, sock_type: u32) -> Option<BindKey> {
    match (addr, sock_type) {
        (MockSockAddr::Ipv4 { ip, port }, SOCK_STREAM) => Some(BindKey::TcpV4 {
            ip: *ip,
            port: *port,
        }),
        (MockSockAddr::Ipv4 { ip, port }, SOCK_DGRAM) => Some(BindKey::UdpV4 {
            ip: *ip,
            port: *port,
        }),
        (MockSockAddr::Ipv6 { ip, port }, SOCK_STREAM) => Some(BindKey::TcpV6 {
            ip: *ip,
            port: *port,
        }),
        (MockSockAddr::Ipv6 { ip, port }, SOCK_DGRAM) => Some(BindKey::UdpV6 {
            ip: *ip,
            port: *port,
        }),
        (MockSockAddr::Unix { path }, SOCK_STREAM) => Some(BindKey::UnixStream(path.clone())),
        (MockSockAddr::Unix { path }, SOCK_DGRAM) => Some(BindKey::UnixDgram(path.clone())),
        _ => None,
    }
}

fn wildcard_key(key: &BindKey) -> Option<BindKey> {
    match key {
        BindKey::TcpV4 { port, .. } => Some(BindKey::TcpV4 {
            ip: [0, 0, 0, 0],
            port: *port,
        }),
        BindKey::UdpV4 { port, .. } => Some(BindKey::UdpV4 {
            ip: [0, 0, 0, 0],
            port: *port,
        }),
        BindKey::TcpV6 { port, .. } => Some(BindKey::TcpV6 {
            ip: [0; 16],
            port: *port,
        }),
        BindKey::UdpV6 { port, .. } => Some(BindKey::UdpV6 {
            ip: [0; 16],
            port: *port,
        }),
        BindKey::UnixStream(_) | BindKey::UnixDgram(_) => None,
    }
}

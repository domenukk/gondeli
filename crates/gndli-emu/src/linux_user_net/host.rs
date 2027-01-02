// SPDX-License-Identifier: MIT OR Apache-2.0
//! Portable host socket backend (`LinuxNetMode::Host`) using `std::net` (`TcpListener`,
//! `TcpStream`, `UdpSocket`) and `#[cfg(unix)] std::os::unix::net` (`UnixListener`, `UnixStream`,
//! `UnixDatagram`).
//!
//! Strictly `#![forbid(unsafe_code)]`, compiled only on `#[cfg(not(target_arch = "wasm32"))]`,
//! and NEVER invoked unless `LinuxNetMode::Host` is explicitly enabled outside `--secure`.

use std::collections::BTreeMap;
use std::fmt;
use std::io::{ErrorKind, Read, Write};
use std::net::{
    IpAddr, Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpListener, TcpStream, UdpSocket,
};
#[cfg(unix)]
use std::os::unix::net::{UnixDatagram, UnixListener, UnixStream};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::linux_user_hooks::MockSockAddr;

use super::{
    AF_INET, AF_INET6, AF_UNIX, EACCES, EADDRINUSE, EADDRNOTAVAIL, EAGAIN, EBADF, ECONNREFUSED,
    ECONNRESET, EDESTADDRREQ, EHOSTUNREACH, EINVAL, EIO, ENOPROTOOPT, ENOTCONN, EOPNOTSUPP, EPIPE,
    ETIMEDOUT, IPPROTO_TCP, MSG_DONTWAIT, MSG_PEEK, POLLIN, POLLOUT, SHUT_RD, SHUT_RDWR, SHUT_WR,
    SO_ERROR, SO_RCVBUF, SO_REUSEADDR, SO_SNDBUF, SO_TYPE, SOCK_DGRAM, SOCK_STREAM, SOL_SOCKET,
    TCP_NODELAY,
};

/// Short connect timeout used for host TCP streams so non-responsive targets do not wedge forever.
const HOST_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Active underlying host socket resource.
enum HostSocketInner {
    Unbound,
    TcpListener(TcpListener),
    TcpStream(TcpStream),
    Udp(UdpSocket),
    #[cfg(unix)]
    UnixListener(UnixListener),
    #[cfg(unix)]
    UnixStream(UnixStream),
    #[cfg(unix)]
    UnixDgram(UnixDatagram),
}

struct HostSocket {
    domain: u32,
    sock_type: u32,
    bound_addr: Option<MockSockAddr>,
    nonblocking: bool,
    reuse_addr: i32,
    tcp_nodelay: i32,
    last_error: i32,
    inner: HostSocketInner,
}

/// Cloneable, `Debug`-safe host socket table shared across `dup`/`fork`.
#[derive(Clone, Default)]
pub(crate) struct HostNetEngine {
    sockets: BTreeMap<i32, Arc<Mutex<HostSocket>>>,
}

impl fmt::Debug for HostNetEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostNetEngine")
            .field("open_sockets", &self.sockets.len())
            .finish()
    }
}

impl HostNetEngine {
    pub fn contains_fd(&self, fd: i32) -> bool {
        self.sockets.contains_key(&fd)
    }

    pub fn open_count(&self) -> usize {
        self.sockets.len()
    }

    pub fn create_socket(&mut self, fd: i32, domain: u32, sock_type: u32, nonblocking: bool) {
        let sock = HostSocket {
            domain,
            sock_type,
            bound_addr: None,
            nonblocking,
            reuse_addr: 0,
            tcp_nodelay: 0,
            last_error: 0,
            inner: HostSocketInner::Unbound,
        };
        let _prev = self.sockets.insert(fd, Arc::new(Mutex::new(sock)));
    }

    pub fn create_socketpair(
        &mut self,
        fd0: i32,
        fd1: i32,
        domain: u32,
        sock_type: u32,
        nonblocking: bool,
    ) -> i64 {
        #[cfg(unix)]
        {
            if domain != AF_UNIX {
                return EOPNOTSUPP;
            }
            match sock_type {
                SOCK_STREAM => {
                    let Ok((s0, s1)) = UnixStream::pair() else {
                        return EIO;
                    };
                    if let Err(e) = s0.set_nonblocking(nonblocking) {
                        return map_io_errno(&e);
                    }
                    if let Err(e) = s1.set_nonblocking(nonblocking) {
                        return map_io_errno(&e);
                    }
                    self.insert_raw(
                        fd0,
                        domain,
                        sock_type,
                        nonblocking,
                        HostSocketInner::UnixStream(s0),
                    );
                    self.insert_raw(
                        fd1,
                        domain,
                        sock_type,
                        nonblocking,
                        HostSocketInner::UnixStream(s1),
                    );
                    0
                }
                SOCK_DGRAM => {
                    let Ok((s0, s1)) = UnixDatagram::pair() else {
                        return EIO;
                    };
                    if let Err(e) = s0.set_nonblocking(nonblocking) {
                        return map_io_errno(&e);
                    }
                    if let Err(e) = s1.set_nonblocking(nonblocking) {
                        return map_io_errno(&e);
                    }
                    self.insert_raw(
                        fd0,
                        domain,
                        sock_type,
                        nonblocking,
                        HostSocketInner::UnixDgram(s0),
                    );
                    self.insert_raw(
                        fd1,
                        domain,
                        sock_type,
                        nonblocking,
                        HostSocketInner::UnixDgram(s1),
                    );
                    0
                }
                _ => EOPNOTSUPP,
            }
        }
        #[cfg(not(unix))]
        {
            let _unused = (fd0, fd1, domain, sock_type, nonblocking);
            EOPNOTSUPP
        }
    }

    #[cfg(unix)]
    fn insert_raw(
        &mut self,
        fd: i32,
        domain: u32,
        sock_type: u32,
        nonblocking: bool,
        inner: HostSocketInner,
    ) {
        let _prev = self.sockets.insert(
            fd,
            Arc::new(Mutex::new(HostSocket {
                domain,
                sock_type,
                bound_addr: None,
                nonblocking,
                reuse_addr: 0,
                tcp_nodelay: 0,
                last_error: 0,
                inner,
            })),
        );
    }

    pub fn dup_fd(&mut self, old_fd: i32, new_fd: i32) -> bool {
        let Some(handle) = self.sockets.get(&old_fd).cloned() else {
            return false;
        };
        let _prev = self.sockets.insert(new_fd, handle);
        true
    }

    pub fn close(&mut self, fd: i32) -> bool {
        self.sockets.remove(&fd).is_some()
    }

    pub fn set_nonblocking(&self, fd: i32, nonblocking: bool) {
        let Some(arc) = self.sockets.get(&fd) else {
            return;
        };
        let Ok(mut sock) = arc.lock() else {
            return;
        };
        sock.nonblocking = nonblocking;
        apply_nonblocking(&sock.inner, nonblocking);
    }

    pub fn bind(&self, fd: i32, addr: MockSockAddr) -> i64 {
        let Some(arc) = self.sockets.get(&fd) else {
            return EBADF;
        };
        let Ok(mut sock) = arc.lock() else {
            return EIO;
        };
        match (sock.domain, sock.sock_type, &addr) {
            (
                AF_INET | AF_INET6,
                SOCK_DGRAM,
                MockSockAddr::Ipv4 { .. } | MockSockAddr::Ipv6 { .. },
            ) => {
                let Some(sa) = to_std_sockaddr(&addr) else {
                    return EINVAL;
                };
                match UdpSocket::bind(sa) {
                    Ok(udp) => {
                        if let Err(e) = udp.set_nonblocking(sock.nonblocking) {
                            return map_io_errno(&e);
                        }
                        sock.bound_addr = match udp.local_addr() {
                            Ok(local) => Some(from_std_sockaddr(local)),
                            Err(_err) => None,
                        };
                        sock.inner = HostSocketInner::Udp(udp);
                        0
                    }
                    Err(e) => map_io_errno(&e),
                }
            }
            (
                AF_INET | AF_INET6,
                SOCK_STREAM,
                MockSockAddr::Ipv4 { .. } | MockSockAddr::Ipv6 { .. },
            ) => {
                let Some(sa) = to_std_sockaddr(&addr) else {
                    return EINVAL;
                };
                match TcpListener::bind(sa) {
                    Ok(listener) => {
                        if let Err(e) = listener.set_nonblocking(sock.nonblocking) {
                            return map_io_errno(&e);
                        }
                        sock.bound_addr = match listener.local_addr() {
                            Ok(local) => Some(from_std_sockaddr(local)),
                            Err(_err) => None,
                        };
                        sock.inner = HostSocketInner::TcpListener(listener);
                        0
                    }
                    Err(e) => map_io_errno(&e),
                }
            }
            #[cfg(unix)]
            (AF_UNIX, SOCK_STREAM, MockSockAddr::Unix { path }) => {
                if path.is_empty() || path.starts_with('@') {
                    return EOPNOTSUPP;
                }
                match UnixListener::bind(path) {
                    Ok(listener) => {
                        if let Err(e) = listener.set_nonblocking(sock.nonblocking) {
                            return map_io_errno(&e);
                        }
                        sock.bound_addr = Some(addr);
                        sock.inner = HostSocketInner::UnixListener(listener);
                        0
                    }
                    Err(e) => map_io_errno(&e),
                }
            }
            #[cfg(unix)]
            (AF_UNIX, SOCK_DGRAM, MockSockAddr::Unix { path }) => {
                if path.is_empty() || path.starts_with('@') {
                    return EOPNOTSUPP;
                }
                match UnixDatagram::bind(path) {
                    Ok(dgram) => {
                        if let Err(e) = dgram.set_nonblocking(sock.nonblocking) {
                            return map_io_errno(&e);
                        }
                        sock.bound_addr = Some(addr);
                        sock.inner = HostSocketInner::UnixDgram(dgram);
                        0
                    }
                    Err(e) => map_io_errno(&e),
                }
            }
            _ => EOPNOTSUPP,
        }
    }

    pub fn listen(&self, fd: i32, _backlog: i32) -> i64 {
        let Some(arc) = self.sockets.get(&fd) else {
            return EBADF;
        };
        let Ok(mut sock) = arc.lock() else {
            return EIO;
        };
        match sock.inner {
            HostSocketInner::TcpListener(_) => 0,
            #[cfg(unix)]
            HostSocketInner::UnixListener(_) => 0,
            HostSocketInner::Unbound if sock.sock_type == SOCK_STREAM => {
                let addr = match sock.domain {
                    AF_INET => SocketAddr::from(([0, 0, 0, 0], 0)),
                    AF_INET6 => SocketAddr::from(([0u16; 8], 0)),
                    _ => return EINVAL,
                };
                match TcpListener::bind(addr) {
                    Ok(listener) => {
                        if let Err(e) = listener.set_nonblocking(sock.nonblocking) {
                            return map_io_errno(&e);
                        }
                        sock.bound_addr = match listener.local_addr() {
                            Ok(local) => Some(from_std_sockaddr(local)),
                            Err(_err) => None,
                        };
                        sock.inner = HostSocketInner::TcpListener(listener);
                        0
                    }
                    Err(e) => map_io_errno(&e),
                }
            }
            _ => EOPNOTSUPP,
        }
    }

    pub fn connect(&self, fd: i32, target: MockSockAddr) -> i64 {
        let Some(arc) = self.sockets.get(&fd) else {
            return EBADF;
        };
        let Ok(mut sock) = arc.lock() else {
            return EIO;
        };
        match (sock.domain, sock.sock_type, &target) {
            (
                AF_INET | AF_INET6,
                SOCK_STREAM,
                MockSockAddr::Ipv4 { .. } | MockSockAddr::Ipv6 { .. },
            ) => {
                let Some(sa) = to_std_sockaddr(&target) else {
                    return EINVAL;
                };
                match TcpStream::connect_timeout(&sa, HOST_CONNECT_TIMEOUT) {
                    Ok(stream) => {
                        if sock.tcp_nodelay != 0
                            && let Err(e) = stream.set_nodelay(true)
                        {
                            return map_io_errno(&e);
                        }
                        if let Err(e) = stream.set_nonblocking(sock.nonblocking) {
                            return map_io_errno(&e);
                        }
                        sock.bound_addr = match stream.local_addr() {
                            Ok(local) => Some(from_std_sockaddr(local)),
                            Err(_err) => None,
                        };
                        sock.inner = HostSocketInner::TcpStream(stream);
                        0
                    }
                    Err(e) => map_io_errno(&e),
                }
            }
            (
                AF_INET | AF_INET6,
                SOCK_DGRAM,
                MockSockAddr::Ipv4 { .. } | MockSockAddr::Ipv6 { .. },
            ) => {
                let Some(sa) = to_std_sockaddr(&target) else {
                    return EINVAL;
                };
                if matches!(sock.inner, HostSocketInner::Unbound) {
                    let bind_sa = match sock.domain {
                        AF_INET6 => SocketAddr::from(([0u16; 8], 0)),
                        _ => SocketAddr::from(([0, 0, 0, 0], 0)),
                    };
                    match UdpSocket::bind(bind_sa) {
                        Ok(udp) => {
                            if let Err(e) = udp.set_nonblocking(sock.nonblocking) {
                                return map_io_errno(&e);
                            }
                            sock.bound_addr = match udp.local_addr() {
                                Ok(local) => Some(from_std_sockaddr(local)),
                                Err(_err) => None,
                            };
                            sock.inner = HostSocketInner::Udp(udp);
                        }
                        Err(e) => return map_io_errno(&e),
                    }
                }
                if let HostSocketInner::Udp(ref udp) = sock.inner {
                    match udp.connect(sa) {
                        Ok(()) => 0,
                        Err(e) => map_io_errno(&e),
                    }
                } else {
                    EINVAL
                }
            }
            #[cfg(unix)]
            (AF_UNIX, SOCK_STREAM, MockSockAddr::Unix { path }) => {
                match UnixStream::connect(path) {
                    Ok(stream) => {
                        if let Err(e) = stream.set_nonblocking(sock.nonblocking) {
                            return map_io_errno(&e);
                        }
                        sock.inner = HostSocketInner::UnixStream(stream);
                        0
                    }
                    Err(e) => map_io_errno(&e),
                }
            }
            #[cfg(unix)]
            (AF_UNIX, SOCK_DGRAM, MockSockAddr::Unix { path }) => {
                if matches!(sock.inner, HostSocketInner::Unbound) {
                    match UnixDatagram::unbound() {
                        Ok(dg) => {
                            if let Err(e) = dg.set_nonblocking(sock.nonblocking) {
                                return map_io_errno(&e);
                            }
                            sock.inner = HostSocketInner::UnixDgram(dg);
                        }
                        Err(e) => return map_io_errno(&e),
                    }
                }
                if let HostSocketInner::UnixDgram(ref dg) = sock.inner {
                    match dg.connect(path) {
                        Ok(()) => 0,
                        Err(e) => map_io_errno(&e),
                    }
                } else {
                    EINVAL
                }
            }
            _ => EOPNOTSUPP,
        }
    }

    pub fn accept(
        &mut self,
        listen_fd: i32,
        new_fd: i32,
        nonblocking: bool,
    ) -> Result<MockSockAddr, i64> {
        let arc = self.sockets.get(&listen_fd).cloned().ok_or(EBADF)?;
        let (domain, sock_type, accepted_inner, peer) = {
            let sock = arc.lock().map_err(|_| EIO)?;
            match &sock.inner {
                HostSocketInner::TcpListener(listener) => {
                    let (stream, sa) = listener.accept().map_err(|e| map_io_errno(&e))?;
                    stream
                        .set_nonblocking(nonblocking)
                        .map_err(|e| map_io_errno(&e))?;
                    (
                        sock.domain,
                        sock.sock_type,
                        HostSocketInner::TcpStream(stream),
                        from_std_sockaddr(sa),
                    )
                }
                #[cfg(unix)]
                HostSocketInner::UnixListener(listener) => {
                    let (stream, _addr) = listener.accept().map_err(|e| map_io_errno(&e))?;
                    stream
                        .set_nonblocking(nonblocking)
                        .map_err(|e| map_io_errno(&e))?;
                    (
                        sock.domain,
                        sock.sock_type,
                        HostSocketInner::UnixStream(stream),
                        MockSockAddr::Unix {
                            path: String::new(),
                        },
                    )
                }
                _ => return Err(EINVAL),
            }
        };
        let _prev = self.sockets.insert(
            new_fd,
            Arc::new(Mutex::new(HostSocket {
                domain,
                sock_type,
                bound_addr: None,
                nonblocking,
                reuse_addr: 0,
                tcp_nodelay: 0,
                last_error: 0,
                inner: accepted_inner,
            })),
        );
        Ok(peer)
    }

    pub fn send(&self, fd: i32, data: &[u8], dest: Option<MockSockAddr>, flags: u64) -> i64 {
        let Some(arc) = self.sockets.get(&fd) else {
            return EBADF;
        };
        let Ok(mut sock) = arc.lock() else {
            return EIO;
        };
        let temp_nb = (flags & MSG_DONTWAIT != 0) && !sock.nonblocking;
        if temp_nb {
            apply_nonblocking(&sock.inner, true);
        }
        let sock_type = sock.sock_type;
        let domain = sock.domain;
        let res = match &mut sock.inner {
            HostSocketInner::TcpStream(stream) => match stream.write(data) {
                Ok(n) => n as i64,
                Err(e) => map_io_errno(&e),
            },
            HostSocketInner::Udp(udp) => match dest {
                Some(ref addr) => match to_std_sockaddr(addr) {
                    Some(sa) => match udp.send_to(data, sa) {
                        Ok(n) => n as i64,
                        Err(e) => map_io_errno(&e),
                    },
                    None => EINVAL,
                },
                None => match udp.send(data) {
                    Ok(n) => n as i64,
                    Err(e) => map_io_errno(&e),
                },
            },
            HostSocketInner::Unbound if sock_type == SOCK_DGRAM => {
                if let Some(ref addr) = dest
                    && let Some(sa) = to_std_sockaddr(addr)
                {
                    let bind_sa = match domain {
                        AF_INET6 => SocketAddr::from(([0u16; 8], 0)),
                        _ => SocketAddr::from(([0, 0, 0, 0], 0)),
                    };
                    match UdpSocket::bind(bind_sa) {
                        Ok(udp) => {
                            let r = match udp.send_to(data, sa) {
                                Ok(n) => n as i64,
                                Err(e) => map_io_errno(&e),
                            };
                            sock.bound_addr = match udp.local_addr() {
                                Ok(local) => Some(from_std_sockaddr(local)),
                                Err(_err) => None,
                            };
                            sock.inner = HostSocketInner::Udp(udp);
                            r
                        }
                        Err(e) => map_io_errno(&e),
                    }
                } else {
                    EDESTADDRREQ
                }
            }
            #[cfg(unix)]
            HostSocketInner::UnixStream(stream) => match stream.write(data) {
                Ok(n) => n as i64,
                Err(e) => map_io_errno(&e),
            },
            #[cfg(unix)]
            HostSocketInner::UnixDgram(dg) => match dest {
                Some(MockSockAddr::Unix { path }) => match dg.send_to(data, &path) {
                    Ok(n) => n as i64,
                    Err(e) => map_io_errno(&e),
                },
                None => match dg.send(data) {
                    Ok(n) => n as i64,
                    Err(e) => map_io_errno(&e),
                },
                _ => EINVAL,
            },
            _ => ENOTCONN,
        };
        if temp_nb {
            apply_nonblocking(&sock.inner, false);
        }
        res
    }

    pub fn recv(
        &self,
        fd: i32,
        max_len: usize,
        flags: u64,
    ) -> Result<(Vec<u8>, Option<MockSockAddr>), i64> {
        let arc = self.sockets.get(&fd).ok_or(EBADF)?;
        let mut sock = arc.lock().map_err(|_| EIO)?;
        let temp_nb = (flags & MSG_DONTWAIT != 0) && !sock.nonblocking;
        if temp_nb {
            apply_nonblocking(&sock.inner, true);
        }
        let peek = flags & MSG_PEEK != 0;
        let mut buf = vec![0u8; max_len];
        let res = match &mut sock.inner {
            HostSocketInner::TcpStream(stream) => {
                let n = if peek {
                    stream.peek(&mut buf)
                } else {
                    stream.read(&mut buf)
                }
                .map_err(|e| map_io_errno(&e));
                n.map(|len| {
                    buf.truncate(len);
                    let peer = match stream.peer_addr() {
                        Ok(sa) => Some(from_std_sockaddr(sa)),
                        Err(_err) => None,
                    };
                    (buf, peer)
                })
            }
            HostSocketInner::Udp(udp) => {
                let r = if peek {
                    udp.peek_from(&mut buf)
                } else {
                    udp.recv_from(&mut buf)
                }
                .map_err(|e| map_io_errno(&e));
                r.map(|(len, sa)| {
                    buf.truncate(len);
                    (buf, Some(from_std_sockaddr(sa)))
                })
            }
            #[cfg(unix)]
            HostSocketInner::UnixStream(stream) => {
                if peek {
                    Err(EOPNOTSUPP)
                } else {
                    stream
                        .read(&mut buf)
                        .map_err(|e| map_io_errno(&e))
                        .map(|len| {
                            buf.truncate(len);
                            (buf, None)
                        })
                }
            }
            #[cfg(unix)]
            HostSocketInner::UnixDgram(dg) => {
                dg.recv(&mut buf).map_err(|e| map_io_errno(&e)).map(|len| {
                    buf.truncate(len);
                    (buf, None)
                })
            }
            _ => Err(ENOTCONN),
        };
        if temp_nb {
            apply_nonblocking(&sock.inner, false);
        }
        res
    }

    pub fn shutdown(&self, fd: i32, how: i32) -> i64 {
        let std_how = match how {
            SHUT_RD => Shutdown::Read,
            SHUT_WR => Shutdown::Write,
            SHUT_RDWR => Shutdown::Both,
            _ => return EINVAL,
        };
        let Some(arc) = self.sockets.get(&fd) else {
            return EBADF;
        };
        let Ok(sock) = arc.lock() else {
            return EIO;
        };
        let res = match &sock.inner {
            HostSocketInner::TcpStream(s) => s.shutdown(std_how),
            #[cfg(unix)]
            HostSocketInner::UnixStream(s) => s.shutdown(std_how),
            _ => return ENOTCONN,
        };
        match res {
            Ok(()) => 0,
            Err(e) => map_io_errno(&e),
        }
    }

    pub fn local_addr(&self, fd: i32) -> Option<MockSockAddr> {
        let Ok(sock) = self.sockets.get(&fd)?.lock() else {
            return None;
        };
        let std_res = match &sock.inner {
            HostSocketInner::TcpListener(l) => l.local_addr(),
            HostSocketInner::TcpStream(s) => s.local_addr(),
            HostSocketInner::Udp(u) => u.local_addr(),
            _ => return sock.bound_addr.clone(),
        };
        match std_res {
            Ok(sa) => Some(from_std_sockaddr(sa)),
            Err(_err) => sock.bound_addr.clone(),
        }
    }

    pub fn peer_addr(&self, fd: i32) -> Option<MockSockAddr> {
        let Ok(sock) = self.sockets.get(&fd)?.lock() else {
            return None;
        };
        let std_res = match &sock.inner {
            HostSocketInner::TcpStream(s) => s.peer_addr(),
            HostSocketInner::Udp(u) => u.peer_addr(),
            _ => return None,
        };
        match std_res {
            Ok(sa) => Some(from_std_sockaddr(sa)),
            Err(_err) => None,
        }
    }

    pub fn setsockopt(&self, fd: i32, level: i32, optname: i32, val: i32) -> i64 {
        let Some(arc) = self.sockets.get(&fd) else {
            return EBADF;
        };
        let Ok(mut sock) = arc.lock() else {
            return EIO;
        };
        if level == SOL_SOCKET && optname == SO_REUSEADDR {
            sock.reuse_addr = val;
            return 0;
        }
        if level == IPPROTO_TCP && optname == TCP_NODELAY {
            sock.tcp_nodelay = val;
            if let HostSocketInner::TcpStream(ref s) = sock.inner
                && let Err(e) = s.set_nodelay(val != 0)
            {
                return map_io_errno(&e);
            }
            return 0;
        }
        0
    }

    pub fn getsockopt(&self, fd: i32, level: i32, optname: i32) -> Result<i32, i64> {
        let arc = self.sockets.get(&fd).ok_or(EBADF)?;
        let mut sock = arc.lock().map_err(|_| EIO)?;
        if level == SOL_SOCKET {
            return match optname {
                SO_REUSEADDR => Ok(sock.reuse_addr),
                SO_TYPE => Ok(sock.sock_type as i32),
                SO_ERROR => {
                    let err = sock.last_error;
                    sock.last_error = 0;
                    Ok(err)
                }
                SO_SNDBUF | SO_RCVBUF => Ok(262_144),
                _ => Err(ENOPROTOOPT),
            };
        }
        if level == IPPROTO_TCP && optname == TCP_NODELAY {
            return Ok(sock.tcp_nodelay);
        }
        Err(ENOPROTOOPT)
    }

    /// Best-effort portable readiness check using non-blocking peek (zero `unsafe`).
    pub fn readiness(&self, fd: i32) -> Option<u32> {
        let Ok(sock) = self.sockets.get(&fd)?.lock() else {
            return None;
        };
        let mut bits = 0u32;
        match &sock.inner {
            HostSocketInner::TcpStream(stream) => {
                bits |= POLLOUT;
                let prev_nb = sock.nonblocking;
                let flipped = !prev_nb && stream.set_nonblocking(true).is_ok();
                if prev_nb || flipped {
                    let mut probe = [0u8; 1];
                    match stream.peek(&mut probe) {
                        Ok(_) => bits |= POLLIN,
                        Err(e) if e.kind() == ErrorKind::WouldBlock => {}
                        Err(_err) => bits |= POLLIN,
                    }
                }
                if flipped {
                    let restored = stream.set_nonblocking(false);
                    debug_assert!(restored.is_ok());
                }
            }
            HostSocketInner::Udp(udp) => {
                bits |= POLLOUT;
                let prev_nb = sock.nonblocking;
                let flipped = !prev_nb && udp.set_nonblocking(true).is_ok();
                if prev_nb || flipped {
                    let mut probe = [0u8; 1];
                    if udp.peek(&mut probe).is_ok() {
                        bits |= POLLIN;
                    }
                }
                if flipped {
                    let restored = udp.set_nonblocking(false);
                    debug_assert!(restored.is_ok());
                }
            }
            HostSocketInner::TcpListener(_) => {
                bits |= POLLIN;
            }
            #[cfg(unix)]
            HostSocketInner::UnixListener(_) => {
                bits |= POLLIN;
            }
            #[cfg(unix)]
            HostSocketInner::UnixStream(_) | HostSocketInner::UnixDgram(_) => {
                bits |= POLLIN | POLLOUT;
            }
            HostSocketInner::Unbound => {
                bits |= POLLOUT;
            }
        }
        Some(bits)
    }
}

fn apply_nonblocking(inner: &HostSocketInner, nonblocking: bool) {
    let res = match inner {
        HostSocketInner::TcpListener(l) => l.set_nonblocking(nonblocking),
        HostSocketInner::TcpStream(s) => s.set_nonblocking(nonblocking),
        HostSocketInner::Udp(u) => u.set_nonblocking(nonblocking),
        #[cfg(unix)]
        HostSocketInner::UnixListener(l) => l.set_nonblocking(nonblocking),
        #[cfg(unix)]
        HostSocketInner::UnixStream(s) => s.set_nonblocking(nonblocking),
        #[cfg(unix)]
        HostSocketInner::UnixDgram(d) => d.set_nonblocking(nonblocking),
        HostSocketInner::Unbound => Ok(()),
    };
    debug_assert!(res.is_ok() || nonblocking || !nonblocking);
}

fn to_std_sockaddr(addr: &MockSockAddr) -> Option<SocketAddr> {
    match addr {
        MockSockAddr::Ipv4 { ip, port } => {
            Some(SocketAddr::new(IpAddr::V4(Ipv4Addr::from(*ip)), *port))
        }
        MockSockAddr::Ipv6 { ip, port } => {
            Some(SocketAddr::new(IpAddr::V6(Ipv6Addr::from(*ip)), *port))
        }
        MockSockAddr::Unix { .. } | MockSockAddr::Unspecified => None,
    }
}

fn from_std_sockaddr(sa: SocketAddr) -> MockSockAddr {
    match sa {
        SocketAddr::V4(v4) => MockSockAddr::Ipv4 {
            ip: v4.ip().octets(),
            port: v4.port(),
        },
        SocketAddr::V6(v6) => MockSockAddr::Ipv6 {
            ip: v6.ip().octets(),
            port: v6.port(),
        },
    }
}

fn map_io_errno(err: &std::io::Error) -> i64 {
    match err.kind() {
        ErrorKind::WouldBlock => EAGAIN,
        ErrorKind::AddrInUse => EADDRINUSE,
        ErrorKind::AddrNotAvailable => EADDRNOTAVAIL,
        ErrorKind::ConnectionRefused => ECONNREFUSED,
        ErrorKind::ConnectionReset | ErrorKind::ConnectionAborted => ECONNRESET,
        ErrorKind::BrokenPipe => EPIPE,
        ErrorKind::NotConnected => ENOTCONN,
        ErrorKind::TimedOut => ETIMEDOUT,
        ErrorKind::PermissionDenied => EACCES,
        ErrorKind::InvalidInput => EINVAL,
        ErrorKind::HostUnreachable | ErrorKind::NetworkUnreachable => EHOSTUNREACH,
        _ => EIO,
    }
}

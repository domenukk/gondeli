//! TCP transport and server loop for [`crate::GdbServer`] (host targets only).
//!
//! Defaults to `127.0.0.1` loopback, enables `TCP_NODELAY`, handles `Ctrl-C` (`0x03`)
//! interrupts between and during packets, and supports clean shutdown via [`AtomicBool`].

#![forbid(unsafe_code)]

use std::io::{self, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::error::SysError;
use crate::gdb::{GdbConnection, GdbServer};
use crate::gdb_xml::GdbXmlMode;

/// Default read timeout for polling [`TcpGdbConnection`] (enables responsive shutdown/`Ctrl-C`).
pub const DEFAULT_TCP_READ_TIMEOUT_MS: u64 = 50;

/// Byte-oriented [`GdbConnection`] backed by a non-blocking/timed [`TcpStream`].
#[derive(Debug)]
pub struct TcpGdbConnection {
    stream: TcpStream,
    peer_addr: Option<SocketAddr>,
    buf: [u8; 4096],
    pos: usize,
    len: usize,
    eof: bool,
    pending_interrupt: bool,
}

impl TcpGdbConnection {
    /// Wrap an accepted `stream`, enabling `TCP_NODELAY` and setting `read_timeout`.
    pub fn new(stream: TcpStream, read_timeout: Duration) -> Result<Self, SysError> {
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(read_timeout))?;
        // HYGIENE: peer_addr is strictly informational metadata; missing peer address is non-fatal
        let peer_addr = stream.peer_addr().ok();
        Ok(Self {
            stream,
            peer_addr,
            buf: [0u8; 4096],
            pos: 0,
            len: 0,
            eof: false,
            pending_interrupt: false,
        })
    }

    /// Return the remote peer address, if available.
    #[must_use]
    pub const fn peer_addr(&self) -> Option<SocketAddr> {
        self.peer_addr
    }

    /// Return `true` once the remote peer has closed the TCP connection.
    #[must_use]
    pub const fn is_eof(&self) -> bool {
        self.eof
    }

    /// Return `true` if a `Ctrl-C` (`0x03`) interrupt byte was observed during peeking or reading.
    #[must_use]
    pub const fn has_pending_interrupt(&self) -> bool {
        self.pending_interrupt
    }

    /// Clear the pending-interrupt flag and return its prior state.
    pub fn take_pending_interrupt(&mut self) -> bool {
        let was = self.pending_interrupt;
        self.pending_interrupt = false;
        was
    }

    /// Perform a non-blocking check for a `Ctrl-C` (`0x03`) byte without blocking execution.
    pub fn poll_interrupt(&mut self) -> Result<bool, SysError> {
        if self.pending_interrupt {
            return Ok(true);
        }
        if self.pos < self.len {
            if self.buf[self.pos] == 0x03 {
                self.pos += 1;
                self.pending_interrupt = true;
                return Ok(true);
            }
            return Ok(false);
        }
        let mut peek = [0u8; 1];
        self.stream.set_nonblocking(true)?;
        let res = self.stream.peek(&mut peek);
        self.stream.set_nonblocking(false)?;
        match res {
            Ok(0) => {
                self.eof = true;
                Ok(false)
            }
            Ok(_) if peek[0] == 0x03 => {
                let mut discard = [0u8; 1];
                let _n = self.stream.read(&mut discard)?;
                self.pending_interrupt = true;
                Ok(true)
            }
            Ok(_) => Ok(false),
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => Ok(false),
            Err(e) => Err(SysError::Io(e)),
        }
    }

    fn refill(&mut self) -> Result<bool, SysError> {
        if self.eof {
            return Ok(false);
        }
        match self.stream.read(&mut self.buf) {
            Ok(0) => {
                self.eof = true;
                Ok(false)
            }
            Ok(n) => {
                self.pos = 0;
                self.len = n;
                Ok(true)
            }
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) =>
            {
                Ok(false)
            }
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::ConnectionReset
                        | io::ErrorKind::ConnectionAborted
                        | io::ErrorKind::BrokenPipe
                ) =>
            {
                self.eof = true;
                Ok(false)
            }
            Err(e) => Err(SysError::Io(e)),
        }
    }
}

impl GdbConnection for TcpGdbConnection {
    fn read_byte(&mut self) -> Result<Option<u8>, SysError> {
        if self.pos >= self.len && !self.refill()? {
            return Ok(None);
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        if b == 0x03 {
            self.pending_interrupt = true;
        }
        Ok(Some(b))
    }

    fn write_all(&mut self, data: &[u8]) -> Result<(), SysError> {
        self.stream.write_all(data)?;
        self.stream.flush()?;
        Ok(())
    }
}

/// Loopback-first TCP listener wrapping [`GdbServer`] with cooperative [`AtomicBool`] shutdown.
#[derive(Debug)]
pub struct TcpGdbServer {
    listener: TcpListener,
    bound: SocketAddr,
    shutdown: Arc<AtomicBool>,
    read_timeout: Duration,
    xml_mode: GdbXmlMode,
}

impl TcpGdbServer {
    /// Bind a new GDB TCP listener on `127.0.0.1:port` (pass `0` for an ephemeral OS port).
    pub fn bind_loopback(port: u16) -> Result<Self, SysError> {
        let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
        Self::bind(addr)
    }

    /// Bind a new GDB TCP listener on `addr` (defaults to [`GdbXmlMode::GdbCompat`]).
    pub fn bind(addr: SocketAddr) -> Result<Self, SysError> {
        let listener = TcpListener::bind(addr)?;
        listener.set_nonblocking(true)?;
        let bound = listener.local_addr()?;
        Ok(Self {
            listener,
            bound,
            shutdown: Arc::new(AtomicBool::new(false)),
            read_timeout: Duration::from_millis(DEFAULT_TCP_READ_TIMEOUT_MS),
            xml_mode: GdbXmlMode::GdbCompat,
        })
    }

    /// Override the [`GdbXmlMode`] applied when serving a client (default: `GdbCompat`).
    #[must_use]
    pub const fn with_xml_mode(mut self, mode: GdbXmlMode) -> Self {
        self.xml_mode = mode;
        self
    }

    /// Override the per-read socket poll timeout.
    #[must_use]
    pub const fn with_read_timeout(mut self, timeout: Duration) -> Self {
        self.read_timeout = timeout;
        self
    }

    /// Return the actual local socket address bound by this listener.
    #[must_use]
    pub const fn bound_addr(&self) -> SocketAddr {
        self.bound
    }

    /// Return a cloned [`Arc<AtomicBool>`] that stops accept/serve loops when set to `true`.
    #[must_use]
    pub fn shutdown_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shutdown)
    }

    /// Signal the server to stop accepting or serving further commands.
    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
    }

    /// Wait until a client connects or [`Self::shutdown`] is triggered.
    pub fn accept_one(&self) -> Result<Option<TcpGdbConnection>, SysError> {
        while !self.shutdown.load(Ordering::SeqCst) {
            match self.listener.accept() {
                Ok((stream, _peer)) => {
                    stream.set_nonblocking(false)?;
                    return TcpGdbConnection::new(stream, self.read_timeout).map(Some);
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(SysError::Io(e)),
            }
        }
        Ok(None)
    }

    /// Accept a single GDB client and serve RSP commands until detach, EOF, or shutdown.
    ///
    /// Returns `Ok(true)` if a client was served, or `Ok(false)` if shutdown fired first.
    pub fn serve_one(&self, server: &mut GdbServer<'_>) -> Result<bool, SysError> {
        let Some(mut conn) = self.accept_one()? else {
            return Ok(false);
        };
        server.set_xml_mode(self.xml_mode);
        while !self.shutdown.load(Ordering::SeqCst) && !server.is_detached() && !conn.is_eof() {
            let _handled = server.process_available(&mut conn)?;
        }
        Ok(true)
    }
}
